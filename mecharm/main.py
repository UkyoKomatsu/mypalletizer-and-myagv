import argparse
from contextlib import contextmanager
import csv
import json
import math
import sys

import config


def parse_args():
    parser = argparse.ArgumentParser(
        description="RealSense と mechArm 270 Pi で LEGO を把持",
        epilog="引数なしの場合は observe モードで起動します。",
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, help_text in (
        ("observe", "RealSense で LEGO のカメラ座標を取得"),
        ("search", "サーチポーズまで移動して LEGO のカメラ座標を取得"),
        ("plan", "停止中のサーチポーズから到達可否を確認"),
        ("execute", "初期位置 → サーチ → 把持 → 格納を実行"),
    ):
        cmd = modes.add_parser(mode, help=help_text)
        cmd.add_argument("--color", choices=config.TARGET_COLORS, default=config.TARGET_COLOR)
        cmd.add_argument("--shape", choices=config.TARGET_SHAPES, default=config.TARGET_SHAPE)
        if mode in ("plan", "execute"):
            cmd.add_argument("--grasp-depth-mm", type=float, help="今回の LEGO 上面から爪先までの下降量 [mm]")
            cmd.add_argument("--grasp-flip", action="store_true", help="爪を180°反対に向けて同じ辺を挟む")
        if mode == "execute":
            cmd.add_argument("--camera-refine", action="store_true", help="従来手順で接近画像を使った再補正を行う")
            cmd.add_argument("--grasp-only", action="store_true", help="爪を閉じた位置で停止し、持ち上げ・格納しない")
    calibration = modes.add_parser("calibrate", help="対応点 CSV からカメラ→ベース変換を計算")
    calibration.add_argument("csv_file")
    return parser.parse_args(sys.argv[1:] or ["observe"])


def calibrate(csv_file):
    import numpy as np

    columns = [f"{frame}_{axis}_mm" for frame in ("cam", "base") for axis in "xyz"]
    with open(csv_file, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not set(columns).issubset(reader.fieldnames):
            raise ValueError("CSV に cam_x_mm,cam_y_mm,cam_z_mm,base_x_mm,base_y_mm,base_z_mm が必要です")
        pairs = np.asarray([[float(row[key]) for key in columns] for row in reader])

    if len(pairs) < 4 or not np.isfinite(pairs).all():
        raise ValueError("有限な数値で 4 点以上の対応点を入力してください")
    camera, base = pairs[:, :3], pairs[:, 3:]
    cam_center, base_center = camera.mean(axis=0), base.mean(axis=0)
    cam_points, base_points = camera - cam_center, base - base_center
    if min(np.linalg.matrix_rank(cam_points), np.linalg.matrix_rank(base_points)) < 2:
        raise ValueError("直線上に並ばない対応点が必要です")
    u, _, vt = np.linalg.svd(cam_points.T @ base_points)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1, 1, sign]) @ u.T
    translation = base_center - rotation @ cam_center
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, translation
    residuals = np.linalg.norm(camera @ rotation.T + translation - base, axis=1)
    print("CAMERA_TO_BASE = " + json.dumps(transform.round(8).tolist(), indent=4))
    print(f"対応点の残差 RMS {np.sqrt(np.mean(residuals ** 2)):.2f} mm / 最大 {max(residuals):.2f} mm")


def observe(camera):
    with camera:
        target = camera.locate()
    print(f"ピクセル {target.pixel}")
    print(f"RealSense 光学座標 XYZ [mm] {target.camera_mm.round(2).tolist()}")
    return target


@contextmanager
def arm_motion(arm):
    try:
        yield
    except (Exception, KeyboardInterrupt):
        try:
            arm.stop()
        except Exception as error:
            print(f"停止コマンド送信時のエラー {error}", file=sys.stderr)
        raise


def run(args):
    if args.mode == "calibrate":
        calibrate(args.csv_file)
        return 0

    from camera_controller import CameraController

    if args.mode == "observe":
        print("カメラのみで検出します。サーチポーズへ移動してから検出するには main.py search を指定してください。", flush=True)
        observe(CameraController(args.color, args.shape))
        return 0

    from arm_controller import ArmController, ArmError, OutOfReach, grasp_geometry, wrap

    depth = getattr(args, "grasp_depth_mm", None)
    if depth is not None:
        if not math.isfinite(depth) or depth <= 0:
            raise ValueError("把持の下降量は正の有限値で指定してください")
        if config.GRASP_RPY_DEG is not None or config.GRASP_OFFSET_MM is not None:
            raise ValueError("実行時の下降量指定は自動把持姿勢で使用してください")
        config.GRASP_TIP_DEPTH_MM = depth
        print(f"今回の把持深さ {depth:g} mm", flush=True)

    arm = ArmController(args.mode)
    camera = CameraController(args.color, args.shape)
    try:
        with arm:
            arm.check_ready()
            if args.mode in ("search", "execute"):
                with arm_motion(arm):
                    arm.move_home()
                    arm.move_search()
                    seed = arm.search_angles()
            else:
                seed = arm.search_angles()
            if args.mode == "search":
                print(f"サーチポーズに到着。{args.color} の {args.shape} を探します", flush=True)
                observe(camera)
                arm.search_angles(previous=seed)
                return 0

            arm.check_kinematics(seed)

            centered = arm.camera_to_flange is not None and arm.grasp_depth_mm and not getattr(args, "camera_refine", False)
            if centered:
                from center_grasp import plan_center, survey_center

                if args.mode == "execute":
                    with arm_motion(arm):
                        arm.set_gripper(opening=True)
                pose, grasp, floor, safe_depth = survey_center(camera, arm, seed)
                plan = plan_center(arm, pose, grasp, safe_depth, seed, args.grasp_flip)
                print(f"中央の真上に到達可能。接近 J1〜J6 [deg] {plan.approach_angles.round(2).tolist()}", flush=True)
                if args.mode == "execute":
                    arm.search_angles(previous=seed)
                    with arm_motion(arm):
                        arm.pick_centered(plan, seed, floor, lift_and_stow=not getattr(args, "grasp_only", False))
                    print("中央の把持が完了し、その位置で停止しました" if getattr(args,"grasp_only",False)
                          else "中央の把持と格納位置への移動が完了しました")
                return 0

            target = observe(camera)
            arm.search_angles(previous=seed)
            base, grasp = grasp_geometry(
                target, arm.camera_at_search(), arm.grasp_rpy, arm.grasp_offset, args.shape
            )
            if args.grasp_flip:
                grasp[:2] = 2 * base[:2] - grasp[:2]
                grasp[5] = wrap(grasp[5] + 180.)
                print("爪を180°反対に向けた把持を使います", flush=True)
            print(f"LEGO 上面中心 ベース XYZ [mm] {base.round(2).tolist()}")
            print(f"把持フランジ姿勢 XYZRxRyRz [mm, deg] {grasp.round(2).tolist()}")
            plan = arm.plan(grasp, seed)
            print(f"到達可能。サーチ位置で回転したときの J1〜J6 [deg] {plan.rotation_angles.round(2).tolist()}")
            print(f"接近点 J1〜J6 [deg] {plan.approach_angles.round(2).tolist()}")
            print(f"把持点 J1〜J6 [deg] {plan.grasp_angles.round(2).tolist()}")

            if args.mode == "execute":
                arm.search_angles(previous=seed)
                refine = None
                if args.camera_refine:
                    from grasp_feedback import refine_approach

                    if arm.camera_to_flange is None or not arm.grasp_depth_mm:
                        raise ArmError("接近画像による補正には手先カメラの設定と自動把持姿勢が必要です")
                    refine = lambda plan: refine_approach(arm, plan, args.color, args.shape)
                with arm_motion(arm):
                    arm.pick(plan, refine_approach=refine, lift_and_stow=not getattr(args,"grasp_only",False))
                print("把持動作が完了し、その位置で停止しました" if getattr(args,"grasp_only",False)
                      else "把持動作と格納位置への移動が完了しました")
    except OutOfReach as error:
        print(f"到達不可。{error}", file=sys.stderr)
        return 3
    except ArmError as error:
        print(f"アーム処理を中断しました。{error}", file=sys.stderr)
        return 4
    return 0


def main():
    try:
        return run(parse_args())
    except KeyboardInterrupt:
        print("中断しました", file=sys.stderr)
        return 130
    except (ImportError, ValueError, TypeError, OSError, RuntimeError) as error:
        print(f"処理を中断しました。{error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
