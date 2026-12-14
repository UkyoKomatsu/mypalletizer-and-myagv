"""LEGO の位置を 1 回確定し、爪先を真上に移動する比較用プログラム。"""

import argparse
from contextlib import nullcontext
import math
import sys
from time import sleep

import numpy as np

import config
from arm_controller import (
    ArmController, ArmError, finite_vector, orientation_error,
    required_vector, rigid_transform, rotation_from_rpy, rpy_from_rotation,
)
from main import arm_motion


BASE_DOWN = np.array([0.0, 0.0, -1.0])
OPTICAL_FORWARD = np.array([0.0, 0.0, 1.0])
LEVEL_TOLERANCE_DEG = 2.0
MAX_LEVEL_CORRECTION_DEG = 15.0
SEARCH_START_TOLERANCE_DEG = 5.0


def angle_between(first, second):
    return math.degrees(math.atan2(np.linalg.norm(np.cross(first, second)), np.dot(first, second)))


def align_vectors(first, second):
    """単位ベクトル first を second へ回す最短回転。呼び出し元で小角度に制限する。"""
    x, y, z = np.cross(first, second)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + skew + skew @ skew / (1 + np.dot(first, second))


def corrected_camera_rotation(nominal, down_camera):
    if down_camera is None:
        return nominal
    down_base_estimate = nominal @ down_camera
    if angle_between(down_base_estimate, BASE_DOWN) > MAX_LEVEL_CORRECTION_DEG:
        raise ArmError("IMU とベースの下向きが 15° を超えてずれています。ベースとカメラ取付を確認してください")
    return align_vectors(down_base_estimate, BASE_DOWN) @ nominal


def hover_goal(pose, camera_to_flange, camera_point, tool_tip, clearance, down_camera=None):
    from camera_geometry import camera_to_base
    flange_rotation = rotation_from_rpy(pose[3:])
    flange=np.eye(4);flange[:3,:3]=flange_rotation;flange[:3,3]=pose[:3]
    transform=camera_to_base(flange,camera_to_flange)
    lego_base = transform[:3,3]+transform[:3,:3]@camera_point
    tip_target = lego_base - clearance * BASE_DOWN
    flange_target = tip_target - flange_rotation @ tool_tip
    return lego_base, tip_target, np.r_[flange_target, pose[3:]]


class GravitySensor:
    """同じ D435i の静止時加速度を RGB 光学座標の下向きベクトルに変換する。"""

    def __init__(self, active_profile):
        import pyrealsense2 as rs

        self.queue = rs.frame_queue(64)
        color = active_profile.get_stream(rs.stream.color)
        for sensor in active_profile.get_device().query_sensors():
            for profile in sensor.get_stream_profiles():
                if profile.stream_type() == rs.stream.accel and profile.fps() == 63:
                    self.sensor = sensor
                    self.profile = profile
                    # SDK の外部パラメータの回転は列優先。方向なので並進は使わない。
                    extrinsics = profile.get_extrinsics_to(color)
                    self.rotation = np.array(extrinsics.rotation).reshape(3, 3, order="F")
                    return
        raise ArmError("接続した RealSense に 63 Hz の加速度ストリームが見つかりません")

    def __enter__(self):
        self.sensor.open(self.profile)
        try:
            self.sensor.start(self.queue)
        except Exception:
            self.sensor.close()
            raise
        return self

    def __exit__(self, *_):
        try:
            self.sensor.stop()
        finally:
            self.sensor.close()

    def down_in_camera(self):
        # 移動中のフレームは捨て、停止確認後に取得した 24 サンプルだけを使う。
        for _ in range(64):
            if not self.queue.poll_for_frame():
                break
        samples = []
        for _ in range(24):
            frame = self.queue.wait_for_frame(1000).as_motion_frame()
            data = frame.get_motion_data()
            samples.append([data.x, data.y, data.z])
        values = np.asarray(samples)
        mean = np.mean(values, axis=0)
        if (not np.isfinite(values).all() or not 8.5 <= np.linalg.norm(mean) <= 11
                or np.max(np.linalg.norm(values - mean, axis=1)) > 0.5):
            raise ArmError(f"IMU の加速度が静止時の重力として安定していません"
                           f"（平均ノルム {np.linalg.norm(mean):.3f} m/s²、"
                           f"最大変動 {np.max(np.linalg.norm(values-mean,axis=1)):.3f} m/s²）")
        down = -self.rotation @ mean
        return down / np.linalg.norm(down)


def stable_pose(arm):
    first = None
    for _ in range(3):
        arm.check_error()
        pose = finite_vector(arm.client.get_coords(), 6)
        if pose is None or arm.client.is_moving() != 0:
            raise ArmError("停止中のフランジ座標を確認できません")
        if first is None:
            first = pose
        elif (np.linalg.norm(pose[:3] - first[:3]) > 0.5
              or orientation_error(pose[3:], first[3:]) > 0.5):
            raise ArmError("フランジ姿勢が安定していません")
        sleep(0.1)
    return pose


def level_camera(arm, mount_rotation, gravity_sensor, execute):
    start = stable_pose(arm)
    floor = arm.gripper_tip(start)[2] - 8.0
    command_rotation = rotation_from_rpy(start[3:])
    for attempt in range(4):
        actual = stable_pose(arm)
        camera_rotation = rotation_from_rpy(actual[3:]) @ mount_rotation
        down_camera = gravity_sensor.down_in_camera() if gravity_sensor is not None else None
        wanted = BASE_DOWN if down_camera is None else camera_rotation @ down_camera
        optical_axis = camera_rotation[:, 2]
        tilt = angle_between(optical_axis, wanted)
        source = "取付設定とアーム姿勢" if down_camera is None else "D435i の加速度"
        print(f"カメラ光軸と真下の差 {tilt:.2f}°（{source}）", flush=True)
        if tilt <= LEVEL_TOLERANCE_DEG:
            return actual
        if tilt > MAX_LEVEL_CORRECTION_DEG:
            raise ArmError("真下への補正が 15° を超えました。カメラの取付とサーチ姿勢を確認してください")
        if attempt == 3:
            raise ArmError("カメラ光軸を真下に合わせられませんでした")
        correction = align_vectors(optical_axis, wanted)
        # 直前の指令に停止後の残差を加え、同じ指令を繰り返すのを避ける。
        command_rotation = correction @ command_rotation
        command_rpy = rpy_from_rotation(command_rotation)
        if orientation_error(command_rpy, start[3:]) > MAX_LEVEL_CORRECTION_DEG + 5:
            raise ArmError("カメラを真下に合わせる累積の指令角が 20° を超えました")
        commanded = np.r_[start[:3], command_rpy]
        if not execute:
            arm.check_linear_path(commanded, "カメラを真下に向ける回転")
            print(f"回転予定のフランジ姿勢 {commanded.round(2).tolist()}")
            print("光軸を合わせた後に LEGO の位置を取得します。実動作には --execute を指定してください")
            return None
        arm.measured_linear(commanded, commanded, floor, "サーチ高さでカメラを真下に向ける")


def locate_and_move(arm, camera, gravity_sensor, camera_to_flange, tool_tip, args):
    surveyed = level_camera(arm, camera_to_flange[:3, :3], gravity_sensor, args.execute)
    if surveyed is None:
        return
    # 既存の YOLO・色・整列深度を再利用。光軸を合わせて停止してから座標を確定する。
    target = camera.locate()
    pose = stable_pose(arm)
    if (np.linalg.norm(pose[:3] - surveyed[:3]) > 0.5
            or orientation_error(pose[3:], surveyed[3:]) > 0.5):
        raise ArmError("LEGO の撮影中にフランジ姿勢が変わりました")
    down = gravity_sensor.down_in_camera() if gravity_sensor is not None else None
    if down is not None and angle_between(OPTICAL_FORWARD, down) > LEVEL_TOLERANCE_DEG:
        raise ArmError("LEGO 撮影後に IMU が光軸の傾きを検出しました")
    lego, tip_target, command = hover_goal(
        pose, camera_to_flange, target.camera_mm, tool_tip, args.hover_mm, down
    )
    floor = lego[2] + args.hover_mm / 2
    if min(arm.gripper_tip(pose)[2], arm.gripper_tip(command)[2]) <= floor:
        raise ArmError("直線移動に必要な LEGO 上方の余裕を確認できません")
    print(f"LEGO のカメラ座標 [mm] {target.camera_mm.round(2).tolist()}")
    print(f"LEGO のベース座標 [mm] {lego.round(2).tolist()}")
    print(f"真上の爪先目標 [mm] {tip_target.round(2).tolist()}")
    print(f"一回のフランジ移動量 XYZ [mm] {(command[:3] - pose[:3]).round(2).tolist()}", flush=True)
    if not args.execute:
        arm.check_linear_path(command, "LEGO 真上への直線移動")
        print("真上までの逆運動学を確認しました。実動作には --execute を指定してください")
        return
    # サーボへ送る移動指令は 1 回。移動中の監視や停止後の読取りでは再指令しない。
    arm.measured_linear(command, command, floor, "LEGO 真上への直線移動")
    settled = stable_pose(arm)
    residual = arm.gripper_tip(settled) - tip_target
    print(f"停止後の爪先目標との差 XYZ [mm] {residual.round(2).tolist()}", flush=True)
    if arm.gripper_tip(settled)[2] < floor or np.linalg.norm(residual) > 5:
        raise ArmError("爪先が真上の目標から 5 mm 以内に入りませんでした")
    print("LEGO の真上で停止しました")


def arguments(use_imu):
    mode = "IMU あり" if use_imu else "IMU なし"
    parser = argparse.ArgumentParser(description=f"LEGO の真上まで一度の直線移動で接近する ({mode})")
    parser.add_argument("--execute", action="store_true", help="アームを動かす。省略時は読取りと経路確認")
    parser.add_argument("--part-offset-mm", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="既存の爪先から後付けパーツ先端までのフランジ XYZ [mm]。先端側は +Z")
    parser.add_argument("--hover-mm", type=float, default=config.APPROACH_HEIGHT_MM,
                        help="LEGO 上面から爪先までの高さ [mm]。既定は config.py の APPROACH_HEIGHT_MM")
    args = parser.parse_args()
    if args.execute and args.part_offset_mm is None:
        parser.error("実動作では後付け寸法を --part-offset-mm X Y Z で指定してください")
    if args.part_offset_mm is not None and finite_vector(args.part_offset_mm, 3) is None:
        parser.error("後付け寸法に有限の数値を指定してください")
    if not math.isfinite(args.hover_mm) or args.hover_mm <= 0:
        parser.error("真上で止まる高さは正の値にしてください")
    return args


def main(use_imu):
    args = arguments(use_imu)
    try:
        camera_to_flange = rigid_transform(config.CAMERA_TO_FLANGE, "CAMERA_TO_FLANGE")
        part = np.zeros(3) if args.part_offset_mm is None else np.array(args.part_offset_mm)
        tool_tip = required_vector("GRIPPER_TIP_FROM_FLANGE_MM", 3) + part
        if tool_tip[2] <= 0:
            raise ValueError("補正後の爪先 Z はフランジの先端側を正にしてください")
        print(f"補正後の爪先オフセット XYZ [mm] {tool_tip.tolist()}", flush=True)

        from camera_controller import CameraController

        with ArmController("execute" if args.execute else "plan") as arm:
            arm.check_ready()
            arm.gripper_tip_offset = tool_tip
            angles = finite_vector(arm.client.get_angles(), 6)
            if angles is None or np.max(np.abs(angles - arm.poses["SEARCH_ANGLES"])) > SEARCH_START_TOLERANCE_DEG:
                raise ArmError("設定済みのサーチ姿勢付近で停止した状態から実行してください")
            camera = CameraController(config.TARGET_COLOR, config.TARGET_SHAPE)
            with camera:
                use_gravity = GravitySensor(camera.pipeline.get_active_profile()) if use_imu else nullcontext()
                with use_gravity as gravity_sensor, (arm_motion(arm) if args.execute else nullcontext()):
                    locate_and_move(arm, camera, gravity_sensor, camera_to_flange, tool_tip, args)
    except (RuntimeError, OSError, ValueError) as error:
        print(f"処理を中断しました。{error}", file=sys.stderr)
        return 1
    return 0
