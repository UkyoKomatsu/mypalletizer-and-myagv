"""D435i を使い、接近点で爪先と LEGO の相対位置を確認する。"""

from dataclasses import replace

import cv2
import numpy as np
import pyrealsense2 as rs

import config
from arm_controller import (
    ArmError, OutOfReach, RPY_TOLERANCE_DEG, finite_vector, orientation_error,
    rotation_from_rpy, rpy_from_rotation, wrap,
)
from camera_controller import HSV_RANGES
from lego_hover import GravitySensor, align_vectors, stable_pose


# この治具を開いた状態で左右の爪先をステレオ測定した値。単位は mm。
JAW_IN_COLOR = np.array([43.0, 3.05, 8.1])
STUD_SPACING_MM = 16.1


class TargetNotVisible(ArmError):
    pass


class OccludedTarget(TargetNotVisible):
    pass


def horizontal_points(pixels, intr, gravity, distance):
    rays = np.c_[(pixels[:, 0] - intr.ppx) / intr.fx,
                 (pixels[:, 1] - intr.ppy) / intr.fy, np.ones(len(pixels))]
    return rays * (distance / (rays @ gravity))[:, None]


def locate_near(frame, color, shape, gravity, depth_scale, *, gripper_center_camera=None, jaw_axis_camera=None):
    image = np.asanyarray(frame.get_color_frame().get_data())
    depth_frame = frame.get_depth_frame()
    intr = depth_frame.profile.as_video_stream_profile().get_intrinsics()
    depth = np.asanyarray(depth_frame.get_data()) * depth_scale * 1000
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lower, upper in HSV_RANGES[color]:
        mask |= cv2.inRange(hsv, lower, upper)
    mask[416:] = 0
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise TargetNotVisible("接近点で LEGO の輪郭を確認できません")
    contour = max(contours, key=cv2.contourArea)
    clipped = np.max(contour[:, 0, 1]) >= 405
    boundary = horizontal_points(contour[:, 0, :], intr, gravity, 1.)
    right = np.array([1., 0., 0.]) - gravity[0] * gravity
    right /= np.linalg.norm(right)
    basis = np.column_stack((right, np.cross(gravity, right)))
    rect = cv2.minAreaRect((boundary @ basis).astype(np.float32))
    corners = cv2.boxPoints(rect)
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    if min(lengths) <= 0:
        raise TargetNotVisible("接近点の LEGO 輪郭が細すぎます")
    directions = (edges / lengths[:, None]) @ basis.T
    jaw_reference=JAW_IN_COLOR if jaw_axis_camera is None else np.asarray(jaw_axis_camera)
    jaw = jaw_reference - gravity * (jaw_reference @ gravity)
    jaw_axis = int(np.argmax(np.abs(directions @ jaw)))
    other_axis = (jaw_axis + 1) % 4
    preferred_short = jaw_axis if config.GRIPPER_CLOSE_DIRECTION == "short" else other_axis
    width_from_studs = 2 * STUD_SPACING_MM - .5
    region = np.zeros_like(mask)
    cv2.drawContours(region, [contour], 0, 1, cv2.FILLED)
    y, x = np.nonzero(region & (depth >= 85) & (depth <= 232))
    scale = (gravity[0] * (x - intr.ppx) / intr.fx
             + gravity[1] * (y - intr.ppy) / intr.fy + gravity[2])
    distance = depth[y, x] * scale
    expected_length = STUD_SPACING_MM * (4 if shape == "LEGO_2_4" else 2)
    candidates = []
    for short in (preferred_short, (preferred_short + 1) % 4):
        long = (short + 1) % 4
        estimated_height = width_from_studs / lengths[short]
        surface = distance[np.abs(distance - estimated_height) <= 12.]
        if len(surface) >= 150:
            height = float(np.median(surface))
        elif clipped and short == preferred_short and 105 <= estimated_height <= 180:
            # 爪の近くで深度が欠ける場合は、見えている短辺の実測済み寸法を使う。
            height = estimated_height
        else:
            continue
        width, length = lengths[[short, long]] * height
        if 23 <= width <= 39 and expected_length * .42 <= length <= expected_length * 1.16:
            mismatch = abs(width - width_from_studs) + abs(length - expected_length)
            candidates.append((mismatch, height, long, length, width))
    if not candidates:
        if clipped:
            raise OccludedTarget("爪で LEGO の輪郭の一部が隠れています")
        raise TargetNotVisible("接近点で LEGO 上面の深度と寸法を確認できません")
    _, height, long, length, _ = min(candidates)
    axis = directions[long]
    center = (basis @ np.asarray(rect[0]) + gravity) * height
    if length < expected_length - 3 and abs(axis[1]) > .6:
        # 画像下側の爪で隠れた長さを、見えている端から補う。
        center += axis * np.sign(axis[1]) * (expected_length - length) / 2
    desired = np.cross(gravity, axis) if config.GRIPPER_CLOSE_DIRECTION == "short" else axis
    yaw = wrap(np.degrees(np.arctan2(-gravity @ np.cross(jaw, desired), jaw @ desired)),
               180 if shape == "LEGO_2_4" else 90)
    gripper_center=config.GRIPPER_CENTER_IN_COLOR_MM if gripper_center_camera is None else gripper_center_camera
    return center - np.asarray(gripper_center), yaw


def measure(color, shape, *, gripper_center_camera=None, jaw_axis_camera=None):
    pipeline = rs.pipeline()
    streams = rs.config()
    streams.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    streams.enable_stream(rs.stream.depth, 424, 240, rs.format.z16, 30)
    profile = pipeline.start(streams)
    try:
        with GravitySensor(profile) as imu:
            align = rs.align(rs.stream.color)
            gravity = imu.down_in_camera()
            scale = profile.get_device().first_depth_sensor().get_depth_scale()
            samples = []
            last_error = None
            for index in range(14):
                frames = align.process(pipeline.wait_for_frames(1800))
                if index < 8 or not frames.get_color_frame() or not frames.get_depth_frame():
                    continue
                try:
                    samples.append(locate_near(frames, color, shape, gravity, scale,
                        gripper_center_camera=gripper_center_camera,jaw_axis_camera=jaw_axis_camera))
                except TargetNotVisible as error:
                    last_error = error
            if len(samples) < 3:
                if isinstance(last_error, OccludedTarget):
                    raise last_error
                if last_error is not None:
                    raise TargetNotVisible(f"接近点の再検出が安定しません。{last_error}") from last_error
                raise ArmError("接近点のカラー映像と深度フレームを確認できません")
            return np.median([point for point, _ in samples], axis=0), float(np.median([yaw for _, yaw in samples])), gravity
    finally:
        pipeline.stop()


def reachable_approach_rpy(arm, rpy, approach_tip, lego):
    seed = finite_vector(arm.client.get_angles(), 6)
    if seed is None:
        raise ArmError("接近補正の前に関節角を取得できません")
    down = rotation_from_rpy(rpy)[:, 2]
    radial = lego.copy()
    radial[2] = 0.
    radial_length = np.linalg.norm(radial)
    target = lego - np.array([0., 0., arm.grasp_depth_mm])
    last_error = None
    for tilt in (0., 3.5, 5.):
        candidate = rpy
        if tilt:
            if radial_length < 1:
                break
            sine, cosine = np.sin(np.radians(tilt)), np.cos(np.radians(tilt))
            axis = radial / radial_length * sine + np.array([0., 0., -cosine])
            candidate = rpy_from_rotation(align_vectors(down, axis) @ rotation_from_rpy(rpy))
        try:
            approach_q = arm.solve(arm.flange_for_tip(approach_tip, candidate), seed, "接近画像での補正先")
            arm.solve(arm.flange_for_tip(target, candidate), approach_q, "接近画像で求めた把持点")
        except OutOfReach as error:
            last_error = error
            continue
        if tilt:
            print(f"到達可能なように爪先の軸を外側へ {tilt:g}° 傾けます", flush=True)
        return candidate
    raise last_error or OutOfReach("接近画像で求めた LEGO の把持点に届きません")


def refine_approach(arm, plan, color, shape):
    bias = None
    for attempt in range(5):
        pose = stable_pose(arm)
        try:
            axis_flange=np.eye(3)[:,0 if config.GRIPPER_CLOSING_AXIS=='x' else 1]
            local_delta, yaw, gravity = measure(color, shape,
                gripper_center_camera=arm.gripper_center_in_camera(pose),
                jaw_axis_camera=arm.camera_to_flange[:3,:3].T@axis_flange)
        except ArmError as error:
            if attempt:
                raise
            tip = arm.gripper_tip(pose)
            offset = np.array([0., 0., 12.])
            if isinstance(error, OccludedTarget):
                axis = arm.camera_at_pose(pose)[:2, 1]
                offset[:2] = 22. * axis / np.linalg.norm(axis)
            print("LEGO が見える高さと位置に移って再撮影します", flush=True)
            steps = arm.tip_move_splits(tip + offset, pose[3:])
            for fraction in np.arange(1, steps + 1) / steps:
                _, bias = arm.move_tip_level(tip + fraction * offset, pose[3:], tip[2]-3,
                                             "再撮影前の移動", bias)
            continue
        after = stable_pose(arm)
        if np.linalg.norm(after[:3] - pose[:3]) > .8 or orientation_error(after[3:], pose[3:]) > .7:
            raise ArmError("再検出中にフランジが動きました")
        rotation = arm.camera_at_pose(after)[:3,:3]
        delta = rotation @ local_delta
        horizontal = np.linalg.norm(delta[:2])
        tip = arm.gripper_tip(after)
        lego = tip + delta
        print(f"接近画像からの爪先差 XYZ [mm] {delta.round(2).tolist()}、短辺方向の差 {yaw:.2f}°", flush=True)
        print(f"接近画像で求めた LEGO 上面 ベース XYZ [mm] {lego.round(2).tolist()}", flush=True)
        max_yaw = 90. if -delta[2] >= 26 else 20.
        if not 17 <= -delta[2] <= 70 or horizontal > 42 or abs(yaw) > max_yaw:
            raise ArmError("画像から求めた LEGO が接近補正の範囲を外れています")
        offset = np.r_[delta[:2], 0.]
        nominal_rpy = np.r_[plan.approach_pose[3:5], wrap(after[5] + yaw)]
        target_rpy = reachable_approach_rpy(arm, nominal_rpy, tip + offset, lego)
        tilt = orientation_error(after[3:], np.r_[target_rpy[:2], after[5]])
        if horizontal <= 4.5 and abs(yaw) <= 4.5 and tilt <= RPY_TOLERANCE_DEG:
            target = lego - np.array([0., 0., arm.grasp_depth_mm])
            return replace(plan, grasp_pose=arm.flange_for_tip(target, target_rpy),
                           approach_pose=arm.flange_for_tip(tip, target_rpy)), bias
        if attempt < 4:
            steps = arm.tip_move_splits(tip + offset, target_rpy)
            rotation_change = wrap(target_rpy - after[3:])
            for fraction in np.arange(1, steps + 1) / steps:
                target = tip + offset * fraction
                rpy = wrap(after[3:] + rotation_change * fraction)
                _, bias = arm.move_tip_level(target, rpy, tip[2]-8, "接近画像で爪先を補正", bias)
    raise ArmError("画像で爪先を LEGO の中心に合わせられませんでした")
