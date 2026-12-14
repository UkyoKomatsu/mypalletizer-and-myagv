"""サーチ画像と深度から中央把持の目標を確定する。"""

from dataclasses import replace
from time import sleep

import cv2
import numpy as np

import config
from arm_controller import (
    ArmError, OutOfReach, grasp_geometry, limits_exceeded, orientation_error,
    required_vector, rotation_from_rpy, wrap,
)
from grasp_feedback import STUD_SPACING_MM, horizontal_points
from lego_hover import GravitySensor, stable_pose


TABLE_CLEARANCE_MM = 8.
SURVEY_SAMPLE_COUNT = 7
SURVEY_CENTER_SPREAD_MM = 2.
SURVEY_ANGLE_SPREAD_DEG = 3.


def top_geometry(target, depth_frame, gravity, shape):
    """上面と水平な座標系で外形を矩形に当てはめ、両端の中点を求める。"""
    contour = target.contour
    depth_image = np.asanyarray(depth_frame.get_data())
    height, width = depth_image.shape
    intr = depth_frame.profile.as_video_stream_profile().get_intrinsics()
    x, y, w, h = cv2.boundingRect(contour)
    if min(x, y, width - x - w, height - y - h) < 3:
        raise ValueError("LEGO の全体が画像に入っていません")
    region = np.zeros(depth_image.shape, np.uint8)
    cv2.drawContours(region, [contour], 0, 1, cv2.FILLED)
    valid_depth = depth_image > 0

    def surface_samples(mask):
        v, u = np.nonzero(mask & valid_depth)
        ray_down = (gravity[0] * (u - intr.ppx) / intr.fx
                    + gravity[1] * (v - intr.ppy) / intr.fy + gravity[2])
        return depth_image[v, u] * depth_frame.get_units() * 1000 * ray_down

    surface = surface_samples(region > 0)
    first_height = target.camera_mm @ gravity
    surface = surface[np.abs(surface - first_height) <= 5.]
    if len(surface) < 80:
        raise ValueError("LEGO 上面の深度が不足しています")
    top = float(np.median(surface))

    right = np.array([1., 0., 0.]) - gravity[0] * gravity
    right /= np.linalg.norm(right)
    basis = np.column_stack((right, np.cross(gravity, right)))
    plane = horizontal_points(contour[:, 0, :], intr, gravity, top)
    rectangle = cv2.minAreaRect((plane @ basis).astype(np.float32))
    short, long = sorted(rectangle[1])
    expected_short = STUD_SPACING_MM * 2
    expected_long = STUD_SPACING_MM * (4 if shape == "LEGO_2_4" else 2)
    if not (.80 * expected_short <= short <= 1.15 * expected_short
            and .80 * expected_long <= long <= 1.15 * expected_long):
        error = ValueError(f"LEGO の上面全体の輪郭を確認できません（{short:.1f} × {long:.1f} mm）")
        error.measured_size_mm = (short, long)
        raise error
    corners = cv2.boxPoints(rectangle)
    edges = np.roll(corners, -1, axis=0) - corners
    long_edge = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    long_axis = long_edge / np.linalg.norm(long_edge)
    axes = np.column_stack((long_axis, [-long_axis[1], long_axis[0]]))
    # 等間隔の輪郭を使って両側の位置を推定し、少数の飛び出した画素を除く。
    perimeter = np.zeros_like(region)
    cv2.drawContours(perimeter, [contour], 0, 1, 1)
    v, u = np.nonzero(perimeter)
    outline = horizontal_points(np.column_stack((u, v)), intr, gravity, top) @ basis @ axes
    sides = np.percentile(outline, [6., 94.], axis=0)
    center = basis @ axes @ np.mean(sides, axis=0) + gravity * top
    direction = basis @ long_edge
    ends = center + np.array([-.25, .25])[:, None] * direction
    rays = ends / ends[:, 2, None]
    pixel = (round(intr.ppx + intr.fx * center[0] / center[2]),
             round(intr.ppy + intr.fy * center[1] / center[2]))

    inner = cv2.dilate(region, np.ones((17, 17), np.uint8))
    outer = cv2.dilate(region, np.ones((69, 69), np.uint8))
    table = surface_samples((outer > 0) & (inner == 0)) - top
    histogram, edges = np.histogram(table, np.arange(10., 41., 1.))
    table = table[np.abs(table - (edges[np.argmax(histogram)] + .5)) <= 2.]
    if len(table) < 150:
        raise ValueError("LEGO 周辺の作業面までの深度を確認できません")
    return replace(target, pixel=pixel, camera_mm=center, edge_rays=rays,
                   thickness_mm=float(np.median(table)), measured_size_mm=(short, long))


def combine_survey(observations, gravity, shape):
    centers = np.asarray([item.camera_mm for item in observations])
    thicknesses = np.asarray([item.thickness_mm for item in observations])
    if np.ptp(thicknesses) > 3.:
        raise ValueError("作業面までの高さが安定しません")
    center = np.median(centers, axis=0)
    axes = []
    for target in observations:
        rays = target.edge_rays
        direction = np.diff(rays / (rays @ gravity)[:, None], axis=0)[0]
        axes.append(direction / np.linalg.norm(direction))
    ref = axes[0]
    side = np.cross(gravity, ref)
    period = 180. if shape == "LEGO_2_4" else 90.
    angles = np.asarray([wrap(np.degrees(np.arctan2(axis @ side, axis @ ref)), period) for axis in axes])
    if np.ptp(angles) > SURVEY_ANGLE_SPREAD_DEG:
        raise ValueError("LEGO 上面の長辺の向きが安定しません")
    angle = np.radians(np.median(angles))
    axis = np.cos(angle) * ref + np.sin(angle) * side
    endpoints = center + np.array([-12., 12.])[:, None] * axis
    pixel = tuple(np.rint(np.median([target.pixel for target in observations], axis=0)).astype(int))
    return replace(observations[len(observations)//2], pixel=pixel, camera_mm=center,
                   edge_rays=endpoints / endpoints[:, 2, None],
                   thickness_mm=float(np.median(thicknesses)))


def observe_center(camera, arm, seed, *, on_frame=None, max_imu_windows=1):
    """Return the stopped RGB-D observation without any arm-frame correction."""
    if not isinstance(max_imu_windows,int) or not 1<=max_imu_windows<=5:
        raise ValueError('IMU retry count must be between one and five')
    pose = stable_pose(arm)
    with camera:
        if on_frame is not None and hasattr(on_frame, "on_profile"):
            on_frame.on_profile(camera.pipeline.get_active_profile())
        with GravitySensor(camera.pipeline.get_active_profile()) as sensor:
            for attempt in range(max_imu_windows):
                try:
                    gravity = sensor.down_in_camera()
                    break
                except ArmError as error:
                    if not str(error).startswith('IMU の加速度'):
                        raise
                    if on_frame is not None and hasattr(on_frame,'on_imu_failure'):
                        on_frame.on_imu_failure(attempt+1,str(error))
                    if attempt+1==max_imu_windows:
                        raise
                    stable_pose(arm)
                    sleep(.5)
            target = camera.locate(refine=lambda item, depth: top_geometry(item, depth, gravity, camera.shape),
                                   stability_mm=SURVEY_CENTER_SPREAD_MM, sample_count=SURVEY_SAMPLE_COUNT,
                                   combine=lambda items: combine_survey(items, gravity, camera.shape),
                                   on_frame=on_frame)
    arm.search_angles(previous=seed)
    after = stable_pose(arm)
    if np.linalg.norm(after[:3] - pose[:3]) > .5 or orientation_error(after[3:], pose[3:]) > .5:
        raise ArmError("サーチ画像の撮影中にアームの姿勢が変わりました")

    return pose,target,gravity


def survey_center(camera, arm, seed, *, on_frame=None):
    pose,target,gravity=observe_center(camera,arm,seed,on_frame=on_frame)
    transform=arm.camera_at_pose(pose)
    if on_frame is not None and hasattr(on_frame,'on_geometry'):
        on_frame.on_geometry(pose,target,gravity,transform)
    center, grasp = grasp_geometry(target, transform, arm.grasp_rpy, arm.grasp_offset, camera.shape)
    depth = min(arm.grasp_depth_mm, target.thickness_mm - TABLE_CLEARANCE_MM)
    if depth < 4.:
        raise ArmError("作業面までの間隔を保てる把持深さを確保できません")
    grasp[2] += arm.grasp_depth_mm - depth
    print(f"サーチの {SURVEY_SAMPLE_COUNT} フレームで確定した上面中心 [mm] {center.round(2).tolist()}、"
          f"実測高さ {target.thickness_mm:.1f} mm、把持深さ {depth:.1f} mm", flush=True)
    floor = center[2] - target.thickness_mm + TABLE_CLEARANCE_MM - 2.
    return pose, grasp, floor, depth


def plan_center(arm, pose, grasp, depth, seed, flip):
    candidates = []
    errors = []
    bias = required_vector("CENTER_APPROACH_JOINT_BIAS_DEG", 6)
    lead = required_vector("CENTER_APPROACH_LEAD_XY_MM", 2)
    if np.max(np.abs(bias)) > 4.:
        raise ValueError("接近時の関節校正値を確認してください")
    if np.linalg.norm(lead) > 2.:
        raise ValueError("下降時の横ずれに対する接近校正値を確認してください")
    for turn in ((180.,) if flip else (0., 180.)):
        goal = grasp.copy()
        goal[5] = wrap(goal[5] + turn)
        try:
            plan = arm.plan(goal, seed, search_pose=pose, separate_rotation=False,
                            approach_travel_mm=config.CENTER_APPROACH_CLEARANCE_MM + depth)
            if np.any(lead):
                approach = plan.approach_pose.copy()
                approach[:2] += lead
                approach_angles = arm.solve(approach, plan.approach_angles, "垂直下降のための接近姿勢")
                plan = replace(plan, approach_pose=approach, approach_angles=approach_angles)
            approach_floor = arm.gripper_tip(plan.approach_pose)[2] - 10.
            command = plan.approach_angles + bias
            if limits_exceeded(command, "angles"):
                raise OutOfReach("校正を含めた接近姿勢が関節の範囲外です")
            if not arm.tip_joint_path_above(seed, command - seed, approach_floor, "真上への移動"):
                raise OutOfReach("真上への移動経路で爪先が下がりすぎます")
        except OutOfReach as error:
            errors.append(error)
            continue
        candidates.append((np.max(np.abs(command - seed)), replace(plan, approach_angles=command)))
    if not candidates:
        raise errors[-1]
    return min(candidates, key=lambda candidate: candidate[0])[1]
