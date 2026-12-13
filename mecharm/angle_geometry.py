"""Geometry for a constant camera-to-target range. No hardware access."""

import math

import numpy as np


def orbit_offset(distance_mm, angle_deg):
    """Return horizontal retreat and camera height change from a nadir view."""
    if not math.isfinite(distance_mm) or distance_mm <= 0:
        raise ValueError("Camera distance must be positive and finite")
    if not math.isfinite(angle_deg) or not 0 <= angle_deg <= 90:
        raise ValueError("Viewing angle must be between 0 and 90 degrees")
    theta = math.radians(angle_deg)
    return distance_mm * math.sin(theta), distance_mm * (math.cos(theta) - 1)


def rotation_z(angle_rad):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def body_displacement(origin, current):
    """Current base origin and heading in the original AGV body frame (metres)."""
    for key in ("frame_id", "child_frame_id"):
        if origin[key] != current[key]:
            raise ValueError("Odometry frame changed: " + key)
    delta = np.array([current["x"] - origin["x"], current["y"] - origin["y"], 0.])
    translation = rotation_z(-origin["yaw"]) @ delta
    yaw = math.atan2(math.sin(current["yaw"] - origin["yaw"]),
                     math.cos(current["yaw"] - origin["yaw"]))
    return translation, yaw


def base_transform(origin, current, arm_to_agv_yaw_deg, arm_origin_agv_mm):
    """Map current arm-base points to the initial arm base, including mounting lever."""
    delta, yaw = body_displacement(origin, current)
    mount = np.asarray(arm_origin_agv_mm, dtype=float)
    if mount.shape != (3,) or not np.isfinite(mount).all():
        raise ValueError("Arm origin in the AGV frame needs three finite millimetre values")
    if not math.isfinite(arm_to_agv_yaw_deg):
        raise ValueError("Arm/AGV mounting yaw must be finite")
    arm_to_agv = rotation_z(math.radians(arm_to_agv_yaw_deg))
    rotation = rotation_z(yaw)
    transform = np.eye(4)
    transform[:3, :3] = arm_to_agv.T @ rotation @ arm_to_agv
    transform[:3, 3] = arm_to_agv.T @ (delta * 1000 + rotation @ mount - mount)
    return transform


def camera_orbit(reference_camera, distance_mm, angle_deg, away_body,
                 arm_to_agv_yaw_deg, current_to_reference):
    """Desired camera pose in the current arm base; optical +Z looks at the target.

    The reference camera must look vertically down. The AGV supplies horizontal
    travel; the arm supplies height and compensates the camera mounting lever.
    Measured AGV displacement, rather than the commanded distance, is used here.
    """
    retreat, dz = orbit_offset(distance_mm, angle_deg)
    away = np.array([*away_body, 0.], dtype=float)
    if not np.isfinite(away).all() or not np.isclose(np.linalg.norm(away), 1.):
        raise ValueError("Away direction must be a unit XY vector")
    away = rotation_z(-math.radians(arm_to_agv_yaw_deg)) @ away
    theta = math.radians(angle_deg)
    axis = np.cross(np.array([0., 0., -1.]), -away)
    skew = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]],
                     [-axis[1], axis[0], 0.]])
    rotation = np.eye(3) + math.sin(theta) * skew + (1 - math.cos(theta)) * (skew @ skew)
    wanted = np.asarray(reference_camera, dtype=float).copy()
    wanted[:3, :3] = rotation @ wanted[:3, :3]
    wanted[:3, 3] += away * retreat + np.array([0., 0., dz])
    return np.linalg.inv(current_to_reference) @ wanted


def transport_pose(pose, transform, rotation_from_rpy, rpy_from_rotation):
    result = np.asarray(pose, dtype=float).copy()
    result[:3] = transform[:3, :3] @ result[:3] + transform[:3, 3]
    result[3:] = rpy_from_rotation(transform[:3, :3] @ rotation_from_rpy(result[3:]))
    return result
