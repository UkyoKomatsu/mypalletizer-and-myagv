"""Pure A0 diagnostics; no devices, controller, calibration edits, or pose gates."""
from __future__ import annotations

import numpy as np

from camera_geometry import camera_to_base


def vector(value, n):
    v = np.asarray(value, dtype=float)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError(f"Expected {n} finite numbers")
    return v


def flange_transform(pose):
    """Controller convention Rz(yaw)*Ry(pitch)*Rx(roll), mm/degrees."""
    pose = vector(pose, 6)
    x, y, z = np.radians(pose[3:])
    a, b, c = np.sin([x, y, z])
    d, e, f = np.cos([x, y, z])
    t = np.eye(4)
    t[:3, :3] = [[f*e, f*b*a-c*d, f*b*d+c*a],
                 [c*e, c*b*a+f*d, c*b*d-f*a], [-b, e*a, e*d]]
    t[:3, 3] = pose[:3]
    return t


def _comparison(nominal, readback):
    xyz = readback - nominal
    return dict(nominal=nominal.tolist(), readback=readback.tolist(),
                readback_minus_nominal=xyz.tolist(), norm_mm=float(np.linalg.norm(xyz)))


def compare_pose_paths(nominal_fk_mm_deg, readback_mm_deg, mount_camera_to_flange,
                       tip_from_flange_mm, point_camera_mm=None):
    """Compare two transforms using the same mount/tip. Neither is independent truth."""
    fn, fa = [flange_transform(p) for p in (nominal_fk_mm_deg, readback_mm_deg)]
    tip = np.r_[vector(tip_from_flange_mm, 3), 1.]
    cn, ca = [camera_to_base(f, mount_camera_to_flange) for f in (fn, fa)]
    n, a = cn[:3, 2], ca[:3, 2]
    delta_deg = np.degrees(np.arctan2(np.linalg.norm(np.cross(n, a)), n @ a))
    data = dict(flange_xyz_mm=_comparison(fn[:3, 3], fa[:3, 3]),
                tip_xyz_mm=_comparison((fn @ tip)[:3], (fa @ tip)[:3]),
                camera_position_mm=_comparison(cn[:3, 3], ca[:3, 3]),
                camera_optical_axis=dict(nominal=n.tolist(), readback=a.tolist(),
                                         angle_between_deg=float(delta_deg)))
    if point_camera_mm is not None:
        point = np.r_[vector(point_camera_mm, 3), 1.]
        data["same_camera_point_mapped_to_base_mm"] = _comparison((cn @ point)[:3], (ca @ point)[:3])
    return data
