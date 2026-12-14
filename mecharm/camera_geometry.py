"""Rigid camera geometry. Distances are mm; no device access."""
import json
from pathlib import Path
import numpy as np

MODEL = 'rigid_flange_camera_v1'


def checked_transform(value):
    t=np.asarray(value,dtype=float)
    if (t.shape!=(4,4) or not np.isfinite(t).all() or not np.allclose(t[3],[0,0,0,1])
            or not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-4)
            or not np.isclose(np.linalg.det(t[:3,:3]),1.,atol=1e-4)):
        raise ValueError('Expected a finite rigid 4x4 camera transform')
    return t.copy()


def camera_to_base(flange_to_base, camera_to_flange):
    return checked_transform(flange_to_base) @ checked_transform(camera_to_flange)


def load_mount(default, calibration_file=None):
    if calibration_file is None:
        return checked_transform(default)
    data=json.loads(Path(calibration_file).read_text(encoding='utf-8'))
    if data.get('model')!=MODEL or data.get('validated') is not True:
        raise ValueError('Camera calibration has not passed independent pose validation')
    return checked_transform(data['camera_to_flange'])


def mapped_points(flange_poses, camera_points, mount):
    poses=np.asarray(flange_poses,dtype=float);points=np.asarray(camera_points,dtype=float)
    if poses.ndim!=3 or poses.shape[1:]!=(4,4) or points.shape!=(len(poses),3):
        raise ValueError('Expected N flange transforms and N camera points')
    if not np.isfinite(poses).all() or not np.isfinite(points).all():
        raise ValueError('Non-finite calibration observation')
    for pose in poses:checked_transform(pose)
    mount=checked_transform(mount)
    local=points@mount[:3,:3].T+mount[:3,3]
    return np.einsum('nij,nj->ni',poses[:,:3,:3],local)+poses[:,:3,3]


def fit_stationary_target(flange_poses, camera_points, initial):
    """Fit one mount and one stationary target using TRAINING observations only.

    Independent poses must be validated separately. A low training residual is
    not sufficient to accept the calibration.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    poses=np.asarray(flange_poses,dtype=float);points=np.asarray(camera_points,dtype=float)
    initial=checked_transform(initial)
    if len(poses)<6:raise ValueError('At least six training poses are required')
    first=mapped_points(poses,points,initial)
    x0=np.r_[Rotation.from_matrix(initial[:3,:3]).as_rotvec(),initial[:3,3],np.median(first,axis=0)]
    def mount(x):
        t=np.eye(4);t[:3,:3]=Rotation.from_rotvec(x[:3]).as_matrix();t[:3,3]=x[3:6]
        return t
    def residual(x):return (mapped_points(poses,points,mount(x))-x[6:9]).ravel()
    result=least_squares(residual,x0,loss='soft_l1',f_scale=1.5,x_scale='jac',max_nfev=2000)
    jac=result.jac
    norms=np.linalg.norm(jac,axis=0)
    if np.any(norms<1e-10):raise ValueError('Calibration poses do not constrain the mount')
    singular=np.linalg.svd(jac/norms,compute_uv=False)
    if singular[-1]/singular[0]<1e-4:
        raise ValueError('Calibration poses are degenerate; vary orientation and image/depth position')
    fitted=mount(result.x)
    if not result.success or np.linalg.norm(fitted[:3,3])>200.:
        raise ValueError('Fitted camera mount is outside the supported physical range')
    errors=np.linalg.norm(mapped_points(poses,points,fitted)-result.x[6:9],axis=1)
    return dict(model=MODEL,validated=False,camera_to_flange=fitted.tolist(),target_base_mm=result.x[6:9].tolist(),
                training_rms_mm=float(np.sqrt(np.mean(errors**2))),training_max_mm=float(max(errors)),
                normalized_jacobian_singular_values=singular.tolist(),training_count=len(poses))
