from contextlib import contextmanager
from dataclasses import dataclass
import math
import socket
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from pymycobot import MechArmSocket
from pymycobot.error import calibration_parameters
from pymycobot.robot_info import RobotLimit

import config
from camera_geometry import camera_to_base, load_mount


LIMITS = RobotLimit.robot_limit["MechArmSocket"]
AXES = ("X", "Y", "Z", "Rx", "Ry", "Rz")
HOME_TOLERANCE_DEG = 5.0
JOINT_STOP_STABILITY_DEG = 0.3
SEARCH_TOLERANCE_DEG = 0.5
SEARCH_HAND_CAMERA_TOLERANCE_DEG = 2.5
XYZ_TOLERANCE_MM = 2.0
RPY_TOLERANCE_DEG = 2.0
MAX_ORIENTATION_CORRECTION_DEG = 10.0
ORIENTATION_CORRECTION_ATTEMPTS = 2
ALIGNMENT_POSITION_TOLERANCE_MM = 8.0
CAMERA_APPROACH_POSITION_TOLERANCE_MM = 18.0
CAMERA_APPROACH_HEIGHT_MARGIN_MM = 12.0
MAX_ALIGNMENT_POSITION_CORRECTION_MM = 6.0
GRASP_POSITION_TOLERANCE_MM = 3.0
TIP_DESCENT_STEP_MM = 12.0
TIP_FINAL_DESCENT_MM = 8.0
TIP_FIRST_LIFT_MM = 8.0
TIP_LIFT_STEP_MM = 16.0
TIP_JOINT_STEP_LIMIT_DEG = 22.0
TIP_JOINT_BIAS_LIMIT_DEG = 4.0
GRIPPER_READBACK_TOLERANCE = 5
COLLISION_INHIBIT = Path(__file__).resolve().parents[1]/"ROS2/.angle-runtime/collision_inhibit.json"


class OutOfReach(RuntimeError):
    pass


class ArmError(RuntimeError):
    pass


class ReliableMechArmSocket(MechArmSocket):
    """Use the framed reply reader from the project's mechArm diagnostics."""

    def __init__(self, ip, port):
        super().__init__(ip, port)
        self.calibration_parameters = self.validate_parameters

    @staticmethod
    def validate_parameters(**kwargs):
        kwargs.pop("class_name", None)
        calibration_parameters(class_name="MechArmSocket", **kwargs)

    def connect_socket(self):
        self.reply_buffer = bytearray()
        return socket.create_connection((self.SERVER_IP, self.SERVER_PORT), timeout=5)

    def _read(self, genre, method=None, **kwargs):
        # The robot server can wait longer than the SDK's 0.3 s socket timeout.
        deadline = monotonic() + 1.0
        while True:
            # TCP can split one reply or combine several replies in one recv().
            while len(self.reply_buffer) >= 2:
                start = self.reply_buffer.find(b"\xfe\xfe")
                if start < 0:
                    self.reply_buffer[:] = b"\xfe" if self.reply_buffer[-1:] == b"\xfe" else b""
                    break
                del self.reply_buffer[:start]
                if len(self.reply_buffer) < 3:
                    break
                size = self.reply_buffer[2] + 3
                if size < 5:
                    del self.reply_buffer[0]
                    continue
                if len(self.reply_buffer) < size:
                    break
                if self.reply_buffer[size - 1] != 0xFA:
                    del self.reply_buffer[0]
                    continue
                frame = bytes(self.reply_buffer[:size])
                del self.reply_buffer[:size]
                if frame[3] == genre:
                    return frame

            remaining = deadline - monotonic()
            if remaining <= 0:
                return b""
            self.sock.settimeout(remaining)
            try:
                chunk = self.sock.recv(1024)
            except socket.timeout:
                return b""
            if not chunk:
                raise ConnectionError("mechArm の TCP 接続が切断されました")
            self.reply_buffer.extend(chunk)


def finite_vector(value, length):
    try:
        vector = np.asarray(value, dtype=float)
    except (ValueError, TypeError):
        return None
    return vector if vector.shape == (length,) and np.isfinite(vector).all() else None


def required_vector(name, length):
    vector = finite_vector(getattr(config, name), length)
    if vector is None:
        raise ValueError(f"config.py の {name} に {length} 個の実測値を設定してください")
    return vector


def limits_exceeded(values, key):
    return [
        i for i, (value, low, high) in enumerate(
            zip(values, LIMITS[f"{key}_min"], LIMITS[f"{key}_max"])
        ) if not low <= value <= high
    ]


def wrap(degrees, period=360):
    return (degrees + period / 2) % period - period / 2


def rotation_from_rpy(rpy):
    roll, pitch, yaw = np.radians(rpy)
    sx, sy, sz = np.sin([roll, pitch, yaw])
    cx, cy, cz = np.cos([roll, pitch, yaw])
    return np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ])


def rpy_from_rotation(rotation):
    horizontal = math.hypot(rotation[0, 0], rotation[1, 0])
    pitch = math.atan2(-rotation[2, 0], horizontal)
    if horizontal > 1e-8:
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = 0.0
        yaw = math.atan2(-rotation[0, 1], rotation[1, 1])
    return np.degrees([roll, pitch, yaw])


def orientation_error(actual_rpy, expected_rpy):
    relative = rotation_from_rpy(actual_rpy).T @ rotation_from_rpy(expected_rpy)
    cosine = np.clip((np.trace(relative) - 1) / 2, -1, 1)
    return math.degrees(math.acos(cosine))


def poses_match(actual, expected):
    return (np.linalg.norm(actual[:3] - expected[:3]) <= XYZ_TOLERANCE_MM
            and orientation_error(actual[3:], expected[3:]) <= RPY_TOLERANCE_DEG)


def rigid_transform(value, name):
    transform = np.asarray(value, dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(f"config.py の {name} に校正した 4×4 行列を設定してください")
    rotation = transform[:3, :3]
    if (not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4)):
        raise ValueError(f"{name} の回転または最終行が不正です")
    return transform


def grasp_parameters():
    if config.GRASP_RPY_DEG is not None or config.GRASP_OFFSET_MM is not None:
        rpy = required_vector("GRASP_RPY_DEG", 3)
        if np.any(np.abs(rpy) > 180):
            raise ValueError("GRASP_RPY_DEG は各軸 -180〜180 度で入力してください")
        return rpy, required_vector("GRASP_OFFSET_MM", 3)

    tip = required_vector("GRIPPER_TIP_FROM_FLANGE_MM", 3)
    if tip[2] <= 0:
        raise ValueError("GRIPPER_TIP_FROM_FLANGE_MM の Z は爪側を正にしてください")
    axis = config.GRIPPER_CLOSING_AXIS
    direction = config.GRIPPER_CLOSE_DIRECTION
    if axis not in ("x", "y") or direction not in ("long", "short"):
        raise ValueError("GRIPPER_CLOSING_AXIS と GRIPPER_CLOSE_DIRECTION を設定してください")
    depth = config.GRASP_TIP_DEPTH_MM
    if not math.isfinite(depth) or depth <= 0:
        raise ValueError("GRASP_TIP_DEPTH_MM は LEGO 上面から爪先までの正の距離で設定してください")

    # 基準姿勢では LEGO の長辺がベース X、フランジ +Z は下向き。
    yaw = (90 if axis == "y" else 0) + (90 if direction == "short" else 0)
    rpy = np.array([-180.0, 0, wrap(yaw)])
    offset = np.array([0, 0, -depth]) - rotation_from_rpy(rpy) @ tip
    return rpy, offset


def grasp_geometry(target, transform, rpy, offset, shape):
    rotation, camera_origin = transform[:3, :3], transform[:3, 3]
    lego_base = rotation @ target.camera_mm + camera_origin

    # 画像上の辺を LEGO 上面と同じ高さの水平面に投影する。
    rays = target.edge_rays @ rotation.T
    if np.any(np.abs(rays[:, 2]) < 1e-6):
        raise ArmError("カメラの視線が水平面に近く、LEGO の向きを計算できません")
    distance = (lego_base[2] - camera_origin[2]) / rays[:, 2]
    if np.any(distance <= 0):
        raise ArmError("LEGO の向きを求めるための水平面がカメラの視野にありません")
    edge = distance[1] * rays[1] - distance[0] * rays[0]
    if np.linalg.norm(edge[:2]) < 1:
        raise ArmError("LEGO の向きを求める辺が短すぎます")
    symmetry = 90 if shape == "LEGO_2_2" else 180
    yaw = wrap(math.degrees(math.atan2(edge[1], edge[0])), symmetry)

    # ベース Z 回りに回転させると、同じ RPY 規約では Rz だけが変わる。
    offset_at_yaw = rotation_from_rpy([0, 0, yaw]) @ offset
    grasp_rpy = [rpy[0], rpy[1], wrap(rpy[2] + yaw)]
    return lego_base, np.r_[lego_base + offset_at_yaw, grasp_rpy]


@dataclass(frozen=True)
class PickPlan:
    rotation_pose: np.ndarray
    rotation_angles: np.ndarray
    approach_pose: np.ndarray
    approach_angles: np.ndarray
    grasp_pose: np.ndarray
    grasp_angles: np.ndarray


class ArmController:
    def __init__(self, mode):
        if mode in ("execute", "search") and COLLISION_INHIBIT.exists():
            raise ArmError("衝突後の動作禁止記録があります。実機を停止したまま接触箇所と移動範囲を確認してください")
        self.mode = mode
        self.camera_to_base = None
        self.camera_to_flange = None
        self.camera_geometry_validated = False
        self.validated_camera_mount = None
        names = {
            "search": ("HOME_ANGLES", "SEARCH_ANGLES"),
            "plan": ("SEARCH_ANGLES",),
            "execute": ("HOME_ANGLES", "SEARCH_ANGLES", "STOW_ANGLES"),
        }[mode]
        self.poses = {name: required_vector(name, 6) for name in names}
        for name, angles in self.poses.items():
            invalid = limits_exceeded(angles, "angles")
            if invalid:
                raise ValueError(f"{name} の J{invalid[0] + 1} がジョイント範囲外です")
        if mode in ("plan", "execute"):
            if config.CAMERA_TO_BASE is not None:
                self.camera_to_base = rigid_transform(config.CAMERA_TO_BASE, "CAMERA_TO_BASE")
            else:
                self.camera_to_flange = load_mount(config.CAMERA_TO_FLANGE,
                    getattr(config,"CAMERA_TO_FLANGE_CALIBRATION_FILE",None))
                self.camera_geometry_validated = getattr(config,"CAMERA_TO_FLANGE_CALIBRATION_FILE",None) is not None
                if self.camera_geometry_validated:
                    self.validated_camera_mount = self.camera_to_flange.copy()
            self.grasp_rpy, self.grasp_offset = grasp_parameters()
            if not math.isfinite(config.APPROACH_HEIGHT_MM) or config.APPROACH_HEIGHT_MM <= 0:
                raise ValueError("APPROACH_HEIGHT_MM に正の値を設定してください")
            self.grasp_depth_mm = config.GRASP_TIP_DEPTH_MM if config.GRASP_RPY_DEG is None else 0.0
            self.approach_travel_mm = config.APPROACH_HEIGHT_MM + self.grasp_depth_mm
            tip = finite_vector(config.GRIPPER_TIP_FROM_FLANGE_MM, 3)
            self.gripper_tip_offset = np.zeros(3) if tip is None else tip
        if mode in ("search", "execute"):
            self.validate_motion_settings(mode)

    @staticmethod
    def validate_motion_settings(mode):
        speed_names = ("MOVE_SPEED", "LINEAR_SPEED", "GRIPPER_SPEED") if mode == "execute" else ("MOVE_SPEED",)
        for name in speed_names:
            speed = getattr(config, name)
            if type(speed) is not int or not 1 <= speed <= 100:
                raise ValueError(f"{name} は 1〜100 の整数で入力してください")
        if not math.isfinite(config.MOTION_TIMEOUT_S) or config.MOTION_TIMEOUT_S <= 0:
            raise ValueError("MOTION_TIMEOUT_S に正の値を設定してください")
        if mode == "execute" and (config.GRIPPER_TYPE not in (1, 3, 4)
                or type(config.GRIPPER_OPEN_VALUE) is not int
                or type(config.GRIPPER_CLOSE_VALUE) is not int
                or not 0 <= config.GRIPPER_CLOSE_VALUE <= config.GRIPPER_OPEN_VALUE - 10 <= 90):
            raise ValueError("config.py のグリッパー種別・開閉値を確認してください")

    def __enter__(self):
        self.client = ReliableMechArmSocket(config.ROBOT_IP, config.ROBOT_PORT)
        return self

    def __exit__(self, *_):
        self.client.sock.close()

    def check_error(self):
        error = self.client.get_error_information()
        for _ in range(2):
            if error != -1:
                break
            sleep(.1)
            error = self.client.get_error_information()
        if error != 0:
            raise ArmError(f"アームの状態確認に失敗しました（エラー応答 {error!r}）")

    def check_ready(self):
        moves_arm = self.mode in ("search", "execute")
        if not moves_arm:
            self.check_error()
        if self.mode in ("plan", "execute") and (
            self.client.get_reference_frame() != 0 or self.client.get_end_type() != 0
        ):
            raise ArmError("アームのベース座標・フランジモードを確認してください")
        if self.client.is_moving() != 0:
            raise ArmError("アームが停止していることを確認できません")
        if moves_arm:
            if self.client.is_power_on() != 1 or self.client.is_all_servo_enable() != 1:
                raise ArmError("アームの電源と全サーボの有効状態を確認してください")
            self.clear_startup_joint_error()

    def clear_startup_joint_error(self):
        error = self.client.get_error_information()
        if error == 0:
            return
        if type(error) is not int or error not in range(1, 7):
            raise ArmError(f"起動時に本体エラーが残っています（エラー応答 {error!r}）")

        angles = finite_vector(self.client.get_angles(), 6)
        if angles is None:
            raise ArmError("エラー解除前の現在角度を読み取れません")
        for joint, angle in enumerate(angles, start=1):
            bounds = (self.client.get_joint_min_angle(joint), self.client.get_joint_max_angle(joint))
            # SDK は読み取り失敗時に整数の -1、取得した角度には浮動小数点値を返す。
            if any(type(value) is int and value == -1 for value in bounds):
                raise ArmError(f"J{joint} の本体可動範囲を読み取れません")
            limits = finite_vector(bounds, 2)
            if limits is None or limits[0] > limits[1]:
                raise ArmError(f"J{joint} の本体可動範囲を確認できません")
            low, high = limits
            if not low <= angle <= high:
                raise ArmError(f"J{joint} の現在角度 {angle:.2f}° が可動範囲 {low:g}°〜{high:g}° を超えています")

        if self.client.is_moving() != 0:
            raise ArmError("エラー解除前にアームの停止状態を確認できません")
        self.client.clear_error_information()
        self.check_error()
        print(f"起動時のジョイントエラー {error} を解除しました", flush=True)

    def search_joint_tolerance(self):
        if self.mode == "search" or self.camera_to_flange is not None:
            return SEARCH_HAND_CAMERA_TOLERANCE_DEG
        return SEARCH_TOLERANCE_DEG

    def search_angles(self, previous=None):
        actual = finite_vector(self.client.get_angles(), 6)
        if actual is None or self.client.is_moving() != 0:
            raise ArmError("停止中のジョイント角を読み取れません")
        tolerance = self.search_joint_tolerance()
        error = np.max(np.abs(actual - self.poses["SEARCH_ANGLES"]))
        if error > tolerance:
            raise ArmError(f"サーチポーズの実測角が許容範囲外です（最大差 {error:.2f}°、許容 ±{tolerance:g}°）")
        if previous is not None and np.max(np.abs(actual - previous)) > SEARCH_TOLERANCE_DEG:
            raise ArmError("サーチ開始時からアーム姿勢が変わりました")
        return actual

    def camera_at_search(self):
        flange = finite_vector(self.client.get_coords(), 6)
        if flange is None:
            raise ArmError("カメラ座標変換に必要なフランジ姿勢を取得できません")
        return self.camera_at_pose(flange)

    def camera_at_pose(self, flange):
        if self.camera_to_flange is None:
            return self.camera_to_base.copy()
        flange_to_base = np.eye(4)
        flange_to_base[:3, :3] = rotation_from_rpy(flange[3:])
        flange_to_base[:3, 3] = flange[:3]
        return camera_to_base(flange_to_base, self.camera_to_flange)

    def gripper_center_in_camera(self, flange=None):
        if self.camera_to_flange is not None:
            return (np.linalg.inv(self.camera_to_flange) @ np.r_[self.gripper_tip_offset,1.])[:3]
        if flange is None:
            flange = finite_vector(self.client.get_coords(),6)
        return (np.linalg.inv(self.camera_to_base) @ np.r_[self.gripper_tip(flange),1.])[:3]

    def solve(self, pose, seed, stage):
        invalid = limits_exceeded(pose, "coords")
        if invalid:
            axis = AXES[invalid[0]]
            raise OutOfReach(f"{stage}の {axis} が SDK の座標範囲外です")

        result = self.client.solve_inv_kinematics(pose.tolist(), seed.tolist())
        error = self.client.get_error_information()
        if error == 32 or (isinstance(result, (int, float)) and result == 32 and error == 0):
            raise OutOfReach(f"{stage}の逆運動学に解がありません（コード 32）")
        angles = finite_vector(result, 6)
        if angles is None or error != 0:
            raise ArmError(f"{stage}の逆運動学を確認できません（応答 {result!r}、状態 {error!r}）")
        invalid = limits_exceeded(angles, "angles")
        if invalid:
            raise OutOfReach(f"{stage}の逆運動学解の J{invalid[0] + 1} がジョイント範囲外です")
        verified_pose = finite_vector(self.client.angles_to_coords(angles.tolist()), 6)
        if verified_pose is None:
            raise ArmError(f"{stage}で順運動学の応答を取得できません")
        if not poses_match(verified_pose, pose):
            raise OutOfReach(f"{stage}で逆運動学解が指定座標・姿勢に一致しません")
        return angles

    def check_kinematics(self, angles):
        pose = finite_vector(self.client.get_coords(), 6)
        if pose is None:
            raise ArmError("現在のフランジ座標が取得できません")
        try:
            self.solve(pose, angles, "現在姿勢")
        except OutOfReach as error:
            raise ArmError(f"現在姿勢で逆運動学を確認できません。{error}") from error

    def plan(self, grasp_pose, seed, search_pose=None, *, separate_rotation=True, approach_travel_mm=None):
        if search_pose is None:
            search_pose = self.client.get_coords()
        search_pose = finite_vector(search_pose, 6)
        if search_pose is None:
            raise ArmError("サーチ位置で回転するためのフランジ座標を取得できません")
        rotation_pose = np.r_[search_pose[:3], grasp_pose[3:]] if separate_rotation else search_pose
        rotation_angles = self.solve(rotation_pose, seed, "サーチ位置での回転") if separate_rotation else seed
        travel = self.approach_travel_mm if approach_travel_mm is None else approach_travel_mm
        approach_pose = grasp_pose.copy()
        approach_pose[2] += travel
        approach_angles = self.solve(approach_pose, rotation_angles, "接近点")
        angles = approach_angles
        steps = math.ceil(travel / 10)
        for step in range(1, steps + 1):
            pose = approach_pose + (grasp_pose - approach_pose) * (step / steps)
            stage = "把持点" if step == steps else f"下降経路の点 {step}"
            next_angles = self.solve(pose, angles, stage)
            if np.max(np.abs(angles - next_angles)) > 30:
                raise OutOfReach(f"{stage}でジョイント角が急変するため直線動作を見送ります")
            angles = next_angles
        return PickPlan(rotation_pose, rotation_angles, approach_pose, approach_angles, grasp_pose, angles)

    def settled_home_error(self, home):
        first = None
        max_error = 0.0
        for sample in range(3):
            self.check_error()
            moving = self.client.is_moving()
            actual = finite_vector(self.client.get_angles(), 6)
            if moving not in (0, 1) or actual is None:
                raise ArmError("初期位置付近の停止状態または実測角を確認できません")
            error = float(np.max(np.abs(actual - home)))
            if moving == 1 or error > HOME_TOLERANCE_DEG:
                return None
            if first is None:
                first = actual
            elif np.max(np.abs(actual - first)) > JOINT_STOP_STABILITY_DEG:
                return None
            max_error = max(max_error, error)
            if sample < 2:
                sleep(0.1)
        return max_error

    def move_home(self):
        home = self.poses["HOME_ANGLES"]
        error = self.settled_home_error(home)
        if error is not None:
            print(f"初期位置の付近で安定停止しています（最大差 {error:.2f}°）", flush=True)
            return
        print("初期位置へ移動します", flush=True)
        self.move_angles(home, stage="初期位置", joint_tolerance=HOME_TOLERANCE_DEG)

    def move_search(self):
        print("サーチポーズへ移動します", flush=True)
        self.move_angles(self.poses["SEARCH_ANGLES"], stage="サーチポーズ",
                         joint_tolerance=self.search_joint_tolerance())

    def wait_for_position(self, values, coordinate_mode, *, stage, joint_tolerance=None):
        deadline = monotonic() + config.MOTION_TIMEOUT_S
        missed = 0
        first, samples = None, 0
        last_angles = None
        moving = -1
        while monotonic() < deadline:
            self.check_error()
            moving = self.client.is_moving()
            if joint_tolerance is None:
                position = self.client.is_in_position(values, coordinate_mode)
            else:
                actual = finite_vector(self.client.get_angles(), 6)
                position = -1
                if actual is not None:
                    last_angles = actual
                    error = float(np.max(np.abs(actual - values)))
                    position = int(error <= joint_tolerance)
            if position not in (-1, 0, 1) or moving not in (-1, 0, 1):
                raise ArmError(f"{stage}への移動状態を読み取れません")
            if position == -1 or moving == -1:
                missed += 1
                if missed > 2:
                    raise ArmError(f"{stage}への移動状態を連続して読み取れません")
            else:
                missed = 0
            if position == 1 and moving == 0:
                if joint_tolerance is None:
                    return
                if first is None or np.max(np.abs(actual - first)) > JOINT_STOP_STABILITY_DEG:
                    first, samples = actual, 0
                samples += 1
                if samples >= 3:
                    print(f"{stage}の付近で安定停止しました（最大差 {error:.2f}°）", flush=True)
                    return
            else:
                first, samples = None, 0
            sleep(0.1)
        detail = "移動中" if moving == 1 else "停止中" if moving == 0 else "移動状態不明"
        if last_angles is not None:
            differences = np.abs(last_angles - values)
            joint = int(np.argmax(differences))
            detail += f"、J{joint + 1} の差 {differences[joint]:.2f}°、許容 ±{joint_tolerance:g}°"
        raise ArmError(f"{stage}への到達を制限時間内に確認できませんでした（{detail}）")

    def move_angles(self, angles, *, stage="目標関節角", joint_tolerance=None):
        values = angles.tolist()
        self.client.send_angles(values, config.MOVE_SPEED, _async=True)
        self.wait_for_position(values, 0, stage=stage, joint_tolerance=joint_tolerance)

    def move_linear(self, pose):
        values = pose.tolist()
        self.client.send_coords(values, config.LINEAR_SPEED, 1, _async=True)
        self.wait_for_position(values, 1, stage="直線移動の目標位置")

    def gripper_tip(self, pose):
        return pose[:3] + rotation_from_rpy(pose[3:]) @ self.gripper_tip_offset

    def flange_for_tip(self, point, rpy):
        return np.r_[point - rotation_from_rpy(rpy) @ self.gripper_tip_offset, rpy]

    def tip_move_splits(self, point, rpy):
        seed = finite_vector(self.client.get_angles(), 6)
        if seed is None or self.client.is_moving() != 0:
            raise ArmError("爪先補正前の停止中の関節角を取得できません")
        target = self.solve(self.flange_for_tip(point, rpy), seed, "接近画像による補正の経路")
        allowance = TIP_JOINT_STEP_LIMIT_DEG - TIP_JOINT_BIAS_LIMIT_DEG
        return max(1, math.ceil(np.max(np.abs(target - seed)) / allowance))

    def stopped_tip_pose(self, floor, stage):
        deadline = monotonic() + config.MOTION_TIMEOUT_S
        previous = None
        samples = 0
        missed_status = 0
        while monotonic() < deadline:
            status = self.client.get_error_information()
            missed_status = missed_status + 1 if status == -1 else 0
            if status not in (0, -1) or missed_status > 2:
                raise ArmError(f"{stage}でアームの状態を確認できません（{status!r}）")
            pose = finite_vector(self.client.get_coords(), 6)
            moving = self.client.is_moving()
            if pose is None or moving not in (0, 1):
                raise ArmError(f"{stage}で爪先の移動状態を取得できません")
            tip = self.gripper_tip(pose)
            if tip[2] < floor:
                raise ArmError(f"{stage}で爪先が設定した下限を超えました")
            if moving == 0 and status == 0:
                if (previous is None or np.linalg.norm(pose[:3] - previous[:3]) > .4
                        or orientation_error(pose[3:], previous[3:]) > .5):
                    previous, samples = pose, 0
                samples += 1
                if samples >= 4:
                    return pose
            else:
                previous, samples = None, 0
            sleep(.18)
        raise ArmError(f"{stage}でアームの安定停止を確認できません")

    def move_tip_level(self, point, rpy, floor, stage, joint_bias=None, *, horizontal_limit=4.0,
                       height_limit=2.5, angle_limit=3.0, attempts=5):
        """爪先の XYZ を目標にジョイント停止誤差を計測し、同じ高さで再補正する。"""
        if point[2] <= floor:
            raise ArmError(f"{stage}の爪先目標が下限に近すぎます")
        joint_bias = np.zeros(6) if joint_bias is None else joint_bias.copy()
        expected = self.flange_for_tip(point, rpy)
        actual = self.stopped_tip_pose(floor, stage)
        for attempt in range(attempts + 1):
            tip_error = self.gripper_tip(actual) - point
            angle = orientation_error(actual[3:], rpy)
            print(f"{stage} ({attempt}) 爪先差 XYZ [mm] {tip_error.round(2).tolist()}、姿勢差 {angle:.2f}°", flush=True)
            if (np.linalg.norm(tip_error[:2]) <= horizontal_limit and abs(tip_error[2]) <= height_limit
                    and angle <= angle_limit):
                return actual, joint_bias
            if attempt == attempts:
                break
            seed = finite_vector(self.client.get_angles(), 6)
            if seed is None or self.client.is_moving() != 0:
                raise ArmError(f"{stage}の停止中の関節角が取得できません")
            desired_angles = self.solve(expected, seed, stage)
            command = desired_angles + joint_bias
            change = command - seed
            if (limits_exceeded(command, "angles")
                    or np.max(np.abs(change)) > TIP_JOINT_STEP_LIMIT_DEG):
                command = desired_angles
                change = command - seed
            if np.max(np.abs(change)) > TIP_JOINT_STEP_LIMIT_DEG:
                raise ArmError(f"{stage}で関節角が補正できる範囲を超えました")
            # 実際に送る関節目標でも、途中の爪先高さを確かめる。
            if not self.tip_joint_path_above(seed, change, floor, stage):
                if np.array_equal(command, desired_angles):
                    raise ArmError(f"{stage}で補正後の経路が爪先の許容範囲を外れます")
                command = desired_angles
                change = command - seed
                if (np.max(np.abs(change)) > TIP_JOINT_STEP_LIMIT_DEG
                        or not self.tip_joint_path_above(seed, change, floor, stage)):
                    raise ArmError(f"{stage}で補正後の経路が爪先の許容範囲を外れます")
            self.client.send_angles(command.tolist(), min(config.MOVE_SPEED, 8), _async=True)
            sleep(.35)
            actual = self.stopped_tip_pose(floor, stage)
            reached = finite_vector(self.client.get_angles(), 6)
            if reached is None:
                raise ArmError(f"{stage}の実測関節角を取得できません")
            joint_bias = np.clip(command - reached, -TIP_JOINT_BIAS_LIMIT_DEG, TIP_JOINT_BIAS_LIMIT_DEG)
            self.last_tip_alignment = dict(stage=stage, command_angles=command.tolist(),
                actual_angles=reached.tolist(), next_bias_deg=joint_bias.tolist(), actual_pose=actual.tolist())
        raise ArmError(f"{stage}で爪先位置と姿勢が許容範囲に入らなかったため停止しました")

    def tip_joint_path_above(self, seed, change, floor, stage):
        for fraction in np.linspace(.25, 1., 4):
            waypoint = finite_vector(self.client.angles_to_coords((seed + fraction * change).tolist()), 6)
            if waypoint is None:
                raise ArmError(f"{stage}で補正経路の順運動学を確認できません")
            tip = self.gripper_tip(waypoint)
            if tip[2] < floor + .5:
                return False
        return True

    def check_linear_path(self, target, stage):
        start = finite_vector(self.client.get_coords(), 6)
        angles = finite_vector(self.client.get_angles(), 6)
        if start is None or angles is None or self.client.is_moving() != 0:
            raise ArmError(f"{stage}の開始姿勢を確認できません")
        xyz_delta = target[:3] - start[:3]
        rpy_delta = wrap(target[3:] - start[3:])
        steps = max(1, math.ceil(np.linalg.norm(xyz_delta) / 10), math.ceil(np.max(np.abs(rpy_delta)) / 10))
        for step in range(1, steps + 1):
            fraction = step / steps
            pose = np.r_[start[:3] + xyz_delta * fraction, wrap(start[3:] + rpy_delta * fraction)]
            next_angles = self.solve(pose, angles, stage)
            if np.max(np.abs(next_angles - angles)) > 30:
                raise OutOfReach(f"{stage}でジョイント角が急変します")
            angles = next_angles

    @contextmanager
    def tip_reference(self, flange_pose):
        previous = finite_vector(self.client.get_tool_reference(), 6)
        if previous is None or self.client.get_end_type() != 0:
            raise ArmError("爪先を工具座標にする前のアーム設定を確認できません")
        reference = np.r_[self.gripper_tip_offset, 0., 0., 0.]
        try:
            self.client.set_tool_reference(reference.tolist())
            self.client.set_end_type(1)
            current_reference = finite_vector(self.client.get_tool_reference(), 6)
            tcp = finite_vector(self.client.get_coords(), 6)
            if (self.client.get_end_type() != 1 or current_reference is None
                    or not np.allclose(current_reference, reference, atol=.11)
                    or tcp is None or np.linalg.norm(tcp[:3] - self.gripper_tip(flange_pose)) > 1.
                    or orientation_error(tcp[3:], flange_pose[3:]) > 1.):
                raise ArmError("工具座標で実測した位置が爪先と一致しません")
            yield
        except (Exception, KeyboardInterrupt):
            if self.client.is_moving() != 0:
                self.stop()
            raise
        finally:
            self.client.set_end_type(0)
            self.client.set_tool_reference(previous.tolist())
            restored = finite_vector(self.client.get_tool_reference(), 6)
            if (self.client.get_end_type() != 0 or restored is None
                    or not np.allclose(restored, previous, atol=.11)):
                raise ArmError("工具座標の設定を元に戻したことを確認できません")

    def measured_linear(self, command, expected, minimum_tip_z, stage, *, vertical_tip_xy=None,
                        use_tip_reference=False):
        self.check_linear_path(command, stage)
        if use_tip_reference:
            flange_pose = finite_vector(self.client.get_coords(), 6)
            if flange_pose is None:
                raise ArmError("工具座標を設定する前のフランジ位置を取得できません")
            with self.tip_reference(flange_pose):
                tcp_command = np.r_[self.gripper_tip(command), command[3:]]
                return self.send_and_measure_linear(tcp_command, expected, minimum_tip_z, stage,
                                                    vertical_tip_xy=vertical_tip_xy, coords_are_tip=True)
        return self.send_and_measure_linear(command, expected, minimum_tip_z, stage, vertical_tip_xy=vertical_tip_xy)

    def send_and_measure_linear(self, command, expected, minimum_tip_z, stage, *, vertical_tip_xy=None,
                                 coords_are_tip=False, joint_angles=None):
        start = monotonic()
        if joint_angles is not None:
            self.client.send_angles(joint_angles.tolist(), min(config.MOVE_SPEED, 3), _async=True)
        elif coords_are_tip:
            self.client.send_coord(3, float(command[2]), min(config.LINEAR_SPEED, 3), _async=True)
        else:
            self.client.send_coords(command.tolist(), config.LINEAR_SPEED, 1, _async=True)
        command_elapsed = monotonic()-start
        first = None
        count = 0
        actual = None
        while monotonic() - start < config.MOTION_TIMEOUT_S:
            moving = self.client.is_moving()
            actual = finite_vector(self.client.get_coords(), 6)
            if moving not in (0, 1) or actual is None:
                raise ArmError(f"{stage}の実測位置を取得できません")
            if coords_are_tip:
                actual = self.flange_for_tip(actual[:3], actual[3:])
            tip = self.gripper_tip(actual)
            tip_z = tip[2]
            if not hasattr(self, "linear_motion_measurements"):
                self.linear_motion_measurements = []
            self.linear_motion_measurements.append(dict(
                stage=stage, elapsed_s=monotonic()-start, command_elapsed_s=command_elapsed, moving=moving,
                command=command.tolist(), command_uses_tip_reference=coords_are_tip,
                command_angles=None if joint_angles is None else joint_angles.tolist(),
                expected_flange_pose=expected.tolist(), actual_flange_pose=actual.tolist(),
                actual_tip_mm=tip.tolist(), minimum_tip_z_mm=float(minimum_tip_z),
                vertical_tip_xy=None if vertical_tip_xy is None else np.asarray(vertical_tip_xy).tolist(),
                lateral_error_mm=None if vertical_tip_xy is None else float(np.linalg.norm(tip[:2]-vertical_tip_xy))))
            if tip_z < minimum_tip_z:
                raise ArmError(f"{stage}で爪先が下限を超えました（実測 Z {tip_z:.2f} mm、下限 {minimum_tip_z:.2f} mm）")
            if vertical_tip_xy is not None:
                lateral = np.linalg.norm(tip[:2] - vertical_tip_xy)
                if lateral > GRASP_POSITION_TOLERANCE_MM:
                    raise ArmError(f"{stage}で爪先が垂直経路から {lateral:.2f} mm 外れました")
            self.check_error()
            if (moving == 0 and np.linalg.norm(actual[:3] - expected[:3]) <= 12
                    and orientation_error(actual[3:], expected[3:]) <= MAX_ORIENTATION_CORRECTION_DEG):
                if (first is None or np.linalg.norm(actual[:3] - first[:3]) > .5
                        or orientation_error(actual[3:], first[3:]) > 1):
                    first, count = actual, 0
                count += 1
                if count >= 3 and monotonic() - start >= .5:
                    return actual
            else:
                first, count = None, 0
            sleep(.1)
        last = "" if actual is None else f"（最後の実測 {actual.round(2).tolist()}）"
        raise ArmError(f"{stage}で安定停止を確認できません{last}")

    def measured_joint_descent(self, target, floor, joint_bias):
        """One joint command, checked nominal geometry and the existing live XY guard."""
        bias = finite_vector(joint_bias, 6)
        seed = finite_vector(self.client.get_angles(), 6)
        actual = finite_vector(self.client.get_coords(), 6)
        if (bias is None or np.max(np.abs(bias)) > 4. or seed is None or actual is None
                or self.client.is_moving() != 0):
            raise ArmError("関節制御の下降前の角度・停止状態・校正値を確認できません")
        goal = self.gripper_tip(target)
        start = self.gripper_tip(actual)
        if (not floor < goal[2] < start[2]
                or np.linalg.norm(start[:2]-goal[:2]) > GRASP_POSITION_TOLERANCE_MM):
            raise ArmError("関節制御の下降開始点が垂直経路の許容範囲を外れます")
        nominal = self.solve(target, seed, "関節制御の垂直下降")
        command = nominal + bias
        if limits_exceeded(command, "angles") or np.max(np.abs(command-seed)) > TIP_JOINT_STEP_LIMIT_DEG:
            raise ArmError("関節制御の下降指令が許容範囲を超えます")
        lateral = []
        for fraction in np.linspace(0., 1., 33):
            pose = finite_vector(self.client.angles_to_coords((seed+fraction*(nominal-seed)).tolist()), 6)
            if pose is None:
                raise ArmError("関節制御の下降経路を計算できません")
            point = self.gripper_tip(pose)
            error = float(np.linalg.norm(point[:2]-goal[:2]))
            if (error > GRASP_POSITION_TOLERANCE_MM or point[2] < floor+.5
                    or point[2] > start[2]+2.):
                raise ArmError("関節制御の下降経路が垂直方向の許容範囲を外れます")
            lateral.append(error)
        if not self.tip_joint_path_above(seed, command-seed, floor, "校正を含む関節下降"):
            raise ArmError("校正を含む関節下降の高さを確保できません")
        self.joint_descent_plan = dict(nominal_angles=nominal.tolist(), command_angles=command.tolist(),
                                      bias_deg=bias.tolist(), model_max_lateral_mm=max(lateral))
        return self.send_and_measure_linear(target, target, floor, "関節制御の垂直下降",
                                             vertical_tip_xy=goal[:2], joint_angles=command)

    def descend_to_grasp(self, plan, joint_bias=None):
        goal = plan.grasp_pose
        goal_tip = self.gripper_tip(goal)
        travel = self.grasp_depth_mm + min(12.0, config.APPROACH_HEIGHT_MM)
        final_approach = min(travel, TIP_FINAL_DESCENT_MM)
        steps = math.ceil((travel - final_approach) / TIP_DESCENT_STEP_MM)
        levels = [*np.linspace(travel, final_approach, steps + 1), 0.]
        for height in levels:
            point = goal_tip.copy()
            point[2] += height
            floor = max(goal_tip[2] - XYZ_TOLERANCE_MM, point[2] - 8.0)
            final = height == 0.
            # XY と向きは爪先基準で維持し、各高さで停止後の関節誤差を補正する。
            measured, joint_bias = self.move_tip_level(
                point, goal[3:], floor, f"把持点の {height:.1f} mm 上", joint_bias,
                horizontal_limit=2.2 if final else 3.5,
                height_limit=XYZ_TOLERANCE_MM if final else 2.5,
                angle_limit=RPY_TOLERANCE_DEG if final else 3.0,
            )
        error = self.gripper_tip(measured) - goal_tip
        if np.linalg.norm(error) > GRASP_POSITION_TOLERANCE_MM:
            raise ArmError("把持点の爪先位置が閉じるための許容範囲を外れています")
        return joint_bias

    def set_gripper(self, opening):
        if not opening and getattr(self,'camera_to_flange',None) is not None:
            validated=getattr(self,'validated_camera_mount',None)
            if (not getattr(self,'camera_geometry_validated',False) or validated is None
                    or not np.allclose(self.camera_to_flange,validated,atol=1e-7)):
                raise ArmError('手先カメラ変換の姿勢間確認が未完了のため、爪を閉じません')
        target = config.GRIPPER_OPEN_VALUE if opening else config.GRIPPER_CLOSE_VALUE
        self.client.set_gripper_value(target, config.GRIPPER_SPEED, config.GRIPPER_TYPE)
        sleep(0.3)
        deadline = monotonic() + 4
        while monotonic() < deadline:
            self.check_error()
            moving = self.client.is_gripper_moving()
            value = self.client.get_gripper_value(config.GRIPPER_TYPE)
            if (moving not in (0, 1) or not isinstance(value, int)
                    or not 0 <= value <= 100 + GRIPPER_READBACK_TOLERANCE):
                raise ArmError("グリッパーの開閉状態を読み取れません")
            if opening and moving == 0 and abs(value - target) <= GRIPPER_READBACK_TOLERANCE:
                return
            if (not opening and moving == 0 and target - GRIPPER_READBACK_TOLERANCE
                    <= value < config.GRIPPER_OPEN_VALUE - GRIPPER_READBACK_TOLERANCE):
                return
            sleep(0.1)
        raise ArmError("グリッパーの開閉を確認できませんでした")

    def stopped_alignment_pose(self, pose, stage, *, camera_refines=False):
        start = monotonic()
        first = None
        stable_count = 0
        distance = error = None
        missed = 0
        position_tolerance = (CAMERA_APPROACH_POSITION_TOLERANCE_MM if camera_refines
                              else ALIGNMENT_POSITION_TOLERANCE_MM)
        minimum_tip_z = self.gripper_tip(pose)[2] - CAMERA_APPROACH_HEIGHT_MARGIN_MM if camera_refines else None
        while monotonic() - start < config.MOTION_TIMEOUT_S:
            self.check_error()
            moving = self.client.is_moving()
            actual = finite_vector(self.client.get_coords(), 6)
            if moving not in (0, 1) or actual is None:
                missed += 1
                first, stable_count = None, 0
                if missed >= 3:
                    raise ArmError(f"{stage}の停止状態または実測姿勢を連続して取得できません")
                sleep(.1)
                continue
            missed = 0
            distance = np.linalg.norm(actual[:3] - pose[:3])
            error = orientation_error(actual[3:], pose[3:])
            if minimum_tip_z is not None and self.gripper_tip(actual)[2] < minimum_tip_z:
                raise ArmError(f"{stage}の爪先が再撮影できる高さを下回りました")
            if moving == 0 and distance <= position_tolerance and error <= MAX_ORIENTATION_CORRECTION_DEG:
                if (first is None or np.linalg.norm(actual[:3] - first[:3]) > .5
                        or orientation_error(actual[3:], first[3:]) > 1):
                    first, stable_count = actual, 0
                stable_count += 1
                if stable_count >= 3 and monotonic() - start >= .5:
                    return actual
            else:
                first, stable_count = None, 0
            sleep(.1)
        detail = "" if error is None else f"（位置差 {distance:.2f} mm、角度差 {error:.2f}°）"
        raise ArmError(f"{stage}に補正できる範囲での停止を確認できません{detail}")

    def compensate_approach_yaw(self, pose, actual, search_j1, *, camera_refines=False, verify_only=False):
        angles = finite_vector(self.client.get_angles(), 6)
        if angles is None or self.client.is_moving() != 0:
            raise ArmError("下降前に J1 の実測角を取得できません")

        j1_delta = wrap(angles[0] - search_j1)
        # ベース座標の目標角を、サーチ位置から J1 と一緒に回った座標に戻す。
        wrist_target = wrap(pose[5] - j1_delta)
        wrist_actual = wrap(actual[5] - j1_delta)
        yaw_error = wrap(wrist_target - wrist_actual)
        print(
            f"サーチからの J1 移動 {j1_delta:+.2f}°、"
            f"移動分を引いた先端の目標角 {wrist_target:.2f}°、残差 {yaw_error:+.2f}°",
            flush=True,
        )
        if verify_only or not RPY_TOLERANCE_DEG < abs(yaw_error) <= MAX_ORIENTATION_CORRECTION_DEG:
            return actual

        # J6 の正方向は爪のベース Rz と姿勢によって異なる。順運動学で適切な方向を選ぶ。
        for joint_delta in (yaw_error, -yaw_error):
            corrected = angles.copy()
            corrected[5] += joint_delta
            if limits_exceeded(corrected, "angles"):
                continue
            predicted = finite_vector(self.client.angles_to_coords(corrected.tolist()), 6)
            if predicted is None:
                raise ArmError("下降前の J6 補正を順運動学で確認できません")
            if (np.linalg.norm(predicted[:3] - actual[:3]) <= XYZ_TOLERANCE_MM
                    and orientation_error(predicted[3:], pose[3:]) <= RPY_TOLERANCE_DEG):
                self.check_error()
                print(f"下降前に手首 J6 を {joint_delta:+.2f}° 補正します", flush=True)
                self.client.send_angles(corrected.tolist(), config.MOVE_SPEED, _async=True)
                return self.stopped_alignment_pose(pose, "J6 の補正後", camera_refines=camera_refines)
        return actual

    def confirm_orientation(self, pose, stage, *, search_j1=None, tolerance=RPY_TOLERANCE_DEG,
                            camera_refines=False):
        desired_rpy = pose[3:]
        desired_rotation = rotation_from_rpy(desired_rpy)
        commanded_rotation = desired_rotation
        desired_xyz = pose[:3]
        commanded_xyz = desired_xyz.copy()
        actual = self.stopped_alignment_pose(pose, stage, camera_refines=camera_refines)
        if search_j1 is not None:
            actual = self.compensate_approach_yaw(pose, actual, search_j1, camera_refines=camera_refines)
        if camera_refines:
            # この停止位置から撮り直し、位置と向きをカメラ補正の同じ指令で合わせる。
            distance = np.linalg.norm(actual[:3] - desired_xyz)
            angle = orientation_error(actual[3:], desired_rpy)
            print(f"{stage}に安定停止。位置差 {distance:.2f} mm、角度差 {angle:.2f}° を接近画像で確認します",
                  flush=True)
            return
        error = orientation_error(actual[3:], desired_rpy)
        for _ in range(ORIENTATION_CORRECTION_ATTEMPTS):
            if error <= tolerance:
                return

            measured_rotation = rotation_from_rpy(actual[3:])
            commanded_rotation = commanded_rotation @ measured_rotation.T @ desired_rotation
            corrected_rpy = rpy_from_rotation(commanded_rotation)
            if orientation_error(corrected_rpy, desired_rpy) > MAX_ORIENTATION_CORRECTION_DEG:
                raise ArmError(f"{stage}に必要な回転補正が {MAX_ORIENTATION_CORRECTION_DEG:g}° を超えています")
            # 実測のずれは相殺する。位置の基準は毎回同じ目標 XYZ とする。
            bias = commanded_xyz - desired_xyz + (desired_xyz - actual[:3])
            commanded_xyz = desired_xyz + np.clip(bias, -MAX_ALIGNMENT_POSITION_CORRECTION_MM, MAX_ALIGNMENT_POSITION_CORRECTION_MM)
            seed = finite_vector(self.client.get_angles(), 6)
            if seed is None:
                raise ArmError("回転補正前のジョイント角を取得できません")
            angles = self.solve(np.r_[commanded_xyz, corrected_rpy], seed, "爪の向きの補正")
            if np.max(np.abs(angles - seed)) > 20:
                raise ArmError("回転補正でジョイント角が大きく変化するため停止しました")
            print(f"{stage}の角度差 {error:.2f}° を補正します", flush=True)
            self.client.send_angles(angles.tolist(), config.MOVE_SPEED, _async=True)
            actual = self.stopped_alignment_pose(pose, stage)
            corrected_error = orientation_error(actual[3:], desired_rpy)
            if corrected_error <= tolerance:
                print(f"補正後の角度差 {corrected_error:.2f}° を確認しました", flush=True)
                return
            previous_error, error = error, corrected_error
            if error > previous_error + 1:
                break
        raise ArmError(f"{stage}の角度差が補正後も {error:.2f}° 残っています")

    def lift_and_stow(self, plan, bias=None):
        opening = self.client.get_gripper_value(config.GRIPPER_TYPE)
        start = finite_vector(self.client.get_coords(), 6)
        if start is None:
            raise ArmError("持ち上げ開始時の座標を取得できません")
        tip = self.gripper_tip(start)
        travel = max(25., self.gripper_tip(plan.approach_pose)[2] - tip[2])
        steps = math.ceil((travel - TIP_FIRST_LIFT_MM) / TIP_LIFT_STEP_MM)
        floor = tip[2] - 3.
        print(f"爪を閉じました。開度 {opening!r}、爪先を垂直に持ち上げます", flush=True)
        for height in np.linspace(TIP_FIRST_LIFT_MM, travel, steps + 1):
            target = tip + np.array([0., 0., height])
            lifted, bias = self.move_tip_level(target, start[3:], floor, f"持ち上げ {height:.1f} mm", bias)
        opening = self.client.get_gripper_value(config.GRIPPER_TYPE)
        print(f"持ち上げ後の開度 {opening!r}", flush=True)
        if not isinstance(opening, int) or opening <= config.GRIPPER_CLOSE_VALUE + GRIPPER_READBACK_TOLERANCE:
            raise ArmError("持ち上げ後の開度から LEGO の保持を確認できません")
        self.set_gripper(opening=False)

        seed = finite_vector(self.client.get_angles(), 6)
        stow = self.poses["STOW_ANGLES"]
        floor = self.gripper_tip(lifted)[2] - 8.
        if seed is None:
            raise ArmError("格納前の関節角を取得できません")
        for fraction in np.linspace(0., 1., 13):
            waypoint = finite_vector(self.client.angles_to_coords((seed + fraction * (stow - seed)).tolist()), 6)
            if waypoint is None or self.gripper_tip(waypoint)[2] < floor:
                raise ArmError("格納経路の爪先高さを確認できません")
        self.client.send_angles(stow.tolist(), min(config.MOVE_SPEED, 6), _async=True)
        sleep(.35)
        self.stopped_tip_pose(floor, "格納")
        actual = finite_vector(self.client.get_angles(), 6)
        if actual is None or np.max(np.abs(actual - stow)) > HOME_TOLERANCE_DEG:
            raise ArmError("格納位置の付近で停止したことを確認できません")
        opening = self.client.get_gripper_value(config.GRIPPER_TYPE)
        print(f"格納後の開度 {opening!r}", flush=True)
        if not isinstance(opening, int) or opening <= config.GRIPPER_CLOSE_VALUE + GRIPPER_READBACK_TOLERANCE:
            raise ArmError("格納後の開度から LEGO の保持を確認できません")

    def pick(self, plan, *, refine_approach=None, lift_and_stow=True):
        search_angles = finite_vector(self.client.get_angles(), 6)
        if search_angles is None or self.client.is_moving() != 0:
            raise ArmError("サーチ位置の J1 を読み取れません")
        print("サーチ位置でLEGOの向きに爪を合わせます", flush=True)
        self.client.send_angles(plan.rotation_angles.tolist(), config.MOVE_SPEED, _async=True)
        sleep(.35)
        tolerance = 3.5 if refine_approach is not None else RPY_TOLERANCE_DEG
        self.confirm_orientation(plan.rotation_pose, "回転後", tolerance=tolerance)
        self.set_gripper(opening=True)
        self.move_angles(plan.approach_angles, stage="接近点")
        self.confirm_orientation(plan.approach_pose, "下降前", search_j1=search_angles[0], tolerance=tolerance,
                                 camera_refines=refine_approach is not None)
        bias = None
        if refine_approach is not None:
            plan, bias = refine_approach(plan)
        bias = self.descend_to_grasp(plan, bias)
        self.set_gripper(opening=False)
        if lift_and_stow:
            self.lift_and_stow(plan, bias)

    def pick_centered(self, plan, search_seed, floor, *, lift_and_stow=True, descent_mode="tool-z"):
        if descent_mode not in ("tool-z", "joint"):
            raise ValueError("Unknown descent mode")
        descent_bias = required_vector("CENTER_DESCENT_JOINT_BIAS_DEG", 6) if descent_mode == "joint" else None
        if descent_bias is not None and np.max(np.abs(descent_bias)) > 4.:
            raise ValueError("下降時の関節校正値を確認してください")
        self.grasp_measurements = []
        expected = plan.approach_pose
        goal_tip = self.gripper_tip(plan.grasp_pose)
        print("サーチで求めた LEGO 中央の真上へ 1 回の指令で移動します", flush=True)
        self.client.send_angles(plan.approach_angles.tolist(), min(config.MOVE_SPEED, 8), _async=True)
        sleep(.35)
        expected_tip = self.gripper_tip(expected)
        above = self.stopped_tip_pose(expected_tip[2] - 10., "LEGO の真上への移動")
        self.compensate_approach_yaw(expected, above, search_seed[0], verify_only=True)
        tip = self.gripper_tip(above)
        approach_error = tip - expected_tip
        angle = orientation_error(above[3:], expected[3:])
        rpy_error = wrap(above[3:] - expected[3:])
        self.grasp_measurements.append(dict(stage="after_approach", flange_pose=above.tolist(),
            tip_mm=tip.tolist(), expected_tip_mm=expected_tip.tolist(), grasp_tip_mm=goal_tip.tolist(),
            target_error_mm=approach_error.tolist(), orientation_error_deg=float(angle),
            rpy_error_deg=rpy_error.tolist()))
        print(f"接近後の爪先差 XYZ [mm] {approach_error.round(2).tolist()}、姿勢差 {angle:.2f}° "
              f"（各軸 {rpy_error.round(2).tolist()}）", flush=True)
        if (np.linalg.norm(tip[:2] - goal_tip[:2]) > GRASP_POSITION_TOLERANCE_MM
                or abs(approach_error[2]) > 6. or angle > RPY_TOLERANCE_DEG):
            raise ArmError("サーチで決めた中央の真上に停止できませんでした")
        target = tip.copy()
        target[2] = goal_tip[2]
        if not floor < target[2] < tip[2]:
            raise ArmError("把持点までの垂直下降高さを確認できません")
        bias = config.CENTER_DESCENT_Z_BIAS_MM
        if not math.isfinite(bias) or abs(bias) > 5.:
            raise ValueError("下降時の爪先校正値を確認してください")
        commanded_tip = target + np.array([0., 0., bias])
        if not floor < commanded_tip[2] < tip[2]:
            raise ArmError("校正を含めた垂直下降の高さが範囲外です")
        command = self.flange_for_tip(commanded_tip, above[3:])
        if descent_mode == "joint":
            print("経路を計算した関節角へ 1 回の指令で下降します", flush=True)
            self.measured_joint_descent(plan.grasp_pose, floor, descent_bias)
        else:
            print("爪先の XY と向きを保ち、Z だけを 1 回の指令で下げます", flush=True)
            self.measured_linear(command, command, floor, "爪先の垂直下降", vertical_tip_xy=goal_tip[:2],
                                 use_tip_reference=True)
        actual = self.stopped_tip_pose(floor, "爪を閉じる前")
        contact = self.gripper_tip(actual)
        error = contact - goal_tip
        angle = orientation_error(actual[3:], plan.grasp_pose[3:])
        self.grasp_measurements.append(dict(stage="before_close", flange_pose=actual.tolist(),
            tip_mm=contact.tolist(), target_tip_mm=goal_tip.tolist(), target_error_mm=error.tolist(),
            orientation_error_deg=float(angle)))
        print(f"把持直前の爪先差 XYZ [mm] {error.round(2).tolist()}、姿勢差 {angle:.2f}°", flush=True)
        if (np.linalg.norm(error) > GRASP_POSITION_TOLERANCE_MM
                or abs(error[2]) > XYZ_TOLERANCE_MM or angle > RPY_TOLERANCE_DEG):
            raise ArmError("LEGO 中央の把持許容範囲に収まりません")
        self.set_gripper(opening=False)
        if lift_and_stow:
            self.lift_and_stow(plan)
        return dict(tip_mm=contact.tolist(), target_tip_mm=goal_tip.tolist(),
                    descent_mode=descent_mode,
                    target_error_mm=error.tolist(), orientation_error_deg=float(angle),
                    gripper_value=self.client.get_gripper_value(config.GRIPPER_TYPE))

    def stop(self):
        self.client.stop()
        deadline = monotonic() + 2
        while monotonic() < deadline:
            if self.client.is_moving() == 0:
                return
            sleep(0.1)
        raise ArmError("停止したことを確認できませんでした")
