"""A->B->A horizontal-motion research runner; direct CLI is OFFLINE only.

Use run(arm, ...) with an already connected, supervised arm only after separate
hardware review. Importing this module or invoking the CLI opens no device.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from arm_controller import limits_exceeded, orientation_error, TIP_JOINT_STEP_LIMIT_DEG


class ABATrialError(RuntimeError):
    pass


def vec(value, label):
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ABATrialError(f"Invalid {label}") from exc
    if result.shape != (6,) or not np.all(np.isfinite(result)):
        raise ABATrialError(f"Invalid {label}")
    return result


def bounded(value, kind):
    if limits_exceeded(value, kind):
        raise ABATrialError(f"{kind} outside configured limits")
    return value


@dataclass
class Leg:
    name: str
    mode: str
    target_flange_mm_deg: list
    target_tip_mm: list
    command_joints_deg: list | None
    checked_ik_joints_deg: list
    predicted_min_tip_z_mm: float


def path_for(arm, start_pose, start_q, target, mode, floor, name):
    """Preflight path before sending anything. IK/FK calls do not move the arm."""
    start_pose = bounded(vec(start_pose, "start flange"), "coords")
    target = bounded(vec(target, "target flange"), "coords")
    start_q = bounded(vec(start_q, "start joints"), "angles")
    if mode not in ("joint", "linear"):
        raise ABATrialError("Unknown interpolation mode")
    if not np.isfinite(floor):
        raise ABATrialError("Height floor must be finite")
    heights = [float(arm.gripper_tip(start_pose)[2])]
    checked = []
    if mode == "joint":
        stop_q = bounded(vec(arm.solve(target, start_q, name), "end IK"), "angles")
        checked.append(stop_q.tolist())
        if np.max(np.abs(stop_q - start_q)) > TIP_JOINT_STEP_LIMIT_DEG:
            raise ABATrialError(f"{name}: excessive joint displacement")
        steps = np.linspace(0.0, 1.0, 21)
        if not np.isfinite(steps).all():
            raise ABATrialError(f"{name}: invalid path")
        for fraction in steps:
            q = bounded(start_q + fraction * (stop_q - start_q), "angles")
            fk = bounded(vec(arm.client.angles_to_coords(q.tolist()), "joint-path FK"), "coords")
            heights.append(float(arm.gripper_tip(fk)[2]))
        command = stop_q.tolist()
    else:
        # Cartesian interpolation at fixed trial orientation. For a return
        # leg, derive the shortest angular path from the actual B readback.
        delta = target - start_pose
        delta[3:] = (delta[3:] + 180.0) % 360.0 - 180.0
        previous = start_q
        for fraction in np.linspace(0.05, 1.0, 20):
            w = start_pose + fraction * delta
            w[3:] = (w[3:] + 180.0) % 360.0 - 180.0
            w = bounded(w, "coords")
            q = bounded(vec(arm.solve(w, previous, name), "waypoint IK"), "angles")
            if np.max(np.abs(q - previous)) > TIP_JOINT_STEP_LIMIT_DEG:
                raise ABATrialError(f"{name}: discontinuous waypoint IK")
            previous = q
            checked.append(q.tolist())
            fk = bounded(vec(arm.client.angles_to_coords(q.tolist()), "linear-path FK"), "coords")
            heights.extend((float(arm.gripper_tip(w)[2]), float(arm.gripper_tip(fk)[2])))
        command = None  # Firmware interpolation; no joint command sent.
    if not np.isfinite(heights).all() or min(heights) < floor + 0.5:
        raise ABATrialError(f"{name}: predicted minimum tip height {min(heights):.3f} < clearance {floor+0.5:.3f}")
    return Leg(name, mode, target.tolist(), np.asarray(arm.gripper_tip(target)).tolist(),
               command, checked, min(heights))


def ready(arm):
    c = arm.client
    if (c.get_reference_frame() != 0 or c.get_end_type() != 0 or
            c.is_power_on() != 1 or c.is_all_servo_enable() != 1 or
            c.get_error_information() != 0 or c.is_moving() != 0 or
            c.is_gripper_moving() != 0):
        raise ABATrialError("Arm must be powered, stopped, fault-free, and in base/flange coordinates")
    opening = c.get_gripper_value(1)
    if not isinstance(opening, (int, float)) or not np.isfinite(opening) or opening < 95:
        raise ABATrialError("Gripper must already be open")


class Log:
    def __init__(self, path, clock):
        self.path, self.clock, self.rows = path, clock, []
        self.start = clock()

    def add(self, kind, **values):
        row = {"kind": kind, "elapsed_s": self.clock() - self.start,
               "timestamp_utc": datetime.now(timezone.utc).isoformat(), **values}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.rows.append(row)


def capture_existing(arm, out, stage, color="yellow", shape="LEGO_2_4"):
    """Adapter for the project's stationary RGB-D/IMU camera recorder."""
    from angle_experiment import FrameRecorder, serializable
    from camera_controller import CameraController
    from center_grasp import observe_center

    seed = vec(arm.client.get_angles(), "capture seed")
    original = arm.poses["SEARCH_ANGLES"]
    arm.poses["SEARCH_ANGLES"] = seed
    try:
        recorder = FrameRecorder(out / stage)
        pose, target, gravity = observe_center(
            CameraController(color, shape), arm, seed, on_frame=recorder, max_imu_windows=2)
        tr = arm.camera_at_pose(pose)
        recorder.on_geometry(pose, target, gravity, tr)
        camera = np.asarray(target.camera_mm, dtype=float)
        base = tr[:3, :3] @ camera + tr[:3, 3]
        return json.loads(json.dumps({
            "frame_directory": stage, "frames": recorder.count,
            "gravity_camera": gravity, "center_camera_mm": camera, "center_base_mm": base,
            "target": asdict(target), "imu_failures": recorder.imu_failures},
            default=serializable, ensure_ascii=False, allow_nan=False))
    finally:
        arm.poses["SEARCH_ANGLES"] = original


def monitor(arm, leg, floor, log, timeout_s, sleeper, clock):
    c = arm.client
    start = clock()
    prev = None
    count = missing = 0
    last = None
    while clock() - start < timeout_s:
        error = c.get_error_information()
        moving = c.is_moving()
        q = bounded(vec(c.get_angles(), "measured joints"), "angles")
        actual = bounded(vec(c.get_coords(), "measured flange"), "coords")
        tip = np.asarray(arm.gripper_tip(actual), dtype=float)
        if tip.shape != (3,) or not np.isfinite(tip).all():
            raise ABATrialError("Invalid measured tip")
        delta = tip - leg.target_tip_mm
        attitude = float(orientation_error(actual[3:], np.asarray(leg.target_flange_mm_deg)[3:]))
        missing = missing + 1 if error == -1 else 0
        if tip[2] < floor:
            reason = "tip_below_floor"
        elif error not in (0, -1) or missing > 2:
            reason = "controller_fault_or_missing_status"
        elif moving not in (0, 1):
            reason = "invalid_motion_state"
        else:
            reason = None
        log.add("telemetry", stage=leg.name, joints_deg=q.tolist(), flange_mm_deg=actual.tolist(),
                tip_mm=tip.tolist(), xyz_error_mm=delta.tolist(), orientation_error_deg=attitude,
                moving=moving, controller_error=error, stop_reason=reason)
        if reason:
            raise ABATrialError(f"{leg.name}: {reason}")
        if moving == 0 and error == 0:
            if prev is None or (np.linalg.norm(actual[:3] - prev[:3]) > 0.4 or
                                orientation_error(actual[3:], prev[3:]) > 0.5):
                count = 0
                prev = actual
            count += 1
            if count >= 4:
                if np.linalg.norm(delta[:2]) > 2 or abs(delta[2]) > 1.5 or attitude > 1.5:
                    raise ABATrialError(f"{leg.name}: stopped_outside_endpoint_tolerances")
                return actual, q
        else:
            prev, count = None, 0
        last = moving
        sleeper(0.18)
    raise ABATrialError(f"{leg.name}: stop_timeout (last moving={last})")


def plot_rows(rows, output):
    """Plot only actual telemetry; omit plots if there was no motion feedback."""
    used = [r for r in rows if r["kind"] == "telemetry"]
    if not used:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for label in dict.fromkeys(r["stage"] for r in used):
        segment = [r for r in used if r["stage"] == label]
        p = np.asarray([r["tip_mm"] for r in segment])
        for k, (i, j) in enumerate(((0, 1), (1, 2), (0, 2))):
            ax = axes.flat[k]
            ax.plot(p[:, i], p[:, j], marker=".", label=label)
            ax.set(xlabel=f"{'XYZ'[i]} [mm]", ylabel=f"{'XYZ'[j]} [mm]", title=f"{'XYZ'[i]}{'XYZ'[j]} tip")
        axes.flat[3].plot([r["elapsed_s"] for r in segment],
                         [r["xyz_error_mm"][2] for r in segment], marker=".", label=label)
    axes.flat[3].set(xlabel="Elapsed [s]", ylabel="Measured − requested Z [mm]", title="Z error")
    for ax in axes.flat:
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def run(arm, output, *, mode, distance_mm, floor, capture, resume=False,
        clock=time.monotonic, sleeper=time.sleep, make_plot=True):
    """Run one guarded A→B→A. No retries, automatic closure, AGV, or floor override."""
    if mode not in ("joint", "linear") or distance_mm not in (5, 10, 15) or resume:
        raise ABATrialError("Use a fresh trial with joint/linear and Y=5/10/15 mm")
    if not np.isfinite(floor):
        raise ABATrialError("An explicit finite height floor is required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    log = Log(output / "trajectory.jsonl", clock)
    commanded = False
    try:
        ready(arm)
        start = vec(arm.client.get_coords(), "A")
        q0 = vec(arm.client.get_angles(), "A joints")
        tip = np.asarray(arm.gripper_tip(start))
        floor = max(float(floor), float(tip[2]) - 2.0)
        b = start.copy()
        b[1] += distance_mm
        incoming = path_for(arm, start, q0, b, mode, floor, "B0")
        q_nom = incoming.checked_ik_joints_deg[-1]
        return_preview = path_for(arm, b, q_nom, start, mode, floor, "A1")
        log.add("preflight", effective_floor_mm=floor, mode=mode, distance_mm=distance_mm,
                legs=[asdict(incoming), asdict(return_preview)])
        sleeper(2.0)
        log.add("observation", stage="A0", **capture(arm, output, "A0"))
        actual, actual_q = start, q0
        for label, target in (("B0", b), ("A1", start)):
            # Re-read real starts and re-run all checks immediately before sending.
            ready(arm)
            actual = vec(arm.client.get_coords(), f"{label} start flange")
            actual_q = vec(arm.client.get_angles(), f"{label} start joints")
            leg = path_for(arm, actual, actual_q, target, mode, floor, label)
            log.add("command", stage=label, leg=asdict(leg))
            commanded = True
            if mode == "joint":
                arm.client.send_angles(leg.command_joints_deg, 5, _async=True)
            else:
                arm.client.send_coords(leg.target_flange_mm_deg, 3, 1, _async=True)
            sleeper(0.35)
            actual, actual_q = monitor(arm, leg, floor, log, 20.0, sleeper, clock)
            # A stopped controller still remains guarded if observation fails.
            sleeper(2.0)
            log.add("observation", stage=label, **capture(arm, output, label))
        log.add("result", status="collected", stop_reason=None)
    except BaseException as exc:
        stop_error = None
        if commanded:
            try:
                arm.stop()
            except Exception as err:
                stop_error = str(err)
        log.add("result", status="failed", stop_reason=str(exc), stop_attempted=commanded,
                stop_error=stop_error)
        raise
    finally:
        if make_plot:
            try:
                plot_rows(log.rows, output / "trajectory.png")
            except Exception as exc:
                log.add("plot_error", reason=str(exc))
    return log.rows


class SimulatedClient:
    """Deterministic fake; private socket/device API is never accessed."""
    def __init__(self, fault=False, unreachable=False):
        self.q = np.zeros(6)
        self.base = np.array([130.0, 0.0, 200.0, 180.0, 0.0, 180.0])
        self.fault, self.unreachable, self.commands = fault, unreachable, []
        self.force_z = 0.0

    def get_reference_frame(self): return 0
    def get_end_type(self): return 0
    def is_power_on(self): return 1
    def is_all_servo_enable(self): return 1
    def get_error_information(self): return 0
    def is_moving(self): return 0
    def is_gripper_moving(self): return 0
    def get_gripper_value(self, _): return 100
    def get_angles(self): return self.q.tolist()
    def get_coords(self):
        p = np.asarray(self.angles_to_coords(self.q))
        p[2] += self.force_z
        return p.tolist()
    def angles_to_coords(self, q):
        p = self.base.copy()
        p[1] += q[0]
        p[2] += q[1]
        return p.tolist()
    def send_angles(self, q, speed, _async):
        self.commands.append(("joint", list(q), speed, _async))
        self.q = np.asarray(q)
        if self.fault:
            self.force_z = -2.914
    def send_coords(self, p, speed, mode, _async):
        self.commands.append(("linear", list(p), speed, mode, _async))
        self.q[:2] = np.asarray(p)[1:3] - self.base[1:3]
        if self.fault:
            self.force_z = -2.914


class SimulatedArm:
    def __init__(self, fault=False, unreachable=False):
        self.client = SimulatedClient(fault, unreachable)
        self.stops = 0

    def gripper_tip(self, pose):
        return np.asarray(pose[:3]) - [0, 0, 120]

    def solve(self, pose, seed, stage):
        if self.client.unreachable and abs(pose[1]) > 1:
            raise ABATrialError("simulated IK failure")
        q = np.zeros(6)
        q[:2] = pose[1:3] - self.client.base[1:3]
        return q

    def stop(self):
        self.stops += 1


def fake_capture(_arm, _out, stage):
    return {"simulated": True, "frames": 0, "frame_directory": None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["joint", "linear"], required=True)
    parser.add_argument("--distance-mm", type=int, choices=[5, 10, 15], required=True)
    parser.add_argument("--simulate-fault", action="store_true")
    args = parser.parse_args(argv)
    fake = SimulatedArm(fault=args.simulate_fault)
    run(fake, args.output, mode=args.mode, distance_mm=args.distance_mm, floor=70,
        capture=fake_capture, sleeper=lambda _: None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
