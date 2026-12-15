"""Instruction 04: one supervised +Y 5 mm linear A-B-A cycle.

Default only prints the fixed plan. No discovery, device connection, or motion
without exact on-site attestations and an explicit pre-approved tip-height floor.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path

import numpy as np

from arm_controller import ArmController, COLLISION_INHIBIT, orientation_error
from dots_aba_motion import ABATrialError, bounded, capture_existing, ready, run, vec


MIN_APPROVED_FLOOR_MM = 74.3086213442828
REFERENCE_RUN = "dots_aba_y_20261215_145030"


class Attestation(Enum):
    ONSITE_STOP_READY = "onsite-stop-ready"
    ENTIRE_HORIZ_PATH_CLEAR = "entire-horizontal-path-clear"
    VERIFIED_SEARCH_A = "verified-search-A"


@dataclass(frozen=True)
class Permit:
    execute: bool
    supervisor: Attestation = None
    clearance: Attestation = None
    initial: Attestation = None
    floor_mm: float = None

    def check(self):
        if (self.execute is not True
                or self.supervisor is not Attestation.ONSITE_STOP_READY
                or self.clearance is not Attestation.ENTIRE_HORIZ_PATH_CLEAR
                or self.initial is not Attestation.VERIFIED_SEARCH_A
                or type(self.floor_mm) not in (float, int)
                or not math.isfinite(self.floor_mm)
                or self.floor_mm < MIN_APPROVED_FLOOR_MM):
            raise ABATrialError("Missing execution permission, on-site stop, clearance, verified A, or insufficient fixed floor")


def assert_no_inhibit(inhibit):
    if inhibit.exists() or inhibit.is_symlink():
        raise ABATrialError("Collision inhibit is present; do not restart or clear it from this program")


def recorded_a(trace):
    """Use the measured A0 saved by the previous, independently supervised run."""
    trace = Path(trace)
    if trace.name != "observations.json" or trace.parent.name != REFERENCE_RUN:
        raise ABATrialError("Use the approved archived A0 observations.json")
    with trace.open(encoding="utf-8-sig") as stream:
        prior = json.load(stream)
    samples = prior.get("samples", [])
    if len(samples) != 1 or not isinstance(samples[0], dict):
        raise ABATrialError("Archived A0 observation is absent or ambiguous")
    a = samples[0]
    mm = prior.get("tip_floor_mm")
    if type(mm) not in (float, int) or not math.isfinite(mm) or mm < MIN_APPROVED_FLOOR_MM:
        raise ABATrialError("Archived floor invalid or too low")
    return (bounded(vec(a.get("actual_flange_pose"), "archived A flange"), "coords"),
            bounded(vec(a.get("angles"), "archived A joints"), "angles"), mm)


def verify_a(arm, reference):
    """Compare actual readings to independently configured search joint/FK references, never a measured B."""
    ready(arm)
    nominal_q = bounded(vec(arm.poses["SEARCH_ANGLES"], "configured search joints"), "angles")
    nominal, archived_q, _ = reference
    joints = bounded(vec(arm.client.get_angles(), "current joints"), "angles")
    actual = bounded(vec(arm.client.get_coords(), "current flange"), "coords")
    if (np.max(np.abs(joints - nominal_q)) > arm.search_joint_tolerance()
            or np.linalg.norm(actual[:3] - nominal[:3]) > 3.0
            or np.max(np.abs(joints - archived_q)) > 2.5
            or orientation_error(actual[3:], nominal[3:]) > 2.5):
        raise ABATrialError("Current readback is not verified search A; no automatic move to A")
    return actual


class LinearOnly:
    """Narrow the runner's motion API and validate fresh readback at dispatch."""
    def __init__(self, arm, inhibit, anchor, reference):
        self.arm, self.raw, self.inhibit = arm, arm.client, inhibit
        self.anchor = anchor.copy()
        self.reference = reference
        self.commands = 0

    def __getattr__(self, name):
        if name in {"get_reference_frame", "get_end_type", "is_power_on", "is_all_servo_enable",
                    "get_error_information", "is_gripper_moving", "get_gripper_value",
                    "get_angles", "get_coords", "angles_to_coords"}:
            return getattr(self.raw, name)
        raise AttributeError(name)

    def is_moving(self):
        assert_no_inhibit(self.inhibit)
        return self.raw.is_moving()

    def send_coords(self, value, speed, mode, _async):
        assert_no_inhibit(self.inhibit)
        if self.commands >= 2 or (speed, mode, _async) != (3, 1, True):
            raise ABATrialError("Only two low-speed firmware-linear commands are permitted")
        ready(self.arm)
        target = bounded(vec(value, "command flange"), "coords")
        start = bounded(vec(self.raw.get_coords(), "command start flange"), "coords")
        if self.commands == 0:
            verify_a(self.arm, self.reference)
            expected_start = self.anchor
            expected_target = self.anchor + [0, 5, 0, 0, 0, 0]
        else:
            expected_start = self.anchor + [0, 5, 0, 0, 0, 0]
            expected_target = self.anchor
        if (np.linalg.norm(start[:3] - expected_start[:3]) > 1.0
                or orientation_error(start[3:], expected_start[3:]) > 1.0
                or not np.allclose(target, expected_target, atol=0.25, rtol=0)):
            raise ABATrialError("Start/target drifted outside the fixed A-B endpoints")
        assert_no_inhibit(self.inhibit)
        self.commands += 1  # never retry an ambiguous dispatch
        return self.raw.send_coords(value, speed, mode, _async=_async)


class RunnerArm:
    def __init__(self, arm, client):
        self.arm, self.client = arm, client

    def __getattr__(self, name):
        return getattr(self.arm, name)


def execute_one(output, permit, *, reference_trace, arm_factory=ArmController, capture=capture_existing,
                inhibit=COLLISION_INHIBIT, **runner_options):
    permit.check()
    if any(key not in {"clock", "sleeper", "make_plot"} for key in runner_options):
        raise ABATrialError("Trial options cannot modify the fixed path or guards")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ABATrialError("Use a new output directory; no resume")
    assert_no_inhibit(inhibit)
    reference = recorded_a(reference_trace)
    with arm_factory("execute") as arm:
        assert_no_inhibit(inhibit)
        anchor = verify_a(arm, reference)
        proxy = RunnerArm(arm, LinearOnly(arm, inhibit, anchor, reference))

        def guarded_capture(_proxy, dest, stage):
            assert_no_inhibit(inhibit)
            if stage == "A0":
                verify_a(arm, reference)
            result = capture(arm, dest, stage)
            assert_no_inhibit(inhibit)
            return result

        return run(proxy, output, mode="linear", distance_mm=5, floor=max(permit.floor_mm, reference[2]),
                   capture=guarded_capture, **runner_options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference-trace", type=Path)
    parser.add_argument("--supervisor", choices=[Attestation.ONSITE_STOP_READY.value])
    parser.add_argument("--clearance", choices=[Attestation.ENTIRE_HORIZ_PATH_CLEAR.value])
    parser.add_argument("--initial", choices=[Attestation.VERIFIED_SEARCH_A.value])
    parser.add_argument("--floor-mm", type=float)
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps({"mode": "offline plan; no device access", "interpolation": "linear",
                          "y_mm": 5, "cycles": 1, "gripper": "already open"}))
        return 0
    if args.output is None or args.reference_trace is None:
        parser.error("--output and --reference-trace are required for execution")
    permit = Permit(args.execute, *(Attestation(value) if value else None for value in
                                  (args.supervisor, args.clearance, args.initial)), args.floor_mm)
    try:
        execute_one(args.output, permit, reference_trace=args.reference_trace)
    except (ABATrialError, OSError, ValueError, TypeError) as exc:
        parser.exit(1, str(exc) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
