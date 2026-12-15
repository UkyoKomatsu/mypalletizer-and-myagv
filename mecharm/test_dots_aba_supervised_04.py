"""All tests use deterministic mock devices, never sockets or cameras."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from dots_aba_motion import ABATrialError, SimulatedArm, fake_capture
from dots_aba_supervised_04 import (
    Attestation, MIN_APPROVED_FLOOR_MM, Permit, REFERENCE_RUN, execute_one, main,
)


class Tests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base = Path(d.name)
        self.trace = self.base / REFERENCE_RUN / "observations.json"
        self.trace.parent.mkdir()
        self.output = self.base / "a"
        self.inhibit = self.base / "inhibit"
        self.arm = SimulatedArm()
        self.arm.poses = {"SEARCH_ANGLES": [0] * 6}
        self.arm.search_joint_tolerance = lambda: 2.5
        self.factory = Mock(side_effect=lambda _: contextlib.nullcontext(self.arm))
        self.permit = Permit(True, Attestation.ONSITE_STOP_READY, Attestation.ENTIRE_HORIZ_PATH_CLEAR,
                             Attestation.VERIFIED_SEARCH_A, MIN_APPROVED_FLOOR_MM)
        self.trace.write_text(json.dumps({"samples": [{"actual_flange_pose": self.arm.client.get_coords(),
                                                        "angles": [0] * 6}],
                                          "tip_floor_mm": MIN_APPROVED_FLOOR_MM}), encoding="utf-8")

    def invoke(self, permit=None, capture=fake_capture):
        return execute_one(self.output, permit or self.permit, reference_trace=self.trace,
                           arm_factory=self.factory, capture=capture, inhibit=self.inhibit,
                           sleeper=lambda _: None, make_plot=False)

    def test_default_is_offline(self):
        with patch("dots_aba_supervised_04.execute_one") as act, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(0, main([]))
            act.assert_not_called()

    def test_incomplete_or_untyped_attestation_refuses_before_factory(self):
        for permit in (Permit(True), Permit(1), Permit(True, "onsite-stop-ready"),
                       Permit(True, self.permit.supervisor, self.permit.clearance, self.permit.initial, 74)):
            with self.assertRaises(ABATrialError):
                self.invoke(permit)
        self.factory.assert_not_called()

    def test_b_cannot_become_new_a(self):
        self.arm.client.q[0] = 5
        with self.assertRaisesRegex(ABATrialError, "not verified search A"):
            self.invoke()
        self.assertEqual([], self.arm.client.commands)

    def test_collision_inhibit_blocks_before_factory(self):
        self.inhibit.write_text("inhibited")
        with self.assertRaisesRegex(ABATrialError, "Collision inhibit"):
            self.invoke()
        self.factory.assert_not_called()

    def test_gripper_must_be_open(self):
        self.arm.client.get_gripper_value = lambda _: 30
        with self.assertRaisesRegex(ABATrialError, "open"):
            self.invoke()
        self.assertEqual([], self.arm.client.commands)

    def test_only_one_cycle_plus_y_5(self):
        rows = self.invoke()
        self.assertEqual(["A0","B0","A1"], [r["stage"] for r in rows if r["kind"] == "observation"])
        commands = self.arm.client.commands
        self.assertEqual(2, len(commands))
        self.assertEqual([5,0], [c[1][1] for c in commands])
        self.assertTrue(all(c[0] == "linear" and c[2:] == (3,1,True) for c in commands))
        self.assertEqual(commands[0][1][2:], commands[1][1][2:])
        self.assertEqual(0,self.arm.stops)

    def test_fault_stops_without_return_or_resume(self):
        self.arm.client.fault = True
        with self.assertRaisesRegex(ABATrialError, "tip_below_floor"):
            self.invoke()
        self.assertEqual(1, len(self.arm.client.commands))
        self.assertEqual(1, self.arm.stops)
        with self.assertRaisesRegex(ABATrialError, "no resume"):
            self.invoke()
        self.assertEqual(1, len(self.arm.client.commands))

    def test_interlock_during_capture_blocks_outbound(self):
        def capture(*_):
            self.inhibit.write_text("inhibited")
            return {}
        with self.assertRaisesRegex(ABATrialError, "Collision inhibit"):
            self.invoke(capture=capture)
        self.assertEqual([], self.arm.client.commands)


if __name__ == "__main__":
    unittest.main()
