"""No device access: tests inject SimulatedArm."""
import json
import tempfile
from pathlib import Path
import unittest

from dots_aba_motion import ABATrialError, SimulatedArm, fake_capture, run


class Tests(unittest.TestCase):
    def invoke(self, arm, out, mode="joint", distance=15, floor=70):
        return run(arm, out, mode=mode, distance_mm=distance, floor=floor,
                   capture=fake_capture, sleeper=lambda _: None, make_plot=False)

    def test_both_modes_and_distances(self):
        for mode in ("joint", "linear"):
            for distance in (5, 10, 15):
                with self.subTest(mode=mode, distance=distance), tempfile.TemporaryDirectory() as d:
                    out = Path(d) / "fresh"
                    arm = SimulatedArm()
                    rows = self.invoke(arm, out, mode, distance)
                    self.assertEqual(["A0", "B0", "A1"],
                        [r["stage"] for r in rows if r["kind"] == "observation"])
                    self.assertEqual([mode, mode], [q[0] for q in arm.client.commands])
                    self.assertEqual(0, arm.stops)
                    self.assertEqual("collected", rows[-1]["status"])
                    legs = [r["leg"] for r in rows if r["kind"] == "command"]
                    self.assertEqual(distance, legs[0]["target_tip_mm"][1])
                    self.assertEqual(0, legs[1]["target_tip_mm"][1])
                    self.assertEqual(legs[0]["target_tip_mm"][2], legs[1]["target_tip_mm"][2])
                    if mode == "linear":
                        self.assertIsNone(legs[0]["command_joints_deg"])
                        self.assertEqual(1, arm.client.commands[0][3])

    def test_recorded_height_drop_stops_before_return(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "fresh"
            arm = SimulatedArm(fault=True)
            with self.assertRaisesRegex(ABATrialError, "tip_below_floor"):
                self.invoke(arm, out)
            rows = [json.loads(line) for line in (out / "trajectory.jsonl").read_text().splitlines()]
            self.assertEqual(1, arm.stops)
            self.assertEqual(1, len(arm.client.commands))
            self.assertEqual("failed", rows[-1]["status"])
            self.assertTrue(rows[-1]["stop_attempted"])

    def test_unreachable_preflight_never_sends_or_stops(self):
        with tempfile.TemporaryDirectory() as d:
            arm = SimulatedArm(unreachable=True)
            with self.assertRaisesRegex(ABATrialError, "IK failure"):
                self.invoke(arm, Path(d) / "fresh", "linear")
            self.assertEqual([], arm.client.commands)
            self.assertEqual(0, arm.stops)

    def test_absolute_floor_not_lowered(self):
        with tempfile.TemporaryDirectory() as d:
            arm = SimulatedArm()
            with self.assertRaisesRegex(ABATrialError, "predicted minimum"):
                self.invoke(arm, Path(d) / "fresh", floor=80)
            self.assertEqual([], arm.client.commands)

    def test_invalid_output_does_not_send(self):
        with tempfile.TemporaryDirectory() as d:
            arm = SimulatedArm()
            with self.assertRaises(FileExistsError):
                self.invoke(arm, Path(d))
            self.assertEqual([], arm.client.commands)

    def test_report_uses_utc_and_stop_row(self):
        with tempfile.TemporaryDirectory() as d:
            arm = SimulatedArm()
            rows = self.invoke(arm, Path(d) / "fresh")
            self.assertTrue(rows[-1]["timestamp_utc"].endswith("+00:00"))
            self.assertTrue(all("stop_reason" in r for r in rows if r["kind"] == "telemetry"))


if __name__ == "__main__":
    unittest.main()
