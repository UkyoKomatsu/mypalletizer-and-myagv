"""Offline regression tests. Never construct a real robot or ROS publisher."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import angle_geometry as geometry
import angle_experiment as experiment


spec = importlib.util.spec_from_file_location("agv_distance", Path(__file__).resolve().parents[1] / "ROS2/agv_distance.py")
agv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agv)


def odom(x=0., y=0., yaw=0.):
    return dict(x=x, y=y, yaw=yaw, frame_id="odom", child_frame_id="base_link")


class GeometryTests(unittest.TestCase):
    def test_300_mm_30_deg(self):
        retreat, dz = geometry.orbit_offset(300., 30.)
        self.assertAlmostEqual(retreat, 150.)
        self.assertAlmostEqual(dz, -40.1923788647)

    def test_camera_range_and_optical_axis_for_both_mount_directions(self):
        zero = np.diag([1., -1., -1., 1.])
        zero[:3, 3] = [170., 30., 330.]
        target = np.array([170., 30., 30.])
        for mounting_yaw in [0., 90., 180.]:
            for angle in [0., 1., 5., 30., 45.]:
                retreat, _ = geometry.orbit_offset(300., angle)
                current = odom(-retreat/1000. + .001, .0005, .0003)
                transform = geometry.base_transform(odom(), current, mounting_yaw, [60., 0., 180.])
                camera = geometry.camera_orbit(zero, 300., angle, [-1., 0.], mounting_yaw, transform)
                target_current = np.linalg.inv(transform) @ np.r_[target, 1.]
                sight = target_current[:3]-camera[:3, 3]
                self.assertAlmostEqual(np.linalg.norm(sight), 300.)
                np.testing.assert_allclose(sight/300., camera[:3, 2], atol=1e-12)

    def test_camera_mount_rotation_and_translation_are_compensated(self):
        mount = np.eye(4)
        mount[:3, 3] = [30., -17., 39.]
        wanted = np.diag([1., -1., -1., 1.])
        wanted[:3, 3] = [100., 10., 300.]
        from arm_controller import rotation_from_rpy, rpy_from_rotation
        pose = experiment.flange_pose(wanted, mount, rpy_from_rotation)
        actual = experiment.pose_matrix(pose, rotation_from_rpy) @ mount
        np.testing.assert_allclose(actual, wanted, atol=1e-10)

    def test_return_transform_includes_return_residual_and_heading(self):
        start = odom(3., -1., .4)
        away = odom(*agv.target_position(start, -.15, 0.), yaw=.401)
        home = odom(*agv.target_position(start, .001, -.0005), yaw=.4002)
        a = geometry.base_transform(start, away, 0., [100., 0., 200.])
        h = geometry.base_transform(start, home, 0., [100., 0., 200.])
        point = np.array([200., 0., 15., 1.])
        in_away = np.linalg.inv(a) @ point
        in_home = np.linalg.inv(h) @ a @ in_away
        np.testing.assert_allclose(h @ in_home, point, atol=1e-10)

    def test_invalid_geometry_rejected(self):
        for distance, angle in [(0., 0.), (float("nan"), 30.), (300., -1.), (300., 46.)]:
            with self.assertRaises(ValueError):
                geometry.orbit_offset(distance, angle)
        with self.assertRaises(ValueError):
            geometry.body_displacement(odom(), dict(odom(), frame_id="different"))


class DriveTests(unittest.TestCase):
    def test_target_uses_starting_heading(self):
        target = agv.target_position(odom(2., 3., np.pi/2), -.15, 0.)
        np.testing.assert_allclose(target, [2., 2.85])

    def test_velocity_is_bounded_and_world_error_converted_to_body(self):
        vx, vy, wz = agv.velocity(odom(0., 0., np.pi/2), [0., -.15], np.pi/2, .01)
        self.assertAlmostEqual(vx, -.01)
        self.assertAlmostEqual(vy, 0.)
        self.assertEqual(wz, 0.)
        for x, y in [(1., 1.), (-.2, .1), (.001, 0.)]:
            vx, vy, wz = agv.velocity(odom(), [x, y], .2, .01)
            self.assertLessEqual(np.hypot(vx, vy), .0100000001)
            self.assertLessEqual(abs(wz), .03)

    def test_stale_odometry_does_not_send_nonzero_velocity(self):
        drive = agv.OdometryDrive.__new__(agv.OdometryDrive)
        drive.current = dict(odom(), vx=0., vy=0., wz=0.)
        drive.received = 0.
        drive.sequence = 1
        drive.args = SimpleNamespace(cmd_topic="/cmd_vel", speed=.01, max_distance=.35, tolerance=.002)
        drive.publisher = SimpleNamespace(get_subscription_count=lambda: 1,
                                          publish=lambda _: self.fail("Must not publish with stale odometry"))
        drive.node = SimpleNamespace(count_publishers=lambda _: 1)
        drive.wait_stopped = lambda: dict(drive.current)
        drive.spin = lambda: None
        with self.assertRaisesRegex(RuntimeError, "stale"):
            drive.move(odom(), -.15, 0.)


class TrialOrderTests(unittest.TestCase):
    def exercise_trial(self, fail_return=False):
        from contextlib import nullcontext
        from arm_controller import rotation_from_rpy, rpy_from_rotation, PickPlan
        events = []
        pose = np.array([100., 0., 300., 180., 0., 0.])
        state = dict(pose=pose.copy())

        class FakeArm:
            def __init__(self, mode):
                self.poses = {}
                self.client = SimpleNamespace(get_angles=lambda: [0.]*6)
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def check_ready(self): pass
            def check_error(self): pass
            def set_gripper(self, *, opening): events.append("open" if opening else "close")
            def check_linear_path(self, *unused): pass
            def solve(self, *unused): return np.zeros(6)
            def gripper_tip(self, p): return p[:3]
            def measured_linear(self, p, *unused): state["pose"] = p.copy()
            def pick_centered(self, *unused, **kwargs):
                self_test.assertFalse(kwargs["lift_and_stow"])
                events.append("close")
                return dict(target_error_mm=[0., 0., 0.])
            def stop(self): events.append("arm_stop")

        class FakeDrive:
            origin = "/tmp/test-origin.json"
            def call(self, command, x=0., y=0.):
                if command == "inspect":
                    current = odom(-.15 if "away" in events and "return" not in events else 0.)
                    return dict(origin=odom(), current=current)
                if x:
                    events.append("away")
                    return dict(origin=odom(), current=odom(-.15))
                events.append("return")
                if fail_return:
                    raise RuntimeError("return failed")
                return dict(origin=odom(), current=odom(.001))

        class FakeCamera:
            def __init__(self, *unused):
                self.pipeline = SimpleNamespace(get_active_profile=lambda: None)
            def __enter__(self): return self
            def __exit__(self, *_): pass

        class FakeGravity:
            def __init__(self, *_): pass
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def down_in_camera(self): return np.array([.5, 0., np.sqrt(.75)])

        def survey(*unused, on_frame):
            events.append("survey")
            on_frame.last = dict(target=dict(camera_mm=[0., 0., 300.]))
            return pose, pose, 0., 8.

        self_test = self
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(distance_mm=300., arm_origin_agv_mm=None, angle_tolerance_deg=2.,
                                   range_tolerance_mm=10., color="yellow", shape="LEGO_2_4", output=Path(tmp), baseline=None)
            reference = dict(zero_flange_pose=pose, zero_camera=experiment.pose_matrix(pose, rotation_from_rpy),
                             mount=np.eye(4), agv_origin=odom())
            directory = Path(tmp) / "trial_001"
            directory.mkdir()
            plan = PickPlan(*[pose.copy() for _ in range(6)])
            with patch.object(experiment, "hardware", return_value=(FakeArm, rotation_from_rpy, rpy_from_rotation,
                                                                      FakeCamera, FakeGravity, lambda _: state["pose"])), \
                    patch("center_grasp.survey_center", side_effect=survey), \
                    patch("center_grasp.plan_center", return_value=plan), \
                    patch.object(experiment, "capture_grasp", return_value=dict(midpoint_px=[300., 200.])), \
                    patch.object(experiment, "aggregate"), patch("builtins.input", return_value=""):
                if fail_return:
                    with self.assertRaisesRegex(RuntimeError, "return failed"):
                        experiment.trial(args, reference, FakeDrive(), directory, 1, 30.)
                else:
                    experiment.trial(args, reference, FakeDrive(), directory, 1, 30.)
            saved = json.loads((directory / "result.json").read_text(encoding="utf-8"))
            return events, saved

    def test_grasp_only_after_measured_return(self):
        events, saved = self.exercise_trial()
        self.assertLess(events.index("away"), events.index("survey"))
        self.assertLess(events.index("survey"), events.index("return"))
        self.assertLess(events.index("return"), events.index("close"))
        self.assertAlmostEqual(saved["grasp_after_return"][0], -51.)
        self.assertEqual(saved["status"], "grasped")

    def test_failed_return_never_closes_gripper(self):
        events, saved = self.exercise_trial(fail_return=True)
        self.assertNotIn("close", events)
        self.assertEqual(saved["status"], "failed")
        self.assertIn("return failed", saved["error"])


if __name__ == "__main__":
    unittest.main()
