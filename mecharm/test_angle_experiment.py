"""Offline regression tests. Never construct a real robot or ROS publisher."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

import numpy as np

import angle_geometry as geometry
import angle_experiment as experiment


spec = importlib.util.spec_from_file_location("agv_distance", Path(__file__).resolve().parents[1] / "ROS2/agv_distance.py")
agv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agv)
native_spec = importlib.util.spec_from_file_location("agv_pulse", Path(__file__).resolve().parents[1] / "ROS2/agv_pulse.py")
native = importlib.util.module_from_spec(native_spec)
native_spec.loader.exec_module(native)


def odom(x=0., y=0., yaw=0.):
    return dict(x=x, y=y, yaw=yaw, frame_id="odom", child_frame_id="base_link")


class GeometryTests(unittest.TestCase):
    def test_retreat_only_policy_rejects_forward_turn_drift_and_expiry(self):
        p=dict(mode='retreat_only',origin=odom(),max_retreat_m=.04,expires_unix=200.)
        self.assertIsNone(native.motion_policy_error(p,odom(),-.01,0.,100.))
        self.assertIsNone(native.motion_policy_error(p,odom(-.029),-.01,0.,100.))
        for current,x,y,now in [(odom(),.01,0.,100.),(odom(),-.01,.01,100.),
                (odom(),-.02,0.,100.),(odom(-.041),-.01,0.,100.),
                (odom(y=.011),-.01,0.,100.),(odom(yaw=np.radians(.6)),-.01,0.,100.),
                (odom(),-.01,0.,201.)]:
            self.assertIsNotNone(native.motion_policy_error(p,current,x,y,now))
        self.assertIsNotNone(native.motion_policy_error({},odom(),-.01,0.,100.))

    def test_bounded_recovery_never_allows_forward_near_declared_initial_position(self):
        p=dict(mode='bounded_recovery',origin=odom(),max_retreat_m=.04,
               forward_stop_back_m=.015,expires_unix=200.)
        self.assertIsNone(native.motion_policy_error(p,odom(-.030),.02,0.,100.))
        self.assertIsNotNone(native.motion_policy_error(p,odom(-.014),.02,0.,100.))
        self.assertIsNotNone(native.motion_policy_error(p,odom(),.02,0.,100.))
        self.assertIsNotNone(native.motion_policy_error(p,odom(-.020),.02,.01,100.))
        self.assertIsNone(native.motion_policy_error(p,odom(),-.01,0.,100.))

    def test_old_reference_rejected_after_user_declares_new_initial_position(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);active=root/'current.json';reference=root/'reference.json'
            experiment.write_json(active,dict(setup_id='new-initial-position'))
            experiment.write_json(reference,dict(setup_id='old-origin'))
            with patch.object(experiment,'CURRENT_SETUP',active):
                with self.assertRaisesRegex(ValueError,'old setup'):
                    experiment.read_reference(SimpleNamespace(reference=reference))

    def test_agv_arrival_reports_compensated_cross_track_separately(self):
        drive=native.LocalDrive.__new__(native.LocalDrive)
        current=odom(.003,.012,np.radians(2.5))
        drive.args=SimpleNamespace(max_distance=.35,speed=.005,tolerance=.005,
            heading_tolerance_deg=5.,cross_track_tolerance=.020)
        drive.stopped=lambda **kw:current.copy()
        drive.enable=lambda enabled:None
        drive.lease_check=lambda:None
        result=drive.move(odom(),0.,0.)
        self.assertGreater(result['error_m'],drive.args.tolerance)
        self.assertLess(abs(result['longitudinal_error_m']),drive.args.tolerance)
        self.assertAlmostEqual(abs(result['cross_track_error_m']),.012)
        drive.args.cross_track_tolerance=.010
        with self.assertRaisesRegex(RuntimeError,'Cross-track'):
            drive.move(odom(),0.,0.)

    def test_delayed_forward_pulse_stops_at_first_motion_and_sends_zero(self):
        drive = native.LocalDrive.__new__(native.LocalDrive)
        now = [100.]
        sent=[]
        drive.args=SimpleNamespace(lease_stdin=False)
        drive.current=dict(x=0.,y=0.,vx=0.,vy=0.)
        drive.received=100.;drive.pulses=[]
        drive.publish=lambda x=0.,y=0.:sent.append((x,y))
        def spin():
            now[0]+=.01;drive.received=now[0]
            if now[0]>=100.3:
                drive.current.update(x=drive.current['x']+.001,vx=.02)
        drive.spin=spin
        drive.stopped=lambda **kw:dict(drive.current, vx=0.,vy=0.)
        with patch.object(native.time,"monotonic",side_effect=lambda:now[0]):
            receipt=drive.pulse(.02,0.,.4,stop_after_m=.002,velocity_limit=.04)
        self.assertGreaterEqual(receipt['displacement_m'],.002)
        self.assertLess(receipt['stopped_after_s'],.4)
        self.assertEqual(sent[-1],(0.,0.))
        self.assertIn((.02,0.),sent)

    def test_300_mm_30_deg(self):
        retreat, dz = geometry.orbit_offset(300., 30.)
        self.assertAlmostEqual(retreat, 150.)
        self.assertAlmostEqual(dz, -40.1923788647)

    def test_camera_range_and_optical_axis_for_both_mount_directions(self):
        zero = np.diag([1., -1., -1., 1.])
        zero[:3, 3] = [170., 30., 330.]
        target = np.array([170., 30., 30.])
        for mounting_yaw in [0., 90., 180.]:
            for angle in [0., 1., 5., 15., 30., 45., 50., 60., 70., 80., 90.]:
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
        for distance, angle in [(0., 0.), (float("nan"), 30.), (300., -1.), (300., 91.)]:
            with self.assertRaises(ValueError):
                geometry.orbit_offset(distance, angle)
        with self.assertRaises(ValueError):
            geometry.body_displacement(odom(), dict(odom(), frame_id="different"))


class DriveTests(unittest.TestCase):
    def test_reset_retracts_open_jaws_before_returning_over_table(self):
        poses = [np.array([0.,0.,-8.,0.,0.,0.])]
        client = SimpleNamespace(get_gripper_value=lambda _:100, is_gripper_moving=lambda:0)
        commands = []
        def move(command, expected, floor, stage, **kwargs):
            commands.append((command.copy(), floor, kwargs))
            poses[0] = expected.copy()
        def retract(point,rpy,floor,stage,**kwargs):
            target=np.r_[point,rpy]
            commands.append((target.copy(),floor,dict(joint_retraction=True)))
            poses[0]=target.copy()
            return target,np.zeros(6)
        arm = SimpleNamespace(client=client, gripper_tip=lambda pose:pose[:3],
                              measured_linear=move, move_tip_level=retract,
                              check_linear_path=lambda *args:None)
        reference = np.array([20.,0.,100.,0.,0.,0.])
        with patch.object(experiment.config,'GRIPPER_OPEN_VALUE',100):
            result = experiment.reset_open_gripper(arm,reference,0.,lambda _:poses[0].copy())
        self.assertEqual(len(commands),2)
        np.testing.assert_allclose(commands[0][0][:3],[0.,0.,45.])
        self.assertTrue(commands[0][2]['joint_retraction'])
        np.testing.assert_allclose(commands[1][0],reference)
        self.assertIn('returned_pose',result)

    def test_reset_refuses_closed_jaws_without_motion(self):
        arm = SimpleNamespace(client=SimpleNamespace(get_gripper_value=lambda _:40,
                                                     is_gripper_moving=lambda:0))
        with patch.object(experiment.config,'GRIPPER_OPEN_VALUE',100):
            with self.assertRaisesRegex(RuntimeError,'爪の開放'):
                experiment.reset_open_gripper(arm,np.zeros(6),0.,lambda _:self.fail('No motion'))

    def test_docker_read_and_cancel_use_same_selected_middleware(self):
        args = SimpleNamespace(container='test', docker_repo='/repo', agv_speed=.01,
                               ros_rmw='rmw_cyclonedds_cpp',
                               cyclonedds_uri='file:///tmp/peers.xml')
        drive = experiment.DockerAgv(args, 'transport-test')
        process = Mock()
        process.communicate.side_effect = [KeyboardInterrupt(), ('', '')]
        with patch.object(experiment.subprocess, 'Popen', return_value=process) as launch, \
                patch.object(experiment.subprocess, 'run') as cancel:
            with self.assertRaises(KeyboardInterrupt):
                drive.call('snapshot')
        started = launch.call_args.args[0]
        stopped = cancel.call_args.args[0]
        for cmd in (started, stopped):
            self.assertIn('RMW_IMPLEMENTATION=rmw_cyclonedds_cpp', cmd)
            self.assertIn('CYCLONEDDS_URI=file:///tmp/peers.xml', cmd)
        self.assertIn('cancel', stopped)
        process.kill.assert_called_once()

    def test_legacy_docker_arguments_keep_fastdds_default(self):
        args = SimpleNamespace(container='test')
        self.assertEqual(experiment.DockerAgv(args, 'test').docker_exec('python3'),
                         ['docker', 'exec', '-e', 'RMW_IMPLEMENTATION=rmw_fastrtps_cpp',
                          'test', 'python3'])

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


    def test_reported_overspeed_and_delayed_feedback_abort_before_publish(self):
        for overspeed in (True, False):
            drive = agv.OdometryDrive.__new__(agv.OdometryDrive)
            drive.current = dict(odom(), stamp=90. if overspeed else 89., vx=.1 if overspeed else 0., vy=0., wz=0.)
            drive.received, drive.clock_offset, drive.sequence = 100., 10., 1
            drive.args = SimpleNamespace(cmd_topic="/cmd_vel", speed=.01, max_distance=.35, tolerance=.002)
            drive.publisher = SimpleNamespace(get_subscription_count=lambda: 1,
                                              publish=lambda _: self.fail("Must abort before a nonzero command"))
            drive.node = SimpleNamespace(count_publishers=lambda _: 1)
            drive.wait_stopped = lambda: dict(odom())
            drive.spin = lambda: None
            with patch.object(agv.time, "monotonic", return_value=100.):
                with self.assertRaisesRegex(RuntimeError, "speed" if overspeed else "lag"):
                    drive.move(odom(), -.02, 0.)

    def test_actual_stop_must_be_confirmed(self):
        drive = agv.OdometryDrive.__new__(agv.OdometryDrive)
        drive.sequence, drive.received = 1, 100.
        drive.current = dict(vx=.1, vy=0., wz=0.)
        sent = []
        drive.publisher = SimpleNamespace(publish=lambda msg: sent.append(msg))
        drive.Twist = lambda: SimpleNamespace(linear=SimpleNamespace(x=0., y=0.), angular=SimpleNamespace(z=0.))
        drive.commands = []
        drive.spin = lambda: None
        now = [100.]
        def clock():
            now[0] += .05
            drive.received = now[0]
            drive.sequence += 1
            return now[0]
        with patch.object(agv.time, "monotonic", side_effect=clock):
            with self.assertRaisesRegex(RuntimeError, "stopped feedback was not confirmed"):
                drive.stop()
        self.assertTrue(sent)
        self.assertTrue(all(msg.linear.x == 0. and msg.linear.y == 0. for msg in sent))

    def test_motion_inhibit_prevents_ros_initialization(self):
        with TemporaryDirectory() as temporary:
            fault = Path(temporary) / "inhibit.json"
            fault.write_text('{"reason":"Measured speed exceeded limit"}')
            with patch.object(agv, "INHIBIT", fault), patch.object(agv, "OdometryDrive") as constructor:
                self.assertEqual(agv.main(["move", "--origin", "/tmp/test/origin.json", "--x-m", "-.02"]), 1)
                constructor.assert_not_called()


class TrialOrderTests(unittest.TestCase):
    def test_resume_cannot_mix_descent_modes(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            experiment.write_json(root/'experiment.json',dict(arguments=dict(descent_mode='tool-z')))
            args=SimpleNamespace(execute=True,resume=True,output=root,descent_mode='joint')
            with patch.object(experiment,'COLLISION_INHIBIT',root/'absent'), \
                    patch.object(experiment,'read_reference',return_value={}), \
                    patch.object(experiment,'preflight') as preflight:
                with self.assertRaisesRegex(ValueError,'Descent mode changed'):
                    experiment.run(args)
                preflight.assert_not_called()

    def test_resume_preserves_failed_trial_and_continues_count(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing = root/"trial_001/result.json"
            experiment.write_json(existing, dict(trial=1,angle_deg=0.,status="failed"))
            original = existing.read_bytes()
            (root/"trial_002").mkdir()  # Interrupted at the placement prompt.
            experiment.write_json(root/"baseline.json",dict(midpoint_px=[10.,20.]))
            experiment.write_json(root/"experiment.json",dict(original_session=True))
            args = SimpleNamespace(execute=True,resume=True,output=root,baseline=None,angles=[0.],trials=2)
            made=[]
            def preflight(unused):
                experiment.write_json(root/"preflight.json",dict(search_plans=[dict(angle_deg=0.,available=True)]))
                return 0
            def trial(a,r,d,directory,index,angle):
                made.append(index)
                experiment.write_json(directory/"result.json",dict(trial=index,angle_deg=angle,status="failed"))
            with patch.object(experiment,"COLLISION_INHIBIT",root/"no_collision_flag.json"), \
                    patch.object(experiment,"read_reference",return_value=dict(agv_origin_file="/tmp/test.json")), \
                    patch.object(experiment,"preflight",side_effect=preflight), \
                    patch.object(experiment,"trial",side_effect=trial), \
                    patch.object(experiment.subprocess,"check_output",return_value="offline\n"), \
                    patch("builtins.input",return_value=""):
                self.assertEqual(experiment.run(args),0)
            self.assertEqual(made,[3])
            self.assertEqual(existing.read_bytes(),original)
            self.assertTrue(json.loads((root/"experiment.json").read_text())["original_session"])

    def exercise_trial(self, fail_return=False, angle=30., fail_reset=False, need_level=False):
        from contextlib import nullcontext
        from arm_controller import rotation_from_rpy, rpy_from_rotation, PickPlan
        events = []
        pose = np.array([100., 0., 300., 180., 0., 0.])
        state = dict(pose=pose.copy(),tilt=5. if need_level else angle)

        class FakeArm:
            def __init__(self, mode):
                self.poses = {}
                self.client = SimpleNamespace(get_angles=lambda: [0.]*6,
                    get_gripper_value=lambda _:100,is_gripper_moving=lambda:0)
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def check_ready(self): pass
            def check_error(self): pass
            def set_gripper(self, *, opening): events.append("open" if opening else "close")
            def check_linear_path(self, *unused): pass
            def solve(self, *unused): return np.zeros(6)
            def gripper_tip(self, p): return p[:3]
            def measured_linear(self, p, *unused): state["pose"] = p.copy()
            def move_tip_level(self, point, rpy, *unused, **kwargs):
                state["pose"] = np.r_[point, rpy]
                return state["pose"], np.zeros(6)
            def tip_joint_path_above(self, *unused): return True
            def move_search(self): events.append("common_grasp_start")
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
            def down_in_camera(self):
                theta = np.radians(state['tilt'])
                return np.array([np.sin(theta), 0., np.cos(theta)])

        def survey(*unused, on_frame):
            events.append("survey")
            on_frame.last = dict(target=dict(camera_mm=[0., 0., 300.]))
            return pose, pose, 0., 8.

        def level(*unused):
            events.append('pre_capture_imu_level');state['tilt']=0.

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
                    patch("lego_hover.level_camera", side_effect=level), \
                    patch("center_grasp.plan_center", return_value=plan), \
                    patch.object(experiment, "capture_grasp", return_value=dict(midpoint_px=[300., 200.])), \
                    patch.object(experiment, "aggregate"), patch("builtins.input", return_value=""):
                if fail_return:
                    with self.assertRaisesRegex(RuntimeError, "return failed"):
                        experiment.trial(args, reference, FakeDrive(), directory, 1, angle)
                elif fail_reset:
                    with patch.object(experiment, "reset_open_gripper", side_effect=RuntimeError("reset failed")):
                        with self.assertRaisesRegex(RuntimeError, "reset failed"):
                            experiment.trial(args, reference, FakeDrive(), directory, 1, angle)
                else:
                    experiment.trial(args, reference, FakeDrive(), directory, 1, angle)
            saved = json.loads((directory / "result.json").read_text(encoding="utf-8"))
            return events, saved

    def test_grasp_only_after_measured_return(self):
        events, saved = self.exercise_trial()
        self.assertLess(events.index("away"), events.index("survey"))
        self.assertLess(events.index("survey"), events.index("return"))
        self.assertLess(events.index("return"), events.index("close"))
        self.assertLess(events.index("return"), events.index("common_grasp_start"))
        self.assertLess(events.index("common_grasp_start"), events.index("close"))
        self.assertAlmostEqual(saved["grasp_after_return"][0], -51.)
        self.assertEqual(saved["status"], "grasped")

    def test_failed_return_never_closes_gripper(self):
        events, saved = self.exercise_trial(fail_return=True)
        self.assertNotIn("close", events)
        self.assertEqual(saved["status"], "failed")
        self.assertIn("return failed", saved["error"])

    def test_zero_degree_trial_never_requests_base_motion(self):
        events, saved = self.exercise_trial(angle=0.)
        self.assertNotIn("away", events)
        self.assertNotIn("return", events)
        self.assertIn("close", events)
        self.assertEqual(saved["status"], "grasped")

    def test_failed_reset_preserves_the_already_recorded_grasp(self):
        events,saved=self.exercise_trial(fail_reset=True)
        self.assertIn('close',events)
        self.assertEqual(saved['status'],'grasped')
        self.assertEqual(saved['post_grasp_status'],'failed')
        self.assertEqual(saved['error'],'reset failed')

    def test_zero_leveling_happens_before_the_only_survey(self):
        events,saved=self.exercise_trial(angle=0.,need_level=True)
        self.assertLess(events.index('pre_capture_imu_level'),events.index('survey'))
        self.assertEqual(events.count('survey'),1)
        self.assertAlmostEqual(saved['pre_level_camera_angle_deg'],5.)
        self.assertAlmostEqual(saved['measured_angle_deg'],0.)


class MeasurementTests(unittest.TestCase):
    def test_stopped_samples_do_not_imply_observed_motion(self):
        result=experiment.motion_sampling_summary([
            dict(stage='descent',elapsed_s=t,moving=0) for t in [1.1,1.3,1.5]])['descent']
        self.assertEqual(result['moving_samples'],0)
        self.assertEqual(result['samples'],3)
        self.assertAlmostEqual(result['first_sample_delay_s'],1.1)

    def test_joint_descent_rejects_model_drift_and_invalid_calibration(self):
        from arm_controller import ArmController,ArmError
        arm=ArmController.__new__(ArmController)
        arm.client=SimpleNamespace(get_angles=lambda:[0.]*6,
            get_coords=lambda:[0.,0.,100.,180.,0.,0.],is_moving=lambda:0,
            angles_to_coords=lambda q:[4.,0.,100.-50.*q[1],180.,0.,0.])
        arm.gripper_tip=lambda pose:pose[:3]
        arm.solve=lambda *args:np.array([0.,1.,0.,0.,0.,0.])
        arm.tip_joint_path_above=lambda *args:True
        arm.send_and_measure_linear=Mock()
        target=np.array([0.,0.,50.,180.,0.,0.])
        with self.assertRaises(ArmError):arm.measured_joint_descent(target,0.,[5.,0.,0.,0.,0.,0.])
        with self.assertRaisesRegex(ArmError,'下降経路'):arm.measured_joint_descent(target,0.,np.zeros(6))
        arm.send_and_measure_linear.assert_not_called()
        arm.client.angles_to_coords=lambda q:[0.,0.,100.-50.*q[1],180.,0.,0.]
        arm.measured_joint_descent(target,0.,np.zeros(6))
        np.testing.assert_allclose(arm.send_and_measure_linear.call_args.kwargs['joint_angles'],[0.,1.,0.,0.,0.,0.])
        self.assertEqual(arm.joint_descent_plan['model_max_lateral_mm'],0.)

    def test_joint_command_uses_same_live_guard_without_cartesian_command(self):
        from arm_controller import ArmController,ArmError
        arm=ArmController.__new__(ArmController)
        arm.client=SimpleNamespace(send_angles=Mock(),send_coords=Mock(),
            is_moving=lambda:0,get_coords=lambda:[5.8,0.,50.,180.,0.,0.])
        arm.check_error=lambda:None;arm.gripper_tip=lambda pose:pose[:3]
        goal=np.array([0.,0.,50.,180.,0.,0.]);angles=np.zeros(6)
        with self.assertRaisesRegex(ArmError,'5.80'):
            arm.send_and_measure_linear(goal,goal,0.,'joint probe',vertical_tip_xy=np.zeros(2),joint_angles=angles)
        arm.client.send_angles.assert_called_once()
        arm.client.send_coords.assert_not_called()
        self.assertEqual(arm.linear_motion_measurements[-1]['command_angles'],[0.]*6)

    def test_vertical_guard_saves_the_sample_that_triggered_stop(self):
        from arm_controller import ArmController,ArmError
        arm=ArmController.__new__(ArmController)
        actual=np.array([5.8,0.,100.,180.,0.,0.])
        arm.client=SimpleNamespace(send_coords=lambda *args,**kw:None,
                                   is_moving=lambda:0,get_coords=lambda:actual.tolist())
        arm.check_error=lambda:None
        arm.gripper_tip=lambda pose:pose[:3]
        expected=np.array([0.,0.,100.,180.,0.,0.])
        with self.assertRaisesRegex(ArmError,'5.80'):
            arm.send_and_measure_linear(expected,expected,0.,'test descent',
                                        vertical_tip_xy=np.array([0.,0.]))
        self.assertEqual(len(arm.linear_motion_measurements),1)
        self.assertAlmostEqual(arm.linear_motion_measurements[-1]['lateral_error_mm'],5.8)
        self.assertEqual(arm.linear_motion_measurements[-1]['actual_tip_mm'][0],5.8)

    def test_alignment_retries_transient_missing_feedback_but_stops_on_repeated_loss(self):
        from arm_controller import ArmController,ArmError
        from unittest.mock import Mock
        arm=ArmController.__new__(ArmController)
        pose=np.array([0.,0.,100.,180.,0.,0.]);arm.check_error=lambda:None
        arm.gripper_tip=lambda p:p[:3]
        arm.client=SimpleNamespace(is_moving=Mock(side_effect=[-1,0,0,0,0]),get_coords=Mock(return_value=pose))
        now=[0.]
        def clock():now[0]+=.2;return now[0]
        with patch('arm_controller.sleep'),patch('arm_controller.monotonic',side_effect=clock):
            np.testing.assert_allclose(arm.stopped_alignment_pose(pose,'test'),pose)
        arm.client.is_moving=Mock(return_value=-1)
        with patch('arm_controller.sleep'):
            with self.assertRaises(ArmError):arm.stopped_alignment_pose(pose,'test')
        self.assertEqual(arm.client.is_moving.call_count,3)

    def test_grasp_only_closes_once_without_lift_or_stow(self):
        from arm_controller import ArmController
        from unittest.mock import Mock
        arm=ArmController.__new__(ArmController)
        arm.client=SimpleNamespace(get_angles=lambda:[0.]*6,is_moving=lambda:0,send_angles=Mock())
        arm.confirm_orientation=Mock();arm.set_gripper=Mock();arm.move_angles=Mock()
        arm.descend_to_grasp=Mock(return_value=None);arm.lift_and_stow=Mock()
        plan=SimpleNamespace(rotation_angles=np.zeros(6),rotation_pose=np.zeros(6),
            approach_angles=np.zeros(6),approach_pose=np.zeros(6))
        with patch('arm_controller.sleep'):
            arm.pick(plan,lift_and_stow=False)
        self.assertEqual(arm.set_gripper.call_args_list[-1].kwargs,dict(opening=False))
        self.assertEqual(sum(c.kwargs==dict(opening=False) for c in arm.set_gripper.call_args_list),1)
        arm.lift_and_stow.assert_not_called()

    def test_collision_latch_blocks_motion_before_any_robot_connection(self):
        from arm_controller import ArmController, ArmError
        import arm_controller
        from unittest.mock import Mock
        with TemporaryDirectory() as tmp:
            flag=Path(tmp)/"collision.json";flag.write_text('{}')
            with patch.object(arm_controller,"COLLISION_INHIBIT",flag), \
                    patch.object(arm_controller,"ReliableMechArmSocket") as socket:
                with self.assertRaises(ArmError):ArmController('execute')
                with self.assertRaises(ArmError):ArmController('search')
                socket.assert_not_called()
            drive=native.LocalDrive.__new__(native.LocalDrive)
            drive.rpc=Mock()
            with patch.object(native,"MOTION_INHIBIT",flag):
                with self.assertRaisesRegex(RuntimeError,'inhibited'):drive.enable(True)
                with self.assertRaisesRegex(RuntimeError,'inhibited'):drive.pulse(.02,0.,.4)
                drive.rpc.assert_not_called()
                drive.SetParameters=SimpleNamespace(Request=lambda:SimpleNamespace())
                drive.Parameter=lambda **kw:kw
                drive.ParameterValue=lambda **kw:kw
                drive.ParameterType=SimpleNamespace(PARAMETER_BOOL=1)
                drive.set_client=object()
                drive.rpc.return_value=SimpleNamespace(results=[SimpleNamespace(successful=True)])
                drive.enable(False)  # Disabling is always available while inhibited.
                drive.rpc.assert_called_once()
            with patch.object(experiment,"COLLISION_INHIBIT",flag), \
                    patch.object(experiment,"preflight") as preflight:
                with self.assertRaisesRegex(RuntimeError,'collision'):
                    experiment.run(SimpleNamespace(execute=True))
                preflight.assert_not_called()

    def test_failed_approach_records_error_and_never_descends_or_closes(self):
        from arm_controller import ArmController, ArmError
        arm = ArmController.__new__(ArmController)
        arm.client = SimpleNamespace(send_angles=lambda *a, **k: None)
        arm.gripper_tip = lambda pose: np.asarray(pose[:3])
        arm.stopped_tip_pose = lambda *a: np.array([7., -9., 35., 0., 0., 0.])
        arm.compensate_approach_yaw = lambda *a, **k: None
        plan = SimpleNamespace(approach_pose=np.array([0., 0., 35., 0., 0., 0.]),
            grasp_pose=np.zeros(6), approach_angles=np.zeros(6))
        with patch("arm_controller.sleep"), patch.object(arm, "measured_linear") as descend, \
                patch.object(arm, "set_gripper") as gripper:
            with self.assertRaises(ArmError):
                arm.pick_centered(plan, np.zeros(6), -10., lift_and_stow=False)
            descend.assert_not_called()
            gripper.assert_not_called()
        self.assertEqual(arm.grasp_measurements[0]["stage"], "after_approach")
        np.testing.assert_allclose(arm.grasp_measurements[0]["target_error_mm"], [7., -9., 0.])

    def test_visible_edge_and_clipped_outline(self):
        import cv2
        image = np.zeros((480, 640, 3), np.uint8)
        cv2.rectangle(image, (200, 150), (400, 250), (0, 255, 255), -1)
        measured = experiment.edge_measurement(image.copy(), "yellow")
        np.testing.assert_allclose(measured["midpoint_px"], [300., 150.], atol=1.)
        clipped = np.zeros_like(image)
        cv2.rectangle(clipped, (0, 150), (200, 250), (0, 255, 255), -1)
        with self.assertRaisesRegex(ValueError, "clipped"):
            experiment.edge_measurement(clipped, "yellow")

    def test_aggregation_counts_failures_and_excludes_reference_capture(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline = dict(midpoint_px=[300., 150.], edge_angle_deg=0.)
            experiment.write_json(root / "baseline.json", baseline)
            for number in range(1, 6):
                result = dict(trial=number, angle_deg=30., status="failed" if number==5 else "grasped",
                              elapsed_s=10., measured_angle_deg=30., measured_range_mm=300.)
                if number < 5:
                    result["grasp_image"] = dict(midpoint_px=[300.+number, 150.], edge_angle_deg=1.,
                                                 edge_length_px=200., short_px=100., long_px=200.)
                experiment.write_json(root / ("trial_%03d" % number) / "result.json", result)
            experiment.write_json(root / "baseline_capture" / "result.json", dict(trial=0, angle_deg=0., status="grasped"))
            experiment.aggregate(root)
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(summary), 1)
            self.assertEqual(summary[0]["attempts"], 5)
            self.assertEqual(summary[0]["image_measured"], 4)
            self.assertEqual(summary[0]["statistics"]["error_px"]["n"], 4)
            self.assertAlmostEqual(summary[0]["statistics"]["error_px"]["mean"], 2.5)
            self.assertGreater((root / "summary.png").stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
