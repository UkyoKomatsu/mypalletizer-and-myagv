"""Offline geometry and calibration tests; no robot or camera connection."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
import camera_geometry as cg


class CameraGeometryTests(unittest.TestCase):
    def test_measured_camera_translation_uses_search_base_axes(self):
        # Independent physical contract: at the measurement search pose,
        # the camera is +43 mm forward and -39 mm down from the flange.
        import config
        from arm_controller import ArmController
        arm=ArmController.__new__(ArmController)
        arm.camera_to_base=None;arm.camera_to_flange=np.asarray(config.CAMERA_TO_FLANGE)
        search=np.array([130.5,0.,201.6,-180.,5.19,180.])
        camera=arm.camera_at_pose(search)
        np.testing.assert_allclose(camera[:3,3]-search[:3],[43.,0.,-39.],atol=1e-6)
        # The mount must rotate with J6 rather than retaining a base-frame offset.
        rotated=search.copy();rotated[5]=90.
        camera=arm.camera_at_pose(rotated)
        np.testing.assert_allclose(camera[:3,3]-rotated[:3],[0.,-43.,-39.],atol=1e-6)

    def test_unvalidated_wrist_model_blocks_closure_but_allows_opening(self):
        from arm_controller import ArmController,ArmError
        from unittest.mock import Mock
        arm=ArmController.__new__(ArmController);arm.camera_to_flange=np.eye(4)
        arm.camera_geometry_validated=False;arm.validated_camera_mount=None
        arm.client=SimpleNamespace(set_gripper_value=Mock(),is_gripper_moving=lambda:0,
                                  get_gripper_value=lambda _:100)
        arm.check_error=lambda:None
        with self.assertRaisesRegex(ArmError,'爪を閉じません'):arm.set_gripper(False)
        arm.client.set_gripper_value.assert_not_called()
        with patch('arm_controller.sleep'):arm.set_gripper(True)
        arm.client.set_gripper_value.assert_called_once()
        arm.camera_geometry_validated=True;arm.validated_camera_mount=np.eye(4)
        arm.camera_to_flange[0,3]=2.
        with self.assertRaisesRegex(ArmError,'爪を閉じません'):arm.set_gripper(False)

    def test_imu_retry_preserves_threshold_failure_and_observes_only_after_valid_window(self):
        import center_grasp as survey
        from arm_controller import ArmError
        from unittest.mock import Mock
        pose=np.zeros(6);target=SimpleNamespace();failures=[]
        camera=SimpleNamespace(pipeline=SimpleNamespace(get_active_profile=lambda:None),locate=Mock(return_value=target))
        context=Mock();context.__enter__=Mock(return_value=camera);context.__exit__=Mock(return_value=False)
        context.pipeline=camera.pipeline;context.locate=camera.locate;context.shape='LEGO_2_4'
        sensor=Mock();sensor.down_in_camera.side_effect=[ArmError('IMU の加速度が静止時の重力として安定していません'),np.array([0.,0.,1.])]
        sensor.__enter__=Mock(return_value=sensor);sensor.__exit__=Mock(return_value=False)
        arm=SimpleNamespace(search_angles=lambda **kwargs:None)
        recorder=SimpleNamespace(on_imu_failure=lambda *args:failures.append(args))
        with patch.object(survey,'stable_pose',return_value=pose),patch.object(survey,'GravitySensor',return_value=sensor),patch.object(survey,'sleep'):
            _,observed,_=survey.observe_center(context,arm,np.zeros(6),on_frame=recorder,max_imu_windows=3)
        self.assertIs(observed,target);self.assertEqual(len(failures),1)
        camera.locate.assert_called_once()

    def test_stationary_target_fit_and_independent_poses(self):
        rng=np.random.default_rng(13)
        mount=np.eye(4);mount[:3,:3]=Rotation.from_euler('xyz',[9.,-7.,-86.],degrees=True).as_matrix()
        mount[:3,3]=[-24.,5.,44.]
        target=np.array([170.,30.,-70.])
        poses=[];points=[]
        for _ in range(16):
            pose=np.eye(4);pose[:3,:3]=Rotation.from_euler('xyz',rng.uniform(-.5,.5,3)).as_matrix()
            pose[:3,3]=rng.uniform([-30,-20,100],[100,100,200])
            camera=pose@mount
            points.append((np.linalg.inv(camera)@np.r_[target,1.])[:3]);poses.append(pose)
        initial=mount.copy();initial[:3,3]+=[8.,-5.,7.]
        initial[:3,:3]=initial[:3,:3]@Rotation.from_euler('xyz',[3.,-2.,4.],degrees=True).as_matrix()
        fit=cg.fit_stationary_target(poses[:12],points[:12],initial)
        fitted=np.asarray(fit['camera_to_flange'])
        np.testing.assert_allclose(fitted,mount,atol=1e-5)
        predicted=cg.mapped_points(poses[12:],points[12:],fitted)
        np.testing.assert_allclose(predicted,np.repeat(target[None],4,axis=0),atol=1e-5)
        self.assertFalse(fit['validated'])

    def test_translation_only_calibration_is_rejected(self):
        poses=np.repeat(np.eye(4)[None],8,axis=0)
        poses[:,:3,3]=np.arange(24).reshape(8,3)
        points=np.array([100.,20.,200.])-poses[:,:3,3]
        with self.assertRaisesRegex(ValueError,'degenerate|constrain'):
            cg.fit_stationary_target(poses,points,np.eye(4))

    def test_survey_uses_shared_transform_without_legacy_offsets(self):
        import center_grasp as survey
        from camera_controller import Target
        transform=np.diag([1.,-1.,-1.,1.]);transform[:3,3]=[100.,20.,200.]
        target=Target((300,200),np.array([0.,0.,100.]),np.array([[-.1,0.,1.],[.1,0.,1.]]),thickness_mm=20.)
        arm=SimpleNamespace(camera_at_pose=lambda pose:transform.copy(),grasp_rpy=np.array([-180.,0.,0.]),
                            grasp_offset=np.array([0.,0.,132.]),grasp_depth_mm=8.)
        with patch.object(survey,'observe_center',return_value=(np.zeros(6),target,np.array([0.,0.,1.]))), \
                patch.object(survey.config,'CENTER_SURVEY_OFFSET_MM',[999.,999.,999.]), \
                patch.object(survey.config,'CENTER_SURVEY_YAW_OFFSET_DEG',999.):
            _,grasp,_,_=survey.survey_center(SimpleNamespace(shape='LEGO_2_4'),arm,np.zeros(6))
        np.testing.assert_allclose(grasp[:3],[100.,20.,232.])

    def test_hover_and_arm_share_the_same_mount(self):
        from arm_controller import ArmController,rotation_from_rpy
        from lego_hover import hover_goal
        pose=np.array([100.,30.,190.,178.,10.,90.]);mount=np.eye(4);mount[:3,3]=[-25.,2.,40.]
        arm=ArmController.__new__(ArmController);arm.camera_to_flange=mount;arm.camera_to_base=None
        arm.gripper_tip_offset=np.array([0.,0.,140.])
        transform=arm.camera_at_pose(pose)
        point=np.array([5.,-8.,210.])
        base,_,_=hover_goal(pose,mount,point,arm.gripper_tip_offset,30.,down_camera=np.array([.1,0.,.995]))
        np.testing.assert_allclose(base,transform[:3,:3]@point+transform[:3,3])
        np.testing.assert_allclose(mount@np.r_[arm.gripper_center_in_camera(),1.],[0.,0.,140.,1.])


if __name__=='__main__':unittest.main()
