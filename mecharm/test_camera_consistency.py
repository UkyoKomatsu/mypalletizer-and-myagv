import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import numpy as np
from scipy.spatial.transform import Rotation
from angle_experiment import write_json
from camera_geometry import load_mount
import camera_consistency as check


class ValidationTests(unittest.TestCase):
    def test_missing_motion_reply_is_stopped_before_retry(self):
        from arm_controller import ArmError
        events=[];pose=np.array([0.,0.,100.,180.,0.,0.]);recoveries=[]
        arm=SimpleNamespace(client=SimpleNamespace(get_angles=lambda:[0.]*6,
            angles_to_coords=lambda q:pose.tolist(),send_angles=lambda *a,**k:events.append('send')),
            solve=lambda *a:np.zeros(6),gripper_tip=lambda p:p[:3],
            stopped_tip_pose=Mock(side_effect=[ArmError('xで爪先の移動状態を取得できません'),pose]),
            stop=lambda:events.append('stop'),move_tip_level=lambda *a,**k:None)
        with patch('lego_hover.stable_pose',return_value=pose),patch.object(check,'sleep'):
            check.move_camera_pose(arm,pose,0.,'test',recoveries.append)
        self.assertEqual(events,['send','stop','send']);self.assertEqual(len(recoveries),1)
        arm.stopped_tip_pose=Mock(side_effect=ArmError('爪先が下限を超えました'));events.clear()
        with patch.object(check,'sleep'),self.assertRaises(ArmError):
            check.move_camera_pose(arm,pose,0.,'test',recoveries.append)
        self.assertEqual(events,['send'])

    def test_validation_is_held_out_and_failed_candidate_cannot_be_loaded(self):
        rng=np.random.default_rng(21)
        mount=np.eye(4);mount[:3,:3]=Rotation.from_euler('xyz',[8,-4,-86],degrees=True).as_matrix()
        mount[:3,3]=[-25,3,40];point=np.array([165.,30.,-80.]);samples=[];planned=[]
        for i in range(15):
            p=np.eye(4);p[:3,:3]=Rotation.from_euler('xyz',[180,0,0],degrees=True).as_matrix()@Rotation.from_rotvec(rng.uniform(-.3,.3,3)).as_matrix()
            p[:3,3]=rng.uniform([70,10,140],[120,60,190]);camera=p@mount
            role='train' if i<12 else 'validation'
            samples.append(dict(index=i,role=role,status='observed',flange_to_base=p,
                camera_mm=(np.linalg.inv(camera)@np.r_[point,1])[:3],
                gravity_camera=camera[:3,:3].T@np.array([0.,0.,-1.])))
            planned.append(dict(role=role,available=True))
        with TemporaryDirectory() as tmp:
            root=Path(tmp);args=SimpleNamespace(output=root)
            data=dict(status='collected',samples=samples,planned=planned,initial_mount=mount)
            write_json(root/'observations.json',data)
            self.assertTrue(check.fit(args))
            np.testing.assert_allclose(load_mount(mount,root/'camera_mount_candidate.json'),mount,atol=1e-5)
            # This outlier belongs to validation only and must not move the fitted mount.
            samples[-1]['camera_mm']=samples[-1]['camera_mm']+np.array([20.,0.,0.])
            write_json(root/'observations.json',data)
            self.assertFalse(check.fit(args))
            candidate=json.loads((root/'camera_mount_candidate.json').read_text())
            np.testing.assert_allclose(candidate['camera_to_flange'],mount,atol=1e-5)
            with self.assertRaisesRegex(ValueError,'independent pose validation'):
                load_mount(mount,root/'camera_mount_candidate.json')


if __name__=='__main__':unittest.main()
