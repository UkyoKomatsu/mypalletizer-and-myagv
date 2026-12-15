import unittest
import numpy as np

from dots_pose_provenance_07 import compare_pose_paths


class TestDiagnostic(unittest.TestCase):
    def test_translation_transfers_equally(self):
        result = compare_pose_paths([0]*6, [1,2,3,0,0,0], np.eye(4), [0,0,120], [1,2,100])
        for key in ("flange_xyz_mm", "tip_xyz_mm", "camera_position_mm", "same_camera_point_mapped_to_base_mm"):
            np.testing.assert_allclose(result[key]["readback_minus_nominal"], [1,2,3])
        self.assertAlmostEqual(result["camera_optical_axis"]["angle_between_deg"], 0.)

    def test_pitch_moves_tip_origin_and_axis(self):
        mount = np.eye(4)
        mount[:3, 3] = [10,0,0]
        result = compare_pose_paths([0]*6, [0,0,0,0,90,0], mount, [0,0,120])
        np.testing.assert_allclose(result["tip_xyz_mm"]["readback_minus_nominal"], [120,0,-120])
        np.testing.assert_allclose(result["camera_position_mm"]["readback_minus_nominal"], [-10,0,-10])
        self.assertAlmostEqual(result["camera_optical_axis"]["angle_between_deg"], 90.)

    def test_roll_about_optical_axis_compares_point_not_angle(self):
        result = compare_pose_paths([0]*6, [0,0,0,0,0,90], np.eye(4), [0,0,120], [20,0,100])
        self.assertAlmostEqual(result["camera_optical_axis"]["angle_between_deg"], 0.)
        np.testing.assert_allclose(result["same_camera_point_mapped_to_base_mm"]["readback_minus_nominal"], [-20,20,0])

    def test_rejects_nonfinite_pose_invalid_mount_and_tip(self):
        for args in (([float("nan")]*6, [0]*6, np.eye(4), [0,0,120]),
                     ([0]*6,[0]*6,np.zeros((4,4)),[0,0,120]),
                     ([0]*6,[0]*6,np.eye(4),[120])):
            with self.assertRaises(ValueError):
                compare_pose_paths(*args)


if __name__ == "__main__":
    unittest.main()
