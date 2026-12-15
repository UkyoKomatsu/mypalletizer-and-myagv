import unittest
from dots_compare_estimators_08 import METHODS, angle_delta, normalized, paired, summarize, cross_pose

def row(frame, a, b, c):
    return dict(dataset="study", pose="test", pose_status="observed", diagnostic_only=False, frame=frame,
                estimates=dict(zip(METHODS,(a,b,c))))

def val(pos, yaw=0, ok=True):
    return dict(center_camera_mm=pos, yaw_deg=yaw, ok=ok, valid_reprojection=True)

class TestComparison(unittest.TestCase):
    def test_matches_frames_not_batch_medians(self):
        a,b,c=METHODS
        rows=[row("1",val([0,0,200],179),val([1,0,200],1),val([0,0,200])),
              row("2",val([200,0,200]),val([5,0,200],ok=False),val([0,0,200]))]
        metrics=paired(rows,a,b,180)
        self.assertEqual(["1"],metrics["frame_ids"])
        self.assertEqual(1.,metrics["median_paired_distance_mm"])
        self.assertEqual(2.,metrics["median_abs_wrapped_yaw_difference_deg"])
        self.assertEqual(2,summarize(rows,"2x4")[0]["methods"][b]["denominator"])

    def test_square_symmetry_and_missing_pair(self):
        self.assertEqual(2.,angle_delta(89,1,90))
        self.assertEqual({"n":0},paired([],METHODS[0],METHODS[2],90))

    def test_projection_requires_in_frame_and_positive_z(self):
        intr=dict(fx=100,fy=100,ppx=50,ppy=50,width=100,height=100)
        self.assertEqual([50.,50.],normalized(val([0,0,123]),intr,180)["reprojected_uv"])
        for point in ([0,0,-1],[200,0,10],None):
            self.assertFalse(normalized(val(point),intr,180)["valid_reprojection"])

    def test_cross_pose_reprojection_uses_saved_transform(self):
        import numpy as np
        a,b=val([0,0,200]),val([-8,0,200])
        T0,T1=np.eye(4),np.eye(4); T1[0,3]=10
        intr=dict(fx=100,fy=100,ppx=50,ppy=50,width=100,height=100)
        r0=row("1",a,a,a); r0.update(pose="A0",camera_to_base=T0.tolist(),intrinsics=intr)
        r1=row("1",b,b,b); r1.update(pose="B",camera_to_base=T1.tolist(),intrinsics=intr,
                                     diagnostic_only=True)
        result=cross_pose(summarize([r0,r1],"2x4"),[r0,r1])
        self.assertEqual(3,len(result))
        self.assertTrue(result[0]["diagnostic_only"])
        self.assertFalse(result[0]["agv_stationarity_independently_verified"])
        self.assertEqual([2.,0.,0.], result[0]["center_delta_base_mm"])
        self.assertEqual([-1.,0.], result[0]["reproject_a_into_b"]["pixel_residual_uv"])

if __name__=="__main__":
    unittest.main()
