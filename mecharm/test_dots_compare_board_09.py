"""Deterministic marker-rendering and numerical tests. Never accesses devices."""
from pathlib import Path
import json
import tempfile
import unittest

import cv2
import numpy as np

from dots_compare_board_09 import alignment, board_layout, camera_matrix, detect, estimate_e, evaluate_view, replay

INTR=dict(fx=810,fy=808,ppx=400,ppy=300,width=800,height=600,coeffs=[0]*5)
MODEL=dict(dictionary="DICT_4X4_50",units="mm",print_scale_xy=[1,1],markers=[
    dict(id=i,corners_mm=[[x+a,y+b,0] for a,b in [(-12,12),(12,12),(12,-12),(-12,-12)]])
    for i,(x,y) in enumerate([(-65,40),(65,40),(65,-40),(-65,-40)])])
MOUNT=np.eye(4); MOUNT[:3,3]=[12,-3,45]
BIASED=MOUNT.copy(); BIASED[0,3]+=9
BOARD_FROM_BASE=np.eye(4); BOARD_FROM_BASE[:3,3]=[41,-34,100]


def board_pose(pitch=.24, yaw=.06, shift=(-12.,3.,430.)):
    Rx,_=cv2.Rodrigues(np.array([pitch,0.,0.]))
    Rz,_=cv2.Rodrigues(np.array([0.,0.,yaw]))
    cam=np.eye(4)
    cam[:3,:3]=Rz@Rx@np.diag([1.,-1.,-1.])
    cam[:3,3]=shift
    return np.linalg.inv(cam)


def project(layout, pose, K, dist):
    C=np.linalg.inv(pose)
    rv,_=cv2.Rodrigues(C[:3,:3])
    return {i:cv2.projectPoints(p,rv,C[:3,3],K,dist)[0].reshape(4,2) for i,p in layout.items()}


def render(pts, dictionary):
    image=np.full((600,800),255,np.uint8)
    for idx,dst in pts.items():
        patch=cv2.aruco.generateImageMarker(dictionary,idx,160)
        corners=np.float32([[0,0],[159,0],[159,159],[0,159]])
        H=cv2.getPerspectiveTransform(corners,np.float32(dst))
        out=cv2.warpPerspective(patch,H,(800,600),flags=cv2.INTER_NEAREST,borderValue=255)
        image=np.minimum(image,out)
    return cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)


def fixture(base):
    base.mkdir(parents=True,exist_ok=True)
    layout=board_layout(MODEL)
    K,dist=camera_matrix(INTR)
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    p_board=np.array([16.,-12.,22.])
    frames=[]
    for i,M in enumerate([board_pose(),board_pose(.49,.24,(6.,-8.,418.)),
                           board_pose(-.29,-.17,(-15.,11.,450.))]):
        F=np.linalg.inv(BOARD_FROM_BASE)@M@np.linalg.inv(MOUNT)
        C=np.linalg.inv(M); center=(C@np.r_[p_board,1.])[:3]
        image=render(project(layout,M,K,dist),dictionary)
        path=base/f"image_{i}.png"
        if not cv2.imwrite(str(path),image):
            raise OSError("could not write synthetic fixture")
        frames.append(dict(id=f"synthetic_{i}",rgb=path.name,intrinsics=INTR,base_from_flange=F.tolist(),
            center_camera_mm=center.tolist(),gravity_camera=(C[:3,:3]@[0,0,-1.]).tolist(),
            ransac_normal_camera=(C[:3,:3]@[0,0,1.]).tolist(),long_axis_camera=(C[:3,:3]@[1,0,0.]).tolist(),
            independent_truth_board_mm=p_board.tolist(),dimensions_mm=[32,64],lego_source="synthetic shared 3D center"))
    (base/"board_model.json").write_text(json.dumps(MODEL),encoding="utf-8")
    (base/"manifest.json").write_text(json.dumps(dict(brick="2x4",camera_to_flange=BIASED.tolist(),
        reference_frame_id="synthetic_0",frames=frames,sample_type="synthetic; positive 9mm mount X offset planted")),
        encoding="utf-8")


class Tests(unittest.TestCase):
    def setUp(self):
        self.layout=board_layout(MODEL)
        self.K,self.dist=camera_matrix(INTR)

    def test_exact_projected_corners_recover_tilt(self):
        M=board_pose()
        result=estimate_e(project(self.layout,M,self.K,self.dist),self.layout,self.K,self.dist)
        self.assertTrue(result["ok"],result)
        np.testing.assert_allclose(result["board_from_camera"],M,atol=1e-5)

    def test_detect_real_synthetic_raster(self):
        dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        image=render(project(self.layout,board_pose(),self.K,self.dist),dictionary)
        result=estimate_e(detect(image,dictionary),self.layout,self.K,self.dist)
        self.assertTrue(result["ok"],result)
        self.assertEqual([0,1,2,3],result["ids"])

    def test_rejects_near_equal_distinct_candidates(self):
        # Near-frontal synthetic data with two explicitly contrasted IPPE hypotheses.
        a=board_pose(.007,0,(0.,0.,500.)); b=board_pose(-.007,0,(0.,0.,500.))
        u=project(self.layout,a,self.K,self.dist); v=project(self.layout,b,self.K,self.dist)
        det={k:(u[k]+v[k])/2 for k in u}
        cam=[np.linalg.inv(x) for x in (a,b)]
        pnp=lambda *_,**__: (2,[cv2.Rodrigues(c[:3,:3])[0] for c in cam],[c[:3,3] for c in cam])
        self.assertEqual("ambiguous_planar_pose",estimate_e(det,self.layout,self.K,self.dist,pnp=pnp)["reason"])

    def test_rejects_bad_detections_and_cheirality(self):
        p=project(self.layout,board_pose(),self.K,self.dist)
        self.assertFalse(estimate_e({0:p[0]},self.layout,self.K,self.dist)["ok"])
        pnp=lambda *_,**__: (1,[np.zeros(3)],[np.array([0.,0.,-500.])])
        self.assertEqual("invalid_cheirality_or_board_face",
            estimate_e(p,self.layout,self.K,self.dist,pnp=pnp)["reason"])

    def test_one_reference_does_not_erase_planted_mount_bias(self):
        a,b=board_pose(),board_pose(.49,.24,(6.,-8.,418.))
        flange=lambda M: np.linalg.inv(BOARD_FROM_BASE)@M@np.linalg.inv(MOUNT)
        fixed=alignment(a,flange(a),BIASED)
        point=[20,40,380]
        initial=evaluate_view(dict(id="ref",center_camera_mm=point,base_from_flange=flange(a)),
                              dict(ok=True,board_from_camera=a),fixed,BIASED,180)
        other=evaluate_view(dict(id="else",center_camera_mm=point,base_from_flange=flange(b)),
                            dict(ok=True,board_from_camera=b),fixed,BIASED,180)
        self.assertLess(initial["E_minus_D_center_norm_mm"],1e-8)
        self.assertGreater(other["E_minus_D_center_norm_mm"],1.)
        self.assertAlmostEqual(0.,other["optical_axis_delta_deg"],places=7) # pure translation mount error

    def test_fixture_outputs_and_synthetic_truth(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp)
            fixture(base/"input")
            result=replay(base/"input"/"manifest.json",base/"input"/"board_model.json",base/"report")
            self.assertIsNotNone(result["board_from_base_fixed"])
            self.assertTrue(result["rows"][0]["is_alignment_anchor"])
            self.assertTrue(all(r["E_pose"]["ok"] for r in result["rows"]),result["rows"])
            self.assertLess(max(r["E"]["truth_error_norm_mm"] for r in result["rows"]),3.)
            self.assertTrue((base/"report"/"comparison.csv").is_file())
            self.assertTrue((base/"report"/"frame_002_annotated.png").is_file())


if __name__=="__main__":
    unittest.main()
