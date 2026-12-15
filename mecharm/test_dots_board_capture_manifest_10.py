"""Synthetic and missing-provenance tests. Does not connect to devices."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import cv2
import numpy as np

from dots_board_capture_manifest_10 import build, flange_transform
from test_dots_compare_board_09 import fixture


class Tests(unittest.TestCase):
    def example(self, base, *, terminal="collected", make_blank=False):
        fixture(base/"source")
        archive=json.loads((base/"source"/"manifest.json").read_text())
        mount=np.eye(4); mount[0,3]=13.
        root=base/"capture"; root.mkdir()
        rows=[]
        for i,stage in enumerate(["A0","B0","A1"]):
            s=root/stage; s.mkdir()
            f=archive["frames"][i]
            pic=base/"source"/f"image_{i}.png"
            if make_blank and stage=="B0":
                cv2.imwrite(str(s/"frame_0001_rgb.png"),np.full((600,800,3),255,dtype=np.uint8))
            else:
                shutil.copyfile(pic,s/"frame_0001_rgb.png")
            cv2.imwrite(str(s/"frame_0001_depth.png"),np.full((600,800),400,dtype=np.uint16))
            pose=[42,45+i,70,0,0,0]
            (s/"survey_geometry.json").write_text(json.dumps(dict(flange_pose=pose,
                gravity_camera=f["gravity_camera"],camera_to_base=(flange_transform(pose)@mount).tolist())))
            (s/"frame_0001.json").write_text(json.dumps(dict(color_timestamp_ms=10,depth_timestamp_ms=11,
                depth_units_m=.001,intrinsics=f["intrinsics"],target=dict(camera_mm=f["center_camera_mm"],
                measured_size_mm=[32,64],contour=[[390,300],[410,300],[410,315],[390,315]],
                edge_rays=[[0,0,1],[.1,0,1]]))))
            rows.append(dict(kind="observation",stage=stage,frame_directory=stage,timestamp_utc="test"))
        rows.append(dict(kind="result",status=terminal))
        (root/"trajectory.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        return root,base/"source"/"board_model.json"

    def test_verified_frames_generate_manifest_and_optional_normal(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td); run,board=self.example(base); out=base/"out"
            def estimate(depth,*args,**kwargs):
                self.assertEqual(400,depth[0,0])
                return dict(diagnostics={"table_normal_camera":[0.,0.,1.]})
            audit=build(run,out,board,"2x4",estimate)
            self.assertTrue(audit["manifest_ready"],audit)
            m=json.loads((out/"manifest.json").read_text())
            self.assertEqual("A0",m["reference_frame_id"])
            self.assertEqual(["A0","B0","A1"],[r["id"] for r in m["frames"]])
            self.assertEqual(13.,m["camera_to_flange"][0][3])
            self.assertEqual([0.,0.,1.],m["frames"][0]["ransac_normal_camera"])
            self.assertTrue((out/m["frames"][0]["rgb"]).is_file())

    def test_missing_marker_blocks_manifest_with_coverage(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td); run,board=self.example(base,make_blank=True); out=base/"out"
            audit=build(run,out,board,"2x4")
            self.assertFalse(audit["manifest_ready"])
            self.assertEqual(0,audit["stages"]["B0"]["marker_and_LEGO_usable_frames"])
            self.assertFalse((out/"manifest.json").exists())

    def test_failed_motion_not_promoted_despite_saved_images(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td); run,board=self.example(base,terminal="failed"); out=base/"out"
            audit=build(run,out,board,"2x4")
            self.assertFalse(audit["manifest_ready"])
            self.assertFalse(audit["completed_motion_log"])
            self.assertFalse((out/"manifest.json").exists())


if __name__=="__main__":
    unittest.main()
