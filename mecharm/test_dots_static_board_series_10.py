from pathlib import Path
import json
import shutil
import tempfile
import unittest

from dots_static_board_series_10 import main, synchronization
from test_dots_compare_board_09 import fixture


class Tests(unittest.TestCase):
    def test_sync_requires_verified_comparable_clocks(self):
        c=dict(timestamp_ms=13,timestamp_domain="hardware_clock")
        d=dict(timestamp_ms=9,timestamp_domain="hardware_clock")
        x=dict(stream_metadata=dict(rgb=c,depth=d))
        self.assertEqual(4,synchronization(x)["raw_same_domain_rgb_minus_depth_ms"])
        self.assertIsNone(synchronization(x)["verified_comparable_rgb_minus_depth_ms"])
        self.assertEqual(4,synchronization(dict(x,comparable_stream_clock=True))["verified_comparable_rgb_minus_depth_ms"])
        d["timestamp_domain"]="system_time"
        self.assertIsNone(synchronization(dict(x,comparable_stream_clock=True))["verified_comparable_rgb_minus_depth_ms"])

    def test_synthetic_static_group_and_imu_angles(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); fixture(base)
            original=json.loads((base/"manifest.json").read_text())
            sample=original["frames"][0]
            # Same camera and board; duplicate raster only tests deterministic static math.
            original["frames"]=[dict(sample,id="static"+str(i),static_view_id="fixture") for i in range(3)]
            (base/"static.json").write_text(json.dumps(original))
            for flag in ([],["--group-all-static"]):
                out=base/("explicit.json" if flag else "label.json")
                self.assertEqual(0,main(["--manifest",str(base/"static.json"),"--board",
                                         str(base/"board_model.json"),"--output",str(out)]+flag))
                report=json.loads(out.read_text())
                g=next(iter(report["static_group_summaries"].values()))
                self.assertEqual(3,g["marker_pose_valid"])
                self.assertAlmostEqual(0,g["pairwise_camera_rotation_distance_deg"]["max"],places=5)
                self.assertEqual(0,g["pairwise_camera_origin_distance_mm"]["max"])
                self.assertAlmostEqual(0,g["imu_to_ransac_table_deg"]["max"])

    def test_usb_capture_keeps_native_depth_and_reports_no_imu(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); fixture(base/"fixture"); usb=base/"usb"; usb.mkdir()
            f=usb/"frame_0000"; f.mkdir()
            shutil.copyfile(base/"fixture"/"image_0.png",f/"rgb_unaligned.png")
            intr=json.loads((base/"fixture"/"manifest.json").read_text())["frames"][0]["intrinsics"]
            (f/"metadata.json").write_text(json.dumps(dict(intrinsics=dict(rgb=intr),frames={
                "rgb":dict(timestamp_ms=100,timestamp_domain="hardware_clock"),
                "depth":dict(timestamp_ms=98,timestamp_domain="hardware_clock")})))
            (usb/"capture.json").write_text(json.dumps(dict(frames_requested=1,frames_saved=1,
                                                           records=[dict(frame_folder=f.name)])))
            out=usb/"test.json"; self.assertEqual(0,main(["--usb-capture",str(usb),"--board",
                str(base/"fixture"/"board_model.json"),"--output",str(out),"--group-all-static"]))
            report=json.loads(out.read_text())
            g=next(iter(report["static_group_summaries"].values()))
            self.assertEqual(1,g["marker_pose_valid"]); self.assertEqual(0,g["imu_to_ransac_table_deg"]["n"])
            self.assertEqual(2,g["abs_raw_timestamp_delta_ms_same_domain_unverified"]["max"])
            self.assertEqual("native_depth_not_registered_to_RGB",report["rows"][0]["depth_alignment"])


if __name__=="__main__":
    unittest.main()
