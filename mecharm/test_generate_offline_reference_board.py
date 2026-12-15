import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from generate_offline_reference_board import A4, PT_PER_MM, board_model, target_pdf


class BoardTest(unittest.TestCase):
    def test_a4_vector_pdf_and_aruco(self):
        pdf=target_pdf()
        w,h=map(float,re.search(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]",pdf).groups())
        self.assertAlmostEqual(w/PT_PER_MM,A4[0],places=5)
        self.assertAlmostEqual(h/PT_PER_MM,A4[1],places=5)
        start=int(re.search(rb"startxref\n(\d+)",pdf).group(1))
        self.assertTrue(pdf[start:].startswith(b"xref"))
        self.assertNotIn(b"/Subtype /Image",pdf)
        canvas=np.full((round(h*3),round(w*3)),255,np.uint8)
        for x,y,rw,rh in re.findall(rb"^([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re f$",pdf,re.M):
            x,y,rw,rh=map(float,(x,y,rw,rh))
            canvas[round((h-y-rh)*3):round((h-y)*3),round(x*3):round((x+rw)*3)]=0
        detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        corners,ids,_=detector.detectMarkers(canvas)
        self.assertEqual(sorted(ids.flatten()),[0,1,2,3])
        expected={j["id"]:j["corners_mm"] for j in board_model()["markers"]}
        for j,c in zip(ids.flatten(),corners):
            mm=c.reshape(4,2)/(3*PT_PER_MM)
            mm[:,0]-=A4[0]/2
            mm[:,1]=A4[1]/2-mm[:,1]
            np.testing.assert_allclose(mm,np.array(expected[j])[:,:2],atol=.16)

    def test_cli_and_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            pdf=Path(d)/"board.pdf"
            model=Path(d)/"board.json"
            cmd=[sys.executable,"-B",str(Path(__file__).with_name("generate_offline_reference_board.py")),
                 "--pdf",str(pdf),"--model",str(model)]
            subprocess.run(cmd,check=True)
            nominal=pdf.read_bytes()
            subprocess.run(cmd+["--model-only","--measured-x-mm","99.5","--measured-y-mm","100.5"],check=True)
            self.assertEqual(pdf.read_bytes(),nominal)
            data=json.loads(model.read_text())
            self.assertEqual(data["print_scale_xy"],[.995,1.005])
            self.assertAlmostEqual(data["markers"][0]["corners_mm"][0][0],-77*.995)
            self.assertAlmostEqual(data["markers"][0]["corners_mm"][0][1],52*1.005)

    def test_invalid_measurements(self):
        for x in (float("nan"),float("inf"),0,120):
            with self.assertRaises(ValueError):
                board_model(x,100)


if __name__=="__main__":
    unittest.main()
