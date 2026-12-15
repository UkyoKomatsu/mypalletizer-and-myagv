"""Run python -B -m unittest test_offline_stud_compare_03 in the repository."""
import unittest
import cv2 as cv
import numpy as np
from offline_stud_compare_03 import angle_delta, fit_grid, grid, rotate, stud_response

def frame(cols,yaw,offset=(0,0),omit=None):
    img=np.full((241,241,3),105,np.uint8)
    mask=np.ones((241,241),np.uint8)
    pts=(rotate(grid(cols),yaw)+np.array(offset))*3+120
    for i,(x,y) in enumerate(pts):
        if i!=omit:
            cv.circle(img,(round(x),round(y)),15,(190,190,190),2,cv.LINE_AA)
    return fit_grid(*stud_response(img,mask),cols)

class TestStudGrid(unittest.TestCase):
    def test_eight_studs(self):
        r=frame(4,24,(2,-3))
        self.assertEqual(r["supported"],8)
        self.assertLess(np.linalg.norm(np.array(r["center_offset_mm"])-[2,-3]),1.0)
        self.assertLess(abs(angle_delta(r["orientation_deg"],24,180)),3)
        self.assertGreaterEqual(r["competing_margin"],.08)
    def test_four_studs_symmetry(self):
        r=frame(2,114,(-4,2))
        self.assertEqual(r["supported"],4)
        self.assertEqual(r["orientation_period_deg"],90)
        self.assertLess(abs(angle_delta(r["orientation_deg"],114,90)),3)
    def test_missing_stud(self):
        self.assertLess(frame(4,24,omit=0)["supported"],8)
    def test_blank(self):
        img=np.zeros((241,241,3),np.uint8)
        r=fit_grid(*stud_response(img,np.ones(img.shape[:2],np.uint8)),2)
        self.assertEqual(r["supported"],0)
