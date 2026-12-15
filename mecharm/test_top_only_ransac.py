import unittest
import math
import numpy as np
from top_only_ransac import estimate_top_only

def synthetic(kind,theta=27.,tilt=24.,bulge=True):
    height,width=260,320
    fx=fy=295.
    cx,cy=160.,130.
    intr=dict(width=width,height=height,fx=fx,fy=fy,ppx=cx,ppy=cy,coeffs=[0]*5)
    y,x=np.indices((height,width))
    rays=np.stack(((x-cx)/fx,(y-cy)/fy,np.ones_like(x)),axis=-1)
    theta,tilt=np.deg2rad([theta,tilt])
    n=np.array([0.,math.sin(tilt),math.cos(tilt)])
    ex=np.array([1.,0.,0.]); ey=np.cross(n,ex)
    axis=math.cos(theta)*ex+math.sin(theta)*ey
    minor=np.cross(n,axis)
    top_center=np.array([0.,0.,235.])
    plane_distance=float(top_center@n)
    nr=rays@n
    ztop=plane_distance/nr
    p=rays*ztop[:,:,None]-top_center
    long=64.4 if kind=="2x4" else 32.2
    dlong=np.abs(p@axis); dshort=np.abs(p@minor)
    top=(dlong<=long/2)&(dshort<=16.1)
    side=(dlong<=long/2)&(dshort<=24.5)&~top if bulge else np.zeros_like(top)
    z=(plane_distance+19.2)/nr
    z[top]=ztop[top]
    z[side]=(ztop+6)[side]
    yy,xx=np.nonzero(top|side)
    from cv2 import convexHull
    c=convexHull(np.column_stack((xx,yy)).astype(np.int32))
    return z,intr,c,n,top_center,theta,top

class TopOnly(unittest.TestCase):
    def test_plate_versus_side_silhouette(self):
        for shape in ("2x4","2x2"):
            z,i,c,n,p,yaw,top=synthetic(shape)
            out=estimate_top_only(z,i,c,shape,gravity_camera=n)
            self.assertTrue(out["ok"],out)
            self.assertLess(np.linalg.norm(np.array(out["center_camera_mm"])-p),.9)
            symmetry=180 if shape=="2x4" else 90
            self.assertLess(abs((out["yaw_deg"]-math.degrees(yaw)+symmetry/2)%symmetry-symmetry/2),2.)
            self.assertLess(out["diagnostics"]["top_table_angle_deg"],1.)
            self.assertGreater(out["diagnostics"]["table_support"],0)
            self.assertGreater(out["diagnostics"]["top_support"],0)
    def test_corners_and_signed_body_distance(self):
        z,i,c,n,p,_,top=synthetic("2x4")
        side_pattern=np.zeros_like(top); side_pattern[117:140,150:170]=True
        studs=side_pattern & top
        z[studs]-=4.5
        out=estimate_top_only(z,i,c,"2x4",gravity_camera=n)
        self.assertTrue(out["ok"],out)
        p3=np.asarray(out["corners_camera_mm"])
        self.assertEqual(p3.shape,(4,3))
        self.assertTrue(np.allclose(p3.mean(0),out["center_camera_mm"],atol=1e-8))
        lengths=np.sort(np.linalg.norm(np.roll(p3,-1,axis=0)-p3,axis=1))
        self.assertTrue(np.allclose(lengths,np.repeat(out["dimensions_mm"],2),atol=1e-8))
        di=out["diagnostics"]
        self.assertGreater(di["above_body_plane_in_roi"],0)
        self.assertGreater(di["below_body_plane_in_roi"],0)
        self.assertEqual(sum(di[k] for k in ("above_body_plane_in_roi",
                         "below_body_plane_in_roi","near_body_plane_in_roi")),di["valid_roi_depth"])

    def test_missing_and_bad_shapes_are_not_fallback(self):
        z,i,c,n,p,_,top=synthetic("2x4",bulge=False)
        z[top]=0
        out=estimate_top_only(z,i,c,"2x4",gravity_camera=n)
        self.assertEqual(out["reason"],"insufficient_brick_depth_coverage")
        self.assertIsNone(out["center_camera_mm"])
        z,i,c,n,p,_,_=synthetic("2x2",bulge=False)
        out=estimate_top_only(z,i,c,"2x4",gravity_camera=n)
        self.assertEqual(out["reason"],"unsupported_top_footprint")
    def test_missing_table_fails(self):
        z,i,c,n,p,_,top=synthetic("2x2",bulge=False)
        z[~top]=0
        out=estimate_top_only(z,i,c,"2x2")
        self.assertEqual(out["reason"],"insufficient_neighboring_table_depth")
    def test_no_imu(self):
        z,i,c,n,p,_,_=synthetic("2x2",tilt=37.)
        out=estimate_top_only(z,i,c,"LEGO_2_2")
        self.assertTrue(out["ok"],out)
        self.assertIsNone(out["diagnostics"]["table_gravity_angle_deg"])

if __name__=="__main__":
    unittest.main()
