"""Offline, saved-frame comparison. No robot/network I/O."""
import argparse
import itertools
import json
from pathlib import Path

import cv2 as cv
import numpy as np

PITCH_MM = 16.0
PPMM = 3

def unit(x):
    return x / np.linalg.norm(x)

def angle(v, period):
    return float(np.degrees(np.arctan2(v[1], v[0])) % period)

def angle_delta(a, b, period):
    return float((a - b + period / 2) % period - period / 2)

def grid(cols):
    x, y = np.meshgrid(np.arange(cols) - (cols - 1) / 2, [-.5, .5])
    return np.stack([x.ravel(), y.ravel()], axis=-1) * PITCH_MM

def rotate(points, degrees):
    t = np.radians(degrees)
    return points @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])

def rectify(image, target, intr, gravity, size=241):
    # Only a shared metric plane, not a new estimate of stud/top height.
    n = unit(np.array(gravity, float))
    origin = np.array(target["camera_mm"], float)
    if not np.isfinite(origin).all() or origin[2] <= 0 or n @ origin < 50:
        raise ValueError("invalid_plane")
    ex = unit(np.array([1, 0, 0]) - n * n[0])
    ey = np.cross(n, ex)
    center = size // 2
    xx, yy = np.meshgrid((np.arange(size) - center) / PPMM, (np.arange(size) - center) / PPMM)
    k = np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1]])
    if np.max(np.abs(intr.get("coeffs", [0]))) > 1e-7:
        raise ValueError("unsupported_nonzero_distortion")
    xyz = origin + xx[..., None] * ex + yy[..., None] * ey
    if np.any(xyz[...,2] < 1):
        raise ValueError("projection_behind_camera")
    uv = (xyz @ k.T)[..., :2] / xyz[..., 2, None]
    source_mask = np.zeros(image.shape[:2], np.uint8)
    cv.fillPoly(source_mask, [np.array(target["contour"], np.int32)], 1)
    mx, my = (u.astype(np.float32) for u in uv.transpose(2,0,1))
    remap = lambda a, mode: cv.remap(a, mx, my, mode, borderMode=cv.BORDER_CONSTANT)
    img = remap(image, cv.INTER_LINEAR)
    mask = remap(source_mask, cv.INTER_NEAREST)
    edge = np.array(target["edge_rays"], float)
    edge = edge * ((n @ origin) / (edge @ n))[:,None]
    d = edge[1] - edge[0]
    return img, mask, np.stack([ex, ey]), angle(np.array([d @ ex, d @ ey]), 180), origin, k

def stud_response(image, mask):
    # Gradient energy normal to an expected LEGO stud rim. Require local
    # circular evidence above nearby off-rim energy, not only good grid fit.
    g = cv.GaussianBlur(cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype(np.float32),(5,5), .9)
    # Gradient magnitude; angular-sector gate requires evidence around the
    # ring rather than trusting a single patch/border.
    gx = cv.Sobel(g, cv.CV_32F,1,0,ksize=3)/8
    gy = cv.Sobel(g, cv.CV_32F,0,1,ksize=3)/8
    mag = np.hypot(gx,gy)
    axis = np.arange(-20,21)
    xx,yy = np.meshgrid(axis,axis)
    r = np.hypot(xx,yy)
    theta = np.arctan2(yy,xx)
    scores = []
    raw = []
    for rad in [12, 14, 16, 18]:
        rim = abs(r-rad) <= 1.5
        inner = (r >= max(4,rad-8)) & (r <= rad-4)
        def mean(m):
            k = m.astype(np.float32)
            return cv.filter2D(mag,-1,k/k.sum(),borderType=cv.BORDER_CONSTANT)
        quadrants = np.stack([mean(rim & (theta >= -np.pi + i * np.pi/2) &
                                        (theta < -np.pi + (i+1) * np.pi/2)) for i in range(4)])
        ring = np.sort(quadrants,axis=0)[1]  # >=3 sectors supported
        scores.append((ring - mean(inner)) / (mean(inner) + 1.4))
        raw.append(ring)
    i = np.argmax(scores,axis=0)
    score = np.max(scores,axis=0)
    evidence = np.take_along_axis(np.stack(raw),i[None],axis=0)[0]
    safe = cv.erode(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(23,23))).astype(bool)
    return np.where(safe,score,-2.), np.where(safe,evidence,0.)

def sample(image, x, y, border):
    return cv.remap(image.astype(np.float32,copy=False),np.atleast_2d(x).astype(np.float32),
                    np.atleast_2d(y).astype(np.float32),cv.INTER_LINEAR,
                    borderMode=cv.BORDER_CONSTANT,borderValue=border).reshape(np.shape(x))

def score_poses(response, centers, angles, cols):
    points = grid(cols)
    c = np.cos(np.radians(angles))[:, None]
    s = np.sin(np.radians(angles))[:, None]
    x = centers[:, 0, None] + (c * points[:,0] - s * points[:,1]) * PPMM
    y = centers[:, 1, None] + (s * points[:,0] + c * points[:,1]) * PPMM
    vals = sample(response,x,y,-2.)
    return vals.mean(axis=1) + .45 * np.quantile(vals,.25,axis=1), x, y, vals

def fit_grid(response, evidence, cols):
    period = 180 if cols == 4 else 90
    center = np.array(response.shape[::-1]) // 2
    # ±10 mm ROI around the baseline seed; all orientations, never trust A yaw.
    coarse = np.array(list(itertools.product(range(-30,31,3),range(-30,31,3),range(0,period,3))),float)
    score, _, _, _ = score_poses(response,coarse[:,:2]+center,coarse[:,2],cols)
    seeds = []
    for idx in np.argsort(score)[::-1]:
        row = coarse[idx]
        if all(np.linalg.norm(row[:2]-a[:2]) >= 9 or abs(angle_delta(row[2],a[2],period)) >= 12 for a in seeds):
            seeds.append(row)
            if len(seeds) == 8:
                break
    dense = np.concatenate([a+np.array(list(itertools.product(range(-3,4),range(-3,4),range(-3,4))),float) for a in seeds])
    score,x,y,vals = score_poses(response,dense[:,:2]+center,dense[:,2],cols)
    order = np.argsort(score)[::-1]
    best = order[0]
    row = dense[best]
    second = next((i for i in order if np.linalg.norm(row[:2]-dense[i,:2]) >= 9 or
                   abs(angle_delta(row[2],dense[i,2],period)) >= 12),None)
    raw = sample(evidence,x[best],y[best],0.)
    matched = (vals[best] >= .04) & (raw >= 1.4)
    margin = float(score[best]-score[second]) if second is not None else None
    return dict(center_offset_mm=(row[:2]/PPMM).tolist(), orientation_deg=float(row[2]%period),
                orientation_period_deg=period, score=float(score[best]), competing_margin=margin,
                ring_scores=vals[best].tolist(), ring_strengths=raw.tolist(),
                supported=int(np.sum(matched)), expected=2*cols)

def analyze(j, image, gravity, forced_cols=None):
    target=j.get("target")
    if target is None:
        return {"status":"no_baseline_roi", "A_error":j.get("error")}
    if gravity is None:
        return {"status":"no_saved_gravity"}
    lengths=sorted(target["measured_size_mm"])
    ratio = lengths[1] / lengths[0]
    if forced_cols is None and not (1.65 <= ratio <= 2.35 or 1.0 <= ratio <= 1.25):
        return {"status":"unsupported_size", "A_size_mm":lengths}
    cols=forced_cols or (4 if ratio >= 1.65 else 2)
    rect,mask,axes,a_angle,origin,k=rectify(image,target,j["intrinsics"],gravity)
    response,evidence=stud_response(rect,mask)
    result=fit_grid(response,evidence,cols)
    a = {"center_camera_mm":origin.tolist(),"probe_pixel":target["pixel"], "edge_orientation_deg":a_angle,
         "measured_size_mm":lengths,"orientation_meaning":"long_axis_mod_180" if cols==4 else "edge_family_mod_90"}
    if cols==2:
        a["edge_orientation_deg"] %= 90
    result["A"]=a
    status = ("incomplete_ring_support" if result["supported"] < result["expected"] else
              "ambiguous_alternative" if result["competing_margin"] is None or result["competing_margin"] < .08 else
              "roi_search_boundary" if max(abs(i) for i in result["center_offset_mm"]) > 9 else "accepted")
    result["status"]=status
    if status=="accepted":
        xyz=origin + np.array(result["center_offset_mm"])@axes
        uv=k@xyz
        result["B_center_camera_mm_on_shared_plane"]=xyz.tolist()
        result["B_pixel"]=(uv[:2]/uv[2]).tolist()
        result["B_minus_A_orientation_deg"]=angle_delta(result["orientation_deg"],a["edge_orientation_deg"],
                                                         result["orientation_period_deg"])
        result["B_minus_A_center_on_shared_plane_mm"]=float(np.linalg.norm(result["center_offset_mm"]))
    return result

def batch(datasets, last_only=False):
    rows=[]
    for root in datasets:
        obs=json.loads((root/"observations.json").read_text(encoding="utf-8-sig"))
        bydir={s.get("directory"): s for s in obs["samples"]}
        diagnostic = root/"B_stopped_readback.json"
        if diagnostic.is_file():
            stopped = json.loads(diagnostic.read_text(encoding="utf-8-sig"))
            bydir["B_stopped_diagnostic"] = {"gravity_camera":stopped.get("gravity_camera"),
                                            "status":"diagnostic_only_invalid_motion"}
        folders = {p.parent.name for p in root.glob("*/frame_*.json")}
        for name, sample in bydir.items():
            if name and name not in folders:
                rows.append({"dataset":root.name,"pose":name,"frame":None,
                             "pose_status":sample.get("status"),"status":"no_saved_frames"})
        for path in sorted(root.glob("*/frame_*.json")):
            if path.parent.name.startswith("preflight") or last_only and path.name != "frame_0007.json":
                continue
            sample=bydir.get(path.parent.name,{})
            j=json.loads(path.read_text(encoding="utf-8-sig"))
            image=cv.imread(str(path).replace(".json","_rgb.png"))
            try:
                r=analyze(j,image,sample.get("gravity_camera")) if image is not None else {"status":"missing_rgb"}
            except (KeyError,TypeError,ValueError,cv.error,ZeroDivisionError) as e:
                r={"status":"input_error","reason":str(e)}
            rows.append({"dataset":root.name,"pose":path.parent.name,"frame":path.stem,
                         "pose_status":sample.get("status"),**r})
    return rows

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",nargs="+",type=Path)
    parser.add_argument("--last-only",action="store_true")
    args=parser.parse_args()
    print(json.dumps(batch(args.dataset,args.last_only),allow_nan=False,indent=2))
