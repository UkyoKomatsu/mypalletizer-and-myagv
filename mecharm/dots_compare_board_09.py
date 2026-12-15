"""Offline D/E marker-board comparison. Millimeters; reads saved images only.

Manifest embeds camera_to_flange and requires independently measured board
model. A fixed T_board_base is anchored to exactly one labeled reference image.
This script never opens a camera, serial port, arm connection or other device.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from camera_geometry import camera_to_base, checked_transform


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def vector(value, n):
    x=np.asarray(value,dtype=float)
    if x.shape!=(n,) or not np.isfinite(x).all():
        raise ValueError(f"Expected {n} finite values")
    return x


def angle(a,b):
    a,b=vector(a,3),vector(b,3)
    if min(np.linalg.norm(a),np.linalg.norm(b))<1e-10:
        raise ValueError("zero direction")
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b)))


def angular_pose(a,b):
    cos=np.clip((np.trace(a[:3,:3].T@b[:3,:3])-1)/2,-1,1)
    return float(np.degrees(np.arccos(cos)))


def board_layout(model):
    if model.get("units")!="mm" or model.get("dictionary")!="DICT_4X4_50":
        raise ValueError("Expected DICT_4X4_50 model with mm corners")
    result={}
    for m in model["markers"]:
        idx=m["id"]; pts=np.asarray(m["corners_mm"],float)
        if type(idx) is not int or not 0<=idx<50 or idx in result or pts.shape!=(4,3):
            raise ValueError("Invalid or repeated marker ID/corners")
        if not np.isfinite(pts).all() or not np.allclose(pts[:,2],0):
            raise ValueError("Invalid planar board corners")
        side=np.linalg.norm(np.roll(pts,-1,axis=0)-pts,axis=1)
        if min(side)<=0 or abs(cv2.contourArea(pts[:,:2].astype(np.float32)))<1e-6:
            raise ValueError("Degenerate marker")
        result[idx]=pts
    if len(result)<3:
        raise ValueError("At least three configured markers required")
    if np.linalg.matrix_rank(np.asarray([x.mean(axis=0) for x in result.values()])[:,:2]
                              -np.asarray([x.mean(axis=0) for x in result.values()])[0,:2])<2:
        raise ValueError("Marker layout does not span the board")
    return result


def camera_matrix(intr):
    fx,fy,cx,cy=vector([intr[i] for i in ("fx","fy","ppx","ppy")],4)
    if min(fx,fy)<=0:
        raise ValueError("Invalid focal length")
    dist=np.asarray(intr.get("coeffs",[0]*5),float).ravel()
    if not np.isfinite(dist).all() or len(dist) not in (4,5,8,12,14):
        raise ValueError("Unsupported distortion coefficients")
    model=intr.get("model")
    if np.any(dist!=0) and model not in ("opencv_brown_conrady", "distortion.brown_conrady"):
        raise ValueError("Distortion model is not OpenCV Brown-Conrady")
    return np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]),dist


def detect(image, dictionary):
    if image is None or image.ndim not in (2,3) or image.dtype!=np.uint8:
        raise ValueError("Expected saved 8-bit image")
    params=cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
    c,ids,_=cv2.aruco.ArucoDetector(dictionary,params).detectMarkers(gray)
    result={}
    if ids is None:
        return result
    for i,p in zip(ids.ravel(),c):
        i=int(i)
        if i in result:
            raise ValueError("Repeated detected marker ID")
        result[i]=p.reshape(4,2).astype(float)
    return result


def ambiguous(scores, px=0.15, xyz_mm=1.0, deg=1.0):
    """Near-equal reprojection does not resolve meaningfully different planar hypotheses."""
    best=scores[0]
    for alt in scores[1:]:
        if alt["rms_px"]-best["rms_px"]>px:
            continue
        a,b=np.asarray(best["board_from_camera"]),np.asarray(alt["board_from_camera"])
        if np.linalg.norm(a[:3,3]-b[:3,3])>xyz_mm or angular_pose(a,b)>deg:
            return True
    return False


def estimate_e(detected, layout, K, dist, *, pnp=cv2.solvePnPGeneric):
    try:
        ids=sorted(set(detected)&set(layout))
        centers=np.asarray([layout[i].mean(axis=0)[:2] for i in ids])
        if len(ids)<3 or np.linalg.matrix_rank(centers-centers[0])<2:
            return dict(ok=False,reason="need_three_noncollinear_markers",ids=ids)
        obj=np.concatenate([layout[i] for i in ids]).astype(np.float64)
        img=np.concatenate([np.asarray(detected[i],float) for i in ids]).astype(np.float64)
        if img.shape!=(len(obj),2) or not np.isfinite(img).all():
            raise ValueError("invalid measured marker corners")
        if cv2.contourArea(cv2.convexHull(img.astype(np.float32)))<100:
            return dict(ok=False,reason="insufficient_image_spread",ids=ids)
        r=pnp(obj,img,K,dist,flags=cv2.SOLVEPNP_IPPE)
        if not r[0]:
            return dict(ok=False,reason="ippe_failed",ids=ids)
        candidates=[]
        for rv,tv in zip(r[1],r[2]):
            if not (np.isfinite(rv).all() and np.isfinite(tv).all()):
                continue
            R,_=cv2.Rodrigues(rv)
            t=np.asarray(tv).reshape(3)
            center_cam=(R@obj.T).T+t
            if np.any(center_cam[:,2]<=0):
                continue
            C=np.eye(4); C[:3,:3]=R; C[:3,3]=t
            M=np.linalg.inv(C)
            if M[2,3]<=0 or M[2,2]>=0:
                continue  # printed side faces a camera above board and looking toward it
            pred=cv2.projectPoints(obj,rv,tv,K,dist)[0].reshape(-1,2)
            errors=np.linalg.norm(pred-img,axis=1)
            candidates.append(dict(board_from_camera=M.tolist(),
                rms_px=float(np.sqrt(np.mean(errors**2))),max_px=float(np.max(errors))))
        candidates.sort(key=lambda x:x["rms_px"])
        if not candidates:
            return dict(ok=False,reason="invalid_cheirality_or_board_face",ids=ids)
        if ambiguous(candidates):
            return dict(ok=False,reason="ambiguous_planar_pose",ids=ids,hypotheses=candidates)
        best=candidates[0]
        if best["rms_px"]>1.5 or best["max_px"]>3:
            return dict(ok=False,reason="marker_reprojection_too_large",ids=ids,hypotheses=candidates)
        return dict(ok=True,ids=ids,hypotheses=candidates,**best)
    except (ValueError,TypeError,KeyError,cv2.error,np.linalg.LinAlgError) as exc:
        return dict(ok=False,reason=f"invalid_detection_or_pose: {exc}")


def alignment(board_from_camera_ref,base_from_flange_ref,camera_to_flange_mount):
    """Anchor from one captured frame. Never recompute in evaluate_view."""
    return checked_transform(board_from_camera_ref)@np.linalg.inv(
        camera_to_base(base_from_flange_ref,camera_to_flange_mount))


def apply(pose, center, gravity=None, normal=None, axis=None, period=180):
    T=checked_transform(pose)
    p=(T@np.r_[vector(center,3),1.])[:3]
    if float(center[2])<=0:
        raise ValueError("center behind camera")
    Q=T[:3,:3]
    d=dict(center_board_mm=p.tolist(),camera_origin_board_mm=T[:3,3].tolist(),
           camera_optical_axis_board=Q[:,2].tolist(),board_from_camera=T.tolist())
    if gravity is not None:
        d["imu_against_board_down_deg"]=angle(Q@vector(gravity,3),[0,0,-1])
    if normal is not None:
        v=Q@vector(normal,3)
        d["ransac_plane_normal_error_deg"]=min(angle(v,[0,0,1]),angle(-v,[0,0,1]))
    if axis is not None:
        d_axis=Q@vector(axis,3)
        d["yaw_board_deg"]=(float(np.degrees(np.arctan2(d_axis[1],d_axis[0])))%period
                             if np.linalg.norm(d_axis[:2])>1e-8 else None)
    return d


def evaluate_view(spec, e, fixed_board_from_base, mount, period):
    center=spec.get("center_camera_mm")
    record=dict(E_pose=e,D=None,E=None,measurement_id=spec["id"],
                shared_center_camera_mm=center,dimensions_mm=spec.get("dimensions_mm"),
                lego_source=spec.get("lego_source"))
    if center is None:
        record["reason"]="missing_shared_lego_center"
        return record
    extra=dict(gravity=spec.get("gravity_camera"),normal=spec.get("ransac_normal_camera"),
               axis=spec.get("long_axis_camera"),period=period)
    if fixed_board_from_base is not None and spec.get("base_from_flange") is not None:
        try:
            record["D"]=apply(fixed_board_from_base@camera_to_base(spec["base_from_flange"],mount),
                              center,**extra)
        except (ValueError,TypeError) as exc:
            record["D_error"]=str(exc)
    if e.get("ok"):
        try:
            record["E"]=apply(e["board_from_camera"],center,**extra)
        except (ValueError,TypeError) as exc:
            record["E_error"]=str(exc)
    if record["D"] is not None and record["E"] is not None:
        D,E=record["D"],record["E"]
        diff=np.asarray(E["center_board_mm"])-D["center_board_mm"]
        o=np.asarray(E["camera_origin_board_mm"])-D["camera_origin_board_mm"]
        record.update(E_minus_D_center_xyz_mm=diff.tolist(),E_minus_D_center_norm_mm=float(np.linalg.norm(diff)),
                      E_minus_D_camera_origin_mm=o.tolist(),E_minus_D_camera_origin_norm_mm=float(np.linalg.norm(o)),
                      optical_axis_delta_deg=angle(E["camera_optical_axis_board"],D["camera_optical_axis_board"]))
        if E.get("yaw_board_deg") is not None and D.get("yaw_board_deg") is not None:
            record["E_minus_D_yaw_symmetry_deg"]=float((E["yaw_board_deg"]-D["yaw_board_deg"]+period/2)%period-period/2)
    if spec.get("independent_truth_board_mm") is not None:
        truth=vector(spec["independent_truth_board_mm"],3)
        for method in ("D","E"):
            if record[method] is not None:
                delta=np.asarray(record[method]["center_board_mm"])-truth
                record[method]["truth_error_xyz_mm"]=delta.tolist()
                record[method]["truth_error_norm_mm"]=float(np.linalg.norm(delta))
    return record


def annotate(image,detections,spec,K,dist):
    img=image.copy()
    for idx,corners in detections.items():
        pts=np.round(corners).astype(np.int32)
        cv2.polylines(img,[pts],True,(40,220,40),2)
        cv2.putText(img,str(idx),tuple(pts[0]),cv2.FONT_HERSHEY_SIMPLEX,.65,(40,220,40),2)
    c=spec.get("center_camera_mm")
    if c is not None and vector(c,3)[2]>0:
        pt=cv2.projectPoints(np.asarray([c],float),np.zeros(3),np.zeros(3),K,dist)[0].ravel()
        if np.isfinite(pt).all() and 0<=pt[0]<img.shape[1] and 0<=pt[1]<img.shape[0]:
            cv2.drawMarker(img,tuple(np.round(pt).astype(int)),(255,90,20),cv2.MARKER_CROSS,18,2)
    return img


def persist(output, report, annotations):
    output.mkdir(parents=True,exist_ok=False)
    (output/"comparison.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    fields=["measurement_id","is_alignment_anchor","E_reason","marker_rms_px","D_x_mm","D_y_mm","D_z_mm",
            "E_x_mm","E_y_mm","E_z_mm","E_minus_D_x_mm","E_minus_D_y_mm","E_minus_D_z_mm","E_minus_D_center_norm_mm",
            "E_minus_D_camera_origin_norm_mm","optical_axis_delta_deg","E_minus_D_yaw_symmetry_deg",
            "D_imu_deg","E_imu_deg","D_ransac_deg","E_ransac_deg","dimension_short_mm","dimension_long_mm"]
    rows=[]
    for r in report["rows"]:
        row={k:r.get(k) for k in fields}
        row["E_reason"]=r["E_pose"].get("reason"); row["marker_rms_px"]=r["E_pose"].get("rms_px")
        if r.get("dimensions_mm") is not None:
            row["dimension_short_mm"],row["dimension_long_mm"]=r["dimensions_mm"]
        if r.get("E_minus_D_center_xyz_mm") is not None:
            row.update(zip(["E_minus_D_x_mm","E_minus_D_y_mm","E_minus_D_z_mm"],r["E_minus_D_center_xyz_mm"]))
        for m in ("D","E"):
            if r[m] is not None:
                row.update(zip([f"{m}_x_mm",f"{m}_y_mm",f"{m}_z_mm"],r[m]["center_board_mm"]))
                row[m+"_imu_deg"]=r[m].get("imu_against_board_down_deg")
                row[m+"_ransac_deg"]=r[m].get("ransac_plane_normal_error_deg")
        rows.append(row)
    with (output/"comparison.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    for number,img in annotations:
        if not cv2.imwrite(str(output/f"frame_{number:03d}_annotated.png"),img):
            raise OSError("Could not write annotated image")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    independent=[r for r in report["rows"] if not r["is_alignment_anchor"]]
    for m in ("D","E"):
        q=np.array([r[m]["center_board_mm"] if r[m] is not None else [np.nan]*3 for r in independent]).reshape(-1,3)
        axes[0,0].plot(q[:,0],q[:,1],"o-",label=m)
        axes[0,1].plot(q[:,0],q[:,2],"o-",label=m)
    for ax in axes[0]:
        ax.set_xlabel("Board X [mm]"); ax.legend()
    axes[0,0].set_ylabel("Board Y [mm]"); axes[0,1].set_ylabel("Board Z [mm]")
    axes[1,0].plot([r.get("E_minus_D_center_norm_mm") for r in independent],"o-")
    axes[1,0].set_ylabel("D/E center difference [mm]")
    axes[1,1].plot([r["E_pose"].get("rms_px") for r in independent],"o-")
    axes[1,1].set_ylabel("E marker RMS [px]")
    for ax in axes.flat: ax.grid(alpha=.25)
    fig.suptitle("D/E out-of-reference views only; method agreement is not external truth")
    fig.tight_layout(); fig.savefig(output/"comparison.png",dpi=150); plt.close(fig)


def replay(manifest_path, board_path, output):
    manifest,model=load(manifest_path),load(board_path)
    layout=board_layout(model)
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    mount=checked_transform(manifest["camera_to_flange"])
    anchor=manifest["reference_frame_id"]
    frames=manifest["frames"]
    identities=[spec["id"] for spec in frames]
    anchors=[i for i,x in enumerate(identities) if x==anchor]
    if len(anchors)!=1 or len(set(identities))!=len(identities):
        raise ValueError("Exactly one unique alignment-anchor frame required")
    period={"2x4":180,"2x2":90}[manifest["brick"]]
    data=[]; annotations=[]
    for i,spec in enumerate(frames):
        path=(manifest_path.parent/spec["rgb"]).resolve()
        image=cv2.imread(str(path),cv2.IMREAD_COLOR) if path.is_file() else None
        try:
            K,dist=camera_matrix(spec["intrinsics"])
            if image is not None and ("width" in spec["intrinsics"] and image.shape[1]!=spec["intrinsics"]["width"]
                                     or "height" in spec["intrinsics"] and image.shape[0]!=spec["intrinsics"]["height"]):
                raise ValueError("Image size/intrinsics mismatch")
            found=detect(image,dictionary)
            e=estimate_e(found,layout,K,dist)
        except (ValueError,TypeError,KeyError,cv2.error) as exc:
            e=dict(ok=False,reason=str(exc)); found={}
        data.append((spec,e,hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None))
        if image is not None:
            if "K" in locals() and found:
                try:
                    image=annotate(image,found,spec,K,dist)
                except (ValueError,TypeError,cv2.error):
                    pass
            annotations.append((i,image))
    reference,eref,_=data[anchors[0]]
    fixed=None
    if eref.get("ok") and reference.get("base_from_flange") is not None:
        fixed=alignment(eref["board_from_camera"],reference["base_from_flange"],mount)
    results=[]
    for spec,e,image_hash in data:
        r=evaluate_view(spec,e,fixed,mount,period)
        r["is_alignment_anchor"]=spec["id"]==anchor
        r["image_sha256"]=image_hash
        results.append(r)
    report=dict(board_model=model,board_model_sha256=hashlib.sha256(board_path.read_bytes()).hexdigest(),
                manifest=manifest,manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                reference_frame_id=anchor,reference_anchor_is_validation=False,
                board_from_base_fixed=fixed.tolist() if fixed is not None else None,
                limitations=["D reference pose is forced to coincide with E and is excluded from validation",
                             "All later D poses use that one fixed alignment and saved measured flange",
                             "D/E center agreement is not absolute accuracy without external surveyed truth",
                             "Physical board scale must be independently measured; do not rescale model twice"],
                rows=results)
    persist(output,report,annotations)
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--board",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args(argv)
    if args.output.exists(): p.error("Choose a fresh output")
    report=replay(args.manifest,args.board,args.output)
    print(json.dumps(dict(reference_aligned=report["board_from_base_fixed"] is not None,
                          D_eligible=sum(r["D"] is not None and not r["is_alignment_anchor"] for r in report["rows"]),
                          E_eligible=sum(r["E"] is not None and not r["is_alignment_anchor"] for r in report["rows"]))))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
