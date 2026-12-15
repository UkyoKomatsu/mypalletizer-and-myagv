"""Offline bridge: completed guarded ABA capture -> D/E replay manifest.

Does not open devices or change any robot logic. Selects one usable RGB-D frame
per independently stopped stage and labels A0 as the only alignment anchor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from camera_geometry import checked_transform
from dots_compare_board_09 import board_layout, camera_matrix, detect, estimate_e, load, vector


STAGES=("A0","B0","A1")


def flange_transform(pose):
    pose=vector(pose,6)
    x,y,z=np.radians(pose[3:])
    a,b,c=np.sin([x,y,z]); d,e,f=np.cos([x,y,z])
    t=np.eye(4)
    t[:3,:3]=[[f*e,f*b*a-c*d,f*b*d+c*a],[c*e,c*b*a+f*d,c*b*d-f*a],[-b,e*a,e*d]]
    t[:3,3]=pose[:3]
    return t


def contained(directory, file):
    path=(directory/file).resolve()
    try:
        path.relative_to(directory.resolve())
    except ValueError as exc:
        raise ValueError("capture path is outside its stage directory") from exc
    return path


def observation_rows(run):
    p=run/"trajectory.jsonl"
    if not p.is_file():
        return {},False
    rows=[json.loads(line) for line in p.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    obs={}
    for row in rows:
        if row.get("kind")!="observation" or row.get("stage") not in STAGES:
            continue
        stage=row["stage"]
        if stage in obs:
            raise ValueError(f"duplicate completed observation for {stage}")
        obs[stage]=row
    terminal=[r for r in rows if r.get("kind")=="result"]
    return obs,len(terminal)==1 and terminal[0].get("status")=="collected"


def fit_normal(depth_png, frame, gravity, brick, estimator):
    if estimator is None:
        return None,"not_requested"
    raw=cv2.imread(str(depth_png),cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim!=2:
        return None,"missing_aligned_depth"
    target=frame.get("target",{})
    d=estimator(raw.astype(float)*(frame["depth_units_m"]*1000.),
                frame["intrinsics"],target["contour"],brick,gravity_camera=gravity)
    # This is the fitted TABLE normal, not the LEGO top plane.
    diagnosis=d.get("diagnostics",{})
    normal=diagnosis.get("table_normal_camera")
    if normal is None:
        return None,d.get("reason","table_fit_unavailable")
    normal=vector(normal,3)
    if np.linalg.norm(normal)<1e-8:
        return None,"degenerate_table_normal"
    return normal.tolist(),"fitted_from_saved_metric_depth"


def build(run,output,board_file,brick,estimator=None):
    model=load(board_file)
    layout=board_layout(model)
    dict_cv=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    obs,completed=observation_rows(run)
    audit=dict(source=str(run.resolve()),completed_motion_log=completed,stages={},manifest_ready=False,
               board_sha256=hashlib.sha256(board_file.read_bytes()).hexdigest(),
               caveats=["Frames are saved by the original guarded callback, not captured by this converter.",
                        "A0 is the single alignment reference, not validation or independent absolute truth.",
                        "Flange/gravity are observation-level stationary measurements; not synchronized per sensor frame.",
                        "An offline marker failure cannot stop a prior physical move.",
                        "No new physical data; absent markers or incomplete capture do not create a D/E result."])
    chosen=[]; mounts=[]
    for stage in STAGES:
        root=run/stage
        stage_log={"saved_frames":0,"marker_and_LEGO_usable_frames":0,"selection":None,"failures":{}}
        audit["stages"][stage]=stage_log
        fs=sorted(root.glob("frame_*.json"))
        stage_log["saved_frames"]=len(fs)
        if stage not in obs or obs[stage].get("simulated") or obs[stage].get("frame_directory")!=stage:
            stage_log["blocker"]="missing_verified_completed_capture"
            continue
        gfile=root/"survey_geometry.json"
        if not gfile.is_file():
            stage_log["blocker"]="missing_stationary_geometry"
            continue
        g=load(gfile)
        try:
            base_from_flange=flange_transform(g["flange_pose"])
            base_from_camera=checked_transform(g["camera_to_base"])
            mount=checked_transform(np.linalg.inv(base_from_flange)@base_from_camera)
            gravity=vector(g["gravity_camera"],3)
            if abs(np.linalg.norm(gravity)-1)>0.02:
                raise ValueError("gravity is not a unit direction")
        except (ValueError,TypeError,KeyError,np.linalg.LinAlgError) as exc:
            stage_log["blocker"]=f"invalid_stationary_geometry: {exc}"
            continue
        candidates=[]
        for p in fs:
            rgb=contained(root,p.stem+"_rgb.png")
            depth=contained(root,p.stem+"_depth.png")
            try:
                f=load(p)
                t=f.get("target")
                if f.get("error") or not t or not t.get("contour"):
                    raise ValueError("invalid_LEGO_estimate")
                center=vector(t.get("camera_mm"),3)
                size=sorted(vector(t.get("measured_size_mm"),2).tolist())
                sensor_times=vector([f.get("color_timestamp_ms"),f.get("depth_timestamp_ms")],2)
                scale=float(f.get("depth_units_m"))
                if center[2]<=0 or size[0]<=0 or not np.isfinite(scale) or scale<=0 or not depth.is_file():
                    raise ValueError("invalid_depth_or_center")
                intr=f["intrinsics"]
                K,dist=camera_matrix(intr)
                image=cv2.imread(str(rgb),cv2.IMREAD_COLOR) if rgb.is_file() else None
                if image is None or image.shape[:2]!=(intr["height"],intr["width"]):
                    raise ValueError("missing_RGB_or_intrinsics_size_mismatch")
                e=estimate_e(detect(image,dict_cv),layout,K,dist)
                if not e.get("ok"):
                    raise ValueError(e.get("reason","marker_pose_rejected"))
                candidates.append((e["rms_px"],p.stem,rgb,depth,f,center,size,sensor_times))
            except (ValueError,TypeError,KeyError,cv2.error) as exc:
                reason=str(exc)
                stage_log["failures"][reason]=stage_log["failures"].get(reason,0)+1
        stage_log["marker_and_LEGO_usable_frames"]=len(candidates)
        if not candidates:
            stage_log["blocker"]="no_frame_with_both_valid_marker_pose_and_LEGO"
            continue
        rms,stem,rgb,depth,f,center,size,ts=min(candidates,key=lambda v:(v[0],v[1]))
        try:
            normal,normal_status=fit_normal(depth,f,gravity,brick,estimator)
        except (ValueError,TypeError,KeyError,cv2.error) as exc:
            normal,normal_status=None,f"table_fit_failed: {exc}"
        rays=np.asarray(f["target"].get("edge_rays"),float)
        axis=None
        if rays.shape==(2,3) and np.isfinite(rays).all() and min(abs(rays@gravity))>1e-8:
            points=rays*((center@gravity)/(rays@gravity))[:,None]
            d=points[1]-points[0]
            if np.linalg.norm(d)>1e-8:
                axis=(d/np.linalg.norm(d)).tolist()
        stage_log["selection"]=stem
        stage_log["ransac_table_normal_status"]=normal_status
        chosen.append(dict(id=stage,stop_stage=stage,rgb=os.path.relpath(rgb,output.resolve()),
                           depth=os.path.relpath(depth,output.resolve()),intrinsics=f["intrinsics"],
                           base_from_flange=base_from_flange.tolist(),gravity_camera=gravity.tolist(),
                           ransac_normal_camera=normal,long_axis_camera=axis,
                           center_camera_mm=center.tolist(),dimensions_mm=size,
                           lego_source="same-frame validated contour estimate",
                           source_geometry_sha256=hashlib.sha256(gfile.read_bytes()).hexdigest(),
                           source_frame_json_sha256=hashlib.sha256((root/(stem+".json")).read_bytes()).hexdigest(),
                           source_rgb_depth_timestamps_ms=ts.tolist(),source_log_utc=obs[stage].get("timestamp_utc"),
                           marker_rms_px=rms))
        mounts.append(mount)
    manifest=None
    if completed and len(chosen)==3:
        if not all(np.allclose(mounts[0],m,atol=1e-6,rtol=0) for m in mounts):
            audit["blocker"]="recorded_camera_mount_not_constant"
        else:
            manifest=dict(brick=brick,reference_frame_id="A0",camera_to_flange=mounts[0].tolist(),
                          source_mode="guarded_stopped_A0_B0_A1",board_model_sha256=audit["board_sha256"],
                          observation_policy="one verified stopped frame per stage; lowest marker RMS",
                          frames=chosen)
            audit["manifest_ready"]=True
    else:
        audit["blocker"]="requires_completed_log_and_usable_frames_at_A0_B0_A1"
    output.mkdir(parents=True,exist_ok=False)
    (output/"coverage.json").write_text(json.dumps(audit,indent=2,allow_nan=False),encoding="utf-8")
    if manifest is not None:
        (output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding="utf-8")
    return audit


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--board",type=Path,required=True)
    p.add_argument("--brick",choices=["2x2","2x4"],required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--fit-table",action="store_true",help="use optional offline #08 top_only_ransac")
    a=p.parse_args(argv)
    if not a.run.is_dir(): p.error("--run must be an existing capture directory")
    fit=None
    if a.fit_table:
        try:
            from top_only_ransac import estimate_top_only as fit
        except ImportError:
            p.error("--fit-table requires top_only_ransac.py; without it, table normal stays unavailable")
    audit=build(a.run,a.output,a.board,a.brick,fit)
    print(json.dumps({k:audit.get(k) for k in ("manifest_ready","blocker")}))
    return 0 if audit["manifest_ready"] else 2


if __name__=="__main__":
    raise SystemExit(main())
