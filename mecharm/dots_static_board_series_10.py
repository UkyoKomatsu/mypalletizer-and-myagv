"""Static board series diagnostics from saved PNG+metadata only; no devices."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from dots_compare_board_09 import angle,angular_pose,board_layout,camera_matrix,detect,estimate_e,load


def limited_number(x):
    if type(x) in (int,float) and np.isfinite(x):
        return float(x)
    return None


def distribution(x):
    items=[v for v in x if v is not None]
    if not items:
        return dict(n=0,median=None,p95=None,max=None,sd=None)
    return dict(n=len(items),median=float(np.median(items)),p95=float(np.percentile(items,95)),
                max=float(max(items)),sd=float(np.std(items,ddof=1)) if len(items)>1 else None)


def synchronization(spec):
    stream=spec.get("stream_metadata",{})
    c,d=stream.get("rgb",{}),stream.get("depth",{})
    legacy=spec.get("source_rgb_depth_timestamps_ms",[])
    if not isinstance(legacy,list) or len(legacy)!=2: legacy=[None,None]
    t_rgb=limited_number(c.get("timestamp_ms",legacy[0]))
    t_depth=limited_number(d.get("timestamp_ms",legacy[1]))
    domain_c,domain_d=c.get("timestamp_domain"),d.get("timestamp_domain")
    domains_match=bool(domain_c and domain_d and domain_c==domain_d)
    raw=t_rgb-t_depth if t_rgb is not None and t_depth is not None else None
    explicitly_comparable=spec.get("comparable_stream_clock") is True and domains_match
    return dict(rgb_timestamp_ms=t_rgb,depth_timestamp_ms=t_depth,
                rgb_timestamp_domain=domain_c,depth_timestamp_domain=domain_d,
                rgb_number=c.get("number"),depth_number=d.get("number"),
                host_monotonic_ns=spec.get("host_monotonic_ns"),
                timestamp_domains_match=domains_match,
                raw_same_domain_rgb_minus_depth_ms=raw if domains_match else None,
                verified_comparable_rgb_minus_depth_ms=raw if explicitly_comparable else None,
                raw_pair_without_verified_clock_comparability=raw if not explicitly_comparable else None)


def usb_series(directory):
    if (directory/"INCOMPLETE.json").exists() or directory.name.endswith(".partial"):
        raise ValueError("Incomplete USB archive; choose a completed capture")
    capture=load(directory/"capture.json")
    records=capture["records"]; expected=capture["frames_saved"]
    if type(expected) is not int or expected!=len(records) or expected!=capture["frames_requested"]:
        raise ValueError("Incomplete USB frame manifest")
    for r in records:
        name=r["frame_folder"]
        if Path(name).name!=name: raise ValueError("Unsafe frame folder name")
        f=directory/name
        meta=load(f/"metadata.json")
        yield dict(id=name,rgb=f/"rgb_unaligned.png",intrinsics=meta["intrinsics"]["rgb"],
                   stream_metadata=meta.get("frames",{}),host_monotonic_ns=meta.get("host_monotonic_ns"),
                   depth_alignment="native_depth_not_registered_to_RGB",
                   source="USB RGB-D archive; no IMU, no flange readback")


def manifest_series(path):
    manifest=load(path)
    for f in manifest["frames"]:
        yield dict(f,rgb=path.parent/f["rgb"],source="saved manifest")


def evaluate_frame(spec, layout, dictionary):
    row=dict(id=spec["id"],group=spec.get("static_view_id"),source=spec.get("source"),
             synchronization=synchronization(spec),e=None,imu_to_ransac_table_deg=None,
             imu_to_marker_board_down_deg=None,depth_alignment=spec.get("depth_alignment"))
    try:
        path=spec["rgb"]
        img=cv2.imread(str(path),cv2.IMREAD_COLOR) if path.is_file() else None
        matrix,dist=camera_matrix(spec["intrinsics"])
        if img is not None and (img.shape[:2] != (spec["intrinsics"].get("height",img.shape[0]),
                                                   spec["intrinsics"].get("width",img.shape[1]))):
            raise ValueError("Image dimensions disagree with color intrinsics")
        found=detect(img,dictionary)
        row["e"]=estimate_e(found,layout,matrix,dist)
    except (ValueError,TypeError,KeyError,cv2.error) as exc:
        row["e"]=dict(ok=False,reason=str(exc))
    gravity,table=spec.get("gravity_camera"),spec.get("ransac_normal_camera")
    if gravity is not None:
        if table is not None:
            try:
                theta=angle(gravity,table)
                row["imu_to_ransac_table_deg"]=min(theta,180-theta)
            except (ValueError,TypeError):
                row["imu_reason"]="invalid saved gravity or table normal"
        if row["e"]["ok"]:
            # This is the board, not proof the board plane equals the workbench.
            try:
                R=np.asarray(row["e"]["board_from_camera"])[:3,:3]
                row["imu_to_marker_board_down_deg"]=angle(R@gravity,[0,0,-1.])
            except (ValueError,TypeError):
                row["imu_reason"]="invalid saved gravity"
    return row


def summarize(rows):
    valid=[np.asarray(r["e"]["board_from_camera"]) for r in rows if r["e"]["ok"]]
    if valid:
        p=np.asarray([t[:3,3] for t in valid])
        center=np.median(p,axis=0)
        position=dict(median_xyz_mm=center.tolist(),xyz_range_mm=np.ptp(p,axis=0).tolist(),
                      xyz_sample_sd_mm=np.std(p,axis=0,ddof=1).tolist() if len(p)>1 else None)
    else:
        position=None
    sync=[r["synchronization"] for r in rows]
    max_xyz=[float(np.linalg.norm(a[:3,3]-b[:3,3])) for a,b in combinations(valid,2)]
    max_rpy=[angular_pose(a,b) for a,b in combinations(valid,2)]
    return dict(frames=len(rows),marker_pose_valid=len(valid),
        rejected_reasons=dict(Counter(r["e"].get("reason","unknown") for r in rows if not r["e"]["ok"])),
        marker_rms_px=distribution([r["e"].get("rms_px") for r in rows if r["e"]["ok"]]),
        camera_origin_board=position,pairwise_camera_origin_distance_mm=distribution(max_xyz),
        pairwise_camera_rotation_distance_deg=distribution(max_rpy),
        imu_to_ransac_table_deg=distribution([r["imu_to_ransac_table_deg"] for r in rows]),
        imu_to_marker_board_down_deg=distribution([r["imu_to_marker_board_down_deg"] for r in rows]),
        incomparable_stream_clocks=sum(x["verified_comparable_rgb_minus_depth_ms"] is None for x in sync),
        abs_timestamp_delta_ms_comparable_clocks_only=distribution([
          abs(t["verified_comparable_rgb_minus_depth_ms"]) for t in sync
          if t["verified_comparable_rgb_minus_depth_ms"] is not None]),
        abs_raw_timestamp_delta_ms_same_domain_unverified=distribution([
          abs(t["raw_same_domain_rgb_minus_depth_ms"]) for t in sync
          if t["verified_comparable_rgb_minus_depth_ms"] is None and t["raw_same_domain_rgb_minus_depth_ms"] is not None]))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--manifest",type=Path)
    g.add_argument("--usb-capture",type=Path)
    p.add_argument("--board",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--group-all-static",action="store_true",
                   help="Use ONLY after confirming all samples were one unchanged static pose")
    a=p.parse_args(argv)
    if a.output.exists(): p.error("Use a new output file")
    data=manifest_series(a.manifest) if a.manifest else usb_series(a.usb_capture)
    board=load(a.board)
    layout=board_layout(board)
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    rows=[]; grouped=defaultdict(list)
    for spec in data:
        row=evaluate_frame(spec,layout,dictionary)
        label="explicit_single_static_view" if a.group_all_static else row["group"]
        if label is not None:
            grouped[str(label)].append(row)
        rows.append(row)
    report=dict(board_model=board,total_frames=len(rows),static_group_summaries={k:summarize(v) for k,v in grouped.items()},
        ungrouped_frames=sum(r["group"] is None for r in rows) if not a.group_all_static else 0,rows=rows,
        limitations=["Unspecified static groups are not silently treated as stationary.",
                     "Camera pose repeatability is marker-referenced spread, not absolute accuracy.",
                     "Pose-pair deltas reuse frames and are not independent trials.",
                     "Same timestamp-domain strings alone do not establish synchronization.",
                     "Native USB depth is unregistered; no table normal or IMU is inferred from it."])
    with a.output.open("x",encoding="utf-8") as out:
        json.dump(report,out,indent=2,allow_nan=False)
    print(json.dumps(dict(frames=len(rows),groups={k:dict(valid=v["marker_pose_valid"], frames=v["frames"])
                    for k,v in report["static_group_summaries"].items()})))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
