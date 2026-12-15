"""Offline archived A/B/C paired comparison. Never connects to a camera or arm."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from camera_geometry import camera_to_base
from dots_pose_provenance_07 import flange_transform

METHODS = ("A_contour", "B_stud", "C_ransac")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def unit(v):
    v = np.asarray(v, float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-8:
        raise ValueError("invalid unit direction")
    return v / np.linalg.norm(v)


def yaw_in_gravity(axis, gravity):
    n = unit(gravity)
    ex = unit(np.array([1, 0, 0.]) - n*n[0])
    ey = np.cross(n, ex)
    return float(np.degrees(np.arctan2(axis @ ey, axis @ ex)))


def archived_a(frame, gravity):
    t = frame["target"]
    n = unit(gravity)
    c = np.asarray(t["camera_mm"])
    rays = np.asarray(t["edge_rays"])
    p = rays * ((n @ c) / (rays @ n))[:, None]
    yaw = yaw_in_gravity(p[1]-p[0], n)
    return dict(center_camera_mm=c.tolist(), yaw_deg=yaw,
                dimensions_mm=sorted(t["measured_size_mm"]),
                time_kind="archived result parsing only; original A estimator time unavailable")


def normalized(result, intr, period):
    item = dict(result)
    center = np.asarray(item.get("center_camera_mm"), dtype=float)
    good = (center.shape == (3,) and np.isfinite(center).all() and center[2] > 0)
    uv = None
    if good and max((abs(c) for c in intr.get("coeffs", [0])), default=0) <= 1e-7:
        u = intr["ppx"] + intr["fx"]*center[0]/center[2]
        v = intr["ppy"] + intr["fy"]*center[1]/center[2]
        if np.isfinite([u, v]).all() and 0 <= u < intr["width"] and 0 <= v < intr["height"]:
            uv = [float(u), float(v)]
    item["valid_reprojection"] = uv is not None
    item["reprojected_uv"] = uv
    if not good:
        item["center_camera_mm"] = None
    yaw = item.get("yaw_deg")
    item["yaw_deg"] = float(yaw % period) if yaw is not None and np.isfinite(yaw) else None
    return item


def fail(reason):
    return dict(ok=False, reason=reason, valid_reprojection=False)


def analyze(frame, rgbpath, depthpath, gravity, kind, b_estimator, c_estimator):
    t, intr = frame.get("target"), frame.get("intrinsics", {})
    if t is None or not t.get("contour"):
        return {m: fail("no_saved_baseline_contour") for m in METHODS}
    if gravity is None:
        return {m: fail("no_saved_gravity") for m in METHODS}
    period = 180 if kind == "2x4" else 90
    results = {}
    try:
        a = archived_a(frame, gravity)
        results[METHODS[0]] = normalized(dict(ok=True, **a), intr, period)
    except (ValueError, TypeError, KeyError, IndexError, FloatingPointError) as exc:
        results[METHODS[0]] = fail(str(exc))
    results[METHODS[0]]["elapsed_ms"] = None  # parsing is not A estimation throughput
    rgb = cv2.imread(str(rgbpath), cv2.IMREAD_COLOR) if rgbpath.is_file() else None
    raw_depth = cv2.imread(str(depthpath), cv2.IMREAD_UNCHANGED) if depthpath.is_file() else None
    started = perf_counter()
    try:
        if rgb is None:
            b = fail("missing_rgb")
        else:
            r = b_estimator(frame, rgb, gravity, forced_cols=4 if kind == "2x4" else 2)
            b = dict(ok=r["status"] == "accepted", reason=r["status"],
                     center_camera_mm=r.get("B_center_camera_mm_on_shared_plane"),
                     yaw_deg=r.get("orientation_deg") if r["status"] == "accepted" else None,
                     dimensions_mm=None, supported=r.get("supported"), expected=r.get("expected"))
        results[METHODS[1]] = normalized(b, intr, period)
    except (ValueError, TypeError, KeyError, IndexError, cv2.error, ZeroDivisionError) as exc:
        results[METHODS[1]] = fail(str(exc))
    results[METHODS[1]]["elapsed_ms"] = (perf_counter()-started)*1000 if rgb is not None else None
    started = perf_counter()
    c_attempted = False
    try:
        scale = frame.get("depth_units_m")
        if (raw_depth is None or raw_depth.ndim != 2 or scale is None or
                not np.isfinite(scale) or scale <= 0):
            c = fail("missing_depth_or_metric_scale")
        elif max((abs(v) for v in intr.get("coeffs", [0])), default=0) > 1e-7:
            c = fail("nonzero_distortion_not_replayed")
        else:
            c_attempted = True
            c = c_estimator(raw_depth.astype(float)*(scale*1000), intr,
                            t["contour"], kind, gravity_camera=gravity)
            if c.get("long_axis_camera") is not None:
                c["yaw_deg"] = yaw_in_gravity(unit(c["long_axis_camera"]), gravity)
        results[METHODS[2]] = normalized(c, intr, period)
    except (ValueError, TypeError, KeyError, IndexError, cv2.error, ZeroDivisionError) as exc:
        results[METHODS[2]] = fail(str(exc))
    results[METHODS[2]]["elapsed_ms"] = (perf_counter()-started)*1000 if c_attempted else None
    return results


def read_poses(dataset):
    poses = []
    record = read(dataset/"observations.json")
    mount = record.get("initial_mount")
    if mount is None and (dataset/"B_stopped_readback.json").is_file():
        # A0 stored base_mm was independently reproduced with this fixed config in #07.
        from config import CAMERA_TO_FLANGE
        mount = CAMERA_TO_FLANGE
    for p in record["samples"]:
        if p.get("directory"):
            poses.append(dict(p, diagnostic_only=False, comparison_mount=mount,
                              agv_stationarity_verified=record.get("agv_stationarity_independently_verified") is True))
    stopped = dataset/"B_stopped_readback.json"
    if stopped.is_file():
        b = read(stopped)
        poses.append(dict(b, directory="B_stopped_diagnostic", diagnostic_only=True,
                          status="diagnostic_only_invalid_motion", comparison_mount=mount,
                          agv_stationarity_verified=False))
    return poses


def median(values):
    return float(np.median(values)) if values else None


def angle_delta(a, b, period):
    return float((b-a+period/2) % period-period/2)


def paired(rows, method_left, method_right, period):
    common, frame_ids = [], []
    for row in rows:
        a, b = [row["estimates"][method] for method in (method_left, method_right)]
        if all(x.get("ok") and x.get("valid_reprojection") for x in (a, b)):
            common.append((a,b))
            frame_ids.append(row["frame"])
    if not common:
        return {"n": 0}
    x = np.asarray([a["center_camera_mm"] for a,b in common])
    y = np.asarray([b["center_camera_mm"] for a,b in common])
    a_med, b_med = np.median(x,axis=0), np.median(y,axis=0)
    yaw = [angle_delta(a["yaw_deg"], b["yaw_deg"], period) for a,b in common
           if a.get("yaw_deg") is not None and b.get("yaw_deg") is not None]
    sizes = [np.asarray(b["dimensions_mm"])-a["dimensions_mm"] for a,b in common
             if a.get("dimensions_mm") is not None and b.get("dimensions_mm") is not None]
    return dict(n=len(common), frame_ids=frame_ids, left_xyz_median=a_med.tolist(), right_xyz_median=b_med.tolist(),
                median_paired_delta_xyz_mm=np.median(y-x,axis=0).tolist(),
                median_paired_distance_mm=median(list(np.linalg.norm(y-x,axis=1))),
                median_abs_wrapped_yaw_difference_deg=median([abs(i) for i in yaw]),
                median_signed_size_difference_mm=np.median(sizes,axis=0).tolist() if sizes else None)


def mean_yaw(values, period):
    if not values:
        return None
    angles=np.asarray(values)*2*np.pi/period
    z=np.mean(np.exp(1j*angles))
    return float(np.angle(z)*period/(2*np.pi)%period) if abs(z)>1.e-6 else None


def summarize(rows, kind):
    period = 180 if kind == "2x4" else 90
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["pose"], row["pose_status"], row["diagnostic_only"])].append(row)
    poses = []
    for (dataset, pose, status, diagnostic), grp in groups.items():
        report = dict(dataset=dataset, pose=pose, status=status, diagnostic_only=diagnostic,
                      n_saved_frames=sum(r["frame"] is not None for r in grp), methods={}, pairs={},
                      agv_stationarity_independently_verified=grp[0].get("agv_stationarity_independently_verified",False))
        for m in METHODS:
            results = [row["estimates"][m] for row in grp if row["frame"] is not None]
            accepted = [r for r in results if r.get("ok") and r.get("valid_reprojection")]
            sizes=[r["dimensions_mm"] for r in accepted if r.get("dimensions_mm") is not None]
            yaw=[r["yaw_deg"] for r in accepted if r.get("yaw_deg") is not None]
            report["methods"][m] = dict(dimensions_median_mm=np.median(sizes,axis=0).tolist() if sizes else None,
                yaw_circular_mean_deg=mean_yaw(yaw,period), success=sum(bool(r.get("ok")) for r in results),
                valid_reprojection=len(accepted), denominator=len(results),
                xyz_median_mm=np.median([r["center_camera_mm"] for r in accepted],axis=0).tolist() if accepted else None,
                median_ms=median([r["elapsed_ms"] for r in results if r.get("elapsed_ms") is not None]),
                failure_reasons=dict(Counter(r.get("reason") or "invalid_reproject" for r in results
                                             if not r.get("ok") or not r.get("valid_reprojection"))))
        for a,b in combinations(METHODS,2):
            report["pairs"][a+"__"+b] = paired(grp,a,b,period)
        poses.append(report)
    return poses


def plot(poses, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3,1,figsize=(13,10))
    tags = [p["pose"] + ("*" if p["diagnostic_only"] else "") for p in poses]
    x = np.arange(len(poses)); w=.24
    for k,m in enumerate(METHODS):
        axes[0].bar(x+(k-1)*w,[p["methods"][m]["valid_reprojection"] for p in poses],w,label=m)
        axes[2].plot(x,[p["methods"][m]["median_ms"] for p in poses],".-",label=m)
    for a,b in combinations(METHODS,2):
        k=a+"__"+b
        axes[1].plot(x,[p["pairs"][k].get("median_paired_distance_mm") for p in poses],".-",label=k)
    for ax,ylabel in zip(axes,["Valid reprojected frame count", "Paired center difference [mm]", "Offline method median [ms]"]):
        ax.set_ylabel(ylabel); ax.set_xticks(x); ax.set_xticklabels(tags,rotation=35,ha="right")
        ax.grid(axis="y",alpha=.25); ax.legend()
    fig.suptitle("Archived methods agreement, not absolute accuracy (* invalid motion diagnostic)")
    fig.tight_layout()
    fig.savefig(output,dpi=145)
    plt.close(fig)


def matched_cross_pair_summaries(cross):
    groups=defaultdict(dict)
    for r in cross:
        if not r["diagnostic_only"] and r.get("reproject_a_into_b") is not None:
            groups[(r["dataset"],r["from_pose"],r["to_pose"])][r["method"]]=r
    out=[]
    for dataset in sorted({p[0] for p in groups}):
        for a,b in combinations(METHODS,2):
            pair_keys=[p for p,v in groups.items() if p[0]==dataset and a in v and b in v]
            values={}
            for m in (a,b):
                rr=[groups[p][m] for p in pair_keys]
                values[m]={"center_delta_norm_median_mm":median([r["center_delta_norm_mm"] for r in rr]),
                    "reprojection_residual_median_px":median([r["reproject_a_into_b"]["pixel_residual_norm"] for r in rr])}
            out.append(dict(dataset=dataset,methods=[a,b],n=len(pair_keys),stats=values))
    return out


def plot_cross(poses, cross, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,2,figsize=(13,9))
    tags=[p["pose"] + ("*" if p["diagnostic_only"] else "") for p in poses]
    x=np.arange(len(poses))
    for m in METHODS:
        dim=[p["methods"][m]["dimensions_median_mm"] for p in poses]
        for index,label in enumerate(("short","long")):
            axes[0,0].plot(x,[d[index] if d is not None else None for d in dim],".-",label=f"{m} {label}")
        yaw=[p["methods"][m]["yaw_circular_mean_deg"] for p in poses]
        axes[0,1].scatter(x,[np.nan if i is None else i for i in yaw],label=m,s=16)
        compared=[v for v in cross if v["method"]==m and not v["diagnostic_only"]]
        pix=[x["reproject_a_into_b"]["pixel_residual_norm"] for x in compared if x["reproject_a_into_b"]]
        for ax,vals in ((axes[1,0],[v["center_delta_norm_mm"] for v in compared]),(axes[1,1],pix)):
            if vals:
                s=np.sort(vals)
                ax.step(s,np.arange(1,len(s)+1)/len(s),where="post",label=f"{m} n={len(s)}")
    axes[0,0].set_ylabel("Outer dimension [mm]")
    axes[0,1].set_ylabel("Pose orientation [deg in camera basis; symmetry]")
    for ax in axes[0]:
        ax.set_xticks(x); ax.set_xticklabels(tags,rotation=35,ha="right")
    axes[1,0].set_xlabel("Cross-pose center delta [mm]")
    axes[1,1].set_xlabel("Cross-pose reprojection residual [px]")
    for ax in axes[1]:
        ax.set_ylabel("Fraction of compared pose pairs (not independent)")
    for ax in axes.flat:
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    fig.suptitle("Archived geometry disagreement, not absolute accuracy")
    fig.tight_layout(); fig.savefig(output,dpi=145); plt.close(fig)


def markdown(poses, cross, matched, rows):
    lines = ["# Archived A/B/C offline comparison",
             "", "Same-frame agreement, not absolute accuracy. Coordinates are camera optical XYZ in mm.",
             "A reads archived contours/estimates; A's original computation time is unavailable. B/C times exclude disk reads but include method-side conversion/wrapping. B uses A's plane/ROI; C shares the archived ROI. Neither is an independent end-to-end detector in this comparison.",
             "B fixed stud pitch is not independently measured outer dimensions. C/A sizes are short, long. A/B yaw right axis is camera +X projected on the plane perpendicular to gravity; compare C in that convention where axis is available.",
             "B_stopped_diagnostic is excluded from any valid-motion conclusions. The archived 14-view run did not independently verify AGV stationarity; no motion or absolute-position claims are made. Reprojection means finite positive depth and inside image, not verified pixel or ground truth correspondence. Non-reprojecting estimates are excluded from pairwise numbers.",
             "", "| Pose | Frames | A/B/C successful valid | AB / AC / BC common n and median distance in mm |",
             "|---|---:|---:|---|"]
    for p in poses:
        counts="/".join(str(p["methods"][m]["valid_reprojection"]) for m in METHODS)
        pairs=[]
        for val in p["pairs"].values():
            pairs.append(f'{val["n"]}, {val["median_paired_distance_mm"]:.2f}' if val["n"] else "0, N/A")
        lines.append(f'| {p["dataset"]}/{p["pose"]} ({p["status"]}) | {p["n_saved_frames"]} | {counts} | '+ " / ".join(pairs)+" |")
    lines += ["", "## Method counts and matched samples (excluding stopped B)", ""]
    for dataset in sorted({p["dataset"] for p in poses}):
        group = [p for p in poses if p["dataset"] == dataset and not p["diagnostic_only"]]
        lines.append(f"### {dataset}")
        for m in METHODS:
            v = [p["methods"][m] for p in group]
            fields = [sum(x[k] for x in v) for k in ("success","valid_reprojection","denominator")]
            lines.append(f"- {m}: {fields[0]} estimator successes, {fields[1]} successful projections / {fields[2]} saved frames.")
        for a,b in combinations(METHODS,2):
            counts = [p["pairs"][a+"__"+b]["n"] for p in group]
            poses_with_overlap = sum(n>0 for n in counts)
            lines.append(f"- {a} vs {b}: {sum(counts)} matched frames, {poses_with_overlap}/{len(group)} poses with overlap."
                         + (" Sparse overlap; do not rank these methods." if poses_with_overlap <= 1 else ""))
    lines += ["", "## Cross-pose projections (not ground truth)", ""]
    for dataset in sorted({p["dataset"] for p in poses}):
        for m in METHODS:
            for diag in (False, True):
                items=[v for v in cross if v["dataset"]==dataset and v["method"]==m and v["diagnostic_only"]==diag]
                pix=[v["reproject_a_into_b"]["pixel_residual_norm"] for v in items if v["reproject_a_into_b"] is not None]
                mm=median([v["center_delta_norm_mm"] for v in items])
                lines.append(f"- {dataset} {m}, diagnostic={diag}: n={len(items)} pose pairs, median 3D delta {mm}, median A-to-B reprojection {median(pix)} px ({len(pix)} valid pairs).")
    lines += ["", "## Exactly matched cross-pose subset (same pairs; excludes stopped B)", ""]
    for r in matched:
        stats=[]
        for m,v in r["stats"].items():
            mm,px=v["center_delta_norm_median_mm"],v["reprojection_residual_median_px"]
            stats.append(f"{m}: {mm:.3f} mm, {px:.3f} px" if mm is not None else f"{m}: N/A")
        lines.append(f'- {r["dataset"]}: {r["n"]} common pairs; ' + "; ".join(stats))
    lines += ["", "## Successful valid-output timings (excludes disk input and diagnostic B)", ""]
    for dataset in sorted({p["dataset"] for p in poses}):
        for m in METHODS:
            eligible=[t for row in rows if row["dataset"]==dataset and not row["diagnostic_only"]
                      for t in [row["estimates"][m]]
                      if t.get("ok") and t.get("valid_reprojection") and t.get("elapsed_ms") is not None]
            value=median([t["elapsed_ms"] for t in eligible])
            lines.append(f"- {dataset}, {m}: " + (f"{value:.2f} ms (n={len(eligible)})" if value is not None else "N/A"))
    return "\n".join(lines)+"\n"


def reprojection(estimate, camera_from_base, camera_pos_base, intr):
    predicted = (camera_from_base @ np.r_[camera_pos_base, 1.])[:3]
    model = normalized(dict(center_camera_mm=predicted), intr, 180)
    observed = normalized(dict(center_camera_mm=estimate), intr, 180)
    if not (model["valid_reprojection"] and observed["valid_reprojection"]):
        return None
    residual = np.asarray(model["reprojected_uv"]) - observed["reprojected_uv"]
    return dict(projected_uv=model["reprojected_uv"], observed_uv=observed["reprojected_uv"],
                pixel_residual_uv=residual.tolist(), pixel_residual_norm=float(np.linalg.norm(residual)))


def cross_pose(poses, rows):
    """Within each dataset, project estimated 3D centers across saved measured poses."""
    info={}
    for r in rows:
        key=r["dataset"],r["pose"]
        if r.get("camera_to_base") is not None and r.get("intrinsics"):
            v=info.setdefault(key,dict(T=r["camera_to_base"],intr=r["intrinsics"],
                                       constant_intrinsics=True))
            if r["intrinsics"] != v["intr"]:
                v["constant_intrinsics"]=False
    reports=[]
    for p,q in combinations(poses,2):
        if p["dataset"] != q["dataset"]:
            continue
        a,b=[info.get((x["dataset"],x["pose"])) for x in (p,q)]
        if a is None or b is None:
            continue
        Ta,Tb=np.asarray(a["T"]),np.asarray(b["T"])
        for m in METHODS:
            ma,mb=[x["methods"][m]["xyz_median_mm"] for x in (p,q)]
            if ma is None or mb is None:
                continue
            pa,pb=(Ta@np.r_[ma,1.])[:3],(Tb@np.r_[mb,1.])[:3]
            diff=pb-pa
            reports.append(dict(method=m,dataset=p["dataset"],from_pose=p["pose"],to_pose=q["pose"],
                diagnostic_only=p["diagnostic_only"] or q["diagnostic_only"],
                agv_stationarity_independently_verified=(p["agv_stationarity_independently_verified"] and
                                                         q["agv_stationarity_independently_verified"]),
                center_a_base_mm=pa.tolist(),center_b_base_mm=pb.tolist(),
                center_delta_base_mm=diff.tolist(),center_delta_norm_mm=float(np.linalg.norm(diff)),
                reproject_a_into_b=reprojection(mb,np.linalg.inv(Tb),pa,b["intr"]) if b["constant_intrinsics"] else None,
                reproject_b_into_a=reprojection(ma,np.linalg.inv(Ta),pb,a["intr"]) if a["constant_intrinsics"] else None))
    return reports


def collect(dataset, kind, b, c):
    rows=[]
    for pose in read_poses(dataset):
        path=dataset/pose["directory"]
        T=None
        if pose.get("comparison_mount") is not None:
            flange=pose.get("flange_to_base")
            if flange is None and pose.get("flange") is not None:
                flange=flange_transform(pose["flange"])
            if flange is not None:
                T=camera_to_base(flange,pose["comparison_mount"]).tolist()
        base=dict(dataset=dataset.name,pose=path.name,pose_status=pose.get("status"),
                  diagnostic_only=pose["diagnostic_only"],camera_to_base=T,
                  agv_stationarity_independently_verified=pose["agv_stationarity_verified"])
        files=sorted(path.glob("frame_*.json"))
        if not files:
            rows.append(dict(base,frame=None,estimates={m:fail("no_saved_frames") for m in METHODS}))
        for p in files:
            frame=read(p)
            attrs=analyze(frame, p.with_name(p.stem+"_rgb.png"), p.with_name(p.stem+"_depth.png"),
                          pose.get("gravity_camera"),kind,b,c)
            rows.append(dict(base,frame=p.stem,estimates=attrs,intrinsics=frame.get("intrinsics"),
                             timestamps_ms=[frame.get("color_timestamp_ms"),frame.get("depth_timestamp_ms")]))
    return rows


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets",type=Path,nargs="+")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--brick",choices=["2x4","2x2"],required=True)
    args=p.parse_args(argv)
    from offline_stud_compare_03 import analyze as b
    from top_only_ransac import estimate_top_only as c
    rows=[]
    for dataset in args.datasets:
        rows.extend(collect(dataset,args.brick,b,c))
    poses=summarize(rows,args.brick)
    cross=cross_pose(poses,rows)
    matched=matched_cross_pair_summaries(cross)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"comparison.json").write_text(json.dumps(dict(rows=rows,poses=poses,cross_pose=cross,matched_cross_pose=matched),ensure_ascii=False,
        indent=2,allow_nan=False,default=lambda v: v.tolist() if hasattr(v,"tolist") else str(v)),encoding="utf-8")
    (args.output/"SUMMARY.md").write_text(markdown(poses,cross,matched,rows),encoding="utf-8")
    plot(poses,args.output/"comparison.png")
    plot_cross(poses,cross,args.output/"cross_pose_geometry.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
