"""Summarize one guarded Dots A-B-A JSONL run; never opens a device."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def summarize(rows):
    result = next((r for r in reversed(rows) if r["kind"] == "result"), {})
    commands = {r["stage"]: r["leg"] for r in rows if r["kind"] == "command"}
    samples = [r for r in rows if r["kind"] == "telemetry"]
    observations = [r for r in rows if r["kind"] == "observation"]
    bystage = {k: [s for s in samples if s["stage"] == k] for k in commands}
    centers = {}
    for row in observations:
        if row.get("center_base_mm") is None:
            continue
        a = np.asarray(row["center_base_mm"], dtype=float)
        if a.shape != (3,) or not np.isfinite(a).all():
            continue
        centers[row["stage"]] = a
    full = result.get("status") == "collected" and set(centers) >= {"A0", "B0", "A1"}
    stage_out = []
    for stage, parts in bystage.items():
        if not parts:
            continue
        last = parts[-1]
        stage_out.append(dict(stage=stage, endpoint_xyz_error_mm=last["xyz_error_mm"],
                              endpoint_orientation_error_deg=last["orientation_error_deg"],
                              endpoint_actual_joints_deg=last["joints_deg"],
                              target_tip_mm=commands[stage]["target_tip_mm"],
                              measured_tip_mm=last["tip_mm"],
                              endpoint_moving=last["moving"],
                              endpoint_stop_reason=last["stop_reason"]))
    z = [float(s["tip_mm"][2]) for s in samples]
    preflight = next((r for r in rows if r["kind"] == "preflight"), {})
    legs = preflight.get("legs", [])
    if len(legs) == 2:
        z.append(float(legs[1]["target_tip_mm"][2]))
    center_list = [centers[k] for k in ("A0", "B0", "A1")] if full else []
    xy = max(float(np.linalg.norm((u-v)[:2])) for u,v in combinations(center_list, 2)) if full else None
    center_z = float(np.ptp([v[2] for v in center_list])) if full else None
    fields = {
        "status": result.get("status", "missing_result"),
        "stop_reason": result.get("stop_reason"),
        "valid_three_pose_observation": bool(full),
        "max_observed_tip_z_range_mm": max(z)-min(z) if samples else None,
        "max_observed_abs_z_error_mm": max(abs(s["xyz_error_mm"][2]) for s in samples) if samples else None,
        "center_xy_pair_max_mm": xy, "center_z_range_mm": center_z,
        "center_thresholds_passed": bool(full and xy<=3.0 and center_z<=2.0),
        "A_return_tip_xyz_mm": next((s["endpoint_xyz_error_mm"] for s in stage_out if s["stage"]=="A1"), None)
                                if result.get("status")=="collected" else None,
        "A_return_center_xyz_mm": (centers["A1"]-centers["A0"]).tolist() if full else None,
        "floor_mm": preflight.get("effective_floor_mm"),
        "min_sampled_tip_z_mm": min(z) if samples else None,
        "stages": stage_out, "camera_observations": [
            {k:v for k,v in row.items() if k in {"stage","frames","center_camera_mm","center_base_mm","gravity_camera","target","frame_directory"}}
            for row in observations],
    }
    return fields


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    args=p.parse_args()
    with args.log.open(encoding="utf-8") as f:
        result=summarize([json.loads(line) for line in f if line.strip()])
    print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))


if __name__ == "__main__":
    main()
