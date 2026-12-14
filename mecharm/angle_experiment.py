"""Constant-range angle experiments: Windows RGB-D/arm + ROS 2 Docker AGV.

No movement without `run --execute` or `agv-test --execute`. `geometry`,
`reference` and `preflight` are read-only with respect to the robots.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import uuid

import numpy as np

import config
from angle_geometry import base_transform, body_displacement, camera_orbit, orbit_offset, transport_pose


REPO = Path(__file__).resolve().parents[1]
COLLISION_INHIBIT = REPO/"ROS2/.angle-runtime/collision_inhibit.json"
CURRENT_SETUP = REPO/"ROS2/.angle-runtime/current_setup.json"


class AgvMotionError(RuntimeError):
    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__("myAGV stopped: " + str(receipt.get("error", receipt.get("stop_error", "unknown error"))))


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, default=serializable, ensure_ascii=False,
                                   indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class DockerAgv:
    def __init__(self, args, run_id):
        self.args = args
        self.origin = "/tmp/lego-angle/" + run_id + "/origin.json"

    def docker_exec(self, *command):
        cmd = ["docker", "exec", "-e", "RMW_IMPLEMENTATION=" +
               getattr(self.args, "ros_rmw", "rmw_fastrtps_cpp")]
        cyclone_uri = getattr(self.args, "cyclonedds_uri", None)
        if cyclone_uri:
            cmd.extend(["-e", "CYCLONEDDS_URI=" + cyclone_uri])
        return cmd + [self.args.container, *command]

    def call(self, command, x=0., y=0.):
        # No shell interpolation of user-supplied values. Source only fixed paths.
        script = ('source /opt/ros/galactic/setup.bash; '
                  'if [ -f /root/colcon_ws/install/setup.bash ]; then '
                  'source /root/colcon_ws/install/setup.bash; fi; '
                  'exec python3 "$@"')
        cmd = self.docker_exec("bash", "-lc", script, "angle-agv",
               self.args.docker_repo + "/ROS2/agv_distance.py", command,
               "--origin", self.origin, "--x-m", str(x), "--y-m", str(y),
               "--speed", str(self.args.agv_speed),
               "--tolerance", str(getattr(self.args, "agv_tolerance_mm", 5.)/1000.),
               "--heading-tolerance-deg", str(getattr(self.args, "agv_heading_tolerance_deg", 5.)),
               "--cross-track-tolerance", str(getattr(self.args,"agv_cross_track_mm",20.)/1000.))
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, encoding="utf-8", errors="replace")
        try:
            stdout, stderr = process.communicate(timeout=660 if command=="move" else 45)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            # Killing docker exec alone need not kill the controller in the container.
            subprocess.run(self.docker_exec("python3",
                            self.args.docker_repo + "/ROS2/agv_distance.py", "cancel",
                            "--origin", self.origin), timeout=8, check=False)
            process.kill()
            process.communicate()
            raise
        lines = [line[len("AGV_RESULT "):] for line in stdout.splitlines()
                 if line.startswith("AGV_RESULT ")]
        if not lines:
            raise RuntimeError("Docker ROS controller failed: " + (stderr or stdout)[-2000:])
        result = json.loads(lines[-1])
        if not result.get("ok") or process.returncode:
            raise AgvMotionError(result)
        return result


def hardware():
    from arm_controller import ArmController, rotation_from_rpy, rpy_from_rotation
    from camera_controller import CameraController
    from lego_hover import GravitySensor, stable_pose
    return ArmController, rotation_from_rpy, rpy_from_rotation, CameraController, GravitySensor, stable_pose


def flange_pose(camera_pose, mount, rpy_from_rotation):
    flange = camera_pose @ np.linalg.inv(mount)
    return np.r_[flange[:3, 3], rpy_from_rotation(flange[:3, :3])]


def pose_matrix(pose, rotation_from_rpy):
    result = np.eye(4)
    result[:3, :3] = rotation_from_rpy(pose[3:])
    result[:3, 3] = pose[:3]
    return result


class FrameRecorder:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.count, self.last = 0, None
        self.imu_failures = []

    def on_imu_failure(self,attempt,error):
        self.imu_failures.append(dict(attempt=attempt,error=error))
        write_json(self.directory/'imu_checks.json',self.imu_failures)

    def on_geometry(self,pose,target,gravity,transform):
        from camera_geometry import MODEL
        write_json(self.directory/'survey_geometry.json',dict(model=MODEL,flange_pose=pose,
            gravity_camera=gravity,camera_to_base=transform,combined_target=asdict(target)))

    def on_profile(self, profile):
        import pyrealsense2 as rs
        device = profile.get_device()
        metadata = dict(device={}, sensors=[], streams=[])
        for info in (rs.camera_info.name, rs.camera_info.serial_number,
                     rs.camera_info.firmware_version, rs.camera_info.usb_type_descriptor):
            if device.supports(info):
                metadata["device"][str(info)] = device.get_info(info)
        for sensor in device.query_sensors():
            options = {}
            for option in sensor.get_supported_options():
                try:
                    value = sensor.get_option(option)
                    if math.isfinite(value):
                        options[str(option)] = value
                except RuntimeError:
                    pass
            metadata["sensors"].append(dict(options=options))
        for stream in profile.get_streams():
            metadata["streams"].append(str(stream))
        color = profile.get_stream(rs.stream.color)
        depth = profile.get_stream(rs.stream.depth)
        extrinsics = depth.get_extrinsics_to(color)
        metadata["depth_to_color"] = dict(rotation=extrinsics.rotation, translation_m=extrinsics.translation)
        write_json(self.directory / "camera_profile.json", metadata)

    def __call__(self, color, depth, target, error):
        import cv2
        import pyrealsense2 as rs
        self.count += 1
        stem = "frame_%04d" % self.count
        image = np.asanyarray(color.get_data())
        if not cv2.imwrite(str(self.directory / (stem + "_rgb.png")), image):
            raise OSError("Could not save RGB frame")
        if not cv2.imwrite(str(self.directory / (stem + "_depth.png")), np.asanyarray(depth.get_data())):
            raise OSError("Could not save depth frame")
        intr = depth.profile.as_video_stream_profile().get_intrinsics()
        data = dict(frame=stem, color_timestamp_ms=color.get_timestamp(),
                    depth_timestamp_ms=depth.get_timestamp(), depth_units_m=depth.get_units(),
                    intrinsics=dict(width=intr.width, height=intr.height, fx=intr.fx, fy=intr.fy,
                                    ppx=intr.ppx, ppy=intr.ppy, model=str(intr.model), coeffs=intr.coeffs),
                    error=error, target=None if target is None else asdict(target))
        data["frame_metadata"] = {}
        for name in ("actual_exposure", "gain_level", "auto_exposure", "white_balance", "frame_counter"):
            option = getattr(rs.frame_metadata_value, name, None)
            if option is not None and color.supports_frame_metadata(option):
                data["frame_metadata"][name] = color.get_frame_metadata(option)
        write_json(self.directory / (stem + ".json"), data)
        self.last = data


def edge_measurement(image, color):
    """Visible colour outline's screen-upper rectangle edge, not a 3D top plane.

    Uses colour only: the object may be closer than the depth camera's range.
    Full outline touching the image border is rejected. Occlusion still needs
    review of the saved overlay; this is not an independent centre truth.
    """
    import cv2
    from camera_controller import HSV_RANGES
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros(image.shape[:2], np.uint8)
    for low, high in HSV_RANGES[color]:
        mask |= cv2.inRange(hsv, low, high)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No visible LEGO colour contour in the grasp image")
    contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    if cv2.contourArea(contour) < 200 or min(x, y, image.shape[1]-x-w, image.shape[0]-y-h) < 3:
        raise ValueError("Grasp outline is too small or clipped by the image border")
    rectangle = cv2.minAreaRect(contour)
    corners = cv2.boxPoints(rectangle)
    pairs = [(corners[i], corners[(i+1) % 4]) for i in range(4)]
    a, b = min(pairs, key=lambda pair: float((pair[0][1]+pair[1][1])/2))
    if a[0] > b[0]:
        a, b = b, a
    angle = math.degrees(math.atan2(float(b[1]-a[1]), float(b[0]-a[0])))
    centre = (a+b)/2
    cv2.polylines(image, [np.rint(corners).astype(np.int32)], True, (0, 255, 0), 2)
    cv2.line(image, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), (0, 0, 255), 3)
    cv2.circle(image, tuple(np.rint(centre).astype(int)), 4, (255, 0, 0), -1)
    return dict(midpoint_px=centre.tolist(), edge_angle_deg=angle,
                edge_length_px=float(np.linalg.norm(b-a)),
                short_px=float(min(rectangle[1])), long_px=float(max(rectangle[1])),
                contour_area_px2=float(cv2.contourArea(contour)),
                edge_definition="screen_upper_edge_of_visible_colour_min_area_rectangle",
                requires_visual_review=True)


def capture_grasp(args, directory):
    import cv2
    import pyrealsense2 as rs
    pipeline, streams = rs.pipeline(), rs.config()
    streams.enable_stream(rs.stream.color, config.IMAGE_WIDTH, config.IMAGE_HEIGHT, rs.format.bgr8, 30)
    pipeline.start(streams)
    try:
        frames = None
        for _ in range(12):
            frames = pipeline.wait_for_frames(5000)
        image = np.asanyarray(frames.get_color_frame().get_data()).copy()
        if not cv2.imwrite(str(directory / "grasp_rgb.png"), image):
            raise OSError("Could not save grasp image")
        result = edge_measurement(image, args.color)
        if not cv2.imwrite(str(directory / "grasp_overlay.png"), image):
            raise OSError("Could not save grasp overlay")
        return result
    finally:
        pipeline.stop()


def aggregate(directory):
    """Keep failures in denominators; a baseline is never silently selected."""
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(directory)
    baseline_path = directory / "baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None
    rows = []
    for path in sorted(directory.glob("trial_*/result.json")):
        trial = json.loads(path.read_text(encoding="utf-8"))
        row = dict(trial=trial["trial"], angle_deg=trial["angle_deg"], status=trial["status"],
                   elapsed_s=trial.get("elapsed_s"), dx_px=None, dy_px=None, error_px=None,
                   short_mm=None, long_mm=None, measured_angle_deg=trial.get("measured_angle_deg"),
                   measured_range_mm=trial.get("measured_range_mm"), edge_angle_delta_deg=None,
                   edge_length_px=None, short_px=None, long_px=None, tip_target_error_mm=None)
        measurement = trial.get("grasp_image")
        if baseline and measurement:
            dx, dy = np.asarray(measurement["midpoint_px"])-baseline["midpoint_px"]
            row.update(dx_px=float(dx), dy_px=float(dy), error_px=float(math.hypot(dx, dy)))
            delta = measurement["edge_angle_deg"]-baseline["edge_angle_deg"]
            row["edge_angle_delta_deg"] = (delta+90.) % 180. - 90.
        if measurement:
            for key in ("edge_length_px", "short_px", "long_px"):
                row[key] = measurement[key]
        if trial.get("grasp_motion", {}).get("target_error_mm"):
            row["tip_target_error_mm"] = float(np.linalg.norm(trial["grasp_motion"]["target_error_mm"]))
        target = (trial.get("survey_last_frame") or {}).get("target") or {}
        if target.get("measured_size_mm"):
            row["short_mm"], row["long_mm"] = target["measured_size_mm"]
        rows.append(row)
    columns = ["trial", "angle_deg", "status", "elapsed_s", "dx_px", "dy_px", "error_px", "short_mm", "long_mm",
               "measured_angle_deg", "measured_range_mm", "edge_angle_delta_deg", "edge_length_px", "short_px", "long_px",
               "tip_target_error_mm"]
    with (directory / "trials.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    angles = sorted({r["angle_deg"] for r in rows})
    summary = []
    for angle in angles:
        group = [r for r in rows if r["angle_deg"] == angle]
        entry = dict(angle_deg=angle, attempts=len(group),
                     grasp_motion_completed=sum(r["status"] in ("grasped", "grasped_image_unmeasurable") for r in group),
                     image_measured=sum(r["status"] == "grasped" for r in group), statistics={})
        for key in columns[3:]:
            values = [r[key] for r in group if r[key] is not None]
            entry["statistics"][key] = dict(n=len(values), mean=float(np.mean(values)) if values else None,
                                             sd=float(np.std(values, ddof=1)) if len(values)>1 else None)
        summary.append(entry)
    write_json(directory / "summary.json", summary)
    figure, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, key, label in zip(axes.flat, ["dx_px", "dy_px", "error_px", "short_mm", "long_mm", "elapsed_s"],
                                ["Edge midpoint X shift (px)", "Edge midpoint Y shift (px)",
                                 "Edge midpoint displacement (px)", "Survey short side (mm)",
                                 "Survey long side (mm)", "Trial time, excluding manual reset (s)"]):
        for entry in summary:
            stat = entry["statistics"][key]
            if stat["n"]:
                axis.errorbar(entry["angle_deg"], stat["mean"], yerr=stat["sd"] or 0., fmt="o", capsize=4)
        axis.set(xlabel="Requested viewing angle (deg)", ylabel=label)
        axis.grid(alpha=.3)
    figure.suptitle("Mean and sample SD; image shifts require a manually accepted 0-deg baseline")
    figure.tight_layout()
    figure.savefig(directory / "summary.png", dpi=150)
    plt.close(figure)


def make_reference(args):
    from lego_hover import align_vectors
    Arm, rotation, rpy, Camera, Gravity, stable = hardware()
    from arm_controller import rigid_transform
    agv = DockerAgv(args, uuid.uuid4().hex)
    agv_state = agv.call("snapshot")
    with Arm("plan") as arm:
        arm.check_ready()
        pose = stable(arm)
        if arm.camera_to_flange is None:
            raise ValueError("Angle experiments require a wrist camera")
        mount = arm.camera_to_flange.copy()
        camera = Camera(args.color, args.shape)
        recorder = FrameRecorder(args.output / "reference_frames")
        with camera:
            recorder.on_profile(camera.pipeline.get_active_profile())
            with Gravity(camera.pipeline.get_active_profile()) as sensor:
                gravity = sensor.down_in_camera()
                target = camera.locate(on_frame=recorder)
        if np.linalg.norm(stable(arm)-pose) > .5:
            raise RuntimeError("Arm moved while acquiring the reference")
        actual_camera = arm.camera_at_pose(pose)
        target_point = actual_camera[:3, :3] @ target.camera_mm + actual_camera[:3, 3]
        zero = actual_camera.copy()
        zero[:3, :3] = align_vectors(actual_camera[:3, 2], np.array([0., 0., -1.])) @ actual_camera[:3, :3]
        zero[:3, 3] = target_point + np.array([0., 0., args.distance_mm])
        zero_pose = flange_pose(zero, mount, rpy)
        arm.solve(zero_pose, np.asarray(arm.client.get_angles()), "0-degree reference camera pose")
        from camera_geometry import MODEL
        reference = dict(camera_model=MODEL,distance_mm=args.distance_mm, zero_camera=zero, mount=mount,
                         zero_flange_pose=zero_pose, setup_pose=pose, setup_target_camera_mm=target.camera_mm,
                         setup_gravity=gravity, color=args.color, shape=args.shape,
                         agv_origin=agv_state["origin"], agv_origin_file=agv.origin,
                         note="Setup target aims the orbit only; trial grasp targets come from the angled survey.")
        if CURRENT_SETUP.exists():
            reference["setup_id"] = json.loads(CURRENT_SETUP.read_text(encoding="utf-8"))["setup_id"]
        after_agv = agv.call("inspect")
        change = base_transform(agv_state["origin"], after_agv["current"], 0., [0., 0., 0.])
        if np.linalg.norm(change[:3, 3]) > 1. or abs(after_agv["current"]["yaw"]-agv_state["origin"]["yaw"]) > math.radians(.1):
            raise RuntimeError("AGV moved while registering the reference")
        write_json(args.reference, reference)
        print("Reference saved without moving robots:", args.reference, flush=True)


def read_reference(args):
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if CURRENT_SETUP.exists():
        setup = json.loads(CURRENT_SETUP.read_text(encoding="utf-8"))
        if reference.get("setup_id") != setup["setup_id"]:
            raise ValueError("Reference belongs to an old setup; register a new reference at the user-declared initial position")
    from camera_geometry import MODEL,load_mount
    if reference.get('camera_model')!=MODEL:
        raise ValueError('Reference uses the old mixed camera geometry; acquire a new reference')
    active_mount=load_mount(config.CAMERA_TO_FLANGE,getattr(config,'CAMERA_TO_FLANGE_CALIBRATION_FILE',None))
    if not np.allclose(reference['mount'],active_mount,atol=1e-7):
        raise ValueError('Camera calibration changed; acquire a new reference')
    if (not math.isclose(reference["distance_mm"], args.distance_mm)
            or reference["color"] != args.color or reference["shape"] != args.shape):
        raise ValueError("Reference distance, colour or shape differs from this run")
    for key in ("zero_camera", "mount"):
        matrix = np.asarray(reference[key], dtype=float)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("Invalid reference matrix: " + key)
        if not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4):
            raise ValueError("Invalid reference rotation: " + key)
    return reference


def check_camera_available():
    import pyrealsense2 as rs
    pipeline, streams = rs.pipeline(), rs.config()
    streams.enable_stream(rs.stream.color, config.IMAGE_WIDTH, config.IMAGE_HEIGHT, rs.format.bgr8, 30)
    streams.enable_stream(rs.stream.depth, config.IMAGE_WIDTH, config.IMAGE_HEIGHT, rs.format.z16, 30)
    profile = pipeline.start(streams)
    try:
        frames = pipeline.wait_for_frames(10000)
        if not frames.get_color_frame() or not frames.get_depth_frame():
            raise RuntimeError("RGB and depth did not both arrive")
        return dict(name=profile.get_device().get_info(rs.camera_info.name),
                    serial=profile.get_device().get_info(rs.camera_info.serial_number))
    finally:
        pipeline.stop()


def preflight(args):
    report = dict(camera=None, agv=None, arm=None, errors=[])
    try:
        report["camera"] = check_camera_available()
    except Exception as exc:
        report["errors"].append("Camera: " + str(exc))
    try:
        report["agv"] = DockerAgv(args, uuid.uuid4().hex).call("snapshot")
        if report["agv"].get("motion_inhibited") and any(abs(a) > 1e-9 for a in args.angles):
            report["errors"].append("AGV motion is inhibited after the recorded real motion fault")
    except Exception as exc:
        report["errors"].append("Docker ROS: " + str(exc))
    try:
        Arm, rotation, rpy, _, _, stable = hardware()
        with Arm("plan") as arm:
            arm.check_ready()
            report["arm"] = dict(pose=stable(arm), angles=arm.client.get_angles())
            if args.reference.exists():
                reference = read_reference(args)
                report["search_plans"] = []
                seed = np.asarray(report["arm"]["angles"])
                for angle in args.angles:
                    retreat, _ = orbit_offset(args.distance_mm, angle)
                    transform = np.eye(4)
                    # Confirmed mounting: arm +X = AGV forward; retreat = -X.
                    transform[0, 3] = -retreat
                    camera = camera_orbit(reference["zero_camera"], args.distance_mm, angle,
                                          (-1., 0.), 0., transform)
                    pose = flange_pose(camera, np.asarray(reference["mount"]), rpy)
                    entry = dict(angle_deg=angle, pose=pose, available=False)
                    try:
                        candidate = arm.solve(pose, seed, "Viewing angle %g" % angle)
                        top = np.asarray(reference["zero_camera"])[2, 3]-args.distance_mm
                        entry["tip_clearance_mm"] = float(arm.gripper_tip(pose)[2]-top)
                        if entry["tip_clearance_mm"] < 25.:
                            raise RuntimeError("Tool clearance above LEGO is less than 25 mm")
                        entry.update(available=True, angles=candidate)
                        seed = candidate
                    except Exception as exc:
                        entry["reason"] = str(exc)
                    report["search_plans"].append(entry)
                if not any(p["available"] for p in report["search_plans"]):
                    report["errors"].append("No requested viewing angle is reachable with tool clearance")
            else:
                report["errors"].append("No reference yet: run reference with LEGO visible")
    except Exception as exc:
        report["errors"].append("Arm/reference: " + str(exc))
    write_json(args.output / "preflight.json", report)
    print(json.dumps(report, default=serializable, ensure_ascii=False, indent=2), flush=True)
    return 1 if report["errors"] else 0


def mounting_transform(args, origin, current):
    # Mount position is needed for yaw-induced lever motion. Do not invent it.
    yaw_difference = math.atan2(math.sin(current["yaw"]-origin["yaw"]), math.cos(current["yaw"]-origin["yaw"]))
    if args.arm_origin_agv_mm is None:
        if abs(yaw_difference) > math.radians(.1):
            raise RuntimeError("AGV yaw changed >0.1 deg; measure --arm-origin-agv-mm before proceeding")
        mount = [0., 0., 0.]
    else:
        mount = args.arm_origin_agv_mm
    return base_transform(origin, current, 0., mount)


def reset_open_gripper(arm, zero_pose, target_height, stable):
    """Retract after release before the next manual LEGO placement; no base motion."""
    from arm_controller import ArmError
    started = time.monotonic()
    value = arm.client.get_gripper_value(config.GRIPPER_TYPE)
    if (arm.client.is_gripper_moving() != 0 or not isinstance(value, int)
            or abs(value-config.GRIPPER_OPEN_VALUE) > 5):
        raise ArmError("次試行への退避前に爪の開放を確認できません")
    start = stable(arm)
    tip = arm.gripper_tip(start)
    floor = target_height + 20.
    report = dict(start_pose=start.tolist(), minimum_tip_z_mm=floor)
    arm.last_reset_measurement = report
    if tip[2] < floor + 5.:
        # The coarse Cartesian stop accepts 12 mm of position error. Keep
        # enough height margin to satisfy clearance even at that limit.
        travel = max(50., floor+25.-tip[2])
        if travel > 60.:
            raise ArmError("次試行への退避距離が確認済みの範囲を超えます")
        point = tip.copy()
        point[2] += travel
        raised, _ = arm.move_tip_level(point, start[3:], tip[2]-2., "開いた爪の上方退避",
                                      horizontal_limit=8., height_limit=6., angle_limit=5., attempts=3)
        raised_tip = arm.gripper_tip(raised)
        report.update(raised_pose=raised.tolist(), raised_tip_mm=raised_tip.tolist(),
                      lateral_shift_mm=float(np.linalg.norm(raised_tip[:2]-tip[:2])))
        if raised_tip[2] < floor+5. or np.linalg.norm(raised_tip[:2]-tip[:2]) > 8.:
            raise ArmError("次試行への上方退避の高さ・横ずれを確認できません")
    if arm.gripper_tip(zero_pose)[2] < floor+5.:
        raise ArmError("次試行のサーチ姿勢に高さの余裕がありません")
    arm.check_linear_path(zero_pose, "次試行のサーチへの復帰")
    arm.measured_linear(zero_pose, zero_pose, floor, "次試行のサーチへの復帰")
    report.update(returned_pose=stable(arm).tolist(), elapsed_s=time.monotonic()-started)
    return report


def motion_sampling_summary(records):
    groups = {}
    for row in records:
        groups.setdefault(row["stage"], []).append(row)
    result = {}
    for stage, rows in groups.items():
        times = [r["elapsed_s"] for r in rows]
        result[stage] = dict(samples=len(rows), moving_samples=sum(r["moving"] == 1 for r in rows),
            first_sample_delay_s=times[0], max_sample_gap_s=max([0.]+[b-a for a,b in zip(times,times[1:])]),
            command_elapsed_s=rows[0].get("command_elapsed_s"))
    return result


def trial(args, reference, drive, directory, index, angle, *, baseline_registration=False):
    from arm_controller import finite_vector, orientation_error
    from center_grasp import survey_center, plan_center
    from lego_hover import angle_between, level_camera
    from main import arm_motion
    Arm, rotation, rpy, _, _, stable = hardware()
    retreat, dz = orbit_offset(args.distance_mm, angle)
    result = dict(trial=index, angle_deg=angle, status="started", retreat_mm=retreat,
                  descent_mode=getattr(args,"descent_mode","tool-z"),
                  camera_height_change_mm=dz, arm_origin_agv_mm=args.arm_origin_agv_mm,
                  mounting_origin_unmeasured=args.arm_origin_agv_mm is None,
                  origin_file=drive.origin, is_baseline=baseline_registration)
    started = time.monotonic()
    zero_pose = np.asarray(reference["zero_flange_pose"])
    recorder = FrameRecorder(directory / "survey")
    arm = None
    try:
        with Arm("execute") as arm, arm_motion(arm):
            arm.check_ready()
            departure = drive.call("inspect")
            departure["origin"] = reference["agv_origin"]
            initial_transform = mounting_transform(args, departure["origin"], departure["current"])
            initial_body, initial_yaw = body_displacement(departure["origin"], departure["current"])
            if (abs(initial_body[0])*1000 > getattr(args, "agv_tolerance_mm", 5.)+1.
                    or abs(initial_body[1])*1000 > getattr(args,"agv_cross_track_mm",20.)
                    or abs(math.degrees(initial_yaw)) > getattr(args,"agv_heading_tolerance_deg",5.)):
                raise RuntimeError("AGV is not at the registered reference origin; re-register the reference")
            arm.set_gripper(opening=True)
            # Move to the common zero-view posture BEFORE moving the mobile base.
            arm.check_linear_path(zero_pose, "Common reference search")
            # A search move stays above the observed object, rather than using
            # an arbitrary 5-mm margin under an endpoint (the coarse Cartesian
            # controller itself accepts up to 12 mm of position error).
            target_height = float(np.asarray(reference["zero_camera"])[2, 3])-args.distance_mm
            floor = target_height + 20.
            if min(arm.gripper_tip(stable(arm))[2], arm.gripper_tip(zero_pose)[2]) < floor + 5.:
                raise RuntimeError("Reference search has insufficient clearance over the observed LEGO")
            result["search_minimum_tip_z_mm"] = floor
            arm.measured_linear(zero_pose, zero_pose, floor, "Common reference search")
            arm.move_tip_level(arm.gripper_tip(zero_pose), zero_pose[3:], floor,
                               "Reference search alignment", horizontal_limit=3., height_limit=3., angle_limit=1.5)
            expected_transform = np.eye(4)
            expected_transform[0, 3] = -retreat
            expected_camera = camera_orbit(reference["zero_camera"], args.distance_mm, angle,
                                           (-1., 0.), 0., expected_transform)
            arm.solve(flange_pose(expected_camera, np.asarray(reference["mount"]), rpy),
                      np.asarray(arm.client.get_angles()), "Angled camera endpoint before AGV motion")
            result["agv_origin"] = departure["origin"]
            write_json(directory / "result.json", result)
            away = drive.call("inspect") if abs(retreat) < 1e-9 else drive.call("move", -retreat/1000., 0.)
            result["agv_away"] = away
            write_json(directory / "result.json", result)
            current_to_origin = mounting_transform(args, departure["origin"], away["current"])
            wanted_camera = camera_orbit(reference["zero_camera"], args.distance_mm, angle,
                                         (-1., 0.), 0., current_to_origin)
            capture_pose = flange_pose(wanted_camera, np.asarray(reference["mount"]), rpy)
            arm.check_linear_path(capture_pose, "Angled camera search")
            if arm.gripper_tip(capture_pose)[2] < floor + 5.:
                raise RuntimeError("Angled search has insufficient clearance over the observed LEGO")
            if abs(retreat) > 1e-9:
                arm.measured_linear(capture_pose, capture_pose, floor, "Angled camera search")
                arm.move_tip_level(arm.gripper_tip(capture_pose), capture_pose[3:], floor,
                                   "Angled search alignment", horizontal_limit=3., height_limit=3., angle_limit=1.5)
            seed = finite_vector(arm.client.get_angles(), 6)
            if seed is None:
                raise RuntimeError("Cannot read angled search joint angles")
            arm.poses["SEARCH_ANGLES"] = seed
            _, _, _, Camera, Gravity, _ = hardware()
            camera = Camera(args.color, args.shape)
            # Verify angle on a stopped IMU; never level the experimental tilt away.
            with camera:
                with Gravity(camera.pipeline.get_active_profile()) as sensor:
                    gravity = sensor.down_in_camera()
                    actual_angle = angle_between([0., 0., 1.], gravity)
                    if abs(angle) < 1e-9 and actual_angle > args.angle_tolerance_deg:
                        result["pre_level_camera_angle_deg"] = actual_angle
                        level_camera(arm, np.asarray(reference["mount"])[:3,:3], sensor, True)
                        seed = finite_vector(arm.client.get_angles(), 6)
                        if seed is None:
                            raise RuntimeError("Cannot read joints after pre-capture IMU leveling")
                        arm.poses["SEARCH_ANGLES"] = seed
                        gravity = sensor.down_in_camera()
                        actual_angle = angle_between([0., 0., 1.], gravity)
            result["measured_angle_deg"] = actual_angle
            result["gravity_camera"] = gravity
            if abs(actual_angle-angle) > args.angle_tolerance_deg:
                raise RuntimeError("Measured camera angle differs from requested angle")
            _, grasp_away, floor_away, safe_depth = survey_center(camera, arm, seed, on_frame=recorder)
            result["survey_last_frame"] = recorder.last
            measured_range = np.linalg.norm(recorder.last["target"]["camera_mm"])
            result["measured_range_mm"] = float(measured_range)
            if abs(measured_range-args.distance_mm) > args.range_tolerance_mm:
                raise RuntimeError("Measured LEGO range differs from the fixed-range condition")
            # Read AGV again after the survey. No motion is allowed during capture.
            capture_odom = drive.call("inspect")
            result["agv_capture"] = capture_odom
            capture_transform = mounting_transform(args, departure["origin"], capture_odom["current"])
            if (np.linalg.norm(capture_transform[:3, 3]-current_to_origin[:3, 3]) > 1.
                    or abs(capture_transform[0, 0]-current_to_origin[0, 0]) > 1e-4):
                raise RuntimeError("AGV moved while capturing the survey")
            # Camera and tool retract to the common posture while still away.
            arm.check_linear_path(zero_pose, "Restore arm before AGV return")
            arm.measured_linear(zero_pose, zero_pose, floor, "Restore arm before AGV return")
            # The original origin file must remain unchanged for this return.
            drive.origin = result["origin_file"]
            returned = drive.call("inspect") if abs(retreat) < 1e-9 else drive.call("move", 0., 0.)
            result["agv_return"] = returned
            write_json(directory / "result.json", result)
            returned_to_origin = mounting_transform(args, departure["origin"], returned["current"])
            capture_to_return = np.linalg.inv(returned_to_origin) @ capture_transform
            grasp = transport_pose(grasp_away, capture_to_return, rotation, rpy)
            floor_return = floor_away + capture_to_return[2, 3]
            # All viewing angles use the same taught start for the grasp. The
            # original approach calibration was measured from this posture.
            common_seed = np.asarray(config.SEARCH_ANGLES, dtype=float)
            measured_seed = finite_vector(arm.client.get_angles(), 6)
            if measured_seed is None:
                raise RuntimeError("Cannot verify common grasp-start joints")
            if not arm.tip_joint_path_above(measured_seed, common_seed-measured_seed,
                                             floor_return+10., "Common grasp start"):
                raise RuntimeError("Common grasp-start path lacks table clearance")
            arm.poses["SEARCH_ANGLES"] = common_seed
            arm.move_search()
            home_seed = finite_vector(arm.client.get_angles(), 6)
            if home_seed is None:
                raise RuntimeError("Cannot read returned search joint angles")
            arm.poses["SEARCH_ANGLES"] = home_seed
            plan = plan_center(arm, stable(arm), grasp, safe_depth, home_seed, False)
            result.update(grasp_away=grasp_away, grasp_after_return=grasp,
                          common_grasp_start_angles=home_seed,
                          plan=asdict(plan), capture_to_return=capture_to_return)
            write_json(directory / "result.json", result)
            result["grasp_motion"] = arm.pick_centered(plan, home_seed, floor_return, lift_and_stow=False,
                                                     descent_mode=getattr(args,"descent_mode","tool-z"))
            result["grasp_measurements"] = getattr(arm, "grasp_measurements", [])
            result["linear_motion_measurements"] = getattr(arm, "linear_motion_measurements", [])
            result["motion_sampling"] = motion_sampling_summary(result["linear_motion_measurements"])
            if hasattr(arm,"joint_descent_plan"):
                result["joint_descent_plan"] = arm.joint_descent_plan
            result["status"] = "grasped_image_unmeasurable"
            try:
                result["grasp_image"] = capture_grasp(args, directory)
                result["status"] = "grasped"
            except Exception as exc:
                result["image_error"] = str(exc)
            result["holding_success"] = None  # No lift; cannot assert retention.
            result["elapsed_s"] = time.monotonic()-started
            write_json(directory / "result.json", result)
            aggregate(args.output)
            if baseline_registration and result.get("grasp_image"):
                import cv2
                overlay = cv2.imread(str(directory / "grasp_overlay.png"))
                cv2.imshow("0-degree grasp baseline: inspect before accepting", overlay)
                cv2.waitKey(1)
                answer = input("中央把持と赤い上辺を確認できた場合だけ baseline と入力: ").strip()
                cv2.destroyAllWindows()
                if answer == "baseline":
                    write_json(args.output / "baseline.json", result["grasp_image"])
                    result["baseline_registration"] = True
                    write_json(directory / "result.json", result)
                    aggregate(args.output)
                else:
                    raise RuntimeError("Baseline was not accepted; robots remain stopped")
            elif baseline_registration:
                raise RuntimeError("Baseline image was not measurable; robots remain stopped")
            input("把持状態の記録が完了しました。手を離してEnterを押すと爪を開きます: ")
            arm.set_gripper(opening=True)
            result["reset_motion"] = reset_open_gripper(arm, zero_pose, target_height, stable)
            result["reset_status"] = "returned_to_search"
            result["robot_elapsed_s"] = result["elapsed_s"] + result["reset_motion"]["elapsed_s"]
            write_json(directory / "result.json", result)
    except (Exception, KeyboardInterrupt) as exc:
        failure_status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        if result["status"] in ("grasped", "grasped_image_unmeasurable"):
            # Preserve the recorded grasp outcome if acknowledgement/release/reset fails.
            result["post_grasp_status"] = failure_status
        else:
            result["status"] = failure_status
        result["error"] = str(exc) or type(exc).__name__
        if isinstance(exc, AgvMotionError):
            result["agv_failure"] = exc.receipt
        result.setdefault("elapsed_s", time.monotonic()-started)
        result["survey_last_frame"] = recorder.last
        result["grasp_measurements"] = getattr(arm, "grasp_measurements", [])
        result["linear_motion_measurements"] = getattr(arm, "linear_motion_measurements", [])
        result["motion_sampling"] = motion_sampling_summary(result["linear_motion_measurements"])
        if hasattr(arm,"joint_descent_plan"):
            result["joint_descent_plan"] = arm.joint_descent_plan
        if hasattr(arm, "last_reset_measurement"):
            result["reset_motion"] = arm.last_reset_measurement
        write_json(directory / "result.json", result)
        aggregate(args.output)
        # Do not drive home blindly after a camera/arm/odometry failure.
        raise
    return result


def run(args):
    if args.execute and COLLISION_INHIBIT.exists():
        raise RuntimeError("Experiment motion inhibited after reported collision; inspect physical clearance before any restart")
    if not args.execute:
        print("No motion: add --execute only after reference and preflight are valid")
        return preflight(args)
    reference = read_reference(args)
    resuming = getattr(args, "resume", False)
    if resuming and (args.output / "experiment.json").exists():
        prior = json.loads((args.output / "experiment.json").read_text(encoding="utf-8"))
        if prior.get("arguments", {}).get("descent_mode","tool-z") != getattr(args,"descent_mode","tool-z"):
            raise ValueError("Descent mode changed; use a new output directory")
    if (args.output / "experiment.json").exists() and not resuming:
        raise ValueError("Output already contains an experiment; choose a new directory or --resume")
    # Check streams, odometry and every requested endpoint before any motion.
    if preflight(args):
        raise RuntimeError("Preflight failed; no robot motion was started")
    conditions = json.loads((args.output / "preflight.json").read_text(encoding="utf-8"))["search_plans"]
    write_json(args.output / "conditions.json", conditions)
    existing = [json.loads(p.read_text(encoding="utf-8")) for p in args.output.glob("trial_*/result.json")]
    if resuming and (args.output / "baseline.json").exists() and not args.baseline:
        args.baseline = args.output / "baseline.json"
    if args.baseline:
        write_json(args.output / "baseline.json", json.loads(args.baseline.read_text(encoding="utf-8")))
    session = dict(arguments=vars(args).copy(),
               reference=reference, config={k: v for k, v in vars(config).items() if k.isupper()},
               revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
               time_utc=datetime.now(timezone.utc).isoformat(),
               definition="One stopped 7-frame survey; no post-approach image correction; no lift/stow",
               conditions=conditions)
    write_json(args.output / "sessions" / (datetime.now().strftime("%Y%m%d_%H%M%S")+".json"), session)
    if not (args.output / "experiment.json").exists():
        write_json(args.output / "experiment.json", session)
    if not args.baseline:
        directory = args.output / "baseline_capture"
        if directory.exists():
            if not resuming:
                raise ValueError("Baseline directory already exists; use a new --output")
            attempt = 2
            while (args.output / ("baseline_capture_%03d" % attempt)).exists():
                attempt += 1
            directory = args.output / ("baseline_capture_%03d" % attempt)
        directory.mkdir()
        input("0°の基準画像を別試行で登録します。LEGOを置き、手を離してEnter: ")
        drive = DockerAgv(args, uuid.uuid4().hex)
        drive.origin = reference["agv_origin_file"]
        trial(args, reference, drive, directory, 0, 0., baseline_registration=True)
    used_indices = [int(p.name[6:]) for p in args.output.glob("trial_*")
                    if p.is_dir() and p.name[6:].isdigit()]
    index = max([r["trial"] for r in existing]+used_indices+[0])
    for angle in args.angles:
        condition = next(p for p in conditions if p["angle_deg"] == angle)
        if not condition["available"]:
            print("Condition unavailable, no motion: %g deg: %s" % (angle, condition["reason"]), flush=True)
            continue
        completed = sum(r["angle_deg"]==angle for r in existing)
        for repetition in range(completed, args.trials):
            index += 1
            directory = args.output / ("trial_%03d" % index)
            if directory.exists():
                raise ValueError("Trial directory already exists; use a new --output")
            directory.mkdir(parents=True)
            input("LEGOを同じ目印付近へ置き、手を離してください。角度%g°、%d/%d回目。Enterで開始: "
                  % (angle, repetition+1, args.trials))
            drive = DockerAgv(args, uuid.uuid4().hex)
            drive.origin = reference["agv_origin_file"]
            trial(args, reference, drive, directory, index, angle)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("geometry", "reference", "preflight", "run", "agv-test", "aggregate"))
    parser.add_argument("--distance-mm", type=float, default=200.)
    parser.add_argument("--angles", type=float, nargs="+", default=[0., 15., 30., 45., 50., 60., 70., 80., 90.])
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--color", choices=config.TARGET_COLORS, default=config.TARGET_COLOR)
    parser.add_argument("--shape", choices=config.TARGET_SHAPES, default=config.TARGET_SHAPE)
    parser.add_argument("--grasp-depth-mm", type=float, default=8.)
    parser.add_argument("--descent-mode", choices=("tool-z","joint"), default="tool-z")
    parser.add_argument("--descent-joint-bias-deg", nargs=6, type=float)
    parser.add_argument("--agv-speed", type=float, default=.01)
    parser.add_argument("--agv-tolerance-mm", type=float, default=5.)
    parser.add_argument("--agv-heading-tolerance-deg", type=float, default=5.)
    parser.add_argument("--agv-cross-track-mm", type=float, default=20.)
    parser.add_argument("--angle-tolerance-deg", type=float, default=2.)
    parser.add_argument("--range-tolerance-mm", type=float, default=10.)
    parser.add_argument("--container", default="ros2_galactic")
    parser.add_argument("--docker-repo", default="/root/git/mypalletizer-and-myagv")
    parser.add_argument("--ros-rmw", choices=("rmw_fastrtps_cpp", "rmw_cyclonedds_cpp"),
                        default="rmw_fastrtps_cpp", help="Match the onboard gateway middleware")
    parser.add_argument("--cyclonedds-uri", help="CycloneDDS configuration URI inside Docker")
    parser.add_argument("--arm-origin-agv-mm", nargs=3, type=float,
                        default=getattr(config, "ANGLE_ARM_ORIGIN_AGV_MM", None))
    parser.add_argument("--reference", type=Path, default=Path("angle_reference.json"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, default=Path("angle_runs") / datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Keep recorded trials and continue the requested counts")
    parser.add_argument("--test-distance-mm", type=float, default=20.)
    args = parser.parse_args(argv)
    try:
        for angle in args.angles:
            orbit_offset(args.distance_mm, angle)
        if (not 1 <= args.trials <= 100 or not math.isfinite(args.grasp_depth_mm) or args.grasp_depth_mm <= 0
                or not math.isfinite(args.agv_speed) or not 0 < args.agv_speed <= .02
                or not math.isfinite(args.agv_tolerance_mm) or not .5 <= args.agv_tolerance_mm <= 10.
                or not math.isfinite(args.agv_heading_tolerance_deg) or not 0 < args.agv_heading_tolerance_deg <= 5.
                or not math.isfinite(args.agv_cross_track_mm) or not 1 <= args.agv_cross_track_mm <= 30.
                or not math.isfinite(args.angle_tolerance_deg) or not 0 < args.angle_tolerance_deg <= 3
                or not math.isfinite(args.range_tolerance_mm) or not 0 < args.range_tolerance_mm <= 20
                or (args.arm_origin_agv_mm is not None and not np.isfinite(args.arm_origin_agv_mm).all())):
            raise ValueError("Invalid trial count, depth, AGV speed or angle tolerance")
        config.GRASP_TIP_DEPTH_MM = args.grasp_depth_mm
        if args.descent_mode == "joint":
            if (args.descent_joint_bias_deg is None or not np.isfinite(args.descent_joint_bias_deg).all()
                    or np.max(np.abs(args.descent_joint_bias_deg)) > 4.):
                raise ValueError("Joint descent requires six verified bias values within +/-4 degrees")
            config.CENTER_DESCENT_JOINT_BIAS_DEG = args.descent_joint_bias_deg
        args.output = args.output.resolve()
        args.output.mkdir(parents=True, exist_ok=True)
        if args.command == "geometry":
            data = [dict(angle_deg=a, retreat_mm=orbit_offset(args.distance_mm, a)[0],
                         camera_height_change_mm=orbit_offset(args.distance_mm, a)[1],
                         height_above_target_mm=args.distance_mm*math.cos(math.radians(a))) for a in args.angles]
            write_json(args.output / "geometry.json", data)
            print(json.dumps(data, indent=2))
            return 0
        if args.command == "reference":
            make_reference(args)
            return 0
        if args.command == "preflight":
            return preflight(args)
        if args.command == "aggregate":
            aggregate(args.output)
            return 0
        if args.command == "agv-test":
            if not args.execute:
                return 0 if DockerAgv(args, uuid.uuid4().hex).call("snapshot")["ok"] else 1
            if not math.isfinite(args.test_distance_mm) or not 0 < args.test_distance_mm <= 150:
                raise ValueError("AGV test distance must be 0..150 mm")
            drive = DockerAgv(args, uuid.uuid4().hex)
            origin = drive.call("snapshot")
            write_json(args.output / "agv_test_origin.json", dict(origin, origin_file=drive.origin))
            away = drive.call("move", -args.test_distance_mm/1000., 0.)
            write_json(args.output / "agv_test_away.json", away)
            home = drive.call("move", 0., 0.)
            write_json(args.output / "agv_test_return.json", home)
            print(json.dumps(home, indent=2))
            return 0
        return run(args)
    except (Exception, KeyboardInterrupt) as exc:
        if isinstance(exc, AgvMotionError):
            write_json(args.output / "agv_failure.json", exc.receipt)
        print("Stopped: " + (str(exc) or type(exc).__name__), file=sys.stderr, flush=True)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


if __name__ == "__main__":
    sys.exit(main())
