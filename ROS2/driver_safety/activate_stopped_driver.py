"""Switch only the stationary AGV odometry process to a verified disabled build.

No velocity publisher is created. The original source, binary and startup
launch are kept. If verification fails after switching, stop the new process
and leave it stopped; never automatically enable or restart the old driver.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-pid", required=True, type=int)
    parser.add_argument("--old-binary", required=True, type=Path)
    parser.add_argument("--new-binary", required=True, type=Path)
    parser.add_argument("--verification-report", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--max-normalized-command", type=float, choices=(.01, .02), default=.01)
    args = parser.parse_args()
    if args.report.exists():
        raise ValueError("Choose a new switch report path")
    verified = json.loads(args.verification_report.read_text())
    if (not verified.get("ok") or verified.get("physical_hardware_used") is not False
            or verified["binary_sha256"] != hashlib.sha256(args.new_binary.read_bytes()).hexdigest()):
        raise ValueError("Mock verification does not match this binary")
    process_dir = Path("/proc") / str(args.old_pid)
    if (process_dir / "exe").resolve() != args.old_binary.resolve():
        raise ValueError("The expected original driver is not the specified process")
    command = (process_dir / "cmdline").read_bytes().split(b"\0")
    process_start = (process_dir / "stat").read_text().split()[21]
    report = dict(old_pid=args.old_pid, old_command=[p.decode() for p in command if p],
                  old_binary_sha256=hashlib.sha256(args.old_binary.read_bytes()).hexdigest(),
                  verified_build=verified, original_startup_unchanged=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rcl_interfaces.srv import GetParameters
    from rcl_interfaces.msg import ParameterType
    rclpy.init()
    node = rclpy.create_node("angle_driver_switch_verifier")
    samples = []

    def receive(message):
        p, q, v = message.pose.pose.position, message.pose.pose.orientation, message.twist.twist
        stamp = message.header.stamp.sec + message.header.stamp.nanosec*1e-9
        if samples and stamp <= samples[-1]["stamp"]:
            return
        samples.append(dict(x=p.x, y=p.y, yaw=math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)),
                            vx=v.linear.x, vy=v.linear.y, wz=v.angular.z, stamp=stamp))

    subscription = node.create_subscription(Odometry, "/odom", receive,
        QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))

    def stationary():
        start = len(samples)
        deadline = time.monotonic()+8.
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
            fresh = samples[start:][-8:]
            if len(fresh)<8:
                continue
            if (all(all(math.isfinite(x) for x in p.values()) and math.hypot(p["vx"], p["vy"]) <= .003
                    and abs(p["wz"]) <= .01 for p in fresh)
                    and all(math.hypot(p["x"]-fresh[0]["x"], p["y"]-fresh[0]["y"]) <= .002 for p in fresh)):
                return fresh[-1]
        raise RuntimeError("Fresh stationary odometry not confirmed")

    child = None
    try:
        before = stationary()
        if node.count_publishers("/cmd_vel") != 0 or node.count_publishers("/odom") != 1:
            raise RuntimeError("Expected no velocity publisher and one odometry publisher")
        if (process_dir / "stat").read_text().split()[21] != process_start:
            raise RuntimeError("Original process changed during verification")
        report["before"] = before
        args.report.write_text(json.dumps(report, indent=2))
        os.kill(args.old_pid, signal.SIGINT)
        deadline = time.monotonic()+5.
        while process_dir.exists() and time.monotonic()<deadline:
            time.sleep(.05)
        if process_dir.exists():
            raise RuntimeError("Original driver did not exit; replacement not started")
        environment = os.environ.copy()
        environment.update(ROS_DOMAIN_ID="0", ROS_LOCALHOST_ONLY="0", RMW_IMPLEMENTATION="rmw_fastrtps_cpp")
        arguments = [str(args.new_binary.resolve()), "--ros-args", "-p", "allow_motion:=false",
                     "-p", "max_normalized_command:="+str(args.max_normalized_command),
                     "-p", "initial_x_m:="+str(before["x"]), "-p", "initial_y_m:="+str(before["y"]),
                     "-p", "initial_yaw_rad:="+str(before["yaw"])]
        with args.report.with_suffix(".log").open("w") as output:
            child = subprocess.Popen(arguments, stdin=subprocess.DEVNULL, stdout=output,
                                     stderr=subprocess.STDOUT, start_new_session=True, env=environment)
        report["new_pid"] = child.pid
        client = node.create_client(GetParameters, "/myagv_odometry_node/get_parameters")
        if not client.wait_for_service(timeout_sec=8.):
            raise RuntimeError("Replacement parameter service did not appear")
        request = GetParameters.Request(); request.names = ["allow_motion"]
        deadline, confirmed = time.monotonic()+8., False
        while time.monotonic()<deadline and not confirmed:
            future = client.call_async(request)
            attempt = time.monotonic()+.5
            while not future.done() and time.monotonic()<attempt:
                rclpy.spin_once(node, timeout_sec=.05)
            if future.done() and future.result() is not None and future.result().values:
                value = future.result().values[0]
                confirmed = value.type == ParameterType.PARAMETER_BOOL and not value.bool_value
            else:
                future.cancel()
        if not confirmed:
            raise RuntimeError("Replacement did not confirm allow_motion=false")
        report["after"] = stationary()
        if child.poll() is not None:
            raise RuntimeError("Replacement exited")
        if math.hypot(report["after"]["x"]-before["x"], report["after"]["y"]-before["y"]) > .003:
            raise RuntimeError("Odometry position changed during the stopped switch")
        report.update(ok=True, allow_motion=False, new_command=arguments)
    except BaseException as error:
        report.update(ok=False, error=str(error))
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGINT)
            try:
                child.wait(timeout=3.)
            except subprocess.TimeoutExpired:
                report["new_process_stop_not_confirmed"] = True
        raise
    finally:
        report["stationary_samples"] = samples
        args.report.write_text(json.dumps(report, indent=2))
        node.destroy_node(); rclpy.shutdown()
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
