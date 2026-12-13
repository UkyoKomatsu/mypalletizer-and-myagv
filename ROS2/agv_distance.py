#!/usr/bin/env python3
"""Bounded, slow ROS 2 XY motion with odometry feedback and a saved origin.

Used inside Docker by mecharm/angle_experiment.py. Merely importing or running
`snapshot` never publishes a velocity. Distances are metres; headings radians.
"""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import time


# Keep the fault in the bind-mounted checkout, so recreating Docker cannot
# accidentally re-enable a controller that failed its physical motion test.
INHIBIT = Path(__file__).resolve().parent / ".angle-runtime" / "motion_inhibit.json"


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def target_position(origin, x, y):
    c, s = math.cos(origin["yaw"]), math.sin(origin["yaw"])
    return origin["x"] + c*x - s*y, origin["y"] + s*x + c*y


def velocity(current, target, heading, max_speed):
    dx, dy = target[0] - current["x"], target[1] - current["y"]
    c, s = math.cos(current["yaw"]), math.sin(current["yaw"])
    vx, vy = .65 * (c*dx + s*dy), .65 * (-s*dx + c*dy)
    scale = min(1., max_speed / max(math.hypot(vx, vy), 1e-12))
    return vx*scale, vy*scale, max(-.03, min(.03, .6*wrap(heading-current["yaw"])))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


class OdometryDrive:
    def __init__(self, args):
        import rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from rclpy.duration import Duration

        self.ros, self.Twist = rclpy, Twist
        rclpy.init()
        self.node = rclpy.create_node("angle_experiment_agv")
        self.publisher = None
        if args.command in ("move", "stop"):
            self.publisher = self.node.create_publisher(
                Twist, args.cmd_topic, QoSProfile(depth=1, lifespan=Duration(seconds=.2)))
        self.subscription = self.node.create_subscription(
            Odometry, args.odom_topic, self.callback,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.args, self.current = args, None
        self.received, self.last_stamp = None, None
        self.sequence = 0
        self.trajectory = []
        self.commands = []
        self.clock_offset = None

    def callback(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        values = [p.x, p.y, q.x, q.y, q.z, q.w,
                  msg.twist.twist.linear.x, msg.twist.twist.linear.y,
                  msg.twist.twist.angular.z]
        if not all(math.isfinite(v) for v in values):
            return
        norm = sum(v*v for v in [q.x, q.y, q.z, q.w])
        if abs(norm - 1.) > .02:
            return
        if abs(2*(q.w*q.y-q.z*q.x)) > math.sin(math.radians(5)):
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return
        self.last_stamp = stamp
        self.received = time.monotonic()
        offset = self.received-stamp
        self.clock_offset = offset if self.clock_offset is None else min(self.clock_offset, offset)
        self.sequence += 1
        self.current = dict(x=p.x, y=p.y,
                            yaw=math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)),
                            frame_id=msg.header.frame_id, child_frame_id=msg.child_frame_id,
                            stamp=stamp, vx=values[6], vy=values[7], wz=values[8])
        self.trajectory.append(dict(self.current, elapsed=self.received))

    def spin(self):
        self.ros.spin_once(self.node, timeout_sec=.05)

    def wait_stopped(self):
        deadline = time.monotonic() + 8.
        samples, sequence = [], -1
        while time.monotonic() < deadline:
            self.spin()
            if self.current is None or sequence == self.sequence:
                continue
            sequence = self.sequence
            p = self.current
            if math.hypot(p["vx"], p["vy"]) > .003 or abs(p["wz"]) > .01:
                samples.clear()
                continue
            samples.append(dict(p))
            samples = samples[-8:]
            if len(samples) == 8:
                first = samples[0]
                if all(math.hypot(s["x"]-first["x"], s["y"]-first["y"]) < .002
                       and abs(wrap(s["yaw"]-first["yaw"])) < math.radians(.3) for s in samples):
                    return dict(p)
        raise RuntimeError("Fresh, stationary /odom was not received within 8 seconds")

    def stop(self):
        if self.publisher is None:
            return None
        deadline, last_send = time.monotonic()+8., 0.
        settled, sequence = 0, self.sequence
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now-last_send >= .1:
                self.publish(self.Twist())
                last_send = now
            self.spin()
            if self.received is None or time.monotonic()-self.received > .2:
                settled = 0
                continue
            if sequence != self.sequence:
                p = self.current
                settled = settled+1 if math.hypot(p["vx"], p["vy"]) <= .003 and abs(p["wz"]) <= .01 else 0
                sequence = self.sequence
            if settled >= 8:
                return dict(self.current)
        raise RuntimeError("Zero velocity sent, but actual stopped feedback was not confirmed within 8 seconds")

    def publish(self, command):
        self.commands.append(dict(monotonic=time.monotonic(), vx=command.linear.x,
                                  vy=command.linear.y, wz=command.angular.z))
        self.publisher.publish(command)

    def move(self, origin, x, y):
        start = self.wait_stopped()
        for key in ("frame_id", "child_frame_id"):
            if start[key] != origin[key]:
                raise RuntimeError("Odometry frame changed: " + key)
        if not origin["frame_id"] or not origin["child_frame_id"]:
            raise RuntimeError("Odometry frame names are missing")
        if self.publisher.get_subscription_count() == 0:
            raise RuntimeError("No /cmd_vel subscriber")
        # Includes this process's publisher. Navigation/teleoperation must be idle.
        if self.node.count_publishers(self.args.cmd_topic) > 1:
            raise RuntimeError("Another /cmd_vel publisher is active")
        target = target_position(origin, x, y)
        distance = math.hypot(target[0]-start["x"], target[1]-start["y"])
        if distance > self.args.max_distance:
            raise RuntimeError("Travel exceeds --max-distance")
        deadline = time.monotonic() + max(15., distance/self.args.speed*3 + 10)
        previous_time = time.monotonic()
        previous_v = [0., 0.]
        settled, sequence = 0, self.sequence
        initial_error = distance
        best_error, progress_at = distance, time.monotonic()
        while time.monotonic() < deadline:
            self.spin()
            now = time.monotonic()
            if self.received is None or now-self.received > .2:
                raise RuntimeError("Odometry is stale; stopped")
            p = self.current
            feedback_delay = self.received-p["stamp"]-self.clock_offset
            if feedback_delay > .15:
                raise RuntimeError("Odometry delivery lag exceeds 150 ms")
            if math.hypot(p["vx"], p["vy"]) > self.args.speed*1.5+.005:
                raise RuntimeError("Measured speed exceeds the requested low-speed limit")
            if p["frame_id"] != origin["frame_id"] or p["child_frame_id"] != origin["child_frame_id"]:
                raise RuntimeError("Odometry frame changed during motion")
            error = math.hypot(target[0]-p["x"], target[1]-p["y"])
            heading_error = abs(wrap(origin["yaw"]-p["yaw"]))
            if heading_error > math.radians(2):
                raise RuntimeError("Heading changed by more than 2 degrees")
            if error > initial_error + .015:
                raise RuntimeError("AGV is moving away from the target")
            travel = math.hypot(p["x"]-start["x"], p["y"]-start["y"])
            direction = (target[0]-start["x"], target[1]-start["y"])
            remaining_dot = direction[0]*(target[0]-p["x"]) + direction[1]*(target[1]-p["y"])
            if distance > self.args.tolerance and remaining_dot < 0 and error > self.args.tolerance:
                raise RuntimeError("Target was passed; no automatic reversal")
            if travel > self.args.max_distance + .01:
                raise RuntimeError("Measured travel limit exceeded")
            if error < best_error - .001:
                best_error, progress_at = error, now
            if error > .004 and now-progress_at > 6:
                raise RuntimeError("No measurable progress for 6 seconds")
            within = error <= self.args.tolerance and heading_error <= math.radians(.5)
            if within:
                cmd = self.Twist()
                if sequence != self.sequence:
                    stationary = math.hypot(p["vx"], p["vy"]) <= .003 and abs(p["wz"]) <= .01
                    settled = settled + 1 if stationary else 0
                previous_v = [0., 0.]
            else:
                settled = 0
                vx, vy, wz = velocity(p, target, origin["yaw"], self.args.speed)
                dt = min(now-previous_time, .15)
                dv = [vx-previous_v[0], vy-previous_v[1]]
                scale = min(1., .005*dt/max(math.hypot(*dv), 1e-12))
                previous_v = [previous_v[i]+dv[i]*scale for i in range(2)]
                cmd = self.Twist()
                cmd.linear.x, cmd.linear.y = previous_v
                cmd.angular.z = wz
            sequence, previous_time = self.sequence, now
            self.publish(cmd)
            if settled >= 8:
                return dict(origin=origin, start=start, current=dict(p), target_xy=target,
                            error_m=error, heading_error_deg=math.degrees(heading_error))
        raise RuntimeError("Odometry motion timed out")

    def close(self):
        try:
            return self.stop()
        finally:
            self.node.destroy_node()
            self.ros.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("snapshot", "inspect", "move", "cancel", "stop", "inhibit", "pulse"))
    parser.add_argument("--origin", required=True, help="Saved starting odometry JSON")
    parser.add_argument("--x-m", type=float, default=0.)
    parser.add_argument("--y-m", type=float, default=0.)
    parser.add_argument("--speed", type=float, default=.01)
    parser.add_argument("--max-distance", type=float, default=.35)
    parser.add_argument("--tolerance", type=float, default=.002)
    parser.add_argument("--heading-tolerance-deg", type=float, default=.5)
    parser.add_argument("--cross-track-tolerance", type=float, default=.020)
    parser.add_argument("--cmd-topic", default="/cmd_vel")
    parser.add_argument("--odom-topic", default="/odom")
    parser.add_argument("--reason", default="Motion fault requires driver investigation")
    parser.add_argument("--transport",choices=("onboard","direct"),default="onboard")
    parser.add_argument("--pulse-ms",type=float,default=30.)
    parser.add_argument("--direction",type=int,choices=(-1,1),default=-1)
    parser.add_argument("--namespace",default="")
    args = parser.parse_args(argv)
    if (not all(math.isfinite(v) for v in [args.x_m, args.y_m, args.speed, args.max_distance, args.tolerance])
            or not 0 < args.speed <= .02 or not .0005 <= args.tolerance <= (.01 if args.transport=="onboard" else .003)
            or not math.isfinite(args.heading_tolerance_deg) or not 0<args.heading_tolerance_deg<=5.
            or not math.isfinite(args.cross_track_tolerance) or not .001<=args.cross_track_tolerance<=.03
            or not 0 < args.max_distance <= .5
            or math.hypot(args.x_m, args.y_m) > args.max_distance):
        parser.error("Invalid distance/speed; speed <= 0.02 m/s, travel <= 0.5 m")
    if args.command == "inhibit":
        save(INHIBIT, dict(reason=args.reason, created_unix=time.time()))
        print("AGV_RESULT " + json.dumps(dict(ok=True, motion_inhibited=True, reason=args.reason)), flush=True)
        return 0
    if args.command == "move" and INHIBIT.exists():
        print("AGV_RESULT " + json.dumps(dict(ok=False, error="Motion inhibited after a real motion fault",
                                             inhibit=json.loads(INHIBIT.read_text()))), flush=True)
        return 1
    if args.transport=="onboard":
        from agv_ros_client import call
        try:
            result=call(args)
        except (Exception,KeyboardInterrupt) as exc:
            result=dict(ok=False,error=str(exc) or type(exc).__name__)
        if args.command in ("snapshot","inspect"):
            result["motion_inhibited"]=INHIBIT.exists()
        print("AGV_RESULT "+json.dumps(result),flush=True)
        return 0 if result.get("ok") else 1
    if args.command=="pulse":parser.error("Pulse mode requires onboard transport")
    if args.command == "cancel":
        pid_path = Path(args.origin + ".pid")
        if pid_path.exists():
            pid = int(pid_path.read_text())
            command = Path("/proc/%d/cmdline" % pid)
            if command.exists():
                parts = command.read_bytes().split(b"\0")
                if args.origin.encode() in parts and any(p.endswith(b"agv_distance.py") for p in parts):
                    os.kill(pid, signal.SIGTERM)
                    print("AGV_RESULT " + json.dumps(dict(ok=True, cancelled_pid=pid)), flush=True)
                    return 0
        print("AGV_RESULT " + json.dumps(dict(ok=True, cancelled_pid=None)), flush=True)
        return 0
    drive = None
    result = {"ok": False}
    import fcntl
    # A single controller across origins prevents two experiments racing.
    lock_path = Path("/tmp/lego-angle/controller.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("AGV_RESULT " + json.dumps(dict(ok=False, error="Another experiment controller is active")), flush=True)
        lock.close()
        return 1
    pid_path = Path(args.origin + ".pid")
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.write_text(str(os.getpid()))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        if args.command == "snapshot" and Path(args.origin).exists():
            raise RuntimeError("Origin already exists; use a new run ID")
        origin = None
        if args.command == "move":
            origin = json.loads(Path(args.origin).read_text(encoding="utf-8"))
        drive = OdometryDrive(args)
        if args.command in ("snapshot", "inspect"):
            current = drive.wait_stopped()
            if args.command == "snapshot":
                save(args.origin, current)
            result = dict(ok=True, origin=current, current=current, motion_inhibited=INHIBIT.exists())
            if INHIBIT.exists():
                result["inhibit"] = json.loads(INHIBIT.read_text())
        elif args.command == "move":
            result = dict(ok=True, **drive.move(origin, args.x_m, args.y_m))
        else:
            result = dict(ok=True, current=drive.stop(), stop_confirmed=True)
    except (Exception, KeyboardInterrupt) as exc:
        result = dict(ok=False, error=str(exc) or type(exc).__name__)
        if drive is not None:
            result["current"] = drive.current
    finally:
        if drive is not None:
            try:
                stopped = drive.close()
                if stopped is not None:
                    result.update(current_after_stop=stopped, stop_confirmed=True)
            except Exception as exc:
                result.update(ok=False, stop_error=str(exc), stop_confirmed=False)
            if args.command in ("move", "stop") and not result["ok"]:
                save(INHIBIT, dict(reason=result.get("error", result.get("stop_error")), created_unix=time.time()))
            result["trajectory"] = drive.trajectory
            result["commands"] = drive.commands
            save(args.origin + ".last.json", result)
        print("AGV_RESULT " + json.dumps(result), flush=True)
        pid_path.unlink(missing_ok=True)
        lock.close()
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
