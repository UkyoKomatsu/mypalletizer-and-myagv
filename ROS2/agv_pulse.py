"""Vehicle-local bounded legacy-AGV pulses; no assumption that command=m/s.

Every pulse is followed by zero and stationary feedback. A continuous motion
command is never held while waiting for remote feedback. Default mean travel
speed is at most 10 mm/s. Reverse uses level 1 for 150 ms; forward and lateral
travel use level 2 for at most 400 ms, ending at the first 2-mm displacement.
"""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import select
import sys
import threading
import time

MOTION_INHIBIT = Path.home()/".config/lego-angle/motion_inhibit.json"

def wrap(x):
    return math.atan2(math.sin(x), math.cos(x))


def motion_policy_error(policy, current, x, y, now, *, enabling=False):
    """An incident latch may grant only a short, expiring retreat from a fresh origin."""
    mode = policy.get("mode")
    if mode not in ("retreat_only", "bounded_recovery"):
        return "Vehicle motion inhibited after reported collision"
    try:
        origin = policy["origin"]
        limit = float(policy["max_retreat_m"])
        expires = float(policy["expires_unix"])
        if (not all(math.isfinite(v) for v in [limit, expires, x, y, now])
                or not 0 < limit <= .04 or now >= expires):
            return "Retreat permission expired or invalid"
        if current is None or any(current[k] != origin[k] for k in ("frame_id", "child_frame_id")):
            return "Retreat odometry frame unavailable or changed"
        dx, dy = current["x"]-origin["x"], current["y"]-origin["y"]
        c, s = math.cos(origin["yaw"]), math.sin(origin["yaw"])
        back = -(c*dx+s*dy)
        side = -s*dx+c*dy
        heading = abs(wrap(current["yaw"]-origin["yaw"]))
        if not all(math.isfinite(v) for v in [back, side, heading]):
            return "Retreat odometry is invalid"
        if back < -.001 or back >= limit or abs(side) > .01 or heading > math.radians(.5):
            return "Retreat displacement or heading boundary reached"
        if not enabling:
            if y != 0.:
                return "Lateral motion is not permitted during clearance recovery"
            if -.01 <= x < 0.:
                return None
            if mode == "bounded_recovery" and 0. < x <= .02:
                forward_stop = float(policy["forward_stop_back_m"])
                if not .015 <= forward_stop <= .03 or back <= forward_stop:
                    return "Initial-position forward boundary reached"
                return None
            return "Only minimum-level retreat is permitted"
    except (KeyError, TypeError, ValueError):
        return "Retreat permission is incomplete"
    return None


class LocalDrive:
    def __init__(self, args):
        import rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from rcl_interfaces.srv import GetParameters, SetParameters
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        self.ros, self.Twist = rclpy, Twist
        self.GetParameters, self.SetParameters = GetParameters, SetParameters
        self.Parameter, self.ParameterType, self.ParameterValue = Parameter, ParameterType, ParameterValue
        rclpy.init()
        self.node = rclpy.create_node("angle_vehicle_local_motion", namespace=args.namespace)
        self.prefix = self.node.get_namespace().rstrip("/")
        self.publisher = None
        if args.command in ("pulse", "move", "stop"):
            self.publisher = self.node.create_publisher(Twist, "cmd_vel", 1)
        self.current, self.received = None, 0.
        self.sequence = 0
        self.trajectory, self.commands, self.pulses = [], [], []
        self.subscription = self.node.create_subscription(Odometry, "odom", self.receive,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.get_client = self.node.create_client(GetParameters, self.prefix+"/myagv_odometry_node/get_parameters")
        self.set_client = self.node.create_client(SetParameters, self.prefix+"/myagv_odometry_node/set_parameters")
        self.args, self.lease, self.lease_closed = args, time.monotonic(), False
        self.lease_stop = threading.Event()
        self.lease_thread = None
        if args.lease_stdin:
            def renew():
                # Do not hold Python's buffered stdin lock while exiting: the
                # gateway keeps the pipe open until this process has exited.
                pending = b""
                descriptor = sys.stdin.fileno()
                try:
                    while not self.lease_stop.is_set():
                        if not select.select([descriptor], [], [], .05)[0]:
                            continue
                        data = os.read(descriptor, 1024)
                        if not data:
                            self.lease_closed = True
                            return
                        pending += data
                        while b"\n" in pending:
                            line, pending = pending.split(b"\n", 1)
                            if line.strip() == b"HEARTBEAT":
                                self.lease = time.monotonic()
                        if len(pending) > 1024:
                            self.lease_closed = True
                            return
                except OSError:
                    self.lease_closed = True
            self.lease_thread = threading.Thread(target=renew, daemon=True)
            self.lease_thread.start()

    def receive(self, message):
        p, q, v = message.pose.pose.position, message.pose.pose.orientation, message.twist.twist
        stamp = message.header.stamp.sec+message.header.stamp.nanosec*1e-9
        if self.current and stamp <= self.current["stamp"]:
            return
        data = dict(x=p.x, y=p.y, yaw=math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)),
                    vx=v.linear.x, vy=v.linear.y, wz=v.angular.z, stamp=stamp,
                    frame_id=message.header.frame_id, child_frame_id=message.child_frame_id)
        if not all(math.isfinite(data[k]) for k in ("x","y","yaw","vx","vy","wz","stamp")):
            return
        self.received = time.monotonic()
        self.sequence += 1
        self.current = data
        self.trajectory.append(dict(data, received_monotonic=self.received))

    def spin(self):
        self.ros.spin_once(self.node, timeout_sec=.005)

    def lease_check(self):
        if self.args.lease_stdin and (self.lease_closed or time.monotonic()-self.lease>.35):
            raise RuntimeError("Controller connection lease expired")

    def publish(self, x=0., y=0.):
        if self.publisher is None:
            return
        if x != 0. or y != 0.:
            self.require_motion_permission(x, y)
        msg = self.Twist(); msg.linear.x=x; msg.linear.y=y
        self.publisher.publish(msg)
        self.commands.append(dict(monotonic=time.monotonic(), normalized_x=x, normalized_y=y))

    def rpc(self, client, request):
        if not client.wait_for_service(timeout_sec=3.):
            raise RuntimeError("Safe driver parameter service unavailable")
        future = client.call_async(request)
        deadline = time.monotonic()+3.
        while not future.done() and time.monotonic()<deadline:
            self.spin()
        if not future.done() or future.result() is None:
            raise RuntimeError("Safe driver parameter response timed out")
        return future.result()

    def driver_info(self):
        req = self.GetParameters.Request()
        req.names = ["allow_motion", "command_timeout_s", "max_normalized_command"]
        response = self.rpc(self.get_client, req)
        values = response.values
        if len(values)!=3 or values[0].type != self.ParameterType.PARAMETER_BOOL:
            raise RuntimeError("Expected the verified safe driver, not the vendor driver")
        return dict(allow_motion=values[0].bool_value, command_timeout_s=values[1].double_value,
                    max_normalized_command=values[2].double_value)

    def require_motion_permission(self, x=0., y=0., *, enabling=False):
        if not MOTION_INHIBIT.exists():
            return
        try:
            policy = json.loads(MOTION_INHIBIT.read_text())
        except (OSError, ValueError):
            raise RuntimeError("Vehicle motion inhibited: unreadable motion policy")
        error = motion_policy_error(policy, getattr(self, "current", None), x, y, time.time(), enabling=enabling)
        if error:
            raise RuntimeError(error)
        if time.monotonic()-self.received > .25:
            raise RuntimeError("Retreat odometry is stale")

    def enable(self, enabled):
        if enabled:
            self.require_motion_permission(enabling=True)
        request = self.SetParameters.Request()
        request.parameters = [self.Parameter(name="allow_motion", value=self.ParameterValue(
            type=self.ParameterType.PARAMETER_BOOL, bool_value=enabled))]
        response = self.rpc(self.set_client, request)
        if not response.results or not response.results[0].successful:
            raise RuntimeError("Driver rejected allow_motion update")

    def stopped(self, send_zero=False):
        samples, sequence, last_send = [], self.sequence, 0.
        deadline = time.monotonic()+8.
        while time.monotonic()<deadline:
            now = time.monotonic()
            if send_zero and now-last_send>.05:
                self.publish(); last_send=now
            self.spin()
            if now-self.received>.25:
                samples.clear()
                continue
            if self.sequence==sequence:
                continue
            sequence=self.sequence
            p=self.current
            if math.hypot(p["vx"],p["vy"])>.003 or abs(p["wz"])>.03:
                samples.clear(); continue
            samples.append(dict(p)); samples=samples[-8:]
            if len(samples)==8 and all(math.hypot(s["x"]-samples[0]["x"],s["y"]-samples[0]["y"])<.001 for s in samples):
                return dict(p)
        raise RuntimeError("Stationary feedback not confirmed")

    def pulse(self, x, y, duration, stopped_before=None, stop_after_m=None, velocity_limit=.18):
        self.require_motion_permission(x, y)
        self.lease_check()
        before = self.stopped(send_zero=True) if stopped_before is None else dict(stopped_before)
        if (time.monotonic()-self.received > .25 or math.hypot(self.current["vx"], self.current["vy"]) > .003
                or math.hypot(self.current["x"]-before["x"],self.current["y"]-before["y"]) > .001):
            raise RuntimeError("Verified stopped pose changed before the next pulse")
        started = time.monotonic()
        try:
            while time.monotonic()-started<duration:
                self.lease_check()
                if time.monotonic()-self.received>.25:
                    raise RuntimeError("Odometry stale during pulse")
                if math.hypot(self.current["vx"],self.current["vy"])>velocity_limit:
                    raise RuntimeError("Unexpected velocity above bounded-pulse limit")
                displacement=math.hypot(self.current["x"]-before["x"],self.current["y"]-before["y"])
                if displacement>.015:
                    raise RuntimeError("Pulse travel exceeded 15 mm; stopped")
                if stop_after_m is not None and displacement>=stop_after_m:
                    break
                self.publish(x,y)
                self.spin()
        finally:
            self.publish()
        after = self.stopped(send_zero=True)
        displacement=math.hypot(after["x"]-before["x"],after["y"]-before["y"])
        receipt=dict(before=before,after=after,duration_s=duration,displacement_m=displacement,
                     stopped_after_s=time.monotonic()-started)
        self.pulses.append(receipt)
        if displacement>.015:
            raise RuntimeError("A single short pulse moved more than 15 mm; stopped")
        return receipt

    def move(self, origin, x, y):
        start=self.stopped()
        if any(start[k]!=origin[k] for k in ("frame_id","child_frame_id")):
            raise RuntimeError("Odometry frame changed")
        c,s=math.cos(origin["yaw"]),math.sin(origin["yaw"])
        target=(origin["x"]+c*x-s*y, origin["y"]+s*x+c*y)
        distance=math.hypot(target[0]-start["x"],target[1]-start["y"])
        if distance>self.args.max_distance:
            raise RuntimeError("Travel limit exceeded before motion")
        initial_vector=(target[0]-start["x"],target[1]-start["y"])
        if abs(y)>1e-9:
            raise RuntimeError("Angle experiments only support longitudinal base travel")
        initial_long=c*initial_vector[0]+s*initial_vector[1]
        best=abs(initial_long); no_progress=0
        deadline=time.monotonic()+max(30.,distance/min(self.args.speed,.002)*2.+30.)
        self.enable(True)
        p=start
        while time.monotonic()<deadline:
            self.lease_check()
            dx,dy=target[0]-p["x"],target[1]-p["y"]
            error=math.hypot(dx,dy)
            longitudinal=c*dx+s*dy
            cross_track=-s*dx+c*dy
            heading=abs(wrap(p["yaw"]-origin["yaw"]))
            if heading>math.radians(self.args.heading_tolerance_deg):
                raise RuntimeError("Heading drift exceeded configured limit")
            if abs(cross_track)>self.args.cross_track_tolerance:
                raise RuntimeError("Cross-track drift exceeded compensated travel window")
            if abs(longitudinal)<=self.args.tolerance:
                return dict(origin=origin,start=start,current=p,target_xy=target,error_m=error,
                            longitudinal_error_m=longitudinal,cross_track_error_m=cross_track,
                            arrival_basis="longitudinal_with_bounded_cross_track_compensation",
                            heading_error_deg=math.degrees(heading),transport="onboard_bounded_pulses")
            if longitudinal*initial_long<0.:
                raise RuntimeError("Passed target outside tolerance; no automatic reversal")
            if math.hypot(p["x"]-start["x"],p["y"]-start["y"])>self.args.max_distance+.005:
                raise RuntimeError("Measured distance limit exceeded")
            vx,vy=(.02 if longitudinal>0 else -.01),0.
            # Real stopped-start tests: 30 ms produced no measurable travel;
            # 150 ms produced 0.7--2.5 mm. Recheck stopped odometry after every
            # pulse; never extend a pulse while waiting for progress.
            # Forward level 1 and 150-ms level 2 did not move this vehicle.
            # A first-motion diagnostic at level 2 moved 4.9 mm and stopped
            # after the 2-mm feedback threshold, at 390 ms. Keep this bounded.
            stronger = vx>0 or vy!=0
            duration=.4 if stronger else .15
            receipt=self.pulse(vx,vy,duration,stopped_before=p,
                               stop_after_m=.002 if stronger else None,velocity_limit=.06 if stronger else .04)
            p=receipt["after"]
            if abs(longitudinal)<best-.0002:
                best=abs(longitudinal);no_progress=0
            else:
                no_progress+=1
            if no_progress>4:
                raise RuntimeError("No measurable progress after bounded pulses")
            # Limit average progress; individual pulse peak speed is logged separately.
            pause=max(0.,receipt["displacement_m"]/self.args.speed-receipt["stopped_after_s"])
            until=time.monotonic()+pause
            while time.monotonic()<until:
                self.lease_check();self.spin()
        raise RuntimeError("Bounded motion timed out")


def main():
    import fcntl
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("snapshot","inspect","pulse","move","stop"))
    p.add_argument("--origin",required=True,type=Path)
    p.add_argument("--x-m",type=float,default=0.)
    p.add_argument("--y-m",type=float,default=0.)
    p.add_argument("--speed",type=float,default=.01)
    p.add_argument("--max-distance",type=float,default=.35)
    p.add_argument("--tolerance",type=float,default=.002)
    p.add_argument("--heading-tolerance-deg",type=float,default=.5)
    p.add_argument("--cross-track-tolerance",type=float,default=.020)
    p.add_argument("--pulse-ms",type=float,default=30.)
    p.add_argument("--direction",type=int,choices=(-1,1),default=-1)
    p.add_argument("--lease-stdin",action="store_true")
    p.add_argument("--namespace",default="")
    a=p.parse_args()
    if (not all(math.isfinite(v) for v in [a.x_m,a.y_m,a.speed,a.max_distance,a.tolerance,a.pulse_ms,a.heading_tolerance_deg,a.cross_track_tolerance])
            or not 0<a.speed<=.01 or not .0005<=a.tolerance<=.01 or not 0<a.heading_tolerance_deg<=5.
            or not .001<=a.cross_track_tolerance<=.03
            or not 0<a.max_distance<=.35 or not 10<=a.pulse_ms<=150):
        p.error("Invalid bounded-motion parameters")
    a.origin.parent.mkdir(parents=True,exist_ok=True)
    lock=(a.origin.parent/"local_motion.lock").open("w")
    # Also take a vehicle-wide lock, independent of experiment/run IDs.
    global_lock=Path("/tmp/angle_vehicle_motion.lock").open("w")
    fcntl.flock(global_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    drive=None; result=dict(ok=False)
    def interrupt(*unused): raise KeyboardInterrupt()
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,interrupt)
    try:
        drive=LocalDrive(a)
        info=drive.driver_info()
        if not 0<info["command_timeout_s"]<=.3 or info["max_normalized_command"]>.02:
            raise RuntimeError("Safe driver limits differ from verified settings")
        current=drive.stopped()
        if a.command=="snapshot":
            if a.origin.exists():raise RuntimeError("Origin already exists")
            a.origin.write_text(json.dumps(current))
            result=dict(ok=True,origin=current,current=current,driver=info)
        elif a.command=="inspect":result=dict(ok=True,origin=current,current=current,driver=info)
        else:
            deadline=time.monotonic()+5.
            while drive.publisher.get_subscription_count()==0 and time.monotonic()<deadline:
                drive.spin()
            if drive.publisher.get_subscription_count()==0:
                raise RuntimeError("Velocity command subscriber did not match")
            if drive.node.count_publishers(drive.prefix+"/cmd_vel")>1:raise RuntimeError("Other velocity publisher is active")
            if a.command=="pulse":
                drive.enable(True)
                result["driver_enabled"]=drive.driver_info()
                pulse=drive.pulse(a.direction*.01,0.,a.pulse_ms/1000.)
                result.update(ok=True,origin=current,current=pulse["after"],pulse=pulse)
            elif a.command=="move":
                if info["max_normalized_command"] < .02:
                    raise RuntimeError("This vehicle needs the verified level-2 command profile for forward travel")
                origin=json.loads(a.origin.read_text())
                result=dict(ok=True,**drive.move(origin,a.x_m,a.y_m))
            else:result=dict(ok=True,current=drive.stopped(send_zero=True))
    except (Exception,KeyboardInterrupt) as exc:
        result=dict(ok=False,error=str(exc) or type(exc).__name__)
    finally:
        if drive is not None:
            if drive.publisher is not None:
                try:
                    drive.publish()
                    drive.enable(False)
                    result["current_after_stop"]=drive.stopped(send_zero=True)
                    result["stop_confirmed"]=True
                    result["driver_after"]=drive.driver_info()
                except Exception as exc:result.update(ok=False,stop_error=str(exc),stop_confirmed=False)
            result.update(trajectory=drive.trajectory,commands=drive.commands,pulses=drive.pulses)
            drive.lease_stop.set()
            if drive.lease_thread is not None:
                drive.lease_thread.join(timeout=.2)
            drive.node.destroy_node();drive.ros.shutdown()
        a.origin.with_suffix(".last.json").write_text(json.dumps(result,indent=2))
        print("AGV_RESULT "+json.dumps(result),flush=True)
        global_lock.close();lock.close()
    return 0 if result["ok"] else 1


if __name__=="__main__":sys.exit(main())
