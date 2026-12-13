"""ROS gateway for the vehicle-local pulse controller. Does not publish cmd_vel.

Requests and results use JSON on String topics. Each request has a random ID;
motion requires that ID's heartbeat. Losing Docker connectivity closes the
child's stdin lease, making it stop locally and disable the driver.
"""

import argparse
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script",type=Path,default=Path(__file__).with_name("agv_pulse.py"))
    parser.add_argument("--namespace",default="")
    args=parser.parse_args()
    if not args.script.is_file():raise ValueError("Local controller script is missing")
    import rclpy
    from std_msgs.msg import String
    rclpy.init()
    node=rclpy.create_node("angle_agv_gateway",namespace=args.namespace)
    publisher=node.create_publisher(String,"angle_agv/result",1)
    state={"child":None,"id":None,"origin":None,"heartbeat":0.,"last_send":0.,"lease_closed":False}
    completed={}

    def reply(request_id,receipt):
        response=String();response.data=json.dumps(dict(request_id=request_id,receipt=receipt))
        publisher.publish(response)
        completed[request_id]=receipt
        while len(completed)>32:completed.pop(next(iter(completed)))

    def close_lease():
        state["lease_closed"]=True
        child=state["child"]
        if child is not None and child.stdin is not None and not child.stdin.closed:
            try:child.stdin.close()
            except (OSError,BrokenPipeError):pass

    def request(message):
        request_id=None
        try:
            value=json.loads(message.data)
            request_id=value["request_id"]
            if not isinstance(request_id,str) or len(request_id)!=32 or any(c not in "0123456789abcdef" for c in request_id):
                raise ValueError("Invalid request ID")
            if request_id in completed:
                reply(request_id,completed[request_id]);return
            command=value["command"]
            origin=Path(value["origin"]).resolve()
            roots=[Path("/tmp/lego-angle"),Path("/home/er/myagv_ros2/work/codex-safe-driver")]
            if not any(root in origin.parents for root in roots):raise ValueError("Origin path is outside experiment storage")
            if command=="cancel":
                matches=state["child"] is not None and str(origin)==state["origin"]
                if matches:close_lease()
                reply(request_id,dict(ok=True,cancelled=matches));return
            if state["child"] is not None:
                if request_id!=state["id"]:reply(request_id,dict(ok=False,error="Another local request is active"))
                return
            if command not in ("snapshot","inspect","pulse","move","stop"):raise ValueError("Unknown action")
            numbers={k:float(value.get(k,default)) for k,default in
                     [("x_m",0.),("y_m",0.),("speed",.01),("pulse_ms",30.),("direction",-1.),
                      ("tolerance",.002),("heading_tolerance_deg",.5),("cross_track_tolerance",.020)]}
            if not all(math.isfinite(v) for v in numbers.values()):raise ValueError("Nonfinite motion argument")
            if numbers["direction"] not in (-1.,1.):raise ValueError("Invalid direction")
            argv=[sys.executable,str(args.script.resolve()),command,"--origin",str(origin),
                  "--x-m",str(numbers["x_m"]),"--y-m",str(numbers["y_m"]),"--speed",str(numbers["speed"]),
                  "--pulse-ms",str(numbers["pulse_ms"]),"--direction",str(int(numbers["direction"])),
                  "--tolerance",str(numbers["tolerance"]),"--heading-tolerance-deg",str(numbers["heading_tolerance_deg"]),
                  "--cross-track-tolerance",str(numbers["cross_track_tolerance"]),
                  "--namespace",args.namespace,"--lease-stdin"]
            child=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            out,err=[],[]
            readers=[threading.Thread(target=lambda:out.append(child.stdout.read()),daemon=True),
                     threading.Thread(target=lambda:err.append(child.stderr.read()),daemon=True)]
            state.update(child=child,id=request_id,origin=str(origin),heartbeat=time.monotonic(),last_send=0.,
                         lease_closed=False,out=out,err=err,readers=readers)
            for reader in readers:reader.start()
        except Exception as exc:
            if request_id:reply(request_id,dict(ok=False,error=str(exc)))
            else:node.get_logger().error("Rejected malformed experiment request")

    def heartbeat(message):
        if message.data==state["id"]:state["heartbeat"]=time.monotonic()

    def timer():
        child=state["child"]
        if child is None:return
        now=time.monotonic()
        if now-state["heartbeat"]>.35:close_lease()
        if child.poll() is None:
            if not state["lease_closed"] and now-state["last_send"]>.05:
                try:
                    child.stdin.write("HEARTBEAT\n");child.stdin.flush();state["last_send"]=now
                except (OSError,BrokenPipeError):close_lease()
            return
        for reader in state["readers"]:reader.join(timeout=.1)
        stdout="".join(state["out"]);stderr="".join(state["err"])
        lines=[line[len("AGV_RESULT "):] for line in stdout.splitlines() if line.startswith("AGV_RESULT ")]
        try:receipt=json.loads(lines[-1]) if lines else dict(ok=False,error=(stderr or stdout)[-2000:])
        except ValueError:receipt=dict(ok=False,error="Invalid local controller result")
        receipt["transport"]="onboard_bounded_pulses"
        reply(state["id"],receipt)
        state.update(child=None,id=None,origin=None)

    request_sub=node.create_subscription(String,"angle_agv/request",request,1)
    heartbeat_sub=node.create_subscription(String,"angle_agv/heartbeat",heartbeat,1)
    ticker=node.create_timer(.02,timer)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        close_lease()
        child=state["child"]
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)
            try:child.wait(timeout=5.)
            except subprocess.TimeoutExpired:child.kill()
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=="__main__":main()
