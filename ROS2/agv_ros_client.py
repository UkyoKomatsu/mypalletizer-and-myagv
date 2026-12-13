"""Docker-side ROS request/heartbeat client for the on-vehicle controller."""

import json
import time
import uuid


def call(args):
    import rclpy
    from std_msgs.msg import String
    rclpy.init()
    request_id=uuid.uuid4().hex
    node=rclpy.create_node("angle_agv_client_"+request_id[:8],namespace=getattr(args,"namespace",""))
    request_pub=node.create_publisher(String,"angle_agv/request",1)
    heartbeat_pub=node.create_publisher(String,"angle_agv/heartbeat",1)
    result=[]
    def receive(message):
        value=json.loads(message.data)
        if value.get("request_id")==request_id:result.append(value["receipt"])
    subscription=node.create_subscription(String,"angle_agv/result",receive,1)
    try:
        deadline=time.monotonic()+8.
        while time.monotonic()<deadline and (request_pub.get_subscription_count()==0 or heartbeat_pub.get_subscription_count()==0):
            rclpy.spin_once(node,timeout_sec=.05)
        if request_pub.get_subscription_count()==0:raise RuntimeError("Onboard experiment gateway is not connected")
        value=dict(request_id=request_id,command=args.command,origin=str(args.origin),
                   x_m=args.x_m,y_m=args.y_m,speed=args.speed,pulse_ms=args.pulse_ms,direction=args.direction,
                   tolerance=args.tolerance,heading_tolerance_deg=args.heading_tolerance_deg,
                   cross_track_tolerance=args.cross_track_tolerance)
        message=String();message.data=json.dumps(value);request_pub.publish(message)
        heartbeat=String();heartbeat.data=request_id
        deadline=time.monotonic()+(600. if args.command=="move" else 30.);last=0.;last_request=time.monotonic()
        while time.monotonic()<deadline and not result:
            if time.monotonic()-last_request>.5:
                # Same ID: the server replays completed results and never
                # starts a second movement for a repeated active request.
                request_pub.publish(message);last_request=time.monotonic()
            if time.monotonic()-last>.08:
                heartbeat_pub.publish(heartbeat);last=time.monotonic()
            rclpy.spin_once(node,timeout_sec=.02)
        if not result:raise RuntimeError("Onboard motion result timed out; heartbeat stopped")
        return result[-1]
    finally:
        node.destroy_node();rclpy.shutdown()
