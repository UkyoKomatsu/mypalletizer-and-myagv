"""Integration test on a newly created PTY in ROS domain 97, never a real AGV.

Usage: python3 test_virtual_serial.py /path/to/staged/myagv_odometry_node report.json
All velocity commands are namespaced and the driver serial port is this PTY.
"""

import hashlib
import json
import os
from pathlib import Path
import select
import signal
import struct
import subprocess
import sys
import threading
import time
import tty


def main():
    binary, report_path = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    os.environ["ROS_DOMAIN_ID"] = "97"
    import rclpy
    from geometry_msgs.msg import Twist
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
    from rcl_interfaces.srv import SetParameters

    master, slave = os.openpty()
    tty.setraw(slave)
    port = os.ttyname(slave)
    assert port.startswith("/dev/pts/")
    os.set_blocking(master, False)
    running, telemetry = threading.Event(), threading.Event()
    running.set(); telemetry.set()
    received = []

    def simulator():
        buffer = bytearray()
        next_frame = time.monotonic()
        while running.is_set():
            now = time.monotonic()
            if telemetry.is_set() and now >= next_frame:
                data = bytearray(27)
                data[:3] = bytes([128, 128, 128])
                for offset in [3, 5, 7, 9, 11, 13]:
                    data[offset:offset+2] = struct.pack("<H", 10000)
                data[15:18] = bytes([48, 120, 120])
                data[-1] = sum(data[:-1]) & 255
                frame = b"\xfe\xfe" + data
                # Fragmented frames used to block the old driver's stop loop.
                os.write(master, frame[:4]); time.sleep(.001)
                os.write(master, frame[4:13]); time.sleep(.001)
                os.write(master, frame[13:])
                next_frame = now+.08
            readable, _, _ = select.select([master], [], [], .002)
            if readable:
                try:
                    buffer.extend(os.read(master, 4096))
                except BlockingIOError:
                    continue
                while True:
                    start = buffer.find(b"\xfe\xfe")
                    if start < 0:
                        buffer[:] = buffer[-1:]
                        break
                    if start:
                        del buffer[:start]
                    if len(buffer) < 6:
                        break
                    if bytes(buffer[:6]) == b"\xfe\xfe\x01\x00\x01\x02":
                        del buffer[:6]
                        continue  # Existing startup stall-reset command.
                    if len(buffer)<8:
                        break
                    packet = bytes(buffer[:8]); del buffer[:8]
                    if (sum(packet[2:5]) & 255) == packet[5] and packet[6:]==b"\0\0":
                        received.append((time.monotonic(), packet))

    worker = threading.Thread(target=simulator, daemon=True)
    worker.start()
    namespace = "/angle_driver_virtual_%d" % os.getpid()
    report = dict(serial_port=port, ros_domain_id=97, namespace=namespace, physical_hardware_used=False,
                  binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), checks={})
    log_path = report_path.with_suffix(".log")
    log = log_path.open("w")
    process = subprocess.Popen([str(binary), "--ros-args", "-r", "__ns:="+namespace,
                                "-p", "serial_port:="+port], stdout=log, stderr=subprocess.STDOUT)
    node = None
    try:
        rclpy.init()
        node = rclpy.create_node("virtual_serial_verifier", namespace=namespace)
        publisher = node.create_publisher(Twist, "cmd_vel", 1)
        client = node.create_client(SetParameters, "myagv_odometry_node/set_parameters")

        def spin(seconds):
            until = time.monotonic()+seconds
            while time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=.01)
                if process.poll() is not None:
                    raise AssertionError("Mock driver exited: " + log_path.read_text()[-2000:])

        def send(x, seconds):
            until = time.monotonic()+seconds
            while time.monotonic() < until:
                command = Twist(); command.linear.x = x
                publisher.publish(command)
                spin(.04)

        def allow(value):
            if not client.wait_for_service(timeout_sec=5.):
                raise AssertionError("Mock driver's parameter service did not appear")
            request = SetParameters.Request()
            request.parameters = [Parameter(name="allow_motion", value=ParameterValue(
                type=ParameterType.PARAMETER_BOOL, bool_value=value))]
            future = client.call_async(request)
            until = time.monotonic()+3.
            while not future.done() and time.monotonic() < until:
                spin(.01)
            assert future.done() and future.result().results[0].successful

        spin(2.)
        begin = len(received)
        send(-.01, .4)
        initial = received[begin:]
        assert len(initial)>1 and all(p[2:5] == b"\x80\x80\x80" for _, p in initial)
        report["checks"]["motion_disabled_by_default"] = True
        allow(True)
        send(-.01, .2)
        assert any(p[2] == 127 for _, p in received)
        telemetry.clear()
        send(-.01, .08)
        sent_zero = time.monotonic()
        command = Twist(); publisher.publish(command)
        spin(.15)
        zeros = [t for t, p in received if t>=sent_zero and p[2:5] == b"\x80\x80\x80"]
        assert zeros and zeros[0]-sent_zero < .1
        report["checks"]["stop_without_telemetry_latency_s"] = zeros[0]-sent_zero
        telemetry.set(); spin(.25)
        send(-.01, .15)
        last_send = time.monotonic()
        # No further velocity messages: the on-robot watchdog must stop it.
        spin(.4)
        zeros = [t for t, p in received if t>=last_send and p[2:5] == b"\x80\x80\x80"]
        assert zeros and zeros[0]-last_send < .30
        report["checks"]["command_watchdog_latency_s"] = zeros[0]-last_send
        allow(False)
        begin = len(received)
        send(-.01, .2)
        assert all(p[2:5] == b"\x80\x80\x80" for _, p in received[begin:])
        report["checks"]["motion_can_be_disabled"] = True
        report["checks"]["preserves_existing_eight_byte_motion_packets"] = True
        if len(sys.argv)>3:
            node.destroy_publisher(publisher)
            spin(.3)
            pulse_start=len(received)
            pulse = subprocess.run([sys.executable, sys.argv[3], "pulse", "--origin",
                "/tmp/angle_local_virtual_%d/origin.json" % os.getpid(), "--namespace", namespace,
                "--pulse-ms", "30"], capture_output=True, text=True, timeout=15.)
            lines=[line[len("AGV_RESULT "):] for line in pulse.stdout.splitlines() if line.startswith("AGV_RESULT ")]
            assert pulse.returncode==0 and lines, pulse.stderr+"\n"+pulse.stdout
            result=json.loads(lines[-1])
            assert result["stop_confirmed"] and not result["driver_after"]["allow_motion"]
            assert any(packet[2]==127 for _,packet in received[pulse_start:]), "No actual nonzero serial packet from local pulse controller"
            report["checks"]["local_pulse_controller_stops_and_disables"] = True
        if len(sys.argv)>4:
            gateway_log=report_path.with_suffix(".gateway.log").open("w")
            gateway=subprocess.Popen([sys.executable,sys.argv[4],"--script",sys.argv[3],"--namespace",namespace],
                                     stdout=gateway_log,stderr=subprocess.STDOUT)
            try:
                client_path=Path(sys.argv[4]).with_name("agv_distance.py")
                client=subprocess.run([sys.executable,str(client_path),"pulse","--origin",
                    "/tmp/lego-angle/virtual_gateway_%d/origin.json" % os.getpid(),
                    "--namespace",namespace,"--pulse-ms","30"],capture_output=True,text=True,timeout=20.)
                lines=[line[len("AGV_RESULT "):] for line in client.stdout.splitlines() if line.startswith("AGV_RESULT ")]
                assert client.returncode==0 and lines, client.stderr+client.stdout
                receipt=json.loads(lines[-1])
                assert receipt["stop_confirmed"] and not receipt["driver_after"]["allow_motion"]
                report["checks"]["ros_gateway_heartbeat_and_local_pulse"] = True
            finally:
                gateway.send_signal(signal.SIGINT)
                try:gateway.wait(timeout=3.)
                except subprocess.TimeoutExpired:gateway.kill();gateway.wait()
                gateway_log.close()
        report["ok"] = True
    except BaseException as error:
        report.update(ok=False, error=str(error))
        raise
    finally:
        if node is not None:
            node.destroy_node(); rclpy.shutdown()
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=3.)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait()
        running.clear(); worker.join(timeout=1.)
        os.close(master); os.close(slave); log.close()
        report["received_packet_count"] = len(received)
        report_path.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
