"""Create a separate build of the observed legacy driver. Never edit the source.

The destination must not exist. This script does not stop/start ROS or move AGV.
The generated driver defaults to allow_motion=false and uses a command watchdog.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Expected exactly one occurrence: " + old[:80])
    return text.replace(old, new, 1)


def stage(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or source == destination or source in destination.parents:
        raise ValueError("Use a new staging directory outside the source package")
    cpp = (source / "src/myAGV.cpp").read_text()
    header = (source / "include/myagv_odometry/myAGV.h").read_text()
    if "#define TOTAL_RECEIVE_SIZE (43 - 16)" not in header:
        raise ValueError("This patch is only for the observed 27-byte legacy driver")
    if "buf[2] = x_send;" not in cpp or "boost::asio::buffer(buf)" not in cpp:
        raise ValueError("Unexpected legacy movement format")
    originals = {}
    for relative in ["src/myAGV.cpp", "src/myAGVSub.cpp", "include/myagv_odometry/myAGV.h", "CMakeLists.txt", "package.xml"]:
        originals[relative] = hashlib.sha256((source / relative).read_bytes()).hexdigest()
    # Preserve the complete original package in this staging copy; unrelated
    # user changes remain intact in the original source and installed binary.
    shutil.copytree(source, destination)
    shutil.copy2(Path(__file__).with_name("safe_protocol.hpp"), destination / "include/myagv_odometry/safe_protocol.hpp")
    cpp = once(cpp, '#include "myagv_odometry/myAGV.h"',
               '#include "myagv_odometry/myAGV.h"\n#include "myagv_odometry/safe_protocol.hpp"\n#include <sys/ioctl.h>\n#include <unistd.h>\n#include <cerrno>')
    cpp = once(cpp, 'boost::asio::serial_port sp(iosev, "/dev/ttyAMA2");', 'boost::asio::serial_port sp(iosev);')
    cpp = once(cpp, 'bool MyAGV::init()\n{', '''bool MyAGV::init()
{
    const auto port = this->declare_parameter<std::string>("serial_port", "/dev/ttyAMA2");
    sp.open(port);
    x = this->declare_parameter<double>("initial_x_m", 0.);
    y = this->declare_parameter<double>("initial_y_m", 0.);
    theta = this->declare_parameter<double>("initial_yaw_rad", 0.);
    accumulated_theta = theta * 180.0 / M_PI;''')
    cpp = once(cpp, '    clearSerialBuffer();', '    clearSerialBuffer();\n    writeSpeed(0., 0., 0.);')
    cpp = once(cpp, 'MyAGV::~MyAGV()\n{', '''MyAGV::~MyAGV()
{
    try { if (sp.is_open()) writeSpeed(0., 0., 0.); } catch (...) {}''')
    start = cpp.index('bool MyAGV::readSpeed()')
    end = cpp.index('    int index = 0;', start)
    cpp = cpp[:start] + '''bool MyAGV::readSpeed()
{
    static angle_agv::LegacyParser parser;
    unsigned char chunk[4096];
    int available = 0;
    if (ioctl(sp.native_handle(), FIONREAD, &available) != 0) {
        protocol_fault_ = true;
        writeSpeed(0., 0., 0.);
        return false;
    }
    if (available > 0) {
        const auto count = ::read(sp.native_handle(), chunk, std::min(available, 4096));
        if (count > 0) parser.feed(chunk, static_cast<std::size_t>(count));
        else if (count < 0 && errno != EAGAIN && errno != EINTR) protocol_fault_ = true;
    }
    angle_agv::LegacyParser::Payload payload;
    bool fresh = false;
    unsigned char buf[TOTAL_RECEIVE_SIZE] = {0};
    while (parser.next(payload)) {
        std::copy(payload.begin(), payload.end(), buf);
        fresh = true;
    }
    if (parser.stalled) protocol_fault_ = true;
    if (protocol_fault_) { writeSpeed(0., 0., 0.); return false; }
    if (!fresh) return false;
    last_feedback_ = std::chrono::steady_clock::now();
''' + cpp[end:]
    # RX logging is diagnostic output, not part of the serial/control loop.
    cpp = cpp.replace('RCLCPP_INFO(this->get_logger(), "RX: %s", ss.str().c_str());',
                      'RCLCPP_DEBUG(this->get_logger(), "RX: %s", ss.str().c_str());')
    start = cpp.index('    roll  = (int16_t)')
    end = cpp.index('    last_theta = present_theta;', start) + len('    last_theta = present_theta;')
    cpp = cpp[:start] + '''    // The legacy 27-byte frame has no Euler-angle fields. This is an
    // odometric heading integrated from reported angular speed, not IMU yaw.
    roll = pitch = 0.;
    yaw = accumulated_theta;
''' + cpp[end:]
    start = cpp.index('void MyAGV::writeSpeed(')
    end = cpp.index('\nvoid MyAGV::Publish_Voltage()', start)
    cpp = cpp[:start] + '''void MyAGV::writeSpeed(double movex, double movey, double rot)
{
    const auto packet = angle_agv::command(movex, movey, rot);
    static std::array<unsigned char, 8> previous = {{0,0,0,0,0,0,0,0}};
    static auto sent = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    // Changes, especially zero, are immediate; identical commands refresh at
    // 10 Hz so the 100-Hz loop cannot flood the vehicle's UART.
    if (packet != previous || std::chrono::duration<double>(now-sent).count() >= .1) {
        boost::asio::write(sp, boost::asio::buffer(packet));
        previous = packet;
        sent = now;
    }
}
''' + cpp[end:]
    cpp = once(cpp, '    pub_imu->publish(ImuSensor);', '''    // Absolute orientation is absent in this protocol, not a valid zero pose.
    ImuSensor.orientation_covariance[0] = -1.;
    pub_imu->publish(ImuSensor);''')
    cpp = once(cpp, '    theta = accumulated_theta * M_PI / 180.0;',
               '    theta += vtheta * dt;\n    accumulated_theta = theta * 180.0 / M_PI;')
    start = cpp.index('void MyAGV::execute(')
    end = cpp.index('\n/**', start)
    cpp = cpp[:start] + '''void MyAGV::execute(double linearX, double linearY, double angularZ)
{
    const auto now = std::chrono::steady_clock::now();
    if (protocol_fault_ || std::chrono::duration<double>(now-last_feedback_).count() > .3) {
        linearX = linearY = angularZ = 0.;
    }
    // Sending a stop must never wait for a complete telemetry packet.
    writeSpeed(linearX, linearY, angularZ);
    if (readSpeed()) {
        currentTime = this->get_clock()->now();
        const double dt = std::max(0., std::min(.25, (currentTime-lastTime).seconds()));
        publisherOdom(dt);
        publisherImuSensor();
        Publish_Voltage();
        lastTime = currentTime;
    }
}
''' + cpp[end:]
    header = once(header, 'private:', '''private:
    bool protocol_fault_ = false;
    std::chrono::steady_clock::time_point last_feedback_ = std::chrono::steady_clock::now();''')
    (destination / "src/myAGV.cpp").write_text(cpp)
    (destination / "include/myagv_odometry/myAGV.h").write_text(header)
    (destination / "src/myAGVSub.cpp").write_text(SUBSCRIBER)
    metadata = dict(source=str(source), original_sha256=originals,
                    mode="legacy27_nonblocking_motion_disabled_by_default", source_untouched=True)
    (destination / "angle_driver_build.json").write_text(json.dumps(metadata, indent=2))
    return metadata


SUBSCRIBER = r'''#include "myagv_odometry/myAGV.h"
#include "myagv_odometry/safe_protocol.hpp"
#include <chrono>
#include <cmath>

static double steady_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char* argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<MyAGV>("myagv_odometry_node");
    node->declare_parameter<bool>("allow_motion", false);
    node->declare_parameter<double>("command_timeout_s", .25);
    node->declare_parameter<double>("max_normalized_command", .01);
    const double timeout = node->get_parameter("command_timeout_s").as_double();
    const double limit = node->get_parameter("max_normalized_command").as_double();
    if (!std::isfinite(timeout) || timeout < .05 || timeout > .5 ||
        !std::isfinite(limit) || limit <= 0. || limit > .02) return 2;
    if (!node->init()) return 1;
    angle_agv::CommandGate gate;
    auto sub = node->create_subscription<geometry_msgs::msg::Twist>(
        "cmd_vel", rclcpp::QoS(rclcpp::KeepLast(1)),
        [&](const geometry_msgs::msg::Twist::SharedPtr msg) {
            gate.update(msg->linear.x, msg->linear.y, msg->angular.z, steady_seconds());
        });
    RCLCPP_WARN(node->get_logger(), "Safe legacy driver: motion disabled unless allow_motion=true; normalized commands are not calibrated m/s");
    rclcpp::WallRate rate(100.);
    while (rclcpp::ok()) {
        rclcpp::spin_some(node);
        const auto command = gate.value(steady_seconds(), node->get_parameter("allow_motion").as_bool(), timeout, limit);
        node->execute(command[0], command[1], command[2]);
        rate.sleep();
    }
    node.reset();  // Sends zero while the serial port is still open.
    rclcpp::shutdown();
    return 0;
}
'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.source, args.destination), indent=2))
