# Legacy myAGV driver investigation

2026-12-12 status: the separate build passed virtual-serial tests in Docker and
on the vehicle's ARM computer. On ARM, the observed zero-command latency with
telemetry absent was about 5.3 ms and the command watchdog about 208 ms. These
are virtual-serial timings, not physical braking measurements. The runtime was
switched while stationary and verified with `allow_motion=false`; odometry did
not change across that switch. Original source hashes were verified unchanged.
No additional floor travel was performed. The command-to-speed calibration and
actual stopping distance remain unverified, so experiment motion is inhibited.

This is a separate, motion-disabled build of the **observed 27-byte legacy**
driver. It does not patch the original source or replace its installed binary.
`stage_driver.py` checks the input format and records SHA-256 hashes before
copying the package to a new staging directory. Existing source edits are kept.

The real driver used `TOTAL_RECEIVE_SIZE=(43-16)` but still read Euler angles
from offsets 26 through 31. The 27-byte frames captured from this vehicle do
not contain those fields. The staged driver does not fabricate absolute IMU
orientation; it marks that orientation unavailable. Odometric heading is
integrated from the reported angular rate. That heading is not an independent
measurement and can drift.

Other changes:

- Serial input is buffered without waiting for a complete packet. Partial and
  corrupt packets cannot block command processing.
- Changed commands, including zero, are sent immediately. Identical commands
  refresh at 10 Hz rather than flooding the UART from the 100-Hz loop.
- Motion packets preserve the original driver's eight-byte write, including
  two trailing zeros. Six-byte SDK framing is not assumed compatible. A first
  six-byte build sent valid-looking data but produced no recorded movement;
  the eight-byte form is the format previously used on this physical vehicle.
- A 250-ms command watchdog runs on the vehicle, independently of Docker.
- Missing telemetry for 300 ms and stall/overrun faults send zero.
- Velocity subscription keeps only the latest message.
- `allow_motion` defaults to **false**. Current experimental motion remains
  inhibited separately in `ROS2/.angle-runtime/motion_inhibit.json`.

The legacy command encoder truncates `command*100` to an integer. Values below
0.01 become zero. A command value of 0.01 must **not** be assumed to produce
0.01 m/s: the observed vehicle reported up to about 0.11 m/s in the failed
20-mm test. This patch does not establish the command-to-speed calibration.
Passing the mock tests does not establish safe low-speed floor motion.

## Offline and virtual-serial checks

```bash
# Run in ROS 2 Galactic Docker. No connection to the physical serial port.
g++ -std=c++14 -Wall -Wextra -D_GLIBCXX_ASSERTIONS -fsanitize=undefined \
  -IROS2/driver_safety ROS2/driver_safety/test_protocol.cpp -o /tmp/protocol-check
/tmp/protocol-check

# SOURCE is the existing legacy myagv_odometry package; STAGING must be new.
python3 ROS2/driver_safety/stage_driver.py SOURCE STAGING
colcon build --base-paths STAGING --build-base BUILD --install-base INSTALL \
  --packages-select myagv_odometry
python3 ROS2/driver_safety/test_virtual_serial.py \
  INSTALL/myagv_odometry/lib/myagv_odometry/myagv_odometry_node report.json
```

The integration test creates its own PTY and uses ROS domain 97 and a unique
namespace. It tests fragmented telemetry, default motion denial, explicit
zero during a telemetry outage, command timeout, and disabling motion again.
It cannot open the physical AGV port. Measured virtual-serial timings are not
physical stopping distances or proof of successful low-speed travel.

The installed vendor driver is retained for rollback. Do not run two serial
owners simultaneously. A runtime switch requires a confirmed stationary base,
terminating only the old odometry process, and starting this separate build
with `allow_motion=false`. Preserve the starting odometry with `initial_x_m`,
`initial_y_m`, and `initial_yaw_rad`. Other launch components need not be stopped.

The original C++ package identifies its license as BSD-3-Clause and retains
its original source notices in the staged copy.

`activate_stopped_driver.py` verifies a matching virtual-test binary hash,
fresh stationary odometry, no active velocity publisher, and the exact old
process executable. It saves the previous command and odometry, replaces only
that process, checks `allow_motion=false`, and confirms stationary odometry
again. It never publishes a velocity or automatically enables the new driver.
The old startup launch remains unchanged; after a reboot it still selects the
old binary unless the startup is deliberately updated later.
