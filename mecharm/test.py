from pymycobot import MechArmSocket
import time
# Port 9000 is used by default
mc = MechArmSocket("192.168.128.150",9000)
mc.clear_error_information()
error = mc.get_error_information()
print("robot error:", error)
# if error != 0:
#     mc.sock.close()
#     raise RuntimeError(f"Robot error {error}: resolve the robot state before movement")

res = mc.get_angles()
# mc.send_angles([0,0,0,0,0,0],50)
time.sleep(2)
print(res)
target_coords = [97.1, 5.5, 230.7, -178.52, -4.16, 0.6]
mc.set_gripper_state(0,50,1)
test = mc.solve_inv_kinematics(target_coords,res)
# if mc.get_error_information == 32:
    
print(f"なにこれ{test}")
mc.send_coords(target_coords,50,0)

time.sleep(6)
error = mc.get_error_information()
print(f"エラー：{error}")
time.sleep(2)
res = mc.get_coords()
print(res)
mc.release_all_servos()


# time.sleep(4)
# mc.release_all_servos()