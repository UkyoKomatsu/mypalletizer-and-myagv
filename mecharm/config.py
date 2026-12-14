from pathlib import Path

# mecharm/test.py と同じ接続先。RealSense はこのプログラムの実行機に接続する。
ROBOT_IP = "192.168.128.150"
ROBOT_PORT = 9000

# J1〜J6、度。実機で教示した値を入力する。
HOME_ANGLES = 0,0,0,0,0,0
SEARCH_ANGLES = 0, 12.91, -25.4, 0, 97.29, 0
STOW_ANGLES = 0, 12.91, -25.4, -2.63, 97.29, 0

# サーチポーズでのカメラ光学座標 → アームのベース座標。4×4、並進は mm。
# 読み方は README.md の「カメラとグリッパーの校正」を参照。
CAMERA_TO_BASE = None
# Validated rigid wrist-camera calibration; None uses the approximate matrix below.
CAMERA_TO_FLANGE_CALIBRATION_FILE = None

# 手先カメラのRGB光学座標 → フランジ座標。
# 2026-12-14ユーザー実測: 通常サーチ時のベース差は前(+X)43、下(-Z)39 mm。
# 左右(Y)は未計測のため0 mmを仮定。SEARCH_ANGLESのFK姿勢
# RPY [-180, 5.19, 180]度を使い、R_search.T @ [43, 0, -39]で並進を換算。
# 回転は従来の概算のまま。並進の実測だけで校正済みとは扱わない。
# CAMERA_TO_BASE がある場合は、そちらを使用する。
CAMERA_TO_FLANGE = [
    [0.03080486, 0.99685139, 0.07306413, -39.29581687],
    [-0.99914027, 0.02868151, 0.02993493, 0.0],
    [0.02774509, -0.07392346, 0.99687789, 42.72983473],
    [0.0, 0.0, 0.0, 1.0],
]

# フランジ原点から、爪の先端どうしの中点までの XYZ、mm。フランジ +Z は爪先側。
# 2026-12-14ユーザー実測: 写真①の先端座標原点から、開口時の最下端③まで120 mm。
# ①と③は工具軸上として扱う。閉口時の寸法は未計測。以前の140 mmを置き換える。
GRIPPER_TIP_FROM_FLANGE_MM = [0.0, 0.0, 120.0]
# 装着済みの爪を開いた状態でステレオ測定した、左右の爪先中点の RGB 光学 XYZ [mm]。
# 爪や後付けパーツを変更したら、接触面の中点に合わせて取り直す。
# 旧測定の記録。統一後の本処理は取付行列と上の爪先寸法から導出し、この値を併用しない。
GRIPPER_CENTER_IN_COLOR_MM = [2.34, 17.23, 94.09]
# Legacy single-pose values retained for old records; unified geometry does not apply them.
CENTER_SURVEY_OFFSET_MM = [17.456, -7.126, 6.178]
CENTER_SURVEY_YAW_OFFSET_DEG = 9.465
CENTER_APPROACH_JOINT_BIAS_DEG = [-1.27, -1.19, -1.38, -0.96, -0.49, 0.56]
CENTER_APPROACH_CLEARANCE_MM = 24.0
# 下降中に実測した横流れを、接近時の目標 XY にあらかじめ織り込む [mm]。
CENTER_APPROACH_LEAD_XY_MM = [-0.9, 1.4]
# 下降の指令値に加える停止位置の校正値 [mm]。爪先の Z にだけ加える。
CENTER_DESCENT_Z_BIAS_MM = 3.7
# 爪が閉じる方向はフランジの "x" または "y"。
GRIPPER_CLOSING_AXIS = "y"
# LEGO の "long"（長辺方向）または "short"（短辺方向）から挟む。
GRIPPER_CLOSE_DIRECTION = "short"
GRASP_TIP_DEPTH_MM = 20.0

# 既存の把持姿勢とフランジ補正を使う場合は両方に値を設定する。
# LEGO の長辺がベース X 軸と平行のときのフランジ姿勢 [Rx, Ry, Rz]、度。
GRASP_RPY_DEG = None
# 同じ姿勢での LEGO 上面中心からフランジ原点までの差 [dx, dy, dz]、mm。
GRASP_OFFSET_MM = None

# 自動把持では LEGO 上面から爪先までの接近時クリアランス、mm。
APPROACH_HEIGHT_MM = 35.0
MOVE_SPEED = 15
LINEAR_SPEED = 8
MOTION_TIMEOUT_S = 20.0

# 既存の mechArm のテストと同じ適応型グリッパーを想定。
GRIPPER_TYPE = 1
GRIPPER_SPEED = 30
GRIPPER_OPEN_VALUE = 100
GRIPPER_CLOSE_VALUE = 20

TARGET_COLOR = "yellow"
TARGET_SHAPE = "LEGO_2_4"
TARGET_COLORS = ("red", "blue", "yellow", "green")
TARGET_SHAPES = ("LEGO_2_2", "LEGO_2_4")
# 2026-12-13 ユーザー実測: J1 は車体中心より約110 mm前方。
# 左右は中央線上と仮定。Z=0 は未計測の代用で、平面内のヨー補償には影響しない。
ANGLE_ARM_ORIGIN_AGV_MM = [110.0, 0.0, 0.0]
ANGLE_ARM_ORIGIN_NOTE = "X approximately +110 mm reported by user; Y assumed centered; Z unmeasured (unused in planar yaw correction)"
YOLO_MODEL = Path(__file__).resolve().with_name("best.pt")
YOLO_CONFIDENCE = 0.60
YOLO_IOU = 0.45
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
SEARCH_TIMEOUT_S = 15.0
