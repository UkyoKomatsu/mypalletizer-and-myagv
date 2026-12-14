# 手先カメラの座標変換と姿勢間の確認

座標はmm、同次座標は列ベクトルで扱う。カメラはJ6と一緒に回る取付を対象とする。

```text
T_base_camera = T_base_flange(current_pose) @ T_flange_camera
point_base = T_base_camera @ point_camera
```

`ArmController.camera_at_pose()` をサーチ計画、中央位置の計算、通常の位置変換、
接近画像補正で共有する。カメラ取付変換は観測ごとに作り変えない。
IMUは撮影前の姿勢合わせと、画像内で水平面を扱うための重力方向に使う。
旧 `CENTER_SURVEY_OFFSET_MM` と `CENTER_SURVEY_YAW_OFFSET_DEG` は履歴用に残すが、
統一した座標変換へは適用しない。

`config.CAMERA_TO_FLANGE_CALIBRATION_FILE` がNoneなら従来の概算行列を共通利用する。
行列を統一しただけでは校正精度を証明できないため、次の確認を先に行う。

## 同じLEGOを動かさずに確認する

`camera_consistency.py plan` は逆運動学を確認するだけで動かさない。
`collect --execute` は爪が開いていることを確認して上方へ退避し、14姿勢で
RGB-D中心点・静止時IMU・実測フランジ姿勢・関節角と元画像を記録する。
爪は閉じず、AGV移動指令も発行しない。`--agv-check` ではDocker経由で
AGVの無効状態と収集前後のオドメトリを確認する。
校正用の取得では、IMU静止判定に通らない窓を記録し、停止を再確認して最大3窓まで
読み直す。加速度の判定閾値は変えず、通らないまま画像の位置推定へ進まない。
移動状態の応答欠落では先に停止を確認して、上方の撮影姿勢だけ最大3回まで再試行する。
高さ等の安全判定失敗には適用しない。中断した収集は同じ設定とAGV位置を確認して
`collect --execute --resume` で続けられ、取得済み観測と失敗履歴を保全する。

先に決めた11姿勢で、固定したLEGO中心と一つの剛体カメラ取付変換を推定する。
残り3姿勢は推定に使わず確認に残す。並進だけなど、取付変換を識別できない
姿勢の組み合わせはヤコビアンの退化判定で拒否する。

```powershell
python camera_consistency.py plan --output camera_check --base-pose X Y Z Rx Ry Rz
python camera_consistency.py collect --execute --agv-check --output camera_check --base-pose X Y Z Rx Ry Rz
python camera_consistency.py fit --output camera_check
```

確認画像が全て取得でき、全姿勢間のXY差が3 mm以内、高さの範囲が2 mm以内、
未使用姿勢の推定誤差が3 mm以内、変換した重力方向の広がりが3°以内の場合だけ
候補ファイルの `validated` をtrueにする。失敗した確認画像は除外して合格にしない。
`camera_mount_candidate.json`、`validation_report.json`、CSVとグラフを出力する。
この試験は姿勢間の整合性であり、独立した外部計測による絶対精度の証明ではない。
検証した姿勢の範囲も記録し、0～90°全域での性能を保証したとは扱わない。

確認を通ったJSONだけを `CAMERA_TO_FLANGE_CALIBRATION_FILE` へ設定する。
未確認の候補は読み込めない。角度実験の旧参照ファイルは、混在した旧変換方式と
区別するため拒否する。校正行列を変えた場合も参照を取り直す。
手先カメラの実行では、姿勢間確認を通った行列を読み込むまで爪を閉じない。
開放や上方の校正用移動は可能。読み込み後に行列を差し替えても閉じる操作は拒否する。

## 下降処理

`arm_controller.py` の `pick_centered()` が接近後の位置を確認してから下降する。
既定の `tool-z` は工具座標Zを1回指定し、検証用の `joint` は事前に経路を計算して
関節目標を1回送る。どちらも取得した爪先座標の横ずれを判定し、把持前の
位置・高さ・姿勢の確認を通るまで閉じない。SDK読取りに遅れがあるため、
移動中サンプル数と最初の読取りまでの時間を保存し、停止後の一致だけで
移動経路の直線性を保証しない。
