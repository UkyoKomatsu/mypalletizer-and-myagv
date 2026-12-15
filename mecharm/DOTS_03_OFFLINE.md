# 指示03：水平往復ログとLEGO上面の突起比較

この追加モジュールはオフライン検証用です。通常の把持プログラム、既定の補正、アームの高さ下限、AGVの設定は変更していません。コマンド例は実機に接続しません。

## A→B→Aの模擬実行

```powershell
python -B dots_aba_motion.py --mode joint --distance-mm 5 --output out_joint_5
python -B dots_aba_motion.py --mode linear --distance-mm 15 --output out_linear_15
python -B -m unittest -v test_dots_aba_motion
```

5・10・15 mm × 関節補間・直線補間を選べます。試行ごとに新しい出力先を使います。trajectory.jsonl には時刻、指令、関節角、手先位置、誤差、停止理由などを保存し、trajectory.png に XY/YZ/XZ と時系列の高さ誤差を出力します。模擬出力は実測値ではありません。モジュールの run() と capture_existing() は、将来の監督付き試験でレビュー済みのアーム接続から呼ぶための入口です。実機向けの起動コマンドは今回追加していません。

## 保存画像での比較

```powershell
python -B offline_stud_compare_03.py <保存データのディレクトリ>
```

突起方式は候補をすべて拾えるフレームだけを有効とし、欠測も記録します。輪郭法との差は比較値であって、真の中心に対する誤差ではありません。2×2の実画像が確認できない場合、その形状の実画像での結果は未検証です。

## 次回

現地で監督でき、アーム状態・爪の開き・移動経路を確認できてから、短い水平移動を1往復します。下限違反があれば同じ試行を無効にし、再試行のために閾値を緩めません。今回の結果だけで中央把持へは進みません。