import cv2
import numpy as np

# 1. 画像の読み込み（カラーで読み込み、後でグレーに変換）
image_path = 'invalid_mask.png'  # あなたのPNGファイル名に変更してください
img = cv2.imread(image_path)

if img is None:
    print(f"エラー: 画像 '{image_path}' が見つかりません。")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 【追加】白い領域だけを抽出（しきい値処理）
# 200以上の明るい部分（白）を255（完全な白）にし、それ以外を0（黒）にします
# 画像の明るさに合わせて 200 の数値を調整してください（例: 180 や 220 など）
_, white_mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

# 2. エッジ検出（Canny法）※タイポを修正し、対象を white_mask に変更
edges = cv2.Canny(white_mask, 50, 150, apertureSize=3)

# 3. 確率的ハフ変換による直線検知
lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=100, 
                        minLineLength=100, maxLineGap=40)

# 4. 検知した直線を元の画像に描画
if lines is not None:
    print(f"{len(lines)} 本の直線を検出しました。")
    for line in lines:
        x1, y1, x2, y2 = line[0]
        # 元画像に緑色（BGR: 0, 255, 0）、太さ2ピクセルで線を引く
        cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
else:
    print("直線は検出されませんでした。")

# 5. 結果の保存と表示
cv2.imwrite('output_detected.png', img)  # 結果を保存
cv2.imshow('Detected Lines', img)        # 画面に表示
cv2.waitKey(0)
cv2.destroyAllWindows()
