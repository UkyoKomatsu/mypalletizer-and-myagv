# -*- coding: utf-8 -*-
"""RealSense D435: 未計測領域から直線候補をリアルタイム検出する単一ファイル。

準備（Python 3.11等、通常のGUI付きPythonを使用）:
    python -m pip install numpy opencv-python pyrealsense2
実行:
    python realsense_invalid_hough.py
カメラなしのデモ:
    python realsense_invalid_hough.py --demo
保存したZ16を表示:
    python realsense_invalid_hough.py --raw depth_Depth.raw
    メタデータCSVがあれば解像度を読み取る。換算係数は推測しない。
    係数が分かる場合だけ --depth-scale 0.0001 などを指定する。
テスト（カメラ・表示画面は不要）:
    python realsense_invalid_hough.py --self-test

画面: Depth / 元のinvalid_mask / ハフ変換の入力 / 直線重畳表示 / 数値表。
HoughLinesPの生データは(x1,y1,x2,y2)。投票配列そのものではない。
角度・長さ・rho・thetaは端点から計算する派生値。画素単位であり3D位置ではない。
Sまたは画面のSAVEボタンで、表示フレームのDepth・マスク・入力・全線分・設定を保存。
表示中の自動保存はしない。Pで静止、[ / ]で数値表のページ切替、Q/ESCで終了。

Depthの値0を未計測とする。穴埋め・Depth平滑化・小欠損の除去はしない。
境界抽出は検出用の別画像に対してのみ行う。検出した線は障害物の確定結果ではない。
20cmでの測距やレーザー由来の欠損だけの低減を保証するものではない。
Advanced Modeが無効なら接続時に有効化（再認識あり）。終了時は変更した設定の復元を試みる。
Advanced Mode自体は有効のまま。強制終了や抜線では復元できない場合がある。

参照:
 https://docs.opencv.org/4.x/d6/d10/tutorial_py_houghlines.html
 https://github.com/realsenseai/librealsense/blob/master/wrappers/python/examples/python-rs400-advanced-mode-example.py
 https://dev.realsenseai.com/docs/tuning-depth-cameras-for-best-performance/
"""
from __future__ import annotations

# ===== ここを変更して撮影・検出条件を調整してください =====
CAMERA_SERIAL = None           # 複数台接続時だけシリアル番号を文字列で指定
WIDTH, HEIGHT, FPS = 640, 480, 30
EMITTER_ENABLED = True
LASER_POWER_MW = 60.0           # 調整開始値。低出力ほど良いとは限らない
AUTO_EXPOSURE = True
EXPOSURE_US = 5000.0            # AUTO_EXPOSURE=Falseのときだけ適用
GAIN = 16.0                    # AUTO_EXPOSURE=Falseのときだけ適用
DEPTH_UNITS_M = 0.0001          # 1保存値=0.1mm。Noneなら既存値を維持
DISPARITY_SHIFT = 0             # カメラ・距離に合わせて調整。Noneなら既存値を維持

HOUGH_SOURCE = 'boundary'      # 'boundary':欠損の境界 / 'mask':欠損全体
HOUGH_RHO_PX = 1.0
HOUGH_THETA_DEG = 1.0
HOUGH_THRESHOLD = 35           # 投票しきい値
HOUGH_MIN_LENGTH_PX = 60
HOUGH_MAX_GAP_PX = 8
HOUGH_ROI = None               # 例:(100,80,550,350)。右・下端を含まない。Noneなら全体
IGNORE_BORDER_PX = 3           # 検出入力のみ画像端を除外。Depth・元のマスクは保持
DRAW_MAX_LINES = 200           # 重畳表示だけの上限。検出結果・保存は全線分
PRINT_RAW_LINES = False        # Trueなら端末にも端点の配列を出力
CONSOLE_INTERVAL_SEC = 1.0

DEPTH_DISPLAY_NEAR_M = 0.10
DEPTH_DISPLAY_FAR_M = 0.60
PANEL_WIDTH = 400              # 解像度を変えても、表示だけこの幅に縮小
TABLE_PAGE_SIZE = 14
ENABLE_TRACKBARS = True        # 検出条件をライブ調整する小窓
SAVE_DIRECTORY = 'hough_captures'  # このPythonファイルの横。絶対パスにも変更可能
SETTLE_FRAMES = 20
RESTORE_CAMERA_SETTINGS = True
# ========================================================

import argparse
import copy
import csv
from dataclasses import dataclass, asdict
from datetime import datetime
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import time
import uuid

try:
    import cv2
    import numpy as np
except ImportError as error:
    raise SystemExit('必要なライブラリを入れてください: python -m pip install numpy opencv-python') from error

VERSION = '1.0.0'
WINDOW = 'D435 - Invalid depth Hough lines'
CONTROLS = 'Hough controls'


@dataclass
class HoughSettings:
    source: str = HOUGH_SOURCE
    rho_px: float = HOUGH_RHO_PX
    theta_deg: float = HOUGH_THETA_DEG
    threshold: int = HOUGH_THRESHOLD
    min_length_px: int = HOUGH_MIN_LENGTH_PX
    max_gap_px: int = HOUGH_MAX_GAP_PX
    roi: tuple | None = HOUGH_ROI
    ignore_border_px: int = IGNORE_BORDER_PX


def detect_lines(depth, settings):
    """Return unmodified zero mask, exact Hough input, and raw (N,1,4) output."""
    if depth.ndim != 2 or depth.dtype != np.uint16:
        raise ValueError('Depthは2次元uint16のZ16画像である必要があります。')
    if settings.source not in ('boundary', 'mask'):
        raise ValueError("HOUGH_SOURCEは'boundary'または'mask'にしてください。")
    if (not np.isfinite([settings.rho_px, settings.theta_deg]).all()
            or settings.rho_px <= 0 or not 0 < settings.theta_deg <= 180
            or settings.threshold < 1 or settings.min_length_px < 1
            or settings.max_gap_px < 0 or settings.ignore_border_px < 0):
        raise ValueError('ハフ変換の設定範囲を確認してください。')
    mask = (depth == 0).astype(np.uint8)*255
    if settings.source == 'boundary':
        # 255で外を埋めるため、画面端それ自体を人工的な輪郭にしない。
        inner = cv2.erode(mask, np.ones((3,3), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=255)
        hough_input = cv2.subtract(mask, inner)
    else:
        hough_input = mask.copy()
    h, w = depth.shape
    if settings.roi is not None:
        x0,y0,x1,y1 = map(int, settings.roi)
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f'HOUGH_ROIが画像範囲を超えています。画像は{w}x{h}です。')
        outside = np.ones((h,w), dtype=bool)
        outside[y0:y1,x0:x1] = False
        hough_input[outside] = 0
    b = settings.ignore_border_px
    if b:
        hough_input[:b] = hough_input[-b:] = 0
        hough_input[:,:b] = hough_input[:,-b:] = 0
    # HoughLinesPは入力を変更し得るため、表示・保存用とは別のコピーを渡す。
    lines = cv2.HoughLinesP(hough_input.copy(), settings.rho_px,
                           math.radians(settings.theta_deg), settings.threshold,
                           minLineLength=settings.min_length_px,
                           maxLineGap=settings.max_gap_px)
    raw = (np.empty((0,1,4),dtype=np.int32) if lines is None
           else np.asarray(lines,dtype=np.int32).copy())
    return mask, hough_input, raw


def line_records(raw):
    records = []
    for index, (x1,y1,x2,y2) in enumerate(raw.reshape(-1,4)):
        x1,y1,x2,y2 = map(int,(x1,y1,x2,y2))
        dx,dy = x2-x1,y2-y1
        angle = (math.degrees(math.atan2(dy,dx))+90)%180-90
        # 法線をtheta in [0,pi)へそろえる。rhoは符号付き。
        theta = (math.atan2(dy,dx)+math.pi/2)%math.pi
        rho = x1*math.cos(theta)+y1*math.sin(theta)
        records.append(dict(index=index,x1=x1,y1=y1,x2=x2,y2=y2,
                            length_px=math.hypot(dx,dy),line_angle_deg=angle,
                            derived_rho_px=rho,derived_normal_theta_deg=math.degrees(theta)))
    return records


def intrinsics_dict(i):
    return dict(width=i.width,height=i.height,fx=i.fx,fy=i.fy,ppx=i.ppx,ppy=i.ppy,
                model=str(i.model),coeffs=list(i.coeffs))


class RealSenseSource:
    """Only the Depth stream is needed; parameters and actual units are recorded."""
    def __init__(self):
        self.pipeline = None
        self.streaming = False
        self.original_options = {}
        self.original_shift = None
        self.advanced = None

    def start(self):
        try:
            import pyrealsense2 as rs
        except ImportError as error:
            raise RuntimeError('pyrealsense2を入れてください: python -m pip install pyrealsense2') from error
        self.rs = rs
        devices = [d for d in rs.context().query_devices()
                   if d.supports(rs.camera_info.name) and 'D435' in d.get_info(rs.camera_info.name)]
        if CAMERA_SERIAL:
            devices = [d for d in devices if d.get_info(rs.camera_info.serial_number)==CAMERA_SERIAL]
        if len(devices) != 1:
            raise RuntimeError('D435を1台接続し、RealSense Viewerを終了してください。複数台ならCAMERA_SERIALを指定します。')
        device = devices[0]
        serial = device.get_info(rs.camera_info.serial_number)
        if DISPARITY_SHIFT is not None or DEPTH_UNITS_M is not None:
            advanced = rs.rs400_advanced_mode(device)
            if not advanced.is_enabled():
                print('Advanced Modeを有効にします。カメラの再認識を待ちます。',flush=True)
                advanced.toggle_advanced_mode(True)
                deadline = time.monotonic()+20
                while time.monotonic() < deadline:
                    time.sleep(0.25)
                    candidates = [d for d in rs.context().query_devices()
                                  if d.get_info(rs.camera_info.serial_number)==serial]
                    if candidates and rs.rs400_advanced_mode(candidates[0]).is_enabled():
                        device = candidates[0]
                        break
                else:
                    raise RuntimeError('Advanced Mode切替後に再接続できませんでした。')
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.depth,WIDTH,HEIGHT,rs.format.z16,FPS)
        self.pipeline = rs.pipeline()
        profile = self.pipeline.start(config)
        self.streaming = True
        device = profile.get_device()
        self.sensor = device.first_depth_sensor()
        names = ['emitter_enabled','laser_power','enable_auto_exposure','exposure','gain','depth_units']
        for name in names:
            option = getattr(rs.option,name)
            if self.sensor.supports(option):
                self.original_options[name] = float(self.sensor.get_option(option))
        if DISPARITY_SHIFT is not None:
            self.advanced = rs.rs400_advanced_mode(device)
            table = self.advanced.get_depth_table()
            self.original_shift = int(table.disparityShift)
            low = int(self.advanced.get_depth_table(1).disparityShift)
            high = int(self.advanced.get_depth_table(2).disparityShift)
            if (isinstance(DISPARITY_SHIFT,bool) or int(DISPARITY_SHIFT)!=DISPARITY_SHIFT
                    or not low <= DISPARITY_SHIFT <= high):
                raise ValueError(f'DISPARITY_SHIFTは{low}～{high}の整数です。')
            table.disparityShift = int(DISPARITY_SHIFT)
            self.advanced.set_depth_table(table)
        self.set_option('emitter_enabled',float(EMITTER_ENABLED))
        self.set_option('laser_power',LASER_POWER_MW)
        self.set_option('enable_auto_exposure',float(AUTO_EXPOSURE))
        if not AUTO_EXPOSURE:
            self.set_option('exposure',EXPOSURE_US)
            self.set_option('gain',GAIN)
        if DEPTH_UNITS_M is not None:
            self.set_option('depth_units',DEPTH_UNITS_M)
        actual = {name:float(self.sensor.get_option(getattr(rs.option,name)))
                  for name in self.original_options}
        advanced = rs.rs400_advanced_mode(device)
        self.static_meta = dict(source='realsense_d435',
            serial=serial,device_name=device.get_info(rs.camera_info.name),
            firmware=device.get_info(rs.camera_info.firmware_version),
            intrinsics=intrinsics_dict(profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()),
            sensor_options_at_start=actual,
            actual_disparity_shift=int(advanced.get_depth_table().disparityShift) if advanced.is_enabled() else None,
            advanced_settings=json.loads(advanced.serialize_json()) if advanced.is_enabled() else None,
            auto_exposure_note='Under auto exposure use per_frame_metadata for actual exposure and gain.',
            original_sensor_options=self.original_options,original_disparity_shift=self.original_shift)
        try:self.static_meta['pyrealsense2_version']=importlib.metadata.version('pyrealsense2')
        except importlib.metadata.PackageNotFoundError:self.static_meta['pyrealsense2_version']='unknown'
        for _ in range(SETTLE_FRAMES):self.pipeline.wait_for_frames(5000)
        print('適用済み設定:',json.dumps(actual,ensure_ascii=False),flush=True)

    def set_option(self,name,value):
        option = getattr(self.rs.option,name)
        if not self.sensor.supports(option):raise ValueError(f'{name}はこのカメラで使えません。')
        limits = self.sensor.get_option_range(option)
        value = float(value)
        if not math.isfinite(value) or not limits.min <= value <= limits.max:
            raise ValueError(f'{name}={value}は範囲外です。範囲:{limits.min}～{limits.max}')
        if limits.step:
            value = min(limits.max,max(limits.min,limits.min+round((value-limits.min)/limits.step)*limits.step))
        self.sensor.set_option(option,value)

    def read(self):
        frames = self.pipeline.wait_for_frames(5000)
        frame = frames.get_depth_frame()
        if not frame:raise RuntimeError('Depthフレームがありません。')
        depth = np.asanyarray(frame.get_data()).copy()
        attributes = {}
        for name in ('actual_exposure','gain_level','laser_power','laser_power_mode'):
            enum = getattr(self.rs.frame_metadata_value,name,None)
            if enum is not None and frame.supports_frame_metadata(enum):
                attributes[name] = frame.get_frame_metadata(enum)
        meta = dict(self.static_meta,depth_scale_m=float(frame.get_units()),
                    frame_number=frame.get_frame_number(),timestamp_ms=frame.get_timestamp(),
                    timestamp_domain=str(frame.get_frame_timestamp_domain()),
                    per_frame_metadata=attributes,
                    host_acquired_at=datetime.now().astimezone().isoformat())
        return depth,meta

    def close(self):
        errors = []
        if self.streaming:
            if RESTORE_CAMERA_SETTINGS:
                if self.advanced is not None and self.original_shift is not None:
                    try:
                        table = self.advanced.get_depth_table()
                        table.disparityShift = self.original_shift
                        self.advanced.set_depth_table(table)
                    except Exception as error:errors.append(f'Shift復元: {error}')
                if 'enable_auto_exposure' in self.original_options:
                    try:self.set_option('enable_auto_exposure',0)
                    except Exception as error:errors.append(f'露光復元準備: {error}')
                for name in ('depth_units','emitter_enabled','laser_power','exposure','gain','enable_auto_exposure'):
                    if name in self.original_options:
                        try:self.set_option(name,self.original_options[name])
                        except Exception as error:errors.append(f'{name}復元: {error}')
            try:self.pipeline.stop()
            except Exception as error:errors.append(f'停止: {error}')
            self.streaming = False
        for error in errors:print(error,file=sys.stderr)


class DemoSource:
    def start(self):
        self.number = 0
        self.rng = np.random.default_rng(42)

    def read(self):
        self.number += 1
        depth = np.full((HEIGHT,WIDTH),3000,dtype=np.uint16)
        y = HEIGHT//3+int(5*math.sin(self.number/20))
        depth[30:y,WIDTH//6:WIDTH*5//6] = 2000
        depth[y:y+20,WIDTH//6:WIDTH*5//6] = 0
        depth[HEIGHT//2:HEIGHT*5//6,WIDTH//8:WIDTH//8+15] = 0
        depth[self.rng.random(depth.shape)<0.001] = 0
        return depth,dict(source='synthetic_demo',frame_number=self.number,
            timestamp_ms=time.monotonic()*1000,timestamp_domain='host_monotonic',
            host_acquired_at=datetime.now().astimezone().isoformat(),depth_scale_m=0.0001,
            camera_parameters_applied=False)

    def close(self):pass


class RawSource:
    def __init__(self,path,width,height,scale):
        self.path=Path(path)
        self.width,self.height,self.scale=width,height,scale

    def start(self):
        csv_path=self.path.with_name(self.path.stem+'_metadata.csv')
        self.viewer_metadata={}
        if csv_path.exists():
            with csv_path.open(encoding='utf-8-sig',newline='') as stream:
                fields={r[0].strip():r[1].strip() for r in csv.reader(stream) if len(r)>=2}
            if fields.get('Format','Z16')!='Z16':raise ValueError('対応するRAWはZ16形式のみです。')
            self.width=int(fields.get('Resolution x',self.width))
            self.height=int(fields.get('Resolution y',self.height))
            self.viewer_metadata=fields
        if self.width<1 or self.height<1 or self.path.stat().st_size!=self.width*self.height*2:
            raise ValueError('RAWサイズと解像度が一致しません。--width / --heightを確認してください。')
        self.depth=np.fromfile(self.path,dtype='<u2').reshape(self.height,self.width)

    def read(self):
        return self.depth.copy(),dict(source='saved_raw_static',source_path=str(self.path.resolve()),
            frame_number=int(self.viewer_metadata['Frame Number']) if 'Frame Number' in self.viewer_metadata else None,
            timestamp_ms=float(self.viewer_metadata['Timestamp (ms)']) if 'Timestamp (ms)' in self.viewer_metadata else None,
            viewer_metadata=self.viewer_metadata,depth_scale_m=self.scale,
            dimensions=[self.width,self.height],
            note='Static saved data; display refresh is not camera acquisition FPS.')

    def close(self):pass


def colorize_depth(depth,scale):
    valid=depth>0
    if scale is not None:
        lo,hi=DEPTH_DISPLAY_NEAR_M,DEPTH_DISPLAY_FAR_M
        values=depth.astype(np.float32)*scale
        label=f'Depth  {lo:.2f}-{hi:.2f} m'
    else:
        values=depth.astype(np.float32)
        lo,hi=np.percentile(values[valid],[5,95]) if valid.any() else (0,1)
        if hi<=lo:hi=lo+1
        label='Depth RAW units (scale unknown)'
    grey=np.rint(np.clip((values-lo)/(hi-lo),0,1)*255).astype(np.uint8)
    colored=cv2.applyColorMap(grey,cv2.COLORMAP_TURBO)
    colored[~valid]=0
    return colored,label


def text(image,value,xy,scale=0.48,color=(220,230,240),thickness=1):
    cv2.putText(image,str(value),xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,thickness,cv2.LINE_AA)


def line_color(index):
    colors=[(80,255,80),(255,210,40),(255,100,230),(60,190,255),(240,240,90)]
    return colors[index%len(colors)]


def render(depth,meta,mask,hough_input,raw,settings,page=0,paused=False,
           elapsed_ms=0.,display_fps=0.,message='No automatic saving.'):
    depth_color,title=colorize_depth(depth,meta.get('depth_scale_m'))
    overlay=depth_color.copy()
    for i,(x1,y1,x2,y2) in enumerate(raw.reshape(-1,4)[:DRAW_MAX_LINES]):
        cv2.line(overlay,(int(x1),int(y1)),(int(x2),int(y2)),line_color(i),1,cv2.LINE_AA)
        if i<30:text(overlay,str(i),(int(x1),max(12,int(y1))),0.4,line_color(i))
    if settings.roi is not None:
        x0,y0,x1,y1=map(int,settings.roi)
        cv2.rectangle(overlay,(x0,y0),(x1-1,y1-1),(255,255,255),1)
    panel_h=round(depth.shape[0]*PANEL_WIDTH/depth.shape[1])
    gap,head,bar,footer=10,72,26,48
    left_width=2*PANEL_WIDTH+3*gap
    table_width=410
    height=head+2*(panel_h+bar+gap)+footer
    # The data table must fit even if a wide/short camera profile is selected.
    height=max(height,730)
    canvas=np.full((height,left_width+table_width,3),(22,29,38),dtype=np.uint8)
    cv2.rectangle(canvas,(12,12),(152,48),(63,116,46),-1)
    text(canvas,'SAVE [S]',(27,36),0.6,(255,255,255))
    state='PAUSED' if paused else 'STATIC FILE' if meta['source']=='saved_raw_static' else 'DEMO' if meta['source']=='synthetic_demo' else 'LIVE'
    text(canvas,f'{meta["source"]}  frame={meta.get("frame_number")}  {state}',(170,29),0.53)
    text(canvas,f'Invalid: {np.mean(mask>0):.2%}   Lines: {len(raw)}   Hough: {elapsed_ms:.1f} ms   Display: {display_fps:.1f} fps',(170,53),0.46)
    panels=[(depth_color,title),(cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR),'Invalid mask: WHITE = depth 0'),
            (cv2.cvtColor(hough_input,cv2.COLOR_GRAY2BGR),f'Hough input: {settings.source}'),
            (overlay,f'Line overlay: first {min(len(raw),DRAW_MAX_LINES)} / {len(raw)}')]
    for index,(image,label) in enumerate(panels):
        x=gap+(index%2)*(PANEL_WIDTH+gap)
        y=head+(index//2)*(panel_h+bar+gap)
        text(canvas,label,(x,y+18),0.49)
        canvas[y+bar:y+bar+panel_h,x:x+PANEL_WIDTH]=cv2.resize(image,(PANEL_WIDTH,panel_h),interpolation=cv2.INTER_NEAREST)
    x=left_width+8
    records=line_records(raw)
    pages=max(1,math.ceil(len(records)/TABLE_PAGE_SIZE))
    page=max(0,min(page,pages-1))
    text(canvas,'HoughLinesP RAW endpoints',(x,head+16),0.59,(90,230,255))
    text(canvas,'x right, y down; units: pixels',(x,head+42))
    text(canvas,f'Page {page+1}/{pages}    [ / ] to change',(x,head+67))
    text(canvas,'ID   x1   y1   x2   y2    deg    len',(x,head+96),0.46)
    y=head+121
    for r in records[page*TABLE_PAGE_SIZE:(page+1)*TABLE_PAGE_SIZE]:
        value=(f'{r["index"]:3d} {r["x1"]:4d} {r["y1"]:4d} {r["x2"]:4d} {r["y2"]:4d}'
               f' {r["line_angle_deg"]:6.1f} {r["length_px"]:6.1f}')
        text(canvas,value,(x,y),0.43,line_color(r['index']));y+=24
    if not records:text(canvas,'No lines detected.',(x,y),0.5)
    y=max(y+22,head+475)
    text(canvas,'deg / len: derived, not raw votes',(x,y),0.45)
    text(canvas,'Line angle: 0 horizontal; -90 vertical',(x,y+24),0.43)
    text(canvas,f'Votes threshold={settings.threshold}',(x,y+56))
    text(canvas,f'Min length={settings.min_length_px}  Gap={settings.max_gap_px}',(x,y+80))
    text(canvas,f'Rho step={settings.rho_px:g}px  Theta step={settings.theta_deg:g}deg',(x,y+104),0.44)
    text(canvas,'Indices are local to this frame.',(x,y+136),0.44)
    text(canvas,'Line candidates are not confirmed obstacles.',(12,height-29),0.48)
    # Keep the last message ASCII: OpenCV's built-in font does not render Japanese.
    text(canvas,message[:100],(12,height-8),0.43)
    return canvas


def write_png(path,image):
    # imencode+tofile supports Japanese Windows paths.
    ok,buffer=cv2.imencode('.png',image)
    if not ok:raise OSError(f'PNGを書き込めません: {path}')
    buffer.tofile(str(path))


def save_result(root,depth,meta,mask,hough_input,raw,settings,canvas):
    stamp=datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')
    final=Path(root).expanduser().resolve()/f'{stamp}_{uuid.uuid4().hex[:8]}'
    partial=final.with_name(final.name+'.partial')
    partial.mkdir(parents=True,exist_ok=False)
    try:
        depth.astype('<u2').tofile(partial/'depth_z16.raw')
        write_png(partial/'depth_z16.png',depth)
        write_png(partial/'invalid_mask.png',mask)
        write_png(partial/'hough_input.png',hough_input)
        write_png(partial/'screen.png',canvas)
        np.save(partial/'hough_raw.npy',raw,allow_pickle=False)
        columns=['index','x1','y1','x2','y2','length_px','line_angle_deg',
                 'derived_rho_px','derived_normal_theta_deg']
        with (partial/'hough_lines.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns)
            writer.writeheader();writer.writerows(line_records(raw))
        result=dict(meta,program_version=VERSION,numpy_version=np.__version__,opencv_version=cv2.__version__,
            saved_at=datetime.now().astimezone().isoformat(),
            image_width=depth.shape[1],image_height=depth.shape[0],depth_encoding='little-endian uint16 Z16',
            host_depth_filters=[],invalid_definition='depth_z16 == 0',
            hough_settings=asdict(settings),line_count=len(raw),
            raw_line_shape=list(raw.shape),
            raw_line_definition='OpenCV HoughLinesP endpoint array; not an accumulator or per-line vote count',
            derived_angles='Line angle [-90,90) degrees; normal theta [0,180); image y points down',
            raw_invalid_fraction=float(np.mean(mask>0)))
        (partial/'metadata.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        partial.rename(final)
        return final
    except Exception as error:
        try:(partial/'INCOMPLETE.txt').write_text(str(error),encoding='utf8')
        except OSError:pass
        raise


def create_trackbars():
    cv2.namedWindow(CONTROLS,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CONTROLS,440,210)
    callback=lambda value:None
    cv2.createTrackbar('Votes',CONTROLS,HOUGH_THRESHOLD,max(300,HOUGH_THRESHOLD),callback)
    cv2.createTrackbar('Min length px',CONTROLS,HOUGH_MIN_LENGTH_PX,max(1000,HOUGH_MIN_LENGTH_PX),callback)
    cv2.createTrackbar('Max gap px',CONTROLS,HOUGH_MAX_GAP_PX,max(100,HOUGH_MAX_GAP_PX),callback)


def current_hough_settings(trackbars):
    result=HoughSettings()
    if trackbars:
        try:
            if cv2.getWindowProperty(CONTROLS,cv2.WND_PROP_VISIBLE)<1:return result
            result.threshold=max(1,cv2.getTrackbarPos('Votes',CONTROLS))
            result.min_length_px=max(1,cv2.getTrackbarPos('Min length px',CONTROLS))
            result.max_gap_px=max(0,cv2.getTrackbarPos('Max gap px',CONTROLS))
        except cv2.error:
            return HoughSettings()
    return result


def run(args):
    if not 0 <= DEPTH_DISPLAY_NEAR_M < DEPTH_DISPLAY_FAR_M:
        raise ValueError('Depth表示範囲は0≦NEAR<FARにしてください。')
    if PANEL_WIDTH<100 or TABLE_PAGE_SIZE<1 or DRAW_MAX_LINES<1:
        raise ValueError('表示幅・表示件数の変数を確認してください。')
    if args.depth_scale is not None and (not math.isfinite(args.depth_scale) or args.depth_scale<=0):
        raise ValueError('--depth-scaleは正のm/保存値で指定してください。')
    source=(RawSource(args.raw,args.width,args.height,args.depth_scale) if args.raw
            else DemoSource() if args.demo else RealSenseSource())
    root=Path(SAVE_DIRECTORY)
    if not root.is_absolute():root=Path(__file__).resolve().parent/root
    page=0;paused=False;trackbars=False;save_requested=[False]
    message='S: save   P: pause   [ / ]: table page   Q / ESC: quit'
    count=0;console_last=0.;fps=0.;last_display=time.perf_counter()
    try:
        source.start()
        if not args.headless:
            cv2.namedWindow(WINDOW,cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(WINDOW,lambda event,x,y,flags,param:
                save_requested.__setitem__(0,True) if event==cv2.EVENT_LBUTTONDOWN and 12<=x<=152 and 12<=y<=48 else None)
            trackbars=ENABLE_TRACKBARS
            if trackbars:create_trackbars()
        while True:
            if not paused or count==0:depth,meta=source.read()
            settings=current_hough_settings(trackbars)
            started=time.perf_counter()
            mask,hough_input,raw=detect_lines(depth,settings)
            elapsed=(time.perf_counter()-started)*1000
            now=time.perf_counter()
            instantaneous=1/max(now-last_display,1e-6)
            fps=instantaneous if count==0 else 0.85*fps+0.15*instantaneous
            last_display=now
            page=min(page,max(0,math.ceil(len(raw)/TABLE_PAGE_SIZE)-1))
            canvas=render(depth,meta,mask,hough_input,raw,settings,page,paused,elapsed,fps,message)
            if PRINT_RAW_LINES and now-console_last>=CONSOLE_INTERVAL_SEC:
                print(f'frame={meta.get("frame_number")} HoughLinesP={raw.reshape(-1,4).tolist()}',flush=True)
                console_last=now
            count+=1
            if args.headless:
                if args.save_once and count==args.frames:
                    destination=save_result(args.save_once,depth,meta,mask,hough_input,raw,settings,canvas)
                    print(f'Saved: {destination}',flush=True)
                if count>=args.frames:break
                continue
            cv2.imshow(WINDOW,canvas)
            key=cv2.waitKey(1 if not paused else 20)&0xFF
            if key in (27,ord('q'),ord('Q')):break
            if cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1:break
            if key in (ord('p'),ord('P')):paused=not paused
            if key==ord('['):page=max(0,page-1)
            if key==ord(']'):page+=1
            # Use this exact canvas/frame, not the next camera frame.
            if key in (ord('s'),ord('S')) or save_requested[0]:
                save_requested[0]=False
                try:
                    destination=save_result(root,depth,meta,mask,hough_input,raw,settings,canvas)
                    message=f'Saved: {destination.name}'
                    print(f'保存しました: {destination}',flush=True)
                except Exception as error:
                    message='Save failed; see terminal.'
                    print(f'保存失敗: {error}',file=sys.stderr,flush=True)
            if isinstance(source,(DemoSource,RawSource)) and not paused:time.sleep(1/FPS)
    finally:
        source.close()
        if not args.headless:cv2.destroyAllWindows()


def self_test():
    """Meaningful data/geometry/export checks; no camera or GUI is touched."""
    import tempfile
    import unittest

    class Tests(unittest.TestCase):
        def test_all_valid_and_all_invalid_do_not_invent_boundaries(self):
            for value in (0,2000):
                d=np.full((120,160),value,dtype=np.uint16)
                mask,edge,raw=detect_lines(d,HoughSettings())
                self.assertFalse(edge.any());self.assertEqual(raw.shape,(0,1,4))
                self.assertTrue(np.all(mask==(255 if value==0 else 0)))

        def test_horizontal_missing_strip_and_isolated_hole_are_preserved(self):
            d=np.full((120,240),2000,dtype=np.uint16)
            d[50:65,20:220]=0;d[90,120]=0
            original=d.copy()
            mask,edge,raw=detect_lines(d,HoughSettings(threshold=25,min_length_px=80))
            np.testing.assert_array_equal(d,original)
            np.testing.assert_array_equal(mask,((original==0)*255).astype(np.uint8))
            self.assertEqual(mask[90,120],255)
            self.assertEqual(edge[90,120],255)
            self.assertTrue(any(abs(r['line_angle_deg'])<2 and r['length_px']>100 for r in line_records(raw)))

        def test_vertical_strip(self):
            d=np.full((240,160),2000,dtype=np.uint16);d[20:220,60:70]=0
            _,_,raw=detect_lines(d,HoughSettings(threshold=20,min_length_px=80))
            self.assertTrue(any(abs(abs(r['line_angle_deg'])-90)<2 for r in line_records(raw)))

        def test_roi_is_global_coordinates_and_does_not_modify_original_mask(self):
            d=np.full((140,240),2000,dtype=np.uint16);d[40:50,10:230]=0
            m,e,raw=detect_lines(d,HoughSettings(roi=(100,10,220,100),threshold=15,min_length_px=30))
            self.assertEqual(m[40,20],255);self.assertEqual(e[40,20],0)
            self.assertTrue(len(raw)>0)
            self.assertTrue(np.all(raw.reshape(-1,4)[:,[0,2]]>=100))
            with self.assertRaises(ValueError):detect_lines(d,HoughSettings(roi=(0,0,999,999)))

        def test_endpoint_geometry_and_empty_csv(self):
            raw=np.array([[[10,20,110,20]],[[50,5,50,105]]],dtype=np.int32)
            records=line_records(raw)
            self.assertAlmostEqual(records[0]['length_px'],100)
            self.assertAlmostEqual(records[0]['line_angle_deg'],0)
            self.assertAlmostEqual(records[0]['derived_rho_px'],20)
            self.assertAlmostEqual(records[0]['derived_normal_theta_deg'],90)
            self.assertAlmostEqual(records[1]['derived_normal_theta_deg'],0)

        def test_raw_metadata_preserves_resolution_frame_id_and_unknown_scale(self):
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'depth.raw'
                d=np.array([[100,0],[200,300]],dtype='<u2');d.tofile(path)
                path.with_name('depth_metadata.csv').write_text(
                    'Format,Z16\nResolution x,2\nResolution y,2\nFrame Number,1015\nTimestamp (ms),123.5\n',encoding='utf8')
                source=RawSource(path,640,480,None);source.start()
                loaded,meta=source.read()
                np.testing.assert_array_equal(loaded,d)
                self.assertIsNone(meta['depth_scale_m'])
                self.assertEqual(meta['frame_number'],1015)
                self.assertEqual(meta['timestamp_ms'],123.5)

        def test_save_roundtrip_preserves_all_pixels_and_all_raw_lines(self):
            d=np.full((120,160),1234,dtype=np.uint16);d[40:50,10:150]=0
            s=HoughSettings(threshold=20,min_length_px=40)
            mask,edge,raw=detect_lines(d,s)
            meta=dict(source='synthetic_test',frame_number=12,depth_scale_m=0.0001)
            screen=render(d,meta,mask,edge,raw,s)
            with tempfile.TemporaryDirectory() as directory:
                folder=save_result(directory,d,meta,mask,edge,raw,s,screen)
                loaded=np.fromfile(folder/'depth_z16.raw',dtype='<u2').reshape(d.shape)
                np.testing.assert_array_equal(loaded,d)
                np.testing.assert_array_equal(np.load(folder/'hough_raw.npy',allow_pickle=False),raw)
                decoded=cv2.imdecode(np.fromfile(folder/'invalid_mask.png',dtype=np.uint8),cv2.IMREAD_UNCHANGED)
                np.testing.assert_array_equal(decoded,mask)
                with (folder/'hough_lines.csv').open(encoding='utf-8-sig') as stream:rows=list(csv.DictReader(stream))
                self.assertEqual(len(rows),len(raw))
                self.assertFalse(folder.with_name(folder.name+'.partial').exists())
                other=save_result(directory,d,meta,mask,edge,np.empty((0,1,4),np.int32),s,screen)
                self.assertNotEqual(other,folder)
                with (other/'hough_lines.csv').open(encoding='utf-8-sig') as stream:self.assertEqual(len(list(csv.DictReader(stream))),0)

    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


def main():
    parser=argparse.ArgumentParser(description='Single-file realtime D435 invalid-region Hough viewer')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--demo',action='store_true',help='Synthetic data; no camera')
    mode.add_argument('--raw',type=Path,help='Saved Z16 RAW; requires correct dimensions')
    parser.add_argument('--width',type=int,default=WIDTH,help='RAW width if CSV metadata is absent')
    parser.add_argument('--height',type=int,default=HEIGHT,help='RAW height if CSV metadata is absent')
    parser.add_argument('--depth-scale',type=float,help='Known RAW metres/unit; never guessed')
    parser.add_argument('--headless',action='store_true',help='Process without opening windows')
    parser.add_argument('--frames',type=int,default=1,help='Number of frames in headless mode')
    parser.add_argument('--save-once',type=Path,help='Explicit headless export destination')
    parser.add_argument('--self-test',action='store_true',help='Run tests without camera or GUI')
    args=parser.parse_args()
    if args.self_test:return 0 if self_test() else 1
    if args.frames<1:parser.error('--frames must be >= 1')
    if args.save_once and not args.headless:parser.error('--save-once requires --headless')
    try:run(args)
    except KeyboardInterrupt:return 0
    except Exception as error:
        print(f'ERROR: {error}',file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':sys.exit(main())
