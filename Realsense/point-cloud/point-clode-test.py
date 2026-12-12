#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import datetime
import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import pyrealsense2 as rs

# Configure depth and color streams
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

# Start streaming
pipeline.start(config)
align = rs.align(rs.stream.color)

vis = o3d.visualization.Visualizer()
vis.create_window('PCD', width=1280, height=720)
pointcloud = o3d.geometry.PointCloud()
geom_added = False

# --- 【変更点1】グラフの初期設定をループの外で行う ---
plt.ion()
fig, ax = plt.subplots(figsize=(10, 4))
(line,) = ax.plot(np.arange(480), np.zeros(480))
ax.set_title('Mean Depth Profile (Columns 280-360)')
ax.set_xlabel('Row (Y-axis: 0=Top to 479=Bottom)')
ax.set_ylabel('Mean Depth [mm]')
ax.set_ylim(0, 1000)  # 深度の表示範囲(0〜3000mm = 3m)。環境に合わせて変更してください
ax.grid(True)
# --------------------------------------------------

try:
    while True:
        dt0 = datetime.datetime.now()
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)
        profile = frames.get_profile()
        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()
        if not depth_frame or not color_frame:
            continue

        # Convert images to numpy arrays
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        # --- 【変更点2】ループ内はグラフのYデータ更新と再描画のみ行う ---
        center_region = depth_image[:, 280:360]
        row_means = np.mean(center_region, axis=1)

        line.set_ydata(row_means)
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        # ------------------------------------------------------------

        img_depth = o3d.geometry.Image(depth_image)
        img_color = o3d.geometry.Image(color_image)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            img_color, img_depth, convert_rgb_to_intensity=False
        )

        intrinsics = profile.as_video_stream_profile().get_intrinsics()

        pinhole_camera_intrinsic = o3d.camera.PinholeCameraIntrinsic(
            intrinsics.width,
            intrinsics.height,
            intrinsics.fx,
            intrinsics.fy,
            intrinsics.ppx,
            intrinsics.ppy,
        )
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd, pinhole_camera_intrinsic
        )

        pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
        pointcloud.points = pcd.points
        pointcloud.colors = pcd.colors

        if geom_added == False:
            vis.add_geometry(pointcloud)
            geom_added = True

        vis.update_geometry(pointcloud)
        vis.poll_events()
        vis.update_renderer()

        cv2.imshow('bgr', color_image)
        key = cv2.waitKey(1)
        if key == ord('q'):
            break

        process_time = datetime.datetime.now() - dt0
        print('FPS: ' + str(1 / process_time.total_seconds()))

finally:
    # --- 【変更点3】終了時にグラフも正しく閉じる ---
    plt.ioff()
    plt.close()
    # ------------------------------------------
    pipeline.stop()
    cv2.destroyAllWindows()
    vis.destroy_window()
    del vis
