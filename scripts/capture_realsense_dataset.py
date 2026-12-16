#!/usr/bin/env python3
"""
Interactive RGB-D (640x480) Dataset Capture Tool for Doosan M0609 + RealSense D435i.
Captures clean RAW RGB images (for YOLO-Seg labeling) + aligned 16-bit Depth PNGs (mm).

Supports BOTH:
  - Direct pyrealsense2 (when dsr_vision_node is NOT running)
  - ROS 2 topics /camera/color/image_raw + /camera/aligned_depth_to_color/image_raw
    (when dsr_vision_node / GUI Vision is already running)

Controls in preview window:
  SPACE / s : Save 1 frame (RGB + Depth)
  a         : Toggle auto-capture every 0.6s (hands-free while moving hand near robot)
  d         : Toggle side-by-side Depth colormap preview
  q / ESC   : Quit
"""

import argparse
import os
import sys
import time
import threading

import cv2
import numpy as np


DEFAULT_OUT_DIR = "/home/minhduc/ros2_ws/src/dsr_m0609_nmpc/datasets/raw_capture"


class Ros2CameraReader:
    def __init__(self):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from sensor_msgs.msg import Image

        self._rclpy = rclpy
        if not rclpy.ok():
            rclpy.init(args=None)

        self.lock = threading.Lock()
        self.rgb = None
        self.depth_mm = None
        self.last_rgb_ts = 0.0

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.node = Node("realsense_dataset_capturer")
        self.node.create_subscription(Image, "/camera/color/image_raw", self._on_rgb, qos)
        self.node.create_subscription(Image, "/camera/aligned_depth_to_color/image_raw", self._on_depth, qos)
        self._stop = False
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self):
        while not self._stop and self._rclpy.ok():
            self._rclpy.spin_once(self.node, timeout_sec=0.05)

    def _on_rgb(self, msg):
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        if arr.size < msg.height * msg.width * 3:
            return
        img = arr[: msg.height * msg.width * 3].reshape((msg.height, msg.width, 3))
        if msg.encoding.lower() == "rgb8":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        with self.lock:
            self.rgb = img.copy()
            self.last_rgb_ts = time.monotonic()

    def _on_depth(self, msg):
        if msg.encoding == "16UC1":
            arr = np.frombuffer(msg.data, dtype=np.uint16)
            if arr.size >= msg.height * msg.width:
                d = arr[: msg.height * msg.width].reshape((msg.height, msg.width)).copy()
                with self.lock:
                    self.depth_mm = d
        elif msg.encoding == "32FC1":
            arr = np.frombuffer(msg.data, dtype=np.float32)
            if arr.size >= msg.height * msg.width:
                d_m = arr[: msg.height * msg.width].reshape((msg.height, msg.width))
                d_mm = np.clip(np.nan_to_num(d_m, nan=0.0) * 1000.0, 0, 65535).astype(np.uint16)
                with self.lock:
                    self.depth_mm = d_mm

    def read(self):
        with self.lock:
            if self.rgb is None:
                return None, None
            return self.rgb.copy(), (self.depth_mm.copy() if self.depth_mm is not None else None)

    def close(self):
        self._stop = True
        try:
            self.node.destroy_node()
        except Exception:
            pass


class DirectRealSenseReader:
    def __init__(self, width=640, height=480, fps=30):
        import pyrealsense2 as rs

        self.rs = rs
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.profile = self.pipeline.start(cfg)
        self.align = rs.align(rs.stream.color)
        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale_mm = float(depth_sensor.get_depth_scale()) * 1000.0

    def read(self):
        frames = self.pipeline.wait_for_frames(timeout_ms=1500)
        aligned = self.align.process(frames)
        c_frame = aligned.get_color_frame()
        d_frame = aligned.get_depth_frame()
        if not c_frame or not d_frame:
            return None, None
        rgb = np.asanyarray(c_frame.get_data()).copy()
        d_raw = np.asanyarray(d_frame.get_data()).astype(np.float32)
        depth_mm = np.clip(d_raw * self.depth_scale_mm, 0, 65535).astype(np.uint16)
        return rgb, depth_mm

    def close(self):
        try:
            self.pipeline.stop()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(description="Capture 640x480 RGB + Aligned Depth dataset from D435i")
    parser.add_argument("--out", default=DEFAULT_OUT_DIR, help="Output dataset root directory")
    parser.add_argument(
        "--source",
        choices=["auto", "realsense", "ros"],
        default="auto",
        help="Camera source: auto (try direct RealSense, fallback to ROS 2), realsense, or ros",
    )
    parser.add_argument("--interval", type=float, default=0.6, help="Auto-capture interval in seconds")
    args = parser.parse_args()

    rgb_dir = os.path.join(args.out, "rgb")
    depth_dir = os.path.join(args.out, "depth_mm")
    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)

    existing = [f for f in os.listdir(rgb_dir) if f.endswith((".jpg", ".png"))]
    count = len(existing)

    reader = None
    source_name = ""
    if args.source in ("auto", "realsense"):
        try:
            reader = DirectRealSenseReader()
            source_name = "Direct pyrealsense2"
        except Exception as e:
            if args.source == "realsense":
                print(f"[ERROR] Failed to open pyrealsense2: {e}", file=sys.stderr)
                sys.exit(1)
            print(f"[INFO] pyrealsense2 busy/unavailable ({e}), falling back to ROS 2 topics...")

    if reader is None:
        reader = Ros2CameraReader()
        source_name = "ROS 2 (/camera/color/image_raw)"

    print(f"[Capture Ready] Source: {source_name}")
    print(f"[Output Folder] RGB:   {rgb_dir}")
    print(f"[Output Folder] Depth: {depth_dir}")
    print("Controls: [SPACE/s] Save 1 frame | [a] Auto-capture | [d] Show Depth | [q/ESC] Quit")

    auto_mode = False
    show_depth = True
    last_auto_ts = 0.0
    flash_until = 0.0

    try:
        while True:
            rgb, depth_mm = reader.read()
            if rgb is None:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank, f"Waiting for {source_name}...", (40, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2)
                cv2.imshow("D435i Dataset Capture (640x480)", blank)
                k = cv2.waitKey(30) & 0xFF
                if k in (ord("q"), 27):
                    break
                continue

            now = time.monotonic()
            do_save = False
            if auto_mode and (now - last_auto_ts) >= max(0.15, args.interval):
                do_save = True
                last_auto_ts = now

            vis = rgb.copy()
            if show_depth and depth_mm is not None:
                d_vis = np.clip(depth_mm, 0, 1800)
                d_u8 = (255.0 - (d_vis.astype(np.float32) / 1800.0) * 255.0).astype(np.uint8)
                d_color = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
                d_color[depth_mm == 0] = 0
                vis = np.hstack((vis, d_color))

            status = f"Saved: {count} | {'AUTO ON' if auto_mode else 'MANUAL'} | [SPACE] Save  [A] Auto  [D] Depth  [Q] Quit"
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 32), (15, 23, 42), -1)
            cv2.putText(vis, status, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        (50, 255, 130) if auto_mode else (240, 240, 240), 1, cv2.LINE_AA)

            if now < flash_until:
                cv2.rectangle(vis, (2, 2), (vis.shape[1] - 3, vis.shape[0] - 3), (0, 255, 120), 4)

            cv2.imshow("D435i Dataset Capture (640x480)", vis)
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key in (32, ord("s")):
                do_save = True
            elif key == ord("a"):
                auto_mode = not auto_mode
                last_auto_ts = now
            elif key == ord("d"):
                show_depth = not show_depth

            if do_save:
                ts_tag = time.strftime("%Y%m%d_%H%M%S")
                stem = f"cap_{ts_tag}_{count:04d}"
                cv2.imwrite(os.path.join(rgb_dir, f"{stem}.jpg"), rgb, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if depth_mm is not None:
                    cv2.imwrite(os.path.join(depth_dir, f"{stem}.png"), depth_mm)
                count += 1
                flash_until = now + 0.12
                print(f"[Saved #{count}] {stem}.jpg" + (" + depth_mm" if depth_mm is not None else ""))
    finally:
        reader.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
