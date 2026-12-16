#!/usr/bin/env python3
"""
D435i Dataset Capture Studio (PyQt5 GUI) & Video Frame Extractor for X-AnyLabeling + SAM 2.

Examples:
  1) Launch live D435i Capture Studio GUI (RGB + Depth, Photo, Video, Auto, Undo, Grid):
     source /opt/ros/jazzy/setup.bash
     python3 extract_dataset_frames.py --ros2 --out /home/minhduc/ros2_ws/yolo_dataset_v3/raw_images

  2) Extract crisp, non-duplicate frames from a recorded video (.mp4/.webm/.avi/.mkv):
     python3 extract_dataset_frames.py --video ~/Videos/d435i_run.mp4 --out /home/minhduc/ros2_ws/yolo_dataset_v3/raw_images
"""

import argparse
import glob
import os
import signal
import subprocess
import sys
import time
import cv2
import numpy as np


DEFAULT_CLASSES = [
    "orange_cube",
    "orange_cyl",
    "green_box",
    "green_cyl",
    "obstacle_pillar",
    "blue_obstacle_box",
    "robot_arm",
    "human_hand",
]


def write_classes_file(out_dir: str):
    cls_path = os.path.join(out_dir, "classes.txt")
    with open(cls_path, "w", encoding="utf-8") as f:
        for name in DEFAULT_CLASSES:
            f.write(name + "\n")
    return cls_path


def sharpness_score(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def mean_frame_diff(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 999.0
    ga = cv2.cvtColor(cv2.resize(a, (160, 120)), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cv2.resize(b, (160, 120)), cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(ga, gb)))


def colorize_depth(depth_img: np.ndarray, max_mm: float = 1500.0) -> np.ndarray:
    if depth_img is None:
        return None
    if depth_img.dtype == np.uint16:
        d_norm = np.clip(depth_img.astype(np.float32) / max_mm, 0.0, 1.0)
    else:
        d_norm = np.clip(np.nan_to_num(depth_img.astype(np.float32), nan=0.0) / (max_mm / 1000.0), 0.0, 1.0)
    d_u8 = (d_norm * 255.0).astype(np.uint8)
    vis = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
    vis[d_u8 == 0] = (20, 20, 20)
    return vis


def next_image_index(out_dir: str) -> int:
    existing = glob.glob(os.path.join(out_dir, "*.jpg"))
    return len(existing)


def extract_from_video(video_path: str, out_dir: str, interval_sec: float,
                       min_sharpness: float, min_diff: float, prefix: str):
    if not os.path.isfile(video_path):
        print(f"[ERROR] Video not found: {video_path}", file=sys.stderr)
        return 0

    os.makedirs(out_dir, exist_ok=True)
    write_classes_file(out_dir)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 240.0:
        fps = 30.0
    step = max(1, int(round(fps * interval_sec)))
    print(f"[INFO] Reading '{video_path}' (fps={fps:.1f}, step={step} frames = {interval_sec:.2f}s)")

    idx = 0
    saved = 0
    skipped_blur = 0
    skipped_dup = 0
    last_saved = None
    base_idx = next_image_index(out_dir)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            sh = sharpness_score(frame)
            if sh < min_sharpness:
                skipped_blur += 1
            else:
                df = mean_frame_diff(frame, last_saved)
                if df < min_diff:
                    skipped_dup += 1
                else:
                    fname = f"{prefix}_{base_idx + saved:05d}.jpg"
                    fpath = os.path.join(out_dir, fname)
                    cv2.imwrite(fpath, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    last_saved = frame.copy()
                    saved += 1
        idx += 1

    cap.release()
    print(f"[DONE] Total frames: {idx} | Saved: {saved} | Skipped blurry: {skipped_blur} | Skipped static/dup: {skipped_dup}")
    return saved


def launch_ros2_gui(rgb_topic: str, depth_topic: str, out_dir: str,
                    interval_sec: float, min_sharpness: float, min_diff: float, prefix: str):
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge
    from PyQt5 import QtCore, QtGui, QtWidgets

    os.makedirs(out_dir, exist_ok=True)
    video_dir = os.path.join(out_dir, "videos")
    os.makedirs(video_dir, exist_ok=True)
    write_classes_file(out_dir)

    class Ros2CamNode(Node):
        def __init__(self):
            super().__init__("d435i_dataset_studio")
            self.bridge = CvBridge()
            self.latest_rgb = None
            self.latest_depth = None
            self.rgb_fps = 0.0
            self._last_rgb_t = None
            self.create_subscription(Image, rgb_topic, self._rgb_cb, 10)
            self.create_subscription(Image, depth_topic, self._depth_cb, 10)
            if depth_topic != "/camera/camera/depth/image_rect_raw":
                self.create_subscription(Image, "/camera/camera/depth/image_rect_raw", self._depth_fallback_cb, 10)

        def _rgb_cb(self, msg: Image):
            try:
                self.latest_rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
                now = time.monotonic()
                if self._last_rgb_t is not None and (now - self._last_rgb_t) > 1e-4:
                    inst = 1.0 / (now - self._last_rgb_t)
                    self.rgb_fps = 0.85 * self.rgb_fps + 0.15 * inst if self.rgb_fps > 0 else inst
                self._last_rgb_t = now
            except Exception:
                pass

        def _depth_cb(self, msg: Image):
            try:
                self.latest_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            except Exception:
                pass

        def _depth_fallback_cb(self, msg: Image):
            if self.latest_depth is None:
                self._depth_cb(msg)

    class CaptureStudioWindow(QtWidgets.QMainWindow):
        def __init__(self, ros_node: Ros2CamNode):
            super().__init__()
            self.ros_node = ros_node
            self.out_dir = out_dir
            self.video_dir = video_dir
            self.base_prefix = prefix

            self.view_mode = 2  # 0=RGB, 1=Depth, 2=RGB + Depth
            self.show_grid = False
            self.auto_on = False
            self.save_depth_pair = False
            self.recording = False
            self.video_writer = None
            self.rec_start_t = 0.0
            self.last_video_path = ""
            self.cam_proc = None
            self.cam_enabled = True

            self.saved_stack = []  # stack of saved file paths for multi-step Undo
            self.last_saved_frame = None
            self.last_auto_t = time.monotonic()
            self.flash_until = 0.0

            self.setWindowTitle("D435i Dataset Capture Studio — YOLO-Seg & SAM 2")
            self.resize(1180, 740)
            self._build_ui()

            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self._on_tick)
            self.timer.start(30)

        def _build_ui(self):
            self.setStyleSheet("""
                QMainWindow, QWidget { background-color: #0f172a; color: #e2e8f0; font-family: 'Segoe UI', sans-serif; }
                QPushButton { background-color: #1e293b; border: 1px solid #334155; border-radius: 8px;
                              padding: 9px 12px; font-weight: 600; font-size: 13px; color: #f8fafc; }
                QPushButton:hover { background-color: #334155; }
                QPushButton:pressed { background-color: #475569; }
                QPushButton#btnCapture { background-color: #10b981; border: none; color: #022c22; font-size: 14px; }
                QPushButton#btnCapture:hover { background-color: #34d399; }
                QPushButton#btnRecord { background-color: #ef4444; border: none; color: #ffffff; }
                QPushButton#btnRecord:hover { background-color: #f87171; }
                QPushButton#btnAutoOn { background-color: #f59e0b; border: none; color: #1c1917; }
                QPushButton#btnUndo { background-color: #6366f1; border: none; color: #ffffff; }
                QPushButton#btnUndo:hover { background-color: #818cf8; }
                QPushButton#btnCamOn { background-color: #0284c7; border: none; color: #ffffff; font-size: 13.5px; }
                QPushButton#btnCamOn:hover { background-color: #0ea5e9; }
                QPushButton#btnCamOff { background-color: #dc2626; border: none; color: #ffffff; font-size: 13.5px; }
                QPushButton#btnCamOff:hover { background-color: #ef4444; }
                QPushButton#btnExit { background-color: #7f1d1d; border: 1px solid #ef4444; color: #fecaca; font-size: 13.5px; }
                QPushButton#btnExit:hover { background-color: #991b1b; color: #ffffff; }
                QGroupBox { border: 1px solid #334155; border-radius: 10px; margin-top: 10px; padding-top: 10px;
                            font-weight: 700; color: #94a3b8; }
                QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; }
                QDoubleSpinBox, QComboBox { background-color: #1e293b; border: 1px solid #475569;
                                            border-radius: 6px; padding: 4px 8px; color: #f8fafc; }
                QCheckBox { spacing: 6px; color: #cbd5e1; }
            """)

            central = QtWidgets.QWidget()
            self.setCentralWidget(central)
            root = QtWidgets.QHBoxLayout(central)
            root.setContentsMargins(12, 12, 12, 12)
            root.setSpacing(12)

            # Left: Live camera preview + status bar
            left_col = QtWidgets.QVBoxLayout()
            self.lbl_video = QtWidgets.QLabel("Đang chờ tín hiệu từ camera D435i...")
            self.lbl_video.setAlignment(QtCore.Qt.AlignCenter)
            self.lbl_video.setMinimumSize(760, 560)
            self.lbl_video.setStyleSheet("background-color: #020617; border: 2px solid #334155; border-radius: 10px;")
            left_col.addWidget(self.lbl_video, 1)

            self.lbl_status = QtWidgets.QLabel("Sẵn sàng | Phím tắt: [SPACE] Chụp • [R] Quay video • [A] Auto • [V] RGB/Depth • [Z] Undo • [G] Lưới")
            self.lbl_status.setStyleSheet("background-color: #1e293b; border-radius: 8px; padding: 8px 12px; color: #94a3b8; font-size: 12.5px;")
            left_col.addWidget(self.lbl_status)
            root.addLayout(left_col, 3)

            # Right: Controls panel
            right_col = QtWidgets.QVBoxLayout()
            right_col.setSpacing(8)

            # 0. Camera Power group
            self.btn_camera = QtWidgets.QPushButton("Bật Camera D435i  [C]")
            self.btn_camera.setObjectName("btnCamOn")
            self.btn_camera.clicked.connect(self.toggle_camera)
            right_col.addWidget(self.btn_camera)

            # 1. Capture & Video group
            grp_cap = QtWidgets.QGroupBox("1. Chụp Ảnh & Quay Video")
            lay_cap = QtWidgets.QVBoxLayout(grp_cap)

            self.btn_capture = QtWidgets.QPushButton("Chụp Ảnh Ngay  [SPACE]")
            self.btn_capture.setObjectName("btnCapture")
            self.btn_capture.clicked.connect(self.capture_manual)
            lay_cap.addWidget(self.btn_capture)

            row_auto = QtWidgets.QHBoxLayout()
            self.btn_auto = QtWidgets.QPushButton("Auto Chụp: TẮT  [A]")
            self.btn_auto.clicked.connect(self.toggle_auto)
            row_auto.addWidget(self.btn_auto, 2)
            self.sp_interval = QtWidgets.QDoubleSpinBox()
            self.sp_interval.setRange(0.2, 5.0)
            self.sp_interval.setSingleStep(0.1)
            self.sp_interval.setValue(interval_sec)
            self.sp_interval.setSuffix(" s")
            row_auto.addWidget(self.sp_interval, 1)
            lay_cap.addLayout(row_auto)

            self.btn_record = QtWidgets.QPushButton("Bắt Đầu Quay Video  [R]")
            self.btn_record.setObjectName("btnRecord")
            self.btn_record.clicked.connect(self.toggle_record)
            lay_cap.addWidget(self.btn_record)

            self.btn_extract_vid = QtWidgets.QPushButton("Tách Frame Từ Video Vừa Quay")
            self.btn_extract_vid.setEnabled(False)
            self.btn_extract_vid.clicked.connect(self.extract_last_video)
            lay_cap.addWidget(self.btn_extract_vid)

            self.btn_undo = QtWidgets.QPushButton("Undo — Xóa Ảnh Vừa Lưu  [Z]")
            self.btn_undo.setObjectName("btnUndo")
            self.btn_undo.clicked.connect(self.undo_last)
            lay_cap.addWidget(self.btn_undo)
            right_col.addWidget(grp_cap)

            # 2. Display & Helpers group
            grp_view = QtWidgets.QGroupBox("2. Hiển Thị & Hỗ Trợ Quay Chụp")
            lay_view = QtWidgets.QVBoxLayout(grp_view)

            self.btn_view = QtWidgets.QPushButton("Chế Độ Xem: RGB + Depth [V]")
            self.btn_view.clicked.connect(self.cycle_view_mode)
            lay_view.addWidget(self.btn_view)

            row_opts = QtWidgets.QHBoxLayout()
            self.chk_grid = QtWidgets.QCheckBox("Lưới + Tâm [G]")
            self.chk_grid.toggled.connect(lambda v: setattr(self, "show_grid", v))
            self.chk_depth_save = QtWidgets.QCheckBox("Lưu kèm Depth")
            self.chk_depth_save.toggled.connect(lambda v: setattr(self, "save_depth_pair", v))
            row_opts.addWidget(self.chk_grid)
            row_opts.addWidget(self.chk_depth_save)
            lay_view.addLayout(row_opts)

            row_tag = QtWidgets.QHBoxLayout()
            row_tag.addWidget(QtWidgets.QLabel("Nhãn file:"))
            self.cmb_tag = QtWidgets.QComboBox()
            self.cmb_tag.setEditable(True)
            self.cmb_tag.addItems([prefix, "phoi", "robot_che", "tay_nguoi", "vat_can", "nen_trong"])
            row_tag.addWidget(self.cmb_tag, 1)
            lay_view.addLayout(row_tag)

            row_flt = QtWidgets.QHBoxLayout()
            row_flt.addWidget(QtWidgets.QLabel("Nét ≥"))
            self.sp_sharp = QtWidgets.QDoubleSpinBox()
            self.sp_sharp.setRange(0.0, 300.0)
            self.sp_sharp.setValue(min_sharpness)
            row_flt.addWidget(self.sp_sharp)
            row_flt.addWidget(QtWidgets.QLabel("Khác ≥"))
            self.sp_diff = QtWidgets.QDoubleSpinBox()
            self.sp_diff.setRange(0.0, 50.0)
            self.sp_diff.setValue(min_diff)
            row_flt.addWidget(self.sp_diff)
            lay_view.addLayout(row_flt)
            right_col.addWidget(grp_view)

            # 3. Stats & Preview of last saved image
            grp_info = QtWidgets.QGroupBox("3. Thống Kê & Ảnh Vừa Lưu")
            lay_info = QtWidgets.QVBoxLayout(grp_info)
            self.lbl_count = QtWidgets.QLabel(f"Tổng ảnh trong thư mục: {next_image_index(self.out_dir)}")
            self.lbl_count.setStyleSheet("font-size: 14px; font-weight: 700; color: #38bdf8;")
            lay_info.addWidget(self.lbl_count)

            self.lbl_metrics = QtWidgets.QLabel("FPS: -- | Độ nét: -- | Độ khác: --")
            self.lbl_metrics.setStyleSheet("font-size: 12px; color: #cbd5e1;")
            lay_info.addWidget(self.lbl_metrics)

            self.lbl_thumb = QtWidgets.QLabel("Chưa có ảnh mới")
            self.lbl_thumb.setAlignment(QtCore.Qt.AlignCenter)
            self.lbl_thumb.setFixedHeight(110)
            self.lbl_thumb.setStyleSheet("background-color: #020617; border: 1px solid #334155; border-radius: 6px; color: #64748b;")
            lay_info.addWidget(self.lbl_thumb)

            row_tools = QtWidgets.QHBoxLayout()
            btn_open_dir = QtWidgets.QPushButton("Mở Thư Mục Ảnh")
            btn_open_dir.clicked.connect(lambda: subprocess.Popen(["xdg-open", self.out_dir]))
            row_tools.addWidget(btn_open_dir)
            lay_info.addLayout(row_tools)
            right_col.addWidget(grp_info)

            btn_exit = QtWidgets.QPushButton("Tắt Chương Trình  [Q]")
            btn_exit.setObjectName("btnExit")
            btn_exit.clicked.connect(self.close)
            right_col.addWidget(btn_exit)

            right_col.addStretch(1)
            root.addLayout(right_col, 1)

        def keyPressEvent(self, event):
            k = event.key()
            if k == QtCore.Qt.Key_Space:
                self.capture_manual()
            elif k == QtCore.Qt.Key_A:
                self.toggle_auto()
            elif k == QtCore.Qt.Key_R:
                self.toggle_record()
            elif k == QtCore.Qt.Key_V:
                self.cycle_view_mode()
            elif k == QtCore.Qt.Key_Z:
                self.undo_last()
            elif k == QtCore.Qt.Key_G:
                self.chk_grid.setChecked(not self.chk_grid.isChecked())
            elif k == QtCore.Qt.Key_C:
                self.toggle_camera()
            elif k == QtCore.Qt.Key_Q:
                self.close()
            else:
                super().keyPressEvent(event)

        def _save_frame(self, rgb: np.ndarray, depth: np.ndarray, reason: str):
            tag = self.cmb_tag.currentText().strip() or self.base_prefix
            ts = time.strftime("%H%M%S")
            idx = next_image_index(self.out_dir)
            fpath = os.path.join(self.out_dir, f"{tag}_{idx:05d}_{ts}.jpg")
            cv2.imwrite(fpath, rgb, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            depth_path = None
            if self.save_depth_pair and depth is not None:
                d_dir = os.path.join(self.out_dir, "depth_raw")
                os.makedirs(d_dir, exist_ok=True)
                depth_path = os.path.join(d_dir, f"{tag}_{idx:05d}_{ts}_depth.png")
                cv2.imwrite(depth_path, depth)

            self.saved_stack.append((fpath, depth_path))
            self.last_saved_frame = rgb.copy()
            self.flash_until = time.monotonic() + 0.14
            self.lbl_count.setText(f"Tổng ảnh trong thư mục: {next_image_index(self.out_dir)}")
            self.lbl_status.setText(f"[{reason}] Đã lưu: {os.path.basename(fpath)}")

            # Update thumbnail
            th = cv2.resize(rgb, (180, 100))
            th_rgb = cv2.cvtColor(th, cv2.COLOR_BGR2RGB)
            qimg = QtGui.QImage(th_rgb.data, th_rgb.shape[1], th_rgb.shape[0], th_rgb.strides[0], QtGui.QImage.Format_RGB888)
            self.lbl_thumb.setPixmap(QtGui.QPixmap.fromImage(qimg))

        def capture_manual(self):
            if self.ros_node.latest_rgb is None:
                self.lbl_status.setText("Chưa có khung hình từ camera D435i!")
                return
            self._save_frame(self.ros_node.latest_rgb.copy(),
                             None if self.ros_node.latest_depth is None else self.ros_node.latest_depth.copy(),
                             "CHỤP TAY")

        def toggle_auto(self):
            self.auto_on = not self.auto_on
            if self.auto_on:
                self.btn_auto.setText("Auto Chụp: BẬT  [A]")
                self.btn_auto.setObjectName("btnAutoOn")
            else:
                self.btn_auto.setText("Auto Chụp: TẮT  [A]")
                self.btn_auto.setObjectName("")
            self.btn_auto.style().unpolish(self.btn_auto)
            self.btn_auto.style().polish(self.btn_auto)

        def toggle_record(self):
            if not self.recording:
                if self.ros_node.latest_rgb is None:
                    self.lbl_status.setText("Chưa có tín hiệu camera để quay video!")
                    return
                h, w = self.ros_node.latest_rgb.shape[:2]
                ts = time.strftime("%Y%m%d_%H%M%S")
                self.last_video_path = os.path.join(self.video_dir, f"d435i_{ts}.mp4")
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self.video_writer = cv2.VideoWriter(self.last_video_path, fourcc, 25.0, (w, h))
                self.recording = True
                self.rec_start_t = time.monotonic()
                self.btn_record.setText("Dừng Quay Video  [R]")
                self.lbl_status.setText(f"Đang quay video -> {os.path.basename(self.last_video_path)}")
            else:
                self.recording = False
                if self.video_writer is not None:
                    self.video_writer.release()
                    self.video_writer = None
                self.btn_record.setText("Bắt Đầu Quay Video  [R]")
                self.btn_extract_vid.setEnabled(os.path.isfile(self.last_video_path))
                self.lbl_status.setText(f"Đã lưu video: {self.last_video_path}")

        def extract_last_video(self):
            if not self.last_video_path or not os.path.isfile(self.last_video_path):
                return
            tag = self.cmb_tag.currentText().strip() or self.base_prefix
            n = extract_from_video(
                self.last_video_path, self.out_dir, self.sp_interval.value(),
                self.sp_sharp.value(), self.sp_diff.value(), tag
            )
            self.lbl_count.setText(f"Tổng ảnh trong thư mục: {next_image_index(self.out_dir)}")
            self.lbl_status.setText(f"Đã tách thêm {n} ảnh nét từ video vừa quay!")

        def undo_last(self):
            if not self.saved_stack:
                self.lbl_status.setText("Không có ảnh vừa lưu nào để Undo.")
                return
            fpath, dpath = self.saved_stack.pop()
            removed = False
            if fpath and os.path.isfile(fpath):
                os.remove(fpath)
                removed = True
            if dpath and os.path.isfile(dpath):
                os.remove(dpath)
            self.lbl_count.setText(f"Tổng ảnh trong thư mục: {next_image_index(self.out_dir)}")
            self.lbl_status.setText(f"[UNDO] Đã xóa: {os.path.basename(fpath)}" if removed else "[UNDO] File không còn tồn tại.")

        def cycle_view_mode(self):
            self.view_mode = (self.view_mode + 1) % 3
            names = [
                "RGB",
                "Độ Sâu (Depth)",
                "RGB + Depth",
            ]
            self.btn_view.setText(f"Chế Độ Xem: {names[self.view_mode]} [V]")

        def _draw_grid(self, img: np.ndarray):
            h, w = img.shape[:2]
            for frac in (1 / 3, 2 / 3):
                cv2.line(img, (int(w * frac), 0), (int(w * frac), h), (80, 180, 255), 1)
                cv2.line(img, (0, int(h * frac)), (w, int(h * frac)), (80, 180, 255), 1)
            cv2.drawMarker(img, (w // 2, h // 2), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)

        def toggle_camera(self):
            if self.cam_proc is None:
                # Start RealSense D435i with aligned depth enabled
                self.cam_enabled = True
                cmd = [
                    "ros2", "launch", "realsense2_camera", "rs_launch.py",
                    "align_depth.enable:=true",
                ]
                try:
                    self.cam_proc = subprocess.Popen(
                        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid
                    )
                    self.btn_camera.setText("Tắt Camera D435i  [C]")
                    self.btn_camera.setObjectName("btnCamOff")
                    self.lbl_status.setText("Đang khởi động camera RealSense D435i (RGB + Aligned Depth)...")
                except Exception as exc:
                    self.cam_proc = None
                    self.lbl_status.setText(f"Lỗi khởi động camera: {exc}")
            else:
                if self.recording:
                    self.toggle_record()
                if self.auto_on:
                    self.toggle_auto()
                self._stop_cam_proc()
                self.cam_enabled = False
                self.ros_node.latest_rgb = None
                self.ros_node.latest_depth = None
                self.lbl_video.clear()
                self.lbl_video.setText("Camera đang TẮT — Bấm 'Bật Camera D435i [C]' để khởi động")
                self.btn_camera.setText("Bật Camera D435i  [C]")
                self.btn_camera.setObjectName("btnCamOn")
                self.lbl_status.setText("Đã tắt camera D435i.")
            self.btn_camera.style().unpolish(self.btn_camera)
            self.btn_camera.style().polish(self.btn_camera)

        def _stop_cam_proc(self):
            if self.cam_proc is not None:
                try:
                    os.killpg(os.getpgid(self.cam_proc.pid), signal.SIGINT)
                    self.cam_proc.wait(timeout=3)
                except Exception:
                    try:
                        os.killpg(os.getpgid(self.cam_proc.pid), signal.SIGKILL)
                    except Exception:
                        pass
                self.cam_proc = None

        def _on_tick(self):
            if not rclpy.ok():
                self.timer.stop()
                return
            try:
                rclpy.spin_once(self.ros_node, timeout_sec=0.0)
            except Exception:
                return
            if not self.cam_enabled:
                return
            rgb = self.ros_node.latest_rgb
            if rgb is None:
                return
            rgb_c = rgb.copy()
            depth = self.ros_node.latest_depth

            sh = sharpness_score(rgb_c)
            df = mean_frame_diff(rgb_c, self.last_saved_frame)
            self.lbl_metrics.setText(f"FPS: {self.ros_node.rgb_fps:.1f} | Độ nét: {sh:.0f} | Độ khác: {df:.1f}")

            if self.recording and self.video_writer is not None:
                self.video_writer.write(rgb_c)
                rec_s = time.monotonic() - self.rec_start_t
                self.btn_record.setText(f"Đang Quay ({rec_s:.1f}s) — Bấm Dừng [R]")

            now = time.monotonic()
            if self.auto_on and (now - self.last_auto_t) >= self.sp_interval.value():
                if sh >= self.sp_sharp.value() and df >= self.sp_diff.value():
                    self._save_frame(rgb_c, None if depth is None else depth.copy(), "AUTO")
                    self.last_auto_t = now

            # Build display frame (0=RGB, 1=Depth, 2=RGB + Depth)
            if self.view_mode == 0:
                disp = rgb_c
            elif self.view_mode == 1:
                d_vis = colorize_depth(depth)
                disp = d_vis if d_vis is not None else rgb_c
            else:
                h_r, w_r = rgb_c.shape[:2]
                p_rgb = rgb_c.copy()
                cv2.putText(p_rgb, "RGB", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 140), 2)
                d_vis = colorize_depth(depth)
                if d_vis is None:
                    p_dep = np.full((h_r, w_r, 3), 24, dtype=np.uint8)
                    cv2.putText(p_dep, "DEPTH (chua co tin hieu)", (20, h_r // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (148, 163, 184), 2)
                else:
                    p_dep = cv2.resize(d_vis, (w_r, h_r))
                    cv2.putText(p_dep, "DEPTH (Turbo)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                disp = np.hstack([p_rgb, p_dep])

            if self.show_grid:
                self._draw_grid(disp)
            if self.recording:
                cv2.circle(disp, (26, 26), 10, (0, 0, 255), -1)
                cv2.putText(disp, "REC", (44, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
            if now < self.flash_until:
                cv2.rectangle(disp, (0, 0), (disp.shape[1] - 1, disp.shape[0] - 1), (16, 255, 129), 8)

            disp_rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            qimg = QtGui.QImage(disp_rgb.data, disp_rgb.shape[1], disp_rgb.shape[0], disp_rgb.strides[0], QtGui.QImage.Format_RGB888)
            pix = QtGui.QPixmap.fromImage(qimg).scaled(
                self.lbl_video.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
            )
            self.lbl_video.setPixmap(pix)

        def closeEvent(self, event):
            if self.recording and self.video_writer is not None:
                self.video_writer.release()
            self._stop_cam_proc()
            self.timer.stop()
            event.accept()

    rclpy.init()
    node = Ros2CamNode()
    app = QtWidgets.QApplication(sys.argv)
    win = CaptureStudioWindow(node)
    win.show()
    try:
        app.exec_()
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description="D435i Dataset Capture Studio (GUI) & Video Frame Extractor.")
    parser.add_argument("--video", type=str, default="", help="Path to recorded video (.mp4/.webm/.avi/.mkv)")
    parser.add_argument("--ros2", action="store_true", help="Launch PyQt5 Capture Studio GUI for live ROS 2 D435i")
    parser.add_argument("--topic", type=str, default="/camera/camera/color/image_raw", help="ROS 2 RGB image topic")
    parser.add_argument("--depth-topic", type=str, default="/camera/camera/aligned_depth_to_color/image_raw", help="ROS 2 Depth image topic")
    parser.add_argument("--out", type=str, required=True, help="Output folder for images + classes.txt")
    parser.add_argument("--interval-sec", type=float, default=0.8, help="Interval in seconds (default: 0.8)")
    parser.add_argument("--min-sharpness", type=float, default=35.0, help="Min Laplacian sharpness (default: 35)")
    parser.add_argument("--min-diff", type=float, default=3.5, help="Min frame difference (default: 3.5)")
    parser.add_argument("--prefix", type=str, default="d435i", help="Filename prefix (default: d435i)")
    args = parser.parse_args()

    if args.video:
        extract_from_video(args.video, args.out, args.interval_sec, args.min_sharpness, args.min_diff, args.prefix)
    elif args.ros2:
        launch_ros2_gui(args.topic, args.depth_topic, args.out, args.interval_sec, args.min_sharpness, args.min_diff, args.prefix)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
