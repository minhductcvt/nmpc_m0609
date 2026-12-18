#!/usr/bin/env python3
"""
Clean, High-FPS RGB-D Vision Node for Doosan M0609 + RealSense D435/D435I.
Powered strictly by YOLO11s-Seg (m0609_seg_v3.pt, 10 classes) + 3D Depth deprojection:
  - Workpieces (6): orange_cube, orange_cyl, green_box, green_cyl, black_box, black_cyl
  - Obstacles  (2): obstacle_pillar, blue_obstacle_box
  - Human Hand (1): human_hand  (from trained 'tay' masks, with 3D velocity tracking)
  - Robot Arm  (1): robot_arm   (subtle outline + gripper-overlap occlusion guard)
"""

import glob
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, PoseStamped
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Float64MultiArray, String
from tf2_msgs.msg import TFMessage
import tf2_ros


LOW_LATENCY_IMAGE_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
)

WORKPIECE_CLASSES = ("orange_cube", "orange_cyl", "green_box", "green_cyl", "black_box", "black_cyl")
OBSTACLE_CLASSES = ("obstacle_pillar", "blue_obstacle_box", "red_obstacle_cyl")
PICK_MAX_DIM_M = 0.082  # Only truly oversized non-occluded blobs (>8.2cm) reclassify to obstacle

CLASS_META: Dict[str, dict] = {
    "orange_cube":       {"color": (0, 120, 255),  "tag": "VUONG CAM", "is_cyl": False, "nominal": (0.060, 0.060, 0.060)},
    "orange_cyl":        {"color": (0, 190, 255),  "tag": "TRU CAM",   "is_cyl": True,  "nominal": (0.045, 0.045, 0.060)},
    "green_box":         {"color": (255, 255, 0),  "tag": "HOP XANH",  "is_cyl": False, "nominal": (0.055, 0.055, 0.055)},
    "green_cyl":         {"color": (60, 230, 80),  "tag": "TRU XANH",  "is_cyl": True,  "nominal": (0.045, 0.045, 0.055)},
    "black_box":         {"color": (225, 225, 225),"tag": "HOP DEN",   "is_cyl": False, "nominal": (0.060, 0.060, 0.060)},
    "black_cyl":         {"color": (160, 210, 255),"tag": "TRU DEN",   "is_cyl": True,  "nominal": (0.060, 0.060, 0.060)},
    "obstacle_pillar":   {"color": (0, 230, 255),  "tag": "YEL-OBS",   "is_cyl": True},
    "blue_obstacle_box": {"color": (255, 110, 40), "tag": "BLUE-OBS",  "is_cyl": False},
    "red_obstacle_cyl":  {"color": (40, 40, 255),  "tag": "RED-OBS",   "is_cyl": True},
    "human_hand":        {"color": (0, 0, 255),    "tag": "TAY",       "is_cyl": False},
    "robot_arm":         {"color": (180, 190, 200),"tag": "ROBOT",     "is_cyl": False},
}


def _import_ultralytics():
    try:
        from ultralytics import YOLO
        return YOLO
    except ImportError:
        for pat in (
            os.path.expanduser("~/yolo_env/lib/python3*/site-packages"),
            os.path.expanduser("~/yolo_env/lib/python3*/dist-packages"),
        ):
            for sp in sorted(glob.glob(pat)):
                if sp not in sys.path:
                    sys.path.append(sp)
        from ultralytics import YOLO
        return YOLO


def resolve_yolo_weights(explicit_path: str = "", prefer_sim: bool = False) -> Optional[str]:
    candidates: List[str] = []
    if explicit_path:
        candidates.append(os.path.expanduser(explicit_path))
    if prefer_sim:
        model_names = ("m0609_seg_v2.2.pt", "m0609_seg_v2.1.pt", "m0609_seg_v2.0.pt", "m0609_seg_v3.pt")
        run_names = ("m0609_seg_v2.2", "m0609_seg_v2.1", "m0609_seg_v2.0", "m0609_seg_v3")
    else:
        model_names = ("m0609_seg_v3.pt", "m0609_seg_v2.2.pt", "m0609_seg_v2.1.pt", "m0609_seg_v2.0.pt")
        run_names = ("m0609_seg_v3", "m0609_seg_v2.2", "m0609_seg_v2.1", "m0609_seg_v2.0")
    src_models = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    ws_models = os.path.expanduser("~/ros2_ws/src/dsr_m0609_nmpc/models")
    pkg_models = ""
    try:
        pkg_models = os.path.join(get_package_share_directory("dsr_m0609_nmpc"), "models")
    except Exception:
        pass
    for m_name in model_names:
        for folder in (ws_models, src_models, pkg_models):
            if folder:
                candidates.append(os.path.join(folder, m_name))
    for r_name in run_names:
        candidates.append(os.path.expanduser(f"~/ros2_ws/yolo_runs/{r_name}/weights/best.pt"))
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def _draw_dashed_circle(
    img: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
    num_dashes: int = 16,
) -> None:
    """Draw a dashed circle to distinguish remembered/occluded obstacles from live detections."""
    r = max(4, int(radius))
    step = 360.0 / max(4, int(num_dashes))
    arc = step * 0.55
    for idx in range(num_dashes):
        start_deg = idx * step
        cv2.ellipse(img, center, (r, r), 0.0, start_deg, start_deg + arc, color, thickness, cv2.LINE_AA)


def quat_to_rot_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw),       2.0 * (qx * qz + qy * qw)],
        [2.0 * (qx * qy + qz * qw),       1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
        [2.0 * (qx * qz - qy * qw),       2.0 * (qy * qz + qx * qw),       1.0 - 2.0 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def compute_m0609_tcp(q: List[float]) -> np.ndarray:
    def _rot(r, p, y):
        cr, sr = math.cos(r), math.sin(r)
        cp, sp = math.cos(p), math.sin(p)
        cy, sy = math.cos(y), math.sin(y)
        rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
        return rz @ ry @ rx

    origins = [
        ([0.0, 0.0, 0.1345], [0.0, 0.0, 0.0]),
        ([0.0, 0.0062, 0.0], [0.0, -1.571, -1.571]),
        ([0.411, 0.0, 0.0], [0.0, 0.0, 1.571]),
        ([0.0, -0.368, 0.0], [1.571, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [-1.571, 0.0, 0.0]),
        ([0.0, -0.121, 0.0], [1.571, 0.0, 0.0]),
    ]
    T = np.eye(4, dtype=np.float64)
    for i in range(6):
        p_o, rpy_o = origins[i]
        Tj = np.eye(4, dtype=np.float64)
        Tj[:3, :3] = _rot(*rpy_o)
        Tj[:3, 3] = p_o
        ca, sa = math.cos(q[i]), math.sin(q[i])
        Tr = np.array([[ca, -sa, 0.0, 0.0], [sa, ca, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        T = T @ Tj @ Tr
    T_tcp = np.eye(4, dtype=np.float64)
    T_tcp[2, 3] = 0.210
    return (T @ T_tcp)[:3, 3]


@dataclass
class Detection2D:
    label: str
    conf: float
    bbox: Tuple[int, int, int, int]
    contour: np.ndarray
    mask: np.ndarray
    area: float
    color_bgr: Tuple[int, int, int]


class TrackedObjectState:
    def __init__(self):
        self.state: str = "MISSING"
        self.last_pose: Optional[List[float]] = None
        self.locked_dims: Optional[List[float]] = None


class YOLOSegDetector:
    def __init__(self, weights_path: str, conf_threshold: float = 0.45, iou_threshold: float = 0.50,
                 imgsz: int = 640, min_area: int = 90):
        YOLO = _import_ultralytics()
        self.name = "yolo11"
        self.weights_path = weights_path
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.min_area = int(min_area)
        self.model = YOLO(weights_path)
        w_base = os.path.basename(weights_path)
        self.version_tag = "V3" if "v3" in w_base else ("V2.2" if "v2.2" in w_base else "YOLO")

    def detect(self, bgr_img: np.ndarray) -> List[Detection2D]:
        res = self.model.predict(
            bgr_img, imgsz=self.imgsz, conf=self.conf_threshold,
            iou=self.iou_threshold, agnostic_nms=True, verbose=False,
        )[0]
        if res.masks is None or res.boxes is None:
            return []
        img_h, img_w = bgr_img.shape[:2]
        detections: List[Detection2D] = []
        for poly, cid, conf in zip(res.masks.xy, res.boxes.cls.cpu().numpy().astype(int), res.boxes.conf.cpu().numpy()):
            if len(poly) < 3:
                continue
            label = str(self.model.names.get(int(cid), cid))
            poly_i = np.round(poly).astype(np.int32)
            poly_i[:, 0] = np.clip(poly_i[:, 0], 0, img_w - 1)
            poly_i[:, 1] = np.clip(poly_i[:, 1], 0, img_h - 1)
            area = float(cv2.contourArea(poly_i))
            if area < self.min_area:
                continue
            mask = np.zeros((img_h, img_w), dtype=np.uint8)
            cv2.fillPoly(mask, [poly_i], 255)
            x, y, w, h = cv2.boundingRect(poly_i)
            color_bgr = CLASS_META.get(label, {}).get("color", (255, 255, 255))
            detections.append(Detection2D(
                label=label, conf=float(conf), bbox=(x, y, w, h),
                contour=poly_i.reshape(-1, 1, 2), mask=mask, area=area, color_bgr=color_bgr,
            ))
        return detections


class Pose3DEstimator:
    def __init__(self, min_depth: float = 0.20, max_depth: float = 3.0):
        self.min_depth = min_depth
        self.max_depth = max_depth
        self._k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def deproject_to_base(
        self, mask: np.ndarray, depth_m: np.ndarray,
        fx: float, fy: float, cx: float, cy: float,
        rot_cb: np.ndarray, trans_cb: np.ndarray,
    ) -> Optional[np.ndarray]:
        eroded = cv2.erode(mask, self._k3, iterations=1)
        use_mask = eroded if cv2.countNonZero(eroded) >= 40 else mask
        vs, us = np.where(use_mask > 0)
        if len(us) < 10:
            return None
        zs = depth_m[vs, us]
        valid = np.isfinite(zs) & (zs >= self.min_depth) & (zs <= self.max_depth)
        if np.count_nonzero(valid) < 10:
            return None
        u_v = us[valid].astype(np.float64)
        v_v = vs[valid].astype(np.float64)
        z_v = zs[valid].astype(np.float64)
        pts_cam = np.column_stack(((u_v - cx) * z_v / fx, (v_v - cy) * z_v / fy, z_v))
        return pts_cam @ rot_cb.T + trans_cb

    @staticmethod
    def _wrap_sym_deg(angle_deg: float, period_deg: float = 90.0) -> float:
        half = period_deg * 0.5
        while angle_deg > half:
            angle_deg -= period_deg
        while angle_deg <= -half:
            angle_deg += period_deg
        return angle_deg

    @staticmethod
    def estimate_workpiece_pose(
        pts_base: np.ndarray, table_z_base: float = 0.0, nominal_h: float = 0.060, is_cyl: bool = False
    ) -> Tuple[float, float, float, float, float, float, float]:
        z_top = float(np.percentile(pts_base[:, 2], 90))
        z_bot = float(np.percentile(pts_base[:, 2], 3))
        above_tbl = z_top - table_z_base
        if above_tbl >= 0.078:
            height_m = float(nominal_h)
        else:
            ref_bot = min(table_z_base + 0.012, max(table_z_base, z_bot))
            height_m = float(np.clip(z_top - ref_bot, 0.02, 0.25))

        top_pts = pts_base[pts_base[:, 2] >= (z_top - 0.008)]
        if len(top_pts) < 12:
            top_pts = pts_base

        x_c = float(np.median(top_pts[:, 0]))
        y_c = float(np.median(top_pts[:, 1]))
        z_grasp = max(table_z_base + 0.015, z_top - 0.5 * height_m)

        yaw_rad = 0.0
        width_m = float(np.clip(np.percentile(top_pts[:, 1], 96) - np.percentile(top_pts[:, 1], 4), 0.02, 0.25))
        depth_m = float(np.clip(np.percentile(top_pts[:, 0], 96) - np.percentile(top_pts[:, 0], 4), 0.02, 0.25))
        if len(top_pts) >= 12:
            rect = cv2.minAreaRect((top_pts[:, :2] * 1000.0).astype(np.float32))
            (cx_mm, cy_mm), (w_r, h_r), ang = rect
            if w_r > 5.0 and h_r > 5.0:
                rx, ry = float(cx_mm) / 1000.0, float(cy_mm) / 1000.0
                if math.hypot(rx - x_c, ry - y_c) < 0.018:
                    x_c, y_c = rx, ry
                depth_m = float(np.clip(max(w_r, h_r) / 1000.0, 0.02, 0.25))
                width_m = float(np.clip(min(w_r, h_r) / 1000.0, 0.02, 0.25))
            if w_r < h_r:
                ang += 90.0
            per = 180.0 if (is_cyl and depth_m > 1.32 * max(0.01, width_m)) else 90.0
            yaw_rad = math.radians(Pose3DEstimator._wrap_sym_deg(ang, per))
        return x_c, y_c, z_grasp, yaw_rad, width_m, depth_m, height_m

    @staticmethod
    def estimate_obstacle_pose(pts_base: np.ndarray, table_z_base: float = 0.0):
        z_vals = pts_base[:, 2]
        above = z_vals > (table_z_base + 0.015)
        pts_clean = pts_base[above] if int(np.count_nonzero(above)) >= max(15, int(0.30 * len(pts_base))) else pts_base
        y_min, y_max = float(np.percentile(pts_clean[:, 1], 3)), float(np.percentile(pts_clean[:, 1], 97))
        x_min, x_max = float(np.percentile(pts_clean[:, 0], 3)), float(np.percentile(pts_clean[:, 0], 97))
        width_m = float(np.clip(y_max - y_min, 0.04, 0.45))
        depth_m = float(np.clip(x_max - x_min, 0.04, 0.45))
        rad = 0.5 * max(width_m, depth_m)
        x_c = float(np.median(pts_clean[:, 0]))
        y_c = float(np.median(pts_clean[:, 1]))
        z_top = float(np.percentile(pts_clean[:, 2], 88))
        h_m = float(np.clip(z_top - table_z_base, 0.02, 0.65))
        return x_c, y_c, z_top, rad, width_m, depth_m, h_m


class DsrVisionNode(Node):
    def __init__(self):
        super().__init__("dsr_vision_node")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("camera_frame", "d435_color_optical_frame")
        self.declare_parameter("auto_publish_nmpc_obstacle", False)
        self.declare_parameter("detector_type", "auto")
        self.declare_parameter("yolo_model_path", "")
        self.declare_parameter("yolo_conf", 0.45)
        self.declare_parameter("yolo_iou", 0.50)
        self.declare_parameter("workspace_mode", "auto")
        self.declare_parameter("camera_source", "auto")
        self.declare_parameter("table_z_base_m", 0.0)

        self.base_frame = str(self.get_parameter("base_frame").value)
        self.camera_frame = str(self.get_parameter("camera_frame").value)
        self.auto_pub_obs = bool(self.get_parameter("auto_publish_nmpc_obstacle").value)
        self.workspace_mode = str(self.get_parameter("workspace_mode").value).strip().lower()
        self.camera_source_arg = str(self.get_parameter("camera_source").value).strip().lower()
        self.table_z_base_m = float(self.get_parameter("table_z_base_m").value)
        self.camera_source = self._resolve_camera_source()
        self.sim_ground_truth = (self.workspace_mode == "sim") or (self.workspace_mode == "auto" and self.camera_source == "ros")
        self.sim_gz_poses: Dict[str, dict] = {}
        self._sim_last_pub_ts = 0.0

        if self.sim_ground_truth:
            self.detector = None
            self.get_logger().info("SIM Ground-Truth Mode active (Camera YOLO disabled; reading Gazebo /sim/gz_poses)")
        else:
            weights = resolve_yolo_weights(str(self.get_parameter("yolo_model_path").value).strip(), prefer_sim=False)
            if weights is None:
                raise RuntimeError("No trained YOLO-Seg model weights found (expected models/m0609_seg_v3.pt)")
            self.detector = YOLOSegDetector(
                weights_path=weights,
                conf_threshold=float(self.get_parameter("yolo_conf").value),
                iou_threshold=float(self.get_parameter("yolo_iou").value),
            )
            self.get_logger().info(f"Loaded YOLO11-Seg weights: {weights}")

        self.estimator = Pose3DEstimator()
        self.bridge = CvBridge()
        if self.sim_ground_truth:
            self.tf_buffer = None
            self.tf_listener = None
        else:
            self.tf_buffer = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.cam_info: Optional[CameraInfo] = None
        self.latest_depth_m: Optional[np.ndarray] = None
        self.current_q: List[float] = [-3.0634, 0.0897, 1.5841, 0.0070, 1.4519, 4.8405]
        self.has_joint_state = False
        self.last_joint_ts = 0.0
        self.tcp_pos = compute_m0609_tcp(self.current_q)
        self.gripper_closed = False
        self.dyn_obs_state: Optional[List[float]] = None
        self.dyn_obs_ts = 0.0

        self.trackers: Dict[str, TrackedObjectState] = {
            cls: TrackedObjectState()
            for cls in ("target_box", "orange_cube", "orange_cyl", "green_box", "green_cyl",
                        "black_box", "black_cyl", "obstacle_pillar", "blue_obstacle_box",
                        "red_obstacle_cyl", "human_hand", "conveyor")
        }
        self.active_target_kind: Optional[str] = None
        self.part_tracks: Dict[int, dict] = {}
        self.obs_tracks: Dict[int, dict] = {}
        self.hand_tracks: Dict[int, dict] = {}
        self.max_obs_seen: Dict[str, int] = {}
        self.max_obs_seen_ts: Dict[str, float] = {}
        self.max_hands_seen: int = 0
        self.max_hands_seen_ts: float = 0.0
        self.next_part_id = 1
        self._last_fps_ts = time.monotonic()
        self._fps_ema = 0.0
        self._morph_k13 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        self._morph_k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

        self._stop_event = threading.Event()
        self._rs_lock = threading.Lock()
        self._rs_event = threading.Event()
        self._rs_latest = None
        self._rs_threads: List[threading.Thread] = []

        self.create_subscription(JointState, "/dsr01/joint_states", self._on_joint_states, 10)
        self.create_subscription(JointState, "/joint_states", self._on_joint_states, 10)
        self.create_subscription(Float64MultiArray, "/dynamic_obstacle/state", self._on_dyn_obs, 10)

        self.box_pose_pub = self.create_publisher(PoseStamped, "/vision/target_box_pose", 10)
        self.obs_pose_pub = self.create_publisher(PointStamped, "/vision/obstacle_pose", 10)
        self.obs_info_pub = self.create_publisher(Float64MultiArray, "/vision/obstacle_info", 10)
        self.nmpc_obs_pub = self.create_publisher(PointStamped, "/nmpc/obstacle", 10)
        self.nmpc_obs_info_pub = self.create_publisher(Float64MultiArray, "/nmpc/obstacle_info", 10)
        self.nmpc_obs_array_pub = self.create_publisher(Float64MultiArray, "/nmpc/obstacles_array", 10)
        self.debug_img_pub = self.create_publisher(Image, "/vision/debug_image", LOW_LATENCY_IMAGE_QOS)
        self.status_pub = self.create_publisher(String, "/vision/status", 10)

        if self.camera_source == "realsense":
            t_cap = threading.Thread(target=self._rs_capture_loop, daemon=True)
            t_proc = threading.Thread(target=self._rs_process_loop, daemon=True)
            self._rs_threads = [t_cap, t_proc]
            t_cap.start()
            t_proc.start()
        else:
            self.create_subscription(CameraInfo, "/camera/color/camera_info", self._on_cam_info, qos_profile_sensor_data)
            self.create_subscription(Image, "/camera/aligned_depth_to_color/image_raw", self._on_depth, LOW_LATENCY_IMAGE_QOS)
            self.create_subscription(Image, "/camera/color/image_raw", self._on_color, LOW_LATENCY_IMAGE_QOS)

        det_label = "sim_gt" if self.sim_ground_truth else os.path.basename(self.detector.weights_path)
        self.get_logger().info(
            f"Clean Vision Node Ready (source='{self.camera_source}' | model='{det_label}' | workspace='{self.workspace_mode}')"
        )

        if self.sim_ground_truth:
            self.create_subscription(TFMessage, "/sim/gz_poses", self._on_sim_gz_poses, 10)
            self.create_subscription(TFMessage, "/sim/gz_dyn_poses", self._on_sim_gz_poses, 10)
            self._init_gz_direct_pose_sub()
            self._sim_timer = self.create_timer(0.04, self._sim_gt_timer_tick)

    def _resolve_camera_source(self) -> str:
        if self.camera_source_arg in ("ros", "realsense"):
            return self.camera_source_arg
        return "realsense" if (self.workspace_mode == "real" or "camera_color" in self.camera_frame) else "ros"

    def _resolve_workspace_mode(self, optical_frame: str) -> str:
        if self.workspace_mode in ("sim", "real"):
            return self.workspace_mode
        return "sim" if "d435" in optical_frame else "real"

    def _rs_capture_loop(self):
        import pyrealsense2 as rs

        def _open():
            for attempt in range(5):
                pipe, cfg = rs.pipeline(), rs.config()
                cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
                cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
                try:
                    prof = pipe.start(cfg)
                    try:
                        ds = prof.get_device().first_depth_sensor()
                        if ds.supports(rs.option.visual_preset):
                            ds.set_option(rs.option.visual_preset, 3.0)
                        if ds.supports(rs.option.laser_power):
                            ds.set_option(rs.option.laser_power, 220.0)
                    except Exception:
                        pass
                    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
                    return pipe, rs.align(rs.stream.color), intr
                except RuntimeError as exc:
                    if attempt == 0:
                        self.get_logger().warn(f"D435I start retry ({exc}); hardware_reset...")
                        devs = rs.context().query_devices()
                        if len(devs) == 0:
                            raise
                        try:
                            devs[0].hardware_reset()
                        except Exception:
                            pass
                        time.sleep(4.5)
                    elif attempt < 4:
                        time.sleep(1.2)
                    else:
                        raise

        pipeline = None
        timeouts = 0
        try:
            pipeline, align, intr = _open()
            self.get_logger().info("Direct pyrealsense2 D435I capture active @ 640x480 30 FPS")
            while not self._stop_event.is_set():
                try:
                    frames = pipeline.wait_for_frames(3000)
                    timeouts = 0
                except RuntimeError:
                    timeouts += 1
                    if timeouts >= 2:
                        try:
                            pipeline.stop()
                        except Exception:
                            pass
                        pipeline, align, intr = _open()
                        timeouts = 0
                    continue
                aligned = align.process(frames)
                df, cf = aligned.get_depth_frame(), aligned.get_color_frame()
                if not df or not cf:
                    continue
                bgr = np.asanyarray(cf.get_data()).copy()
                depth_m = np.asanyarray(df.get_data()).astype(np.float32) * float(df.get_units())
                with self._rs_lock:
                    self._rs_latest = (bgr, depth_m, float(intr.fx), float(intr.fy), float(intr.ppx), float(intr.ppy),
                                       self.get_clock().now().to_msg())
                self._rs_event.set()
        except Exception as exc:
            self.get_logger().error(f"pyrealsense2 loop error: {exc}")
        finally:
            if pipeline is not None:
                try:
                    pipeline.stop()
                except Exception:
                    pass

    def _rs_process_loop(self):
        while not self._stop_event.is_set():
            if not self._rs_event.wait(timeout=0.2):
                continue
            self._rs_event.clear()
            with self._rs_lock:
                item, self._rs_latest = self._rs_latest, None
            if item is not None:
                bgr, depth_m, fx, fy, cx, cy, stamp = item
                self.latest_depth_m = depth_m
                self._process_rgbd_frame(bgr, depth_m, fx, fy, cx, cy, stamp, self.camera_frame)

    def destroy_node(self):
        self._stop_event.set()
        self._rs_event.set()
        for th in self._rs_threads:
            if th.is_alive():
                th.join(timeout=1.5)
        super().destroy_node()

    def _on_cam_info(self, msg: CameraInfo):
        self.cam_info = msg

    def _on_dyn_obs(self, msg: Float64MultiArray):
        if len(msg.data) >= 7:
            self.dyn_obs_state = list(msg.data[:7])
            self.dyn_obs_ts = time.monotonic()

    def _is_dynamic_obs_active(self) -> bool:
        return self.dyn_obs_state is not None and (time.monotonic() - self.dyn_obs_ts) < 1.0 and self.dyn_obs_state[6] > 0.5

    def _on_joint_states(self, msg: JointState):
        updated = False
        for i, name in enumerate(msg.name):
            if name.startswith("joint_") and len(name) == 7 and name[6].isdigit():
                idx = int(name[6]) - 1
                if 0 <= idx < 6 and i < len(msg.position):
                    self.current_q[idx] = float(msg.position[i])
                    updated = True
            elif name == "robotiq_85_left_knuckle_joint" and i < len(msg.position):
                self.gripper_closed = float(msg.position[i]) > 0.16
        if updated:
            self.has_joint_state = True
            self.last_joint_ts = time.monotonic()
            self.tcp_pos = compute_m0609_tcp(self.current_q)

    def _on_depth(self, msg: Image):
        raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        self.latest_depth_m = raw.astype(np.float32) * (0.001 if raw.dtype == np.uint16 else 1.0)

    def _on_color(self, msg: Image):
        if self.sim_ground_truth:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            fx = fy = cx = cy = None
            if self.cam_info is not None:
                fx, fy = float(self.cam_info.k[0]), float(self.cam_info.k[4])
                cx, cy = float(self.cam_info.k[2]), float(self.cam_info.k[5])
            self._publish_sim_ground_truth(
                bgr=bgr, fx=fx, fy=fy, cx=cx, cy=cy,
                stamp=msg.header.stamp, optical_frame=msg.header.frame_id or self.camera_frame,
            )
            return
        if self.cam_info is None or self.latest_depth_m is None:
            return
        bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        if self.latest_depth_m.shape[:2] != bgr.shape[:2]:
            return
        fx, fy, cx, cy = float(self.cam_info.k[0]), float(self.cam_info.k[4]), float(self.cam_info.k[2]), float(self.cam_info.k[5])
        if fx > 1e-3 and fy > 1e-3:
            self._process_rgbd_frame(bgr, self.latest_depth_m, fx, fy, cx, cy, msg.header.stamp, msg.header.frame_id or self.camera_frame)

    def _init_gz_direct_pose_sub(self):
        self._gz_pose_node = None
        try:
            import gz.transport13 as gz_transport
            from gz.msgs10 import pose_v_pb2
            gnode = gz_transport.Node()

            def _on_gz_pose_v(msg):
                now_t = time.monotonic()
                for pose in msg.pose:
                    self._ingest_sim_pose(
                        pose.name,
                        pose.position.x, pose.position.y, pose.position.z,
                        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w,
                        now_t,
                    )

            for wname in ("m0609_rail_world", "m0609_dynamic_obstacle_world"):
                gnode.subscribe(pose_v_pb2.Pose_V, f"/world/{wname}/pose/info", _on_gz_pose_v)
                gnode.subscribe(pose_v_pb2.Pose_V, f"/world/{wname}/dynamic_pose/info", _on_gz_pose_v)
            self._gz_pose_node = gnode
            self.get_logger().info("Direct gz.transport13 Pose_V fallback active for Gazebo SIM.")
        except Exception:
            pass

    @staticmethod
    def _classify_sim_model(raw_name: str) -> Optional[Tuple[str, str, str]]:
        if not raw_name or "::" in raw_name:
            return None
        name = raw_name.split("/")[-1] if "/" in raw_name else raw_name
        if not name or name.startswith(("hybrid_", "m0609", "wooden_", "doosan_", "ground_", "sorting_", "camera_", "realsense_", "conveyor_", "manual_")):
            return None
        if name.startswith(("target_", "spawned_")):
            for kind in WORKPIECE_CLASSES:
                if kind in name:
                    return (name, "wp", kind)
            return None
        if name in ("obstacle_rail_yellow", "obstacle_pillar_2", "obstacle_circle", "obstacle_zigzag") or "obstacle_pillar" in name:
            return (name, "obs", "obstacle_pillar")
        if name == "blue_obstacle_box":
            return (name, "obs", "blue_obstacle_box")
        if name == "human_hand_marker":
            return (name, "hand", "human_hand")
        return None

    def _ingest_sim_pose(self, raw_name: str, wx: float, wy: float, wz: float,
                         qx: float, qy: float, qz: float, qw: float, now_t: float):
        cls_info = self._classify_sim_model(raw_name)
        if cls_info is None:
            return
        clean_name, cat, kind = cls_info
        bx = float(wx)
        by = float(wy)
        bz = float(wz) - 0.750
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        vx, vy = 0.0, 0.0
        prev = self.sim_gz_poses.get(clean_name)
        if prev is not None:
            dt = now_t - prev["ts"]
            if 0.005 < dt < 0.50:
                rvx = float(np.clip((bx - prev["x"]) / dt, -0.8, 0.8))
                rvy = float(np.clip((by - prev["y"]) / dt, -0.8, 0.8))
                vx = 0.5 * prev["vx"] + 0.5 * rvx
                vy = 0.5 * prev["vy"] + 0.5 * rvy
        self.sim_gz_poses[clean_name] = {
            "cat": cat, "kind": kind,
            "x": bx, "y": by, "z": bz, "yaw": yaw,
            "vx": vx, "vy": vy, "ts": now_t,
        }

    def _on_sim_gz_poses(self, msg: TFMessage):
        now_t = time.monotonic()
        for tf in msg.transforms:
            t = tf.transform.translation
            q = tf.transform.rotation
            self._ingest_sim_pose(tf.child_frame_id, t.x, t.y, t.z, q.x, q.y, q.z, q.w, now_t)

    def _sim_gt_timer_tick(self):
        if (time.monotonic() - self._sim_last_pub_ts) >= 0.08:
            self._publish_sim_ground_truth(stamp=self.get_clock().now().to_msg(), optical_frame=self.camera_frame)

    def _publish_sim_ground_truth(
        self,
        bgr: Optional[np.ndarray] = None,
        fx: Optional[float] = None, fy: Optional[float] = None,
        cx: Optional[float] = None, cy: Optional[float] = None,
        stamp=None, optical_frame: str = "d435_color_optical_frame",
    ):
        now_t = time.monotonic()
        self._sim_last_pub_ts = now_t
        if stamp is None:
            stamp = self.get_clock().now().to_msg()
        dt_fps = max(1e-4, now_t - self._last_fps_ts)
        self._last_fps_ts = now_t
        self._fps_ema = (min(60.0, 1.0 / dt_fps) if self._fps_ema <= 0.1
                         else 0.85 * self._fps_ema + 0.15 * min(60.0, 1.0 / dt_fps))

        active_wp = []
        multi_obstacles: List[dict] = []
        hands_status: List[dict] = []
        yel_obs_added = False

        for model_name, info in list(self.sim_gz_poses.items()):
            if (now_t - info["ts"]) > 2.5:
                continue
            bx, by, bz = info["x"], info["y"], info["z"]
            if not (-0.95 <= bx <= 0.10 and -0.75 <= by <= 0.75 and -0.05 <= bz <= 0.65):
                continue
            cat, kind = info["cat"], info["kind"]
            if cat == "wp":
                active_wp.append((model_name, info))
            elif cat == "obs":
                if kind == "obstacle_pillar":
                    if self._is_dynamic_obs_active() and not yel_obs_added:
                        dx_o, dy_o, dvx, dvy, dz_top, drad, _ = self.dyn_obs_state
                        multi_obstacles.append({
                            "kind": kind, "x": round(dx_o, 4), "y": round(dy_o, 4),
                            "z_top": round(max(0.08, dz_top), 4), "r": round(max(0.04, drad), 4),
                            "is_hand": False, "occluded": False, "vx": round(dvx, 3), "vy": round(dvy, 3),
                            "dims": [0.096, 0.096, round(max(0.08, dz_top), 4)],
                        })
                        yel_obs_added = True
                    else:
                        z_top = max(0.08, 2.0 * bz)
                        multi_obstacles.append({
                            "kind": kind, "x": round(bx, 4), "y": round(by, 4),
                            "z_top": round(z_top, 4), "r": 0.050,
                            "is_hand": False, "occluded": False, "vx": round(info["vx"], 3), "vy": round(info["vy"], 3),
                            "dims": [0.096, 0.096, round(z_top, 4)],
                        })
                else:  # blue_obstacle_box
                    z_top = max(0.08, bz + 0.050)
                    multi_obstacles.append({
                        "kind": kind, "x": round(bx, 4), "y": round(by, 4),
                        "z_top": round(z_top, 4), "r": 0.058,
                        "is_hand": False, "occluded": False, "vx": round(info["vx"], 3), "vy": round(info["vy"], 3),
                        "dims": [0.10, 0.10, 0.10],
                    })
            elif cat == "hand":
                z_top = max(0.08, bz + 0.080)
                h_idx = len(hands_status) + 1
                multi_obstacles.append({
                    "kind": "human_hand", "x": round(bx, 4), "y": round(by, 4),
                    "z_top": round(z_top, 4), "r": 0.075,
                    "is_hand": True, "occluded": False, "holding_wp": False,
                    "vx": round(info["vx"], 3), "vy": round(info["vy"], 3),
                    "dims": [0.15, 0.15, 0.16],
                })
                hands_status.append({
                    "id": h_idx, "pose": [round(bx, 3), round(by, 3), round(z_top, 3)],
                    "r": 0.075, "holding_wp": False, "occluded": False,
                    "speed": round(math.hypot(info["vx"], info["vy"]), 3),
                })

        if self._is_dynamic_obs_active() and not yel_obs_added:
            dx_o, dy_o, dvx, dvy, dz_top, drad, _ = self.dyn_obs_state
            multi_obstacles.append({
                "kind": "obstacle_pillar", "x": round(dx_o, 4), "y": round(dy_o, 4),
                "z_top": round(max(0.08, dz_top), 4), "r": round(max(0.04, drad), 4),
                "is_hand": False, "occluded": False, "vx": round(dvx, 3), "vy": round(dvy, 3),
                "dims": [0.096, 0.096, round(max(0.08, dz_top), 4)],
            })

        active_wp.sort(key=lambda item: -float(item[1]["y"]))
        detected_items: List[dict] = []
        best_by_class: Dict[str, Optional[dict]] = {cls: None for cls in WORKPIECE_CLASSES}
        for idx, (_mname, info) in enumerate(active_wp, start=1):
            kind_p = info["kind"]
            bx, by, bz, pyaw = info["x"], info["y"], info["z"], info["yaw"]
            nom = list(CLASS_META[kind_p].get("nominal", (0.060, 0.060, 0.060)))
            z_top_m = bz + 0.5 * nom[2]
            in_drop_tray = (-0.57 <= bx <= -0.25) and (0.07 <= by <= 0.47)
            in_pz = (-0.85 <= bx <= -0.10) and (-0.62 <= by <= 0.62) and (not in_drop_tray)
            is_stk = z_top_m >= 0.078
            item_d = {
                "id": idx, "kind": kind_p,
                "pose": [round(bx, 4), round(by, 4), round(bz, 4), round(pyaw, 4)],
                "dims": [round(v, 4) for v in nom],
                "z_top": round(z_top_m, 4),
                "in_zone": bool(in_pz), "in_conveyor": False,
                "stacked": bool(is_stk), "lying": False,
                "held_by_hand": False, "near_hand": False,
                "hand_dir": [0.0, 0.0], "hand_speed": 0.0, "occluded_under_stack": False,
            }
            detected_items.append(item_d)
            if best_by_class[kind_p] is None:
                best_by_class[kind_p] = item_d
            self.trackers[kind_p].state = "OK"
            self.trackers[kind_p].last_pose = item_d["pose"]
            self.trackers[kind_p].locked_dims = item_d["dims"]

        for cls_name in WORKPIECE_CLASSES:
            if best_by_class[cls_name] is None:
                self.trackers[cls_name].state = "MISSING"
                self.trackers[cls_name].last_pose = None
                self.trackers[cls_name].locked_dims = None

        if multi_obstacles:
            ref_x, ref_y = (float(self.tcp_pos[0]), float(self.tcp_pos[1])) if self.has_joint_state else (-0.42, 0.0)
            primary = min(multi_obstacles, key=lambda ob: math.hypot(ob["x"] - ref_x, ob["y"] - ref_y) - ob["r"] - (0.14 if ob["is_hand"] else 0.0))
            tr_obs = self.trackers["obstacle_pillar"]
            tr_obs.state = "OK"
            tr_obs.last_pose = [primary["x"], primary["y"], primary["z_top"], primary["r"]]
            tr_obs.locked_dims = primary["dims"]
            if not self._is_dynamic_obs_active():
                obs_msg = PointStamped()
                obs_msg.header.stamp, obs_msg.header.frame_id = stamp, self.base_frame
                obs_msg.point.x, obs_msg.point.y, obs_msg.point.z = primary["x"], primary["y"], primary["z_top"] * 0.5
                info_msg = Float64MultiArray()
                info_msg.data = [primary["x"], primary["y"], primary["z_top"], primary["r"], primary["vx"], primary["vy"]]
                self.obs_pose_pub.publish(obs_msg)
                self.obs_info_pub.publish(info_msg)
                if self.auto_pub_obs:
                    self.nmpc_obs_pub.publish(obs_msg)
                    self.nmpc_obs_info_pub.publish(info_msg)
        else:
            self.trackers["obstacle_pillar"].state = "MISSING"

        if self.auto_pub_obs and not self._is_dynamic_obs_active():
            arr_msg = Float64MultiArray()
            arr_data = [float(len(multi_obstacles))]
            for ob in multi_obstacles[:12]:
                arr_data.extend([float(ob["x"]), float(ob["y"]), float(ob["z_top"]), float(ob["r"]),
                                 1.0 if ob["is_hand"] else 0.0, float(ob["vx"]), float(ob["vy"])])
            arr_msg.data = arr_data
            self.nmpc_obs_array_pub.publish(arr_msg)

        if detected_items:
            top_wp = detected_items[0]
            self.active_target_kind = top_wp["kind"]
            self.trackers["target_box"].state = "OK"
            self.trackers["target_box"].last_pose = top_wp["pose"]
            self.trackers["target_box"].locked_dims = top_wp["dims"]
            bp = PoseStamped()
            bp.header.stamp, bp.header.frame_id = stamp, self.base_frame
            bp.pose.position.x, bp.pose.position.y, bp.pose.position.z = top_wp["pose"][:3]
            bp.pose.orientation.z = math.sin(top_wp["pose"][3] * 0.5)
            bp.pose.orientation.w = math.cos(top_wp["pose"][3] * 0.5)
            self.box_pose_pub.publish(bp)
        else:
            self.trackers["target_box"].state = "MISSING"

        status_msg = String()
        status_msg.data = json.dumps({
            "detector_mode": "sim_ground_truth",
            "workspace_mode": "sim",
            "box_state": self.trackers["target_box"].state,
            "obs_state": self.trackers["obstacle_pillar"].state,
            "box_pose": self.trackers["target_box"].last_pose,
            "obs_info": self.trackers["obstacle_pillar"].last_pose,
            "box_dims": self.trackers["target_box"].locked_dims,
            "obs_dims": self.trackers["obstacle_pillar"].locked_dims,
            "target_kind": self.active_target_kind,
            "orange_pose": self.trackers["orange_cube"].last_pose,
            "orange_cyl_pose": self.trackers["orange_cyl"].last_pose,
            "green_box_pose": self.trackers["green_box"].last_pose,
            "green_pose": self.trackers["green_cyl"].last_pose,
            "black_box_pose": self.trackers["black_box"].last_pose,
            "black_cyl_pose": self.trackers["black_cyl"].last_pose,
            "orange_in_zone": bool(best_by_class["orange_cube"] or best_by_class["orange_cyl"]),
            "green_in_zone": bool(best_by_class["green_cyl"] or best_by_class["green_box"]),
            "conveyor_pose": None,
            "conveyor_items": [],
            "detected_items": detected_items,
            "obstacles": multi_obstacles,
            "hands": hands_status,
            "human_warning": bool(len(hands_status) > 0),
        })
        self.status_pub.publish(status_msg)

        if bgr is not None and fx is not None and fx > 1e-3:
            debug_img = bgr.copy()
            img_h, img_w = debug_img.shape[:2]
            tf_res = self._lookup_cam_to_base(optical_frame)
            if tf_res is not None:
                rot_cb, trans_cb = tf_res
                for it in detected_items:
                    px_p = it["pose"]
                    uv = self._project_base_to_pixel(px_p[0], px_p[1], px_p[2] + 0.025, rot_cb, trans_cb, fx, fy, cx, cy)
                    if uv is not None:
                        col = CLASS_META[it["kind"]]["color"]
                        tag_wp = CLASS_META[it["kind"]]["tag"]
                        if CLASS_META[it["kind"]]["is_cyl"]:
                            cv2.circle(debug_img, uv, 18, col, 2, cv2.LINE_AA)
                        else:
                            cv2.rectangle(debug_img, (uv[0] - 18, uv[1] - 18), (uv[0] + 18, uv[1] + 18), col, 2)
                        lbl_wp = f"#{it['id']} {tag_wp}"
                        tx, ty = max(6, uv[0] - 46), max(20, uv[1] - 24)
                        (tw, th), _ = cv2.getTextSize(lbl_wp, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 2)
                        cv2.rectangle(debug_img, (tx - 3, ty - th - 3), (tx + tw + 3, ty + 3), (15, 23, 42), -1)
                        cv2.putText(debug_img, lbl_wp, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 2)
                for ob in multi_obstacles:
                    uv = self._project_base_to_pixel(ob["x"], ob["y"], ob["z_top"] * 0.6, rot_cb, trans_cb, fx, fy, cx, cy)
                    if uv is not None:
                        col = CLASS_META.get(ob["kind"], {}).get("color", (0, 230, 255))
                        tag = CLASS_META.get(ob["kind"], {}).get("tag", "OBS")
                        h_cm = int(round(max(0.0, ob["z_top"]) * 100.0))
                        rad_px = max(18, int(round(ob["r"] * 380.0)))
                        cv2.circle(debug_img, uv, rad_px, col, 2, cv2.LINE_AA)
                        lbl = f"TAY Z={ob['z_top']:.2f}m" if ob["is_hand"] else f"[NE] {tag} H={h_cm}cm"
                        tx, ty = max(6, uv[0] - 48), max(20, uv[1] - rad_px - 6)
                        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 2)
                        cv2.rectangle(debug_img, (tx - 3, ty - th - 3), (tx + tw + 3, ty + 3), (15, 23, 42), -1)
                        cv2.putText(debug_img, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2)
            hud = f"SIM GROUND-TRUTH (NO CAM AI) | {self._fps_ema:.1f} FPS | Gap:{len(detected_items)} Ne:{len(multi_obstacles)} Tay:{len(hands_status)}"
            cv2.putText(debug_img, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 255, 160), 2)
            cv2.drawMarker(debug_img, (img_w // 2, img_h // 2), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)
            out_msg = self.bridge.cv2_to_imgmsg(debug_img, encoding="bgr8")
            out_msg.header.stamp, out_msg.header.frame_id = stamp, optical_frame
            self.debug_img_pub.publish(out_msg)

    def _lookup_cam_to_base(self, optical_frame: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self.sim_ground_truth or self.tf_buffer is None:
            # Matches static D435 camera transform in gazebo_pick_and_place.launch.py
            return (
                np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64),
                np.array([-0.45, 0.00, 1.147], dtype=np.float64),
            )
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, optical_frame, rclpy.time.Time())
            t, q = tf.transform.translation, tf.transform.rotation
            return quat_to_rot_matrix(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z], dtype=np.float64)
        except Exception as exc:
            self.get_logger().warn(f"Waiting TF {self.base_frame}<-{optical_frame}: {exc}", throttle_duration_sec=2.0)
            return None

    @staticmethod
    def _circle_robot_overlap_ratio(
        u: float, v: float, r_px: int, robot_occ_mask: Optional[np.ndarray], img_w: int, img_h: int
    ) -> float:
        if robot_occ_mask is None:
            return 0.0
        cu = int(min(max(0, round(u)), img_w - 1))
        cv_i = int(min(max(0, round(v)), img_h - 1))
        r = max(8, int(r_px))
        x0, x1 = max(0, cu - r), min(img_w, cu + r + 1)
        y0, y1 = max(0, cv_i - r), min(img_h, cv_i + r + 1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        circ = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.circle(circ, (cu - x0, cv_i - y0), r, 255, -1)
        total = cv2.countNonZero(circ)
        covered = cv2.countNonZero(cv2.bitwise_and(circ, robot_occ_mask[y0:y1, x0:x1]))
        return float(covered) / float(max(1, total))

    @staticmethod
    def _project_base_to_pixel(
        x: float, y: float, z: float,
        rot_cb: np.ndarray, trans_cb: np.ndarray,
        fx: float, fy: float, cx: float, cy: float,
    ) -> Optional[Tuple[int, int]]:
        p_cam = rot_cb.T @ (np.array([x, y, z], dtype=np.float64) - trans_cb)
        if p_cam[2] <= 0.05:
            return None
        return (int(round(fx * p_cam[0] / p_cam[2] + cx)), int(round(fy * p_cam[1] / p_cam[2] + cy)))

    def _process_rgbd_frame(self, bgr: np.ndarray, depth_m: np.ndarray,
                            fx: float, fy: float, cx: float, cy: float, stamp, optical_frame: str):
        tf_res = self._lookup_cam_to_base(optical_frame)
        if tf_res is None:
            return
        rot_cb, trans_cb = tf_res
        mode_now = self._resolve_workspace_mode(optical_frame)
        tbl_z = self.table_z_base_m if mode_now == "real" else 0.0

        t0 = time.monotonic()
        detections = self.detector.detect(bgr)
        inf_ms = (time.monotonic() - t0) * 1000.0
        now_t = time.monotonic()
        dt_fps = max(1e-4, now_t - self._last_fps_ts)
        self._last_fps_ts = now_t
        self._fps_ema = (min(60.0, 1.0 / dt_fps) if self._fps_ema <= 0.1
                         else 0.85 * self._fps_ema + 0.15 * min(60.0, 1.0 / dt_fps))

        debug_img = bgr.copy()
        img_h, img_w = bgr.shape[:2]

        # Collect robot mask union to isolate overlapping gripper pixels during pick
        robot_mask_union = np.zeros((img_h, img_w), dtype=np.uint8)
        for det in detections:
            if det.label == "robot_arm":
                robot_mask_union = cv2.bitwise_or(robot_mask_union, det.mask)
                cv2.drawContours(debug_img, [det.contour], -1, CLASS_META["robot_arm"]["color"], 1)
        has_robot_mask = np.count_nonzero(robot_mask_union) > 0
        robot_occ_mask = cv2.dilate(robot_mask_union, self._morph_k9) if has_robot_mask else None

        multi_obstacles: List[dict] = []
        hands_status: List[dict] = []
        raw_workpieces: List[tuple] = []
        matched_obs_ids = set()
        matched_hand_ids = set()
        live_obs_by_kind: Dict[str, int] = {}
        hand_mask_union = np.zeros((img_h, img_w), dtype=np.uint8)

        for det in detections:
            if det.label == "robot_arm":
                continue

            x, y, w, h = det.bbox
            obj_mask = det.mask
            robot_occ = False
            if has_robot_mask and det.label in WORKPIECE_CLASSES:
                ov = int(cv2.countNonZero(cv2.bitwise_and(det.mask, robot_mask_union)))
                robot_occ = ov >= max(20, int(0.08 * max(1.0, det.area)))
                if ov > 0:
                    clean_m = cv2.bitwise_and(det.mask, cv2.bitwise_not(robot_mask_union))
                    if cv2.countNonZero(clean_m) >= max(25, int(0.15 * det.area)):
                        obj_mask = clean_m

            pts_base = self.estimator.deproject_to_base(obj_mask, depth_m, fx, fy, cx, cy, rot_cb, trans_cb)
            if pts_base is None:
                continue

            if det.label in WORKPIECE_CLASSES:
                is_cyl = CLASS_META[det.label]["is_cyl"]
                nom_w, nom_d, nom_h = CLASS_META[det.label].get("nominal", (0.060, 0.060, 0.060))
                bx, by, bz, yaw, bw, bd, bh = self.estimator.estimate_workpiece_pose(pts_base, tbl_z, nom_h, is_cyl=is_cyl)
                if det.label in ("black_box", "black_cyl"):
                    # Compensate sparse IR depth reflections on matte black surfaces with known 6x6x6 cm geometry
                    if bw < 0.048: bw = nom_w
                    if bd < 0.048: bd = nom_d
                    if bh < 0.045:
                        bh = nom_h
                        bz = max(tbl_z + 0.015, tbl_z + 0.5 * nom_h)
                near_tcp = bool(self.has_joint_state and (now_t - self.last_joint_ts) < 1.5 and
                                math.hypot(bx - float(self.tcp_pos[0]), by - float(self.tcp_pos[1])) < 0.14)
                occluded = robot_occ or near_tcp

                matched_tr = None
                for tr in self.part_tracks.values():
                    if tr["kind"] == det.label and math.hypot(bx - tr["pose"][0], by - tr["pose"][1]) < 0.12:
                        matched_tr = tr
                        break

                if max(bw, bd) >= PICK_MAX_DIM_M and not occluded and matched_tr is None:
                    ox, oy, oz_top, orad, ow, od, oh = self.estimator.estimate_obstacle_pose(pts_base, tbl_z)
                    multi_obstacles.append({
                        "kind": f"oversized_{det.label}", "x": round(ox, 4), "y": round(oy, 4),
                        "z_top": round(max(0.08, oz_top), 4), "r": round(max(0.045, min(0.14, orad)), 4),
                        "is_hand": False, "vx": 0.0, "vy": 0.0,
                        "dims": [round(ow, 4), round(od, 4), round(oh, 4)],
                    })
                    cv2.drawContours(debug_img, [det.contour], -1, (0, 0, 255), 2)
                    cv2.putText(debug_img, f"[NE] QUA CO {det.conf:.2f}", (x, max(18, y - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)
                    continue

                if occluded and matched_tr is not None:
                    bw, bd, bh = [float(v) for v in matched_tr["dims"][:3]]

                in_drop_tray = (-0.57 <= bx <= -0.25) and (0.07 <= by <= 0.47)
                in_pick = (-0.85 <= bx <= -0.10) and (-0.62 <= by <= 0.62) and (not in_drop_tray)
                is_stacked = ((bz + 0.5 * bh - tbl_z) >= 0.078) and (not occluded)
                is_lying = is_cyl and (max(bw, bd) > 1.32 * max(0.01, min(bw, bd)))
                if is_cyl and not is_lying:
                    yaw = 0.0
                raw_workpieces.append((det, [bx, by, bz, yaw], [bw, bd, bh], in_pick, occluded, is_stacked, is_lying))

            elif det.label in OBSTACLE_CLASSES:
                ox, oy, oz_top, orad, ow, od, oh = self.estimator.estimate_obstacle_pose(pts_base, tbl_z)
                if (oz_top - tbl_z) < 0.045:
                    continue
                if det.label == "blue_obstacle_box":
                    orad = max(orad, min(0.11, max(ow, od) * 0.58))
                dyn_active = bool(det.label == "obstacle_pillar" and self._is_dynamic_obs_active())
                if dyn_active:
                    dx_o, dy_o, dvx, dvy, dz_top, drad, _ = self.dyn_obs_state
                    ox, oy, oz_top, orad, vx, vy = dx_o, dy_o, dz_top, drad, dvx, dvy
                else:
                    vx, vy = 0.0, 0.0
                    live_obs_by_kind[det.label] = live_obs_by_kind.get(det.label, 0) + 1
                    u_c, v_c = x + 0.5 * w, y + 0.5 * h
                    r_px = max(14, int(0.5 * max(w, h)))
                    obs_robot_occ = bool(
                        has_robot_mask
                        and cv2.countNonZero(cv2.bitwise_and(det.mask, robot_mask_union)) >= max(20, int(0.08 * max(1.0, det.area)))
                    )
                    best_oid, best_od = None, 999.0
                    for oid, tr in self.obs_tracks.items():
                        if oid in matched_obs_ids or tr["kind"] != det.label:
                            continue
                        max_d = 0.25 if tr.get("occluded", False) else 0.15
                        d_xy = math.hypot(ox - tr["x"], oy - tr["y"])
                        if d_xy < max_d and d_xy < best_od:
                            best_od, best_oid = d_xy, oid
                    if best_oid is not None:
                        prev_o = self.obs_tracks[best_oid]
                        if obs_robot_occ:
                            ox, oy, oz_top, orad = prev_o["x"], prev_o["y"], prev_o["z_top"], prev_o["r"]
                            ow, od, oh = prev_o["dims"]
                            u_c, v_c, r_px = prev_o["u"], prev_o["v"], prev_o["r_px"]
                        else:
                            a_o = 0.50
                            ox = (1.0 - a_o) * prev_o["x"] + a_o * ox
                            oy = (1.0 - a_o) * prev_o["y"] + a_o * oy
                            oz_top = (1.0 - a_o) * prev_o["z_top"] + a_o * oz_top
                            orad = (1.0 - a_o) * prev_o["r"] + a_o * orad
                    else:
                        best_oid = 1
                        while best_oid in self.obs_tracks:
                            best_oid += 1
                    matched_obs_ids.add(best_oid)
                    self.obs_tracks[best_oid] = {
                        "kind": det.label,
                        "x": ox, "y": oy, "z_top": oz_top, "r": orad,
                        "dims": [ow, od, oh],
                        "u": u_c, "v": v_c, "r_px": r_px,
                        "last_seen": now_t, "occ_since": None, "occluded": False,
                    }

                multi_obstacles.append({
                    "kind": det.label, "x": round(ox, 4), "y": round(oy, 4),
                    "z_top": round(max(0.08, oz_top), 4), "r": round(max(0.04, orad), 4),
                    "is_hand": False, "occluded": False, "vx": round(vx, 3), "vy": round(vy, 3),
                    "dims": [round(ow, 4), round(od, 4), round(oh, 4)],
                })
                tag = CLASS_META[det.label]["tag"]
                cv2.drawContours(debug_img, [det.contour], -1, det.color_bgr, 2)
                h_cm = int(round(max(0.0, oz_top - tbl_z) * 100.0))
                cv2.putText(debug_img, f"[NE] {tag} H={h_cm}cm", (x, max(18, y - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, det.color_bgr, 2)

            elif det.label == "human_hand":
                hand_mask_union = cv2.bitwise_or(hand_mask_union, det.mask)
                hx_c = float(np.median(pts_base[:, 0]))
                hy_c = float(np.median(pts_base[:, 1]))
                hz_top = float(np.clip(np.percentile(pts_base[:, 2], 90), 0.02, 0.55))
                hz_above_tbl = max(0.02, hz_top - tbl_z)
                spread = float(max(np.percentile(pts_base[:, 0], 92) - np.percentile(pts_base[:, 0], 8),
                                   np.percentile(pts_base[:, 1], 92) - np.percentile(pts_base[:, 1], 8)))
                hrad = float(np.clip(0.45 * spread + 0.025, 0.045, 0.11))
                u_c, v_c = x + 0.5 * w, y + 0.5 * h
                r_px = max(18, int(0.45 * max(w, h)))

                best_hid, best_hd = None, 0.28
                for hid, tr in self.hand_tracks.items():
                    if hid in matched_hand_ids:
                        continue
                    d_min = min(
                        math.hypot(hx_c - tr["pred_x"], hy_c - tr["pred_y"]),
                        math.hypot(hx_c - tr["x"], hy_c - tr["y"]),
                    )
                    if d_min < best_hd:
                        best_hd, best_hid = d_min, hid

                hvx, hvy = 0.0, 0.0
                if best_hid is not None:
                    prev_h = self.hand_tracks[best_hid]
                    dt_h = now_t - prev_h["last_seen"]
                    if 0.01 < dt_h < 0.35:
                        raw_vx = float(np.clip((hx_c - prev_h["x"]) / dt_h, -0.55, 0.55))
                        raw_vy = float(np.clip((hy_c - prev_h["y"]) / dt_h, -0.55, 0.55))
                        hvx = 0.55 * prev_h["vx"] + 0.45 * raw_vx
                        hvy = 0.55 * prev_h["vy"] + 0.45 * raw_vy
                else:
                    best_hid = 1
                    while best_hid in self.hand_tracks:
                        best_hid += 1

                matched_hand_ids.add(best_hid)
                self.hand_tracks[best_hid] = {
                    "x": hx_c, "y": hy_c, "z_top": hz_top, "z_above": hz_above_tbl,
                    "r": hrad, "vx": hvx, "vy": hvy,
                    "u": u_c, "v": v_c, "r_px": r_px,
                    "last_seen": now_t, "occ_since": None, "occluded": False,
                    "pred_x": hx_c, "pred_y": hy_c, "pred_r": hrad,
                }
                multi_obstacles.append({
                    "kind": "human_hand", "x": round(hx_c, 4), "y": round(hy_c, 4),
                    "z_top": round(max(0.08, hz_top), 4), "r": round(hrad, 4),
                    "is_hand": True, "occluded": False, "holding_wp": False,
                    "vx": round(hvx, 3), "vy": round(hvy, 3),
                    "dims": [round(2 * hrad, 4), round(2 * hrad, 4), 0.08],
                })
                hands_status.append({
                    "id": int(best_hid), "pose": [round(hx_c, 3), round(hy_c, 3), round(hz_above_tbl, 3)],
                    "r": round(hrad, 3), "holding_wp": False, "occluded": False,
                    "speed": round(math.hypot(hvx, hvy), 3),
                })
                cv2.drawContours(debug_img, [det.contour], -1, det.color_bgr, 2)
                cv2.putText(debug_img, f"TAY #{best_hid} Z={hz_above_tbl:.2f}m", (x, max(18, y - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, det.color_bgr, 2)

        # Update simultaneous object counts and purge duplicate occluded tracks immediately on reappearance
        for kind in OBSTACLE_CLASSES:
            live_cnt = live_obs_by_kind.get(kind, 0)
            unmatched_ids = [oid for oid, tr in self.obs_tracks.items() if tr["kind"] == kind and oid not in matched_obs_ids]
            if live_cnt > self.max_obs_seen.get(kind, 0):
                self.max_obs_seen[kind] = live_cnt
                self.max_obs_seen_ts[kind] = now_t
            elif live_cnt > 0 and not unmatched_ids and (now_t - self.max_obs_seen_ts.get(kind, 0.0)) > 2.0:
                self.max_obs_seen[kind] = live_cnt
            cap = max(live_cnt, self.max_obs_seen.get(kind, live_cnt))
            while (live_cnt + len(unmatched_ids)) > cap and unmatched_ids:
                oldest_oid = min(unmatched_ids, key=lambda k: self.obs_tracks[k]["last_seen"])
                del self.obs_tracks[oldest_oid]
                unmatched_ids.remove(oldest_oid)

        live_hand_cnt = len(matched_hand_ids)
        unmatched_hand_ids = [hid for hid in self.hand_tracks if hid not in matched_hand_ids]
        if live_hand_cnt > self.max_hands_seen:
            self.max_hands_seen = live_hand_cnt
            self.max_hands_seen_ts = now_t
        elif live_hand_cnt > 0 and not unmatched_hand_ids and (now_t - self.max_hands_seen_ts) > 2.0:
            self.max_hands_seen = live_hand_cnt
        hand_cap = max(live_hand_cnt, self.max_hands_seen)
        while (live_hand_cnt + len(unmatched_hand_ids)) > hand_cap and unmatched_hand_ids:
            oldest_hid = min(unmatched_hand_ids, key=lambda k: self.hand_tracks[k]["last_seen"])
            del self.hand_tracks[oldest_hid]
            unmatched_hand_ids.remove(oldest_hid)

        # Occlusion-aware persistence for static obstacles hidden behind robot arm
        for oid in [k for k in self.obs_tracks if k not in matched_obs_ids]:
            tr = self.obs_tracks[oid]
            if tr["kind"] == "obstacle_pillar" and self._is_dynamic_obs_active():
                del self.obs_tracks[oid]
                continue
            ov_ratio = self._circle_robot_overlap_ratio(tr["u"], tr["v"], tr["r_px"], robot_occ_mask, img_w, img_h)
            is_occ = ov_ratio >= 0.40
            if is_occ:
                if tr["occ_since"] is None:
                    tr["occ_since"] = now_t
                if (now_t - tr["occ_since"]) > 8.0:
                    del self.obs_tracks[oid]
                    continue
                tr["occluded"] = True
                multi_obstacles.append({
                    "kind": tr["kind"], "x": round(tr["x"], 4), "y": round(tr["y"], 4),
                    "z_top": round(max(0.08, tr["z_top"]), 4), "r": round(max(0.04, tr["r"]), 4),
                    "is_hand": False, "occluded": True, "vx": 0.0, "vy": 0.0,
                    "dims": [round(float(v), 4) for v in tr["dims"]],
                })
                meta = CLASS_META.get(tr["kind"], {})
                col = meta.get("color", (0, 230, 255))
                tag = meta.get("tag", "OBS")
                cu, cv_i = int(round(tr["u"])), int(round(tr["v"]))
                _draw_dashed_circle(debug_img, (cu, cv_i), int(tr["r_px"]), col, 2)
                h_cm = int(round(max(0.0, tr["z_top"] - tbl_z) * 100.0))
                cv2.putText(debug_img, f"[NHO] {tag} H={h_cm}cm", (max(6, cu - 45), max(18, cv_i - int(tr["r_px"]) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2)
            else:
                if tr["occ_since"] is None and (now_t - tr["last_seen"]) <= 0.15:
                    multi_obstacles.append({
                        "kind": tr["kind"], "x": round(tr["x"], 4), "y": round(tr["y"], 4),
                        "z_top": round(max(0.08, tr["z_top"]), 4), "r": round(max(0.04, tr["r"]), 4),
                        "is_hand": False, "occluded": False, "vx": 0.0, "vy": 0.0,
                        "dims": [round(float(v), 4) for v in tr["dims"]],
                    })
                else:
                    del self.obs_tracks[oid]

        # Damped prediction + uncertainty inflation for human hands occluded by robot arm
        for hid in [k for k in self.hand_tracks if k not in matched_hand_ids]:
            tr = self.hand_tracks[hid]
            dt_miss = now_t - tr["last_seen"]
            if tr["u"] < 28 or tr["u"] > img_w - 28 or tr["v"] < 28 or tr["v"] > img_h - 28:
                del self.hand_tracks[hid]
                continue
            ov_ratio = self._circle_robot_overlap_ratio(tr["u"], tr["v"], tr["r_px"], robot_occ_mask, img_w, img_h)
            is_occ = ov_ratio >= 0.30
            if is_occ and dt_miss <= 1.5:
                if tr["occ_since"] is None:
                    tr["occ_since"] = tr["last_seen"]
                dt_occ = max(0.0, now_t - tr["occ_since"])
                decay = math.exp(-dt_occ / 0.25)
                tau_eff = 0.25 * (1.0 - decay)
                px = tr["x"] + tr["vx"] * tau_eff
                py = tr["y"] + tr["vy"] * tau_eff
                pvx = tr["vx"] * decay
                pvy = tr["vy"] * decay
                pr = min(tr["r"] + 0.08 * dt_occ, 0.16)
                tr["pred_x"], tr["pred_y"], tr["pred_r"], tr["occluded"] = px, py, pr, True

                proj = self._project_base_to_pixel(px, py, tr["z_top"], rot_cb, trans_cb, fx, fy, cx, cy)
                pu, pv = proj if proj is not None else (int(round(tr["u"])), int(round(tr["v"])))
                pr_px = max(18, int(round(tr["r_px"] * (pr / max(0.04, tr["r"])))))

                multi_obstacles.append({
                    "kind": "human_hand", "x": round(px, 4), "y": round(py, 4),
                    "z_top": round(max(0.08, tr["z_top"]), 4), "r": round(pr, 4),
                    "is_hand": True, "occluded": True, "holding_wp": False,
                    "vx": round(pvx, 3), "vy": round(pvy, 3),
                    "dims": [round(2 * pr, 4), round(2 * pr, 4), 0.08],
                })
                hands_status.append({
                    "id": int(hid), "pose": [round(px, 3), round(py, 3), round(tr["z_above"], 3)],
                    "r": round(pr, 3), "holding_wp": False, "occluded": True,
                    "speed": round(math.hypot(pvx, pvy), 3),
                })
                _draw_dashed_circle(debug_img, (pu, pv), pr_px, (0, 120, 255), 2)
                cv2.putText(debug_img, f"[NHO TAY #{hid}] R={int(round(pr * 100.0))}cm",
                            (max(6, pu - 55), max(18, pv - pr_px - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 120, 255), 2)
            else:
                del self.hand_tracks[hid]

        # Purge stale part tracks BEFORE matching so IDs cleanly stay sequential (#1, #2, ...)
        for pid in [k for k, v in self.part_tracks.items() if (now_t - v["last_seen"]) > 0.6]:
            del self.part_tracks[pid]

        # Match & publish persistent workpieces strictly by exact label (never override orange_cube -> orange_cyl)
        raw_workpieces.sort(key=lambda item: -float(item[1][1]))
        matched_ids = set()
        detected_items: List[dict] = []
        best_by_class: Dict[str, Optional[tuple]] = {cls: None for cls in WORKPIECE_CLASSES}
        hand_dil = cv2.dilate(hand_mask_union, self._morph_k13) if np.count_nonzero(hand_mask_union) > 0 else None

        for det_p, pose_p, dims_p, in_pz, occ_p, is_stk, is_ly in raw_workpieces:
            kind_p = det_p.label
            px, py, pz, pyaw = pose_p
            best_pid, best_dist = None, 0.14
            for pid, tr in self.part_tracks.items():
                if pid in matched_ids or tr["kind"] != kind_p:
                    continue
                d_xy = math.hypot(px - tr["pose"][0], py - tr["pose"][1])
                if d_xy < best_dist:
                    best_dist, best_pid = d_xy, pid

            if best_pid is None:
                best_pid = 1
                while best_pid in self.part_tracks:
                    best_pid += 1
                sm_pose, sm_dims, sm_stk = list(pose_p), list(dims_p), bool(is_stk)
            else:
                prev_tr = self.part_tracks[best_pid]
                if occ_p:
                    sm_pose = list(prev_tr["pose"])
                    sm_dims = list(prev_tr["dims"])
                    sm_stk = bool(prev_tr.get("stacked", False))
                else:
                    pp = prev_tr["pose"]
                    if best_dist < 0.065 and abs(pz - pp[2]) < 0.065:
                        a = 0.45
                        per_deg = 180.0 if (CLASS_META[kind_p]["is_cyl"] and is_ly) else 90.0
                        diff_deg = Pose3DEstimator._wrap_sym_deg(math.degrees(pyaw) - math.degrees(pp[3]), per_deg)
                        sm_yaw = math.radians(Pose3DEstimator._wrap_sym_deg(math.degrees(pp[3]) + 0.35 * diff_deg, per_deg))
                        sm_pose = [(1 - a) * pp[0] + a * px, (1 - a) * pp[1] + a * py, (1 - a) * pp[2] + a * pz, sm_yaw]
                    else:
                        sm_pose = list(pose_p)
                    sm_dims, sm_stk = list(dims_p), bool(is_stk)

            matched_ids.add(best_pid)
            z_top_m = sm_pose[2] + 0.5 * float(sm_dims[2])
            self.part_tracks[best_pid] = {
                "kind": kind_p, "pose": [round(v, 4) for v in sm_pose],
                "dims": [round(v, 4) for v in sm_dims], "z_top": round(z_top_m, 4),
                "stacked": sm_stk, "last_seen": now_t,
            }

            held_by_hand = bool(hand_dil is not None and cv2.countNonZero(cv2.bitwise_and(det_p.mask, hand_dil)) >= 20)
            detected_items.append({
                "id": int(best_pid), "kind": kind_p,
                "pose": self.part_tracks[best_pid]["pose"],
                "dims": self.part_tracks[best_pid]["dims"],
                "z_top": self.part_tracks[best_pid]["z_top"],
                "in_zone": bool(in_pz), "in_conveyor": False,
                "stacked": sm_stk, "lying": bool(is_ly),
                "held_by_hand": held_by_hand, "near_hand": held_by_hand,
                "hand_dir": [0.0, 0.0], "hand_speed": 0.0, "occluded_under_stack": False,
            })
            if best_by_class[kind_p] is None:
                best_by_class[kind_p] = self.part_tracks[best_pid]
            self.trackers[kind_p].state = "OK"
            self.trackers[kind_p].last_pose = self.part_tracks[best_pid]["pose"]
            self.trackers[kind_p].locked_dims = self.part_tracks[best_pid]["dims"]

            x, y, _, _ = det_p.bbox
            cv2.drawContours(debug_img, [det_p.contour], -1, det_p.color_bgr, 2)
            tag_wp = CLASS_META[kind_p]["tag"]
            conf_pct = int(round(det_p.conf * 100.0))
            cv2.putText(debug_img, f"#{best_pid} {tag_wp} ({conf_pct}%)", (x, max(16, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, det_p.color_bgr, 2)

        # Clear class-level trackers when absent so GUI never displays stale ghost workpieces
        for cls_name in WORKPIECE_CLASSES:
            if best_by_class[cls_name] is None:
                self.trackers[cls_name].state = "MISSING"
                self.trackers[cls_name].last_pose = None
                self.trackers[cls_name].locked_dims = None

        # Publish obstacles for NMPC
        if multi_obstacles:
            ref_x, ref_y = (float(self.tcp_pos[0]), float(self.tcp_pos[1])) if self.has_joint_state else (-0.42, 0.0)
            primary = min(multi_obstacles, key=lambda ob: math.hypot(ob["x"] - ref_x, ob["y"] - ref_y) - ob["r"] - (0.14 if ob["is_hand"] else 0.0))
            tr_obs = self.trackers["obstacle_pillar"]
            tr_obs.state = "OK"
            tr_obs.last_pose = [primary["x"], primary["y"], primary["z_top"], primary["r"]]
            tr_obs.locked_dims = primary["dims"]
            if not self._is_dynamic_obs_active():
                obs_msg = PointStamped()
                obs_msg.header.stamp, obs_msg.header.frame_id = stamp, self.base_frame
                obs_msg.point.x, obs_msg.point.y, obs_msg.point.z = primary["x"], primary["y"], primary["z_top"] * 0.5
                info_msg = Float64MultiArray()
                info_msg.data = [primary["x"], primary["y"], primary["z_top"], primary["r"], primary["vx"], primary["vy"]]
                self.obs_pose_pub.publish(obs_msg)
                self.obs_info_pub.publish(info_msg)
                if self.auto_pub_obs or mode_now == "real":
                    self.nmpc_obs_pub.publish(obs_msg)
                    self.nmpc_obs_info_pub.publish(info_msg)
        else:
            self.trackers["obstacle_pillar"].state = "MISSING"

        if self.auto_pub_obs or mode_now == "real":
            if not self._is_dynamic_obs_active():
                arr_msg = Float64MultiArray()
                arr_data = [float(len(multi_obstacles))]
                for ob in multi_obstacles[:12]:
                    arr_data.extend([float(ob["x"]), float(ob["y"]), float(ob["z_top"]), float(ob["r"]),
                                     1.0 if ob["is_hand"] else 0.0, float(ob["vx"]), float(ob["vy"])])
                arr_msg.data = arr_data
                self.nmpc_obs_array_pub.publish(arr_msg)
                if not multi_obstacles and mode_now == "real":
                    clr = Float64MultiArray()
                    clr.data = [1.20, 1.20, 0.08, 0.03, 0.0, 0.0]
                    self.nmpc_obs_info_pub.publish(clr)

        if detected_items:
            top_wp = detected_items[0]
            self.active_target_kind = top_wp["kind"]
            self.trackers["target_box"].state = "OK"
            self.trackers["target_box"].last_pose = top_wp["pose"]
            self.trackers["target_box"].locked_dims = top_wp["dims"]
            bp = PoseStamped()
            bp.header.stamp, bp.header.frame_id = stamp, self.base_frame
            bp.pose.position.x, bp.pose.position.y, bp.pose.position.z = top_wp["pose"][:3]
            bp.pose.orientation.z = math.sin(top_wp["pose"][3] * 0.5)
            bp.pose.orientation.w = math.cos(top_wp["pose"][3] * 0.5)
            self.box_pose_pub.publish(bp)
        else:
            self.trackers["target_box"].state = "MISSING"

        status_msg = String()
        status_msg.data = json.dumps({
            "detector_mode": self.detector.name,
            "workspace_mode": mode_now,
            "box_state": self.trackers["target_box"].state,
            "obs_state": self.trackers["obstacle_pillar"].state,
            "box_pose": self.trackers["target_box"].last_pose,
            "obs_info": self.trackers["obstacle_pillar"].last_pose,
            "box_dims": self.trackers["target_box"].locked_dims,
            "obs_dims": self.trackers["obstacle_pillar"].locked_dims,
            "target_kind": self.active_target_kind,
            "orange_pose": self.trackers["orange_cube"].last_pose,
            "orange_cyl_pose": self.trackers["orange_cyl"].last_pose,
            "green_box_pose": self.trackers["green_box"].last_pose,
            "green_pose": self.trackers["green_cyl"].last_pose,
            "black_box_pose": self.trackers["black_box"].last_pose,
            "black_cyl_pose": self.trackers["black_cyl"].last_pose,
            "orange_in_zone": bool(best_by_class["orange_cube"] or best_by_class["orange_cyl"]),
            "green_in_zone": bool(best_by_class["green_cyl"] or best_by_class["green_box"]),
            "conveyor_pose": None,
            "conveyor_items": [],
            "detected_items": detected_items,
            "obstacles": multi_obstacles,
            "hands": hands_status,
            "human_warning": bool(len(hands_status) > 0),
        })
        self.status_pub.publish(status_msg)

        hud = f"YOLO11 {self.detector.version_tag} ({inf_ms:.1f}ms | {self._fps_ema:.1f} FPS) | {mode_now.upper()} | Gap:{len(detected_items)} Ne:{len(multi_obstacles)} Tay:{len(hands_status)}"
        cv2.putText(debug_img, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 255, 160), 2)
        cv2.drawMarker(debug_img, (img_w // 2, img_h // 2), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)

        out_msg = self.bridge.cv2_to_imgmsg(debug_img, encoding="bgr8")
        out_msg.header.stamp, out_msg.header.frame_id = stamp, optical_frame
        self.debug_img_pub.publish(out_msg)


def main(args=None):
    rclpy.init(args=args)
    node = DsrVisionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
