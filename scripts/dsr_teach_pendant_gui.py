#!/usr/bin/env python3
"""
Doosan M0609 Control Studio — Clean, Lightweight ROS 2 Teach Pendant GUI.
Supports:
  - Dual Mode: Sim Gazebo (Ground-Truth) & Real Doosan M0609 + D435i (YOLO11 V3)
  - 6 Workpieces -> Interactive 3x2 Drop Grid
  - 7-Step Industrial VGR + Robotiq 2F-85 Pick-and-Place FSM (with Grasp Verification & Retry)
  - 15 Hz Lightweight 2D Safety Radar + Live 100 Hz CBF-NMPC / ISO-SSM / Torque Monitor
"""

import json
import math
import os
import shlex
import subprocess
import sys
import threading
import time
import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, QPointF, QRectF, QTimer
from PyQt5.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap

try:
    import gz.transport13 as gz_transport
    from gz.msgs10 import boolean_pb2, entity_factory_pb2, entity_pb2
    HAVE_GZ = True
except ImportError:
    gz_transport = None
    boolean_pb2 = entity_factory_pb2 = entity_pb2 = None
    HAVE_GZ = False

HAVE_ROS2 = False
HAVE_DSR_CTRL = False
try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from geometry_msgs.msg import PointStamped, PoseStamped
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import Bool, Float64, Float64MultiArray, String
    try:
        from dsr_msgs2.srv import MoveStop, SetModbusOutput
        HAVE_DSR_CTRL = True
    except ImportError:
        MoveStop = SetModbusOutput = None
    LOW_LATENCY_QOS = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )
    HAVE_ROS2 = True
except ImportError:
    JointState = PoseStamped = PointStamped = Float64MultiArray = Float64 = Bool = String = Image = object
    MoveStop = SetModbusOutput = None
    LOW_LATENCY_QOS = 10


HOME_Q = [-3.0634, 0.0897, 1.5841, 0.0070, 1.4519, 4.8405]
HOME_TCP = [-0.406, -0.040, 0.175, 4.8405]

WORKPIECE_ORDER = ("orange_cube", "green_box", "black_box", "orange_cyl", "green_cyl", "black_cyl")

WORKPIECE_META: Dict[str, dict] = {
    "orange_cube": {"name": "Vuông Cam", "short": "V.Cam", "hex": "#F97316", "is_cyl": False, "slot": (-0.34, 0.15), "row": 0, "col": 0},
    "green_box":   {"name": "Hộp Xanh",  "short": "H.Xanh", "hex": "#10B981", "is_cyl": False, "slot": (-0.34, 0.27), "row": 0, "col": 1},
    "black_box":   {"name": "Hộp Đen",   "short": "H.Đen",  "hex": "#94A3B8", "is_cyl": False, "slot": (-0.34, 0.39), "row": 0, "col": 2},
    "orange_cyl":  {"name": "Trụ Cam",   "short": "T.Cam",  "hex": "#FB923C", "is_cyl": True,  "slot": (-0.48, 0.15), "row": 1, "col": 0},
    "green_cyl":   {"name": "Trụ Xanh",  "short": "T.Xanh", "hex": "#34D399", "is_cyl": True,  "slot": (-0.48, 0.27), "row": 1, "col": 1},
    "black_cyl":   {"name": "Trụ Đen",   "short": "T.Đen",  "hex": "#CBD5E1", "is_cyl": True,  "slot": (-0.48, 0.39), "row": 1, "col": 2},
}

FSM_STAGES = ["IDLE", "SCAN", "PRE_GRASP", "APPROACH", "GRASP_VERIFY", "LIFT_TRANSIT", "SOFT_PLACE_RETRACT"]


def compute_m0609_fk(q: List[float]) -> List[Tuple[float, float, float]]:
    """Compute base->joint->TCP 3D chain for M0609 + SVM + Robotiq 2F-85 (0.210m TCP)."""
    def _rot(r, p, y):
        cr, sr = math.cos(r), math.sin(r)
        cp, sp = math.cos(p), math.sin(p)
        cy, sy = math.cos(y), math.sin(y)
        return [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp,     cp * sr,                cp * cr],
        ]

    def _mul(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

    origins = [
        ([0.0, 0.0, 0.1345], [0.0, 0.0, 0.0]),
        ([0.0, 0.0062, 0.0], [0.0, -1.571, -1.571]),
        ([0.411, 0.0, 0.0], [0.0, 0.0, 1.571]),
        ([0.0, -0.368, 0.0], [1.571, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [-1.571, 0.0, 0.0]),
        ([0.0, -0.121, 0.0], [1.571, 0.0, 0.0]),
    ]
    T = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    chain = [(0.0, 0.0, 0.0)]
    for i in range(6):
        p_o, rpy_o = origins[i]
        R_o = _rot(*rpy_o)
        Tj = [
            [R_o[0][0], R_o[0][1], R_o[0][2], p_o[0]],
            [R_o[1][0], R_o[1][1], R_o[1][2], p_o[1]],
            [R_o[2][0], R_o[2][1], R_o[2][2], p_o[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]
        ca, sa = math.cos(q[i]), math.sin(q[i])
        Tr = [[ca, -sa, 0.0, 0.0], [sa, ca, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        T = _mul(_mul(T, Tj), Tr)
        chain.append((T[0][3], T[1][3], T[2][3]))
    T_tcp = _mul(T, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.210], [0, 0, 0, 1]])
    chain.append((T_tcp[0][3], T_tcp[1][3], T_tcp[2][3]))
    return chain


class RosBridgeWorker(QtCore.QObject):
    """Lightweight ROS 2 bridge running inside the Qt timer loop without extra threads."""

    image_ready = QtCore.pyqtSignal(QImage)
    status_ready = QtCore.pyqtSignal(dict)
    ee_ready = QtCore.pyqtSignal(float, float, float)
    monitor_ready = QtCore.pyqtSignal(list)
    joints_ready = QtCore.pyqtSignal(list, float)  # (q[6], gripper_width_mm)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.node = None
        self.has_gripper_joint = False
        self.gripper_width_mm = 85.0
        self.gripper_asymmetry_rad = 0.0
        self.gripper_tip_splay_rad = 0.0
        self._grip_left_rad = 0.0
        self._grip_right_rad = 0.0
        self._grip_lt_rad = 0.0
        self._grip_rt_rad = 0.0
        self._modbus_activated = False
        self.sim_mode = True

        if not HAVE_ROS2:
            return
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("dsr_control_studio_gui")

        self.target_pub = self.node.create_publisher(PoseStamped, "/nmpc/target_ee_pose", 10)
        self.target_j6_pub = self.node.create_publisher(Float64, "/nmpc/target_j6", 10)
        self.joint_pub = self.node.create_publisher(Float64MultiArray, "/nmpc/target_joint_pose", 10)
        self.speed_pub = self.node.create_publisher(Float64, "/nmpc/speed_scale", 10)
        self.estop_pub = self.node.create_publisher(Bool, "/nmpc/estop_halt", 10)
        self.pick_phase_pub = self.node.create_publisher(Float64MultiArray, "/nmpc/pick_phase", 10)
        self.obs_array_pub = self.node.create_publisher(Float64MultiArray, "/nmpc/obstacles_array", 10)
        self.gripper_pub = self.node.create_publisher(Float64MultiArray, "/gripper_position_controller/commands", 10)
        self.gripper_width_pub = self.node.create_publisher(Float64, "/gripper/target_width_mm", 10)
        self.dyn_mode_pub = self.node.create_publisher(String, "/dynamic_obstacle/mode", 10)
        self.dyn_speed_pub = self.node.create_publisher(Float64, "/dynamic_obstacle/speed", 10)
        self.dyn_paused_pub = self.node.create_publisher(Bool, "/dynamic_obstacle/paused", 10)

        self.move_stop_cli = self.node.create_client(MoveStop, "/dsr01/motion/move_stop") if HAVE_DSR_CTRL else None
        self.modbus_cli = self.node.create_client(SetModbusOutput, "/dsr01/modbus/set_modbus_output") if HAVE_DSR_CTRL else None

        self.node.create_subscription(
            JointState, "/dsr01/joint_states",
            lambda msg: None if self.sim_mode else self._on_joints(msg), 10
        )
        self.node.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        self.node.create_subscription(PoseStamped, "/nmpc/current_ee_pose", self._on_ee, 10)
        self.node.create_subscription(Float64MultiArray, "/nmpc/safety_monitor", self._on_mon, 10)
        self.node.create_subscription(String, "/vision/status", self._on_status, 10)
        self.node.create_subscription(Image, "/vision/debug_image", self._on_img, LOW_LATENCY_QOS)

        self._q = list(HOME_Q)

    def spin_once(self):
        if self.node is not None and HAVE_ROS2:
            t_end = time.monotonic() + 0.004
            for _ in range(40):
                try:
                    rclpy.spin_once(self.node, timeout_sec=0.0)
                except Exception:
                    break
                if time.monotonic() >= t_end:
                    break

    def shutdown(self):
        if self.node is not None and HAVE_ROS2:
            try:
                self.node.destroy_node()
            except Exception:
                pass
            self.node = None

    def _on_joints(self, msg: JointState):
        updated = False
        for i, name in enumerate(msg.name):
            if name.startswith("joint_") and len(name) == 7 and name[6].isdigit():
                idx = int(name[6]) - 1
                if 0 <= idx < 6 and i < len(msg.position):
                    self._q[idx] = float(msg.position[i])
                    updated = True
            elif name == "robotiq_85_left_knuckle_joint" and i < len(msg.position):
                self._grip_left_rad = float(msg.position[i])
                avg_t = 0.5 * (abs(self._grip_left_rad) + abs(self._grip_right_rad))
                self.gripper_width_mm = max(0.0, min(85.0, 85.0 * (1.0 - avg_t / 0.785)))
                self.gripper_asymmetry_rad = abs(self._grip_left_rad + self._grip_right_rad)
                self.gripper_tip_splay_rad = max(
                    abs(self._grip_lt_rad + self._grip_left_rad),
                    abs(self._grip_rt_rad + self._grip_right_rad),
                )
                self.has_gripper_joint = True
                updated = True
            elif name == "robotiq_85_right_knuckle_joint" and i < len(msg.position):
                self._grip_right_rad = float(msg.position[i])
                avg_t = 0.5 * (abs(self._grip_left_rad) + abs(self._grip_right_rad))
                self.gripper_width_mm = max(0.0, min(85.0, 85.0 * (1.0 - avg_t / 0.785)))
                self.gripper_asymmetry_rad = abs(self._grip_left_rad + self._grip_right_rad)
                self.gripper_tip_splay_rad = max(
                    abs(self._grip_lt_rad + self._grip_left_rad),
                    abs(self._grip_rt_rad + self._grip_right_rad),
                )
                self.has_gripper_joint = True
                updated = True
            elif name == "robotiq_85_left_finger_tip_joint" and i < len(msg.position):
                self._grip_lt_rad = float(msg.position[i])
                self.gripper_tip_splay_rad = max(
                    abs(self._grip_lt_rad + self._grip_left_rad),
                    abs(self._grip_rt_rad + self._grip_right_rad),
                )
                updated = True
            elif name == "robotiq_85_right_finger_tip_joint" and i < len(msg.position):
                self._grip_rt_rad = float(msg.position[i])
                self.gripper_tip_splay_rad = max(
                    abs(self._grip_lt_rad + self._grip_left_rad),
                    abs(self._grip_rt_rad + self._grip_right_rad),
                )
                updated = True
        if updated:
            self.joints_ready.emit(list(self._q), float(self.gripper_width_mm))

    def _on_ee(self, msg: PoseStamped):
        p = msg.pose.position
        self.ee_ready.emit(float(p.x), float(p.y), float(p.z))

    def _on_mon(self, msg: Float64MultiArray):
        if msg.data:
            self.monitor_ready.emit([float(v) for v in msg.data])

    def _on_status(self, msg: String):
        try:
            self.status_ready.emit(json.loads(msg.data))
        except Exception:
            pass

    def _on_img(self, msg: Image):
        w, h = int(msg.width), int(msg.height)
        if w <= 0 or h <= 0:
            return
        enc = str(msg.encoding).lower()
        data = bytes(msg.data)
        if enc in ("bgr8", "rgb8"):
            qfmt = QImage.Format_RGB888
            qimg = QImage(data, w, h, int(msg.step), qfmt)
            if enc == "bgr8":
                qimg = qimg.rgbSwapped()
            else:
                qimg = qimg.copy()
            self.image_ready.emit(qimg)

    def publish_target(self, x: float, y: float, z: float, yaw: Optional[float] = None):
        if not (self.node and HAVE_ROS2):
            return
        msg = PoseStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = float(x), float(y), float(z)
        if yaw is not None:
            msg.pose.orientation.z = math.sin(float(yaw) * 0.5)
            msg.pose.orientation.w = math.cos(float(yaw) * 0.5)
            j6_m = Float64()
            j6_m.data = float(yaw)
            self.target_j6_pub.publish(j6_m)
        else:
            msg.pose.orientation.w = 1.0
        self.target_pub.publish(msg)

    def publish_joints(self, q_rad: List[float]):
        if self.node and HAVE_ROS2:
            m = Float64MultiArray()
            m.data = [float(v) for v in q_rad]
            self.joint_pub.publish(m)

    def publish_speed(self, pct: float):
        if self.node and HAVE_ROS2:
            m = Float64()
            m.data = max(0.05, min(1.0, float(pct) / 100.0))
            self.speed_pub.publish(m)

    def publish_estop(self, halt: bool):
        if self.node and HAVE_ROS2:
            m = Bool()
            m.data = bool(halt)
            self.estop_pub.publish(m)

    def publish_pick_phase(self, flag: int, xyz: Optional[Tuple[float, float, float]] = None):
        if self.node and HAVE_ROS2:
            m = Float64MultiArray()
            tx, ty, tz = xyz if xyz is not None else (0.0, 0.0, 0.0)
            m.data = [float(flag), float(tx), float(ty), float(tz)]
            self.pick_phase_pub.publish(m)

    def publish_obstacles_array(self, obstacles: List[dict]):
        if self.node and HAVE_ROS2:
            m = Float64MultiArray()
            arr = [float(len(obstacles[:12]))]
            for ob in obstacles[:12]:
                arr.extend([
                    float(ob.get("x", 0.0)), float(ob.get("y", 0.0)),
                    float(ob.get("z_top", 0.20)), float(ob.get("r", 0.05)),
                    1.0 if ob.get("is_hand", False) else 0.0,
                    float(ob.get("vx", 0.0)), float(ob.get("vy", 0.0)),
                ])
            m.data = arr
            self.obs_array_pub.publish(m)

    def publish_gripper(self, width_mm: float, force_pct: float = 40.0, real_mode: bool = False):
        if not (self.node and HAVE_ROS2):
            return
        w_clamped = max(0.0, min(85.0, float(width_mm)))
        ratio = max(0.0, min(1.0, (85.0 - w_clamped) / 85.0))
        w_msg = Float64()
        w_msg.data = w_clamped
        self.gripper_width_pub.publish(w_msg)
        if real_mode and HAVE_DSR_CTRL and self.modbus_cli and self.modbus_cli.service_is_ready():
            try:
                def _send(name, val):
                    req = SetModbusOutput.Request()
                    req.name = str(name)
                    req.value = int(val)
                    self.modbus_cli.call_async(req)
                if not self._modbus_activated:
                    _send("2F_AR_1", 2304)
                    self._modbus_activated = True
                frc = max(0, min(255, int(round((float(force_pct) / 100.0) * 180))))
                _send("2F_SP_FO_1", (80 << 8) | frc)
                pos_reg = max(0, min(255, int(round(ratio * 255.0))))
                _send("2F_PR_1", pos_reg)
            except Exception:
                pass

    def send_move_stop(self):
        if HAVE_ROS2 and HAVE_DSR_CTRL and self.move_stop_cli and self.move_stop_cli.service_is_ready():
            try:
                req = MoveStop.Request()
                req.stop_mode = 1
                self.move_stop_cli.call_async(req)
            except Exception:
                pass

    def publish_dyn_ctrl(self, mode: str, speed: float, paused: bool):
        if self.node and HAVE_ROS2:
            sm = String(); sm.data = str(mode); self.dyn_mode_pub.publish(sm)
            sp = Float64(); sp.data = float(speed); self.dyn_speed_pub.publish(sp)
            pb = Bool(); pb.data = bool(paused); self.dyn_paused_pub.publish(pb)


class LightweightRadar2D(QtWidgets.QWidget):
    """Top-down 15 Hz safety radar widget (click/drag to command TCP XY target)."""

    target_clicked = QtCore.pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 360)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.chain: List[Tuple[float, float, float]] = compute_m0609_fk(HOME_Q)
        self.target_xy: Optional[Tuple[float, float]] = None
        self.hover_xy: Optional[Tuple[float, float]] = None
        self._dragging = False
        self._last_drag_emit = 0.0
        self.workpieces: List[dict] = []
        self.obstacles: List[dict] = []
        self.slot_counts: Dict[str, int] = {k: 0 for k in WORKPIECE_ORDER}

    def update_state(self, q: List[float], target_xy, workpieces: List[dict], obstacles: List[dict], slot_counts: Dict[str, int]):
        self.chain = compute_m0609_fk(q)
        self.target_xy = target_xy
        self.workpieces = workpieces
        self.obstacles = obstacles
        self.slot_counts = slot_counts
        if self.isVisible():
            self.update()

    def _to_px(self, x_m: float, y_m: float, w: int, h: int) -> QPointF:
        # Map world Y in [+0.70 .. -0.70] left->right, X in [-0.90 .. +0.15] top->bottom
        u = (0.70 - y_m) / 1.40 * (w - 32) + 16
        v = (x_m + 0.90) / 1.05 * (h - 32) + 16
        return QPointF(u, v)

    def _from_px(self, u: float, v: float, w: int, h: int) -> Tuple[float, float]:
        y_m = 0.70 - (u - 16.0) / max(1.0, w - 32.0) * 1.40
        x_m = (v - 16.0) / max(1.0, h - 32.0) * 1.05 - 0.90
        return x_m, y_m

    @staticmethod
    def _clamp_world_xy(x_m: float, y_m: float) -> Tuple[float, float]:
        x_m = max(-0.74, min(-0.24, x_m))
        y_m = max(-0.58, min(0.58, y_m))
        r = math.hypot(x_m, y_m)
        if r > 0.68:
            x_m *= 0.68 / r
            y_m *= 0.68 / r
        return x_m, y_m

    def _update_pointer_target(self, pos, emit_target: bool, force_emit: bool = False):
        x_raw, y_raw = self._from_px(float(pos.x()), float(pos.y()), self.width(), self.height())
        tx, ty = self._clamp_world_xy(x_raw, y_raw)
        self.hover_xy = (tx, ty)
        if emit_target:
            now = time.monotonic()
            if force_emit or (now - self._last_drag_emit) >= 0.05:
                self._last_drag_emit = now
                self.target_clicked.emit(tx, ty)
        self.update()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._dragging = True
            self._update_pointer_target(ev.pos(), emit_target=True, force_emit=True)
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        self._update_pointer_target(ev.pos(), emit_target=self._dragging, force_emit=False)
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._dragging = False
        super().mouseReleaseEvent(ev)

    def leaveEvent(self, ev):
        self.hover_xy = None
        self._dragging = False
        self.update()
        super().leaveEvent(ev)

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#0B1120"))

        scale = min((w - 32) / 1.40, (h - 32) / 1.05)

        # Grid lines every 0.2m
        p.setPen(QPen(QColor("#1E293B"), 1, Qt.DotLine))
        for xm in (-0.8, -0.6, -0.4, -0.2, 0.0):
            p.drawLine(self._to_px(xm, 0.70, w, h), self._to_px(xm, -0.70, w, h))
        for ym in (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6):
            p.drawLine(self._to_px(-0.90, ym, w, h), self._to_px(0.15, ym, w, h))

        # Worktable outline
        tl = self._to_px(-0.78, 0.60, w, h)
        br = self._to_px(-0.10, -0.60, w, h)
        p.setPen(QPen(QColor("#334155"), 2))
        p.setBrush(QBrush(QColor(30, 41, 59, 90)))
        p.drawRect(QRectF(tl, br))

        # Reachable radius boundary (r = 0.68 m centered at base)
        base_pt = self._to_px(0.0, 0.0, w, h)
        rx_reach = 0.68 / 1.40 * max(1, w - 32)
        ry_reach = 0.68 / 1.05 * max(1, h - 32)
        p.setPen(QPen(QColor(56, 189, 248, 70), 1, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(base_pt, rx_reach, ry_reach)

        # Pick zone outline
        pl = self._to_px(-0.78, -0.20, w, h)
        pr = self._to_px(-0.22, -0.60, w, h)
        p.setPen(QPen(QColor("#38BDF8"), 1, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(pl, pr))

        # 3x2 Drop Grid slots
        for kind in WORKPIECE_ORDER:
            meta = WORKPIECE_META[kind]
            sx, sy = meta["slot"]
            pt = self._to_px(sx, sy, w, h)
            col = QColor(meta["hex"])
            p.setPen(QPen(col, 1.5))
            cnt = self.slot_counts.get(kind, 0)
            p.setBrush(QBrush(QColor(col.red(), col.green(), col.blue(), 65 if cnt > 0 else 18)))
            r_px = 0.048 * scale
            p.drawRoundedRect(QRectF(pt.x() - r_px, pt.y() - r_px, 2 * r_px, 2 * r_px), 4, 4)
            p.setFont(QFont("SansSerif", 7))
            p.drawText(QRectF(pt.x() - r_px, pt.y() - r_px, 2 * r_px, 2 * r_px), Qt.AlignCenter, f"{cnt}")

        # Workpieces on bench
        for wp in self.workpieces:
            kind = wp.get("kind", "")
            pos = wp.get("pose", [0, 0, 0])
            col = QColor(WORKPIECE_META.get(kind, {}).get("hex", "#F8FAFC"))
            pt = self._to_px(float(pos[0]), float(pos[1]), w, h)
            p.setPen(QPen(col, 2))
            p.setBrush(QBrush(col))
            p.drawEllipse(pt, 6, 6)

        # Obstacles & Hands (+ ISO SSM 0.45m ring)
        for ob in self.obstacles:
            ox, oy = float(ob.get("x", 0.0)), float(ob.get("y", 0.0))
            r_m = float(ob.get("r", 0.05))
            pt = self._to_px(ox, oy, w, h)
            r_px = max(6.0, r_m * scale)
            is_hand = bool(ob.get("is_hand", False))
            is_occ = bool(ob.get("occluded", False))
            if is_hand:
                ssm_px = 0.45 * scale
                p.setPen(QPen(QColor(244, 63, 94, 90), 1, Qt.DashDotLine))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(pt, ssm_px, ssm_px)
                col = QColor("#F43F5E")
            elif ob.get("kind") == "blue_obstacle_box":
                col = QColor("#3B82F6")
            else:
                col = QColor("#EAB308")
            p.setPen(QPen(col, 2, Qt.DashLine if is_occ else Qt.SolidLine))
            p.setBrush(QBrush(QColor(col.red(), col.green(), col.blue(), 45 if is_occ else 120)))
            p.drawEllipse(pt, r_px, r_px)

        # Target line
        tcp = self.chain[-1]
        tcp_pt = self._to_px(tcp[0], tcp[1], w, h)
        if self.target_xy is not None:
            tgt_pt = self._to_px(self.target_xy[0], self.target_xy[1], w, h)
            p.setPen(QPen(QColor("#22D3EE"), 1.5, Qt.DashLine))
            p.drawLine(tcp_pt, tgt_pt)
            p.drawEllipse(tgt_pt, 5, 5)

        # Hover crosshair & world XY readout
        if self.hover_xy is not None:
            hx, hy = self.hover_xy
            hpt = self._to_px(hx, hy, w, h)
            p.setPen(QPen(QColor("#64748B"), 1, Qt.SolidLine))
            p.drawLine(QPointF(hpt.x() - 8, hpt.y()), QPointF(hpt.x() + 8, hpt.y()))
            p.drawLine(QPointF(hpt.x(), hpt.y() - 8), QPointF(hpt.x(), hpt.y() + 8))
            p.setPen(QColor("#94A3B8"))
            p.setFont(QFont("Monospace", 8))
            tx_lbl = min(float(w - 110), hpt.x() + 10)
            ty_lbl = max(16.0, hpt.y() - 8)
            p.drawText(QPointF(tx_lbl, ty_lbl), f"[{hx:+.2f}, {hy:+.2f}]")

        # Robot links & TCP
        pts_px = [self._to_px(c[0], c[1], w, h) for c in self.chain]
        p.setPen(QPen(QColor("#CBD5E1"), 4, Qt.SolidLine, Qt.RoundCap))
        for i in range(len(pts_px) - 1):
            p.drawLine(pts_px[i], pts_px[i + 1])
        p.setPen(QPen(QColor("#38BDF8"), 2))
        p.setBrush(QBrush(QColor("#0EA5E9")))
        p.drawEllipse(pts_px[0], 9, 9)
        p.setBrush(QBrush(QColor("#34D399")))
        p.drawEllipse(tcp_pt, 7, 7)


class PickPlaceController:
    """7-Step Industrial VGR + Robotiq 2F-85 Pick-and-Place State Machine."""

    def __init__(self, ros: RosBridgeWorker, log_fn, phase_fn, slot_fn):
        self.ros = ros
        self.log = log_fn
        self.set_phase_ui = phase_fn
        self.on_slot_updated = slot_fn

        self.active = False
        self.auto_armed = False
        self.run_mode = "auto"  # "auto" | "manual"
        self.state = "IDLE"
        self.state_ts = 0.0
        self.retry_count = 0
        self.max_retries = 2

        self.skipped_ids: Dict[int, float] = {}
        self.slot_counts: Dict[str, int] = {k: 0 for k in WORKPIECE_ORDER}
        self.confirmed_place: Optional[List[float]] = None

        self.pick_dz = -0.018
        self.arc_peak_z = 0.16
        self.grasp_width_mm = 55.0
        self.grasp_force_pct = 40.0
        self.grasp_delay_s = 0.9
        self.return_home = True
        self.speed_pct = 30.0
        self.real_mode = False

        self.latched_target: Optional[List[float]] = None  # [bx, by, pick_z, j6, box_h, wid_mm, id, kind]
        self.latched_place: Optional[List[float]] = None   # [px, py, pz, pyaw]
        self.latched_payload: Tuple[float, float] = (0.035, 0.045)  # (payload_r, payload_z_ext)
        self.latched_grasp_cmd_mm = 42.0
        self.state_timeout_s = 12.0
        self.sub_step = 0

    def abort(self, reason: str = "Dừng khẩn cấp", call_hw_stop: bool = False):
        self.active = False
        self.auto_armed = False
        self.state = "IDLE"
        self.sub_step = 0
        self.ros.publish_pick_phase(0)
        if call_hw_stop:
            self.ros.send_move_stop()
        self.set_phase_ui("IDLE", reason)

    def reset_slots(self):
        self.slot_counts = {k: 0 for k in WORKPIECE_ORDER}
        self.skipped_ids.clear()
        self.on_slot_updated(self.slot_counts)

    @staticmethod
    def _wrap_j6(ang: float) -> float:
        while ang > math.pi * 0.5:
            ang -= math.pi
        while ang <= -math.pi * 0.5:
            ang += math.pi
        return ang

    def _compute_pick_j6(self, bx: float, by: float, yaw_rad: float, kind: str, dims: Optional[list], obstacles: List[dict]) -> float:
        is_cyl = WORKPIECE_META.get(kind, {}).get("is_cyl", False)
        is_lying = is_cyl and dims and len(dims) >= 2 and max(dims[0], dims[1]) > 1.32 * max(0.01, min(dims[0], dims[1]))
        j1_approx = math.atan2(by, bx)
        avoid_dirs = []
        for ob in obstacles:
            ox, oy = float(ob.get("x", 0.0)), float(ob.get("y", 0.0))
            d = math.hypot(ox - bx, oy - by)
            if 0.025 < d < 0.22:
                avoid_dirs.append((math.atan2(oy - by, ox - bx), 1.0 / max(0.04, d)))
        if is_cyl and not is_lying:
            if not avoid_dirs:
                return 0.0
            dom_a = max(avoid_dirs, key=lambda x: x[1])[0]
            return self._wrap_j6(j1_approx - (dom_a + math.pi * 0.5))
        j6_base = j1_approx - float(yaw_rad)
        cands = [self._wrap_j6(j6_base), self._wrap_j6(j6_base + math.pi * 0.5)]
        if avoid_dirs:
            return max(cands, key=lambda j6c: sum(w * (math.sin((j1_approx - j6c) - oa) ** 2) for oa, w in avoid_dirs))
        while j6_base > math.pi * 0.25:
            j6_base -= math.pi * 0.5
        while j6_base < -math.pi * 0.25:
            j6_base += math.pi * 0.5
        return j6_base

    def _select_best_workpiece(self, items: List[dict], obstacles: List[dict], selected_id: Optional[int]) -> Optional[dict]:
        now = time.monotonic()
        self.skipped_ids = {k: v for k, v in self.skipped_ids.items() if now - v < 8.0}
        candidates = []
        for it in items:
            kind = it.get("kind", "")
            if kind not in WORKPIECE_META:
                continue
            wid = int(it.get("id", -1))
            if wid in self.skipped_ids:
                continue
            if it.get("held_by_hand", False):
                continue
            bx, by = float(it["pose"][0]), float(it["pose"][1])
            r_xy = math.hypot(bx, by)
            if r_xy < 0.18 or r_xy > 0.82:
                continue
            if self.run_mode == "auto":
                in_drop_tray = (-0.62 <= bx <= -0.28) and (0.08 <= by <= 0.52)
                if in_drop_tray or not it.get("in_zone", True):
                    continue
            if selected_id is not None and wid == selected_id:
                return it
            # Clearance score: prioritize top-most stacked, least slot count, farthest from obstacles
            min_obs_d = min([math.hypot(bx - float(o.get("x", 9)), by - float(o.get("y", 9))) for o in obstacles] or [1.0])
            stack_bonus = 1.0 if it.get("stacked", False) else 0.0
            cnt_pen = 0.25 * self.slot_counts.get(kind, 0) if self.run_mode == "auto" else 0.0
            score = stack_bonus + min(0.6, min_obs_d) - cnt_pen
            candidates.append((score, it))
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]

    def _path_max_obs_z(self, x0: float, y0: float, x1: float, y1: float, obstacles: List[dict]) -> float:
        tbl_z = -0.035 if self.real_mode else 0.0
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy
        mz = tbl_z
        for ob in obstacles:
            ox, oy = float(ob.get("x", 9.0)), float(ob.get("y", 9.0))
            orad = max(0.04, float(ob.get("r", 0.05)))
            oz_t = float(ob.get("z_top", 0.12))
            t = max(0.0, min(1.0, ((ox - x0) * dx + (oy - y0) * dy) / max(1e-6, l2)))
            d = math.hypot((x0 + t * dx) - ox, (y0 + t * dy) - oy)
            if d <= orad + 0.15:
                mz = max(mz, oz_t)
        return mz

    def start(self, run_mode: str, items: List[dict], obstacles: List[dict], selected_id: Optional[int], human_warn: bool):
        self.run_mode = run_mode
        if run_mode == "manual" and self.confirmed_place is None:
            return False, "Chưa xác nhận điểm thả Manual! Hãy Jog tới điểm thả hoặc bấm chọn nhanh 1 ô trong lưới 3×2."
        self.auto_armed = (run_mode == "auto")
        self.retry_count = 0
        self.state = "SCAN"
        self.sub_step = 0
        self.state_ts = time.monotonic()
        self.active = True
        self.set_phase_ui("SCAN", "Quét & chọn phôi ưu tiên...")
        self.step(HOME_TCP[:3], HOME_Q, items, obstacles, selected_id, human_warn)
        return True, "OK"

    def _motion_timeout(self, dist_m: float) -> float:
        v_est = (max(0.02, 0.22 * self.speed_pct / 100.0) if self.real_mode
                 else max(0.03, 0.35 * self.speed_pct / 100.0))
        return min(45.0, max(10.0, (float(dist_m) / v_est) * 2.8 + 5.0))

    def _enter(self, new_state: str, msg: str, timeout_s: float = 12.0):
        self.state = new_state
        self.sub_step = 0
        self.state_ts = time.monotonic()
        self.state_timeout_s = float(timeout_s)
        self.set_phase_ui(new_state, msg)

    def _begin_cycle(self, item: dict, tcp: List[float], cur_q: List[float], obstacles: List[dict], jitter_xy=(0.0, 0.0)):
        kind = item["kind"]
        bx = float(item["pose"][0]) + jitter_xy[0]
        by = float(item["pose"][1]) + jitter_xy[1]
        bz = float(item["pose"][2])
        yaw_b = float(item["pose"][3])
        dims = item.get("dims", [0.06, 0.06, 0.06])
        box_h = float(dims[2]) if len(dims) >= 3 else 0.06
        j6_pick = self._compute_pick_j6(bx, by, yaw_b, kind, dims, obstacles)

        if self.real_mode:
            z_floor = -0.025
            pick_z = max(z_floor, min(0.42, bz - (box_h / 3.0)))
        else:
            # Sim URDF Robotiq fingertip pads sit ~0.035m higher than the 0.210m FK TCP;
            # offset -0.035m places actual Gazebo finger pads at 1/3 height (+0.020m above table for 6cm part).
            z_floor = -0.018
            pick_z = max(z_floor, min(0.42, bz - 0.035 - (box_h / 6.0)))
        wid_est_mm = max(25.0, min(65.0, min(float(dims[0]), float(dims[1])) * 1000.0))
        payload_r = max(0.025, 0.5 * max(float(dims[0]), float(dims[1])) + 0.005)
        payload_z = max(0.035, 0.75 * box_h)
        self.latched_payload = (payload_r, payload_z)
        self.latched_target = [bx, by, pick_z, j6_pick, box_h, wid_est_mm, int(item.get("id", 0)), kind]

        if self.run_mode == "auto":
            sx, sy = WORKPIECE_META[kind]["slot"]
            cnt = self.slot_counts.get(kind, 0)
            tbl_z = -0.035 if self.real_mode else 0.0
            rel_z = tbl_z + 0.045 + 0.5 * box_h + cnt * (box_h + 0.012)
            self.latched_place = [sx, sy, min(0.42, rel_z), j6_pick]
        else:
            px, py, pz, pyaw = self.confirmed_place
            tbl_z = -0.035 if self.real_mode else 0.0
            safe_z = max(tbl_z + 0.045 + 0.5 * box_h, pz)
            self.latched_place = [px, py, safe_z, pyaw]

        # Non-blocking pre-open right away!
        pre_open = min(85.0, wid_est_mm + 25.0)
        self.ros.publish_gripper(pre_open, self.grasp_force_pct, self.real_mode)
        self.ros.publish_pick_phase(0, (bx, by, pick_z))

        obs_z = self._path_max_obs_z(tcp[0], tcp[1], bx, by, obstacles)
        pre_z = max(pick_z + 0.09, obs_z + 0.075, tcp[2])
        d_pre = math.sqrt((bx - tcp[0]) ** 2 + (by - tcp[1]) ** 2 + (pre_z - tcp[2]) ** 2)
        self.ros.publish_target(bx, by, pre_z, yaw=j6_pick)
        self._enter(
            "PRE_GRASP",
            f"Tiến tới Pre-Grasp #{item.get('id')} {WORKPIECE_META[kind]['name']} (mở kẹp {pre_open:.0f}mm)",
            timeout_s=self._motion_timeout(d_pre),
        )

    def _handle_missed_grasp(self, wid: int, items: List[dict], tcp: List[float], cur_q: List[float],
                             obstacles: List[dict], reason: str):
        self.ros.publish_gripper(85.0, self.grasp_force_pct, self.real_mode)
        self.ros.publish_pick_phase(0)
        if self.retry_count < self.max_retries:
            self.retry_count += 1
            jitter = (0.002 if self.retry_count == 1 else -0.002, 0.0)
            self.log(f"⚠️ {reason} — Thử lại lần {self.retry_count}/{self.max_retries} từ camera mới.")
            fresh = self._select_best_workpiece(items, obstacles, wid)
            if fresh is not None:
                self._begin_cycle(fresh, tcp, cur_q, obstacles, jitter_xy=jitter)
            else:
                self._enter("SCAN", "Quét lại camera tìm phôi...")
        else:
            self.log(f"❌ Bỏ qua #{wid} sau {self.max_retries} lần thử ({reason}), chuyển phôi tiếp theo.")
            self.skipped_ids[wid] = time.monotonic()
            if self.auto_armed:
                self._enter("SCAN", "Chuyển sang phôi tiếp theo...")
            else:
                self.abort(f"{reason} sau {self.max_retries} lần thử — đã dừng an toàn.")

    def _abort_or_rescan(self, wid: int, log_msg: str, ui_msg: str):
        self.ros.publish_gripper(85.0, self.grasp_force_pct, self.real_mode)
        self.ros.publish_pick_phase(0)
        self.log(log_msg)
        self.skipped_ids[wid] = time.monotonic()
        if self.auto_armed:
            self._enter("SCAN", ui_msg)
        else:
            self.abort(ui_msg)

    def step(self, tcp: List[float], cur_q: List[float], items: List[dict], obstacles: List[dict],
             selected_id: Optional[int], human_warn: bool):
        if not self.active:
            return
        now = time.monotonic()
        elapsed = now - self.state_ts

        if self.state == "SCAN":
            if human_warn:
                self.set_phase_ui("SCAN", "✋ Tay người trong vùng làm việc — tạm dừng gắp an toàn!")
                return
            best = self._select_best_workpiece(items, obstacles, selected_id)
            if best is None:
                if self.auto_armed:
                    self.set_phase_ui("SCAN", "Đang quét phôi tiếp theo trong ô gắp...")
                    return
                self.abort("Không thấy phôi hợp lệ trong vùng làm việc.")
                return
            self.retry_count = 0
            self._begin_cycle(best, tcp, cur_q, obstacles)

        elif self.state == "PRE_GRASP":
            bx, by, pick_z, j6_pick, box_h, _, wid, kind = self.latched_target
            obs_z = self._path_max_obs_z(tcp[0], tcp[1], bx, by, obstacles)
            pre_z = max(pick_z + 0.09, obs_z + 0.075)
            self.ros.publish_target(bx, by, pre_z, yaw=j6_pick)
            d_xy = math.hypot(tcp[0] - bx, tcp[1] - by)
            j6_err = abs(((cur_q[5] - j6_pick + math.pi) % (2.0 * math.pi)) - math.pi)
            j6_ok = (j6_err < 0.22) or (elapsed >= 2.5)
            if d_xy < 0.020 and abs(tcp[2] - pre_z) < 0.025 and j6_ok and elapsed >= 0.35:
                self.ros.publish_pick_phase(1, (bx, by, pick_z))
                self.ros.publish_target(bx, by, pick_z, yaw=j6_pick)
                self._enter(
                    "APPROACH",
                    f"Hạ thẳng tuyến tính gắp #{wid} {WORKPIECE_META[kind]['name']}",
                    timeout_s=self._motion_timeout(abs(pre_z - pick_z) + 0.05),
                )
            elif elapsed >= self.state_timeout_s:
                self._abort_or_rescan(
                    wid,
                    f"⚠️ Quá thời gian tiến tới Pre-Grasp #{wid} ({self.state_timeout_s:.1f}s) — hủy & quét lại.",
                    "Quá thời gian Pre-Grasp — quét lại phôi...",
                )

        elif self.state == "APPROACH":
            bx, by, pick_z, j6_pick, _, wid_est_mm, wid, _ = self.latched_target
            self.ros.publish_pick_phase(1, (bx, by, pick_z))
            self.ros.publish_target(bx, by, pick_z, yaw=j6_pick)
            d_xy = math.hypot(tcp[0] - bx, tcp[1] - by)
            if d_xy < 0.016 and abs(tcp[2] - pick_z) < 0.018 and elapsed >= 0.30:
                grasp_cmd = max(12.0, min(self.grasp_width_mm, wid_est_mm - 18.0))
                self.latched_grasp_cmd_mm = grasp_cmd
                self.ros.publish_gripper(grasp_cmd, self.grasp_force_pct, self.real_mode)
                self._enter("GRASP_VERIFY", f"Đóng kẹp {grasp_cmd:.0f}mm (phôi {wid_est_mm:.0f}mm) & kiểm chứng giữ vật...")
            elif elapsed >= self.state_timeout_s:
                obs_z = self._path_max_obs_z(tcp[0], tcp[1], bx, by, obstacles)
                pre_z = max(pick_z + 0.09, obs_z + 0.075)
                self.ros.publish_target(tcp[0], tcp[1], pre_z, yaw=j6_pick)
                self._abort_or_rescan(
                    wid,
                    f"⚠️ Quá thời gian hạ Approach #{wid} ({self.state_timeout_s:.1f}s) — không đóng kẹp, rút & quét lại.",
                    "Quá thời gian Approach — quét lại phôi...",
                )

        elif self.state == "GRASP_VERIFY":
            bx, by, pick_z, j6_pick, box_h, wid_est_mm, wid, kind = self.latched_target
            self.ros.publish_pick_phase(1, (bx, by, pick_z))
            if elapsed < self.grasp_delay_s:
                return
            at_part = (math.hypot(tcp[0] - bx, tcp[1] - by) < 0.030 and abs(tcp[2] - pick_z) < 0.030)
            if self.ros.has_gripper_joint:
                mw = self.ros.gripper_width_mm
                sym_ok = (self.ros.gripper_asymmetry_rad < 0.16) and (self.ros.gripper_tip_splay_rad < 0.14)
                ok = at_part and sym_ok and (mw >= self.latched_grasp_cmd_mm + 7.0) and (mw <= min(78.0, wid_est_mm + 16.0))
            else:
                ok = at_part
            if ok:
                obs_z = self._path_max_obs_z(tcp[0], tcp[1], self.latched_place[0], self.latched_place[1], obstacles)
                transit_z = max(pick_z + 0.10, obs_z + 0.075, self.arc_peak_z)
                self.ros.publish_pick_phase(2, (self.latched_payload[0], self.latched_payload[1], 0.0))
                self.ros.publish_target(bx, by, transit_z, yaw=j6_pick)
                self._enter(
                    "LIFT_TRANSIT",
                    f"✓ Kẹp chắc! Nâng +10cm & di chuyển sang ô {WORKPIECE_META[kind]['name']}",
                    timeout_s=self._motion_timeout(abs(transit_z - pick_z) + 0.05),
                )
            else:
                mw_str = f"{self.ros.gripper_width_mm:.1f}mm/cmd={self.latched_grasp_cmd_mm:.0f}mm" if self.ros.has_gripper_joint else "lệch TCP"
                self._handle_missed_grasp(wid, items, tcp, cur_q, obstacles, f"Gắp trượt #{wid} ({mw_str})")

        elif self.state == "LIFT_TRANSIT":
            bx, by, pick_z, j6_pick, _, _, wid, kind = self.latched_target
            px, py, pz, pyaw = self.latched_place
            obs_z = self._path_max_obs_z(bx, by, px, py, obstacles)
            transit_z = max(pick_z + 0.10, obs_z + 0.075, self.arc_peak_z)
            self.ros.publish_pick_phase(2, (self.latched_payload[0], self.latched_payload[1], 0.0))
            if self.sub_step == 0:
                self.ros.publish_target(bx, by, transit_z, yaw=j6_pick)
                if abs(tcp[2] - transit_z) < 0.025:
                    tbl_z = -0.035 if self.real_mode else 0.0
                    still_on_table = any(
                        it.get("kind") == kind
                        and float(it["pose"][2]) < (tbl_z + 0.055)
                        and math.hypot(float(it["pose"][0]) - bx, float(it["pose"][1]) - by) < 0.035
                        for it in items
                    )
                    if still_on_table:
                        self._handle_missed_grasp(
                            wid, items, tcp, cur_q, obstacles,
                            f"Phát hiện phôi #{wid} vẫn nằm trên bàn sau khi nâng",
                        )
                        return
                    self.sub_step = 1
                    self.state_ts = now
                    self.state_timeout_s = self._motion_timeout(math.hypot(px - tcp[0], py - tcp[1]) + 0.10)
                    self.ros.publish_target(px, py, transit_z, yaw=pyaw)
                elif elapsed >= self.state_timeout_s:
                    self._handle_missed_grasp(
                        wid, items, tcp, cur_q, obstacles,
                        f"Quá thời gian nâng Lift #{wid}",
                    )
            else:
                self.ros.publish_target(px, py, transit_z, yaw=pyaw)
                if math.hypot(tcp[0] - px, tcp[1] - py) < 0.015:
                    self.ros.publish_target(px, py, pz, yaw=pyaw)
                    self._enter(
                        "SOFT_PLACE_RETRACT",
                        f"Hạ thả cao 4.5cm tại ô {WORKPIECE_META[kind]['name']}",
                        timeout_s=self._motion_timeout(abs(transit_z - pz) + 0.05),
                    )
                elif elapsed >= self.state_timeout_s:
                    self._abort_or_rescan(
                        wid,
                        f"⚠️ Quá thời gian di chuyển tới ô thả #{wid} ({self.state_timeout_s:.1f}s) — dừng thả nhầm ô.",
                        "Quá thời gian Transit sang khay thả — hủy an toàn.",
                    )

        elif self.state == "SOFT_PLACE_RETRACT":
            px, py, pz, pyaw = self.latched_place
            _, _, _, _, _, _, _, kind = self.latched_target
            if self.sub_step == 0:
                self.ros.publish_pick_phase(2, (self.latched_payload[0], self.latched_payload[1], 0.0))
                self.ros.publish_target(px, py, pz, yaw=pyaw)
                settled = (math.hypot(tcp[0] - px, tcp[1] - py) < 0.015 and abs(tcp[2] - pz) < 0.015)
                if (settled and elapsed >= 0.35) or elapsed >= self.state_timeout_s:
                    if not settled:
                        self.log(f"⚠️ Hết thời gian hạ thả {self.state_timeout_s:.1f}s — mở kẹp nhả vật an toàn.")
                    self.sub_step = 1
                    self.state_ts = now
                    self.ros.publish_pick_phase(0)
                    self.ros.publish_gripper(85.0, self.grasp_force_pct, self.real_mode)
            elif self.sub_step == 1:
                if elapsed >= 0.45:
                    self.sub_step = 2
                    self.state_ts = now
                    self.ros.publish_target(px, py, pz + 0.10, yaw=pyaw)
            else:
                if abs(tcp[2] - (pz + 0.10)) < 0.030 or elapsed >= 2.0:
                    if self.run_mode == "auto":
                        self.slot_counts[kind] = self.slot_counts.get(kind, 0) + 1
                        self.on_slot_updated(self.slot_counts)
                        self.log(f"✅ Đã xếp {WORKPIECE_META[kind]['name']} (ô={self.slot_counts[kind]}).")
                        self._enter("SCAN", "Quét phôi tiếp theo trong vùng gắp...")
                    else:
                        self.log(f"✅ Hoàn thành Manual Gắp–Né–Thả {WORKPIECE_META[kind]['name']}.")
                        if self.return_home:
                            self.ros.publish_joints(HOME_Q)
                        self.active = False
                        self.state = "IDLE"
                        self.set_phase_ui("IDLE", "Hoàn tất 1 chu trình Manual!")


class M0609ControlStudio(QtWidgets.QMainWindow):
    """Clean 3-Tab Studio GUI for Doosan M0609 + Robotiq 2F-85 + 100Hz CBF-NMPC."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Doosan M0609 Control Studio (CBF-NMPC 100 Hz)")
        self.resize(1380, 860)

        self.system_mode = "sim"   # "sim" | "real"
        self.sim_scenario = "rail" # "rail" | "dynamic"
        self.dyn_mode = "circle"
        self.dyn_speed = 1.0
        self.dyn_paused = False
        self.estop_latched = False

        self.cur_q = list(HOME_Q)
        self.tcp_pos = list(HOME_TCP[:3])
        self.desired_j6 = HOME_Q[5]
        self.vision_items: List[dict] = []
        self.vision_obstacles: List[dict] = []
        self.vision_hands: List[dict] = []
        self.vision_human_warn = False
        self.selected_wp_id: Optional[int] = None

        self.processes: Dict[str, subprocess.Popen] = {}
        self.spawned_models: List[str] = []
        self._spawn_idx = 0
        self._gz_node = None

        self.ros = RosBridgeWorker(self)
        self.fsm = PickPlaceController(
            self.ros, self._append_log, self._update_fsm_ui, self._update_grid_ui
        )

        self.wp_select_mode = "auto"
        self.radar_target_xy: Optional[Tuple[float, float]] = None
        self._apply_dark_theme()
        self._build_ui()
        self._connect_ros()

        self.jog_dir = [0.0, 0.0, 0.0, 0.0]
        self.jog_anchor = list(self.tcp_pos)
        self.jog_timer = QTimer(self)
        self.jog_timer.timeout.connect(self._tick_jog)

        self.main_timer = QTimer(self)
        self.main_timer.timeout.connect(self._tick_main)
        self.main_timer.start(33)  # 30 Hz UI/FSM loop

        self.proc_timer = QTimer(self)
        self.proc_timer.timeout.connect(self._tick_processes)
        self.proc_timer.start(1000)

        self._set_mode("sim")

    def _apply_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #0F172A; color: #E2E8F0; font-family: 'Segoe UI', 'Ubuntu', sans-serif; font-size: 12px; }
            QGroupBox { border: 1px solid #334155; border-radius: 8px; margin-top: 10px; padding-top: 12px; font-weight: bold; color: #94A3B8; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QPushButton { background-color: #1E293B; border: 1px solid #334155; border-radius: 6px; padding: 6px 10px; font-weight: bold; color: #E2E8F0; }
            QPushButton:hover { background-color: #334155; }
            QPushButton:disabled { color: #64748B; background-color: #151F32; }
            QListWidget, QPlainTextEdit { background-color: #0B1120; border: 1px solid #1E293B; border-radius: 6px; }
            QTabWidget::pane { border: 1px solid #1E293B; border-radius: 6px; }
            QTabBar::tab { background: #1E293B; color: #94A3B8; padding: 8px 18px; margin-right: 4px; border-top-left-radius: 6px; border-top-right-radius: 6px; font-weight: bold; }
            QTabBar::tab:selected { background: #0EA5E9; color: #0F172A; }
            QDoubleSpinBox, QComboBox { background: #1E293B; border: 1px solid #334155; border-radius: 5px; padding: 3px 6px; color: #F8FAFC; }
        """)

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # ---- SHARED HEADER ----
        hdr = QtWidgets.QFrame()
        hdr.setStyleSheet("background: #1E293B; border-radius: 8px; padding: 4px;")
        hl = QtWidgets.QHBoxLayout(hdr)
        hl.setContentsMargins(10, 6, 10, 6)

        title = QtWidgets.QLabel("DOOSAN M0609 CONTROL STUDIO")
        title.setStyleSheet("font-size: 14px; font-weight: bold; color: #38BDF8;")
        hl.addWidget(title)
        hl.addSpacing(12)

        self.btn_mode_sim = QtWidgets.QPushButton("🖥 Sim Gazebo")
        self.btn_mode_sim.setCheckable(True)
        self.btn_mode_sim.clicked.connect(lambda: self._set_mode("sim"))
        self.btn_mode_real = QtWidgets.QPushButton("🦾 Real Bàn Thật")
        self.btn_mode_real.setCheckable(True)
        self.btn_mode_real.clicked.connect(lambda: self._set_mode("real"))
        hl.addWidget(self.btn_mode_sim)
        hl.addWidget(self.btn_mode_real)
        hl.addSpacing(12)

        hl.addWidget(QtWidgets.QLabel("Tốc độ:"))
        self.sld_speed = QtWidgets.QSlider(Qt.Horizontal)
        self.sld_speed.setRange(5, 100)
        self.sld_speed.setValue(30)
        self.sld_speed.setFixedWidth(120)
        self.lbl_speed = QtWidgets.QLabel("30%")
        self.lbl_speed.setFixedWidth(36)
        self.sld_speed.valueChanged.connect(self._on_speed_changed)
        hl.addWidget(self.sld_speed)
        hl.addWidget(self.lbl_speed)
        hl.addStretch()

        self.btn_home = QtWidgets.QPushButton("🏠 VỀ HOME")
        self.btn_home.setStyleSheet("background: #2563EB; color: white; padding: 7px 14px;")
        self.btn_home.clicked.connect(self._go_home)
        self.btn_estop = QtWidgets.QPushButton("🛑 E-STOP")
        self.btn_estop.setStyleSheet("background: #DC2626; color: white; padding: 7px 18px; font-size: 13px;")
        self.btn_estop.clicked.connect(self._trigger_estop)
        self.btn_reset_stop = QtWidgets.QPushButton("🔓 Reset STOP")
        self.btn_reset_stop.setStyleSheet("background: #059669; color: white; padding: 7px 12px;")
        self.btn_reset_stop.clicked.connect(self._reset_estop)
        hl.addWidget(self.btn_home)
        hl.addWidget(self.btn_estop)
        hl.addWidget(self.btn_reset_stop)
        root.addWidget(hdr)

        # ---- 3 TABS ----
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_tab1_pick_place(), "1. Vận Hành & Gắp Thả")
        self.tabs.addTab(self._build_tab2_radar_safety(), "2. Radar 2D & An Toàn 100 Hz")
        self.tabs.addTab(self._build_tab3_system(), "3. Hệ Thống & Log")
        root.addWidget(self.tabs, 1)

    def _build_tab1_pick_place(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        lay.setSpacing(10)

        # LEFT COLUMN: Camera + Gripper + Sim Spawn
        left = QtWidgets.QVBoxLayout()
        cam_grp = QtWidgets.QGroupBox("Camera Live & Trạng Thái")
        cl = QtWidgets.QVBoxLayout(cam_grp)
        cam_bar = QtWidgets.QHBoxLayout()
        self.lbl_cam_state = QtWidgets.QLabel("🔴 Vision: Tắt")
        self.lbl_cam_state.setStyleSheet("color: #F87171; font-weight: bold;")
        self.btn_quick_all = QtWidgets.QPushButton("▶ Bật Tất Cả")
        self.btn_quick_all.setFixedHeight(26)
        self.btn_quick_all.setStyleSheet("background: #059669; color: white; padding: 2px 10px; font-weight: bold;")
        self.btn_quick_all.clicked.connect(self._start_all_processes)
        self.btn_quick_vis = QtWidgets.QPushButton("📷 Bật Vision")
        self.btn_quick_vis.setFixedHeight(26)
        self.btn_quick_vis.setStyleSheet("background: #0284C7; color: white; padding: 2px 10px; font-weight: bold;")
        self.btn_quick_vis.clicked.connect(self._toggle_vision_quick)
        cam_bar.addWidget(self.lbl_cam_state)
        cam_bar.addStretch()
        cam_bar.addWidget(self.btn_quick_vis)
        cam_bar.addWidget(self.btn_quick_all)
        cl.addLayout(cam_bar)
        self.lbl_cam = QtWidgets.QLabel("Chưa có tín hiệu Camera.\nBấm 📷 Bật Vision hoặc ▶ Bật Tất Cả ngay phía trên.")
        self.lbl_cam.setAlignment(Qt.AlignCenter)
        self.lbl_cam.setMinimumSize(480, 360)
        self.lbl_cam.setStyleSheet("background: #020617; border: 1px solid #1E293B; border-radius: 6px; color: #64748B;")
        cl.addWidget(self.lbl_cam, 1)
        left.addWidget(cam_grp, 1)

        grip_grp = QtWidgets.QGroupBox("Tay Kẹp Robotiq 2F-85")
        gl = QtWidgets.QVBoxLayout(grip_grp)
        row_gq = QtWidgets.QHBoxLayout()
        for txt, mm in (("Mở (85mm)", 85), ("Phôi 6cm (55mm)", 55), ("Chặt (45mm)", 45), ("Đóng (0mm)", 0)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(lambda _c, v=mm: self._cmd_gripper(v))
            row_gq.addWidget(b)
        self.lbl_grip_fb = QtWidgets.QLabel("Thực tế: 85mm")
        self.lbl_grip_fb.setStyleSheet("color: #34D399; font-weight: bold;")
        row_gq.addWidget(self.lbl_grip_fb)
        gl.addLayout(row_gq)

        row_gs = QtWidgets.QHBoxLayout()
        row_gs.addWidget(QtWidgets.QLabel("Độ rộng:"))
        self.sld_grip_w = QtWidgets.QSlider(Qt.Horizontal)
        self.sld_grip_w.setRange(0, 85)
        self.sld_grip_w.setValue(55)
        self.sld_grip_w.valueChanged.connect(self._on_grip_param)
        self.lbl_grip_w = QtWidgets.QLabel("55mm")
        row_gs.addWidget(self.sld_grip_w)
        row_gs.addWidget(self.lbl_grip_w)
        row_gs.addSpacing(10)
        row_gs.addWidget(QtWidgets.QLabel("Lực:"))
        self.sld_grip_f = QtWidgets.QSlider(Qt.Horizontal)
        self.sld_grip_f.setRange(10, 100)
        self.sld_grip_f.setValue(40)
        self.sld_grip_f.valueChanged.connect(self._on_grip_param)
        self.lbl_grip_f = QtWidgets.QLabel("40%")
        row_gs.addWidget(self.sld_grip_f)
        row_gs.addWidget(self.lbl_grip_f)
        gl.addLayout(row_gs)
        left.addWidget(grip_grp)

        self.sim_spawn_grp = QtWidgets.QGroupBox("Quản Lý Phôi Mô Phỏng (Gazebo)")
        sl = QtWidgets.QHBoxLayout(self.sim_spawn_grp)
        self.cmb_spawn = QtWidgets.QComboBox()
        for k in WORKPIECE_ORDER:
            self.cmb_spawn.addItem(WORKPIECE_META[k]["name"], k)
        self.sp_spawn_qty = QtWidgets.QSpinBox()
        self.sp_spawn_qty.setRange(1, 6)
        self.sp_spawn_qty.setValue(1)
        self.sp_spawn_qty.setPrefix("SL: ")
        self.sp_spawn_qty.setStyleSheet("background: #1E293B; border: 1px solid #334155; border-radius: 5px; padding: 3px 6px; color: #F8FAFC;")
        self.btn_add_wp = QtWidgets.QPushButton("➕ Thêm Phôi")
        self.btn_add_wp.setStyleSheet("background: #0284C7; color: white;")
        self.btn_add_wp.clicked.connect(self._spawn_sim_workpiece)
        self.btn_add_all6 = QtWidgets.QPushButton("➕ Đủ 6 Loại")
        self.btn_add_all6.setStyleSheet("background: #7C3AED; color: white;")
        self.btn_add_all6.clicked.connect(self._spawn_all_six_workpieces)
        btn_rst_wp = QtWidgets.QPushButton("🔄 Reset Bàn")
        btn_rst_wp.clicked.connect(self._reset_sim_bench)
        sl.addWidget(self.cmb_spawn, 1)
        sl.addWidget(self.sp_spawn_qty)
        sl.addWidget(self.btn_add_wp)
        sl.addWidget(self.btn_add_all6)
        sl.addWidget(btn_rst_wp)
        left.addWidget(self.sim_spawn_grp)
        lay.addLayout(left, 6)

        # RIGHT COLUMN: Detected List + 3x2 Grid + Mode/Jog + Run Bar
        right = QtWidgets.QVBoxLayout()

        det_grp = QtWidgets.QGroupBox("Nhận Diện 6 Loại Phôi & Vật Cản (Bấm chọn phôi muốn gắp)")
        det_grp.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        dl = QtWidgets.QVBoxLayout(det_grp)
        dl.setSpacing(6)
        det_hdr = QtWidgets.QHBoxLayout()
        self.lbl_obs_summary = QtWidgets.QLabel("Vật cản: 0 | Tay người: 0")
        self.lbl_obs_summary.setStyleSheet("color: #FBBF24; font-weight: bold;")
        self.lbl_selected_wp = QtWidgets.QLabel("Tự động (ưu tiên)")
        self.lbl_selected_wp.setStyleSheet("color: #38BDF8; font-weight: bold;")
        self.btn_wp_mode = QtWidgets.QPushButton("🤖 Tự động ưu tiên")
        self.btn_wp_mode.setFixedHeight(24)
        self.btn_wp_mode.setStyleSheet("background: #1E293B; color: #CBD5E1; border: 1px solid #475569; padding: 2px 8px; font-size: 11px;")
        self.btn_wp_mode.clicked.connect(self._toggle_wp_select_mode)
        det_hdr.addWidget(self.lbl_obs_summary)
        det_hdr.addStretch()
        det_hdr.addWidget(self.lbl_selected_wp)
        det_hdr.addWidget(self.btn_wp_mode)
        dl.addLayout(det_hdr)
        self.lst_parts = QtWidgets.QListWidget()
        self.lst_parts.setFixedHeight(120)
        self.lst_parts.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.lst_parts.setStyleSheet(
            "QListWidget { background: #0B1120; border: 1px solid #334155; border-radius: 6px; }"
            "QListWidget::item { padding: 4px 6px; border-radius: 4px; }"
            "QListWidget::item:selected { background: #1D4ED8; color: #FFFFFF; font-weight: bold; }"
        )
        self.lst_parts.itemPressed.connect(self._on_part_clicked)
        self.lst_parts.itemClicked.connect(self._on_part_clicked)
        dl.addWidget(self.lst_parts)
        right.addWidget(det_grp)

        grid_grp = QtWidgets.QGroupBox("Lưới Phân Loại 3×2 (6 Ô Thả)")
        ggl = QtWidgets.QVBoxLayout(grid_grp)
        g_cards = QtWidgets.QGridLayout()
        self.slot_cards: Dict[str, QtWidgets.QPushButton] = {}
        for kind in WORKPIECE_ORDER:
            meta = WORKPIECE_META[kind]
            btn = QtWidgets.QPushButton(f"{meta['name']}\n0 đã thả")
            btn.setFixedHeight(48)
            btn.setStyleSheet(f"border: 2px solid {meta['hex']}; background: #0B1120; color: {meta['hex']};")
            btn.clicked.connect(lambda _c, k=kind: self._use_slot_as_manual(k))
            self.slot_cards[kind] = btn
            g_cards.addWidget(btn, meta["row"], meta["col"])
        ggl.addLayout(g_cards)
        btn_rst_grid = QtWidgets.QPushButton("🔄 Reset Bộ Đếm 3×2")
        btn_rst_grid.clicked.connect(self.fsm.reset_slots)
        ggl.addWidget(btn_rst_grid)
        right.addWidget(grid_grp)

        mode_grp = QtWidgets.QGroupBox("Chế Độ Gắp & Jog Tinh Chỉnh (XYZ + J6)")
        ml = QtWidgets.QVBoxLayout(mode_grp)
        mrow = QtWidgets.QHBoxLayout()
        self.btn_mode_auto = QtWidgets.QPushButton("🤖 AUTO LIÊN TỤC (3×2)")
        self.btn_mode_auto.setCheckable(True)
        self.btn_mode_auto.setChecked(True)
        self.btn_mode_auto.setFixedHeight(34)
        self.btn_mode_manual = QtWidgets.QPushButton("🎯 MANUAL (1 LẦN)")
        self.btn_mode_manual.setCheckable(True)
        self.btn_mode_manual.setFixedHeight(34)
        self._pick_mode_grp = QtWidgets.QButtonGroup(self)
        self._pick_mode_grp.setExclusive(True)
        self._pick_mode_grp.addButton(self.btn_mode_auto)
        self._pick_mode_grp.addButton(self.btn_mode_manual)
        self.btn_mode_auto.toggled.connect(lambda c: self._on_pick_mode_toggled("auto" if c else "manual"))
        self.rb_auto = self.btn_mode_auto
        self.rb_manual = self.btn_mode_manual
        mrow.addWidget(self.btn_mode_auto)
        mrow.addWidget(self.btn_mode_manual)
        self.lbl_tcp_mini = QtWidgets.QLabel("TCP: [-0.41, -0.04, 0.18]")
        self.lbl_tcp_mini.setStyleSheet("color: #38BDF8; font-family: monospace;")
        mrow.addStretch()
        mrow.addWidget(self.lbl_tcp_mini)
        ml.addLayout(mrow)

        jog_grid = QtWidgets.QHBoxLayout()
        for lbl_j, vec in (("X-", (-1, 0, 0, 0)), ("X+", (1, 0, 0, 0)), ("Y-", (0, -1, 0, 0)),
                           ("Y+", (0, 1, 0, 0)), ("Z-", (0, 0, -1, 0)), ("Z+", (0, 0, 1, 0)),
                           ("R-", (0, 0, 0, -1)), ("R+", (0, 0, 0, 1))):
            jb = QtWidgets.QPushButton(lbl_j)
            jb.setFixedHeight(32)
            jb.pressed.connect(lambda v=vec: self._start_jog(v))
            jb.released.connect(self._stop_jog)
            jog_grid.addWidget(jb)
        ml.addLayout(jog_grid)

        prow = QtWidgets.QHBoxLayout()
        self.btn_confirm_place = QtWidgets.QPushButton("📍 Xác Nhận Điểm Thả Manual")
        self.btn_confirm_place.setStyleSheet("background: #0284C7; color: white;")
        self.btn_confirm_place.clicked.connect(self._confirm_manual_place)
        self.lbl_place_status = QtWidgets.QLabel("Chưa chốt điểm thả")
        self.lbl_place_status.setStyleSheet("color: #94A3B8;")
        prow.addWidget(self.btn_confirm_place)
        prow.addWidget(self.lbl_place_status, 1)
        ml.addLayout(prow)

        trow = QtWidgets.QHBoxLayout()
        trow.addWidget(QtWidgets.QLabel("Đỉnh cung (m):"))
        self.sp_arc_z = QtWidgets.QDoubleSpinBox()
        self.sp_arc_z.setRange(0.08, 0.45)
        self.sp_arc_z.setSingleStep(0.02)
        self.sp_arc_z.setDecimals(2)
        self.sp_arc_z.setValue(0.16)
        self.sp_arc_z.valueChanged.connect(lambda v: setattr(self.fsm, "arc_peak_z", float(v)))
        trow.addWidget(self.sp_arc_z)
        self.chk_home_after = QtWidgets.QCheckBox("Về HOME")
        self.chk_home_after.setChecked(True)
        self.chk_home_after.toggled.connect(lambda c: setattr(self.fsm, "return_home", bool(c)))
        trow.addWidget(self.chk_home_after)
        ml.addLayout(trow)
        right.addWidget(mode_grp)

        run_grp = QtWidgets.QGroupBox("Chu Trình Gắp Tự Động (7 Bước VGR + Kiểm Chứng Kẹp)")
        rl = QtWidgets.QVBoxLayout(run_grp)
        self.lbl_fsm_stage = QtWidgets.QLabel("Sẵn sàng.")
        self.lbl_fsm_stage.setStyleSheet("color: #34D399; font-weight: bold;")
        rl.addWidget(self.lbl_fsm_stage)
        self.bar_fsm = QtWidgets.QProgressBar()
        self.bar_fsm.setRange(0, 6)
        self.bar_fsm.setValue(0)
        self.bar_fsm.setFormat("%p%")
        rl.addWidget(self.bar_fsm)
        rbtns = QtWidgets.QHBoxLayout()
        self.btn_run = QtWidgets.QPushButton("▶ CHẠY TỰ ĐỘNG")
        self.btn_run.setFixedHeight(42)
        self.btn_run.setStyleSheet("background: #059669; color: white; font-size: 13px;")
        self.btn_run.clicked.connect(self._on_run_clicked)
        self.btn_stop = QtWidgets.QPushButton("■ DỪNG")
        self.btn_stop.setFixedHeight(42)
        self.btn_stop.setStyleSheet("background: #D97706; color: white; font-size: 13px;")
        self.btn_stop.clicked.connect(self._on_stop_clicked)
        rbtns.addWidget(self.btn_run, 2)
        rbtns.addWidget(self.btn_stop, 1)
        rl.addLayout(rbtns)
        right.addWidget(run_grp)
        lay.addLayout(right, 5)
        self._on_pick_mode_toggled("auto")
        return w

    def _build_tab2_radar_safety(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        lay.setSpacing(12)

        radar_grp = QtWidgets.QGroupBox("Radar An Toàn 2D (Click / Kéo để di chuyển Robot • ISO/TS 15066)")
        rl = QtWidgets.QVBoxLayout(radar_grp)
        self.radar = LightweightRadar2D()
        self.radar.target_clicked.connect(self._on_radar_target_clicked)
        rl.addWidget(self.radar, 1)
        rctrl = QtWidgets.QHBoxLayout()
        self.lbl_radar_target = QtWidgets.QLabel("Click / kéo trên Radar để chọn đích di chuyển")
        self.lbl_radar_target.setStyleSheet("color: #94A3B8; font-family: monospace; font-size: 11px;")
        rctrl.addWidget(self.lbl_radar_target, 1)
        rctrl.addWidget(QtWidgets.QLabel("Độ cao đích Z (m):"))
        self.spn_radar_z = QtWidgets.QDoubleSpinBox()
        self.spn_radar_z.setRange(0.02, 0.45)
        self.spn_radar_z.setSingleStep(0.02)
        self.spn_radar_z.setDecimals(2)
        self.spn_radar_z.setValue(0.10)
        self.spn_radar_z.setFixedWidth(74)
        self.spn_radar_z.valueChanged.connect(self._on_radar_z_changed)
        rctrl.addWidget(self.spn_radar_z)
        rl.addLayout(rctrl)
        lay.addWidget(radar_grp, 6)

        mon_grp = QtWidgets.QGroupBox("Giám Sát Bộ Điều Khiển CBF-NMPC 100 Hz")
        ml = QtWidgets.QVBoxLayout(mon_grp)
        grid = QtWidgets.QGridLayout()
        self.mon_labels: Dict[str, QtWidgets.QLabel] = {}
        cards = [
            ("h_min", "Khoảng cách an toàn h_min", "-- mm"),
            ("h_b",   "Rào cản phanh h_b",        "-- mm"),
            ("ssm",   "Hệ số tốc độ ISO SSM",     "100%"),
            ("hand",  "Khoảng cách tới tay",      "-- m"),
            ("lat",   "Thời gian giải (NMPC+QP)", "-- ms"),
            ("flags", "Cảnh báo phanh (F1 / F2)", "0 / 0"),
            ("tau",   "Đột biến Torque khớp",     "0.0 Nm"),
            ("trip",  "Trạng thái Torque Guard",  "Bình thường"),
        ]
        for idx, (key, cap, init_v) in enumerate(cards):
            box = QtWidgets.QFrame()
            box.setStyleSheet("background: #0B1120; border: 1px solid #1E293B; border-radius: 8px; padding: 8px;")
            bl = QtWidgets.QVBoxLayout(box)
            c_lbl = QtWidgets.QLabel(cap)
            c_lbl.setStyleSheet("color: #94A3B8; font-size: 11px;")
            v_lbl = QtWidgets.QLabel(init_v)
            v_lbl.setStyleSheet("color: #38BDF8; font-size: 17px; font-weight: bold;")
            bl.addWidget(c_lbl)
            bl.addWidget(v_lbl)
            self.mon_labels[key] = v_lbl
            grid.addWidget(box, idx // 2, idx % 2)
        ml.addLayout(grid)
        ml.addStretch()
        lay.addWidget(mon_grp, 5)
        return w

    def _build_tab3_system(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)

        top_row = QtWidgets.QHBoxLayout()
        btn_all_on = QtWidgets.QPushButton("▶ Bật Tất Cả")
        btn_all_on.setStyleSheet("background: #059669; color: white; padding: 8px 18px;")
        btn_all_on.clicked.connect(self._start_all_processes)
        btn_all_off = QtWidgets.QPushButton("■ Tắt Tất Cả")
        btn_all_off.setStyleSheet("background: #DC2626; color: white; padding: 8px 18px;")
        btn_all_off.clicked.connect(self._stop_all_processes)
        top_row.addWidget(btn_all_on)
        top_row.addWidget(btn_all_off)
        top_row.addStretch()
        lay.addLayout(top_row)

        cards = QtWidgets.QHBoxLayout()

        # 1. Gazebo / Driver
        g1 = QtWidgets.QGroupBox("1. Robot / Mô Phỏng Gazebo")
        l1 = QtWidgets.QVBoxLayout(g1)
        self.lbl_proc_robot = QtWidgets.QLabel("🔴 Đang dừng")
        self.cmb_sim_scen = QtWidgets.QComboBox()
        self.cmb_sim_scen.addItem("Bản 1: Thanh Ray (Mặc định)", "rail")
        self.cmb_sim_scen.addItem("Bản 2: Vật Cản Động", "dynamic")
        self.cmb_sim_scen.currentIndexChanged.connect(lambda i: setattr(self, "sim_scenario", self.cmb_sim_scen.itemData(i)))
        b1_row = QtWidgets.QHBoxLayout()
        b1_on = QtWidgets.QPushButton("▶ Bật"); b1_on.clicked.connect(self.start_robot_process)
        b1_off = QtWidgets.QPushButton("■ Tắt"); b1_off.clicked.connect(self.stop_robot_process)
        b1_row.addWidget(b1_on); b1_row.addWidget(b1_off)
        l1.addWidget(self.lbl_proc_robot)
        l1.addWidget(self.cmb_sim_scen)
        l1.addLayout(b1_row)
        cards.addWidget(g1)

        # 2. NMPC 100 Hz
        g2 = QtWidgets.QGroupBox("2. Bộ Điều Khiển NMPC 100 Hz")
        l2 = QtWidgets.QVBoxLayout(g2)
        self.lbl_proc_nmpc = QtWidgets.QLabel("🔴 Đang dừng")
        self.chk_torque_guard = QtWidgets.QCheckBox("Bật Torque Spike Guard (Real)")
        trow = QtWidgets.QHBoxLayout()
        trow.addWidget(QtWidgets.QLabel("Ngưỡng (Nm):"))
        self.sp_torque_thresh = QtWidgets.QDoubleSpinBox()
        self.sp_torque_thresh.setRange(4.0, 60.0)
        self.sp_torque_thresh.setValue(18.0)
        trow.addWidget(self.sp_torque_thresh)
        b2_row = QtWidgets.QHBoxLayout()
        b2_on = QtWidgets.QPushButton("▶ Bật"); b2_on.clicked.connect(self.start_nmpc_process)
        b2_off = QtWidgets.QPushButton("■ Tắt"); b2_off.clicked.connect(self.stop_nmpc_process)
        b2_row.addWidget(b2_on); b2_row.addWidget(b2_off)
        l2.addWidget(self.lbl_proc_nmpc)
        l2.addWidget(self.chk_torque_guard)
        l2.addLayout(trow)
        l2.addLayout(b2_row)
        cards.addWidget(g2)

        # 3. Vision
        g3 = QtWidgets.QGroupBox("3. Vision (Sim GT / Real D435i)")
        l3 = QtWidgets.QVBoxLayout(g3)
        self.lbl_proc_vis = QtWidgets.QLabel("🔴 Đang dừng")
        self.lbl_vis_desc = QtWidgets.QLabel("SIM: Tọa độ chuẩn Gazebo\nREAL: YOLO11 V3 + D435i")
        self.lbl_vis_desc.setStyleSheet("color: #94A3B8; font-size: 11px;")
        b3_row = QtWidgets.QHBoxLayout()
        b3_on = QtWidgets.QPushButton("▶ Bật"); b3_on.clicked.connect(self.start_vision_process)
        b3_off = QtWidgets.QPushButton("■ Tắt"); b3_off.clicked.connect(self.stop_vision_process)
        b3_row.addWidget(b3_on); b3_row.addWidget(b3_off)
        l3.addWidget(self.lbl_proc_vis)
        l3.addWidget(self.lbl_vis_desc)
        l3.addLayout(b3_row)
        cards.addWidget(g3)

        lay.addLayout(cards)

        # Dynamic obstacle controls for Sim Dynamic scenario
        dyn_grp = QtWidgets.QGroupBox("Điều Khiển Vật Cản Động (Bản 2 Sim)")
        dl = QtWidgets.QHBoxLayout(dyn_grp)
        for txt, md in (("Tròn", "circle"), ("Zigzag", "zigzag")):
            db = QtWidgets.QPushButton(txt)
            db.clicked.connect(lambda _c, m=md: self._set_dyn_obs(mode=m))
            dl.addWidget(db)
        self.sld_dyn_spd = QtWidgets.QSlider(Qt.Horizontal)
        self.sld_dyn_spd.setRange(3, 25)
        self.sld_dyn_spd.setValue(10)
        self.sld_dyn_spd.valueChanged.connect(lambda v: self._set_dyn_obs(speed=v / 10.0))
        dl.addWidget(QtWidgets.QLabel("Tốc độ:"))
        dl.addWidget(self.sld_dyn_spd)
        btn_dp = QtWidgets.QPushButton("⏯ Tạm Dừng / Tiếp")
        btn_dp.clicked.connect(lambda: self._set_dyn_obs(paused=not self.dyn_paused))
        dl.addWidget(btn_dp)
        lay.addWidget(dyn_grp)

        log_grp = QtWidgets.QGroupBox("Log Hệ Thống")
        ll = QtWidgets.QVBoxLayout(log_grp)
        self.txt_log = QtWidgets.QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        ll.addWidget(self.txt_log)
        lay.addWidget(log_grp, 1)
        return w

    def _connect_ros(self):
        self.ros.image_ready.connect(self._on_cam_img)
        self.ros.status_ready.connect(self._on_vision_status)
        self.ros.ee_ready.connect(self._on_ee_pose)
        self.ros.monitor_ready.connect(self._on_monitor)
        self.ros.joints_ready.connect(self._on_joints)

    def _append_log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        self.txt_log.appendPlainText(f"[{ts}] {msg}")

    def _set_mode(self, mode: str):
        self.system_mode = mode if mode in ("sim", "real") else "sim"
        is_sim = (self.system_mode == "sim")
        self.ros.sim_mode = is_sim
        self.btn_mode_sim.setChecked(is_sim)
        self.btn_mode_real.setChecked(not is_sim)
        self.btn_mode_sim.setStyleSheet("background: #0284C7; color: white;" if is_sim else "")
        self.btn_mode_real.setStyleSheet("background: #059669; color: white;" if not is_sim else "")
        self.sim_spawn_grp.setVisible(is_sim)
        self.cmb_sim_scen.setVisible(is_sim)
        self.fsm.real_mode = not is_sim
        if is_sim:
            self.sld_speed.setValue(80)
            self._append_log("Chế độ: Sim Gazebo (Tọa độ Ground-Truth).")
        else:
            self.sld_speed.setValue(20)
            self._append_log("Chế độ: Real Bàn Thật (Camera D435i + YOLO11 V3).")

    def _on_speed_changed(self, val: int):
        self.lbl_speed.setText(f"{val}%")
        self.fsm.speed_pct = float(val)
        self.ros.publish_speed(val)

    def _go_home(self):
        if self.estop_latched:
            QtWidgets.QMessageBox.warning(self, "Đang khóa E-STOP", "Hãy bấm 🔓 Reset STOP trước khi về HOME.")
            return
        self.radar_target_xy = None
        self.fsm.abort("Đang di chuyển về HOME an toàn...")
        self.ros.publish_joints(HOME_Q)
        self.desired_j6 = HOME_Q[5]
        self._append_log("Lệnh MoveJ -> HOME an toàn.")

    def _trigger_estop(self):
        self.estop_latched = True
        self.radar_target_xy = None
        self._stop_jog()
        self.fsm.abort("🛑 E-STOP ĐANG KÍCH HOẠT!", call_hw_stop=True)
        self.ros.publish_estop(True)
        self._append_log("🛑 E-STOP kích hoạt!")

    def _reset_estop(self):
        self.estop_latched = False
        self.ros.publish_estop(False)
        self._update_fsm_ui("IDLE", "Đã mở khóa E-STOP / Torque Trip. Sẵn sàng.")
        self._append_log("🔓 Đã Reset STOP.")

    def _on_cam_img(self, qimg: QImage):
        pm = QPixmap.fromImage(qimg).scaled(self.lbl_cam.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.lbl_cam.setPixmap(pm)

    def _on_ee_pose(self, x: float, y: float, z: float):
        self.tcp_pos = [x, y, z]
        self.lbl_tcp_mini.setText(f"TCP: [{x:.2f}, {y:.2f}, {z:.2f}]")

    def _on_joints(self, q: List[float], grip_w: float):
        self.cur_q = q
        self.lbl_grip_fb.setText(f"Thực tế: {grip_w:.0f}mm")

    def _on_vision_status(self, data: dict):
        self.vision_items = data.get("detected_items", []) or []
        self.vision_obstacles = data.get("obstacles", []) or []
        self.vision_hands = data.get("hands", []) or []
        self.vision_human_warn = bool(data.get("human_warning", False))
        self.lbl_obs_summary.setText(
            f"Vật cản: {len(self.vision_obstacles)} | Tay người: {len(self.vision_hands)}"
            + ("  ⚠️ CẨN THẬN TAY!" if self.vision_human_warn else "")
        )
        visible_ids = {int(it.get("id", -1)) for it in self.vision_items}
        if self.selected_wp_id is not None and int(self.selected_wp_id) not in visible_ids:
            self.selected_wp_id = None

        self.lst_parts.blockSignals(True)
        old_ids = [int(self.lst_parts.item(i).data(Qt.UserRole)) for i in range(self.lst_parts.count())]
        new_ids = [int(it.get("id", -1)) for it in self.vision_items]
        rebuild = (old_ids != new_ids)
        if rebuild:
            self.lst_parts.clear()

        current_item = None
        for idx, it in enumerate(self.vision_items):
            wid = int(it.get("id", -1))
            kind = it.get("kind", "")
            meta = WORKPIECE_META.get(kind, {"name": kind, "hex": "#E2E8F0"})
            px, py, pz = it["pose"][:3]
            zone = "Trong ô" if it.get("in_zone", False) else "Ngoài ô"
            is_sel = (self.wp_select_mode == "manual" and self.selected_wp_id is not None and wid == int(self.selected_wp_id))
            prefix = "★ " if is_sel else ""
            text = f"{prefix}#{wid} {meta['name']} [{px:.2f}, {py:.2f}, {pz:.2f}] • {zone}"
            if rebuild:
                li = QtWidgets.QListWidgetItem(text)
                li.setData(Qt.UserRole, wid)
                self.lst_parts.addItem(li)
            else:
                li = self.lst_parts.item(idx)
                if li.text() != text:
                    li.setText(text)
            li.setForeground(QColor(meta["hex"]))
            if is_sel:
                current_item = li
        if current_item is not None:
            self.lst_parts.setCurrentItem(current_item)
        else:
            self.lst_parts.clearSelection()
        self.lst_parts.blockSignals(False)
        self._refresh_wp_selection_ui()

    def _refresh_wp_selection_ui(self):
        if self.wp_select_mode == "manual":
            self.btn_wp_mode.setText("👆 Chọn thủ công")
            self.btn_wp_mode.setStyleSheet("background: #1D4ED8; color: #FFFFFF; border: 1px solid #60A5FA; padding: 2px 8px; font-size: 11px;")
            sel_item = None
            if self.selected_wp_id is not None:
                for it in self.vision_items:
                    if int(it.get("id", -1)) == int(self.selected_wp_id):
                        sel_item = it
                        break
            if sel_item is not None:
                kind = sel_item.get("kind", "")
                meta = WORKPIECE_META.get(kind, {"name": kind, "hex": "#38BDF8"})
                self.lbl_selected_wp.setText(f"★ Đã chọn: #{int(self.selected_wp_id)} {meta['name']}")
                self.lbl_selected_wp.setStyleSheet(f"color: {meta['hex']}; font-weight: bold;")
            else:
                self.lbl_selected_wp.setText("Chưa chọn (bấm phôi dưới)")
                self.lbl_selected_wp.setStyleSheet("color: #FBBF24; font-weight: bold;")
        else:
            self.btn_wp_mode.setText("🤖 Tự động ưu tiên")
            self.btn_wp_mode.setStyleSheet("background: #1E293B; color: #CBD5E1; border: 1px solid #475569; padding: 2px 8px; font-size: 11px;")
            self.lbl_selected_wp.setText("Tự động (ưu tiên)")
            self.lbl_selected_wp.setStyleSheet("color: #38BDF8; font-weight: bold;")

    def _set_wp_select_mode(self, mode: str):
        self.wp_select_mode = "manual" if mode == "manual" else "auto"
        if self.wp_select_mode == "auto":
            self.selected_wp_id = None
            self.lst_parts.blockSignals(True)
            self.lst_parts.clearSelection()
            self.lst_parts.blockSignals(False)
        self._refresh_wp_selection_ui()

    def _toggle_wp_select_mode(self):
        self._set_wp_select_mode("auto" if self.wp_select_mode == "manual" else "manual")

    def _on_part_clicked(self, item: QtWidgets.QListWidgetItem):
        wid = int(item.data(Qt.UserRole))
        self.selected_wp_id = wid
        self._set_wp_select_mode("manual")

    def _clear_selected_wp(self):
        self._set_wp_select_mode("auto")

    def _on_pick_mode_toggled(self, mode: str):
        is_auto = (mode == "auto")
        self.btn_mode_auto.setStyleSheet(
            "background: #059669; color: #FFFFFF; border: 2px solid #34D399; font-weight: bold;"
            if is_auto else
            "background: #1E293B; color: #94A3B8; border: 1px solid #334155;"
        )
        self.btn_mode_manual.setStyleSheet(
            "background: #0284C7; color: #FFFFFF; border: 2px solid #38BDF8; font-weight: bold;"
            if not is_auto else
            "background: #1E293B; color: #94A3B8; border: 1px solid #334155;"
        )
        if hasattr(self, "btn_run"):
            self.btn_run.setText("▶ CHẠY AUTO LIÊN TỤC (3×2)" if is_auto else "▶ GẮP 1 LẦN (MANUAL)")
            self.btn_run.setStyleSheet(
                ("background: #059669;" if is_auto else "background: #0284C7;")
                + " color: white; font-size: 13px; font-weight: bold;"
            )

    def _on_monitor(self, vals: List[float]):
        if len(vals) < 9:
            return
        self.mon_labels["h_min"].setText(f"{vals[0] * 1000.0:.1f} mm")
        self.mon_labels["h_b"].setText(f"{vals[1] * 1000.0:.1f} mm")
        self.mon_labels["lat"].setText(f"{(vals[6] + vals[7]):.2f} ms")
        self.mon_labels["flags"].setText(f"{int(vals[3])} / {int(vals[4])}")
        if len(vals) >= 13:
            self.mon_labels["ssm"].setText(f"{vals[9] * 100.0:.0f}%")
            self.mon_labels["hand"].setText(f"{vals[10]:.2f} m" if vals[10] < 1.9 else "> 1.9 m")
            self.mon_labels["tau"].setText(f"{vals[12]:.1f} Nm")
            tripped = vals[11] > 0.5
            self.mon_labels["trip"].setText("⚠️ TORQUE TRIP!" if tripped else "Bình thường")
            self.mon_labels["trip"].setStyleSheet(
                f"color: {'#EF4444' if tripped else '#34D399'}; font-size: 16px; font-weight: bold;"
            )

    def _cmd_gripper(self, mm: float):
        self.sld_grip_w.setValue(int(mm))
        self.ros.publish_gripper(mm, self.fsm.grasp_force_pct, self.system_mode == "real")

    def _on_grip_param(self):
        w = self.sld_grip_w.value()
        f = self.sld_grip_f.value()
        self.lbl_grip_w.setText(f"{w}mm")
        self.lbl_grip_f.setText(f"{f}%")
        self.fsm.grasp_width_mm = float(w)
        self.fsm.grasp_force_pct = float(f)
        self.ros.publish_gripper(w, f, self.system_mode == "real")

    def _update_grid_ui(self, counts: Dict[str, int]):
        for kind, btn in self.slot_cards.items():
            meta = WORKPIECE_META[kind]
            c = counts.get(kind, 0)
            btn.setText(f"{meta['name']}\n{c} đã thả")

    def _use_slot_as_manual(self, kind: str):
        sx, sy = WORKPIECE_META[kind]["slot"]
        tbl_z = -0.035 if self.system_mode == "real" else 0.0
        pz = tbl_z + 0.060
        self.fsm.confirmed_place = [sx, sy, pz, self.desired_j6]
        self.rb_manual.setChecked(True)
        self.lbl_place_status.setText(f"Ô {WORKPIECE_META[kind]['name']} [{sx:.2f}, {sy:.2f}, {pz:.2f}]")
        self.lbl_place_status.setStyleSheet("color: #34D399;")

    def _confirm_manual_place(self):
        tx, ty, tz = self.tcp_pos
        self.fsm.confirmed_place = [tx, ty, tz, float(self.cur_q[5])]
        self.lbl_place_status.setText(f"Đã chốt [{tx:.2f}, {ty:.2f}, {tz:.2f}]")
        self.lbl_place_status.setStyleSheet("color: #34D399;")

    def _jog_kinematics(self):
        """Return (v_cart_max, a_cart_dec, w_j6) aligned with m0609_nmpc_node."""
        speed_scale = max(0.01, min(1.0, self.sld_speed.value() / 100.0))
        is_real = (self.system_mode == "real")
        v_cart_max = max(0.03, 0.22 * speed_scale) if is_real else max(0.06, 0.35 * speed_scale)
        a_cart_dec = 0.55 if is_real else 1.40
        w_j6 = max(0.08, 0.65 * speed_scale) if is_real else max(0.20, 1.80 * speed_scale)
        return v_cart_max, a_cart_dec, w_j6

    def _jog_xyz_target(self, direction, offset: float):
        """Compute clamped XYZ target using offset along jogged axes and anchor on others."""
        tx = self.tcp_pos[0] + direction[0] * offset if direction[0] != 0 else self.jog_anchor[0]
        ty = self.tcp_pos[1] + direction[1] * offset if direction[1] != 0 else self.jog_anchor[1]
        tz = self.tcp_pos[2] + direction[2] * offset if direction[2] != 0 else self.jog_anchor[2]
        return (
            max(-0.78, min(-0.24, tx)),
            max(-0.62, min(0.62, ty)),
            max(-0.02, min(0.55, tz)),
        )

    def _start_jog(self, vec):
        if self.estop_latched or self.fsm.active:
            return
        self.radar_target_xy = None
        self.jog_dir = list(vec)
        self.jog_anchor = list(self.tcp_pos)
        self.desired_j6 = float(self.cur_q[5])
        self._tick_jog()
        if not self.jog_timer.isActive():
            self.jog_timer.start(25)

    def _stop_jog(self):
        prev_dir = list(self.jog_dir)
        self.jog_dir = [0.0, 0.0, 0.0, 0.0]
        self.jog_timer.stop()
        if self.estop_latched or self.fsm.active or not any(prev_dir):
            return
        if any(prev_dir[:3]):
            v_cart_max, a_cart_dec, _ = self._jog_kinematics()
            d_brake = (v_cart_max * v_cart_max) / (2.0 * a_cart_dec)
            stop_margin = max(0.002, min(0.010, 0.35 * d_brake))
            tx, ty, tz = self._jog_xyz_target(prev_dir, stop_margin)
            self.ros.publish_target(tx, ty, tz, yaw=self.desired_j6)
        elif prev_dir[3] != 0:
            self.desired_j6 = float(self.cur_q[5])
            self.ros.publish_target(self.jog_anchor[0], self.jog_anchor[1], self.jog_anchor[2], yaw=self.desired_j6)

    def _tick_jog(self):
        if self.estop_latched or self.fsm.active:
            self._stop_jog()
            return
        v_cart_max, a_cart_dec, w_j6 = self._jog_kinematics()
        if any(self.jog_dir[:3]):
            d_brake = (v_cart_max * v_cart_max) / (2.0 * a_cart_dec)
            lead = d_brake + max(0.015, v_cart_max * 0.08)
            tx, ty, tz = self._jog_xyz_target(self.jog_dir, lead)
            self.ros.publish_target(tx, ty, tz, yaw=self.desired_j6)
        elif self.jog_dir[3] != 0:
            self.desired_j6 = max(-5.75, min(5.75, self.desired_j6 + self.jog_dir[3] * w_j6 * 0.025))
            self.ros.publish_target(self.jog_anchor[0], self.jog_anchor[1], self.jog_anchor[2], yaw=self.desired_j6)

    def _on_radar_target_clicked(self, tx: float, ty: float):
        if self.estop_latched:
            self.lbl_radar_target.setText("🛑 Đang khóa E-STOP — bấm Reset STOP trước.")
            return
        if self.fsm.active:
            self.lbl_radar_target.setText("⚠️ Đang chạy chu trình tự động — bấm DỪNG trước.")
            return
        self._stop_jog()
        tz = float(self.spn_radar_z.value())
        self.radar_target_xy = (tx, ty)
        self.desired_j6 = float(self.cur_q[5])
        self.ros.publish_target(tx, ty, tz, yaw=self.desired_j6)
        self.lbl_radar_target.setText(f"🎯 Đích Radar: [{tx:.2f}, {ty:.2f}, {tz:.2f}] m")

    def _on_radar_z_changed(self, tz: float):
        if self.radar_target_xy is not None and not self.estop_latched and not self.fsm.active:
            tx, ty = self.radar_target_xy
            self.ros.publish_target(tx, ty, float(tz), yaw=self.desired_j6)
            self.lbl_radar_target.setText(f"🎯 Đích Radar: [{tx:.2f}, {ty:.2f}, {float(tz):.2f}] m")

    def _update_fsm_ui(self, stage: str, msg: str):
        idx = FSM_STAGES.index(stage) if stage in FSM_STAGES else 0
        self.bar_fsm.setValue(idx)
        self.lbl_fsm_stage.setText(f"[{stage}] {msg}")

    def _on_run_clicked(self):
        if self.estop_latched:
            QtWidgets.QMessageBox.warning(self, "Đang khóa E-STOP", "Hãy bấm 🔓 Reset STOP trước.")
            return
        if self.wp_select_mode == "manual" and self.selected_wp_id is None:
            QtWidgets.QMessageBox.warning(
                self, "Chưa chọn phôi",
                "Đang ở chế độ 👆 Chọn thủ công: hãy bấm chọn phôi muốn gắp trong danh sách hoặc chuyển sang 🤖 Tự động ưu tiên.",
            )
            return
        mode = "auto" if self.rb_auto.isChecked() else "manual"
        sel_id = self.selected_wp_id if self.wp_select_mode == "manual" else None
        ok, err = self.fsm.start(mode, self.vision_items, self.vision_obstacles, sel_id, self.vision_human_warn)
        if not ok:
            QtWidgets.QMessageBox.warning(self, "Không thể chạy", err)
        else:
            self.radar_target_xy = None

    def _on_stop_clicked(self):
        self.fsm.abort("Người dùng bấm ■ DỪNG.")
        self._append_log("Đã dừng chu trình gắp.")

    def _tick_main(self):
        self.ros.spin_once()
        if self.fsm.active and not self.estop_latched:
            sel_id = self.selected_wp_id if self.wp_select_mode == "manual" else None
            self.fsm.step(self.tcp_pos, self.cur_q, self.vision_items, self.vision_obstacles, sel_id, self.vision_human_warn)
            if (self.fsm.run_mode == "auto" and self.selected_wp_id is not None
                    and self.fsm.state != "SCAN" and self.fsm.latched_target is not None
                    and int(self.fsm.latched_target[6]) == int(self.selected_wp_id)):
                self._clear_selected_wp()
        tgt_xy = None
        if self.fsm.active and self.fsm.latched_target:
            tgt_xy = (self.fsm.latched_target[0], self.fsm.latched_target[1])
        elif self.radar_target_xy is not None:
            tgt_xy = self.radar_target_xy
        self.radar.update_state(self.cur_q, tgt_xy, self.vision_items, self.vision_obstacles, self.fsm.slot_counts)

    # ---- PROCESS MANAGEMENT ----
    @staticmethod
    def _build_ros_cmd(ros_cmd: str, with_acados: bool = False) -> str:
        parts = []
        for p in ("/opt/ros/jazzy/setup.bash", "/opt/ros/humble/setup.bash"):
            if os.path.isfile(p):
                parts.append(f"source {shlex.quote(p)}")
                break
        for parent in Path(os.path.realpath(__file__)).parents:
            cand = parent / "install" / "setup.bash"
            if cand.is_file():
                parts.append(f"source {shlex.quote(str(cand))}")
                break
        if with_acados:
            ac_lib = Path(os.path.realpath(__file__)).resolve().parents[3] / "acados" / "lib"
            if ac_lib.is_dir():
                parts.append(f"export LD_LIBRARY_PATH={shlex.quote(str(ac_lib))}:$LD_LIBRARY_PATH")
        parts.append(ros_cmd)
        return f"bash -c {shlex.quote(' && '.join(parts))}"

    def start_robot_process(self):
        self.stop_robot_process()
        if self.system_mode == "real":
            cmd = self._build_ros_cmd("ros2 launch dsr_bringup2 dsr_bringup2_rviz.launch.py mode:=real model:=m0609 host:=192.168.137.100 port:=12345 gui:=false")
        else:
            world = "pick_and_place_dynamic.sdf" if self.sim_scenario == "dynamic" else "pick_and_place_rail.sdf"
            cmd = self._build_ros_cmd(f"ros2 launch dsr_m0609_nmpc gazebo_pick_and_place.launch.py world_name:={world}")
        self.processes["robot"] = subprocess.Popen(cmd, shell=True, preexec_fn=os.setsid)
        if self.system_mode == "sim" and self.sim_scenario == "dynamic":
            QTimer.singleShot(2500, self._start_dyn_node)
        self._append_log(f"Khởi động Robot ({self.system_mode.upper()}).")

    def stop_robot_process(self):
        p = self.processes.pop("robot", None)
        if p:
            try:
                os.killpg(os.getpgid(p.pid), 9)
            except Exception:
                pass
        dp = self.processes.pop("dyn", None)
        if dp:
            try:
                os.killpg(os.getpgid(dp.pid), 9)
            except Exception:
                pass
        subprocess.run(
            "pkill -9 -f '[g]z sim|[r]os_gz_bridge|[r]obot_state_publisher|[s]tatic_transform_publisher|[p]arameter_bridge|[d]ynamic_obstacle_node|[d]sr_controller2'",
            shell=True,
            timeout=2,
        )

    def _start_dyn_node(self):
        cmd = self._build_ros_cmd(f"ros2 run dsr_m0609_nmpc dynamic_obstacle_node.py --mode {self.dyn_mode}")
        self.processes["dyn"] = subprocess.Popen(cmd, shell=True, preexec_fn=os.setsid)

    def _set_dyn_obs(self, mode=None, speed=None, paused=None):
        if mode is not None:
            self.dyn_mode = mode
        if speed is not None:
            self.dyn_speed = float(speed)
        if paused is not None:
            self.dyn_paused = bool(paused)
        self.ros.publish_dyn_ctrl(self.dyn_mode, self.dyn_speed, self.dyn_paused)

    def start_nmpc_process(self):
        self.stop_nmpc_process()
        args = [f"-p real_robot_mode:={'true' if self.system_mode == 'real' else 'false'}"]
        if self.chk_torque_guard.isChecked():
            args.append("-p enable_torque_guard:=true")
            args.append(f"-p torque_spike_thresh_nm:={self.sp_torque_thresh.value():.1f}")
        cmd = self._build_ros_cmd(f"ros2 run dsr_m0609_nmpc m0609_nmpc_node --ros-args {' '.join(args)}", with_acados=True)
        self.processes["nmpc"] = subprocess.Popen(cmd, shell=True, preexec_fn=os.setsid)
        QTimer.singleShot(1000, lambda: self.ros.publish_speed(self.sld_speed.value()))
        self._append_log("Khởi động NMPC 100 Hz.")

    def stop_nmpc_process(self):
        p = self.processes.pop("nmpc", None)
        if p:
            try:
                os.killpg(os.getpgid(p.pid), 9)
            except Exception:
                pass
        subprocess.run("pkill -9 -f '[m]0609_nmpc_node'", shell=True, timeout=2)

    def start_vision_process(self):
        self.stop_vision_process()
        if self.system_mode == "real":
            cmd = self._build_ros_cmd("ros2 launch dsr_m0609_nmpc real_vision.launch.py use_real_extrinsics:=true")
        else:
            cmd = self._build_ros_cmd("ros2 run dsr_m0609_nmpc dsr_vision_node.py --ros-args -p camera_source:=ros -p workspace_mode:=sim -p auto_publish_nmpc_obstacle:=true")
        self.processes["vision"] = subprocess.Popen(cmd, shell=True, preexec_fn=os.setsid)
        self._tick_processes()
        self._append_log(f"Khởi động Vision ({self.system_mode.upper()}).")

    def stop_vision_process(self):
        p = self.processes.pop("vision", None)
        if p:
            try:
                os.killpg(os.getpgid(p.pid), 9)
            except Exception:
                pass
        subprocess.run("pkill -9 -f '[d]sr_vision_node'", shell=True, timeout=2)
        self._tick_processes()

    def _start_all_processes(self):
        self.start_robot_process()
        if self.system_mode == "sim":
            QTimer.singleShot(5000, self.start_vision_process)
            QTimer.singleShot(8000, self.start_nmpc_process)
        else:
            QTimer.singleShot(3000, self.start_nmpc_process)
            QTimer.singleShot(3800, self.start_vision_process)

    def _stop_all_processes(self):
        self.fsm.abort("Tắt toàn bộ hệ thống.")
        self.stop_vision_process()
        self.stop_nmpc_process()
        self.stop_robot_process()

    def _toggle_vision_quick(self):
        p = self.processes.get("vision")
        if p is not None and p.poll() is None:
            self.stop_vision_process()
            self._append_log("Đã tắt Vision từ Tab 1.")
        else:
            self.start_vision_process()

    def _tick_processes(self):
        for key, lbl in (("robot", self.lbl_proc_robot), ("nmpc", self.lbl_proc_nmpc), ("vision", self.lbl_proc_vis)):
            p = self.processes.get(key)
            running = bool(p is not None and p.poll() is None)
            lbl.setText("🟢 Đang chạy" if running else "🔴 Đang dừng")
            lbl.setStyleSheet(f"color: {'#34D399' if running else '#EF4444'}; font-weight: bold;")
            if key == "vision":
                self.lbl_cam_state.setText("🟢 Vision: Đang chạy" if running else "🔴 Vision: Tắt")
                self.lbl_cam_state.setStyleSheet(f"color: {'#34D399' if running else '#F87171'}; font-weight: bold;")
                self.btn_quick_vis.setText("■ Tắt Vision" if running else "📷 Bật Vision")
                self.btn_quick_vis.setStyleSheet(
                    ("background: #DC2626;" if running else "background: #0284C7;")
                    + " color: white; padding: 2px 10px; font-weight: bold;"
                )

    # ---- SIM WORKPIECE SPAWN & RESET ----
    def _spawn_single_gz_workpiece(self, kind: str, lx: float, ly: float):
        self._spawn_idx += 1
        mname = f"spawned_{kind}_{self._spawn_idx}"
        is_cyl = WORKPIECE_META[kind]["is_cyl"]
        geom = "<cylinder><radius>0.030</radius><length>0.060</length></cylinder>" if is_cyl else "<box><size>0.06 0.06 0.06</size></box>"
        c_map = {
            "orange_cube": "1.0 0.22 0.02 1", "orange_cyl": "1.0 0.38 0.04 1",
            "green_box": "0.10 0.88 0.34 1", "green_cyl": "0.12 0.94 0.28 1",
            "black_box": "0.08 0.08 0.08 1", "black_cyl": "0.08 0.08 0.08 1",
        }
        rgba = c_map.get(kind, "1 0.5 0 1")
        sdf = (
            f'<?xml version="1.0"?><sdf version="1.8"><model name="{mname}"><pose>{lx:.3f} {ly:.3f} 0.782 0 0 0</pose>'
            f'<link name="lnk"><inertial><mass>0.12</mass><inertia><ixx>0.00007</ixx><iyy>0.00007</iyy><izz>0.00006</izz></inertia></inertial>'
            f'<collision name="col"><geometry>{geom}</geometry>'
            '<surface><friction><ode><mu>1.5</mu><mu2>1.5</mu2></ode></friction>'
            '<bounce><restitution_coefficient>0.0</restitution_coefficient></bounce>'
            '<contact><ode><kp>1000000.0</kp><kd>100.0</kd><max_vel>0.01</max_vel><min_depth>0.001</min_depth></ode></contact></surface>'
            f'</collision>'
            f'<visual name="vis"><geometry>{geom}</geometry><material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material></visual></link></model></sdf>'
        )
        self.spawned_models.append(mname)
        wname = "m0609_dynamic_obstacle_world" if self.sim_scenario == "dynamic" else "m0609_rail_world"
        if HAVE_GZ and entity_factory_pb2 and boolean_pb2:
            def _run():
                try:
                    n = self._gz_node or gz_transport.Node()
                    self._gz_node = n
                    req = entity_factory_pb2.EntityFactory()
                    req.sdf = sdf; req.name = mname
                    n.request(f"/world/{wname}/create", req, entity_factory_pb2.EntityFactory, boolean_pb2.Boolean, 1500)
                except Exception:
                    pass
            threading.Thread(target=_run, daemon=True).start()

    def _spawn_sim_workpiece(self):
        kind = str(self.cmb_spawn.currentData())
        qty = int(self.sp_spawn_qty.value())
        spots = [
            (-0.30, -0.25), (-0.40, -0.25), (-0.50, -0.25),
            (-0.30, -0.35), (-0.40, -0.35), (-0.50, -0.35),
            (-0.28, -0.45), (-0.37, -0.45), (-0.45, -0.45),
        ]
        for q_i in range(qty):
            lx, ly = spots[(self._spawn_idx) % len(spots)]
            self._spawn_single_gz_workpiece(kind, lx, ly)
        self._append_log(f"➕ Thêm {qty}x {WORKPIECE_META[kind]['name']} vào vùng gắp.")

    def _spawn_all_six_workpieces(self):
        spots = [
            (-0.30, -0.25), (-0.40, -0.25), (-0.50, -0.25),
            (-0.30, -0.36), (-0.40, -0.36), (-0.50, -0.36),
        ]
        for k, (lx, ly) in zip(WORKPIECE_ORDER, spots):
            self._spawn_single_gz_workpiece(k, lx, ly)
        self._append_log("➕ Đã thêm đủ 6 loại phôi (3 Hộp + 3 Trụ) lên bàn.")

    def _reset_sim_bench(self):
        wname = "m0609_dynamic_obstacle_world" if self.sim_scenario == "dynamic" else "m0609_rail_world"
        to_del = list(self.spawned_models)
        self.spawned_models.clear()
        self._spawn_idx = 0
        if to_del and HAVE_GZ and entity_pb2 and boolean_pb2:
            def _rm():
                try:
                    n = self._gz_node or gz_transport.Node()
                    for mn in to_del:
                        r = entity_pb2.Entity(); r.name = mn; r.type = entity_pb2.Entity.MODEL
                        n.request(f"/world/{wname}/remove", r, entity_pb2.Entity, boolean_pb2.Boolean, 1000)
                except Exception:
                    pass
            threading.Thread(target=_rm, daemon=True).start()
        reqs = [
            f"gz service -s /world/{wname}/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --timeout 1200 --req 'name: \"target_orange_cube\", position: {{x: -0.36, y: -0.32, z: 0.781}}, orientation: {{z: 1.0, w: 0.0}}'",
            f"gz service -s /world/{wname}/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --timeout 1200 --req 'name: \"target_green_cyl\", position: {{x: -0.48, y: -0.34, z: 0.781}}, orientation: {{z: 1.0, w: 0.0}}'",
        ]
        if self.sim_scenario != "dynamic":
            reqs.append(f"gz service -s /world/{wname}/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --timeout 1200 --req 'name: \"obstacle_rail_yellow\", position: {{x: -0.48, y: -0.05, z: 0.803}}, orientation: {{z: 1.0, w: 0.0}}'")
        subprocess.Popen(self._build_ros_cmd(" ; ".join(reqs)), shell=True)
        self.fsm.reset_slots()
        self._append_log("🔄 Đã Reset bàn Gazebo & bộ đếm 3×2.")

    def closeEvent(self, ev):
        self._stop_all_processes()
        self.ros.shutdown()
        super().closeEvent(ev)


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = M0609ControlStudio()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
