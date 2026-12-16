#!/usr/bin/env python3
"""
4-Point Eye-to-Hand Calibration (Kabsch 3D-to-3D SVD) for Doosan M0609 + RealSense D435I.
100% READ-ONLY on /dsr01/joint_states (never sends any motion command to the robot).

Workflow:
  1. Place an orange cube at 4+ distinct positions on the white workbench.
  2. Left-click the center of the cube's top face in the D435I window to lock P_cam.
  3. Manually jog / hand-guide the robot gripper tip to touch that exact top-center point.
  4. Press SPACE to record the (P_cam, P_base) pair.
  5. After >= 4 points, press ENTER (or 'c') to solve Kabsch SVD & save config/real_camera_extrinsics.yaml.
"""

import math
import os
import sys
import threading
import time
import numpy as np
import cv2
import yaml

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

try:
    import pyrealsense2 as rs
except ImportError:
    print("ERROR: pyrealsense2 not found. Run with /home/minhduc/yolo_env/bin/python or ROS2 python with pyrealsense2.")
    sys.exit(1)

L_TCP_M = 0.210  # Measured SVM + Robotiq 2F-85 length (21.0 cm)
OUT_YAML = os.path.expanduser("~/ros2_ws/src/dsr_m0609_nmpc/config/real_camera_extrinsics.yaml")


def rpy_to_rot_np(r, p, y):
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return Rz @ Ry @ Rx


def rot_to_rpy_np(R):
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        r = math.atan2(R[2, 1], R[2, 2])
        p = math.atan2(-R[2, 0], sy)
        y = math.atan2(R[1, 0], R[0, 0])
    else:
        r = math.atan2(-R[1, 2], R[1, 1])
        p = math.atan2(-R[2, 0], sy)
        y = 0.0
    return r, p, y


def hom_np(R, p):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def m0609_fk(q, l_tcp=L_TCP_M):
    """Exact Doosan M0609 FK matching generate_kinematic_nmpc.py + configurable L_tcp."""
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
        T_orig = hom_np(rpy_to_rot_np(*rpy_o), np.array(p_o, dtype=np.float64))
        T_rot = hom_np(rpy_to_rot_np(0.0, 0.0, float(q[i])), np.zeros(3, dtype=np.float64))
        T = T @ T_orig @ T_rot
    T_tcp = T @ hom_np(np.eye(3), np.array([0.0, 0.0, l_tcp], dtype=np.float64))
    return T_tcp[:3, 3].copy()


def solve_kabsch(P_cam, P_base):
    """Find rigid transform T_base_cam such that P_base ~= R @ P_cam + t."""
    A = np.asarray(P_cam, dtype=np.float64)
    B = np.asarray(P_base, dtype=np.float64)
    ca = A.mean(axis=0)
    cb = B.mean(axis=0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = cb - R @ ca
    preds = (R @ A.T).T + t
    errs = np.linalg.norm(preds - B, axis=1)
    rmse = float(np.sqrt(np.mean(errs ** 2)))
    return R, t, errs, rmse


class JointReader(Node):
    def __init__(self):
        super().__init__("calibrate_cam_joint_reader")
        self.q = [0.0] * 6
        self.has_js = False
        self.last_ts = 0.0
        self.create_subscription(JointState, "/dsr01/joint_states", self._cb, 10)

    def _cb(self, msg: JointState):
        for i, name in enumerate(msg.name):
            if name.startswith("joint_") and len(name) == 7 and name[6].isdigit():
                idx = int(name[6]) - 1
                if 0 <= idx < 6 and i < len(msg.position):
                    self.q[idx] = float(msg.position[i])
        self.has_js = True
        self.last_ts = time.monotonic()


def main():
    rclpy.init()
    node = JointReader()
    spin_thr = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thr.start()

    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    prof = pipe.start(cfg)
    align = rs.align(rs.stream.color)

    dev = prof.get_device()
    ds = dev.first_depth_sensor()
    try:
        ds.set_option(rs.option.visual_preset, 3.0)  # High Accuracy
        ds.set_option(rs.option.laser_power, 220.0)
    except Exception:
        pass
    depth_scale = ds.get_depth_scale()
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    fx, fy, cx, cy = intr.fx, intr.fy, intr.ppx, intr.ppy

    clicked_uv = None
    locked_pcam = None
    pairs_cam = []
    pairs_base = []

    def on_mouse(event, x, y, flags, param):
        nonlocal clicked_uv
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked_uv = (int(x), int(y))

    win = "Eye-to-Hand 4-Point Calibration (Click Cube Top -> Touch TCP -> SPACE)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 720)
    cv2.setMouseCallback(win, on_mouse)

    try:
        while True:
            frames = pipe.wait_for_frames(timeout_ms=2000)
            aligned = align.process(frames)
            c_fr = aligned.get_color_frame()
            d_fr = aligned.get_depth_frame()
            if not c_fr or not d_fr:
                continue
            bgr = np.asanyarray(c_fr.get_data()).copy()
            depth_m = np.asanyarray(d_fr.get_data()).astype(np.float32) * depth_scale

            if clicked_uv is not None:
                u, v = clicked_uv
                patch = depth_m[max(0, v - 3):min(480, v + 4), max(0, u - 3):min(640, u + 4)]
                valid = patch[(patch > 0.25) & (patch < 2.5)]
                if len(valid) > 0:
                    z = float(np.median(valid))
                    locked_pcam = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=np.float64)
                else:
                    locked_pcam = None
                clicked_uv = None

            tcp_now = m0609_fk(node.q, L_TCP_M) if node.has_js else None

            vis = bgr.copy()
            # Draw recorded points
            for idx, pc in enumerate(pairs_cam):
                pu = int(round(pc[0] * fx / pc[2] + cx))
                pv = int(round(pc[1] * fy / pc[2] + cy))
                cv2.circle(vis, (pu, pv), 6, (0, 255, 0), -1)
                cv2.putText(vis, f"P{idx+1}", (pu + 8, pv - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

            if locked_pcam is not None:
                pu = int(round(locked_pcam[0] * fx / locked_pcam[2] + cx))
                pv = int(round(locked_pcam[1] * fy / locked_pcam[2] + cy))
                cv2.drawMarker(vis, (pu, pv), (0, 200, 255), cv2.MARKER_CROSS, 18, 2)
                cv2.putText(
                    vis,
                    f"Cam:[{locked_pcam[0]:.3f},{locked_pcam[1]:.3f},{locked_pcam[2]:.3f}]",
                    (max(10, pu - 90), max(25, pv - 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 200, 255), 2,
                )

            js_txt = (
                f"TCP(L={L_TCP_M:.3f}m): [{tcp_now[0]:.4f}, {tcp_now[1]:.4f}, {tcp_now[2]:.4f}]"
                if tcp_now is not None else "CHO /dsr01/joint_states..."
            )
            cv2.rectangle(vis, (0, 0), (640, 56), (15, 20, 30), -1)
            cv2.putText(vis, f"Saved: {len(pairs_cam)}/4+ | {js_txt}", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 255, 160) if tcp_now is not None else (0, 120, 255), 2)
            cv2.putText(vis, "Click tam vat -> Cham TCP -> [SPACE] Luu | [z] Xoa | [ENTER] Tinh & Luu YAML | [q] Thoat",
                        (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 230, 240), 1)

            cv2.imshow(win, vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q") or k == 27:
                break
            elif k == ord(" "):
                if locked_pcam is not None and tcp_now is not None:
                    pairs_cam.append(locked_pcam.copy())
                    pairs_base.append(tcp_now.copy())
                    print(f"[SAVED P{len(pairs_cam)}] Cam={np.round(locked_pcam, 4)}  Base={np.round(tcp_now, 4)}")
                    locked_pcam = None
                else:
                    print("[WARN] Can click chon tam vat tren anh VA co /dsr01/joint_states truoc khi bam SPACE!")
            elif k == ord("z") and pairs_cam:
                pairs_cam.pop()
                pairs_base.pop()
                print(f"[UNDO] Con {len(pairs_cam)} diem.")
            elif k in (13, 10, ord("c")):
                if len(pairs_cam) < 4:
                    print(f"[WARN] Can it nhat 4 diem (hien co {len(pairs_cam)}).")
                    continue
                R_opt, t_opt, errs, rmse = solve_kabsch(pairs_cam, pairs_base)
                r_opt, p_opt, y_opt = rot_to_rpy_np(R_opt)
                # Also compute camera_link from camera_color_optical_frame:
                # static_tf optical = rpy(-pi/2, 0, -pi/2) -> T_cam_link = T_opt @ inv(T_optical)
                R_link_opt = rpy_to_rot_np(-math.pi / 2.0, 0.0, -math.pi / 2.0)
                R_cam_link = R_opt @ R_link_opt.T
                rl, pl, yl = rot_to_rpy_np(R_cam_link)

                os.makedirs(os.path.dirname(OUT_YAML), exist_ok=True)
                data = {
                    "l_tcp_m": float(L_TCP_M),
                    "table_z_base_m": -0.035,
                    "rmse_m": round(rmse, 5),
                    "point_errors_mm": [round(float(e * 1000.0), 2) for e in errs],
                    "base_to_optical": {
                        "x": round(float(t_opt[0]), 5),
                        "y": round(float(t_opt[1]), 5),
                        "z": round(float(t_opt[2]), 5),
                        "roll": round(float(r_opt), 6),
                        "pitch": round(float(p_opt), 6),
                        "yaw": round(float(y_opt), 6),
                    },
                    "base_to_camera_link": {
                        "x": round(float(t_opt[0]), 5),
                        "y": round(float(t_opt[1]), 5),
                        "z": round(float(t_opt[2]), 5),
                        "roll": round(float(rl), 6),
                        "pitch": round(float(pl), 6),
                        "yaw": round(float(yl), 6),
                    },
                }
                with open(OUT_YAML, "w") as f:
                    yaml.safe_dump(data, f, sort_keys=False)
                print("\n=== CALIBRATION RESULT ===")
                print(f"RMSE: {rmse*1000.0:.2f} mm | Per-point errors (mm): {data['point_errors_mm']}")
                print(f"base_to_camera_link: {data['base_to_camera_link']}")
                print(f"Saved to: {OUT_YAML}\n")
    finally:
        pipe.stop()
        cv2.destroyAllWindows()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
