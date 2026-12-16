#!/usr/bin/env python3
"""
Closed-loop 100 Hz NMPC Benchmark & HTML Report Generator (IEEE TCST Validation).
Evaluates:
  - Methods: None (disable_avoidance:=true), Baseline (use_cbf_filter:=false), Proposed (use_cbf_filter:=true)
  - Scenarios: S1 (Static Pillar), S2 (Fast Hand Intrusion), S3 (Multi-Obstacle Corridor), S4 (Whole-Body High Reach)
  - Plus Real-Mode 100 Hz verification (real_robot_mode:=true, speed_scale:=0.30)
Outputs self-contained HTML report with KPI cards, Table I, Fig. 1 (h_min boxplot), and Fig. 2 (S2 time-series).
"""

import argparse
import base64
import datetime
import io
import json
import math
import os
import signal
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float64, Float64MultiArray
from dsr_msgs2.msg import ServojRtStream


HOME_Q = [-3.0634, 0.0897, 1.5841, 0.0070, 1.4519, 4.8405]
PICK_TARGET = (-0.45, -0.25, 0.14)


def make_scenario_spec(scenario: str, seed: int) -> Dict:
    rng = np.random.default_rng(1000 + seed * 37 + sum(ord(c) for c in scenario))
    jx = float(rng.uniform(-0.015, 0.015))
    jy = float(rng.uniform(-0.015, 0.015))

    if scenario == "S1":
        # Static Pillar on straight transit [-0.45, -0.25, 0.14] -> [-0.45, +0.25, 0.14]
        return {
            "name": "S1: Static Pillar",
            "short": "Static Pillar",
            "duration": 3.5,
            "target": (-0.45, 0.25, 0.14),
            "obstacles": lambda t: [
                (-0.45 + jx, 0.00 + jy, 0.23, 0.055, 0.0, 0.0, 0.0),
            ],
        }
    elif scenario == "S2":
        # Fast Hand Intrusion across corridor: lunges fast toward mid-bench then retracts
        spd = 0.52 + 0.03 * seed
        y_off = float(rng.uniform(-0.04, 0.01))
        def obs_s2(t):
            tm = max(0.0, t - 0.20)
            if tm < 0.48:
                x = -0.22 - spd * tm
                vx = -spd
            elif tm < 1.35:
                w = 8.0
                x_mid = -0.22 - spd * 0.48
                x = x_mid + 0.055 * math.sin(w * (tm - 0.48))
                vx = 0.055 * w * math.cos(w * (tm - 0.48))
            else:
                tr = min(0.85, tm - 1.35)
                x_hold = -0.22 - spd * 0.48
                x = x_hold + spd * tr
                vx = spd if tr < 0.85 else 0.0
            return [(x, y_off, 0.24, 0.055, 1.0, vx, 0.0)]
        return {
            "name": "S2: Fast Hand Intrusion",
            "short": "Fast Hand",
            "duration": 3.8,
            "target": (-0.45, 0.25, 0.14),
            "obstacles": obs_s2,
        }
    elif scenario == "S3":
        # Multi-Obstacle Narrow Corridor (2 simultaneous pillars blocking straight corridor)
        return {
            "name": "S3: Multi-Obstacle Corridor",
            "short": "Multi-Obstacle",
            "duration": 3.8,
            "target": (-0.45, 0.25, 0.14),
            "obstacles": lambda t: [
                (-0.50 + jx, -0.02 + jy, 0.23, 0.055, 0.0, 0.0, 0.0),
                (-0.39 + jx,  0.03 - jy, 0.23, 0.055, 0.0, 0.0, 0.0),
            ],
        }
    elif scenario == "S4":
        # Whole-Body High Reach + Forearm Link Obstacle + TCP Bench Obstacle
        return {
            "name": "S4: Whole-Body High Reach",
            "short": "Whole-Body",
            "duration": 3.8,
            "target": (-0.48, 0.25, 0.22),
            "obstacles": lambda t: [
                (-0.46 + jx, 0.00 + jy, 0.21, 0.052, 0.0, 0.0, 0.0),
                (-0.35 + jx, 0.05 + jy, 0.35, 0.058, 1.0, 0.06 * math.cos(2.5 * max(0.0, t - 0.2)), 0.0),
            ],
        }
    raise ValueError(f"Unknown scenario {scenario}")


class BenchHarness(Node):
    def __init__(self, node_name: str, q_init: List[float], target_xyz: Tuple[float, float, float],
                 obs_fn, duration: float, real_mode: bool = False):
        super().__init__(node_name)
        self.q = list(q_init)
        self.dq = [0.0] * 6
        self.target_xyz = target_xyz
        self.obs_fn = obs_fn
        self.duration = duration
        self.real_mode = real_mode

        self.js_pub = self.create_publisher(JointState, "/dsr01/joint_states", 10)
        self.tgt_pub = self.create_publisher(PoseStamped, "/nmpc/target_ee_pose", 10)
        self.obs_pub = self.create_publisher(Float64MultiArray, "/nmpc/obstacles_array", 10)
        self.spd_pub = self.create_publisher(Float64, "/nmpc/speed_scale", 10)

        self.create_subscription(Float64MultiArray, "/dsr_position_controller/commands", self._cmd_cb, 30)
        self.create_subscription(ServojRtStream, "/dsr01/servoj_rt_stream", self._rt_cb, 30)
        self.create_subscription(PoseStamped, "/nmpc/current_ee_pose", self._ee_cb, 30)
        self.create_subscription(Float64MultiArray, "/nmpc/safety_monitor", self._mon_cb, 30)

        self.t_start = time.monotonic()
        self.target_sent = False
        self.settled = False
        self.done = False

        # Logs after t >= 0.20s
        self.ts: List[float] = []
        self.q_hist: List[List[float]] = []
        self.ee_poses: List[Tuple[float, float, float]] = []
        self.cmd_times: List[float] = []
        self.rt_times: List[float] = []
        self.rt_time_fields: List[float] = []
        self.max_rt_ddeg = 0.0
        self.last_rt_pos = None
        self.max_dq = 0.0

        self.mon_t: List[float] = []
        self.h_min: List[float] = []
        self.hb_min: List[float] = []
        self.beta_eff: List[float] = []
        self.f1: List[float] = []
        self.f2: List[float] = []
        self.a_ratio: List[float] = []
        self.solve_ms: List[float] = []
        self.qp_ms: List[float] = []

        self.timer = self.create_timer(0.01, self._tick)

    def _publish_obs(self, t_rel: float):
        items = self.obs_fn(t_rel)
        msg = Float64MultiArray()
        arr = [float(len(items))]
        for it in items:
            arr.extend([float(v) for v in it])
        msg.data = arr
        self.obs_pub.publish(msg)

    def _publish_target(self):
        tgt = PoseStamped()
        tgt.header.stamp = self.get_clock().now().to_msg()
        tgt.header.frame_id = "base_link"
        tgt.pose.position.x = float(self.target_xyz[0])
        tgt.pose.position.y = float(self.target_xyz[1])
        tgt.pose.position.z = float(self.target_xyz[2])
        tgt.pose.orientation.w = 1.0
        self.tgt_pub.publish(tgt)

    def _tick(self):
        now = time.monotonic()
        t_rel = now - self.t_start

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [f"joint_{i+1}" for i in range(6)]
        msg.position = list(self.q)
        msg.velocity = list(self.dq)
        self.js_pub.publish(msg)

        sp = Float64()
        sp.data = 0.30 if self.real_mode else 1.00
        self.spd_pub.publish(sp)

        self._publish_obs(t_rel)

        if t_rel >= 0.30:
            self.target_sent = True
            self.settled = True
            self._publish_target()

        if self.target_sent:
            self.ts.append(t_rel - 0.30)
            self.q_hist.append(list(self.q))

        if t_rel >= self.duration + 0.30:
            self.done = True

    def _cmd_cb(self, msg: Float64MultiArray):
        now = time.monotonic()
        if len(msg.data) == 6:
            if not self.real_mode:
                dq = max(abs(msg.data[i] - self.q[i]) for i in range(6))
                if self.target_sent:
                    self.max_dq = max(self.max_dq, dq)
                    self.dq = [(msg.data[i] - self.q[i]) / 0.01 for i in range(6)]
                    self.q = list(msg.data)
            self.cmd_times.append(now)

    def _rt_cb(self, msg: ServojRtStream):
        now = time.monotonic()
        pos_deg = list(msg.pos)
        if self.real_mode:
            if self.last_rt_pos is not None and self.target_sent:
                ddeg = max(abs(pos_deg[i] - self.last_rt_pos[i]) for i in range(6))
                self.max_rt_ddeg = max(self.max_rt_ddeg, ddeg)
            self.last_rt_pos = pos_deg
            if self.target_sent:
                q_new = [math.radians(v) for v in pos_deg]
                self.dq = [(q_new[i] - self.q[i]) / 0.01 for i in range(6)]
                self.q = q_new
        self.rt_times.append(now)
        self.rt_time_fields.append(float(msg.time))

    def _ee_cb(self, msg: PoseStamped):
        p = msg.pose.position
        self.ee_poses.append((float(p.x), float(p.y), float(p.z)))

    def _mon_cb(self, msg: Float64MultiArray):
        if not self.target_sent or len(msg.data) < 9:
            return
        t_m = time.monotonic() - self.t_start - 0.30
        self.mon_t.append(t_m)
        self.h_min.append(float(msg.data[0]))
        self.hb_min.append(float(msg.data[1]))
        self.beta_eff.append(float(msg.data[2]))
        self.f1.append(float(msg.data[3]))
        self.f2.append(float(msg.data[4]))
        self.a_ratio.append(float(msg.data[5]))
        self.solve_ms.append(float(msg.data[6]))
        self.qp_ms.append(float(msg.data[7]))


def run_single_episode(tag: str, q_init: List[float], target_xyz: Tuple[float, float, float],
                       obs_fn, duration: float, disable_avoidance: bool, use_cbf_filter: bool,
                       real_mode: bool = False) -> Dict:
    cmd = [
        "ros2", "run", "dsr_m0609_nmpc", "m0609_nmpc_node",
        "--ros-args",
        "-p", f"real_robot_mode:={'true' if real_mode else 'false'}",
        "-p", f"disable_avoidance:={'true' if disable_avoidance else 'false'}",
        "-p", f"use_cbf_filter:={'true' if use_cbf_filter else 'false'}",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, preexec_fn=os.setsid)
    # Give node slightly under 0.15s before BenchHarness starts sending
    node = BenchHarness(f"bench_{tag}", q_init, target_xyz, obs_fn, duration, real_mode=real_mode)
    try:
        while not node.done and (time.monotonic() - node.t_start) < (duration + 1.0):
            rclpy.spin_once(node, timeout_sec=0.004)
    finally:
        q_final = list(node.q)
        final_ee = node.ee_poses[-1] if node.ee_poses else (0.0, 0.0, 0.0)
        ee_err = math.sqrt(sum((final_ee[i] - target_xyz[i]) ** 2 for i in range(3)))

        h_arr = np.array(node.h_min) if node.h_min else np.array([1.0])
        s_arr = np.array(node.solve_ms) if node.solve_ms else np.array([0.0])
        q_arr = np.array(node.qp_ms) if node.qp_ms else np.array([0.0])
        tot_ms = s_arr + q_arr

        # Real-mode rate stats (exclude first 0.45s warmup)
        t_cut = node.t_start + 0.45
        times = [t for t in (node.rt_times if real_mode else node.cmd_times) if t >= t_cut]
        hz = (len(times) / (times[-1] - times[0])) if len(times) > 2 else 0.0
        dts_ms = np.diff(times) * 1000.0 if len(times) > 2 else np.array([0.0])

        res = {
            "q_final": q_final,
            "q_hist": node.q_hist,
            "final_ee": final_ee,
            "ee_err_m": ee_err,
            "done": bool(ee_err < 0.05),
            "h_min_m": float(np.min(h_arr)),
            "coll": bool(np.min(h_arr) < 0.0),
            "f1_steps": int(np.sum(np.array(node.f1) > 0.5)) if node.f1 else 0,
            "f2_steps": int(np.sum(np.array(node.f2) > 0.5)) if node.f2 else 0,
            "solve_mean_ms": float(np.mean(s_arr)),
            "qp_mean_ms": float(np.mean(q_arr)),
            "tot_mean_ms": float(np.mean(tot_ms)),
            "tot_p99_ms": float(np.percentile(tot_ms, 99)),
            "max_a_ratio": float(np.max(node.a_ratio)) if node.a_ratio else 0.0,
            "hz": float(hz),
            "dt_mean_ms": float(np.mean(dts_ms)),
            "dt_p99_ms": float(np.percentile(dts_ms, 99)),
            "max_rt_ddeg": float(node.max_rt_ddeg),
            "rt_unique_time": sorted(set(round(x, 4) for x in node.rt_time_fields)),
            "series": {
                "t": node.mon_t,
                "h_mm": [v * 1000.0 for v in node.h_min],
                "beta_eff": node.beta_eff,
                "f1": node.f1,
                "f2": node.f2,
                "a_ratio": node.a_ratio,
            },
        }
        node.destroy_node()
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        try:
            proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.communicate()
        time.sleep(0.12)
    return res


def compute_joint_rmse(q_hist: List[List[float]], q_ref: List[List[float]]) -> float:
    n = min(len(q_hist), len(q_ref))
    if n < 2:
        return 0.0
    a = np.array(q_hist[:n], dtype=float)
    b = np.array(q_ref[:n], dtype=float)
    diff = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return float(np.sqrt(np.mean(diff ** 2)))


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_fig1_boxplot(records: List[Dict], scenarios: List[str], methods: List[str]) -> str:
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    colors = {"None": "#94a3b8", "Baseline": "#f59e0b", "Proposed": "#10b981"}
    positions = []
    data = []
    box_colors = []

    width = 0.24
    for i, sc in enumerate(scenarios):
        base_x = i * 1.15
        for j, m in enumerate(methods):
            vals = [r["h_min_m"] * 1000.0 for r in records if r["scenario"] == sc and r["method"] == m]
            if not vals:
                vals = [0.0]
            positions.append(base_x + (j - 1) * width)
            data.append(vals)
            box_colors.append(colors[m])

    bp = ax.boxplot(data, positions=positions, widths=width * 0.82, patch_artist=True,
                    medianprops={"color": "#0f172a", "linewidth": 1.8},
                    whiskerprops={"color": "#475569"}, capprops={"color": "#475569"},
                    flierprops={"marker": "o", "markersize": 4, "alpha": 0.6})
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.78)
        patch.set_edgecolor("#1e293b")

    ax.axhline(0.0, color="#ef4444", linestyle="--", linewidth=1.6, label="Safety Boundary (h = 0 mm)")
    ax.axhline(10.0, color="#3b82f6", linestyle=":", linewidth=1.2, label="QP Margin (δ = 10 mm)")

    centers = [i * 1.15 for i in range(len(scenarios))]
    labels = [f"{sc}\n({make_scenario_spec(sc, 0)['short']})" for sc in scenarios]
    ax.set_xticks(centers)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Minimum Clearance $h_{min}$ [mm]", fontsize=10, fontweight="bold")
    ax.set_title("Fig. 1: Whole-Body 8-Sphere Minimum Clearance Across Scenarios (S1–S4)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colors[m], edgecolor="#1e293b", alpha=0.8, label=m) for m in methods]
    handles.extend(ax.get_legend_handles_labels()[0][:2])
    ax.legend(handles=handles, loc="upper right", ncol=5, fontsize=8.5, frameon=True)
    return fig_to_b64(fig)


def make_fig2_s2_timeseries(s2_base: Dict, s2_prop: Dict) -> str:
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 6.8), sharex=True)

    tb = np.array(s2_base["series"]["t"])
    hb = np.array(s2_base["series"]["h_mm"])
    tp = np.array(s2_prop["series"]["t"])
    hp = np.array(s2_prop["series"]["h_mm"])

    # (a) Clearance h(t)
    ax = axes[0]
    if len(tb) > 0:
        ax.plot(tb, hb, color="#f59e0b", linewidth=1.8, linestyle="--", label="Baseline (No 100 Hz QP)")
    if len(tp) > 0:
        ax.plot(tp, hp, color="#10b981", linewidth=2.2, label="Proposed (CBF-NMPC + 100 Hz QP)")
    ax.axhline(0.0, color="#ef4444", linestyle="--", linewidth=1.3, label="Collision (h = 0 mm)")
    ax.axhline(10.0, color="#3b82f6", linestyle=":", linewidth=1.1, label="Margin δ = 10 mm")
    ax.set_ylabel("$h(t)$ [mm]", fontsize=9.5, fontweight="bold")
    ax.set_title("Fig. 2: Fast Hand Intrusion (S2, Seed 0) — Clearance, Braking Monitor & Normalized Acceleration", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8, ncol=4)

    # (b) beta_eff vs beta_design & F1/F2 shaded bands
    ax = axes[1]
    be = np.array(s2_prop["series"]["beta_eff"])
    f1 = np.array(s2_prop["series"]["f1"])
    f2 = np.array(s2_prop["series"]["f2"])
    if len(tp) > 0:
        ax.plot(tp, be, color="#2563eb", linewidth=2.0, label="$\\beta_{eff}(t)$ (Proposed)")
        ax.axhline(3.5, color="#dc2626", linestyle="--", linewidth=1.3, label="$\\beta_{design} = 3.5$")
        for idx in range(len(tp) - 1):
            if f2[idx] > 0.5:
                ax.axvspan(tp[idx], tp[idx + 1], color="#ef4444", alpha=0.28)
            elif f1[idx] > 0.5:
                ax.axvspan(tp[idx], tp[idx + 1], color="#f59e0b", alpha=0.22)
    ax.set_ylim(0, max(12.0, float(np.percentile(be, 95)) * 1.15) if len(be) > 0 else 15.0)
    ax.set_ylabel("$\\beta_{eff}(t)$", fontsize=9.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    h1 = plt.Rectangle((0, 0), 1, 1, facecolor="#f59e0b", alpha=0.35, label="Monitor Flag F1")
    h2 = plt.Rectangle((0, 0), 1, 1, facecolor="#ef4444", alpha=0.35, label="Monitor Flag F2")
    hl, ll = ax.get_legend_handles_labels()
    ax.legend(handles=hl + [h1, h2], loc="upper right", fontsize=8, ncol=4)

    # (c) Normalized peak joint acceleration
    ax = axes[2]
    ap = np.array(s2_prop["series"]["a_ratio"])
    ab = np.array(s2_base["series"]["a_ratio"])
    if len(tb) > 0:
        ax.plot(tb, ab, color="#f59e0b", linewidth=1.4, linestyle="--", alpha=0.85, label="Baseline $\\max_k |a_k|/\\bar{a}_k$")
    if len(tp) > 0:
        ax.plot(tp, ap, color="#0f766e", linewidth=1.9, label="Proposed $\\max_k |a_k|/\\bar{a}_k$")
    ax.axhline(1.0, color="#ef4444", linestyle="--", linewidth=1.3, label="Acceleration Limit (1.0)")
    ax.set_ylabel("$\\max |a_k|/\\bar{a}_k$", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Episode Time $t$ [s]", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 1.18)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8, ncol=3)

    fig.tight_layout()
    return fig_to_b64(fig)


def render_html(records: List[Dict], scenarios: List[str], methods: List[str],
                real_res: Dict, fig1_b64: str, fig2_b64: str, total_wall_s: float) -> str:
    # Summarize Table I rows
    rows_html = []
    for sc in scenarios:
        sc_title = make_scenario_spec(sc, 0)["name"]
        for idx, m in enumerate(methods):
            sub = [r for r in records if r["scenario"] == sc and r["method"] == m]
            n = len(sub)
            coll = sum(1 for r in sub if r["coll"])
            done = sum(1 for r in sub if r["done"])
            h_vals = [r["h_min_m"] * 1000.0 for r in sub]
            h_med, h_q25, h_q75 = np.median(h_vals), np.percentile(h_vals, 25), np.percentile(h_vals, 75)
            rmse_med = np.median([r["rmse_rad"] for r in sub])
            f1_tot = sum(r["f1_steps"] for r in sub)
            f2_tot = sum(r["f2_steps"] for r in sub)
            lat_mean = np.mean([r["tot_mean_ms"] for r in sub])
            lat_p99 = np.max([r["tot_p99_ms"] for r in sub])
            badge_cls = "badge-none" if m == "None" else ("badge-base" if m == "Baseline" else "badge-prop")
            coll_cls = "cell-bad" if coll > 0 else "cell-ok"
            sc_cell = f'<td rowspan="{len(methods)}" class="sc-col">{sc_title}</td>' if idx == 0 else ""
            rows_html.append(
                f"<tr>{sc_cell}"
                f'<td><span class="badge {badge_cls}">{m}</span></td>'
                f'<td class="{coll_cls}">{coll}/{n}</td>'
                f'<td>{done}/{n}</td>'
                f'<td><b>{h_med:.1f}</b> <span class="muted">[{h_q25:.1f}, {h_q75:.1f}]</span></td>'
                f'<td>{rmse_med:.3f}</td>'
                f'<td>{f1_tot} / {f2_tot}</td>'
                f'<td>{lat_mean:.2f} / <b>{lat_p99:.2f}</b></td></tr>'
            )

    prop_all = [r for r in records if r["method"] == "Proposed"]
    base_all = [r for r in records if r["method"] == "Baseline"]
    none_all = [r for r in records if r["method"] == "None"]

    prop_coll = sum(1 for r in prop_all if r["coll"])
    base_coll = sum(1 for r in base_all if r["coll"])
    none_coll = sum(1 for r in none_all if r["coll"])
    prop_done = sum(1 for r in prop_all if r["done"])
    prop_h_med = float(np.median([r["h_min_m"] * 1000.0 for r in prop_all])) if prop_all else 0.0
    prop_lat_mean = float(np.mean([r["tot_mean_ms"] for r in prop_all])) if prop_all else 0.0
    prop_lat_p99 = float(np.max([r["tot_p99_ms"] for r in prop_all])) if prop_all else 0.0

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>Doosan M0609 2nd-Order CBF-NMPC & 100 Hz QP Benchmark Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  .hero {{ background: linear-gradient(135deg, #0f172a, #1e293b); color: #f8fafc; padding: 24px 28px; border-radius: 14px; margin-bottom: 20px; box-shadow: 0 8px 24px rgba(15,23,42,0.12); }}
  .hero h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  .hero p {{ margin: 0; color: #cbd5e1; font-size: 13.5px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px; }}
  .kpi {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px 16px; box-shadow: 0 2px 6px rgba(15,23,42,0.04); }}
  .kpi .lbl {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.4px; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin: 4px 0; color: #0f172a; }}
  .kpi .sub {{ font-size: 12px; color: #475569; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px 20px; margin-bottom: 20px; box-shadow: 0 2px 6px rgba(15,23,42,0.04); }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 16px; color: #0f172a; border-bottom: 1px solid #f1f5f9; padding-bottom: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: center; }}
  th {{ background: #f1f5f9; color: #334155; font-weight: 600; }}
  .sc-col {{ text-align: left; font-weight: 600; background: #fafafa; vertical-align: middle; }}
  .muted {{ color: #64748b; font-size: 11.5px; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-weight: 600; font-size: 11.5px; }}
  .badge-none {{ background: #e2e8f0; color: #334155; }}
  .badge-base {{ background: #fef3c7; color: #92400e; }}
  .badge-prop {{ background: #d1fae5; color: #065f46; }}
  .cell-ok {{ color: #059669; font-weight: 700; }}
  .cell-bad {{ color: #dc2626; font-weight: 700; background: #fef2f2; }}
  .fig {{ text-align: center; }}
  .fig img {{ max-width: 100%; border-radius: 8px; border: 1px solid #e2e8f0; }}
  .arch-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; font-size: 13px; line-height: 1.5; }}
  .arch-item {{ background: #f8fafc; border-left: 3px solid #10b981; padding: 10px 12px; border-radius: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>Doosan M0609 — 2nd-Order CBF-NMPC & 100 Hz Safety Filter QP Benchmark</h1>
    <p>Closed-loop ROS 2 evaluation ({len(records)} episodes across S1–S4 + Real-mode 100 Hz verification) &bull; Generated {now_str} &bull; Total runtime: {total_wall_s:.1f}s</p>
  </div>

  <div class="kpis">
    <div class="kpi">
      <div class="lbl">Proposed Collision Rate</div>
      <div class="val" style="color:{'#059669' if prop_coll==0 else '#dc2626'};">{prop_coll}/{len(prop_all)}</div>
      <div class="sub">Baseline: {base_coll}/{len(base_all)} &bull; None: {none_coll}/{len(none_all)}</div>
    </div>
    <div class="kpi">
      <div class="lbl">Target Completion (Done)</div>
      <div class="val">{prop_done}/{len(prop_all)}</div>
      <div class="sub">EE final error &lt; 5.0 cm</div>
    </div>
    <div class="kpi">
      <div class="lbl">Proposed Median <i>h</i><sub>min</sub></div>
      <div class="val">{prop_h_med:.1f} mm</div>
      <div class="sub">All 8 robot spheres vs all obstacles</div>
    </div>
    <div class="kpi">
      <div class="lbl">100 Hz Cycle Budget (&le;10 ms)</div>
      <div class="val">{prop_lat_mean:.2f} / {prop_lat_p99:.2f} ms</div>
      <div class="sub">Mean / p99 (acados + Dykstra QP)</div>
    </div>
  </div>

  <div class="card">
    <h2>Table I — Quantitative Comparison Across Scenarios (Median [Q25, Q75])</h2>
    <table>
      <thead>
        <tr>
          <th>Scenario</th><th>Method</th><th>Coll.</th><th>Done</th>
          <th><i>h</i><sub>min</sub> [mm]</th><th>RMSE [rad]</th><th>Flags (F1 / F2)</th><th>Solve+QP [ms] (Mean/p99)</th>
        </tr>
      </thead>
      <tbody>{"".join(rows_html)}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Fig. 1 — Whole-Body Clearance Distribution Across Scenarios S1–S4</h2>
    <div class="fig"><img src="data:image/png;base64,{fig1_b64}" alt="Fig 1"/></div>
  </div>

  <div class="card">
    <h2>Fig. 2 — Representative Fast Hand Intrusion Episode (S2, Seed 0)</h2>
    <div class="fig"><img src="data:image/png;base64,{fig2_b64}" alt="Fig 2"/></div>
  </div>

  <div class="card">
    <h2>Real Robot Mode 100 Hz Verification (<code>real_robot_mode:=true</code>, <code>speed_scale=0.30</code>)</h2>
    <table>
      <thead>
        <tr><th>Stream Rate [Hz]</th><th>Cycle dt Mean / p99 [ms]</th><th><code>servoj_rt.time</code></th><th>Max |&Delta;deg|/step</th><th>Min Clearance <i>h</i><sub>min</sub> [mm]</th><th>Final EE Err [cm]</th></tr>
      </thead>
      <tbody>
        <tr>
          <td><b>{real_res['hz']:.2f} Hz</b></td>
          <td>{real_res['dt_mean_ms']:.2f} / {real_res['dt_p99_ms']:.2f} ms</td>
          <td><code>{real_res['rt_unique_time']}</code></td>
          <td>{real_res['max_rt_ddeg']:.4f}&deg;</td>
          <td class="{'cell-ok' if real_res['h_min_m'] >= 0 else 'cell-bad'}">{real_res['h_min_m']*1000.0:.1f} mm</td>
          <td>{real_res['ee_err_m']*100.0:.2f} cm</td>
        </tr>
      </tbody>
    </table>
  </div>

  <div class="card">
    <h2>Implemented Architecture Upgrades (IEEE TCST Reference)</h2>
    <div class="arch-grid">
      <div class="arch-item"><b>1. 2nd-Order Double Integrator:</b> State <i>x</i> = [<i>q</i>, <i>dq</i>] &isin; &Ropf;<sup>12</sup>, control <i>u</i> = [<i>a</i>, &omega;] &isin; &Ropf;<sup>7</sup> with box acceleration limits |<i>a<sub>k</sub></i>| &le; <i>a&#772;<sub>k</sub></i>.</div>
      <div class="arch-item"><b>2. Braking-Distance CBF (<i>h<sub>b</sub></i>):</b> Accounts for approaching speed <i>h&#775;</i> and relaxation variable &omega;<sub><i>k</i></sub> inside <code>acados</code> across 8 whole-body spheres.</div>
      <div class="arch-item"><b>3. 100 Hz Slack-Free QP Filter (Corollary 2):</b> Projects NMPC acceleration onto exact Lemma-3 filtered active halfspaces across all obstacles simultaneously with &mu;<sub>&Delta;</sub> margin (Proposition 1).</div>
      <div class="arch-item"><b>4. Runtime Braking Monitor:</b> Evaluates &beta;<sub>eff</sub>(<i>t</i>) online; raises flags <code>F1/F2</code> and auto-scales speed when braking margin drops.</div>
    </div>
  </div>
</div>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run a fast 1-seed subset for validation")
    args = parser.parse_args()

    os.makedirs("/home/minhduc/ros2_ws/src/dsr_m0609_nmpc/docs", exist_ok=True)
    out_html = "/home/minhduc/ros2_ws/src/dsr_m0609_nmpc/docs/nmpc_benchmark_report.html"
    out_json = "/home/minhduc/ros2_ws/src/dsr_m0609_nmpc/docs/nmpc_benchmark_results.json"

    rclpy.init()
    t_all = time.monotonic()

    print("=== Step 0: Calibrating clean start posture q_pick at [-0.45, -0.25, 0.14] ===")
    calib = run_single_episode(
        "calib", HOME_Q, PICK_TARGET, lambda t: [], 2.0,
        disable_avoidance=True, use_cbf_filter=False, real_mode=False
    )
    q_pick = calib["q_final"]
    print(f"Calibrated q_pick EE={[round(v,4) for v in calib['final_ee']]} (err={calib['ee_err_m']*100:.2f} cm)")

    scenarios = ["S1", "S2", "S3", "S4"]
    methods = ["None", "Baseline", "Proposed"]
    seeds = [0] if args.quick else [0, 1, 2, 3, 4]

    records: List[Dict] = []
    ref_q_cache: Dict[Tuple[str, int], List[List[float]]] = {}

    for sc in scenarios:
        for seed in seeds:
            spec = make_scenario_spec(sc, seed)
            for m in methods:
                dis_av = (m == "None")
                use_qp = (m == "Proposed")
                tag = f"{sc}_s{seed}_{m}"
                print(f"Running {tag} ...", end=" ", flush=True)
                res = run_single_episode(
                    tag, q_pick, spec["target"], spec["obstacles"], spec["duration"],
                    disable_avoidance=dis_av, use_cbf_filter=use_qp, real_mode=False
                )
                if m == "None":
                    ref_q_cache[(sc, seed)] = res["q_hist"]
                    rmse_rad = 0.0
                else:
                    rmse_rad = compute_joint_rmse(res["q_hist"], ref_q_cache.get((sc, seed), res["q_hist"]))

                rec = {
                    "scenario": sc,
                    "seed": seed,
                    "method": m,
                    "h_min_m": res["h_min_m"],
                    "coll": res["coll"],
                    "done": res["done"],
                    "ee_err_m": res["ee_err_m"],
                    "rmse_rad": rmse_rad,
                    "f1_steps": res["f1_steps"],
                    "f2_steps": res["f2_steps"],
                    "tot_mean_ms": res["tot_mean_ms"],
                    "tot_p99_ms": res["tot_p99_ms"],
                    "solve_mean_ms": res["solve_mean_ms"],
                    "qp_mean_ms": res["qp_mean_ms"],
                    "series": res["series"] if (sc == "S2" and seed == 0) else None,
                }
                records.append(rec)
                print(f"h_min={res['h_min_m']*1000:.1f}mm coll={res['coll']} done={res['done']} "
                      f"F1/F2={res['f1_steps']}/{res['f2_steps']} p99={res['tot_p99_ms']:.2f}ms")

    print("=== Running Real-Mode 100 Hz Verification ===")
    real_res = run_single_episode(
        "real_verify", q_pick, (-0.45, 0.08, 0.16), lambda t: [(-0.45, -0.06, 0.18, 0.048, 0.0, 0.0, 0.0)],
        4.5, disable_avoidance=False, use_cbf_filter=True, real_mode=True
    )
    print(f"Real 100Hz: rate={real_res['hz']:.2f}Hz dt_mean={real_res['dt_mean_ms']:.2f}ms "
          f"h_min={real_res['h_min_m']*1000:.1f}mm rt.time={real_res['rt_unique_time']}")

    rclpy.shutdown()

    s2_base = next(r for r in records if r["scenario"] == "S2" and r["seed"] == 0 and r["method"] == "Baseline")
    s2_prop = next(r for r in records if r["scenario"] == "S2" and r["seed"] == 0 and r["method"] == "Proposed")
    fig1_b64 = make_fig1_boxplot(records, scenarios, methods)
    fig2_b64 = make_fig2_s2_timeseries(s2_base, s2_prop)
    total_wall = time.monotonic() - t_all

    html = render_html(records, scenarios, methods, real_res, fig1_b64, fig2_b64, total_wall)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)

    compact_records = [{k: v for k, v in r.items() if k != "series"} for r in records]
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"records": compact_records, "real": {k: v for k, v in real_res.items() if k not in ("q_hist", "series", "q_final")}}, f, indent=2)

    print(f"\nSaved HTML report: {out_html}")
    print(f"Saved JSON summary: {out_json}")
    print(f"Total benchmark duration: {total_wall:.1f}s")


if __name__ == "__main__":
    main()
