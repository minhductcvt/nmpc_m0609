# Real-Time 100 Hz CBF-NMPC & RGB-D Vision Pick-and-Place for Doosan M0609

Real-time whole-body collision-free **2nd-Order CBF-NMPC (100 Hz)**, **6-DOF QP Safety Filter**, custom **YOLO11s-Seg RGB-D perception**, and **4-bar Robotiq 2F-85 gripper synchronization** for a **Doosan M0609** 6-DOF collaborative robot — running seamlessly across **Gazebo Harmonic** simulation and real hardware (**ROS 2 Jazzy + Intel RealSense D435i**).

---

## Key Technical Highlights

1. **100 Hz C++ 2nd-Order CBF-NMPC (`acados` RTI) + 6-DOF QP Safety Filter** ([`src/m0609_nmpc_node.cpp`](src/m0609_nmpc_node.cpp), [`scripts/generate_kinematic_nmpc.py`](scripts/generate_kinematic_nmpc.py))
   - Formulates joint-space double-integrator dynamics ($q, \dot{q}, a = \ddot{q}$) directly inside `acados` with hard joint acceleration limits and **Braking-Distance Control Barrier Functions ($h_b$)** for whole-body **6-sphere** collision avoidance against multiple static/dynamic obstacles and human hands.
   - Couples the 100 Hz NMPC planner with a fast **6-variable QP Safety Filter** ($\approx 0.007\text{ ms}$), online braking-capacity runtime monitor (`F1/F2`), straight-line Cartesian reference tracking, and direct 100 Hz `servoj_rt_stream` control for the real Doosan M0609.

2. **YOLO11s-Seg RGB-D Perception & Occlusion-Aware Tracking** ([`scripts/dsr_vision_node.py`](scripts/dsr_vision_node.py))
   - Custom-trained **YOLO11s-Seg** (`models/m0609_seg_v3.pt`, 10 classes: 6 workpieces, 2 obstacle types, human hand, and robot arm) achieving **5.8 ms/frame (~171 FPS)** on an RTX 4050 Laptop GPU.
   - 3D depth deprojection (`base_link` frame) via direct `pyrealsense2` capture (Real mode) or Gazebo ground-truth pose bridge (Sim mode), paired with robot-mask occlusion guards, remembered occluded static obstacles, and damped velocity prediction for human hands.

3. **Physics-Faithful Robotiq 2F-85 4-Bar Linkage Sync in Gazebo** ([`src/m0609_nmpc_node.cpp`](src/m0609_nmpc_node.cpp), [`model/m0609_gz_robotiq.urdf`](model/m0609_gz_robotiq.urdf))
   - Enforces closed-loop **4-bar parallelogram kinematics** (`updateSimGripper4Bar100Hz`) at 100 Hz so both fingertip pads stay strictly parallel under contact load (`splay <= 0.014 rad`), preventing outward tip splay and achieving clean physical pick-lift-release of 60 mm cylinders (`+14.71 cm` lift hold) and cubes (`+15.89 cm` lift hold) with zero drops.

4. **Unified 3-Tab Control Studio & 7-Stage VGR Pick-and-Place FSM** ([`scripts/dsr_teach_pendant_gui.py`](scripts/dsr_teach_pendant_gui.py))
   - PyQt5 operator interface featuring live camera overlay, real-time 2D whole-body safety radar, a **3x2 multi-class sorting tray** (`orange_cube`, `green_box`, `black_box`, `orange_cyl`, `green_cyl`, `black_cyl`), manual placement confirmation, and dual-knuckle symmetry + tip-splay verification (`GRASP_VERIFY`).

---

## System Architecture

```mermaid
flowchart LR
  Cam["Intel RealSense D435i / Gazebo Sim"] -->|"RGB-D / Pose_V"| Vision["dsr_vision_node.py<br/>YOLO11s-Seg + 3D Tracking"]
  Vision -->|"/vision/status, /nmpc/obstacles_array"| GUI["dsr_teach_pendant_gui.py<br/>3-Tab Control Studio + 7-Stage VGR FSM"]
  Vision -->|"/nmpc/obstacles_array (vx, vy, r, z_top)"| NMPC["m0609_nmpc_node.cpp (100 Hz)<br/>acados 2nd-Order CBF-NMPC + QP Filter + 4-Bar Gripper Sync"]
  GUI -->|"/nmpc/target_ee_pose, /gripper/target_width_mm"| NMPC
  NMPC -->|"/dsr_position_controller/commands & /gripper_position_controller/commands"| Sim["Gazebo Harmonic + gz_ros2_control"]
  NMPC -->|"/dsr01/servoj_rt_stream (100 Hz)"| Real["Real Doosan M0609 + Modbus 2F-85"]
```

---

## Quantitative Benchmark Results

All scenarios were evaluated against an unprotected nominal controller (`None`) and a 1st-order `Baseline` using [`scripts/benchmark_nmpc_report.py`](scripts/benchmark_nmpc_report.py) ([JSON summary](docs/nmpc_benchmark_results.json) | [Interactive HTML Report](docs/nmpc_benchmark_report.html)):

| Scenario | Method | Collision | Min Clearance ($h_{\min}$) | Goal Reached | Mean / p99 Cycle Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **S1 — Static Obstacle** | `None` | Yes | `-83.7 mm` | Yes | `4.10 ms` / `5.10 ms` |
| | `Baseline` | No | `26.9 mm` | Yes | `4.29 ms` / `8.97 ms` |
| | **`Proposed`** | **No** | **`26.0 mm`** | **Yes** | **`4.29 ms` / `5.64 ms`** |
| **S2 — Dynamic Crossing** | `None` | Yes | `-79.9 mm` | Yes | `3.92 ms` / `4.30 ms` |
| | `Baseline` | No | `19.1 mm` | Yes | `4.11 ms` / `5.37 ms` |
| | **`Proposed`** | **No** | **`26.4 mm`** | **Yes** | **`4.25 ms` / `8.83 ms`** |
| **S3 — High-Speed Dynamic** | `None` | Yes | `-58.4 mm` | Yes | `4.06 ms` / `6.93 ms` |
| | `Baseline` | Yes | `-4.3 mm` | Yes | `4.18 ms` / `7.14 ms` |
| | **`Proposed`** | **No** | **`8.8 mm`** | **Yes** | **`4.53 ms` / `9.30 ms`** |
| **S4 — Multi-Obstacle + Hand** | `None` | Yes | `-61.8 mm` | Yes | `4.17 ms` / `4.43 ms` |
| | `Baseline` | No | `10.4 mm` | Yes | `4.05 ms` / `5.63 ms` |
| | **`Proposed`** | **No** | **`13.5 mm`** | **Yes** | **`4.27 ms` / `7.60 ms`** |

- **100 Hz Real-Robot Loop Verification:** `100.22 Hz` closed-loop rate, `dt_mean = 10.00 ms` (`dt_p99 = 10.98 ms`), `h_min = 18.6 mm`, `coll = False`, mean solver time `4.53 ms`, QP filter `0.007 ms` (`p99 = 5.20 ms < 10 ms` budget).
- **Live Gazebo Physical Grasp Verification (60 mm Workpieces):**
  - Green Cylinder: `width = 56.8 mm`, `splay = 0.0140 rad`, `+14.71 cm` lift & 2.0 s hold (`0` drops).
  - Orange Cube: `width = 56.8 mm`, `splay = 0.0139 rad`, `+15.89 cm` lift & 2.0 s hold (`0` drops).

---

## Repository Structure

```text
dsr_m0609_nmpc/
├── src/m0609_nmpc_node.cpp              # 100 Hz C++ 2nd-Order CBF-NMPC, QP Safety Filter & 4-bar gripper sync
├── scripts/
│   ├── generate_kinematic_nmpc.py       # acados OCP & CasADi symbolic kinematics/CBF generator
│   ├── dsr_vision_node.py               # YOLO11s-Seg + RealSense D435i / Gazebo Sim perception node
│   ├── dsr_teach_pendant_gui.py         # 3-Tab PyQt5 Control Studio & 7-stage VGR pick-and-place FSM
│   ├── dynamic_obstacle_node.py         # Gazebo Harmonic moving obstacle & human-hand scenarios
│   ├── benchmark_nmpc_report.py         # Automated S1-S4 safety & 100 Hz real-time benchmark suite
│   ├── calibrate_camera_4pts.py         # 4-point D435i-to-base extrinsics calibration tool
│   ├── capture_realsense_dataset.py     # RealSense D435i dataset capture GUI
│   ├── extract_dataset_frames.py        # Video frame extractor for dataset curation
│   ├── pick_and_place_mission.py        # Standalone scripted pick-and-place mission client
│   └── train_yolo_v3.py                 # YOLO11s-Seg training entry point
├── c_generated_solver_kinematic/        # Pre-generated acados C solver for zero-codegen builds
├── launch/                              # gazebo_pick_and_place, real_vision, nmpc, teach_pendant launches
├── config/                              # Controller parameters & calibrated D435i extrinsics
├── model/                               # Doosan M0609 + SVM + Robotiq 2F-85 URDFs
├── worlds/                              # Gazebo Harmonic SDF worlds (static rail & dynamic obstacle)
├── models/m0609_seg_v3.pt               # Trained YOLO11s-Seg weights (10 classes)
└── docs/                                # Benchmark HTML/JSON reports, calibration & real-robot notes
```

---

## Quick Start

### 1. Automated Setup (Ubuntu 24.04 + ROS 2 Jazzy)
```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone https://github.com/minhductcvt/nmpc_m0609.git dsr_m0609_nmpc
cd dsr_m0609_nmpc
chmod +x setup_environment.sh
./setup_environment.sh
```

### 2. Launch Unified Control Studio (Recommended)
```bash
cd ~/ros2_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch dsr_m0609_nmpc teach_pendant.launch.py
```
From the **Control Studio** window, select **`Sim Gazebo`** or **`Real Bàn Thật`** and click **`Bật Tất Cả`** to start Gazebo / Real robot links, the 100 Hz CBF-NMPC solver, and the Vision node together.

### 3. Modular Launches & Benchmark
```bash
# Gazebo Harmonic simulation cell (static rail or dynamic obstacle world)
ros2 launch dsr_m0609_nmpc gazebo_pick_and_place.launch.py

# Real D435i USB 3.2 direct capture + calibrated extrinsics + YOLO11s-Seg
ros2 launch dsr_m0609_nmpc real_vision.launch.py use_real_extrinsics:=true

# Reproduce S1-S4 safety & 100 Hz timing benchmark (generates docs/nmpc_benchmark_report.html)
python3 src/dsr_m0609_nmpc/scripts/benchmark_nmpc_report.py --quick
```

---

## Documentation
- [NMPC Benchmark Report (HTML)](docs/nmpc_benchmark_report.html)
- [Camera Calibration Notes](docs/CAMERA_CALIBRATION_NOTES.md)
- [Real Robot Connection Notes](docs/REAL_ROBOT_CONNECTION_NOTES.md)
- [Offline Cell Layout Blueprint](docs/cell_layout_blueprint.html)

---

## References & Acknowledgments

### Academic References
1. **Braking-Distance CBF, Slack-Free Acceleration Safety Filter & Runtime Monitor:**  
   *Slack-Free Safety Filtering for Torque-Controlled Collaborative Robots* (IEEE Transactions on Control Systems Technology — anonymized double-blind review manuscript, 2026/2027). Source basis for the braking-distance barrier $h_b$, Corollary 2 acceleration-level slack-free QP safety filter, Lemma 3 exact collision-pair redundancy filtering, Proposition 1 sampling/delay margin $\mu_\Delta$, and online braking-capacity runtime monitor (`F1/F2`). *(Update author names and DOI upon formal publication.)*
2. **NMPC Architecture & Safe Manipulation:**  
   T. Oelerich, G. Ebmer, C. Hartl-Nesic, and A. Kugi, *"SafeFlowMPC: Predictive and Safe Trajectory Planning for Robot Manipulators with Learning-based Policies,"* arXiv:2602.12794v2 [cs.RO], Feb. 2026. Code: [TU-Wien-ACIN-CDS/SafeFlowMPC](https://github.com/TU-Wien-ACIN-CDS/SafeFlowMPC).
3. **Control Barrier Functions:**  
   A. D. Ames, S. Coogan, M. Egerstedt, G. Notomista, K. Sreenath, and P. Tabuada, *"Control Barrier Functions: Theory and Applications,"* European Control Conference (ECC), 2019.
4. **Embedded Optimal Control (`acados` & `CasADi`):**  
   - R. Verschueren et al., *"acados — a modular open-source framework for fast embedded optimal control,"* *Mathematical Programming Computation*, vol. 14, pp. 147–183, 2022.
   - J. A. E. Andersson, J. Gillis, G. Horn, J. B. Rawlings, and M. Diehl, *"CasADi: a software framework for nonlinear optimization and optimal control,"* *Mathematical Programming Computation*, vol. 11, pp. 1–36, 2019.
5. **Collaborative Robot Safety Standard:**  
   ISO/TS 15066:2016, *Robots and robotic devices — Collaborative robots* (Speed and Separation Monitoring — SSM).

### Open-Source Frameworks, Hardware SDKs & Assets
- **Doosan Robotics** (`doosan-robot2`, BSD-3-Clause): Doosan M0609 URDF/meshes (`dsr_description2`) and real-time `servoj_rt_stream` ROS 2 interface.
- **Robotiq** (`ros-industrial/robotiq`, `PickNikRobotics/ros2_robotiq_gripper`, BSD-3-Clause): Robotiq 2F-85 4-bar parallel linkage specifications, meshes, and mechanical stroke parameters.
- **Ultralytics** (`YOLO11`, AGPL-3.0): Instance segmentation model architecture used to train custom weights (`models/m0609_seg_v3.pt`).
- **X-AnyLabeling & Meta AI SAM 2**: [CVHub520/X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling) paired with SAM 2 (N. Ravi et al., 2024) for offline dataset annotation.
- **Intel RealSense** (`librealsense` / `pyrealsense2` / `realsense-ros`, Apache-2.0): RealSense D435i RGB-D streaming and color-depth alignment.
- **Open Robotics** (`ROS 2 Jazzy`, `Gazebo Harmonic`, `ros_gz`, `gz_ros2_control`, Apache-2.0): Simulation, middleware, and controller infrastructure.

