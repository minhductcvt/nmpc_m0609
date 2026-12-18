#include <memory>
#include <chrono>
#include <vector>
#include <array>
#include <cmath>
#include <algorithm>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/bool.hpp>
#include <dsr_msgs2/msg/servoj_rt_stream.hpp>

// acados solver header
#include "acados_solver_ocp_m0609_kinematic_nmpc_41c0c9b9.h"
#include "m0609_kinematic_nmpc_cost.h"

using namespace std::chrono_literals;

struct NmpcObstacleItem
{
  double x{0.0};
  double y{0.0};
  double z_top{0.25};
  double radius{0.05};
  bool is_hand{false};
  double vx{0.0};
  double vy{0.0};
};

class M0609NmpcNode : public rclcpp::Node
{
public:
  M0609NmpcNode()
  : Node("m0609_nmpc_node"),
    current_q_{0.0, 0.0, 1.5708, 0.0, 1.5708, 0.0},
    current_dq_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    ref_ee_pos_{0.368, 0.006, 0.236}, // initial target matches orthogonal HOME_SAFE pose with SVM (+25.6mm)
    target_joint_pos_{0.0, 0.0, 1.5708, 0.0, 1.5708, 0.0},
    desired_j6_{0.0},
    obs_pos_{0.50, 0.0, 0.13},       // matches Gazebo yellow obstacle pillar on rail
    obs_vel_{0.0, 0.0},
    obs_radius_{0.05},              // 5 cm actual pillar radius (10 cm diameter)
    obs_z_top_{0.26},               // 26 cm actual pillar top height (25-30 cm)
    has_joint_state_(false),
    has_target_joint_(false),
    need_warmstart_reset_(true),
    last_obs_vel_time_(this->now()),
    has_multi_obs_(false),
    last_multi_obs_time_(this->now()),
    pick_phase_mode_(0),
    last_pick_phase_time_(this->now()),
    last_joint_state_time_(this->now()),
    real_robot_mode_(false),
    estop_halt_(false),
    has_real_cmd_(false),
    has_smoothed_ref_(false),
    speed_scale_(0.10),
    u_smooth_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    smoothed_ref_{0.0, 0.0, 0.0},
    interp_ready_(false),
    interp_q_prev_{0.0, 0.0, 1.5708, 0.0, 1.5708, 0.0},
    interp_q_next_{0.0, 0.0, 1.5708, 0.0, 1.5708, 0.0},
    interp_t0_(this->now()),
    cmd_dq_{0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
    use_cbf_filter_(true),
    disable_avoidance_(false)
  {
    this->declare_parameter<bool>("real_robot_mode", false);
    this->declare_parameter<bool>("use_cbf_filter", true);
    this->declare_parameter<bool>("disable_avoidance", false);
    this->declare_parameter<bool>("enable_torque_guard", false);
    this->declare_parameter<double>("torque_spike_thresh_nm", 18.0);
    real_robot_mode_ = this->get_parameter("real_robot_mode").as_bool();
    use_cbf_filter_ = this->get_parameter("use_cbf_filter").as_bool();
    disable_avoidance_ = this->get_parameter("disable_avoidance").as_bool();
    enable_torque_guard_ = this->get_parameter("enable_torque_guard").as_bool();
    torque_spike_thresh_nm_ = std::max(2.0, this->get_parameter("torque_spike_thresh_nm").as_double());
    speed_scale_ = real_robot_mode_ ? 0.10 : 0.80;
    RCLCPP_INFO(
      this->get_logger(),
      "Initializing Doosan M0609 C++ 2nd-Order CBF-NMPC Node (real=%s, cbf_filter=%s, disable_avoid=%s, torque_guard=%s[%.1fNm])...",
      real_robot_mode_ ? "TRUE" : "FALSE",
      use_cbf_filter_ ? "TRUE" : "FALSE",
      disable_avoidance_ ? "TRUE" : "FALSE",
      enable_torque_guard_ ? "TRUE" : "FALSE",
      torque_spike_thresh_nm_
    );

    // 1. Initialize acados solver capsule
    capsule_ = ocp_m0609_kinematic_nmpc_41c0c9b9_acados_create_capsule();
    int status = ocp_m0609_kinematic_nmpc_41c0c9b9_acados_create(capsule_);
    if (status != 0) {
      RCLCPP_ERROR(this->get_logger(), "Failed to create acados OCP solver, status: %d", status);
    } else {
      RCLCPP_INFO(this->get_logger(), "acados RTI NMPC Solver created successfully!");
    }

    // 2. Subscribers
    if (real_robot_mode_) {
      joint_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        "/dsr01/joint_states", 10,
        std::bind(&M0609NmpcNode::jointStateCallback, this, std::placeholders::_1)
      );
    } else {
      joint_state_sub_fallback_ = this->create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", 10,
        std::bind(&M0609NmpcNode::jointStateCallback, this, std::placeholders::_1)
      );
    }

    // Sub End-Effector target pose (with Workspace Reachability Clamp)
    target_pose_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
      "/nmpc/target_ee_pose", 10,
      [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
        if (has_target_joint_) {
          need_warmstart_reset_ = true;
        }
        has_target_joint_ = false; // switch to Cartesian NMPC mode
        has_real_cmd_ = true;
        double tx = msg->pose.position.x;
        double ty = msg->pose.position.y;
        double tz = std::clamp(msg->pose.position.z, -0.022, 0.65);
        double r_xy = std::hypot(tx, ty);
        if (r_xy < 0.18 && r_xy > 1e-5) {
          tx *= (0.18 / r_xy);
          ty *= (0.18 / r_xy);
        } else if (r_xy > 0.82) {
          tx *= (0.82 / r_xy);
          ty *= (0.82 / r_xy);
        } else if (r_xy <= 1e-5) {
          tx = -0.35;
          ty = 0.0;
        }
        ref_ee_pos_[0] = tx;
        ref_ee_pos_[1] = ty;
        ref_ee_pos_[2] = tz;
        // If orientation is provided (e.g., yaw for gripper orientation)
        double qz = msg->pose.orientation.z;
        double qw = msg->pose.orientation.w;
        if (std::abs(qz) > 1e-3 || std::abs(qw - 1.0) > 1e-3) {
          desired_j6_ = 2.0 * std::atan2(qz, qw);
        }
        RCLCPP_INFO_THROTTLE(
          this->get_logger(), *this->get_clock(), 1000,
          "New EE Target: [%.3f, %.3f, %.3f] | J6: %.2f",
          ref_ee_pos_[0], ref_ee_pos_[1], ref_ee_pos_[2], desired_j6_
        );
      }
    );

    // Sub Explicit J6 orientation target (rad) for Cartesian NMPC rotation without losing mode
    target_j6_sub_ = this->create_subscription<std_msgs::msg::Float64>(
      "/nmpc/target_j6", 10,
      [this](const std_msgs::msg::Float64::SharedPtr msg) {
        desired_j6_ = msg->data;
      }
    );

    // Sub Target joint pose (for MoveJ / HOME / Jogging)
    target_joint_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
      "/nmpc/target_joint_pose", 10,
      [this](const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        if (msg->data.size() == 6) {
          target_joint_pos_ = msg->data;
          if (has_joint_state_) {
            auto best_equiv_in_limits = [](double angle, double ref, double lim_rad) {
              double best = angle;
              double best_err = std::abs(angle - ref);
              for (int k = -2; k <= 2; ++k) {
                double cand = angle + k * 2.0 * M_PI;
                if (cand >= -lim_rad && cand <= lim_rad) {
                  double err = std::abs(cand - ref);
                  if (err < best_err) {
                    best = cand;
                    best_err = err;
                  }
                }
              }
              return best;
            };
            const std::vector<double>& ref_q = (real_robot_mode_ && interp_ready_) ? interp_q_next_ : current_q_;
            target_joint_pos_[0] = best_equiv_in_limits(target_joint_pos_[0], ref_q[0], 6.05);
            target_joint_pos_[3] = best_equiv_in_limits(target_joint_pos_[3], ref_q[3], 6.05);
            target_joint_pos_[5] = best_equiv_in_limits(target_joint_pos_[5], ref_q[5], 6.05);
          }
          desired_j6_ = target_joint_pos_[5]; // Remember the user's commanded J6 gripper orientation!
          has_target_joint_ = true;
          has_real_cmd_ = true;
          RCLCPP_INFO_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "New Target Joint Pose: [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]",
            target_joint_pos_[0], target_joint_pos_[1], target_joint_pos_[2],
            target_joint_pos_[3], target_joint_pos_[4], target_joint_pos_[5]
          );
        }
      }
    );

    // Sub Obstacle position (legacy PointStamped)
    obstacle_sub_ = this->create_subscription<geometry_msgs::msg::PointStamped>(
      "/nmpc/obstacle", 10,
      [this](const geometry_msgs::msg::PointStamped::SharedPtr msg) {
        obs_pos_[0] = msg->point.x;
        obs_pos_[1] = msg->point.y;
        obs_pos_[2] = msg->point.z;
        RCLCPP_INFO_THROTTLE(
          this->get_logger(), *this->get_clock(), 5000,
          "New Obstacle: [%.3f, %.3f, %.3f]",
          obs_pos_[0], obs_pos_[1], obs_pos_[2]
        );
      }
    );

    // Sub Full Obstacle Geometry from Vision/GUI/DynamicNode: [x, y, z_top, radius, (opt) vx, vy]
    obstacle_info_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
      "/nmpc/obstacle_info", 10,
      [this](const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        if (msg->data.size() >= 4) {
          obs_pos_[0] = msg->data[0];
          obs_pos_[1] = msg->data[1];
          obs_z_top_ = std::clamp(msg->data[2], 0.08, 0.65);
          obs_pos_[2] = obs_z_top_ * 0.5;
          obs_radius_ = std::clamp(msg->data[3], 0.02, 0.25);
          if (msg->data.size() >= 6) {
            double raw_vx = std::clamp(msg->data[4], -0.6, 0.6);
            double raw_vy = std::clamp(msg->data[5], -0.6, 0.6);
            double age_v = (this->now() - last_obs_vel_time_).seconds();
            if (age_v < 0.35) {
              obs_vel_[0] = 0.35 * raw_vx + 0.65 * obs_vel_[0];
              obs_vel_[1] = 0.35 * raw_vy + 0.65 * obs_vel_[1];
            } else {
              obs_vel_[0] = raw_vx;
              obs_vel_[1] = raw_vy;
            }
            last_obs_vel_time_ = this->now();
          } else {
            obs_vel_[0] = 0.0;
            obs_vel_[1] = 0.0;
          }
          RCLCPP_INFO_THROTTLE(
            this->get_logger(), *this->get_clock(), 5000,
            "Synced Obstacle Info: [%.3f, %.3f] V=[%.2f, %.2f] H=%.2fm R=%.1fcm",
            obs_pos_[0], obs_pos_[1], obs_vel_[0], obs_vel_[1], obs_z_top_, obs_radius_ * 100.0
          );
        }
      }
    );

    // Sub Pick Phase Mode: [mode_flag (0=TRANSIT_EMPTY, 1=PRECISION_PICK, 2=CARRYING_PART), ...]
    pick_phase_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
      "/nmpc/pick_phase", 10,
      [this](const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        if (!msg->data.empty()) {
          int m = std::clamp(static_cast<int>(std::llround(msg->data[0])), 0, 2);
          pick_phase_mode_ = m;
          if (m == 2) {
            if (msg->data.size() >= 2 && msg->data[1] > 0.005) {
              payload_radius_ = std::clamp(msg->data[1], 0.015, 0.060);
            }
            if (msg->data.size() >= 3 && msg->data[2] > 0.005) {
              payload_z_ext_ = std::clamp(msg->data[2], 0.020, 0.090);
            }
          }
          last_pick_phase_time_ = this->now();
        }
      }
    );

    // Sub Multi-Obstacle + Human Hand Safety Array: [count, (x, y, z_top, radius, is_hand, vx, vy)*count]
    obstacles_array_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
      "/nmpc/obstacles_array", 10,
      [this](const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
        if (msg->data.empty()) {
          return;
        }
        size_t count = static_cast<size_t>(std::max(0, static_cast<int>(std::llround(msg->data[0]))));
        size_t max_count = std::min<size_t>(12, count);
        std::vector<NmpcObstacleItem> parsed;
        parsed.reserve(max_count);
        for (size_t i = 0; i < max_count; ++i) {
          size_t base = 1 + i * 7;
          if (base + 6 >= msg->data.size()) break;
          NmpcObstacleItem it;
          it.x = msg->data[base + 0];
          it.y = msg->data[base + 1];
          it.z_top = std::clamp(msg->data[base + 2], 0.06, 0.65);
          it.radius = std::clamp(msg->data[base + 3], 0.02, 0.25);
          it.is_hand = (msg->data[base + 4] > 0.5);
          double raw_vx = std::clamp(msg->data[base + 5], -0.6, 0.6);
          double raw_vy = std::clamp(msg->data[base + 6], -0.6, 0.6);
          it.vx = raw_vx;
          it.vy = raw_vy;
          // Low-pass filter velocity by spatial proximity against previous multi_obs_
          double v_age = (this->now() - last_multi_obs_time_).seconds();
          if (has_multi_obs_ && v_age < 0.35) {
            for (const auto& prev_ob : multi_obs_) {
              if (std::hypot(it.x - prev_ob.x, it.y - prev_ob.y) < 0.15) {
                it.vx = 0.35 * raw_vx + 0.65 * prev_ob.vx;
                it.vy = 0.35 * raw_vy + 0.65 * prev_ob.vy;
                break;
              }
            }
          }
          parsed.push_back(it);
        }
        multi_obs_ = std::move(parsed);
        has_multi_obs_ = true;
        last_multi_obs_time_ = this->now();
      }
    );

    // 3. Publishers
    cmd_pos_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>(
      "/dsr_position_controller/commands", 10
    );

    servoj_rt_pub_ = this->create_publisher<dsr_msgs2::msg::ServojRtStream>(
      "/dsr01/servoj_rt_stream", 20
    );

    speed_scale_sub_ = this->create_subscription<std_msgs::msg::Float64>(
      "/nmpc/speed_scale", 10,
      [this](const std_msgs::msg::Float64::SharedPtr msg) {
        speed_scale_ = std::clamp(msg->data, 0.01, 1.0);
      }
    );

    estop_halt_sub_ = this->create_subscription<std_msgs::msg::Bool>(
      "/nmpc/estop_halt", 10,
      [this](const std_msgs::msg::Bool::SharedPtr msg) {
        estop_halt_ = msg->data;
        if (estop_halt_) {
          interp_ready_ = false;
          has_real_cmd_ = false;
          has_smoothed_ref_ = false;
          for (int i = 0; i < 6; ++i) u_smooth_[i] = 0.0;
          RCLCPP_WARN(this->get_logger(), "E-STOP HALT latched in NMPC node!");
        } else {
          torque_trip_ = false;
          torque_spike_ticks_ = 0;
        }
      }
    );

    cmd_vel_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>(
      "/nmpc/joint_velocity_command", 10
    );

    current_ee_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
      "/nmpc/current_ee_pose", 10
    );

    cmd_traj_pub_ = this->create_publisher<trajectory_msgs::msg::JointTrajectory>(
      "/dsr_controller2/joint_trajectory", 10
    );

    safety_monitor_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>(
      "/nmpc/safety_monitor", 20
    );

    grip_width_sub_ = this->create_subscription<std_msgs::msg::Float64>(
      "/gripper/target_width_mm", 10,
      [this](const std_msgs::msg::Float64::SharedPtr msg) {
        grip_target_width_mm_ = std::clamp(msg->data, 0.0, 85.0);
      }
    );

    grip_cmd_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>(
      "/gripper_position_controller/commands", 10
    );

    // 4. Unified 100 Hz (10 ms) control loop for both Gazebo Sim and Real Doosan M0609 (direct servoj_rt_stream)
    control_timer_ = this->create_wall_timer(
      10ms, std::bind(&M0609NmpcNode::controlLoop, this)
    );

    RCLCPP_INFO(this->get_logger(), "M0609 NMPC Controller Node Ready (Unified 100 Hz Sim & Real)!");
  }

  ~M0609NmpcNode() override
  {
    if (capsule_) {
      ocp_m0609_kinematic_nmpc_41c0c9b9_acados_free(capsule_);
      ocp_m0609_kinematic_nmpc_41c0c9b9_acados_free_capsule(capsule_);
    }
  }

private:
  void jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg)
  {
    static constexpr const char* kGripJointNames[6] = {
      "robotiq_85_left_knuckle_joint",
      "robotiq_85_right_knuckle_joint",
      "robotiq_85_left_inner_knuckle_joint",
      "robotiq_85_right_inner_knuckle_joint",
      "robotiq_85_left_finger_tip_joint",
      "robotiq_85_right_finger_tip_joint"
    };
    bool saw_effort = false;
    for (size_t i = 0; i < msg->name.size(); ++i) {
      for (int j = 0; j < 6; ++j) {
        std::string j_name = "joint_" + std::to_string(j + 1);
        if (msg->name[i] == j_name) {
          if (i < msg->position.size()) current_q_[j] = msg->position[i];
          if (i < msg->velocity.size()) current_dq_[j] = msg->velocity[i];
          if (i < msg->effort.size() && std::isfinite(msg->effort[i])) {
            current_tau_[j] = msg->effort[i];
            saw_effort = true;
          }
        }
        if (msg->name[i] == kGripJointNames[j] && i < msg->position.size()) {
          grip_q_[j] = msg->position[i];
          has_grip_state_ = true;
        }
      }
    }
    if (saw_effort) {
      if (!has_tau_ema_) {
        tau_ema_ = current_tau_;
        has_tau_ema_ = true;
      } else {
        for (int j = 0; j < 6; ++j) {
          // Freeze baseline EMA during active torque spikes so impact does not corrupt reference
          if (std::abs(current_tau_[j] - tau_ema_[j]) <= torque_spike_thresh_nm_) {
            tau_ema_[j] = 0.96 * tau_ema_[j] + 0.04 * current_tau_[j];
          }
        }
      }
    }
    if (!has_joint_state_) {
      if (!real_robot_mode_ && std::abs(current_q_[2]) < 0.05 && std::abs(current_q_[4]) < 0.05) {
        // Wait until Gazebo controller activates & holds spawned HOME posture instead of locking [0..0]
        return;
      }
      // On first joint reading, lock reference EE & joint pose to current physical posture so robot holds still
      double init_ee[3];
      computeForwardKinematics(current_q_, init_ee);
      ref_ee_pos_[0] = init_ee[0];
      ref_ee_pos_[1] = init_ee[1];
      ref_ee_pos_[2] = init_ee[2];
      target_joint_pos_ = current_q_;
      desired_j6_ = current_q_[5];
      interp_q_prev_ = current_q_;
      interp_q_next_ = current_q_;
    }
    last_joint_state_time_ = this->now();
    has_joint_state_ = true;
  }

  void publishRealServoJ100Hz(const std::vector<double>& base_q, const std::vector<double>& next_q, double dt)
  {
    if (!real_robot_mode_ || estop_halt_ || !has_joint_state_) {
      return;
    }
    dsr_msgs2::msg::ServojRtStream rt_msg;
    constexpr double RAD2DEG = 180.0 / M_PI;
    for (int i = 0; i < 6; ++i) {
      double dq_rad = (next_q[i] - base_q[i]) / dt;
      rt_msg.pos[i] = next_q[i] * RAD2DEG;
      rt_msg.vel[i] = std::abs(dq_rad) * RAD2DEG;
      rt_msg.acc[i] = 0.0;
    }
    rt_msg.time = 0.015;  // Slightly above 10 ms period to absorb OS scheduling jitter smoothly
    servoj_rt_pub_->publish(rt_msg);
  }

  void updateSimGripper4Bar100Hz()
  {
    if (real_robot_mode_ || !has_grip_state_ || !grip_cmd_pub_) {
      return;
    }
    const double ratio = std::clamp((85.0 - grip_target_width_mm_) / 85.0, 0.0, 1.0);
    const double theta_cmd = ratio * 0.785;
    const double q_lk = grip_q_[0];
    const double q_rk = grip_q_[1];

    // Single-actuator bilateral rack-and-pinion sync (tracks lagging finger, +0.06 overdrive)
    const double q_sync = std::min(std::max(0.0, q_lk), std::max(0.0, -q_rk));
    const double theta_step = (theta_cmd > q_sync)
      ? std::min(theta_cmd, q_sync + 0.06)
      : theta_cmd;
    const double lk_cmd = std::clamp(theta_step, -0.05, 0.80);
    const double rk_cmd = std::clamp(-theta_step, -0.80, 0.05);

    // Track actual outer knuckle angles to enforce closed 4-bar parallelogram geometry
    const double lik_cmd = std::clamp(q_lk, -0.05, 0.80);
    const double rik_cmd = std::clamp(q_rk, -0.80, 0.05);

    // Proportional stiffening keeps fingertips strictly vertical under outward contact torque
    const double err_lt = grip_q_[4] + q_lk;
    const double err_rt = grip_q_[5] + q_rk;
    const double lt_cmd = std::clamp(-q_lk - 2.0 * err_lt, -0.80, 0.80);
    const double rt_cmd = std::clamp(-q_rk - 2.0 * err_rt, -0.80, 0.80);

    std_msgs::msg::Float64MultiArray cmd_msg;
    cmd_msg.data = {lk_cmd, rk_cmd, lik_cmd, rik_cmd, lt_cmd, rt_cmd};
    grip_cmd_pub_->publish(cmd_msg);
  }

  void controlLoop()
  {
    auto loop_now = std::chrono::steady_clock::now();
    if (has_last_loop_time_) {
      double ldt_ms = std::chrono::duration<double, std::milli>(loop_now - last_loop_time_).count();
      loop_dt_sum_ms_ += ldt_ms;
      loop_dt_max_ms_ = std::max(loop_dt_max_ms_, ldt_ms);
      loop_dt_count_++;
    }
    last_loop_time_ = loop_now;
    has_last_loop_time_ = true;

    if (!has_joint_state_) {
      RCLCPP_WARN_THROTTLE(
        this->get_logger(), *this->get_clock(), 2000,
        "Waiting for joint_states..."
      );
      return;
    }
    updateSimGripper4Bar100Hz();
    if ((this->now() - last_joint_state_time_).seconds() > 0.25) {
      for (int i = 0; i < 6; ++i) cmd_dq_[i] = 0.0;
      RCLCPP_WARN_THROTTLE(
        this->get_logger(), *this->get_clock(), 2000,
        "Joint-state watchdog triggered (>0.25s stale) -> halting integration safely."
      );
      return;
    }
    if (estop_halt_) {
      for (int i = 0; i < 6; ++i) cmd_dq_[i] = 0.0;
      return;
    }

    // C. Baseline-Subtracted Torque Spike Guard (optional, Reset via estop_halt=false)
    max_tau_spike_ = 0.0;
    if (has_tau_ema_) {
      for (int i = 0; i < 6; ++i) {
        max_tau_spike_ = std::max(max_tau_spike_, std::abs(current_tau_[i] - tau_ema_[i]));
      }
    }
    if (enable_torque_guard_ && has_tau_ema_) {
      if (max_tau_spike_ > torque_spike_thresh_nm_) {
        torque_spike_ticks_++;
        if (torque_spike_ticks_ >= 3 && !torque_trip_) {
          torque_trip_ = true;
          for (int i = 0; i < 6; ++i) {
            cmd_dq_[i] = 0.0;
            u_smooth_[i] = 0.0;
          }
          interp_q_next_ = current_q_;
          interp_q_prev_ = current_q_;
          has_smoothed_ref_ = false;
          RCLCPP_ERROR(
            this->get_logger(),
            "TORQUE SPIKE GUARD TRIGGERED! delta_tau=%.2f Nm > %.2f Nm for >=30ms -> halting safely!",
            max_tau_spike_, torque_spike_thresh_nm_
          );
        }
      } else {
        torque_spike_ticks_ = 0;
      }
    } else {
      torque_spike_ticks_ = 0;
      torque_trip_ = false;
    }
    if (torque_trip_) {
      for (int i = 0; i < 6; ++i) cmd_dq_[i] = 0.0;
      auto vel_halt = std_msgs::msg::Float64MultiArray();
      vel_halt.data.assign(6, 0.0);
      cmd_vel_pub_->publish(vel_halt);
      auto mon_msg = std_msgs::msg::Float64MultiArray();
      mon_msg.data = {
        1.0, 1.0, 13.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ssm_scale_, std::min(2.0, min_hand_dist_), 1.0, max_tau_spike_
      };
      safety_monitor_pub_->publish(mon_msg);
      return;
    }

    if (real_robot_mode_ && !has_real_cmd_) {
      has_smoothed_ref_ = false;
      for (int i = 0; i < 6; ++i) {
        u_smooth_[i] = 0.0;
        cmd_dq_[i] = 0.0;
      }
      double cur_ee_idle[3];
      computeForwardKinematics(current_q_, cur_ee_idle);
      auto ee_msg = geometry_msgs::msg::PoseStamped();
      ee_msg.header.stamp = this->now();
      ee_msg.header.frame_id = "base_link";
      ee_msg.pose.position.x = cur_ee_idle[0];
      ee_msg.pose.position.y = cur_ee_idle[1];
      ee_msg.pose.position.z = cur_ee_idle[2];
      ee_msg.pose.orientation.w = 1.0;
      current_ee_pub_->publish(ee_msg);
      return;
    }

    double dt = 0.01; // 10 ms (100 Hz)

    // Collect active obstacle list (multi-obstacle + human hands if fresh, else legacy single obstacle)
    std::vector<NmpcObstacleItem> active_obs;
    double multi_age = (this->now() - last_multi_obs_time_).seconds();
    bool use_multi = has_multi_obs_ && (multi_age < 0.65);
    if (use_multi) {
      active_obs = multi_obs_;
      // Linearly decay obstacle velocity toward 0 if camera stream pauses > 0.15s (zeroed by 0.40s)
      if (multi_age > 0.15) {
        double v_decay = std::clamp(1.0 - (multi_age - 0.15) / 0.25, 0.0, 1.0);
        for (auto& ob : active_obs) {
          ob.vx *= v_decay;
          ob.vy *= v_decay;
        }
      }
    } else {
      NmpcObstacleItem single;
      single.x = obs_pos_[0];
      single.y = obs_pos_[1];
      single.z_top = obs_z_top_;
      single.radius = obs_radius_;
      single.is_hand = false;
      double s_age = (this->now() - last_obs_vel_time_).seconds();
      if (s_age <= 0.40) {
        double v_decay = (s_age > 0.15) ? std::clamp(1.0 - (s_age - 0.15) / 0.25, 0.0, 1.0) : 1.0;
        single.vx = obs_vel_[0] * v_decay;
        single.vy = obs_vel_[1] * v_decay;
      }
      active_obs.push_back(single);
    }

    // Determine Pick/Carry phase early so SSM, Joint Hold, and NMPC/QP all share consistent envelopes
    double pick_phase_age = (this->now() - last_pick_phase_time_).seconds();
    bool in_precision_pick = (pick_phase_mode_ == 1) && (pick_phase_age < 1.5);
    bool carrying_part = (pick_phase_mode_ == 2) && (pick_phase_age < 2.0);
    double pay_r = carrying_part ? payload_radius_ : 0.0;
    double pay_z = carrying_part ? payload_z_ext_ : 0.0;

    // B. ISO/TS 15066 Speed & Separation Monitoring (SSM) across all 8 robot spheres
    constexpr std::array<double, 8> kSphereRadii{0.064, 0.060, 0.064, 0.045, 0.042, 0.020, 0.020, 0.022};
    std::array<double, 6> q_ssm_arr{};
    for (int i = 0; i < 6; ++i) q_ssm_arr[i] = current_q_[i];
    std::array<std::array<double, 3>, 8> sp_ssm{};
    computeAll8Spheres(q_ssm_arr, sp_ssm);
    min_hand_dist_ = 2.0;
    bool hand_closing = false;
    for (const auto& ob : active_obs) {
      if (!ob.is_hand) continue;
      for (int s = 0; s < 8; ++s) {
        double pz_ssm = (s == 7 && carrying_part) ? (sp_ssm[s][2] - pay_z) : sp_ssm[s][2];
        double r_s_ssm = (s >= 5) ? (kSphereRadii[s] + pay_r) : kSphereRadii[s];
        double z_c = std::clamp(pz_ssm, -0.02, ob.z_top);
        double d_c = std::sqrt(
          std::pow(sp_ssm[s][0] - ob.x, 2) +
          std::pow(sp_ssm[s][1] - ob.y, 2) +
          std::pow(pz_ssm - z_c, 2)
        );
        double d_surf = std::max(0.0, d_c - ob.radius - r_s_ssm);
        if (d_surf < min_hand_dist_) {
          min_hand_dist_ = d_surf;
          double closing_vel = ((sp_ssm[s][0] - ob.x) * ob.vx + (sp_ssm[s][1] - ob.y) * ob.vy) / std::max(0.02, d_c);
          hand_closing = (closing_vel > 0.08);
        }
      }
    }
    double ssm_target = 1.0;
    if (!disable_avoidance_ && min_hand_dist_ < 0.45) {
      if (min_hand_dist_ <= 0.12) {
        ssm_target = (hand_closing || real_robot_mode_) ? 0.15 : 0.50;
      } else {
        double floor_s = (hand_closing || real_robot_mode_) ? 0.20 : 0.55;
        ssm_target = floor_s + (1.0 - floor_s) * (min_hand_dist_ - 0.12) / (0.45 - 0.12);
      }
    }
    double alpha_ssm = (ssm_target < ssm_scale_) ? 0.35 : 0.10;
    ssm_scale_ = (1.0 - alpha_ssm) * ssm_scale_ + alpha_ssm * ssm_target;

    // A. Check if we are in Joint Mode (MoveJ / HOME / Jogging)
    if (has_target_joint_) {
      double cur_ee[3];
      computeForwardKinematics(current_q_, cur_ee);
      bool obs_intruding = false;
      if (!disable_avoidance_) {
        for (const auto& ob : active_obs) {
          double d_xy = std::hypot(cur_ee[0] - ob.x, cur_ee[1] - ob.y);
          double z_pad = (ob.is_hand ? 0.050 : 0.045) + pay_z;
          double r_pad = (ob.is_hand ? 0.085 : 0.075) + pay_r;
          if ((cur_ee[2] < ob.z_top + z_pad) && (d_xy < ob.radius + r_pad)) {
            obs_intruding = true;
            break;
          }
        }
      }

      if (obs_intruding) {
        // Obstacle approaching during Joint Move -> immediately hand off to active Cartesian NMPC so robot dodges!
        double tgt_ee[3];
        computeForwardKinematics(target_joint_pos_, tgt_ee);
        ref_ee_pos_[0] = tgt_ee[0];
        ref_ee_pos_[1] = tgt_ee[1];
        ref_ee_pos_[2] = tgt_ee[2];
        desired_j6_ = target_joint_pos_[5];
        has_target_joint_ = false;
        need_warmstart_reset_ = true;
      } else {
        auto pos_msg = std_msgs::msg::Float64MultiArray();
        pos_msg.data.resize(6);
        bool reached = true;
        double max_vel = (real_robot_mode_ ? std::max(0.05, 0.45 * speed_scale_) : 1.5) * ssm_scale_;
        double max_dq = max_vel * dt;
        double u_alpha_j = real_robot_mode_ ? 0.10 : 0.40;
        std::vector<double> base_q = interp_ready_ ? interp_q_next_ : current_q_;
        if (interp_ready_) {
          for (int i = 0; i < 6; ++i) {
            base_q[i] = std::clamp(base_q[i], current_q_[i] - 0.08, current_q_[i] + 0.08);
          }
        }

        for (int i = 0; i < 6; ++i) {
          double diff = target_joint_pos_[i] - base_q[i];
          if (std::abs(target_joint_pos_[i] - current_q_[i]) > 0.012 || std::abs(diff) > 0.008) {
            reached = false;
          }
          double u_cmd = std::clamp(diff * 2.5, -max_vel, max_vel);
          u_smooth_[i] = u_alpha_j * u_cmd + (1.0 - u_alpha_j) * u_smooth_[i];
          double step = std::clamp(u_smooth_[i] * dt, -max_dq, max_dq);
          if ((diff * step > 0.0 && std::abs(diff) <= std::abs(step)) || std::abs(diff) < 0.0015) {
            step = diff;
            u_smooth_[i] = 0.0;
          }
          pos_msg.data[i] = base_q[i] + step;
        }
        cmd_pos_pub_->publish(pos_msg);
        interp_q_prev_ = base_q;
        interp_q_next_ = pos_msg.data;
        interp_t0_ = this->now();
        interp_ready_ = true;
        if (real_robot_mode_) {
          publishRealServoJ100Hz(base_q, pos_msg.data, dt);
        }

        ref_ee_pos_[0] = cur_ee[0];
        ref_ee_pos_[1] = cur_ee[1];
        ref_ee_pos_[2] = cur_ee[2];

        auto ee_msg = geometry_msgs::msg::PoseStamped();
        ee_msg.header.stamp = this->now();
        ee_msg.header.frame_id = "base_link";
        ee_msg.pose.position.x = cur_ee[0];
        ee_msg.pose.position.y = cur_ee[1];
        ee_msg.pose.position.z = cur_ee[2];
        ee_msg.pose.orientation.w = 1.0;
        current_ee_pub_->publish(ee_msg);

        // Once settled inside safe NMPC joint bounds, transition cleanly to 50Hz Cartesian NMPC hold
        // so the robot continuously avoids dynamic/rail obstacles even when standing still at HOME!
        bool in_nmpc_bounds =
          (target_joint_pos_[1] >= -0.18 && target_joint_pos_[1] <= 1.48) &&
          (target_joint_pos_[2] >= 0.27 && target_joint_pos_[2] <= 2.53) &&
          (target_joint_pos_[4] >= 0.27 && target_joint_pos_[4] <= 2.48);
        if (reached && in_nmpc_bounds) {
          double tgt_ee[3];
          computeForwardKinematics(target_joint_pos_, tgt_ee);
          ref_ee_pos_[0] = tgt_ee[0];
          ref_ee_pos_[1] = tgt_ee[1];
          ref_ee_pos_[2] = tgt_ee[2];
          smoothed_ref_[0] = tgt_ee[0];
          smoothed_ref_[1] = tgt_ee[1];
          smoothed_ref_[2] = tgt_ee[2];
          has_smoothed_ref_ = true;
          for (int i = 0; i < 6; ++i) cmd_dq_[i] = 0.0;
          desired_j6_ = target_joint_pos_[5];
          has_target_joint_ = false;
          need_warmstart_reset_ = true;
          RCLCPP_INFO(
            this->get_logger(),
            "Joint Pose reached -> handing over to 50Hz NMPC active guard at [%.3f, %.3f, %.3f]",
            ref_ee_pos_[0], ref_ee_pos_[1], ref_ee_pos_[2]
          );
        } else if (reached) {
          RCLCPP_INFO_THROTTLE(
            this->get_logger(), *this->get_clock(), 1000,
            "Target Joint Pose reached & held: [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]",
            target_joint_pos_[0], target_joint_pos_[1], target_joint_pos_[2],
            target_joint_pos_[3], target_joint_pos_[4], target_joint_pos_[5]
          );
          return;
        } else {
          return;
        }
      }
    }

    auto start_time = std::chrono::high_resolution_clock::now();

    // Reset acados trajectory warm-start cleanly when transitioning out of Joint Mode
    if (need_warmstart_reset_) {
      double x_ws[12] = {0.0};
      for (int i = 0; i < 6; ++i) {
        x_ws[i] = current_q_[i];
        x_ws[6 + i] = std::clamp(cmd_dq_[i], -2.1, 2.1);
      }
      double u_ws[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
      for (int stage = 0; stage <= OCP_M0609_KINEMATIC_NMPC_41C0C9B9_N; ++stage) {
        ocp_nlp_out_set(
          capsule_->nlp_config, capsule_->nlp_dims, capsule_->nlp_out, capsule_->nlp_in, stage, "x", x_ws
        );
        if (stage < OCP_M0609_KINEMATIC_NMPC_41C0C9B9_N) {
          ocp_nlp_out_set(
            capsule_->nlp_config, capsule_->nlp_dims, capsule_->nlp_out, capsule_->nlp_in, stage, "u", u_ws
          );
        }
      }
      need_warmstart_reset_ = false;
    }

    // 1. Update initial state x0 = [q, dq] in R^12 (blend with measured dq in Gazebo Sim to avoid phase mismatch)
    static constexpr double kX0Min[6] = {-12.50, -0.34, 0.16, -1.49, 0.16, -12.50};
    static constexpr double kX0Max[6] = { 12.50,  1.74, 2.64,  1.49, 2.64,  12.50};
    double x0[12];
    for (int i = 0; i < 6; ++i) {
      x0[i] = std::clamp(current_q_[i], kX0Min[i], kX0Max[i]);
      double dq_est = real_robot_mode_ ? cmd_dq_[i] : (0.5 * cmd_dq_[i] + 0.5 * current_dq_[i]);
      x0[6 + i] = std::clamp(dq_est, -2.1, 2.1);
    }
    ocp_nlp_constraints_model_set(
      capsule_->nlp_config, capsule_->nlp_dims, capsule_->nlp_in, capsule_->nlp_out, 0, "lbx", x0
    );
    ocp_nlp_constraints_model_set(
      capsule_->nlp_config, capsule_->nlp_dims, capsule_->nlp_in, capsule_->nlp_out, 0, "ubx", x0
    );

    // 2. Determine phase bounds & Select Top-3 highest-threat obstacles for acados NLP
    double cur_ee_now[3];
    computeForwardKinematics(current_q_, cur_ee_now);
    struct RankedObstacle {
      double score;
      NmpcObstacleItem ob;
    };
    std::vector<RankedObstacle> ranked_obs;
    ranked_obs.reserve(active_obs.size());
    for (const auto& ob : active_obs) {
      // Precision-Pick Workpiece Immunity: ignore low non-hand object near target being picked
      if (in_precision_pick && !ob.is_hand && ob.z_top < 0.095 &&
          std::hypot(ob.x - ref_ee_pos_[0], ob.y - ref_ee_pos_[1]) < 0.12) {
        continue;
      }
      double spd = std::hypot(ob.vx, ob.vy);
      double r_d = ob.radius + std::min(0.035, 0.075 * spd);
      double px = ob.x + ob.vx * 0.20;
      double py = ob.y + ob.vy * 0.20;
      double d_cur = std::hypot(cur_ee_now[0] - px, cur_ee_now[1] - py) - r_d;
      double d_ref = std::hypot(ref_ee_pos_[0] - px, ref_ee_pos_[1] - py) - r_d;
      double score = std::min(d_cur, 0.65 * d_cur + 0.35 * d_ref);
      if (cur_ee_now[2] > ob.z_top + 0.12 && ref_ee_pos_[2] > ob.z_top + 0.12) {
        score += 0.35;
      }
      if (ob.is_hand) {
        score -= 0.25;
      }
      ranked_obs.push_back({score, ob});
    }
    std::sort(ranked_obs.begin(), ranked_obs.end(),
      [](const RankedObstacle& a, const RankedObstacle& b) { return a.score < b.score; });

    std::array<NmpcObstacleItem, 3> top3;
    for (int m = 0; m < 3; ++m) {
      if (m < static_cast<int>(ranked_obs.size())) {
        top3[m] = ranked_obs[m].ob;
      } else {
        top3[m] = {10.0, (m == 1) ? 10.0 : -10.0, 0.10, 0.03, false, 0.0, 0.0};
      }
    }

    double r_dyn_slot[3]{0.03, 0.03, 0.03};
    double eff_z_slot[3]{0.10, 0.10, 0.10};
    for (int m = 0; m < 3; ++m) {
      const auto& om = top3[m];
      double spd_m = std::hypot(om.vx, om.vy);
      bool fast_hand_m = om.is_hand && (spd_m > 0.14);
      double rm = om.radius + std::min(0.035, 0.075 * spd_m);
      if (!in_precision_pick || fast_hand_m) {
        if (m == 0) {
          rm += (om.is_hand ? 0.015 : 0.008) + pay_r;
        } else {
          rm += (om.is_hand ? 0.010 : 0.004) + pay_r;
        }
      } else {
        double d_ref_m = std::hypot(ref_ee_pos_[0] - om.x, ref_ee_pos_[1] - om.y);
        rm = std::min(om.radius + 0.004, std::max(0.022, d_ref_m - 0.050));
        if (d_ref_m < om.radius + 0.050 && ref_ee_pos_[2] < om.z_top + 0.012) {
          rm = std::max(rm, om.radius * 0.72);
        }
      }
      double zm = om.z_top + ((in_precision_pick && !fast_hand_m) ? 0.0 : pay_z);
      double d_ref_m_xy = std::hypot(ref_ee_pos_[0] - om.x, ref_ee_pos_[1] - om.y);
      if (!carrying_part && d_ref_m_xy < (om.radius + 0.055) && ref_ee_pos_[2] >= (om.z_top + 0.012)) {
        zm = std::max(0.01, std::min(om.z_top, ref_ee_pos_[2] - (rm + 0.035)));
      }
      r_dyn_slot[m] = rm;
      eff_z_slot[m] = zm;
    }

    double p_stage[21];
    if (disable_avoidance_) {
      for (int m = 0; m < 3; ++m) {
        p_stage[m * 7 + 0] = 5.0 + 2.0 * m;
        p_stage[m * 7 + 1] = (m % 2 == 0) ? 5.0 : -5.0;
        p_stage[m * 7 + 2] = 0.05;
        p_stage[m * 7 + 3] = 0.03;
        p_stage[m * 7 + 4] = 0.10;
        p_stage[m * 7 + 5] = 0.0;
        p_stage[m * 7 + 6] = 0.0;
      }
      for (int stage = 0; stage <= OCP_M0609_KINEMATIC_NMPC_41C0C9B9_N; ++stage) {
        ocp_m0609_kinematic_nmpc_41c0c9b9_acados_update_params(capsule_, stage, p_stage, 21);
      }
    } else {
      for (int stage = 0; stage <= OCP_M0609_KINEMATIC_NMPC_41C0C9B9_N; ++stage) {
        double t_pred = std::min(0.55, stage * 0.05);
        for (int m = 0; m < 3; ++m) {
          p_stage[m * 7 + 0] = top3[m].x + top3[m].vx * t_pred;
          p_stage[m * 7 + 1] = top3[m].y + top3[m].vy * t_pred;
          p_stage[m * 7 + 2] = eff_z_slot[m] * 0.5;
          p_stage[m * 7 + 3] = r_dyn_slot[m];
          p_stage[m * 7 + 4] = eff_z_slot[m];
          p_stage[m * 7 + 5] = top3[m].vx;
          p_stage[m * 7 + 6] = top3[m].vy;
        }
        ocp_m0609_kinematic_nmpc_41c0c9b9_acados_update_params(capsule_, stage, p_stage, 21);
      }
    }

    // 2b. Waypoint Reference + Safe Stand-Off Hold with Hysteresis (eliminates HOME oscillation)
    double d_nom_chg = std::sqrt(
      std::pow(ref_ee_pos_[0] - last_nominal_ref_[0], 2) +
      std::pow(ref_ee_pos_[1] - last_nominal_ref_[1], 2) +
      std::pow(ref_ee_pos_[2] - last_nominal_ref_[2], 2)
    );
    if (d_nom_chg > 0.04) {
      standoff_active_ = false;
      standoff_clear_ticks_ = 0;
      v_cart_cur_ = 0.0;
      last_nominal_ref_[0] = ref_ee_pos_[0];
      last_nominal_ref_[1] = ref_ee_pos_[1];
      last_nominal_ref_[2] = ref_ee_pos_[2];
    }

    double active_ref[3] = {ref_ee_pos_[0], ref_ee_pos_[1], ref_ee_pos_[2]};
    double push_x = 0.0, push_y = 0.0;
    double min_safe_z = active_ref[2];
    bool has_repulsion = false;
    bool holding_near_ref = std::hypot(cur_ee_now[0] - ref_ee_pos_[0], cur_ee_now[1] - ref_ee_pos_[1]) < 0.08;
    double dx = ref_ee_pos_[0] - cur_ee_now[0];
    double dy = ref_ee_pos_[1] - cur_ee_now[1];
    double seg_len = std::hypot(dx, dy);

    if (!disable_avoidance_ && !in_precision_pick) {
      // Check if nominal ref (e.g., HOME) sits inside an obstacle's stand-off zone, or if wrist/fingers are pinched while holding
      bool any_enter = false;
      bool all_exit_clear = true;
      double worst_pen = -1e9;
      double best_cand[3] = {ref_ee_pos_[0], ref_ee_pos_[1], ref_ee_pos_[2]};

      for (const auto& ob : active_obs) {
        double z_dome_clear = ob.z_top + ob.radius + kSphereRadii[7] + pay_z + (ob.is_hand ? 0.032 : 0.026);
        double r_enter = ob.radius + kSphereRadii[7] + pay_r + (ob.is_hand ? 0.028 : 0.022);
        double z_enter = z_dome_clear;
        double r_exit = r_enter + 0.055;
        double z_exit = z_enter + 0.040;

        double dx_ro = ref_ee_pos_[0] - ob.x;
        double dy_ro = ref_ee_pos_[1] - ob.y;
        double d_xy_ref = std::hypot(dx_ro, dy_ro);
        double dz_ref = std::max(0.0, ref_ee_pos_[2] - ob.z_top);
        double d_3d_ref = std::hypot(d_xy_ref, dz_ref);

        double h_we_min = 1e9;
        for (int s = 4; s < 8; ++s) {
          double pz_s = (s == 7 && carrying_part) ? (sp_ssm[s][2] - pay_z) : sp_ssm[s][2];
          double r_s = (s >= 5) ? (kSphereRadii[s] + pay_r) : kSphereRadii[s];
          double zc = std::clamp(pz_s, -0.02, ob.z_top);
          double D_s = std::sqrt(
            std::pow(sp_ssm[s][0] - ob.x, 2) +
            std::pow(sp_ssm[s][1] - ob.y, 2) +
            std::pow(pz_s - zc, 2) + 1e-8
          );
          h_we_min = std::min(h_we_min, D_s - r_s - ob.radius - 0.005);
        }

        bool near_nom = (seg_len < 0.22);
        bool enter_ob = ((d_xy_ref < r_enter && ref_ee_pos_[2] < z_enter) ||
                         (near_nom && d_3d_ref < r_enter + 0.028 && h_we_min < 0.012));
        bool inside_exit_ob = ((d_xy_ref < r_exit && ref_ee_pos_[2] < z_exit) ||
                               (d_3d_ref < r_enter + 0.028 + 0.055 && d_xy_ref < r_exit));
        if (inside_exit_ob) {
          all_exit_clear = false;
        }
        if (enter_ob) {
          any_enter = true;
          double pen = std::max(r_enter - d_xy_ref, 0.015 - h_we_min);
          if (pen > worst_pen) {
            worst_pen = pen;
            double ux = dx_ro, uy = dy_ro;
            double un = d_xy_ref;
            if (un < 0.015) {
              ux = cur_ee_now[0] - ob.x;
              uy = cur_ee_now[1] - ob.y;
              un = std::hypot(ux, uy);
              if (un < 0.015) { ux = 1.0; uy = 0.0; un = 1.0; }
            }
            ux /= un;
            uy /= un;
            double r_hold = ob.radius + (ob.is_hand ? 0.072 : 0.066) + pay_r;
            double cand_xy[3] = {ob.x + ux * r_hold, ob.y + uy * r_hold, ref_ee_pos_[2]};
            double xy_cost = std::max(0.0, r_hold - d_xy_ref);

            double z_hold = std::max(z_dome_clear + 0.018,
                                     ref_ee_pos_[2] + std::max(0.0, 0.025 - h_we_min));
            double z_cost = std::max(0.0, z_hold - ref_ee_pos_[2]);

            if (z_hold <= 0.42 && z_cost < 0.85 * xy_cost && z_cost > 1e-3 && (ref_ee_pos_[2] >= ob.z_top - 0.02)) {
              best_cand[0] = ref_ee_pos_[0];
              best_cand[1] = ref_ee_pos_[1];
              best_cand[2] = z_hold;
            } else {
              best_cand[0] = cand_xy[0];
              best_cand[1] = cand_xy[1];
              best_cand[2] = cand_xy[2];
            }
          }
        }
      }

      if (any_enter) {
        standoff_clear_ticks_ = 0;
        if (!standoff_active_) {
          standoff_active_ = true;
          standoff_ref_[0] = best_cand[0];
          standoff_ref_[1] = best_cand[1];
          standoff_ref_[2] = best_cand[2];
        } else {
          double d_cand = std::sqrt(
            std::pow(best_cand[0] - standoff_ref_[0], 2) +
            std::pow(best_cand[1] - standoff_ref_[1], 2) +
            std::pow(best_cand[2] - standoff_ref_[2], 2)
          );
          if (d_cand > 0.010) {
            standoff_ref_[0] = 0.20 * best_cand[0] + 0.80 * standoff_ref_[0];
            standoff_ref_[1] = 0.20 * best_cand[1] + 0.80 * standoff_ref_[1];
            standoff_ref_[2] = 0.20 * best_cand[2] + 0.80 * standoff_ref_[2];
          }
        }
      } else if (standoff_active_) {
        if (all_exit_clear) {
          standoff_clear_ticks_++;
          if (standoff_clear_ticks_ >= 40) {
            standoff_active_ = false;
            standoff_clear_ticks_ = 0;
          }
        } else {
          standoff_clear_ticks_ = 0;
        }
      }
    } else if (in_precision_pick || disable_avoidance_) {
      standoff_active_ = false;
      standoff_clear_ticks_ = 0;
    }

    if (standoff_active_) {
      active_ref[0] = standoff_ref_[0];
      active_ref[1] = standoff_ref_[1];
      active_ref[2] = standoff_ref_[2];
      min_safe_z = standoff_ref_[2];
    } else if (!use_cbf_filter_ && !disable_avoidance_) {
      for (const auto& ob : active_obs) {
      double vx_f = (real_robot_mode_ && std::abs(ob.vx) < 0.08) ? 0.0 : ob.vx;
      double vy_f = (real_robot_mode_ && std::abs(ob.vy) < 0.08) ? 0.0 : ob.vy;
      double spd_i = std::hypot(vx_f, vy_f);
      bool fast_hand_i = ob.is_hand && (spd_i > 0.14);
      double r_dyn_i = ob.radius + std::min(0.035, 0.065 * spd_i);
      double lookahead_t = real_robot_mode_ ? 0.05 : 0.20;
      double px_i = ob.x + vx_f * lookahead_t;
      double py_i = ob.y + vy_f * lookahead_t;
      double d_ref_pred_i = std::hypot(ref_ee_pos_[0] - px_i, ref_ee_pos_[1] - py_i);
      double d_ref_now_i = std::hypot(ref_ee_pos_[0] - ob.x, ref_ee_pos_[1] - ob.y);

      // Suppress reactive waypoint pushback during intentional precision pick/grasp (unless hand swings rapidly)
      if (in_precision_pick && !fast_hand_i) {
        continue;
      }

      // Skip dodge if target sits intentionally on/above the top surface of this obstacle
      bool target_above_ob = (ref_ee_pos_[2] >= ob.z_top + 0.012);
      if (target_above_ob && std::min(d_ref_pred_i, d_ref_now_i) < (r_dyn_i + 0.06)) {
        continue;
      }

      // Treat hands as normal obstacles, with slightly tighter proximity tolerance than hard pillars
      double r_idle_dodge = r_dyn_i + (ob.is_hand ? 0.095 : 0.155);
      double r_block_i = r_dyn_i + (ob.is_hand ? 0.085 : 0.130);
      double z_tol_i = ob.is_hand ? 0.025 : 0.035;
      double z_lift_i = ob.is_hand ? 0.075 : 0.110;

      if (holding_near_ref && !target_above_ob && ref_ee_pos_[2] < ob.z_top + z_tol_i) {
        double d_xy = std::hypot(ref_ee_pos_[0] - px_i, ref_ee_pos_[1] - py_i);
        if (d_xy < r_idle_dodge) {
          double alpha_push = std::clamp((r_idle_dodge - d_xy) / 0.12, 0.0, 1.0);
          double dir_x = (d_xy > 0.02) ? ((ref_ee_pos_[0] - px_i) / d_xy) : ((ref_ee_pos_[0] < 0.0) ? 1.0 : -1.0);
          double dir_y = (d_xy > 0.02) ? ((ref_ee_pos_[1] - py_i) / d_xy) : 0.0;
          push_x += dir_x * alpha_push * 0.11;
          push_y += dir_y * alpha_push * 0.11;
          double target_lift_z = ob.z_top + (ob.is_hand ? 0.09 : 0.13);
          min_safe_z = std::max(min_safe_z, ref_ee_pos_[2] + alpha_push * std::max(0.0, target_lift_z - ref_ee_pos_[2]));
          has_repulsion = true;
        }
      } else if (seg_len > 0.12 && (cur_ee_now[2] < ob.z_top + z_tol_i) && (ref_ee_pos_[2] < ob.z_top + z_tol_i)) {
        double t_proj = std::clamp(
          ((px_i - cur_ee_now[0]) * dx + (py_i - cur_ee_now[1]) * dy) / (seg_len * seg_len),
          0.0, 1.0
        );
        if (t_proj > 0.08 && t_proj < 0.92) {
          double qx = cur_ee_now[0] + t_proj * dx;
          double qy = cur_ee_now[1] + t_proj * dy;
          double d_seg = std::hypot(qx - px_i, qy - py_i);
          if (d_seg < r_block_i) {
            double dir_x = qx - px_i;
            double dir_y = qy - py_i;
            double nrm = std::hypot(dir_x, dir_y);
            if (nrm < 0.02) {
              dir_x = -1.0;
              dir_y = (cur_ee_now[1] >= 0.0) ? 0.25 : -0.25;
              nrm = std::hypot(dir_x, dir_y);
            }
            double push_pad = ob.is_hand ? 0.025 : 0.040;
            push_x += (dir_x / nrm) * (r_block_i - d_seg + push_pad);
            push_y += (dir_y / nrm) * (r_block_i - d_seg + push_pad);
            min_safe_z = std::max(min_safe_z, ob.z_top + z_lift_i);
            has_repulsion = true;
          }
        }
      }
      }
    }

    if (has_repulsion && !standoff_active_) {
      double p_norm = std::hypot(push_x, push_y);
      if (p_norm > 0.24) {
        push_x *= (0.24 / p_norm);
        push_y *= (0.24 / p_norm);
      }
      active_ref[0] += push_x;
      active_ref[1] += push_y;
    }
    if (!standoff_active_ && !disable_avoidance_ && !in_precision_pick && seg_len > 0.06) {
      for (const auto& ob : active_obs) {
        double z_arc = std::min(0.45, ob.z_top + ob.radius + kSphereRadii[7] + pay_z + (ob.is_hand ? 0.045 : 0.038));
        if (ref_ee_pos_[2] < z_arc) {
          double r_arc = ob.radius + kSphereRadii[7] + pay_r + (ob.is_hand ? 0.045 : 0.040);
          double d_cur_ob = std::hypot(cur_ee_now[0] - ob.x, cur_ee_now[1] - ob.y);
          double t_proj = std::clamp(
            ((ob.x - cur_ee_now[0]) * dx + (ob.y - cur_ee_now[1]) * dy) / (seg_len * seg_len),
            0.0, 1.0
          );
          double qx = cur_ee_now[0] + t_proj * dx;
          double qy = cur_ee_now[1] + t_proj * dy;
          double d_seg = std::hypot(qx - ob.x, qy - ob.y);
          bool crosses_ahead = (t_proj > 0.02 && t_proj < 0.95 && d_seg < r_arc);
          bool still_above_ob = (d_cur_ob < r_arc);
          if (crosses_ahead || still_above_ob) {
            min_safe_z = std::max(min_safe_z, z_arc);
          }
        }
      }
    }

    // Workspace reachability clamp on active_ref
    {
      double r_xy = std::hypot(active_ref[0], active_ref[1]);
      if (r_xy < 0.18 && r_xy > 1e-5) {
        active_ref[0] *= (0.18 / r_xy);
        active_ref[1] *= (0.18 / r_xy);
      } else if (r_xy > 0.82) {
        active_ref[0] *= (0.82 / r_xy);
        active_ref[1] *= (0.82 / r_xy);
      } else if (r_xy <= 1e-5) {
        active_ref[0] = -0.35;
        active_ref[1] = 0.0;
      }
      active_ref[2] = std::clamp(min_safe_z, -0.022, 0.65);
    }

    // Straight-line Cartesian reference generator with trapezoidal ramp, tight leash & singularity/SSM scaling
    double v_cart_max = (real_robot_mode_ ? std::max(0.03, 0.22 * speed_scale_) : std::max(0.06, 0.35 * speed_scale_)) * sing_scale_ * ssm_scale_;
    double a_cart_acc = real_robot_mode_ ? 0.45 : 1.20;
    double a_cart_dec = real_robot_mode_ ? 0.55 : 1.40;
    if (!has_smoothed_ref_) {
      smoothed_ref_[0] = cur_ee_now[0];
      smoothed_ref_[1] = cur_ee_now[1];
      smoothed_ref_[2] = cur_ee_now[2];
      v_cart_cur_ = 0.0;
      has_smoothed_ref_ = true;
    } else {
      double to_goal[3] = {
        active_ref[0] - smoothed_ref_[0],
        active_ref[1] - smoothed_ref_[1],
        active_ref[2] - smoothed_ref_[2]
      };
      double dist_goal = std::sqrt(to_goal[0] * to_goal[0] + to_goal[1] * to_goal[1] + to_goal[2] * to_goal[2]);
      if (dist_goal > 1e-5) {
        double v_brake = std::sqrt(2.0 * a_cart_dec * dist_goal);
        double v_des = std::min(v_cart_max, v_brake);
        if (v_cart_cur_ < v_des) {
          v_cart_cur_ = std::min(v_des, v_cart_cur_ + a_cart_acc * dt);
        } else {
          v_cart_cur_ = std::max(v_des, v_cart_cur_ - a_cart_dec * dt);
        }
      } else {
        v_cart_cur_ = 0.0;
      }

      double leash_dx = smoothed_ref_[0] - cur_ee_now[0];
      double leash_dy = smoothed_ref_[1] - cur_ee_now[1];
      double leash_dz = smoothed_ref_[2] - cur_ee_now[2];
      double leash_dist = std::sqrt(leash_dx * leash_dx + leash_dy * leash_dy + leash_dz * leash_dz);

      if (leash_dist > 0.18) {
        double s = 0.18 / leash_dist;
        smoothed_ref_[0] = cur_ee_now[0] + leash_dx * s;
        smoothed_ref_[1] = cur_ee_now[1] + leash_dy * s;
        smoothed_ref_[2] = cur_ee_now[2] + leash_dz * s;
      } else if (dist_goal > 1e-5) {
        double ux = to_goal[0] / dist_goal;
        double uy = to_goal[1] / dist_goal;
        double uz = to_goal[2] / dist_goal;
        // Measure forward lag only along the travel direction (lateral obstacle detours do not stall cursor)
        double along_lag = leash_dx * ux + leash_dy * uy + leash_dz * uz;
        if (along_lag <= 0.065) {
          double step_c = std::min(dist_goal, v_cart_cur_ * dt);
          smoothed_ref_[0] += ux * step_c;
          smoothed_ref_[1] += uy * step_c;
          smoothed_ref_[2] += uz * step_c;
        }
      }
    }

    // 3. Per-stage straight-line lookahead yref (0..N-1) and terminal yref_e (N)
    auto wrap_near = [](double angle, double ref) {
      return angle + 2.0 * M_PI * std::round((ref - angle) / (2.0 * M_PI));
    };
    auto wrap_near_in_limits = [](double angle, double ref, double lim_rad) {
      double best = std::clamp(angle, -lim_rad, lim_rad);
      double best_err = 1e9;
      for (int k = -3; k <= 3; ++k) {
        double cand = angle + k * 2.0 * M_PI;
        if (cand >= -lim_rad && cand <= lim_rad) {
          double err = std::abs(cand - ref);
          if (err < best_err) {
            best_err = err;
            best = cand;
          }
        }
      }
      return best;
    };
    double j6_nom = wrap_near_in_limits(desired_j6_, current_q_[5], 5.80);
    double seg_vec[3] = {
      active_ref[0] - smoothed_ref_[0],
      active_ref[1] - smoothed_ref_[1],
      active_ref[2] - smoothed_ref_[2]
    };
    double dist_rem = std::sqrt(seg_vec[0] * seg_vec[0] + seg_vec[1] * seg_vec[1] + seg_vec[2] * seg_vec[2]);
    double v_look = std::max(0.04, v_cart_cur_);

    for (int stage = 0; stage < OCP_M0609_KINEMATIC_NMPC_41C0C9B9_N; ++stage) {
      double frac = (dist_rem > 1e-4) ? std::min(1.0, (stage * 0.05 * v_look) / dist_rem) : 1.0;
      double pk[3] = {
        smoothed_ref_[0] + frac * seg_vec[0],
        smoothed_ref_[1] + frac * seg_vec[1],
        smoothed_ref_[2] + frac * seg_vec[2]
      };
      double yaw_k = wrap_near(std::atan2(pk[1], pk[0]), current_q_[0]);
      double q_nom_k[6] = {yaw_k, 0.45, 1.45, 0.0, 1.25, j6_nom};
      double yref_k[25] = {0.0};
      yref_k[0] = pk[0];
      yref_k[1] = pk[1];
      yref_k[2] = pk[2];
      yref_k[3] = 0.0;
      yref_k[4] = 0.0;
      yref_k[5] = -1.0;
      for (int i = 0; i < 6; ++i) yref_k[6 + i] = q_nom_k[i];
      yref_k[24] = 1.0;
      ocp_nlp_cost_model_set(
        capsule_->nlp_config, capsule_->nlp_dims, capsule_->nlp_in, stage, "yref", yref_k
      );
    }

    double frac_e = (dist_rem > 1e-4) ? std::min(1.0, (OCP_M0609_KINEMATIC_NMPC_41C0C9B9_N * 0.05 * v_look) / dist_rem) : 1.0;
    double pe[3] = {
      smoothed_ref_[0] + frac_e * seg_vec[0],
      smoothed_ref_[1] + frac_e * seg_vec[1],
      smoothed_ref_[2] + frac_e * seg_vec[2]
    };
    double yaw_e = wrap_near(std::atan2(pe[1], pe[0]), current_q_[0]);
    double q_nom_e[6] = {yaw_e, 0.45, 1.45, 0.0, 1.25, j6_nom};
    double yref_e[18] = {0.0};
    yref_e[0] = pe[0];
    yref_e[1] = pe[1];
    yref_e[2] = pe[2];
    yref_e[3] = 0.0;
    yref_e[4] = 0.0;
    yref_e[5] = -1.0;
    for (int i = 0; i < 6; ++i) yref_e[6 + i] = q_nom_e[i];
    ocp_nlp_cost_model_set(
      capsule_->nlp_config, capsule_->nlp_dims, capsule_->nlp_in,
      OCP_M0609_KINEMATIC_NMPC_41C0C9B9_N, "yref", yref_e
    );

    // 4. Solve 2nd-order NMPC via RTI with graceful recovery on non-zero status
    int status = ocp_m0609_kinematic_nmpc_41c0c9b9_acados_solve(capsule_);
    auto end_time = std::chrono::high_resolution_clock::now();
    double solve_time_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();

    double a_des[6];
    if (status != 0 && status != 2) {
      RCLCPP_WARN_THROTTLE(
        this->get_logger(), *this->get_clock(), 2000,
        "acados solve returned status %d (time: %.2f ms) -> flushing HPIPM memory & safe braking fallback",
        status, solve_time_ms
      );
      ocp_m0609_kinematic_nmpc_41c0c9b9_acados_reset(capsule_, 1, 0, 0, 0);
      need_warmstart_reset_ = true;
      for (int i = 0; i < 6; ++i) {
        a_des[i] = -4.0 * cmd_dq_[i];
      }
    } else {
      // 5. Extract optimal nominal acceleration a_des = u0[0..5]
      double u0[7] = {0.0};
      ocp_nlp_out_get(capsule_->nlp_config, capsule_->nlp_dims, capsule_->nlp_out, 0, "u", u0);
      for (int i = 0; i < 6; ++i) {
        a_des[i] = u0[i];
      }
    }

    // 6. 100 Hz Slack-Free Acceleration Safety Filter QP (Corollary 2, Lemma 3, Proposition 1, Runtime Monitor)
    auto qp_start = std::chrono::high_resolution_clock::now();

    std::array<std::array<double, 3>, 8> sp0{};
    std::array<std::array<std::array<double, 6>, 3>, 8> jac{};
    std::array<std::array<double, 3>, 8> jdot_dq{};
    computeAll8SpheresAndJac(current_q_, cmd_dq_, sp0, jac, jdot_dq);

    // Singularity / Manipulability Guard from TCP Jacobian jac[7]: mu = sqrt(det(J_tcp * J_tcp^T))
    double m00 = 0.0, m01 = 0.0, m02 = 0.0, m11 = 0.0, m12 = 0.0, m22 = 0.0;
    for (int k = 0; k < 6; ++k) {
      double j0 = jac[7][0][k], j1 = jac[7][1][k], j2 = jac[7][2][k];
      m00 += j0 * j0; m01 += j0 * j1; m02 += j0 * j2;
      m11 += j1 * j1; m12 += j1 * j2; m22 += j2 * j2;
    }
    double det_jjt =
      m00 * (m11 * m22 - m12 * m12) -
      m01 * (m01 * m22 - m12 * m02) +
      m02 * (m01 * m12 - m11 * m02);
    double mu_manip = std::sqrt(std::max(0.0, det_jjt));
    sing_scale_ = (mu_manip < 0.035) ? std::clamp(mu_manip / 0.035, 0.40, 1.0) : 1.0;

    double a_scale = (real_robot_mode_ ? std::max(0.35, speed_scale_) : 1.0) * sing_scale_;
    double v_ssm = std::max(0.55, ssm_scale_);
    double a_bar[6] = {4.0 * a_scale, 4.0 * a_scale, 5.0 * a_scale, 6.0 * a_scale, 6.0 * a_scale, 6.0 * a_scale};
    double v_bar[6] = {
      (real_robot_mode_ ? std::max(0.05, 0.45 * speed_scale_) : 2.2) * v_ssm,
      (real_robot_mode_ ? std::max(0.05, 0.45 * speed_scale_) : 2.2) * v_ssm,
      (real_robot_mode_ ? std::max(0.05, 0.50 * speed_scale_) : 2.5) * v_ssm,
      (real_robot_mode_ ? std::max(0.08, 0.65 * speed_scale_) : 3.0) * v_ssm,
      (real_robot_mode_ ? std::max(0.08, 0.65 * speed_scale_) : 3.0) * v_ssm,
      (real_robot_mode_ ? std::max(0.08, 0.65 * speed_scale_) : 3.0) * v_ssm
    };

    struct ActiveConstraint {
      std::array<double, 6> g;
      double rho;
      double h;
    };
    std::vector<ActiveConstraint> active_constraints;
    active_constraints.reserve(24);

    double h_min_mon = 1e9;
    double hb_min_mon = 1e9;
    double beta_eff_min = 1e9;
    bool flag_f1 = false;
    bool flag_f2 = false;

    const double delta_margin = carrying_part ? 0.006 : 0.004;
    const double beta_design = 3.5;
    const double kappa_b = 45.0;
    const double e_bar_a = 0.12;
    const double a_obs_bar = 0.25;
    const double mu_delta = 0.25;

    for (const auto& ob : active_obs) {
      if (in_precision_pick && !ob.is_hand && ob.z_top < 0.095 &&
          std::hypot(ob.x - ref_ee_pos_[0], ob.y - ref_ee_pos_[1]) < 0.12) {
        continue;
      }
      double vx_o = ob.vx;
      double vy_o = ob.vy;
      double r_o = ob.radius;
      if (in_precision_pick && !(ob.is_hand && std::hypot(vx_o, vy_o) > 0.14)) {
        double d_ref_ob = std::hypot(ref_ee_pos_[0] - ob.x, ref_ee_pos_[1] - ob.y);
        r_o = std::min(ob.radius, std::max(0.020, d_ref_ob - 0.052));
      }
      for (int s = 0; s < 8; ++s) {
        double px_s = sp0[s][0];
        double py_s = sp0[s][1];
        double pz_s = (s == 7 && carrying_part) ? (sp0[s][2] - pay_z) : sp0[s][2];
        double r_s_eff = (s >= 5) ? (kSphereRadii[s] + pay_r) : kSphereRadii[s];
        double z_c = std::clamp(pz_s, -0.02, ob.z_top);
        double dx_c = px_s - ob.x;
        double dy_c = py_s - ob.y;
        double dz_c = pz_s - z_c;
        double D = std::sqrt(dx_c * dx_c + dy_c * dy_c + dz_c * dz_c + 1e-8);
        double eta[3] = {dx_c / D, dy_c / D, dz_c / D};
        double h = D - r_s_eff - r_o - delta_margin;

        double v_s[3] = {0.0, 0.0, 0.0};
        for (int k = 0; k < 6; ++k) {
          v_s[0] += jac[s][0][k] * cmd_dq_[k];
          v_s[1] += jac[s][1][k] * cmd_dq_[k];
          v_s[2] += jac[s][2][k] * cmd_dq_[k];
        }
        double h_dot = eta[0] * (v_s[0] - vx_o) + eta[1] * (v_s[1] - vy_o) + eta[2] * v_s[2];
        double neg_hd = std::max(-h_dot, 0.0);
        double hb = h - (neg_hd * neg_hd) / (2.0 * beta_design);
        double b_req = beta_design * (1.0 - kappa_b * hb);

        std::array<double, 6> g_p{};
        double g_norm2 = 0.0;
        double beta_a = 0.0;
        for (int k = 0; k < 6; ++k) {
          g_p[k] = eta[0] * jac[s][0][k] + eta[1] * jac[s][1][k] + eta[2] * jac[s][2][k];
          g_norm2 += g_p[k] * g_p[k];
          beta_a += std::abs(g_p[k]) * a_bar[k];
        }
        double g_norm = std::sqrt(g_norm2);
        double eta_jdot = eta[0] * jdot_dq[s][0] + eta[1] * jdot_dq[s][1] + eta[2] * jdot_dq[s][2];
        double beta_eff = beta_a - g_norm * e_bar_a + eta_jdot - a_obs_bar;
        double beta_min = -beta_a;
        double rho = b_req + g_norm * e_bar_a + a_obs_bar - eta_jdot + mu_delta;

        h_min_mon = std::min(h_min_mon, h);
        hb_min_mon = std::min(hb_min_mon, hb);
        if (D < 0.65 && g_norm > 0.05) {
          beta_eff_min = std::min(beta_eff_min, beta_eff);
        }

        if (use_cbf_filter_ && !disable_avoidance_ && (rho > beta_min)) {
          if (b_req > 0.0 && beta_eff < (beta_design + mu_delta)) {
            flag_f1 = true;
          }
          if (g_norm2 > 1e-8) {
            active_constraints.push_back({g_p, rho, h});
          }
        }
      }
    }
    // Whole-Body Workcell Geofence Planes in 100 Hz QP (table floor & camera crossbar ceiling)
    if (use_cbf_filter_ && !disable_avoidance_) {
      for (int s = 0; s < 8; ++s) {
        double vz_s = 0.0;
        double g_z_norm2 = 0.0;
        double beta_a_z = 0.0;
        std::array<double, 6> g_fl{};
        for (int k = 0; k < 6; ++k) {
          g_fl[k] = jac[s][2][k];
          vz_s += g_fl[k] * cmd_dq_[k];
          g_z_norm2 += g_fl[k] * g_fl[k];
          beta_a_z += std::abs(g_fl[k]) * a_bar[k];
        }
        if (g_z_norm2 <= 1e-8) continue;
        double g_z_norm = std::sqrt(g_z_norm2);
        // Floor plane
        double z_floor = (s >= 5) ? -0.045 : 0.025;
        double h_fl = sp0[s][2] - z_floor;
        double neg_hd_fl = std::max(-vz_s, 0.0);
        double hb_fl = h_fl - (neg_hd_fl * neg_hd_fl) / (2.0 * beta_design);
        double rho_fl = beta_design * (1.0 - kappa_b * hb_fl) + g_z_norm * e_bar_a - jdot_dq[s][2] + 0.15;
        if (rho_fl > -beta_a_z) {
          active_constraints.push_back({g_fl, rho_fl, h_fl});
        }
        // Ceiling plane (D435i aluminum crossbar at z=0.72m)
        double h_cl = 0.72 - sp0[s][2];
        double hd_cl = -vz_s;
        double neg_hd_cl = std::max(-hd_cl, 0.0);
        double hb_cl = h_cl - (neg_hd_cl * neg_hd_cl) / (2.0 * beta_design);
        double rho_cl = beta_design * (1.0 - kappa_b * hb_cl) + g_z_norm * e_bar_a + jdot_dq[s][2] + 0.15;
        if (rho_cl > -beta_a_z) {
          std::array<double, 6> g_cl{};
          for (int k = 0; k < 6; ++k) g_cl[k] = -g_fl[k];
          active_constraints.push_back({g_cl, rho_cl, h_cl});
        }
      }
    }

    if (h_min_mon > 1e6) h_min_mon = 1.0;
    if (hb_min_mon > 1e6) hb_min_mon = 1.0;
    if (beta_eff_min > 1e6) beta_eff_min = beta_design + 10.0;

    double a_star[6];
    for (int i = 0; i < 6; ++i) {
      a_star[i] = std::clamp(a_des[i], -a_bar[i], a_bar[i]);
    }
    if (use_cbf_filter_ && !disable_avoidance_ && !active_constraints.empty()) {
      const size_t M = active_constraints.size();
      std::array<double, 6> x_qp{a_star[0], a_star[1], a_star[2], a_star[3], a_star[4], a_star[5]};
      std::array<double, 6> p_box{};
      std::vector<std::array<double, 6>> p_hs(M, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
      for (int it = 0; it < 60; ++it) {
        double max_chg = 0.0;
        for (size_t c = 0; c < M; ++c) {
          std::array<double, 6> z{};
          double dot_val = 0.0;
          double g2 = 0.0;
          for (int k = 0; k < 6; ++k) {
            z[k] = x_qp[k] + p_hs[c][k];
            dot_val += active_constraints[c].g[k] * z[k];
            g2 += active_constraints[c].g[k] * active_constraints[c].g[k];
          }
          std::array<double, 6> proj = z;
          if (dot_val < active_constraints[c].rho && g2 > 1e-10) {
            double alpha_p = (active_constraints[c].rho - dot_val) / g2;
            for (int k = 0; k < 6; ++k) proj[k] += alpha_p * active_constraints[c].g[k];
          }
          for (int k = 0; k < 6; ++k) {
            p_hs[c][k] = z[k] - proj[k];
            max_chg = std::max(max_chg, std::abs(proj[k] - x_qp[k]));
            x_qp[k] = proj[k];
          }
        }
        for (int k = 0; k < 6; ++k) {
          double z_b = x_qp[k] + p_box[k];
          double proj_b = std::clamp(z_b, -a_bar[k], a_bar[k]);
          p_box[k] = z_b - proj_b;
          max_chg = std::max(max_chg, std::abs(proj_b - x_qp[k]));
          x_qp[k] = proj_b;
        }
        if (max_chg < 1e-6) break;
      }
      double worst_viol = 0.0;
      size_t worst_idx = 0;
      for (size_t c = 0; c < M; ++c) {
        double lhs = 0.0;
        for (int k = 0; k < 6; ++k) lhs += active_constraints[c].g[k] * x_qp[k];
        double viol = active_constraints[c].rho - lhs;
        if (viol > worst_viol) {
          worst_viol = viol;
          worst_idx = c;
        }
      }
      if (worst_viol > 1e-3) {
        flag_f2 = true;
        for (int k = 0; k < 6; ++k) {
          double gk = active_constraints[worst_idx].g[k];
          a_star[k] = (gk >= 0.0) ? a_bar[k] : -a_bar[k];
        }
      } else {
        for (int k = 0; k < 6; ++k) a_star[k] = x_qp[k];
      }
    }
    auto qp_end = std::chrono::high_resolution_clock::now();
    double qp_ms = std::chrono::duration<double, std::milli>(qp_end - qp_start).count();

    double max_a_ratio = 0.0;
    for (int i = 0; i < 6; ++i) {
      max_a_ratio = std::max(max_a_ratio, std::abs(a_star[i]) / std::max(1e-6, a_bar[i]));
      u_smooth_[i] = cmd_dq_[i];
    }

    // Tracking Error Trip Guard (real_robot_mode_): halt cleanly if persistent hardware lag > 0.18 rad (~10.3 deg)
    if (real_robot_mode_ && interp_ready_) {
      double max_track_err = 0.0;
      for (int i = 0; i < 6; ++i) {
        max_track_err = std::max(max_track_err, std::abs(interp_q_next_[i] - current_q_[i]));
      }
      if (max_track_err > 0.18) {
        track_err_ticks_++;
        if (track_err_ticks_ >= 15) {
          for (int i = 0; i < 6; ++i) cmd_dq_[i] = 0.0;
          interp_q_next_ = current_q_;
          interp_q_prev_ = current_q_;
          has_smoothed_ref_ = false;
          track_err_ticks_ = 0;
          RCLCPP_WARN_THROTTLE(
            this->get_logger(), *this->get_clock(), 2000,
            "Tracking Error Trip Guard triggered (err=%.3f rad > 0.18 rad for >=150ms) -> resetting to current_q",
            max_track_err
          );
          return;
        }
      } else {
        track_err_ticks_ = 0;
      }
    }

    // 7. Integrate double integrator at 100 Hz (dt = 0.01 s) with tight base_q tracking & deadbeat damping
    auto vel_msg = std_msgs::msg::Float64MultiArray();
    vel_msg.data.resize(6);
    auto pos_msg = std_msgs::msg::Float64MultiArray();
    pos_msg.data.resize(6);
    double max_step = (real_robot_mode_ ? std::max(0.00005, 0.004 * speed_scale_) : 0.025) * v_ssm;
    std::vector<double> base_q = interp_ready_ ? interp_q_next_ : current_q_;
    if (interp_ready_) {
      for (int i = 0; i < 6; ++i) {
        base_q[i] = std::clamp(base_q[i], current_q_[i] - 0.03, current_q_[i] + 0.03);
      }
    }
    double err_goal = std::sqrt(
      std::pow(cur_ee_now[0] - active_ref[0], 2) +
      std::pow(cur_ee_now[1] - active_ref[1], 2) +
      std::pow(cur_ee_now[2] - active_ref[2], 2)
    );
    double max_cmd_dq = 0.0;
    for (int i = 0; i < 6; ++i) max_cmd_dq = std::max(max_cmd_dq, std::abs(cmd_dq_[i]));
    bool deadbeat_hold = (err_goal < 0.004 && max_cmd_dq < 0.06);
    bool soft_settle = (!deadbeat_hold && err_goal < 0.012 && dist_rem < 0.008 && max_cmd_dq < 0.18);

    for (int i = 0; i < 6; ++i) {
      double dq_next = std::clamp(cmd_dq_[i] + a_star[i] * dt, -v_bar[i], v_bar[i]);
      if (deadbeat_hold) dq_next *= 0.80;
      else if (soft_settle) dq_next *= 0.90;
      double dq_step = std::clamp(0.5 * (cmd_dq_[i] + dq_next) * dt, -max_step, max_step);
      cmd_dq_[i] = dq_next;
      vel_msg.data[i] = cmd_dq_[i];
      pos_msg.data[i] = base_q[i] + dq_step;
    }
    cmd_vel_pub_->publish(vel_msg);
    cmd_pos_pub_->publish(pos_msg);
    interp_q_prev_ = base_q;
    interp_q_next_ = pos_msg.data;
    interp_t0_ = this->now();
    interp_ready_ = true;
    if (real_robot_mode_) {
      publishRealServoJ100Hz(base_q, pos_msg.data, dt);
    }

    auto mon_msg = std_msgs::msg::Float64MultiArray();
    mon_msg.data = {
      h_min_mon, hb_min_mon, beta_eff_min,
      flag_f1 ? 1.0 : 0.0, flag_f2 ? 1.0 : 0.0,
      max_a_ratio, solve_time_ms, qp_ms,
      static_cast<double>(active_constraints.size()),
      ssm_scale_, std::min(2.0, min_hand_dist_),
      torque_trip_ ? 1.0 : 0.0, max_tau_spike_
    };
    safety_monitor_pub_->publish(mon_msg);

    double cur_ee[3];
    computeForwardKinematics(current_q_, cur_ee);
    auto ee_msg = geometry_msgs::msg::PoseStamped();
    ee_msg.header.stamp = this->now();
    ee_msg.header.frame_id = "base_link";
    ee_msg.pose.position.x = cur_ee[0];
    ee_msg.pose.position.y = cur_ee[1];
    ee_msg.pose.position.z = cur_ee[2];
    ee_msg.pose.orientation.w = 1.0;
    current_ee_pub_->publish(ee_msg);

    trajectory_msgs::msg::JointTrajectory traj_msg;
    traj_msg.header.stamp = this->now();
    traj_msg.joint_names = {
      "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"
    };
    trajectory_msgs::msg::JointTrajectoryPoint pt;
    pt.positions = pos_msg.data;
    pt.velocities = vel_msg.data;
    pt.time_from_start = rclcpp::Duration::from_seconds(dt);
    traj_msg.points.push_back(pt);
    cmd_traj_pub_->publish(traj_msg);

    solve_sum_ms_ += solve_time_ms;
    solve_max_ms_ = std::max(solve_max_ms_, solve_time_ms);
    solve_count_++;
    if (solve_count_ >= 100) {
      double avg_solve = solve_sum_ms_ / static_cast<double>(solve_count_);
      double avg_dt = (loop_dt_count_ > 0) ? (loop_dt_sum_ms_ / static_cast<double>(loop_dt_count_)) : 10.0;
      RCLCPP_INFO(
        this->get_logger(),
        "NMPC 100Hz | dt: %.2f ms (max %.2f) | solve: %.2f ms | qp: %.3f ms | h=%.1fmm hb=%.1fmm | ssm=%.2f | F1=%d F2=%d",
        avg_dt, loop_dt_max_ms_, avg_solve, qp_ms, h_min_mon * 1000.0, hb_min_mon * 1000.0,
        ssm_scale_, flag_f1 ? 1 : 0, flag_f2 ? 1 : 0
      );
      solve_sum_ms_ = 0.0;
      solve_max_ms_ = 0.0;
      solve_count_ = 0;
      loop_dt_sum_ms_ = 0.0;
      loop_dt_max_ms_ = 0.0;
      loop_dt_count_ = 0;
    }
  }

  static void mul4x4(const double A[16], const double B[16], double C[16])
  {
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        C[r * 4 + c] =
          A[r * 4 + 0] * B[0 * 4 + c] + A[r * 4 + 1] * B[1 * 4 + c] +
          A[r * 4 + 2] * B[2 * 4 + c] + A[r * 4 + 3] * B[3 * 4 + c];
      }
    }
  }

  static void computeAll8Spheres(const std::array<double, 6>& q, std::array<std::array<double, 3>, 8>& pts)
  {
    static const double pos[6][3] = {
      {0.0, 0.0, 0.1345}, {0.0, 0.0062, 0.0}, {0.411, 0.0, 0.0},
      {0.0, -0.368, 0.0}, {0.0, 0.0, 0.0},    {0.0, -0.121, 0.0}
    };
    static const double rpy[6][3] = {
      {0.0, 0.0, 0.0},       {0.0, -1.571, -1.571}, {0.0, 0.0, 1.571},
      {1.571, 0.0, 0.0},     {-1.571, 0.0, 0.0},    {1.571, 0.0, 0.0}
    };
    double T[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    std::array<std::array<double, 3>, 6> lpos{};
    for (int i = 0; i < 6; ++i) {
      double cr = std::cos(rpy[i][0]), sr = std::sin(rpy[i][0]);
      double cp = std::cos(rpy[i][1]), sp = std::sin(rpy[i][1]);
      double cy = std::cos(rpy[i][2]), sy = std::sin(rpy[i][2]);
      double Torig[16] = {
        cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr, pos[i][0],
        sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr, pos[i][1],
        -sp,   cp*sr,            cp*cr,            pos[i][2],
        0.0,   0.0,              0.0,              1.0
      };
      double c = std::cos(q[i]), s = std::sin(q[i]);
      double Trot[16] = {c,-s,0,0, s,c,0,0, 0,0,1,0, 0,0,0,1};
      double T1[16], T2[16];
      mul4x4(T, Torig, T1);
      mul4x4(T1, Trot, T2);
      for (int k = 0; k < 16; ++k) T[k] = T2[k];
      lpos[i] = {T[3], T[7], T[11]};
    }
    double p_tcp[3] = {T[3] + T[2] * 0.210, T[7] + T[6] * 0.210, T[11] + T[10] * 0.210};
    double x_tcp[3] = {T[0], T[4], T[8]};
    double z_tcp[3] = {T[2], T[6], T[10]};
    pts[0] = lpos[2];
    pts[1] = {0.5*(lpos[2][0]+lpos[4][0]), 0.5*(lpos[2][1]+lpos[4][1]), 0.5*(lpos[2][2]+lpos[4][2])};
    pts[2] = lpos[4];
    pts[3] = lpos[5];
    pts[4] = {0.5*(lpos[5][0]+p_tcp[0]), 0.5*(lpos[5][1]+p_tcp[1]), 0.5*(lpos[5][2]+p_tcp[2])};
    pts[5] = {p_tcp[0]+0.046*x_tcp[0]-0.015*z_tcp[0], p_tcp[1]+0.046*x_tcp[1]-0.015*z_tcp[1], p_tcp[2]+0.046*x_tcp[2]-0.015*z_tcp[2]};
    pts[6] = {p_tcp[0]-0.046*x_tcp[0]-0.015*z_tcp[0], p_tcp[1]-0.046*x_tcp[1]-0.015*z_tcp[1], p_tcp[2]-0.046*x_tcp[2]-0.015*z_tcp[2]};
    pts[7] = {p_tcp[0], p_tcp[1], p_tcp[2]};
  }

  static void computeAll8SpheresJacOnly(
    const std::array<double, 6>& q,
    std::array<std::array<std::array<double, 6>, 3>, 8>& jac)
  {
    const double eps = 1e-5;
    std::array<std::array<double, 3>, 8> p_plus{}, p_minus{};
    std::array<double, 6> qp = q, qm = q;
    for (int k = 0; k < 6; ++k) {
      qp[k] = q[k] + eps;
      qm[k] = q[k] - eps;
      computeAll8Spheres(qp, p_plus);
      computeAll8Spheres(qm, p_minus);
      qp[k] = q[k];
      qm[k] = q[k];
      for (int s = 0; s < 8; ++s) {
        for (int a = 0; a < 3; ++a) {
          jac[s][a][k] = (p_plus[s][a] - p_minus[s][a]) / (2.0 * eps);
        }
      }
    }
  }

  static void computeAll8SpheresAndJac(
    const std::vector<double>& q_vec,
    const double dq_arr[6],
    std::array<std::array<double, 3>, 8>& pts0,
    std::array<std::array<std::array<double, 6>, 3>, 8>& jac,
    std::array<std::array<double, 3>, 8>& jdot_dq)
  {
    std::array<double, 6> q{};
    for (int k = 0; k < 6; ++k) q[k] = q_vec[k];
    computeAll8Spheres(q, pts0);
    computeAll8SpheresJacOnly(q, jac);
    double dq_n2 = 0.0;
    for (int k = 0; k < 6; ++k) dq_n2 += dq_arr[k] * dq_arr[k];
    if (dq_n2 < 1e-8) {
      for (int s = 0; s < 8; ++s) jdot_dq[s] = {0.0, 0.0, 0.0};
      return;
    }
    const double dt_j = 1e-4;
    std::array<double, 6> q_adv{};
    for (int k = 0; k < 6; ++k) q_adv[k] = q[k] + dt_j * dq_arr[k];
    std::array<std::array<std::array<double, 6>, 3>, 8> jac_adv{};
    computeAll8SpheresJacOnly(q_adv, jac_adv);
    for (int s = 0; s < 8; ++s) {
      for (int a = 0; a < 3; ++a) {
        double acc = 0.0;
        for (int k = 0; k < 6; ++k) {
          acc += ((jac_adv[s][a][k] - jac[s][a][k]) / dt_j) * dq_arr[k];
        }
        jdot_dq[s][a] = acc;
      }
    }
  }

  void computeForwardKinematics(const std::vector<double>& q, double ee_pos[3])
  {
    double x_dummy[12] = {0};
    for (int i = 0; i < 6 && i < static_cast<int>(q.size()); ++i) x_dummy[i] = q[i];
    double p_dummy[21] = {0};
    double res_buf[18] = {0};
    const double* arg[2] = { x_dummy, p_dummy };
    double* res[1] = { res_buf };
    m0609_kinematic_nmpc_cost_y_e_fun(arg, res, nullptr, nullptr, nullptr);
    ee_pos[0] = res_buf[0];
    ee_pos[1] = res_buf[1];
    ee_pos[2] = res_buf[2];
  }

  ocp_m0609_kinematic_nmpc_41c0c9b9_solver_capsule* capsule_{nullptr};

  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_fallback_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr target_pose_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr target_j6_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr target_joint_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr obstacle_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr obstacle_info_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr obstacles_array_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr pick_phase_sub_;

  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_pos_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr current_ee_pub_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr cmd_traj_pub_;
  rclcpp::Publisher<dsr_msgs2::msg::ServojRtStream>::SharedPtr servoj_rt_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr safety_monitor_pub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr grip_width_sub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr grip_cmd_pub_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr speed_scale_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr estop_halt_sub_;
  rclcpp::TimerBase::SharedPtr control_timer_;

  std::vector<double> current_q_;
  std::vector<double> current_dq_;
  std::vector<double> ref_ee_pos_;
  std::vector<double> target_joint_pos_;
  double desired_j6_;
  std::vector<double> obs_pos_;
  std::vector<double> obs_vel_;
  double obs_radius_;
  double obs_z_top_;
  bool has_joint_state_;
  bool has_target_joint_;
  bool need_warmstart_reset_;
  rclcpp::Time last_obs_vel_time_;
  std::vector<NmpcObstacleItem> multi_obs_;
  bool has_multi_obs_;
  rclcpp::Time last_multi_obs_time_;
  int pick_phase_mode_;
  double payload_radius_{0.035};
  double payload_z_ext_{0.045};
  bool standoff_active_{false};
  double standoff_ref_[3]{-0.406, -0.040, 0.175};
  int standoff_clear_ticks_{0};
  double last_nominal_ref_[3]{-0.406, -0.040, 0.175};
  rclcpp::Time last_pick_phase_time_;
  rclcpp::Time last_joint_state_time_;
  double sing_scale_{1.0};
  double ssm_scale_{1.0};
  double min_hand_dist_{2.0};
  bool enable_torque_guard_{false};
  double torque_spike_thresh_nm_{18.0};
  std::array<double, 6> current_tau_{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  std::array<double, 6> tau_ema_{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  std::array<double, 6> grip_q_{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  bool has_grip_state_{false};
  double grip_target_width_mm_{85.0};
  bool has_tau_ema_{false};
  int torque_spike_ticks_{0};
  bool torque_trip_{false};
  double max_tau_spike_{0.0};
  int track_err_ticks_{0};
  bool real_robot_mode_;
  bool estop_halt_;
  bool has_real_cmd_;
  bool has_smoothed_ref_;
  double speed_scale_;
  double u_smooth_[6];
  double smoothed_ref_[3];
  double v_cart_cur_{0.0};
  bool interp_ready_;
  std::vector<double> interp_q_prev_;
  std::vector<double> interp_q_next_;
  rclcpp::Time interp_t0_;
  double cmd_dq_[6];
  bool use_cbf_filter_;
  bool disable_avoidance_;
  std::chrono::steady_clock::time_point last_loop_time_;
  bool has_last_loop_time_{false};
  double loop_dt_sum_ms_{0.0};
  double loop_dt_max_ms_{0.0};
  int loop_dt_count_{0};
  double solve_sum_ms_{0.0};
  double solve_max_ms_{0.0};
  int solve_count_{0};
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<M0609NmpcNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
