# Ghi chú Kết nối & Triển khai Robot Thật (Doosan M0609 + Robotiq 2F-85 + D435I)

> Tài liệu này lưu lại trạng thái hệ thống đã kiểm tra thực tế trên máy để khi nào quay lại kết nối robot thật sẽ thực hiện tiếp ngay từ đây.

---

## 1. Hiện trạng kết nối đã kiểm tra trên máy (`2026-11-30`)
- **Mạng LAN (`enp110s0`)**: đang `DOWN` / `unavailable` (chưa cắm cáp Ethernet vào tủ Doosan). Máy chỉ đang dùng Wi-Fi `wlp0s20f3` (`192.168.110.26/24`).
- **USB-to-RS485 (Robotiq 2F-85)**: chưa cắm (`NO_TTY` — không có `/dev/ttyUSB*`). User `minhduc` **đã có sẵn quyền `dialout`**.
- **Driver ROS 2 đã build sẵn trong `~/ros2_ws/install/`**:
  - Doosan: `dsr_bringup2`, `dsr_controller2`, `dsr_hardware2`, `dsr_msgs2`, `dsr_realtime_control`.
  - Robotiq: `robotiq_driver`, `robotiq_controllers`, `robotiq_description`, `robotiq_hardware_tests`.
- **Chế độ GUI hiện tại**: `dsr_teach_pendant_gui.py` (Tab 6 & Tab 3) đã tách sẵn 3 chế độ:
  - `Sim Gazebo` (`gazebo` + `m0609_nmpc_node` + `dsr_vision_node` sim)
  - `Hybrid: Cam Thật D435I → Robot Gazebo` (`real_vision.launch.py` 30 FPS + sync vật cản & phôi vào Gazebo/NMPC)
  - `Real Robot + Camera Thật` (`real_vision.launch.py`, tắt Gazebo)

---

## 2. Kết quả kiểm tra an toàn Driver Doosan (`dsr_bringup2` / `dsr_hardware2`)
Đã kiểm tra trực tiếp trong `src/doosan-robot2/dsr_hardware2/src/dsr_hw_interface2.cpp` và `dsr_controller2.cpp`:
- **Robot KHÔNG tự quay về `[0, 0, 0, 0, 0, 0]`** khi chỉ bật `dsr_bringup2_rviz.launch.py mode:=real` (miễn là **KHÔNG** bật `m0609_nmpc_node` hay controller phát lệnh khớp khác), vì:
  - `joint_position_command_` và `pre_joint_position_command_` cùng khởi tạo bằng `0` → `positionCommandRunning(...)` trả `false` → `write()` không gọi `servoj_rt(...)`.
  - `dsr_bringup2_rviz.launch.py` chỉ spawn `joint_state_broadcaster` và `dsr_controller2`, trong đó `RobotController::update()` chỉ `return OK;`.
- **Những gì `DRHWInterface::on_init()` VẪN TỰ LÀM khi mở kết nối**:
  1. Gọi `ManageAccessControl(MANAGE_ACCESS_CONTROL_FORCE_REQUEST)` (chiếm quyền điều khiển từ Teach Pendant).
  2. Gọi `CONTROL_SERVO_ON` (nếu robot đang tắt servo sẽ tự đóng servo; lúc phanh nhả ra có thể nhún nhẹ 1–2 mm).
  3. Chuyển robot sang `ROBOT_MODE_AUTONOMOUS` và mở luồng RT UDP cổng `12347`.

---

## 3. Checklist các bước khi quay lại làm phần Robot Thật

### Bước A — Kiểm tra kết nối Doosan M0609 (An toàn tuyệt đối, CHƯA chạy NMPC)
1. Cắm cáp LAN từ cổng `enp110s0` vào tủ điều khiển M0609, đặt IP tĩnh cùng dải mạng robot (thường Doosan mặc định `192.168.137.100`, laptop đặt `192.168.137.50/24`).
2. Test `ping -c 3 <IP_ROBOT>` và cổng `12345` (TCP) / `12347` (UDP).
3. *(Khuyên làm trước khi chạy `dsr_bringup2`)* Viết một script **Read-Only** nhỏ qua `DRFLEx` chỉ gọi `open_connection` + `GetCurrentPose()` / `GetRobotState()` để đọc 6 góc khớp mà **không bật `SERVO_ON` / không đổi sang `AUTONOMOUS`**.
4. Sau đó mới test `ros2 launch dsr_bringup2 dsr_bringup2_rviz.launch.py mode:=real model:=m0609 host:=<IP_ROBOT> port:=12345` (tuyệt đối chưa chạy `m0609_nmpc_node`), rồi đọc `ros2 topic echo /dsr01/joint_states --once`.

### Bước B — Kiểm tra kết nối Robotiq 2F-85
- **Nếu cắm USB-RS485 vào laptop**: kiểm tra `ls -l /dev/ttyUSB*` rồi test `ros2 launch robotiq_description robotiq_control.launch.py com_port:=/dev/ttyUSB0`.
- **Nếu đấu qua cổ tay/tủ Doosan (Modbus / Tool RS485)**: viết node cầu nối đóng/mở tay kẹp qua service serial của `dsr_msgs2`.

### Bước C — Hiệu chuẩn Camera ↔ Robot thật (`Eye-to-Hand Calibration`)
- Hiện `launch/real_vision.launch.py` đang dùng TF ước lượng `(0.45, 0.0, 1.13)` cho `base_link -> camera_link`.
- Trước khi cho robot thật chạy theo camera, cần:
  1. Đo lại **TCP offset thật** từ mặt bích J6 đến đầu ngón Robotiq 2F-85 (hiện FK/NMPC đang giả sử `0.1884 m = 0.0256 m SVM + 0.1628 m Robotiq 2F-85`).
  2. Hiệu chuẩn `base_link -> camera_color_optical_frame` (ArUco trên cổ tay hoặc chạm mũi TCP thật vào 4 điểm mốc trên bàn gỗ để giải Kabsch/PnP), lưu vào `config/real_camera_extrinsics.yaml`.

### Bước D — Ghép nối & Giới hạn an toàn cho NMPC + Robotiq thật
1. Nối `src/dsr_m0609_nmpc/src/m0609_nmpc_node.cpp` sang controller thật dưới namespace `/dsr01` (hoặc `servoj_rt` / `dsr_position_controller`), đọc `/dsr01/joint_states`.
2. **Giảm giới hạn tốc độ bước khớp** ở dòng 457 `m0609_nmpc_node.cpp` từ `±0.045 rad / 20ms` (~130 °/s) xuống `±0.008–0.012 rad / 20ms` (~25–35 °/s) cho các lần chạy đầu.
3. Nối lệnh tay kẹp trong `dsr_teach_pendant_gui.py` từ `/gripper_position_controller/commands` sang `ros2_robotiq_gripper` (1 khớp + lực kẹp).
4. Test không tải trên cao (cách mặt bàn gỗ >= 10 cm, tay đặt sẵn nút E-STOP) trước khi gắp phôi thật.
