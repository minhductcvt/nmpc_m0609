# Ghi chú Hiệu chuẩn Camera Eye-to-Hand (Doosan M0609 + RealSense D435i)

## 1. Công cụ hiện có (4 điểm Kabsch SVD)
- Script: `scripts/calibrate_camera_4pts.py`
- File đầu ra: `config/real_camera_extrinsics.yaml`
- Sau khi chạy xong cần cập nhật `x, y, z, roll, pitch, yaw` vào `calibrated_tf_node` trong `launch/real_vision.launch.py` và chạy `colcon build --packages-select dsr_m0609_nmpc`.

## 2. Các phương án hiệu chuẩn tự động (để triển khai sau)
1. **Cách 1 — Kẹp 1 mã ArUco trên đầu kẹp + `cv2.calibrateHandEye` (Khuyên dùng, sai số ~1–2 mm):**
   - In 1 mã ArUco (`5×5 cm` hoặc `6×6 cm`) dán lên bìa cứng, kẹp giữa 2 ngón Robotiq 2F-85.
   - Robot tự chạy qua 10–15 tư thế (đổi cả `X, Y, Z` và góc cổ tay `J4/J5/J6`).
   - OpenCV bắt góc marker mức sub-pixel và giải `cv2.calibrateHandEye()` → tự xuất `real_camera_extrinsics.yaml`.
2. **Cách 2 — Dán cố định 4 mã ArUco ở 4 góc bàn trắng (Tự hiệu chuẩn 1 giây khi xê dịch camera):**
   - Đo tọa độ 4 góc bàn theo `base_link` 1 lần duy nhất.
   - Mỗi lần di chuyển camera, chạy 1 lệnh đọc 4 mã ArUco trên bàn để cập nhật lại extrinsic mà không cần bật robot.
3. **Cách 3 — Kẹp chấm màu/viên bi tròn + lấy mẫu 10–12 điểm 3D tự động (Kabsch SVD):**
   - Không cần in ArUco, không cần chạm tay hay click chuột; sai số ~2–4 mm.
