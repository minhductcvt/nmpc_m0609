#!/usr/bin/env python3
"""
Train YOLO11s-Seg (v3) on the 465-image, 10-class D435i dataset (yolo_seg_v3)
and export best weights to models/m0609_seg_v3.pt.

Usage:
  ~/yolo_env/bin/python /home/minhduc/ros2_ws/src/dsr_m0609_nmpc/scripts/train_yolo_v3.py
"""

import os
import shutil
import torch
from ultralytics import YOLO

DATA_YAML = "/home/minhduc/ros2_ws/yolo_dataset_v3/yolo_seg_v3/data.yaml"
LOCAL_YAML = "/home/minhduc/ros2_ws/yolo_dataset_v3/yolo_seg_v3/data_local.yaml"
PROJECT_DIR = "/home/minhduc/ros2_ws/yolo_runs"
RUN_NAME = "m0609_seg_v3"
OUT_WEIGHTS = "/home/minhduc/ros2_ws/src/dsr_m0609_nmpc/models/m0609_seg_v3.pt"


def main():
    dev = 0 if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[INFO] Training YOLO11s-Seg on device={dev} ({gpu_name})")

    # Build local YAML with explicit absolute dataset root so ultralytics resolves regardless of CWD
    with open(DATA_YAML, "r", encoding="utf-8") as f:
        yaml_txt = f.read()
    ds_root = os.path.dirname(DATA_YAML)
    yaml_txt_local = yaml_txt.replace("path: .", f"path: {ds_root}", 1)
    with open(LOCAL_YAML, "w", encoding="utf-8") as f:
        f.write(yaml_txt_local)

    model = YOLO("yolo11s-seg.pt")
    model.train(
        data=LOCAL_YAML,
        imgsz=640,
        epochs=100,
        batch=16,
        patience=25,
        device=dev,
        workers=4,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        copy_paste=0.25,
        close_mosaic=15,
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=True,
        verbose=True,
    )

    best_pt = os.path.join(PROJECT_DIR, RUN_NAME, "weights", "best.pt")
    os.makedirs(os.path.dirname(OUT_WEIGHTS), exist_ok=True)
    shutil.copy2(best_pt, OUT_WEIGHTS)
    print(f"[INFO] Copied best weights -> {OUT_WEIGHTS}")

    print("\n=== Validation Metrics (best.pt) ===")
    best_model = YOLO(OUT_WEIGHTS)
    metrics = best_model.val(data=LOCAL_YAML, imgsz=640, device=dev, verbose=False)
    print(f"Box  mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f} | P: {metrics.box.mp:.4f} | R: {metrics.box.mr:.4f}")
    print(f"Mask mAP50: {metrics.seg.map50:.4f} | mAP50-95: {metrics.seg.map:.4f} | P: {metrics.seg.mp:.4f} | R: {metrics.seg.mr:.4f}")
    print("\nPer-class Mask mAP50 / Box mAP50:")
    names = best_model.names
    for idx, cls_name in names.items():
        bm = float(metrics.box.ap50[idx]) if idx < len(metrics.box.ap50) else 0.0
        mm = float(metrics.seg.ap50[idx]) if idx < len(metrics.seg.ap50) else 0.0
        print(f"  [{idx}] {cls_name:18s}: Box mAP50={bm:.4f} | Mask mAP50={mm:.4f}")


if __name__ == "__main__":
    main()
