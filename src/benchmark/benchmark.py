"""Speed benchmark for YOLOv5 weights (.pt or .onnx) on a recorded video.

Run from the folder that contains this file, with the yolov5 repo cloned next to it:
    python benchmark.py --weights yolov5s.pt  --video clip.mp4
    python benchmark.py --weights yolov5s.onnx --video clip.mp4
Set YOLOV5_DIR if your yolov5 clone is somewhere else.

Measures: model inference + NMS per frame (image reading and resizing are NOT counted).
Every run appends one row to speed_results.csv. Report only what this prints.
"""
import argparse
import csv
import os
import platform
import statistics
import sys
import time

sys.path.insert(0, os.environ.get("YOLOV5_DIR", "yolov5"))

import cv2
import numpy as np
import torch
from models.common import DetectMultiBackend
from utils.augmentations import letterbox
from utils.general import non_max_suppression


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--img", type=int, default=640)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--device", default="cpu", help="cpu or 0 (first GPU)")
    a = ap.parse_args()

    device = torch.device("cpu" if a.device == "cpu" else f"cuda:{a.device}")
    model = DetectMultiBackend(a.weights, device=device)
    model.warmup(imgsz=(1, 3, a.img, a.img))

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {a.video}")

    lat_ms = []
    while len(lat_ms) < a.frames:
        ok, frame = cap.read()
        if not ok:
            break
        im = letterbox(frame, a.img, stride=32, auto=False)[0]
        im = im[:, :, ::-1].transpose(2, 0, 1)
        x = torch.from_numpy(np.ascontiguousarray(im)).to(device).float() / 255
        x = x[None]
        t0 = time.perf_counter()
        pred = model(x)
        non_max_suppression(pred, 0.25, 0.45)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1000)
    cap.release()

    if not lat_ms:
        sys.exit("No frames were read from the video.")

    lat_sorted = sorted(lat_ms)
    mean = statistics.mean(lat_ms)
    p95 = lat_sorted[int(0.95 * (len(lat_sorted) - 1))]
    row = {
        "weights": os.path.basename(a.weights),
        "img": a.img,
        "device": a.device,
        "frames": len(lat_ms),
        "mean_ms": round(mean, 1),
        "median_ms": round(statistics.median(lat_ms), 1),
        "p95_ms": round(p95, 1),
        "fps": round(1000 / mean, 1),
        "machine": f"{platform.processor() or platform.machine()} / {platform.system()}",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    }
    print(row)

    new = not os.path.exists("speed_results.csv")
    with open("speed_results.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()
