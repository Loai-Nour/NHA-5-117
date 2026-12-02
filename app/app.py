"""Streamlit demo: replays a recorded driving video frame by frame through YOLOv5 (.onnx or .pt).

Run:  streamlit run app.py
Needs the yolov5 repo cloned next to this file (or set YOLOV5_DIR).
"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.environ.get("YOLOV5_DIR", "yolov5"))

import cv2
import numpy as np
import streamlit as st
import torch
from models.common import DetectMultiBackend
from utils.augmentations import letterbox
from utils.general import non_max_suppression, scale_boxes

IMG = 640

st.set_page_config(page_title="Object Detection Demo", layout="wide")
st.title("Real-Time Object Detection for Autonomous Vehicles")
st.caption("Replays a recorded video as a simulated camera stream. No live camera.")

weights = st.sidebar.text_input("Weights file (.onnx or .pt)", "best.onnx")
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05)
iou = st.sidebar.slider("NMS IoU threshold", 0.1, 0.9, 0.45, 0.05)
video_file = st.file_uploader("Upload a driving video", type=["mp4", "avi", "mov", "mkv"])


@st.cache_resource
def load_model(path):
    return DetectMultiBackend(path, device=torch.device("cpu"))


def color_for(i):
    rng = np.random.default_rng(i + 7)
    return tuple(int(v) for v in rng.integers(60, 255, 3))


if video_file and st.button("Run detection"):
    if not os.path.exists(weights):
        st.error(f"Weights file not found: {weights}")
        st.stop()

    model = load_model(weights)
    names = model.names
    # Team class order (data.yaml): 0 pedestrian, 1 cyclist, 2 car, 3 truck, 4 bus
    if len(names) == 5 and all(str(v).isdigit() for v in (names.values() if isinstance(names, dict) else names)):
        names = dict(enumerate(["pedestrian", "cyclist", "car", "truck", "bus"]))

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.write(video_file.read())
    tmp.flush()
    cap = cv2.VideoCapture(tmp.name)

    frame_slot = st.empty()
    stats_slot = st.empty()
    lat_list = []

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        im = letterbox(frame, IMG, stride=32, auto=False)[0]
        im = im[:, :, ::-1].transpose(2, 0, 1)
        x = torch.from_numpy(np.ascontiguousarray(im)).float() / 255
        pred = non_max_suppression(model(x[None]), conf, iou)[0]
        lat = (time.perf_counter() - t0) * 1000
        lat_list.append(lat)

        n = 0
        if len(pred):
            pred[:, :4] = scale_boxes(x.shape[1:], pred[:, :4], frame.shape).round()
            for *xyxy, c, cls in pred.tolist():
                x1, y1, x2, y2 = map(int, xyxy)
                col = color_for(int(cls))
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                cv2.putText(frame, f"{names[int(cls)]} {c:.2f}", (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
                n += 1

        frame_slot.image(frame[:, :, ::-1], channels="RGB", use_container_width=True)
        mean = sum(lat_list) / len(lat_list)
        stats_slot.markdown(
            f"**Objects in frame:** {n} &nbsp;|&nbsp; **Latency:** {lat:.0f} ms "
            f"&nbsp;|&nbsp; **Average FPS (model only):** {1000 / mean:.1f}"
        )

    cap.release()
    st.success(f"Done. {len(lat_list)} frames processed.")
