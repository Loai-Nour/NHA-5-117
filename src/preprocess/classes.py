"""Shared class list and dataset label mappings.

KEEP THIS IDENTICAL TO MEMBER 4'S MAPPING TABLE. Class ids must never change
once training starts, because every dataset and model uses these ids.
"""

# id = position in this list. 'obstacle' has NO source in KITTI or BDD100K.
# Keep it last so dropping it later does not change the other ids.
CLASSES = ['pedestrian', 'cyclist', 'car', 'truck', 'bus', 'traffic_sign', 'obstacle']
CLASS_ID = {name: i for i, name in enumerate(CLASSES)}

# KITTI object detection labels -> shared classes
KITTI_MAP = {
    'Pedestrian': 'pedestrian',
    'Person_sitting': 'pedestrian',
    'Cyclist': 'cyclist',      # KITTI box covers rider + bicycle
    'Car': 'car',
    'Van': 'car',
    'Truck': 'truck',
}
KITTI_IGNORED = {'Tram', 'Misc', 'DontCare'}

# BDD100K detection labels -> shared classes (handles both naming versions)
BDD_MAP = {
    'pedestrian': 'pedestrian', 'person': 'pedestrian',
    'rider': 'cyclist',        # BDD box covers the PERSON only (bike is a separate box)
    'car': 'car',
    'truck': 'truck',
    'bus': 'bus',
    'traffic sign': 'traffic_sign',
}
BDD_IGNORED = {'bicycle', 'bike', 'motorcycle', 'motor', 'train', 'traffic light'}


def to_yolo(x1, y1, x2, y2, img_w, img_h, min_size=1.0):
    """Pixel corner box -> normalized YOLO (cx, cy, w, h).

    Returns (box_or_None, status). status is 'ok', 'clipped' (box stuck out of
    the image and was clipped) or 'degenerate' (too small or inverted, dropped).
    """
    status = 'ok'
    cx1, cy1 = max(0.0, x1), max(0.0, y1)
    cx2, cy2 = min(float(img_w), x2), min(float(img_h), y2)
    if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
        status = 'clipped'
    w, h = cx2 - cx1, cy2 - cy1
    if w < min_size or h < min_size:
        return None, 'degenerate'
    return ((cx1 + cx2) / 2 / img_w, (cy1 + cy2) / 2 / img_h, w / img_w, h / img_h), status
