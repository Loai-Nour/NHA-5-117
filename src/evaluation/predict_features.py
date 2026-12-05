"""Run YOLOv5 detect.py and save one row per detection, for the drift check.

Inputs : --weights, --yolov5, --source (txt file of image paths), --out CSV
Outputs: CSV with image, class_name, confidence, box_width, box_height, box_area
         (sizes are fractions of the image). Images with no detection get one row
         with an empty class_name, so detections per image stays correct.
"""
import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

NAMES = ['pedestrian', 'cyclist', 'car', 'truck', 'bus']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--yolov5', required=True)
    ap.add_argument('--source', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.45)
    a = ap.parse_args()
    images = [Path(l) for l in Path(a.source).read_text().split('\n') if l]

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, 'detect.py',
                        '--weights', str(Path(a.weights).resolve()),
                        '--source', str(Path(a.source).resolve()),
                        '--img', '640', '--conf-thres', str(a.conf), '--iou-thres', str(a.iou),
                        '--save-txt', '--save-conf', '--nosave',
                        '--project', tmp, '--name', 'pred'], cwd=a.yolov5, check=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        total = 0
        with open(a.out, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['image', 'class_name', 'confidence', 'box_width', 'box_height', 'box_area'])
            for img in images:
                txt = Path(tmp) / 'pred' / 'labels' / f'{img.stem}.txt'
                lines = txt.read_text().split('\n') if txt.exists() else []
                lines = [l for l in lines if l]
                for line in lines:
                    c, _, _, bw, bh, conf = line.split()
                    w.writerow([img.name, NAMES[int(c)], conf, bw, bh, f'{float(bw) * float(bh):.8f}'])
                    total += 1
                if not lines:
                    w.writerow([img.name, '', '', '', '', ''])
    print(f'{len(images)} images, {total} detections -> {a.out}')


if __name__ == '__main__':
    main()
