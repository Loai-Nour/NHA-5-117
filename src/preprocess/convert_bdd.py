"""Convert BDD100K detection labels (JSON) to YOLO format with the shared classes.

Expected input:
  <images-dir>/*.jpg                      e.g. bdd100k/images/100k/train
  <labels-json>                           e.g. bdd100k/labels/det_20/det_train.json
                                          (or the older bdd100k_labels_images_train.json)

Output: <out>/images, <out>/labels, <out>/manifest.csv.
The manifest keeps weather / scene / timeofday per image, which you need for the
per-condition evaluation (day vs night, weather).

BDD100K test labels are not public: use the official 'val' set (10,000 images)
as your held-out test set, and make your own validation split from 'train'.

Usage:
  python src/preprocess/convert_bdd.py --images-dir data/raw/bdd100k/images/100k/train \
      --labels-json data/raw/bdd100k/labels/det_20/det_train.json \
      --out data/processed/bdd100k_train --max-images 10000
"""
import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

from classes import BDD_IGNORED, BDD_MAP, CLASSES, CLASS_ID, to_yolo


def link_or_copy(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images-dir', required=True)
    ap.add_argument('--labels-json', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-images', type=int, default=0, help='random subset size, 0 = all')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    img_dir, out = Path(args.images_dir), Path(args.out)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    (out / 'labels').mkdir(parents=True, exist_ok=True)

    frames = json.load(open(args.labels_json, encoding='utf-8'))
    if args.max_images and len(frames) > args.max_images:
        random.Random(args.seed).shuffle(frames)
        frames = frames[:args.max_images]

    stats, unmapped, rows = Counter(), Counter(), []
    for fr in frames:
        name = fr['name']
        img_path = img_dir / name
        if not img_path.exists():
            stats['missing_image'] += 1
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        attrs = fr.get('attributes') or {}
        lines, per_class = [], Counter()
        for lb in fr.get('labels') or []:
            cat = str(lb.get('category', '')).lower()
            if 'box2d' not in lb:
                continue
            if cat in BDD_IGNORED or cat not in BDD_MAP:
                unmapped[cat] += 1
                continue
            b = lb['box2d']
            box, status = to_yolo(b['x1'], b['y1'], b['x2'], b['y2'], w, h)
            if box is None:
                stats['degenerate'] += 1
                continue
            if status == 'clipped':
                stats['clipped'] += 1
            cls = BDD_MAP[cat]
            lines.append(f'{CLASS_ID[cls]} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}')
            per_class[cls] += 1
        stem = Path(name).stem
        (out / 'labels' / f'{stem}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
        link_or_copy(img_path, out / 'images' / img_path.name)
        stats['images'] += 1
        stats['boxes'] += len(lines)
        rows.append([img_path.name, w, h, attrs.get('weather', ''), attrs.get('scene', ''),
                     attrs.get('timeofday', ''), len(lines)] + [per_class[c] for c in CLASSES])

    with open(out / 'manifest.csv', 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['image', 'width', 'height', 'weather', 'scene', 'timeofday', 'n_boxes'] + CLASSES)
        wr.writerows(rows)

    print('Done:', dict(stats))
    print('Unmapped/ignored categories (count):', dict(unmapped))
    totals = {c: sum(r[7 + i] for r in rows) for i, c in enumerate(CLASSES)}
    print('Boxes per shared class:', totals)


if __name__ == '__main__':
    main()
