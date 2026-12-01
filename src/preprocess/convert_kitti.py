"""Convert KITTI object detection labels to YOLO format with the shared classes.

Expected input (after unzipping the two KITTI downloads into one folder):
  <kitti-root>/training/image_2/000000.png ...
  <kitti-root>/training/label_2/000000.txt ...

Output:
  <out>/images/*.png   (hard links or copies)
  <out>/labels/*.txt   (YOLO: class cx cy w h, normalized)
  <out>/manifest.csv   (image, size, boxes per class)

All mapped classes are exported for every image on purpose: if each slice kept
only its own classes, other objects in the same image would become fake
background and hurt the merged model. No train/val/test split here: Member 4
creates sequence-aware splits.

Usage:
  python src/preprocess/convert_kitti.py --kitti-root data/raw/kitti --out data/processed/kitti
"""
import argparse
import csv
import os
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

from classes import CLASSES, CLASS_ID, KITTI_IGNORED, KITTI_MAP, to_yolo


def link_or_copy(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kitti-root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-images', type=int, default=0, help='0 = all')
    args = ap.parse_args()

    root, out = Path(args.kitti_root), Path(args.out)
    img_dir, lab_dir = root / 'training' / 'image_2', root / 'training' / 'label_2'
    if not img_dir.is_dir() or not lab_dir.is_dir():
        raise SystemExit(f'Expected {img_dir} and {lab_dir}. Check --kitti-root.')
    (out / 'images').mkdir(parents=True, exist_ok=True)
    (out / 'labels').mkdir(parents=True, exist_ok=True)

    label_files = sorted(lab_dir.glob('*.txt'))
    if args.max_images:
        label_files = label_files[:args.max_images]

    stats = Counter()
    unmapped = Counter()
    rows = []
    for lf in label_files:
        stem = lf.stem
        img_path = img_dir / f'{stem}.png'
        if not img_path.exists():
            stats['missing_image'] += 1
            continue
        with Image.open(img_path) as im:
            w, h = im.size
        lines, per_class = [], Counter()
        for raw in lf.read_text().splitlines():
            f = raw.split()
            if len(f) < 8:
                stats['bad_line'] += 1
                continue
            kind = f[0]
            if kind in KITTI_IGNORED:
                unmapped[kind] += 1
                continue
            if kind not in KITTI_MAP:
                unmapped[kind] += 1
                continue
            x1, y1, x2, y2 = map(float, f[4:8])
            box, status = to_yolo(x1, y1, x2, y2, w, h)
            if box is None:
                stats['degenerate'] += 1
                continue
            if status == 'clipped':
                stats['clipped'] += 1
            cls = KITTI_MAP[kind]
            lines.append(f'{CLASS_ID[cls]} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}')
            per_class[cls] += 1
        (out / 'labels' / f'{stem}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
        link_or_copy(img_path, out / 'images' / img_path.name)
        stats['images'] += 1
        stats['boxes'] += len(lines)
        rows.append([img_path.name, w, h, len(lines)] + [per_class[c] for c in CLASSES])

    with open(out / 'manifest.csv', 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['image', 'width', 'height', 'n_boxes'] + CLASSES)
        wr.writerows(rows)

    print('Done:', dict(stats))
    print('Unmapped/ignored label types (count):', dict(unmapped))
    totals = {c: sum(r[4 + i] for r in rows) for i, c in enumerate(CLASSES)}
    print('Boxes per shared class:', totals)


if __name__ == '__main__':
    main()
