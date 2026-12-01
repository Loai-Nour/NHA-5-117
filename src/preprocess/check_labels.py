"""Label-mapping tests and overlay images for a converted YOLO dataset.

Checks: every label line is valid (5 fields, class id in range, values in 0..1,
positive size), no duplicate boxes, every image has a label file and vice versa,
tiny boxes flagged. Draws boxes on random images so you can inspect them by eye.
Exit code 1 if any invalid box is found (the Week 1 target is zero).

Usage:
  python src/preprocess/check_labels.py --dataset-dir data/processed/kitti --n-overlays 20
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import cv2

from classes import CLASSES

COLORS = [(0, 200, 0), (0, 165, 255), (255, 120, 0), (0, 0, 255), (200, 0, 200), (0, 220, 220), (128, 128, 128)]
IMG_EXT = {'.png', '.jpg', '.jpeg'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset-dir', required=True)
    ap.add_argument('--n-overlays', type=int, default=20)
    ap.add_argument('--out', default='')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    ds = Path(args.dataset_dir)
    out = Path(args.out) if args.out else ds / 'check'
    (out / 'overlays').mkdir(parents=True, exist_ok=True)
    imgs = {p.stem: p for p in (ds / 'images').iterdir() if p.suffix.lower() in IMG_EXT}
    labs = {p.stem: p for p in (ds / 'labels').glob('*.txt')}

    problems = Counter()
    examples = {}
    per_class = Counter()
    no_label_boxes = 0

    def flag(kind, where):
        problems[kind] += 1
        examples.setdefault(kind, []).append(where)

    for stem in imgs.keys() - labs.keys():
        flag('image_without_label_file', stem)
    for stem in labs.keys() - imgs.keys():
        flag('label_file_without_image', stem)

    boxes_by_image = {}
    for stem, lp in labs.items():
        seen = set()
        boxes = []
        for i, raw in enumerate(lp.read_text().splitlines(), 1):
            f = raw.split()
            where = f'{stem}.txt line {i}'
            if len(f) != 5:
                flag('bad_field_count', where)
                continue
            try:
                c = int(f[0]); x, y, w, h = map(float, f[1:])
            except ValueError:
                flag('non_numeric', where)
                continue
            if not 0 <= c < len(CLASSES):
                flag('class_id_out_of_range', where)
                continue
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                flag('value_out_of_range', where)
                continue
            if x - w / 2 < -1e-4 or x + w / 2 > 1 + 1e-4 or y - h / 2 < -1e-4 or y + h / 2 > 1 + 1e-4:
                flag('box_outside_image', where)
                continue
            key = (c, round(x, 5), round(y, 5), round(w, 5), round(h, 5))
            if key in seen:
                flag('duplicate_box', where)
                continue
            seen.add(key)
            if w < 0.003 or h < 0.003:
                problems['tiny_box (warning)'] += 1
            per_class[CLASSES[c]] += 1
            boxes.append((c, x, y, w, h))
        boxes_by_image[stem] = boxes

    empty = sum(1 for b in boxes_by_image.values() if not b)
    invalid_keys = [k for k in problems if 'warning' not in k]
    invalid_total = sum(problems[k] for k in invalid_keys)

    # overlays
    candidates = [s for s, b in boxes_by_image.items() if b and s in imgs]
    random.Random(args.seed).shuffle(candidates)
    for stem in candidates[:args.n_overlays]:
        im = cv2.imread(str(imgs[stem]))
        if im is None:
            continue
        H, W = im.shape[:2]
        for c, x, y, w, h in boxes_by_image[stem]:
            x1, y1 = int((x - w / 2) * W), int((y - h / 2) * H)
            x2, y2 = int((x + w / 2) * W), int((y + h / 2) * H)
            col = COLORS[c % len(COLORS)]
            cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
            cv2.putText(im, CLASSES[c], (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        cv2.imwrite(str(out / 'overlays' / f'{stem}.jpg'), im)

    report = {
        'images': len(imgs), 'label_files': len(labs), 'images_with_no_boxes': empty,
        'boxes_per_class': dict(per_class), 'problems': dict(problems),
        'invalid_total': invalid_total,
        'examples': {k: v[:5] for k, v in examples.items()},
    }
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print('PASS' if invalid_total == 0 else f'FAIL: {invalid_total} invalid items. See {out / "report.json"}')
    print(f'Overlays saved in {out / "overlays"}. Open ~20 and check boxes and class names by eye.')
    raise SystemExit(0 if invalid_total == 0 else 1)


if __name__ == '__main__':
    main()
