"""Create augmented copies of a converted YOLO dataset (letterboxed to imgsz x imgsz).

Augmentations (boxes are transformed with the image): horizontal flip, small
rotation, bbox-safe random crop, and one of low-light (darker), motion blur or
gaussian blur. Run this on TRAIN data only, never on validation or test data.

Note: YOLOv5 also applies its own augmentation while training. This script
creates the explicit 'augmented dataset' deliverable and simulates low light and
blur, which the research question is about.

Usage:
  python src/preprocess/augment.py --dataset-dir data/processed/kitti --out data/processed/kitti_aug --copies 1
"""
import argparse
import random
from pathlib import Path

import albumentations as A
import cv2

IMG_EXT = {'.png', '.jpg', '.jpeg'}


def build(imgsz, with_crop):
    steps = [
        A.LongestMaxSize(max_size=imgsz),
        A.PadIfNeeded(min_height=imgsz, min_width=imgsz, border_mode=cv2.BORDER_CONSTANT),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=10, border_mode=cv2.BORDER_CONSTANT, p=0.4),
    ]
    if with_crop:
        steps.append(A.RandomSizedBBoxSafeCrop(height=imgsz, width=imgsz, erosion_rate=0.0, p=0.3))
    steps.append(A.OneOf([
        A.RandomBrightnessContrast(brightness_limit=(-0.5, -0.2), contrast_limit=(-0.2, 0.0), p=1.0),
        A.MotionBlur(blur_limit=(5, 9), p=1.0),
        A.GaussianBlur(blur_limit=(3, 7), p=1.0),
    ], p=0.6))
    return A.Compose(steps, bbox_params=A.BboxParams(format='yolo', label_fields=['class_ids'], min_visibility=0.3, clip=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--copies', type=int, default=1)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    ds, out = Path(args.dataset_dir), Path(args.out)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    (out / 'labels').mkdir(parents=True, exist_ok=True)
    with_crop, no_crop = build(args.imgsz, True), build(args.imgsz, False)

    made = skipped = 0
    for ip in sorted(p for p in (ds / 'images').iterdir() if p.suffix.lower() in IMG_EXT):
        lp = ds / 'labels' / f'{ip.stem}.txt'
        if not lp.exists():
            continue
        im = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
        boxes, cls = [], []
        for raw in lp.read_text().splitlines():
            f = raw.split()
            if len(f) == 5:
                cls.append(int(f[0])); boxes.append([float(v) for v in f[1:]])
        for k in range(args.copies):
            tf = with_crop if boxes else no_crop
            try:
                r = tf(image=im, bboxes=boxes, class_ids=cls)
            except Exception as e:  # skip problem images but keep going
                skipped += 1
                print('skip', ip.name, type(e).__name__, str(e)[:80])
                continue
            name = f'{ip.stem}_aug{k}'
            cv2.imwrite(str(out / 'images' / f'{name}.jpg'), cv2.cvtColor(r['image'], cv2.COLOR_RGB2BGR))
            lines = [f'{int(c)} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}' for c, b in zip(r['class_ids'], r['bboxes'])]
            (out / 'labels' / f'{name}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
            made += 1
    print(f'Created {made} augmented images, skipped {skipped}.')
    print('Now run check_labels.py on the output folder.')


if __name__ == '__main__':
    main()
