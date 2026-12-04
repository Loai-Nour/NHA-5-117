"""Re-run YOLOv5 val.py with the delivered weights and compare with the README table.

Inputs : --weights best.pt, --yolov5 (YOLOv5 clone), --data-dir (holds kitti.yaml,
         bdd.yaml, bdd_day.yaml, bdd_night.yaml)
Outputs: <out>/evaluation_results.csv and <out>/evaluation_results.md
Differences above --tol are flagged. Report them; do not edit the README numbers.
"""
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

SHARED = ['pedestrian', 'cyclist', 'car', 'truck']
CLASSES = SHARED + ['bus']
# mAP@50 copied from the README results table (order: pedestrian, cyclist, car, truck, bus)
README = {
    'kitti': [0.790, 0.796, 0.937, 0.897, None],
    'bdd': [0.236, 0.077, 0.395, 0.117, 0.009],
    'bdd_day': [0.264, 0.104, 0.463, 0.138, 0.010],
    'bdd_night': [0.192, 0.034, 0.273, 0.126, 0.010],
}


def parse(log):
    """Return {class: mAP50} from the table val.py prints."""
    found = {}
    for line in log.splitlines():
        m = re.search(r'\b(%s)\s+\d+\s+\d+\s+\S+\s+\S+\s+(\S+)\s+\S+\s*$' % '|'.join(CLASSES), line)
        if m:
            found[m.group(1)] = float(m.group(2))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--yolov5', required=True)
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out', default='mlops/reports')
    ap.add_argument('--tol', type=float, default=0.01)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for split, expected in README.items():
        cmd = [sys.executable, 'val.py', '--weights', str(Path(a.weights).resolve()),
               '--data', str((Path(a.data_dir) / f'{split}.yaml').resolve()),
               '--img', '640', '--name', f'check_{split}', '--exist-ok']
        r = subprocess.run(cmd, cwd=a.yolov5, capture_output=True, text=True)
        log = r.stdout + r.stderr
        (out / f'val_{split}.log').write_text(log)
        got = parse(log)
        if r.returncode or not all(c in got for c in SHARED):
            raise SystemExit(f'val.py failed for {split}, see {out}/val_{split}.log')
        for cls, ref in zip(CLASSES, expected):
            if cls in got and ref is not None:
                rows.append([split, cls, ref, got[cls]])
        rows.append([split, 'mean of 4 shared',
                     {'kitti': 0.855, 'bdd': 0.206, 'bdd_day': 0.242, 'bdd_night': 0.156}[split],
                     round(sum(got[c] for c in SHARED) / 4, 3)])

    with open(out / 'evaluation_results.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['split', 'class', 'readme_map50', 'rerun_map50', 'difference', 'flag'])
        md = ['# Evaluation rerun (mAP@50)', '', f'Flag tolerance: {a.tol} (our own choice).', '',
              '| Split | Class | README | Rerun | Difference | Flag |', '|---|---|---|---|---|---|']
        for split, cls, ref, new in rows:
            diff = round(new - ref, 3)
            flag = 'REPORT TO LOAI' if abs(diff) > a.tol + 1e-9 else 'ok'
            w.writerow([split, cls, ref, new, diff, flag])
            md.append(f'| {split} | {cls} | {ref:.3f} | {new:.3f} | {diff:+.3f} | {flag} |')
    (out / 'evaluation_results.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
