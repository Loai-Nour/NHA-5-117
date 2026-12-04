"""Evidently drift check: KITTI predictions (reference) vs BDD100K predictions (current).

Inputs : --reference and --current CSVs from src/evaluation/predict_features.py
Outputs: <out>/drift_boxes.html, drift_images.html, drift_summary.json, drift_results.md
Compared per detection: class, confidence, box width, height, area.
Compared per image    : number of detections, mean confidence.
Drift is declared when the share of drifted columns is >= --threshold.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

BOX_COLS = ['class_name', 'confidence', 'box_width', 'box_height', 'box_area']


def tables(df):
    boxes = df.dropna(subset=['class_name'])[BOX_COLS]
    per_image = df.groupby('image').agg(detections=('class_name', 'count'),
                                        mean_confidence=('confidence', 'mean'))
    per_image['mean_confidence'] = per_image['mean_confidence'].fillna(0.0)
    return boxes.reset_index(drop=True), per_image.reset_index(drop=True)


def run(ref, cur, threshold, html=None):
    columns = []
    for name, r, c in zip(['boxes', 'images'], tables(ref), tables(cur)):
        if r.empty or c.empty:
            raise SystemExit(f'No {name} rows to compare')
        snap = Report([DataDriftPreset(num_method='wasserstein', cat_method='jensenshannon',
                                         num_threshold=0.1, cat_threshold=0.1)]).run(current_data=c, reference_data=r)
        if html:
            snap.save_html(str(html / f'drift_{name}.html'))
        for m in snap.dict()['metrics']:
            cfg = m['config']
            if cfg['type'].endswith(':ValueDrift'):
                # both methods are forced to distances: larger means more drift
                if not any(k in cfg['method'].lower() for k in ('wasserstein', 'jensen')):
                    raise SystemExit(f"Unexpected drift method {cfg['method']}: check the rule")
                score = float(m['value'])
                columns.append({'table': name, 'column': cfg['column'], 'method': cfg['method'],
                                'score': round(score, 4), 'column_threshold': cfg['threshold'],
                                'drifted': bool(score >= cfg['threshold'])})
    share = sum(c['drifted'] for c in columns) / len(columns)
    return {'columns': columns, 'drifted_share': round(share, 4), 'threshold': threshold,
            'drift_detected': bool(share >= threshold)}


def describe(df):
    boxes, imgs = tables(df)
    return {'images': len(imgs), 'detections': len(boxes),
            'detections_per_image': round(float(imgs['detections'].mean()), 2),
            'median_confidence': round(float(boxes['confidence'].median()), 3),
            'median_box_area': round(float(boxes['box_area'].median()), 5),
            **{f'share_{k}': round(float(v), 3)
               for k, v in boxes['class_name'].value_counts(normalize=True).items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reference', default='mlops/inputs/kitti_predictions.csv')
    ap.add_argument('--current', default='mlops/inputs/bdd_predictions.csv')
    ap.add_argument('--out', default='mlops/reports')
    ap.add_argument('--threshold', type=float, default=0.5)
    a = ap.parse_args()
    for p in (a.reference, a.current):
        if not Path(p).exists():
            raise SystemExit(f'Missing {p}. Create it with src/evaluation/predict_features.py')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ref, cur = pd.read_csv(a.reference), pd.read_csv(a.current)

    result = run(ref, cur, a.threshold, html=out)
    # Control: KITTI against KITTI (random halves, split by image). Should show no drift.
    imgs = np.random.default_rng(0).permutation(ref['image'].unique())
    half = set(imgs[:len(imgs) // 2])
    control = run(ref[ref['image'].isin(half)], ref[~ref['image'].isin(half)], a.threshold)
    result['control_kitti_halves'] = control
    result['stats'] = {'kitti': describe(ref), 'bdd100k': describe(cur)}
    (out / 'drift_summary.json').write_text(json.dumps(result, indent=2) + '\n')

    md = ['# Drift results: KITTI (reference) vs BDD100K (current)', '',
          '| Table | Column | Method | Score | Column threshold | Drifted | Control score |',
          '|---|---|---|---|---|---|---|']
    for c, k in zip(result['columns'], control['columns']):
        md.append(f"| {c['table']} | {c['column']} | {c['method']} | {c['score']} | "
                  f"{c['column_threshold']} | {'yes' if c['drifted'] else 'no'} | {k['score']} |")
    md += ['', f"Drifted share: {result['drifted_share']} (threshold {a.threshold}). "
           f"Drift detected: {'yes' if result['drift_detected'] else 'no'}.",
           f"Control (KITTI vs KITTI) drifted share: {control['drifted_share']}. "
           f"Drift detected: {'yes' if control['drift_detected'] else 'no'}.",
           '', '| Statistic | KITTI | BDD100K |', '|---|---|---|']
    k, b = result['stats']['kitti'], result['stats']['bdd100k']
    for key in dict.fromkeys([*k, *b]):
        md.append(f"| {key} | {k.get(key, 0)} | {b.get(key, 0)} |")
    (out / 'drift_results.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))

    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'], 'a') as fh:
            fh.write(f"drift={'true' if result['drift_detected'] else 'false'}\n")


if __name__ == '__main__':
    main()
