"""Rebuild the evaluation splits of the saved Kaggle run (notebook cell 14).

Inputs : --processed (folder with kitti/ and bdd100k_val/ made by the converters),
         --manifest (manifest.csv of the 1,000 image BDD subset, from the team Drive)
Outputs: list files, four data yaml files in --out
Note   : removes class ids 5 and 6 from the label files, as the notebook does.
"""
import argparse
import csv
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--processed', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    P, out = Path(a.processed).resolve(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for d in ['kitti', 'bdd100k_val']:
        for f in (P / d / 'labels').glob('*.txt'):
            keep = [l for l in f.read_text().splitlines() if l and int(l.split()[0]) < 5]
            f.write_text('\n'.join(keep) + ('\n' if keep else ''))

    k = sorted(x.name for x in (P / 'kitti' / 'images').iterdir())
    if len(k) != 7481:
        print(f'WARNING: {len(k)} KITTI images, the saved run used 7481, so the split will differ')
    random.seed(0)
    random.shuffle(k)

    with open(a.manifest, newline='') as fh:
        m = list(csv.DictReader(fh))
    bdd_all = sorted(x.name for x in (P / 'bdd100k_val' / 'images').iterdir())
    lists = {
        'kitti': ('kitti', k[3000:3500]),
        'bdd': ('bdd100k_val', bdd_all),
        'bdd_day': ('bdd100k_val', [r['image'] for r in m if r['timeofday'] == 'daytime']),
        'bdd_night': ('bdd100k_val', [r['image'] for r in m if r['timeofday'] == 'night']),
        'bdd_subset': ('bdd100k_val', [r['image'] for r in m]),
    }
    names = 'names: {0: pedestrian, 1: cyclist, 2: car, 3: truck, 4: bus}\n'
    for tag, (d, imgs) in lists.items():
        lst = P / d / f'list_{tag}.txt'
        lst.write_text(''.join(f'./images/{n}\n' for n in imgs))
        (out / f'{tag}.yaml').write_text(f'path: {P / d}\ntrain: {lst.name}\nval: {lst.name}\n{names}')
        (out / f'{tag}.txt').write_text(''.join(f'{P / d / "images" / n}\n' for n in imgs))
        print(f'{tag}: {len(imgs)} images')


if __name__ == '__main__':
    main()
