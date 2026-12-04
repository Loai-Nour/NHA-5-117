"""SIMULATED retraining step. It prints what would run and trains nothing.

Input : mlops/reports/drift_summary.json
Output: mlops/reports/retrain_dryrun.txt
"""
import json
from pathlib import Path

reports = Path('mlops/reports')
s = json.loads((reports / 'drift_summary.json').read_text())
text = '\n'.join([
    'SIMULATED RETRAINING (DRY RUN). No model was trained, registered or deployed.',
    f"Trigger: drifted share {s['drifted_share']} >= threshold {s['threshold']}",
    'Would run (not executed):',
    '  python train.py --img 640 --batch 16 --epochs 20 --data <new_data>.yaml --weights best.pt',
    '  python val.py --weights <new_best>.pt --data bdd.yaml --img 640',
    '  register and redeploy only if the new model passes evaluation (not implemented)',
]) + '\n'
(reports / 'retrain_dryrun.txt').write_text(text)
print(text)
