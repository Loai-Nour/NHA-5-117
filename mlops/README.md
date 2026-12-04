# MLOps: evaluation and drift check

Retraining in this folder is **SIMULATED**. No model is trained, registered or deployed.

Run from the repository root. The simplest way is `notebooks/eval_drift_kaggle.ipynb`.

```
python src/evaluation/prepare_splits.py --processed <processed> --manifest <manifest.csv> --out <splits>
python src/evaluation/evaluate.py --weights best.pt --yolov5 <yolov5> --data-dir <splits>
python src/evaluation/predict_features.py --weights best.pt --yolov5 <yolov5> --source <splits>/kitti.txt --out mlops/inputs/kitti_predictions.csv
python src/evaluation/predict_features.py --weights best.pt --yolov5 <yolov5> --source <splits>/bdd_subset.txt --out mlops/inputs/bdd_predictions.csv
pip install -r mlops/requirements.txt
python mlops/drift_check.py
```

`mlops/inputs/` holds model outputs only (no images, labels or weights). The GitHub Actions
workflow `.github/workflows/drift-check.yml` reads these two files, so it fails until they
are committed. It needs no AWS keys or secrets.
