# MLOps report: Real Time Object Detection for Autonomous Vehicles

## 1. Summary

The delivered model is a plain YOLOv5s with 5 classes (pedestrian, cyclist, car, truck, bus), trained on KITTI and tested on BDD100K. The MLOps part is an offline evaluation, an Evidently drift check and a GitHub Actions workflow whose retraining step is **SIMULATED**.

## 2. What exists

| Item | Status | Where |
|---|---|---|
| Training (run A: 3,000 KITTI images, 20 epochs, 640 px, batch 16, Tesla T4 on Kaggle) | Implemented | notebooks/notebook.ipynb |
| ONNX export and CPU speed test | Implemented | README |
| Evaluation rerun script | Implemented | src/evaluation/evaluate.py |
| Evidently drift check | Implemented | mlops/drift_check.py |
| GitHub Actions drift workflow | Implemented | .github/workflows/drift-check.yml |
| Retraining triggered by drift | **SIMULATED** (dry run, prints commands only) | mlops/retrain_dryrun.py |

## 3. Results from the original run (source: README)

| Split | Images | Mean mAP@50 of pedestrian, cyclist, car, truck |
|---|---|---|
| KITTI val | 500 | 0.855 |
| BDD100K val | 10,000 | 0.206 |
| BDD100K day (subset) | 566 | 0.242 |
| BDD100K night (subset) | 366 | 0.156 |

The drop from KITTI to BDD100K is about 76% (relative). ONNX speed was 73.6 ms per image (13.6 FPS) on a Kaggle CPU, forward pass only, on random input.

### Evaluation rerun

The same weights were evaluated again on Kaggle with `src/evaluation/evaluate.py`. All values match the README within 0.004 mAP@50, so no value was flagged (tolerance 0.01). The rerun means were 0.854 (KITTI), 0.206 (BDD100K), 0.242 (day) and 0.156 (night). Day and night use the manifest values `daytime` and `night`. Full table: `mlops/reports/evaluation_results.md`.

## 4. Drift check

* Reference: model predictions on the 500 KITTI val images. Current: predictions on the 1,000 image BDD100K subset listed in manifest.csv.
* Predictions use confidence 0.25 and NMS IoU 0.45 (YOLOv5 detect defaults).
* Compared per detection: class, confidence, box width, box height, box area (sizes as fractions of the image).
* Compared per image: number of detections and mean confidence (0 when nothing is detected).
* Method: Evidently 0.7.23. Wasserstein (normed) distance for numeric columns and Jensen Shannon distance for categorical columns. Evidently picks the column type, so the method used for each column is listed in the results.
* Column threshold: 0.1. Dataset threshold: drift when at least 0.5 of the 7 columns drift. Both are the usual Evidently defaults, not values tuned on this project.
* Control: KITTI predictions split into two random halves by image (seed 0). This shows what the same check reports when the domain does not change.
### Drift results

| Column | Level | Score | Drifted | Control score |
|---|---|---|---|---|
| confidence | detection | 0.355 | yes | 0.044 |
| box width | detection | 0.416 | yes | 0.052 |
| box height | detection | 0.288 | yes | 0.033 |
| box area | detection | 0.068 | no | 0.033 |
| class | detection | 0.087 | no | 0.030 |
| detections per image | image | 0.196 | yes | 0.112 |
| mean confidence | image | 1.550 | yes | 0.150 |

5 of 7 columns drifted (share 0.71, threshold 0.5), so drift was detected. The control had 2 of 7 (share 0.29), so no drift was declared.

| Statistic | KITTI | BDD100K |
|---|---|---|
| Images | 500 | 1,000 |
| Detections | 2,645 | 4,588 |
| Detections per image | 5.29 | 4.59 |
| Median confidence | 0.839 | 0.752 |
| Share car | 81.8% | 89.2% |
| Share pedestrian | 10.9% | 7.9% |
| Share cyclist | 4.4% | 1.3% |
| Share truck | 2.9% | 1.6% |

No bus was predicted on either set at confidence 0.25.

What this shows: on BDD100K the model predicts with lower confidence, finds fewer objects per image and predicts a larger share of cars.

Caution: in the control, both image level columns also passed the 0.1 column threshold although the domain was the same. The 0.1 threshold is therefore noisy for these two columns on small samples (250 images per half). The detection level columns stayed below 0.1 in the control.

Files: `mlops/reports/drift_results.md` and `drift_summary.json`. The HTML reports are created by running the check.

Drift in predictions shows that the model behaves differently on the two datasets. It does not by itself show lower accuracy or name the cause.

## 5. Workflow

Trigger: manual run, or a pull request that changes the MLOps files. Steps: install pinned packages, run the drift check on the saved prediction files, run the **SIMULATED** retraining step only if drift is detected, upload the reports. It does not run the model, use new data, call AWS or need secrets.

## 6. Not done

* Real retraining, model registry (MLflow), redeployment and rollback.
* Live inference logging, CloudWatch, scheduled monitoring.
* The full AWS pipeline (S3, SageMaker training and endpoint, Glue, Athena, Step Functions).
* ECA and SE attention, traffic sign and obstacle classes.
* Fine tuning on BDD100K (run B).
* Accuracy test of the ONNX model and speed test on a laptop GPU.

## 7. Limitations

* Splits are not sequence aware, so KITTI numbers are probably optimistic.
* Small BDD subset for day and night: 68 cyclist boxes (47 day, 15 night) and 78 night trucks, so those values are very noisy.
* Single run, single seed, no confidence intervals.
* Bus is not in KITTI, so it is left out of the 4 class mean.
* Label definitions differ between datasets (cyclist or rider, and van counted as car in KITTI).
* The drift check compares two fixed datasets once. It is not a monitor of a running system.
