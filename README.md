# Real-Time Object Detection for Autonomous Vehicles

DEPI graduation project - AI & Data Science track (AWS Machine Learning), Round 5.
Advisor: Eng. Randa

A lightweight YOLOv5s detector with ECA and SE channel attention (PyTorch) for pedestrians, cyclists, vehicles, traffic signs and obstacles. The pipeline runs on AWS: datasets in Amazon S3, training on Amazon SageMaker, the final ONNX model on a SageMaker endpoint, and a drift-triggered retraining loop.

**Research question:** the base paper ([1], see References) reports 98.4% mAP@50 on KITTI for a vehicle-only model but a drop on BDD100K in low light, blur and occlusion. How big is the drop per class and per condition, and do augmentation and fine-tuning reduce it?

Status: first results are in (see [Results](#results)). The delivered model is a **plain YOLOv5s** (5 classes, trained on KITTI and tested on BDD100K). The ECA/SE variants, the traffic sign and obstacle classes and the full AWS pipeline above are **not implemented yet**; the status table below lists what is done, simulated and still open.

## Team

| # | Name | Role |
|---|------|------|
| 1 | Loai Ashraf Nour El-Deen Mohamed | Pedestrian & Cyclist pipeline lead |
| 2 | Nour Nabil Ibrahim Mohammed | Vehicle pipeline lead |
| 3 | Mariam Mohamed Elsayed Tantawy | Traffic Sign & Obstacle pipeline lead |
| 4 | Karim Mohamed Alamir Sharaf | Core YOLO, S3 data store, base training |
| 5 | Logain Amr Ali Mahmoud | Inference, ONNX export, SageMaker endpoint |
| 6 | Mazen Reda Ahmed Murad | MLOps, drift monitoring, reports |

## Scope

- In scope: existing public datasets (KITTI, BDD100K, COCO pre-trained weights), AWS pipeline, ONNX export, replaying recorded video as a simulated camera stream, drift monitoring, simulated automated retraining, demo app.
- Out of scope: vehicle hardware, sensors, live camera capture, IoT services, collecting new data, object tracking, vehicle control, safety certification.

## Pipeline

```
Datasets (KITTI, BDD100K) -> Amazon S3 (versioned, DVC remote)
  -> AWS Glue + Athena (SQL on annotations)
  -> SageMaker training job (YOLOv5s + ECA/SE)
  -> S3 model artifacts (PyTorch + ONNX)
  -> SageMaker endpoint (ONNX inference)
  -> Streamlit demo (replays recorded video with OpenCV)

Drift loop: inference logs (CloudWatch + S3) -> Evidently drift report
  -> above threshold: GitHub Actions or AWS Step Functions starts a SageMaker training job
  -> evaluate -> register in MLflow -> redeploy only if it passes
```

## Timeline

Five working weeks plus one buffer week.

| Week | Milestone |
|------|-----------|
| 1 | M1 Data collection, exploration, preprocessing (AWS setup, S3, label-mapping test) |
| 2-3 | M2 Model development and evaluation (SageMaker training, ECA/SE, cross-dataset) |
| 4 | M3 ONNX export, SageMaker endpoint, replay testing |
| 4-5 | M4 MLOps and monitoring (Evidently, automated retraining trigger) |
| 5 | M5 Final report, presentation, infographic |
| 6 | Buffer |

Deadlines: System Analysis & Design 6 Nov 2026; Implementation 30 Nov 2026; Final presentation, testing and reports 4 Dec 2026.

## Repository layout

Adjust to the folders the program already created.

```
docs/        documentation, reports, weekly plans
data/        DVC pointer files only (data lives in S3)
src/         preprocessing, training, evaluation, export, inference
sagemaker/   SageMaker training and inference scripts
mlops/       drift checks, retraining workflows
app/         Streamlit demo
notebooks/   Kaggle notebook: data prep, training, evaluation, ONNX timing
```

## Setup

To be filled in as the code is added. Each folder will list its exact commands.

```
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Never commit AWS keys or data. Use IAM roles and GitHub Actions secrets. See CONTRIBUTING.md.

### Reproduce the preprocessing, training and evaluation (Kaggle, GPU T4, Internet on)

The simplest way is to run the notebook in `notebooks/` from top to bottom. In outline:

1. Attach a KITTI dataset with `training/image_2` and `training/label_2` (7,481 images each) and a BDD100K dataset with the 100K val images and `bdd100k_labels_images_val.json`.
2. Build a folder with `training/image_2` and `training/label_2` side by side (symlinks), then convert and check:

```bash
python src/preprocess/convert_kitti.py --kitti-root <kitti_root> --out processed/kitti
python src/preprocess/convert_bdd.py --images-dir <bdd>/val/images --labels-json <bdd>/val/annotations/bdd100k_labels_images_val.json --out processed/bdd100k_val
python src/preprocess/convert_bdd.py --images-dir <bdd>/val/images --labels-json <bdd>/val/annotations/bdd100k_labels_images_val.json --out processed/bdd100k_val --max-images 1000
python src/preprocess/check_labels.py --dataset-dir processed/kitti --n-overlays 20
python src/preprocess/check_labels.py --dataset-dir processed/bdd100k_val --n-overlays 20
```

The last BDD conversion rewrites `manifest.csv` with the 1,000-image subset, which is where the day / night lists come from. Both checks must end in `PASS` (0 invalid boxes); look at the overlay images by eye.

3. Remove class ids 5 and 6 from the label files, write the train/val lists and `data.yaml` files (see the notebook), for example:

```yaml
path: /kaggle/working/processed/kitti
train: train.txt
val: val.txt
names: {0: pedestrian, 1: cyclist, 2: car, 3: truck, 4: bus}
```

4. Train, evaluate and export with YOLOv5:

```bash
git clone https://github.com/ultralytics/yolov5 && cd yolov5 && pip install -r requirements.txt
python train.py --img 640 --batch 16 --epochs 20 --device 0 --data kitti.yaml --weights yolov5s.pt --name kitti_base --workers 2
python val.py --weights runs/train/kitti_base/weights/best.pt --data bdd.yaml --img 640
python val.py --weights runs/train/kitti_base/weights/best.pt --data bdd_day.yaml --img 640
python val.py --weights runs/train/kitti_base/weights/best.pt --data bdd_night.yaml --img 640
python export.py --weights runs/train/kitti_base/weights/best.pt --include onnx --img 640
```

YOLOv5 version used: v7.0-578-g3f2a4303, torch 2.11.0, Python 3.13. GPU training is not bit-for-bit repeatable, so a rerun may differ slightly.

## Targets (proposed, not results)

mAP@50 of at least 0.70 per slice; at least 30 FPS for the ONNX model on a laptop GPU; at most 2 mAP points lost after export; zero invalid boxes in the Week 1 label-mapping test.

### Progress against the proposed targets

| Target | What we measured | Status |
|---|---|---|
| mAP@50 >= 0.70 per slice | KITTI val: pedestrian 0.790, cyclist 0.796. BDD100K (10,000 images): pedestrian 0.236, cyclist 0.077 | Met on KITTI, not met on BDD100K |
| >= 30 FPS ONNX on a laptop GPU | 13.6 FPS on a Kaggle CPU (no laptop GPU test) | Not measured on the target hardware |
| <= 2 mAP points lost after export | ONNX accuracy was not evaluated | Not measured |
| Zero invalid boxes in the label-mapping test | `check_labels.py` PASS with 0 invalid boxes on every dataset we converted | Met |

## Results

One shared YOLOv5s model was trained on KITTI and tested on BDD100K. Setup: `yolov5s.pt` COCO weights, 20 epochs, 640 px, batch 16, Tesla T4 on Kaggle (0.520 h). Trained on 3,000 KITTI images and validated on 500 KITTI images; tested on the BDD100K val set. Every number comes from the saved Kaggle notebook version that produced the delivered weights (`best.pt`).

mAP@50 per class:

| Class | KITTI val (500 imgs) | BDD100K val (10,000 imgs) | BDD day (566 imgs)* | BDD night (366 imgs)* |
|---|---|---|---|---|
| pedestrian | 0.790 | 0.236 | 0.264 | 0.192 |
| cyclist | 0.796 | 0.077 | 0.104 | 0.034 |
| car | 0.937 | 0.395 | 0.463 | 0.273 |
| truck | 0.897 | 0.117 | 0.138 | 0.126 |
| bus | not in KITTI | 0.009 | 0.010 | 0.010 |
| **Mean of the 4 shared classes** | **0.855** | **0.206** | **0.242** | **0.156** |

\* The day and night columns use the 1,000-image BDD100K subset that was converted with `--max-images 1000` (its `manifest.csv` holds the weather / time-of-day attributes). The subset is a small part of the same BDD100K val set, so compare day with night against each other, not against the 10,000-image column.

- The "Mean of the 4 shared classes" (pedestrian, cyclist, car, truck) is computed by us from the per-class values above, because KITTI has no bus labels and the datasets would otherwise average over different class sets. The drop from KITTI to BDD100K is about 76% (relative: 0.855 to 0.206).
- Night accuracy is about two thirds of day accuracy on the same 4-class mean (0.156 vs 0.242). Truck and cyclist night values rest on very few boxes (see limitations).
- YOLOv5's own "all classes" rows: KITTI val mAP@50 0.855 / mAP@50-95 0.538; BDD100K 10,000 images (5 classes incl. bus) mAP@50 0.167 / mAP@50-95 0.079.
- In the 1,000-image subset, 65 images are "dawn/dusk" and 3 are "undefined"; they are in neither the day nor the night column.

**ONNX speed:** 73.6 ms per image, 13.6 FPS (ONNX Runtime, Kaggle CPU, 640x640, batch size 1). Timed on a random input tensor; model forward pass only, without image pre-processing or NMS. Not comparable to the ~4.5 ms/image printed by YOLOv5 `val.py`, which is PyTorch on the T4 GPU with batches of 32.

### Data used for these results

| Dataset | Used as | Images | Notes |
|---|---|---|---|
| KITTI 2D object detection (training set, 7,481 labelled images) | train / val | 3,000 / 500, drawn at random (seed 0) from all 7,481 images | Not sequence-aware |
| BDD100K val (10,000 images) | cross-dataset test | 10,000 for the overall result; 1,000 (`--max-images 1000`, not a random sample) for the day / night analysis | Weather / time of day in `manifest.csv` |

Classes (ids must not change): `0 pedestrian, 1 cyclist, 2 car, 3 truck, 4 bus`. `traffic_sign` and `obstacle` exist in `src/preprocess/classes.py` but are dropped for training and evaluation (KITTI has no signs, nothing in either dataset provides `obstacle`).

Label mapping decisions:
- KITTI: Pedestrian + Person_sitting to pedestrian, Van to car; Tram, Misc and DontCare are ignored.
- BDD100K: person/pedestrian to pedestrian, rider to cyclist; bike, motor, train and traffic light are ignored.
- All classes are exported for every image (not only each slice's own classes), so unlabeled cars do not become background.

### Where the files are

Amazon S3, region eu-north-1: `s3://nha-5-117-av-detection-300709608290/`

| Path | Contents |
|---|---|
| `models/` | `best.pt`, `best.onnx` |
| `data/` | `manifest.txt` (74 KB), `results.txt` (6 KB) (stored as .txt, not .csv) |
| `notebooks/` | the Kaggle notebook |

Ask Karim for access. Never commit AWS keys (see CONTRIBUTING.md).

## Implemented / simulated / not done

| Item | Status | Note |
|---|---|---|
| KITTI and BDD100K conversion to YOLO format, label checks, overlays | Implemented | Conversion scripts passed with 0 invalid boxes on the full KITTI training set (7,481 images) and the BDD100K subsets |
| YOLOv5s training on KITTI (run A) | Implemented | 20 epochs, single run, single seed |
| KITTI to BDD100K evaluation, per class | Implemented | Table above |
| Day vs night evaluation on BDD100K | Implemented | Uses the BDD time-of-day attribute, 1,000-image subset |
| ONNX export and CPU speed measurement | Implemented | 13.6 FPS on Kaggle CPU |
| Augmentation script (`augment.py`) | Implemented, not used for run A | Run A used YOLOv5's built-in augmentation on the plain KITTI data |
| Run B: fine-tune on a BDD100K subset | Not done | Would test whether the gap shrinks |
| `traffic_sign` and `obstacle` classes | Not done | Future work |
| ECA / SE attention variants | Not done | Cited, not implemented |
| Demo app | TODO (owner: Logain) | Fill in status |
| Evidently drift report, GitHub Actions workflow | TODO (owner: Mariam) | Fill in status; any dry-run retraining must be labelled "simulated" |
| Amazon S3 storage for the model, results and notebook | Implemented (Karim) | Private, encrypted bucket in eu-north-1, see "Where the files are". An AWS Zero-Spend budget alert is active. The KITTI and BDD100K images are not stored there |
| SageMaker endpoint | Created and deleted after testing (Logain) | av-detection-onnx-ep-1796249503, ml.m5.large, eu-north-1; the deletion is recorded in AWS CloudTrail (2 Dec 2026). TODO: invocation result and latency |
| SageMaker training job | Not done | Training, validation and export ran on Kaggle (Tesla T4) |

## Problems encountered and how we solved them

| Problem | Fix |
|---|---|
| Kaggle search returned notebooks instead of data | Filtered to Datasets and chose copies by checking the file tree: KITTI with `training/image_2` and `training/label_2` (7,481 images each), BDD100K with the val images and the label JSON |
| KITTI images and labels sit in two separate Kaggle datasets, but the converter expects one root | Built a root folder with symlinks to `training/image_2` and `training/label_2` |
| Kaggle session restarts (idle timeout, changing the accelerator) wiped the working folder, including converted data | Put the setup and conversion in one cell so a restart costs one run, and saved a notebook version to keep outputs |
| Two T4 GPUs made YOLOv5 warn about DataParallel | Pinned training to one GPU with `--device 0` |
| `traffic_sign` and `obstacle` labels (ids 5, 6) conflict with a 5-class YOLOv5 model, which rejects class ids beyond the class count | Removed those label lines before training and evaluation |
| Saved notebook version gave different numbers from the live run (BDD overall covered 10,000 images, KITTI split differed) | Most likely cause: the saved run re-ran earlier full conversion cells, so the folders held all 7,481 KITTI and 10,000 BDD images. We reported the saved run's numbers (the run that produced the delivered weights) and stated the exact image counts for each column |
| The ONNX CPU timing and the `val.py` speed line measure different things | Reported them separately and stated what each one covers |

## Limitations

- **Not sequence-aware splits.** KITTI train and val images were drawn at random from the same set, so neighbouring frames from the same drive can appear on both sides. The KITTI numbers are probably optimistic; the BDD100K result is the fairer test.
- **Single run, single seed,** no confidence intervals. Small differences should not be over-interpreted.
- **Day / night numbers rest on a small subset.** The 1,000-image subset has only 68 cyclist boxes (47 by day, 15 at night) and 78 night trucks, so those values are very noisy; the car and pedestrian differences are the more reliable ones.
- **Bus is not in KITTI,** so the model never saw a bus in training. Its near-zero bus AP on BDD is expected and is left out of the 4-class mean.
- **Label definitions differ.** KITTI cyclist covers rider + bicycle; BDD rider covers the person only (the bike is a separate box). KITTI car includes Van. This is part of the measured gap and was not separated out.
- **Possible causes of the gap** (camera, resolution, location, lighting, label definitions) were not tested individually; they are hypotheses.
- **Speed number** is forward pass only, on random input, on a shared Kaggle CPU.

## Data

KITTI and BDD100K are used under their own licenses. Do not redistribute the data.

## References

1. Adam, M. A. A., and Tapamo, J. R. (2025). Enhancing YOLOv5 for Autonomous Driving: Efficient Attention-Based Object Detection on Edge Devices. Journal of Imaging, 11(8), 263. https://doi.org/10.3390/jimaging11080263
2. Geiger, A., Lenz, P., Stiller, C., and Urtasun, R. (2013). Vision Meets Robotics: The KITTI Dataset. https://doi.org/10.1177/0278364913491297
3. Yu, F., et al. (2020). BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning. https://arxiv.org/abs/1805.04687
4. Ultralytics YOLOv5. https://github.com/ultralytics/yolov5
