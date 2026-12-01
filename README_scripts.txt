Member 1 preprocessing scripts (tested on small synthetic KITTI/BDD100K-style data)

Put these in your repo:
  src/preprocess/*.py      requirements.txt (repo root)

Setup (PowerShell, from the repo root):
  python -m venv .venv
  .venv\Scripts\activate
  pip install -r requirements.txt

Run order:
  1) python src\preprocess\convert_kitti.py --kitti-root data\raw\kitti --out data\processed\kitti
  2) python src\preprocess\convert_bdd.py --images-dir data\raw\bdd100k\images\100k\train --labels-json data\raw\bdd100k\labels\det_20\det_train.json --out data\processed\bdd100k_train --max-images 10000
  3) python src\preprocess\convert_bdd.py --images-dir data\raw\bdd100k\images\100k\val --labels-json data\raw\bdd100k\labels\det_20\det_val.json --out data\processed\bdd100k_val
  4) python src\preprocess\check_labels.py --dataset-dir data\processed\kitti --n-overlays 20   (repeat for each output folder)
  5) python src\preprocess\augment.py --dataset-dir data\processed\kitti --out data\processed\kitti_aug --copies 1   (TRAIN data only)

If your BDD100K download uses different folder or file names, change the paths. Class ids live in src/preprocess/classes.py and must match Member 4's mapping table.
