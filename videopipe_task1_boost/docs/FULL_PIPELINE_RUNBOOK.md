# VideoPipe Task1 Full Pipeline Runbook

This runbook covers the full execution path you requested:

1. Sewer-ML pretraining for RegNet+
2. QV-Pipe finetuning for RegNet+ super-image MIL
3. QV-Pipe Video Swin training
4. Ensemble + submission packaging

All commands assume Linux server environment and that you run from:

```bash
cd /root/workspace/videopipe_task1/videopipe_task1_boost
```

## 0. Rule and scope check

- You are in research/boost mode with external data (Sewer-ML).
- If you plan to submit to a strict leaderboard that forbids extra data, this pipeline may violate track rules.
- Keep two experiment tracks:
  - `strict`: no Sewer-ML pretrain
  - `research`: with Sewer-ML pretrain

## 1. Server selection

Recommended for your current plan:

- GPU: `1 x 24GB` minimum (`RTX 4090/A10/L40` preferred)
- CPU: `8+ vCPU`
- RAM: `32GB+`
- Disk: `250GB+` (video + cache + checkpoints)

If only one GPU is available, do not run RegNet finetune and Video Swin training simultaneously.
Run them sequentially.

## 2. Server environment setup

### 2.1 Conda environment

```bash
conda create -n vp_task1 python=3.10 -y
conda activate vp_task1
python -V
```

### 2.2 Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 3. Workspace and data layout

Create this layout:

```text
/root/workspace/videopipe_task1/
  videopipe_task1_boost/
  data/
    qvpipe_raw/
    qvpipe_meta/
    qvpipe_cache/
      superimg/
    sewer_ml/
    sewer_ml_meta/
  outputs/
```

Command:

```bash
mkdir -p /root/workspace/videopipe_task1/data/qvpipe_raw
mkdir -p /root/workspace/videopipe_task1/data/qvpipe_meta
mkdir -p /root/workspace/videopipe_task1/data/qvpipe_cache/superimg
mkdir -p /root/workspace/videopipe_task1/data/sewer_ml
mkdir -p /root/workspace/videopipe_task1/data/sewer_ml_meta
mkdir -p /root/workspace/videopipe_task1/outputs
```

## 4. Data acquisition checklist

### 4.1 QV-Pipe (Task1)

From challenge/CodaLab page, download and place:

- training annotations json
- testing list json
- sample submission csv
- raw train/test videos

Expected examples:

```text
/root/workspace/videopipe_task1/data/qvpipe_meta/qvpipe_train.json
/root/workspace/videopipe_task1/data/qvpipe_meta/qvpipe_test.json
/root/workspace/videopipe_task1/data/qvpipe_meta/sample_submission.csv
/root/workspace/videopipe_task1/data/qvpipe_raw/*.mp4
```

### 4.2 Sewer-ML

Prepare:

- image files under `/root/workspace/videopipe_task1/data/sewer_ml/...`
- metadata csv:
  - recommended path: `/root/workspace/videopipe_task1/data/sewer_ml_meta/train_labels.csv`

Supported csv schemas:

1. `image_id,file_name,labels,split`  
`labels` can be multi-label string like `CRACK ROOT`.

2. one-hot columns, e.g. `image_id,file_name,split,CRACK,ROOT,...`  
Then set `label_cols` in `configs/prepare_manifest_sewerml.yaml`.

## 5. Build Sewer-ML manifest and folds

Edit config first:

- `configs/prepare_manifest_sewerml.yaml`
- `configs/split_folds_sewerml.yaml`

Run:

```bash
python -m src.scripts.prepare_manifest --config configs/prepare_manifest_sewerml.yaml
python -m src.scripts.split_folds --config configs/split_folds_sewerml.yaml
```

Sanity check:

```bash
python - <<'PY'
import json, pathlib
p = pathlib.Path('/root/workspace/videopipe_task1/data/sewer_ml_meta/class_map.json')
print('class_map_exists:', p.exists())
if p.exists():
    d = json.load(open(p))
    print('num_classes:', d['num_classes'])
PY
```

## 6. RegNet+ Sewer-ML pretraining

Edit:

- `configs/train_regnet_sewerml_pretrain.yaml`

Run:

```bash
python -m src.scripts.train --config configs/train_regnet_sewerml_pretrain.yaml
```

Expected artifact:

```text
/root/workspace/videopipe_task1/outputs/regnet_sewerml_pretrain/best.ckpt
```

## 7. Build QV-Pipe manifest, folds, and super-image cache

Edit:

- `configs/prepare_manifest.yaml`
- `configs/split_folds.yaml`
- `configs/cache_superimages.yaml`

Run:

```bash
python -m src.scripts.prepare_manifest --config configs/prepare_manifest.yaml
python -m src.scripts.split_folds --config configs/split_folds.yaml
python -m src.scripts.cache_superimages --config configs/cache_superimages.yaml
```

Check cache:

```bash
find /root/workspace/videopipe_task1/data/qvpipe_cache/superimg -type f | head
```

## 8. RegNet+ finetuning on QV-Pipe (from Sewer-ML backbone)

Edit:

- `configs/train_regnet_main_from_sewerml.yaml`

Critical field:

- `init_weights.path` should point to pretrain `best.ckpt`
- `init_weights.mode: backbone_only`

Run:

```bash
python -m src.scripts.train --config configs/train_regnet_main_from_sewerml.yaml
```

## 9. Video Swin training on QV-Pipe

Edit:

- `configs/train_videoswin_aux.yaml`

Run:

```bash
python -m src.scripts.train --config configs/train_videoswin_aux.yaml
```

Single GPU note:

- Run step 8 and step 9 sequentially.
- If you must overlap, use very small batch sizes and accept heavy slowdown.

## 10. Validation inference and ensemble weight search

### 10.1 Generate val predictions

```bash
python -m src.scripts.infer --config configs/infer_regnet_main_from_sewerml.yaml --set inference.split=val inference.pred_name=pred_regnet_main_from_sewerml_val.csv
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml --set inference.split=val inference.pred_name=pred_videoswin_aux_val.csv
```

### 10.2 Search best ensemble weights

```bash
python -m src.scripts.search_ensemble_weights --config configs/search_ensemble_weights_from_sewerml.yaml
cat /root/workspace/videopipe_task1/outputs/ensemble/best_weights_from_sewerml.json
```

Update `configs/ensemble_from_sewerml.yaml` with discovered weights.

## 11. Test inference, ensemble, and submission

### 11.1 Test predictions

```bash
python -m src.scripts.infer --config configs/infer_regnet_main_from_sewerml.yaml --set inference.split=test inference.pred_name=pred_regnet_main_from_sewerml_test.csv
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml --set inference.split=test inference.pred_name=pred_videoswin_aux_test.csv
```

### 11.2 Ensemble

```bash
python -m src.scripts.ensemble --config configs/ensemble_from_sewerml.yaml
```

### 11.3 Build submission zip

```bash
python -m src.scripts.submit --config configs/submit_from_sewerml.yaml
```

Expected:

```text
/root/workspace/videopipe_task1/outputs/submission/submission_from_sewerml.zip
```

## 12. Submission pre-check

Before uploading, run:

```bash
python - <<'PY'
import pandas as pd
sample = pd.read_csv('/root/workspace/videopipe_task1/data/qvpipe_meta/sample_submission.csv')
pred = pd.read_csv('/root/workspace/videopipe_task1/outputs/preds/pred_ensemble_from_sewerml_test.csv')
id_col = sample.columns[0]
print('sample_rows:', len(sample), 'pred_rows:', len(pred))
print('id_match:', set(sample[id_col]) == set(pred[id_col]))
cols = sample.columns[1:]
print('all_cols_present:', all(c in pred.columns for c in cols))
print('prob_in_range:', ((pred[cols] >= 0).all().all() and (pred[cols] <= 1).all().all()))
PY
```

## 13. Useful restart/resume commands

Resume any interrupted run:

```bash
python -m src.scripts.train --config configs/train_regnet_main_from_sewerml.yaml --set resume.path=/root/workspace/videopipe_task1/outputs/regnet_main_superimg_mil_asl_from_sewerml/last.ckpt
```

## 14. Recommended run order on single GPU

1. Sewer-ML manifest + folds
2. Sewer-ML pretrain
3. QV manifest + folds + cache
4. RegNet finetune
5. Video Swin train
6. Val infer + weight search
7. Test infer + ensemble + submit

