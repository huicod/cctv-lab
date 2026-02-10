# RTX 5090 Server Training Guide — VideoPipe Task1

**Target**: RTX 5090 (32GB) / 16-core Xeon Gold 6459C / 90GB RAM / CUDA <= 13.0

---

## 1. Server Environment Setup

### 1.1 System Check

```bash
# Verify GPU
nvidia-smi
# Should show: RTX 5090, 32GB, driver 580.76.05

# Verify CUDA
nvcc --version
# Should show CUDA version (12.x or 13.x)

# Verify CPU and RAM
nproc          # Should show 16
free -h        # Should show ~90GB
df -h          # Check disk space
```

### 1.2 Create Conda Environment

```bash
conda create -n vp python=3.10 -y
conda activate vp

# Verify Python
python --version
```

### 1.3 Install Dependencies

```bash
# Install PyTorch for your CUDA version (check https://pytorch.org/get-started/locally/)
# For CUDA 12.x:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install other dependencies
cd /root/workspace/videopipe_task1/videopipe_task1_boost
pip install -r requirements.txt

# Verify installation
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
"
```

**decord installation note**: If `pip install decord` fails, try:
```bash
pip install decord
# If that fails:
conda install -c conda-forge decord
# If that also fails, the code falls back to OpenCV (slower but works)
```

### 1.4 Workspace Layout

```bash
mkdir -p /root/workspace/videopipe_task1/data/qvpipe_raw
mkdir -p /root/workspace/videopipe_task1/data/qvpipe_meta
mkdir -p /root/workspace/videopipe_task1/data/qvpipe_cache/superimg
mkdir -p /root/workspace/videopipe_task1/outputs

# Optional: Sewer-ML pretraining data
mkdir -p /root/workspace/videopipe_task1/data/sewer_ml
mkdir -p /root/workspace/videopipe_task1/data/sewer_ml_meta
```

### 1.5 Upload Data

Upload QV-Pipe data to the server. Expected files:

```
/root/workspace/videopipe_task1/data/qvpipe_raw/*.mp4          # Training + test videos
/root/workspace/videopipe_task1/data/qvpipe_meta/qvpipe_train.json     # Training annotations
/root/workspace/videopipe_task1/data/qvpipe_meta/qvpipe_test.json      # Test video list
/root/workspace/videopipe_task1/data/qvpipe_meta/sample_submission.csv # Class names + test IDs
```

**Quick data check**:
```bash
ls /root/workspace/videopipe_task1/data/qvpipe_raw/ | head -5
ls /root/workspace/videopipe_task1/data/qvpipe_raw/ | wc -l
cat /root/workspace/videopipe_task1/data/qvpipe_meta/qvpipe_train.json | python -c "import sys,json; d=json.load(sys.stdin); print(f'Train videos: {len(d)}')"
head -1 /root/workspace/videopipe_task1/data/qvpipe_meta/sample_submission.csv
```

---

## 2. Complete Training Pipeline (Strict Mode — No External Data)

All commands below run from the project root:
```bash
cd /root/workspace/videopipe_task1/videopipe_task1_boost
```

### Step 1: Build Manifest

```bash
python -m src.scripts.prepare_manifest --config configs/prepare_manifest.yaml
```

**How to know it's working**: Should print `Manifest generation completed:` with paths. Check:
```bash
wc -l /root/workspace/videopipe_task1/data/qvpipe_meta/manifest_all.jsonl
cat /root/workspace/videopipe_task1/data/qvpipe_meta/class_map.json
cat /root/workspace/videopipe_task1/data/qvpipe_meta/manifest_stats.json
```

**Sanity checks**:
- `manifest_stats.json` should show `split_counter` with train and test counts
- `class_map.json` should have `num_classes: 17` and 17 class names
- `label_freq` should have non-zero counts for most classes

### Step 2: Split Folds

```bash
python -m src.scripts.split_folds --config configs/split_folds.yaml
```

**How to know it's working**: Prints `train: N, val: N, test: N`. Check:
```bash
cat /root/workspace/videopipe_task1/data/qvpipe_meta/folds/fold_stats.json
```

### Step 3: Cache Super-Images

```bash
python -m src.scripts.cache_superimages --config configs/cache_superimages.yaml
```

**How to know it's working**:
- Progress bar shows `Caching super-images: XX% |████| XX/XX [ok: N, skip: N, fail: N]`
- `ok` count should increase steadily
- `fail` should stay at 0 (or very low)

**How long**: Depends on number of videos and video length. Rough estimate: ~1-5 seconds per video with decord on 8 workers. For 500 videos: ~2-10 minutes.

**Check results**:
```bash
cat /root/workspace/videopipe_task1/data/qvpipe_cache/superimg/cache_summary.json
ls /root/workspace/videopipe_task1/data/qvpipe_cache/superimg/train/ | head -5
ls /root/workspace/videopipe_task1/data/qvpipe_cache/superimg/train/ | wc -l
```

### Step 4: Train RegNet+ Main Model

```bash
python -m src.scripts.train --config configs/train_regnet_main.yaml
```

**How to know it's working**:
- First ~30 seconds: model loads, datasets initialize, first batch processes
- You see: `Epoch 1/40 [train]: XX% |████| XX/XX [loss: 0.XXX]`
- After each epoch: `Epoch 1 | train_loss=X.XXXXX val_loss=X.XXXXX val_mAP=X.XXXXX`
- `val_mAP` should increase over epochs (from ~0.05 to ~0.3-0.6 range)

**How to estimate remaining time**:
- tqdm shows `XX:XX<XX:XX` (elapsed < remaining) per epoch
- Total: `(remaining_time_per_epoch) * (remaining_epochs)`
- Example: if epoch 5/40 takes 3 min, remaining = 35 * 3 = ~105 min

**Monitor GPU**:
```bash
# In a separate terminal:
watch -n 2 nvidia-smi
# Should show: GPU utilization 80-100%, memory ~10-14 GB
```

**Monitor training logs**:
```bash
# In a separate terminal:
tail -f /root/workspace/videopipe_task1/outputs/regnet_main_superimg_mil_asl/train.log
```

**Check training progress**:
```bash
cat /root/workspace/videopipe_task1/outputs/regnet_main_superimg_mil_asl/history.json | python -c "
import sys, json
h = json.load(sys.stdin)
for e in h:
    print(f\"Epoch {e['epoch']:2d} | loss={e['train_loss']:.5f} | val_loss={e['val_loss']:.5f} | val_mAP={e['val_mAP']:.5f}\")
"
```

**Output files**:
```
outputs/regnet_main_superimg_mil_asl/
  best.ckpt            # Best model (EMA weights)
  last.ckpt            # Last epoch (for resume)
  train.log            # Full training log
  history.json         # Per-epoch metrics
  val_metrics_best.json    # Best epoch per-class AP
  config_snapshot.yaml     # Frozen config for reproducibility
```

### Step 5: Train Video Swin Auxiliary Model

```bash
python -m src.scripts.train --config configs/train_videoswin_aux.yaml
```

**Notes**:
- Run AFTER RegNet training completes (single GPU)
- Slower than RegNet (video decoding per batch, no cache)
- batch_size=2 by default; with 32GB VRAM you can try `--set data.loader.batch_size=4`
- 30 epochs by default

### Step 6: Validation Inference

```bash
# RegNet validation predictions
python -m src.scripts.infer --config configs/infer_regnet_main.yaml \
    --set inference.split=val inference.pred_name=pred_regnet_main_val.csv

# Video Swin validation predictions
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml \
    --set inference.split=val inference.pred_name=pred_videoswin_aux_val.csv
```

**Check**: Both commands print `mAP(val) = X.XXXXXX`

### Step 7: Search Ensemble Weights

```bash
python -m src.scripts.search_ensemble_weights --config configs/search_ensemble_weights.yaml
```

**Output**: Prints `Best mAP=X.XXXXXX` and `Best weights=[w1, w2]`

Update `configs/ensemble.yaml` with the discovered weights:
```bash
cat /root/workspace/videopipe_task1/outputs/ensemble/best_weights.json
```

### Step 8: Test Inference + Ensemble + Submit

```bash
# Test predictions
python -m src.scripts.infer --config configs/infer_regnet_main.yaml
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml

# Ensemble
python -m src.scripts.ensemble --config configs/ensemble.yaml

# Build submission
python -m src.scripts.submit --config configs/submit.yaml
```

**Final check**:
```bash
python -c "
import pandas as pd
sample = pd.read_csv('/root/workspace/videopipe_task1/data/qvpipe_meta/sample_submission.csv')
pred = pd.read_csv('/root/workspace/videopipe_task1/outputs/preds/pred_ensemble_test.csv')
id_col = sample.columns[0]
print(f'Sample rows: {len(sample)}, Pred rows: {len(pred)}')
print(f'ID match: {set(sample[id_col]) == set(pred[id_col])}')
cols = list(sample.columns[1:])
print(f'All columns present: {all(c in pred.columns for c in cols)}')
print(f'Prob in [0,1]: {((pred[cols] >= 0).all().all() and (pred[cols] <= 1).all().all())}')
"
```

---

## 3. Research Mode (With Sewer-ML Pretraining)

If competition rules allow external data, add Sewer-ML pretraining before Step 4:

```bash
# Build Sewer-ML manifest
python -m src.scripts.prepare_manifest --config configs/prepare_manifest_sewerml.yaml
python -m src.scripts.split_folds --config configs/split_folds_sewerml.yaml

# Pretrain RegNet on Sewer-ML
python -m src.scripts.train --config configs/train_regnet_sewerml_pretrain.yaml

# Then use the pretrained model for QV-Pipe fine-tuning:
python -m src.scripts.train --config configs/train_regnet_main_from_sewerml.yaml

# Inference and submission use the _from_sewerml configs:
python -m src.scripts.infer --config configs/infer_regnet_main_from_sewerml.yaml --set inference.split=val inference.pred_name=pred_regnet_main_from_sewerml_val.csv
# ... (follow same pattern as strict mode)
```

---

## 4. How to Know Training Is Running Normally

### Green Flags (Good Signs)

| Indicator | Expected Behavior |
|-----------|-------------------|
| `train_loss` | Decreases steadily over first 5-10 epochs |
| `val_mAP` | Increases over epochs, best typically epoch 20-35 |
| `val_loss` | Decreases then may plateau or slightly increase (overfitting) |
| GPU utilization | 80-100% during training, drops during validation |
| GPU memory | Stable after first epoch (10-14 GB for RegNet, 12-16 GB for VideoSwin) |
| tqdm speed | Consistent `it/s` rate across epochs |
| `New best mAP` messages | Should appear multiple times in first 20 epochs |

### Red Flags (Problems)

| Indicator | Problem | Solution |
|-----------|---------|----------|
| `train_loss = NaN` | Gradient explosion | Reduce `lr`, increase `max_grad_norm` |
| `train_loss` never decreases | Labels may be wrong | Check `manifest_stats.json` label_freq |
| `val_mAP` stays at 0.0 | All-zero labels | Check encode_labels warnings in log |
| `val_mAP` decreases after epoch 1 | Learning rate too high | Reduce `lr` by 2-5x |
| CUDA OOM error | Batch too large | Reduce `batch_size`, increase `grad_accum_steps` |
| DataLoader hangs | num_workers too high | Reduce `num_workers` to 4 or 2 |
| Very slow training | No AMP or low GPU utilization | Check `amp: true`, check `nvidia-smi` |

### Expected mAP Ranges (Rough)

| Stage | val_mAP Range |
|-------|---------------|
| Epoch 1 (random) | 0.02 - 0.08 |
| Epoch 5 | 0.10 - 0.25 |
| Epoch 15 | 0.25 - 0.45 |
| Epoch 30 (best) | 0.35 - 0.60 |
| Ensemble | +2-5% over best single model |

---

## 5. How to Estimate Remaining Time

### Method 1: tqdm Output

Each epoch shows:
```
Epoch 5/40 [train]: 100%|████| 125/125 [02:30<00:00, 0.83it/s, loss=0.234]
Validation: 100%|████| 32/32 [00:20<00:00, 1.60it/s]
```

Formula: `remaining_time = (epochs_total - current_epoch) * (train_time + val_time)`

### Method 2: history.json

```bash
python -c "
import json, time
h = json.load(open('/root/workspace/videopipe_task1/outputs/regnet_main_superimg_mil_asl/history.json'))
if len(h) >= 2:
    # Estimate from log timestamps
    print(f'Completed epochs: {len(h)}')
    print(f'Remaining epochs: {40 - len(h)}')
    print(f'Latest val_mAP: {h[-1][\"val_mAP\"]:.5f}')
    print(f'Best val_mAP: {max(e[\"val_mAP\"] for e in h):.5f}')
"
```

### Method 3: Training Log Timestamps

```bash
grep "Epoch" /root/workspace/videopipe_task1/outputs/regnet_main_superimg_mil_asl/train.log | tail -5
```

### Typical Per-Epoch Times (RTX 5090, 32GB)

| Model | Est. Per-Epoch | 40 Epochs Total |
|-------|---------------|-----------------|
| RegNet+ (batch=4, cache) | ~2-4 min | ~80-160 min |
| Video Swin (batch=2) | ~5-10 min | ~150-300 min (30 epochs) |

---

## 6. Tips for Smooth Training

### 6.1 Use tmux/screen

Always run training in a terminal multiplexer so SSH disconnection doesn't kill training:

```bash
# Start a new tmux session
tmux new -s train

# Run training inside tmux
conda activate vp
cd /root/workspace/videopipe_task1/videopipe_task1_boost
python -m src.scripts.train --config configs/train_regnet_main.yaml

# Detach: press Ctrl+B, then D
# Reattach later:
tmux attach -t train
```

### 6.2 Monitor GPU in Separate Terminal

```bash
tmux new-window
watch -n 2 nvidia-smi
```

### 6.3 Resume from Interruption

If training is interrupted (SSH drop, OOM, etc.):

```bash
python -m src.scripts.train --config configs/train_regnet_main.yaml \
    --set resume.path=/root/workspace/videopipe_task1/outputs/regnet_main_superimg_mil_asl/last.ckpt
```

### 6.4 Disk Space Management

```bash
# Check disk usage
du -sh /root/workspace/videopipe_task1/data/
du -sh /root/workspace/videopipe_task1/outputs/

# Super-image cache is the largest directory
du -sh /root/workspace/videopipe_task1/data/qvpipe_cache/

# Each checkpoint is ~50-100 MB
ls -lh /root/workspace/videopipe_task1/outputs/*/best.ckpt
```

With 50GB data disk:
- QV-Pipe raw videos: varies (usually 5-20 GB)
- Super-image cache: ~5-15 GB (depends on video count)
- Checkpoints: ~200 MB per model (best + last)
- If disk is tight, consider expanding data disk or reducing cache quality

### 6.5 Batch Size Tuning

With 32GB VRAM, you have headroom. After the first epoch completes without OOM:

```bash
# Check actual GPU memory usage during training
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
```

If memory usage is < 20GB, try increasing batch size:
```bash
# RegNet: try batch_size=8, grad_accum_steps=1
python -m src.scripts.train --config configs/train_regnet_main.yaml \
    --set data.loader.batch_size=8 train.grad_accum_steps=1

# Video Swin: try batch_size=4
python -m src.scripts.train --config configs/train_videoswin_aux.yaml \
    --set data.loader.batch_size=4 train.grad_accum_steps=1
```

### 6.6 Quick Sanity Run

Before full training, do a 2-epoch test run to verify everything works:

```bash
python -m src.scripts.train --config configs/train_regnet_main.yaml \
    --set train.epochs=2 scheduler.epochs=2 \
    experiment.output_dir=/root/workspace/videopipe_task1/outputs/test_run \
    experiment.name=test_run
```

Check that:
- No errors or crashes
- `val_mAP` is computed (not NaN)
- `best.ckpt` and `last.ckpt` are created
- GPU memory usage is stable

Then delete the test run and start the real training:
```bash
rm -rf /root/workspace/videopipe_task1/outputs/test_run
```

### 6.7 Watch for Common Errors

| Error | Cause | Fix |
|-------|-------|-----|
| `ModuleNotFoundError: No module named 'decord'` | decord not installed | `pip install decord` or `conda install -c conda-forge decord` |
| `FileNotFoundError: Video not found` | Wrong data_root path | Check `configs/*.yaml` data paths match actual file locations |
| `RuntimeError: CUDA out of memory` | Batch too large | Reduce `batch_size`, increase `grad_accum_steps` |
| `ValueError: No rows found for train_split` | Manifest split mismatch | Re-run `split_folds.py` |
| `KeyError: 'cache_dir'` | Cache config missing | Ensure `superimage.cache_dir` is set in config |
| Stale `num_frames` in cache | Videos changed after manifest build | Re-run `prepare_manifest` + `split_folds` + `cache_superimages` |

### 6.8 Logging Best Practices

```bash
# Save full console output
python -m src.scripts.train --config configs/train_regnet_main.yaml 2>&1 | tee training_regnet.log

# For Video Swin
python -m src.scripts.train --config configs/train_videoswin_aux.yaml 2>&1 | tee training_videoswin.log
```

---

## 7. Full Command Summary (Copy-Paste Ready)

```bash
# === Environment Setup ===
conda activate vp
cd /root/workspace/videopipe_task1/videopipe_task1_boost

# === Step 1-3: Data Preparation ===
python -m src.scripts.prepare_manifest --config configs/prepare_manifest.yaml
python -m src.scripts.split_folds --config configs/split_folds.yaml
python -m src.scripts.cache_superimages --config configs/cache_superimages.yaml

# === Step 4: Train RegNet+ (main model, ~80-160 min) ===
python -m src.scripts.train --config configs/train_regnet_main.yaml

# === Step 5: Train Video Swin (auxiliary, ~150-300 min) ===
python -m src.scripts.train --config configs/train_videoswin_aux.yaml

# === Step 6: Validation Inference ===
python -m src.scripts.infer --config configs/infer_regnet_main.yaml \
    --set inference.split=val inference.pred_name=pred_regnet_main_val.csv
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml \
    --set inference.split=val inference.pred_name=pred_videoswin_aux_val.csv

# === Step 7: Find Best Ensemble Weights ===
python -m src.scripts.search_ensemble_weights --config configs/search_ensemble_weights.yaml

# === Step 8: Test Inference + Ensemble + Submit ===
python -m src.scripts.infer --config configs/infer_regnet_main.yaml
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml
python -m src.scripts.ensemble --config configs/ensemble.yaml
python -m src.scripts.submit --config configs/submit.yaml
```

---

## 8. Post-Training Checklist

- [ ] Check `best.ckpt` exists for both models
- [ ] Check val_mAP is reasonable (> 0.3 for RegNet, > 0.2 for VideoSwin)
- [ ] Ensemble mAP is higher than individual models
- [ ] Submission CSV has correct number of rows (matches sample_submission)
- [ ] All probability values are in [0, 1]
- [ ] Submission zip is valid: `unzip -t /root/workspace/videopipe_task1/outputs/submission/submission.zip`
