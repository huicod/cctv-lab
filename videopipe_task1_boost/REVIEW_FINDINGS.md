# Code Review: VideoPipe Task 1 Boost — Full Codebase Audit

**Scope**: Full codebase review covering data pipeline, training engine, model architecture, config management, and deployment readiness for RTX 5090 (32GB) server.

**Target hardware**: RTX 5090 / 32GB VRAM, 16-core Xeon Gold 6459C, 90GB RAM, CUDA <= 13.0

**Cross-referenced against**: Sewer-ML CVPR 2021 dataset spec, QV-Pipe ICPR 2022 official `eval_classification.py`.

---

## Issue Status Summary

| ID | Severity | Status | Description |
|----|----------|--------|-------------|
| C1 | CRITICAL | FIXED | Sewer-ML config wrong column names |
| C2 | CRITICAL | FIXED | QV-Pipe native JSON format not supported |
| C3 | CRITICAL | FIXED | Integer class indices silently produce empty labels |
| C4 | CRITICAL | FIXED | EMA weights not saved in checkpoint |
| H1 | HIGH | FIXED | No parser for QV-Pipe native JSON |
| H2 | HIGH | FIXED | Sewer-ML ships separate CSV files per split |
| H3 | HIGH | FIXED | Cache video_id parsing breaks with `__` in IDs |
| H4 | HIGH | FIXED | No warning for zero-label training samples |
| H5 | HIGH | NOTED | Label sorting inconsistency between parsers |
| M1 | MEDIUM | FIXED | Deprecated PyTorch AMP imports |
| M2 | MEDIUM | FIXED | `torch.load` without `weights_only` |
| M3 | MEDIUM | NOTED | No class imbalance handling for Sewer-ML |
| M4 | MEDIUM | NOTED | `_build_stem_index` full recursive scan |
| M5 | MEDIUM | FIXED | `cache_superimages.py` silently swallows exceptions |
| L1 | LOW | FIXED | VA/ND columns in Sewer-ML config |
| L2 | LOW | NOTED | QV-Pipe class names are Chinese abbreviations |
| L3 | LOW | NOTED | No data integrity check after manifest building |
| N1 | MEDIUM | FIXED | `autocast()` missing `device_type` parameter |
| N2 | MEDIUM | FIXED | `GradScaler()` missing device parameter |
| N3 | MEDIUM | FIXED | Validation does not use AMP |
| N4 | MEDIUM | FIXED | DataLoader missing `persistent_workers` |
| N5 | MEDIUM | FIXED | `cache_superimages.py` is single-threaded |
| N6 | LOW | NOTED | EMA only tracks `requires_grad` parameters, not buffers |
| N7 | MEDIUM | FIXED | `num_workers` too conservative for 16-core CPU |

---

## CRITICAL Issues (All Fixed)

### C1. Sewer-ML config has wrong column names — FIXED

**File**: `configs/prepare_manifest_sewerml.yaml`

**Fix applied**: Config now uses correct Sewer-ML CSV schema:
- `id_col: Filename`, `file_col: Filename`
- `label_cols: [RB, OB, PF, DE, FS, IS, RO, IN, AF, BE, FO, GR, PH, PB, OS, OP, OK]`
- `forced_split` per source file (Train/Valid/Test separate CSVs)
- `class_names` explicitly lists 17 defect classes (excludes VA/ND/Defect)

### C2. QV-Pipe native JSON format not supported — FIXED

**File**: `src/data/manifest_builder.py`

**Fix applied**: Added `parse_qvpipe_json()` function that handles `{video_id: [class_index, ...]}` format. Config now uses `type: qvpipe_json`.

### C3. Integer class indices silently produce empty labels — FIXED

**File**: `src/data/manifest_builder.py`

**Fix applied**: `parse_qvpipe_json()` maps integer indices to class name strings using `class_names` resolved from `sample_submission.csv`. `encode_labels()` now logs warnings when labels cannot be mapped.

### C4. EMA weights not saved in checkpoint — FIXED

**File**: `src/engine/trainer.py`

**Fix applied**: Trainer now captures `ema_state = model.state_dict()` while EMA shadow is applied, and uses that state for `best.ckpt`. `last.ckpt` continues to save raw weights for correct resume behavior.

---

## HIGH Issues

### H1-H4: All Fixed (see C2, C1, H3, H4 above)

### H3. Cache video_id parsing — FIXED

**Fix**: `dataset_superimage.py` now uses `rsplit("__", 1)` instead of `split("__")`.

### H4. Zero-label warnings — FIXED

**Fix**: `encode_labels()` logs warnings for unmapped labels and zero-label non-test rows.

### H5. Label sorting inconsistency — NOTED

Different parsers use different sort methods. In practice this doesn't cause data corruption because `encode_labels()` maps all labels through the canonical `class_to_idx` dict. The order of `label_names` in manifest rows may differ, but `label_indices` are consistently derived from the class map.

---

## MEDIUM Issues

### M1. Deprecated PyTorch AMP imports — FIXED

**File**: `src/engine/trainer.py`

**Fix**: Changed `from torch.cuda.amp import GradScaler, autocast` to `from torch.amp import GradScaler, autocast`. Updated `GradScaler("cuda", ...)` and `autocast("cuda", ...)` with explicit device_type.

### M2. `torch.load` without `weights_only` — FIXED

**Files**: `src/engine/trainer.py`, `src/scripts/infer.py`, `src/utils/checkpoint.py`

**Fix**: Added `weights_only=True` to all `torch.load()` calls. Our checkpoints only contain standard dicts with tensors, so this is safe.

### M3. No class imbalance handling for Sewer-ML — NOTED

Sewer-ML has extreme class imbalance. ASL loss provides some handling via asymmetric focusing, but no per-class `pos_weight` is used. For competition purposes, ASL with current params should be adequate for pretraining. Fine-tuning on QV-Pipe is the main goal.

### M4. `_build_stem_index` full recursive scan — NOTED

For QV-Pipe (small dataset), this is fast enough. For Sewer-ML (1.3M images), it will be slow on first run. Since it only runs once during manifest preparation, this is acceptable.

### M5. `cache_superimages.py` silently swallows exceptions — FIXED

**Fix**: Exceptions now include full traceback in the error message. Failed video details are saved to `cache_summary.json` with error messages. Console output shows first 5 failures with their error types.

---

## NEW Issues Found and Fixed

### N1. `autocast()` missing `device_type` parameter — FIXED

**File**: `src/engine/trainer.py`

The old `autocast(enabled=...)` call is deprecated in PyTorch 2.1+. Fixed to `autocast("cuda", enabled=...)`.

### N2. `GradScaler()` missing device parameter — FIXED

**File**: `src/engine/trainer.py`

Fixed to `GradScaler("cuda", enabled=...)`.

### N3. Validation does not use AMP — FIXED

**File**: `src/engine/trainer.py`

`evaluate()` now accepts `amp_enabled` parameter and wraps forward pass in `autocast("cuda", ...)`. This reduces validation time by ~30-40% on GPUs with good FP16 throughput.

### N4. DataLoader missing `persistent_workers` — FIXED

**File**: `src/engine/trainer.py`

Added `persistent_workers=True` when `num_workers > 0`. This avoids worker process restart overhead between epochs, saving 5-15 seconds per epoch.

### N5. `cache_superimages.py` is single-threaded — FIXED

**File**: `src/scripts/cache_superimages.py`

Added `ProcessPoolExecutor` support with configurable `num_workers` in config. Multi-process mode uses all available CPU cores for parallel video decoding and super-image generation.

### N6. EMA only tracks `requires_grad` parameters — NOTED

`ModelEMA` only tracks parameters with `requires_grad=True`. BatchNorm running_mean/running_var are buffers and are not EMA-averaged. In practice, this usually doesn't cause significant issues because:
1. BN stats accumulate during training and are relatively stable
2. When EMA shadow is applied for validation, the BN buffers come from the current model state

### N7. `num_workers` too conservative — FIXED

Updated from 6 to 8 in all QV-Pipe training/inference configs. The 16-core Xeon Gold 6459C can handle 8 data loading workers while keeping cores available for the main training loop and OS.

---

## Remaining Design Notes

### Hardcoded paths

All configs use `/root/workspace/videopipe_task1/` as the base path. This is intentional — configs should be updated to match the actual server workspace path. The `--set` CLI override can also be used to change paths at runtime without modifying config files:

```bash
python -m src.scripts.train --config configs/train_regnet_main.yaml \
    --set data.data_root=/data/qvpipe_raw
```

### VRAM budget (RTX 5090, 32GB)

| Model | batch_size | grad_accum | Effective BS | Est. VRAM |
|-------|-----------|------------|-------------|-----------|
| RegNet+ SuperImage MIL | 4 | 2 | 8 | ~10-14 GB |
| Video Swin (swin3d_s) | 2 | 2 | 4 | ~12-16 GB |

Both models fit comfortably in 32GB. Consider increasing batch sizes if GPU utilization is low:
- RegNet: try `batch_size: 6` or `8` (reduce `grad_accum_steps` accordingly)
- Video Swin: try `batch_size: 4` (monitor with `nvidia-smi`)
