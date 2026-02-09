# Code Review: VideoPipe Task 1 Boost — Dataset & Data Pipeline

**Scope**: Full codebase review with focus on Sewer-ML and QV-Pipe dataset integration, data format correctness, label mapping, and training pipeline data flow.

**Cross-referenced against**: Sewer-ML CVPR 2021 dataset spec, QV-Pipe ICPR 2022 official `eval_classification.py`.

---

## CRITICAL Issues

### C1. Sewer-ML config has wrong column names

**File**: `configs/prepare_manifest_sewerml.yaml:26-32`

The config specifies:

```yaml
id_col: image_id
file_col: file_name
label_col: labels
split_col: split
```

The **real Sewer-ML CSV** format (from the CVPR 2021 dataset) uses:

- Column `Filename` (not `image_id` or `file_name`)
- **No `labels` column** — labels are one-hot binary columns: `RB, OB, PF, DE, FS, IS, RO, IN, AF, BE, FO, GR, PH, PB, OS, OP, OK`
- **No `split` column** — data ships as separate files per split (`SewerML_Train.csv`, `SewerML_Valid.csv`, `SewerML_Test.csv`)
- Additional columns `VA` (water level, continuous), `ND` (non-defective), `Defect` (any defect binary) that should be excluded from classification labels

**Impact**: Running `prepare_manifest` with the actual Sewer-ML data will crash immediately with `ValueError: Missing required column 'image_id'`.

**Fix**: Change config to:

```yaml
sources:
  - type: csv
    path: .../SewerML_Train.csv
    id_col: Filename
    file_col: Filename
    label_col: null
    label_cols: [RB, OB, PF, DE, FS, IS, RO, IN, AF, BE, FO, GR, PH, PB, OS, OP, OK]
    split_col: null
```

### C2. QV-Pipe native annotation format is NOT ActivityNet JSON

**File**: `src/data/manifest_builder.py:139-175`, `configs/prepare_manifest.yaml`

The config assumes ActivityNet JSON format:

```yaml
sources:
  - type: activitynet_json
    path: .../qvpipe_train.json
```

The actual QV-Pipe ground truth format (from official `eval_classification.py`) is:

```json
{"video_001": [0, 3], "video_002": [1, 5, 8]}
```

This is a flat dict mapping video_id to a list of integer class indices. The `parse_activitynet_json` function expects each value to be a dict with `.get("subset")`, `.get("annotations")`, etc. When values are lists of integers, `val.get("subset", "train")` raises `AttributeError: 'list' object has no attribute 'get'` — an immediate crash.

**Impact**: The parser cannot handle the native QV-Pipe format. Users must manually convert annotations to ActivityNet format, but this requirement is not documented.

### C3. Integer class indices silently produce empty labels

**File**: `src/data/manifest_builder.py:42-66, 268-277`

Even if QV-Pipe annotations were restructured to work with the parser:

- QV-Pipe annotations use integer indices: `[0, 3, 5]`
- `_to_label_list` converts integers to strings: `["0", "3", "5"]`
- Class names from `sample_submission.csv` are: `["ZC", "CJ", "CK", "ZW", "JG", "SG", "PL", "BX", "CR", "FZ", "FS", "AJ", "CQ", "SL", "QF", "TJ", "TL"]`
- `encode_labels` tries to match `"0"` against `{"ZC": 0, "CJ": 1, ...}` — no match
- All `label_indices` silently become `[]`

**Impact**: All training samples get zero labels. The model trains on all-negative targets with no error or warning. ASL loss still produces gradients (pushing all predictions to 0), so training appears to work but produces a trivially wrong model.

### C4. EMA weights not saved in checkpoint

**File**: `src/engine/trainer.py:244-288`

```python
ema_obj.apply_shadow()      # Replace model params with EMA params
val_loss, val_metrics = evaluate(...)  # val mAP measured with EMA weights
ema_obj.restore()            # Restore ORIGINAL params

save_checkpoint(
    model_state=model.state_dict(),  # Saves ORIGINAL weights, NOT EMA
)
```

The val mAP used to select `best.ckpt` is computed with EMA weights, but the saved checkpoint contains the raw (non-EMA) weights. Inference results will differ from reported val_mAP.

**Impact**: 0.5-2% mAP gap between reported training metrics and actual inference.

---

## HIGH Issues

### H1. No parser for QV-Pipe native JSON format

**File**: `src/data/manifest_builder.py:280-332`

There is no `type: qvpipe_json` source type in `build_manifest`. Users must manually convert QV-Pipe annotations to ActivityNet format, which requires mapping integer indices back to class name strings. This conversion is error-prone and undocumented.

### H2. Sewer-ML ships separate CSV files per split

**File**: `configs/prepare_manifest_sewerml.yaml`

The config expects a single `train_labels.csv` with a `split` column, but Sewer-ML provides three files (`SewerML_Train.csv`, `SewerML_Valid.csv`, `SewerML_Test.csv`) without a split column. Users must either merge files with an added split column, or the code needs to support forcing a split value per source.

### H3. Cache video_id parsing breaks with `__` in video IDs

**File**: `src/data/dataset_superimage.py:52`

```python
vid = stem.split("__")[0]
```

If a video_id contains `__`, the cache filename parsing extracts only the portion before the first `__`, causing cache misses or incorrect label associations.

### H4. No warning for zero-label training samples

**File**: `src/data/manifest_builder.py:268-277`

`encode_labels` silently drops label names not found in `class_to_idx`. No warning is emitted when train samples end up with empty `label_indices`. Combined with C3, the entire dataset could be silently corrupted.

### H5. Label sorting inconsistency between parsers

**Files**: `src/data/manifest_builder.py:160, 227`

`parse_activitynet_json` uses a custom sort (`numeric-first`), while `parse_csv_annotations` uses default lexicographic `sorted()`. The same labels could be ordered differently depending on input source.

---

## MEDIUM Issues

### M1. Deprecated PyTorch AMP imports

**File**: `src/engine/trainer.py:9`

`from torch.cuda.amp import GradScaler, autocast` is deprecated since PyTorch 2.1. Should use `from torch.amp import GradScaler, autocast`.

### M2. `torch.load` without `weights_only`

**Files**: `src/engine/trainer.py:195,358`, `src/scripts/infer.py:25`

PyTorch 2.x warns about security risks. Add `weights_only=True`.

### M3. No class imbalance handling for Sewer-ML

Sewer-ML has extreme class imbalance. Config uses fixed ASL params with no per-class `pos_weight`. Official Sewer-ML evaluation uses class-importance weighted F2 (F2_CIW), but metrics code only computes mAP.

### M4. `_build_stem_index` full recursive scan

**File**: `src/data/manifest_builder.py:404-419`

For Sewer-ML (1.3M images), `data_root.rglob("*")` is very slow. Consider lazy indexing.

### M5. `cache_superimages.py` silently swallows all exceptions

**File**: `src/scripts/cache_superimages.py:99`

```python
except Exception:
    failed.append(video_id)
```

Corrupted videos, permission errors, and OOM are all silently caught with no logged details.

---

## LOW Issues

### L1. VA and ND columns in Sewer-ML

If `label_cols` includes `VA` (continuous water level 0-100%), `parse_csv_annotations` treats any `vv > 0` as a positive label. VA is not a binary defect class and should be excluded.

### L2. QV-Pipe class names are Chinese abbreviations

Class names `ZC, CJ, CK, ZW, JG, SG, PL, BX, CR, FZ, FS, AJ, CQ, SL, QF, TJ, TL` have no human-readable mapping in the codebase.

### L3. No data integrity check after manifest building

Missing video files are only caught at training time, not during manifest creation.

---

## Recommendations

1. **Immediate**: Fix C1-C4 before attempting any training runs
2. **Add a QV-Pipe JSON parser** that handles `{video_id: [class_indices]}` format with class name resolution via `class_map.json`
3. **Add zero-label warnings** in `encode_labels` for non-test samples
4. **Save EMA weights** in `best.ckpt` (apply shadow before saving, restore after)
5. **Document** the expected data format conversion steps in the runbook
