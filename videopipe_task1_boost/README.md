# VideoPipe Task1 Boost Pipeline

This project is a full local codebase for **ICPR VideoPipe Challenge Task1**
(multi-label video defect classification on QV-Pipe), focused on leaderboard
improvement.

## Design Goals

- Support uncertain real-world dataset formats before data is mounted.
- Keep training pipeline robust for single-GPU usage.
- Use a high-yield strategy:
  - `RegNet+ (super-image + MIL + ASL)` as main branch.
  - `Video Swin` as auxiliary branch.
  - weighted ensemble + threshold search for final submission.

## Folder Layout

```text
videopipe_task1_boost/
  configs/
  src/
    scripts/
    data/
    models/
    losses/
    engine/
    utils/
```

## Supported Metadata Input

`prepare_manifest.py` can parse either:

1. ActivityNet-like JSON:
   - top-level `database`
   - each item contains `subset`, `file_name` (or `filename`), and `annotations`
2. CSV/TSV:
   - required video id column
   - label column can be comma/space/semicolon separated
3. Hybrid mode with `sample_submission.csv`:
   - class names are inferred from submission columns

## Quick Start

1. Prepare QV-Pipe manifest:

```bash
python -m src.scripts.prepare_manifest --config configs/prepare_manifest.yaml
```

2. Split QV-Pipe folds:

```bash
python -m src.scripts.split_folds --config configs/split_folds.yaml
```

3. Cache super-images:

```bash
python -m src.scripts.cache_superimages --config configs/cache_superimages.yaml
```

4. (Optional, research mode) Sewer-ML pretrain:

```bash
python -m src.scripts.prepare_manifest --config configs/prepare_manifest_sewerml.yaml
python -m src.scripts.split_folds --config configs/split_folds_sewerml.yaml
python -m src.scripts.train --config configs/train_regnet_sewerml_pretrain.yaml
```

5. Train main model:

```bash
python -m src.scripts.train --config configs/train_regnet_main_from_sewerml.yaml
```

6. Train auxiliary Video Swin model:

```bash
python -m src.scripts.train --config configs/train_videoswin_aux.yaml
```

7. Inference:

```bash
python -m src.scripts.infer --config configs/infer_regnet_main.yaml
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml

# Optional: produce val predictions for ensemble weight search
python -m src.scripts.infer --config configs/infer_regnet_main.yaml --set inference.split=val inference.pred_name=pred_regnet_main_val.csv
python -m src.scripts.infer --config configs/infer_videoswin_aux.yaml --set inference.split=val inference.pred_name=pred_videoswin_aux_val.csv
python -m src.scripts.search_ensemble_weights --config configs/search_ensemble_weights.yaml
```

8. Ensemble:

```bash
python -m src.scripts.ensemble --config configs/ensemble.yaml
```

9. Submission:

```bash
python -m src.scripts.submit --config configs/submit.yaml
```

## Notes

- This code only writes inside the current workspace.
- No training is auto-executed.
- Before first run on server, update all dataset and output paths in `configs/`.
- For a single 24GB GPU, start from `train_regnet_main.yaml` as-is and tune only
  `batch_size` / `grad_accum_steps`.
- Full end-to-end runbook is available at
  `videopipe_task1_boost/docs/FULL_PIPELINE_RUNBOOK.md`.
