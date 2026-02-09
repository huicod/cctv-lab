from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
import zipfile

import pandas as pd


def build_submission_from_sample(sample_csv: str | Path, pred_csv: str | Path, out_csv: str | Path) -> Tuple[pd.DataFrame, List[str]]:
    sample_df = pd.read_csv(sample_csv)
    pred_df = pd.read_csv(pred_csv)

    id_col = sample_df.columns[0]
    cls_cols = list(sample_df.columns[1:])

    missing_cols = [c for c in cls_cols if c not in pred_df.columns]
    if missing_cols:
        raise ValueError(f"Prediction file missing class columns: {missing_cols}")
    if id_col not in pred_df.columns:
        raise ValueError(f"Prediction file missing id column: {id_col}")

    pred_map = pred_df.set_index(id_col)
    ordered = sample_df[[id_col]].copy()
    for c in cls_cols:
        ordered[c] = ordered[id_col].map(pred_map[c])

    if ordered[cls_cols].isna().any().any():
        na_ids = ordered.loc[ordered[cls_cols].isna().any(axis=1), id_col].tolist()[:10]
        raise ValueError(f"Some sample IDs are missing in predictions, first IDs: {na_ids}")

    for c in cls_cols:
        ordered[c] = ordered[c].clip(0.0, 1.0)

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered.to_csv(out_path, index=False)
    return ordered, cls_cols


def zip_submission(csv_path: str | Path, zip_path: str | Path, arcname: str | None = None) -> None:
    csv_path = Path(csv_path)
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname=arcname or csv_path.name)

