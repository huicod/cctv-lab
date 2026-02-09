from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import average_precision_score


def multilabel_map(y_true: np.ndarray, y_score: np.ndarray, class_names: List[str]) -> Dict[str, object]:
    """
    y_true, y_score: [N, C]
    """
    n_classes = y_true.shape[1]
    ap_per_class: List[float] = []
    for c in range(n_classes):
        gt = y_true[:, c]
        pred = y_score[:, c]
        if gt.sum() <= 0:
            ap_per_class.append(float("nan"))
            continue
        try:
            ap = float(average_precision_score(gt, pred))
        except ValueError:
            ap = float("nan")
        ap_per_class.append(ap)

    map_value = float(np.nanmean(np.array(ap_per_class, dtype=np.float64)))
    per_class = {class_names[i]: (None if np.isnan(ap_per_class[i]) else ap_per_class[i]) for i in range(n_classes)}
    return {
        "mAP": map_value,
        "AP_per_class": per_class,
    }

