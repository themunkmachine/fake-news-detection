from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np
from sklearn import metrics as skm

__all__ = [
    "ClassificationMetrics",
    "RegressionMetrics",
    "classification_summary",
    "regression_summary",
]


def _ensure_same_length(*arrays: Iterable) -> None:
    lengths = [len(arr) for arr in arrays]
    if len(set(lengths)) != 1:
        raise ValueError(f"All inputs must have the same length, got {lengths}")


@dataclass
class ClassificationMetrics:
    """Container for the most common classification diagnostics in plain terms."""
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: np.ndarray
    roc_auc: Optional[float]
    roc_curve: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]


@dataclass
class RegressionMetrics:
    """Container that holds regression error numbers so you can see how far predictions stray."""
    mean_absolute_error: float
    mean_squared_error: float
    root_mean_squared_error: float
    median_absolute_error: float
    r2: float
    maximum_error: float


def classification_summary(
    y_true: Iterable,
    y_pred: Iterable,
    y_score: Optional[Iterable] = None,
    pos_label: int = 1,
) -> ClassificationMetrics:
    """Return classification metrics plus ROC info when scores are available."""
    y_true, y_pred = map(np.asarray, (y_true, y_pred))
    _ensure_same_length(y_true, y_pred)

    cm = skm.confusion_matrix(y_true, y_pred)
    precision = skm.precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
    recall = skm.recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
    f1 = skm.f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
    accuracy = skm.accuracy_score(y_true, y_pred)

    roc_tuple = None
    roc_auc = None
    if y_score is not None:
        y_score = np.asarray(y_score)
        _ensure_same_length(y_true, y_score)
        fpr, tpr, thresholds = skm.roc_curve(y_true, y_score, pos_label=pos_label)
        roc_auc = skm.roc_auc_score(y_true, y_score)
        roc_tuple = (fpr, tpr, thresholds)

    return ClassificationMetrics(
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        confusion_matrix=cm,
        roc_auc=roc_auc,
        roc_curve=roc_tuple,
    )


def regression_summary(y_true: Iterable, y_pred: Iterable) -> RegressionMetrics:
    """Return standard regression error statistics."""
    y_true, y_pred = map(np.asarray, (y_true, y_pred))
    _ensure_same_length(y_true, y_pred)

    mae = skm.mean_absolute_error(y_true, y_pred)
    mse = skm.mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    medae = skm.median_absolute_error(y_true, y_pred)
    r2 = skm.r2_score(y_true, y_pred)
    max_err = skm.max_error(y_true, y_pred)

    return RegressionMetrics(
        mean_absolute_error=mae,
        mean_squared_error=mse,
        root_mean_squared_error=rmse,
        median_absolute_error=medae,
        r2=r2,
        maximum_error=max_err,
    )
