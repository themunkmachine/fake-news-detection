"""Quick sanity checks for the scoring helpers before hooking them up to real models."""

from __future__ import annotations

from typing import List

import numpy as np

from scoring import classification_summary, regression_summary


def _approx_equal(value: float, expected: float, eps: float = 1e-8) -> bool:
    return abs(value - expected) < eps


def test_classification_metrics() -> List[str]:
    y_true = [1, 0, 1, 1, 0]
    y_pred = [1, 0, 0, 1, 1]
    y_score = [0.8, 0.1, 0.4, 0.7, 0.6]

    metrics = classification_summary(y_true, y_pred, y_score=y_score, pos_label=1)

    errors = []
    if not _approx_equal(metrics.accuracy, 0.6):
        errors.append("accuracy should be 0.6")
    if not _approx_equal(metrics.precision, 2 / 3):
        errors.append("precision should be 2/3")
    if not _approx_equal(metrics.recall, 2 / 3):
        errors.append("recall should be 2/3")
    if not _approx_equal(metrics.f1, 2 / 3):
        errors.append("f1 should be 2/3")
    if metrics.roc_auc is None or not (0 <= metrics.roc_auc <= 1):
        errors.append("roc_auc should exist and be between 0 and 1")
    if metrics.confusion_matrix.shape != (2, 2):
        errors.append("confusion matrix should be 2x2")
    return errors


def test_regression_metrics() -> List[str]:
    y_true = [10.0, 15.0, 20.0]
    y_pred = [11.0, 14.5, 18.0]

    metrics = regression_summary(y_true, y_pred)

    errors = []
    if not _approx_equal(metrics.mean_absolute_error, (1 + 0.5 + 2) / 3):
        errors.append("MAE should match the average absolute error")
    if not _approx_equal(metrics.mean_squared_error, (1 + 0.25 + 4) / 3):
        errors.append("MSE should match the average squared error")
    if metrics.root_mean_squared_error <= 0:
        errors.append("RMSE should be positive")
    if metrics.maximum_error < 2:
        errors.append("maximum error should be at least 2")
    if metrics.r2 > 1 or metrics.r2 < -1:
        errors.append("R² should be within [-1, 1]")
    return errors


def main() -> None:
    all_errors = test_classification_metrics() + test_regression_metrics()
    if all_errors:
        print("FAILED TESTS:")
        for error in all_errors:
            print(" -", error)
        raise SystemExit(1)

    print("All scoring checks passed.")


if __name__ == "__main__":
    main()
