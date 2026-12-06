"""Метрики классификации и регрессии (одинаковые для всех моделей)."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score)


def best_threshold(y_true, prob):
    """Порог, максимизирующий F1 — подбирается ТОЛЬКО на валидации."""
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y_true, prob >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


def classification_metrics(y_true, prob, threshold):
    pred = prob >= threshold
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
    }


def regression_metrics(y_true_min, pred_min):
    return {
        "mae_min": mean_absolute_error(y_true_min, pred_min),
        "rmse_min": float(np.sqrt(mean_squared_error(y_true_min, pred_min))),
        "r2": r2_score(y_true_min, pred_min),
        "median_ae_min": float(np.median(np.abs(y_true_min - pred_min))),
    }


def all_metrics(y_cls, prob, y_min, pred_min, threshold):
    m = {f"cls_{k}": float(v) for k, v in classification_metrics(y_cls, prob, threshold).items()}
    m.update({f"reg_{k}": float(v) for k, v in regression_metrics(y_min, pred_min).items()})
    return m
