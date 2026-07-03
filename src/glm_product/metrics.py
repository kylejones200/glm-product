"""Shared evaluation metrics for GLM validation and baselines."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)


def mean_deviance(y: np.ndarray, mu: np.ndarray, family) -> float:
    dev = family.deviance(np.asarray(y, dtype=float), np.asarray(mu, dtype=float))
    return float(np.sum(dev) / max(len(y), 1))


def decile_table(y: np.ndarray, mu: np.ndarray, *, n_bins: int = 10) -> list[dict[str, float]]:
    if len(y) == 0:
        return []
    order = np.argsort(mu)
    bins = np.array_split(order, n_bins)
    rows: list[dict[str, float]] = []
    for i, idx in enumerate(bins, start=1):
        if len(idx) == 0:
            continue
        rows.append(
            {
                "decile": float(i),
                "n": float(len(idx)),
                "predicted_mean": float(np.mean(mu[idx])),
                "actual_mean": float(np.mean(y[idx])),
            }
        )
    return rows


def lift_at_k(y: np.ndarray, scores: np.ndarray, k: float) -> float:
    if len(y) == 0 or float(np.sum(y)) == 0:
        return 0.0
    n_top = max(1, int(len(y) * k))
    order = np.argsort(-scores)
    top = order[:n_top]
    base = float(np.mean(y))
    return float(np.mean(y[top]) / base) if base > 0 else 0.0


def top_decile_capture_rate(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if len(y) == 0 or float(np.sum(y)) == 0:
        return 0.0
    n_top = max(1, int(len(y) * 0.10))
    order = np.argsort(-scores)
    return float(np.sum(y[order[:n_top]]) / np.sum(y))


def evaluate_binary(y: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    prob = np.clip(np.asarray(prob, dtype=float), 1e-9, 1 - 1e-9)
    if len(np.unique(y)) < 2:
        return {
            "auc": float("nan"),
            "pr_auc": float("nan"),
            "log_loss": float("nan"),
            "brier": float("nan"),
        }
    return {
        "auc": float(roc_auc_score(y, prob)),
        "pr_auc": float(average_precision_score(y, prob)),
        "log_loss": float(log_loss(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
    }


def evaluate_regression(y: np.ndarray, mu: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    return {
        "mae": float(mean_absolute_error(y, mu)),
        "rmse": float(np.sqrt(mean_squared_error(y, mu))),
    }


def scalar_metrics(payload: dict[str, Any]) -> dict[str, float]:
    return {k: float(v) for k, v in payload.items() if isinstance(v, (int, float))}
