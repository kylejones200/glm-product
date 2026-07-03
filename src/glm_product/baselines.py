"""Simple product baselines for GLM validation on the chronological test set."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from statsmodels.genmod.families import Binomial, Gamma, NegativeBinomial, Poisson
from statsmodels.genmod.families.links import Log as LogLink

from glm_product.features import enrich_predictor_features
from glm_product.metrics import (
    decile_table,
    evaluate_binary,
    evaluate_regression,
    lift_at_k,
    mean_deviance,
    top_decile_capture_rate,
)
from glm_product.schema import ModelSpec, OutcomeType

BINARY_BASELINES: tuple[str, ...] = (
    "base_rate_model",
    "category_base_rate_model",
    "return_visitor_base_rate_model",
    "browse_depth_bucket_base_rate_model",
)

COUNT_BASELINES: tuple[str, ...] = (
    "train_mean_count_model",
    "category_mean_count_model",
    "browse_depth_bucket_mean_count_model",
)

SWITCH_BASELINES: tuple[str, ...] = (
    "train_mean_switch_model",
    "category_mean_switch_model",
    "browse_depth_bucket_switch_model",
)

GAP_BASELINES: tuple[str, ...] = (
    "train_median_gap_model",
    "category_median_gap_model",
    "browse_depth_bucket_median_gap_model",
)

RARE_EVENT_BASE_RATE = 0.0025
BROWSE_DEPTH_COL = "pred_n_events"
CATEGORY_COL = "pred_top_category"
RETURN_VISITOR_COL = "pred_return_visitor"

ProductUsefulnessStatus = Literal[
    "PRODUCT_USEFUL",
    "NOT_PRODUCT_USEFUL",
    "RARE_EVENT_DIRECTIONAL",
    "INSUFFICIENT_DATA",
]


def _ensure_features(frame: pd.DataFrame) -> pd.DataFrame:
    if "pred_log_items" not in frame.columns:
        return enrich_predictor_features(frame)
    return frame


def _browse_depth_bucket_edges(train: pd.DataFrame, *, n_buckets: int = 4) -> np.ndarray:
    values = pd.to_numeric(train[BROWSE_DEPTH_COL], errors="coerce").fillna(0.0)
    if values.nunique() <= 1:
        return np.array([-np.inf, np.inf])
    quantiles = np.linspace(0, 1, min(n_buckets, values.nunique()) + 1)
    edges = np.unique(np.quantile(values, quantiles))
    if len(edges) < 2:
        return np.array([-np.inf, np.inf])
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def _assign_browse_depth_buckets(frame: pd.DataFrame, edges: np.ndarray) -> pd.Series:
    values = pd.to_numeric(frame[BROWSE_DEPTH_COL], errors="coerce").fillna(0.0)
    return pd.cut(values, bins=edges, include_lowest=True).astype(str)


def _family_for_outcome(outcome: str, outcome_type: OutcomeType):
    if outcome_type == "binary":
        return Binomial()
    if outcome == "future_category_switches":
        return NegativeBinomial()
    if outcome_type == "positive_continuous":
        return Gamma(link=LogLink())
    return Poisson()



def _aggregate_stat(train: pd.DataFrame, outcome: str, *, use_median: bool) -> float:
    series = pd.to_numeric(train[outcome], errors="coerce").dropna()
    if series.empty:
        return 0.0
    return float(series.median() if use_median else series.mean())


def _predict_constant(train: pd.DataFrame, test: pd.DataFrame, outcome: str, *, use_median: bool) -> np.ndarray:
    value = _aggregate_stat(train, outcome, use_median=use_median)
    return np.full(len(test), value, dtype=float)


def _predict_grouped(
    train: pd.DataFrame,
    test: pd.DataFrame,
    outcome: str,
    group_col: str,
    *,
    use_median: bool,
) -> np.ndarray:
    grouped = train.groupby(group_col, dropna=False)[outcome]
    mapping = grouped.median() if use_median else grouped.mean()
    fallback = _aggregate_stat(train, outcome, use_median=use_median)
    return test[group_col].map(mapping).fillna(fallback).astype(float).to_numpy()


def _predict_browse_depth_bucket(
    train: pd.DataFrame,
    test: pd.DataFrame,
    outcome: str,
    *,
    use_median: bool,
) -> np.ndarray:
    edges = _browse_depth_bucket_edges(train)
    train_buckets = _assign_browse_depth_buckets(train, edges)
    test_buckets = _assign_browse_depth_buckets(test, edges)
    train_work = train.assign(_browse_bucket=train_buckets)
    test_work = test.assign(_browse_bucket=test_buckets)
    return _predict_grouped(
        train_work,
        test_work,
        outcome,
        "_browse_bucket",
        use_median=use_median,
    )


def baseline_names_for_outcome(outcome: str, outcome_type: OutcomeType) -> tuple[str, ...]:
    if outcome_type == "binary":
        return BINARY_BASELINES
    if outcome == "future_category_switches":
        return SWITCH_BASELINES
    if outcome == "future_mean_return_gap_hrs":
        return GAP_BASELINES
    if outcome_type == "count":
        return COUNT_BASELINES
    return ()


def predict_baseline(
    baseline_name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    outcome: str,
    outcome_type: OutcomeType,
) -> np.ndarray:
    train = _ensure_features(train)
    test = _ensure_features(test)
    use_median = outcome == "future_mean_return_gap_hrs" or "median" in baseline_name

    if baseline_name in {"base_rate_model", "train_mean_count_model", "train_mean_switch_model", "train_median_gap_model"}:
        return _predict_constant(train, test, outcome, use_median=use_median)
    if baseline_name in {
        "category_base_rate_model",
        "category_mean_count_model",
        "category_mean_switch_model",
        "category_median_gap_model",
    }:
        return _predict_grouped(train, test, outcome, CATEGORY_COL, use_median=use_median)
    if baseline_name == "return_visitor_base_rate_model":
        return _predict_grouped(train, test, outcome, RETURN_VISITOR_COL, use_median=False)
    if baseline_name in {
        "browse_depth_bucket_base_rate_model",
        "browse_depth_bucket_mean_count_model",
        "browse_depth_bucket_switch_model",
        "browse_depth_bucket_median_gap_model",
    }:
        return _predict_browse_depth_bucket(train, test, outcome, use_median=use_median)
    raise ValueError(f"Unknown baseline {baseline_name!r}")


def evaluate_baseline_predictions(
    y: np.ndarray,
    mu: np.ndarray,
    *,
    outcome_type: OutcomeType,
    outcome: str,
) -> dict[str, Any]:
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    family = _family_for_outcome(outcome, outcome_type)
    metrics: dict[str, Any] = {
        "mean_deviance": mean_deviance(y, mu, family),
        **evaluate_regression(y, mu),
        "calibration_deciles": decile_table(y, mu),
    }
    if outcome_type == "binary":
        prob = np.clip(mu, 1e-9, 1 - 1e-9)
        y_int = y.astype(int)
        metrics.update(evaluate_binary(y_int, prob))
        metrics["lift_top_5pct"] = lift_at_k(y_int, prob, 0.05)
        metrics["lift_top_10pct"] = lift_at_k(y_int, prob, 0.10)
        metrics["lift_top_20pct"] = lift_at_k(y_int, prob, 0.20)
        metrics["top_decile_capture_rate"] = top_decile_capture_rate(y_int, prob)
    return metrics


def evaluate_baselines_on_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
    spec: ModelSpec,
) -> dict[str, dict[str, Any]]:
    train = _ensure_features(train)
    test = _ensure_features(test)
    y = pd.to_numeric(test[spec.outcome], errors="coerce")
    if spec.outcome_type == "positive_continuous":
        mask = y > spec.min_positive
        test = test.loc[mask].copy()
        y = y.loc[mask]
    y_arr = y.to_numpy(dtype=float)
    if len(y_arr) == 0:
        return {}
    results: dict[str, dict[str, Any]] = {}
    for name in baseline_names_for_outcome(spec.outcome, spec.outcome_type):
        mu = predict_baseline(name, train, test, spec.outcome, spec.outcome_type)
        results[name] = evaluate_baseline_predictions(
            y_arr,
            mu,
            outcome_type=spec.outcome_type,
            outcome=spec.outcome,
        )
    return results


def select_best_baseline(
    baseline_results: dict[str, dict[str, Any]],
    *,
    outcome_type: OutcomeType,
) -> str | None:
    if not baseline_results:
        return None
    if outcome_type == "binary":
        return max(
            baseline_results,
            key=lambda name: (
                baseline_results[name].get("pr_auc", float("-inf")),
                -baseline_results[name].get("brier", float("inf")),
            ),
        )
    return min(baseline_results, key=lambda name: baseline_results[name].get("mean_deviance", float("inf")))


def _glm_beats(metric: str, glm_value: float, baseline_value: float) -> bool | None:
    if not np.isfinite(glm_value) or not np.isfinite(baseline_value):
        return None
    higher_is_better = metric in {"auc", "pr_auc", "lift_top_5pct", "lift_top_10pct", "lift_top_20pct", "top_decile_capture_rate"}
    if higher_is_better:
        return glm_value > baseline_value
    return glm_value < baseline_value


def compare_glm_vs_best_baseline(
    glm_metrics: dict[str, Any],
    baseline_results: dict[str, dict[str, Any]],
    *,
    spec: ModelSpec,
    base_rate: float | None,
) -> tuple[dict[str, Any], ProductUsefulnessStatus]:
    best_name = select_best_baseline(baseline_results, outcome_type=spec.outcome_type)
    if best_name is None:
        return {}, "INSUFFICIENT_DATA"
    best_metrics = baseline_results[best_name]

    comparison_keys: list[str]
    if spec.outcome_type == "binary":
        comparison_keys = [
            "auc",
            "pr_auc",
            "log_loss",
            "brier",
            "lift_top_5pct",
            "lift_top_10pct",
            "lift_top_20pct",
            "top_decile_capture_rate",
        ]
    else:
        comparison_keys = ["mean_deviance", "mae", "rmse"]

    glm_beats: dict[str, bool | None] = {}
    for key in comparison_keys:
        glm_beats[key] = _glm_beats(key, float(glm_metrics.get(key, float("nan"))), float(best_metrics.get(key, float("nan"))))

    summary = {
        "outcome": spec.outcome,
        "model_name": spec.name,
        "best_baseline": best_name,
        "glm": {k: glm_metrics.get(k) for k in comparison_keys},
        "best_baseline_metrics": {k: best_metrics.get(k) for k in comparison_keys},
        "glm_beats_baseline": glm_beats,
        "glm_calibration_deciles": glm_metrics.get("calibration_deciles", []),
        "best_baseline_calibration_deciles": best_metrics.get("calibration_deciles", []),
    }

    status = _product_usefulness_status(spec, glm_beats, base_rate)
    summary["product_usefulness_status"] = status
    return summary, status


def _product_usefulness_status(
    spec: ModelSpec,
    glm_beats: dict[str, bool | None],
    base_rate: float | None,
) -> ProductUsefulnessStatus:
    def _wins(*keys: str) -> bool:
        return all(glm_beats.get(key) is True for key in keys)

    if spec.outcome == "activated_future":
        return "PRODUCT_USEFUL" if _wins("pr_auc", "brier", "lift_top_10pct") else "NOT_PRODUCT_USEFUL"
    if spec.outcome == "converted_future":
        if base_rate is not None and base_rate < RARE_EVENT_BASE_RATE:
            return "RARE_EVENT_DIRECTIONAL"
        return "PRODUCT_USEFUL" if _wins("pr_auc", "lift_top_10pct") else "NOT_PRODUCT_USEFUL"
    if spec.outcome_type in {"count", "positive_continuous"}:
        return "PRODUCT_USEFUL" if _wins("mean_deviance", "mae") else "NOT_PRODUCT_USEFUL"
    return "NOT_PRODUCT_USEFUL"


def run_baseline_challenge(
    train: pd.DataFrame,
    test: pd.DataFrame,
    spec: ModelSpec,
    glm_test_metrics: dict[str, Any],
    *,
    base_rate: float | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], ProductUsefulnessStatus]:
    baseline_results = evaluate_baselines_on_test(train, test, spec)
    summary, status = compare_glm_vs_best_baseline(
        glm_test_metrics,
        baseline_results,
        spec=spec,
        base_rate=base_rate,
    )
    return baseline_results, summary, status
