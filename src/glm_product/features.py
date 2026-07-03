"""Feature construction for GLM product analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from glm_product.schema import PredictionWindowMode

PREDICTOR_PREFIX = "pred_"


def enrich_predictor_features(cohort: pd.DataFrame) -> pd.DataFrame:
    out = cohort.copy()
    out["pred_log_views"] = np.log1p(out[f"{PREDICTOR_PREFIX}n_views"].fillna(0))
    out["pred_log_items"] = np.log1p(out[f"{PREDICTOR_PREFIX}n_items"].fillna(0))
    out["pred_log_category_switches"] = np.log1p(out[f"{PREDICTOR_PREFIX}category_switches"].fillna(0))
    out["pred_multi_category"] = (out[f"{PREDICTOR_PREFIX}n_categories"].fillna(1) > 1).astype(int)
    out["pred_return_visitor"] = (out[f"{PREDICTOR_PREFIX}n_sessions"].fillna(1) > 1).astype(int)
    return out


def summarize_outcomes(cohort: pd.DataFrame) -> dict[str, dict[str, float]]:
    summaries: dict[str, dict[str, float]] = {}
    specs: list[tuple[str, str]] = [
        ("converted_future", "binary"),
        ("activated_future", "binary"),
        ("future_sessions", "count"),
        ("future_category_switches", "count"),
        ("future_mean_return_gap_hrs", "positive_continuous"),
    ]
    for column, outcome_type in specs:
        if column not in cohort.columns:
            continue
        series = pd.to_numeric(cohort[column], errors="coerce").dropna()
        mean = float(series.mean())
        var = float(series.var())
        summaries[column] = {
            "outcome_type": outcome_type,
            "mean": mean,
            "variance": var,
            "dispersion_ratio": float(var / mean) if mean > 0 else 0.0,
            "min": float(series.min()),
            "max": float(series.max()),
            "positive_rate": float((series > 0).mean()) if outcome_type != "binary" else float(series.mean()),
        }
    return summaries


def prediction_window_label(mode: PredictionWindowMode, *, first_n_events: int = 5) -> str:
    if mode == "first_day":
        return "first 24 hours"
    if mode == "first_session":
        return "first session"
    if mode == "first_n_events":
        return f"first {first_n_events} events"
    return mode
