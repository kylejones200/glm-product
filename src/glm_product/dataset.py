"""Build visitor cohort panels from configured event sources."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from glm_product.config import GlmProductConfig
from glm_product.features import PREDICTOR_PREFIX
from glm_product.schema import PredictionWindowMode
from glm_product.corpus.retailrocket import (
    enrich_event_features,
    is_full_retailrocket_archive,
    normalize_archive_events,
)

FUTURE_OUTCOMES: tuple[str, ...] = (
    "converted_future",
    "activated_future",
    "future_sessions",
    "future_category_switches",
    "future_mean_return_gap_hrs",
)


def load_events_from_config(config: GlmProductConfig) -> pd.DataFrame:
    """Load and normalize events using config paths and column mappings."""
    events_path = config.resolved_events_path()
    corpus_dir = config.events_corpus_dir()
    max_rows = config.input.max_rows

    if is_full_retailrocket_archive(corpus_dir):
        return normalize_archive_events(
            corpus_dir,
            max_rows=max_rows,
            use_cache=max_rows is None,
        )

    raw = pd.read_csv(events_path, nrows=max_rows)
    cols = config.columns
    required = [cols.visitor_id, cols.event_time, cols.event_type, cols.item_id]
    missing = [name for name in required if name not in raw.columns]
    if missing:
        raise ValueError(f"Events file missing columns: {missing}")

    rename = {
        cols.visitor_id: "visitorid",
        cols.event_time: "timestamp",
        cols.event_type: "event",
        cols.item_id: "itemid",
    }
    if cols.category_id in raw.columns:
        rename[cols.category_id] = "category_id"

    events = raw.rename(columns=rename)
    if "category_id" not in events.columns:
        events["category_id"] = "-1"
    else:
        events["category_id"] = events["category_id"].astype(str)

    return enrich_event_features(events)


def _aggregate_slice(events: pd.DataFrame) -> dict[str, float | int | str]:
    if events.empty:
        return {
            "n_events": 0,
            "n_views": 0,
            "n_carts": 0,
            "n_txn": 0,
            "category_switches": 0,
            "n_sessions": 0,
            "n_categories": 0,
            "n_items": 0,
            "after_hours_pct": 0.0,
            "weekend_pct": 0.0,
            "mean_return_gap_hrs": 0.0,
            "converted": 0,
            "activated": 0,
            "top_category": "-1",
            "max_timestamp": np.nan,
        }
    gaps = events["response_time_hours"]
    positive_gaps = gaps[gaps > 0]
    return {
        "n_events": len(events),
        "n_views": int((events["event"] == "view").sum()),
        "n_carts": int((events["event"] == "addtocart").sum()),
        "n_txn": int((events["event"] == "transaction").sum()),
        "category_switches": int(events["handoff"].sum()),
        "n_sessions": int(events["session_key"].nunique()),
        "n_categories": int(events["category_id"].nunique()),
        "n_items": int(events["itemid"].nunique()),
        "after_hours_pct": float(events["after_hours"].mean()),
        "weekend_pct": float(events["weekend"].mean()),
        "mean_return_gap_hrs": float(positive_gaps.mean()) if len(positive_gaps) else 0.0,
        "converted": int((events["event"] == "transaction").any()),
        "activated": int((events["event"] == "addtocart").any()),
        "top_category": str(events["category_id"].mode().iloc[0]) if len(events) else "-1",
        "max_timestamp": float(events["timestamp"].max()),
    }


def _prediction_mask(
    group: pd.DataFrame,
    mode: PredictionWindowMode,
    *,
    first_n_events: int,
) -> pd.Series:
    group = group.sort_values("timestamp")
    if mode == "first_day":
        return group["days_since_first"] <= 1.0
    if mode == "first_session":
        first_session = group["session_key"].iloc[0]
        return group["session_key"] == first_session
    if mode == "first_n_events":
        head_idx = set(group.head(first_n_events).index)
        return group.index.isin(head_idx)
    raise ValueError(f"Unknown prediction window mode {mode!r}")


def _split_visitor_events(
    group: pd.DataFrame,
    mode: PredictionWindowMode,
    *,
    window_days: float,
    first_n_events: int,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    group = group.sort_values("timestamp")
    first_ts = float(group["timestamp"].iloc[0])
    pred_mask = _prediction_mask(group, mode, first_n_events=first_n_events)
    pred_events = group.loc[pred_mask]
    pred_end = float(pred_events["timestamp"].max()) if not pred_events.empty else first_ts
    outcome_events = group[
        (group["timestamp"] > pred_end) & (group["days_since_first"] <= window_days)
    ]
    return pred_events, outcome_events, first_ts


def verify_no_leakage(cohort: pd.DataFrame) -> dict[str, bool | int]:
    """Confirm prediction timestamps never exceed outcome start per visitor."""
    if "pred_max_timestamp" not in cohort.columns or "outcome_min_timestamp" not in cohort.columns:
        return {"checked": False}
    has_outcome = cohort["outcome_min_timestamp"].notna()
    if not has_outcome.any():
        return {"checked": True, "visitors_with_outcome_events": 0, "leakage_violations": 0}
    subset = cohort[has_outcome]
    violations = int((subset["pred_max_timestamp"] >= subset["outcome_min_timestamp"]).sum())
    return {
        "checked": True,
        "visitors_with_outcome_events": int(has_outcome.sum()),
        "leakage_violations": violations,
    }


def build_cohort_from_config(config: GlmProductConfig) -> pd.DataFrame:
    return build_predictive_cohort_from_config(config)


def build_predictive_cohort_from_config(config: GlmProductConfig) -> pd.DataFrame:
    events = load_events_from_config(config)
    return _build_cohort_from_events(
        events,
        window_days=config.windows.outcome_window.days,
        prediction_mode=config.windows.prediction_window.type,
        first_n_events=config.windows.prediction_window.n_events,
        min_events=config.min_events,
    )


def _build_cohort_from_events_python(
    events: pd.DataFrame,
    *,
    window_days: int,
    prediction_mode: PredictionWindowMode,
    first_n_events: int,
    min_events: int,
) -> pd.DataFrame:
    """Pure-Python reference cohort builder (slow on million-visitor corpora)."""
    events = events.sort_values(["visitorid", "timestamp"])
    first_ts = events.groupby("visitorid")["timestamp"].transform("min")
    events["days_since_first"] = (events["timestamp"] - first_ts) / (1000 * 60 * 60 * 24)
    windowed = events[events["days_since_first"] <= window_days].copy()

    rows: list[dict] = []
    for visitorid, group in windowed.groupby("visitorid", sort=False):
        pred_events, outcome_events, first_seen = _split_visitor_events(
            group,
            prediction_mode,
            window_days=window_days,
            first_n_events=first_n_events,
        )
        pred = _aggregate_slice(pred_events)
        row: dict = {
            "visitorid": visitorid,
            "first_seen": first_seen,
            "pred_max_timestamp": pred["max_timestamp"],
            "outcome_min_timestamp": (
                float(outcome_events["timestamp"].min()) if not outcome_events.empty else np.nan
            ),
        }
        for key, value in pred.items():
            if key == "max_timestamp":
                continue
            row[f"{PREDICTOR_PREFIX}{key}"] = value
        row["converted_future"] = int((outcome_events["event"] == "transaction").any()) if len(outcome_events) else 0
        row["activated_future"] = int((outcome_events["event"] == "addtocart").any()) if len(outcome_events) else 0
        row["future_sessions"] = int(outcome_events["session_key"].nunique()) if len(outcome_events) else 0
        row["future_category_switches"] = int(outcome_events["handoff"].sum()) if len(outcome_events) else 0
        gaps = outcome_events["response_time_hours"] if len(outcome_events) else pd.Series(dtype=float)
        positive = gaps[gaps > 0]
        row["future_mean_return_gap_hrs"] = float(positive.mean()) if len(positive) else 0.0
        rows.append(row)

    cohort = pd.DataFrame(rows)
    cohort = cohort[cohort[f"{PREDICTOR_PREFIX}n_events"] >= min_events].reset_index(drop=True)
    return cohort


def _build_cohort_from_events(
    events: pd.DataFrame,
    *,
    window_days: int,
    prediction_mode: PredictionWindowMode,
    first_n_events: int,
    min_events: int,
) -> pd.DataFrame:
    """Build per-visitor rows with strict prediction/outcome window separation.

    Uses the Rust hot path when ``glm_product_cohort`` is installed.
    """
    from glm_product.cohort_rust import build_cohort_rust, rust_available

    if rust_available():
        return build_cohort_rust(
            events,
            window_days=window_days,
            prediction_mode=prediction_mode,
            first_n_events=first_n_events,
            min_events=min_events,
        )
    return _build_cohort_from_events_python(
        events,
        window_days=window_days,
        prediction_mode=prediction_mode,
        first_n_events=first_n_events,
        min_events=min_events,
    )


def build_predictive_cohort(
    archive_path: Path,
    *,
    window_days: int = 30,
    prediction_mode: PredictionWindowMode = "first_day",
    first_n_events: int = 5,
    max_rows: int | None = None,
    min_events: int = 1,
) -> pd.DataFrame:
    """Build per-visitor rows with strict prediction/outcome window separation."""
    archive_path = Path(archive_path)
    events_csv = archive_path / "events.csv"
    if not events_csv.exists():
        raise FileNotFoundError(f"Archive not found at {archive_path} (expected events.csv)")

    if is_full_retailrocket_archive(archive_path):
        events = normalize_archive_events(archive_path, max_rows=max_rows, use_cache=max_rows is None)
    else:
        raw = pd.read_csv(events_csv, nrows=max_rows)
        if "categoryid" in raw.columns:
            raw = raw.assign(category_id=raw["categoryid"].astype(str))
        elif "category_id" not in raw.columns:
            raw = raw.assign(category_id="-1")
        events = enrich_event_features(raw)

    return _build_cohort_from_events(
        events,
        window_days=window_days,
        prediction_mode=prediction_mode,
        first_n_events=first_n_events,
        min_events=min_events,
    )


def build_visitor_cohort(
    archive_path: Path,
    *,
    window_days: int = 30,
    early_days: float = 1.0,
    max_rows: int | None = None,
    min_events: int = 1,
    prediction_mode: PredictionWindowMode = "first_day",
) -> pd.DataFrame:
    """Backward-compatible wrapper around :func:`build_predictive_cohort`."""
    _ = early_days
    return build_predictive_cohort(
        archive_path,
        window_days=window_days,
        prediction_mode=prediction_mode,
        max_rows=max_rows,
        min_events=min_events,
    )
