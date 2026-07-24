"""Python bridge to the Rust cohort hot path (`glm_product_cohort`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from glm_product.features import PREDICTOR_PREFIX
from glm_product.schema import PredictionWindowMode

EVENT_CODE = {"view": 0, "addtocart": 1, "transaction": 2}

try:
    import glm_product_cohort as _rust

    RUST_AVAILABLE = True
except ImportError:  # pragma: no cover - optional native accel
    _rust = None
    RUST_AVAILABLE = False


def rust_available() -> bool:
    return RUST_AVAILABLE


def _category_codes(categories: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Encode category labels; codes ordered by sorted unique labels for mode ties."""
    labels = categories.astype(str).to_numpy()
    uniques = np.sort(pd.unique(labels))
    lookup = {label: idx for idx, label in enumerate(uniques.tolist())}
    codes = np.fromiter((lookup[label] for label in labels), dtype=np.uint32, count=len(labels))
    return codes, uniques.astype(object)


def _event_codes(events: pd.Series) -> np.ndarray:
    mapped = events.astype(str).map(EVENT_CODE).fillna(255)
    return mapped.to_numpy(dtype=np.uint8)


def _session_ids(events: pd.DataFrame) -> np.ndarray:
    if "session_id" in events.columns:
        return pd.to_numeric(events["session_id"], errors="coerce").fillna(0).astype(np.int32).to_numpy()
    if "session_key" in events.columns:
        # Derive dense per-visitor session ids from session_key strings.
        keys = events["session_key"].astype(str)
        visitor = events["visitorid"].to_numpy()
        # factorize globally is fine for uniqueness within visitor slices
        codes, _ = pd.factorize(keys, sort=False)
        return codes.astype(np.int32)
    if RUST_AVAILABLE:
        visitorid = events["visitorid"].to_numpy(dtype=np.int64, copy=False)
        timestamp = events["timestamp"].to_numpy(dtype=np.int64, copy=False)
        return np.asarray(_rust.assign_sessions(visitorid, timestamp), dtype=np.int32)
    raise ValueError("Events need session_id, session_key, or the Rust extension")


def build_cohort_rust(
    events: pd.DataFrame,
    *,
    window_days: int,
    prediction_mode: PredictionWindowMode,
    first_n_events: int,
    min_events: int,
) -> pd.DataFrame:
    """Build the predictive cohort using the Rust extension."""
    if not RUST_AVAILABLE:
        raise RuntimeError("glm_product_cohort extension is not installed")

    frame = events
    required = {
        "visitorid",
        "timestamp",
        "event",
        "itemid",
        "category_id",
        "handoff",
        "response_time_hours",
        "after_hours",
        "weekend",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Events missing required columns for Rust cohort: {sorted(missing)}")

    visitorid = pd.to_numeric(frame["visitorid"], errors="coerce").fillna(-1).astype(np.int64).to_numpy()
    timestamp = pd.to_numeric(frame["timestamp"], errors="coerce").fillna(0).astype(np.int64).to_numpy()
    itemid = pd.to_numeric(frame["itemid"], errors="coerce").fillna(-1).astype(np.int64).to_numpy()
    category_code, category_labels = _category_codes(frame["category_id"])
    event_code = _event_codes(frame["event"])
    session_id = _session_ids(frame)
    handoff = pd.to_numeric(frame["handoff"], errors="coerce").fillna(0).astype(np.uint8).to_numpy()
    response_time_hours = (
        pd.to_numeric(frame["response_time_hours"], errors="coerce").fillna(0.0).astype(np.float64).to_numpy()
    )
    after_hours = pd.to_numeric(frame["after_hours"], errors="coerce").fillna(0).astype(np.uint8).to_numpy()
    weekend = pd.to_numeric(frame["weekend"], errors="coerce").fillna(0).astype(np.uint8).to_numpy()

    payload: dict[str, Any] = _rust.build_cohort(
        visitorid,
        timestamp,
        event_code,
        itemid,
        category_code,
        session_id,
        handoff,
        response_time_hours,
        after_hours,
        weekend,
        prediction_mode=prediction_mode,
        window_days=float(window_days),
        first_n_events=int(first_n_events),
        min_events=int(min_events),
    )

    cohort = pd.DataFrame({key: np.asarray(value) for key, value in payload.items()})
    top_codes = cohort.pop("pred_top_category_code").to_numpy(dtype=np.uint32)
    if len(category_labels) == 0:
        cohort[f"{PREDICTOR_PREFIX}top_category"] = "-1"
    else:
        # code 0 is valid; empty pred filtered by min_events so labels[top_codes] is safe
        labels = category_labels.tolist()
        cohort[f"{PREDICTOR_PREFIX}top_category"] = [
            labels[int(code)] if int(code) < len(labels) else "-1" for code in top_codes
        ]

    # Align dtypes with the Python reference builder where it matters.
    for col in (
        "converted_future",
        "activated_future",
        "future_sessions",
        "future_category_switches",
        f"{PREDICTOR_PREFIX}n_events",
        f"{PREDICTOR_PREFIX}n_views",
        f"{PREDICTOR_PREFIX}n_carts",
        f"{PREDICTOR_PREFIX}n_txn",
        f"{PREDICTOR_PREFIX}category_switches",
        f"{PREDICTOR_PREFIX}n_sessions",
        f"{PREDICTOR_PREFIX}n_categories",
        f"{PREDICTOR_PREFIX}n_items",
        f"{PREDICTOR_PREFIX}converted",
        f"{PREDICTOR_PREFIX}activated",
    ):
        if col in cohort.columns:
            cohort[col] = cohort[col].astype(int)

    cohort["first_seen"] = cohort["first_seen"].astype(float)
    return cohort.reset_index(drop=True)
