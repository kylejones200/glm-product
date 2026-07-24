"""Parity checks between Rust and Python cohort builders."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from glm_product.cohort_rust import RUST_AVAILABLE, build_cohort_rust
from glm_product.dataset import _build_cohort_from_events_python


pytestmark = pytest.mark.skipif(not RUST_AVAILABLE, reason="glm_product_cohort not installed")


def _tiny_events() -> pd.DataFrame:
    rows = []
    # visitor 1: 6 events across two sessions
    base = 1_600_000_000_000
    for i, (event, cat, item, gap_ms) in enumerate(
        [
            ("view", "10", 100, 0),
            ("view", "10", 101, 60_000),
            ("addtocart", "20", 102, 60_000),
            ("view", "20", 103, 60_000),
            ("view", "20", 104, 60_000),
            ("transaction", "20", 105, 40 * 60 * 1000),  # new session
        ]
    ):
        ts = base + gap_ms * i if i else base
        if i:
            ts = rows[-1]["timestamp"] + gap_ms
        rows.append(
            {
                "visitorid": 1,
                "timestamp": ts,
                "event": event,
                "itemid": item,
                "category_id": cat,
            }
        )
    # visitor 2: sparse
    rows.append(
        {
            "visitorid": 2,
            "timestamp": base + 86_400_000,
            "event": "view",
            "itemid": 200,
            "category_id": "30",
        }
    )
    frame = pd.DataFrame(rows)
    from glm_product.corpus.retailrocket import enrich_event_features

    return enrich_event_features(frame)


def test_rust_python_cohort_parity_first_n():
    events = _tiny_events()
    kwargs = dict(
        window_days=30,
        prediction_mode="first_n_events",
        first_n_events=5,
        min_events=1,
    )
    rust = build_cohort_rust(events, **kwargs).sort_values("visitorid").reset_index(drop=True)
    py = _build_cohort_from_events_python(events, **kwargs).sort_values("visitorid").reset_index(drop=True)

    assert len(rust) == len(py)
    for col in [
        "visitorid",
        "converted_future",
        "activated_future",
        "future_sessions",
        "future_category_switches",
        "pred_n_events",
        "pred_n_views",
        "pred_n_carts",
        "pred_n_txn",
        "pred_category_switches",
        "pred_n_items",
        "pred_n_categories",
        "pred_n_sessions",
        "pred_top_category",
    ]:
        assert (rust[col].to_numpy() == py[col].to_numpy()).all(), col

    np.testing.assert_allclose(
        rust["future_mean_return_gap_hrs"],
        py["future_mean_return_gap_hrs"],
        rtol=1e-9,
        atol=1e-9,
    )
    np.testing.assert_allclose(rust["first_seen"], py["first_seen"], rtol=0, atol=0)
    # timestamps may be float nan
    assert rust["pred_max_timestamp"].tolist() == py["pred_max_timestamp"].tolist()
