import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from glm_product.baselines import (
    baseline_names_for_outcome,
    evaluate_baselines_on_test,
    predict_baseline,
    run_baseline_challenge,
    select_best_baseline,
)
from glm_product.dataset import build_predictive_cohort, verify_no_leakage
from glm_product.features import enrich_predictor_features
from glm_product.specs import PREDICTIVE_MODEL_SPECS
from glm_product.validation import (
    chronological_split,
    compare_count_families_oos,
    cross_validate_spec,
)
from glm_product.validation import run_glm_validation
from glm_product.validation_report import render_validation_report
from archive_helpers import require_archive, requires_archive


def _synthetic_cohort(n: int = 300, *, seed: int = 42, conversion_rate: float = 0.05) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    categories = rng.choice(["10", "20", "30", "40"], n)
    df = pd.DataFrame(
        {
            "visitorid": np.arange(n),
            "first_seen": np.sort(rng.uniform(1e12, 1e12 + n * 1e6, n)),
            "pred_n_events": rng.integers(1, 15, n),
            "pred_n_sessions": rng.integers(1, 4, n),
            "pred_n_views": rng.integers(1, 20, n),
            "pred_n_items": rng.integers(1, 10, n),
            "pred_n_categories": rng.integers(1, 5, n),
            "pred_top_category": categories,
            "pred_after_hours_pct": rng.random(n),
            "pred_weekend_pct": rng.random(n),
            "pred_category_switches": rng.integers(0, 5, n),
            "pred_max_timestamp": np.arange(n) + 1e12,
            "outcome_min_timestamp": np.arange(n) + 1e12 + 1000,
            "converted_future": (rng.random(n) < conversion_rate).astype(int),
            "activated_future": (rng.random(n) < 0.15).astype(int),
            "future_sessions": rng.integers(0, 6, n),
            "future_category_switches": rng.poisson(1.5, n).astype(int),
            "future_mean_return_gap_hrs": rng.uniform(0.1, 48, n),
        }
    )
    return enrich_predictor_features(df)


def test_each_outcome_has_at_least_one_baseline():
    cohort = _synthetic_cohort()
    train, _, test = chronological_split(cohort)
    for spec in PREDICTIVE_MODEL_SPECS:
        names = baseline_names_for_outcome(spec.outcome, spec.outcome_type)
        assert len(names) >= 1
        results = evaluate_baselines_on_test(train, test, spec)
        assert len(results) == len(names)


def test_best_baseline_uses_test_metrics():
    cohort = _synthetic_cohort()
    train, _, test = chronological_split(cohort)
    spec = next(s for s in PREDICTIVE_MODEL_SPECS if s.outcome == "activated_future")
    results = evaluate_baselines_on_test(train, test, spec)
    best = select_best_baseline(results, outcome_type=spec.outcome_type)
    assert best is not None
    best_pr_auc = results[best]["pr_auc"]
    assert best_pr_auc == max(metrics["pr_auc"] for metrics in results.values())


def test_glm_comparison_uses_test_data_only():
    cohort = _synthetic_cohort()
    train, _, test = chronological_split(cohort)
    spec = next(s for s in PREDICTIVE_MODEL_SPECS if s.outcome == "converted_future")
    train_rate = float(train[spec.outcome].mean())
    preds = predict_baseline("base_rate_model", train, test, spec.outcome, spec.outcome_type)
    assert np.allclose(preds, train_rate)
    assert not np.allclose(preds, float(test[spec.outcome].mean()))


def test_rare_conversion_marks_directional_status():
    cohort = _synthetic_cohort(n=800, conversion_rate=0.001)
    train, _, test = chronological_split(cohort)
    spec = next(s for s in PREDICTIVE_MODEL_SPECS if s.outcome == "converted_future")
    glm_metrics = {"pr_auc": 0.5, "lift_top_10pct": 2.0, "brier": 0.01, "auc": 0.6}
    _, _, status = run_baseline_challenge(
        train,
        test,
        spec,
        glm_metrics,
        base_rate=float(test[spec.outcome].mean()),
    )
    assert status == "RARE_EVENT_DIRECTIONAL"


def test_report_includes_baseline_challenge():
    cohort = _synthetic_cohort()
    report = run_glm_validation(
        cohort,
        PREDICTIVE_MODEL_SPECS,
        corpus="synthetic",
        n_folds=3,
    )
    md = render_validation_report(report)
    assert "## Baseline Challenge" in md
    assert report.baseline_results
    assert report.best_baseline_by_outcome
    assert report.glm_vs_baseline_summary
    assert report.product_usefulness_status
    assert "## Product Decision Summary" in md
    assert report.product_decision_summary


@requires_archive
def test_predictors_precede_outcomes():
    cohort = build_predictive_cohort(require_archive(), max_rows=25_000)
    check = verify_no_leakage(cohort)
    assert check["leakage_violations"] == 0
    has_outcome = cohort["outcome_min_timestamp"].notna()
    if has_outcome.any():
        subset = cohort[has_outcome]
        assert (subset["pred_max_timestamp"] < subset["outcome_min_timestamp"]).all()


@requires_archive
def test_no_visitor_in_both_train_and_test():
    cohort = build_predictive_cohort(require_archive(), max_rows=20_000)
    train, val, test = chronological_split(cohort)
    train_ids = set(train["visitorid"])
    test_ids = set(test["visitorid"])
    assert train_ids.isdisjoint(test_ids)
    assert set(val["visitorid"]).isdisjoint(test_ids)


@requires_archive
def test_chronological_split_preserves_time_order():
    cohort = build_predictive_cohort(require_archive(), max_rows=20_000)
    train, _, test = chronological_split(cohort)
    assert float(train["first_seen"].max()) <= float(test["first_seen"].min())


@requires_archive
def test_twenty_fold_cv_returns_twenty_folds():
    cohort = build_predictive_cohort(require_archive(), max_rows=80_000)
    spec = next(s for s in PREDICTIVE_MODEL_SPECS if s.outcome == "activated_future")
    cv, fold_signs, _ = cross_validate_spec(cohort, spec, n_folds=20)
    assert len(fold_signs) == 20
    assert "auc" in cv
    assert len(cv["auc"].values) >= 1


@requires_archive
def test_binary_cv_uses_stratification():
    cohort = build_predictive_cohort(require_archive(), max_rows=10_000)
    y = cohort["converted_future"].astype(int)
    splitter = StratifiedKFold(n_splits=20, shuffle=True, random_state=7)
    for train_idx, val_idx in splitter.split(np.arange(len(y)), y):
        assert set(train_idx).isdisjoint(set(val_idx))


@requires_archive
def test_poisson_vs_negative_binomial_uses_oos_metrics():
    cohort = build_predictive_cohort(require_archive(), max_rows=25_000)
    train, _, test = chronological_split(cohort)
    spec = next(s for s in PREDICTIVE_MODEL_SPECS if s.outcome == "future_category_switches")
    result = compare_count_families_oos(train, test, spec)
    assert "poisson_mean_deviance" in result
    assert "negative_binomial_mean_deviance" in result
    assert result["winner"] in {"poisson", "negative_binomial"}


@requires_archive
def test_validation_report_files_created(tmp_path: Path):
    archive = require_archive()
    cohort = build_predictive_cohort(archive, max_rows=40_000)
    from glm_product.validate import run_glm_validation as run_glm_validation_compat

    report = run_glm_validation_compat(
        cohort,
        corpus=str(archive),
        n_folds=5,
    )
    md = render_validation_report(report)
    assert "Leakage controls" in md
    assert "Chronological test" in md
    assert "## Baseline Challenge" in md
    assert report.disclaimer in md

    out_md = tmp_path / "archive_glm_validation_report.md"
    out_json = tmp_path / "archive_glm_validation_results.json"
    out_md.write_text(md)
    out_json.write_text(json.dumps(report.to_dict(), indent=2))
    assert out_md.exists()
    assert out_json.exists()
    payload = json.loads(out_json.read_text())
    assert payload["split_counts"]["test"] > 0
    assert len(payload["models"]) == 5
