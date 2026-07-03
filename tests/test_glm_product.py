from pathlib import Path

from archive_helpers import require_archive, requires_archive

from glm_product.analysis import run_archive_glm_analysis
from glm_product.dataset import build_predictive_cohort, build_visitor_cohort, verify_no_leakage
from glm_product.features import summarize_outcomes
from glm_product.report import render_report


@requires_archive
def test_build_predictive_cohort_sample():
    cohort = build_predictive_cohort(require_archive(), max_rows=20_000, window_days=30)
    assert not cohort.empty
    assert "converted_future" in cohort.columns
    assert "pred_category_switches" in cohort.columns
    assert "future_mean_return_gap_hrs" in cohort.columns
    assert cohort["pred_n_events"].min() >= 1


@requires_archive
def test_no_leakage_between_windows():
    cohort = build_predictive_cohort(require_archive(), max_rows=30_000)
    check = verify_no_leakage(cohort)
    assert check["checked"] is True
    assert check["leakage_violations"] == 0


@requires_archive
def test_summarize_outcomes_detects_overdispersion():
    cohort = build_predictive_cohort(require_archive(), max_rows=50_000)
    summary = summarize_outcomes(cohort)
    assert summary["future_category_switches"]["dispersion_ratio"] > 1.0
    assert summary["converted_future"]["outcome_type"] == "binary"


@requires_archive
def test_run_archive_glm_analysis_sample():
    report = run_archive_glm_analysis(require_archive(), max_rows=80_000)
    assert report.n_visitors > 0
    assert len(report.models) == 5
    families = {model.family for model in report.models}
    assert "logistic" in families
    assert "poisson" in families
    assert "gamma" in families
    md = render_report(report)
    assert "Retailrocket Archive" in md
