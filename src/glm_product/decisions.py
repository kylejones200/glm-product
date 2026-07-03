"""Product decision summaries from validation and baseline challenge results."""

from __future__ import annotations

from typing import Any

from glm_product.schema import GLMValidationReport, OutcomeType

BASELINE_LABELS: dict[str, str] = {
    "base_rate_model": "Global base rate",
    "category_base_rate_model": "Category base rate",
    "return_visitor_base_rate_model": "Return-visitor base rate",
    "browse_depth_bucket_base_rate_model": "Browse-depth bucket base rate",
    "train_mean_count_model": "Train mean count",
    "category_mean_count_model": "Category mean count",
    "browse_depth_bucket_mean_count_model": "Browse-depth bucket mean count",
    "train_mean_switch_model": "Train mean switch count",
    "category_mean_switch_model": "Category mean switch count",
    "browse_depth_bucket_switch_model": "Browse-depth bucket switch count",
    "train_median_gap_model": "Train median return gap",
    "category_median_gap_model": "Category median return gap",
    "browse_depth_bucket_median_gap_model": "Browse-depth bucket median gap",
}

OUTCOME_DECISIONS: dict[str, dict[str, str]] = {
    "activated_future": {
        "title": "Cart activation",
        "interpretation_useful": (
            "Early behavior predicts future cart activity better than simple category or browse-depth rules."
        ),
        "interpretation_not_useful": (
            "Early browsing signals do not consistently beat simple product rules for cart activation."
        ),
        "product_action_useful": (
            "Use early browse behavior to trigger cart nudges, comparison tools, or guided discovery."
        ),
        "product_action_not_useful": (
            "Do not automate cart nudges from the GLM yet; revisit features or prediction window."
        ),
        "validation_test": (
            "A/B test the intervention on high-score visitors identified by the GLM."
        ),
    },
    "converted_future": {
        "title": "Purchase conversion",
        "interpretation_directional": (
            "The model may rank intent, but conversion is too rare for broad claims from the sample."
        ),
        "interpretation_useful": (
            "Early behavior ranks future purchase intent better than simple product rules."
        ),
        "interpretation_not_useful": (
            "The GLM does not beat simple rules enough to trust for conversion decisions."
        ),
        "product_action_directional": (
            "Use for ranking or research, not automated intervention yet."
        ),
        "product_action_useful": (
            "Use ranked intent for high-touch sales paths, offers, or checkout assistance."
        ),
        "product_action_not_useful": (
            "Treat conversion scoring as exploratory until a larger corpus confirms lift."
        ),
        "validation_test_directional": (
            "Larger corpus run plus lift and calibration review."
        ),
        "validation_test": (
            "Holdout ranking test with lift@10% and calibration review before any automated action."
        ),
    },
    "future_sessions": {
        "title": "Future session volume",
        "interpretation_useful": (
            "Engagement volume has enough structure to forecast beyond mean-count shortcuts."
        ),
        "interpretation_not_useful": (
            "A simple mean or category rule is as good as the GLM for session volume."
        ),
        "product_action_useful": (
            "Use predicted session volume for engagement campaigns and re-entry timing."
        ),
        "product_action_not_useful": (
            "Default to category or depth-bucket means until the GLM beats them on future data."
        ),
        "validation_test": (
            "Test engagement prompts on visitors the GLM scores above the baseline threshold."
        ),
    },
    "future_category_switches": {
        "title": "Category switching",
        "interpretation_useful": (
            "Exploration behavior has enough structure to model beyond simple switch-rate rules."
        ),
        "interpretation_not_useful": (
            "Category switching is too noisy for the GLM to beat simple bucket rules."
        ),
        "product_action_useful": (
            "Improve cross-category navigation, comparison, and recommendation paths."
        ),
        "product_action_not_useful": (
            "Focus on navigation UX research before model-driven switching interventions."
        ),
        "validation_test": (
            "Test cross-category recommendation modules on high predicted-switch visitors."
        ),
    },
    "future_mean_return_gap_hrs": {
        "title": "Return gap",
        "interpretation_useful": (
            "The product may predict revisit cadence better than median-gap shortcuts."
        ),
        "interpretation_not_useful": (
            "Median-gap baselines are sufficient; the GLM adds little for timing decisions."
        ),
        "product_action_useful": (
            "Use for timing reminders, emails, or session recovery prompts."
        ),
        "product_action_not_useful": (
            "Use fixed cadence rules until the GLM beats median baselines out of sample."
        ),
        "validation_test": (
            "Test timed reminders on visitors with model-predicted long return gaps."
        ),
    },
}


def display_status(raw_status: str) -> str:
    mapping = {
        "PRODUCT_USEFUL": "PRODUCT USEFUL",
        "RARE_EVENT_DIRECTIONAL": "DIRECTIONAL",
        "NOT_PRODUCT_USEFUL": "NOT USEFUL",
        "INSUFFICIENT_DATA": "NOT USEFUL",
    }
    return mapping.get(raw_status, raw_status.replace("_", " "))


def _pct_change(glm_value: float, baseline_value: float, *, lower_is_better: bool = False) -> str | None:
    if not _finite(glm_value) or not _finite(baseline_value):
        return None
    if baseline_value == 0:
        return None
    if lower_is_better:
        change = (baseline_value - glm_value) / abs(baseline_value) * 100
    else:
        change = (glm_value - baseline_value) / abs(baseline_value) * 100
    sign = "+" if change >= 0 else ""
    return f"{sign}{change:.1f}%"


def _finite(value: float | None) -> bool:
    return value is not None and value == value


def format_glm_improvement(
    summary: dict[str, Any],
    *,
    outcome_type: OutcomeType,
) -> str:
    glm = summary.get("glm", {})
    baseline = summary.get("best_baseline_metrics", {})
    if outcome_type == "binary":
        glm_pr = float(glm.get("pr_auc", float("nan")))
        base_pr = float(baseline.get("pr_auc", float("nan")))
        glm_lift = float(glm.get("lift_top_10pct", float("nan")))
        base_lift = float(baseline.get("lift_top_10pct", float("nan")))
        parts: list[str] = []
        if _finite(glm_pr) and _finite(base_pr):
            rel = _pct_change(glm_pr, base_pr)
            rel_text = f", {rel} relative" if rel else ""
            parts.append(f"PR-AUC {glm_pr:.4f} vs {base_pr:.4f}{rel_text}")
        if _finite(glm_lift) and _finite(base_lift):
            parts.append(f"lift@10% {glm_lift:.2f}× vs {base_lift:.2f}×")
        return "; ".join(parts) if parts else "Improvement metrics unavailable on test split."
    glm_dev = float(glm.get("mean_deviance", float("nan")))
    base_dev = float(baseline.get("mean_deviance", float("nan")))
    glm_mae = float(glm.get("mae", float("nan")))
    base_mae = float(baseline.get("mae", float("nan")))
    parts = []
    if _finite(glm_dev) and _finite(base_dev):
        rel = _pct_change(glm_dev, base_dev, lower_is_better=True)
        rel_text = f" ({rel} lower deviance)" if rel else ""
        parts.append(f"mean deviance {glm_dev:.4f} vs {base_dev:.4f}{rel_text}")
    if _finite(glm_mae) and _finite(base_mae):
        rel = _pct_change(glm_mae, base_mae, lower_is_better=True)
        rel_text = f" ({rel} lower MAE)" if rel else ""
        parts.append(f"MAE {glm_mae:.4f} vs {base_mae:.4f}{rel_text}")
    return "; ".join(parts) if parts else "Improvement metrics unavailable on test split."


def build_outcome_decision(
    outcome: str,
    *,
    raw_status: str,
    comparison: dict[str, Any],
    outcome_type: OutcomeType,
) -> dict[str, str]:
    meta = OUTCOME_DECISIONS.get(outcome, {"title": outcome.replace("_", " ")})
    status = display_status(raw_status)
    best_rule = BASELINE_LABELS.get(
        comparison.get("best_baseline", ""),
        comparison.get("best_baseline", "—"),
    )
    improvement = format_glm_improvement(comparison, outcome_type=outcome_type)

    if raw_status == "RARE_EVENT_DIRECTIONAL":
        interpretation = meta.get("interpretation_directional", meta.get("interpretation_not_useful", ""))
        product_action = meta.get("product_action_directional", meta.get("product_action_not_useful", ""))
        validation_test = meta.get("validation_test_directional", meta.get("validation_test", ""))
    elif raw_status == "PRODUCT_USEFUL":
        interpretation = meta.get("interpretation_useful", "")
        product_action = meta.get("product_action_useful", "")
        validation_test = meta.get("validation_test", "")
    else:
        interpretation = meta.get("interpretation_not_useful", "")
        product_action = meta.get("product_action_not_useful", "")
        validation_test = meta.get("validation_test", "")

    return {
        "title": meta.get("title", outcome),
        "model_status": status,
        "best_simple_rule": best_rule,
        "glm_improvement": improvement,
        "interpretation": interpretation,
        "product_action": product_action,
        "validation_test": validation_test,
    }


def build_product_decision_summary(report: GLMValidationReport) -> dict[str, dict[str, str]]:
    decisions: dict[str, dict[str, str]] = {}
    outcome_types = {model.outcome: model.outcome_type for model in report.models}
    for outcome, comparison in report.glm_vs_baseline_summary.items():
        model_name = comparison.get("model_name", "")
        raw_status = comparison.get(
            "product_usefulness_status",
            report.product_usefulness_status.get(model_name, "INSUFFICIENT_DATA"),
        )
        decisions[outcome] = build_outcome_decision(
            outcome,
            raw_status=raw_status,
            comparison=comparison,
            outcome_type=outcome_types.get(outcome, "binary"),
        )
    return decisions
