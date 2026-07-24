//! Product decision summaries from validation and baseline challenge results.

use crate::schema::{GlmValidationReport, OutcomeType};
use std::collections::HashMap;

fn baseline_label(name: &str) -> String {
    match name {
        "base_rate_model" => "Global base rate",
        "category_base_rate_model" => "Category base rate",
        "return_visitor_base_rate_model" => "Return-visitor base rate",
        "browse_depth_bucket_base_rate_model" => "Browse-depth bucket base rate",
        "train_mean_count_model" => "Train mean count",
        "category_mean_count_model" => "Category mean count",
        "browse_depth_bucket_mean_count_model" => "Browse-depth bucket mean count",
        "train_mean_switch_model" => "Train mean switch count",
        "category_mean_switch_model" => "Category mean switch count",
        "browse_depth_bucket_switch_model" => "Browse-depth bucket switch count",
        "train_median_gap_model" => "Train median return gap",
        "category_median_gap_model" => "Category median return gap",
        "browse_depth_bucket_median_gap_model" => "Browse-depth bucket median gap",
        other => other,
    }
    .into()
}

fn display_status(raw: &str) -> String {
    match raw {
        "PRODUCT_USEFUL" => "PRODUCT USEFUL",
        "RARE_EVENT_DIRECTIONAL" => "DIRECTIONAL",
        "NOT_PRODUCT_USEFUL" | "INSUFFICIENT_DATA" => "NOT USEFUL",
        other => other,
    }
    .into()
}

fn finite(v: f64) -> bool {
    v.is_finite()
}

fn pct_change(glm: f64, baseline: f64, lower_is_better: bool) -> Option<String> {
    if !finite(glm) || !finite(baseline) || baseline == 0.0 {
        return None;
    }
    let change = if lower_is_better {
        (baseline - glm) / baseline.abs() * 100.0
    } else {
        (glm - baseline) / baseline.abs() * 100.0
    };
    let sign = if change >= 0.0 { "+" } else { "" };
    Some(format!("{sign}{change:.1}%"))
}

fn format_improvement(summary: &serde_json::Value, outcome_type: OutcomeType) -> String {
    let glm = summary.get("glm").cloned().unwrap_or_default();
    let baseline = summary
        .get("best_baseline_metrics")
        .cloned()
        .unwrap_or_default();
    if outcome_type == OutcomeType::Binary {
        let mut parts = Vec::new();
        let glm_pr = glm.get("pr_auc").and_then(|v| v.as_f64()).unwrap_or(f64::NAN);
        let base_pr = baseline
            .get("pr_auc")
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::NAN);
        if finite(glm_pr) && finite(base_pr) {
            let rel = pct_change(glm_pr, base_pr, false)
                .map(|r| format!(", {r} relative"))
                .unwrap_or_default();
            parts.push(format!("PR-AUC {glm_pr:.4} vs {base_pr:.4}{rel}"));
        }
        let glm_lift = glm
            .get("lift_top_10pct")
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::NAN);
        let base_lift = baseline
            .get("lift_top_10pct")
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::NAN);
        if finite(glm_lift) && finite(base_lift) {
            parts.push(format!("lift@10% {glm_lift:.2}× vs {base_lift:.2}×"));
        }
        if parts.is_empty() {
            "Improvement metrics unavailable on test split.".into()
        } else {
            parts.join("; ")
        }
    } else {
        let mut parts = Vec::new();
        let glm_dev = glm
            .get("mean_deviance")
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::NAN);
        let base_dev = baseline
            .get("mean_deviance")
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::NAN);
        if finite(glm_dev) && finite(base_dev) {
            let rel = pct_change(glm_dev, base_dev, true)
                .map(|r| format!(" ({r} lower deviance)"))
                .unwrap_or_default();
            parts.push(format!("mean deviance {glm_dev:.4} vs {base_dev:.4}{rel}"));
        }
        let glm_mae = glm.get("mae").and_then(|v| v.as_f64()).unwrap_or(f64::NAN);
        let base_mae = baseline
            .get("mae")
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::NAN);
        if finite(glm_mae) && finite(base_mae) {
            let rel = pct_change(glm_mae, base_mae, true)
                .map(|r| format!(" ({r} lower MAE)"))
                .unwrap_or_default();
            parts.push(format!("MAE {glm_mae:.4} vs {base_mae:.4}{rel}"));
        }
        if parts.is_empty() {
            "Improvement metrics unavailable on test split.".into()
        } else {
            parts.join("; ")
        }
    }
}

fn outcome_meta(outcome: &str) -> HashMap<&'static str, &'static str> {
    match outcome {
        "activated_future" => HashMap::from([
            ("title", "Cart activation"),
            ("interpretation_useful", "Early behavior predicts future cart activity better than simple category or browse-depth rules."),
            ("interpretation_not_useful", "Early browsing signals do not consistently beat simple product rules for cart activation."),
            ("product_action_useful", "Use early browse behavior to trigger cart nudges, comparison tools, or guided discovery."),
            ("product_action_not_useful", "Do not automate cart nudges from the GLM yet; revisit features or prediction window."),
            ("validation_test", "A/B test the intervention on high-score visitors identified by the GLM."),
        ]),
        "converted_future" => HashMap::from([
            ("title", "Purchase conversion"),
            ("interpretation_directional", "The model may rank intent, but conversion is too rare for broad claims from the sample."),
            ("interpretation_useful", "Early behavior ranks future purchase intent better than simple product rules."),
            ("interpretation_not_useful", "The GLM does not beat simple rules enough to trust for conversion decisions."),
            ("product_action_directional", "Use for ranking or research, not automated intervention yet."),
            ("product_action_useful", "Use ranked intent for high-touch sales paths, offers, or checkout assistance."),
            ("product_action_not_useful", "Treat conversion scoring as exploratory until a larger corpus confirms lift."),
            ("validation_test_directional", "Larger corpus run plus lift and calibration review."),
            ("validation_test", "Holdout ranking test with lift@10% and calibration review before any automated action."),
        ]),
        "future_sessions" => HashMap::from([
            ("title", "Future session volume"),
            ("interpretation_useful", "Engagement volume has enough structure to forecast beyond mean-count shortcuts."),
            ("interpretation_not_useful", "A simple mean or category rule is as good as the GLM for session volume."),
            ("product_action_useful", "Use predicted session volume for engagement campaigns and re-entry timing."),
            ("product_action_not_useful", "Default to category or depth-bucket means until the GLM beats them on future data."),
            ("validation_test", "Test engagement prompts on visitors the GLM scores above the baseline threshold."),
        ]),
        "future_category_switches" => HashMap::from([
            ("title", "Category switching"),
            ("interpretation_useful", "Exploration behavior has enough structure to model beyond simple switch-rate rules."),
            ("interpretation_not_useful", "Category switching is too noisy for the GLM to beat simple bucket rules."),
            ("product_action_useful", "Improve cross-category navigation, comparison, and recommendation paths."),
            ("product_action_not_useful", "Focus on navigation UX research before model-driven switching interventions."),
            ("validation_test", "Test cross-category recommendation modules on high predicted-switch visitors."),
        ]),
        "future_mean_return_gap_hrs" => HashMap::from([
            ("title", "Return gap"),
            ("interpretation_useful", "The product may predict revisit cadence better than median-gap shortcuts."),
            ("interpretation_not_useful", "Median-gap baselines are sufficient; the GLM adds little for timing decisions."),
            ("product_action_useful", "Use for timing reminders, emails, or session recovery prompts."),
            ("product_action_not_useful", "Use fixed cadence rules until the GLM beats median baselines out of sample."),
            ("validation_test", "Test timed reminders on visitors with model-predicted long return gaps."),
        ]),
        _ => HashMap::from([("title", "Outcome")]),
    }
}

pub fn build_product_decision_summary(
    report: &GlmValidationReport,
) -> HashMap<String, HashMap<String, String>> {
    let outcome_types: HashMap<&str, OutcomeType> = report
        .models
        .iter()
        .map(|m| (m.outcome.as_str(), OutcomeType::from_str_loose(&m.outcome_type)))
        .collect();

    let mut decisions = HashMap::new();
    for (outcome, comparison) in &report.glm_vs_baseline_summary {
        let model_name = comparison
            .get("model_name")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let raw_status = comparison
            .get("product_usefulness_status")
            .and_then(|v| v.as_str())
            .or_else(|| report.product_usefulness_status.get(model_name).map(|s| s.as_str()))
            .unwrap_or("INSUFFICIENT_DATA");
        let meta = outcome_meta(outcome);
        let ot = outcome_types
            .get(outcome.as_str())
            .copied()
            .unwrap_or(OutcomeType::Binary);
        let status = display_status(raw_status);
        let best_rule = baseline_label(
            comparison
                .get("best_baseline")
                .and_then(|v| v.as_str())
                .unwrap_or("—"),
        );
        let improvement = format_improvement(comparison, ot);

        let (interpretation, product_action, validation_test) = if raw_status == "RARE_EVENT_DIRECTIONAL"
        {
            (
                meta.get("interpretation_directional")
                    .or_else(|| meta.get("interpretation_not_useful"))
                    .unwrap_or(&""),
                meta.get("product_action_directional")
                    .or_else(|| meta.get("product_action_not_useful"))
                    .unwrap_or(&""),
                meta.get("validation_test_directional")
                    .or_else(|| meta.get("validation_test"))
                    .unwrap_or(&""),
            )
        } else if raw_status == "PRODUCT_USEFUL" {
            (
                meta.get("interpretation_useful").unwrap_or(&""),
                meta.get("product_action_useful").unwrap_or(&""),
                meta.get("validation_test").unwrap_or(&""),
            )
        } else {
            (
                meta.get("interpretation_not_useful").unwrap_or(&""),
                meta.get("product_action_not_useful").unwrap_or(&""),
                meta.get("validation_test").unwrap_or(&""),
            )
        };

        decisions.insert(
            outcome.clone(),
            HashMap::from([
                (
                    "title".into(),
                    (*meta.get("title").unwrap_or(&outcome.as_str())).to_string(),
                ),
                ("model_status".into(), status),
                ("best_simple_rule".into(), best_rule),
                ("glm_improvement".into(), improvement),
                ("interpretation".into(), (*interpretation).to_string()),
                ("product_action".into(), (*product_action).to_string()),
                ("validation_test".into(), (*validation_test).to_string()),
            ]),
        );
    }
    decisions
}
