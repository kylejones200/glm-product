//! Feature construction for GLM product analysis.

use crate::cohort::CohortRow;
use crate::config::PredictionWindowType;
use std::collections::HashMap;

pub fn enrich_predictor_features(cohort: &mut [CohortRow]) {
    for row in cohort.iter_mut() {
        row.pred_log_views = (row.pred_n_views + 1.0).ln();
        row.pred_log_items = (row.pred_n_items + 1.0).ln();
        row.pred_log_category_switches = (row.pred_category_switches + 1.0).ln();
        row.pred_multi_category = if row.pred_n_categories > 1.0 { 1.0 } else { 0.0 };
        row.pred_return_visitor = if row.pred_n_sessions > 1.0 { 1.0 } else { 0.0 };
    }
}

pub fn enrich_owned(mut cohort: Vec<CohortRow>) -> Vec<CohortRow> {
    enrich_predictor_features(&mut cohort);
    cohort
}

pub fn summarize_outcomes(
    cohort: &[CohortRow],
) -> HashMap<String, HashMap<String, serde_json::Value>> {
    let specs = [
        ("converted_future", "binary"),
        ("activated_future", "binary"),
        ("future_sessions", "count"),
        ("future_category_switches", "count"),
        ("future_mean_return_gap_hrs", "positive_continuous"),
    ];
    let mut summaries = HashMap::new();
    for (column, outcome_type) in specs {
        let values: Vec<f64> = cohort
            .iter()
            .filter_map(|r| r.get_f64(column))
            .collect();
        if values.is_empty() {
            continue;
        }
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let variance = if values.len() > 1 {
            values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)
        } else {
            0.0
        };
        let positive_rate = if outcome_type == "binary" {
            mean
        } else {
            values.iter().filter(|v| **v > 0.0).count() as f64 / n
        };
        let min = values.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        summaries.insert(
            column.to_string(),
            HashMap::from([
                (
                    "outcome_type".into(),
                    serde_json::Value::String(outcome_type.into()),
                ),
                ("mean".into(), serde_json::json!(mean)),
                ("variance".into(), serde_json::json!(variance)),
                (
                    "dispersion_ratio".into(),
                    serde_json::json!(if mean > 0.0 { variance / mean } else { 0.0 }),
                ),
                ("min".into(), serde_json::json!(min)),
                ("max".into(), serde_json::json!(max)),
                ("positive_rate".into(), serde_json::json!(positive_rate)),
            ]),
        );
    }
    summaries
}

pub fn prediction_window_label(mode: PredictionWindowType, first_n_events: usize) -> String {
    match mode {
        PredictionWindowType::FirstDay => "first 24 hours".into(),
        PredictionWindowType::FirstSession => "first session".into(),
        PredictionWindowType::FirstNEvents => format!("first {first_n_events} events"),
    }
}
