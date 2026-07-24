//! Simple product baselines for GLM validation.

use crate::cohort::CohortRow;
use crate::features::enrich_predictor_features;
use crate::glm::families::Family;
use crate::metrics::{
    decile_table, evaluate_binary, evaluate_regression, lift_at_k, mean_deviance,
    top_decile_capture_rate,
};
use crate::schema::{ModelSpec, OutcomeType};
use std::collections::HashMap;

const RARE_EVENT_BASE_RATE: f64 = 0.0025;

fn ensure_features(rows: &[CohortRow]) -> Vec<CohortRow> {
    let mut out = rows.to_vec();
    enrich_predictor_features(&mut out);
    out
}

fn aggregate_stat(train: &[CohortRow], outcome: &str, use_median: bool) -> f64 {
    let mut vals: Vec<f64> = train
        .iter()
        .filter_map(|r| r.get_f64(outcome))
        .filter(|v| v.is_finite())
        .collect();
    if vals.is_empty() {
        return 0.0;
    }
    if use_median {
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        vals[vals.len() / 2]
    } else {
        vals.iter().sum::<f64>() / vals.len() as f64
    }
}

fn predict_constant(train: &[CohortRow], test: &[CohortRow], outcome: &str, use_median: bool) -> Vec<f64> {
    let v = aggregate_stat(train, outcome, use_median);
    vec![v; test.len()]
}

fn predict_grouped(
    train: &[CohortRow],
    test: &[CohortRow],
    outcome: &str,
    group_key: impl Fn(&CohortRow) -> String,
    use_median: bool,
) -> Vec<f64> {
    let mut groups: HashMap<String, Vec<f64>> = HashMap::new();
    for r in train {
        if let Some(v) = r.get_f64(outcome) {
            groups.entry(group_key(r)).or_default().push(v);
        }
    }
    let fallback = aggregate_stat(train, outcome, use_median);
    let mut map: HashMap<String, f64> = HashMap::new();
    for (k, mut vals) in groups {
        let stat = if use_median {
            vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
            vals[vals.len() / 2]
        } else {
            vals.iter().sum::<f64>() / vals.len() as f64
        };
        map.insert(k, stat);
    }
    test.iter()
        .map(|r| *map.get(&group_key(r)).unwrap_or(&fallback))
        .collect()
}

fn browse_depth_edges(train: &[CohortRow], n_buckets: usize) -> Vec<f64> {
    let mut values: Vec<f64> = train.iter().map(|r| r.pred_n_events).collect();
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let unique: Vec<f64> = {
        let mut u = values.clone();
        u.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        u
    };
    if unique.len() <= 1 {
        return vec![f64::NEG_INFINITY, f64::INFINITY];
    }
    let nb = n_buckets.min(unique.len());
    let mut edges = Vec::new();
    for i in 0..=nb {
        let q = i as f64 / nb as f64;
        let rank = q * (values.len() as f64 - 1.0);
        let lo = rank.floor() as usize;
        let hi = rank.ceil() as usize;
        let v = if lo == hi {
            values[lo]
        } else {
            let w = rank - lo as f64;
            values[lo] * (1.0 - w) + values[hi] * w
        };
        edges.push(v);
    }
    edges.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if edges.len() < 2 {
        return vec![f64::NEG_INFINITY, f64::INFINITY];
    }
    edges[0] = f64::NEG_INFINITY;
    let last = edges.len() - 1;
    edges[last] = f64::INFINITY;
    edges
}

fn assign_bucket(v: f64, edges: &[f64]) -> String {
    for i in 0..edges.len() - 1 {
        if v > edges[i] && v <= edges[i + 1] {
            return format!("({}, {}]", edges[i], edges[i + 1]);
        }
    }
    "other".into()
}

fn predict_browse_depth(
    train: &[CohortRow],
    test: &[CohortRow],
    outcome: &str,
    use_median: bool,
) -> Vec<f64> {
    let edges = browse_depth_edges(train, 4);
    predict_grouped(
        train,
        test,
        outcome,
        |r| assign_bucket(r.pred_n_events, &edges),
        use_median,
    )
}

pub fn baseline_names(outcome: &str, outcome_type: OutcomeType) -> Vec<&'static str> {
    match outcome_type {
        OutcomeType::Binary => vec![
            "base_rate_model",
            "category_base_rate_model",
            "return_visitor_base_rate_model",
            "browse_depth_bucket_base_rate_model",
        ],
        OutcomeType::Count if outcome == "future_category_switches" => vec![
            "train_mean_switch_model",
            "category_mean_switch_model",
            "browse_depth_bucket_switch_model",
        ],
        OutcomeType::PositiveContinuous => vec![
            "train_median_gap_model",
            "category_median_gap_model",
            "browse_depth_bucket_median_gap_model",
        ],
        OutcomeType::Count => vec![
            "train_mean_count_model",
            "category_mean_count_model",
            "browse_depth_bucket_mean_count_model",
        ],
    }
}

pub fn predict_baseline(
    name: &str,
    train: &[CohortRow],
    test: &[CohortRow],
    outcome: &str,
) -> Vec<f64> {
    let use_median = outcome == "future_mean_return_gap_hrs" || name.contains("median");
    match name {
        "base_rate_model"
        | "train_mean_count_model"
        | "train_mean_switch_model"
        | "train_median_gap_model" => predict_constant(train, test, outcome, use_median),
        "category_base_rate_model"
        | "category_mean_count_model"
        | "category_mean_switch_model"
        | "category_median_gap_model" => {
            predict_grouped(train, test, outcome, |r| r.pred_top_category.clone(), use_median)
        }
        "return_visitor_base_rate_model" => predict_grouped(
            train,
            test,
            outcome,
            |r| format!("{}", r.pred_return_visitor as i32),
            false,
        ),
        "browse_depth_bucket_base_rate_model"
        | "browse_depth_bucket_mean_count_model"
        | "browse_depth_bucket_switch_model"
        | "browse_depth_bucket_median_gap_model" => {
            predict_browse_depth(train, test, outcome, use_median)
        }
        _ => vec![0.0; test.len()],
    }
}

fn family_for(outcome: &str, outcome_type: OutcomeType) -> Family {
    match outcome_type {
        OutcomeType::Binary => Family::Binomial,
        OutcomeType::PositiveContinuous => Family::Gamma,
        OutcomeType::Count if outcome == "future_category_switches" => {
            Family::NegativeBinomial { alpha: 1 }
        }
        OutcomeType::Count => Family::Poisson,
    }
}

pub fn evaluate_baseline_predictions(
    y: &[f64],
    mu: &[f64],
    outcome_type: OutcomeType,
    outcome: &str,
) -> HashMap<String, serde_json::Value> {
    let family = family_for(outcome, outcome_type);
    let mut metrics: HashMap<String, serde_json::Value> = HashMap::new();
    metrics.insert(
        "mean_deviance".into(),
        serde_json::json!(mean_deviance(y, mu, family)),
    );
    for (k, v) in evaluate_regression(y, mu) {
        metrics.insert(k, serde_json::json!(v));
    }
    metrics.insert(
        "calibration_deciles".into(),
        serde_json::to_value(decile_table(y, mu, 10)).unwrap_or_default(),
    );
    if outcome_type == OutcomeType::Binary {
        let prob: Vec<f64> = mu.iter().map(|m| m.clamp(1e-9, 1.0 - 1e-9)).collect();
        for (k, v) in evaluate_binary(y, &prob) {
            metrics.insert(k, serde_json::json!(v));
        }
        metrics.insert(
            "lift_top_5pct".into(),
            serde_json::json!(lift_at_k(y, &prob, 0.05)),
        );
        metrics.insert(
            "lift_top_10pct".into(),
            serde_json::json!(lift_at_k(y, &prob, 0.10)),
        );
        metrics.insert(
            "lift_top_20pct".into(),
            serde_json::json!(lift_at_k(y, &prob, 0.20)),
        );
        metrics.insert(
            "top_decile_capture_rate".into(),
            serde_json::json!(top_decile_capture_rate(y, &prob)),
        );
    }
    metrics
}

pub fn evaluate_baselines_on_test(
    train: &[CohortRow],
    test: &[CohortRow],
    spec: &ModelSpec,
) -> HashMap<String, HashMap<String, serde_json::Value>> {
    let train = ensure_features(train);
    let mut test = ensure_features(test);
    if spec.outcome_type == OutcomeType::PositiveContinuous {
        test.retain(|r| r.get_f64(&spec.outcome).unwrap_or(0.0) > spec.min_positive);
    }
    let y: Vec<f64> = test
        .iter()
        .filter_map(|r| r.get_f64(&spec.outcome))
        .collect();
    if y.is_empty() {
        return HashMap::new();
    }
    let mut results = HashMap::new();
    for name in baseline_names(&spec.outcome, spec.outcome_type) {
        let mu = predict_baseline(name, &train, &test, &spec.outcome);
        results.insert(
            name.to_string(),
            evaluate_baseline_predictions(&y, &mu, spec.outcome_type, &spec.outcome),
        );
    }
    results
}

pub fn select_best_baseline(
    baseline_results: &HashMap<String, HashMap<String, serde_json::Value>>,
    outcome_type: OutcomeType,
) -> Option<String> {
    if baseline_results.is_empty() {
        return None;
    }
    if outcome_type == OutcomeType::Binary {
        baseline_results
            .iter()
            .max_by(|(_, a), (_, b)| {
                let ap = a.get("pr_auc").and_then(|v| v.as_f64()).unwrap_or(f64::NEG_INFINITY);
                let bp = b.get("pr_auc").and_then(|v| v.as_f64()).unwrap_or(f64::NEG_INFINITY);
                ap.partial_cmp(&bp).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(k, _)| k.clone())
    } else {
        baseline_results
            .iter()
            .min_by(|(_, a), (_, b)| {
                let ad = a
                    .get("mean_deviance")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(f64::INFINITY);
                let bd = b
                    .get("mean_deviance")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(f64::INFINITY);
                ad.partial_cmp(&bd).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(k, _)| k.clone())
    }
}

fn glm_beats(metric: &str, glm_value: f64, baseline_value: f64) -> Option<bool> {
    if !glm_value.is_finite() || !baseline_value.is_finite() {
        return None;
    }
    let higher = matches!(
        metric,
        "auc"
            | "pr_auc"
            | "lift_top_5pct"
            | "lift_top_10pct"
            | "lift_top_20pct"
            | "top_decile_capture_rate"
    );
    Some(if higher {
        glm_value > baseline_value
    } else {
        glm_value < baseline_value
    })
}

fn get_f(map: &HashMap<String, serde_json::Value>, key: &str) -> f64 {
    map.get(key).and_then(|v| v.as_f64()).unwrap_or(f64::NAN)
}

fn get_f_any(map: &HashMap<String, f64>, key: &str) -> f64 {
    *map.get(key).unwrap_or(&f64::NAN)
}

pub fn compare_glm_vs_best_baseline(
    glm_metrics: &HashMap<String, f64>,
    baseline_results: &HashMap<String, HashMap<String, serde_json::Value>>,
    spec: &ModelSpec,
    base_rate: Option<f64>,
) -> (HashMap<String, serde_json::Value>, String) {
    let Some(best_name) = select_best_baseline(baseline_results, spec.outcome_type) else {
        return (HashMap::new(), "INSUFFICIENT_DATA".into());
    };
    let best_metrics = &baseline_results[&best_name];
    let keys: &[&str] = if spec.outcome_type == OutcomeType::Binary {
        &[
            "auc",
            "pr_auc",
            "log_loss",
            "brier",
            "lift_top_5pct",
            "lift_top_10pct",
            "lift_top_20pct",
            "top_decile_capture_rate",
        ]
    } else {
        &["mean_deviance", "mae", "rmse"]
    };

    let mut beats = HashMap::new();
    let mut glm_sel = HashMap::new();
    let mut base_sel = HashMap::new();
    for key in keys {
        let gv = get_f_any(glm_metrics, key);
        let bv = get_f(best_metrics, key);
        glm_sel.insert(*key, serde_json::json!(gv));
        base_sel.insert(*key, serde_json::json!(bv));
        beats.insert(
            (*key).to_string(),
            serde_json::json!(glm_beats(key, gv, bv)),
        );
    }

    let status = product_usefulness_status(spec, &beats, base_rate);
    let summary = HashMap::from([
        ("outcome".into(), serde_json::json!(spec.outcome)),
        ("model_name".into(), serde_json::json!(spec.name)),
        ("best_baseline".into(), serde_json::json!(best_name)),
        ("glm".into(), serde_json::json!(glm_sel)),
        ("best_baseline_metrics".into(), serde_json::json!(base_sel)),
        ("glm_beats_baseline".into(), serde_json::json!(beats)),
        (
            "product_usefulness_status".into(),
            serde_json::json!(status),
        ),
    ]);
    (summary, status)
}

fn product_usefulness_status(
    spec: &ModelSpec,
    glm_beats: &HashMap<String, serde_json::Value>,
    base_rate: Option<f64>,
) -> String {
    let wins = |keys: &[&str]| -> bool {
        keys.iter().all(|k| {
            glm_beats
                .get(*k)
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
        })
    };
    if spec.outcome == "activated_future" {
        return if wins(&["pr_auc", "brier", "lift_top_10pct"]) {
            "PRODUCT_USEFUL"
        } else {
            "NOT_PRODUCT_USEFUL"
        }
        .into();
    }
    if spec.outcome == "converted_future" {
        if base_rate.is_some_and(|r| r < RARE_EVENT_BASE_RATE) {
            return "RARE_EVENT_DIRECTIONAL".into();
        }
        return if wins(&["pr_auc", "lift_top_10pct"]) {
            "PRODUCT_USEFUL"
        } else {
            "NOT_PRODUCT_USEFUL"
        }
        .into();
    }
    if matches!(
        spec.outcome_type,
        OutcomeType::Count | OutcomeType::PositiveContinuous
    ) {
        return if wins(&["mean_deviance", "mae"]) {
            "PRODUCT_USEFUL"
        } else {
            "NOT_PRODUCT_USEFUL"
        }
        .into();
    }
    "NOT_PRODUCT_USEFUL".into()
}

pub fn run_baseline_challenge(
    train: &[CohortRow],
    test: &[CohortRow],
    spec: &ModelSpec,
    glm_test_metrics: &HashMap<String, f64>,
    base_rate: Option<f64>,
) -> (
    HashMap<String, HashMap<String, serde_json::Value>>,
    HashMap<String, serde_json::Value>,
    String,
) {
    let baseline_results = evaluate_baselines_on_test(train, test, spec);
    let (summary, status) =
        compare_glm_vs_best_baseline(glm_test_metrics, &baseline_results, spec, base_rate);
    (baseline_results, summary, status)
}
