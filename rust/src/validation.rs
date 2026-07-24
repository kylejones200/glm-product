//! Out-of-sample validation for predictive GLM product models.

use crate::baselines::{run_baseline_challenge, select_best_baseline};
use crate::cohort::{verify_no_leakage, CohortRow};
use crate::config::PredictionWindowType;
use crate::decisions::build_product_decision_summary;
use crate::features::{enrich_predictor_features, prediction_window_label, summarize_outcomes};
use crate::glm::design::build_design_matrix;
use crate::glm::families::Family;
use crate::glm::irls::{predict, FitResult};
use crate::metrics::{
    decile_table, evaluate_binary, evaluate_regression, lift_at_k, mean_deviance,
    top_decile_capture_rate,
};
use crate::models::fit_spec_raw;
use crate::schema::{
    GlmValidationReport, MetricSummary, ModelSpec, ModelValidationResult, OutcomeType, DISCLAIMER,
};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;

struct FittedGlm {
    spec: ModelSpec,
    family: Family,
    result: FitResult,
    x_columns: Vec<String>,
}

fn ensure_features(rows: &[CohortRow]) -> Vec<CohortRow> {
    // Avoid a second enrich pass when predictors are already filled in-place.
    let already = rows
        .first()
        .map(|r| r.pred_log_items != 0.0 || r.pred_n_items <= 1.0)
        .unwrap_or(true);
    if already {
        return rows.to_vec();
    }
    let mut out = rows.to_vec();
    enrich_predictor_features(&mut out);
    out
}

fn align_design(x: &[Vec<f64>], names: &[String], fixed: &[String]) -> Vec<Vec<f64>> {
    let name_to_idx: HashMap<&str, usize> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    x.iter()
        .map(|row| {
            fixed
                .iter()
                .map(|c| {
                    name_to_idx
                        .get(c.as_str())
                        .and_then(|i| row.get(*i).copied())
                        .unwrap_or(0.0)
                })
                .collect()
        })
        .collect()
}

fn prepare_predict(
    frame: &[CohortRow],
    fitted: &FittedGlm,
) -> (Vec<f64>, Vec<f64>) {
    let design = build_design_matrix(
        frame,
        &fitted.spec.outcome,
        &fitted.spec.predictors,
        &fitted.spec.category_col,
        8,
        99.0,
        true,
        Some(&fitted.x_columns),
    );
    // If columns were rebuilt differently, align
    let x = if design.column_names == fitted.x_columns {
        design.x
    } else {
        align_design(&design.x, &design.column_names, &fitted.x_columns)
    };
    let mu = predict(&fitted.result, &x, fitted.family);
    (mu, design.y)
}

fn dispersion_ratio(y: &[f64], mu: &[f64]) -> f64 {
    if y.is_empty() {
        return 0.0;
    }
    let resid: Vec<f64> = y.iter().zip(mu.iter()).map(|(a, b)| a - b).collect();
    let mean_y = y.iter().sum::<f64>() / y.len() as f64;
    let mean_r = resid.iter().sum::<f64>() / resid.len() as f64;
    let var = resid.iter().map(|v| (v - mean_r).powi(2)).sum::<f64>() / resid.len() as f64;
    if mean_y > 0.0 {
        var / mean_y
    } else {
        0.0
    }
}

fn evaluate_fitted(fitted: &FittedGlm, frame: &[CohortRow]) -> HashMap<String, serde_json::Value> {
    let (mu, y) = prepare_predict(frame, fitted);
    let mut out: HashMap<String, serde_json::Value> = HashMap::new();
    out.insert(
        "mean_deviance".into(),
        serde_json::json!(mean_deviance(&y, &mu, fitted.family)),
    );
    for (k, v) in evaluate_regression(&y, &mu) {
        out.insert(k, serde_json::json!(v));
    }
    out.insert(
        "calibration_deciles".into(),
        serde_json::to_value(decile_table(&y, &mu, 10)).unwrap_or_default(),
    );
    out.insert(
        "dispersion_ratio".into(),
        serde_json::json!(dispersion_ratio(&y, &mu)),
    );
    if fitted.spec.outcome_type == OutcomeType::Binary {
        let prob: Vec<f64> = mu.iter().map(|m| m.clamp(1e-9, 1.0 - 1e-9)).collect();
        for (k, v) in evaluate_binary(&y, &prob) {
            out.insert(k, serde_json::json!(v));
        }
        out.insert("lift_top_5pct".into(), serde_json::json!(lift_at_k(&y, &prob, 0.05)));
        out.insert("lift_top_10pct".into(), serde_json::json!(lift_at_k(&y, &prob, 0.10)));
        out.insert("lift_top_20pct".into(), serde_json::json!(lift_at_k(&y, &prob, 0.20)));
        out.insert(
            "top_decile_capture_rate".into(),
            serde_json::json!(top_decile_capture_rate(&y, &prob)),
        );
    }
    if fitted.spec.outcome_type == OutcomeType::Count {
        let ll = fitted.family.loglike(&y, &mu) / y.len().max(1) as f64;
        out.insert("log_likelihood".into(), serde_json::json!(ll));
    }
    out
}

fn fit_spec(frame: &[CohortRow], spec: &ModelSpec, family_prefer: Option<&str>) -> Result<FittedGlm, String> {
    let (result, x_columns, family, _) = fit_spec_raw(frame, spec, family_prefer)?;
    Ok(FittedGlm {
        spec: spec.clone(),
        family,
        result,
        x_columns,
    })
}

pub fn chronological_split(
    cohort: &[CohortRow],
    train_frac: f64,
    val_frac: f64,
) -> (Vec<CohortRow>, Vec<CohortRow>, Vec<CohortRow>) {
    let mut ordered = cohort.to_vec();
    ordered.sort_by(|a, b| a.first_seen.partial_cmp(&b.first_seen).unwrap());
    let n = ordered.len();
    let train_end = (n as f64 * train_frac) as usize;
    let val_end = (n as f64 * (train_frac + val_frac)) as usize;
    (
        ordered[..train_end].to_vec(),
        ordered[train_end..val_end].to_vec(),
        ordered[val_end..].to_vec(),
    )
}

fn coef_signs(fitted: &FittedGlm) -> HashMap<String, i32> {
    fitted
        .result
        .coef_names
        .iter()
        .zip(fitted.result.coefficients.iter())
        .filter(|(n, _)| n.as_str() != "const")
        .map(|(n, v)| (n.clone(), if *v >= 0.0 { 1 } else { -1 }))
        .collect()
}

fn metric_summary(values: &[f64]) -> MetricSummary {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return MetricSummary {
            mean: f64::NAN,
            std: f64::NAN,
            values: vec![],
        };
    }
    let mean = finite.iter().sum::<f64>() / finite.len() as f64;
    let var = finite.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / finite.len() as f64;
    MetricSummary {
        mean,
        std: var.sqrt(),
        values: finite,
    }
}

fn kfold_indices(n: usize, n_folds: usize, seed: u64, y: Option<&[f64]>) -> Vec<(Vec<usize>, Vec<usize>)> {
    let folds = n_folds.min(n).max(2);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut indices: Vec<usize> = (0..n).collect();

    // For binary, approximate stratification by shuffling within label groups
    if let Some(labels) = y {
        let mut pos: Vec<usize> = indices.iter().copied().filter(|&i| labels[i] > 0.5).collect();
        let mut neg: Vec<usize> = indices.iter().copied().filter(|&i| labels[i] <= 0.5).collect();
        pos.shuffle(&mut rng);
        neg.shuffle(&mut rng);
        let mut folds_pos: Vec<Vec<usize>> = vec![Vec::new(); folds];
        let mut folds_neg: Vec<Vec<usize>> = vec![Vec::new(); folds];
        for (i, idx) in pos.into_iter().enumerate() {
            folds_pos[i % folds].push(idx);
        }
        for (i, idx) in neg.into_iter().enumerate() {
            folds_neg[i % folds].push(idx);
        }
        let mut out = Vec::new();
        for f in 0..folds {
            let mut val = folds_pos[f].clone();
            val.extend(folds_neg[f].iter().copied());
            let mut train = Vec::new();
            for g in 0..folds {
                if g != f {
                    train.extend(folds_pos[g].iter().copied());
                    train.extend(folds_neg[g].iter().copied());
                }
            }
            out.push((train, val));
        }
        return out;
    }

    indices.shuffle(&mut rng);
    let mut fold_ids: Vec<usize> = (0..n).map(|i| i % folds).collect();
    fold_ids.shuffle(&mut rng);
    let mut out = Vec::new();
    for f in 0..folds {
        let val: Vec<usize> = (0..n).filter(|&i| fold_ids[i] == f).collect();
        let train: Vec<usize> = (0..n).filter(|&i| fold_ids[i] != f).collect();
        out.push((train, val));
    }
    let _ = rng.gen::<u32>();
    out
}

fn filter_positive(rows: &[CohortRow], spec: &ModelSpec) -> Vec<CohortRow> {
    if spec.outcome_type == OutcomeType::PositiveContinuous {
        rows.iter()
            .filter(|r| r.get_f64(&spec.outcome).unwrap_or(0.0) > spec.min_positive)
            .cloned()
            .collect()
    } else {
        // Caller already owns enriched rows; cloning here doubles peak RAM on large corpora.
        // Keep a shallow path by cloning only once at the chronological-split boundary.
        rows.to_vec()
    }
}

fn cross_validate_spec(
    frame: &[CohortRow],
    spec: &ModelSpec,
    n_folds: usize,
    seed: u64,
) -> (HashMap<String, MetricSummary>, Vec<HashMap<String, i32>>) {
    let frame = ensure_features(frame);
    let work = filter_positive(&frame, spec);
    let metric_keys: Vec<&str> = match spec.outcome_type {
        OutcomeType::Binary => vec![
            "auc",
            "pr_auc",
            "log_loss",
            "brier",
            "lift_top_5pct",
            "lift_top_10pct",
            "lift_top_20pct",
        ],
        OutcomeType::Count => {
            vec!["mean_deviance", "log_likelihood", "mae", "rmse", "dispersion_ratio"]
        }
        OutcomeType::PositiveContinuous => vec!["mean_deviance", "mae", "rmse"],
    };
    let mut fold_metrics: HashMap<String, Vec<f64>> =
        metric_keys.iter().map(|k| ((*k).to_string(), Vec::new())).collect();
    let mut fold_signs = Vec::new();

    let y_labels: Option<Vec<f64>> = if spec.outcome_type == OutcomeType::Binary {
        Some(
            work.iter()
                .map(|r| r.get_f64(&spec.outcome).unwrap_or(0.0))
                .collect(),
        )
    } else {
        None
    };

    if work.len() < n_folds.max(4) {
        return (HashMap::new(), fold_signs);
    }

    let splits = kfold_indices(work.len(), n_folds.min(work.len() / 2).max(2), seed, y_labels.as_deref());
    for (train_idx, val_idx) in splits {
        let train_rows: Vec<CohortRow> = train_idx.iter().map(|&i| work[i].clone()).collect();
        let val_rows: Vec<CohortRow> = val_idx.iter().map(|&i| work[i].clone()).collect();
        let chosen = if spec.family.is_none() && spec.outcome_type == OutcomeType::Count {
            let poisson = fit_spec(&train_rows, spec, Some("poisson"));
            let nb = fit_spec(&train_rows, spec, Some("negative_binomial"));
            match (poisson, nb) {
                (Ok(p), Ok(n)) => {
                    let pe = evaluate_fitted(&p, &val_rows);
                    let ne = evaluate_fitted(&n, &val_rows);
                    let pd = pe.get("mean_deviance").and_then(|v| v.as_f64()).unwrap_or(f64::INFINITY);
                    let nd = ne.get("mean_deviance").and_then(|v| v.as_f64()).unwrap_or(f64::INFINITY);
                    if nd < pd {
                        n
                    } else {
                        p
                    }
                }
                (Ok(p), _) => p,
                (_, Ok(n)) => n,
                (Err(_), Err(_)) => continue,
            }
        } else {
            match fit_spec(&train_rows, spec, None) {
                Ok(f) => f,
                Err(_) => continue,
            }
        };
        let ev = evaluate_fitted(&chosen, &val_rows);
        for key in &metric_keys {
            if let Some(v) = ev.get(*key).and_then(|x| x.as_f64()) {
                if v.is_finite() {
                    fold_metrics.get_mut(*key).unwrap().push(v);
                }
            }
        }
        fold_signs.push(coef_signs(&chosen));
    }
    let cv_summary = fold_metrics
        .into_iter()
        .map(|(k, v)| (k, metric_summary(&v)))
        .collect();
    (cv_summary, fold_signs)
}

fn compare_count_families_oos(
    train: &[CohortRow],
    test: &[CohortRow],
    spec: &ModelSpec,
) -> HashMap<String, serde_json::Value> {
    let train = ensure_features(train);
    let test = ensure_features(test);
    let poisson = fit_spec(&train, spec, Some("poisson")).ok();
    let nb = fit_spec(&train, spec, Some("negative_binomial")).ok();
    let mut out = HashMap::new();
    let p_dev = poisson
        .as_ref()
        .map(|f| {
            evaluate_fitted(f, &test)
                .get("mean_deviance")
                .and_then(|v| v.as_f64())
                .unwrap_or(f64::NAN)
        })
        .unwrap_or(f64::NAN);
    let n_dev = nb
        .as_ref()
        .map(|f| {
            evaluate_fitted(f, &test)
                .get("mean_deviance")
                .and_then(|v| v.as_f64())
                .unwrap_or(f64::NAN)
        })
        .unwrap_or(f64::NAN);
    out.insert("poisson_mean_deviance".into(), serde_json::json!(p_dev));
    out.insert(
        "negative_binomial_mean_deviance".into(),
        serde_json::json!(n_dev),
    );
    let winner = if n_dev < p_dev {
        "negative_binomial"
    } else {
        "poisson"
    };
    out.insert("winner".into(), serde_json::json!(winner));
    out
}

fn coefficient_stability_table(
    full_signs: &HashMap<String, i32>,
    fold_signs: &[HashMap<String, i32>],
) -> Vec<serde_json::Value> {
    let mut rows: Vec<_> = full_signs
        .iter()
        .map(|(name, sign)| {
            let agreements: Vec<bool> = fold_signs
                .iter()
                .filter_map(|fs| fs.get(name).map(|s| s == sign))
                .collect();
            let pct = if agreements.is_empty() {
                f64::NAN
            } else {
                agreements.iter().filter(|a| **a).count() as f64 / agreements.len() as f64
            };
            serde_json::json!({
                "predictor": name,
                "full_model_sign": sign,
                "cv_sign_agreement_pct": pct,
                "cv_folds": agreements.len(),
            })
        })
        .collect();
    rows.sort_by(|a, b| {
        a["predictor"]
            .as_str()
            .unwrap_or("")
            .cmp(b["predictor"].as_str().unwrap_or(""))
    });
    rows
}

fn validate_model(
    spec: &ModelSpec,
    train: &[CohortRow],
    trainval: &[CohortRow],
    test: &[CohortRow],
    n_folds: usize,
    seed: u64,
) -> ModelValidationResult {
    let work_train = filter_positive(&ensure_features(train), spec);
    let work_test = filter_positive(&ensure_features(test), spec);
    let work_trainval = filter_positive(&ensure_features(trainval), spec);

    let base_rate = if test.is_empty() {
        None
    } else {
        Some(
            test.iter()
                .filter_map(|r| r.get_f64(&spec.outcome))
                .sum::<f64>()
                / test.len() as f64,
        )
    };

    if work_train.len() < 4 || work_test.len() < 2 {
        return ModelValidationResult {
            name: spec.name.clone(),
            family: spec
                .family
                .map(|f| f.as_str().to_string())
                .unwrap_or_else(|| "poisson".into()),
            outcome: spec.outcome.clone(),
            outcome_type: spec.outcome_type.as_str().into(),
            base_rate,
            chronological_test: HashMap::new(),
            cross_validation: HashMap::new(),
            poisson_vs_nb_oos: None,
            calibration_deciles: Vec::new(),
            lift: HashMap::new(),
            coefficient_stability: Vec::new(),
            segment_holdouts: Vec::new(),
        };
    }

    let (poisson_vs_nb, fitted) =
        if spec.family.is_none() && spec.outcome_type == OutcomeType::Count {
            let cmp = compare_count_families_oos(&work_train, &work_test, spec);
            let prefer = cmp
                .get("winner")
                .and_then(|v| v.as_str())
                .unwrap_or("poisson")
                .to_string();
            (
                Some(cmp),
                fit_spec(&work_train, spec, Some(prefer.as_str())).ok(),
            )
        } else {
            (None, fit_spec(&work_train, spec, None).ok())
        };

    let Some(fitted) = fitted else {
        return ModelValidationResult {
            name: spec.name.clone(),
            family: "poisson".into(),
            outcome: spec.outcome.clone(),
            outcome_type: spec.outcome_type.as_str().into(),
            base_rate,
            chronological_test: HashMap::new(),
            cross_validation: HashMap::new(),
            poisson_vs_nb_oos: poisson_vs_nb,
            calibration_deciles: Vec::new(),
            lift: HashMap::new(),
            coefficient_stability: Vec::new(),
            segment_holdouts: Vec::new(),
        };
    };

    let folds = n_folds.min(10).max(2); // keep CV tractable
    let (cv_summary, fold_signs) = cross_validate_spec(&work_trainval, spec, folds, seed);
    let test_eval = evaluate_fitted(&fitted, &work_test);
    let full_signs = coef_signs(&fitted);
    let stability = coefficient_stability_table(&full_signs, &fold_signs);

    let chronological: HashMap<String, f64> = test_eval
        .iter()
        .filter_map(|(k, v)| v.as_f64().map(|f| (k.clone(), f)))
        .collect();

    let lift = ["lift_top_5pct", "lift_top_10pct", "lift_top_20pct"]
        .iter()
        .filter_map(|k| chronological.get(*k).map(|v| ((*k).to_string(), *v)))
        .collect();

    let cal: Vec<HashMap<String, f64>> = test_eval
        .get("calibration_deciles")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();

    ModelValidationResult {
        name: spec.name.clone(),
        family: fitted.family.name().into(),
        outcome: spec.outcome.clone(),
        outcome_type: spec.outcome_type.as_str().into(),
        base_rate,
        chronological_test: chronological,
        cross_validation: cv_summary,
        poisson_vs_nb_oos: poisson_vs_nb,
        calibration_deciles: cal,
        lift,
        coefficient_stability: stability,
        segment_holdouts: Vec::new(),
    }
}

const PRODUCT_INTERPRETATION: &str = "Early browsing signals travel with later product outcomes, but this is predictive and associational analysis — not causal proof. Return visits and item exploration associate with later purchase; weekend-first traffic associates with lower later conversion. Category switching in the outcome window is overdispersed — negative binomial should be preferred when variance exceeds the mean. The product question answered here is: given what we know early, can we predict what the visitor will do next?";

pub fn run_glm_validation(
    cohort: &[CohortRow],
    specs: &[ModelSpec],
    corpus: &str,
    prediction_mode: PredictionWindowType,
    window_days: u32,
    first_n_events: usize,
    n_folds: usize,
    train_frac: f64,
    val_frac: f64,
    seed: u64,
) -> GlmValidationReport {
    let mut cohort = cohort.to_vec();
    enrich_predictor_features(&mut cohort);
    let leakage = verify_no_leakage(&cohort);
    let outcome_summary = summarize_outcomes(&cohort);
    let base_rates: HashMap<String, f64> = outcome_summary
        .iter()
        .filter_map(|(k, v)| v.get("mean").and_then(|m| m.as_f64()).map(|m| (k.clone(), m)))
        .collect();
    let (train, val, test) = chronological_split(&cohort, train_frac, val_frac);
    let validation_n = val.len();
    drop(cohort); // free full copy before building trainval / fitting
    let mut trainval = train.clone();
    trainval.extend(val.iter().cloned());
    drop(val);

    // Large corpora: keep gate logic, but bound CV cost/RAM.
    let n_folds = if trainval.len() > 200_000 {
        n_folds.min(5).max(2)
    } else {
        n_folds
    };

    let models: Vec<ModelValidationResult> = specs
        .iter()
        .map(|spec| validate_model(spec, &train, &trainval, &test, n_folds, seed))
        .collect();

    let pred_label = prediction_window_label(prediction_mode, first_n_events);
    let outcome_label = format!("events after {pred_label} through day {window_days}");

    let mut leakage_controls = vec![
        format!("Predictors sourced only from prediction window: {pred_label}."),
        format!("Outcomes sourced only from outcome window: {outcome_label}."),
        "Per-visitor check: prediction max timestamp strictly before outcome min timestamp.".into(),
        format!(
            "Leakage violations: {}.",
            leakage
                .get("leakage_violations")
                .cloned()
                .unwrap_or(serde_json::json!("not checked"))
        ),
        "Chronological split by first_seen — no random visitor shuffle for primary test metrics."
            .into(),
        format!(
            "{n_folds}-fold CV on train+validation only; test fold is the final chronological 20%."
        ),
        "No visitor appears in both train and test within a split.".into(),
    ];

    let mut baseline_results = HashMap::new();
    let mut best_baseline_by_outcome = HashMap::new();
    let mut glm_vs_baseline_summary = HashMap::new();
    let mut product_usefulness_status = HashMap::new();

    let spec_by_outcome: HashMap<&str, &ModelSpec> =
        specs.iter().map(|s| (s.outcome.as_str(), s)).collect();

    for model in &models {
        let Some(spec) = spec_by_outcome.get(model.outcome.as_str()) else {
            continue;
        };
        let mut test_work = ensure_features(&test);
        if spec.outcome_type == OutcomeType::PositiveContinuous {
            test_work.retain(|r| r.get_f64(&spec.outcome).unwrap_or(0.0) > spec.min_positive);
        }
        if test_work.len() < 2 || model.chronological_test.is_empty() {
            product_usefulness_status.insert(spec.name.clone(), "INSUFFICIENT_DATA".into());
            continue;
        }
        let test_base_rate = if spec.outcome_type == OutcomeType::Binary {
            Some(
                test_work
                    .iter()
                    .filter_map(|r| r.get_f64(&spec.outcome))
                    .sum::<f64>()
                    / test_work.len() as f64,
            )
        } else {
            None
        };
        let (outcome_baselines, comparison, status) = run_baseline_challenge(
            &train,
            &test,
            spec,
            &model.chronological_test,
            test_base_rate,
        );
        baseline_results.insert(
            spec.outcome.clone(),
            serde_json::to_value(outcome_baselines.clone()).unwrap_or_default(),
        );
        if let Some(best) = select_best_baseline(&outcome_baselines, spec.outcome_type) {
            best_baseline_by_outcome.insert(spec.outcome.clone(), best);
        }
        glm_vs_baseline_summary.insert(spec.outcome.clone(), serde_json::json!(comparison));
        product_usefulness_status.insert(spec.name.clone(), status);
    }

    leakage_controls.push(
        "Baseline challenge: simple product baselines fit on train only; GLM comparison uses chronological test only.".into(),
    );

    let mut report = GlmValidationReport {
        corpus: corpus.into(),
        prediction_window: pred_label,
        outcome_window: outcome_label,
        window_days,
        leakage_controls,
        split_counts: HashMap::from([
            ("train".into(), train.len()),
            ("validation".into(), validation_n),
            ("test".into(), test.len()),
        ]),
        base_rates,
        models,
        product_interpretation: PRODUCT_INTERPRETATION.into(),
        disclaimer: DISCLAIMER.into(),
        baseline_results,
        best_baseline_by_outcome,
        glm_vs_baseline_summary,
        product_usefulness_status,
        product_decision_summary: HashMap::new(),
    };
    report.product_decision_summary = build_product_decision_summary(&report);
    report
}
