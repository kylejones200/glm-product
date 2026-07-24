//! High-level GLM model fitting suite.

use crate::cohort::CohortRow;
use crate::config::{
    default_predictors, model_display_name, outcome_type, GlmFamilyName, GlmProductConfig,
};
use crate::features::enrich_predictor_features;
use crate::glm::design::{build_design_matrix, quantile};
use crate::glm::families::Family;
use crate::glm::irls::{fit_glm, FitResult};
use crate::schema::{CoefficientSummary, GlmFamily, GlmModelResult, ModelSpec, OutcomeType};

pub fn specs_from_config(config: &GlmProductConfig) -> Vec<ModelSpec> {
    let mut keys: Vec<_> = config.models.keys().cloned().collect();
    keys.sort();
    let mut specs = Vec::new();
    for key in keys {
        let entry = &config.models[&key];
        let predictors = entry
            .predictors
            .clone()
            .unwrap_or_else(|| {
                default_predictors(&entry.outcome)
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect()
            });
        let ot = OutcomeType::from_str_loose(outcome_type(&entry.outcome));
        let mut family = entry.family.map(|f| match f {
            GlmFamilyName::Logistic => GlmFamily::Logistic,
            GlmFamilyName::Poisson => GlmFamily::Poisson,
            GlmFamilyName::NegativeBinomial => GlmFamily::NegativeBinomial,
            GlmFamilyName::Gamma => GlmFamily::Gamma,
        });
        // Match Python: negative_binomial on future_category_switches → None (auto compare)
        if entry.outcome == "future_category_switches"
            && family == Some(GlmFamily::NegativeBinomial)
        {
            family = None;
        }
        specs.push(ModelSpec::new(
            model_display_name(&key),
            entry.outcome.clone(),
            ot,
            predictors,
            family,
        ));
    }
    specs
}

fn coef_table(result: &FitResult, use_exp: bool) -> Vec<CoefficientSummary> {
    result
        .coef_names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let estimate = result.coefficients[i];
            CoefficientSummary {
                name: name.clone(),
                estimate,
                std_error: result.std_errors[i],
                z_or_t: result.z_values[i],
                p_value: result.p_values[i],
                irr: if use_exp {
                    Some(estimate.clamp(-20.0, 20.0).exp())
                } else {
                    None
                },
            }
        })
        .collect()
}

fn family_from_spec(family: GlmFamily) -> Family {
    match family {
        GlmFamily::Logistic => Family::Binomial,
        GlmFamily::Poisson => Family::Poisson,
        GlmFamily::NegativeBinomial => Family::NegativeBinomial { alpha: 1 },
        GlmFamily::Gamma => Family::Gamma,
    }
}

pub fn fit_logistic(
    frame: &[CohortRow],
    outcome: &str,
    predictors: &[String],
    name: &str,
    category_col: &str,
    category_top_k: usize,
) -> Result<GlmModelResult, String> {
    let design = build_design_matrix(
        frame,
        outcome,
        predictors,
        category_col,
        category_top_k,
        99.0,
        true,
        None,
    );
    let result = fit_glm(
        &design.y,
        &design.x,
        &design.column_names,
        Family::Binomial,
        100,
    )
    .map_err(|e| e.to_string())?;
    let pseudo_r2 = if result.null_deviance > 0.0 {
        Some(1.0 - result.deviance / result.null_deviance)
    } else {
        None
    };
    Ok(GlmModelResult {
        name: name.into(),
        family: "logistic".into(),
        outcome: outcome.into(),
        outcome_type: "binary".into(),
        predictors: design.column_names,
        n_obs: design.y.len(),
        coefficients: coef_table(&result, true),
        aic: result.aic,
        bic: result.bic,
        pseudo_r2,
        deviance: Some(result.deviance),
        dispersion: None,
        overdispersed: None,
        alternate_family: None,
        alternate_aic: None,
        interpretation: format!("Logistic regression: {outcome} from outcome window."),
        business_meaning: "Early behavior predicting later funnel movement.".into(),
        caveats: vec![
            "Associations are not causal claims.".into(),
            "Predictors from prediction window only.".into(),
        ],
    })
}

pub fn fit_count_model(
    frame: &[CohortRow],
    outcome: &str,
    predictors: &[String],
    name: &str,
    force_family: Option<&str>,
    category_top_k: usize,
) -> Result<GlmModelResult, String> {
    let design = build_design_matrix(
        frame,
        outcome,
        predictors,
        "pred_top_category",
        category_top_k,
        99.0,
        true,
        None,
    );
    let y: Vec<f64> = design.y.iter().map(|v| v.max(0.0)).collect();

    let poisson = fit_glm(&y, &design.x, &design.column_names, Family::Poisson, 100)
        .map_err(|e| e.to_string())?;
    let dispersion = poisson.pearson_chi2 / poisson.df_resid;
    let overdispersed = dispersion > 1.5;

    let nb = fit_glm(
        &y,
        &design.x,
        &design.column_names,
        Family::NegativeBinomial { alpha: 1 },
        100,
    )
    .ok();

    let (chosen, family, alternate_family, alternate_aic) = match force_family {
        Some("poisson") => (
            poisson,
            "poisson".to_string(),
            nb.as_ref().map(|_| "negative_binomial".to_string()),
            nb.as_ref().map(|r| r.aic),
        ),
        Some("negative_binomial") => {
            if let Some(nb_r) = nb {
                (
                    nb_r,
                    "negative_binomial".to_string(),
                    Some("poisson".into()),
                    Some(poisson.aic),
                )
            } else {
                (poisson, "poisson".into(), None, None)
            }
        }
        _ => {
            if let Some(ref nb_r) = nb {
                if nb_r.aic < poisson.aic {
                    (
                        nb_r.clone(),
                        "negative_binomial".into(),
                        Some("poisson".into()),
                        Some(poisson.aic),
                    )
                } else {
                    (
                        poisson,
                        "poisson".into(),
                        Some("negative_binomial".into()),
                        Some(nb_r.aic),
                    )
                }
            } else {
                (poisson, "poisson".into(), None, None)
            }
        }
    };

    Ok(GlmModelResult {
        name: name.into(),
        family,
        outcome: outcome.into(),
        outcome_type: "count".into(),
        predictors: design.column_names,
        n_obs: y.len(),
        coefficients: coef_table(&chosen, true),
        aic: chosen.aic,
        bic: chosen.bic,
        pseudo_r2: None,
        deviance: Some(chosen.deviance),
        dispersion: Some(dispersion),
        overdispersed: Some(overdispersed),
        alternate_family,
        alternate_aic,
        interpretation: format!("Count model: {outcome}."),
        business_meaning: "Early behavior predicting later count outcome.".into(),
        caveats: vec![
            "Associations are not causal claims.".into(),
            "Outcomes from outcome window only.".into(),
        ],
    })
}

pub fn fit_gamma(
    frame: &[CohortRow],
    outcome: &str,
    predictors: &[String],
    name: &str,
    min_positive: f64,
    category_top_k: usize,
) -> Result<GlmModelResult, String> {
    let filtered: Vec<CohortRow> = frame
        .iter()
        .filter(|r| r.get_f64(outcome).unwrap_or(0.0) > min_positive)
        .cloned()
        .collect();
    if filtered.is_empty() {
        return Err(format!("no positive observations for {outcome}"));
    }
    let vals: Vec<f64> = filtered
        .iter()
        .map(|r| r.get_f64(outcome).unwrap())
        .collect();
    let mut cap = quantile(&vals, 99.0);
    if !cap.is_finite() || cap <= min_positive {
        let mut sorted = vals.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        cap = sorted[sorted.len() / 2];
    }
    let mut capped = filtered;
    for row in &mut capped {
        if let Some(v) = row.get_f64(outcome) {
            let clipped = v.clamp(min_positive, cap);
            match outcome {
                "future_mean_return_gap_hrs" => row.future_mean_return_gap_hrs = clipped,
                _ => {}
            }
        }
    }

    let design = build_design_matrix(
        &capped,
        outcome,
        predictors,
        "pred_top_category",
        category_top_k,
        99.0,
        true,
        None,
    );
    let result = fit_glm(
        &design.y,
        &design.x,
        &design.column_names,
        Family::Gamma,
        100,
    )
    .map_err(|e| e.to_string())?;

    Ok(GlmModelResult {
        name: name.into(),
        family: "gamma".into(),
        outcome: outcome.into(),
        outcome_type: "positive_continuous".into(),
        predictors: design.column_names,
        n_obs: design.y.len(),
        coefficients: coef_table(&result, true),
        aic: result.aic,
        bic: result.bic,
        pseudo_r2: None,
        deviance: Some(result.deviance),
        dispersion: None,
        overdispersed: None,
        alternate_family: None,
        alternate_aic: None,
        interpretation: format!("Gamma regression: {outcome}."),
        business_meaning: "Early behavior predicting later return cadence.".into(),
        caveats: vec![
            "Associations are not causal claims.".into(),
            format!("Gamma model fit only to visitors with {outcome} > {min_positive}."),
        ],
    })
}

pub fn fit_model_spec(
    frame: &[CohortRow],
    spec: &ModelSpec,
    category_top_k: usize,
) -> Result<GlmModelResult, String> {
    match spec.family {
        Some(GlmFamily::Logistic) => fit_logistic(
            frame,
            &spec.outcome,
            &spec.predictors,
            &spec.name,
            &spec.category_col,
            category_top_k,
        ),
        Some(GlmFamily::Poisson) => fit_count_model(
            frame,
            &spec.outcome,
            &spec.predictors,
            &spec.name,
            Some("poisson"),
            category_top_k,
        ),
        Some(GlmFamily::NegativeBinomial) => fit_count_model(
            frame,
            &spec.outcome,
            &spec.predictors,
            &spec.name,
            Some("negative_binomial"),
            category_top_k,
        ),
        Some(GlmFamily::Gamma) => fit_gamma(
            frame,
            &spec.outcome,
            &spec.predictors,
            &spec.name,
            spec.min_positive,
            category_top_k,
        ),
        None => fit_count_model(
            frame,
            &spec.outcome,
            &spec.predictors,
            &spec.name,
            None,
            category_top_k,
        ),
    }
}

pub fn fit_glm_suite(
    cohort: &[CohortRow],
    specs: &[ModelSpec],
    category_top_k: usize,
) -> Result<Vec<GlmModelResult>, String> {
    let mut frame = cohort.to_vec();
    enrich_predictor_features(&mut frame);
    let mut out = Vec::new();
    for spec in specs {
        out.push(fit_model_spec(&frame, spec, category_top_k)?);
    }
    Ok(out)
}

/// Fit for validation (returns raw FitResult + design columns).
pub fn fit_spec_raw(
    frame: &[CohortRow],
    spec: &ModelSpec,
    family_prefer: Option<&str>,
) -> Result<(FitResult, Vec<String>, Family, Vec<usize>), String> {
    let mut work = frame.to_vec();
    if spec.outcome_type == OutcomeType::PositiveContinuous {
        work.retain(|r| r.get_f64(&spec.outcome).unwrap_or(0.0) > spec.min_positive);
        let vals: Vec<f64> = work
            .iter()
            .filter_map(|r| r.get_f64(&spec.outcome))
            .collect();
        let cap = quantile(&vals, 99.0);
        for row in &mut work {
            if let Some(v) = row.get_f64(&spec.outcome) {
                if outcome_is_gap(&spec.outcome) {
                    row.future_mean_return_gap_hrs = v.min(cap);
                }
            }
        }
    }

    let design = build_design_matrix(
        &work,
        &spec.outcome,
        &spec.predictors,
        &spec.category_col,
        8,
        99.0,
        true,
        None,
    );
    let mut y = design.y.clone();
    if spec.outcome_type == OutcomeType::Count {
        for v in &mut y {
            *v = v.max(0.0);
        }
    }

    let family = match (spec.family, family_prefer, spec.outcome_type) {
        (Some(GlmFamily::Logistic), _, _) | (_, _, OutcomeType::Binary) => Family::Binomial,
        (Some(GlmFamily::Gamma), _, _) | (_, _, OutcomeType::PositiveContinuous) => Family::Gamma,
        (_, Some("negative_binomial"), _) | (Some(GlmFamily::NegativeBinomial), _, _) => {
            Family::NegativeBinomial { alpha: 1 }
        }
        _ => Family::Poisson,
    };

    let result = fit_glm(&y, &design.x, &design.column_names, family, 100)
        .map_err(|e| e.to_string())?;
    Ok((result, design.column_names, family, design.row_indices))
}

fn outcome_is_gap(outcome: &str) -> bool {
    outcome == "future_mean_return_gap_hrs"
}

pub fn family_from_name(name: &str) -> Family {
    family_from_spec(match name {
        "logistic" => GlmFamily::Logistic,
        "gamma" => GlmFamily::Gamma,
        "negative_binomial" => GlmFamily::NegativeBinomial,
        _ => GlmFamily::Poisson,
    })
}
