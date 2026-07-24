//! GLM product analysis orchestration.

use crate::cohort::{build_cohort_from_config, verify_no_leakage};
use crate::config::{load_config, ValidationMode, GlmProductConfig};
use crate::features::{enrich_predictor_features, summarize_outcomes};
use crate::models::{fit_glm_suite, specs_from_config};
use crate::report::{create_run_id, run_directory, write_run_artifacts};
use crate::schema::{GlmProductReport, GlmProductResult};
use crate::validation::run_glm_validation;
use std::collections::HashMap;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ServiceError {
    #[error(transparent)]
    Config(#[from] crate::config::ConfigError),
    #[error(transparent)]
    Cohort(#[from] crate::cohort::CohortError),
    #[error("{0}")]
    Message(String),
}

pub fn run_analysis(
    config: &GlmProductConfig,
    run_id: Option<&str>,
) -> Result<GlmProductResult, ServiceError> {
    let run_id = run_id
        .map(|s| s.to_string())
        .unwrap_or_else(create_run_id);
    let mut warnings = Vec::new();
    let specs = specs_from_config(config);

    let mut cohort = build_cohort_from_config(config)?;
    if cohort.is_empty() {
        warnings.push("Cohort is empty after filtering.".into());
    }

    let leakage = verify_no_leakage(&cohort);
    if leakage
        .get("leakage_violations")
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
        > 0
    {
        warnings.push(format!(
            "Leakage violations detected: {}",
            leakage["leakage_violations"]
        ));
    }

    let outcome_summary = summarize_outcomes(&cohort);
    let fit_models = fit_glm_suite(&cohort, &specs, config.category_top_k)
        .map_err(ServiceError::Message)?;

    let events_path = config
        .resolved_events_path()
        .map_err(ServiceError::Config)?;

    let fit_report = GlmProductReport {
        corpus: events_path.display().to_string(),
        cohort_window_days: config.windows.outcome_window.days,
        n_visitors: cohort.len(),
        outcome_summary: outcome_summary.clone(),
        models: fit_models.clone(),
    };

    let validation_report = match config.validation.mode {
        ValidationMode::Full | ValidationMode::ValidateOnly => {
            enrich_predictor_features(&mut cohort);
            Some(run_glm_validation(
                &cohort,
                &specs,
                &events_path.display().to_string(),
                config.windows.prediction_window.r#type,
                config.windows.outcome_window.days,
                config.windows.prediction_window.n_events,
                config.validation.cross_validation.folds,
                config.validation.chronological_split.train_pct,
                config.validation.chronological_split.validation_pct,
                config.validation.random_seed,
            ))
        }
        ValidationMode::FitOnly => None,
    };

    let run_dir = run_directory(&config.output.directory, &run_id);
    let config_snapshot = config.model_dump_resolved().map_err(ServiceError::Config)?;

    let mut result = GlmProductResult {
        run_id: run_id.clone(),
        config_snapshot: config_snapshot.clone(),
        data_summary: HashMap::from([
            (
                "events_path".into(),
                serde_json::json!(events_path.display().to_string()),
            ),
            ("max_rows".into(), serde_json::json!(config.input.max_rows)),
        ]),
        cohort_summary: HashMap::from([
            ("n_visitors".into(), serde_json::json!(cohort.len())),
            ("leakage".into(), serde_json::json!(leakage)),
            ("outcome_summary".into(), serde_json::json!(outcome_summary)),
        ]),
        model_summaries: fit_models.clone(),
        validation_metrics: validation_report.clone(),
        coefficient_tables: fit_models.clone(),
        warnings,
        output_paths: HashMap::new(),
        disclaimer: crate::schema::DISCLAIMER.into(),
    };

    let output_paths = write_run_artifacts(
        &run_dir,
        &result,
        &fit_report,
        validation_report.as_ref(),
    )
    .map_err(|e| ServiceError::Message(e.to_string()))?;
    result.output_paths = output_paths;

    // Rewrite results with paths filled in
    let results_path = run_dir.join("results.json");
    std::fs::write(
        &results_path,
        serde_json::to_string_pretty(&result).unwrap_or_default(),
    )
    .map_err(|e| ServiceError::Message(e.to_string()))?;

    Ok(result)
}

pub fn run_from_config_path(
    path: impl AsRef<Path>,
    run_id: Option<&str>,
) -> Result<GlmProductResult, ServiceError> {
    let config = load_config(path)?;
    run_analysis(&config, run_id)
}
