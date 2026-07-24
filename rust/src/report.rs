//! Report rendering and artifact writers.

use crate::schema::{GlmModelResult, GlmProductReport, GlmProductResult, GlmValidationReport};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

pub fn render_report(report: &GlmProductReport) -> String {
    let mut lines = vec![
        "# GLM Product Analysis — Retailrocket Archive".into(),
        String::new(),
        "Predictive GLMs: prediction-window features → future outcomes.".into(),
        String::new(),
        format!("**Corpus:** `{}`  ", report.corpus),
        format!("**Cohort window:** first {} days per visitor  ", report.cohort_window_days),
        format!("**Visitors:** {}", report.n_visitors),
        String::new(),
        "## Outcome shapes".into(),
        String::new(),
        "| Outcome | Type | Mean | Var/Mean |".into(),
        "|---|---|---:|---:|".into(),
    ];
    for (outcome, stats) in &report.outcome_summary {
        let ot = stats
            .get("outcome_type")
            .and_then(|v| v.as_str())
            .unwrap_or("?");
        let mean = stats.get("mean").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let disp = stats
            .get("dispersion_ratio")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        lines.push(format!(
            "| `{outcome}` | {ot} | {mean:.3} | {disp:.2} |"
        ));
    }
    lines.push(String::new());
    for model in &report.models {
        lines.push(render_model_section(model));
    }
    lines.extend([
        "## Core lesson".into(),
        String::new(),
        "GLMs are useful for product development because product telemetry has structure.".into(),
        String::new(),
        "## Disclaimer".into(),
        String::new(),
        "This is predictive and associational analysis. It does not prove causality. Product action should come from a controlled test or a clean holdout.".into(),
        String::new(),
    ]);
    lines.join("\n")
}

fn render_model_section(model: &GlmModelResult) -> String {
    let mut lines = vec![
        format!("## {}", model.name),
        String::new(),
        format!("**Family:** {}  ", model.family.replace('_', " ")),
        format!("**Outcome:** `{}` ({})  ", model.outcome, model.outcome_type),
        format!("**N:** {}", model.n_obs),
        String::new(),
        "### Coefficients".into(),
        String::new(),
        "| Predictor | Coef | OR/IRR | p-value |".into(),
        "|---|---:|---:|---:|".into(),
    ];
    for coef in &model.coefficients {
        let effect = coef
            .irr
            .map(|v| format!("{v:.3}"))
            .unwrap_or_else(|| "—".into());
        lines.push(format!(
            "| `{}` | {:+.4} | {effect} | {:.4} |",
            coef.name, coef.estimate, coef.p_value
        ));
    }
    lines.push(String::new());
    lines.join("\n")
}

pub fn render_validation_report(report: &GlmValidationReport) -> String {
    let mut lines = vec![
        "# GLM Product Validation".into(),
        String::new(),
        format!("**Corpus:** `{}`", report.corpus),
        format!("**Prediction window:** {}", report.prediction_window),
        format!("**Outcome window:** {}", report.outcome_window),
        String::new(),
        "## Split counts".into(),
        String::new(),
    ];
    for (k, v) in &report.split_counts {
        lines.push(format!("- {k}: {v}"));
    }
    lines.push(String::new());
    lines.push("## Product usefulness".into());
    lines.push(String::new());
    for (name, status) in &report.product_usefulness_status {
        lines.push(format!("- **{name}:** {status}"));
    }
    lines.push(String::new());
    lines.push(format!("{}", report.disclaimer));
    lines.push(String::new());
    lines.join("\n")
}

pub fn write_run_artifacts(
    run_dir: &Path,
    result: &GlmProductResult,
    fit_report: &GlmProductReport,
    validation_report: Option<&GlmValidationReport>,
) -> Result<HashMap<String, String>, std::io::Error> {
    fs::create_dir_all(run_dir)?;
    let mut paths = HashMap::new();

    let results_path = run_dir.join("results.json");
    fs::write(
        &results_path,
        serde_json::to_string_pretty(result).unwrap_or_default(),
    )?;
    paths.insert("results".into(), results_path.display().to_string());

    let report_md = render_report(fit_report);
    let report_path = run_dir.join("report.md");
    fs::write(&report_path, &report_md)?;
    paths.insert("report".into(), report_path.display().to_string());

    let fit_json = run_dir.join("fit_report.json");
    fs::write(
        &fit_json,
        serde_json::to_string_pretty(fit_report).unwrap_or_default(),
    )?;
    paths.insert("fit_report".into(), fit_json.display().to_string());

    if let Some(vr) = validation_report {
        let vjson = run_dir.join("validation.json");
        fs::write(
            &vjson,
            serde_json::to_string_pretty(vr).unwrap_or_default(),
        )?;
        paths.insert("validation".into(), vjson.display().to_string());
        let vmd = run_dir.join("validation_report.md");
        fs::write(&vmd, render_validation_report(vr))?;
        paths.insert("validation_report".into(), vmd.display().to_string());
    }

    Ok(paths)
}

pub fn create_run_id() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("run_{secs}")
}

pub fn run_directory(output_dir: &str, run_id: &str) -> PathBuf {
    PathBuf::from(output_dir).join(run_id)
}
