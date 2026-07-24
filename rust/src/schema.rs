//! Result schemas for GLM product analysis.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlmFamily {
    Logistic,
    Poisson,
    NegativeBinomial,
    Gamma,
}

impl GlmFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Logistic => "logistic",
            Self::Poisson => "poisson",
            Self::NegativeBinomial => "negative_binomial",
            Self::Gamma => "gamma",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeType {
    Binary,
    Count,
    PositiveContinuous,
}

impl OutcomeType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Binary => "binary",
            Self::Count => "count",
            Self::PositiveContinuous => "positive_continuous",
        }
    }

    pub fn from_str_loose(s: &str) -> Self {
        match s {
            "binary" => Self::Binary,
            "positive_continuous" => Self::PositiveContinuous,
            _ => Self::Count,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoefficientSummary {
    pub name: String,
    pub estimate: f64,
    pub std_error: f64,
    pub z_or_t: f64,
    pub p_value: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub irr: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub name: String,
    pub outcome: String,
    pub outcome_type: OutcomeType,
    pub predictors: Vec<String>,
    pub family: Option<GlmFamily>,
    pub category_col: String,
    pub min_positive: f64,
}

impl ModelSpec {
    pub fn new(
        name: impl Into<String>,
        outcome: impl Into<String>,
        outcome_type: OutcomeType,
        predictors: Vec<String>,
        family: Option<GlmFamily>,
    ) -> Self {
        Self {
            name: name.into(),
            outcome: outcome.into(),
            outcome_type,
            predictors,
            family,
            category_col: "pred_top_category".into(),
            min_positive: 1e-6,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlmModelResult {
    pub name: String,
    pub family: String,
    pub outcome: String,
    pub outcome_type: String,
    pub predictors: Vec<String>,
    pub n_obs: usize,
    pub coefficients: Vec<CoefficientSummary>,
    pub aic: f64,
    pub bic: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pseudo_r2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deviance: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dispersion: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overdispersed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alternate_family: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alternate_aic: Option<f64>,
    pub interpretation: String,
    pub business_meaning: String,
    pub caveats: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricSummary {
    pub mean: f64,
    pub std: f64,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelValidationResult {
    pub name: String,
    pub family: String,
    pub outcome: String,
    pub outcome_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_rate: Option<f64>,
    pub chronological_test: HashMap<String, f64>,
    pub cross_validation: HashMap<String, MetricSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub poisson_vs_nb_oos: Option<HashMap<String, serde_json::Value>>,
    pub calibration_deciles: Vec<HashMap<String, f64>>,
    pub lift: HashMap<String, f64>,
    pub coefficient_stability: Vec<serde_json::Value>,
    pub segment_holdouts: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlmValidationReport {
    pub corpus: String,
    pub prediction_window: String,
    pub outcome_window: String,
    pub window_days: u32,
    pub leakage_controls: Vec<String>,
    pub split_counts: HashMap<String, usize>,
    pub base_rates: HashMap<String, f64>,
    pub models: Vec<ModelValidationResult>,
    pub product_interpretation: String,
    pub disclaimer: String,
    pub baseline_results: HashMap<String, serde_json::Value>,
    pub best_baseline_by_outcome: HashMap<String, String>,
    pub glm_vs_baseline_summary: HashMap<String, serde_json::Value>,
    pub product_usefulness_status: HashMap<String, String>,
    pub product_decision_summary: HashMap<String, HashMap<String, String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlmProductReport {
    pub corpus: String,
    pub cohort_window_days: u32,
    pub n_visitors: usize,
    pub outcome_summary: HashMap<String, HashMap<String, serde_json::Value>>,
    pub models: Vec<GlmModelResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlmProductResult {
    pub run_id: String,
    pub config_snapshot: serde_json::Value,
    pub data_summary: HashMap<String, serde_json::Value>,
    pub cohort_summary: HashMap<String, serde_json::Value>,
    pub model_summaries: Vec<GlmModelResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validation_metrics: Option<GlmValidationReport>,
    pub coefficient_tables: Vec<GlmModelResult>,
    pub warnings: Vec<String>,
    pub output_paths: HashMap<String, String>,
    pub disclaimer: String,
}

impl Default for GlmProductResult {
    fn default() -> Self {
        Self {
            run_id: String::new(),
            config_snapshot: serde_json::json!({}),
            data_summary: HashMap::new(),
            cohort_summary: HashMap::new(),
            model_summaries: Vec::new(),
            validation_metrics: None,
            coefficient_tables: Vec::new(),
            warnings: Vec::new(),
            output_paths: HashMap::new(),
            disclaimer: DISCLAIMER.into(),
        }
    }
}

pub const DISCLAIMER: &str = "This is predictive and associational analysis. It does not prove causality. Product action should come from a controlled test or a clean holdout.";
