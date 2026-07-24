//! Configuration for GLM product analysis.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config {0}: {1}")]
    Io(PathBuf, #[source] std::io::Error),
    #[error("invalid YAML in {0}: {1}")]
    Yaml(PathBuf, #[source] serde_yaml::Error),
    #[error("{0}")]
    Message(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictionWindowType {
    FirstDay,
    FirstSession,
    FirstNEvents,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValidationMode {
    Full,
    FitOnly,
    ValidateOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlmFamilyName {
    Logistic,
    Poisson,
    NegativeBinomial,
    Gamma,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InputConfig {
    pub events_path: String,
    #[serde(default)]
    pub max_rows: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColumnConfig {
    #[serde(default = "default_visitor_id")]
    pub visitor_id: String,
    #[serde(default = "default_event_time")]
    pub event_time: String,
    #[serde(default = "default_event_type")]
    pub event_type: String,
    #[serde(default = "default_item_id")]
    pub item_id: String,
    #[serde(default = "default_category_id")]
    pub category_id: String,
}

fn default_visitor_id() -> String {
    "visitorid".into()
}
fn default_event_time() -> String {
    "timestamp".into()
}
fn default_event_type() -> String {
    "event".into()
}
fn default_item_id() -> String {
    "itemid".into()
}
fn default_category_id() -> String {
    "categoryid".into()
}

impl Default for ColumnConfig {
    fn default() -> Self {
        Self {
            visitor_id: default_visitor_id(),
            event_time: default_event_time(),
            event_type: default_event_type(),
            item_id: default_item_id(),
            category_id: default_category_id(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictionWindowConfig {
    #[serde(default = "default_pred_type")]
    pub r#type: PredictionWindowType,
    #[serde(default = "default_n_events")]
    pub n_events: usize,
}

fn default_pred_type() -> PredictionWindowType {
    PredictionWindowType::FirstDay
}
fn default_n_events() -> usize {
    5
}

impl Default for PredictionWindowConfig {
    fn default() -> Self {
        Self {
            r#type: default_pred_type(),
            n_events: default_n_events(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutcomeWindowConfig {
    #[serde(default = "default_window_days")]
    pub days: u32,
}

fn default_window_days() -> u32 {
    30
}

impl Default for OutcomeWindowConfig {
    fn default() -> Self {
        Self {
            days: default_window_days(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct WindowsConfig {
    #[serde(default)]
    pub prediction_window: PredictionWindowConfig,
    #[serde(default)]
    pub outcome_window: OutcomeWindowConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntryConfig {
    pub outcome: String,
    #[serde(default)]
    pub family: Option<GlmFamilyName>,
    #[serde(default)]
    pub predictors: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChronologicalSplitConfig {
    #[serde(default = "default_train_pct")]
    pub train_pct: f64,
    #[serde(default = "default_val_pct")]
    pub validation_pct: f64,
    #[serde(default = "default_test_pct")]
    pub test_pct: f64,
}

fn default_train_pct() -> f64 {
    0.60
}
fn default_val_pct() -> f64 {
    0.20
}
fn default_test_pct() -> f64 {
    0.20
}

impl Default for ChronologicalSplitConfig {
    fn default() -> Self {
        Self {
            train_pct: default_train_pct(),
            validation_pct: default_val_pct(),
            test_pct: default_test_pct(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossValidationConfig {
    #[serde(default = "default_folds")]
    pub folds: usize,
    #[serde(default = "default_true")]
    pub stratify_binary: bool,
}

fn default_folds() -> usize {
    20
}
fn default_true() -> bool {
    true
}

impl Default for CrossValidationConfig {
    fn default() -> Self {
        Self {
            folds: default_folds(),
            stratify_binary: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentHoldoutConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_top_categories")]
    pub top_categories: usize,
}

fn default_top_categories() -> usize {
    10
}

impl Default for SegmentHoldoutConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            top_categories: default_top_categories(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationConfig {
    #[serde(default = "default_validation_mode")]
    pub mode: ValidationMode,
    #[serde(default)]
    pub chronological_split: ChronologicalSplitConfig,
    #[serde(default)]
    pub cross_validation: CrossValidationConfig,
    #[serde(default)]
    pub segment_holdout: SegmentHoldoutConfig,
    #[serde(default = "default_seed")]
    pub random_seed: u64,
}

fn default_validation_mode() -> ValidationMode {
    ValidationMode::Full
}
fn default_seed() -> u64 {
    7
}

impl Default for ValidationConfig {
    fn default() -> Self {
        Self {
            mode: default_validation_mode(),
            chronological_split: ChronologicalSplitConfig::default(),
            cross_validation: CrossValidationConfig::default(),
            segment_holdout: SegmentHoldoutConfig::default(),
            random_seed: default_seed(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutputConfig {
    #[serde(default = "default_output_dir")]
    pub directory: String,
    #[serde(default = "default_true")]
    pub write_json: bool,
    #[serde(default = "default_true")]
    pub write_markdown: bool,
    #[serde(default = "default_true")]
    pub write_csv: bool,
    #[serde(default = "default_report_format")]
    pub report_format: String,
    #[serde(default = "default_true")]
    pub legacy_outputs: bool,
}

fn default_output_dir() -> String {
    "outputs/glm_product".into()
}
fn default_report_format() -> String {
    "markdown".into()
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            directory: default_output_dir(),
            write_json: true,
            write_markdown: true,
            write_csv: true,
            report_format: default_report_format(),
            legacy_outputs: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlmProductConfig {
    #[serde(default = "default_analysis_name")]
    pub analysis_name: String,
    pub input: InputConfig,
    #[serde(default)]
    pub columns: ColumnConfig,
    #[serde(default)]
    pub windows: WindowsConfig,
    pub models: HashMap<String, ModelEntryConfig>,
    #[serde(default)]
    pub validation: ValidationConfig,
    #[serde(default)]
    pub output: OutputConfig,
    #[serde(default = "default_category_top_k")]
    pub category_top_k: usize,
    #[serde(default = "default_min_events")]
    pub min_events: usize,
}

fn default_analysis_name() -> String {
    "archive_glm".into()
}
fn default_category_top_k() -> usize {
    8
}
fn default_min_events() -> usize {
    1
}

impl GlmProductConfig {
    pub fn resolved_events_path(&self) -> Result<PathBuf, ConfigError> {
        let events_path = &self.input.events_path;
        if let Some(rest) = events_path.strip_prefix("retailrocket/") {
            let corpus = retailrocket_corpus_path().ok_or_else(|| {
                ConfigError::Message(
                    "Retailrocket corpus not configured. See data/README.md.".into(),
                )
            })?;
            return Ok(corpus.join(rest));
        }
        Ok(resolve_path(events_path))
    }

    pub fn events_corpus_dir(&self) -> Result<PathBuf, ConfigError> {
        let path = self.resolved_events_path()?;
        if path.file_name().and_then(|n| n.to_str()) == Some("events.csv") {
            Ok(path.parent().unwrap_or(Path::new(".")).to_path_buf())
        } else {
            Ok(path)
        }
    }

    pub fn model_dump_resolved(&self) -> Result<serde_json::Value, ConfigError> {
        let mut value = serde_json::to_value(self)
            .map_err(|e| ConfigError::Message(format!("serialize config: {e}")))?;
        if let Some(obj) = value.as_object_mut() {
            if let Some(input) = obj.get_mut("input").and_then(|v| v.as_object_mut()) {
                input.insert(
                    "events_path".into(),
                    serde_json::Value::String(
                        self.resolved_events_path()?.display().to_string(),
                    ),
                );
            }
            if let Some(output) = obj.get_mut("output").and_then(|v| v.as_object_mut()) {
                output.insert(
                    "directory".into(),
                    serde_json::Value::String(
                        resolve_path(&self.output.directory).display().to_string(),
                    ),
                );
            }
        }
        Ok(value)
    }
}

pub fn project_root() -> PathBuf {
    // Prefer walking up from CWD to find configs/ or sample/.
    let mut dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    for _ in 0..6 {
        if dir.join("configs").exists() || dir.join("sample").exists() {
            return dir;
        }
        if dir.join("rust").exists() && dir.join("pyproject.toml").exists() {
            return dir;
        }
        if !dir.pop() {
            break;
        }
    }
    // Fall back: crate is at <root>/rust → parent is project root.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn resolve_path(path: &str) -> PathBuf {
    let p = PathBuf::from(path);
    if p.is_absolute() {
        return p;
    }
    let root = project_root();
    root.join(path)
}

pub fn retailrocket_corpus_path() -> Option<PathBuf> {
    if let Ok(env) = std::env::var("GLM_DATA_PATH") {
        let p = PathBuf::from(env);
        if p.exists() {
            return Some(p);
        }
    }
    let root = project_root();
    let pointer = root.join("data/retailrocket.path");
    if let Ok(contents) = std::fs::read_to_string(&pointer) {
        let trimmed = contents.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.exists() {
                return Some(p);
            }
        }
    }
    let symlink = root.join("data/retailrocket");
    if symlink.exists() {
        return Some(symlink);
    }
    None
}

pub fn load_config(path: impl AsRef<Path>) -> Result<GlmProductConfig, ConfigError> {
    let path = path.as_ref();
    let resolved = if path.is_absolute() {
        path.to_path_buf()
    } else {
        // Config file path is relative to the caller's CWD (CLI convention).
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    let text = std::fs::read_to_string(&resolved)
        .map_err(|e| ConfigError::Io(resolved.clone(), e))?;
    let mut config: GlmProductConfig =
        serde_yaml::from_str(&text).map_err(|e| ConfigError::Yaml(resolved, e))?;
    let total = config.validation.chronological_split.train_pct
        + config.validation.chronological_split.validation_pct
        + config.validation.chronological_split.test_pct;
    if (total - 1.0).abs() > 1e-6 {
        return Err(ConfigError::Message(
            "train_pct + validation_pct + test_pct must equal 1.0".into(),
        ));
    }
    // Normalize output directory to resolved path string for dumps.
    config.output.directory = resolve_path(&config.output.directory)
        .display()
        .to_string();
    Ok(config)
}

/// Default predictors keyed by outcome column.
pub fn default_predictors(outcome: &str) -> &'static [&'static str] {
    match outcome {
        "converted_future" => &[
            "pred_return_visitor",
            "pred_log_items",
            "pred_after_hours_pct",
            "pred_weekend_pct",
        ],
        "activated_future" => &[
            "pred_log_views",
            "pred_multi_category",
            "pred_log_items",
            "pred_after_hours_pct",
            "pred_weekend_pct",
        ],
        "future_sessions" => &[
            "pred_multi_category",
            "pred_log_items",
            "pred_after_hours_pct",
            "pred_weekend_pct",
        ],
        "future_category_switches" => &[
            "pred_log_views",
            "pred_log_items",
            "pred_after_hours_pct",
        ],
        "future_mean_return_gap_hrs" => &[
            "pred_return_visitor",
            "pred_log_category_switches",
            "pred_multi_category",
            "pred_after_hours_pct",
        ],
        _ => &[],
    }
}

pub fn outcome_type(outcome: &str) -> &'static str {
    match outcome {
        "converted_future" | "activated_future" => "binary",
        "future_sessions" | "future_category_switches" => "count",
        "future_mean_return_gap_hrs" => "positive_continuous",
        _ => "count",
    }
}

pub fn model_display_name(key: &str) -> String {
    match key {
        "conversion" => "Purchase conversion (future)".into(),
        "activation" => "Cart activation (future)".into(),
        "sessions" => "Future session volume".into(),
        "category_switches" => "Future category switching".into(),
        "return_gap" => "Future return gap".into(),
        _ => key.replace('_', " "),
    }
}
