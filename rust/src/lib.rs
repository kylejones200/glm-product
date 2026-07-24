//! Native Rust GLM product telemetry analysis.
//!
//! Leakage-safe cohorts, model family selection by outcome shape,
//! chronological validation, baseline challenge, and product usefulness gates.

pub mod baselines;
pub mod cohort;
pub mod config;
pub mod decisions;
pub mod events;
pub mod features;
pub mod glm;
pub mod metrics;
pub mod models;
pub mod report;
pub mod schema;
pub mod service;
pub mod validation;

pub use config::{load_config, GlmProductConfig};
pub use schema::GlmProductResult;
pub use service::{run_analysis, run_from_config_path};
