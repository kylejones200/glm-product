//! CLI entry point for glm-product.

use clap::{Parser, Subcommand};
use glm_product::config::load_config;
use glm_product::service::{run_analysis, run_from_config_path};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Parser)]
#[command(name = "glm-product", about = "Native Rust GLM product analysis")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Fit GLMs and optionally run validation
    Run {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        run_id: Option<String>,
    },
    /// Validation-only pass
    Validate {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        run_id: Option<String>,
    },
    /// Write or reprint a run report
    Report {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        run_id: Option<String>,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Commands::Run { config, run_id } => {
            let result = match run_from_config_path(&config, run_id.as_deref()) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            println!("{}", serde_json::to_string_pretty(&result).unwrap());
            Ok(())
        }
        Commands::Validate { config, run_id } => {
            let mut cfg = match load_config(&config) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            cfg.validation.mode = glm_product::config::ValidationMode::ValidateOnly;
            let result = match run_analysis(&cfg, run_id.as_deref()) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let metrics = result
                .validation_metrics
                .map(|m| serde_json::to_value(m).unwrap_or_default())
                .unwrap_or_else(|| serde_json::json!({}));
            println!("{}", serde_json::to_string_pretty(&metrics).unwrap());
            Ok(())
        }
        Commands::Report { config, run_id } => {
            let cfg = match load_config(&config) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Some(id) = run_id {
                let path = PathBuf::from(&cfg.output.directory).join(&id).join("results.json");
                match std::fs::read_to_string(&path) {
                    Ok(payload) => {
                        println!("{payload}");
                        Ok(())
                    }
                    Err(e) => {
                        eprintln!("error reading {}: {e}", path.display());
                        Err(())
                    }
                }
            } else {
                let result = match run_analysis(&cfg, None) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                let report = result
                    .output_paths
                    .get("report")
                    .cloned()
                    .unwrap_or_default();
                println!("{report}");
                Ok(())
            }
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(()) => ExitCode::FAILURE,
    }
}
