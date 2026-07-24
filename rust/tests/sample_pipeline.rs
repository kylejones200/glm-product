use glm_product::config::load_config;
use glm_product::service::run_analysis;

#[test]
fn sample_config_runs_end_to_end() {
    let config_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../configs/sample_glm.yaml");
    let mut config = load_config(config_path).expect("load sample config");
    // Keep the unit test fast: fit + light validation.
    config.validation.cross_validation.folds = 2;
    config.validation.segment_holdout.enabled = false;
    config.output.directory = format!(
        "{}/../outputs/rust_test",
        env!("CARGO_MANIFEST_DIR")
    );

    let result = run_analysis(&config, Some("test_sample")).expect("run analysis");
    assert_eq!(result.cohort_summary["n_visitors"], 10);
    assert_eq!(result.model_summaries.len(), 5);
    assert!(result.output_paths.contains_key("report"));
}
