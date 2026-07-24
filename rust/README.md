# GLM Product Analysis (Rust)

Native Rust port of the GLM product telemetry pipeline: leakage-safe cohorts, model family selection by outcome shape, chronological validation, baseline challenge, and product usefulness gates.

**Core idea:** a product model earns trust only when it beats the simplest useful product rule on future behavior.

## Requirements

- Rust 1.75+ (`rustc` / `cargo`)

## Quick start (sample data)

From this `rust/` directory:

```bash
cargo run --release -- run --config ../configs/sample_glm.yaml
```

Or from the repo root after `cargo build --release -p glm-product` with the binary on your `PATH`:

```bash
./rust/target/release/glm-product run --config configs/sample_glm.yaml
```

Uses `sample/events.csv` only — no full corpus required.

## Commands

```bash
glm-product run --config configs/sample_glm.yaml
glm-product validate --config configs/sample_glm.yaml
glm-product report --config configs/sample_glm.yaml --run-id <id>
```

## What is native here

- Streaming event ingest: CSV is partitioned into visitor-hash disk shards (compact binary), so the full event corpus is never held in RAM
- Per-shard enrichment, sessionization, and leakage-safe cohort construction
- GLM fitting via IRLS (logistic, Poisson, negative binomial, Gamma) using `nalgebra`
- Chronological validation, cross-validation, baselines, and product-usefulness gates
- YAML config compatible with the Python `configs/*.yaml` files

## Full Retailrocket corpus

Same as the Python package: set `data/retailrocket.path` or `GLM_DATA_PATH`, then use `configs/archive_glm.yaml`.

## Layout

```
rust/
  src/
    main.rs          CLI
    lib.rs
    config.rs        YAML config
    events.rs        load + enrich
    cohort.rs        leakage-safe panels
    features.rs
    glm/             IRLS + families + design matrix
    models.rs        suite fitting
    validation.rs
    baselines.rs
    metrics.rs
    decisions.rs
    report.rs
    service.rs
```
