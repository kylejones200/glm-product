# GLM Product Analysis

Predictive GLMs for e-commerce product telemetry: leakage-safe cohorts, model family selection by outcome shape, chronological validation, baseline challenge, and product usefulness gates.

**Core idea:** a product model earns trust only when it beats the simplest useful product rule on future behavior.

## Implementations

| Stack | Location | Quick start |
|---|---|---|
| **Rust (native)** | [`rust/`](rust/) | `cd rust && cargo run --release -- run --config ../configs/sample_glm.yaml` |
| Python | `src/glm_product/` | `pip install -e ".[dev]" && glm-product run --config configs/sample_glm.yaml` |

Both share the same YAML configs and `sample/events.csv`. See [rust/README.md](rust/README.md) for the native CLI.

## Quick start (sample data)

```bash
# Rust
cd rust && cargo run --release -- run --config ../configs/sample_glm.yaml

# Python
pip install -e ".[dev]"
glm-product run --config configs/sample_glm.yaml
```

Uses `sample/events.csv` only — no full corpus required.

## Native cohort builder (Rust)

Full-corpus runs use a PyO3 extension for leakage-safe cohort construction:

```bash
# requires Rust + maturin; builds against Python 3.11
PYO3_PYTHON=/opt/homebrew/opt/python@3.11/bin/python3.11 \
  maturin build --release \
  --manifest-path native/glm_product_cohort/Cargo.toml \
  --interpreter /opt/homebrew/opt/python@3.11/bin/python3.11
pip install native/glm_product_cohort/target/wheels/glm_product_cohort-*.whl
```

Without the extension, the Python cohort path still works (slow on large corpora).

## Full Retailrocket corpus

See [data/README.md](data/README.md). Set `data/retailrocket.path` or `GLM_DATA_PATH`, then:

```bash
glm-product run --config configs/archive_glm.yaml
glm-product validate --config configs/archive_glm.yaml
```

Full-corpus artifacts from the frozen run live under `outputs/runs/full_corpus_20260714/`.

## Articles

- [glm-product-trust.md](docs/glm-product-trust.md) — worked example article
- [glm-product-decisions.md](docs/glm-product-decisions.md) — method reference

## Tests

```bash
# Python
pytest -q

# Rust
cd rust && cargo test
```

Archive integration tests skip automatically when no corpus pointer is configured.
