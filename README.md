# GLM Product Analysis

Predictive GLMs for e-commerce product telemetry: leakage-safe cohorts, model family selection by outcome shape, chronological validation, baseline challenge, and product usefulness gates.

**Core idea:** a product model earns trust only when it beats the simplest useful product rule on future behavior.

## Quick start (sample data)

```bash
pip install -e ".[dev]"
glm-product run --config configs/sample_glm.yaml
```

Uses `sample/events.csv` only — no full corpus required.

## Full Retailrocket corpus

See [data/README.md](data/README.md). Set `data/retailrocket.path` or `GLM_DATA_PATH`, then:

```bash
glm-product run --config configs/archive_glm.yaml
glm-product validate --config configs/archive_glm.yaml
```

## Articles

- [glm-product-trust.md](docs/glm-product-trust.md) — worked example article
- [glm-product-decisions.md](docs/glm-product-decisions.md) — method reference

## Tests

```bash
pytest -q
```

Archive integration tests skip automatically when no corpus pointer is configured.
