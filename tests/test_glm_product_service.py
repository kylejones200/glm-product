"""Tests for GLM product service."""

from pathlib import Path

import pytest

from glm_product.config import load_glm_product_config
from glm_product.service import run_glm_product_analysis


@pytest.fixture
def fixture_config(tmp_path):
    config = load_glm_product_config(Path("tests/fixtures/glm_product/config.yaml"))
    return config.model_copy(
        update={
            "output": config.output.model_copy(
                update={"directory": str(tmp_path / "glm_product"), "legacy_outputs": False}
            ),
            "validation": config.validation.model_copy(
                update={
                    "cross_validation": config.validation.cross_validation.model_copy(update={"folds": 3}),
                    "segment_holdout": config.validation.segment_holdout.model_copy(update={"enabled": False}),
                }
            ),
        }
    )


def test_service_run_produces_artifacts(fixture_config):
    result = run_glm_product_analysis(fixture_config)
    assert result.run_id
    assert result.cohort_summary["n_visitors"] > 0
    assert len(result.model_summaries) == 5
    assert result.validation_metrics is not None
    report = Path(result.output_paths["report"])
    assert report.exists()
    assert Path(result.output_paths["results"]).exists()
    assert Path(result.output_paths["model_coefficients"]).exists()
    assert result.disclaimer.startswith("This is predictive")
