"""Tests for GLM product API handlers."""

from pathlib import Path

import pytest

from glm_product.api import api_run, api_validate


@pytest.fixture
def fixture_config_path(tmp_path):
    config_path = Path("tests/fixtures/glm_product/config.yaml")
    text = config_path.read_text()
    text = text.replace("directory: outputs/glm_product", f"directory: {tmp_path / 'out'}")
    text = text.replace("folds: 3", "folds: 2")
    cfg = tmp_path / "api_config.yaml"
    cfg.write_text(text)
    return cfg


def test_api_run_returns_json(fixture_config_path):
    payload = api_run(config_path=str(fixture_config_path))
    assert payload["run_id"]
    assert len(payload["model_summaries"]) == 5
    assert "validation_metrics" in payload


def test_api_validate_returns_json(fixture_config_path):
    payload = api_validate(config_path=str(fixture_config_path))
    assert payload["validation_metrics"] is not None
