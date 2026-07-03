"""Tests for GLM product configuration."""

from pathlib import Path

from glm_product.config import load_glm_product_config
from glm_product.models import specs_from_config


def test_load_fixture_config():
    config = load_glm_product_config(Path("tests/fixtures/glm_product/config.yaml"))
    assert config.analysis_name == "fixture_glm"
    assert config.windows.prediction_window.n_events == 2
    assert len(config.models) == 5


def test_specs_from_config():
    config = load_glm_product_config(Path("tests/fixtures/glm_product/config.yaml"))
    specs = specs_from_config(config)
    assert len(specs) == 5
    assert specs[0].outcome == "converted_future"
