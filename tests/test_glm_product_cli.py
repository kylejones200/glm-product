"""Tests for GLM product CLI."""

from pathlib import Path

from glm_product.cli import main as glm_main


def test_cli_run_with_fixture_config(tmp_path):
    config_path = Path("tests/fixtures/glm_product/config.yaml")
    config = config_path.read_text()
    config = config.replace("directory: outputs/glm_product", f"directory: {tmp_path / 'out'}")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(config)
    code = glm_main(["run", "--config", str(cfg)])
    assert code == 0
