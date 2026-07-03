"""GLM product API handler functions (no FastAPI imports)."""

from __future__ import annotations

from typing import Any

from glm_product.config import GlmProductConfig, load_glm_product_config
from glm_product.service import run_glm_product_analysis
from glm_product.runtime.errors import RunNotFoundError
from glm_product.runtime.results import load_run_results


def api_run(*, config_path: str | None = None, config_payload: dict[str, Any] | None = None, run_id: str | None = None) -> dict[str, Any]:
    config = _resolve_config(config_path, config_payload)
    result = run_glm_product_analysis(config, run_id=run_id)
    return result.to_dict()


def api_validate(*, config_path: str | None = None, config_payload: dict[str, Any] | None = None, run_id: str | None = None) -> dict[str, Any]:
    config = _resolve_config(config_path, config_payload)
    config = config.model_copy(update={"validation": config.validation.model_copy(update={"mode": "validate_only"})})
    result = run_glm_product_analysis(config, run_id=run_id)
    return result.to_dict()


def api_get_results(run_id: str, *, output_directory: str) -> dict[str, Any]:
    try:
        return load_run_results(output_directory, run_id)
    except RunNotFoundError as exc:
        raise exc


def api_get_report_path(run_id: str, *, output_directory: str) -> str:
    payload = api_get_results(run_id, output_directory=output_directory)
    return str(payload["output_paths"]["report"])


def _resolve_config(config_path: str | None, config_payload: dict[str, Any] | None) -> GlmProductConfig:
    if config_payload is not None:
        return GlmProductConfig.model_validate(config_payload)
    if config_path is not None:
        return load_glm_product_config(config_path)
    raise ValueError("Provide config_path or config payload")
