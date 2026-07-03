"""Backward-compatible model spec exports."""

from __future__ import annotations

from glm_product.config import load_glm_product_config
from glm_product.models import specs_from_config
from glm_product.schema import ModelSpec
from glm_product.runtime.paths import project_root


def _load_default_specs() -> tuple[ModelSpec, ...]:
    config_path = project_root() / "configs/archive_glm.yaml"
    if config_path.exists():
        return specs_from_config(load_glm_product_config(config_path))
    from glm_product.schema import ModelSpec as MS

    return (
        MS(
            name="Purchase conversion (future)",
            outcome="converted_future",
            outcome_type="binary",
            family="logistic",
            predictors=(
                "pred_return_visitor",
                "pred_log_items",
                "pred_after_hours_pct",
                "pred_weekend_pct",
            ),
        ),
    )


PREDICTIVE_MODEL_SPECS = _load_default_specs()

__all__ = ["ModelSpec", "PREDICTIVE_MODEL_SPECS"]
