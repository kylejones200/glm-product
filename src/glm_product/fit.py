"""Backward-compatible statistical fit exports."""

from __future__ import annotations

import pandas as pd

from glm_product.config import load_glm_product_config
from glm_product.models import (
    _design_matrix,
    _fit_glm,
    fit_count_model,
    fit_gamma,
    fit_glm_suite,
    fit_logistic,
    fit_model_spec,
    specs_from_config,
)
from glm_product.schema import GLMModelResult
from glm_product.runtime.paths import project_root


def fit_archive_glm_suite(cohort: pd.DataFrame, *, early_days: float = 1.0) -> list[GLMModelResult]:
    _ = early_days
    config = load_glm_product_config(project_root() / "configs/archive_glm.yaml")
    return fit_glm_suite(cohort, specs_from_config(config), category_top_k=config.category_top_k)
