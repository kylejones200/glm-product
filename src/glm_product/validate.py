"""Backward-compatible validation exports."""

from glm_product.validation import *  # noqa: F403
from glm_product.validation import run_glm_validation as _run_glm_validation
from glm_product.specs import PREDICTIVE_MODEL_SPECS


def run_glm_validation(
    cohort,
    *,
    corpus: str,
    prediction_mode="first_day",
    window_days=30,
    first_n_events=5,
    n_folds=20,
):
    return _run_glm_validation(
        cohort,
        PREDICTIVE_MODEL_SPECS,
        corpus=corpus,
        prediction_mode=prediction_mode,
        window_days=window_days,
        first_n_events=first_n_events,
        n_folds=n_folds,
    )
