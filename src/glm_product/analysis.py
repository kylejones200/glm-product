"""Backward-compatible analysis entrypoint."""

from __future__ import annotations

from pathlib import Path

from glm_product.config import InputConfig, load_glm_product_config
from glm_product.dataset import build_cohort_from_config
from glm_product.features import summarize_outcomes
from glm_product.models import fit_glm_suite, specs_from_config
from glm_product.schema import GLMProductReport
from glm_product.runtime.paths import project_root


def run_archive_glm_analysis(
    corpus_path: Path | str,
    *,
    window_days: int = 30,
    early_days: float = 1.0,
    max_rows: int | None = None,
    min_events: int = 1,
) -> GLMProductReport:
    _ = early_days
    corpus_path = Path(corpus_path)
    events_path = corpus_path / "events.csv" if (corpus_path / "events.csv").exists() else corpus_path
    base = load_glm_product_config(project_root() / "configs/archive_glm.yaml")
    config = base.model_copy(
        update={
            "input": InputConfig(events_path=str(events_path), max_rows=max_rows),
            "min_events": min_events,
            "windows": base.windows.model_copy(
                update={"outcome_window": base.windows.outcome_window.model_copy(update={"days": window_days})}
            ),
        }
    )
    cohort = build_cohort_from_config(config)
    specs = specs_from_config(config)
    models = fit_glm_suite(cohort, specs, category_top_k=config.category_top_k)
    return GLMProductReport(
        corpus=str(events_path),
        cohort_window_days=window_days,
        n_visitors=len(cohort),
        outcome_summary=summarize_outcomes(cohort),
        models=models,
    )
