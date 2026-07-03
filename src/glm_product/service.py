"""GLM product analysis orchestration service."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from glm_product.config import GlmProductConfig, load_glm_product_config
from glm_product.dataset import build_cohort_from_config, verify_no_leakage
from glm_product.features import enrich_predictor_features, summarize_outcomes
from glm_product.models import fit_glm_suite, specs_from_config
from glm_product.report import write_run_artifacts
from glm_product.schema import GLMProductReport, GlmProductResult
from glm_product.validation import run_glm_validation
from glm_product.runtime.paths import project_root, resolve_path
from glm_product.runtime.registry import register
from glm_product.runtime.results import create_run_id, run_directory, write_json


def _legacy_outputs(config: GlmProductConfig, fit_report, validation_report, run_id: str) -> None:
    if not config.output.legacy_outputs:
        return
    root = project_root()
    outputs = root / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    from glm_product.report import render_report, render_validation_report

    write_json(outputs / "archive_glm_results.json", fit_report.to_dict())
    (outputs / "archive_glm_report.md").write_text(render_report(fit_report), encoding="utf-8")
    if validation_report is not None:
        write_json(outputs / "archive_glm_validation_results.json", validation_report.to_dict())
        (outputs / "archive_glm_validation_report.md").write_text(
            render_validation_report(validation_report),
            encoding="utf-8",
        )


def run_glm_product_analysis(config: GlmProductConfig, *, run_id: str | None = None) -> GlmProductResult:
    run_id = run_id or create_run_id()
    warnings: list[str] = []
    specs = specs_from_config(config)

    cohort = build_cohort_from_config(config)
    if cohort.empty:
        warnings.append("Cohort is empty after filtering.")

    leakage = verify_no_leakage(cohort)
    if leakage.get("leakage_violations", 0):
        warnings.append(f"Leakage violations detected: {leakage['leakage_violations']}")

    outcome_summary = summarize_outcomes(cohort)
    fit_models = fit_glm_suite(cohort, specs, category_top_k=config.category_top_k)
    fit_report = GLMProductReport(
        corpus=str(config.resolved_events_path()),
        cohort_window_days=config.windows.outcome_window.days,
        n_visitors=len(cohort),
        outcome_summary=outcome_summary,
        models=fit_models,
    )

    validation_report = None
    if config.validation.mode in {"full", "validate_only"}:
        validation_report = run_glm_validation(
            enrich_predictor_features(cohort),
            specs,
            corpus=str(config.resolved_events_path()),
            prediction_mode=config.windows.prediction_window.type,
            window_days=config.windows.outcome_window.days,
            first_n_events=config.windows.prediction_window.n_events,
            n_folds=config.validation.cross_validation.folds,
            train_frac=config.validation.chronological_split.train_pct,
            val_frac=config.validation.chronological_split.validation_pct,
            top_categories=config.validation.segment_holdout.top_categories,
        )

    coefficient_tables = [model.to_dict() for model in fit_models]
    run_dir = run_directory(config.output.directory, run_id)
    output_paths = write_run_artifacts(
        run_dir,
        GlmProductResult(
            run_id=run_id,
            config_snapshot=config.model_dump_resolved(),
            data_summary={"events_path": str(config.resolved_events_path()), "max_rows": config.input.max_rows},
            cohort_summary={"n_visitors": len(cohort), "leakage": leakage, "outcome_summary": outcome_summary},
            model_summaries=[m.to_dict() for m in fit_models],
            validation_metrics=validation_report.to_dict() if validation_report else None,
            coefficient_tables=coefficient_tables,
            warnings=warnings,
            output_paths={},
        ),
        fit_report=fit_report,
        validation_report=validation_report,
        cohort=cohort,
        config_resolved=config.model_dump_resolved(),
    )

    result = GlmProductResult(
        run_id=run_id,
        config_snapshot=config.model_dump_resolved(),
        data_summary={"events_path": str(config.resolved_events_path()), "max_rows": config.input.max_rows},
        cohort_summary={"n_visitors": len(cohort), "leakage": leakage, "outcome_summary": outcome_summary},
        model_summaries=[m.to_dict() for m in fit_models],
        validation_metrics=validation_report.to_dict() if validation_report else None,
        coefficient_tables=coefficient_tables,
        warnings=warnings,
        output_paths=output_paths,
    )
    write_json(run_dir / "results.json", result.to_dict())
    _legacy_outputs(config, fit_report, validation_report, run_id)
    return result


def run_glm_product_from_config_path(path: str | Path, *, run_id: str | None = None) -> GlmProductResult:
    return run_glm_product_analysis(load_glm_product_config(path), run_id=run_id)


register("glm_product", run_glm_product_analysis)
