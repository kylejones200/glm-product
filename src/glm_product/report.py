"""Report rendering and artifact writers for GLM product analysis."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from glm_product.schema import (
    GLMModelResult,
    GLMProductReport,
    GLMValidationReport,
    GlmProductResult,
    MetricSummary,
    ModelValidationResult,
)
from glm_product.runtime.results import write_json


def render_report(report: GLMProductReport) -> str:
    lines = [
        "# GLM Product Analysis — Retailrocket Archive",
        "",
        "Predictive GLMs: prediction-window features → future outcomes.",
        "",
        f"**Corpus:** `{report.corpus}`  ",
        f"**Cohort window:** first {report.cohort_window_days} days per visitor  ",
        f"**Visitors:** {report.n_visitors:,}",
        "",
        "## Outcome shapes",
        "",
        "| Outcome | Type | Mean | Var/Mean |",
        "|---|---|---:|---:|",
    ]
    for outcome, stats in report.outcome_summary.items():
        lines.append(
            f"| `{outcome}` | {stats['outcome_type']} | "
            f"{stats['mean']:.3f} | {stats['dispersion_ratio']:.2f} |"
        )
    lines.append("")
    for model in report.models:
        lines.append(_render_model_section(model))
    lines.extend(
        [
            "## Core lesson",
            "",
            "GLMs are useful for product development because product telemetry has structure.",
            "",
            "## Disclaimer",
            "",
            "This is predictive and associational analysis. It does not prove causality. "
            "Product action should come from a controlled test or a clean holdout.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_model_section(model: GLMModelResult) -> str:
    lines = [
        f"## {model.name}",
        "",
        f"**Family:** {model.family.replace('_', ' ')}  ",
        f"**Outcome:** `{model.outcome}` ({model.outcome_type})  ",
        f"**N:** {model.n_obs:,}",
        "",
        "### Coefficients",
        "",
        "| Predictor | Coef | OR/IRR | p-value |",
        "|---|---:|---:|---:|",
    ]
    for coef in model.coefficients:
        effect = f"{coef.irr:.3f}" if coef.irr is not None else "—"
        lines.append(f"| `{coef.name}` | {coef.estimate:+.4f} | {effect} | {coef.p_value:.4g} |")
    lines.append("")
    return "\n".join(lines)


def _fmt_metric(value: float) -> str:
    return "—" if value != value else f"{value:.4f}"


def render_validation_report(report: GLMValidationReport) -> str:
    lines = [
        "# GLM Product Validation — Retailrocket Archive",
        "",
        report.disclaimer,
        "",
        f"**Corpus:** `{report.corpus}`  ",
        f"**Prediction window:** {report.prediction_window}  ",
        f"**Outcome window:** {report.outcome_window}  ",
        "",
        "## Leakage controls",
        "",
    ]
    lines.extend(f"- {item}" for item in report.leakage_controls)
    lines.extend(
        [
            "",
            "## Split counts",
            "",
            f"- Train: {report.split_counts['train']:,}",
            f"- Validation: {report.split_counts['validation']:,}",
            f"- Test: {report.split_counts['test']:,}",
            "",
            "**Product question:** Given what the product knows early, can it predict what the visitor will do next?",
            "",
        ]
    )
    for model in report.models:
        lines.append(_render_validation_model(model))
    lines.append(_render_baseline_challenge(report))
    lines.append(_render_product_decision_summary(report))
    lines.extend(["## Product interpretation", "", report.product_interpretation, ""])
    return "\n".join(lines)


def _render_product_decision_summary(report: GLMValidationReport) -> str:
    lines = [
        "## Product Decision Summary",
        "",
        "Each outcome is judged against the simplest useful product rule on the chronological test split.",
        "Status reflects whether the GLM earns trust for product action — not whether coefficients look interesting.",
        "",
    ]
    if not report.product_decision_summary:
        lines.append("_No product decision summary available._")
        lines.append("")
        return "\n".join(lines)

    for outcome, decision in report.product_decision_summary.items():
        lines.extend(
            [
                f"### {decision.get('title', outcome)}",
                "",
                f"**Model status:** {decision.get('model_status', '—')}  ",
                f"**Best simple rule:** {decision.get('best_simple_rule', '—')}  ",
                f"**GLM improvement over that rule:** {decision.get('glm_improvement', '—')}",
                "",
                f"**Interpretation:** {decision.get('interpretation', '')}",
                "",
                f"**Recommended product action:** {decision.get('product_action', '')}",
                "",
                f"**What test would prove the action:** {decision.get('validation_test', '')}",
                "",
            ]
        )
    return "\n".join(lines)


def _render_baseline_challenge(report: GLMValidationReport) -> str:
    lines = [
        "## Baseline Challenge",
        "",
        "Simple product baselines are fit on the chronological train split and evaluated on the held-out test split.",
        "GLM comparisons use the same test fold only.",
        "",
    ]
    if not report.glm_vs_baseline_summary:
        lines.append("_No baseline challenge results available._")
        lines.append("")
        return "\n".join(lines)

    for outcome, summary in report.glm_vs_baseline_summary.items():
        best = summary.get("best_baseline", report.best_baseline_by_outcome.get(outcome, "—"))
        status = summary.get("product_usefulness_status", report.product_usefulness_status.get(summary.get("model_name", ""), "—"))
        lines.extend(
            [
                f"### `{outcome}`",
                "",
                f"**Best baseline:** `{best}`  ",
                f"**Product usefulness:** {status}",
                "",
                "| Metric | GLM | Best baseline | GLM wins |",
                "|---|---:|---:|:---:|",
            ]
        )
        glm_metrics = summary.get("glm", {})
        baseline_metrics = summary.get("best_baseline_metrics", {})
        wins = summary.get("glm_beats_baseline", {})
        for key in sorted(glm_metrics):
            glm_val = glm_metrics.get(key)
            base_val = baseline_metrics.get(key)
            win = wins.get(key)
            win_mark = "yes" if win is True else "no" if win is False else "—"
            lines.append(
                f"| `{key}` | {_fmt_metric(float(glm_val)) if glm_val is not None else '—'} | "
                f"{_fmt_metric(float(base_val)) if base_val is not None else '—'} | {win_mark} |"
            )
        if outcome in report.baseline_results:
            lines.extend(["", "**All baselines (test PR-AUC or mean deviance):**", ""])
            for baseline_name, metrics in report.baseline_results[outcome].items():
                if "pr_auc" in metrics:
                    lines.append(f"- `{baseline_name}`: PR-AUC={_fmt_metric(float(metrics['pr_auc']))}")
                elif "mean_deviance" in metrics:
                    lines.append(f"- `{baseline_name}`: deviance={_fmt_metric(float(metrics['mean_deviance']))}")
        lines.append("")
    return "\n".join(lines)


def _render_validation_model(model: ModelValidationResult) -> str:
    lines = [
        f"## {model.name}",
        "",
        f"**Family:** {model.family}  ",
        f"**Outcome:** `{model.outcome}`  ",
        "",
        "### Chronological test (final 20%)",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key, val in sorted(model.chronological_test.items()):
        if isinstance(val, float):
            lines.append(f"| `{key}` | {_fmt_metric(val)} |")
    if model.poisson_vs_nb_oos:
        p = model.poisson_vs_nb_oos
        lines.extend(
            [
                "",
                f"Poisson OOS deviance: {_fmt_metric(p['poisson_mean_deviance'])}",
                f"Negative binomial OOS deviance: {_fmt_metric(p['negative_binomial_mean_deviance'])}",
                f"Winner: {p['winner']}",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def render_combined_report(result: GlmProductResult, fit_report: GLMProductReport, validation: GLMValidationReport | None) -> str:
    parts = [render_report(fit_report)]
    if validation is not None:
        parts.append("\n---\n\n")
        parts.append(render_validation_report(validation))
    parts.append("\n## Final statement\n\n")
    parts.append(result.disclaimer)
    return "".join(parts)


def write_coefficient_csv(models: list[GLMModelResult], path: Path) -> None:
    rows = []
    for model in models:
        for coef in model.coefficients:
            rows.append(
                {
                    "model": model.name,
                    "outcome": model.outcome,
                    "family": model.family,
                    "predictor": coef.name,
                    "estimate": coef.estimate,
                    "std_error": coef.std_error,
                    "p_value": coef.p_value,
                    "irr": coef.irr,
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


def write_cohort_summary_csv(cohort: pd.DataFrame, path: Path) -> None:
    cohort.head(5000).to_csv(path, index=False)


def write_run_artifacts(
    run_dir: Path,
    result: GlmProductResult,
    *,
    fit_report: GLMProductReport,
    validation_report: GLMValidationReport | None,
    cohort: pd.DataFrame,
    config_resolved: dict,
) -> dict[str, str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "config_resolved": str(run_dir / "config_resolved.yaml"),
        "results": str(run_dir / "results.json"),
        "validation_results": str(run_dir / "validation_results.json"),
        "report": str(run_dir / "report.md"),
        "model_coefficients": str(run_dir / "model_coefficients.csv"),
        "cohort_summary": str(run_dir / "cohort_summary.csv"),
    }
    from glm_product.runtime.config_loader import save_yaml

    save_yaml(paths["config_resolved"], config_resolved)
    write_json(Path(paths["results"]), result.to_dict())
    if validation_report is not None:
        write_json(Path(paths["validation_results"]), validation_report.to_dict())
    Path(paths["report"]).write_text(
        render_combined_report(result, fit_report, validation_report),
        encoding="utf-8",
    )
    write_coefficient_csv(fit_report.models, Path(paths["model_coefficients"]))
    write_cohort_summary_csv(cohort, Path(paths["cohort_summary"]))
    return paths
