"""Out-of-sample validation for predictive GLM product models."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from glm_product.baselines import run_baseline_challenge, select_best_baseline
from glm_product.decisions import build_product_decision_summary
from glm_product.dataset import verify_no_leakage
from glm_product.features import (
    enrich_predictor_features,
    prediction_window_label,
    summarize_outcomes,
)
from glm_product.metrics import (
    decile_table,
    evaluate_binary,
    evaluate_regression,
    lift_at_k,
    mean_deviance,
    top_decile_capture_rate,
)
from glm_product.models import _design_matrix, _fit_glm
from glm_product.schema import (
    GLMValidationReport,
    MetricSummary,
    ModelSpec,
    ModelValidationResult,
    PredictionWindowMode,
)
from statsmodels.genmod.families import Binomial, Gamma, NegativeBinomial, Poisson
from statsmodels.genmod.families.links import Log as LogLink


@dataclass
class FittedGLM:
    spec: ModelSpec
    family_name: str
    result: Any
    x_columns: list[str]
    y_train: pd.Series


def _ensure_features(frame: pd.DataFrame) -> pd.DataFrame:
    if "pred_log_items" not in frame.columns:
        return enrich_predictor_features(frame)
    return frame


def _align_design(x: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    aligned = x.reindex(columns=columns, fill_value=0.0)
    return aligned.apply(pd.to_numeric, errors="coerce").fillna(0.0)


def _family_for(spec: ModelSpec, *, prefer: str | None = None):
    if spec.family == "logistic" or (spec.outcome_type == "binary"):
        return Binomial(), "logistic"
    if spec.family == "gamma" or spec.outcome_type == "positive_continuous":
        return Gamma(link=LogLink()), "gamma"
    if prefer == "negative_binomial":
        return NegativeBinomial(), "negative_binomial"
    return Poisson(), "poisson"


def _prepare_xy(
    frame: pd.DataFrame,
    spec: ModelSpec,
    *,
    fixed_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    frame = _ensure_features(frame)
    subset = frame.dropna(subset=[spec.outcome, *spec.predictors]).copy()
    if spec.outcome_type == "positive_continuous":
        subset = subset[subset[spec.outcome] > spec.min_positive]
        cap = float(subset[spec.outcome].quantile(0.99))
        if np.isfinite(cap):
            subset[spec.outcome] = subset[spec.outcome].clip(upper=cap)
    x, columns = _design_matrix(
        subset,
        spec.predictors,
        category_col=spec.category_col,
    )
    if fixed_columns is not None:
        x = _align_design(x, fixed_columns)
        columns = fixed_columns
    y = subset[spec.outcome]
    if spec.outcome_type == "binary":
        y = y.astype(int)
    elif spec.outcome_type == "count":
        y = y.astype(float).clip(lower=0.0)
    else:
        y = y.astype(float)
    return x, y, subset


def fit_spec(frame: pd.DataFrame, spec: ModelSpec, *, family_prefer: str | None = None) -> FittedGLM:
    x, y, _ = _prepare_xy(frame, spec)
    family, family_name = _family_for(spec, prefer=family_prefer)
    result, _ = _fit_glm(y, x, family, use_exp=True)
    return FittedGLM(spec=spec, family_name=family_name, result=result, x_columns=list(x.columns), y_train=y)


def _predict(fitted: FittedGLM, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x, y, _ = _prepare_xy(frame, fitted.spec, fixed_columns=fitted.x_columns)
    import statsmodels.api as sm

    design = sm.add_constant(x, has_constant="add")
    mu = np.asarray(fitted.result.predict(design))
    return mu, np.asarray(y, dtype=float)


def _mean_deviance(y: np.ndarray, mu: np.ndarray, family) -> float:
    return mean_deviance(y, mu, family)


def _dispersion_ratio(y: np.ndarray, mu: np.ndarray) -> float:
    resid = np.asarray(y, dtype=float) - np.asarray(mu, dtype=float)
    var = float(np.var(resid))
    mean = float(np.mean(np.asarray(y, dtype=float)))
    return var / mean if mean > 0 else 0.0


def evaluate_fitted(fitted: FittedGLM, frame: pd.DataFrame) -> dict[str, Any]:
    mu, y_arr = _predict(fitted, frame)
    family, _ = _family_for(fitted.spec)
    out: dict[str, Any] = {
        "mean_deviance": mean_deviance(y_arr, mu, family),
        **evaluate_regression(y_arr, mu),
        "calibration_deciles": decile_table(y_arr, mu),
        "dispersion_ratio": _dispersion_ratio(y_arr, mu),
    }
    if fitted.spec.outcome_type == "binary":
        prob = np.clip(mu, 1e-9, 1 - 1e-9)
        y_int = y_arr.astype(int)
        out.update(evaluate_binary(y_int, prob))
        out["lift_top_5pct"] = lift_at_k(y_int, prob, 0.05)
        out["lift_top_10pct"] = lift_at_k(y_int, prob, 0.10)
        out["lift_top_20pct"] = lift_at_k(y_int, prob, 0.20)
        out["top_decile_capture_rate"] = top_decile_capture_rate(y_int, prob)
    if fitted.spec.outcome_type == "count":
        # pseudo log-likelihood via family
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                ll = family.loglike_obs(y_arr, mu)
                out["log_likelihood"] = float(np.sum(ll) / max(len(y_arr), 1))
            except Exception:
                out["log_likelihood"] = float("nan")
    return out


def chronological_split(
    cohort: pd.DataFrame,
    *,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = cohort.sort_values("first_seen").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return (
        ordered.iloc[:train_end].copy(),
        ordered.iloc[train_end:val_end].copy(),
        ordered.iloc[val_end:].copy(),
    )


def _coef_signs(fitted: FittedGLM) -> dict[str, int]:
    signs: dict[str, int] = {}
    for name, val in fitted.result.params.items():
        if name == "const":
            continue
        signs[name] = 1 if float(val) >= 0 else -1
    return signs


def _metric_summary(values: list[float]) -> MetricSummary:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return MetricSummary(mean=float("nan"), std=float("nan"), values=[])
    return MetricSummary(mean=float(np.mean(arr)), std=float(np.std(arr)), values=[float(v) for v in arr])


def cross_validate_spec(
    frame: pd.DataFrame,
    spec: ModelSpec,
    *,
    n_folds: int = 20,
    random_state: int = 7,
) -> tuple[dict[str, MetricSummary], list[dict[str, int]], FittedGLM | None]:
    frame = _ensure_features(frame)
    x, y, subset = _prepare_xy(frame, spec)
    indices = np.arange(len(subset))
    metric_keys = (
        ["auc", "pr_auc", "log_loss", "brier", "lift_top_5pct", "lift_top_10pct", "lift_top_20pct"]
        if spec.outcome_type == "binary"
        else ["mean_deviance", "log_likelihood", "mae", "rmse", "dispersion_ratio"]
        if spec.outcome_type == "count"
        else ["mean_deviance", "mae", "rmse"]
    )
    fold_metrics: dict[str, list[float]] = {k: [] for k in metric_keys}
    fold_signs: list[dict[str, int]] = []
    full_fit: FittedGLM | None = None

    if spec.outcome_type == "binary":
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        split_iter = splitter.split(indices, y.astype(int))
    else:
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        split_iter = splitter.split(indices)

    visitor_ids = subset["visitorid"].values if "visitorid" in subset.columns else None

    for train_idx, val_idx in split_iter:
        if visitor_ids is not None:
            train_vis = set(visitor_ids[train_idx])
            val_vis = set(visitor_ids[val_idx])
            assert train_vis.isdisjoint(val_vis)
        train_rows = subset.iloc[train_idx]
        val_rows = subset.iloc[val_idx]
        if spec.family is None and spec.outcome_type == "count":
            poisson = fit_spec(train_rows, spec, family_prefer="poisson")
            nb = fit_spec(train_rows, spec, family_prefer="negative_binomial")
            poisson_eval = evaluate_fitted(poisson, val_rows)
            nb_eval = evaluate_fitted(nb, val_rows)
            chosen = nb if nb_eval["mean_deviance"] < poisson_eval["mean_deviance"] else poisson
        else:
            chosen = fit_spec(train_rows, spec)
        full_fit = chosen
        ev = evaluate_fitted(chosen, val_rows)
        for key in metric_keys:
            if key in ev and np.isfinite(ev[key]):
                fold_metrics[key].append(float(ev[key]))
        fold_signs.append(_coef_signs(chosen))

    cv_summary = {k: _metric_summary(v) for k, v in fold_metrics.items()}
    return cv_summary, fold_signs, full_fit


def compare_count_families_oos(
    train: pd.DataFrame,
    test: pd.DataFrame,
    spec: ModelSpec,
) -> dict[str, float]:
    train = _ensure_features(train)
    test = _ensure_features(test)
    poisson = fit_spec(train, spec, family_prefer="poisson")
    nb = fit_spec(train, spec, family_prefer="negative_binomial")
    p_eval = evaluate_fitted(poisson, test)
    n_eval = evaluate_fitted(nb, test)
    return {
        "poisson_mean_deviance": p_eval["mean_deviance"],
        "negative_binomial_mean_deviance": n_eval["mean_deviance"],
        "poisson_log_likelihood": float(p_eval.get("log_likelihood", float("nan"))),
        "negative_binomial_log_likelihood": float(n_eval.get("log_likelihood", float("nan"))),
        "winner": "negative_binomial" if n_eval["mean_deviance"] < p_eval["mean_deviance"] else "poisson",
    }


def segment_holdouts(
    cohort: pd.DataFrame,
    spec: ModelSpec,
    *,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    cohort = _ensure_features(cohort)
    cats = cohort[spec.category_col].astype(str).value_counts().head(top_k).index.tolist()
    full = fit_spec(cohort, spec) if spec.family else fit_spec(cohort, spec, family_prefer="negative_binomial")
    full_signs = _coef_signs(full)
    rows: list[dict[str, Any]] = []
    for cat in cats:
        test = cohort[cohort[spec.category_col].astype(str) == cat]
        train = cohort[cohort[spec.category_col].astype(str) != cat]
        if len(test) < 50 or len(train) < 100:
            continue
        fitted = fit_spec(train, spec) if spec.family else fit_spec(train, spec, family_prefer="negative_binomial")
        ev = evaluate_fitted(fitted, test)
        hold_signs = _coef_signs(fitted)
        same_sign = [
            name
            for name in full_signs
            if name in hold_signs and full_signs[name] == hold_signs[name]
        ]
        rows.append(
            {
                "held_out_category": cat,
                "train_n": len(train),
                "test_n": len(test),
                "test_base_rate": float(test[spec.outcome].mean()),
                "metrics": {k: v for k, v in ev.items() if isinstance(v, (int, float))},
                "sign_agreement_pct": float(len(same_sign) / max(len(full_signs), 1)),
            }
        )
    return rows


def coefficient_stability_table(
    full_signs: dict[str, int],
    fold_signs: list[dict[str, int]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, sign in full_signs.items():
        agreements = [fs.get(name) == sign for fs in fold_signs if name in fs]
        rows.append(
            {
                "predictor": name,
                "full_model_sign": sign,
                "cv_sign_agreement_pct": float(np.mean(agreements)) if agreements else float("nan"),
                "cv_folds": len(agreements),
            }
        )
    return sorted(rows, key=lambda r: r["predictor"])


def validate_model(
    cohort: pd.DataFrame,
    spec: ModelSpec,
    *,
    train: pd.DataFrame,
    trainval: pd.DataFrame,
    test: pd.DataFrame,
    n_folds: int = 20,
    top_categories: int = 10,
) -> ModelValidationResult:
    work_train = _ensure_features(train)
    work_test = _ensure_features(test)
    work_trainval = _ensure_features(trainval)

    if spec.outcome_type == "positive_continuous":
        work_train = work_train[work_train[spec.outcome] > spec.min_positive]
        work_test = work_test[work_test[spec.outcome] > spec.min_positive]
        work_trainval = work_trainval[work_trainval[spec.outcome] > spec.min_positive]

    if len(work_train) < 50 or len(work_test) < 10:
        return ModelValidationResult(
            name=spec.name,
            family=spec.family or "poisson",
            outcome=spec.outcome,
            outcome_type=spec.outcome_type,
            base_rate=float(test[spec.outcome].mean()) if len(test) else None,
            chronological_test={},
            cross_validation={},
        )

    if spec.family is None and spec.outcome_type == "count":
        poisson_vs_nb = compare_count_families_oos(work_train, work_test, spec)
        fitted = fit_spec(work_train, spec, family_prefer=poisson_vs_nb["winner"])
    else:
        poisson_vs_nb = None
        fitted = fit_spec(work_train, spec)

    cv_summary, fold_signs, _ = cross_validate_spec(work_trainval, spec, n_folds=n_folds)
    test_eval = evaluate_fitted(fitted, work_test)
    full_signs = _coef_signs(fitted)
    stability = coefficient_stability_table(full_signs, fold_signs)
    segments = segment_holdouts(work_trainval, spec, top_k=top_categories)

    chronological = {k: float(v) for k, v in test_eval.items() if isinstance(v, (int, float))}
    base_rate = float(test[spec.outcome].mean()) if spec.outcome_type == "binary" else float(test[spec.outcome].mean())

    lift = {
        k: float(test_eval[k])
        for k in ("lift_top_5pct", "lift_top_10pct", "lift_top_20pct")
        if k in test_eval
    }

    return ModelValidationResult(
        name=spec.name,
        family=fitted.family_name,  # type: ignore[arg-type]
        outcome=spec.outcome,
        outcome_type=spec.outcome_type,
        base_rate=base_rate,
        chronological_test=chronological,
        cross_validation=cv_summary,
        poisson_vs_nb_oos=poisson_vs_nb,
        calibration_deciles=test_eval.get("calibration_deciles", []),
        lift=lift,
        coefficient_stability=stability,
        segment_holdouts=segments,
    )


PRODUCT_INTERPRETATION = (
    "Early browsing signals travel with later product outcomes, but this is predictive and "
    "associational analysis — not causal proof. Return visits and item exploration associate "
    "with later purchase; weekend-first traffic associates with lower later conversion. "
    "Category switching in the outcome window is overdispersed — negative binomial should be "
    "preferred when variance exceeds the mean. The product question answered here is: "
    "given what we know early, can we predict what the visitor will do next?"
)

DISCLAIMER = (
    "This is predictive and associational analysis, not causal proof. "
    "Coefficients show which observed early behaviors travel with later outcomes. "
    "Use results to prioritize inspections, holdout tests, and interventions."
)


def run_glm_validation(
    cohort: pd.DataFrame,
    specs: tuple[ModelSpec, ...],
    *,
    corpus: str,
    prediction_mode: PredictionWindowMode = "first_day",
    window_days: int = 30,
    first_n_events: int = 5,
    n_folds: int = 20,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    top_categories: int = 10,
) -> GLMValidationReport:
    cohort = enrich_predictor_features(cohort)
    leakage = verify_no_leakage(cohort)
    train, val, test = chronological_split(cohort, train_frac=train_frac, val_frac=val_frac)
    trainval = pd.concat([train, val], ignore_index=True)

    models: list[ModelValidationResult] = []
    for spec in specs:
        models.append(
            validate_model(
                cohort,
                spec,
                train=train,
                trainval=trainval,
                test=test,
                n_folds=n_folds,
                top_categories=top_categories,
            )
        )

    pred_label = prediction_window_label(prediction_mode, first_n_events=first_n_events)
    outcome_label = f"events after {pred_label} through day {window_days}"

    leakage_controls = [
        f"Predictors sourced only from prediction window: {pred_label}.",
        f"Outcomes sourced only from outcome window: {outcome_label}.",
        "Per-visitor check: prediction max timestamp strictly before outcome min timestamp.",
        f"Leakage violations: {leakage.get('leakage_violations', 'not checked')}.",
        "Chronological split by first_seen — no random visitor shuffle for primary test metrics.",
        f"{n_folds}-fold CV on train+validation only; test fold is the final chronological 20%.",
        "Segment holdouts: train on all but one top category, test on held-out category.",
        "No visitor appears in both train and test within a split.",
    ]

    base_rates = {k: v["mean"] for k, v in summarize_outcomes(cohort).items()}

    baseline_results: dict[str, dict[str, Any]] = {}
    best_baseline_by_outcome: dict[str, str] = {}
    glm_vs_baseline_summary: dict[str, dict[str, Any]] = {}
    product_usefulness_status: dict[str, str] = {}

    spec_by_outcome = {spec.outcome: spec for spec in specs}
    for model in models:
        spec = spec_by_outcome[model.outcome]
        test_work = _ensure_features(test)
        if spec.outcome_type == "positive_continuous":
            test_work = test_work[test_work[spec.outcome] > spec.min_positive]
        if len(test_work) < 10 or not model.chronological_test:
            product_usefulness_status[spec.name] = "INSUFFICIENT_DATA"
            continue
        test_base_rate = float(test_work[spec.outcome].mean()) if spec.outcome_type == "binary" else None
        outcome_baselines, comparison, status = run_baseline_challenge(
            train,
            test,
            spec,
            model.chronological_test,
            base_rate=test_base_rate,
        )
        baseline_results[spec.outcome] = outcome_baselines
        best_name = select_best_baseline(outcome_baselines, outcome_type=spec.outcome_type)
        if best_name is not None:
            best_baseline_by_outcome[spec.outcome] = best_name
        glm_vs_baseline_summary[spec.outcome] = comparison
        product_usefulness_status[spec.name] = status

    leakage_controls.append(
        "Baseline challenge: simple product baselines fit on train only; GLM comparison uses chronological test only."
    )

    product_decision_summary = build_product_decision_summary(
        GLMValidationReport(
            corpus=corpus,
            prediction_window=pred_label,
            outcome_window=outcome_label,
            window_days=window_days,
            leakage_controls=leakage_controls,
            split_counts={"train": len(train), "validation": len(val), "test": len(test)},
            base_rates=base_rates,
            models=models,
            product_interpretation=PRODUCT_INTERPRETATION,
            disclaimer=DISCLAIMER,
            baseline_results=baseline_results,
            best_baseline_by_outcome=best_baseline_by_outcome,
            glm_vs_baseline_summary=glm_vs_baseline_summary,
            product_usefulness_status=product_usefulness_status,
        )
    )

    return GLMValidationReport(
        corpus=corpus,
        prediction_window=pred_label,
        outcome_window=outcome_label,
        window_days=window_days,
        leakage_controls=leakage_controls,
        split_counts={"train": len(train), "validation": len(val), "test": len(test)},
        base_rates=base_rates,
        models=models,
        product_interpretation=PRODUCT_INTERPRETATION,
        disclaimer=DISCLAIMER,
        baseline_results=baseline_results,
        best_baseline_by_outcome=best_baseline_by_outcome,
        glm_vs_baseline_summary=glm_vs_baseline_summary,
        product_usefulness_status=product_usefulness_status,
        product_decision_summary=product_decision_summary,
    )
