"""Statistical GLM fitting for product telemetry."""

from __future__ import annotations

import warnings
from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.families import Binomial, Gamma, NegativeBinomial, Poisson
from statsmodels.genmod.families.links import Log as LogLink

from glm_product.config import (
    DEFAULT_PREDICTORS,
    GlmProductConfig,
    MODEL_DISPLAY_NAMES,
    OUTCOME_TYPES,
)
from glm_product.features import enrich_predictor_features
from glm_product.schema import (
    CoefficientSummary,
    GLMFamily,
    GLMModelResult,
    ModelSpec,
    OutcomeType,
)


def specs_from_config(config: GlmProductConfig) -> tuple[ModelSpec, ...]:
    specs: list[ModelSpec] = []
    for key, entry in config.models.items():
        predictors = tuple(entry.predictors or DEFAULT_PREDICTORS[entry.outcome])
        outcome_type: OutcomeType = OUTCOME_TYPES[entry.outcome]  # type: ignore[assignment]
        family = entry.family
        if entry.outcome == "future_category_switches" and family == "negative_binomial":
            family = None
        specs.append(
            ModelSpec(
                name=MODEL_DISPLAY_NAMES.get(key, key.replace("_", " ").title()),
                outcome=entry.outcome,
                outcome_type=outcome_type,
                predictors=predictors,
                family=family,
            )
        )
    return tuple(specs)


def _winsorize_frame(frame: pd.DataFrame, columns: list[str], percentile: float = 99.0) -> pd.DataFrame:
    out = frame.copy()
    for col in columns:
        if col not in out.columns:
            continue
        series = pd.to_numeric(out[col], errors="coerce")
        upper = float(series.quantile(percentile / 100.0))
        if np.isfinite(upper):
            out[col] = series.clip(upper=upper)
    return out


def _design_matrix(
    frame: pd.DataFrame,
    predictors: Iterable[str],
    *,
    category_col: str = "pred_top_category",
    include_category: bool = True,
    winsorize_pct: float = 99.0,
    category_top_k: int = 8,
) -> tuple[pd.DataFrame, list[str]]:
    working = frame.copy()
    columns = list(predictors)
    working = _winsorize_frame(working, columns, percentile=winsorize_pct)

    if include_category and category_col in working.columns:
        top = working[category_col].astype(str).value_counts().head(category_top_k).index
        working[category_col] = working[category_col].astype(str).where(
            working[category_col].astype(str).isin(top),
            other="other",
        )
        dummies = pd.get_dummies(working[category_col], prefix="cat", drop_first=True, dtype=float)
        working = pd.concat([working, dummies], axis=1)
        columns.extend(dummies.columns.tolist())

    x = working[columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return x, columns


def _coef_table(result, columns: list[str], *, use_exp: bool) -> list[CoefficientSummary]:
    params = result.params
    bse = result.bse
    zvals = result.tvalues if hasattr(result, "tvalues") else result.zvalues
    pvals = result.pvalues
    rows: list[CoefficientSummary] = []
    for name in ["const", *columns]:
        if name not in params.index:
            continue
        estimate = float(params[name])
        rows.append(
            CoefficientSummary(
                name=name,
                estimate=estimate,
                std_error=float(bse[name]),
                z_or_t=float(zvals[name]),
                p_value=float(pvals[name]),
                irr=float(np.exp(np.clip(estimate, -20, 20))) if use_exp else None,
            )
        )
    return rows


def _fit_glm(
    y: pd.Series,
    x: pd.DataFrame,
    family,
    *,
    use_exp: bool,
) -> tuple[object, list[CoefficientSummary]]:
    design = sm.add_constant(x, has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.GLM(y, design, family=family)
        try:
            result = model.fit(maxiter=100)
        except Exception:
            start = np.zeros(design.shape[1])
            result = model.fit(start_params=start, maxiter=200)
    coefs = _coef_table(result, list(x.columns), use_exp=use_exp)
    return result, coefs


def _pseudo_r2_logistic(result) -> float:
    try:
        return float(1.0 - result.llf / result.llnull)
    except Exception:
        return float("nan")


def _overdispersed(result) -> tuple[float, bool]:
    try:
        pearson = float(result.pearson_chi2)
        df = float(max(result.df_resid, 1.0))
        ratio = pearson / df
        return ratio, ratio > 1.5
    except Exception:
        return float("nan"), False


def fit_logistic(
    frame: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    *,
    name: str,
    category_col: str = "pred_top_category",
    category_top_k: int = 8,
) -> GLMModelResult:
    subset = frame.dropna(subset=[outcome, *predictors]).copy()
    x, columns = _design_matrix(subset, predictors, category_col=category_col, category_top_k=category_top_k)
    y = subset[outcome].astype(int)
    result, coefs = _fit_glm(y, x, Binomial(), use_exp=True)
    return GLMModelResult(
        name=name,
        family="logistic",
        outcome=outcome,
        outcome_type="binary",
        predictors=columns,
        n_obs=len(subset),
        coefficients=coefs,
        aic=float(result.aic),
        bic=float(result.bic),
        pseudo_r2=_pseudo_r2_logistic(result),
        deviance=float(result.deviance),
        interpretation=f"Logistic regression: {outcome} from outcome window.",
        business_meaning="Early behavior predicting later funnel movement.",
        caveats=["Associations are not causal claims.", "Predictors from prediction window only."],
    )


def fit_count_model(
    frame: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    *,
    name: str,
    force_family: GLMFamily | None = None,
    category_top_k: int = 8,
) -> GLMModelResult:
    subset = frame.dropna(subset=[outcome, *predictors]).copy()
    x, columns = _design_matrix(subset, predictors, category_top_k=category_top_k)
    y = subset[outcome].astype(float).clip(lower=0.0)

    poisson_result, poisson_coefs = _fit_glm(y, x, Poisson(), use_exp=True)
    dispersion, overdispersed = _overdispersed(poisson_result)

    nb_result = None
    nb_coefs: list[CoefficientSummary] = []
    if force_family != "poisson":
        try:
            nb_result, nb_coefs = _fit_glm(y, x, NegativeBinomial(), use_exp=True)
        except Exception:
            nb_result = None

    if force_family == "poisson" or nb_result is None:
        chosen_result, chosen_coefs = poisson_result, poisson_coefs
        family: GLMFamily = "poisson"
        alternate_family = "negative_binomial" if nb_result is not None else None
        alternate_aic = float(nb_result.aic) if nb_result is not None else None
    elif force_family == "negative_binomial":
        chosen_result, chosen_coefs = nb_result, nb_coefs
        family = "negative_binomial"
        alternate_family = "poisson"
        alternate_aic = float(poisson_result.aic)
    elif nb_result is not None and float(nb_result.aic) < float(poisson_result.aic):
        chosen_result, chosen_coefs = nb_result, nb_coefs
        family = "negative_binomial"
        alternate_family = "poisson"
        alternate_aic = float(poisson_result.aic)
    else:
        chosen_result, chosen_coefs = poisson_result, poisson_coefs
        family = "poisson"
        alternate_family = "negative_binomial"
        alternate_aic = float(nb_result.aic) if nb_result is not None else None

    return GLMModelResult(
        name=name,
        family=family,
        outcome=outcome,
        outcome_type="count",
        predictors=columns,
        n_obs=len(subset),
        coefficients=chosen_coefs,
        aic=float(chosen_result.aic),
        bic=float(chosen_result.bic),
        deviance=float(chosen_result.deviance),
        dispersion=dispersion,
        overdispersed=overdispersed,
        alternate_family=alternate_family,
        alternate_aic=alternate_aic,
        interpretation=f"Count model: {outcome}.",
        business_meaning="Early behavior predicting later count outcome.",
        caveats=["Associations are not causal claims.", "Outcomes from outcome window only."],
    )


def fit_gamma(
    frame: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    *,
    name: str,
    min_positive: float = 1e-6,
    max_percentile: float = 99.0,
    category_top_k: int = 8,
) -> GLMModelResult:
    subset = frame.dropna(subset=[outcome, *predictors]).copy()
    subset = subset[subset[outcome] > min_positive]
    cap = float(subset[outcome].quantile(max_percentile / 100.0))
    if not np.isfinite(cap) or cap <= min_positive:
        cap = float(subset[outcome].median())
    subset[outcome] = subset[outcome].clip(lower=min_positive, upper=cap)
    x, columns = _design_matrix(subset, predictors, winsorize_pct=max_percentile, category_top_k=category_top_k)
    y = subset[outcome].astype(float)
    result, coefs = _fit_glm(y, x, Gamma(link=LogLink()), use_exp=True)
    return GLMModelResult(
        name=name,
        family="gamma",
        outcome=outcome,
        outcome_type="positive_continuous",
        predictors=columns,
        n_obs=len(subset),
        coefficients=coefs,
        aic=float(result.aic),
        bic=float(result.bic),
        deviance=float(result.deviance),
        interpretation=f"Gamma regression: {outcome}.",
        business_meaning="Early behavior predicting later return cadence.",
        caveats=[
            "Associations are not causal claims.",
            f"Gamma model fit only to visitors with {outcome} > {min_positive}.",
        ],
    )


def fit_model_spec(frame: pd.DataFrame, spec: ModelSpec, *, category_top_k: int = 8) -> GLMModelResult:
    if spec.family == "logistic":
        return fit_logistic(
            frame,
            spec.outcome,
            list(spec.predictors),
            name=spec.name,
            category_col=spec.category_col,
            category_top_k=category_top_k,
        )
    if spec.family == "poisson":
        return fit_count_model(
            frame,
            spec.outcome,
            list(spec.predictors),
            name=spec.name,
            force_family="poisson",
            category_top_k=category_top_k,
        )
    if spec.family == "negative_binomial":
        return fit_count_model(
            frame,
            spec.outcome,
            list(spec.predictors),
            name=spec.name,
            force_family="negative_binomial",
            category_top_k=category_top_k,
        )
    if spec.family is None:
        return fit_count_model(
            frame,
            spec.outcome,
            list(spec.predictors),
            name=spec.name,
            category_top_k=category_top_k,
        )
    if spec.family == "gamma":
        return fit_gamma(
            frame,
            spec.outcome,
            list(spec.predictors),
            name=spec.name,
            min_positive=spec.min_positive,
            category_top_k=category_top_k,
        )
    raise ValueError(f"Unsupported family {spec.family!r}")


def fit_glm_suite(cohort: pd.DataFrame, specs: tuple[ModelSpec, ...], *, category_top_k: int = 8) -> list[GLMModelResult]:
    frame = enrich_predictor_features(cohort)
    return [fit_model_spec(frame, spec, category_top_k=category_top_k) for spec in specs]
