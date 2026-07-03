"""Result schemas for GLM product analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

GLMFamily = Literal["logistic", "poisson", "negative_binomial", "gamma"]
OutcomeType = Literal["binary", "count", "positive_continuous"]
PredictionWindowMode = Literal["first_day", "first_session", "first_n_events"]


@dataclass
class CoefficientSummary:
    name: str
    estimate: float
    std_error: float
    z_or_t: float
    p_value: float
    irr: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelSpec:
    name: str
    outcome: str
    outcome_type: OutcomeType
    predictors: tuple[str, ...]
    family: GLMFamily | None = None
    category_col: str = "pred_top_category"
    min_positive: float = 1e-6


@dataclass
class GLMModelResult:
    name: str
    family: GLMFamily
    outcome: str
    outcome_type: str
    predictors: list[str]
    n_obs: int
    coefficients: list[CoefficientSummary]
    aic: float
    bic: float
    pseudo_r2: float | None = None
    deviance: float | None = None
    dispersion: float | None = None
    overdispersed: bool | None = None
    alternate_family: str | None = None
    alternate_aic: float | None = None
    interpretation: str = ""
    business_meaning: str = ""
    caveats: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["coefficients"] = [coef.to_dict() for coef in self.coefficients]
        return payload


@dataclass
class MetricSummary:
    mean: float
    std: float
    values: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean, "std": self.std, "values": self.values}


@dataclass
class ModelValidationResult:
    name: str
    family: GLMFamily
    outcome: str
    outcome_type: OutcomeType
    base_rate: float | None
    chronological_test: dict[str, float]
    cross_validation: dict[str, MetricSummary]
    poisson_vs_nb_oos: dict[str, float] | None = None
    calibration_deciles: list[dict[str, float]] = field(default_factory=list)
    lift: dict[str, float] = field(default_factory=dict)
    coefficient_stability: list[dict[str, Any]] = field(default_factory=list)
    segment_holdouts: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["cross_validation"] = {
            k: v.to_dict() if isinstance(v, MetricSummary) else v
            for k, v in self.cross_validation.items()
        }
        return payload


@dataclass
class GLMValidationReport:
    corpus: str
    prediction_window: str
    outcome_window: str
    window_days: int
    leakage_controls: list[str]
    split_counts: dict[str, int]
    base_rates: dict[str, float]
    models: list[ModelValidationResult]
    product_interpretation: str
    disclaimer: str
    baseline_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    best_baseline_by_outcome: dict[str, str] = field(default_factory=dict)
    glm_vs_baseline_summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    product_usefulness_status: dict[str, str] = field(default_factory=dict)
    product_decision_summary: dict[str, dict[str, str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "corpus": self.corpus,
            "prediction_window": self.prediction_window,
            "outcome_window": self.outcome_window,
            "window_days": self.window_days,
            "leakage_controls": self.leakage_controls,
            "split_counts": self.split_counts,
            "base_rates": self.base_rates,
            "models": [m.to_dict() for m in self.models],
            "product_interpretation": self.product_interpretation,
            "disclaimer": self.disclaimer,
            "baseline_results": self.baseline_results,
            "best_baseline_by_outcome": self.best_baseline_by_outcome,
            "glm_vs_baseline_summary": self.glm_vs_baseline_summary,
            "product_usefulness_status": self.product_usefulness_status,
            "product_decision_summary": self.product_decision_summary,
        }


@dataclass
class GLMProductReport:
    corpus: str
    cohort_window_days: int
    n_visitors: int
    outcome_summary: dict[str, dict[str, float]]
    models: list[GLMModelResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "corpus": str(self.corpus),
            "cohort_window_days": self.cohort_window_days,
            "n_visitors": self.n_visitors,
            "outcome_summary": self.outcome_summary,
            "models": [model.to_dict() for model in self.models],
        }


@dataclass
class GlmProductResult:
    run_id: str
    config_snapshot: dict[str, Any]
    data_summary: dict[str, Any]
    cohort_summary: dict[str, Any]
    model_summaries: list[dict[str, Any]]
    validation_metrics: dict[str, Any] | None
    coefficient_tables: list[dict[str, Any]]
    warnings: list[str]
    output_paths: dict[str, str]
    disclaimer: str = (
        "This is predictive and associational analysis. It does not prove causality. "
        "Product action should come from a controlled test or a clean holdout."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
