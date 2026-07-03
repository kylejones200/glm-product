"""Pydantic configuration for GLM product analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from glm_product.runtime.config_loader import load_yaml, pydantic_validate, save_yaml
from glm_product.runtime.paths import resolve_path, retailrocket_corpus_path

PredictionWindowType = Literal["first_day", "first_session", "first_n_events"]
ValidationMode = Literal["full", "fit_only", "validate_only"]
ReportFormat = Literal["markdown"]
GLMFamilyName = Literal["logistic", "poisson", "negative_binomial", "gamma"]


class InputConfig(BaseModel):
    events_path: str
    max_rows: int | None = None


class ColumnConfig(BaseModel):
    visitor_id: str = "visitorid"
    event_time: str = "timestamp"
    event_type: str = "event"
    item_id: str = "itemid"
    category_id: str = "categoryid"


class PredictionWindowConfig(BaseModel):
    type: PredictionWindowType = "first_day"
    n_events: int = 5


class OutcomeWindowConfig(BaseModel):
    days: int = 30


class WindowsConfig(BaseModel):
    prediction_window: PredictionWindowConfig = Field(default_factory=PredictionWindowConfig)
    outcome_window: OutcomeWindowConfig = Field(default_factory=OutcomeWindowConfig)


class ModelEntryConfig(BaseModel):
    outcome: str
    family: GLMFamilyName | None = None
    predictors: list[str] | None = None


class ChronologicalSplitConfig(BaseModel):
    train_pct: float = 0.60
    validation_pct: float = 0.20
    test_pct: float = 0.20

    @field_validator("test_pct")
    @classmethod
    def _check_split(cls, test_pct: float, info) -> float:
        train = info.data.get("train_pct", 0.60)
        val = info.data.get("validation_pct", 0.20)
        total = train + val + test_pct
        if abs(total - 1.0) > 1e-6:
            raise ValueError("train_pct + validation_pct + test_pct must equal 1.0")
        return test_pct


class CrossValidationConfig(BaseModel):
    folds: int = 20
    stratify_binary: bool = True


class SegmentHoldoutConfig(BaseModel):
    enabled: bool = True
    top_categories: int = 10


class ValidationConfig(BaseModel):
    mode: ValidationMode = "full"
    chronological_split: ChronologicalSplitConfig = Field(default_factory=ChronologicalSplitConfig)
    cross_validation: CrossValidationConfig = Field(default_factory=CrossValidationConfig)
    segment_holdout: SegmentHoldoutConfig = Field(default_factory=SegmentHoldoutConfig)
    random_seed: int = 7


class OutputConfig(BaseModel):
    directory: str = "outputs/glm_product"
    write_json: bool = True
    write_markdown: bool = True
    write_csv: bool = True
    report_format: ReportFormat = "markdown"
    legacy_outputs: bool = True


class GlmProductConfig(BaseModel):
    analysis_name: str = "archive_glm"
    input: InputConfig
    columns: ColumnConfig = Field(default_factory=ColumnConfig)
    windows: WindowsConfig = Field(default_factory=WindowsConfig)
    models: dict[str, ModelEntryConfig]
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    category_top_k: int = 8
    min_events: int = 1

    def resolved_events_path(self) -> Path:
        events_path = self.input.events_path
        if events_path.startswith("retailrocket/"):
            corpus = retailrocket_corpus_path()
            if corpus is None:
                raise FileNotFoundError(
                    "Retailrocket corpus not configured. See data/README.md."
                )
            return (corpus / events_path.removeprefix("retailrocket/")).resolve()
        return resolve_path(events_path)

    def events_corpus_dir(self) -> Path:
        path = self.resolved_events_path()
        return path.parent if path.name == "events.csv" else path

    def model_dump_resolved(self) -> dict[str, Any]:
        payload = self.model_dump()
        payload["input"]["events_path"] = str(self.resolved_events_path())
        payload["output"]["directory"] = str(resolve_path(self.output.directory))
        return payload


DEFAULT_PREDICTORS: dict[str, tuple[str, ...]] = {
    "converted_future": (
        "pred_return_visitor",
        "pred_log_items",
        "pred_after_hours_pct",
        "pred_weekend_pct",
    ),
    "activated_future": (
        "pred_log_views",
        "pred_multi_category",
        "pred_log_items",
        "pred_after_hours_pct",
        "pred_weekend_pct",
    ),
    "future_sessions": (
        "pred_multi_category",
        "pred_log_items",
        "pred_after_hours_pct",
        "pred_weekend_pct",
    ),
    "future_category_switches": ("pred_log_views", "pred_log_items", "pred_after_hours_pct"),
    "future_mean_return_gap_hrs": (
        "pred_return_visitor",
        "pred_log_category_switches",
        "pred_multi_category",
        "pred_after_hours_pct",
    ),
}

OUTCOME_TYPES: dict[str, str] = {
    "converted_future": "binary",
    "activated_future": "binary",
    "future_sessions": "count",
    "future_category_switches": "count",
    "future_mean_return_gap_hrs": "positive_continuous",
}

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "conversion": "Purchase conversion (future)",
    "activation": "Cart activation (future)",
    "sessions": "Future session volume",
    "category_switches": "Future category switching",
    "return_gap": "Future return gap",
}


def load_glm_product_config(path: str | Path) -> GlmProductConfig:
    return pydantic_validate(GlmProductConfig, load_yaml(path))


def save_glm_product_config(path: str | Path, config: GlmProductConfig) -> Path:
    return save_yaml(path, config.model_dump_resolved())
