"""YAML config load/save helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

import yaml

from glm_product.runtime.errors import ConfigError
from glm_product.runtime.paths import resolve_path

T = TypeVar("T")


def load_yaml(path: str | Path) -> dict[str, Any]:
    config_path = resolve_path(path)
    if not config_path.exists():
        raise ConfigError(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ConfigError(f"Config must be a mapping: {config_path}")
    return payload


def save_yaml(path: str | Path, payload: dict[str, Any]) -> Path:
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
    return out


def pydantic_validate(model_cls: type[T], payload: dict[str, Any]) -> T:
    try:
        return model_cls.model_validate(payload)  # type: ignore[attr-defined]
    except AttributeError as exc:  # pragma: no cover
        raise ConfigError("Pydantic is required for config validation") from exc
    except Exception as exc:
        raise ConfigError(str(exc)) from exc
