"""Service registry."""

from __future__ import annotations

from typing import Callable

from glm_product.config import GlmProductConfig
from glm_product.schema import GlmProductResult

ServiceFn = Callable[[GlmProductConfig], GlmProductResult]

_REGISTRY: dict[str, ServiceFn] = {}


def register(name: str, fn: ServiceFn) -> None:
    _REGISTRY[name] = fn


def get(name: str) -> ServiceFn:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown analysis service: {name!r}")
    return _REGISTRY[name]
