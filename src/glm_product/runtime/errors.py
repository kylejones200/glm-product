"""Runtime error types."""

from __future__ import annotations


class VioneraeError(Exception):
    """Base runtime error."""


class ConfigError(VioneraeError):
    """Invalid or missing configuration."""


class DataError(VioneraeError):
    """Input data problems."""


class RunNotFoundError(VioneraeError):
    """Requested run_id does not exist."""
