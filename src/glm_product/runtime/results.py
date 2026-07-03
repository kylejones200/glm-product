"""Local file-backed result store."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from glm_product.runtime.errors import RunNotFoundError
from glm_product.runtime.paths import resolve_path


def create_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{ts}_{uuid.uuid4().hex[:8]}"


def run_directory(output_directory: str | Path, run_id: str) -> Path:
    return resolve_path(output_directory) / run_id


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def read_json(path: Path) -> Any:
    if not path.exists():
        raise RunNotFoundError(f"Missing artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_run_results(output_directory: str | Path, run_id: str) -> dict[str, Any]:
    run_dir = run_directory(output_directory, run_id)
    results_path = run_dir / "results.json"
    if not results_path.exists():
        raise RunNotFoundError(f"Run not found: {run_id}")
    return read_json(results_path)
