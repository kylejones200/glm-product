"""Project path resolution."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_path(path: str | Path, *, base: Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    root = base or project_root()
    return (root / candidate).resolve()


def retailrocket_corpus_path() -> Path | None:
    """Resolve full Retailrocket corpus from data pointer, env, or symlink."""
    root = project_root()
    pointer_file = root / "data" / "retailrocket.path"
    if pointer_file.exists():
        raw = pointer_file.read_text(encoding="utf-8").strip().splitlines()
        for line in raw:
            line = line.strip()
            if line and not line.startswith("#"):
                candidate = Path(line).expanduser()
                if candidate.exists():
                    return candidate.resolve()
    env = os.environ.get("GLM_DATA_PATH")
    if env:
        candidate = Path(env).expanduser()
        if candidate.exists():
            return candidate.resolve()
    symlink = root / "data" / "retailrocket"
    if symlink.exists():
        return symlink.resolve()
    return None


def default_sample_events_path() -> Path:
    return project_root() / "sample" / "events.csv"
