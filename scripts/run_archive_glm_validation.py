#!/usr/bin/env python3
"""Thin wrapper: validate GLM product analysis from config."""

from __future__ import annotations

import argparse
from pathlib import Path

from glm_product.cli import main as glm_cli_main
from glm_product.runtime.paths import project_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate GLM product analysis from config")
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root() / "configs/archive_glm.yaml",
    )
    parser.add_argument("--max-rows", type=int, default=None)
    args, _ = parser.parse_known_args()
    argv = ["validate", "--config", str(args.config)]
    raise SystemExit(glm_cli_main(argv))


if __name__ == "__main__":
    main()
