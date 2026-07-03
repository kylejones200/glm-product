#!/usr/bin/env python3
"""Thin wrapper: load config and call GLM product service."""

from __future__ import annotations

import argparse
from pathlib import Path

from glm_product.service import run_glm_product_from_config_path
from glm_product.runtime.paths import project_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GLM product analysis from config")
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root() / "configs/archive_glm.yaml",
    )
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    result = run_glm_product_from_config_path(args.config)
    print(result.output_paths.get("report", ""))


if __name__ == "__main__":
    main()
