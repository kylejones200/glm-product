"""GLM product CLI handlers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from glm_product.config import load_glm_product_config
from glm_product.service import run_glm_product_analysis, run_glm_product_from_config_path
from glm_product.runtime.results import load_run_results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="glm-product")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("run", "validate", "report"):
        cmd = sub.add_parser(name, help=f"GLM product {name}")
        cmd.add_argument("--config", required=True, help="Path to YAML config")
        cmd.add_argument("--run-id", default=None)
        cmd.set_defaults(func=cmd_run if name == "run" else cmd_validate if name == "validate" else cmd_report)
    return parser


def cmd_run(args: argparse.Namespace) -> int:
    result = run_glm_product_from_config_path(args.config, run_id=args.run_id)
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    config = load_glm_product_config(args.config)
    config = config.model_copy(update={"validation": config.validation.model_copy(update={"mode": "validate_only"})})
    result = run_glm_product_analysis(config, run_id=args.run_id)
    print(json.dumps(result.validation_metrics or {}, indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    config = load_glm_product_config(args.config)
    if args.run_id:
        payload = load_run_results(config.output.directory, args.run_id)
        print(json.dumps(payload, indent=2))
        return 0
    result = run_glm_product_analysis(config, run_id=args.run_id)
    print(result.output_paths.get("report", ""))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
