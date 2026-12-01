"""Unified CLI entrypoint for AIL P0."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from runners.config import load_runtime_config
from runners.doctor import run_doctor


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ail-cli", description="AIL P0 command runner")
    sub = parser.add_subparsers(dest="command", required=True)

    doc_p = sub.add_parser("doctor", help="Run environment, anti-shadowing, and NPU/DT checks")
    doc_p.add_argument("--config", default=None, help="Override config TOML path")
    doc_p.add_argument("--evidence-dir", default=None, help="Directory for R0 evidence outputs")
    doc_p.add_argument(
        "--strict-npu",
        action="store_true",
        help="Fail if hw-native-sys stack or visible NPU device is unavailable",
    )
    doc_p.add_argument("--json", action="store_true", help="Print JSON report to stdout")

    cfg_p = sub.add_parser("config", help="Print resolved sanitized runtime config")
    cfg_p.add_argument("--config", default=None, help="Override config TOML path")

    dt_p = sub.add_parser("check-dt", help="Run P0-DT Ascend950DT availability check")
    dt_p.add_argument("--config", default=None, help="Override config TOML path")
    dt_p.add_argument("--evidence-dir", default=None, help="Directory for R0 evidence outputs")

    sub.add_parser("run-unit", help="Run CPU unit test suite (tests/unit)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "config":
        cfg = load_runtime_config(args.config)
        print(json.dumps(cfg.to_sanitized_dict(), indent=2))
        return 0

    if args.command == "doctor":
        doc_args: list[str] = []
        if args.config:
            doc_args.extend(["--config", args.config])
        if args.evidence_dir:
            doc_args.extend(["--evidence-dir", args.evidence_dir])
        if args.strict_npu:
            doc_args.append("--strict-npu")
        if args.json:
            doc_args.append("--json")
        return run_doctor(doc_args)

    if args.command == "check-dt":
        doc_args = ["--dt-only"]
        if args.config:
            doc_args.extend(["--config", args.config])
        if args.evidence_dir:
            doc_args.extend(["--evidence-dir", args.evidence_dir])
        return run_doctor(doc_args)

    if args.command == "run-unit":
        cfg = load_runtime_config()
        unit_dir = cfg.repo_root / "tests" / "unit"
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", str(unit_dir), "-m", "not npu and not e2e"],
            cwd=str(cfg.repo_root),
            check=False,
        )
        return completed.returncode

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
