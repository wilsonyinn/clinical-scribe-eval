#!/usr/bin/env python3
"""CLI entry point.

    python scripts/run_eval.py --system baseline
    python scripts/run_eval.py --system pipeline --compare baseline
    python scripts/run_eval.py --system pipeline --gate     # exit 1 on regression
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.report import render  # noqa: E402
from evals.runner import check_thresholds, load_cases, run_eval  # noqa: E402
from scribe.baseline import run_baseline  # noqa: E402
from scribe.llm import get_provider  # noqa: E402
from scribe.pipeline import run_pipeline  # noqa: E402
from scribe.schema import Transcript  # noqa: E402


def build_system(name: str):
    if name == "baseline":
        return run_baseline, "baseline-regex"
    if name == "pipeline":
        provider = get_provider()

        def _sys(t: Transcript):
            note, _trace = run_pipeline(t, provider)
            return note

        return _sys, f"pipeline/{provider.name}"
    raise SystemExit(f"unknown system: {name}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="baseline", choices=["baseline", "pipeline"])
    ap.add_argument("--compare", default=None, choices=["baseline", "pipeline"])
    ap.add_argument("--out", default="eval_report.md")
    ap.add_argument("--json-out", default="eval_results.json")
    ap.add_argument("--gate", action="store_true", help="exit 1 if thresholds fail")
    args = ap.parse_args()

    cases = load_cases()

    sys_fn, sys_name = build_system(args.system)
    run = run_eval(sys_fn, sys_name, cases)

    base = None
    if args.compare and args.compare != args.system:
        b_fn, b_name = build_system(args.compare)
        base = run_eval(b_fn, b_name, cases)

    md = render(run, base)
    Path(args.out).write_text(md + "\n")
    Path(args.json_out).write_text(run.to_json() + "\n")
    print(md)
    print(f"\nwrote {args.out} and {args.json_out}")

    if args.gate:
        failures = check_thresholds(run.overall)
        if failures:
            print("\nREGRESSION GATE FAILED:", file=sys.stderr)
            for f in failures:
                print(f"  - {f}", file=sys.stderr)
            return 1
        print("\nregression gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
