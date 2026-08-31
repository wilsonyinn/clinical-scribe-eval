"""Load gold cases, run a system over them, score, report.

`System` is just `Transcript -> GroundedNote`, so the baseline, the LLM
pipeline, and any variant you try later all plug into the same scorer. Keep it
that way: the moment the harness knows which system it is scoring, comparisons
stop being trustworthy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from scribe.schema import GoldCase, GroundedNote, Transcript
from evals.metrics import Aggregate, CaseResult, aggregate, score_case, slice_by_tag

System = Callable[[Transcript], GroundedNote]

GOLD_DIR = Path(__file__).resolve().parent.parent / "data" / "gold"


def load_cases(path: Optional[Path] = None) -> list[GoldCase]:
    path = path or GOLD_DIR
    files = sorted(path.glob("*.json"))
    if not files:
        raise FileNotFoundError(
            f"No gold cases in {path}. Run: python data/build_gold.py"
        )
    return [GoldCase.model_validate_json(f.read_text()) for f in files]


@dataclass
class EvalRun:
    system_name: str
    results: list[CaseResult]
    overall: Aggregate
    by_tag: dict[str, Aggregate]
    notes: dict[str, GroundedNote]

    def to_json(self) -> str:
        return json.dumps(
            {
                "system": self.system_name,
                "overall": self.overall.to_dict(),
                "by_tag": {k: v.to_dict() for k, v in self.by_tag.items()},
                "cases": [r.to_dict() for r in self.results],
            },
            indent=2,
        )


def run_eval(
    system: System,
    system_name: str,
    cases: Optional[list[GoldCase]] = None,
) -> EvalRun:
    cases = cases or load_cases()
    results: list[CaseResult] = []
    notes: dict[str, GroundedNote] = {}

    for case in cases:
        note = system(case.transcript)
        notes[case.case_id] = note
        results.append(score_case(case, note))

    return EvalRun(
        system_name=system_name,
        results=results,
        overall=aggregate(results),
        by_tag=slice_by_tag(results),
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Regression gate. This is what turns an eval into a safety net: CI fails when
# a prompt tweak makes the system worse, not when someone remembers to look.
# ---------------------------------------------------------------------------

DEFAULT_THRESHOLDS = {
    "hallucination_rate": 0.15,  # max
    "critical_omission_rate": 0.10,  # max
    "grounding_rate": 0.90,  # min
    "attribution_accuracy": 0.90,  # min
}
MAXIMIZE = {"grounding_rate", "attribution_accuracy"}


def check_thresholds(
    agg: Aggregate, thresholds: Optional[dict[str, float]] = None
) -> list[str]:
    thresholds = thresholds or DEFAULT_THRESHOLDS
    failures = []
    d = agg.to_dict()
    for metric, bound in thresholds.items():
        actual = d.get(metric)
        if actual is None:
            continue
        if metric in MAXIMIZE and actual < bound:
            failures.append(f"{metric}={actual:.3f} below floor {bound}")
        elif metric not in MAXIMIZE and actual > bound:
            failures.append(f"{metric}={actual:.3f} above ceiling {bound}")
    return failures
