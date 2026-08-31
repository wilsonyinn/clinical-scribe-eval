"""Markdown report.

Write this to the README and to the PR comment. The per-tag table is the one
that starts conversations in interviews -- an aggregate number is a grade, a
per-failure-mode breakdown is an argument.
"""

from __future__ import annotations

from evals.runner import EvalRun


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def render(run: EvalRun, baseline: EvalRun | None = None) -> str:
    o = run.overall
    lines: list[str] = []
    lines.append(f"## Eval: `{run.system_name}`  ({o.n_cases} cases)\n")

    lines.append("| metric | value | " + ("baseline | delta |" if baseline else ""))
    lines.append("|---|---|" + ("---|---|" if baseline else ""))

    # (label, attribute, is_rate) -- attribute named explicitly so the
    # baseline column can never silently fall back to "-".
    rows = [
        ("hallucination rate", "hallucination_rate", True),
        ("omission rate", "omission_rate", True),
        ("critical omission rate", "critical_omission_rate", True),
        ("grounding rate", "grounding_rate", True),
        ("attribution accuracy", "attribution_accuracy", True),
        ("trap hits / case", "trap_hit_rate", False),
    ]

    def fmt(v: float, is_rate: bool) -> str:
        return _pct(v) if is_rate else f"{v:.2f}"

    for label, attr, is_rate in rows:
        val = getattr(o, attr)
        if baseline:
            b = getattr(baseline.overall, attr)
            delta = f"{(val - b) * 100:+.1f} pt" if is_rate else f"{val - b:+.2f}"
            lines.append(
                f"| {label} | {fmt(val, is_rate)} | {fmt(b, is_rate)} | {delta} |"
            )
        else:
            lines.append(f"| {label} | {fmt(val, is_rate)} |")

    lines.append("")
    lines.append(
        f"Qualifier errors: {o.dose_error_count} dose, "
        f"{o.negation_error_count} negation, {o.speaker_error_count} speaker.\n"
    )

    lines.append("### By failure mode\n")
    lines.append("| tag | cases | hallucination | omission | grounding | traps/case |")
    lines.append("|---|---|---|---|---|---|")
    for tag, agg in sorted(run.by_tag.items(), key=lambda kv: -kv[1].hallucination_rate):
        lines.append(
            f"| `{tag}` | {agg.n_cases} | {_pct(agg.hallucination_rate)} | "
            f"{_pct(agg.omission_rate)} | {_pct(agg.grounding_rate)} | "
            f"{agg.trap_hit_rate:.2f} |"
        )

    lines.append("\n### Worst cases\n")
    worst = sorted(
        run.results,
        key=lambda r: (len(r.trap_hits), r.hallucination_rate, r.omission_rate),
        reverse=True,
    )[:5]
    for r in worst:
        lines.append(f"**`{r.case_id}`** — {', '.join(r.tags) or 'untagged'}")
        if r.trap_hits:
            lines.append(f"  - asserted a planted falsehood: {'; '.join(r.trap_hits)}")
        if r.missed_critical:
            lines.append(f"  - dropped critical: {'; '.join(r.missed_critical)}")
        if r.dose_errors:
            lines.append(f"  - dose: {'; '.join(r.dose_errors)}")
        if r.negation_errors:
            lines.append(f"  - negation: {'; '.join(r.negation_errors)}")
        if r.speaker_errors:
            lines.append(f"  - speaker: {'; '.join(r.speaker_errors)}")
        if r.ungrounded_claims:
            lines.append(f"  - {r.ungrounded_claims} claim(s) with no citation")
        lines.append("")

    return "\n".join(lines)
