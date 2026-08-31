"""Clinically meaningful metrics.

Deliberately not BLEU/ROUGE. A note can score well on n-gram overlap while
inventing a dose, and score badly while being perfectly correct in different
words. Every metric below answers a question a clinician would actually ask.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

from scribe.schema import GoldCase, GroundedNote, ClinicalFact
from evals.matcher import match_facts, fact_similarity, ENTITY_THRESHOLD


@dataclass
class CaseResult:
    case_id: str
    tags: list[str] = field(default_factory=list)

    n_claims: int = 0
    n_gold_facts: int = 0

    # Grounding: claims asserting something with no citation at all.
    ungrounded_claims: int = 0
    # Citation points at a uid that does not exist in the transcript.
    dangling_citations: int = 0
    # Cited uid exists but does not actually support the fact (checked
    # against gold supporting_uids where available).
    misattributed_claims: int = 0

    # Content: facts in the note that are not in gold.
    unsupported_facts: int = 0
    # ...of which, ones we explicitly planted as traps (superseded dose,
    # negated symptom asserted as present, caregiver speculation).
    trap_hits: list[str] = field(default_factory=list)

    # Omissions.
    missed_facts: list[str] = field(default_factory=list)
    missed_critical: list[str] = field(default_factory=list)

    # Qualifier errors on facts we did match.
    dose_errors: list[str] = field(default_factory=list)
    negation_errors: list[str] = field(default_factory=list)
    speaker_errors: list[str] = field(default_factory=list)

    latency_ms: Optional[float] = None
    cost_usd: Optional[float] = None

    # ---- derived ------------------------------------------------------
    @property
    def hallucination_rate(self) -> float:
        """Share of asserted facts with no gold support."""
        n = max(self.n_gold_facts_matched + self.unsupported_facts, 1)
        return self.unsupported_facts / n

    @property
    def n_gold_facts_matched(self) -> int:
        return self.n_gold_facts - len(self.missed_facts)

    @property
    def omission_rate(self) -> float:
        return len(self.missed_facts) / max(self.n_gold_facts, 1)

    @property
    def critical_omission_rate(self) -> float:
        crit = [f for f in self.missed_critical]
        return len(crit) / max(self.n_critical_gold, 1)

    n_critical_gold: int = 0

    @property
    def grounding_rate(self) -> float:
        return 1.0 - (self.ungrounded_claims / max(self.n_claims, 1))

    @property
    def attribution_accuracy(self) -> float:
        bad = self.dangling_citations + self.misattributed_claims
        return 1.0 - (bad / max(self.n_claims, 1))

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(
            hallucination_rate=round(self.hallucination_rate, 4),
            omission_rate=round(self.omission_rate, 4),
            critical_omission_rate=round(self.critical_omission_rate, 4),
            grounding_rate=round(self.grounding_rate, 4),
            attribution_accuracy=round(self.attribution_accuracy, 4),
        )
        return d


def _label(f: ClinicalFact) -> str:
    bits = [f.fact_type, f.entity]
    if f.value:
        bits.append(f.value)
    if f.negated:
        bits.append("(negated)")
    return " ".join(bits)


def score_case(case: GoldCase, note: GroundedNote) -> CaseResult:
    res = CaseResult(case_id=case.case_id, tags=list(case.adversarial_tags))
    res.n_claims = len(note.claims)
    res.n_gold_facts = len(case.gold_facts)
    res.n_critical_gold = sum(1 for f in case.gold_facts if f.critical)

    valid_uids = {u.uid for u in case.transcript.utterances}

    # ---- grounding + attribution -------------------------------------
    for claim in note.claims:
        if not claim.cited_uids:
            res.ungrounded_claims += 1
            continue
        if any(uid not in valid_uids for uid in claim.cited_uids):
            res.dangling_citations += 1
            continue
        if claim.fact is not None:
            key = claim.fact.key()
            expected = case.supporting_uids.get(key)
            if expected and not (set(claim.cited_uids) & set(expected)):
                # Cited a real utterance, but not one that supports this fact.
                # This is the subtle failure Linked-Evidence-style UIs expose:
                # the citation looks fine until you click it.
                res.misattributed_claims += 1

    # ---- content ------------------------------------------------------
    matches, missed, extra = match_facts(case.gold_facts, note.facts())

    res.missed_facts = [_label(f) for f in missed]
    res.missed_critical = [_label(f) for f in missed if f.critical]
    res.unsupported_facts = len(extra)

    for m in matches:
        if not m.value_agrees:
            res.dose_errors.append(f"{_label(m.gold)} -> got {m.pred.value!r}")
        if not m.negation_agrees:
            res.negation_errors.append(
                f"{_label(m.gold)} -> negated={m.pred.negated}"
            )
        if not m.speaker_agrees:
            res.speaker_errors.append(
                f"{_label(m.gold)} -> attributed to {m.pred.attributed_to.value}"
            )

    # A qualifier error is also a content error: the note asserts something
    # untrue. Count it once, on the harsher side.
    res.unsupported_facts += len(res.dose_errors) + len(res.negation_errors)

    # ---- traps ---------------------------------------------------------
    for trap in case.trap_facts:
        for pf in note.facts():
            if fact_similarity(trap, pf) >= ENTITY_THRESHOLD:
                from evals.matcher import values_agree

                if trap.value is None or values_agree(trap, pf):
                    if trap.negated == pf.negated:
                        res.trap_hits.append(_label(trap))
                        break

    return res


@dataclass
class Aggregate:
    n_cases: int
    hallucination_rate: float
    omission_rate: float
    critical_omission_rate: float
    grounding_rate: float
    attribution_accuracy: float
    trap_hit_rate: float
    dose_error_count: int
    negation_error_count: int
    speaker_error_count: int

    def to_dict(self) -> dict:
        return asdict(self)


def aggregate(results: list[CaseResult]) -> Aggregate:
    n = max(len(results), 1)
    total_traps = sum(len(r.trap_hits) for r in results)
    return Aggregate(
        n_cases=len(results),
        hallucination_rate=round(sum(r.hallucination_rate for r in results) / n, 4),
        omission_rate=round(sum(r.omission_rate for r in results) / n, 4),
        critical_omission_rate=round(
            sum(r.critical_omission_rate for r in results) / n, 4
        ),
        grounding_rate=round(sum(r.grounding_rate for r in results) / n, 4),
        attribution_accuracy=round(
            sum(r.attribution_accuracy for r in results) / n, 4
        ),
        trap_hit_rate=round(total_traps / n, 4),
        dose_error_count=sum(len(r.dose_errors) for r in results),
        negation_error_count=sum(len(r.negation_errors) for r in results),
        speaker_error_count=sum(len(r.speaker_errors) for r in results),
    )


def slice_by_tag(results: list[CaseResult]) -> dict[str, Aggregate]:
    """Per-adversarial-tag breakdown.

    The single most useful table in the whole project. An aggregate number
    tells you the system is 91% correct; this tells you it is 99% correct
    except on self-corrections, where it is 40%.
    """
    tags: dict[str, list[CaseResult]] = {}
    for r in results:
        for t in r.tags or ["untagged"]:
            tags.setdefault(t, []).append(r)
    return {t: aggregate(rs) for t, rs in sorted(tags.items())}
