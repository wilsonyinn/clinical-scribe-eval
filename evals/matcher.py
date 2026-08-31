"""Matching predicted facts against gold facts.

This file is doing more work than it looks like. Every eval harness for
generative systems lives or dies on the matcher: too strict and you punish
"HTN" vs "hypertension", too loose and you score a hallucinated dose as
correct. The rules here are deliberately conservative and, importantly,
*inspectable* -- a human can read why two facts matched.

Nothing here calls an LLM. Deterministic metrics you can run in CI in two
seconds beat an LLM judge you run once a week.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterable, Optional

from scribe.schema import ClinicalFact

# --------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------

# Minimal clinical synonym table. In a real system this is RxNorm + SNOMED
# lookups; keeping it as a visible dict makes the eval auditable and makes the
# limitation obvious to a reviewer, which is better than hiding it.
SYNONYMS: dict[str, str] = {
    "htn": "hypertension",
    "high blood pressure": "hypertension",
    "dm2": "type 2 diabetes",
    "t2dm": "type 2 diabetes",
    "sob": "shortness of breath",
    "dyspnea": "shortness of breath",
    "cp": "chest pain",
    "n/v": "nausea and vomiting",
    "tylenol": "acetaminophen",
    "paracetamol": "acetaminophen",
    "advil": "ibuprofen",
    "motrin": "ibuprofen",
    "glucophage": "metformin",
    "prinivil": "lisinopril",
    "zestril": "lisinopril",
    "ventolin": "albuterol",
    "proventil": "albuterol",
}

_PUNCT = re.compile(r"[^\w\s/.-]")
_WS = re.compile(r"\s+")


def normalize_entity(text: str) -> str:
    t = _PUNCT.sub(" ", text.lower())
    t = _WS.sub(" ", t).strip()
    return SYNONYMS.get(t, t)


# Dose normalization: "10 mg", "10mg", "10 milligrams" -> ("10", "mg")
_DOSE = re.compile(
    r"(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>mg|mcg|g|ml|milligrams?|micrograms?|grams?|units?)",
    re.I,
)
_UNIT_CANON = {
    "milligram": "mg",
    "milligrams": "mg",
    "microgram": "mcg",
    "micrograms": "mcg",
    "gram": "g",
    "grams": "g",
    "unit": "units",
}

# Frequency normalization -- "bid" and "twice daily" must not count as a miss.
_FREQ = {
    "qd": "daily",
    "once daily": "daily",
    "once a day": "daily",
    "every day": "daily",
    "bid": "twice daily",
    "twice a day": "twice daily",
    "tid": "three times daily",
    "three times a day": "three times daily",
    "qhs": "at bedtime",
    "prn": "as needed",
}


def normalize_value(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    v = _WS.sub(" ", value.lower().strip())
    for k, canon in _FREQ.items():
        v = re.sub(rf"\b{re.escape(k)}\b", canon, v)
    parts: list[str] = []

    def _sub(m: re.Match) -> str:
        unit = m.group("unit").lower()
        unit = _UNIT_CANON.get(unit, unit)
        num = m.group("num").rstrip("0").rstrip(".") if "." in m.group("num") else m.group("num")
        return f"{num}{unit}"

    v = _DOSE.sub(_sub, v)
    parts.append(v)
    return _WS.sub(" ", " ".join(parts)).strip()


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------


@dataclass
class FactMatch:
    gold: ClinicalFact
    pred: ClinicalFact
    score: float
    value_agrees: bool
    negation_agrees: bool
    speaker_agrees: bool

    @property
    def is_correct(self) -> bool:
        """A match only counts as clinically correct if the qualifiers agree.

        Getting the drug right and the dose wrong is not a partial win in a
        clinical note -- it is arguably worse than omitting the drug, because
        it looks authoritative. Same for a flipped negation.
        """
        return self.value_agrees and self.negation_agrees


ENTITY_THRESHOLD = 0.86


def fact_similarity(a: ClinicalFact, b: ClinicalFact) -> float:
    if a.fact_type != b.fact_type:
        return 0.0
    return _similar(normalize_entity(a.entity), normalize_entity(b.entity))


def values_agree(gold: ClinicalFact, pred: ClinicalFact) -> bool:
    g, p = normalize_value(gold.value), normalize_value(pred.value)
    if g is None:
        # Gold does not constrain the value; anything the model adds is
        # unverifiable but not scored as wrong here. It will still show up as
        # an ungrounded claim if it has no citation.
        return True
    if p is None:
        return False
    if g == p:
        return True
    # Dose numbers must match exactly; only the surrounding wording is fuzzy.
    g_doses = {m.group(0) for m in _DOSE.finditer(g)}
    p_doses = {m.group(0) for m in _DOSE.finditer(p)}
    if g_doses and g_doses != p_doses:
        return False
    return _similar(g, p) >= 0.85


def match_facts(
    gold_facts: Iterable[ClinicalFact],
    pred_facts: Iterable[ClinicalFact],
) -> tuple[list[FactMatch], list[ClinicalFact], list[ClinicalFact]]:
    """Greedy best-first matching.

    Returns (matches, unmatched_gold [= omissions],
             unmatched_pred [= unsupported / extra]).
    """
    gold = list(gold_facts)
    pred = list(pred_facts)

    scored: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            s = fact_similarity(g, p)
            if s >= ENTITY_THRESHOLD:
                scored.append((s, gi, pi))
    scored.sort(reverse=True)

    used_g: set[int] = set()
    used_p: set[int] = set()
    matches: list[FactMatch] = []
    for s, gi, pi in scored:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        g, p = gold[gi], pred[pi]
        matches.append(
            FactMatch(
                gold=g,
                pred=p,
                score=s,
                value_agrees=values_agree(g, p),
                negation_agrees=g.negated == p.negated,
                speaker_agrees=(
                    g.attributed_to == p.attributed_to
                    or g.attributed_to.value == "unknown"
                ),
            )
        )

    missed = [g for i, g in enumerate(gold) if i not in used_g]
    extra = [p for i, p in enumerate(pred) if i not in used_p]
    return matches, missed, extra
