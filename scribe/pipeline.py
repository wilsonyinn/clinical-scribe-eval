"""extract -> generate -> verify.

Three model calls instead of one. That is a deliberate cost/latency tradeoff,
and the eval harness is what lets you defend it: run the one-call baseline and
the three-call pipeline through the same gold set and compare hallucination
rate against cost per note. Either answer is a good result; not knowing is not.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from scribe import prompts
from scribe.llm import LLMResponse, Provider, get_provider, parse_json
from scribe.schema import (
    Claim,
    ClinicalFact,
    GroundedNote,
    Speaker,
    Transcript,
)


@dataclass
class RunTrace:
    """Everything you need to debug one note after the fact."""

    case_id: str
    calls: list[LLMResponse] = field(default_factory=list)
    prompt_versions: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def latency_ms(self) -> float:
        return sum(c.latency_ms for c in self.calls)

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)


def _coerce_speaker(v: Optional[str]) -> Speaker:
    try:
        return Speaker(v or "unknown")
    except ValueError:
        return Speaker.UNKNOWN


def extract_facts(
    transcript: Transcript, provider: Provider, trace: RunTrace
) -> list[tuple[ClinicalFact, list[str], float, bool]]:
    """-> [(fact, cited_uids, confidence, needs_review)]"""
    resp = provider.complete(prompts.EXTRACT_SYSTEM, transcript.render())
    trace.calls.append(resp)
    trace.prompt_versions["extract"] = prompts.EXTRACT_VERSION

    out: list[tuple[ClinicalFact, list[str], float, bool]] = []
    try:
        data = parse_json(resp.text)
    except Exception as e:
        trace.errors.append(f"extract: unparseable JSON ({e})")
        return out

    valid = {u.uid for u in transcript.utterances}
    for raw in data.get("facts", []):
        try:
            fact = ClinicalFact(
                fact_type=raw["fact_type"],
                entity=raw["entity"],
                value=raw.get("value"),
                negated=bool(raw.get("negated", False)),
                attributed_to=_coerce_speaker(raw.get("attributed_to")),
                critical=bool(raw.get("critical", False)),
            )
        except Exception as e:
            trace.errors.append(f"extract: bad fact {raw!r} ({e})")
            continue
        cited = [u for u in raw.get("cited_uids", []) if u in valid]
        if len(cited) != len(raw.get("cited_uids", [])):
            # Worth surfacing rather than silently dropping: a model inventing
            # utterance ids is a distinct and diagnosable failure.
            trace.errors.append(f"extract: dangling citation on {raw.get('entity')!r}")
        out.append(
            (fact, cited, float(raw.get("confidence", 1.0)), bool(raw.get("needs_review")))
        )
    return out


def generate_note(
    transcript: Transcript,
    extracted: list[tuple[ClinicalFact, list[str], float, bool]],
    provider: Provider,
    trace: RunTrace,
) -> GroundedNote:
    payload = {
        "facts": [
            {
                "index": i,
                "fact_type": f.fact_type,
                "entity": f.entity,
                "value": f.value,
                "negated": f.negated,
                "attributed_to": f.attributed_to.value,
                "cited_uids": uids,
            }
            for i, (f, uids, _, _) in enumerate(extracted)
        ]
    }
    import json as _json

    resp = provider.complete(prompts.NOTE_SYSTEM, _json.dumps(payload, indent=2))
    trace.calls.append(resp)
    trace.prompt_versions["note"] = prompts.NOTE_VERSION

    claims: list[Claim] = []
    try:
        data = parse_json(resp.text)
    except Exception as e:
        trace.errors.append(f"note: unparseable JSON ({e})")
        return GroundedNote(case_id=transcript.case_id, claims=[], model=provider.name)

    for i, raw in enumerate(data.get("claims", [])):
        idx = raw.get("fact_index")
        fact = extracted[idx][0] if isinstance(idx, int) and 0 <= idx < len(extracted) else None
        conf = extracted[idx][2] if isinstance(idx, int) and 0 <= idx < len(extracted) else None
        claims.append(
            Claim(
                claim_id=raw.get("claim_id") or f"c{i}",
                section=raw.get("section", "subjective"),
                text=raw.get("text", ""),
                cited_uids=list(raw.get("cited_uids", [])),
                fact=fact,
                confidence=conf,
            )
        )
    return GroundedNote(case_id=transcript.case_id, claims=claims, model=provider.name)


def verify_note(
    transcript: Transcript, note: GroundedNote, provider: Provider, trace: RunTrace
) -> GroundedNote:
    """Second-pass check of each claim against only its cited spans.

    Showing the verifier *just* the cited text, not the whole transcript, is
    the point: it cannot rescue a bad citation by finding support elsewhere.
    """
    if not note.claims:
        return note

    blocks = []
    for c in note.claims:
        cited = [transcript.by_uid(u) for u in c.cited_uids]
        evidence = "\n".join(str(u) for u in cited if u) or "(no citation)"
        blocks.append(f"claim_id: {c.claim_id}\nclaim: {c.text}\nevidence:\n{evidence}\n")

    resp = provider.complete(prompts.VERIFY_SYSTEM, "\n---\n".join(blocks))
    trace.calls.append(resp)
    trace.prompt_versions["verify"] = prompts.VERIFY_VERSION

    try:
        verdicts = {v["claim_id"]: v for v in parse_json(resp.text).get("verdicts", [])}
    except Exception as e:
        trace.errors.append(f"verify: unparseable JSON ({e})")
        return note

    kept: list[Claim] = []
    queue: list[str] = []
    for c in note.claims:
        v = verdicts.get(c.claim_id)
        if v is None:
            queue.append(f"{c.claim_id}: no verdict returned")
            kept.append(c)
            continue
        c.verified = bool(v.get("supported"))
        c.verifier_reason = v.get("reason")
        conf = float(v.get("confidence", 0.0))
        c.confidence = conf
        if not c.verified or conf < prompts.REVIEW_THRESHOLD:
            # Route, do not delete. An omitted fact is also an error; the human
            # queue is where that tradeoff gets made explicitly instead of by
            # accident.
            queue.append(f"{c.claim_id}: {c.text} ({c.verifier_reason})")
        kept.append(c)

    note.review_queue = queue
    return note


def run_pipeline(
    transcript: Transcript, provider: Optional[Provider] = None
) -> tuple[GroundedNote, RunTrace]:
    provider = provider or get_provider()
    trace = RunTrace(case_id=transcript.case_id)
    t0 = time.perf_counter()
    extracted = extract_facts(transcript, provider, trace)
    note = generate_note(transcript, extracted, provider, trace)
    note = verify_note(transcript, note, provider, trace)
    if not trace.calls:
        trace.calls.append(LLMResponse(text="", model=provider.name))
    trace.calls[-1].latency_ms = trace.calls[-1].latency_ms or (
        (time.perf_counter() - t0) * 1000
    )
    return note, trace
