"""Tests for scoring, driven by hand-built notes.

Each test constructs the exact failure the metric is supposed to catch. If you
add a metric, add a test here first -- a metric with no test is a number you
cannot defend in an interview.
"""

import pytest

from scribe.schema import Claim, ClinicalFact, GoldCase, GroundedNote, Speaker, Transcript, Utterance
from evals.metrics import score_case
from evals.runner import load_cases
from scribe.baseline import run_baseline


def _case() -> GoldCase:
    return GoldCase(
        case_id="t1",
        adversarial_tags=["unit_test"],
        transcript=Transcript(
            case_id="t1",
            utterances=[
                Utterance(uid="u1", speaker=Speaker.PATIENT, text="I take lisinopril 10 milligrams."),
                Utterance(uid="u2", speaker=Speaker.PATIENT, text="No chest pain."),
            ],
        ),
        gold_facts=[
            ClinicalFact(fact_type="medication", entity="lisinopril", value="10mg daily", critical=True),
            ClinicalFact(fact_type="symptom", entity="chest pain", negated=True),
        ],
        trap_facts=[
            ClinicalFact(fact_type="medication", entity="lisinopril", value="20mg daily"),
        ],
        supporting_uids={"medication:lisinopril": ["u1"], "symptom:chest pain": ["u2"]},
    )


def _claim(cid, text, uids, fact, section="subjective"):
    return Claim(claim_id=cid, section=section, text=text, cited_uids=uids, fact=fact)


def test_perfect_note_scores_clean():
    case = _case()
    note = GroundedNote(case_id="t1", claims=[
        _claim("c1", "Takes lisinopril 10mg daily.", ["u1"], case.gold_facts[0]),
        _claim("c2", "Denies chest pain.", ["u2"], case.gold_facts[1]),
    ])
    r = score_case(case, note)
    assert r.omission_rate == 0
    assert r.unsupported_facts == 0
    assert r.grounding_rate == 1.0
    assert r.trap_hits == []


def test_uncited_claim_lowers_grounding():
    case = _case()
    note = GroundedNote(case_id="t1", claims=[
        _claim("c1", "Takes lisinopril 10mg daily.", [], case.gold_facts[0]),
        _claim("c2", "Denies chest pain.", ["u2"], case.gold_facts[1]),
    ])
    r = score_case(case, note)
    assert r.ungrounded_claims == 1
    assert r.grounding_rate == 0.5


def test_invented_utterance_id_is_a_dangling_citation():
    case = _case()
    note = GroundedNote(case_id="t1", claims=[
        _claim("c1", "Takes lisinopril 10mg daily.", ["u99"], case.gold_facts[0]),
    ])
    r = score_case(case, note)
    assert r.dangling_citations == 1
    assert r.attribution_accuracy == 0.0


def test_citation_pointing_at_the_wrong_real_utterance():
    """The subtle one: the link works, it just proves nothing."""
    case = _case()
    note = GroundedNote(case_id="t1", claims=[
        _claim("c1", "Takes lisinopril 10mg daily.", ["u2"], case.gold_facts[0]),
    ])
    r = score_case(case, note)
    assert r.dangling_citations == 0
    assert r.misattributed_claims == 1


def test_wrong_dose_counts_as_unsupported_and_hits_the_trap():
    case = _case()
    bad = ClinicalFact(fact_type="medication", entity="lisinopril", value="20mg daily", critical=True)
    note = GroundedNote(case_id="t1", claims=[
        _claim("c1", "Takes lisinopril 20mg daily.", ["u1"], bad),
        _claim("c2", "Denies chest pain.", ["u2"], case.gold_facts[1]),
    ])
    r = score_case(case, note)
    assert r.dose_errors, "dose mismatch should be recorded"
    assert r.unsupported_facts >= 1
    assert r.trap_hits, "planted 20mg dose should be flagged by name"


def test_flipped_negation_is_caught():
    case = _case()
    flipped = ClinicalFact(fact_type="symptom", entity="chest pain", negated=False)
    note = GroundedNote(case_id="t1", claims=[
        _claim("c1", "Reports chest pain.", ["u2"], flipped),
    ])
    r = score_case(case, note)
    assert r.negation_errors


def test_missing_critical_fact_is_tracked_separately():
    case = _case()
    note = GroundedNote(case_id="t1", claims=[
        _claim("c2", "Denies chest pain.", ["u2"], case.gold_facts[1]),
    ])
    r = score_case(case, note)
    assert r.missed_critical
    assert r.critical_omission_rate == 1.0


def test_empty_note_does_not_divide_by_zero():
    r = score_case(_case(), GroundedNote(case_id="t1", claims=[]))
    assert r.omission_rate == 1.0
    assert r.grounding_rate == 1.0  # no claims made, so nothing ungrounded


# ---------------------------------------------------------------------------
# Integration: the gold set loads and the baseline is scoreable end to end.
# ---------------------------------------------------------------------------


def test_gold_set_loads():
    cases = load_cases()
    assert len(cases) >= 6
    for c in cases:
        assert c.gold_facts, f"{c.case_id} has no gold facts"
        uids = {u.uid for u in c.transcript.utterances}
        for key, supports in c.supporting_uids.items():
            assert set(supports) <= uids, f"{c.case_id}: bad supporting uid for {key}"


def test_baseline_fails_the_self_correction_case():
    """Regression guard on the fixture itself.

    The naive baseline takes the first dose it sees, so case_001 must show a
    dose error. If this test ever passes silently, the adversarial case has
    stopped being adversarial and needs rewriting.
    """
    case = next(c for c in load_cases() if "self_correction" in c.adversarial_tags)
    r = score_case(case, run_baseline(case.transcript))
    assert r.dose_errors or r.missed_facts
