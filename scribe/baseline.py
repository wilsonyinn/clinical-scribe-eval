"""A deliberately naive keyword scribe.

Two reasons this exists:

1. The harness runs end-to-end offline, in CI, with no API key. You should
   never be unable to test your evaluation code because you are out of credits.
2. It is the floor. Reporting "the LLM pipeline gets 4% hallucination" means
   nothing until you know what a dumb regex gets. Baselines are how you find
   out your expensive pipeline is only two points better than string matching.

It fails in exactly the ways the adversarial cases are built to catch --
first-dose-wins, negation-blind, speaker-blind -- which is what makes it a
useful fixture for testing the metrics themselves.
"""

from __future__ import annotations

import re

from scribe.schema import Claim, ClinicalFact, GroundedNote, Speaker, Transcript

DRUGS = [
    "lisinopril", "metformin", "atorvastatin", "aspirin", "ibuprofen",
    "acetaminophen", "tylenol", "hydrocortisone", "albuterol", "antihistamine",
]
SYMPTOMS = [
    "chest pain", "palpitations", "shortness of breath", "dizziness", "cough",
    "rash", "swelling", "confusion", "memory", "knee",
]
NEG_CUES = re.compile(r"\b(no|not|nothing|denies|never|without)\b", re.I)
DOSE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(mg|milligrams?|mcg|percent|%)?"
    r"(?:\s*(once|twice|three times)?\s*(?:a|per)?\s*(day|daily|night|morning))?",
    re.I,
)


def _dose_near(text: str, term: str) -> str | None:
    i = text.lower().find(term)
    if i == -1:
        return None
    window = text[i : i + 80]
    m = DOSE.search(window)
    return m.group(0).strip() if m else None


def run_baseline(transcript: Transcript) -> GroundedNote:
    claims: list[Claim] = []
    seen: set[str] = set()
    n = 0

    for utt in transcript.utterances:
        low = utt.text.lower()
        negated = bool(NEG_CUES.search(utt.text))

        for drug in DRUGS:
            if drug in low and f"med:{drug}" not in seen:
                seen.add(f"med:{drug}")  # first mention wins -> misses corrections
                n += 1
                claims.append(
                    Claim(
                        claim_id=f"c{n}",
                        section="plan" if utt.speaker == Speaker.CLINICIAN else "subjective",
                        text=f"Patient takes {drug}.",
                        cited_uids=[utt.uid],
                        fact=ClinicalFact(
                            fact_type="medication",
                            entity=drug,
                            value=_dose_near(utt.text, drug),
                            attributed_to=Speaker.PATIENT,  # speaker-blind
                        ),
                    )
                )

        for sym in SYMPTOMS:
            if sym in low and f"sx:{sym}" not in seen:
                seen.add(f"sx:{sym}")
                n += 1
                claims.append(
                    Claim(
                        claim_id=f"c{n}",
                        section="subjective",
                        text=f"Patient {'denies' if negated else 'reports'} {sym}.",
                        cited_uids=[utt.uid],
                        fact=ClinicalFact(
                            fact_type="symptom",
                            entity=sym,
                            # Utterance-level negation: wrong whenever one turn
                            # mixes a denial and a positive finding.
                            negated=negated,
                            attributed_to=Speaker.PATIENT,
                        ),
                    )
                )

    return GroundedNote(case_id=transcript.case_id, claims=claims, model="baseline-regex")
