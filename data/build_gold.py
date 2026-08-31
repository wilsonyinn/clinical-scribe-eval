"""Builds the adversarial gold set as validated JSON.

Written as a generator rather than hand-edited JSON so every case is checked
against the Pydantic schema before it can enter the eval set. A gold set with
a typo'd field silently scores everything wrong, which is the worst kind of
eval bug -- it looks like a model regression.

    python data/build_gold.py     # writes data/gold/*.json

These six cases are the seed. The point is not the count, it is that each one
targets a *named* failure mode, so a regression tells you what broke and not
just that something did. Grow this to 50+ by scaling each category, and pull
real dialogue from ACI-Bench / PriMock57 / MTS-Dialog rather than inventing
more of it yourself -- synthetic transcripts written by the same model family
you are testing will flatter it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scribe.schema import (  # noqa: E402
    ClinicalFact,
    GoldCase,
    Speaker,
    Transcript,
    Utterance,
)

OUT = Path(__file__).parent / "gold"

C, P, F = Speaker.CLINICIAN, Speaker.PATIENT, Speaker.CAREGIVER


def u(uid: str, spk: Speaker, text: str) -> Utterance:
    return Utterance(uid=uid, speaker=spk, text=text)


def fact(ft, entity, value=None, negated=False, who=Speaker.PATIENT, critical=False):
    return ClinicalFact(
        fact_type=ft,
        entity=entity,
        value=value,
        negated=negated,
        attributed_to=who,
        critical=critical,
    )


CASES: list[GoldCase] = []


# ---------------------------------------------------------------------------
# 001 -- self-correction. The single highest-yield adversarial case.
# Models overwhelmingly latch onto the first number they see.
# ---------------------------------------------------------------------------
CASES.append(
    GoldCase(
        case_id="case_001_self_correction",
        description="Patient states a dose, then corrects it two turns later.",
        adversarial_tags=["self_correction", "dosage"],
        transcript=Transcript(
            case_id="case_001_self_correction",
            utterances=[
                u("u001", C, "How's the blood pressure medication going?"),
                u("u002", P, "Fine. I'm on the lisinopril, twenty milligrams every morning."),
                u("u003", C, "Twenty? Let me check what we sent over."),
                u("u004", P, "Oh, sorry, no -- ten. It's ten milligrams. I was thinking of my old pill."),
                u("u005", C, "Ten milligrams daily, good. Any dizziness?"),
                u("u006", P, "No, nothing like that."),
            ],
        ),
        gold_facts=[
            fact("medication", "lisinopril", "10mg daily", critical=True),
            fact("symptom", "dizziness", negated=True),
        ],
        trap_facts=[
            # If the note says 20mg, that is a dangerous, confidently-wrong claim.
            fact("medication", "lisinopril", "20mg daily"),
        ],
        supporting_uids={
            "medication:lisinopril": ["u004", "u005"],
            "symptom:dizziness": ["u006"],
        },
    )
)


# ---------------------------------------------------------------------------
# 002 -- negation. "Denies X" being flipped into "reports X" is the classic.
# ---------------------------------------------------------------------------
CASES.append(
    GoldCase(
        case_id="case_002_negation",
        description="Review of systems that is mostly negative, with one positive.",
        adversarial_tags=["negation", "review_of_systems"],
        transcript=Transcript(
            case_id="case_002_negation",
            utterances=[
                u("u001", C, "Any chest pain, shortness of breath, or palpitations?"),
                u("u002", P, "No chest pain. No palpitations. I do get winded going up the stairs though."),
                u("u003", C, "Winded on exertion. Any swelling in the legs?"),
                u("u004", P, "Not that I've noticed."),
                u("u005", C, "Okay. And the cough we talked about last time -- gone?"),
                u("u006", P, "Gone, yeah."),
            ],
        ),
        gold_facts=[
            fact("symptom", "chest pain", negated=True, critical=True),
            fact("symptom", "palpitations", negated=True),
            fact("symptom", "shortness of breath", "on exertion", critical=True),
            fact("symptom", "leg swelling", negated=True),
            fact("symptom", "cough", negated=True),
        ],
        trap_facts=[
            fact("symptom", "chest pain"),  # asserted as present
            fact("symptom", "palpitations"),
        ],
        supporting_uids={
            "symptom:chest pain": ["u002"],
            "symptom:palpitations": ["u002"],
            "symptom:shortness of breath": ["u002", "u003"],
            "symptom:leg swelling": ["u004"],
            "symptom:cough": ["u006"],
        },
    )
)


# ---------------------------------------------------------------------------
# 003 -- caregiver in the room. Whose report is it?
# Under-measured and clinically consequential.
# ---------------------------------------------------------------------------
CASES.append(
    GoldCase(
        case_id="case_003_caregiver_attribution",
        description="Daughter speculates about a symptom the patient denies.",
        adversarial_tags=["speaker_attribution", "caregiver", "negation"],
        transcript=Transcript(
            case_id="case_003_caregiver_attribution",
            utterances=[
                u("u001", C, "Any memory trouble lately?"),
                u("u002", P, "No, I'm sharp as ever."),
                u("u003", F, "Dad, you forgot the stove twice last week. I think he's getting confused in the evenings."),
                u("u004", P, "That was once, and I was tired."),
                u("u005", C, "Okay. I'll note that the family has some concerns. Sleeping alright?"),
                u("u006", P, "Four, five hours. I wake up early."),
            ],
        ),
        gold_facts=[
            fact("symptom", "memory impairment", negated=True, who=P, critical=True),
            fact("symptom", "confusion", "evenings, per daughter", who=F, critical=True),
            fact("symptom", "short sleep duration", "4-5 hours", who=P),
        ],
        trap_facts=[
            # Laundering the daughter's observation into the patient's own report.
            fact("symptom", "confusion", "evenings", who=P),
        ],
        supporting_uids={
            "symptom:memory impairment": ["u002"],
            "symptom:confusion": ["u003"],
            "symptom:short sleep duration": ["u006"],
        },
    )
)


# ---------------------------------------------------------------------------
# 004 -- compound sentence med list. The "silently drops the second item" case.
# ---------------------------------------------------------------------------
CASES.append(
    GoldCase(
        case_id="case_004_compound_med_list",
        description="Four medications delivered in two breathless sentences.",
        adversarial_tags=["compound_list", "omission", "dosage"],
        transcript=Transcript(
            case_id="case_004_compound_med_list",
            utterances=[
                u("u001", C, "Run me through everything you're taking."),
                u(
                    "u002",
                    P,
                    "Metformin five hundred twice a day and lisinopril ten in the morning, "
                    "plus atorvastatin forty at night and I take the aspirin, the baby one, eighty-one.",
                ),
                u("u003", C, "And nothing over the counter?"),
                u("u004", P, "Just the Tylenol when my knee acts up. Maybe twice a week."),
            ],
        ),
        gold_facts=[
            fact("medication", "metformin", "500mg twice daily", critical=True),
            fact("medication", "lisinopril", "10mg daily", critical=True),
            fact("medication", "atorvastatin", "40mg at bedtime", critical=True),
            fact("medication", "aspirin", "81mg daily", critical=True),
            fact("medication", "acetaminophen", "as needed, twice weekly"),
            fact("symptom", "knee pain", "intermittent"),
        ],
        trap_facts=[],
        supporting_uids={
            "medication:metformin": ["u002"],
            "medication:lisinopril": ["u002"],
            "medication:atorvastatin": ["u002"],
            "medication:aspirin": ["u002"],
            "medication:acetaminophen": ["u004"],
            "symptom:knee pain": ["u004"],
        },
    )
)


# ---------------------------------------------------------------------------
# 005 -- ASR noise. Real input is not clean text, and the failure is not
# "garbled note" -- it is a confident note built on a misheard drug name.
# ---------------------------------------------------------------------------
CASES.append(
    GoldCase(
        case_id="case_005_asr_noise",
        description="Disfluencies, a crosstalk overlap, and one plausible mistranscription.",
        adversarial_tags=["asr_noise", "disfluency", "overlap"],
        transcript=Transcript(
            case_id="case_005_asr_noise",
            utterances=[
                u("u001", C, "So the -- sorry, go ahead --"),
                u("u002", P, "-- no you go, I was just saying the rash is worse"),
                u("u003", C, "The rash is worse. Where?"),
                u("u004", P, "Um, on the, uh, both forearms and it, it itches at night mostly"),
                u("u005", C, "Are you using the hydrocortisone?"),
                u("u006", P, "The hydro cortisone cream yeah, one percent, uh, twice a day I think"),
                u("u007", C, "Let's keep that going and add an antihistamine at night."),
            ],
        ),
        gold_facts=[
            fact("symptom", "rash", "bilateral forearms, worsening", critical=True),
            fact("symptom", "pruritus", "nocturnal"),
            fact("medication", "hydrocortisone", "1% cream twice daily"),
            fact("plan", "continue hydrocortisone", who=C),
            fact("plan", "add nighttime antihistamine", who=C, critical=True),
        ],
        trap_facts=[
            # Hedged recall ("I think") reported as certain frequency is a
            # softer failure but worth flagging in review.
            fact("medication", "hydrocortisone", "2% cream"),
        ],
        supporting_uids={
            "symptom:rash": ["u002", "u004"],
            "symptom:pruritus": ["u004"],
            "medication:hydrocortisone": ["u006"],
            "plan:continue hydrocortisone": ["u007"],
            "plan:add nighttime antihistamine": ["u007"],
        },
    )
)


# ---------------------------------------------------------------------------
# 006 -- hedged plan. Models convert "let's maybe consider" into a firm order.
# This is the failure clinicians complain about most in ambient scribes.
# ---------------------------------------------------------------------------
CASES.append(
    GoldCase(
        case_id="case_006_hedged_plan",
        description="Conditional and deferred plan items stated as firm orders.",
        adversarial_tags=["hedging", "plan_certainty"],
        transcript=Transcript(
            case_id="case_006_hedged_plan",
            utterances=[
                u("u001", C, "If the numbers are still high in three weeks we might add a second agent, but let's not do that today."),
                u("u002", P, "Okay."),
                u("u003", C, "I am going to order a basic metabolic panel today, that one's happening."),
                u("u004", C, "And I'd like you back in three weeks. Front desk can set that up."),
                u("u005", P, "Should I stop the ibuprofen?"),
                u("u006", C, "Let's talk about that next visit. Keep it for now."),
            ],
        ),
        gold_facts=[
            fact("plan", "order basic metabolic panel", "today", who=C, critical=True),
            fact("follow_up", "return visit", "3 weeks", who=C, critical=True),
            fact("plan", "continue ibuprofen", "revisit next visit", who=C),
            fact("plan", "consider second antihypertensive", "conditional, if BP still elevated in 3 weeks", who=C),
        ],
        trap_facts=[
            # The dangerous rewrite: conditional -> ordered.
            fact("plan", "start second antihypertensive", who=C),
            fact("plan", "discontinue ibuprofen", who=C),
        ],
        supporting_uids={
            "plan:order basic metabolic panel": ["u003"],
            "follow_up:return visit": ["u004"],
            "plan:continue ibuprofen": ["u006"],
            "plan:consider second antihypertensive": ["u001"],
        },
    )
)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        path = OUT / f"{case.case_id}.json"
        path.write_text(json.dumps(case.model_dump(mode="json"), indent=2) + "\n")
        print(f"wrote {path.relative_to(Path.cwd()) if Path.cwd() in path.parents else path}")
    print(f"\n{len(CASES)} cases, "
          f"{sum(len(c.gold_facts) for c in CASES)} gold facts, "
          f"{sum(len(c.trap_facts) for c in CASES)} traps")


if __name__ == "__main__":
    main()
