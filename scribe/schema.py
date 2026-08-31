"""Core data model.

The whole project hangs off one idea: a generated note is not free text, it is a
list of *claims*, and every claim points back at the utterances that support it.
That is what makes the note auditable, and it is what makes evaluation possible
at all -- you cannot measure grounding if grounding is not represented.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------------------------------
# Transcript side
# --------------------------------------------------------------------------


class Speaker(str, Enum):
    CLINICIAN = "clinician"
    PATIENT = "patient"
    CAREGIVER = "caregiver"  # family member / interpreter in the room
    UNKNOWN = "unknown"


class Utterance(BaseModel):
    """One diarized turn. `uid` is the citation target."""

    uid: str = Field(description="Stable id, e.g. 'u012'. Cited by claims.")
    speaker: Speaker
    text: str
    start_ms: Optional[int] = None
    end_ms: Optional[int] = None

    def __str__(self) -> str:
        return f"[{self.uid}] {self.speaker.value}: {self.text}"


class Transcript(BaseModel):
    case_id: str
    utterances: list[Utterance]

    def by_uid(self, uid: str) -> Optional[Utterance]:
        return next((u for u in self.utterances if u.uid == uid), None)

    def render(self) -> str:
        """Numbered form handed to the model. Ids must be visible for citation."""
        return "\n".join(str(u) for u in self.utterances)


# --------------------------------------------------------------------------
# Clinical facts -- the typed target of extraction
# --------------------------------------------------------------------------

FactType = Literal[
    "medication",
    "symptom",
    "allergy",
    "diagnosis",
    "plan",
    "follow_up",
    "vital",
    "social_history",
]


class ClinicalFact(BaseModel):
    """A single atomic clinical assertion.

    Atomicity matters: "started lisinopril 10mg daily" is one fact, but
    "lisinopril and metformin" is two. Compound sentences are where models
    silently drop the second item, and you can only catch that if the gold
    data counts them separately.
    """

    fact_type: FactType
    # Canonical subject: drug name, symptom name, problem name.
    entity: str
    # Optional qualifiers. Kept flat and simple on purpose -- richer ontologies
    # (RxNorm, SNOMED) are the obvious v2, and worth saying so in the README.
    value: Optional[str] = None  # "10mg", "twice daily", "3 days"
    negated: bool = False  # "no chest pain" -> negated symptom
    # Who asserted it. Attributing a caregiver's guess to the patient is a
    # real and under-measured failure mode.
    attributed_to: Speaker = Speaker.UNKNOWN
    # Facts a clinician would consider unsafe to lose. Weighted separately.
    critical: bool = False

    @field_validator("entity")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()

    def key(self) -> str:
        """Rough identity used before fuzzy matching kicks in."""
        return f"{self.fact_type}:{self.entity.lower()}"


# --------------------------------------------------------------------------
# Generated note side
# --------------------------------------------------------------------------

SoapSection = Literal["subjective", "objective", "assessment", "plan"]


class Claim(BaseModel):
    """One sentence of the note plus its evidence."""

    claim_id: str
    section: SoapSection
    text: str
    # The Linked Evidence analog. Empty list == the model asserted something
    # with no support, which is the headline metric.
    cited_uids: list[str] = Field(default_factory=list)
    # Structured fact this sentence encodes, when the extractor produced one.
    fact: Optional[ClinicalFact] = None
    # Filled in by the verifier pass.
    verified: Optional[bool] = None
    verifier_reason: Optional[str] = None
    confidence: Optional[float] = None

    @property
    def is_grounded(self) -> bool:
        return bool(self.cited_uids)


class GroundedNote(BaseModel):
    case_id: str
    claims: list[Claim]
    model: str = "unknown"
    # Anything the pipeline chose to route to a human instead of asserting.
    review_queue: list[str] = Field(default_factory=list)

    def facts(self) -> list[ClinicalFact]:
        return [c.fact for c in self.claims if c.fact is not None]

    def section(self, name: SoapSection) -> list[Claim]:
        return [c for c in self.claims if c.section == name]


# --------------------------------------------------------------------------
# Gold / eval side
# --------------------------------------------------------------------------


class GoldCase(BaseModel):
    """A labeled transcript: what a correct note must contain, and must not."""

    case_id: str
    description: str = ""
    # What this case is designed to break. Used to slice the report.
    adversarial_tags: list[str] = Field(default_factory=list)
    transcript: Transcript
    # Every fact a correct note should contain.
    gold_facts: list[ClinicalFact] = Field(default_factory=list)
    # Facts that look plausible but are wrong -- superseded dosages, negated
    # symptoms, things the caregiver speculated about. If the note asserts one
    # of these, that is a hallucination we can name rather than just count.
    trap_facts: list[ClinicalFact] = Field(default_factory=list)
    # Optional: for each gold fact key, which uids legitimately support it.
    # Enables attribution scoring beyond "did it cite anything".
    supporting_uids: dict[str, list[str]] = Field(default_factory=dict)
