"""Tests for the matcher.

Testing the *evaluator* matters more than testing the pipeline. If the matcher
is wrong, every number you report is wrong, and you will chase model bugs that
do not exist. This is the part reviewers rarely see in candidate projects.
"""

from scribe.schema import ClinicalFact, Speaker
from evals.matcher import match_facts, normalize_entity, normalize_value, values_agree


def med(entity, value=None, negated=False, who=Speaker.PATIENT, critical=False):
    return ClinicalFact(
        fact_type="medication", entity=entity, value=value, negated=negated,
        attributed_to=who, critical=critical,
    )


def sx(entity, value=None, negated=False, who=Speaker.PATIENT):
    return ClinicalFact(
        fact_type="symptom", entity=entity, value=value, negated=negated,
        attributed_to=who,
    )


class TestNormalization:
    def test_synonyms_collapse(self):
        assert normalize_entity("HTN") == normalize_entity("hypertension")
        assert normalize_entity("Tylenol") == normalize_entity("acetaminophen")
        assert normalize_entity("SOB") == normalize_entity("shortness of breath")

    def test_dose_spacing_is_irrelevant(self):
        assert normalize_value("10 mg") == normalize_value("10mg")
        assert normalize_value("10 milligrams") == normalize_value("10mg")

    def test_frequency_abbreviations(self):
        assert normalize_value("bid") == normalize_value("twice a day")
        assert normalize_value("qd") == normalize_value("once daily")


class TestValueAgreement:
    def test_same_dose_different_wording_agrees(self):
        assert values_agree(med("lisinopril", "10mg daily"),
                            med("lisinopril", "10 mg once daily"))

    def test_wrong_dose_never_agrees(self):
        # The whole point. Fuzzy on words, exact on numbers.
        assert not values_agree(med("lisinopril", "10mg daily"),
                                med("lisinopril", "20mg daily"))

    def test_missing_value_when_gold_specifies_is_a_miss(self):
        assert not values_agree(med("lisinopril", "10mg daily"), med("lisinopril"))

    def test_unconstrained_gold_accepts_anything(self):
        assert values_agree(med("lisinopril"), med("lisinopril", "10mg"))


class TestMatching:
    def test_exact_match(self):
        m, missed, extra = match_facts([med("metformin", "500mg twice daily")],
                                       [med("metformin", "500 mg bid")])
        assert len(m) == 1 and not missed and not extra
        assert m[0].is_correct

    def test_omission_is_reported(self):
        gold = [med("metformin", "500mg"), med("lisinopril", "10mg")]
        _, missed, _ = match_facts(gold, [med("metformin", "500mg")])
        assert len(missed) == 1 and missed[0].entity == "lisinopril"

    def test_hallucinated_med_is_extra(self):
        _, _, extra = match_facts([med("metformin", "500mg")],
                                  [med("metformin", "500mg"), med("warfarin", "5mg")])
        assert len(extra) == 1 and extra[0].entity == "warfarin"

    def test_flipped_negation_matches_but_is_not_correct(self):
        m, _, _ = match_facts([sx("chest pain", negated=True)], [sx("chest pain")])
        assert len(m) == 1
        assert not m[0].negation_agrees
        assert not m[0].is_correct  # matched entity, wrong clinical meaning

    def test_wrong_speaker_is_flagged(self):
        m, _, _ = match_facts([sx("confusion", who=Speaker.CAREGIVER)],
                              [sx("confusion", who=Speaker.PATIENT)])
        assert not m[0].speaker_agrees

    def test_types_do_not_cross_match(self):
        # A symptom named "cough" must not satisfy a medication named "cough syrup".
        m, missed, extra = match_facts([med("cough syrup")], [sx("cough")])
        assert not m and len(missed) == 1 and len(extra) == 1

    def test_greedy_matching_is_one_to_one(self):
        gold = [med("aspirin", "81mg"), med("aspirin", "325mg")]
        pred = [med("aspirin", "81mg")]
        m, missed, extra = match_facts(gold, pred)
        assert len(m) == 1 and len(missed) == 1 and not extra
