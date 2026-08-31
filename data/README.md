# Gold data

`build_gold.py` generates `gold/*.json` through the Pydantic schema, so a typo in a
field name fails loudly at build time instead of silently scoring every note wrong.
CI regenerates and diffs these files; edit the generator, never the JSON.

## No PHI

Everything here is hand-written synthetic dialogue. Do not add real transcripts,
de-identified or otherwise.

## Growing the set

Six cases is a smoke test. To get to a real evaluation, scale each adversarial
category to ~10 cases and pull dialogue from public corpora rather than writing
more yourself — synthetic transcripts authored by the same model family under test
will flatter it.

- ACI-Bench — dialogue paired with clinical notes
- PriMock57 — 57 mock primary care consultations
- MTS-Dialog — dialogue/summary pairs

Label each new case with:
- `gold_facts` — everything a correct note must contain; mark the unsafe-to-lose ones `critical`
- `trap_facts` — plausible wrong answers (superseded doses, negated symptoms asserted as present)
- `supporting_uids` — which utterances legitimately support each fact, keyed by `fact_type:entity`
- `adversarial_tags` — what this case is designed to break; drives the per-failure-mode table
