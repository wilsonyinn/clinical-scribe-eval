# Grounded Clinical Scribe — Evaluation Harness

An ambient clinical scribe where **every sentence in the generated note cites the
transcript utterances that support it**, plus the evaluation harness that measures
whether those citations actually hold up.

The scribe is the demo. The harness is the project.

---

## Why this exists

Ambient documentation systems fail in ways that generic LLM metrics cannot see. A
note can score well on ROUGE while stating a superseded medication dose with total
confidence. So this repo measures the things a clinician would actually catch:

| metric | question it answers |
|---|---|
| **hallucination rate** | what fraction of asserted facts have no support in the transcript? |
| **omission rate** | what did the note drop? (tracked separately for *critical* facts) |
| **grounding rate** | what fraction of claims carry any citation at all? |
| **attribution accuracy** | do the citations point at utterances that actually support the claim? |
| **trap hit rate** | did the note assert one of the plausible-but-wrong facts we planted? |
| **dose / negation / speaker errors** | the three qualifier errors that change clinical meaning |

Every metric is deterministic and runs in under a second. No LLM judge in the
critical path — an eval you cannot run on every commit is not an eval.

---

## Current results

Offline baseline, the naive keyword scribe in `scribe/baseline.py`:

```
## Eval: baseline-regex  (6 cases)

| metric                 | value  |
|------------------------|--------|
| hallucination rate     | 71.1%  |
| omission rate          | 49.4%  |
| critical omission rate | 41.7%  |
| grounding rate         | 100.0% |
| attribution accuracy   | 64.4%  |
| trap hits / case       | 0.33   |

Qualifier errors: 9 dose, 5 negation, 0 speaker.
```

Note the shape of that: **grounding is 100% while attribution is 64%.** The baseline
cites something for every claim, and a third of those citations do not support what
the sentence says. That gap is the entire argument for verifying links rather than
counting them, and it is invisible to any metric that only asks "is there a citation."

One more thing the harness makes obvious: run it against the no-op offline provider and
hallucination rate is a perfect **0.0%**, because a system that asserts nothing can never
assert something false. Omission is 100%. Any single metric here is trivially gameable —
they only mean something read together, which is why the report never prints one alone.

Replace the baseline with the LLM pipeline and diff:

```bash
python scripts/run_eval.py --system pipeline --compare baseline
```

---

## The failure modes, and why these six cases

The gold set is small on purpose and adversarial on purpose. Each case targets a named
failure mode, so a regression tells you *what* broke:

| case | tag | what it breaks |
|---|---|---|
| `case_001` | `self_correction` | "twenty — sorry, ten milligrams". Models latch onto the first number. |
| `case_002` | `negation` | A mostly-negative review of systems with one positive buried in it. |
| `case_003` | `speaker_attribution` | A daughter reports confusion the patient denies. Whose fact is it? |
| `case_004` | `compound_list` | Four meds in two breathless sentences. The second item silently disappears. |
| `case_005` | `asr_noise` | Disfluencies, crosstalk, hedged recall ("1%, twice a day I think"). |
| `case_006` | `hedging` | "We *might* add a second agent" becoming an order. The complaint clinicians voice most. |

Each case also carries **trap facts** — plausible wrong answers, like the superseded
20mg dose. A hallucination you predicted and named is worth ten you merely counted.

---

## Architecture

```
transcript (diarized, utterance ids)
   │
   ├─ extract    structured facts + citations   ← "last statement wins", negation preserved
   ├─ generate   SOAP claims, citations carried forward
   └─ verify     each claim vs ONLY its cited spans   ← cannot rescue a bad citation
        │
        ├─ verified + confident → note
        └─ else                 → human review queue
```

The verifier sees only the cited utterances, never the whole transcript. That is the
design decision that makes the check meaningful: it cannot find support somewhere else
and paper over a wrong link.

Low-confidence claims are **routed, not deleted**. Dropping an uncertain fact is also an
error — the review queue is where that tradeoff gets made explicitly.

---

## Layout

```
scribe/
  schema.py      Pydantic model: Utterance, ClinicalFact, Claim, GroundedNote, GoldCase
  prompts.py     versioned prompts (version strings land in the eval report)
  llm.py         thin provider seam + cost/latency accounting + lenient JSON parsing
  pipeline.py    extract → generate → verify, with a full RunTrace
  baseline.py    naive keyword scribe: the floor, and the offline CI fixture
evals/
  matcher.py     clinical normalization + fact matching (the part that must be right)
  metrics.py     the metrics above, per case and aggregated, sliced by failure mode
  runner.py      system-agnostic runner + CI regression gate
  report.py      markdown report
data/
  build_gold.py  generates the gold set through the schema, so it cannot go stale
tests/           24 tests, mostly of the evaluator itself
```

**The matcher is tested harder than the pipeline.** If the matcher is wrong, every number
in this README is wrong and you will spend a week chasing model bugs that do not exist.

---

## Running it

```bash
pip install -r requirements.txt
python data/build_gold.py             # regenerate gold set
pytest -q                             # 24 tests, no API key needed
python scripts/run_eval.py --system baseline

export ANTHROPIC_API_KEY=...
python scripts/run_eval.py --system pipeline --compare baseline --gate
```

`--gate` exits nonzero when a threshold is breached, which is what `.github/workflows/eval.yml`
runs on every PR. A prompt change that raises the hallucination rate fails CI like a
broken test, because that is what it is.

---

## Data and safety

No PHI, ever. The seed transcripts here are hand-written synthetic dialogue. To scale the
gold set, pull from public research corpora rather than generating more yourself —
synthetic transcripts written by the same model family you are testing will flatter it:

- **ACI-Bench** — doctor-patient dialogue paired with clinical notes, built for exactly this task
- **PriMock57** — 57 mock primary care consultations with audio and transcripts
- **MTS-Dialog** — short dialogue/summary pairs

---

## What I'd build next

Honest list, in priority order:

1. **Inter-annotator agreement on the gold set.** One person's labels are one person's
   opinion. Two clinicians labeling 20 cases gives a ceiling to compare the model against.
2. **RxNorm / SNOMED normalization** to replace the hand-written synonym dict in
   `matcher.py`. The dict is visible and auditable, but it does not scale past a demo.
3. **Calibration of the review threshold.** Sweep it against the gold set and plot the
   precision/recall of the human queue — what fraction of real errors get caught per
   minute of clinician review time. That curve is the actual product decision.
4. **Streaming.** The current pipeline is three sequential calls on a full transcript;
   real ambient capture is incremental.
5. **Tracing.** `RunTrace` collects latency, cost, and prompt versions per run but does not
   yet export to Langfuse or OTel.

## Known limitations

- Six gold cases is a smoke test, not an evaluation. The infrastructure scales; the labels
  are the bottleneck, which is the honest situation for every eval effort I have read about.
- Fact matching is string-similarity based, so it will under-count paraphrases that a
  clinician would accept.
- The verifier is the same model family as the generator, which correlates their errors.
  Cross-family verification is a cheap experiment I have not run yet.
