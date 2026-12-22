# Shopping Copilot

**TechJam 2026, Track 4: AI Conversational Search and Recommendations.** Solo entry, built in three days. [Video demo (4:15)](https://www.youtube.com/watch?v=zikCLpdfRzk)

A multi-turn agent that finds one hidden product in a frozen 50,000-item Amazon
catalog within ten turns, and a second benchmark, built specifically to find out
whether that agent understands anything at all.

> **Post-deadline note.** The submission closed on 1 September 2026. Since then only
> this README has changed, plus housekeeping (a `LICENSE` file and removing an empty
> file). No code, data, results or other documents were touched. A later review of
> the experiments found that some conclusions in the submitted documents were too
> strong. They are corrected here under [Corrections](#corrections), and where
> [`docs/report.md`](docs/report.md) or [`NOTES.md`](NOTES.md) disagree with this
> page, this page is right.

---

## The short version

The organiser publishes the evaluator, so it was read before any code was written.
The "customer" in it is not a language model. It is a deterministic program that
derives everything it will ever say from the target product's own metadata, then
quotes those strings back at you.

That reframes the task. A high score against a shopper who quotes catalog text
proves string matching, not understanding. So two things were built: an agent that
maxes the official benchmark, and a second benchmark to find out whether that score
meant anything.

It largely did not. **The same agent scores 0.9746 against the official evaluator
and 0.348 against a language-model customer instructed never to quote the listing.**
Everything after that point was driven by the second number.

---

## Results

Against the organiser's evaluator, 200 public sessions:

| | TechnicalScore | HitRate@10 | MRR | MTTC |
|---|---|---|---|---|
| organiser weak-BM25 reference | 0.1067 | 0.125 | 0.068 | 9.81 |
| **submitted agent** | **0.9746** | **1.000** | **0.988** | **2.095** |

The submitted configuration runs on the Python standard library alone: no
third-party package, no model file, no network call, no credential, zero tokens,
about half a millisecond per turn. Verified with a stock Python 3.12
interpreter and no credentials, once the catalog is in place.

Against the language-model customer, 120 sessions stratified over six shopping
scenarios and five writing styles, adding one component at a time:

| configuration | score | gain (95% interval) |
|---|---|---|
| lexical only, as submitted | 0.3479 | |
| + LLM slot extraction | 0.5453 | +0.197 (0.105 to 0.290) |
| + dense retrieval | 0.7054 | +0.156 (0.083 to 0.227) |
| **+ listwise rerank, showing two products when it overrules retrieval** | **0.7903** | +0.092 (0.026 to 0.155) |
| **all three together** | | **+0.442 (0.356 to 0.526)** |

Gains are paired by session, with bootstrap intervals over sessions. The one session
that aborted in the dense run is left out of the pairs that use it, so those gains
differ slightly from the difference between the two scores.

The two benchmarks pull in opposite directions: the full configuration scores 0.8740
on the official evaluator, 0.10 below the submitted one. The lexical agent was
submitted because the rules score entries with the published evaluator.

---

## The design

A **structured frame**, not a transcript. A sticky product-type slot that must be
*contradicted* rather than outvoted, accumulating attributes, and subtracting
negatives. An earlier bag-of-words version drifted badly: 17 of 24 sessions
collapsed into the catalog's largest category while the customer typed *"I want
shoes, not shirts!"*. Making type a slot stops a few stray words from outvoting what
the shopper asked for, although the slot can still be filled wrongly.

Four retrieval routes (stated category, catalog-mined vocabulary, rare-term
lexical, and dense embeddings) are fused into one reranker, with an optional listwise
tier above it. Full diagram and component detail in
[`submission/README.md`](submission/README.md).

**On asking questions.** The simulator acts only on `ask_attribute` and never reads
the question text, and the open probe `other` matches *any* undisclosed requirement
while a named attribute matches only its own type. The optimal questioning policy
against this evaluator is therefore a constant. Four attempts at something more
adaptive (an entropy planner, contrastive questions, rescue gating, adaptive
widening) all scored lower in the experiments below, so none of them shipped.

---

## What was tried and rejected

Each idea was run once on 60 sessions (59 where one aborted) and dropped when it did
not beat the configuration it was added to:

| idea | change in score (95% interval) | likely cause |
|---|---|---|
| contrastive questions every turn | -0.055 (-0.167 to 0.054) | extracts less per turn than the open probe |
| rescue-gated questions | -0.061 (-0.146 to 0.019) | fires after the pool has already drifted |
| adaptive slate widening | -0.034 (-0.099 to 0.028) | spends rank to buy coverage already held |
| cross-encoder rerank, first blend | -0.047 (-0.111 to 0.016) | rescores rather than promotes |
| cross-encoder rerank, corrected blend | -0.015 (-0.087 to 0.057) | same |
| entropy question planner | -0.011 (-0.075 to 0.054) | optimised splits over a pool that was drifting |

**Every interval includes zero.** These runs are too small to show that the ideas hurt.
They show only that none gave a clear gain, which was enough reason not to ship them.

The full record is in [`NOTES.md`](NOTES.md), and [`results/`](results/README.md)
holds the per-session transcripts behind every number.

---

## Corrections

Problems found after the deadline, all in the submitted documents or code:

- **Dense retrieval was given too much credit.** The submitted tier table compares the
  lexical agent (0.3479) with "+ dense retrieval" (0.7054), but that second run also
  used LLM slot extraction. Dense retrieval alone accounts for about +0.16. Lexical
  extraction with dense retrieval was never measured against the LLM customer.
- **The "holdout validation" is not a holdout.** It scores two halves of the same 200
  sessions the agent was tuned on, so it shows stability, not generalisation. The
  quoted 0.9748 and 0.9700 also belong to the dense configuration, not the submitted one.
- **"Select from 30" was not a valid test.** The caller passes the reranker only ten
  candidates, so the -0.020 result says nothing about a wider pool.
- **The disagreement hedge works differently from its description.** When the reranker
  overrules retrieval, it shows the reranker's first and second picks, not its pick
  and retrieval's leader.
- **The same model plays both sides.** `gemini-3.5-flash-lite` is the simulated customer
  and also the agent's extractor and reranker, which may flatter the full configuration.
- **There are no unit tests for the agent.** `tests/` covers the organiser's evaluator only.

---

## Reproduce

Python 3.10+. The submitted configuration needs the standard library and nothing else.
The catalog is too large for git, so fetch it from the organiser's release first (19 MB):

```bash
curl -L https://github.com/TechJam2026/techjam-conversational-search/releases/download/participant-kit/catalog.jsonl.gz | gunzip > data/catalog.jsonl
python3 -m evaluator.local_evaluator
```

Writes `results.json` and prints TechnicalScore 0.9746. The adversarial benchmark
needs a model credential and is documented in [`docs/report.md`](docs/report.md) §4.

---

## Repository map

```text
submission/          the graded bundle: agent.py, src/, empty requirements.txt
docs/report.md       the full technical report, 11 sections
NOTES.md             the complete experimental record, in order, including failures
results/             every number in every document, with per-session transcripts
tools/               diagnostics: scorecards, sweeps, audits, funnel instrumentation
sim/                 the adversarial LLM-customer benchmark (development only)
src/                 agent implementation
```

Start with [`docs/report.md`](docs/report.md) for the argument, `NOTES.md` for the
evidence, [`submission/README.md`](submission/README.md) for the build.

---

## Provenance

Built on the organiser's participant kit. `evaluator/`, `data/` and the `docs/`
specification files are theirs and are unmodified. The evaluator in particular was
never edited, since the reported score depends on it being the published one.
`starter/agent.py` was replaced with a wrapper around this agent, and the original
baseline is kept as `starter/agent_baseline.py`. The catalog and sessions derive from Amazon Reviews 2023 by McAuley
Lab, UCSD; see [`DATA_ATTRIBUTION.md`](DATA_ATTRIBUTION.md).

The agent never reads `ground_truth`. Private-label and target-pool reconstruction
were available and deliberately not attempted; see [`docs/report.md`](docs/report.md) §10.
