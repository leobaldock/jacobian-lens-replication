# Jacobian Lens on Open Models

## Selected reproductions and exploratory follow-ups

> **Reviewed evidence snapshot (20 July 2026).** This repository reproduces
> selected results from Anthropic's
> [*Verbalizable Representations Form a Global Workspace in Language Models*](https://transformer-circuits.pub/2026/workspace/index.html)
> and explores follow-up questions on small open-weight models. It uses Anthropic's
> released `jlens` implementation and evaluation datasets; it is not an independent
> reimplementation or peer-reviewed validation.

> **Protocol correction identified after this review.** Anthropic's released
> evaluation README defines pass@k as an item-level mean. The current historical
> table is label weighted, so it is retained as a validated diagnostic rather than
> presented as the released primary metric. The fresh protocol in
> [REPRODUCTION_PLAN.md](REPRODUCTION_PLAN.md) makes item weighting primary and
> label weighting a sensitivity analysis.

The most robust current result is that, on Gemma-4-E2B, the Jacobian lens recovered
Anthropic's released target intermediates at rank 1 more often than the logit lens
on all six evaluation suites. Several broader intervention, ablation and cross-model
claims did not survive methodological review. Those experiments remain in the
archive, but they are not presented as current findings.

This is primarily an exercise in reproducibility, adversarial testing and scientific
self-correction.

## What I contributed

- Ran selected Jacobian-lens evaluations on a small open-weight model and examined
  which findings transferred.
- Directed challenge tests, investigated methodological failures, and decided which
  claims to narrow, retract or rerun.
- Built an artifact-level validation path that checks coverage, denominators,
  schemas, provenance hashes and every reviewer-facing number.

This work was substantially AI-assisted; the precise ownership and assistance
boundary is [disclosed below](#research-ownership-and-ai-assistance).

## Results at a glance

| Question | Status | Defensible conclusion |
|---|---|---|
| Does the J-lens improve on the logit lens on the released suites? | **Historical diagnostic** | On the tested Gemma-4-E2B setup, J-lens had higher label-weighted pass@1 on all six suites. This is not the released primary aggregation; coverage and provenance limits are reported below. |
| Does the paper's causal coordinate-swap effect transfer? | **Inconclusive, low effect** | The α=1 adaptation produced target top-1 on 1/38 or 0/38 baseline-correct prompts under two vector conventions, and 0/35 when the exact swapped source vector was also J-lens top-10. |
| Can a stronger custom J-lens intervention shift answer-token preference? | **Exploratory extension** | A projection-based intervention outperformed three tested directions, but it is not the paper's coordinate-swap protocol or success metric. |
| Which broader claims survived review? | **Excluded from current findings** | The ablation, universal-geometry, capacity-scaling, ignition and confabulation headlines were inconclusive, confounded or invalid under their implemented protocols. |

<!-- BEGIN VALIDATED RESULTS -->
### Validated historical diagnostic: released intermediate recovery

In the historical label-weighted Gemma-4-E2B artifacts, the Jacobian lens recovered more scorable target intermediates at rank 1 than the logit lens on all six released evaluation suites.

**Weighting note.** This table flattens scoreable intermediate labels. Anthropic's released README specifies an item-level mean; the fresh protocol will use that definition as primary.

| Suite | J-lens pass@1 | Logit lens pass@1 | Scored coverage |
|---|---:|---:|---:|
| Association | 22/102 (21.6%) | 0/102 (0.0%) | 102/102 |
| Multihop | 77/94 (81.9%) | 35/94 (37.2%) | 94/103; 84/93 items |
| Multilingual | 289/428 (67.5%) | 115/428 (26.9%) | 428/428 |
| Order of operations | 97/104 (93.3%) | 23/104 (22.1%) | 104/110 |
| Poetry | 17/98 (17.3%) | 4/98 (4.1%) | 98/98 |
| Typo correction | 94/96 (97.9%) | 5/96 (5.2%) | 96/96 |

**Coverage note.** Unscoreable labels are excluded from both methods: Multihop excludes 9 of 103; Order of operations excludes 6 of 110.

**Provenance note.** These saved inference outputs predate complete model/lens/generator metadata. Their artifact hashes, schema and metrics are validated here; fresh inference was not rerun.

### Corrected causal test: low effect in this adaptation

The alpha=1 coordinate-swap adaptation produced little target steering in this small-model setup.

| J-lens vector convention | Target top-1 | Source-loaded target top-1 (diagnostic) | Target pairwise preference |
|---|---:|---:|---:|
| Effective-unembedding scale | 1/38 (2.6%) | 0/35 (0.0%) | 4/77 (5.2%) |
| Unit-normalized sensitivity | 0/38 (0.0%) | 0/35 (0.0%) | 4/77 (5.2%) |

This adapts the published α=1 coordinate-swap formula at every prompt position over L18–28, a band chosen during earlier exploration. Exact released prompt strings are preserved. Thirty-five baseline-correct items also placed the exact swapped source vector in the J-lens top 10, but none reached target top-1 after intervention. The weak baseline and much smaller model make this inconclusive, not a refutation of Anthropic's result.

### Exploratory result: projection-based steering

This is an exploratory extension, not a reproduction of the paper's coordinate-swap intervention. It measures pairwise preference only on 73/90 items where the unmodified model preferred the source answer.

| Direction at strength 2 | Preference changed to target |
|---|---:|
| J-lens | 61/73 (83.6%) |
| Unembedding | 22/73 (30.1%) |
| Mean-difference concept | 10/73 (13.7%) |
| Random | 6/73 (8.2%) |

_The validator recomputes these metrics from committed artifacts; it does not itself invoke model inference. The coordinate-swap artifacts were freshly generated in this review, while the evaluation and exploratory-steering artifacts were not rerun._
<!-- END VALIDATED RESULTS -->

## What changed during review

- The first review changed the evaluation summary from item weighting to label
  weighting. A later audit found that Anthropic's released README explicitly uses
  an item-level mean. The current table is therefore a historical label-weighted
  diagnostic; the next protocol restores item weighting as primary.
- The existing steering experiment uses a custom projection intervention at strength
  2 and pairwise preference, so it has been relabelled as an exploratory extension
  rather than a reproduction of the paper's causal result.
- A fresh α=1 coordinate-swap adaptation showed little effect under both tested
  vector conventions, including on the source-loaded diagnostic subset. It is
  reported as an inconclusive small-model transfer rather than tuned away.
- A proposed read/hold/broadcast dissociation was retracted after a consistent
  per-layer analysis contradicted it.
- An apparent Gemma ignition result was a protocol false positive, and the
  confabulation experiment measured after the first answer token rather than before
  generation. Neither is a current result.

The complete, messy sequence is preserved in the
[historical research log](RESEARCH_LOG.md). The concise current interpretation is
in [RESULTS.md](RESULTS.md).

## How to audit the current claims

```bash
python scripts/validate_results.py --check
```

That command uses only the Python standard library. It checks exact item and target
coverage against the released datasets, validates result schemas, recomputes the
historical diagnostic metrics and verifies SHA-256-bound inputs. It validates
committed artifacts; it does **not** rerun model inference or implement the new
protocol.

For a fresh inference run, fitted-lens hashes and environment notes, see
[REPRODUCING.md](REPRODUCING.md).

## Research ownership and AI assistance

I drove the research agenda: choosing questions and follow-up directions, deciding
which results required further challenge, directing adversarial checks, and
determining when claims needed to be narrowed or retracted.

I used AI coding and research assistants extensively. Substantial portions of the
experiment code, analysis iteration and documentation were generated or revised
with AI assistance. I directed that work, inspected the resulting evidence,
identified methodological concerns, decided what to rerun or challenge, and take
responsibility for the claims and limitations presented here.

This is a self-directed, AI-assisted reproducibility study and learning project,
not peer-reviewed research.

## Scope and limitations

- Most reviewer-facing results use one small instruction-tuned model,
  `unsloth/gemma-4-E2B-it`.
- The fitted lens uses 200 WikiText prompts and was produced on an M4 Pro with
  24 GB unified memory.
- The repository vendors Anthropic's companion library at commit `581d398`; the
  library and released evaluation data are upstream work.
- Historical experiment scripts vary in quality and are retained as an audit
  archive. Only claims in this README and [RESULTS.md](RESULTS.md) are current.
- Predictions were recorded locally before some runs but published retrospectively;
  they are not described as public preregistrations.

## Repository guide

- [REPRODUCTION_PLAN.md](REPRODUCTION_PLAN.md): locked-study process, protocol
  gaps, validation gates and claim language for the next fresh reproduction.
- [RESULTS.md](RESULTS.md): current claims, evidence status and limitations.
- [REPRODUCING.md](REPRODUCING.md): environment, artifacts and commands.
- [`results/validated_summary.json`](results/validated_summary.json): canonical
  machine-readable metrics with input hashes.
- [RESEARCH_LOG.md](RESEARCH_LOG.md): historical notebook, including mistakes and
  retractions.
- [FINDINGS.md](FINDINGS.md) and [RESEARCH_TRAJECTORY.md](RESEARCH_TRAJECTORY.md):
  superseded working documents, retained for transparency.

## Attribution

The method, `jlens` library, evaluation datasets and original findings belong to
Anthropic's paper and
[companion repository](https://github.com/anthropics/jacobian-lens), licensed under
Apache-2.0 and vendored here unmodified; see [NOTICE](NOTICE). The observational
three-phase Jacobian geometry discussed in the archive was first reported in
[arXiv:2605.09011](https://arxiv.org/abs/2605.09011).
