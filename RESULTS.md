# Current results and evidence status

This is the canonical interpretation of the repository as of the latest validation
pass. Historical notebooks are retained for transparency but may contain claims
that were later narrowed or retracted.

## 1. Released intermediate-recovery suites

**Status: validated historical diagnostic; fresh primary metric pending.**

On `unsloth/gemma-4-E2B-it`, the Jacobian lens recovered more scoreable target
intermediates at rank 1 than the logit lens on each of Anthropic's six released
evaluation suites.

The currently validated artifact uses label-weighted pass@k: the number of
scoreable intermediate labels whose best rank across evaluated layers is at most k,
divided by all scoreable intermediate labels. Anthropic's released evaluation
README instead specifies an item-level mean. The label-weighted result is therefore
a sensitivity-style diagnostic, not the primary reproduction metric. The fresh
protocol in [`REPRODUCTION_PLAN.md`](REPRODUCTION_PLAN.md) restores item weighting,
adds normalized log-k AUC and requires new provenance-bound inference. Exact counts,
coverage and input hashes for the historical diagnostic are generated in the README
and [`results/validated_summary.json`](results/validated_summary.json).

Important boundaries:

- This uses Anthropic's released library and data; it is a reproduction on another
  model, not an independent reimplementation.
- Nine of 103 multihop labels and six of 110 order-of-operations labels could not be
  represented by this tokenizer protocol and are excluded from both methods.
- Only 84 of 93 multihop items contain at least one scoreable label.
- A tuned-lens baseline has not been run.
- The paper's primary aggregate comparison uses normalized pass@k AUC; this result
  validates only a historical label-weighted directional ordering at pass@1.
- The validator recomputes saved results but does not itself rerun model inference.
- The saved inference outputs predate a complete generator/model/lens sidecar. Their
  hashes, schemas and metrics are validated, but the current `eval_lens.py` is a
  rerun path rather than proven provenance for the historical artifacts.

## 2. Coordinate-swap adaptation

**Status: inconclusive transfer with a low observed effect.**

I adapted the published α=1 coordinate-swap formula at all prompt positions over
L18–28, a band chosen during earlier exploration, and graded whether the target
answer moved to strict top-1. Exact strings from Anthropic's released prompt set
were preserved. Among 38 token-eligible prompts where the unmodified model's strict
top-1 was the original answer:

- vectors using Gemma's effective unembedding scale produced the target top-1 on
  1/38 prompts; and
- unit-normalized vectors produced it on 0/38 prompts.

On 35 of those baseline-correct prompts, the exact source token vector being
swapped was also in the J-lens top 10 at the final prompt position. Neither
convention produced target top-1 on any of those 35. Both shifted target pairwise
preference on 4/77 prompts where the baseline preferred the original answer.

This is a low observed effect, but the transfer is inconclusive rather than a clean
failure or refutation. The run uses a much smaller model, a 200-prompt historical
lens fit, a model-specific layer band, and an effective-unembedding construction
that adapts the compact J-lens-vector definition to Gemma's learned RMSNorm scale.
The open-library fit targets the final layer, whereas the paper reports using the
penultimate layer by default for its Claude lenses. Running both vector conventions
was a sensitivity check; the conclusion is unchanged.

## 3. Projection-based answer steering

**Status: exploratory extension, not a reproduction of the paper's causal test.**

The saved experiment applies a custom single-direction projection intervention at
strength 2 across layers 18–28. On the 73 of 90 prompts where the baseline model
preferred the source answer, pairwise preference changed to the target answer in:

- 61/73 cases for the J-lens direction;
- 22/73 for the unembedding direction;
- 10/73 for a mean-difference concept direction; and
- 6/73 for a matched random direction.

These figures are internally reproducible from the committed artifact. They should
not be compared directly with Anthropic's causal result: the paper swaps two lens
coordinates at strength 1 and grades target top-1, whereas this experiment uses a
different intervention, selected strength and success metric.

The contrast with the α=1 adaptation shows that the stronger custom intervention
can shift relative answer-token logits and preferences. It does not establish
target top-1 answer changes or that the paper's causal result transfers.

## 4. Exploratory geometric observations

**Status: descriptive and hypothesis-generating.**

The saved analyses show depth-dependent changes in Jacobian norm, effective rank and
alignment with unembedding directions in the tested model configurations. These
patterns helped generate useful follow-up questions, but the current comparisons do
not isolate model family, scale, tokenizer, tuning or lens-fit choices.

The evidence supports describing observations on named configurations. It does not
support claims of universal geometry, a scale law, or a specific architectural
mechanism.

## 5. Findings not currently supported

The following are excluded from the current result set:

- **Selective reasoning ablation.** The clean model solved only 12/93 multihop
  prompts under the primary scoring setup, and capability controls were fitted and
  evaluated on the same small examples.
- **Read/hold/broadcast pipeline.** A later consistent analysis contradicted the
  original dissociation; it was retracted in the research log.
- **Gemma ignition.** The input-only blending protocol did not cover all
  per-layer-embedding paths, producing a false positive.
- **Pre-generation confabulation detection.** The code measured model state after
  appending the first generated answer token, not before generation.
- **Capacity scaling.** The comparison uses one Gemma configuration and one Qwen
  configuration, leaving family, tokenizer, tuning and protocol choices confounded.
- **“Post-training changes contents, not machinery” and “privileged causal
  handle.”** The current experiments do not isolate these broad mechanisms.

## Validation contract

Run:

```bash
python scripts/validate_results.py --check
```

The check fails on missing or extra items, duplicate names, mismatched intermediate
targets, method-specific missingness, invalid ranks, changed denominators, stale
rendered numbers or changed input hashes. See [REPRODUCING.md](REPRODUCING.md) for
fresh-inference instructions and provenance limitations.
