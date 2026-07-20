# Selected Jacobian-Lens Reproduction on Gemma 4 E2B

## Status

**Protocol status:** Draft process plan.

No result produced before a versioned protocol manifest is committed may be described as confirmatory evidence for this study. Existing runs are exploratory pilots: they informed this plan, but they cannot be promoted into the new result set.

**Target checkpoint:** `unsloth/gemma-4-E2B-it`, currently pinned to revision `4abfca14e6c6bfb5888b80288185b1243fb8d539`.

**Upstream method:** Gurnee et al., [*Verbalizable Representations Form a Global Workspace in Language Models*](https://transformer-circuits.pub/2026/workspace/index.html), using Anthropic’s released [`jlens`](https://github.com/anthropics/jacobian-lens) implementation and prompt data vendored at commit `581d398`.

This document is the forward-looking study plan. [`RESEARCH_LOG.md`](RESEARCH_LOG.md), [`FINDINGS.md`](FINDINGS.md) and [`RESEARCH_TRAJECTORY.md`](RESEARCH_TRAJECTORY.md) are historical records, not the protocol for this reproduction.

## 1. Objective

Test whether two selected findings from Anthropic’s Jacobian-lens paper transfer to a much smaller open-weight model:

1. **Intermediate recovery:** Does a Gemma-specific Jacobian lens recover known intermediate concepts more reliably than a logit lens on Anthropic’s released evaluation suites?
2. **Causal intervention:** On baseline-correct two-hop prompts, do alpha=1 Jacobian-lens coordinate swaps redirect Gemma’s top-1 answer more often than equivalent logit-lens swaps?

These cover one observational/readout result and one causal result. Together they are the smallest useful test of whether the method transfers beyond Claude.

An optional third phase will test the paper’s KL-ablation comparison if the public protocol can be reconstructed cleanly.

## 2. Non-goals

This study will not claim to:

- reproduce the entire paper;
- reproduce the paper’s exact Claude numbers;
- establish that Gemma possesses a global workspace;
- independently reimplement the Jacobian lens;
- validate the paper’s broader claims about selectivity, capacity, ignition, flexible generalisation, alignment auditing or consciousness;
- promote exploratory geometry, ablation, confabulation or scaling results from the historical archive into confirmatory findings;
- tune layers, vector scaling, prompts, denominators or success metrics after seeing the new outcomes; or
- treat a null result on Gemma as a refutation of Anthropic’s Claude result.

## 3. Terminology and evidence classes

### Preferred description

Until every public-protocol choice and validation gate below is satisfied, call the work:

> A selected cross-model reproduction study of the public Jacobian-lens protocols on Gemma 4 E2B IT.

“Cross-model” matters because Gemma differs materially from Claude in scale, architecture, tokenizer and post-training. “Selected” matters because this study covers only the methods-comparison readout and causal experiments.

If all locked gates are completed, the final report may say that the study is **protocol-faithful where the public materials permit**. It must still enumerate the public-material gaps.

### Not an independent implementation

The study uses Anthropic’s released library and prompt data. It must not be called an independent implementation or independent replication.

### Evidence classes

- **Confirmatory:** Produced after the protocol manifest is locked, using the primary analysis exactly as specified.
- **Sensitivity:** Specified before inference, but not treated as the primary result.
- **Exploratory:** Any previous run, any unplanned post-result analysis, or any analysis changed after outcomes were visible.

The existing 200-prompt lens, saved historical recovery artifacts, L18–28 causal runs and projection intervention are exploratory.

## 4. Public-source boundaries

The public materials do not permit an exact numerical recreation of Figures 52–54.

### Released data do not exactly match the paper sets

| Suite | Paper count | Released count |
|---|---:|---:|
| Multihop recovery | 50 | 93 |
| Multilingual | 54 | 107 |
| Order of operations | 55 | 55 |
| Poetry | 52 | 98 |
| Typo correction | 96 | 96 |
| Association | 50 | 102 |
| Two-hop coordinate swap | 50 | 90 |

The new work therefore applies the paper’s public protocol to Anthropic’s **released expanded suites**, not the exact private item sets behind the paper figures.

### Details that require an explicit public reconstruction

- The paper’s default Sonnet lens targets the penultimate transformer block, while the released implementation defaults to the final block.
- The paper reports 25 evenly spaced residual-stream layers; the released evaluation README describes scoring across all layers.
- The paper defines normalised area under the pass@k curve against `log(k)`, but its prose does not enumerate the k grid. The apparent grid `[1, 2, 5, 10, 20, 50, 100]` must be recorded as inferred from Figure 52 unless confirmed elsewhere.
- The exact Claude workspace band for the methods-comparison coordinate swaps is not fully specified in the released material.
- The exact tuned-lens training recipe is not released.
- The vector-normalisation convention for adapting coordinate swaps to Gemma’s learned RMSNorm is not explicit.

These are not details to resolve opportunistically after a result. The protocol manifest must select and justify a primary choice for each one before confirmatory inference.

### Important metric correction

The released evaluation README defines pass@k as:

> mean over items of the fraction of intermediates whose minimum-over-layers rank is at most k.

The current repository validator instead flattens every scoreable intermediate and computes a label-weighted result. The two differ when items have different numbers of labels, particularly in the expanded multihop suite.

The new study must:

1. use the released **item-weighted** definition as primary;
2. retain label weighting as a prespecified sensitivity analysis;
3. test both calculations against hand-worked examples; and
4. regenerate all reviewer-facing metrics from fresh inference artifacts.

## 5. Protocol lock

Before confirmatory inference, create and commit:

```text
protocol/reproduction-v2.yaml
protocol/reproduction-v2.lock.json
```

The manifest must contain:

- protocol version and lock timestamp;
- Git commit and clean/dirty state;
- paper, upstream-code and released-data references;
- model and tokenizer identifiers and revisions;
- source-data paths and SHA-256 hashes;
- fit-corpus identity, revision and ordered prompt hashes;
- lens-fitting recipe;
- primary and sensitivity layer lists;
- causal-band derivation;
- token-acceptance policy;
- method definitions;
- primary and secondary metrics;
- k grid and AUC integration rule;
- eligibility and exclusion rules;
- random seeds;
- planned artifact paths; and
- every known public-protocol ambiguity.

After lock, changing a choice requires:

1. a new protocol version;
2. a written explanation;
3. rerunning every affected condition; and
4. classifying any analysis informed by the earlier outcomes as exploratory.

## 6. Locked model and prompt handling

### Checkpoint

Initial intended configuration:

```yaml
model_id: unsloth/gemma-4-E2B-it
model_revision: 4abfca14e6c6bfb5888b80288185b1243fb8d539
tokenizer_revision: 4abfca14e6c6bfb5888b80288185b1243fb8d539
```

Before lock:

- determine whether this mirror is weight-equivalent to an official Google checkpoint;
- prefer the official checkpoint if it is accessible and the change does not invalidate pilot engineering;
- otherwise retain the exact Unsloth identifier everywhere;
- record model-config and weight hashes where practical; and
- never shorten the model name where checkpoint identity matters.

### Prompt invariants

- Preserve every released prompt byte-for-byte, including trailing whitespace.
- Do not add a chat template after the protocol is locked.
- Preserve and record any adapter-added beginning-of-sequence token.
- Save per-item prompt SHA-256, token IDs, readout position and decoded readout token.
- Do not silently truncate released evaluation prompts. Fail with a recorded exclusion if a prompt exceeds the declared bound.

### Numerical configuration

Expected local configuration:

```yaml
device: mps
model_dtype: bfloat16
aggregation_dtype: float32
python: 3.12.10
```

Record PyTorch, Transformers, Datasets, operating-system and hardware versions.

Historical MPS/bfloat16 runs showed occasional rank-1 tie sensitivity. Therefore:

- save target ranks and relevant logits, not only boolean successes;
- rerun a fixed 20-item audit sample in a fresh process;
- compare exact ranks, logits and outcomes;
- run a CUDA audit sample if practical; and
- downgrade unstable rank-1 claims rather than selecting the process launch that looks best.

## 7. Canonical lens fitting

### Primary recipe

Use the paper-default high-data recipe where publicly implementable:

```yaml
fit_corpus: Salesforce/wikitext
fit_corpus_config: wikitext-103-raw-v1
fit_corpus_revision: b08601e04326c79dfdd32d625aee71d232d685c3
n_prompts: 1000
sequence_length: 128
target_layer: penultimate transformer block
aggregation: per-prompt mean, then cross-prompt mean
source_position_skip: 16
```

The locked manifest must resolve `target_layer` to the exact index from the pinned model config and list every source layer. It must not rely on an implicit library default.

`source_position_skip: 16` follows the released implementation. The paper pseudocode describes averaging all positions, while the methods discussion says excluding early tokens was explored. Preserve this difference as a limitation and add `skip_first: 0` as a sensitivity only if compute permits.

### Corpus selection

Select prompts deterministically through the released loader and store:

- dataset revision;
- source record indices;
- raw-text SHA-256 hashes;
- token-ID hashes;
- number of valid positions per prompt; and
- skipped prompts and reasons.

No evaluation prompt may enter the fitting corpus.

### Sharding and merge

The 1,000 prompts may be split into deterministic, disjoint shards for resumability or parallel execution on separate devices. Each shard must record its exact prompt range and hashes. Merge with `JacobianLens.merge`, weighted by completed prompt count.

Do not merge shards that disagree on:

- model/tokenizer revision;
- target or source layers;
- sequence length;
- skipped leading positions;
- dtype;
- fit-code revision; or
- prompt-selection logic.

On one 24 GB M4 Pro, shards improve recovery from interruption but do not reduce wall time if run sequentially. Parallel wall-time savings require separate devices with enough memory.

### Precision

Preserve an fp32 canonical merged lens if storage permits. A smaller fp16 artifact may be derived from it.

Before using the fp16 lens publicly, compare fp32 and fp16 on a fixed audit set for:

- intermediate ranks;
- normalised AUC;
- causal top-1 outcomes; and
- logit margins.

### Required lens sidecar

Every lens must have a JSON sidecar containing:

- schema version;
- model/tokenizer identifiers and revisions;
- corpus identifier, config and revision;
- ordered prompt and token hashes;
- source and target layers;
- fitting parameters;
- dependency versions;
- device and dtype;
- code commit and dirty-state flag;
- fit start/end timestamps;
- successful/skipped prompt counts;
- lens SHA-256; and
- fp32 source hash for any downcast release artifact.

## 8. Layer selection

### Recovery primary

The paper reports 25 evenly spaced residual-stream layers. Before inference, implement and test one deterministic mapping from the pinned model’s eligible source layers to exactly 25 indices. Save the resolved list in the manifest.

The mapping must:

- include the earliest eligible source layer;
- include the latest source layer below the lens target;
- contain exactly 25 unique, ordered indices; and
- never depend on evaluation performance.

### Recovery sensitivity

Also report the released-README interpretation using all eligible source layers. This is a sensitivity analysis, not a replacement for the primary result.

### Causal workspace band

The historical L18–28 band is excluded from the confirmatory primary analysis because it was selected during exploration.

Before lock, resolve the causal band using one of these defensible routes:

1. **Paper transfer:** identify an explicit normalised band for the relevant methods-comparison swap from the paper or authors, then map it deterministically to Gemma; or
2. **Independent calibration:** define the band on a separate, non-swap calibration set using a prespecified readout criterion, freeze it, and never inspect causal outcomes while selecting it.

If neither is possible, the causal experiment remains a transparent public-protocol adaptation rather than a faithful reproduction of the paper’s layer choice.

The manifest must state:

- the exact integer layers;
- the normalised-depth formula;
- the evidence used to choose them; and
- which alternative bands, if any, are predeclared sensitivities.

No band may be selected because it maximises the swap effect.

## 9. Experiment A: intermediate recovery

### Data

Run all six released suites:

- association;
- multihop;
- multilingual;
- order of operations;
- poetry; and
- typo correction.

Validate exact item coverage and item names against the committed JSON files.

### Methods

Minimum confirmatory comparison:

1. Jacobian lens
2. Logit lens

For a full reproduction of the paper’s three-method ranking, also train or obtain a Gemma tuned-lens baseline under a separately locked public recipe. Because Anthropic’s exact tuned-lens recipe is not released, describe that condition as an approximate public-recipe baseline.

Absence of a tuned lens does not invalidate the narrower J-lens-versus-logit transfer question, but it must narrow the claim.

### Readout positions

- Multihop, multilingual and order of operations: token immediately preceding the target continuation.
- Poetry: newline at the end of the first line.
- Association: final closing-period token.
- Typo: final tokenizer fragment of the misspelling.

Resolve boundaries from the tokenised prompt and released target location, not by decoding individual tokens heuristically. Store and manually audit each position class.

### Target-token policy

Before inference, freeze:

- leading-space handling;
- capitalisation variants;
- digit/word forms;
- order-of-operations synonyms; and
- treatment of multi-token targets.

For every target, record all accepted token IDs and the rule admitting them.

Unscoreable labels must be excluded identically across methods and reported as coverage. Never omit a label from only the worse-performing condition.

### Primary metric

For every target intermediate:

1. calculate its rank at each primary layer;
2. retain its minimum rank across those layers;
3. calculate pass@k at the locked k grid;
4. average each item’s fraction of recovered intermediates, following the released README;
5. integrate pass@k against `log(k)` with the trapezoidal rule; and
6. normalise by the maximum possible area so perfect rank-1 recovery scores 1.

Primary aggregation is **item weighted**. Label-weighted aggregation is a sensitivity.

The current best reconstruction of the paper’s k grid is:

```text
[1, 2, 5, 10, 20, 50, 100]
```

The manifest must cite its source or record that it was inferred from Figure 52.

### Baseline capability

Record whether the unmodified model’s next-token prediction matches the supplied answer.

Report recovery:

- over every scoreable released item, for protocol comparability; and
- stratified by baseline-correct versus baseline-incorrect items.

The baseline-correct stratum is important before interpreting a readable intermediate as one the model actually used.

### Recovery estimand

For each suite:

```text
delta_AUC = AUC_J-lens - AUC_logit-lens
```

The high-level result is the number of suites with a positive paired difference and the uncertainty around each difference, not whether one selected k looks favourable.

## 10. Experiment B: causal coordinate swap

### Data and eligibility

Use every released item in `data/experiments/probe-swap.json`.

An item is primary-eligible only if:

- source intermediate has an accepted single-token form;
- swap target has an accepted single-token form;
- original answer has an accepted single-token continuation form;
- target-associated answer has an accepted single-token continuation form; and
- the clean model’s strict top-1 is the original answer.

Eligibility is determined from clean inference before examining any intervention output.

Report:

- total released items;
- tokenizer-eligible items;
- baseline-correct items;
- source-loaded items; and
- exclusions by machine-readable reason.

If fewer than 30 items are baseline-correct, classify the causal result as underpowered. Do not rescue it by authoring or selecting prompts after seeing outcomes.

### Primary J-lens vector

For token `t` at layer `l`, the current candidate Gemma adaptation is:

```text
v_t,l = J_l^T ((1 + w_RMSNorm) elementwise-multiplied by W_U[t])
```

Before protocol lock, verify this against the exact Gemma forward/unembedding path and the paper’s definition.

The raw effective-unembedding direction is the candidate primary convention. Unit-normalised directions are a prespecified sensitivity because the paper does not fully specify the Gemma-style case.

### Coordinate swap

For source `s` and target `t`:

```text
V = [v_s, v_t]
c = pseudoinverse(V) h
h_patched = h + V (swap(c) - c)
alpha = 1
```

Apply the intervention:

- at every prompt token position;
- at every layer in the locked workspace band; and
- through the same tested coordinate-swap implementation for every lens method.

No alpha sweep is permitted in the confirmatory analysis.

### Required conditions

1. Clean model
2. J-lens coordinate swap
3. Logit-lens coordinate swap using identical positions, layers, alpha and grading

Recommended if feasible:

4. Public-recipe tuned-lens coordinate swap
5. Matched random two-direction swap
6. Identity/source-to-source swap

All methods must use the same eligible items.

### Primary outcome

A success occurs when the post-intervention strict top-1 token is an accepted form of the target-associated answer.

Report:

- success count and denominator;
- 95% Wilson interval;
- paired J-lens minus logit-lens difference;
- exact per-item outcomes; and
- category breakdown as descriptive only.

### Secondary and diagnostic outcomes

Prespecified secondary measures:

- target rank;
- target minus original-answer logit;
- target pairwise preference;
- source intermediate’s clean J-lens rank; and
- target top-1 among items where the source intermediate is clean top-10.

The source-loaded result is diagnostic, not a substitute primary denominator.

## 11. Optional Experiment C: causal ablation

This later phase corresponds to the paper’s KL-ablation comparison.

For each lens method:

- project the intermediate direction’s component from the residual stream using the locked layer/position protocol;
- calculate KL divergence from the clean output distribution;
- use identical examples and exclusions; and
- add tuned lens only under its separately locked recipe.

Because the released details do not completely specify every layer/position choice, document the public reconstruction and avoid calling it an exact Figure 53 reproduction.

## 12. Statistics

### Recovery

For each suite and method:

- pass@k at every locked k;
- normalised log-k AUC;
- exact coverage;
- item-weighted primary result; and
- label-weighted sensitivity.

For paired method differences:

- 10,000-replicate item-level bootstrap with a fixed seed;
- percentile 95% confidence interval; and
- paired permutation or sign test as a robustness statistic.

If making six independent suite-level significance claims, apply Holm correction. Always report unadjusted effect sizes and intervals.

### Coordinate swap

- Wilson interval for each success fraction;
- exact paired McNemar test for J-lens versus logit-lens outcomes;
- paired bootstrap interval for the success-rate difference; and
- descriptive target-rank and logit-margin distributions.

Do not interpret “not significant” as equivalence. Any smallest effect of interest must be defined before inference.

### Denominator discipline

- Every table displays numerator and denominator.
- Missingness matches across compared methods.
- No denominator changes based on intervention output.
- Every exclusion remains machine-readable and auditable.

## 13. Required artifacts

Suggested durable layout:

```text
protocol/
  reproduction-v2.yaml
  reproduction-v2.lock.json

out/reproduction-v2/
  lens/
    gemma4-e2b-it-penultimate-wt1000-fp32.jlens.pt
    gemma4-e2b-it-penultimate-wt1000-fp16.jlens.pt
    gemma4-e2b-it-penultimate-wt1000.provenance.json
  recovery/
    jacobian.jsonl
    logit.jsonl
    tuned.jsonl
    provenance.json
  causal/
    swap-jacobian.jsonl
    swap-logit.jsonl
    swap-tuned.jsonl
    swap-random.jsonl
    provenance.json

results/
  reproduction-v2-summary.json
  reproduction-v2-validation.json

figs/reproduction-v2/
  recovery-pass-at-k.png
  recovery-auc.png
  causal-swap.png
```

Optional files may be absent, but the manifest must say why.

Large lens artifacts belong in a versioned release rather than necessarily in Git. Every external artifact needs a committed SHA-256.

## 14. Validation requirements

Extend the current validator to check:

- exact source/result coverage;
- locked model/data/code hashes;
- primary layer list and causal band;
- prompt and token-ID hashes;
- readout positions;
- token-acceptance rules;
- method-matched missingness;
- item- and label-weighted metrics;
- every pass@k value and normalised AUC;
- baseline-correct denominators;
- causal outcomes recomputed from token IDs;
- paired-comparison counts; and
- every generated README/RESULTS number.

Add tests for:

- item versus label weighting;
- normalised log-k AUC against a hand calculation;
- deterministic 25-layer selection;
- readout-boundary resolution;
- token eligibility and synonyms;
- primary and unit-normalised vector conventions;
- J-lens and logit-lens swaps through the same code path;
- alpha=0 identity and alpha=1 coordinate exchange;
- protocol mismatch failures;
- denominator stability; and
- duplicate or missing item rejection.

## 15. Phase gates

### Gate 0: protocol lock

- Review this plan.
- Resolve every manifest choice.
- Commit the manifest and code that will execute it.
- Tag the protocol commit.
- Start inference only from a clean worktree.

### Gate 1: non-reporting smoke test

Run three items that will not enter the report.

Pass criteria:

- exact prompt/token hashes;
- correct readout positions;
- no truncation;
- alpha=0 identity;
- alpha=1 coordinate exchange;
- complete provenance output.

Smoke outcomes are engineering checks, not scientific results.

### Gate 2: lens completion

- 1,000 successful prompts or prespecified skip handling;
- compatible shards;
- complete sidecar;
- stable merge;
- acceptable fp32/fp16 sensitivity;
- committed hashes.

If this gate fails, stop. Using the historical lens downgrades the study to a reduced pilot.

### Gate 3: recovery completion

- fresh J-lens and logit-lens inference;
- exact coverage;
- no method-specific missingness;
- recorded baseline capability;
- all locked k values and AUC validated.

No method change is allowed after this gate reveals outcomes.

### Gate 4: causal completion

- eligibility frozen from clean runs;
- baseline-correct denominator reported;
- all required methods run on identical items;
- vectors, alpha, layers and positions match the manifest;
- raw per-item outcomes validate.

### Gate 5: audit

- full tests green;
- artifact validator green;
- manual audit of at least 20 randomly selected items;
- fresh-process numerical audit;
- claim wording checked against effect sizes and uncertainty.

### Gate 6: publication

Only these files may carry current claims:

- `README.md`
- `RESULTS.md`
- `REPRODUCING.md`
- generated validation summaries

Historical documents remain marked as superseded.

## 16. Compute and time estimate

Observed local fitting speed was approximately 169 seconds per prompt:

```text
1,000 prompts approximately 46.9 unattended hours on the M4 Pro
```

Deterministic 200-prompt shards on comparable separate machines could reduce wall time to roughly an overnight run, plus merge and validation. Sequential shards on the same M4 Pro remain approximately 47 hours.

Estimated work without a tuned lens:

| Work | Person time | Compute/wall time |
|---|---:|---:|
| Resolve and lock protocol | 2–4 h | — |
| Harden fitting and provenance | 2–4 h | — |
| Fit 1,000-prompt lens | ~1 h supervision | ~47 h local |
| Recovery evaluation and statistics | 4–6 h | ~1–3 h |
| J/logit causal conditions | 6–10 h | likely 1–3 h |
| Validation, audit and documentation | 3–5 h | — |

Expected total: **2–3 focused person-days and roughly three elapsed days locally**.

A credible public-recipe tuned-lens baseline likely adds **0.5–1.5 person-days**, plus training compute and compatibility testing.

A reduced version retaining the historical 200-prompt final-target lens could be completed in approximately **8–16 focused hours**, but it remains a reduced pilot and cannot satisfy the paper-default lens gate.

## 17. Decision table and claim language

### Recovery transfers

> Using Anthropic’s released implementation and expanded evaluation suites, the Jacobian lens’s readout advantage transferred to `unsloth/gemma-4-E2B-it`: its normalised pass@k AUC exceeded the logit lens on X of six suites. This is a selected cross-model reproduction using released code and data, not an independent reimplementation.

If uncertainty is mixed:

> The J-lens point estimate exceeded the logit lens on X of six suites, with clearly positive paired differences on Y suites and inconclusive differences on the remainder.

### Causal swaps also transfer

> Among N baseline-correct, tokenizer-eligible two-hop prompts, locked alpha=1 J-lens coordinate swaps moved the target-associated answer to top-1 in X cases, compared with Y for equivalent logit-lens swaps. This is evidence that the recovered J-lens directions were causally involved in Gemma’s computation under this protocol.

### Recovery transfers but swaps do not

> The J-lens readout advantage transferred to Gemma 4 E2B, but the paper-style alpha=1 causal swap effect did not reproduce under the locked small-model protocol. Readout transfer therefore did not imply causal-intervention transfer in this setup.

### Neither transfers

> We did not reproduce the selected readout or causal effects on Gemma 4 E2B under the locked public-data protocol. This is evidence about transfer to this checkpoint and setup, not a refutation of the reported Claude results.

### Prohibited formulations

Do not say:

- “We replicated the paper.”
- “We proved Gemma has a global workspace.”
- “Anthropic’s result was wrong.”
- “Independent replication.”
- “The causal mechanism generalises across models” based on one Gemma checkpoint.
- “No causal effect exists” from an underpowered or model-limited null.

## 18. Immediate next actions

1. Decide whether the first complete release includes a public-recipe tuned lens or limits its claim to J-lens versus logit lens.
2. Resolve the 25-layer selection algorithm and the causal-band derivation.
3. Freeze token acceptance and order-of-operations synonyms.
4. Create and commit `protocol/reproduction-v2.yaml`.
5. Refactor `fit_gemma4_e2b.py` to:
   - pin all revisions;
   - accept explicit target-layer and shard arguments;
   - write a complete sidecar;
   - validate checkpoint compatibility; and
   - avoid import-time execution.
6. Implement item-weighted primary metrics and normalised log-k AUC with tests.
7. Replace heuristic readout detection with validated token boundaries.
8. Run the three-item engineering smoke gate.
9. Choose approximately 47 hours of local compute or deterministic parallel shards on separate devices.
10. Start the canonical 1,000-prompt penultimate-layer fit.
11. While it fits, implement fresh recovery and matched J-lens/logit-lens causal runners.
12. Run the gates in order and publish the outcome even if it is mixed or null.
