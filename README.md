# jacobian-lens-replication

An independent replication of Anthropic's paper ["Verbalizable Representations Form
a Global Workspace in Language Models"](https://transformer-circuits.pub/2026/workspace/index.html)
(July 6, 2026) on open models, run entirely on one laptop (M4 Pro, 24 GB, MPS).

Primary model: `gemma-4-E2B-it` (2.3B effective). Cross-checks: Gemma-4-E2B base,
Gemma-4-E4B, Gemma-3-1B, Qwen3.5 0.8B/4B, Qwen3 1.7B/8B, Llama-3.2-1B.

This repo vendors the paper's companion library
([anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens), Apache-2.0,
unmodified at commit `581d398`; see NOTICE) and adds ~90 experiment scripts, all raw
results, and the full research log including retractions and pre-registered tests.

Blog write-up: link forthcoming.

## How to audit this work

Three documents are the audit trail:

- **RESEARCH_LOG.md**: 57 dated entries in chronological order, including every bug,
  retraction, and pre-registered prediction. Nothing has been rewritten after the
  fact; corrections are new entries. If you read one file, read this one.
- **FINDINGS.md**: the consolidated scorecard, updated in place with pointers to log
  entries.
- **RESEARCH_TRAJECTORY.md**: the plans and pre-registrations as they were written,
  before results came in.

Every claim below maps to a script (repository root), a results file (`out/*.json`),
and a log entry. Raw run logs (`out/*.log`) are included.

## Claim-to-evidence map

| # | Claim | Result | Script | Artifact | Log | Caveat |
|---|-------|--------|--------|----------|-----|--------|
| 1 | The lens reads intermediate layers; logit lens does not | pass@1 0.98 vs 0.05 (typo suite); wins all 6 suites | `eval_lens.py` | `out/lens_eval_results*.json` | E1-3 | |
| 2 | It reads inferred concepts, not output previews | multihop bridge readable ~90%, incl. when the model answers wrong | `error_dissociation.py` | `out/error_dissociation*.json` | E17 | |
| 3 | Concepts are causally steerable via lens swaps | 83.6% preference flips at s=2; random-dir null 8% | `rerun_causal_fixed.py`, `stats_fixed.py` | `out/causal_fixed_results.json` | E13-14, audited E43 | paper reports 54-70% under a different success metric; same ballpark, not comparable directly |
| 4 | The Jacobian direction is the privileged causal handle | 84% >> unembed 30% >> concept 14% > random 8%, McNemar p<1e-4; beats regression transport 0.37 vs 0.13 | same + `regression_lens.py` | `out/causal_fixed_results.json`, `out/regression_lens_results.json` | E14, E38 | KL-tuned lens not compared (future) |
| 5 | Three-regime geometry explains where/why methods work | early output-orthogonal (cos~0), late aligned (cos 0.6-0.8), rank expansion; predicts per-layer steering | `geometry_analysis.py` | `out/geometry_analysis.json`, figs F1 | E1, E42 | observational phases first reported in arXiv 2605.09011; our contribution is the causal/workspace linkage |
| 6 | Geometry is universal across family/scale/tuning | same shape in 9 model configs, 0.8B-8B, base+IT | `b2_cos_scale.py`, `b1_qwen_geometry.py`, `base_vs_it_geometry.py` | `out/b2_cos_scale_results.json`, `out/geometry_*.json`, figs F5 | E47, E49, E52 | |
| 7 | Workspace ablation destroys reasoning, spares automatic skills | multihop damage at 1.2% variance removed exceeds 37%-variance control (damage/var 20.1 vs 0.58); sentiment/syntax/formality decodability unaffected while bridge readability drops 77%→30% | `ablation_varmatched.py`, `causal_cartography.py` | `out/ablation_varmatched_results.json`, `out/causal_cartography_results.json` | E16, E31, E33 | fluency arm one-directional at 2.3B |
| 8 | Concepts load into the workspace on demand, conceptually | "concentrate on X": 98%; paraphrase without the word: 85%; off-targets stay out | `c5_eq.py`, `paraphrase_c5.py` | `out/c5*_results.json`, `out/paraphrase_c5_results.json` | E17, E32 | |
| 9 | Post-training reshapes workspace contents, not machinery | on-demand loading base 8% vs IT 50%; steering identical 83%=83%; geometry identical | `base_vs_it_contents.py`, `base_vs_it_geometry.py` | `out/base_vs_it_*.json` | E49-50 | volitional loading and instruction-following partly the same faculty |
| 10 | Gemma's mid-band dead zone is architecture (KV-sharing), not tuning or family | dead-zone floor at each model's own pre-registered KV-share boundary (E2B: L15=35-20; E4B: L24=42-18); absent in dense Gemma-3 | `b3_estimator_check.py`, `fit_small.py`, `geometry_small.py` | `out/geometry_g3-1b.json`, `out/geometry_g4-e4b.json`, `out/b3_estimator_check_results.json` | E42, E49, E52, E56 | correlational (no retraining test) |
| 11 | Sharp "ignition" exists in dense open models, nowhere in Gemma-4 E-series | threshold-locked switching: Qwen-0.8B L3-22, Llama-1B 27-93% depth, Gemma-E2B none | `ignition_tier2.py` | `out/ignition_tier2_*.json` | E45, E48, E53, E55-57 | neither open model matches Claude's onset-then-fade profile; includes one documented false positive we caught (E55→E57) |
| 12 | Workspace capacity is serial and grows with scale | E2B: ~0.2 parallel / 1.3 serial of 3; Qwen-4B ~4x higher, still serial | `per_position_capacity.py`, `qwen_capacity.py` | `out/*capacity_results.json` | E35, E44, E46 | two points, two families; not comparable to the paper's sparsity budget |

Retractions and negative results are first-class here: see RESEARCH_LOG entries 13-14
(readout bug, all causal numbers re-run), 36-37 (read/hold/broadcast pipeline
retracted), 48 (a scale claim retracted), 53 (a mechanism hypothesis refuted by its
pre-registered pivotal test), and 55-57 (an ignition false positive caught by
pre-registered controls).

## Reproducing

```bash
uv sync
# fit the main lens (overnight on 24GB Apple Silicon; checkpointed per prompt)
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 uv run python fit_gemma4_e2b.py 200
# or download the fitted lenses from this repo's Releases into out/
# then any experiment, e.g.:
uv run python eval_lens.py
uv run python rerun_causal_fixed.py && uv run python stats_fixed.py
uv run python make_figures.py
```

Fitted lenses (five models, ~1 GB total) are attached to the GitHub Release rather
than committed. Model weights are pulled from Hugging Face by the scripts (the
`gemma-4` weights are Xet-backed and stall on some connections;
`download_gemma_base_direct.py` shows the reliable direct-HTTP path).

Method notes that will save you a night: causal readouts must use `hf().logits`
(`model.forward` + `model.unembed` double-applies the final RMSNorm); rank-1 hit
rates are bf16-nondeterministic across process launches, so report rank<=k; on
per-layer-embedding models, input-blend probes must blend all input paths.

## What this is not

One laptop, mostly one 2.3B behavioral model, band definitions chosen by us, and
several paper experiments not elicitable at this scale (clean deception, the paper's
exact capacity protocol). See FINDINGS.md "Honest inconclusive / limitations" and the
caveat column above. Scale curves beyond 8B are future work.

## Attribution

The method, the jlens library, the experiment datasets, and the original findings
belong to Anthropic's paper and repo (Apache-2.0, vendored unmodified, see NOTICE).
The three-phase Jacobian geometry was first reported observationally in
[arXiv 2605.09011](https://arxiv.org/abs/2605.09011). Neel Nanda's
[review](https://www.lesswrong.com/posts/zFJ3ZdQwrTWE9jT5S/a-review-of-anthropic-s-global-workspace-paper)
sharpened several of the questions tested here. Everything else, including all
mistakes, is ours.
