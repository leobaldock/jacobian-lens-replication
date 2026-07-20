# Reproducing the reviewer-facing results

## What is and is not reproducible from this repository

The fast validation path recomputes metrics and coverage from committed JSON
artifacts without downloading a model:

```bash
python scripts/validate_results.py --check
```

This catches stale or selectively reported numbers, but it is artifact-level
validation rather than a fresh inference run. Fresh runs require model weights and a
fitted Jacobian lens.

## Environment

The recorded local runs used:

- Python 3.12.10;
- an Apple M4 Pro with 24 GB unified memory;
- PyTorch MPS; and
- `uv` with the committed lock file.

Install the reviewer and research environments with:

```bash
uv sync --frozen --extra dev --extra research
```

Historical scripts were developed interactively and are not all held to the same
reproducibility standard. The commands below are the supported reviewer path.

## Fitted lenses

Release:
[v1.0 fitted-lens artifacts](https://github.com/leobaldock/jacobian-lens-replication/releases/tag/v1.0)

| Asset | SHA-256 |
|---|---|
| `g3-1b.jlens.pt` | `778d14f05118c59fa3585fa73b6ab00f5e92bb9696653473cc6896497cc7852a` |
| `g4-e4b.jlens.pt` | `f822b46435188dbe9312d6976bba0e2615a1cec9e30a19f1a0f602b1b54a29b3` |
| `gemma4-e2b-base.jlens.pt` | `cc9ac093ed14275322193f1218024b237175266d6996325b8888d375dda5cb42` |
| `gemma4-e2b-it-off200.jlens.pt` | `a0fee7bfa4f7007502f7bd6dfdcf9139397acb501ad32c680d3919d67795f375` |
| `gemma4-e2b-it.jlens.pt` | `72be02eb1358f822dcac07664e18b143c260ee12d9b46557e2d985453b515a26` |
| `llama-1b.jlens.pt` | `b1a389962f1859400b1ecf56e5f519e8f3188c896938628887504f1a738f598e` |

Put the main asset at `out/gemma4-e2b-it.jlens.pt`, then verify it:

```bash
shasum -a 256 out/gemma4-e2b-it.jlens.pt
```

The historical run did not write a complete provenance sidecar. Local cache
records point to:

- model revision
  `4abfca14e6c6bfb5888b80288185b1243fb8d539` for
  `unsloth/gemma-4-E2B-it`; and
- dataset revision
  `b08601e04326c79dfdd32d625aee71d232d685c3` for
  `Salesforce/wikitext`.

These are recorded as reconstructed historical provenance, not proof that every
saved artifact used exactly those revisions. New supported scripts pin the model
revision and write metadata alongside their outputs.

## Fresh intermediate-recovery run

```bash
MODEL_REVISION=4abfca14e6c6bfb5888b80288185b1243fb8d539 \
DEVICE=mps \
LENS_PATH=out/gemma4-e2b-it.jlens.pt \
uv run python eval_lens.py

MODEL_REVISION=4abfca14e6c6bfb5888b80288185b1243fb8d539 \
DEVICE=mps \
LENS_PATH=out/gemma4-e2b-it.jlens.pt \
uv run python eval_lens.py --logit-lens
```

Then deliberately refresh the canonical metrics:

```bash
python scripts/validate_results.py --write
python scripts/validate_results.py --check
```

## Fresh coordinate-swap adaptation

The supported causal script adapts the published pseudoinverse coordinate-swap
formula at α=1, preserves released prompt strings exactly, records source loading,
strict top-1 and pairwise metrics, and writes full provenance:

```bash
MODEL_REVISION=4abfca14e6c6bfb5888b80288185b1243fb8d539 \
DEVICE=mps \
NORMALIZE_VECTORS=0 \
LENS_PATH=out/gemma4-e2b-it.jlens.pt \
OUTPUT_PATH=out/causal_paper_swap_raw_results.json \
uv run python causal_swap_paper.py
```

Set `NORMALIZE_VECTORS=1` and
`OUTPUT_PATH=out/causal_paper_swap_results.json` for the unit-normalized
sensitivity run. The committed artifacts use both conventions and show the same
low-effect conclusion.

## Refit the main lens

The historical fit used 200 WikiText prompts and took overnight on the machine
above:

```bash
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 \
uv run python fit_gemma4_e2b.py 200
```

A newly fitted lens should be accompanied by a sidecar recording the model and
dataset revisions, prompt selection and offset, target layer, dtype, device,
dependency versions, code revision and output SHA-256. The historical release does
not fully satisfy that standard.

The historical Gemma lens used the open library's final-layer target default. The
paper reports using the penultimate layer by default for its Claude lenses, another
reason the causal run here is an adaptation rather than an exact method
reproduction.

## Known reproducibility boundaries

- MPS/bfloat16 rank-1 ties may vary across process launches; committed artifacts
  are bound by hash and should not be silently replaced.
- Candidate labels must tokenize to one token under the evaluation protocol.
  Coverage is reported rather than treating unscoreable labels as failures.
- The vendored `jlens` library comes from Anthropic commit `581d398`; see
  [NOTICE](NOTICE).
- The historical archive contains scripts that cache by broad globs or use
  unpinned revisions. They are evidence of the exploration process, not the
  supported reviewer path.
