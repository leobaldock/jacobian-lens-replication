> **Historical working document, not the current result set.** Several claims below
> were later narrowed, contradicted or found to use invalid protocols. See
> [RESULTS.md](RESULTS.md) for the canonical evidence review. This file is preserved
> to show how the interpretation changed.

# Findings scorecard — workspace replication on Gemma 4 E2B (2.3B)

## BASE-vs-IT + IGNITION-LADDER SESSION (2026-07-11/12, RESEARCH_LOG 48-49) — read this first
Leo flagged that E45's "no sharp ignition at 2.3B, scale buys it" was a scale claim from
ONE model. Tested properly across scale + tuning:
- IGNITION LADDER (E48): with a robust per-pair winner-fraction 25-75% WIDTH metric,
  sharpness is FLAT within Qwen (0.8B/1.7B/4B all ~0.08 = sharp) and the smallest Qwen
  is ~4x sharper than the larger Gemma-2.3B (0.36 = gradual). Sharpness tracks
  FAMILY/architecture, NOT scale. E45's scale framing RETRACTED. (Qwen-8B deferred,
  confirmatory; 2 partial pairs ~0.05-0.07.)
- BASE-vs-IT (E49): fit a lens on base (non-IT) Gemma. Dead zone PRESENT at same depth
  (0.0030 vs -it 0.0035), same three-regime profile, ignition gradual (0.405 ~ -it
  0.355). => the mid-band dead zone AND gradual ignition are ARCHITECTURE, not
  post-training. Leo's "is the dead zone post-training?" hypothesis: DISPROVED (clean).
  Resolves the E48 base-vs-IT confound: Gemma-vs-Qwen geometry differences are
  architecture, full stop.
- ★ CONTENTS TESTED (E50, Thread 5c DONE): post-training reshapes workspace CONTENTS,
  not machinery. Matched plain-text prompts: on-demand emotion loading base 8% vs IT
  50% (6x; controls clean, off-targets out), but causal steering IDENTICAL (83% = 83%,
  J-lens >> null both). Three-level story: ARCHITECTURE builds the container (E49),
  PRETRAINING wires the causal machinery (steering), POST-TRAINING teaches on-demand
  loading (contents). The paper's post-training claim replicated + sharpened on open
  models. Caveats: volitional-loading ~ instruction-following (partly the same
  faculty); base null elevated (30%, like Qwen-base).

## GAP-CLOSING SESSION (2026-07-11, RESEARCH_LOG 42-46) — read this first
Replication gaps closed before blog drafting. BLOG_OUTLINE.md fully rewritten.
- GRADER AUDIT (R4, E43): causal steering judgments reproduce 50/50 on instrumented
  re-run; confab AUROC, error-dissociation rates, swap foils all clean. ONE bug: the
  crude 2-char poetry rhyme counter UNDERSTATED — true self-gen rhyme rate ~99%
  (~94/95), not 75%. Corrected. Commit-position results unaffected.
- GEOMETRY dead zone is REAL (B3, E42): strict per-position estimator still collapses
  ~30x mid-band; summed estimator overstates by ~8x. Not an artifact. Use ~30x.
- DUAL-TASK (E44): math arm floors (E2B can't do covert arithmetic — task limit, not
  workspace); real order-priority effect (first-named task claims the slot); NO
  concept+concept interference at k=2 (qualifies E35: k=2 time-shares, k=3 degrades).
- IGNITION, proper protocol (E45): resolution concentrates late (tracks geometry) but
  is GRADUAL not a sharp step — no ignition at 2.3B. Fits "scale buys sharp dynamics."
- CAPACITY SCALE POINT (E46): Qwen3.5-4B holds ~4x Gemma-2.3B (per-pos 0.76 vs 0.19,
  distinct 2.33 vs 1.33), still serial. Two-point curve pointing toward Claude scale (paper: ~25 active vectors, different protocol).
- PENDING (download-bound): cos(jlens,unembed) scale curve across Qwen 0.8/1.7/4/8B
  (b2_cos_scale.py; embeds downloading).

## STRENGTHENING SESSION SUMMARY (2026-07-10, RESEARCH_LOG 30-39) — read this first
Robustness/challenge pass. Net: core claims hardened, two vivid claims disproved.
- HARDENED: ablation reasoning-necessity survives variance-matched control (concept
  removes 1.2% variance, out-damages 37%-variance actPC; E31). Cartography validated
  CAUSALLY — workspace ablation preserves sentiment/syntax/formality decodability but
  destroys reasoning-bridge readability 77→30% (E33). C5 on-demand emotion is
  conceptual+specific (paraphrase 85%; E32). J-lens beats a least-squares regression
  transport 0.37 vs 0.13 pass@1 — the averaged-Jacobian construction carries genuine
  sensitivity info (E38).
- DISPROVED (retracted): readability(hold)↔causality(broadcast) dissociation and the
  functional read/HOLD/broadcast pipeline — under a consistent per-layer-rate metric
  BOTH readability and causal potency peak at broadcast; "hold" was a rank-1
  best-layer ONSET artifact (E36,37). Content-type sub-bands also retracted (E36).
- SHARPENED: capacity is SERIAL (rotates ~1 concept/position, not parallel; E35).
- INCONCLUSIVE (capability-limited at 2.3B): hallucination self-knowledge (E2B knew
  all facts; E34); creativity-via-injection (Leo's idea; mechanism + dose-response
  cliff confirmed, but no divergence boost at the narrow usable strength; E39,
  CREATIVITY.md) — both need a bigger model.
- ★ NEW SAFETY HEADLINE (E40): the WORKSPACE encodes confabulation uncertainty that is
  INVISIBLE at the output. Real vs fictional countries: output equally, fully confident
  (entropy 0 both — confidently confabulates fake capitals), but workspace-readout
  entropy 1.62-3.11 (real, incl. multi-token names) vs 9.01 (fictional). Workspace-
  entropy is a PERFECT confabulation detector (AUROC 1.000) where output confidence is at
  chance (0.54). Tokenization confound CLOSED (multi-token real names, matched token
  count to fictional, still low entropy — E40 v3). The paper's safety motivation
  demonstrated concretely + independently. KNOWLEDGE-GENERAL: AUROC 1.000 across 3
  domains (capitals, element symbols, book authors — E41); model confidently confabulates
  famous real authors for fake titles (output entropy ~0) while workspace entropy ~10.
  Strong POST-2 / standalone safety result; follow-ups (bigger-model/rental): graded
  knowledge-boundary, held-out AUROC vs established probe detectors, scale curve.
- Surviving POST-1 spine (reframed): three-regime GEOMETRY (early output-orthogonal →
  late output-aligned; solid, corpus-robust, cross-family, scale-universal); steering
  strong/surgical/J-lens-privileged/cross-family; readability AND steering both
  concentrate late; ablation reasoning-necessity (variance-controlled). Gemma's
  low-‖J‖ mid-band is architecture, not a functional buffer. Drop the pipeline drama.

---

## (original Night-3 scorecard below; causal rows corrected in place)
# Findings scorecard — workspace replication on Gemma 4 E2B (2.3B), as of Night 3

Consolidated, blog-ready summary. Numbers are the CORRECTED (post-bug-fix) values.
Full detail + caveats in RESEARCH_LOG.md (entry numbers cited). Two posts' worth.

## What the setup is
- Model: `unsloth/gemma-4-E2B-it` (2.3B effective), on an M4 Pro / 24 GB / MPS.
- Lens: Jacobian lens fit locally, 200 wikitext prompts, overnight. Corpus-robust
  (reproduces on a disjoint refit). Readouts validated against `hf().logits`.
- Method note: causal readouts MUST use `hf().logits` (or a pre-norm-residual +
  unembed); `model.forward`+`unembed` double-norms (corr 0.29). rank-1 hit rates are
  bf16-nondeterministic across process launches — report rank≤k (Entry 20).

## POST 1 — Does the workspace replicate at 2.3B? (mostly yes, honestly)

| Claim | Result at 2.3B | Verdict |
|---|---|---|
| Lens reads intermediates, beats logit lens | J-lens ≫ logit lens on all 6 suites (typo .98 vs .05) | ✅ strong |
| Lens reads inferred, not just present, concepts | multihop bridge readable 89% incl. when model answers wrong | ✅ (Entry 17,F3) |
| Concepts are causally steerable via lens swaps | 83.6% preference-flip @ s2 (paper: 54% Haiku / 70% Sonnet+Opus on multihop swaps, different metric — same ballpark) | ✅ strong (E14) |
| J-lens dir is the privileged causal handle | J-lens 84% ≫ unembed 30% ≫ concept 14% > random 8%, all p<1e-4 | ✅ strong (E14) |
| Three-regime GEOMETRY of the Jacobian | early output-orthogonal / mid low-‖J‖ / late output-aligned; cos 0→0.6, effrank low→full | ✅ solid, corpus-robust (E1) |
| Readability & causal steering both concentrate in the LATE/broadcast band | per-layer readability RATE and causal potency both peak ~L24-33 | ✅ (E8,37) |
| ~~Readability(hold) ≠ causality(broadcast) dissociation~~ | RETRACTED — both peak at broadcast; "hold" was a rank-1 best-layer ONSET artifact, not a readability peak. Functional read/HOLD/broadcast pipeline NOT supported | ❌ retracted (E36,37) |
| The Gemma mid-band low-‖J‖ zone is a functional "hold buffer" | NO — it's a Gemma-architecture geometric feature (B2: absent in Qwen), concepts only ONSET there | ❌ (E28,37) |
| Ablating workspace breaks reasoning | concept-subspace ablation: multihop Δ4.27 vs random Δ0.00 | ✅ strong (E16) |
| ...while preserving automatic tasks | NO — also hurts fluency (func+content NLL). One-directional at 2.3B | ⚠️ partial (E16,v3) |
| Reasoning-damage is concept-SPECIFIC, not variance-removal | concept removes 1.2% variance but out-damages actPC (37% variance); damage/var 20.1 vs 0.58 — survives variance-matched control | ✅ strong (E31) |
| Corpus-independence | geometry + eval reproduce on disjoint-corpus lens (~2%) | ✅ (E3) |
| Steering is surgical (local), not context-blanketing | last-position-only swap = all-positions (both 84%) | ✅ (E24) |
| Cross-family generality | Qwen3.5-4B: alignment gradient + causal steering (80% vs 27% null) replicate | ✅ (E25) |

Honest headline: the workspace is real and causally load-bearing at 2.3B; the
clean fluency-preserving DOUBLE dissociation is a bigger-model luxury (matches
the paper's own Haiku-vs-Sonnet gap). Our novel contribution: the read→hold→broadcast geometry and
the readability↔causality dissociation, tying the "three phases" geometry
(arXiv 2605.09011) to causal steering + the paper's readability.

## POST 2 — Cartography of the automatic 90%, and a workspace you can load on command

| Finding | Result | Entry |
|---|---|---|
| Automatic capabilities score LOW workspace-overlap (suggestive of "outside") | sentiment, grammatical-number, factuality, language-ID, formality, self-reference all decodable early (L0-8), overlap ~0.006-0.05 | E17,18,21 |
| ...RESOLVED causally: workspace ablation PRESERVES sentiment/syntax/formality decodability (1.0→1.0) while DESTROYING reasoning-bridge readability (77%→30%) | ✅ causal double dissociation (E33) |
| (the geometric overlap metric was weak — E30 — but the causal ablation test cleanly confirms automatic capabilities are outside the workspace) | | E30→E33 |
| Emotion enters the workspace ON DEMAND | "concentrate on X" → emotion readable 98% (rank≤10) vs 0% control; median rank 1 vs 1578 | E17 |
| Recognize vs report dissociation (emotion) | recognition automatic (outside WS) + volitional report (pulled in) — the EQ analogue of the paper's sentiment/experiential-language split | E17 |
| On-demand selectivity DOES replicate at 2.3B | (Night-2's "selectivity failed" was ill-calibrated tasks; C5 rescues it) | E17 vs E11 |
| Total suppression at 2.3B | "do NOT think about X" = 0% = control (paper: ignore < focus but NOT zero — Claude keeps a residue) | E19 |
| Workspace sub-bands are content-type-specific | held emotion peaks in broadcast L24-33; computed intermediates in hold L17-23 | E22 |
| Voluntary-loading capacity ~1-2 concepts | count readable saturates at 1-2 (paper uses up to ~25 active J-lens vectors at Claude scale, different protocol) | E23 |
| SAE: reconstructs but doesn't steer or detect inferred | FVU .24; steering 7%; surface features miss inferred concepts (lens reads "disposed to say", SAE reads "lexically there") | E12,17 |
| Self-reference is an outside-workspace feature | self/other, occurrent/standing all decodable early, overlap <0.02 | E21 |
| Workspace holds the TRUE fact under a lie-instruction (safety) | true answer rank-1 in workspace 12/12 even when told to state a falsehood | E27 |

## Honest inconclusive / limitations (state these plainly)
- Ignition (sharp concept resolution): NOT replicated as set up — needs the paper's
  per-pair threshold-relative protocol (E26).
- Clean deception dissociation (output-lie while workspace-conceals-truth): can't show
  at 2.3B — E2B won't cleanly lie (glitches to a special token), so only the
  workspace-holds-truth half is demonstrated (E27).
- Full ablation double dissociation: one-directional at 2.3B (reasoning needs the
  workspace; fluency not cleanly spared) (E16).
- Method: rank-1 hit rates are bf16-nondeterministic across process launches — report
  rank≤k (E20).
- C3 workspace-supervised training: NOT attempted — risky on throttled MPS AND the
  mechanism (graceful use of early commitment) looks capability-limited at 2.3B
  (Night-2 poetry: E2B blurts injected targets). Needs a bigger model / dedicated run.

Theme across POST 2: 2.3B has the workspace MACHINERY (readable, causal, on-demand)
but shrunken CAPACITY and ROBUSTNESS (1-2 concepts, no rebound, brittle steering,
partial ablation dissociation). "The architecture is there; scale buys the room."

## Cross-family (B1, Qwen3.5-4B) — DONE
- Output-alignment gradient GENERALIZES: cos(jlens,unembed) rises 0.14→0.79 early→late,
  effrank expands (192→2269), like Gemma. The "transport needed early, redundant late"
  mechanism is family-general (also matches the Three Phases paper on Qwen).
- Causal steering GENERALIZES: J-lens swap flips 80% vs 27% random null (band L23-30).
- BUT Gemma's sharp mid DEAD-ZONE ("hold" band, ||J||≈1) is ABSENT in Qwen (smooth
  ||J||~40-70). So the sharp three-regime (read/HOLD/broadcast) is Gemma-specific;
  the underlying alignment progression is universal. (Qwen random-null floor higher,
  27% — base model more perturbation-sensitive.)

## Scale curve (B2, lens-only geometry, Qwen 0.8B/1.7B/4B/8B + Gemma 2.3B) — DONE
- effrank expansion (low early → high late, ~0.8 late) is UNIVERSAL across all sizes
  and both families — present from 0.8B up, not emergent with scale. The core
  regime signature is a general property of decoder LMs.
- Gemma's sharp mid DEAD-ZONE (mid||J||/max=0.003) is ARCHITECTURE-specific, not
  scale: smaller Qwens (0.8B/1.7B) lack it too (0.82/0.19). So read/HOLD/broadcast's
  vivid dead middle is a Gemma-family quirk; the alignment/rank-expansion geometry
  is what generalizes. (cos scale curve needs per-size embeddings — future.)

## Pending / future
- cos(jlens,unembed) scale curve (per-size embeddings); C3 training pilot (bigger
  model); ignition with paper's threshold protocol; clean deception on a lie-
  compliant model; B1-style causal on more families.
- C3 workspace-supervised training pilot: the big swing (train for earlier
  readability → planning/sample-efficiency transfer). Deferred to a dedicated setup.
- Ego-in-workspace via a task test (not declarative probes); subspace-SAE detection.
