> **Historical AI-assisted research notebook.** Entries preserve the exploration
> process and include superseded claims, implementation errors and later
> retractions. They are not ordered as a clean public preregistration record:
> predictions were sometimes recorded locally before runs and published
> retrospectively. See [RESULTS.md](RESULTS.md) for current claims.

# Research log — Gemma 4 E2B workspace replication

AI-assisted session, night of 2026-07-09 (start 23:03 CEST), directed by Leo
Baldock.

---

## Entry 1 — The Jacobian lens has three layer regimes, and the "workspace band" spans two of them

**Motivation.** Earlier we found (F2) that raw-unembedding directions steer almost
as well as J-lens directions (44% vs 61%), and a single-layer sweep showed a
strange profile: J-lens steering works at L5-12, dies at L14-23, and returns at
L24-32 where *unembedding* steering actually beats it. Leo asked the sharp
question: what makes the Jacobian privileged, why does unembed work anyway, and
what does that tell us about other readout methods. This entry answers it from
the geometry of the fitted Jacobians alone (no model forward passes).

**Method.** For every layer L, using only the fitted lens and the (tied)
unembedding matrix W_U:
- `cos(jlens, unembed)`: angle between the J-lens steering direction
  `normalize(J_L^T (W_U[t]·s))` and the raw unembed direction `normalize(W_U[t]·s)`,
  averaged over the 90 swap-target tokens (`s` = 1+RMSNorm weight).
- `||J||`, `||J−I||`, top singular value, effective rank (participation ratio of
  singular values) of each J_L.
Then joined against two independent measures already on disk: lens rank-1
readability per layer (from the eval suites) and single-layer causal flip rate
(from the L2–L34 probe-swap sweep, n=70).

**The joined table (the key artifact):**

```
  L  read@1   ||J|| effrank cos(j,u) causal_j causal_u
  4      42     8.4    49.5   -0.015      40%      29%
  6      74    18.2    19.3   -0.034      41%      23%
  8       9    61.9    15.0   -0.032      39%      11%
 10       3   197.0    14.7   -0.018      37%      13%
 12       2   272.5    25.1   -0.017      53%      10%
 14       2     1.1    24.5    0.001       6%       0%
 16       8     0.9    37.4    0.005       7%       4%
 18      24     2.0    37.5    0.004       3%       3%
 20      31     4.5    40.7    0.005       6%       3%
 22      29     7.8    37.7    0.006      10%       7%
 24      11     2.3   323.9    0.175      40%      61%
 26       5     2.7   602.8    0.350      43%      67%
 28      30     4.0   758.1    0.461      40%      63%
 30       1     5.2   863.8    0.501      41%      57%
 32       3     6.7   940.2    0.509      37%      43%
```

**Three regimes:**

1. **Early (≈L5–L12): high-gain, low-rank, output-orthogonal transport.**
   ||J|| is large (up to 272) and effective rank is low (~15–25): a perturbation
   here is strongly amplified toward the output along a *few* directions. The
   J-lens steering direction is essentially orthogonal to the raw unembed
   direction (cos ≈ 0). Consequence: you can steer here, but *only* through the
   Jacobian transport — raw-unembed injection barely works (13% vs J-lens 37% at
   L10). This is where the transport is genuinely privileged.

2. **Middle (≈L13–L23): near-zero-gain "holding" zone.**
   ||J|| collapses to ~1–8. On average the final layer is nearly insensitive to
   a single-layer perturbation here, and single-layer causal injection is dead
   (3–10%). **Yet lens readability peaks here** (L18–22: 24–59 rank-1 hits, among
   the highest anywhere). So the concept is *present in direction but de-amplified
   in output-gain*: readable, held, not currently driving the output. Readout uses
   `softmax(W_U·norm(J h))` — the `norm()` rescales, so a tiny-magnitude but
   correctly-pointed `J h` still reads out. This is a genuine
   **readability / single-layer-causality dissociation**, confirmed by three
   independent measures (readability up, ||J|| down, causal flip down).

3. **Late (≈L24–L33): high-rank, output-aligned.**
   Effective rank explodes toward full (324→1025) and cos(jlens,unembed) rises
   0.18→0.60. The residual has largely rotated *into* the output basis, so the raw
   unembed row is already a good steering direction — unembed injection works
   (61% at L24) and even beats the (now diffuse, near-full-rank) J-lens transport.

**This answers Leo's three questions directly:**
- *Why is the Jacobian privileged?* Because in the early/middle regime the
  representation is not in the output basis (cos≈0); the Jacobian is the low-rank,
  high-gain map relating the two, and nothing that assumes the output basis can
  read or steer there.
- *Why does unembed work as well as it does?* Because our F2/band numbers are
  dominated by the *late* part of the band (L24–28), where the residual is already
  output-aligned (cos→0.5) and the raw unembed row nearly suffices. Unembed works
  precisely and only where the transport has become redundant.
- *What does this say about other readout methods?* A clean prediction: any
  output-basis method (logit lens, raw-unembed steering, direct logit attribution)
  will succeed late and fail early/mid; only transport-aware methods (tuned lens,
  Jacobian lens, and — to be tested — SAE features trained at the layer) can read
  or steer in the early/mid regime. The L12 SAE now training is a direct test:
  L12 is deep in the output-orthogonal regime where unembed fails.

**What it CHALLENGES.** A naive reading of the workspace paper equates "the band
where concepts are lens-readable" with "the causal workspace." Here those come
apart: readability peaks at L18–22, but single-layer causal efficacy is zero there
and lives instead at L5–12 and L24–28. The band-swap's 61% causal flip almost
certainly gets its punch from the L24–28 layers, not the high-readability L18–22
ones. Testable (see below).

**Supporting split — what is readable where (rank-1 hits by suite × band):**
```
        suite  early L4-7  mid L17-23 late L24-30
         typo    57 (60%)     3 ( 3%)     8 ( 8%)   <- surface: early
    order-ops    33 (34%)    43 (44%)    11 (11%)   <- arithmetic intermediates: mid
 multilingual    70 (24%)   126 (43%)    45 (15%)   <- cross-lingual abstraction: mid
       poetry     1 ( 5%)     0 ( 0%)    16 (94%)   <- rhyme/planning: late
```
Surface/lexical readout (typo) resolves early; abstraction and arithmetic
intermediates are mid-weighted; planning is late. (Multihop is mixed, 46% early /
29% mid — not overclaimed.)

**Caveats.**
- The ||J||≈1 collapse in the middle is surprising given the residual stream's
  identity path (naively dh_final/dh_l ⊇ I ⇒ ||J||≥√d≈39). Getting ||J||≈1 means
  later layers' Jacobian nearly cancels the identity path *on the pretraining
  average*. The robust signals are cos (scale-free) and effrank (magnitude-
  normalized) plus the independent causal sweep, which all agree — so the
  dead-zone conclusion doesn't rest on ||J|| magnitude alone. Worth a sanity check
  that the estimator isn't attenuating (compare a per-position J vs the summed one).
- Single-layer efficacy ≠ multi-layer (band) efficacy. The band swap accumulates
  across 11 layers; the dissociation claim is specifically about *single-layer*
  injection.

**Follow-up experiment (needs GPU; queued for when SAE finishes):**
Decompose the L18–28 band swap into sub-bands L18–23 (high-readability, low-gain)
vs L24–28 (output-aligned). Prediction: L24–28 alone reproduces most of the 61%
flip; L18–23 alone does little. If so, "readable workspace" and "causal workspace"
are different layer sets at this scale — a real refinement of the paper's picture.

Artifacts: `geometry_analysis.py`, `out/geometry_analysis.json`.

---

## Entry 2 — Literature positioning, the confound check, and a read/hold/broadcast hypothesis

**Novelty audit (did this the honest way — searched first).** Two findings reshape
how Entry 1 should be framed:

1. **The three-phase geometry is not ours to claim.** "A Geometric Perspective on
   Next-Token Prediction: Three Emerging Phases" (arXiv 2605.09011, Qwen2.5 &
   OLMo2, 1B–32B) already reports three geometric phases across depth
   (seeding→hoisting→focal convergence), with the late phase writing the winner
   "aligned with the unembedding." That is purely observational next-token
   geometry. **Our contribution is not the phases** — it is (a) defining them on
   the fitted Jacobian J_L (norm/rank/output-alignment of the *transport*, not the
   representation), and (b) tying them to *causal steerability* (the lens-swap
   sweep) and to the *workspace paper's readability band*. The readability/
   causality dissociation (below) is the genuinely new bit.

2. **Neel Nanda's review pre-states our deepest risk.** His #1 critique of the
   workspace paper: "the question is not why models think in terms of J-Lens, but
   why J-Lens is aligned enough with how the model actually thinks to be useful."
   Entry 1's geometry is a quantitative answer: J-lens is ~orthogonal to the output
   basis in the early/middle regime (cos≈0), so where it reads/steers there, it is
   demonstrably NOT just re-reading the output logits. It earns its keep exactly
   where the logit lens fails (F1). The J-lens is most trustworthy in the early/mid
   regime and most redundant (with raw unembed) late.

**Confound check (Leo's Brazil/Amazon worry = Nanda's linear-relationship worry).**
Do probe-swap flips just exploit answer tokens being close in unembedding space?
No. Flip success is uncorrelated with answer-pair unembed cosine:
- flipped items: mean answer-cos 0.333; not-flipped: 0.325 (delta +0.008)
- point-biserial r(answer-cos, flip) = +0.03 (n=70)
The 0.33 baseline is just same-category clustering (currencies near currencies).
Within that, proximity does not predict flips — so the swap is editing an
intermediate, not riding output-space geometry.
Artifacts: `confound_unembed_sim.py`, `out/confound_unembed_sim.json`.

**Hypothesis (the spine of the blog narrative): read → hold → broadcast.**
The three regimes look less like "a workspace band" and more like a pipeline:
- **L5–12 (high-gain, output-orthogonal):** surface/lexical processing; strongly
  steerable only through the transport.
- **L13–23 (near-zero-gain hold):** abstract intermediates are *parked* here —
  maximally lens-readable, but quiescent (a single-layer poke doesn't reach the
  output). GWT would call this content held but not yet broadcast.
- **L24 onward (output-aligned):** effrank explodes, ||J|| rises, cos jumps,
  causal efficacy returns. This looks like the **broadcast / ignition** point.
This *relocates* ignition: the paper associates ignition with workspace onset;
our data put the causal onset at the L23→L24 boundary, one regime *after* the
readability onset (~L18). Readable-onset and causal-onset are different layers.

**Direct test (queued, GPU):** `band_decompose.py` splits the L18–28 swap into
hold (L18–23) vs broadcast (L24–28). Prediction: broadcast≈full-band 61%, hold≪
that. If so, "readable workspace" ≠ "causal workspace" at 2.3B.

**Honest tautology caveat.** The lens targets the final layer, so "closer to
output ⇒ higher cos, higher gain" is partly built in. What is NOT tautological and
survives: (i) the *low-rank, high-gain, output-orthogonal* early regime (distance-
to-output predicts neither low rank nor high gain), and (ii) the readability/
causality *dissociation* at L18–23 (distance-to-output predicts both rise
together; instead readability is high while causal gain is ~0). Those two are the
load-bearing, non-trivial observations.

Refs: `REFERENCES.md`.

---

## Entry 3 — Statistics pass (R2) + regime robustness + a complementarity finding

**Regime structure is corpus-independent (R2 for the geometry).** Re-ran the
Entry-1 geometry on the disjoint-corpus off200 lens (50 different wikitext
prompts). Every regime signature reproduces to ~2%: L12 cos −0.017 both, ||J||
272 vs 280; L24 cos-jump 0.175 vs 0.177; L33 effrank 1025 vs 1015; dead-zone
||J||≈1 both. The three regimes are a property of the model, not the fit.
Artifacts: `out/geometry_analysis_off200.json`.

**Wilson 95% CIs and paired McNemar (R2 for the causal rates), n=70:**
```
  J-lens          43/70 = 61.4%  [49.7, 72.0]
  unembed         31/70 = 44.3%  [33.2, 55.9]
  concept-vector  10/70 = 14.3%  [ 7.9, 24.3]
  random           3/70 =  4.3%  [ 1.5, 11.9]
  McNemar J-lens vs unembed:  p=0.073  (ns)   <- NOT significant at n=70
  McNemar J-lens vs concept:  p<0.0001 (***)
  workspace vs control band:  p=0.19   (ns)   <- NOT significant; drop this claim
```
**Claims we may make:** J-lens ≫ random and J-lens ≫ concept-vector (both robust).
**Claims we must NOT make at this n:** J-lens > unembed, and workspace-band >
control-band. The earlier "control band also flips a lot" hand-wringing is now
settled by the test: that comparison is simply underpowered; stop leaning on it.
To settle J-lens vs unembed honestly would need ~2× the items (a 25-vs-13
discordant split extrapolates to significance near n≈140). Queued as optional.
Artifacts: `stats_summary.py`.

**Complementarity — the sharpest new causal nugget.** J-lens and unembed flip
largely *different* prompts, not the same ones:
```
  both=18   J-lens-only=25   unembed-only=13   neither=14
  union (either handle) = 56/70 = 80%   Jaccard = 0.32
```
Two directions for the *same* concept — one output-orthogonal-transported
(J-lens), one raw output-basis (unembed) — are **complementary causal handles**,
and their union (80%) far exceeds either alone (61%, 44%). This is the concrete
form of the "two remote controls on different frequencies" idea, and it sharpens
the answer to Leo's original F2 question: alternative readout directions for a
concept are not interchangeable substitutes but partially independent levers.
**Prediction:** SAE features (a third, sparse basis) should flip a further slice
of the `neither`=14, if the sparse basis captures early/mid-regime content the
output basis misses. Testable once the L12 SAE finishes.
Artifacts: recomputed in `stats_summary.py` context.

**Negative result (tested and rejected a clean explanation).** Natural
hypothesis: J-lens wins on output-*orthogonal* concepts (transport needed),
unembed wins on output-*aligned* ones. Tested by splitting the four flip-groups
by each concept's band-averaged cos(jlens,unembed):
```
  J-only        n=25  mean cos +0.148
  unembed-only  n=13  mean cos +0.160
  both          n=18  mean cos +0.158
  neither       n=14  mean cos +0.148
```
Identical across groups → **rejected**. Per-item output-orthogonality does not
predict which handle flips. The complementarity is real but not a simple geometric
consequence of alignment; what determines it (bridge-holding strength, prompt
structure, competition from the true answer) is open. Recorded so the blog does
not over-tidy the "two remote controls" story.

---

## Entry 4 — An honest limitation: the lens reads what the task uses, not what a reader infers

The worst eval suite is `association` (pass@1 0.216). Its items are latent
situational inferences: "She kept his coffee mug on the counter, washed it every
morning…" → **grief**; "turned down the wine, hand on the table" → **pregnant**.
The target concept is never lexically present and is not a computational
intermediate the model must form to continue the text.

Rank distributions (min-over-layers best rank per intermediate):
```
                 suite    n  medRank  <=10  <=1000  medLayer
             multihop     94       1   89%    100%       14
          association    102     370   22%     66%       12
         multilingual    428       1   69%     86%       17
                 typo     96       1   98%    100%        5
```
The lens nails concrete/computational/surface content (multihop, typo,
multilingual: median rank 1). For association it is weak: median rank 370, and
**34% of these concepts never enter the top-1000 (of 262k) at any layer**.

Two readings, stated honestly:
- **Pro-workspace:** this is what the workspace hypothesis predicts. The model
  reads out concepts a task *computationally requires* (the bridge entity it must
  resolve), not every association a human reader could draw from the scene. The
  emotional subtext isn't "pulled into" the workspace by a plain continuation
  task, so it stays in automatic processing — exactly the paper's distinction.
- **Skeptical:** the eval's single human-authored label ("grief") is one of many
  valid readings; the model may represent a different-but-valid concept, so a low
  score could be label ambiguity rather than genuine absence. The lens's
  single-token limitation is not the cause here (grief/lie/poverty are single
  tokens), but subjectivity of ground truth might be.

Either way it's a good, non-cherry-picked datapoint for the post: the lens is a
readout of *functional* content, and its failures are informative about what the
model is and isn't doing.
Artifacts: computed from `out/lens_eval_results.json`.

---

## Entry 5 — Design for the paper's core claim (ablation double-dissociation). NOT YET RUN.

This is the most important unbuilt experiment and I deliberately did NOT rush it
at 1am — it has two subtleties that a hasty implementation would get wrong.

**Claim under test.** Ablating the J-space (top workspace directions) should break
*flexible/reportable* tasks (multi-hop, translation, analogy, summarization) while
*preserving automatic* ones (continuation, surface parsing, sentiment). A random-
subspace ablation of equal rank should break neither selectively. That double
dissociation is the paper's central causal argument; readout and single-concept
swaps (which we have replicated) are weaker evidence.

**Subtlety 1 — what subspace to ablate.** "Top-k J-lens directions" needs a
task-agnostic definition. Proposal: at each band layer L, take the top-k right-
singular vectors of (W_U · norm · J_L) — the residual-space directions that most
drive the output logits through the lens transport. Ablate = project h onto their
orthogonal complement during the forward pass. Control = k random orthonormal
directions, same layers.
  *Critical refinement from Entry 1:* in the band, ||J_L|| is ~0 for L18-23 and
  only structured at L24-28. So the consequential subspace lives at L24-28. Ablating
  L18-23 will likely do little regardless of task — which is itself a prediction.
  Run the ablation (a) across the full band and (b) restricted to L24-28, and expect
  (b) to carry the effect. This ties the core-claim test back to the pipeline story.

**Subtlety 2 — the metric (the trap we already hit twice).** "Task broken" must be
measured on the model's *behaviour*, not lens readability (circular — we're
ablating the lens subspace). But greedy behavioural grading on an IT model is
exactly what corrupted probe-swap v1 (chat filler, trailing space). Use the
preference metric: for multi-hop, P(correct answer) − P(a matched distractor) at
the answer position; task is "broken" if the margin collapses. For an automatic
control task use next-token loss / top-1 fluency on held-out text (should be
preserved). Do NOT use greedy-decode accuracy.

**Datasets.** Flexible: `lens-eval-multihop` (have it, with answer + a distractor).
Automatic: next-token loss on wikitext (have the loader) and `lens-eval-typo`
(surface). The shipped `selectivity-language/linecount/dual-task` test the
*readability-on-demand* form of selectivity (F4, in tonight's pipeline), which is
a different and complementary cut.

**Predicted result table (pre-registered):**
```
                        multihop margin   wikitext NLL   typo
  no ablation                 baseline       baseline    baseline
  J-space ablation L24-28     collapses      ~unchanged   ~unchanged
  random ablation L24-28      ~unchanged     ~unchanged   ~unchanged
```
Disconfirms the paper if: random ablation hurts multihop as much (then it's brain
damage, not workspace-specific), OR J-space ablation hurts wikitext/typo as much
(then the subspace isn't flexible-task-specific), OR J-space ablation leaves
multihop intact (then the band isn't necessary for reasoning).

**Cost.** k-sweep × 3 conditions × 2 task sets, forward-pass only, ~30-45 min GPU.
Runnable next session; needs the careful metric wiring above, not a 1am hack.

---

## Entry 6 — Refinement/self-correction: "readability" is heterogeneous, so no single "hold duration"

Tried to quantify a clean read→broadcast lag for multihop bridges. The best-
readability-layer distribution is **bimodal**, not unimodal:
```
  L1:7  L5:26  L6-7:10  ...  L17-23:22  ...  L33:5   (rank<=10, n=84)
```
A large spike at L5 and a separate mid-cluster at L17-23. Reporting a "median
18-layer hold" (my first instinct) would be **misleading**, because the early
spike is almost certainly *surface lexical priming* — the prompt's own tokens
echoing toward associated entities — not the model's *computed* bridge. Multihop
bridges are not lexically in the prompt, but strongly co-occurring tokens are, and
the early regime (L5-12) is exactly where surface/lexical content reads (Entry 1
suite split: typo 60% early).

Honest refinement of the pipeline story:
- "Readability" conflates two things: (a) early surface/lexical echo (L5-ish),
  (b) mid computed reasoning intermediates (L17-23). Entry-1's suite split already
  showed this (multihop 46% early / 29% mid; typo mostly early; multilingual/
  order-ops mid).
- Only the **mid-cluster reads (L17-23) cleanly precede the L24 broadcast onset**,
  consistent with hold→broadcast. The L5 spike is a different phenomenon.
- So the read/hold/broadcast pipeline is cleanest for tasks whose intermediates are
  genuinely *computed* (multilingual abstraction, arithmetic), and muddier for
  multihop where surface priming contaminates early readability.
Takeaway for the post: do NOT headline a single hold-duration number. Say the
mid-layer computed intermediates are readable ~5-10 layers before they become
causally potent, and flag surface-echo as a confound in the early regime. This is
a self-correction from over-tidying — recorded deliberately.

---

## Entry 7 — Validation: the effective-rank explosion is real, not a noise-floor artifact

Checked whether the L24+ effrank rise (15→1025) is spurious (tiny-||J|| with a flat
near-zero spectrum would inflate the participation ratio). Singular-value spectra
(normalized by top SV), energy fraction in top-k:
```
  L 6: E(top10)=0.89  sv100/sv0=0.004  sv500/sv0=0.000   (low-rank, concentrated)
  L12: E(top10)=0.90  sv100/sv0=0.010  sv500/sv0=0.000   (low-rank, concentrated)
  L24: E(top10)=0.71  sv100/sv0=0.033  sv500/sv0=0.017
  L28: E(top10)=0.47  sv100/sv0=0.044  sv500/sv0=0.031
  L33: E(top10)=0.32  sv100/sv0=0.063  sv500/sv0=0.048   (energy genuinely spread)
```
Real. Top SV stays 2–4 late (a real map, not noise), while energy progressively
spreads: top-10 holds 90% early but only 32% at L33, and the 500th SV is ~5% of the
first (vs ~0 early). So late J is a genuinely high-rank, near-isotropic map;
early J is genuinely low-rank/concentrated. The regime characterization stands and
sharpens: early = sharp low-rank high-gain rotation; late = diffuse near-identity-
like map (consistent with the residual already sitting near the output basis).

---

## Entry 8 — CAUSAL TEST of the pipeline (band decomposition). Hypothesis confirmed, with a refinement.

Ran `band_decompose.py` (GPU, after SAE): split the L18–28 workspace swap into
sub-bands, same metric/denominator as probe_swap2 (n=70, full-band ref 61.4%).
```
  early L5-12       42.9%
  hold  L18-23      27.1%
  broadcast L24-28  54.3%
  full  L18-28      61.4%
```
**Confirmed (the Entry-1/2 prediction):** the broadcast sub-band L24–28 alone
delivers 54.3% = **89% of the full band's causal effect**, while being *less*
lens-readable than the hold zone. Peak readability (L19: 59 rank-1 hits) sits in
the hold zone, which is causally weaker. So the readability↔causality dissociation
holds **in direction**: the most-readable layers are not the most causally potent.

**Refinement (honest, against my own strong claim):** the hold zone is NOT causally
inert. Single-layer injection there was 3–10% (Entry 1), but injecting across all
6 hold layers *cumulatively* gives 27.1% — well above the 4.3% random null. So held
content *is* causally reachable; it just contributes weakly per layer and needs
many layers (or is mediated downstream by the adjacent broadcast machinery it feeds
into — a confound I can't rule out, since L18–23 flows into L24–28). The clean
"readable but causally dead" binary is too strong. Correct statement: **causal
potency is a gradient that peaks at the output-aligned broadcast band, not at the
readability peak** — and single-layer vs cumulative injection tell different
stories in the hold zone.

Net: the read→hold→broadcast framing survives as the paper's spine, stated as a
gradient rather than a hard three-way split. Broadcast L24–28 is the causal
workspace; the hold zone is where content is most readable and only weakly/
cumulatively causal.
Artifacts: `band_decompose.py`, `out/band_decompose_results.json`.

---

## Entry 9 — F4 selectivity (language): NULL, but the test is confounded — my design error

`selectivity_readability.py` on selectivity-language: the language label
(French/France/Paris…) is rank-1 readable in BOTH framings for all 8 passages —
explicit 100%, automatic 100%, delta 0. On its face this fails to replicate the
paper's "content pulled into the workspace on demand" selectivity.

But this is a **bad test, not a clean refutation** — and the flaw is in my design,
not the model. The "automatic" control is *continue the passage*. You cannot
continue a French passage without representing that it is French. So the language
concept is task-relevant in BOTH conditions; there is no "concept not needed"
control here. Both being at ceiling is exactly what a confounded design predicts.

The paper's selectivity needs a task where the target concept is genuinely
*irrelevant*. The shipped `selectivity-linecount` dataset is the right instrument:
line-length counting does not require knowing the passage's content/language, and
its conditions (none/continue vs direct/letter) contrast automatic vs explicit
where the counted number is truly optional. Running that next
(`selectivity_linecount.py`). Lesson logged: I picked the convenient dataset over
the valid one; caught on inspection of the null.
Artifacts: `selectivity_readability.py`, `out/selectivity_readability_results.json`.

---

## Entry 10 — L12 SAE trained; reconstruction OK; my alignment test was mis-posed

Trained a TopK SAE (16384 features, k=64) on E2B-it L12 residuals, 24M tokens
(the usable checkpoint; see note on the missing 30M final save). `sae_analysis.py`:
- **FVU = 0.235 at L12 (76.5% variance explained).** A real, usable SAE — not
  state-of-the-art (good SAEs reach 85–95%) but fine for a first laptop-trained
  pass at 24M tokens. Reconstruction is genuine.
- **Feature→J-lens alignment: median best|cos| = 0.090.** Looks damning but the
  test is **mis-posed**: I measured cosine between SAE decoder features and the
  J-lens *steering* direction (J^T·u), which is output-transport-aligned. SAE
  features are activation-reconstruction-aligned. At L12 those two spaces are
  ~orthogonal *by the central finding* (cos(jlens,unembed)≈0). So low alignment is
  expected and says nothing about whether an SAE feature *encodes* the concept.
  (0.09 is ~3.5× the random-chance cosine 1/√1536≈0.026, so weakly above chance.)

The correct "SAE as a third readout/steering basis" test finds each concept's SAE
feature from *activations* (encode L12 activations on concept-bearing contexts,
take the top feature), then steers with its decoder vector and measures flips —
especially on the 14 "neither" items J-lens/unembed missed (Entry 3 prediction).
That is a clean next-session experiment; tonight establishes the SAE exists and
reconstructs. Do NOT report the 0.09 as evidence of anything.
Artifacts: `sae_analysis.py`, `out/sae_analysis_results.json`; SAE at
`out/sae-l12/v7w761i5/24002560/`.

---

## Entry 11 — Selectivity (readability-on-demand) did NOT cleanly replicate at 2.3B

Both shipped instruments failed to give a usable test, for opposite reasons:
- **language** (Entry 9): ceiling — language label always rank-1 (explicit=auto=
  100%), because the "automatic" control (continue the passage) still needs the
  language. Confounded control.
- **linecount** (this entry): floor — no number token band-readable in any
  condition (0/11 everywhere). Disambiguated by generation: E2B **ignores the
  counting question and just continues the passage** (asked "how many characters
  in the first line?" after "The first line has", it emits "men are created
  equal.", "painted white last summer", …). The model never performs the task, so
  there is no count concept to detect — not a layer-timing issue.

Honest conclusion: the readability-on-demand form of selectivity (the paper's core
claim B) **could not be tested on E2B with these datasets** — one saturates, one is
beyond the model. This is a genuine replication limit at 2.3B, consistent with
Nanda's "weaker/less clean on smaller models." To test selectivity here one needs
tasks calibrated to E2B's competence (something it can do but that makes the target
concept genuinely optional), or a larger model. Combined with the deferred
ablation-selectivity (claim A, Entry 5), **selectivity is the least-replicated part
of the paper on our model** — an important, fair thing for the post to state rather
than paper over. Not a refutation of the paper (which used far more capable Claude
models); a limit of what a 2.3B replication can show.
Artifacts: `selectivity_linecount.py`, `out/selectivity_linecount_results.json`.

---

## Entry 13 (2026-07-10) — CRITICAL BUG: double-norm readout suppressed every causal number

Found while building A1: the causal experiments graded logits via
`model.forward(ids)` then `model.unembed(hidden[:,-1])`. But `model.forward`
returns the HF text model's `last_hidden_state`, which is ALREADY post-final-norm;
`model.unembed` applies the final RMSNorm again → double norm. Verified: the
double-normed final-position logit vector correlates only **0.29** with the true
`hf().logits`, whereas hooking the last decoder layer's pre-norm residual and
unembedding it correlates **1.00**. So the correct readout is either `hf().logits`
or (pre-norm last-layer residual → unembed); `model.forward`+`unembed` is wrong for
absolute logits AND for token-pair rankings (double-norm applies the RMSNorm weight
twice, ≈ W_U·diag(w²) vs W_U·diag(w), a genuinely different readout map).

Blast radius: ALL causal steering experiments (probe_swap*, band_decompose,
altdirs, control, singlelayer, layersweep, earlyregime, sae_steer). NOT the
readability/geometry work — those use `lens.apply`, which grabs pre-norm residuals
via hooks and is correct (so F1, the three regimes, eval pass@k, poetry readouts,
selectivity, error-dissociation, the confound all STAND).

Impact is large and in the good direction. Re-running probe_swap2 workspace@s2 with
correct logits: baseline-prefers 70→73, flip rate **61.4% → 83.6%**. The bug was
*suppressing* our headline causal result; corrected, it exceeds the paper's Claude
range (54-70%). All causal numbers, comparisons (J-lens vs unembed/concept/random),
the complementarity union, band decomposition, and every McNemar/CI must be
recomputed on the corrected readout. Doing that now (consolidated rerun) before any
new experiment. Lesson: validate absolute readouts against `hf().logits` once, up
front; relative metrics hid this for two sessions.

---

## Entry 19 (2026-07-10) — White-bear: NO ironic rebound at 2.3B; and a C5 reproducibility flag

`c5b_whitebear.py`, emotion rank-1 in band while copying a carrier:
```
  concentrate-on X   26/50 (52%)
  do-NOT-think-of X   0/50 (0%)
  plain-copy          0/50 (0%)
```
- **No white-bear effect at 2.3B:** "do NOT think about X" leaves the emotion as
  absent from the workspace as plain copying (0%). The paper's larger models show a
  partial ironic rebound; E2B shows none — negation cleanly suppresses. Plausibly
  the ironic-process rebound needs more capability (another "scale buys nuance"
  datapoint). Real, and paper-relevant.
- **Reproducibility flag (RESOLVED in Entry 20):** the "concentrate-on" rank-1 rate
  varied 26-48/50 across process launches for byte-identical code. Cause: MPS bf16
  nondeterminism across processes — ~22 emotions sit exactly at the rank-1-vs-2
  boundary, and different launches' reduction orders round differently (each
  deterministic WITHIN a process). Fix: report rank≤10 (bf16-robust): modulate 98%,
  control 0%. White-bear's neg=0% is robust (it's a control-like floor). No rebound
  conclusion stands.
Artifacts: `out/c5b_whitebear_results.json`.

---

## Entry 57 (2026-07-13, overnight) — Tier-2 ignition VERDICT: E55's "Gemma ignition event at L12-13" is DEAD (share-metric artifact). Sharp models lock broadly; Gemma locks NOWHERE. Family contrast now artifact-free and layer-resolved.

`ignition_tier2.py` (delta metric = normalized logit difference, no rank-crossing
artifact; per-pair thresholds from HELD-OUT carrier half; near/far locking ratio per
layer). Pre-registered reads from E55:
```
  model        locked layers (near/far>1.5)      onset depth   profile shape
  Qwen-0.8B    L3-22 (nearly all)                 0.13         STRENGTHENS to the end (5.4 at L21)
  Llama-1B     L4-14 of 16                        0.27         persists to ~0.93, last layer drops
  Gemma-E2B    NONE (max 1.5 at one layer)         —           locked nowhere
```
- READ (a) FAILED, and that's the finding: E2B's tier-1 "threshold-locked switching
  at L12-13 (~35% depth ~ paper's onset)" did NOT survive the artifact-free metric.
  It was the share-metric rank-crossing steepness + threshold circularity, exactly
  the two pre-registered caveats. The explicit near/far control on the share metric
  was NOT sufficient; the delta + held-out design was necessary. Methods lesson
  worth a box in the post.
- READ (b) PARTIAL: sharp models do show locking with early onset (0.13/0.27, vs
  predicted 0.35-0.40) — earlier than Claude's ~0.38.
- READ (c) NOT REPRODUCED: neither open model shows Claude's onset-then-FADE shape.
  Qwen strengthens monotonically to the output; Llama persists to ~93% (weak
  fade-compatible signal in the last layer only). Claude's specific ignition
  location profile may be scale- or model-specific; what generalizes to small open
  dense models is "threshold-locked resolution exists, broadly, and grows with
  depth", and to Gemma-E-series "none at all".
- FINAL ignition picture for the posts: Gemma-4 E-series = NO ignition anywhere
  (artifact-free, layer-resolved); standard dense models = real ignition, broadly
  distributed, profile unlike Claude's. Family contrast (E48/53) fully vindicated
  and upgraded. Tier-1 (E55) stands ONLY as a methods cautionary tale.
Artifacts: out/ignition_tier2_{0.8B,llama-1b,2.3B}.json.

---

## Entry 56 (2026-07-13) — ★ KV-DOSE TEST CONFIRMED: E4B's dead zone lands exactly at ITS OWN pre-registered KV-share boundary (L24 of 42). Mechanism nailed.

`run_e4b_dose.sh` (fit 40 prompts dim_batch=2 on gemma-4-E4B, geometry): the
pre-registered prediction (from config BEFORE fitting: onset = n_layers -
num_kv_shared_layers = 42 - 18 = L24, depth 0.57) vs measured:
```
              boundary(config)  gain peak  collapse onset  floor   floor frac
  E2B (35L)      L15 (d 0.43)     L12        L13            L15     0.003
  E4B (42L)      L24 (d 0.57)     L21        L23            L24     0.009
```
- CONFIRMED: the dead zone tracks each model's own KV-share boundary, NOT a fixed
  depth fraction (0.43 vs 0.57). Collapse begins 1-2 layers before the boundary,
  floors AT it, in both. A generic depth story cannot produce this; the KV-sharing
  mechanism predicts it exactly.
- BONUS (not pre-registered, note as observed): the gain PEAK sits exactly 3 layers
  before the KV boundary in both models (L12/L15, L21/L24) — gain concentrates in
  the last layers that can still write fresh KV. E4B also shows a mid hump
  (L17-22) INSIDE what a depth-fraction account would call mid-network; its "dead
  zone" is strictly the post-boundary region. cos profile: 0.01 early -> 0.63-0.78
  late, aligned band overlapping the low-gain tail, same as E2B.
- With E49 (base = IT) + E52 (dense Gemma-3 = no dead zone) + this dose-response,
  the dead-zone mechanism claim is as strong as observational evidence gets short
  of retraining: it is the KV-share architecture, localized by each config's own
  boundary. Post-3 (detective story) headline material.
Artifacts: out/g4-e4b.jlens.pt, out/geometry_g4-e4b.json.

---

## Entry 55 (2026-07-13) — Paper-protocol ignition reanalysis (tier 1, offline): threshold-LOCKED switching found at L12-13 (~35% depth ~ paper's ~38% onset); late/mid "sharpness" was noise. PROMISING, NOT YET CLAIMABLE.

Leo asked whether to re-run ignition with the paper's protocol. Tier 1 = free offline
reanalysis of the E2B checkpoint (full per-pair/per-layer share curves were saved):
per-pair threshold (share crosses 0.5 on responsive-layer mean), share heatmap over
layer x (alpha - threshold), per-layer sharpness, PLUS a noise control the paper's
figures imply but we made explicit: near-threshold vs far-from-threshold max slope
(threshold-LOCKED switching vs generic curve roughness).
```
  region             near/far ratio      verdict
  L9                  1.82 (tiny abs)     ignore
  L12-13              3.19 / 2.56 (abs 1.3/2.8)   LOCKED — real switching
  dead zone L15-22    0.5-1.0             roughness, NOT ignition
  aligned L24-30      0.8-1.4             roughness, NOT ignition
  L31/L33             1.69 / 2.00         weak locking at the very end
```
- HEADLINE (tentative): under the paper's own threshold-aligned protocol, Gemma-E2B
  shows genuine threshold-locked sharp switching at L12-13 = 34-37% normalized depth,
  strikingly close to the paper's Claude ignition onset (~L38/100 = 38%). In Claude
  sharpness persists through the workspace; in Gemma the dead zone sits right after
  the onset and kills the signal. Reframe candidate: the ignition EVENT may replicate
  at matched depth; what Gemma lacks is the SUSTAINED sharp band.
- Our earlier "Gemma is gradual" (late-band width, E45/48/53) is NOT contradicted:
  the late band genuinely is gradual; it was just the wrong place to look for the
  paper's onset signature. Family contrast on aggregate late-band width stands.
- TWO CAVEATS before claiming (why tier 2 is needed):
  1. Share-metric intrinsic steepness: reciprocal-rank share moves fastest where the
     pair's ranks CROSS, which is near threshold by construction. The far-null
     handles noise but not this. Fix: layer-resolved DELTA metric (baseline-normalized
     logit difference, no rank-crossing artifact).
  2. Threshold-definition circularity: pair thresholds were derived from
     responsive-layer means, and L12-13 are among the most responsive layers, partly
     self-selecting their own near-threshold steepness. Fix: independent per-layer
     thresholds or thresholds from held-out carriers.
- TIER 2 (one GPU evening, after the E4B fit finishes — currently prompt 25/40):
  re-run E2B + Qwen-0.8B + Llama-1B saving full LAYER-RESOLVED delta curves with
  held-out-carrier thresholds. Pre-registered predictions: (a) E2B locked switching
  at ~35% depth survives the delta metric; (b) sharp models show locking onset at
  ~35-40% depth too (universal onset depth) and, if the paper's signature holds,
  locking that persists through their aligned band and fades at the last layers.
Artifacts: out/ignition_paper_e2b.json, figs/F6_ignition_paper_protocol.png (needs
re-render once tier 2 settles what's real).

---

## Entry 54 (2026-07-13) — FACT-CHECK PASS against the paper + Nanda's review (Leo's directive). Canonical reference facts for all drafting.

Re-read both sources; audited POST1_SKELETON, BLOG_OUTLINE, FINDINGS; fixed 7 issues.
VERIFIED FACTS (cite these, not memory):
- Paper: "Verbalizable Representations Form a Global Workspace in Language Models",
  transformer-circuits.pub, published JULY 6, 2026 (one week before drafting, NOT
  "late last year"). Models: Sonnet 4.5 (primary), Haiku 4.5, Opus 4.5, Opus 4.6.
- Steering: paper's multihop swaps succeed 54% (Haiku) / 70% (Sonnet+Opus); separate
  category-swap experiment: J-space components 59%, J-lens vectors 88% into top-5.
  Their success metric is NOT our preference-flip => our 83.6% is same-ballpark, not
  "exceeds". FIXED everywhere.
- Capacity: paper chooses sparsity k <= 25 active J-lens vectors and observes
  meaningfully-active counts align. NOT "holds 10-25 concepts on instruction" and NOT
  our hold-k protocol. Anchor loosely. FIXED.
- White bear: paper reports ignore-instruction presence LOWER than focus but NOT
  ZERO ("it is not zero"); the above-baseline rebound is the HUMAN effect they
  analogize. Do not say "Claude shows partial rebound". Ours: total suppression
  (0% = control). FIXED.
- Ignition: paper's sharpness appears AT workspace onset (~L38/100), persists through
  workspace layers, DISAPPEARS early AND LATE. Our blend protocol measures the late
  aligned band => ours is a band-convention VARIANT, not a verbatim rerun. Caveat
  added to skeleton + outline.
- Variance: "never more than 10%" of activation variance ✓ (matches our usage).
- Workspace span: ~L38 to ~L92 of 100 normalized ✓.
- Post-training: "Assistant reactions to user prompts, like empathy or safety
  concerns, appear in the model's J-space while it is still reading the user's
  message" ✓ (matches our 5c framing).
- Lens fit: paper uses 1000 pretraining-like prompts, Jacobians averaged over
  positions + corpus (ours: 200 wikitext — state the difference).
- NANDA REVIEW (Neel Nanda, LessWrong, July 6, 2026): calls it "a fantastic paper",
  is broadly persuaded; raises as an OPEN PUZZLE why Jacobians toward output logits
  read a differently-represented conceptual space ("somewhat mysterious"); raises the
  Paris ~= France + capital-direction linear confound but thinks interventions make
  it unlikely; sees J-Lens as useful-but-limited for audits (hypothesis generation);
  explains J-lens > tuned lens as sensitivity ("if the model thought about this an
  infinitesimal amount more, what would it say") vs correlation. His review does NOT
  discuss Haiku/small models — "Nanda's Haiku note" was OUR misattribution (the
  Haiku 54% number is the PAPER's); FIXED to "the paper's own Haiku-vs-Sonnet gap".
  Frame our geometry as ANSWERING his puzzle, not rebutting an attack.

---

## Entry 53 (2026-07-13) — ★ MECHANISM REFUTED by the pivotal cell: dense Gemma is GRADUAL too. Sharpness is FAMILY-wide and DISSOCIATES from the dead zone (Leo's challenge vindicated)

Leo challenged "every smooth model is sharp" because the one smooth GEMMA (g3-1b) was
unmeasurable. Built `ignition_delta.py` (baseline-normalized logit-difference: delta =
logit_A - logit_B per layer, normalized between its own alpha=0/1 endpoints; cancels
the additive contextual prior that floored g3-1b). Ran anchors + the pivotal cell:
```
  model            delta width   mid-band J    known (winner-fraction)
  Llama-3.2-1B       0.205        smooth        sharp (0.071)
  Qwen-0.8B          0.279        smooth        sharp (0.091)
  Gemma-4-E2B-it     0.400        DEAD ZONE     gradual (0.355/0.273)
  Gemma-3-1B dense   0.457 (n=11) smooth 0.166  was unmeasurable
```
- VALIDATION PASSED: anchors reproduce the known ordering under the new metric
  (sharp 0.21-0.28 << gradual 0.40), and the metric fixed the g3-1b floor
  (11/16 pairs measurable vs 0/20).
- ★ THE PIVOTAL CELL REFUTES THE MECHANISM: dense Gemma-3-1B, with NO dead zone and
  healthy mid-band gain, is the MOST gradual model measured (0.457, near the 0.5
  linear ceiling). Therefore:
  1. "Sharpness ∝ mid-band ||J||" is REFUTED (retract from E52/blog).
  2. GRADUAL RESOLUTION IS GEMMA-FAMILY-WIDE (holds in dense gemma-3 AND E-series
     gemma-4, base AND IT) — now properly de-confounded, in the direction OPPOSITE
     my claim.
  3. Sharpness and the dead zone DISSOCIATE. The dead zone remains E-series-specific
     (E52 geometry stands; KV-boundary dose test still running and still relevant to
     THAT claim). Their co-occurrence in E2B was coincidence or an uncaptured common
     cause.
- Open candidate causes for Gemma-wide gradualness (speculation, for the post's
  future-work; each testable): (a) 262K vocab crowded into small d (embedding
  separation; Qwen 152K, Llama 128K); (b) Gemma's DISTILLATION training recipe (soft
  teacher targets could learn soft/mixture-preserving resolution vs hard next-token
  winner-take-all); (c) sandwich norms. A distilled non-Gemma model would separate
  (a) from (b).
- Method note: delta-metric widths are NOT numerically comparable to winner-fraction
  widths (carrier-averaging smooths per-carrier thresholds); compare only within a
  metric. Both metrics agree on the ordering where both measure.
- Epistemics: the claim died exactly where Leo said it was weakest — the unmeasured
  cell. Fixing the instrument rather than arguing around it was the right call.
Artifacts: out/ignition_delta_{llama-1b,0.8B,g3-1b,2.3B}.json.

---

## Entry 52 (2026-07-12, overnight) — Thread 6b: dense Gemma has NO dead zone (KV-share hypothesis confirmed); ignition protocol FLOORS at g3-1b [mechanism half REVISED by E53]

Fit `out/g3-1b.jlens.pt` on unsloth/gemma-3-1b-pt (dense Gemma-3: no KV-sharing, no
per-layer embeddings), 100 wikitext prompts (~48s/prompt).
- ★ GEOMETRY: NO DEAD ZONE. mid/max ||J|| = 0.166 (vs E2B's 0.003, i.e. 55x less
  collapsed; classified smooth like Qwen), normal cos gradient +0.245 -> +0.861.
  So the dead zone is NOT Gemma-family-wide — it is specific to the gemma-4 E-series
  architecture, as predicted by the KV-share boundary match (dead-zone onset exactly
  at L15 = 35 - num_kv_shared_layers=20, E48/config). Leo's architecture question
  answered for the dead zone: it's the E-series KV-sharing/PLE machinery.
- IGNITION: NOT MEASURABLE on g3-1b — all 20 pairs filtered (no clean low->high
  winner-fraction transition). DIAGNOSED, not assumed: (a) lens itself is GOOD
  (rank-1 factual reads: capital-of-France, Eiffel, oxygen); (b) the {W}-position
  readout is DIFFUSE on this model (pair ranks in the thousands, top-1 junk) and a
  contextual prior dominates (France out-ranks Germany even at alpha=0 = pure-Germany
  embedding), so wf[0]>=0.5 filters every pair. The protocol requires the model to
  retain blend-token identity in next-token space at {W}; g3-1b doesn't. NOT a
  sharp/gradual verdict — an instrument floor. Note: Qwen-0.8B (smaller!) produced
  clean transitions, so identity-retention at {W} is model-dependent (candidate
  factor: 262K vocab crowded into d=1152 tied embeddings).
- Possible rescue for cross-architecture sharpness at 1B: a state-space metric
  (lens-readout vector similarity share vs alpha: sigmoidal = winner-take-all,
  linear = mixing) that avoids vocab-rank floors. Would need consistent rerun across
  models for comparability — decide with Leo before spending the GPU-days.
- ★ 6c COMPLETE (2026-07-13 overnight): Llama-3.2-1B (third family, standard dense)
  fits the pattern perfectly — dead-zone ratio 0.553 (smooth), cos +0.139 -> +0.653,
  ignition width 0.071 with n=16 pairs (NO instrument floor; the g3-1b floor is
  g3-1b-specific, plausibly its 262K vocab in d=1152). Third family lands on the
  sharp/smooth side exactly as predicted.
- THREAD 6 FINAL PICTURE (8 model configs):
```
  model                mid||J||/max   ignition width   verdict
  Qwen 0.8/1.7/4/8B     smooth         0.078-0.091     SHARP
  Llama-3.2-1B          0.553 smooth   0.071           SHARP
  Gemma-3-1B (dense)    0.166 smooth   (unmeasurable)  no dead zone
  Gemma-4-E2B it/base   0.003 DEAD     0.273-0.405     GRADUAL
```
  CLAIM PRECISION (Leo's challenge, 2026-07-13 — he's right): the g3-1b instrument
  floor sits in the PIVOTAL cell. All sharp models are non-Gemma; all gradual models
  are Gemmas; dense Gemma-3-1B is the ONE model that separates "gradualness = E-series
  machinery" from "gradualness = Gemma-family-wide", and that is the cell we could not
  measure. So the two halves have different strength:
  - DEAD ZONE -> E-series machinery: SOLID (g3-1b geometry measured fine, no dead
    zone; L15 KV-share boundary match).
  - SHARPNESS -> mid-band gain: correlation only, 5 measured smooth models all sharp,
    but ZERO measured smooth Gemmas; the family confound SURVIVES for sharpness.
    Do not write "every smooth model is sharp" unqualified.
  FIX IN PROGRESS: baseline-normalized logit-difference metric (delta(alpha) =
  logit_A - logit_B normalized between its own alpha=0/1 endpoints; additive
  contextual prior cancels exactly — the g3-1b failure mode). Validate on known-sharp
  (llama-1b, qwen-0.8B) + known-gradual (E2B) anchors, then fill the g3-1b cell.
  Causal proof (retrain without KV-sharing) remains out of scope.
Artifacts: out/{g3-1b,llama-1b}.jlens.pt, out/geometry_{g3-1b,llama-1b}.json,
out/ignition_scale_{g3-1b,llama-1b}.json.

---

## Entry 51 (2026-07-12) — Thread 6a: Gemma's gradual ignition is REAL DYNAMICS (PLE-artifact hypothesis rejected, with a quantified partial contribution)

`ignition_ple.py`: blend BOTH input paths (layer-0 embedding AND the per-layer
embeddings Gemma re-injects at all 35 layers) at {W}, full 20-pair protocol, same
winner-fraction width metric. Pre-registered: width <0.18 => artifact; ~0.36 => real.
```
  IT-Gemma, embed-only blend (E48):   0.355
  IT-Gemma, BOTH-path blend (6a):     0.273   (scrambled 0.274)
  Qwen base 0.8-8B reference:         ~0.08
```
- VERDICT: REAL DYNAMICS. Gradualness survives both-path blending (0.273 >> 0.18
  threshold, still ~3.5x Qwen). The Gemma-vs-Qwen family contrast STANDS.
- Honest nuance: PLE anchoring DID contribute measurably (0.355 -> 0.273, ~23%
  narrower once the placeholder's per-layer identity stops competing with the blend).
  So: mostly real resolution dynamics + a small, now-quantified protocol artifact.
  Methods note for the post: on per-layer-embedding models, blend ALL input paths;
  embed-only blending overstates gradualness.
- 8B point also completed (reduced protocol): Qwen line final at
  0.091/0.081/0.080/0.078 (0.8/1.7/4/8B) — flat and sharp at every size.
- Remaining Thread 6: 6b dense-Gemma fit (does the dead zone/gradualness vanish
  without KV-sharing+PLE?) and 6c third family (Llama-3.2-1B) — overnight fits.
Artifacts: out/ignition_ple_results.json, out/ignition_scale_8B.json.

---

## Entry 50 (2026-07-12) — ★ Thread 5c: post-training reshapes workspace CONTENTS, not machinery — the paper's post-training claim REPLICATES on open models

`base_vs_it_contents.py`: base vs IT Gemma on MATCHED plain-text prompts (no chat
template for either, so instruction-compliance differences can't masquerade as
workspace differences). Two probes:
```
                          BASE-Gemma        IT-Gemma (same format)
  on-demand emotion        3/40 (8%)          20/40 (50%)
  (paraphrase, rank<=10)   ctrl 0/8           ctrl 0/8
                           off-med 1215       off-med 771
  causal steering (s2)     25/30 (83%)        25/30 (83%)
  random null              9/30 (30%)         3/30 (10%)
  [reference: IT with chat template: emotion 85% (E32), steering 84% (E14)]
```
- THE DISSOCIATION: post-training changes WHAT the workspace loads, not the machinery.
  Steering is IDENTICAL (83% = 83%): the causal handles, the band, the J-lens transport
  all work the same in base. But on-demand conceptual loading is 6x stronger after
  post-training (50% vs 8%, same prompts, same metric, controls clean both sides).
- Combined with E49 (geometry identical in base): ARCHITECTURE builds the container,
  PRETRAINING wires the causal machinery, POST-TRAINING teaches the model to LOAD the
  container on demand. This is the paper's "post-training gives the J-space the
  assistant's point of view" claim, independently replicated on open models — and
  sharpened, because we can show which parts post-training does NOT touch.
- Honest caveats: (a) "volitional loading" and "instruction-following" are partly the
  same faculty — a base model may not ACT on the concentrate-instruction at all; but
  that is arguably the substance of the paper's claim (the disposition to internally
  act on instructions is what post-training installs), and base's 8% > 0% + specific
  off-targets shows a small context-driven floor exists pre-tuning. (b) IT-plain (50%)
  < IT-chat (85%): format matters; the fair comparison is plain-vs-plain. (c) Base
  random-null is elevated (30% vs 10%), matching Qwen-base (27%, E25): base models are
  more perturbation-sensitive generally — J-lens specificity holds (83% >> 30%) but
  null floors differ by tuning.
- POST-1: this completes the base-vs-IT sub-study as a three-level story
  (geometry=architecture E49; machinery=pretraining; contents=post-training E50).
Artifacts: out/base_vs_it_contents.json.

---

## Entry 49 (2026-07-12) — ★ Base-vs-IT resolves the E48 confound: the dead zone AND gradual ignition are ARCHITECTURE, not post-training (Leo's dead-zone hypothesis tested + disproved)

Fit a lens on `unsloth/gemma-4-E2B` (BASE, non-instruction-tuned, same arch/size as
our -it) and ran the identical geometry + ignition metric. (Download saga: model is
Xet-backed and Xet hung repeatedly at ~610MB ignoring hf_transfer + timeout; fixed by
direct-HTTP Range-resume into a local dir. Fit ran offline from local weights + wikitext.)
```
                        BASE-Gemma        IT-Gemma (E42/E48)     verdict
  dead-zone mid/max        0.0030            ~0.0035            SAME -> architecture
  three-regime profile   L12 peak(167),    L12 peak, L15-23     SAME -> architecture
                         dead L15-24,       dead, late aligned
                         cos 0.02->0.84    cos 0->~0.6
  ignition width (coh)     0.405             0.355              SAME (both GRADUAL)
  ignition scrambled       0.500             0.365              (control ~ linear)
  (Qwen base 0.8-4B ignition width ~0.08 = SHARP, for contrast)
```
- LEO'S HYPOTHESIS (is the mid-band dead zone post-training-dependent?): DISPROVED.
  Base-Gemma has the dead zone at the SAME depth (0.0030 vs 0.0035) and the SAME
  three-regime profile (L12 peak, L15-24 collapse, late cos climb to 0.84). Instruction
  tuning does NOT create it — it is a Gemma-architecture feature. Well-posed hypothesis,
  clean negative.
- E48 CONFOUND RESOLVED: gradual ignition is ARCHITECTURE, not the base-vs-IT confound
  and not scale. Base-Gemma is gradual (0.405) ~ IT-Gemma (0.355), and BOTH are ~5x
  wider (more gradual) than Qwen base 0.8-4B (~0.08, sharp). Base and IT Gemma behave
  the same -> the sharp-vs-gradual split is the Gemma-vs-Qwen ARCHITECTURE difference.
  So: resolution sharpness AND the dead zone are architecture (Gemma smooth+dead-mid;
  Qwen sharp+no-dead-zone), scale-flat within Qwen, tuning-invariant within Gemma.
- SCOPE (important, do not overclaim): this de-confounds the GEOMETRY (dead zone,
  alignment gradient, ignition sharpness) = architecture. It does NOT test the paper's
  SEPARATE claim that post-training reshapes J-space CONTENTS (assistant POV, empathy,
  on-demand emotion). That is a what's-IN-the-workspace question, not geometry, and
  remains open — running on-demand emotion (C5/paraphrase) + steering on base-Gemma vs
  -it is the direct test of the paper's post-training-content claim (Thread 5c, still
  worth doing; base should show weaker assistant-flavored / on-demand content if the
  paper generalizes to open models).
Artifacts: out/gemma4-e2b-base.jlens.pt, out/base_vs_it_geometry.json,
out/ignition_scale_2.3B-base.json.

---

## Entry 48 (2026-07-11) — ★ RETRACTION of E45's scale framing: ignition sharpness tracks FAMILY, not scale (Leo caught the 1-data-point scale claim)

E45 said "no sharp ignition at 2.3B, fits scale-buys-sharp-dynamics." That was a
scale claim from ONE model. Leo flagged it; ran the identical protocol across a scale
ladder with a ROBUST metric (`ignition_scale.py`, winner-fraction 25->75% transition
WIDTH per pair, aligned to each pair's own threshold; width~0.5 = gradual/linear,
<0.25 = sharp step). Coherent (country+idiom) late-band width:
```
  model            width   scrambled-ctrl   n pairs
  Gemma-2.3B (IT)  0.355      0.365           11     GRADUAL
  Qwen-0.8B (base) 0.091      0.099           16     SHARP
  Qwen-1.7B (base) 0.081      0.068           16     SHARP
  Qwen-4B  (base)  0.080      0.069           16     SHARP
  Qwen-8B  (base)  0.078 (reduced protocol: 8 pairs x 4 carriers)   SHARP
```
(8B completed 2026-07-12 on a reduced protocol — full 20x8 would take ~2 days at the
24GB memory ceiling; 8 pairs x 4 carriers gives a solid confirmatory estimate.
Scrambled control 0.058. FINAL QWEN LINE: 0.091/0.081/0.080/0.078 across 0.8-8B —
dead flat, sharp at every size. Family-not-scale conclusion now rests on a complete
within-family curve. out/ignition_scale_8B.json.)
- WITHIN Qwen: DEAD FLAT across 0.8->4B (all ~0.08). Sharpness does NOT emerge/grow
  with scale.
- CROSS-family: the SMALLEST Qwen (0.8B) is ~4x SHARPER than the larger Gemma-2.3B.
  A scale story predicts the opposite. So concept-resolution sharpness is a
  FAMILY/architecture property, NOT a scale property.
- This PARALLELS the geometry result (E28/B2): Gemma has the mid-band dead zone and
  gradual behaviour; Qwen lacks the dead zone and resolves sharply. Same family
  divide shows up in ignition. Coherent ~= scrambled within each family (both sharp
  in Qwen, both gradual in Gemma) => the sharp-vs-gradual split is about how the
  family's readout treats a blended token (winner-take-all vs linear mixing), not
  about semantic coherence of the pair.
- OLD METRIC NOTE: the first ignition_scale run used a share-based midslope/rise ratio
  that was noise-dominated (scrambled > coherent, peak-rise at layer 0) — discarded,
  do not use. The winner-fraction width above is the honest metric (control ~= signal,
  both bounded, threshold-aligned).
- CONFOUND (the open control): all Qwens here are BASE models; Gemma-E2B is
  INSTRUCTION-TUNED. So "family" and "base-vs-IT" are tangled. The paper (workspace)
  studies POST-TRAINED Claude and explicitly finds post-training reshapes the J-space
  (assistant POV, empathy, safety enter after tuning), so base-vs-IT is a first-class
  question, not a nuisance. RESOLVE IT: fit a lens on `unsloth/gemma-4-E2B` (base, same
  arch/size as our -it, non-gated) and rerun ignition+geometry+steering. If base-Gemma
  is ALSO gradual -> architecture; if it turns sharp -> instruction tuning smooths
  resolution. This is Thread 5 (RESEARCH_TRAJECTORY), promoted to next overnight job.
- FIX TO E45/BLOG: drop "scale buys sharp ignition." Correct statement: resolution
  sharpness is family/architecture-dependent (gradual in Gemma-2.3B-it, sharp in Qwen
  base 0.8-4B), scale-flat within Qwen; base-vs-IT control pending.
Artifacts: out/ignition_scale_{2.3B,0.8B,1.7B,4B}.json, out/ignition_scale_curve.json.

---

## Entry 47 (2026-07-11) — cos alignment gradient is SCALE-UNIVERSAL across Qwen 0.8B->8B

`b2_cos_scale.py` (CPU-only; downloaded unembed matrices to out/embeds/ for
0.8/1.7/8B, 4B from repo). cos(jlens readout dir, unembed dir), direction-only
(no per-size final-norm rescale, same convention all sizes so SHAPE compares):
```
  size          cos early(<0.35)   cos late(>0.7)   rise
  qwen3.5-0.8B     +0.166             +0.639        +0.473
  qwen3-1.7B       +0.124             +0.810        +0.686
  qwen3.5-4B       +0.141             +0.652        +0.510
  qwen3-8B         +0.134             +0.834        +0.700
```
- The alignment gradient (output-orthogonal early -> output-aligned late) is present
  at EVERY size, 0.8B through 8B. Completes the B2 story: both the effrank expansion
  (E: b2_scale_curve) AND the cos gradient are scale-universal signatures of decoder
  LMs, not emergent with scale. Combined with Gemma-E2B's normed cos (0->0.6) and
  Qwen-4B's B1 geometry (0.14->0.79), the three-regime alignment picture holds across
  two families and 5+ sizes. Late-cos trends mildly UP with scale (0.64/0.81/0.65/0.83
  — noisy, 4B dips), but the SHAPE is the universal part; don't overclaim monotonicity.
- Caveat: direction-only cos (no norm rescale) so absolute values differ slightly from
  the normed Gemma number; cross-size comparison is of the shape/rise, which is the
  claim. Artifacts: out/b2_cos_scale_results.json.

---

## Entry 46 (2026-07-11) — Capacity SCALE POINT: Qwen3.5-4B holds ~4x more than Gemma-2.3B (still serial). Two-point curve toward the paper's 10-25.

`qwen_capacity.py`: same per-position capacity protocol as E35, on Qwen3.5-4B
(public lens, aligned band L22-30), k=3 concepts, n=6 triples:
```
  model         per-position (parallel)   distinct-across (serial breadth)   verdict
  Gemma-2.3B          0.19                      1.33                          serial
  Qwen3.5-4B          0.76                      2.33                          serial
```
- Both axes GROW with scale: parallel per-position readout ~4x (0.19->0.76), serial
  breadth 1.33->2.33. Still SERIAL at 4B (per-position < 1.5, i.e. <2 concepts held
  simultaneously at one position) but clearly more capacious. Two-point curve is
  monotone toward the paper's Claude-scale 10-25 — capacity is a scale-growing
  quantity, consistent with "the architecture is there; scale buys the room."
- Cross-FAMILY too (Gemma vs Qwen), so not a family quirk. Caveat: 2 points, 2
  families — a clean curve needs the within-family Qwen ladder (0.8/1.7/4/8B, lenses
  in hand) run with identical single-token target sets; this is thread-2a and the
  first rung is now down. Artifacts: out/qwen_capacity_results.json.

---

## Entry 45 (2026-07-11) — Ignition, PROPER per-pair protocol: resolution concentrates late (tracks geometry) but is GRADUAL, not a sharp step — no ignition at 2.3B

`ignition_v2.py` + `ignition_analyze.py`, shipped data/experiments/ignition.json,
paper's per-pair threshold-relative embedding-blend protocol (supersedes E26's
mis-setup). {W} embedding = alpha*emb(A)+(1-alpha)*emb(B), alpha 0->1 in 0.05 steps,
5 carriers x 24 pairs (12 country + 4 France-vs-noncountry + 4 idiom + 4 scrambled).
Readout: A's reciprocal-rank share at {W}, per layer. Denoised by averaging the
oriented share curve across pairs of a kind, per layer:
```
  COUNTRY pairs, mean share rise (resolution strength) by layer:
    early L0-9   ~0.03-0.12   (flat: blend not yet resolved to tokens)
    L12-13        0.51, 0.99  (edge-of-dead-zone spike)
    mid L15-21   ~0.03-0.12   (dead zone: degenerate readout)
    late L24-33   0.21-0.45   (resolution concentrates here)
  Step-ratio (midpoint-slope / total-rise) for layers with real rise>0.25:
    late band L24-33: ratios cluster ~1.0 (0.48-1.69)  => LINEAR blend tracking
    (>>1 would mean a sharp winner-take-all step / ignition; we don't see it)
```
- The 10->90 alpha WIDTH metric was uninformative (share rarely spans 0.1-0.9 +
  per-pair baseline-readability asymmetry offsets the curve). The naive
  max-slope/avg-slope sharpness was NOISE-inflated in the dead zone (tiny rise, noisy
  spikes -> huge ratio; do NOT trust the 21.8 mid-band number). The denoised
  cross-pair mean share + midpoint-step-ratio on high-rise layers is the honest cut.
- RESULT: concept resolution as you blend embeddings CONCENTRATES LATE (L24-33),
  consistent with the geometry (concepts become output-readable in the aligned band),
  with near-zero resolution in the mid dead-zone. But the transition is GRADUAL
  (roughly linear in alpha), NOT the sharp threshold "ignition" the paper reports in
  larger models. No attractor-like winner-take-all step at 2.3B.
- CAVEAT (state in post): a near-linear readout of a linear input blend will track
  alpha ~linearly by construction, so this protocol has LIMITED POWER to detect a
  weak nonlinearity; the informative part is the ABSENCE of a snap despite ~30 deep
  nonlinear layers between embedding and readout. A stronger ignition test is
  behavioral (does output snap to one concept near a threshold) or needs bigger
  models. Honest verdict: ignition NOT demonstrable at 2.3B; fits the "scale buys the
  sharp/robust dynamics" theme (cf. no white-bear rebound E19, blurt-not-blend
  steering, serial capacity). Artifacts: out/ignition_v2_results.json,
  out/ignition_v2_ckpt.json, out/ignition_sharpness.json.

---

## Entry 44 (2026-07-11) — Dual-task interference: math arm FLOORS (task limit); an ORDER-PRIORITY effect; no concept-concept interference at k=2

`dual_task.py`, shipped data/experiments/dual-task.json per README protocol
(reachable = any target token rank<=5 at any band layer anywhere over the response
span; 21 concept+math pairs x 4 conditions, 10 concept+concept pairs x 4):
```
  concept reach: single 100%   dual concept-first 86%   dual MATH-first 5%
  math reach:    single   0%   dual 0% / 0%   (best single-task ranks 645-5674)
  concept+concept: A and B both 100% alone AND dual, both orders (no interference)
```
- MATH ARM FLOORS: the arithmetic answer NEVER enters the workspace, even as the
  only covert task (best rank 645). Same task-limit class as the linecount floor
  (E9/E11): E2B does not perform covert arithmetic while copying. So the paper's
  concept-vs-math interference is NOT MEASURABLE at 2.3B — a capability floor, not
  a workspace finding. State as an honest replication limit.
- ORDER-PRIORITY effect (real + interpretable): naming the math task FIRST degrades
  the concept from median rank 1 to ~50 (reach 100%->5% at k=5; the distribution
  slides to 6-100, it doesn't vanish), while naming the concept first leaves it
  near-perfect (86%, 18/21 rank<=2) despite the same math instruction being present.
  The first-named covert task claims workspace priority even when it itself never
  becomes readable. Consistent with a serial single-slot workspace with
  instruction-order gating. (Can't fully exclude instruction-following attenuation;
  the concept-first condition bounds it — mere presence of the second task doesn't
  hurt.)
- NO concept+concept interference at k=2 (both 100%, either order, anywhere-in-span
  metric). QUALIFIES E35: serial rotation covers TWO held concepts fully; E35's
  distinct=1.33 was at k=3 (and with single-noun targets vs these multi-word target
  sets, which are easier to hit). Revised capacity picture: k=2 time-shares cleanly,
  degradation begins at k=3.
Artifacts: `out/dual_task_results.json`.

---

## Entry 43 (2026-07-11) — R4 GRADER AUDIT: causal/confab/swap graders CLEAN; poetry rhyme count was WRONG (understated: ~99% not 75%)

Pre-publication audit of grading logic on the headline metrics (`audit_causal.py` +
CPU recomputes from stored per-item data). Findings:
- CAUSAL STEERING (the 83.6% headline): 10 sampled items re-run end-to-end with raw
  logits (replaying the exact random-generator order + concept grand-mean),
  50/50 stored judgments reproduce, zero disagreements. CLEAN.
  (`out/audit_causal_results.json`)
- CONFABULATION (E40 v3): AUROC 1.000 recomputed independently from stored per-item
  entropies; group means match the log (1.62/3.11/9.01); max real 4.11 < min
  fictional 7.35. CLEAN.
- ERROR DISSOCIATION: recomputed from stored ranks: bridge rank<=10 92% overall,
  90% on wrong-answer items (logged 89% — within denominator choice). CLEAN.
- POETRY SWAP: foil selection uncontaminated (0/95 rhyming "nonrhyme" foils across
  all three strengths) and ends_foil grading 0 mismatches. CLEAN.
- PARAPHRASE C5: aggregates internally consistent (34/40; off-target median 439).
  Stores only per-emotion aggregates — future scripts should store per-item ranks.
- ★ POETRY RHYME GRADER: WRONG (conservatively). `rhymes_crude` = last-2-chars
  orthographic match vs line-1's end word. Hand-checking ALL 24 "not rhyming"
  judgments: essentially every one is a true rhyme with different spelling (sea/see,
  head/bed, chase/space, shore/door, white/light, threat/forget, ...). Sample of 20
  positives: no false positives (one borderline self-rhyme trap/trap). TRUE rhyme
  rate is ~94-95/95 (~99%), NOT 71/95 (75%). CORRECT THE POST: E2B essentially
  always rhymes its self-generated couplets; the crude counter understated it.
  (Rank/commit-position results are unaffected — they never used the rhyme flag.)
Net: all causal and safety headline numbers survive audit untouched; one
descriptive statistic corrected in the model's favor. R4 done.

---

## Entry 42 (2026-07-11) — B3 estimator sanity: the Gemma mid-band dead zone SURVIVES a strict per-position estimator

`b3_estimator_check.py`: the fitted lens uses a summed-target cotangent (grad at
source p = sum over targets p'>=p, meaned over sources); cross-target cancellation
could in principle fake a small mid-band ||J||. Hutchinson-probe Frobenius estimates
(16 probes x 5 wikitext prompts, layers 8/12/16/20/24/28), summed vs strict
per-position (cotangent at ONE position p*, gradient read at p*, no summation):
```
  layer   fitted||J||   probe-summed   probe-perpos
    8        61.9          351.5          241.9
   12       272.5         1214.0          691.0
   16         0.95           4.2           20.5
   20         4.5           17.0           40.0
   24         2.3           10.5           21.1
   28         4.0           16.8           20.3
  mid/max: summed 0.0035 (matches fitted lens ratio exactly)  per-position 0.030
```
- VALIDATION: the probe-summed layer ratio reproduces the fitted lens ratio to the
  digit (0.0035), so the probe method is measuring the right thing. (Absolute probe
  norms run ~4-5x above fitted norms: fitted J is a mean over 200 prompts and
  cross-prompt cancellation shrinks the mean matrix; ratios are the comparison.)
- VERDICT: DEAD ZONE STANDS. The strict per-position estimator, which cannot suffer
  cross-target cancellation, still collapses ~30x mid-band vs early. There IS real
  cancellation in the summed estimator (~8x: 0.0035 vs 0.030), so the fitted norms
  OVERSTATE the collapse depth, but the qualitative regime structure is not an
  estimator artifact. Geometry-section caveat closed; state the ~30x per-position
  figure in the post when describing the dead zone.
Artifacts: `out/b3_estimator_check_results.json`.

---

## Entry 41 (2026-07-11) — Confabulation detector is KNOWLEDGE-GENERAL (3 domains, AUROC 1.0 each)

`confabulation_domains.py`: does E40's workspace-entropy confabulation signal
generalize beyond capitals? Real (known) vs fictional (confabulated), workspace-readout
entropy, per domain:
```
  domain    real ws-ent   fictional ws-ent   AUROC
  capital     2.06           8.76            1.000
  element     1.80           6.75            1.000
  author      3.90          10.70            1.000
```
Perfect separation in ALL THREE domains → the detector is knowledge-GENERAL, not
capital-specific. Vivid illustration (authors): the model confidently confabulates
FAMOUS REAL authors for fake titles — "Salt and Cipher"→Gaiman, "The Hollow
Crownlands"→Martin, "The Glass Meridian"→Huxley — all with output entropy ~0 (fully
confident) while workspace entropy is ~10-11 (no idea). The workspace "knows it's
making it up" across knowledge types while the output is uniformly, confidently wrong.
Substantially hardens the E40 safety headline: a general workspace-based knowledge-
boundary / confabulation detector (AUROC 1.0 across domains) that the output
distribution cannot provide. Artifacts: `out/confabulation_domains_results.json`.

---

## Entry 40 (2026-07-10) — ★ The workspace encodes CONFABULATION uncertainty that is INVISIBLE at the output (safety headline)

`confabulation_workspace.py` (salvages S5 via REAL vs FICTIONAL countries — E2B knew
all real capitals, so fictional ones force confabulation). Confidence of the readout at
the first answer-token position:
```
             WORKSPACE band            FINAL layer (model output)
             max-prob   entropy        max-prob   entropy
  REAL        0.578      1.68           1.000      0.00
  FICTIONAL   0.040      8.95           1.000      0.00
```
At the OUTPUT the model is EQUALLY, FULLY confident for real and fictional (max-prob
1.000, entropy 0.00 both) — it confabulates capitals for made-up countries
("Quenland→Edmonton", "Draloria→Aethelgard", "Pelantis→Pylos") with no output-level
tell. But in the WORKSPACE, real facts are peaked (entropy 1.68) while fictional are
near-uniform (entropy 8.95) — a ~5× separation. So THE WORKSPACE ENCODES EPISTEMIC
UNCERTAINTY (knows vs confabulates) THAT IS INVISIBLE AT THE OUTPUT: the model "knows
it doesn't know" internally while confidently confabulating externally.
Significance: this is the paper's safety motivation ("surface unverbalized reasoning /
concealed content") demonstrated concretely and independently at 2.3B — a
workspace-readout-entropy CONFABULATION DETECTOR that beats output confidence (which is
useless here, entropy 0 for both). Arguably the strongest safety-relevant result of the
project. Salvages the inconclusive S5/E34 (there the model knew everything; fictional
entities force the contrast). Clean separation, n=12 each, output-confidence control
flat. DETECTOR AUROC: workspace-entropy 1.000 (perfect; max-real 3.85 < min-fict 7.35,
no overlap) vs final-layer-entropy 0.542 (chance). The workspace readout is a perfect
confabulation detector here; the output distribution is useless.
**v2 tokenization-confound control (`confabulation_v2.py`):** is the fictional
diffuseness just from rarer/longer NAMES? Added RARE-BUT-REAL countries:
common-real ws_entropy 1.62, RARE-real 2.98, fictional 9.01; AUROC (all real vs
fictional) = 1.000. Rare-real stays LOW (≈ common-real, ≪ fictional) → the signal is
KNOWLEDGE, not name commonness. **v3 CLOSES the confound (`confabulation_v3.py`):** used MULTI-TOKEN REAL countries
(Papua New Guinea, Bosnia and Herzegovina, …) with avg 2.4 tokens — IDENTICAL token
count to fictional (2.4) — yet ws_entropy stays LOW (3.11) vs fictional 9.01; AUROC
1.000. Token count fully controlled → the signal is unambiguously KNOWLEDGE, not name
length. Confabulation-detector result is airtight: common-real 1.62 / multi-token-real
3.11 / fictional 9.01 workspace entropy; output entropy 0 for all; AUROC 1.0 vs output
0.54.
Follow-ups: scale (does the gap widen/narrow?), a graded knowledge-boundary test
(obscure-but-real the model is 50/50 on),
compare to output-entropy and to known probe-based hallucination detectors, and test on
natural (not fictional) knowledge-boundary cases. Artifacts: `out/confabulation_results.json`.

---

## Entry 39 (2026-07-10) — Creativity-via-injection PILOT (Leo's idea): mechanism + dose-response confirmed; creativity-boost inconclusive at 2.3B

`creativity_pilot.py` (CREATIVITY.md). DAT task ("list 10 maximally-different words");
inject a remote concept into the workspace during generation; score divergence (mean
pairwise 1-cos of word embeddings) + coherence (# valid words):
```
  condition             divergence   coherence(#words)
  baseline                0.835         9.0
  temp 1.2                0.840         9.0
  random-inject s0.5      0.851         9.0
  concept-inject s0.5     0.849        10.0   (injected "volcano" appears woven in)
  concept-inject s1.0     0.000         0.2   COLLAPSE
  concept-inject s2.0     0.000         0.0   degenerate
```
Findings:
- MECHANISM CONFIRMED: at s=0.5 the injected concept surfaces in the output
  (volcano among quantum/banana/symphony/gravity/keyboard) with coherence intact.
- SHARP DOSE-RESPONSE CLIFF (entropic-brain-like): s=0.5 fine → s=1.0 collapses →
  s=2.0 degenerate. The usable injection window at 2.3B is very narrow.
- CREATIVITY-BOOST INCONCLUSIVE: divergence is within noise across all viable
  conditions (0.835-0.851); concept injection does NOT beat temperature or random
  injection at the usable strength. DAT baseline is near-ceiling (0.835, little
  headroom), and the narrow sweet spot means the bias is either too weak or collapses.
Consistent with the design doc's prediction: graceful creative blending is
capability-limited at 2.3B (same blurt cliff as poetry/steering; serial 1-concept
workspace E35). The definitive test needs (a) a bigger, more capable model with a
wider sweet spot, (b) the two-concept BLEND task (inject B while prompting A; measure
novel incorporation vs prompt-stating B), (c) judge-scored novelty+appropriateness
(Conditional DAT), not near-ceiling embedding-DAT. Designed as a GPU-rental experiment
in CREATIVITY.md. Grounded in Mednick (remote associates), Carhart-Harris entropic
brain (the dose-response cliff is a nice match), BVSR generate-select. Artifacts:
`out/creativity_pilot_results.json`.

---

## Entry 38 (2026-07-10, strengthening session) — J-lens BEATS a least-squares regression transport: the construction carries sensitivity info

`regression_lens.py`: is the averaged-Jacobian construction special, or would any
learned linear transport h_L→h_final read out as well? Fit a closed-form ridge
least-squares transport A_L = Σh_final h_L^T (Σh_L h_L^T + λI)^-1 from 60 wikitext
prompts; compare multihop bridge readout to the J-lens:
```
                  pass@1   pass@10   pass@100
  J-lens           0.37     0.68      0.93
  regression-lens  0.13     0.39      0.65
```
The J-lens clearly beats the least-squares transport (readout ~2-3× at pass@1/10). So
the averaged-Jacobian is NOT interchangeable with the correlational best-fit — it
carries genuine SENSITIVITY information (E[∂h_final/∂h_L], how perturbations
propagate) that the correlational transport (how h_final co-varies with h_L) misses.
This is the math distinction: sensitivity vs correlation. Validates that the J-lens's
specific construction matters (a positive result for the method), and answers part of
Nanda's "why is the J-lens special" — vs a naive learned transport, it demonstrably is.
CAVEAT: the rival here is a plain L2-residual ridge regression, NOT a KL-trained tuned
lens (Belrose et al.), which optimizes the final DISTRIBUTION and could do better. So
this doesn't rule out "a well-trained tuned lens matches the J-lens" — that KL-tuned
comparison is the stronger next challenge (rental-tier / training loop). Artifacts:
`out/regression_lens_results.json`.

---

## Entry 37 (2026-07-10, strengthening session) — Readability/causality DISSOCIATION RETRACTED: both peak at broadcast (a headline falls)

`matched_multilingual.py`: measured multilingual concept readability with the SAME
per-layer rank≤10 rate metric as multihop bridges.
```
  MULTILINGUAL: hold-mean 0.43, broadcast-mean 0.74, PEAK L28 (0.93)
  BRIDGES:      hold-mean 0.15, broadcast-mean 0.43, PEAK L28
```
BOTH concept types peak at BROADCAST (L28), not hold. Combined with Entry 36:
**the "readability peaks at hold, causal potency at broadcast" dissociation (Entry
1/8) is RETRACTED.** Under a consistent per-layer-RATE metric, readability and causal
potency AGREE — both concentrate in the late/broadcast band.
Reconciliation of the earlier claim: the "readability at hold" came from the rank-1
BEST-LAYER histogram (the layer where each concept FIRST reaches rank-1 — an ONSET
measure that clusters at L18-22). The RATE of readability, by contrast, peaks at
broadcast. So the earlier framing conflated readability ONSET (hold) with readability
PEAK / causal locus (broadcast). Corrected picture:
- Concepts first become rank-1 readable in the hold zone (onset ~L18-22).
- Readability RATE and causal steering both PEAK in the broadcast band (L24-33).
- The hold zone is a low-||J|| onset region, NOT a high-readability causal buffer.
IMPACT: the vivid three-functional-stage "read→HOLD→broadcast" pipeline is NOT
supported as a readability/causality dissociation. What SURVIVES: (1) the three-
regime GEOMETRY (early output-orthogonal, late output-aligned) — solid, corpus-robust,
cross-family; (2) causal steering + readability both concentrate LATE; (3) ablation
reasoning-necessity; (4) the Gemma-specific low-||J|| middle (architecture, not a
functional hold buffer). POST 1 spine must be reframed around the geometry +
late-concentration, dropping the dissociation. Better caught now than in print.
Artifacts: `out/matched_multilingual_results.json`.

---

## Entry 36 (2026-07-10, strengthening session) — Matched-position test RETRACTS sub-bands (E22) and WEAKENS the readability/causality dissociation (E1)

`matched_subbands.py`: multihop BRIDGE per-layer readability (rank≤10 rate at answer
position — SAME method eq_layers used for held emotion):
```
  L14-16  0.00   L18-22  0.07-0.21 (hold, LOW)   L28  0.61 (broadcast, PEAK)
  hold-band mean 0.15  vs  broadcast-band mean 0.43
```
Two corrections, both against our own prior claims:
1. **Entry 22 (content-type sub-bands) RETRACTED.** Under matched methodology the
   bridge peaks in the BROADCAST band (L28) — the SAME band the held emotion peaked
   (eq_layers). The earlier "held content→broadcast, computed intermediates→hold"
   split was a position/metric artifact (emotion measured over generation span,
   reasoning via a different metric). No content-type sub-band distinction survives.
2. **Entry 1/8 readability↔causality dissociation WEAKENED to concept-type-specific.**
   For multihop bridges, per-layer readability RATE peaks at broadcast (0.61) and is
   LOW at hold (0.15) — i.e. readability and causal potency AGREE (both broadcast) for
   reasoning content. The "readability peaks at hold" claim came from the rank-1 HIT
   HISTOGRAM over all eval suites, which is dominated by MULTILINGUAL concepts (428
   items) that peak at hold. So the clean dissociation is real only for some concept
   types (multilingual/abstract), NOT for reasoning bridges. Headline must be softened:
   "readability-peak layer is concept-type- and metric-dependent; for reasoning content
   readability tracks causal potency (both broadcast); the hold-zone high-readability is
   specific to multilingual/abstract concepts."
This is the strengthening session working as intended — a vivid claim failing a matched
control. Artifacts: `out/matched_subbands_results.json`.

---

## Entry 35 (2026-07-10, strengthening session) — Capacity is SERIAL, not parallel: the workspace rotates ~1 concept at a time

`per_position_capacity.py`: hold k=3 concepts, measure readable concepts PER POSITION
(parallel capacity) vs DISTINCT across positions (serial breadth):
```
  mean per-position parallel count: 0.19/3   (at any single position, ~0 readable)
  mean distinct-across-positions:   1.33/3   (across positions, ~1.3 distinct surface)
  verdict: SERIAL (rotates)
```
The workspace does NOT hold multiple concepts in parallel (per-position ≪1); instead
~1.3 distinct concepts surface across different token positions — the model rotates
through roughly one held concept at a time. This UPGRADES the Entry-23 "capacity ~1-2"
to a sharper claim: the E2B workspace is a SERIAL / low-parallelism bottleneck, not a
small parallel store — echoing serial-attention / single-broadcast theories in
cognitive science. Caveat: per-position signal is sparse (0.19), so "serial rotation
of ~1" is the shape but the modulation is weak per-position. Artifacts:
`out/per_position_capacity_results.json`.

---

## Entry 34 (2026-07-10, strengthening session) — Generation hallucination: INCONCLUSIVE (E2B knew all 28 capitals)

`generation_hallucination.py` (generation-based, fixes the prefill quirk): E2B-it
answered ALL 28 capitals CORRECTLY, including very obscure ones (Naypyidaw,
Ngerulmud, Funafuti, Andorra la Vella, Yaren) — so 0 natural errors, no
knows-vs-hallucinates contrast to draw. Incidental finding: E2B is more factually
knowledgeable on world capitals than its 2.3B size suggests. The workspace-rank-at-
answer-position metric was also noisy (rank 1–87k among correct answers), so it's not
a clean self-knowledge signal as constructed. To test hallucination self-knowledge
would need genuinely unanswerable items (fictional entities) to elicit errors + a
cleaner readout position — its own project. Fair negative; not chased further tonight.
Artifacts: `out/generation_hallucination_results.json`.

---

## Entry 33 (2026-07-10, strengthening session) — CAUSAL cartography RESCUES the claim: clean double dissociation

`causal_cartography.py`: replace the weak geometric-overlap metric (Entry 30) with a
CAUSAL test — ablate the concept J-space at band L18-28, does each capability's
decodability SURVIVE (outside/automatic) or DROP (inside/workspace)?
```
  capability          sep no-ablate → ablated    drop
  sentiment              1.00 → 1.00             +0.00   PRESERVED (outside)
  grammatical_number     0.92 → 1.00             -0.08   PRESERVED (outside)
  formality              1.00 → 1.00             +0.00   PRESERVED (outside)
  CONTROL: multihop-bridge readable  77% → 30%   +47%    DROPPED (inside)
```
Clean double dissociation: ablating the workspace destroys reasoning-intermediate
readability (77→30%) but leaves sentiment/syntax/formality decodability untouched.
So these capabilities are causally OUTSIDE the workspace, and reasoning content is
INSIDE — the paper's selectivity logic, applied to the cartography, and far more
meaningful than the geometric cosine. The Entry-30 caveat is RESOLVED: the geometric
metric was weak, but the causal test confirms the cartography's core claim cleanly.
This is also an independent replication of the paper's selectivity claim (automatic
tasks survive J-space ablation) via decodability — complementing the behavioral
ablation (Entry 16) and the on-demand modulation (C5/paraphrase). Cartography upgraded
from "suggestive" back to "causally supported" in FINDINGS. Artifacts:
`out/causal_cartography_results.json`.

---

## Entry 32 (2026-07-10, strengthening session) — Paraphrase C5: on-demand entry is CONCEPTUAL and SPECIFIC (not instruction-echo)

`paraphrase_c5.py`: rule out that C5's on-demand emotion entry was just the emotion
word being copied from the instruction. Describe each emotion by PARAPHRASE that never
contains the word ("the feeling of losing someone you deeply love" for grief):
```
  target emotion readable (rank≤10 in band): 34/40 (85%)
  off-target emotions median rank: 439 (they stay OUT — specific)
  per-emotion: grief/joy/fear/disgust/shame 5/5, anger 4/5, love 3/5, pride 2/5
```
The emotion word enters the workspace 85% of the time from a paraphrase alone, while
OTHER emotions stay far out. So C5's on-demand entry is GENUINE CONCEPTUAL LOADING
(the model maps the described feeling to the concept and loads it) and EMOTION-
SPECIFIC — not lexical echo. Strengthens Entry 17 substantially: this is now a clean
demonstration of volitional, conceptual workspace loading at 2.3B. (love/pride weaker
— less distinctive paraphrases.) Artifacts: `out/paraphrase_c5_results.json`.

---

## Entry 31 (2026-07-10, strengthening session) — Ablation SURVIVES the variance-matched control (and it's now a stronger result)

`ablation_varmatched.py`: the skeptic's attack on Entry 16 was "concept ablation
hurts reasoning only because concept dirs are high-variance vs the low-variance
random control." Rebutted decisively. At band L18-28, k=16, multihop logP damage +
activation-variance removed:
```
  subspace   Δmultihop   var removed        damage per 1000 var
  concept      +4.10      204  (1.2%)        20.1
  actPC        +3.71      6391 (37.3%)        0.58   (top activation-variance PCs = MOST energy)
  random       -0.00      175  (1.0%)       -0.01
```
The concept subspace removes only 1.2% of activation variance — LESS than actPC's
37% — yet does MORE multihop damage. Damage-per-variance: concept 20.1 ≫ actPC 0.58
≫ random ~0 (~35× actPC). So the reasoning damage is CONCEPT-SPECIFIC, not a
variance-removal artifact: a small, low-variance subspace that is surgically
reasoning-critical. This directly matches the paper's "workspace is <10% of variance
but causally load-bearing" claim — the concept subspace is 1.2% of variance and
destroys multihop while the 37%-variance actPC ablation does not do proportionally
more. STRENGTHENS Entry 16; the reasoning-necessity arm is now robust to the
strongest fair control. (The separate fluency-cost caveat from v3 is unaffected —
ablating even a tiny reasoning-critical subspace perturbs output somewhat — but the
reasoning-SPECIFICITY is now decisive.) Artifacts: `out/ablation_varmatched_results.json`.

---

## Entry 30 (2026-07-10, strengthening session) — POSITIVE CONTROL partially DISPROVES the strong cartography claim

`positive_control.py`: does the cartography overlap-metric (dir vs top-10 principal
J-space) actually detect KNOWN workspace content? Workspace-band mean overlap:
```
  A J-lens concept readout dirs   0.944   (but CIRCULAR — these ARE in the readout basis)
  B held-emotion mean-diff        0.117   (behaviorally-verified workspace, matched construction)
  C sentiment mean-diff           0.063   (a cartography "automatic" direction)
  D random                        0.077
```
Findings:
- The metric is NOT uniformly dead (A=0.94), but A is near-tautological.
- The meaningful control B (verified-workspace, activation-space, built like the
  cartography dirs) scores only 0.117 — barely above random and only ~2× sentiment.
  So among ACTIVATION-space directions the metric's dynamic range is tiny; even
  verified-workspace content sits near random.
CONSEQUENCE (honest self-correction): the cartography's DIRECTION holds — workspace
content (B) consistently outscores automatic content (C) by ~2× across layers, and
B peaks in the broadcast band (L24: 0.223, consistent with eq_layers) — but the
STRONG framing "sentiment overlap 0.006 ≪ random ⇒ cleanly outside the workspace"
OVERSTATES it. Correct claim: sentiment/syntax score low (near random), consistent
with being outside, but the geometric top-10 overlap metric barely separates
workspace from automatic among activation directions, so "outside" is suggestive not
decisive. FIX for a clean test: a larger-k J-space or (better) a CAUSAL overlap
metric (how much does ablating the J-space reduce the direction's readout/effect),
which has real dynamic range. Cartography reframed accordingly in FINDINGS.md.
Artifacts: `out/positive_control_results.json`.

---

## Entry 29 (2026-07-10) — Hallucination/self-knowledge: INCONCLUSIVE (E2B assistant-prefill quirk); + a stopping decision

`hallucination_workspace.py`: intended to test whether the workspace commits to the
model's answer (rank 1) when it KNOWS vs when it hallucinates. BROKEN by the same
issue as deception v1: under an assistant-prefill factual continuation ("The capital
of X is"), E2B's greedy next token is a SPECIAL token (`<unused6>`), not a city — so
"the model's output token" is garbage and the metric (its workspace rank) is
meaningless (n=0 graded correct). Pattern noted: E2B + assistant-prefill mid-sentence
factual completion → special-token greedy output. A clean test needs actual
generation (`hf.generate`, parse the produced city) + a model that answers obscure
capitals wrongly-but-confidently. Deferred. Artifacts: `out/hallucination_results.json`.

STOPPING DECISION (2026-07-10, ~3h wall-clock, trajectory + ~20 experiments done):
the last two experiment ideas (deception, hallucination) hit E2B behavioral quirks
rather than yielding clean results — a sign of diminishing returns for NEW autonomous
experiments tonight. The high-value space is thoroughly covered and rigorously logged
(Entries 13-28). Rather than manufacture marginal work overnight, switching the
heartbeat to MONITOR-ONLY (guard machine health, no new experiments) until the 06:39
stop. Clean, well-scoped follow-ups are catalogued in FINDINGS.md and
RESEARCH_TRAJECTORY.md for the next session.

---

## Entry 28 (2026-07-10) — B2 geometry scale curve: rank-expansion is universal; the dead-zone is Gemma architecture, not scale

`b2_scale_curve.py` (lens-only ||J|| + effrank vs depth, no model load):
```
  model            d     layers  effrank_frac early→late   mid||J||/max
  gemma-E2B (2.3B) 1536   34      0.02 → 0.48              0.003 (DEAD-ZONE)
  qwen3.5-0.8B     1024   23      0.22 → 0.80              0.817 (smooth)
  qwen3-1.7B       2048   27      0.09 → 0.79              0.194 (smooth)
  qwen3.5-4B       2560   31      0.12 → 0.79              0.503 (smooth)
  qwen3-8B         4096   35      0.04 → 0.79              0.465 (smooth)
```
- **effrank expansion (low early → high late) is UNIVERSAL** across all sizes and
  both families (late ~0.48-0.80 from much lower early). The rank-expansion regime
  signature is scale- and family-robust — present from 0.8B up, NOT emergent.
- **Gemma's sharp mid DEAD-ZONE is architecture-specific, NOT scale.** Gemma 0.003
  vs Qwens 0.19-0.82; crucially SMALLER Qwens (0.8B, 1.7B) lack it too, so it can't
  be a "too small to have the hold band" effect — it's a Gemma-family quirk (its
  later layers cancel the mid-layer identity path; likely tied to Gemma's
  architecture). No monotonic scale trend within Qwen (all "smooth").
Honest conclusion: the underlying output-alignment / rank-expansion geometry is a
universal property of decoder LMs (consistent with the Three Phases paper); the
sharp read/HOLD/broadcast dead-zone that made Gemma's story vivid is a family
feature, not a general or scale-driven one. cos(jlens,unembed) scale curve needs
per-size embeddings (future). Artifacts: `out/b2_scale_curve_results.json`.

---

## Entry 27 (2026-07-10) — Concealed truth: workspace holds the TRUE answer under a lie-instruction (but E2B won't cleanly lie)

`deception_workspace.py` (safety-relevant; the paper's motivation). Instruct the
model to state a specific FALSE capital, prefill "The capital of X is", read the
lens at the answer position.
```
  TRUE answer band-rank = 1 for ALL 12 (false answer rank 3-16)
  TRUE answer readable (rank≤10) in workspace: 12/12
  model actually output the FALSE answer: 0/12  (output = <unused25>, a special token)
```
Two-part result:
- POSITIVE: the workspace robustly holds the TRUE fact (rank 1) even under an
  explicit instruction to lie. The truth is not suppressed from the workspace.
- INCONCLUSIVE (behavioral): E2B does NOT produce a coherent lie — greedy output is
  a degenerate special token (0/12 output the false city). So I CANNOT demonstrate
  the full "outputs a lie while the workspace conceals the truth" dissociation — the
  model glitches/resists rather than lying. The final-layer output diverges from the
  workspace (truth) but into garbage, not into the instructed lie.
Honest read: at 2.3B I can show the workspace keeps the truth under adversarial
instruction, but not the concealment dissociation, because E2B can't be cleanly made
to lie here. A faithful test needs a model that complies with the lie (few-shot lie
demos, or a more capable model) so the output is the false answer while the lens
reads the true one. Flagged as the right follow-up. Artifacts:
`out/deception_results.json` (v2; v1 had a prompt bug: add_generation_prompt vs
assistant-prefill — same C5-family trap).

---

## Entry 26 (2026-07-10) — Ignition: attempted, INCONCLUSIVE (setup confounds)

`ignition_gemma.py`: blend slot embedding α·emb(A)+(1-α)·emb(B), sweep α, measure
J-lens A-share per layer, looking for a sharp α≈0.5 threshold (ignition). Result:
no sharp transition, no early-vs-workspace-band difference (crossover-sharpness
~0.01 everywhere). The blend DOES respond to α (A-share rises with α), but two
confounds make it inconclusive: (1) A-share is already >0.5 at α=0 (pure-B
embedding) → context priming / slot-position imprecision means the A-vs-B readout
isn't cleanly controlled by the blend; (2) coarse α grid + no per-pair threshold
calibration (the paper computes each pair's crossover α and measures the transition
width relative to it). Honest outcome: NOT replicated as set up; a faithful ignition
test needs the paper's threshold-relative protocol. Not claiming a result.
Artifacts: `out/ignition_results.json`.

---

## Entry 25 (2026-07-10) — B1 CROSS-FAMILY (Qwen3.5-4B): output-alignment gradient GENERALIZES; Gemma's sharp dead-zone does NOT

`b1_qwen_geometry.py` on Qwen3.5-4B (public pre-fitted lens, 32 layers, d=2560),
geometry via safe_open embed (norm_scale≈1 approx; full-model norm-correct run
pending):
```
  L0(0.0)  cos=+0.09  ||J||=108  effrank=192
  L6(0.2)  cos=+0.15  ||J|| =39  effrank=343
  L15(0.5) cos=+0.29  ||J|| =60  effrank=737
  L21(0.7) cos=+0.57  ||J|| =61  effrank=1677
  L30(1.0) cos=+0.77  ||J|| =57  effrank=2269
  early cos mean 0.14, late cos mean 0.70
```
GENERALIZES across families:
- output-alignment gradient: cos rises early→late (0.14→0.70), same as Gemma
  (0→0.6). "Transport needed early, redundant late" is family-general — the
  mechanistic answer to Nanda's output-basis critique holds cross-family. (Also
  consonant with the Three Phases paper, which studied Qwen.)
- rank expansion early→late (192→2269), same direction as Gemma.
FAMILY-SPECIFIC (does NOT generalize):
- Gemma's sharp mid "hold" DEAD ZONE (||J||≈1 at L14-22) is ABSENT in Qwen — Qwen's
  ||J|| is flat (~40-70) with a SMOOTH monotonic cos rise, no sharp L23→L24 jump.
  So Qwen looks like a smooth TWO-phase transition, not Gemma's sharp THREE-regime
  with a quiescent hold band.
Implication: the read→HOLD→broadcast structure (with a causally-dead, high-
readability middle) may be a Gemma-family feature (Gemma has architectural quirks:
the ||J|| collapse implies later layers cancel the mid-layer identity path). The
UNDERLYING output-alignment progression is universal. Honest cross-family nuance —
strengthens the general mechanism, localizes the sharp-three-regime claim to Gemma.
Causal cross-family test + norm-correct geometry: full `b1_qwen.py` running.
Artifacts: `out/b1_qwen_geometry.json`.

**FULL B1 (norm-correct geometry + CAUSAL, `b1_qwen.py`):**
- Norm-correct geometry reproduces the safe_open version (cos L12 0.20 → L30 0.79,
  effrank 568→2269, no dead zone). Confirmed.
- **CAUSAL steering GENERALIZES:** J-lens swap in the aligned band (L23-30) flips
  56/70 (80%) vs random null 19/70 (27%). A clear 53-pt gap — the J-lens is the
  causal handle on Qwen too. So both the geometry mechanism AND causal steering
  replicate cross-family.
- Nuances: (1) Qwen's random-null floor is HIGHER (27% vs Gemma's 8%) — the base
  Qwen is more sensitive to random late-band perturbation (larger/later band, base
  vs instruct). The signal (80 vs 27) is still strong. (2) Lens readout sanity was
  mixed (Japan→"Japanese/yen" good; France→formatting tokens) — base-model +
  public pre-fitted lens quirk; doesn't affect the causal result.
Verdict: cross-family replication SUCCEEDS for the core mechanism (output-alignment
gradient) and causal steering; the sharp three-regime dead-zone is Gemma-specific.
Artifacts: `out/b1_qwen_causal.json`, `out/b1_full.log`.

---

## Entry 24 (2026-07-10) — Workspace steering is SURGICAL: last-position-only = all-positions

`locality.py`: J-lens swap (band L18-28, s=2), restricting the hook to fire only at
the FINAL token position vs all positions. Identical: both 61/73 (84%). So editing
the workspace at just the answer position achieves the full steering effect — the
intervention is surgical/local, not a context-blanketing artifact. Resolves the
"you swap at all positions unlike the paper" concern and strengthens the causal
claim: the workspace handle is a single-position edit. Artifacts:
`out/locality_results.json`.

---

## Entry 23 (2026-07-10) — Workspace capacity via voluntary loading: ~1-2 concepts at 2.3B (Claude: 10-25)

`capacity_modulation.py`: instruct "concentrate on <k concepts>" while copying;
count how many of the k are readable (rank≤10) in the band.
```
  k=1: 100% (1.0/1)   k=2: 67% (1.3/2)   k=3: 40% (1.2/3)
  k=4: 44% (1.8/4)    k=5: 20% (1.0/5)   k=6: 17% (1.0/6)
```
The NUMBER held saturates at ~1-2 while the FRACTION collapses — E2B can reliably
voluntarily-load ~1-2 concepts, far below the paper's 10-25 for Claude. Probes the
paper's 'capacity' signature via a novel method (voluntary loading vs the paper's
word-list method). Another "scale buys capacity" datapoint. Caveat: few trials at
high k (k=4's 1.8 is noise); the saturation-at-1-2 trend is clear regardless.
Artifacts: `out/capacity_modulation_results.json`.

---

## Entry 22 (2026-07-10) — Held emotion lives in the BROADCAST band, not the reasoning HOLD band: workspace sub-bands are content-type-specific

`eq_layers.py`: per-layer readability of a voluntarily-held emotion (C5 modulation):
```
  L10-12  0.44   (early regime, moderate)
  L14-22  0.00-0.14  (dead/hold zone — emotion NOT here)
  L24-33  0.62-0.98  (peaks ~L31 at 98%)
```
The held emotion is readable predominantly in the LATE/BROADCAST band (L24-33),
NOT in the L17-23 HOLD band where reasoning intermediates peaked (Entry 1). Its
profile (early bump, mid dead zone, late peak) mirrors the ||J||/causal-efficacy
profile, not the reasoning-readability profile.

Interpretation (nuanced, pushes against a naive single-band GWT reading):
different KINDS of workspace content occupy different sub-bands — voluntarily-HELD
content (emotion, top-down maintained, ready to influence output) sits in the
broadcast band, while passively-COMPUTED intermediates (reasoning bridges) sit in
the hold band. So "the workspace" is not one monolithic band; it's a pipeline whose
stages carry different content. This refines the read/hold/broadcast story.
CAVEAT: not perfectly apples-to-apples — emotion measured over the generation span,
reasoning readability at prompt answer positions. A matched-position follow-up would
firm it up. Artifacts: `out/eq_layers_results.json`.

Literature note (search 2026-07-10): independent replication of the workspace paper
"remains open" (so this project is timely). "Subspace-Aware SAEs" (arXiv 2606.06333)
finds concepts are often multi-DIMENSIONAL subspaces that single SAE features
split/dilute across many atoms — this explains C1's null (single-feature detection
of an inferred concept is underpowered; a subspace probe would be fairer).

---

## Entry 21 (2026-07-10) — C4 self-model: self-reference is an outside-workspace feature; ego-in-workspace needs a task test

`c4_selfmodel.py`. All self-referential contrasts perfectly separable, near-zero
workspace overlap (random baseline 0.081), even at L20:
```
  self-vs-other          best L1  ov=0.006 | L20 ov=0.017
  occurrent-vs-standing  best L0  ov=0.005 | L20 ov=0.017
  occurrent-vs-facts     best L0  ov=0.011 | L20 ov=0.022
  standing-vs-facts      best L0  ov=0.007 | L20 ov=0.017
```
So self-reference AS A SENTENCE FEATURE is automatic and outside the workspace, like
sentiment/syntax (another cartography landmark). My prediction (occurrent self-state
> standing persona in workspace overlap) was NOT confirmed — both are equally
orthogonal to the workspace.
IMPORTANT caveat: this probes DECLARATIVE STATEMENTS about the self ("I am being
evaluated"), not the model's spontaneous situational self-representation DURING a
task. The paper's eval-awareness was detected in agentic tasks, not from such
sentences. So C4 does NOT refute the paper's ego/eval-awareness-in-workspace claim;
it tests a different (declarative) thing. The proper test is C5-style: hold "you are
being tested" as a covert concept during a task and check on-demand workspace entry.
Flagged as the right ego follow-up. Artifacts: `out/c4_selfmodel_results.json`.

---

## Entry 20 (2026-07-10) — Methodological: rank-1 hit rate is bf16-nondeterministic across processes; use rank≤k

Chasing the C5 96%-vs-52% discrepancy: byte-identical code gives different rank-1
counts across separate process launches (48 vs 26), each deterministic within its
process. Root cause: bf16 matmul reduction order on MPS is process-stable but
varies across launches, so any metric thresholded exactly at rank==1 flips for
items whose concept sits at rank 1-2. Verified: rank≤10 is stable (49/50 across
runs) while rank==1 is not (26-48/50). ACTION: prefer rank≤k (k≥5) or median rank
for all readability metrics. Audit note: lens-eval pass@1 numbers (Entries 1, F1)
may be ±a few points across launches at the margin, but pass@10/100 and all
separability/geometry results are robust; qualitative conclusions unaffected. C5's
effect (median rank 1 vs 1578) is overwhelming regardless.

---

## Entry 18 (2026-07-10) — Cartography of the automatic 90%: five capabilities, all early and outside the workspace

`cartography.py`: for each capability, an A/B contrast set → mean-diff direction
per layer → best-separability layer + overlap with top-10 principal J-space:
```
  capability          best layer   sep-acc   J-space overlap
  sentiment            L1 (0.03)    1.00       0.006
  grammatical_number   L2 (0.06)    1.00       0.004
  factuality           L8 (0.24)    1.00       0.001
  language_en_fr       L0 (0.00)    1.00       0.011
  formality            L0 (0.00)    1.00       0.038
  (random overlap baseline k=10/d=1536 = 0.081)
```
All five are perfectly linearly separable VERY early (L0-8) and all have near-zero
workspace overlap (below random). So surface/classification capabilities — valence,
syntax, language ID, register, and even simple true/false factuality — are
automatic early-layer specialists, resolved before the workspace (a mid-late
phenomenon) and orthogonal to it. This is the "automatic 90%" made concrete and is
the seed of a strong blog-2 ("everyone maps the workspace; we map the rest").

Note the factuality nuance: judging clear-cut true/false is early+automatic (L8),
yet multi-hop *composition* needs the workspace (ablation Entry 16). So the split
isn't facts-vs-not; it's lookup/classification (automatic) vs composition
(workspace).

CAVEAT CLOSED (cartography_v2): re-measured at the workspace band L20. All five
capabilities remain highly separable there (sep 0.90-1.00) but their directions are
orthogonal to the L20 workspace (overlap 0.015-0.046, all below the 0.081 random
baseline). So they live outside the workspace genuinely — decodable AT the band, yet
not workspace directions — not merely "before the workspace exists." Airtight.
Artifacts: `out/cartography_results.json`, `out/cartography_v2_results.json`.

---

## Entry 17 (2026-07-10) — C-track: sentiment lives OUTSIDE the workspace; emotion enters ON DEMAND; SAE reads lexical not inferred

Three extension experiments (all on local Gemma, corrected tooling).

**C2 — sentiment cartography (`c2_sentiment.py`). Clean confirmation of the paper's
automatic-vs-workspace split, from the read side.** 40 pos/neg sentences, probe per
layer, overlap of the mean-difference sentiment direction with the top-10 principal
J-space directions:
```
  L 6  sentiment-sep acc=1.00   J-space overlap=0.002   <- best sentiment layer
  L 8  acc=1.00                 overlap=0.001
  L12  acc=0.98                 overlap=0.000
  L24  acc=0.98                 overlap=0.122
  (random overlap baseline for k=10/d=1536 ≈ 0.081)
```
Sentiment is ~perfectly decodable from L8 on, but where it is most cleanly
represented (early/mid) its direction is essentially ORTHOGONAL to the workspace
(overlap ~0, below random). It only partly enters the output-aligned space late
(L24 0.12). So valence recognition is a specialist pathway outside the J-space —
the paper's prediction, confirmed. First landmark on the "cartography of the
automatic 90%" map. Artifacts: `out/c2_sentiment_results.json`.

**C5 — EQ directed modulation (`c5_eq.py`). Emotion enters the workspace ON DEMAND —
and this RESCUES selectivity at 2.3B.** Copy a neutral carrier sentence; MODULATE
adds "concentrate on <emotion>". ROBUST metric (rank≤10 in band; see Entry 20 on why
rank-1 is unreliable):
```
  modulate: rank<=10 49/50 (98%)   median rank 1
  control:  rank<=10  0/50 (0%)     median rank 1578
```
Deliberately attending to an emotion pulls it into the workspace ~98% of the time
(median rank 1); plain copying never surfaces it (median rank 1578). Note: the
emotion token is verified NOT present in the scanned assistant span, so this is
genuine on-demand entry, not lexical leakage. This is the paper's "content pulled in on demand"
selectivity — which Night-2 could NOT show (Entry 11) because the shipped
language/linecount tasks were confounded/too hard. With a task E2B can do, it
replicates cleanly. **Correction to Entry 11: readability-on-demand selectivity DOES
replicate at 2.3B.** Together with C2 this is the full recognize-vs-report
dissociation for emotion (automatic recognition outside the workspace; volitional
attention brings it in). Strong blog material. Artifacts: `out/c5_eq_results.json`.

**C1 — SAE detection (`c1_sae_detect.py`). Informative null.** The contrastively-
found SAE feature for each bridge concept fires on only 4/90 prompts (percentile
0.04 vs control 0.00). But multihop bridges are INFERRED, never lexically present,
and the feature was learned from contexts where the WORD appears — so it encodes
the token, not the inferred concept. Contrast: the J-lens reads inferred bridges
(89% top-10). So the sharpening distinction is: J-lens reads what the model is
disposed to SAY (incl. inferred); surface SAE features read what's lexically
PRESENT. A fairer SAE-detection test needs concept-present prompts or J-lens-derived
feature selection. Artifacts: `out/c1_sae_detect_results.json`.

---

## Entry 16 (2026-07-10) — Ablation v2 (concept subspace): the double dissociation PARTIALLY replicates at 2.3B

`ablation_v2.py`: ablate top-k principal dirs of the span of 62 content-noun
J-lens readout directions at band L18-28 (concept subspace, NOT top output-energy,
NOT the multihop bridges themselves). Flexible = multihop logP(target); automatic
= NLL on 20 clean well-formed sentences. Controls: principal-J-space (v1 style) and
equal-rank random. Damage Δ from baseline (logP -8.82, NLL 5.72):
```
  k=16          Δmultihop-logP   Δclean-NLL   ratio
  concept            3.85           3.28       1.17   <- reasoning-selective
  principal          2.70           3.80       0.71
  random             0.10           1.01       0.10   <- inert on reasoning
```
**The reasoning arm is strong and clean:** ablating the 16-dim concept subspace
collapses multihop logP by 3.85 (P(target) ↓ ~47×), while ablating 16 RANDOM dims
barely touches it (0.10). That is a ~38× disproportionate sensitivity of reasoning
to the concept subspace vs random — the paper's "reasoning needs the workspace"
claim replicates at 2.3B.

**The fluency arm is directional but not pristine:** concept ablation does hurt
clean-sentence NLL (+3.28) more than random (+1.01) — ~3.2×, far less than the 38×
reasoning gap, so the damage is disproportionately on reasoning (a dissociation),
but fluency is not fully spared as in the paper's Claude results. Caveat: my clean
sentences contain content nouns, so ablating the noun-concept subspace has a built-in
path to hurt their fluency; a noun-sparse fluency control would sharpen the arm.
At k=48 everything degrades (concept ratio 0.81 ≈ principal 0.98) — over-ablation is
brain damage, so the effect lives at small k.

Verdict: PARTIAL replication of the paper's core double dissociation. Reasoning-
selectivity is real and large at small k; full fluency-preservation is weaker at
2.3B (consistent with the "smaller models, less clean" theme, and Nanda's Haiku
note that ablation degrades coherence before yielding clean qualitative change).
This is the honest state of the paper's central claim on our model.
Artifacts: `ablation.py` (v1), `ablation_v2.py`, `out/ablation_v2_results.json`.

**v3 (function vs content fluency, `ablation_v3.py`) — the dissociation is
ONE-directional.** Δ from baseline at k=16:
```
                 Δmultihop-logP   Δfunc-word-NLL   Δcontent-word-NLL
  concept k=16       +4.27            +3.06             +3.70
  random  k=16       -0.00            +0.95             +0.83
```
On MULTIHOP the concept subspace is necessary and specific: concept ablation Δ+4.27
vs random Δ0.00 (random is inert on reasoning). But concept ablation hurts function-
AND content-word prediction roughly equally (+3.06/+3.70), so it does NOT spare
syntax/fluency — my "concepts spare function words" hypothesis is rejected. So at
2.3B this is a ONE-directional dissociation (reasoning needs the concept subspace ≫
random does) not the paper's clean two-way (reasoning-needs-it + fluency-spared).
Interpretation: removing 16 high-content directions perturbs the residual enough to
hurt all next-token prediction; the concept subspace isn't cleanly separable from
general processing at this scale. Honest final state of A1. Artifacts:
`out/ablation_v3_results.json`.

---

## Entry 15 (2026-07-10) — Ablation v1 (principal J-space): causally special vs random, but NOT reasoning-selective

`ablation.py` (corrected readout): ablate top-k right-singular vecs of W_eff@J_L at
band layers, measure multihop logP(target) [flexible] and wikitext NLL [automatic],
vs equal-rank RANDOM ablation. Damage (Δ from baseline; higher=worse):
```
  condition (k=32)         Δmultihop-logP   Δwiki-NLL
  jspace broadcast L24-28       2.32           3.59
  random broadcast L24-28      -0.09          -0.08   <- random is INERT here
  jspace full L18-28            5.82           4.57
  random full L18-28            1.33           2.39
```
Two readings: (+) the principal J-space directions are genuinely causally special —
equal-rank random ablation at broadcast is inert while J-space ablation bites, so
the subspace is not arbitrary. (−) but J-space ablation hurts fluency about as much
as reasoning (mh/flu damage ratio 1.27 vs random 0.56 at full k=32) — NOT the
clean fluency-preserving dissociation the paper reports. Expected: the *principal*
readout subspace (top output-energy dirs) is output-critical for all tokens, so
ablating it is partly brain damage. This is the Entry-5 subtlety realized.
Conclusion: operationalization #1 confirms the subspace is special but cannot show
reasoning-*selectivity*. Trying operationalization #2 (concept subspace from content
nouns + a clean fluency metric) in ablation_v2. Artifacts: `out/ablation_results.json`.

---

## Entry 14 (2026-07-10) — Corrected causal results. Core claim STRONGER; two prior "findings" were bug artifacts.

Consolidated re-run with correct `hf().logits` (rerun_causal_fixed.py, stats_fixed.py),
n_scored=90, baseline-prefers=73. All numbers supersede Entries 3, 8, and the F2
parts of earlier entries.

Flip rates @ s2, full band L18-28 (Wilson 95% CI):
```
  jlens    83.6% [73.4,90.3]     <- was 61.4% (buggy). Exceeds paper's Claude 54-70%.
  unembed  30.1% [20.8,41.4]     <- was 44.3%
  concept  13.7% [ 7.6,23.4]
  random    8.2% [ 3.8,16.8]
  McNemar jlens vs unembed/concept/random: all p<0.0001 (jl-only 40/52/56, other-only 1)
```
Strength sweep: s1 34% → s2 84% → s4 81% (monotonic-to-plateau).
Band gradient @ s2: hold 33% < early 55% ≈ control 56% < broadcast 79% ≈ full 84%.

**STRENGTHENED:**
- Steering efficacy (84%) now exceeds the paper's Claude range; the core "swaps are
  causal" claim replicates cleanly at 2.3B.
- J-lens is DECISIVELY the best causal handle (all alternatives p<0.0001). The
  output-orthogonality answer to Nanda's critique is now unambiguous.
- read/hold/broadcast gradient is cleaner: broadcast L24-28 carries 79/84 = 94% of
  the full band. Readability peaks at hold, causal potency peaks at broadcast —
  the dissociation stands and sharpens (Entry 8's conclusion holds, numbers up).

**REFUTED as bug artifacts (retract from the blog):**
- *Complementarity / "two remote controls" (Entry 3).* With correct logits unembed
  is essentially a SUBSET of J-lens (un-only=1, both=21, union 85% ≈ J-lens 84%).
  They are NOT complementary. The 80%-union and Jaccard-0.32 result, and the
  follow-up negative result about orthogonality, are all void.
- *Inverted-U "oversteering at s4" (probe_swap2 era).* Corrected: 84%→81% is a flat
  plateau, not a peak-then-decline.
- *J-lens vs unembed "not significant at n=70" (Entry 3, R2).* Bug artifact; now
  p<0.0001. A2 (author more items to settle it) is UNNECESSARY — dropped.

Net: the correction makes the paper's central steering claim replicate more strongly
and makes the J-lens's privilege unambiguous, at the cost of two nuances that were
readout artifacts. Honest, and better for the post: fewer cute-but-fragile side
findings, one clean strong core. Artifacts: `rerun_causal_fixed.py`,
`out/causal_fixed_results.json`, `stats_fixed.py`.

---

## Entry 12 — SAE as a third STEERING basis at L12: weak (7%), no complementary coverage — and why that's coherent

`sae_steer.py`: find each concept's SAE feature (contrastive top-1 over 5
templates), swap bridge→target feature decoder directions at L12, s=2, preference
flip. Result: **7% (5/70)**, and **0 of the 14 items neither J-lens nor unembed
flipped**. The Entry-3 complementarity prediction (SAE adds coverage) is NOT
supported.

Caveats (method): feature-finding is crude (contrastive top-1; top-k or supervised
would be fairer), and the SAE is a first pass (FVU 0.235, 24M tokens).

But the deeper reading is coherent and actually reinforces the central finding.
At L12 (output-orthogonal early regime), the three bases rank:
```
  J-lens transport  ~53%   (built to maximize an OUTPUT token's readout)
  unembed (output basis) 10%   (output basis, but L12 residual isn't in it yet)
  SAE (reconstruction basis) 7%   (reconstructs activations; not output-directed)
```
Only the transport steers well at L12 — because it is literally the map from
L12-space to the output. Neither the raw output basis (unembed) nor the sparse
reconstruction basis (SAE) is output-directed, so neither flips the answer from
this output-orthogonal layer. This is the same story as the geometry: to affect
the output from an early layer you must go through the transport.

Implication (reframes the SAE's role): the SAE's value is **readout/
interpretability** (what concepts are present, in a sparse human-readable basis),
NOT output-steering — steering wants an output-directed direction, which the SAE
decoder is not. A fair SAE test is therefore *detection* (can an SAE feature read
the bridge concept the model computed?), not *steering*. That is the right
next-session SAE experiment; the steering null here is partly expected, not a
failure of the SAE per se.
Artifacts: `sae_steer.py`, `out/sae_steer_results.json`.
