> **Historical planning document.** It contains hypotheses and priorities that were
> later revised or invalidated. It is retained for transparency, not as a current
> claim summary or publicly verifiable preregistration. See
> [RESULTS.md](RESULTS.md).

# Research trajectory — workspace replication and extensions

Written 2026-07-10 (morning after Night 2). Companion to RESEARCH_LOG.md (what
happened) and BLOG_OUTLINE.md (the writeup). This file is where we decide what
to do next and why.

## NIGHT-3 EXECUTION STATUS (updated 2026-07-10 evening) — see RESEARCH_LOG 13-22
- P0 (unplanned, critical): found+fixed double-norm readout bug; re-ran all causal
  experiments. Steering 84% (was 61%); complementarity + oversteering were bug
  artifacts, retracted. DONE.
- A1 ablation: DONE. Reasoning-necessity replicates (concept ablation destroys
  multihop, random inert); full fluency-preservation does NOT (one-directional
  dissociation at 2.3B). 3 variants (v1 principal / v2 concept / v3 func-vs-content).
- A2: DROPPED (bug fix settled J-lens vs unembed at p<1e-4).
- B1 Qwen cross-family: geometry auto-runs when the throttled shard-1 download
  finishes (grinding ~1.2G/4G). Causal deferred (needs full model).
- C1 SAE detection: DONE (null; single features miss inferred concepts; subspace
  probe is the fair follow-up per arXiv 2606.06333).
- C2 sentiment cartography: DONE (outside workspace). Extended to C-cartography:
  5 capabilities, all outside workspace, confirmed at band L20.
- C5 EQ modulation: DONE (on-demand entry, 98% rank<=10 robust). Rescues selectivity.
- Extras (free exploration): white-bear (no rebound at 2.3B), C4 self-model
  (outside-workspace feature; ego needs task test), eq_layers (held content in
  broadcast band ≠ reasoning hold band → content-type-specific sub-bands), capacity
  (running), rank-1 bf16-nondeterminism method note.
- NOT done (future): C3 workspace-supervised training pilot (deferred — risky on
  throttled MPS, deserves dedicated setup); B1 causal + B2 scale curve (download-
  throttled); C4-as-task (ego-in-workspace); subspace SAE detection.
  [B1 causal + B2 scale curve were subsequently COMPLETED later that night.]

## NEXT (written 2026-07-11 after full-night review) — strengthen, then scale

Local strengtheners FIRST (each ~1-2h, they de-risk both posts):
1. POSITIVE CONTROL for the cartography overlap metric: a known-workspace direction
   (C5 held-emotion J-lens dir, or a multihop bridge dir) must score HIGH overlap by
   the same metric, else all "outside the workspace" claims are unfalsifiable.
   Highest priority — a reviewer's first attack.
2. VARIANCE-MATCHED random ablation control: concept-ablation removes high-variance
   dims; current random control removes near-empty ones. If concept still beats
   variance-matched random on multihop, Entry-16 stands; else retract.
3. Paraphrase C5 (instruction never contains the emotion word) + emotion-specificity
   readout: rules out instruction-echo; upgrades on-demand entry to conceptual.
4. Per-position capacity readout: distinguish "capacity 1-2" from a SERIAL workspace
   that time-shares concepts across positions (potentially a better finding).
5. Generation-based hallucination/deception redo (hf.generate, parse output): fixes
   the E2B prefill special-token quirk that killed both v1 attempts.
6. Matched-position rerun of Entry 22 (content-type sub-bands).
7. Flow evidence for read->hold->broadcast: patch hold-band content into a fresh
   context, watch whether it broadcasts later (static map -> dynamic mechanism).

GPU rental plan (harness ports to CUDA by device string; lens fit parallelizes):
- Tier 1 (~$50-100, flagship): WITHIN-FAMILY scale ladder — fit Gemma E4B/12B/27B
  lenses on an H100, run the identical behavioral battery at every size (steering,
  capacity, white-bear, ablation cleanliness, poetry commit position, deception
  compliance). Turns every "scale buys X" anecdote into a curve. Post: "What scale
  buys the workspace."
- Tier 2 (~$10-20, safety headline): deception dissociation on a lie-compliant model
  (Qwen-14B-it / Gemma-27B): output the lie while the workspace holds the truth.
- Tier 3 (~$30-60, original): C3 workspace-supervised LoRA pilot at 4-8B (auxiliary
  line-break readability loss vs control; measure commit shift + transfer).
Order: local strengtheners -> Tier 1 -> Tier 2 on same box -> Tier 3 dedicated.

## STRENGTHENING-SESSION-2 UPDATE (2026-07-10 late) — new lead result + revised priorities
Local strengtheners DONE (S1-S6 + regression-lens + creativity pilot + confabulation).
Net: core hardened; readability/causality dissociation + sub-bands RETRACTED; a NEW lead
result emerged. Revised priority order for next (mostly GPU rental):
- ★ TOP: CONFABULATION DETECTOR (E40) — workspace-readout entropy detects real-vs-
  confabulated at AUROC 1.0 while output confidence is at chance; confound-controlled.
  Scale it: (a) bigger models + full knowledge-boundary (obscure-but-real, graded
  uncertainty), (b) proper held-out AUROC vs established probe/logit hallucination
  detectors, (c) is the J-space entropy signal BETTER/earlier than a generic hidden-state
  probe? — ties hallucination detection to the workspace/reportability construct. This is
  now the most publishable single result; could be its own safety-focused post.
- Tier 1 scale ladder (steering/capacity/ablation/white-bear across Gemma E4B/12B/27B).
- KL-tuned-lens vs J-lens (regression-lens already fell to J-lens; KL-tuned is the
  stronger rival — deferred, MPS-slow, do on rental).
- Creativity blend task + judge scoring on a bigger model (CREATIVITY.md).
- Deception dissociation on a lie-compliant model.
Retracted/paused: read/hold/broadcast pipeline framing; content-type sub-bands.

## SCALING DISCIPLINE (2026-07-11, Leo's call)
No scale CLAIMS without scale DATA. Post 1 phrases every 2.3B-vs-Claude difference
as a single-scale observation / hypothesis, never "scale buys X" as fact. The plan:
1. Close all local gaps (grader audit, ignition proper protocol, dual-task,
   estimator sanity, Qwen capacity/cos points).
2. Freeze a ROBUST, portable experiment battery (device-string CUDA port, checkpoint/
   resume, per-model floor/ceiling calibration baked in). Every script that will run
   on the ladder gets hardened locally first.
3. Rent GPU hours and run the chosen battery across the ladder:
   - Gemma: E2B (done) / E4B / 12B / 27B (lenses must be FITTED, the main cost).
   - Qwen: 0.8B/1.7B/4B/8B/14B/32B (public pre-fitted lenses exist, near-zero
     fitting cost; the cheap ladder).
   - Stretch: gpt-oss-20b (+120b if budget allows) for a third family; needs
     lens fitting, MoE wrinkle to validate.
   Battery candidates: steering flip-rate, capacity (per-position), white-bear,
   ablation cleanliness (variance-matched), confabulation AUROC + graded boundary,
   poetry commit position, deception compliance, injection dose-cliff width,
   geometry (||J||/effrank/cos).
Only after the ladder do we write the scaling discussion (own post or post-1 update).

## AVENUES UPDATE (2026-07-11, morning review with Leo) — three threads formalized

From the morning debrief. These are the post-2-candidate research lines, each with a
cheap local gate before any rental spend. Order reflects evidence strength, not
excitement.

### Thread 1 — Confabulation detector robustness program (highest value/dollar)
Status: AUROC 1.0 on known-vs-fictional across 3 domains (E40/41), confound-controlled
for tokenization. Honest limits: only tested the extremes; n=12/group; one model; no
baseline comparison. Before claiming "hallucination detection":
- 1a. ENTITY-vs-FACT control (local, ~1h): real entities the model knows exist but
  whose attribute it doesn't know (small-town populations, minor-figure birth years).
  High entropy there = genuine knowledge detector; low = novelty/familiarity detector.
  This is the make-or-break control. Disconfirming outcome: entropy tracks entity
  familiarity, not fact knowledge.
- 1b. GRADED knowledge boundary (local): obscure-but-real items spanning easy to
  50/50 to unknown; plot workspace entropy vs empirical accuracy (sampled k times).
  If monotone/calibrated, upgrade claim from detector to uncertainty quantifier.
- 1c. BASELINES head-to-head (local, the reviewer question): trained linear probe on
  raw hidden states (Azaria-Mitchell style) + output semantic entropy (Farquhar) vs
  our zero-shot single-pass workspace entropy, held-out AUROC. Our selling point is
  no-training no-sampling; must show we're at least competitive.
- 1d. Scale check on Qwen 4B/8B with existing public lenses (local).
- 1e. Endpoint if 1a-1c hold: generation-time abstention signal ("I don't know"
  instead of confabulating). Own safety post.

### Thread 2 — Capacity: scale curve + capability link
Status: serial, ~1.3 distinct concepts, parallel ~0 (E35). Paper's Claude: 10-25.
- 2a. Capacity-vs-scale curve LOCALLY: identical per-position protocol on Qwen3.5
  0.8B/1.7B/4B (+8B if it fits in 24GB) with the public pre-fitted lenses, plus
  Gemma 2.3B = 5-point curve, $0. Key question: does parallel capacity emerge (a
  shelf appears) or does serial rotation just broaden?
- 2b. Capacity-to-capability FUNCTIONAL test (the novel bit): k-constraint tasks
  ("write a sentence satisfying these k conditions", constraints individually
  verified known). Does measured workspace capacity predict the k at which each
  model cliffs? If capacity ~1 predicts failure at k=2 while a capacity ~4 model
  fails at k=5, capacity mechanistically explains a capability cliff. Design the
  task battery before running (floor/ceiling calibration per model, the E2B
  linecount lesson).

### Thread 3 — Creativity (Leo's idea): the 4B gate before any scaling
Status: mechanism + dose cliff shown; zero evidence of creativity gain; hypothesis
currently UNSUPPORTED (see CREATIVITY.md). Skeptic's crux: injection may be nothing
more than an awkward prompt channel. The discriminating local experiment, on
Qwen3.5-4B (already on disk, lens validated at 80% flip):
- 3a. CAPACITY GATE first: per-position capacity on Qwen-4B (shared with 2a). If
  still ~1 serial, co-holding A+B is impossible and blending is premature below
  some larger scale; that alone is the answer, cheaply.
- 3b. INJECT-vs-PROMPT blend test: prompt about A; arms = no-injection / inject
  remote B sub-blurt / prompt-state B ("work B in"). Judge-scored novelty,
  appropriateness, and HOW B is incorporated (literal vs structural/metaphoric).
  Decision rule, written down now: if injection is indistinguishable from
  prompt-stating, the thread loses its distinctive content and we drop it; if
  distinguishable (subtler incorporation, different association structure), it
  earns rental budget.
- 3c. Cliff mapping at 4B: does the usable strength window widen with scale? If
  not, "scale buys the blending regime" loses support before we spend.

### Thread 4 — Band-shift training (Leo's idea, 2026-07-11): move the aligned band, test if the workspace moves with it
Supersedes/absorbs C3 as the sharper version: target the MECHANISM (output-basis
rotation) not the symptom (line-break readability). The one experiment that tests
whether the geometry is CONSTITUTIVE of the workspace or merely correlated.
- Loss options: (a) DIRECT: JVP-probe alignment loss on cos(J-transport, output
  subspace) at target layers; second-order gradients, rental-tier. (b) PROXY (local,
  do first): self-distillation decodability loss — unembed(norm(h_l)) must predict
  the model's final output at chosen mid layers; forces early rotation as a side
  effect; adjacent to early-exit training (CALM), which shows band-shift-earlier is
  survivable. Novelty: nobody has measured WORKSPACE properties after such training.
- Design: LoRA on E2B, aux-loss arm vs plain-finetune control on identical data;
  REFIT lens post-training (weights changed); run the standard battery pre/post.
- Success criterion (pre-registered): band counts as moved ONLY if CAUSAL properties
  travel with it (steering flips, ablation selectivity, on-demand loading in the
  newly aligned layers). Geometric cosine shift alone = Goodhart risk (thin readable
  veneer, real computation stays orthogonal); never grade on the lens metric alone.
- Predicted cost profile (discriminating): early-shift should SELECTIVELY tax
  automatic capabilities/fluency first (centipede effect) while verbalizable
  reasoning holds or improves. Uniform degradation = just brain damage = null.
- Control sibling: push band LATER (shrink workspace); flexible reasoning should
  degrade first. Double dissociation across the two directions = the strong result.
- Payoffs if it works: (i) causal status for the geometry headline; (ii) planning/
  commit-shift (original C3 prediction becomes a corollary); (iii) safety framing:
  transparency-by-construction, a wider auditable window at known capability cost.
- Order: after post-1 gaps close. Proxy version is local (multi-evening); direct
  version + 4B rides the rental ladder.

### Thread 5 — Base vs instruction-tuned (promoted 2026-07-11, resolves the E48 confound + engages the paper directly)
The ignition ladder (E48) found resolution sharpness is family-dependent (Gemma-IT
gradual, Qwen-base sharp) not scale-dependent, BUT all our Qwens are base and Gemma is
IT, so family and tuning are confounded. The paper studies POST-TRAINED Claude and
explicitly finds post-training reshapes the J-space (assistant POV, empathy, safety
enter after tuning) — so base-vs-IT is a first-class question. Clean control, local:
- 5a. Fit a lens on `unsloth/gemma-4-E2B` (BASE, same arch/size as our -it, non-gated).
  One overnight fit (~ same cost as the original E2B fit; fit_gemma4_base.py ready).
- 5b. Rerun the identical battery on base-Gemma vs our -it results: ignition width,
  geometry (dead zone / cos / effrank), steering flip-rate, on-demand emotion loading,
  capacity. Pre-registered reads:
    * ignition width: base-Gemma GRADUAL (~0.36) => sharpness is ARCHITECTURE (Gemma
      smooths regardless of tuning); base-Gemma SHARP (~0.08) => instruction tuning
      SMOOTHS resolution (an IT effect, directly comparable to the paper's base-vs-
      post-trained J-space finding).
    * DEAD ZONE ORIGIN (Leo's hypothesis 2026-07-11): our "mid-band low-||J|| dead
      zone is a Gemma-architecture quirk" (B1/B2) has the SAME IT-vs-base confound —
      only ever Gemma-IT vs Qwen-base. Compute base-Gemma per-layer ||J|| (free from
      the lens). Reads: dead zone PRESENT in base-Gemma => architectural (claim holds,
      de-confounded); ABSENT => POST-TRAINING creates it (big, surprising; pairs with
      the ignition result — IT has {dead zone + gradual}, base has neither => one
      post-training change). NOTE: this concerns the GEOMETRIC dead zone only; it does
      NOT revive the retracted FUNCTIONAL read/hold/broadcast pipeline (that failed on
      the per-layer-rate metric, independent of geometry). Measure ||J||, effrank, cos
      per layer and compare the whole three-regime profile IT vs base.
    * on-demand emotion / assistant-POV content: expect WEAKER or absent in base
      (the paper says these enter with post-training) — a direct replication of the
      paper's post-training claim on open models.
  Caveat to record: effrank + cos gradients are the ROBUST part (present in base Qwens
  AND IT Gemma => neither pure arch nor pure tuning). Only the Gemma-vs-Qwen
  DIFFERENCES (dead zone) inherit the confound; that's what 5b de-confounds.
- 5c. If interesting, add a Qwen-INSTRUCT lens (fit or public if available) for the
  2x2 (family x tuning) to fully de-confound.
Value: resolves a confound in a to-be-published result, AND turns into an independent
replication of the paper's "post-training shapes the workspace" claim on open models.
Highest-leverage local overnight job right now.

### Thread 6 — Ignition mechanism: WHY is Gemma gradual and Qwen sharp? (Leo, 2026-07-12)
E48/E49 established sharp-vs-gradual is architecture (not scale, not tuning) but not
WHICH architectural feature. The E2B config gives two concrete suspects (checked
2026-07-12, models/gemma-4-E2B-base/config.json):
  (a) KV-CACHE SHARING: num_kv_shared_layers=20 of 35 => layers L15+ reuse earlier
      layers' K/V. Our dead zone onset is EXACTLY L15 (= 35-20). Layers that cannot
      write fresh KV lose a path to influence downstream computation => low ||J||.
      Also 28/35 sliding-window (512) layers, though irrelevant at our ~128-token
      prompts.
  (b) PER-LAYER EMBEDDINGS (hidden_size_per_layer_input=256): every layer receives a
      fresh input keyed to the TOKEN ID. ** MEASUREMENT CONFOUND for ignition: our
      blend hook replaces only the layer-0 embedding; Gemma keeps re-injecting the
      PLACEHOLDER token's identity at all 35 layers, anchoring the readout and
      plausibly smearing the alpha-transition. Qwen has no PLE, so its blend is pure. **
      Gemma's "gradual resolution" may be an artifact of the protocol colliding with
      PLE, not a fact about its dynamics.
Experiments, cheapest-first:
- 6a. PLE-BLEND CONTROL (no new fit, ~1h): hook the per-layer embedding path too and
  blend BOTH inputs at {W}; rerun ignition on E2B. If Gemma turns SHARP => the
  gradualness was a PLE artifact; retract/reframe the E48 family contrast (the honest
  headline becomes a methods lesson: input-blend ignition probes are invalid on
  PLE models unless all input paths are blended). If still gradual => real dynamics.
- 6b. DENSE-GEMMA CONTROL (one fast fit): gemma-3-1b-pt (unsloth, ungated; dense, no
  KV-sharing, no PLE). Fit a lens (~1-2h at 1B), run geometry + ignition. Predictions:
  dead zone ABSENT + ignition SHARP => pins both on the E-series machinery (KV-share
  for the dead zone per the L15 boundary match; PLE and/or KV-share for gradualness),
  not "Gemma family". Dead zone PRESENT => it's Gemma-family-wide (norms/softcap).
- 6c. THIRD FAMILY (one fast fit): Llama-3.2-1B (unsloth, ungated) and/or
  OLMo-2-1B (ties to the Three Phases paper's models). Prediction: standard dense
  arch => smooth ||J||, sharp ignition, like Qwen. A gradual standard model would
  break the correlation and reopen the question.
- 6e. KV-BOUNDARY DOSE TEST (Leo, 2026-07-13): validate the KV-share mechanism on a
  SECOND E-series model with a DIFFERENT share boundary. PRE-REGISTERED from configs
  before fitting: gemma-3n-E2B (30L, 10 shared) predicts dead-zone onset at L20
  (depth 0.67); gemma-4-E4B (42L, 18 shared) predicts L24 (depth 0.57); our E2B
  confirmed onset L15 (depth 0.43). If the onset MOVES to each model's own boundary,
  mechanism validated (dose-response); if it stays at ~0.43 depth, the L15 match was
  coincidence — retract the mechanism claim. Model choice: 3n-E2B preferred (11GB,
  ~4-5h fit; carries AltUp = bonus datapoint but needs a jlens smoke test first);
  E4B fallback (same-generation machinery, guaranteed compatible, ~16GB tight/slow).
  Also delta-metric ignition on the fitted model (expect GRADUAL if machinery story
  holds).
- 6d. IMPACT (after 6a-c settle what's real): does sharpness matter behaviorally?
  Candidate link: winner-take-all resolution <-> blurt-vs-blend steering behavior,
  ambiguity resolution on garden-path/ambiguous prompts. Design after 6a.
Mechanistic hypothesis to test across all models: sharpness correlates with mid-band
||J|| (amplification available to pull a blend apart); Gemma has no mid-band gain
(dead zone) and is gradual; Qwen has smooth gain and is sharp. 6b/6c populate the
scatter.

### Capacity scaling: DECISION (Leo, 2026-07-12) — follow-up post, GPU rental
Thread 2 (capacity-vs-scale + capacity-vs-capability) is committed as the FOLLOW-UP
post on rented GPU (Gemma E4B/12B/27B fits + Qwen 8B/14B/32B with public lenses +
identical battery). Not a post-1 blocker. Local two-point curve (E46) appears in
post 1 as an observation only.

## North star

Two deliverables, in order:
1. **Blog post 1 (the replication+):** "Anthropic's workspace paper on a MacBook."
   Replication of the core claims at 2.3B, plus the read/hold/broadcast geometry
   and the readability/causality dissociation as our original contribution.
   Nearly all evidence is in hand; the biggest gap is the ablation
   double-dissociation (the paper's core causal claim, still untested by us).
2. **Blog post 2 (candidate, pick later):** either "workspace-supervised
   training" (can the lens make small models plan earlier?) or "cartography of
   the automatic 90%" (where the workspace-independent capabilities live).
   Both fall out of tracks below; choose after pilots.

---

## Track A — Finish the replication (blog post 1 blockers)

- **A1. Ablation double-dissociation (F4, core claim).** Design pre-registered in
  RESEARCH_LOG Entry 5. Ablate top-k right-singular directions of (W_U·norm·J_L)
  at broadcast L24-28 (and separately full band); measure multihop preference
  margin (should collapse) vs wikitext NLL and typo readout (should survive);
  random-subspace ablation of equal rank as control. Preference metrics, never
  greedy. STATUS: design done, unimplemented. ~1h GPU.
- **A2. Settle J-lens vs unembed (p=0.073).** Author ~70 new probe-swap items to
  reach n≈140 (single-token bridge+target, baseline-preference filtered), rerun
  the two band conditions. Settles the last hedged claim in the post. ~1.5h GPU
  after authoring.
- **A3. Remaining paper experiments not yet touched:** ignition (embedding-blend
  threshold sweep), capacity (80-word lists), dual-task interference, directed
  modulation. Each maps to a shipped dataset. Medium value for the post (nice
  figures, not blockers). ~1-2h GPU each.
- **A4. Grader audit (R4)** before publishing numbers: hand-check 20 random items
  across the main metrics. CPU, an evening task.

## Track B — The geometry/regimes extension (our contribution)

- **B1. Cross-family check: Qwen3.5-4B with the PUBLIC pre-fitted lens**
  (neuronpedia/jacobian-lens repo, 1000-prompt lens, no fitting needed). Run:
  geometry analysis (CPU once lens downloaded), eval suites, single-layer causal
  sweep. Tests whether read/hold/broadcast generalizes across families and
  whether the three-phase geometry paper's observational phases match our causal
  map on their own model family. HIGH value: turns our central finding from
  one-model into two-family. ~2h GPU + CPU.
- **B2. Within-family scale point: E4B lens fit.** ~16GB weights in bf16 makes
  fitting tight on 24GB and slow (~6h for 50 prompts); defer to a dedicated
  night or a rented GPU. Decide after B1.
- **B3. Estimator sanity (Entry 1 caveat):** per-position Jacobian vs summed
  estimator on a few layers to confirm the mid-zone ||J||≈1 collapse isn't an
  estimator artifact. Cheap GPU (~20 min), strengthens the geometry section.

## Track C — New directions (from 2026-07-10 discussion)

- **C1. SAE detection test (the fair SAE test).** Does the L12 SAE read computed
  bridge concepts (probe-swap prompts) and sentiment? Reframes the SAE from
  failed steering handle to readout instrument. ~30 min GPU, reuses concept
  feature profiles from sae_steer.py.
- **C2. Cartography of the automatic 90% — sentiment first.** (1) Linear probes
  per layer on a small sentiment set to locate valence; (2) measure overlap of
  probe direction with top J-lens directions (prediction: near-orthogonal);
  (3) causal check: steer with the J-space-orthogonalized probe direction, flip
  classification without touching workspace readouts. First landmark on the
  "specialist processors" map; the paper hands us the prediction. ~1h GPU.
- **C3. Workspace-supervised training pilot.** LoRA-finetune E2B on couplets with
  an auxiliary J-lens readability loss at the line break vs plain-finetune
  control; measure commit-position shift, rhyme success, and transfer to held-out
  constraint tasks. The MTP connection suggests it's not crazy; the Goodhart risk
  (display vs use) is the thing the control isolates. This is a multi-evening
  project: fresh implementation, its own failure modes. Do NOT bundle into a
  replication night. Pilot on a dedicated night after post-1 evidence is banked.
- **C4. Self-model/ego probes.** Occurrent self-model (workspace) vs standing
  persona (automatic prior): probe self-referential content, measure J-space
  overlap, test whether persona survives workspace perturbation. After C2
  establishes the cartography method on the easier landmark.
- **C5. EQ directed-modulation.** "Hold the narrator's feeling in mind while
  copying text": do emotion concepts enter the J-space on demand where plain
  continuation leaves them dark? Uses the modulation-topic template we already
  render. Cheap (~30 min GPU); a good post-2 teaser either way.

## Prioritization logic

Post-1 blockers first (A1, A2), then the highest-leverage generalization (B1),
then the cheap new-direction openers (C1, C2, C5) that tell us which post-2 to
write. C3 is the most exciting idea but needs a dedicated night and fresh eyes.
A3 experiments are nice-to-have figures we can slot into any spare window.

---

# TONIGHT (Night 3) — 8-hour window plan

Evening prep (while Leo is around, GPU mostly idle):
- P1. Implement A1 (ablation) per Entry 5; dry-run on 3 items at tiny k to
  validate wiring and metrics before the window.
- P2. Author and validate the ~70 new probe-swap items for A2 (single-token
  checks, category balance); no GPU needed beyond a quick tokenizer pass.
- P3. Download the Qwen3.5-4B pre-fitted lens + model weights (~8GB, disk is
  fine); smoke-test jlens.from_hf on Qwen (one lens.apply call).
- P4. Write the night runner: chained stages, per-stage logs, monitors with
  failure signatures, caffeinate, checkpoint-friendly ordering.

Night chain, in order (est. GPU time, cumulative ~6.5h of 8):
1. **A1 ablation double-dissociation** (~1h). The single most important run.
   Gate: if the dry-run surfaced issues in prep, this slips to first thing
   tomorrow with me watching, and the night starts at stage 2.
2. **A2 probe-swap n-expansion** (~1.5h): new items, J-lens + unembed band
   conditions + random null on the expanded set.
3. **B1 Qwen3.5-4B** (~2h): eval suites + single-layer sweep (geometry runs on
   CPU alongside).
4. **C1 SAE detection** (~0.5h).
5. **C2 sentiment cartography** (~1h): activation harvest + probes + overlap +
   orthogonalized steering check.
6. **C5 EQ modulation** (~0.5h) if the window allows; else it's tomorrow's
   warm-up.
Slack: ~1.5h for retries and slow stages. Every stage writes its own
out/*.json and is independently resumable; a stage failure skips forward rather
than killing the night.

Morning deliverables to expect:
- Ablation verdict on the paper's core claim (the post's missing pillar).
- A settled (or honestly unsettled at n=140) J-lens vs unembed comparison.
- The three-regime map on a second model family.
- First data on SAE-as-detector, sentiment's home outside the workspace, and
  whether emotion enters the workspace on demand.

Decision points for tomorrow:
- If ablation shows the double dissociation: post 1 is evidence-complete; shift
  to drafting + A3/A4 polish.
- If Qwen replicates the regimes: promote the geometry to the post's headline
  and queue E4B (B2) for the scale curve.
- Pick post 2 direction based on C1/C2/C5 signals: training (C3) vs cartography
  (C2/C4).
