# Related work (for the blog post) — checked 2026-07-09

- **Workspace paper** — "Verbalizable Representations Form a Global Workspace in
  Language Models", Anthropic, transformer-circuits.pub/2026/workspace. The thing
  we replicate. J-lens, J-space, verbal report, directed modulation, selectivity.

- **Neel Nanda's review** (LessWrong, "A Review of Anthropic's Global Workspace
  Paper"). Convinced by the *existence* claim, skeptical of fine details. Key
  critiques we can engage:
  1. **Output-basis bias**: "the question is not why models think in terms of
     J-Lens, but why J-Lens is aligned enough with how the model actually thinks
     to be useful." → Our per-layer cos(jlens,unembed) analysis is a direct answer:
     J-lens is ~orthogonal to the output basis early/mid (cos≈0), so where it
     works there, it is NOT just reading the output basis. It earns its keep
     exactly in the regime the logit lens fails (F1).
  2. **Linear-relationship confound**: France/Paris may be linearly related in
     unembed space, so a "swap" rides that rather than editing an intermediate.
     → Our confound check: flip success is uncorrelated with answer-pair unembed
     cosine (r=+0.03; flipped 0.333 vs not-flipped 0.325). Same concern Leo raised
     about Brazil/Amazon; answered.
  3. **Weak replication on smaller models**: his Qwen-27B replication was "less
     clean." → We are at 2.3B (E2B) and also see messier structure (degenerate
     poetry steering, regime splitting). Corroborates and extends.
  4. **Confounded interventions** ("you're just steering it to say the token").
     → preference-flip metric + random-direction null (4.3%) + this confound check.

- **Three geometric phases** — "A Geometric Perspective on Next-Token Prediction
  in LLMs: Three Emerging Phases" (arXiv 2605.09011; Qwen2.5 & OLMo2, 1B–32B,
  purely observational). Phases: (1) Seeding/Multiplexing — effective rank
  expands, candidates in superposition; (2) Hoisting/Overriding — rank stabilizes,
  distribution concentrates, grows linearly with depth; (3) Focal Convergence —
  high-energy low-rank updates write the winner aligned with the unembedding.
  **Positioning**: our three regimes are consonant (late = output-aligned) but
  defined on a *different object* — the fitted Jacobian J_L=E[∂h_final/∂h_L]
  (its norm, effective rank, and alignment of J_L^T u with u) — and, unlike that
  paper, we tie the geometry to (a) causal steerability via lens swaps and (b) the
  workspace paper's lens readability. We must cite them and NOT claim to have
  discovered three phases.

- **Lens family** (for the "translators" framing):
  - Logit lens (nostalgebraist, 2020): decode h_L with W_U directly = assume
    output basis. Fails early/mid — our F1 confirms (matches cos≈0 there).
  - Tuned lens (Belrose et al., 2023): learn an affine A_L per layer to map h_L to
    the final distribution (KL objective). The J-lens is a *training-free* cousin:
    the averaged local linearization E[∂h_final/∂h_L] instead of a fitted affine.
  - Future Lens (Pal et al., 2023); Patchscopes (Ghandeharioun et al., 2024): the
    J-lens is roughly the linear special case of "ask the model to decode this
    state."
  - Steering: ActAdd (Turner et al.), RepE (Zou et al.). Our unembed-direction
    condition = naive output-basis steering; it only works late — a practitioner
    caveat.
  - SAEs: Bricken et al. 2023, Templeton et al. 2024, Gao et al. 2024 (TopK). A
    different (sparse, overcomplete) basis for read/steer. Our L12 SAE tests
    whether that basis captures early-regime content the output basis misses.

- **GWT roots**: Baars 1988; Dehaene & Changeux (global neuronal workspace,
  ignition/broadcast). The paper's cognitive framing.
