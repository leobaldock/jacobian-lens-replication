"""A1: ablation double-dissociation (the paper's core causal claim).

Ablate the principal J-space at band layers = top-k right singular vectors of
the linearized readout map (W_U*norm_scale) @ J_L, i.e. the residual-space
directions that most drive the output distribution through the lens transport.
Project them out of each band layer's output during the forward pass.

Metrics (behavioural, never greedy-graded):
  flexible : mean log P(target) at the multihop answer position (n=93).
  automatic: mean next-token NLL on wikitext (fluency/continuation).
Conditions: baseline; J-space and RANDOM (equal-rank) ablation at L24-28
(broadcast) and L18-23 (hold) and L18-28 (full), k in {8,32}.

Dissociation (pre-registered): J-space ablation at L24-28 drops multihop
log P(target) far more than random ablation of equal rank, while wikitext NLL
is similarly (un)affected by both. Disconfirms if random hurts multihop as much,
or if J-space ablation wrecks wikitext too, or if multihop is untouched.

Usage: uv run python ablation.py [--dry]
Writes out/ablation_results.json.
"""
import json
import sys
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
DRY = "--dry" in sys.argv
OUT_PATH = Path("out/ablation_results.json")
torch.manual_seed(0)


def main() -> None:
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf, getattr(hf, "model", None)):
        for nm in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if owner is not None and getattr(owner, nm, None) is not None:
                setattr(owner, nm, None)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    d = model.d_model

    blob = torch.load("out/unembed.pt")
    W_U = blob["W_U"].float()                       # [V, d]
    norm_scale = (1.0 + blob["norm"].float())       # [d]
    W_eff = W_U * norm_scale                          # [V, d]
    G = W_eff.T @ W_eff                               # [d, d] Gram of readout
    print("computed readout Gram G", tuple(G.shape), flush=True)

    def jspace_dirs(layer: int, k: int) -> torch.Tensor:
        """top-k right singular vectors of W_eff @ J_L (as [d,k])."""
        J = lens.jacobians[layer].float()             # [d,d]
        M = J.T @ G @ J                                # [d,d] = (W_eff J)^T (W_eff J)
        M = 0.5 * (M + M.T)
        evals, evecs = torch.linalg.eigh(M)           # ascending
        return evecs[:, -k:]                           # [d,k]

    def random_dirs(k: int) -> torch.Tensor:
        Q, _ = torch.linalg.qr(torch.randn(d, d))
        return Q[:, :k]

    # ablation hooks: project OUT the given subspace at each band layer's output
    def make_ablate_hook(V):  # V: [d,k] orthonormal (on mps)
        Vm = V.to("mps")
        def hook(module, inputs, output):
            h = output if torch.is_tensor(output) else output[0]
            hf32 = h.float()
            coeff = hf32 @ Vm                           # [.., k]
            hf32 = hf32 - coeff @ Vm.T
            h2 = hf32.to(h.dtype)
            return h2 if torch.is_tensor(output) else (h2, *output[1:])
        return hook

    def run_hooks(layers, dir_fn, k):
        handles = []
        for L in layers:
            V = dir_fn(L, k) if dir_fn.__code__.co_argcount == 2 else dir_fn(k)
            handles.append(model.layers[L].register_forward_hook(make_ablate_hook(V)))
        return handles

    # ---- data
    multihop = json.load(open("data/evaluations/lens-eval-multihop.json"))["items"]
    from jlens.examples import load_wikitext_prompts
    wiki = load_wikitext_prompts(8 if DRY else 20, min_chars=400)
    if DRY:
        multihop = multihop[:3]

    def target_tids(word):
        ids = []
        for v in (" " + word, word, " " + word.capitalize()):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                ids.append(e[0])
        return ids

    def multihop_logP():
        tot, n = 0.0, 0
        for it in multihop:
            tids = target_tids(it["target"])
            if not tids:
                continue
            ids = model.encode(it["prompt"], max_length=64)
            with torch.no_grad():
                logits = hf(ids).logits[0, -1].float()   # correct single-norm
            logp = torch.log_softmax(logits, -1)
            tot += max(logp[t].item() for t in tids)
            n += 1
        return tot / n, n

    def wikitext_nll():
        tot, ntok = 0.0, 0
        for text in wiki:
            ids = model.encode(text, max_length=128)
            with torch.no_grad():
                logits = hf(ids).logits[0].float()       # [seq, V] correct
            logp = torch.log_softmax(logits[:-1], -1)
            tgt = ids[0, 1:]
            tot += -logp[torch.arange(len(tgt)), tgt].sum().item()
            ntok += len(tgt)
        return tot / ntok

    def measure(label, layers=None, dir_fn=None, k=0):
        handles = run_hooks(layers, dir_fn, k) if layers else []
        try:
            mh, n = multihop_logP()
            nll = wikitext_nll()
        finally:
            for h in handles:
                h.remove()
        print(f"  {label:<26} multihop logP={mh:+.3f}  wiki NLL={nll:.3f}  (n={n})",
              flush=True)
        return {"label": label, "multihop_logP": mh, "wiki_nll": nll, "n": n}

    BANDS = {"broadcast_L24-28": range(24, 29),
             "hold_L18-23": range(18, 24),
             "full_L18-28": range(18, 29)}
    KS = [8] if DRY else [8, 32]

    print("=== ABLATION DOUBLE-DISSOCIATION ===", flush=True)
    rows = [measure("baseline")]
    for k in KS:
        for bname, layers in BANDS.items():
            if DRY and bname != "broadcast_L24-28":
                continue
            rows.append(measure(f"jspace {bname} k={k}", list(layers), jspace_dirs, k))
            rows.append(measure(f"random {bname} k={k}", list(layers), random_dirs, k))
    OUT_PATH.write_text(json.dumps(rows, indent=1))
    print(f"SAVED {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
