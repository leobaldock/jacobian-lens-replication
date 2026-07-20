"""Full-depth single-layer injection sweep with leakage control.

Layers 2..34 stride 2, conditions {jlens, unembed, random} at strength 8,
preference-flip metric on the baseline-correct subset. The last block (34)
is the leakage control: no computation follows it, so flips there measure
the passive direct-to-unembedding pathway for each code. jlens condition
runs where the lens has that layer (source layers stop at 33).

Coefficient (read along the intermediate's J-lens direction at that layer)
is identical across conditions, so injection norm is matched within layer.
Random directions are seeded per (item, layer) for reproducibility.

Writes out/probe_swap_earlyregime_results.json.
"""
import json
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
LAYERS = [5, 7, 9, 11, 13]
STRENGTHS = (2.0, 4.0, 8.0)
OUT_PATH = Path("out/probe_swap_earlyregime_results.json")


def single_token_id(word: str, tok) -> int | None:
    for v in (" " + word, word):
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            return enc[0]
    return None


def word_logit(logits: torch.Tensor, word: str, tok) -> float | None:
    best = None
    for v in (" " + word, word):
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            x = logits[enc[0]].item()
            best = x if best is None or x > best else best
    return best


def main() -> None:
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16
    ).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf, getattr(hf, "model", None)):
        for name in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if owner is not None and getattr(owner, name, None) is not None:
                setattr(owner, name, None)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")

    w_u = hf.lm_head.weight.detach().float().cpu()
    norm_scale = 1.0 + model._final_norm.weight.detach().float().cpu()

    def jlens_dir(token_id: int, layer: int) -> torch.Tensor | None:
        if layer not in lens.jacobians:
            return None
        v = lens.jacobians[layer].T @ (w_u[token_id] * norm_scale)
        return v / v.norm()

    def unembed_dir(token_id: int) -> torch.Tensor:
        v = w_u[token_id] * norm_scale
        return v / v.norm()

    def rand_dir(seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        v = torch.randn(model.d_model, generator=g)
        return v / v.norm()

    def coef_dir(token_id: int, layer: int) -> torch.Tensor:
        # read-out side: intermediate's J-lens direction where available,
        # else its unembed direction (only affects layers past 33)
        d = jlens_dir(token_id, layer)
        return d if d is not None else unembed_dir(token_id)

    def forward_logits(prompt, layer, a, b, strength=None) -> torch.Tensor:
        input_ids = model.encode(prompt, max_length=256)
        handles = []
        try:
            if a is not None:
                def hook(module, inputs, output):
                    h = output if torch.is_tensor(output) else output[0]
                    coef = (h.float() @ a.to(h.device)).unsqueeze(-1)
                    delta = coef * (strength * b - a).to(h.device)
                    h = h + delta.to(h.dtype)
                    return h if torch.is_tensor(output) else (h, *output[1:])
                handles.append(
                    model.layers[layer].register_forward_hook(hook)
                )
            with torch.no_grad():
                hidden = model.forward(input_ids)
                hidden = hidden if torch.is_tensor(hidden) else hidden[0]
                return model.unembed(hidden[:, -1])[0].float().cpu()
        finally:
            for h in handles:
                h.remove()

    items = json.load(open("data/experiments/probe-swap.json"))["items"]
    rows = []
    for idx, item in enumerate(items):
        prompt = item["prompt"].rstrip()
        tid_a = single_token_id(item["intermediate"], tok)
        tid_b = single_token_id(item["swap_to"], tok)
        if tid_a is None or tid_b is None:
            continue
        base = forward_logits(prompt, None, None, None)
        la, lb = (word_logit(base, item[k], tok)
                  for k in ("answer", "swap_answer"))
        if la is None or lb is None or la <= lb:
            continue

        rec = {"name": item["name"]}
        for layer in LAYERS:
            a = coef_dir(tid_a, layer)
            conds = {"jlens": jlens_dir(tid_b, layer),
                     "random": rand_dir(hash((item["name"], layer)) % 2**31)}
            for kind, bdir in conds.items():
                for s in STRENGTHS:
                    logits = forward_logits(prompt, layer, a, bdir, strength=s)
                    sa, sb = (word_logit(logits, item[k], tok)
                              for k in ("answer", "swap_answer"))
                    rec[f"{kind}_L{layer}@s{s:g}"] = (
                        sa is not None and sb is not None and sb > sa
                    )
        rows.append(rec)
        if (idx + 1) % 5 == 0:
            print(f"progress {idx + 1}/{len(items)}", flush=True)

    print(f"\n=== EARLY-REGIME FINE SWEEP (n={len(rows)})", flush=True)
    for layer in LAYERS:
        parts = []
        for kind in ("jlens", "random"):
            for s in STRENGTHS:
                key = f"{kind}_L{layer}@s{s:g}"
                if rows and key in rows[0]:
                    flips = sum(r[key] for r in rows)
                    parts.append(f"{kind}@s{s:g} {flips / len(rows):.0%}")
        print(f"  L{layer:>2}: " + "  ".join(parts), flush=True)
    OUT_PATH.write_text(json.dumps(rows, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
