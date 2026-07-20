"""SAE-feature steering: the third code, at one layer per regime.

For each probe-swap item: find the swap target's SAE feature at layers
6 (early regime), 17 (dead zone), 28 (late regime) by encoding the word's
activations over 4 concept templates and taking the feature with the highest
mean activation that fires in ALL templates. Steer by injecting the decoder
column (normalized) with the usual hook at s4 and s8. Also runs jlens /
unembed / random at L17 (s8) to fill the dead-zone row of the matrix.

Reports coverage (items with a usable feature) alongside flip rates.
Writes out/probe_swap_sae_results.json.
"""
import json
from pathlib import Path

import torch
import transformers

import jlens
from jlens.hooks import ActivationRecorder

MODEL = "unsloth/gemma-4-E2B-it"
SAE_REPO = "decoderesearch/gemma-4-saes"
SAE_IDS = {
    6: "gemma-4-e2b/btk-mat-layer-6-k-100",
    17: "gemma-4-e2b/btk-mat-layer-17-k-100",
    28: "gemma-4-e2b/btk-mat-layer-28-k-100",
}
SAE_STRENGTHS = (4.0, 8.0)
OUT_PATH = Path("out/probe_swap_sae_results.json")

TEMPLATES = [
    " An article about {w}",
    " I keep thinking about {w}",
    " The lecture was about {w}",
    " A story about {w}",
]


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
    from sae_lens import SAE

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

    saes = {}
    for layer, sae_id in SAE_IDS.items():
        sae = SAE.from_pretrained(SAE_REPO, sae_id, device="cpu")
        saes[layer] = (sae if not isinstance(sae, tuple) else sae[0]).to(
            torch.float32
        )
    print("SAEs loaded", flush=True)

    w_u = hf.lm_head.weight.detach().float().cpu()
    norm_scale = 1.0 + model._final_norm.weight.detach().float().cpu()

    def jlens_dir(token_id: int, layer: int) -> torch.Tensor:
        v = lens.jacobians[layer].T @ (w_u[token_id] * norm_scale)
        return v / v.norm()

    def unembed_dir(token_id: int) -> torch.Tensor:
        v = w_u[token_id] * norm_scale
        return v / v.norm()

    def rand_dir(seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        v = torch.randn(model.d_model, generator=g)
        return v / v.norm()

    # --- feature finding: word -> {layer: (feature_idx, decoder_dir)} ---
    items = json.load(open("data/experiments/probe-swap.json"))["items"]
    words = sorted({i["swap_to"] for i in items})
    feats: dict[str, dict[int, tuple[int, torch.Tensor]]] = {w: {} for w in words}
    print(f"finding features for {len(words)} words...", flush=True)
    with torch.no_grad():
        for w_idx, w in enumerate(words):
            per_layer_acts = {l: [] for l in SAE_IDS}
            for t in TEMPLATES:
                ids = model.encode(t.format(w=w), max_length=32)
                with ActivationRecorder(model.layers, at=list(SAE_IDS)) as rec:
                    model.forward(ids)
                for l in SAE_IDS:
                    per_layer_acts[l].append(
                        rec.activations[l][0, -1].float().cpu()
                    )
            for l, sae in saes.items():
                acts = torch.stack(per_layer_acts[l])          # [4, d]
                f = sae.encode(acts)                            # [4, d_sae]
                fires_all = (f > 0).all(dim=0)
                if not fires_all.any():
                    continue
                mean_act = f.mean(0) * fires_all.float()
                idx = int(mean_act.argmax().item())
                d = sae.W_dec[idx].detach().clone()
                feats[w][l] = (idx, d / d.norm())
            if (w_idx + 1) % 30 == 0:
                print(f"  features {w_idx + 1}/{len(words)}", flush=True)

    coverage = {l: sum(1 for w in words if l in feats[w]) for l in SAE_IDS}
    print(f"feature coverage by layer (of {len(words)} words): "
          f"{coverage}", flush=True)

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
        # SAE condition at all three layers
        for layer in SAE_IDS:
            entry = feats[item["swap_to"]].get(layer)
            if entry is None:
                continue
            _, bdir = entry
            a = jlens_dir(tid_a, layer)
            for s in SAE_STRENGTHS:
                logits = forward_logits(prompt, layer, a, bdir, strength=s)
                sa, sb = (word_logit(logits, item[k], tok)
                          for k in ("answer", "swap_answer"))
                rec[f"sae_L{layer}@s{s:g}"] = (
                    sa is not None and sb is not None and sb > sa
                )
        # fill the L17 dead-zone row for the other codes (s8)
        a17 = jlens_dir(tid_a, 17)
        for kind, bdir in (("jlens", jlens_dir(tid_b, 17)),
                           ("unembed", unembed_dir(tid_b)),
                           ("random", rand_dir(hash((item["name"], 17)) % 2**31))):
            logits = forward_logits(prompt, 17, a17, bdir, strength=8.0)
            sa, sb = (word_logit(logits, item[k], tok)
                      for k in ("answer", "swap_answer"))
            rec[f"{kind}_L17@s8"] = (
                sa is not None and sb is not None and sb > sa
            )
        rows.append(rec)
        if (idx + 1) % 10 == 0:
            print(f"progress {idx + 1}/{len(items)}", flush=True)

    print(f"\n=== SAE STEERING (n={len(rows)})", flush=True)
    keys = sorted({k for r in rows for k in r if k != "name"})
    for k in keys:
        sub = [r[k] for r in rows if k in r]
        print(f"  {k}: pref_flip {sum(sub)}/{len(sub)} "
              f"({sum(sub) / len(sub):.1%})", flush=True)
    OUT_PATH.write_text(json.dumps(
        {"coverage": coverage, "rows": rows}, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
