"""F2: is the J-lens direction causally special, or does any
concept-correlated direction work?

Same protocol as probe_swap_control.py (workspace band L18-28, strength 2,
pref_flip on the 70-item baseline-correct subset), but the injected direction
b_hat comes from:
  - "unembed": the raw unembedding row (norm-scaled), no Jacobian transport.
  - "concept": a mean-subtracted residual concept vector, read at the word's
    token position over 4 templates, per layer.
The read-out side (coefficient from the intermediate's J-lens direction) is
identical in all conditions, so intervention norm is matched.

Reference points: J-lens direction 61.4%, random direction 4.3%.
Writes out/probe_swap_altdirs_results.json.
"""
import json
from pathlib import Path

import torch
import transformers

import jlens
from jlens.hooks import ActivationRecorder

MODEL = "unsloth/gemma-4-E2B-it"
BAND = range(18, 29)
STRENGTH = 2.0
OUT_PATH = Path("out/probe_swap_altdirs_results.json")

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
    band = [l for l in BAND if l in lens.jacobians]

    w_u = hf.lm_head.weight.detach().float().cpu()
    norm_scale = 1.0 + model._final_norm.weight.detach().float().cpu()

    def jlens_dir(token_id: int, layer: int) -> torch.Tensor:
        v = lens.jacobians[layer].T @ (w_u[token_id] * norm_scale)
        return v / v.norm()

    def unembed_dir(token_id: int) -> torch.Tensor:
        v = w_u[token_id] * norm_scale
        return v / v.norm()

    items = json.load(open("data/experiments/probe-swap.json"))["items"]

    # --- concept vectors: residual at the word's final token, 4 templates,
    # mean over templates, minus the grand mean over all words, per layer.
    words = sorted({item["swap_to"] for item in items})
    concept_raw: dict[str, dict[int, torch.Tensor]] = {}
    print(f"computing concept vectors for {len(words)} words...", flush=True)
    with torch.no_grad():
        for w_idx, w in enumerate(words):
            acc = {l: torch.zeros(model.d_model) for l in band}
            for t in TEMPLATES:
                ids = model.encode(t.format(w=w), max_length=32)
                with ActivationRecorder(model.layers, at=band) as rec:
                    model.forward(ids)
                for l in band:
                    acc[l] += rec.activations[l][0, -1].float().cpu()
            concept_raw[w] = {l: acc[l] / len(TEMPLATES) for l in band}
            if (w_idx + 1) % 30 == 0:
                print(f"  concept vectors {w_idx + 1}/{len(words)}", flush=True)
    grand = {
        l: torch.stack([concept_raw[w][l] for w in words]).mean(0) for l in band
    }

    def concept_dir(word: str, layer: int) -> torch.Tensor:
        v = concept_raw[word][layer] - grand[layer]
        return v / v.norm()

    def forward_logits(prompt: str, swaps) -> torch.Tensor:
        input_ids = model.encode(prompt, max_length=256)
        handles = []
        try:
            if swaps:
                def make_hook(a, b):
                    def hook(module, inputs, output):
                        h = output if torch.is_tensor(output) else output[0]
                        coef = (h.float() @ a.to(h.device)).unsqueeze(-1)
                        delta = coef * (STRENGTH * b - a).to(h.device)
                        h = h + delta.to(h.dtype)
                        return h if torch.is_tensor(output) else (h, *output[1:])
                    return hook
                for layer, (a, b) in swaps.items():
                    handles.append(
                        model.layers[layer].register_forward_hook(make_hook(a, b))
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
        base = forward_logits(prompt, None)
        la, lb = (word_logit(base, item[k], tok)
                  for k in ("answer", "swap_answer"))
        if la is None or lb is None or la <= lb:
            continue

        rec = {"name": item["name"]}
        conds = {
            "unembed": {l: (jlens_dir(tid_a, l), unembed_dir(tid_b))
                        for l in band},
            "concept": {l: (jlens_dir(tid_a, l),
                            concept_dir(item["swap_to"], l)) for l in band},
        }
        for cond, swaps in conds.items():
            logits = forward_logits(prompt, swaps)
            sa, sb = (word_logit(logits, item[k], tok)
                      for k in ("answer", "swap_answer"))
            rec[cond] = sa is not None and sb is not None and sb > sa
        rows.append(rec)
        if (idx + 1) % 10 == 0:
            print(f"progress {idx + 1}/{len(items)}", flush=True)

    print(f"\n=== ALT-DIRECTION SWAPS (band L18-28, s={STRENGTH:g}, "
          f"n={len(rows)}; refs: J-lens 61.4%, random 4.3%)", flush=True)
    for cond in ("unembed", "concept"):
        flips = sum(r[cond] for r in rows)
        print(f"  {cond}: pref_flip {flips}/{len(rows)} "
              f"({flips / len(rows):.1%})", flush=True)
    OUT_PATH.write_text(json.dumps(rows, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
