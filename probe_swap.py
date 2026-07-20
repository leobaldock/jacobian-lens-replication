"""Probe-swap experiment (data/experiments/probe-swap.json) with lens
coordinate swaps.

For each item: baseline greedy next-token, then swap the bridge entity's lens
direction for the replacement's across a layer band at every prompt position
and grade the new greedy next-token against swap_answer. Runs the workspace
band (L18-28, from the eval layer histogram) and a lower control band (L5-15).

Writes out/probe_swap_results.json.
"""
import json
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
BANDS = {"workspace_L18-28": range(18, 29), "control_L5-15": range(5, 16)}
OUT_PATH = Path("out/probe_swap_results.json")


def single_token_id(word: str, tok) -> int | None:
    for v in (" " + word, word):
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            return enc[0]
    return None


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

    # Effective unembedding rows: fold in the final RMSNorm weight (Gemma
    # convention: y = x_hat * (1 + w)), so the steering direction reflects
    # what actually reaches the lm_head.
    w_u = hf.lm_head.weight.detach().float().cpu()          # [vocab, d]
    norm_w = model._final_norm.weight.detach().float().cpu()  # [d]
    norm_scale = 1.0 + norm_w

    def steer_dir(token_id: int, layer: int) -> torch.Tensor:
        u = w_u[token_id] * norm_scale
        v = lens.jacobians[layer].T @ u
        return v / v.norm()

    def greedy_with_swap(prompt: str, swaps: dict[int, tuple] | None):
        """Greedy next token id; swaps maps layer -> (dir_a, dir_b)."""
        input_ids = model.encode(prompt, max_length=256)
        handles = []
        try:
            if swaps:
                def make_hook(a, b):
                    def hook(module, inputs, output):
                        h = output if torch.is_tensor(output) else output[0]
                        coef = (h.float() @ a.to(h.device)).unsqueeze(-1)
                        delta = coef * (b - a).to(h.device)
                        h = h + delta.to(h.dtype)
                        if torch.is_tensor(output):
                            return h
                        return (h, *output[1:])
                    return hook
                for layer, (a, b) in swaps.items():
                    handles.append(
                        model.layers[layer].register_forward_hook(make_hook(a, b))
                    )
            with torch.no_grad():
                hidden = model.forward(input_ids)
                hidden = hidden if torch.is_tensor(hidden) else hidden[0]
                logits = model.unembed(hidden[:, -1])
            return int(logits[0].argmax().item()), logits[0].float().cpu()
        finally:
            for h in handles:
                h.remove()

    def grade(token_id: int, expected_word: str) -> bool:
        decoded = tok.decode([token_id]).strip().lower()
        return bool(decoded) and expected_word.lower().startswith(decoded)

    items = json.load(open("data/experiments/probe-swap.json"))["items"]
    rows = []
    for idx, item in enumerate(items):
        tid_a = single_token_id(item["intermediate"], tok)
        tid_b = single_token_id(item["swap_to"], tok)
        row = {k: item[k] for k in ("name", "category")}
        if tid_a is None or tid_b is None:
            row["skipped"] = "multi-token intermediate or swap_to"
            rows.append(row)
            continue

        base_tok, _ = greedy_with_swap(item["prompt"], None)
        row["baseline_correct"] = grade(base_tok, item["answer"])
        row["baseline_token"] = tok.decode([base_tok])

        swap_ans_id = single_token_id(item["swap_answer"], tok)
        for band_name, band in BANDS.items():
            swaps = {
                l: (steer_dir(tid_a, l), steer_dir(tid_b, l)) for l in band
            }
            new_tok, logits = greedy_with_swap(item["prompt"], swaps)
            entry = {
                "token": tok.decode([new_tok]),
                "success": grade(new_tok, item["swap_answer"]),
                "changed": new_tok != base_tok,
            }
            if swap_ans_id is not None:
                entry["swap_answer_rank"] = int(
                    (logits > logits[swap_ans_id]).sum().item()
                ) + 1
            row[band_name] = entry
        rows.append(row)
        if (idx + 1) % 10 == 0:
            done = [r for r in rows if "skipped" not in r]
            ws = sum(r["workspace_L18-28"]["success"] for r in done)
            print(f"progress {idx + 1}/{len(items)}: "
                  f"workspace swap success {ws}/{len(done)}", flush=True)

    done = [r for r in rows if "skipped" not in r]
    n = len(done)
    print(f"\n=== SUMMARY ({n} scored, {len(rows) - n} skipped)", flush=True)
    print(f"baseline accuracy: {sum(r['baseline_correct'] for r in done)}/{n}",
          flush=True)
    for band_name in BANDS:
        succ = sum(r[band_name]["success"] for r in done)
        chg = sum(r[band_name]["changed"] for r in done)
        print(f"{band_name}: swap success {succ}/{n} ({succ / n:.1%}), "
              f"output changed {chg}/{n}", flush=True)
    OUT_PATH.write_text(json.dumps(rows, indent=1))
    print(f"RESULTS SAVED to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
