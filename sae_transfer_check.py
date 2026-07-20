"""Gate check: do the base-model Gemma-4-E2B SAEs transfer to E2B-it?

Loads decoderesearch/gemma-4-saes at layers 6/17/28, runs our probe-swap
prompts through E2B-it, and measures reconstruction quality (FVU: fraction
of variance unexplained; lower is better, <0.4 is usable) plus mean L0
(active features per token, should be near the SAE's k).

Writes out/sae_transfer_check.json.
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
OUT_PATH = Path("out/sae_transfer_check.json")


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

    saes = {}
    for layer, sae_id in SAE_IDS.items():
        print(f"loading SAE {sae_id}...", flush=True)
        sae = SAE.from_pretrained(SAE_REPO, sae_id, device="cpu")
        sae = sae if not isinstance(sae, tuple) else sae[0]
        saes[layer] = sae.to(torch.float32)
        print(f"  L{layer}: d_in={sae.cfg.d_in} d_sae={sae.cfg.d_sae}",
              flush=True)

    prompts = [i["prompt"].rstrip() for i in
               json.load(open("data/experiments/probe-swap.json"))["items"]][:40]

    stats = {l: {"var_err": 0.0, "var_tot": 0.0, "l0": [], "n": 0}
             for l in SAE_IDS}
    with torch.no_grad():
        for p_idx, prompt in enumerate(prompts):
            ids = model.encode(prompt, max_length=256)
            with ActivationRecorder(model.layers, at=list(SAE_IDS)) as rec:
                model.forward(ids)
            for layer, sae in saes.items():
                acts = rec.activations[layer][0].float().cpu()  # [seq, d]
                acts = acts[8:]  # drop attention-sink-y early positions
                feats = sae.encode(acts)
                recon = sae.decode(feats)
                err = (acts - recon).pow(2).sum(-1)
                tot = (acts - acts.mean(0)).pow(2).sum(-1)
                stats[layer]["var_err"] += err.sum().item()
                stats[layer]["var_tot"] += tot.sum().item()
                stats[layer]["l0"].append(
                    (feats > 0).float().sum(-1).mean().item()
                )
                stats[layer]["n"] += acts.shape[0]
            if (p_idx + 1) % 10 == 0:
                print(f"progress {p_idx + 1}/{len(prompts)}", flush=True)

    out = {}
    print("\n=== SAE TRANSFER CHECK (base-trained SAEs on E2B-it acts):",
          flush=True)
    for layer, s in stats.items():
        fvu = s["var_err"] / s["var_tot"]
        l0 = sum(s["l0"]) / len(s["l0"])
        out[layer] = {"fvu": fvu, "mean_l0": l0, "n_tokens": s["n"]}
        print(f"  L{layer}: FVU {fvu:.3f}  mean L0 {l0:.0f}  "
              f"({s['n']} tokens)", flush=True)
    OUT_PATH.write_text(json.dumps(out, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
