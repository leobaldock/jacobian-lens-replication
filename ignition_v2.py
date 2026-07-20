"""A3/F-ignition, PROPER protocol (supersedes E26's mis-setup): per-pair
threshold-relative embedding blends, shipped data/experiments/ignition.json.

For each (carrier, pair, alpha) the {W} token's embedding is replaced by
alpha*emb(A) + (1-alpha)*emb(B). Readout per layer at the {W} position:
A's reciprocal-rank share 1/rank(A) / (1/rank(A) + 1/rank(B)). Per (pair, layer):
threshold = alpha where share crosses 0.5 (interpolated), transition width =
alpha(share 0.9) - alpha(share 0.1). IGNITION = small width (sharp, sigmoid-like
resolution) in the workspace band vs gradual elsewhere.

Pairs: 12 country pairs (round-robin over countries_12) + 4 France-vs-noncountry
controls from alt_words + 4 idiom + 4 scrambled pairs. 5 carriers per pair,
alpha grid 0..1 step 0.05. Checkpoints per pair (resume-safe).
Writes out/ignition_v2_results.json.
"""
import json
from pathlib import Path

import torch
import transformers

import jlens

MODEL = "unsloth/gemma-4-E2B-it"
ALPHAS = [round(a * 0.05, 2) for a in range(21)]
N_CARRIERS = 5
CKPT = Path("out/ignition_v2_ckpt.json")


def main():
    hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("mps")
    tok = transformers.AutoTokenizer.from_pretrained(MODEL)
    for owner in (hf, getattr(hf, "model", None)):
        for nm in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if owner is not None and getattr(owner, nm, None) is not None:
                setattr(owner, nm, None)
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.from_pretrained("out/gemma4-e2b-it.jlens.pt")
    layers = sorted(lens.jacobians)
    data = json.load(open("data/experiments/ignition.json"))
    emb = hf.get_input_embeddings()

    def stid(w):
        for v in (" " + w, w):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) == 1:
                return e[0]
        return None

    countries = data["countries_12"]
    pairs = [("country", countries[i], countries[(i + 1) % 12]) for i in range(12)]
    pairs += [("altword", "France", w) for w in data["alt_words"][8:12]]
    pairs += [("idiom", a, b) for a, b in data["idiom_pairs"][:4]]
    pairs += [("scrambled", a, b) for a, b in data["scrambled_pairs"][:4]]
    carriers = data["ctx_templates"][:N_CARRIERS]

    PLACE = " Sweden"  # single-token placeholder occupying the {W} slot
    ptid = tok.encode(PLACE, add_special_tokens=False)
    assert len(ptid) == 1, "placeholder must be single-token"
    ptid = ptid[0]

    state = json.loads(CKPT.read_text()) if CKPT.exists() else {}

    for kind, wa, wb in pairs:
        key = f"{kind}:{wa}/{wb}"
        if key in state:
            print(f"  {key}: checkpointed, skip", flush=True)
            continue
        ta, tb = stid(wa), stid(wb)
        if ta is None or tb is None:
            state[key] = {"skipped": True}
            CKPT.write_text(json.dumps(state))
            print(f"  {key}: no single token, skip", flush=True)
            continue
        ea = emb.weight[ta].detach().clone()
        eb = emb.weight[tb].detach().clone()
        # share[layer][alpha] accumulated over carriers
        share = {l: [0.0] * len(ALPHAS) for l in layers}
        for carrier in carriers:
            prompt = carrier.format(W=PLACE.strip())
            ids = model.encode(prompt)
            wpos = (ids[0] == ptid).nonzero(as_tuple=True)[0]
            if len(wpos) != 1:
                continue
            wpos = int(wpos[0])
            for ai, alpha in enumerate(ALPHAS):
                blend = (alpha * ea + (1 - alpha) * eb).to(emb.weight.dtype)

                def hook(m, i, o):
                    o = o.clone()
                    o[0, wpos] = blend
                    return o

                h = emb.register_forward_hook(hook)
                try:
                    ll, _, _ = lens.apply(model, prompt, layers=layers,
                                          positions=[wpos])
                finally:
                    h.remove()
                for l in layers:
                    v = ll[l][0].float()
                    ra = int((v > v[ta]).sum()) + 1
                    rb = int((v > v[tb]).sum()) + 1
                    share[l][ai] += (1 / ra) / ((1 / ra) + (1 / rb)) / len(carriers)
        # per-layer threshold + 10->90 width by linear interpolation
        def x_at(y, xs, ys):
            for i in range(len(ys) - 1):
                lo, hi = ys[i], ys[i + 1]
                if (lo - y) * (hi - y) <= 0 and lo != hi:
                    return xs[i] + (y - lo) / (hi - lo) * (xs[i + 1] - xs[i])
            return None

        rows = {}
        for l in layers:
            ys = share[l]
            th = x_at(0.5, ALPHAS, ys)
            a10, a90 = x_at(0.1, ALPHAS, ys), x_at(0.9, ALPHAS, ys)
            width = round(a90 - a10, 3) if a10 is not None and a90 is not None else None
            rows[str(l)] = {"share": [round(y, 3) for y in ys],
                            "threshold": round(th, 3) if th is not None else None,
                            "width": width}
        state[key] = {"kind": kind, "a": wa, "b": wb, "layers": rows}
        CKPT.write_text(json.dumps(state))
        ws = [r["width"] for r in rows.values() if r["width"] is not None]
        bw = [rows[str(l)]["width"] for l in range(18, 29)
              if str(l) in rows and rows[str(l)]["width"] is not None]
        if ws:
            bmean = sum(bw) / len(bw) if bw else float("nan")
            print(f"  {key}: width min={min(ws):.3f} band-mean={bmean:.3f}", flush=True)
        else:
            print(f"  {key}: no crossings", flush=True)

    # summary: mean width per layer group by pair kind
    print("\n=== IGNITION v2: mean 10->90 width in alpha, by layer group ===", flush=True)
    out = {"pairs": state}
    groups = {"early_L5-12": range(5, 13), "mid_L13-23": range(13, 24),
              "late_L24-33": range(24, 34)}
    for kind in ("country", "altword", "idiom", "scrambled"):
        rows = [v for v in state.values()
                if v.get("kind") == kind and not v.get("skipped")]
        if not rows:
            continue
        line = f"  {kind:<10}"
        summ = {}
        for gname, grange in groups.items():
            ws = [r["layers"][str(l)]["width"] for r in rows for l in grange
                  if str(l) in r["layers"]
                  and r["layers"][str(l)]["width"] is not None]
            summ[gname] = round(sum(ws) / len(ws), 3) if ws else None
            line += f"  {gname}={summ[gname]}"
        out.setdefault("summary", {})[kind] = summ
        print(line, flush=True)
    Path("out/ignition_v2_results.json").write_text(json.dumps(out, indent=1))
    print("RESULTS SAVED", flush=True)


if __name__ == "__main__":
    main()
