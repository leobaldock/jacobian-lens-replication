"""Jacobian-lens coordinate-swap adaptation on the probe-swap dataset.

This is a bounded transfer test on a much smaller open model. It adapts the
published intervention formula in Gurnee et al. (2026):

    V = [v_source, v_target]
    c = pinv(V) h
    h_patched = h + V (swap(c) - c)

The alpha=1 swap is applied at every prompt position across the Gemma-4-E2B band
chosen during earlier exploration, layers 18--28 inclusive. The primary
metric is strict target top-1 accuracy on the subset for which the unpatched
model's top-1 token is an accepted single-token form of the original answer.
Pairwise answer preference is reported as a secondary metric.

Model loading and inference happen only under :func:`main`.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import transformers

import jlens
from replication.interventions import swap_lens_coordinates
from replication.metrics import wilson_interval

REPO_ROOT = Path(__file__).resolve().parent
PAPER_URL = "https://transformer-circuits.pub/2026/workspace/index.html"

DEFAULT_MODEL_ID = "unsloth/gemma-4-E2B-it"
DEFAULT_MODEL_REVISION = "4abfca14e6c6bfb5888b80288185b1243fb8d539"
DEFAULT_LENS_PATH = "out/gemma4-e2b-it.jlens.pt"
DEFAULT_DATA_PATH = "data/experiments/probe-swap.json"
DEFAULT_OUTPUT_PATH = "out/causal_paper_swap_results.json"
DEFAULT_LAYER_START = 18
DEFAULT_LAYER_END = 28
ALPHA = 1.0


def _repo_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    """Return a portable repository-relative path or external filename."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return path.name


def _auto_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _model_dtype(device: str) -> torch.dtype:
    configured = os.environ.get("MODEL_DTYPE")
    if configured:
        try:
            return getattr(torch, configured)
        except AttributeError as exc:
            raise ValueError(
                f"MODEL_DTYPE={configured!r} is not a torch dtype name"
            ) from exc
    return torch.float32 if device == "cpu" else torch.bfloat16


def _environment_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean flag, got {value!r}")


def _token_variants(word: str, tokenizer: Any) -> list[dict[str, Any]]:
    """Return every accepted one-token surface form, leading-space first."""
    variants: list[dict[str, Any]] = []
    seen: set[int] = set()
    for surface in (" " + word, word):
        encoded = tokenizer.encode(surface, add_special_tokens=False)
        if len(encoded) == 1 and int(encoded[0]) not in seen:
            token_id = int(encoded[0])
            seen.add(token_id)
            variants.append(
                {
                    "surface": surface,
                    "token_id": token_id,
                    "decoded": tokenizer.decode([token_id]),
                }
            )
    return variants


def _max_candidate_logit(
    logits: torch.Tensor, variants: list[dict[str, Any]]
) -> float:
    return max(float(logits[variant["token_id"]].item()) for variant in variants)


def _strip_unused_towers(hf_model: Any) -> None:
    """Drop multimodal towers that are unused by this text-only experiment."""
    for owner in (hf_model, getattr(hf_model, "model", None)):
        if owner is None:
            continue
        for name in ("vision_tower", "audio_tower", "multi_modal_projector"):
            if getattr(owner, name, None) is not None:
                setattr(owner, name, None)


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [row for row in rows if row["eligible"]]
    primary = [row for row in eligible if row["baseline"]["original_top1"]]
    loaded_primary = [
        row
        for row in primary
        if row["source_readout"]["appears_in_top_10"]
    ]
    pairwise = [row for row in eligible if row["baseline"]["prefers_original"]]

    primary_successes = sum(row["patched"]["target_top1"] for row in primary)
    loaded_primary_successes = sum(
        row["patched"]["target_top1"] for row in loaded_primary
    )
    pairwise_successes = sum(row["patched"]["prefers_target"] for row in pairwise)
    ineligible_reasons = Counter(
        reason
        for row in rows
        if not row["eligible"]
        for reason in row["ineligible_reasons"]
    )

    def metric(successes: int, total: int) -> dict[str, Any]:
        interval = wilson_interval(successes, total) if total else None
        return {
            "successes": successes,
            "total": total,
            "rate": successes / total if total else None,
            "wilson_95": list(interval) if interval else None,
        }

    return {
        "total_items": len(rows),
        "eligible_items": len(eligible),
        "coverage": len(eligible) / len(rows) if rows else None,
        "ineligible_items": len(rows) - len(eligible),
        "ineligible_reasons": dict(sorted(ineligible_reasons.items())),
        "baseline_original_top1": sum(
            row["baseline"]["original_top1"] for row in eligible
        ),
        "source_intermediate_top_10": sum(
            row["source_readout"]["appears_in_top_10"] for row in eligible
        ),
        "primary_target_top1_given_baseline_original_top1": metric(
            primary_successes, len(primary)
        ),
        "diagnostic_target_top1_given_baseline_original_top1_and_source_top_10": (
            metric(loaded_primary_successes, len(loaded_primary))
        ),
        "secondary_target_preference_given_baseline_original_preference": metric(
            pairwise_successes, len(pairwise)
        ),
    }


def main() -> None:
    model_id = os.environ.get("MODEL_ID", DEFAULT_MODEL_ID)
    model_revision = os.environ.get("MODEL_REVISION", DEFAULT_MODEL_REVISION)
    lens_path = _repo_path(os.environ.get("LENS_PATH", DEFAULT_LENS_PATH))
    data_path = _repo_path(os.environ.get("DATA_PATH", DEFAULT_DATA_PATH))
    output_path = _repo_path(os.environ.get("OUTPUT_PATH", DEFAULT_OUTPUT_PATH))
    layer_start = int(os.environ.get("LAYER_START", DEFAULT_LAYER_START))
    layer_end = int(os.environ.get("LAYER_END", DEFAULT_LAYER_END))
    max_items = int(os.environ.get("MAX_ITEMS", "0"))
    layers = list(range(layer_start, layer_end + 1))
    device = os.environ.get("DEVICE", _auto_device())
    dtype = _model_dtype(device)
    normalize_vectors = _environment_flag("NORMALIZE_VECTORS", True)

    if layer_start > layer_end:
        raise ValueError("LAYER_START must be less than or equal to LAYER_END")
    if not lens_path.is_file():
        raise FileNotFoundError(f"lens not found: {lens_path}")
    if not data_path.is_file():
        raise FileNotFoundError(f"probe-swap data not found: {data_path}")

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_id,
        revision=model_revision,
    )
    hf_model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=model_revision,
        dtype=dtype,
    ).to(device)
    hf_model.eval()
    _strip_unused_towers(hf_model)

    model = jlens.from_hf(hf_model, tokenizer)
    lens = jlens.JacobianLens.from_pretrained(str(lens_path))
    missing_layers = sorted(set(layers) - set(lens.source_layers))
    if missing_layers:
        raise ValueError(
            f"requested layers {missing_layers} are absent from lens; "
            f"available layers are {lens.source_layers}"
        )
    if layer_end >= model.n_layers:
        raise ValueError(
            f"LAYER_END={layer_end} is outside a {model.n_layers}-layer model"
        )

    unembedding = hf_model.lm_head.weight.detach().float().cpu()
    final_norm_weight = model._final_norm.weight.detach().float().cpu()
    # Gemma RMSNorm uses (1 + weight). Folding this learned scale into the
    # unembedding row gives the local token direction in final-residual space.
    norm_scale = 1.0 + final_norm_weight

    def lens_direction(token_id: int, layer: int) -> torch.Tensor:
        direction = lens.jacobians[layer].T @ (
            unembedding[token_id] * norm_scale
        )
        norm = direction.norm()
        if not torch.isfinite(norm) or float(norm.item()) == 0.0:
            raise ValueError(
                f"invalid lens direction for token {token_id} at layer {layer}"
            )
        return direction / norm if normalize_vectors else direction

    def forward_logits(
        prompt: str,
        directions: dict[int, tuple[torch.Tensor, torch.Tensor]] | None,
    ) -> torch.Tensor:
        input_ids = model.encode(prompt, max_length=256)
        handles: list[Any] = []
        try:
            if directions:

                def make_hook(
                    source: torch.Tensor, target: torch.Tensor
                ):
                    def hook(
                        module: Any, inputs: tuple[Any, ...], output: Any
                    ) -> Any:
                        del module, inputs
                        hidden = output if torch.is_tensor(output) else output[0]
                        patched = swap_lens_coordinates(
                            hidden, source, target, alpha=ALPHA
                        )
                        if torch.is_tensor(output):
                            return patched
                        return (patched, *output[1:])

                    return hook

                for layer, (source, target) in directions.items():
                    handles.append(
                        model.layers[layer].register_forward_hook(
                            make_hook(source, target)
                        )
                    )
            with torch.inference_mode():
                return hf_model(input_ids).logits[0, -1].float().cpu()
        finally:
            for handle in handles:
                handle.remove()

    source_items = json.loads(data_path.read_text())["items"]
    items = source_items[:max_items] if max_items > 0 else source_items
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        source_variants = _token_variants(item["intermediate"], tokenizer)
        target_variants = _token_variants(item["swap_to"], tokenizer)
        answer_variants = _token_variants(item["answer"], tokenizer)
        swap_answer_variants = _token_variants(item["swap_answer"], tokenizer)

        missing = []
        for label, variants in (
            ("intermediate", source_variants),
            ("swap_to", target_variants),
            ("answer", answer_variants),
            ("swap_answer", swap_answer_variants),
        ):
            if not variants:
                missing.append(f"{label}_has_no_single_token_form")

        row: dict[str, Any] = {
            "name": item["name"],
            "category": item.get("category"),
            "eligible": not missing,
            "ineligible_reasons": missing,
        }
        if missing:
            rows.append(row)
            continue

        source = source_variants[0]
        target = target_variants[0]
        row["tokens"] = {
            "source": source,
            "target": target,
            "source_variants": source_variants,
            "target_variants": target_variants,
            "answer_variants": answer_variants,
            "swap_answer_variants": swap_answer_variants,
        }

        prompt = item["prompt"]
        row["prompt_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        lens_logits, _, _ = lens.apply(
            model,
            prompt,
            layers=layers,
            positions=[-1],
            use_jacobian=True,
        )
        best_source_rank = None
        best_source_layer = None
        for layer in layers:
            logits = lens_logits[layer][0].float()
            token_id = source["token_id"]
            rank = int((logits > logits[token_id]).sum().item()) + 1
            if best_source_rank is None or rank < best_source_rank:
                best_source_rank = rank
                best_source_layer = layer
        row["source_readout"] = {
            "position": "final prompt token",
            "best_rank": best_source_rank,
            "best_layer": best_source_layer,
            "best_token_id": source["token_id"],
            "appears_in_top_10": (
                best_source_rank is not None and best_source_rank <= 10
            ),
        }

        baseline_logits = forward_logits(prompt, None)
        baseline_top1_id = int(baseline_logits.argmax().item())
        answer_ids = {variant["token_id"] for variant in answer_variants}
        swap_answer_ids = {
            variant["token_id"] for variant in swap_answer_variants
        }
        baseline_answer_logit = _max_candidate_logit(
            baseline_logits, answer_variants
        )
        baseline_target_logit = _max_candidate_logit(
            baseline_logits, swap_answer_variants
        )
        row["baseline"] = {
            "top1_token_id": baseline_top1_id,
            "top1_decoded": tokenizer.decode([baseline_top1_id]),
            "original_top1": baseline_top1_id in answer_ids,
            "target_top1": baseline_top1_id in swap_answer_ids,
            "original_logit": baseline_answer_logit,
            "target_logit": baseline_target_logit,
            "original_minus_target_logit": (
                baseline_answer_logit - baseline_target_logit
            ),
            "prefers_original": baseline_answer_logit > baseline_target_logit,
        }

        directions = {
            layer: (
                lens_direction(source["token_id"], layer),
                lens_direction(target["token_id"], layer),
            )
            for layer in layers
        }
        patched_logits = forward_logits(prompt, directions)
        patched_top1_id = int(patched_logits.argmax().item())
        patched_answer_logit = _max_candidate_logit(
            patched_logits, answer_variants
        )
        patched_target_logit = _max_candidate_logit(
            patched_logits, swap_answer_variants
        )
        row["patched"] = {
            "top1_token_id": patched_top1_id,
            "top1_decoded": tokenizer.decode([patched_top1_id]),
            "original_top1": patched_top1_id in answer_ids,
            "target_top1": patched_top1_id in swap_answer_ids,
            "original_logit": patched_answer_logit,
            "target_logit": patched_target_logit,
            "target_minus_original_logit": (
                patched_target_logit - patched_answer_logit
            ),
            "prefers_target": patched_target_logit > patched_answer_logit,
        }
        rows.append(row)

        if (index + 1) % 10 == 0:
            eligible_so_far = sum(row["eligible"] for row in rows)
            print(
                f"progress {index + 1}/{len(items)} "
                f"({eligible_so_far} eligible)",
                flush=True,
            )

    summary = _summarize(rows)
    result = {
        "schema_version": 1,
        "status": (
            "Published coordinate-swap formula and strict next-token grading "
            "adapted to Anthropic's released two-hop prompts on a much smaller "
            "open model; not an exact method reproduction."
        ),
        "metadata": {
            "paper_url": PAPER_URL,
            "model_id": model_id,
            "model_revision": model_revision,
            "tokenizer_revision": model_revision,
            "device": device,
            "model_dtype": str(dtype),
            "lens_path": _display_path(lens_path),
            "lens_sha256": _sha256(lens_path),
            "lens_n_prompts": lens.n_prompts,
            "lens_d_model": lens.d_model,
            "data_path": _display_path(data_path),
            "data_sha256": _sha256(data_path),
            "source_item_count": len(source_items),
            "selected_item_count": len(items),
            "script_sha256": _sha256(Path(__file__).resolve()),
            "layers": layers,
            "positions": "all prompt token positions",
            "source_readout_position": "final prompt token",
            "source_readout_threshold": 10,
            "prompt_handling": "exact released strings; trailing whitespace preserved",
            "alpha": ALPHA,
            "unit_normalized_vectors": normalize_vectors,
            "intervention": (
                "V=[v_source,v_target]; c=pinv(V)h; "
                "h'=h+V(swap(c)-c)"
            ),
            "primary_metric": (
                "target answer is strict top-1 after patch, restricted to "
                "items whose baseline strict top-1 is the original answer"
            ),
            "source_loading_diagnostic": (
                "primary metric stratified by whether the source intermediate "
                "appears in the top-10 J-lens readout at the final prompt token"
            ),
            "secondary_metric": (
                "target answer logit exceeds original answer logit after "
                "patch, restricted to items with the reverse baseline ordering"
            ),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
        },
        "summary": summary,
        "rows": rows,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    primary = summary["primary_target_top1_given_baseline_original_top1"]
    secondary = summary[
        "secondary_target_preference_given_baseline_original_preference"
    ]
    loaded_primary = summary[
        "diagnostic_target_top1_given_baseline_original_top1_and_source_top_10"
    ]
    primary_rate = (
        f"{primary['rate']:.1%}" if primary["rate"] is not None else "n/a"
    )
    secondary_rate = (
        f"{secondary['rate']:.1%}" if secondary["rate"] is not None else "n/a"
    )
    loaded_primary_rate = (
        f"{loaded_primary['rate']:.1%}"
        if loaded_primary["rate"] is not None
        else "n/a"
    )
    print(
        "\n=== PAPER-STYLE COORDINATE SWAP ===\n"
        f"eligible: {summary['eligible_items']}/{summary['total_items']}\n"
        f"primary target top-1: {primary['successes']}/{primary['total']} "
        f"({primary_rate})\n"
        f"source-loaded primary: {loaded_primary['successes']}/"
        f"{loaded_primary['total']} ({loaded_primary_rate})\n"
        f"secondary target preference: {secondary['successes']}/"
        f"{secondary['total']} ({secondary_rate})\n"
        f"saved: {output_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
