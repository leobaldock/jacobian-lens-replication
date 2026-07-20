#!/usr/bin/env python3
"""Validate and render the repository's reviewer-facing quantitative claims.

This is intentionally an artifact-level validator: it recomputes metrics from
committed result files, checks their coverage against the released evaluation
data, and binds the numbers to exact files with SHA-256 hashes. It does not load
a model or independently rerun inference.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from replication.metrics import summarize_lens_suite, wilson_interval  # noqa: E402

SUMMARY_PATH = ROOT / "results" / "validated_summary.json"
README_PATH = ROOT / "README.md"
BEGIN_MARKER = "<!-- BEGIN VALIDATED RESULTS -->"
END_MARKER = "<!-- END VALIDATED RESULTS -->"
PASS_KS = (1, 10, 100)

SUITES = {
    "lens-eval-association": "Association",
    "lens-eval-multihop": "Multihop",
    "lens-eval-multilingual": "Multilingual",
    "lens-eval-order-ops": "Order of operations",
    "lens-eval-poetry": "Poetry",
    "lens-eval-typo": "Typo correction",
}

STEERING_CONDITIONS = {
    "jlens_full_s2": "J-lens",
    "unembed_full_s2": "Unembedding",
    "concept_full_s2": "Mean-difference concept",
    "random_full_s2": "Random",
}


class ValidationError(ValueError):
    """A saved result does not satisfy its declared evidence contract."""


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, str]:
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": sha256_file(path),
    }


def _unique_by_name(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        name = row.get("name")
        if not isinstance(name, str) or not name:
            raise ValidationError(f"{label}: every row must have a non-empty string name")
        if name in indexed:
            raise ValidationError(f"{label}: duplicate item name {name!r}")
        indexed[name] = row
    return indexed


def _validate_rank(value: Any, *, label: str) -> None:
    if value is None:
        return
    if not isinstance(value, dict) or set(value) != {"rank", "layer"}:
        raise ValidationError(f"{label}: expected null or {{rank, layer}}")
    rank = value["rank"]
    layer = value["layer"]
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValidationError(f"{label}: rank must be a positive integer")
    if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
        raise ValidationError(f"{label}: layer must be a non-negative integer")


def validate_eval_suite(
    source_items: list[dict[str, Any]],
    jacobian_rows: list[dict[str, Any]],
    logit_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check coverage and compute the historical label-weighted diagnostic."""

    source = _unique_by_name(source_items, "evaluation source")
    jacobian = _unique_by_name(jacobian_rows, "J-lens result")
    logit = _unique_by_name(logit_rows, "logit-lens result")
    expected_names = set(source)
    for label, actual in (("J-lens", jacobian), ("logit lens", logit)):
        if set(actual) != expected_names:
            missing = sorted(expected_names - set(actual))
            extra = sorted(set(actual) - expected_names)
            raise ValidationError(
                f"{label}: item coverage mismatch; missing={missing}, extra={extra}"
            )

    expected_intermediates = 0
    exclusions: list[dict[str, str]] = []
    for name, item in source.items():
        words = item.get("intermediates")
        if not isinstance(words, list) or not all(isinstance(word, str) for word in words):
            raise ValidationError(f"{name}: intermediates must be a list of strings")
        if len(words) != len(set(words)):
            raise ValidationError(f"{name}: duplicate intermediate labels are unsupported")
        expected_intermediates += len(words)
        expected = set(words)

        missingness: dict[str, set[str]] = {}
        for label, row in (("J-lens", jacobian[name]), ("logit lens", logit[name])):
            ranks = row.get("ranks")
            if not isinstance(ranks, dict) or set(ranks) != expected:
                raise ValidationError(
                    f"{label}/{name}: intermediate-key coverage does not match source"
                )
            for word, value in ranks.items():
                _validate_rank(value, label=f"{label}/{name}/{word}")
            missingness[label] = {word for word, value in ranks.items() if value is None}

        if missingness["J-lens"] != missingness["logit lens"]:
            raise ValidationError(f"{name}: lens missingness differs between methods")
        exclusions.extend(
            {"item": name, "intermediate": word}
            for word in sorted(missingness["J-lens"])
        )

    jacobian_summary = summarize_lens_suite(
        jacobian_rows,
        expected_intermediates=expected_intermediates,
        ks=PASS_KS,
    )
    logit_summary = summarize_lens_suite(
        logit_rows,
        expected_intermediates=expected_intermediates,
        ks=PASS_KS,
    )
    if (
        jacobian_summary["scored_intermediates"]
        != logit_summary["scored_intermediates"]
    ):
        raise ValidationError("lens denominators differ after missingness validation")

    return {
        "source_items": len(source_items),
        "source_intermediates": expected_intermediates,
        "scored_items": jacobian_summary["scored_items"],
        "scored_intermediates": jacobian_summary["scored_intermediates"],
        "coverage": jacobian_summary["coverage"],
        "excluded_intermediates": exclusions,
        "jacobian_lens": jacobian_summary["pass_at"],
        "logit_lens": logit_summary["pass_at"],
    }


def build_lens_claim(root: Path = ROOT) -> dict[str, Any]:
    jacobian_path = root / "out" / "lens_eval_results.json"
    logit_path = root / "out" / "lens_eval_results_logitlens.json"
    jacobian_all = load_json(jacobian_path)
    logit_all = load_json(logit_path)

    suites = []
    input_paths = [jacobian_path, logit_path]
    for slug, display_name in SUITES.items():
        source_path = root / "data" / "evaluations" / f"{slug}.json"
        source = load_json(source_path)
        input_paths.append(source_path)
        if slug not in jacobian_all or slug not in logit_all:
            raise ValidationError(f"missing saved output for {slug}")
        suite = validate_eval_suite(
            source["items"],
            jacobian_all[slug],
            logit_all[slug],
        )
        suite["id"] = slug
        suite["name"] = display_name
        suites.append(suite)

    if set(jacobian_all) != set(SUITES) or set(logit_all) != set(SUITES):
        raise ValidationError("saved evaluation output contains missing or extra suites")
    if not all(
        suite["jacobian_lens"]["1"]["rate"]
        > suite["logit_lens"]["1"]["rate"]
        for suite in suites
    ):
        raise ValidationError("the declared rank-1 win does not hold on every suite")

    return {
        "id": "released_intermediate_recovery",
        "status": "historical_diagnostic",
        "model": "unsloth/gemma-4-E2B-it",
        "claim": (
            "In the historical label-weighted Gemma-4-E2B artifacts, the "
            "Jacobian lens recovered more scorable target intermediates at "
            "rank 1 than the logit lens on all six released evaluation suites."
        ),
        "validation_scope": (
            "Metrics and coverage recomputed from committed historical artifacts; "
            "model inference and generator provenance were not rerun."
        ),
        "limitations": [
            "Uses Anthropic's released implementation and evaluation data rather than an independent implementation.",
            "Unscoreable labels are excluded from pass@k and reported explicitly.",
            "The saved outputs predate complete generator/model/lens metadata; the current eval_lens.py is a rerun script, not proven provenance for those artifacts.",
            "This validates the rank-1 comparison; the paper's aggregate comparison uses normalized pass@k AUC.",
            "Anthropic's released evaluation README uses an item-level mean; this historical validator flattens scoreable labels and is not the new primary metric.",
            "No tuned-lens baseline was evaluated.",
        ],
        "inputs": [file_record(path) for path in sorted(set(input_paths))],
        "current_rerun_script": file_record(root / "eval_lens.py"),
        "suites": suites,
    }


def build_exploratory_steering_claim(root: Path = ROOT) -> dict[str, Any]:
    source_path = root / "data" / "experiments" / "probe-swap.json"
    result_path = root / "out" / "causal_fixed_results.json"
    script_path = root / "rerun_causal_fixed.py"
    source_items = load_json(source_path)["items"]
    rows = load_json(result_path)
    source = _unique_by_name(source_items, "probe-swap source")
    results = _unique_by_name(rows, "projection intervention result")
    if set(source) != set(results):
        raise ValidationError("projection intervention does not exactly cover source items")

    scored = []
    for name in source:
        row = results[name]
        if row.get("skipped"):
            continue
        if not isinstance(row.get("baseline_prefers_answer"), bool):
            raise ValidationError(f"{name}: missing boolean baseline eligibility")
        for condition in STEERING_CONDITIONS:
            if not isinstance(row.get(condition), bool):
                raise ValidationError(f"{name}: missing boolean {condition}")
        scored.append(row)

    eligible = [row for row in scored if row["baseline_prefers_answer"]]
    conditions = []
    for condition, display_name in STEERING_CONDITIONS.items():
        successes = sum(row[condition] for row in eligible)
        low, high = wilson_interval(successes, len(eligible))
        conditions.append(
            {
                "id": condition,
                "name": display_name,
                "successes": successes,
                "eligible": len(eligible),
                "rate": successes / len(eligible),
                "wilson_95": {"low": low, "high": high},
            }
        )

    return {
        "id": "projection_based_preference_steering",
        "status": "exploratory_extension",
        "model": "unsloth/gemma-4-E2B-it",
        "claim": (
            "In an exploratory projection-based intervention at strength 2, "
            "the J-lens direction changed pairwise answer preference on 61 of "
            "73 baseline-eligible items."
        ),
        "validation_scope": (
            "Coverage, schema, and counts recomputed from committed stored decisions; "
            "model inference and the original grading decisions were not rerun."
        ),
        "limitations": [
            "This is not the paper's lens-coordinate swap intervention.",
            "The metric is pairwise preference, not target top-1 accuracy.",
            "Eligibility is restricted to items where the baseline preferred the source answer.",
            "The intervention strength was selected during exploration rather than preregistered.",
        ],
        "source_items": len(source),
        "scored_items": len(scored),
        "eligible_items": len(eligible),
        "inputs": [
            file_record(source_path),
            file_record(result_path),
            file_record(script_path),
        ],
        "conditions": conditions,
    }


def _validate_paper_style_swap_result(
    *,
    root: Path,
    source: dict[str, dict[str, Any]],
    path: Path,
    expected_normalized: bool,
) -> dict[str, Any]:
    result = load_json(path)
    metadata = result.get("metadata")
    rows = result.get("rows")
    if not isinstance(metadata, dict) or not isinstance(rows, list):
        raise ValidationError(f"{path.name}: malformed paper-style swap artifact")
    indexed = _unique_by_name(rows, path.name)
    if set(indexed) != set(source):
        raise ValidationError(f"{path.name}: source-item coverage mismatch")

    script_path = root / "causal_swap_paper.py"
    data_path = root / "data" / "experiments" / "probe-swap.json"
    expected_metadata = {
        "model_id": "unsloth/gemma-4-E2B-it",
        "model_revision": "4abfca14e6c6bfb5888b80288185b1243fb8d539",
        "tokenizer_revision": "4abfca14e6c6bfb5888b80288185b1243fb8d539",
        "lens_path": "gemma4-e2b-it.jlens.pt",
        "lens_sha256": "72be02eb1358f822dcac07664e18b143c260ee12d9b46557e2d985453b515a26",
        "script_sha256": sha256_file(script_path),
        "data_sha256": sha256_file(data_path),
        "source_item_count": len(source),
        "selected_item_count": len(source),
        "layers": list(range(18, 29)),
        "positions": "all prompt token positions",
        "source_readout_position": "final prompt token",
        "source_readout_threshold": 10,
        "prompt_handling": "exact released strings; trailing whitespace preserved",
        "alpha": 1.0,
        "unit_normalized_vectors": expected_normalized,
    }
    for key, expected in expected_metadata.items():
        if metadata.get(key) != expected:
            raise ValidationError(
                f"{path.name}: metadata {key!r} is stale or unexpected"
            )

    eligible = []
    for name in source:
        row = indexed[name]
        if not isinstance(row.get("eligible"), bool):
            raise ValidationError(f"{path.name}/{name}: missing eligibility")
        if not row["eligible"]:
            if not row.get("ineligible_reasons"):
                raise ValidationError(
                    f"{path.name}/{name}: ineligible item lacks a reason"
                )
            continue
        prompt_hash = hashlib.sha256(source[name]["prompt"].encode("utf-8")).hexdigest()
        if row.get("prompt_sha256") != prompt_hash:
            raise ValidationError(f"{path.name}/{name}: prompt hash mismatch")
        tokens = row.get("tokens")
        if not isinstance(tokens, dict):
            raise ValidationError(f"{path.name}/{name}: missing token metadata")
        for section, fields in (
            ("baseline", ("original_top1", "prefers_original")),
            ("patched", ("target_top1", "prefers_target")),
        ):
            values = row.get(section)
            if not isinstance(values, dict):
                raise ValidationError(f"{path.name}/{name}: missing {section}")
            if not all(isinstance(values.get(field), bool) for field in fields):
                raise ValidationError(
                    f"{path.name}/{name}: malformed boolean {section} fields"
                )
        baseline = row["baseline"]
        patched = row["patched"]
        answer_ids = {
            variant["token_id"] for variant in tokens.get("answer_variants", [])
        }
        target_ids = {
            variant["token_id"]
            for variant in tokens.get("swap_answer_variants", [])
        }
        if not answer_ids or not target_ids:
            raise ValidationError(f"{path.name}/{name}: empty answer token set")
        boolean_contracts = {
            "baseline.original_top1": (
                baseline["original_top1"],
                baseline.get("top1_token_id") in answer_ids,
            ),
            "baseline.target_top1": (
                baseline.get("target_top1"),
                baseline.get("top1_token_id") in target_ids,
            ),
            "baseline.prefers_original": (
                baseline["prefers_original"],
                baseline.get("original_logit") > baseline.get("target_logit"),
            ),
            "patched.original_top1": (
                patched.get("original_top1"),
                patched.get("top1_token_id") in answer_ids,
            ),
            "patched.target_top1": (
                patched["target_top1"],
                patched.get("top1_token_id") in target_ids,
            ),
            "patched.prefers_target": (
                patched["prefers_target"],
                patched.get("target_logit") > patched.get("original_logit"),
            ),
        }
        for label, (stored_value, recomputed_value) in boolean_contracts.items():
            if not isinstance(stored_value, bool) or stored_value != recomputed_value:
                raise ValidationError(
                    f"{path.name}/{name}: stored {label} disagrees with logits/tokens"
                )

        readout = row.get("source_readout")
        selected_source = tokens.get("source")
        if not isinstance(readout, dict) or not isinstance(selected_source, dict):
            raise ValidationError(f"{path.name}/{name}: malformed source readout")
        rank = readout.get("best_rank")
        layer = readout.get("best_layer")
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or rank < 1
            or isinstance(layer, bool)
            or not isinstance(layer, int)
            or layer not in range(18, 29)
            or readout.get("best_token_id") != selected_source.get("token_id")
            or readout.get("appears_in_top_10") != (rank <= 10)
        ):
            raise ValidationError(f"{path.name}/{name}: invalid source readout")
        eligible.append(row)

    primary = [row for row in eligible if row["baseline"]["original_top1"]]
    loaded_primary = [
        row
        for row in primary
        if row["source_readout"]["appears_in_top_10"]
    ]
    secondary = [row for row in eligible if row["baseline"]["prefers_original"]]
    primary_successes = sum(row["patched"]["target_top1"] for row in primary)
    loaded_primary_successes = sum(
        row["patched"]["target_top1"] for row in loaded_primary
    )
    secondary_successes = sum(row["patched"]["prefers_target"] for row in secondary)
    stored = result.get("summary", {})
    expected_summary = {
        "total_items": len(source),
        "eligible_items": len(eligible),
        "baseline_original_top1": len(primary),
        "source_intermediate_top_10": sum(
            row["source_readout"]["appears_in_top_10"] for row in eligible
        ),
        "primary": {
            "successes": primary_successes,
            "total": len(primary),
        },
        "loaded_primary": {
            "successes": loaded_primary_successes,
            "total": len(loaded_primary),
        },
        "secondary": {
            "successes": secondary_successes,
            "total": len(secondary),
        },
    }
    stored_primary = stored.get(
        "primary_target_top1_given_baseline_original_top1", {}
    )
    stored_secondary = stored.get(
        "secondary_target_preference_given_baseline_original_preference", {}
    )
    stored_loaded_primary = stored.get(
        "diagnostic_target_top1_given_baseline_original_top1_and_source_top_10",
        {},
    )
    if (
        stored.get("total_items") != expected_summary["total_items"]
        or stored.get("eligible_items") != expected_summary["eligible_items"]
        or stored.get("baseline_original_top1")
        != expected_summary["baseline_original_top1"]
        or stored.get("source_intermediate_top_10")
        != expected_summary["source_intermediate_top_10"]
        or {
            "successes": stored_primary.get("successes"),
            "total": stored_primary.get("total"),
        }
        != expected_summary["primary"]
        or {
            "successes": stored_loaded_primary.get("successes"),
            "total": stored_loaded_primary.get("total"),
        }
        != expected_summary["loaded_primary"]
        or {
            "successes": stored_secondary.get("successes"),
            "total": stored_secondary.get("total"),
        }
        != expected_summary["secondary"]
    ):
        raise ValidationError(f"{path.name}: stored summary does not match rows")

    return {
        "unit_normalized_vectors": expected_normalized,
        "eligible_items": len(eligible),
        "source_items": len(source),
        "baseline_original_top1_items": len(primary),
        "source_intermediate_top_10_items": expected_summary[
            "source_intermediate_top_10"
        ],
        "target_top1": {
            "successes": primary_successes,
            "total": len(primary),
            "rate": primary_successes / len(primary) if primary else None,
        },
        "loaded_baseline_original_top1_items": len(loaded_primary),
        "loaded_target_top1": {
            "successes": loaded_primary_successes,
            "total": len(loaded_primary),
            "rate": (
                loaded_primary_successes / len(loaded_primary)
                if loaded_primary
                else None
            ),
        },
        "baseline_original_preference_items": len(secondary),
        "target_pairwise_preference": {
            "successes": secondary_successes,
            "total": len(secondary),
            "rate": secondary_successes / len(secondary) if secondary else None,
        },
        "artifact": file_record(path),
    }


def build_paper_style_swap_claim(root: Path = ROOT) -> dict[str, Any]:
    source_path = root / "data" / "experiments" / "probe-swap.json"
    script_path = root / "causal_swap_paper.py"
    source_items = load_json(source_path)["items"]
    source = _unique_by_name(source_items, "probe-swap source")
    unit_path = root / "out" / "causal_paper_swap_results.json"
    raw_path = root / "out" / "causal_paper_swap_raw_results.json"
    unit = _validate_paper_style_swap_result(
        root=root,
        source=source,
        path=unit_path,
        expected_normalized=True,
    )
    raw = _validate_paper_style_swap_result(
        root=root,
        source=source,
        path=raw_path,
        expected_normalized=False,
    )
    unit_metadata = load_json(unit_path)["metadata"]
    raw_metadata = load_json(raw_path)["metadata"]
    if unit_metadata.get("lens_sha256") != raw_metadata.get("lens_sha256"):
        raise ValidationError("paper-style sensitivity runs used different lenses")

    return {
        "id": "paper_style_coordinate_swap",
        "status": "inconclusive_transfer",
        "model": "unsloth/gemma-4-E2B-it",
        "claim": (
            "The alpha=1 coordinate-swap adaptation produced little target "
            "steering in this small-model setup."
        ),
        "validation_scope": (
            "Fresh model inference was run for both effective-unembedding-scale and "
            "unit-normalized vectors; metrics and provenance are revalidated here."
        ),
        "limitations": [
            "The published coordinate-swap formula and top-1 metric are adapted to a different, much smaller open model using Anthropic's released prompts.",
            "Only 38 eligible prompts had the original answer at baseline top-1; this weak baseline makes the transfer result inconclusive.",
            "Layers 18–28 were chosen during earlier exploration from this model's evaluation-layer histogram.",
            "The effective-unembedding vector construction adapts the paper's compact J-lens-vector definition to Gemma's learned RMSNorm scale.",
            "Only single-token candidate forms are eligible.",
            "A low effect in this adaptation does not falsify the result reported on Anthropic's larger models.",
        ],
        "lens_sha256": unit_metadata["lens_sha256"],
        "inputs": [
            file_record(source_path),
            file_record(script_path),
            unit["artifact"],
            raw["artifact"],
        ],
        "variants": [raw, unit],
    }


def build_summary(root: Path = ROOT) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "validation_kind": "artifact_level",
        "note": (
            "This file recomputes metrics and checks coverage from committed "
            "artifacts. It does not constitute a fresh model-inference rerun."
        ),
        "claims": [
            build_lens_claim(root),
            build_paper_style_swap_claim(root),
            build_exploratory_steering_claim(root),
        ],
    }


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def render_markdown(summary: dict[str, Any]) -> str:
    lens = next(
        claim for claim in summary["claims"] if claim["id"] == "released_intermediate_recovery"
    )
    steering = next(
        claim
        for claim in summary["claims"]
        if claim["id"] == "projection_based_preference_steering"
    )
    paper_swap = next(
        claim
        for claim in summary["claims"]
        if claim["id"] == "paper_style_coordinate_swap"
    )

    lines = [
        BEGIN_MARKER,
        "### Validated historical diagnostic: released intermediate recovery",
        "",
        lens["claim"],
        "",
        (
            "**Weighting note.** This table flattens scoreable intermediate labels. "
            "Anthropic's released README specifies an item-level mean; the fresh "
            "protocol will use that definition as primary."
        ),
        "",
        "| Suite | J-lens pass@1 | Logit lens pass@1 | Scored coverage |",
        "|---|---:|---:|---:|",
    ]
    for suite in lens["suites"]:
        jacobian = suite["jacobian_lens"]["1"]
        logit = suite["logit_lens"]["1"]
        coverage = (
            f'{suite["scored_intermediates"]}/{suite["source_intermediates"]}'
        )
        if suite["scored_items"] != suite["source_items"]:
            coverage += f'; {suite["scored_items"]}/{suite["source_items"]} items'
        lines.append(
            f'| {suite["name"]} | {jacobian["hits"]}/{jacobian["total"]} '
            f'({_percent(jacobian["rate"])}) | {logit["hits"]}/{logit["total"]} '
            f'({_percent(logit["rate"])}) | {coverage} |'
        )

    excluded = [
        suite for suite in lens["suites"] if suite["excluded_intermediates"]
    ]
    lines.extend(
        [
            "",
            (
                "**Coverage note.** Unscoreable labels are excluded from both methods: "
                + "; ".join(
                    f'{suite["name"]} excludes '
                    f'{len(suite["excluded_intermediates"])} of '
                    f'{suite["source_intermediates"]}'
                    for suite in excluded
                )
                + "."
            ),
            "",
            (
                "**Provenance note.** These saved inference outputs predate complete "
                "model/lens/generator metadata. Their artifact hashes, schema and "
                "metrics are validated here; fresh inference was not rerun."
            ),
            "",
            "### Corrected causal test: low effect in this adaptation",
            "",
            paper_swap["claim"],
            "",
            "| J-lens vector convention | Target top-1 | Source-loaded target top-1 (diagnostic) | Target pairwise preference |",
            "|---|---:|---:|---:|",
        ]
    )
    for variant in paper_swap["variants"]:
        label = (
            "Unit-normalized sensitivity"
            if variant["unit_normalized_vectors"]
            else "Effective-unembedding scale"
        )
        top1 = variant["target_top1"]
        loaded = variant["loaded_target_top1"]
        pairwise = variant["target_pairwise_preference"]
        lines.append(
            f'| {label} | {top1["successes"]}/{top1["total"]} '
            f'({_percent(top1["rate"])}) | {loaded["successes"]}/'
            f'{loaded["total"]} ({_percent(loaded["rate"])}) | '
            f'{pairwise["successes"]}/'
            f'{pairwise["total"]} ({_percent(pairwise["rate"])}) |'
        )
    lines.extend(
        [
            "",
            (
                "This adapts the published α=1 coordinate-swap formula at every "
                "prompt position over L18–28, a band chosen during earlier "
                "exploration. Exact released prompt strings are preserved. "
                "Thirty-five baseline-correct items also placed the exact swapped "
                "source vector in the J-lens top 10, but none reached target top-1 "
                "after intervention. The weak baseline and much smaller model make "
                "this inconclusive, not a refutation of Anthropic's result."
            ),
            "",
            "### Exploratory result: projection-based steering",
            "",
            (
                "This is an exploratory extension, not a reproduction of the paper's "
                "coordinate-swap intervention. It measures pairwise preference only on "
                f'{steering["eligible_items"]}/{steering["source_items"]} items where '
                "the unmodified model preferred the source answer."
            ),
            "",
            "| Direction at strength 2 | Preference changed to target |",
            "|---|---:|",
        ]
    )
    for condition in steering["conditions"]:
        lines.append(
            f'| {condition["name"]} | {condition["successes"]}/'
            f'{condition["eligible"]} ({_percent(condition["rate"])}) |'
        )
    lines.extend(
        [
            "",
            (
                "_The validator recomputes these metrics from committed artifacts; "
                "it does not itself invoke model inference. The coordinate-swap "
                "artifacts were freshly generated in this review, while the "
                "evaluation and exploratory-steering artifacts were not rerun._"
            ),
            END_MARKER,
        ]
    )
    return "\n".join(lines)


def replace_readme_block(readme: str, block: str) -> str:
    if BEGIN_MARKER not in readme or END_MARKER not in readme:
        raise ValidationError(
            "README is missing the validated-results begin/end markers"
        )
    before, remainder = readme.split(BEGIN_MARKER, 1)
    _, after = remainder.split(END_MARKER, 1)
    return before + block + after


def canonical_json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _diff(expected: str, actual: str, expected_name: str, actual_name: str) -> str:
    return "".join(
        difflib.unified_diff(
            expected.splitlines(keepends=True),
            actual.splitlines(keepends=True),
            fromfile=expected_name,
            tofile=actual_name,
        )
    )


def write_outputs(summary: dict[str, Any]) -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(canonical_json(summary), encoding="utf-8")
    block = render_markdown(summary)
    readme = README_PATH.read_text(encoding="utf-8")
    README_PATH.write_text(replace_readme_block(readme, block), encoding="utf-8")


def check_outputs(summary: dict[str, Any]) -> int:
    expected_json = canonical_json(summary)
    actual_json = (
        SUMMARY_PATH.read_text(encoding="utf-8") if SUMMARY_PATH.exists() else ""
    )
    block = render_markdown(summary)
    readme = README_PATH.read_text(encoding="utf-8")
    expected_readme = replace_readme_block(readme, block)
    failures = []
    if actual_json != expected_json:
        failures.append(
            _diff(actual_json, expected_json, str(SUMMARY_PATH), "fresh computation")
        )
    if readme != expected_readme:
        failures.append(
            _diff(readme, expected_readme, str(README_PATH), "fresh rendering")
        )
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print("Validated summary and README block match committed artifacts.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="refresh committed outputs")
    mode.add_argument("--check", action="store_true", help="fail if outputs have drifted")
    args = parser.parse_args()

    try:
        summary = build_summary()
        if args.write:
            write_outputs(summary)
            print(f"Wrote {SUMMARY_PATH.relative_to(ROOT)} and refreshed README.")
            return 0
        if args.check:
            return check_outputs(summary)
        print(canonical_json(summary), end="")
        return 0
    except (OSError, KeyError, TypeError, ValidationError, json.JSONDecodeError) as error:
        print(f"validation failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
