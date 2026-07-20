from pathlib import Path

import pytest

from scripts.validate_results import (
    ROOT,
    ValidationError,
    build_summary,
    render_markdown,
    validate_eval_suite,
)


def _source(name: str, words: list[str]) -> dict:
    return {"name": name, "intermediates": words}


def _result(name: str, values: dict[str, object]) -> dict:
    return {"name": name, "ranks": values}


def _rank(value: int) -> dict[str, int]:
    return {"rank": value, "layer": 3}


def test_eval_source_coverage_must_be_exact() -> None:
    source = [_source("a", ["x"])]
    jacobian = [_result("a", {"x": _rank(1)})]
    logit = [_result("extra", {"x": _rank(2)})]
    with pytest.raises(ValidationError, match="coverage mismatch"):
        validate_eval_suite(source, jacobian, logit)


def test_lens_missingness_must_match() -> None:
    source = [_source("a", ["x"])]
    jacobian = [_result("a", {"x": None})]
    logit = [_result("a", {"x": _rank(2)})]
    with pytest.raises(ValidationError, match="missingness differs"):
        validate_eval_suite(source, jacobian, logit)


@pytest.mark.parametrize("bad_rank", [0, -1, 1.5, True])
def test_rank_schema_rejects_invalid_rank(bad_rank: object) -> None:
    source = [_source("a", ["x"])]
    jacobian = [_result("a", {"x": {"rank": bad_rank, "layer": 3}})]
    logit = [_result("a", {"x": {"rank": 2, "layer": 3}})]
    with pytest.raises(ValidationError, match="rank must be a positive integer"):
        validate_eval_suite(source, jacobian, logit)


def test_public_artifacts_recompute_expected_claims() -> None:
    summary = build_summary(ROOT)
    claims = {claim["id"]: claim for claim in summary["claims"]}
    lens = claims["released_intermediate_recovery"]
    paper_swap = claims["paper_style_coordinate_swap"]
    steering = claims["projection_based_preference_steering"]

    assert [suite["jacobian_lens"]["1"]["hits"] for suite in lens["suites"]] == [
        22,
        77,
        289,
        97,
        17,
        94,
    ]
    assert [suite["logit_lens"]["1"]["hits"] for suite in lens["suites"]] == [
        0,
        35,
        115,
        23,
        4,
        5,
    ]
    assert paper_swap["variants"][0]["target_top1"] == {
        "successes": 1,
        "total": 38,
        "rate": 1 / 38,
    }
    assert paper_swap["variants"][1]["target_top1"] == {
        "successes": 0,
        "total": 38,
        "rate": 0.0,
    }
    assert [variant["loaded_target_top1"] for variant in paper_swap["variants"]] == [
        {"successes": 0, "total": 35, "rate": 0.0},
        {"successes": 0, "total": 35, "rate": 0.0},
    ]
    assert steering["eligible_items"] == 73
    assert [row["successes"] for row in steering["conditions"]] == [61, 22, 10, 6]


def test_rendered_block_discloses_coverage_and_exploratory_status() -> None:
    block = render_markdown(build_summary(Path(ROOT)))
    assert "94/103; 84/93 items" in block
    assert "104/110" in block
    assert "low effect in this adaptation" in block
    assert "1/38 (2.6%)" in block
    assert "0/35 (0.0%)" in block
    assert "not a reproduction" in block
    assert "61/73 (83.6%)" in block
