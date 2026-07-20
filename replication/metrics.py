"""Pure result aggregation for committed experiment artifacts."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def summarize_lens_suite(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_intermediates: int,
    ks: Iterable[int] = (1, 10, 100),
) -> dict[str, Any]:
    """Summarize one lens-evaluation suite using historical label weighting.

    Anthropic's released evaluation README defines an item-level mean. This
    helper deliberately flattens scoreable labels to preserve and audit the
    repository's historical diagnostic. The next locked reproduction protocol
    will implement item weighting as the primary metric and retain this result
    only as a sensitivity analysis.
    """
    if expected_intermediates < 0:
        raise ValueError("expected_intermediates must be non-negative")

    ranks: list[int] = []
    scored_items = 0
    for row in rows:
        item_ranks: list[int] = []
        for result in row["ranks"].values():
            if result is None:
                continue
            rank = int(result["rank"])
            if rank < 1:
                raise ValueError(f"rank must be positive, got {rank}")
            item_ranks.append(rank)
        if item_ranks:
            scored_items += 1
            ranks.extend(item_ranks)

    if len(ranks) > expected_intermediates:
        raise ValueError(
            f"scored {len(ranks)} intermediates but expected {expected_intermediates}"
        )
    pass_at = {}
    for k in ks:
        hits = sum(rank <= k for rank in ranks)
        pass_at[str(k)] = {
            "hits": hits,
            "total": len(ranks),
            "rate": hits / len(ranks) if ranks else None,
        }
    return {
        "items": len(rows),
        "scored_items": scored_items,
        "scored_intermediates": len(ranks),
        "expected_intermediates": expected_intermediates,
        "coverage": (
            len(ranks) / expected_intermediates if expected_intermediates else None
        ),
        "pass_at": pass_at,
    }


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return a Wilson score interval for a binomial proportion."""
    if not 0 <= successes <= total:
        raise ValueError("successes must be between zero and total")
    if total == 0:
        raise ValueError("total must be positive")
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half_width = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / total + z * z / (4 * total * total)
        )
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)
