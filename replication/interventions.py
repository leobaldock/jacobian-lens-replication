"""Causal interventions used by the reproduction study."""

from __future__ import annotations

import math

import torch


def swap_lens_coordinates(
    hidden: torch.Tensor,
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Swap two lens coordinates while preserving the orthogonal component.

    This implements the coordinate intervention described in Gurnee et al.
    (2026). Given ``V = [source, target]``, it reads ``c = pinv(V) @ h`` and
    applies ``h' = h + alpha * V @ (swap(c) - c)``. At ``alpha=1`` the two
    coordinates are exchanged exactly; at ``alpha=0`` the input is unchanged.

    Args:
        hidden: Residual-stream tensor with shape ``[..., d_model]``.
        source: Source lens vector with shape ``[d_model]``.
        target: Target lens vector with shape ``[d_model]``.
        alpha: Interpolation from the clean activation to the exact swap.

    Returns:
        Patched residual stream with the same shape and dtype as ``hidden``.
    """
    if hidden.ndim < 1 or source.ndim != 1 or target.ndim != 1:
        raise ValueError("hidden must end in d_model and directions must be vectors")
    if hidden.shape[-1] != source.shape[0] or source.shape != target.shape:
        raise ValueError(
            "hidden, source, and target must use the same residual-stream width"
        )
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")

    work = hidden.float()
    basis = torch.stack((source, target), dim=1).to(
        device=work.device, dtype=work.dtype
    )
    source_vector = basis[:, 0]
    target_vector = basis[:, 1]
    source_sq = torch.dot(source_vector, source_vector)
    cross = torch.dot(source_vector, target_vector)
    target_sq = torch.dot(target_vector, target_vector)
    determinant = source_sq * target_sq - cross * cross
    scale = source_sq * target_sq
    if not torch.isfinite(determinant) or determinant <= torch.finfo(work.dtype).eps * scale:
        raise ValueError("source and target directions must be linearly independent")

    # For a full-rank d-by-2 matrix V, V† = (VᵀV)⁻¹Vᵀ. Expanding the
    # two-by-two inverse avoids an SVD/matrix-rank operation, neither of which is
    # consistently implemented by PyTorch's MPS backend.
    pseudoinverse = torch.stack(
        (
            (target_sq * source_vector - cross * target_vector) / determinant,
            (source_sq * target_vector - cross * source_vector) / determinant,
        )
    )
    coordinates = work @ pseudoinverse.T
    coordinate_delta = coordinates.flip(-1) - coordinates
    patched = work + alpha * (coordinate_delta @ basis.T)
    return patched.to(hidden.dtype)
