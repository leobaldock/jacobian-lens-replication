import torch

from replication.interventions import swap_lens_coordinates


def test_exact_swap_exchanges_orthonormal_coordinates() -> None:
    hidden = torch.tensor([[[2.0, 3.0, 5.0]]])
    source = torch.tensor([1.0, 0.0, 0.0])
    target = torch.tensor([0.0, 1.0, 0.0])

    patched = swap_lens_coordinates(hidden, source, target)

    torch.testing.assert_close(patched, torch.tensor([[[3.0, 2.0, 5.0]]]))


def test_exact_swap_preserves_component_outside_nonorthogonal_span() -> None:
    source = torch.tensor([1.0, 0.0, 0.0])
    target = torch.tensor([1.0, 1.0, 0.0])
    hidden = torch.tensor([[[4.0, 2.0, 7.0]]])
    basis = torch.stack((source, target), dim=1)
    before = hidden.float() @ torch.linalg.pinv(basis).T

    patched = swap_lens_coordinates(hidden, source, target)
    after = patched.float() @ torch.linalg.pinv(basis).T

    torch.testing.assert_close(after, before.flip(-1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(patched[..., 2], hidden[..., 2])


def test_alpha_zero_is_identity() -> None:
    hidden = torch.tensor([[[2.0, 3.0]]])
    source = torch.tensor([1.0, 0.0])
    target = torch.tensor([0.0, 1.0])

    patched = swap_lens_coordinates(hidden, source, target, alpha=0.0)

    torch.testing.assert_close(patched, hidden)
