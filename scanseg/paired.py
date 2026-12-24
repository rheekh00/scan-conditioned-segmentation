"""Masked soft Dice and channel transforms for paired 3D inputs."""

from math import isfinite

import torch
from torch import Tensor


def paired_loss(
    probabilities: Tensor, target: Tensor, annotated: Tensor, eps: float = 1e-6
) -> Tensor:
    """Average soft Dice loss over two views, examples and classes.

    Shapes use V=2 views, B examples, C classes and N flattened spatial sites.
    probabilities [V,B,C,N], target [B,C,N] one-hot, annotated [B,N] bool.
    Both views use the same labels and the same annotated spatial region.
    Every class contributes. If both mass terms vanish, smoothing gives zero loss.
    """
    if probabilities.ndim != 4 or probabilities.shape[0] != 2:
        raise ValueError("expected two aligned views")
    _, batch, classes, sites = probabilities.shape
    if target.shape != (batch, classes, sites) or not target.numel():
        raise ValueError("expected one nonempty shared target")
    if annotated.shape != (batch, sites) or annotated.dtype != torch.bool:
        raise ValueError("expected a single shared annotation mask")
    if not annotated.any(dim=-1).all() or not isfinite(eps) or eps <= 0:
        raise ValueError("each example needs annotations and finite positive smoothing")
    keep = annotated[None, :, None, :]
    pred = probabilities.masked_fill(~keep, 0).float()
    truth = target.unsqueeze(0).masked_fill(~keep, 0).float()
    overlap = (pred * truth).sum(-1)
    mass = pred.square().sum(-1) + truth.square().sum(-1)
    return (1 - (2 * overlap + eps) / (mass + eps)).mean()


def scan_affine(features: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
    """Apply one set of channel coefficients to all patches from the same scan.

    features [B,P,C,N] are post-BatchNorm with fixed running moments.
    scale and shift [B,C] contain a scan's already computed coefficients.
    This isolates the affine branch of the conditioning experiment.
    """
    if features.ndim != 4:
        raise ValueError("expected scan, patch, channel and site axes")
    batch, _, channels, _ = features.shape
    if scale.shape != (batch, channels) or shift.shape != scale.shape:
        raise ValueError("expected one scale and shift per scan and channel")
    return features * scale[:, None, :, None] + shift[:, None, :, None]


def channel_update(features: Tensor, down: Tensor, gate: Tensor, up: Tensor) -> Tensor:
    """Optional low-rank term to add to the scan-specific affine output.

    down [R,C] and up [C,R] define a common basis. gate [B,R] selects a
    mixture per scan. No patch or voxel has its own adaptation parameters.
    This algebraic example accepts arbitrary coefficients from the caller.
    """
    if features.ndim != 4 or gate.ndim != 2:
        raise ValueError("expected features [B,P,C,N] and coefficients [B,R]")
    batch, _, channels, _ = features.shape
    rank = gate.shape[1]
    if gate.shape[0] != batch or rank == 0:
        raise ValueError("expected a nonempty coefficient vector for each scan")
    if down.shape != (rank, channels) or up.shape != (channels, rank):
        raise ValueError("channel and rank dimensions must agree")
    basis = torch.einsum("rc,bpcn->bprn", down, features)
    return torch.einsum("cr,bprn->bpcn", up, basis * gate[:, None, :, None])
