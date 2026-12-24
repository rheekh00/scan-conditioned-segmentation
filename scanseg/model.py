"""An untrained 3D U-Net with one reusable set of channel coefficients per scan."""

from typing import Literal, NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .paired import channel_update, scan_affine

Mode = Literal["none", "common", "affine", "mix"]


class Coefficients(NamedTuple):
    scale: Tensor  # [B,C]
    shift: Tensor  # [B,C]
    gate: Tensor  # [B,R]


class StoredBatchNorm3d(nn.BatchNorm3d):
    """Keep the stored moments fixed even when the parent enters train mode."""

    def forward(self, x: Tensor) -> Tensor:
        return F.batch_norm(
            x,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            training=False,
            eps=self.eps,
        )


class Block(nn.Module):
    """Two spatial filters followed by fixed-statistic BN and channel modulation."""

    def __init__(self, in_channels: int, channels: int, context_dim: int, rank: int):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv3d(in_channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.GELU(),
        )
        self.norm = StoredBatchNorm3d(channels)
        self.head = nn.Linear(context_dim, 2 * channels + rank)
        # A zero gate makes the update zero at initialization. The two bases
        # must start nonzero for the gate to receive a learning signal.
        self.down = nn.Parameter(torch.empty(rank, channels))
        self.up = nn.Parameter(torch.empty(channels, rank))
        nn.init.orthogonal_(self.down)
        nn.init.orthogonal_(self.up)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def coefficients(self, code: Tensor, mode: Mode) -> Coefficients:
        channels, rank = self.up.shape
        gain, shift, gate = self.head(code).split([channels, channels, rank], dim=1)
        if mode == "none":
            gain = torch.zeros_like(gain)
            shift = torch.zeros_like(shift)
        if mode != "mix":
            gate = torch.zeros_like(gate)
        return Coefficients(1 + gain.tanh(), shift, gate.tanh())

    def forward(self, x: Tensor, params: Coefficients) -> tuple[Tensor, Tensor]:
        skip = self.spatial(x)
        h = self.norm(skip)
        # One patch per example. The operations also support stacked patches.
        flat = h.flatten(2).unsqueeze(1)
        adjusted = scan_affine(flat, params.scale, params.shift)
        mixed = channel_update(flat, self.down, params.gate, self.up)
        return (adjusted + mixed).reshape_as(h), skip


def _check_volume(x: Tensor) -> None:
    if x.ndim != 5 or x.shape[1] != 1 or x.shape[0] == 0 or not x.is_floating_point():
        raise ValueError("expected a floating volume [B,1,D,H,W]")
    if min(x.shape[-3:]) < 4:
        raise ValueError("each spatial axis must accommodate two pooling stages")


class ScanUNet(nn.Module):
    """Use forward for whole volumes, or reuse encode_scan across forward_patch calls."""

    def __init__(self, classes: int = 8, mode: Mode = "mix"):
        super().__init__()
        if mode not in ("none", "common", "affine", "mix"):
            raise ValueError("unknown modulation mode")
        if type(classes) is not int or classes < 2:
            raise ValueError("expected at least two output classes")
        self.mode = mode
        self.classes = classes
        self.context = nn.Sequential(
            nn.AvgPool3d(2, ceil_mode=True, count_include_pad=False),
            nn.Conv3d(4, 8, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
        )
        # Concatenation with the pre-normalization skips adds 16 and 8 channels.
        widths = ((1, 8), (8, 16), (16, 32), (32 + 16, 16), (16 + 8, 8))
        self.blocks = nn.ModuleList(
            Block(i, o, context_dim=8, rank=2) for i, o in widths
        )
        self.classifier = nn.Conv3d(8, classes, 1)

    def encode_scan(self, scan: Tensor) -> tuple[Coefficients, ...]:
        """Compute five sets of coefficients on the full grid, before patch extraction."""
        _check_volume(scan)
        if self.mode in ("none", "common"):
            # A constant code leaves only the heads' biases in the common arm.
            code = scan.new_zeros((scan.shape[0], 8))
        else:
            # Replicate the last sample so the forward difference there is zero.
            maps = [scan]
            for axis in (2, 3, 4):
                last = scan.narrow(axis, scan.shape[axis] - 1, 1)
                maps.append(torch.diff(scan, dim=axis, append=last).abs())
            code = self.context(torch.cat(maps, dim=1))
        return tuple(block.coefficients(code, self.mode) for block in self.blocks)

    def forward_patch(self, patch: Tensor, params: tuple[Coefficients, ...]) -> Tensor:
        """Return unnormalized class scores on the patch grid. Preserve scan order."""
        _check_volume(patch)
        if len(params) != len(self.blocks):
            raise ValueError("expected one coefficient set for each block")
        if any(p.scale.shape[0] != patch.shape[0] for p in params):
            raise ValueError("patches and conditioning must have the same batch size")

        e1, e2, bridge, d2, d1 = self.blocks
        x, skip1 = e1(patch, params[0])
        x, skip2 = e2(F.max_pool3d(x, 2), params[1])
        x, _ = bridge(F.max_pool3d(x, 2), params[2])
        for block, skip, coefficients in (
            (d2, skip2, params[3]),
            (d1, skip1, params[4]),
        ):
            # Target the skip shape explicitly to restore odd dimensions.
            x = F.interpolate(
                x, size=skip.shape[-3:], mode="trilinear", align_corners=False
            )
            x, _ = block(torch.cat((x, skip), dim=1), coefficients)
        return self.classifier(x)

    def forward(self, scan: Tensor) -> Tensor:
        return self.forward_patch(scan, self.encode_scan(scan))
