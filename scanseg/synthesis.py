"""Render two reproducible appearances of a single 3D label map.

All settings are illustrative. The two views represent different appearances
of one label map. They do not simulate a particular scanner or imaging sequence.
"""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class Appearance:
    """A replayable recipe. Zero bias, blur and noise give a plain class lookup."""

    levels: tuple[float, ...]
    log_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)
    blur_axis: int = 0
    blur: float = 0.0
    noise_sd: float = 0.0
    noise_seed: int = 0


@dataclass(frozen=True)
class SyntheticPair:
    images: Tensor  # [2,D,H,W]
    target: Tensor  # [1,C,N] for scanseg.paired.paired_loss
    annotated: Tensor  # [1,N] shared by both views
    appearances: tuple[Appearance, Appearance]


def _draw(classes: int, seed: int) -> Appearance:
    rng = torch.Generator().manual_seed(seed)
    # Draw class intensities independently so their contrast can reverse.
    levels = torch.rand(classes, generator=rng).mul(0.7).add(0.15)
    slopes = torch.rand(3, generator=rng).sub(0.5).mul(0.4)
    return Appearance(
        levels=tuple(levels.tolist()),
        log_bias=tuple(slopes.tolist()),
        blur_axis=int(torch.randint(3, (), generator=rng)),
        blur=float(torch.rand((), generator=rng)),
        noise_sd=float(torch.rand((), generator=rng)) * 0.05,
        noise_seed=int(torch.randint(2**31, (), generator=rng)),
    )


def render_view(labels: Tensor, appearance: Appearance) -> Tensor:
    """Render one float32 volume on the original CPU grid, with intensities in [0, 1]."""
    if labels.device.type != "cpu" or labels.ndim != 3 or not labels.numel():
        raise ValueError("expected a nonempty 3D CPU label map")
    if labels.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64):
        raise ValueError("labels must be integer class indices")
    a = appearance
    if labels.min() < 0 or labels.max() >= len(a.levels):
        raise ValueError("each class needs a defined intensity")
    if len(a.log_bias) != 3 or not all(
        map(isfinite, (*a.levels, *a.log_bias, a.noise_sd))
    ):
        raise ValueError(
            "expected finite intensities, three bias slopes and a noise level"
        )
    if a.blur_axis not in (0, 1, 2) or not 0 <= a.blur <= 1 or a.noise_sd < 0:
        raise ValueError("invalid blur axis, blur fraction or noise deviation")

    # A smooth multiplicative brightness field sampled at voxel centers.
    image = torch.tensor(a.levels, dtype=torch.float32)[labels.long()]
    for axis, (size, slope) in enumerate(zip(labels.shape, a.log_bias)):
        position = (torch.arange(size, dtype=torch.float32) + 0.5) * (2 / size) - 1
        shape = [1, 1, 1]
        shape[axis] = size
        image *= (slope * position).exp().view(shape)

    # Vary through-plane sharpness with a centered kernel and replicated edges.
    # Only intensities are filtered. The target retains sharp class boundaries.
    line = image.movedim(a.blur_axis, 0)
    left = torch.cat((line[:1], line[:-1]))
    right = torch.cat((line[1:], line[-1:]))
    image = torch.lerp(line, (left + right) * 0.5, a.blur * 0.5).movedim(0, a.blur_axis)
    rng = torch.Generator().manual_seed(a.noise_seed)
    noise = torch.randn(labels.shape, generator=rng, dtype=torch.float32)
    return (image + a.noise_sd * noise).clamp(0, 1)


def synthesize_pair(
    labels: Tensor,
    *,
    classes: int,
    seeds: tuple[int, int],
    annotated: Tensor | None = None,
) -> SyntheticPair:
    """Sample two independently replayable views and one shared supervision target.

    Class IDs must be defined even outside the annotated region. The mask selects
    sites for scoring only, so changing it cannot alter either rendered image.
    """
    if type(classes) is not int or classes < 1 or len(seeds) != 2:
        raise ValueError("specify a positive class count and exactly two seeds")
    if annotated is None:
        annotated = torch.ones_like(labels, dtype=torch.bool)
    if (
        annotated.shape != labels.shape
        or annotated.dtype != torch.bool
        or annotated.device != labels.device
        or not annotated.any()
    ):
        raise ValueError(
            "expected a shared boolean mask with at least one annotated site"
        )

    styles = (_draw(classes, seeds[0]), _draw(classes, seeds[1]))
    images = torch.stack([render_view(labels, style) for style in styles])
    target = F.one_hot(labels.long().flatten(), num_classes=classes).T.float()
    return SyntheticPair(images, target[None], annotated.reshape(1, -1).clone(), styles)
