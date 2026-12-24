"""Construct a geometric volume, then display its middle plane in two contrasts."""

from pathlib import Path
from struct import pack
from zlib import compress, crc32

import torch
from torch import cos, sin

from .synthesis import Appearance, render_view

A = Appearance(
    (0, 0.95, 0.60, 0.34, 0.14, 0.75, 0.46, 0.24),
    (0.0, 0.03, 0.19),
    2,
    0.78,
    0.038,
    137,
)
B = Appearance(
    (0, 0.12, 0.40, 0.68, 0.95, 0.32, 0.60, 0.80),
    (0.0, -0.13, -0.16),
    1,
    0.96,
    0.055,
    29,
)
PALETTE = [
    [10, 10, 10],
    [198, 198, 190],
    [133, 156, 158],
    [80, 103, 123],
    [194, 184, 208],
    [229, 193, 135],
    [162, 185, 140],
    [191, 138, 120],
]


def _slice(size: int, scale: float) -> torch.Tensor:
    """A symmetric outline, wavy boundaries, crescents and ovals."""
    axis = torch.linspace(-1, 1, size) / scale
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    u = (x + 0.005 * sin(12 * y)).abs()
    r = torch.hypot(u * (1.125 - 0.033 * y), y)
    theta = torch.atan2(y, u)
    edge = 0.938 - 0.018 * cos(4 * theta) + 0.007 * sin(9 * theta) - 0.018 * y
    inside = r < edge
    labels = torch.zeros_like(x, dtype=torch.long)
    labels[inside] = 1
    labels[r < edge - 0.042] = 0
    inner = (r < edge - 0.078) & (u > 0.014 + 0.05 * y.abs() ** 4)
    labels[inner] = 2
    # Use a warped angle to create the branching grooves.
    bend = 0.028 * sin(14 * y + 2 * sin(13 * x)) + 0.015 * sin(20 * y)
    t = torch.atan2(y + 0.04 * sin(13 * u), u - 0.36 + bend)
    d = torch.hypot((u - 0.36 + bend) / 0.31, (y + 0.025 * sin(17 * x)) / 0.655)
    ac = (
        1
        + 0.048 * sin(12 * t + 0.5)
        + 0.065 * sin(22 * t + 1.6 * cos(7 * t))
        + 0.042 * sin(45 * t)
    )
    labels[inner & (d < ac)] = 3
    folds = sin(
        28 * t + 3 * d + 1.8 * sin(15 * u + 5 * y) + 0.68 * sin(42 * u - 12 * y)
    )
    labels[inner & (d > 1.02) & (folds > 0.72) & (u > 0.09)] = 0
    slit = (u - 0.095 - 0.76 * (y + 0.045) ** 2).abs() < 0.032 + 0.019 * cos(17 * y)
    labels[inner & slit & (y > -0.34) & (y < 0.44)] = 4
    for i, (cx, cy, rx, ry, slant) in enumerate(
        [
            (0.27, -0.05, 0.056, 0.164, 0.06),
            (0.18, 0.123, 0.036, 0.081, -0.12),
            (0.267, 0.44, 0.06, 0.10, -0.49),
        ]
    ):
        labels[
            inner & (((u - cx + slant * (y - cy)) / rx) ** 2 + ((y - cy) / ry) ** 2 < 1)
        ] = 5 + i
    return labels


def png(path, pixels):
    """Encode grayscale or RGB samples without any ancillary metadata."""

    def chunk(tag, data):
        return pack(">I", len(data)) + tag + data + pack(">I", crc32(tag + data))

    h, w = pixels.shape[:2]
    info = pack(">IIBBBBB", w, h, 8, 2 if pixels.ndim == 3 else 0, 0, 0, 0)
    rows = b"".join(b"\0" + bytes(row.flatten().tolist()) for row in pixels)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", info)
        + chunk(b"IDAT", compress(rows, 9))
        + chunk(b"IEND", b"")
    )


def phantom(size: int = 384, depth: int = 13) -> torch.Tensor:
    """Extrude a mathematical stencil with elliptical taper along the depth axis."""
    if size < 16 or depth < 4:
        raise ValueError("choose size >= 16 and depth >= 4")
    z = torch.linspace(-0.95, 0.95, depth)
    scales = (1.0 - z.square()).sqrt()
    return torch.stack([_slice(size, float(scale)) for scale in scales])


def render_panels(output: Path, *, size: int = 384) -> None:
    """Export the central slice. Use fixed recipes to show a contrast reversal."""
    labels = phantom(size)
    z = len(labels) // 2
    output.mkdir(parents=True, exist_ok=True)
    palette = torch.tensor(PALETTE, dtype=torch.uint8)
    png(output / "labels.png", palette[labels[z]])
    for name, recipe in (("a", A), ("b", B)):
        image = render_view(labels, recipe)[z]
        # A display-only matte keeps the outside of the stencil dark.
        display = torch.where(labels[z] == 0, 0.04, image)
        png(output / f"view-{name}.png", (display * 255).round().byte())
