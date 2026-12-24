"""Measure the reversal of contrast across a fixed boundary in the geometric phantom."""

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from .phantom import A, B, phantom
from .synthesis import Appearance, render_view


def swap_boundary_levels(recipe: Appearance) -> Appearance:
    """Exchange the class 3 and 5 intensities, preserving all other settings."""
    levels = list(recipe.levels)
    levels[3], levels[5] = levels[5], levels[3]
    return replace(recipe, levels=tuple(levels))


@dataclass(frozen=True)
class View:
    recipe: Appearance
    image: Tensor  # [H,W], displayed intensities before 8-bit quantization
    curve: Tensor  # [W], one complete horizontal scan line
    left_mean: float
    right_mean: float

    @property
    def delta(self) -> float:
        return self.left_mean - self.right_mean


@dataclass(frozen=True)
class Profile:
    labels: Tensor  # [H,W], common to all three views
    z: int
    row: int
    boundary: int  # First column of the right-hand class
    left: slice
    right: slice
    a: View
    a_prime: View
    b: View


def measure_profile() -> Profile:
    """Compare A with a controlled intensity swap (A′) and a broader shift (B).

    The boundary comes from the label map alone. Leave a four-pixel margin
    on each side to avoid the transition softened by the rendering kernel.
    """
    volume = phantom(size=544)
    z, row = len(volume) // 2, 272
    labels = volume[z].clone()
    boundary = 359
    left = slice(boundary - 24, boundary - 4)
    right = slice(boundary + 4, boundary + 24)
    line = labels[row]
    if (
        not (line[left.start : boundary] == 5).all()
        or not (line[boundary : right.stop] == 3).all()
    ):
        raise ValueError(
            "expected a single class 5 to class 3 boundary in the selected strip"
        )

    def read_view(recipe: Appearance) -> View:
        # Render the full volume to keep the seeded noise aligned with the panels.
        values = render_view(volume, recipe)[z]
        image = torch.where(labels == 0, 0.04, values)
        curve = image[row]
        return View(
            recipe, image, curve, curve[left].mean().item(), curve[right].mean().item()
        )

    return Profile(
        labels,
        z,
        row,
        boundary,
        left,
        right,
        a=read_view(A),
        a_prime=read_view(swap_boundary_levels(A)),
        b=read_view(B),
    )


def main() -> None:
    torch.set_num_threads(1)
    p = measure_profile()
    print(f"Geometric phantom  |  z={p.z}  y={p.row}  boundary x={p.boundary}")
    print(
        f"Zero-based columns  |  class 5 [{p.left.start},{p.left.stop})"
        f"  class 3 [{p.right.start},{p.right.stop})"
    )
    print("View   Left mean   Right mean   Left minus right")
    for name, view in (("A", p.a), ("A′", p.a_prime), ("B", p.b)):
        print(
            f"{name:<7}{view.left_mean:.6f}    {view.right_mean:.6f}     {view.delta:+.6f}"
        )
    print("A′ swaps only the intensities of classes 3 and 5 in A.")
    print("B also changes the brightness gradient, blur and noise.")


if __name__ == "__main__":
    main()
