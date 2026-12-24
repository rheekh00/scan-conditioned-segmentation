"""Render the procedural example with no training or network execution."""

import argparse
from pathlib import Path

import torch

from .phantom import render_panels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs"), help="PNG directory"
    )
    parser.add_argument(
        "--size", type=int, default=384, help="width and height in pixels"
    )
    args = parser.parse_args()
    if args.size < 16:
        parser.error("--size must be at least 16")
    torch.set_num_threads(1)
    render_panels(args.output, size=args.size)
    print(f"Rendered labels.png, view-a.png and view-b.png in {args.output}")


if __name__ == "__main__":
    main()
