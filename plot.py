"""Render a registered MRI pair, the sampling masks and within-sequence quartiles."""

import argparse
import csv
import io
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from scanseg.atlas import PLANE_MM, Z, compare, load_atlas

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT, DPI = 7.15, 4.20, 320
INK, MUTED = "#19262C", "#465158"
GRAY, WHITE = "#398894", "#E5B25F"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "text.color": INK,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "pdf.fonttype": 42,
}


def table(samples) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["scope", "sequence", "tissue", "q25", "median", "q75"])
    for (scope, sequence), result in samples.items():
        for tissue, values in (("gray", result.gray), ("white", result.white)):
            writer.writerow([scope, sequence, tissue, *(f"{v:.3f}" for v in values)])
    return out.getvalue()


def region(mask):
    """Keep square 1 mm pixels. Pad the brain bounding box by 5 mm."""
    xx, yy = np.nonzero(mask)
    x0, x1 = int(xx.min()) - 5, int(xx.max()) + 6
    y0, y1 = int(yy.min()) - 5, int(yy.max()) + 6
    return slice(x0, x1), slice(y0, y1)


def atlas_figure(grids, gray, white, samples) -> Figure:
    fig = Figure(figsize=(WIDTH, HEIGHT), dpi=DPI, facecolor="white")
    FigureCanvasAgg(fig)

    def label(x, y, text, **kw):
        fig.text(x / WIDTH, y / HEIGHT, text, va="center", **kw)

    def axes(x, y, width, height):
        return fig.add_axes((x / WIDTH, y / HEIGHT, width / WIDTH, height / HEIGHT))

    mask = grids["desc-brain_mask"][:, :, Z].astype(bool)
    tissues = gray[:, :, Z], white[:, :, Z]
    crop = region(mask)
    x_positions = (0.05, 2.43, 4.81)
    width, height = 2.29, 2.48
    for idx, title in enumerate(("T1-weighted", "T2-weighted", "Tissue masks")):
        x = x_positions[idx]
        label(x, 4.04, "abc"[idx], weight="bold", size=10.6)
        label(x + 0.22, 4.04, title, size=10)
        ax = axes(x, 1.39, width, height)
        ax.set_facecolor("black")
        ax.set_xticks([])
        ax.set_yticks([])
        if idx < 2:
            image = grids[("T1w", "T2w")[idx]][:, :, Z]
            lo, hi = np.percentile(image[mask], [0.5, 99.5])
            pixels = np.where(mask, image, lo)
            ax.imshow(
                pixels[crop].T,
                origin="lower",
                cmap="gray",
                vmin=lo,
                vmax=hi,
                interpolation="nearest",
            )
        else:
            # Outside both high-probability tissue sets, show only the brain outline.
            palette = mpl.colors.ListedColormap(["#000000", "#283136", GRAY, WHITE])
            codes = np.select(tissues, (2, 3), default=mask.astype(int))
            ax.imshow(
                codes[crop].T,
                origin="lower",
                cmap=palette,
                vmin=0,
                vmax=3,
                interpolation="nearest",
            )
        # All panels display anatomical left on the left, with anterior at the top.
        ax.set_aspect("equal", adjustable="datalim")
        size_x, size_y = mask[crop].shape
        margin = (size_y * width / height - size_x) / 2
        ax.set_xlim(-0.5 - margin, size_x - 0.5 + margin)
        ax.set_ylim(-0.5, size_y - 0.5)
        if idx == 0:
            ax.text(0.04, 0.95, "L", transform=ax.transAxes, color="white", va="top")
            ax.text(
                0.96,
                0.95,
                "R",
                transform=ax.transAxes,
                color="white",
                va="top",
                ha="right",
            )
            left = 5 - margin
            ax.plot(
                [left, left + 20], [8, 8], color="white", lw=1.15, solid_capstyle="butt"
            )
            ax.text(left, 12, "20 mm", size=7.1, color="white", ha="left")

    for idx, sequence in enumerate(("T1w", "T2w")):
        data = samples["slice", sequence]
        ax = axes(x_positions[idx] + 0.42, 0.74, width - 0.50, 0.52)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_ylim(-0.55, 1.55)
        ax.set_yticks([1, 0], ["GM", "WM"])
        ax.tick_params(axis="y", length=0, pad=3)
        ax.tick_params(axis="x", length=2.4, labelsize=7.7, pad=2.5)
        start = (5, 3)[idx]
        ax.set_xlim(start - 0.4, start + 4.4)
        ax.set_xticks([start, start + 2, start + 4])
        ax.grid(axis="x", color="#D7DCDE", lw=0.45)
        for y, quantiles, color, marker in [
            (1, data.gray, GRAY, "o"),
            (0, data.white, WHITE, "s"),
        ]:
            low, median, high = quantiles / 1000
            ax.plot([low, high], [y, y], lw=2.0, color=INK, solid_capstyle="butt")
            ax.plot(median, y, marker=marker, ms=5.9, color=color, mec=INK, mew=0.65)

    key = axes(x_positions[2], 0.70, width, 0.62)
    key.set_axis_off()
    for y, color, marker, text in (
        (0.70, GRAY, "o", "Gray matter (GM)"),
        (0.29, WHITE, "s", "White matter (WM)"),
    ):
        key.plot(
            [0.057],
            [y],
            color=color,
            marker=marker,
            ms=6.2,
            mec=INK,
            mew=0.65,
            transform=key.transAxes,
        )
        key.text(0.135, y, text, transform=key.transAxes, va="center")
    label(0.05, 0.365, "Median and IQR of template intensity (10³ a.u.)", size=8.4)
    label(4.81, 0.365, f"MNI  z = +{PLANE_MM} mm", size=8.4)
    label(
        0.05,
        0.104,
        "Copyright (C) 1993–2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University.",
        size=5.95,
        color=MUTED,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--download", action="store_true", help="fetch missing TemplateFlow files"
    )
    parser.add_argument("--pdf", type=Path, help="optional print figure")
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify all saved quartiles without writing results",
    )
    args = parser.parse_args()
    if args.check and args.pdf:
        parser.error("--check does not write a PDF")
    grids = load_atlas(args.data, download=args.download)
    gray, white, samples = compare(grids)
    summary = table(samples)
    print(summary, end="")
    for (scope, sequence), result in samples.items():
        print(f"{scope:6}  {sequence}  brighter median = {result.brighter}")

    path = ROOT / "results" / "atlas-contrast.csv"
    if args.check:
        if path.read_text(encoding="utf-8") != summary:
            raise SystemExit("Atlas measurements differ from the released CSV")
        print("All 24 quartiles match the released CSV.")
        return
    path.parent.mkdir(exist_ok=True)
    path.write_text(summary, encoding="utf-8")
    with mpl.rc_context(STYLE):
        fig = atlas_figure(grids, gray, white, samples)
        figure = ROOT / "figures" / "atlas.png"
        figure.parent.mkdir(exist_ok=True)
        fig.savefig(figure, dpi=DPI, metadata={"Software": None})
        if args.pdf:
            args.pdf.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.pdf, dpi=DPI, metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
