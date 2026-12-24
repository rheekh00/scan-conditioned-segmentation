"""Regenerate the README vector art from architecture.tex with pdfLaTeX and PyMuPDF."""

import argparse
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

import pymupdf

HERE = Path(__file__).resolve().parent
PAGES = {
    "architecture": [
        "Scan encoder and patch-based 3D U-Net",
        "The encoder computes an eight-dimensional code once per CT or MRI volume. "
        "Five linear heads condition the same five blocks for every patch. The blocks "
        "output 8, 16, 32, 16 and 8 channels. Both skip connections branch before "
        "BatchNorm and join the decoder by concatenation after trilinear upsampling.",
    ],
    "conditioning": [
        "Inside a conditioned block",
        "The encoder takes its skip after two convolutions with GELU and before "
        "BatchNorm with fixed running statistics. The mix mode adds a scan-specific "
        "affine transform and a gated rank-two update of the same normalized features.",
    ],
}


def vector(page, title, description):
    """Keep math glyphs as paths so browser font availability cannot change the layout."""
    svg = page.get_svg_image(text_as_path=True)
    width = 1200
    height = round(page.rect.height * width / page.rect.width, 2)
    header, content = svg.split(">", 1)
    header = re.sub(
        r' width="[^"]+" height="[^"]+"', f' width="{width}" height="{height}"', header
    )
    return (
        f'{header} role="img" aria-labelledby="title desc">\n'
        f'<title id="title">{escape(title)}</title>\n'
        f'<desc id="desc">{escape(description)}</desc>\n'
        '<rect width="100%" height="100%" fill="white"/>\n' + content.lstrip()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pdf", type=Path, help="Also save both diagrams as a two-page PDF."
    )
    args = parser.parse_args()
    with TemporaryDirectory() as output:
        subprocess.run(
            [
                "pdflatex",
                "-no-shell-escape",
                "-halt-on-error",
                "-interaction=nonstopmode",
                f"-output-directory={output}",
                "architecture.tex",
            ],
            cwd=HERE,
            check=True,
        )
        source = Path(output) / "architecture.pdf"
        with pymupdf.open(source) as pdf:
            if len(pdf) != len(PAGES):
                raise ValueError("expected one page per diagram")
            for page, (name, labels) in zip(pdf, PAGES.items()):
                (HERE / f"{name}.svg").write_text(
                    vector(page, *labels), encoding="utf-8"
                )
        if args.pdf:
            args.pdf.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, args.pdf)


if __name__ == "__main__":
    main()
