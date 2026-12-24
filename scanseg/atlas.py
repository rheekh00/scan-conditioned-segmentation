"""Within-sequence tissue contrast in the public ICBM 2009c asymmetric atlas.

This analysis reads registered population templates. It never calls the U-Net.
Source, attribution and terms are recorded in docs/atlas.md.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

TEMPLATE = "tpl-MNI152NLin2009cAsym"
BASE = f"https://templateflow.s3.amazonaws.com/{TEMPLATE}/"
SHAPE = (193, 229, 193)
AFFINE = np.eye(4)
AFFINE[:3, 3] = (-96, -132, -78)
PLANE_MM = 24
Z = PLANE_MM - int(AFFINE[2, 3])
THRESHOLD = 0.8
# SHA-256 values for the five compressed TemplateFlow files, resolution 01.
DIGESTS = {
    "desc-brain_mask": "e40bb1816736504d4c25abc243c1c8503df1d308f64c048318aa4b829e09a7ae",
    "T1w": "0eccb9ade99842f6ccb88dfa7a6c9f5df7cb78637757084ec6372c85146e9b84",
    "T2w": "407cb0ecdebed42b96be985999a1a9da5a0627b8c66d08789f15aab3fb902815",
    "label-GM_probseg": "662b18e83dddc554b19c621d9750af3454b54d4e103df03633eacced3884805a",
    "label-WM_probseg": "b2f80e29f5a1ef55325215d1716ef611f5b1a3cd97b4a49ef4e9564e9564e945",
}


def verified_file(directory: Path, role: str, download: bool) -> Path:
    """Check cached content, or explicitly fetch one fixed public resource."""
    name = f"{TEMPLATE}_res-01_{role}.nii.gz"
    path = directory / name
    expected = DIGESTS[role]
    if path.is_file():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"unexpected checksum for {name}")
        return path
    if not download:
        raise FileNotFoundError(f"missing {name}. Run python plot.py --download")
    directory.mkdir(exist_ok=True, parents=True)
    digest = sha256()
    # A partial download must never masquerade as a valid cached volume.
    with TemporaryDirectory(dir=directory) as folder:
        temporary = Path(folder) / name
        with temporary.open("wb") as out, urlopen(BASE + name, timeout=60) as response:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"unexpected checksum for {name}")
        temporary.replace(path)
    return path


def check_grid(shape, affine) -> None:
    """Require the same 1 mm RAS grid, including origin and orientation."""
    if tuple(shape) != SHAPE or not np.allclose(affine, AFFINE, atol=1e-5, rtol=0):
        raise ValueError("unexpected ICBM 2009c grid")


def load_atlas(directory: Path, *, download: bool = False) -> dict[str, np.ndarray]:
    """Read the public templates with the NIfTI slope and intercept applied."""
    import nibabel as nib

    grids = {}
    for role in DIGESTS:
        image = nib.load(verified_file(directory, role, download))
        check_grid(image.shape, image.affine)
        grid = image.get_fdata(dtype=np.float32)
        if not np.isfinite(grid).all():
            raise ValueError(f"invalid values in {role}")
        grids[role] = grid
    return grids


def tissue_masks(brain, gray, white, *, threshold: float = THRESHOLD):
    """Fix the two sample regions before looking at either intensity image."""
    if brain.shape != gray.shape or brain.shape != white.shape:
        raise ValueError("all masks must share a grid")
    if not 0.5 < threshold <= 1:
        raise ValueError("threshold must be greater than 0.5 and at most 1")
    if not np.all((brain == 0) | (brain == 1)):
        raise ValueError("expected a binary brain mask")
    for prob in (gray, white):
        if not np.all((0 <= prob) & (prob <= 1)):
            raise ValueError("expected probabilities in [0, 1]")
    gm, wm = [(brain == 1) & (prob >= threshold) for prob in (gray, white)]
    if np.any(gm & wm) or not (gm.any() and wm.any()):
        raise ValueError("expected two nonempty, disjoint tissue masks")
    return gm, wm


@dataclass(frozen=True)
class Contrast:
    """Gray and white matter quartiles in the template's intensity units."""

    gray: np.ndarray
    white: np.ndarray

    @property
    def brighter(self) -> str:
        if self.white[1] == self.gray[1]:
            return "tie"
        return "white" if self.white[1] > self.gray[1] else "gray"


def measure(image: np.ndarray, gray: np.ndarray, white: np.ndarray) -> Contrast:
    """Measure before display windowing, on a plane or across the whole grid."""
    if any(m.dtype != bool or m.shape != image.shape for m in (gray, white)):
        raise ValueError("expected boolean masks on the image grid")
    if np.any(gray & white):
        raise ValueError("gray and white matter samples overlap")

    def quartiles(mask):
        values = image[mask]
        if not values.size or not np.isfinite(values).all():
            raise ValueError("each tissue needs a nonempty, finite sample")
        return np.percentile(values, [25, 50, 75], method="linear")

    return Contrast(quartiles(gray), quartiles(white))


def compare(grids):
    """Use one pair of masks for both MR contrasts at each spatial extent."""
    brain = grids["desc-brain_mask"]
    gray, white = tissue_masks(
        brain, grids["label-GM_probseg"], grids["label-WM_probseg"]
    )
    samples = {}
    for scope, depth in (("slice", Z), ("volume", slice(None))):
        gm, wm = gray[:, :, depth], white[:, :, depth]
        for sequence in ("T1w", "T2w"):
            samples[scope, sequence] = measure(grids[sequence][:, :, depth], gm, wm)
    return gray, white, samples
