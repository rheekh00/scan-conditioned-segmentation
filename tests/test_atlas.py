"""Offline checks for atlas selection, intensity analysis and the published plot data."""

import csv
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scanseg.atlas import (
    AFFINE,
    PLANE_MM,
    SHAPE,
    Z,
    check_grid,
    compare,
    measure,
    tissue_masks,
    verified_file,
)


class InputChecks(unittest.TestCase):
    def test_grid_includes_orientation_and_physical_location(self):
        check_grid(SHAPE, AFFINE)
        self.assertEqual(Z, 102)
        self.assertEqual(PLANE_MM, 24)
        np.testing.assert_allclose(AFFINE @ (96, 132, Z, 1), (0, 0, 24, 1))
        for axis in (0, 1, 2):
            wrong = AFFINE.copy()
            wrong[axis, axis] = -1
            with self.assertRaises(ValueError):
                check_grid(SHAPE, wrong)
        shifted = AFFINE.copy()
        shifted[2, 3] += 1
        with self.assertRaises(ValueError):
            check_grid(SHAPE, shifted)
        with self.assertRaises(ValueError):
            check_grid(SHAPE[:2], AFFINE)

    @patch("scanseg.atlas.urlopen")
    def test_no_implicit_download_and_no_partial_cache(self, urlopen):
        with TemporaryDirectory() as folder:
            cache = Path(folder)
            with self.assertRaises(FileNotFoundError):
                verified_file(cache, "T1w", download=False)
            urlopen.assert_not_called()
            urlopen.return_value = BytesIO(b"incomplete")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verified_file(cache, "T1w", download=True)
            self.assertEqual(list(cache.iterdir()), [])


class SamplingChecks(unittest.TestCase):
    def test_brain_mask_threshold_and_unselected_locations(self):
        brain = np.array([0, 1, 1, 1])
        gm, wm = tissue_masks(
            brain, np.array([1, 0.8, 0.799, 0.1]), np.array([0, 0.1, 0.1, 0.9])
        )
        np.testing.assert_array_equal(gm, [False, True, False, False])
        np.testing.assert_array_equal(wm, [False, False, False, True])
        row = measure(np.array([5000, 3, -5000, 5]), gm, wm)
        self.assertEqual((row.gray[1], row.white[1]), (3, 5))

    def test_missing_or_invalid_tissue_samples_fail(self):
        brain = np.ones(2)
        for a, b in (
            ([0, 0], [0, 1]),
            ([1, 0], [1, 1]),
            ([1.1, 0], [0, 1]),
            ([np.nan, 0], [0, 1]),
            ([1], [0, 1]),
        ):
            with self.assertRaises(ValueError):
                tissue_masks(brain, np.array(a), np.array(b))

    def test_same_voxels_and_separate_spatial_extents(self):
        # Invented signals reverse in the displayed slice only.
        shape = (2, 2, Z + 1)
        mask = np.zeros(shape)
        mask[0] = 1
        t1 = np.stack([mask[0] * 2, mask[0] * 4])
        t2 = t1.copy()
        t2[:, :, Z] = [[5, 9], [1, 3]]
        _, _, rows = compare(
            {
                "T1w": t1,
                "T2w": t2,
                "desc-brain_mask": np.ones(shape),
                "label-GM_probseg": mask,
                "label-WM_probseg": 1 - mask,
            }
        )
        self.assertEqual(rows["slice", "T1w"].brighter, "white")
        self.assertEqual(rows["slice", "T2w"].brighter, "gray")
        self.assertEqual(rows["volume", "T2w"].brighter, "white")
        np.testing.assert_allclose(rows["slice", "T2w"].gray, [6, 7, 8])

    def test_readme_medians_match_the_released_table(self):
        root = Path(__file__).resolve().parents[1]
        with (root / "results/atlas-contrast.csv").open(encoding="utf-8") as source:
            values = list(csv.DictReader(source))
        self.assertEqual(len(values), 8)
        table = {}
        for r in values:
            key = (r["scope"], r["sequence"], r["tissue"])
            self.assertNotIn(key, table)
            lo, mid, hi = (float(r[k]) for k in ("q25", "median", "q75"))
            self.assertLessEqual(lo, mid)
            self.assertLessEqual(mid, hi)
            table[key] = mid
        readme = (root / "README.md").read_text(encoding="utf-8").replace("**", "")
        for scope in ("slice", "volume"):
            for seq in ("T1w", "T2w"):
                g, w = (table[scope, seq, tissue] for tissue in ("gray", "white"))
                if seq == "T1w":
                    self.assertGreater(w, g)
                else:
                    self.assertGreater(g, w)
                self.assertIn(
                    f"| {scope.title()} | {seq} | {g:,.0f} | {w:,.0f} |", readme
                )
