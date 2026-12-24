"""Check the generated geometry and exported PNG headers without a network."""

import unittest
from pathlib import Path
from struct import unpack
from tempfile import TemporaryDirectory

import torch

from scanseg.phantom import phantom, render_panels


class PhantomChecks(unittest.TestCase):
    def test_labels_change_with_depth_and_stay_symmetric_about_middle_plane(self):
        labels = phantom(size=48, depth=7)
        self.assertEqual(labels.shape, (7, 48, 48))
        self.assertEqual(labels.dtype, torch.long)
        self.assertTrue(torch.equal(labels[0], labels[-1]))
        self.assertGreater(labels[3].count_nonzero(), labels[0].count_nonzero())
        self.assertEqual(labels.unique().tolist(), list(range(8)))

    def test_panel_format_and_reproducibility(self):
        with TemporaryDirectory(dir=Path.cwd()) as folder:
            output = Path(folder)
            render_panels(output, size=32)
            first = {p.name: p.read_bytes() for p in output.iterdir()}
            self.assertEqual(set(first), {"labels.png", "view-a.png", "view-b.png"})
            self.assertNotEqual(first["view-a.png"], first["view-b.png"])
            render_panels(output, size=32)
            for name, data in first.items():
                self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
                self.assertEqual(unpack(">II", data[16:24]), (32, 32))
                self.assertEqual(data[25], 2 if name == "labels.png" else 0)
                self.assertEqual((output / name).read_bytes(), data)
