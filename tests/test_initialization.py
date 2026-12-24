"""Check the first update without setting any head or classifier weights by hand."""

import math
import unittest

import torch

from example import trace


class InitializationTests(unittest.TestCase):
    def test_context_path_after_one_step(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            before, after = trace()
        for row in (before, after):
            self.assertTrue(all(map(math.isfinite, row)))
        _, _, heads, context, bases, swap = before
        self.assertGreater(heads, 0)
        self.assertEqual((context, bases, swap), (0, 0, 0))
        _, _, heads, context, bases, swap = after
        self.assertGreater(min(heads, context, bases, swap), 0)
