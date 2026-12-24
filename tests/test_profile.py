"""Numerical checks on a shared geometric grid. No learned model is used."""

import unittest
from dataclasses import replace

import torch

from scanseg.phantom import A, B
from scanseg.profile import measure_profile


class ProfileChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.profile = measure_profile()

    def test_one_transition_between_two_equal_width_windows(self):
        p = self.profile
        self.assertEqual((p.z, p.row, p.boundary), (6, 272, 359))
        self.assertEqual(p.labels.shape, (544, 544))
        line = p.labels[p.row]
        self.assertTrue((line[p.left] == 5).all())
        self.assertTrue((line[p.right] == 3).all())
        self.assertEqual((p.left, p.right), (slice(335, 355), slice(363, 383)))
        run = line[p.left.start : p.right.stop]
        self.assertEqual(torch.count_nonzero(run.diff()).item(), 1)
        self.assertEqual(line[p.boundary - 1 : p.boundary + 1].tolist(), [5, 3])

    def test_means_and_signed_difference_match_the_rendered_grid(self):
        p = self.profile
        for view in (p.a, p.a_prime, p.b):
            self.assertEqual(view.image.shape, p.labels.shape)
            torch.testing.assert_close(view.curve, view.image[p.row])
            expected_left = view.image[p.row, p.left].mean().item()
            expected_right = view.image[p.row, p.right].mean().item()
            self.assertAlmostEqual(view.left_mean, expected_left)
            self.assertAlmostEqual(view.right_mean, expected_right)
            self.assertAlmostEqual(view.delta, expected_left - expected_right)

    def test_reported_means_and_contrast_to_three_decimal_places(self):
        for name, view, expected in (
            ("A", self.profile.a, (0.795, 0.368, +0.427)),
            ("A′", self.profile.a_prime, (0.363, 0.808, -0.444)),
            ("B", self.profile.b, (0.312, 0.641, -0.329)),
        ):
            with self.subTest(appearance=name):
                values = (view.left_mean, view.right_mean, view.delta)
                self.assertEqual(tuple(round(v, 3) for v in values), expected)

    def test_only_the_two_class_levels_change_in_the_control(self):
        p = self.profile
        self.assertEqual(p.a.recipe, A)
        self.assertEqual(p.b.recipe, B)
        expected = tuple(A.levels[i] for i in (0, 1, 2, 5, 4, 3, 6, 7))
        self.assertEqual(p.a_prime.recipe, replace(A, levels=expected))
        self.assertTrue((p.a_prime.curve[p.left] < p.a.curve[p.left]).all())
        self.assertTrue((p.a_prime.curve[p.right] > p.a.curve[p.right]).all())

    def test_order_reverses_across_the_same_boundary(self):
        p = self.profile
        self.assertGreater(p.a.delta, 0)
        self.assertLess(p.a_prime.delta, 0)
        self.assertLess(p.b.delta, 0)
