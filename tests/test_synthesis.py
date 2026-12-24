"""CPU checks on a small cuboid and a stripe. No model or image files are used."""

import unittest
from dataclasses import replace

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("The tensor checks require PyTorch") from exc

from scanseg.paired import paired_loss
from scanseg.synthesis import Appearance, render_view, synthesize_pair


class SynthesisChecks(unittest.TestCase):
    def setUp(self):
        self.labels = torch.zeros(3, 5, 7, dtype=torch.long)
        self.labels[1:, 1:4, 2:5] = 1
        self.labels[:, 2, 3] = 2

    def test_appearance_perturbations_leave_one_sharp_target(self):
        original = self.labels.clone()
        pair = synthesize_pair(self.labels, classes=4, seeds=(5, 19))
        self.assertEqual(pair.images.shape, (2, 3, 5, 7))
        self.assertTrue(((0 <= pair.images) & (pair.images <= 1)).all())
        self.assertFalse(torch.equal(*pair.images))
        self.assertEqual(pair.target.shape, (1, 4, self.labels.numel()))
        self.assertFalse(pair.target[:, 3].any())  # Class absent from this crop.
        torch.testing.assert_close(pair.target.argmax(1).reshape_as(original), original)
        torch.testing.assert_close(self.labels, original)
        perfect = pair.target.unsqueeze(0).expand(2, -1, -1, -1)
        self.assertEqual(paired_loss(perfect, pair.target, pair.annotated).item(), 0.0)

    def test_seed_follows_the_view_without_touching_global_rng(self):
        before = torch.random.get_rng_state()
        pair = synthesize_pair(self.labels, classes=3, seeds=(5, 19))
        other = synthesize_pair(self.labels, classes=3, seeds=(19, 23))
        self.assertTrue(torch.equal(pair.images[1], other.images[0]))
        replay = render_view(self.labels, pair.appearances[0])
        self.assertTrue(torch.equal(replay, pair.images[0]))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_annotation_mask_only_affects_scoring(self):
        mask = self.labels != 2
        full = synthesize_pair(self.labels, classes=3, seeds=(2, 3))
        part = synthesize_pair(self.labels, classes=3, seeds=(2, 3), annotated=mask)
        torch.testing.assert_close(part.images, full.images)
        pred = part.target.repeat(2, 1, 1, 1)
        pred[:, :, :, ~mask.flatten()] = 0
        self.assertEqual(paired_loss(pred, part.target, part.annotated).item(), 0)
        self.assertGreater(paired_loss(pred, full.target, full.annotated).item(), 0)

    def test_reversing_contrast_does_not_move_boundaries(self):
        a = Appearance(levels=(0.1, 0.5, 0.9))
        b = replace(a, levels=(0.9, 0.5, 0.1))
        total = render_view(self.labels, a) + render_view(self.labels, b)
        torch.testing.assert_close(total, torch.ones_like(total))

    def test_blur_is_centered_only_along_the_requested_axis(self):
        stripe = torch.zeros(1, 5, 3, dtype=torch.long)
        stripe[:, 2, :] = 1
        a = Appearance(levels=(0.0, 1.0), blur=1, blur_axis=1)
        profile = torch.tensor([0.0, 0.25, 0.5, 0.25, 0.0])
        torch.testing.assert_close(
            render_view(stripe, a), profile[None, :, None].expand_as(stripe)
        )
        torch.testing.assert_close(
            render_view(stripe, replace(a, blur_axis=0)), stripe.float()
        )

    def test_bias_changes_brightness_smoothly_around_the_center(self):
        labels = torch.zeros(3, 1, 1, dtype=torch.long)
        a = Appearance(levels=(0.5,), log_bias=(0.3, 0.0, 0.0))
        expected = 0.5 * torch.tensor([-0.2, 0.0, 0.2]).exp()
        torch.testing.assert_close(render_view(labels, a).flatten(), expected)

    def test_reject_ambiguous_labels_and_unusable_masks(self):
        for labels in (self.labels.float(), -self.labels, self.labels[0]):
            with (
                self.subTest(shape=labels.shape, dtype=labels.dtype),
                self.assertRaises(ValueError),
            ):
                synthesize_pair(labels, classes=3, seeds=(1, 2))
        with self.assertRaises(ValueError):
            synthesize_pair(self.labels, classes=2, seeds=(1, 2))
        for mask in (
            self.labels.bool()[None],
            self.labels,
            torch.zeros_like(self.labels).bool(),
        ):
            with self.assertRaises(ValueError):
                synthesize_pair(self.labels, classes=3, seeds=(1, 2), annotated=mask)


if __name__ == "__main__":
    unittest.main()
