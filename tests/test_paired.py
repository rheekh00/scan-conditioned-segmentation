"""Small CPU tensor identities. No model or scan is loaded."""

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("The tensor checks require PyTorch") from exc

from scanseg.paired import channel_update, paired_loss, scan_affine


class PairedChecks(unittest.TestCase):
    def setUp(self):
        self.target = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]])
        self.pred = torch.stack([self.target, self.target])
        self.mask = torch.ones((1, 3), dtype=torch.bool)

    def score(self):
        return paired_loss(self.pred, self.target, self.mask).item()

    def test_smoothing_must_be_finite_and_positive(self):
        for eps in (0, -1, float("inf"), float("nan")):
            with self.subTest(eps=eps), self.assertRaises(ValueError):
                paired_loss(self.pred, self.target, self.mask, eps=eps)

    def test_identical_views(self):
        self.assertAlmostEqual(self.score(), 0)

    def test_equal_weight_and_symmetry(self):
        self.pred[1] = 1 - self.target
        self.assertAlmostEqual(self.score(), 0.5, places=5)
        self.pred = self.pred.flip(0)
        self.assertAlmostEqual(self.score(), 0.5, places=5)

    def test_invalid_region_ignored(self):
        self.mask[0, 1] = False
        self.pred[:, 0, :, 1] = torch.nan
        self.assertAlmostEqual(self.score(), 0)

    def test_reject_view_specific_annotations(self):
        with self.assertRaises(ValueError):
            paired_loss(self.pred, self.target, self.mask.expand(2, 1, 3))

    def test_missing_support_is_an_error(self):
        self.mask[0] = False
        with self.assertRaises(ValueError):
            self.score()

    def test_shared_across_patches_but_separate_across_scans(self):
        h = torch.ones(2, 3, 2, 4)
        scale = torch.tensor([[1.0, 1.0], [2.0, 3.0]])
        offset = torch.tensor([[0.0, 0.0], [1.0, 2.0]])
        out = scan_affine(h, scale, offset)
        torch.testing.assert_close(out[0], h[0])
        torch.testing.assert_close(out[1, :, 1], torch.full((3, 4), 5.0))
        torch.testing.assert_close(out[:, 0], out[:, 2])

    def test_per_patch_coefficients_rejected(self):
        with self.assertRaises(ValueError):
            scan_affine(torch.ones(2, 3, 4, 5), torch.ones(6, 4), torch.zeros(6, 4))

    def test_zero_gate_recovers_the_affine_case(self):
        h = torch.arange(24.0).reshape(2, 2, 3, 2)
        a = scan_affine(h, torch.ones(2, 3), torch.zeros(2, 3))
        diff = channel_update(h, torch.ones(1, 3), torch.zeros(2, 1), torch.ones(3, 1))
        torch.testing.assert_close(a + diff, a)

    def test_low_rank_update_matches_a_dense_matrix_per_scan(self):
        h = torch.arange(24.0).reshape(2, 2, 3, 2)
        down = torch.tensor([[1.0, 0.0, -1.0], [0.0, 2.0, 1.0]])
        up = torch.tensor([[2.0, 1.0], [0.0, 1.0], [1.0, 3.0]])
        gates = torch.tensor([[1.0, 0.0], [0.0, -1.0]])
        actual = channel_update(h, down, gates, up)
        for i in range(2):
            matrix = up @ torch.diag(gates[i]) @ down
            torch.testing.assert_close(actual[i], matrix @ h[i])


if __name__ == "__main__":
    unittest.main()
