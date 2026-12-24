"""Optional network checks using small procedural tensors and random initialization.

Unlike the renderer and algebra checks, this module exercises forward and
backward passes. It uses no optimizer, training loop, checkpoint or real scan.
"""

import unittest

import torch

from scanseg.model import ScanUNet
from scanseg.objective import paired_objective
from scanseg.synthesis import Appearance, render_view, synthesize_pair


class ModelChecks(unittest.TestCase):
    def setUp(self):
        # Keep this module independent of test order and global RNG state.
        state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, state)
        torch.random.default_generator.manual_seed(17)
        self.scan = torch.rand(2, 1, 7, 9, 11)
        self.model = ScanUNet(classes=3)

    def test_zero_initialized_heads_preserve_the_unmodulated_path(self):
        reference = ScanUNet(classes=3, mode="none")
        reference.load_state_dict(self.model.state_dict())
        with torch.no_grad():
            expected = reference(self.scan)
            self.assertEqual(expected.shape, (2, 3, 7, 9, 11))
            torch.testing.assert_close(self.model(self.scan), expected)

    @torch.no_grad()
    def test_context_outside_an_identical_patch_can_shift_its_logits(self):
        labels = torch.zeros(8, 8, 8, dtype=torch.long)
        labels[..., 4:] = 1
        scans = torch.stack(
            [render_view(labels, Appearance((0.5, level))) for level in (0.2, 0.8)]
        ).unsqueeze(1)
        patches = scans[..., :4]
        torch.testing.assert_close(patches[0], patches[1])

        # Route the intensity through one context channel and one output class.
        conv = self.model.context[1]
        conv.weight.zero_()
        conv.bias.zero_()
        conv.weight[0, 0, 1, 1, 1] = 1
        self.model.classifier.weight.zero_()
        self.model.classifier.weight[0, 0] = 1

        def logits_for(mode):
            self.model.mode = mode
            return self.model.forward_patch(patches, self.model.encode_scan(scans))

        baseline = logits_for("none")
        torch.testing.assert_close(baseline[0], baseline[1])
        for mode in ("common", "affine", "mix"):
            with self.subTest(mode=mode, stage="initial"):
                torch.testing.assert_close(logits_for(mode), baseline)

        # A nonzero bias distinguishes a shared shift from no shift at all.
        block = self.model.blocks[-1]
        shift = block.norm.num_features
        block.head.bias[shift] = 0.25
        block.head.weight[shift, 0] = 1
        # Each half contributes equally to the whole-volume mean.
        left, low, high = torch.nn.functional.gelu(torch.tensor([0.5, 0.2, 0.8]))
        context = torch.stack([left + low, left + high]) / 2
        for mode in ("none", "common", "affine", "mix"):
            with self.subTest(mode=mode, stage="fixed weights"):
                expected = torch.zeros_like(baseline)
                if mode != "none":
                    expected[:, 0] = 0.25
                if mode in ("affine", "mix"):
                    expected[:, 0] += context[:, None, None, None]
                logits = logits_for(mode)
                torch.testing.assert_close(logits - baseline, expected)
                change = 0.2573 if mode in ("affine", "mix") else 0.0
                delta = logits[1, 0] - logits[0, 0]
                self.assertAlmostEqual(delta.mean().item(), change, places=4)

    def test_stored_statistics_are_fixed_while_affine_is_trainable(self):
        self.model.train()
        buffers = {k: v.clone() for k, v in self.model.named_buffers()}
        labels = torch.zeros(6, 8, 10, dtype=torch.long)
        labels[1:5, 1:6, 2:7] = 1
        labels[2:4, 3:5, 3:6] = 2
        pair = synthesize_pair(labels, classes=3, seeds=(7, 23))
        loss = paired_objective(self.model, pair)
        self.assertTrue(0 <= loss.item() <= 1)
        loss.backward()
        for name, tensor in self.model.named_buffers():
            self.assertTrue(torch.equal(buffers[name], tensor))
        for block in self.model.blocks:
            for param in (block.norm.weight, block.norm.bias, block.head.weight):
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())

    def test_cached_coefficients_are_reused_across_patches(self):
        # Activate a nonzero gate so this test cannot pass merely by identity.
        with torch.no_grad():
            for block in self.model.blocks:
                block.head.weight.fill_(0.1)
            params = self.model.encode_scan(self.scan)
            calls = []
            hook = self.model.context.register_forward_hook(lambda *_: calls.append(1))
            try:
                for start in (0, 2):
                    patch = self.scan[..., start : start + 8]
                    result = self.model.forward_patch(patch, params)
                    self.assertEqual(result.shape, (2, 3, 7, 9, 8))
                self.assertEqual(calls, [])
                torch.testing.assert_close(
                    self.model.forward_patch(self.scan, params), self.model(self.scan)
                )
                self.assertEqual(calls, [1])
            finally:
                hook.remove()

    @torch.no_grad()
    def test_the_same_patch_responds_to_the_supplied_coefficients(self):
        params = self.model.encode_scan(self.scan)
        patch = self.scan[..., :8]
        shift = torch.ones_like(params[-1].shift)
        shifted = (*params[:-1], params[-1]._replace(shift=shift))
        difference = self.model.forward_patch(
            patch, shifted
        ) - self.model.forward_patch(patch, params)
        expected = self.model.classifier.weight[:, :, 0, 0, 0].sum(1)
        self.assertGreater(expected.abs().max().item(), 0.0)
        torch.testing.assert_close(
            difference, expected[None, :, None, None, None].expand_as(difference)
        )

    @torch.no_grad()
    def test_a_gate_adds_only_the_low_rank_term_to_a_block(self):
        block = self.model.blocks[0]
        base = self.model.encode_scan(self.scan)[0]
        gate = torch.tensor([[0.45, -0.25], [-0.1, 0.5]])
        plain, skip = block(self.scan, base)
        mixed, same_skip = block(self.scan, base._replace(gate=gate))
        torch.testing.assert_close(skip, same_skip)
        matrix = block.up @ torch.diag_embed(gate) @ block.down
        delta = torch.bmm(matrix, plain.flatten(2)).reshape_as(plain)
        self.assertGreater(delta.abs().max().item(), 0.0)
        torch.testing.assert_close(mixed - plain, delta)

    def test_common_transform_is_scan_independent_and_affine_has_no_mixing(self):
        with torch.no_grad():
            for mode in ("common", "affine"):
                net = ScanUNet(classes=3, mode=mode)
                for block in net.blocks:
                    block.head.weight.fill_(0.1)
                    block.head.bias.fill_(0.3)
                for params in net.encode_scan(self.scan):
                    self.assertFalse(params.gate.any())
                    if mode == "common":
                        torch.testing.assert_close(params.scale[0], params.scale[1])

    def test_reject_mismatched_batch_and_too_small_patch(self):
        params = self.model.encode_scan(self.scan)
        with self.assertRaises(ValueError):
            self.model.forward_patch(self.scan[:1], params)
        with self.assertRaises(ValueError):
            self.model.forward_patch(self.scan[..., :3], params)
