"""Unit tests verifying numerical stability and rounding parity in affine QAT."""

import unittest
import torch

from src.affine_quant import (
    EPS,
    clip_sweep,
    fit_affine_centered,
    fit_affine_onepass,
    round_codes,
    wmean,
)


class TestAffineNumericalStability(unittest.TestCase):
    def test_onepass_cancellation_reproduces_and_centered_eliminates_it(self):
        """Demonstrates negative/zero variance in one-pass vs guaranteed non-negative in centered."""
        g = torch.Generator().manual_seed(355)
        x = torch.randn(1, 128, generator=g) * 0.02
        x[0, 0] = -3.0
        h = torch.exp(torch.randn(1, 128, generator=g) * 2.5)
        h[0, 0] = 1e-5
        h = h / h.mean(dim=-1, keepdim=True)

        lo, hi = x.amin(dim=-1, keepdim=True), x.amax(dim=-1, keepdim=True)
        q = round_codes((x - lo) / (hi - lo + EPS) * 15.0, 15, mode="rne")

        mq = wmean(q, h)
        vq_onepass = wmean(q * q, h) - mq * mq
        dq = q - mq
        vq_centered = wmean(dq * dq, h)

        self.assertLessEqual(float(vq_onepass), 0.0)
        self.assertGreater(float(vq_centered), 1e-5)

        r_onepass = fit_affine_onepass(q, x, h)
        r_centered = fit_affine_centered(q, x, h)
        r_fp64 = fit_affine_centered(q.double(), x.double(), h.double()).float()

        self.assertGreater(float((r_onepass - r_fp64).abs().max()), 100.0)
        self.assertLess(float((r_centered - r_fp64).abs().max()), 1e-4)

    def test_centered_variance_always_nonnegative(self):
        """Centered estimator never yields negative variance or explosive reconstruction."""
        g = torch.Generator().manual_seed(123)
        for bits in (2, 3, 4):
            qmax = 2**bits - 1
            x = torch.randn(256, 128, generator=g) * 0.02
            x[:, 0] = -5.0
            h = torch.exp(torch.randn(256, 128, generator=g) * 3.0)
            h[:, 0] = 1e-7
            h = h / h.mean(dim=-1, keepdim=True)
            _, r_centered = clip_sweep(x, h, qmax=qmax, centered=True, round_mode="rne")
            _, r_fp64 = clip_sweep(x, h, qmax=qmax, centered=True, round_mode="rne", fp64=True)
            self.assertTrue(torch.isfinite(r_centered).all())
            self.assertLess(float(r_centered.abs().max()), 6.0)
            self.assertLess(float((r_centered - r_fp64).abs().max()), 1e-2)

    def test_constant_codes_return_weighted_mean(self):
        """Constant codes must reconstruct to weighted mean of x, never amplify noise."""
        g = torch.Generator().manual_seed(7)
        x = torch.randn(64, 128, generator=g) * 0.05
        h = torch.exp(torch.randn(64, 128, generator=g) * 3.0)
        h = h / h.mean(dim=-1, keepdim=True)
        q = torch.full((64, 128), 15.0)

        r_centered = fit_affine_centered(q, x, h)
        mx = wmean(x, h)
        self.assertLess(float((r_centered - mx).abs().max()), 1e-6)

    def test_rounding_mismatch_rne_vs_rhu(self):
        """Exact half-integers round differently under RNE (torch.round) vs RHU (floor+0.5)."""
        u = torch.tensor([0.5, 1.5, 2.5, 3.5, 4.5])
        q_rne = round_codes(u, 15, mode="rne")
        q_rhu = round_codes(u, 15, mode="rhu")
        self.assertEqual(q_rne.tolist(), [0.0, 2.0, 2.0, 4.0, 4.0])
        self.assertEqual(q_rhu.tolist(), [1.0, 2.0, 3.0, 4.0, 5.0])

    def test_autograd_stability_centered_vs_onepass(self):
        """Centered affine fit preserves finite, well-conditioned gradients through x."""
        g = torch.Generator().manual_seed(355)
        x0 = torch.randn(1, 128, generator=g) * 0.02
        x0[0, 0] = -3.0
        h = torch.exp(torch.randn(1, 128, generator=g) * 2.5)
        h[0, 0] = 1e-5
        h = h / h.mean(dim=-1, keepdim=True)

        lo, hi = x0.amin(dim=-1, keepdim=True), x0.amax(dim=-1, keepdim=True)
        q = round_codes((x0 - lo) / (hi - lo + EPS) * 15.0, 15, mode="rne")

        x_old = x0.clone().requires_grad_(True)
        fit_affine_onepass(q, x_old, h).pow(2).mean().backward()

        x_new = x0.clone().requires_grad_(True)
        fit_affine_centered(q, x_new, h).pow(2).mean().backward()

        self.assertTrue(torch.isfinite(x_new.grad).all())
        self.assertGreater(float(x_old.grad.abs().max()), 100.0 * float(x_new.grad.abs().max()))


if __name__ == "__main__":
    unittest.main()
