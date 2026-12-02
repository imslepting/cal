"""Unit tests for Step 3 equal-weight vs. MLE stacking variants."""

from __future__ import annotations

import unittest

import numpy as np

from src.step3_stack_mle import _stack_chunk_channel_numba


class TestStep3EqualWeightVsMLE(unittest.TestCase):
    def test_equal_weight_vs_mle_heterogeneous_noise(self) -> None:
        """Verify MLE achieves lower background variance than equal-weight stacking when frames have different noise/flux."""
        rng = np.random.default_rng(42)
        n_frames, h, w = 16, 64, 64

        # 12 clean frames (sigma=20, scale=1.0) + 4 noisy/attenuated frames (sigma=80, scale=2.0 -> eff_sigma=160)
        sigmas_raw = np.array([20.0] * 12 + [80.0] * 4, dtype=np.float32)
        scales = np.array([1.0] * 12 + [2.0] * 4, dtype=np.float32)
        bg_meds = np.array([1000.0] * 12 + [600.0] * 4, dtype=np.float32)
        ref_med = 1000.0

        chunk = np.empty((n_frames, h, w), dtype=np.float32)
        for i in range(n_frames):
            chunk[i] = bg_meds[i] + rng.normal(0.0, sigmas_raw[i], size=(h, w)).astype(np.float32)

        eff_sigmas = sigmas_raw * scales
        inv_vars = 1.0 / (eff_sigmas**2)
        mle_weights = (inv_vars / np.sum(inv_vars)).astype(np.float32)

        out_raw_mean, out_med, out_mean, out_mean_c, out_mle_nc, out_mle_c, clipped = (
            _stack_chunk_channel_numba(chunk, bg_meds, ref_med, scales, mle_weights, 3.0, 3.0)
        )

        # 1. Direct raw equal-weight mean has shifted pedestal: (12*1000 + 4*600)/16 = 900.0
        self.assertAlmostEqual(float(np.mean(out_raw_mean)), 900.0, delta=5.0)
        # 2. Normalized variants align to ref_med = 1000.0
        for arr in (out_med, out_mean, out_mean_c, out_mle_nc, out_mle_c):
            self.assertAlmostEqual(float(np.mean(arr)), ref_med, delta=5.0)

        # 3. MLE (no clip) strictly beats normalized equal-weight mean (no clip) in RMS noise
        std_eq_nc = float(np.std(out_mean))
        std_mle_nc = float(np.std(out_mle_nc))
        self.assertLess(std_mle_nc, std_eq_nc * 0.85)

        # 4. MLE + 3-sigma clipping also strictly beats Equal-Weight + 3-sigma clipping
        std_eq_c = float(np.std(out_mean_c))
        std_mle_c = float(np.std(out_mle_c))
        self.assertLess(std_mle_c, std_eq_c * 0.85)
        self.assertGreaterEqual(clipped, 0)

    def test_equal_weight_and_mle_outlier_clipping(self) -> None:
        """Verify 3-sigma clipping removes transient outliers in both equal-weight and MLE, while unclipped means retain them."""
        rng = np.random.default_rng(7)
        n_frames, h, w = 16, 16, 16
        bg_meds = np.full(n_frames, 500.0, dtype=np.float32)
        scales = np.ones(n_frames, dtype=np.float32)
        weights = np.full(n_frames, 1.0 / n_frames, dtype=np.float32)

        chunk = 500.0 + rng.normal(0.0, 5.0, size=(n_frames, h, w)).astype(np.float32)
        # Inject a bright satellite/cosmic-ray spike at (8, 8) in frame 0
        chunk[0, 8, 8] = 5000.0

        out_raw_mean, out_med, out_mean, out_mean_c, out_mle_nc, out_mle_c, clipped = (
            _stack_chunk_channel_numba(chunk, bg_meds, 500.0, scales, weights, 3.0, 3.0)
        )

        # Unclipped means are pulled up by (5000 - 500) / 16 = +281.25 ADU
        self.assertGreater(float(out_raw_mean[8, 8]), 750.0)
        self.assertGreater(float(out_mean[8, 8]), 750.0)
        self.assertGreater(float(out_mle_nc[8, 8]), 750.0)

        # Clipped variants & median reject the spike and stay near 500 ADU
        self.assertLess(abs(float(out_med[8, 8]) - 500.0), 15.0)
        self.assertLess(abs(float(out_mean_c[8, 8]) - 500.0), 15.0)
        self.assertLess(abs(float(out_mle_c[8, 8]) - 500.0), 15.0)
        self.assertGreaterEqual(clipped, 1)

    def test_border_zero_padding_ignored(self) -> None:
        """Verify exact 0.0 border pixels from warpAffine are ignored in all equal-weight and MLE variants."""
        n_frames, h, w = 8, 4, 4
        bg_meds = np.full(n_frames, 100.0, dtype=np.float32)
        scales = np.ones(n_frames, dtype=np.float32)
        weights = np.full(n_frames, 1.0 / n_frames, dtype=np.float32)

        chunk = np.full((n_frames, h, w), 100.0, dtype=np.float32)
        chunk[:4, 0, 0] = 0.0
        chunk[:, 0, 1] = 0.0

        out_raw_mean, out_med, out_mean, out_mean_c, out_mle_nc, out_mle_c, _ = (
            _stack_chunk_channel_numba(chunk, bg_meds, 100.0, scales, weights, 3.0, 3.0)
        )

        for arr in (out_raw_mean, out_med, out_mean, out_mean_c, out_mle_nc, out_mle_c):
            self.assertAlmostEqual(float(arr[0, 0]), 100.0, places=4)
            self.assertEqual(float(arr[0, 1]), 0.0)


if __name__ == "__main__":
    unittest.main()
