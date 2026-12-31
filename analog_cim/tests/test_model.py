"""Textbook checks for the analog CIM model. Run from the topic folder:
    python3 -m unittest discover -s tests"""
import os
import sys
import unittest
from dataclasses import replace
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import (CIMParams, column_mac, chip_mismatch, mac_snr, quantization_snr_theory,  # noqa: E402
                   mismatch_error_var_charge, mismatch_error_var_current, ktc_sigma_counts,
                   analog_column, cim_matmul, energy_per_mac, make_dataset, train_mlp,
                   quantize_mlp, cim_infer, KB)


def rand_bits(rng, S, N, M, p=0.5):
    return (rng.random((S, N)) < p).astype(float), (rng.random((N, M)) < p).astype(float)


class TestColumn(unittest.TestCase):
    def test_exact_when_adc_resolves_every_count(self):
        rng = np.random.default_rng(0)
        x, w = rand_bits(rng, 500, 64, 16)
        p = CIMParams(adc_bits=7, sigma_c=0.0, noise=False)
        est = column_mac(x, w, np.zeros((64, 16)), p, rng)
        np.testing.assert_allclose(est, x @ w, atol=1e-9)

    def test_quantization_snr_delta2_over_12(self):
        for b in (4, 5, 6):
            p = CIMParams(adc_bits=b, sigma_c=0.0, noise=False)
            self.assertAlmostEqual(mac_snr(256, p, seed=3), quantization_snr_theory(256, b), delta=1.0)

    def test_charge_mismatch_variance(self):
        rng = np.random.default_rng(1)
        N, s = 64, 0.05
        x, w = rand_bits(rng, 4000, N, 64)
        p = CIMParams(sigma_c=s, cpar_ratio=0.0, noise=False)
        d = chip_mismatch((N, 64), p, rng)
        err = analog_column(x, w, d, p, rng) - x @ w
        self.assertAlmostEqual((err ** 2).mean() / mismatch_error_var_charge(N, s), 1.0, delta=0.1)

    def test_current_mismatch_variance(self):
        rng = np.random.default_rng(2)
        N, s = 64, 0.1
        x, w = rand_bits(rng, 3000, N, 512)
        p = CIMParams(domain="current", sigma_i=s, alpha=0.0, noise=False)
        d = chip_mismatch((N, 512), p, rng)
        err = analog_column(x, w, d, p, rng) - x @ w
        self.assertAlmostEqual((err ** 2).mean() / mismatch_error_var_current(N, s), 1.0, delta=0.1)

    def test_ktc_noise_in_counts(self):
        rng = np.random.default_rng(3)
        N = 64
        x, w = rand_bits(rng, 3000, N, 32)
        p = CIMParams(sigma_c=0.0, Cu=0.05e-15)        # small cap -> visible noise
        err = analog_column(x, w, np.zeros((N, 32)), p, rng) - x @ w   # before the ADC
        expect = np.sqrt(KB * 300 * N * p.Cu * 1.5) / (p.VDD * p.Cu)
        self.assertAlmostEqual(ktc_sigma_counts(N, p), expect, places=12)
        self.assertAlmostEqual(err.std() / expect, 1.0, delta=0.05)

    def test_inverse_nl_calibration(self):
        rng = np.random.default_rng(4)
        x, w = rand_bits(rng, 200, 64, 8)
        p = CIMParams(domain="current", sigma_i=0.0, alpha=0.3, noise=False, adc_bits=8)
        ideal = x @ w
        unc = column_mac(x, w, np.zeros((64, 8)), p, rng)
        cal = column_mac(x, w, np.zeros((64, 8)), replace(p, cal_nl=True), rng)
        self.assertGreaterEqual(np.abs(unc - ideal).max(), 2.0)
        # only the 1-count ADC rounding, stretched by the inverse, remains
        self.assertLess(np.abs(cal - ideal).max(), 0.5 / (1 - 0.3) + 1e-9)


class TestNetwork(unittest.TestCase):
    def test_bitplane_matmul_exact(self):
        rng = np.random.default_rng(5)
        A = rng.integers(0, 16, (50, 64))
        W = rng.integers(-7, 8, (64, 10))
        y = cim_matmul(A, W, CIMParams(), rng, ideal=True)
        np.testing.assert_allclose(y, A @ W, atol=1e-9)

    def test_ideal_cim_equals_digital_int4(self):
        Xtr, ytr, Xte, yte = make_dataset(n_train=1500, n_test=300)
        m = train_mlp(Xtr, ytr, epochs=5)
        qn = quantize_mlp(m, Xtr)
        Xq = np.clip(np.round(Xte * 15), 0, 15)
        h = np.maximum(Xq @ qn.W1q * (qn.s_w1 / 15) + qn.b1, 0)
        hq = np.clip(np.round(h / qn.s_h), 0, 15)
        pred = (hq @ qn.W2q * (qn.s_w2 * qn.s_h) + qn.b2).argmax(1)
        np.testing.assert_array_equal(cim_infer(qn, Xte, CIMParams(), ideal=True), pred)
        # a CIM with 7-b ADC, no mismatch and no noise is exact for N<=64 rows
        p = CIMParams(adc_bits=7, sigma_c=0.0, noise=False)
        np.testing.assert_array_equal(cim_infer(qn, Xte, p), pred)

    def test_energy_monotonic_in_bits(self):
        e = [energy_per_mac(64, CIMParams(adc_bits=b))[0] for b in range(1, 11)]
        self.assertTrue(np.all(np.diff(e) > 0))

    def test_deterministic(self):
        a = mac_snr(64, CIMParams(), seed=7)
        b = mac_snr(64, CIMParams(), seed=7)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
