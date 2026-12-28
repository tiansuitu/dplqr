import math
import unittest

import numpy as np
from scipy.special import ndtr

from dgp import conditional_scale, generate_responses, generate_shared, nonlinear_truth, seeds_for
from run_simulation import DEFAULTS


class TestCase6(unittest.TestCase):
    def test_copula_inputs_t3_split_and_shapes(self):
        for n in (1000, 2000):
            seeds = seeds_for(91, n, 0)
            data = generate_shared(n, seeds, DEFAULTS)
            self.assertEqual(len(set(seeds.values())), 5)
            self.assertTrue(set(seeds.values()).isdisjoint(seeds_for(91, n, 1).values()))
            order = np.random.default_rng(seeds["split"]).permutation(n)
            np.testing.assert_array_equal(data["train_idx"], order[:4 * n // 5])
            np.testing.assert_array_equal(data["validation_idx"], order[4 * n // 5:])
            np.testing.assert_array_equal(data["theta_true"], [1.0, -1.0])
            for prefix, size in (("", n), ("test_", 5000)):
                x, z = data[prefix + "X"], data[prefix + "Z"]
                self.assertEqual(x.shape, (size, 2))
                self.assertEqual(z.shape, (size, 8))
                np.testing.assert_array_equal(data[prefix + "obs_id"], np.arange(size))
                # Independently reconstruct the Gaussian copula from standard normals.
                normals = np.random.default_rng(seeds[prefix + "covariates"]).standard_normal((size, 10))
                r = (np.eye(10) + np.ones((10, 10))) / 2
                g = normals @ np.linalg.cholesky(r).T
                np.testing.assert_allclose(z, 2 * ndtr(g[:, :8]), atol=1e-14)
                np.testing.assert_array_equal(x[:, 0], g[:, 8] > 0)
                np.testing.assert_allclose(x[:, 1], 2 * ndtr(g[:, 9]), atol=1e-14)
                t = np.random.default_rng(seeds[prefix + "errors"]).standard_t(3, size)
                np.testing.assert_array_equal(data[prefix + "T"], t)
                np.testing.assert_allclose(data[prefix + "linear_true"], x[:, 0] - x[:, 1])
                np.testing.assert_allclose(data[prefix + "median_true"],
                                           x[:, 0] - x[:, 1] + nonlinear_truth(z))

    def test_truth_and_scale_formulas(self):
        x = np.array([[0, 1.3], [1, 0.8]])
        z = np.array([[0.8, 1.9, 0.6, 0.1, 1.2, 0.3, 1.3, 0.6],
                      [1.5, 1.0, 0.3, 1.3, 1.8, 1.9, 0.2, 1.6]])
        for i, (a, b, c, d, e, f, g, h) in enumerate(z):
            truth = 0.61 * (
                math.exp(a * (1 + b - math.pi * c * d) / 2) * (e + 0.2)
                + e * (d - 0.3) / (1 + abs(2 * d - 1))
                + 2 * math.sin(e) * abs(e * f - 0.6) + math.log(f + g * h)
            )
            self.assertAlmostEqual(nonlinear_truth(z)[i], truth)
            phi = (1 + math.erf((sum(z[i]) / 8 - 1) / math.sqrt(2))) / 2
            for spec, divisor in (("original", 10), ("strong", 2)):
                self.assertAlmostEqual(conditional_scale(x, z, spec)[i], sum(x[i]) / divisor + phi)
        with self.assertRaises(ValueError):
            conditional_scale(x, z, "unknown")

    def test_pairing_and_responses(self):
        shared = generate_shared(1000, seeds_for(91, 1000, 2), DEFAULTS)
        original = {key: value.copy() for key, value in shared.items()}
        for spec in ("strong", "original"):
            responses = generate_responses(shared, spec)
            for key in original:
                np.testing.assert_array_equal(shared[key], original[key])
            for prefix in ("", "test_"):
                scale = responses[prefix + "sigma"]
                self.assertTrue(np.all(scale > 0))
                np.testing.assert_allclose(scale, conditional_scale(
                    original[prefix + "X"], original[prefix + "Z"], spec))
                error = scale * original[prefix + "T"]
                np.testing.assert_allclose(responses[prefix + "error"], error)
                np.testing.assert_allclose(responses[prefix + "Y"], original[prefix + "median_true"] + error)
