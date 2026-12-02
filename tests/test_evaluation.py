from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.config import FEATURES
from src.evaluation import bootstrap_ate, compute_ate, qini_curve, smd_balance_table


class EvaluationTests(unittest.TestCase):
    def test_ate_uses_arm_means(self):
        y = np.array([0, 0, 1, 1, 1, 0], dtype=float)
        treatment = np.array([1, 1, 1, 0, 0, 0])
        self.assertAlmostEqual(compute_ate(y, treatment), -1 / 3)

    def test_qini_curve_has_valid_endpoints(self):
        rng = np.random.default_rng(7)
        treatment = rng.binomial(1, 0.5, 2_000)
        outcome = rng.binomial(1, 0.1 + 0.05 * treatment)
        curve = qini_curve(outcome, treatment, rng.normal(size=2_000))
        self.assertEqual(curve.iloc[0]["fraction_selected"], 0.0)
        self.assertEqual(curve.iloc[-1]["fraction_selected"], 1.0)
        self.assertEqual(curve.iloc[-1]["selected_count"], 2_000)

    def test_smd_is_zero_for_identical_arms(self):
        rng = np.random.default_rng(11)
        x_base = rng.normal(size=(500, 12))
        frame = pd.DataFrame(
            np.vstack([x_base, x_base]), columns=FEATURES
        )
        frame["treatment"] = np.repeat([0, 1], 500)
        balance = smd_balance_table(frame)
        self.assertTrue(np.allclose(balance["smd"], 0.0))

    def test_bootstrap_returns_finite_interval(self):
        rng = np.random.default_rng(13)
        treatment = rng.binomial(1, 0.5, 800)
        outcome = rng.binomial(1, 0.2 + 0.05 * treatment)
        result = bootstrap_ate(outcome, treatment, n_bootstrap=80, seed=5)
        self.assertTrue(np.isfinite(result["estimate"]))
        self.assertLessEqual(result["ci_low"], result["ci_high"])


if __name__ == "__main__":
    unittest.main()
