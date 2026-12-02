from __future__ import annotations

import unittest

import numpy as np

from src.data import generate_synthetic_rct
from src.models import ResponseBaseline, TwoModelUplift, XLearnerUplift


class ModelSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = generate_synthetic_rct(n_rows=3_000, seed=19)
        cls.train = frame.iloc[:2_400].reset_index(drop=True)
        cls.valid = frame.iloc[2_400:].reset_index(drop=True)

    def test_models_return_finite_scores(self):
        for model in (
            ResponseBaseline(seed=3),
            TwoModelUplift(seed=4),
            XLearnerUplift(seed=5),
        ):
            model.fit(self.train, "visit")
            scores = model.predict_uplift(self.valid)
            self.assertEqual(len(scores), len(self.valid))
            self.assertTrue(np.isfinite(scores).all())


if __name__ == "__main__":
    unittest.main()
