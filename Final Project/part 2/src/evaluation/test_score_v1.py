"""Regression checks for the locked December 16 selection rule."""

import unittest

import numpy as np
import pandas as pd
from common import HERE
from evaluation.score_v1 import CHECKS, CONTROLS, composite, pool, run


class RuleTest(unittest.TestCase):
    def test_weights(self):
        # Improvement on one window, and no deterioration anywhere.
        _, _, worst, scores = composite(-np.eye(8))
        np.testing.assert_array_equal(worst, 0)
        np.testing.assert_allclose(scores, [-0.1, -0.1, -0.2, -0.1, -0.1, -0.2, 0, 0])
        # The largest regression counts once even when several suites regress.
        self.assertAlmostEqual(composite(np.array([0, 0, 0, 0, 0, 0, 0.2, 0.3]))[-1], 0.06)
        with self.assertRaises(ValueError):
            pool({})

    def test_baseline(self):
        root = HERE / "results/validation"
        table, changes, phases, samples = run()
        self.assertEqual(samples.shape, (2000, 6))
        self.assertEqual(table.index.tolist(), ["24", "18", "23", "20", "19", "15"])
        self.assertEqual(table.loc["24", "below_zero"], 0.7985)
        self.assertAlmostEqual(table.loc["24", "score"], -0.000313361, places=9)
        np.testing.assert_array_equal(samples["18"], 0)
        for name, frame in [("scores", table), ("checks", changes), ("phases", phases)]:
            expected = pd.read_csv(root / "score_v1" / f"{name}.csv", dtype={"model": str})
            if name == "phases":
                expected = expected[["split", "phase", *CONTROLS]]
            else:
                expected = expected.loc[expected.model.isin(CONTROLS)].reset_index(drop=True)
            pd.testing.assert_frame_equal(frame.reset_index(), expected, atol=1e-9, rtol=0)
        # Independent comparison against the original per-split reports.
        old = pd.read_csv(root / "directions_full/splits.csv").pivot(
            index="model", columns="split", values="loss"
        )
        old["cv"] = old[["repeat0", "repeat1"]].mean(axis=1)
        for key, model in CONTROLS.items():
            expected = (old.loc[model] - old.loc["hint_single"])[CHECKS]
            np.testing.assert_allclose(changes.loc[key], expected, atol=2e-9, rtol=0)


if __name__ == "__main__":
    unittest.main()
