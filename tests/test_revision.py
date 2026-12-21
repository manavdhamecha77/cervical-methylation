import unittest
from unittest.mock import patch

import numpy as np
import cervical_methylation.nested as nested

from cervical_methylation.augmentation import generate
from cervical_methylation.nested import SIZES, balanced, arm, scenarios, screen, shuffle_labels, splits
from cervical_methylation.report import bootstrap


class RevisionTests(unittest.TestCase):
    def test_permutations_preserve_chip_counts_and_make_valid_splits(self):
        y = np.tile([0, 1], 32)
        chips = np.repeat(np.arange(8), 8)
        permuted = shuffle_labels(y, chips, 1, 139051)
        self.assertFalse(np.array_equal(permuted, y))
        np.testing.assert_array_equal(permuted, shuffle_labels(y, chips, 1, 139051))
        for chip in np.unique(chips):
            self.assertEqual(y[chips == chip].sum(), permuted[chips == chip].sum())
        for rep in range(5):
            folds = [(t,u) for r, _, t, u in splits(permuted) if r == rep]
            np.testing.assert_array_equal(np.sort(np.concatenate([u for _,u in folds])), np.arange(64))
            for t,u in folds:
                self.assertFalse(set(t) & set(u))
                self.assertEqual(len(np.unique(permuted[u])), 2)

    def test_held_out_data_do_not_change_panel_or_selection(self):
        rng = np.random.default_rng(7)
        x = rng.uniform(size=(30, 62))
        labels = np.tile([0,1], 15)
        train, test = np.arange(24), np.arange(24,30)
        changed = x.copy()
        changed[test] = np.nan
        changed_labels = labels.copy()
        changed_labels[test] = 1 - labels[test]
        np.testing.assert_array_equal(screen(x, train), screen(changed, train))
        base = arm(x, labels, train, test, 44, np.arange(x.shape[1]), True)
        alternate = arm(changed, changed_labels, train, test, 44, np.arange(x.shape[1]), True)
        self.assertEqual(len(base), 1 + len(SIZES))
        for (config, score, result), (other_config, other_score, other_result) in zip(base, alternate):
            self.assertEqual((config, score), (other_config, other_score))
            np.testing.assert_array_equal(result[2], other_result[2])

    def test_all_unrestricted_candidates_fit_on_inner_folds(self):
        x = np.random.default_rng(1).uniform(size=(30, 60))
        y = np.tile([0,1], 15)
        with patch("cervical_methylation.nested.rankings", return_value=[np.arange(60)]*7) as ranks:
            with patch("cervical_methylation.nested.LogisticRegression", wraps=nested.LogisticRegression) as lr:
                with patch("cervical_methylation.nested.SVC", wraps=nested.SVC) as svc:
                    arm(x, y, np.arange(24), np.arange(24,30), 1, None, False)
        self.assertEqual(ranks.call_count, 4)
        self.assertEqual(lr.call_count + svc.call_count, 3*56+1)

    def test_bootstrap_and_balanced_accuracy_for_perfect_predictions(self):
        labels = np.array([0,0,0,1])
        self.assertEqual(balanced(labels, labels), 1)
        np.testing.assert_array_equal(bootstrap(labels, labels), np.ones(10000))

    def test_simulated_error_marginals_and_correlation(self):
        class Capture:
            def __init__(self):
                self.inputs = []

            def predict(self, x):
                self.inputs.append(x)
                return np.zeros(len(x), dtype=int)

        model = Capture()
        raw = np.full((10, 3), .5)
        scenarios(model, raw, np.zeros(3), np.ones(3), np.full(3, .6), 77, draws=2000)
        independent, correlated, masked = model.inputs
        for sample in (independent, correlated):
            np.testing.assert_allclose(sample.std(axis=0), .05, atol=.001)
        np.testing.assert_allclose(np.corrcoef(independent.T)[0,1], 0, atol=.025)
        np.testing.assert_allclose(np.corrcoef(correlated.T)[0,1], .5, atol=.025)
        self.assertAlmostEqual(np.mean(masked == .6), .2, places=2)

    def test_denoiser_counts_and_finite_checkpoints(self):
        x = np.random.default_rng(32).normal(size=(12,50))
        y = np.tile([0,1], 6)
        for width, expected in ((16,1746),(320,33970)):
            values = list(generate(x, y, y, 1, width))
            self.assertEqual([item[0] for item in values], [250,1000,2000])
            for _, generated, count in values:
                self.assertEqual(count, expected)
                self.assertTrue(np.isfinite(generated).all())


if __name__ == "__main__":
    unittest.main()
