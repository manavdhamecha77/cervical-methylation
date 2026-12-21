import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.calculate_classification_metrics import ARMS, calculate, confusion, measures, validate


class ClassificationMetricsTests(unittest.TestCase):
    def setUp(self):
        self.metadata = pd.DataFrame([
            dict(sample=str(i), diagnosis="normal" if i < 5 else "cin3", included=True)
            for i in range(10)
        ])
        self.predictions = pd.DataFrame([
            dict(panel="joint", arm=arm, rep=rep, fold=i % 5, sample=str(i), y=int(i >= 5),
                 pred=int(i >= 5))
            for arm in ARMS for rep in range(5) for i in range(10)
        ])

    def test_known_confusion_counts(self):
        np.testing.assert_allclose(measures(3, 4, 1, 2), [.75, .6, .8, .7, 2/3])

    def test_zero_denominators(self):
        np.testing.assert_allclose(measures(0, 5, 0, 5), [0, 0, 1, .5, 0])
        self.assertEqual(measures(0, 5, 0, 0)[-1], 0)

    def test_missing_or_repeated_participant(self):
        for changed in [self.predictions.iloc[1:],
                        pd.concat([self.predictions, self.predictions.iloc[:1]])]:
            with self.assertRaises(ValueError):
                validate(changed, self.metadata, (5, 5))

    def test_class_mapping(self):
        labels, _ = validate(self.predictions, self.metadata, (5, 5))
        np.testing.assert_array_equal(labels, [0]*5 + [1]*5)
        changed = self.predictions.copy()
        changed.loc[0, "y"] = 1
        with self.assertRaisesRegex(ValueError, "recorded labels"):
            validate(changed, self.metadata, (5, 5))

    def test_arm_fold_assignments_match(self):
        changed = self.predictions.copy()
        changed.loc[0, "fold"] = 1
        with self.assertRaisesRegex(ValueError, "different outer fold assignments"):
            validate(changed, self.metadata, (5, 5))

    def test_cluster_weights_are_shared_across_repetitions(self):
        pred = np.array([[0, 1], [1, 0], [1, 1], [0, 0]])
        labels = np.array([0, 0, 1, 1])
        counts = confusion(pred, labels, [np.array([[2, 0]]), np.array([[1, 1]])])
        np.testing.assert_array_equal(counts, [[[1, 1]], [[2, 0]], [[0, 2]], [[1, 1]]])

    def test_saved_outputs_match_original_balanced_accuracy_and_intervals(self):
        root = Path(__file__).resolve().parents[1] / "results/reproduction"
        with tempfile.TemporaryDirectory() as name:
            dest = Path(name)
            calculate(root, dest)
            repeats = pd.read_csv(dest / "classification_metrics_per_repeat.csv")
            self.assertEqual(len(repeats), 20)
            np.testing.assert_allclose(repeats.balanced_accuracy,
                                       (repeats.sensitivity + repeats.specificity)/2)
            self.assertEqual(len(pd.read_csv(dest / "classification_metrics_ci.csv")), 20)


if __name__ == "__main__":
    unittest.main()
