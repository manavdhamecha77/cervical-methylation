"""Calculate CMPB metrics from saved outer-fold predictions without fitting models."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COHORTS = {"99511": (28, 36), "46306": (20, 17)}
ARMS = ("unrestricted", "promoter")
METRICS = ("precision", "sensitivity", "specificity", "balanced_accuracy", "f1")
REPEATS = list(range(5))
BOOTSTRAP_SEED = 104
BOOTSTRAP_DRAWS = 10_000


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0)


def measures(tp, tn, fp, fn):
    """Calculate scores from scalar or array confusion counts."""
    precision = divide(tp, tp + fp)
    sensitivity = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)
    f1 = divide(2 * tp, 2 * tp + fp + fn)
    return np.stack((precision, sensitivity, specificity, (sensitivity + specificity)/2, f1), axis=-1)


def validate(predictions, metadata, counts):
    if metadata["sample"].duplicated().any() or not metadata.included.isin([True, False]).all():
        raise ValueError("Invalid sample identifiers or eligibility flags")
    eligible = metadata.loc[metadata.included.astype(bool)].set_index("sample").sort_index()
    labels = eligible.diagnosis.map({"normal": 0, "cin3": 1})
    if labels.isna().any() or tuple(labels.value_counts().reindex([0, 1], fill_value=0)) != counts:
        raise ValueError("Unexpected cohort size or diagnosis mapping")
    joint = predictions.loc[predictions.panel == "joint"].copy()
    if set(joint.arm) != set(ARMS) or not joint.pred.isin([0, 1]).all():
        raise ValueError("Expected two joint arms and binary predictions")
    if not joint.y.eq(joint["sample"].map(labels)).all():
        raise ValueError("Predicted sample identifiers or recorded labels disagree with metadata")
    grids = {}
    fold_grids = {}
    for arm in ARMS:
        rows = joint.loc[joint.arm == arm]
        if rows.duplicated(["sample", "rep"]).any() or set(rows.rep) != set(REPEATS):
            raise ValueError("Required one prediction per sample in each of five repetitions")
        grid = rows.pivot(index="sample", columns="rep", values="pred").reindex(labels.index)
        if grid.isna().any().any():
            raise ValueError("Missing participant prediction")
        grids[arm] = grid.to_numpy(int)
        folds = rows.pivot(index="sample", columns="rep", values="fold").reindex(labels.index)
        for rep in REPEATS:
            if set(folds[rep]) != set(REPEATS):
                raise ValueError("Expected all five outer folds per repetition")
        fold_grids[arm] = folds
    if not fold_grids[ARMS[0]].equals(fold_grids[ARMS[1]]):
        raise ValueError("Joint arms have different outer fold assignments")
    return labels.to_numpy(int), grids


def confusion(pred, labels, weights=None):
    controls, cases = pred[labels == 0], pred[labels == 1]
    if weights is None:
        control_weights, case_weights = np.ones(len(controls)), np.ones(len(cases))
    else:
        control_weights, case_weights = weights
    fp, tp = control_weights @ controls, case_weights @ cases
    tn = control_weights @ (1 - controls)
    fn = case_weights @ (1 - cases)
    return tp, tn, fp, fn


def calculate(root, output):
    repeat_rows, summary_rows, ci_rows = [], [], []
    for cohort, counts in COHORTS.items():
        source = root / cohort
        predictions = pd.read_csv(source / "predictions.csv", dtype={"panel": str})
        metadata = pd.read_csv(source / "samples.csv")
        original = pd.read_csv(source / "nested_summary.csv", dtype={"panel": str})
        original = original.loc[original.panel == "joint"].set_index("arm")
        labels, grids = validate(predictions, metadata, counts)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        weights = [rng.multinomial(n, np.full(n, 1/n), BOOTSTRAP_DRAWS) for n in counts]
        for arm, predictions in grids.items():
            tp, tn, fp, fn = confusion(predictions, labels)
            scores = measures(tp, tn, fp, fn)
            estimate = scores.mean(axis=0)
            np.testing.assert_allclose(estimate[3], original.loc[arm, "ba"], atol=1e-14, rtol=0)
            np.testing.assert_allclose(estimate[3], (estimate[1] + estimate[2])/2, atol=1e-14, rtol=0)
            draws = measures(*confusion(predictions, labels, weights)).mean(axis=1)
            limits = np.quantile(draws, [.025, .975], axis=0)
            np.testing.assert_allclose(limits[:, 3], original.loc[arm, ["low", "high"]].to_numpy(float),
                                       atol=1e-14, rtol=0)
            fields = {"cohort": f"GSE{cohort}", "pipeline": arm}
            summary_rows.append(dict(fields, repeats=len(REPEATS), participants=len(labels),
                                     **dict(zip(METRICS, estimate))))
            for rep, row in enumerate(scores):
                repeat_rows.append(dict(fields, repetition=rep+1, tp=int(tp[rep]), tn=int(tn[rep]),
                                        fp=int(fp[rep]), fn=int(fn[rep]), **dict(zip(METRICS, row))))
            for i, metric in enumerate(METRICS):
                ci_rows.append(dict(fields, metric=metric, estimate=estimate[i], ci_low=limits[0,i],
                                    ci_high=limits[1,i], draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED))
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("classification_metrics", summary_rows),
                          ("classification_metrics_per_repeat", repeat_rows),
                          ("classification_metrics_ci", ci_rows)):
        pd.DataFrame(records).to_csv(output / f"{name}.csv", index=False)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "results/reproduction"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=root)
    parser.add_argument("--output", type=Path, default=root / "cmpb")
    args = parser.parse_args()
    calculate(args.results, args.output)
