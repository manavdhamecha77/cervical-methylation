"""Summaries from predictions, selections, and augmentation records."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

SCENARIOS = ("independent", "correlated", "masked")


def bootstrap(labels, predictions):
    rng = np.random.default_rng(104)
    result = 0
    for c in (0, 1):
        group = predictions[..., labels == c]
        n = group.shape[-1]
        weights = rng.multinomial(n, np.full(n, 1/n), 10000)
        result = result + (group if c else 1-group) @ weights.T / (2*n)
    return result


def jaccard(panels):
    values = [len(a & b) / len(a | b) for _, rows in panels.groupby("rep")
              for a, b in combinations([set(p.split(";")) for p in rows.probes], 2)]
    return np.mean(values)


def nested_report(out, pred, panels):
    truth = pred.groupby("sample").y.first()
    labels = truth.to_numpy()
    results, sensitivity, paired = [], [], []
    boot, points = {}, {}
    fold_rows = []
    for (arm, panel), group in pred.groupby(["arm", "panel"]):
        for (rep, fold), held in group.groupby(["rep", "fold"]):
            y, p = held.y.to_numpy(), held.pred.to_numpy()
            se, sp = p[y == 1].mean(), (1-p[y == 0]).mean()
            fold_rows.append(dict(arm=arm, panel=panel, rep=rep, fold=fold,
                                  ba=(se+sp)/2, sensitivity=se, specificity=sp,
                                  accuracy=accuracy_score(y, p), f1=f1_score(y, p, zero_division=0),
                                  auc=roc_auc_score(y, held.score) if "score" in held else np.nan))
        per_sample = group.groupby("sample").mean(numeric_only=True).reindex(truth.index)
        p = per_sample.pred.to_numpy()
        se, sp = p[labels==1].mean(), (1-p[labels==0]).mean()
        point = (se + sp) / 2
        draws = bootstrap(labels, p)
        lo, hi = np.quantile(draws, [.025, .975])
        selected = panels[(panels.arm == arm) & (panels.panel == panel)]
        f1 = np.mean([f1_score(g.y, g.pred, zero_division=0) for _, g in group.groupby("rep")])
        results.append(dict(arm=arm, panel=panel, ba=point, low=lo, high=hi, jaccard=jaccard(selected),
                            sensitivity=se, specificity=sp, accuracy=np.where(labels, p, 1-p).mean(), f1=f1))
        boot[arm, panel], points[arm, panel] = draws, point
        if panel == "joint":
            for scenario in SCENARIOS:
                q = per_sample[scenario].to_numpy()
                qdraw = bootstrap(labels, q)
                perturbed = (q[labels==1].mean() + (1-q[labels==0]).mean()) / 2
                dl, dh = np.quantile(draws-qdraw, [.025, .975])
                sensitivity.append(dict(arm=arm, scenario=scenario, clean=point, ba=perturbed,
                                        degradation=point-perturbed, low=dl, high=dh))
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(out / "fold_metrics.csv", index=False)
    estimates = pd.DataFrame(results).merge(folds.groupby(["arm", "panel"]).auc.mean().rename("mean_fold_auc"),
                                            on=["arm", "panel"])
    estimates.to_csv(out / "nested_summary.csv", index=False)
    for panel in estimates.panel.unique():
        delta = boot["promoter", panel] - boot["unrestricted", panel]
        lo, hi = np.quantile(delta, [.025, .975])
        scores = folds[folds.panel == panel].pivot(index=["rep","fold"], columns="arm", values="ba")
        d = scores.promoter - scores.unrestricted
        h = d.std() * np.sqrt(1/25 + 1/4) * t.ppf(.975, 24)
        paired.append(dict(panel=panel, difference=points["promoter", panel]-points["unrestricted", panel],
                           low=lo, high=hi, fold_difference=d.mean(), corrected_low=d.mean()-h, corrected_high=d.mean()+h))
    pd.DataFrame(paired).to_csv(out / "paired_summary.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "sensitivity_summary.csv", index=False)
    panels[panels.panel == "joint"].groupby(["arm","k"]).size().rename("folds").to_csv(out / "panel_size_frequencies.csv")
    panel_probes = panels.assign(probe=panels.probes.str.split(";")).explode("probe")
    if (out / "promoters.csv").exists():
        panel_probes = panel_probes.merge(pd.read_csv(out / "promoters.csv"), on="probe", how="left")
    panel_probes.groupby(["arm","panel","probe"]).size().rename("folds").reset_index().merge(
        panel_probes[["probe", "genes"]].drop_duplicates() if "genes" in panel_probes else panel_probes[["probe"]].drop_duplicates(),
        on="probe").to_csv(out / "probe_frequencies.csv", index=False)


def augmentation_report(out, df):
    keys = ["fraction", "k", "method"]
    df = df.assign(correct=(df.pred == df.y).where(df.pred.notna()))
    seed = df.groupby(keys+["seed", "y"]).correct.mean().unstack("y").mean(axis=1, skipna=False).rename("ba").reset_index()
    seed = seed.merge(seed[seed.method=="real"][["fraction","k","seed","ba"]].rename(columns={"ba":"real"}), on=["fraction","k","seed"])
    seed["delta"] = seed.ba - seed.real
    seed.to_csv(out / "augmentation_seed_metrics.csv", index=False)
    diagnostic = df.drop_duplicates(keys+["seed", "fold"]).groupby(keys).agg(
        correlation_error=("err","median"), boundary=("boundary","median"),
        near_duplicate_pairs=("near_duplicate_pairs","sum"), nonfinite=("nonfinite","sum"))
    seed.groupby(keys).agg(ba=("ba","mean"), sd=("ba","std"), difference=("delta","mean"), paired_sd=("delta","std")).join(diagnostic).to_csv(out / "augmentation_summary.csv")


def summarize(out):
    if (out / "predictions.csv").exists():
        nested_report(out, pd.read_csv(out / "predictions.csv", dtype={"panel":str}), pd.read_csv(out / "panels.csv", dtype={"panel":str}))
    if (out / "augmentation.csv").exists():
        augmentation_report(out, pd.read_csv(out / "augmentation.csv"))
