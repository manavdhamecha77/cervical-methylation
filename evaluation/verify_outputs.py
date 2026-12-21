"""Verify manuscript inputs against predictions, folds and permutation checkpoints."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/reproduction"


def verify():
    audit = {}
    sources = json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))["matrices"]
    for cohort, counts in (("99511",(28,36)),("46306",(20,17))):
        path = OUT / cohort
        predictions = pd.read_csv(path / "predictions.csv", dtype={"panel":str})
        panels = pd.read_csv(path / "panels.csv", dtype={"panel":str})
        summaries = pd.read_csv(path / "nested_summary.csv", dtype={"panel":str})
        metadata = pd.read_csv(path / "samples.csv").set_index("sample")
        metadata = metadata.loc[metadata.included]
        assert tuple(metadata.diagnosis.value_counts().reindex(["normal","cin3"])) == counts
        labels = metadata.diagnosis.eq("cin3")
        n = sum(counts)
        assert set(predictions["sample"]) == set(metadata.index)
        assert (predictions.y == predictions["sample"].map(labels)).all()
        assert len(panels) == 250
        assert len(predictions) == 50*n
        assert (panels.probes.str.split(";").map(len) == panels.k).all()
        assert panels.groupby(["arm","panel","rep","fold"]).size().eq(1).all()
        assert predictions.groupby(["arm","panel","rep","sample"]).size().eq(1).all()
        for (arm,panel), group in predictions.groupby(["arm","panel"]):
            point = group.pred.eq(group.y).groupby(group.y).mean().mean()
            row = summaries[(summaries.arm==arm)&(summaries.panel==panel)].iloc[0]
            np.testing.assert_allclose(point,row.ba,atol=1e-14)
            assert row.low <= row.ba <= row.high
        physical = predictions[predictions.panel=="joint"].merge(metadata[["chip"]], left_on="sample",right_index=True)
        with gzip.open(ROOT / sources[cohort], "rb") as stream:
            for raw in stream:
                if raw.startswith(b"!series_matrix_table_begin"):
                    next(stream)
                    break
            total_probes = sum(1 for raw in stream if not raw.startswith(b"!") and raw.strip())
        audit[cohort] = dict(samples=n, outer_folds=25, panel_records=len(panels), prediction_records=len(predictions),
                             chip_count=int(physical.chip.nunique()), deposited_matrix_probes=total_probes)
    path = OUT / "99511"
    x = pd.read_csv(path / "augmentation.csv")
    assert not x.pred.isna().any()
    assert x.y.isin([0,1]).all() and x.pred.isin([0,1]).all()
    assert x.groupby(["fraction","method","seed","k","i"]).size().eq(1).all()
    models = x.drop_duplicates(["fraction","method","seed","fold","k"])
    for _, rows in x.groupby(["fraction","seed","fold","k"]):
        assert rows.train_indices.nunique() == 1 and rows.panel_indices.nunique() == 1
        train = set(map(int, rows.train_indices.iloc[0].split(";")))
        assert not train.intersection(rows.i)
        assert len(rows.panel_indices.iloc[0].split(";")) == rows.k.iloc[0]
    for model in models.itertuples():
        if model.method.startswith("diffusion_"):
            width = int(model.method.split("_")[1])
            assert model.method_parameters == width*(2*model.k+6)+model.k
        if model.method != "real":
            assert model.n0+model.synthetic0==model.n1+model.synthetic1==2*max(model.n0,model.n1)
    training_counts = (models.n0 + models.n1).groupby(models.fraction).agg(["min","max"])
    audit["augmentation"] = dict(records=len(x), fold_seed_conditions=len(models),
                                 training_counts=training_counts.to_dict(orient="index"),
                                 nonfinite=int(models.nonfinite.sum()),
                                 max_boundary_fraction=float(models.boundary.max()),
                                 near_duplicate_pairs=int(models.near_duplicate_pairs.sum()))
    observed = json.loads((path / "permutation/0000.json").read_text())
    expected = pd.read_csv(path/"nested_summary.csv").set_index(["arm","panel"]).ba
    np.testing.assert_allclose(observed, [expected["unrestricted","joint"],expected["promoter","joint"]],atol=1e-14)
    perm_summary = path/"permutation_summary.csv"
    if perm_summary.exists():
        scores = pd.read_csv(path/"permutation_scores.csv").drop(columns="permutation").to_numpy()
        values = pd.read_csv(perm_summary)
        # Represent the pooled repeated-BA statistic as an exact weighted count.
        denominator = 2*5*28*36
        exact = np.rint(denominator*scores).astype(int)
        np.testing.assert_allclose(exact/denominator,scores,atol=1e-14)
        counts = (exact[1:]>=exact[0]).sum(axis=0)
        raw = (counts+1)/len(scores)
        order = raw.argsort()
        adjusted = np.zeros(2)
        adjusted[order] = np.minimum(1,np.maximum.accumulate(raw[order]*np.array([2,1])))
        np.testing.assert_allclose(values.p,raw,atol=1e-14)
        np.testing.assert_allclose(values.holm_p,adjusted,atol=1e-14)
        audit["permutation"] = dict(n=len(scores)-1, exceedances=counts.tolist(), raw=raw.tolist(), holm=adjusted.tolist())
    destination = OUT / "verification.json"
    destination.write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    verify()
