"""Re-run the archived transfer test on its fixed historical predictions."""
import io
import os
from pathlib import Path
import subprocess

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REVISION = "9ff91d37d0dd2fdcd87d52278eebaefb10c36dbd"
PREDICTIONS = "results/feature_selection_benchmark/external_validation_GSE46306/external_predictions.csv"


def run():
    data = subprocess.check_output(["git", "show", f"{REVISION}:{PREDICTIONS}"], cwd=ROOT)
    archived = pd.read_csv(io.BytesIO(data))
    pred = archived.pivot(index="sample_id", columns="model_id", values="predicted_cin3")
    y = archived.groupby("sample_id").true_cin3.first().reindex(pred.index).to_numpy(int)
    assert pred.shape == (38, 16) and y.sum() == 18
    x = pred.to_numpy(int)

    def statistic(labels):
        return (20*(labels@x) + 18*((1-labels)@(1-x))).max(axis=-1)

    observed = statistic(y)
    rng = np.random.default_rng(2026)
    exceed = sum(int(np.sum(statistic((rng.random((10000,38)).argsort(axis=1)<18).astype(int)) >= observed))
                 for _ in range(100))
    out = ROOT / "results/reproduction"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(ba=observed/720, exceed=exceed, permutations=1000000,
                       p=(1+exceed)/1000001)]).to_csv(out / "external_permutation.csv", index=False)


if __name__ == "__main__":
    run()
