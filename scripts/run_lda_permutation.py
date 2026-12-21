"""Refit the supplied eight chip-held-out shrinkage-LDA procedures."""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/reproduction"
SIZES = (5, 10, 20, 50)


def run():
    start = time.monotonic()
    path = RESULTS / "99511"
    x = np.load(path / "X.npy", mmap_mode="r")
    with np.load(path / "metadata.npz") as metadata:
        y, chips, promoters = (metadata[i] for i in ("y","ch","p"))
    sets = []
    for c in np.unique(chips):
        test, train = np.flatnonzero(chips == c), np.flatnonzero(chips != c)
        chosen = np.argpartition(-x[train].var(axis=0), 999)[:1000]
        for probes in (chosen, promoters):
            a, b = x[np.ix_(train, probes)], x[np.ix_(test, probes)]
            sets.append((train, test, a, b, rankdata(a, axis=0)))
    scores = []
    for seed in range(1000):
        labels = y.copy()
        if seed:
            rng = np.random.default_rng(seed)
            for chip in np.unique(chips):
                labels[chips==chip] = rng.permutation(y[chips==chip])
        pred = np.empty((8,len(y)), dtype=int)
        for j,(train,test,a,b,ranks) in enumerate(sets):
            z = labels[train]
            order = np.argsort(-abs((z-z.mean()) @ ranks))
            for i,k in enumerate(SIZES):
                subset = order[:k]
                model = LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto").fit(a[:,subset],z)
                pred[4*(j%2)+i,test] = model.predict(b[:,subset])
        # Scores use the same denominator for every seed, avoiding rounding ties.
        score = 7*(pred[:,labels==1]==1).sum(axis=1)+9*(pred[:,labels==0]==0).sum(axis=1)
        scores.append(score)
        if seed and seed%100 == 0:
            print(f"{seed}/999 permutations; elapsed {time.monotonic()-start:.1f} s",flush=True)
    scores = np.asarray(scores)
    columns = [f"{arm}_{k}" for arm in ("unrestricted","promoter") for k in SIZES]
    pd.DataFrame(scores/504,columns=columns).to_csv(path/"lda_reproduced_scores.csv",index_label="permutation")
    p = (1+(scores[1:].max(axis=1)[:,None]>=scores[0]).sum(axis=0))/1000
    pd.DataFrame(dict(procedure=columns,observed=scores[0]/504, adjusted_p=p)).to_csv(path/"lda_reproduction.csv",index=False)


if __name__ == "__main__":
    run()
