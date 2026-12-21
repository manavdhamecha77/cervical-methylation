"""Fixed chip-held-out augmentation, adapted from the supplied NumPy denoisers."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.spatial.distance import pdist
from sklearn.covariance import LedoitWolf
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from .nested import SIZES, mw_scores, screen
def generate(z, a, b, seed, width):
    rng = np.random.default_rng(seed)
    k = z.shape[1]
    W = [
        rng.normal(size=(k + 5, width)) / np.sqrt(k + 5),
        np.zeros(width),
        rng.normal(size=(width, k)) / np.sqrt(width),
        np.zeros(k),
    ]
    M = [np.zeros_like(w) for w in W]
    V = [np.zeros_like(w) for w in W]
    t = np.arange(101) / 100
    A = np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2
    A /= A[0]
    D = np.minimum(1 - A[1:] / A[:-1], 0.999)
    A = np.r_[1, np.cumprod(1 - D)]
    E = np.c_[
        np.sin(np.pi * t),
        np.cos(np.pi * t),
        np.sin(2 * np.pi * t),
        np.cos(2 * np.pi * t),
    ]

    def net(x, i, c):
        B = np.column_stack((x, E[i], 2 * c - 1))
        H = np.tanh(B @ W[0] + W[1])
        return B, H, H @ W[2] + W[3]

    for s in range(1, 2001):
        r = rng.integers(len(a), size=32)
        i = rng.integers(1, 101, size=32)
        e = rng.normal(size=(32, k))
        v = A[i, None]
        B, H, o = net(np.sqrt(v) * z[r] + np.sqrt(1 - v) * e, i, a[r])
        g = (o - e) * 2 / e.size
        h = (g @ W[2].T) * (1 - H**2)
        for l, q in enumerate([B.T @ h, h.sum(0), H.T @ g, g.sum(0)]):
            M[l] = 0.9 * M[l] + 0.1 * q
            V[l] = 0.999 * V[l] + 0.001 * q * q
            W[l] -= (
                0.002 * (M[l] / (1 - 0.9**s)) / (np.sqrt(V[l] / (1 - 0.999**s)) + 1e-8)
            )
        if s in [250, 1000, 2000]:
            R = np.random.default_rng(seed + 10000)
            x = R.normal(size=(len(b), k))
            for i in range(100, 0, -1):
                eps = net(x, np.full(len(b), i), b)[2]
                clean = ((x - np.sqrt(1 - A[i]) * eps) / np.sqrt(A[i])).clip(-4, 4)
                x = (
                    np.sqrt(A[i - 1]) * D[i - 1] * clean
                    + np.sqrt(1 - D[i - 1]) * (1 - A[i - 1]) * x
                ) / (1 - A[i]) + np.sqrt(
                    D[i - 1] * (1 - A[i - 1]) / (1 - A[i])
                ) * R.normal(
                    size=x.shape
                )
            yield s, x, sum(w.size for w in W)




def chip_run(x, y, chips, fold, seed):
    chip = np.unique(chips)[fold]
    test = np.flatnonzero(chips == chip)
    train = np.flatnonzero(chips != chip)
    rng = np.random.default_rng(seed)
    records = []
    for fraction in (1., .5):
        subset = train if fraction == 1 else np.concatenate([
            rng.choice(train[y[train] == c], (y[train] == c).sum() // 2, replace=False)
            for c in (0, 1)
        ])
        labels = y[subset]
        j = screen(x, subset)
        j = j[np.lexsort((j, -mw_scores(x[np.ix_(subset, j)], labels)))][:50]
        counts = np.bincount(labels)
        synth_labels = np.repeat([0, 1], 2 * counts.max() - counts)
        for k in SIZES:
            panel = j[:k]
            real = x[np.ix_(subset, panel)]
            held = x[np.ix_(test, panel)]
            held = np.where(np.isfinite(held), held, np.median(real, axis=0))
            logits = logit(real.clip(.0001, .9999))
            mu, sd = logits.mean(axis=0), np.maximum(logits.std(axis=0), 1e-10)
            z = (logits - mu) / sd

            def record(method, generated=None, count=0):
                err = boundary = nearby = np.nan
                bad = 0
                values, classes = real, labels
                valid = True
                if generated is not None:
                    syn = expit(generated * sd + mu)
                    bad = int((~np.isfinite(generated) | ~np.isfinite(syn)).sum())
                    valid = bad == 0
                    if valid:
                        boundary = np.mean((syn <= .0001) | (syn >= .9999))
                        nearby = int((pdist(syn, metric="chebyshev") <= 1e-6).sum())
                        upper = np.triu_indices(k, 1)
                        err = np.median(np.abs(np.corrcoef(real.T) - np.corrcoef(syn.T))[upper])
                        values, classes = np.vstack([real, syn]), np.r_[labels, synth_labels]
                pred = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(values, classes).predict(held) if valid else np.full(len(test), np.nan)
                for sample, prediction in zip(test, pred):
                    records.append(dict(fold=fold, seed=seed, fraction=fraction, k=k, method=method,
                                        method_parameters=count, i=sample, y=y[sample], pred=prediction,
                                        err=err, boundary=boundary, near_duplicate_pairs=nearby, nonfinite=bad,
                                        n0=counts[0], n1=counts[1], synthetic0=np.sum(synth_labels==0) if generated is not None else 0,
                                        synthetic1=np.sum(synth_labels==1) if generated is not None else 0,
                                        train_indices=";".join(map(str, subset)), panel_indices=";".join(map(str, panel))))

            record("real")
            generated = []
            for c in (0, 1):
                est = LedoitWolf().fit(z[labels == c])
                generated.append(rng.multivariate_normal(est.location_, est.covariance_, np.sum(synth_labels == c)))
            record("gaussian", np.vstack(generated))
            for width in (16, 320):
                for step, synth, count in generate(z, labels, synth_labels, seed, width):
                    record(f"diffusion_{width}_{step}", synth, count)
    return pd.DataFrame(records)
