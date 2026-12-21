"""Training-partition preprocessing and repeated nested selection."""
from itertools import product

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.svm import SVC

SIZES = (5, 10, 20, 50)
SELECTORS = ("mann_whitney", "lasso", "elastic_net", "stability", "forest", "svm_rfe", "relevance_redundancy")
CLASSIFIERS = ("logistic", "linear_svm")


def balanced(y, pred):
    return ((1 - pred[..., y == 0]).mean(axis=-1) + pred[..., y == 1].mean(axis=-1)) / 2


def splits(y):
    for rep in range(5):
        for fold, (train, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=100 + rep).split(y, y)):
            yield rep, fold, train, test


def screen(x, train, candidates=None):
    a = x[train] if candidates is None else x[np.ix_(train, candidates)]
    complete = np.flatnonzero(np.isfinite(a).all(axis=0))
    if candidates is not None:
        return candidates[complete]
    if len(complete) == a.shape[1]:
        variance = a.var(axis=0)
    else:
        variance = a[:, complete].var(axis=0)
    cutoff = np.partition(variance, -min(1000, len(variance)))[-min(1000, len(variance))]
    above = np.flatnonzero(variance > cutoff)
    tied = np.flatnonzero(variance == cutoff)[:1000-len(above)]
    return complete[np.sort(np.r_[above, tied])]


def mw_scores(a, y):
    # Twice the centered rank-sum statistic, using exact binary weights.
    return np.abs((2 * y - 1) @ (rankdata(a, axis=0) * 2 - (len(y) + 1)))


def rankings(a, y, seed, promoter):
    mw = mw_scores(a, y)

    def order(values):
        return np.lexsort((np.arange(len(mw)), -mw, -np.abs(values)))

    ranks = [order(mw)]
    if promoter:
        return ranks

    def lasso(z, labels):
        return LogisticRegression(solver="liblinear", penalty="l1", C=.2, random_state=seed).fit(z, labels).coef_[0]

    ranks.append(order(lasso(a, y)))
    elastic = LogisticRegression(solver="saga", penalty="elasticnet", l1_ratio=.5, C=.2,
                                 tol=.002, max_iter=3000, random_state=seed)
    ranks.append(order(elastic.fit(a, y).coef_[0]))
    counts = np.zeros(a.shape[1])
    for train, _ in StratifiedShuffleSplit(10, train_size=.7, random_state=seed).split(a, y):
        subset = a[train]
        z = (subset - subset.mean(axis=0)) / np.maximum(subset.std(axis=0), 1e-10)
        counts += lasso(z, y[train]) != 0
    ranks.append(order(counts))
    forest = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    ranks.append(order(forest.fit(a, y).feature_importances_))

    remaining = np.arange(a.shape[1])
    eliminated = []
    while len(remaining) > 1:
        weights = SVC(kernel="linear", C=1).fit(a[:, remaining], y).coef_[0]
        ordered = remaining[np.argsort(np.abs(weights), kind="stable")]
        half = len(ordered) // 2
        eliminated.extend(ordered[:half])
        remaining = ordered[half:]
    ranks.append(np.asarray((eliminated + list(remaining))[::-1]))

    relevance = np.abs((y - y.mean()) @ a) / len(y) / y.std()
    redundancy = np.zeros(a.shape[1])
    chosen = []
    for step in range(50):
        criterion = relevance - redundancy / max(step, 1)
        criterion[chosen] = -np.inf
        j = criterion.argmax()
        chosen.append(j)
        redundancy += np.abs(a[:, j] @ a) / len(y)
    ranks.append(np.asarray(chosen))
    return ranks


def scenarios(model, raw, mu, sd, median, seed, draws=200):
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((draws, *raw.shape))
    z = rng.standard_normal((draws, len(raw), 1))
    conditions = (raw + .05 * eps, raw + .05 * (eps + z) / np.sqrt(2),
                  np.where(rng.random(eps.shape) < .2, median, raw))
    return [model.predict(((a.clip(0, 1) - mu) / sd).reshape(-1, raw.shape[1]))
            .reshape(draws, -1).mean(axis=0) for a in conditions]


def arm(x, y, train, test, seed, candidates, details):
    promoter = candidates is not None
    grid = list(product(SIZES, range(1 if promoter else len(SELECTORS)), CLASSIFIERS))

    def evaluate(t, u, choices, keep=False):
        j = screen(x, t, candidates)
        if len(j) < max(SIZES):
            raise ValueError("Fewer than 50 eligible training probes")
        raw = x[np.ix_(t, j)]
        target = x[np.ix_(u, j)]
        mu, sd, med = raw.mean(axis=0), np.maximum(raw.std(axis=0), 1e-10), np.median(raw, axis=0)
        target = np.where(np.isfinite(target), target, med)
        z = (raw - mu) / sd
        ranks = rankings(z, y[t], seed, promoter)
        for key in choices:
            size, selector, classifier = grid[key]
            g = ranks[selector][:size]
            model = LogisticRegression(C=1) if classifier == "logistic" else SVC(kernel="linear", C=1)
            model.fit(z[:, g], y[t])
            test_z = (target[:, g] - mu[g]) / sd[g]
            pred = model.predict(test_z)
            if keep:
                stress = scenarios(model, target[:, g], mu[g], sd[g], med[g], seed) if key == choices[0] else []
                yield pred, model.decision_function(test_z), j[g], stress
            else:
                yield pred

    scores = []
    for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(train, y[train]):
        scores.append(balanced(y[train[b]], np.asarray(list(evaluate(train[a], train[b], range(len(grid)))))))
    scores = np.mean(scores, axis=0)
    hit = int(scores.argmax())
    width = len(grid) // len(SIZES)
    choices = [hit]
    if details:
        choices.extend(i * width + int(scores[i*width:(i+1)*width].argmax()) for i in range(len(SIZES)))
    out = list(evaluate(train, test, choices, details))
    return [(grid[k], score, result) for k, score, result in zip(choices, scores[choices], out)] if details else out[0]


def shuffle_labels(y, chips, index, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    result = y.copy()
    for chip in np.unique(chips):
        mask = chips == chip
        result[mask] = rng.permutation(y[mask])
    return result


def statistic(x, y, p):
    predictions = np.empty((2, 5, len(y)), dtype=int)
    for rep, fold, train, test in splits(y):
        for i, candidates in enumerate((None, p)):
            predictions[i, rep, test] = arm(x, y, train, test, 2030 + rep*5 + fold, candidates, False)
    return balanced(y, predictions).mean(axis=1)
