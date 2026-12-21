"""Reproduce the cervical methylation revision on Windows or Linux."""
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import json
import logging
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from cervical_methylation.augmentation import chip_run
from cervical_methylation.data import digest, prepare
from cervical_methylation.nested import SELECTORS, arm, balanced, shuffle_labels, splits

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("revision")


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def initialize(path):
    global X, D
    X = np.load(path / "X.npy", mmap_mode="r")
    with np.load(path / "metadata.npz") as data:
        D = dict(data)


def job(task):
    kind, spec = task
    y = D["y"]
    if kind == "nested":
        rep, fold, train, test = spec
        rows, panels = [], []
        for name, candidates in (("unrestricted", None), ("promoter", D["p"])):
            for key, (config, score, result) in enumerate(arm(X, y, train, test, 2030 + rep*5 + fold, candidates, True)):
                k, selector, clf = config
                pred, decision, ids, stress = result
                group = str(k) if key else "joint"
                panels.append(dict(arm=name, panel=group, rep=rep, fold=fold, k=k, selector=SELECTORS[selector],
                                   classifier=clf, inner_ba=float(score), probes=D["ids"][ids].tolist()))
                for j, i in enumerate(test):
                    row = dict(arm=name, panel=group, rep=rep, fold=fold, sample=str(D["samples"][i]),
                               y=int(y[i]), pred=int(pred[j]), score=float(decision[j]))
                    row.update({scenario: float(values[j]) for scenario, values in zip(("independent", "correlated", "masked"), stress)})
                    rows.append(row)
        return dict(predictions=rows, panels=panels)
    if kind == "augmentation":
        return json.loads(chip_run(X, y, D["ch"], *spec).to_json(orient="records", double_precision=15))
    if kind == "permutation_fold":
        index, seed, rep, fold, train, test = spec
        labels = shuffle_labels(y, D["ch"], index, seed) if index else y
        predictions = [arm(X, labels, train, test, 2030 + rep*5 + fold, candidates, False).tolist()
                       for candidates in (None, D["p"])]
        return dict(rep=rep, fold=fold, test=test.tolist(), predictions=predictions)
    raise ValueError(kind)


def run_jobs(executor, directory, tasks):
    directory.mkdir(parents=True, exist_ok=True)
    pending = [(name, task) for name, task in tasks if not (directory / f"{name}.json").exists()]
    if not pending:
        return
    started = time.monotonic()
    for j, ((name, _), result) in enumerate(zip(pending, executor.map(job, (task for _, task in pending))), 1):
        atomic(directory / f"{name}.json", result)
        if j in (1, len(pending)) or j % 5 == 0:
            eta = (time.monotonic() - started) / j * (len(pending) - j)
            LOG.info("%s %d/%d new tasks, estimated %.0f seconds remaining", directory.name, j, len(pending), eta)


def load_jobs(directory, tasks):
    return [json.loads((directory / f"{name}.json").read_text()) for name, _ in tasks]


def execute(args, config):
    cohort = args.cohort
    out = args.output / cohort
    source = ROOT / config["matrices"][cohort]
    annotation = ROOT / config["annotation"]
    if not source.exists():
        raise FileNotFoundError(f"Official GSE{cohort} series matrix is missing at {source}")
    matrix_hash = digest(source)
    if matrix_hash != config["matrix_sha256"][cohort]:
        raise ValueError(f"GSE{cohort} matrix checksum mismatch")
    annotation_hash = digest(annotation)
    if annotation_hash != config["annotation_sha256"]:
        raise ValueError("Supplementary annotation checksum mismatch")
    signature = dict(matrix=matrix_hash, annotation=annotation_hash, config=config,
                     versions=dict(python=platform.python_version(), numpy=np.__version__,
                                   pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
                     code={name: digest(ROOT / name) for name in (
                         "experiments/run_revisions.py", "src/cervical_methylation/data.py",
                         "src/cervical_methylation/nested.py", "src/cervical_methylation/augmentation.py",
                         "src/cervical_methylation/report.py")})
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != signature:
        raise ValueError(f"Inputs, dependency versions or code changed. Choose a fresh --output directory instead of reusing {out}")
    if not (out / "audit.json").exists():
        LOG.info("Preparing GSE%s: %s", cohort, prepare(source, annotation, out, cohort))
    atomic(manifest, signature)
    if args.stage == "audit":
        return

    initialize(out)
    y = D["y"]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(out,)) as executor:
        if args.stage in ("nested", "all"):
            tasks = [(f"{r}_{f}", ("nested", (r, f, t, u))) for r, f, t, u in splits(y)]
            run_jobs(executor, out / "nested", tasks)
            records = load_jobs(out / "nested", tasks)
            pd.DataFrame([row for record in records for row in record["predictions"]]).to_csv(out / "predictions.csv", index=False)
            panels = pd.DataFrame([row for record in records for row in record["panels"]])
            panels.assign(probes=panels.probes.map(";".join)).to_csv(out / "panels.csv", index=False)
        if args.stage in ("augmentation", "all") and cohort == "99511":
            tasks = [(f"{f}_{s}", ("augmentation", (f, s))) for f in range(len(np.unique(D["ch"]))) for s in range(3)]
            run_jobs(executor, out / "augmentation", tasks)
            pd.DataFrame([row for record in load_jobs(out / "augmentation", tasks) for row in record]).to_csv(out / "augmentation.csv", index=False)
        if args.stage in ("permutation", "all") and cohort == "99511":
            permutation(executor, out, y, config["permutation_seed"], args.n_permutations)

    from report import summarize
    summarize(out)


def permutation(executor, out, y, seed, count):
    directory = out / "permutation"
    directory.mkdir(exist_ok=True)
    results = []
    started = time.monotonic()
    new = 0
    for index in range(count + 1):
        path = directory / f"{index:04}.json"
        if not path.exists():
            labels = shuffle_labels(y, D["ch"], index, seed) if index else y
            tasks = [(f"{r}_{f}", ("permutation_fold", (index, seed, r, f, t, u)))
                     for r, f, t, u in splits(labels)]
            folds = directory / f"folds_{index:04}"
            run_jobs(executor, folds, tasks)
            predictions = np.empty((2, 5, len(y)), dtype=int)
            for result in load_jobs(folds, tasks):
                predictions[:, result["rep"], result["test"]] = result["predictions"]
            atomic(path, balanced(labels, predictions).mean(axis=1).tolist())
            new += 1
            LOG.info("Permutation %d/%d, estimated %.0f seconds remaining", index, count, (time.monotonic()-started)/new*(count-index))
        results.append(json.loads(path.read_text()))
    values = np.asarray(results)
    raw = (1 + (values[1:] >= values[0]).sum(axis=0)) / (count + 1)
    order = raw.argsort()
    adjusted = np.empty(2)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(raw[order] * np.array([2, 1])))
    scores = pd.DataFrame(values, columns=["unrestricted", "promoter"])
    scores.index.name = "permutation"
    scores.to_csv(out / "permutation_scores.csv")
    pd.DataFrame(dict(pipeline=scores.columns, observed=values[0], null_mean=values[1:].mean(axis=0),
                      null_sd=values[1:].std(axis=0, ddof=1) if count > 1 else np.nan,
                      p=raw, holm_p=adjusted, n=count, seed=seed, exchangeability="within chip")).to_csv(out / "permutation_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("audit", "nested", "permutation", "augmentation", "all"), required=True)
    parser.add_argument("--cohort", choices=("99511", "46306"), default="99511")
    parser.add_argument("--output", type=Path, default=ROOT / "results/reproduction")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--n-permutations", type=int, default=99)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    args.workers = args.workers if args.workers is not None else config["workers"]
    if args.n_permutations < 1 or args.workers < 1:
        parser.error("Permutation and worker counts must be positive")
    args.output = args.output.resolve()
    logs = args.output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{time.strftime('%Y%m%d-%H%M%S')}-{args.cohort}-{args.stage}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log, encoding="utf-8")])
    execute(args, config)


if __name__ == "__main__":
    main()
