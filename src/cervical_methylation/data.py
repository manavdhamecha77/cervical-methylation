"""Prepare read-only GEO inputs for the revision."""
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

GENES = set("TP53 RB1 PTEN CDKN2A APC BRCA1 BRCA2 VHL NF1 NF2 SMAD4 STK11 TSC1 TSC2 MEN1 WT1 CDH1 ATM MLH1 MSH2".split())


def digest(path):
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hashed.update(block)
    return hashed.hexdigest()


def promoters(path):
    op = gzip.open if path.suffix == ".gz" else open
    found = {}
    mismatches = 0
    with op(path, "rt", encoding="latin1") as stream:
        next(stream)
        rows = csv.reader(stream, delimiter="\t")
        cols = next(rows)
        gene_idx = max(i for i, name in enumerate(cols) if name == "UCSC_REFGENE_NAME")
        region_idx = cols.index("UCSC_REFGENE_GROUP")
        for row in rows:
            if len(row) <= max(gene_idx, region_idx):
                continue
            genes, regions = (row[i].split(";") for i in (gene_idx, region_idx))
            if len(genes) != len(regions):
                mismatches += 1
                continue
            matches = {g for g, r in zip(genes, regions) if g in GENES and r in {"TSS200", "TSS1500"}}
            if matches:
                found.setdefault(row[0], set()).update(matches)
    return found, mismatches


def prepare(source, annotation, output, cohort):
    mapping, mismatches = promoters(annotation)
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        metadata = {}
        for line in stream:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                key, *values = next(csv.reader([line], delimiter="\t"))
                metadata.setdefault(key, []).append(values)
        table = pd.read_csv(stream, sep="\t", index_col=0, comment="!")
    samples = metadata["!Sample_geo_accession"][0]
    if list(table.columns) != samples or len(set(samples)) != len(samples) or table.index.has_duplicates:
        raise ValueError(f"GSE{cohort}: duplicate identifiers or inconsistent matrix column order")
    labels = ["" for _ in samples]
    hpv = ["" for _ in samples]
    for row in metadata["!Sample_characteristics_ch1"]:
        for i, field in enumerate(row):
            key, _, value = field.lower().partition(": ")
            if "disease stat" in key:
                labels[i] = value.replace(" (precancer)", "").strip()
            if "hpv" in key:
                hpv[i] = value.strip()
    keep = np.isin(labels, ["normal", "cin3"])
    y = np.asarray(labels)[keep] == "cin3"
    assert (len(samples), int(keep.sum()), int(y.sum())) == {"99511": (68, 64, 36), "46306": (44, 37, 17)}[cohort], Counter(labels)
    chips = [""] * len(samples)
    if cohort == "99511":
        for i, value in enumerate(metadata["!Sample_supplementary_file"][0]):
            chips[i] = re.search(r"(\d+)_R\d+C\d+", value).group(1)
    table = table.loc[table.index.str.startswith("cg"), keep]
    x = np.ascontiguousarray(table.to_numpy().T)
    assert np.nanmin(x) >= 0 and np.nanmax(x) <= 1
    ids = table.index.to_numpy(str)
    p = np.flatnonzero(np.isin(ids, list(mapping)))
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "X.npy", x)
    np.savez(output / "metadata.npz", y=y.astype(int), ids=ids, p=p,
             ch=np.asarray(chips)[keep], samples=np.asarray(samples)[keep])
    pd.DataFrame(dict(sample=samples, diagnosis=labels, hpv=hpv, chip=chips, included=keep)).to_csv(output / "samples.csv", index=False)
    pd.DataFrame([(ids[i], ";".join(sorted(mapping[ids[i]]))) for i in p], columns=["probe", "genes"]).to_csv(output / "promoters.csv", index=False)
    summary = dict(cohort=cohort, diagnosis_counts=Counter(labels), eligible=len(y), probes=len(ids),
                   missing=int(np.isnan(x).sum()), min=float(np.nanmin(x)), max=float(np.nanmax(x)),
                   duplicate_profiles=len(y)-len({hashlib.sha256(row.tobytes()).digest() for row in x}), chip_counts=Counter(np.asarray(chips)[keep]),
                   promoter_probes=len(p), represented_genes=sorted(set().union(*(mapping[ids[i]] for i in p))),
                   mismatched_annotation_rows=mismatches, matrix_sha256=digest(source),
                   annotation_sha256=digest(annotation), scale="GEO series matrix beta values, no inverse transform")
    (output / "audit.json").write_text(json.dumps(summary, indent=2))
    return summary
