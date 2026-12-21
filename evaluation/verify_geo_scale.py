"""Compare the deposited GSE46306 values and supplementary sample grouping."""
import csv
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/reproduction"


def compare():
    with gzip.open(ROOT / "data/geo/46306.gz","rt") as stream:
        for text in stream:
            if text.startswith("!Sample_title"):
                titles = next(csv.reader([text], delimiter="\t"))[1:]
            if text.startswith("!series_matrix_table_begin"):
                break
        geo = pd.read_csv(stream, sep="\t", index_col=0, comment="!")
    with (ROOT / "data/geo/GSE46306_Matrix_processed2.txt").open(encoding="latin1") as stream:
        rows = csv.reader(stream, delimiter="\t")
        names, groups = next(rows), next(rows)
        mapping = {}
        for gsm, title in zip(geo.columns, titles):
            indices = [i for i, name in enumerate(names) if name.isdigit() and re.search(r"(?<!\d)" + name + r"(?!\d)", title)]
            if len(indices) != 1:
                raise ValueError(f"Supplemental sample ID mapping for {gsm} is ambiguous")
            mapping[gsm] = indices[0]
        assert len(set(mapping.values())) == len(geo.columns)
        sampled = {}
        stored_control_means = {}
        for row in rows:
            if row[0] in geo.index:
                sampled[row[0]] = [row[i] for i in mapping.values()]
                stored_control_means[row[0]] = float(row[7].replace(",", "."))
            if len(sampled) == 5000:
                break
    archive = pd.DataFrame.from_dict(sampled, orient="index", columns=mapping, dtype=float)
    paired = geo.loc[archive.index, archive.columns].to_numpy()
    raw = archive.to_numpy()
    controls = [gsm for gsm, i in mapping.items() if groups[i] == "g0"]
    stored = pd.Series(stored_control_means).reindex(archive.index).to_numpy()
    transformed_mean = np.arcsin(np.sqrt(archive[controls].to_numpy())).mean(axis=1)
    untransformed_mean = archive[controls].mean(axis=1)
    profile = dict(median_transformed_control_mean_error=float(np.nanmedian(np.abs(stored-transformed_mean))),
                   median_untransformed_control_mean_error=float(np.nanmedian(np.abs(stored-untransformed_mean))),matched_samples=len(mapping), matched_probes_compared=len(sampled),
                   median_absolute_identity_difference=float(np.nanmedian(np.abs(paired-raw))),
                   max_absolute_identity_difference=float(np.nanmax(np.abs(paired-raw))),
                   median_absolute_inverse_difference=float(np.nanmedian(np.abs(paired-np.sin(raw)**2))),
                   deposited_range=[float(geo.min().min()),float(geo.max().max())],
                   inverse_range=[float(np.sin(geo.min().min())**2),float(np.sin(geo.max().max())**2)],
                   supplementary_groups=Counter(groups[i] for i in mapping.values()),
                   missing_diagnosis_sample="GSM1128506",
                   resolved_source_id=names[mapping["GSM1128506"]],
                   resolved_source_group=groups[mapping["GSM1128506"]])
    assert profile["max_absolute_identity_difference"] == 0
    assert profile["supplementary_groups"] == {"g0":20,"g1":18,"g2":6}
    assert profile["resolved_source_group"] == "g1"
    out = OUT / "46306"
    (out / "scale_and_resolution.json").write_text(json.dumps(profile,indent=2),encoding="utf-8")
    pd.DataFrame([dict(sample=g,z_title=t,supplementary_id=names[mapping[g]],group=groups[mapping[g]])
                  for g,t in zip(geo.columns,titles)]).to_csv(out / "supplementary_sample_alignment.csv",index=False)
    print(profile)


if __name__ == "__main__":
    compare()
