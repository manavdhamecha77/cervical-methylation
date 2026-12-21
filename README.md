# cervical-methylation

Reproducible analyses for *Compact DNA Methylation Panels for Cervical Precancer Classification*. The workflow evaluates unrestricted and tumour-suppressor promoter searches on GSE99511 and GSE46306, with nested cross-validation, within-chip permutations, augmentation, perturbation analyses and participant-clustered confidence intervals.

## Structure

- `dataset/`: verified GEO downloads.
- `src/cervical_methylation/`: preprocessing, model selection, augmentation and reporting functions.
- `experiments/`: nested analysis, permutation and archived transfer entry points.
- `evaluation/`: classification metrics and result verification.
- `tests/`: targeted unit and output-consistency tests.
- `config.json`: source paths, SHA-256 hashes, worker default and permutation seed.
- `requirements.txt`: pinned Python dependencies.

## Data

| GEO accession | Analysis cohort | Normal | CIN3 |
| --- | --- | ---: | ---: |
| [GSE99511](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE99511) | Primary, 64 participants | 28 | 36 |
| [GSE46306](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE46306) | Strict secondary cohort, 37 participants | 20 | 17 |

The downloader retrieves the two GEO series matrices and the GSE46306 supplementary matrix into `data/geo/`. It checks the inputs against their recorded SHA-256 hashes.

## Setup

Use a full Git clone and 64-bit Python 3.10.11, the reference environment. Run the commands from the repository root. The setup below uses PowerShell on Windows.

~~~powershell
git clone https://github.com/manavdhamecha77/cervical-methylation.git
cd cervical-methylation
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
$env:PYTHONPATH = (Join-Path $PWD 'src')
~~~

For Bash on Linux or macOS, set `py=.venv/bin/python` and `export PYTHONPATH="$PWD/src"` after creating the environment. Replace `& $py` with `"$py"` in the commands and install the same `requirements.txt`.

## Reproduce the analyses

~~~powershell
& $py dataset/download_geo.py
& $py experiments/run_revisions.py --stage nested --cohort 46306
& $py experiments/run_revisions.py --stage all --cohort 99511 --workers 4 --n-permutations 99
& $py experiments/run_lda_permutation.py
& $py experiments/run_archive_transfer.py
& $py evaluation/verify_geo_scale.py
& $py evaluation/calculate_classification_metrics.py
& $py evaluation/verify_outputs.py
& $py -m unittest discover -s tests -p 'test_*.py' -v
~~~

The GSE99511 `all` stage runs nested cross-validation, augmentation and the 99-draw full-pipeline permutation. The LDA command runs a separate 999-draw analysis. The archived transfer command retrieves fixed predictions from Git history, which requires the full clone. Reduce `--workers` if needed to limit memory use. Repeat the same command to resume from completed checkpoints. If the inputs, code or dependency versions change, start with a fresh output directory.

## Outputs

| Path under `results/reproduction/` | Contents |
| --- | --- |
| `99511/`, `46306/` | Out-of-fold predictions, selected panels, fold metrics and analysis summaries |
| `99511/` | Augmentation tables and full-pipeline and LDA permutation outputs |
| `cmpb/` | Classification metrics, per-repetition estimates and conditional 95% confidence intervals |
| `external_permutation.csv` | Archived transfer permutation result |
| `verification.json` | Cohort counts, prediction coverage and output consistency checks |

To extract the classification tables from existing predictions, run `evaluation/calculate_classification_metrics.py` with `--results` pointing to the directory containing `99511/` and `46306/` and `--output` pointing to the desired output directory. The script treats CIN3 as positive and reports precision, sensitivity, specificity, balanced accuracy and F1. Undefined precision and F1 are set to zero. Point estimates average five repetition-level metrics. The intervals condition on the saved predictions and resample participants within class, keeping their repeated predictions together.

## Random seeds

Outer splits use seeds 100–104. Inner selection uses `2030 + 5 * repetition + fold`, with zero-based indices. The full-pipeline permutation uses seed 139051, LDA uses seeds 1–999, and archived transfer uses seed 2026 for 1,000,000 draws. Augmentation uses seeds 0–2. The participant bootstrap uses seed 104 for 10,000 draws.

Only scripts, configuration and dependencies are versioned. Downloaded datasets and generated results are reproducible and excluded by `.gitignore`.
