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

## Reproduce

Use 64-bit Python 3.10.11. The reference environment is Windows; on Linux or macOS replace `\.venv\Scripts\python.exe` with `.venv/bin/python`. The complete permutation and augmentation stages can take a long time. Results and checkpoints are written to ignored `results/reproduction/` and can be resumed there.

~~~powershell
git clone https://github.com/manavdhamecha77/cervical-methylation.git
cd cervical-methylation
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
$env:PYTHONPATH = (Join-Path $PWD 'src')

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

The downloader verifies the GEO series matrices and GSE46306 supplementary matrix against recorded SHA-256 hashes. Preprocessing retains 64 GSE99511 participants and the strict 37-participant GSE46306 cohort. The transfer permutation uses fixed predictions recovered from the original Git commit. Dataset links: [GSE99511](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE99511) and [GSE46306](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE46306).

Five outer split seeds are 100–104. Inner selection seeds are 2030 plus five times the zero-based repetition index plus the fold index. The full-pipeline permutation uses 99 draws and seed 139051. The LDA permutation uses 999 draws with seeds 1–999. The archived transfer permutation uses seed 2026 and 1,000,000 draws. Augmentation uses seeds 0–2; the participant-cluster bootstrap uses seed 104 and 10,000 draws. CIN3 is the positive class. Metric estimates average five repetition-level values; confidence intervals resample participants within class and retain each participant’s repeated predictions together.

Only scripts, configuration and dependencies are versioned. Downloaded datasets and generated results are reproducible and excluded by `.gitignore`.
