# cervical-methylation

This repository reproduces the computational analyses for *Compact DNA Methylation Panels for Cervical Precancer Classification*. It compares unrestricted and tumour-suppressor promoter searches, tests discrimination under within-chip permutation, and evaluates synthetic augmentation and simulated input perturbations.

## Repository structure

- scripts/download_data.py and scripts/data.py download, validate and prepare the GEO inputs.
- scripts/run_revisions.py runs nested cross-validation, the full-pipeline permutation test and augmentation. scripts/nested.py, scripts/augmentation.py and scripts/report.py implement the analyses and summaries.
- scripts/run_lda_permutation.py and scripts/run_archive_transfer.py reproduce the secondary permutation analyses.
- scripts/calculate_classification_metrics.py, scripts/verify_geo_scale.py and scripts/verify_outputs.py calculate and check manuscript results. scripts/test_*.py contain targeted tests.
- config.json records the file paths, input hashes, worker default and permutation seed. requirements.txt pins the computational environment.

## Environment and reproduction

Use 64-bit Python 3.10.11 and a full Git clone. The reference environment was Windows. The commands below use PowerShell. On Linux or macOS, use .venv/bin/python in place of the Windows Python path. Model fitting uses CPU workers with single-threaded numerical libraries. Reduce --workers if necessary on a machine with less memory. The full nested permutation analysis can take tens of minutes or longer and resumes from completed checkpoints.

~~~powershell
git clone https://github.com/manavdhamecha77/cervical-methylation.git
cd cervical-methylation
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt

& $py scripts/download_data.py
& $py scripts/run_revisions.py --stage nested --cohort 46306
& $py scripts/run_revisions.py --stage all --cohort 99511 --workers 4 --n-permutations 99
& $py scripts/run_lda_permutation.py
& $py scripts/run_archive_transfer.py
& $py scripts/verify_geo_scale.py
& $py scripts/calculate_classification_metrics.py
& $py scripts/verify_outputs.py
& $py -m unittest discover -s scripts -p 'test_*.py' -v
~~~

The downloader fetches and checksums the [GSE99511](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE99511) and [GSE46306](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE46306) series matrices and the GSE46306 supplementary matrix. Preprocessing retains 64 GSE99511 participants and the strict 37-participant GSE46306 cohort. The archived external transfer comparison uses fixed predictions from commit 9ff91d37d0dd2fdcd87d52278eebaefb10c36dbd, which is why it requires the original Git history.

Outputs appear under results/reproduction, grouped by accession. The cohort directories contain out-of-fold predictions, panels, uncertainty estimates and sensitivity summaries. The GSE99511 directory also contains augmentation results and both permutation analyses. The cmpb subdirectory contains the joint-search classification metrics and intervals. Reuse the same output directory to resume a run. If inputs, dependencies or experiment code change, use a fresh directory before starting the analysis again.

The five outer split seeds are 100–104. The inner seed is 2030 plus five times the zero-based repetition index plus the fold index. The full-pipeline test uses 99 draws and seed 139051. The separate LDA test uses 999 draws with seeds 1–999. The archived transfer test uses seed 2026 and 1,000,000 draws. Augmentation uses seeds 0–2, and the participant bootstrap uses seed 104 and 10,000 draws.
