"""Download and verify the exact GEO inputs used by the experiments."""
import gzip
import json
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

from cervical_methylation.data import digest

ROOT = Path(__file__).resolve().parents[1]
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series"
SERIES = {
    "99511": "GSE99nnn/GSE99511/matrix/GSE99511_series_matrix.txt.gz",
    "46306": "GSE46nnn/GSE46306/matrix/GSE46306_series_matrix.txt.gz",
}
SUPPLEMENT = "GSE46nnn/GSE46306/suppl/GSE46306_Matrix_processed2.txt.gz"
SUPPLEMENT_SHA256 = "f970b8c8688b8ea7318319b9e38e03e2d117494928b3dc150810ad220346d883"


def fetch(relative, target, expected):
    if target.is_file():
        check(target, expected)
        print(f"Verified {target.relative_to(ROOT)}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    print(f"Downloading {relative}", flush=True)
    request = Request(f"{GEO}/{relative}", headers={"User-Agent": "cervical-methylation reproduction"})
    with urlopen(request, timeout=120) as response, part.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    check(part, expected)
    part.replace(target)


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def main():
    config = json.loads((ROOT / "config.json").read_text())
    for series, filename in config["matrices"].items():
        fetch(SERIES[series], ROOT / filename, config["matrix_sha256"][series])
    annotation = ROOT / config["annotation"]
    if not annotation.is_file():
        archive = annotation.with_suffix(annotation.suffix + ".gz")
        fetch(SUPPLEMENT, archive, SUPPLEMENT_SHA256)
        part = annotation.with_suffix(annotation.suffix + ".part")
        with gzip.open(archive, "rb") as source, part.open("wb") as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)
        check(part, config["annotation_sha256"])
        part.replace(annotation)
    check(annotation, config["annotation_sha256"])
    print(f"Verified {annotation.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
