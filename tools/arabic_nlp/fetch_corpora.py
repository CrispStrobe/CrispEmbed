"""Fetch only the allowed training inputs. Use an empty working directory."""

import hashlib
from pathlib import Path
import shutil
import zipfile

import requests


def download(name, url):
    path = Path(name)
    if not path.exists():
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with path.with_suffix(".partial").open("wb") as f:
                shutil.copyfileobj(r.raw, f)
            path.with_suffix(".partial").rename(path)
    return path


def main():
    archive = download(
        "masaq.zip", "https://data.mendeley.com/public-api/zip/9yvrzxktmr/download/3"
    )
    with zipfile.ZipFile(archive) as z:
        (csv,) = [n for n in z.namelist() if n.endswith(".csv")]
        Path("masaq.csv").write_bytes(z.read(csv))
    download("ctan.zip", "https://mirrors.ctan.org/macros/unicodetex/latex/hadith.zip")
    download(
        "ara.bz2",
        "https://downloads.tatoeba.org/exports/per_language/ara/ara_sentences_detailed.tsv.bz2",
    )
    for part in ("train", "val", "test"):
        download(
            part + ".ner",
            "https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/resolve/f3b43f40dcef6ea30c46aee455ede12f8333601a/iahlt_ner_"
            + part
            + ".jsonl",
        )
    for book, sha in {
        "141230": "7ea96493787a82ec3ada25d18bf64303eac144e9a039a8e302ea537356e2d84a",
        "188001": "cb1942da433cf4f255ba56e4fc4864b4c3c360535df6602f42d0138d757913d5",
        "193574": "7ca6a36e03426dd3c8b5fdf907a3b49d2a2c0275cee6d8d4d7740ca18531d0e3",
    }.items():
        root = "https://archive.org/metadata/AAlexandrina-" + book
        response = requests.get(root, timeout=45)
        response.raise_for_status()
        filename = next(
            f["name"] for f in response.json()["files"] if f["name"].endswith(".pdf")
        )
        pdf = download(
            book + ".pdf", root.replace("metadata", "download") + "/" + filename
        )
        if hashlib.sha256(pdf.read_bytes()).hexdigest() != sha:
            raise ValueError(book)


if __name__ == "__main__":
    main()
