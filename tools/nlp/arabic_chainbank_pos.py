"""Load lexical UPOS candidates from the CC BY 4.0 Arabic ChainBank 1.3 CSV.

Credit: Reham Marzouk, Sondos Krouna and Nizar Habash, using Camel Morph
MSA v1.0 from NYU Abu Dhabi. Candidate sets describe headwords in a lexicon
and do not resolve contextual POS or token boundaries.
"""

from collections import defaultdict
import csv
import hashlib
import io
from pathlib import Path
import re
import unicodedata


REVISION = "d41ab8a7bbb7b9573c3000c7aee7ecc177c6a5a5"
SOURCE = (
    f"https://raw.githubusercontent.com/CAMeL-Lab/ArabicChainBank/{REVISION}/"
    "chainbank/chainbank_v1.3.csv"
)
SHA256 = "bcf3a4f15f7ea5edba24ade243196ecd04dd3b80afaadaaf80464571e6e38e7c"
_POS = {"adj": "ADJ", "adj_comp": "ADJ", "noun": "NOUN", "verb": "VERB"}
_MARKS = str.maketrans("", "", "\u0640\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0670")
_ORDINAL = re.compile(r"_[0-9]+$")


def bare(spelling: str) -> str:
    """Remove vowel marks and tatweel, retaining alef and hamza identities."""
    return unicodedata.normalize("NFC", spelling).translate(_MARKS)


def load(path: Path = Path("ar.chainbank.csv")) -> dict[str, set[str]]:
    """Return all clear UPOS candidates for each bare spelling.

    A present spelling with an empty set has an unresolved source POS and
    should abstain. A missing spelling was absent from the source headwords.
    """
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"Arabic ChainBank 1.3 CSV checksum mismatch: {path}")

    candidates = defaultdict(set)
    unresolved = set()
    with io.StringIO(data.decode("utf-8-sig"), newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"LEMMA_Ar", "POS", "DER_CLASS", "GLOSS"}.issubset(rows.fieldnames or ()):
            raise ValueError("Arabic ChainBank CSV is missing a required column")
        for row in rows:
            spelling = bare(_ORDINAL.sub("", row["LEMMA_Ar"].strip()))
            if not spelling:
                continue
            pos = _POS.get(row["POS"])
            if pos is None or row["DER_CLASS"] in ("n_prop", "(*)verb") or "hypothetical" in row["GLOSS"].casefold():
                unresolved.add(spelling)
            else:
                candidates[spelling].add(pos)

    candidates.update((spelling, set()) for spelling in unresolved)
    return dict(candidates)
