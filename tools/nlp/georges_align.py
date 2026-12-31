"""Generate review candidates across Georges 1843 and Lewis & Short 1879."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from latin_wsd import normalize

CHECKSUMS = {
    "config.json": "6300193cb75e01cf80c96decef7187dfb33094d97cc1490b7ead6ff134476e4e",
    "model.safetensors": "eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
}
PERSEUS = "933ba8fde0ef06823f69a130c95ba6f345ece3cb1603514b17972d1edd421d32"


def check(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected file {path}")
    return str(path)


def embeddings(folder, texts):
    import torch
    from transformers import BertModel, BertConfig
    from tokenizers import Tokenizer
    from safetensors.torch import load_file

    files = {k: check(folder / k, d) for k, d in CHECKSUMS.items()}
    torch.set_num_threads(2)
    model = BertModel(BertConfig.from_json_file(files["config.json"]))
    weights = load_file(files["model.safetensors"])
    weights.pop("embeddings.position_ids", None)
    model.load_state_dict(weights)
    model.eval()
    tok = Tokenizer.from_file(files["tokenizer.json"])
    tok.enable_truncation(max_length=128)
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    out = {}
    with torch.inference_mode():
        texts = sorted(set(texts), key=len)
        for i in range(0, len(texts), 32):
            batch = texts[i : i + 32]
            encoded = tok.encode_batch(batch)
            ids = torch.tensor([x.ids for x in encoded])
            mask = torch.tensor([x.attention_mask for x in encoded])
            values = model(ids, attention_mask=mask).last_hidden_state
            pooled = (values * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(
                dim=1, keepdim=True
            )
            out.update(zip(batch, torch.nn.functional.normalize(pooled).numpy()))
    return out


def english(path, keys):
    check(path, PERSEUS)
    # Pinned TEI has a local DTD declaration and one entryFree per line.
    with path.open(encoding="utf8") as f:
        for line in f:
            match = re.search(r'<entryFree [^>]*key="([^"]+)"', line)
            if not match or normalize(match[1]) not in keys:
                continue
            entry = ET.fromstring(
                line[line.index("<entryFree ") : line.index("</entryFree>") + 12]
            )
            pos = entry.findtext(".//pos", "").strip()
            tag = (
                "VERB"
                if pos.startswith("v.")
                else "ADJ"
                if pos.startswith("adj")
                else "ADV"
                if pos.startswith("adv")
                else ("PROPN" if match[1][0].isupper() else "NOUN")
                if entry.find(".//gen") is not None
                else "X"
            )
            parts = [normalize(s.text or "") for s in entry.findall(".//itype")]
            for sense in entry.iter("sense"):
                gloss = ", ".join(
                    "".join(i.itertext()).strip()
                    for i in sense.findall("hi[@rend='ital']")
                )
                if not gloss or not sense.get("id"):
                    continue
                yield dict(
                    lemma=normalize(match[1]),
                    pos=tag,
                    parts=parts,
                    inflection=" ".join(it.text or "" for it in entry.iter("itype")),
                    id=sense.get("id"),
                    definition=gloss,
                    citations=[
                        "".join(q.itertext())
                        for q in sense.iter("quote")
                        if q.get("lang") == "la"
                    ],
                )


def compatible(a, b):
    if a["pos"] != b["pos"] or a["pos"] == "X":
        return False
    if a["pos"] == "VERB":
        # The same spelling can encode two different conjugations.
        grammar = a.get("grammar", "")
        code = {"are": "1", "ire": "4", "ere": "2" if "ēre" in grammar else "3"}.get(
            normalize(grammar.split(",")[-1])
        )
        classes = re.findall(r"(?<!\d)[1-4](?!\d)", b.get("inflection", ""))
        if code and classes and code not in classes:
            return False
        if (
            b["parts"]
            and "atum" in normalize(grammar)
            and "atum" not in "".join(b["parts"])
            and not classes
        ):
            return False
    return True


def compare(s, other, vectors):
    left = {normalize(q) for q in s["citations"] if len(normalize(q)) >= 5}
    output = []
    for b in other:
        shared = left & {normalize(q) for q in b["citations"]}
        cosine = float(vectors[s["definition"]] @ vectors[b["definition"]])
        output.append(
            dict(
                georges=s["id"],
                lewis_short=b["id"],
                cosine=round(cosine, 5),
                shared_count=len(shared),
                status="candidate",
            )
        )
    return sorted(
        output, key=lambda x: (-x["shared_count"], -x["cosine"], x["lewis_short"])
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("entries", type=Path)
    p.add_argument("tei", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--include-ocr", action="store_true")
    args = p.parse_args()
    pairs = []
    with args.entries.open(encoding="utf8") as f:
        for line in f:
            a = json.loads(line)
            for s in a["senses"]:
                if s.get("reviewed") or args.include_ocr:
                    pairs.append((a, s))
    ls = defaultdict(list)
    for b in english(args.tei, {normalize(a["lemma"]) for a, s in pairs}):
        ls[b["lemma"]].append(b)
    jobs = []
    texts = set()
    for a, s in pairs:
        matches = [b for b in ls[normalize(a["lemma"])] if compatible(a, b)]
        if matches:
            jobs.append((s, matches))
            texts.add(s["definition"])
            texts.update(b["definition"] for b in matches)
    vectors = embeddings(args.model, texts)
    for s, matches in jobs:
        for link in compare(s, matches, vectors)[:3]:
            print(json.dumps(link))


if __name__ == "__main__":
    main()
