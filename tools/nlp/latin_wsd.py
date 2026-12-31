"""Offline Latin BERT citation index and Lewis & Short section predictions."""

import argparse
from collections import defaultdict, Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

import numpy as np

FILES = {
    "model.safetensors": "7e7e7e2363bdb5c1f045d600bcc1cc1dc94ced98e67df94e24298398c88c2794",
    "config.json": "0a8ff8fc4abcfbfc688b1162a996190b341f3e6ff9430ef904c891abc2f0acd2",
    "tokenizer.json": "1fa6d3ba04a11a00436a9f218ceb23352a92f4e01522a02789b878b5a0820dc9",
    "latin.sense.data": "4451e4e3536e2d7471260a990039749ba506a36263f1dc277a786e13a50b4709",
}


def verified(root, name):
    path = root / name
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b""):
            digest.update(block)
    if digest.hexdigest() != FILES[name]:
        raise ValueError(f"Unexpected SHA256 for {name}")
    return str(path)


@lru_cache(maxsize=1)
def encoder(root):
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers import BertConfig, BertModel

    torch.set_num_threads(3)
    tokenizer = Tokenizer.from_file(verified(root, "tokenizer.json"))
    model = BertModel(
        BertConfig.from_json_file(verified(root, "config.json")),
        add_pooling_layer=False,
    )
    state = load_file(verified(root, "model.safetensors"))
    model.load_state_dict(
        {
            k[5:]: v
            for k, v in state.items()
            if k.startswith("bert.")
            and not k.startswith("bert.pooler.")
            and not k.endswith("position_ids")
        }
    )
    model.eval()

    def ids(s):
        return tokenizer.encode(s.strip() + " ", add_special_tokens=False).ids

    return model, ids


def encode(root, contexts):
    import torch

    model, ids = encoder(root)
    items = []
    for i, (left, word, right) in enumerate(contexts):
        a, b, c = ids(left)[-32:], ids(word), ids(right)[:32]
        if not b or len(b) > 32:
            raise ValueError("Invalid target length")
        items.append(([2] + a + b + c + [3], len(a) + 1, len(b), i))
    items.sort(key=lambda t: len(t[0]))
    vectors = np.empty((len(items), 768), dtype=np.float32)
    with torch.inference_mode():
        for j in range(0, len(items), 32):
            batch = items[j : j + 32]
            width = len(batch[-1][0])
            tokens = torch.tensor([x + [0] * (width - len(x)) for x, *_ in batch])
            out = model(tokens, attention_mask=tokens.ne(0)).last_hidden_state
            for row, (_, start, length, i) in zip(out, batch):
                vectors[i] = row[start : start + length].mean(0).numpy()
            if j % 1024 == 0:
                print(j, "/", len(items), file=sys.stderr)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def citations(root):
    path = Path(verified(root, "latin.sense.data"))
    return [line.split("\t") for line in path.read_text().splitlines()]


MODEL = "latin-bert-ls-v1"
MIN_GAP = 0.02


def normalize(s):
    return "".join(
        c for c in unicodedata.normalize("NFD", s.lower()) if c.isalpha()
    ).translate(str.maketrans("vj", "ui"))


def group(row):
    return normalize("".join(row[2:]))


def fold(row):
    return int.from_bytes(hashlib.sha256(group(row).encode()).digest()[:4], "big") % 5


def index(rows):
    by_key = defaultdict(list)
    seen = defaultdict(set)
    for row in rows:
        seen[row[0], group(row)].add(row[1])
    for i, row in enumerate(rows):
        labels = seen[row[0], group(row)]
        if len(labels) == 1:
            by_key[row[0]].append(i)
            labels.clear()
    return by_key


def score(train, queries, vectors, labels):
    centers = []
    for label in ("I", "II"):
        ids = [i for i in train if labels[i] == label]
        if len(ids) < 3:
            return [("", 0.0)] * len(queries)
        center = vectors[ids].mean(axis=0)
        centers.append(center / np.linalg.norm(center))
    return [
        ("I" if gap > 0 else "II", float(abs(gap)))
        for gap in queries @ (centers[0] - centers[1])
    ]


def evaluate(rows, vectors):
    counts = Counter()
    labels = [r[1] for r in rows]
    for ids in index(rows).values():
        for f in range(5):
            train = [i for i in ids if fold(rows[i]) != f]
            test = [i for i in ids if fold(rows[i]) == f]
            predictions = score(train, vectors[test], vectors, labels)
            for i, (pred, gap) in zip(test, predictions):
                if not pred:
                    continue
                actual = labels[i]
                same = [
                    j for j in train if normalize(rows[j][3]) == normalize(rows[i][3])
                ]

                def majority(pool):
                    return (
                        "I"
                        if sum(labels[j] == "I" for j in pool) * 2 >= len(pool)
                        else "II"
                    )

                counts["tested"] += 1
                counts["majority_correct"] += majority(train) == actual
                counts["surface_correct"] += majority(same or train) == actual
                counts["bert_correct"] += pred == actual
                if gap >= MIN_GAP:
                    counts["suggested"] += 1
                    counts["suggested_correct"] += pred == actual
                    counts["matched_surface_correct"] += (
                        majority(same or train) == actual
                    )
    return counts


def target(text, token):
    start, end = token["start"], token["end"]
    raw = text.encode()
    if not (type(start) is int and type(end) is int and 0 <= start < end <= len(raw)):
        raise ValueError("Invalid UTF-8 byte range")
    left, word, right = (
        raw[:start].decode(),
        raw[start:end].decode(),
        raw[end:].decode(),
    )
    if (
        word != token["text"]
        or not word.isalpha()
        or left[-1:].isalpha()
        or right[:1].isalpha()
    ):
        raise ValueError("Expected an exact whole word")
    return left, word, right


def predictor(root, rows, vectors):
    inventory = index(rows)
    labels = [r[1] for r in rows]
    keys = defaultdict(list)
    for k in inventory:
        keys[normalize(k)].append(k)

    def predict(request):
        text, tokens = request["text"], request["tokens"]
        if len(tokens) > 256 or len(text) > 16384:
            raise ValueError("Sentence too long")
        jobs = []
        for t in tokens:
            matches = keys.get(normalize(t["lemma"]), [])
            if len(matches) != 1 or not t["lemma"].isalpha():
                continue
            jobs.append((t, matches[0], target(text, t)))
        results = []
        if jobs:
            queries = encode(root, [c for _, _, c in jobs])
            for (t, k, _), query in zip(jobs, queries):
                section, gap = score(inventory[k], query[None], vectors, labels)[0]
                if gap >= MIN_GAP:
                    results.append(
                        {
                            **{
                                field: t[field]
                                for field in ("start", "end", "text", "lemma")
                            },
                            "key": k,
                            "section": section,
                            "gap": gap,
                        }
                    )
        return {"model": MODEL, "source": "lewis-short", "results": results}

    return predict


def serve(predict, origin, georges=None):
    handlers = {"/v1/latin-senses": predict, "/v1/georges": georges}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "POST")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def handle_request(self):
            if (
                handlers.get(self.path) is None
                or self.headers.get("Host") != "127.0.0.1:8766"
                or self.headers.get("Origin", origin) != origin
            ):
                return self.send_error(403)
            if self.command == "OPTIONS":
                return self.reply(200, {})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if (
                    not 0 < size <= 131072
                    or self.headers.get_content_type() != "application/json"
                ):
                    return self.send_error(400)
                response = handlers[self.path](json.loads(self.rfile.read(size)))
            except (TypeError, ValueError, KeyError, AttributeError):
                return self.reply(400, {"error": "Invalid sentence or target"})
            self.reply(200, response)

        do_OPTIONS = do_POST = handle_request

    HTTPServer(("127.0.0.1", 8766), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "evaluate", "predict", "serve"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--origin", default="https://crispstrobe.github.io")
    parser.add_argument(
        "--georges", type=Path, help="Additional Georges citation index (.npz)"
    )
    args = parser.parse_args()
    root = args.root
    rows = citations(root)
    cache = root / "latin-bert-v1.npy"
    if args.action == "prepare":
        np.save(cache, encode(root, [r[2:] for r in rows]))
        return
    vectors = np.load(cache, allow_pickle=False)
    if vectors.shape != (len(rows), 768) or not np.isfinite(vectors).all():
        raise ValueError("Invalid index. Run prepare again.")
    if args.action == "evaluate":
        print(json.dumps(evaluate(rows, vectors), indent=2))
    elif args.action == "serve":
        optional = None
        if args.georges:
            from georges import load_predictor

            optional = load_predictor(root, args.georges)
        serve(predictor(root, rows, vectors), args.origin, optional)
    else:
        print(json.dumps(predictor(root, rows, vectors)(json.load(sys.stdin))))


if __name__ == "__main__":
    main()
