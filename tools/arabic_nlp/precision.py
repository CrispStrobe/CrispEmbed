"""Portable CPU sweep against independent PyTorch logits and decoded trees."""

from pathlib import Path
import argparse
import hashlib
import itertools
import json
import shutil
import subprocess as sp
import tempfile
import numpy as np
import torch
from gguf import GGUFReader, GGUFWriter
from train import features, Model, examples, NER, REL, POS

HERE = Path(__file__).parent
BARS = {"f32": 0.99, "f16": 0.98, "q8_0": 0.97, "q4_k": 0.94}


def decode(labels, arcs, words, language="ar", has_ner=True):
    n = len(words)
    root = int((labels[:, 16] - labels[:, 17:28].max(axis=1)).argmax())
    heads = [-1] * n
    heads[root] = root
    connected = [root]
    while len(connected) < n:
        _, dep, head = max(
            ((arcs[i, j], i, j) for i in range(n) if heads[i] < 0 for j in connected),
            key=lambda item: (item[0], -item[1]),
        )
        heads[dep] = head
        connected.append(dep)
    result = []
    for i, (scores, w) in enumerate(zip(labels, words)):
        pos = POS[scores[:16].argmax()]
        punctuation = '.!?؟۔…»”’")]},،؛:«([{-;'
        if language == "grc":
            punctuation += "··;"
        elif language == "he":
            punctuation += "׃־"
        if len(w) == 1 and w in punctuation:
            pos = "PUNCT"
        if w[0].isdecimal():
            pos = "NUM"
        ner = NER[scores[28:].argmax()] if has_ner and pos != "PUNCT" else "O"
        rel = "root" if i == root else REL[1 + scores[17:28].argmax()]
        result.append((pos, rel, heads[i], ner))
    return result


def dump(path, source, words, language="ar"):
    reader = GGUFReader(str(source))
    ner_field = reader.get_field("crisp_nlp_v2.ner")
    has_ner = ner_field is None or bool(ner_field.parts[ner_field.data[0]][0])
    weights = {p.name: torch.from_numpy(p.data.copy()) for p in reader.tensors}
    v2 = "mixer.weight" in weights
    if v2:
        import fit

        net = fit.Model(weights["encoder.weight"].shape[1]).eval()
    else:
        net = Model(weights["encoder.weight"].shape[0])
    net.load_state_dict(weights)
    writer = GGUFWriter(str(path), "crisp_ar_ref")
    gold = []
    for i, row in enumerate(words):
        with torch.no_grad():
            if v2:
                values = net(
                    fit.features(row, language)[None], torch.tensor([len(row)])
                )
                h, y, a = [v[0].numpy() for v in values]
            else:
                h, y, a = [v.numpy() for v in net(features(row))]
        gold.append(decode(y, a, row, language, has_ner))
        for key, data in {
            "hidden": h,
            "arcs": a,
            "pos": y[:, :16],
            "relation": y[:, 16:28],
            "ner": y[:, 28:],
        }.items():
            writer.add_tensor(f"{i}.{key}", np.ascontiguousarray(data))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return gold


def compare(build, path, ref, words, gold, language="ar"):
    text = "".join(" ".join(row) + "\n" for row in words)
    lines = sp.check_output(
        [build / "crispembed-diff-arabic", path, ref, language], input=text, text=True
    ).splitlines()
    scores = {}
    matches = []
    for line in lines:
        if line.startswith("{"):
            d = json.loads(line)
            entities = {e["start"]: e["label"] for e in d["entities"]}
            tags = [
                (t["pos"], t["dep"], t["head"], entities.get(t["start"], "O"))
                for t in d["tokens"]
            ]
            assert [t["text"] for t in d["tokens"]] == words[len(matches)]
            matches.append([a == b for a, b in zip(tags, gold[len(matches)])])
        else:
            case, key, cos, err, rnorm, norm = line.split()
            item = scores.setdefault(
                key, dict(min_cos=2, max_abs=0, max_ref_norm=0, max_native_norm=0)
            )
            if float(cos) < item["min_cos"]:
                item.update(min_cos=float(cos), worst_row_case=int(case))
            item["max_abs"] = max(item["max_abs"], float(err))
            item["max_ref_norm"] = max(item["max_ref_norm"], float(rnorm))
            item["max_native_norm"] = max(item["max_native_norm"], float(norm))
    assert (
        len(matches) == len(words) and len(scores) == 5 and len(lines) == 6 * len(words)
    )
    return dict(
        stages=scores,
        minimum=min(v["min_cos"] for k, v in scores.items() if k != "hidden"),
        strict=all(
            v["min_cos"] >= 0.99999 and v["max_abs"] <= 0.002 for v in scores.values()
        ),
        exact_sentences=sum(map(all, matches)),
        exact_tokens=sum(map(sum, matches)),
        changed=[i for i, m in enumerate(matches) if not all(m)],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    words = [e[0] for e in examples(HERE / "seed.txt")] + [
        r.split() for r in (HERE / "panel.txt").read_text().splitlines()
    ]
    result = {
        "sentences": len(words),
        "tokens": sum(map(len, words)),
        "trials": {},
        "published": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "ref.gguf"
        for size in ["sm", "md", "lg"]:
            src = args.models / f"ar_core_{size}.gguf"
            gold = dump(ref, src, words)
            for precision, bar in BARS.items():
                stem = f"ar_core_{size}-{precision}"
                trials = []
                recipes = list(
                    itertools.product(
                        ["", "f16"], repeat=3 if precision.startswith("q") else 0
                    )
                )
                if precision == "q4_k":
                    recipes.extend(
                        ("", x, y)
                        for x, y in itertools.product(["", "f16", "q8_0"], repeat=2)
                        if "q8_0" in (x, y)
                    )
                for flags in recipes:
                    if flags and all(flags):
                        continue
                    keep = {
                        name + ".weight": kind
                        for kind, name in zip(flags, ["encoder", "labels", "arc"])
                        if kind
                    }
                    path = Path(tmp) / (stem + str(len(trials)) + ".gguf")
                    if precision == "f32":
                        shutil.copyfile(src, path)
                    else:
                        cmd = [args.build / "crispembed-quantize", src, path, precision]
                        for name in keep:
                            cmd.extend(["--tensor-type", name + "=" + keep[name]])
                        sp.run(cmd, check=True, stdout=sp.DEVNULL)
                    types = {
                        p.name: p.tensor_type.name
                        for p in GGUFReader(str(path)).tensors
                    }
                    trial = compare(args.build, path, ref, words, gold)
                    trial.update(
                        keep=keep,
                        types=types,
                        bytes=path.stat().st_size,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                    trials.append(trial)
                result["trials"][stem] = trials
                valid = [
                    t
                    for t in trials
                    if t["minimum"] > bar
                    and (
                        not precision.startswith("q")
                        or t["types"]["encoder.weight"] == precision.upper()
                    )
                ]
                if not valid:
                    print(stem, "rejected", trials[0]["minimum"], flush=True)
                    continue
                chosen = max(
                    valid, key=lambda t: (t["exact_tokens"], -t["bytes"], t["minimum"])
                )
                index = trials.index(chosen)
                result["published"][stem] = index
                shutil.copyfile(
                    Path(tmp) / (stem + str(index) + ".gguf"),
                    args.out / (stem + ".gguf"),
                )
                print(
                    stem,
                    chosen["minimum"],
                    chosen["exact_tokens"],
                    chosen["types"],
                    flush=True,
                )
    (args.out / "precision.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
