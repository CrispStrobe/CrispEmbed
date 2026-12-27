"""Compare one exported model to PyTorch and exercise native document output."""

import argparse
import json
from pathlib import Path
import subprocess
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--extended", type=Path)
    args = parser.parse_args()
    probe = "سافر أحمد إلى القاهرة."
    trace = subprocess.check_output(
        [args.build / "test-crisp-ar", args.model, probe], text=True
    )
    ref = np.load(args.reference)
    lines = trace.splitlines()
    assert len(lines) == 3
    for name, line in zip(["hidden", "labels", "arcs"], lines):
        actual = np.fromstring(line, sep=" ")
        expected = ref[name].flatten()
        print(name, "max_abs", np.max(np.abs(actual - expected)))
        np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=1e-5)
    cmd = [args.build / "crisp-ar", "--model", args.model]
    if args.assets:
        cmd.extend(
            [
                "--diacritizer",
                args.assets / "ichkil.gguf",
                "--manifest",
                args.assets / "manifest.json",
                "--sha256",
                "357540af897af5dd2a0f7fc84518cc875c4481e3e566c30ca0a5043a52290f71",
            ]
        )
    text = probe + " ذهب الطلاب إلى المدرسة."
    d = json.loads(subprocess.check_output([*cmd, text]))
    tokens = d["tokens"]
    for t in tokens:
        assert text.encode()[t["start"] : t["end"]].decode() == t["text"]
    assert d["sentences"] == [[0, 5], [5, 10]]
    for a, b in d["sentences"]:
        roots = [i for i in range(a, b) if tokens[i]["head"] == i]
        assert len(roots) == 1
        for i in range(a, b):
            seen = set()
            while i != roots[0]:
                assert a <= i < b and i not in seen
                seen.add(i)
                i = tokens[i]["head"]
    print(
        [
            (t["text"], t["pos"], t["head"], t["dep"], t["lemma"], t["root"])
            for t in tokens
        ]
    )
    assert [t["head"] for t in tokens[:5]] == [0, 0, 3, 0, 0]
    assert [t["pos"] for t in tokens[:5]] == ["VERB", "PROPN", "ADP", "PROPN", "PUNCT"]
    assert [e["label"] for e in d["entities"][:2]] == ["PER", "LOC"]
    if args.assets:
        print(d["diacritized"])
        assert (
            d["diacritized"] != text
            and tokens[5]["analyses"]
            and tokens[5]["root"] == "ذ.ه.ب"
            and tokens[5]["lemma"] == "ذَهَب"
        )
    if args.extended:
        rich = json.loads(
            subprocess.check_output(
                [
                    args.build / "crisp-ar",
                    "--manifest",
                    args.extended / "manifest.json",
                    "--sha256",
                    "96b949981e76c0d2b4892ec7aac1f1e519813ac6d55d4e39303d94822df68050",
                    "وَبِكُتُبِهِمْ",
                ]
            )
        )
        token = rich["tokens"][0]
        assert token["root"] == "ك.ت.ب" and token["lemma"] == "كِتَاب"
        assert token["segments"] == ["وَ", "بِ", "كُتُبِ", "هِم"] and token["pattern"]
    print("Document checks passed")


if __name__ == "__main__":
    main()
