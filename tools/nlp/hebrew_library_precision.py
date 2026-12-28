"""Measure native F32-to-release drift on both spellings of Ruth."""

import json
from pathlib import Path

from eval_v3 import predict
from hebrew_library_fit import SEEDS
from report_refinement import check, digest, read


def measure(binary, folder, run, rows):
    reference = folder / "he-f32.gguf"
    exported = folder / ("he-q8.gguf" if run["q8"] == run["selected_precision"]
                         else "he_v3_md-mixed.gguf")
    check(digest(reference) == run["f32"]["sha256"]
          and digest(exported) == run["selected_precision"]["sha256"], "wrong export")
    stats = {"reference": digest(reference), "release": digest(exported)}
    for view, col in (("bare", 1), ("pointed", 2)):
        payload = "".join(" ".join(row[col]) + "\n" for row in rows).encode("utf-8")
        gold = [r[3] for r in rows]
        before, after = [predict(binary, model, "he", payload, gold)[0]
                         for model in (reference, exported)]
        pairs = [(old, new, tag) for a, b, g in zip(before, after, gold, strict=True)
                 for old, new, tag in zip(a, b, g, strict=True)]
        stats[view] = dict(
            words=len(pairs), changes=sum(a != b for a, b, _ in pairs),
            scored=sum(t is not None for _, _, t in pairs),
            f32_correct=sum(a == t for a, _, t in pairs),
            release_correct=sum(b == t for _, b, t in pairs),
            fixed=sum(a != t and b == t for a, b, t in pairs),
            broken=sum(a == t and b != t for a, b, t in pairs))
    return stats


def main():
    report = read(Path("hebrew-library.json"))
    path = Path("he.library-dev.jsonl")
    check(digest(path) == report["sources"]["sha256"]["dev"], "wrong Ruth partition")
    dev = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
    result = {str(seed): measure(Path("build/eval-crisp-ar"), Path(str(seed)),
                                 report["training"][str(seed)], dev) for seed in SEEDS}
    Path("hebrew-library-precision.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
