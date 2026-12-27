"""Cross-check the small F16 character variant against the published Latin Q8."""

import json
from pathlib import Path
import subprocess

from eval_spans import evaluate, metrics, total
from eval_v3 import predict
from paired_pos import compare
from pos_audit import inputs
from precision_v3 import CASES
from prepare_ud import MANIFEST
from report_latin_editions import score
from report_refinement import check, digest, read
from transfer_pos import SOURCES, inputs as raw_inputs


def main():
    report = read(Path("result.json"))
    run = report["training"]["names"]
    precision = read(Path("precision.json"))
    checkpoint = Path("names/final.pt")
    q8 = Path("names/la-q8.gguf")
    binary = Path("build/eval-crisp-ar")
    mixed = Path("names/la_v3_editions-mixed.gguf")
    check(digest(checkpoint) == run["weights"] == precision["weights"], "unexpected parent")
    check(digest(q8) == run["precision"]["q8"]["sha256"] == precision["models"]["q8"]["sha256"],
          "wrong Q8")
    keep = [arg for key in CASES["character"] for arg in ("--tensor-type", key + "=f16")]
    subprocess.run(["build/crispembed-quantize", "names/la-f32.gguf", mixed, "q8_0", *keep],
                   stdout=subprocess.DEVNULL, check=True)
    check(digest(mixed) == precision["models"]["character"]["sha256"], "wrong mixed model")
    panel = Path("names/mixed-panel.json")
    subprocess.run(["python", "tools/nlp/pos_parity.py", binary, "la", panel, mixed,
                    "--compact", checkpoint, "--diff", "build/crispembed-diff-arabic"], check=True)
    checks = read(panel)
    parity = checks["models"][str(mixed)]
    check(len(checks["diff"][str(mixed)]) == parity["sentences"], "missing native diff")
    output = dict(q8=digest(q8), mixed=digest(mixed), panel=parity, tests={})
    sources = {**read(MANIFEST), **read(SOURCES)}
    for name, result in report["tests"].items():
        source = sources[name]
        check(result["test"] == source["splits"]["test"], "test changed")
        rows = list(inputs(source, Path("data")))
        payload = "".join(" ".join(row[0]) + "\n" for row in rows).encode()
        ys = [[tag for tag, _ in row[1]] for row in rows]
        old, new = [predict(binary, path, "la", payload, ys)[0] for path in (q8, mixed)]
        check(score(ys, old) == result["scores"]["names"], "Q8 baseline drift")
        pair = compare(ys, old, new)
        sentences, counts = raw_inputs(dict(source, splits={"test": result["test"]}), Path("data"))
        raw = metrics(total(evaluate(binary, mixed, "la", sentences).values()), total(counts.values()))
        output["tests"][name] = dict(test=result["test"], scores=score(ys, new),
                                    q8_to_mixed=pair, full_upos=raw)
        print(name, pair["fixed"], pair["broken"], raw["span_pos"]["f1"], flush=True)
    Path("mixed.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
