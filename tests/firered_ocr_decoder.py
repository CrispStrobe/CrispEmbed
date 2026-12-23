"""Private CPU trial. Keep one decoder projection group in Q8 at a time."""
import json
from pathlib import Path
import tempfile

from firered_ocr_precision import inventory, require, score

GROUPS = {"attention": ("attn_k", "attn_o", "attn_q", "attn_v"),
          "feedforward": ("ffn_gate", "ffn_up", "ffn_down")}


def overrides(group):
    return [arg for p in GROUPS[group] for arg in ("--tensor-type", f"l.blk.*.{p}.weight=q8_0")]


def expected(q4, q8, group):
    names = {f"l.blk.{i}.{p}.weight" for i in range(28) for p in GROUPS[group]}
    for name in names:
        require(q4[name][0] == "Q4_K" and q8[name] == ["Q8_0", q4[name][1]], "unexpected control")
    return {name: q8[name] if name in names else entry for name, entry in q4.items()}


def padded(ids, limit):
    require(0 < len(ids) <= limit and ids[-1] == 151645 and 151645 not in ids[:-1], "unexpected EOS")
    return " ".join(map(str, ids + [151645] * (limit - len(ids))))


def audit(h, files, report, save, need, decode):
    control = json.loads((Path(h.LANE) / "hosted-ngram.json").read_text())
    runs = json.loads((h.OUT / "upstream.json").read_text())
    require(report["models"] == {k: control["models"][k] for k in files}, "changed baseline")
    require(report["source_files"] == control["source_sha256"], "changed upstream")
    q4, q8 = (inventory(files[k]) for k in ("q4_k", "q8_0"))
    for group in GROUPS:
        path = h.ROOT / f"firered-{group}.gguf"
        need(f"quantize-{group}", ["build/crispembed-quantize", files["f16"], path, "q4_k",
                                    *overrides(group)], 900)
        require(inventory(path) == expected(q4, q8, group), "unintended inventory change")
        files[group] = path
        report["models"][group] = dict(sha256=h.sha256(path), bytes=path.stat().st_size,
                                        name=h.model_name(path), overrides=overrides(group))
        save()

    options = ["--ocr-prompt", runs["prompt"]]
    report["decoder"] = {}
    for case, (image, _) in h.CASES.items():
        limit = h.LIMIT.get(case, 256)
        base = h.ROOT / case
        ids = runs["cases"][case]["ids"]
        require(ids == control["upstream"]["cases"][case]["ids"], "reference ID mismatch")
        forced = base.with_suffix(".ids")
        forced.write_text(padded(ids, limit))
        rows = report["decoder"][case] = {}
        for kind in ("q8_0", "q4_k", *GROUPS):
            with tempfile.TemporaryDirectory(dir=h.ROOT) as temp:
                need(f"trace-{kind}-{case}", ["env",
                     f"CRISPEMBED_QWEN2VL_FORCE_IDS={forced}",
                     f"CRISPEMBED_QWEN2VL_STAGE_DUMP={temp}",
                     f"CRISPEMBED_QWEN2VL_STAGE_DUMP_STEPS={len(ids)}",
                     "build/crispembed", "-m", files[kind], "--ocr", image,
                     "--ocr-max-tokens", limit, "-t", 4, *options], 900)
                rows[kind] = score(Path(temp), base, ids)
                rows[kind]["cap"] = limit
            save()
    # Existing decoded controls are pinned by weight digest and upstream IDs.
    # Generate freely for the two new files, with identical capacity to the forced runs.
    for case in h.CASES:
        for group in GROUPS:
            decode(group, files[group], case, options, h.LIMIT.get(case, 256))
            require(report["cli"][f"{group}-{case}"]["rc"] == 0, "CLI failure")
    report["finished"] = True
    save()
