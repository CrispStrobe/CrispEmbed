"""Verify the FireRed projection trial from its compact receipt, offline."""
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
import firered_ocr_decoder as decoder
import firered_ocr_hosted as hosted
from firered_ocr_precision import require


def check(data):
    control = json.loads((HERE / "hosted-ngram.json").read_text(encoding="utf-8"))
    require(data.get("finished") is True and data["code"] == hosted.REV, "build or completion")
    require(data["source"] == [hosted.SOURCE, hosted.SOURCE_REV] and
            data["source_files"] == control["source_sha256"], "upstream")
    models = data["models"]
    for key in ("q4_k", "q8_0", "f16"):
        require(models[key] == control["models"][key], "control weights")
    for key in decoder.GROUPS:
        require(models[key]["overrides"] == decoder.overrides(key), "tensor override")
        require(data["steps"]["quantize-" + key]["rc"] == 0, "quantization")
        require(models["q4_k"]["bytes"] < models[key]["bytes"] < models["q8_0"]["bytes"], "mixed size")
    require(len({v["sha256"] for v in models.values()}) == len(models) == 5, "distinct builds")
    kinds = ("q4_k", "q8_0", *decoder.GROUPS)
    refs = control["upstream"]["cases"]
    require(data["decoder"].keys() == refs.keys() and sum(len(r["ids"]) for r in refs.values()) == 752,
            "incomplete panel")
    require(set(data["cli"]) == {f"{k}-{c}" for c in refs for k in decoder.GROUPS}, "decode panel")
    summary = {}
    for kind in kinds:
        cases = {}
        for case, ref in refs.items():
            runs = data["decoder"][case]
            require(set(runs) == set(kinds) and data["steps"][f"trace-{kind}-{case}"]["rc"] == 0, "trace")
            r = runs[kind]
            values = r["cosines"]
            require(len(values) == r["positions"] == len(ref["ids"]) and
                    r["cap"] == hosted.LIMIT.get(case, 256), "length or capacity")
            require(all(math.isfinite(x) and -1.00001 <= x <= 1.00001 for x in values)
                    and r["minimum"] == min(values) and r["worst_index"] == values.index(min(values)),
                    "logit reduction")
            require(not r["reference_choice_changes"] and
                    r["changed"] == sorted(set(r["changed"]) & set(range(len(values)))), "choice indices")
            item = dict(minimum=r["minimum"], changed=len(r["changed"]))
            if kind in decoder.GROUPS:
                row = data["cli"][f"{kind}-{case}"]
                require(row["rc"] == 0 and row["ids_exact"] == (row["ids"] == ref["ids"]) and
                        row["eos"] == (row["ids"][-1:] == [151645]), "free decode")
                item.update(ids_exact=row["ids_exact"], eos=row["eos"])
            cases[case] = item
        summary[kind] = cases
    return summary


if __name__ == "__main__":
    path = Path(sys.argv[1]) if sys.argv[1:] else HERE / "decoder.json"
    print(json.dumps(check(json.loads(path.read_text(encoding="utf-8"))), indent=2))
