#!/usr/bin/env python3
"""Convert PageCleave's tiny.json trees to a metadata-only GGUF.

    python models/convert-pagecleave-to-gguf.py tiny.json pagecleave.gguf

The runtime also loads tiny.json directly; the GGUF holds the same float64 thresholds and
leaf values, so both give identical probabilities. There is nothing to quantize.
Source: https://huggingface.co/arbazsiddiqui/pagecleave (Apache-2.0).
"""
import argparse
import json

import gguf

T = gguf.GGUFValueType


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="upstream tiny.json")
    ap.add_argument("output")
    a = ap.parse_args()
    with open(a.model, encoding="utf-8") as f:
        m = json.load(f)
    if m["format"] != "pagecleave-trees-2" or m["n_features"] != 401 or m.get("pile_adjustment"):
        raise SystemExit(f"{a.model}: expected pagecleave-trees-2 with 401 features and no pile adjustment")
    cols = {k: [] for k in ("root", "feature", "threshold", "missing_left", "left", "right", "value")}
    for t in m["trees"]:
        base = len(cols["feature"])
        cols["root"].append(base)
        for k in ("feature", "threshold", "missing_left", "value"):
            cols[k] += t[k]
        for k in ("left", "right"):
            cols[k] += [base + i if i >= 0 else -1 for i in t[k]]

    w = gguf.GGUFWriter(a.output, "pagecleave")
    w.add_name("PageCleave")
    w.add_license("apache-2.0")
    w.add_url("https://huggingface.co/arbazsiddiqui/pagecleave")
    w.add_string("pagecleave.format", m["format"])
    w.add_string("pagecleave.source_sha256", m["source_sha256"])
    w.add_uint32("pagecleave.feature_count", m["n_features"])
    w.add_float64("pagecleave.baseline", m["baseline"])
    w.add_float64("pagecleave.decision_cut", m["decision_cut"])
    w.add_key_value("pagecleave.feature_names", m["feature_names"], T.ARRAY, sub_type=T.STRING)
    # Explicit element types: list inference would store float32 and int32.
    for k, sub in (("root", T.INT32), ("feature", T.INT32), ("left", T.INT32), ("right", T.INT32),
                   ("missing_left", T.UINT8), ("threshold", T.FLOAT64), ("value", T.FLOAT64)):
        w.add_key_value(f"pagecleave.tree.{k}", [float(x) if sub == T.FLOAT64 else int(x) for x in cols[k]],
                        T.ARRAY, sub_type=sub)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"{a.output}: {len(cols['root'])} trees, {len(cols['feature'])} nodes")


if __name__ == "__main__":
    main()
