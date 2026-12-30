"""Cross historical POS and splitter adaptations with unchanged Q8 POS tensors."""

import json
from pathlib import Path

import gguf
import numpy as np

from eval_v3 import predict
from hebrew_clitic_eval import BINARY
from hebrew_clitic_prior import prepare
from paired_pos import compare
from report_refinement import check, digest, read
from train_split import add_to_gguf


def replace_split(base, splitter, written):
    old = gguf.GGUFReader(base)
    writer = gguf.GGUFWriter(written, "crisp_nlp_v3")
    for name, field in old.fields.items():
        if not name.startswith(("GGUF.", "split.")) and name != "general.architecture":
            writer.add_key_value(name, field.contents(), *field.types)
    kept = [tensor for tensor in old.tensors if not tensor.name.startswith("split.")]
    for tensor in kept:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
    if splitter is not None:
        add_to_gguf(writer, splitter)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    new = gguf.GGUFReader(written)
    preserved = [
        tensor for tensor in new.tensors if not tensor.name.startswith("split.")
    ]
    check(
        all(
            a.name == b.name
            and a.tensor_type == b.tensor_type
            and tuple(a.shape) == tuple(b.shape)
            and np.array_equal(a.data.view(np.uint8), b.data.view(np.uint8))
            for a, b in zip(kept, preserved, strict=True)
        ),
        "splitter swap altered the POS or syntax tensor payloads",
    )
    for name, field in old.fields.items():
        if not name.startswith(("GGUF.", "split.")):
            check(
                field.contents() == new.fields[name].contents(),
                f"wrong metadata {name}",
            )
    return dict(
        base=digest(base),
        splitter=digest(splitter) if splitter is not None else None,
        sha256=digest(written),
        preserved_tensors=len(preserved),
    )


def main():
    report = read(Path("he.specialist-native.json"))
    selection = report["selected_on_hachinuch"]
    base = Path("modern.gguf")
    specialist = Path(selection, "he-q8.gguf")
    check(digest(base) == report["models"]["modern"], "wrong published model")
    check(
        digest(specialist) == report["models"][selection], "wrong selected specialist"
    )
    adapted_split = Path("he.specialist-split.pt")
    modern_split = Path("he.split.pt")
    selected_split = read(Path("he.specialist-split.json"))
    check(
        digest(adapted_split) == selected_split["sha256"]
        and digest(modern_split) == selected_split["panels"]["modern"]["sha256"],
        "wrong cross-check splitters",
    )
    axes = {
        "modern-published-split": base,
        "modern-adapted-split": Path("modern-adapted-split.gguf"),
        "specialist-published-split": Path("specialist-published-split.gguf"),
        "specialist-adapted-split": specialist,
    }
    witness = {
        "modern-adapted-split": replace_split(
            base, adapted_split, axes["modern-adapted-split"]
        ),
        "specialist-published-split": replace_split(
            specialist, modern_split, axes["specialist-published-split"]
        ),
    }
    source = read(Path("he.specialist-source.json"))["partitions"]
    panels = {}
    for part in ("dev", "test"):
        rows = prepare(Path(f"he.specialist-{part}.jsonl"), source[part])
        gold = [r[4] for r in rows]
        payload = "".join(" ".join(row[1]) + "\n" for row in rows).encode()
        out = {
            k: predict(BINARY, model, "he", payload, gold)[0]
            for k, model in axes.items()
        }
        panels[part] = {
            k: compare(gold, out["modern-published-split"], pp) for k, pp in out.items()
        }
        print(
            part,
            [(k, p["candidate_correct"], p["tokens"]) for k, p in panels[part].items()],
            flush=True,
        )
    Path("he.specialist-ablation.json").write_text(
        json.dumps(
            dict(specialist=selection, witnesses=witness, panels=panels), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
