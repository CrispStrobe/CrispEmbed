"""Compare native GGUF UPOS logits with PyTorch on the precision panel."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from pos_audit import MANIFEST, PACKS


PANELS = Path(__file__).resolve().parents[1] / "arabic_nlp"


def panel(language):
    name = "panel.txt" if language == "ar" else f"panel-{language}.txt"
    data = (PANELS / name).read_bytes()
    words = [row.split() for row in data.decode("utf-8").splitlines() if row.strip()]
    if not words:
        raise ValueError(f"{name}: empty precision panel")
    return words, {"file": name, "sha256": hashlib.sha256(data).hexdigest()}


def stanza_reference(language, package, words, split=None):
    import numpy as np
    import stanza

    processors = {
        "tokenize": "combined_nocharlm" if language == "he" else package,
        "pos": package + "_nocharlm",
    }
    pipeline = stanza.Pipeline(
        language,
        package=None,
        processors=processors,
        tokenize_pretokenized=True,
        download_method=None,
        use_gpu=False,
        verbose=False,
    )
    pos = pipeline.processors["pos"]
    vocab = pos.vocab["upos"]
    columns = [vocab.id2unit(i) for i in range(len(vocab))]
    captures = []

    def store_logits(_module, _inputs, tensor):
        captures.append(tensor.detach().cpu().numpy().copy())

    expand = None
    if split:
        from train_split import load

        expand = load(split)
    reference = []
    with pos.trainer.model.upos_clf.register_forward_hook(store_logits):
        # The classifier sees packed tokens. A single sentence per forward
        # makes packed order identical to the precision panel's token order.
        for line, tokens in enumerate(words, 1):
            tokens, indices = (
                expand(tokens) if expand else (tokens, list(range(len(tokens))))
            )
            captures.clear()
            document = pipeline([tokens])
            if (
                len(document.sentences) != 1
                or [word.text for word in document.sentences[0].words] != tokens
            ):
                raise ValueError(
                    f"Stanza changed token boundaries on panel sentence {line}"
                )
            if len(captures) != 1 or captures[0].shape != (len(tokens), len(columns)):
                raise ValueError(
                    f"Unexpected Stanza UPOS shape on panel sentence {line}"
                )
            logits = captures[0][indices]
            if not np.isfinite(logits).all():
                raise ValueError(
                    f"Nonfinite Stanza UPOS logits on panel sentence {line}"
                )
            reference.append(logits)

    return reference, {
        "version": stanza.__version__,
        "processors": processors,
        "columns": columns,
        "logits": [logits.tolist() for logits in reference],
    }


def compare(binary, model, language, payload, reference):
    import numpy as np

    result = subprocess.run(
        [str(binary.resolve()), str(model), language, "--logits"],
        input=payload,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        check=True,
    )
    rows = result.stdout.splitlines()
    if len(rows) != len(reference):
        raise ValueError(
            f"{model}: expected {len(reference)} output lines, got {len(rows)}"
        )

    min_cos, max_abs, exact, total = 1.0, 0.0, 0, 0
    for line, (row, gold) in enumerate(zip(rows, reference), 1):
        try:
            values = np.asarray(row.split(), dtype=np.float64)
        except ValueError as exc:
            raise ValueError(
                f"{model}: invalid UPOS float on panel sentence {line}"
            ) from exc
        if values.size != gold.size:
            raise ValueError(
                f"{model}: panel sentence {line} has {values.size} logits, expected {gold.size}"
            )
        if not np.isfinite(values).all():
            raise ValueError(f"{model}: nonfinite UPOS logits on panel sentence {line}")

        scores = values.reshape(gold.shape)
        gold = gold.astype(np.float64)
        norms = np.linalg.norm(gold, axis=1) * np.linalg.norm(scores, axis=1)
        cosine = np.divide(
            np.sum(gold * scores, axis=1),
            norms,
            out=np.all(gold == scores, axis=1).astype(np.float64),
            where=norms != 0,
        )
        min_cos = min(min_cos, float(np.clip(cosine.min(), -1.0, 1.0)))
        max_abs = max(max_abs, float(np.abs(gold - scores).max()))
        exact += int(np.count_nonzero(gold.argmax(axis=1) == scores.argmax(axis=1)))
        total += len(gold)

    return dict(
        min_cos=min_cos,
        max_abs=max_abs,
        exact_tokens=exact,
        total_tokens=total,
        sentences=len(rows),
    )


def compact_reference(path, words, split):
    import torch
    from train_pos import Model, batches
    from train_split import load

    state = torch.load(path, map_location="cpu", weights_only=True)
    vocab = state["vocab"]
    model = Model(vocab)
    model.load_state_dict(state["model"])
    model.eval()
    expand = load(split) if split else None
    scores = []
    with torch.inference_mode():
        for row in words:
            tokens, indices = expand(row) if expand else (row, list(range(len(row))))
            inputs, _ = next(batches([(tokens, [None] * len(tokens))], vocab, "cpu"))
            scores.append(model(*inputs)[0, indices].numpy())
    return scores, {
        "version": torch.__version__,
        "columns": vocab["upos"],
        "logits": [s.tolist() for s in scores],
    }


def main():
    sources = json.loads(MANIFEST.read_text(encoding="utf-8"))
    packages = {sources[source]["language"]: pack for source, pack in PACKS.items()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("language", choices=packages)
    parser.add_argument("report", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--compact", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--diff", type=Path, help="path to crispembed-diff-arabic")
    args = parser.parse_args()

    words, panel_info = panel(args.language)
    reference, reference_info = (
        compact_reference(args.compact, words, args.split)
        if args.compact
        else stanza_reference(args.language, packages[args.language], words, args.split)
    )
    payload = "".join(" ".join(row) + "\n" for row in words)
    report = {
        "language": args.language,
        "panel": {**panel_info, "tokens": words},
        "reference": reference_info,
        "models": {},
    }
    if args.diff:
        import gguf
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "reference.gguf"
            writer = gguf.GGUFWriter(str(path), "crisp_nlp_v3")
            for i, scores in enumerate(reference):
                writer.add_tensor(f"{i}.upos", scores.copy())
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            report["diff"] = {}
            for model in args.models:
                rows = subprocess.check_output(
                    [args.diff, model, path, args.language, "--upos"],
                    input=payload,
                    encoding="utf-8",
                ).splitlines()
                if len(rows) != len(reference):
                    raise ValueError("Incomplete diff")
                report["diff"][str(model)] = [
                    dict(
                        zip(
                            ("min_cos", "max_abs", "ref_norm", "native_norm"),
                            map(float, row.split()[2:]),
                            strict=True,
                        )
                    )
                    for row in rows
                ]
    for model in args.models:
        stats = compare(args.binary, model, args.language, payload, reference)
        report["models"][str(model)] = stats
        print(f"{model}: {stats}", flush=True)

    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
