"""Verify the compact release using pinned bytes and optional CLI and HTTP replay."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile
from urllib.request import urlopen

from check_models import SAMPLES, check, http

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/validation/nlp/v3"
REVISION = "87678f0c067aca28ae0e8730777e9a775290ea35"
URL = f"https://huggingface.co/cstr/CrispNLP-GGUF/resolve/{REVISION}/"


def weights():
    scores = json.loads((REPORT / "scorecard.json").read_text())
    for lang in SAMPLES:
        name = f"{lang}_v3_md-q8_0.gguf"
        panel = scores[lang]["compact"]["panel"][f"compact/{lang}/{name}"]
        yield lang, f"nlp-{lang}-v3", name, panel["sha256"]
    yield (
        "la",
        "nlp-la-v3-mixed",
        "la_v3_md-mixed.gguf",
        (REPORT / "la.mixed.sha256").read_text().split()[0],
    )


def refinements():
    report = json.loads((REPORT.parent / "refinement/candidates.json").read_text())
    for lang, suffix, filename, key in (
        ("grc", "expanded", "grc_v3_expanded-q8_0.gguf", "grc"),
        ("grc", "expanded-mixed", "grc_v3_expanded-mixed.gguf", "grc-mixed"),
        ("he", "components", "he_v3_components-q8_0.gguf", "he"),
    ):
        yield (
            lang,
            f"nlp-{lang}-v3-{suffix}",
            filename,
            report[key]["paired"]["sha256"]["candidate"],
        )


def distilled():
    root = REPORT.parent / "distilled"
    report = json.loads((root / "distillation.json").read_text())
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split()
        lang = filename.split("_")[0]
        if filename == "la_v3_distilled-mixed.gguf":
            variant = "distilled-mixed"
            result = json.loads((root / "la.mixed.json").read_text())
        elif filename == f"{lang}_v3_distilled-q8_0.gguf":
            variant = "distilled"
            run = report[lang]
            if lang == "la":
                run = run["continuation"]
            result = run["evaluation"]
        else:
            raise ValueError(f"unknown filename {filename}")
        measured = result["paired"]["sha256"]["candidate"]
        if measured != digest:
            raise ValueError(f"{filename} differs from the measured checkpoint")
        yield lang, f"nlp-{lang}-v3-{variant}", filename, digest


def continued():
    root = REPORT.parent / "followup"
    report = json.loads((root / "followup.json").read_text())
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, filename = line.split()
        lang = filename.split("_")[0]
        if filename != f"{lang}_v3_continued-q8_0.gguf":
            raise ValueError(f"unknown filename {filename}")
        pair = report[f"{lang}_refined"]["evaluation"]["paired"]
        if (
            pair["sha256"]["candidate"] != digest
            or pair["sentence_percentile_95"][0] <= 0
        ):
            raise ValueError(f"{filename} did not pass the comparison")
        yield lang, f"nlp-{lang}-v3-continued", filename, digest


def latin_editions():
    root = REPORT.parent / "latin-editions"
    report = json.loads((root / "result.json").read_text())
    precision = json.loads((root / "precision.json").read_text())
    run = report["training"]["names"]
    panel = run["precision"]["q8"]
    if (
        run["seed"] != 271232
        or precision["weights"] != run["weights"]
        or precision["models"]["q8"]["sha256"] != panel["sha256"]
        or panel["exact_tokens"] != panel["total_tokens"]
        or panel["total_tokens"] != 136
    ):
        raise ValueError("unexpected Latin editions model or precision panel")
    lines = (root / "SHA256SUMS").read_text().splitlines()
    for line, (variant, key, suffix) in zip(
        lines, [("q8_0", "q8", ""), ("mixed", "character", "-mixed")], strict=True
    ):
        digest, filename = line.split()
        if (
            filename != f"la_v3_editions-{variant}.gguf"
            or precision["models"][key]["sha256"] != digest
        ):
            raise ValueError(f"{filename} differs from the measured checkpoint")
        yield "la", "nlp-la-v3-editions" + suffix, filename, digest


def greek_weighted():
    root = REPORT.parent / "greek-loss"
    report = json.loads((root / "loss.json").read_text())
    panel = report["arms"]["focused"]["precision"]["q8"]
    digest, filename = (root / "SHA256SUMS").read_text().split()
    if (filename != "grc_v3_weighted-q8_0.gguf" or digest != panel["sha256"]
            or panel["exact_tokens"] != panel["total_tokens"]):
        raise ValueError(f"{filename} differs from the verified Greek checkpoint")
    yield "grc", "nlp-grc-v3-weighted", filename, digest


def hebrew_clitics():
    folder = REPORT.parent / "hebrew-clitics"
    digest, filename = (folder / "SHA256SUMS").read_text().split()
    report = json.loads((folder / "pack.json").read_text())
    if filename != "he_v3_biblical-clitics-q8_0.gguf" or digest != report["sha256"]:
        raise ValueError(f"{filename} differs from the verified Biblical Hebrew clitic checkpoint")
    yield "he", "nlp-he-v3-biblical-clitics", filename, digest


def hebrew_expanded():
    folder = REPORT.parent / "hebrew-expanded"
    digest, filename = (folder / "SHA256SUMS").read_text().split()
    report = json.loads((folder / "expanded-pack.json").read_text())
    if filename != "he_v3_biblical-expanded-q8_0.gguf" or digest != report["sha256"]:
        raise ValueError(f"{filename} differs from the verified expanded checkpoint")
    yield "he", "nlp-he-v3-biblical-expanded", filename, digest


def hebrew_names():
    folder = REPORT.parent / "hebrew-names"
    digest, filename = (folder / "SHA256SUMS").read_text().split()
    report = json.loads((folder / "hebrew-name-native.json").read_text())
    if (filename != "he_v3_biblical-library-names-q8_0.gguf"
            or digest != report["model_sha256"] or len(report["matched_tokens"]) != 16):
        raise ValueError(f"{filename} differs from the verified dictionary checkpoint")
    yield "he", "nlp-he-v3-biblical-library-names", filename, digest


def hebrew_library():
    root = REPORT.parent / "hebrew-library"
    report = json.loads((root / "hebrew-library.json").read_text())
    panel = report["training"]["291229"]["selected_precision"]
    digest, filename = (root / "SHA256SUMS").read_text().split()
    if (filename != "he_v3_biblical-library-q8_0.gguf" or digest != panel["sha256"]
            or panel["exact_tokens"] != panel["total_tokens"]):
        raise ValueError(f"{filename} differs from the verified 31-book checkpoint")
    yield "he", "nlp-he-v3-biblical-library", filename, digest


def hebrew_biblical(broader=False):
    if broader:
        root = REPORT.parent / "hebrew-broader-books"
        report = json.loads((root / "first.json").read_text())
        panel = report["training"]["broader"]["selected_precision"]
    else:
        root = REPORT.parent / "hebrew-biblical"
        report = json.loads((root / "hebrew-biblical.json").read_text())
        panel = report["training"]["biblical"]["precision"]["q8"]
    suffix = "biblical-broader" if broader else "biblical"
    digest, filename = (root / "SHA256SUMS").read_text().split()
    if (filename != f"he_v3_{suffix}-q8_0.gguf" or digest != panel["sha256"]
            or panel["exact_tokens"] != panel["total_tokens"]):
        raise ValueError(f"{filename} differs from the verified Biblical Hebrew checkpoint")
    yield "he", f"nlp-he-v3-{suffix}", filename, digest


def arabic_tafsir():
    root = REPORT.parent / "arabic-tafsir"
    report = json.loads((root / "mixed.json").read_text())
    fit = report["fits"]["tafsir"]
    panel = fit["parity"]
    filename = "ar_v3_tafsir-mixed.gguf"
    checksums = dict(line.split()[::-1] for line in (root / "SHA256SUMS").read_text().splitlines())
    digest = checksums[filename]
    if (digest != fit["model"]
            or panel["exact_tokens"] != panel["total_tokens"]):
        raise ValueError(f"{filename} differs from the verified Tafsir Arabic checkpoint")
    yield "ar", "nlp-ar-v3-tafsir", filename, digest


def arabic_tafsir_encoder():
    root = REPORT.parent / "tafsir-encoder"
    report = json.loads((root / "first.json").read_text())
    panel = report["fits"]["encoder"]["quantized"]
    filename = "ar_v3_tafsir-encoder-mixed.gguf"
    digest, checked_name = (root / "SHA256SUMS").read_text().split()
    if (filename != checked_name or digest != panel["sha256"]
            or panel["exact_tokens"] != panel["total_tokens"]):
        raise ValueError(f"{filename} differs from the verified Tafsir encoder checkpoint")
    yield "ar", "nlp-ar-v3-tafsir-encoder", filename, digest


def check_arabic_names(binary, model):
    text = "سافر محمد من دمشق إلى بغداد."
    command = [binary, "--language", "ar", "--model", model, text]
    results = []
    for legacy in ("0", "1"):
        env = dict(os.environ, CRISPEMBED_NLP_LEGACY_DECODE=legacy)
        doc = json.loads(sp.check_output(command, timeout=30, env=env))
        assert doc["text"] == text and len(doc["sentences"]) == 1
        names = [
            (text.encode()[e["start"]:e["end"]].decode(), e["label"])
            for e in doc["entities"]
        ]
        expected = [("محمد", "PER"), ("دمشق", "LOC"), ("بغداد", "LOC")]
        assert names == expected[int(legacy):]
        results.append([t["pos"] for t in doc["tokens"]])
    assert results[0] == results[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standalone", type=Path)
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--refined", action="store_true")
    family.add_argument("--latin-editions", action="store_true")
    family.add_argument("--greek-weighted", action="store_true")
    family.add_argument("--hebrew-biblical", action="store_true")
    family.add_argument("--hebrew-biblical-clitics", action="store_true")
    family.add_argument("--hebrew-biblical-expanded", action="store_true")
    family.add_argument("--hebrew-biblical-names", action="store_true")
    family.add_argument("--hebrew-biblical-library", action="store_true")
    family.add_argument("--hebrew-biblical-broader", action="store_true")
    family.add_argument("--arabic-tafsir", action="store_true")
    family.add_argument("--arabic-tafsir-encoder", action="store_true")
    family.add_argument("--continued", action="store_true")
    family.add_argument("--distilled", action="store_true")
    parser.add_argument(
        "--full", type=Path, help="Directory with crispembed and crispembed-server"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python assertions")
    os.environ.pop("CRISPEMBED_ARABIC_NLP", None)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["CRISPEMBED_CACHE_DIR"] = str(Path(tmp) / "registry")
        url = URL
        selection = weights()
        if args.arabic_tafsir or args.arabic_tafsir_encoder:
            if args.arabic_tafsir_encoder:
                selection, key = arabic_tafsir_encoder(), "ar-tafsir-encoder"
            else:
                selection, key = arabic_tafsir(), "ar-tafsir"
            catalogue = ROOT / "examples/wasm-nlp/variants.json"
            variant_url = json.loads(catalogue.read_text())[key]["url"]
            url = variant_url.rsplit("/", 1)[0] + "/"
        elif args.hebrew_biblical_clitics:
            selection = hebrew_clitics()
            url = URL.replace(REVISION, "8e6f759c7c38dbd937db371765fded995a007165") + "hebrew-biblical-clitics/"
        elif args.hebrew_biblical_expanded:
            selection = hebrew_expanded()
            url = URL.replace(REVISION, "81ff1d3c7c0d7964764e12e9c94fc7b253d7240e") + "hebrew-biblical-expanded/"
        elif args.hebrew_biblical_names:
            selection = hebrew_names()
            url = URL.replace(REVISION, "411f3f9bb15480503872024e84037224106a1ba0") + "hebrew-biblical-library-names/"
        elif args.hebrew_biblical_library:
            selection = hebrew_library()
            url = URL.replace(REVISION, "e5bacdab0d2fed429e0c82daaf8306572384284b") + "hebrew-biblical-library/"
        elif args.hebrew_biblical_broader:
            selection = hebrew_biblical(broader=True)
            url = URL.replace(REVISION, "a650cade6273683fc816c88e1c17a358e48e4afc") + "hebrew-biblical-broader/"
        elif args.hebrew_biblical:
            selection = hebrew_biblical()
            url = URL.replace(REVISION, "a63f88828904e1e6f10325caf844c6f6d5e92772") + "hebrew-biblical/"
        elif args.greek_weighted:
            selection = greek_weighted()
            url = URL.replace(REVISION, "6690e0e112cf4228cfba96f6346f5df3ed1d8814") + "greek-loss/"
        elif args.latin_editions:
            selection = latin_editions()
            url = (
                URL.replace(REVISION, "6f53dfbb99ba641626c99b7a3376b06e192d132a")
                + "latin-editions/"
            )
        elif args.continued:
            selection = continued()
            url = (
                URL.replace(REVISION, "534282385c96b41eda3925255e86c92f7f6634fc")
                + "followup/"
            )
        elif args.distilled:
            selection = distilled()
            url = (
                URL.replace(REVISION, "934d40a24a42e39d5a577bf756dae58f9e01f211")
                + "distilled/"
            )
        elif args.refined:
            selection = refinements()
            url = (
                URL.replace(REVISION, "b077e72a6a20e0814ed8a4982213e0e1cd4d6127")
                + "refinement/"
            )
        for lang, alias, filename, digest in selection:
            model = Path(tmp) / filename
            with urlopen(url + filename, timeout=90) as response:
                data = response.read(32 * 1024 * 1024)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"{filename} differs from the measured file")
            model.write_bytes(data)
            text = (
                "إِذَا جَآءَ نَصْرُ ٱللَّهِ وَٱلْفَتْحُ. هل قرأ الكتاب؟"
                if alias in ("nlp-ar-v3-tafsir", "nlp-ar-v3-tafsir-encoder")
                else SAMPLES[lang]
            )
            doc = json.loads(
                sp.check_output(
                    [args.standalone, "--language", lang, "--model", model, text],
                    timeout=30,
                )
            )
            check(doc, text)
            if alias == "nlp-ar-v3-continued":
                check_arabic_names(args.standalone, model)
            if args.full:
                for flags in ([], ["--offline"]):
                    result = sp.check_output(
                        [args.full / "crispembed", *flags, "--nlp", lang, alias, text],
                        timeout=150,
                    )
                    assert json.loads(result) == doc
                http(args.full / "crispembed-server", lang, alias, doc)
            print(alias, digest, "passed", flush=True)


if __name__ == "__main__":
    main()
