"""Compare installed desktop command-line adapters with native GGUF output."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from check_models import SAMPLES, check


def run(cmd, text, env):
    return json.loads(
        subprocess.check_output(cmd, input=text.encode(), env=env, timeout=60)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("standalone", "models", "folio", "office"):
        parser.add_argument(name, type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--original", action="store_true")
    variant.add_argument("--refined", action="store_true")
    variant.add_argument("--distilled", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python assertions")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "models"
        folder.mkdir()
        helper = str(args.standalone.resolve(strict=True))
        env = dict(
            os.environ,
            FOLIO_HOME=tmp,
            CRISPNLP_EXECUTABLE=helper,
            CRISPOFFICE_CRISP_AR=helper,
            CRISPOFFICE_CRISPNLP_MODELS=str(args.models.resolve(strict=True)),
        )
        env.pop("CRISPNLP_REFINED", None)
        env.pop("CRISPEMBED_ARABIC_NLP", None)
        if args.distilled or args.refined or args.original:
            env["CRISPNLP_REFINED"] = (
                "2" if args.distilled else "1" if args.refined else "0"
            )
        for lang, text in SAMPLES.items():
            variant = (
                {"he": "components", "grc": "expanded"}.get(lang)
                if args.refined
                else None
            )
            if not (args.original or args.refined):
                variant = {
                    "grc": "expanded",
                    "he": "distilled",
                    "fa": "distilled",
                    "la": "distilled",
                    "ar": "distilled" if args.distilled else "continued",
                }.get(lang)
            model = args.models / f"{lang}_v3_{variant or 'md'}-q8_0.gguf"
            suffix = f"-{variant}" if variant else ""
            shutil.copyfile(model, folder / f"nlp-{lang}-v3{suffix}.gguf")
            doc = run([helper, "--model", model, "--language", lang, text], "", env)
            check(doc, text)
            folio = run([args.folio, "nlp", lang], text, env)
            # Newer readers include the selected model ID with the native document.
            if "model" in folio:
                assert folio.pop("model") == f"nlp-{lang}-v3{suffix}"
            assert folio == doc
            result = run(
                [args.office, "--json", "nlp", "analyze", "-l", lang, "-"], text, env
            )
            assert result["text"] == text and result["offsetUnit"] == "utf16"
            expected = []
            for item in doc["entities"]:
                surface = text.encode()[item["start"]:item["end"]].decode()
                expected.append(f"{surface} ({item['label']})")
            assert result["entities"] == expected
            if lang == "ar" and variant == "continued":
                sample = "سافر محمد من دمشق إلى بغداد."
                calibrated = dict(env, CRISPEMBED_NLP_LEGACY_DECODE="0")
                reader = run([args.folio, "nlp", lang], sample, calibrated)
                editor = run([args.office, "--json", "nlp", "analyze", "-l", lang, "-"],
                             sample, calibrated)
                names = ["محمد (PER)", "دمشق (LOC)", "بغداد (LOC)"]
                assert editor["entities"] == names
                assert [
                    sample.encode()[e["start"]:e["end"]].decode() + f" ({e['label']})"
                    for e in reader["entities"]
                ] == names
            for native, office in zip(doc["tokens"], result["tokens"], strict=True):
                for key in ("text", "pos", "head", "dep", "segments"):
                    assert office[key] == native[key], (lang, key, native, office)
                for key in ("start", "end"):
                    prefix = text.encode()[: native[key]].decode()
                    assert office[key] == len(prefix.encode("utf-16-le")) // 2
            print(lang, len(doc["tokens"]), "tokens passed", flush=True)


if __name__ == "__main__":
    main()
