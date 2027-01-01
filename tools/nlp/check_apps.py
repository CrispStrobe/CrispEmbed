"""Compare installed desktop command-line adapters with native GGUF output."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from arabic_output_contract import TEXT as ARABIC_CONTRACT_TEXT, component_contract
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
    parser.add_argument(
        "--biblical", action="store_true",
        help="Also check the optional Biblical Hebrew checkpoint in both apps.",
    )
    parser.add_argument(
        "--tafsir", action="store_true",
        help="Also check the optional Qurʾanic Arabic checkpoint in both apps.",
    )
    parser.add_argument(
        "--tafsir-encoder", action="store_true",
        help="Also check the contextual Qurʾanic Arabic encoder in both apps.",
    )
    parser.add_argument("--arabic-contract", action="store_true",
                        help="Check the shared Arabic written-token and clitic fixture only.")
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
        samples = dict(SAMPLES)
        if args.biblical:
            samples["he-biblical"] = "וַיְהִי דְבַר יְהוָה אֶל יוֹנָה. וַיָּקָם יוֹנָה."
        if args.tafsir:
            samples["ar-tafsir"] = "إِذَا جَآءَ نَصْرُ ٱللَّهِ وَٱلْفَتْحُ. هل قرأ الكتاب؟"
        if args.tafsir_encoder:
            samples["ar-tafsir-encoder"] = "إِذَا جَآءَ نَصْرُ ٱللَّهِ وَٱلْفَتْحُ. هل قرأ الكتاب؟"
        if args.arabic_contract:
            samples = {"ar": ARABIC_CONTRACT_TEXT}
        for lang, text in samples.items():
            native_lang = lang.split("-")[0]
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
            if lang == "he-biblical":
                variant = "biblical"
            if lang == "ar-tafsir":
                variant = "tafsir"
            if lang == "ar-tafsir-encoder":
                variant = "tafsir-encoder"
            precision = "mixed" if variant in ("tafsir", "tafsir-encoder") else "q8_0"
            model = args.models / f"{native_lang}_v3_{variant or 'md'}-{precision}.gguf"
            suffix = f"-{variant}" if variant else ""
            model_id = f"nlp-{native_lang}-v3{suffix}"
            shutil.copyfile(model, folder / f"{model_id}.gguf")
            doc = run([helper, "--model", model, "--language", native_lang, text], "", env)
            check(doc, text)
            folio = run([args.folio, "nlp", lang], text, env)
            # Newer readers include the selected model ID with the native document.
            if "model" in folio:
                assert folio.pop("model") == model_id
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
            if lang == "ar" and variant == "continued" and not args.arabic_contract:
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
                assert office.get("segment_pos", []) == native.get("segment_pos", []), (lang, native, office)
                for key in ("start", "end"):
                    prefix = text.encode()[: native[key]].decode()
                    assert office[key] == len(prefix.encode("utf-16-le")) // 2
            if args.arabic_contract:
                assert component_contract(folio) == component_contract(doc)
                assert component_contract(result, utf16=True) == component_contract(doc)
            print(lang, len(doc["tokens"]), "tokens passed", flush=True)


if __name__ == "__main__":
    main()
