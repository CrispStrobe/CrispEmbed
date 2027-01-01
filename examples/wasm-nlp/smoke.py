"""Compare the playground's JSON downloads with the standalone C++ analyzer."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/nlp"))
from arabic_output_contract import TEXT as ARABIC_CONTRACT_TEXT, component_contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("site", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--arabic-contract", action="store_true",
                        help="Check the shared Arabic written-token and clitic fixture only.")
    args = parser.parse_args()
    models = json.loads((args.site / "models.json").read_text())
    models.update(json.loads((args.site / "variants.json").read_text()))
    if args.arabic_contract:
        models = {"ar": models["ar"]}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH"))
        page = browser.new_page(viewport={"width": 1240, "height": 960})
        page.on("pageerror", lambda e: print(e, flush=True))
        page.on(
            "console",
            lambda m: print(m.text[:240], flush=True) if m.type == "error" else None,
        )
        page.goto(args.url)
        try:
            for lang, model in models.items():
                page.locator(f'[data-code="{lang}"]').click()
                samples = [model["sample"], model["sample"] + " " + model["sample"]]
                if lang == "he":
                    samples.append(
                        "הַשַּׁעַר הָרִאשׁוֹן בְּבֵאוּר הַתְּשׁוּבָה וְעִקָּרֶיהָ׃"
                    )
                if lang == "he-biblical-library":
                    samples.append("📜 וַיְהִ֗י ׀ דְבַר־יְהוָה֙ אֶל־יוֹנָ֣ה׃")
                if args.arabic_contract:
                    samples = [ARABIC_CONTRACT_TEXT]
                for sample in samples:
                    if sample != model["sample"]:
                        page.locator("#draft").fill(sample)
                        if args.arabic_contract:
                            page.locator("#go").click()
                    page.locator("#results").wait_for(timeout=45000)
                    with page.expect_download() as downloaded:
                        page.locator("#download").click()
                    doc = json.loads(downloaded.value.path().read_text())
                    native = subprocess.check_output(
                        [
                            args.binary,
                            "--language",
                            model.get("language", lang),
                            "--model",
                            args.site / (model["sha256"] + ".gguf"),
                            sample,
                        ]
                    )
                    assert doc == json.loads(native), (lang, doc, native)
                    if args.arabic_contract:
                        component_contract(doc)
                    if lang == "he" and sample.endswith("׃"):
                        assert doc["text"] == sample
                        pointed_splits = []
                        raw = sample.encode()
                        for token in doc["tokens"]:
                            assert (
                                raw[token["start"] : token["end"]].decode() == token["text"]
                            )
                            if token["segments"]:
                                assert "".join(token["segments"]) == token["text"]
                                pointed_splits.append(token)
                        assert pointed_splits
                    if lang == "he-biblical-library" and sample.startswith("📜"):
                        assert doc["text"] == sample
                        raw = sample.encode()
                        separators = []
                        for index, token in enumerate(doc["tokens"]):
                            assert raw[token["start"]:token["end"]].decode() == token["text"]
                            if token["text"] in ("־", "׀", "׃"):
                                assert token["pos"] == "PUNCT"
                                separators.append(token["text"])
                                if token["text"] == "־":
                                    assert token["head"] == index + 1
                                    assert token["dep"] == "punct"
                        assert separators == ["׀", "־", "־", "׃"]
                    if lang == "he-biblical-clitics":
                        raw = sample.encode()
                        tagged = [
                            (i, token)
                            for i, token in enumerate(doc["tokens"])
                            if token.get("segment_pos")
                        ]
                        assert tagged, "the demo sample must exercise a literal split"
                        for _, token in tagged:
                            assert len(token["segments"]) == len(token["segment_pos"]) > 1
                            assert (
                                "".join(token["segments"]).encode()
                                == raw[token["start"]:token["end"]]
                            )
                        index, token = tagged[0]
                        page.locator(".word").nth(index).click()
                        values = page.locator("#inspect bdi").all_inner_texts()
                        assert any(
                            all(part in value for part in token["segments"]) and " (" in value
                            for value in values
                        )
                    assert page.locator(".word").count() == len(doc["tokens"])
                    page.locator(".word").nth(1).click()
                    assert (
                        page.locator("#inspect bdi").first.inner_text()
                        == doc["tokens"][1]["text"]
                    )
                    print(lang, len(doc["tokens"]), "tokens matched", flush=True)
                    if lang == "ar" and sample == model["sample"]:
                        text = sample.encode("utf-8")
                        assert [(text[e["start"]:e["end"]].decode(), e["label"])
                                for e in doc["entities"]] == [
                            ("محمد", "PER"), ("دمشق", "LOC"), ("بغداد", "LOC")
                        ]
                        page.screenshot(path="desktop.png", full_page=True)
                page.locator("#clear").click()
                assert not page.locator("#results").is_visible()
                page.locator("#example").click()
                page.locator("#results").wait_for()
                page.set_viewport_size({"width": 360, "height": 800})
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
                if lang == "grc":
                    page.screenshot(path="mobile.png", full_page=True)
                page.set_viewport_size({"width": 1240, "height": 960})
            page.locator("#theme").click()
            page.locator("summary").click()
            assert page.locator("tbody tr").count() == page.locator(".word").count()
            print("PASS", flush=True)
        finally:
            print(page.locator("#status").inner_text(), flush=True)
            browser.close()


if __name__ == "__main__":
    main()
