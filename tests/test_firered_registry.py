"""Cross-check live FireRed aliases against the independently decoded files."""
import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from fetch_model_hashes import registry_urls, render_header  # noqa: E402

LANE = ROOT / "tests/results/ocr-portfolio/firered/20261222"
CLI = ROOT / "examples/cli"
REPO = "https://huggingface.co/cstr/firered-ocr-crispembed-GGUF"


class FireRedRegistry(unittest.TestCase):
    def test_clean_cache_receipt(self):
        data = json.loads((LANE / "registry/receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(data["code"], "ef5d5f86dd8ed7e3008a97a950e105697b8633cd")
        self.assertTrue(data["finished"])
        self.assertFalse(data["overlay"])
        self.assertEqual(data["failed"], [])
        self.assertEqual((data["passed"], data["total"], len(data["checks"])), (91, 91, 91))
        self.assertTrue(all(v is True for v in data["checks"].values()))
        self.assertEqual(set(data["aliases"]), {"firered-ocr", "firered-ocr-f16"})
        controls = json.loads((LANE / "hosted-ngram.json").read_text(encoding="utf-8"))["models"]
        for alias, kind in (("firered-ocr", "q8_0"), ("firered-ocr-f16", "f16")):
            row = data["aliases"][alias]
            self.assertEqual(row["file"], {k: controls[kind][k] for k in ("sha256", "bytes")})
            self.assertEqual(row["registry"]["pin"], row["file"]["sha256"])
            self.assertEqual(row["cached"], [alias])

    def test_published_aliases(self):
        src = CLI / "model_mgr.cpp"
        registry = re.sub(r'"\s*"', '', src.read_text(encoding="utf-8"))
        header = (CLI / "model_hashes.h").read_text(encoding="utf-8")
        pins = dict(re.findall(r'\{ "(https://[^"]+)",\s*"([a-f0-9]{64})" \}', header))
        urls = registry_urls(src)
        self.assertEqual(list(pins), list(urls))
        self.assertEqual(header, render_header(pins, []))
        models = json.loads((LANE / "hosted-ngram.json").read_text(encoding="utf-8"))["models"]
        for alias, kind, revision in (
            ("firered-ocr", "q8_0", "fa262802ee549d598838a76f3f029906977b0404"),
            ("firered-ocr-f16", "f16", "21921fd09819a1c0d1f71b2d9e185d4efeed4799"),
        ):
            digest = models[kind]["sha256"]
            name = f"firered-ocr-{kind}-{digest[:12]}.gguf"
            url = f"{REPO}/resolve/{revision}/{name}"
            self.assertEqual(registry.count(f'{{ "{alias}",'), 1)
            self.assertIn(f'{{ "{alias}", "{name}", "{url}"', " ".join(registry.split()))
            self.assertEqual(pins[url], digest)
            self.assertIn(f'"{round(models[kind]["bytes"]/1e6)} MB"', registry.split(url, 1)[1].split("}", 1)[0])
        self.assertNotIn(models["q4_k"]["sha256"], pins.values())
