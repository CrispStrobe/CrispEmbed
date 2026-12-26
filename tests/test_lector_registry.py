"""Exercise registration before and after the six production aliases land."""
import json
import re
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import register_lector as registry


class Registry(unittest.TestCase):
    def test_published_receipts_match_registry(self):
        root = Path(__file__).parent / "results" / "lector"
        reports = [json.loads((root / name / "verified.json").read_text())
                   for name in registry.pub["SOURCES"]]
        # Offline regression check. Publication and replay also query the live Hub.
        trees = {(*r["destination"].split("/"), r["hub_revision"]): {
            f["filename"]: (f["sha256"], f["bytes"]) for f in r["files"].values()
        } for r in reports}
        rows, pins = registry.entries(reports, lambda *args: trees[args])
        self.assertEqual(registry.hashes.REGISTRY_CPP.read_text().count(rows), 1)
        self.assertEqual(len(pins), 6)
        header = registry.hashes.HEADER_OUT.read_text()
        installed = dict(re.findall(r'\{ "([^"]+)",\s*"([0-9a-f]{64})" \}', header))
        for url, digest in pins.items():
            self.assertEqual(installed.get(url), digest, url)

    def test_native_replay_matches_publication(self):
        root = Path(__file__).parent / "results" / "lector"
        replay = json.loads((root / "replay.json").read_text())
        self.assertRegex(replay["cli_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(replay["commit"], r"^[0-9a-f]{40}$")
        expected = {}
        for profile in registry.pub["SOURCES"]:
            report = json.loads((root / profile / "verified.json").read_text())
            prefix = f'https://huggingface.co/{report["destination"]}/resolve/{report["hub_revision"]}/'
            for item in report["files"].values():
                expected[Path(item["filename"]).stem] = (
                    prefix + item["filename"], item["bytes"], item["sha256"])
        self.assertCountEqual([row["alias"] for row in replay["checks"]], list(expected))
        for row in replay["checks"]:
            self.assertEqual((row["url"], row["bytes"], row["sha256"]), expected[row["alias"]])
            self.assertEqual(row["online"], registry.pub["TEXT"])
            self.assertEqual(row["offline"], row["online"])
            self.assertEqual(row["capped"], "In")

    def test_six_entries(self):
        pub, hashes = registry.pub, registry.hashes
        receipts, trees = [], {}
        for i, name in enumerate(pub["SOURCES"]):
            repo = pub["destination"](name)
            revision = str(i) * 40
            tree = trees[("cstr", repo.split("/")[1], revision)] = {}
            rows = {}
            for j, (kind, rules) in enumerate(pub["RECIPES"].items()):
                filename = f"{name}-{kind}.gguf"
                digest = str(j) * 64
                tree[filename] = (digest, 2300000000)
                rows[kind] = dict(filename=filename, sha256=digest, bytes=2300000000, overrides=rules,
                                  reading=dict(stop="eos", raw=pub["TEXT"]))
            receipts.append(dict(profile=name, destination=repo, revision=pub["PROFILES"][name][0],
                                 source_sha256=pub["SOURCES"][name], hub_revision=revision, files=rows))

        def fetch(*args):
            return trees[args]

        with tempfile.TemporaryDirectory() as d:
            cpp = Path(shutil.copy(hashes.REGISTRY_CPP, d))
            header = Path(shutil.copy(hashes.HEADER_OUT, d))
            # Remove only the generated Lector entries from the temporary copy.
            # Keep unrelated pins intact so drift still fails registration.
            src = cpp.read_text()
            urls = hashes.registry_sizes(cpp)
            aliases = {f"{p}-{k}" for p in pub["SOURCES"] for k in pub["RECIPES"]}
            installed = {url: row[0] for url, row in urls.items() if row[0] in aliases}
            if installed:
                self.assertEqual(len(installed), 6)
                self.assertEqual(set(installed.values()), aliases)
                pins = dict(re.findall(r'\{ "([^"]+)",\s*"([0-9a-f]{64})" \}', header.read_text()))
                self.assertEqual(header.read_text(), hashes.render_header(pins, []))
                for url, alias in installed.items():
                    self.assertRegex(url, rf"^https://huggingface\.co/cstr/{alias.rsplit('-', 1)[0]}-GGUF/"
                                          rf"resolve/[0-9a-f]{{40}}/{alias}\.gguf$")
                    pins.pop(url)
                    src, removed = re.subn(rf'\{{\s*"{alias}",[^}}]*\}},', '', src)
                    self.assertEqual(removed, 1)
                cpp.write_text(src)
                header.write_text(hashes.render_header(pins, []))
            count = len(hashes.registry_urls(cpp))
            registry.update(receipts, fetch, cpp, header)
            registry.update(receipts, fetch, cpp, header)
            self.assertEqual(len(hashes.registry_urls(cpp)), count + 6)
            self.assertEqual(header.read_text().count("cstr/lector-"), 6)
            receipts[0]["files"]["q4_k"]["sha256"] = "f" * 64
            with self.assertRaises(ValueError):
                registry.update(receipts, fetch, cpp, header)
            with self.assertRaises(ValueError):
                registry.update(receipts[:1], fetch, cpp, header)


if __name__ == "__main__":
    unittest.main()
