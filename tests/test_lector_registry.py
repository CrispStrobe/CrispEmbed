"""Exercise both verified receipts against an isolated copy of the real registry."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import register_lector as registry


class Registry(unittest.TestCase):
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
