"""Model-free Lector publication controls."""
from pathlib import Path
import runpy
import tempfile
import unittest

pub = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/ci-heavy/lector_publish.py"))


class Publication(unittest.TestCase):
    def test_independent_inputs(self):
        for name in pub["SOURCES"]:
            for kind in ("q8_0", "q4_k"):
                args = pub["command"]("crispembed-quantize", Path("."), name, kind)
                self.assertEqual(args[1:4], [Path(name + "-f16.gguf"), Path(f"{name}-{kind}.gguf"), kind])
                if kind == "q4_k":
                    self.assertIn("v.*=q8_0", args)
                    self.assertIn("l.embed_tokens.weight=q4_k", args)
        with self.assertRaises(ValueError):
            pub["destination"]("../other")

    def test_types(self):
        base = {"v.proj": ([256, 256], "F16"), "l.proj": ([256, 256], "F16"), "norm": ([256], "F32")}
        for key in ("v.merger.linear_fc1.weight", "v.merger.linear_fc2.weight", "v.patch_embed.proj.weight"):
            base[key] = ([256, 256], "F16")
        quant = dict(base)
        quant["v.proj"] = ([256, 256], "Q8_0")
        quant["l.proj"] = ([256, 256], "Q4_K")
        pub["check_types"](base, quant, "q4_k")
        changed = dict(quant)
        changed["v.merger.linear_fc1.weight"] = ([256, 256], "Q8_0")
        for bad in (base, {}, changed, dict(quant, norm=([256], "Q8_0"))):
            with self.assertRaises(ValueError):
                pub["check_types"](base, bad, "q4_k")

    def test_upload_rejects_changed_or_incomplete_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in pub["SOURCES"]:
                r = dict(profile=name, destination=pub["destination"](name), revision=pub["PROFILES"][name][0],
                         source_sha256=pub["SOURCES"][name], files={})
                for kind, rules in pub["RECIPES"].items():
                    p = out / f"{name}-{kind}.gguf"
                    p.write_bytes(kind.encode())
                    r["files"][kind] = dict(filename=p.name, bytes=p.stat().st_size, sha256=pub["sha"](p),
                                            overrides=rules, reading=dict(stop="eos", raw=pub["TEXT"]))
                pub["validate"](name, r, out)
                r["files"]["q8_0"]["reading"]["stop"] = "context_limit"
                with self.assertRaises(ValueError):
                    pub["validate"](name, r, out)
                r["files"]["q8_0"]["reading"]["stop"] = "eos"
                p.write_bytes(b"oops")
                with self.assertRaises(ValueError):
                    pub["validate"](name, r, out)


if __name__ == "__main__":
    unittest.main()
