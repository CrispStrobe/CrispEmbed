#!/usr/bin/env python3
"""FireRed-OCR tokenizer checks through the real converter, without model weights.

Set CRISPEMBED_CLI to a built crispembed binary to add the end-to-end cases, and
FIRERED_TOKENIZER to a folder with the pinned upstream tokenizer files to convert
those instead of the synthetic vocabulary only.
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import gguf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import firered_ocr_fixture as fixture  # noqa: E402
import firered_ocr_hosted as hosted  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONVERTER = ROOT / "models/convert-firered-ocr-to-gguf.py"
IMAGE = ROOT / "tests/regression/images/fox.png"
CLI = os.environ.get("CRISPEMBED_CLI")
UPSTREAM = os.environ.get("FIRERED_TOKENIZER")
SCRATCH = os.environ.get("FIRERED_SCRATCH")
BAN = "CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM"


def convert(folder, output):
    return subprocess.run([sys.executable, str(CONVERTER), "--model", str(folder), "--output", str(output),
                           "--fp16"], capture_output=True, text=True)


def metadata(path):
    fields = gguf.GGUFReader(path).fields
    return {k: f.contents() for k, f in fields.items() if k.startswith(("tokenizer.", "general.name"))}


def rewrite(source, target, name=None, tokenizer=True):
    """Copy a GGUF with another general.name, or none if empty.

    Files published before the converter fix also lack the BPE data.
    """
    reader = gguf.GGUFReader(source)
    writer = gguf.GGUFWriter(target, arch=reader.fields["general.architecture"].contents())
    skip = ("GGUF.", "general.architecture") + (() if tokenizer else ("tokenizer.",))
    if name is not None:
        skip += ("general.name",)
        if name:
            writer.add_name(name)
    for field in reader.fields.values():
        if field.name.startswith(skip):
            continue
        kind = field.types[0]
        sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), kind, sub_type=sub)
    for tensor in reader.tensors:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class FireRedCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab, cls.merges = fixture.build_tokenizer()
        cls.added = {t: fixture.BASE + i for i, t in enumerate(fixture.ADDED)}

    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=SCRATCH)
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name) / "source"
        self.folder.mkdir()
        self.output = Path(scratch.name) / "model.gguf"


class Serialization(FireRedCase):
    def test_tokens_merges_and_eos_survive(self):
        fixture.write_tokenizer(self.folder, self.vocab, self.merges)
        fixture.write_model(self.folder)
        run = convert(self.folder, self.output)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        data, table = metadata(self.output), {**self.vocab, **self.added}
        self.assertEqual(data["tokenizer.ggml.tokens"], sorted(table, key=table.get))
        self.assertEqual(data["tokenizer.ggml.merges"], [f"{a} {b}" for a, b in self.merges])
        self.assertEqual(data["tokenizer.ggml.eos_token_id"], fixture.EOS)
        # The source folder has another name. The runtime needs this one.
        self.assertEqual(data["general.name"], "FireRed-OCR")

    def test_other_model_id_is_rejected(self):
        run = convert("Qwen/Qwen3-VL-2B-Instruct", self.output)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("is not a local snapshot", run.stderr)

    @unittest.skipUnless(UPSTREAM, "FIRERED_TOKENIZER is not set")
    def test_upstream_tokenizer_survives(self):
        fixture.write_model(self.folder)
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
            shutil.copy(Path(UPSTREAM) / name, self.folder / name)
        run = convert(self.folder, self.output)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        data = metadata(self.output)
        source = json.loads((Path(UPSTREAM) / "tokenizer.json").read_text(encoding="utf-8"))
        table = {**source["model"]["vocab"], **{t["content"]: t["id"] for t in source["added_tokens"]}}
        self.assertEqual(data["tokenizer.ggml.tokens"], sorted(table, key=table.get))
        merges = [m if isinstance(m, str) else " ".join(m) for m in source["model"]["merges"]]
        self.assertEqual(data["tokenizer.ggml.merges"], merges)
        self.assertEqual(len(merges), 151387)
        self.assertEqual(data["tokenizer.ggml.eos_token_id"], fixture.EOS)

    @unittest.skipUnless(UPSTREAM, "FIRERED_TOKENIZER is not set")
    def test_native_encoder_matches_upstream(self):
        """Encode with the runtime's own tokenizer source, compiled alone, and with the upstream file."""
        from tokenizers import Tokenizer
        upstream = Tokenizer.from_file(str(Path(UPSTREAM) / "tokenizer.json"))
        source = json.loads((Path(UPSTREAM) / "tokenizer.json").read_text(encoding="utf-8"))
        table = {**source["model"]["vocab"], **{t["content"]: t["id"] for t in source["added_tokens"]}}
        merges = [m if isinstance(m, str) else " ".join(m) for m in source["model"]["merges"]]
        binary = self.folder / "encode"
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O1", f"-I{ROOT / 'src'}",
                        str(ROOT / "tests/firered_ocr_encode.cpp"), str(ROOT / "src/tokenizer_bpe.cpp"),
                        "-o", str(binary)], check=True)
        builtin = "Read all the text in this image. Output the exact text content only."
        texts = [hosted.upstream_prompt(), builtin, "704,5\n198,872,9707,13", "<td>12</td><td>3.50</td>",
                 "  two  spaces\n\n\ttab \r\nend ", "Größe 5 µm, 東京 2026年", r"\frac{-b \pm \sqrt{b^2-4ac}}{2a}",
                 "It's 1,234.50 EUR (VAT 19%)"]
        parts = [str(len(table)), str(len(merges)), *sorted(table, key=table.get), *merges, *texts]
        run = subprocess.run([str(binary)], input="\0".join(parts) + "\0", capture_output=True, text=True, check=True)
        rows = [[int(x) for x in line.split()] for line in run.stdout.splitlines()]
        self.assertEqual(len(rows), len(texts))
        for text, ids in zip(texts, rows):
            with self.subTest(text=text[:40]):
                self.assertEqual(ids, upstream.encode(text, add_special_tokens=False).ids)
        # The runtime hardcodes the role markup around the prompt.
        chat = ("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
                f"{builtin}<|im_end|>\n<|im_start|>assistant\n")
        self.assertEqual(upstream.encode(chat, add_special_tokens=False).ids, hosted.native_chat(rows[1], 1))


class Malformed(FireRedCase):
    def reject(self, reason, **changes):
        source = dict(vocab=self.vocab, merges=self.merges)
        fixture.write_tokenizer(self.folder, **{**source, **changes})
        fixture.write_model(self.folder)
        run = convert(self.folder, self.output)
        self.assertNotEqual(run.returncode, 0, "malformed tokenizer was accepted")
        self.assertFalse(self.output.exists(), "a rejected conversion left a model behind")
        self.assertIn(reason, run.stderr)

    def test_missing_merges(self):
        self.reject("no merges", merges=[], merges_txt=False)

    def test_merge_outside_vocabulary(self):
        self.reject("outside the vocabulary", merges=self.merges + [["q", "zz"]])

    def test_truncated_merges_file(self):
        self.reject("merges.txt", merges_txt=self.merges[:4])

    def test_hole_in_token_ids(self):
        added = dict(self.added)
        del added["<think>"]
        added["</think>"] = fixture.BASE + 27
        self.reject("contiguous", added=added)

    def test_moved_special_token(self):
        added = dict(self.added)
        added["<|im_start|>"], added["<|im_end|>"] = added["<|im_end|>"], added["<|im_start|>"]
        self.reject("<|im_start|>", added=added)

    def test_wrong_eos(self):
        self.reject("EOS", eos="<|endoftext|>")


class OutputSafety(FireRedCase):
    """The wrapper may touch the output and its own temporary files, nothing else.

    Only the success case runs the shared converter. The others replace it to fail at a chosen point.
    """
    def setUp(self):
        super().setUp()
        fixture.write_tokenizer(self.folder, self.vocab, self.merges)
        self.sibling = Path(f"{self.output}.partial")
        self.sibling.write_bytes(b"unrelated")
        self.output.write_bytes(b"previous model")

    def check(self, replaced):
        self.assertEqual(self.sibling.read_bytes(), b"unrelated")
        if replaced:
            self.assertEqual(metadata(self.output)["tokenizer.ggml.eos_token_id"], fixture.EOS)
        else:
            self.assertEqual(self.output.read_bytes(), b"previous model")
        self.assertEqual({p.name for p in self.output.parent.iterdir()},
                         {"source", self.output.name, self.sibling.name})

    def write_gguf(self, path, merges=None, name="FireRed-OCR"):
        table = {**self.vocab, **self.added}
        writer = gguf.GGUFWriter(path, arch="qwen3vl")
        writer.add_name(name)
        writer.add_token_list(sorted(table, key=table.get))
        writer.add_token_merges([f"{a} {b}" for a, b in merges or self.merges])
        writer.add_eos_token_id(fixture.EOS)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

    def convert_with(self, shared):
        """Run the wrapper with shared(output path) in place of the shared converter."""
        spec = importlib.util.spec_from_file_location("firered_converter", CONVERTER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        argv = [str(CONVERTER), "--model", str(self.folder), "--output", str(self.output), "--fp16"]
        def invoke(command, check):
            self.assertEqual(command[command.index("--model") + 1], str(self.folder))
            self.assertEqual(command[command.index("--model-name") + 1], "FireRed-OCR")
            shared(command[command.index("--output") + 1])

        run = mock.Mock(side_effect=invoke)
        with mock.patch.object(module, "subprocess", mock.Mock(run=run)), mock.patch.object(sys, "argv", argv):
            module.main()

    def test_success_replaces_only_the_output(self):
        fixture.write_model(self.folder)
        run = convert(self.folder, self.output)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        self.check(replaced=True)

    def test_rejected_tokenizer_keeps_the_output(self):
        fixture.write_tokenizer(self.folder, self.vocab, self.merges, eos="<|endoftext|>")
        with self.assertRaisesRegex(ValueError, "EOS"):
            self.convert_with(self.write_gguf)
        self.check(replaced=False)

    def test_failed_shared_converter_keeps_the_output(self):
        def shared(path):
            Path(path).write_bytes(b"truncated")
            raise subprocess.CalledProcessError(1, "shared converter")

        with self.assertRaises(subprocess.CalledProcessError):
            self.convert_with(shared)
        self.check(replaced=False)

    def test_failed_validation_keeps_the_output(self):
        with self.assertRaisesRegex(ValueError, "merges differs"):
            self.convert_with(lambda path: self.write_gguf(path, self.merges[:-1]))
        self.check(replaced=False)

    def test_wrong_model_name_keeps_the_output(self):
        with self.assertRaisesRegex(ValueError, "general.name differs"):
            self.convert_with(lambda path: self.write_gguf(path, name="source"))
        self.check(replaced=False)

    def test_overlapping_conversions_do_not_share_files(self):
        paths = []

        def shared(path):
            paths.append(path)
            self.write_gguf(path)
            if len(paths) == 1:
                self.convert_with(shared)

        self.convert_with(shared)
        self.assertEqual(len(set(paths)), 2)
        self.check(replaced=True)

    def test_symlinked_output_stays_a_link(self):
        target = self.folder / "target.gguf"
        self.output.unlink()
        try:
            self.output.symlink_to(target)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("Windows account lacks symlink privileges")
            raise
        self.convert_with(self.write_gguf)
        self.assertTrue(self.output.is_symlink())
        self.assertTrue(target.is_file())
        self.check(replaced=True)


class HostedScoring(unittest.TestCase):
    def test_printed_digits_are_not_an_id_dump(self):
        ids = [22, 15, 19, 11, 20, 151645]
        gold = dict(ids=ids, text="704,5\n198,872,9707,13")
        log = "qwen2vl_ocr: loaded BPE tokenizer (151669 tokens, 151387 merges)"
        row = hosted.judge("digits", gold["text"], gold, log)
        self.assertEqual((row["id_dump"], row["exact"], row["correct"]), (False, True, True))
        self.assertEqual(row["tokenizer"], [151669, 151387])
        row = hosted.judge("digits", "22,15,19,11,20", gold, "")
        self.assertEqual((row["id_dump"], row["correct"], row["tokenizer"]), (True, False, None))

    def test_table_and_formula_content(self):
        table = "<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
                                    for row in hosted.TABLE) + "</table>"
        self.assertTrue(hosted.correct("table", table))
        self.assertFalse(hosted.correct("table", table.replace("18.25", "18.26")))
        formula = r"\[ x = \frac{-b \pm \sqrt{b^{2} - 4ac}}{2a} \]"
        self.assertTrue(hosted.correct("latex", formula))
        page = "\n".join([f"# {hosted.TITLE}", hosted.NOTE, table, hosted.FOOTER])
        self.assertFalse(hosted.correct("holdout", page))
        cells = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in hosted.LEDGER)
        page = "\n".join([f"# {hosted.TITLE}", hosted.NOTE, f"<table>{cells}</table>", hosted.FOOTER])
        self.assertTrue(hosted.correct("holdout", page))
        self.assertFalse(hosted.correct("holdout", page.replace(hosted.FOOTER, "")))
        self.assertFalse(hosted.correct("latex", formula.replace("4ac", "4a")))


@unittest.skipUnless(CLI, "CRISPEMBED_CLI is not set")
class CommandLine(FireRedCase):
    def read(self, model, *options, ban=None):
        env = {k: v for k, v in os.environ.items() if k != BAN}
        if ban is not None:
            env[BAN] = ban
        run = subprocess.run([CLI, "-m", str(model), "--ocr", str(IMAGE), "--ocr-max-tokens", "16", "-t", "1",
                              *options], capture_output=True, text=True, timeout=600, env=env)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        return run.stdout.strip(), run.stderr

    def test_printed_digits_and_id_dump(self):
        chain = [self.vocab[c] for c in "704,5"]
        fixture.write_tokenizer(self.folder, self.vocab, self.merges)
        fixture.write_model(self.folder, chain)
        run = convert(self.folder, self.output)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        text, log = self.read(self.output, "--ocr-prompt", "user")
        self.assertEqual(text, "704,5")
        self.assertIn("loaded BPE tokenizer (151669 tokens", log)
        self.assertNotIn("151645", text)

        stripped = self.output.with_name("stripped.gguf")
        rewrite(self.output, stripped, tokenizer=False)
        text, log = self.read(stripped, "--ocr-prompt", "user")
        self.assertEqual(text, ",".join(map(str, chain)))
        self.assertNotIn("loaded BPE tokenizer", log)
        # Both outputs match a digits-and-commas pattern. Only the tokenizer tells them apart.
        self.assertRegex(text, r"^\d+(,\d+)+$")
        self.assertRegex("704,5", r"^\d+(,\d+)+$")

    def test_secondary_stop_is_firered_only(self):
        fixture.write_tokenizer(self.folder, self.vocab, self.merges)
        fixture.write_model(self.folder, [self.vocab["A"], 151643, self.vocab["B"]])
        run = convert(self.folder, self.output)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        self.assertEqual(self.read(self.output)[0], "A")
        legacy = self.output.with_name("legacy.gguf")
        rewrite(self.output, legacy, "FireRed-OCR-Qwen3VL-2B", tokenizer=False)
        self.assertEqual(self.read(legacy)[0], str(self.vocab["A"]))
        sibling = self.output.with_name("firered-ocr.gguf")
        rewrite(self.output, sibling, "Qwen3-VL-2B-Instruct")
        self.assertTrue(self.read(sibling)[0].endswith("B"))

    def test_repeats_are_allowed_for_firered_only(self):
        """The model repeats <td> forever. A trigram ban breaks the second <td>."""
        chain = [self.vocab[c] for c in "<td>"]
        fixture.write_tokenizer(self.folder, self.vocab, self.merges)
        fixture.write_model(self.folder, chain, loop=True)
        run = convert(self.folder, self.output)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        free, ids = "<td>" * 4, ",".join(map(str, chain * 4))
        banned = self.read(self.output, ban="3")[0]
        self.assertTrue(banned.startswith("<td><t"))
        self.assertNotEqual(banned, free)
        self.assertEqual(self.read(self.output)[0], free)
        self.assertEqual(self.read(self.output, ban="")[0], free)

        # File names must not matter, so FireRed files get a neutral one and the others a FireRed one.
        for name, tokenizer in (("FireRed-OCR-Qwen3VL-2B", True), ("FireRed-OCR-Qwen3VL-2B", False)):
            with self.subTest(name=name, tokenizer=tokenizer):
                path = self.output.with_name("neutral.gguf")
                rewrite(self.output, path, name, tokenizer)
                self.assertEqual(self.read(path)[0], free if tokenizer else ids)
        for name in ("Qwen3-VL-2B-Instruct", "FireRed-OCR-2", "source", ""):
            with self.subTest(name=name):
                path = self.output.with_name("firered-ocr-f16.gguf")
                rewrite(self.output, path, name)
                self.assertEqual(self.read(path)[0], banned)
                self.assertEqual(self.read(path, ban="0")[0], free)


if __name__ == "__main__":
    unittest.main()
