#!/usr/bin/env python3
"""The diacritizer through every client, on the tiny random models of
tests/diacritizer_fixture.h. No published weights are needed.

    python tests/test_diacritizer_clients.py --lib build/libcrispembed.so \\
        --cli build/crispembed --dart

--dart runs the shipped Dart wrapper (needs the Dart SDK and pub.dev). Checks
that need a missing option are listed as skipped.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
ARGS = None
DART_MAIN = """
import 'dart:convert';
import 'package:diacritizer_test/src/diacritizer.dart';

void main(List<String> a) {
  final d = CrispDiacritizer(a[1], libPath: a[0]);
  final r = d.restore(a[2]), kept = d.restore(a[3], skipMarkedWords: true);
  final read = d.readWords(a[2], doubtful: 2);
  final result = {
    'text': r.text,
    'language': d.language,
    'letters': [for (final l in r.letters) [l.text, l.inputOffset, l.added]],
    'kept': kept.text,
    'read': read.text,
    'words': [for (final w in read.words) [w.text, w.inputOffset, w.inputLength, w.certainty, w.readings]],
    'empty': d.restore('').text,
    'bom': d.restore('\\uFEFF\\uFEFF.').text.codeUnits,
  };
  d..dispose()..dispose();
  var errors = 0;
  for (final f in [() => d.restore('a'), () => CrispDiacritizer('missing.gguf', libPath: a[0])]) {
    try {
      f();
    } on StateError {
      errors++;
    }
  }
  print(jsonEncode({...result, 'errors': errors}));
}
"""


def fixture():
    """The first model, and a text with what it has to become."""
    header = (ROOT / "tests/diacritizer_fixture.h").read_text(encoding="utf-8")
    data = re.search(r"lstm_model\[\] = \{(.*?)\}", header, re.S)[1]
    text = lambda name: bytes(  # noqa: E731
        re.search(name + r'\[\] = "(.*?)";', header)[1], "ascii").decode("unicode_escape").encode("latin-1").decode("utf-8")
    return bytes(int(n) for n in data.split(",") if n.strip()), text("lstm_text"), text("lstm_marked")


class Clients(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.temporary.name)
        data, cls.text, cls.marked = fixture()
        cls.model = str(cls.dir / "toy.gguf")
        Path(cls.model).write_bytes(data)
        # The first word has a mark already.
        first, cls.rest = cls.text.split(" ", 1)
        cls.partly = first[0] + "\u0323" + first[1:] + " " + cls.rest

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def need(self, name):
        value = getattr(ARGS, name)
        if not value:
            self.skipTest(f"--{name} not given")
        return value

    def letters(self, found):
        """Every labelled letter: text, offset in the input, number of new marks."""
        data = self.text.encode()
        self.assertTrue(found)
        for text, offset, added in found:
            base = "".join(c for c in text if not unicodedata.combining(c))
            self.assertTrue(data[offset:].startswith(base.encode()))
            self.assertEqual(added, len(text) - len(base))

    def words(self, found, doubtful):
        """Every word: text, offset and length in the input, certainty, other readings."""
        bare = lambda s: "".join(c for c in s if not unicodedata.combining(c))  # noqa: E731
        data = self.text.encode()
        # Runs of letters, also with a joiner inside. The model has marks for a, b and c.
        expected = [w for w in re.findall("[a-z\u200d]+", self.text) if re.search("[abc]", w)]
        self.assertEqual([data[at:at + length].decode() for _, at, length, _, _ in found], expected)
        for text, at, length, certainty, readings in found:
            self.assertTrue(0 < certainty <= 1)
            self.assertEqual(len(set(readings) - {text}), 2 if certainty < doubtful else 0)
            self.assertEqual({bare(r) for r in [text, *readings]}, {data[at:at + length].decode()})

    def test_python(self):
        from crispembed import CrispDiacritizer
        lib = self.need("lib")
        with CrispDiacritizer(self.model, lib_path=lib) as d:
            result = d.restore(self.text)
            self.assertEqual(result.text, self.marked)
            self.letters([(m.text, m.input[0], m.added) for m in result.letters])
            self.assertTrue(all(0 < m.probability <= 1 for m in result.letters))
            for doubtful in (2, 0.4, 0):
                read = d.read_words(self.text, doubtful=doubtful)
                self.assertEqual(read.text, self.marked)
                self.words([(w.text, *w.input, w.certainty, w.readings) for w in read.words], doubtful)
            self.assertEqual(d.read_words(""), ("", []))
            kept = d.restore(self.partly, skip_marked_words=True).text
            self.assertEqual(kept.split(" ")[0], self.partly.split(" ")[0])
            self.assertNotEqual(d.restore(self.partly).text.split(" ")[0], self.partly.split(" ")[0])
            self.assertEqual(d.restore("").text, "")
            self.assertTrue(d.language)
        self.assertRaises(RuntimeError, d.restore, "a")
        broken = self.dir / "broken.gguf"
        broken.write_bytes(Path(self.model).read_bytes()[:500])
        self.assertRaises(RuntimeError, CrispDiacritizer, str(broken), lib_path=lib)

    def cli(self, *args, data=None):
        return subprocess.run([self.need("cli"), "--diacritize", self.model, *args], input=data, capture_output=True, timeout=60)

    def test_cli(self):
        self.assertEqual(self.cli(self.text, "a").stdout.decode().splitlines()[0], self.marked)
        # A file or standard input keeps its line ends, whatever they are.
        path = self.dir / "text.txt"
        for end in ("", "\n", "\r\n\r\n"):
            path.write_bytes((self.text + end).encode())
            for run in (self.cli("-f", str(path)), self.cli(data=(self.text + end).encode())):
                self.assertEqual((run.returncode, run.stderr), (0, b""))
                self.assertEqual(re.sub("[\u0300-\u036f]", "", run.stdout.decode()), self.text + end)
        out = json.loads(self.cli("--json", self.text).stdout)
        self.assertEqual(out["text"], self.marked)
        self.letters([(m["text"], m["input"][0], m["added"]) for m in out["letters"]])
        self.words([(w["text"], *w["input"], w["certainty"], w["readings"]) for w in out["words"]], 0.8)
        kept = self.cli("--skip-marked-words", self.partly).stdout.decode()
        self.assertEqual(kept.split(" ")[0], self.partly.split(" ")[0])
        self.assertEqual(self.cli(data=b"\xff").returncode, 1)
        self.assertEqual(self.cli("-f", str(self.dir / "missing.txt")).returncode, 1)

    def test_dart(self):
        self.need("dart")
        package = self.dir / "dart"
        (package / "bin").mkdir(parents=True)
        (package / "lib/src").mkdir(parents=True)
        shutil.copy(ROOT / "flutter/crispembed/lib/src/diacritizer.dart", package / "lib/src")
        (package / "pubspec.yaml").write_text('name: diacritizer_test\nenvironment:\n  sdk: ">=3.0.0 <4.0.0"\n'
                                              'dependencies:\n  ffi: 2.2.0\n')
        (package / "bin/main.dart").write_text(DART_MAIN)
        for command in (["pub", "get"], ["analyze"],
                        ["run", "bin/main.dart", str(Path(self.need("lib")).resolve()), self.model, self.text, self.partly]):
            run = subprocess.run(["dart", *command], cwd=package, capture_output=True, text=True, timeout=240)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        out = json.loads(run.stdout.splitlines()[-1])
        self.assertEqual((out["text"], out["empty"], out["errors"]), (self.marked, "", 2))
        self.assertEqual(out["bom"], [0xFEFF, 0xFEFF, ord(".")])
        self.letters(out["letters"])
        self.assertEqual(out["read"], self.marked)
        self.words(out["words"], 2)
        self.assertEqual(out["kept"].split(" ")[0], self.partly.split(" ")[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--lib")
    parser.add_argument("--cli")
    parser.add_argument("--dart", action="store_true")
    ARGS, rest = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
