#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Document splitting through every host surface that can run here.

Uses a hand-written two-tree model, so it needs no download: a page starts a
document when it says "Page 1 of N"; dark pages get a higher probability. This
checks the wiring, not the shipped model (see test-pagecleave for that).

    python tests/test_doc_split.py --lib build/libcrispembed.so \\
        --cli build/crispembed --server build/crispembed-server \\
        --pdfium libpdfium.so
    # --dart also runs the shipped Dart wrapper (needs the Dart SDK and pub.dev)
    # with PP-OCRv6 models: the real pipeline step, through Python, CLI and server
    ... --ocr-det PP-OCRv6_small_det-f16.gguf --ocr-rec PP-OCRv6_small_rec-q8-head.gguf
Every option but --lib is optional; the checks that need a missing one are
listed as skipped.
"""
import argparse
import json
import math
import os
import shutil
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests")]
ARGS = argparse.Namespace()

PAGE_ONE, DARK_SHARE = 360, 334  # tpl_cur_page_one_marker, cur_ink_dark_share
TEXTS = ["Invoice\nPage 1 of 2\ntotal", "Invoice\nPage 2 of 2\nend", "Letter\nPage 1 of 1\nhello",
         "Report\nPage 1 of 3\nintro", "Report\nPage 2 of 3\nbody", "Report\nPage 3 of 3\nend"]
WANT = [(1, 2), (3, 3), (4, 6)]
START, INSIDE, DARK = 2.0, -3.0, 0.5


DART_MAIN = r"""
import 'dart:convert';
import 'dart:typed_data';
import 'package:doc_split_test/src/crispembed.dart';
import 'package:doc_split_test/src/doc_split.dart';
import 'package:doc_split_test/src/marker.dart';

List<List<int>> spans(List<SplitDocument> documents) =>
    [for (final d in documents) [d.firstPage, d.lastPage]];

void main(List<String> a) {
  final s = CrispDocSplit(a[1], libPath: a[0]);
  final texts = (jsonDecode(a[2]) as List).cast<String>();
  final light = s.prepareFile(a[3]), dark = s.prepareFile(a[4]);
  final raw = s.prepare(
      Uint8List(255 * 330 * 3)..fillRange(0, 255 * 330 * 3, 10), 255, 330, 3);
  final squares = [light, light, dark, light, light, light];
  final result = {
    'cut': s.defaultCut,
    'text': spans(s.split(texts)),
    'one': spans(s.split(texts, cut: 1)),
    'none': spans(s.split([])),
    'images': spans(s.split(texts, squares: squares)),
    'probabilities': s.probabilities,
    'squares_equal': base64Encode(raw) == base64Encode(dark),
  };
  var errors = 0;
  for (final call in <void Function()>[
    () => s.split(texts, cut: 2),
    () => s.split(texts, squares: [light]),
    () => s.prepare(Uint8List(5), 2, 2, 1),
    () => CrispDocSplit('/nonexistent.json', libPath: a[0]),
  ]) {
    try {
      call();
    } catch (_) {
      errors++;
    }
  }
  s.dispose();
  result['errors'] = errors;
  // Tear-offs keep the pipeline and Marker steps in the compiled program.
  final steps = <Function>[
    (CrispOcrOrchestrator o) => o.setDocSplit(null),
    (CrispOcrOrchestrator o) => o.documents(),
    (CrispOcrOrchestrator o) => o.resetPages(),
    (CrispMarker m) => m.splitDocuments(''),
  ];
  assert(steps.length == 4);
  print(jsonEncode(result));
}
"""


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def toy_model():
    def tree(feature, threshold, low, high):
        return {"feature": [feature, -1, -1], "threshold": [threshold, 0, 0], "missing_left": [1, 0, 0],
                "left": [1, -1, -1], "right": [2, -1, -1], "value": [0, low, high]}
    return {"format": "pagecleave-trees-2", "n_features": 401, "baseline": 0.0, "decision_cut": 0.48,
            "trees": [tree(PAGE_ONE, 0.5, INSIDE, START), tree(DARK_SHARE, 0.5, 0.0, DARK)]}


def page_image(dark):
    return np.full((330, 255, 3), 10 if dark else 250, dtype=np.uint8)


class DocSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.model = str(cls.dir / "toy.json")
        Path(cls.model).write_text(json.dumps(toy_model()), encoding="utf-8")
        cls.text = cls.dir / "pages.txt"
        cls.text.write_text("".join(t + "\f" for t in TEXTS), encoding="utf-8")
        cls.images = []
        for i in range(len(TEXTS)):  # page 3 is dark
            path = cls.dir / f"p{i + 1}.ppm"
            path.write_bytes(b"P6\n255 330\n255\n" + page_image(i == 2).tobytes())
            cls.images.append(str(path))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def need(self, name):
        if not getattr(ARGS, name):
            self.skipTest(f"--{name.replace('_', '-')} not given")
        return getattr(ARGS, name)

    def splitter(self):
        from crispembed import CrispDocSplit
        return CrispDocSplit(self.model, lib_path=ARGS.lib)

    def assertSpans(self, documents, want=WANT):
        spans = [(d["first_page"], d["last_page"]) if isinstance(d, dict) else tuple(d[:2]) for d in documents]
        self.assertEqual(spans, want)

    # -- Python over the C ABI ------------------------------------------------
    def test_python(self):
        s = self.splitter()
        self.assertEqual(s.default_cut, 0.48)
        self.assertSpans(s.split(TEXTS))
        np.testing.assert_allclose(s.probabilities[1:], [sigmoid(x) for x in (-3, 2, 2, -3, -3)], rtol=1e-12)
        documents = s.split(TEXTS, self.images)
        self.assertSpans(documents)
        self.assertAlmostEqual(documents[1].start_probability, sigmoid(START + DARK), places=12)
        self.assertAlmostEqual(documents[2].start_probability, sigmoid(START), places=12)
        arrays = [page_image(i == 2) for i in range(len(TEXTS))]
        squares = [s.prepare(a) for a in arrays]
        self.assertEqual(s.split(TEXTS, arrays), documents)
        self.assertEqual(s.split(TEXTS, squares), documents)
        np.testing.assert_array_equal(squares[0], s.prepare(self.images[0]))
        self.assertSpans(s.split(TEXTS, cut=0.0), [(i, i) for i in range(1, 7)])
        self.assertSpans(s.split(TEXTS, cut=1.0), [(1, 6)])
        self.assertEqual(s.split([]), [])
        self.assertSpans(s.split(["only"]), [(1, 1)])

    def test_python_errors(self):
        from crispembed import CrispDocSplit
        s = self.splitter()
        for call in (lambda: s.split(TEXTS, cut=1.5), lambda: s.split(TEXTS, self.images[:1]),
                     lambda: s.prepare(str(self.dir / "missing.png")), lambda: s.prepare(np.zeros((4, 4)))):
            self.assertRaises(ValueError, call)
        bad = self.dir / "bad.json"
        bad.write_text("{}")
        self.assertRaises(RuntimeError, CrispDocSplit, str(bad), lib_path=ARGS.lib)
        s.close()
        self.assertRaises(RuntimeError, s.split, TEXTS)

    def test_disabled_by_environment(self):
        code = ("import sys; from crispembed import CrispDocSplit\n"
                "try: CrispDocSplit(sys.argv[1], lib_path=sys.argv[2])\n"
                "except RuntimeError as e: print(e)")
        for value, disabled in (("0", True), ("off", True), ("1", False)):
            run = subprocess.run([sys.executable, "-c", code, self.model, ARGS.lib], capture_output=True, text=True,
                                 timeout=60, env={**os.environ, "CRISPEMBED_DOC_SPLIT": value,
                                                  "PYTHONPATH": str(ROOT / "python")})
            self.assertEqual("CRISPEMBED_DOC_SPLIT" in run.stdout, disabled, run.stdout + run.stderr)

    # -- Marker: a PDF that holds several documents ---------------------------
    def test_marker(self):
        pdfium = self.need("pdfium")
        import test_marker_real_pdf as real
        from crispembed import CrispMarker
        os.environ["CRISPEMBED_MARKER"] = "1"
        original = real.TEXT
        real.TEXT = ("Letter A, Page 1 of 1", "Letter B, Page 1 of 2", "Letter B, Page 2 of 2")
        try:
            pdf = self.dir / "stack.pdf"
            pdf.write_bytes(real.owned_pdf())
        finally:
            real.TEXT = original
        with CrispMarker(lib_path=ARGS.lib, pdfium_path=pdfium, mode="text") as marker:
            self.assertRaises(RuntimeError, marker.split_documents, self.model)
            marker.convert(str(pdf))
            self.assertSpans(marker.split_documents(self.model), [(1, 1), (2, 3)])
            self.assertSpans(marker.split_documents(self.model, cut=1.0), [(1, 3)])
        with CrispMarker(lib_path=ARGS.lib, pdfium_path=pdfium, mode="text", first_page=1) as marker:
            marker.convert(str(pdf))
            self.assertSpans(marker.split_documents(self.model), [(2, 3)])
        if ARGS.marker_cli:
            out = self.dir / "stack.md"
            subprocess.run([ARGS.marker_cli, str(pdf), "--output", str(out), "--mode", "text", "--pdfium", pdfium,
                            "--doc-split", self.model], check=True, capture_output=True, timeout=60)
            self.assertTrue(out.is_file())
            metadata = json.loads((self.dir / "stack_meta.json").read_text(encoding="utf-8"))
            self.assertGreater(len(metadata), 1)
            self.assertSpans(metadata["documents"], [(1, 1), (2, 3)])

    # -- Dart: the shipped wrapper, as a plain FFI consumer --------------------
    def test_dart(self):
        self.need("dart")
        package = self.dir / "dart"
        (package / "bin").mkdir(parents=True)
        shutil.copytree(ROOT / "flutter/crispembed/lib/src", package / "lib/src",
                        ignore=shutil.ignore_patterns("*_web.dart"))
        (package / "pubspec.yaml").write_text('name: doc_split_test\nenvironment:\n  sdk: ">=3.0.0 <4.0.0"\n'
                                              'dependencies:\n  ffi: 2.2.0\n')
        (package / "bin/main.dart").write_text(DART_MAIN)
        for command in (["pub", "get"],
                        ["analyze", "--no-fatal-warnings", "bin", "lib/src/doc_split.dart", "lib/src/marker.dart",
                         "lib/src/crispembed.dart"]):
            run = subprocess.run(["dart", *command], cwd=package, capture_output=True, text=True, timeout=240)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        run = subprocess.run(["dart", "run", "bin/main.dart", ARGS.lib, self.model, json.dumps(TEXTS), self.images[0],
                              self.images[2]], cwd=package, capture_output=True, text=True, timeout=240)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        out = json.loads(run.stdout.splitlines()[-1])
        want = [list(s) for s in WANT]
        self.assertEqual([out["text"], out["images"], out["one"], out["none"]], [want, want, [[1, 6]], []])
        self.assertAlmostEqual(out["probabilities"][2], sigmoid(START + DARK), places=12)
        self.assertEqual([out["cut"], out["squares_equal"], out["errors"]], [0.48, True, 4])

    # -- CLI ------------------------------------------------------------------
    def cli(self, *args, ok=True):
        run = subprocess.run([self.need("cli"), *args], capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode == 0, ok, run.stdout + run.stderr)
        return run

    def test_cli(self):
        pages = [x for p in self.images for x in ("--doc-page", p)]
        base = ["--doc-split", self.model, "--doc-text", str(self.text)]
        out = json.loads(self.cli(*base, *pages, "--json").stdout)
        self.assertSpans(out["documents"])
        self.assertEqual(out["n_pages"], len(TEXTS))
        self.assertAlmostEqual(out["probabilities"][2], sigmoid(START + DARK), places=5)
        plain = self.cli(*base, *pages, "--doc-split-cut", "1").stdout.split()
        self.assertEqual(plain, ["1-6", "1.0000"])
        self.assertIn("less accurate", self.cli(*base).stderr)
        self.assertIn("error", self.cli("--doc-split", self.model, ok=False).stderr)
        self.assertIn("error", self.cli(*base, *pages[:2], ok=False).stderr)
        for cut in ("o.6", "0.5x", "-1", "2", "nan", ""):
            self.assertIn("between 0 and 1", self.cli(*base, "--doc-split-cut", cut, ok=False).stderr)

    # -- Server ---------------------------------------------------------------
    def post(self, port, body):
        request = urllib.request.Request(f"http://127.0.0.1:{port}/doc/split", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=120) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    def serve(self, *args):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        log = open(self.dir / f"server-{port}.log", "w+")
        process = subprocess.Popen([self.need("server"), "--doc-split", self.model, "--port", str(port), *args],
                                   stdout=log, stderr=log)

        def stop():
            process.terminate()
            process.wait(timeout=30)
            log.close()
        self.addCleanup(stop)
        for _ in range(300):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    self.assertTrue(json.load(r)["doc_split"])
                return port
            except OSError:
                if process.poll() is not None:
                    break
                time.sleep(0.1)
        log.seek(0)
        self.fail("server did not start:\n" + log.read())

    def test_server(self):
        self.need("server")
        port = self.serve("--image-root", str(self.dir))
        status, out = self.post(port, {"texts": TEXTS, "images": self.images})
        self.assertEqual(status, 200, out)
        self.assertSpans(out["documents"])
        self.assertAlmostEqual(out["probabilities"][2], sigmoid(START + DARK), places=5)
        status, out = self.post(port, {"texts": TEXTS, "cut": 1})
        self.assertEqual(status, 200, out)
        self.assertSpans(out["documents"], [(1, 6)])
        for body, code in (({}, 400), ({"texts": TEXTS, "images": self.images[:1]}, 400),
                           ({"texts": TEXTS, "cut": 2}, 400), ({"texts": TEXTS, "cut": -0.5}, 400),
                           ({"texts": ["a"], "images": ["/etc/hostname"]}, 400),
                           ({"texts": ["a"], "images": [str(self.dir / "missing.png")]}, 400),
                           ({"images": self.images}, 503)):
            status, out = self.post(port, body)
            self.assertEqual(status, code, (body, out))
            self.assertIn("error", out)

    # -- The OCR pipeline step ------------------------------------------------
    def rendered_pages(self):
        det, rec = self.need("ocr_det"), self.need("ocr_rec")
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.load_default(size=34)
        paths = []
        for i, text in enumerate(TEXTS):
            image = Image.new("RGB", (900, 500), "white")
            ImageDraw.Draw(image).multiline_text((60, 60), text, fill="black", font=font, spacing=40)
            paths.append(str(self.dir / f"r{i + 1}.png"))
            image.save(paths[-1])
        return det, rec, paths

    def test_pipeline_python(self):
        det, rec, paths = self.rendered_pages()
        from crispembed import CrispOcrOrchestrator
        stage = {"engine": 16, "model_a": det, "model_b": rec, "det_prob_threshold": 0.2, "det_box_threshold": 0.45}
        ocr = CrispOcrOrchestrator(stages=[stage], router=False, lib_path=ARGS.lib)
        ocr.run(paths[0])
        self.assertEqual(ocr.documents(), [])  # off by default: nothing is recorded
        ocr.set_doc_split(self.model)
        for path in paths:
            ocr.run(path)
        self.assertSpans(ocr.documents())
        ocr.reset_pages()
        self.assertEqual(ocr.documents(), [])
        ocr.run(paths[3])
        ocr.run(paths[4])
        self.assertSpans(ocr.documents(), [(1, 2)])
        ocr.set_doc_split(None)
        self.assertEqual(ocr.documents(), [])
        self.assertRaises(RuntimeError, ocr.set_doc_split, str(self.dir / "missing.json"))

    def test_pipeline_cli_and_server(self):
        self.need("cli"), self.need("server")
        det, rec, paths = self.rendered_pages()
        pages = [x for p in paths for x in ("--ocr-pipeline", p)]
        out = json.loads(self.cli("--doc-split", self.model, "--ocr-engine", "ppocrv6", "--ocr-det", det,
                                  "--ocr-rec", rec, *pages, "--json").stdout)
        self.assertSpans(out["documents"])
        port = self.serve("--image-root", str(self.dir), "--ocr-pipeline", "--ocr-engine", "ppocrv6",
                          "--ocr-det", det, "--ocr-rec", rec)
        status, out = self.post(port, {"images": paths})
        self.assertEqual(status, 200, out)
        self.assertSpans(out["documents"])
        self.assertEqual(len(out["texts"]), len(TEXTS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lib", required=True)
    for name in ("cli", "server", "marker-cli", "pdfium", "ocr-det", "ocr-rec"):
        parser.add_argument("--" + name)
    parser.add_argument("--dart", action="store_true")
    ARGS, rest = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
