"""Run the whole flow against a small stand-in CLI and downloader. python test_consumer.py"""
import copy
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consumer

HERE = Path(__file__).resolve().parent
REAL = consumer.expected(*(json.loads((HERE.parent / name).read_text()) for name in consumer.PINNED))
REV = "a" * 40

# Follows the download manager: offline refusal, curl then wget, digest check, rename, cached replay.
CLI = r'''#!@PYTHON@
import hashlib, json, os, subprocess, sys
from pathlib import Path
state = json.loads(Path("@STATE@").read_text())
bug, rows, gold, args = state["bug"], state["rows"], state["gold"], sys.argv[1:]
cache = Path(os.environ["HOME"]) / ".cache/crispembed"
def say(*x): print(*x, file=sys.stderr)
if "--list-models" in args:
    for name, row in rows.items():
        say(f"  {name:<40} {'apache-2.0':<14} {row['size']:<9} {'':<22} FireRed" + (" [cached]" if (cache / row["file"]).exists() else ""))
    sys.exit(0)
model = args[args.index("-m") + 1]
if model not in rows:
    say(f"Unknown model: '{model}'"); sys.exit(0 if bug == "unknown" else 1)
row, path = rows[model], cache / rows[model]["file"]
offline = "--offline" in args or (os.environ.get("CRISPEMBED_OFFLINE") == "1" and bug != "env")
if bug == "stale" and (cache / "firered-ocr-q8_0.gguf").exists():
    path = cache / "firered-ocr-q8_0.gguf"
if not path.exists():
    if offline and bug != "online":
        say(f"Model '{model}' is not cached and offline mode is on (x)"); sys.exit(1)
    cache.mkdir(parents=True, exist_ok=True)
    part = Path(str(path) + ".tmp")
    for tool, flag in (("curl", "-o"), ("wget", "-O")):
        subprocess.run([tool, flag, str(part), row["url"]])
        good = hashlib.sha256(part.read_bytes()).hexdigest() == row["pin"]
        if good or bug == "accept": break
        say("SHA-256 MISMATCH for x")
        if bug != "partial": part.unlink()
    else:
        say("Download failed."); sys.exit(1)
    part.rename(path)
    say(f"Downloaded to {path}")
elif bug == "refetch":
    subprocess.run(["curl", "-o", str(cache / "again"), row["url"]])
prompt = "--ocr-prompt" in args
image = Path(args[args.index("--ocr") + 1]).name
case = {"digits.png": "digits", "table.png": "table", "fox.png": "sentence"}[image] + ("" if prompt else "-builtin")
want = gold["models"][model]["cases"][case]
ids, text = list(want["ids"]), want["text"]
if bug == "ids" and offline and case == "table": ids[3] += 1
if bug == "text" and offline and case == "digits": text = " ".join(map(str, ids))
say("loaded BPE tokenizer (151669 tokens, 151387 merges)")
if prompt: say(f"prompt tokenized to {gold['prompt_tokens']} tokens")
say(f"detected FireRed-OCR from general.name, no-repeat n-gram {3 if bug == 'ban' else 0}")
for n, token in enumerate(ids): say(f"gen[{n}]: token={token}")
print(text)
'''


def flow(folder, bug=""):
    folder = Path(folder)
    gold, rows, blobs = copy.deepcopy(REAL), {}, {}
    for alias, kind in consumer.ALIASES.items():
        data = kind.encode() * 3000
        digest = hashlib.sha256(data).hexdigest()
        gold["models"][alias].update(sha256=digest, bytes=len(data))
        file = f"firered-ocr-{kind}-{digest[:12]}.gguf"
        rows[alias] = dict(file=file, url=f"{consumer.HUB}{REV}/{file}", size="2.3 GB", license="apache-2.0", pin=digest)
        blobs[rows[alias]["url"]] = data.decode()
    real = folder / "real"
    real.mkdir()
    (real / "blobs.json").write_text(json.dumps(blobs))
    for name in ("curl", "wget"):
        (real / name).write_text(f"#!{sys.executable}\nimport json, sys\n"
                                 f"open(sys.argv[2], 'w').write(json.load(open('{real}/blobs.json'))[sys.argv[-1]])\n")
        (real / name).chmod(0o755)
    (folder / "state.json").write_text(json.dumps(dict(bug=bug, rows=rows, gold=gold)))
    cli = folder / "crispembed"
    cli.write_text(CLI.replace("@PYTHON@", sys.executable).replace("@STATE@", str(folder / "state.json")))
    cli.chmod(0o755)
    out = folder / "out"
    out.mkdir()
    images = {name: folder / Path(path).name for name, (path, _) in consumer.CASES.items()}
    with mock.patch.dict(os.environ, PATH=f"{real}{os.pathsep}{os.environ['PATH']}"), \
            contextlib.redirect_stdout(io.StringIO()):
        session = consumer.Session(cli, folder / "run", out)
        report = consumer.exercise(session, rows, gold, images, lambda report: None)
    return report, gold


def failures(report, gold):
    return [name for name, good in consumer.judge(report, gold).items() if not good]


@unittest.skipUnless(os.name == "posix", "Uses executable scripts and POSIX process groups")
class Flow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.report, cls.gold = flow(cls.temp.name)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_correct_cli_passes(self):
        self.assertEqual(failures(self.report, self.gold), [])
        self.assertEqual(len(consumer.judge(self.report, self.gold)), 91)

    def test_faulty_cli_is_caught(self):
        for bug, check in dict(unknown="missing-alias.refused", env="firered-ocr.cold-env.network",
                               online="firered-ocr-f16.cold-flag.network", stale="firered-ocr.stale.refused",
                               accept="firered-ocr.flipped.refused", partial="firered-ocr.wrong.files",
                               refetch="firered-ocr-f16.offline-table.network", ids="firered-ocr.offline-table.decoded",
                               text="firered-ocr-f16.offline-digits.decoded", ban="firered-ocr.download.decoded").items():
            with self.subTest(bug), tempfile.TemporaryDirectory() as folder:
                self.assertIn(check, failures(*flow(folder, bug)))

    def test_missing_or_altered_steps_fail(self):
        def alias(report):
            return report["aliases"]["firered-ocr-f16"]
        for name, change, check in (
                ("no alias", lambda r: r["aliases"].pop("firered-ocr-f16"), "firered-ocr-f16.download.sha256"),
                ("no replay", lambda r: alias(r)["replay"].pop("table"), "firered-ocr-f16.offline-table.decoded"),
                ("no flip", lambda r: alias(r).pop("flipped"), "firered-ocr-f16.flipped.refused"),
                ("timeout", lambda r: alias(r)["wrong"].update(rc=124), "firered-ocr-f16.wrong.refused"),
                ("digest", lambda r: alias(r)["file"].update(sha256="0" * 64), "firered-ocr-f16.download.sha256"),
                ("rewritten", lambda r: alias(r).update(sha256_after="0" * 64), "firered-ocr-f16.unchanged"),
                ("touched", lambda r: alias(r)["replay"]["digits"].update(files={}), "firered-ocr-f16.offline-digits.cache"),
                ("both cached", lambda r: alias(r)["cached"].insert(0, "firered-ocr"), "firered-ocr-f16.only_cached")):
            with self.subTest(name):
                report = copy.deepcopy(self.report)
                change(report)
                self.assertIn(check, failures(report, self.gold))


@unittest.skipUnless(os.name == "posix", "Uses executable scripts and POSIX process groups")
class Limits(unittest.TestCase):
    def test_hung_downloader_is_stopped(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(folder)
            cli = folder / "cli"
            cli.write_text("#!/bin/sh\necho partial\nsleep 60 & wait\n")
            cli.chmod(0o755)
            session = consumer.Session(cli, folder / "run", folder)
            row = session.run("hung", session.home("home"), [], limit=1)
            self.assertEqual((row["rc"], row["text"]), (124, "partial"))
            self.assertLess(row["seconds"], 20)


class Inputs(unittest.TestCase):
    def tree(self, folder, change=lambda rows: None):
        rows = {alias: dict(file=f"firered-ocr-{kind}-{REAL['models'][alias]['sha256'][:12]}.gguf",
                            pin=REAL["models"][alias]["sha256"], size=size, license="apache-2.0", rev=REV)
                for (alias, kind), size in zip(consumer.ALIASES.items(), ("2.3 GB", "4.9 GB"))}
        change(rows)
        for name in consumer.REGISTRY:
            (Path(folder) / name).parent.mkdir(parents=True, exist_ok=True)
        # URLs are split over two literals, as the real table does.
        (Path(folder) / consumer.REGISTRY[0]).write_text("".join(
            f'    {{"{a}", "{r["file"]}",\n     "{consumer.HUB}"\n     "{r["rev"]}/{r["file"]}",\n'
            f'     "FireRed", "{r["size"]}", "{r["license"]}"}},\n' for a, r in rows.items()))
        (Path(folder) / consumer.REGISTRY[1]).write_text("".join(
            f'    {{ "{consumer.HUB}{r["rev"]}/{r["file"]}",\n      "{r["pin"]}" }},\n' for r in rows.values()))
        return consumer.registry_errors(consumer.registry(folder), REAL)

    def test_registry(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.tree(folder), [])
            self.assertEqual(self.tree(folder, lambda r: r["firered-ocr"].update(rev="main")), [])
            for key, value, error in (("pin", "0" * 64, "pin"), ("license", "mit", "license"), ("rev", "v1", "immutable"),
                                      ("file", consumer.STALE, "new_name"), ("size", "4.9 GB", "size")):
                with self.subTest(key):
                    self.assertEqual(self.tree(folder, lambda r: r["firered-ocr"].update({key: value})),
                                     [f"firered-ocr: registry {error}"])

    def test_prepare_embeds_checked_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            self.tree(folder)
            target = Path(folder) / "kernel"
            consumer.prepare(REV, "someone", target, folder)
            meta = json.loads((target / "kernel-metadata.json").read_text())
            self.assertEqual((meta["is_private"], meta["enable_gpu"]), ("true", "false"))
            space = dict(__name__="kernel", __file__=str(target / "consumer.py"))
            exec(compile((target / "consumer.py").read_text(), "consumer.py", "exec"), space)
            self.assertEqual(space["CONFIG"]["gold"], REAL)
            self.assertEqual(set(space["CONFIG"]["overlay"]), set(consumer.REGISTRY))
            self.tree(folder, lambda r: r["firered-ocr"].update(pin="0" * 64))
            with self.assertRaises(AssertionError):
                consumer.prepare(REV, "someone", Path(folder) / "other", folder)

    @unittest.skipUnless(os.name == "posix", "Uses executable scripts and POSIX process groups")
    def test_receipt_is_sanitized(self):
        with tempfile.TemporaryDirectory() as folder:
            report, _ = flow(folder)
            raw = dict(result=report, receipts={n: consumer.sha256(HERE.parent / n) for n in consumer.PINNED})
            (Path(folder) / "report.json").write_text(json.dumps(raw))
            with contextlib.redirect_stdout(io.StringIO()):
                consumer.reduce(folder, Path(folder) / "receipt.json")
            text = (Path(folder) / "receipt.json").read_text()
            self.assertNotIn(folder, text)
            # The tiny stand-in models are not the pinned ones, and the receipt must say so.
            self.assertIn("firered-ocr.download.sha256", json.loads(text)["failed"])


if __name__ == "__main__":
    unittest.main()
