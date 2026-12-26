"""Check an entire local v2 grid or published v3 collection, optionally through the main CLI and HTTP server."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import socket
import subprocess as sp
import time
from urllib.request import Request, urlopen

SAMPLES = {
    "ar": "سافر أحمد إلى دمشق. هل قرأ الكتاب؟",
    "la": "Mārcus librum legit. Quid vidit?",
    "grc": "Ὁ παῖς γράφει. τί γράφει;",
    "he": "הוועדה דנה בהצעה. מִי דִּבֵּר?",
    "fa": "کتاب را می‌خوانم. کجا می‌روی؟",
}


def check(doc, text):
    assert doc["text"] == text
    encoded = text.encode()
    tokens = doc["tokens"]
    last = 0
    for tok in tokens:
        start, end = tok["start"], tok["end"]
        assert last <= start < end <= len(encoded)
        assert not encoded[last:start].strip()
        assert encoded[start:end].decode() == tok["text"]
        assert tok["pos"] and tok["dep"]
        last = end
    assert not encoded[last:].strip()
    assert len(doc["sentences"]) == 2
    previous = 0
    for begin, end in doc["sentences"]:
        assert begin == previous and begin < end <= len(tokens)
        previous = end
        roots = [i for i in range(begin, end) if tokens[i]["dep"] == "root"]
        assert len(roots) == 1 and tokens[roots[0]]["head"] == roots[0]
        for i in range(begin, end):
            seen = set()
            while i != roots[0]:
                assert begin <= i < end and i not in seen
                seen.add(i)
                i = tokens[i]["head"]
    assert previous == len(tokens)
    spans = {(t["start"], t["end"]) for t in tokens}
    for ent in doc["entities"]:
        assert (ent["start"], ent["end"]) in spans
        assert ent["label"] in ("PER", "ORG", "LOC")


def http(server, lang, path, doc):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [server, "--host", "127.0.0.1", "--port", str(port), "--nlp", lang, path]
    with sp.Popen(args, stdout=sp.DEVNULL) as proc:
        try:
            for _ in range(200):
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited with {proc.returncode}")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                        break
                except OSError:
                    time.sleep(0.05)
            for route in ["nlp", "arabic"] if lang == "ar" else ["nlp"]:
                request = Request(
                    f"http://127.0.0.1:{port}/{route}/analyze",
                    json.dumps({"text": doc["text"]}).encode(),
                    {"Content-Type": "application/json"},
                )
                with urlopen(request, timeout=10) as result:
                    assert json.load(result) == doc
        finally:
            proc.terminate()
            try:
                proc.wait(5)
            except sp.TimeoutExpired:
                proc.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standalone", type=Path)
    parser.add_argument(
        "models", type=Path, help="directory containing the local GGUFs"
    )
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--full",
        type=Path,
        help="directory containing crispembed and crispembed-server",
    )
    parser.add_argument(
        "--languages", nargs="+", choices=SAMPLES, default=list(SAMPLES)
    )
    parser.add_argument(
        "--v3", action="store_true", help="Verify all six compact v3 files"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("checks require Python assertions")
    os.environ["CRISPEMBED_ARABIC_NLP"] = "1"
    report = {}
    if args.v3:
        names = [f"{lang}_v3_md-q8_0.gguf" for lang in args.languages]
        if "la" in args.languages:
            names.append("la_v3_md-mixed.gguf")
    else:
        names = [
            f"{lang}_v2_{size}-{kind}.gguf"
            for lang, size, kind in itertools.product(
                args.languages, ("sm", "md", "lg"), ("f32", "f16", "q8_0", "q4_0")
            )
        ]
    for name in names:
        lang = name.partition("_")[0]
        path = (args.models / name).resolve(strict=True)
        text = SAMPLES[lang]
        cmd = [args.standalone, "--language", lang, "--model", path, text]
        doc = json.loads(sp.check_output(cmd, timeout=30))
        check(doc, text)
        cmd[2] = "he" if lang == "ar" else "ar"
        rejected = sp.run(cmd, capture_output=True, timeout=30)
        assert rejected.returncode > 0 and b"language" in rejected.stderr
        if args.full:
            cli = args.full / "crispembed"
            assert (
                json.loads(
                    sp.check_output([cli, "--nlp", lang, path, text], timeout=30)
                )
                == doc
            )
            if lang == "ar":
                assert (
                    json.loads(
                        sp.check_output([cli, "--arabic-nlp", path, text], timeout=30)
                    )
                    == doc
                )
            http(args.full / "crispembed-server", lang, path, doc)
        report[path.name] = dict(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            tokens=len(doc["tokens"]),
            sentences=len(doc["sentences"]),
            mismatch_rejected=True,
            cli_and_http=bool(args.full),
        )
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(path.name, "passed", flush=True)


if __name__ == "__main__":
    main()
