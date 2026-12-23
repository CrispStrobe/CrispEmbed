"""Clean-cache CLI check of the firered-ocr and firered-ocr-f16 aliases on one private Kaggle CPU worker.

python consumer.py prepare REV ACCOUNT FOLDER [OVERLAY_ROOT] writes the upload folder.
REV is the full public commit to build. OVERLAY_ROOT holds unpublished registry files.
python consumer.py reduce RAW_FOLDER RECEIPT recomputes every verdict from the raw report.
Nothing is published and no credential is read. Weights stay in worker scratch.
"""
import base64
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess as sp
import sys
import time

LANE = "tests/results/ocr-portfolio/firered/20261222"
REGISTRY = ("examples/cli/model_mgr.cpp", "examples/cli/model_hashes.h")
ALIASES = {"firered-ocr": "q8_0", "firered-ocr-f16": "f16"}
HUB = "https://huggingface.co/cstr/firered-ocr-crispembed-GGUF/resolve/"
CASES = {
    "digits": (f"{LANE}/digits.png", "7aa646f25dd785ec68f55249ce221adbb1dd981187a09c62b2a079fd2d56a220"),
    "table": (f"{LANE}/table.png", "37e63f34b21a6706c2f83d7740276f65cf311a5b81f2452bcb3b23f06501566a"),
    "sentence": ("tests/regression/images/fox.png", "d139a96e514217e63970cea943e93b82a02521108ce2a2367069a14d57c87f39"),
}
PINNED = ("hosted-ngram.json", "hosted.json")
UNKNOWN = "firered-ocr-no-such-model"
STALE = "firered-ocr-q8_0.gguf"
CONFIG = {}
BUDGET = 85 * 60
SHIM = """#!/bin/sh
printf '%s %s\\n' {name} "$*" >> "$NETLOG"
if [ -n "$STANDIN" ]; then
  while [ $# -gt 1 ]; do
    case "$1" in -o|-O) cp "$STANDIN" "$2"; exit ;; esac
    shift
  done
  exit 64
fi
exec {real} "$@"
"""


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def expected(ngram, hosted):
    """Reference decodes: the upstream IDs, and the pinned CLI row for the built-in prompt."""
    result = dict(prompt=hosted["upstream"]["prompt"], prompt_tokens=ngram["upstream"]["prompt_tokens"], models={})
    for alias, kind in ALIASES.items():
        cases = {}
        for case in CASES:
            row, gold = ngram["cli"][f"{kind}-{case}"], ngram["upstream"]["cases"][case]
            assert row["rc"] == 0 and row["ids_exact"] and row["exact"] and row["eos"]
            assert row["token_count"] == len(gold["ids"])
            cases[case] = dict(ids=gold["ids"], text=gold["text"].strip())
        row = ngram["cli"][f"{kind}-sentence-builtin"]
        cases["sentence-builtin"] = dict(ids=row["ids"], text=row["text"].strip())
        model = ngram["models"][kind]
        result["models"][alias] = dict(sha256=model["sha256"], bytes=model["bytes"], cases=cases)
    return result


def registry(root):
    """Read the alias rows and pins from source, independently of the CLI that will use them."""
    source = re.sub(r'"\s+"', "", (Path(root) / REGISTRY[0]).read_text(encoding="utf-8"))
    pins = re.findall(r'\{\s*"(https://[^"]+)",\s*"([0-9a-f]{64})"\s*\}',
                      (Path(root) / REGISTRY[1]).read_text(encoding="utf-8"))
    rows = {}
    for alias in ALIASES:
        found = re.findall(r'\{\s*"' + re.escape(alias) + r'",\s*"([^"]+)",\s*"([^"]+)",\s*"[^"]*",\s*"([^"]+)",\s*"([^"]+)"',
                           source)
        assert len(found) == 1, f"{alias}: {len(found)} registry rows"
        file, url, size, terms = found[0]
        digests = [digest for link, digest in pins if link == url]
        assert len(digests) == 1, f"{alias}: {len(digests)} pins"
        rows[alias] = dict(file=file, url=url, size=size, license=terms, pin=digests[0])
    return rows


def registry_errors(rows, gold):
    errors = []
    for alias, row in rows.items():
        want = gold["models"][alias]
        megabytes = re.fullmatch(r"(\d+(?:\.\d+)?) (MB|GB)", row["size"])
        size = float(megabytes[1]) * (1e9 if megabytes[2] == "GB" else 1e6) if megabytes else 0
        for name, good in dict(pin=row["pin"] == want["sha256"], license=row["license"] == "apache-2.0",
                               immutable=bool(re.fullmatch(re.escape(HUB) + r"([0-9a-f]{40}|main)/" + re.escape(row["file"]),
                                                           row["url"]))
                               and ("/resolve/main/" not in row["url"] or want["sha256"][:12] in row["file"]),
                               new_name=row["file"] not in (STALE, "firered-ocr-f16.gguf"),
                               size=abs(size / want["bytes"] - 1) < 0.08).items():
            if not good:
                errors.append(f"{alias}: registry {name}")
    if len({row["file"] for row in rows.values()}) != len(rows):
        errors.append("aliases share a cache file")
    return errors


def isolation():
    """Prefer an empty network namespace for the offline runs, where the worker permits one."""
    for prefix in (["unshare", "-n"], ["unshare", "-rn"]):
        with contextlib.suppress(OSError, sp.TimeoutExpired):
            if sp.run([*prefix, "true"], capture_output=True, timeout=20).returncode == 0:
                return prefix
    return []


class Session:
    """Run the CLI with a scrubbed environment and record every downloader call it makes.

    The CLI starts curl, then wget, through PATH. The shims log the call and then run the real
    program unchanged. With a stand-in they copy local bytes instead, so no wrong file is hosted.
    """

    def __init__(self, cli, scratch, out, library="", beat=None):
        self.cli, self.scratch, self.out = str(cli), Path(scratch), Path(out)
        self.library, self.beat = str(library), beat or (lambda name: contextlib.nullcontext())
        self.prefix, self.begin, self.count = isolation(), time.monotonic(), 0
        self.bin = self.scratch / "bin"
        self.bin.mkdir(parents=True)
        for name in ("curl", "wget"):
            real = shutil.which(name)
            (self.bin / name).write_text(SHIM.format(name=name, real=real or "false"))
            (self.bin / name).chmod(0o755)

    def home(self, name):
        path = self.scratch / name
        path.mkdir()
        return path

    @staticmethod
    def files(home):
        """Every file below the home folder, so that a write outside the cache is seen too."""
        return {str(p.relative_to(home)): [p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino]
                for p in sorted(Path(home).rglob("*")) if p.is_file() or p.is_symlink()}

    def run(self, name, home, args, standin=None, offline=False, limit=600, extra=None):
        self.count += 1
        netlog = self.scratch / f"net-{self.count}"
        netlog.touch()
        env = dict(PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}", HOME=str(home), LANG="C.UTF-8",
                   LD_LIBRARY_PATH=self.library, NETLOG=str(netlog), STANDIN=str(standin or ""), **(extra or {}))
        prefix = self.prefix if offline else []
        start = time.monotonic()
        with self.beat(name), sp.Popen([*prefix, self.cli, *map(str, args)], env=env, stdin=sp.DEVNULL, stdout=sp.PIPE,
                                       stderr=sp.PIPE, start_new_session=True) as run:
            try:
                stdout, stderr = run.communicate(timeout=max(1, min(limit, BUDGET - (start - self.begin))))
                code = run.returncode
            except sp.TimeoutExpired:
                # The downloader is a grandchild, so stop the whole group.
                os.killpg(run.pid, signal.SIGKILL)
                (stdout, stderr), code = run.communicate(), 124
        stderr = stderr.decode("utf-8", "replace")
        # Drop the curl progress bar, keep every message.
        stderr = "\n".join(line.split("\r")[-1] for line in stderr.replace("\r\n", "\n").split("\n"))
        (self.out / f"{name}.log").write_text(stderr, encoding="utf-8")
        loaded = re.search(r"loaded BPE tokenizer \((\d+) tokens, (\d+) merges\)", stderr)
        prompt = re.search(r"prompt tokenized to (\d+) tokens", stderr)
        policy = re.search(r"detected FireRed-OCR from general.name, no-repeat n-gram (\d+)", stderr)
        row = dict(rc=code, text=stdout.decode("utf-8", "replace").strip(),
                   ids=[int(x) for x in re.findall(r"gen\[\d+\]: token=(\d+)", stderr)],
                   tokenizer=[int(x) for x in loaded.groups()] if loaded else None,
                   prompt_tokens=int(prompt[1]) if prompt else None, ban=int(policy[1]) if policy else None,
                   not_cached="is not cached and offline mode is on" in stderr,
                   unknown="Unknown model: '" in stderr, mismatch=stderr.count("SHA-256 MISMATCH for"),
                   downloaded="Downloaded to " in stderr, network=netlog.read_text().splitlines(),
                   namespace=bool(prefix), files=self.files(home), seconds=round(time.monotonic() - start, 1))
        print(name, {k: v for k, v in row.items() if k not in ("ids", "files")}, flush=True)
        return row


def exercise(session, rows, gold, images, save):
    """Run every step for both aliases. Judging is separate, so a failure here stays visible."""
    report = {}
    small = session.scratch / "standin.gguf"
    small.write_bytes(b"GGUF" + bytes(2 ** 20))
    empty = session.home("listing")
    listing = session.run("list", empty, ["--list-models"])
    log = (session.out / "list.log").read_text(encoding="utf-8")
    report["list"] = dict(rc=listing["rc"], rows={
        alias: [" ".join(line.split()) for line in log.splitlines() if line.lstrip(" *").startswith(alias + " ")]
        for alias in ALIASES})
    report["missing"] = {}
    for name, model in dict(alias=UNKNOWN, path="/no-such-folder/firered-ocr.gguf").items():
        home = session.home(f"missing-{name}")
        report["missing"][name] = session.run(f"missing-{name}", home,
                                              ["-m", model, "--ocr", images["digits"], "--auto-download"])
    report["aliases"] = {}
    for alias, row in rows.items():
        def options(case):
            custom = [] if case.endswith("-builtin") else ["--ocr-prompt", gold["prompt"]]
            return ["-m", alias, "--ocr", images[case.split("-")[0]], *custom, "--ocr-max-tokens", 256, "-t", 4]

        steps = report["aliases"][alias] = dict(registry=row)
        home = session.home(alias)
        model = home / ".cache/crispembed" / row["file"]
        # A cached copy of the old broken file must not stand in for the new alias.
        stale = session.home(f"{alias}-stale")
        (stale / ".cache/crispembed").mkdir(parents=True)
        (stale / ".cache/crispembed" / STALE).write_bytes(small.read_bytes())
        steps["stale"] = session.run(f"{alias}-stale", stale, [*options("digits"), "--offline"], offline=True)
        steps["cold-flag"] = session.run(f"{alias}-cold-flag", home,
                                         [*options("digits"), "--auto-download", "--offline"], offline=True)
        steps["cold-env"] = session.run(f"{alias}-cold-env", home, [*options("digits"), "--auto-download"],
                                        offline=True, extra=dict(CRISPEMBED_OFFLINE="1"))
        steps["wrong"] = session.run(f"{alias}-wrong", home, [*options("digits"), "--auto-download"], standin=small)
        save(report)
        # The same cache then recovers with a real download, straight after the rejected one.
        steps["download"] = session.run(f"{alias}-download", home, [*options("digits"), "--auto-download"], limit=1500)
        steps["file"] = dict(sha256=sha256(model), bytes=model.stat().st_size) if model.is_file() else None
        save(report)
        if not steps["file"]:
            continue
        steps["replay"] = {}
        for case in gold["models"][alias]["cases"]:
            steps["replay"][case] = session.run(f"{alias}-offline-{case}", home, [*options(case), "--offline"],
                                                offline=True)
            save(report)
        session.run(f"{alias}-list", home, ["--list-models"], offline=True)
        log = (session.out / f"{alias}-list.log").read_text(encoding="utf-8")
        steps["cached"] = [name for name in ALIASES for line in log.splitlines()
                           if line.lstrip(" *").startswith(name + " ") and line.endswith("[cached]")]
        steps["sha256_after"] = sha256(model)
        # One changed byte in the real file, for a transfer that is almost right.
        flipped = session.scratch / "flipped.gguf"
        shutil.copyfile(model, flipped)
        with flipped.open("r+b") as stream:
            stream.seek(steps["file"]["bytes"] // 2)
            byte = stream.read(1)[0]
            stream.seek(-1, 1)
            stream.write(bytes([byte ^ 1]))
        steps["flipped"] = session.run(f"{alias}-flipped", session.home(f"{alias}-flipped"),
                                       [*options("digits"), "--auto-download"], standin=flipped)
        flipped.unlink()
        shutil.rmtree(home)
        shutil.rmtree(session.scratch / f"{alias}-flipped")
        save(report)
    return report


def decode_checks(row, want, prompt_tokens):
    """The load message separates an ID dump from printed digits, the text alone cannot."""
    return dict(rc=row["rc"] == 0, ids=row["ids"] == want["ids"], text=row["text"] == want["text"],
                eos=row["ids"][-1:] == [151645], tokenizer=row["tokenizer"] == [151669, 151387],
                prompt=row["prompt_tokens"] == prompt_tokens, ban=row["ban"] == 0)


def judge(report, gold):
    """Name every check. A step that did not run fails its checks."""
    checks = {}

    def add(prefix, **values):
        checks.update({f"{prefix}.{name}": bool(value) for name, value in values.items()})

    def refused(row):
        return row["rc"] not in (0, 124) and not row["text"] and not row["ids"]

    listing = report["list"]
    add("list", rc=listing["rc"] == 0)
    for name in ("alias", "path"):
        row = report["missing"][name]
        add(f"missing-{name}", refused=refused(row), message=row["unknown"], network=not row["network"],
            files=not row["files"])
    for alias in ALIASES:
        want, steps = gold["models"][alias], report["aliases"].get(alias, {})
        entry = steps.get("registry", {})
        path = f".cache/crispembed/{entry.get('file')}"
        lines = listing["rows"].get(alias, [])
        add(alias, listed=len(lines) == 1 and " apache-2.0 " in lines[0] and "[cached]" not in lines[0])
        for name in ("stale", "cold-flag", "cold-env"):
            row = steps.get(name)
            add(f"{alias}.{name}", refused=row and refused(row), message=row and row["not_cached"],
                network=row and not row["network"],
                files=row and list(row["files"]) == ([f".cache/crispembed/{STALE}"] if name == "stale" else []))
        for name in ("wrong", "flipped"):
            row = steps.get(name)
            # curl delivers, the digest check refuses, wget retries once, the check refuses again.
            add(f"{alias}.{name}", refused=row and refused(row), message=row and row["mismatch"] == 2,
                files=row and not row["files"], calls=row and [x.split()[0] for x in row["network"]] == ["curl", "wget"])
        row, file = steps.get("download"), steps.get("file")
        add(f"{alias}.download", message=row and row["downloaded"] and not row["mismatch"],
            network=row and len(row["network"]) == 1 and row["network"][0].startswith("curl ")
            and row["network"][0].split()[-1] == entry["url"], files=row and list(row["files"]) == [path],
            sha256=file and file["sha256"] == want["sha256"] == entry["pin"],
            bytes=file and file["bytes"] == want["bytes"])
        digits = decode_checks(row, want["cases"]["digits"], gold["prompt_tokens"]) if row else {}
        add(f"{alias}.download", decoded=digits and all(digits.values()))
        for case, target in want["cases"].items():
            replay = steps.get("replay", {}).get(case)
            tokens = None if case.endswith("-builtin") else gold["prompt_tokens"]
            values = decode_checks(replay, target, tokens) if replay else {}
            add(f"{alias}.offline-{case}", decoded=values and all(values.values()),
                network=replay and not replay["network"], cache=replay and replay["files"] == row["files"])
        add(alias, unchanged=steps.get("sha256_after") == want["sha256"], only_cached=steps.get("cached") == [alias])
    return checks


def prepare(rev, account, folder, overlay=None):
    here, folder = Path(__file__).resolve().parent, Path(folder)
    root = here.parents[5]
    assert re.fullmatch(r"[0-9a-f]{40}", rev), "full commit required"
    receipts = {name: (here.parent / name).read_bytes() for name in PINNED}
    files = {name: (root / path).read_bytes() for name, (path, _) in CASES.items()}
    assert all(hashlib.sha256(files[name]).hexdigest() == digest for name, (_, digest) in CASES.items())
    gold = expected(*(json.loads(receipts[name]) for name in PINNED))
    patches = {}
    if overlay:
        patches = {name: base64.b64encode((Path(overlay) / name).read_bytes()).decode() for name in REGISTRY}
        errors = registry_errors(registry(overlay), gold)
        assert not errors, errors
    config = dict(rev=rev, gold=gold, overlay=patches,
                  receipts={name: hashlib.sha256(data).hexdigest() for name, data in receipts.items()})
    source = Path(__file__).read_text(encoding="utf-8")
    assert source.count("\nCONFIG = {}\n") == 1
    blob = base64.b64encode(json.dumps(config).encode()).decode()
    source = source.replace("\nCONFIG = {}\n", f'\nCONFIG = json.loads(base64.b64decode("{blob}"))\n')
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "consumer.py").write_text(source, encoding="utf-8")
    meta = json.loads((root / "tools/kaggle/ocr-portfolio-cpu/kernel-metadata.template.json").read_text()
                      .replace("${KAGGLE_ACCOUNT}", account))
    meta.update(id=f"{account}/crispembed-firered-registry-cpu-1222", title="CrispEmbed FireRed Registry CPU 1222",
                code_file="consumer.py")
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "false"
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")


def worker():
    begin = time.monotonic()
    out = Path("/kaggle/working")
    scratch = (Path("/kaggle/temp") if Path("/kaggle/temp").is_dir() else Path("/tmp")) / "firered"
    root = scratch / "src"
    root.mkdir(parents=True)
    os.chdir(root)
    for name in [x for x in os.environ if re.search(r"TOKEN|SECRET|PASSWORD|API_KEY", x)]:
        del os.environ[name]
    rev, gold = CONFIG["rev"], CONFIG["gold"]
    for command in (["init", "-q"], ["fetch", "-q", "--depth=1", "https://github.com/CrispStrobe/CrispEmbed.git", rev],
                    ["checkout", "-q", "FETCH_HEAD"], ["submodule", "update", "--init", "--depth=1", "ggml"]):
        sp.check_call(["git", *command])

    def git(*args):
        return sp.check_output(["git", *args], text=True).strip()

    report = dict(code=git("rev-parse", "HEAD"), ggml=git("-C", "ggml", "rev-parse", "HEAD"),
                  receipts=CONFIG["receipts"], overlay={}, steps={})
    assert report["code"] == rev
    report["base_files"] = {name: sha256(name) for name in REGISTRY}
    for name, data in CONFIG["overlay"].items():
        assert name in REGISTRY
        Path(name).write_bytes(base64.b64decode(data))
        report["overlay"][name] = sha256(name)
    report["changed"] = git("status", "--porcelain", "--untracked-files=no").splitlines()
    assert sorted(line.split()[-1] for line in report["changed"]) == sorted(
        name for name, digest in report["overlay"].items() if digest != report["base_files"][name])

    def save(result=None):
        if result is not None:
            report["result"] = result
        report["seconds"] = round(time.monotonic() - begin, 1)
        (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")

    rows = registry(root)
    errors = registry_errors(rows, gold)
    images = {name: root / path for name, (path, _) in CASES.items()}
    errors += [f"image {name}" for name, (_, digest) in CASES.items() if sha256(images[name]) != digest]
    report["registry_errors"] = errors
    save()
    assert not errors, errors
    sys.path.insert(0, str(root))
    import kaggle_harness as h
    h.init_progress()

    def stage(name, command, limit):
        h.step(name)
        start = time.monotonic()
        with h.build_heartbeat(name), (out / f"{name}.log").open("w") as stream:
            code = sp.run(command, stdout=stream, stderr=sp.STDOUT, timeout=limit).returncode
        report["steps"][name] = dict(rc=code, seconds=round(time.monotonic() - start, 1))
        save()
        assert code == 0, name

    with h.build_heartbeat("toolchain"):
        h.install_build_toolchain()
    stage("configure", ["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF",
                        *h.cache_and_link_flags()], 300)
    stage("build", ["cmake", "--build", "build", "-j4", "--target", "crispembed-cli"], 2400)
    with contextlib.suppress(OSError, sp.SubprocessError):
        report["ccache"] = sp.check_output(["ccache", "-s"], text=True, timeout=30).splitlines()[:6]
    report["cli_sha256"] = sha256("build/crispembed")
    report["disk_free"] = shutil.disk_usage(scratch).free
    assert report["disk_free"] > 14e9

    def beat(name):
        h.step(name)
        return h.build_heartbeat(name)

    session = Session(root / "build/crispembed", scratch / "run", out, root / "build", beat)
    session.begin = begin
    report["namespace"] = session.prefix
    result = exercise(session, rows, gold, images, save)
    report["finished"] = True
    save(result)
    checks = judge(result, gold)
    failed = [name for name, good in checks.items() if not good]
    print(f"checks {len(checks) - len(failed)}/{len(checks)}", failed, flush=True)
    if failed:
        raise SystemExit("clean-cache checks failed")


def reduce(raw, receipt):
    """Judge the raw report again and keep a compact record without timestamps, inodes or worker paths."""
    here = Path(__file__).resolve().parent
    gold = expected(*(json.loads((here.parent / name).read_text()) for name in PINNED))
    raw = json.loads((Path(raw) / "report.json").read_text())
    assert raw["receipts"] == {name: sha256(here.parent / name) for name in PINNED}
    checks = judge(raw["result"], gold)
    keep = ("rc", "text", "ids", "ban", "prompt_tokens", "mismatch", "namespace", "seconds")

    def compact(row, want=None):
        value = {name: row[name] for name in keep if row[name] not in (None, "", [], 0) or name == "rc"}
        value["downloads"] = [call.split()[0] for call in row["network"]]
        value["files"] = [Path(name).name for name in row["files"]]
        if want and row["ids"] == want["ids"] and row["text"] == want["text"]:
            value.update(token_count=len(value.pop("ids")), same_as_reference=True)
            value.pop("text")
        return value

    aliases = {}
    for alias, steps in raw["result"]["aliases"].items():
        cases = gold["models"][alias]["cases"]
        aliases[alias] = dict(registry=steps["registry"], file=steps["file"], cached=steps.get("cached"))
        for name, row in steps.items():
            if isinstance(row, dict) and "rc" in row:
                aliases[alias][name] = compact(row, cases["digits"] if name == "download" else None)
        aliases[alias]["replay"] = {case: compact(row, cases[case]) for case, row in steps.get("replay", {}).items()}
    record = {name: raw.get(name) for name in ("code", "ggml", "base_files", "overlay", "changed", "receipts", "steps",
                                               "cli_sha256", "namespace", "seconds", "finished")}
    record.update(passed=sum(checks.values()), total=len(checks), failed=[k for k, v in checks.items() if not v],
                  checks=checks, list=raw["result"]["list"],
                  missing={name: compact(row) for name, row in raw["result"]["missing"].items()}, aliases=aliases)
    text = json.dumps(record, indent=1)
    assert not re.search(r"/kaggle|/tmp/|/mnt/|/home/|hf_[A-Za-z0-9]{8}|[Xx]-[Aa]mz|Signature=", text)
    text = re.sub(r"\[\s+([\d,\s]+?)\s+\]", lambda m: "[" + " ".join(m[1].split()) + "]", text)
    Path(receipt).write_text(text + "\n")
    print(f"{record['passed']}/{record['total']}", record["failed"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["prepare"]:
        prepare(*sys.argv[2:])
    elif sys.argv[1:2] == ["reduce"]:
        reduce(*sys.argv[2:])
    elif CONFIG:
        worker()
    else:
        raise SystemExit(__doc__)
