"""Offline Kaggle CPU timing of Salamanca CANINE kernel and layout variants."""

import collections
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import time


report_file = Path("/kaggle/working/profile.json")
source = next(Path("/kaggle/input").rglob("canine.gguf")).parent
root = Path(tempfile.mkdtemp(prefix="canine-"))
os.chdir(root)
os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
ggml_revision = "1954f130d2ba20a40cd026b321edb61603b67906"
shutil.copytree(source / "ggml" / f"ggml-{ggml_revision}", "ggml")
shutil.copytree(source / "canine-source", "repo")
assert (
    hashlib.file_digest((source / "canine.gguf").open("rb"), "sha256").hexdigest()
    == "83e7031e2cc5c9cb1e605c8b1e841a0437fd0e0644bbf8729af7d1f74ac36540"
)
shutil.copy(source / "build-and-profile.py", ".")
shutil.copy(source / "build.sh", ".")
shutil.copy(source / "SOURCES.md", report_file.parent)
print(subprocess.check_output(["lscpu"], text=True), flush=True)
subprocess.run(["/usr/bin/python3", "build-and-profile.py"], check=True)
Path("canine-profile.c").write_text(Path("ggml/src/ggml-cpu/ggml-cpu.c").read_text())
shutil.copy(
    source / "ggml" / f"ggml-{ggml_revision}" / "src/ggml-cpu/ggml-cpu.c",
    "ggml/src/ggml-cpu/ggml-cpu.c",
)


def build(arm):
    print("Building", arm, flush=True)
    try:
        subprocess.run(["bash", "build.sh", arm], check=True)
    except subprocess.CalledProcessError:
        for path in Path().glob("build-*.log"):
            print(path, path.read_text()[-5000:], flush=True)
        raise


def run(arm, pair_path, batch, compact):
    args = [
        f"./canine-{arm}",
        source / "canine.gguf",
        pair_path,
        "--threads",
        "2",
        "--batch-size",
        str(batch),
    ]
    if compact:
        args.append("--compact-padding")
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as error:
        start = time.monotonic()
        with subprocess.Popen(args, stdout=output, stderr=error) as process:
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
        elapsed = time.monotonic() - start
        error.seek(0)
        diagnostics = error.read().decode(errors="replace")
        if process.returncode:
            raise RuntimeError(diagnostics)
        output.seek(0)
        return (
            output.read().decode(),
            diagnostics,
            {"seconds": elapsed, "max_rss_kib": usage.ru_maxrss},
        )


def scores(output):
    return {
        key: (float(logit), int(join))
        for key, logit, _, join in [line.split("\t") for line in output.splitlines()]
    }


def compare(expected, observed):
    assert tuple(expected) == tuple(observed)
    assert len(expected) == 52
    xs, ys = ([row[0] for row in dataset.values()] for dataset in (expected, observed))
    return {
        "join_mismatches": [
            key for key, (_, join) in expected.items() if observed[key][1] != join
        ],
        "max_logit_error": max(abs(x - y) for x, y in zip(xs, ys)),
        "logit_cosine": sum(x * y for x, y in zip(xs, ys))
        / math.sqrt(sum(x * x for x in xs) * sum(y * y for y in ys)),
    }


pairs = source / "canine-native-pairs.tsv"
warm = Path("warm.tsv")
warm.write_text("\n".join(pairs.read_text().splitlines()[:8]) + "\n")
arms = ["old", "llamafile", "release", "repacked"]
for arm in arms:
    build(arm)
    run(arm, warm, 2, True)
report = {
    "build_revision": "87f41403e",
    "ggml_revision": "1954f130d2ba20a40cd026b321edb61603b67906",
    "cpu": next(
        line.partition(":")[2].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    ),
    "threads": 2,
    "geometries": {},
    "profile": {},
}
for geometry, batch, compact in [("compact-2", 2, True), ("fixed-4", 4, False)]:
    measurements = collections.defaultdict(list)
    rows = {}
    diagnostics = {}
    for i in range(3):
        for arm in arms[i:] + arms[:i]:
            output, log, duration = run(arm, pairs, batch, compact)
            parsed = scores(output)
            if arm in rows:
                assert rows[arm] == parsed
            rows[arm] = parsed
            diagnostics[arm] = [
                line for line in log.splitlines() if line.startswith("CANINE ")
            ]
            measurements[arm].append(duration)
            print(geometry, arm, duration, flush=True)
    report["geometries"][geometry] = {
        arm: {
            "runs": measurements[arm],
            "median": {
                key: statistics.median(run[key] for run in measurements[arm])
                for key in measurements[arm][0]
            },
            "parity": compare(rows["old"], rows[arm]),
            "diagnostics": diagnostics[arm],
        }
        for arm in arms
    }
    report_file.write_text(json.dumps(report, indent=2) + "\n")
    (report_file.parent / f"{geometry}-scores.json").write_text(
        json.dumps(rows, indent=2) + "\n"
    )

# Kaggle script kernels ship only this entry point. Keep the trace driver inline.
Path("trace.cpp").write_text(r"""#include "crispembed_diff.h"
#include "gguf.h"
#include "salamanca_canine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>

int main(int argc, char ** argv) {
    if (argc != 5) return 2;
    std::ifstream input(argv[2]);
    const bool capture = std::string(argv[4]) == "write";
    std::unique_ptr<salamanca_canine::model, decltype(&salamanca_canine::free)> model(
        salamanca_canine::load(argv[1], 2, true), salamanca_canine::free);
    if (!input || !model) return 3;
    std::array<salamanca_canine::frame, 2> frames;
    std::array<float, 2> logits;
    salamanca_canine::activations trace;
    size_t pending = 0;
    std::string line;
    while (std::getline(input, line)) {
        const auto first = line.find('\t');
        if (first == std::string::npos) return 4;
        const auto second = line.find('\t', first + 1);
        if (second == std::string::npos) return 4;
        auto & frame = frames[pending++];
        if (!salamanca_canine::encode(line.substr(first + 1, second - first - 1), line.substr(second + 1),
                                      frame.tokens, frame.attention)) return 4;
        if (pending == frames.size()) {
            if (!salamanca_canine::infer_batch(model.get(), frames.data(), pending, logits.data(), &trace)) return 5;
            pending = 0;
        }
    }
    if (pending && !salamanca_canine::infer_batch(model.get(), frames.data(), pending, logits.data(), &trace)) return 5;
    if (trace.size() != 18) return 6;
    if (capture) {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({ ggml_tensor_overhead() * (trace.size() + 1), nullptr, true }), ggml_free);
        std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
        if (!ctx || !gguf) return 7;
        for (auto & stage : trace) {
            auto * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, stage.second.size());
            ggml_set_name(t, stage.first.c_str());
            t->data = stage.second.data();
            gguf_add_tensor(gguf.get(), t);
        }
        return gguf_write_to_file(gguf.get(), argv[3], false) ? 0 : 7;
    }
    crispembed_diff::Ref reference;
    if (!reference.load(argv[3])) return 8;
    for (const auto & stage : trace) {
        const auto report = reference.compare(stage.first, stage.second.data(), stage.second.size());
        if (!report.found || report.n_elem != stage.second.size() || !std::isfinite(report.max_abs)) return 9;
        std::printf("%s\t%zu\t%.9g\t%.9g\t%.9g\n", stage.first.c_str(), report.n_elem,
                    report.max_abs, report.rms, report.cos_global);
    }
}
""")
reference = Path("reference.gguf")
for arm in arms:
    variant = "release" if arm == "repacked" else arm
    lib = root / f"build-{variant}/src"
    implementation = (
        "test_repacked_canine.cpp" if arm == "repacked" else "salamanca_canine.cpp"
    )
    driver = f"./trace-{arm}"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-pthread",
            "-Irepo/src",
            "-Iggml/include",
            "trace.cpp",
            f"repo/src/{implementation}",
            "repo/src/core/gguf_loader.cpp",
            f"-L{lib}",
            f"-Wl,-rpath,{lib}",
            "-lggml",
            "-lggml-base",
            "-lggml-cpu",
            "-o",
            driver,
        ],
        check=True,
    )
    if arm == "old":
        subprocess.run(
            [driver, source / "canine.gguf", pairs, reference, "write"], check=True
        )
    else:
        raw = subprocess.check_output(
            [driver, source / "canine.gguf", pairs, reference, "compare"], text=True
        )
        reports = {}
        for line in raw.splitlines():
            stage, count, maximum, rms, cosine = line.split("\t")
            reports[stage] = {
                "elements": int(count),
                "max_abs": float(maximum),
                "rms": float(rms),
                "cosine": float(cosine),
            }
        report.setdefault("crispembed_diff", {})[arm] = reports
    report_file.write_text(json.dumps(report, indent=2) + "\n")

shutil.copy("canine-profile.c", "ggml/src/ggml-cpu/ggml-cpu.c")
build("profile")
for geometry, batch, compact in [("compact-2", 2, True), ("fixed-4", 4, False)]:
    output, log, _ = run("profile", warm, batch, compact)
    baseline, _, _ = run("release", warm, batch, compact)
    assert output == baseline, "Instrumentation changed predictions"
    by_op, by_name = collections.Counter(), collections.Counter()
    for line in log.splitlines():
        if line.startswith("CANINE_OP\t"):
            _, op, name, micros = line.split("\t")
            by_op[op] += int(micros)
            if op == "MUL_MAT" and name:
                by_name[name] += int(micros)
    report["profile"][geometry] = {
        "by_op_microseconds": dict(by_op.most_common()),
        "matmul_microseconds": dict(by_name.most_common()),
    }
report_file.write_text(json.dumps(report, indent=2) + "\n")
print("Finished timings and matched instrumented output", flush=True)
