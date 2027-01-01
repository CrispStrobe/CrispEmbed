#!/usr/bin/env python3
"""Conservative, model-free routing for the ordinary CI build workflows.

Keep the dependency map small: only explicitly isolated changes skip lanes.
Unknown inputs or incomplete git history select every lane. This is not used by
the source-pinned model/evidence/publication workflows.

Pull requests get a lean tier (see PR_BASELINE and pr_tier_lanes); the daily
run of main and a PR labelled `ci:full` run every lane.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
from pathlib import Path
import re
import subprocess
import sys


# "native" is the Linux desktop build. "native_windows"/"native_macos" add the
# other two desktop legs to the same matrix job and always imply "native".
LANES = (
    "native", "native_windows", "native_macos", "native_tests", "mobile", "sibling",
    "wasm_ocr", "wasm_embed", "rust", "inpaint_python", "inpaint_native", "bundle",
)
DESKTOP = (("native", "linux-x86_64"), ("native_macos", "macos-arm64"), ("native_windows", "windows-x86_64"))
SHA = re.compile(r"[0-9a-fA-F]{40}\Z")
ROOT = Path(__file__).resolve().parents[1]

# These controls execute Python only. In particular, changes to their schemas
# must not be ignored merely because the JSON lives under docs/.
INPAINT_PYTHON = (
    "tools/prepare_migan_inpaint.py", "tools/migan_reference_contract.py",
    "tools/migan512_reference_contract.py", "tools/dump_migan_photo_reference.py",
    "tools/latent_inpaint_contract.py", "tools/dump_latent_inpaint_reference.py",
    "tools/ci-heavy/migan_native.py", "tools/ci-heavy/inpaint_gguf_publish.py",
    "models/convert-migan-to-gguf.py", "models/convert-latent-inpaint-to-gguf.py",
    "tests/test_prepare_migan_inpaint.py", "tests/test_inpaint_png.py",
    "tests/test_inpaint_engine_live_controls.py", "tests/test_inpaint_engine_live.py",
    "tests/test_migan_reference_contract.py", "tests/test_migan_native_driver.py",
    "tests/test_migan512_contract.py", "tests/test_latent_inpaint_contract.py",
    "tests/test_latent_inpaint_original_import.py", "tests/test_inpaint_gguf_publish.py",
    "tests/test_inpaint_video_quality.py",
    # Imported or read by the contracts above (see the dependency-closure test).
    "tools/dump_migan_reference.py", "tools/dump_migan512_reference.py",
    "tools/inpaint_hash_evidence.py", "tools/latent_inpaint_original_import.py",
    "docs/migan-reference-contract.json", "docs/teleocr-publication-v1.json",
    "docs/*inpaint*contract*.json", "docs/migan512-reference-contract.json",
    "docs/inpaint-publication-v1.json", "tests/results/migan/original-reference.json",
)
INPAINT_NATIVE = (
    "src/inpaint.*", "src/inpaint_*.cpp", "src/inpaint_*.h", "src/migan.*",
    "src/latent_inpaint*", "examples/cli/inpaint_cli.*",
    "tests/*inpaint*.cpp", "tests/*migan*.cpp", "tests/*migan*.h", "tests/inpaint_cli_driver.cpp",
    "tests/test_inpaint_cli.py", "tests/inpaint_video_quality.py",
    "tests/test_inpaint_model.py",
)
# Python entry points the Linux desktop job runs after its native build, plus
# what they import or read. Linux only: they are not run on Windows/macOS.
NATIVE_PYTHON = (
    "tests/test_ultrabert_api_log.py", "tests/test_vendored_kaggle_harness.py",
    "tests/test_teleocr_loader.py",
    "tests/test_unlimited_ocr_license.py",
    "tests/test_marker_lifecycle.py",
    "tests/test_marker_real_pdf.py",
    "tests/test_marker_glyphless.py",
    "tests/test_marker_installed_wheel.py",
    "tests/run_marker_binding_lifecycle.py",
    "tests/test_doc_split.py", "tests/fixtures/pagecleave/*.json",
    "tests/test_cli_engine_names.py",
    "tests/test_diacritizer_clients.py",
    "kaggle_harness.py", "tools/kaggle/*/kaggle_harness.py",
    "tests/test_ultrabert_*.py", "tools/ultrabert*.py", "tools/dump_ultrabert*.py", "tools/ci-heavy/*ultrabert*.py",
    "models/convert-ultrabert-to-gguf.py", "tests/results/ultrabert/*.json",
)
# Exact inputs to the LightOnOCR-3-4B source preflight in controls.yml. These
# contain metadata, bounded tokenizer prefixes, notices and a tensor header,
# not weights or native build inputs.
# Keep this an explicit file list: new fixtures still require routing review.
# Consumed ordinary-lane dependencies above retain precedence; the closure
# checks in tests/test_ci_selection.py guard new ordinary consumers as well.
SOURCE_PREFLIGHT_FIXTURES = frozenset(
    "tests/fixtures/lightonocr3-4b-source/" + name for name in (
        "audit_manifest.json", "huggingface_model_api.json", "config.json",
        "generation_config.json", "processor_config.json", "preprocessor_config.json",
        "tokenizer_config.json", "chat_template.jinja", "model.safetensors.header.json",
        "README.md", "README.no_thinking.md", "NOTICE.md", "tokenizer_prefix_audit.json",
        "LightOnOCR-3-4B-tokenizer.prefix.txt", "LightOnOCR-3-0.8B-tokenizer.prefix.txt",
        "LightOnOCR-Apache-2.0-LICENSE.txt", "publisher-q4km-type-census.json",
        "upstream-q6-physical-schema.tsv",
    )
)
# Paths that no ordinary build lane compiles, packages or reads once the
# consumed exceptions above have been matched: evidence receipts, other
# workflows and their private actions, machine-readable docs, and Python
# tooling. Each has its own path-filtered workflow where one exists. A guard
# test recomputes the import/read closure of every Python entry point the
# ordinary lanes run, so a new dependency cannot silently fall in here.
NOT_BUILT = (
    "tests/results/*", "docs/*", "handover-prompts/*", "hf_readmes/*",
    ".github/workflows/*", ".github/actions/scifact-setup/*",
    "tools/ci-heavy/*", "tools/kaggle/*", "tools/colab/*", "tools/*.sh",
    "tools/*.py", "models/*", "tests/*.py",
)
# scripts/vendor_rust_sources.sh packages every C/C++ file under tests/ and
# tools/ into the Rust crate. Inside the folders above CMake compiles none of
# them (snapshots, Kaggle benches), so they select only the crate package.
COMPILED_EXTENSIONS = (".c", ".cc", ".cpp", ".h", ".hpp")
# Compiled sources outside the shared core. A PR gets the Linux build, the
# model-free suite and the MSVC leg (POSIX-only headers are the recurring
# cross-platform break); macOS joins when the file is Apple/Metal-specific. A
# push to main gets every lane. The public C ABI and its implementation keep
# the full fallback because Rust, Flutter and both WASM wrappers bind to them.
CXX_SOURCE = (
    "src/*", "examples/*", "tests/*.cpp", "tests/*.h", "tests/*.hpp", "tests/*.c",
    "tools/*.cpp", "tools/*.h", "tools/*.c",
)
# Compiled sources that an inpaint Python contract also names (source-identity
# lists); they keep their native lanes and add the Python contracts.
# The src/core entries matter on PRs only (a main push of src/core is full);
# tests/test_ci_selection.py recomputes this list from the contracts.
CXX_READ_BY_INPAINT_PYTHON = (
    "src/crispembed_diff.h",
    "src/core/image_out.cpp", "src/core/clean_exit.h", "src/core/env_gate.h",
    "src/core/ggml_cpu_backend.h", "src/core/gguf_loader.cpp", "src/core/gguf_loader.h",
)
FULL_ABI = ("src/crispembed.h", "src/crispembed.cpp")
# Compile-time Apple/Metal markers. Comments that merely mention Metal do not
# change what the macOS compiler sees.
APPLE_MARKERS = ("__APPLE__", "__MACH__", "TARGET_OS_", "GGML_USE_METAL", "GGML_METAL", "ggml-metal", "ggml_backend_metal")
# --- Pull-request tier --------------------------------------------------------
# A PR gets a lean, fast tier; `main` keeps the complete proof. Every rule in
# this block applies to pull_request events only: the same path pushed to main
# still takes the fallback below it, so nothing that leaves the PR tier leaves
# CI. tests/test_ci_selection.py checks PR lanes are a subset of push lanes for
# every tracked file.
#
# The PR baseline: one Linux build with the model-free suite and smoke test
# (Rust/Dart Marker consumers included), plus the Windows MSVC compile.
PR_BASELINE = ("native", "native_windows", "native_tests")
# A PR labelled with this runs every ordinary lane, as a main push would.
FULL_LABEL = "ci:full"
# Changed CMake lines mentioning one of these can break a platform or backend
# leg the PR tier does not build (Metal, mobile, WASM, GPU backends), so such
# a PR keeps the full fallback. Other CMake edits (a new source or test target)
# get the baseline, the sibling CrispASR build and the vendored Rust crate.
CMAKE_PLATFORM_MARKERS = re.compile(
    r"(?i)(?<![a-z0-9])(?:metal|vulkan|cuda|hip|sycl|opencl|kompute|cann|musa|blas|"
    r"apple|ios|osx|darwin|xcode|android|ndk|emscripten|wasm|webgpu|"
    r"cmake_system_name|cmake_osx_[a-z_]+|ggml_[a-z0-9_]+|"
    r"crispembed_build_shared|build_shared_libs)(?![a-z0-9])"
)
PR_CMAKE = ("CMakeLists.txt", "cmake/*")
PR_CORE = ("src/core/*",)
# The public C header keeps the full fallback: Rust, Flutter (both CocoaPods
# consumers), both WASM wrappers and the inpaint CLI bind to it. Its
# implementation file is ordinary compiled source plus the Rust crate.
PR_ABI_SOURCE = "src/crispembed.cpp"
# Selector code is itself exercised by every selector job (tests run first).
PR_SELECTOR = ("tools/ci_selection.py", "tests/test_ci_selection.py", ".github/actions/ci-select/*")
# Python package: the installed-wheel and Marker lifecycle checks on Linux.
PR_PYTHON = ("python/*",)
# Flutter plugin: the Linux Dart Marker consumer, macOS/iOS CocoaPods
# consumers and the all-platform bundle.
PR_FLUTTER = ("flutter/*",)

WORKFLOW_LANES = {
    ".github/workflows/build.yml": ("native", "native_windows", "native_macos", "native_tests", "mobile", "sibling"),
    ".github/workflows/build-wasm.yml": ("wasm_ocr",),
    ".github/workflows/build-wasm-embed.yml": ("wasm_embed",),
    ".github/workflows/rust-crates.yml": ("rust",),
    ".github/workflows/inpaint-cli.yml": ("inpaint_python", "inpaint_native"),
}


def matches(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


def apple_specific(path: str, root: Path = ROOT) -> bool:
    if path.endswith((".m", ".mm", ".metal")) or "metal" in path.lower() or "apple" in path.lower():
        return True
    try:
        text = (root / path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False  # deleted/renamed away: the main push still runs everything
    return any(marker in text for marker in APPLE_MARKERS)


def cmake_platform_sensitive(diff: str) -> bool:
    """True when an added/removed CMake line names a platform or backend."""
    return any(
        CMAKE_PLATFORM_MARKERS.search(line[1:])
        for line in diff.splitlines()
        if line[:1] in "+-" and not line.startswith(("+++", "---"))
    )


def pr_tier_lanes(path: str, cmake_platform: bool) -> tuple[str, ...] | None:
    """Lanes for a path the PR tier routes more narrowly, or None if no rule.

    Returning None hands the path to the shared rules below, which are the
    rules a push to main uses.
    """
    if matches(path, PR_CMAKE):
        if cmake_platform:
            return None  # backend/platform option: full fallback
        return (*PR_BASELINE, "sibling", "rust")
    if matches(path, PR_CORE):
        # The sibling job compiles CrispASR's libraries against this src/core.
        lanes = (*PR_BASELINE, "sibling")
        if path in CXX_READ_BY_INPAINT_PYTHON:
            lanes = (*lanes, "inpaint_python")  # source identity pinned by a contract
        return (*lanes, "native_macos") if apple_specific(path) else lanes
    if path == PR_ABI_SOURCE:
        return (*PR_BASELINE, "rust")
    if matches(path, PR_SELECTOR):
        return PR_BASELINE
    if path == ".github/workflows/build.yml":
        return PR_BASELINE
    if matches(path, PR_PYTHON):
        return ("native", "native_tests")
    if matches(path, PR_FLUTTER):
        return ("native", "native_tests", "native_windows", "native_macos", "mobile")
    return None


def selection(paths: list[str], *, force_full: str | None = None, event_name: str = "pull_request",
              cmake_platform: bool = True) -> dict:
    """Return the union of all changed paths; deletions/renames are inputs too.

    cmake_platform says whether the PR's CMake diff names a platform/backend;
    unknown (the default) is treated as yes.
    """
    lanes = dict.fromkeys(LANES, False)
    reason = force_full
    for path in paths:
        if not path or path.startswith("/") or ".." in path.split("/"):
            reason = "invalid changed path; full CI required"
            break
        if path.endswith(".md"):
            # The selected native/WASM builds do not consume Markdown. Known
            # machine-readable contracts/fixtures are treated separately.
            continue
        if event_name == "pull_request":
            tier = pr_tier_lanes(path, cmake_platform)
            if tier is not None:
                for lane in tier:
                    lanes[lane] = True
                continue
        if path in ("CMakeLists.txt", "VERSION", "LICENSE", "models/licenses/apache-2.0/LICENSE", ".gitmodules", "ggml") or path.startswith(("cmake/", "ggml/", "src/core/")):
            reason = "shared build/runtime dependency changed"
            break
        if path in ("tools/ci_selection.py", "tools/ci_cpu_signature.py", "tests/test_ci_selection.py") or path.startswith((".github/actions/ci-select/", ".github/actions/compiler-cache/")):
            reason = "CI selection or compiler-cache implementation changed"
            break
        if path in FULL_ABI:
            reason = "public C ABI changed"
            break
        if path in WORKFLOW_LANES:
            for lane in WORKFLOW_LANES[path]:
                lanes[lane] = True
        elif matches(path, INPAINT_PYTHON):
            lanes["inpaint_python"] = True
        elif matches(path, INPAINT_NATIVE):
            lanes["inpaint_python"] = lanes["inpaint_native"] = True
            # Source edits also receive the Linux desktop backend build; the
            # inpaint workflow itself compiles them on all three platforms.
            if path.startswith(("src/", "examples/")):
                lanes["native"] = True
        elif path == "examples/cli/main.cpp":
            lanes["native"] = lanes["inpaint_python"] = lanes["inpaint_native"] = True
            lanes["native_tests"] = True
        elif path in ("crispembed/src/marker.rs", "crispembed/src/lib.rs", "crispembed-sys/src/lib.rs", "crispembed-sys/build.rs"):
            # These also compile/link the actual Marker consumer against the
            # Linux shared library; a crate-only check cannot execute its ABI.
            lanes["rust"] = lanes["native"] = lanes["native_tests"] = True
        elif path.startswith(("crispembed/", "crispembed-sys/")) or path in ("Cargo.toml", "Cargo.lock", "scripts/vendor_rust_sources.sh"):
            lanes["rust"] = True
        elif path == "build-embed-wasm.sh" or path == "wasm/embed_wrapper.c":
            lanes["wasm_embed"] = True
        elif path in ("build-wasm.sh", "wasm/ocr_wrapper.c", "wasm/crispembed-ocr.js", "tools/wasm_size_report.py") or path.startswith(("examples/wasm-ocr/", "tests/wasm-browser/")) or matches(path, ("tests/test_wasm_ocr*.js",)):
            lanes["wasm_ocr"] = True
        elif path == "scripts/check-cpu-baseline.py":
            lanes["native"] = lanes["native_windows"] = lanes["native_macos"] = True
        elif path == "tests/test_flutter_pod_resources.py":
            # This invokes real CocoaPods/Xcode consumers on both Apple lanes.
            lanes["native_macos"] = lanes["native_tests"] = lanes["mobile"] = True
        elif matches(path, NATIVE_PYTHON):
            lanes["native"] = lanes["native_tests"] = True
        elif path in SOURCE_PREFLIGHT_FIXTURES:
            pass  # Covered by the model-free controls workflow.
        elif matches(path, NOT_BUILT):
            if path.endswith(COMPILED_EXTENSIONS) and path.startswith(("tests/", "tools/")):
                lanes["rust"] = True
        elif matches(path, CXX_SOURCE) or ("/" not in path and path.endswith(".cpp")):
            if event_name == "push":
                # Main gets complete merged-source proof for every code change
                # (mobile, sibling, WASM, Rust package, all desktops).
                reason = "compiled source changed on main; full CI required"
                break
            lanes["native"] = lanes["native_tests"] = lanes["native_windows"] = True
            if path in CXX_READ_BY_INPAINT_PYTHON:
                lanes["inpaint_python"] = True
            if apple_specific(path):
                lanes["native_macos"] = True
        else:
            # Unreviewed paths (fixtures, scripts, flutter, python package,
            # wrappers, ...). New functionality cannot silently miss CI.
            reason = "unclassified change; full CI required"
            break
    if reason:
        lanes = dict.fromkeys(LANES, True)
    lanes["inpaint_python"] |= lanes["inpaint_native"]
    lanes["native"] |= lanes["native_windows"] or lanes["native_macos"]
    lanes["bundle"] = lanes["native"] and lanes["native_windows"] and lanes["native_macos"] and lanes["mobile"]
    return {"lanes": lanes, "full": bool(reason), "reason": reason or "reviewed dependency map", "paths": sorted(set(paths))}


def desktop_platforms(lanes: dict) -> list[str]:
    """Desktop matrix legs for build.yml, in a fixed order."""
    return [name for lane, name in DESKTOP if lanes[lane]]


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, timeout=120,
    ).stdout


def require_commit_id(value: str) -> None:
    if not isinstance(value, str) or not SHA.fullmatch(value) or value == "0" * 40:
        raise ValueError("missing or invalid comparison commit")


def commit(repo: Path, value: str) -> str:
    require_commit_id(value)
    git(repo, "cat-file", "-e", value + "^{commit}")
    return value


def comparison(repo: Path, base: str, head: str, *, pull_request: bool) -> str:
    """Resolve both endpoints together, even on a depth-one merge checkout."""
    # Reject the entire pair before using either value as a fetch argument.
    require_commit_id(base)
    require_commit_id(head)

    def verify():
        commit(repo, base)
        commit(repo, head)
        if pull_request:
            git(repo, "merge-base", base, head)

    try:
        verify()
    except subprocess.CalledProcessError:
        # A PR needs ancestry on both sides. A push compares two trees, even
        # across a force push, and needs no intervening history. Never assume
        # success from fetch alone. select_event requests full CI on failure.
        depth = "--depth=64" if pull_request else "--depth=1"
        git(repo, "fetch", "--no-tags", "--no-recurse-submodules", depth, "origin", base, head)
        verify()
    return base + ("..." if pull_request else "..") + head


def parse_name_status(data: bytes) -> list[str]:
    """Parse git --name-status -z without losing spaces, newlines or old names."""
    if not data:
        return []
    if not data.endswith(b"\0"):
        raise ValueError("truncated git diff")
    fields = data[:-1].decode("utf-8", errors="strict").split("\0")
    paths = []
    index = 0
    while index < len(fields):
        status = fields[index]
        index += 1
        if status in ("A", "D", "M", "T"):
            count = 1
        elif re.fullmatch(r"[RC][0-9]{1,3}", status):
            count = 2
        else:
            raise ValueError("unrecognized git diff status")
        if index + count > len(fields) or any(not p for p in fields[index:index + count]):
            raise ValueError("incomplete git diff record")
        paths.extend(fields[index:index + count])
        index += count
    return paths


def changed_paths(event_name: str, event: dict, repo: Path) -> list[str]:
    if event_name == "pull_request":
        pr = event["pull_request"]
        spec = comparison(repo, pr["base"]["sha"], pr["head"]["sha"], pull_request=True)
    elif event_name == "push":
        spec = comparison(repo, event["before"], event["after"], pull_request=False)
    else:
        raise ValueError("event has no reviewed incremental comparison")
    return parse_name_status(git(repo, "diff", "--no-ext-diff", "--name-status", "-z", "--find-renames", spec, "--"))


def pr_labels(event: dict) -> set[str]:
    labels = event["pull_request"].get("labels") or []
    return {label["name"] for label in labels if isinstance(label, dict) and isinstance(label.get("name"), str)}


def pr_cmake_diff(event: dict, repo: Path) -> str:
    """Zero-context diff of the PR's CMake files (merge base to head)."""
    pr = event["pull_request"]
    comparison = commit(repo, pr["base"]["sha"]) + "..." + commit(repo, pr["head"]["sha"])
    return git(repo, "diff", "--no-ext-diff", "-U0", comparison, "--", "CMakeLists.txt", "cmake").decode("utf-8", errors="strict")


def select_event(event_name: str, event: dict, repo: Path = ROOT) -> dict:
    if event_name in ("workflow_dispatch", "merge_group", "schedule"):
        return selection([], force_full="manual, daily or merge-queue validation requests full CI")
    try:
        if event_name == "pull_request" and FULL_LABEL in pr_labels(event):
            return selection([], force_full=f"pull request labelled {FULL_LABEL}; full CI requested")
        paths = changed_paths(event_name, event, repo)
        cmake_platform = True
        if event_name == "pull_request" and any(matches(path, PR_CMAKE) for path in paths):
            cmake_platform = cmake_platform_sensitive(pr_cmake_diff(event, repo))
        return selection(paths, event_name=event_name, cmake_platform=cmake_platform)
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError):
        # A missing object, API/event mismatch, encoding failure or shallow
        # history is never evidence that no work is necessary.
        return selection([], force_full="change detection incomplete; full CI required")


def check_needs(needs: dict, selector: str, requirements: dict[str, str]) -> list[str]:
    """Reject failed/cancelled jobs and every skip not authorized by selection."""
    errors = []
    if set(needs) != {selector, *requirements}:
        errors.append("aggregate dependency list does not match its checked jobs")
    selected = needs.get(selector, {})
    if selected.get("result") != "success":
        errors.append(f"{selector} did not succeed")
    outputs = selected.get("outputs", {})
    if any(outputs.get(lane) not in ("true", "false") for lane in LANES):
        errors.append("selection did not provide a complete set of lane outputs")
    for job, lane in requirements.items():
        choice = outputs.get(lane)
        if choice not in ("true", "false"):
            errors.append(f"missing/invalid selection for {job}")
            continue
        expected = "success" if choice == "true" else "skipped"
        actual = needs.get(job, {}).get("result")
        if actual != expected:
            errors.append(f"{job}: expected {expected}, observed {actual}")
    return errors


def emit(report: dict) -> None:
    print(json.dumps(report, indent=2))
    if report["reason"].startswith("change detection incomplete"):
        print("::warning::Change detection was incomplete; every CI lane is selected.")
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            for name, value in {**report["lanes"], "full": report["full"]}.items():
                handle.write(f"{name}={str(value).lower()}\n")
            handle.write("desktop=" + json.dumps(desktop_platforms(report["lanes"])) + "\n")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write("## CI selection\n\n" + report["reason"] + f" ({len(report['paths'])} changed paths).\n\n")
            handle.write("| Lane | Selected |\n| --- | --- |\n")
            for name, value in report["lanes"].items():
                handle.write(f"| {name} | {str(value).lower()} |\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("select", help="select from the GitHub event and complete git diff")
    classify = commands.add_parser("classify", help="preview routing for explicit changed paths")
    classify.add_argument("--event", choices=("pull_request", "push"), default="pull_request",
                          help="preview the PR tier (default) or a push to main")
    classify.add_argument("--cmake-platform", choices=("yes", "no"), default="yes",
                          help="whether the CMake diff names a platform/backend (PR only)")
    classify.add_argument("paths", nargs="*")
    gate = commands.add_parser("check", help="validate an always-run aggregate job")
    gate.add_argument("--selector", required=True)
    gate.add_argument("jobs", nargs="+", help="job_id=selection_output")
    args = parser.parse_args()
    if args.command == "check":
        try:
            requirements = dict(item.split("=", 1) for item in args.jobs)
            errors = check_needs(json.loads(os.environ["CI_NEEDS"]), args.selector, requirements)
        except (KeyError, TypeError, ValueError):
            errors = ["invalid aggregate job configuration"]
        for error in errors:
            print("::error::" + error)
        if not errors:
            print("All selected jobs succeeded; every skipped job was explicitly unselected.")
        return int(bool(errors))
    if args.command == "classify":
        emit(selection(args.paths, event_name=args.event, cmake_platform=args.cmake_platform == "yes"))
    else:
        try:
            event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
            report = select_event(os.environ.get("GITHUB_EVENT_NAME", ""), event)
        except (KeyError, ValueError, OSError):
            report = selection([], force_full="change detection incomplete; full CI required")
        emit(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())

