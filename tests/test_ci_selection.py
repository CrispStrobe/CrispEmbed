#!/usr/bin/env python3
"""Model-free regression tests for CI routing and its required result checks."""

import ast
import functools
import importlib.util
import contextlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("ci_selection", ROOT / "tools/ci_selection.py")
ci = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ci)


class RoutingTests(unittest.TestCase):
    def lanes(self, *paths, event_name="pull_request", **kwargs):
        report = ci.selection(list(paths), event_name=event_name, **kwargs)
        return {key for key, selected in report["lanes"].items() if selected}

    def test_markdown_needs_no_compilers(self):
        self.assertEqual(self.lanes("README.md", "docs/inpainting-cli.md", "crispembed/README.md"), set())

    def test_inpaint_python_changes_do_not_compile_native_code(self):
        for path in (
            "tests/test_prepare_migan_inpaint.py", "tools/migan512_reference_contract.py",
            "tools/prepare_migan_inpaint.py", "models/convert-migan-to-gguf.py",
            "tests/test_inpaint_video_quality.py", "tests/test_inpaint_engine_live_controls.py",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path), {"inpaint_python"})

    def test_contracts_and_consumed_receipts_are_not_ignored(self):
        for path in (
            "docs/inpaint-publication-v1.json", "docs/latent-inpaint-source-contract.json",
            "docs/migan512-reference-contract.json", "tests/results/migan/original-reference.json",
        ):
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path), {"inpaint_python"})

    def test_unknown_fixtures_fail_closed(self):
        for path in ("tests/fixtures/new.json", "tests/regression/new.json"):
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path), set(ci.LANES))
        for path in ("flutter/crispembed/lib/x.dart", "python/crispembed/__init__.py"):
            with self.subTest(path=path, event="push"):
                self.assertEqual(self.lanes(path, event_name="push"), set(ci.LANES))

    def test_lightonocr3_4b_source_preflight_needs_no_native_build(self):
        fixtures = sorted(
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / "tests/fixtures/lightonocr3-4b-source").rglob("*")
            if path.is_file()
        )
        self.assertTrue(fixtures)
        paths = ["models/lightonocr3_4b_profile.py", "tests/test_lightonocr3_4b_profile.py", *fixtures]
        for path in paths:
            for event_name in ("pull_request", "push"):
                with self.subTest(path=path, event=event_name):
                    report = ci.selection([path], event_name=event_name)
                    self.assertFalse(report["full"])
                    self.assertFalse(any(report["lanes"].values()))

    def test_unreviewed_source_fixture_inputs_still_fail_closed(self):
        for path in (
            "tests/fixtures/lightonocr3-4b-source/new.json",
            "tests/fixtures/lightonocr3-4b-source/nested/config.json",
            "tests/fixtures/lightonocr3-4b-source/model.safetensors",
            "tests/fixtures/lightonocr3-4b-source/model.gguf",
            "tests/fixtures/lightonocr3-4b-source/tokenizer.json",
            "tests/fixtures/lightonocr3-4b-source/LightOnOCR-3-4B-tokenizer.prefix.extra.txt",
            "tests/fixtures/lightonocr3-4b-source/LICENSE.txt",
            "tests/fixtures/lightonocr3-4b-source-next/config.json",
        ):
            for event_name in ("pull_request", "push"):
                with self.subTest(path=path, event=event_name):
                    report = ci.selection([path], event_name=event_name)
                    self.assertTrue(report["full"])
                    self.assertTrue(all(report["lanes"].values()))

    def test_source_preflight_inputs_do_not_mask_runtime_dependencies(self):
        fixture = "tests/fixtures/lightonocr3-4b-source/config.json"
        for dependency in ("src/new-engine.cpp", "src/core/new-kernel.h", "tools/ci_selection.py"):
            for event_name in ("pull_request", "push"):
                expected = ci.selection([dependency], event_name=event_name)
                for paths in ([fixture, dependency], [dependency, fixture]):
                    with self.subTest(paths=paths, event=event_name):
                        report = ci.selection(paths, event_name=event_name)
                        self.assertEqual(report["full"], expected["full"])
                        self.assertEqual(report["lanes"], expected["lanes"])

    def test_evidence_workflows_and_python_tooling_build_nothing(self):
        # Their consumers are path-filtered evidence workflows. The closure test
        # below proves that no ordinary-lane entry point reads them.
        for path in (
            "docs/new-contract.json", "tests/results/new/receipt.json", "tests/results/g1/metal/fox.png.txt",
            ".github/workflows/ocr-quality.yml", ".github/workflows/new-audit-v1.yml",
            ".github/actions/scifact-setup/action.yml", "tools/ci-heavy/new_audit.py",
            "tools/ci-heavy/got_ocr2_f16_republish.sh", "tools/kaggle/new-kernel/kernel-metadata.json",
            "tools/new_dump_reference.py", "models/convert-new-to-gguf.py", "tests/test_new_contract.py",
            "PLAN.md", "HISTORY.md", "PERFORMANCE.md",
        ):
            for event_name in ("pull_request", "push"):
                with self.subTest(path=path, event=event_name):
                    report = ci.selection([path], event_name=event_name)
                    self.assertFalse(any(report["lanes"].values()))
                    self.assertFalse(report["full"])

    def test_compiled_engine_source_pr_gets_linux_tests_and_msvc(self):
        expected = {"native", "native_windows", "native_tests"}
        for path in ("src/glm_ocr.cpp", "src/new-engine.cpp", "examples/cli/model_mgr.h", "tests/test_new.cpp", "tools/quantize.cpp", "bench_compare.cpp"):
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path), expected)

    def test_apple_specific_source_adds_macos(self):
        for path in ("src/marker_backend.cpp", "tools/metal/mm_bench.cpp", "src/new_bridge.mm"):
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path), {"native", "native_windows", "native_macos", "native_tests"})

    def test_compiled_source_on_main_push_runs_everything(self):
        for path in ("src/glm_ocr.cpp", "examples/cli/model_mgr.cpp", "tests/test_new.cpp"):
            with self.subTest(path=path):
                report = ci.selection([path], event_name="push")
                self.assertTrue(report["full"])
                self.assertTrue(all(report["lanes"].values()))

    def test_public_c_abi_runs_everything(self):
        for path in ("src/crispembed.h", "src/crispembed.cpp"):
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path, event_name="push"), set(ci.LANES))
        # Every binding consumer reads the header, so a PR keeps the fallback.
        self.assertEqual(self.lanes("src/crispembed.h"), set(ci.LANES))

    def test_vendored_only_sources_select_only_the_crate(self):
        for path in ("tests/results/teleocr/public-f16/source-snapshot/src/crispembed.cpp", "tools/kaggle/moedern-vago-compare/bench_ours.c"):
            for event_name in ("pull_request", "push"):
                with self.subTest(path=path, event=event_name):
                    self.assertEqual({k for k, v in ci.selection([path], event_name=event_name)["lanes"].items() if v}, {"rust"})

    def test_linux_python_consumers_need_only_linux_native(self):
        for path in ("tests/test_ultrabert_api_log.py", "tests/run_marker_binding_lifecycle.py", "tools/ci-heavy/ultrabert_api.py", "tests/results/ultrabert/source-audit.json", "kaggle_harness.py", "tools/kaggle/ocr-gpu-bench/kaggle_harness.py"):
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path), {"native", "native_tests"})

    def test_marker_rust_binding_changes_execute_the_native_consumer(self):
        for path in ("crispembed/src/marker.rs", "crispembed/src/lib.rs", "crispembed-sys/src/lib.rs", "crispembed-sys/build.rs"):
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path), {"rust", "native", "native_tests"})

    def test_cocoapods_consumer_changes_execute_both_apple_lanes(self):
        self.assertEqual(self.lanes("tests/test_flutter_pod_resources.py"),
                         {"native", "native_macos", "native_tests", "mobile"})

    def test_desktop_legs_follow_lanes_and_imply_linux(self):
        report = ci.selection(["src/glm_ocr.cpp"])
        self.assertEqual(ci.desktop_platforms(report["lanes"]), ["linux-x86_64", "windows-x86_64"])
        report = ci.selection(["scripts/check-cpu-baseline.py"])
        self.assertEqual(ci.desktop_platforms(report["lanes"]), ["linux-x86_64", "macos-arm64", "windows-x86_64"])
        self.assertEqual(ci.desktop_platforms(ci.selection(["README.md"])["lanes"]), [])
        for paths in (["CMakeLists.txt"], [".github/workflows/build.yml"]):
            with self.subTest(paths=paths):
                lanes = ci.selection(paths, event_name="push")["lanes"]
                self.assertEqual(len(ci.desktop_platforms(lanes)), 3)
                self.assertTrue(lanes["bundle"])
                lanes = ci.selection(paths, cmake_platform=False)["lanes"]
                self.assertEqual(ci.desktop_platforms(lanes), ["linux-x86_64", "windows-x86_64"])
                self.assertFalse(lanes["bundle"])
        self.assertFalse(ci.selection(["src/marker_backend.cpp"])["lanes"]["bundle"])

    def test_temporal_source_gap_is_covered(self):
        expected = {"native", "inpaint_python", "inpaint_native"}
        for path in ("src/inpaint_temporal.cpp", "src/inpaint_temporal.h", "examples/cli/inpaint_cli.cpp"):
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path), expected)

    def test_native_contract_changes_use_all_three_inpaint_platforms(self):
        for path in ("tests/test_inpaint_temporal.cpp", "tests/inpaint_cli_driver.cpp", "tests/test_inpaint_cli.py", "tests/inpaint_video_quality.py"):
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path), {"inpaint_python", "inpaint_native"})

    def test_shared_dependencies_and_unknown_code_run_full(self):
        for path in (
            "CMakeLists.txt", "cmake/FindThreads.cmake", "ggml", "ggml/src/ggml.c",
            ".gitmodules", "VERSION", "models/licenses/apache-2.0/LICENSE", "src/core/image_out.cpp", "src/crispembed.cpp",
            "unrecognized-file", "scripts/new.sh",
        ):
            with self.subTest(path=path, event="push"):
                self.assertEqual(self.lanes(path, event_name="push"), set(ci.LANES))
        # On a PR the backend/platform-wide inputs and unknown paths stay full.
        for path in ("ggml", "ggml/src/ggml.c", ".gitmodules", "VERSION", "models/licenses/apache-2.0/LICENSE",
                     "unrecognized-file", "scripts/new.sh"):
            with self.subTest(path=path, event="pull_request"):
                self.assertEqual(self.lanes(path, cmake_platform=False), set(ci.LANES))

    def test_selector_or_cache_changes_exercise_every_lane(self):
        for path in ("tools/ci_selection.py", "tests/test_ci_selection.py", ".github/actions/ci-select/action.yml", ".github/actions/compiler-cache/action.yml"):
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path, event_name="push"), set(ci.LANES))

    def test_own_workflow_changes_trigger_their_complete_proof(self):
        self.assertEqual(self.lanes(".github/workflows/build.yml", event_name="push"), {"native", "native_windows", "native_macos", "native_tests", "mobile", "sibling", "bundle"})
        self.assertEqual(self.lanes(".github/workflows/build.yml"), set(ci.PR_BASELINE))
        self.assertEqual(self.lanes(".github/workflows/inpaint-cli.yml"), {"inpaint_python", "inpaint_native"})
        self.assertEqual(self.lanes(".github/workflows/rust-crates.yml"), {"rust"})
        self.assertEqual(self.lanes(".github/workflows/build-wasm.yml"), {"wasm_ocr"})
        self.assertEqual(self.lanes(".github/workflows/build-wasm-embed.yml"), {"wasm_embed"})

    def test_wasm_and_rust_changes_do_not_start_unrelated_builds(self):
        self.assertEqual(self.lanes("wasm/crispembed-ocr.js"), {"wasm_ocr"})
        self.assertEqual(self.lanes("tests/wasm-browser/e2e.test.js"), {"wasm_ocr"})
        self.assertEqual(self.lanes("wasm/embed_wrapper.c"), {"wasm_embed"})
        self.assertEqual(self.lanes("build-embed-wasm.sh"), {"wasm_embed"})
        self.assertEqual(self.lanes("crispembed/Cargo.toml", "scripts/vendor_rust_sources.sh", "Cargo.lock"), {"rust"})

    def test_unreviewed_wasm_source_does_not_skip_embedding_build(self):
        for path in ("wasm/embed_helpers.h", "wasm/new-wrapper.js", "wasm/crispembed-ocr-wasm/src/lib.rs"):
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path), set(ci.LANES))

    def test_mixed_changes_take_union(self):
        self.assertEqual(self.lanes("src/inpaint_temporal.cpp", "wasm/ocr_wrapper.c", "README.md"), {"native", "inpaint_python", "inpaint_native", "wasm_ocr"})

    def test_manual_and_missing_events_run_full(self):
        for event_name, event in (("workflow_dispatch", {}), ("merge_group", {}), ("schedule", {}), ("push", {}), ("pull_request", {}), ("future_event", {})):
            with self.subTest(event=event_name):
                self.assertTrue(all(ci.select_event(event_name, event)["lanes"].values()))

    def test_incomplete_detection_cannot_pass_as_no_changes(self):
        for error in (ValueError("missing parent"), subprocess.TimeoutExpired("git", 120), OSError("unavailable")):
            with self.subTest(error=type(error).__name__), patch.object(ci, "changed_paths", side_effect=error):
                report = ci.select_event("pull_request", {})
                self.assertTrue(report["full"])
                self.assertIn("incomplete", report["reason"])
                self.assertTrue(all(report["lanes"].values()))

    def test_zero_sha_and_invalid_refs_cannot_be_git_options(self):
        for value in ("0" * 40, "--upload-pack=evil", "refs/heads/main", "", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ci.commit(ROOT, value)

    def test_nul_delimited_renames_deletes_and_unusual_paths(self):
        data = b"R100\0src/inpaint_temporal.cpp\0notes renamed.md\0D\0docs/inpaint-publication-v1.json\0M\0a\tb\nc.cpp\0"
        paths = ci.parse_name_status(data)
        self.assertEqual(paths, ["src/inpaint_temporal.cpp", "notes renamed.md", "docs/inpaint-publication-v1.json", "a\tb\nc.cpp"])
        for bad in (b"M\0truncated", b"R100\0only-one\0", b"Q\0file\0", b"M\0\0", b"M\0\xff\0"):
            with self.subTest(data=bad), self.assertRaises(ValueError):
                ci.parse_name_status(bad)

    def test_outputs_are_explicit_lowercase_booleans(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            summary = Path(directory) / "summary"
            with patch.dict(os.environ, {"GITHUB_OUTPUT": str(output), "GITHUB_STEP_SUMMARY": str(summary)}), contextlib.redirect_stdout(io.StringIO()):
                ci.emit(ci.selection(["README.md"]))
            fields = dict(line.split("=", 1) for line in output.read_text().splitlines())
            self.assertEqual(set(fields), set(ci.LANES) | {"full", "desktop"})
            self.assertEqual(fields.pop("desktop"), "[]")
            self.assertEqual(set(fields.values()), {"false"})
            self.assertIn("CI selection", summary.read_text())


class PullRequestTierTests(unittest.TestCase):
    """The lean PR tier. Each rule must leave the main-push fallback intact."""

    BASELINE = {"native", "native_windows", "native_tests"}

    def lanes(self, *paths, **kwargs):
        report = ci.selection(list(paths), event_name="pull_request", **kwargs)
        self.assertFalse(report["full"], report["reason"])
        return {key for key, selected in report["lanes"].items() if selected}

    def test_baseline_is_linux_tests_and_msvc(self):
        self.assertEqual(set(ci.PR_BASELINE), self.BASELINE)
        self.assertEqual(self.lanes("src/glm_ocr.cpp"), self.BASELINE)

    def test_cmake_without_platform_changes_gets_baseline_sibling_and_crate(self):
        for path in ("CMakeLists.txt", "cmake/FindThreads.cmake", "cmake/crispembed.pc.in"):
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path, cmake_platform=False), self.BASELINE | {"sibling", "rust"})

    def test_cmake_platform_or_unknown_diff_stays_full(self):
        for kwargs in ({}, {"cmake_platform": True}):
            with self.subTest(**kwargs):
                report = ci.selection(["CMakeLists.txt"], **kwargs)
                self.assertTrue(report["full"])
                self.assertTrue(all(report["lanes"].values()))

    def test_core_gets_sibling_and_macos_only_for_apple_sources(self):
        core = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "src/core").rglob("*") if p.is_file())
        plain = [p for p in core if not ci.apple_specific(p) and p not in ci.CXX_READ_BY_INPAINT_PYTHON]
        apple = [p for p in core if ci.apple_specific(p) and p not in ci.CXX_READ_BY_INPAINT_PYTHON]
        self.assertTrue(plain and apple)
        self.assertEqual(self.lanes(plain[0]), self.BASELINE | {"sibling"})
        self.assertEqual(self.lanes(apple[0]), self.BASELINE | {"sibling", "native_macos"})

    def test_core_sources_pinned_by_inpaint_contracts_keep_them(self):
        pinned = [p for p in ci.CXX_READ_BY_INPAINT_PYTHON if p.startswith("src/core/")]
        self.assertTrue(pinned)
        for path in pinned:
            with self.subTest(path=path):
                self.assertTrue({"sibling", "inpaint_python"} <= self.lanes(path))

    def test_c_abi_implementation_adds_the_crate(self):
        self.assertEqual(self.lanes("src/crispembed.cpp"), self.BASELINE | {"rust"})

    def test_selector_code_and_build_workflow_get_the_baseline(self):
        for path in ("tools/ci_selection.py", "tests/test_ci_selection.py",
                     ".github/actions/ci-select/action.yml", ".github/workflows/build.yml"):
            with self.subTest(path=path):
                self.assertEqual(self.lanes(path), self.BASELINE)

    def test_compiler_cache_changes_stay_full(self):
        for path in (".github/actions/compiler-cache/action.yml", "tools/ci_cpu_signature.py"):
            with self.subTest(path=path):
                self.assertTrue(ci.selection([path])["full"])

    def test_python_package_and_flutter_plugin_lanes(self):
        self.assertEqual(self.lanes("python/crispembed/_binding.py", "python/pyproject.toml"), {"native", "native_tests"})
        self.assertEqual(self.lanes("flutter/crispembed/lib/src/marker.dart"),
                         {"native", "native_windows", "native_macos", "native_tests", "mobile", "bundle"})

    def test_cmake_platform_detection_reads_changed_lines_only(self):
        sensitive = ci.cmake_platform_sensitive
        self.assertFalse(sensitive("--- a/CMakeLists.txt\n+++ b/CMakeLists.txt\n@@ -10 +10,2 @@\n+    src/new_model.cpp\n+add_executable(test-new tests/test_new.cpp)\n"))
        self.assertFalse(sensitive(""))
        for line in ("+if(GGML_METAL)", "-  set(CMAKE_OSX_DEPLOYMENT_TARGET 12.0)", "+if(APPLE)", "+if(ANDROID)",
                     "+if(EMSCRIPTEN)", "+  option(CRISPEMBED_VULKAN ON)", "+target_link_libraries(x ggml-cuda)",
                     "+if(CMAKE_SYSTEM_NAME STREQUAL iOS)", "-set(BUILD_SHARED_LIBS OFF)", "+add_library(crispembed-wasm x.c)"):
            with self.subTest(line=line):
                self.assertTrue(sensitive("@@ -1 +1 @@\n" + line + "\n"))
        # Unchanged context and file headers never decide.
        self.assertFalse(sensitive("--- a/cmake/apple.cmake\n+++ b/cmake/apple.cmake\n if(APPLE)\n+  src/x.cpp\n"))

    def test_full_label_selects_every_lane_before_any_diff(self):
        event = {"pull_request": {"labels": [{"name": "documentation"}, {"name": ci.FULL_LABEL}]}}
        with patch.object(ci, "changed_paths") as diff:
            report = ci.select_event("pull_request", event)
        diff.assert_not_called()
        self.assertTrue(report["full"])
        self.assertIn(ci.FULL_LABEL, report["reason"])
        self.assertTrue(all(report["lanes"].values()))

    def test_other_labels_keep_the_lean_tier(self):
        event = {"pull_request": {"labels": [{"name": "documentation"}], "base": {}, "head": {}}}
        with patch.object(ci, "changed_paths", return_value=["src/glm_ocr.cpp"]):
            report = ci.select_event("pull_request", event)
        self.assertFalse(report["full"])
        self.assertEqual({k for k, v in report["lanes"].items() if v}, self.BASELINE)

    def test_pr_lanes_are_a_subset_of_main_push_lanes(self):
        # Nothing leaves CI: whatever a PR skips, the push to main still runs.
        tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], check=True, capture_output=True).stdout.decode().split("\0")
        samples = [p for p in tracked if p] + [
            "CMakeLists.txt", "cmake/new.cmake", "src/core/new.h", "python/crispembed/new.py",
            "flutter/crispembed/ios/new.podspec", ".github/actions/ci-select/action.yml",
        ]
        for path in samples:
            pr = ci.selection([path], event_name="pull_request", cmake_platform=False)["lanes"]
            push = ci.selection([path], event_name="push")["lanes"]
            extra = [lane for lane in ci.LANES if pr[lane] and not push[lane]]
            if extra:
                self.fail(f"{path}: PR selects {extra} that a push to main would not")



class GitDiffTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        self.git("init", "-q")
        self.git("config", "user.email", "ci-test@example.invalid")
        self.git("config", "user.name", "CI routing test")
        self.base = self.commit_file("README.md", "base\n")

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.repo), *args], stderr=subprocess.PIPE).decode().strip()

    def commit_file(self, path, content):
        file = self.repo / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content)
        self.git("add", "--", path)
        self.git("commit", "-qm", "fixture change")
        return self.git("rev-parse", "HEAD")

    def shallow(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        target = Path(directory.name) / "checkout"
        self.git("clone", "--no-local", "--depth=1", "-q", self.repo.as_uri(), str(target))
        return target

    def test_shallow_merge_fetches_both_parents_once(self):
        self.git("checkout", "-qb", "feature")
        self.commit_file("src/word_align.cpp", "// native\\n")
        head = self.commit_file("docs/guide.md", "notes\\n")
        self.git("checkout", "-qb", "base", self.base)
        base = self.commit_file("src/new-unrelated.cpp", "// base\\n")
        self.git("merge", "--no-ff", "-qm", "merge fixture", head)
        checkout = self.shallow()
        event = {"pull_request": {"base": {"sha": base}, "head": {"sha": head}}}
        with patch.object(ci, "git", wraps=ci.git) as calls:
            result = ci.select_event("pull_request", event, checkout)
            again = ci.select_event("pull_request", event, checkout)
        fetches = [call.args for call in calls.call_args_list if call.args[1] == "fetch"]
        self.assertEqual(fetches, [(checkout, "fetch", "--no-tags", "--no-recurse-submodules",
                                    "--depth=64", "origin", base, head)])
        self.assertEqual(result, again)
        self.assertFalse(result["full"])
        self.assertEqual(result["paths"], ["docs/guide.md", "src/word_align.cpp"])
        self.assertTrue(result["lanes"]["native_windows"])

    def test_push_fetches_only_endpoint_trees(self):
        middle = self.commit_file("src/word_align.cpp", "// native\\n")
        head = self.commit_file("docs/guide.md", "notes\\n")
        checkout = self.shallow()
        result = ci.select_event("push", {"before": self.base, "after": head}, checkout)
        self.assertEqual(result["paths"], ["docs/guide.md", "src/word_align.cpp"])
        self.assertTrue(result["lanes"]["native"])
        with self.assertRaises(subprocess.CalledProcessError):
            ci.git(checkout, "cat-file", "-e", middle + "^{commit}")

    def test_batched_fetch_fails_closed(self):
        checkout = self.shallow()
        event = {"pull_request": {"base": {"sha": self.base}, "head": {"sha": "1" * 40}}}
        report = ci.select_event("pull_request", event, checkout)
        self.assertTrue(report["full"])
        self.assertTrue(all(report["lanes"].values()))
        event["pull_request"]["head"]["sha"] = "--upload-pack=bad"
        with patch.object(ci, "git") as calls:
            self.assertTrue(ci.select_event("pull_request", event, checkout)["full"])
        calls.assert_not_called()

    def test_pr_uses_cumulative_diff_even_when_last_commit_is_docs(self):
        self.commit_file("src/inpaint_temporal.cpp", "int temporal;\n")
        head = self.commit_file("docs/note.md", "later docs\n")
        event = {"pull_request": {"base": {"sha": self.base}, "head": {"sha": head}}}
        report = ci.select_event("pull_request", event, self.repo)
        self.assertFalse(report["full"])
        self.assertTrue(report["lanes"]["inpaint_native"])
        self.assertEqual(set(report["paths"]), {"src/inpaint_temporal.cpp", "docs/note.md"})

    def test_pr_excludes_unrelated_changes_on_advanced_base_branch(self):
        head = self.commit_file("docs/note.md", "feature\n")
        self.git("checkout", "-q", "--detach", self.base)
        advanced = self.commit_file("src/unrelated.cpp", "int other;\n")
        event = {"pull_request": {"base": {"sha": advanced}, "head": {"sha": head}}}
        report = ci.select_event("pull_request", event, self.repo)
        self.assertEqual(report["paths"], ["docs/note.md"])
        self.assertFalse(any(report["lanes"].values()))

    def test_push_uses_before_and_after_for_all_commits(self):
        self.commit_file("src/inpaint_temporal.cpp", "int temporal;\n")
        head = self.commit_file("README.md", "docs-only tip\n")
        report = ci.select_event("push", {"before": self.base, "after": head}, self.repo)
        self.assertFalse(report["full"])
        self.assertTrue(report["lanes"]["inpaint_native"])

    def test_rename_away_from_native_and_deleted_contract_keep_old_dependency(self):
        self.commit_file("src/inpaint_temporal.cpp", "int temporal;\n")
        before = self.commit_file("docs/inpaint-publication-v1.json", "{}\n")
        self.git("mv", "src/inpaint_temporal.cpp", "archived.md")
        self.git("rm", "docs/inpaint-publication-v1.json")
        self.git("commit", "-qm", "rename and deletion")
        head = self.git("rev-parse", "HEAD")
        report = ci.select_event("push", {"before": before, "after": head}, self.repo)
        self.assertFalse(report["full"])
        self.assertTrue(report["lanes"]["inpaint_native"])
        self.assertIn("src/inpaint_temporal.cpp", report["paths"])
        self.assertIn("docs/inpaint-publication-v1.json", report["paths"])

    def test_pr_cmake_routing_reads_the_changed_lines(self):
        base = self.commit_file("CMakeLists.txt", "if(APPLE)\n  set(X 1)\nendif()\nadd_library(core a.cpp)\n")
        plain = self.commit_file("CMakeLists.txt", "if(APPLE)\n  set(X 1)\nendif()\nadd_library(core a.cpp b.cpp)\n")
        event = {"pull_request": {"base": {"sha": base}, "head": {"sha": plain}, "labels": []}}
        report = ci.select_event("pull_request", event, self.repo)
        self.assertFalse(report["full"], report["reason"])
        self.assertEqual({k for k, v in report["lanes"].items() if v}, set(ci.PR_BASELINE) | {"sibling", "rust"})
        # The same edit pushed to main, and a platform edit on a PR, stay full.
        self.assertTrue(ci.select_event("push", {"before": base, "after": plain}, self.repo)["full"])
        metal = self.commit_file("CMakeLists.txt", "if(APPLE)\n  set(GGML_METAL ON)\nendif()\nadd_library(core a.cpp b.cpp)\n")
        event["pull_request"]["head"]["sha"] = metal
        self.assertTrue(ci.select_event("pull_request", event, self.repo)["full"])
        event["pull_request"]["labels"] = [{"name": ci.FULL_LABEL}]
        event["pull_request"]["head"]["sha"] = plain
        self.assertTrue(ci.select_event("pull_request", event, self.repo)["full"])


class AggregateGateTests(unittest.TestCase):
    def needs(self, selected=True, result=None):
        outputs = {lane: str(selected).lower() for lane in ci.LANES}
        return {
            "changes": {"result": "success", "outputs": outputs},
            "build": {"result": result or ("success" if selected else "skipped")},
        }

    def test_selected_success_and_intentional_skip_pass(self):
        for selected in (True, False):
            self.assertEqual(ci.check_needs(self.needs(selected), "changes", {"build": "native"}), [])

    def test_selected_failure_cancel_and_unexpected_skip_fail(self):
        for result in ("failure", "cancelled", "skipped", "unknown"):
            with self.subTest(result=result):
                self.assertTrue(ci.check_needs(self.needs(True, result), "changes", {"build": "native"}))

    def test_failed_or_missing_selector_and_lost_outputs_fail(self):
        for state in ("failure", "cancelled", "skipped"):
            needs = self.needs(False)
            needs["changes"]["result"] = state
            self.assertTrue(ci.check_needs(needs, "changes", {"build": "native"}))
        needs = self.needs(False)
        del needs["changes"]["outputs"]["native"]
        self.assertTrue(ci.check_needs(needs, "changes", {"build": "native"}))
        self.assertTrue(ci.check_needs({}, "changes", {"build": "native"}))

    def test_unchecked_dependencies_and_failure_in_unselected_job_fail(self):
        needs = self.needs(False)
        needs["forgotten-job"] = {"result": "failure"}
        self.assertTrue(ci.check_needs(needs, "changes", {"build": "native"}))
        for state in ("failure", "cancelled"):
            self.assertTrue(ci.check_needs(self.needs(False, state), "changes", {"build": "native"}))


class NativeCacheTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("ci_cpu_signature", ROOT / "tools/ci_cpu_signature.py")
        self.cpu = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.cpu)
        self.record = "\n".join((
            "processor : 0", "vendor_id : GenuineIntel", "cpu family : 6",
            "model : 85", "stepping : 7", "cpu MHz : 2400.000",
            "flags : fpu sse sse2 avx avx2", "bogomips : 4800.00",
        ))

    def test_signature_ignores_frequency_processor_index_and_flag_order(self):
        changed = self.record.replace("processor : 0", "processor : 3").replace("2400.000", "3200.000").replace("4800.00", "6400.00").replace("fpu sse sse2 avx avx2", "avx2 fpu avx sse2 sse")
        expected = self.cpu.cpu_signature(self.record)
        self.assertIsNotNone(expected)
        self.assertEqual(expected, self.cpu.cpu_signature(changed))
        self.assertEqual(expected, self.cpu.cpu_signature(self.record + "\n\n" + changed))

    def test_model_and_instruction_set_changes_isolate_caches(self):
        signature = self.cpu.cpu_signature(self.record)
        for changed in (self.record.replace("model : 85", "model : 143"), self.record.replace("avx2", "avx2 avx512f"), self.record.replace("stepping : 7", "stepping : 8")):
            with self.subTest(cpu=changed):
                self.assertNotEqual(signature, self.cpu.cpu_signature(changed))

    def test_missing_unknown_or_heterogeneous_cpu_disables_cache(self):
        for invalid in ("", "processor : 0\nCPU part : 0xd03", self.record.replace("flags : fpu sse sse2 avx avx2", "flags :"), self.record + "\n\n" + self.record.replace("avx2", "avx512f")):
            with self.subTest(cpu=invalid):
                self.assertIsNone(self.cpu.cpu_signature(invalid))
        with patch.object(self.cpu.Path, "read_text", side_effect=OSError("unavailable")):
            self.assertEqual(self.cpu.main(), 1)


# Python entry points the ordinary lanes run (outside the always-run selector
# job), and the lanes that must be selected when they or anything they import
# or read changes.
CONSUMERS = {
    **{f"tests/{name}.py": ("inpaint_python",) for name in (
        "test_prepare_migan_inpaint", "test_inpaint_png", "test_inpaint_engine_live_controls",
        "test_migan_reference_contract", "test_migan_native_driver", "test_migan512_contract",
        "test_latent_inpaint_contract", "test_latent_inpaint_original_import",
        "test_inpaint_gguf_publish", "test_inpaint_video_quality")},
    "tests/test_inpaint_cli.py": ("inpaint_native",),
    "tests/inpaint_video_quality.py": ("inpaint_native",),
    "tests/test_inpaint_model.py": ("inpaint_native",),
    "tools/prepare_migan_inpaint.py": ("inpaint_python",),
    "tests/test_ultrabert_api_log.py": ("native", "native_tests"),
    "tests/test_vendored_kaggle_harness.py": ("native", "native_tests"),
    "tests/test_teleocr_loader.py": ("native", "native_tests"),
    "tests/test_unlimited_ocr_license.py": ("native", "native_tests"),
    "tests/test_marker_lifecycle.py": ("native", "native_tests"),
    "tests/test_marker_real_pdf.py": ("native", "native_tests"),
    "tests/test_marker_glyphless.py": ("native", "native_tests"),
    "tests/test_marker_installed_wheel.py": ("native", "native_tests"),
    "tests/test_flutter_pod_resources.py": ("native", "native_macos", "native_tests", "mobile"),
    "tests/run_marker_binding_lifecycle.py": ("native", "native_tests"),
    "tests/test_doc_split.py": ("native", "native_tests"),
    "tests/test_cli_engine_names.py": ("native", "native_tests"),
    "tests/test_diacritizer_clients.py": ("native", "native_tests"),
    "tools/wasm_size_report.py": ("wasm_ocr",),
    "scripts/check-cpu-baseline.py": ("native", "native_windows", "native_macos"),
}
ALWAYS_RUN = {
    "tests/test_ci_selection.py", "tools/ci_selection.py", "tests/test_lfm2_performance_process.py",
    "tests/test_wait_required_checks.py",
    "tests/test_cancel_merged_runs.py",
    "tests/test_kpush.py",
    "tests/test_pubdev_release_gate.py", "tests/test_unlimited_ocr2_quant_policy.py",
    # Model-free ctypes controls run unconditionally in build.yml's Linux job.
    "tests/test_ocr_review_binding.py",
}
ORDINARY = ("build.yml", "build-wasm.yml", "build-wasm-embed.yml", "rust-crates.yml", "inpaint-cli.yml")
# These have one lane, so one job selects, builds and reports (its lane, and its
# stable check name).
SINGLE = {"build-wasm.yml": ("wasm_ocr", "OCR WASM result"),
          "build-wasm-embed.yml": ("wasm_embed", "Embedding WASM result"),
          "rust-crates.yml": ("rust", "Rust crates result")}
# The others: jobs that select for themselves, with the lane that builds them, and
# jobs that wait for the first one, with the lane that starts them.
FANOUT = {
    "build.yml": ({"linux": "native", "windows": "native_windows"},
                  {"macos": "native_macos", "sibling-crispasr": "sibling", "build-android": "mobile",
                   "build-ios": "mobile", "bundle-flutter": "bundle"}),
    "inpaint-cli.yml": ({"linux": "inpaint_python"}, {"contracts": "inpaint_python"}),
}


def workflow_jobs(filename: str) -> dict:
    """The text of each job, as (head, [step, ...])."""
    text = (ROOT / ".github/workflows" / filename).read_text(encoding="utf-8").split("\njobs:\n", 1)[1]
    parts = re.split(r"(?m)^  ([\w-]+):\n", text)[1:]
    jobs = {}
    for name, body in zip(parts[::2], parts[1::2]):
        head, steps = body.split("\n    steps:\n", 1)
        jobs[name] = (head + "\n", re.split(r"(?m)^      - ", steps)[1:])
    return jobs
# Label events other than ci:full get their own concurrency group, so they
# cannot cancel the PR's real run (their jobs skip).
LABEL_ONLY_FULL = "(github.event.action != 'labeled' || github.event.label.name == 'ci:full')"
LABEL_GROUP_SUFFIX = "${{ github.event.action == 'labeled' && github.event.label.name != 'ci:full' && format('-label-{0}', github.run_id) || '' }}"
# Shared build inputs that start the Build tier on a PR. Model, contract and
# evidence workflows list them for main pushes only.
SHARED_BUILD_GLOBS = {"CMakeLists.txt", ".gitmodules", "ggml", "ggml/**", "cmake/**", "cmake/*",
                      "third_party/c2pa/**", "src/core/**", "src/core/*", "include/**", "src/**", "src/*"}
LITERAL = re.compile(r"^(?:tools|tests|docs|models|scripts|examples|src|wasm)/[\w./+-]+$")


def python_closure(entry: str) -> set:
    """Over-approximate repo files an entry point imports or names literally."""
    search = [ROOT / "tools", ROOT / "tests", ROOT / "tools/ci-heavy", ROOT]
    seen, queue = set(), [ROOT / entry]
    while queue:
        path = queue.pop()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        if path.suffix != ".py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            for name in names:
                for folder in [path.parent, *search]:
                    candidate = folder / (name.split(".")[0] + ".py")
                    if candidate.is_file():
                        queue.append(candidate)
                        break
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and LITERAL.match(node.value):
                queue.append(ROOT / node.value)
    return {p.relative_to(ROOT).as_posix() for p in seen}


class DependencyClosureTests(unittest.TestCase):
    def test_every_ordinary_python_entry_point_is_mapped(self):
        invoked = set()
        for filename in ORDINARY:
            text = (ROOT / ".github/workflows" / filename).read_text()
            invoked |= set(re.findall(r"python3?\s+((?:tests|tools|scripts)/[\w./-]+\.py)", text))
            invoked |= set(re.findall(r"\}\}\s+((?:tests|tools|scripts)/[\w./-]+\.py)", text))
        self.assertTrue(invoked)
        self.assertEqual(invoked - ALWAYS_RUN - set(CONSUMERS), set(), "map new entry points in CONSUMERS")

    def test_consumer_dependencies_select_their_lanes(self):
        for entry, required in CONSUMERS.items():
            for dependency in sorted(python_closure(entry)):
                for event_name in ("pull_request", "push"):
                    lanes = ci.selection([dependency], event_name=event_name)["lanes"]
                    with self.subTest(entry=entry, dependency=dependency, event=event_name):
                        self.assertTrue(all(lanes[lane] for lane in required), f"{dependency} must select {required}")

    def test_vendored_kaggle_harness_copies_select_linux_tests(self):
        copies = subprocess.run(["git", "-C", str(ROOT), "ls-files", "*kaggle_harness.py"], check=True, capture_output=True, text=True).stdout.split()
        self.assertTrue(copies)
        for path in copies:
            with self.subTest(path=path):
                self.assertTrue(ci.selection([path])["lanes"]["native_tests"])


# Five jobs check every tracked path against the same finite set of globs.
@functools.lru_cache(maxsize=512)
def github_glob(pattern: str):
    """GitHub Actions path glob: * stops at /, ** crosses it, ? is one char."""
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pattern[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif pattern[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.compile(out + r"\Z")


def workflow_filter_includes(patterns: list, path: str) -> bool:
    """paths: with ! negation; the last matching pattern decides."""
    included = False
    for pattern in patterns:
        negated = pattern.startswith("!")
        if github_glob(pattern[1:] if negated else pattern).match(path):
            included = not negated
    return included


def workflow_paths(filename: str) -> dict:
    """Extract the push/pull_request paths lists without a YAML dependency."""
    text = (ROOT / ".github/workflows" / filename).read_text()
    on_block = text.split("\non:\n", 1)[1].split("\n\n", 1)[0]
    result, event, collecting = {}, None, False
    for line in on_block.splitlines():
        if re.fullmatch(r"  [a-z_]+:.*", line):
            event, collecting = line.strip().rstrip(":"), False
        elif line == "    paths:":
            collecting = True
            result[event] = []
        elif collecting and line.startswith("      - "):
            result[event].append(line.split("- ", 1)[1].strip().strip("'\""))
        elif not line.strip().startswith("#"):
            collecting = False
    return result


class WorkflowFilterTests(unittest.TestCase):
    def test_controls_covers_lightonocr3_4b_source_dependencies(self):
        dependencies = set()
        for entry in ("tests/test_lightonocr3_4b_profile.py", "models/lightonocr3_4b_profile.py"):
            self.assertTrue((ROOT / entry).is_file(), entry)
            dependencies.update(python_closure(entry))
        fixtures = {
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / "tests/fixtures/lightonocr3-4b-source").rglob("*")
            if path.is_file()
        }
        self.assertTrue(fixtures)
        dependencies.update(fixtures)
        filters = workflow_paths("controls.yml")
        self.assertEqual(set(filters), {"push", "pull_request"})
        for event_name, patterns in filters.items():
            for dependency in sorted(dependencies):
                with self.subTest(dependency=dependency, event=event_name):
                    self.assertTrue(workflow_filter_includes(patterns, dependency))

    def test_controls_executes_lightonocr3_4b_source_preflight(self):
        workflow = (ROOT / ".github/workflows/controls.yml").read_text()
        self.assertRegex(
            workflow,
            r"(?m)^\s+run: python3? tests/test_lightonocr3_4b_profile\.py -v$",
        )

    def test_ordinary_workflows_share_one_filter_and_check_main_daily(self):
        reference = workflow_paths("build.yml")["pull_request"]
        self.assertEqual(reference[0], "**")
        for filename in ORDINARY:
            filters = workflow_paths(filename)
            with self.subTest(workflow=filename):
                self.assertEqual(set(filters), {"pull_request"})
                self.assertEqual(filters["pull_request"], reference)
                on_block = (ROOT / ".github/workflows" / filename).read_text().split("\non:\n", 1)[1].split("\n\n", 1)[0]
                self.assertRegex(on_block, r"(?m)^  schedule:\n    - cron: '\d+ \d+ \* \* \*'$")
                self.assertNotRegex(on_block, r"(?m)^  push:")
                self.assertTrue(workflow_filter_includes(reference, ".github/workflows/" + filename))

    def test_every_tracked_file_the_filter_excludes_selects_nothing(self):
        patterns = workflow_paths("build.yml")["pull_request"]
        tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], check=True, capture_output=True).stdout.decode().split("\0")
        samples = [p for p in tracked if p] + [
            "docs/new.json", "tests/results/new/snapshot/src/x.cpp", "tests/results/migan/new.json",
            "docs/inpaint-new-contract.json", ".github/workflows/new.yml",
        ]
        excluded = 0
        for path in samples:
            if workflow_filter_includes(patterns, path):
                continue
            excluded += 1
            for event_name in ("pull_request", "push"):
                report = ci.selection([path], event_name=event_name)
                if report["full"] or any(report["lanes"].values()):
                    self.fail(f"{path} is filtered out of the ordinary workflows but selects {report['reason']}")
        self.assertGreater(excluded, 100)

    def test_filter_keeps_code_and_consumed_receipts(self):
        patterns = workflow_paths("build.yml")["pull_request"]
        for path in ("src/glm_ocr.cpp", "CMakeLists.txt", "ggml", "tools/new_tool.py", "docs/inpaint-publication-v1.json",
                     "docs/teleocr-publication-v1.json", "tests/results/migan/original-reference.json",
                     "tests/results/ultrabert/source-audit.json", "tests/results/x/src/y.cpp", ".github/workflows/rust-crates.yml",
                     "tests/test_inpaint_new.py", "tests/test_marker_new.py", "tests/test_new.cpp", "tools/diacritics/CMakeLists.txt"):
            with self.subTest(path=path):
                self.assertTrue(workflow_filter_includes(patterns, path))
        for path in ("README.md", "docs/a/b.md", "docs/inpainting-cli.md", "docs/migan-reference.md", "PLAN.md", "docs/x.json", "tests/results/x/RUN.txt", ".github/workflows/ocr-quality.yml", "tools/ci-heavy/x.py", "tools/kaggle/k/run.sh", "models/convert-x-to-gguf.py",
                     "tests/test_new_reference.py", "tools/diacritics/train/hebrew.py"):
            with self.subTest(path=path):
                self.assertFalse(workflow_filter_includes(patterns, path))


class LeanPullRequestWorkflowTests(unittest.TestCase):
    def test_ordinary_workflows_honour_only_the_full_label(self):
        self.assertEqual(ci.FULL_LABEL, "ci:full")
        for filename in ORDINARY:
            workflow = (ROOT / ".github/workflows" / filename).read_text()
            with self.subTest(workflow=filename):
                self.assertIn("    types: [opened, synchronize, reopened, ready_for_review, labeled]\n", workflow)
                # A job carries the label filter itself or skips with the one it needs.
                jobs = workflow_jobs(filename)
                selecting = {next(iter(jobs))} if filename in SINGLE else set(FANOUT[filename][0])
                if filename in SINGLE:
                    self.assertEqual(len(jobs), 1)
                for job, (head, _) in jobs.items():
                    if job in selecting:
                        self.assertIn(f"    if: github.event.pull_request.draft != true && {LABEL_ONLY_FULL}\n", head, job)
                        self.assertNotIn("    needs:", head, f"{job} selects for itself and must not wait")
                    else:
                        self.assertRegex(head, r"(?m)^    needs: (linux$|\[linux, )", f"{job} must depend on the selector")

    def test_checks_that_need_numpy_run_with_the_python_that_has_it(self) -> None:
        # The build keeps the runner's own python3, which has no packages.
        steps = workflow_jobs("build.yml")["linux"][1]
        for script in ("test_unlimited_ocr2_quant_policy.py", "test_ocr_review_binding.py"):
            own = [step for step in steps if script in step]
            self.assertEqual(len(own), 1, script)
            self.assertIn(f'"$PYTHON" tests/{script}', own[0])
            self.assertIn("steps.numpy-python.outputs.python-path", own[0])

    def test_jobs_and_steps_run_unless_the_selector_says_false(self):
        # Nothing sums the jobs up at the end, because such a job waits for a
        # machine once more. So a lost output must build, and a failed selector
        # is itself the failing check: no job may hide it with always().
        self.assertEqual(set(ORDINARY), set(SINGLE) | set(FANOUT))
        for filename, (_, waiting) in FANOUT.items():
            workflow = (ROOT / ".github/workflows" / filename).read_text()
            jobs = workflow_jobs(filename)
            with self.subTest(workflow=filename):
                self.assertNotIn("continue-on-error", workflow)
                self.assertEqual(set(jobs), set(FANOUT[filename][0]) | set(waiting))
                for job, lane in waiting.items():
                    self.assertIn(f"    if: \"${{{{ (needs.linux.outputs.{lane} != 'false')"
                                  " && github.event.pull_request.draft != true }}\"\n", jobs[job][0])
                # A job that waits can only read what the first one passes on.
                passed = set(re.findall(r"(?m)^      (\w+): \$\{\{ steps\.select\.outputs\.(\w+) \}\}$", jobs["linux"][0]))
                read = set(re.findall(r"needs\.linux\.outputs\.(\w+)", workflow))
                self.assertEqual(passed, {(lane, lane) for lane in read})
                self.assertLessEqual(read, set(ci.LANES))
                # Every comparison, also those of steps, treats a lost output as selected.
                used = re.findall(r"(?:needs\.linux|steps\.select)\.outputs\.\w+ ([!=]= '\w+')", workflow)
                used += re.findall(r"\benv\.\w+ ([!=]= '\w+')", workflow)
                self.assertGreater(len(used), len(waiting))
                self.assertLessEqual(set(used), {"!= 'false'", "== 'false'"})

    def test_self_selecting_jobs_do_nothing_expensive_unselected(self):
        # They start without knowing whether they are needed. After the selection
        # every step asks for the lane, except the static checks of the Linux job.
        static = {"Pinned-head merge polling controls (model-free)", "Kaggle submission metadata controls (model-free)",
                  "Test mains route through clean_exit", "Workflow toolchains are version-pinned", "Pin guard self-test",
                  "GPU recipe process deadline controls (model-free)", "pub.dev release preflight contracts (model-free)",
                  "Unlimited-OCR-2 quantizer policy equals its measured recipe (model-free)",
                  "OCR review client copying and older-library fallback", "id: numpy-python"}
        for filename, (selecting, waiting) in FANOUT.items():
            jobs = workflow_jobs(filename)
            anchors = {re.match(r"&([\w-]+)\n", step).group(1): step for _, steps in jobs.values()
                       for step in steps if step.startswith("&")}
            variable = {"build.yml": "NATIVE", "inpaint-cli.yml": "INPAINT"}[filename]
            for job, (head, steps) in jobs.items():
                if job in waiting:
                    if any(step.startswith("*") for step in steps):
                        self.assertIn(f"      {variable}: ${{{{ needs.linux.outputs.{waiting[job]} }}}}\n", head)
                        self.assertIn("      NATIVE" + ("_TESTS" if variable == "NATIVE" else "") + ": ${{ needs.linux.outputs.", head)
                    continue
                steps = [anchors[step[1:].split("\n", 1)[0].strip()] if step.startswith("*") else step for step in steps]
                select = next(i for i, step in enumerate(steps) if "uses: ./.github/actions/ci-select" in step)
                self.assertIn("name: Selected lanes\n", steps[select + 1])
                self.assertIn(f"          SELECTED_{variable}: ${{{{ steps.select.outputs.{selecting[job]} }}}}\n", steps[select + 1])
                self.assertIn(f'echo "{variable}=$SELECTED_{variable}" >> "$GITHUB_ENV"', steps[select + 1])
                for step in steps[select + 2:]:
                    first = step.splitlines()[1].strip() if step.startswith("&") else step.splitlines()[0]
                    with self.subTest(workflow=filename, job=job, step=first):
                        if first.removeprefix("name: ") in static:
                            self.assertEqual((filename, job), ("build.yml", "linux"))
                            continue
                        conditions = re.findall(r"(?m)^        if: (.*)$", step)
                        self.assertEqual(len(conditions), 1)
                        if "model_smoke" in conditions[0]:
                            self.assertIn("github.event_name == 'workflow_dispatch'", conditions[0])
                        else:
                            self.assertIn(f"env.{variable} != 'false'", conditions[0])

    def test_android_builds_and_uploads_every_abi_the_bundle_places(self):
        # One job for all processors: a failed one must fail it, and the bundle and
        # the release scripts keep finding one artifact for each.
        jobs = workflow_jobs("build.yml")
        head, steps = jobs["build-android"]
        abis = re.search(r"(?m)^      ABIS: (.+)$", head).group(1).split()
        uploads = [step for step in steps if "uses: actions/upload-artifact" in step]
        self.assertEqual([re.findall(r"(?m)^          (?:name|path): (\S+)$", step) for step in uploads],
                         [[f"android-{abi}", f"android-package/{abi}/"] for abi in abis])
        self.assertIn(f"for abi in {' '.join(abis)}; do", "".join(jobs["bundle-flutter"][1]))
        build = next(step for step in steps if step.startswith("name: Build\n"))
        self.assertIn('|| failed="$failed $abi"', build)
        self.assertRegex(build, r'if \[ -n "\$failed" \]; then .*exit 1; fi')

    def test_single_job_keeps_the_checkout_it_selected(self):
        for filename, (lane, _) in SINGLE.items():
            text = (ROOT / ".github/workflows" / filename).read_text()
            with self.subTest(filename=filename):
                self.assertEqual(text.count("uses: actions/checkout@"), 1)
                recursive = "" if lane == "rust" else " --recursive"
                expected = "git submodule update --init" + recursive + " --depth 1"
                self.assertIn(expected, text)
                self.assertLess(text.index("uses: ./.github/actions/ci-select"), text.index(expected))

    def test_single_job_builds_unless_its_selector_says_false(self):
        # The job cannot be skipped apart from drafts and labels, so its result
        # is that of the workflow. After the selection, every step has to run
        # unless the lane is exactly 'false': a lost output must build.
        for filename, (lane, name) in SINGLE.items():
            workflow = (ROOT / ".github/workflows" / filename).read_text()
            job, steps = workflow.split("\njobs:\n", 1)[1].split("\n    steps:\n", 1)
            with self.subTest(workflow=filename):
                self.assertIn(f"\n    name: {name}\n", job)
                self.assertNotIn("continue-on-error", workflow)
                self.assertIn(lane, ci.LANES)
                self.assertEqual(ci.WORKFLOW_LANES[".github/workflows/" + filename], (lane,))
                steps = re.split(r"(?m)^      - ", steps)[1:]
                select = next(i for i, step in enumerate(steps) if "uses: ./.github/actions/ci-select" in step)
                self.assertIn("run: python3 tests/test_ci_selection.py -v", steps[select - 1])
                for step in steps[:select + 1]:
                    self.assertNotRegex(step, r"(?m)^        if:")
                self.assertGreater(len(steps), select + 3)
                for step in steps[select + 1:]:
                    conditions = re.findall(r"(?m)^        if: (.*)$", step)
                    self.assertEqual(conditions, [f"steps.select.outputs.{lane} != 'false'"], step.splitlines()[0])

    def test_rust_job_checks_the_arm64_signatures(self):
        workflow = (ROOT / ".github/workflows/rust-crates.yml").read_text()
        self.assertIn("          targets: aarch64-unknown-linux-gnu\n", workflow)
        self.assertIn("cargo check --workspace --target aarch64-unknown-linux-gnu\n", workflow)

    def test_label_condition_and_group_evaluate_as_intended(self):
        def evaluate(expression, action, label):
            expression = expression.replace("github.event.action", repr(action)).replace("github.event.label.name", repr(label))
            return eval(expression.replace("&&", " and ").replace("||", " or "), {"__builtins__": {}})
        own_group = "github.event.action == 'labeled' && github.event.label.name != 'ci:full'"
        self.assertIn(own_group, LABEL_GROUP_SUFFIX)
        for action, label, runs in (("opened", None, True), ("synchronize", None, True), (None, None, True),
                                    ("labeled", "ci:full", True), ("labeled", "documentation", False)):
            with self.subTest(action=action, label=label):
                self.assertEqual(evaluate(LABEL_ONLY_FULL, action, label), runs)
                self.assertEqual(evaluate(own_group, action, label), not runs)

    def test_model_workflows_leave_shared_build_inputs_to_main(self):
        offenders = {}
        for workflow in sorted((ROOT / ".github/workflows").glob("*.yml")):
            if workflow.name in ORDINARY or "\non:\n" not in workflow.read_text():
                continue
            broad = sorted(set(workflow_paths(workflow.name).get("pull_request", [])) & SHARED_BUILD_GLOBS)
            if broad:
                offenders[workflow.name] = broad
        self.assertEqual(offenders, {}, "list shared build inputs under push: only")

    def test_pr_path_filters_are_covered_by_main_push(self):
        # A pattern a PR runs on must also run the workflow on main, so a check
        # kept off pull requests still runs after the merge.
        checked = 0
        for workflow in sorted((ROOT / ".github/workflows").glob("*.yml")):
            if "\non:\n" not in workflow.read_text():
                continue
            filters = workflow_paths(workflow.name)
            if "pull_request" in filters and "push" in filters:
                checked += 1
                with self.subTest(workflow=workflow.name):
                    self.assertEqual([p for p in filters["pull_request"] if p not in filters["push"]], [])
        self.assertGreater(checked, 15)


class WorkflowInvariantTests(unittest.TestCase):
    def test_targeted_desktop_build_covers_all_installed_binaries(self):
        # The later cmake --install step still installs every root target.
        # Omitting e.g. crispembed-server makes the filtered build fail late.
        cmake = (ROOT / "CMakeLists.txt").read_text()
        installed = set(re.findall(r"install\(TARGETS\s+(crispembed[^\s)]+)", cmake))
        workflow = (ROOT / ".github/workflows/build.yml").read_text()
        targeted = workflow.split("name: Build delivered native targets for isolated CLI changes", 1)[1].split("\n\n", 1)[0]
        for target in installed:
            with self.subTest(target=target):
                self.assertIn(target, targeted.split())

    def test_ordinary_workflows_cancel_only_superseded_push_or_pr_runs(self):
        # Main now shares a workflow/ref group. Tags and manual dispatches
        # cannot cancel running jobs; docs-only pushes are excluded by paths.
        expected_cancel = "github.ref_type != 'tag' && (github.event_name == 'push' || github.event_name == 'pull_request')"
        for filename in ORDINARY:
            workflow = (ROOT / ".github/workflows" / filename).read_text()
            concurrency = workflow.split("\nconcurrency:\n", 1)[1].split("\njobs:", 1)[0]
            with self.subTest(workflow=filename):
                self.assertIn("  group: ${{ github.workflow }}-${{ github.ref }}" + LABEL_GROUP_SUFFIX, concurrency.splitlines())
                cancel = next(line.removeprefix("  cancel-in-progress: ") for line in concurrency.splitlines()
                              if line.startswith("  cancel-in-progress: "))
                self.assertEqual(cancel, "${{ " + expected_cancel + " }}")
                # Evaluate only the pinned, simple boolean expression above.
                # Exercise the actual workflow condition over all event/ref pairs.
                for event in ("push", "pull_request", "workflow_dispatch", "schedule", "release"):
                    for ref_type in ("branch", "tag"):
                        expression = cancel[3:-3].replace("github.event_name", repr(event)).replace("github.ref_type", repr(ref_type))
                        expression = expression.replace("&&", "and").replace("||", "or")
                        with self.subTest(event=event, ref_type=ref_type):
                            self.assertEqual(eval(expression, {"__builtins__": {}}),
                                             ref_type != "tag" and event in ("push", "pull_request"))
                self.assertNotIn("paths-ignore:", workflow)

    def test_docs_only_changes_are_filtered_before_concurrency(self):
        # The final Markdown exclusion must beat earlier contract re-inclusions.
        docs = ("README.md", "PLAN.md", "docs/inpaint-new-contract.md", "docs/migan-new-contract.md",
                "docs/teleocr-new-contract.md", "tests/results/migan/new.md", "nested/README.md")
        for filename in ORDINARY:
            patterns = workflow_paths(filename)["pull_request"]
            with self.subTest(workflow=filename):
                self.assertEqual(patterns[-1], "!**.md")
                self.assertFalse(any(workflow_filter_includes(patterns, path) for path in docs))
                # A docs+code change must still start the workflow.
                self.assertTrue(any(workflow_filter_includes(patterns, path) for path in (*docs, "src/glm_ocr.cpp")))
                self.assertTrue(workflow_filter_includes(patterns, "docs/inpaint-new-contract.json"))

    def test_cli_only_targets_are_not_mobile_or_wasm_library_dependencies(self):
        # This protects the small routing exception from future CMake rewiring.
        # A source moved into a shared library needs a routing-map update even
        # though the CMake edit itself already takes the full fallback.
        cmake = (ROOT / "CMakeLists.txt").read_text()
        graph = {}
        for target, dependencies in re.findall(r"target_link_libraries\(\s*([^\s)]+)\s+([^)]*)\)", cmake):
            graph.setdefault(target, set()).update(dependencies.split())
        cli_targets = {"crispembed-inpaint", "crispembed-inpaint-temporal", "crispembed-migan", "crispembed-latent-inpaint", "crispembed-inpaint-graph", "crispembed-inpaint-weights"}
        for target in ("crispembed", "crispembed-shared", "crispembed-wasm", "crispembed-embed-wasm"):
            seen, queue = set(), [target]
            while queue:
                child = queue.pop()
                if child not in seen:
                    seen.add(child)
                    queue.extend(graph.get(child, ()))
            with self.subTest(target=target):
                self.assertFalse(seen & cli_targets, "update CLI-only dependency routing")
        library_sources = cmake.split("# CLI binaries (skip on iOS", 1)[0]
        self.assertNotRegex(library_sources, r"src/(?:inpaint|migan|latent_inpaint)[^\s)]*\.(?:cpp|c)")

    def test_portable_cpu_guard_sees_multiconfig_compiler_flags(self):
        spec = importlib.util.spec_from_file_location("cpu_baseline", ROOT / "scripts/check-cpu-baseline.py")
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory)
            (build / "CMakeFiles").mkdir()
            (build / "build.ninja").write_text("include CMakeFiles/impl-Release.ninja\n")
            flags = build / "CMakeFiles/impl-Release.ninja"
            flags.write_text("FLAGS = /O2 /arch:AVX512\n")
            hits = baseline.scan_generated_flags(build, baseline.BANNED_FLAGS_X86)
            self.assertEqual(hits, ["CMakeFiles/impl-Release.ninja: /arch:AVX512"])
            flags.write_text("FLAGS = /O2 /arch:AVX2\n")
            self.assertEqual(baseline.scan_generated_flags(build, baseline.BANNED_FLAGS_X86), [])

    def cpu_baseline(self):
        spec = importlib.util.spec_from_file_location("cpu_baseline", ROOT / "scripts/check-cpu-baseline.py")
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
        return baseline

    def test_portable_cpu_guard_excepts_only_the_two_run_time_files(self):
        baseline = self.cpu_baseline()
        vnni512 = "ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/arch/x86/repack-avx512vnni.cpp.o"
        vnni = "ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/arch/x86/repack-avxvnni.cpp.o"
        other = "ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/arch/x86/repack.cpp.o"

        def ninja(obj, flags):
            return f"build {obj}: CXX_COMPILER x.cpp\n  DEFINES = -DA\n  FLAGS = -O3 {flags}\n\n"

        def make(obj, flags):
            return f"CXX_FLAGS = -O3 -mavx2\n\n# Custom options: {obj}_OPTIONS = {flags.replace(' ', ';')}\n"

        for name, write in (("build.ninja", ninja), ("flags.make", make)):
            cases = [
                (write(vnni512, "-mavx512f -mavx512bw -mavx512vnni") + write(vnni, "-mavxvnni"), [], 2),
                (write(other, "-mavx512f"), ["-mavx512"], 0),
                (write(vnni, "-mavx512f"), ["-mavx512"], 0),
                (write(vnni512, "-mavx512f -mavx512bf16"), ["-mavx512"], 1),
                (write(vnni512, "-mavx512f -march=native"), ["-march=native"], 1),
                (write(vnni512, "-mavx512f") + write(other, "-mavxvnni"), ["-mavxvnni"], 1),
                ("CXX_FLAGS = -O3 -mavx512f\n" + write(vnni512, "-mavx512f"), ["-mavx512"], 1),
                (write(vnni512 + "bj", "/arch:AVX512"), ["/arch:AVX512"], 0),
            ]
            for text, tokens, count in cases:
                with self.subTest(file=name, text=text), tempfile.TemporaryDirectory() as directory:
                    (Path(directory) / name).write_text(text)
                    guarded = set()
                    banned = baseline.BANNED_FLAGS_ANY_ARCH + baseline.BANNED_FLAGS_X86
                    hits = baseline.scan_generated_flags(Path(directory), banned, guarded)
                    self.assertEqual(hits, [f"{name}: {token}" for token in tokens])
                    self.assertEqual(len(guarded), count)

    def test_portable_cpu_guard_reads_the_symbols_of_the_run_time_files(self):
        baseline = self.cpu_baseline()
        good = "\n".join((
            "  [ 1] .text             PROGBITS        0000000000000000 000040 000000 00  AX  0   0  1",
            "   Num:    Value          Size Type    Bind   Vis      Ndx Name",
            "     1: 0000000000000000     0 FILE    LOCAL  DEFAULT  ABS repack-avx512vnni.cpp",
            "     2: 0000000000000000    64 FUNC    LOCAL  DEFAULT    1 helper",
            "     3: 0000000000000000     0 NOTYPE  GLOBAL DEFAULT  UND ggml_abort",
            "     4: 0000000000000000    64 FUNC    GLOBAL DEFAULT    1 ggml_gemv_avx512vnni",
        ))
        self.assertEqual(baseline.object_faults(good, "_avx512vnni"), [])
        self.assertEqual(len(baseline.object_faults(good, "_avxvnni")), 1)
        self.assertEqual(len(baseline.object_faults("", "_avx512vnni")), 1)
        for line in (
            "     5: 0000000000000000    64 FUNC    WEAK   DEFAULT    1 _ZSt3maxIiERKT_S2_S2_",
            "     5: 0000000000000000    64 FUNC    WEAK   DEFAULT    1 inline_avx512vnni",
            "     5: 0000000000000000     8 OBJECT  UNIQUE DEFAULT    1 table_avx512vnni",
            "     5: 0000000000000000    64 FUNC    GLOBAL DEFAULT    1 ggml_gemv",
            "  [ 7] .init_array       INIT_ARRAY      0000000000000000 000040 000008 08  WA  0   0  8",
        ):
            with self.subTest(line=line):
                self.assertEqual(len(baseline.object_faults(good + "\n" + line, "_avx512vnni")), 1)

    def test_shipped_linux_builds_check_the_run_time_files_after_building(self):
        # Without --built, nobody would notice AVX-512 code in the ordinary code.
        for workflow, count in (("build.yml", 1), ("release.yml", 3), ("python-wheels.yml", 1)):
            text = (ROOT / ".github/workflows" / workflow).read_text(encoding="utf-8")
            with self.subTest(workflow=workflow):
                self.assertEqual(text.count("scripts/check-cpu-baseline.py build --built"), count)


if __name__ == "__main__":
    unittest.main()

