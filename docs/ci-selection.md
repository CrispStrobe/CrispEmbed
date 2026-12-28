# Change-aware ordinary CI

The ordinary Build, OCR WASM, embedding WASM, Rust crates and inpainting CLI
workflows share [`tools/ci_selection.py`](../tools/ci_selection.py). Every PR to
`main` selects first. Only selected builds run or fetch their native dependencies.
`main` itself runs every lane once a day, shortly after 2:00 UTC, and not after each
merge: the merge was checked as a PR, and all repositories of the account share the
same few machines. Start a workflow by hand, or label the PR `ci:full`, if a merge must
not wait for that. Below, "pushed to `main`" tells what the selector would choose for
such a push (`classify --event push`); the daily run includes all of it.

Each job that needs another one waits for a machine again, often an hour, so
there are as few in a row as possible:

- The two WASM workflows and Rust crates have one lane each: one job selects,
  builds and reports.
- In Build, the Linux and the Windows job start at once and select for themselves.
  If Windows is not needed, its job ends after half a minute. The static checks are
  the first steps of the Linux job. macOS, mobile and sibling builds follow Linux,
  so they do not take the scarce machines while Linux fails.
- In inpainting, the Linux job selects for itself and the other systems follow if
  they are needed.
- One job builds the Android library for all three processors; each takes a minute.
- In OCR regression, one job runs the driver checks, the preflight of the model files
  and the mmproj round trips.

No last job sums up the others. Instead, jobs and steps run unless the selector says
exactly `false`: a lost output builds. The jobs of a workflow share their steps
through YAML anchors: change a step where it is defined (`&name`), and every job that
reuses it (`*name`) follows. The ARM64
signature check of the Rust wrapper is a type check for that target in the same
job; it needs no ARM machine.

This routing does not change the source-pinned model qualification, evidence,
publication, release or preservation workflows. Their existing triggers and
acceptance rules remain in those workflows.

## What runs

A shared workflow-level `paths:` filter (identical in all five workflows) starts no run at all for pure documentation/evidence changes:
Markdown, `docs/**`, `tests/results/**`, other workflow files, `tools/ci-heavy/**`,
`tools/kaggle/**`, `tools/colab/**` and `models/**`, with the receipts,
contracts, converters and harness copies the lanes consume re-included. A
guard test checks every tracked file that the filter drops selects no lane.

| Changes | Selected expensive work |
| --- | --- |
| Markdown, evidence receipts, other workflows, heavy/Kaggle/converter tooling | No run |
| Other Python tooling and tests not run by these lanes | Selector checks only |
| Reviewed inpaint Python helpers, controls or JSON contracts | Python contracts on Linux and Windows (macOS too on `main` and dispatch); no submodules, CMake or native build |
| `src/inpaint*`, `src/migan.*`, `src/latent_inpaint*`, inpaint CLI source | Linux desktop build plus inpaint native/CLI contracts (Linux and Windows on PRs, plus macOS on `main` and dispatch); no mobile, sibling, WASM or Rust package builds |
| Inpaint native/CLI tests or the synthetic video harness | Inpaint native/CLI contracts (Linux and Windows on PRs, plus macOS on `main` and dispatch) |
| UltraBERT API-log/Kaggle-harness Python run after the Linux build | Linux desktop build and model-free suite |
| Other compiled sources on a PR (`src/` outside core, `examples/`, C/C++ under `tests/`/`tools/`) | Linux desktop build, model-free suite and the Windows MSVC leg; macOS when the file carries Apple/Metal compile-time markers |
| The same compiled sources pushed to `main` | All ordinary lanes |
| C/C++ files inside evidence/Kaggle folders (vendored into the crate only) | Rust crates |
| OCR WASM wrapper, build script, size report or browser tests | OCR WASM build, Node tests and real browser smoke |
| Embedding WASM wrapper or build script | Embedding WASM build |
| Rust crates, workspace manifests or vendoring script | ARM64 C ABI type check, Rust source build and independently verified packaged crate |
| `scripts/check-cpu-baseline.py` | All three desktop legs |
| `src/core/` on a PR | Linux build, model-free suite, MSVC and sibling CrispASR; macOS for Apple/Metal-marked files; inpaint Python contracts for the core files they pin |
| Root CMake or `cmake/` on a PR whose changed lines name no platform/backend | Linux build, model-free suite, MSVC, sibling CrispASR and the Rust crate |
| Root CMake or `cmake/` on a PR whose changed lines name a platform/backend (Metal, Vulkan, CUDA, BLAS, Apple, iOS, Android, Emscripten, WASM, `GGML_*`, shared-library options) | All ordinary lanes |
| `src/crispembed.cpp` on a PR | Linux build, model-free suite, MSVC and the Rust crate |
| `python/**` on a PR | Linux build and model-free suite (installed wheel, Marker lifecycle) |
| `flutter/**` on a PR | All three desktops, Android, iOS and the Flutter bundle |
| Selector implementation/tests or `build.yml` on a PR | Linux build, model-free suite and MSVC |
| Root CMake, `cmake/`, `src/core/` and the C ABI pushed to `main`; `ggml` gitlink or its contents, `.gitmodules`, version, license, public C header (`src/crispembed.h`) on any event | All ordinary lanes |
| Selector or compiler-cache implementation pushed to `main`; compiler cache on a PR | All ordinary lanes |
| A PR labelled `ci:full` | All ordinary lanes |
| An ordinary workflow itself (other than `build.yml` on a PR) | All of that workflow's jobs |
| An unknown path or incomplete change detection | All ordinary lanes |
| Manual dispatch | All lanes of the dispatched workflow |

The rules form a union: a change to an inpaint source and an OCR WASM wrapper
runs both relevant groups. An unfamiliar source, fixture, script, Flutter or
Python-package file still gets full validation until its dependencies are
reviewed. `docs/**`, receipts and Python tooling are skipped only after the
consumed exceptions are matched: `docs/inpaint-publication-v1.json`,
`docs/teleocr-publication-v1.json`, the latent/MI-GAN contracts,
`tests/results/migan/original-reference.json` and the UltraBERT receipts read
by `tests/test_ultrabert_api_log.py` select their lanes. The dependency-closure
test recomputes what each Python entry point of these lanes imports or names
and fails when a new dependency would be skipped.

PRs are routed for speed, `main` for completeness: a compiled source on a PR
gets Linux, the model-free suite and MSVC (the recurring cross-platform break),
while the daily run of `main` has every lane, so mobile, sibling,
WASM, Rust package and macOS proof exists before the next tag. Every PR-only
rule lives in `pr_tier_lanes()`; a guard test checks, for every tracked file,
that the PR lanes are a subset of the lanes a push to `main` selects.

To get the full matrix on a PR, add the `ci:full` label. The ordinary workflows
also trigger on `labeled`: adding `ci:full` reruns them at once with every lane
selected (the selector reads the PR's labels from the event, so later pushes
stay full until the label is removed). Any other label event gets its own
concurrency group and skips its jobs, so it can neither start builds nor
cancel the PR's real run. Dispatching the workflow on the branch also still
works.

CMake routing on a PR reads the changed lines (`git diff -U0` of
`CMakeLists.txt` and `cmake/` from the merge base). A line that names a
platform or backend keeps the full fallback; adding a source file or test
target does not. If that diff cannot be computed, the fallback is full.

The CLI-only exception follows the current CMake graph: these inpaint libraries
are linked into the CLI and their tests, not `crispembed-shared` or either WASM
library. Routing tests check that relationship so a later library integration
requires updating the map. Android now builds `crispembed-shared`, the library
it uploads, rather than host CLI and test targets. Desktop runs for isolated
CLI edits build the installed CLI/tools, shared library and backend smoke target; shared or
unknown changes retain the complete native build and model-free test suite.

The all-platform Flutter bundle is produced only when desktop, Android and iOS
libraries were all selected. A desktop-only run still uploads its desktop
bundles; it does not assemble a partial mobile bundle.

## Complete comparisons and conservative failure

PR selection uses the merge-base-to-head diff (`base...head`), including all
commits in the PR. A docs-only final commit cannot hide an earlier native edit.
Unrelated changes that landed on the base branch are excluded. Push selection
uses the event's complete `before..after` comparison, including multi-commit
pushes, rather than `HEAD^`.

The detector uses Git directly, so GitHub path-filter file limits do not discard
paths. A NUL-delimited name/status parser handles whitespace and newlines in
filenames, deleted paths and both names of renamed/copied files. The exact
commit IDs come from the event and are validated before any fetch. A bounded
fetch fills ordinary shallow-checkout gaps. Missing/unavailable objects,
unresolved merge bases, invalid events, decoding errors or failed Git commands
select every lane and print a warning; they never produce an empty selection.

Every selection appears in the run's step summary. Preview a case locally:

```sh
python3 tools/ci_selection.py classify src/inpaint_temporal.cpp docs/inpainting-cli.md
python3 tools/ci_selection.py classify tools/prepare_migan_inpaint.py
python3 tools/ci_selection.py classify CMakeLists.txt
python3 tests/test_ci_selection.py -v
```

Root `CMakeLists.txt` pushed to `main` still selects everything. On a PR it
selects the baseline, sibling and Rust crate unless its changed lines name a
platform or backend (see above); label the PR `ci:full` when a CMake change
affects a leg the PR tier does not build in a way those markers miss.

## Check names and cancellation

These result names are stable. They are suitable for required status checks
only after the workflow-level `paths:` filter is removed; with it, a docs-only
PR starts no run and a required check would never report:

- `OCR WASM result`
- `Embedding WASM result`
- `Rust crates result`

Build and inpainting have no such name. Their first job (`Static guards`, `Select
necessary CI`) fails if the selection fails, and each selected job is a check of its
own. A skipped job counts as passing, and is skipped only if the selector says
`false` or a job that it needs has failed. `tools/ci_selection.py check` can verify all
of them in an `always()` job, should branch protection need one name; that job costs
another wait. Repository branch-protection settings are a separate configuration.
GitHub documents
[job-level skips](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-jobs-with-conditions)
and [required-check behavior](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/troubleshooting-required-status-checks).

Superseded PR runs cancel because each newer PR run rechecks the cumulative
diff. The daily run and manual dispatches are never cancelled. Ordinary inpaint
and lint feature pushes no longer duplicate the validation already triggered
by their PR; the daily run checks the merged sources independently.

## Compiler cache

The shared [`compiler-cache` action](../.github/actions/compiler-cache/action.yml)
uses pinned sccache binaries and GitHub's persistent compiler-object cache for
native and Rust source builds. Cache namespaces separate operating system,
architecture, target/backend configuration and cache revision. Sccache also
keys compiler identity, inputs and compiler flags; a changed toolchain or
configuration cannot reuse an incompatible object. Its
[official CMake/MSVC guidance](https://github.com/mozilla/sccache#usage) and
[GitHub cache backend](https://github.com/mozilla/sccache/blob/main/docs/GHA.md)
describe the mechanism.

The Linux Rust and sibling builds retain their existing host-native defaults.
Their cache namespace additionally includes stable CPU vendor/family/model,
stepping and instruction flags, because the literal `-march=native` option can
mean different instructions on different runners. Frequency, processor index
and flags ordering do not change the signature. Missing or heterogeneous CPU
identities disable compiler caching for that job; they never share an
"unknown CPU" cache.

Every configure, link, test, install and package verification still runs. Build
directories and Cargo `target/` directories are not restored. In particular,
`cargo package --allow-dirty` still configures and links its unpacked vendored
sources independently; a cached in-tree library cannot replace that proof.
Rust's native build gets an explicit four-job parallelism limit.

Windows uses MSVC with Ninja Multi-Config because CMake's Visual Studio
generator ignores compiler launchers. This retains the existing `Release/`
paths. The portable-CPU guard scans all generated `.ninja` files, including
`CMakeFiles/impl-Release.ninja`, so the generator change does not bypass the
existing ISA-baseline check. A focused test plants a prohibited `/arch:AVX512`
flag in that included file and checks that the guard rejects it.

Cold-cache runtime and cache hit rates need hosted measurements. This change
does not claim a measured speedup or use cache hits to skip validation.

## Video regressions and bounded real-model evidence

The inpainting workflow runs cheap Python controls before fetching submodules.
For native changes it builds the small temporal and fake-driver targets first,
runs the temporal/CLI regressions and deterministic synthetic video harness,
and uploads the synthetic reports before starting the full production CLI
build. The remaining actual-CLI and image contracts still run on all three
platforms.

[`inpaint-video-quality.yml`](../.github/workflows/inpaint-video-quality.yml)
is a separate bounded evidence lane. Harness, harness-test, fixture or workflow
changes trigger it; ordinary runtime edits can request it by manual dispatch.
It reproduces the already reviewed MI-GAN256 F32 model, checks its SHA-256 and
compares independent and temporal processing against clean authored frames.
There are five six-frame clips at 96×64: 30 distinct inputs and 60 processed
frames across both arms, with two CPU threads, per-invocation deadlines and a
30-minute job limit. Reports, raw inputs/outputs, timings, hashes, model
replication records and failed-case logs remain downloadable as run artifacts.
Source/helper identities are recorded before setup, and model preparation
stdout/stderr are retained even if preparation fails before writing its receipt.
Numerical regressions are reported explicitly; successful synthetic transport
and contract checks do not by themselves qualify general video quality.
