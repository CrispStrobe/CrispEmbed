# v0.17.21 installed consumers and standalone Arabic mobile SDKs

**Status: the bounded published-runtime and standalone mobile-SDK gates pass.**
[The qualification receipt](qualification.json) binds all actual sources, the
retained initial failures, original report/SDK artifact identities and limits.
No runtime code, application pin, model, default, version or release was changed.

## Immutable release and actual consumer pin

The frozen [asset and app-pin manifest](../../../tools/ci-heavy/release_01721_pins.json)
binds release source `e93b58b89dfcf1919097360812c3e40a42b5fe81`, all 16 asset
IDs/digests/sizes, and actual CrispSorter source
`169de567573d50ff4c2e1ad7cdbba57ce3a07dd6`. That app already pins v0.17.21;
all eight of its locked payload identities match this release. Pin inspection
is not app UI qualification.

Seven core asset/producer readbacks passed in release run
[45378347273](https://github.com/CrispStrobe/CrispEmbed/actions/runs/45378347273),
job 138504656177, and are retained without re-execution. Actual remaining nine
GPU/WASM/JavaScript payloads match SHA-256 and size in
[47004163939](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47004163939).
Together the recorded readbacks cover all 16 release payloads.

The same run executes three actual shipped desktop CLIs and public C API
consumers using the immutable mixed-precision PCS model revision
`a685c2ead4c14a590ba657c1ea5eaa1b7da7f955`, SHA-256
`341c26b8309a398a2ed597020876abe40a98236a09baab67b314797f657c2839`.

| Actual installed platform | Post / pre / segmentation / casing | Decoded |
| --- | --- | --- |
| Ubuntu 22.04 x86_64 | 67/67 each | 6/6 exact |
| macOS 15 arm64 | 67/67 each | 6/6 exact |
| Windows 2022 x86_64 | 67/67 each | 6/6 exact |

CLI help/model listing, all 407 registry entries being available, immutable PCS
registry metadata, offline rejection of an unknown model, and the unchanged
strict corpus all pass. Windows Git expands the reference's entire LF blob to
CRLF; [the initial receipt](initial-summary.json) verifies the exact whole-file
transformation hash. Parsed expected strings and all strict gates remain intact.

## Arabic morphology SDKs

These are build inputs for an application that ships its native code inside the
signed app, not downloadable executable capsules for runtime installation.
Both SDKs package the existing public header and code notices; no CC BY database,
model or paid data is bundled or fetched. The existing complete synthetic ABI3
contract covers text/binary analysis, compact output, the default-off context
disambiguator, corruption/pinning and buffer ownership.

| SDK | Actual execution | Explicit build-only boundary |
| --- | --- | --- |
| iOS15+ static XCFramework, devicearm64 and Simulatorarm64 | iOS26.2 arm64 Simulator: full synthetic contract plus a separately linked consumer of the extracted XCFramework | Physical iOS device |
| AndroidAPI24+ jniLibs, arm64-v8a and x86_64, static libc++ | AndroidAPI30 x86_64 emulator: full synthetic contract plus a separately linked consumer of the extracted SDK | Physical devices and arm64-v8a execution |

The corrected [iOS run47006064723](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47006064723)
at `4b6c45f6b878c2fbad560e853a8021a5becb0b4d` passes. Its SDK tar is
387,238 bytes, SHA-256
`274d1926abc8694a2dd5c26484ffa80ace297f1ce7deb99cf9996f7940321fd5`.
The raw archive remains in workflow artifact15672722830.

The corrected [Android run47006637505](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47006637505)
at `59b465a03dda2bbedebe9a2a0f3af1162470a990` also passes. It adds all supplying
NDK notices needed for statically linked libc++, with individual hashes in the
report. Its SDK tar is2,972,280 bytes, SHA-256
`5b9e7ee80a48480ce6b9a962d516ba2498298706592b60e98d1820ce2b7c3c52`.
The raw archive remains in workflow artifact15672073419. Both SDK artifacts have
90-day retention; publication to a persistent distribution service is separate.

## Preserved failures and source closure

Initial iOS compilation, installation, XCFramework creation, packaging and
extracted-SDK C link succeeded. Simulator launch failed111 before execution:
the driver assumed a flat executable, while CMake produced
`test-arabic-morph.app/test-arabic-morph`. The corrected run locates and hashes
the actual executable. Original failure stderr/install hashes/package hash are
retained; the initial archive itself was not uploaded after failure. The
corrected SDK's raw bytes are retained remotely.

Initial Android execution passed, but static-libc++ legal packaging lacked the
supplying NDK notices. The changed package was rebuilt and executed once with
those notices. This does not overwrite the initial positive execution boundary.

The receipt proves that native `src`, standalone CMake/notices, complete
contract/fixtures, extracted-SDK consumer and published-runtime consumer/pins
have identical Git objects across all recorded correction sources. Only the
iOS driver branch changed for the launch repair; only the Android legal-package
branch changed for its notice repair. Successful released-model calls were not
repeated. Focused workflow selection controls pass four hosted tests; explicit
scopes and report-only updates do not repeat unrelated domains.

Physical devices, app UI, CUDA execution and WASM browser execution are not
claimed. All builds, model/archive transfers and runtime calls were hosted;
only small reports were downloaded locally. No local heavy work was performed.


The coordinator separately reports [actual CrispSorter app-module run47006062939](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47006062939),
21/21 controls at executed source
`14c4b81684cb03d329900e997c341fd66f05c190`; the
[dedicated receipt](../../../tests/results/releases/crispsorter-01721-consumer-20261203.json)
records that execution. Coordinator `e316f1a5a` recorded the receipt and did not
execute that run. That complements this lane's actual native C API and pin
checks without establishing app UI or physical-device qualification.
