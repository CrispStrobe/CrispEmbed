# v0.17.21 installed consumers and standalone Arabic mobile SDKs

This bounded qualification uses immutable released bytes, not a rebuilt runtime.
The frozen [asset and app-pin manifest](../../../tests/fixtures/release-mobile/v0.17.21.json)
binds release source `e93b58b89dfcf1919097360812c3e40a42b5fe81`, all 16 asset
IDs/digests/sizes, and actual CrispSorter source
`169de567573d50ff4c2e1ad7cdbba57ce3a07dd6`. That app already pins v0.17.21;
this work does not change application pins or publish a release.

The seven core asset/producer readbacks passed in release run
[45378347273](https://github.com/CrispStrobe/CrispEmbed/actions/runs/45378347273),
job 138504656177. They are retained, not repeated just to obtain a new timestamp.
The remaining nine GPU/WASM/JavaScript payloads are read back by exact hash and
size. Three desktop consumers load the actual shipped libraries, run the shipped
CLI, inspect registry metadata and execute the immutable PCS mixed default
through the public C API under the unchanged 67-token/6-line reference. Every
post/pre/segmentation/casing decision and decoded line must agree exactly.

Standalone Arabic SDKs use `tools/arabic_morph` without ggml or downloaded data:

- iOS 15+ static arm64 device and arm64 Simulator slices form an XCFramework.
  The existing complete synthetic ABI3 contract and a separately linked C
  consumer of the extracted SDK must execute in an iOS Simulator.
- Android API24+ arm64-v8a and x86_64 libraries use static libc++. The existing
  complete synthetic contract and an extracted-SDK C consumer execute on an
  API30 x86_64 emulator. arm64 is cross-compiled, not device-executed.
- Headers and code notices accompany both SDKs; no CC BY database or model is
  bundled. Application model/data licensing and distribution remain separate.

All builds, archive/model transfers and runtime calls occur on hosted CI.
Report-only artifacts are kept separate from SDK archives. Physical devices,
consumer app UI, CUDA execution and WASM browser execution are not claimed.
Results are pending the focused workflow's actual terminal outputs.
