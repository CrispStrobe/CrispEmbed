# PP-DocLayoutV4 source weights: verified inventory and archive plan

**Status (2026-12-19):** pinned source **header** validated, model-free archive
roundtrip controls passed. Full checkpoint download/conversion has not been run
locally. There is no native layout inference graph, runtime model alias, release,
or claim of decoded quality or throughput in this lane.

## Exact source

- Official Apache-2.0 Hugging Face repository: [PaddlePaddle/PP-DocLayoutV4_safetensors, exact revision](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors/tree/129c3f7aa406953441d56d443ac6883733d69f24).
- `model.safetensors`: 137,713,624 bytes; upstream checkpoint SHA-256 `93a2f6c7a0bdfe5c1d362d8494f042529fe62418967adeaa9126450a48cc38ee`.
- Safetensors prefix+header: exact 121,896 bytes, SHA-256 `89fbae046790856fcfaa32a23fd3e9892a8d08d5fa98fdf458fd4022ea22dac1`.
- `config.json`: SHA-256 `e127db48760be55219b4873cd0e01e2284f4a6539193967b50dbf81014cf0aae`.
- `preprocessor_config.json`: SHA-256 `48755e11ce7ce77d0a9438cc85d1f2350ec3d37d2fbacff82f38e0150d747f29`.

The initial audit requested just bytes `0-121895` using HTTP Range and
received HTTP 206 with `Content-Range: bytes 0-121895/137713624`. It separately
retrieved both small configuration files. No whole model was needed to identify
the inventory. The [checked-in tensor ledger](../models/pp-doclayout-v4-source-inventory.json)
reconstructs the exact upstream header hash byte for byte, and gives every name,
source dtype/shape/offsets and archive shape/role. There are no unexplained gaps,
overlaps, or duplicate names. The payload itself is not verified by a header audit.

| Source dtype / rank | Tensor count | Payload bytes |
| --- | ---: | ---: |
| F32 / 1 | 649 | 699,104 |
| F32 / 2 | 114 | 35,096,576 |
| F32 / 4 | 126 | 101,795,712 |
| I64 / scalar | 42 | 336 |
| Total | 931 | 137,591,728 |

Every F32 tensor remains F32, same name and byte order, without transposition,
folding or quantization. GGUF expresses tensor dimensions in reversed order
relative to the contiguous row-major source; the Python GGUF reader recovers the
source array shape. The scalar I64 batch-normalization counters are archived as
one-element arrays (same 8 bytes) solely for provenance; they are not inference
weights. Keeping those counters and all running statistics avoids irreversible
choices before the folded/native implementation is qualified.

## Run and evidence

```sh
python -m pip install 'gguf==0.17.1' 'numpy==2.2.6'
python tests/test_pp_doclayout_v4_converter.py -v
# Optional: given the exact prefix + JSON range from upstream (121896 bytes):
python models/convert-pp-doclayout-v4-to-gguf.py --header-only safetensors-header.bin
# Full verified source snapshot on hosted CPU only:
python models/convert-pp-doclayout-v4-to-gguf.py --source-dir snapshot \
  --output-dir pp-doclayout-v4-archive
```

The full converter checks all three pinned input hashes and the exact model
size **before** writing, rejects malformed/duplicate/reordered tensor contracts
and non-finite F32 payloads, and validates every resulting tensor's name, dtype,
shape and SHA-256 on readback. The receipt includes per-tensor equal source and
GGUF payload hashes. It publishes only a completed archive+receipt directory and
refuses an existing output. A synthetic fixture separately proves payload
roundtrip and failure cases. The archive uses architecture `pp_doclayout_v4_source`
and marks `native_inference_supported=false`; it is intentionally distinct from
any loadable runtime layout architecture. Do not register it or publish it as an
inference model. The [hosted CPU workflow](../.github/workflows/pp-doclayout-v4-weights.yml)
provides model-free PR controls and an opt-in whole-checkpoint archive validation.

## Native graph qualification still required

The exact configuration is HGNetV2 with outputs at stages 2/3/4 (512/1024/2048
channels, feature strides 8/16/32), a 256-wide hybrid encoder, six transformer
decoder layers (eight heads, four sampling points), 300 queries, 25 classes,
10-coordinate geometry, deform head and S2R/global-pointer reading-order heads.
The weight inventory contains all those components independently; this is not the
existing layout-heron ONNX architecture.

1. Capture the official pinned implementation's preprocessor and stage activations
   on hosted CPU for a representative page, including HGNetV2 stages 2/3/4,
   encoder projections/feature fusion, decoder intermediate states, deform
   geometry, logits and both reading-order matrices. Preserve raw reference
   artifacts, exact input hashes and dependency pins.
2. Implement native F32 HGNetV2 preprocessing/stem/stages, with separately tested
   normalization-folded weight mappings; compare each earliest differing stage
   by max absolute error and relative error, not merely cosine.
3. Implement hybrid encoder, six-layer decoder with multiscale deformable attention,
   polygon deform head, global pointer and S2R stages against those intermediate
   reference outputs. Do not simply run the older RT-DETR layout engine.
4. Gate real-page final region geometry, classes, confidence and reading order
   against the pinned processor, then integrate the native output through batch
   OCR routing and a layout benchmark. Only after these tests introduce a runtime
   alias, artifact release, hardware throughput or quantization claims.
