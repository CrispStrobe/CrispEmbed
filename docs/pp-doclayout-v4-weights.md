# PP-DocLayoutV4 source weights and F32 runtime model

The complete checkpoint was converted and replayed on two public fixtures.
The source archive retains all tensors for auditing. Use the separate
[loadable F32 model](#runtime-conversion) for native inference.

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
# Full verified source snapshot:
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

## Runtime conversion

Use the same pinned dependencies and snapshot in a new output directory.

```sh
python models/convert-pp-doclayout-v4-to-gguf.py --source-dir snapshot \
  --runtime --output-dir layout-f32
```

The runtime architecture is `pp_doclayout_v4`. Its 889 F32 tensors retain
the original payloads. Keys `v4.0` through `v4.888` fit ggml's tensor-name
limit and map to the ordered `pp_doclayout_v4.names` array. The runtime
omits the 42 I64 batch-normalization training counters. The loader checks the
entire 137,692,864-byte `pp-doclayout-v4-f32.gguf` before parsing those bytes.
The verified SHA-256 is
`b71687e9f7a8581855e06a306c2748cf310f7e8a0e6ef8e77087c96c139ac841`.

See the [stage comparisons](../tests/results/pp-doclayout-v4/README.md)
and [native document example](paddle-document.md) for reproduction.
