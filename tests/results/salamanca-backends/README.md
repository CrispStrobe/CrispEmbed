# Salamanca runtime comparisons

The CANINE experiment uses 47 labeled Dux boundaries and five synthetic
controls. Each timed run starts a fresh process with a warmed filesystem
cache. The GGML CLI batches two pairs with compact padding. The ONNX
export takes four pairs at a fixed width of 128 and pads the final group
when needed. Each arm gets two CPU threads. The PyTorch float32 export
reference supplies the raw logits and join decisions. This is a
development panel and shares the earlier CANINE evaluation inputs.

The ByT5 experiment uses four shipped Q8_0 requests in the order short,
long, decomposed, short. It compares a fresh CLI process per request with
a native probe that keeps one loaded model. It compares decoded bytes
through all 12 requests and times both full invocation patterns.

## Results on Colab CPU

| CANINE runtime | Median elapsed | Peak RSS (median) | Model size | Joins matching PyTorch | Maximum absolute logit error |
| --- | ---: | ---: | ---: | ---: | ---: |
| GGML F32 | 21.67 s | 440 MiB | 454 MiB | 52/52 | 0.000016 |
| GGML Q8_0 | 14.02 s | 135 MiB | 121 MiB | 52/52 | 0.781 |
| ONNX Runtime F32 | 11.57 s | 707 MiB | 502 MiB | 52/52 | 0.000052 |
| ONNX Runtime INT8 | 7.01 s | 330 MiB | 219 MiB | 51/52 | 2.475 |

The Q8_0 and ONNX rows are from the same three alternating follow-up
rounds. GGML F32 is from the first experiment, where ONNX Runtime F32
took 10.80 s. Batch layouts differ between runtimes. Timings describe
these CLI workflows on this two-thread worker. Join agreement compares
with the source classifier, so it does not measure editorial accuracy.

The standalone GGML build below inherited `GGML_LLAMAFILE=OFF` and
`GGML_OPENMP=ON` from the pinned GGML repository. CrispEmbed's Linux
release sets `GGML_LLAMAFILE=ON` and defaults to `GGML_OPENMP=OFF`.
Treat the table as a comparison with that standalone build. It does
not isolate graph topology or measure release-configured throughput.
The [matched follow-up](../salamanca-cpu-profile/README.md#matched-float32-comparison-on-colab-cpu)
measured 12.55 s for release-configured GGML and 12.61 s for ONNX
Runtime at float32 with identical batch and padding shapes.

The INT8 export preserves the float classifier head but changes the
join decision for `bamberg214-34-35` at the published threshold. The
logit cosine of 0.998578 did not prevent that decision change. Keep
GGML Q8_0 for local use and consider ONNX Runtime F32 for hosted CANINE
batches where the extra memory is acceptable. Keep the INT8 export
experimental pending a stronger near-threshold evaluation.

For ByT5 Q8_0, keeping one model loaded lowered the four-window median
from 15.99 s to 14.21 s (11%). All 12 decoded outputs matched byte for
byte. Model reuse is an incremental native optimization. The experiment
did not benchmark a ByT5 ONNX export or ship a persistent CLI mode.

[Raw timing and parity receipt](colab-cpu.json)

## Reproduce the comparison

Use portable native binaries from CrispEmbed
[`5d9d4f5c`](https://github.com/CrispStrobe/CrispEmbed/commit/5d9d4f5c0ad897ccfd4951edeebb087ad6f890f7)
with `ggml` at `1954f130d2ba20a40cd026b321edb61603b67906`, on a hosted
Linux CPU worker. Place that checkout in `repo/` under the run
directory and copy the four harness sources here to that directory.
Put the pinned GGML source in `ggml/` alongside `repo/`.

Use `tools/salamanca_canine.py` from the pinned checkout. Build
`canine-native-pairs.json` with its five `PROBES`, followed by the
`boundaries` in the
[frozen Dux panel](https://github.com/CrispStrobe/CrispFolio/blob/f36cab1b3829b4c88f650dac3b949820c057da58/docs/benchmarks/dux-salamanca-development.json).
Keep each Dux row's ID, normalize both lines to NFC, and remove a
terminal `¬` from the left line. Use the `id`, `left` and `right`
keys in that order. Write UTF-8 JSON with `ensure_ascii=False` and a
trailing newline. Write the same rows to `canine-native-pairs.tsv` as
`id<TAB>left<TAB>right`. The receipt includes the input digest.

The worker used PyTorch 2.14.1+cpu, Transformers 4.57.6, ONNX 1.20.1,
ONNX Runtime 1.23.2, Hugging Face Hub 0.36.2 and `gguf` 0.19.0. Use the
published [CANINE Q8_0](https://huggingface.co/cstr/canine-salamanca-boundary-GGUF/tree/a621f799ee21871350a775666eac6e54e84235ae)
as `canine.gguf` and [ByT5
Q8_0](https://huggingface.co/cstr/byt5-salamanca-abbr-GGUF/tree/bba4a9d1986f81b1b2adc12ccd17f11bc1ac2573)
as `byt5.gguf`. Build the two standalone CLIs and the lifetime probe
against the same CPU backend from the run directory.

```bash
cmake -S ggml -B ggml-build -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF \
    -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build ggml-build --target ggml ggml-cpu -j2
flags=(-std=c++17 -O3 -Wno-unused-result -pthread -Irepo/src -Iggml/include)
libraries=(-L"$PWD/ggml-build/src" -Wl,-rpath,"$PWD/ggml-build/src" -lggml -lggml-base -lggml-cpu)
g++ "${flags[@]}" -c repo/src/core/gguf_loader.cpp -o gguf_loader.o
g++ "${flags[@]}" -c repo/src/pix2struct.cpp -o pix2struct.o
g++ "${flags[@]}" repo/examples/byt5/main.cpp pix2struct.o gguf_loader.o "${libraries[@]}" -o crispembed-byt5
g++ "${flags[@]}" byt5-lifetime.cpp pix2struct.o gguf_loader.o "${libraries[@]}" -o byt5-lifetime
g++ "${flags[@]}" repo/tools/salamanca_canine_main.cpp repo/src/salamanca_canine.cpp gguf_loader.o "${libraries[@]}" -o crispembed-salamanca-canine
```

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export CRISPEMBED_PIX2STRUCT_ENC_GPU=0
mkdir -p evidence
python repo/tools/salamanca_canine.py export onnx --pairs canine-native-pairs.json
python repo/models/convert-salamanca-canine-to-gguf.py --weights canine-f32.gguf
python bench.py
python quantize-onnx.py > evidence/onnx-int8.json
touch evidence/onnx-int8.ok
python -c 'from bench import canine; import json; print(json.dumps(canine(("ggml-q8_0", "ort-f32", "ort-int8")), indent=2))' > evidence/int8-output.log
```

The INT8 script quantizes constant matrix multiplications and checks
the classifier operations and decoded float parameter bytes. ORT's
Gemm rewrite and serialization can change node labels and protobuf
encoding while retaining the same weights. The quantized artifact is a
separate test of the original checkpoint at the published threshold.
