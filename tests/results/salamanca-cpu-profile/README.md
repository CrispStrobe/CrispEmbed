# Salamanca CANINE CPU attribution

The earlier [Colab backend comparison](../salamanca-backends/README.md)
used a standalone GGML build. The Linux release enables the LLAMAFILE
matrix kernels and uses a pthread pool. This experiment evaluates each
build change on the same hosted CPU with the same model and inputs.

| Arm | LLAMAFILE | OpenMP | Quantized weight buffers |
| --- | --- | --- | --- |
| `old` | Off | On | Mapped |
| `llamafile` | On | On | Mapped |
| `release` | On | Off | Mapped |
| `repacked` | On | Off | GGML CPU extra buffers for eligible matrices |

All arms use portable AVX2, FMA, F16C, and two CPU threads. Each timed
invocation is a fresh process with warm file pages. Timing covers all 52
original CANINE pairs. The fixed batch-four run uses 128 positions, as in
the ONNX export. Compact batch two uses 96 positions for 25 batches and
64 for one batch. The timing runs have no activation taps.

Across 64, 96 and 128 positions the feed-forward projections account
for about 54% of matrix-multiply multiply-adds. The attention score and
value products account for 0.7% to 1.0%. The count includes the initial,
12 molecule and final blocks, the convolution projections, and the
classifier. It describes arithmetic volume. The operation profile
measures elapsed time separately.

The repack arm leaves the released Q8_0 file alone and selects existing
GGML kernels through `core_repack::load`. It keeps the hash tables in
ordinary buffers because CANINE uses `GET_ROWS` on them. The diagnostic
arms compare all 18 retained stages across the same compact batches
using `crispembed_diff::Ref`. The CPU operation probe runs separately on
eight rows and checks byte-identical output against the release build.

## Kaggle CPU results

| Q8_0 runtime | Compact batch two | Fixed batch four | Peak RSS (compact) | Join changes vs `old` |
| --- | ---: | ---: | ---: | ---: |
| Old standalone | 7.58 s | 10.13 s | 134.5 MiB | 0/52 |
| LLAMAFILE enabled | 5.36 s | 7.16 s | 134.6 MiB | 0/52 |
| Release kernel settings | 5.30 s | 7.13 s | 134.5 MiB | 0/52 |
| Repacked release | 3.85 s | 5.18 s | 140.1 MiB | 0/52 |

LLAMAFILE accounts for most of the build-setting improvement. Loading
60 matrices in `CPU_REPACK` saves another 27% under both geometries and
costs 5.6 MiB of peak RSS on compact batches. The opt-in reuses the
released GGUF. Across 18 compact stages, the minimum global cosine
against the old build was 0.999851 for the release kernels and 0.999734
with packing. The maximum absolute raw-logit differences were 0.218691
and 0.176662. Raw scores matter around the threshold even where the
52 decisions agree.

The eight-pair profile spent 94.1% of recorded node time in matrix
multiplies in both geometries. The upsampling convolution projection,
implemented as a packed-window matrix multiply, was the most expensive
single multiply. The initial character feed-forward projections were
next. These timings support optimizing the CPU matrix layout before
changing attention or the graph's mathematical operations.

[Raw Kaggle timing, accuracy, and operator profiles](kaggle-cpu.json)

The standalone CANINE CLI can use the packed Q8_0 path on a CPU with an
eligible GGML kernel. It is opt-in because the accumulation order can
change raw scores. It uses the same GGUF and join threshold.

```sh
CRISPEMBED_ENCODER_REPACK=1 crispembed-salamanca-canine canine.gguf pairs.tsv --batch-size 2 --compact-padding
```

## Matched float32 comparison on Colab CPU

| Backend, batch four at 128 positions | Median elapsed | Timed inference | Peak RSS (median) | Joins matching PyTorch | Maximum absolute logit error |
| --- | ---: | ---: | ---: | ---: | ---: |
| GGML release kernel settings | 12.55 s | 12.53 s | 445 MiB | 52/52 | 0.000018 |
| ONNX Runtime | 12.61 s | 11.01 s | 700 MiB | 52/52 | 0.000052 |

Both use the same float32 checkpoint, Colab CPU and two threads. Both
execute thirteen batches of four. These are medians from three alternating
fresh CLI runs with warm file pages. ONNX's steady inference phase was
faster, and creating its session took a median 1.33 s. The measured CLI
times converge at this job size. A long-lived service may amortize session
startup. The separate ONNX operation trace recorded `Gemm`,
`FusedMatMul`, and `SkipLayerNormalization`. [Raw Colab receipt](colab-matched.json)

## CLI opt-in replay on Colab CPU

The production CLI built from this change took 8.78 s with packing
versus 11.55 s by default on the same 52 compact Q8_0 pairs. Peak RSS
rose from 135 MiB to 140 MiB. Both modes agreed with all 52 PyTorch
threshold decisions. The default matched the previous CLI byte for byte.
An explicit `0` preserved the old output in the warm-up probe, and
setting `1` with float32 preserved its output on that probe without
packing. [CLI replay receipt](colab-gated.json)

## Reproduction

Use `run.py` as the entry point on an offline Kaggle CPU worker. Supply
these files in a private input dataset. Kaggle expands the two source
archives before mounting the data.

- The three source files in this directory serve as the benchmark and
  build inputs. Stage `build.sh` and `build-and-profile.py` in the input
  dataset and attach `run.py` as the kernel entry point.
- `canine-source.tar.gz` from CrispEmbed commit `87f41403e` contains
  `src/salamanca_canine.cpp`, `src/salamanca_canine.h`,
  `src/crispembed_diff.h`, `src/core/gguf_loader.cpp`,
  `src/core/gguf_loader.h`, `src/core/env_gate.h`,
  `src/core/repack_weights.h`, and `tools/salamanca_canine_main.cpp`.
- `ggml.tar.gz` is the [GGML source archive](https://codeload.github.com/CrispStrobe/ggml/tar.gz/1954f130d2ba20a40cd026b321edb61603b67906).
- `canine.gguf` is the [released CANINE Q8_0](https://huggingface.co/cstr/canine-salamanca-boundary-GGUF/tree/a621f799ee21871350a775666eac6e54e84235ae).
  `canine-native-pairs.tsv` is generated from the [frozen panel](../salamanca-backends/README.md)
  using the same recipe as the Colab comparison.
- Provide a `SOURCES.md` crediting the parent checkpoint and source
  revisions. The model license and attribution are in the [upstream model card](https://huggingface.co/mpilhlt/canine-salamanca-boundary-classifier).

For the matched float32 comparison on Colab CPU, place
`colab-bootstrap.sh`, `colab-matched.py`, `build.sh`, the pair JSON and
TSV, and `bench.py` and `onnx-arm.py` from the
[original comparison](../salamanca-backends/) in one directory. Run
`bash colab-bootstrap.sh` there. It fetches the pinned sources and
checkpoint, builds the release-configured GGML CLI, and exports both
float32 files on the worker. Separate, untimed ONNX profiling runs over
four pairs at a time and records the executed operator types. Timed runs
include process and session startup across all 52 pairs.

After the float32 replay, copy this change's `src/salamanca_canine.cpp`
to `gated-canine.cpp` in the Colab run directory and add `colab-gated.sh`
and `colab-gated.py`. Run `bash colab-gated.sh` to test the real CLI with
packing off and on. That probe also verifies that the float32 CLI output
is byte-identical with the opt-in set.
