# Salamanca line-boundary classifier

The Salamanca CANINE model scores whether the end of one transcribed line and
the start of the next form one word. It feeds an abbreviation expander after
layout and diplomatic OCR. Give it consecutive lines from the same reading
stream. Preserve the word boundary and the original lines as source evidence.
Use the score as a review candidate until the target corpus has its own
precision and recall measurements. [Model card](https://huggingface.co/mpilhlt/canine-salamanca-boundary-classifier/tree/5502953e716422f146b277b7f8967d33fef011f3) · [Upstream pipeline](https://github.com/digicademy/svsal-poco/tree/d43311fbdd0e46dc36ac08289b302ff4e11d7431)

The portable tool encodes the final 40 Unicode codepoints of the first line,
the arrow `↵`, and the first 40 codepoints of the second. It preserves case,
spaces, combining marks, and long s. It adds CANINE's start and end tokens and
pads to 128 positions. The pinned checkpoint has a linear head on position zero
of CANINE's final character states. CrispEmbed uses the published sigmoid
threshold of `0.0016470615519210696` for the upstream comparison. It is an
operating point from the Salamanca evaluation.

## Portable CPU export

Run the export on a worker with space for the original checkpoint and the ONNX
graph. The tool fetches the complete pinned classifier checkpoint and the
backbone's small config and tokenizer files.

```sh
python tools/salamanca_canine.py export canine-export
python tools/salamanca_canine.py predict canine-export/model.onnx line-pairs.json
python tools/salamanca_canine.py reference line-pairs.json
python -m unittest discover -s tests -p test_salamanca_canine.py
```

The export uses PyTorch, Transformers, huggingface-hub, ONNX and ONNX Runtime.
The portable CPU inference command needs NumPy and ONNX Runtime. The tests for
input encoding and threshold logic use the standard library.

`line-pairs.json` is a JSON array with a unique string `id` and the strings
`left` and `right` in each row. Output preserves order and returns a raw
logit, the sigmoid score, and the proposed join. The export directory also
contains `parity.json`, with SHA-256 identities, per-pair input IDs and masks,
PyTorch and ONNX logits, and threshold decisions. Export requires exact
tokenizer agreement, exact decisions, and at most `2e-4` absolute logit
deviation for its probes. Keep the receipt beside the graph for prediction.
The ONNX graph uses fixed `[4, 128]` inputs. The command chunks larger sets and
pads the final batch by repeating its last pair. The direct exports failed in
final character attention for both dynamic and fixed batches. An explicit
index gather replaces the original upsampling operations for the export. This
produced identical PyTorch logits before tracing.

On Colab CPU, the exported graph matched all five threshold decisions and had
a maximum raw logit difference of `1.00136e-5`. The inputs include a split
word, separate words, decomposed Unicode, and truncated context. This panel
checks conversion fidelity. It does not estimate join accuracy on Dux.
[Recorded CPU comparison](../tests/results/salamanca-canine/20270101/onnx-f32-parity.json)

The checkpoint carries CC BY 4.0, the base CANINE model Apache-2.0, and the
upstream pipeline code MIT. Retain the source attribution for any converted
weights and acknowledge the conversion. [Checkpoint licence](https://huggingface.co/mpilhlt/canine-salamanca-boundary-classifier/tree/5502953e716422f146b277b7f8967d33fef011f3) · [CANINE base](https://huggingface.co/google/canine-s/tree/75d6d0b3f4d0bffed0ca7ddd0b73949977d4ca02) · [Pipeline licence](https://github.com/digicademy/svsal-poco/blob/d43311fbdd0e46dc36ac08289b302ff4e11d7431/LICENSE)

## Native GGML graph

The standalone CPU graph implements all eight hashed Unicode embedding
tables, the character encoder, strided projection with CLS preservation, all
12 molecule stages, indexed upsampling, convolutional projection, the final
character encoder, and the linear head. The converter packs both convolution
kernels into matrices. The graph reuses its allocations across line pairs.
The first character encoder attends over one 128-position window. The final
encoder still attends to all available keys and values and evaluates only the
CLS query needed by the binary head.

```sh
cmake -S . -B build-canine -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DCRISPEMBED_NATIVE=OFF
cmake --build build-canine --target crispembed-salamanca-canine crispembed-quantize -j2
python models/convert-salamanca-canine-to-gguf.py --weights canine-f32.gguf --reference canine-reference.gguf --pairs pairs.json
build-canine/crispembed-salamanca-canine canine-f32.gguf pairs.tsv --reference canine-reference.gguf
```

The native TSV takes the same fields as the JSON reference, one
`id<TAB>left<TAB>right` row per boundary. The reference mode checks the input
IDs and attention mask, compares all 18 tapped tensors with the shared
`crispembed-diff` implementation, and independently checks threshold
decisions. Use the plain invocation to measure production reuse of the graph
without retaining intermediate tensors.

The pinned F32 conversion retains the first 128 position rows and first
token-type row used by the classifier. Its tensor naming exposes the hash
tables, both convolution windows, each attention and feed-forward block, and
the binary head to `crispembed-quantize --tensor-type` overrides. Follow the
[precision protocol](salamanca-ggml-qualification.md) to compare the
per-tensor storage types, source bytes, final raw-logit error, and join
decisions before choosing a storage recipe.

### Portable-build measurements

The Colab CPU replay covered 47 Bamberg development pairs and five synthetic
controls. It checked the native tokenizer and mask for every pair. Every
precision arm kept all 52 source threshold decisions and signs.

| Stored precision | Bytes | Minimum hidden-stage cosine | Final logit-vector cosine | Maximum raw-logit error |
|---|---:|---:|---:|---:|
| F32 | 475,999,840 | 1.000000000 | 1.000000000 | 0.00001621 |
| F16 | 238,300,800 | 0.999998748 | 1.000000000 | 0.0109310 |
| Q8_0 | 126,879,360 | 0.994791389 | 0.999897599 | 0.780997 |
| Q4_K | 73,795,200 | 0.903384507 | 0.998010993 | 2.434596 |
| Q4_K with molecule.11 matrices at Q8_0 | 77,334,144 | 0.918685794 | 0.998481631 | 2.464895 |

Q8_0 first differs at the embedding stage, where maximum absolute error is
`0.0290523` and minimum cosine is `0.999974430`. Its worst stage is the tenth
molecule block, `molecule.9`. Its closest threshold margin across the panel
is `+0.000201026` in sigmoid score. The Q4_K conversion already keeps all
eight hash tables in Q8_0. Its embedding-stage metrics therefore match Q8_0
exactly in this test. The sharpest later effect is at `molecule.11`.
The nearest Dux case to the Q8_0 threshold was Bamberg 214, body lines 34–35,
with a score margin of `−0.000597874`.

The restoration changed exactly the QKV, attention output, and two
feed-forward weights in `molecule.11`. It added 3,538,944 bytes and improved
both final cosine and raw-logit RMS error, from `0.74257` to `0.60176`. Maximum
raw-logit error rose slightly and every decision remained stable. The
development panel supplies mixed evidence for promoting this arm.
[Restoration receipt](../tests/results/salamanca-canine/20270101/native/restoration.json)

The F32 classifier row is structurally retained. The first F16 audit detected
that the quantizer canonicalizes its redundant singleton dimension from
`[768, 1]` to `[768]`. The row's F32 payload hash was identical. The converter
now emits the canonical row, and all 194 source/candidate tensor shapes pass
the audit. The measured layer effects and shape retention are recorded
independently. The 125 retained F32 tensors are byte-identical in each
candidate. [F16 tensor audit](../tests/results/salamanca-canine/20270101/native/f16.audit.json) · [Q8_0 tensor audit](../tests/results/salamanca-canine/20270101/native/q8_0.audit.json) · [Q4_K tensor audit](../tests/results/salamanca-canine/20270101/native/q4_k.audit.json) · [Restored tensor audit](../tests/results/salamanca-canine/20270101/native/q4_molecule11_q8.audit.json)

With taps disabled on the same worker, F32 scored 52 pairs in 29.980 seconds
at a sampled peak RSS of 443,512 KiB. Q8_0 took 19.060 seconds and 131,092 KiB.
The host exposed mapped model files in both runs. These are development
measurements, including initialization of a fresh graph for each invocation.
Both native TSVs were byte-identical with and without taps.
Independent editorial supervision and validation of another printed sample
remain separate from native conversion fidelity.
[Native stage, logit, and timing report](../tests/results/salamanca-canine/20270101/native/summary.json) · [Build and source identities](../tests/results/salamanca-canine/20270101/native/environment.json)

## Public GGUF release

The canonical [F16 and Q8_0 development GGUFs](https://huggingface.co/cstr/canine-salamanca-boundary-GGUF/tree/a621f799ee21871350a775666eac6e54e84235ae)
reproduced all 52 original threshold decisions and the preceding parity
measurements on a fresh portable Colab CPU build. Both published files
passed SHA-256 readback from a private stage and from the public revision.
[Release and checksum receipts](../tests/results/salamanca-release/)

## Fixed-shape native batches

The standalone CLI accepts `--batch-size 1` through `4`. Every
pair keeps its own 128-position context and attention mask. The graph
shares projection multiplies across rows and keeps independent batch
axes in attention and the two convolution windows. It returns one scalar
per pair in TSV order. A final short group runs at its actual size. The
existing single-pair C++ call and CLI batch size one use the same path.

```sh
build-canine/crispembed-salamanca-canine canine-salamanca-boundary-Q8_0.gguf pairs.tsv --batch-size 4
```

[The benchmark driver](../tools/salamanca_canine_batch_bench.py) replays
the pinned upstream activations with each precision and compares the
original and batched raw logits and threshold decisions. It checks row
order, short final groups, and the same inputs placed in different batch
positions. Timings use untapped native graphs and a separate warm-up.

On portable two-thread Colab CPU, each batch size matched all 52 raw
scalar logits at the printed FP32 precision and preserved all 52
upstream decisions in both F16 and Q8_0. The closest Q8_0 join score
was 0.0002010 above the threshold in both paths. Each of the seven-pair
tail and reorder controls retained every score and decision.

| Q8_0, 52 pairs | Median CLI time | Median peak RSS |
| --- | ---: | ---: |
| Released scalar graph | 22.014 s | 128.1 MiB |
| Candidate batch 1 | 22.234 s | 128.0 MiB |
| Candidate batch 2 | 20.748 s | 132.8 MiB |
| Candidate batch 4 | 21.794 s | 141.6 MiB |

Batch two took 5.7% less time by median and finished faster than the
released scalar graph in each of the three rotating rounds. Batch four
varied from 19.99 to 26.76 seconds. The compact-padding trial below
measures the effect of shortening those batches. [Colab CPU receipt](../tests/results/salamanca-canine/batch/colab-cpu.json)

## Compact padding trial

The standalone CLI accepts `--compact-padding` alongside the batch
option. It keeps the token IDs and their original attention masks. Each
batch uses the smallest graph that covers its longest input and the
right-hand convolution context. With up to 58 visible positions the
graph uses 64 positions. With 59 through 90 it uses 96. Larger frames
use 128. The CLI's two 40-codepoint windows and framing tokens give at
most 83 visible positions.

The character projection sees two positions to the right of each output.
At its last visible row it still needs the character at `visible + 1`
and the molecule gathered there. The upsampler gathers
`floor((visible + 1) / 4) + 1`, clamped to the last original molecule.
The resulting bucket retains that molecule and its complete stride-four
convolution input. Padded keys remain masked at every attention layer.

Molecule attention keeps the original 32-key reduction. The shortened
graph zero-pads its key and value tensors for that operation and masks
the added positions. The earlier smaller reduction preserved the join
decisions on the 71-pair panel and shifted Q8_0 logits by up to 0.070856.
A four-pair trace isolated the first visible difference to
`molecule.7` and the restored reduction width removed it on that probe.

```sh
build-canine/crispembed-salamanca-canine canine-salamanca-boundary-Q8_0.gguf pairs.tsv --batch-size 2 --compact-padding
```

[The benchmark driver](../tools/salamanca_canine_bucket_bench.py) reads
the original 128-position reference and extracts the rows used to reach
the classifier. It compares all 18 retained stages with
`crispembed-diff` and independently checks the same rows against the
untouched 128-position native graph. It times both configurations with
the same binary, GGUF, inputs, and thread count.

The corrected compact graph matched all 18 retained stages, 71 logits,
and 71 join decisions byte-for-byte against fixed padding for both public
precisions. The same 71 upstream decisions passed. The direct frame
probe covered nine visible lengths from 5 through 128 and preserved all
logits. Reordered input and short batches of sizes one and three passed.

| Q8_0 on two Colab CPU threads, 52 pairs | Median CLI time |
| --- | ---: |
| Fixed padding, batch 1 | 17.705 s |
| Fixed padding, batch 2 | 17.866 s |
| Compact padding, batch 2 | 13.363 s |

The compact configuration took 25.2% less time than fixed batch two.
It was faster in each of three rotating rounds. The separate peak-RSS
spot check measured 132.4 MiB fixed and 134.8 MiB compact. The upstream
float32 reference used T4 with TF32 disabled. All native inference and
timing used the portable CPU build.
[Full receipt](../tests/results/salamanca-canine/buckets/colab-cpu.json) ·
[First Q8_0 trial](../tests/results/salamanca-canine/buckets/q8-shortened-reduction.json)
