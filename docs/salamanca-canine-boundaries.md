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

## Native continuation

The native route needs CANINE's eight hashed Unicode embedding tables, the
character encoder, strided convolution into the molecule encoder, the deep
transformer, upsampling and projection, the final character encoder, and the
linear head. At the pinned length of 128, the initial local attention runs
over one window.
The exported graph and parity receipt provide controls for the native float
graph. Compare pre-head activations and raw logits before quantization, then
measure join precision on labeled lines from a held-out Dux panel.
