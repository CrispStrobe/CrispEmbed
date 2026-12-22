# QNT-01 handoff: Qwen3-VL 2B precision, 22 December 2026

Applies to Qwen3-VL-2B-Instruct only. No recipe is qualified and no published file, default or
shared source changed.

## Result

- **No Q4_K mix tested here is good enough on pages and forms.** All eight Q4_K arms fall below 0.72 in lowest
  logits cosine on at least one page. The policy bar is 0.94.
- **Protecting vision does not solve it.** With `ffn_down` at Q8_0 and all vision weights original, the lowest
  cosine is still 0.643, with 26 changed choices of 1,977. The remaining loss is in the Q4_K decoder.
- **`ffn_down` helps but is not enough.** Changed choices fall from 43 to 24. Doing it only in layers 0–2 gives 36.
- **Q8_0 stays close**: 2 changed choices, lowest cosine 0.9655. Its five texts that were missing now exist. Three equal
  the original. The other two differ in line breaks, table spacing or a repeated page number, and no error rate is worse.
- **Scored choices do not reliably predict generated text.** Two of those five Q8_0 texts differ although scoring found no
  changed choice there. An earlier version of this handoff inferred that they would be equal. That was wrong.
- **All planned rows now exist, from two jobs.** The first run stays incomplete and rejected: `pages.json` still says
  `complete: false`. `followup.json` holds the other 32 rows, and eight repeated rows match the first job exactly.

All page results are simulated in PyTorch. None is a native CrispEmbed result.

From the fox image:

- **The Q4_K preamble comes from the decoder weights, not from vision.** With original vision, the
  Q4_K decoder still prefers token 2124 to 785 as the first token, in the native replay and in the
  simulation. With an original decoder, the fully quantized vision tower keeps all 17 choices (simulated
  only).
- **`ffn_down` matters most on this image.** Raising only that matrix to Q8_0 in all 28 layers lifts the lowest
  logits cosine from 0.756 to 0.941 and removes the preamble in simulation. Raising layers 0–2 gives 0.933.
  No other single operation or layer group removes the changed first choice and also gets above 0.84.
- **The shared Q8/Q4_K vision loss starts at the learned position table**, before block 0. Alone, the
  Q8_0 table takes block 10 to 0.457. This affects 17 of 600 rows. In the worst one, the block 10 FFN
  output norm is 86 in the reference and 8 with the quantized table.
- **The quantized block matrices are a second, separate cause.** Most of their loss is Q8_0 rounding
  of the activations: with every weight original, rounding alone takes block 10 to 0.943.
- **On this image the vision loss hardly reaches the logits** (0.9997). On pages, the Q8_0 arm
  also stays close with quantized vision.
- **The `q4_k-pos` arm's exact native text is not evidence of a fix.** Its logits cosine is 0.833, and
  the simulation of the same recipe still picks the preamble.

## Page and form measurements

Six panel pages, then two forms from another set (`simple_form.png`, `commons_example_receipt.png`). Every arm
scores the original model's own tokens for that page. All eight originals end with EOS, and rescoring them
without a cache gives the same tokens. `mix-pos-0-9` keeps the position table and vision blocks 0–9 original.
`mix-down` stores `ffn_down` at Q8_0. `mix-pos-0-9-down` does both. `mix-pos-down` and `mix-vision-down` keep the position
table or all vision weights original and store `ffn_down` at Q8_0. `mix-pos-down-0-2` does that only in decoder layers 0–2, and
`q4_k-pos` keeps only the position table. The rest is as in published Q4_K. *Job* says which GPU job supplied the rows.

| Arm | Job | File bytes | Lowest cosine | Lowest first-token cosine | Changed choices of 1977 | Pages with none |
| --- | --- | --- | --- | --- | --- | --- |
| `q4_k` | 1 | 1,587,733,984 | 0.5418 | 0.8932 | 43 | 0/8 |
| `mix-pos-0-9-down` | 1 | 1,888,789,984 | 0.7192 | 0.9720 | 24 | 2/8 |
| `q8_0` | 1 | 2,292,377,056 | 0.9655 | 0.9979 | 2 | 6/8 |
| `mix-pos-0-9` | 1 | 1,712,629,216 | 0.5568 | 0.8873 | 38 | 0/8 |
| `mix-down` | 1 | 1,763,894,752 | 0.6140 | 0.9768 | 24 | 2/8 |
| `mix-pos-down` | 1+2 | 1,770,825,184 | 0.5501 | 0.9720 | 29 | 1/8 |
| `mix-vision-down` | 2 | 2,124,719,584 | 0.6425 | 0.9732 | 26 | 2/8 |
| `mix-pos-down-0-2` | 2 | 1,613,538,784 | 0.7036 | 0.9618 | 36 | 1/8 |
| `q4_k-pos` | 2 | 1,594,664,416 | 0.5664 | 0.8866 | 39 | 0/8 |

Lowest cosine per page, with changed choices in brackets:

| Page | Tokens | `q4_k` | `mix-pos-0-9-down` | `q8_0` | `mix-pos-0-9` | `mix-down` |
| --- | --- | --- | --- | --- | --- | --- |
| de_prose.png | 220 | 0.8121 (5) | 0.9301 (0) | 0.9900 (0) | 0.8080 (5) | 0.9503 (1) |
| en_prose.png | 158 | 0.8419 (1) | 0.9473 (1) | 0.9951 (0) | 0.8310 (1) | 0.9337 (0) |
| real_de-antiqua-kafka-schloss-211.jpg | 341 | 0.8180 (6) | 0.9705 (2) | 0.9986 (1) | 0.8408 (5) | 0.9730 (3) |
| real_de-degraded-freiligrath-46.jpg | 164 | 0.7840 (16) | 0.9648 (12) | 0.9980 (0) | 0.7738 (12) | 0.9717 (13) |
| real_en-form-economic-journal-67.jpg | 594 | 0.5418 (4) | 0.7192 (4) | 0.9882 (0) | 0.5568 (4) | 0.6140 (3) |
| table.png | 245 | 0.7360 (2) | 0.9364 (1) | 0.9963 (0) | 0.7683 (3) | 0.9444 (1) |
| simple_form.png | 52 | 0.5609 (6) | 0.9095 (4) | 0.9655 (1) | 0.5833 (5) | 0.9225 (3) |
| commons_example_receipt.png | 203 | 0.7656 (3) | 0.7376 (0) | 0.9937 (0) | 0.7330 (3) | 0.7408 (0) |

The other arms, where † marks rows from the second job:

| Page | Tokens | `mix-pos-down` | `mix-vision-down` | `mix-pos-down-0-2` | `q4_k-pos` |
| --- | --- | --- | --- | --- | --- |
| de_prose.png | 220 | 0.9302 (0) | 0.9238 (0) † | 0.9176 (2) † | 0.8022 (4) † |
| en_prose.png | 158 | 0.9351 (1) | 0.9400 (1) † | 0.9481 (0) † | 0.8281 (1) † |
| real_de-antiqua-kafka-schloss-211.jpg | 341 | 0.9693 (2) | 0.9694 (2) † | 0.9549 (4) † | 0.8271 (5) † |
| real_de-degraded-freiligrath-46.jpg | 164 | 0.9606 (13) | 0.9625 (13) † | 0.9538 (13) † | 0.7945 (15) † |
| real_en-form-economic-journal-67.jpg | 594 | 0.5501 (4) | 0.6425 (4) † | 0.7036 (6) † | 0.5664 (4) † |
| table.png | 245 | 0.9390 (2) † | 0.9396 (2) † | 0.9150 (2) † | 0.7638 (2) † |
| simple_form.png | 52 | 0.9324 (6) † | 0.9306 (4) † | 0.8906 (8) † | 0.5790 (5) † |
| commons_example_receipt.png | 203 | 0.7203 (1) † | 0.7280 (0) † | 0.7592 (1) † | 0.6978 (3) † |

Character error rate against the transcription. `=` marks the same tokens as the original. † texts were generated in full by
the second job. *Copied* texts were not generated: the first job reused the original where scoring found no changed
choice. Its other texts were generated from the first changed choice on.

| Page | Original | `q4_k` | `mix-pos-0-9-down` | `q8_0` | Native Q4_K |
| --- | --- | --- | --- | --- | --- |
| de_prose.png | 0.0025 | 0.0000 | 0.0025 = copied | 0.0025 = copied | 0.0086 |
| en_prose.png | 0.0000 | 0.0000 | 0.0000 | 0.0000 = copied | 0.0000 |
| real_de-antiqua-kafka-schloss-211.jpg | 0.0070 | 0.0088 | 0.0088 | 0.0070 = | 0.0175 |
| real_de-degraded-freiligrath-46.jpg | 0.0680 | 0.0763 | 0.0825 | 0.0619 † | 0.0701 |
| real_en-form-economic-journal-67.jpg | 0.0188 | 0.0331 | 0.0321 | 0.0188 = † | 0.0712 |
| table.png | 0.0000 | 0.0000 | 0.2845 | 0.0000 † | 0.0350 |
| simple_form.png | 0.3846 | 0.3765 | 0.2470 | 0.3846 = † | not run |
| commons_example_receipt.png | 0.0000 | 0.0246 | 0.0000 = copied | 0.0000 = † | not run |

- The *native* column is the published Q4_K file on the CrispEmbed CPU path, from the
  [shared page panel](../../../ocr-shared-page-panel-20261217.json). Its image code differs, so it is
  context, not a check of the simulation.
- The candidate's 0.2845 on `table.png` comes mainly from added table pipes. `simple_form.png` has a high rate
  even for the original, whose reading order differs from the transcription.
- All eight originals and all 20 generated texts end with EOS. None reaches the 1,024-token limit.
- Q8_0 differences from the original: Freiligrath drops a repeated page number "44" at token 2 (0.0619 against 0.0680).
  `table.png` changes two tokens at token 58 and has the same normalized text. Here the original's margin was only 0.175.
- The four *copied* cells are therefore inferences. The same shortcut would have been wrong on two of the four
  pages with no changed Q8_0 choice that the second job generated.
- Generation and scoring disagree in 6 of 20 texts. Four did not repeat the first changed choice that scoring found:
  `q4_k` on the journal page and `simple_form.png`, and `q8_0` on the Kafka page and `simple_form.png`. The other two are the
  Q8_0 texts above. Both paths see the same tokens up to that point, but only generation uses a cache. The cause was not
  isolated, so single changed choices are not exact counts.

## Fox measurements

One image, 164 prompt tokens, 17 reference tokens. Cosines are the lowest over rows; strict pass is
0.999. *Margin* is logit 785 minus logit 2124 at the first generated position: 3.99 in the reference,
negative when the preamble starts. All arms score the reference token history.

The arms run the original PyTorch model in float32 with dequantized tensors from the published files,
and round activations as ggml's CPU kernels do. This table is the absolute difference in cosine from
the native replay over the 14 shared recipes. The first-token choice agrees for 12 of them; it differs
for `q4_k-pos` and `q4_k-tower`. So a simulated first token at a cosine near 0.83 does not predict the
native one, and the decoder recipes below need a native check.

| Part | Activations rounded, median | largest | Not rounded, median | largest |
| --- | --- | --- | --- | --- |
| vision blocks | 0.0002 | 0.0982 | 0.0005 | 0.2827 |
| decoder layers | 0.0166 | 0.1935 | 0.0595 | 0.6788 |
| first logits | 0.0012 | 0.0191 | 0.0017 | 0.0148 |

Vision, with the original decoder. Activations are rounded as in the native kernels, not at all
(*none*), or with original weights (*rules*):

| Quantized | Activations | Block 0 | Block 9 | Block 10 | Block 22 | Merger | First logits | Margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Position table only | none | 0.9999 | 0.9928 | 0.4566 | 0.3957 | 0.8690 | 0.9997 | 3.78 |
| All blocks | none | 1.0000 | 0.9999 | 0.9994 | 0.4489 | 0.9964 | 1.0000 | 3.98 |
| All blocks | kernel | 0.9999 | 0.9991 | 0.9643 | 0.3979 | 0.9007 | 0.9998 | 4.00 |
| Nothing, rounding only | rules | 0.9999 | 0.9982 | 0.9429 | 0.3934 | 0.9730 | 0.9997 | 3.91 |
| All vision | kernel | 0.9999 | 0.9909 | 0.4294 | 0.3993 | 0.9492 | 0.9997 | 3.83 |
| Blocks 11–23, DeepStack | kernel | 1.0000 | 1.0000 | 1.0000 | 0.9457 | 0.9964 | 1.0000 | 3.94 |

Decoder at Q4_K, with original vision and Q8_0 embeddings:

| Decoder tensors at Q8_0, rest Q4_K | File bytes | First logits | Lowest of 17 | Changed choices | Margin |
| --- | --- | --- | --- | --- | --- |
| None | 1,948,558,816 | 0.8171 | 0.7559 | 1 | -0.85 |
| `ffn_down` | 2,124,719,584 | 0.9427 | 0.9414 | 0 | 4.52 |
| `ffn_up` | 2,124,719,584 | 0.8425 | 0.7832 | 1 | -2.70 |
| `ffn_gate` | 2,124,719,584 | 0.8383 | 0.7469 | 1 | -0.75 |
| All FFN | 2,477,041,120 | 0.9756 | 0.9728 | 0 | 2.39 |
| All attention | 2,124,719,584 | 0.8390 | 0.8390 | 1 | -3.21 |
| Layers 0–2 | 2,024,056,288 | 0.9335 | 0.9335 | 0 | 0.88 |
| Layers 3–9 | 2,124,719,584 | 0.8425 | 0.6784 | 0 | 8.47 |
| Layers 10–18 | 2,175,051,232 | 0.8215 | 0.7877 | 1 | -3.58 |
| Layers 19–27 | 2,175,051,232 | 0.8169 | 0.7681 | 1 | -1.17 |

Raising q, k, v or o alone leaves the changed first choice. Rounding activations for the Q4_K products
with original decoder weights keeps 0.996 and all choices, so the weight error is the cause.
In the reference, decoder layer 2 has one very large activation at token 0 (row norm about 17,458,
read from the archived reference and not stored in a receipt here). The largest error after that layer falls
from 143 to 78 with `ffn_down` at Q8_0 and to 36 with layers 0–2. The link to the logits was not isolated.

The DeepStack mergers alone leave the logits at 1.0000. The main merger is stored at the same type in
every file, so its loss is inherited. KV storage cannot affect the first token: prefill attention reads
K and V from the graph, and the cache gets copies.

The policy bar for Q4_K is a lowest cosine above 0.94 over all frozen cases in portable native builds.
`ffn_down` at Q8_0 passes that number narrowly on this image with original
vision. With published vision it fails on four of the eight pages above.

## Files

| File | Contents |
| --- | --- |
| [attribute.py](attribute.py), [attribution.json](attribution.json) | Offline comparison of the archived 58-tap receipts by part |
| [logs.json](logs.json), [storage.json](storage.json) | Reduced native logs, and tensor types and sizes of the published files |
| [reference_probe.py](reference_probe.py), [reference.json](reference.json) | Reference logits, position table error and row norms |
| [recipes.py](recipes.py), [replay.py](replay.py) | Exact protected-tensor arms and the matched-logit runner |
| [fox.py](fox.py), [fox.json](fox.json) | All 105 fox arms, and the fox tables above |
| [pages.py](pages.py), [pages.json](pages.json) | The incomplete first page run, unchanged |
| [followup.py](followup.py), [followup-cases.json](followup-cases.json) | Missing rows, controls, pins and reference token IDs, and the second job's runner and check |
| [followup.json](followup.json) | The second job, its controls, and with `pages.json` the page tables above |

## Provenance

- Source: `Qwen/Qwen3-VL-2B-Instruct` at `89644892e4d85e24eaac8bacfd4f463576704203`, Transformers 4.57.6.
- Weights: `cstr/qwen3-vl-2b-crispembed-gguf` at `acb20ce2bc93007925ef5369e69b36441ca551b2`. The runner
  checks the SHA-256 of both quantized files. Baselines are the source weights, not the F16 file.
- Native evidence: runs [50772877055](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50772877055)
  and [50777316035](https://github.com/CrispStrobe/CrispEmbed/actions/runs/50777316035). Both artifacts
  expire on 4 January 2027.
- First GPU batch (fox): runner commit `42b7e817b`, Tesla T4, PyTorch 2.14.1, 11:44–11:50 UTC. The host reproduced
  the 17 reference tokens and the archived logits within 0.0001. Log and bundle hashes are in `fox.json`;
  the raw log is not in Git. The client returned 0 although the worker had failed on an undefined name
  before the first page.
- Second GPU batch (pages): runner commit `264345b23`, Tesla T4, 12:22–12:36 UTC, 840 s in the worker, 0.25
  compute units. It reproduced the same fox reference first. Hashes are in `pages.json`; the raw log is not
  in Git.
- Third GPU batch (missing rows): commit `273b2419a`, Tesla T4, 13:22–13:31 UTC, 501 s in the worker, 0.15 compute
  units. It ran the second batch's own `replay.py` and `recipes.py` with only the page loop replaced. Images, prompt, weight
  files, PyTorch, Transformers, GPU type, grids and reference token IDs match. The limit for the eight
  repeated rows, fixed before the run, was one unit in the last stored digit. They agree exactly. Pixel tensor hashes exist only for this batch.
- After each batch there was no session, no assignment and a rate of 0.

## Commands

```bash
D=tests/results/ocr-portfolio/qwen3vl/20261222
python $D/attribute.py --check
python $D/fox.py
python $D/pages.py
python $D/followup.py
python -m unittest tests.test_qwen3vl_attribution tests.test_qwen3vl_fox tests.test_qwen3vl_replay \
  tests.test_qwen3vl_pages tests.test_qwen3vl_followup
python $D/replay.py --bundle OUT.py PAGES_DIR pages   # then run OUT.py on one T4
python $D/replay.py --check RUN.log                   # do not trust the client's exit code
python $D/followup.py --bundle OUT.py RUN2_BUNDLE.py  # needs the second batch's bundle
python $D/followup.py --check RUN.log
```

All 62 lane tests pass with none skipped. The toy-model checks need torch, transformers and gguf. They are skipped
if an import fails, so check the skip count. Set `PYTHONNOUSERSITE=1` if user packages do not match. The
page loop, text decoding and log check are tested without them. `--check` needs a clean worker exit, a
final row whose counts match, and every required page, arm and text. It also rejects the first batch's log.
`PAGES_DIR` holds the six images pinned in `tests/results/vlm-runtime-panel-20261220.json`.

## Missing evidence

1. Any native Q8_0 page or form output. The Q8_0 texts above are simulated.
2. Native logits for the decoder recipes, and native output for the two forms. Only the 14 shared fox recipes
   have a native counterpart.
3. The cause of the 6 disagreements between generation and scoring. Score one arm twice, with and without a cache. Until then,
   generate the four *copied* texts before relying on them.
4. KV at F16, F32 and without a cache on the same token history. This can only affect later tokens.

## Next step

Do not build a protected Q4_K file from these recipes. Run the **published Q8_0** natively on the same eight
images on a hosted CPU, with Q4_K as the control. The simulation supports this: Q8_0 matches or beats the original's
error rate in all eight texts, two of them copied. The native run decides whether Q8_0 (2,292,377,056 bytes) can be
recommended over Q4_K.

Raising all three FFN matrices reached 0.973 on the fox image and was not run on pages. With published vision
it would take 2,116,216,288 bytes, only 7.7% less than Q8_0, so it is a low priority. A smaller file needs a
better Q4_K decoder, for example with an importance matrix, and that is quantizer work for INT-01.

## Blockers

- The GPU allowance is used, and no simulated row is missing. The native run above does not need a GPU.
- A quantizer recipe touches shared code, so it goes through INT-01.
- The native artifacts expire on 4 January 2027. Copy them before then if the raw tensors are still needed.
