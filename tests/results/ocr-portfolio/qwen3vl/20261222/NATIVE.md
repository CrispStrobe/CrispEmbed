# Qwen3-VL 2B: published files through the native CLI on eight pages

22 December 2026. This answers items 1 and the forms part of item 2 under "Missing evidence" in
[HANDOFF.md](HANDOFF.md). That file and the older receipts are unchanged. It covers only Qwen3-VL-2B-Instruct.

## Result

**Prefer the published Q8_0 over Q4_K.** Q8_0 ended with EOS on all eight pages and gave the original model's exact
tokens on four. Q4_K gave them on none, and on `simple_form` it repeated two labels up to the 1,024-token cap.
The decoding defaults of the runtime are a separate problem: they damaged Q8_0 on all three pages tested.

CER against the labels. "Exact" means the original model's tokens, "from N" is the first different token, and "same IDs"
means the simulation gave the same tokens as the native run.

| Page | Original | Native Q8_0 | Simulated Q8_0 | Native Q4_K | Simulated Q4_K |
| --- | --- | --- | --- | --- | --- |
| de_prose | 0.0025 | 0.0025 exact | 0.0025 same IDs, copied | 0.0000 (from 8) | 0.0000 same IDs |
| en_prose | 0.0000 | 0.0000 exact | 0.0000 same IDs, copied | 0.0000 (from 156) | 0.0000 same IDs |
| kafka-211 | 0.0070 | 0.0061 (from 146) | 0.0070 | 0.0088 (from 10) | 0.0088 same IDs |
| freiligrath-46 | 0.0680 | 0.0742 (from 145) | 0.0619 | 0.0701 (from 5) | 0.0763 |
| economic-67 | 0.0188 | 0.0188 exact | 0.0188 same IDs | 0.0331 (from 89) | 0.0331 same IDs |
| table | 0.0000 | 0.0000 (from 58) | 0.0000 same IDs | 0.0000 (from 17) | 0.0000 |
| simple_form | 0.3846 | 0.3968 (from 17) | 0.3846 | **14.5668, no EOS** (from 33) | 0.3765 |
| receipt | 0.0000 | 0.0000 exact | 0.0000 same IDs | 0.0246 (from 57) | 0.0246 same IDs |

- Q8_0 is not better everywhere. It has a higher CER than the original on freiligrath-46 and simple_form, and a higher
  CER than Q4_K on de_prose and freiligrath-46. These are differences of a few characters on single pages.
- The simulation predicted the native tokens on five of eight pages for each file, including the two Q8_0 texts it had
  copied. It did not predict the Q4_K loop.
- The loop occurred with the n-gram ban and repetition guard off, as in the simulation. Q4_K with the runtime's defaults was not run.

### Decoding defaults

Q8_0 with the default n-gram ban (3), repetition guard (200) and cap (2,048), on the same pixels:

| Page | CER, matched settings | CER, defaults | Example |
| --- | --- | --- | --- |
| de_prose | 0.0025 | 0.0086 | "Gemeinde." became "Gemein." |
| receipt | 0.0000 | 0.0221 | the amount 48.04 became 36.04 |
| simple_form | 0.3968 | 0.4049 | "code" became "code1 code2 code3" |

Each text changes at exactly the first token the n-gram ban forbids. The larger cap also makes the KV cache longer, and a
fixed-cap comparison is still needed to isolate the ban. It should be reviewed for documents that repeat words or numbers.

## Matched logits

Same token history as the original model, 1,977 positions per file. "Changed" counts different first choices.

| Page | Tokens | Q8_0 lowest cosine / changed | Q4_K lowest cosine / changed |
| --- | --- | --- | --- |
| de_prose | 220 | 0.9909 / 0 | 0.8039 / 4 |
| en_prose | 158 | 0.9950 / 0 | 0.8484 / 1 |
| kafka-211 | 341 | 0.9985 / 0 | 0.8378 / 6 |
| freiligrath-46 | 164 | 0.9968 / 2 | 0.7911 / 13 |
| economic-67 | 594 | 0.9905 / 0 | 0.5973 / 3 |
| table | 245 | 0.9972 / 0 | 0.7452 / 3 |
| simple_form | 52 | 0.9380 / 3 | 0.5842 / 5 |
| receipt | 203 | 0.9933 / 0 | 0.7516 / 3 |
| **All** | 1,977 | **0.9380 / 5** (simulated: 2 changed) | **0.5842 / 38** (simulated: 43 changed) |

These differences combine quantization, image resizing, ggml kernels and the F16 cache. They do not measure quantization alone.

**Free and forced runs do not have identical logits.** Twelve of the 16 rows come from a run forced to the reference
tokens; the four exact Q8_0 rows come from the free run. On the ten forced rows for pages other than simple_form,
the logit of the chosen token already differs before the first different choice, by up to 0.36 for Q8_0 and 1.12 for Q4_K
(`score_shift` in the receipt). On simple_form it is identical. So "changed" need not match where the free text diverges:
Q8_0 leaves the reference on kafka-211 and table, yet has no changed choice there.

- Likely cause, from reading the code: a forced list also shortens the KV cache. For a cache of 512 or more slots, ggml's
  flash attention splits the *allocated* length among the threads and adds partial sums, so cache length and thread count
  change the rounding. simple_form fits: its filled rows stay in one part at either length.
- Not proven: no page was run twice at one cache length, so other run-to-run variation is not excluded.
- If it holds, close choices depend on the token cap and thread count, and single-token differences between runs
  should not be read as quality differences.

## Profile

Matched to the simulation and checked: weight files, image bytes, prompt and prompt token IDs, original processor pixels,
image grids, prompt lengths, cap (1,024) and greedy decoding. The original model on this CPU gave all 1,977 reference tokens.
CLI text equals the original tokenizer's text in all 16 free runs.

| Setting | This run | Runtime default |
| --- | --- | --- |
| `CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM` | 0 | 3 |
| `CRISPEMBED_VLM_REPEAT_STOP` | 0 | 200 |
| `CRISPEMBED_QWEN2VL_MAX_PIXELS` | the simulation's page limit | 16,777,216 |
| `--ocr-max-tokens` | 1,024 | 2,048 |

Not matched:

- The runtime stops on 151645 only, the simulation also on 151643. No run produced 151643.
- The runtime resizes images itself. Against the original processor, 1.4% to 12.3% of values per page differ by more than half a
  level of 255, by 0.02 to 0.14 levels on average and 24 at most.
- ggml CPU kernels and an F16 KV cache, instead of PyTorch float32.

## Time and memory

Four threads of a 2.20 GHz Xeon, one process per page, including model loading and writing the logit dumps.

| File | Six pages | receipt | simple_form | Peak memory |
| --- | --- | --- | --- | --- |
| Q8_0 | 120–191 s | 58 s | 22 s | 4.62 GB |
| Q4_K | 105–182 s | 49 s | 126 s (loop) | 3.21 GB |

Vision takes 53–64 s of each large page with either file.

## Provenance

- Private Kaggle CPU kernel `crispembed-qwen3vl-native-cpu-1222`, version 1, sent 14:47 UTC, seen complete 16:08 UTC, 4,785 s of a
  90-minute limit. One dispatch, no retry.
- Public base `cb5f1d3b7`, ggml `78f79429f`, lane files from commit `6f39192c0`, each checked by SHA-256.
- The worker used `6f39192c0`. Main preserves its native scripts at `89baec1bd` with explicit UTF-8 reads in the separate `pages.py` helper. The commit that adds this file changes `native_run.py` in two ways: the reducer reads the cache
  length and scores from the saved logs, and future forced runs pad their list to keep the free run's cache length.
  The padding has only been tested with a stand-in CLI.
- `native.json` holds hashes, scores and edits, not full texts. The raw rows and logs are outside Git, in `qwen3vl5-out` beside the worktree,
  and are matched to the worker's receipt by SHA-256. The logit dumps were not kept.

```bash
D=tests/results/ocr-portfolio/qwen3vl/20261222
python $D/native_run.py                                       # print the tables from native.json
python $D/native_run.py --check native.jsonl                  # coverage and profile
python $D/native_run.py --reduce native.jsonl receipt.json    # needs logs/ beside native.jsonl
python $D/native.py prepare ACCOUNT FOLDER                    # upload folder for a new kernel
PYTHONNOUSERSITE=1 python -m unittest tests.test_qwen3vl_native
```

## Missing evidence

1. Runtime defaults on the other five pages for Q8_0 and on all pages for Q4_K. Nine of these optional cases were dropped for time:
   three Q8_0 and six Q4_K. The two remaining pages were not planned.
2. The default pixel limit on the six large pages.
3. A repeat of one page at one cache length, and at two lengths, to test the explanation above.
4. A larger set. Eight pages are too few to rank the files by CER.

## Next step

Run table and kafka-211 with Q8_0 twice at one cache length and once at another, then forced with the padded list. The same
CPU kernel can also run the missing default cases. It needs a new dispatch, because this one is used.

## Blockers and requests

- The n-gram default and the stop IDs are in shared runtime code, so any change belongs to the coordinator.
- Changing the recommended file touches the registry and shared docs, also the coordinator's.
- The older native artifacts (runs 50772877055 and 50777316035) expire on 4 January 2027. Nothing here depends on them.
  Copy them before then if the raw tensors are still needed.
