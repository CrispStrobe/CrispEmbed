# Qwen3-VL 2B: runtime decoding defaults, cache length and form pixels

22 December 2026. This follows [NATIVE.md](../NATIVE.md) and fills its missing items 1 and 3. The older files are unchanged.
It covers only Qwen3-VL-2B-Instruct, with the published Q8_0 and Q4_K files.

## Result

1. **The default three-token repeat ban damages Q8_0 on all six pages tested.** On the receipt, turning off only the ban
   restores the original model's exact tokens, including 48.04 instead of 36.04.
2. All nine missing default cases ran and ended with EOS. None ran away.
3. The ban also stops the Q4_K loop on `simple_form`, so it cannot simply be removed for every file.
4. **The logits depend on the allocated cache length.** At one length they are bit-identical. At two lengths they differ at every
   step after the prefill, and the text can change.
5. The runtime's image resizing does not by itself explain why Q8_0 misses 0.97 on `simple_form`.

## Defaults

CER against the labels. "Matched" is the first run, with ban and guard off and a cap of 1,024. "Shipped" sets no option except
`CRISPEMBED_QWEN2VL_MAX_PIXELS=1000000`, so **it is not an unset environment**: it still overrides the default of 16,777,216.

| Page | Q8_0 matched | Q8_0 shipped | Q4_K matched | Q4_K shipped |
| --- | --- | --- | --- | --- |
| de_prose | 0.0025 | 0.0086 (first run) | 0.0000 | 0.0037 |
| kafka-211 | 0.0061 | 0.0140 | 0.0088 | 0.0175 |
| economic-67 | 0.0188 | 0.0808 | 0.0331 | 0.0670 |
| table | 0.0000 | 0.1072 | 0.0000 | 0.0350 |
| receipt | 0.0000 | 0.0221 (repeated, same tokens) | 0.0246 | 0.0491 |
| simple_form | 0.3968 | 0.4049 (first run) | 14.5668, no EOS | 0.4494 |

- Except on simple_form, where the original's own text never triggers the ban, shipped Q8_0 gives the original model's
  tokens up to the first one the ban forbids, and leaves them exactly there.
- The errors are plausible wrong values. On table, Q8_0 loses the totals 549,90 and 193,50 and turns "14 Tagen" into "15 days" in the
  English sentence. Q4_K writes 559,80 for 549,90. On the receipt, Q4_K writes 84.07 for 48.07.
- en_prose and freiligrath-46 were not run, because the ban forbids none of their matched tokens.

### Receipt, Q8_0, only the ban changed

Same grid (40x32), cap, guard, threads (4) and 2,393 cache slots.

| `CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM` | CER | Tokens | Stop | Amounts readable as N.NN | Changed |
| --- | --- | --- | --- | --- | --- |
| unset (3) | 0.0221 | 212 | EOS | 6 of 10, one of them wrong | 48.04 → 36.04, 48.07 → "$48 07", $524.14 → "$524 14", $36.69 → "$36 69", $587.04 → "$ 587 04" |
| 0 | 0.0000 | 203, the original's | EOS | 10 of 10 | none |

Zero does disable the ban in the source: the variable is read as an integer, and a length of 1 or less bans nothing.

### simple_form, one setting changed from matched

| Setting | Q8_0 | Q4_K |
| --- | --- | --- |
| matched | 0.3968, EOS | 14.5668, 1,024-token cap |
| ban 3 | 0.4049, EOS | 0.4494, EOS |
| guard 200 | 0.3968, EOS | 3.1984, stopped by the guard after 269 tokens |
| prompt "Read this text." | 0.4332, EOS | 0.4130, EOS |

- The original model has 0.3846, so most of the error on this page is not from the runtime.
- The Q4_K loop is fragile: the ban, the other prompt, or the original processor's pixels each avoid it.

### Truly unset environment

simple_form with no variables and no arguments gives the same tokens as shipped for both files. The image has 143,000 pixels, below
either limit, so the grid (20x28), the 2,213 cache slots (242 MB) and the peak memory (4.62 GB and 3.21 GB) do not change.
**This says nothing about large pages.** There the default limit keeps far more pixels, and that was not run.

## Cache length

| File, page | Slots | Same slots, repeated or forced | Other slots: largest logit change | Effect on the text |
| --- | --- | --- | --- | --- |
| Q8_0 receipt | 1,369 / 548 | bit-identical | 0.75 | none |
| Q8_0 table | 2,011 / 1,232 | bit-identical | 0.52 | leaves the original at token 58 / **all 245 tokens equal** |
| Q4_K receipt | 1,369 / 548 | bit-identical | 1.50 | CER 0.0246 / **0.2383**, item quantities lost |

- Nine comparisons at one length are identical at every position. Six at two lengths agree only on the prefill. Slot counts are from the logs.
- This explains the score differences between free and forced runs in NATIVE.md. The Q8_0 difference on table there is a cache-length
  effect. On kafka-211 it is probably one too: with 3,048 slots Q8_0 follows the original past token 146.
- A cap set by the user changes the cache length, so it can change text well before the cap is reached.
- Likely mechanism, from the source: from 512 slots, ggml divides the *allocated* slots among the threads and adds partial sums. The merge
  looks mathematically correct, so this would be rounding, amplified by later layers. The run does not prove it. The
  thread count was not varied, and a shift of 1.5 is large enough to deserve its own check.

## Preprocessing on simple_form

Original model in float32 on the CPU, same 52 reference tokens, prompt, mask and grid. It reproduced all 52.
The native patches have the same shape and order: swapping rows and columns raises the mean difference from 0.06 to 7.01 levels of 255.
"Original pixels" for the native files means an image already resized as the original processor does. Those patches match to rounding.

| Compared | Lowest cosine | Positions below 0.97 | Changed choices |
| --- | --- | --- | --- |
| Original model: original vs native pixels | 0.9954 | none | 3 |
| Q8_0 on native pixels vs original | 0.9380 | 31, 38 | 3 |
| Q8_0 on original pixels vs original | 0.9661 | 38 | 1 |
| Q8_0 vs original, both on native pixels | 0.9264 | 31, 38 | 5 |
| Q4_K on native / original pixels vs original | 0.5842 / 0.5947 | 42 / 43 positions | 5 / 5 |

- The resizing makes Q8_0 worse, mainly at position 31, but position 38 misses 0.97 even with the original pixels. With original pixels
  the Q8_0 text has the same CER as before, 0.3968.
- The rest combines quantization, ggml kernels and the F16 cache. This run cannot separate them.
- For Q4_K the pixels hardly matter.

## Provenance

- Private Kaggle CPU kernel `crispembed-qwen3vl-defaults-cpu-1222`, version 1, sent 17:19:52 UTC, seen complete 18:29:44 UTC. The worker took 4,140 s of
  a 5,400 s limit. One dispatch, no retry, no GPU. The build had 2 ccache hits and 201 misses.
- Public base `cb5f1d3b7`, ggml `78f79429f`, lane files from `0727dad1d`. CLI, weights and images have the same SHA-256 as in the first
  run, and so has the CPU model. The repeated receipt gave the same tokens and text.
- 42 of 42 cases ran, with no errors. The checker's two notes are the shorter-cache runs that differ from the first run, as reported above.
- `defaults.json` has token IDs, hashes, scores and edits, not full texts. Raw rows and logs are in `qwen3vl6-out` beside the worktree.
  The logit dumps were not kept.

```bash
D=tests/results/ocr-portfolio/qwen3vl/20261222/defaults
python $D/cases.py                                             # print the tables
python $D/cases.py --check defaults.jsonl                      # coverage and settings
python $D/cases.py --reduce defaults.jsonl receipt.json PAGES  # rebuild defaults.json
PYTHONNOUSERSITE=1 python -m unittest discover -s $D
```

## Missing evidence

1. The default pixel limit on the six large pages: time and memory need a larger budget.
2. The ban as the only change on table, kafka-211, economic-67 and de_prose. There the evidence is the exact change point, not an A/B.
3. One cache length with 1 and 4 threads, to test the mechanism above.
4. An F16 or F32 file on simple_form, to separate quantization from the runtime. None is among the published files used here.
5. More pages. These are single pages, mostly clean.

## Next step

**Recommended to the coordinator: turn the ban off by default for Qwen3-VL 2B Q8_0**, after an A/B on a larger set that includes repetitive
pages. Keep the repetition guard on: it was harmless to Q8_0 on simple_form and stops a loop before the token cap does.
Keep the ban available for Q4_K until its loop has another remedy. Until then, use Q8_0 with
`CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM=0` for receipts, tables and forms.

## Blockers

- The ban default and the cache handling are shared runtime code, so both need the coordinator. Nothing was changed here.
- The dispatch for this task is used.
