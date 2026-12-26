# Lector precision evidence, 26 December 2026

**Require human review for Fraktur.** See the [scan comparison](#mannheim-fraktur-scans).
On synthetic pages 4B Q8_0 matched the original
4B transcription on both synthetic pages, including the line break. F16
also matched. Both published Q4_K variants added a blank line on one page.
Keep the existing Hub files, explicit gates and shipping defaults unchanged.
No variant passed every strict stage comparison.

## What was measured

The publication fixture contains “In principio erat Verbum.” The second
fixture uses two lines of DejaVu Serif on a 512 × 512 page.

```text
Die Weiſheit Gottes.
In ſæcula ſæculorum.
```

All six variants matched the single-line Latin page. On the second page the
original 4B model retained all three long s characters. The original 2B model
returned “Die Weisheit Gottes. In fæcula fæculorum.” Its own output was
already wrong for a diplomatic transcription. These fixtures cannot establish
accuracy on manuscript hands, Fraktur, incunabula, abbreviations or notes.

The table reports the lowest vocabulary-logit cosine over both pages with
the Python prefix held fixed at every token through EOS. The free generation
column counts exact matches of token IDs, raw UTF-8 and EOS. Row cosines
and strict failure counts include the original failed comparisons.

| Published variant | Minimum logit cosine | Exact free generation | Worst intermediate row | Failed strict comparisons |
|---|---:|---:|---:|---:|
| 2B F16 | 0.999277 | 2/2 | −0.106360 | 398/404 |
| 2B Q8_0 | 0.999117 | 2/2 | −0.920863 | 400/404 |
| 2B Q4_K | 0.972592 | 1/2 | −0.999886 | 391/395 |
| 4B F16 | 0.999665 | 2/2 | −0.999972 | 500/508 |
| 4B Q8_0 | 0.999460 | 2/2 | −0.999995 | 504/508 |
| 4B Q4_K | 0.976873 | 1/2 | −0.999952 | 492/496 |

All six cleared the [final-output cosine thresholds](precision-acceptance.md)
on the two frozen examples. The stricter output check caught two changed
transcriptions. Free-generation logit comparisons stop at the first differing
choice, inclusive. The teacher-forced decoder continues against the original
prefix. Each row in the receipts retains its scope. The isolated head receives
the original final normalized hidden row. It is a diagnostic only.

Pixels and grid were exact. The first strict failure in the published
variants was the vision embedding. In the 2B F16 second page the maximum
absolute error there was 0.05106 with global cosine 0.999997. For 2B Q4_K
the step-1 layer-0 recurrent cache had row minimum −0.999886 and global
cosine 0.998451. The full tensor score can conceal large local differences.
The strict minimum cosine of 0.99999 and absolute budget of 0.002 remain
unchanged. Strict counts include the isolated projection and aligned free
logits, so denominators differ after a split.

## Which matrices to investigate

- **4B.** The ordinary graph selected token 271 (two newlines) at zero-based
  step 7. Python and the teacher-forced diagnostic decoder selected 198
  (one newline). Restoring full-attention projections to Q8_0 fixed both
  free readings and retained both teacher-forced token sequences. This was
  the smallest successful change tested, adding 146,800,640 bytes (140 MiB).
  Restoring just the tied embedding or the delta QKV matrices also worked
  at higher cost. F16 recurrent gates or F16 vision alone did not.
- **2B.** At step 6 Python selected 733 over 271 by 0.125 logits in the
  paired run. Q4_K selected 271. None of five single-group changes restored
  the reading. Q8_0 for the tied input/output matrix plus full-attention
  projections added 298,319,872 bytes (284.5 MiB). The graph then selected
  733 but the diagnostic decoder still selected 271. Step-6 teacher-forced
  logit RMS error fell from 0.31737 to 0.21854. The same-input head cosine
  rose from 0.996084 to 0.999975. Recheck both execution paths before
  adopting a recipe.

The last matching quantizer rule wins. For the 4B candidate append
`--tensor-type 'l.layers.*.self_attn.*_proj.weight=q8_0'` to the registered
Q4_K recipe. For the 2B experiment also replace the embedding override with
`--tensor-type 'l.embed_tokens.weight=q8_0'`. Candidate GGUF files stayed
on the runners. Neither experiment justifies a new default.

## Reproduction and limits

The [2B capture](https://github.com/CrispStrobe/CrispEmbed/tree/e798619f3964ffec28f1f5d9e7d57cee27cd896c/tools/ci-heavy)
used pinned upstream BF16 checkpoints, Transformers 5.5.4 eager CPU, the
official prompts, disabled thinking and greedy decoding with a 64-token cap.
Both originals reached EOS. The portable native build used four threads,
`GGML_NATIVE=OFF` and `CRISPEMBED_NATIVE=OFF`. The [test harness](https://github.com/CrispStrobe/CrispEmbed/blob/e798619f3964ffec28f1f5d9e7d57cee27cd896c/tests/lector_diff.cpp)
observes preprocessing, vision blocks, merger, decoder inputs, every layer,
norm, caches, logits and public recognition. The weights and raw reference
arrays stayed off Git. The receipts retain digests, results and failed budgets.

- [Initial run](https://github.com/CrispStrobe/CrispEmbed/actions/runs/51904515258)
  produced the [2B comparisons](../tests/results/lector/lector-2b-v1/portable.json).
  The [incomplete 4B attempt](../tests/results/lector/lector-4b-v2/incomplete.json)
  stopped after decoder inputs. A 2,560 × 248,320 tied projection exceeds
  the 512 Mi-element guard for the diagnostic F32 materialization.
- [Bounded 4B run](https://github.com/CrispStrobe/CrispEmbed/actions/runs/51913228489)
  used [256-row tiles](https://github.com/CrispStrobe/CrispEmbed/blob/3e10201fb4cdd6548d9b2e1957ba0b229fd4de79/tests/lector_diff.cpp)
  for that projection and checked the unchanged graph with its observer
  detached. All [16 measurements](../tests/results/lector/lector-4b-v2/portable.json)
  completed. The run failed on real output differences.
- The [first expanded 2B capture](https://github.com/CrispStrobe/CrispEmbed/actions/runs/51910768285)
  stopped at a [different reference digest](../tests/results/lector/lector-2b-v1/cross-worker.json).
  The [paired follow-up](https://github.com/CrispStrobe/CrispEmbed/actions/runs/51911329024)
  used the identical portable binaries. Its [step-6 probes](../tests/results/lector/lector-2b-v1/step6.json)
  reproduced the original step-1 capture byte for byte on the same worker.
  BF16 scores differed across workers despite identical decoded text.
  The cross-worker check failed and remains recorded. The repeated 4B
  reference also differed across workers. Compare recipes within each run.

Run `python tests/test_lector_precision_receipts.py` to validate the recorded
evidence offline. The test checks completeness and internal consistency.
A passing receipt test leaves each recorded model verdict intact. In each
result, `final_pass` covers the cosine thresholds and the free output.
Check `teacher_mismatches` separately. Native status 3 records strict
numerical failures with exact free output. Status 1 records output drift.

## Mannheim Fraktur scans

The [native run](https://github.com/CrispStrobe/CrispEmbed/actions/runs/51942593411)
used the same three five-line crops for each 4B recipe. It verified the
published files and reproduced the earlier mixed GGUF byte for byte.
The [readings](../tests/results/lector/lector-4b-v2/fraktur.json) retain
all targets and raw output. All nine calls reached EOS. All returned one
line. A successful stop alone cannot establish completeness.

| 4B recipe | 1820 edits | 1829 edits | 1841 edits | Total edits / NFC characters | CER |
|---|---:|---:|---:|---:|---:|
| Q8_0 | 199 | 70 | 70 | 339 / 852 | 39.79% |
| Q4_K | 199 | 73 | 70 | 342 / 852 | 40.14% |
| Q4_K with Q8_0 full attention | 199 | 71 | 70 | 340 / 852 | 39.91% |

Count insertions, deletions and substitutions including line breaks, long ſ,
combining marks after NFC and punctuation. Each recipe read only the second
line in 1820, duplicated a phrase in 1829 and omitted the final line in 1841.
Two fewer edits on one crop cannot justify replacing Q4_K or spending the
extra 140 MiB. Keep the existing defaults. Compare line recognition on the
same images next. Three newspaper excerpts do not establish accuracy on
manuscripts, early Latin printing or full newspaper layouts. Training overlap
is unknown.

Use `--expected-lines 5` with `tools/historical_ocr.py` when each supplied
crop has five nonblank lines. A difference flags review, as do adjacent
copies of 6–32 words even without an expected count. Legitimate refrains
may trigger this warning. The client preserves raw text, including repeats.

### Reproduce

Use the [pinned scan manifest and runner](https://github.com/CrispStrobe/CrispEmbed/tree/b43360346071927c0bf3024ea1edc9651dc7924c/tools/ci-heavy)
and [workflow](https://github.com/CrispStrobe/CrispEmbed/blob/b43360346071927c0bf3024ea1edc9651dc7924c/.github/workflows/lector-fraktur.yml).
The [Mannheim ground truth](https://github.com/UB-Mannheim/reichsanzeiger-gt/tree/4481981456350ae9ae93bc3eb3740ce9024a4178)
is CC0. Retrieve the scans separately from Mannheim. No images are bundled.
The first region with at least five annotated lines supplies the first five
lines in XML order. Masking and line polygons can affect recognition.
Recompute the reported metrics with `python tests/test_lector_fraktur.py`.
