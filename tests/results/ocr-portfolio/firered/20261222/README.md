# FIX-01 FireRed-OCR handoff, 22 December 2026

Branch `audit/ocr-firered-20261222`, based on `ada385480`. The runtime corrections landed in `d8194c18b`. See the [current publication status](../../../../../docs/ocr-portfolio-status.md#firered-ocr) for versioned replacements.

## Decoder projection trial

The [portable CPU receipt](decoder.json) used the same weight digests and
upstream IDs as the earlier trial. The overlay matches `31b12cb60` with
Windows line endings on nine text inputs. Run `python decoder_check.py`
here to verify the retained results. Use the decoder mode of
`tests/firered_ocr_hosted.py` to rebuild. The worker checked the full tensor
inventory against each override before decoding.

All four runs forced the same histories through EOS with a KV capacity
of 256 on short cases and 1024 on the holdout. Compare minima within this
run. The earlier position trial used different capacity settings.

| Decoder weights | File bytes | Lowest cosine | Positions at or below 0.94 | Argmax changes |
|---|---:|---:|---:|---:|
| Q4_K | 1,587,736,160 | 0.783614 | 369 | 1 |
| Q8 attention only | 1,763,896,928 | 0.814136 | 325 | 1 |
| Q8 feed-forward only | 2,116,218,464 | 0.933788 | 1 | 0 |
| Q8_0 | 2,292,379,232 | 0.994331 | 0 | 0 |

Both mixed files reached EOS on all five free decodes. Q8 attention
changed the sentence. Q8 feed-forward reproduced every ID but failed
at holdout position 152 (zero-based) and saves just 7.7% against Q8_0.
Keep the published Q8 default. These synthetic controls leave real scans open.

## Result

- **FireRed tables are now correct with default settings.** The runtime banned
  repeated trigrams, which corrupts HTML tables. Upstream has no such ban. The ban is
  now off for FireRed only.
- With default settings, F16 and Q8_0 reproduce every upstream token ID in all five
  cases. Q4_K does so in four. In the sentence it adds a line break.
- The original unversioned files are broken. They contain no BPE data and print token IDs.
  The converter that produces correct files was already fixed on main.
- A separate replay verifies the secondary EOS correction below.

| Content correct (upstream IDs exact) | F16 | Q8_0 | Q4_K |
|---|---|---|---|
| Sentence | yes (yes) | yes (yes) | yes (no) |
| Digits | yes (yes) | yes (yes) | yes (yes) |
| Table | yes (yes) | yes (yes) | yes (yes) |
| Formula | yes (yes) | yes (yes) | yes (yes) |
| Holdout page | yes (yes) | yes (yes) | yes (yes) |
| Table, ban set to 3 | **no** (no) | **no** (no) | **no** (no) |
| Holdout page, ban set to 3 | **no** (no) | **no** (no) | **no** (no) |

The holdout page has a title, a paragraph, a table of 13 rows and 5 columns, and a
footer. Its answer is 580 tokens long and repeats 417 trigrams. The image and the
expected text were fixed before the run. All rows use the upstream prompt. The built-in
prompt was run on the sentence only, and all three files read it correctly.

## Changes

`src/qwen2vl_ocr.cpp` recognises FireRed by architecture `qwen3vl` and an exact
`general.name`, ignoring case. New files are named `FireRed-OCR`, the published ones
`FireRed-OCR-Qwen3VL-2B`. File names and the general model type are not used.
`CRISPEMBED_QWEN2VL_NO_REPEAT_NGRAM` still overrides the default, and `3` restores the
old output exactly. A load message reports the value in use.

`models/convert-firered-ocr-to-gguf.py` now always writes the name `FireRed-OCR`. Before,
the name came from the source folder. A hub ID with another name is rejected. The
config and tokenizer cannot tell FireRed from Qwen3-VL-2B, so using this converter on a
local folder declares the model to be FireRed. The converter also rejects malformed
tokenizers and leaves an existing output untouched on failure
([tokenizer.json](tokenizer.json) lists the cases).

Files made with the shared Qwen3-VL converter from a folder with another name are not
recognised. They keep the ban, and need the variable set to `0` or a new conversion.

## Controls

- Sibling: the published Qwen3-VL-2B Q4_K file gives the same IDs by default as with
  the ban set to 3, and different ones with 0. Its default is therefore unchanged. The
  scorer marks its table as wrong only because it accepts HTML tables, not Markdown.
- Published FireRed Q4_K: the default equals 0 and differs from 3, so the old name is
  recognised. The output is still token IDs.
- The three converted files have the same SHA-256 as in the first run. The ban set to 3
  gives the same table text as the first run's default. Only the runtime changed.

## Tokenizer and EOS

The native tokenizer returns the upstream IDs for both prompts and six other texts.
The hardcoded role markup also matches upstream, in all five cases including the image
tokens. Unnormalised (non-NFC) prompts were not tested.

**Secondary stop verified.** Upstream stops at 151645 (`<|im_end|>`) and
151643 (`<|endoftext|>`). The initial synthetic probe printed
`A<|endoftext|>B`. After the FireRed-specific change, the
[real CLI probe](smoke/eos.json) generated IDs 32 and 151643 and printed only
`A`. The [worker report](smoke/report.json) records the source revision and
overlay digests. The 11 overlay files match `d8194c18b` with CRLF for text.
All 22 tests passed, including the sibling and legacy controls. This run
used the real tokenizer and synthetic weights. It did not repeat the five
full-weight cases.

Upstream's configuration also samples (temperature 0.7). Both sides were run greedily.

## Provenance

Source `FireRedTeam/FireRed-OCR` at `7bf5e9d91d3bb6bf91a3b6bc66d163096b696e50`,
Apache-2.0. Two private Kaggle CPU jobs ran, both COMPLETE:

| Evidence | Base | Lane files | Time |
|---|---|---|---|
| [hosted.json](hosted.json), before the fix | `0a538d2a0` | `b585bf61a` | 34 min |
| [hosted-ngram.json](hosted-ngram.json), after | `cb5f1d3b7` | `3203cf78b` | 68 min |

The second job completed all 33 planned CLI runs. Scoring its raw logs again gave the
same results. Raw logs are retained outside the repository, the model files are not.

## Commands

```sh
python tests/test_firered_ocr_conversion.py -v
CRISPEMBED_CLI=build/crispembed FIRERED_TOKENIZER=<upstream files> \
    python tests/test_firered_ocr_conversion.py -v
python tests/firered_ocr_hosted.py prepare <account> <new folder>
kaggle kernels push -p <new folder> -t 5400
```

The suite has 21 tests. All passed on the worker against the patched build, none were
skipped. Locally 19 passed and the two CLI tests were skipped. `FIRERED_TOKENIZER` also
needs a C++ compiler and network access for the upstream prompt.

## Missing evidence

- All images are small, clean and synthetic. Real scans, handwriting and answers
  longer than 580 tokens are untested.
- Without the ban, only the general loop guard stops runaway repetition, after 200
  repeating tokens. No real FireRed output triggered it.
- CPU only. The server and the language bindings load the model through the same code
  but were not run.
- Numerical parity was not repeated. The last F16 receipt passes 39 of 58 stages and
  first fails at `vis_layer_17`.

## Follow-up verification

The coordinator added the secondary stop for FireRed only, including the
legacy name. The converter now passes the model name explicitly to avoid
requiring Windows symlink privileges. These changes postdate the tables
above. Run `python tests/firered_ocr_hosted.py prepare ACCOUNT FOLDER smoke`
to check the tokenizer, synthetic CLI and sibling controls without fetching
the full weights. Check the regression log for skips and the EOS output
for exactly `A`. Run `python tests/test_firered_ocr_receipts.py --smoke OUTPUT_DIR`
to verify the downloaded results.

### Precision before publication

Run `python tests/firered_ocr_hosted.py prepare ACCOUNT FOLDER precision`
and submit the generated private CPU kernel. The upstream greedy run
saves its raw logits in worker scratch. The native CLI consumes that same
prefix at every position, including the final EOS decision. Each row in
`report.json` includes the lowest logit cosine, its position, disagreements
and a visual merger comparison. Require five complete cases and compare
the inventory files with the pinned source. Independent free generation
is covered by the earlier CLI receipt only for identical weight hashes and
unchanged reference IDs.

Only files above the precision bar with those exact decoded controls
are staged as private chunks. Verify all part hashes and the reconstructed
digest before review. No worker credential or Hub upload is needed.

The original files remain for legacy clients. Verify the replacement aliases with an empty cache.
Keep legacy revisions reproducible. The shared converter can skip missing
weight tensors, so audit the full tensor inventory before publication.
