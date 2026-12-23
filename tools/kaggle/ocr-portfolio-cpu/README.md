# Hosted OCR portfolio replay

See [results and interpretation](../../../docs/ocr-portfolio-status.md).
Use a private CPU script with internet access. Copy `portfolio.py` and
`kernel-metadata.template.json` into a temporary upload folder. Rename the
metadata to `kernel-metadata.json`, substitute the account locally and
give each shard a distinct ID and title. Keep `code_file` as `portfolio.py`
and `enable_gpu` false. Set `SHARD` in the copy, then use
`kaggle kernels push -p <folder>`. No credentials belong in the source.
The first two runs used the optional compiler cache dataset. Remove it
from the array when unavailable. The `pages`, `legacy`, `upstream`,
`granite*`, `grid*`, `public*`, `intern*` and `dash*` shards need the
`crispembed-vlm-parity-pages` dataset with the six hashes in
[the original panel](../../../tests/results/vlm-runtime-panel-20261220.json).

| SHARD | Scope |
|---|---|
| portfolio | Original 35 manifest cases |
| precision | Archived references and tensor storage, 37 variants |
| recheck / consent | Historical detector retry / nine restricted probes |
| aliases / extended | Corrected pipeline, auxiliary models and additional VLMs |
| remaining | Texo-Distill Q8, InternVL2-1B Q8 and two Unlimited-OCR-2 variants |
| paddle | Default, position-only and four combined compatibility switches on five files |
| ovis / ovis3 | Plain Ovis pipeline and old FireRed files / OvisOCR3 reconstruction only |
| lines / recoder / fast | Best source, controlled decoder settings, fast source and selected corrected cases |
| recoded / repaired | CJK code composition and TeleOCR retry / Pix2Struct input and decoder controls and German short line |
| mixed | Restore selected original matrices in Q8 files, never publish the products |
| paired | Compare Q8, the restored group and original F16 on two inputs each |
| restore4 | Restore Q8_0 and K types within Q4_K files. This historical control misses the Q4_0 fallback and selects zero Granite tensors |
| restore40 | Include Q4_0 for TrOCR and Granite. Also test the Granite projector together with the vision tower |
| pages | Six fixed pages per model, four CPU threads, 1,024 generated tokens, 1,000 seconds per page |
| legacy / upstream | PaddleOCR-VL 0.9 and 1.6 Q8 and Q4_K with default positions / interpolated positions. The latter adds 1.6 F16 for comparison with pages |
| granite8 / granite4 / granite16 | Granite Vision Q8_0 / Q4_K / F16, nearest and bicubic on English and German prose. Keep transcripts private |
| grid8 / grid4 / grid16 | Same files and prose inputs with the thumbnail, local tiles, feature unpadding and newline embeddings |
| gridprint / gridlayout | Granite F16 on German Antiqua and degraded print / English form and table. Record ordered CER and word counts with multiplicity |
| gridmixprint / gridmixlayout | Same four pages with F16 vision and projector, Q8 attention and final block, Q6_K down projections and Q4_K elsewhere |
| torchprose / torchprint / torchlayout | Published Granite Q8 with native Torch-compatible resize on the same six pages |
| publicprose / publicprint / publiclayout | Published Granite Q8 with F16 vision and projector on the same six pages. Leave grid selection at the runtime default and check the file digest |
| gridmixprose | Same mixed decoder on German and English prose |
| internchat | InternVL2.5 2B Q8 on English prose and German Antiqua. Add the source chat prompt, then Pillow resizing, then greedy decoding |
| internpages | Apply all three switches to the four remaining pages |
| intern4 | Apply all three switches to the six-page Q4_K alias |
| internblock | Same Q4_K and preprocessing, with the three-token repetition ban enabled |
| internform / interntable | Run F16 and three Q4_K controls with F16 vision, attention or down projections separately. Use the same greedy settings as intern4 |
| internfull / internvision | The four prose and historical pages with F16 / Q4_K plus restored F16 vision. The final suffix identifies the arm, including full F16 |
| internexactform / internexacttable | Published F16 with exact GELU and full F32 computation on the long form / invoice |
| requant | Build Q4_K from original F16 with the current quantizer and again with F16 encoder overrides. Record tensor types, hashes, stage results and paired decodes |
| holdout | Published PaddleOCR-VL Q8 and Q4_K on two additional language samples, a form and a receipt. Compare default and interpolated positions |
| dash | Unlimited OCR 2 Q8-sh16 on English prose. Compare 16-token prefixes, full fast output and the clean output mode |
| dashprint / dashlayout | Fast decoder with clean output on the three German pages / form and table |

The runner checks out a specific code revision per experiment. The
historical shards intentionally preserve old failures. Set the revision
in the relevant branch to a new public commit to test a fix. Manifest
entries tracking main may move. Preserve the resolved model revisions
when repeating them. Run `inventory.py` from the checkout for a fresh
metadata-only inventory. Use `python inventory.py --check > registry-pins.json`
to compare each hosted URL in the OCR inventory with its entry in
`model_hashes.h` and the Hub LFS SHA-256 at the requested revision.
Local and external entries are listed separately. A missing file, digest
or pin fails the check. This does not exercise the native loader.

License settings start empty. In the private copy only, map exact case
names in `ACCEPTED` to the corresponding loader key in `worker` after
the operator accepts those terms for the intended use. Each case runs
in a new process. Verify the rendered names before upload. A blocked
loader is recorded separately from an accuracy failure.

## Collection

Monitor status and heartbeat output with the Kaggle CLI. Download only
the top-level logs and JSON files, including `index.jsonl`, into separate
folders. Omit the large model and reference files on constrained links.
Compare the index with the selected cases. A completed kernel can have
failed, skipped, blank or timed-out cases.

```sh
python -m pip install rapidfuzz==3.14.3
python test_collect.py
python collect.py portfolio portfolio.json
python collect.py lines lines.json --mode samples
python collect.py pages pages.json --mode samples
python collect.py legacy legacy.json --mode samples
python collect.py upstream upstream.json --mode samples
python collect.py restore4 restore4.json --mode controls
python collect.py restore4 paired4.json --mode samples
python collect.py restore40 restore40.json --mode controls
python collect.py restore40 paired40.json --mode samples
python collect.py requant requant.json --mode controls
python collect.py requant requant-text.json --mode samples
for s in grid8 grid4 grid16 gridprint gridlayout gridmixprint gridmixlayout gridmixprose \
    internchat internpages intern4 internblock internform interntable internfull internvision \
    internexactform internexacttable holdout dash dashprint dashlayout; do
    python collect.py "$s" "$s.json" --mode samples
done
python collect.py mixed mixed.json --mode controls
python collect.py english easyocr.json --mode easyocr
python coverage.py
python test_profiles.py
```

To compare the published Granite default against the earlier F16 and
mixed controls, retain the JSONL records and per-page logs in the nine
shard directories named in `granite_panel.py`. Place the six original
UTF-8 transcripts in `layout-gold/` under the same root. Run
`python granite_panel.py ROOT granite-panel.json`. This checks the old
scores, input hashes on the new run, grid geometry and complete coverage.
The census heading check flags consecutive labels with no text between
them. It cannot certify which words belong to each column.

Run `coverage.py` after saving the reduced scorecards under
`tests/results/ocr-portfolio/`. It joins the checked-in series by exact
GGUF filename, keeping default and interpolated results separate.
It also writes `profiles.json` for the opt-in page tests. These require
matching filenames and revisions across shards. The mean is blank for
partial panels, timeouts and missing outputs.
It writes the alternatives to `control-pages.json` separately to keep
diagnostic files and decoding settings out of the published alias index.
Use the default mode for indexed case logs. Use samples for page and
line JSONL records, and controls for individual stage logs from mixed
or extracted CI artifacts. Zero regions and empty text have no scored
edit count. Report these as missing outputs. Counts refer to distinct
printed labels. Look at per-stage errors and decoded IDs even on a
successful process exit. Do not mix the original and rebaked references.

The CI replays live in [tools/ci-heavy](../../ci-heavy/). Qwen3-VL
supports `--firered` for the upstream FireRed Markdown prompt and
`--controls` for selective F16 substitutions. OMR supports `--controls`.
These runs write diagnostic dumps to temporary job artifacts. Retain
the source revisions and paired scores before those artifacts expire.

Run `internvl25_2b_compare.py --max-new-tokens 96 --jobs 3` on a hosted
CPU runner for the published files. Add `--variants f16,f32 --gelu-arms
erf --precision-modes f32` for the conversion control. For paired F16
comparisons on one bake add `--variants f16 --gelu-arms tanh,erf
--precision-modes legacy,f32` to the base command. Use
`python collect.py <artifact-directory> stages.json --mode internvl`
on the extracted report. The reducer checks every named stage against
the upstream tensor inventory. The large raw reference stays in scratch.

For the separate page analysis, put the original `table.txt` and
`real_en-form-economic-journal-67.txt` from the page dataset under
`<root>/layout-gold/` alongside the downloaded shard directories.
Run `python layout.py <root> layout.json`. This checks the original
text hashes and CER before counting digit edits and removing Markdown
separators on the invoice. Preserve the normalized transcript logs.

For retained artifacts, place each original ZIP at
`<root>/<run-id>/refs.zip`. Run `python reference_index.py <root>` to
stream checksums and tensor counts, or add
`--check ../../../tests/results/ocr-portfolio/reference-index.json` to
validate against the recorded runs. The tool reads the archives in
place without extracting weight files or uploading references.

Use `granite_panel.py ROOT granite-torch-panel.json --torch` to compare
the three torch shards with the frozen public Q8 baseline. The pinned
test commit enabled the new resize by default. On current main, set
`CRISPEMBED_GRANITE_TORCH_RESIZE=1` to reproduce it. The same
historical controls and labels are required. Run `granite_tiles.py` with
the page dataset to compare both resize paths with the original fast
processor on the panel and fox. This check needs no model weights.

To isolate decoding on Linux with the pinned ggml submodule, run
`python tools/kaggle/ocr-portfolio-cpu/granite_decode.py PAGES tests/results/ocr-portfolio/granite-tiles.json decode.json`
from the repository root with g++, NumPy and Pillow. PAGES holds the six
original images. The script checks the input and both archived tensor
hashes before comparing stb_image with Pillow. No weights are needed.

### OvisOCR3 final normalization

Run `ovis_norm.py` as a private CPU script with internet access and no
input datasets. The worker uses the pinned Space paper and verifies the
F16 conversion. It writes the layer 23 and norm arrays to temporary
storage. Retain `paper.log`, `page-report.json` and `norm-report.json`.
Check `original_rc` and `prefill_pass` even if Kaggle marks the script
complete. A completed diagnosis can include a failed parity check.
The three comparisons use the existing elementwise budget in
`tests/qwen35_parity.h`. The same-input control uses native layer 23
states in the original Python module.

Set `DECODER_PROBES = True` in the private copy to repeat prefill with
Python embeddings, Python block outputs and higher-precision RMS sums.
The temporary worker resets graph state before each run and restores
the default settings before generation. Collect the three files above
in one folder. Run `python ovis_probe_results.py FOLDER decoder.csv`
from this directory. The reducer checks the original prompt, processor
outputs and completion digest, and requires every expected control.
Only the baseline generates text.

For the visual controls set `VISION_PROBES = True` and leave
`DECODER_PROBES = False`. Keep the same three files. Run
`python ovis_probe_results.py --vision FOLDER vision.csv`. The adjacent
JSON file records differing scalar values by modality and the original
normalization result. The CSV replacement labels `visual` and `text`
indicate which rows came from Python. `blockN` starts the native vision
tower at block N with Python states. Block 12 denotes the merger alone.
These changes apply only to the worker's temporary checkout.

For the block 11 controls enable only `BLOCK_PROBES` and run
`python ovis_probe_results.py --block FOLDER block11.csv`. The expanded
reference includes nine additional vision tensors per Python backend.
Each control starts from Python block 10 output. `block11` keeps native
arithmetic throughout the block. `isolated` substitutes each Python
result immediately after measuring the corresponding operation. Other
labels replace one result only. `pooled` precedes the attention output
projection and `attention` follows it. The reducer checks every stage
through the replacement against the unmodified block and requires
exact output reconstruction in the isolated case. `native` is the
original full pipeline with no injected states.

### Granite full-page source comparison

Run `granite_source.py` as a private CPU script separately for
`real_en-form-economic-journal-67.jpg` and
`real_de-degraded-freiligrath-46.jpg`. Set `PAGE` in the submitted copies.
For the JPEG comparison set `JPEG_PANEL = True` on degraded print with
`TORCH_RESIZE = False` and `PIXELS = False`. The worker runs all four
decoder and resize combinations against a single bake. Save the four
directories under `ROOT/granitejpeg/`. Use the same labels and tokenizer
described below. Run `python granite_compare.py ROOT tests/results/ocr-portfolio --jpeg`
with the archived decoder and source receipts present. The reducer checks
each RGB digest, decoder label, prompt, source completion and EOS.

Run the degraded print case again with `PIXELS = True` to inject the
normalized reference tiles after the native resize. Run it independently
with `TORCH_RESIZE = True` and `PIXELS = False` for the native resize
control. Use the same page
dataset as the grid workers. For the recovery test use
`fox.png`, which comes from Git. Keep the weights and transient reference
GGUF on the worker. The script runs independent greedy generations. A
completed kernel can preserve a failing native result for investigation.

Save `source.json`, `native.txt` and `status.json` under `sourceform/`,
`sourceprint/`, `sourcepixels/`, `sourcenative/` and `sourcefallback/` respectively. Under that same root,
place the original page labels in `grid-compare/` and IBM revision
`bf66a8244401a8e26d2ff429aa82df8550a289e5`'s tokenizer in
`granite-tokens/tokenizer.json`. With RapidFuzz and tokenizers installed,
run `python granite_compare.py ROOT tests/results/ocr-portfolio`. Only
compare logits through the first different token. Later predictions
condition on different histories. Check the strict exit code separately
from page edits.

### Checking public aliases on a CPU worker

Set `REV` to a public CrispEmbed commit and `ALIASES` to a space-separated
list in a private copy of `registry_smoke.py`. Run with Internet enabled.
Each alias gets an empty cache. The script checks the CLI listing, download,
SHA-256 pin and identical fox output offline. It separately checks the
visible sentence and five digits, allowing Granite document tags, variable whitespace and
Unlimited OCR 2 coordinate markup. Retain the raw `registry.json` output.

For an offline handoff to a publisher, `prepare_precision.py` runs the same
conversion as `tools/ci-heavy/ocr_precision_publish.py`. Set `MODEL` to
`granite` or `internvl` and retain the tested conversion commit. Keep the
kernel private and credential-free. Verify source revision, filenames, byte
counts and SHA-256 against the conversion report on the receiving host before
publication. The publisher checks the parent revision and reads back the new
files from a fresh cache. After publication, the manual
`ocr-precision-verify.yml` workflow checks both versioned receipts against
the public metadata, CLI pins and a fresh download. It has read access only.
