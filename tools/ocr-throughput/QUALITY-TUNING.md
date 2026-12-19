# Quality-constrained OCR development tuning

`select_profile.py` consumes the **v1** `summary.json` and `records.jsonl` output
of `benchmark.py`. It ranks repeated configurations by median complete page
throughput, not raw request rate. It does not modify server or default settings.
The selector requires the same source, model revision (and optional checked
model-file digest), hardware/backend, manifest/page identities, prompt, token
limit, timeout, warmup count, input bytes and gold text. Every selected page
must have independent gold, a class and reported terminal `stop`, no truncation,
error or unexpected empty output; exact Unicode CER must be <=3% per page
and by default cannot regress by more than 0.5 percentage points versus baseline.
Blank gold is only eligible with explicit blank allowance. A failed repeat
invalidates that whole profile. At least 3 repeats by default (minimum 2), and
all repeat histories are kept. Optionally enforce a measured peak GPU memory cap
(`--max-vram-mib`); missing telemetry fails this gate. Backend metadata is
caller-supplied; do not treat it as independent device attestation.

```sh
python tools/ocr-throughput/select_profile.py \
  trials/baseline-0 trials/fixed-4-0 trials/fixed-4-1 trials/fixed-4-2
```

`tune_local.py` generates a bounded fixed/adaptive sweep, dry-run by default, for
an already-running **loopback** `/v1` OCR server. It first runs and qualifies a
serial baseline, then interleaves candidate repetitions, retains all receipts
and only ranks on a completed budget. No model or server launch, paid jobs,
remote endpoint, or cloud upload. In GPU Jobs run it *inside* the authorized
container against its local server; it does not provision jobs. Runtime identity
and prompt are explicit; supply model file/hash when possible. Use a held-out
panel after choosing a development profile; do not tune on test pages. Example
(dry-run, append `--execute` only on your own resident server):

```sh
python tools/ocr-throughput/tune_local.py dev-gold.jsonl trial-output \
  --model paddleocr-vl-1.8 --model-revision YOUR_PIN \
  --source-revision YOUR_BUILD_PIN --backend crispembed-cuda \
  --hardware YOUR_GPU_DESCRIPTION --limit 100 --windows 1,2,4,8,16,32 \
  --repeats 3 --adaptive --budget-s 1800 --gpu-device 0
```

Only text OCR/page/chat results with a complete terminal finish reason are
eligible today. **Current CrispEmbed server infers stop from a step cap; it does
not expose actual EOS.** Native candidate recommendation fails closed until an
explicit `completion_evidence: verified_eos` is available. The benchmark can
still report its step-cap heuristic and timing; this is not EOS proof. Do not select full structured parser throughput solely using
this selector: geometry, regions, reading order, tables and formula gates are
separate, and current pipeline finish status is not sufficient. Record all-in
and warm timings separately; selection ranks warm valid pages/s. Even a win on
this development panel is **not** release, consumer, GPU or quality promotion.

Run unit tests with `python -m unittest discover -s tools/ocr-throughput -p
"test_*profile.py"` and `python -m unittest discover -s tools/ocr-throughput -p
"test_tune_local.py"` from repository root.
