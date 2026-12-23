# FireRed-OCR aliases from a clean cache

One private Kaggle CPU job built public commit `ef5d5f86dd8ed7e3008a97a950e105697b8633cd` without an overlay
and ran the real `crispembed` CLI for `firered-ocr` (Q8_0) and `firered-ocr-f16`. All 91 checks passed on the
first attempt, in 21 minutes including a 463 s build. [receipt.json](receipt.json) holds the result of each check.

| Check, for each alias | Result |
|---|---|
| Registry row: pinned digest, size, Apache-2.0, Hub revision fixed by commit | matches `../hosted-ngram.json` |
| Offline with an empty cache (`--offline`, and `CRISPEMBED_OFFLINE=1`) | exit 1, no downloader call, no file written |
| Old `firered-ocr-q8_0.gguf` already in the cache, offline | not used, exit 1 |
| Transfer delivers a small wrong file | rejected after curl and after wget, exit 1, nothing left in the cache |
| Transfer delivers the real file with one bit changed | rejected in the same way |
| Real download through the CLI, into the same cache as the rejected one | one curl call, SHA-256 and size confirmed outside the CLI |
| Offline replay of digits, table and sentence | IDs and text equal to upstream (22, 108 and 17 tokens) |
| Offline replay of sentence with the built-in prompt | IDs and text equal to the earlier hosted CLI run (18 tokens) |
| Cached file after the replays | same inode, time, size and digest, no downloader call |

An unknown alias and a missing `.gguf` path both exit 1 with `Unknown model` and no downloader call.

## Limits

- Wrong transfers were simulated by replacing `curl` and `wget` with local copies. No wrong file was hosted.
- The worker did not allow a separate network namespace. "No downloader call" means that neither `curl` nor
  `wget`, the only programs the model manager starts, was called. Other network access was not blocked.
- Three small images on one Linux CPU host. This says nothing about wider OCR quality, other platforms or
  release archives, and the times are not a benchmark.
- `firered-ocr-q4k` was not run.

## Repeat

```
python test_consumer.py
python consumer.py prepare FULL_COMMIT "$KAGGLE_ACCOUNT" NEW_FOLDER
kaggle kernels push -p NEW_FOLDER -t 5400
python consumer.py reduce DOWNLOADED_OUTPUT receipt.json
```

The tests need no model, build or network. They also check that ten faulty CLI variants are caught.
