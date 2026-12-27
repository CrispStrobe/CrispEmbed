# Nuqta 0.8B vision block 0 through generation

**Leave the optional vision switches off.** More precise attention
lowered the peak difference at block 0 on all three crops. At block
11 the peak fell on two and rose on the invoice. The merger's peak
rose on all three, and all nine runs preserved the original token IDs.
The marked line still has ت in place of ث.

The [results](propagation.json) use the saved [operator runs](operators.md)
and [original F32 model](history.md). We replaced just the first vision
block's output in the original network with the native result computed
from the original embedding. Each trial changed one boundary. All later
blocks, the merger, and greedy decoding used the original eager F32
model. This isolates the consequences of the first block's arithmetic.
It does not resolve the outstanding full-graph calibration failures.

## Measurements

These are maximum absolute differences from the unmodified original.
Each cell lists **default / cascade normalization / precise attention**.
All values are in millionths except block 11, which uses absolute units.
The last column takes the maximum over every score row through EOS.

| Crop | Block 0 × 10⁶ | Block 11 | Merger × 10⁶ | Scores × 10⁶ |
|---|---:|---:|---:|---:|
| Printed | 3.58 / 3.34 / 2.98 | 0.01782 / 0.00375 / 0.01331 | 14.78 / 15.50 / 22.17 | 22.65 / 24.56 / 21.82 |
| Diacritics | 3.93 / 4.89 / 3.34 | 0.01868 / 0.00891 / 0.01355 | 5.48 / 9.30 / 9.30 | 27.66 / 28.61 / 30.52 |
| Invoice | 4.05 / 2.62 / 3.93 | 0.00473 / 0.00647 / 0.00537 | 2.86 / 3.81 / 4.53 | 26.70 / 23.84 / 22.65 |

Peak error at block 11 alone was a poor predictor of the effect on
token scores. For example, cascade normalization lowered the printed
block 11 peak by about 79% while increasing the worst score error.
All 162 score rows across the nine trials had global cosine above
0.99999999999. The largest score error with precise attention on the
marked line occurred at decision 2 (zero-based), after prefill.

## Replay

Follow the [operator instructions](operators.md#reproduce-the-comparison)
through the three vision variants. Keep the native raw arrays, logs
and original tap manifest. Use the same CPU backend and versions as
the original capture and a fresh output directory for each crop.
The [replay](../../../../../tools/nuqta_ocr_propagate.py) at `d985d021f`
checks every unmodified vision layer, the merger, the processor inputs
and the generated scores against their original tensor hashes. It
rejects changed source pixels. The three crops require no resizing.

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
for name in printed marks invoice; do
  dir="$OUT/$name"
  image="$panel/$name.png"
  if [[ $name == printed ]]; then image=tests/regression/images/cc0/arabic_printed_line.png; fi
  python3 tools/nuqta_ocr_propagate.py "$dir" "$image" "$MODEL" "$dir" \
    --save "$dir/propagated" > "$dir/propagation-report.json"
done
```

The operator report rechecks the native arrays against their diff log.
For each crop and mode, the log and block 0 hashes also matched the
previous operator trial. The native block was injected again for each
fresh generation. If a token changes, the comparison includes the
first different decision and stops comparing subsequent scores because
the two histories have diverged.

A separate CPU job reopened all 12 saved NPZ files and checked the
93 original arrays against the original tap manifests. It recomputed
all 279 trial comparisons, including 162 generated score rows, from
the saved F32 arrays. All hashes, score argmaxes and numerical checks
agreed. This checks the recorded run on three development crops. It
provides no held-out page estimate.
