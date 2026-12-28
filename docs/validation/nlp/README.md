# Multilingual GGUF results

See the [eight additional test sets](transfer/README.md) for scores on the released v3 POS taggers, including separate counts after screening training overlap. The original measurements below cover earlier model families.

Each row uses pretokenized surface forms from the indicated UD test split. POS accuracy and attachment scores have task-specific denominators. LAS uses the reduced relation inventory. Entity F1 is token-level. A dash means the test set supplied no corresponding labels.

The panel agreement column counts tokens on a separate precision panel for which POS, relation, head and entity label all match the PyTorch F32 prediction. The UD change count measures tokens with any decoded difference against native F32 of the same size. The last column lists projections kept in F16 during quantization. Biases and distance scores use their recorded storage types. See the [verification checklist](../../nlp-tasklist.md) for limitations.

## Arabic

[padt](ar/ar-eval.jsonl.receipt.json) · 680 sentences · 24,201 tokens · [scores](ar/gold.json) · [changes](ar/changes.json) · [precision](../crisparabic/v2/precision.json)

| GGUF | MiB | POS | UAS | LAS | Entity F1 | Panel agreement | Changed vs F32 on UD | F16 projections |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ar_v2_sm-f32.gguf | 4.02 | 62.47% | 40.04% | 26.27% | — | 171/171 | — | — |
| ar_v2_sm-f16.gguf | 2.01 | 62.48% | 40.03% | 26.27% | — | 171/171 | 21 | — |
| ar_v2_sm-q8_0.gguf | 1.07 | 62.51% | 39.90% | 26.17% | — | 171/171 | 477 | — |
| ar_v2_sm-q4_0.gguf | 0.57 | 61.64% | 39.81% | 25.91% | — | 167/171 | 4,358 | mixer, arc |
| ar_v2_md-f32.gguf | 12.15 | 67.43% | 39.42% | 27.70% | — | 171/171 | — | — |
| ar_v2_md-f16.gguf | 6.08 | 67.43% | 39.44% | 27.71% | — | 171/171 | 15 | — |
| ar_v2_md-q8_0.gguf | 3.24 | 67.47% | 39.46% | 27.70% | — | 171/171 | 278 | arc |
| ar_v2_md-q4_0.gguf | 1.75 | 67.06% | 39.02% | 27.43% | — | 165/171 | 3,433 | mixer, labels |
| ar_v2_lg-f32.gguf | 24.59 | 64.09% | 37.59% | 25.33% | — | 171/171 | — | — |
| ar_v2_lg-f16.gguf | 12.29 | 64.09% | 37.58% | 25.33% | — | 171/171 | 7 | — |
| ar_v2_lg-q8_0.gguf | 6.53 | 64.12% | 37.57% | 25.32% | — | 171/171 | 298 | — |
| ar_v2_lg-q4_0.gguf | 3.47 | 63.66% | 36.78% | 24.83% | — | 169/171 | 3,440 | labels |

## Ancient Greek

[perseus](grc/grc-eval.jsonl.receipt.json) · 1,306 sentences · 20,959 tokens · [scores](grc/gold.json) · [changes](grc/changes.json) · [precision](grc/precision.json)

| GGUF | MiB | POS | UAS | LAS | Entity F1 | Panel agreement | Changed vs F32 on UD | F16 projections |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| grc_v2_sm-f32.gguf | 4.02 | 83.08% | 47.70% | 39.27% | — | 143/143 | — | — |
| grc_v2_sm-f16.gguf | 2.01 | 83.08% | 47.70% | 39.26% | — | 143/143 | 5 | — |
| grc_v2_sm-q8_0.gguf | 1.07 | 83.09% | 47.64% | 39.20% | — | 143/143 | 160 | arc |
| grc_v2_sm-q4_0.gguf | 0.57 | 83.26% | 47.64% | 39.13% | — | 139/143 | 1,463 | mixer, labels, arc |
| grc_v2_md-f32.gguf | 12.15 | 83.14% | 49.64% | 41.00% | — | 143/143 | — | — |
| grc_v2_md-f16.gguf | 6.08 | 83.14% | 49.61% | 40.98% | — | 143/143 | 14 | — |
| grc_v2_md-q8_0.gguf | 3.24 | 83.12% | 49.58% | 40.96% | — | 143/143 | 137 | arc |
| grc_v2_md-q4_0.gguf | 1.76 | 83.16% | 49.47% | 40.78% | — | 142/143 | 1,033 | mixer, labels, arc |
| grc_v2_lg-f32.gguf | 24.59 | 84.43% | 51.78% | 43.21% | — | 143/143 | — | — |
| grc_v2_lg-f16.gguf | 12.29 | 84.43% | 51.78% | 43.21% | — | 143/143 | 0 | — |
| grc_v2_lg-q8_0.gguf | 6.57 | 84.40% | 51.80% | 43.21% | — | 143/143 | 125 | arc |
| grc_v2_lg-q4_0.gguf | 3.47 | 84.33% | 51.58% | 42.92% | — | 139/143 | 1,568 | labels |

## Hebrew

[iahlt-knesset](he/he-eval.jsonl.receipt.json) · 131 sentences · 1,952 tokens · [scores](he/gold.json) · [changes](he/changes.json) · [precision](he/precision.json)

| GGUF | MiB | POS | UAS | LAS | Entity F1 | Panel agreement | Changed vs F32 on UD | F16 projections |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| he_v2_sm-f32.gguf | 4.02 | 75.05% | 49.19% | 32.47% | 26.42% | 45/45 | — | — |
| he_v2_sm-f16.gguf | 2.01 | 75.05% | 49.19% | 32.47% | 26.42% | 45/45 | 0 | — |
| he_v2_sm-q8_0.gguf | 1.07 | 75.16% | 49.08% | 32.31% | 26.42% | 45/45 | 16 | — |
| he_v2_sm-q4_0.gguf | 0.57 | 75.05% | 48.59% | 31.76% | 27.78% | 43/45 | 224 | labels |
| he_v2_md-f32.gguf | 12.15 | 87.47% | 60.01% | 50.60% | 46.55% | 45/45 | — | — |
| he_v2_md-f16.gguf | 6.08 | 87.47% | 60.01% | 50.60% | 46.55% | 45/45 | 0 | — |
| he_v2_md-q8_0.gguf | 3.23 | 87.42% | 59.85% | 50.54% | 46.55% | 45/45 | 9 | — |
| he_v2_md-q4_0.gguf | 1.71 | 87.80% | 59.63% | 50.16% | 50.00% | 44/45 | 149 | — |
| he_v2_lg-f32.gguf | 24.59 | 86.17% | 55.03% | 46.00% | 50.42% | 45/45 | — | — |
| he_v2_lg-f16.gguf | 12.29 | 86.17% | 55.03% | 46.00% | 50.42% | 45/45 | 0 | — |
| he_v2_lg-q8_0.gguf | 6.53 | 86.28% | 54.71% | 45.83% | 50.42% | 45/45 | 22 | — |
| he_v2_lg-q4_0.gguf | 3.47 | 86.12% | 54.92% | 46.16% | 50.85% | 45/45 | 171 | labels |

## Persian

[perdt](fa/fa-eval.jsonl.receipt.json) · 1,455 sentences · 23,825 tokens · [scores](fa/gold.json) · [changes](fa/changes.json) · [precision](fa/precision.json)

| GGUF | MiB | POS | UAS | LAS | Entity F1 | Panel agreement | Changed vs F32 on UD | F16 projections |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| fa_v2_sm-f32.gguf | 4.02 | 90.41% | 56.89% | 50.04% | — | 156/156 | — | — |
| fa_v2_sm-f16.gguf | 2.01 | 90.41% | 56.91% | 50.07% | — | 156/156 | 10 | — |
| fa_v2_sm-q8_0.gguf | 1.07 | 90.39% | 56.88% | 50.04% | — | 156/156 | 221 | — |
| fa_v2_sm-q4_0.gguf | 0.57 | 90.41% | 56.73% | 50.03% | — | 153/156 | 1,796 | mixer, arc |
| fa_v2_md-f32.gguf | 12.15 | 91.14% | 60.21% | 53.31% | — | 156/156 | — | — |
| fa_v2_md-f16.gguf | 6.08 | 91.14% | 60.21% | 53.31% | — | 156/156 | 2 | — |
| fa_v2_md-q8_0.gguf | 3.23 | 91.13% | 60.20% | 53.30% | — | 156/156 | 149 | labels |
| fa_v2_md-q4_0.gguf | 1.75 | 91.04% | 59.96% | 53.09% | — | 155/156 | 1,358 | mixer, labels |
| fa_v2_lg-f32.gguf | 24.59 | 90.85% | 58.27% | 51.08% | — | 156/156 | — | — |
| fa_v2_lg-f16.gguf | 12.29 | 90.85% | 58.25% | 51.07% | — | 156/156 | 8 | — |
| fa_v2_lg-q8_0.gguf | 6.53 | 90.86% | 58.27% | 51.08% | — | 156/156 | 199 | — |
| fa_v2_lg-q4_0.gguf | 3.66 | 90.85% | 58.24% | 51.12% | — | 156/156 | 1,204 | mixer, arc |

## Latin

[ittb](la/la-eval.jsonl.receipt.json) · 2,101 sentences · 29,840 tokens · [scores](la/gold.json) · [changes](la/changes.json) · [precision](la/precision.json)

| GGUF | MiB | POS | UAS | LAS | Entity F1 | Panel agreement | Changed vs F32 on UD | F16 projections |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| la_v2_sm-f32.gguf | 4.02 | 92.12% | 53.41% | 46.62% | — | 136/136 | — | — |
| la_v2_sm-f16.gguf | 2.01 | 92.12% | 53.41% | 46.62% | — | 136/136 | 3 | — |
| la_v2_sm-q8_0.gguf | 1.07 | 92.12% | 53.53% | 46.72% | — | 136/136 | 223 | labels |
| la_v2_sm-q4_0.gguf | 0.57 | 92.12% | 53.57% | 46.71% | — | 133/136 | 1,553 | mixer, labels, arc |
| la_v2_md-f32.gguf | 12.15 | 92.52% | 52.88% | 46.35% | — | 136/136 | — | — |
| la_v2_md-f16.gguf | 6.08 | 92.54% | 52.87% | 46.35% | — | 136/136 | 8 | — |
| la_v2_md-q8_0.gguf | 3.23 | 92.55% | 52.82% | 46.31% | — | 136/136 | 193 | — |
| la_v2_md-q4_0.gguf | 1.73 | 92.58% | 53.04% | 46.45% | — | 132/136 | 1,827 | labels, arc |
| la_v2_lg-f32.gguf | 24.59 | 92.37% | 55.73% | 48.34% | — | 136/136 | — | — |
| la_v2_lg-f16.gguf | 12.29 | 92.37% | 55.73% | 48.34% | — | 136/136 | 3 | — |
| la_v2_lg-q8_0.gguf | 6.53 | 92.35% | 55.72% | 48.34% | — | 136/136 | 202 | — |
| la_v2_lg-q4_0.gguf | 3.66 | 92.42% | 55.85% | 48.35% | — | 134/136 | 1,401 | mixer, arc |
