# Dependency trees and Hebrew entity recognition

The five v3 models now choose a complete dependency tree with the highest combined arc score for the root selected by the relation head. This change uses the [existing Q8 weights](../../../../examples/wasm-nlp/models.json). The POS, tokenizer and clitic predictions are unchanged. V1 and v2 retain their original decoder. For a native v3 comparison, set `CRISPEMBED_NLP_LEGACY_DECODE=1` before starting the process. This restores both the earlier tree and entity decisions.

## Held-out results

The [paired audit](parser.json) compares the original greedy search with [Chu–Liu/Edmonds](../../../../src/nlp/arborescence.h) on the same scores and root. UAS counts a correct head. LAS requires both the head and the reduced relation label. Both measurements use supplied surface tokens. Their denominators can differ from POS. The [integrated native replay](integrated.json) used the normal decoder, with no evaluation override, and reproduced all ten new counts.

| Language and split | Scored heads | UAS before | UAS now | LAS before | LAS now | Fixed | Broken |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arabic PADT | 23,537 | 39.46% | 55.73% | 27.70% | 39.25% | 4,920 | 1,089 |
| Ancient Greek Perseus | 20,959 | 49.58% | 58.43% | 40.96% | 48.92% | 2,401 | 547 |
| Hebrew IAHLT Knesset | 1,848 | 59.85% | 65.75% | 50.54% | 55.79% | 152 | 43 |
| Persian PerDT | 23,797 | 60.20% | 71.18% | 53.30% | 63.50% | 3,262 | 650 |
| Latin ITTB | 29,839 | 52.82% | 63.84% | 46.31% | 56.28% | 4,158 | 869 |

Across 99,980 scored positions the change corrected 14,893 attachments and lost 3,198. These repeatedly used treebanks measure agreement under [the surface projection](../../../../tools/nlp/prepare_ud.py). They cannot establish accuracy on unseen historical books. The selected root and the relation inventory still limit performance. Every tree has one self-headed root. Heads are zero-based document token indices.

## Hebrew named entities

On 4,326 labeled development tokens the threshold search chose a margin of −2 between the highest entity score and the outside score. The threshold is shared by PER, LOC and ORG. Punctuation stays excluded. Only the Hebrew v3 built-in entity head uses this threshold. On the separate IAHLT test split, among 1,919 labeled surface tokens there were 84 positive labels.

| Setting | Predicted | Correct | Precision | Recall | Token F1 |
|---|---:|---:|---:|---:|---:|
| Original | 32 | 27 | 84.38% | 32.14% | 46.55% |
| Calibrated | 64 | 40 | 62.50% | 47.62% | 54.05% |

The new default recovers 13 more correct tags and produces 19 additional false positives. Use the legacy switch for higher precision. This is a token score. Multiword boundaries require separate testing. The other four benchmarks have no scored entity labels. Results from other languages cannot be inferred from this run.

## Reproduction on a hosted worker

Use [the licensed, pinned inputs](../../../../tools/nlp/ud_sources.json) and the [five frozen GGUFs](../../../../examples/wasm-nlp/models.json) named `baseline/{ar,grc,he,fa,la}.gguf`. Only the CC BY 4.0 IAHLT development split from the Israeli Association of Human Language Technologies and the Hebrew-IAHLTKnesset contributors enters threshold selection. All five external test splits are evaluation only.

```bash
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target crisp-ar test-crisp-ar test-crisp-tree eval-crisp-ar
ctest --test-dir build --output-on-failure
for name in iahlt-knesset padt perseus perdt ittb; do
  python tools/nlp/fetch_ud.py "$name" data
  python tools/nlp/prepare_ud.py eval "$name" data "$name.jsonl"
done
python tools/nlp/audit_parser.py build/eval-crisp-ar baseline data parser.json
unset CRISPEMBED_NLP_LEGACY_DECODE
for pair in he:iahlt-knesset ar:padt grc:perseus fa:perdt la:ittb; do
  lang=${pair%:*}
  python tools/arabic_nlp/eval_ar.py build/eval-crisp-ar "${pair#*:}.jsonl" \
    "$lang.native.json" "baseline/$lang.gguf" --language "$lang"
done
```

[The tree test](../../../../tools/arabic_nlp/test_tree.cpp) checked deterministic output and exhaustively compared 840 small graphs against every valid tree for each chosen root. It also checked a 512-token graph and invalid inputs. The Emscripten 6.0.2 build matched native JSON in Chromium on single and doubled examples for all five languages.
