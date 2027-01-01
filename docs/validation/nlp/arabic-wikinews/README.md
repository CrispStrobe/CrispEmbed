# Arabic clitic spans on QCRI WikiNews

The Qatar Computing Research Institute released [manually segmented and tagged WikiNews reference files](https://github.com/kdarwish/Farasa/tree/d1fa27050cee4af81b47b6f39ac671cefb22e049) for evaluation. The [research paper](https://aclanthology.org/W17-1316/) describes their use for test-time comparison. The raw reference contains 18,300 written-word rows from 70 news articles. The release grants copying and distribution and states an evaluation purpose. CrispEmbed reserves it for evaluation.

The scorer reconstructs unpointed text directly from the POS reference. It starts a new context after a sentence-final punctuation mark or at 48 words. These are evaluation windows. To align with the written clitic contract, the projection joins the reference's nominal endings and case markers to their prior component. It accepts both NOUN and PROPN for the source noun class, both VERB and AUX for its verb class, and both coordinating and subordinating conjunctions for its conjunction class. It masks foreign, punctuation, abbreviation and malformed reference rows. Scored spans use exact byte offsets. The overlap screen removes windows sharing a normalized sentence or five-word fragment with the earlier POS replay.

## Results

| Published Arabic GGUF | All. Component boundary F1 | All. Span and tag F1 | Overlap screened. Component boundary F1 | Overlap screened. Span and tag F1 |
| --- | ---: | ---: | ---: | ---: |
| General Q8 | 62.25% | 49.46% | 62.18% | 49.40% |
| Tafsir contextual encoder | 62.25% | 49.25% | 62.18% | 49.19% |

The scorer retains 16,480 of the 18,300 words before overlap screening. After screening, it retains 15,913 words and 23,576 reference components in 651 windows. The reference has 6,809 split words on the screened sample. Each model produces 2,528 split words in total. The contextual model loses 45 correct component tags with the same boundary counts. These numbers measure the projected written-clitic contract under this reference tagset. [Paired counts and checksums](scores.json)

The [paired reference comparison](../arabic-literal-selection/README.md#held-out-results) also scores the same texts with the annotated definite article attached to its nominal. Use the reference projection that matches the tokenizer convention being evaluated.

## Reproduce

Use the [native Arabic evaluator](../arabic-catalog-pos/README.md#reproduce), the pinned POS replay and the [released Q8](../../../../examples/wasm-nlp/models.json). The script retrieves the published Tafsir contextual encoder when needed and verifies both GGUF digests and the pinned WikiNews reference.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
curl -fsSL --retry 4 \
    https://raw.githubusercontent.com/kdarwish/Farasa/d1fa27050cee4af81b47b6f39ac671cefb22e049/WikiNews.pos.ref \
    -o WikiNews.pos.ref
python tools/nlp/arabic_wikinews_eval.py WikiNews.pos.ref wikinews-scores.json
```
