# Arabic clitic spans on NoorGhateh

[NoorGhateh public release](https://zenodo.org/records/18138582) by Behrouz Minaei-Bidgoli is distributed under CC BY 4.0. The [data paper](https://doi.org/10.5334/johd.409) by Behrouz Minaei-Bidgoli and Huda AlShuhayeb describes the 223,690-word annotated collection. The public XML contains 313 written forms from *Sharāyeʿ al-Islām*, a classical jurisprudence text, and 510 parsed morphemes. This small panel entered evaluation only.

The scorer preserves each written spelling and accepts a gold split when the annotated slices concatenate to it byte for byte. It keeps all published words in input order and passes groups of at most 32 words to the native raw-text API. These fixed windows provide local context. The release gives no sentence boundaries. The overlap screen drops a whole window when normalized text shares a sentence or a five-word fragment with the earlier POS replay.

The coarse comparison follows the XML's nominal, verbal and particle classes. Nominals collect UPOS noun, proper noun, adjective, pronoun, numeral and adverb. Verbs and auxiliaries map to verbal. Adpositions, conjunctions, particles and determiners map to particle. Component F1 uses exact byte boundaries in both components of the match. Coarse POS F1 also requires the mapped tags to agree. Predicted nonliteral splits contribute only their written surface tag.

## Results

| Published Arabic GGUF | Whole-word boundaries | Whole-word boundaries and coarse tags | Component boundary F1 | Component boundary and coarse tag F1 |
| --- | ---: | ---: | ---: | ---: |
| General Q8 | 168 / 261 | 142 / 261 | 64.02% | 57.36% |
| Tafsir contextual encoder | 168 / 261 | 147 / 261 | 64.02% | 58.13% |

The scorer masked 46 words with spelling differences and six without parsed XML annotations. The remaining 261 words contain 435 morphemes and 145 annotated split words. Each model predicts 77 split words in total. The identical boundary scores put the contextual gain in the POS decisions. None of the ten windows matched the POS replay screen. [Counts and model checksums](scores.json)

## CrispFolio edition overlap

CrispFolio offers an OpenITI edition of the same work as `openiti-sharai`. The inputs share 51 normalized five-word windows, covering 103 of 313 sample words. Fifty of those windows have a unique match in the edition. At twelve words there are nine matching windows and 20 covered sample words. The check folds alef forms, yeh and kaf, removes diacritics and tatweel, and excludes the OpenITI metadata header. It measures text overlap across editions. The separately licensed CC BY-NC-SA 4.0 witness enters this check only. [CrispFolio catalogue](https://github.com/CrispStrobe/CrispFolio/blob/main/docs/OPENITI_READINGS.md) · [Pinned OpenITI file](https://github.com/OpenITI/0700AH/blob/392e5507e87835ec4ecde5bb7845010074dea245/data/0676IbnHasanMuhaqqiqHilli/0676IbnHasanMuhaqqiqHilli.SharaicIslam/0676IbnHasanMuhaqqiqHilli.SharaicIslam.Shia000057Vols-ara1)

The [paired reference comparison](../arabic-literal-selection/README.md#held-out-results) also scores the same texts with the annotated definite article attached to its nominal. Use the reference projection that matches the tokenizer convention being evaluated.

## Reproduce

Use the [native Arabic evaluator](../arabic-catalog-pos/README.md#reproduce), the pinned POS replay and the [released Q8](../../../../examples/wasm-nlp/models.json). The script retrieves and checks the published Arabic contextual GGUF when needed and verifies the public XML digest.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
curl -fsSL --retry 4 https://zenodo.org/api/records/18138582/files/NoorGhateh_wordsxml.xml/content \
    -o NoorGhateh_wordsxml.xml
python tools/nlp/arabic_noorghateh_eval.py NoorGhateh_wordsxml.xml noor-scores.json
```

To reproduce the edition check, also save the raw pinned OpenITI file as `folio-sharai.txt` and pass `--folio-witness folio-sharai.txt` to the scorer. The scorer verifies both source checksums.
