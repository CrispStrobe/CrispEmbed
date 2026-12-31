# Contextual German suggestions for Latin

The local helper ranks senses from Karl Ernst Georges, *Lateinisch-deutsches Handwörterbuch*, Leipzig 1843, [ETH-Bibliothek Zürich, Rar 45845](https://doi.org/10.3931/e-rara-102286), PDM 1.0. It uses only selected scan excerpts by default. AI-assisted scan checks do not constitute a human edition. The model never learns from a reader's text.

## Prepare and start

Use the Python environment and local Latin BERT model files in [the Latin BERT setup](LATIN_WSD.md). Follow [CrispFolio's scan extraction instructions](https://github.com/CrispStrobe/CrispFolio/blob/main/tool/GEORGES.md) for entries.jsonl. From the root of CrispEmbed run the following, adjusting the two directories.

```sh
dir="$HOME/latin-bert-ls"
data="$HOME/georges"
(cd packages/crisp_language && dart pub get)
dart --packages=packages/crisp_language/.dart_tool/package_config.json tools/nlp/georges_forms.dart "$data/entries.jsonl" > "$data/forms.jsonl"
cd tools/nlp
python3 georges.py prepare "$dir" --entries "$data/entries.jsonl" --forms "$data/forms.jsonl"
python3 georges.py evaluate "$dir"
python3 georges.py serve "$dir"
```

For simultaneous English and German lookups run the following instead of the final command after preparing both indexes.

```sh
python3 latin_wsd.py serve "$dir" --georges "$dir/georges.npz"
```

The foreground helper binds to 127.0.0.1 port 8766. Stop with Ctrl+C. Browser origin defaults to https://crispstrobe.github.io. Use --origin for a trusted development origin. Local applications can also access the helper. Send only text you want the local process to see.

- In CrispFolio open **Study this sentence → Glosses** and send the sentence to local Latin BERT. Choose **Georges 1843 (DE)** if offered a choice.
- In CrispOffice use **Review → Language analysis → CrispNLP → Latin → Inspect Latin offline** and send the passage to local Georges 1843.
- POST to /v1/georges or pipe the following JSON to `python3 georges.py predict "$dir"`. Text offsets are half-open UTF-8 bytes and pos is optional UPOS. Limits are 16,384 characters and 256 targets per request.

```json
{"text":"Consulem creavit.","tokens":[{"start":9,"end":16,"text":"creavit","lemma":"creo","pos":"VERB"}]}
```

The response contains source georges-1843, model georges-1843-v1 and results with occurrence, edition-specific sense ID, German excerpt, alternatives, scan URL, review flag and cosine margin. The margin measures separation between the two best mean cosine scores. It is not a probability. Unknown targets, weak evidence and missing competing senses produce no suggestion.

## Evidence and evaluation

The extractor separates explicit Latin citations from elliptical fragments. The optional Dart pass supplies observed WORDS forms from CrispNLP. The trainer checks for a unique target and can supply a regular third-person verb for a labelled object fragment. An expansion is a model input only. These short examples need additional review. Homographs keep separate article and sense IDs. Senses of same-lemma verbs compete even across conjugations. This model does not resolve every morphological ambiguity.

The frozen Latin BERT encoder produces a contextual target vector. The trained representation stores examples grouped by lemma, word class and sense. Ranking by mean cosine is a linear classifier using the mean normalized example vector for each class. Two independent examples of the winner must outrank all competing examples and the mean margin must reach 0.035. Thresholds were developed on this small sample. No fine-tuning of BERT weights took place.

For the 33,688-record extraction documented in Folio, 202 usable checked contexts covered 56 senses and seven lemma keys. Leave-one-normalized-context-out evaluation only scores cases retaining at least one same-sense training example and a competitor. Of 187 eligible queries, majority got 26 correct and ranking got 75. After filtering, 40 of 46 suggestions were correct. The result is a development diagnostic on dictionary examples, including expanded fragments. It is not an independent Bible or prose benchmark.

For an isolated research index pass --include-ocr to prepare and evaluate. This creates georges-ocr.npz. It includes 5,508 contexts, 3,409 senses and 1,976 lemma keys. Only 477 lemma and word-class pairs had the support to potentially pass both gates. Of 2,538 eligible queries, 1,212 agreed with the extraction labels and 393 of 525 filtered results agreed. OCR labels are noisy and cannot establish translation accuracy. Keep this index separate from the default helper.

## Candidate links to Lewis & Short

Optional offline review uses a separate English source and [multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2). Observe the [Perseus source terms](https://github.com/PerseusDL/lexica/tree/1c34cdf756c63cf37db61bd366d733431dbd7aa0) for Charlton T. Lewis and Charles Short, *A Latin Dictionary*, Oxford 1879. Keep derivatives local unless the applicable attribution and share-alike requirements are met. No dictionary text or candidate links are bundled with the helper.

```sh
mkdir -p "$data/multilingual"
for file in config.json tokenizer.json model.safetensors
do
  curl -fL "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/e8f8c211226b894fcb81acc59f3b34ba3efd5f42/$file" -o "$data/multilingual/$file"
done
curl -fL https://raw.githubusercontent.com/PerseusDL/lexica/1c34cdf756c63cf37db61bd366d733431dbd7aa0/CTS_XML_TEI/perseus/pdllex/lat/ls/lat.ls.perseus-eng2.xml -o "$data/ls.xml"
python3 georges_align.py "$data/entries.jsonl" "$data/ls.xml" "$data/multilingual" > "$data/links.jsonl"
```

The aligner checks file digests and filters by normalized lemma, compatible word class and available conjugation information. It ranks up to three candidates per German sense by shared normalized quotations or fragments and then multilingual cosine. The English definitions are heuristically extracted italic spans. Pass --include-ocr for a broader review queue. Never substitute these links for trained or independently reviewed senses. Run `python3 -m unittest test_georges test_latin_wsd` for offline regression tests.
