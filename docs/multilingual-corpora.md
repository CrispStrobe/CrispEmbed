# Arabic, Latin, Ancient Greek, Hebrew and Persian in CrispEmbed

The [Arabic entity decoder](validation/nlp/arabic-registers/README.md) now uses the predicted POS tag to interpret the built-in entity scores of `nlp-ar-v3-continued`. On held-out IAHLT texts, entity token F1 rose from 80.03% to 81.61% and precision fell from 86.91% to 83.66%. POS remains at 94.79% on PADT. Use `CRISPEMBED_NLP_LEGACY_DECODE=1` for the older entity and dependency decisions.

The [cross-corpus evaluation](validation/nlp/transfer/README.md) measures the five released taggers on eight additional test sets. Latin reaches 96.07% on ITTB, 85.25% on Dante and 79.16% on charters. The report also compares Greek training at equal update counts and Arabic clitic boundaries.

The [sentence tagger audit](validation/nlp/context/README.md) separates punctuation, raw-text alignment and the gap to 95%. [Crisp Tashkeel](validation/nlp/vowels/README.md) is a separate Arabic vowel model.

The [Project Ben-Yehuda training guide](validation/nlp/hebrew-classics.md) explains how to select public-domain Hebrew texts from CrispFolio and exclude reserved material. The [controlled comparisons](validation/nlp/replay/README.md) measure Hebrew books, Arabic clitic splitting and Persian POS updates against the released models.

Fresh desktop CMake builds include document NLP. Selecting a language and model explicitly still controls each analysis. No activation variable is required. An older CMake cache that pins the option off needs `-DCRISPEMBED_ARABIC_NLP=ON` once. Set `-DCRISPEMBED_ARABIC_NLP=OFF` to omit it or `CRISPEMBED_ARABIC_NLP=0` to disable it at runtime. Android, iOS and WebAssembly builds keep the compile-time option off by default.

For Ancient Greek, use `nlp-grc-v3-weighted` to reproduce the experimental Perseus comparison. It scores 88.66% on Perseus and 81.86% on overlap-screened PROIEL in the first run. A second seed regressed by 0.52 points on Perseus. See the [paired comparison and credits](validation/nlp/greek-loss/README.md).

The [Tafsir Arabic checkpoint](validation/nlp/arabic-tafsir/README.md) is available as `nlp-ar-v3-tafsir` and **Qurʾanic Arabic** in the [browser demo](https://crispstrobe.github.io/CrispEmbed/nlp/#ar-tafsir). The mixed export reaches 77.10% coarse agreement on pointed words from 22 reserved surahs. For modern Arabic, use the general checkpoint.

The [contextual Qurʾanic Arabic encoder](validation/nlp/tafsir-encoder/README.md) uses `nlp-ar-v3-tafsir-encoder`. It reaches 87.79% coarse agreement on pointed words from the reserved surahs. The second seed reaches 88.04%.

The [optional Biblical Hebrew checkpoint](validation/nlp/hebrew-biblical/README.md) uses the alias `nlp-he-v3-biblical`. Pointed Jonah stem-tag agreement rose from 32.01% to 64.38% in the first seed and reached 64.20% in the second. Modern Hebrew retains its existing default.

For biblical passages try `nlp-he-v3-biblical-library`, the [31-book Hebrew model](validation/nlp/hebrew-library/README.md). Its native and browser versions use the same 10.9 MB download. Use `nlp-he-v3-distilled` for modern Hebrew.

The [broader-book Biblical Hebrew checkpoint](validation/nlp/hebrew-broader-books/README.md) uses `nlp-he-v3-biblical-broader`. It reaches 75.59% coarse agreement on pointed Jonah and 70.62% on pointed Esther. The comparison uses supplied words. The standard Hebrew selection uses the general checkpoint.

The optional `nlp-he-v3-biblical-library-names` checkpoint combines the 31-book neural model with a proper-name dictionary. It has its own verified download in the CLI and desktop selectors. [Setup and benchmark](validation/nlp/hebrew-names/README.md)

The optional `nlp-he-v3-biblical-expanded` model adds particles, participles and other morphological labels. It is available in both desktop applications and the browser. [Expanded benchmark and credits](validation/nlp/hebrew-expanded/README.md)

The optional `nlp-he-v3-biblical-clitics` checkpoint learns the literal splits and their component POS from the 31-book Biblical Hebrew source. The JSON `segment_pos` field pairs with `segments` for exactly aligned components. [Training and held-out comparisons](validation/nlp/hebrew-clitics/README.md)

## Try the released tools

The [offline browser bundle](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-wasm-v3-hebrew-clitics) includes thirteen models for five languages. Follow the [local server instructions](../examples/wasm-nlp/README.md#run-all-five-languages-offline) to use it without a build.

The unsigned Linux x86-64 previews include the desktop applications, CLIs, parser and verse scanner. Both launchers use the calibrated Arabic helper by default. Each application downloads the selected models separately. The bundles were tested on Ubuntu 24.04 x86-64 with AVX2, GTK 3 and libsecret.

* [CrispFolio](https://github.com/CrispStrobe/CrispFolio/releases/tag/nlp-linux-preview-10) offers **Predict word classes with CrispNLP** in the reader. In the terminal, run `bin/folio get nlp-ar-v3-continued` once, then use `bin/folio nlp ar` with text on standard input.
* [CrispOffice](https://github.com/CrispStrobe/CrispOffice/releases/tag/nlp-linux-preview-10) offers **Review → Language analysis → CrispNLP** in the Word editor. In the terminal, run `bin/crispoffice nlp install -l ar` once, then use `bin/crispoffice --json nlp analyze -l ar -` with text on standard input.

The [dependency audit](validation/nlp/trees/README.md) explains the new parser, the precision cost of the Hebrew entity setting and how to reproduce the earlier decisions.

Choose **CrispNLP v3 (Qurʾanic Arabic)** from Folio’s Arabic model picker or **Qurʾanic Arabic** in Studio. In the CLI, install it with `bin/folio get nlp-ar-v3-tafsir` or `bin/crispoffice nlp install -l ar-tafsir`. Use `ar-tafsir` as the language in the corresponding command above.

For the contextual model, choose **CrispNLP v3 (Qurʾanic Arabic, contextual)** in Folio or **Qurʾanic Arabic (contextual)** in Studio. In the CLI, install it with `bin/folio get nlp-ar-v3-tafsir-encoder` or `bin/crispoffice nlp install -l ar-tafsir-encoder`. Use `ar-tafsir-encoder` as the language in the corresponding command above. The release includes the [offline browser demo](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-v3-tafsir-encoder).

Choose **CrispNLP v3 (Biblical Hebrew)** from Folio’s Hebrew model picker or **Biblical Hebrew** from the Studio dialog. In the CLI, install with `bin/folio get nlp-he-v3-biblical` or `bin/crispoffice nlp install -l he-biblical`. Pass `he-biblical` in place of the language in the corresponding command above.

For pointed or cantillated Hebrew text, choose **Biblical Hebrew (31 books)**. Install the checkpoint with `bin/folio get nlp-he-v3-biblical-library` or `bin/crispoffice nlp install -l he-biblical-library`. Both apps use `he-biblical-library` for analysis. The [cantillation comparison](validation/nlp/hebrew-library/README.md#cantillated-text) shows how the updated helper handles accented source text.

For Rashi and Sefer Maharil, use the default Hebrew model in the reader or editor. In a terminal, use `bin/folio nlp he` or `bin/crispoffice --json nlp analyze -l he -` with text on standard input. The released `nlp-he-v3-distilled` model scores 77.84% on their 1,223 manually annotated word targets. [Historical Hebrew benchmark](validation/nlp/hebrew-clitics/README.md#historical-hebrew-specialist-and-splitter-ablation)

## Default models in CrispFolio and CrispOffice

| Language | Alias for the CLI and server | Supplied-token POS | Raw span and POS F1 |
| --- | --- | ---: | ---: |
| Arabic | `nlp-ar-v3-continued` | 94.79% | 94.75% |
| Ancient Greek | `nlp-grc-v3-expanded` | 87.50% | 87.44% |
| Hebrew | `nlp-he-v3-distilled` | 91.81% | 90.82% |
| Persian | `nlp-fa-v3-distilled` | 93.10% | 93.04% |
| Latin | `nlp-la-v3-distilled` | 96.07% | 95.50% |

The [continued Arabic model](https://huggingface.co/cstr/CrispNLP-GGUF/tree/534282385c96b41eda3925255e86c92f7f6634fc/followup) is available on [GitHub](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-v3-continued) with its own filename and hash. See the [paired comparison](validation/nlp/followup/README.md) for Arabic and Persian. Set `CRISPNLP_REFINED=2` in the clients for the previous distilled Arabic file. This selection does not change any registry ID.

## Original compact v3 downloads

[GitHub release](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-v3-compact) · [Hugging Face](https://huggingface.co/cstr/CrispNLP-GGUF/tree/87678f0c067aca28ae0e8730777e9a775290ea35) · [Validation](validation/nlp/v3/README.md) · [Training](../tools/nlp/V3.md) · [Next corpus priorities](nlp-source-priorities.md)

These experimental models run on CPU with C++17 and ggml. Use the same language code for the model and the runtime. The main CLI and server resolve the aliases below and verify SHA-256 before installing. The standalone executable and bindings take a file path.

| Language | Alias | File | Surface POS |
| --- | --- | --- | ---: |
| Arabic | `nlp-ar-v3` | `ar_v3_md-q8_0.gguf` | 85.58% |
| Ancient Greek | `nlp-grc-v3` | `grc_v3_md-q8_0.gguf` | 85.25% |
| Hebrew | `nlp-he-v3` | `he_v3_md-q8_0.gguf` | 90.62% |
| Persian | `nlp-fa-v3` | `fa_v3_md-q8_0.gguf` | 92.46% |
| Latin | `nlp-la-v3` | `la_v3_md-q8_0.gguf` | 95.72% |
| Latin with F16 character matrices | `nlp-la-v3-mixed` | `la_v3_md-mixed.gguf` | 95.70% |

The published models use project-trained POS and syntax weights. Only the compact rows of the scorecard describe this download. Original surfaces and UTF-8 byte ranges stay intact when Arabic, Hebrew or Persian clitics split. These scores use supplied boundaries and punctuation on one test corpus per language. Review analyses of historical genres manually.

### Latin charters and chronicles

Try the [Latin editions model](validation/nlp/latin-editions/README.md) with the same CLI and HTTP options as the distilled model. It reaches 96.18% supplied-token POS and 95.63% exact span and tag F1 on ITTB. On LLCT it reaches 79.96% supplied-token POS. The alternate alias `nlp-la-v3-editions-mixed` retains character tensors in F16 for closer agreement with PyTorch. Proper noun F1 falls on ITTB with the Q8 model, so the applications still select distilled Latin.

```sh
build-ar/crispembed --nlp la nlp-la-v3-editions 'Fredericus rex Sicilie litteras misit.'
```

[GitHub assets](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-v3-latin-editions) · [Hugging Face](https://huggingface.co/cstr/CrispNLP-GGUF/tree/main/latin-editions)

### Distilled variants

Use the [distilled release](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-v3-distilled) with the same runtime. [Measurements](validation/nlp/distilled/README.md) cover supplied tokens, raw text, precision panels and the additional Arabic overlap test.

| Registry ID | POS | Raw span and POS F1 |
| --- | ---: | ---: |
| `nlp-ar-v3-distilled` | 93.97% | 93.93% |
| `nlp-he-v3-distilled` | 91.81% | 90.82% |
| `nlp-fa-v3-distilled` | 93.10% | 93.04% |
| `nlp-la-v3-distilled` | 96.07% | 95.50% |
| `nlp-la-v3-distilled-mixed` | 96.08% | 95.50% |

```sh
build-ar/crispembed --nlp ar nlp-ar-v3-distilled 'وقال الفيلسوف إن العقل جوهر.'
```

The clients select the four distilled Q8 downloads and expanded Greek with `CRISPNLP_REFINED=2`. Set `CRISPNLP_REFINED=0` for the original five compact models. Original IDs remain unchanged. Downloads are [pinned by revision](https://huggingface.co/cstr/CrispNLP-GGUF/tree/934d40a24a42e39d5a577bf756dae58f9e01f211/distilled).

### Optional Greek and Hebrew refinements

Use these separate IDs with an enabled v3 runtime. The [paired results](validation/nlp/refinement/README.md) include confidence intervals and the Greek precision sweep.

| Registry alias | File | POS | Raw F1 |
| --- | --- | ---: | ---: |
| `nlp-grc-v3-expanded` | `grc_v3_expanded-q8_0.gguf` | 87.50% | 87.44% |
| `nlp-grc-v3-expanded-mixed` | `grc_v3_expanded-mixed.gguf` | 87.48% | 87.41% |
| `nlp-he-v3-components` | `he_v3_components-q8_0.gguf` | 91.27% | 90.28% |

```sh
build-ar/crispembed --nlp grc nlp-grc-v3-expanded 'Ὁ παῖς γράφει.'
build-ar/crispembed --nlp he nlp-he-v3-components 'הכנסת דנה בהצעה.'
```

The desktop clients can select the previous Greek and Hebrew pair with `CRISPNLP_REFINED=1`. See [Folio](https://github.com/CrispStrobe/CrispFolio/blob/feature/crispnlp-v3/docs/crispnlp.md) and [Office](https://github.com/CrispStrobe/CrispOffice/blob/feat/crispnlp-v3/docs/crispnlp.md). This setting belongs to the clients. CrispEmbed itself always follows the requested alias or file path.

### Standalone and desktop applications

From a recursive checkout of `main`, build the local helper. For a manual install, verify the release checksums before use.

```sh
cmake -S tools/arabic_nlp -B build-lite -DCMAKE_BUILD_TYPE=Release
cmake --build build-lite --config Release --target crisp-ar
for release in distilled refinement continued; do
    gh release download "crispnlp-v3-$release" -R CrispStrobe/CrispEmbed -D "models-v3/$release" -p '*.gguf' -p SHA256SUMS
    (cd "models-v3/$release" && shasum -a 256 -c SHA256SUMS) || exit 1
done
cp models-v3/continued/*-q8_0.gguf models-v3/distilled/*-q8_0.gguf models-v3/refinement/grc_v3_expanded-q8_0.gguf models-v3/
export CRISPNLP_EXECUTABLE="$PWD/build-lite/crisp-ar"
export CRISPOFFICE_CRISP_AR="$CRISPNLP_EXECUTABLE"
export CRISPOFFICE_CRISPNLP_MODELS="$PWD/models-v3"
```

Install the helper beside the desktop executable or set its absolute path as above. Processing stays local. Both apps support explicit downloads and check the files before use.

| Application | Desktop UI | Terminal |
| --- | --- | --- |
| [CrispFolio](https://github.com/CrispStrobe/CrispFolio/tree/feature/crispnlp-v3) | Use passage predictions in the reader or open **Dictionaries → On this device → Analyse text without a book**. | `folio get nlp-ar-v3-continued` then `printf 'أين الكتاب؟' \| folio nlp ar` |
| [CrispOffice](https://github.com/CrispStrobe/CrispOffice/blob/feat/crispnlp-v3/docs/crispnlp.md) | Select text in Word and open **Review → Language analysis → CrispNLP**. | `crispoffice nlp install -l ar` then `crispoffice --json nlp analyze -l ar --document sample.docx` |

For text on stdin use `crispoffice --json nlp analyze -l ar -`. For Greek use `nlp-grc-v3-expanded`. For Hebrew, Persian and Latin use the distilled IDs in the default table above. CrispFolio reports native UTF-8 byte ranges. CrispOffice converts them to UTF-16 code units for Word. The [cross-application check](../tools/nlp/check_apps.py) compares both CLIs to the standalone output for all five default models, including converted boundaries. Add `--biblical`, `--tafsir` and `--tafsir-encoder` to check the optional models.

```sh
python tools/nlp/check_apps.py build-lite/crisp-ar models-v3 /path/to/folio /path/to/crispoffice
```

## Shared runtime

Follow the [build instructions](arabic-nlp.md). One build includes all five languages. The standalone CLI defaults to Arabic. Without a checkpoint it offers tokenization and normalization.

```sh
build-ar/crispembed --nlp ar nlp-ar-v3-continued 'أين الكتاب؟'
build-ar/crispembed --nlp la nlp-la-v3-distilled 'Arma virumque cano.'
build-ar/crispembed --nlp grc nlp-grc-v3-expanded 'τί ἐστιν ἀλήθεια;'
build-ar/crispembed --nlp he nlp-he-v3-distilled 'הכנסת דנה בהצעה.'
build-ar/crispembed --nlp fa nlp-fa-v3-distilled 'می‌نویسم.'
build-lite/crisp-ar --language fa --model models-v3/fa_v3_distilled-q8_0.gguf 'می‌نویسم.'
```

Run `build-ar/crispembed-server --nlp la nlp-la-v3-distilled --host 127.0.0.1 --port 8080` and POST `{"text":"Arma virumque cano."}` to `/nlp/analyze`. One server instance holds one language. The original `--arabic-nlp MODEL` option and `/arabic/analyze` route remain available for Arabic.

```cpp
#include "nlp/pipeline.h"

crispnlp::Options options;
options.language = "la";
options.model = "models-v3/la_v3_distilled-q8_0.gguf";
crispnlp::Pipeline pipeline(options);
auto doc = pipeline.process("Arma virumque cano.");
```

The C entry point `crispembed_nlp_init` takes a language code followed by the existing Arabic initialization parameters. Use `crispembed_arabic_process` and `crispembed_arabic_free` on its handle. With an enabled shared library, Python exposes a reusable pipeline.

```python
from crispembed import CrispNLP

with CrispNLP("models-v3/grc_v3_expanded-q8_0.gguf", language="grc") as nlp:
    for doc in nlp.pipe(["Τί ἐστιν ἀλήθεια;", "Ὁ παῖς γράφει."]):
        print([(t["text"], t["pos"], t["head"]) for t in doc["tokens"]])
```

Rust uses `CrispNLP::for_language(lang, options, threads)` under the existing `arabic` Cargo feature. Dart uses `CrispNLP(language: lang, model: path)`. See the [Rust](../tools/nlp/check_nlp.rs) and [Dart](../tools/nlp/check_nlp.dart) examples for resource handling.

Tokens retain their original UTF-8 byte ranges. Latin lookup removes combining marks, expands ligatures and folds v/u and j/i. The reader retains the unsplit surface and exposes a possible -que split in `segments` using [LatinCy exceptions](../NOTICE.latincy). Greek and Hebrew lookup keeps NFC marks. A Greek question mark or Hebrew sof pasuq ends a sentence. Persian preserves the zero-width non-joiner and maps Arabic yeh and kaf to their Persian forms. A diacritizer must match the requested language. Camel Morph is Arabic-only.

The contextual graph is shared. The existing Arabic v1 and v2 architectures are Arabic-only. Multilingual checkpoints use the architecture prefix `crisp_nlp_v2` or `crisp_nlp_v3` with the metadata suffixes `.language` and `.ner`. A checkpoint with no positive entity labels cannot emit learned entities.

## Hebrew medium baseline

The [source adapter](../tools/nlp/README.md) consumes **only the named-entity subset** of the first-party IAHLT treebank. It aligned 996 training, 268 development and 131 test sentences. CrispFolio imports the same six files under `iahlt-knesset`. Source counts include separate syntactic words. The training pipeline collapses clitics back to surface tokens.

```sh
python tools/nlp/prepare_ud.py train iahlt-knesset he he-train.jsonl
python tools/nlp/prepare_ud.py eval iahlt-knesset he he-eval.jsonl
python tools/arabic_nlp/fit.py he-train.jsonl hebrew --sizes md --language he
python tools/arabic_nlp/eval_ar.py build-lite/eval-crisp-ar he-eval.jsonl metrics.json hebrew/md.gguf --language he
```

The [native test](validation/nlp/he/metrics.json) scored 87.47% POS accuracy, 60.01% UAS, 50.60% coarse LAS and 46.55% token-level entity F1. Entity recall was 27 of 84 positive tokens. This small, local F32 pilot does not establish accuracy on Biblical or Rabbinic Hebrew. [Training history](validation/nlp/he/md.json) and [input hashes](validation/nlp/he/he-train.jsonl.receipt.json) accompany it.

### Local Hebrew checkpoints

These models remain local under `models/nlp`. The [precision report](validation/nlp/he/precision.json) compares ten separate sentences against the F32 reference. F16 and Q8_0 match 45 of 45 decoded tokens. Q4_0 matches 44. The table gives native scores on the same held-out split for each precision.

| Variant | POS | UAS | LAS | Token F1 |
|---|---:|---:|---:|---:|
| he_v2_md-f16.gguf | 87.47% | 60.01% | 50.60% | 46.55% |
| he_v2_md-f32.gguf | 87.47% | 60.01% | 50.60% | 46.55% |
| he_v2_md-q4_0.gguf | 87.80% | 59.63% | 50.16% | 50.00% |
| he_v2_md-q8_0.gguf | 87.42% | 59.85% | 50.54% | 46.55% |

## Source inventory and possible extensions

The working filter accepts public domain, CC0 and attribution-only sources.
The links below identify specific editions or fields. CrispFolio catalogue
entries can combine differently licensed materials in a single reader pack.
Use the upstream files directly. The relevant import definitions live under
`packages/folio_import/lib/src/` in CrispFolio, in `collections.dart`,
`catalogue/{biblical,corpora,lexicons}.dart` and `works/sefaria.g.dart`.

| Domain | Source and terms | What to extract |
| --- | --- | --- |
| Modern Hebrew | [IAHLT Knesset, upstream release](https://github.com/IAHLT/UD_Hebrew-IAHLTKnesset/tree/604cb05eacc95e2fc83a5b7b888815f22953b829), [CC BY 4.0](https://github.com/IAHLT/UD_Hebrew-IAHLTKnesset/blob/604cb05eacc95e2fc83a5b7b888815f22953b829/COPYING) | 1,395 sentences in the paired subset. Use the `-ne-ud-` CoNLL-U files for morphology, lemmas and dependencies. Align the paired BIOSE files separately for entities. The plain UD files duplicate the underlying sentences. Retain the supplied train, dev and test boundaries. |
| Literary Hebrew | CrispFolio `ben-yehuda`, [Project Ben-Yehuda public-domain dump](https://github.com/projectbenyehuda/public_domain_dump/tree/5e4277fead7b565f32cc4b352abd3565023a77d8) | Use the catalogue's edition and author selection. Pair upstream original and stripped text by work ID where vocalization exists. Verify alignment before deriving niqqud labels. Split by author, including translators. |
| Biblical Hebrew | CrispFolio `wlc`, [Open Scriptures](https://github.com/openscriptures/morphhb/tree/db6c5c9b46b8f39346f10915ddb1a70dcd429901), public-domain WLC and CC BY 4.0 morphology. [MACULA Hebrew](https://github.com/Clear-Bible/macula-hebrew/blob/47db250bd55d0d8577f2a94fba114ef16c35b23c/LICENSE.md), CC BY 4.0 for the relevant layers | Use one copy of each verse. Retain `ref`, `xml:id`, text, language, lemma, POS and morphology. Multiple morphemes can share a word reference. Keep Aramaic separate. Resolve the MACULA WLC TSV via Git LFS and verify SHA-256 `965cb0599beed2fe31283b615bcc369178141c0e718a66d97518d94309cfc124`. |
| Rabbinic Hebrew | CrispFolio `sefaria.mishnah.*`, [Romm, Vilna 1913, example tractate](https://storage.googleapis.com/sefaria-export/json/Mishnah/Seder%20Kodashim/Mishnah%20Arakhin/Hebrew/Mishnah%2C%20ed.%20Romm%2C%20Vilna%201913.json), public domain | Require the named edition and `license == "Public Domain"` on each source object. Split by tractate. Avoid merged exports and mixed-language Talmud editions. |
| Koine Greek | CrispFolio `sblgnt`, [SBL Greek New Testament](https://github.com/Faithlife/SBLGNT) and [MACULA Greek](https://github.com/Clear-Bible/macula-greek/blob/8423afe47b9e8f24b7772e808af45c7159a6fe7e/LICENSE.md), CC BY 4.0 | Use `SBLGNT/tsv/macula-greek-SBLGNT.tsv` for word references, text, lemma, class and morphology. Omit third-party glosses and semantic domains from both MACULA imports. Syntax trees require a documented conversion to dependencies. |
| Classical Greek philosophy | CrispFolio `plato` and `aristotle`, John H. Boyer's [Plato](https://github.com/johnhboyer-sys/plato-reader/blob/2042e5abe12b1db32bdecd5747a51032e20e5dd3/corpus/greek/README.md) and [Aristotle](https://github.com/johnhboyer-sys/aristotle-reader/blob/26b79d692332d3d4e3f96047439921c2372f5390/corpus/greek/README.md) readers designate `corpus/greek/` CC0 | Start with Burnet's Plato. Check edition provenance per file before adding Aristotle, especially recent critical editions. Preserve Stephanus and Bekker references. Deduplicate the two Analytics files by column. Exclude translations, lexica and separately licensed source databases. |
| Persian religious prose | CrispFolio `persian-bible`, [pesOPV](https://ebible.org/pesOPV/), public domain | Use the Persian translation as historical prose. Split by book. The title “Old Persian Version” refers to the translation, not the ancient Iranian language. |
| Contemporary Persian and Hebrew | [Tatoeba sentence exports](https://tatoeba.org/en/downloads), CC BY 2.0 FR or CC0 subset | Keep sentence ID, contributor and license. Group linked translations and duplicate variants before splitting. Use as supplementary dialogue, with no assumed grammatical labels. |

## Latin

Start with independently verified Latin prose and manually annotate a small
author-disjoint sample for lemma, POS and features. Keep classical and
ecclesiastical scores separate.

- **Classical and later prose.** Use the [CLTK Latin Library snapshot](https://github.com/cltk/lat_text_latin_library/blob/76229acaf02efd1964ac32009408a90b6f279758/LICENSE.md)
  (Public Domain Mark 1.0). Use CrispFolio's [`latin_library()` selection](https://github.com/CrispStrobe/CrispFolio/blob/c294433e2083867ae10913af539074edebe3cb98/tool/generate_works.py#L362)
  as a starting list. Check the editor and transcription per file, exclude
  modern material and the duplicate Vulgate, and record file hashes.
- **Patristic and medieval prose.** Resolve raw `_djvu.txt` files through
  [CrispFolio's Migne inventory](https://github.com/CrispStrobe/CrispFolio/blob/c294433e2083867ae10913af539074edebe3cb98/tool/migne_latina_volumes.json).
  Check each scan and OCR record, including the substitute copies for volumes
  43, 76 and 86. Keep volume, page, work and scan ID. Group all copies of a
  work before splitting. Remove scanning boilerplate and flag mixed Greek.
  [CrispFolio's correction run](https://github.com/CrispStrobe/CrispFolio/commit/c294433e2083867ae10913af539074edebe3cb98)
  changed 11,473,086 of 126,245,420 words across 221 volumes and retained
  the original readings. These are unproofread. Hold corrected packs out of
  training pending review of every [`reference.la` input](https://github.com/CrispStrobe/CrispFolio/blob/c294433e2083867ae10913af539074edebe3cb98/tool/corrected_works.json),
  including Wikisource transcriptions. To regenerate corrections, restrict
  references to approved training works and compare against human readings.
- **Morphology candidates.** [William Whitaker's WORDS](https://github.com/mk270/whitakers-words/blob/e958a5bbc17327884dacfcfe8ec5df789a30eaa4/LICENCE.txt)
  expressly permits any use of its data. Record this custom grant separately
  before admitting `DICTLINE.GEN`, `INFLECTS.LAT` and `UNIQUES.LAT`. Use
  stems and inflections to propose analyses. Measure candidate recall before
  fitting a contextual ranker on independently annotated examples.

**Inference.** CrispFolio's [LatinCy adapter](https://github.com/CrispStrobe/CrispFolio/blob/c294433e2083867ae10913af539074edebe3cb98/packages/folio_analysis/lib/src/latin.dart)
supplies spelling and enclitic rules under MIT. Preserve its notice when
porting. Test ligatures, macrons, `v/u`, `j/i`, `armaque` and `atque`.
Use a separate lookup string and map boundaries back to original UTF-8 bytes.
Reuse the token span and candidate conventions in [arabic.h](../src/nlp/arabic.h)
with the Latin language option. The [native spaCy survey](validation/native-spacy-v2-20261118/README.md)
does not establish native LatinCy parity.

**Evaluation only, where terms permit.** Keep LatinCy predictions, CrispFolio
`latin-forms` (ITTB and PROIEL), `perseus-latin`, `csel` and the separate
`patrologia-latina` selections outside training, including vocabulary counts,
correction references and teacher labels. See the [catalogue terms](https://github.com/CrispStrobe/CrispFolio/blob/c294433e2083867ae10913af539074edebe3cb98/docs/SOURCES.md).
Skip any benchmark whose terms do not cover the intended evaluation.

## Gaps and exclusions

- For Persian poetry, [Ganjoor](https://github.com/ganjoor/ganjoor-data#license)
  licenses its compilation CC BY-NC-SA 4.0, including the source used by
  CrispFolio's `masnavi-1`. Investigate an independent transcription of a
  [Rumi manuscript](https://www.loc.gov/item/2016404248/). Verify scan rights,
  then double-check a sample of the transcription before expanding it.
- Exclude [PersoNER](https://github.com/HaniehP/PersianNER/tree/82160588e3f80cb0fb4809208bd28e6b20546b44).
  The author's academic-only restriction conflicts with the
  [dataset card](https://huggingface.co/datasets/HaniehPoostchi/persian_ner/blob/60ca359e5bd33b3ac5d0cdac8e572b6b7a853a7b/README.md).
  [Wikidata structured data](https://www.wikidata.org/wiki/Wikidata:Licensing)
  offers CC0 entity aliases for weak labels. A name match alone cannot
  establish a person, organization or place in context.
- Exclude the share-alike editions of [Seraji](https://universaldependencies.org/treebanks/fa_seraji/),
  [PerDT](https://universaldependencies.org/treebanks/fa_perdt/) and
  [UD's Knesset distribution](https://universaldependencies.org/treebanks/he_iahltknesset/).
  The upstream IAHLT snapshot above carries its own license. Also exclude
  [PROIEL](https://universaldependencies.org/treebanks/grc_proiel/),
  [Perseus](https://universaldependencies.org/treebanks/grc_perseus/) and
  [PTNK](https://universaldependencies.org/treebanks/hbo_ptnk/) for their
  noncommercial terms. CrispFolio's form tables and externally tagged
  GLAUx and Diorisis editions stay outside the training set.

## Further validation

1. Record the source revision, file digest, applicable license, credits, field
   selection, transformation and split for every input. Preserve the original
   UTF-8 bytes and offsets. Keep polytonic Greek marks, Hebrew pointing and
   Persian zero-width non-joiners recoverable. Test script-specific normalization
   before sharing any Arabic feature code.
2. Keep published splits. For unsplit data target 80/10/10 by whole works
   within each domain. Keep parallel biblical passages and alternate editions
   together. Detect near duplicates before labeling and report overlap across
   Knesset protocols. Test held-out philosophy separately from biblical Greek.
3. For each domain lacking reference annotations, have two readers independently
   tag and adjudicate a pilot of 200 held-out sentences. Preserve surface forms,
   segmentation and span offsets. Mark missing tasks as unknown. Report POS
   accuracy, morphological feature F1, UAS/LAS and exact entity span F1 only
   where those labels exist. Report teacher agreement separately. Record the
   number of entities and expand the sample if a class is rare.
