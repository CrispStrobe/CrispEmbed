# CrispFolio Arabic sources for a follow-up POS fit

The classical Hallberg supplement adds 4,488 screened sentence candidates across al-Ḫwārizmī, Ibn al-Ǧawzī and Cheikho. Its words broaden coverage for future human annotation across theology, science, adab and Graeco-Arabic philosophy. [Edition hashes, overlap policy and counts](../tafsir-rare-forms/README.md#crispfolio-corpus-review)

The two-work replay uses 12,616 automatic nominal and finite-verb labels from the main texts of al-Ḫwārizmī and Ibn al-Ǧawzī. It retains Cheikho as a separate annotation source. [Training edition bounds and corpus receipt](../tafsir-classical-replay/README.md#training-sources)

CrispFolio's [full Hallberg release audit](https://github.com/CrispStrobe/CrispFolio/blob/b987eb6c7990b337d4f2298c074e24afec4d87f4/docs/hallberg-scta-expansion.md#final-publication-and-reader-verification-2026-12-30)
pins 1,449 CC BY 4.0 Arabic texts at [HF revision 63167d63](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/63167d63524d9b3913e9d940604723d6752b368c).
The [registry](https://github.com/CrispStrobe/CrispFolio/blob/b987eb6c7990b337d4f2298c074e24afec4d87f4/tool/hallberg_scta_reader.json)
lists 1,122 original Arabic works and 327 translations. None of the 1,449
publisher IDs occurs among the 31 book IDs in the [original POS source register](../distilled/ar.sources.json).
This comparison uses edition IDs. Chapters, quotations and versions of a work
can still overlap and need text-level and author-level screening.

| Source | Material and proposed role |
| --- | --- |
| Hallberg and Hindawi | The registry includes 233 history, 51 philosophy, 28 social science, 19 politics and 18 linguistics entries. Use title and author groups for training and development splits. Source marks can inform a spelling or morphology objective. The editions have no human POS labels. |
| Arabic *Kuzari* | The pinned CC BY 3.0 Arabic translation is a philosophy and theology witness. Reserve whole works or authors for review and group parallel versions together. The original Judaeo-Arabic edition uses Hebrew script and needs its own evaluation if projected into Arabic. |
| Arabic ChainBank and verb tables | CrispFolio catalogs both as CC BY 4.0. Use derivational and verb-class information as auxiliary lexical features, with POS labels drawn from separately annotated context. |
| Qurʾanic Arabic | Use the Tafsir Center annotations under their recorded grant and pinned partitions. The [grammar experiment](../tafsir-grammar/README.md) adds four projected classes from the aligned syntax descriptions. Retain verse identity when screening quotations in the Hallberg and translation sources. |
| Hadith and classical commentary | The catalog’s Open-Hadith-Data CSVs carry ODbL and DbCL. The mirrored vocalized Tashkeela books carry GPL and the Arabic Wikisource and Graeco-Arabic transcriptions carry share-alike terms. Use these as evaluation witnesses where appropriate. Acquire independently cleared editions or make fresh transcriptions from public-domain witnesses for any later permissive training. |

[CrispFolio source register](https://github.com/CrispStrobe/CrispFolio/blob/b987eb6c7990b337d4f2298c074e24afec4d87f4/docs/SOURCES.md)
· [Arabic Kuzari and Judaeo-Arabic witnesses](https://github.com/CrispStrobe/CrispFolio/blob/b987eb6c7990b337d4f2298c074e24afec4d87f4/docs/TRANSMISSION.md)
· [Edition terms](https://github.com/CrispStrobe/CrispFolio/blob/b987eb6c7990b337d4f2298c074e24afec4d87f4/docs/CORPUS_LICENCE_TIERS.md)

The Hallberg additions widen genre coverage. A chooser trained on two literary
works also needs more manually adjudicated modern data. Start with the existing
[blind IAHLT review packet](../arabic-split-distillation/README.md#modern-arabic-annotation-panel).
Annotate full sentences with written-token spans, component boundaries and the
POS of the representative word. Review names, foreign items and the use of
`X` separately. Use separate documents for development and evaluation, and
keep a random sample alongside targeted disagreements to measure error rates.
PADT and PUD remain external comparisons.

## Additional Arabic annotation sources

| Source | Verified availability and use |
| --- | --- |
| Al-Ansari's classical and modern evaluation corpus | Version 2.0 provides open case tables with separately licensed third-party source passages for verification. The [CrispEmbed audit](../arabic-morph-rerank/README.md#independent-classical-and-modern-passage-audit) evaluates only aligned reference spans. [Dataset](https://doi.org/10.5281/zenodo.25401656) |
| NoorGhateh | The public CC BY 4.0 sample verifies 313 annotated written forms from *Sharāʾiʿ al-Islām*. The downloaded CSV has 307 parseable embedded XML records and six malformed XML records. The full 223,690-token collection requires a research request. The public sample can support a small jurisprudence diagnostic under its own three-way stem label inventory. [Data record](https://doi.org/10.5281/zenodo.18138582) · [Data paper](https://doi.org/10.5334/johd.409) |
| Camel Treebank | The distributor grants internal research and evaluation through its form. It can supply independent historical and modern checks after authorized acquisition. [Distributor terms](https://docs.google.com/forms/d/e/1FAIpQLScNp_1VBfnptYhXDM9jAGP0B8Zo8VDAKOJepqECZAx3KAOtHA/viewform) |
| SinaLab Qurʾan and SALMA | The resource catalog lists CC BY 4.0. The downloads require institutional information. Qurʾanic labels can help compare annotation conventions on held-out verses. SALMA provides sense and entity annotation, so POS label provenance needs separate verification. [Resource catalog](https://sinalab.github.io/resources/) · [Qurʾan access](https://sinalab.github.io/quran/) · [SALMA access](https://sinalab.github.io/salma/) |
