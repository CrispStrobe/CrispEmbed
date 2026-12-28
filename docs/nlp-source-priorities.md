# Which CrispFolio sources could improve POS?

The [Arabic register comparison](validation/nlp/arabic-registers/README.md) tested modern-text sampling and IAHLT entity supervision with the same POS training rows. Both fell short of the deployed POS model. Seek independent POS annotations for unknown words and names, with entire documents reserved before sentence splitting. Only 205 IAHLT test documents survived the strict text and document overlap screen.

The [Latin editions experiment](validation/nlp/latin-editions/README.md) used 237,846 additional tokens. LLCT proper noun F1 rose from 24.80% to 36.89%, leaving 1,662 of its 2,160 proper nouns undetected. Prioritize reviewed distinctions among personal names, place names, adjectives of origin and titles. Keep separate authors for evaluation.

The [cross-corpus evaluation](validation/nlp/transfer/README.md) identified a specific shortage of comparable proper-name annotations. Arabic PUD marks 1,728 proper nouns against 28 on PADT. The Persian and Latin samples also disagree on how often to distinguish proper names from common nouns.

The latest [Quranic alignment](validation/nlp/vowels/README.md#quranic-morphology-and-word-syntax) covers 77,432 words across 6,236 verses. [CrispFolio review panels](https://github.com/CrispStrobe/CrispFolio/blob/9c244458/docs/nlp-review-panels.md) add 48 passages awaiting human review across five languages.

Start with **reviewed grammatical labels** for Ancient Greek, Arabic and Hebrew. Acquire **new Persian prose** in parallel. For Latin prioritize name-rich prose, charter vocabulary and contrasting authors.

This is an acquisition and evaluation plan. The [v3 scorecard](validation/nlp/v3/scorecard.json) describes the actual run. The inventory below uses the [CrispFolio source register at 67258dd1](https://github.com/CrispStrobe/CrispFolio/blob/67258dd12c311f6de6493500d57eb04d08845bfd/docs/SOURCES.md) and [HF audit manifests at 367369bf](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/367369bf22532f512d5437ff9c759f08babc27b6/audit). The counts describe collections. They overlap across editions and with v3.

The [modern Arabic annotation panel](validation/nlp/arabic-split-distillation/README.md#modern-arabic-annotation-panel) reserves 48 passages from 48 IAHLT documents for independent POS review. It includes no predictions. Annotate boundaries, noun and adjective ambiguity, proper names and unknown words in context.

The [SALMA corpus](https://huggingface.co/datasets/SinaLab/SALMA-Arabic_Sense_Annotated_Corpus) is a CC BY 4.0 candidate for modern Arabic. Its [paper](https://aclanthology.org/2023.arabicnlp-1.29/) reports about 34,000 tokens collected from media sources and annotated for word senses. The [official access form](https://docs.google.com/forms/d/e/1FAIpQLSf_VaZUYU1-OOAgWovM64LKPMUeJb5lwkN5l0io6y6gM7vLjA/viewform) requires an institutional email. After obtaining the files, verify the provenance and coverage of the morphology labels and screen for overlap before using them. SALMA did not enter this training run.

The [Persian proper-noun comparison](validation/nlp/persian-names/README.md) uses CC BY 4.0 MultiCoNER names as weak supervision. On PerDT it gains 78 correct proper nouns and 28 overall decisions. Seraji has no scored proper nouns and loses 153 decisions. Use the independent Persian review panel to agree on a convention before extending the Persian POS labels. The [CPPOS paper](https://arxiv.org/abs/2310.00572) describes more than 520,000 annotated colloquial tokens. Its [data repository](https://github.com/zekavat-ITRC/Zekavat-Dataset/tree/main/Postagger-chunker) provides files without a clear dataset license. The paper's license does not establish training rights for those files.

## Remaining gaps with the released models

The [default model audit](validation/nlp/context/README.md) includes the [continued Arabic model](validation/nlp/followup/README.md). The following counts are minimum net improvements for 95% on the existing test denominators. They should guide independent annotation projects. Keep the tests reserved for evaluation.

| Language | Active Q8 POS | Net gap | Annotation priorities |
| --- | ---: | ---: | --- |
| Arabic | 94.79% | 51 | Resolve the boundary between X and nouns in unrelated modern prose. The current model makes 420 swaps between these labels. Review 231 noun/adjective swaps separately. |
| Ancient Greek | 87.50% | 1,569 | Retain expanded Greek and prioritize independent particle and proper-name labels. The six-epoch follow-up lost 91 correct tags on Perseus. |
| Hebrew | 91.81% | 59 | Collect human labels outside Knesset. Review construct forms, common and proper nouns and the 25 noun/verb swaps. |
| Persian | 93.10% | 452 | Add independent name-rich prose. The student still labelled 592 proper nouns as common nouns. |
| Latin | 96.07% | 0 | Measure transfer to new authors and review the 210 noun/verb swaps. |

The [three-seed Hebrew comparisons](validation/nlp/replay/README.md#matched-hebrew-runs) use [public-domain editions from CrispFolio](validation/nlp/hebrew-classics.md). Reserve independent commentary and narrative samples for human annotation. Parliamentary speech provides little evidence about how well a model will handle a new historical genre.

The Arabic experiments used 27 training books plus the Arabic IAHLT training text. Reserve entire works for a separate historical evaluation. Score each genre on independent labels.

CrispFolio added [1,541 Arabic reports from al-Ṭūsī](https://github.com/CrispStrobe/CrispFolio/blob/021815de/docs/ARABIC_TUSI.md) during the run. The Tier A snapshot is a candidate for an independent hadith panel after screening parallels against the previous collections. It carries no reviewed POS labels. Keep the [20-page al-Āǧurrūmiyya witness](https://github.com/CrispStrobe/CrispFolio/blob/50bf53f8/docs/ARABIC_WIKISOURCE_AJURRUMIYYA.md) in the evaluation-only tier because of its CC BY-SA terms. Neither collection entered this training run.

## What changed after the first comparison

Using the full pinned Greek training works and a fresh 14-epoch run closed 471 of the 2,040 missing correct tags on Perseus. This leaves 1,569. At 14 epochs the expanded sample scored 344 more tokens correctly than the capped sample. More training examples also mean more optimizer updates per epoch. Hebrew component labels closed 12 of 81 on Knesset, with an interval spanning zero. Persian gained 19 correct tags with similarly uncertain evidence. Neither Arabic component training nor the additional unvocalized copies improved PADT. Prioritize reviewed annotations and genre coverage over further automatic copies. The [follow-up report](validation/nlp/refinement/README.md) keeps these experiments separate from the original counts below.

In the expanded Greek model, 496 adverbs were labelled coordinating conjunctions and 448 common nouns became proper nouns. Prioritize particle usage in independent continuous prose and names in narrative. The experimental Hebrew model still made 31 noun/verb swaps. In the Persian continuation run 589 proper nouns became common nouns. Sample name-rich prose and review token boundaries before extending automated annotations.

## Where labels would help most

These counts use [the compact Q8 evaluation](validation/nlp/v3/scorecard.json), supplied token boundaries and the original 16-tag masks. The gap is the minimum **net** number of additional correct tags needed to reach 95% on the same denominator. Use the patterns to design annotation guidelines and select independent training material. Keep the benchmark sentences out of training and model selection.

| Language | Wrong tags | Net gap | Frequent confusions from gold to prediction |
| --- | ---: | ---: | --- |
| [Ancient Greek](validation/nlp/v3/grc.test.json) | 3,086 | 2,040 | 620 adverbs became coordinating conjunctions, 547 nouns became proper nouns, 682 noun/adjective swaps |
| [Arabic](validation/nlp/v3/ar.test.json) | 3,394 | 2,218 | 769 X/noun swaps, 639 noun/adjective swaps, 289 numerals became nouns |
| [Hebrew](validation/nlp/v3/he.test.json) | 173 | 81 | 33 noun/verb swaps and 32 common/proper noun swaps |
| [Persian](validation/nlp/v3/fa.test.json) | 1,792 | 604 | 605 proper nouns became nouns, 145 went the other way and 521 noun/adjective swaps occurred |
| [Latin](validation/nlp/v3/la.test.json) | 1,278 | 0 | 240 noun/verb swaps and 117 pronouns became determiners |

For Persian, better name recognition can address a third of all errors, but reversing every NOUN decision would create false positives. Annotate ambiguous common words and names in context. For Greek, even correcting all three groups above without any regressions would still leave a gap. Review conflicting tag conventions across the biblical and prose sources before pooling labels. For Arabic, separate genuine foreign or unclassifiable text from missing labels. Apply a loss mask to unknown targets and retain legitimate X annotations.

## Training experiments

1. Establish one reviewed development set per genre. Measure split boundaries, representative selection and POS separately on the same surfaces. Compare oracle expansions with predicted ones only on those development sets.
2. Keep the current compact network as a control. Compare character features plus joint morphology and lemma prediction with the POS-only network. Use source-specific heads for incompatible stem and surface inventories. Mix predicted and supplied expansions during training to reduce the change in inputs at inference.
3. On permissive texts, compare hard teacher tags against temperature-calibrated probability targets. Retain the supplied gold labels, review high-disagreement cases and record the origin of each training label. Evaluate the teacher separately. Require gains on held-out works before spending time on quantization.
4. Pretrain a shared encoder on deduplicated permitted text only if the annotation and segmentation experiments leave large unseen-word gaps. Compare languages separately and retain language-specific normalization. A shared architecture alone does not demonstrate transfer.

## Source shortlist

| Priority | Language and compact v3 POS | First experiment |
| --- | --- | --- |
| 1 | Ancient Greek 85.25% | V3 used 89,550 supplied labels and 133,878 teacher labels. Align CC0 `nestle1904` lemma and form fields to CC BY 4.0 `sblgnt` MACULA labels by verse. Keep all versions of a verse together. Review particles, adverbs and conjunctions in the CC0 Greek of Plato and Aristotle separately. For patristic language, sample corrected volume 9 of `patrologia-graeca-works` first. The wider 1,985-work CC BY 4.0 collection has 21.9 million OCR words and needs transcription checks. |
| 2 | Arabic 85.58% | The new POS head used 224,001 teacher-labelled surfaces. Restore [MASAQ v3](arabic-training.md) stem supervision with a separate loss for agreement with contextual POS. Preserve Tanzil verbatim and the original surah splits. [HQ-AR](https://github.com/CrispStrobe/CrispFolio/blob/67258dd1/docs/hq-arabic-etexts.md) has 122 Hindawi volumes plus four prose editions and Galen, all with CC BY 4.0 attribution. Extend the 16-author sample with unseen works on philosophy, theology and logic. Strip modern introductions in derived inputs. |
| 3 | Hebrew 90.62% | The [MACULA sample](validation/nlp/hebrew-biblical/README.md) improves pointed and bare Jonah with twelve Genesis training chapters. Extend by whole books and retain the modern controls. Omit the UBS and gloss columns. Validate prefix and suffix projection with manually segmented passages from the 33 `bible-commentaries` works (27 public domain, five CC0, Rashi CC BY 4.0). Reserve separate biblical, rabbinic and medieval tests. [HQ-HE](https://github.com/CrispStrobe/CrispFolio/blob/67258dd1/docs/hq-hebrew-etexts.md) has 14 public-domain editions. Two predominantly Aramaic editions account for 332,345 of 332,371 marked words and should stay separate. |
| 4 | Persian 92.46% | The public-domain Persian Bible overlaps existing pesOPV training. Add new, explicitly reusable edited prose in history, philosophy and modern reporting. Commission sentence-level annotation of names, ezafe, compound verbs, clitics and zero-width non-joiners. Keep original spellings and byte offsets. Hold out entire publications. |
| 5 | Latin 95.72% | V3 used 258,146 teacher-labelled training tokens. Draw independent theology, legal and charter samples from [279 pinned TEI payloads](https://github.com/CrispStrobe/CrispFolio/blob/67258dd1/docs/MEDIEVAL_ETEXTS.md) in `tool/medieval_etexts.json`. Prefer explicit CC BY 4.0 headers and Latin body text. Exclude mixed-language material, apparatus and duplicate Aquinas passages. Review enclitics, participles and noun/verb ambiguity. |

For hadith, use the seven Arabic-text collections identified in [the vocalized source manifest](https://github.com/CrispStrobe/CrispFolio/blob/67258dd1/tool/arabic_vocalized_sources.json) under the Unlicense declaration. Preserve v2 chapter reservations, cluster parallel narrations across collections and review isnād and matn separately. The origin of the vowel marks is undocumented. Treat them as input features. ClArTTS al-Māwardī text (CC BY 4.0) is another candidate for the effect of pointing. Keep the separate ODbL/DbCL hadith database out of training.

The expanded [Sefaria catalogue](https://github.com/CrispStrobe/CrispFolio/blob/ac51f9670f6203d839332fe3ba4f4f5d5b2c4c4f/tool/sefaria_library_works.json) includes public-domain Mishnah and Jerusalem Talmud commentaries, with licences recorded by edition. Reserve whole authors, exclude shared biblical quotations and distinguish predominantly Aramaic passages. These works supply no reviewed POS labels and did not enter the Biblical Hebrew checkpoint. The IAHLT Hebrew Wiki text carries share-alike terms and stays outside permissive training.

CrispFolio's [Mishneh Torah commentary manifest](https://github.com/CrispStrobe/CrispFolio/blob/2ac33ca33e1b40c9eea5c17315c8e61925f11952/tool/sefaria_maimonides_works.json) lists 291 commentary texts and 1,379 distinct source parts. It records public-domain terms for 1,260 Friedberg parts, 82 Warsaw 1881 parts and 37 Warsaw–Piotrków 1903–1908 parts. Verify the source edition and terms for each part before using it. Hold out whole commentary families and check shared passages by treatise and section before preparing POS labels. Keep the separately catalogued CC BY-SA code and its Wikisource gap repairs for permitted evaluation only. [CrispFolio source notes](https://github.com/CrispStrobe/CrispFolio/blob/2ac33ca33e1b40c9eea5c17315c8e61925f11952/docs/SOURCES.md)

## Merged CrispFolio changes and exclusions

- [Six additional Tashkeela e-texts](https://github.com/CrispStrobe/CrispFolio/blob/a85e772b1b6cda5eccea87db362e63ec91ca62d0/docs/ARABIC_TASHKEELA_2.md) add legal prose, early biography and devotional material. The GPL-2.0 collection stays outside training. For vowel cross-checks, verify readings against the cited editions before treating any supplied mark as ground truth.
- [Four additional al-Ṭūsī volumes](https://github.com/CrispStrobe/CrispFolio/blob/044155ae5ab5ad66e037b67726253d327082451a/docs/ARABIC_TUSI.md#volumes-25) supply 5,467 CC BY 4.0 reports. The [blind review panel](https://github.com/CrispStrobe/CrispFolio/pull/123) reserves 32 passages for independent POS annotation. Check parallel reports and recurring chains against training even when the six-word overlap screen finds no match.
- [Five OpenITI philosophy witnesses](https://github.com/CrispStrobe/CrispFolio/blob/7351801f/docs/OPENITI_READINGS.md#logic-and-philosophy) include Ibn Sīnā's logic and metaphysics and al-Ġazālī's logic. Their CC BY-NC-SA 4.0 terms limit them to permitted cross-checks. The logic witness with known omissions and repetition is unsuitable for blind alignment evaluation.
- [New Migne volumes](https://github.com/CrispStrobe/CrispFolio/blob/9bcdd15543998b6a5410e01e5ff5d34e8c2b3202/docs/GREEK_OCR.md#what-becomes-of-it) include corrected Greek from volumes 128, 145 and 154. The later [volumes 106, 140 and 150](https://github.com/CrispStrobe/CrispFolio/blob/4957ff17/docs/GREEK_OCR.md#what-becomes-of-it) add about 749,000 Greek words by the catalogue count. The reported long-word coverage is a vocabulary check. Sample aligned scan pages to measure transcription accuracy before choosing passages for POS annotation.


- [Latin canon law and the Council of Trent](https://github.com/CrispStrobe/CrispFolio/blob/3ed96b0426a45a5b263f47f31e99d8231820abad/docs/CHURCH_SOURCES.md) offer different checks on legal prose. The 2,414 canons in `church.cic1917` are candidates for a held-out legal sample. Keep the historical statutes separate from modern editorial material. Group parallel Fontes passages by canon and exclude quoted passages shared with training before annotation. The 496 Latin passages in `church.trent-la` use a CC BY-SA transcription. Use them only for cross-checks. Neither collection entered the published models.
- [Greek column recovery](https://github.com/CrispStrobe/CrispFolio/blob/3ed96b0426a45a5b263f47f31e99d8231820abad/docs/GREEK_OCR.md) reports mixed columns in volume 15 of the Hexapla. Exclude it and review the recovered readings from the other volumes by page. Sample pages from different typefaces and damage levels, compare against manual transcriptions and measure errors separately for base letters, breathing marks, accents, and word boundaries. Exclude Latin columns, running headers and apparatus. Group parallel editions by work before splitting. Verify each edition's reuse terms before training.

- [PR 75](https://github.com/CrispStrobe/CrispFolio/pull/75) covers 53 Arabic and 156 Latin TEI editions at the pinned HF revision. The headers specify CC BY-SA 4.0. Use only for permitted cross-checks, along with the Wikisource Migne additions in [PR 76](https://github.com/CrispStrobe/CrispFolio/pull/76), Diorisis, and the restricted UD form inventories. Exclude these from vocabulary fitting, pseudo-label generation for training and development selection.
- [PR 77](https://github.com/CrispStrobe/CrispFolio/pull/77) adds Greek variant search by morphology. Use this to locate disagreements for review. Variants from the same passage share a split. [PR 74](https://github.com/CrispStrobe/CrispFolio/pull/74) adds speaker context that can help separate dialogue from narration.

## Decision rule

Pin edition, language, licence, credit and hash before ingestion. Deduplicate quotations and near matches before assigning authors and works. Reserve an independent random sample per genre for two annotators and adjudication. For training, prioritize disagreements between the compact model, teacher and available morphological analyses. Compare extra text alone, corrected splits, auxiliary morphology and soft teacher labels separately on development data. Keep the [existing 16-tag comparison](validation/nlp/v3/README.md), 17-tag scores, exact span-plus-POS F1, unseen-word accuracy and coverage by work. Require 95% separately per language on independent human labels before claiming that target.
