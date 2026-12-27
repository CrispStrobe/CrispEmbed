# Automatic diacritics for Hebrew, Arabic and Ancient Greek

The [Crisp Tashkeel neural pilot](validation/nlp/vowels/README.md) adds an experimental 3.08 MB Arabic model under `crisp-tashkeel`. Use `--skip-marked-words` to preserve partially pointed words. Its word scores require review. The preferred Arabic model remains Ichkil.

Assessment and measurements of 24 December 2026. Open work is in
[PLAN](../PLAN.md#diacritic-restoration--24-december-2026). The pilot is available on the [CrispFolio](https://github.com/CrispStrobe/CrispFolio/tree/af437257) and [CrispOffice](https://github.com/CrispStrobe/CrispOffice/tree/669463f26) feature branches.

The task is labelling, not rewriting. Each letter of the input gets a set of
marks, and the letters themselves cannot change. Seq2seq models and general
language models do not guarantee that, so they serve as references at most.

## Measurements

The texts are written by `tools/diacritics/panels.py` from pinned sources and
checked against the hashes in `tests/results/diacritics/panels.json`.
`tools/diacritics/score.py` scores any system on them. All results, with the
hashes of the models, are in
[baselines-20261224.json](../tests/results/diacritics/baselines-20261224.json).
They replace the first figures of this assessment, which differed by up to 0.7
points (WikiNews: 12.3 % wrong words then, 11.7 % now), partly because the
Arabic texts were cut into words in another way.

A word is right if all its marks are. "Unknown" are words whose letters do not
occur in the training text.

**Biblical Hebrew.** 22,779 words of Ruth, Jonah, Malachi, Ecclesiastes and
Isaiah (Westminster Leningrad Codex, qere read, accents and meteg removed,
qamats qatan folded). The lookup learnt from 30 other books; four more are kept
to choose settings.

| Method | Words right |
|---|---:|
| Nakdimon v2 alone | 58.1 % |
| Most frequent pointing of the same letters | 65.3 % |
| The same, given the previous word | 67.0 % |
| Lookup, and Nakdimon for unknown words | 69.8 % |
| Upper bound of a lookup: the right pointing is among those seen | 78.9 % |

14.8 % of the words are unknown to the lookup. Nakdimon gets 30.3 % of them
right. No existing model is good enough for Biblical Hebrew, so one has to be
trained.

A model of our own (4.9M weights in the layout of Nakdimon, trained for 16 epochs
on the other books of the Leningrad Codex alone) did not reach the goal of a clear
win: 69.0 % alone, and 69.9 % for the words that the lookup does not know, where
Nakdimon gives 69.8 %. It had 75.0 % on the four books by which the epoch was
chosen, which are easier. It is not published
([record](../tests/results/diacritics/hebrew-bible-model-20261224.json)).

It is of more use where it also decides words that the texts leave in doubt. With
the readings by neighbouring words in CrispFolio, and a model for those below 90 %,
the same books have 72.2 % (own model), 65.8 % (Nakdimon) and 68.8 % (no model) of
the words right. This was measured after the goal was missed, with another scorer,
so it is a hint for the next model and not a pass.

**The next model**, of the same size, learnt from the Bible and the Mishnah
together for 16 epochs
([record](../tests/results/diacritics/older-hebrew-model-20261224.json)):

| Words right | Bible | Mishnah |
|---|---:|---:|
| Lookup, and Nakdimon for unknown words | 69.8 % | 79.4 % |
| This model alone | 70.5 % | 80.7 % |
| Lookup, and this model for unknown words | 70.3 % | 80.7 % |

By this measure the win on the Bible is small. Together with the readings by
neighbouring words of CrispFolio it is not: 76.0 % of the words of the test books
are right, and 72.0 % without a model. The model decides there where the texts are
in doubt and it is surer than they are. That rule was chosen on the books for
tuning (81.1 against 78.6 % if the model always decides), and the test books were
scored once with it. `f16` and `q8_0` have the same share of words right as F32 to
within 0.01 points. The model is
[published](https://huggingface.co/cstr/older-hebrew-points-GGUF).

**Mishnah.** 14,085 words of six tractates, one of each order, from the edition
after the Kaufmann manuscript (Dan Be'eri; public domain, from Sefaria). The
other vocalised Mishnah there, Torat Emet, is CC BY-NC and not used.

| Method | Words right |
|---|---:|
| Nakdimon v2 alone | 67.9 % |
| Most frequent pointing in the other tractates | 73.9 % |
| The same, given the previous word | 75.6 % |
| Lookup, and Nakdimon for unknown words | 79.4 % |
| Upper bound of a lookup | 82.6 % |

**Arabic.** Only letters that carry a mark in the reference are scored, so the
figures are not comparable with published ones. "Without endings" leaves out the
last letter of each word, where most case endings stand.

| Text | Model | Marks wrong | Words right | Without endings |
|---|---|---:|---:|---:|
| CATT benchmark (news, 11,236 words) | Ichkil 0.3 | 3.9 % | 88.9 % | 93.6 % |
| | CATT encoder-decoder | 6.7 % | 82.5 % | 89.6 % |
| | CATT encoder-only | 7.1 % | 80.8 % | 88.3 % |
| | Shakkala | 14.6 % | 63.1 % | 75.6 % |
| WikiNews (17,001 words) | Ichkil 0.3 | 4.0 % | 88.3 % | 94.3 % |
| Fadel test, first 600 lines (classical, 29,205 words) | Ichkil 0.3 | 1.7 % | 96.3 % | 97.9 % |
| Qur'an, 500 verses, Uthmani spelling (5,398 words) | Ichkil 0.3 | 10.8 % | 78.9 % | 84.4 % |
| Van Dyck's Bible, five books (20,419 words) | Ichkil 0.3, Q8 | 4.9 % | 87.3 % | 90.7 % |
| | CATT encoder-decoder | 7.0 % | 82.0 % | 86.6 % |
| | CATT encoder-only | 6.7 % | 81.8 % | 86.1 % |

`q8_0` changes no figure for Ichkil by more than 0.07 points. CATT and Shakkala
figures come from the outputs in CATT's own repository. The authors of Ichkil
removed the test sets from its training data by an 8-gram filter; this was not
checked. The Qur'an figure includes differences of spelling.

Van Dyck's Bible of 1865 is in the public domain and not from Tashkeela: Ruth,
Proverbs, Jonah, Mark and Ephesians, from [eBible.org](https://ebible.org/arb-vd),
with a plain alif for one with wasla. There Ichkil has 9 points fewer than on the
Fadel test, which is from Tashkeela, so expect about one word in eight to be wrong
in literary prose that it has not learnt from. On every other verse, 1.1 of these
12.7 points are the vowel on an alif that begins a sentence (اَلْحِكْمَةُ), which
Ichkil leaves out; the others are other readings. CATT was run with its own code by
`tools/diacritics/catt.py` ([record](../tests/results/diacritics/arabic-vandyck-20261226.json)). Shakkala was not, as it is far behind on news.

**Ancient Greek.** 752,317 words by 12 authors, learnt from 9.2 million words by
other authors ([Perseus](https://github.com/PerseusDL/canonical-greekLit),
CC BY-SA 4.0). Case is ignored and the grave counts as an acute.
The test authors are Antiphon, Bacchylides, Barnabas, Callimachus, Euripides, Homer,
Parthenius, Philostratus, Polybius, Ptolemy, Xenophon and the New Testament.

| Method | Words right |
|---|---:|
| Most frequent form of the same letters | 90.4 % |
| The same, given the previous word | 91.4 % |
| A model of our own alone | 92.7 % |
| Given the previous word, and the model for unknown words | 94.4 % |
| Upper bound of a lookup: the right form is among those seen | 95.5 % |

The model has the layout of those for older Hebrew (4.9M weights) and learnt for 14
epochs from Perseus without the authors for tuning and test
([record](../tests/results/diacritics/greek-model-20261224.json)). It gets 77.0 % of
the words right that the lookup does not know. `q8_0` (12.3 MB) differs from F32 in
352 of the 752,317 words and has the same share right. The panel has no punctuation,
which the model knows from half of its training text. The model is
[published](https://huggingface.co/cstr/ancient-greek-accents-GGUF).

It writes a grave as an acute, since that depends only on what follows. CrispFolio
puts the grave back, and lets the model decide words that its texts leave in doubt.
There, with a grave apart from an acute, 96.9 % of 152,897 words in five works by four
of the test authors are right, and 84.8 % without a model: Antiphon 97.3, Xenophon 98.0,
Philostratus 96.9, Euripides 89.3 %. The rule was chosen on three works by authors for
tuning, and these works were run once.

Stoicheia was not measured. With 405M weights it would have to be much better to be
worth its size.

**Rules instead of a model.** [Crisp Diacritics](https://github.com/CrispStrobe/crisp-diacritics)
0.2.0 marks texts with the substitution rules of fonts, learnt from the same kind of
texts. It needs no model and is far faster. Same scoring, 25 December 2026:

| Text | Words | Rules | Model |
|---|---:|---:|---:|
| CATT benchmark (Arabic news) | 11,236 | 74.6 % | 88.9 % (Ichkil) |
| WikiNews (Arabic) | 17,001 | 78.9 % | 88.2 % (Ichkil) |
| Fadel test, first 600 lines (classical Arabic) | 29,205 | 78.1 % | 96.3 % (Ichkil) |
| Dicta test texts (modern Hebrew) | 6,123 | 76.9 % | 91.3 % (Nakdimon) |
| Nakdimon test texts (modern Hebrew) | 20,816 | 83.7 % | 90.5 % (Nakdimon) |
| Mishnah | 14,085 | 79.2 % | 80.7 % (older-hebrew-points) |
| Euripides (tlg015) and Xenophon (tlg008) | 15,604 | 92.4 % | 92.2 % (ancient-greek-accents) |

Both Greek works are held out from both. The rules contain the whole Bible, so that it
is no test of them, and they may have seen parts of the Mishnah. In the Qur'an 111 lines
of theirs could not be compared.

Rules and model err in different words. In 9,029 words of the Mishnah they agree on
74.5 %, and 94.5 % of those are right; one of the two is right in 90.2 % of all words. In
9,005 words of the Greek works they agree on 88.8 %, 95.8 % of those are right, and one of
the two is right in 94.8 %. Where they disagree, a reader should look.

**Rabbinic and medieval Hebrew.** Two more texts that no model here was trained on, about 6,000
words each, frozen as panels: Rashi on Genesis and Leviticus (London 1929-1934, public domain)
without the words that he quotes in bold, and Berakhot and Peah of the Jerusalem Talmud
(Guggenheimer, CC BY) without the Mishnah. Licences as stated by Sefaria. Words right:

| Method | Rashi | Jerusalem Talmud |
|---|---:|---:|
| Rules of Crisp Diacritics | **83.4 %** | **68.5 %** |
| older-hebrew-points Q8 | 69.7 % | 56.9 % |
| Nakdimon v2 | 71.6 % | 59.1 % |
| Most frequent pointing in Bible and Mishnah, given the previous word | 70.4 % | 58.6 % |
| Lookup there, and older-hebrew-points for unknown words | 73.8 % | 62.3 % |

The model has read too little: the Bible and the Mishnah lack 14 and 22 % of these words, and it
points only 35 and 19 % of those as printed (rules: 62 and 37 %). The rules have also read
literature of Project Ben-Yehuda and six rabbinic works. As far as their documentation says,
neither text is among them. The Kuzari of Project Ben-Yehuda may be, so it is no test. Editors
differ in what they point, above all in the Aramaic of the Talmud, so 100 % cannot be reached.
[Receipt](../tests/results/diacritics/older-hebrew-rules-20261225.json).

**Trained on more** (first version of [rabbinic-hebrew-points](https://huggingface.co/cstr/rabbinic-hebrew-points-GGUF)). The same model went on for four
epochs with Rashi on Exodus, Numbers and Deuteronomy and 37 other tractates of the Jerusalem
Talmud. Nobody is named for the corrected points of Rashi on Numbers. Words right, Q8, which
equals F32 to 0.01 points:

| Alone | Rashi | Jerusalem Talmud | Mishnah | Bible |
|---|---:|---:|---:|---:|
| older-hebrew-points | 69.7 % | 56.9 % | **80.7 %** | **70.5 %** |
| rabbinic-hebrew-points | 76.5 % | **76.8 %** | 79.9 % | 68.4 % |
| Rules | **83.4 %** | 68.5 % | 79.2 % | |

Talmud passages without repeated runs of three words: 57.5 → 70.6 %. The model is better than
the rules on the Talmud only, and worse than before on the Bible and the Mishnah, so it does not
replace the older one. It is good beside the rules: CrispFolio takes the installed texts first,
then the model where its least certain letter has 0.8 or more, else the rules.

| Installed texts | Fills in | Rashi | Jerusalem Talmud | without repeated runs | Mishnah |
|---|---|---:|---:|---:|---:|
| Bible, Mishnah | rules | 82.6 % | 68.5 % | 70.6 % | 86.6 % |
| | model or rules | **83.7 %** | **74.8 %** | **74.5 %** | **87.3 %** |
| and one tractate | rules | 82.9 % | 75.6 % | 72.4 % | 86.4 % |
| | model or rules | **84.0 %** | **79.1 %** | **75.8 %** | **86.9 %** |
| and all texts of the training | rules | 85.4 % | 81.9 % | 77.1 % | 85.3 % |
| | model or rules | **85.6 %** | **82.4 %** | **78.0 %** | **85.5 %** |

The limit comes from the dev panels, where 0.8 loses at most 0.1 points on Rashi and gains 0.6 to
8.4 on the Talmud. The rules contain the Bible, so it is no test here.
[Receipt](../tests/results/diacritics/rabbinic-hebrew-model-20261226.json).

**And on legends** (second version, published under the same name). The same training with
628,118 more words: *Sefer HaAggadah* by Bialik and Ravnitzky, and legends and history retold by
Levner, Yavetz, Ben-Zion, Meyuhas and Rabinovitz, all from Project Ben-Yehuda (CC0) and by authors
who died by 1945. Runs that share five words in a row with a text for tuning or test are left out.
Words right, Q8, which equals F32 to 0.05 points:

| Alone | Rashi | Jerusalem Talmud | without repeated runs | Mishnah | Bible |
|---|---:|---:|---:|---:|---:|
| older-hebrew-points | 69.7 % | 56.9 % | 57.5 % | 80.7 % | 70.5 % |
| First version | 76.5 % | 76.8 % | 70.6 % | 79.9 % | 68.4 % |
| Second version | **79.6 %** | **77.6 %** | **72.0 %** | **81.4 %** | **70.9 %** |

So it is now at least as good as the older model everywhere. That one stays for its MIT licence.
In CrispFolio, after the Bible and the Mishnah (for the Talmud also Shabbat), and in brackets
after Sefer HaChinukh as well:

| Fills in | Rashi on Leviticus (10,785 words) | Jerusalem Talmud, Berakhot and Peah (16,168 words) |
|---|---:|---:|
| nothing | 76.7 (82.8) % | 74.8 (75.8) % |
| rules | 81.7 (84.7) % | 76.3 (76.8) % |
| second version | 83.7 (85.8) % | 82.0 (82.1) % |
| both | 83.8 (85.7) % | 81.1 (81.2) % |

The rules hardly help beside it any more, and not on the Talmud.
[Receipt](../tests/results/diacritics/rabbinic-hebrew-model-v2-20261226.json).

**And on Metsudah's editions and more prose** (third version, not published yet). Four more epochs
from the second version, with 382,774 more words (`panels.py --only later`): 199,171 from
editions of Metsudah Publications, which Sefaria lists under CC BY (*Kav HaYashar*, Rashi on eight
books of the Prophets and Writings, five prayer books), and 183,603 of prose, fables and reference
works from Project Ben-Yehuda, by authors and translators who died by 1955. Left out are runs that
share five words in a row with a text for tuning or test, and runs with a misprint: a shin
without its dot, two vowels on one letter, or a vowel without a letter. Words right, Q8:

| Alone | Rashi | without repeated runs | Jerusalem Talmud | without repeated runs | Mishnah | Bible |
|---|---:|---:|---:|---:|---:|---:|
| Second version | 79.6 % | 76.9 % | 77.6 % | 70.5 % | 81.4 % | 70.9 % |
| Third version | **80.8 %** | **78.6 %** | **78.4 %** | **72.0 %** | **81.7 %** | **72.0 %** |

"Without repeated runs" are passages with no three words in a row from any training text of the
third version, 2,328 words of Rashi and 1,097 of the Talmud. In CrispFolio, the mean over two samples each of
six works that neither version learnt from (18,999 words: Rashi on Leviticus, Berakhot of the Jerusalem Talmud, Kuzari,
Orchot Tzadikim, Ein Yaakov and Sippurei Maasiyot):

| Learnt from the Bible, the Mishnah and | Texts only | Rules | Second version | Third version | Rules and second | Rules and third |
|---|---:|---:|---:|---:|---:|---:|
| nothing else | 68.9 % | 79.8 % | 79.3 % | 80.5 % | 82.1 % | 82.5 % |
| Sefer HaChinukh | 76.1 % | 81.2 % | 81.7 % | 82.5 % | 82.9 % | 83.3 % |
| and Or HaChaim | 79.3 % | 81.7 % | 82.8 % | 83.4 % | 83.1 % | 83.5 % |

Of these 72 comparisons with the second version, three are worse, by 0.1 points each, all on Rashi.
[Receipt](../tests/results/diacritics/rabbinic-hebrew-model-v3-20261226.json).

### Greek as it is printed

The scores above count a grave as an acute, as the model has no grave. The engine can add what
is missing by rule ([what it does](diacritizer-format.md#what-the-engine-does)). Words that are
exactly those of the two works of Euripides and Xenophon (15,604 words, ancient-greek-accents Q8):

| Text to mark | Marks of the model only | Greek as it is printed |
|---|---:|---:|
| without marks | 72.1 % | 91.0 % |
| 30 % of the words have their marks, in composed letters | 68.2 % | 93.6 % |

Where the edition itself gives the accents, the rule for the grave is right for 99.5 % of them.

### How sure a model is

What a model says of itself is not how often it is right. `tools/diacritics/certainty.py` measures it
([record](../tests/results/diacritics/certainty-20261225.json)); words are "shown" below 0.9:

| Text | Measure | Shown | Wrong among them | Of all wrong words |
|---|---|---:|---:|---:|
| Arabic news, Ichkil Q8 | product over the letters, as it is | 99.8 % | 11.3 % | 100 % |
| | product, fitted on WikiNews | 34.2 % | 24.6 % | 75.0 % |
| | least certain letter, fitted on WikiNews | 27.5 % | 32.9 % | 80.3 % |
| Classical Arabic, Ichkil Q8 | least certain letter, fitted on WikiNews | 15.9 % | 24.7 % | 88.3 % |
| Dicta test texts, Nakdimon F16 | product, as it is | 28.3 % | 28.3 % | 90.9 % |
| | least certain letter, fitted | 24.2 % | 32.8 % | 89.9 % |

Ichkil gives no letter more than about 0.9, so a limit for the product cannot work for it. For Greek
and older Hebrew the two measures rank words about equally well (0.945 both, 0.906 and 0.902). There CrispFolio compares the product with the
shares of its texts, and the fitted values made that worse: 88.9 instead of 89.1 % of the Medea.

### Other readings of doubtful words

`crispembed_diacritizer_read_words` gives each word the probability of the choice where the model is
least sure, and words below a limit get other readings, the likeliest first. Here for the limit 0.8,
with the words that stand alone in up to 6,300 words of each text:

| Text | Words right | Doubtful | Of all wrong words | Second reading right | Second or third |
|---|---:|---:|---:|---:|---:|
| Arabic news, Ichkil Q8 | 88.5 % | 18.1 % | 66.5 % | 47 % | 63 % |
| Classical Arabic, Ichkil Q8 | 95.4 % | 10.5 % | 78.1 % | 63 % | 73 % |
| Dicta test texts, Nakdimon F16 | 91.6 % | 14.7 % | 76.9 % | 38 % | 48 % |
| Euripides and Xenophon, ancient-greek-accents Q8 | 91.8 % | 9.0 % | 59.2 % | 49 % | 82 % |
| Mishnah, older-hebrew-points Q8 | 79.9 % | 23.9 % | 73.1 % | 28 % | 38 % |

The last two columns are shares of the doubtful words that are wrong. The probability is not fitted as
above, and the marked text is the same with and without the readings.

### Does an Arabic word analyser help to choose?

No. [Camel Morph](https://huggingface.co/cstr/camel-morph-msa-v1.0) knows which marks a word of today's
Arabic can have, apart from its context. `tools/diacritics/analyser.py` asks it about the doubtful words
of Ichkil Q8 (below 0.8, up to four other readings, endings left out of the comparison), in some 3,000
words of each text:

| Text | Doubtful, wrong | Another reading that the analyser knows: gained, lost | Right among the first two others: by the model, known ones first | Unknown readings left out: others kept, right ones kept |
|---|---:|---:|---:|---:|
| Arabic news | 231 | 12, 14 | 144, 145 | 50 %, 75 % |
| Classical Arabic | 111 | 9, 6 | 87, 86 | 55 %, 83 % |
| WikiNews | 284 | 21, 12 | 183, 185 | 53 %, 79 % |

Taking a known reading instead of an unknown one changes the words by 0.1 % in sum, and most of what it
spoils are names (السُّعُودِيَّة). Leaving out unknown readings loses a fifth of the right ones. So the
engine does not use the 12 MB of the database, and the order of the model stays.

## Corrections to the first proposal

| Proposal | Finding |
|---|---|
| Greek is not covered | It needs a lane of its own. [Stoicheia](https://arxiv.org/abs/2608.07249) (405M parameters, [Apache-2.0](https://huggingface.co/Ericu950/Stoicheia-fold-0)) has a separate plane for diacritics and can fill it. A model of our own with 4.9M weights does it now, see above. |
| CATT first | Ichkil first. It is more accurate on CATT's own benchmark, has 5.6M parameters, and reads digits and punctuation, which CATT's vocabulary lacks. CATT stays as a comparison. |
| Ichkil is mainly for modern Arabic | Tashkeela, Shamela and Hadith are among its training data. Its authors report 2.32 % wrong marks on the classical Fadel test and 2.14 % on news. |
| Shakkala may be better on historical texts | It is far behind on news. On classical text it is unmeasured here. A TensorFlow model of 2017 gets no port without a measured win. |
| Nakdimon as described | [Version 2](https://github.com/elazarg/nakdimon) (December 2026) is a new model: two bidirectional LSTM layers, 5.3M parameters, 21 MB. It is trained on modern Hebrew and fails on the Bible. |
| Dicta offers no weights | [DictaBERT-large-char-menaked](https://huggingface.co/dicta-il/dictabert-large-char-menaked) is published under CC BY 4.0 (1.2 GB). Its card excludes biblical, rabbinic and premodern Hebrew and poetry. The Nakdan service with its rabbinic mode is something else and has no published weights. |
| Interscript is weak (24.8 % DER) | Superseded. `heb-vocalized-plane-3.0` reports 6.61 % on Nakdimon's test, in 0.39 GB. |
| ONNX first, ggml at P2 | ggml from the start. ONNX Runtime and PyTorch are references for parity and are not shipped. |
| Exclude Tashkeela for its GPL | This excludes training on it. It does not settle the published models: Ichkil, CATT, Shakkelha and probably Shakkala were all trained on Tashkeela or data derived from it. See below. |
| Westminster Leningrad Codex as training data | Right. The text is in the public domain; only the morphology of Open Scriptures is CC BY 4.0. |

## Licences

- **Published weights** are used under the licence their publishers state, as a
  separate download with attribution, never inside an app binary. The model
  card names the training data, including Tashkeela (GPL-2.0).
- **Our own training** uses only texts whose licence is clear: public domain,
  CC0, CC BY, and CC BY-SA if the weights are published as CC BY-SA. No
  Tashkeela or data derived from it, and no labels made with Dicta's service.
- The Nakdimon corpus names no licence for its modern works. The weights are
  MIT; the corpus is not used for training.

## Rules for every implementation

1. Removing the added marks gives back the input exactly, including spaces,
   punctuation, tatweel, final letters and the order of existing marks.
2. Marks already present are kept. A prediction only adds to them.
3. Every added mark says where it comes from: an edition, the lookup or a model.
   Model output is never presented as the reading of an edition.
4. A known quotation takes the pointing of a named edition.
5. The spelling as written stays. Models that drop or add vowel letters, as
   Menaked does by default, run in the mode that keeps them.
6. Cantillation marks and Qur'anic recitation marks come from an edition only.
