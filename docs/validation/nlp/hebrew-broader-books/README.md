# Broader biblical supervision for Hebrew POS

This comparison starts from the published [Biblical Hebrew GGUF](../hebrew-biblical/README.md). Both continuations update the character and contextual POS layers and the classifier. The word embedding table, splitter, dependency and entity weights stay fixed. The two arms use the same 192 replay updates, supplement batch sizes, spelling schedule and learning rates. One arm samples its supplementary verses from the original twelve Genesis chapters. The other can also sample from the first eight chapters of Exodus and 1 Samuel.

The source is the [pinned MACULA Hebrew release](https://github.com/Clear-Bible/macula-hebrew/tree/47db250bd55d0d8577f2a94fba114ef16c35b23c/WLC/lowfat). The Westminster Leningrad Codex text is public domain. The morphology layers used here are from MACULA Hebrew Linguistic Datasets, © 2022–2024 Biblica, Inc., and Open Scriptures Hebrew Bible contributors under [CC BY 4.0](https://github.com/Clear-Bible/macula-hebrew/blob/47db250bd55d0d8577f2a94fba114ef16c35b23c/LICENSE.md). The projection preserves written forms and unambiguous stem labels in eight coarse categories. It omits cantillation, semantics and glosses.

Ruth remains the biblical development book. Esther is reserved as a complete additional test book. Jonah remains the published comparison. Full-sentence and five-word overlaps with these books and the existing Hebrew sources are excluded from the new supplements. The old replay is screened against the reserved books for this fit. Earlier exposure through the published model or the original teacher cannot be ruled out. No evaluation labels affect either training arm or the checkpoint choice. The report also checks the fixed modern HTB and Knesset panels.

## First hosted fit

| Supplied-token panel | Targets | General Hebrew | Released Biblical Hebrew | Genesis continuation | Broader-books continuation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jonah, pointed | 553 | 177 (32.01%) | 356 (64.38%) | 391 (70.71%) | 418 (75.59%) |
| Jonah, unpointed | 553 | 390 (70.52%) | 425 (76.85%) | 430 (77.76%) | 449 (81.19%) |
| Esther, pointed | 2,420 | 849 (35.08%) | 1,521 (62.85%) | 1,681 (69.46%) | 1,709 (70.62%) |
| Esther, unpointed | 2,420 | 1,673 (69.13%) | 1,734 (71.65%) | 1,782 (73.64%) | 1,771 (73.18%) |
| Knesset | 1,844 | 1,693 (91.81%) | 1,687 (91.49%) | 1,682 (91.21%) | 1,684 (91.32%) |
| HTB | 8,494 | 6,921 (81.48%) | 6,981 (82.19%) | 6,950 (81.82%) | 6,986 (82.25%) |

The matched input keeps 266 Genesis verses with 3,314 written words. The expanded supplement adds 355 retained verses with 5,171 written words. The Genesis partition has the same digest as the original fit. On Ruth development the broader continuation ends with 650 correct pointed targets against 626 for the control, out of 984. Both Q8 exports match all 45 decisions in the native reference panel. No additional F16 overrides were needed for this check.

Relative to the published Biblical checkpoint, the broader continuation gains 11.21 points on pointed Jonah and 7.77 points on pointed Esther. The paired verse-bootstrap intervals are +7.85 to +14.65 and +6.36 to +9.21. Relative to the matched Genesis continuation, the same gains are +4.88 and +1.16 points. The Esther interval spans zero. These intervals resample verses within each book and do not estimate transfer to other books. [First-run receipt](first.json)

## Second seed

The repeat again reached 418 of 553 on pointed Jonah (75.59%) and reached 1,682 of 2,420 on pointed Esther (69.50%). Relative to the published Biblical checkpoint, the gains are +11.21 and +6.65 points. Both paired intervals are above zero. The broader books outperform the matched Genesis-only continuation on pointed Jonah in both runs. The extra gain on Esther over that matched control has an interval spanning zero in both runs. [Second-run receipt](repeat.json)

The broader model gains 24 and 22 correct unpointed Jonah tags over the existing Biblical release. It gains 37 and 27 on unpointed Esther. On Knesset it scores 1,684 and 1,686, compared with 1,687 for the original Biblical model and 1,693 for general Hebrew. HTB scores are 6,986 and 6,993, compared with 6,981 and 6,921. Neither change from the original Biblical model is clear on the modern panels. General Hebrew remains the default.

All four Q8 endpoints preserve the 45 reference POS decisions. The first-seed broader endpoint is the optional checkpoint for this release. These measurements cover the coarse labels and supplied token boundaries, with full POS and new genres outside their scope.

## Try the checkpoint

Download [the Q8 checkpoint](https://huggingface.co/cstr/CrispNLP-GGUF/tree/main/hebrew-biblical-broader) and check [its SHA-256](SHA256SUMS). Current source builds of CrispEmbed also resolve the pinned model alias.

```sh
crisp-ar --language he --model he_v3_biblical-broader-q8_0.gguf 'וַיְהִי בִּימֵי אֲחַשְׁוֵרוֹשׁ'
crispembed --nlp he nlp-he-v3-biblical-broader 'וַיְהִי בִּימֵי אֲחַשְׁוֵרוֹשׁ'
```

The [runtime comparison](runtime-qa.json) verified UTF-8 token offsets and identical native and Chromium JSON for 36 tokens across five biblical and mixed-register examples. The browser catalogue uses the same pinned file.

## Reproduce

Use the [continuation setup](../../../../tools/nlp/V3.md) to restore the pinned Hebrew replay, v2 syntax base, splitter and native tools. Place the [released general Hebrew GGUF](https://huggingface.co/cstr/CrispNLP-GGUF/resolve/934d40a24a42e39d5a577bf756dae58f9e01f211/distilled/he_v3_distilled-q8_0.gguf) at `baseline/he.gguf` and the [Biblical Hebrew GGUF](https://huggingface.co/cstr/CrispNLP-GGUF/resolve/a63f88828904e1e6f10325caf844c6f6d5e92772/hebrew-biblical/he_v3_biblical-q8_0.gguf) at `baseline/he-biblical.gguf`. The two catalogue entries pin the model hashes. The native build needs `eval-crisp-ar`, `crispembed-quantize` and `crispembed-diff-arabic`.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp
python tools/nlp/fetch_ud.py iahlt-knesset data
python tools/nlp/fetch_ud.py he_htb data
python tools/nlp/hebrew_broader_source.py
python tools/nlp/hebrew_broader_fit.py --threads 4
bash tools/nlp/eval_hebrew_broader.sh
```

The native checks compare logits and decisions with the F32 reference. If Q8 changes a decision on the fixed panel, the quantization sweep tests which tensor groups need F16 and selects the smallest matching result before measuring the held-out books.
