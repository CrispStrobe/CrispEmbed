# Broader biblical supervision for Hebrew POS

This comparison starts from the published [Biblical Hebrew GGUF](../hebrew-biblical/README.md). Both continuations update the character and contextual POS layers and the classifier. The word embedding table, splitter, dependency and entity weights stay fixed. The two arms use the same 192 replay updates, supplement batch sizes, spelling schedule and learning rates. One arm samples its supplementary verses from the original twelve Genesis chapters. The other can also sample from the first eight chapters of Exodus and 1 Samuel.

The source is the [pinned MACULA Hebrew release](https://github.com/Clear-Bible/macula-hebrew/tree/47db250bd55d0d8577f2a94fba114ef16c35b23c/WLC/lowfat). The Westminster Leningrad Codex text is public domain. The morphology layers used here are from MACULA Hebrew Linguistic Datasets, © 2022–2024 Biblica, Inc., and Open Scriptures Hebrew Bible contributors under [CC BY 4.0](https://github.com/Clear-Bible/macula-hebrew/blob/47db250bd55d0d8577f2a94fba114ef16c35b23c/LICENSE.md). The projection preserves written forms and unambiguous stem labels in eight coarse categories. It omits cantillation, semantics and glosses.

Ruth remains the biblical development book. Esther is reserved as a complete additional test book. Jonah remains the published comparison. Full-sentence and five-word overlaps with these books and the existing Hebrew sources are excluded from the new supplements. The old replay is screened against the reserved books for this fit. Earlier exposure through the published model or the original teacher cannot be ruled out. No evaluation labels affect either training arm or the checkpoint choice. The report also checks the fixed modern HTB and Knesset panels.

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
