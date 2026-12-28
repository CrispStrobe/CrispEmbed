# Matched Tafsir encoder comparison

This experiment starts with the published Tafsir mixed-precision checkpoint. The three arms train the final classifier, the character encoder and classifier, or all contextual layers and the classifier. The word embedding table is frozen. All arms use the same 384 replay and Tafsir batches, the same reserved surahs, and the same temperature-scaled replay loss. The added layers use one fifth of the classifier learning rate.

The supervised loss covers the nominal and finite-verb classes used in the existing [Tafsir evaluation](../arabic-tafsir/README.md). Training uses the same pinned CC BY 4.0 Tafsir Center annotations and the existing permissive Arabic replay. Both the pointed and unpointed views preserve the original word labels. Whole and five-word overlaps with the reserved partitions are excluded from replay. Development selects by pointed agreement, unpointed agreement and then modern POS. The report compares all three fixed endpoints on reserved surahs, PADT and PUD. It also checks raw span and tag F1 for the development-selected arm.

## Hosted run

Use the [continuation setup](../../../../tools/nlp/V3.md), the pinned Arabic Q8 defaults and Tafsir mixed GGUF, the Arabic splitter, Arabic v2 F32 base, and the pinned Tafsir alignment. Place the general model at `baseline/ar.gguf` and the Tafsir model at `baseline/ar-tafsir.gguf`. Fetch PADT and PUD into `data` for evaluation.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp
python tools/nlp/tafsir_rows.py tafsir-input --out tafsir-aligned.jsonl
python tools/nlp/tafsir_encoder_fit.py tafsir-aligned.jsonl
bash tools/nlp/eval_tafsir_encoder.sh
```

For a hosted CPU worker, pass `--device cpu --threads 4` to the fitter. The native check retains the F16 POS linear matrices and arc projection. It uses `crispembed-diff-arabic` to compare each export with the corresponding fitted reference.

A complete hosted run is pending. The published Tafsir report remains the source for measured performance.
