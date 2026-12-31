# Restored POS precision after the Arabic lexical selector

The earlier precision study found two more PADT tags and one more PUD tag when it ran the original splitter chooser with all POS matrices in F16. This experiment checks whether that evidence adds further corrections after the later decimal and closed-class selector. [Earlier precision study](../arabic-pos-precision/README.md) · [Current lexical control](../arabic-lexical-pos/README.md)

The exporter reproduces the six archived GGUFs byte for byte. It uses F16 and F32 POS matrices for the released, ordinary and affix splitter paths. Its quantization check compares each splitter against its corresponding Q8 control, including its own splitter table. The original chooser runs with its archived parameters. The new stage considers a change only when the F16 and F32 choosers agree. It preserves prior edits and existing X, PROPN, PUNCT and SYM decisions, and excludes those tags as destinations.

The calibrated variant considers zero to three additional votes from the six individual native paths. A setting must gain on one of the two Hindawi development works or modern replay and preserve accuracy on the others. The fixed variant uses F16/F32 agreement without a further vote requirement. Both variants are sealed before either external treebank is loaded.

Every vote requirement loses two tags on the modern replay. The first Hindawi work loses one tag at zero, one or two votes. The calibrated variant therefore abstains. [Sealed fit](fit.json)

| Supplied-token panel | Lexical control | Calibrated precision | Fixed agreement |
| --- | ---: | ---: | ---: |
| PADT | 22,348 / 23,537 | 22,348 / 23,537 | 22,347 / 23,537 |
| PUD | 16,445 / 20,747 | 16,445 / 20,747 | 16,445 / 20,747 |

Fixed agreement also loses one exact raw span-and-tag match on PADT. PUD raw scores tie the lexical control. This comparison uses the lexical control from before the ChainBank repair. Three native tests passed on Colab CPU. [Paired scores and transfer panels](scores.json)

## Reproduce

Restore the frozen precision inputs and build the native evaluator and quantizer on a hosted worker. Include the three lexical receipts and the pinned Al-Ansari archive. [Precision checkpoints and commands](../arabic-pos-precision/README.md#reproduce) · [Lexical receipts](../arabic-lexical-pos/README.md#reproduce)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python tools/nlp/arabic_precision_compose.py
seal=$(sha256sum ar.precision-compose-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_precision_compose.py --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
