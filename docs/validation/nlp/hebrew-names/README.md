# Biblical Hebrew with a proper-name dictionary

This optional 11 MB GGUF pairs the 31-book CrispNLP POS model with a list of Biblical Hebrew names. It requires the CrispEmbed runtime with dictionary support. In the CLI, use `nlp-he-v3-biblical-library-names`. In the sentence explorer and desktop apps, select **Biblical Hebrew (31 books, names)**.

The [expanded POS model](../hebrew-expanded/README.md) adds supervision for particles, participles and other morphology. Both releases use the same name dictionary.

## Accuracy

| Held-out books | Written form | Targets | 31 books | With names |
| --- | --- | ---: | ---: | ---: |
| Esther, Jonah, Song of Songs, Amos and Nehemiah | Pointed | 9,974 | 92.61% | 93.69% |
| Same five books | Unpointed | 9,974 | 91.00% | 91.82% |
| Judges and Malachi | Pointed | 7,990 | 95.16% | 95.58% |
| Judges and Malachi | Unpointed | 7,990 | 94.13% | 94.34% |

The measurements cover eight projected stem classes with supplied written-word boundaries. The dictionary supplies lexical information about names found in the Bible, including names absent from the supervised training books. Judges and Malachi were unused in the 31-book fit. The evaluation screens them for repeated normalized verses and five-word sequences against existing evaluation panels and known training inputs. Earlier upstream exposure cannot be ruled out.

Pointed name recall rises from 1,169 to 1,286 of 1,518 eligible names across the five-book panel. Overall the dictionary fixes 117 tags and introduces nine errors on that panel. Pointed Esther alone rises from 88.22% to 91.45%. The [per-book receipt](hebrew-name-lexicon.json) includes paired verse-bootstrap intervals.

## Data

The neural tensors are byte-identical to the [31-book Q8 model](https://huggingface.co/cstr/CrispNLP-GGUF/tree/main/hebrew-biblical-library). Its supervised data uses public-domain Westminster Leningrad Codex text and MACULA Hebrew morphology by Biblica, Inc. and the Open Scriptures Hebrew Bible contributors, licensed under CC BY 4.0.

The dictionary comes from the Hebrew headword and morphology columns of [STEPBible TBESH](https://github.com/STEPBible/STEPBible-Data/tree/5de0a47f35f0fc13dfe1430d104e5db8a4285f9c/Lexicons), by [STEPBible.org](https://www.stepbible.org/) and Tyndale House Cambridge under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The extraction retains single-word personal and place names, removes spellings that also have a non-name entry, and omits definitions and verse references. Each matching spelling can override the neural prediction when the PROPN logit lies within four points of the top logit. Ruth determined that margin before the held-out comparison.

## Native and browser checks

All Q8 tensors were compared byte for byte with the existing release. The dictionary adds 60,256 bytes of GGUF metadata. The [native comparison](hebrew-name-native.json) reproduces the Python experiment at all 47,640 word positions across eight books and both spellings. The metadata is applied by the C++ decoder for this checkpoint. The browser builds the same decoder with WebAssembly.

## Matched training comparison

We also continued training the full POS network for five epochs from the 31-book Q8 model. The control uses the existing 20% lexical masking. The second run masks additional low-frequency word embeddings and weights the proper-noun loss by 1.6. Both use the same seed, modern replay and learning schedule. The best summed result across both Ruth spelling views selects each checkpoint. The [matched training report](hebrew-oov.json) records per-class counts, effects on unseen forms and the precision checks for both GGUF exports.

| Panel | Targets | Released | Continued | Rare-word and name weighting |
| --- | ---: | ---: | ---: | ---: |
| Five, Unpointed | 9,974 | 91.00% | 90.82% | 91.54% |
| Five, Pointed | 9,974 | 92.61% | 92.18% | 92.90% |
| Judges And Malachi, Unpointed | 7,990 | 94.13% | 94.08% | 94.63% |
| Judges And Malachi, Pointed | 7,990 | 95.16% | 94.96% | 95.63% |
| Knesset | 1,844 | 91.97% | 91.43% | 91.49% |
| Hebrew Treebank | 8,494 | 81.99% | 82.56% | 82.66% |

A [separate calibration](hebrew-name-calibration.json) added two points to the proper-noun logit for spellings absent from the supervised training. Ruth improved by 22 decisions across both views. The five-book panel lost seven pointed and three unpointed decisions, so the released variant uses the dictionary evidence.

The [combined experiment](hebrew-rare-with-names.json) applies the released four-point dictionary margin to the rare-word Q8 checkpoint without refitting it. This reaches 93.91% pointed and 92.15% unpointed on the five-book panel, and 95.96% pointed and 94.81% unpointed on Judges and Malachi. The continuation loses nine decisions on Knesset before applying the dictionary. The published variant uses the original 31-book tensors. The combined result comes from one training seed.

## Reproduction

Follow the [31-book setup](../hebrew-library/README.md#reproduction), then save the pinned model to `baseline/library.gguf`. Keep the same screened training partitions and original replay. Use the existing native evaluator and quantization tools.

```sh
export PYTHONPATH=$PWD/tools/nlp:$PWD/tools/arabic_nlp
python tools/nlp/hebrew_oov_fit.py rare control
bash tools/nlp/eval_hebrew_oov.sh
python tools/nlp/hebrew_name_calibration.py
python tools/nlp/hebrew_name_lexicon.py
python tools/nlp/export_hebrew_names.py baseline/library.gguf hebrew-name-lexicon.json he_v3_biblical-library-names-q8_0.gguf
python tools/nlp/hebrew_name_lexicon.py --native-model he_v3_biblical-library-names-q8_0.gguf
```

To reproduce the combined experiment at the released margin, use the training report and exported rare-word checkpoint from the same directory.

```sh
python tools/nlp/hebrew_name_lexicon.py --rare-training-report hebrew-oov.json
```
