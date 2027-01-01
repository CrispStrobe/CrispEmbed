# Crisp Tashkeel neural pilot

[Three GGUF downloads](https://huggingface.co/cstr/CrispTashkeel-GGUF/tree/78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77) · [SHA-256](SHA256SUMS) · [model card and source credits](../../../../hf_readmes/CrispTashkeel-GGUF.md) · [training manifest](../../../../tools/diacritics/train/arabic_sources.json)

Use the experimental model ID `crisp-tashkeel` with the standard CrispEmbed diacritizer. Its output is a proposed reading. Keep Ichkil preferred for general use. The [browser font](https://crispstrobe.github.io/crisp-diacritics/arabic.html) uses OpenType rules independently of this neural experiment.

```sh
crispembed --diacritize crisp-tashkeel --skip-marked-words 'قَال محمد إنما الأعمال بالنيات'
crispembed --diacritize crisp-tashkeel --json 'ذهب الرجل إلى السوق'
```

The existing [C++ API](../../../../src/diacritizer.h), Python, Rust and Dart bindings accept a local file. The pilot uses exactly the existing version 1 graph. Select the flag to preserve whole partially marked words. The model generates combining marks and preserves base letters. Confidence values are uncalibrated. Consult editions before quoting any text.

The [mixed-domain training recipe](arabic-candidate.md) is a separate experiment. It keeps shared contributors together and treats missing vowels in partially pointed text as unknown. The pilot measurements below apply to the original weights.

## What improved

We withheld both Thaqalayn volumes of *ʿUyūn aḫbār al-Riḍā*. All 152,625 parsed words supplied context. We compared 146,206 words with at least one mark and no unsupported class. Inputs contain normalized Arabic letters with single spaces. A whole-word match requires the same normalized labels at every position including bare letters. Internal agreement ignores the final letter. Marked-letter and ending counts use only positive supplied marks. Partial editions affect the denominators and an additional valid vowel can make a whole word disagree.

| Model | Whole word | Before last letter | Supplied endings | Marked letters |
|---|---:|---:|---:|---:|
| Prose font | 78,172 (53.47%) | 97,976 (67.01%) | 80,247 (72.75%) | 373,935 (86.79%) |
| F32 | 82,366 (56.34%) | 99,215 (67.86%) | 87,109 (78.97%) | 377,188 (87.54%) |
| F16 | 82,369 (56.34%) | 99,214 (67.86%) | 87,113 (78.98%) | 377,190 (87.54%) |
| Q8_0 | 82,382 (56.35%) | 99,211 (67.86%) | 87,126 (78.99%) | 377,220 (87.55%) |


Q8_0 gained 4,210 whole words and 6,879 supplied endings over the font. Both volumes gained. The [native record](native.json) contains separate counts and the [training history](train.json) has all 24 epochs. On a separate fixed stride of every twentieth report from these same volumes, [Ichkil](control.json) matched 2,461 of 4,155 complete words against 2,227 for the pilot. This is a smaller comparison on overlapping data.

The [GGUF writer](../../../../models/convert-diacritizer-to-gguf.py) converts the four recurrent input matrices and dense projection. It retains hidden-to-hidden matrices, embedding, heads and biases in F32. On a 42-position probe all precisions matched the reference argmax. Maximum absolute F32 logit error was 0.00000954. Q8_0 reached 0.1063. Equal probe decisions do not imply identical full outputs.

## Frozen comparison on later devotional editions

After publication, [CrispFolio added four Thaqalayn readers](https://github.com/CrispStrobe/CrispFolio/commit/f81cd6f5500b3812ae18c0920a4f6211b14b71bf). We froze all three systems and verified the model, font and [CC BY 4.0 source hashes and credits](../../../../tools/diacritics/train/devotional_sources.json). Of 1,489 reports, 325 survived filtering. We excluded empty reports and exact duplicates within a book, then rejected normalized full-text or eight-word matches against any retained pilot split and earlier books in the manifest. We took every fifth eligible report in each book starting at the first.

The [66 sampled reports](devotional.json) contributed 6,388 scored words, 5,179 supplied endings and 18,968 marked letters. Ibn Qūlawayh’s *Kāmil al-ziyārāt* contributed 5,174 words. The remaining 1,214 came from *al-Kāfī* II.2–4. The pilot trained on other material from *al-Kāfī*. These are edition agreements on a small, uneven sample. The overlap check cannot exclude exposure in Ichkil or the font’s sources.

| Model | Whole word | Before last letter | Supplied endings | Marked letters |
|---|---:|---:|---:|---:|
| Prose font | 4,697 (73.53%) | 5,510 (86.26%) | 3,968 (76.62%) | 16,846 (88.81%) |
| Pilot Q8_0 | 5,151 (80.64%) | 5,590 (87.51%) | 4,535 (87.57%) | 17,370 (91.58%) |
| Ichkil Q8_0 | 5,745 (89.93%) | 5,955 (93.22%) | 4,825 (93.16%) | 18,297 (96.46%) |

Ichkil led on all four books. It matched 594 more whole words than the pilot and remains the default. The pilot gained 454 over the Prose font. Comparing these percentages with the earlier volumes mixes different texts and marking conventions.

## Additional training

Adding CC BY 4.0 reports from al-Ṭūsī, *Tahḏīb al-aḥkām*, volumes 1–4, raised supplied-ending agreement to 90,610 of 110,300. Whole-word agreement fell to 79,428. We kept this model out of the downloads. Reserving volume 5 for overlap filtering also changed the development set. Absolute development hits across these two runs are incomparable. The same test volumes were reused. See [credits](../../../../tools/diacritics/train/arabic_extension.json), [training](expanded-train.json), [full Q8 comparison](expanded-native.json) and [sample](expanded-control.json). The additional Q8 weights also changed one of 42 probe decisions.

## Native same-edition calibration

CrispNLP's separate C++ experiment fits a small profile for letter offsets, spelling and repeated edits using marked samples from the edition being read. Across eight works it raises the independent Q8 from 12,375 to 13,440 exact words out of 15,998. Updating the embeddings and refitting the profile adds 135 more, reaching 84.85%. Equally calibrated Ichkil scores 14,087 (88.05%) on the same suffixes. On the separate Iʿlām excerpt the embedding update adds two words over the single-reader profile. These results measure same-edition calibration on the pointed source samples. [Paired method, seeds and results](https://github.com/CrispStrobe/CrispNLP/blob/aaa22dfe531e8b95fc14f76435ade22b2f125197/validation/sentence/standalone/README.md#calibrating-one-gguf-in-c)

A later [C++ output-layer fit](https://github.com/CrispStrobe/CrispNLP/blob/b8e6c5d5a00a0b085492506fd1548a33c0193d41/validation/sentence/standalone/README.md#fitting-the-output-layer) reached 13,384 exact words (83.66%) with a single GRU and no separate profile. Reusing the prior profile after changing the output layer cost 516 matches against the original profiled reader. With an Ichkil-derived first reader and a cross-fitted profile the combination reached 14,474 (90.47%). A single work supplied 313 of its 387 extra matches against equally calibrated Ichkil. These private research weights are separate from the downloadable pilot.

## Quranic morphology and word syntax

[CrispFolio PR 95](https://github.com/CrispStrobe/CrispFolio/commit/3053c6b124dc7c46f0eeeff587754841946f3d43) brought in 50 commentary and study resources. Sixteen entries carry CC BY 4.0 and 34 carry CC BY-NC-SA 4.0. Only the two attributed [Tafsir Center sources](../../../../tools/nlp/tafsir_sources.json) in our allowlist enter the experimental morphology pipeline. Keep their attribution and the [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/) with any derived material. Verse ordering and whitespace come from the CrispFolio mirror.

[Alignment](../../../../tools/nlp/tafsir_rows.py) checks file hashes, then pairs sequential entries by verse, ordinal, written word and index term. It preserves the two explanations separately and rejects ambiguous pairings. [All 6,236 verses aligned](alignment.json), giving 77,432 words and 18,344 distinct written forms. An index term can differ from a lexical root. Traditional categories do not determine a Universal POS tag or dependency arc.

[The third experiment](../../../../tools/diacritics/train/quran_aux.py) starts from random weights on the original training mix plus 66,401 aligned words in 5,334 verses. It withholds 567 verses in chapters divisible by ten, skips 330 duplicates or overlaps and rejects five unsupported verses. The traditional categories اسم, فعل and حرف supervise a training-only classifier at word ends with loss weight 0.05. Only the vowel head is exported. Do not mix the 5,334 training verses into evaluation. The published pilot contains neither this material nor al-Ṭūsī.

The [Quranic auxiliary run](quran-train.json) reached 80,631 whole words and 85,963 supplied endings on the [same two volumes](quran-native.json). This falls short of the published pilot on both measures. Because the training examples and loss both changed, the effect of traditional categories alone is unknown. We did not publish these weights.

## Application checks

The complete hosted Linux CLI resolved the model by ID and by file with identical output, preserved the supplied word and returned letter scores in JSON. All 425 registry entries had SHA-256 pins. The size audit verified 419 files and skipped five entries it could not inspect. The license audit lacked metadata for this new model. A separate Hub query confirmed CC BY 4.0 at revision `78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77`.

- [CrispFolio](https://github.com/CrispStrobe/CrispFolio/tree/af437257) downloaded the pinned file and used it from `folio marks --model=marks-tashkeel --json`. Its pilot and aid checks passed 24 Dart tests and 12 Flutter tests, including localization.
- [CrispOffice](https://github.com/CrispStrobe/CrispOffice/tree/669463f26) supports `crispoffice linguistics mark --marker marks-tashkeel --model FILE -`. Fourteen CLI tests, 20 marker tests and 16 Studio widget tests passed. Both clients keep Ichkil preferred and flag pilot output for review.
- In the [Arabic playground](https://crispstrobe.github.io/crisp-diacritics/arabic.html), **Compare neural vowels** runs the C++ graph in a worker. For a browser build, activate emsdk 6.0.2 and run `bash tools/diacritics/build-wasm.sh`. Four hosted Chromium probes agreed exactly with Q8 native output, including a multi-window input. The site validates the model digest before use. Native and browser model tests cover the underlying engine. Signed desktop packaging remains unverified.

## Hosted reproduction

Start at the CrispEmbed root with the pinned ggml submodule, PyTorch, NumPy, ONNX, gguf 0.17.1, requests, uharfbuzz and fontTools installed. Use the [font checkout](https://github.com/CrispStrobe/crisp-diacritics/tree/9caa6c5) at `dia`. Use a fresh output directory per model. Keep the aligned JSON Lines, training texts and checkpoints out of Git.

```bash
cmake -S tools/diacritics -B dia-build -DCMAKE_BUILD_TYPE=Release
cmake --build dia-build --parallel 2
train=tools/diacritics/train
lib=dia-build/libcrispembed-diacritizer.so
python "$train/arabic.py" cache trained
python "$train/eval_arabic.py" cache trained dia "$lib"
ARABIC_TEST_GGUF=trained python "$train/test_arabic.py" -v
curl -fLsS https://huggingface.co/cstr/ichkil-GGUF/resolve/e34a516ccb4105939ac611bb1b665117f8563358/ichkil-q8_0.gguf -o ichkil-q8_0.gguf
python "$train/arabic_control.py" cache trained "$lib" ichkil-q8_0.gguf
curl -fLsS https://huggingface.co/cstr/CrispTashkeel-GGUF/resolve/78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77/arabic-q8_0.gguf -o pilot.gguf
python "$train/devotional.py" cache dia pilot.gguf ichkil-q8_0.gguf "$lib" devotional.json
python "$train/arabic.py" cache expanded --expanded
python "$train/eval_arabic.py" cache expanded dia "$lib" --q8-only
python "$train/arabic_control.py" cache expanded "$lib" ichkil-q8_0.gguf
python tools/nlp/tafsir_rows.py tafsir
python "$train/quran_aux.py" cache tafsir quran
python "$train/eval_arabic.py" cache quran dia "$lib" --q8-only
```

The `--q8-only` run compares all three formats to PyTorch on the short numerical probe and scores complete books only with Q8. Empty F32 and F16 work maps in these reports indicate unmeasured formats. No score here establishes a general diacritization or POS accuracy on scripture.
