# Arabic POS on clitic-bearing words

The Cheikho pilot asks for the lexical base's UPOS when a written word carries attached clitics. The native Arabic model tags the representative chosen by its learned splitter. This audit records each native component's tag and the selected index. It measures where the two choices differ and whether a fixed lexical-base projection transfers to other references. [Pilot label convention](../cheikho-pos-review/README.md#review-protocol)

## Results

| Model | Original, native → projected | Vowels removed, native → projected |
| --- | ---: | ---: |
| Published general | 49 → 61 | 52 → 64 |
| Published contextual | 52 → 62 | 56 → 66 |
| Experimental classical replay | 52 → 64 | 54 → 66 |
| Experimental Tafsir continuation | 51 → 63 | 54 → 66 |

Each count is out of 86 model-assisted consensus tags. All 86 raw spans matched in both views. The supplied-token and raw counts were identical. The unpointed contextual result rises by 11.63 percentage points, with a paired 95% interval of +7.06 to +16.09 points. Ten of its 30 errors already had the consensus tag on a literal clitic component, and the rule recovered all ten. They include five ADP tags in به, منها and فيه, and VERB in ويحتاج and فقال. Six other literal splits contained no component with the reference tag. For instance, the model split ولما as و + ل + ما but called ما DET where the reviewers chose PRON. The other 14 errors had only one predicted component. [Component traces and paired counts](clitic-results.json)

| Transfer panel | Targets | General, native → projected | Contextual, native → projected |
| --- | ---: | ---: | ---: |
| PADT | 23,537 | 22,310 → 21,836 | 22,272 → 21,809 |
| PUD | 20,747 | 16,430 → 16,443 | 16,369 → 16,380 |
| Al-Ansari classical | 3,380 | 2,478 → 2,478 | 2,517 → 2,517 |
| Al-Ansari modern | 4,006 | 3,284 → 3,284 | 3,300 → 3,300 |

On PADT, the general projection fixes 41 decisions and breaks 515, a drop of 2.01 points with a paired 95% interval of −2.20 to −1.83 points. PUD gains 13 and 11 correct decisions on the two published models. Neither of the Al-Ansari panels gains or loses a correct decision. Few Al-Ansari errors on exact shared word spans expose an alternative component tag. The gains under the Cheikho pilot convention support recording both the representative and the lexical component in annotation. The PADT regression rules out this projection as a general decoder default. Remaining work includes adjudicating the 16 human-review passages and obtaining component boundaries and component UPOS in addition to the word-level label. The best current pilot projection scores 76.74%, below the 95% target.

The contract, dependency-tree and classical-ranking checks passed on Colab CPU. The receipt pins the native binary, source base, ggml revision, input hashes and scorer. Its SHA-256 is `ef9dd5105132f52f3b0e054ec2cb241d7ce0671ee50c8f511c4f7383cf846f89`.

## Method

The native evaluator's `--component-trace` and `--supplied-component-trace` modes emit the original word span, native surface tag, representative index and ordered component forms and tags. In a literal split the component bytes concatenate exactly to the surface. Restored and edited forms are visible for diagnosis. Their component offsets are undefined. The scorer verifies the native surface tag against the frozen pilot for every agreed target in both modes and views.

The projection applies only to literal splits. After stripping vowel marks for the affix lookup, it removes recognized suffixes tagged PRON from the right, then recognized prefixes with matching tags from the left. The suffix inventory is ه، ها، هما، هم، هن، ك، كما، كم، كن، نا، ي and ني. The prefix inventory is و and ف tagged CCONJ, ب، ك and ل tagged ADP, ال and ٱل tagged DET, and س tagged PART. Each pass leaves at least one component. If one component remains, its tag is the projected surface label. Otherwise the native representative supplies the label. The rule uses neither the reference tag nor a fitted threshold.

Only the 11 published pilot passages go through inference. The 16 passages reserved for human review stay outside the audit. PADT and PUD use the pinned supplied-token test splits with the treebank's external-head projection. Al-Ansari uses raw shared spans and the previous sentence and five-word overlap filters against train and development material. Its reference combines CCONJ and SCONJ into CONJ. Paired 95% intervals resample complete sentences on UD and complete passages on Cheikho and Al-Ansari. The bootstrap uses 10,000 draws.

## Reproduce

Use the [classical replay input setup](../tafsir-classical-replay/README.md#reproduce) for the frozen alignment, `ar.soft.jsonl`, UD data, Al-Ansari v2.0 archive and the two seed-301231 experimental GGUFs. The scorer fetches and verifies both published models through the repository manifests. It checks the hashes of the two experimental models against the sealed fit.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree test-classical
ctest --test-dir build --output-on-failure -R 'crisp-ar-(contract|tree|classical)$'
python tools/nlp/cheikho_clitic_projection.py build/eval-crisp-ar data \
  arabic-audit.zip tafsir-aligned.jsonl classical.gguf tafsir.gguf clitic-results.json
```
