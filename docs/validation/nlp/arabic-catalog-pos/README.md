# Arabic place and person catalogs for POS candidates

The [earlier Arabic name experiment](../arabic-name-candidates/README.md) raised the perfect-selection ceiling on PUD from 17,912 to 18,867 of 20,747 tags by proposing `PROPN`. Its override lost 1,197 correct PADT decisions. This comparison checks whether independently sourced name spellings recover additional candidate tags and whether a shared POS gate can use them across registers.

## Sources

- [Arabic Gazetteer v0.1.0 at revision 443f3d61](https://huggingface.co/datasets/Bayanat-Labs/arabic-gazetteer/tree/443f3d61c2c10f35f6522e4eb3222f48bec4c01a) by Bayanat Labs, CC BY 4.0. Contains data from [GeoNames](https://www.geonames.org), CC BY 4.0, and from [Wikidata](https://www.wikidata.org), CC0. The comparison reads canonical Arabic names from the two places shards and retains administrative areas, populated places, water features and terrain.
- [Arabic Entity Atlas at revision 74989e75](https://huggingface.co/datasets/Bayanat-Labs/arabic-entity-atlas/tree/74989e75ee7fb053a181aa71c5df66b6f18a623a) by Bayanat Labs, CC0. The fit reads only canonical Arabic labels, Arabic aliases and Wikidata instance classes from its 21 training entity shards. It uses direct human, settlement, country, administrative and selected geographic feature classes. The entities are structured Wikidata records.
- [Cleaned Arabic IAHLT NER](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/tree/f3b43f40dcef6ea30c46aee455ede12f8333601a), CC BY 4.0. The fit uses the existing train and validation selections with document and overlap screening. The official entity test is separate. The five reserved articles in the separate IAHLT POS transfer panel stay out of name supervision.

The combined index contains 761,910 distinct exact Arabic keys. In total 685,062 are multiword keys. Matching removes vowel marks and tatweel, keeps hamza and alef identities and considers up to four adjacent written tokens. The fit records the selected record counts and exact shard digests. [Shard checksums](catalog.sha256)

## Protocol

The control refits the existing logistic name detector from native Q8 POS scores, PER/LOC/ORG margins and leave-document-out entity counts. The catalog arm adds five features for membership in each catalog and name-phrase length. Both arms use the same IAHLT examples and the same 75% and 90% minimum entity-validation precision thresholds. A catalog-dependent candidate must meet the 75% gate and match at least one catalog key. Exact matching can cover ordinary words inside a genuine name, so contextual entity labels remain necessary.

A separate UPOS gate selects among the predeclared catalog thresholds and minimum name lengths. Calibration requires nonnegative gains on each of two Hindawi literary works, modern IAHLT teacher replay and model-assisted Tatoeba labels, plus positive total gain. The replay contains labels the release has already seen and serves as a register safeguard. PADT, PUD, reviewed IAHLT morphology and Al-Ansari are opened only after the fit is sealed.

The supplied-token ceiling is the earlier native candidate union plus the earlier learned name proposals and the new catalog-dependent candidates. The evaluator counts actual POS changes from the archived grammar selector separately. It checks full supplied tokens, the original POS replay overlap screen, a second screen that also removes overlap with IAHLT entity train and validation, and raw span and tag F1. The native candidate comparison includes the published contextual model and the archived alternate splitter settings.

## Results

| Panel | Correct tags from the guarded selector | Additional correct candidates |
| --- | ---: | ---: |
| PADT, all | 22,348 / 23,537 | 0 |
| PADT, replay overlap screened | 21,873 / 23,046 | 0 |
| PUD, all | 16,448 / 20,747 | 16 |
| PUD, replay overlap screened | 16,238 / 20,485 | 15 |

The PUD candidate ceiling rises from 18,867 to 18,883 of 20,747 (91.02%). The candidate set still lacks 827 matching tags for 95%. None of the tested override rules meets the cross-register calibration gate. Every rule loses at least 20 tags on modern replay. The trial stays in research tooling. Both held-out treebanks were reserved for evaluation. [Sealed fit](fit.json) · [Paired scores](scores.json)

Raw span and tag F1 ties the archived selector at 94.91% on PADT and 62.29% on PUD. On the independent IAHLT entity test, the stricter catalog arm finds 402 correct name tokens out of 447 proposals, compared with 394 of 441 for the control. Those entity annotations measure person or place membership. The evaluated UPOS selector still abstains.

The native contract, tree and classical tests passed on Colab CPU. The evaluator was compiled from CrispEmbed `52f316b96168a7475336abc783733432025cd52f` with ggml `1954f130d2ba20a40cd026b321edb61603b67906`. The fit used Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, PyArrow 23.0.1 and gguf 0.17.1.

## Reproduce

Restore the control assets, including the Q8 model, pinned POS replay, ordinary and affix splitter checkpoints, ChainBank CSV and verified inflections. Copy the lexical fit, evidence and scores into the working directory under the names `ar.lexical-pos-{fit,evidence,scores}.json`. Keep `arabic-audit.zip` at its pinned checksum. [Control inputs](../arabic-natural-pos/README.md#reproduce) · [Lexical receipts](../arabic-lexical-pos/) · [Al-Ansari archive](https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip)

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install gguf==0.17.1 scipy pyarrow
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree test-classical
ctest --test-dir build --output-on-failure -R 'crisp-ar-(contract|tree|classical)$'

gazetteer=https://huggingface.co/datasets/Bayanat-Labs/arabic-gazetteer/resolve/443f3d61c2c10f35f6522e4eb3222f48bec4c01a
atlas=https://huggingface.co/datasets/Bayanat-Labs/arabic-entity-atlas/resolve/74989e75ee7fb053a181aa71c5df66b6f18a623a
mkdir -p places atlas
while read -r sha file; do
    case "$file" in
        places/*) url="$gazetteer/data/$file" ;;
        atlas/*) url="$atlas/data/entities/${file#atlas/}" ;;
    esac
    curl -fsSL --retry 4 "$url" -o "$file"
done < docs/validation/nlp/arabic-catalog-pos/catalog.sha256
sha256sum -c docs/validation/nlp/arabic-catalog-pos/catalog.sha256

python tools/nlp/arabic_catalog_pos.py
seal=$(sha256sum ar.catalog-fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_catalog_pos.py --evaluate-seal "$seal" --audit-archive arabic-audit.zip
```
