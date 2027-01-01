# Single-pass Arabic clitic distillation

The [literal clitic consensus](../arabic-literal-selection/README.md) runs separate released, ordinary and affix-favoring native traces. This experiment fits one GGML splitter to recover those decisions. The original C++ evaluator reads each candidate as a single GGUF and performs one contextual pass.

## Fit

Both arms initialize from the released Arabic splitter. The gold arm trains on replay segment labels. The distilled arm mixes the same loss with a 45% consensus target when the result fits the released rule inventory. The target uses the affix-favoring trace when both refreshed splitters agree on a different literal partition. Otherwise it uses the released trace. The two arms share sampled sentences, label masks, rule inventory, POS tensors, optimization, order and dropout seed. The fitter can supervise a clitic's representative index as well as its character boundaries.

The pinned permissive replay supplies up to 50,000 training words each from literary works and modern IAHLT. Sampling excludes exact and five-word fragment overlaps with the two literary development works and the separate modern replay sample used for calibration. The published parent model has seen the modern replay. The new fits see only the screened training rows. PADT, PUD, QCRI WikiNews and NoorGhateh remain evaluation-only.

Each arm evaluates three epochs with the C++ evaluator. A qualifying epoch improves exact literal partitions on at least one development fold and preserves partitions and written POS on each fold. An arm without a qualifying epoch still enters the held-out comparison at its best development checkpoint. Selection then prioritizes the worst-fold representative POS and boundary losses before total gains. The fit seals all candidate weights and data pins before external evaluation.

## Precision and scoring

The Q8 exporter replaces the splitter and verifies that all 42 POS and syntax tensors match the parent byte for byte. The independent F32 export starts from the pinned syntax and POS checkpoints. The quantizer keeps the three flat splitter buffers in F32 and the dependency arc matrix in F16. The precision check compares direct and requantized tensor payloads and runs the native UPOS diff and literal component trace on the established Arabic precision panel.

The evaluation reports supplied-word POS and raw literal span-and-tag F1 on both full and overlap-screened treebanks. The independent WikiNews and NoorGhateh comparisons use their published split conventions. The archived multi-pass clitic trace and stronger written POS selector provide separate reference scores. [Literal references and prior results](../arabic-literal-selection/README.md)

## Treebank results

| Panel | Released written POS | Gold-only written POS | Distilled written POS | Released clitic F1 | Gold-only clitic F1 | Distilled clitic F1 | Three-pass clitic F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PADT | 22,310 / 23,537 | 22,301 / 23,537 | 22,308 / 23,537 | 92.80% | 93.34% | 93.64% | 94.62% |
| PUD | 16,430 / 20,747 | 16,423 / 20,747 | 16,423 / 20,747 | 74.27% | 74.70% | 74.82% | 75.40% |

The fitter retained epoch one for the gold-only arm and epoch three for the distilled arm. The distilled checkpoint passed all three development constraints and recovers about half the raw clitic F1 gain of the three-pass consensus on both treebanks. It loses two written POS tags on PADT and seven on PUD against the published Q8. Its supplied POS falls below the 95% release target, so the trial remains experimental. [Sealed fit](fit.json) · [Held-out score receipt](scores.json)

The clitic gains hold after overlap screening, from 92.80% to 93.64% on PADT and from 74.24% to 74.81% on PUD. On screened WikiNews, the distilled arm raises span-and-tag F1 from 49.40% to 50.19% under the original reference convention. On NoorGhateh it ties the release at 57.36% coarse span-and-tag F1. The original three-pass gains on WikiNews and NoorGhateh were 1.38 and 2.77 percentage points.

For each arm the direct and requantized GGUFs have 45 matching tensor payloads. Both Q8 exports preserve all 79 POS decisions and literal component traces against F32 on the fixed precision panel. The maximum absolute UPOS logit error against the PyTorch reference is 0.802 and the minimum cosine is 0.9999969. The three native tests passed on Colab CPU using CrispEmbed `610944208be146d6ba7c6d3a3cffb5fd07b58799` and ggml `1954f130d2ba20a40cd026b321edb61603b67906`. [Precision and tensor receipt](precision.json)

## Timing protocol

Compare the general release, distilled splitter and three-pass consensus on 180 fixed WikiNews windows ordered by SHA-256 of their reconstructed text. Discard one warm-up per arm and report the median of three interleaved runs. Each run starts fresh evaluator processes and includes model loading, native inference and component trace parsing. On the 4,539-word panel, the medians are 1.06 seconds for the release, 1.09 seconds for distillation and 3.27 seconds for the consensus. The one-pass candidate takes one third of the consensus elapsed time. [Timing receipt](timings.json)

## Reproduce

Restore the pinned Arabic Q8, POS replay, release splitter, ordinary and affix-favoring checkpoints, F32 syntax GGUF, and refined POS checkpoint from the [prior splitter recipe](../arabic-split-choice/README.md#reproduce). Save the [WikiNews POS reference](../arabic-wikinews/README.md#reproduce) and [NoorGhateh XML](../arabic-noorghateh/README.md#reproduce) with their original filenames.

```sh
export PYTHONPATH=tools/nlp:tools/arabic_nlp
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install gguf==0.17.1 scipy
cmake -S tools/arabic_nlp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2 --target eval-crisp-ar test-crisp-ar test-crisp-tree test-classical \
    crispembed-quantize crispembed-diff-arabic
ctest --test-dir build --output-on-failure -R 'crisp-ar-(contract|tree|classical)$'

python tools/nlp/arabic_single_pass_split.py
seal=$(sha256sum ar-single-pass/fit.json | cut -d ' ' -f 1)
python tools/nlp/fetch_ud.py padt data
python tools/nlp/fetch_ud.py ar_pud data
python tools/nlp/arabic_single_pass_split.py --evaluate-seal "$seal" \
    --wikinews WikiNews.pos.ref --noorghateh NoorGhateh_wordsxml.xml
python tools/nlp/arabic_single_pass_precision.py "$seal"
python tools/nlp/arabic_single_pass_timing.py --seal "$seal"
```
