# Paddle checkpoint admission: actual failure and handoff

The first independent numerical recipe stopped at **checkpoint identity**, before
any trained or synthetic model execution. [Run47115427744](https://github.com/CrispStrobe/CrispEmbed/actions/runs/47115427744)
uses exact source [`daf3bf35e539a4978215df5c41f61dbe70bcf909`](https://github.com/CrispStrobe/CrispEmbed/tree/daf3bf35e539a4978215df5c41f61dbe70bcf909)
on `qual/ppocr-paddle-reference-execution-20261203`.
[PR287](https://github.com/CrispStrobe/CrispEmbed/pull/287) remains open with its
failed model gate. There is no waiver, model-quality promotion or production fix.
The [frozen execution protocol](https://github.com/CrispStrobe/CrispEmbed/blob/daf3bf35e539a4978215df5c41f61dbe70bcf909/docs/validation/ppocrv6-paddle-reference-20261203/REFERENCE_PROTOCOL.md)
and code remain on that source; the documentation-only handoff does not merge
those unqualified reference tools into runtime main.

## Actual result

All 24 mandatory model-free controls pass (four suites: 5/6/8/5), all 19 locked
wheels install and `pip check` passes. The old ef14 artifact's repository/run/
attempt/source/failed conclusion and complete 395,271,080-byte ZIP authenticate.
Only the closed stage/index/reference selection is read; no old native
executable is restored. Both retained scalar and graph logit arrays reproduce
all 106 stored argmax IDs and CTC emission bits exactly. The old six native
captures are not rerun.

The actual inventories contain **90 official, 150 safetensors and 84 GGUF
parameters/tensors**. Every inventory is accounted for, with no missing or extra
mapping. All **84/84 converter-to-GGUF rows match exactly in values and bytes**.
All **90/90 declared official-to-safetensors rows differ**, including all
**50 non-folded rows**. Independent JSON comparison confirms that all 90 official
raw hashes, shapes, types and sizes exactly match the successful
[constructor bootstrap](README.md#actual-constructorcensus-result).

| Non-folded parameter | Shape after declared layout | Maximum absolute error | RMS error |
| --- | --- | ---: | ---: |
| First stem convolution | 24×3×3×3 | 0.037935659289360046 | 0.004674150195027037 |
| Second stem convolution | 48×24×3×3 | 0.06048309803009033 | 0.0076955937559528955 |
| FC1 weight, explicit transpose | 80×160 | 0.05484449863433838 | 0.009111360885219159 |
| FC2 weight, explicit transpose | 6906×80 | 0.08062653988599777 | 0.006924056081056294 |
| FC2 bias, identity vector | 6906 | 0.0410480797290802 | 0.003818697216613074 |

These are observed discrepancies in directly mapped raw parameters, before any
framework output comparison. Folding alone does not explain the non-folded
rows. The evidence does not establish which export, mapping or conversion
history caused the divergence. YAML/family-name equality does not prove weight
identity. The first failed row's original SHA is
`6265e490acca5411384d057c7256fbbf47d4ee83584515dac1197d9e94b8b703`;
its mapped safetensors SHA is
`8543cb1129aad9e1ed1c051eb28b15685e4d2eb482e46cf8487fdcf7aced07d1`.

The worker records `trained_forward_count=0`, `synthetic_forward_count=0` and
`native_forward_count=0`. There are no new Paddle logits, decoded text,
producer-owned snapshots, neutrality or 15/11-stage quality results to interpret.
The child, parent and workflow propagate exit1; the original job remains failed.

## Immutable payloads and receipts

The official deployment is `PaddlePaddle/PP-OCRv6_tiny_rec` at
`0736086f72f666350ebcdc0c3a504eeac89cdfad`, parameters SHA
`bb2f8f54d1e25f28c71b6fa4fe23f5940e159cae27fbee96155c99f822156e57`.
The selected safetensors source is
`PaddlePaddle/PP-OCRv6_tiny_rec_safetensors` at
`6f2d2d51b4b4226d7a2329a02f416f4994106f3a`, SHA
`cc3892aba0fbd89afbf6a76d8b7817bb58802668be7a1384ca761ce65612f3f7`.
The retained native F32 model is `cstr/PP-OCRv6_tiny_rec-GGUF` at
`048985e2a4d59ba3cb3387c7b6580a6e8d11886d`, SHA
`68d4d3fca67b8b90d085baf4ba04a31332f8938360c8bd261355384bf3cdda04`.

The [blocker receipt](checkpoint-blocker.json) binds the 85,065-byte output ZIP,
artifact15726467289, SHA
`45e50a1585d7e30278a7b86be8105a95878ae14ad59e4ea8173822aabecbaa9a`,
plus original raw receipt sizes/hashes and their relative artifact/service paths.
Its small evidence files were authenticated before extraction. No learned
parameter payload or large native bundle was downloaded for reporting.

- [Complete 174-row ledger and all three inventories](checkpoint-weight-ledger.json)
  is byte-identical to the raw artifact member, SHA
  `82fbb95571a61635871e90b6f830efb079a15b80ab78b306161fce6157cf091a`.
- [Independent loader/ledger review](independent-ledger-review.json) compares only
  existing JSON; it does not rerun models.
- [Native archive member index](native-archive-index.json) preserves all selected
  size/SHA/count identities.
- [Curated execution report](reference-result-summary.json) retains status,
  counters and complete IDs/masks; the host-path traceback stays in the original
  authenticated artifact, with its raw hash recorded.

The actual reference worker ran Python3.11.18/GCC13.3.0, Paddle3.3.1,
NumPy1.26.4 and OpenCV4.10.0 on an Intel Xeon6975P-C/x86_64 runner.
These loading/ledger facts do not qualify inference on that CPU.

## Remaining blocker and executable boundary

The [bounded metadata review](bounded-metadata-review.json) inspected at most ten
commit records per repository plus the pinned cards and oldest inspected trees.
The oldest inspected official revision already has the same deployment payload;
the oldest inspected safetensors revision already has the same selected weights.
No supported matching alternative or hash-linked conversion provenance was found
within that bound. The review is a derived summary; raw API/card bodies were not
retained or reconstructed. It does not prove that no matching artifact exists
elsewhere.

Obtain a matching immutable original Paddle checkpoint or source-linked export/
conversion provenance that closes the complete parameter correspondence. Freeze
and review that candidate before a new ledger run. Only after the ledger passes
may the declared ownership/neutrality controls and bounded two-input, 15/11-stage,
exact-German-text comparison run. Keep the existing `.999`/`.9999` floors and all
native/Torch originals. No unchanged replay, weight substitution, regenerated
model, baseline update, tolerance change, default/release/app promotion or new
production-fix claim resolves this blocker.
