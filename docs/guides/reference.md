# Technical references and related projects

[Project overview](../../README.md) · [Guide index](README.md)

## Documentation

- [MoGe-3 native geometry runtime plan](../../docs/moge3.md) — proposed FP32
  ggml/Metal depth and sparse-refinement backend for CrispMesh; implementation
  and model/device qualification are pending.
- [Current state and next steps](../../docs/current-state-and-next-steps.md) and the archived
  [handoff](../../docs/handoff-2026-11-03.md); open work in [PLAN.md](../../PLAN.md), completed work in
  [HISTORY.md](../../HISTORY.md), numbers in [PERFORMANCE.md](../../PERFORMANCE.md).
- Guides: [word alignment](../../docs/word-alignment.md), [diacritics](../../docs/diacritics.md),
  [splitting scans into documents](../../docs/doc-split.md), [Marker-style conversion](../../docs/marker.md),
  [inpainting](../../docs/inpainting-engines.md), [languages of the OCR models](../../docs/LANGUAGES.md).
- [Environment variables](../../docs/environment-variables.md) — every `CRISPEMBED_*` gate.
- [Wiring audit](../../docs/wiring-audit-20261102.md) — which engine is reachable from which surface.
- [Contributing](../../docs/contributing.md) — how a model is added and qualified; [CI selection](../../docs/ci-selection.md) —
  which checks run for which change.
- [Precision acceptance](../../docs/precision-acceptance.md) — the Q8_0/Q4_K bars.

## Where CrispEmbed fits

Part of the Crisp ecosystem, and complementary to llama.cpp (shared ggml backend,
different problem space — retrieval/understanding vs generation):

| Project | Role |
|---|---|
| **CrispEmbed** | This repo — embedding + retrieval + document-AI engine (ggml) |
| **[CrispASR](https://github.com/CrispStrobe/CrispASR)** | Speech recognition (11 ASR backends) + text NMT; shares the ggml core |
| **[crisp-docx](https://github.com/CrispStrobe/crisp-docx)** | `.docx` surgery + document translation; uses CrispEmbed word alignment |
| **[CrispSorter](https://github.com/CrispStrobe/CrispSorter)** | Tauri desktop organiser; LanceDB indexer on CrispEmbed embeddings |

Capabilities llama.cpp does not cover: sparse/ColBERT retrieval, cross-encoder
reranking, the OCR/layout/detection/cleanup/super-resolution document stack, face
detect+recognize, NER/KIE, and a client-side WASM OCR build.
