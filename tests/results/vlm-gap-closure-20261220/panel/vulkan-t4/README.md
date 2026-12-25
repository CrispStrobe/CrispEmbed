# Vulkan Tesla T4 panel (20 December 2026)

Source `e02834d6775c4ec3d2f9a326d16596acf2f2d6fd`; portable C++ with
`-DGGML_VULKAN=ON`, built on an NVIDIA Tesla T4 Colab VM (driver 580.82.07,
Vulkan NVIDIA EGL ICD, 15,606 MiB); CLI SHA-256
`b0a5be0d6b23ea07d00e62582a70439ecf3b8cc0be7c0250bac5947e71b7df49`.
Cold CLI invocation per page, cap 1024, 4 threads. All 24 page runs returned
0 and reproduced the CPU panel CER per page; mean cold seconds include model
load (warm timing not measured). See `summary.json` and `result.json`.
