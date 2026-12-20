// src/core/backend_modules.h — load out-of-tree ggml backend modules.
//
// The shipped runtimes are non-DL builds (CPU, or CPU+Vulkan, linked in). A
// backend built separately as a ggml module — the CUDA backend in
// crispembed-cuda-backend-<platform> archives — can still be added to such a
// process: ggml_backend_load() registers any module built from the same ggml
// commit, because the module imports nothing but ggml-base. This file adds the
// two things ggml_backend_load() does not do by itself:
//
//   * accept a directory and try every ggml-*.dll / libggml-*.so in it that is
//     not already registered under the same backend name;
//   * on Windows, pre-load the module's NVIDIA runtime DLLs (cudart, cublasLt,
//     cublas) from that directory by full path: ggml loads modules with plain
//     LoadLibraryW, whose search path does not include the module's directory.
//     (Linux modules carry RUNPATH=$ORIGIN and need no help.)
#pragma once

namespace core_backend_modules {

// `path` = a module file or a directory of modules. Returns how many backends
// were registered; reasons for failures go to stderr. Safe to call more than
// once (an already registered backend name is skipped).
int load(const char * path);

} // namespace core_backend_modules
