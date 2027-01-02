cmake_minimum_required(VERSION 3.14)

# Read project version from the VERSION file (single source of truth shared
# with release.yml, crispembed-sys/Cargo.toml, etc.). Bumping the file is
# the release ritual.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" CRISPEMBED_VERSION_RAW)
string(STRIP "${CRISPEMBED_VERSION_RAW}" CRISPEMBED_VERSION_RAW)
project(crispembed VERSION ${CRISPEMBED_VERSION_RAW} LANGUAGES C CXX)

# SOVERSION 0: ABI is not yet declared stable. Bump to 1 when cutting v1.0.
set(CRISPEMBED_SOVERSION 0)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Static archives are linked into libcrispembed.so on Linux, so everything
# needs position-independent code (otherwise ld errors with R_X86_64_PC32
# relocations against glibc symbols).
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Suppress MSVC deprecation warnings for standard C functions
if(MSVC)
    add_definitions(-D_CRT_SECURE_NO_WARNINGS)
    # MSVC's <cmath> only defines M_PI etc. with this. Define it globally so
    # source files don't each need a `#ifndef M_PI` guard (a recurring Windows
    # build break: text_sr/pan_sr/restormer/swinir_sr all hit it).
    add_definitions(-D_USE_MATH_DEFINES)
    # <windows.h> defines min/max as macros, which breaks every `std::min(a, b)`
    # in a translation unit that pulls it in transitively — MSVC reports it as
    # C2589 "'(': illegal token on right side of '::'" and then cascades into
    # bogus "function does not take N arguments" / "must have an initializer"
    # errors many lines later, so the real cause is nowhere near the first
    # message. Suppress the macros globally rather than per-call-site
    # `(std::min)(...)` parens, which only survive until the next author.
    add_definitions(-DNOMINMAX)
    # Without this, <windows.h> drags in the ancient <winsock.h>. Anything that
    # later includes <winsock2.h> — httplib.h does, so the whole server — then
    # fails with ~100 "'sockaddr': 'struct' type redefinition" errors in the
    # Windows SDK itself. It bites on include ORDER, so it is invisible until
    # someone adds a header: server.cpp includes core/temp_file.h (windows.h)
    # at line 38 and httplib.h (winsock2.h) at line 47.
    add_definitions(-DWIN32_LEAN_AND_MEAN)
endif()

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(GGML_BLAS        "Enable BLAS acceleration (OpenBLAS/MKL)" OFF)
option(GGML_CUDA        "Enable CUDA GPU acceleration" OFF)
option(GGML_VULKAN      "Enable Vulkan GPU acceleration" OFF)
option(GGML_METAL       "Enable Metal GPU acceleration (macOS)" OFF)
# ggml declares option(GGML_METAL_EMBED_LIBRARY ... ${GGML_METAL}): its default
# follows GGML_METAL only at the FIRST configure of a build dir. A dir first
# configured without Metal caches EMBED_LIBRARY=OFF, and a later
# -DGGML_METAL=ON never revisits it — the metallib is then emitted to
# build/bin/ while ggml_metal_library_init probes next to argv[0], so Metal
# init fails and every run silently falls back to CPU behind a cache that
# still says GGML_METAL:BOOL=ON. Pin the embed to follow GGML_METAL on every
# configure so a stale cache cannot produce that state.
if (GGML_METAL)
    set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "ggml: embed Metal library" FORCE)
endif()
option(GGML_LLAMAFILE   "Enable llamafile optimized SGEMM" ON)
option(GGML_OPENMP      "Enable OpenMP threading in ggml (OFF uses lighter pthreads pool)" OFF)
option(CRISPEMBED_BUILD_SHARED "Build shared library for Python" ON)

# CPU ISA baseline for CrispEmbed's own translation units.
#
# `-march=native` bakes in whatever the BUILD machine happens to support. That
# is right for a local build and wrong for anything shipped: issue #41 — a
# release runner that happened to have AVX-512 produced a Windows cpu artifact
# that died with "Illegal instruction" on a Raptor Lake i9 (AVX2, no AVX-512),
# while the previous release, built on an AVX2-only runner, ran fine. ggml has
# the same hazard via `GGML_NATIVE` (on MSVC its FindSIMD.cmake *runs* probe
# programs on the builder and turns on /arch:AVX512 if they succeed).
#
# So default CRISPEMBED_NATIVE to GGML_NATIVE: a release build passes
# `-DGGML_NATIVE=OFF` once and the WHOLE tree — ggml and CrispEmbed alike —
# compiles to a fixed, portable baseline. Setting only one of the two leaves
# half the binary tuned for the builder's CPU, which is how this bug ships.
#
# CRISPEMBED_BUILD_MODE (environment, read at first configure) selects the same
# thing for builds that cannot easily pass -D flags, e.g. the many hosted
# qualification scripts under tools/ci-heavy/:
#   portable → GGML_NATIVE=OFF and CRISPEMBED_NATIVE=OFF (fixed AVX2/FMA/F16C
#              baseline on x86): the same compiled kernels on every runner, so a
#              precision receipt does not depend on which CPU the job landed on.
#   native   → -march=native (fastest; for timing runs only).
# Unset keeps the historical default (native unless cross-compiling). An explicit
# -DGGML_NATIVE / -DCRISPEMBED_NATIVE always wins over the environment.
set(CRISPEMBED_BUILD_MODE_ENV "$ENV{CRISPEMBED_BUILD_MODE}")
if(CRISPEMBED_BUILD_MODE_ENV STREQUAL "portable")
    if(NOT DEFINED GGML_NATIVE)
        set(GGML_NATIVE OFF CACHE BOOL "ggml: optimize the build for the current system")
    endif()
elseif(NOT CRISPEMBED_BUILD_MODE_ENV STREQUAL "" AND NOT CRISPEMBED_BUILD_MODE_ENV STREQUAL "native")
    message(FATAL_ERROR "CRISPEMBED_BUILD_MODE must be 'portable' or 'native' (got '${CRISPEMBED_BUILD_MODE_ENV}')")
endif()
if(DEFINED GGML_NATIVE)
    set(CRISPEMBED_NATIVE_DEFAULT ${GGML_NATIVE})
elseif(CMAKE_CROSSCOMPILING)
    # Mirrors ggml's own GGML_NATIVE_DEFAULT: you cannot probe the host when
    # the host is not the target.
    set(CRISPEMBED_NATIVE_DEFAULT OFF)
else()
    set(CRISPEMBED_NATIVE_DEFAULT ON)
endif()
option(CRISPEMBED_NATIVE       "Use -march=native for CPU SIMD (AVX2/NEON)" ${CRISPEMBED_NATIVE_DEFAULT})
if(GGML_NATIVE OR (NOT DEFINED GGML_NATIVE AND NOT CMAKE_CROSSCOMPILING) OR CRISPEMBED_NATIVE)
    set(CRISPEMBED_BUILD_MODE_EFFECTIVE "native")
else()
    set(CRISPEMBED_BUILD_MODE_EFFECTIVE "portable")
endif()
message(STATUS "CrispEmbed CPU build mode: ${CRISPEMBED_BUILD_MODE_EFFECTIVE} (GGML_NATIVE=${GGML_NATIVE}, CRISPEMBED_NATIVE=${CRISPEMBED_NATIVE}, env CRISPEMBED_BUILD_MODE='${CRISPEMBED_BUILD_MODE_ENV}')")

# BLAS vendor: Generic, OpenBLAS, Intel10_64lp (MKL), Apple, etc.
if(NOT DEFINED GGML_BLAS_VENDOR)
    if(APPLE)
        set(GGML_BLAS_VENDOR "Apple" CACHE STRING "BLAS vendor")
    else()
        set(GGML_BLAS_VENDOR "Generic" CACHE STRING "BLAS vendor")
    endif()
endif()

# ---------------------------------------------------------------------------
# Emscripten: override FindThreads with a stub that creates a no-op
# Threads::Threads target. This avoids -pthread leaking into the build,
# which would require SharedArrayBuffer + COOP/COEP headers for deployment.
# The math OCR decoder runs single-threaded; ggml's thread pool compiles
# but degrades gracefully (pthread stubs in Emscripten libc).
# ---------------------------------------------------------------------------
option(CRISPEMBED_WASM_THREADS "Use real pthreads in WASM (requires COOP/COEP)" OFF)
if(EMSCRIPTEN)
    # Also used for threaded builds: CMake's real FindThreads fails under
    # Emscripten, and build-wasm.sh --threads already injects -pthread into
    # CMAKE_{C,CXX,EXE_LINKER}_FLAGS, so a no-op Threads::Threads suffices.
    list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
endif()

# ---------------------------------------------------------------------------
# ggml (submodule)
# ---------------------------------------------------------------------------
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt")
    message(FATAL_ERROR
        "ggml submodule not found. Please run:\n"
        "  git submodule update --init --recursive\n"
        "Or clone with: git clone --recursive https://github.com/CrispStrobe/CrispEmbed")
endif()

add_subdirectory(ggml)

# ---------------------------------------------------------------------------
# Windows Vulkan: start without a Vulkan loader
# ---------------------------------------------------------------------------
# A non-DL Vulkan build chains crispembed.dll -> ggml.dll -> ggml-vulkan.dll ->
# vulkan-1.dll as hard imports. vulkan-1.dll comes with the GPU driver, so on a
# machine without one (VMs, Windows Server, the basic display driver) the
# loader refuses to start any executable that links CrispEmbed at all — the
# "CPU fallback" never gets a chance.
#
# ggml-vulkan resolves almost everything through vulkan-hpp's dynamic
# dispatcher; it imports only three symbols from vulkan-1.dll directly. Delay-
# loading the DLL removes the hard import. When it is missing, the first of
# those calls (inside ggml_backend_vk_reg -> ggml_vk_instance_init) raises the
# delay-load SEH exception; /EHa lets the existing catch (...) in
# ggml_backend_vk_reg turn it into "Vulkan not registered", so the registry
# carries on with the CPU backend. No ggml source change is needed.
option(CRISPEMBED_VULKAN_DELAYLOAD "MSVC: delay-load vulkan-1.dll so a missing Vulkan loader falls back to CPU" ON)
if(MSVC AND GGML_VULKAN AND CRISPEMBED_VULKAN_DELAYLOAD AND TARGET ggml-vulkan)
    target_link_options(ggml-vulkan PRIVATE "/DELAYLOAD:vulkan-1.dll")
    target_link_libraries(ggml-vulkan PRIVATE delayimp)
    target_compile_options(ggml-vulkan PRIVATE /EHa)
    message(STATUS "CrispEmbed: ggml-vulkan delay-loads vulkan-1.dll (CPU fallback without a Vulkan loader)")
endif()

# ---------------------------------------------------------------------------
# CPU ISA flags for CrispEmbed's own targets
# ---------------------------------------------------------------------------
# `src/core/cpu_ops.h` guards its intrinsics on __AVX2__ / __FMA__ / __ARM_NEON,
# so the compiler needs to be told which ISA to target or those paths silently
# compile out to scalar code.
#
#   CRISPEMBED_NATIVE=ON  → -march=native. Fastest locally, NOT redistributable.
#   CRISPEMBED_NATIVE=OFF → mirror the fixed baseline ggml was configured with
#                           (GGML_AVX2 / GGML_FMA / GGML_F16C / GGML_AVX512),
#                           so the SIMD paths stay compiled in without
#                           over-shooting the ISA the ggml half targets.
#
# MSVC is excluded from both arms: it has no `-march`, and the crispembed
# targets have always been built there at the compiler default (SSE2). Raising
# that would be a separate, deliberate change — ggml-cpu carries the SIMD that
# matters on Windows.
function(crispembed_apply_arch_flags target)
    if(EMSCRIPTEN OR MSVC OR CMAKE_CROSSCOMPILING)
        return()
    endif()
    if(CRISPEMBED_NATIVE)
        target_compile_options(${target} PRIVATE -march=native)
        return()
    endif()
    # The GGML_AVX*/FMA/F16C options exist on every host (ggml declares them
    # unconditionally), so gate on the target architecture before emitting x86
    # flags — `-mavx2` on aarch64 is a hard compile error.
    if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^([Xx]86_64|[Aa][Mm][Dd]64|i[3-6]86)$")
        return()
    endif()
    set(_arch_flags "")
    if(GGML_AVX512)
        list(APPEND _arch_flags -mavx512f -mavx512cd -mavx512vl -mavx512dq -mavx512bw)
    endif()
    if(GGML_AVX2)
        list(APPEND _arch_flags -mavx2)
    endif()
    if(GGML_FMA)
        list(APPEND _arch_flags -mfma)
    endif()
    if(GGML_F16C)
        list(APPEND _arch_flags -mf16c)
    endif()
    if(_arch_flags)
        target_compile_options(${target} PRIVATE ${_arch_flags})
    endif()
endfunction()

# ---------------------------------------------------------------------------
# crisp_audio — shared audio-encoder library, lives in CrispASR. The path is
# overridable via -DCRISP_AUDIO_DIR=... ; default is the sibling-repo layout
# the team uses on dev machines (~/code/CrispEmbed alongside ~/code/CrispASR).
# When the directory is missing we silently skip — audio paths will fail at
# runtime with a clear error from crispembed_encode_audio() instead.
# ---------------------------------------------------------------------------
set(CRISP_AUDIO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CrispASR/crisp_audio"
    CACHE PATH "Path to CrispASR's crisp_audio subdirectory")
set(CRISPEMBED_HAS_CRISP_AUDIO OFF)
if(EXISTS "${CRISP_AUDIO_DIR}/CMakeLists.txt")
    message(STATUS "crispembed: linking crisp_audio from ${CRISP_AUDIO_DIR}")
    set(CRISPEMBED_HAS_CRISP_AUDIO ON)
else()
    message(STATUS "crispembed: crisp_audio not found at ${CRISP_AUDIO_DIR} — audio paths disabled")
endif()

# ---------------------------------------------------------------------------
# crisp_punc — shared punctuation library, lives in CrispASR.
# When present, replaces the local fireredpunc.cpp + pcs.cpp copies.
# ---------------------------------------------------------------------------
set(CRISP_PUNC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CrispASR/crisp_punc"
    CACHE PATH "Path to CrispASR's crisp_punc subdirectory")
set(CRISPEMBED_HAS_CRISP_PUNC OFF)
if(EXISTS "${CRISP_PUNC_DIR}/CMakeLists.txt")
    message(STATUS "crispembed: linking crisp_punc from ${CRISP_PUNC_DIR}")
    set(CRISPEMBED_HAS_CRISP_PUNC ON)
    # Adopting crisp_punc REPLACES src/fireredpunc.cpp + src/pcs.cpp. The two
    # fireredpunc copies HAD diverged, so this silently swapped the punctuation
    # restorer for one with a known tokenizer defect (issue #50). They have since
    # been reconciled in both directions — CrispEmbed's HF WordPiece unification
    # went upstream, CrispASR's #300 no-stacking guard came downstream into the
    # shared core/punct_marks.h — and the two now produce byte-identical output
    # and byte-identical token ids on the same corpora. If you change one copy,
    # change the other; the sibling-crispasr CI job builds this configuration.
else()
    message(STATUS "crispembed: crisp_punc not found at ${CRISP_PUNC_DIR} — using local copies")
endif()

# ---------------------------------------------------------------------------
# crisp_lid — shared text LID library, lives in CrispASR.
# Enables OCR language routing (pick Tesseract model by detected language).
# ---------------------------------------------------------------------------
set(CRISP_LID_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CrispASR/crisp_lid"
    CACHE PATH "Path to CrispASR's crisp_lid subdirectory")
set(CRISPEMBED_HAS_CRISP_LID OFF)
if(EXISTS "${CRISP_LID_DIR}/CMakeLists.txt")
    message(STATUS "crispembed: linking crisp_lid from ${CRISP_LID_DIR}")
    set(CRISPEMBED_HAS_CRISP_LID ON)
else()
    message(STATUS "crispembed: crisp_lid not found at ${CRISP_LID_DIR} — LID disabled")
endif()

# ---------------------------------------------------------------------------
# crisp_truecase — shared truecasing library, lives in CrispASR.
# Post-OCR truecasing (German noun capitalization, etc.).
# ---------------------------------------------------------------------------
set(CRISP_TRUECASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CrispASR/crisp_truecase"
    CACHE PATH "Path to CrispASR's crisp_truecase subdirectory")
set(CRISPEMBED_HAS_CRISP_TRUECASE OFF)
if(EXISTS "${CRISP_TRUECASE_DIR}/CMakeLists.txt")
    message(STATUS "crispembed: linking crisp_truecase from ${CRISP_TRUECASE_DIR}")
    set(CRISPEMBED_HAS_CRISP_TRUECASE ON)
else()
    message(STATUS "crispembed: crisp_truecase not found at ${CRISP_TRUECASE_DIR} — truecasing disabled")
endif()

# ---------------------------------------------------------------------------
# Core GGUF loader library
# ---------------------------------------------------------------------------
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/CrispEmbedC2pa.cmake)

add_library(crispembed-core STATIC
    src/core/gguf_loader.cpp
    src/core/mel.cpp
    src/core/image_out.cpp
    src/core/backend_modules.cpp
    src/core/shortest_double.c
)
crispembed_enable_c2pa(crispembed-core)
target_include_directories(crispembed-core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/include
)
target_link_libraries(crispembed-core PUBLIC ggml ggml-base)
target_include_directories(crispembed-core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/core/third_party)

# Pull crisp_audio in AFTER crispembed-core is defined: crisp_audio's
# CMakeLists picks crispembed-core as its dependency target.
if(CRISPEMBED_HAS_CRISP_PUNC)
    add_subdirectory(${CRISP_PUNC_DIR}
                     ${CMAKE_BINARY_DIR}/crisp_punc)
endif()
if(CRISPEMBED_HAS_CRISP_LID)
    add_subdirectory(${CRISP_LID_DIR}
                     ${CMAKE_BINARY_DIR}/crisp_lid)
endif()
if(CRISPEMBED_HAS_CRISP_TRUECASE)
    add_subdirectory(${CRISP_TRUECASE_DIR}
                     ${CMAKE_BINARY_DIR}/crisp_truecase)
endif()
if(CRISPEMBED_HAS_CRISP_AUDIO)
    add_subdirectory(${CRISP_AUDIO_DIR}
                     ${CMAKE_BINARY_DIR}/crisp_audio)
endif()

# ---------------------------------------------------------------------------
# CrispEmbed library
# ---------------------------------------------------------------------------
set(CRISPEMBED_SOURCES
    src/crispembed.cpp
    src/imatrix.cpp
    src/decoder_embed.cpp
    src/tokenizer.cpp
    src/tokenizer_spm.cpp
    src/tokenizer_bpe.cpp
    src/image_preprocess.cpp
    examples/cli/model_mgr.cpp
)
if(CRISPEMBED_HAS_CRISP_AUDIO)
    list(APPEND CRISPEMBED_SOURCES src/bidirlm_audio.cpp)
endif()
list(APPEND CRISPEMBED_SOURCES src/bidirlm_vision.cpp)
list(APPEND CRISPEMBED_SOURCES src/vit_embed.cpp)
list(APPEND CRISPEMBED_SOURCES src/clip_text_embed.cpp)
list(APPEND CRISPEMBED_SOURCES src/cnn_embed.cpp)
list(APPEND CRISPEMBED_SOURCES src/face_align.cpp)
list(APPEND CRISPEMBED_SOURCES src/math_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/smt_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/transcoda_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/tromr_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/flova_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/hmer_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/bttr_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/posformer_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/ppformulanet_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/ppformulanet_l_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/ppocrv6_ocr.cpp src/greek_compact.cpp)
list(APPEND CRISPEMBED_SOURCES src/ppocrv6_det.cpp)
list(APPEND CRISPEMBED_SOURCES src/pplcnet_orientation.cpp)
list(APPEND CRISPEMBED_SOURCES src/easyocr_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/waraqa_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/heocr_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/heocr_crnn_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/uvdoc.cpp)
list(APPEND CRISPEMBED_SOURCES src/heocr_table_det.cpp)
list(APPEND CRISPEMBED_SOURCES src/pylaia_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/muharaf_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/easyocr_layout.cpp)
list(APPEND CRISPEMBED_SOURCES src/easyocr_pipeline.cpp)
list(APPEND CRISPEMBED_SOURCES src/easyocr_postprocess.cpp)
list(APPEND CRISPEMBED_SOURCES src/easyocr_craft.cpp)
list(APPEND CRISPEMBED_SOURCES src/ocr_detect.cpp)
list(APPEND CRISPEMBED_SOURCES src/ocr_pipeline.cpp)
list(APPEND CRISPEMBED_SOURCES src/ocr_crop.cpp)
list(APPEND CRISPEMBED_SOURCES src/ocr_pipeline_pool.cpp)
list(APPEND CRISPEMBED_SOURCES src/ocr_region_router.cpp)
list(APPEND CRISPEMBED_SOURCES src/ocr_orchestrator.cpp)
list(APPEND CRISPEMBED_SOURCES src/layout_detect.cpp)
list(APPEND CRISPEMBED_SOURCES src/kraken_blla.cpp)
list(APPEND CRISPEMBED_SOURCES src/kraken_line_image.cpp)
list(APPEND CRISPEMBED_SOURCES src/eynollah_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/eynollah_seg.cpp)
list(APPEND CRISPEMBED_SOURCES src/page_xml.cpp)
list(APPEND CRISPEMBED_SOURCES src/surya_det.cpp)
list(APPEND CRISPEMBED_SOURCES src/mixtex_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/qwen2vl_ocr.cpp)
if(NOT EMSCRIPTEN)
    list(APPEND CRISPEMBED_SOURCES src/paddle_batch.cpp src/paddle_document.cpp src/paddle_document_api.cpp src/paddle_rectify.cpp
        src/pp_doclayout_v4.cpp src/pp_doclayout_v4_encoder.cpp
        src/pp_doclayout_v4_decoder.cpp src/pp_doclayout_v4_postprocess.cpp)
endif()
list(APPEND CRISPEMBED_SOURCES src/mineru_ocr.cpp src/mineru_document.cpp src/mineru_postprocess.cpp
     src/mineru_table_image.cpp)
# Match pinned upstream Pillow scalar double coefficient operation order.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(src/lighton4b_pillow_resize.cpp src/lighton4b_physical_f16_vision.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()
# Exact Python float semantics (bbox ratios, luminance): never fuse mul+add.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(src/mineru_document.cpp src/mineru_postprocess.cpp src/mineru_table_image.cpp
                                PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()
list(APPEND CRISPEMBED_SOURCES src/pagecleave.cpp src/doc_split.cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang") # numpy/Pillow arithmetic: never fuse mul+add
    set_source_files_properties(src/pagecleave.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()
list(APPEND CRISPEMBED_SOURCES src/oxr_ocr.cpp src/oxr_api.cpp src/oxr_layout_api.cpp)
# Native OXR document route (CRISPEMBED_OXR_NATIVE_DOC=1) and its generic parts.
list(APPEND CRISPEMBED_SOURCES src/oxr_document.cpp src/oxr_document_text.cpp src/oxr_document_api.cpp
     src/xycut_plus_plus.cpp src/cv_compat.cpp)
# OpenCV-exact float accumulation: no FMA contraction (x86-64 SSE baseline wheels).
if(NOT MSVC)
    set_source_files_properties(src/cv_compat.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    # Waraqa embeds the same OpenCV uint8 cubic/area resize arithmetic.
    set_source_files_properties(src/waraqa_ocr.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    # HeOCR embeds Pillow bilinear resize fixed-point arithmetic and torch-style floats.
    set_source_files_properties(src/heocr_ocr.cpp src/heocr_crnn_ocr.cpp src/uvdoc.cpp src/heocr_table_det.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    # PyLaia embeds Pillow LANCZOS fixed-point resize and PyTorch-ordered LSTM gates.
    set_source_files_properties(src/pylaia_ocr.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    # Muharaf embeds the same Pillow bilinear resize and sinusoidal/torch float math.
    set_source_files_properties(src/muharaf_ocr.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
list(APPEND CRISPEMBED_SOURCES src/internvl2_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/gliner_ner.cpp)
list(APPEND CRISPEMBED_SOURCES src/lfm2_embed.cpp src/gemma_decision.cpp src/ultrabert_embed.cpp)
list(APPEND CRISPEMBED_SOURCES src/josev2b_backbone.cpp src/josev2b_head.cpp
    src/josev2b_text_frontend.cpp src/josev2b_answer_serializer.cpp
    src/josev2b_composed.cpp src/pplx_decider.cpp src/systemone_api.cpp)
# Match the audited scalar operation order in the composed Josev CPU profile.
# Qwen helpers are shared with OCR; final OCR qualification must use this source.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_property(SOURCE src/josev2b_backbone.cpp src/josev2b_head.cpp
        src/josev2b_text_frontend.cpp src/josev2b_answer_serializer.cpp
        src/josev2b_composed.cpp src/qwen35_decoder.cpp src/qwen35_attention.cpp
        src/qwen35_linear.cpp src/qwen35_delta.cpp src/lighton4b_physical_gdn_source_ops.cpp src/lighton4b_physical_q6_tiled.cpp src/qwen35_norm.cpp
        src/qwen35_positions.cpp src/qwen35_profile.cpp
        APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
    set_property(SOURCE src/qwen35_graph_decoder.cpp APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()
list(APPEND CRISPEMBED_SOURCES src/scan_cleanup.cpp)
list(APPEND CRISPEMBED_SOURCES src/ocr_photo.cpp)
list(APPEND CRISPEMBED_SOURCES src/nafnet_denoise.cpp)
list(APPEND CRISPEMBED_SOURCES src/text_sr.cpp)
list(APPEND CRISPEMBED_SOURCES src/tbsrn_sr.cpp)
list(APPEND CRISPEMBED_SOURCES src/pan_sr.cpp)
list(APPEND CRISPEMBED_SOURCES src/sam2.cpp src/sam2_capi.cpp)
list(APPEND CRISPEMBED_SOURCES src/hat_sr.cpp)
list(APPEND CRISPEMBED_SOURCES src/dat_sr.cpp)
list(APPEND CRISPEMBED_SOURCES src/deepseek_ocr2.cpp)
list(APPEND CRISPEMBED_SOURCES src/unlimited_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/unlimited_ocr2_dash.cpp)
list(APPEND CRISPEMBED_SOURCES src/restormer.cpp)
list(APPEND CRISPEMBED_SOURCES src/granite_vision_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/smoldocling_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/pix2struct.cpp)
list(APPEND CRISPEMBED_SOURCES src/parseq_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/glm_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/bert_ner.cpp)
list(APPEND CRISPEMBED_SOURCES src/word_align.cpp)
# Vowel points and accents for Hebrew and Arabic; also built alone by tools/diacritics.
list(APPEND CRISPEMBED_SOURCES src/diacritizer.cpp)
if(NOT MSVC)
    # GCC computes the gates several at a time only if comparisons may raise no exceptions.
    set_source_files_properties(src/diacritizer.cpp PROPERTIES COMPILE_OPTIONS -fno-trapping-math)
endif()
list(APPEND CRISPEMBED_SOURCES src/got_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/lfm2_vl_ocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/lightonocr.cpp)
list(APPEND CRISPEMBED_SOURCES src/lighton4b_physical_gdn_source_ops.cpp src/lighton4b_physical_q6_tiled.cpp src/qwen35_delta.cpp src/qwen35_linear.cpp src/qwen35_attention.cpp src/qwen35_decoder.cpp src/qwen35_vision.cpp src/lighton4b_vision_owner.cpp src/qwen35_norm.cpp src/qwen35_profile.cpp src/qwen35_positions.cpp src/qwen35_image.cpp src/lighton4b_pillow_resize.cpp src/lighton4b_physical_f16_vision.cpp src/qwen35_tokenizer.cpp src/qwen35_ocr.cpp)
if(NOT EMSCRIPTEN)
    list(APPEND CRISPEMBED_SOURCES src/nuqta_ocr_native.cpp)
endif()
# Main native/WASM shared decoder resolves the helper to its closed stub. The
# supported private ABI definition remains PRIVATE to crispembed-qwen35-delta.
list(APPEND CRISPEMBED_SOURCES src/lighton4b_physical_f16_attention.cpp)
# Experimental MiniCPM-OCR-1.0 (default-off: CRISPEMBED_MINICPM_OCR); reuses the qwen35 decoder.
list(APPEND CRISPEMBED_SOURCES src/minicpm_ocr_vision.cpp src/minicpm_ocr.cpp src/qwen35_graph_decoder.cpp
     src/qwen35_graph_kv_decoder.cpp src/qwen35_ocr_gpu.cpp)
list(APPEND CRISPEMBED_SOURCES src/tesseract_lstm.cpp)
list(APPEND CRISPEMBED_SOURCES src/tesseract_recoder.cpp src/tesseract_dawg_score.cpp)
list(APPEND CRISPEMBED_SOURCES src/tesseract_dawg.cpp src/tesseract_dawg_legacy.cpp)
list(APPEND CRISPEMBED_SOURCES src/tesseract_pageseg.cpp)
if(NOT CRISPEMBED_HAS_CRISP_PUNC)
    list(APPEND CRISPEMBED_SOURCES src/fireredpunc.cpp)
    list(APPEND CRISPEMBED_SOURCES src/pcs.cpp)
endif()
list(APPEND CRISPEMBED_SOURCES src/morph_fast.cpp)
list(APPEND CRISPEMBED_SOURCES src/cc_detect.cpp)
list(APPEND CRISPEMBED_SOURCES src/classical_preproc.cpp)
list(APPEND CRISPEMBED_SOURCES src/ocr_render.cpp)
# Compile the pinned Unicode bidi implementation into our existing archives.
# Keeping it in CRISPEMBED_SOURCES also closes mobile static/shared link graphs.
list(APPEND CRISPEMBED_SOURCES vendor/sheenbidi/Source/SheenBidi.c)
set_source_files_properties(vendor/sheenbidi/Source/SheenBidi.c PROPERTIES
    COMPILE_DEFINITIONS SB_CONFIG_UNITY
    INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/vendor/sheenbidi/Headers;${CMAKE_CURRENT_SOURCE_DIR}/vendor/sheenbidi/Source")
set_source_files_properties(src/ocr_render.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/vendor/sheenbidi/Headers")
list(APPEND CRISPEMBED_SOURCES src/dewarp.cpp)
list(APPEND CRISPEMBED_SOURCES src/kie_pipeline.cpp)
list(APPEND CRISPEMBED_SOURCES src/lilt_kie.cpp)
list(APPEND CRISPEMBED_SOURCES src/tps_warp.cpp)
list(APPEND CRISPEMBED_SOURCES src/tps_locnet.cpp)
list(APPEND CRISPEMBED_SOURCES src/safmn_sr.cpp)
list(APPEND CRISPEMBED_SOURCES src/adair.cpp)
list(APPEND CRISPEMBED_SOURCES src/instructir.cpp)
list(APPEND CRISPEMBED_SOURCES src/esrgan_sr.cpp)
list(APPEND CRISPEMBED_SOURCES src/swinir_sr.cpp)
list(APPEND CRISPEMBED_SOURCES src/scunet_denoise.cpp)
list(APPEND CRISPEMBED_SOURCES src/pdf_info.cpp)
list(APPEND CRISPEMBED_SOURCES src/marker.cpp src/marker_document.cpp src/marker_backend.cpp src/marker_artifact.cpp)
# The shared target compiles these sources separately from the static library.
# Keep Marker provenance identical in both, without changing other backends.
include(cmake/MarkerIdentity.cmake)
set_source_files_properties(src/marker.cpp PROPERTIES
    COMPILE_DEFINITIONS "CRISPEMBED_VERSION_STR=\"${CRISPEMBED_VERSION_RAW}\";CRISPEMBED_MARKER_BUILD_ID=\"${CRISPEMBED_MARKER_BUILD_ID}\"")
list(APPEND CRISPEMBED_SOURCES src/table_parse.cpp)
# MoEdern1.5M raw-text/role public API: default-off gates, exact arithmetic.
set(CRISPEMBED_MOEDERN_SOURCES src/moedern_text_engine.cpp src/moedern_text_frontend.cpp src/moedern_family_engine.cpp
    src/moedern_text.cpp src/moedern_text_api.cpp)
list(APPEND CRISPEMBED_SOURCES ${CRISPEMBED_MOEDERN_SOURCES})
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(${CRISPEMBED_MOEDERN_SOURCES} PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
endif()
# 27M/115M dispatch (runtime gate CRISPEMBED_MOEDERN_FAMILY, default off).
set_source_files_properties(src/moedern_text.cpp PROPERTIES COMPILE_DEFINITIONS CRISPEMBED_MOEDERN_FAMILY_ENGINE)

# Emscripten (browser) builds: leave out the large VLM/document engines. A
# browser cannot load their multi-GB weights, and their code pushed
# crispembed_ocr.wasm past its 4 MiB budget. src/wasm_excluded_engines.cpp
# supplies the entry points the unified OCR dispatcher and the orchestrator
# still name: each *_init reports "not available in the WASM build" and returns
# NULL. Native builds are unchanged. The shared Qwen3.5 decoder helpers stay
# (Josev uses them); the linker drops whatever no kept engine reaches.
if(EMSCRIPTEN)
    set(CRISPEMBED_WASM_EXCLUDED_SOURCES
        src/qwen2vl_ocr.cpp                       # TeleOCR / Qwen2-VL / Qwen3-VL
        src/mineru_ocr.cpp src/mineru_document.cpp src/mineru_postprocess.cpp src/mineru_table_image.cpp
        src/oxr_ocr.cpp src/oxr_api.cpp src/oxr_layout_api.cpp
        src/oxr_document.cpp src/oxr_document_text.cpp src/oxr_document_api.cpp
        src/marker.cpp src/marker_document.cpp src/marker_backend.cpp src/marker_artifact.cpp
        src/qwen35_ocr.cpp src/qwen35_vision.cpp src/qwen35_image.cpp src/lighton4b_pillow_resize.cpp src/lighton4b_physical_f16_vision.cpp src/qwen35_tokenizer.cpp  # Ovis/Qwen3.5-OCR
        src/minicpm_ocr_vision.cpp src/minicpm_ocr.cpp src/qwen35_graph_decoder.cpp src/qwen35_graph_kv_decoder.cpp src/qwen35_ocr_gpu.cpp
        src/unlimited_ocr.cpp src/unlimited_ocr2_dash.cpp
        src/got_ocr.cpp src/glm_ocr.cpp src/internvl2_ocr.cpp src/granite_vision_ocr.cpp
        src/lightonocr.cpp src/deepseek_ocr2.cpp src/smoldocling_ocr.cpp src/lfm2_vl_ocr.cpp
        src/pix2struct.cpp
    )
    list(REMOVE_ITEM CRISPEMBED_SOURCES ${CRISPEMBED_WASM_EXCLUDED_SOURCES})
    list(APPEND CRISPEMBED_SOURCES src/wasm_excluded_engines.cpp)
endif()

add_library(crispembed STATIC ${CRISPEMBED_SOURCES})
# Version string for output provenance (hOCR ocr-system, ALTO
# softwareVersion, PDF XMP). An archived document should be traceable to a
# build, and naming the software without a version is not that.
target_compile_definitions(crispembed PRIVATE CRISPEMBED_VERSION_STR="${CRISPEMBED_VERSION_RAW}")
# Xcode supports configuration-dependent definitions on targets, not sources.
# This also identifies multi-config builds without requiring a Git checkout.
target_compile_definitions(crispembed PRIVATE CRISPEMBED_MARKER_BUILD_CONFIG="$<CONFIG>")
if(CRISPEMBED_HAS_CRISP_AUDIO)
    target_compile_definitions(crispembed PRIVATE CRISPEMBED_HAS_CRISP_AUDIO)
endif()
target_include_directories(crispembed PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/include
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/cli
)
# Enable SIMD intrinsics in cpu_ops.h (AVX2/FMA on x86, NEON on ARM)
crispembed_apply_arch_flags(crispembed)
# Avoid name clash with the DLL import lib (both would be crispembed.lib on Windows)
set_target_properties(crispembed PROPERTIES ARCHIVE_OUTPUT_NAME crispembed-static)

find_package(Threads REQUIRED)
target_link_libraries(crispembed PUBLIC
    crispembed-core
    ggml
    ggml-base
    ggml-cpu
    Threads::Threads
    ${CMAKE_DL_LIBS}
)
if(GGML_BLAS)
    find_package(BLAS)
    if(BLAS_FOUND)
        target_link_libraries(crispembed PUBLIC ${BLAS_LIBRARIES})
    endif()
endif()
if(CRISPEMBED_HAS_CRISP_AUDIO)
    target_link_libraries(crispembed PUBLIC crisp_audio)
endif()
if(CRISPEMBED_HAS_CRISP_PUNC)
    target_link_libraries(crispembed PUBLIC crisp_punc)
endif()
if(CRISPEMBED_HAS_CRISP_LID)
    target_link_libraries(crispembed PUBLIC crisp_lid)
endif()
if(CRISPEMBED_HAS_CRISP_TRUECASE)
    target_link_libraries(crispembed PUBLIC crisp_truecase)
endif()

# ---------------------------------------------------------------------------
# CLI binaries (skip on iOS — no standalone executables)
# ---------------------------------------------------------------------------
if(NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")

# Installed binaries live in <prefix>/bin and need to find their .so/.dylib
# siblings in <prefix>/lib. The literal $ORIGIN must be single-quoted to
# survive CMake's processing.
if(APPLE)
    set(CRISPEMBED_BIN_INSTALL_RPATH "@loader_path/../lib")
elseif(UNIX)
    set(CRISPEMBED_BIN_INSTALL_RPATH "$ORIGIN/../lib")
else()
    set(CRISPEMBED_BIN_INSTALL_RPATH "")
endif()

add_executable(crispembed-cli
    examples/cli/main.cpp
    examples/cli/inpaint_cli.cpp
    examples/cli/doc_split_cli.cpp
    examples/cli/diacritize_cli.cpp
)
target_include_directories(crispembed-cli PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/cli
)
target_link_libraries(crispembed-cli PRIVATE crispembed)
set_target_properties(crispembed-cli PROPERTIES
    OUTPUT_NAME  crispembed
    INSTALL_RPATH "${CRISPEMBED_BIN_INSTALL_RPATH}"
)
install(TARGETS crispembed-cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

add_executable(crispembed-byt5 examples/byt5/main.cpp)
target_link_libraries(crispembed-byt5 PRIVATE crispembed)
set_target_properties(crispembed-byt5 PROPERTIES INSTALL_RPATH "${CRISPEMBED_BIN_INSTALL_RPATH}")
install(TARGETS crispembed-byt5 RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

add_executable(crispembed-marker examples/marker/main.cpp)
target_link_libraries(crispembed-marker PRIVATE crispembed)
set_target_properties(crispembed-marker PROPERTIES INSTALL_RPATH "${CRISPEMBED_BIN_INSTALL_RPATH}")
install(TARGETS crispembed-marker RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

add_executable(crispembed-server
    examples/server/server.cpp
)
target_include_directories(crispembed-server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/server
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/cli
)
target_link_libraries(crispembed-server PRIVATE crispembed)
set_target_properties(crispembed-server PROPERTIES
    INSTALL_RPATH "${CRISPEMBED_BIN_INSTALL_RPATH}"
)
install(TARGETS crispembed-server RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

add_executable(crispembed-quantize
    tools/quantize.cpp
)
target_include_directories(crispembed-quantize PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/include
)
target_link_libraries(crispembed-quantize PRIVATE ggml ggml-base ggml-cpu Threads::Threads)
set_target_properties(crispembed-quantize PROPERTIES
    OUTPUT_NAME  crispembed-quantize
    INSTALL_RPATH "${CRISPEMBED_BIN_INSTALL_RPATH}"
)
install(TARGETS crispembed-quantize RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# Host-only unit test for the server's JSON input parser (issue #34) — no model/lib.
add_executable(test-server-json-input tests/test_server_json_input.cpp)
target_include_directories(test-server-json-input PRIVATE ${CMAKE_SOURCE_DIR}/examples/server
                                                          ${CMAKE_SOURCE_DIR}/src)

# Host-only: server admission/metrics and the OpenAI-shaped OCR request parser.
add_executable(test-server-load-control tests/test_server_load_control.cpp)
target_include_directories(test-server-load-control PRIVATE ${CMAKE_SOURCE_DIR}/examples/server
                                                            ${CMAKE_SOURCE_DIR}/src)
find_package(Threads REQUIRED)
target_link_libraries(test-server-load-control PRIVATE Threads::Threads)

# Host-only: the "never stack punctuation on punctuation" predicate (#300).
add_executable(test-punct-marks tests/test_punct_marks.cpp)
target_include_directories(test-punct-marks PRIVATE src)

# Host-only: the files CrispEmbed mirrors from CrispASR must not drift (#50).
# Skips unless CRISPASR_SIBLING_DIR points at a real checkout, so a standalone
# build is unaffected; the sibling-crispasr CI job supplies it.
add_executable(test-cross-repo-sync tests/test_cross_repo_sync.cpp)
target_include_directories(test-cross-repo-sync PRIVATE src)

# Host-only unit test for arch-driven GGUF hparam key resolution (issue #33 / A2).
add_executable(test-hparam-keys tests/test_hparam_keys.cpp)
target_include_directories(test-hparam-keys PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(test-unlimited-ocr2-tiles tests/test_unlimited_ocr2_tiles.cpp)
target_include_directories(test-unlimited-ocr2-tiles PRIVATE ${CMAKE_SOURCE_DIR}/src)
add_executable(test-unlimited-ocr2-text tests/test_unlimited_ocr2_text.cpp)
target_include_directories(test-unlimited-ocr2-text PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/tests)
add_executable(test-minicpm-ocr-tiles tests/test_minicpm_ocr_tiles.cpp)
target_include_directories(test-minicpm-ocr-tiles PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(test-hmer tests/test_hmer.cpp)
target_link_libraries(test-hmer PRIVATE crispembed)

add_executable(test-bttr tests/test_bttr.cpp)
target_link_libraries(test-bttr PRIVATE crispembed)

add_executable(test-hmer-image tests/test_hmer_image.cpp)
target_link_libraries(test-hmer-image PRIVATE crispembed)

add_executable(test-bttr-beam tests/test_bttr_beam.cpp)
target_link_libraries(test-bttr-beam PRIVATE crispembed)

add_executable(test-posformer tests/test_posformer.cpp)
target_link_libraries(test-posformer PRIVATE crispembed)

add_executable(test-parseq tests/test_parseq.cpp)
target_link_libraries(test-parseq PRIVATE crispembed)

add_executable(test-easyocr tests/test_easyocr.cpp)
target_include_directories(test-easyocr PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-easyocr PRIVATE crispembed)

add_executable(test-waraqa tests/test_waraqa.cpp)
target_include_directories(test-waraqa PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-waraqa PRIVATE crispembed)

add_executable(test-waraqa-diff tests/test_waraqa_diff.cpp)
target_include_directories(test-waraqa-diff PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-waraqa-diff PRIVATE crispembed)

add_executable(test-heocr tests/test_heocr.cpp)
target_include_directories(test-heocr PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-heocr PRIVATE crispembed)

add_executable(test-heocr-diff tests/test_heocr_diff.cpp)
target_include_directories(test-heocr-diff PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-heocr-diff PRIVATE crispembed)

add_executable(test-heocr-crnn tests/test_heocr_crnn.cpp)
target_include_directories(test-heocr-crnn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-heocr-crnn PRIVATE crispembed)

add_executable(test-heocr-crnn-diff tests/test_heocr_crnn_diff.cpp)
target_include_directories(test-heocr-crnn-diff PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-heocr-crnn-diff PRIVATE crispembed)

add_executable(test-uvdoc tests/test_uvdoc.cpp)
target_include_directories(test-uvdoc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-uvdoc PRIVATE crispembed)

add_executable(test-uvdoc-diff tests/test_uvdoc_diff.cpp)
target_include_directories(test-uvdoc-diff PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-uvdoc-diff PRIVATE crispembed)

add_executable(test-heocr-table-det tests/test_heocr_table_det.cpp)
target_include_directories(test-heocr-table-det PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-heocr-table-det PRIVATE crispembed)

add_executable(test-heocr-table-det-diff tests/test_heocr_table_det_diff.cpp)
target_include_directories(test-heocr-table-det-diff PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-heocr-table-det-diff PRIVATE crispembed)

add_executable(test-pylaia tests/test_pylaia.cpp)
target_include_directories(test-pylaia PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-pylaia PRIVATE crispembed)

add_executable(test-pylaia-diff tests/test_pylaia_diff.cpp)
target_include_directories(test-pylaia-diff PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-pylaia-diff PRIVATE crispembed)

add_executable(test-trocr-diff tests/test_trocr_diff.cpp)
target_include_directories(test-trocr-diff PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-trocr-diff PRIVATE crispembed)

add_executable(test-muharaf tests/test_muharaf.cpp)
target_include_directories(test-muharaf PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-muharaf PRIVATE crispembed)

add_executable(test-muharaf-diff tests/test_muharaf_diff.cpp)
target_include_directories(test-muharaf-diff PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-muharaf-diff PRIVATE crispembed)

add_executable(test-easyocr-diff tests/test_easyocr_diff.cpp)
target_include_directories(test-easyocr-diff PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-easyocr-diff PRIVATE crispembed)

add_executable(test-easyocr-benchmark tests/test_easyocr_benchmark.cpp)
target_include_directories(test-easyocr-benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-easyocr-benchmark PRIVATE crispembed)

add_executable(test-easyocr-dbnet tests/test_easyocr_dbnet.cpp)
target_include_directories(test-easyocr-dbnet PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-easyocr-dbnet PRIVATE crispembed)

add_executable(test-dbnet-diff tests/test_dbnet_diff.cpp)
target_link_libraries(test-dbnet-diff PRIVATE crispembed)

add_executable(test-dbnet-benchmark tests/test_dbnet_benchmark.cpp)
target_link_libraries(test-dbnet-benchmark PRIVATE crispembed)

add_executable(test-easyocr-layout tests/test_easyocr_layout.cpp)
target_link_libraries(test-easyocr-layout PRIVATE crispembed)

add_executable(test-easyocr-postprocess tests/test_easyocr_postprocess.cpp)
target_link_libraries(test-easyocr-postprocess PRIVATE crispembed)

add_executable(test-easyocr-pipeline tests/test_easyocr_pipeline.cpp)
target_link_libraries(test-easyocr-pipeline PRIVATE crispembed)

add_executable(test-easyocr-width-shrink tests/test_easyocr_width_shrink.cpp)
target_include_directories(test-easyocr-width-shrink PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-easyocr-width-shrink PRIVATE crispembed)

add_executable(test-easyocr-craft-diff tests/test_easyocr_craft_diff.cpp)
target_include_directories(test-easyocr-craft-diff PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-easyocr-craft-diff PRIVATE crispembed)

add_executable(test-easyocr-craft-benchmark tests/test_easyocr_craft_benchmark.cpp)
target_include_directories(test-easyocr-craft-benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-easyocr-craft-benchmark PRIVATE crispembed)

if(NOT WIN32)
    add_executable(test-posformer-batch tests/test_posformer_batch.cpp)
    target_link_libraries(test-posformer-batch PRIVATE crispembed)
endif()

add_executable(test-ppformulanet tests/test_ppformulanet.cpp)
target_link_libraries(test-ppformulanet PRIVATE crispembed)

add_executable(test-ppformulanet-l tests/test_ppformulanet_l.cpp)
target_link_libraries(test-ppformulanet-l PRIVATE crispembed)

add_executable(test-mixtex tests/test_mixtex.cpp)
target_link_libraries(test-mixtex PRIVATE crispembed)

add_executable(test-mixtex-diff tests/test_mixtex_diff.cpp)
target_link_libraries(test-mixtex-diff PRIVATE crispembed)

add_executable(test-math-ocr-diff tests/test_math_ocr_diff.cpp)
target_link_libraries(test-math-ocr-diff PRIVATE crispembed)

add_executable(test-smt-diff tests/test_smt_diff.cpp)
target_link_libraries(test-smt-diff PRIVATE crispembed)

add_executable(test-transcoda-diff tests/test_transcoda_diff.cpp)
target_link_libraries(test-transcoda-diff PRIVATE crispembed)

add_executable(test-smt-reco tests/test_smt_reco.cpp)
target_link_libraries(test-smt-reco PRIVATE crispembed)

add_executable(test-tromr-diff tests/test_tromr_diff.cpp)
target_link_libraries(test-tromr-diff PRIVATE crispembed)

add_executable(test-flova-diff tests/test_flova_diff.cpp)
target_link_libraries(test-flova-diff PRIVATE crispembed)

add_executable(test-hat-diff tests/test_hat_diff.cpp)
target_link_libraries(test-hat-diff PRIVATE crispembed)

add_executable(test-surya-det tests/test_surya_det.cpp)
target_link_libraries(test-surya-det PRIVATE crispembed)

add_executable(test-surya-det-diff tests/test_surya_det_diff.cpp)
target_link_libraries(test-surya-det-diff PRIVATE crispembed)

add_executable(test-ocr-detect tests/test_ocr_detect.cpp)
target_link_libraries(test-ocr-detect PRIVATE crispembed)

# Hermetic: DB postprocess scores thin lines over thresholded, not dilated, pixels.
add_executable(test-ocr-detect-score tests/test_ocr_detect_score.cpp)
target_link_libraries(test-ocr-detect-score PRIVATE crispembed)
# Parity driver: tools/ocr_detect_postprocess_parity.py runs this beside the
# upstream DBPostProcess on the same probability maps.
add_executable(ocr-detect-postprocess-dump EXCLUDE_FROM_ALL tests/ocr_detect_postprocess_dump.cpp)
target_link_libraries(ocr-detect-postprocess-dump PRIVATE crispembed)

add_executable(test-ocr-geometry tests/test_ocr_geometry.cpp)
target_link_libraries(test-ocr-geometry PRIVATE crispembed)

add_executable(test-ocr-crop tests/test_ocr_crop.cpp)
target_link_libraries(test-ocr-crop PRIVATE crispembed)

add_executable(test-ocr-photo tests/test_ocr_photo.cpp)
target_link_libraries(test-ocr-photo PRIVATE crispembed)

add_executable(test-ocr-detect-diff tests/test_ocr_detect_diff.cpp)
target_link_libraries(test-ocr-detect-diff PRIVATE crispembed)

add_executable(test-ppocrv6-det-live EXCLUDE_FROM_ALL tests/ppocrv6_det_live.cpp)
target_include_directories(test-ppocrv6-det-live PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-ppocrv6-det-live PRIVATE crispembed)

add_executable(test-ppocrv6-det-diff tests/test_ppocrv6_det_diff.cpp)
target_link_libraries(test-ppocrv6-det-diff PRIVATE crispembed)

add_executable(test-ocr-region-router tests/test_ocr_region_router.cpp)
target_link_libraries(test-ocr-region-router PRIVATE crispembed)

add_executable(test-ocr-recognize tests/test_ocr_recognize.cpp)
target_link_libraries(test-ocr-recognize PRIVATE crispembed)

add_executable(test-layout-detect tests/test_layout_detect.cpp)
target_link_libraries(test-layout-detect PRIVATE crispembed)

if(NOT WIN32)
    add_executable(test-layout-diff tests/test_layout_diff.cpp)
    target_link_libraries(test-layout-diff PRIVATE crispembed)
endif()

add_executable(test-gliner-ner tests/test_gliner_ner.cpp)
target_link_libraries(test-gliner-ner PRIVATE crispembed)

add_executable(test-kie-pipeline tests/test_kie_pipeline.cpp)
target_link_libraries(test-kie-pipeline PRIVATE crispembed)

add_executable(test-bert-ner tests/test_bert_ner.cpp)
target_link_libraries(test-bert-ner PRIVATE crispembed)

add_executable(test-diacritizer tests/test_diacritizer.cpp)
target_link_libraries(test-diacritizer PRIVATE crispembed)

add_executable(test-kraken-blla tests/test_kraken_blla.cpp)
target_link_libraries(test-kraken-blla PRIVATE crispembed)

add_executable(test-kraken-blla-diff tests/test_kraken_blla_diff.cpp)
target_include_directories(test-kraken-blla-diff PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-kraken-blla-diff PRIVATE crispembed)

add_executable(test-eynollah-seg tests/test_eynollah_seg.cpp)
target_link_libraries(test-eynollah-seg PRIVATE crispembed)
target_include_directories(test-eynollah-seg PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
add_executable(test-eynollah-ocr tests/test_eynollah_ocr.cpp)
target_link_libraries(test-eynollah-ocr PRIVATE crispembed)
target_include_directories(test-eynollah-ocr PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
add_executable(test-kraken-line-image tests/test_kraken_line_image.cpp src/kraken_line_image.cpp)
target_include_directories(test-kraken-line-image PRIVATE src)

add_executable(test-lightonocr tests/test_lightonocr.cpp)
target_link_libraries(test-lightonocr PRIVATE crispembed)

# Candidate profile controls and a separately compiled observer backend. The
# trace hooks are absent from the ordinary production library.
add_executable(test-lightonocr3-contract tests/test_lightonocr3_contract.cpp)
target_link_libraries(test-lightonocr3-contract PRIVATE crispembed)
add_executable(lightonocr3-trace tests/lightonocr3_trace.cpp src/lightonocr.cpp)
target_compile_definitions(lightonocr3-trace PRIVATE CRISPEMBED_LIGHTONOCR3_TESTING=1)
crispembed_apply_arch_flags(lightonocr3-trace)
target_link_libraries(lightonocr3-trace PRIVATE crispembed)

add_executable(test-lilt-kie tests/test_lilt_kie.cpp)
target_link_libraries(test-lilt-kie PRIVATE crispembed)

add_executable(test-lilt-diff tests/test_lilt_diff.cpp)
target_link_libraries(test-lilt-diff PRIVATE crispembed)

add_executable(test-gliner-diff tests/test_gliner_diff.cpp)
target_link_libraries(test-gliner-diff PRIVATE crispembed)

add_executable(test-scan-cleanup tests/test_scan_cleanup.cpp)
target_link_libraries(test-scan-cleanup PRIVATE crispembed)
add_executable(test-page-xml tests/test_page_xml.cpp)
target_link_libraries(test-page-xml PRIVATE crispembed)
add_executable(test-pil-lanczos tests/test_pil_lanczos.cpp)
target_include_directories(test-pil-lanczos PRIVATE src)
add_executable(test-fast-cpu-ops tests/test_fast_cpu_ops.cpp)
target_link_libraries(test-fast-cpu-ops PRIVATE crispembed)

add_executable(test-ocr-orchestrator tests/test_ocr_orchestrator.cpp)
target_link_libraries(test-ocr-orchestrator PRIVATE crispembed)

# Model-free snapshot contract: no model/GPU library is needed by this target.
add_executable(test-ocr-review tests/test_ocr_review.cpp)
target_include_directories(test-ocr-review PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(test-conv-ext tests/test_conv_ext.cpp)
target_link_libraries(test-conv-ext PRIVATE crispembed)

add_executable(test-tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test-tokenizer PRIVATE crispembed)

# Hermetic: core/bpe.h is header-only, so this needs no model, vocab or ggml.
add_executable(test-qwen-pretokenize tests/test_qwen_pretokenize.cpp)
target_include_directories(test-qwen-pretokenize PRIVATE src)

# Hermetic: core/bpe.h + core/unicode_categ.h are header-only.
add_executable(test-o200k-pretokenize tests/test_o200k_pretokenize.cpp)
target_include_directories(test-o200k-pretokenize PRIVATE src)

add_executable(test-ministral-pretokenize tests/test_ministral_pretokenize.cpp)
target_include_directories(test-ministral-pretokenize PRIVATE src)

# Same, for the LFM2 and DeepSeek-OCR-2/Unlimited-OCR pre-tokenizers and the
# bpe_one merge tie-break. Regenerate with tools/gen_bpe_pretokenize_test.py.
add_executable(test-bpe-pretokenize tests/test_bpe_pretokenize.cpp)
target_include_directories(test-bpe-pretokenize PRIVATE src)

# Hermetic: core/bert_pretok.h HF-Bert pre-tokenization (LaBSE-class WordPiece,
# tokenizer.ggml.pre = "bert") + the tokenizer-family routing table.
add_executable(test-bert-pretokenize tests/test_bert_pretokenize.cpp)
target_include_directories(test-bert-pretokenize PRIVATE src)

# Hermetic: runs of unknown characters in SentencePiece, token strings of BPE.
add_executable(test-tokenizer-unknown tests/test_tokenizer_unknown.cpp src/tokenizer_spm.cpp src/tokenizer_bpe.cpp)
target_include_directories(test-tokenizer-unknown PRIVATE src)

# Hermetic: core/token_offsets.h, places of tokens in the text.
add_executable(test-token-offsets tests/test_token_offsets.cpp)
target_include_directories(test-token-offsets PRIVATE src)

# Hermetic: core/repack_weights.h, on a small file it writes itself.
add_executable(test-repack-weights tests/test_repack_weights.cpp src/core/gguf_loader.cpp)
target_include_directories(test-repack-weights PRIVATE src)
target_link_libraries(test-repack-weights PRIVATE ggml ggml-cpu)

# Hermetic: core/bert_norm.h — HF BertNormalizer's strip_accents+lowercase for
# uncased WordPiece models (the accented-Latin [UNK] fix). Goldens captured
# from HF's own Rust normalizer; also pins the ASCII invariant that makes the
# default safe. Links tokenizer.cpp for the end-to-end WordPiece cases.
add_executable(test-bert-norm tests/test_bert_norm.cpp src/tokenizer.cpp)
target_include_directories(test-bert-norm PRIVATE src)

# Hermetic: awesome-align / SimAlign link extraction against outputs of the
# original implementations (src/word_align.cpp).
add_executable(crispembed-diff-dragoman EXCLUDE_FROM_ALL tests/dragoman_diff.cpp)
target_link_libraries(crispembed-diff-dragoman PRIVATE crispembed)

add_executable(test-word-align tests/test_word_align.cpp src/word_align.cpp)
target_include_directories(test-word-align PRIVATE src tests)

# Tiny random encoders: the dense and the per-token path have to agree, with the
# model's own special tokens (MPNet relative positions, RoPE).
add_executable(test-encoder-inputs tests/test_encoder_inputs.cpp)
target_include_directories(test-encoder-inputs PRIVATE src)
target_link_libraries(test-encoder-inputs PRIVATE crispembed)

# Hermetic: position-table truncation limit and the RoBERTa cross-encoder pair
# layout (<s> a </s></s> b </s>) — the 512-token abort and reranker score fixes.
add_executable(test-pair-truncation tests/test_pair_truncation.cpp src/tokenizer.cpp src/tokenizer_spm.cpp)
target_include_directories(test-pair-truncation PRIVATE src)

# Hermetic: core/spm_norm.h — the SentencePiece Precompiled (nmt_nfkc
# charsmap) normalizer for XLM-R-family Unigram models. Goldens from HF's own
# Precompiled component; pins the printable-ASCII invariant and the \t/control
# handling that "ASCII is untouched" would misstate.
add_executable(test-spm-norm tests/test_spm_norm.cpp)
target_include_directories(test-spm-norm PRIVATE src)

# Live (needs a GGUF): decoded-output A/B for the fireredpunc tokenizer fix.
# Punctuates each input line; the arm is chosen by
# CRISPEMBED_FIREREDPUNC_HF_TOK, so one binary produces both.
#
# Builds in BOTH layouts now. It used to fail to link against a sibling
# CrispASR with `undefined reference to fireredpunc_debug_token_ids`, because
# adopting crisp_punc drops src/fireredpunc.cpp and the shared copy had neither
# that hook nor the tokenizer gate this A/Bs. Both were ported upstream, so the
# two copies expose the same surface and this target is layout-independent.
add_executable(firered-punct-ab tests/firered_punct_ab.cpp)
target_include_directories(firered-punct-ab PRIVATE src)
target_link_libraries(firered-punct-ab PRIVATE crispembed)

# Live (needs a GGUF): drives ANY punctuation model through the public C API,
# which dispatches on general.architecture — so it reaches PCS, which
# firered-punct-ab cannot (it calls fireredpunc_* directly).
add_executable(punct-ab tests/punct_ab.cpp)
target_include_directories(punct-ab PRIVATE src)
target_link_libraries(punct-ab PRIVATE crispembed)

# Explicit future-gate observer, never part of normal builds or installation.
# Keep byte-shared src/pcs.cpp intact; the adapter only inserts diagnostic calls.
option(CRISPEMBED_BUILD_PCS_CAPTURE "Expose test-only PCS provenance/casing observer" OFF)
if(CRISPEMBED_BUILD_PCS_CAPTURE)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(PCS_CAPTURE_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/pcs_gate_observed.cpp")
    add_custom_command(OUTPUT "${PCS_CAPTURE_SOURCE}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/pcs_gate_capture.py"
            prepare --source "${CMAKE_CURRENT_SOURCE_DIR}/src/pcs.cpp" --output "${PCS_CAPTURE_SOURCE}"
        DEPENDS src/pcs.cpp tests/pcs_gate_trace.h tools/pcs_gate_capture.py
        VERBATIM)
    add_executable(punct-ab-capture EXCLUDE_FROM_ALL tests/punct_ab.cpp "${PCS_CAPTURE_SOURCE}")
    target_include_directories(punct-ab-capture PRIVATE src tests)
    target_link_libraries(punct-ab-capture PRIVATE crispembed)
    crispembed_apply_arch_flags(punct-ab-capture)
    set(PCS_CONTROL_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/pcs_matmul_control.cpp")
    add_custom_command(OUTPUT "${PCS_CONTROL_SOURCE}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/pcs_matmul_control.py"
            "${PCS_CAPTURE_SOURCE}" "${PCS_CONTROL_SOURCE}"
        DEPENDS "${PCS_CAPTURE_SOURCE}" tools/pcs_matmul_control.py
        VERBATIM)
    add_executable(punct-ab-matmul-control EXCLUDE_FROM_ALL tests/punct_ab.cpp "${PCS_CONTROL_SOURCE}")
    target_include_directories(punct-ab-matmul-control PRIVATE src tests)
    target_link_libraries(punct-ab-matmul-control PRIVATE crispembed)
    crispembed_apply_arch_flags(punct-ab-matmul-control)
    set(PCS_STEP_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/pcs_step_observed.cpp")
    add_custom_command(OUTPUT "${PCS_STEP_SOURCE}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/pcs_step_capture.py"
            prepare "${PCS_CAPTURE_SOURCE}" "${PCS_STEP_SOURCE}"
        DEPENDS "${PCS_CAPTURE_SOURCE}" tools/pcs_step_capture.py tools/pcs_steps.py tests/pcs_step_trace.h
        VERBATIM)
    set(PCS_STEP_MATMUL_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/pcs_step_matmul.cpp")
    add_custom_command(OUTPUT "${PCS_STEP_MATMUL_SOURCE}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/pcs_matmul_control.py"
            "${PCS_STEP_SOURCE}" "${PCS_STEP_MATMUL_SOURCE}"
        DEPENDS "${PCS_STEP_SOURCE}" tools/pcs_matmul_control.py
        VERBATIM)
    foreach(step_target IN ITEMS punct-ab-step punct-ab-step-matmul)
        if(step_target STREQUAL "punct-ab-step")
            set(step_source "${PCS_STEP_SOURCE}")
        else()
            set(step_source "${PCS_STEP_MATMUL_SOURCE}")
        endif()
        add_executable(${step_target} EXCLUDE_FROM_ALL tests/punct_ab.cpp "${step_source}")
        target_include_directories(${step_target} PRIVATE src tests)
        target_link_libraries(${step_target} PRIVATE crispembed)
        crispembed_apply_arch_flags(${step_target})
    endforeach()
    add_executable(crispembed-diff-pcs EXCLUDE_FROM_ALL tests/pcs_step_diff.cpp)
    target_include_directories(crispembed-diff-pcs PRIVATE src)
endif()

# Live (needs a GGUF): dump the token ids the shipping runtime produces, for
# ANY tokenizer family. SentencePiece/BPE parity cannot be checked from a
# vocab file the way WordPiece can — merges, charsmap and pre-tokenizer
# selection live in the GGUF. Driven by tests/embed_tokenizer_parity.py.
add_executable(dump-token-ids tests/dump_token_ids.cpp)
target_include_directories(dump-token-ids PRIVATE src)
target_link_libraries(dump-token-ids PRIVATE crispembed)

# Hermetic: core/imatrix_alias.h — the F7 naming contract between the
# runtime's pre-merged QKV tensor and the quantizer's imatrix alias lookup.
add_executable(test-imatrix-alias tests/test_imatrix_alias.cpp)
target_include_directories(test-imatrix-alias PRIVATE src)

# Hermetic: core/no_repeat_ngram.h — the shared greedy no-repeat-ngram guard
# (deepseek-ocr2 contract ngram=20; qwen2vl/internvl2 ngram=3).
add_executable(test-no-repeat-ngram tests/test_no_repeat_ngram.cpp)
target_include_directories(test-no-repeat-ngram PRIVATE src)
# Context clamp and repetition stop shared by the VLM decode loops (no weights).
add_executable(test-generation-bounds tests/test_generation_bounds.cpp)
target_include_directories(test-generation-bounds PRIVATE src)

# core/sched_fit.h on the CPU backend: an impossible compute buffer is
# reported and fails to allocate with false instead of crashing.
add_executable(test-sched-fit tests/test_sched_fit.cpp)
target_include_directories(test-sched-fit PRIVATE src)
target_link_libraries(test-sched-fit PRIVATE ggml ggml-cpu)

# Hermetic: core/env_gate.h — the shared value-parsed boolean env gate that
# every CRISPEMBED_*_BENCH instrument routes through. Guards against the
# presence-based inversion where `FOO=0` ENABLED the gate.
add_executable(test-env-gate tests/test_env_gate.cpp)
target_include_directories(test-env-gate PRIVATE src)
add_executable(test-ppocrv6-det-policy tests/test_ppocrv6_det_policy.cpp)
target_include_directories(test-ppocrv6-det-policy PRIVATE src)
# GPU device ranking against the devices this build registers (CPU-only: none).
add_executable(test-gpu-device-pref tests/test_gpu_device_pref.cpp)
target_include_directories(test-gpu-device-pref PRIVATE src)
target_link_libraries(test-gpu-device-pref PRIVATE ggml)
add_executable(test-env-gate-words tests/test_env_gate_words.cpp)
target_include_directories(test-env-gate-words PRIVATE src)

# Metadata-only, no model allocation or inference admission. Consumes a hosted
# schema derived from the immutable original LightOn4B checkpoint header.
add_executable(test-lighton4b-text-owner tests/test_lighton4b_text_owner.cpp)
target_include_directories(test-lighton4b-text-owner PRIVATE src)
target_link_libraries(test-lighton4b-text-owner PRIVATE crispembed-qwen35-delta crispembed-core)

# Hermetic: core/low_memory.h — automatic skip of optional F32 weight copies
# (MiniCPM-OCR, Unlimited-OCR-2) when available memory is short.
add_executable(test-low-memory tests/test_low_memory.cpp)
target_include_directories(test-low-memory PRIVATE src)

add_executable(test-litemla-attn tests/test_litemla_attn.cpp)
target_link_libraries(test-litemla-attn PRIVATE crispembed)

add_executable(test-core-cpu-ops tests/test_core_cpu_ops.cpp)
target_link_libraries(test-core-cpu-ops PRIVATE crispembed)

add_executable(test-core-vlm-attention tests/test_core_vlm_attention.cpp)
target_link_libraries(test-core-vlm-attention PRIVATE crispembed)

add_executable(test-lfm2-shortconv tests/test_lfm2_shortconv.cpp)
target_link_libraries(test-lfm2-shortconv PRIVATE crispembed)

# Experimental Qwen3.5 recurrence boundary, independently testable before the
# full OCR engine is wired. No production C ABI or registry exposure yet.
add_library(crispembed-qwen35-delta STATIC src/lighton4b_physical_gdn_source_ops.cpp src/lighton4b_physical_q6_tiled.cpp src/qwen35_delta.cpp src/qwen35_linear.cpp src/qwen35_attention.cpp src/qwen35_decoder.cpp src/qwen35_vision.cpp src/lighton4b_vision_owner.cpp src/qwen35_norm.cpp src/qwen35_profile.cpp src/qwen35_positions.cpp src/qwen35_image.cpp src/lighton4b_pillow_resize.cpp src/lighton4b_physical_f16_vision.cpp src/qwen35_tokenizer.cpp src/qwen35_ocr.cpp)
target_sources(crispembed-qwen35-delta PRIVATE src/lighton4b_vision_bf16.cpp)
target_sources(crispembed-qwen35-delta PRIVATE src/lighton4b_physical_f16_attention.cpp)
# Opt-in CRISPEMBED_QWEN35_OCR_GRAPH_DECODER: qwen35_ocr.cpp binds the graph decoder.
target_sources(crispembed-qwen35-delta PRIVATE src/qwen35_graph_kv_decoder.cpp)
# Opt-in CRISPEMBED_QWEN35_OCR_GPU: standard-ggml-op vision/decoder graphs (GPU-capable).
target_sources(crispembed-qwen35-delta PRIVATE src/qwen35_ocr_gpu.cpp)
# Private ABI is deliberately closed to the exact hosted CPU profile first.
# Other builds retain the old path and reject an explicitly enabled experiment.
find_program(_lighton4b_f16_git git)
set(_lighton4b_f16_ggml_commit "")
if(_lighton4b_f16_git)
    execute_process(COMMAND ${_lighton4b_f16_git} -C ${CMAKE_CURRENT_SOURCE_DIR}/ggml rev-parse HEAD
        OUTPUT_VARIABLE _lighton4b_f16_ggml_commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(_lighton4b_f16_ggml_commit STREQUAL "3a27b6c665b191cb230be367db5c52d81dd3e2ac" AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^([Xx]86_64|[Aa][Mm][Dd]64)$"
   AND NOT CMAKE_CROSSCOMPILING AND NOT EMSCRIPTEN AND NOT CRISPEMBED_NATIVE
   AND GGML_LLAMAFILE AND GGML_AVX2 AND GGML_F16C AND GGML_FMA AND NOT GGML_OPENMP
   AND NOT GGML_NATIVE AND NOT GGML_AVX512 AND NOT GGML_BLAS AND NOT GGML_BACKEND_DL)
    target_compile_definitions(crispembed-qwen35-delta PRIVATE CRISPEMBED_LIGHTON4B_F16_SGEMM_ABI=1)
    target_include_directories(crispembed-qwen35-delta PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/src ${CMAKE_CURRENT_SOURCE_DIR}/ggml/src/ggml-cpu)
endif()

target_include_directories(crispembed-qwen35-delta PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
# qwen35_linear.cpp uses std::thread; older manylinux glibc needs explicit pthread linkage.
target_link_libraries(crispembed-qwen35-delta PUBLIC ggml ggml-base ggml-cpu crispembed-core Threads::Threads)
add_executable(test-qwen35-public tests/test_qwen35_public.cpp)
target_link_libraries(test-qwen35-public PRIVATE crispembed crispembed-core)
add_executable(test-qwen35-context tests/test_qwen35_context.cpp tests/qwen35_context_header.c)
target_link_libraries(test-qwen35-context PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-xiaomi0-run tests/xiaomi0_native_run.cpp)
target_link_libraries(test-xiaomi0-run PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-xiaomi0-frontend tests/test_xiaomi0_frontend.cpp)
target_link_libraries(test-xiaomi0-frontend PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-xiaomi0-public tests/test_xiaomi0_public.cpp)
target_link_libraries(test-xiaomi0-public PRIVATE crispembed crispembed-core)
add_executable(test-qwen35-quant tests/test_qwen35_quant.cpp)
target_link_libraries(test-qwen35-quant PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-qwen35-materialize tests/test_qwen35_materialize.cpp)
target_link_libraries(test-qwen35-materialize PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-qwen35-weight-cache tests/test_qwen35_weight_cache.cpp)
target_link_libraries(test-qwen35-weight-cache PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-ovisocr2-cache-bench tests/test_ovisocr2_cache_bench.cpp)
target_link_libraries(test-ovisocr2-cache-bench PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-qwen35-profile tests/test_qwen35_profile.cpp)
target_link_libraries(test-qwen35-profile PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-qwen35-imatrix tests/test_qwen35_imatrix.cpp)
target_link_libraries(test-qwen35-imatrix PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-qwen35-delta tests/test_qwen35_delta.cpp)
target_link_libraries(test-qwen35-delta PRIVATE crispembed-qwen35-delta)
add_executable(test-qwen35-linear tests/test_qwen35_linear.cpp)
target_link_libraries(test-qwen35-linear PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-qwen35-gdn-heads tests/test_qwen35_gdn_heads.cpp)
target_link_libraries(test-qwen35-gdn-heads PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lfm2-tiling tests/test_lfm2_tiling.cpp)
target_link_libraries(test-lfm2-tiling PRIVATE crispembed)

add_executable(test-pil-resize tests/test_pil_resize.cpp)
target_link_libraries(test-pil-resize PRIVATE crispembed)

add_executable(test-msac-tiling tests/test_msac_tiling.cpp)
target_link_libraries(test-msac-tiling PRIVATE crispembed)

add_executable(test-provenance-marking tests/test_provenance_marking.cpp)
target_include_directories(test-provenance-marking PRIVATE src)

add_executable(test-temp-file tests/test_temp_file.cpp)
target_include_directories(test-temp-file PRIVATE src)

add_executable(test-render-provenance tests/test_render_provenance.cpp)
target_link_libraries(test-render-provenance PRIVATE crispembed)
target_compile_definitions(test-render-provenance PRIVATE CRISPEMBED_VERSION_STR="${CRISPEMBED_VERSION_RAW}")

add_executable(test-image-provenance tests/test_image_provenance.cpp)
target_link_libraries(test-image-provenance PRIVATE crispembed-core)
crispembed_enable_c2pa(test-image-provenance)

add_executable(test-gguf-loader-mmap tests/test_gguf_loader_mmap.cpp)
target_link_libraries(test-gguf-loader-mmap PRIVATE crispembed)

add_executable(test-ocr-pipeline tests/test_ocr_pipeline.cpp)
target_link_libraries(test-ocr-pipeline PRIVATE crispembed)

add_executable(test-ocr-pipeline-pool tests/test_ocr_pipeline_pool.cpp)
target_link_libraries(test-ocr-pipeline-pool PRIVATE crispembed)

add_executable(test-qwen2vl tests/test_qwen2vl.cpp)
target_link_libraries(test-qwen2vl PRIVATE crispembed)

add_executable(test-mineru-doc tests/test_mineru_doc.cpp)
target_link_libraries(test-mineru-doc PRIVATE crispembed)
target_include_directories(test-mineru-doc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_executable(test-pagecleave tests/test_pagecleave.cpp)
target_link_libraries(test-pagecleave PRIVATE crispembed)
target_include_directories(test-pagecleave PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_executable(test-otsl-table tests/test_otsl_table.cpp)
target_link_libraries(test-otsl-table PRIVATE crispembed)
target_include_directories(test-otsl-table PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_executable(test-mineru-layout tests/test_mineru_layout.cpp)
target_include_directories(test-mineru-layout PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_executable(test-mineru25-run tests/mineru25_run.cpp)
target_link_libraries(test-mineru25-run PRIVATE crispembed)
target_include_directories(test-mineru25-run PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
add_executable(test-mineru25-diff tests/mineru25_diff.cpp)
target_link_libraries(test-mineru25-diff PRIVATE crispembed)
add_executable(test-mineru25-preprocess tests/mineru25_preprocess.cpp)
target_link_libraries(test-mineru25-preprocess PRIVATE crispembed)
target_include_directories(test-mineru25-preprocess PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
add_executable(test-mineru25-decode-graph tests/test_mineru25_decode_graph.cpp)
target_link_libraries(test-mineru25-decode-graph PRIVATE crispembed)
add_executable(test-nemotron-parse-geometry tests/nemotron_parse_geometry.cpp)
target_include_directories(test-nemotron-parse-geometry PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(test-mineru25-profile tests/test_mineru25_profile.cpp)
target_include_directories(test-mineru25-profile PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(test-oxr-profile tests/test_oxr_profile.cpp)
target_include_directories(test-oxr-profile PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_executable(test-oxr-graph tests/test_oxr_graph.cpp)
target_link_libraries(test-oxr-graph PRIVATE crispembed)
add_executable(test-oxr-api tests/test_oxr_api.cpp src/oxr_api.cpp)
target_include_directories(test-oxr-api PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_executable(test-oxr-run tests/oxr_run.cpp)
target_link_libraries(test-oxr-run PRIVATE crispembed)
target_include_directories(test-oxr-run PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
add_executable(test-oxr-dfine-unit tests/test_oxr_dfine_unit.cpp)
target_link_libraries(test-oxr-dfine-unit PRIVATE crispembed)
add_executable(test-oxr-dfine-diff tests/oxr_dfine_diff.cpp)
target_link_libraries(test-oxr-dfine-diff PRIVATE crispembed)
add_executable(test-oxr-stage-dump tests/oxr_stage_dump.cpp)
target_link_libraries(test-oxr-stage-dump PRIVATE crispembed)
target_include_directories(test-oxr-stage-dump PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
add_executable(test-oxr-logits-dump tests/oxr_logits_dump.cpp)
target_link_libraries(test-oxr-logits-dump PRIVATE crispembed)
target_include_directories(test-oxr-logits-dump PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
add_executable(test-oxr-batch tests/oxr_batch.cpp)
target_link_libraries(test-oxr-batch PRIVATE crispembed)
target_include_directories(test-oxr-batch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
add_executable(test-oxr-document tests/test_oxr_document.cpp)
target_link_libraries(test-oxr-document PRIVATE crispembed)
target_include_directories(test-oxr-document PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_executable(test-oxr-diff tests/oxr_diff.cpp)
target_link_libraries(test-oxr-diff PRIVATE crispembed)
target_include_directories(test-oxr-diff PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)

add_executable(test-qwen2vl-diff tests/test_qwen2vl_diff.cpp)
target_link_libraries(test-qwen2vl-diff PRIVATE crispembed)

# TeleOCR observers exist only in this validation translation unit. The normal
# static/shared libraries contain no observer setter or callback implementation.
add_executable(test-teleocr-diff tests/test_teleocr_diff.cpp src/qwen2vl_ocr.cpp)
target_compile_definitions(test-teleocr-diff PRIVATE CRISPEMBED_TELEOCR_TESTING=1)
crispembed_apply_arch_flags(test-teleocr-diff)
target_link_libraries(test-teleocr-diff PRIVATE crispembed)

# Kernel timing for the qwen2vl_ocr GPU shapes (matmul precision routes, FA).
add_executable(test-bench-qwen2vl-metal-ops tests/bench_qwen2vl_metal_ops.cpp)
target_link_libraries(test-bench-qwen2vl-metal-ops PRIVATE crispembed)

# Resident-context device A/B runner (completion IDs, text, per-run timing, RSS).
add_executable(test-teleocr-run tests/teleocr_run.cpp)
target_link_libraries(test-teleocr-run PRIVATE crispembed)

add_executable(test-teleocr-preprocess tests/test_teleocr_preprocess.cpp)
target_link_libraries(test-teleocr-preprocess PRIVATE crispembed)

add_executable(test-marker-document tests/test-marker-document.cpp)
target_link_libraries(test-marker-document PRIVATE crispembed)

add_executable(test-marker-artifact tests/test-marker-artifact.cpp)
target_link_libraries(test-marker-artifact PRIVATE crispembed)

add_library(marker-pdfium-fixture SHARED tests/marker_pdfium_fixture.cpp)
add_executable(test-marker-lifecycle tests/test-marker-lifecycle.cpp)
target_link_libraries(test-marker-lifecycle PRIVATE crispembed)
target_compile_definitions(test-marker-lifecycle PRIVATE MARKER_FIXTURE_LIBRARY="$<TARGET_FILE:marker-pdfium-fixture>")
add_dependencies(test-marker-lifecycle marker-pdfium-fixture)

add_executable(test-marker-api tests/test-marker-api.cpp)
target_link_libraries(test-marker-api PRIVATE crispembed)

add_executable(test-license-consent tests/test_license_consent.cpp)
target_link_libraries(test-license-consent PRIVATE crispembed)

# A failed compute-buffer allocation is a return value, not a NULL write
# (ggml_backend_sched_alloc_graph / ggml_gallocr_alloc_graph). Model-free.
add_executable(test-sched-alloc-failure tests/test_sched_alloc_failure.cpp)
target_include_directories(test-sched-alloc-failure PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                           ${CMAKE_CURRENT_SOURCE_DIR}/ggml/src)
target_link_libraries(test-sched-alloc-failure PRIVATE ggml ggml-base ggml-cpu)
# Linked against the ggml libraries directly: on Windows put the .exe in the
# directory the ggml DLLs are built into, so the loader always finds the
# current ones (a copy next to the .exe goes stale when only ggml rebuilds).
if(WIN32)
    get_target_property(_ggml_dll_dir ggml-base RUNTIME_OUTPUT_DIRECTORY)
    if(_ggml_dll_dir)
        set_target_properties(test-sched-alloc-failure PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${_ggml_dll_dir}")
    endif()
endif()

add_executable(test-license-load-gate tests/test_license_load_gate.cpp)
target_link_libraries(test-license-load-gate PRIVATE crispembed)

add_executable(test-marker-backend tests/test-marker-backend.cpp)
target_link_libraries(test-marker-backend PRIVATE crispembed)

add_executable(test-marker-save tests/test-marker-save.cpp)
target_include_directories(test-marker-save PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(test-teleocr-ffn tests/test_teleocr_ffn.cpp)
target_link_libraries(test-teleocr-ffn PRIVATE crispembed)

add_executable(test-paddleocr-vl-diff tests/test_paddleocr_vl_diff.cpp)
target_link_libraries(test-paddleocr-vl-diff PRIVATE crispembed)
# Original-module stage comparison and decoded-output runner (PaddleOCR-VL 1.x;
# see tools/paddleocr_vl_validate.py and .github/workflows/paddleocr-vl.yml).
add_executable(test-paddleocr-vl-stage-diff tests/paddleocr_vl_stage_diff.cpp)
target_link_libraries(test-paddleocr-vl-stage-diff PRIVATE crispembed)
add_executable(test-paddleocr-vl-run tests/paddleocr_vl_run.cpp)
target_link_libraries(test-paddleocr-vl-run PRIVATE crispembed)
target_include_directories(test-paddleocr-vl-run PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
# Model-free request result ownership and stale-output isolation.
if(NOT EMSCRIPTEN)
    foreach(check IN ITEMS paddle_sequence paddle_batch_live paddle_document paddle_rectify pp_doclayout_v4_forward pp_doclayout_v4_postprocess)
        string(REPLACE "_" "-" target "test-${check}")
        add_executable(${target} tests/test_${check}.cpp)
        target_link_libraries(${target} PRIVATE crispembed)
    endforeach()
    target_include_directories(test-paddle-batch-live PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
    add_executable(test-paddle-document-run tests/paddle_document_run.cpp)
    target_link_libraries(test-paddle-document-run PRIVATE crispembed)
    target_include_directories(test-paddle-document-run PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
endif()

add_executable(test-qwen2vl-owned-result tests/test_qwen2vl_owned_result.cpp)
target_include_directories(test-qwen2vl-owned-result PRIVATE src)

add_executable(test-qwen2vl-e2e tests/test_qwen2vl_e2e.cpp)
target_link_libraries(test-qwen2vl-e2e PRIVATE crispembed)

add_executable(test-internvl2-diff tests/test_internvl2_diff.cpp)
target_link_libraries(test-internvl2-diff PRIVATE crispembed)

add_executable(test-internvl2-fresh-compare tests/test_internvl2_fresh_compare.cpp)
target_link_libraries(test-internvl2-fresh-compare PRIVATE crispembed)

add_executable(test-internvl2-e2e tests/test_internvl2_e2e.cpp)
target_link_libraries(test-internvl2-e2e PRIVATE crispembed)

add_executable(test-internvl2-image tests/test_internvl2_image.cpp)
target_link_libraries(test-internvl2-image PRIVATE crispembed)

add_executable(test-glm-ocr-diff tests/test_glm_ocr_diff.cpp)
target_link_libraries(test-glm-ocr-diff PRIVATE crispembed)

add_executable(test-glm-ocr-e2e tests/test_glm_ocr_e2e.cpp)
target_link_libraries(test-glm-ocr-e2e PRIVATE crispembed)

add_executable(test-glm-ocr-image tests/test_glm_ocr_image.cpp)
target_link_libraries(test-glm-ocr-image PRIVATE crispembed)

add_executable(test-got-ocr-diff tests/test_got_ocr_diff.cpp)
target_link_libraries(test-got-ocr-diff PRIVATE crispembed)

# Live (needs a GGUF): dump clip_text/SigLIP token ids for the HF parity
# harness. clip_text is a standalone engine, so the generic dump-token-ids
# driver cannot load its GGUFs.
add_executable(clip-text-dump-ids tests/clip_text_dump_ids.cpp)
target_include_directories(clip-text-dump-ids PRIVATE src)
target_link_libraries(clip-text-dump-ids PRIVATE crispembed)

add_executable(test-clip-text-diff tests/test_clip_text_diff.cpp)
target_link_libraries(test-clip-text-diff PRIVATE crispembed)

add_executable(test-tesseract-rtl-order tests/test_tesseract_rtl_order.cpp)
target_include_directories(test-tesseract-rtl-order PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_executable(test-tesseract-rtl-order-scores EXCLUDE_FROM_ALL tests/test_tesseract_rtl_order_scores.cpp)
target_include_directories(test-tesseract-rtl-order-scores PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-tesseract-rtl-order-scores PRIVATE crispembed)

add_executable(test-tesseract-lstm-diff tests/test_tesseract_lstm_diff.cpp)
target_include_directories(test-tesseract-lstm-diff PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-tesseract-lstm-diff PRIVATE crispembed)

add_executable(test-ocr-identical-crops tests/test_ocr_identical_crops.cpp)
target_include_directories(test-ocr-identical-crops PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-ocr-identical-crops PRIVATE crispembed)

add_executable(test-morph-fast tests/test_morph_fast.cpp)
target_link_libraries(test-morph-fast PRIVATE crispembed)

add_executable(test-cc-detect tests/test_cc_detect.cpp)
target_include_directories(test-cc-detect PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-cc-detect PRIVATE crispembed)

add_executable(test-classical-preproc tests/test_classical_preproc.cpp)
target_include_directories(test-classical-preproc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-classical-preproc PRIVATE crispembed)

add_executable(test-ocr-render tests/test_ocr_render.cpp)
target_link_libraries(test-ocr-render PRIVATE crispembed)

add_executable(test-dewarp tests/test_dewarp.cpp)
target_include_directories(test-dewarp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-dewarp PRIVATE crispembed)

add_executable(test-tps-warp tests/test_tps_warp.cpp)
target_link_libraries(test-tps-warp PRIVATE crispembed)

add_executable(test-bert-ner-diff tests/test_bert_ner_diff.cpp)
target_link_libraries(test-bert-ner-diff PRIVATE crispembed)

add_executable(test-modernbert-diff tests/test_modernbert_diff.cpp)
target_link_libraries(test-modernbert-diff PRIVATE crispembed)

add_executable(test-tps-locnet tests/test_tps_locnet.cpp)
target_link_libraries(test-tps-locnet PRIVATE crispembed)

add_executable(test-tps-parity tests/test_tps_parity.cpp)
target_link_libraries(test-tps-parity PRIVATE crispembed)

add_executable(test-text-sr tests/test_text_sr.cpp)
target_link_libraries(test-text-sr PRIVATE crispembed)

add_executable(test-tbsrn-diff tests/test_tbsrn_diff.cpp)
target_link_libraries(test-tbsrn-diff PRIVATE crispembed)

add_executable(test-safmn-diff tests/test_safmn_diff.cpp)
target_link_libraries(test-safmn-diff PRIVATE crispembed)

add_executable(test-esrgan-diff tests/test_esrgan_diff.cpp)
target_link_libraries(test-esrgan-diff PRIVATE crispembed)

add_executable(test-instructir-diff tests/test_instructir_diff.cpp)
target_link_libraries(test-instructir-diff PRIVATE crispembed)

add_executable(test-scunet-diff tests/test_scunet_diff.cpp)
target_link_libraries(test-scunet-diff PRIVATE crispembed)

add_executable(test-pan-diff tests/test_pan_diff.cpp)
target_link_libraries(test-pan-diff PRIVATE crispembed)

# SAM 2.1 (image mode). crispembed-sam2 is the engine alone: what applications that only segment
# link (static, or shared with CRISPEMBED_SAM2_SHARED), and what its parity test needs.
add_library(crispembed-sam2 STATIC src/sam2.cpp src/sam2_capi.cpp)
target_include_directories(crispembed-sam2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/ggml/include)
crispembed_apply_arch_flags(crispembed-sam2)
target_link_libraries(crispembed-sam2 PUBLIC crispembed-core ggml ggml-base ggml-cpu)
option(CRISPEMBED_SAM2_SHARED "Also build libcrispembed-sam2 as a shared library" OFF)
if(CRISPEMBED_SAM2_SHARED)
    add_library(crispembed-sam2-shared SHARED src/sam2.cpp src/sam2_capi.cpp)
    set_target_properties(crispembed-sam2-shared PROPERTIES OUTPUT_NAME crispembed-sam2 POSITION_INDEPENDENT_CODE ON)
    target_include_directories(crispembed-sam2-shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/ggml/include)
    target_compile_definitions(crispembed-sam2-shared PRIVATE CRISPEMBED_BUILD)
    crispembed_apply_arch_flags(crispembed-sam2-shared)
    target_link_libraries(crispembed-sam2-shared PRIVATE crispembed-core ggml ggml-base ggml-cpu)
endif()
add_executable(test-sam2-diff tests/test_sam2_diff.cpp)
target_link_libraries(test-sam2-diff PRIVATE crispembed-sam2)

# Persistent native CPU/CUDA/Metal graph utilities. The test variant alone
# retains intermediate activations and callback symbols.
set(CRISPEMBED_INPAINT_GRAPH_SOURCES src/inpaint_graph.cpp src/inpaint_graph_spectral.cpp)
add_library(crispembed-inpaint-graph STATIC EXCLUDE_FROM_ALL ${CRISPEMBED_INPAINT_GRAPH_SOURCES})
target_include_directories(crispembed-inpaint-graph PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
crispembed_apply_arch_flags(crispembed-inpaint-graph)
target_link_libraries(crispembed-inpaint-graph PUBLIC crispembed-inpaint-weights crispembed-core ggml ggml-base ggml-cpu)
add_library(crispembed-inpaint-graph-test STATIC EXCLUDE_FROM_ALL ${CRISPEMBED_INPAINT_GRAPH_SOURCES})
target_include_directories(crispembed-inpaint-graph-test PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(crispembed-inpaint-graph-test PUBLIC CRISPEMBED_INPAINT_GRAPH_TESTING)
crispembed_apply_arch_flags(crispembed-inpaint-graph-test)
target_link_libraries(crispembed-inpaint-graph-test PUBLIC crispembed-inpaint-weights crispembed-core ggml ggml-base ggml-cpu)

# Fixed-256/512 MI-GAN graphs. The opt-in CLI links the ordinary archive;
# reference observers remain confined to the separate validation archive.
# Shared inpaint-v1 precision-variant loader (gated; F32 files bypass it).
add_library(crispembed-inpaint-weights STATIC EXCLUDE_FROM_ALL src/inpaint_weights.cpp)
target_include_directories(crispembed-inpaint-weights PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
crispembed_apply_arch_flags(crispembed-inpaint-weights)
target_link_libraries(crispembed-inpaint-weights PUBLIC crispembed-core ggml ggml-base ggml-cpu)
add_library(crispembed-migan STATIC EXCLUDE_FROM_ALL src/migan.cpp)
target_include_directories(crispembed-migan PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
crispembed_apply_arch_flags(crispembed-migan)
target_link_libraries(crispembed-migan PUBLIC crispembed-inpaint-weights crispembed-inpaint-graph)

# Issue 71: native-resolution tiling around the unchanged MI-GAN graph.
# This internal CLI library adds no shared-library ABI or model registry alias.
add_library(crispembed-inpaint STATIC EXCLUDE_FROM_ALL src/inpaint.cpp)
target_include_directories(crispembed-inpaint PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
crispembed_apply_arch_flags(crispembed-inpaint)
target_link_libraries(crispembed-inpaint PUBLIC crispembed-migan)
target_link_libraries(crispembed-cli PRIVATE crispembed-inpaint)

# Temporal consistency for --inpaint-stream (engine-agnostic, no model code).
add_library(crispembed-inpaint-temporal STATIC EXCLUDE_FROM_ALL src/inpaint_temporal.cpp)
target_include_directories(crispembed-inpaint-temporal PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
crispembed_apply_arch_flags(crispembed-inpaint-temporal)
target_link_libraries(crispembed-cli PRIVATE crispembed-inpaint-temporal)
add_executable(test-inpaint-temporal EXCLUDE_FROM_ALL tests/test_inpaint_temporal.cpp)
target_link_libraries(test-inpaint-temporal PRIVATE crispembed-inpaint-temporal)

# Model-free contracts use the real tile/composition/hash implementation.
add_executable(test-inpaint EXCLUDE_FROM_ALL tests/test_inpaint.cpp)
target_link_libraries(test-inpaint PRIVATE crispembed-inpaint)

# Exercise the actual CLI parser/image/batch/output code with test-only model
# and detector implementations. This driver is never installed or distributed.
add_executable(test-inpaint-cli-driver EXCLUDE_FROM_ALL
    tests/inpaint_cli_driver.cpp examples/cli/inpaint_cli.cpp)
target_include_directories(test-inpaint-cli-driver PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/examples/cli)
target_link_libraries(test-inpaint-cli-driver PRIVATE crispembed-core crispembed-inpaint-temporal)

# Observer code is compiled solely into this separate validation archive.
add_library(crispembed-migan-test STATIC EXCLUDE_FROM_ALL src/migan.cpp)
target_include_directories(crispembed-migan-test PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(crispembed-migan-test PRIVATE CRISPEMBED_MIGAN_TESTING)
crispembed_apply_arch_flags(crispembed-migan-test)
target_link_libraries(crispembed-migan-test PUBLIC crispembed-inpaint-weights crispembed-inpaint-graph-test)
add_executable(test-migan-graph EXCLUDE_FROM_ALL tests/test_migan_graph.cpp)
target_link_libraries(test-migan-graph PRIVATE crispembed-migan-test)
add_executable(test-migan-diff EXCLUDE_FROM_ALL tests/test_migan_diff.cpp)
target_link_libraries(test-migan-diff PRIVATE crispembed-migan-test)
# Device/precision A/B against the reviewed CPU/F32 graph (docs/migan-metal.md):
# per-stage GPU/quantized vs CPU/F32 comparison and 1080p tile throughput.
add_executable(test-migan-gpu-ab EXCLUDE_FROM_ALL tests/test_migan_gpu_ab.cpp src/inpaint.cpp)
target_link_libraries(test-migan-gpu-ab PRIVATE crispembed-migan-test)
add_executable(test-migan512-diff EXCLUDE_FROM_ALL tests/test_migan512_diff.cpp)
target_link_libraries(test-migan512-diff PRIVATE crispembed-migan-test)

# Issue71 latent inpainters share the existing CPU/GGUF/image infrastructure.
# Their observers are compiled only into the separate acceptance archive.
set(CRISPEMBED_LATENT_INPAINT_SOURCES
    src/latent_inpaint.cpp src/latent_inpaint_ops.cpp
    src/latent_inpaint_vae.cpp src/latent_inpaint_unet.cpp
    src/latent_inpaint_graph.cpp src/latent_inpaint_graph_unet.cpp)
add_library(crispembed-latent-inpaint STATIC EXCLUDE_FROM_ALL ${CRISPEMBED_LATENT_INPAINT_SOURCES})
target_include_directories(crispembed-latent-inpaint PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
crispembed_apply_arch_flags(crispembed-latent-inpaint)
target_link_libraries(crispembed-latent-inpaint PUBLIC crispembed-inpaint-graph crispembed-inpaint crispembed-core ggml ggml-base ggml-cpu)
target_link_libraries(crispembed-cli PRIVATE crispembed-latent-inpaint)

add_library(crispembed-latent-inpaint-test STATIC EXCLUDE_FROM_ALL ${CRISPEMBED_LATENT_INPAINT_SOURCES})
target_include_directories(crispembed-latent-inpaint-test PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(crispembed-latent-inpaint-test PUBLIC CRISPEMBED_LATENT_INPAINT_TESTING)
crispembed_apply_arch_flags(crispembed-latent-inpaint-test)
target_link_libraries(crispembed-latent-inpaint-test PUBLIC crispembed-inpaint-graph-test crispembed-inpaint crispembed-core ggml ggml-base ggml-cpu)
add_executable(test-latent-inpaint EXCLUDE_FROM_ALL tests/test_latent_inpaint.cpp)
target_link_libraries(test-latent-inpaint PRIVATE crispembed-latent-inpaint-test)
add_executable(test-latent-inpaint-attention EXCLUDE_FROM_ALL tests/test_latent_inpaint_attention.cpp)
target_link_libraries(test-latent-inpaint-attention PRIVATE crispembed-latent-inpaint)
add_executable(test-latent-inpaint-pipeline EXCLUDE_FROM_ALL tests/test_latent_inpaint_pipeline.cpp)
target_link_libraries(test-latent-inpaint-pipeline PRIVATE crispembed-latent-inpaint)
add_executable(test-latent-inpaint-ops EXCLUDE_FROM_ALL tests/test_latent_inpaint_ops.cpp)
target_link_libraries(test-latent-inpaint-ops PRIVATE crispembed-latent-inpaint)
add_executable(test-latent-inpaint-graph-unet EXCLUDE_FROM_ALL tests/test_latent_inpaint_graph_unet.cpp)
target_link_libraries(test-latent-inpaint-graph-unet PRIVATE crispembed-latent-inpaint)
add_executable(test-inpaint-graph EXCLUDE_FROM_ALL tests/test_inpaint_graph.cpp)
target_link_libraries(test-inpaint-graph PRIVATE crispembed-inpaint-graph)
add_executable(test-inpaint-graph-spectral EXCLUDE_FROM_ALL tests/test_inpaint_graph_spectral.cpp)
target_link_libraries(test-inpaint-graph-spectral PRIVATE crispembed-inpaint-graph crispembed-latent-inpaint)

# Timed full image API calls without reference observers or test archives.
add_executable(test-inpaint-benchmark EXCLUDE_FROM_ALL tests/test_inpaint_benchmark.cpp)
target_link_libraries(test-inpaint-benchmark PRIVATE crispembed-latent-inpaint crispembed-inpaint)

# Model hashing keeps the scalar implementation as an independently runnable
# fallback. Match the loaders' architecture policy in both control binaries.
add_executable(test-inpaint-sha256-accel EXCLUDE_FROM_ALL tests/test_inpaint_sha256_accel.cpp)
target_include_directories(test-inpaint-sha256-accel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
crispembed_apply_arch_flags(test-inpaint-sha256-accel)
add_executable(test-inpaint-sha256-fallback EXCLUDE_FROM_ALL tests/test_inpaint_sha256_accel.cpp)
target_include_directories(test-inpaint-sha256-fallback PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(test-inpaint-sha256-fallback PRIVATE CRISPEMBED_SHA256_DISABLE_INTRINSICS=1)
crispembed_apply_arch_flags(test-inpaint-sha256-fallback)

add_executable(test-restormer-diff tests/test_restormer_diff.cpp)
target_link_libraries(test-restormer-diff PRIVATE crispembed)

add_executable(test-nafnet-diff tests/test_nafnet_diff.cpp)
target_link_libraries(test-nafnet-diff PRIVATE crispembed)

add_executable(test-vit-embed-diff tests/test_vit_embed_diff.cpp)
target_link_libraries(test-vit-embed-diff PRIVATE crispembed)

add_executable(test-bidirlm-vision-diff tests/test_bidirlm_vision_diff.cpp)
target_link_libraries(test-bidirlm-vision-diff PRIVATE crispembed)

add_executable(test-punct-diff tests/test_punct_diff.cpp)
target_link_libraries(test-punct-diff PRIVATE crispembed)

add_executable(test-face-diff tests/test_face_diff.cpp)
target_link_libraries(test-face-diff PRIVATE crispembed)

add_executable(test-decoder-embed-diff tests/test_decoder_embed_diff.cpp)
target_link_libraries(test-decoder-embed-diff PRIVATE crispembed)

add_executable(test-pdf-info tests/test_pdf_info.cpp)
target_link_libraries(test-pdf-info PRIVATE crispembed)

add_executable(test-table-parse tests/test_table_parse.cpp)
target_link_libraries(test-table-parse PRIVATE crispembed)

add_executable(test-swinir-diff tests/test_swinir_diff.cpp)
target_link_libraries(test-swinir-diff PRIVATE crispembed)

add_executable(test-dat-diff tests/test_dat_diff.cpp)
target_link_libraries(test-dat-diff PRIVATE crispembed)

add_executable(test-granite-vision-diff tests/test_granite_vision_diff.cpp)
target_link_libraries(test-granite-vision-diff PRIVATE crispembed)
add_executable(test-granite-anyres tests/test_granite_anyres.cpp)
target_link_libraries(test-granite-anyres PRIVATE crispembed)

add_executable(test-smoldocling-smoke tests/test_smoldocling_smoke.cpp)
target_link_libraries(test-smoldocling-smoke PRIVATE crispembed)

add_executable(test-smoldocling-diff tests/test_smoldocling_diff.cpp)
target_link_libraries(test-smoldocling-diff PRIVATE crispembed)

add_executable(test-confidence tests/test_confidence.cpp)
target_link_libraries(test-confidence PRIVATE crispembed)

add_executable(test-tesseract-dawg tests/test_tesseract_dawg.cpp)
target_link_libraries(test-tesseract-dawg PRIVATE crispembed)

add_executable(test-tesseract-dawg-runtime tests/test_tesseract_dawg_runtime.cpp)
target_include_directories(test-tesseract-dawg-runtime PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test-tesseract-dawg-runtime PRIVATE crispembed)

add_executable(test-tesseract-recorder tests/test_tesseract_recoder.cpp)
target_include_directories(test-tesseract-recorder PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test-tesseract-recorder PRIVATE crispembed)

add_executable(test-tesseract-dawg-score tests/test_tesseract_dawg_score.cpp)
target_include_directories(test-tesseract-dawg-score PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test-tesseract-dawg-score PRIVATE crispembed)

add_executable(test-ppocrv6-rec tests/test_ppocrv6_rec.cpp)
target_link_libraries(test-ppocrv6-rec PRIVATE crispembed)

# Explicit test-only qualification observers; absent from normal builds/install.
option(CRISPEMBED_BUILD_PPOCRV6_QUALIFICATION "Build PP-OCRv6 qualification observers" OFF)
if(CRISPEMBED_BUILD_PPOCRV6_QUALIFICATION)
    add_executable(test-ppocrv6-ctc-probability EXCLUDE_FROM_ALL tests/test_ppocrv6_ctc_probability.cpp)
    target_include_directories(test-ppocrv6-ctc-probability PRIVATE src)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(PPOCRV6_QUAL_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/ppocrv6_qual_observed.cpp")
    add_custom_command(OUTPUT "${PPOCRV6_QUAL_SOURCE}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/ci-heavy/ppocrv6_capture_overlay.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/ppocrv6_ocr.cpp" "${PPOCRV6_QUAL_SOURCE}"
        DEPENDS src/ppocrv6_ocr.cpp tools/ci-heavy/ppocrv6_capture_overlay.py
        VERBATIM)
    add_executable(ppocrv6-qualification EXCLUDE_FROM_ALL tests/ppocrv6_qualification.cpp)
    target_include_directories(ppocrv6-qualification PRIVATE src "${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples")
    target_link_libraries(ppocrv6-qualification PRIVATE crispembed)
    add_executable(ppocrv6-qualification-observed EXCLUDE_FROM_ALL
        tests/ppocrv6_qualification.cpp "${PPOCRV6_QUAL_SOURCE}")
    target_include_directories(ppocrv6-qualification-observed PRIVATE src "${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples")
    target_link_libraries(ppocrv6-qualification-observed PRIVATE crispembed)
    crispembed_apply_arch_flags(ppocrv6-qualification-observed)
    set(PPOCRV6_CONF_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/ppocrv6_conf_observed.cpp")
    add_custom_command(OUTPUT "${PPOCRV6_CONF_SOURCE}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/ci-heavy/ppocrv6_confidence_overlay.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/ppocrv6_ocr.cpp" "${PPOCRV6_CONF_SOURCE}"
        DEPENDS src/ppocrv6_ocr.cpp tools/ci-heavy/ppocrv6_confidence_overlay.py
        VERBATIM)
    add_executable(ppocrv6-confidence-qualification EXCLUDE_FROM_ALL tests/ppocrv6_confidence_qualification.cpp)
    target_include_directories(ppocrv6-confidence-qualification PRIVATE src "${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples")
    target_link_libraries(ppocrv6-confidence-qualification PRIVATE crispembed)
    add_executable(ppocrv6-confidence-observed EXCLUDE_FROM_ALL
        tests/ppocrv6_confidence_qualification.cpp "${PPOCRV6_CONF_SOURCE}")
    target_include_directories(ppocrv6-confidence-observed PRIVATE src "${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples")
    target_link_libraries(ppocrv6-confidence-observed PRIVATE crispembed)
    crispembed_apply_arch_flags(ppocrv6-confidence-observed)
endif()

add_executable(test-ppocrv6-dbnet tests/test_ppocrv6_dbnet.cpp)
target_include_directories(test-ppocrv6-dbnet PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-ppocrv6-dbnet PRIVATE crispembed)

add_executable(test-ppocrv6-direct tests/test_ppocrv6_direct.cpp)
target_include_directories(test-ppocrv6-direct PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-ppocrv6-direct PRIVATE crispembed)

add_executable(test-pplcnet-orientation tests/test_pplcnet_orientation.cpp)
target_include_directories(test-pplcnet-orientation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ggml/examples)
target_link_libraries(test-pplcnet-orientation PRIVATE crispembed)

add_executable(test-pplcnet-orientation-diff tests/test_pplcnet_orientation_diff.cpp)
target_link_libraries(test-pplcnet-orientation-diff PRIVATE crispembed)

add_executable(test-backend-smoke tests/test_backend_smoke.cpp)
target_link_libraries(test-backend-smoke PRIVATE crispembed)

endif() # NOT iOS

# ---------------------------------------------------------------------------
# WASM target — math OCR for browser use (Emscripten only).
# Built via: ./build-wasm.sh (which sets CRISPEMBED_WASM=ON)
# Output: crispembed_ocr.js + crispembed_ocr.wasm
# ---------------------------------------------------------------------------
option(CRISPEMBED_WASM "Build WASM math OCR target (Emscripten)" OFF)
if(CRISPEMBED_WASM AND EMSCRIPTEN)
    add_executable(crispembed-wasm wasm/ocr_wrapper.c)
    target_include_directories(crispembed-wasm PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/ggml/include
    )
    target_link_libraries(crispembed-wasm PRIVATE crispembed)
    set_target_properties(crispembed-wasm PROPERTIES
        OUTPUT_NAME  crispembed_ocr
        SUFFIX       ".js"
    )
    include(cmake/WasmMatmul.cmake)
    crispembed_wasm_matmul(crispembed-wasm)
endif()

# ---------------------------------------------------------------------------
# Shared library — the public, distributable face of CrispEmbed.
#
# Layout after `cmake --install build`:
#   <prefix>/lib/libcrispembed.so.${VERSION}     (real file)
#   <prefix>/lib/libcrispembed.so.0              (SONAME symlink)
#   <prefix>/lib/libcrispembed.so                (linker symlink)
#   <prefix>/lib/libggml*.so                     (ggml siblings, from ggml/)
#   <prefix>/include/crispembed.h                (PUBLIC_HEADER)
#   <prefix>/lib/cmake/crispembed/               (config + targets + version)
#   <prefix>/lib/pkgconfig/crispembed.pc
#
# RPATH is set to $ORIGIN (Linux) / @loader_path (macOS) so the .so finds its
# ggml siblings without LD_LIBRARY_PATH / DYLD_LIBRARY_PATH.
# ---------------------------------------------------------------------------
if(CRISPEMBED_BUILD_SHARED)
    add_library(crispembed-shared SHARED ${CRISPEMBED_SOURCES})

    # Use BUILD_INTERFACE/INSTALL_INTERFACE so the include path differs for
    # in-tree consumers (src/) vs find_package() consumers (<prefix>/include).
    target_include_directories(crispembed-shared PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/ggml/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/examples/cli>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_compile_definitions(crispembed-shared PRIVATE
        CRISPEMBED_BUILD
        CRISPEMBED_MARKER_BUILD_CONFIG="$<CONFIG>"
    )
    if(CRISPEMBED_HAS_CRISP_AUDIO)
        target_compile_definitions(crispembed-shared PRIVATE CRISPEMBED_HAS_CRISP_AUDIO)
    endif()
    crispembed_apply_arch_flags(crispembed-shared)
    # All ggml + crisp_audio + crispembed-core are STATIC libs baked into the
    # shared .so/.dylib. Mark them PRIVATE so they don't leak into the export
    # set — consumers of crispembed::crispembed (find_package) only see the
    # C ABI in crispembed.h, never these internal symbols.
    target_link_libraries(crispembed-shared PRIVATE
        crispembed-core ggml ggml-base ggml-cpu Threads::Threads ${CMAKE_DL_LIBS}
    )
    if(CRISPEMBED_HAS_CRISP_AUDIO)
        target_link_libraries(crispembed-shared PRIVATE crisp_audio)
    endif()
    if(CRISPEMBED_HAS_CRISP_PUNC)
        target_link_libraries(crispembed-shared PRIVATE crisp_punc)
    endif()
    if(CRISPEMBED_HAS_CRISP_LID)
        target_link_libraries(crispembed-shared PRIVATE crisp_lid)
    endif()
    if(CRISPEMBED_HAS_CRISP_TRUECASE)
        target_link_libraries(crispembed-shared PRIVATE crisp_truecase)
    endif()

    set_target_properties(crispembed-shared PROPERTIES
        OUTPUT_NAME   crispembed
        VERSION       ${PROJECT_VERSION}
        SOVERSION     ${CRISPEMBED_SOVERSION}
        PUBLIC_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/src/crispembed.h;${CMAKE_CURRENT_SOURCE_DIR}/src/greek_compact.h;${CMAKE_CURRENT_SOURCE_DIR}/src/paddle_batch.h;${CMAKE_CURRENT_SOURCE_DIR}/src/paddle_document_api.h;${CMAKE_CURRENT_SOURCE_DIR}/src/moedern_text_api.h;${CMAKE_CURRENT_SOURCE_DIR}/src/ocr_render.h"
        # Sibling-resolved RPATH so a release tarball is self-contained.
        # Build-tree RPATH preserved so dev iteration works without install.
        BUILD_WITH_INSTALL_RPATH FALSE
        INSTALL_RPATH_USE_LINK_PATH TRUE
    )
    if(APPLE)
        set_target_properties(crispembed-shared PROPERTIES
            INSTALL_RPATH "@loader_path")
    elseif(UNIX)
        set_target_properties(crispembed-shared PROPERTIES
            INSTALL_RPATH "$ORIGIN")
    endif()

    # ---------- install ---------------------------------------------------
    # We deliberately omit `EXPORT crispembed-targets` because the shared
    # lib's transitive (private) link to ggml-cpu — itself a SHARED library
    # — trips install(EXPORT)'s dependency-set check. Instead, the IMPORTED
    # target is hand-rolled in `cmake/crispembed-config.cmake.in` via
    # find_library(), which gives downstream `find_package(crispembed)` an
    # equivalent `crispembed::crispembed` target with no ggml leakage.
    install(TARGETS crispembed-shared
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}        # *.so / *.dylib
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}        # *.lib (Windows import lib)
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}        # *.dll (Windows)
        PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )

    # crispembed-config.cmake + crispembed-config-version.cmake
    set(CRISPEMBED_INCLUDE_INSTALL_DIR ${CMAKE_INSTALL_INCLUDEDIR})
    set(CRISPEMBED_LIB_INSTALL_DIR     ${CMAKE_INSTALL_LIBDIR})
    set(CRISPEMBED_BIN_INSTALL_DIR     ${CMAKE_INSTALL_BINDIR})
    set(CRISPEMBED_BUILD_COMMIT        "unknown")

    configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/crispembed-config.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/crispembed-config.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/crispembed
        PATH_VARS
            CRISPEMBED_INCLUDE_INSTALL_DIR
            CRISPEMBED_LIB_INSTALL_DIR
            CRISPEMBED_BIN_INSTALL_DIR
    )
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/crispembed-config-version.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
            ${CMAKE_CURRENT_BINARY_DIR}/crispembed-config.cmake
            ${CMAKE_CURRENT_BINARY_DIR}/crispembed-config-version.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/crispembed
    )

    # pkg-config for autotools / meson consumers.
    configure_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/crispembed.pc.in
        ${CMAKE_CURRENT_BINARY_DIR}/crispembed.pc
        @ONLY
    )
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/crispembed.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
    )
endif()

# Static CLI installations also redistribute the Apache-derived integrations.
install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/LICENSE
    ${CMAKE_CURRENT_SOURCE_DIR}/NOTICE.teleocr
    ${CMAKE_CURRENT_SOURCE_DIR}/NOTICE.pp-doclayout-v4
    ${CMAKE_CURRENT_SOURCE_DIR}/NOTICE.marker
    ${CMAKE_CURRENT_SOURCE_DIR}/NOTICE.sheenbidi
    ${CMAKE_CURRENT_SOURCE_DIR}/NOTICE.kraken-line-image
    ${CMAKE_CURRENT_SOURCE_DIR}/NOTICE.eynollah
    ${CMAKE_CURRENT_SOURCE_DIR}/licenses/oxr-LICENSE
    ${CMAKE_CURRENT_SOURCE_DIR}/licenses/oxr-NOTICE
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/crispembed
    COMPONENT licenses
)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/vendor/sheenbidi/LICENSE
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/crispembed
    RENAME SheenBidi-LICENSE.txt
    COMPONENT licenses
)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/models/licenses/apache-2.0/LICENSE
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/crispembed
    RENAME Apache-2.0.txt
    COMPONENT licenses
)

option(CRISPEMBED_WASM_EMBED "Build WASM text-embedding target (Emscripten)" OFF)
if(CRISPEMBED_WASM_EMBED AND EMSCRIPTEN)
    add_executable(crispembed-embed-wasm wasm/embed_wrapper.c)
    target_include_directories(crispembed-embed-wasm PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/ggml/include
    )
    target_link_libraries(crispembed-embed-wasm PRIVATE crispembed)
    set_target_properties(crispembed-embed-wasm PROPERTIES
        OUTPUT_NAME  crispembed_embed
        SUFFIX       ".js"
    )
    include(cmake/WasmMatmul.cmake)
    crispembed_wasm_matmul(crispembed-embed-wasm)
endif()
if(NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
# Standalone validation executables follow the same platform rule as the CLI
# and tests above. The Qwen probe library is defined inside that native block.
add_executable(test-adair-diff tests/test_adair_diff.cpp)
target_link_libraries(test-adair-diff PRIVATE crispembed)

add_executable(test-pix2struct-diff tests/test_pix2struct_diff.cpp)
target_link_libraries(test-pix2struct-diff PRIVATE crispembed)

add_executable(test-byt5-diff tests/test_byt5_diff.cpp)
target_link_libraries(test-byt5-diff PRIVATE crispembed)

add_executable(test-lfm2-diff tests/test_lfm2_diff.cpp)
target_link_libraries(test-lfm2-diff PRIVATE crispembed)

add_executable(test-lfm2-colbert-diff tests/test_lfm2_colbert_diff.cpp)
target_link_libraries(test-lfm2-colbert-diff PRIVATE crispembed)

# Weight-free regression for FP32 activation arithmetic with quantized weights.
add_executable(test-quant-f32-matmul tests/test_quant_f32_matmul.cpp)
target_include_directories(test-quant-f32-matmul PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test-quant-f32-matmul PRIVATE ggml ggml-cpu)

add_executable(test-gemma-decision-diff tests/test_gemma_decision_diff.cpp)
target_link_libraries(test-gemma-decision-diff PRIVATE crispembed)
add_executable(test-gemma-decision-schema tests/test_gemma_decision_schema.cpp)
target_link_libraries(test-gemma-decision-schema PRIVATE crispembed-core)
target_include_directories(test-gemma-decision-schema PRIVATE ${CMAKE_SOURCE_DIR}/src)
add_executable(test-gemma-decision-activation tests/test_gemma_decision_activation.cpp)
target_link_libraries(test-gemma-decision-activation PRIVATE crispembed)

add_executable(test-qwen35-attention tests/test_qwen35_attention.cpp)
target_link_libraries(test-qwen35-attention PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-qwen35-position tests/test_qwen35_position.cpp)
target_link_libraries(test-qwen35-position PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-ovisocr2-ffn tests/test_ovisocr2_ffn.cpp)
# The test textually includes src/qwen35_decoder.cpp with every external entry point
# renamed, so it links the full library without duplicate definitions.
target_link_libraries(test-ovisocr2-ffn PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-qwen35-decoder tests/test_qwen35_decoder.cpp)
target_link_libraries(test-qwen35-decoder PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lighton4b-decoder-attribution tests/test_lighton4b_decoder_attribution.cpp)
target_link_libraries(test-lighton4b-decoder-attribution PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lighton4b-decoder-compose tests/test_lighton4b_decoder_compose.cpp)
target_link_libraries(test-lighton4b-decoder-compose PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lighton4b-attention-block tests/test_lighton4b_attention_block.cpp)
target_link_libraries(test-lighton4b-attention-block PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lighton4b-linear-block tests/test_lighton4b_linear_block.cpp)
target_link_libraries(test-lighton4b-linear-block PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-lighton4b-image-compose tests/test_lighton4b_image_compose.cpp)
target_link_libraries(test-lighton4b-image-compose PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lighton4b-model-owner tests/test_lighton4b_model_owner.cpp)
target_link_libraries(test-lighton4b-model-owner PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-qwen35-vision tests/test_qwen35_vision.cpp)
target_link_libraries(test-qwen35-vision PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-qwen35-norm-statistics tests/test_qwen35_norm_statistics.cpp)
target_link_libraries(test-qwen35-norm-statistics PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-qwen35-attention-trace tests/test_qwen35_attention_trace.cpp)
target_link_libraries(test-qwen35-attention-trace PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-qwen35-vision-blocks tests/test_qwen35_vision_blocks.cpp)
target_link_libraries(test-qwen35-vision-blocks PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-qwen35-vision-ops tests/test_qwen35_vision_ops.cpp)
target_compile_definitions(test-qwen35-vision-ops PRIVATE CRISPEMBED_QWEN35_VISION_OPERATOR_AUDIT=1)
target_link_libraries(test-qwen35-vision-ops PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-qwen35-positions tests/test_qwen35_positions.cpp)
target_link_libraries(test-qwen35-positions PRIVATE crispembed-qwen35-delta)

add_executable(test-qwen35-frontend tests/test_qwen35_frontend.cpp)
target_link_libraries(test-qwen35-frontend PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-ovisocr2-frontend tests/test_ovisocr2_frontend.cpp)
target_link_libraries(test-ovisocr2-frontend PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-ovisocr2-context tests/test_ovisocr2_context.cpp)
target_link_libraries(test-ovisocr2-context PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-ovisocr3-context tests/test_ovisocr3_context.cpp)
target_link_libraries(test-ovisocr3-context PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-ovisocr3-quality-run tests/ovisocr3_quality_run.cpp)
target_link_libraries(test-ovisocr3-quality-run PRIVATE crispembed-qwen35-delta crispembed-core)
# Only this isolated executable accepts the document task and writes raw traces.
add_executable(test-ovisocr3-markdown EXCLUDE_FROM_ALL tests/ovisocr3_quality_run.cpp
    src/qwen35_tokenizer.cpp src/qwen35_ocr.cpp)
target_compile_definitions(test-ovisocr3-markdown PRIVATE CRISPEMBED_OVISOCR3_MARKDOWN_AUDIT=1)
target_link_libraries(test-ovisocr3-markdown PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-ovisocr3-markdown-4k EXCLUDE_FROM_ALL tests/ovisocr3_quality_run.cpp
    src/qwen35_tokenizer.cpp src/qwen35_ocr.cpp src/qwen35_image.cpp src/qwen35_vision.cpp)
target_compile_definitions(test-ovisocr3-markdown-4k PRIVATE
    CRISPEMBED_OVISOCR3_MARKDOWN_AUDIT=1 CRISPEMBED_OVISOCR3_AUDIT_4K=1)
target_link_libraries(test-ovisocr3-markdown-4k PRIVATE crispembed-qwen35-delta crispembed-core)
# The Space paper requires 14,628 patches and 5,462 total tokens.
# Only these translation units see the larger limits. Use the graph KV decoder.
add_executable(test-ovisocr3-markdown-paper EXCLUDE_FROM_ALL tests/ovisocr3_quality_run.cpp
    src/qwen35_tokenizer.cpp src/qwen35_ocr.cpp src/qwen35_image.cpp src/qwen35_vision.cpp src/qwen35_positions.cpp)
target_compile_definitions(test-ovisocr3-markdown-paper PRIVATE
    CRISPEMBED_OVISOCR3_MARKDOWN_AUDIT=1 CRISPEMBED_OVISOCR3_AUDIT_4K=1 CRISPEMBED_OVISOCR3_AUDIT_PAPER=1)
target_link_libraries(test-ovisocr3-markdown-paper PRIVATE crispembed-qwen35-delta crispembed-core)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    crispembed_apply_arch_flags(test-ovisocr3-markdown-paper)
    target_compile_options(test-ovisocr3-markdown-paper PRIVATE -ffp-contract=off)
endif()
add_executable(test-ovisocr2-quality-run tests/ovisocr2_quality_run.cpp)
target_link_libraries(test-ovisocr2-quality-run PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-ovisocr2-image-bounds tests/test_ovisocr2_image_bounds.cpp)
target_link_libraries(test-ovisocr2-image-bounds PRIVATE crispembed-qwen35-delta crispembed-core)
endif() # NOT iOS: standalone validation executables

# Test-only UltraBERT prepared-ID graph; no production architecture dispatch.
add_executable(test-ultrabert-api tests/test_ultrabert_api.cpp)
target_link_libraries(test-ultrabert-api PRIVATE crispembed)

add_executable(test-ultrabert-truncation tests/test_ultrabert_truncation.cpp src/tokenizer_bpe.cpp)
target_link_libraries(test-ultrabert-truncation PRIVATE crispembed-core)

add_executable(test-ultrabert-profile tests/test_ultrabert_profile.cpp src/tokenizer_bpe.cpp)
target_link_libraries(test-ultrabert-profile PRIVATE crispembed-core)

add_executable(test-ultrabert-diff tests/test_ultrabert_diff.cpp)
target_link_libraries(test-ultrabert-diff PRIVATE crispembed-core ggml-cpu)

add_executable(crispembed-salamanca-canine EXCLUDE_FROM_ALL
    tools/salamanca_canine_main.cpp src/salamanca_canine.cpp)
target_link_libraries(crispembed-salamanca-canine PRIVATE crispembed-core ggml-cpu)

add_executable(test-ultrabert-rope tests/test_ultrabert_rope.cpp)
target_link_libraries(test-ultrabert-rope PRIVATE crispembed-core ggml-cpu)

# Test-only UltraBERT tokenizer profile; does not add production dispatch.
add_executable(test-ultrabert-tokenizer tests/test_ultrabert_tokenizer.cpp src/tokenizer_bpe.cpp)
target_link_libraries(test-ultrabert-tokenizer PRIVATE crispembed-core)
# PPLX Decider reference A/B (needs a model and reference.json; see the file header).
add_executable(test-pplx-decider tests/pplx-decider/check_reference.cpp)
target_include_directories(test-pplx-decider PRIVATE src)
target_link_libraries(test-pplx-decider PRIVATE crispembed)

# Test-only instrumentation uses the real root backend and CPU compiler flags.
# The ordinary library and consumers never receive observer macros or sources.
option(CRISPEMBED_SYSTEMONE_AUDIT "Build test-only SystemOne root-profile observers" OFF)
if(CRISPEMBED_SYSTEMONE_AUDIT)
    add_subdirectory(tests/systemone)
endif()

# LightOn4B/Qwen3.5 validation executables link crispembed-qwen35-delta, which is not
# built for iOS (see the NOT iOS block above).
if(NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
add_executable(test-lighton4b-native-context tests/test_lighton4b_native_context.cpp)
target_link_libraries(test-lighton4b-native-context PRIVATE crispembed-qwen35-delta crispembed-core)
# Separate format5 tokenizer probe; historical frontend remains unchanged.
add_executable(crispembed-test-lighton4b-tokenizer EXCLUDE_FROM_ALL
    tests/lighton4b_tokenizer.cpp src/lighton4b_tokenizer.cpp src/core/gguf_loader.cpp)
target_include_directories(crispembed-test-lighton4b-tokenizer PRIVATE src)
target_link_libraries(crispembed-test-lighton4b-tokenizer PRIVATE ggml)

add_executable(test-qwen35-stream-projection tests/test_qwen35_stream_projection.cpp)
target_link_libraries(test-qwen35-stream-projection PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(lighton4b-native-document tests/lighton4b_native_document.cpp src/lighton4b_tokenizer.cpp)
target_link_libraries(lighton4b-native-document PRIVATE crispembed-qwen35-delta crispembed-core)

# Retained evidence probes; production library sources remain unchanged.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    add_executable(test-lighton4b-dense-trace tests/test_lighton4b_dense_trace.cpp)
    target_link_libraries(test-lighton4b-dense-trace PRIVATE crispembed-qwen35-delta crispembed-core)
    target_compile_options(test-lighton4b-dense-trace PRIVATE -mavx2 -mfma -fno-fast-math -ffp-contract=off -fno-tree-vectorize)
    if(BUILD_SHARED_LIBS)
        target_compile_definitions(test-lighton4b-dense-trace PRIVATE CRISPEMBED_TRACE_SHARED=1)
        target_link_libraries(test-lighton4b-dense-trace PRIVATE ${CMAKE_DL_LIBS})
        target_link_options(test-lighton4b-dense-trace PRIVATE -Wl,--export-dynamic)
    else()
        target_link_options(test-lighton4b-dense-trace PRIVATE -Wl,--wrap=ggml_vec_dot_f32)
    endif()
    if(GGML_LLAMAFILE)
        target_compile_definitions(test-lighton4b-dense-trace PRIVATE CRISPEMBED_TRACE_LLAMAFILE=1)
        if(NOT BUILD_SHARED_LIBS)
            target_link_options(test-lighton4b-dense-trace PRIVATE -Wl,--wrap=llamafile_sgemm)
        endif()
    endif()
endif()


add_executable(test-lighton4b-decoder-upstream tests/test_lighton4b_decoder_upstream.cpp)
target_link_libraries(test-lighton4b-decoder-upstream PRIVATE crispembed-qwen35-delta crispembed-core)


add_executable(test-lighton4b-mixed-policy tests/test_lighton4b_mixed_policy.cpp)
target_link_libraries(test-lighton4b-mixed-policy PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(lighton4b-native-case-preflight tests/lighton4b_native_case_preflight.cpp src/lighton4b_tokenizer.cpp)
target_link_libraries(lighton4b-native-case-preflight PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lighton4b-vision-owner tests/test_lighton4b_vision_owner.cpp)
target_link_libraries(test-lighton4b-vision-owner PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lighton4b-gguf-inspection tests/test_lighton4b_gguf_inspection.cpp)
target_link_libraries(test-lighton4b-gguf-inspection PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(crispembed-diff-lighton4b-document tests/lighton4b_document_diff.cpp)
target_include_directories(crispembed-diff-lighton4b-document PRIVATE src)

# Bounded BF16 vision controls and retained-input probes; no reference payload in production.
add_executable(test-lighton4b-bf16-round tests/test_lighton4b_bf16_round.cpp)
target_link_libraries(test-lighton4b-bf16-round PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(lighton4b-vision-layer0-replay tests/lighton4b_vision_layer0_replay.cpp)
target_link_libraries(lighton4b-vision-layer0-replay PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(lighton4b-vision-norm-variants tests/lighton4b_vision_norm_variants.cpp)
target_link_libraries(lighton4b-vision-norm-variants PRIVATE crispembed-qwen35-delta crispembed-core)

# Model-free decoder BF16 gate/rounding/isolation controls; no reference payload.
add_executable(test-lighton4b-bf16-linear-controls tests/test_lighton4b_bf16_linear_controls.cpp)
target_link_libraries(test-lighton4b-bf16-linear-controls PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(lighton4b-vision-linear-operators tests/lighton4b_vision_linear_operators.cpp)
target_link_libraries(lighton4b-vision-linear-operators PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(lighton4b-vision-conv-operators tests/lighton4b_vision_conv_operators.cpp)
target_link_libraries(lighton4b-vision-conv-operators PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(lighton4b-vision-attention-probe tests/lighton4b_vision_attention_probe.cpp)
target_link_libraries(lighton4b-vision-attention-probe PRIVATE crispembed-qwen35-delta crispembed-core)

# Bounded hosted source-expression observer; excluded from normal target graphs.
if(LIGHTON4B_BOUNDARY_GENERATED_DIR)
    add_executable(lighton4b-vision-merger-probe tests/lighton4b_vision_merger_probe.cpp)
    target_include_directories(lighton4b-vision-merger-probe PRIVATE ${LIGHTON4B_BOUNDARY_GENERATED_DIR})
    target_link_libraries(lighton4b-vision-merger-probe PRIVATE crispembed-qwen35-delta crispembed-core)
    add_executable(lighton4b-vision-boundary-probe tests/lighton4b_vision_boundary_probe.cpp)
    target_include_directories(lighton4b-vision-boundary-probe PRIVATE ${LIGHTON4B_BOUNDARY_GENERATED_DIR})
    target_link_libraries(lighton4b-vision-boundary-probe PRIVATE crispembed-qwen35-delta crispembed-core)
endif()

# Generated complete model-arithmetic constants are tested before integration.
if(LIGHTON4B_ROTARY_TABLE_GENERATED_DIR)
    add_executable(lighton4b-rotary-table-profile tests/lighton4b_rotary_table_profile.cpp)
    target_include_directories(lighton4b-rotary-table-profile PRIVATE ${LIGHTON4B_ROTARY_TABLE_GENERATED_DIR})
    target_link_libraries(lighton4b-rotary-table-profile PRIVATE crispembed-qwen35-delta crispembed-core)
endif()

add_executable(test-lighton4b-parallel-dequant tests/test_lighton4b_parallel_dequant.cpp)
target_link_libraries(test-lighton4b-parallel-dequant PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lighton4b-head-bf16 tests/test_lighton4b_head_bf16.cpp)
target_link_libraries(test-lighton4b-head-bf16 PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lighton4b-bf16-dequant-weights tests/test_lighton4b_bf16_dequant_weights.cpp)
target_link_libraries(test-lighton4b-bf16-dequant-weights PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(lighton4b-bf16-weight-operators tests/lighton4b_bf16_weight_operators.cpp)
target_link_libraries(lighton4b-bf16-weight-operators PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lighton4b-bf16-weight-wasm-guard tests/test_lighton4b_bf16_weight_wasm_guard.cpp)
target_include_directories(test-lighton4b-bf16-weight-wasm-guard PRIVATE src ggml/include)

# Default-off LightOn4B selective Q6 metadata/owner and independent scalar dequant controls.
add_executable(test-lighton4b-q6-policy tests/test_lighton4b_q6_policy.cpp)
target_link_libraries(test-lighton4b-q6-policy PRIVATE crispembed-qwen35-delta crispembed-core)

# Probe-only streaming original-BF16 -> Q6 candidate builder (never a model graph).
add_executable(lighton4b-q6-rows EXCLUDE_FROM_ALL tools/lighton4b_q6_rows.cpp)
target_include_directories(lighton4b-q6-rows PRIVATE src)
target_link_libraries(lighton4b-q6-rows PRIVATE ggml)

add_executable(test-lighton4b-gdn-out-q6-recipe tests/test_lighton4b_gdn_out_q6_recipe.cpp)
target_link_libraries(test-lighton4b-gdn-out-q6-recipe PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-lighton4b-gdn-out-recipe tests/test_lighton4b_gdn_out_recipe.cpp)
target_link_libraries(test-lighton4b-gdn-out-recipe PRIVATE crispembed-qwen35-delta crispembed-core)

# Experimental native-HF weighted Q4KM-style schedule; metadata/shape controls only.
add_executable(test-lighton4b-imatrix-q4km-recipe tests/test_lighton4b_imatrix_q4km_recipe.cpp)
target_link_libraries(test-lighton4b-imatrix-q4km-recipe PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-lighton4b-q6-tied-head tests/test_lighton4b_q6_tied_head.cpp)
target_link_libraries(test-lighton4b-q6-tied-head PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-lighton4b-release-fence tests/test_lighton4b_release_fence.cpp)
target_link_libraries(test-lighton4b-release-fence PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-qwen35-medusa tests/test_qwen35_medusa.cpp)
target_link_libraries(test-qwen35-medusa PRIVATE crispembed-qwen35-delta crispembed-core)

# Closed physical-weight audit only; never linked into production libraries.
add_executable(lighton4b-upstream-dequant-audit EXCLUDE_FROM_ALL tools/lighton4b_upstream_dequant_audit.cpp)
target_include_directories(lighton4b-upstream-dequant-audit PRIVATE src)
target_link_libraries(lighton4b-upstream-dequant-audit PRIVATE ggml)

# Physical upstream import semantics and model-free closed admission controls.
add_executable(test-lighton4b-upstream-full-q6 EXCLUDE_FROM_ALL tests/test_lighton4b_upstream_full_q6.cpp)
target_link_libraries(test-lighton4b-upstream-full-q6 PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-lighton4b-upstream-physical EXCLUDE_FROM_ALL tests/test_lighton4b_upstream_physical.cpp)
target_link_libraries(test-lighton4b-upstream-physical PRIVATE crispembed-qwen35-delta crispembed-core)

# Default-off physical-profile arithmetic diagnostic, no model payload.
add_executable(test-lighton4b-physical-native-ops tests/test_lighton4b_physical_native_ops.cpp)
target_link_libraries(test-lighton4b-physical-native-ops PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-lighton4b-physical-runtime-primitive EXCLUDE_FROM_ALL tools/physical-primitive-probe/main.cpp)
target_compile_definitions(test-lighton4b-physical-runtime-primitive PRIVATE CRISPEMBED_PHYSICAL_RUNTIME_PROBE=1)
target_link_libraries(test-lighton4b-physical-runtime-primitive PRIVATE crispembed-qwen35-delta crispembed-core)

# Explicit original-F16 weighted output-row reproducer; no model inference.
add_executable(lighton4b-tiled-out-rows EXCLUDE_FROM_ALL tools/lighton4b_tiled_out_rows.cpp)
target_include_directories(lighton4b-tiled-out-rows PRIVATE src)
target_link_libraries(lighton4b-tiled-out-rows PRIVATE ggml)

# Separate HF scalar profile with original-F16-proven tiled GDN output columns.
add_executable(test-lighton4b-hf-tiled-out-recipe EXCLUDE_FROM_ALL tests/test_lighton4b_hf_tiled_out_recipe.cpp)
target_link_libraries(test-lighton4b-hf-tiled-out-recipe PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-lighton4b-hf-tiled-out-operator EXCLUDE_FROM_ALL tests/test_lighton4b_hf_tiled_out_operator.cpp)
target_link_libraries(test-lighton4b-hf-tiled-out-operator PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lighton4b-physical-f16-attention EXCLUDE_FROM_ALL tests/test_lighton4b_physical_f16_attention.cpp)
target_link_libraries(test-lighton4b-physical-f16-attention PRIVATE crispembed-qwen35-delta crispembed-core)
# Compile the SAME source without the private ABI, and under the WASM guard.
foreach(_fallback unsupported wasm-guard)
    add_executable(test-lighton4b-physical-f16-${_fallback} EXCLUDE_FROM_ALL tests/test_lighton4b_physical_f16_fallback.cpp src/lighton4b_physical_f16_attention.cpp)
    target_include_directories(test-lighton4b-physical-f16-${_fallback} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
endforeach()
target_compile_definitions(test-lighton4b-physical-f16-wasm-guard PRIVATE __EMSCRIPTEN__=1 CRISPEMBED_LIGHTON4B_F16_SGEMM_ABI=1)
add_executable(lighton4b-physical-f16-attention-probe EXCLUDE_FROM_ALL tests/lighton4b_physical_f16_attention_probe.cpp)
target_link_libraries(lighton4b-physical-f16-attention-probe PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lighton4b-main-f16-link EXCLUDE_FROM_ALL tests/test_lighton4b_main_f16_link.cpp)
target_link_libraries(test-lighton4b-main-f16-link PRIVATE crispembed crispembed-core)

# Model-free physical-image resize/gate controls; reference probe only.
add_executable(test-lighton4b-pillow-resize EXCLUDE_FROM_ALL tests/test_lighton4b_pillow_resize.cpp)
target_link_libraries(test-lighton4b-pillow-resize PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lighton4b-physical-f16-vision EXCLUDE_FROM_ALL tests/test_lighton4b_physical_f16_vision.cpp)
target_link_libraries(test-lighton4b-physical-f16-vision PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(test-lighton4b-physical-f16-vision-main-stub EXCLUDE_FROM_ALL tests/test_lighton4b_physical_f16_vision.cpp)
target_link_libraries(test-lighton4b-physical-f16-vision-main-stub PRIVATE crispembed crispembed-core)

add_executable(test-lighton4b-pillow-resize-main EXCLUDE_FROM_ALL tests/test_lighton4b_pillow_resize.cpp)
target_link_libraries(test-lighton4b-pillow-resize-main PRIVATE crispembed crispembed-core)
# Physical-only quantized repack ownership and cache lifecycle controls.
add_executable(test-lighton4b-physical-q4-repack EXCLUDE_FROM_ALL tests/test_lighton4b_physical_q4_repack.cpp)
target_include_directories(test-lighton4b-physical-q4-repack PRIVATE src)
target_link_libraries(test-lighton4b-physical-q4-repack PRIVATE crispembed-qwen35-delta)
add_executable(test-lighton4b-physical-q4-repack-main-stub EXCLUDE_FROM_ALL tests/test_lighton4b_physical_q4_repack.cpp)
target_include_directories(test-lighton4b-physical-q4-repack-main-stub PRIVATE src)
target_link_libraries(test-lighton4b-physical-q4-repack-main-stub PRIVATE crispembed)

add_executable(test-lighton4b-physical-q4-repack-sourcefed EXCLUDE_FROM_ALL tests/lighton4b_physical_q4_repack_probe.cpp)
target_link_libraries(test-lighton4b-physical-q4-repack-sourcefed PRIVATE crispembed-qwen35-delta)

add_executable(lighton4b-vision-profile-probe EXCLUDE_FROM_ALL tools/vision-profile-probe/native.cpp)
target_link_libraries(lighton4b-vision-profile-probe PRIVATE crispembed-qwen35-delta crispembed-core)

# Default-off physical GDN source-operator lifecycle controls; never installed.
add_executable(test-lighton4b-physical-gdn-source-ops EXCLUDE_FROM_ALL tests/test_lighton4b_physical_gdn_source_ops.cpp)
target_link_libraries(test-lighton4b-physical-gdn-source-ops PRIVATE crispembed-qwen35-delta crispembed-core)
# Source-stage observer is never compiled into ordinary production artifacts.
if(LIGHTON4B_VISION_GENERALIZATION_DIR)
    add_executable(lighton4b-vision-generalization tests/lighton4b_vision_generalization.cpp)
    target_include_directories(lighton4b-vision-generalization PRIVATE ${LIGHTON4B_VISION_GENERALIZATION_DIR})
    target_link_libraries(lighton4b-vision-generalization PRIVATE crispembed-qwen35-delta crispembed-core)
endif()
# Test-only fixed-policy donor sensitivity; never linked into production.
add_executable(test-lighton4b-sensitivity-policy EXCLUDE_FROM_ALL tests/test_lighton4b_sensitivity_policy.cpp)
target_link_libraries(test-lighton4b-sensitivity-policy PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(lighton4b-restoration-sensitivity EXCLUDE_FROM_ALL tests/lighton4b_restoration_sensitivity.cpp src/lighton4b_tokenizer.cpp)
target_link_libraries(lighton4b-restoration-sensitivity PRIVATE crispembed-qwen35-delta crispembed-core)

# Second test-only calibration partition; the prior five-arm policy is unchanged.
add_executable(test-lighton4b-mixer-partition-policy EXCLUDE_FROM_ALL tests/test_lighton4b_mixer_partition_policy.cpp)
target_link_libraries(test-lighton4b-mixer-partition-policy PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(lighton4b-mixer-partition-sensitivity EXCLUDE_FROM_ALL tests/lighton4b_mixer_partition_sensitivity.cpp src/lighton4b_tokenizer.cpp)
target_link_libraries(lighton4b-mixer-partition-sensitivity PRIVATE crispembed-qwen35-delta crispembed-core)

# Third test-only calibration partition: disjoint GDN projection classes.
add_executable(test-lighton4b-gdn-projection-policy EXCLUDE_FROM_ALL tests/test_lighton4b_gdn_projection_policy.cpp)
target_link_libraries(test-lighton4b-gdn-projection-policy PRIVATE crispembed-qwen35-delta crispembed-core)
add_executable(lighton4b-gdn-projection-sensitivity EXCLUDE_FROM_ALL tests/lighton4b_gdn_projection_sensitivity.cpp src/lighton4b_tokenizer.cpp)
target_link_libraries(lighton4b-gdn-projection-sensitivity PRIVATE crispembed-qwen35-delta crispembed-core)
# Source-fed GDN recurrence diagnostics only; never installed with production.
add_executable(test-lighton4b-gdn-source-primitive EXCLUDE_FROM_ALL tools/gdn-primitive-probe/main.cpp)
target_compile_definitions(test-lighton4b-gdn-source-primitive PRIVATE CRISPEMBED_GDN_RUNTIME_PROBE=1)
target_link_libraries(test-lighton4b-gdn-source-primitive PRIVATE crispembed-qwen35-delta crispembed-core)
# Reference-only captured-input attention probe; excluded from production/default builds.
add_executable(lighton4b-attention-native-probe EXCLUDE_FROM_ALL tools/attention-primitive-probe/native.cpp)
target_link_libraries(lighton4b-attention-native-probe PRIVATE crispembed-qwen35-delta crispembed-core)
# Model-free physical Q6 gate/cache controls; never a production artifact.
add_executable(test-lighton4b-physical-q6-tiled EXCLUDE_FROM_ALL tests/test_lighton4b_physical_q6_tiled.cpp)
target_include_directories(test-lighton4b-physical-q6-tiled PRIVATE src ggml/include)
target_link_libraries(test-lighton4b-physical-q6-tiled PRIVATE crispembed-qwen35-delta crispembed-core)
# Source-boundary scheduling controls; synthetic and excluded from install.
add_executable(test-lighton4b-source-prefill-chunks EXCLUDE_FROM_ALL tests/test_lighton4b_source_prefill_chunks.cpp)
target_link_libraries(test-lighton4b-source-prefill-chunks PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(lighton4b-source-prefill-probe EXCLUDE_FROM_ALL tools/source-prefill-probe/probe.cpp)
target_link_libraries(lighton4b-source-prefill-probe PRIVATE crispembed-qwen35-delta crispembed-core)

# Default-off physical FFN fused arithmetic controls; no model payload or install.
add_executable(test-lighton4b-physical-swiglu EXCLUDE_FROM_ALL tests/test_lighton4b_physical_swiglu.cpp)
target_include_directories(test-lighton4b-physical-swiglu PRIVATE src ggml/include)
target_link_libraries(test-lighton4b-physical-swiglu PRIVATE crispembed-qwen35-delta crispembed-core)

add_executable(test-lighton4b-physical-rope EXCLUDE_FROM_ALL tests/test_lighton4b_physical_rope.cpp)
target_include_directories(test-lighton4b-physical-rope PRIVATE src ggml/include)
target_link_libraries(test-lighton4b-physical-rope PRIVATE crispembed-qwen35-delta crispembed-core)

endif() # NOT iOS: LightOn4B/Qwen3.5 validation executables

set(_crisp_nlp_default ON)
if(EMSCRIPTEN OR ANDROID OR CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(_crisp_nlp_default OFF)
endif()
option(CRISPEMBED_ARABIC_NLP "Build the multilingual document pipeline and CLI" ${_crisp_nlp_default})
unset(_crisp_nlp_default)
if(CRISPEMBED_ARABIC_NLP)
    set_source_files_properties(src/nlp/arabic.cpp PROPERTIES COMPILE_DEFINITIONS CRISP_AR_FULL)
    foreach(target crispembed crispembed-shared)
        if(TARGET ${target})
            target_sources(${target} PRIVATE src/nlp/arabic.cpp src/nlp/context.cpp src/nlp/tokenizer.cpp
                src/arabic_morph.cpp src/nlp/c_api.cpp)
            if(MSVC)
                target_compile_options(${target} PRIVATE /utf-8)
            endif()
        endif()
    endforeach()
    foreach(target crispembed-cli crispembed-server)
        if(TARGET ${target})
            target_compile_definitions(${target} PRIVATE CRISP_AR_FULL)
        endif()
    endforeach()
    add_subdirectory(tools/arabic_nlp)
endif()
