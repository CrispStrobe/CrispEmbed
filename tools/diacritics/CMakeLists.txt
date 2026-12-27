cmake_minimum_required(VERSION 3.16)
project(crispembed_diacritizer LANGUAGES C CXX)

# The diacritizer alone, with the CPU backend of ggml inside: for apps that
# need no other model, and for a quick contract test. The same source is also
# part of the full crispembed library.
get_filename_component(CRISPEMBED_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "ggml is linked into the library")
set(GGML_NATIVE OFF CACHE BOOL "Do not depend on the CPU of the build machine")
set(GGML_OPENMP OFF CACHE BOOL "ggml has threads of its own")
set(GGML_LLAMAFILE ON CACHE BOOL "Fast matrix products")
if(NOT EXISTS "${CRISPEMBED_ROOT}/ggml/CMakeLists.txt")
    message(FATAL_ERROR "ggml is missing. Please run: git submodule update --init ggml")
endif()
add_subdirectory("${CRISPEMBED_ROOT}/ggml" ggml EXCLUDE_FROM_ALL)

option(CRISPEMBED_DIACRITIZER_STATIC "Build a static library (iOS)" OFF)
if(CRISPEMBED_DIACRITIZER_STATIC)
    set(_kind STATIC)
else()
    set(_kind SHARED)
endif()
add_library(crispembed-diacritizer ${_kind}
    "${CRISPEMBED_ROOT}/src/diacritizer.cpp"
    "${CRISPEMBED_ROOT}/src/core/gguf_loader.cpp")
set_target_properties(crispembed-diacritizer PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(crispembed-diacritizer PUBLIC "${CRISPEMBED_ROOT}/src")
target_link_libraries(crispembed-diacritizer PRIVATE ggml)
if(NOT CRISPEMBED_DIACRITIZER_STATIC)
    target_compile_definitions(crispembed-diacritizer PRIVATE CRISPEMBED_BUILD PUBLIC CRISPEMBED_SHARED)
endif()
# The same instructions as ggml, whose portable x86 build needs AVX2 as well.
if(MSVC)
    target_compile_options(crispembed-diacritizer PRIVATE /W3 /utf-8)
    # windows.h would replace std::numeric_limits<T>::max() in the GGUF loader.
    target_compile_definitions(crispembed-diacritizer PRIVATE NOMINMAX)
else()
    target_compile_options(crispembed-diacritizer PRIVATE -Wall -Wextra -fno-trapping-math)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND GGML_AVX2)
    if(MSVC)
        target_compile_options(crispembed-diacritizer PRIVATE /arch:AVX2)
    else()
        target_compile_options(crispembed-diacritizer PRIVATE -mavx2 -mfma -mf16c)
    endif()
endif()

enable_testing()
add_executable(test-diacritizer "${CRISPEMBED_ROOT}/tests/test_diacritizer.cpp")
target_link_libraries(test-diacritizer PRIVATE crispembed-diacritizer)
if(MSVC)
    target_compile_options(test-diacritizer PRIVATE /utf-8)
endif()
add_test(NAME diacritizer COMMAND test-diacritizer)

# Run the same offline restore path inside a dedicated browser worker.
if(EMSCRIPTEN AND CRISPEMBED_DIACRITIZER_STATIC)
    add_executable(diacritizer-wasm wasm.cpp)
    target_link_libraries(diacritizer-wasm PRIVATE crispembed-diacritizer)
    set_target_properties(diacritizer-wasm PROPERTIES OUTPUT_NAME vowel SUFFIX ".mjs")
    target_link_options(diacritizer-wasm PRIVATE
        -O1 --no-entry -fexceptions -sGROWABLE_ARRAYBUFFERS=0 -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=worker
        -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=67108864 -sSTACK_SIZE=4194304 -sDYNAMIC_EXECUTION=0
        -sEXPORTED_FUNCTIONS=_vowel_open,_vowel_restore,_vowel_close
        -sEXPORTED_RUNTIME_METHODS=FS,ccall)
endif()
