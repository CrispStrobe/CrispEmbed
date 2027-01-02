# Building and installing CrispEmbed

[Project overview](../../README.md) · [Guide index](README.md)

## Install & build

### From source

```bash
# Linux / macOS — CPU
cmake -S . -B build && cmake --build build -j

# GPU backends
cmake -S . -B build -DGGML_CUDA=ON   && cmake --build build -j   # NVIDIA
cmake -S . -B build -DGGML_VULKAN=ON && cmake --build build -j   # cross-platform
cmake -S . -B build -DGGML_BLAS=ON   && cmake --build build -j   # OpenBLAS / MKL

# macOS (recommended: Metal + Accelerate + embedded shaders)
./build-macos.sh            # add --cpu for CPU-only, --shared for the Python lib

# Windows (VS 2022 Build Tools + Ninja)
build-windows.bat           # or build-vulkan.bat / build-cuda.bat
```

**Requirements:** C++17 compiler, CMake ≥ 3.14. Optional: OpenBLAS, Intel MKL,
CUDA Toolkit, or Vulkan SDK. If you see *"ggml does not contain a CMakeLists.txt"*,
run `git submodule update --init --recursive`.

### CPU requirements & redistributable builds

A source build defaults to `-march=native`: it targets **the machine you build
on**, which is the fastest option and the right one for local use.

Binaries you intend to copy to another machine must instead be pinned to a
fixed baseline, or they die with `Illegal instruction` on any CPU that lacks an
extension the build machine had:

```bash
cmake -S . -B build -DGGML_NATIVE=OFF     # portable; CRISPEMBED_NATIVE follows it
python scripts/check-cpu-baseline.py build   # fails the build if it isn't portable
cmake --build build --config Release -j4
python scripts/check-cpu-baseline.py build --built   # x86-64 Linux: also checks the VNNI kernels
```

The prebuilt release archives and wheels are all built this way. Their floor is:

| Platform | Baseline | Runs on |
|----------|----------|---------|
| x86_64 (Linux / Windows) | SSE4.2 + AVX + AVX2 + FMA + F16C + BMI2 | Intel Haswell (2013) / AMD Excavator (2015) and newer |
| aarch64 (Linux) | `armv8.2-a+fp16+dotprod` | Neoverse N1/V1, Cortex-A76 and newer |
| arm64 (macOS) | Apple clang default for arm64 | Apple Silicon (M1 and newer) |

No release artifact requires AVX-512 or AMX: no current Intel consumer CPU has
them. Encoders with quantized weights use VNNI instructions where the CPU has
them. On a pre-AVX2 CPU, build from source with `-DGGML_NATIVE=OFF
-DGGML_AVX2=OFF -DGGML_AVX=OFF` (much slower, but it runs).

### Linux runtime requirements

The Linux tarballs are self-contained apart from the base C/C++ runtime. They
need only `libc`, `libm`, `libstdc++`, `libgcc_s` and the loader — no BLAS, no
OpenMP, nothing to install. `scripts/check-bundled-deps.py` enforces this at
packaging time:

```bash
python scripts/check-bundled-deps.py pkg    # every DT_NEEDED bundled or base-system
```

That guard exists because it was not always true: up to and including v0.17.0,
`libggml-blas.so.0` carried a hard dependency on `libopenblas.so.0` that the
archive never shipped, so `crispembed-server` died in the dynamic loader with
**exit code 127 and no output** on any machine without OpenBLAS installed
(SubtitleEdit#13205). On an affected release the workaround is
`sudo apt install libopenblas0` / `sudo pacman -S openblas`.

**CUDA on Linux — two archives, pick by what the host already has:**

| archive | size | host must provide |
|---------|------|-------------------|
| `crispembed-linux-x86_64-cuda.tar.gz` | small | NVIDIA driver **and** the CUDA 12.x toolkit runtime (`libcudart`, `libcublas`) |
| `crispembed-linux-x86_64-cuda-bundled.tar.gz` | large | NVIDIA driver only (`libcuda.so.1`) |

From v0.17.22 there is also `crispembed-linux-x86_64-vulkan.tar.gz` (glibc ≥ 2.35 and the
system Vulkan loader) and `crispembed-cuda-backend-<platform>`, a CUDA 13 module that adds
CUDA to the CPU or Vulkan build of the same release through `CRISPEMBED_BACKEND_PATH`.
It needs an NVIDIA driver R580 or newer.

The slim archive is the original and keeps its name so existing pins stay
valid — but note its requirement is the **toolkit**, not merely a driver. A
driver alone provides `libcuda.so.1`; `libcudart`/`libcublas` come from the
toolkit, and because `libggml.so` hard-links `libggml-cuda.so`, a driver-only
machine fails at load with exit 127 rather than falling back to CPU (#42). If
you are not sure the toolkit is installed, take the bundled one. Both archives
are checked against their own contract at packaging time.

**glibc floor:** the Linux tarballs are built inside
`quay.io/pypa/manylinux_2_28` and require **glibc ≥ 2.28** — measured at
2.27 / GLIBCXX 3.4.22 — so they run on Ubuntu 18.04+, Debian 10+, RHEL/EL 8+
and any current rolling distro. The packaging gate enforces this
(`check-bundled-deps.py --max-glibc 2.28`), so a future base-image change
cannot silently raise it.

Up to and including v0.17.2 they were built on the runner's Ubuntu 24.04 and
needed **glibc 2.38 / GLIBCXX 3.4.32**, which meant they would not start on
Ubuntu 22.04 or Debian 12 — a second, independent startup failure on top of
the OpenBLAS one (#42). The CUDA archives are still built outside the
container and keep the higher floor.

### Mobile & browser

```bash
./build-ios.sh              # CrispEmbed.xcframework (Metal GPU)
./build-android.sh          # arm64-v8a + armeabi-v7a + x86_64 (Vulkan/NEON)
./build-wasm.sh             # client-side OCR (SIMD / multithreaded / WebGPU tiers)
```

The WASM build runs the full DBNet+TrOCR pipeline, scan-cleanup, and the
auto-detected small OCR engines — math → LaTeX, scene text, and **music
(OMR: SMT / TrOMR / Flova / Transcoda)** — entirely client-side (no server, no API key).
The large VLM/document engines (TeleOCR, MinerU, OXR, Marker, Ovis, MiniCPM-OCR,
Unlimited-OCR, GOT-OCR2, GLM-OCR, InternVL2, LightOnOCR, DeepSeek-OCR2, …) are left out
of the browser build to keep it under 4 MiB; their init returns NULL there. Three
tiers: SIMD CPU, multithreaded (COOP/COEP service worker, works on GitHub Pages),
and experimental **WebGPU** (~2.8× on ViT recognition, ~60× on DBNet detection vs
WASM CPU), in one `.wasm` under 4 MiB. See `examples/wasm-ocr/README.md`.

### As a system library

`cmake --install build --prefix /usr/local` lays out a standard tree with a
versioned `.so`/`.dylib` (SONAME, `RPATH=$ORIGIN`), CMake package config, and a
relocatable pkg-config file:

```cmake
find_package(crispembed REQUIRED)
target_link_libraries(my_app PRIVATE crispembed::crispembed)
```
