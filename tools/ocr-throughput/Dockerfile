# Benchmark-only CUDA image. Build from a clean, immutable checkout with submodules.
# The caller supplies *resolved digest references* for the CUDA build/runtime
# bases; using mutable :latest obscures CUDA ABI and performance changes.
ARG CUDA_DEVEL_IMAGE
ARG CUDA_RUNTIME_IMAGE
FROM ${CUDA_DEVEL_IMAGE} AS builder
ARG CUDA_ARCHITECTURES=120-real;120-virtual
ARG BUILD_JOBS=4
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build git ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
# Mirror release.yml: CUDA driver API linker stub, never install stub in runtime.
RUN mkdir /tmp/cuda-stubs && cp /usr/local/cuda/lib64/stubs/libcuda.so /tmp/cuda-stubs/ && \
    ln -s libcuda.so /tmp/cuda-stubs/libcuda.so.1 && \
    cmake -S . -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=OFF -DCRISPEMBED_NATIVE=OFF -DGGML_CUDA=ON -DGGML_BLAS=OFF \
      -DCRISPEMBED_BUILD_SHARED=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
      -DCMAKE_LIBRARY_PATH=/tmp/cuda-stubs \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/tmp/cuda-stubs \
      -DCMAKE_SHARED_LINKER_FLAGS=-Wl,-rpath-link,/tmp/cuda-stubs && \
    cmake --build /build --target crispembed-server --parallel "${BUILD_JOBS}"
# Keep actual .so* next to the executable, without the CUDA driver stub.
RUN mkdir /export && cp /build/crispembed-server /export/ && \
    find /build -name 'lib*.so*' -exec cp -a {} /export/ \;

FROM ${CUDA_RUNTIME_IMAGE} AS runtime
ARG SOURCE_REVISION
ARG INSTALL_SATURATE=0
LABEL org.opencontainers.image.revision="${SOURCE_REVISION}"
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv ca-certificates libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=builder /export /opt/crisp/
COPY tools/ocr-throughput /opt/benchmark/
RUN python3 -m venv /opt/bench-venv && \
    /opt/bench-venv/bin/python -c 'import sys; assert sys.version_info >= (3, 11)' && \
    if [ "${INSTALL_SATURATE}" = 1 ]; then \
      /opt/bench-venv/bin/pip install --no-cache-dir -r /opt/benchmark/requirements-saturate-linux-py312.lock.txt; fi
# Use matched NVIDIA runtime base (incl. cuBLAS), do not package driver stubs.
ENV LD_LIBRARY_PATH=/opt/crisp:${LD_LIBRARY_PATH}
ENV PATH=/opt/bench-venv/bin:/opt/crisp:${PATH}
ENV CRISPEMBED_SERVER_OPENAI_CHAT=1
ENV CRISPEMBED_SERVER_METRICS=1
WORKDIR /data
CMD ["python", "/opt/benchmark/benchmark.py", "--help"]
