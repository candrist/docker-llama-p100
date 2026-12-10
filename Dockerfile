# syntax=docker/dockerfile:1
ARG CUDA_VERSION=12.4.1
ARG UBUNTU_VERSION=22.04
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS build
ARG TARGETARCH
ARG SOURCE_REF=9aeaa889c6f6b1bb8073a4788c76b139de9229eb
ARG BUILD_JOBS=2
RUN test "$TARGETARCH" = amd64
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN printf '%s\n' "$SOURCE_REF" | grep -Eq '^[0-9a-f]{40}$' \
    && git init . \
    && git remote add origin https://github.com/ggml-org/llama.cpp.git \
    && git fetch --depth 1 origin "$SOURCE_REF" \
    && git checkout --detach FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "$SOURCE_REF"
# Sandy Bridge supports AVX, but not AVX2, FMA, F16C or BMI2.
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 \
    -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=OFF \
    -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_BMI2=OFF \
    -DGGML_CUDA_NCCL=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CONNECT=OFF \
    && cmake --build build --parallel "$BUILD_JOBS" --target llama-server llama-bench \
    && mkdir -p /out \
    && cp build/bin/llama-server build/bin/llama-bench LICENSE /out/ \
    && printf '%s\n' "$SOURCE_REF" > /out/source-ref

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}
ARG SOURCE_REF=9aeaa889c6f6b1bb8073a4788c76b139de9229eb
LABEL org.opencontainers.image.source="https://github.com/candrist/docker-llama-p100" \
      org.opencontainers.image.description="Qwen4 llama.cpp server for dual Tesla P100" \
      org.opencontainers.image.version="${SOURCE_REF}"
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home llama
COPY --from=build /out/ /opt/llama/
COPY --chmod=755 entrypoint.sh /usr/local/bin/entrypoint.sh
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER 10001:10001
WORKDIR /home/llama
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10m \
    CMD curl --fail --silent http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
