# llama.cpp for the UNO Q (aarch64, 4x Cortex-A53 class, no dot-product instructions).
# Built ON the board by Final/llm/setup_llm.py (the board has no compiler, so it builds in here).
# The image only has the programs; the models live in ~/models on the board and are mounted at /models.
FROM debian:trixie-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates && rm -rf /var/lib/apt/lists/*
ARG LLAMA_REF=master
RUN git clone https://github.com/ggml-org/llama.cpp /src && cd /src && git checkout ${LLAMA_REF} \
    && git rev-parse HEAD > /llama_commit.txt
WORKDIR /src
# GGML_NATIVE: tune for this CPU. Static: one self-contained set of programs.
RUN cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF \
        -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    && cmake --build build -j4 --target llama-server llama-cli llama-bench

FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/build/bin/llama-server /src/build/bin/llama-cli /src/build/bin/llama-bench /usr/local/bin/
COPY --from=build /llama_commit.txt /llama_commit.txt
EXPOSE 8090
CMD ["llama-server", "--help"]
