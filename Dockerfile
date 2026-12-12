# syntax=docker/dockerfile:1
#
# soniva-infer v0.1 — OpenAI-compatible streaming server for Qwen3.8-Flash-Next
# on 4x Radeon AI PRO R9700 (gfx1201). Builds libsoniva_infer.so from the locked
# engine source, then installs the Python serving package.
#
# The 120 GB checkpoint is NOT baked into the image: mount it at /models.
# GPU access needs --device=/dev/kfd --device=/dev/dri --group-add video.
FROM rocm/dev-ubuntu-22.04:7.2.4

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv ca-certificates rocwmma-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/soniva

# ---- 1. Build the C-ABI library from the locked engine source -------------
# CPU-only compile (no GPU required); targets gfx1201 (RDNA4 / R9700).
COPY engine/ /opt/soniva/engine/
RUN cd /opt/soniva/engine \
    && python3 make_libsoniva.py \
    && hipcc -O3 -std=c++17 --offload-arch=gfx1201 -fPIC -shared -I. \
           libsoniva.hip -o libsoniva_infer.so \
    && mkdir -p /opt/soniva/lib \
    && mv libsoniva_infer.so /opt/soniva/lib/

# ---- 2. Install the Python serving package --------------------------------
COPY pyproject.toml README.md LICENSE /opt/soniva/
COPY soniva_infer/ /opt/soniva/soniva_infer/
# tokenizers is installed with --no-deps and the project itself with --no-deps:
# tokenizers' declared huggingface-hub dependency is only for hub downloads, and
# this server only uses Tokenizer.from_file. On Python 3.10 huggingface-hub drags
# in filelock 4.1.0, whose published advisories are fixed only in releases that
# require Python >= 3.11. The runtime deps are installed explicitly below.
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip setuptools \
    && /opt/venv/bin/pip install --no-cache-dir "fastapi>=0.110" "uvicorn>=0.27" "jinja2>=3.1" \
    && /opt/venv/bin/pip install --no-cache-dir --no-deps "tokenizers>=0.15" \
    && /opt/venv/bin/pip install --no-cache-dir --no-deps /opt/soniva
ENV PATH=/opt/venv/bin:$PATH

ENV SONIVA_LIB=/opt/soniva/lib/libsoniva_infer.so \
    SONIVA_MAX_CTX=65536 \
    SONIVA_MODEL_DIR=/models

# Optional bearer auth: pass -e SONIVA_API_KEY=<key> at run time. Unset means the
# API is open; the CMD below binds 0.0.0.0 so `-p` can reach it, so publish on
# loopback or front it with a proxy.
EXPOSE 8000

# The checkpoint is mounted at /models at run time. /debug/last stays off: add
# --debug to the command only when you want the last request's token ids.
CMD ["soniva-infer", "serve", \
     "--model-dir", "/models", \
     "--lib", "/opt/soniva/lib/libsoniva_infer.so", \
     "--host", "0.0.0.0", "--port", "8000", "--max-ctx", "65536"]
