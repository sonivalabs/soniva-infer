# soniva-infer v0.1

An OpenAI-compatible streaming inference server for **Qwen3.8-Flash-Next** on a
**4× AMD Radeon AI PRO R9700** node, built on the locked `engine_fp8s` HIP engine.
It serves `/v1/chat/completions` and `/v1/completions` over SSE, and greedy decode
runs the engine's **MTP speculative loop** (K=3 drafter + M=4 target verify) captured
as **HIP graphs**, reaching **190–207 tok/s** on 128-token generations.

Everything here is measured on a real 4× R9700 node; the benchmark table in
§Benchmarks is the verified v0.1 gate.

## Highlights

- **MTP speculative decode** — one `soniva_step` returns 1–4 accepted tokens per round;
  committed tokens are the target's own greedy argmax (exact on realistic prompts).
- **HIP graphs** — the drafter chain (132 nodes/rank) and the M=4 verify pass
  (1099 nodes/rank) are captured once and replayed, so no per-token launch overhead.
- **Chunked prefill** — 256-token chunks, ~3.4× faster prefill than token-by-token.
- **Byte-level incremental detokenizer** — multi-byte UTF-8 never breaks mid-stream.
- **OpenAI-compatible** — works with the `openai` Python SDK and plain `curl`.

## Hardware requirements

| component | requirement |
| --- | --- |
| GPUs | **4× AMD Radeon AI PRO R9700 32 GB** (`gfx1201`, RDNA 4) — 128 GB total VRAM |
| Software | **ROCm 7.2.4**, Linux kernel 7.0.0-44, in-tree `amdgpu` |
| Interconnect | P2P across all 4 cards (measured 27.9 GB/s all pairs; Gen4 root ports under Gen5 cards is fine) |
| Power | 225 W cap per card sustained |
| CPU / RAM | EPYC 7532 (32C/64T) + 128 GB DDR4-3200 on the reference node; any modern host works |
| Disk | ~120 GB for the checkpoint |

The engine is tensor-parallel across exactly 4 ranks (one per GPU); it does not run on
1–3 cards.

## Model

`Qwen3.8-Flash-Next-FP8-W4G32-RDNA4` — a 48-layer hybrid decoder (36 gated-delta-net
linear-attention layers + 12 full-attention layers, 512 routed experts top-10, four
hyper-connection streams). Dense projections are **FP8 E4M3** with per-row scales; the
512 routed experts are **INT4 g32**. The native MTP drafter ships in the checkpoint
(`mtp.*` tensors). ~120 GB on disk.

## Quickstart

### Docker (recommended)

```bash
# build the image (compiles libsoniva_infer.so for gfx1201; no GPU needed to build)
docker build -t soniva-infer:0.1.0 .

# run — mount the checkpoint at /models and pass through the GPUs.
# Device passthrough only: never use --privileged (it grants the container the
# host's full device and capability set).
docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --shm-size=16g \
  -e SONIVA_API_KEY="${SONIVA_API_KEY:-}" \
  -p 127.0.0.1:8000:8000 \
  -v /path/to/Qwen3.8-Flash-Next-FP8-W4G32-RDNA4:/models \
  soniva-infer:0.1.0
```

The container binds `0.0.0.0` internally (so `-p` can reach it); the publish
address above is loopback-only. To expose it on a network, set `SONIVA_API_KEY`
and front it with a proxy/TLS terminator — an unauthenticated OpenAI-compatible
endpoint is an open inference proxy.

Server init takes ~115 s (loads the 120 GB checkpoint, converts to FP8, captures the
HIP graphs). Watch `curl http://127.0.0.1:8000/health` until `"status":"ok"`.

### From source (on the node)

```bash
# 1) build the C-ABI library from the locked engine source
cd engine
python3 make_libsoniva.py                       # regenerates libsoniva.hip (sha-asserted)
hipcc -O3 -std=c++17 --offload-arch=gfx1201 -fPIC -shared -I. \
      libsoniva.hip -o ../libsoniva_infer.so
cd ..

# 2) install and serve
python3 -m venv venv
venv/bin/pip install -e .
venv/bin/soniva-infer serve \
    --model-dir /path/to/Qwen3.8-Flash-Next-FP8-W4G32-RDNA4 \
    --lib ./libsoniva_infer.so \
    --host 127.0.0.1 --port 8000 --max-ctx 65536
```

`--host` defaults to `127.0.0.1`; pass `--host 0.0.0.0` only when you have set
`SONIVA_API_KEY` and a firewall/proxy in front. `--debug` enables `/debug/last`
(off by default; it echoes the last request's token ids).

## OpenAI SDK example

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key=os.environ.get("SONIVA_API_KEY", "local"),  # any value when auth is off
)

stream = client.chat.completions.create(
    model="Qwen3.8-Flash-Next-FP8-W4G32-RDNA4",
    messages=[{"role": "user", "content": "Explain tensor parallelism in one paragraph."}],
    max_tokens=256,
    temperature=0,          # greedy -> MTP speculative path
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

## curl example (SSE)

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${SONIVA_API_KEY:-local}" \
  -d '{
    "model": "Qwen3.8-Flash-Next-FP8-W4G32-RDNA4",
    "messages": [{"role": "user", "content": "Say hi in three words."}],
    "max_tokens": 32,
    "temperature": 0,
    "stream": true
  }'
```

Non-streaming: drop `"stream": true` and read `choices[0].message.content`.

## Security

- **Bind address.** `--host` defaults to `127.0.0.1`. The Docker image binds
  `0.0.0.0` inside the container so `-p` works; publish the port on loopback or
  front it with TLS.
- **Bearer auth (optional).** Set `SONIVA_API_KEY` to require
  `Authorization: Bearer <key>` on every route except `/health`. The comparison
  is constant-time. Unset means open; the CLI prints a warning on a
  non-loopback bind.
- **`/debug/last` is opt-in.** The route is registered only with `--debug`; it
  returns the last request's token ids and timing.
- **Input validation.** Prompt length and `max_tokens` are checked against ctx
  in the HTTP layer, again in the ctypes binding, and again in the C ABI, which
  also rejects out-of-vocabulary token ids, null pointers and non-finite
  sampling parameters. The engine never writes outside its KV cache: the M=4
  speculative verify pass needs four positions, so the last rounds near ctx fall
  back to single-token decode.
- **Chat templates are sandboxed.** A model-supplied `chat_template.jinja` runs
  in `jinja2.sandbox.ImmutableSandboxedEnvironment`, so a hostile checkpoint
  cannot reach Python internals.
- **Device passthrough, not `--privileged`.** The container needs only
  `/dev/kfd` and `/dev/dri` plus the `video` group.
- **Dependency audit.** `pip-audit` reports no advisories for the image's
  runtime venv: pip/setuptools are upgraded at build time and `tokenizers` is
  installed without its unused `huggingface-hub` dependency (whose `filelock`
  pin has advisories with no Python-3.10 fix). Re-run it with
  `docker run --rm --entrypoint bash soniva-infer:0.1.0 -c "python3 -m venv /tmp/a && /tmp/a/bin/pip install -q pip-audit && /tmp/a/bin/pip-audit --path /opt/venv/lib/python3.10/site-packages"`.
- **Residual risk.** The image runs as root inside the container (ROCm device
  access), and there is no per-request rate limit or request-size cap. Treat it
  as a single-tenant server behind a proxy.

## Benchmarks (v0.1 gate, reference 4× R9700 node)

Greedy streaming over HTTP/SSE, 3 runs per cell, `ignore_eos` with fixed output length.
`decode tok/s` = completion / (first-token → last) wall; TTFT is client-side.

| workload | max tokens | decode tok/s | round p50 | tokens/round | TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| chat-128 | 128 | **190.4** | 16.34 ms | 3.05 | 543 ms |
| code-128 | 128 | **206.6** | 16.24 ms | 3.31 | 326 ms |
| chat-64 | 64 | 139.9 | 16.30 ms | 2.28 | 542 ms |
| code-64 | 64 | 178.7 | 16.21 ms | 2.83 | 324 ms |
| chat-32 | 32 | 130.2 | 16.31 ms | 2.00 | 538 ms |
| code-32 | 32 | 140.7 | 16.21 ms | 2.20 | 323 ms |

Plain single-token decode (no speculation, same binary) is **~99 tok/s** at 128 tokens
(10.1 ms/token), so the 128-token speculative runs are a **1.92× / 2.09×** speedup.
**VRAM: 22.68 GB/card steady** (11.5 GB free on a 34.2 GB card), init 114.7 s.
Greedy identity is **exact vs plain decode on the official chat prompt (5/5 runs)**.

The 32/64-token runs are lower because the drafter's KV cache is cold at generation
start; 128-token generations amortize the warm-up (see Limitations).

## How it works

- **One serving thread** owns every ABI call (`hipSetDevice` is thread-local on ROCm);
  decode tokens are pushed into an `asyncio.Queue` and uvicorn only detokenizes and
  writes SSE frames.
- **Greedy (`temperature == 0`)**: `soniva_step` runs one speculative round —
  `mtp_chain3` (K=3 drafter, `GC` HIP graph) → `verify_pass` (M=4 target, `GV` HIP
  graph) → accept the longest matching draft prefix → return 1..4 token ids.
- **Sampled (`temperature > 0`)**: plain single-token decode with a host sampler
  (temperature / top-p / top-k / repetition penalty / seed).
- **Reset** clears KV, GDN state, conv/PLE rings, the MTP drafter cache and history
  between requests.

## Limitations

- **Single active stream.** Concurrent HTTP requests queue (an `asyncio.Semaphore(1)`);
  real concurrency needs multi-sequence KV, which the ABI does not expose.
- **Greedy exactness at marginal near-ties.** The M=4 verify kernels differ from the
  M=1 decode only by the MoE `k_down_idx` atomic order; on prompts with a near-tie the
  speculative output can flip vs the plain decode. Realistic prompts are exact.
- **32/64-token throughput < 150 tok/s** because the drafter KV is cold at generation
  start (the chunked prefill does not warm it). 128-token generations reach 190–207.
- **Sampled requests do not speculate** (the verify pass yields argmax only, so no
  exact rejection sampling).

## Layout

```
soniva_infer/     Python package: binding, tokenizer, server, cli
engine/           locked engine source + make_libsoniva.py + soniva_infer.h
tests/            hardening + C-ABI guard regression tests (no GPU needed)
pyproject.toml    package metadata (pip install -e .)
Dockerfile        ROCm 7.2.4 build + serve image
```

## License

Licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)).
Copyright 2026 Soniva Labs.

The quantized `Qwen3.8-Flash-Next` checkpoint this server serves is distributed under
its own upstream model license (the Qwen Community License); the Apache-2.0 grant above
covers the `soniva-infer` runtime and its engine source in this repository, not the model
weights.
