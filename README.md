# soniva-infer v0.4.2

An OpenAI-compatible streaming inference server for **Qwen3.8-Flash-Next** on a
**4× AMD Radeon AI PRO R9700** node, built on the locked `engine_fp8s` HIP engine.
It serves `/v1/chat/completions` and `/v1/completions` over SSE, and both greedy and
sampled decode run the engine's **MTP speculative loop** (K=3 drafter + M=4 target
verify) captured as **HIP graphs**, reaching **~214 tok/s** greedy and **209 tok/s**
exact sampled on 128-token code generations (133 tok/s sampled on prose chat).

v0.4.2 fixes a host thread-pool lost-wakeup deadlock in the v0.4.1 parallel host top-k
path: `snvht::Pool::run()` now publishes jobs under the condition-variable mutex and
re-notifies after a bounded wait, with **byte-identical device `.text`** (`82f63b7a…`),
no measurable lock overhead (**1.0007×** sampled chat / **1.0037×** sampled code round
p50) and the full v0.4.1 speedup preserved (**207.2 tok/s** sampled code).

v0.4.1 trims the sampled-spec residuals: the host logit transform is sharded across
a persistent 4-thread host pool (bit-identical distributions) and a verify round now
emits one batched SSE delta frame instead of one per token — `−0.65 ms/round` sampled
chat, `−0.86 ms/round` sampled code, with byte-identical device `.text` and greedy
round time unchanged.

v0.4.0 doubles down on prefill: WMMA expert kernels and a fused causal flash-prefill
attention kernel cut 64K TTFT from 224.2 s (v0.3.2) to **55.3 s** (>4×) and 128K TTFT
to **123.9 s**, with no measurable decode cost.

v0.2.2 fixes the greedy token-id defect found in 0.2.1: every cross-rank argmax site
now adds the vocab-shard offset `rank × VOCAB_L`, so greedy decode emits correct global
token ids and reaches EOS. Everything here is measured on a real 4× R9700 node; numbers
carry the experiment ledger they came from, and anything not yet verified is labelled.

### What changed in 0.4.2

- **Host thread-pool lost-wakeup fix (`engine/snv_hosttopk.inc`).**
  `snvht::Pool::run()` now holds `mu_` while publishing `fn_/ctx_/n_`, resetting
  `active_`, and incrementing `gen_`, closing the `std::condition_variable`
  lost-wakeup race in v0.4.1: a helper thread that evaluated its wait predicate
  false (`gen_ == seen`) just before the notify could be preempted before entering
  `pthread_cond_wait`, miss the wakeup, and sleep forever while the caller spun on
  `active_ < NW-1` (one core at 100 %, GPU idle, `active_jobs: 1`; a long-context
  sampled session stalled after 5,776 decoded tokens). `Pool::run()` publishes
  under the mutex, notifies after releasing it, and adds a 10 ms bounded-wait
  re-`notify_all()` safeguard (logged once) so a missed wake can never silently
  hang the engine again. `SPIN_ITERS` becomes a member with a `set_spin_iters()`
  test hook. Reproducer (`SPIN_ITERS=0`): pre-fix hangs in < 10 iterations,
  post-fix runs 5,000,000 iterations clean.
- **Condvar pool stress test (`engine/test_hosttopk.cpp`).**
  A 2 × 1,000,000-iteration stress test (condvar-forced `spin_iters=0` and the
  production `spin=60000` path) with a 2 s stall watchdog that fails the test
  instead of hanging, and per-shard completion counts checked every iteration;
  the 36 bit-identity cases are unchanged. `tests/test_backlog7.py` gains a
  structure test for the mutex publish/re-notify path (239/239 tests on the
  reference node).
- **Host-only, device `.text` unchanged.**
  Library md5 `32cf7ac6…` (sha256 `3c487558…`, 1 188 200 B; generated source
  `cab8934a…`, locked engine source `14538a1d…` untouched), +4096 B code-BO guard
  (text 401 808 → 405 904 B), 366 dynsyms / 29 `soniva_*` unchanged. Raw device
  `.text` 401 808 B sha256 **`82f63b7a…`** — byte-identical to v0.4.1 and v0.4.0;
  disassembly 127 functions / 71 664 instructions, 0 unknown/invalid, 111/111
  barrier pairs, 0 boundary / 0 scope-op violations; scratch dry-run 35/35, 0 fails.
- **No measurable lock overhead; Backlog #7 speedup preserved.**
  Interleaved A/B vs v0.4.1 (15 rows/arm/mode): greedy round p50 16.3760 → 16.3739 ms
  (0.9999 [0.9983, 1.0009]); sampled chat 16.7186 → 16.7299 ms (**1.0007**
  [0.9991, 1.0032]); sampled code 16.8517 → 16.9143 ms (**1.0037** [1.0014, 1.0103]).
  Interleaved A/B vs v0.4.0: sampled chat round p50 17.3368 → 16.7584 ms
  (**0.9666** [0.9628, 0.9677]); sampled code 17.7182 → 17.0674 ms (**0.9633**
  [0.9529, 0.9643], 195.27 → **207.23 tok/s**); greedy 16.3970 → 16.3899 ms (0.9996),
  first token identical `1206`. Live smoke: 2048-token sampled `finish=length`,
  798 rounds, round p50 16.74 ms, **151.4 tok/s**; SSE 256 tokens / 91 frames /
  `[DONE]` / no U+FFFD.
- Version strings, `pyproject.toml` and the FastAPI app report `0.4.2`.

### What changed in 0.4.1

- **Parallel host top-k for the sampled path (`engine/snv_hosttopk.inc`,
  `snv_build_dist()`).** Each verify round on the `temperature > 0` rejection-sampling
  path builds up to 7 distributions (1 pending + 3 draft `q` + up to 4 target `p`
  rows), and every `snv_build_dist()` scans all 248 320 logits with a scan + min-heap
  of the K best — the dominant host cost of the round (`qb 0.54 + pb 0.51 ms/round`
  at baseline). The scan now runs on `snvht::NW = 4` vocabulary shards
  (`VOCAB / 4 = 62 080` logits each) on a persistent 4-thread host pool (the calling
  thread is worker 0; helpers spin briefly between jobs, ~1.5 µs wake). Every shard
  runs the *same* scan + min-heap comparator as the serial sampler and returns its
  top-K sorted under the same `(logit desc, id asc)` total order; the k-way merge of
  the 4 sorted lists reproduces the serial top-K **bit-for-bit** (any element outside
  its shard's top-K has ≥ K better elements in that shard, so it cannot be in the
  global top-K), and softmax / top-p nucleus / normalisation stay unchanged on the
  merged K list. `SONIVA_HOST_PARALLEL=0` restores the serial scan for A/B.
  Result: **3.5× faster host transforms** in the standalone harness (0.254 → 0.072
  ms/distribution; 36 adversarial/random cases bit-identical to serial and to
  `std::partial_sort`), `qb 0.54 → 0.18 ms` and `pb 0.51 → 0.20 ms` per round in the
  engine. Interleaved A/B (b1,c1,b2,c2,b3,c3; 15 rows/arm): sampled chat round p50
  **17.357 → 16.706 ms** (ratio 0.9625, 95 % CI [0.9588, 0.9678], **−0.65 ms**),
  ITL p50 8.656 → 8.316 ms; sampled code round p50 **17.686 → 16.829 ms** (0.9516
  [0.9487, 0.9536], **−0.86 ms**), ITL p50 4.465 → 4.242 ms, decode **195.2 →
  209.4 tok/s** (1.0728 [1.0308, 1.1133]). Greedy round p50 **16.3678 → 16.3681 ms**
  (1.0000 [0.9989, 1.0016]), first token identical; device `.text` byte-identical to
  the v0.4.0 library (401 808 B, sha256 `82f63b7a…`). Distribution gate: 750
  requests/arm across 5 `(temperature, top_p, top_k)` configs, TV 0.0000–0.0323,
  permutation p 0.87–1.00. `K > 8192` and the `top_k == 0, top_p == 1` full-vocab
  branch stay on the serial path.
- **Round-batched SSE (`SONIVA_SSE_BATCH`, default `1`).** A speculative verify round
  accepts 1–4 tokens at one timestamp; the binding now reports the round once
  (`on_round(kept_ids, ts)`) and the server emits **one content delta frame per
  round** instead of one per token. On a 64-token sampled stream (29 rounds) frames
  drop **67 → 32** (content frames 64 → 29, **1.00 vs 2.21 per round**). The batched
  text is detokenized token-by-token through the incremental UTF-8 stream
  (multi-byte characters split across tokens or rounds never emit U+FFFD), the
  stop-string hold is applied once to the whole batched delta (a stop sequence
  spanning a round boundary is trimmed with no leak), tool-call deltas still
  reassemble to the same JSON/`finish_reason: "tool_calls"`, the `usage` chunk and
  `[DONE]` framing are unchanged, and content is byte-identical between the batched
  and per-token paths. `SONIVA_SSE_BATCH=0` restores per-token frames; `/health` and
  the request metrics gain `sse_batch`.
- **Tests:** `tests/test_backlog7.py` adds 17 tests (engine structure, C++ harness
  compile+run bit-identity, binding `on_round` incl. EOS/`max_tokens` trimming,
  SSE per-round frames, the `SONIVA_SSE_BATCH=0` hatch, multi-byte UTF-8, stop
  trimming across a batched round, tool-call deltas, usage chunk, the completions
  route and the legacy stub-engine path) → **238/238** on the reference node
  (221 + 17). Guarded build: library md5 `dc1ac862…` (sha256 `a936c5fe…`,
  1 187 664 B), +4096 B code-BO guard, 29 `soniva_*` exports unchanged, locked
  engine source `14538a1d…` untouched.
- Version strings, `pyproject.toml` and the FastAPI app report `0.4.1`.

### What changed in 0.4.0

- **WMMA MoE prefill (`snv_gate_up_wmma` / `snv_down_wmma`, `SONIVA_PREFILL_OPT`).**
  The legacy expert kernels ran one 256-thread block per expert with a 40 KB static
  LDS x-tile (1 block/CU) and re-read the expert weight slice per 8-token group, so
  the hottest bucket serialised up to 23 weight passes in one block. The new kernels
  use 16×16×16 fp16 WMMA fragments (f32 accumulate), fold the g32 scale into the fp16
  weight, pad K tiles to **LD=72** LDS stride (measured bank-conflict sweet spot),
  and split rows/M-tiles across blocks. `gate_up + down` drops **8.70 → 0.76
  ms/layer** (**11.5×**, profile over 48 layers; `gate_up` alone sits at its
  weight-traffic floor), which also collapses the rank skew the MoE AllReduce
  barrier was absorbing: `ar_moe` goes **3.2–4.5 → 0.64 ms/layer** (`flag+sum` spin
  wait 2.777 ms mean → 0.101 ms). `snv_ar_sum` now takes the local partial pointer
  directly and skips the self rank, and `ar_chunk` drops the self D2D copy.
  Prefill A/B vs 0.3.2 (interleaved, n=3/arm/length): **3.83×** at 4K (12.11 →
  3.25 s TTFT), **3.44×** at 16K (47.69 → 14.03 s), **2.40×** at 64K (224.23 →
  93.61 s). Control arm (`SONIVA_PREFILL_OPT=0`, 16K) is 1.0005× base, so the delta
  is the kernel path. First token identical at all three lengths.
- **Fused causal prefill attention (`snv_attn_flash_c`, `SONIVA_FLASH_PREFILL`).**
  Prefill attention materialised `S` (f32) and `P` (bf16) in global memory through
  three kernels (`scores → softmax → pv`) whose traffic grew O(n²); after 0.4.0's
  MoE win that quadratic was **50.9 s of the 93.41 s** 64K prefill. A single
  online-softmax kernel over 64-position K/V tiles keeps Q in LDS, streams K/V,
  holds the running max/denominator/scaled accumulator in f32 (rescaled only when a
  row max advances), and writes the epilogue `acc/l · sigmoid(gate)` → bf16. Blocks
  past the causal edge are skipped and partial tail tiles are zero-padded in LDS.
  Result: 64K TTFT **93.61 → 55.3 s** (1.76× vs Sprint B; **4.05× vs v0.3.2**),
  128K TTFT **299.0 → 123.9 s** (2.41×), 16K TTFT 13.94 → 12.62 s (1.11×), and the
  quadratic term shrinks 7.3× (`T(n) = 0.731 ms·n + 1.62e-9 s·n²`). Standalone
  kernel A/B (identical inputs, C=256, kvlen 64K): 10.51 → 3.55 ms (2.96×, 9.8 →
  29.0 TFLOPS); fused vs legacy relL2 0.0022–0.0032, max abs diff ≤ 1 bf16 ulp.
  `SONIVA_FLASH_PREFILL=0` restores the legacy three-kernel path (control arm =
  base, 1.003× at 16K / 1.005× at 64K). Decode is flat: greedy round p50 1.0003×,
  sampled 0.984×, sampled-code 0.978× (tok/s ratios 1.017 / 0.995 / 1.022, CIs
  include 1.0).
- **Memory and telemetry.** With fused prefill attention the library allocates
  neither the resident S/P score buffer (**−151 MB/rank** static) nor the transient
  one (**−2 GiB/rank** at 256K); `score_ensure`/`score_release` become no-ops on
  that path. Measured peak VRAM drops 0.76 GB at 64K and 1.36 GB at 128K. `/health`
  gains `vram.flash_prefill` and reports `vram.score_cache_tokens: 0` on the fused
  path; admission's transient-score-bytes estimate is 0 there too, so the VRAM
  floor and reservation accounting no longer bill score scratch.
- **Tests:** `tests/test_flash_prefill.py` adds 8 structural / gating / ABI tests
  and `tests/test_sprint_b.py` adds 7 → **221/221** on the reference node
  (206 + 7 + 8). Guarded build: library md5 `a03e3b0c…` (sha256 `981c51d0…`,
  1 177 624 B), +4096 B code-BO guard, 29 `soniva_*` exports unchanged, locked
  engine source `14538a1d…` untouched.
- Version strings, `pyproject.toml` and the FastAPI app report `0.4.0`.

### What changed in 0.3.2

- **Queued-TTFT bounds.** `SONIVA_QUEUE_TIMEOUT_S` (default `180` s; `0`
  disables) caps how long a request may wait at the admission gate: a waiter
  that cannot be admitted in time is removed from the FIFO cleanly — the next
  waiter becomes the head, so strict FIFO is preserved and no later arrival
  jumps — and the client receives an OpenAI-format **HTTP 503 `queue_timeout`**
  with `Retry-After`. A live VRAM-floor guard (`SONIVA_VRAM_FLOOR_GB`, default
  `1.0` GiB/card; `0` disables) reads amdgpu sysfs free VRAM per card and
  refuses **HTTP 503 `insufficient_vram`** before prefill when free VRAM is
  below the floor plus this prompt's transient score scratch plus the per-rank
  marginal session reservation (checked at arrival and again after queue
  admission).
- **Interruptible prefill on disconnect.** `prun_step` consumes the engine
  cancel flag at each chunk boundary (`exchange(false)`), so a client that
  disconnects mid-prefill aborts at the next chunk, drops the resumable run,
  resets the partial KV/GDN state and reports the partial prefilled count.
  The serving layer's auth middleware is now a pure-ASGI `_AuthMiddleware`
  instead of Starlette `BaseHTTPMiddleware`: the decorator wrapped the ASGI
  `receive` channel so `request.is_disconnected()` always returned False and
  the 50 ms disconnect watcher never fired in production (a 70,012-token
  prefill ran 220.9 s to completion after the client socket closed at 2.0 s).
  With the pure-ASGI middleware the same prompt is cancelled 0.25 s after the
  socket closes and GPU power drops from 146 W to idle in 0.506 s.
- **Hang-class hardening.** `AR_SPIN_LIMIT` expiry is no longer silent: the
  cross-rank AllReduce kernels increment `g_ar_fail` on spin-limit expiry, and
  the host checks it after every prefill chunk and after any decode round
  slower than 50 ms, aborting that single request with the new ABI code
  **`SONIVA_E_AR_TIMEOUT` (`rc = -10`)** and resetting its sequence state
  instead of continuing with a partial sum or wedging a rank. A `g_score_busy`
  guard rejects overlapping prefill chunks on the shared S/P score buffer and
  validates the row stride before each chunk; `score_release()` refuses to free
  or reset the transient score buffer while a suspended run still owns it.
- **Telemetry.** `/health` gains `queue_timeout_s`, `queue_wait_ms`
  (`last` / `max` / `n`), `refused_reasons`, and
  `vram` (`free_bytes` / `floor_bytes` / `score_cache_tokens`); every request
  journal line carries `queue=%.0fms`, admission refusals log a structured
  `admission refused: code=…` warning, and admission-time refusals no longer
  run turn metrics or bump `errored`.
- **Tests:** `tests/test_sprint_a.py` adds 13 tests (FIFO queue-timeout,
  VRAM-floor refusal, mid-prefill disconnect abort with clean `/health`,
  binding prefill abort, AR_SPIN_LIMIT propagation, pure-ASGI middleware
  regression) → **206/206** on the reference node (193 + 13).
- Version strings, `pyproject.toml` and the FastAPI app report `0.3.2`.
  Library md5 `fca133e9…` (guarded build; generated source `ad8a535e…`,
  locked engine source `14538a1d…` untouched).

### What changed in 0.3.1

- **`AdmissionGate` cancellation-race fix (Python only, no engine change).**
  Two paths could leave a ghost admission grant held after a client abandoned a
  request while queued: a waiter whose future was already cancelled could still be
  popped and granted (pinning `STATE.active_keys` and `STATE.reserved_bytes`), and
  a client disconnect was only noticed after admission, leaving the dead waiter at
  the FIFO head. `_pump()` now drops any waiter whose future is done/cancelled
  before planning eviction or touching accounting; `acquire()` releases any grant
  created in the same-tick cancellation race; and the serving layer starts the
  disconnect watcher before `gate.acquire(...)`, canceling the queued waiter's
  future immediately when the client leaves. A leaked grant on session key
  `...re20842aadfe4` was the root cause of the 2026-12-17 long-context hang.
- **Tests: `tests/test_lifecycle.py`** adds 2 regressions (same-tick
  cancel/release race and FIFO-head disconnect) → **193/193**.
- Version strings, `pyproject.toml` and the FastAPI app report `0.3.1`.
  `libsoniva_infer.so` is untouched (`1305c71e0b02473b10b8f707e911e435`).

### What changed in 0.3.0

- **Guarded kernel build and verification pipeline (OPT-HOST-05, DEAD-05, DEAD-02).**
  `engine/build_guarded.py` builds `libsoniva_infer.so` in a staging directory and adds
  a **+4096 B executable guard** to the gfx1201 code object (`engine/code_bo.py`): the
  I$ prefetcher fetches past `s_endpgm`, so the guard fills the page gap after `.text`
  with `s_code_end` (`0xBF9F0000`) and grows the RX segment without moving any vaddr.
  The build asserts the embedded `.hip_fatbin` round-trips to the padded `.bin` and
  compares device `.text` and exported symbols against a baseline `.so`.
  `engine/verify_bins.py` is the static disassembly gate: **0 unknown/invalid
  instructions**, every `s_barrier_signal` paired 1:1 with a barrier wait preceded by a
  full wait, no partial load-counter wait carrying an ordering contract, and
  system-scope release/acquire ops present in the cross-rank kernels (67 642
  instructions, 107/107 barrier pairs, 0 boundary violations on this build).
  `engine/snv_dryrun.hip` is a scratch-VRAM dry run: it loads the guarded `.bin`,
  resolves all 32 `snv::` kernels, launches them on a zero-filled arena under a strict
  host fence timeout (default 1000 ms; `--selftest-timeout` proves the fence fires and
  exits non-zero on fault or timeout). Guarded build: library md5 `1305c71e…` (sha256
  `76d9defc…`, 1 134 360 B), device `.text` `5a0f2514…` identical to the unguarded
  baseline, 344 dynsyms / 29 `soniva_*`. No performance claim — the device machine code
  is unchanged (A/B round ratios 0.999–1.003, CIs include 1).
- **Exact speculative rejection sampling for `temperature > 0` (OPT-SPEC-01).**
  Sampled requests now run the same M=4 target verify pass the greedy path uses, with
  the drafter's logits giving the draft distribution `q` and the verify logits the
  target `p` under the identical transform (temperature / top-p / top-k / repetition
  penalty). A draft is accepted with probability `min(1, p(x)/q(x))`; the first
  rejection draws from `norm(max(0, p − q))`, and if all 3 drafts are accepted a bonus
  token is drawn from the 4th verify row — exact for any `q`. Measured against the
  deployed library (interleaved, 3 launches per arm, 15 rows/cell): **2.07× sampled
  code decode** (94.2 → 194.9 tok/s; 2.05× vs the same library's `SONIVA_SPEC_SAMPLED=0`
  plain M=1 control, 95% CI [2.03, 2.07]) and **1.37× sampled chat decode** (94.1 →
  128.8 tok/s; 1.36× vs control, CI [1.33, 1.45]). Round p50 18.1 / 17.6 ms
  (tokens/round 3.49 code, 2.26 chat); greedy round unchanged (ratios 1.001 / 0.999).
  Distribution gate: 1 400 samples per arm across 5 sampling configs showed no token-2
  distribution outside the 20 000-rep permutation null. `top_k == 0` with
  `0 < top_p < 1` stays on the plain path (a full-vocab sort per distribution would be
  slower), and `SONIVA_SPEC_SAMPLED=0` restores plain M=1 sampling.
  `soniva_step_rewind` also restores the premix of row `keep-1` after a truncated round
  (stale drafter context — greedy included). No device kernel changed.
- **Tests: `tests/test_spec_sampled.py`** adds 4 serving-layer tests (multi-token
  sampled rounds split/reported, `max_tokens` overshoot rewind, EOS mid-round rewind,
  seed only on the first round) and 2 C-ABI guard tests → **191/191**.
- Version strings, `pyproject.toml` and the FastAPI app report `0.3.0`.

### What changed in 0.2.6

- **Idle-TTL session sweeper.** Stale sessions never expired on their own: after
  41 h uptime the reference node's `/health` showed **16/16 session slots pinned**
  (27.13 / 27.92 GB host RAM, 6.78 / 6.98 GB VRAM KV), including two-day-old
  smoke-test sessions. A background asyncio task (started/stopped in the FastAPI
  lifespan) now destroys any session whose `last_used` exceeds
  **`SONIVA_SESSION_IDLE_TTL_S`** (default `1800` s / 30 min; `0` disables) on an
  interval of **`SONIVA_SESSION_SWEEP_INTERVAL_S`** (default `60` s), freeing both
  its VRAM KV slot and its host-RAM pool bytes. A session with a request in flight,
  queued at the admission gate, or already selected as an eviction victim is never
  swept. Engine sessions the table lost track of (a cancelled first-turn request
  leaves its library session behind) are reclaimed after two quiet idle sweeps.
  `/health` gains `sessions.idle_ttl_s` and `sessions.swept`.
- **Client-disconnect cancellation.** Closing a client tab during a long
  prefill/decode used to leave an orphaned `inflight: 1 / active_jobs: 1` job
  holding the GPUs at 100 % (`cancelled: 0`): the library's cooperative
  `soniva_cancel` flag only reaches prefill (`SONIVA_REQ_STEP` never checks it),
  and the binding's decode loop never looked at the job's cancel event. The decode
  loop now stops at the next round boundary when the request's event is set, and
  `SonivaEngine.cancel_job(event)` raises the library flag only when the cancelled
  request is the sole in-flight prefill — under concurrency the global flag could
  abort *another* request's prefill slice. On the server side, SSE `GeneratorExit`,
  uvicorn task cancellation and the 50 ms `is_disconnected` poller all abort the
  engine job, release the admission grant on the same tick and count `cancelled`,
  with `inflight` / `active_jobs` / `reserved_bytes` returning to 0. Both SSE
  routes close the generation iterator deterministically (`await agen.aclose()`)
  on disconnect instead of waiting for GC.
- Version strings, `pyproject.toml` and the FastAPI app report `0.2.6`. Python only —
  `libsoniva_infer.so` and the engine source are untouched.

### What changed in 0.2.5

- **Reservation-first admission (`OPT-SERVE-02`).** The server computes a request's
  KV/session reservation at arrival — `prompt_tokens + effective max_tokens`, billed at
  the library's doubling bucket geometry (8192…262144 tokens) — *before* any eviction
  or prefill. A prompt that extends an existing session slot is charged only the
  growth between the old and new bucket (the reused prefix is already in the pool).
  - **Refuse up front, OpenAI-shaped.** An over-`--ctx` reservation answers **HTTP 400**
    (`"code": "context_length_exceeded"`); a reservation larger than the whole KV pool
    answers **HTTP 503** (`"code": "insufficient_kv_pool"`). Both are refused before any
    live session is evicted and before the engine is touched. `max_tokens` near the
    window is clamped to `ctx − prompt_tokens`, so `prompt + max_tokens` never exceeds
    `ctx`.
  - **No premature eviction.** Victims (tiny/cold first, never a session with a request
    in flight) are *planned*; they are destroyed only once the reservation is certain to
    fit the pool budget and session count after that eviction. A request that cannot
    fit yet waits instead of evicting.
  - **Strict FIFO queue.** The admission gate admits waiters in arrival order; a head
    waiter that cannot fit (or whose session already has a request in flight) blocks
    later arrivals instead of being skipped, so small requests cannot starve a large
    one. One request per engine session key at a time — two concurrent jobs on one
    session would reset each other's KV/decoder state.
  - **`rc=-4` (`SONIVA_E_NO_PREFILL`) fixed.** A prompt identical to the session's
    stored history comes back from `soniva_prefill_begin` as fully reused with no
    resumable run; the binding now sends it straight to decode instead of calling a
    prefill slice on a missing run (measured on the live journal: a 255 373-token
    re-sent prompt failed with `soniva_prefill_slice rc=-4`, 2026-12-16).
  - Metrics rows gain `reservation_tokens`, `reservation_bytes`,
    `reservation_marginal_bytes` and `reused_slot`; `/health` gains `refused` and
    `sessions.reserved_bytes`.
- **Session-slot isolation (bundled from the 2026-12-14 Python-only fix).** One engine
  session per caller key let a ~500-token auto-title/summary call overwrite the slot of
  a 100k-token thread sharing the same credential (measured: the next main turn
  reported `cache_hit_tokens: 0` and an 827.7 s TTFT). Without an explicit
  `X-Session-ID` the key is now `<base>#<tag>`: `base` is `user:…` / `key:<sha16>` /
  `anon`, `tag` a 12-hex hash of the conversation root (first system message, first
  user message, tool schema). A prompt binds to an existing slot only when that slot's
  whole history is a prefix of it and the head fingerprint (first `min(hist_len, 2048)`
  tokens) matches, so a shorter unrelated call can never truncate a long slot. Eviction
  ranks tiny-before-long and cold-before-hot (`SONIVA_SESSION_HOT_S`, default 900 s).
  `journalctl` keeps `user=<base>` and adds `slot=<tag>`.
- Version strings, `pyproject.toml` and the FastAPI app report `0.2.5`. Python only —
  `libsoniva_infer.so` and the engine source are untouched.

### What changed in 0.2.4

- **Output cap fixed for clients that send neither field.** The cap was read with
  `max_completion_tokens or max_tokens`, falling back to `512`; a harness that sends
  neither stopped every request at `gen=512` with `finish_reason: "length"`.
  `max_completion_tokens` now wins when present (explicit `None` checks, so a supplied
  `0` is a 400 instead of silently falling through to `max_tokens`), and the no-cap
  default is **16384** (`SONIVA_DEFAULT_MAX_TOKENS`), clamped to `ctx − prompt`.
  Measured live: `max_completion_tokens: 520` → `gen 520`; `8` with `max_tokens: 512`
  → `gen 8`; no cap → `gen 2807, stop`.
- Version strings, `pyproject.toml` and the FastAPI app report `0.2.4`. Python only —
  `libsoniva_infer.so` and the engine source are untouched.

### What changed in 0.2.3

- **Qwen XML tool calls are parsed into OpenAI `tool_calls`**, in both the JSON body
  and the SSE delta stream, with `finish_reason: "tool_calls"`. Qwen3.8's template
  tells the model to emit `<tool_call><function=NAME><parameter=KEY>value</parameter>
  </function></tool_call>`; `soniva_infer/toolcall.py` turns that into
  `{"id", "type", "function": {"name", "arguments"}}` with `arguments` as a JSON
  string, which is the wire shape OpenAI clients (and the Qwen template itself, see
  *Tool calls*) expect. **Python only — `libsoniva_infer.so` and the engine source
  are untouched.**
- Parsing is on when the request carries `tools` and `tool_choice` is not `"none"`;
  `soniva.parse_tool_calls: true|false` overrides it for clients that put the tool
  definitions in the prompt instead. Without `tools` the response is byte-identical
  to 0.2.2.
- Streaming and non-streaming run the **same parser**, so a char-by-char feed and a
  whole-generation parse produce identical content and identical calls (fuzz-tested
  over 300 adversarial marker permutations, plus explicit mid-tag splits). A call's
  deltas are emitted together when `</function>` closes it — a call truncated by a
  length stop is returned as content, never as a partial `tool_calls` entry with
  unparseable arguments.
- **Arguments are schema-coerced.** The XML carries every value as text; the parser
  reads the request's `tools[*].function.parameters.properties` and emits `integer`,
  `number`, `boolean`, `array`, `object` and `null` values as their JSON types
  (`{"timeout": 30}` not `{"timeout": "30"}`), falling back to the raw string on a
  parse error or type mismatch. `anyOf`/`oneOf`/union schemas resolve to their first
  declared type. Tools without a `properties` mapping keep string values.
- A calls-only turn carries `"content": null` (OpenAI's shape), not `""`.
- Re-sent assistant turns are normalised: `function.arguments` JSON strings are
  parsed back into mappings before rendering, because the template iterates
  `tool_call.arguments|items` and would fail on a string.
- Version strings, `pyproject.toml` and the FastAPI app all report `0.2.3`;
  `/health` advertises `"tool_calls": true`.

### What changed in 0.2.2

- **Greedy decode emitted wrong token ids; fixed.** `VOCAB` is 248320 split into four
  contiguous 62080-token shards, so a rank's local argmax index `i` is global id
  `rank × 62080 + i`. The three cross-rank argmax sites in the locked decode kernels
  (`step()`'s host tail, `k_oneshot_argmax`, `k_oneshot_argmax_m4`) returned `i`
  without the offset, so any greedy token whose argmax fell outside rank 0's shard was
  a different, plausible-looking token; greedy then collapsed into repetition and never
  emitted EOS. The fix is a **three-site asserted surgery in `make_libsoniva.py`**
  (`apply_argmax_shard_offset`) plus the fourth site in our own `snv_body.inc`
  (chunked-prefill tail); the locked engine source is untouched (sha `14538a1d…`).
  Each device site now tracks the winning rank and writes `local + rank × VOCAB_L`,
  and ties break on the global id instead of the per-shard local id.
- Measured on the reference node, same prompts, `temperature: 0`, 256 tokens:
  **6/6 clean EOS stops and 0/6 loops** on each of `chain3` (MTP), `chain0` (no
  drafter) and `SONIVA_MTP=0` (plain M=1), against **6/6 loops** on the unchanged
  0.2.1 library (max 8-gram repeat 13–214, never EOS, 0 ids ≥ 62080). Greedy ids now
  include tokens ≥ 62080 (e.g. 242476 ` Eiff`), and agree with the host full-vocab
  argmax (temperature 1e-4) over the whole short-prompt output.
- B=1 round cost is unchanged: 11 × 128-token greedy, median round p50 **16.37 ms**
  (bandwidth prose), **16.41 ms** (code, 3.54 tok/round, **214.7 tok/s**), **16.47 ms**
  (chat, 2.06 tok/round). The M=1 and M=4-only paths measure 10.2 ms and 13.9 ms,
  the same as 0.2.1. Accept length is content-dependent — the pre-fix 2.9–3.05 on chat
  was an artifact of the degenerate loop (the 0.2.1 control on the same prompt now
  shows 2.03–3.0 depending on how degenerate each run got).
- Version strings, `pyproject.toml` and the FastAPI app all report `0.2.2`.

### What changed in 0.2.1

- **Engine failures are no longer reported as a clean stop.** A job the engine thread
  aborted — a missing ABI symbol after a Python/lib mismatch, a HIP failure, a bad
  session handle — used to reach the client as HTTP 200 with
  `finish_reason: "stop"`, `completion_tokens: 0` and `token_ids: []`,
  indistinguishable from the model emitting EOS on token 0. It now answers **HTTP
  500** with a sanitised body (`{"error": {"type": "engine_error", "message": …}}`):
  exception class plus message, absolute paths and tracebacks stripped, capped at
  300 chars. A stream that fails *after* tokens have gone out ends with
  `finish_reason: "error"` instead. `/health` gained an `errored` counter.
  Regression tests: 6 (sanitiser, `_finish` classification, and an end-to-end
  500 for `/v1/chat/completions` non-stream, stream and `/v1/completions`).
- **Greedy repetition loop: root cause identified here, fixed in 0.2.2.** At
  `temperature: 0` short prompts degenerated into repeated fragments and never emitted
  EOS. The defect was **not** the drafter, the M=4 verify commit or EOS handling: it
  reproduced with the drafter chain disabled and with MTP off entirely, while the
  host-sampler path (any `temperature > 0`) was clean. The cause was the missing
  vocab-shard offset in the cross-rank argmax (see *What changed in 0.2.2*).
  Attribution and fix ledger: internal lab repo, experiments
  `2026-12-13-greedy-mtp-eos-attribution` and `2026-12-14-greedy-argmax-offset-fix`.

### What changed in 0.2.0 (vs the v0.1.0 security-audited release)

- **`chat_template_kwargs` no longer 500s on `enable_thinking`.** The route passed
  `enable_thinking` explicitly *and* forwarded the copy from `chat_template_kwargs`,
  so `{"enable_thinking": false}` raised `TypeError: got multiple values for keyword
  argument`. The top-level field now wins, the kwargs copy is consumed, and the
  duplicate can no longer reach `render_chat` (7 regression tests).
- **`reasoning_content` splitting actually fires with thinking on.** This
  checkpoint's chat template already opens the block in the *generation prompt*
  (`<|im_start|>assistant\n\n\n<think>\n`), so the stream only ever carries the
  closing `</think>`. The splitter now starts in think state when the rendered
  prompt ends with the opening marker, so reasoning lands in `reasoning_content`
  instead of leaking into `content` (measured: `reasoning_chars` 113 on a 2+2 turn).
- Version strings, `pyproject.toml` and the FastAPI app all report `0.2.0`.

## Highlights

- **Interleaved decode** — a deep prefill no longer blocks the queue. Measured on
  9 concurrent sessions with one ~64K cold prefill: the worst stall any decoding
  user saw *during* that prefill was **368.9 ms**, against 273 s in v0.2a.
- **FP8 KV pool in VRAM** — 26 KV tensors stored E4M3 with one fp32 scale per
  (token, tensor) row, 6 760 B/token/rank, grown lazily so idle VRAM is unchanged.
  Session state swaps D2D: **3.5 ms at 9K tokens** (was 26.5–27.5 ms over PCIe).
- **`reasoning_content` split** — `<think>…</think>` is returned as an OpenAI-style
  `reasoning_content` delta, so thinking-on clients keep the prefix cache instead of
  cold-prefilling every turn.
- **MTP speculative decode** — one `soniva_step` returns 1–4 accepted tokens per round;
  committed tokens are the target's own greedy argmax (exact on realistic prompts).
- **HIP graphs** — the drafter chain (132 nodes/rank) and the M=4 verify pass
  (1099 nodes/rank) are captured once and replayed, so no per-token launch overhead.
- **Chunked prefill** — 256-token chunks, ~3.4× faster prefill than token-by-token.
- **Byte-level incremental detokenizer** — multi-byte UTF-8 never breaks mid-stream.
- **Bounded admission and clean shutdown** — `--max-queue` returns HTTP 429 under
  load; admission is reservation-first (refuse what can never fit up front, FIFO
  queueing, eviction only when the reservation is known to fit, one request per session
  at a time); SIGTERM cancels in-flight prefills and joins the engine thread, so a
  restart never inherits a working set still held by a dying prefill.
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

## Multi-user sessions

One **session** is one user's conversation state: target KV, drafter KV, the 36 GDN
layers' recurrent state, the conv/PLE rings, the decode residual carriers and the
token history. The decode graphs bake those pointers at capture time, so exactly one
session occupies the graph-captured bf16 working set (the *hot* session); every other
session's state lives in **VRAM**, in a per-session region sized to its position, not
to `ctx`.

A request selects its session by `X-Session-ID`, the OpenAI `user` field, or a hash
of the bearer key (in that order). Without an explicit `X-Session-ID` the key is
`<base>#<tag>`, where `tag` hashes the conversation root (first system message,
first user message, tool schema): a main thread keeps one key across turns while an
interleaved utility call from the same credential hashes elsewhere and gets its own
slot. A prompt is bound to an existing slot only when that slot's whole history is
a prefix of it and the head fingerprint matches, so a shorter unrelated call can
never truncate a long thread.

Admission is **reservation-first**: at arrival the server computes the session's
post-turn footprint (`prompt_tokens + effective max_tokens`, billed at the
library's doubling bucket and net of any prefix-reusing slot) and either refuses it
(HTTP 400 over `ctx`, HTTP 503 over the KV-pool budget — OpenAI error shape, before
any eviction), queues it in strict FIFO order, or plans the minimal tiny/cold-first
eviction and admits it. Victims are destroyed only once the reservation is certain
to fit; a session with a request in flight is never evicted, and a session runs at
most one request at a time.

A background sweeper destroys any session left idle beyond `SONIVA_SESSION_IDLE_TTL_S`
(default 1800 s, `0` disables), freeing its VRAM region and host-RAM pool bytes; a
session with a request in flight or queued at admission is never swept, and the
counters show up as `sessions.idle_ttl_s` / `sessions.swept` in `/health`. A client
that disconnects (SSE close, aborted request) has its engine job stopped at the next
decode round / prefill chunk, its admission grant released immediately, and the turn
counted under `cancelled`; a request that cannot be admitted within
`SONIVA_QUEUE_TIMEOUT_S` leaves the FIFO cleanly with HTTP 503 `queue_timeout`.

On a request the server:

1. binds the user's session — quantising the previously hot one into its pool region
   and dequantising this one back into the working set, plus a D2D copy of the
   143.6 MB/rank fixed GDN/PLE state;
2. prefills only the **longest common prefix** with the stored history
   (`ids[lcp:]`, starting at `base = lcp`), which is the same arithmetic as a cold
   prefill — the GDN state continues, nothing is recomputed;
3. decodes, then leaves the state in place for the next turn.

A prompt that is *not* an extension of the stored history (edited conversation, new
topic) triggers a cold prefill.

**FP8 is a storage format here, not a decode format.** The locked `attn_splitk` reads
bf16 `uint16` pairs inside the verify graph, so decode still reads the bf16 working
set; the pool only compresses what sits *outside* it. Per-session cost, per rank:
**6 760 B/token** (26 KV tensors: 24 target + the drafter's 2, each 256 E4M3 bytes
plus a 4-byte row scale) plus **143.6 MB fixed**. Across 4 ranks: 16K tokens →
0.43 GB, 128K → 3.5 GB, 256K → 7.0 GB of pool budget. The budget is
`--kv-pool-gb` GiB **per card** (default 5.0); regions grow by doubling from 8192
tokens, so idle VRAM is unchanged until sessions actually grow.

VRAM is 23.62 GiB/card idle at 262144 (weights 20.31 + bf16 working KV 3.00 +
drafter 0.25 + score cache 0.15), 25.98 GiB/card sampled peak during a 9-session run
with a ~64K prefill, and 59 MB/card after shutdown.

Measured on the reference 4× R9700 node (`libsoniva_infer.so` `3764348e…`; ledgers in
the lab repo):

| metric | v0.2a | v0.2b |
| --- | ---: | ---: |
| state swap, 33 ↔ 9 028 tokens | 26.5–27.5 ms | **3.5 ms** |
| state swap, ~36K ↔ 9K | ~70 ms | **4.8 ms** |
| cached turn at 9 051 tokens, TTFT | 178 ms | **16.7 ms** |
| cold turn at 9 051 tokens, TTFT | 26 147 ms | 26 147 ms |
| FP8 KV round-trip, per-row cosine | — | **0.99963–0.99966** |
| 9-session gate, worst stall inside a ~64K prefill | 273 s | **368.9 ms** |

Two things to know:

- **Thinking mode now round-trips cleanly.** `<think>…</think>` is split into
  `reasoning_content`; a client that sends both `content` and `reasoning_content`
  back reproduces the generated prefix and keeps the cache. `enable_thinking: false`
  also works. `/v1/completions` returns raw text.
- **KV growth is a one-off spike.** A session's pool region doubles from an
  8 192-token first bucket, so the turn where a session first crosses 8 192 tokens
  pays a single device allocation (much cheaper than the old 894 ms pinned-host
  allocation). It happens once per session.

## Quickstart

### Docker (recommended)

```bash
# build the image (compiles libsoniva_infer.so for gfx1201; no GPU needed to build)
docker build -t soniva-infer:0.4.2 .

# run — mount the checkpoint at /models and pass through the GPUs.
# Device passthrough only: never use --privileged (it grants the container the
# host's full device and capability set).
docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --shm-size=16g \
  -e SONIVA_API_KEY="${SONIVA_API_KEY:-}" \
  -p 127.0.0.1:8000:8000 \
  -v /path/to/Qwen3.8-Flash-Next-FP8-W4G32-RDNA4:/models \
  soniva-infer:0.4.2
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
    --host 127.0.0.1 --port 8000 --max-ctx 262144 \
    --max-queue 32 --max-sessions 16 --max-concurrent 4 --kv-pool-gb 5.0
```

**Guarded build (recommended).** `engine/build_guarded.py` wraps the same
build with a `+4096 B` executable guard on the gfx1201 code object (the I$ prefetcher
fetches past `s_endpgm`; the guard fills the page gap after `.text`), emits the code
object as a `.bin`, and can run the static disassembly gate (`engine/verify_bins.py`:
0 unknown/invalid instructions, wait-count and barrier lint) and the scratch-VRAM dry run
(`engine/snv_dryrun.hip`, strict host fence timeout) before the library ever reaches the
service:

```bash
cd engine
python3 build_guarded.py --out-dir ../build --regen --verify --dryrun \
        --baseline-so ../libsoniva_infer.so     # -> build/libsoniva_infer.so + build/bins/*.bin
```

Nothing is installed by that command; the staged `.so` can be swapped in only after the
gates pass.

`--host` defaults to `127.0.0.1`; pass `--host 0.0.0.0` only when you have set
`SONIVA_API_KEY` and a firewall/proxy in front. `--debug` enables `/debug/last`
(off by default; it echoes the last request's token ids) and `/debug/sessions`
(the library's own per-session counters: pos, hist_len, host bytes, swaps).

### Serving knobs

| flag / env | default | meaning |
| --- | ---: | --- |
| `--max-ctx` | 65536 | KV capacity in tokens; up to **262144** (the model's native window) |
| `--max-queue` | 32 | requests allowed to wait for a serving slot before HTTP 429 |
| `--max-sessions` | 8 | resident user sessions kept in the KV pool before LRU eviction |
| `--max-concurrent` | 4 | requests allowed to run at once; the engine interleaves their decode rounds and prefill slices |
| `--kv-pool-gb` | 5.0 | FP8 KV pool budget **per card** in GiB; LRU eviction above it |
| `SONIVA_SLICE_TOK` | 64 | tokens per prefill slice when more than one request is active. Lower = fairer decode (32 gave a 369 ms worst stall), higher = faster prefill (128 cost +21 % prefill for 454 ms inter-round) |
| `SONIVA_TOKEN_TIMEOUT` | 600 | seconds with no token before a request is aborted; must exceed the longest prefill |
| `SONIVA_SCORE_CACHE_TOKENS` | 16384 | resident attention score-buffer size (151 MB/card at 16384); longer prompts use a transient buffer shared by all live prefill runs and freed when they finish |
| `SONIVA_SESSION_IDLE_TTL_S` | 1800 | seconds a session may sit idle before the background sweeper destroys it (VRAM KV + host RAM pool); `0` disables sweeping. Reported as `sessions.idle_ttl_s` in `/health` |
| `SONIVA_SESSION_SWEEP_INTERVAL_S` | 60 | seconds between idle sweeps (minimum 1) |
| `SONIVA_QUEUE_TIMEOUT_S` | 180 | seconds a request may wait at the admission gate before HTTP 503 `queue_timeout`; an expired waiter leaves the FIFO cleanly and the next waiter becomes head (`0` disables the cap) |
| `SONIVA_VRAM_FLOOR_GB` | 1.0 | per-card free-VRAM floor for admission; below floor + prompt transient score scratch + per-rank marginal session reservation answers HTTP 503 `insufficient_vram` before prefill (`0` disables the check) |

At 262144 the KV cache is 3.0 GiB/card plus up to 2.2 GiB of transient score
buffers during a full-window prefill (~21 min), so set `SONIVA_TOKEN_TIMEOUT`
above the longest prefill you expect, e.g. `SONIVA_TOKEN_TIMEOUT=1800`, or the
request is aborted while prefill is still running.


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
- **Input validation.** Prompt length and the output cap are checked against ctx
  in the HTTP layer, again in the ctypes binding, and again in the C ABI, which
  also rejects out-of-vocabulary token ids, null pointers and non-finite
  sampling parameters. `max_completion_tokens` is preferred over `max_tokens`
  when both are sent; with neither, the cap defaults to 16384
  (`SONIVA_DEFAULT_MAX_TOKENS`) and is clamped to the context left after the
  prompt. The engine never writes outside its KV cache: the M=4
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
  `docker run --rm --entrypoint bash soniva-infer:0.4.2 -c "python3 -m venv /tmp/a && /tmp/a/bin/pip install -q pip-audit && /tmp/a/bin/pip-audit --path /opt/venv/lib/python3.10/site-packages"`.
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
**VRAM: 22.68 GiB/card steady** at `--max-ctx 65536` (11.5 GiB free on a 34.2 GB
card), init 114.7 s. At the native 262144 the working set is **23.63 GiB/card**
idle and 25.69 GiB/card at peak during a full-window prefill.
Greedy identity is **exact vs plain decode on the official chat prompt (5/5 runs)**.

The 32/64-token runs are lower because tokens/round is content-dependent (2.0–2.3 on
chat, 2.2–2.8 on code): 128-token generations amortize the fixed round cost over more
accepted tokens (see Limitations).

## How it works

- **One serving thread** owns every ABI call (`hipSetDevice` is thread-local on ROCm);
  decode tokens are pushed into an `asyncio.Queue` and uvicorn only detokenizes and
  writes SSE frames.
- **Greedy (`temperature == 0`)**: `soniva_step` runs one speculative round —
  `mtp_chain3` (K=3 drafter, `GC` HIP graph) → `verify_pass` (M=4 target, `GV` HIP
  graph) → accept the longest matching draft prefix → return 1..4 token ids.
- **Sampled (`temperature > 0`)**: exact speculative rejection sampling on the same
  M=4 verify pass — the drafter's per-step logits give the draft distribution `q`,
  the verify's 4 × vocab logits give the target `p` (same transform for both:
  temperature / top-p / top-k / repetition penalty), a draft is accepted with
  probability `min(1, p(x)/q(x))` and the first rejection draws from
  `norm(max(0, p − q))`, so the emitted tokens follow the target distribution
  exactly; 1..4 tokens per round. `SONIVA_SPEC_SAMPLED=0` forces the plain
  single-token host sampler (A/B control arm). `top_k == 0` with `0 < top_p < 1`
  stays on the plain path (a full-vocab sort per distribution would be slower).
- **Reset** clears KV, GDN state, conv/PLE rings, the MTP drafter cache and history
  between requests.

## Tool calls

Qwen3.8 writes tool calls as XML, not JSON. Send the usual OpenAI `tools` array; the
server renders the tool definitions through the chat template and parses the reply:

```bash
curl -s http://<node>:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen3.8-Flash-Next-FP8-W4G32-RDNA4",
  "messages": [{"role": "user", "content": "What is in this repo?"}],
  "tools": [{"type": "function", "function": {"name": "terminal",
    "description": "run a shell command",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                   "required": ["command"]}}}],
  "temperature": 0
}'
```

The model emits

```xml
<tool_call>
<function=terminal>
<parameter=command>
git status --short
</parameter>
</function>
</tool_call>
```

and the response carries

```json
{"choices": [{"finish_reason": "tool_calls",
  "message": {"role": "assistant", "content": null,
    "tool_calls": [{"id": "call_…", "type": "function",
      "function": {"name": "terminal",
                   "arguments": "{\"command\": \"git status --short\"}"}}]}}]}
```

Streaming sends the same call as deltas: one frame with `index`/`id`/`type`/name,
then `function.arguments` fragments, then the frame with `finish_reason:
"tool_calls"`. Join the fragments to get the non-streaming `arguments` string.

Round trip: send the assistant message back with its `content` **and** its
`tool_calls`, followed by one `{"role": "tool", "tool_call_id": …, "content": …}` per
result. Echoing the prose matters: the prefix cache is a token-prefix match, so
dropping the assistant's `content` changes the rendered prefix and re-prefills the
turn. The server parses `arguments` back into a mapping before rendering, which is
what the template needs, and the session cache then keeps the prefix.

Text outside a tool call stays in `content` (the template allows reasoning before a
call, not after it). A generation cut off inside a call returns the raw XML as
content with `finish_reason: "length"` — the call is not reported.

## Limitations

- **One hot sequence at a time, N interleaved.** The decode graphs bake one working
  set, so a decode round runs for one session at a time; the scheduler round-robins
  them. With `--max-concurrent 4` and a deep prefill running, a decoding user sees
  inter-round gaps of ~200–370 ms rather than 16 ms — that is the price of
  interleaving, and it is bounded by `SONIVA_SLICE_TOK`. Aggregate throughput at c>1
  is roughly one stream's tok/s; sessions buy fairness, not parallel decode.
- **Native FP8 decode is not implemented.** `attn_splitk` reads bf16 KV inside the
  locked verify graph, so the pool is storage-only and the bf16 working set stays
  resident (3.25 GiB at 262144). Reading KV as E4M3 in decode is the only route to
  4 × 256K resident without it, and is deferred to a v0.3 spike because it replaces
  locked kernels and risks the 16.2–16.4 ms/round MTP gate.
- **Greedy exactness at marginal near-ties.** The M=4 verify kernels differ from the
  M=1 decode only by the MoE `k_down_idx` atomic order; on prompts with a near-tie the
  speculative output can flip vs the plain decode. Realistic prompts are exact.
- **Short-generation throughput is content-dependent.** Accept length on the chat
  prompt is ~2.1–2.3 tokens/round, so 32/64-token generations land at 130–141 tok/s
  (chat) and 141–179 tok/s (code), while 128-token code generations reach 191–214.
  The chunked prefill does not warm the drafter KV; warming it measured worse
  first-round acceptance on chat and is not enabled.
- **Sampled speculation is drafter-acceptance-bound.** With the sampled rejection
  round (`temp 0.6 / top_p 0.95 / top_k 20`), tokens/round is the drafter's
  acceptance — 2.26 on the chat prompt, 3.49 on code — so the speedup vs the plain
  `M=1` sampler is 1.37× on prose chat and 2.07× on code (round cost 17.6–18.1 ms vs
  greedy 16.4 ms). `top_k == 0` with `0 < top_p < 1` stays on plain;
  `SONIVA_SPEC_SAMPLED=0` forces plain M=1.
- **Greedy is correct but not bit-reproducible run-to-run.** The v0.2.2 argmax fix
  (see *What changed in 0.2.2*) makes greedy emit true global token ids and reach EOS;
  measured 0/6 loops and 6/6 clean stops on three decode paths, against 6/6 loops on
  the 0.2.1 library. What remains is the engine's own nondeterminism: the MoE
  `k_down_idx` atomic order changes logits slightly between runs, so a near-tie can
  flip a token (two identical greedy runs of the 136-token chat prompt agree for 6
  tokens, then diverge; the host-sampler path does the same). Greedy output therefore
  agrees with the host full-vocab argmax (temperature 1e-4) up to the first near-tie —
  the whole output on the short prompts, 28–30 of 64 tokens on the chat prompt, 64/64
  on one pair. Sampled decode is unaffected and remains the default.
- **Accept length is content-dependent.** Post-fix B=1: 3.54 tok/round on a code
  prompt (214 tok/s), 2.19 on bandwidth prose, 2.06–2.13 on the chat prompt. The
  pre-fix 2.9–3.05 on chat was inflated by the degenerate repetition loop, not a
  property of the drafter. The chunked prefill does not warm the drafter KV; a
  warm-drafter variant measured lower first-round acceptance on chat and is held off.
- **Engine failures were masked as a clean stop until v0.2.1.** See *What changed in
  0.2.1*: an ABI exception now answers HTTP 500 with a sanitised body instead of
  HTTP 200 / `finish_reason: "stop"` / 0 tokens.
- **Admission checks both the session budget and live VRAM since v0.3.2.** The
  reservation is billed against the `--kv-pool-gb × 4 ranks` session-pool budget
  (`--max-sessions` also applies); a single session's largest bucket (262 144
  tokens → 7.66 GB) is below the default 27.9 GB node budget, so the over-pool
  503 only fires on a node configured with a small pool relative to `--max-ctx`.
  A second guard reads live free VRAM per card from amdgpu sysfs before prefill
  and answers HTTP 503 `insufficient_vram` when free VRAM is below
  `SONIVA_VRAM_FLOOR_GB` (default 1.0 GiB) plus the prompt's transient prefill
  score buffer (up to ~2.2 GiB/card at 256K) plus the per-rank marginal session
  reservation; a queued request that cannot be admitted within
  `SONIVA_QUEUE_TIMEOUT_S` (default 180 s) leaves the FIFO cleanly with HTTP 503
  `queue_timeout`.
- **Long context costs quadratically in prefill.** At 262144 tokens prefill is
  4.94 ms/token (1274 s for 258002 tokens) against 2.94 ms/token at 64K, because the
  per-chunk score buffers are written and re-read (≈824 GB of traffic per rank). Decode
  at 258K depth is 47.6 tok/s.
- **Score buffers are capped, not prompt-sized.** A static `S`/`P` at
  `SONIVA_SCORE_CACHE_TOKENS` (151 MB/card at the 16384 default) is resident; a longer
  prompt gets a transient buffer shared by all live prefill runs and freed when they
  finish, so VRAM returns to the idle baseline instead of keeping 2.2 GiB/card.
- **Two deep prefills share the slice budget.** Each prefill job gets one slice per
  scheduler pass, so two long prompts advance alternately rather than in parallel.
- **Tool-call parsing is a text transform, not grammar enforcement.** `tool_choice:
  "required"` and `{"type": "function", …}` are accepted but not enforced: the server
  cannot force the model to call a function, it only parses what it emitted. Argument
  values are `strip()`-ed (the template pads them with newlines), so leading or
  trailing whitespace inside a parameter is lost; inner newlines and indentation
  survive. Schema coercion is best-effort: a value that does not parse as the declared
  type is passed through as the raw string. A call's SSE deltas are emitted when
  `</function>` closes it, not incrementally per parameter.


## systemd

`deploy/soniva-infer.service` + `deploy/soniva-infer.env.example` run the server
across reboots:

```bash
sudo cp deploy/soniva-infer.service /etc/systemd/system/
sudo cp deploy/soniva-infer.env.example /etc/soniva-infer.env   # edit first
sudo systemctl daemon-reload && sudo systemctl enable --now soniva-infer
```

The unit uses `KillSignal=SIGTERM`, `KillMode=mixed`, `TimeoutStopSec=120`. The
server's SIGTERM handler cancels every in-flight request and the library's
prefill before letting uvicorn wind down, so a stop/restart never leaves the
engine thread holding ~25.7 GiB while the next init tries to allocate it — the
v0.1 failure mode. Measured: 8 in-flight requests cancelled, process exit in
**7.0 s**, VRAM back to 59 MB/card 3 s later.

## Verification status

**v0.4.2 (2026-12-19):** library md5 `32cf7ac6…` (sha256 `3c487558…`,
1 188 200 B; generated source `cab8934a…`, locked engine source `14538a1d…`
untouched), host C++ only — **device `.text` byte-identical to v0.4.1 and v0.4.0**
(raw 401 808 B, sha256 `82f63b7a…`; guarded 405 904 B, `125c3db3…`). Guarded build
PASS: +4096 B code-BO guard (text 401 808 → 405 904 B), round-trip guard bin
embedded, 366 dynsyms / 29 `soniva_*` unchanged; disassembly 127 functions /
71 664 instructions, 0 unknown/invalid, 111/111 barrier pairs, 0 boundary / 0
scope-op violations; dry-run spec 35/35; scratch-VRAM dry run 35/35, 0 fails.
Host top-k harness: 36 bit-identity cases; new condvar pool stress test
2 × 1,000,000 iterations (spin=0 and spin=60000) PASS with stall watchdog.
**239/239 tests** on the reference node (238 existing + 1 structure test for the
mutex publish/re-notify path). Decode A/B (interleaved, 15 rows/arm/mode):
vs v0.4.1 — greedy round p50 16.3760 → 16.3739 ms (0.9999 [0.9983, 1.0009]),
sampled chat 16.7186 → 16.7299 ms (**1.0007** [0.9991, 1.0032]), sampled code
16.8517 → 16.9143 ms (**1.0037** [1.0014, 1.0103]); vs v0.4.0 — sampled chat
17.3368 → 16.7584 ms (**0.9666** [0.9628, 0.9677]), sampled code 17.7182 →
17.0674 ms (**0.9633** [0.9529, 0.9643], 195.27 → **207.23 tok/s**), greedy
16.3970 → 16.3899 ms (0.9996), first token identical `1206`. Live deploy on the
reference node: `/health` HTTP 200 after 125 s, `init_s 118.5`, `errored 0`,
`sse_batch true`, `tool_calls true`, `vram.flash_prefill true`, OpenAPI
`info.version` `0.4.2`; rollback `~/libsoniva_infer.so.rollback-dc1ac862`
(`dc1ac862…`, md5 verified) and prior rollbacks intact. Live smoke: 2048-token
sampled `ignore_eos` `finish=length`, 798 rounds, round p50 16.74 ms, **151.4
tok/s**, 13.87 s wall; SSE 256-token stream 91 frames, `[DONE]`, no U+FFFD;
`/health` served 2 / errored 0 / active_jobs 0. Ledger: internal lab repo,
experiment `2026-12-18-soniva-infer-hosttopk-hang`.

**v0.4.1 (2026-12-18):** library md5 `dc1ac862…` (sha256 `a936c5fe…`,
1 187 664 B; generated source `cab8934a…`, locked engine source `14538a1d…`
untouched), host C++ + Python only — **device `.text` byte-identical to v0.4.0**
(401 808 B, sha256 `82f63b7a…`). Guarded build PASS: +4096 B code-BO guard (text
401 808 → 405 904 B), round-trip code object == padded `.bin`, 365 dynsyms /
29 `soniva_*` unchanged; disassembly 127 functions / 71 664 instructions,
0 unknown/invalid, 111/111 barrier pairs, 0 boundary / 0 scope-op violations,
dry-run spec 35/35; scratch-VRAM dry run 35/35, 0 fails. Host top-k harness
(`engine/test_hosttopk.cpp`): 36 cases bit-identical to serial and to
`std::partial_sort` (node 0.254 → 0.072 ms/dist, 3.5×); **238/238 tests**
on the reference node (221 existing + 17 in `tests/test_backlog7.py`). Decode A/B
(interleaved b1,c1,b2,c2,b3,c3, 15 rows/arm): greedy round p50 16.3678 → 16.3681 ms
(1.0000 [0.9989, 1.0016], first token identical `1206`); sampled chat round p50
17.3573 → 16.7058 ms (**0.9625 [0.9588, 0.9678]**, −0.65 ms), ITL p50 8.6556 →
8.3158 ms, tok/s 132.74 → 134.10 (1.0102 [0.9574, 1.1092]); sampled code round
p50 17.6859 → 16.8291 ms (**0.9516 [0.9487, 0.9536]**, −0.86 ms), ITL p50 4.4653 →
4.2419 ms, tok/s **195.24 → 209.45** (1.0728 [1.0308, 1.1133]). `SONIVA_SPEC_PROF=1`
medians: qb 0.54 → 0.18 ms, pb 0.51 → 0.20 ms, total 17.44 → 16.69 ms
(`SONIVA_HOST_PARALLEL=0` hatch: qb 0.75, pb 0.74, total 17.84). SSE gate: 64-token
sampled stream 67 → 32 frames (content frames 64 → 29, 1.00 vs 2.21 per round),
`SONIVA_SSE_BATCH=0` back to 67; content byte-identical, multibyte UTF-8 no U+FFFD,
stop trimmed no leak, tool-call deltas reassemble, usage chunk `{25, 2, 27}` +
`[DONE]`. Distribution gate: candidate `SONIVA_HOST_PARALLEL=0` vs default, 750
requests/arm, 5 configs, TV 0.0000–0.0323, permutation p 0.87–1.00. Live deploy on
the reference node: `/health` HTTP 200 after 120 s, `init_s 115.7`, `errored: 0`,
`sse_batch: true`, `tool_calls: true`, `vram.flash_prefill: true`,
`vram.score_cache_tokens: 0`, OpenAPI `info.version` `0.4.1`; rollback
`~/libsoniva_infer.so.rollback-a03e3b0c` (`a03e3b0c…`, md5 verified) and prior
rollbacks intact. Live smoke: chat stream 64 tok / 30 rounds / 16.63 ms round p50 /
132.5 tok/s; sampled code 128 tok / 16.69 ms / 206.8 tok/s; tool-call stream
`finish_reason: tool_calls` with parsed `{"command": "git status --short"}`;
multibyte `愿你今天心情愉快，诸事顺遂。😊` no U+FFFD; stop trimmed; served 11 /
errored 0. Ledger: internal lab repo, experiment `2026-12-18-soniva-infer-backlog7`.

**v0.4.0 (2026-12-18):** library md5 `a03e3b0c…` (sha256 `981c51d0…`,
1 177 624 B; generated source `a7e09817…`, locked engine source `14538a1d…`
untouched). Guarded build PASS: +4096 B code-BO guard (text 401 808 → 405 904 B),
round-trip code object == padded `.bin`, 351 dynsyms / 29 `soniva_*` unchanged;
disassembly 127 functions / 71 664 instructions, 0 unknown/invalid, 111/111 barrier
pairs, 0 boundary / 0 scope-op violations, dry-run spec 35/35; scratch-VRAM dry run
35/35, 0 fails (fused kernel grid (1,6,1) 0.262 ms). **221/221 tests** on the
reference node (213 existing + 8 in `tests/test_flash_prefill.py`). Kernel-level A/B
(identical inputs): fused vs legacy relL2 0.0022–0.0032, max abs diff ≤ 1 bf16 ulp;
C=256, kvlen 65 536: 10.510 → 3.554 ms (2.96×, 9.8 → 29.0 TFLOPS).
Prefill A/B vs the 0.3.2 library (interleaved b1,c1,b2,c2,b3,c3, n=3/arm/length,
same tree): 16 384 → 13 863 → 12 519 ms (0.903, 95% CI [0.900, 0.921]); 65 536 →
97 216 → 55 276 ms (0.569 [0.567, 0.592], **1.76×**; **4.05×** vs 0.3.2 where the
same length took 224.2 s); 131 072 → 298 667 ms (n=2; one baseline arm hit the
300 s client timeout at 300.0 s, the two surviving arms 298.6/298.8 s) → 123 904 ms
(0.415 [0.415, 0.415], **2.41×**). Control arm (candidate build,
`SONIVA_FLASH_PREFILL=0`) = base: 1.003× at 16K, 1.005× at 64K. Peak VRAM −0.76 GB
at 64K, −1.36 GB at 128K (S/P score buffers no longer allocated). Decode flat:
greedy round p50 1.0003 [0.998, 1.002], sampled 0.984 [0.980, 0.985],
sampled-code 0.978 [0.975, 0.980]; tok/s ratios 1.017 / 0.995 / 1.022. Correctness:
first token equal at 4096/16384/65536/4100/16001; 16/16 greedy prefix at 16K, 4100,
64K; 7/16 at 4096 and 16001 (documented near-tie class); repeat greedy ×3 identical;
multi-turn turn-2 ids identical, `cache_hit_tokens 4104`, delta 128; cancel clean
0.25 s. Live deploy on the reference node: `/health` HTTP 200 after ~130 s,
`init_s 120.2`, `NRestarts=0`, `errored=0`, OpenAPI `info.version` **`0.4.0`**,
`vram.flash_prefill: true`, `vram.score_cache_tokens: 0`,
`vram.floor_bytes: 1073741824`; rollback `.rollback-070eadf6` written
(`070eadf6…`, md5 verified) and `.rollback-fca133e9`, `.rollback-1305c71e`,
`.rollback-11924f70`, `.rollback-b7dd4b7b` intact. Live smoke: **16K** cold greedy
wall 12.66 s, prefill 12 587.6 ms (196.7 ms/chunk), TTFT 12.62 s, first
`[4528, 5979]`; **64K** cold greedy wall 55.10 s, prefill 54 856.9 ms
(214.3 ms/chunk), TTFT 55.08 s, first `[440, 279]` (live prompt is token-slice
repeated, the probe's text re-encode gave `50509`); **multi-turn** turn 2
`cache_hit_tokens 4104`, delta 128, `reused_slot=True`, TTFT 335.5 ms, wall 0.425 s;
**disconnect-cancel** 13K prompt: 225 W mid-prefill → 48 W idle in 0.31 s, `/health`
clean in 0.2 s, `cancelled 1`, `errored 0`. Final health: `served 5 / cancelled 1 /
rejected 0 / refused 0 / errored 0`, `kv_pool.tokens 172032`, `NRestarts 0`.
Ledger: internal lab repo, experiment `2026-12-18-soniva-infer-flash-prefill`
(evidence `raw/v040_node_{health,openapi,tests}`, `raw/live_smoke_v040.json`).

**v0.3.2 (2026-12-17):** library md5 `fca133e9…` (sha256 `5036c24e…`,
1 137 576 B; generated source `ad8a535e…`, locked engine source `14538a1d…`
untouched). Guarded build PASS: +4096 B code-BO guard (text 377 744 → 381 840 B),
345 dynsyms / 29 `soniva_*`; disassembly 67 736 instructions, 0 unknown/invalid,
107/107 barrier pairs, 0 boundary violations; scratch-VRAM dry run 32/32, 0 fails.
**206/206 tests** on the reference node (193 existing + 13 in
`tests/test_sprint_a.py`), 179/179 on a controller without the library. Decode
regression A/B (interleaved b1,c1,b2,c2; 10 rows/group/mode): greedy chat round
p50 16.3376 → 16.3525 ms (ratio 1.0009, 95% CI [0.9983, 1.003]), sampled chat
17.6049 → 17.3090 ms (0.9832 [0.9800, 0.9876]), sampled code 18.1115 → 17.6734 ms
(0.9758 [0.9732, 0.9793]); greedy first token identical (`1206`). Live deploy on
the reference node: `/health` 200, `NRestarts=0`, OpenAPI `info.version` `0.3.2`,
`queue_timeout_s: 180.0`, `refused_reasons: {}`, `vram.floor_bytes: 1073741824`;
library md5 unchanged `fca133e9…`; mid-prefill disconnect smoke (70,012-token
prompt) → `/health` clean 0.25 s after close (`inflight=0`, `active_jobs=0`,
`reserved_bytes=0`, `cancelled=1`), GPU power 146 W → idle 0.506 s; journal
`prompt=70012 gen=0 finish=cancelled … wall=1871ms`. Ledger: internal lab repo,
experiment `2026-12-17-soniva-infer-sprint-a`.

**v0.3.0 (2026-12-17):** guarded library **`1305c71e…`** (sha256 `76d9defc…`,
1 134 360 B; device `.text` `5a0f2514…` identical to the unguarded baseline, so no
device kernel changed; 344 dynsyms / 29 `soniva_*`), generated source `4458eab8…`,
locked engine source `14538a1d…` untouched. Gates on the reference node: guarded build
round-trip == padded `.bin`; disassembly **67 642 instructions, 0 unknown/invalid,
107/107 barrier pairs, 0 boundary violations**; scratch-VRAM dry run **32/32 kernels,
0 fails**, fence-timeout selftest fires; **191/191 tests** (185 + 4 serving-layer + 2
C-ABI guards in `tests/test_spec_sampled.py`); distribution gate 1 400 samples/arm
across 5 configs, every token-2 TV inside the 20 000-rep permutation null; interleaved
A/B vs the deployed library and the `SONIVA_SPEC_SAMPLED=0` control (3 launches per
arm, 15 rows/cell): **2.07× sampled code decode** (2.05× vs control, 95% CI [2.03,
2.07]) and **1.37× sampled chat decode** (1.36× vs control, CI [1.33, 1.45]), greedy
round unchanged (1.001 / 0.999). `systemctl restart soniva-infer` → engine ready in
**114.6 s**, `/health` 200, `NRestarts=0`, OpenAPI `info.version` **`0.3.0`**, journal
`sampled_spec=1`, `errored=0`; `libsoniva_infer.so` md5 unchanged **`1305c71e…`**
before and after the deploy, rollbacks `.rollback-11924f70` and `.rollback-b7dd4b7b`
intact. Live smoke over the endpoint: greedy `4` (2 ids), temp 0.6 chat 55 ids /
17 rounds / 3.35 tok/round / round p50 17.94 ms, SSE 23 frames, temp 0.6 tool call
`finish: tool_calls` (`terminal {"command": "git status --short"}`), multi-turn turn 2
`cache_hit_tokens: 40`, temp 0.2 chat.

**v0.2.6 (2026-12-17):** Python only — `libsoniva_infer.so` unchanged (`11924f70…`,
mtime and md5 identical before and after the deploy) and the locked engine source
untouched. **185/185 tests** on the reference node (27 C-ABI guards, 19 admission,
42 hardening, 12 lifecycle, 18 reasoning, 7 session isolation, 60 tool-call), 158
with the same suite on a controller without the library. `systemctl restart
soniva-infer` → engine ready in 113.6 s, `/health` 200, `NRestarts=0`, OpenAPI
`info.version` `0.2.6`, `max_concurrent: 8`, `debug: false`, `tool_calls: true`,
`sessions.idle_ttl_s: 1800`, `sessions.swept: 0`. Live smoke through the endpoint:

| case | result |
| --- | --- |
| disconnect mid-stream | client closed the socket 0.27 s after the first byte; `/health` 0.11 s later showed `cancelled: 1`, `inflight: 0`, `active_jobs: 0`, `reserved_bytes: 0`; journal `finish=cancelled … wall=270ms`; `rocm-smi` 1 s after the abort: 3 % use, 17–19 W/card |
| idle-TTL sweep (temporary `SONIVA_SESSION_IDLE_TTL_S=5`, interval 2 s) | after one turn `sessions: 1`, `host_bytes: 795 911 680`; 10 s idle later `sessions: 0`, `host_bytes: 0`, `swept: 1`; journal `swept session anon#… (handle 1, hist 20, ~0.7 GiB host, rank 1)`. Env restored to 1800 / 60 and the service restarted afterwards |

**v0.2.5 (2026-12-16):** Python only — `libsoniva_infer.so` unchanged (`11924f70…`,
mtime and md5 identical before and after the deploy) and the locked engine source
untouched. **173/173 tests** on the reference node (27 C-ABI guards, 19 admission,
42 hardening, 18 reasoning, 7 session isolation, 60 tool-call), 146 with the same
suite on a controller without the library. `systemctl restart soniva-infer` → engine
ready in 113.6 s, `/health` 200, `NRestarts=0`, OpenAPI `info.version` `0.2.5`,
`max_concurrent: 8`, `debug: false`, `tool_calls: true`, `budget_bytes: 6979321856`,
new `refused: 0` and `sessions.reserved_bytes: 0`. Live smoke through the endpoint:

| case | result |
| --- | --- |
| chat | 200 `stop` "Paris", 38 prompt / 2 gen |
| tool call | 200 `tool_calls`, `content: null`, `terminal {"command": "git status --short"}`, 332 prompt / 29 gen |
| turn 2 (same session) | 200 `stop` "Tokyo", `cache_hit_tokens 40`, delta 22 |
| oversized reservation (308 013 tokens > `ctx` 262 144) | **400** in 1.23 s, `"code": "context_length_exceeded"`; `served`, `sessions`, `evicted` and engine `pos` unchanged — refused before eviction, engine untouched |
| reservation telemetry, fresh slot | prompt 30 + max 16 → `reservation_tokens 46`, `reservation_bytes 795911680`, `reservation_marginal_bytes 795911680`, `reused_slot false` |
| reservation telemetry, extension | prompt 55 + max 16 → `reservation_tokens 71`, `reservation_bytes 795911680`, marginal 0 (same bucket), `reused_slot true`, `cache_hit_tokens 33` |

The over-pool 503 path (reservation larger than the whole pool) is covered by unit
tests — on this node the largest possible reservation is 7.66 GB against a 27.9 GB
node budget, so it cannot trigger with `ctx=262144`. The `rc=-4` class observed in
the live journal on 2026-12-16 (a 255 373-token prompt re-sent identically →
`soniva_prefill_slice rc=-4`, plus `soniva_step rc=-4` from a concurrent request on
the same session) is fixed by the fully-reused-prompt decode path and by admitting
one request per session key at a time. Ledger: internal lab repo, experiment
`2026-12-16-soniva-infer-reservation-admission`.

Verified on the reference 4× R9700 node. v0.2.2 library **`67a3904b…`** (generated source
`45b5c5c8…`, locked engine source `14538a1d…` untouched): **81 tests** (36 hardening incl.
6 engine-failure regressions, 18 reasoning splitter, 27 C-ABI guards), the greedy gate on
three decode paths, the exactness probes, the B=1 speed gate, the FP8 pool probe, the
interleave probe, SIGTERM drain, and the 9-session gate.

**v0.2.2 deploy (2026-12-14):** rebuilt `libsoniva_infer.so` (`67a3904b…`, ABI identical —
29 symbols), Python tree synced, `systemctl restart` → `/health` 200 after 114.7 s with
`max_concurrent: 8`, `debug: false`, `auth_required: true`, `errored: 0`, `NRestarts=0`,
ctx 262144; OpenAPI `info.version` 0.2.2; unauthenticated `/v1/models` 401; 81/81 tests on
the node. Live greedy smoke over the tailnet: `finish: stop`, 17 ids ending in 248046
(`The Eiffel Tower is an iconic iron lattice structure located in Paris, France.`).

**v0.2.3 deploy (2026-12-14):** Python tree synced (library unchanged, `11924f70…`),
**141/141 tests** on the node (27 ABI guards, 36 hardening, 18 reasoning, 60 tool-call
tests: parser, streaming/non-streaming equivalence incl. a 300-case fuzz and explicit
mid-tag splits, schema coercion, `<think>` + prose + call, and route tests through the
real handler including a 2-turn tool round trip),
`systemctl restart` → stop/start 10:16:21, engine ready 115.0 s, `/health` 200 at
~114 s, `NRestarts=0`, OpenAPI `info.version` 0.2.3, `/health` `tool_calls: true`,
`max_concurrent: 8`, `debug: false`, `budget_bytes: 6979321856`,
`auth_required: false` (the API key was removed by design earlier the same day). Live
against the real model, one `terminal` tool offered:

| case | finish | content | prompt | cache hit | gen | wall |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| non-streaming | **tool_calls** | **null** | 298 | 0 | 29 | 1.13 s |
| streaming (13 frames) | **tool_calls** | `I'll run the command…` (0 XML) | 298 | 0 | 29 | 1.30 s |
| schema coercion (`timeout: int`, `background: bool`) | **tool_calls** | null | 298 | 0 | 41 | 1.39 s |
| no `tools` | stop | plain answer | 29 | 0 | 256 | 0.55 s |
| `tool_choice: "none"` | stop | raw XML (parser bypassed) | 298 | 0 | 29 | 1.24 s |
| round trip turn 2 (session) | tool_calls | null | 371 | **327** | 66 | **0.71 s** |
| truncated `max_tokens: 18` | length | raw XML | 298 | 0 | 18 | 1.21 s |

Both response shapes carried `terminal` with
`arguments: {"command": "git status --short"}`; the coercion case returned
`{"command": "git status --short", "timeout": 30, "background": true}` with `int` and
`bool` types; the truncated case returned the raw XML as content with no `tool_calls`.
Ledger: internal lab repo, experiment `2026-12-14-soniva-infer-tool-calls`.

**Greedy gate, v0.2.2 vs v0.2.1 (same prompts, `temperature 0`, thinking off, 256 tokens,
6 requests per arm):**

| arm | loops | clean EOS | ids ≥ 62080 | max id |
| --- | ---: | ---: | ---: | ---: |
| `chain3` (MTP) | **0/6** | **6/6** | 6/6 | 248046 |
| `chain0` (M=4 verify, no drafter) | **0/6** | **6/6** | 6/6 | 248046 |
| `SONIVA_MTP=0` (plain M=1) | **0/6** | **6/6** | 6/6 | 248046 |
| v0.2.1 control, same prompts | **6/6** | 0/6 | 0/6 | 61806 |

**B=1 speed, v0.2.2, 11 × 128-token greedy (median round p50):**

| content | round p50 | tok/round | decode tok/s |
| --- | ---: | ---: | ---: |
| bandwidth prose, thinking off | **16.365 ms** | 2.19 | 133.5 |
| code (Fibonacci) | 16.409 ms | **3.54** | **214.7** |
| chat (official prompt), thinking off | 16.425 ms | 2.13 | 129.0 |
| chat, thinking on | 16.469 ms | 2.06 | 124.4 |

The M=1 (10.23 ms) and M=4-only (13.87 ms) paths are unchanged from v0.2.1 (10.21 / 13.95),
so the round schedule is untouched; the chain3 spread tracks content through MoE routing,
the same 16.32–16.58 spread v0.2b recorded. On code the fix also *raises* accept length
3.05 → 3.54 tok/round (+13.5 % throughput); the pre-fix 2.77–3.05 on chat was inflated by
the degenerate loop. Ledger: internal lab repo, experiment
`2026-12-14-greedy-argmax-offset-fix`.

**v0.2.1 deploy (2026-12-13):** Python tree synced to the reference node, library untouched,
`systemctl restart` → `/health` 200 after 120 s with `max_concurrent: 8`,
`debug: false`, `auth_required: true`, `errored: 0`, `NRestarts=0`; 81/81 tests on the
node; live sampled chat returns `\n\n4` / `finish: stop` and the SSE stream is intact.
The library is unchanged, so the greedy MTP round cannot move: same-day checks measured
**16.26–16.40 ms p50** (2.3–2.9 tok/round, 140–195 tok/s, prompt-dependent) at B=1,
against the ≤ 16.4 ms gate — the upper end sits on the bar, not under it, which is the
engine's own run-to-run spread. This release changes only the HTTP layer.

**The gate (2026-12-12):** 4 buddies + 4 agent swarms (5.8K–23.2K tokens) + one ~64K
cold prefill, all fired at once behind `--max-concurrent 4` and
`SONIVA_SLICE_TOK=32` — **21 requests, 0 failed, 0 cancelled, 0 rejected, 0 evicted,
204.2 s wall, 9 sessions resident**:

| class | streams | TTFT | round p90 | round max |
| --- | ---: | ---: | ---: | ---: |
| deep (~64K cold prefill) | 1 | 204.2 s (3.17 ms/token) | 19.9 ms | 20.2 ms |
| buddies (cached turn 3) | 4 | 1.24 / 1.83 / 1.60 / 5.29 s | 220–227 ms | 232–360 ms |
| swarms (cached turn 2) | 4 | 2.34 / 2.02 / 6.37 / 7.74 s | 204–227 ms | 222–369 ms |

**Worst inter-round stall any decoding user saw inside the deep prefill window:
368.9 ms** (gate: < 0.5 s). The deep prefill ran at 3.17 ms/token against 2.91
uninterleaved (+9 %). VRAM: 23.62 GiB idle → 25.0 after warm → 26.17 with nine
sessions resident; **25.98 GiB sampled peak** (2 s `rocm-smi` poll; arithmetic bound
27.6 GiB), against a `≤30.0` gate. After SIGTERM: **59 MB/card** on all four GPUs —
no leak.

B=1 regression, 11 × 128-token greedy generations: round p50 median **16.47 ms**
(min 16.32, max 16.58) vs v0.2a's 16.41, i.e. +0.4 % and inside the engine's own
run-to-run p90 spread (16.45–16.63); decode **191–214 tok/s**. The STEP handler and
the locked GV/GC graphs are unchanged and a single active job takes the exclusive
path, so this is variance rather than a structural regression.

FP8 round-trip on real KV rows: per-row cosine **0.99963–0.99966**, max relative
error 5.8 % (E4M3 bound 6.25 %), dequantised working set matches the pool to bf16
rounding.

**Not verified / open:** native FP8 decode (v0.3 spike); two concurrent deep prefills
are serialised per scheduler pass. (Sampled requests run the speculative rejection
round added in v0.3.0.) Parity is
reported as "inside the cold/cold noise band" because two identical cold prefills of
the same prompt disagree on the first token (760 / 27775) — reproduced on the v0.2a
library, so it is engine nondeterminism, not a v0.2b change.

## Layout

```
soniva_infer/     Python package: binding, tokenizer, server, cli
engine/           locked engine source + make_libsoniva.py + guarded build/verify tools
                  (build_guarded.py, code_bo.py, verify_bins.py, snv_dryrun.hip)
tests/            hardening + C-ABI guard regression tests (no GPU needed)
deploy/           systemd unit + environment example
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
