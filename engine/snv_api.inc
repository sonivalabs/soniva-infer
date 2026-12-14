// ============================================================================
// soniva-infer M1 — exported C ABI. Appended after soniva_setup().
// All GPU work happens on the serving thread that owns the engine frame; the
// caller thread only queues requests, so ROCm's thread-local device context
// (probe_devctx: hipSetDevice is thread-local on ROCm 7.2.4) stays consistent.
//
// Hardening (v0.1 public release): every entry point validates its arguments
// before touching the engine.  Null pointers, out-of-vocabulary token ids,
// prompts longer than ctx, bad sampling parameters and step()-before-prefill()
// all return a documented negative code instead of reading out of bounds.
//
// v0.2 sessions: the session table lives in host RAM, but every allocation and
// every device copy happens on the engine thread (hipHostMalloc needs a device
// context), so the session calls are queued like the rest.
// ============================================================================

static bool snv_valid_cfg(const soniva_sampling_cfg *c) {
  if (!c) return false;
  if (!std::isfinite(c->temperature) || c->temperature < 0.f) return false;
  if (!std::isfinite(c->top_p) || c->top_p < 0.f || c->top_p > 1.f) return false;
  if (c->top_k < 0) return false;
  if (!std::isfinite(c->repetition_penalty) || c->repetition_penalty <= 0.f) return false;
  return true;
}

static bool snv_valid_ids(const int32_t *ids, int n) {
  if (!ids || n <= 0) return false;
  for (int i = 0; i < n; ++i)
    if (ids[i] < 0 || ids[i] >= VOCAB) return false;
  return true;
}

// Queue one request and block until the engine thread has run it.
static int snv_submit(int req, const int32_t *ids, int n, const soniva_sampling_cfg *cfg,
                      int64_t handle, const char *key) {
  std::unique_lock<std::mutex> lk(g_mu);
  if (!g_engine_ready || g_engine_failed) return SONIVA_E_NOT_READY;
  if (req == SONIVA_REQ_PREFILL || req == SONIVA_REQ_PREFILL_DELTA ||
      req == SONIVA_REQ_PREFILL_BEGIN) {
    // g_ctx_v is written before g_engine_ready is published, so it is stable
    // once the ready check above passes.
    if (n > g_ctx_v) return SONIVA_E_CTX_OVERFLOW;
    g_req_ids.assign(ids, ids + n);
    g_req_n = n;
  } else {
    g_req_ids.clear();
    g_req_n = 0;
  }
  if (cfg) g_req_cfg = *cfg;
  g_req_handle = handle;
  if (key) g_req_key.assign(key);
  else g_req_key.clear();
  g_done = false;
  g_req = req;
  g_cv.notify_all();
  g_cv.wait(lk, [] { return g_done; });
  return g_rc;
}

static int snv_request(int req, const int32_t *ids, int n, const soniva_sampling_cfg *cfg) {
  return snv_submit(req, ids, n, cfg, -1, nullptr);
}

extern "C" int soniva_init(const char *model_dir, int max_ctx) {
  if (!model_dir || !model_dir[0]) return SONIVA_E_INVALID_ARG;
  std::unique_lock<std::mutex> lk(g_mu);
  if (g_engine_thread.joinable()) return SONIVA_E_INTERNAL;
  g_engine_ready = false;
  g_engine_failed = false;
  g_engine_thread = std::thread([model_dir, max_ctx]() {
    const int rc = soniva_setup(model_dir, max_ctx);
    if (rc != 0) {
      std::lock_guard<std::mutex> lk2(g_mu);
      g_engine_failed = true;
      g_engine_ready = true;
      g_cv.notify_all();
    }
  });
  g_cv.wait(lk, [] { return g_engine_ready || g_engine_failed; });
  return g_engine_failed ? SONIVA_E_NOT_READY : SONIVA_OK;
}

extern "C" int soniva_prefill(const int32_t *ids, int n_tokens) {
  // Argument validation first: these are pure host checks, so they also apply
  // before init (where they still return INVALID_ARG rather than NOT_READY).
  if (!ids) return SONIVA_E_INVALID_ARG;
  if (n_tokens <= 0 || n_tokens > SNV_CTX_MAX) return SONIVA_E_INVALID_ARG;
  if (!snv_valid_ids(ids, n_tokens)) return SONIVA_E_INVALID_ARG;
  return snv_request(SONIVA_REQ_PREFILL, ids, n_tokens, nullptr);
}

extern "C" int soniva_step(const soniva_sampling_cfg *cfg, int32_t *out_tokens, int *n_out) {
  if (!cfg || !out_tokens || !n_out) return SONIVA_E_INVALID_ARG;
  if (!snv_valid_cfg(cfg)) return SONIVA_E_INVALID_ARG;
  const int rc = snv_request(SONIVA_REQ_STEP, nullptr, 0, cfg);
  if (rc != SONIVA_OK) return rc;
  std::lock_guard<std::mutex> lk(g_mu);
  const int n = g_out_n;              // 1..4 on greedy MTP, 1 on sampled / plain
  if (n < 0 || n > 4) return SONIVA_E_INTERNAL;
  for (int i = 0; i < n; ++i) out_tokens[i] = g_out_toks[i];
  *n_out = n;
  return SONIVA_OK;
}

/* M3: per-request speculation counters. out[0]=rounds, out[1]=tokens emitted,
 * out[2..5]=accept histogram (a=0..3 drafts accepted in a round). Reset at prefill. */
extern "C" int soniva_mtp_stats(int32_t *out) {
  if (!out) return SONIVA_E_INVALID_ARG;
  std::lock_guard<std::mutex> lk(g_mu);
  out[0] = (int32_t)g_mtp_rounds;
  out[1] = (int32_t)g_mtp_tokens;
  out[2] = g_mtp_acc[0]; out[3] = g_mtp_acc[1];
  out[4] = g_mtp_acc[2]; out[5] = g_mtp_acc[3];
  return SONIVA_OK;
}

extern "C" void soniva_reset(void) {
  snv_request(SONIVA_REQ_RESET, nullptr, 0, nullptr);
}

extern "C" void soniva_shutdown(void) {
  {
    std::lock_guard<std::mutex> lk(g_mu);
    g_done = false;
    g_req = SONIVA_REQ_SHUTDOWN;
  }
  g_cv.notify_all();
  if (g_engine_thread.joinable()) g_engine_thread.join();
}

extern "C" const char *soniva_version(void) {
  return "soniva-infer 0.2-m4 (engine_fp8s 2accbd2d, chunked prefill + MTP spec + HIP graphs + sessions)";
}

extern "C" int soniva_pos(void) { return g_pos; }
extern "C" int soniva_ctx(void) { return g_ctx_v; }
extern "C" int soniva_vocab(void) { return VOCAB; }

// ------------------------------------------------------------------ v0.2 sessions
extern "C" int64_t soniva_session_create(const char *key) {
  if (!key || !key[0]) return SONIVA_E_INVALID_ARG;
  if (std::strlen(key) > 512) return SONIVA_E_INVALID_ARG;
  const int rc = snv_submit(SONIVA_REQ_SESS_CREATE, nullptr, 0, nullptr, -1, key);
  if (rc != SONIVA_OK) return rc;
  std::lock_guard<std::mutex> lk(g_mu);
  return g_req_out_handle;
}

extern "C" int soniva_session_destroy(int64_t h) {
  if (h < 0 || h >= SNV_MAX_SESSIONS) return SONIVA_E_NO_SESSION;
  return snv_submit(SONIVA_REQ_SESS_DESTROY, nullptr, 0, nullptr, h, nullptr);
}

extern "C" int soniva_session_bind(int64_t h, int *swapped) {
  if (!swapped) return SONIVA_E_INVALID_ARG;
  if (h < 0 || h >= SNV_MAX_SESSIONS) return SONIVA_E_NO_SESSION;
  const int rc = snv_submit(SONIVA_REQ_SESS_BIND, nullptr, 0, nullptr, h, nullptr);
  if (rc != SONIVA_OK) return rc;
  std::lock_guard<std::mutex> lk(g_mu);
  *swapped = g_req_out_swapped;
  return SONIVA_OK;
}

extern "C" int soniva_session_offload(int64_t h) {
  if (h < 0 || h >= SNV_MAX_SESSIONS) return SONIVA_E_NO_SESSION;
  return snv_submit(SONIVA_REQ_SESS_OFFLOAD, nullptr, 0, nullptr, h, nullptr);
}

extern "C" int soniva_session_restore(int64_t h) {
  if (h < 0 || h >= SNV_MAX_SESSIONS) return SONIVA_E_NO_SESSION;
  return snv_submit(SONIVA_REQ_SESS_BIND, nullptr, 0, nullptr, h, nullptr);
}

extern "C" int soniva_session_reset(int64_t h) {
  if (h < 0 || h >= SNV_MAX_SESSIONS) return SONIVA_E_NO_SESSION;
  return snv_submit(SONIVA_REQ_SESS_RESET, nullptr, 0, nullptr, h, nullptr);
}

extern "C" int soniva_session_stats(int64_t h, int64_t *out) {
  if (!out) return SONIVA_E_INVALID_ARG;
  if (h < 0 || h >= SNV_MAX_SESSIONS) return SONIVA_E_NO_SESSION;
  const int rc = snv_submit(SONIVA_REQ_SESS_STATS, nullptr, 0, nullptr, h, nullptr);
  if (rc != SONIVA_OK) return rc;
  std::lock_guard<std::mutex> lk(g_mu);
  for (int i = 0; i < 10; ++i) out[i] = g_req_stats[i];
  return SONIVA_OK;
}

extern "C" int soniva_session_lru(int64_t *out, int max) {
  if (!out || max <= 0) return SONIVA_E_INVALID_ARG;
  const int rc = snv_submit(SONIVA_REQ_SESS_LRU, nullptr, 0, nullptr, -1, nullptr);
  if (rc != SONIVA_OK) return rc;
  std::lock_guard<std::mutex> lk(g_mu);
  const int n = std::min(g_req_lru_n, max);
  for (int i = 0; i < n; ++i) out[i] = g_req_lru[i];
  return n;
}

extern "C" int soniva_prefill_delta(const int32_t *ids, int n, int *reused, int *prefilled) {
  if (!ids || !reused || !prefilled) return SONIVA_E_INVALID_ARG;
  if (n <= 0 || n > SNV_CTX_MAX) return SONIVA_E_INVALID_ARG;
  if (!snv_valid_ids(ids, n)) return SONIVA_E_INVALID_ARG;
  const int rc = snv_submit(SONIVA_REQ_PREFILL_DELTA, ids, n, nullptr, -1, nullptr);
  if (rc != SONIVA_OK) return rc;
  std::lock_guard<std::mutex> lk(g_mu);
  *reused = g_req_out_reused;
  *prefilled = g_req_out_prefilled;
  return SONIVA_OK;
}

extern "C" int soniva_step_rewind(int keep) {
  if (keep < 1) return SONIVA_E_INVALID_ARG;
  return snv_submit(SONIVA_REQ_REWIND, nullptr, 0, nullptr, (int64_t)keep, nullptr);
}

/* ------------------------------------------------------------------ v0.2b slices
 * A long prefill can be split so the scheduler interleaves decode rounds for
 * other sessions between its chunks.  begin() computes the prefix match against
 * the bound session's history and allocates the score buffers; slice(budget)
 * runs one chunk (capped at 256 tokens) and reports whether the prompt is done.
 * `reused`/`prefilled` from begin() are the same numbers soniva_prefill_delta
 * reports; slice() reports the running prefilled count.  A session that is
 * swapped out mid-run keeps its partial KV, and restore() resumes it.
 */
extern "C" int soniva_prefill_begin(const int32_t *ids, int n, int *reused, int *prefilled) {
  if (!ids || !reused || !prefilled) return SONIVA_E_INVALID_ARG;
  if (n <= 0 || n > SNV_CTX_MAX) return SONIVA_E_INVALID_ARG;
  if (!snv_valid_ids(ids, n)) return SONIVA_E_INVALID_ARG;
  const int rc = snv_submit(SONIVA_REQ_PREFILL_BEGIN, ids, n, nullptr, -1, nullptr);
  if (rc != SONIVA_OK) return rc;
  std::lock_guard<std::mutex> lk(g_mu);
  *reused = g_req_out_reused;
  *prefilled = g_req_out_prefilled;
  return SONIVA_OK;
}

extern "C" int soniva_prefill_slice(int budget, int *done, int *prefilled) {
  if (!done || !prefilled) return SONIVA_E_INVALID_ARG;
  if (budget <= 0) return SONIVA_E_INVALID_ARG;
  const int rc = snv_submit(SONIVA_REQ_PREFILL_SLICE, nullptr, 0, nullptr, (int64_t)budget, nullptr);
  if (rc != SONIVA_OK) return rc;
  std::lock_guard<std::mutex> lk(g_mu);
  *done = g_req_out_done;
  *prefilled = g_req_out_prefilled;
  return SONIVA_OK;
}

extern "C" int soniva_cancel(void) {
  // Cooperative: the prefill loop checks this at every 256-token chunk boundary.
  g_cancel_req.store(true);
  return SONIVA_OK;
}

// -------------------------------------------------------------- v0.2b pool stats
extern "C" int64_t soniva_pool_committed(void) { return (int64_t)g_pool_committed; }
extern "C" int64_t soniva_pool_budget(void) { return (int64_t)g_pool_budget; }
extern "C" int64_t soniva_pool_tokens(void) { return (int64_t)g_pool_tokens; }

extern "C" int soniva_last_logits(float *out, int max_n) {
  if (!out || max_n <= 0) return SONIVA_E_INVALID_ARG;
  if (!g_lm_logits0) return SONIVA_E_NOT_READY;
  const int n = std::min(max_n, VOCAB_L);
  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipMemcpy(out, g_lm_logits0, (size_t)n * 4, hipMemcpyDeviceToHost));
  return n;
}

/* Fidelity probe: one KV row of rank 0, from the bf16 working set (the values the
 * decode path actually reads) or from a session's FP8 pool region.  The caller
 * dequantises the pool row itself (E4M3 + scale), so the comparison is exact. */
extern "C" int soniva_debug_kv_row(int t, int token, uint16_t *out, int max_n) {
  if (!out || t < 0 || t >= g_nkvt || token < 0) return SONIVA_E_INVALID_ARG;
  const int n = std::min(max_n, HD);
  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipMemcpy(out, (const uint16_t *)g_kvt[0][t] + (size_t)token * HD,
                      (size_t)n * 2, hipMemcpyDeviceToHost));
  return n;
}

extern "C" int soniva_debug_pool_row(int64_t h, int t, int token, uint8_t *out, float *scale) {
  if (!out || !scale) return SONIVA_E_INVALID_ARG;
  if (h < 0 || h >= SNV_MAX_SESSIONS || !g_sess[h].used) return SONIVA_E_NO_SESSION;
  if (t < 0 || t >= g_nkvt || token < 0 || token >= g_sess[h].cap) return SONIVA_E_INVALID_ARG;
  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipMemcpy(out, g_sess[h].kv8[0] + (size_t)t * g_sess[h].cap * HD + (size_t)token * HD,
                      HD, hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(scale, g_sess[h].kvsc[0] + (size_t)t * g_sess[h].cap + token, 4,
                      hipMemcpyDeviceToHost));
  return HD;
}
