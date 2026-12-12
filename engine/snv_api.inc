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

static int snv_request(int req, const int32_t *ids, int n, const soniva_sampling_cfg *cfg) {
  std::unique_lock<std::mutex> lk(g_mu);
  if (!g_engine_ready || g_engine_failed) return SONIVA_E_NOT_READY;
  if (req == SONIVA_REQ_PREFILL) {
    // g_ctx_v is written before g_engine_ready is published, so it is stable
    // once the ready check above passes.
    if (n > g_ctx_v) return SONIVA_E_CTX_OVERFLOW;
    g_req_ids.assign(ids, ids + n);
    g_req_n = n;
  }
  if (cfg) g_req_cfg = *cfg;
  g_done = false;
  g_req = req;
  g_cv.notify_all();
  g_cv.wait(lk, [] { return g_done; });
  return g_rc;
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
  if (n_tokens <= 0 || n_tokens > 65536) return SONIVA_E_INVALID_ARG;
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
  return "soniva-infer 0.2-m3 (engine_fp8s 2accbd2d, chunked prefill + MTP spec + HIP graphs)";
}

extern "C" int soniva_pos(void) { return g_pos; }
extern "C" int soniva_ctx(void) { return g_ctx_v; }
extern "C" int soniva_vocab(void) { return VOCAB; }
