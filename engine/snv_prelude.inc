// ============================================================================
// soniva-infer M1 prelude — chunk constants, serving-thread state, sampler.
// Inserted before soniva_setup(); the chunk kernels follow immediately after.
// ============================================================================
#include <mutex>
#include <condition_variable>
#include <functional>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <map>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include "soniva_infer.h"

constexpr int SNV_CMAX = 256;
constexpr int SNV_MG = 8;
constexpr int SNV_LDA = 72;
constexpr int SNV_LDB = 72;
// Hard KV ceiling. The model's native window is 262144 (config
// max_position_embeddings); the library clamps any larger request to the 65536
// default, and prefill rejects n_tokens above this.
constexpr int SNV_CTX_MAX = 262144;

enum {
  SONIVA_REQ_NONE = 0,
  SONIVA_REQ_PREFILL = 1,
  SONIVA_REQ_STEP = 2,
  SONIVA_REQ_RESET = 3,
  SONIVA_REQ_SHUTDOWN = 4,
  SONIVA_REQ_SESS_CREATE = 5,
  SONIVA_REQ_SESS_DESTROY = 6,
  SONIVA_REQ_SESS_BIND = 7,
  SONIVA_REQ_SESS_OFFLOAD = 8,
  SONIVA_REQ_SESS_STATS = 9,
  SONIVA_REQ_PREFILL_DELTA = 10,
  SONIVA_REQ_SESS_RESET = 11,
  SONIVA_REQ_SESS_LRU = 12,
  SONIVA_REQ_REWIND = 13,
  SONIVA_REQ_PREFILL_BEGIN = 14,
  SONIVA_REQ_PREFILL_SLICE = 15
};

static std::mutex g_mu;
static std::condition_variable g_cv;
static int g_req = SONIVA_REQ_NONE, g_req_n = 0;
static bool g_done = false, g_engine_ready = false, g_engine_failed = false;
static std::vector<int32_t> g_req_ids;
static soniva_sampling_cfg g_req_cfg = {0.f, 1.f, 0, 1.f, 0u};
static int32_t g_out_toks[4] = {-1, -1, -1, -1};
static int g_out_n = 0, g_rc = 0;
// M3 MTP speculative decode: greedy requests run K drafter tokens + an M=4 target
// verify pass and return 1..4 accepted tokens per soniva_step. Sampled requests
// stay on the plain host-sampler path (the M=4 verify pass yields only the per-row
// argmax, not the four full logit vectors exact rejection sampling would need).
static bool g_mtp_greedy = true;
// per-request speculation counters (reset at prefill); exposed via soniva_mtp_stats
static long g_mtp_rounds = 0, g_mtp_tokens = 0;
static int g_mtp_acc[4] = {0, 0, 0, 0};
static std::thread g_engine_thread;

static std::function<int(int, int)> g_step;
static std::function<int(const int32_t *, int)> g_prefill_token;
static std::function<int(const int32_t *, int, int)> g_prefill_chunk;
static std::function<void()> g_reset_fn;
static int g_pos = 0, g_pending_tok = 0, g_ctx_v = 0;
// last greedy MTP round, for soniva_step_rewind(): base position and the target's
// per-row argmax (vid[r] = the token after position base+r).
static int g_last_mtp_base = -1;
static int g_last_mtp_vid[4] = {0, 0, 0, 0};
// A step() is only legal after a successful prefill() and before reset().
static bool g_prefilled = false;
static std::vector<int> g_hist;
static float *g_lm_logits[TP] = {nullptr, nullptr, nullptr, nullptr};
static int *g_best_id[TP] = {nullptr, nullptr, nullptr, nullptr};
static float *g_best_val[TP] = {nullptr, nullptr, nullptr, nullptr};
static int chunk_C = 0;
// Monotonic chunk-AllReduce epoch. It must NOT restart at 1 on every prefill:
// the peer flags live in device memory and only grow, so a restarted epoch makes
// every wait pass immediately and the sum races the DMA (measured: requests 2..N
// diverged from request 1 at token 2-9).
static int g_snv_epoch = 0;
static bool g_snvdbg = false;
static std::string g_snvdmp;
static bool g_snvtime = false;
static double g_tlast = 0.0;
static std::map<std::string, double> g_tprof;

// ---------------------------------------------------------------- host sampler
// Greedy (temperature <= 0) never reaches this: the locked device argmax path is
// used unchanged. Non-greedy pulls the four vocab shards (4 x 62080 f32 = 993 KB)
// and samples on the host.
static uint64_t g_rng_state = 0x9E3779B97F4A7C15ull;
static inline uint32_t snv_rand_u32() {
  g_rng_state ^= g_rng_state << 13;
  g_rng_state ^= g_rng_state >> 7;
  g_rng_state ^= g_rng_state << 17;
  return (uint32_t)(g_rng_state >> 32);
}

static int soniva_sample_from_logits(const soniva_sampling_cfg &cfg, const std::vector<int> &hist) {
  static std::vector<float> lg((size_t)VOCAB);
  static std::vector<int> idx((size_t)VOCAB);
  static std::vector<double> p((size_t)VOCAB);
  for (int d = 0; d < TP; ++d) {
    HIP_CHECK(hipSetDevice(d));
    HIP_CHECK(hipMemcpy(lg.data() + (size_t)d * VOCAB_L, g_lm_logits[d], (size_t)VOCAB_L * 4,
                        hipMemcpyDeviceToHost));
  }
  HIP_CHECK(hipSetDevice(0));
  if (cfg.seed) g_rng_state = 0x9E3779B97F4A7C15ull ^ ((uint64_t)cfg.seed * 0x2545F4914F6CDD1Dull);
  const float pen = (cfg.repetition_penalty > 0.f) ? cfg.repetition_penalty : 1.f;
  if (pen != 1.f) {
    const int start = std::max(0, (int)hist.size() - 256);
    for (int i = start; i < (int)hist.size(); ++i) {
      const int t = hist[i];
      if (t < 0 || t >= VOCAB) continue;
      lg[t] = (lg[t] > 0.f) ? lg[t] / pen : lg[t] * pen;
    }
  }
  const float temp = (cfg.temperature > 0.f) ? cfg.temperature : 1.f;
  if (temp != 1.f)
    for (int i = 0; i < VOCAB; ++i) lg[i] /= temp;
  const int K = (cfg.top_k > 0) ? std::min<int>(cfg.top_k, VOCAB) : VOCAB;
  std::iota(idx.begin(), idx.end(), 0);
  auto cmp = [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); };
  if (K < VOCAB) std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), cmp);
  else std::sort(idx.begin(), idx.end(), cmp);
  const double mx = lg[idx[0]];
  double sum = 0.0;
  for (int i = 0; i < K; ++i) { p[i] = exp((double)lg[idx[i]] - mx); sum += p[i]; }
  int keep = K;
  if (cfg.top_p > 0.f && cfg.top_p < 1.f) {
    double acc = 0.0;
    for (int i = 0; i < K; ++i) {
      acc += p[i] / sum;
      if (acc >= cfg.top_p) { keep = i + 1; break; }
    }
  }
  const double r = (double)snv_rand_u32() / 4294967296.0;
  double acc = 0.0, total = 0.0;
  for (int i = 0; i < keep; ++i) total += p[i];
  for (int i = 0; i < keep; ++i) {
    acc += p[i] / total;
    if (r < acc) return idx[i];
  }
  return idx[keep - 1];
}

// ---------------------------------------------------------------- v0.2 sessions
// v0.2b: per-session state lives in VRAM, not pinned host RAM.  KV is stored as
// E4M3 (one fp32 scale per (token, tensor) row) in a lazily grown device region;
// the fixed GDN/PLE/residual state is a per-session device block.  Both swap
// directions are D2D, so a bind no longer crosses PCIe.
constexpr int SNV_MAX_SESSIONS = 64;

struct SnvHostSess {
  bool used = false;
  std::string key;
  int cap = 0;                    // tokens the session's KV region can hold
  int pos = -1;                   // g_pos at last offload (-1: nothing decoded)
  int pending = 0;                // g_pending_tok at last offload
  bool mid = false;               // offloaded in the middle of a prefill run
  std::vector<int32_t> hist;      // prompt + generated, size == pos + 1
  void *fixed[TP] = {nullptr, nullptr, nullptr, nullptr};   // device: GDN/PLE/residual
  uint8_t *kv8[TP] = {nullptr, nullptr, nullptr, nullptr};  // device: E4M3 payload
  float *kvsc[TP] = {nullptr, nullptr, nullptr, nullptr};   // device: per-row scales
  long swaps = 0;
  long long swap_us = 0;
  long long alloc_us = 0;   // cumulative device-allocation time (first swap/growth)
  long long kv_us = 0;      // of which the KV region
  double last_used = 0.0;
};
static std::vector<SnvHostSess> g_sess;
// v0.2b FP8 KV pool accounting (per rank; all four ranks are identical). Read by
// the ABI for /health and by session_ensure for admission.
static size_t g_pool_committed = 0;      // KV payload + scales + fixed blocks
static size_t g_pool_budget = (size_t)5 << 30;
static long long g_pool_tokens = 0;      // sum of session caps, in tokens
// rank-0 logits pointer for the FP8 round-trip fidelity probe (soniva_last_logits)
static float *g_lm_logits0 = nullptr;
// Working-set KV tensor pointers (pool order: fa K, fa V per layer, then drafter
// K,V) for the KV round-trip fidelity probe. Stable for the process lifetime.
static void *g_kvt[TP][64];
static int g_nkvt = 0;
static int g_hot = -1;                       // session in the working set
static std::atomic<bool> g_cancel_req{false};

// Pinned host allocation (hipHostMalloc) with a pageable malloc fallback. Pinned
// matters: hipMemcpyAsync to pageable memory degrades to a blocking copy, which
// serialises the four ranks' swaps instead of running them in parallel.
static void *snv_host_alloc(size_t bytes, unsigned char &pinned) {
  void *p = nullptr;
  if (hipHostMalloc(&p, bytes, hipHostMallocDefault) == hipSuccess && p) {
    pinned = 1;
    return p;
  }
  // Pageable fallback: correct, but hipMemcpyAsync then degrades to a blocking
  // copy, so a swap serialises the four ranks. Warn once per allocation.
  fprintf(stderr, "snv_host_alloc: pinned alloc of %zu B failed, using malloc\n", bytes);
  pinned = 0;
  return malloc(bytes);
}
static void snv_host_free(void *p, unsigned char pinned) {
  if (!p) return;
  if (pinned) hipHostFree(p);
  else free(p);
}

// request payload/response slots for the session calls
static std::string g_req_key;
static int64_t g_req_handle = -1;
static int64_t g_req_out_handle = -1;
static int g_req_out_reused = 0, g_req_out_prefilled = 0, g_req_out_swapped = 0;
static int g_req_out_done = 0;   // prefill slice: 1 when the run reached the end
static long long g_req_out_swap_us = 0;
static int64_t g_req_stats[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
static int g_req_lru_n = 0;
static int64_t g_req_lru[SNV_MAX_SESSIONS];

// ---------------------------------------------------------------- chunk kernels
