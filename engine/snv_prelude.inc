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
#include "snv_hosttopk.inc"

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
// verify pass and return 1..4 accepted tokens per soniva_step.
// v0.3 sampled speculative decode: the same M=4 verify pass already writes its
// 4 x VOCAB_L target logits per rank (s->vlm_logits); sampled requests now run
// exact rejection sampling against those logits and the drafter's per-step logits
// (Leviathan et al.).  SONIVA_SPEC_SAMPLED=0 forces the plain M=1 host sampler.
static bool g_mtp_greedy = true;
static bool g_spec_sampled = true;   // SONIVA_SPEC_SAMPLED != 0
// g_spec_armed: g_pending_tok is a token already decided by a sampled speculative
// round (sampled / accepted draft / residual / bonus) but not yet fed to the target.
static bool g_spec_armed = false;
// pinned host staging for the sampled speculative round:
//   vlogits [4 rows][TP ranks][VOCAB_L], dlogits [3 draft steps][TP ranks][VOCAB_L]
static float *g_spec_vlogits_h = nullptr;
static float *g_spec_dlogits_h = nullptr;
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
// Sprint B escape hatch: SONIVA_PREFILL_OPT=0 restores the legacy MoE expert
// kernels (snv_gate_up_m / snv_down_m) for A/B without rebuilding.
static bool g_prefill_opt = true;
// Backlog #3: fused causal prefill attention (snv_attn_flash_c) replaces the
// S/P global-memory path for the 12 full-attention layers.  SONIVA_FLASH_PREFILL=0
// restores the legacy scores/softmax/pv kernels (and the static + transient
// S/P score buffers they need) for A/B without rebuilding.
static bool g_flash_prefill = true;
static double g_tlast = 0.0;
static std::map<std::string, double> g_tprof;

// ---------------------------------------------------------------- host sampler
// Greedy (temperature <= 0) never reaches this: the locked device argmax path is
// used unchanged. Non-greedy pulls the four vocab shards (4 x 62080 f32 = 993 KB)
// and samples on the host.
//
// v0.3: the distribution transform (repetition penalty over the last 256 tokens,
// temperature, top_k order, top_p nucleus) is factored into snv_build_dist() so
// the sampled speculative round applies *exactly* the same transform to the
// target logits p and to the drafter logits q as the plain M=1 sampler.  The
// rejection rule below is Leviathan et al. (arXiv 2211.17192): accept d ~ q with
// probability min(1, p(d)/q(d)); on rejection draw from norm(max(0, p - q)).
static uint64_t g_rng_state = 0x9E3779B97F4A7C15ull;
static inline uint32_t snv_rand_u32() {
  g_rng_state ^= g_rng_state << 13;
  g_rng_state ^= g_rng_state >> 7;
  g_rng_state ^= g_rng_state << 17;
  return (uint32_t)(g_rng_state >> 32);
}
static inline void snv_rng_reseed(uint32_t seed) {
  g_rng_state = 0x9E3779B97F4A7C15ull ^ ((uint64_t)seed * 0x2545F4914F6CDD1Dull);
}
static inline double snv_uniform() { return (double)snv_rand_u32() / 4294967296.0; }

// Repetition-penalty window: the last <= 256 token ids of
//   hist[0..glen) followed by extra[0..nextra)
// (duplicates kept in order, as the plain sampler applies the penalty per entry).
static void snv_hist_window(const std::vector<int> &hist, int glen,
                            const int *extra, int nextra, std::vector<int> &win) {
  win.clear();
  const int total = glen + nextra;
  const int start = std::max(0, total - 256);
  for (int i = start; i < glen; ++i) win.push_back(hist[i]);
  for (int i = std::max(0, start - glen); i < nextra; ++i) win.push_back(extra[i]);
}

// Backlog #7: parallel host top-k (engine/snv_hosttopk.inc).  snv_build_dist()
// fans the vocabulary scan across snvht::NW shard workers on a persistent host
// pool; the k-way merge of sorted shard lists reproduces the serial top-K
// bit-for-bit.  SONIVA_HOST_PARALLEL=0 restores the serial scan for A/B.
static bool g_host_parallel = true;
static snvht::Pool g_host_pool;
// Per-shard top-K outputs and the merged list (engine-thread only: a single
// distribution is sharded at a time; every call site is on the engine thread).
static std::vector<std::pair<float, int>> g_ht_shards[snvht::NW];
static std::vector<std::pair<float, int>> g_ht_merged;
static constexpr int SNV_HT_KMAX = 8192;   // larger K keeps the serial scan
struct SnvHtShardJob {
  const float *lg;
  int n;
  int K;
  int chunk;
};
static void snv_ht_shard_job(int s, void *ctx) {
  const SnvHtShardJob *j = (const SnvHtShardJob *)ctx;
  const int lo = s * j->chunk;
  const int hi = (s + 1 == snvht::NW) ? j->n : lo + j->chunk;
  snvht::topk_scan(j->lg, lo, hi, j->K, g_ht_shards[s]);
}
static void snv_host_pool_stop() { g_host_pool.stop(); }

// Build the truncated, normalised sampling distribution from `lg` (VOCAB floats,
// modified in place only for the repetition-penalty window).  Same semantics as
// the plain sampler: penalty over `win` (per occurrence, in order), temperature,
// top_k selection under the (logit desc, id asc) total order, softmax, top_p
// nucleus truncation, normalisation.
//
// Temperature is folded into the kept entries only: dividing by temp > 0 is
// monotone, so the top_k order is unchanged and the whole-vocab scale pass (a
// 248320-element division per distribution, ~0.2 ms of the old 0.32 ms build)
// is gone.  idx_out = kept token ids (descending prob), p_out = normalised
// probabilities.
static void snv_build_dist(const soniva_sampling_cfg &cfg, const std::vector<int> &win,
                           float *lg, std::vector<int> &idx_out, std::vector<double> &p_out) {
  static std::vector<int> idx((size_t)VOCAB);
  static std::vector<double> p((size_t)VOCAB);
  static std::vector<float> scaled;
  const float pen = (cfg.repetition_penalty > 0.f) ? cfg.repetition_penalty : 1.f;
  if (pen != 1.f) {
    for (size_t i = 0; i < win.size(); ++i) {
      const int t = win[i];
      if (t < 0 || t >= VOCAB) continue;
      lg[t] = (lg[t] > 0.f) ? lg[t] / pen : lg[t] * pen;
    }
  }
  const float temp = (cfg.temperature > 0.f) ? cfg.temperature : 1.f;
  const int K = (cfg.top_k > 0) ? std::min<int>(cfg.top_k, VOCAB) : VOCAB;
  const bool trunc_p = (cfg.top_p > 0.f && cfg.top_p < 1.f);
  if (K == VOCAB && !trunc_p) {
    // No truncation (top_k == 0, top_p == 1): skip the sort entirely.  Sampling
    // only needs the normalised probabilities; enumeration order does not change
    // the distribution.
    if (temp != 1.f)
      for (int i = 0; i < VOCAB; ++i) lg[i] /= temp;
    double mx = lg[0];
    for (int i = 1; i < VOCAB; ++i) if (lg[i] > mx) mx = lg[i];
    p.resize((size_t)VOCAB);
    double sum = 0.0;
    for (int i = 0; i < VOCAB; ++i) { p[i] = exp((double)lg[i] - mx); sum += p[i]; }
    idx_out.resize((size_t)VOCAB);
    p_out.resize((size_t)VOCAB);
    for (int i = 0; i < VOCAB; ++i) { idx_out[i] = i; p_out[i] = p[i] / sum; }
    return;
  }
  auto better = [](const std::pair<float, int> &a, const std::pair<float, int> &b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  };
  auto sift_down = [&](std::vector<std::pair<float, int>> &h, int i) {
    const int n = (int)h.size();
    for (;;) {
      const int l = 2 * i + 1, r = 2 * i + 2;
      int m = i;
      if (l < n && better(h[m], h[l])) m = l;
      if (r < n && better(h[m], h[r])) m = r;
      if (m == i) break;
      std::swap(h[i], h[m]);
      i = m;
    }
  };
  if (K < VOCAB) {
    // Top-K by scan + min-heap of the K best (root = worst kept).  Same set and
    // order as std::partial_sort under the total order (logit desc, id asc).
    // Backlog #7: with the host pool enabled the scan runs on snvht::NW vocab
    // shards and the sorted shard lists are merged under the same total order —
    // bit-identical idx/p to the serial scan below (each shard's top-K covers
    // every global top-K candidate; see snv_hosttopk.inc).
    bool sharded = false;
    if (g_host_parallel && K <= SNV_HT_KMAX && (VOCAB % snvht::NW) == 0) {
      SnvHtShardJob job;
      job.lg = lg; job.n = VOCAB; job.K = K; job.chunk = VOCAB / snvht::NW;
      g_host_pool.run(snvht::NW, snv_ht_shard_job, &job);
      snvht::topk_merge(g_ht_shards, snvht::NW, K, g_ht_merged);
      if ((int)g_ht_merged.size() == K) {
        for (int i = 0; i < K; ++i) idx[i] = g_ht_merged[i].second;
        sharded = true;
      }
    }
    if (!sharded) {
      std::vector<std::pair<float, int>> heap;
      heap.reserve((size_t)K);
      for (int i = 0; i < K; ++i) heap.push_back(std::make_pair(lg[i], i));
      for (int i = K / 2 - 1; i >= 0; --i) sift_down(heap, i);
      for (int i = K; i < VOCAB; ++i) {
        const std::pair<float, int> cand(lg[i], i);
        if (better(cand, heap[0])) { heap[0] = cand; sift_down(heap, 0); }
      }
      std::sort(heap.begin(), heap.end(), better);
      for (int i = 0; i < K; ++i) idx[i] = heap[i].second;
    }
  } else {
    std::iota(idx.begin(), idx.end(), 0);
    auto cmp = [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); };
    std::sort(idx.begin(), idx.end(), cmp);
  }
  scaled.resize((size_t)K);
  for (int i = 0; i < K; ++i) scaled[i] = lg[idx[i]] / temp;
  const double mx = scaled[0];
  double sum = 0.0;
  for (int i = 0; i < K; ++i) { p[i] = exp((double)scaled[i] - mx); sum += p[i]; }
  int keep = K;
  if (trunc_p) {
    double acc = 0.0;
    for (int i = 0; i < K; ++i) {
      acc += p[i] / sum;
      if (acc >= cfg.top_p) { keep = i + 1; break; }
    }
  }
  double total = 0.0;
  for (int i = 0; i < keep; ++i) total += p[i];
  idx_out.assign(idx.begin(), idx.begin() + keep);
  p_out.resize((size_t)keep);
  for (int i = 0; i < keep; ++i) p_out[i] = p[i] / total;
}

// One draw from a distribution built by snv_build_dist(): the same cumulative
// rule (and the same p[i]/total then running-sum arithmetic) as the plain sampler.
static int snv_dist_draw(const std::vector<int> &idx, const std::vector<double> &p, double r) {
  double acc = 0.0;
  for (size_t i = 0; i < idx.size(); ++i) {
    acc += p[i];
    if (r < acc) return idx[i];
  }
  return idx.empty() ? -1 : idx.back();
}

// Probability of `tok` in a distribution built by snv_build_dist() (0 if pruned).
static double snv_dist_prob(const std::vector<int> &idx, const std::vector<double> &p, int tok) {
  for (size_t i = 0; i < idx.size(); ++i) if (idx[i] == tok) return p[i];
  return 0.0;
}

static int soniva_sample_from_logits(const soniva_sampling_cfg &cfg, const std::vector<int> &hist) {
  static std::vector<float> lg((size_t)VOCAB);
  for (int d = 0; d < TP; ++d) {
    HIP_CHECK(hipSetDevice(d));
    HIP_CHECK(hipMemcpy(lg.data() + (size_t)d * VOCAB_L, g_lm_logits[d], (size_t)VOCAB_L * 4,
                        hipMemcpyDeviceToHost));
  }
  HIP_CHECK(hipSetDevice(0));
  if (cfg.seed) snv_rng_reseed(cfg.seed);
  static std::vector<int> win, idx;
  static std::vector<double> p;
  snv_hist_window(hist, (int)hist.size(), nullptr, 0, win);
  snv_build_dist(cfg, win, lg.data(), idx, p);
  return snv_dist_draw(idx, p, snv_uniform());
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
// Shared S/P score-buffer ownership flag (Sprint A): only one prefill chunk may
// be in flight on the one shared score buffer at a time.
static std::atomic<bool> g_score_busy{false};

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
