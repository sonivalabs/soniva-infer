// ============================================================================
// snv_hosttopk.inc — Backlog #7: parallel host top-k for snv_build_dist().
//
// The `temp > 0` speculative rejection-sampling path builds up to 7 sampling
// distributions per round (1 pending + 3 drafts + up to 4 verify rows).  Each
// snv_build_dist() call scans all VOCAB logits with a scan + min-heap of the K
// best (root = worst kept, total order (logit desc, id asc)).  That scan is the
// dominant host cost of the round (~0.18-0.25 ms per distribution).
//
// This header splits the scan across NW=4 vocabulary shards on a persistent
// host worker pool (the calling thread is worker 0, NW-1 helpers are started
// lazily and spin briefly between jobs so back-to-back transforms pay ~1.5 us
// of wake-up instead of a condition-variable round trip).
//
// Exactness: every shard runs the *same* scan + min-heap on its own contiguous
// range and returns its top-K sorted under the same total order.  Any element
// outside its shard's top-K has at least K elements in that shard better than
// it, so it cannot be in the global top-K; the k-way merge of the NW sorted
// shard lists under the same comparator therefore reproduces the serial result
// bit-for-bit (same ids, same order).  The softmax / top-p truncation /
// normalisation that follows stays on the kept K list, in the same order and
// with the same arithmetic as before, so the returned (idx, p) is identical to
// the serial reference.
//
// Pure host C++ (no HIP); included by engine/snv_prelude.inc and by the
// standalone test harness engine/test_hosttopk.cpp.
// ============================================================================
#ifndef SNV_HOSTTOPK_INC
#define SNV_HOSTTOPK_INC

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace snvht {

// Host workers: the M=4 verify (TP=4) and the 4 vocabulary shards are both 4.
static constexpr int NW = 4;

// Total order used everywhere in the sampler: higher logit first, lower id on
// a tie.  Strict (the id breaks every tie), so any subset has a unique order.
static inline bool better(const std::pair<float, int> &a, const std::pair<float, int> &b) {
  return a.first > b.first || (a.first == b.first && a.second < b.second);
}

// Min-heap under `better`: the root is the worst kept entry.
static void sift_down(std::vector<std::pair<float, int>> &h, int i) {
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
}

// Top-K of lg[lo..hi) under `better()`, sorted (best first), heap root = worst.
// Identical arithmetic to the serial snv_build_dist() scan; ids are global.
static void topk_scan(const float *lg, int lo, int hi, int K,
                      std::vector<std::pair<float, int>> &out) {
  out.clear();
  const int len = hi - lo;
  const int kp = (K < len) ? K : len;
  if ((int)out.capacity() < kp) out.reserve((size_t)kp);
  for (int i = 0; i < kp; ++i) out.push_back(std::make_pair(lg[lo + i], lo + i));
  for (int i = kp / 2 - 1; i >= 0; --i) sift_down(out, i);
  for (int i = kp; i < len; ++i) {
    const std::pair<float, int> cand(lg[lo + i], lo + i);
    if (better(cand, out[0])) { out[0] = cand; sift_down(out, 0); }
  }
  std::sort(out.begin(), out.end(), better);
}

// k-way merge of sorted shard lists into one sorted top-K list (same order).
// At most K entries; fewer only if the lists hold fewer than K in total.
static void topk_merge(const std::vector<std::pair<float, int>> *lists, int nl, int K,
                       std::vector<std::pair<float, int>> &out) {
  out.clear();
  if ((int)out.capacity() < K) out.reserve((size_t)K);
  int pos[NW] = {0, 0, 0, 0};
  for (int k = 0; k < K; ++k) {
    int best = -1;
    for (int s = 0; s < nl; ++s) {
      if (pos[s] >= (int)lists[s].size()) continue;
      if (best < 0 || better(lists[s][pos[s]], lists[best][pos[best]])) best = s;
    }
    if (best < 0) break;
    out.push_back(lists[best][pos[best]]);
    ++pos[best];
  }
}

// Persistent worker pool.  The calling thread executes task 0 itself, so a
// 4-shard job only wakes NW-1 helpers.  Jobs are plain function pointers plus
// an opaque context (no std::function / heap allocation on the hot path).
class Pool {
 public:
  using JobFn = void (*)(int shard, void *ctx);

  Pool() = default;
  Pool(const Pool &) = delete;
  Pool &operator=(const Pool &) = delete;
  ~Pool() { stop(); }

  bool started() const { return started_; }

  void start() {
    if (started_) return;
    stop_.store(false, std::memory_order_release);
    gen_.store(0, std::memory_order_release);
    active_.store(0, std::memory_order_release);
    for (int w = 0; w < NW - 1; ++w) {
      th_[w] = std::thread([this, w]() { worker_loop(w + 1); });
    }
    started_ = true;
  }

  // Stop and join the helpers.  Safe to call when never started.
  void stop() {
    if (!started_) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
    for (int w = 0; w < NW - 1; ++w)
      if (th_[w].joinable()) th_[w].join();
    started_ = false;
    fn_ = nullptr;
    ctx_ = nullptr;
    n_ = 0;
    gen_.store(0, std::memory_order_release);
    active_.store(0, std::memory_order_release);
  }

  // Test hook: 0 forces every job through the condvar wake path instead of the
  // hot spin loop (the lost-wakeup regression stress).  Call before run().
  void set_spin_iters(int n) { spin_iters_ = n < 0 ? 0 : n; }

  // Run fn(i, ctx) for i = 0..n-1 across the pool; blocks until all complete.
  // n <= NW (the only caller uses n == NW); for n <= 1 runs inline.
  void run(int n, JobFn fn, void *ctx) {
    if (n <= 0) return;
    if (n == 1) { fn(0, ctx); return; }
    if (!started_) start();
    {
      // Publish the job while holding mu_, the mutex the helpers' wait
      // predicate is evaluated under.  Publishing outside mu_ leaves a window
      // where a helper checks `gen_ == seen` (false -> it is about to wait),
      // is preempted before entering pthread_cond_wait, and misses the
      // notify_all that lands in between; it then sleeps forever while the
      // caller spins on active_ < NW-1.  Holding mu_ closes that window: the
      // caller cannot increment gen_ until the helper is inside the wait.
      std::lock_guard<std::mutex> lk(mu_);
      fn_ = fn;
      ctx_ = ctx;
      n_ = n;
      active_.store(0, std::memory_order_release);
      gen_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();
    fn(0, ctx);
    // Wait for the NW-1 helpers.  Normal waits are tens of microseconds, so
    // the clock is sampled only after 65536 pause iterations; if a wait
    // reaches 10 ms, re-broadcast the condvar (defence in depth: a missed wake
    // must not hang the engine) and log once.
    uint64_t spins = 0;
    bool logged = false;
    auto t0 = std::chrono::steady_clock::now();
    while (active_.load(std::memory_order_acquire) < NW - 1) {
#if defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#elif defined(__aarch64__)
      asm volatile("yield" ::: "memory");
#endif
      if ((++spins & 0xFFFFu) == 0u) {
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - t0).count();
        if (ms >= 10.0) {
          if (!logged) {
            logged = true;
            std::fprintf(stderr,
                         "snvht::Pool: waited %.1f ms for helpers (gen=%d active=%d); re-notify\n",
                         ms, gen_.load(std::memory_order_acquire),
                         active_.load(std::memory_order_acquire));
          }
          cv_.notify_all();
          t0 = now;
        }
      }
    }
  }

 private:
  // Brief spin so the burst of transforms inside one sampled round stays hot.
  // ~1.5 ms on Zen3; covers one GPU chain step in the same round.
  static constexpr int DEFAULT_SPIN_ITERS = 60000;
  int spin_iters_ = DEFAULT_SPIN_ITERS;

  void worker_loop(int wid) {
    int seen = 0;
    const int spin_limit = spin_iters_;
    for (;;) {
      // Brief spin so the burst of transforms inside one sampled round stays hot.
      int s = 0;
      while (gen_.load(std::memory_order_acquire) == seen &&
             !stop_.load(std::memory_order_acquire) && s < spin_limit) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
        ++s;
      }
      if (stop_.load(std::memory_order_acquire)) return;
      if (gen_.load(std::memory_order_acquire) == seen) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() {
          return gen_.load(std::memory_order_acquire) != seen ||
                 stop_.load(std::memory_order_acquire);
        });
        if (stop_.load(std::memory_order_acquire)) return;
      }
      seen = gen_.load(std::memory_order_acquire);
      const JobFn fn = fn_;
      void *const ctx = ctx_;
      const int n = n_;
      for (int i = wid; i < n; i += NW) fn(i, ctx);
      active_.fetch_add(1, std::memory_order_release);
    }
  }

  std::thread th_[NW - 1];
  std::atomic<int> gen_{0};
  std::atomic<int> active_{0};
  std::atomic<bool> stop_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  bool started_ = false;
  JobFn fn_ = nullptr;
  void *ctx_ = nullptr;
  int n_ = 0;
};

}  // namespace snvht

#endif  // SNV_HOSTTOPK_INC
