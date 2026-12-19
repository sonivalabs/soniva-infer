// test_hosttopk.cpp — standalone host test for engine/snv_hosttopk.inc
// (Backlog #7: parallel host top-k).  No HIP, no GPU.
//
//   g++ -O2 -std=c++17 -pthread test_hosttopk.cpp -o test_hosttopk && ./test_hosttopk
//
// Verifies that the 4-shard scan + k-way merge reproduces the serial whole-vocab
// scan bit-for-bit (ids and order) across random, ascending, descending, all-equal
// and tie-heavy logits and across K in {1, 2, 20, 40, 1024, 8192}, and that both
// equal std::partial_sort under the (logit desc, id asc) total order.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "snv_hosttopk.inc"

static constexpr int VOCAB = 248320;

static int fails = 0;

static void check(bool ok, const char *what, int shape, int K) {
  if (!ok) {
    printf("FAIL %s shape=%d K=%d\n", what, shape, K);
    ++fails;
  }
}

static std::vector<float> make_logits(std::mt19937 &rng, int shape, int K) {
  std::vector<float> lg((size_t)VOCAB);
  if (shape == 0) {
    std::normal_distribution<float> nd(0.f, 3.0f);
    for (int i = 0; i < VOCAB; ++i) lg[i] = nd(rng);
    std::uniform_int_distribution<int> ud(0, VOCAB - 1);
    for (int k = 0; k < 8; ++k) lg[ud(rng)] = 6.f + (float)k * 0.1f;
  } else if (shape == 1) {
    for (int i = 0; i < VOCAB; ++i) lg[i] = (float)i;
  } else if (shape == 2) {
    for (int i = 0; i < VOCAB; ++i) lg[i] = (float)(VOCAB - i);
  } else if (shape == 3) {
    lg.assign(VOCAB, 1.5f);
  } else if (shape == 4) {
    std::normal_distribution<float> nd(0.f, 0.01f);
    for (int i = 0; i < VOCAB; ++i) lg[i] = nd(rng);
    for (int i = 0; i < VOCAB; i += 7) lg[i] = 2.0f;
    for (int i = 3; i < VOCAB; i += 11) lg[i] = 2.0f;   // tie blocks
  } else {
    // sorted by value only, all distinct, worst case for the shard top-K split
    for (int i = 0; i < VOCAB; ++i) lg[i] = (float)((i * 2654435761u) % 100003u) * 1e-3f;
  }
  (void)K;
  return lg;
}

static std::vector<std::pair<float, int>> reference_topk(const std::vector<float> &lg, int K) {
  std::vector<std::pair<float, int>> all((size_t)VOCAB);
  for (int i = 0; i < VOCAB; ++i) all[i] = std::make_pair(lg[i], i);
  auto cmp = [](const std::pair<float, int> &a, const std::pair<float, int> &b) {
    return snvht::better(a, b);
  };
  std::partial_sort(all.begin(), all.begin() + K, all.end(), cmp);
  all.resize((size_t)K);
  return all;
}

static double now_ms() {
  using clk = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

int main() {
  std::mt19937 rng(20261218);
  snvht::Pool pool;
  std::vector<std::pair<float, int>> shards[snvht::NW], merged;
  const int chunk = VOCAB / snvht::NW;

  const int Ks[] = {1, 2, 20, 40, 1024, 8192};
  int cases = 0;
  for (int shape = 0; shape < 6; ++shape) {
    auto lg = make_logits(rng, shape, 20);
    for (int K : Ks) {
      if (K > chunk) continue;  // shard lists hold at most `chunk` entries
      // serial whole-vocab scan (the reference snv_build_dist path)
      std::vector<std::pair<float, int>> serial;
      snvht::topk_scan(lg.data(), 0, VOCAB, K, serial);
      // sharded scan on the pool (calling thread = worker 0)
      struct Ctx { const float *lg; int K; int chunk; std::vector<std::pair<float, int>> *sh; };
      Ctx ctx{lg.data(), K, chunk, shards};
      auto job = [](int s, void *c) {
        const Ctx *x = (const Ctx *)c;
        const int lo = s * x->chunk;
        const int hi = (s + 1 == snvht::NW) ? VOCAB : lo + x->chunk;
        snvht::topk_scan(x->lg, lo, hi, x->K, x->sh[s]);
      };
      pool.run(snvht::NW, job, &ctx);
      snvht::topk_merge(shards, snvht::NW, K, merged);
      // reference: std::partial_sort over the whole vocab
      auto ref = reference_topk(lg, K);
      check(serial == ref, "serial == partial_sort", shape, K);
      check(merged == serial, "sharded == serial", shape, K);
      check((int)merged.size() == K, "sharded size == K", shape, K);
      ++cases;
    }
  }
  // ptr-equality / repeatability: two identical shard runs give identical output
  {
    auto lg = make_logits(rng, 0, 20);
    std::vector<std::pair<float, int>> a, b;
    snvht::topk_scan(lg.data(), 0, chunk, 20, a);
    snvht::topk_scan(lg.data(), 0, chunk, 20, b);
    check(a == b, "repeatable", 0, 20);
  }
  pool.stop();

  // timing: serial whole-vocab scan vs 4-shard pool scan (K=20)
  {
    snvht::Pool p2;
    auto lg = make_logits(rng, 0, 20);
    std::vector<std::pair<float, int>> out;
    struct Ctx { const float *lg; int K; int chunk; std::vector<std::pair<float, int>> *sh; };
    Ctx ctx{lg.data(), 20, chunk, shards};
    auto job = [](int s, void *c) {
      const Ctx *x = (const Ctx *)c;
      const int lo = s * x->chunk;
      const int hi = (s + 1 == snvht::NW) ? VOCAB : lo + x->chunk;
      snvht::topk_scan(x->lg, lo, hi, x->K, x->sh[s]);
    };
    for (int i = 0; i < 20; ++i) snvht::topk_scan(lg.data(), 0, VOCAB, 20, out);
    for (int i = 0; i < 20; ++i) { p2.run(snvht::NW, job, &ctx); snvht::topk_merge(shards, snvht::NW, 20, merged); }
    const int reps = 300;
    double t0 = now_ms();
    for (int i = 0; i < reps; ++i) snvht::topk_scan(lg.data(), 0, VOCAB, 20, out);
    double t_serial = (now_ms() - t0) / reps;
    t0 = now_ms();
    for (int i = 0; i < reps; ++i) { p2.run(snvht::NW, job, &ctx); snvht::topk_merge(shards, snvht::NW, 20, merged); }
    double t_shard = (now_ms() - t0) / reps;
    printf("timing K=20: serial %.4f ms/dist, sharded %.4f ms/dist (%.2fx)\n",
           t_serial, t_shard, t_serial / t_shard);
    p2.stop();
  }

  if (fails) {
    printf("test_hosttopk: %d FAILURES\n", fails);
    return 1;
  }
  printf("test_hosttopk: PASS (%d cases, bit-identical, %d workers)\n", cases, snvht::NW);
  return 0;
}
