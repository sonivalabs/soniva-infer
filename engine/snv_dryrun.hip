// ============================================================================
// snv_dryrun.hip — scratch-VRAM dry-run gate for the custom snv_* kernels.
//
// Loads a gfx1201 AMDGPU code object (the guarded `.bin` produced by
// build_guarded.py) with hipModuleLoadData, resolves every custom kernel by
// mangled name and launches it on scratch-only VRAM with tiny valid shapes,
// under a strict host fence timeout.  A bad kernel fails here — before it can
// be loaded into the live soniva-infer service.
//
//   * every pointer argument points into one zero-filled 64 MiB scratch arena
//     (no model weights, no session state; nothing outside the arena is
//     dereferenced),
//   * every launch is followed by hipEventQuery polling with a wall-clock
//     deadline (--timeout-ms, default 1000).  On expiry: print TIMEOUT and
//     _exit(3) without waiting for the GPU,
//   * an asynchronous device fault (hipEventQuery error / stream sync error)
//     is reported as FAIL (exit 1),
//   * --selftest-timeout launches a bounded spin kernel of this harness and
//     asserts that the fence timeout fires (exit 0 = selftest passed).
//
// Build: hipcc -O2 -std=c++17 --offload-arch=gfx1201 snv_dryrun.hip -o snv_dryrun
// Usage: snv_dryrun <code_object.bin> [--timeout-ms N] [--json out.json]
//                  [--only NAME] [--list] [--selftest-timeout]
//
// The kernel list below is the 32 `snv::` kernel instantiations compiled from
// snv_kernels_part1.inc / snv_kernels_part2.inc / snv_pool.inc.  verify_bins.py
// checks that this list covers every _ZN3snv symbol in the .bin.
// ============================================================================
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

#define HI(X)                                                                   \
  do {                                                                          \
    hipError_t _e = (X);                                                         \
    if (_e != hipSuccess) {                                                      \
      fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(_e),      \
              __FILE__, __LINE__, #X);                                           \
      exit(4);                                                                   \
    }                                                                            \
  } while (0)

// ---- model constants (tp4_engine_fp8s.hip:81-104) --------------------------
static constexpr int HID = 2560, MI = 640, NEXP = 512, TOPK = 10;
static constexpr int NGU = 2 * MI;                       // 1280
static constexpr int NV = 48, NK = 16, DV = 128, DK = 128, G = 3;
static constexpr int NQ = 24, NKV = 2, HD = 256, RD = 64;
static constexpr int HC = 4, HCH = HC * HID;             // 10240
static constexpr int NQ_L = 6, NV_L = 12, NK_L = 4, NKV_L = 1;
static constexpr int LA_K = 2 * NK_L * DK + NV_L * DV;   // 2560
static constexpr int FA_K = NQ_L * 2 * HD;               // 3072
static constexpr int HDK = (NV * DV) / 4;                // 1536
static constexpr int PLE_HEADS = 16, PLE_DIM = 160;
static constexpr int TP = 4;

static const size_t SCRATCH_BYTES = 64ull << 20;
static char *g_arena = nullptr;
static size_t g_bump = 0;

static double now_ms() {
  using clk = std::chrono::steady_clock;
  static const clk::time_point t0 = clk::now();
  return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

static void scratch_reset() {
  if (g_arena == nullptr) HI(hipMalloc(&g_arena, SCRATCH_BYTES));
  HI(hipMemset(g_arena, 0, SCRATCH_BYTES));
  g_bump = 0;
}
static void *scratch_alloc(size_t bytes) {
  if (g_arena == nullptr) HI(hipMalloc(&g_arena, SCRATCH_BYTES));
  bytes = (bytes + 255) & ~size_t(255);
  if (g_bump + bytes > SCRATCH_BYTES) {
    fprintf(stderr, "dryrun: scratch arena overflow (%zu + %zu)\n", g_bump, bytes);
    exit(4);
  }
  void *p = g_arena + g_bump;
  g_bump += bytes;
  return p;
}

// Kernel argument marshalling: hipModuleLaunchKernel reads each argument's
// bytes from kernelParams[i] using the size in the kernel's code-object metadata.
struct Args {
  uint64_t v[20][2];
  void *p[20];
  int n = 0;
  void ptr(void *x) {
    v[n][0] = (uint64_t)(uintptr_t)x;
    v[n][1] = 0;
    p[n] = &v[n][0];
    ++n;
  }
  void i32(int x) {
    memset(v[n], 0, 16);
    memcpy(&v[n][0], &x, 4);
    p[n] = &v[n][0];
    ++n;
  }
  void f32(float x) {
    memset(v[n], 0, 16);
    memcpy(&v[n][0], &x, 4);
    p[n] = &v[n][0];
    ++n;
  }
};

static hipStream_t g_stream = nullptr;
static hipEvent_t g_done = nullptr;
static int g_timeout_ms = 1000;

enum { L_OK = 0, L_ERR = 1, L_TIMEOUT = 2 };

// Launch one kernel and wait for its completion event with a wall-clock deadline.
static int launch_timed(hipFunction_t fn, dim3 grid, dim3 block, unsigned shared,
                        void **params, const char *name, double *ms_out) {
  hipError_t e = hipModuleLaunchKernel(fn, grid.x, grid.y, grid.z, block.x, block.y,
                                       block.z, shared, g_stream, params, nullptr);
  if (e != hipSuccess) {
    printf("LAUNCH-FAIL %s: %s\n", name, hipGetErrorString(e));
    fflush(stdout);
    return L_ERR;
  }
  e = hipEventRecord(g_done, g_stream);
  if (e != hipSuccess) {
    printf("EVENT-FAIL %s: %s\n", name, hipGetErrorString(e));
    return L_ERR;
  }
  const double t0 = now_ms();
  for (;;) {
    hipError_t q = hipEventQuery(g_done);
    if (q == hipSuccess) break;
    if (q != hipErrorNotReady) {
      printf("ASYNC-FAULT %s: %s\n", name, hipGetErrorString(q));
      fflush(stdout);
      return L_ERR;
    }
    if (now_ms() - t0 > g_timeout_ms) {
      printf("TIMEOUT %s after %.1f ms (limit %d ms)\n", name, now_ms() - t0, g_timeout_ms);
      fflush(stdout);
      return L_TIMEOUT;
    }
    usleep(200);
  }
  e = hipStreamSynchronize(g_stream);
  if (e != hipSuccess) {
    printf("SYNC-FAIL %s: %s\n", name, hipGetErrorString(e));
    fflush(stdout);
    return L_ERR;
  }
  if (ms_out) *ms_out = now_ms() - t0;
  return L_OK;
}

// ---- harness self-test kernel (bounded spin, safe to preempt) ---------------
__global__ void dr_spin_kernel(unsigned iters, float *out) {
  float a = (float)(threadIdx.x & 31) + 1.0f;
  for (unsigned i = 0; i < iters; ++i) a = fmaf(a, 1.0000001f, 1e-7f);
  if (a == 1.2345e30f) out[0] = a;
}

struct Runner {
  hipModule_t mod = nullptr;
  int fails = 0;
  int ran = 0;
  std::vector<std::string> failed;

  void run(const char *name, dim3 grid, dim3 block, unsigned shared, Args &a) {
    hipFunction_t fn = nullptr;
    hipError_t e = hipModuleGetFunction(&fn, mod, name);
    if (e != hipSuccess) {
      printf("GETFN-FAIL %s: %s\n", name, hipGetErrorString(e));
      fflush(stdout);
      ++fails;
      failed.push_back(name);
      return;
    }
    double ms = 0;
    int rc = launch_timed(fn, grid, block, shared, a.p, name, &ms);
    if (rc == L_TIMEOUT) {
      printf("DRYRUN TIMEOUT\n");
      fflush(stdout);
      _exit(3);
    }
    ++ran;
    if (rc != L_OK) {
      ++fails;
      failed.push_back(name);
      return;
    }
    printf("OK   %-80s grid=(%u,%u,%u) block=%u shared=%u  %.3f ms\n", name,
           grid.x, grid.y, grid.z, block.x, shared, ms);
    fflush(stdout);
  }
};

// Device pointer-array helper: TP pointers to `int` / `float4` scratch buffers.
static int **make_flag_array(void *scratch_ints) {
  void *hp[TP];
  for (int i = 0; i < TP; ++i) hp[i] = scratch_ints;
  void *dp = nullptr;
  HI(hipMalloc(&dp, TP * sizeof(void *)));
  HI(hipMemcpy(dp, hp, TP * sizeof(void *), hipMemcpyHostToDevice));
  return (int **)dp;
}
static void **make_recv_array(void *scratch_slot) {
  void *hp[TP];
  for (int i = 0; i < TP; ++i) hp[i] = scratch_slot;
  void *dp = nullptr;
  HI(hipMalloc(&dp, TP * sizeof(void *)));
  HI(hipMemcpy(dp, hp, TP * sizeof(void *), hipMemcpyHostToDevice));
  return (void **)dp;
}

#define K_EMBED "_ZN3snv11snv_embed_cEPK14__hip_bfloat16PKiPS0_i"
#define K_HC_COMBINE_NORM "_ZN3snv21snv_hc_combine_norm_cEPK14__hip_bfloat16S2_S2_PS0_S2_S3_i"
#define K_HC_COMBINE "_ZN3snv16snv_hc_combine_cEPK14__hip_bfloat16S2_S2_PS0_i"
#define K_HC_GATE_MIX "_ZN3snv17snv_hc_gate_mix_cEPK14__hip_bfloat16S2_PS0_i"
#define K_SILU "_ZN3snv10snv_silu_cEPK14__hip_bfloat16PS0_i"
#define K_RMSNORM "_ZN3snv13snv_rmsnorm_cEPK14__hip_bfloat16S2_PS0_iii"
#define K_RMSNORM2 "_ZN3snv14snv_rmsnorm2_cEPK14__hip_bfloat16S2_PS0_S2_S2_S3_iii"
#define K_GEMM_FP8 "_ZN3snv10snv_gemm_cILi16ELb1EEEvPKvPKfiiPK14__hip_bfloat16iiPfi"
#define K_GEMM_BF16 "_ZN3snv10snv_gemm_cILi16ELb0EEEvPKvPKfiiPK14__hip_bfloat16iiPfi"
#define K_GEMM_RED_F32 "_ZN3snv17snv_gemm_reduce_cILb1EEEvPKfS2_iiiiP14__hip_bfloat16Pf"
#define K_GEMM_RED_BF16 "_ZN3snv17snv_gemm_reduce_cILb0EEEvPKfS2_iiiiP14__hip_bfloat16Pf"
#define K_ROUTER "_ZN3snv17snv_router_topk_cEPKfPiPfS2_ii"
#define K_BUCKET "_ZN3snv14snv_moe_bucketEPKiiPiS2_S2_S2_"
#define K_GATE_UP "_ZN3snv13snv_gate_up_mEPK15HIP_vector_typeIjLj4EEPK14__hip_bfloat16S6_PS4_PKiS9_S9_PKfi"
#define K_DOWN "_ZN3snv10snv_down_mEPK15HIP_vector_typeIjLj4EEPK14__hip_bfloat16S6_PfPKiS9_S9_PKf"
#define K_GATE_UP_WMMA "_ZN3snv16snv_gate_up_wmmaEPK15HIP_vector_typeIjLj4EEPK14__hip_bfloat16S6_PS4_PKiS9_S9_PKfi"
#define K_DOWN_WMMA "_ZN3snv13snv_down_wmmaEPK15HIP_vector_typeIjLj4EEPK14__hip_bfloat16S6_PfPKiS9_S9_PKf"
#define K_AR_SUM_C "_ZN3snv12snv_ar_sum_cEPKfP14__hip_bfloat16i"
#define K_SH_GATE "_ZN3snv17snv_shared_gate_cEPK14__hip_bfloat16S2_Pfi"
#define K_SH_GLU "_ZN3snv16snv_shared_glu_cEPK14__hip_bfloat16PS0_i"
#define K_SH_EPI "_ZN3snv16snv_shared_epi_cEPKfPK14__hip_bfloat16PS2_S5_i"
#define K_HEAD_NORM "_ZN3snv16snv_head_norm2_cEP14__hip_bfloat16PKS0_S1_S3_ii"
#define K_ROPE "_ZN3snv14snv_rope2_kv_cEP14__hip_bfloat16S1_S1_S1_PKS0_iii"
#define K_ATTN_SCORES "_ZN3snv17snv_attn_scores_cEPK14__hip_bfloat16S2_Pfiiii"
#define K_ATTN_SOFTMAX "_ZN3snv18snv_attn_softmax_cEPKfP14__hip_bfloat16iiii"
#define K_ATTN_PV "_ZN3snv13snv_attn_pv_cEPK14__hip_bfloat16S2_S2_PS0_iiii"
#define K_ATTN_FLASH "_ZN3snv16snv_attn_flash_cEPK14__hip_bfloat16S2_S2_PS0_iii"
#define K_GATED_RMSNORM "_ZN3snv19snv_gated_rmsnorm_cEPKfPK14__hip_bfloat16S4_PS2_iii"
#define K_LIN_ATTN "_ZN3snv19snv_lin_attn_ring_cILi8ELi2EEEvPfP14__hip_bfloat16PKS2_S5_PKtS7_S7_PKfS9_S1_iiiii"
#define K_PLE_DEQUANT "_ZN3snv17snv_ple_dequant_cEPKhP14__hip_bfloat16i"
#define K_PLE_GATE "_ZN3snv14snv_ple_gate_cEPK14__hip_bfloat16S2_S2_PfPS0_i"
#define K_AR_FLAG "_ZN3snv11snv_ar_flagEPKPiii"
#define K_AR_SUM "_ZN3snv10snv_ar_sumEP14__hip_bfloat16PK15HIP_vector_typeIfLj4EEPKPS3_PKPiiiiiS9_"
#define K_KV_QUANT "_ZN3snv14snv_kv_quant_cEPKtPhPfi"
#define K_KV_DEQUANT "_ZN3snv16snv_kv_dequant_cEPKhPKfPti"

// ---- the launch specs ------------------------------------------------------
static void run_all(Runner &R, const char *only) {
  auto want = [&](const char *name) { return only == nullptr || strstr(name, only) != nullptr; };

  // --- gather / glue -------------------------------------------------------
  if (want(K_EMBED)) {
    scratch_reset();
    void *emb = scratch_alloc((size_t)HID * 2);
    void *tok = scratch_alloc(4);
    void *hid = scratch_alloc((size_t)HCH * 2);
    Args a; a.ptr(emb); a.ptr(tok); a.ptr(hid); a.i32(1);
    R.run(K_EMBED, dim3(HID / 128, 1), dim3(128), 0, a);
  }
  if (want(K_HC_COMBINE_NORM)) {
    scratch_reset();
    void *res = scratch_alloc((size_t)HCH * 2), *blk = scratch_alloc((size_t)HID * 2);
    void *inj = scratch_alloc(HC * 2), *hid = scratch_alloc((size_t)HCH * 2);
    void *w = scratch_alloc((size_t)HCH * 2), *xn = scratch_alloc((size_t)HCH * 2);
    Args a; a.ptr(res); a.ptr(blk); a.ptr(inj); a.ptr(hid); a.ptr(w); a.ptr(xn); a.i32(1);
    R.run(K_HC_COMBINE_NORM, dim3(HC, 1), dim3(128), 0, a);
  }
  if (want(K_HC_COMBINE)) {
    scratch_reset();
    void *res = scratch_alloc((size_t)HCH * 2), *blk = scratch_alloc((size_t)HID * 2);
    void *inj = scratch_alloc(HC * 2), *out = scratch_alloc((size_t)HCH * 2);
    Args a; a.ptr(res); a.ptr(blk); a.ptr(inj); a.ptr(out); a.i32(1);
    R.run(K_HC_COMBINE, dim3(HCH / 128, 1), dim3(128), 0, a);
  }
  if (want(K_HC_GATE_MIX)) {
    scratch_reset();
    void *xn = scratch_alloc((size_t)HCH * 2), *gate = scratch_alloc((size_t)HCH * 2);
    void *out = scratch_alloc((size_t)HID * 2);
    Args a; a.ptr(xn); a.ptr(gate); a.ptr(out); a.i32(1);
    R.run(K_HC_GATE_MIX, dim3(HID / 128, 1), dim3(128), 0, a);
  }
  if (want(K_SILU)) {
    scratch_reset();
    void *x = scratch_alloc(256 * 2), *y = scratch_alloc(256 * 2);
    Args a; a.ptr(x); a.ptr(y); a.i32(256);
    R.run(K_SILU, dim3(1), dim3(256), 0, a);
  }
  if (want(K_RMSNORM)) {
    scratch_reset();
    const int ngrp = HC;
    void *x = scratch_alloc((size_t)ngrp * HID * 2), *w = scratch_alloc((size_t)ngrp * HID * 2);
    void *y = scratch_alloc((size_t)ngrp * HID * 2);
    Args a; a.ptr(x); a.ptr(w); a.ptr(y); a.i32(1); a.i32(ngrp); a.i32(HID);
    R.run(K_RMSNORM, dim3(ngrp, 1), dim3(128), 0, a);
  }
  if (want(K_RMSNORM2)) {
    scratch_reset();
    void *x0 = scratch_alloc((size_t)HCH * 2), *w0 = scratch_alloc((size_t)HCH * 2);
    void *y0 = scratch_alloc((size_t)HCH * 2);
    void *x1 = scratch_alloc((size_t)HCH * 2), *w1 = scratch_alloc((size_t)HCH * 2);
    void *y1 = scratch_alloc((size_t)HCH * 2);
    Args a; a.ptr(x0); a.ptr(w0); a.ptr(y0); a.ptr(x1); a.ptr(w1); a.ptr(y1);
    a.i32(1); a.i32(HC); a.i32(HID);
    R.run(K_RMSNORM2, dim3(2 * HC, 1, 1), dim3(128), 0, a);
  }

  // --- dense GEMM (fp8 weights / bf16 weights) -----------------------------
  {
    const int N = 16, K = 64, C = 1, CP = 4, SK = 1;
    const size_t lds = (size_t)(16 * 72 + CP * 72) * 2;
    for (int fp8 = 0; fp8 < 2; ++fp8) {
      const char *nm = fp8 ? K_GEMM_FP8 : K_GEMM_BF16;
      if (!want(nm)) continue;
      scratch_reset();
      void *W = scratch_alloc((size_t)N * K * (fp8 ? 1 : 2));
      void *S = scratch_alloc((size_t)N * 4);
      void *X = scratch_alloc((size_t)C * K * 2);
      void *Yp = scratch_alloc(1024 * 4);
      Args a; a.ptr(W); a.ptr(S); a.i32(N); a.i32(K); a.ptr(X); a.i32(C); a.i32(CP);
      a.ptr(Yp); a.i32(SK);
      R.run(nm, dim3((N + 15) / 16), dim3(512), (unsigned)lds, a);
    }
    for (int f32 = 0; f32 < 2; ++f32) {
      const char *nm = f32 ? K_GEMM_RED_F32 : K_GEMM_RED_BF16;
      if (!want(nm)) continue;
      scratch_reset();
      void *Yp = scratch_alloc(1024 * 4), *S = scratch_alloc((size_t)N * 4);
      void *Yb = scratch_alloc((size_t)C * N * 2), *Yf = scratch_alloc((size_t)C * N * 4);
      Args a; a.ptr(Yp); a.ptr(S); a.i32(N); a.i32(C); a.i32(CP); a.i32(SK);
      a.ptr(Yb); a.ptr(Yf);
      R.run(nm, dim3((N * C + 255) / 256), dim3(256), 0, a);
    }
  }

  // --- router / MoE --------------------------------------------------------
  if (want(K_ROUTER)) {
    scratch_reset();
    void *logits = scratch_alloc((size_t)NEXP * 4);
    void *lids = scratch_alloc((size_t)TOPK * 4);
    void *lrw = scratch_alloc((size_t)TOPK * 4);
    void *lk = scratch_alloc(4);
    Args a; a.ptr(logits); a.ptr(lids); a.ptr(lrw); a.ptr(lk); a.i32(0); a.i32(1);
    R.run(K_ROUTER, dim3(1), dim3(32), 0, a);
  }
  // bucket -> gate_up -> down share off/num/items (C=1, all lids == 0 -> 10
  // items for expert 0 -> m=10 -> one MG=8 pass + a 2-row pass)
  {
    void *off = nullptr, *num = nullptr, *items = nullptr;
    int C = 1;
    scratch_reset();
    off = scratch_alloc(129 * 4);
    num = scratch_alloc(128 * 4);
    items = scratch_alloc((size_t)C * TOPK * 4);
    if (want(K_BUCKET)) {
      void *lids = scratch_alloc((size_t)C * TOPK * 4);  // zeroed -> e=0 for all slots
      Args a; a.ptr(lids); a.i32(C); a.ptr(scratch_alloc(128 * 4)); a.ptr(num); a.ptr(off);
      a.ptr(items);
      R.run(K_BUCKET, dim3(1), dim3(256), 0, a);
    }
    if (want(K_GATE_UP)) {
      scratch_reset();
      off = scratch_alloc(129 * 4);
      num = scratch_alloc(128 * 4);
      items = scratch_alloc((size_t)C * TOPK * 4);
      // build the bucket state again after the reset
      {
        void *lids = scratch_alloc((size_t)C * TOPK * 4);
        void *cnt = scratch_alloc(128 * 4);
        hipFunction_t fn = nullptr;
        HI(hipModuleGetFunction(&fn, R.mod, K_BUCKET));
        Args ba; ba.ptr(lids); ba.i32(C); ba.ptr(cnt); ba.ptr(num); ba.ptr(off); ba.ptr(items);
        if (launch_timed(fn, dim3(1), dim3(1), 0, ba.p, "bucket(setup)", nullptr) != L_OK) {
          printf("SETUP-FAIL bucket\n");
          ++R.fails;
          return;
        }
      }
      void *qw_gu = scratch_alloc((size_t)NGU * (HID / 32) * 16);   // e = 0 only
      void *sc_gu = scratch_alloc((size_t)NGU * (HID / 32) * 2);
      void *x = scratch_alloc((size_t)C * HID * 2);
      void *h = scratch_alloc((size_t)C * TOPK * MI * 2);
      void *lrw = scratch_alloc((size_t)C * TOPK * 4);
      Args a; a.ptr(qw_gu); a.ptr(sc_gu); a.ptr(x); a.ptr(h); a.ptr(off); a.ptr(num);
      a.ptr(items); a.ptr(lrw); a.i32(C);
      R.run(K_GATE_UP, dim3(128), dim3(256), 0, a);
    }
    if (want(K_GATE_UP_WMMA)) {
      scratch_reset();
      off = scratch_alloc(129 * 4);
      num = scratch_alloc(128 * 4);
      items = scratch_alloc((size_t)C * TOPK * 4);
      {
        void *lids = scratch_alloc((size_t)C * TOPK * 4);
        void *cnt = scratch_alloc(128 * 4);
        hipFunction_t fn = nullptr;
        HI(hipModuleGetFunction(&fn, R.mod, K_BUCKET));
        Args ba; ba.ptr(lids); ba.i32(C); ba.ptr(cnt); ba.ptr(num); ba.ptr(off); ba.ptr(items);
        if (launch_timed(fn, dim3(1), dim3(1), 0, ba.p, "bucket(setup)", nullptr) != L_OK) {
          printf("SETUP-FAIL bucket\n");
          ++R.fails;
          return;
        }
      }
      void *qw_gu = scratch_alloc((size_t)NGU * (HID / 32) * 16);   // e = 0 only
      void *sc_gu = scratch_alloc((size_t)NGU * (HID / 32) * 2);
      void *x = scratch_alloc((size_t)C * HID * 2);
      void *h = scratch_alloc((size_t)C * TOPK * MI * 2);
      void *lrw = scratch_alloc((size_t)C * TOPK * 4);
      Args a; a.ptr(qw_gu); a.ptr(sc_gu); a.ptr(x); a.ptr(h); a.ptr(off); a.ptr(num);
      a.ptr(items); a.ptr(lrw); a.i32(C);
      R.run(K_GATE_UP_WMMA, dim3(128, MI / 64, 4), dim3(128), 0, a);
    }
    if (want(K_DOWN)) {
      scratch_reset();
      off = scratch_alloc(129 * 4);
      num = scratch_alloc(128 * 4);
      items = scratch_alloc((size_t)C * TOPK * 4);
      {
        void *lids = scratch_alloc((size_t)C * TOPK * 4);
        void *cnt = scratch_alloc(128 * 4);
        hipFunction_t fn = nullptr;
        HI(hipModuleGetFunction(&fn, R.mod, K_BUCKET));
        Args ba; ba.ptr(lids); ba.i32(C); ba.ptr(cnt); ba.ptr(num); ba.ptr(off); ba.ptr(items);
        if (launch_timed(fn, dim3(1), dim3(1), 0, ba.p, "bucket(setup)", nullptr) != L_OK) {
          printf("SETUP-FAIL bucket\n");
          ++R.fails;
          return;
        }
      }
      void *qw_down = scratch_alloc((size_t)HID * (MI / 32) * 16);
      void *sc_down = scratch_alloc((size_t)HID * (MI / 32) * 2);
      void *h = scratch_alloc((size_t)C * TOPK * MI * 2);
      void *y = scratch_alloc((size_t)HID * 4);
      void *lrw = scratch_alloc((size_t)C * TOPK * 4);
      Args a; a.ptr(qw_down); a.ptr(sc_down); a.ptr(h); a.ptr(y); a.ptr(off); a.ptr(num);
      a.ptr(items); a.ptr(lrw);
      R.run(K_DOWN, dim3(128), dim3(256), 0, a);
      // Sprint B WMMA down kernel (same zeroed bucket state: e=0, m=TOPK=10)
    }
    if (want(K_DOWN_WMMA)) {
      scratch_reset();
      off = scratch_alloc(129 * 4);
      num = scratch_alloc(128 * 4);
      items = scratch_alloc((size_t)C * TOPK * 4);
      {
        void *lids = scratch_alloc((size_t)C * TOPK * 4);
        void *cnt = scratch_alloc(128 * 4);
        hipFunction_t fn = nullptr;
        HI(hipModuleGetFunction(&fn, R.mod, K_BUCKET));
        Args ba; ba.ptr(lids); ba.i32(C); ba.ptr(cnt); ba.ptr(num); ba.ptr(off); ba.ptr(items);
        if (launch_timed(fn, dim3(1), dim3(1), 0, ba.p, "bucket(setup)", nullptr) != L_OK) {
          printf("SETUP-FAIL bucket\n");
          ++R.fails;
          return;
        }
      }
      void *qw_down = scratch_alloc((size_t)HID * (MI / 32) * 16);
      void *sc_down = scratch_alloc((size_t)HID * (MI / 32) * 2);
      void *h = scratch_alloc((size_t)C * TOPK * MI * 2);
      void *y = scratch_alloc((size_t)HID * 4);
      void *lrw = scratch_alloc((size_t)C * TOPK * 4);
      Args a; a.ptr(qw_down); a.ptr(sc_down); a.ptr(h); a.ptr(y); a.ptr(off); a.ptr(num);
      a.ptr(items); a.ptr(lrw);
      R.run(K_DOWN_WMMA, dim3(128, HID / 64, 4), dim3(128), 0, a);
    }
  }
  if (want(K_AR_SUM_C)) {
    scratch_reset();
    void *recv = scratch_alloc((size_t)TP * HID * 4);
    void *out = scratch_alloc((size_t)HID * 2);
    Args a; a.ptr(recv); a.ptr(out); a.i32(1);
    R.run(K_AR_SUM_C, dim3((HID + 255) / 256), dim3(256), 0, a);
  }
  if (want(K_SH_GATE)) {
    scratch_reset();
    void *sg = scratch_alloc((size_t)HID * 2), *x = scratch_alloc((size_t)HID * 2);
    void *g = scratch_alloc(4);
    Args a; a.ptr(sg); a.ptr(x); a.ptr(g); a.i32(1);
    R.run(K_SH_GATE, dim3(1), dim3(128), 0, a);
  }
  if (want(K_SH_GLU)) {
    scratch_reset();
    void *gu = scratch_alloc((size_t)NGU * 2), *h = scratch_alloc((size_t)MI * 2);
    Args a; a.ptr(gu); a.ptr(h); a.i32(1);
    R.run(K_SH_GLU, dim3((MI + 255) / 256), dim3(256), 0, a);
  }
  if (want(K_SH_EPI)) {
    scratch_reset();
    void *g = scratch_alloc(4), *down = scratch_alloc((size_t)HID * 2);
    void *moe = scratch_alloc((size_t)HID * 2), *prev = scratch_alloc((size_t)HID * 2);
    Args a; a.ptr(g); a.ptr(down); a.ptr(moe); a.ptr(prev); a.i32(1);
    R.run(K_SH_EPI, dim3((HID + 255) / 256), dim3(256), 0, a);
  }

  // --- attention -----------------------------------------------------------
  if (want(K_HEAD_NORM)) {
    scratch_reset();
    void *q = scratch_alloc((size_t)FA_K * 2), *qw = scratch_alloc((size_t)HD * 2);
    void *k = scratch_alloc((size_t)NKV_L * HD * 2), *kw = scratch_alloc((size_t)HD * 2);
    Args a; a.ptr(q); a.ptr(qw); a.ptr(k); a.ptr(kw); a.i32(1); a.i32(NQ_L);
    R.run(K_HEAD_NORM, dim3(NQ_L + NKV_L, 1, 1), dim3(32), 0, a);
  }
  if (want(K_ROPE)) {
    scratch_reset();
    const int ctx = 16;
    void *q = scratch_alloc((size_t)FA_K * 2);
    void *k = scratch_alloc((size_t)NKV_L * HD * 2);
    void *kc = scratch_alloc((size_t)ctx * HD * 2), *vc = scratch_alloc((size_t)ctx * HD * 2);
    void *v = scratch_alloc((size_t)NKV_L * HD * 2);
    Args a; a.ptr(q); a.ptr(k); a.ptr(kc); a.ptr(vc); a.ptr(v); a.i32(1); a.i32(0); a.i32(ctx);
    R.run(K_ROPE, dim3(3, 1, 1), dim3(128), 0, a);
  }
  if (want(K_ATTN_SCORES)) {
    scratch_reset();
    const int ctx = 16;
    void *q = scratch_alloc((size_t)FA_K * 2);
    void *kc = scratch_alloc((size_t)ctx * HD * 2);
    void *S = scratch_alloc((size_t)NQ_L * ctx * 4);
    Args a; a.ptr(q); a.ptr(kc); a.ptr(S); a.i32(1); a.i32(ctx); a.i32(ctx); a.i32(0);
    R.run(K_ATTN_SCORES, dim3(1, NQ_L), dim3(128), 0, a);
  }
  if (want(K_ATTN_SOFTMAX)) {
    scratch_reset();
    const int ctx = 16;
    void *S = scratch_alloc((size_t)NQ_L * ctx * 4);
    void *P = scratch_alloc((size_t)NQ_L * ctx * 2);
    Args a; a.ptr(S); a.ptr(P); a.i32(1); a.i32(ctx); a.i32(0); a.i32(ctx);
    R.run(K_ATTN_SOFTMAX, dim3(1, NQ_L, 1), dim3(256), 0, a);
  }
  if (want(K_ATTN_PV)) {
    scratch_reset();
    const int ctx = 16;
    void *P = scratch_alloc((size_t)NQ_L * ctx * 2);
    void *vc = scratch_alloc((size_t)ctx * HD * 2);
    void *q = scratch_alloc((size_t)FA_K * 2);
    void *out = scratch_alloc((size_t)HDK * 2);
    Args a; a.ptr(P); a.ptr(vc); a.ptr(q); a.ptr(out); a.i32(1); a.i32(ctx); a.i32(ctx); a.i32(0);
    R.run(K_ATTN_PV, dim3(1, NQ_L, 4), dim3(512), 0, a);
  }
  if (want(K_ATTN_FLASH)) {
    // C = 16 rows, base 0, kvlen 16: warp 0 takes the full 16-position block
    // (global K/V loads), warps 1..3 skip (start >= kv_end), PV kf=0 full.
    scratch_reset();
    const int C = 16;
    void *q = scratch_alloc((size_t)C * FA_K * 2);
    void *kc = scratch_alloc((size_t)C * HD * 2);
    void *vc = scratch_alloc((size_t)C * HD * 2);
    void *out = scratch_alloc((size_t)C * HDK * 2);
    Args a; a.ptr(q); a.ptr(kc); a.ptr(vc); a.ptr(out); a.i32(C); a.i32(0); a.i32(C);
    R.run(K_ATTN_FLASH, dim3(1, NQ_L), dim3(128), 0, a);
  }
  if (want(K_GATED_RMSNORM)) {
    scratch_reset();
    void *x = scratch_alloc((size_t)NV_L * DV * 4);
    void *w = scratch_alloc((size_t)DV * 2);
    void *z = scratch_alloc((size_t)NV_L * DV * 2);
    void *y = scratch_alloc((size_t)NV_L * DV * 2);
    Args a; a.ptr(x); a.ptr(w); a.ptr(z); a.ptr(y); a.i32(1); a.i32(NV_L); a.i32(DV);
    R.run(K_GATED_RMSNORM, dim3(NV_L, 1), dim3(32), 0, a);
  }
  if (want(K_LIN_ATTN)) {
    scratch_reset();
    const int ringlen = 8, statering = 5, split = 4;
    void *S = scratch_alloc((size_t)statering * NV_L * DV * DK * 4);
    void *ring = scratch_alloc((size_t)ringlen * LA_K * 2);
    void *newv = scratch_alloc((size_t)LA_K * 2);
    void *wc = scratch_alloc((size_t)LA_K * 4 * 2);
    void *zg = scratch_alloc((size_t)NV_L * 2);
    void *ag = scratch_alloc((size_t)NV_L * 2);
    void *bg = scratch_alloc((size_t)NV_L * 2);
    void *Alog = scratch_alloc((size_t)NV_L * 4);
    void *dtb = scratch_alloc((size_t)NV_L * 4);
    void *og = scratch_alloc((size_t)NV_L * DV * 4);
    Args a; a.ptr(S); a.ptr(ring); a.ptr(newv); a.ptr(wc); a.ptr(zg); a.ptr(ag); a.ptr(bg);
    a.ptr(Alog); a.ptr(dtb); a.ptr(og);
    a.i32(0); a.i32(1); a.i32(ringlen); a.i32(statering); a.i32(split);
    R.run(K_LIN_ATTN, dim3(4, NV_L, 1), dim3(256), 0, a);
  }

  // --- PLE -----------------------------------------------------------------
  if (want(K_PLE_DEQUANT)) {
    scratch_reset();
    const int n = PLE_HEADS * PLE_DIM;
    void *src = scratch_alloc((size_t)n);
    void *dst = scratch_alloc((size_t)n * 2);
    Args a; a.ptr(src); a.ptr(dst); a.i32(1);
    R.run(K_PLE_DEQUANT, dim3((n + 255) / 256), dim3(256), 0, a);
  }
  if (want(K_PLE_GATE)) {
    scratch_reset();
    void *kn = scratch_alloc((size_t)HCH * 2), *qn = scratch_alloc((size_t)HCH * 2);
    void *value = scratch_alloc((size_t)HID * 2), *gate = scratch_alloc(HC * 4);
    void *gated = scratch_alloc((size_t)HCH * 2);
    Args a; a.ptr(kn); a.ptr(qn); a.ptr(value); a.ptr(gate); a.ptr(gated); a.i32(1);
    R.run(K_PLE_GATE, dim3(HC, 1), dim3(32), 0, a);
  }

  // --- cross-rank AllReduce ------------------------------------------------
  if (want(K_AR_FLAG)) {
    scratch_reset();
    void *flags = scratch_alloc(TP * 4);
    int **fp = make_flag_array(flags);
    Args a; a.ptr(fp); a.i32(0); a.i32(0);
    R.run(K_AR_FLAG, dim3(1), dim3(32), 0, a);
    HI(hipFree(fp));
  }
  if (want(K_AR_SUM)) {
    scratch_reset();
    const int nvec = 32;
    void *bf = scratch_alloc((size_t)4 * nvec * 2);
    void *self = scratch_alloc((size_t)nvec * 16);
    void *slot = scratch_alloc((size_t)TP * nvec * 16);
    void **rp = make_recv_array(slot);
    void *flags = scratch_alloc(4 * TP * 4);
    int **fp = make_flag_array(flags);   // peer_flag[rank][p], rank=0 -> 4 ints
    void *go = scratch_alloc(4);
    Args a; a.ptr(bf); a.ptr(self); a.ptr(rp); a.ptr(fp); a.i32(nvec); a.i32(0); a.i32(0); a.i32(0); a.ptr(go);
    R.run(K_AR_SUM, dim3(64), dim3(256), 0, a);
    HI(hipFree(fp));
    HI(hipFree(rp));
  }

  // --- FP8 KV pool ---------------------------------------------------------
  if (want(K_KV_QUANT)) {
    scratch_reset();
    const int nrows = 8;
    void *src = scratch_alloc((size_t)nrows * HD * 2);
    void *dst = scratch_alloc((size_t)nrows * HD);
    void *sc = scratch_alloc((size_t)nrows * 4);
    Args a; a.ptr(src); a.ptr(dst); a.ptr(sc); a.i32(nrows);
    R.run(K_KV_QUANT, dim3(1), dim3(256), 0, a);
  }
  if (want(K_KV_DEQUANT)) {
    scratch_reset();
    const int nrows = 8;
    void *src = scratch_alloc((size_t)nrows * HD);
    void *sc = scratch_alloc((size_t)nrows * 4);
    void *dst = scratch_alloc((size_t)nrows * HD * 2);
    Args a; a.ptr(src); a.ptr(sc); a.ptr(dst); a.i32(nrows);
    R.run(K_KV_DEQUANT, dim3(1), dim3(256), 0, a);
  }
}

static void selftest_timeout() {
  // Launch the bounded spin kernel twice: once with the fence timeout (must
  // expire) and once to confirm the kernel does terminate on its own.
  const unsigned iters = 50000000u;
  float *out = nullptr;
  HI(hipMalloc(&out, 16));
  hipEvent_t ev;
  HI(hipEventCreateWithFlags(&ev, hipEventDisableTiming));

  // timing probe with a generous deadline
  const double t0 = now_ms();
  hipLaunchKernelGGL(dr_spin_kernel, dim3(1), dim3(32), 0, g_stream, iters, out);
  HI(hipEventRecord(ev, g_stream));
  HI(hipEventSynchronize(ev));
  const double full = now_ms() - t0;
  printf("selftest: spin kernel completes in %.1f ms\n", full);
  fflush(stdout);

  // now with a short deadline
  g_timeout_ms = (int)(full / 4.0);
  if (g_timeout_ms < 20) g_timeout_ms = 20;
  const double t1 = now_ms();
  hipLaunchKernelGGL(dr_spin_kernel, dim3(1), dim3(32), 0, g_stream, iters, out);
  HI(hipEventRecord(ev, g_stream));
  int rc = 0;
  for (;;) {
    hipError_t q = hipEventQuery(ev);
    if (q == hipSuccess) { rc = L_OK; break; }
    if (q != hipErrorNotReady) { rc = L_ERR; break; }
    if (now_ms() - t1 > g_timeout_ms) { rc = L_TIMEOUT; break; }
    usleep(200);
  }
  if (rc == L_TIMEOUT) {
    printf("SELFTEST PASS: fence timeout fired after %.1f ms (limit %d ms)\n",
           now_ms() - t1, g_timeout_ms);
    fflush(stdout);
    // Wait for the bounded kernel to drain before exiting so the card is clean.
    HI(hipStreamSynchronize(g_stream));
    _exit(0);
  }
  printf("SELFTEST FAIL: expected timeout, got rc=%d after %.1f ms\n", rc, now_ms() - t1);
  fflush(stdout);
  _exit(5);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s <code_object.bin> [--timeout-ms N] [--json out] [--only NAME] [--selftest-timeout]\n", argv[0]);
    return 2;
  }
  const char *path = nullptr;
  const char *only = nullptr;
  const char *json_out = nullptr;
  bool selftest = false;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--timeout-ms") && i + 1 < argc) g_timeout_ms = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
    else if (!strcmp(argv[i], "--json") && i + 1 < argc) json_out = argv[++i];
    else if (!strcmp(argv[i], "--selftest-timeout")) selftest = true;
    else if (argv[i][0] != '-') path = argv[i];
  }
  HI(hipSetDevice(0));
  HI(hipStreamCreateWithFlags(&g_stream, hipStreamNonBlocking));
  HI(hipEventCreateWithFlags(&g_done, hipEventDisableTiming));

  if (selftest) selftest_timeout();

  if (!path) { fprintf(stderr, "no code object given\n"); return 2; }

  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); return 2; }
  fseek(f, 0, SEEK_END);
  long nbytes = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<char> buf((size_t)nbytes);
  if (fread(buf.data(), 1, (size_t)nbytes, f) != (size_t)nbytes) { perror("fread"); return 2; }
  fclose(f);

  Runner R;
  hipError_t e = hipModuleLoadData(&R.mod, buf.data());
  if (e != hipSuccess) {
    printf("MODULE-LOAD-FAIL %s: %s\n", path, hipGetErrorString(e));
    return 1;
  }
  printf("loaded %s (%ld bytes)\n", path, nbytes);
  fflush(stdout);

  run_all(R, only);

  printf("DRYRUN %s ran=%d fails=%d timeout_ms=%d\n", R.fails == 0 ? "PASS" : "FAIL",
         R.ran, R.fails, g_timeout_ms);
  fflush(stdout);
  if (json_out) {
    FILE *j = fopen(json_out, "w");
    if (j) {
      fprintf(j, "{\"code_object\": \"%s\", \"bytes\": %ld, \"ran\": %d, \"fails\": %d, "
                 "\"timeout_ms\": %d, \"pass\": %s, \"failed\": [",
              path, nbytes, R.ran, R.fails, g_timeout_ms, R.fails == 0 ? "true" : "false");
      for (size_t i = 0; i < R.failed.size(); ++i)
        fprintf(j, "%s\"%s\"", i ? ", " : "", R.failed[i].c_str());
      fprintf(j, "]}\n");
      fclose(j);
    }
  }
  (void)hipModuleUnload(R.mod);
  return R.fails == 0 ? 0 : 1;
}
