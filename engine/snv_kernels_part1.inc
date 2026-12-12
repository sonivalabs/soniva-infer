// ============================================================================
// soniva-infer M1 — chunked prefill kernels.
// Inserted before main() by src/make_libsoniva.py. Everything is row-major
// [tokens][dim]; chunk size C <= SNV_CMAX. Decode kernels are untouched.
// ============================================================================
#include <rocwmma/rocwmma.hpp>

namespace snv {

constexpr int CMAX = 256;   // max chunk size
constexpr int MG   = 8;     // tokens per expert pass

namespace rw = rocwmma;
using FragA  = rw::fragment<rw::matrix_a, 16, 16, 16, rw::bfloat16_t, rw::row_major>;
using FragBc = rw::fragment<rw::matrix_b, 16, 16, 16, rw::bfloat16_t, rw::col_major>;
using FragBr = rw::fragment<rw::matrix_b, 16, 16, 16, rw::bfloat16_t, rw::row_major>;
using FragC  = rw::fragment<rw::accumulator, 16, 16, 16, float>;

constexpr int KC      = 64;      // K elements staged per iteration
constexpr int LDA_MAX = KC + 8;  // padded LDS stride for the weight tile (bf16)
constexpr int LDB_MAX = KC + 8;  // padded LDS stride for the activation tile

__device__ __forceinline__ float snv_bf(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

// ---------------------------------------------------------------- gather / glue
// hidden[c][s*HID + i] = emb[tok[c]][i] for the HC streams
__global__ void snv_embed_c(const __hip_bfloat16 *__restrict__ emb, const int *__restrict__ tok,
                            __hip_bfloat16 *__restrict__ hid, int C) {
  const int r = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= C || i >= HID) return;
  const __hip_bfloat16 v = emb[(size_t)tok[r] * HID + i];
  for (int s = 0; s < HC; ++s) hid[(size_t)r * HCH + s * HID + i] = v;
}

// combine + Gemma RMSNorm for C rows (one block per (row, HC head))
__global__ void snv_hc_combine_norm_c(const __hip_bfloat16 *__restrict__ res,
                                      const __hip_bfloat16 *__restrict__ block,
                                      const __hip_bfloat16 *__restrict__ inj,
                                      __hip_bfloat16 *__restrict__ hidden,
                                      const __hip_bfloat16 *__restrict__ w,
                                      __hip_bfloat16 *__restrict__ xn, int C) {
  const int r = blockIdx.y, g = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const size_t roff = (size_t)r * HCH;
  const int base = g * HID;
  const float gfac = 2.f / (1.f + expf(-snv_bf(reinterpret_cast<const uint16_t *>(inj)[(size_t)r * HC + g]) / HC));
  constexpr int NU = HID / 128;
  const int i0 = lane * 4;
  float ss = 0.f;
  uint2 rv[NU], bv[NU];
#pragma unroll
  for (int j = 0; j < NU; ++j) {
    rv[j] = *reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(res) + roff + base + i0 + j * 128);
    bv[j] = *reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(block) + (size_t)r * HID + i0 + j * 128);
  }
#pragma unroll
  for (int j = 0; j < NU; ++j) {
    const uint2 r2 = rv[j], b2 = bv[j];
    uint2 o;
    o.x = f2bf(snv_bf(r2.x & 0xffff) + snv_bf(b2.x & 0xffff) * gfac) |
          ((uint32_t)f2bf(snv_bf(r2.x >> 16) + snv_bf(b2.x >> 16) * gfac) << 16);
    o.y = f2bf(snv_bf(r2.y & 0xffff) + snv_bf(b2.y & 0xffff) * gfac) |
          ((uint32_t)f2bf(snv_bf(r2.y >> 16) + snv_bf(b2.y >> 16) * gfac) << 16);
    *reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(hidden) + roff + base + i0 + j * 128) = o;
    float a = snv_bf(o.x & 0xffff), b = snv_bf(o.x >> 16), c = snv_bf(o.y & 0xffff), d = snv_bf(o.y >> 16);
    ss = fmaf(a, a, fmaf(b, b, fmaf(c, c, fmaf(d, d, ss))));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down(ss, off);
  __shared__ float rstd;
  if (lane == 0) rstd = rsqrtf(ss / HID + EPS);
  __syncthreads();
  uint2 hv[NU], ww[NU];
#pragma unroll
  for (int j = 0; j < NU; ++j) {
    hv[j] = *reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(hidden) + roff + base + i0 + j * 128);
    ww[j] = *reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(w) + base + i0 + j * 128);
  }
#pragma unroll
  for (int j = 0; j < NU; ++j) {
    const uint2 v = hv[j], wv = ww[j];
    uint2 out;
    out.x = f2bf(snv_bf(v.x & 0xffff) * rstd * (1.f + snv_bf(wv.x & 0xffff))) |
            ((uint32_t)f2bf(snv_bf(v.x >> 16) * rstd * (1.f + snv_bf(wv.x >> 16))) << 16);
    out.y = f2bf(snv_bf(v.y & 0xffff) * rstd * (1.f + snv_bf(wv.y & 0xffff))) |
            ((uint32_t)f2bf(snv_bf(v.y >> 16) * rstd * (1.f + snv_bf(wv.y >> 16))) << 16);
    *reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(xn) + roff + base + i0 + j * 128) = out;
  }
}

// combine only (layer 1 runs its PLE block before the norm)
__global__ void snv_hc_combine_c(const __hip_bfloat16 *__restrict__ res,
                                 const __hip_bfloat16 *__restrict__ block,
                                 const __hip_bfloat16 *__restrict__ inj,
                                 __hip_bfloat16 *__restrict__ out, int C) {
  const int r = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= C || i >= HCH) return;
  const int h = i / HID, dd = i % HID;
  const float g = 2.f / (1.f + expf(-snv_bf(reinterpret_cast<const uint16_t *>(inj)[(size_t)r * HC + h]) / HC));
  const float v = snv_bf(reinterpret_cast<const uint16_t *>(res)[(size_t)r * HCH + i]) +
                  snv_bf(reinterpret_cast<const uint16_t *>(block)[(size_t)r * HID + dd]) * g;
  out[(size_t)r * HCH + i] = __float2bfloat16(v);
}

// hc gate mix over C rows
__global__ void snv_hc_gate_mix_c(const __hip_bfloat16 *__restrict__ xn,
                                  const __hip_bfloat16 *__restrict__ gate,
                                  __hip_bfloat16 *__restrict__ out, int C) {
  const int r = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= C || i >= HID) return;
  const size_t roff = (size_t)r * HCH;
  float acc = 0.f;
  for (int h = 0; h < HC; ++h) {
    float g = snv_bf(reinterpret_cast<const uint16_t *>(gate)[roff + h * HID + i]);
    float x = snv_bf(reinterpret_cast<const uint16_t *>(xn)[roff + h * HID + i]);
    acc += (1.f / (1.f + expf(-g))) * x;
  }
  out[(size_t)r * HID + i] = __float2bfloat16(acc / HC);
}

// lora = silu(bf16(down)/HC) over C rows x 320 (the engine's rounding: reads the
// rounded bf16 down value, divides by HC, then silu)
__global__ void snv_silu_c(const __hip_bfloat16 *__restrict__ x, __hip_bfloat16 *__restrict__ y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float f = snv_bf(reinterpret_cast<const uint16_t *>(x)[i]) / HC;
  y[i] = __float2bfloat16(f / (1.f + expf(-f)));
}

// Gemma RMSNorm, one block per (row, group)
__global__ void snv_rmsnorm_c(const __hip_bfloat16 *__restrict__ x, const __hip_bfloat16 *__restrict__ w,
                              __hip_bfloat16 *__restrict__ y, int C, int ngrp, int gdim) {
  const int r = blockIdx.y, g = blockIdx.x;
  if (r >= C) return;
  const int lane = threadIdx.x & 31;
  const size_t base = ((size_t)r * ngrp + g) * gdim;
  float ss = 0.f;
  for (int i = lane * 4; i < gdim; i += 128) {
    uint2 v = *reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(x) + base + i);
    float a = snv_bf(v.x & 0xffff), b = snv_bf(v.x >> 16), c = snv_bf(v.y & 0xffff), d = snv_bf(v.y >> 16);
    ss = fmaf(a, a, fmaf(b, b, fmaf(c, c, fmaf(d, d, ss))));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down(ss, off);
  __shared__ float rstd;
  if (lane == 0) rstd = rsqrtf(ss / gdim + EPS);
  __syncthreads();
  for (int i = lane * 4; i < gdim; i += 128) {
    uint2 v = *reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(x) + base + i);
    uint2 wv = *reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(w) + g * gdim + i);
    uint2 out;
    out.x = f2bf(snv_bf(v.x & 0xffff) * rstd * (1.f + snv_bf(wv.x & 0xffff))) |
            ((uint32_t)f2bf(snv_bf(v.x >> 16) * rstd * (1.f + snv_bf(wv.x >> 16))) << 16);
    out.y = f2bf(snv_bf(v.y & 0xffff) * rstd * (1.f + snv_bf(wv.y & 0xffff))) |
            ((uint32_t)f2bf(snv_bf(v.y >> 16) * rstd * (1.f + snv_bf(wv.y >> 16))) << 16);
    *reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(y) + base + i) = out;
  }
}

// two grouped norms in one dispatch (PLE key / hidden), per row
__global__ void snv_rmsnorm2_c(const __hip_bfloat16 *__restrict__ x0, const __hip_bfloat16 *__restrict__ w0,
                               __hip_bfloat16 *__restrict__ y0,
                               const __hip_bfloat16 *__restrict__ x1, const __hip_bfloat16 *__restrict__ w1,
                               __hip_bfloat16 *__restrict__ y1, int C, int ngroups, int gdim) {
  const int r = blockIdx.z;
  if (r >= C) return;
  const int b = blockIdx.x;
  const int g = b % ngroups;
  const __hip_bfloat16 *x = (b < ngroups) ? x0 : x1;
  const __hip_bfloat16 *w = (b < ngroups) ? w0 : w1;
  __hip_bfloat16 *y = (b < ngroups) ? y0 : y1;
  const size_t roff = (b < ngroups) ? (size_t)r * (size_t)ngroups * gdim : (size_t)r * HCH;
  const int lane = threadIdx.x & 31;
  float ss = 0.f;
  for (int i = lane * 4; i < gdim; i += 128) {
    uint2 v = *reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(x) + roff + g * gdim + i);
    float a = snv_bf(v.x & 0xffff), bb = snv_bf(v.x >> 16), c = snv_bf(v.y & 0xffff), d = snv_bf(v.y >> 16);
    ss = fmaf(a, a, fmaf(bb, bb, fmaf(c, c, fmaf(d, d, ss))));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down(ss, off);
  __shared__ float rstd;
  if (lane == 0) rstd = rsqrtf(ss / gdim + EPS);
  __syncthreads();
  for (int i = lane * 4; i < gdim; i += 128) {
    uint2 v = *reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(x) + roff + g * gdim + i);
    uint2 wv = *reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(w) + g * gdim + i);
    uint2 out;
    out.x = f2bf(snv_bf(v.x & 0xffff) * rstd * (1.f + snv_bf(wv.x & 0xffff))) |
            ((uint32_t)f2bf(snv_bf(v.x >> 16) * rstd * (1.f + snv_bf(wv.x >> 16))) << 16);
    out.y = f2bf(snv_bf(v.y & 0xffff) * rstd * (1.f + snv_bf(wv.y & 0xffff))) |
            ((uint32_t)f2bf(snv_bf(v.y >> 16) * rstd * (1.f + snv_bf(wv.y >> 16))) << 16);
    *reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(y) + roff + g * gdim + i) = out;
  }
}

// ---------------------------------------------------------------- dense GEMM
// Y[c][n] = sum_k W[n][k]*S[n]*X[c][k].  Block = NW warps = 16*NW token columns;
// the fp8 weight tile is converted once into LDS and shared by every warp, so a
// weight byte is read once per chunk. Split-K fills the 64 CU on small-N shapes.
template <int NW, bool FP8W>
__global__ void snv_gemm_c(const void *__restrict__ W, const float *__restrict__ S,
                           int N, int K, const __hip_bfloat16 *__restrict__ X, int C, int CP,
                           float *__restrict__ Yp, int SK) {
  extern __shared__ __hip_bfloat16 smem[];
  __hip_bfloat16 *sA = smem;                    // 16 x LDA_MAX
  __hip_bfloat16 *sB = smem + 16 * LDA_MAX;     // CP x LDB_MAX
  const int tile = blockIdx.x / SK, sub = blockIdx.x % SK;
  const int row0 = tile * 16;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  const int kbeg = (int)((long long)K * sub / SK / KC) * KC;
  const int kend = (sub == SK - 1) ? K : (int)((long long)K * (sub + 1) / SK / KC) * KC;

  // zero the padded columns once
  for (int i = tid; i < CP * LDB_MAX; i += blockDim.x) sB[i] = __float2bfloat16(0.f);

  FragC c;
  rw::fill_fragment(c, 0.f);

  for (int k0 = kbeg; k0 < kend; k0 += KC) {
    __syncthreads();
    // weight tile: 16 rows x KC elements
    const int nA = 16 * (KC / 16);
    for (int idx = tid; idx < nA; idx += blockDim.x) {
      const int r = idx / (KC / 16), j = idx % (KC / 16);
      const int n = row0 + r;
      __hip_bfloat16 *dst = sA + r * LDA_MAX + j * 16;
      if (n < N) {
        if (FP8W) {
          uint4 u = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint8_t *>(W) + (size_t)n * K + k0 + j * 16);
          const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
          for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              __hip_fp8_e4m3 f;
              f.__x = (__hip_fp8_storage_t)((w[t] >> (8 * b)) & 0xFFu);
              dst[t * 4 + b] = __float2bfloat16((float)f);
            }
        } else {
          const uint4 *src = reinterpret_cast<const uint4 *>(reinterpret_cast<const __hip_bfloat16 *>(W) + (size_t)n * K + k0 + j * 16);
          reinterpret_cast<uint4 *>(dst)[0] = src[0];
          reinterpret_cast<uint4 *>(dst)[1] = src[1];
        }
      } else {
        *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
      }
    }
    // activation tile: CP rows x KC elements
    const int nB = CP * (KC / 8);
    for (int idx = tid; idx < nB; idx += blockDim.x) {
      const int r = idx / (KC / 8), j = idx % (KC / 8);
      __hip_bfloat16 *dst = sB + r * LDB_MAX + j * 8;
      if (r < C)
        *reinterpret_cast<uint4 *>(dst) =
            *reinterpret_cast<const uint4 *>(X + (size_t)r * K + k0 + j * 8);
      else
        *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
#pragma unroll
    for (int k4 = 0; k4 < KC / 16; ++k4) {
      FragA a;
      FragBc b;
      rw::load_matrix_sync(a, reinterpret_cast<const rw::bfloat16_t *>(sA + k4 * 16), LDA_MAX);
      rw::load_matrix_sync(b, reinterpret_cast<const rw::bfloat16_t *>(sB + (size_t)warp * 16 * LDB_MAX + k4 * 16), LDB_MAX);
      rw::mma_sync(c, a, b, c);
    }
  }
  const int Np = (N + 15) & ~15;
  float *dst = Yp + ((size_t)sub * Np + row0) * CP;
  rw::store_matrix_sync(dst + warp * 16, c, CP, rw::mem_row_major);
}

template <bool OUT_F32>
__global__ void snv_gemm_reduce_c(const float *__restrict__ Yp, const float *__restrict__ S,
                                  int N, int C, int CP, int SK,
                                  __hip_bfloat16 *__restrict__ Yb, float *__restrict__ Yf) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N * C) return;
  const int c = i % C, n = i / C;
  const int Np = (N + 15) & ~15;
  float s = 0.f;
  for (int k = 0; k < SK; ++k) s += Yp[((size_t)k * Np + n) * CP + c];
  if (S) s *= S[n];
  const size_t o = (size_t)c * N + n;
  if (OUT_F32) Yf[o] = s;
  else Yb[o] = __float2bfloat16(s);
}

// ---------------------------------------------------------------- router / MoE
// top-10 per row, same total order as k_router_topk, plus the compact local list.
__global__ void snv_router_topk_c(const float *__restrict__ logits, int *__restrict__ lids,
                                  float *__restrict__ lrw, int *__restrict__ lk, int rank, int C) {
  const int row = blockIdx.x;
  if (row >= C) return;
  const int lane = threadIdx.x;
  constexpr int PER = NEXP / 32;
  const float *lg = logits + (size_t)row * NEXP;
  float v[PER];
  int vi[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) { vi[i] = lane + 32 * i; v[i] = lg[vi[i]]; }
  float best[TOPK];
  int bidx[TOPK];
  for (int r = 0; r < TOPK; ++r) {
    float b = -INFINITY;
    int bi = -1;
#pragma unroll
    for (int i = 0; i < PER; ++i) if (v[i] > b) { b = v[i]; bi = vi[i]; }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(b, off);
      const int oi = __shfl_xor(bi, off);
      if (ov > b || (ov == b && oi < bi)) { b = ov; bi = oi; }
    }
    best[r] = b; bidx[r] = bi;
#pragma unroll
    for (int i = 0; i < PER; ++i) if (vi[i] == bi) v[i] = -INFINITY;
  }
  if (lane != 0) return;
  float mx = best[0];
  for (int r = 1; r < TOPK; ++r) mx = fmaxf(mx, best[r]);
  float sum = 0.f;
  for (int r = 0; r < TOPK; ++r) { best[r] = expf(best[r] - mx); sum += best[r]; }
  int n = 0;
  for (int r = 0; r < TOPK; ++r) {
    if (bidx[r] / 128 == rank) { lids[(size_t)row * TOPK + n] = bidx[r] % 128; lrw[(size_t)row * TOPK + n] = best[r] / sum; ++n; }
  }
  for (int r = n; r < TOPK; ++r) lids[(size_t)row * TOPK + r] = -1;
  lk[row] = n;
}

// counting sort of (row, slot) pairs into per-expert buckets
__global__ void snv_moe_bucket(const int *__restrict__ lids, int C, int *__restrict__ cnt,
                               int *__restrict__ num, int *__restrict__ off, int *__restrict__ items) {
  const int tid = threadIdx.x;
  for (int e = tid; e < 128; e += blockDim.x) cnt[e] = 0;
  __syncthreads();
  for (int p = tid; p < C * TOPK; p += blockDim.x) {
    const int e = lids[p];
    if (e >= 0) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int s = 0;
    for (int e = 0; e < 128; ++e) { off[e] = s; num[e] = cnt[e]; s += cnt[e]; }
    off[128] = s;
    for (int e = 0; e < 128; ++e) cnt[e] = off[e];   // cursor
  }
  __syncthreads();
  for (int p = tid; p < C * TOPK; p += blockDim.x) {
    const int e = lids[p];
    if (e < 0) continue;
    const int at = atomicAdd(&cnt[e], 1);
    items[at] = p;                                   // p = row*TOPK + slot
  }
}

// gate/up for one local expert over its <=MG tokens (one uint4 weight load feeds
// every token). 128 blocks, 8 warps, 160 rows each.
__global__ void snv_gate_up_m(const uint4 *__restrict__ qw_gu, const __hip_bfloat16 *__restrict__ sc_gu,
                              const __hip_bfloat16 *__restrict__ x, __hip_bfloat16 *__restrict__ h,
                              const int *__restrict__ off, const int *__restrict__ num,
                              const int *__restrict__ items, const float *__restrict__ lrw, int C) {
  const int e = blockIdx.x;
  const int m = num[e];
  if (!m) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ uint4 sx[MG * (HID / 8)];
  __shared__ int srow[MG], sp[MG];
  __shared__ float sw[MG];
  const uint4 *qgu = qw_gu + (size_t)e * NGU * (HID / 32);
  const __hip_bfloat16 *sgu = sc_gu + (size_t)e * NGU * (HID / 32);

  for (int g0 = 0; g0 < m; g0 += MG) {
    const int mm = min(MG, m - g0);
    if (tid < MG) {
      if (tid < mm) {
        const int p = items[off[e] + g0 + tid];
        sp[tid] = p;
        srow[tid] = p / TOPK;
        sw[tid] = lrw[p];
      } else { sp[tid] = 0; srow[tid] = 0; sw[tid] = 0.f; }
    }
    __syncthreads();
    const int nload = mm * (HID / 8);
    for (int idx = tid; idx < nload; idx += blockDim.x) {
      const int r = idx / (HID / 8), j = idx % (HID / 8);
      sx[idx] = *reinterpret_cast<const uint4 *>(x + (size_t)srow[r] * HID + j * 8);
    }
    __syncthreads();
    for (int j = warp * (MI / 8); j < (warp + 1) * (MI / 8); ++j) {
      const uint4 *rg = qgu + (size_t)j * (HID / 32);
      const uint4 *ru = qgu + (size_t)(MI + j) * (HID / 32);
      const __hip_bfloat16 *sg = sgu + (size_t)j * (HID / 32);
      const __hip_bfloat16 *su = sgu + (size_t)(MI + j) * (HID / 32);
      float ag[MG], au[MG];
#pragma unroll
      for (int i = 0; i < MG; ++i) { ag[i] = 0.f; au[i] = 0.f; }
      for (int u = lane; u < HID / 32; u += 32) {
        const uint4 wg = rg[u], wu = ru[u];
        const float fsg = snv_bf(reinterpret_cast<const uint16_t *>(sg)[u]);
        const float fsu = snv_bf(reinterpret_cast<const uint16_t *>(su)[u]);
        const uint32_t g[4] = {wg.x, wg.y, wg.z, wg.w};
        const uint32_t q[4] = {wu.x, wu.y, wu.z, wu.w};
        const uint4 *xp = &sx[u * 4];
#pragma unroll
        for (int i = 0; i < MG; ++i) {
          const uint4 xv[4] = {xp[0], xp[1], xp[2], xp[3]};
#pragma unroll
          for (int wi = 0; wi < 4; ++wi) {
            const __hip_bfloat162 *xq = reinterpret_cast<const __hip_bfloat162 *>(&xv[wi]);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
              const float2 xf = __bfloat1622float2(xq[t]);
              const int n0 = (int)((g[wi] >> (8 * t)) & 0xF) - 8;
              const int n1 = (int)((g[wi] >> (8 * t + 4)) & 0xF) - 8;
              const int m0 = (int)((q[wi] >> (8 * t)) & 0xF) - 8;
              const int m1 = (int)((q[wi] >> (8 * t + 4)) & 0xF) - 8;
              ag[i] = fmaf(xf.x, (float)n0 * fsg, ag[i]);
              ag[i] = fmaf(xf.y, (float)n1 * fsg, ag[i]);
              au[i] = fmaf(xf.x, (float)m0 * fsu, au[i]);
              au[i] = fmaf(xf.y, (float)m1 * fsu, au[i]);
            }
          }
          xp += HID / 8;
        }
      }
      warp_sum_n<MG>(ag);
      warp_sum_n<MG>(au);
      if (lane == 0)
#pragma unroll
        for (int i = 0; i < MG; ++i)
          if (i < mm) h[(size_t)sp[i] * MI + j] = __float2bfloat16(silu(ag[i]) * au[i]);
    }
    __syncthreads();
  }
}

// down projection for one local expert: atomicAdd into the per-token MoE accumulator
__global__ void snv_down_m(const uint4 *__restrict__ qw_down, const __hip_bfloat16 *__restrict__ sc_down,
                           const __hip_bfloat16 *__restrict__ h, float *__restrict__ y,
                           const int *__restrict__ off, const int *__restrict__ num,
                           const int *__restrict__ items, const float *__restrict__ lrw) {
  const int e = blockIdx.x;
  const int m = num[e];
  if (!m) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ uint4 sx[MG * (MI / 8)];
  __shared__ int srow[MG], sp[MG];
  __shared__ float sw[MG];
  const uint4 *qd = qw_down + (size_t)e * HID * (MI / 32);
  const __hip_bfloat16 *sd = sc_down + (size_t)e * HID * (MI / 32);

  for (int g0 = 0; g0 < m; g0 += MG) {
    const int mm = min(MG, m - g0);
    if (tid < MG) {
      if (tid < mm) {
        const int p = items[off[e] + g0 + tid];
        sp[tid] = p;
        srow[tid] = p / TOPK;
        sw[tid] = lrw[p];
      } else { sp[tid] = 0; srow[tid] = 0; sw[tid] = 0.f; }
    }
    __syncthreads();
    const int nload = mm * (MI / 8);
    for (int idx = tid; idx < nload; idx += blockDim.x) {
      const int r = idx / (MI / 8), j = idx % (MI / 8);
      sx[idx] = *reinterpret_cast<const uint4 *>(h + (size_t)sp[r] * MI + j * 8);
    }
    __syncthreads();
    for (int row = warp * (HID / 8); row < (warp + 1) * (HID / 8); ++row) {
      const uint4 *rp = qd + (size_t)row * (MI / 32);
      const __hip_bfloat16 *sp = sd + (size_t)row * (MI / 32);
      float acc[MG];
#pragma unroll
      for (int i = 0; i < MG; ++i) acc[i] = 0.f;
      for (int u = lane; u < MI / 32; u += 32) {
        const uint4 w4 = rp[u];
        const float fs = snv_bf(reinterpret_cast<const uint16_t *>(sp)[u]);
        const uint32_t wd[4] = {w4.x, w4.y, w4.z, w4.w};
        const uint4 *xp = &sx[u * 4];
#pragma unroll
        for (int i = 0; i < MG; ++i) {
          const uint4 xv[4] = {xp[0], xp[1], xp[2], xp[3]};
#pragma unroll
          for (int wi = 0; wi < 4; ++wi) {
            const __hip_bfloat162 *xq = reinterpret_cast<const __hip_bfloat162 *>(&xv[wi]);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
              const float2 xf = __bfloat1622float2(xq[t]);
              const int n0 = (int)((wd[wi] >> (8 * t)) & 0xF) - 8;
              const int n1 = (int)((wd[wi] >> (8 * t + 4)) & 0xF) - 8;
              acc[i] = fmaf(xf.x, (float)n0 * fs, acc[i]);
              acc[i] = fmaf(xf.y, (float)n1 * fs, acc[i]);
            }
          }
          xp += MI / 8;
        }
      }
      warp_sum_n<MG>(acc);
      if (lane == 0)
#pragma unroll
        for (int i = 0; i < MG; ++i)
          if (i < mm) atomicAdd(&y[(size_t)srow[i] * HID + row], sw[i] * acc[i]);
    }
    __syncthreads();
  }
}

// sum the four rank slots of the chunk AllReduce
__global__ void snv_ar_sum_c(const float *__restrict__ recv, __hip_bfloat16 *__restrict__ out, int C) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= C * HID) return;
  float s = 0.f;
  for (int r = 0; r < TP; ++r) s += recv[(size_t)r * C * HID + i];
  out[i] = __float2bfloat16(s);
}

// shared-expert gate (sigmoid(dot(sh_gate, block))) per row
__global__ void snv_shared_gate_c(const __hip_bfloat16 *__restrict__ sg, const __hip_bfloat16 *__restrict__ x,
                                  float *__restrict__ g, int C) {
  const int r = blockIdx.x;
  if (r >= C) return;
  const int lane = threadIdx.x & 31;
  const __hip_bfloat16 *xp = x + (size_t)r * HID;
  float acc = 0.f;
  for (int k = lane * 4; k < HID; k += 128) {
    uint2 w2 = *reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(sg) + k);
    uint2 x2 = *reinterpret_cast<const uint2 *>(reinterpret_cast<const uint16_t *>(xp) + k);
    acc = fmaf(snv_bf(w2.x & 0xffff), snv_bf(x2.x & 0xffff), acc);
    acc = fmaf(snv_bf(w2.x >> 16), snv_bf(x2.x >> 16), acc);
    acc = fmaf(snv_bf(w2.y & 0xffff), snv_bf(x2.y & 0xffff), acc);
    acc = fmaf(snv_bf(w2.y >> 16), snv_bf(x2.y >> 16), acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off);
  if (lane == 0) g[r] = acc;
}

__global__ void snv_shared_glu_c(const __hip_bfloat16 *__restrict__ gu, __hip_bfloat16 *__restrict__ h, int C) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= C * MI) return;
  const int r = i / MI, j = i % MI;
  const __hip_bfloat16 *p = gu + (size_t)r * NGU;
  float g = snv_bf(reinterpret_cast<const uint16_t *>(p)[j]);
  float u = snv_bf(reinterpret_cast<const uint16_t *>(p)[MI + j]);
  h[i] = __float2bfloat16((g / (1.f + expf(-g))) * u);
}

__global__ void snv_shared_epi_c(const float *__restrict__ g, const __hip_bfloat16 *__restrict__ down,
                                 __hip_bfloat16 *__restrict__ moe, __hip_bfloat16 *__restrict__ prev, int C) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= C * HID) return;
  const int r = i / HID;
  const float s = 1.f / (1.f + expf(-g[r]));
  const float sg = __bfloat162float(__float2bfloat16(s * snv_bf(reinterpret_cast<const uint16_t *>(down)[i])));
  const __hip_bfloat16 o = __float2bfloat16(snv_bf(reinterpret_cast<const uint16_t *>(moe)[i]) + sg);
  moe[i] = o;
  prev[i] = o;
}

// ---------------------------------------------------------------- attention
// head norm (Gemma RMSNorm over HD) for q (stride 2*HD, NQ_L heads) and k
__global__ void snv_head_norm2_c(__hip_bfloat16 *__restrict__ q, const __hip_bfloat16 *__restrict__ qw,
                                 __hip_bfloat16 *__restrict__ k, const __hip_bfloat16 *__restrict__ kw,
                                 int C, int nq) {
  const int r = blockIdx.z, b = blockIdx.x;
  if (r >= C) return;
  const int lane = threadIdx.x & 31;
  __hip_bfloat16 *x = (b < nq) ? q + (size_t)r * FA_K + (size_t)b * 2 * HD
                               : k + (size_t)r * (NKV_L * HD) + (size_t)(b - nq) * HD;
  const __hip_bfloat16 *w = (b < nq) ? qw : kw;
  uint16_t *p = reinterpret_cast<uint16_t *>(x);
  float ss = 0.f;
  for (int i = lane; i < HD; i += 32) { float v = snv_bf(p[i]); ss += v * v; }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down(ss, off);
  __shared__ float rstd;
  if (lane == 0) rstd = rsqrtf(ss / HD + EPS);
  __syncthreads();
  for (int i = lane; i < HD; i += 32)
    p[i] = f2bf(snv_bf(p[i]) * rstd * (1.f + snv_bf(reinterpret_cast<const uint16_t *>(w)[i])));
}

// RoPE (q + k) and the KV append for C rows: block z = row, block x = 0..2
__global__ void snv_rope2_kv_c(__hip_bfloat16 *__restrict__ q, __hip_bfloat16 *__restrict__ k,
                               __hip_bfloat16 *__restrict__ kc, __hip_bfloat16 *__restrict__ vc,
                               const __hip_bfloat16 *__restrict__ v, int C, int pos0, int ctx) {
  const int r = blockIdx.z;
  if (r >= C) return;
  const int pos = pos0 + r;
  const int tid = threadIdx.x;
  const int half = RD / 2;
  __hip_bfloat16 *qr = q + (size_t)r * FA_K;
  __hip_bfloat16 *kr = k + (size_t)r * (NKV_L * HD);
  if (blockIdx.x < 2) {
    const int idx = blockIdx.x * blockDim.x + tid;
    if (idx >= NQ_L * half) return;
    const int h = idx / half, i = idx % half;
    float freq = powf(ROPE_THETA, -(float)(2 * i) / (float)RD);
    float ang = pos * freq, c = cosf(ang), s = sinf(ang);
    uint16_t *base = reinterpret_cast<uint16_t *>(qr) + (size_t)h * 2 * HD;
    float a = snv_bf(base[i]), b = snv_bf(base[i + half]);
    base[i] = f2bf(a * c - b * s);
    base[i + half] = f2bf(a * s + b * c);
    return;
  }
  if (tid < NKV_L * half) {
    const int h = tid / half, i = tid % half;
    float freq = powf(ROPE_THETA, -(float)(2 * i) / (float)RD);
    float ang = pos * freq, c = cosf(ang), s = sinf(ang);
    uint16_t *base = reinterpret_cast<uint16_t *>(kr) + (size_t)h * HD;
    float a = snv_bf(base[i]), b = snv_bf(base[i + half]);
    base[i] = f2bf(a * c - b * s);
    base[i + half] = f2bf(a * s + b * c);
  }
  __syncthreads();
  for (int i = tid; i < NKV_L * HD; i += blockDim.x) {
    kc[(size_t)pos * HD + i] = kr[i];
    vc[(size_t)pos * HD + i] = v[(size_t)r * (NKV_L * HD) + i];
  }
}

// S[row][pos] = (q*log2e/sqrt(HD)) . k  -- one warp per 16-row tile, kv tiles of 16
__global__ void snv_attn_scores_c(const __hip_bfloat16 *__restrict__ q, const __hip_bfloat16 *__restrict__ kc,
                                  float *__restrict__ S, int C, int kvlen, int ctx, int kvh) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = blockIdx.y;
  const int tile = blockIdx.x * 4 + warp;
  const int row0 = tile * 16;
  if (row0 >= C) return;
  const float qscale2 = 1.4426950408889634f / sqrtf((float)HD);
  FragC c;
  for (int pos0 = 0; pos0 < kvlen; pos0 += 16) {
    rw::fill_fragment(c, 0.f);
    for (int k4 = 0; k4 < HD / 16; ++k4) {
      FragA a;
      FragBc b;
      // q rows: head h at offset h*2*HD, row stride FA_K
      rw::load_matrix_sync(a, reinterpret_cast<const rw::bfloat16_t *>(q + (size_t)row0 * FA_K + (size_t)h * 2 * HD + k4 * 16), FA_K);
      rw::load_matrix_sync(b, reinterpret_cast<const rw::bfloat16_t *>(kc + (size_t)kvh * ctx * HD + (size_t)pos0 * HD + k4 * 16), HD);
      rw::mma_sync(c, a, b, c);
    }
    // scale q by qscale2 at store time (one multiply per score; the engine scales
    // the fp32 q registers, so this differs only in rounding order)
    __shared__ float sS[4][16][16];
    rw::store_matrix_sync(&sS[warp][0][0], c, 16, rw::mem_row_major);
    __syncwarp();
    float *dst = S + (size_t)h * C * ctx + (size_t)row0 * ctx + pos0;
    const int nrow = min(16, C - row0);
    const int npos = min(16, kvlen - pos0);
    for (int e = lane; e < nrow * npos; e += 32) {
      const int rr = e / npos, cc = e % npos;
      dst[(size_t)rr * ctx + cc] = sS[warp][rr][cc] * qscale2;
    }
    __syncwarp();
  }
}

// (part 2 continues in snv_kernels_part2.inc)
