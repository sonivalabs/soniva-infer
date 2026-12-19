// ============================================================================
// soniva-infer M1 — chunked prefill kernels, part 2 (attention softmax/PV, GDN,
// PLE). Continues namespace snv from part 1.
// ============================================================================

// masked softmax over the row's causal range, writing the bf16 P tile
__global__ void snv_attn_softmax_c(const float *__restrict__ S, __hip_bfloat16 *__restrict__ P,
                                   int C, int ctx, int pos0, int kvlen) {
  const int r = blockIdx.z, h = blockIdx.y;
  if (r >= C) return;
  const int tid = threadIdx.x;
  const int n = pos0 + r + 1;                       // kv positions 0..pos
  const float *s = S + (size_t)h * C * ctx + (size_t)r * ctx;
  __hip_bfloat16 *p = P + (size_t)h * C * ctx + (size_t)r * ctx;
  __shared__ float sh[256];
  float m = -INFINITY;
  for (int i = tid; i < n; i += blockDim.x) m = fmaxf(m, s[i]);
  sh[tid] = m;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) sh[tid] = fmaxf(sh[tid], sh[tid + off]);
    __syncthreads();
  }
  m = sh[0];
  float sum = 0.f;
  for (int i = tid; i < n; i += blockDim.x) sum += exp2f(s[i] - m);
  __syncthreads();
  sh[tid] = sum;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) sh[tid] += sh[tid + off];
    __syncthreads();
  }
  const float inv = 1.f / sh[0];
  for (int i = tid; i < n; i += blockDim.x) p[i] = __float2bfloat16(exp2f(s[i] - m) * inv);
  const __hip_bfloat16 z = __float2bfloat16(0.f);
  for (int i = n; i < kvlen; i += blockDim.x) p[i] = z;
}

// out[row][h*HD+d] = sigmoid(gate) * sum_pos P[row][pos] * V[pos][d]
// block = 16 warps: 4 row tiles x 4 dim tiles (64 rows x 64 dims)
__global__ void snv_attn_pv_c(const __hip_bfloat16 *__restrict__ P, const __hip_bfloat16 *__restrict__ vc,
                              const __hip_bfloat16 *__restrict__ q, __hip_bfloat16 *__restrict__ out,
                              int C, int ctx, int kvlen, int kvh) {
  const int warp = threadIdx.x >> 5;
  const int rg = warp >> 2, dt = warp & 3;
  const int h = blockIdx.y;
  const int row0 = blockIdx.x * 64 + rg * 16;
  const int d0 = blockIdx.z * 64 + dt * 16;
  if (row0 >= C) return;
  FragC c;
  rw::fill_fragment(c, 0.f);
  for (int pos0 = 0; pos0 < kvlen; pos0 += 16) {
    FragA a;
    FragBr b;
    rw::load_matrix_sync(a, reinterpret_cast<const rw::bfloat16_t *>(P + (size_t)h * C * ctx + (size_t)row0 * ctx + pos0), ctx);
    rw::load_matrix_sync(b, reinterpret_cast<const rw::bfloat16_t *>(vc + (size_t)kvh * ctx * HD + (size_t)pos0 * HD + d0), HD);
    rw::mma_sync(c, a, b, c);
  }
  __shared__ float sS[16][16][16];
  rw::store_matrix_sync(&sS[warp][0][0], c, 16, rw::mem_row_major);
  __syncwarp();
  const int lane = threadIdx.x & 31;
  const int nrow = min(16, C - row0);
  for (int e = lane; e < nrow * 16; e += 32) {
    const int rr = e / 16, dd = e % 16;
    const int r = row0 + rr, d = d0 + dd;
    const float g = 1.f / (1.f + expf(-snv_bf(reinterpret_cast<const uint16_t *>(q)[(size_t)r * FA_K + (size_t)h * 2 * HD + HD + d])));
    out[(size_t)r * HDK + (size_t)h * HD + d] = __float2bfloat16(sS[warp][rr][dd] * g);
  }
  __syncwarp();
}

// gated RMSNorm on the linear-attention output, one block per (row, head)
__global__ void snv_gated_rmsnorm_c(const float *__restrict__ x, const __hip_bfloat16 *__restrict__ w,
                                    const __hip_bfloat16 *__restrict__ z, __hip_bfloat16 *__restrict__ y,
                                    int C, int heads, int d) {
  const int r = blockIdx.y, h = blockIdx.x;
  if (r >= C) return;
  const int lane = threadIdx.x & 31;
  const float *xp = x + (size_t)r * heads * d + (size_t)h * d;
  float ss = 0.f;
  for (int i = lane; i < d; i += 32) ss += xp[i] * xp[i];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down(ss, off);
  __shared__ float rstd;
  if (lane == 0) rstd = rsqrtf(ss / d + EPS);
  __syncthreads();
  const __hip_bfloat16 *zp = z + (size_t)r * heads * d + (size_t)h * d;
  __hip_bfloat16 *yp = y + (size_t)r * heads * d + (size_t)h * d;
  for (int i = lane; i < d; i += 32) {
    float g = 1.f / (1.f + expf(-snv_bf(reinterpret_cast<const uint16_t *>(zp)[i])));
    float v = xp[i] * rstd * snv_bf(reinterpret_cast<const uint16_t *>(w)[i]) * g;
    yp[i] = __float2bfloat16(v);
  }
}

// GDN conv + recurrent update for a whole chunk in one launch. Same math as
// lin_attn_decode_ring; the only change is that the conv ring is pushed one token
// at a time inside the loop, so ringlen (8) < ntok is legal.
template <int NW, int U>
__global__ void __launch_bounds__(NW * 32) snv_lin_attn_ring_c(
    float *__restrict__ S, __hip_bfloat16 *__restrict__ ring,
    const __hip_bfloat16 *__restrict__ newv, const __hip_bfloat16 *__restrict__ wc,
    const uint16_t *__restrict__ zg, const uint16_t *__restrict__ ag, const uint16_t *__restrict__ bg,
    const float *__restrict__ Alog, const float *__restrict__ dtb,
    float *__restrict__ og, int pos0, int ntok, int ringlen, int statering, int split) {
  const int part = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int kh = h / G;
  const int rows_per_block = DV / split;
  const int rows_per_wave = rows_per_block / NW;
  const int j0 = part * rows_per_block + wave * rows_per_wave;
  const size_t sbase = (size_t)h * (size_t)(DV * DK);
  const size_t slot_stride = (size_t)NV_L * DV * DK;
  __shared__ float svv[DV];
  const float qscale = rsqrtf((float)DK);
  for (int t = 0; t < ntok; ++t) {
    const int q = pos0 + t;
    const int slot = q % ringlen;
    const uint16_t *src = reinterpret_cast<const uint16_t *>(newv) + (size_t)t * LA_K;
    uint16_t *dst = reinterpret_cast<uint16_t *>(ring) + (size_t)slot * LA_K;
    for (int i = tid; i < 3 * DK; i += blockDim.x) {
      const int c = (i < DK) ? (kh * DK + i)
                  : (i < 2 * DK) ? (NK_L * DK + kh * DK + (i - DK))
                  : (2 * NK_L * DK + h * DV + (i - 2 * DK));
      dst[c] = src[c];
    }
    __syncthreads();
    const float av = __uint_as_float((uint32_t)ag[(size_t)t * NV_L + h] << 16);
    const float bv = __uint_as_float((uint32_t)bg[(size_t)t * NV_L + h] << 16);
    const float x = av + dtb[h];
    const float sp = (x > 20.f) ? x : log1pf(expf(x));
    const float alpha = expf(-expf(Alog[h]) * sp);
    const float beta = 1.f / (1.f + expf(-bv));
    const uint16_t *r0 = reinterpret_cast<const uint16_t *>(ring) + (size_t)((q - 3 + ringlen) % ringlen) * LA_K;
    const uint16_t *r1 = reinterpret_cast<const uint16_t *>(ring) + (size_t)((q - 2 + ringlen) % ringlen) * LA_K;
    const uint16_t *r2 = reinterpret_cast<const uint16_t *>(ring) + (size_t)((q - 1 + ringlen) % ringlen) * LA_K;
    const uint16_t *r3 = reinterpret_cast<const uint16_t *>(ring) + (size_t)(q % ringlen) * LA_K;
    const uint16_t *wcu = reinterpret_cast<const uint16_t *>(wc);
    const float4 qf = conv4_slots(r0, r1, r2, r3, wcu, kh * DK + lane * 4);
    const float4 kf = conv4_slots(r0, r1, r2, r3, wcu, NK_L * DK + kh * DK + lane * 4);
    const float4 vf4 = conv4_slots(r0, r1, r2, r3, wcu, 2 * NK_L * DK + h * DV + lane * 4);
    float sq[2] = {dot4(qf, qf), dot4(kf, kf)};
    warp_sum_n<2>(sq);
    const float rq = (sq[0] > 1e-12f) ? rsqrtf(sq[0]) * qscale : 1e6f;
    const float rk = (sq[1] > 1e-12f) ? rsqrtf(sq[1]) : 1e6f;
    const float4 qr = make_float4(qf.x * rq, qf.y * rq, qf.z * rq, qf.w * rq);
    const float4 kr = make_float4(kf.x * rk, kf.y * rk, kf.z * rk, kf.w * rk);
    if (wave == 0) {
      svv[lane * 4 + 0] = vf4.x;
      svv[lane * 4 + 1] = vf4.y;
      svv[lane * 4 + 2] = vf4.z;
      svv[lane * 4 + 3] = vf4.w;
    }
    __syncthreads();
    const int sin_slot = ((q - 1) % statering + statering) % statering;
    float *Sin = S + (size_t)sin_slot * slot_stride;
    float *Sout = S + (size_t)(q % statering) * slot_stride;
    decode_rows2<U>(Sin, Sout, svv, og + (size_t)t * NV_L * DV + h * DV, sbase, 0,
                    j0, rows_per_wave, lane, kr, qr, alpha, beta);
    __syncthreads();
  }
}

// ---------------------------------------------------------------- PLE
__global__ void snv_ple_dequant_c(const uint8_t *__restrict__ src, __hip_bfloat16 *__restrict__ dst, int C) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= C * PLE_HEADS * PLE_DIM) return;
  const uint8_t b = src[i];
  const int s = (b >> 7) & 1, e = (b >> 3) & 0xF, m = b & 7;
  float v = (e == 0) ? (m / 8.f) * 0.015625f : (1.f + m / 8.f) * powf(2.f, (float)e - 7.f);
  if (s) v = -v;
  dst[i] = __float2bfloat16(v * PLE_SCALE);
}

__global__ void snv_ple_gate_c(const __hip_bfloat16 *__restrict__ kn, const __hip_bfloat16 *__restrict__ qn,
                               const __hip_bfloat16 *__restrict__ value, float *__restrict__ gate,
                               __hip_bfloat16 *__restrict__ gated, int C) {
  const int r = blockIdx.y, s = blockIdx.x;
  if (r >= C) return;
  const int lane = threadIdx.x & 31;
  const __hip_bfloat16 *knp = kn + (size_t)r * HCH + (size_t)s * HID;
  const __hip_bfloat16 *qnp = qn + (size_t)r * HCH + (size_t)s * HID;
  float acc = 0.f;
  for (int i = lane; i < HID; i += 32)
    acc += snv_bf(reinterpret_cast<const uint16_t *>(knp)[i]) * snv_bf(reinterpret_cast<const uint16_t *>(qnp)[i]);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off);
  __shared__ float g;
  if (lane == 0) {
    float v = acc / sqrtf((float)HID);
    g = 1.f / (1.f + expf(-(v < 0 ? -1.f : 1.f) * sqrtf(fmaxf(fabsf(v), 1e-6f))));
    gate[(size_t)r * HC + s] = g;
  }
  __syncthreads();
  const __hip_bfloat16 *vp = value + (size_t)r * HID;
  __hip_bfloat16 *gp = gated + (size_t)r * HCH + (size_t)s * HID;
  for (int i = lane; i < HID; i += 32)
    gp[i] = __float2bfloat16(g * snv_bf(reinterpret_cast<const uint16_t *>(vp)[i]));
}

// chunk AllReduce, three steps on each rank's stream:
//   1. hipMemcpyPeerAsync (DMA) writes this rank's slice into every peer's slot,
//   2. snv_ar_flag publishes the epoch once the copies are complete,
//   3. snv_ar_sum spins (block 0 only; the other blocks wait on a local flag so the
//      peer flags are not hammered by 64 blocks) and sums the four slots.
__global__ void snv_ar_flag(int *const *peer_flag, int rank, int epoch) {
  if (threadIdx.x == 0) {
    __threadfence_system();
    // Plain stores to peer memory land in the peer's HBM but do not invalidate
    // a line the peer already cached in L2, so the peer's volatile spin can
    // read a stale epoch forever (measured: 0.8 s per failed wait).  Publish
    // with a system-scope release store instead.
    for (int p = 0; p < TP; ++p) {
      if (p == rank) continue;
      __hip_atomic_store(&peer_flag[p][rank], epoch, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
    }
  }
}

__global__ void snv_ar_sum(__hip_bfloat16 *__restrict__ bf, const float4 *__restrict__ self,
                           float4 *const *peer_recv, int *const *peer_flag,
                           int nvec, int rank, int q, int epoch,
                           int *__restrict__ go) {
  const int tid = threadIdx.x + blockIdx.x * blockDim.x;
  const int nt = gridDim.x * blockDim.x;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    for (int p = 0; p < TP; ++p) {
      if (p == rank) continue;
      int spins = 0;
      while (__hip_atomic_load(&peer_flag[rank][p], __ATOMIC_ACQUIRE,
                               __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
        if (++spins > AR_SPIN_LIMIT) { atomicAdd(&g_ar_fail, 1); break; }
      }
    }
    __threadfence_system();
    __hip_atomic_store(go, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
  if (blockIdx.x != 0 && threadIdx.x == 0) {
    int spins = 0;
    while (__hip_atomic_load(go, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch) {
      // A local block that never sees `go` must also surface a failure: the
      // host reads g_ar_fail after the chunk and aborts the request (no silent
      // continuation with a partially reduced buffer).
      if (++spins > AR_SPIN_LIMIT) { atomicAdd(&g_ar_fail, 1); break; }
    }
  }
  __syncthreads();
  const size_t stride = (size_t)TP * nvec;
  const float4 *my = peer_recv[rank] + (size_t)q * stride;
  for (int i = tid; i < nvec; i += nt) {
    float4 acc = self[i];                       // own partial, read directly
    for (int p = 0; p < TP; ++p) {
      if (p == rank) continue;
      const float4 v = *(float4 *)(my + (size_t)p * nvec + i);
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    bf[4 * i + 0] = __float2bfloat16(acc.x);
    bf[4 * i + 1] = __float2bfloat16(acc.y);
    bf[4 * i + 2] = __float2bfloat16(acc.z);
    bf[4 * i + 3] = __float2bfloat16(acc.w);
  }
}

// ============================================================================
// Sprint B — prefill MoE expert kernels as 16x16x16 fp16 WMMA (fp32 accumulate)
//
// The legacy snv_gate_up_m / snv_down_m read one expert per 256-thread block
// with MG=8-token passes and a 40 KB static LDS x-tile: 1 resident block per CU
// and a full weight re-read for every 8-token group, so a hot expert (max m up
// to 178 at C=256) serialises ceil(m/8) sequential weight passes inside one
// block. The kernels below instead:
//   * tile 16 tokens x 16 weight rows x 16 K per WMMA and pad K-tiles to the
//     measured bank-conflict-free LDS stride LD=72 (LD=40 measured 4.3x slower
//     over 48 layers on gfx1201);
//   * split each expert's rows across 10 (gate_up) / 40 (down) blocks and
//     interleave 16-token M-tiles over grid.z=4, so a hot expert fans out
//     across CUs instead of serialising;
//   * fold the g32 scale into an fp16 weight ((n-8)*s, ~2^-11 relative) so the
//     tensor cores do the MACs; activations stay bf16 in memory and are
//     converted to fp16 per tile (exact for bf16 mantissas in range).
// Numerics: h is still bf16-rounded and y still accumulates fp32 atomics; the
// only change is the weight rounding and the WMMA K-reduction order.
// Escape hatch (A/B): SONIVA_PREFILL_OPT=0 restores the legacy kernels.
// ============================================================================
using FragA_h = rw::fragment<rw::matrix_a, 16, 16, 16, rw::hfloat16_t, rw::row_major>;
using FragBr_h = rw::fragment<rw::matrix_b, 16, 16, 16, rw::hfloat16_t, rw::col_major>;

__device__ __forceinline__ __half2 snv_bf16x2_to_h2(uint32_t w) {
  const float f0 = __uint_as_float((w & 0xffffu) << 16);
  const float f1 = __uint_as_float(w & 0xffff0000u);
  return __floats2half2_rn(f0, f1);
}

// 8 nibbles (uint32) -> 4 half2 of (n - 8) * s
__device__ __forceinline__ void snv_deq_u32_h2x4(uint32_t w, float s, __half2 *dst) {
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const uint32_t by = (w >> (8 * b)) & 0xFFu;
    const int n0 = (int)(by & 0xFu) - 8;
    const int n1 = (int)(by >> 4) - 8;
    dst[b] = __floats2half2_rn((float)n0 * s, (float)n1 * s);
  }
}

__device__ __forceinline__ void snv_deq_uint2_h2x8(uint2 w, float s, __half2 *dst) {
  snv_deq_u32_h2x4(w.x, s, dst);
  snv_deq_u32_h2x4(w.y, s, dst + 4);
}

// gate/up: grid (128 experts, MI/64 = 10 row splits, z M-tile interleave),
// block 128 threads (4 warps). Warp w owns gate rows [j0, j0+16) and the
// matching up rows [MI+j0, MI+j0+16); loops M-tiles of 16 routed tokens.
__global__ void __launch_bounds__(128) snv_gate_up_wmma(
    const uint4 *__restrict__ qw_gu, const __hip_bfloat16 *__restrict__ sc_gu,
    const __hip_bfloat16 *__restrict__ x, __hip_bfloat16 *__restrict__ h,
    const int *__restrict__ off, const int *__restrict__ num,
    const int *__restrict__ items, const float *__restrict__ lrw, int C) {
  (void)lrw; (void)C;
  constexpr int WARPS = 4;
  constexpr int LD = 72;              // padded fp16 row stride (rocWMMA sweet spot)
  constexpr int NU = HID / 32;        // 80 g32 groups per weight row
  const int e = blockIdx.x;
  const int m = num[e];
  if (!m) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int j0 = blockIdx.y * (WARPS * 16) + warp * 16;
  __shared__ __half sW[WARPS][2][16 * LD];   // gate / up weight tiles per warp
  __shared__ __half sX[WARPS][16 * LD];      // 16-token activation tile per warp
  const int row = lane >> 1, half = lane & 1;
  const uint2 *qgu2 = reinterpret_cast<const uint2 *>(qw_gu) + (size_t)e * NGU * NU * 2;
  const __hip_bfloat16 *sgu_e = sc_gu + (size_t)e * NGU * NU;
  const int g_row = j0 + row;
  const int u_row = MI + j0 + row;
  const int nMT = (m + 15) >> 4;
  for (int mt = blockIdx.z; mt < nMT; mt += gridDim.z) {
    const int g0 = mt * 16;
    const int mm = min(16, m - g0);
    const int tok = row;
    int p = 0, tokrow = 0;
    if (tok < mm) { p = items[off[e] + g0 + tok]; tokrow = p / TOPK; }
    FragC cg, cu;
    rw::fill_fragment(cg, 0.f);
    rw::fill_fragment(cu, 0.f);
    const __hip_bfloat16 *xrow = x + (size_t)tokrow * HID;
    uint2 gw = make_uint2(0, 0), uw = make_uint2(0, 0);
    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
    float sg = 0.f, su = 0.f;
    {
      gw = qgu2[((size_t)g_row * NU + 0) * 2 + half];
      uw = qgu2[((size_t)u_row * NU + 0) * 2 + half];
      sg = __bfloat162float(sgu_e[(size_t)g_row * NU + 0]);
      su = __bfloat162float(sgu_e[(size_t)u_row * NU + 0]);
      if (tok < mm) {
        xv0 = *reinterpret_cast<const uint4 *>(xrow + half * 16);
        xv1 = *reinterpret_cast<const uint4 *>(xrow + half * 16 + 8);
      }
    }
    for (int kt = 0; kt < NU; ++kt) {
      snv_deq_uint2_h2x8(gw, sg, reinterpret_cast<__half2 *>(&sW[warp][0][row * LD + half * 16]));
      snv_deq_uint2_h2x8(uw, su, reinterpret_cast<__half2 *>(&sW[warp][1][row * LD + half * 16]));
      {
        uint4 o0, o1;
        __half2 h0 = snv_bf16x2_to_h2(xv0.x), h1 = snv_bf16x2_to_h2(xv0.y);
        __half2 h2 = snv_bf16x2_to_h2(xv0.z), h3 = snv_bf16x2_to_h2(xv0.w);
        __half2 h4 = snv_bf16x2_to_h2(xv1.x), h5 = snv_bf16x2_to_h2(xv1.y);
        __half2 h6 = snv_bf16x2_to_h2(xv1.z), h7 = snv_bf16x2_to_h2(xv1.w);
        o0.x = *reinterpret_cast<uint32_t *>(&h0); o0.y = *reinterpret_cast<uint32_t *>(&h1);
        o0.z = *reinterpret_cast<uint32_t *>(&h2); o0.w = *reinterpret_cast<uint32_t *>(&h3);
        o1.x = *reinterpret_cast<uint32_t *>(&h4); o1.y = *reinterpret_cast<uint32_t *>(&h5);
        o1.z = *reinterpret_cast<uint32_t *>(&h6); o1.w = *reinterpret_cast<uint32_t *>(&h7);
        __half2 *xd = reinterpret_cast<__half2 *>(&sX[warp][tok * LD + half * 16]);
        reinterpret_cast<uint4 *>(xd)[0] = o0;
        reinterpret_cast<uint4 *>(xd)[1] = o1;
      }
      __syncwarp();
      if (kt + 1 < NU) {
        gw = qgu2[((size_t)g_row * NU + kt + 1) * 2 + half];
        uw = qgu2[((size_t)u_row * NU + kt + 1) * 2 + half];
        sg = __bfloat162float(sgu_e[(size_t)g_row * NU + kt + 1]);
        su = __bfloat162float(sgu_e[(size_t)u_row * NU + kt + 1]);
        if (tok < mm) {
          xv0 = *reinterpret_cast<const uint4 *>(xrow + (kt + 1) * 32 + half * 16);
          xv1 = *reinterpret_cast<const uint4 *>(xrow + (kt + 1) * 32 + half * 16 + 8);
        }
      }
#pragma unroll
      for (int k16 = 0; k16 < 2; ++k16) {
        FragBr_h b;
        rw::load_matrix_sync(b, reinterpret_cast<const rw::hfloat16_t *>(&sX[warp][k16 * 16]), LD);
        FragA_h ag, au;
        rw::load_matrix_sync(ag, reinterpret_cast<const rw::hfloat16_t *>(&sW[warp][0][k16 * 16]), LD);
        rw::load_matrix_sync(au, reinterpret_cast<const rw::hfloat16_t *>(&sW[warp][1][k16 * 16]), LD);
        rw::mma_sync(cg, ag, b, cg);
        rw::mma_sync(cu, au, b, cu);
      }
      __syncwarp();
    }
    // epilogue: fragments -> LDS (overlay sW), silu(gate) * up -> bf16 h
    float *sCg = reinterpret_cast<float *>(&sW[warp][0][0]);
    float *sCu = reinterpret_cast<float *>(&sW[warp][1][0]);
    rw::store_matrix_sync(sCg, cg, 16, rw::mem_row_major);
    rw::store_matrix_sync(sCu, cu, 16, rw::mem_row_major);
    __syncwarp();
    if (tok < mm) {
      __hip_bfloat16 out[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = half * 8 + i;
        const float gv = sCg[r * 16 + tok];
        const float uv = sCu[r * 16 + tok];
        out[i] = __float2bfloat16(silu(gv) * uv);
      }
      *reinterpret_cast<uint4 *>(h + (size_t)p * MI + j0 + half * 8) =
          *reinterpret_cast<uint4 *>(out);
    }
    __syncwarp();
  }
}

// down: grid (128 experts, HID/64 = 40 row splits, z M-tile interleave), block
// 128 threads (4 warps), one 16-row output tile per warp; lrw-weighted
// partials are atomic-added into the per-token f32 accumulator y.
__global__ void __launch_bounds__(128) snv_down_wmma(
    const uint4 *__restrict__ qw_down, const __hip_bfloat16 *__restrict__ sc_down,
    const __hip_bfloat16 *__restrict__ h, float *__restrict__ y,
    const int *__restrict__ off, const int *__restrict__ num,
    const int *__restrict__ items, const float *__restrict__ lrw) {
  constexpr int WARPS = 4;
  constexpr int LD = 72;
  constexpr int NU = MI / 32;         // 20 g32 groups per weight row
  const int e = blockIdx.x;
  const int m = num[e];
  if (!m) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int j0 = blockIdx.y * (WARPS * 16) + warp * 16;
  __shared__ __half sW[WARPS][16 * LD];
  __shared__ __half sX[WARPS][16 * LD];
  const int row = lane >> 1, half = lane & 1;
  const uint2 *qd2 = reinterpret_cast<const uint2 *>(qw_down) + (size_t)e * HID * NU * 2;
  const __hip_bfloat16 *sd_e = sc_down + (size_t)e * HID * NU;
  const int w_row = j0 + row;
  const int nMT = (m + 15) >> 4;
  for (int mt = blockIdx.z; mt < nMT; mt += gridDim.z) {
    const int g0 = mt * 16;
    const int mm = min(16, m - g0);
    const int tok = row;
    int p = 0;
    if (tok < mm) p = items[off[e] + g0 + tok];
    FragC c;
    rw::fill_fragment(c, 0.f);
    const __hip_bfloat16 *hrow = h + (size_t)p * MI;
    uint2 ww = make_uint2(0, 0);
    uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = make_uint4(0, 0, 0, 0);
    float s = 0.f;
    {
      ww = qd2[((size_t)w_row * NU + 0) * 2 + half];
      s = __bfloat162float(sd_e[(size_t)w_row * NU + 0]);
      if (tok < mm) {
        xv0 = *reinterpret_cast<const uint4 *>(hrow + half * 16);
        xv1 = *reinterpret_cast<const uint4 *>(hrow + half * 16 + 8);
      }
    }
    for (int kt = 0; kt < NU; ++kt) {
      snv_deq_uint2_h2x8(ww, s, reinterpret_cast<__half2 *>(&sW[warp][row * LD + half * 16]));
      {
        uint4 o0, o1;
        __half2 h0 = snv_bf16x2_to_h2(xv0.x), h1 = snv_bf16x2_to_h2(xv0.y);
        __half2 h2 = snv_bf16x2_to_h2(xv0.z), h3 = snv_bf16x2_to_h2(xv0.w);
        __half2 h4 = snv_bf16x2_to_h2(xv1.x), h5 = snv_bf16x2_to_h2(xv1.y);
        __half2 h6 = snv_bf16x2_to_h2(xv1.z), h7 = snv_bf16x2_to_h2(xv1.w);
        o0.x = *reinterpret_cast<uint32_t *>(&h0); o0.y = *reinterpret_cast<uint32_t *>(&h1);
        o0.z = *reinterpret_cast<uint32_t *>(&h2); o0.w = *reinterpret_cast<uint32_t *>(&h3);
        o1.x = *reinterpret_cast<uint32_t *>(&h4); o1.y = *reinterpret_cast<uint32_t *>(&h5);
        o1.z = *reinterpret_cast<uint32_t *>(&h6); o1.w = *reinterpret_cast<uint32_t *>(&h7);
        __half2 *xd = reinterpret_cast<__half2 *>(&sX[warp][tok * LD + half * 16]);
        reinterpret_cast<uint4 *>(xd)[0] = o0;
        reinterpret_cast<uint4 *>(xd)[1] = o1;
      }
      __syncwarp();
      if (kt + 1 < NU) {
        ww = qd2[((size_t)w_row * NU + kt + 1) * 2 + half];
        s = __bfloat162float(sd_e[(size_t)w_row * NU + kt + 1]);
        if (tok < mm) {
          xv0 = *reinterpret_cast<const uint4 *>(hrow + (kt + 1) * 32 + half * 16);
          xv1 = *reinterpret_cast<const uint4 *>(hrow + (kt + 1) * 32 + half * 16 + 8);
        }
      }
#pragma unroll
      for (int k16 = 0; k16 < 2; ++k16) {
        FragBr_h b;
        rw::load_matrix_sync(b, reinterpret_cast<const rw::hfloat16_t *>(&sX[warp][k16 * 16]), LD);
        FragA_h a;
        rw::load_matrix_sync(a, reinterpret_cast<const rw::hfloat16_t *>(&sW[warp][k16 * 16]), LD);
        rw::mma_sync(c, a, b, c);
      }
      __syncwarp();
    }
    float *sC = reinterpret_cast<float *>(&sW[warp][0]);
    rw::store_matrix_sync(sC, c, 16, rw::mem_row_major);
    __syncwarp();
    if (tok < mm) {
      const float wgt = lrw[p];
      const int yrow = p / TOPK;
      float *yp = y + (size_t)yrow * HID + j0 + half * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = half * 8 + i;
        atomicAdd(yp + i, wgt * sC[r * 16 + tok]);
      }
    }
    __syncwarp();
  }
}

// ============================================================================
// Backlog #3 — fused causal prefill attention (FlashAttention-style online
// softmax over K/V tiles held in LDS + f32 accumulator fragments).
//
// Replaces the three-kernel S/P path (snv_attn_scores_c -> global S,
// snv_attn_softmax_c -> global P, snv_attn_pv_c) for the 12 full-attention
// layers of the chunked prefill.  S and P never touch global memory: each
// block owns one 16-row tile of one Q head, keeps its Q tile in LDS, streams
// K/V tiles from the shared KV head, and carries the running max m_i, the row
// sum l_i and the f32 output accumulator (four 16x16 WMMA accumulator
// fragments per warp = 64 output dims x 4 warps = HD = 256) in registers.
//
//   grid  : dim3(ceil(C / 16), NQ_L)     block: 128 threads (4 wave32 warps)
//   warp w: QK^T for kv columns 16w..16w+15 (HD/16 16x16x16 MMAs) -> sS,
//           then PV for output dims [64w, 64w+64) over the tile's 4
//           k-fragments x 4 dim fragments.
//
// Numerics: q and k are the same bf16 head-normed + RoPE'd tensors the legacy
// path reads, the score reduction runs the same k4 order and multiplies by
// log2(e)/sqrt(HD); softmax is exp2f in f32 with an online running max and a
// f32 row sum; P is rounded to bf16 per tile before the PV WMMA (the legacy
// path rounds it per row); the f32 accumulator is rescaled by alpha =
// exp2(m_old - m_new) only when a row's max advanced (LDS round-trip of the
// four fragments, private per warp); the epilogue multiplies by 1/l_i and the
// per-dim sigmoid gate carried in the q head's second HD half, then stores
// bf16 like snv_attn_pv_c.
//
// Causal masking: row r of the chunk sits at absolute position base + row0 + r
// and attends kv positions 0..base+row0+r inclusive.  Blocks past
// kv_end = base + row0 + nrow are skipped, the diagonal tile is masked per
// element, and the last partial kv block stages zero-padded K/V slices in LDS
// so no global read ever exceeds kvlen (the KV arrays are exactly ctx rows).
//
// Escape hatch (A/B): SONIVA_FLASH_PREFILL=0 restores the legacy S/P path.
// ============================================================================
constexpr int FBR  = 16;        // rows per block (one 16x16 row tile)
constexpr int FBC  = 64;        // kv positions per tile (4 warps x 16)
constexpr int FLDQ = HD + 8;    // 264: padded bf16 row stride, Q tile in LDS
constexpr int FLDP = FBC + 8;   // 72:  padded bf16 row stride, P tile in LDS

__global__ void __launch_bounds__(128) snv_attn_flash_c(
    const __hip_bfloat16 *__restrict__ q,     // [C][FA_K]  q|gate, head h at h*2*HD
    const __hip_bfloat16 *__restrict__ kc,    // [ctx][HD]  KV head 0 (after RoPE)
    const __hip_bfloat16 *__restrict__ vc,    // [ctx][HD]  KV head 0
    __hip_bfloat16 *__restrict__ out,         // [C][HDK]   out[r][h*HD + d]
    int C, int base, int kvlen) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = blockIdx.y;
  const int row0 = blockIdx.x * FBR;
  if (row0 >= C) return;
  const int nrow = min(FBR, C - row0);
  const float qscale2 = 1.4426950408889634f / sqrtf((float)HD);

  __shared__ __align__(16) __hip_bfloat16 sQ[FBR][FLDQ];
  __shared__ __align__(16) __hip_bfloat16 sP[FBR][FLDP];
  __shared__ __align__(16) __hip_bfloat16 sEdge[4][16 * 16];
  __shared__ __align__(16) float sS[FBR][FBC];
  __shared__ __align__(16) float sAcc[4][FBR][16];
  __shared__ float sM[FBR], sL[FBR], sAlpha[FBR];

  // Q tile -> LDS (rows past nrow zero-filled; they are never written out).
  for (int idx = tid; idx < FBR * (HD / 8); idx += 128) {
    const int r = idx / (HD / 8), j = idx % (HD / 8);
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (r < nrow)
      v = *reinterpret_cast<const uint4 *>(
          q + (size_t)(row0 + r) * FA_K + (size_t)h * 2 * HD + j * 8);
    *reinterpret_cast<uint4 *>(&sQ[r][j * 8]) = v;
  }
  if (tid < FBR) { sM[tid] = -INFINITY; sL[tid] = 0.f; sAlpha[tid] = 1.f; }

  FragC acc0, acc1, acc2, acc3;
  rw::fill_fragment(acc0, 0.f);
  rw::fill_fragment(acc1, 0.f);
  rw::fill_fragment(acc2, 0.f);
  rw::fill_fragment(acc3, 0.f);
  __syncthreads();

  const int kv_end = base + row0 + nrow;   // exclusive causal bound of the tile
  for (int pos0 = 0; pos0 < kv_end; pos0 += FBC) {
    // ---- 1. QK^T: warp w produces S[0..15][16w .. 16w+15] ------------------
    {
      const int start = pos0 + 16 * warp;
      if (start < kv_end) {
        FragC sf;
        rw::fill_fragment(sf, 0.f);
        if (start + 16 <= kvlen) {
          for (int k4 = 0; k4 < HD / 16; ++k4) {
            FragA a;
            FragBc bc;
            rw::load_matrix_sync(a, reinterpret_cast<const rw::bfloat16_t *>(&sQ[0][k4 * 16]), FLDQ);
            rw::load_matrix_sync(bc, reinterpret_cast<const rw::bfloat16_t *>(
                                     kc + (size_t)start * HD + k4 * 16), HD);
            rw::mma_sync(sf, a, bc, sf);
          }
        } else {
          // Partial 16-position block (kvlen falls inside it): stage a
          // zero-padded 16x16 K slice per k4 in this warp's edge buffer so the
          // global read never passes kvlen.
          const int nvalid = kvlen - start;
          const int erow = lane >> 1, ehalf = lane & 1;
          for (int k4 = 0; k4 < HD / 16; ++k4) {
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (erow < nvalid)
              v = *reinterpret_cast<const uint4 *>(
                  kc + (size_t)(start + erow) * HD + k4 * 16 + ehalf * 8);
            *reinterpret_cast<uint4 *>(&sEdge[warp][erow * 16 + ehalf * 8]) = v;
            __syncwarp();
            FragA a;
            FragBc bc;
            rw::load_matrix_sync(a, reinterpret_cast<const rw::bfloat16_t *>(&sQ[0][k4 * 16]), FLDQ);
            rw::load_matrix_sync(bc, reinterpret_cast<const rw::bfloat16_t *>(&sEdge[warp][0]), 16);
            rw::mma_sync(sf, a, bc, sf);
            __syncwarp();
          }
        }
        for (int i = 0; i < sf.num_elements; ++i) sf[i] *= qscale2;
        rw::store_matrix_sync(&sS[0][16 * warp], sf, FBC, rw::mem_row_major);
      }
    }
    __syncthreads();

    // ---- 2. online softmax over the 16x64 tile -----------------------------
    {
      const int sr = tid >> 3;        // row in tile 0..15
      const int seg = tid & 7;        // 8-column segment 0..7
      const int maxpos = base + row0 + sr;
      const bool valid_row = sr < nrow;
      float v[8];
      float tm = -INFINITY;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = seg * 8 + j;
        if (valid_row && pos0 + col <= maxpos) {
          v[j] = sS[sr][col];
          tm = fmaxf(tm, v[j]);
        } else {
          v[j] = -INFINITY;
        }
      }
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) tm = fmaxf(tm, __shfl_xor(tm, off));
      const float m_old = sM[sr];
      float m_new, alpha;
      if (tm > m_old) { m_new = tm; alpha = (m_old == -INFINITY) ? 0.f : exp2f(m_old - m_new); }
      else { m_new = m_old; alpha = 1.f; }
      float p[8];
      float psum = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int col = seg * 8 + j;
        const bool masked = !(valid_row && pos0 + col <= maxpos);
        p[j] = masked ? 0.f : exp2f(v[j] - m_new);
        psum += p[j];
      }
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) psum += __shfl_xor(psum, off);
#pragma unroll
      for (int j = 0; j < 8; ++j) sP[sr][seg * 8 + j] = __float2bfloat16(p[j]);
      if (seg == 0) {
        sM[sr] = m_new;
        sL[sr] = sL[sr] * alpha + psum;
        sAlpha[sr] = alpha;
      }
    }
    __syncthreads();

    // ---- 3. rescale the f32 accumulator when a row max advanced ------------
    {
      bool need = false;
#pragma unroll
      for (int r = 0; r < FBR; ++r) need = need || (sAlpha[r] != 1.f);
      if (need) {
#define SNV_FLASH_RESCALE(ACC)                                                    \
        do {                                                                      \
          float *sa = &sAcc[warp][0][0];                                          \
          rw::store_matrix_sync(sa, (ACC), 16, rw::mem_row_major);                \
          __syncwarp();                                                           \
          for (int idx = lane; idx < 256; idx += 32) sa[idx] *= sAlpha[idx >> 4]; \
          __syncwarp();                                                           \
          rw::load_matrix_sync((ACC), sa, 16, rw::mem_row_major);                 \
          __syncwarp();                                                           \
        } while (0)
        SNV_FLASH_RESCALE(acc0);
        SNV_FLASH_RESCALE(acc1);
        SNV_FLASH_RESCALE(acc2);
        SNV_FLASH_RESCALE(acc3);
#undef SNV_FLASH_RESCALE
      }
    }

    // ---- 4. P x V over the tile --------------------------------------------
    {
      const int d0 = warp * 64;
      for (int kf = 0; kf < 4; ++kf) {
        const int qstart = pos0 + 16 * kf;
        if (qstart >= kvlen) break;
        FragA pa;
        rw::load_matrix_sync(pa, reinterpret_cast<const rw::bfloat16_t *>(&sP[0][kf * 16]), FLDP);
        if (qstart + 16 <= kvlen) {
          FragBr vb;
          rw::load_matrix_sync(vb, reinterpret_cast<const rw::bfloat16_t *>(
                                   vc + (size_t)qstart * HD + d0 + 0), HD);
          rw::mma_sync(acc0, pa, vb, acc0);
          rw::load_matrix_sync(vb, reinterpret_cast<const rw::bfloat16_t *>(
                                   vc + (size_t)qstart * HD + d0 + 16), HD);
          rw::mma_sync(acc1, pa, vb, acc1);
          rw::load_matrix_sync(vb, reinterpret_cast<const rw::bfloat16_t *>(
                                   vc + (size_t)qstart * HD + d0 + 32), HD);
          rw::mma_sync(acc2, pa, vb, acc2);
          rw::load_matrix_sync(vb, reinterpret_cast<const rw::bfloat16_t *>(
                                   vc + (size_t)qstart * HD + d0 + 48), HD);
          rw::mma_sync(acc3, pa, vb, acc3);
        } else {
          // Partial k-block: stage zero-padded V slices per dim fragment.
          const int nvalid = kvlen - qstart;
          const int erow = lane >> 1, ehalf = lane & 1;
          for (int df = 0; df < 4; ++df) {
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (erow < nvalid)
              v = *reinterpret_cast<const uint4 *>(
                  vc + (size_t)(qstart + erow) * HD + d0 + df * 16 + ehalf * 8);
            *reinterpret_cast<uint4 *>(&sEdge[warp][erow * 16 + ehalf * 8]) = v;
            __syncwarp();
            FragBr vb;
            rw::load_matrix_sync(vb, reinterpret_cast<const rw::bfloat16_t *>(&sEdge[warp][0]), 16);
            if (df == 0) rw::mma_sync(acc0, pa, vb, acc0);
            else if (df == 1) rw::mma_sync(acc1, pa, vb, acc1);
            else if (df == 2) rw::mma_sync(acc2, pa, vb, acc2);
            else rw::mma_sync(acc3, pa, vb, acc3);
            __syncwarp();
          }
        }
      }
    }
    __syncthreads();
  }

  // ---- epilogue: out = acc / l * sigmoid(gate) -------------------------------
  {
    const uint16_t *q16 = reinterpret_cast<const uint16_t *>(q);
#define SNV_FLASH_EPI(ACC, DF)                                                    \
    do {                                                                          \
      rw::store_matrix_sync(&sAcc[warp][0][0], (ACC), 16, rw::mem_row_major);    \
      __syncwarp();                                                               \
      for (int idx = lane; idx < 256; idx += 32) {                                \
        const int r = idx >> 4, dd = idx & 15;                                    \
        if (r < nrow) {                                                           \
          const int d = warp * 64 + (DF) * 16 + dd;                               \
          const float gate = snv_bf(                                              \
              q16[(size_t)(row0 + r) * FA_K + (size_t)h * 2 * HD + HD + d]);      \
          const float g = 1.f / (1.f + expf(-gate));                              \
          out[(size_t)(row0 + r) * HDK + (size_t)h * HD + d] =                    \
              __float2bfloat16(sAcc[warp][0][idx] * (1.f / sL[r]) * g);           \
        }                                                                         \
      }                                                                           \
      __syncwarp();                                                               \
    } while (0)
    SNV_FLASH_EPI(acc0, 0);
    SNV_FLASH_EPI(acc1, 1);
    SNV_FLASH_EPI(acc2, 2);
    SNV_FLASH_EPI(acc3, 3);
#undef SNV_FLASH_EPI
  }
}

}  // namespace snv
