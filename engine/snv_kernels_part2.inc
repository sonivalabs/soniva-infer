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

__global__ void snv_ar_sum(__hip_bfloat16 *__restrict__ bf, float4 *const *peer_recv,
                           int *const *peer_flag, int nvec, int rank, int q, int epoch,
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
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < TP; ++p) {
      const float4 v = *(float4 *)(my + (size_t)p * nvec + i);
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    bf[4 * i + 0] = __float2bfloat16(acc.x);
    bf[4 * i + 1] = __float2bfloat16(acc.y);
    bf[4 * i + 2] = __float2bfloat16(acc.z);
    bf[4 * i + 3] = __float2bfloat16(acc.w);
  }
}

}  // namespace snv
