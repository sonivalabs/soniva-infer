// ============================================================================
// soniva-infer v0.2b — FP8 (E4M3) KV pool kernels.
//
// The decode path is the locked engine's bf16 attention (`attn_splitk` reads
// uint16/bf16 pairs, and the GV/GC graphs bake its pointers), so the pool is a
// *storage* format, not a decode format: bind-out quantises a session's working
// KV into its pool region, bind-in dequantises it back into the graph-captured
// bf16 working set.  Both directions are device-to-device, so a swap no longer
// crosses PCIe — that is what makes interleaving 3-4 sessions cheap.
//
// Layout, per tensor t (24 target K/V rows + the drafter's K,V), per session:
//   payload  t * cap * HD   bytes   (E4M3, one byte per element)
//   scale    t * cap        floats  (absmax(row)/448, the locked loader's rule)
//
// One warp per row: HD = 256 = 32 lanes x 8 elements, so a row is one uint4 of
// bf16 in, one 8-byte store of fp8 out.
// ============================================================================
namespace snv {

static_assert(HD == 256, "kv pool kernels assume HD == 256");
constexpr int KV_WARP_ELEMS = 8;   // HD / 32

__device__ __forceinline__ float kv_warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off));
  return v;
}

// bf16 rows -> E4M3 payload + one fp32 scale per row.
__global__ void snv_kv_quant_c(const uint16_t *__restrict__ src, uint8_t *__restrict__ dst,
                               float *__restrict__ sc, int nrows) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= nrows) return;
  const __hip_bfloat16 *row = reinterpret_cast<const __hip_bfloat16 *>(src) + (size_t)warp * HD;
  float f[KV_WARP_ELEMS];
  float m = 0.f;
#pragma unroll
  for (int i = 0; i < KV_WARP_ELEMS; ++i) {
    f[i] = __bfloat162float(row[lane * KV_WARP_ELEMS + i]);
    m = fmaxf(m, fabsf(f[i]));
  }
  m = kv_warp_max(m);
  const float scale = (m > 0.f) ? m / 448.f : 1.f;
  uint64_t packed = 0;
  uint8_t *bytes = reinterpret_cast<uint8_t *>(&packed);
#pragma unroll
  for (int i = 0; i < KV_WARP_ELEMS; ++i) {
    __hip_fp8_e4m3 q(f[i] / scale);
    bytes[i] = (uint8_t)q.__x;
  }
  *reinterpret_cast<uint64_t *>(dst + (size_t)warp * HD + lane * KV_WARP_ELEMS) = packed;
  if (lane == 0) sc[warp] = scale;
}

// E4M3 payload + per-row scale -> bf16 rows.
__global__ void snv_kv_dequant_c(const uint8_t *__restrict__ src, const float *__restrict__ sc,
                                 uint16_t *__restrict__ dst, int nrows) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= nrows) return;
  const float scale = sc[warp];
  const uint64_t packed =
      *reinterpret_cast<const uint64_t *>(src + (size_t)warp * HD + lane * KV_WARP_ELEMS);
  __hip_bfloat16 *row = reinterpret_cast<__hip_bfloat16 *>(dst) + (size_t)warp * HD;
  const uint8_t *bytes = reinterpret_cast<const uint8_t *>(&packed);
#pragma unroll
  for (int i = 0; i < KV_WARP_ELEMS; ++i)
    row[lane * KV_WARP_ELEMS + i] = __float2bfloat16(fp8f(bytes[i]) * scale);
}

}  // namespace snv
