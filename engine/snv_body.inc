// ============================================================================
// soniva-infer M1 — chunked prefill body. Inserted inside soniva_setup() by
// src/make_libsoniva.py, replacing the engine's prefill + generation loop.
//
// v0.2: one graph-captured VRAM working set + per-session state in pinned host
// RAM.  A session is offloaded to host on bind-out and restored on bind-in; the
// variable part is copied at `0..pos` only, so a swap costs ~13 KiB/token/rank
// instead of the whole ctx window.
// ============================================================================

  // ---------------------------------------------------------------- chunk state
  struct ChunkBuf {
    __hip_bfloat16 *hidden, *xn, *gate, *block, *attn_out, *moe_bf, *sample;
    __hip_bfloat16 *prev_block, *down, *lora, *inj, *prev_inj;
    __hip_bfloat16 *qg, *qk, *vv, *attn_bf, *la_new, *la_z, *la_a, *la_b, *la_o_bf;
    float *la_o, *attn_f32;
    __hip_bfloat16 *ple_emb, *ple_key, *ple_value, *ple_kn, *ple_qn, *ple_gated, *ple_norm;
    uint8_t *ple_fp8;
    __hip_bfloat16 *sh_gu, *sh_h, *sh_down;
    float *router_logits, *moe_y, *g_dot;
    __hip_bfloat16 *moe_h;
    int *lids, *lk, *ids; float *lrw;
    int *cnt, *num, *off, *items;
    float *part;
    // baseline score buffers (sized for short prompts); *_cur point at either
    // these or a transient allocation for a long prompt, freed after the prefill.
    float *S; __hip_bfloat16 *P; int slen;
    float *S_cur; __hip_bfloat16 *P_cur; int slen_cur;
    float *ar_in; float4 *ar_recv; int *ar_flag, *ar_ctr;
    float4 **d_peer_recv; int **d_peer_flag;
    float *gemm_f32;      // f32 output of a dense GEMM (la_out / fa_o)
  };
  std::vector<ChunkBuf> cb(TP);
  constexpr int CPMAX = SNV_CMAX;
  const size_t PART_BYTES = (size_t)16 << 20;   // 16 MB split-K partial buffer

  auto chunk_alloc = [&]() {
    for (int d = 0; d < TP; ++d) {
      HIP_CHECK(hipSetDevice(d));
      ChunkBuf &b = cb[d];
      auto A = [](size_t n) { return (__hip_bfloat16 *)dev_alloc(n); };
      b.hidden = A((size_t)CPMAX * HCH * 2);
      b.xn = A((size_t)CPMAX * HCH * 2);
      b.gate = A((size_t)CPMAX * HCH * 2);
      b.block = A((size_t)CPMAX * HID * 2);
      b.attn_out = A((size_t)CPMAX * HID * 2);
      b.moe_bf = A((size_t)CPMAX * HID * 2);
      b.sample = A((size_t)CPMAX * HID * 2);
      b.prev_block = A((size_t)CPMAX * HID * 2);
      b.down = A((size_t)CPMAX * 320 * 2);
      b.lora = A((size_t)CPMAX * 320 * 2);
      b.inj = A((size_t)CPMAX * 4 * 2);
      b.prev_inj = A((size_t)CPMAX * 4 * 2);
      b.qg = A((size_t)CPMAX * FA_K * 2);
      b.qk = A((size_t)CPMAX * NKV_L * HD * 2);
      b.vv = A((size_t)CPMAX * NKV_L * HD * 2);
      b.attn_bf = A((size_t)CPMAX * HDK * 2);
      b.la_new = A((size_t)CPMAX * LA_K * 2);
      b.la_z = A((size_t)CPMAX * NV_L * DV * 2);
      b.la_a = A((size_t)CPMAX * NV_L * 2);
      b.la_b = A((size_t)CPMAX * NV_L * 2);
      b.la_o_bf = A((size_t)CPMAX * NV_L * DV * 2);
      b.la_o = (float *)dev_alloc((size_t)CPMAX * NV_L * DV * 4);
      b.attn_f32 = (float *)dev_alloc((size_t)CPMAX * HID * 4);
      b.ple_emb = A((size_t)CPMAX * HID * 2);
      b.ple_key = A((size_t)CPMAX * HCH * 2);
      b.ple_value = A((size_t)CPMAX * HID * 2);
      b.ple_kn = A((size_t)CPMAX * HCH * 2);
      b.ple_qn = A((size_t)CPMAX * HCH * 2);
      b.ple_gated = A((size_t)CPMAX * HCH * 2);
      b.ple_norm = A((size_t)CPMAX * HCH * 2);
      b.ple_fp8 = (uint8_t *)dev_alloc((size_t)CPMAX * PLE_HEADS * PLE_DIM);
      b.sh_gu = A((size_t)CPMAX * NGU * 2);
      b.sh_h = A((size_t)CPMAX * MI * 2);
      b.sh_down = A((size_t)CPMAX * HID * 2);
      b.router_logits = (float *)dev_alloc((size_t)CPMAX * NEXP * 4);
      b.moe_y = (float *)dev_alloc((size_t)CPMAX * HID * 4);
      b.g_dot = (float *)dev_alloc((size_t)CPMAX * 4 * 4);
      b.moe_h = A((size_t)CPMAX * TOPK * MI * 2);
      b.lids = (int *)dev_alloc((size_t)CPMAX * TOPK * 4);
      b.lk = (int *)dev_alloc((size_t)CPMAX * 4);
      b.lrw = (float *)dev_alloc((size_t)CPMAX * TOPK * 4);
      b.ids = (int *)dev_alloc((size_t)CPMAX * 4);
      b.cnt = (int *)dev_alloc(129 * 4);
      b.num = (int *)dev_alloc(128 * 4);
      b.off = (int *)dev_alloc(129 * 4);
      b.items = (int *)dev_alloc((size_t)CPMAX * TOPK * 4);
      b.part = (float *)dev_alloc(PART_BYTES);
      b.gemm_f32 = (float *)dev_alloc((size_t)CPMAX * HID * 4);
      b.S = nullptr; b.P = nullptr; b.slen = 0;
      b.S_cur = nullptr; b.P_cur = nullptr; b.slen_cur = 0;
      // chunk AllReduce: double-buffered recv [2][TP][nvec] float4
      const size_t nvec = (size_t)CPMAX * HID / 4;
      b.ar_in = (float *)dev_alloc(nvec * 16);
      b.ar_recv = (float4 *)dev_alloc(2 * TP * nvec * 16);
      b.ar_flag = (int *)dev_alloc(TP * 4);
      b.ar_ctr = (int *)dev_alloc(2 * 4);
      HIP_CHECK(hipMemset(b.ar_ctr, 0, 2 * 4));
      HIP_CHECK(hipMemset(b.ar_in, 0, nvec * 16));
      HIP_CHECK(hipMemset(b.ar_recv, 0, 2 * TP * nvec * 16));
      HIP_CHECK(hipMemset(b.ar_flag, 0, TP * 4));
      HIP_CHECK(hipMemset(b.ar_ctr, 0, 2 * 4));
      HIP_CHECK(hipMalloc(&b.d_peer_recv, TP * sizeof(float4 *)));
      HIP_CHECK(hipMalloc(&b.d_peer_flag, TP * sizeof(int *)));
    }
    float4 *hr[TP]; int *hf[TP];
    for (int d = 0; d < TP; ++d) { hr[d] = cb[d].ar_recv; hf[d] = cb[d].ar_flag; }
    for (int d = 0; d < TP; ++d) {
      HIP_CHECK(hipSetDevice(d));
      HIP_CHECK(hipMemcpy(cb[d].d_peer_recv, hr, TP * sizeof(float4 *), hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(cb[d].d_peer_flag, hf, TP * sizeof(int *), hipMemcpyHostToDevice));
    }
    HIP_CHECK(hipSetDevice(0));
  };
  g_snvdbg = getenv("SNVDBG") != nullptr;
  if (const char *dd2 = getenv("SNVDMP")) g_snvdmp = dd2;
  g_snvtime = getenv("SNVTIME") != nullptr;
  g_prefill_opt = !(getenv("SONIVA_PREFILL_OPT") && !strcmp(getenv("SONIVA_PREFILL_OPT"), "0"));
  g_flash_prefill = !(getenv("SONIVA_FLASH_PREFILL") && !strcmp(getenv("SONIVA_FLASH_PREFILL"), "0"));
  // Backlog #7: parallel host top-k for the sampled path (4 vocab shards on the
  // persistent host pool).  SONIVA_HOST_PARALLEL=0 restores the serial scan.
  g_host_parallel = !(getenv("SONIVA_HOST_PARALLEL") && !strcmp(getenv("SONIVA_HOST_PARALLEL"), "0"));
  chunk_alloc();

  // Score/P buffer: one static allocation sized for the common prompt range
  // (SONIVA_SCORE_CACHE_TOKENS, default 16384 = 151 MB/rank). v0.1 grew this to
  // the prompt length and kept it until restart (2.21 GiB/card after a 258K
  // prefill). v0.2 caps the resident size: prompts above the cap get a transient
  // allocation that is freed at the end of the prefill, so VRAM returns to a
  // bounded baseline. The cap is what makes a cached turn at 16K cost no
  // allocation at all (measured: a transient alloc+free of 85 MB/rank added
  // ~200 ms to a 23-token delta prefill).
  int SCORE_TOK = 16384;
  if (const char *e = getenv("SONIVA_SCORE_CACHE_TOKENS")) SCORE_TOK = atoi(e);
  SCORE_TOK = std::max(8192, std::min(ctx, SCORE_TOK));
  if (g_flash_prefill) {
    // Backlog #3: fused prefill attention keeps S and P on-chip (LDS +
    // registers), so neither the resident 151 MB/rank S/P buffer nor the
    // transient 2.2 GiB/rank one at 256K is allocated.  SONIVA_FLASH_PREFILL=0
    // restores the legacy path and its buffers.
    for (int d = 0; d < TP; ++d) {
      cb[d].S = nullptr; cb[d].P = nullptr; cb[d].slen = 0;
      cb[d].S_cur = nullptr; cb[d].P_cur = nullptr; cb[d].slen_cur = 0;
    }
    fprintf(stderr, "score buffers: none (fused prefill attention; 0 B/rank)\n");
  } else {
    for (int d = 0; d < TP; ++d) {
      HIP_CHECK(hipSetDevice(d));
      cb[d].S = (float *)dev_alloc((size_t)NQ_L * CPMAX * SCORE_TOK * 4);
      cb[d].P = (__hip_bfloat16 *)dev_alloc((size_t)NQ_L * CPMAX * SCORE_TOK * 2);
      cb[d].slen = SCORE_TOK;
      cb[d].S_cur = cb[d].S; cb[d].P_cur = cb[d].P; cb[d].slen_cur = SCORE_TOK;
    }
    HIP_CHECK(hipSetDevice(0));
    fprintf(stderr, "score buffers: %d tokens/rank (%.0f MB/rank); above that, transient\n",
            SCORE_TOK, (double)SCORE_TOK * NQ_L * CPMAX * 6.0 / 1e6);
  }

  // split-K choice: fill the 64 CU on small-N shapes, 1 otherwise
  auto pick_sk = [](int Np, int K) {
    int sk = 1;
    while ((Np / 16) * sk < 64 && sk < 8 && (K % (64 * sk)) == 0) ++sk;
    return sk;
  };

  // dense fp8 GEMM over the chunk, optional f32 output
  auto gemm_fp8 = [&](int d, const Q8 &q, int N, int K, const __hip_bfloat16 *X,
                      __hip_bfloat16 *Y, float *Yf) {
    ChunkBuf &b = cb[d];
    const hipStream_t st = g_ar[d].stream;
    const int Np = (N + 15) & ~15;
    const int sk = pick_sk(Np, K);
    const int blocks = (Np / 16) * sk;
    const size_t lds = (size_t)(16 * SNV_LDA + CPMAX * SNV_LDB) * 2;
    snv::snv_gemm_c<16, true><<<blocks, 512, lds, st>>>((const void *)q.w, q.s, N, K, X, chunk_C, CPMAX, b.part, sk);
    if (Yf)
      snv::snv_gemm_reduce_c<true><<<(N * chunk_C + 255) / 256, 256, 0, st>>>(b.part, q.s, N, chunk_C, CPMAX, sk, nullptr, Yf);
    else
      snv::snv_gemm_reduce_c<false><<<(N * chunk_C + 255) / 256, 256, 0, st>>>(b.part, q.s, N, chunk_C, CPMAX, sk, Y, nullptr);
  };
  auto gemm_bf16 = [&](int d, const __hip_bfloat16 *W, int N, int K, const __hip_bfloat16 *X,
                       __hip_bfloat16 *Y, float *Yf) {
    ChunkBuf &b = cb[d];
    const hipStream_t st = g_ar[d].stream;
    const int Np = (N + 15) & ~15;
    const int sk = pick_sk(Np, K);
    const int blocks = (Np / 16) * sk;
    const size_t lds = (size_t)(16 * SNV_LDA + CPMAX * SNV_LDB) * 2;
    snv::snv_gemm_c<16, false><<<blocks, 512, lds, st>>>((const void *)W, nullptr, N, K, X, chunk_C, CPMAX, b.part, sk);
    if (Yf)
      snv::snv_gemm_reduce_c<true><<<(N * chunk_C + 255) / 256, 256, 0, st>>>(b.part, nullptr, N, chunk_C, CPMAX, sk, nullptr, Yf);
    else
      snv::snv_gemm_reduce_c<false><<<(N * chunk_C + 255) / 256, 256, 0, st>>>(b.part, nullptr, N, chunk_C, CPMAX, sk, Y, nullptr);
  };
  // chunk AllReduce of an f32 [C][HID] tensor -> bf16 (Stage 2: the self D2D
  // copy is dropped — the sum kernel reads the local partial straight from `in`
  // — and the three peer copies stay on the compute stream. NOTE: issuing the
  // peer copies on per-destination streams with reused events was measured in
  // the engine at 4K (lab/experiments/2026-12-18-soniva-infer-sprint-b): copies
  // 0.57->0.41 ms but flag+sum 0.05->0.67 ms, net 0.62->1.08 ms/AR, so the
  // single-stream ordering is kept.)
  auto ar_chunk = [&](int d, const float *in, __hip_bfloat16 *out, int epoch) {
    ChunkBuf &b = cb[d];
    const int nvec = chunk_C * HID / 4;
    const int q = epoch & 1;
    const size_t stride = (size_t)TP * nvec;
    const hipStream_t st = g_ar[d].stream;
    HIP_CHECK(hipSetDevice(d));
    const bool arprof = g_snvtime && d == 0;
    hipEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    if (arprof) {
      HIP_CHECK(hipEventCreate(&e0));
      HIP_CHECK(hipEventCreate(&e1));
      HIP_CHECK(hipEventCreate(&e2));
      HIP_CHECK(hipEventRecord(e0, st));
    }
    const size_t cbytes = (size_t)nvec * 16;
    for (int p = 0; p < TP; ++p) {
      if (p == d) continue;
      float4 *dst = cb[p].ar_recv + (size_t)q * stride + (size_t)d * nvec;
      HIP_CHECK(hipMemcpyPeerAsync(dst, p, in, d, cbytes, st));
    }
    if (arprof) HIP_CHECK(hipEventRecord(e1, st));
    snv::snv_ar_flag<<<1, 32, 0, st>>>(b.d_peer_flag, d, epoch);
    snv::snv_ar_sum<<<64, 256, 0, st>>>(out, reinterpret_cast<const float4 *>(in),
                                        b.d_peer_recv, b.d_peer_flag, nvec, d, q, epoch, b.ar_ctr);
    if (arprof) {
      HIP_CHECK(hipEventRecord(e2, st));
      HIP_CHECK(hipEventSynchronize(e2));
      float cp = 0.f, fs = 0.f;
      HIP_CHECK(hipEventElapsedTime(&cp, e0, e1));
      HIP_CHECK(hipEventElapsedTime(&fs, e1, e2));
      fprintf(stderr, "ARPROF epoch=%d nvec=%d copies=%.3f ms flag+sum=%.3f ms\n", epoch, nvec, cp, fs);
      HIP_CHECK(hipEventDestroy(e0));
      HIP_CHECK(hipEventDestroy(e1));
      HIP_CHECK(hipEventDestroy(e2));
    }
  };

  // per-rank enqueue of one chunk layer
  auto enqueue_chunk_layer = [&](int d, int l, int base, int epoch0) {
    HIP_CHECK(hipSetDevice(d));
    ChunkBuf &b = cb[d];
    Layer &lw = layers[d][l];
    const hipStream_t st = g_ar[d].stream;
    const int C = chunk_C;
    if (d == 0) g_tlast = now_ms();
    auto DBG = [&](const char *tag) {
      if (g_snvdbg) { HIP_CHECK(hipStreamSynchronize(st)); fprintf(stderr, "  d%d l%d %s\n", d, l, tag); }
    };
    auto DUMPH = [&](const char *tag, const __hip_bfloat16 *p, int n) {
      if (g_snvdmp.empty() || d != 0) return;
      std::vector<__hip_bfloat16> h((size_t)n);
      HIP_CHECK(hipStreamSynchronize(st));
      HIP_CHECK(hipMemcpy(h.data(), p, (size_t)n * 2, hipMemcpyDeviceToHost));
      char path[512];
      snprintf(path, sizeof(path), "%s/%s.bin", g_snvdmp.c_str(), tag);
      FILE *f = fopen(path, "wb");
      if (f) { fwrite(h.data(), 2, (size_t)n, f); fclose(f); }
    };
    auto T = [&](const char *tag) {
      if (!g_snvtime || d != 0) return;
      HIP_CHECK(hipStreamSynchronize(st));
      const double t = now_ms();
      g_tprof[tag] += t - g_tlast;
      g_tlast = t;
    };
    auto DUMPF = [&](const char *tag, const void *p, size_t bytes) {
      if (g_snvdmp.empty() || d != 0) return;
      std::vector<char> h(bytes);
      HIP_CHECK(hipStreamSynchronize(st));
      HIP_CHECK(hipMemcpy(h.data(), p, bytes, hipMemcpyDeviceToHost));
      char path[512];
      snprintf(path, sizeof(path), "%s/%s.bin", g_snvdmp.c_str(), tag);
      FILE *f = fopen(path, "wb");
      if (f) { fwrite(h.data(), 1, bytes, f); fclose(f); }
    };
    T("mix_attn_in");
    // attention hyper-connection mix
    if (l == 1) {
      snv::snv_hc_combine_c<<<dim3(HCH / 128, C), 128, 0, st>>>(b.hidden, b.prev_block, b.prev_inj, b.hidden, C);
      snv::snv_ple_dequant_c<<<(C * PLE_HEADS * PLE_DIM + 255) / 256, 256, 0, st>>>(b.ple_fp8, b.ple_emb, C);
      gemm_fp8(d, q_ple_key[d], HCH, HID, b.ple_emb, b.ple_key, nullptr);
      gemm_fp8(d, q_ple_value[d], HID, HID, b.ple_emb, b.ple_value, nullptr);
      snv::snv_rmsnorm2_c<<<dim3(2 * HC, 1, C), 128, 0, st>>>(b.ple_key, ple_nk[d], b.ple_kn,
                                                             b.hidden, ple_nq[d], b.ple_qn, C, HC, HID);
      snv::snv_ple_gate_c<<<dim3(HC, C), 32, 0, st>>>(b.ple_kn, b.ple_qn, b.ple_value, b.g_dot, b.ple_gated, C);
      snv::snv_rmsnorm_c<<<dim3(HC, C), 128, 0, st>>>(b.ple_gated, ple_nc[d], b.ple_norm, C, HC, HID);
      k_ple_ring_conv_ring<<<80, 128, 0, st>>>(scr[d].ple_buf, b.ple_norm, ple_conv[d], b.ple_norm,
                                               b.ple_gated, b.hidden, HCH, NO_PLE ? 0 : 1, d_pos[d], C, 14);
      snv::snv_rmsnorm_c<<<dim3(HC, C), 128, 0, st>>>(b.hidden, lw.a_norm, b.xn, C, HC, HID);
    } else {
      snv::snv_hc_combine_norm_c<<<dim3(HC, C), 128, 0, st>>>(b.hidden, b.prev_block, b.prev_inj, b.hidden,
                                                              lw.a_norm, b.xn, C);
    }
    T("a_down");
    gemm_fp8(d, lw.q_a_down, 320, HCH, b.xn, b.down, nullptr);
    gemm_bf16(d, lw.a_inj, 4, HCH, b.xn, b.inj, nullptr);
    snv::snv_silu_c<<<(C * 320 + 255) / 256, 256, 0, st>>>(b.down, b.lora, C * 320);
    T("a_up");
    gemm_fp8(d, lw.q_a_up, HCH, 320, b.lora, b.gate, nullptr);
    snv::snv_hc_gate_mix_c<<<dim3(HID / 128, C), 128, 0, st>>>(b.xn, b.gate, b.block, C);
    DBG("hc_mix_attn");
    DUMPH((std::string("row0_L") + std::to_string(l) + "_block").c_str(), b.block, HID);
    // attention
    T("pre_attn");
    if (lw.linear) {
      gemm_fp8(d, lw.q_la_qkv, LA_K, HID, b.block, b.la_new, nullptr);
      gemm_fp8(d, lw.q_la_z, NV_L * DV, HID, b.block, b.la_z, nullptr);
      gemm_fp8(d, lw.q_la_a, NV_L, HID, b.block, b.la_a, nullptr);
      gemm_fp8(d, lw.q_la_b, NV_L, HID, b.block, b.la_b, nullptr);
      snv::snv_lin_attn_ring_c<8, 2><<<dim3(4, NV_L, 1), 256, 0, st>>>(
          lw.la_state, lw.la_xr, b.la_new, lw.la_conv,
          (const uint16_t *)b.la_z, (const uint16_t *)b.la_a, (const uint16_t *)b.la_b,
          lw.la_Alog, lw.la_dtb, b.la_o, base, C, 8, 5, 4);
      snv::snv_gated_rmsnorm_c<<<dim3(NV_L, C), 32, 0, st>>>(b.la_o, lw.la_norm, b.la_z, b.la_o_bf, C, NV_L, DV);
      gemm_fp8(d, lw.q_la_out, HID, HDK, b.la_o_bf, nullptr, b.attn_f32);
    DBG("gdn+la_out");
    } else {
      gemm_fp8(d, lw.q_fa_q, FA_K, HID, b.block, b.qg, nullptr);
      gemm_fp8(d, lw.q_fa_k, NKV_L * HD, HID, b.block, b.qk, nullptr);
      gemm_fp8(d, lw.q_fa_v, NKV_L * HD, HID, b.block, b.vv, nullptr);
      snv::snv_head_norm2_c<<<dim3(NQ_L + NKV_L, 1, C), 32, 0, st>>>(b.qg, lw.fa_qn, b.qk, lw.fa_kn, C, NQ_L);
      snv::snv_rope2_kv_c<<<dim3(3, 1, C), 128, 0, st>>>(b.qg, b.qk, kv_k[d][l], kv_v[d][l], b.vv, C, base, ctx);
      const int kvlen = base + C;
      if (g_flash_prefill) {
        // Backlog #3: fused causal attention over K/V tiles (S/P stay on-chip).
        snv::snv_attn_flash_c<<<dim3((C + 15) / 16, NQ_L), 128, 0, st>>>(
            b.qg, kv_k[d][l], kv_v[d][l], b.attn_bf, C, base, kvlen);
      } else {
        const int ntiles = (C + 63) / 64;
        snv::snv_attn_scores_c<<<dim3(ntiles, NQ_L), 128, 0, st>>>(b.qg, kv_k[d][l], b.S_cur, C, kvlen, b.slen_cur, 0);
        snv::snv_attn_softmax_c<<<dim3(1, NQ_L, C), 256, 0, st>>>(b.S_cur, b.P_cur, C, b.slen_cur, base, kvlen);
        snv::snv_attn_pv_c<<<dim3(ntiles, NQ_L, 4), 512, 0, st>>>(b.P_cur, kv_v[d][l], b.qg, b.attn_bf, C, b.slen_cur, kvlen, 0);
      }
      gemm_fp8(d, lw.q_fa_o, HID, HDK, b.attn_bf, nullptr, b.attn_f32);
    DBG("attn");
    }
    T("attn");
    ar_chunk(d, b.attn_f32, b.attn_out, epoch0);
    DBG("ar_attn");
    DUMPH((std::string("row0_L") + std::to_string(l) + "_attn").c_str(), b.attn_out, HID);
    // mlp hyper-connection mix
    T("mlp_mix");
    snv::snv_hc_combine_norm_c<<<dim3(HC, C), 128, 0, st>>>(b.hidden, b.attn_out, b.inj, b.hidden,
                                                            lw.m_norm, b.xn, C);
    gemm_fp8(d, lw.q_m_down, 320, HCH, b.xn, b.down, nullptr);
    gemm_bf16(d, lw.m_inj, 4, HCH, b.xn, b.inj, nullptr);
    HIP_CHECK(hipMemcpyAsync(b.prev_inj, b.inj, (size_t)C * 4 * 2, hipMemcpyDeviceToDevice, st));
    snv::snv_silu_c<<<(C * 320 + 255) / 256, 256, 0, st>>>(b.down, b.lora, C * 320);
    gemm_fp8(d, lw.q_m_up, HCH, 320, b.lora, b.gate, nullptr);
    snv::snv_hc_gate_mix_c<<<dim3(HID / 128, C), 128, 0, st>>>(b.xn, b.gate, b.block, C);
    // router + MoE
    DBG("hc_mix_mlp");
    DUMPH((std::string("row0_L") + std::to_string(l) + "_mlpblock").c_str(), b.block, HID);
    T("m_up");
    gemm_bf16(d, lw.router, NEXP, HID, b.block, nullptr, b.router_logits);
    DBG("router");
    DUMPF((std::string("row0_L") + std::to_string(l) + "_router").c_str(), b.router_logits, (size_t)C * NEXP * 4);
    T("router");
    snv::snv_shared_gate_c<<<C, 128, 0, st>>>(lw.sh_gate, b.block, b.g_dot, C);
    HIP_CHECK(hipMemsetAsync(b.moe_y, 0, (size_t)C * HID * 4, st));
    snv::snv_router_topk_c<<<C, 32, 0, st>>>(b.router_logits, b.lids, b.lrw, b.lk, d, C);
    T("topk_bucket");
    snv::snv_moe_bucket<<<1, 256, 0, st>>>(b.lids, C, b.cnt, b.num, b.off, b.items);
    T("gate_up");
    if (g_prefill_opt) {
      snv::snv_gate_up_wmma<<<dim3(128, MI / 64, 4), 128, 0, st>>>(
          lw.exp_gu, lw.exp_gu_sc, b.block, b.moe_h, b.off, b.num, b.items, b.lrw, C);
      snv::snv_down_wmma<<<dim3(128, HID / 64, 4), 128, 0, st>>>(
          lw.exp_down, lw.exp_down_sc, b.moe_h, b.moe_y, b.off, b.num, b.items, b.lrw);
    } else {
      snv::snv_gate_up_m<<<128, 256, 0, st>>>(lw.exp_gu, lw.exp_gu_sc, b.block, b.moe_h, b.off, b.num, b.items, b.lrw, C);
      snv::snv_down_m<<<128, 256, 0, st>>>(lw.exp_down, lw.exp_down_sc, b.moe_h, b.moe_y, b.off, b.num, b.items, b.lrw);
    }
    T("down");
    ar_chunk(d, b.moe_y, b.moe_bf, epoch0 + 1);
    DUMPF((std::string("row0_L") + std::to_string(l) + "_lids").c_str(), b.lids, (size_t)C * TOPK * 4);
    DUMPF((std::string("row0_L") + std::to_string(l) + "_lrw").c_str(), b.lrw, (size_t)C * TOPK * 4);
    DUMPF((std::string("row0_L") + std::to_string(l) + "_lk").c_str(), b.lk, (size_t)C * 4);
    DUMPF((std::string("row0_L") + std::to_string(l) + "_moeY").c_str(), b.moe_y, (size_t)C * HID * 4);
    DUMPF((std::string("row0_L") + std::to_string(l) + "_moeh").c_str(), b.moe_h, (size_t)C * TOPK * MI * 2);
    DUMPF((std::string("row0_L") + std::to_string(l) + "_cnt").c_str(), b.num, 128 * 4);
    DUMPF((std::string("row0_L") + std::to_string(l) + "_off").c_str(), b.off, 129 * 4);
    DUMPF((std::string("row0_L") + std::to_string(l) + "_items").c_str(), b.items, (size_t)C * TOPK * 4);
    DUMPF((std::string("row0_L") + std::to_string(l) + "_moeY").c_str(), b.moe_y, (size_t)C * HID * 4);
    DBG("ar_moe");
    DUMPH((std::string("row0_L") + std::to_string(l) + "_moe").c_str(), b.moe_bf, HID);
    // shared expert
    T("ar_moe");
    gemm_fp8(d, lw.q_sh_gu, NGU, HID, b.block, b.sh_gu, nullptr);
    snv::snv_shared_glu_c<<<(C * MI + 255) / 256, 256, 0, st>>>(b.sh_gu, b.sh_h, C);
    gemm_fp8(d, lw.q_sh_down, HID, MI, b.sh_h, b.sh_down, nullptr);
    T("shared");
    snv::snv_shared_epi_c<<<(C * HID + 255) / 256, 256, 0, st>>>(b.g_dot, b.sh_down, b.moe_bf, b.prev_block, C);
    if (g_snvdbg) { HIP_CHECK(hipStreamSynchronize(st)); fprintf(stderr, "chunk d%d l%d ok\n", d, l); }
    DUMPH((std::string("row0_L") + std::to_string(l) + "_hidden").c_str(), b.hidden, HCH);
  };

  // ---------------------------------------------------------------- API lambdas
  auto reset_fn = [&]() {
    for (int d = 0; d < TP; ++d) {
      HIP_CHECK(hipSetDevice(d));
      for (int l = 0; l < NLAYERS; ++l) {
        // la_state / la_xr are allocated only on linear-attention layers; the
        // 12 full-attention layers leave them null, so hipMemset(NULL) here
        // returns hipErrorInvalidValue and kills the serving thread.
        if (!layers[d][l].linear) continue;
        HIP_CHECK(hipMemset(layers[d][l].la_state, 0, (size_t)5 * NV_L * DV * DK * 4));
        HIP_CHECK(hipMemset(layers[d][l].la_xr, 0, (size_t)8 * LA_K * 2));
      }
      HIP_CHECK(hipMemset(scr[d].ple_buf, 0, (size_t)14 * HCH * 2));
      // M3: the M=4 verify pass keeps its own PLE conv ring (vple_ring); clear it so
      // no stale conv history survives into the next request. It is re-seeded from
      // ple_buf after every prefill (see the prefill branch).
      HIP_CHECK(hipMemset(scr[d].vple_ring, 0, (size_t)14 * HCH * 2));
      if (mtp_kv_k[d]) HIP_CHECK(hipMemset(mtp_kv_k[d], 0, (size_t)NKV_L * ctx * HD * 2));
      if (mtp_kv_v[d]) HIP_CHECK(hipMemset(mtp_kv_v[d], 0, (size_t)NKV_L * ctx * HD * 2));
      HIP_CHECK(hipStreamSynchronize(g_ar[d].stream));
    }
    HIP_CHECK(hipSetDevice(0));
    g_pos = 0; g_pending_tok = 0; g_hist.clear(); hist.clear();
    g_spec_armed = false;
    // The graph-captured per-round scalars (d_tok_mtp/d_pos_mtp/d_kvlen_mtp and
    // d_vtok/d_vpos/d_vkv) are rewritten before every graph launch, so no reset is
    // needed here. The AllReduce epoch counters and peer flags grow monotonically by
    // design and are never reset.
  };

  // ------------------------------------------------------ resumable prefill runs
  // v0.2b: each session's prefill is a resumable run, so a long prompt can be
  // suspended while another session's run advances or another session decodes.
  // A short request therefore gets its first token without waiting for a 91K
  // prefill to finish.  All runs share one score buffer sized to the largest
  // prompt among them (the S/P content is per-chunk scratch; only the stride has
  // to persist), so a suspended run costs no VRAM beyond its own KV.
  struct PrefillRun {
    std::vector<int32_t> ids;
    std::vector<uint8_t> hple;
    int n = 0, base = 0, last = 0, slen = 0;
  };
  std::map<int, PrefillRun> g_runs;
  int g_score_slen = g_flash_prefill ? 0 : SCORE_TOK;
  float *g_S_tmp[TP] = {nullptr, nullptr, nullptr, nullptr};
  __hip_bfloat16 *g_P_tmp[TP] = {nullptr, nullptr, nullptr, nullptr};

  // S/P buffer guard (Sprint A): every chunk writes the one shared score buffer
  // (cb[d].S_cur/P_cur, stride cb[d].slen_cur).  The engine thread serialises
  // ABI calls, but the guard makes overlapping prefill paths (a resumed run vs a
  // second run vs the blocking prefill_chunk) impossible by construction: only
  // one chunk may be in flight, and a run whose required stride exceeds the
  // live stride is refused instead of silently writing past its row layout.
  struct ScoreBusyGuard {
    bool ok;
    ScoreBusyGuard() : ok(!g_score_busy.exchange(true, std::memory_order_acq_rel)) {}
    ~ScoreBusyGuard() { if (ok) g_score_busy.store(false, std::memory_order_release); }
  };

  // Cross-rank AllReduce failure surfacing (Sprint A).  AR_SPIN_LIMIT expiry
  // used to be silent: the kernel broke out of the spin and the request kept
  // going with a partially reduced buffer (and on a wedged rank, the node was
  // left holding a stuck kernel).  The kernels now increment g_ar_fail on
  // expiry; the host reads it after each prefill chunk and after any abnormally
  // slow decode round, aborts the single request with SONIVA_E_AR_TIMEOUT and
  // resets its sequence state.
  auto ar_fail_total = [&]() -> int {
    int total = 0;
    for (int d = 0; d < TP; ++d) {
      HIP_CHECK(hipSetDevice(d));
      int v = 0;
      HIP_CHECK(hipMemcpyFromSymbol(&v, g_ar_fail, sizeof(int)));
      total += v;
    }
    HIP_CHECK(hipSetDevice(0));
    return total;
  };
  auto ar_fail_clear = [&]() {
    const int zero = 0;
    for (int d = 0; d < TP; ++d) {
      HIP_CHECK(hipSetDevice(d));
      HIP_CHECK(hipMemcpyToSymbol(g_ar_fail, &zero, sizeof(int)));
    }
    HIP_CHECK(hipSetDevice(0));
  };
  const double AR_FAIL_SLOW_STEP_MS = 50.0;   // a normal round is 10-18 ms; an AR spin expiry adds ~0.5-0.8 s

  auto score_ensure = [&](int slen) {
    if (g_flash_prefill) return;   // fused attention needs no S/P scratch
    if (slen <= g_score_slen) return;
    for (int d = 0; d < TP; ++d) {
      HIP_CHECK(hipSetDevice(d));
      if (g_S_tmp[d]) {
        HIP_CHECK(hipStreamSynchronize(g_ar[d].stream));
        HIP_CHECK(hipFree(g_S_tmp[d]));
        HIP_CHECK(hipFree(g_P_tmp[d]));
      }
      g_S_tmp[d] = (float *)dev_alloc((size_t)NQ_L * CPMAX * slen * 4);
      g_P_tmp[d] = (__hip_bfloat16 *)dev_alloc((size_t)NQ_L * CPMAX * slen * 2);
      cb[d].S_cur = g_S_tmp[d]; cb[d].P_cur = g_P_tmp[d]; cb[d].slen_cur = slen;
    }
    HIP_CHECK(hipSetDevice(0));
    g_score_slen = slen;
  };

  auto score_release = [&]() {
    if (g_flash_prefill) return;   // fused attention needs no S/P scratch
    if (!g_runs.empty()) return;   // a suspended run still owns the transient buffer
    for (int d = 0; d < TP; ++d) {
      cb[d].S_cur = cb[d].S; cb[d].P_cur = cb[d].P; cb[d].slen_cur = SCORE_TOK;
    }
    if (g_score_slen <= SCORE_TOK) return;
    if (getenv("SONIVA_SCORE_KEEP")) return;
    for (int d = 0; d < TP; ++d) {
      HIP_CHECK(hipSetDevice(d));
      HIP_CHECK(hipStreamSynchronize(g_ar[d].stream));
      HIP_CHECK(hipFree(g_S_tmp[d]));
      HIP_CHECK(hipFree(g_P_tmp[d]));
      g_S_tmp[d] = nullptr; g_P_tmp[d] = nullptr;
    }
    HIP_CHECK(hipSetDevice(0));
    g_score_slen = SCORE_TOK;
  };

  // Start (or restart) session `h`'s run over `ids`, prefilling from `base0`.
  auto prun_begin = [&](int h, const int32_t *ids, int n, int base0) {
    PrefillRun &r = g_runs[h];
    r.ids.assign(ids, ids + n);
    r.n = n; r.base = base0; r.last = 0;
    const int need = std::min(ctx, ((n + SNV_CMAX - 1) / SNV_CMAX) * SNV_CMAX);
    r.slen = g_flash_prefill ? 0 : std::max(need, SCORE_TOK);
    score_ensure(r.slen);
  };

  // Advance session `h`'s run by at most `budget` tokens (one chunk, capped at
  // SNV_CMAX).  The AllReduce epoch is taken from the global counter, so it stays
  // strictly increasing even when runs interleave.
  auto prun_step = [&](int h, int budget) -> int {
    // Consume the cooperative cancel flag at this chunk boundary: the binding
    // raises it immediately before this run's own slice (or cancel_job does for
    // a sole in-flight prefill), so consuming it here keeps concurrent runs from
    // being cancelled by another request's flag and leaves no stale flag behind.
    const bool cancel = g_cancel_req.exchange(false, std::memory_order_acq_rel);
    auto it = g_runs.find(h);
    if (it == g_runs.end()) return SONIVA_E_NO_PREFILL;
    PrefillRun &r = it->second;
    if (cancel) return SONIVA_E_CANCELLED;
    if (r.base >= r.n) return 0;
    ScoreBusyGuard sguard;
    if (!sguard.ok) {
      fprintf(stderr, "snv: overlapping prefill chunk on the shared S/P buffer rejected\n");
      return SONIVA_E_INTERNAL;
    }
    for (int d = 0; d < TP; ++d) {
      if (g_flash_prefill) break;   // no S/P scratch on the fused path
      if (cb[d].slen_cur < r.slen || cb[d].S_cur == nullptr || cb[d].P_cur == nullptr) {
        fprintf(stderr, "snv: S/P stride guard failed (run needs %d, live %d)\n", r.slen, cb[d].slen_cur);
        return SONIVA_E_INTERNAL;
      }
    }
    const int C = std::min(std::min(SNV_CMAX, budget), r.n - r.base);
    const int base = r.base;
    const int epoch = g_snv_epoch + 1;
    chunk_C = C;
    r.hple.resize((size_t)C * PLE_HEADS * PLE_DIM);
    for (int t = 0; t < C; ++t) {
      std::vector<int64_t> pid = ple_ids(base + t);
      for (int hh = 0; hh < PLE_HEADS; ++hh) {
        const int64_t row = pid[hh], shard = row / PLE_ROWS, rowoff = row % PLE_ROWS;
        memcpy(&r.hple[((size_t)t * PLE_HEADS + hh) * PLE_DIM],
               ple + (size_t)shard * PLE_ROWS * PLE_DIM + (size_t)rowoff * PLE_DIM, PLE_DIM);
      }
    }
    int pos_base = base;
    std::thread th[TP];
    for (int d = 0; d < TP; ++d)
      th[d] = std::thread([&, d]() {
        HIP_CHECK(hipSetDevice(d));
        const hipStream_t st = g_ar[d].stream;
        HIP_CHECK(hipMemcpyAsync(cb[d].ids, r.ids.data() + base, C * 4, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(cb[d].ple_fp8, r.hple.data(), (size_t)C * PLE_HEADS * PLE_DIM, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemcpyAsync(d_pos[d], &pos_base, 4, hipMemcpyHostToDevice, st));
        HIP_CHECK(hipMemsetAsync(cb[d].prev_block, 0, (size_t)C * HID * 2, st));
        HIP_CHECK(hipMemsetAsync(cb[d].prev_inj, 0, (size_t)C * 4 * 2, st));
        snv::snv_embed_c<<<dim3(HID / 128, C), 128, 0, st>>>(embed[d], cb[d].ids, cb[d].hidden, C);
        if (!g_snvdmp.empty() && d == 0) { std::vector<__hip_bfloat16> hh(HCH); HIP_CHECK(hipStreamSynchronize(st)); HIP_CHECK(hipMemcpy(hh.data(), cb[d].hidden, HCH * 2, hipMemcpyDeviceToHost)); char pp[512]; snprintf(pp, sizeof(pp), "%s/row0_embed.bin", g_snvdmp.c_str()); FILE *ff = fopen(pp, "wb"); if (ff) { fwrite(hh.data(), 2, HCH, ff); fclose(ff); } }
        for (int l = 0; l < NLAYERS; ++l) enqueue_chunk_layer(d, l, base, epoch + 2 * l);
        // tail on the last row only
        HIP_CHECK(hipMemcpyAsync(scr[d].hidden, cb[d].hidden + (size_t)(C - 1) * HCH, HCH * 2, hipMemcpyDeviceToDevice, st));
        HIP_CHECK(hipMemcpyAsync(scr[d].prev_block, cb[d].prev_block + (size_t)(C - 1) * HID, HID * 2, hipMemcpyDeviceToDevice, st));
        HIP_CHECK(hipMemcpyAsync(scr[d].prev_inj, cb[d].prev_inj + (size_t)(C - 1) * 4, 4 * 2, hipMemcpyDeviceToDevice, st));
        enqueue_tail(d, base + C - 1);
      });
    for (int d = 0; d < TP; ++d) th[d].join();
    for (int d = 0; d < TP; ++d) {
      HIP_CHECK(hipSetDevice(d));
      HIP_CHECK(hipStreamSynchronize(g_ar[d].stream));
    }
    // AR_SPIN_LIMIT fail-fast: a spin expiry in snv_ar_sum (or a peer rank's
    // wait) increments g_ar_fail; the chunk's reduction is then incomplete, so
    // abort the request instead of continuing with a corrupt sum.
    {
      const int arf = ar_fail_total();
      if (arf > 0) {
        ar_fail_clear();
        fprintf(stderr, "AR_FAIL %d: prefill chunk aborted (h=%d base=%d C=%d)\n", arf, h, base, C);
        return SONIVA_E_AR_TIMEOUT;
      }
    }
    // cross-rank argmax of the last position
    HIP_CHECK(hipSetDevice(0));
    int best = 0; float bestv = -INFINITY;
    for (int dd = 0; dd < TP; ++dd) {
      HIP_CHECK(hipSetDevice(dd));
      int id = 0; float v = 0.f;
      HIP_CHECK(hipMemcpy(&id, d_best_id[dd], 4, hipMemcpyDeviceToHost));
      HIP_CHECK(hipMemcpy(&v, d_best_val[dd], 4, hipMemcpyDeviceToHost));
      // snv-v0.2.2: the per-rank argmax is a LOCAL vocab-shard index; the token id
      // is dd * VOCAB_L + id. Tie-break on the global id.
      const int gid = id + dd * VOCAB_L;
      if (v > bestv || (v == bestv && gid < best)) { bestv = v; best = gid; }
    }
    HIP_CHECK(hipSetDevice(0));
    r.base += C;
    g_snv_epoch = epoch + 2 * NLAYERS;   // peer flags stay strictly increasing
    r.last = best;
    return 0;
  };

  auto prun_end = [&](int h) {
    g_runs.erase(h);
    if (g_runs.empty()) score_release();
  };

  // Blocking prefill: begin, run to completion, end.  Returns the pending token.
  auto prefill_chunk = [&](const int32_t *ids, int n, int base0) -> int {
    const int h = g_hot;
    prun_begin(h, ids, n, base0);
    int rc = 0;
    int last = 0;
    for (;;) {
      auto it = g_runs.find(h);
      if (it == g_runs.end() || it->second.base >= it->second.n) break;
      rc = prun_step(h, SNV_CMAX);
      if (rc != 0) break;
      last = it->second.last;
    }
    if (rc == SONIVA_E_CANCELLED) g_rc = rc;
    else if (rc != 0) g_rc = rc;
    prun_end(h);
    if (g_snvtime) {
      int arfail = 0;
      HIP_CHECK(hipSetDevice(0));
      HIP_CHECK(hipMemcpyFromSymbol(&arfail, g_ar_fail, sizeof(int)));
      fprintf(stderr, "ARFAIL %d\n", arfail);
      for (auto &kv : g_tprof) fprintf(stderr, "PROF %-14s %9.1f ms\n", kv.first.c_str(), kv.second);
    }
    return last;
  };

  // -------------------------------------------------------- v0.2b FP8 KV pool
  // Per-session state lives in VRAM, not pinned host RAM.
  //
  //   * KV (12 full-attn layers x K,V, plus the MTP drafter's K,V = 26 tensors)
  //     is stored as E4M3 with one fp32 scale per (token, tensor) row, in a
  //     lazily grown per-session device region.  The decode path is the locked
  //     engine's bf16 attention (`attn_splitk` reads uint16 pairs and the GV/GC
  //     graphs bake its pointers), so the pool is a *storage* format: bind-out
  //     quantises the working set into the session region and bind-in
  //     dequantises it back.  Both are D2D kernels, so a swap no longer crosses
  //     PCIe — that is what makes interleaving 3-4 sessions cheap.
  //   * the fixed GDN/PLE/residual state (143.6 MB/rank) is a per-session device
  //     block copied D2D.
  //
  // Capacity is `SONIVA_KV_POOL_GB` GiB/card (default 5.0); regions double from
  // 8192 tokens, so idle VRAM is unchanged until sessions actually grow.
  std::vector<int> fa_layers, la_layers;
  for (int l = 0; l < NLAYERS; ++l) {
    if (layers[0][l].linear) la_layers.push_back(l); else fa_layers.push_back(l);
  }
  const size_t LA_STATE_B = (size_t)5 * NV_L * DV * DK * 4;   // 3,932,160
  const size_t LA_XR_B = (size_t)8 * LA_K * 2;                // 40,960
  const size_t PLE_B = (size_t)14 * HCH * 2;                  // 286,720
  const size_t RESID_B = (size_t)HCH * 2;                     // 20,480
  const size_t PB_B = (size_t)HID * 2;                        // 5,120
  const size_t PI_B = (size_t)4 * 2;                          // 8
  const size_t FIXED_B = la_layers.size() * (LA_STATE_B + LA_XR_B)
                       + 2 * PLE_B + RESID_B + PB_B + PI_B;
  const int NKVT = 2 * (int)fa_layers.size() + 2;             // 26
  const size_t KVROW8_B = (size_t)HD + 4;                     // fp8 payload + fp32 scale
  const size_t KVTOK8_B = (size_t)NKVT * KVROW8_B;            // 6,760 B/token/rank
  int g_pool_kv_tok = std::min(ctx, 8192);                    // first bucket
  g_pool_budget = (size_t)5 << 30;
  if (const char *e = getenv("SONIVA_KV_POOL_GB"))
    g_pool_budget = (size_t)(atof(e) * (double)(1 << 30));
  g_pool_committed = 0;
  g_pool_tokens = 0;
  fprintf(stderr,
          "kv pool: %.2f GiB/card budget, %.0f B/token/rank (%d tensors), "
          "fixed %.1f MB/session/rank\n",
          (double)g_pool_budget / (double)(1 << 30), (double)KVTOK8_B, NKVT,
          (double)FIXED_B / 1e6);

  // hipMalloc that returns null instead of exiting: a full pool must fall back
  // to an error code, not kill the serving thread.
  auto try_dev = [](size_t n) -> void * {
    void *p = nullptr;
    return (hipMalloc(&p, n) == hipSuccess) ? p : nullptr;
  };

  // The 26 KV tensors of the working set, in the order the pool stores them.
  auto kv_tensor_ptrs = [&](int d, std::vector<void *> &tp) {
    tp.resize((size_t)NKVT);
    size_t i = 0;
    for (int L : fa_layers) { tp[i++] = kv_k[d][L]; tp[i++] = kv_v[d][L]; }
    tp[i++] = mtp_kv_k[d];
    tp[i++] = mtp_kv_v[d];
  };
  g_nkvt = NKVT;
  for (int d = 0; d < TP; ++d) {
    std::vector<void *> tp;
    kv_tensor_ptrs(d, tp);
    for (int t = 0; t < NKVT; ++t) g_kvt[d][t] = tp[t];
  }

  // Grow a session's device regions to hold `need_tokens` of KV. The fixed block
  // is allocated once; the KV region doubles from 8192 up to ctx.
  auto session_ensure = [&](int h, int need_tokens) -> bool {
    SnvHostSess &s = g_sess[h];
    const double talloc0 = now_ms();
    if (!s.fixed[0]) {
      if (g_pool_committed + FIXED_B > g_pool_budget) {
        fprintf(stderr, "session %d: kv pool budget hit on fixed block\n", h);
        return false;
      }
      for (int d = 0; d < TP; ++d) {
        HIP_CHECK(hipSetDevice(d));
        void *p = try_dev(FIXED_B);
        if (!p) {
          fprintf(stderr, "session %d: fixed state alloc failed (%zu B)\n", h, FIXED_B);
          return false;
        }
        s.fixed[d] = p;
      }
      HIP_CHECK(hipSetDevice(0));
      g_pool_committed += FIXED_B;   // per-rank; all four ranks hold the same block
    }
    int cap = s.cap ? s.cap : std::min(ctx, 8192);
    if (s.kv8[0] && need_tokens <= cap) { s.cap = cap; return true; }
    while (cap < need_tokens && cap < ctx) cap = std::min(ctx, cap * 2);
    const int oldcap = s.cap;
    const size_t oldbytes = (size_t)oldcap * KVTOK8_B;
    const size_t newbytes = (size_t)cap * KVTOK8_B;
    const size_t extra = (newbytes > oldbytes) ? (newbytes - oldbytes) : 0;
    if (g_pool_committed + extra > g_pool_budget) {
      fprintf(stderr,
              "session %d: kv pool budget hit (%.2f of %.2f GiB committed, "
              "need +%.2f GiB for %d tokens)\n",
              h, (double)g_pool_committed / (double)(1 << 30),
              (double)g_pool_budget / (double)(1 << 30),
              (double)extra / (double)(1 << 30), cap);
      return false;
    }
    const int nkv_old = (oldcap && s.kv8[0] && s.pos >= 0) ? std::min(s.pos + 1, oldcap) : 0;
    const double tkv0 = now_ms();
    for (int d = 0; d < TP; ++d) {
      HIP_CHECK(hipSetDevice(d));
      uint8_t *np = (uint8_t *)try_dev(newbytes);
      float *ns = (float *)try_dev((size_t)NKVT * cap * 4);
      if (!np || !ns) {
        if (np) hipFree(np);
        if (ns) hipFree(ns);
        fprintf(stderr, "session %d: kv alloc failed (%zu B)\n", h, newbytes);
        return false;
      }
      if (s.kv8[d] && nkv_old > 0) {
        const hipStream_t st = g_ar[d].stream;
        for (int t = 0; t < NKVT; ++t) {
          HIP_CHECK(hipMemcpyAsync(np + (size_t)t * cap * HD,
                                   s.kv8[d] + (size_t)t * oldcap * HD,
                                   (size_t)nkv_old * HD, hipMemcpyDeviceToDevice, st));
          HIP_CHECK(hipMemcpyAsync(ns + (size_t)t * cap,
                                   s.kvsc[d] + (size_t)t * oldcap,
                                   (size_t)nkv_old * 4, hipMemcpyDeviceToDevice, st));
        }
        HIP_CHECK(hipStreamSynchronize(st));
        HIP_CHECK(hipFree(s.kv8[d]));
        HIP_CHECK(hipFree(s.kvsc[d]));
      }
      s.kv8[d] = np; s.kvsc[d] = ns;
    }
    HIP_CHECK(hipSetDevice(0));
    g_pool_committed = g_pool_committed - oldbytes + newbytes;
    g_pool_tokens += (long long)(cap - oldcap);
    s.cap = cap;
    s.kv_us += (long long)((now_ms() - tkv0) * 1000.0);
    s.alloc_us += (long long)((now_ms() - talloc0) * 1000.0);
    return true;
  };

  // Quantise the hot working set into a session's pool region (only 0..pos).
  auto session_offload = [&](int h) -> bool {
    if (h < 0 || h >= (int)g_sess.size() || !g_sess[h].used) return true;
    SnvHostSess &s = g_sess[h];
    auto rit = g_runs.find(h);
    const bool mid = (rit != g_runs.end() && rit->second.base > 0);
    s.mid = mid;
    s.pos = mid ? (rit->second.base - 1) : (g_prefilled ? g_pos : -1);
    s.pending = mid ? 0 : g_pending_tok;
    if (mid) {
      s.hist.assign(rit->second.ids.begin(), rit->second.ids.begin() + rit->second.base);
    } else {
      s.hist.assign(hist.begin(), hist.end());
    }
    const int nkv = s.pos + 1;
    if (nkv <= 0) return true;
    if (!session_ensure(h, nkv)) return false;
    for (int d = 0; d < TP; ++d) {
      HIP_CHECK(hipSetDevice(d));
      const hipStream_t st = g_ar[d].stream;
      std::vector<void *> tp;
      kv_tensor_ptrs(d, tp);
      const int blocks = (nkv + 7) / 8;
      for (int t = 0; t < NKVT; ++t)
        snv::snv_kv_quant_c<<<blocks, 256, 0, st>>>(
            (const uint16_t *)tp[t], s.kv8[d] + (size_t)t * s.cap * HD,
            s.kvsc[d] + (size_t)t * s.cap, nkv);
      char *f = (char *)s.fixed[d];
      size_t o = 0;
      for (int i = 0; i < (int)la_layers.size(); ++i) {
        HIP_CHECK(hipMemcpyAsync(f + o, layers[d][la_layers[i]].la_state, LA_STATE_B, hipMemcpyDeviceToDevice, st)); o += LA_STATE_B;
      }
      for (int i = 0; i < (int)la_layers.size(); ++i) {
        HIP_CHECK(hipMemcpyAsync(f + o, layers[d][la_layers[i]].la_xr, LA_XR_B, hipMemcpyDeviceToDevice, st)); o += LA_XR_B;
      }
      HIP_CHECK(hipMemcpyAsync(f + o, scr[d].ple_buf, PLE_B, hipMemcpyDeviceToDevice, st)); o += PLE_B;
      HIP_CHECK(hipMemcpyAsync(f + o, scr[d].vple_ring, PLE_B, hipMemcpyDeviceToDevice, st)); o += PLE_B;
      HIP_CHECK(hipMemcpyAsync(f + o, scr[d].hidden, RESID_B, hipMemcpyDeviceToDevice, st)); o += RESID_B;
      HIP_CHECK(hipMemcpyAsync(f + o, scr[d].prev_block, PB_B, hipMemcpyDeviceToDevice, st)); o += PB_B;
      HIP_CHECK(hipMemcpyAsync(f + o, scr[d].prev_inj, PI_B, hipMemcpyDeviceToDevice, st));
    }
    for (int d = 0; d < TP; ++d) { HIP_CHECK(hipSetDevice(d)); HIP_CHECK(hipStreamSynchronize(g_ar[d].stream)); }
    HIP_CHECK(hipSetDevice(0));
    return true;
  };

  // Dequantise a session's pool region back into the hot working set. A session
  // with no committed tokens (pos < 0) is a cold start: zero the GDN/PLE/drafter
  // state.  A session with a suspended prefill run resumes it (the run's host
  // state is the full prompt, and the sequence is not complete until it ends).
  auto session_restore = [&](int h) -> bool {
    SnvHostSess &s = g_sess[h];
    auto rit = g_runs.find(h);
    const bool mid = (rit != g_runs.end());
    const int nkv = s.pos + 1;
    if (nkv <= 0) {
      reset_fn();
      g_prefilled = false;
      if (mid) {
        hist.assign(rit->second.ids.begin(), rit->second.ids.end());
        g_hist.assign(hist.begin(), hist.end());
      }
      return true;
    }
    if (!session_ensure(h, nkv)) return false;
    for (int d = 0; d < TP; ++d) {
      HIP_CHECK(hipSetDevice(d));
      const hipStream_t st = g_ar[d].stream;
      std::vector<void *> tp;
      kv_tensor_ptrs(d, tp);
      const int blocks = (nkv + 7) / 8;
      for (int t = 0; t < NKVT; ++t)
        snv::snv_kv_dequant_c<<<blocks, 256, 0, st>>>(
            s.kv8[d] + (size_t)t * s.cap * HD, s.kvsc[d] + (size_t)t * s.cap,
            (uint16_t *)tp[t], nkv);
      char *f = (char *)s.fixed[d];
      size_t o = 0;
      for (int i = 0; i < (int)la_layers.size(); ++i) {
        HIP_CHECK(hipMemcpyAsync(layers[d][la_layers[i]].la_state, f + o, LA_STATE_B, hipMemcpyDeviceToDevice, st)); o += LA_STATE_B;
      }
      for (int i = 0; i < (int)la_layers.size(); ++i) {
        HIP_CHECK(hipMemcpyAsync(layers[d][la_layers[i]].la_xr, f + o, LA_XR_B, hipMemcpyDeviceToDevice, st)); o += LA_XR_B;
      }
      HIP_CHECK(hipMemcpyAsync(scr[d].ple_buf, f + o, PLE_B, hipMemcpyDeviceToDevice, st)); o += PLE_B;
      HIP_CHECK(hipMemcpyAsync(scr[d].vple_ring, f + o, PLE_B, hipMemcpyDeviceToDevice, st)); o += PLE_B;
      HIP_CHECK(hipMemcpyAsync(scr[d].hidden, f + o, RESID_B, hipMemcpyDeviceToDevice, st)); o += RESID_B;
      HIP_CHECK(hipMemcpyAsync(scr[d].prev_block, f + o, PB_B, hipMemcpyDeviceToDevice, st)); o += PB_B;
      HIP_CHECK(hipMemcpyAsync(scr[d].prev_inj, f + o, PI_B, hipMemcpyDeviceToDevice, st));
    }
    for (int d = 0; d < TP; ++d) { HIP_CHECK(hipSetDevice(d)); HIP_CHECK(hipStreamSynchronize(g_ar[d].stream)); }
    HIP_CHECK(hipSetDevice(0));
    g_pos = s.pos;
    g_pending_tok = s.pending;
    if (mid) {
      hist.assign(rit->second.ids.begin(), rit->second.ids.end());
      g_hist.assign(hist.begin(), hist.end());
      g_prefilled = false;
    } else {
      hist.assign(s.hist.begin(), s.hist.end());
      g_hist.assign(s.hist.begin(), s.hist.end());
      g_prefilled = !s.mid;
    }
    return true;
  };

  auto session_bind = [&](int h) -> bool {
    if (h == g_hot) return true;
    const double t0 = now_ms();
    int swapped = 0;
    if (g_hot >= 0 && g_sess[g_hot].used) {
      if (!session_offload(g_hot)) return false;
      swapped = 1;
    }
    if (!session_restore(h)) return false;
    g_hot = h;
    SnvHostSess &s = g_sess[h];
    s.swap_us = (long long)((now_ms() - t0) * 1000.0);
    s.swaps++;
    s.last_used = now_ms();
    g_req_out_swapped = swapped;
    g_req_out_swap_us = s.swap_us;
    return true;
  };

  auto session_drop = [&](int h) -> bool {
    if (h < 0 || h >= (int)g_sess.size() || !g_sess[h].used) return false;
    prun_end(h);
    SnvHostSess &s = g_sess[h];
    size_t freed = (size_t)(s.cap ? s.cap : 0) * KVTOK8_B;
    if (s.fixed[0]) freed += FIXED_B;
    for (int d = 0; d < TP; ++d) {
      HIP_CHECK(hipSetDevice(d));
      if (s.kv8[d]) HIP_CHECK(hipFree(s.kv8[d]));
      if (s.kvsc[d]) HIP_CHECK(hipFree(s.kvsc[d]));
      if (s.fixed[d]) HIP_CHECK(hipFree(s.fixed[d]));
    }
    HIP_CHECK(hipSetDevice(0));
    g_pool_committed = (g_pool_committed > freed) ? g_pool_committed - freed : 0;
    g_pool_tokens -= s.cap;
    if (h == g_hot) g_hot = -1;
    s = SnvHostSess();
    return true;
  };

  // Seed the M=4 verify pass's PLE conv ring from the prefill's decode ring and
  // reset the per-request speculation counters. Runs after every prefill.
  auto after_prefill = [&]() {
    for (int dd = 0; dd < TP; ++dd) {
      HIP_CHECK(hipSetDevice(dd));
      HIP_CHECK(hipMemcpyAsync(scr[dd].vple_ring, scr[dd].ple_buf,
                               (size_t)14 * HCH * 2, hipMemcpyDeviceToDevice, g_ar[dd].stream));
      HIP_CHECK(hipStreamSynchronize(g_ar[dd].stream));
    }
    HIP_CHECK(hipSetDevice(0));
    g_mtp_rounds = 0; g_mtp_tokens = 0;
    g_mtp_acc[0] = g_mtp_acc[1] = g_mtp_acc[2] = g_mtp_acc[3] = 0;
    g_spec_armed = false;
  };

  // v0.3: pinned host staging for the sampled speculative round.  The M=4 verify
  // pass writes 4 x VOCAB_L target logits per rank (s->vlm_logits, ~993 KB/rank);
  // the drafter chain writes VOCAB_L logits per step and rank.  Allocated once,
  // lazily, on the first sampled speculative round.
  auto spec_host_ensure = [&]() {
    if (g_spec_vlogits_h) return;
    const size_t vb = (size_t)4 * VOCAB * 4;
    const size_t db = (size_t)3 * VOCAB * 4;
    HIP_CHECK(hipSetDevice(0));
    void *p1 = nullptr, *p2 = nullptr;
    if (hipHostMalloc(&p1, vb, hipHostMallocDefault) != hipSuccess || !p1) {
      fprintf(stderr, "spec: pinned target-logit alloc (%zu B) failed, using malloc\n", vb);
      p1 = malloc(vb);
    }
    if (hipHostMalloc(&p2, db, hipHostMallocDefault) != hipSuccess || !p2) {
      fprintf(stderr, "spec: pinned draft-logit alloc (%zu B) failed, using malloc\n", db);
      p2 = malloc(db);
    }
    g_spec_vlogits_h = (float *)p1;
    g_spec_dlogits_h = (float *)p2;
    fprintf(stderr, "spec: host logit staging %.2f MB pinned (4 target rows + 3 draft steps)\n",
            (double)(vb + db) / 1e6);
  };

  // v0.3: single-step drafter-chain graphs for the sampled speculative round.
  // The K=3 chain cannot be one graph because each draft token is sampled on the
  // host between steps; capture one graph per slot (0: target premix input,
  // 1..2: drafter continuation) so the eager enqueue cost stays off the round.
  hipGraphExec_t g_spec_gstep[TP][3] = {{nullptr, nullptr, nullptr},
                                        {nullptr, nullptr, nullptr},
                                        {nullptr, nullptr, nullptr},
                                        {nullptr, nullptr, nullptr}};
  bool spec_gstep_cap[3] = {false, false, false};
  auto spec_cap_step = [&](int k) {
    for (int dd = 0; dd < TP; ++dd) { HIP_CHECK(hipSetDevice(dd)); HIP_CHECK(hipStreamSynchronize(g_ar[dd].stream)); }
    for (int dd = 0; dd < TP; ++dd) {
      HIP_CHECK(hipSetDevice(dd));
      HIP_CHECK(hipStreamBeginCapture(g_ar[dd].stream, hipStreamCaptureModeThreadLocal));
      enqueue_mtp(dd, k, k ? 1 : 0);
      hipGraph_t gr = nullptr;
      HIP_CHECK(hipStreamEndCapture(g_ar[dd].stream, &gr));
      HIP_CHECK(hipGraphInstantiate(&g_spec_gstep[dd][k], gr, nullptr, nullptr, 0));
      HIP_CHECK(hipGraphDestroy(gr));
      HIP_CHECK(hipGraphUpload(g_spec_gstep[dd][k], g_ar[dd].stream));
    }
    for (int dd = 0; dd < TP; ++dd) { HIP_CHECK(hipSetDevice(dd)); HIP_CHECK(hipStreamSynchronize(g_ar[dd].stream)); }
    HIP_CHECK(hipSetDevice(0));
    spec_gstep_cap[k] = true;
    printf("graph: sampled draft step %d captured\n", k);
  };

  // v0.3: persistent 4-thread launcher for the sampled draft-step graphs.
  // A fresh 4-thread batch per step costs ~140 us (measured 0.143 ms/batch);
  // the pool dispatches each step with a condition variable instead.
  struct SpecLauncher {
    std::mutex mu;
    std::condition_variable cv;
    int seq = 0, done = 0;
    bool stop = false, started = false;
    hipGraphExec_t ge[TP] = {nullptr, nullptr, nullptr, nullptr};
    std::thread th[TP];
  };
  static SpecLauncher g_spec_launch;
  auto spec_launch_start = [&]() {
    if (g_spec_launch.started) return;
    g_spec_launch.stop = false;
    g_spec_launch.seq = 0;
    g_spec_launch.done = 0;
    for (int dd = 0; dd < TP; ++dd) {
      g_spec_launch.th[dd] = std::thread([dd]() {
        HIP_CHECK(hipSetDevice(dd));
        int seen = 0;
        for (;;) {
          hipGraphExec_t ge = nullptr;
          {
            std::unique_lock<std::mutex> lk(g_spec_launch.mu);
            g_spec_launch.cv.wait(lk, [&]() { return g_spec_launch.seq != seen || g_spec_launch.stop; });
            if (g_spec_launch.stop) return;
            seen = g_spec_launch.seq;
            ge = g_spec_launch.ge[dd];
          }
          HIP_CHECK(hipGraphLaunch(ge, g_ar[dd].stream));
          std::lock_guard<std::mutex> lk(g_spec_launch.mu);
          if (++g_spec_launch.done == TP) g_spec_launch.cv.notify_all();
        }
      });
    }
    g_spec_launch.started = true;
  };
  auto spec_launch = [&](hipGraphExec_t *ge) {
    spec_launch_start();
    {
      std::lock_guard<std::mutex> lk(g_spec_launch.mu);
      for (int dd = 0; dd < TP; ++dd) g_spec_launch.ge[dd] = ge[dd];
      g_spec_launch.done = 0;
      ++g_spec_launch.seq;
    }
    g_spec_launch.cv.notify_all();
    {
      std::unique_lock<std::mutex> lk(g_spec_launch.mu);
      g_spec_launch.cv.wait(lk, []() { return g_spec_launch.done == TP; });
    }
  };
  auto spec_launch_stop = [&]() {
    if (!g_spec_launch.started) return;
    {
      std::lock_guard<std::mutex> lk(g_spec_launch.mu);
      g_spec_launch.stop = true;
    }
    g_spec_launch.cv.notify_all();
    for (int dd = 0; dd < TP; ++dd) if (g_spec_launch.th[dd].joinable()) g_spec_launch.th[dd].join();
    g_spec_launch.started = false;
  };

  // ---------------------------------------------------------------- request loop
  g_step = step;
  g_prefill_token = [&](const int32_t *ids, int n) -> int {
    int next = 0;
    for (int i = 0; i < n; ++i) next = step(i, ids[i]);
    return next;
  };
  g_prefill_chunk = prefill_chunk;
  g_reset_fn = reset_fn;
  for (int d = 0; d < TP; ++d) {
    g_lm_logits[d] = scr[d].lm_logits;
    g_best_id[d] = d_best_id[d];
    g_best_val[d] = d_best_val[d];
  }
  g_lm_logits0 = scr[0].lm_logits;
  g_ctx_v = ctx;
  g_pos = 0; g_pending_tok = 0; g_hist.clear();
  // M3: MTP speculation is greedy-only and needs the locked GV/GC graphs. Capture
  // them once here, before the first request, so the first MTP round does not pay
  // the capture cost in its TTFT. verify_pass()/mtp_chain3() also lazily capture as
  // a fallback. SONIVA_MTP=0 keeps the drafter loaded but routes greedy to the plain
  // decode path (useful as an A/B control arm).
  g_mtp_greedy = !(getenv("SONIVA_MTP") && !strcmp(getenv("SONIVA_MTP"), "0"));
  g_spec_sampled = !(getenv("SONIVA_SPEC_SAMPLED") && !strcmp(getenv("SONIVA_SPEC_SAMPLED"), "0")) && g_mtp_greedy;
  if (g_mtp_on && g_mtp_greedy) {
    if (GV && !vcap) cap_verify();
    if (GC && !ccap) cap_chain(mtp_chain);
    fprintf(stderr, "MTP: drafter on, greedy speculation on (GV=%d GC=%d chain=%d) sampled_spec=%d\n",
            (int)GV, (int)GC, mtp_chain, (int)g_spec_sampled);
  } else {
    fprintf(stderr, "MTP: speculation off (g_mtp_on=%d SONIVA_MTP=%s)\n",
            (int)g_mtp_on, getenv("SONIVA_MTP") ? getenv("SONIVA_MTP") : "1");
  }
  // v0.2b: session table + the default session that the legacy ABI calls use.
  // Session state is allocated lazily in VRAM (see session_ensure), so there is
  // no pre-allocated pool: idle VRAM is unchanged until a session grows.
  g_sess.assign(SNV_MAX_SESSIONS, SnvHostSess());
  {
    int h = -1;
    for (int i = 0; i < SNV_MAX_SESSIONS; ++i) if (!g_sess[i].used) { h = i; break; }
    g_sess[h].used = true;
    g_sess[h].key = "default";
    g_sess[h].last_used = now_ms();
    g_hot = h;
  }
  {
    std::lock_guard<std::mutex> lk(g_mu);
    g_engine_ready = true;
  }
  g_cv.notify_all();
  for (;;) {
    std::unique_lock<std::mutex> lk(g_mu);
    g_cv.wait(lk, [] { return g_req != 0; });
    const int req = g_req;
    const int nreq = g_req_n;
    std::vector<int32_t> rid = g_req_ids;
    soniva_sampling_cfg rcfg = g_req_cfg;
    const int64_t rh = g_req_handle;
    const std::string rkey = g_req_key;
    lk.unlock();
    g_rc = 0;
    g_req_out_reused = 0; g_req_out_prefilled = 0; g_req_out_swapped = 0;
    g_req_out_done = 0;
    const double req_t0 = now_ms();
    if (req == SONIVA_REQ_PREFILL) {
      g_cancel_req.store(false);
      if (nreq <= 0) { g_rc = SONIVA_E_INVALID_ARG; }
      else {
        const bool chunked = !(getenv("SONIVA_PREFILL") && !strcmp(getenv("SONIVA_PREFILL"), "token"));
        reset_fn();
        g_prefilled = false;
        hist.assign(rid.begin(), rid.end());
        g_last_mtp_base = -1;
        if (chunked && nreq > 1) g_pending_tok = g_prefill_chunk(rid.data(), nreq, 0);
        else g_pending_tok = g_prefill_token(rid.data(), nreq);
        if (g_rc != 0) {
          reset_fn(); g_prefilled = false;
        } else {
          after_prefill();
          if (!g_snvdmp.empty()) {
            std::vector<float> lg((size_t)VOCAB_L);
            HIP_CHECK(hipSetDevice(0));
            HIP_CHECK(hipMemcpy(lg.data(), scr[0].lm_logits, (size_t)VOCAB_L * 4, hipMemcpyDeviceToHost));
            std::string pth = g_snvdmp + "/lm_last.bin";
            FILE *f = fopen(pth.c_str(), "wb");
            if (f) { fwrite(lg.data(), 4, (size_t)VOCAB_L, f); fclose(f); }
          }
          g_pos = nreq - 1;
          g_hist.assign(rid.begin(), rid.end());
          g_prefilled = true;
        }
      }
    } else if (req == SONIVA_REQ_PREFILL_DELTA) {
      const int h = g_hot;   // the ABI has no handle argument: it targets the bound session
      g_cancel_req.store(false);
      if (h < 0 || h >= (int)g_sess.size() || !g_sess[h].used) {
        g_rc = SONIVA_E_NO_SESSION;
      } else if (nreq <= 0 || nreq >= g_ctx_v) {
        g_rc = SONIVA_E_CTX_OVERFLOW;
      } else {
        int lcp = 0;
        while (lcp < (int)hist.size() && lcp < nreq && hist[lcp] == rid[lcp]) ++lcp;
        const bool extension = g_prefilled && lcp == (int)hist.size();
        if (extension && lcp == nreq) {
          // Identical prompt: the session is already at this position; decode.
          g_req_out_reused = nreq;
          g_req_out_prefilled = 0;
        } else if (extension) {
          hist.resize((size_t)nreq);
          for (int i = lcp; i < nreq; ++i) hist[i] = rid[i];
          g_last_mtp_base = -1;
          g_pending_tok = g_prefill_chunk(rid.data(), nreq, lcp);
          if (g_rc != 0) {
            reset_fn(); g_prefilled = false;
            g_sess[h].pos = -1; g_sess[h].pending = 0; g_sess[h].hist.clear();
          } else {
            after_prefill();
            g_pos = nreq - 1;
            g_hist.assign(hist.begin(), hist.end());
            g_prefilled = true;
            g_req_out_reused = lcp;
            g_req_out_prefilled = nreq - lcp;
          }
        } else {
          // Not an extension (edited history / new conversation): cold prefill.
          reset_fn();
          g_prefilled = false;
          hist.assign(rid.begin(), rid.end());
          g_last_mtp_base = -1;
          g_pending_tok = g_prefill_chunk(rid.data(), nreq, 0);
          if (g_rc != 0) {
            reset_fn(); g_prefilled = false;
            g_sess[h].pos = -1; g_sess[h].pending = 0; g_sess[h].hist.clear();
          } else {
            after_prefill();
            g_pos = nreq - 1;
            g_hist.assign(rid.begin(), rid.end());
            g_prefilled = true;
            g_req_out_reused = 0;
            g_req_out_prefilled = nreq;
          }
        }
        g_sess[h].last_used = now_ms();
      }
    } else if (req == SONIVA_REQ_PREFILL_BEGIN) {
      // Set up a resumable prefill for the bound session: prefix match, cold
      // reset when the prompt is not an extension, score buffers, base offset.
      const int h = g_hot;
      g_cancel_req.store(false);
      if (h < 0 || h >= (int)g_sess.size() || !g_sess[h].used) {
        g_rc = SONIVA_E_NO_SESSION;
      } else if (nreq <= 0 || nreq >= g_ctx_v) {
        g_rc = SONIVA_E_CTX_OVERFLOW;
      } else {
        int lcp = 0;
        while (lcp < (int)hist.size() && lcp < nreq && hist[lcp] == rid[lcp]) ++lcp;
        const bool extension = g_prefilled && lcp == (int)hist.size();
        if (extension && lcp == nreq) {
          // Identical prompt: the session is already at this position.
          g_req_out_reused = nreq;
          g_req_out_prefilled = 0;
          g_req_out_done = 1;
        } else {
          int base0 = 0;
          if (extension) {
            hist.resize((size_t)nreq);
            for (int i = lcp; i < nreq; ++i) hist[i] = rid[i];
            base0 = lcp;
          } else {
            reset_fn();
            g_prefilled = false;
            hist.assign(rid.begin(), rid.end());
          }
          g_last_mtp_base = -1;
          prun_begin(h, rid.data(), nreq, base0);
          g_req_out_reused = extension ? lcp : 0;
          g_req_out_prefilled = 0;
          g_req_out_done = 0;
        }
        g_sess[h].last_used = now_ms();
      }
    } else if (req == SONIVA_REQ_PREFILL_SLICE) {
      // Run one chunk of the bound session's resumable prefill (budget = handle).
      const int budget = (int)rh;
      const int h = g_hot;
      auto it = g_runs.find(h);
      if (h < 0 || it == g_runs.end()) {
        g_rc = SONIVA_E_NO_PREFILL;
      } else {
        const int rc = prun_step(h, budget);
        if (rc != 0) {
          // Cancel or AR failure: abort this request at the chunk boundary,
          // drop the resumable run and reset the partial KV/GDN state so the
          // wasted prefill stops here instead of running to completion.
          auto it2 = g_runs.find(h);
          const int done_base = (it2 != g_runs.end()) ? it2->second.base : 0;
          prun_end(h);
          reset_fn();
          g_prefilled = false;
          if (g_sess[h].used) {
            g_sess[h].pos = -1; g_sess[h].pending = 0;
            g_sess[h].hist.clear(); g_sess[h].mid = false;
          }
          g_req_out_prefilled = done_base;
          g_req_out_done = 1;
          g_rc = rc;
          if (rc == SONIVA_E_AR_TIMEOUT)
            fprintf(stderr, "AR_FAIL: prefill aborted rc=%d (session %d, %d tokens completed)\n",
                    rc, h, done_base);
        } else {
          it = g_runs.find(h);
          g_req_out_prefilled = it->second.base;
          if (it->second.base >= it->second.n) {
            g_cancel_req.store(false, std::memory_order_release);  // no stale flag for the next run
            after_prefill();
            g_pending_tok = it->second.last;
            g_pos = it->second.n - 1;
            g_hist.assign(hist.begin(), hist.end());
            g_prefilled = true;
            prun_end(h);
            g_sess[h].mid = false;
            g_req_out_done = 1;
          } else {
            g_req_out_done = 0;
          }
        }
      }
    } else if (req == SONIVA_REQ_STEP) {
      if (!g_prefilled) {
        // step() before prefill() or after reset(): there is no sequence state to
        // decode from, so refuse instead of emitting token 0 from stale state.
        g_rc = SONIVA_E_NO_PREFILL;
      } else if (rcfg.temperature > 0.f) {
        // Sampled decode.  Default (v0.3): exact speculative rejection sampling over
        // the M=4 verify pass — the verify already writes 4 x VOCAB_L target logits
        // per rank, and the drafter's per-step logits give the draft distribution q.
        // SONIVA_SPEC_SAMPLED=0, MTP off or the ctx edge keep the plain M=1 host
        // sampler (the A/B control arm).
        // The sampled spec round builds up to 7 distributions per round (3 draft +
        // 3 target + bonus).  Skip it when the transform itself is expensive —
        // top_k == 0 with 0 < top_p < 1 needs a full-vocab sort per distribution,
        // which would make the round slower than the plain M=1 path.
        const bool cheap_transform = (rcfg.top_k > 0)
                                         ? (rcfg.top_k <= 1024)
                                         : !(rcfg.top_p > 0.f && rcfg.top_p < 1.f);
        const bool spec_on = g_mtp_on && g_spec_sampled && (mtp_chain > 0) && cheap_transform;
        if (!spec_on || g_pos + 5 > g_ctx_v) {
          if (g_pos + 2 > g_ctx_v) {
            g_rc = SONIVA_E_CTX_OVERFLOW;
          } else {
            const int tok = soniva_sample_from_logits(rcfg, g_hist);
            g_out_toks[0] = tok;
            g_out_n = 1;
            hist.push_back(tok);
            g_pending_tok = g_step(g_pos + 1, tok);
            g_pos += 1;
            g_hist.push_back(tok);
            g_last_mtp_base = -1;
            g_spec_armed = false;
          }
        } else {
          spec_host_ensure();
          const int pos = g_pos;
          const int K = std::min(mtp_chain, 3);
          const bool spec_prof = getenv("SONIVA_SPEC_PROF") != nullptr;
          double pprof_chain = 0.0, pprof_qb = 0.0, pprof_ver = 0.0, pprof_tstage = 0.0,
                 pprof_pb = 0.0, pprof_commit = 0.0;
          const double pprof_t0 = spec_prof ? now_ms() : 0.0;
          double pprof_ta = pprof_t0;
          if (rcfg.seed) snv_rng_reseed(rcfg.seed);
          static std::vector<int> win;
          static std::vector<int> idx_q[3], idx_p;
          static std::vector<double> prb_q[3], prb_p;
          static std::vector<float> lg0((size_t)VOCAB);

          // 1. Pending token.  Entering the sampled spec path (fresh prefill, or after
          //    an M=1 step) the next token is sampled from the target logits at the
          //    current position, exactly as the plain sampler does.  After a sampled
          //    speculative round the pending token is already decided.
          if (!g_spec_armed) {
            for (int dd = 0; dd < TP; ++dd) {
              HIP_CHECK(hipSetDevice(dd));
              HIP_CHECK(hipMemcpy(lg0.data() + (size_t)dd * VOCAB_L, scr[dd].lm_logits,
                                  (size_t)VOCAB_L * 4, hipMemcpyDeviceToHost));
            }
            HIP_CHECK(hipSetDevice(0));
            snv_hist_window(g_hist, (int)g_hist.size(), nullptr, 0, win);
            snv_build_dist(rcfg, win, lg0.data(), idx_p, prb_p);
            g_pending_tok = snv_dist_draw(idx_p, prb_p, snv_uniform());
            g_spec_armed = true;
          }
          const int pending = g_pending_tok;
          int vt[4] = {pending, 0, 0, 0};
          int ex[4] = {pending, 0, 0, 0};   // committed-history extension for penalty windows

          // 2. Drafter chain, one step at a time: each draft token is sampled on the
          //    host from q_k (drafter logits under the same transform as the target),
          //    and the drafter's logits are kept for the acceptance/residual test.
          {
            int hp[3] = {pos, pos + 1, pos + 2};
            int hk[3] = {pos + 1, pos + 2, pos + 3};
            for (int dd = 0; dd < TP; ++dd) {
              HIP_CHECK(hipSetDevice(dd));
              HIP_CHECK(hipMemcpyAsync(d_pos_mtp[dd], hp, 12, hipMemcpyHostToDevice, g_ar[dd].stream));
              HIP_CHECK(hipMemcpyAsync(d_kvlen_mtp[dd], hk, 12, hipMemcpyHostToDevice, g_ar[dd].stream));
            }
            int chain_tok = pending;
            for (int k = 0; k < K; ++k) {
              for (int dd = 0; dd < TP; ++dd) {
                HIP_CHECK(hipSetDevice(dd));
                HIP_CHECK(hipMemcpyAsync(d_tok_mtp[dd], &chain_tok, 4, hipMemcpyHostToDevice, g_ar[dd].stream));
              }
              {
                if (!spec_gstep_cap[k]) spec_cap_step(k);
                hipGraphExec_t ge[TP];
                for (int dd = 0; dd < TP; ++dd) ge[dd] = g_spec_gstep[dd][k];
                spec_launch(ge);
              }
              for (int dd = 0; dd < TP; ++dd) {
                HIP_CHECK(hipSetDevice(dd));
                HIP_CHECK(hipMemcpyAsync(g_spec_dlogits_h + (size_t)(k * TP + dd) * VOCAB_L,
                                         scr[dd].lm_logits, (size_t)VOCAB_L * 4,
                                         hipMemcpyDeviceToHost, g_ar[dd].stream));
              }
              for (int dd = 0; dd < TP; ++dd) { HIP_CHECK(hipSetDevice(dd)); HIP_CHECK(hipStreamSynchronize(g_ar[dd].stream)); }
              HIP_CHECK(hipSetDevice(0));
              if (spec_prof) { const double tn = now_ms(); pprof_chain += tn - pprof_ta; pprof_ta = tn; }
              // q_k history window: committed history + pending + drafts sampled so far
              snv_hist_window(g_hist, (int)g_hist.size(), ex, 1 + k, win);
              snv_build_dist(rcfg, win, g_spec_dlogits_h + (size_t)k * VOCAB, idx_q[k], prb_q[k]);
              vt[1 + k] = snv_dist_draw(idx_q[k], prb_q[k], snv_uniform());
              ex[1 + k] = vt[1 + k];
              chain_tok = vt[1 + k];
              if (spec_prof) { const double tn = now_ms(); pprof_qb += tn - pprof_ta; pprof_ta = tn; }
            }
          }

          // 3. M=4 target verify over the pending token + K drafts; the 4 x vocab
          //    target logits are staged to the pinned host buffer.
          if ((int)hist.size() < pos + 5) hist.resize((size_t)pos + 5);
          for (int r = 0; r < 4; ++r) hist[pos + 1 + r] = vt[r];
          verify_pass(vt, pos);
          if (spec_prof) { const double tn = now_ms(); pprof_ver += tn - pprof_ta; pprof_ta = tn; }
          for (int dd = 0; dd < TP; ++dd) {
            HIP_CHECK(hipSetDevice(dd));
            for (int r = 0; r < 4; ++r)
              HIP_CHECK(hipMemcpyAsync(g_spec_vlogits_h + (size_t)(r * TP + dd) * VOCAB_L,
                                       scr[dd].vlm_logits + (size_t)r * VOCAB_L,
                                       (size_t)VOCAB_L * 4, hipMemcpyDeviceToHost, g_ar[dd].stream));
          }
          for (int dd = 0; dd < TP; ++dd) { HIP_CHECK(hipSetDevice(dd)); HIP_CHECK(hipStreamSynchronize(g_ar[dd].stream)); }
          HIP_CHECK(hipSetDevice(0));
          if (spec_prof) { const double tn = now_ms(); pprof_tstage += tn - pprof_ta; pprof_ta = tn; }

          // 4. Exact rejection sampling, one draft position at a time:
          //    p_r = target distribution at row r (history = pos+2+r tokens),
          //    q_r = the distribution d_r was drawn from.
          //    Accept d_r w.p. min(1, p_r(d_r)/q_r(d_r)); on the first rejection draw
          //    the residual token from norm(max(0, p_r - q_r)) and stop.
          static std::vector<float> qmap((size_t)VOCAB, 0.f);
          int accepted = 0;
          int pending_new = -1;
          bool rejected = false;
          for (int r = 0; r < K; ++r) {
            snv_hist_window(g_hist, (int)g_hist.size(), ex, 1 + r, win);
            snv_build_dist(rcfg, win, g_spec_vlogits_h + (size_t)r * VOCAB, idx_p, prb_p);
            const double pv = snv_dist_prob(idx_p, prb_p, vt[1 + r]);
            const double qv = snv_dist_prob(idx_q[r], prb_q[r], vt[1 + r]);
            double a = 0.0;
            if (qv > 0.0) a = std::min(1.0, pv / qv);
            else if (pv > 0.0) a = 1.0;   // unreachable: d_r was drawn from q_r
            if (snv_uniform() < a) { accepted = r + 1; continue; }
            for (size_t i = 0; i < idx_q[r].size(); ++i) qmap[idx_q[r][i]] = (float)prb_q[r][i];
            std::vector<std::pair<int, double>> res;
            double z = 0.0;
            for (size_t i = 0; i < idx_p.size(); ++i) {
              const double d = prb_p[i] - (double)qmap[idx_p[i]];
              if (d > 0.0) { res.push_back(std::make_pair(idx_p[i], d)); z += d; }
            }
            for (size_t i = 0; i < idx_q[r].size(); ++i) qmap[idx_q[r][i]] = 0.f;
            if (res.empty() || z <= 0.0) {
              // Degenerate fallback (p == q): resample the target distribution.
              pending_new = snv_dist_draw(idx_p, prb_p, snv_uniform());
            } else {
              const double u = snv_uniform() * z;
              double acc2 = 0.0;
              pending_new = res.back().first;
              for (size_t i = 0; i < res.size(); ++i) {
                acc2 += res[i].second;
                if (u < acc2) { pending_new = res[i].first; break; }
              }
            }
            rejected = true;
            break;
          }
          if (!rejected) {
            // All K drafts accepted: bonus token from row K's target distribution.
            snv_hist_window(g_hist, (int)g_hist.size(), ex, 1 + K, win);
            snv_build_dist(rcfg, win, g_spec_vlogits_h + (size_t)K * VOCAB, idx_p, prb_p);
            pending_new = snv_dist_draw(idx_p, prb_p, snv_uniform());
          }
          if (spec_prof) { const double tn = now_ms(); pprof_pb += tn - pprof_ta; pprof_ta = tn; }

          // 5. Commit the accepted prefix (+ the pending token) and roll the state back
          //    to that length.  KV / GDN / conv rings are position-indexed, so the rows
          //    written past `accepted` are overwritten by the next round.
          const int n_out = accepted + 1;
          hist.resize((size_t)pos + 2 + accepted);
          for (int r = 0; r < n_out; ++r) {
            g_out_toks[r] = vt[r];
            hist[pos + 1 + r] = vt[r];
            g_hist.push_back(vt[r]);
          }
          for (int dd = 0; dd < TP; ++dd) {
            HIP_CHECK(hipSetDevice(dd));
            HIP_CHECK(hipMemcpyAsync(scr[dd].hidden, scr[dd].vhidden + (size_t)accepted * HCH,
                                     HCH * 2, hipMemcpyDeviceToDevice, g_ar[dd].stream));
          }
          HIP_CHECK(hipSetDevice(0));
          // No host read follows the premix copy: every later consumer enqueues on
          // the same stream (next round's draft-step/verify graph) or synchronises
          // the streams itself (reset / session offload / bind), so the stream order
          // alone carries the dependency.
          g_out_n = n_out;
          g_pos = pos + 1 + accepted;
          g_pending_tok = pending_new;
          g_last_mtp_base = pos;
          for (int r = 0; r < 3; ++r) g_last_mtp_vid[r] = vt[r + 1];
          g_spec_armed = true;
          ++g_mtp_rounds; g_mtp_tokens += n_out; g_mtp_acc[std::min(accepted, 3)]++;
          if (spec_prof) {
            const double tn = now_ms();
            pprof_commit = tn - pprof_ta;
            fprintf(stderr,
                    "SPECPROF chain=%.2f qb=%.2f verify=%.2f tstage=%.2f pb=%.2f commit=%.2f total=%.2f acc=%d\n",
                    pprof_chain, pprof_qb, pprof_ver, pprof_tstage, pprof_pb, pprof_commit,
                    tn - pprof_t0, accepted);
          }
        }
      } else if (g_mtp_on && g_mtp_greedy && g_pos + 5 <= g_ctx_v) {
        // Greedy MTP speculative round: K drafter tokens -> M=4 target verify ->
        // accept the longest matching draft prefix. Commits 1..4 tokens. The locked
        // GV/GC graphs run the verify pass and the drafter chain; the M=4 kernels are
        // built to reproduce the M=1 arithmetic, so the accepted tokens are the
        // target's own greedy argmax (exact speculation, no quality loss).
        const int pos = g_pos;
        std::vector<int> d = mtp_chain3(pos, g_pending_tok, mtp_chain);
        int vt[4] = {g_pending_tok, 0, 0, 0};
        const int K = std::min<int>(3, (int)d.size());
        for (int k = 0; k < K; ++k) vt[1 + k] = d[k];
        // PLE ids are history-based (ple_ids reads hist[pos], hist[pos-1], hist[pos-2]),
        // so the four candidate tokens must be in hist before verify_pass gathers them.
        if ((int)hist.size() < pos + 5) hist.resize(pos + 5);
        for (int r = 0; r < 4; ++r) hist[pos + 1 + r] = vt[r];
        std::vector<int> vid = verify_pass(vt, pos);
        int a = 0;
        for (int k = 0; k < K; ++k) { if (d[k] == vid[k]) ++a; else break; }
        hist.resize(pos + 2 + a);
        g_out_n = a + 1;
        for (int r = 0; r <= a; ++r) {
          g_out_toks[r] = vt[r];
          hist[pos + 1 + r] = vt[r];
          g_hist.push_back(vt[r]);
        }
        // The committed row's post-combine premix is the next round's drafter input.
        for (int dd = 0; dd < TP; ++dd) {
          HIP_CHECK(hipSetDevice(dd));
          HIP_CHECK(hipMemcpyAsync(scr[dd].hidden, scr[dd].vhidden + (size_t)a * HCH,
                                   HCH * 2, hipMemcpyDeviceToDevice, g_ar[dd].stream));
        }
        for (int dd = 0; dd < TP; ++dd) { HIP_CHECK(hipSetDevice(dd)); HIP_CHECK(hipStreamSynchronize(g_ar[dd].stream)); }
        HIP_CHECK(hipSetDevice(0));
        g_pos = pos + 1 + a;
        g_pending_tok = vid[a];
        g_last_mtp_base = pos;
        for (int r = 0; r < 4; ++r) g_last_mtp_vid[r] = (r < (int)vid.size()) ? vid[r] : 0;
        g_spec_armed = false;
        ++g_mtp_rounds; g_mtp_tokens += (a + 1); g_mtp_acc[a]++;
      } else {
        // Greedy plain decode: MTP off, or the M=4 verify pass would write past
        // ctx (it needs pos+1..pos+4), so the last few rounds fall back to the
        // single-token path. One step writes KV at pos+1, so it needs pos+2 <= ctx.
        if (g_pos + 2 > g_ctx_v) {
          g_rc = SONIVA_E_CTX_OVERFLOW;
        } else {
          const int tok = g_pending_tok;
          g_out_toks[0] = tok;
          g_out_n = 1;
          hist.push_back(tok);
          g_pending_tok = g_step(g_pos + 1, tok);
          g_pos += 1;
          g_hist.push_back(tok);
          g_last_mtp_base = -1;
        }
      }
    } else if (req == SONIVA_REQ_RESET) {
      reset_fn();
      g_prefilled = false;
    } else if (req == SONIVA_REQ_SESS_CREATE) {
      int h = -1;
      for (int i = 0; i < (int)g_sess.size(); ++i)
        if (g_sess[i].used && g_sess[i].key == rkey) { h = i; break; }
      if (h < 0)
        for (int i = 0; i < (int)g_sess.size(); ++i)
          if (!g_sess[i].used) { h = i; break; }
      if (h < 0) {
        g_rc = SONIVA_E_TOO_MANY_SESSIONS;
      } else {
        SnvHostSess &s = g_sess[h];
        if (!s.used) { s = SnvHostSess(); s.used = true; s.key = rkey; }
        s.last_used = now_ms();
        g_req_out_handle = h;
      }
    } else if (req == SONIVA_REQ_SESS_DESTROY) {
      if (rh < 0 || rh >= (int)g_sess.size() || !g_sess[rh].used) g_rc = SONIVA_E_NO_SESSION;
      else if (!session_drop((int)rh)) g_rc = SONIVA_E_INTERNAL;
    } else if (req == SONIVA_REQ_SESS_BIND) {
      const int h = (int)rh;
      if (h < 0 || h >= (int)g_sess.size() || !g_sess[h].used) g_rc = SONIVA_E_NO_SESSION;
      else if (!session_bind(h)) g_rc = SONIVA_E_INTERNAL;
    } else if (req == SONIVA_REQ_SESS_OFFLOAD) {
      const int h = (int)rh;
      if (h < 0 || h >= (int)g_sess.size() || !g_sess[h].used) g_rc = SONIVA_E_NO_SESSION;
      else if (h != g_hot) g_rc = SONIVA_E_NOT_BOUND;
      else if (!session_offload(h)) g_rc = SONIVA_E_INTERNAL;
    } else if (req == SONIVA_REQ_SESS_RESET) {
      const int h = (int)rh;
      if (h < 0 || h >= (int)g_sess.size() || !g_sess[h].used) {
        g_rc = SONIVA_E_NO_SESSION;
      } else {
        if (h == g_hot) { reset_fn(); g_prefilled = false; }
        g_sess[h].pos = -1; g_sess[h].pending = 0; g_sess[h].hist.clear();
        g_sess[h].last_used = now_ms();
      }
    } else if (req == SONIVA_REQ_SESS_STATS) {
      const int h = (int)rh;
      if (h < 0 || h >= (int)g_sess.size() || !g_sess[h].used) {
        g_rc = SONIVA_E_NO_SESSION;
      } else {
        SnvHostSess &s = g_sess[h];
        // report the live position for the hot session
        const int live_pos = (h == g_hot && g_prefilled) ? g_pos : s.pos;
        g_req_stats[0] = live_pos;
        g_req_stats[1] = (h == g_hot && g_prefilled) ? (int64_t)hist.size() : (int64_t)s.hist.size();
        g_req_stats[2] = (int64_t)s.cap * (int64_t)KVTOK8_B * TP;
        g_req_stats[3] = (int64_t)FIXED_B * TP;
        g_req_stats[4] = (int64_t)s.swaps;
        g_req_stats[5] = s.swap_us;
        g_req_stats[6] = (h == g_hot) ? 1 : 0;
        g_req_stats[7] = (int64_t)s.last_used;
        g_req_stats[8] = s.alloc_us;
        g_req_stats[9] = s.kv_us;
      }
    } else if (req == SONIVA_REQ_SESS_LRU) {
      std::vector<int> order;
      for (int i = 0; i < (int)g_sess.size(); ++i) if (g_sess[i].used) order.push_back(i);
      std::sort(order.begin(), order.end(), [&](int a, int b) {
        return g_sess[a].last_used < g_sess[b].last_used;
      });
      g_req_lru_n = std::min<int>((int)order.size(), SNV_MAX_SESSIONS);
      for (int i = 0; i < g_req_lru_n; ++i) g_req_lru[i] = order[i];
    } else if (req == SONIVA_REQ_REWIND) {
      const int keep = (int)rh;
      if (!g_prefilled || g_last_mtp_base < 0) {
        g_rc = SONIVA_E_INTERNAL;
      } else if (keep < 1 || keep > g_out_n) {
        g_rc = SONIVA_E_INVALID_ARG;
      } else if (keep < g_out_n) {
        g_pos = g_last_mtp_base + keep;
        hist.resize((size_t)g_pos + 1);
        g_hist.resize((size_t)g_pos + 1);
        g_pending_tok = g_last_mtp_vid[keep - 1];
        g_mtp_tokens -= (g_out_n - keep);
        // The next round's drafter context is the premix of the last kept row
        // (row keep-1) at the rewound position.  Without this the drafter reads
        // the premix of a later accepted row after a truncated round.
        for (int dd = 0; dd < TP; ++dd) {
          HIP_CHECK(hipSetDevice(dd));
          HIP_CHECK(hipMemcpyAsync(scr[dd].hidden, scr[dd].vhidden + (size_t)(keep - 1) * HCH,
                                   HCH * 2, hipMemcpyDeviceToDevice, g_ar[dd].stream));
          HIP_CHECK(hipStreamSynchronize(g_ar[dd].stream));
        }
        HIP_CHECK(hipSetDevice(0));
      }
    } else if (req == SONIVA_REQ_SHUTDOWN) {
      spec_launch_stop();
      snv_host_pool_stop();
      break;
    }
    // AR_SPIN_LIMIT fail-fast on the decode path: a normal round is 10-18 ms,
    // while one spin expiry adds ~0.5-0.8 s.  Only an abnormally slow round
    // pays for the symbol read, so the hot path keeps its exact round time.
    if (req == SONIVA_REQ_STEP && g_rc == 0 && (now_ms() - req_t0) > AR_FAIL_SLOW_STEP_MS) {
      const int arf = ar_fail_total();
      if (arf > 0) {
        ar_fail_clear();
        reset_fn();
        g_prefilled = false;
        if (g_hot >= 0 && g_hot < (int)g_sess.size() && g_sess[g_hot].used) {
          g_sess[g_hot].pos = -1; g_sess[g_hot].pending = 0;
          g_sess[g_hot].hist.clear(); g_sess[g_hot].mid = false;
        }
        g_out_n = 0;
        g_rc = SONIVA_E_AR_TIMEOUT;
        fprintf(stderr, "AR_FAIL %d in step: request aborted (round %.1f ms)\n",
                arf, now_ms() - req_t0);
      }
    }
    {
      std::lock_guard<std::mutex> lk2(g_mu);
      g_req = 0; g_done = true;
    }
    g_cv.notify_all();
  }
  return 0;
}
