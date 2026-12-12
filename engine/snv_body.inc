// ============================================================================
// soniva-infer M1 — chunked prefill body. Inserted inside soniva_setup() by
// src/make_libsoniva.py, replacing the engine's prefill + generation loop.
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
    float *S; __hip_bfloat16 *P; int slen;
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
  chunk_alloc();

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
  // chunk AllReduce of an f32 [C][HID] tensor -> bf16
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
    for (int p = 0; p < TP; ++p) {
      float4 *dst = cb[p].ar_recv + (size_t)q * stride + (size_t)d * nvec;
      if (p == d) HIP_CHECK(hipMemcpyAsync(dst, in, (size_t)nvec * 16, hipMemcpyDeviceToDevice, st));
      else HIP_CHECK(hipMemcpyPeerAsync(dst, p, in, d, (size_t)nvec * 16, st));
    }
    if (arprof) HIP_CHECK(hipEventRecord(e1, st));
    snv::snv_ar_flag<<<1, 32, 0, st>>>(b.d_peer_flag, d, epoch);
    snv::snv_ar_sum<<<64, 256, 0, st>>>(out, b.d_peer_recv, b.d_peer_flag, nvec, d, q, epoch, b.ar_ctr);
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
      const int ntiles = (C + 63) / 64;
      snv::snv_attn_scores_c<<<dim3(ntiles, NQ_L), 128, 0, st>>>(b.qg, kv_k[d][l], b.S, C, kvlen, b.slen, 0);
      snv::snv_attn_softmax_c<<<dim3(1, NQ_L, C), 256, 0, st>>>(b.S, b.P, C, b.slen, base, kvlen);
      snv::snv_attn_pv_c<<<dim3(ntiles, NQ_L, 4), 512, 0, st>>>(b.P, kv_v[d][l], b.qg, b.attn_bf, C, b.slen, kvlen, 0);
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
    snv::snv_gate_up_m<<<128, 256, 0, st>>>(lw.exp_gu, lw.exp_gu_sc, b.block, b.moe_h, b.off, b.num, b.items, b.lrw, C);
    snv::snv_down_m<<<128, 256, 0, st>>>(lw.exp_down, lw.exp_down_sc, b.moe_h, b.moe_y, b.off, b.num, b.items, b.lrw);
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
    // The graph-captured per-round scalars (d_tok_mtp/d_pos_mtp/d_kvlen_mtp and
    // d_vtok/d_vpos/d_vkv) are rewritten before every graph launch, so no reset is
    // needed here. The AllReduce epoch counters and peer flags grow monotonically by
    // design and are never reset.
  };

  auto prefill_chunk = [&](const int32_t *ids, int n) -> int {
    static std::vector<uint8_t> hple;
    std::vector<int32_t> hv((size_t)n);
    for (int i = 0; i < n; ++i) hv[i] = ids[i];
    // score / P buffers sized to the prompt. Allocate once for the common range
    // (min(ctx, 8192)) so a short request followed by a longer one does not hit
    // the mid-serving realloc path (which faults after decode history; see PLAN).
    const int need = std::min(ctx, ((n + SNV_CMAX - 1) / SNV_CMAX) * SNV_CMAX);
    const int slen = std::max(need, std::min(ctx, 8192));
    for (int d = 0; d < TP; ++d) {
      ChunkBuf &b = cb[d];
      if (b.slen < slen) {
        HIP_CHECK(hipSetDevice(d));
        if (b.S) { HIP_CHECK(hipFree(b.S)); HIP_CHECK(hipFree(b.P)); }
        b.S = (float *)dev_alloc((size_t)NQ_L * CPMAX * slen * 4);
        b.P = (__hip_bfloat16 *)dev_alloc((size_t)NQ_L * CPMAX * slen * 2);
        b.slen = slen;
      }
    }
    HIP_CHECK(hipSetDevice(0));
    int epoch = g_snv_epoch + 1;
    int last = 0;
    for (int base = 0; base < n; base += SNV_CMAX) {
      chunk_C = std::min(SNV_CMAX, n - base);
      const int C = chunk_C;
      hple.resize((size_t)C * PLE_HEADS * PLE_DIM);
      for (int t = 0; t < C; ++t) {
        std::vector<int64_t> pid = ple_ids(base + t);
        for (int h = 0; h < PLE_HEADS; ++h) {
          const int64_t row = pid[h], shard = row / PLE_ROWS, rowoff = row % PLE_ROWS;
          memcpy(&hple[((size_t)t * PLE_HEADS + h) * PLE_DIM],
                 ple + (size_t)shard * PLE_ROWS * PLE_DIM + (size_t)rowoff * PLE_DIM, PLE_DIM);
        }
      }
      int pos_base = base;
      std::thread th[TP];
      for (int d = 0; d < TP; ++d)
        th[d] = std::thread([&, d]() {
          HIP_CHECK(hipSetDevice(d));
          const hipStream_t st = g_ar[d].stream;
          HIP_CHECK(hipMemcpyAsync(cb[d].ids, hv.data() + base, C * 4, hipMemcpyHostToDevice, st));
          HIP_CHECK(hipMemcpyAsync(cb[d].ple_fp8, hple.data(), (size_t)C * PLE_HEADS * PLE_DIM, hipMemcpyHostToDevice, st));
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
      epoch += 2 * NLAYERS;
      // cross-rank argmax of the last position
      HIP_CHECK(hipSetDevice(0));
      int best = 0; float bestv = -INFINITY;
      for (int dd = 0; dd < TP; ++dd) {
        HIP_CHECK(hipSetDevice(dd));
        int id = 0; float v = 0.f;
        HIP_CHECK(hipMemcpy(&id, d_best_id[dd], 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&v, d_best_val[dd], 4, hipMemcpyDeviceToHost));
        if (v > bestv || (v == bestv && id < best)) { bestv = v; best = id; }
      }
      HIP_CHECK(hipSetDevice(0));
      last = best;
    }
    g_snv_epoch = epoch;  // keep the peer flags strictly increasing across calls
    if (g_snvtime) {
      int arfail = 0;
      HIP_CHECK(hipSetDevice(0));
      HIP_CHECK(hipMemcpyFromSymbol(&arfail, g_ar_fail, sizeof(int)));
      fprintf(stderr, "ARFAIL %d\n", arfail);
      for (auto &kv : g_tprof) fprintf(stderr, "PROF %-14s %9.1f ms\n", kv.first.c_str(), kv.second);
    }
    return last;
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
  g_ctx_v = ctx;
  g_pos = 0; g_pending_tok = 0; g_hist.clear();
  // M3: MTP speculation is greedy-only and needs the locked GV/GC graphs. Capture
  // them once here, before the first request, so the first MTP round does not pay
  // the capture cost in its TTFT. verify_pass()/mtp_chain3() also lazily capture as
  // a fallback. SONIVA_MTP=0 keeps the drafter loaded but routes greedy to the plain
  // decode path (useful as an A/B control arm).
  g_mtp_greedy = !(getenv("SONIVA_MTP") && !strcmp(getenv("SONIVA_MTP"), "0"));
  if (g_mtp_on && g_mtp_greedy) {
    if (GV && !vcap) cap_verify();
    if (GC && !ccap) cap_chain(mtp_chain);
    fprintf(stderr, "MTP: drafter on, greedy speculation on (GV=%d GC=%d chain=%d)\n",
            (int)GV, (int)GC, mtp_chain);
  } else {
    fprintf(stderr, "MTP: speculation off (g_mtp_on=%d SONIVA_MTP=%s)\n",
            (int)g_mtp_on, getenv("SONIVA_MTP") ? getenv("SONIVA_MTP") : "1");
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
    lk.unlock();
    g_rc = 0;
    if (req == SONIVA_REQ_PREFILL) {
      if (nreq <= 0) { g_rc = SONIVA_E_INVALID_ARG; }
      else {
        const bool chunked = !(getenv("SONIVA_PREFILL") && !strcmp(getenv("SONIVA_PREFILL"), "token"));
        g_pos = 0; g_hist.clear();
        hist.assign(rid.begin(), rid.end());
        if (chunked && nreq > 1) g_pending_tok = g_prefill_chunk(rid.data(), nreq);
        else g_pending_tok = g_prefill_token(rid.data(), nreq);
        // M3: seed the M=4 verify pass's PLE conv ring from the prefill's decode ring.
        // Both prefill paths write scr[d].ple_buf (position-indexed normalized PLE,
        // slot = pos % 14); the verify pass reads scr[d].vple_ring. Without this copy
        // the first ~9 verify rounds would read stale conv history from positions
        // before the prompt and the spec output would diverge from the plain decode.
        for (int dd = 0; dd < TP; ++dd) {
          HIP_CHECK(hipSetDevice(dd));
          HIP_CHECK(hipMemcpyAsync(scr[dd].vple_ring, scr[dd].ple_buf,
                                   (size_t)14 * HCH * 2, hipMemcpyDeviceToDevice, g_ar[dd].stream));
          HIP_CHECK(hipStreamSynchronize(g_ar[dd].stream));
        }
        HIP_CHECK(hipSetDevice(0));
        // per-request speculation counters
        g_mtp_rounds = 0; g_mtp_tokens = 0;
        g_mtp_acc[0] = g_mtp_acc[1] = g_mtp_acc[2] = g_mtp_acc[3] = 0;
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
    } else if (req == SONIVA_REQ_STEP) {
      if (!g_prefilled) {
        // step() before prefill() or after reset(): there is no sequence state to
        // decode from, so refuse instead of emitting token 0 from stale state.
        g_rc = SONIVA_E_NO_PREFILL;
      } else if (rcfg.temperature > 0.f) {
        // Sampled: plain single-token decode with the host sampler. MTP is greedy
        // only because the M=4 verify pass yields just the per-row argmax, not the
        // four full logit vectors exact speculative rejection sampling needs.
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
        }
      }
    } else if (req == SONIVA_REQ_RESET) {
      g_reset_fn();
      g_prefilled = false;
    } else if (req == SONIVA_REQ_SHUTDOWN) {
      break;
    }
    {
      std::lock_guard<std::mutex> lk2(g_mu);
      g_req = 0; g_done = true;
    }
    g_cv.notify_all();
  }
  return 0;
}
