/* soniva_infer.h — C ABI for libsoniva_infer (soniva-infer serving runtime).
 *
 * Generated library: src/libsoniva.hip, built with
 *   hipcc -O3 -std=c++17 --offload-arch=gfx1201 -fPIC -shared libsoniva.hip -o libsoniva_infer.so
 * The locked engine source (tp4_engine_fp8s.hip, sha 14538a1d…) is never edited;
 * src/make_libsoniva.py performs the surgery and asserts on exact source strings.
 *
 * Threading: one sequence per process. All calls are synchronous and must come
 * from the same thread. The decode path is the locked HIP-graph replay.
 */
#ifndef SONIVA_INFER_H
#define SONIVA_INFER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Return codes. Every entry point validates its arguments before touching the
 * engine; a negative return is always a caller error, never a crash. */
#define SONIVA_OK 0
#define SONIVA_E_NOT_READY (-1)      /* init not finished / engine failed */
#define SONIVA_E_INVALID_ARG (-2)    /* NULL pointer, bad token id, bad cfg */
#define SONIVA_E_CTX_OVERFLOW (-3)   /* prompt or decode would exceed ctx */
#define SONIVA_E_NO_PREFILL (-4)     /* step() before prefill() (or after reset) */
#define SONIVA_E_INTERNAL (-5)       /* library invariant violated */
#define SONIVA_E_CANCELLED (-6)      /* cooperative cancel aborted the call */
#define SONIVA_E_NO_SESSION (-7)     /* unknown / destroyed session handle */
#define SONIVA_E_TOO_MANY_SESSIONS (-8) /* session table full */
#define SONIVA_E_NOT_BOUND (-9)      /* session call without a bound session */
#define SONIVA_E_AR_TIMEOUT (-10)    /* cross-rank AllReduce spin limit expired:
                                       * the request was aborted and its state
                                       * reset instead of continuing with a
                                       * corrupt sum / wedging a rank */

/* Sampling configuration. All-zero / temp==0 means greedy: the locked
 * device-side argmax path is used unchanged. */
typedef struct {
  float temperature;        /* 0 => greedy (device argmax) */
  float top_p;              /* 1.0 => disabled */
  int32_t top_k;            /* 0 => disabled */
  float repetition_penalty; /* 1.0 => disabled, applied over the last 256 tokens */
  uint32_t seed;            /* 0 => fixed default stream */
} soniva_sampling_cfg;

/* Load the checkpoint and build the HIP graphs. max_ctx <= 0 or > 262144 => 65536.
 * The model's native window is 262144 tokens (config max_position_embeddings).
 * Returns 0 on success, negative on failure. */
int soniva_init(const char *model_dir, int max_ctx);

/* Feed n_tokens prompt ids. Chunked prefill unless SONIVA_PREFILL=token.
 * Leaves the first generated token pending in the sampler.
 * Validates: ids != NULL, 0 < n_tokens <= ctx, and every id in [0, vocab).
 * Returns 0 on success, SONIVA_E_INVALID_ARG / SONIVA_E_CTX_OVERFLOW / SONIVA_E_NOT_READY. */
int soniva_prefill(const int32_t *ids, int n_tokens);

/* Sample from the current position's logits, emit the token(s), then advance
 * the model by the emitted tokens. Greedy (temperature == 0) with the MTP
 * drafter loaded runs one speculative round (K=3 drafts + an M=4 target verify)
 * and writes 1..4 accepted token ids. Sampled requests (temperature > 0) run
 * exact speculative rejection sampling against the same M=4 verify logits when
 * the drafter is loaded: draft tokens are sampled from the drafter distribution
 * q, accepted with probability min(1, p(x)/q(x)), and the first rejection draws
 * from norm(max(0, p - q)) — the emitted token distribution is exactly the
 * target distribution p for any draft distribution q (Leviathan et al. 2023).
 * The request's temperature, top_p, top_k and repetition penalty apply to both
 * p and q; one 1..4-token round is returned per call. Set the environment
 * variable SONIVA_SPEC_SAMPLED=0 to force the plain M=1 host sampler (A/B
 * control arm). Greedy and sampled decode both advance by the emitted tokens
 * and roll back with soniva_step_rewind(keep) if the caller keeps fewer.
 * Returns the count via n_out; out_tokens must hold at least 4 int32. Returns 0
 * on success.
 *
 * Validates: cfg / out_tokens / n_out != NULL, cfg fields finite and in range
 * (temperature >= 0, 0 <= top_p <= 1, top_k >= 0, repetition_penalty > 0), and
 * that a prefill happened. Returns SONIVA_E_INVALID_ARG, SONIVA_E_NO_PREFILL or
 * SONIVA_E_CTX_OVERFLOW; never writes past out_tokens[3]. */
int soniva_step(const soniva_sampling_cfg *cfg, int32_t *out_tokens, int *n_out);

/* M3: per-request speculation counters. out must hold 6 int32:
 *   out[0] rounds, out[1] tokens emitted, out[2..5] accept histogram a=0..3.
 * Reset at prefill. */
int soniva_mtp_stats(int32_t *out);

/* Reset sequence state (KV length, GDN state, conv/PLE rings, history). */
void soniva_reset(void);

/* Release device memory. */
void soniva_shutdown(void);

/* Introspection. */
const char *soniva_version(void);
int soniva_pos(void);
int soniva_ctx(void);
/* Vocabulary size; valid token ids are 0 <= id < soniva_vocab(). */
int soniva_vocab(void);

/* ------------------------------------------------------------------ v0.2 sessions
 *
 * A session is one user's conversation state: target KV, drafter KV, the GDN
 * recurrent state, the conv/PLE rings, the decode residual carriers and the
 * token history.  Exactly one session occupies the graph-captured VRAM working
 * set at a time (the "hot" session); every other session lives in pinned host
 * RAM and is copied in on bind.
 *
 * Handle semantics: soniva_session_create(key) is idempotent per key and
 * returns a handle >= 0, or a negative SONIVA_E_* code.  Handles are stable
 * until soniva_session_destroy().  The library starts with one session bound
 * ("default"), so the legacy prefill/step/reset calls keep working unchanged.
 */

/* Create or look up the session for `key` (a user id / API-key hash). */
int64_t soniva_session_create(const char *key);

/* Drop a session and free its host buffers.  Offloads first when it is hot. */
int soniva_session_destroy(int64_t h);

/* Make `h` the hot session.  Offloads the previously hot session and restores
 * `h` (KV rows 0..pos, drafter KV, fixed GDN/PLE state).  `swapped` is set to 1
 * when a swap happened.  Returns SONIVA_OK / SONIVA_E_NO_SESSION. */
int soniva_session_bind(int64_t h, int *swapped);

/* Explicit state moves; bind() is the normal path. */
int soniva_session_offload(int64_t h);
int soniva_session_restore(int64_t h);

/* Forget a session's conversation state (cold start); keeps the handle. */
int soniva_session_reset(int64_t h);

/* out[0]=pos, out[1]=hist_len, out[2]=host_kv_bytes, out[3]=host_fixed_bytes,
 * out[4]=swaps, out[5]=last_swap_us, out[6]=bound(0/1), out[7]=last_used_ms.
 * `out` must hold 8 int64. */
int soniva_session_stats(int64_t h, int64_t *out);

/* Handles ordered least-recently-used first; returns the count written. */
int soniva_session_lru(int64_t *out, int max);

/* Prefill `ids[0..n)` into the bound session, reusing the longest common prefix
 * with the session's stored history.  `reused` receives the number of tokens
 * served from cache and `prefilled` the number actually prefilled.  A prompt
 * that is not an extension of the stored history triggers a cold prefill
 * (reused == 0).  Requires a bound session. */
int soniva_prefill_delta(const int32_t *ids, int n, int *reused, int *prefilled);

/* After a greedy MTP round that emitted more tokens than the caller will use
 * (max_tokens reached or EOS hit mid-round), tell the engine to keep only the
 * first `keep` of them.  The state is rolled back to that position, so the
 * session's stored history matches exactly what the client saw and the next
 * turn's prompt is a true prefix extension.  `keep` must be in [1, n_out] of the
 * last step; the MTP verify pass is position-indexed (KV, GDN ring, conv rings),
 * so a rollback needs no copy-back.
 * Returns SONIVA_OK, SONIVA_E_INVALID_ARG or SONIVA_E_INTERNAL. */
int soniva_step_rewind(int keep);

/* Cooperative cancellation: aborts an in-flight prefill at the next chunk
 * boundary (~1 chunk = 256 tokens).  A cancelled prefill invalidates the
 * session's state (it is reset), so the caller must re-prefill.  Cleared at the
 * start of every prefill. */
int soniva_cancel(void);

/* ------------------------------------------------------------------ v0.2b slices
 * Resumable prefill for interleaving: begin() sets up the run for the bound
 * session (prefix match + score buffers), slice(budget) runs one chunk of at
 * most min(budget, 256) tokens and reports `done`.  The session may be swapped
 * out mid-run and restored later; the run continues from where it stopped.
 */
int soniva_prefill_begin(const int32_t *ids, int n, int *reused, int *prefilled);
int soniva_prefill_slice(int budget, int *done, int *prefilled);

/* ------------------------------------------------------------------ v0.2b FP8 pool
 *
 * Session state lives in VRAM.  KV (24 target tensors + the drafter's 2) is
 * stored E4M3 with one fp32 scale per (token, tensor) row in a lazily grown
 * per-session device region; the fixed GDN/PLE/residual state is a per-session
 * device block.  Both swap directions are D2D, so a bind does not cross PCIe.
 * The decode path still reads the graph-captured bf16 working set, so the pool
 * is a storage format: bind-out quantises, bind-in dequantises.
 *
 * Capacity is SONIVA_KV_POOL_GB GiB/card (default 5.0) across all sessions.
 */
/* Per-rank bytes committed (KV payload + scales + fixed blocks). */
int64_t soniva_pool_committed(void);
/* Per-rank budget in bytes (SONIVA_KV_POOL_GB, default 5 GiB). */
int64_t soniva_pool_budget(void);
/* Sum of every session's KV capacity in tokens. */
int64_t soniva_pool_tokens(void);

/* Debug: copy the last position's logits of rank 0 (VOCAB/4 = 62080 floats).
 * Used by the FP8 round-trip fidelity probe. Returns the count written. */
int soniva_last_logits(float *out, int max_n);

/* Debug: one KV row of rank 0 from the bf16 working set (t = tensor index in
 * pool order, token = row).  `out` holds HD uint16 bf16 values. */
int soniva_debug_kv_row(int t, int token, uint16_t *out, int max_n);

/* Debug: one KV row of session `h` from its FP8 pool region: HD E4M3 bytes into
 * `out` and the row's fp32 scale into `scale`.  Caller dequantises. */
int soniva_debug_pool_row(int64_t h, int t, int token, uint8_t *out, float *scale);

#ifdef __cplusplus
}
#endif

#endif /* SONIVA_INFER_H */
