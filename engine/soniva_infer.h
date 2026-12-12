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

/* Sampling configuration. All-zero / temp==0 means greedy: the locked
 * device-side argmax path is used unchanged. */
typedef struct {
  float temperature;        /* 0 => greedy (device argmax) */
  float top_p;              /* 1.0 => disabled */
  int32_t top_k;            /* 0 => disabled */
  float repetition_penalty; /* 1.0 => disabled, applied over the last 256 tokens */
  uint32_t seed;            /* 0 => fixed default stream */
} soniva_sampling_cfg;

/* Load the checkpoint and build the HIP graphs. max_ctx <= 0 or > 65536 => 65536.
 * Returns 0 on success, negative on failure. */
int soniva_init(const char *model_dir, int max_ctx);

/* Feed n_tokens prompt ids. Chunked prefill unless SONIVA_PREFILL=token.
 * Leaves the first generated token pending in the sampler.
 * Validates: ids != NULL, 0 < n_tokens <= ctx, and every id in [0, vocab).
 * Returns 0 on success, SONIVA_E_INVALID_ARG / SONIVA_E_CTX_OVERFLOW / SONIVA_E_NOT_READY. */
int soniva_prefill(const int32_t *ids, int n_tokens);

/* Sample from the current position's logits, emit the token(s), then advance
 * the model by the emitted tokens. On greedy (temperature == 0) with the MTP
 * drafter loaded this runs one speculative round (K=3 drafts + an M=4 target
 * verify) and writes 1..4 accepted token ids; on sampled requests it emits one
 * token via the host sampler. Returns the count via n_out; out_tokens must hold
 * at least 4 int32. Returns 0 on success.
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

#ifdef __cplusplus
}
#endif

#endif /* SONIVA_INFER_H */
