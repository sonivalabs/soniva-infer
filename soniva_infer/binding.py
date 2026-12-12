"""ctypes binding for ``libsoniva_infer.so``.

Threading contract (``src/soniva_infer.h``): all ABI calls are synchronous and
must be issued from one thread, because ROCm's ``hipSetDevice`` is thread-local
(``probe_devctx.cpp``).  The library itself runs the engine on an internal
thread; the calling thread only enqueues requests.

This module therefore owns exactly one ``soniva-engine`` worker thread.  Every
ABI call happens there.  ``ctypes.CDLL`` releases the GIL around each foreign
call, so the asyncio event loop keeps ticking while prefill/decode are in
flight; the worker hands tokens back through callbacks that the caller
forwards with ``loop.call_soon_threadsafe``.

Generation loop shape (see ``src/snv_body.inc``)::

    soniva_prefill(ids)          # leaves the first generated token pending
    soniva_step(cfg) -> [toks]   # greedy: one MTP round, 1..4 accepted tokens;
                                 # sampled: one token via the host sampler
    ...                          # repeat until max_tokens / EOS / cancel
    soniva_reset()               # KV / GDN state / rings / history (+ MTP drafter)

``soniva_step`` with ``temperature == 0`` runs the locked MTP speculative round
(K drafter tokens + an M=4 target verify pass, accepting the longest matching
prefix) when the drafter is loaded, and returns 1..4 token ids via ``n_out``.
Any ``temperature > 0`` routes to the plain single-token host sampler: the M=4
verify pass yields only the per-row argmax, not the full logit vectors exact
speculative rejection sampling would need.  The library reseeds its xorshift RNG
on *every* call carrying ``seed != 0``, so the server passes the seed on the
first step only and 0 afterwards.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import logging
import math
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

log = logging.getLogger("soniva.binding")

_DEFAULT_LIB = os.environ.get("SONIVA_LIB", "libsoniva_infer.so")


class EngineError(RuntimeError):
    """A library call failed (non-zero return code) or init failed."""


class SamplingCfg(ctypes.Structure):
    """Mirrors ``soniva_sampling_cfg`` in soniva_infer.h."""

    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("repetition_penalty", ctypes.c_float),
        ("seed", ctypes.c_uint32),
    ]


@dataclass
class GenResult:
    """Outcome + timings of one generation job (all times ``perf_counter`` s).

    ``step_ms`` is the latency of one *round* of ``soniva_step``.  On greedy MTP a
    round emits 1..4 tokens (``round_tokens``); on sampled / plain decode it emits
    exactly one.  ``accepted`` is the number of draft tokens accepted that round
    (``round_tokens - 1``), i.e. the speculative gain.
    """

    token_ids: list[int] = field(default_factory=list)
    step_ms: list[float] = field(default_factory=list)
    round_tokens: list[int] = field(default_factory=list)
    accepted: list[int] = field(default_factory=list)
    t_submit: float = 0.0
    t_job_start: float = 0.0
    t_prefill_start: float = 0.0
    t_prefill_end: float = 0.0
    t_first_token: Optional[float] = None
    t_end: float = 0.0
    cancelled: bool = False
    hit_eos: bool = False
    rc: int = 0

    @property
    def prefill_ms(self) -> float:
        return (self.t_prefill_end - self.t_prefill_start) * 1e3

    @property
    def queue_ms(self) -> float:
        return (self.t_job_start - self.t_submit) * 1e3

    @property
    def ttft_ms(self) -> Optional[float]:
        if self.t_first_token is None:
            return None
        return (self.t_first_token - self.t_submit) * 1e3

    @property
    def decode_ms(self) -> float:
        """Wall time from the first token to the end of the last round."""
        if self.t_first_token is None:
            return 0.0
        return (self.t_end - self.t_first_token) * 1e3


class SonivaEngine:
    """One process, one sequence, one serving thread."""

    def __init__(
        self,
        model_dir: str,
        max_ctx: int = 65536,
        lib_path: Optional[str] = None,
        init_timeout_s: float = 900.0,
    ) -> None:
        self.model_dir = os.path.abspath(model_dir)
        self.max_ctx = int(max_ctx)
        self.lib_path = lib_path or _DEFAULT_LIB

        self._lib = ctypes.CDLL(self.lib_path)
        self._bind_abi()

        self._jobs: "queue.Queue[Optional[tuple]]" = queue.Queue()
        self._ready = threading.Event()
        self._init_rc: Optional[int] = None
        self._init_s = 0.0
        self._thread = threading.Thread(
            target=self._worker, name="soniva-engine", daemon=True
        )
        self._thread.start()

        if not self._ready.wait(timeout=init_timeout_s):
            raise EngineError(f"soniva_init did not finish within {init_timeout_s}s")
        if self._init_rc != 0:
            raise EngineError(f"soniva_init rc={self._init_rc} for {self.model_dir}")
        log.info(
            "engine ready in %.1fs: %s (max_ctx=%d, lib=%s)",
            self._init_s,
            self.version,
            self.ctx,
            self.lib_path,
        )

    # ------------------------------------------------------------------ ABI
    def _bind_abi(self) -> None:
        lib = self._lib
        lib.soniva_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.soniva_init.restype = ctypes.c_int
        lib.soniva_prefill.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        lib.soniva_prefill.restype = ctypes.c_int
        lib.soniva_step.argtypes = [
            ctypes.POINTER(SamplingCfg),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.soniva_step.restype = ctypes.c_int
        # M3 speculation counters (optional: older libraries do not export it)
        try:
            lib.soniva_mtp_stats.argtypes = [ctypes.POINTER(ctypes.c_int32)]
            lib.soniva_mtp_stats.restype = ctypes.c_int
            self._has_mtp_stats = True
        except AttributeError:
            self._has_mtp_stats = False
        lib.soniva_reset.argtypes = []
        lib.soniva_reset.restype = None
        lib.soniva_shutdown.argtypes = []
        lib.soniva_shutdown.restype = None
        lib.soniva_version.argtypes = []
        lib.soniva_version.restype = ctypes.c_char_p
        lib.soniva_pos.argtypes = []
        lib.soniva_pos.restype = ctypes.c_int
        lib.soniva_ctx.argtypes = []
        lib.soniva_ctx.restype = ctypes.c_int
        # Vocabulary bound (optional: libraries before the v0.1 hardening do not
        # export it, in which case the tokenizer's own count is used instead).
        try:
            lib.soniva_vocab.argtypes = []
            lib.soniva_vocab.restype = ctypes.c_int
            self._has_vocab = True
        except AttributeError:
            self._has_vocab = False

    # -------------------------------------------------------------- worker
    def _worker(self) -> None:
        t0 = time.perf_counter()
        try:
            rc = self._lib.soniva_init(self.model_dir.encode(), self.max_ctx)
        except BaseException as exc:  # never leave init hung
            log.exception("soniva_init raised")
            self._init_rc = -99
            self._init_s = time.perf_counter() - t0
            self._ready.set()
            return
        self._init_rc = rc
        self._init_s = time.perf_counter() - t0
        self._ready.set()
        if rc != 0:
            return

        while True:
            job = self._jobs.get()
            if job is None:
                break
            fn, args, fut = job
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                fut.set_result(fn(*args))
            except BaseException as exc:  # surface to the waiting caller
                log.exception("engine job failed")
                fut.set_exception(exc)
        try:
            self._lib.soniva_shutdown()
        except BaseException:
            log.exception("soniva_shutdown raised")

    def _submit(self, fn: Callable, *args) -> concurrent.futures.Future:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._jobs.put((fn, args, fut))
        return fut

    # -------------------------------------------------------------- public
    @property
    def version(self) -> str:
        return self._lib.soniva_version().decode(errors="replace")

    @property
    def pos(self) -> int:
        return int(self._lib.soniva_pos())

    @property
    def ctx(self) -> int:
        return int(self._lib.soniva_ctx())

    @property
    def vocab(self) -> int:
        """Vocabulary size from the library, or 0 when it does not export it."""
        if not getattr(self, "_has_vocab", False):
            return 0
        return int(self._lib.soniva_vocab())

    @property
    def init_s(self) -> float:
        return self._init_s

    def reset(self) -> concurrent.futures.Future:
        return self._submit(self._lib.soniva_reset)

    def prefill(self, ids: Sequence[int]) -> concurrent.futures.Future:
        return self._submit(self._do_prefill, list(ids))

    def step(self, cfg: SamplingCfg) -> concurrent.futures.Future:
        return self._submit(self._do_step, cfg)

    def generate(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        seed: int = 0,
        eos_ids: Sequence[int] = (),
        cancel: Optional[threading.Event] = None,
        on_token: Optional[Callable[[int, int, float], None]] = None,
        on_end: Optional[Callable[[GenResult], None]] = None,
    ) -> concurrent.futures.Future:
        """Queue a full prefill+decode job on the serving thread.

        ``on_token(tid, index, t_perf_counter)`` and ``on_end(result)`` are
        invoked *on the serving thread*; forward them to the event loop with
        ``loop.call_soon_threadsafe`` and do nothing expensive inside.
        """
        t_submit = time.perf_counter()
        return self._submit(
            self._do_generate,
            list(prompt_ids),
            int(max_tokens),
            float(temperature),
            float(top_p),
            int(top_k),
            float(repetition_penalty),
            int(seed),
            tuple(int(x) for x in eos_ids),
            cancel,
            on_token,
            on_end,
            t_submit,
        )

    def close(self) -> None:
        self._jobs.put(None)
        self._thread.join(timeout=120.0)

    # -------------------------------------------------------- worker bodies
    def _do_prefill(self, ids: list[int]) -> int:
        arr = (ctypes.c_int32 * len(ids))(*ids)
        rc = self._lib.soniva_prefill(arr, len(ids))
        if rc != 0:
            raise EngineError(f"soniva_prefill rc={rc} (n={len(ids)})")
        return rc

    def _do_step(self, cfg: SamplingCfg) -> list[int]:
        out = (ctypes.c_int32 * 4)()
        n_out = ctypes.c_int(0)
        rc = self._lib.soniva_step(ctypes.byref(cfg), out, ctypes.byref(n_out))
        if rc != 0:
            raise EngineError(f"soniva_step rc={rc}")
        n = int(n_out.value)
        return [int(out[i]) for i in range(n)]

    def mtp_stats(self) -> Optional[dict]:
        """Per-request speculation counters (rounds, tokens, accept histogram)."""
        if not getattr(self, "_has_mtp_stats", False):
            return None
        out = (ctypes.c_int32 * 6)()
        if self._lib.soniva_mtp_stats(out) != 0:
            return None
        rounds, tokens = int(out[0]), int(out[1])
        acc = [int(out[2]), int(out[3]), int(out[4]), int(out[5])]
        return {
            "rounds": rounds,
            "tokens": tokens,
            "accept_hist": acc,
            "tokens_per_round": (tokens / rounds) if rounds else 0.0,
            "accepted_per_round": (
                (acc[1] + 2 * acc[2] + 3 * acc[3]) / rounds
            ) if rounds else 0.0,
        }

    def _do_generate(
        self,
        ids: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        seed: int,
        eos_ids: tuple[int, ...],
        cancel: Optional[threading.Event],
        on_token: Optional[Callable[[int, int, float], None]],
        on_end: Optional[Callable[[GenResult], None]],
        t_submit: float,
    ) -> GenResult:
        res = GenResult(t_submit=t_submit, t_job_start=time.perf_counter())
        try:
            if not ids:
                raise EngineError("empty prompt")
            ctx = self.ctx
            if len(ids) >= ctx:
                raise EngineError(
                    f"prompt of {len(ids)} tokens does not fit ctx={ctx} "
                    "(at least one output token must fit)"
                )
            room = ctx - len(ids)
            if max_tokens < 1 or max_tokens > room:
                raise EngineError(
                    f"max_tokens={max_tokens} outside [1, {room}] for ctx={ctx}"
                )
            vocab = self.vocab
            if vocab > 0:
                for t in ids:
                    if t < 0 or t >= vocab:
                        raise EngineError(f"token id {t} outside [0, {vocab})")
            if not math.isfinite(temperature) or temperature < 0.0:
                raise EngineError(f"temperature={temperature} must be finite and >= 0")
            if not math.isfinite(top_p) or not (0.0 <= top_p <= 1.0):
                raise EngineError(f"top_p={top_p} must be finite and in [0, 1]")
            if top_k < 0:
                raise EngineError(f"top_k={top_k} must be >= 0")
            if not math.isfinite(repetition_penalty) or repetition_penalty <= 0.0:
                raise EngineError(
                    f"repetition_penalty={repetition_penalty} must be finite and > 0"
                )
            arr = (ctypes.c_int32 * len(ids))(*ids)
            res.t_prefill_start = time.perf_counter()
            rc = self._lib.soniva_prefill(arr, len(ids))
            res.t_prefill_end = time.perf_counter()
            if rc != 0:
                raise EngineError(f"soniva_prefill rc={rc} (n={len(ids)})")

            out = (ctypes.c_int32 * 4)()
            n_out = ctypes.c_int(0)
            i = 0
            while len(res.token_ids) < max_tokens:
                if cancel is not None and cancel.is_set():
                    res.cancelled = True
                    break
                cfg = SamplingCfg(
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    seed=seed if i == 0 else 0,
                )
                t0 = time.perf_counter()
                rc = self._lib.soniva_step(
                    ctypes.byref(cfg), out, ctypes.byref(n_out)
                )
                t1 = time.perf_counter()
                if rc != 0:
                    raise EngineError(f"soniva_step rc={rc} (round {i})")
                n = int(n_out.value)
                res.step_ms.append((t1 - t0) * 1e3)
                res.round_tokens.append(n)
                res.accepted.append(max(0, n - 1))
                if res.t_first_token is None:
                    res.t_first_token = t1
                res.t_end = t1
                i += 1
                stop_round = False
                # Emit every token the round returned. Stop exactly at EOS or once
                # max_tokens is reached; the tokens after that point in the round are
                # dropped (the engine has advanced past them, but reset() clears state
                # before the next request, so the extra KV is never read).
                for r in range(n):
                    tok = int(out[r])
                    res.token_ids.append(tok)
                    if on_token is not None:
                        try:
                            on_token(tok, len(res.token_ids) - 1, t1)
                        except Exception:  # a broken consumer must not kill decode
                            log.exception("on_token callback failed")
                    if tok in eos_ids:
                        res.hit_eos = True
                        stop_round = True
                        break
                    if len(res.token_ids) >= max_tokens:
                        stop_round = True
                        break
                if stop_round:
                    break
            res.rc = 0
            return res
        except BaseException as exc:
            res.rc = -1
            raise exc
        finally:
            # Always clear KV / GDN state / rings / history, even on cancel or
            # exception: the next request must start from position 0.
            try:
                self._lib.soniva_reset()
            except BaseException:
                log.exception("soniva_reset after generation raised")
            if on_end is not None:
                try:
                    on_end(res)
                except Exception:
                    log.exception("on_end callback failed")


def load_sampling(
    temperature: Optional[float],
    top_p: Optional[float],
    top_k: Optional[int],
    repetition_penalty: Optional[float],
) -> tuple[float, float, int, float]:
    """Normalise OpenAI-style params into the library's greedy/non-greedy split.

    Rejects non-finite values and out-of-domain parameters with ``ValueError``;
    the C ABI rejects the same set, so nothing invalid reaches ``soniva_step``.
    """

    def _num(name: str, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        try:
            f = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a number") from exc
        if not math.isfinite(f):
            raise ValueError(f"{name} must be finite")
        return f

    t = _num("temperature", temperature)
    p = _num("top_p", top_p)
    rp = _num("repetition_penalty", repetition_penalty)
    if top_k is None:
        k = 0
    else:
        try:
            k = int(top_k)
        except (TypeError, ValueError) as exc:
            raise ValueError("top_k must be an integer") from exc
        if k < 0:
            raise ValueError("top_k must be >= 0")

    t = 0.0 if t is None else max(0.0, t)
    p = 1.0 if p is None else min(1.0, max(0.0, p))
    if rp is None:
        rp = 1.0
    elif rp <= 0.0:
        raise ValueError("repetition_penalty must be > 0")
    if t <= 0.0:
        # greedy: the locked device argmax path; other knobs are inert.
        return 0.0, 1.0, 0, 1.0
    return t, p, k, rp
