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
    soniva_step(cfg) -> [toks]   # one speculative round: 1..4 accepted tokens
                                 # (greedy: argmax accepts; temp>0: exact
                                 #  rejection sampling; SONIVA_SPEC_SAMPLED=0
                                 #  forces the plain M=1 host sampler)
    ...                          # repeat until max_tokens / EOS / cancel
    soniva_reset()               # KV / GDN state / rings / history (+ MTP drafter)

``soniva_step`` runs the locked MTP speculative round (K drafter tokens + an M=4
target verify pass) for greedy requests, accepting the longest matching draft
prefix, and runs exact speculative rejection sampling for ``temperature > 0``:
the drafter token is drawn from q, accepted with probability min(1, p(x)/q(x)),
and the first rejection draws from norm(max(0, p - q)), so the emitted tokens
follow the target distribution exactly.  The library reseeds its xorshift RNG
on *every* call carrying ``seed != 0``, so the server passes the seed on the
first step only and 0 afterwards; one stream drives the pending/draft/accept/
residual draws of a sampled round.  ``SONIVA_SPEC_SAMPLED=0`` routes sampled
requests to the plain single-token host-sampler path (A/B control arm).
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

# Tokens per prefill slice when more than one request is active.  A slice bounds
# how long another user's decode waits: measured 265 ms of inter-round interval at
# slice 64 and 454 ms at slice 128, against 2.9 ms/token of uninterleaved prefill.
SLICE_TOK = max(1, int(os.environ.get("SONIVA_SLICE_TOK", "64")))

# C ABI return codes (soniva_infer.h)
E_CANCELLED = -6
E_NO_SESSION = -7
E_TOO_MANY_SESSIONS = -8
E_NOT_BOUND = -9
E_AR_TIMEOUT = -10   # cross-rank AllReduce spin limit expired (request aborted)

# soniva_session_stats() layout
STAT_POS, STAT_HIST, STAT_KV_BYTES, STAT_FIXED_BYTES = 0, 1, 2, 3
STAT_SWAPS, STAT_SWAP_US, STAT_BOUND, STAT_LAST_USED = 4, 5, 6, 7
STAT_ALLOC_US = 8
STAT_KV_US = 9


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

    v0.2 session fields: ``session`` (handle), ``reused_tokens`` (prompt prefix
    served from the session cache), ``prefill_delta_tokens`` (tokens actually
    prefilled), ``swap``/``swap_ms`` (a VRAM↔host state swap happened).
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
    error: Optional[str] = None   # set when the engine thread raised (rc != 0)
    session: Optional[int] = None
    reused_tokens: int = 0
    prefill_delta_tokens: int = 0
    swap: bool = False
    swap_ms: float = 0.0
    session_kv_bytes: int = 0
    session_fixed_bytes: int = 0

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


@dataclass
class _Job:
    """One generation request in the scheduler."""

    ids: list[int]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    seed: int
    eos_ids: tuple[int, ...]
    cancel: Optional[threading.Event]
    on_token: Optional[Callable[[int, int, float], None]]
    on_end: Optional[Callable[[GenResult], None]]
    t_submit: float
    session_key: Optional[str]
    # Backlog #7: invoked once per verify round with the kept token ids (1..4)
    # and the round timestamp, so the serving layer can batch one SSE frame.
    on_round: Optional[Callable[[list[int], float], None]] = None
    state: str = "new"          # new -> prefill -> decode -> done
    handle: Optional[int] = None
    prefilled_abs: int = 0
    rounds: int = 0
    error: Optional[str] = None
    res: GenResult = field(default_factory=GenResult)
    fut: concurrent.futures.Future = field(default_factory=concurrent.futures.Future)
    _arr: object = None


class SonivaEngine:
    """One process, one sequence, one serving thread."""

    # Backlog #7: this engine reports round boundaries via on_round(tokens, ts)
    # (the serving layer checks the attribute to stay compatible with stubs).
    round_callbacks = True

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
        self._active: list[_Job] = []
        self._stop = threading.Event()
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
        # v0.2 session API (optional: a v0.1 library does not export it, in which
        # case the server falls back to the single-stream reset-per-request path).
        try:
            lib.soniva_session_create.argtypes = [ctypes.c_char_p]
            lib.soniva_session_create.restype = ctypes.c_int64
            lib.soniva_session_bind.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int)]
            lib.soniva_session_bind.restype = ctypes.c_int
            lib.soniva_session_offload.argtypes = [ctypes.c_int64]
            lib.soniva_session_offload.restype = ctypes.c_int
            lib.soniva_session_restore.argtypes = [ctypes.c_int64]
            lib.soniva_session_restore.restype = ctypes.c_int
            lib.soniva_session_reset.argtypes = [ctypes.c_int64]
            lib.soniva_session_reset.restype = ctypes.c_int
            lib.soniva_session_destroy.argtypes = [ctypes.c_int64]
            lib.soniva_session_destroy.restype = ctypes.c_int
            lib.soniva_session_stats.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int64)]
            lib.soniva_session_stats.restype = ctypes.c_int
            lib.soniva_session_lru.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int]
            lib.soniva_session_lru.restype = ctypes.c_int
            lib.soniva_prefill_delta.argtypes = [
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.soniva_prefill_delta.restype = ctypes.c_int
            lib.soniva_cancel.argtypes = []
            lib.soniva_cancel.restype = ctypes.c_int
            lib.soniva_step_rewind.argtypes = [ctypes.c_int]
            lib.soniva_step_rewind.restype = ctypes.c_int
            lib.soniva_prefill_begin.argtypes = [
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.soniva_prefill_begin.restype = ctypes.c_int
            lib.soniva_prefill_slice.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.soniva_prefill_slice.restype = ctypes.c_int
            self._has_sessions = True
            self._has_slices = True
            try:
                lib.soniva_pool_committed.restype = ctypes.c_int64
                lib.soniva_pool_budget.restype = ctypes.c_int64
                lib.soniva_pool_tokens.restype = ctypes.c_int64
                self._has_pool = True
            except AttributeError:
                self._has_pool = False
        except AttributeError:
            self._has_sessions = False
            self._has_slices = False
            self._has_pool = False

    # -------------------------------------------------------------- worker
    def _worker(self) -> None:
        """Own the engine thread: init, then run the request scheduler.

        Every ABI call happens here (ROCm's hipSetDevice is thread-local), and
        the scheduler is the only thing that decides what runs next, so the
        library sees one consistent sequence of calls.
        """
        t0 = time.perf_counter()
        try:
            rc = self._lib.soniva_init(self.model_dir.encode(), self.max_ctx)
        except BaseException:  # never leave init hung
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

        while not self._stop.is_set():
            self._poll_jobs(0.0 if self._active else 0.2)
            if self._active:
                self._schedule()
        self._poll_jobs(0.0)
        try:
            self._lib.soniva_shutdown()
        except BaseException:
            log.exception("soniva_shutdown raised")

    def _poll_jobs(self, timeout: float) -> None:
        """Drain queued work: ABI calls run inline, generation jobs go active."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                item = self._jobs.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                return
            if item is None:
                self._stop.set()
                return
            if item[0] == "abi":
                fn, args, fut = item[1], item[2], item[3]
                if not fut.set_running_or_notify_cancel():
                    continue
                try:
                    fut.set_result(fn(*args))
                except BaseException as exc:
                    fut.set_exception(exc)
            else:
                self._active.append(item[1])

    def _submit(self, fn: Callable, *args) -> concurrent.futures.Future:
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._jobs.put(("abi", fn, args, fut))
        return fut

    # ---------------------------------------------------------- scheduler
    def _schedule(self) -> None:
        """One pass: start at most one new job, then give every active job one
        unit of work (a prefill slice or one decode round)."""
        if not self._active:
            return
        exclusive = len(self._active) == 1

        for job in self._active:
            if job.state == "new":
                self._guard(job, lambda j=job: self._start(j))
                break

        prefill_jobs = [j for j in self._active if j.state == "prefill"]
        decode_jobs = [j for j in self._active if j.state == "decode"]
        for job in prefill_jobs:
            self._guard(job, lambda j=job: self._prefill(j, exclusive))
        for job in decode_jobs:
            self._guard(job, lambda j=job: self._decode(j))

        self._active = [j for j in self._active if j.state != "done"]

    def _guard(self, job: "_Job", fn: Callable) -> None:
        try:
            fn()
        except EngineError as exc:
            job.res.rc = -1
            job.error = str(exc)
            job.res.error = job.error
            log.warning("job %s failed: %s", job.session_key, exc)
            self._finish(job)
        except BaseException as exc:  # a library crash must not take the scheduler down
            job.res.rc = -1
            job.error = f"{type(exc).__name__}: {exc}"
            job.res.error = job.error
            log.exception("job %s raised", job.session_key)
            self._finish(job)

    def _bind(self, job: "_Job") -> None:
        assert job.handle is not None
        sw = ctypes.c_int(0)
        rc = self._lib.soniva_session_bind(ctypes.c_int64(job.handle), ctypes.byref(sw))
        if rc != 0:
            raise EngineError(f"soniva_session_bind rc={rc} handle={job.handle}")

    def _start(self, job: "_Job") -> None:
        if job.cancel is not None and job.cancel.is_set():
            job.res.cancelled = True
            self._finish(job)
            return
        key = (job.session_key or "anon").encode("utf-8")
        h = int(self._lib.soniva_session_create(key))
        if h < 0:
            raise EngineError(f"soniva_session_create rc={h}")
        job.handle = h
        job.res.session = h
        job.res.t_job_start = time.perf_counter()
        sw = ctypes.c_int(0)
        rc = self._lib.soniva_session_bind(ctypes.c_int64(h), ctypes.byref(sw))
        if rc != 0:
            raise EngineError(f"soniva_session_bind rc={rc} handle={h}")
        job.res.swap = bool(sw.value)
        if job.res.swap:
            st = self._session_stats_now(h)
            job.res.swap_ms = st["swap_us"] / 1000.0
            job.res.session_kv_bytes = st["kv_bytes"]
            job.res.session_fixed_bytes = st["fixed_bytes"]

        job._arr = (ctypes.c_int32 * len(job.ids))(*job.ids)
        reused = ctypes.c_int(0)
        prefilled = ctypes.c_int(0)
        job.res.t_prefill_start = time.perf_counter()
        rc = self._lib.soniva_prefill_begin(
            job._arr, len(job.ids), ctypes.byref(reused), ctypes.byref(prefilled)
        )
        if rc == E_CANCELLED:
            job.res.cancelled = True
            self._finish(job)
            return
        if rc != 0:
            raise EngineError(f"soniva_prefill_begin rc={rc} (n={len(job.ids)})")
        job.res.reused_tokens = int(reused.value)
        state, prefilled_abs, delta = _prefill_state(
            int(reused.value), int(prefilled.value), len(job.ids)
        )
        job.prefilled_abs = prefilled_abs
        if state == "decode":
            job.res.t_prefill_end = time.perf_counter()
            job.res.prefill_delta_tokens = delta
            job.state = "decode"
        else:
            job.state = "prefill"

    def _prefill(self, job: "_Job", exclusive: bool) -> None:
        self._bind(job)
        done = ctypes.c_int(0)
        pf = ctypes.c_int(0)
        budget = 256 if exclusive else SLICE_TOK
        while True:
            if job.cancel is not None and job.cancel.is_set():
                # Raise the library's cooperative flag immediately before THIS
                # job's own slice.  The engine consumes and clears the flag at
                # the next chunk boundary (prun_step), so even under concurrent
                # prefills it can only cancel this run — never another session's
                # slice — and no stale flag survives a completed chunk.
                self._lib.soniva_cancel()
            rc = self._lib.soniva_prefill_slice(budget, ctypes.byref(done), ctypes.byref(pf))
            if rc == E_CANCELLED:
                # Client disconnect mid-prefill: the engine aborted at the chunk
                # boundary, dropped the resumable run and reset the session's
                # partial KV/GDN state.  Record how far it got, finish now.
                job.res.cancelled = True
                job.res.prefill_delta_tokens = max(0, int(pf.value) - job.res.reused_tokens)
                job.res.t_prefill_end = time.perf_counter()
                self._finish(job)
                return
            if rc == E_AR_TIMEOUT:
                raise EngineError(
                    "soniva_prefill_slice rc=-10 (AR_SPIN_LIMIT expired: "
                    "cross-rank AllReduce spin timeout)"
                )
            if rc != 0:
                raise EngineError(f"soniva_prefill_slice rc={rc}")
            job.prefilled_abs = int(pf.value)
            if done.value:
                job.res.t_prefill_end = time.perf_counter()
                job.res.prefill_delta_tokens = job.prefilled_abs - job.res.reused_tokens
                job.state = "decode"
                return
            if not exclusive:
                return

    def _decode(self, job: "_Job") -> None:
        if job.cancel is not None and job.cancel.is_set():
            # The library's cooperative cancel (`soniva_cancel`) only reaches
            # PREFILL_SLICE / prefill requests — SONIVA_REQ_STEP never checks the
            # flag.  A client that disconnected during decode therefore used to
            # leave the job decoding to max_tokens/EOS on the GPU with nobody
            # listening (observed 2026-12-17: orphaned `active_jobs: 1` at 100 %).
            # Stop at the round boundary instead.
            job.res.cancelled = True
            job.res.t_end = time.perf_counter()
            self._finish(job)
            return
        self._bind(job)
        cfg = SamplingCfg(
            temperature=job.temperature,
            top_p=job.top_p,
            top_k=job.top_k,
            repetition_penalty=job.repetition_penalty,
            seed=job.seed if job.rounds == 0 else 0,
        )
        out = (ctypes.c_int32 * 4)()
        n_out = ctypes.c_int(0)
        t0 = time.perf_counter()
        rc = self._lib.soniva_step(ctypes.byref(cfg), out, ctypes.byref(n_out))
        t1 = time.perf_counter()
        if rc != 0:
            if rc == E_AR_TIMEOUT:
                raise EngineError(
                    f"soniva_step rc=-10 (round {job.rounds}: AR_SPIN_LIMIT expired, "
                    "cross-rank AllReduce spin timeout)"
                )
            raise EngineError(f"soniva_step rc={rc} (round {job.rounds})")
        n = int(n_out.value)
        job.rounds += 1
        job.res.step_ms.append((t1 - t0) * 1e3)
        job.res.round_tokens.append(n)
        job.res.accepted.append(max(0, n - 1))
        if job.res.t_first_token is None:
            job.res.t_first_token = t1
        job.res.t_end = t1

        stop = False
        kept = 0
        round_toks: list[int] = []
        for r in range(n):
            tok = int(out[r])
            job.res.token_ids.append(tok)
            kept += 1
            round_toks.append(tok)
            if job.on_token is not None:
                try:
                    job.on_token(tok, len(job.res.token_ids) - 1, t1)
                except Exception:
                    log.exception("on_token callback failed")
            if tok in job.eos_ids:
                job.res.hit_eos = True
                stop = True
                break
            if len(job.res.token_ids) >= job.max_tokens:
                stop = True
                break
        if job.on_round is not None and round_toks:
            # Backlog #7: one callback per verify round with the kept ids of this
            # round (an EOS / max_tokens cut keeps only the tokens actually
            # committed; the rewound tail is not reported).
            try:
                job.on_round(list(round_toks), t1)
            except Exception:
                log.exception("on_round callback failed")
        if stop:
            if kept < n and self.has_sessions:
                rc = self._lib.soniva_step_rewind(kept)
                if rc != 0:
                    log.warning("soniva_step_rewind(%d) rc=%d", kept, rc)
            self._finish(job)
            return
        if job.cancel is not None and job.cancel.is_set():
            # Disconnect / stop-string hit mid-decode: stop before the next round.
            job.res.cancelled = True
            self._finish(job)

    def _finish(self, job: "_Job") -> None:
        job.state = "done"
        if job.on_end is not None:
            try:
                job.on_end(job.res)
            except Exception:
                log.exception("on_end callback failed")
        if not job.fut.done():
            job.fut.set_result(job.res)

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

    @property
    def has_sessions(self) -> bool:
        return getattr(self, "_has_sessions", False)

    @property
    def active_jobs(self) -> int:
        return len(self._active)

    def pool_stats(self) -> Optional[dict]:
        if not getattr(self, "_has_pool", False):
            return None
        return {
            "committed_bytes": int(self._lib.soniva_pool_committed()),
            "budget_bytes": int(self._lib.soniva_pool_budget()),
            "tokens": int(self._lib.soniva_pool_tokens()),
        }

    def cancel(self) -> None:
        """Cooperative cancel: aborts the in-flight prefill at the next chunk.

        Safe to call from any thread.  The flag is global to the library, so the
        scheduler only sets it when the job it belongs to owns the running
        prefill (see ``_prefill``).
        """
        if self.has_sessions:
            self._lib.soniva_cancel()

    def cancel_job(self, cancel: threading.Event) -> None:
        """Cancel one request: set its own event, and raise the library flag only
        when that request is the sole in-flight prefill.

        Under concurrency the library's ``soniva_cancel`` flag is global: setting
        it while several jobs have resumable prefills would abort whichever slice
        runs next, not necessarily this request.  Every job already checks its
        own event between decode rounds, prefill slices and before starting, so
        setting the event is enough; the library flag only lowers latency for an
        exclusive prefill (its chunk boundary can be a full 256-token slice).
        """
        cancel.set()
        active = list(self._active)
        if len(active) == 1:
            job = active[0]
            if job.cancel is cancel and job.state == "prefill" and self.has_sessions:
                self._lib.soniva_cancel()

    def reset(self) -> concurrent.futures.Future:
        return self._submit(self._lib.soniva_reset)

    def prefill(self, ids: Sequence[int]) -> concurrent.futures.Future:
        return self._submit(self._do_prefill, list(ids))

    def step(self, cfg: SamplingCfg) -> concurrent.futures.Future:
        return self._submit(self._do_step, cfg)

    # ------------------------------------------------------------- sessions
    def session_create(self, key: str) -> concurrent.futures.Future:
        return self._submit(self._session_create_now, key)

    def session_bind(self, handle: int) -> concurrent.futures.Future:
        return self._submit(self._session_bind_now, int(handle))

    def session_destroy(self, handle: int) -> concurrent.futures.Future:
        return self._submit(self._session_destroy_now, int(handle))

    def session_stats(self, handle: int) -> concurrent.futures.Future:
        return self._submit(self._session_stats_now, int(handle))

    def session_lru(self, max_n: int = 64) -> concurrent.futures.Future:
        return self._submit(self._session_lru_now, int(max_n))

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
        on_round: Optional[Callable[[list[int], float], None]] = None,
        session_key: Optional[str] = None,
    ) -> concurrent.futures.Future:
        """Queue a generation job on the scheduler.

        The job is validated here, then handed to the engine thread.  Several
        jobs run at once: the scheduler advances every active job by one unit of
        work per pass (a prefill slice, or one decode round), so a long prefill
        cannot stall another user's stream.

        ``on_token(tid, index, t_perf_counter)`` and ``on_end(result)`` are
        invoked *on the engine thread*; forward them to the event loop with
        ``loop.call_soon_threadsafe`` and do nothing expensive inside.
        """
        if not prompt_ids:
            raise EngineError("empty prompt")
        ctx = self.ctx
        if len(prompt_ids) >= ctx:
            raise EngineError(
                f"prompt of {len(prompt_ids)} tokens does not fit ctx={ctx} "
                "(at least one output token must fit)"
            )
        room = ctx - len(prompt_ids)
        if max_tokens < 1 or max_tokens > room:
            raise EngineError(
                f"max_tokens={max_tokens} outside [1, {room}] for ctx={ctx}"
            )
        vocab = self.vocab
        if vocab > 0:
            for t in prompt_ids:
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
        job = _Job(
            ids=list(prompt_ids),
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            repetition_penalty=float(repetition_penalty),
            seed=int(seed),
            eos_ids=tuple(int(x) for x in eos_ids),
            cancel=cancel,
            on_token=on_token,
            on_end=on_end,
            on_round=on_round,
            t_submit=time.perf_counter(),
            session_key=session_key,
        )
        job.res.t_submit = job.t_submit
        self._jobs.put(("gen", job))
        return job.fut

    def close(self, drain_s: float = 180.0) -> None:
        """Cancel any in-flight work, then stop the engine thread.

        A SIGTERM that only closes the listener leaves the engine thread running
        a prefill and holding the working set (~25.7 GiB) for minutes, so a
        restart dies with HIP OOM.  Cancelling first bounds the wait to one chunk.
        """
        self.cancel()
        self._jobs.put(None)
        self._thread.join(timeout=drain_s)

    # -------------------------------------------------------- worker bodies
    def _session_create_now(self, key: str) -> int:
        h = int(self._lib.soniva_session_create(key.encode()))
        if h < 0:
            raise EngineError(f"soniva_session_create rc={h} key={key!r}")
        return h

    def _session_bind_now(self, handle: int) -> dict:
        sw = ctypes.c_int(0)
        rc = self._lib.soniva_session_bind(ctypes.c_int64(handle), ctypes.byref(sw))
        if rc != 0:
            raise EngineError(f"soniva_session_bind rc={rc} handle={handle}")
        return {"swapped": bool(sw.value)}

    def _session_destroy_now(self, handle: int) -> bool:
        rc = self._lib.soniva_session_destroy(ctypes.c_int64(handle))
        if rc != 0:
            raise EngineError(f"soniva_session_destroy rc={rc} handle={handle}")
        return True

    def _session_stats_now(self, handle: int) -> dict:
        out = (ctypes.c_int64 * 10)()
        rc = self._lib.soniva_session_stats(ctypes.c_int64(handle), out)
        if rc != 0:
            raise EngineError(f"soniva_session_stats rc={rc} handle={handle}")
        return {
            "pos": int(out[STAT_POS]),
            "hist_len": int(out[STAT_HIST]),
            "kv_bytes": int(out[STAT_KV_BYTES]),
            "fixed_bytes": int(out[STAT_FIXED_BYTES]),
            "swaps": int(out[STAT_SWAPS]),
            "swap_us": int(out[STAT_SWAP_US]),
            "bound": bool(out[STAT_BOUND]),
            "last_used_ms": float(out[STAT_LAST_USED]),
            "alloc_us": int(out[STAT_ALLOC_US]),
            "kv_us": int(out[STAT_KV_US]),
        }

    def _session_lru_now(self, max_n: int) -> list[int]:
        out = (ctypes.c_int64 * max(1, max_n))()
        n = int(self._lib.soniva_session_lru(out, max_n))
        if n < 0:
            raise EngineError(f"soniva_session_lru rc={n}")
        return [int(out[i]) for i in range(n)]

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


def _prefill_state(reused: int, prefilled: int, n: int) -> tuple[str, int, int]:
    """Classify ``soniva_prefill_begin``'s answer: (state, prefilled_abs, delta).

    A prompt identical to the session's stored history comes back as
    ``reused == n`` with ``prefilled == 0`` and no resumable run created: a
    slice on it would answer SONIVA_E_NO_PREFILL (rc=-4), so the job must go
    straight to decode.  The same holds when the library reports the prompt
    fully prefilled (``prefilled >= n``).
    """
    if reused >= n or prefilled >= n:
        return "decode", n, 0
    return "prefill", int(prefilled), 0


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
