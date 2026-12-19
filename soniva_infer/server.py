"""OpenAI-compatible FastAPI server over ``libsoniva_infer.so``.

Design (v0.2):

* one engine process, one graph-captured VRAM working set, one ``soniva-engine``
  thread (the ABI's threading contract);
* requests are serialised by an ``asyncio.Semaphore(1)`` and queued in the
  engine's job queue, so concurrent hits queue instead of crashing; the queue is
  bounded (``--max-queue``) and overflow is refused with HTTP 429;
* each request carries a **session key**: an explicit ``X-Session-ID`` verbatim,
  otherwise the caller identity (OpenAI ``user`` or a hash of the bearer key)
  scoped by the conversation root (first system + first user message).  The engine
  binds one session per key into the VRAM working set and prefills only the delta
  against the stored history, so an interleaved turn costs a state swap plus a few
  hundred tokens instead of a full prefill.  Root scoping keeps a 500-token
  title/summary call from overwriting the slot of a 100k-token thread that shares
  the same caller;
* a prompt is routed back to an existing slot only when it *extends* that slot
  (the slot's history is a prefix of the prompt and the head fingerprint matches),
  so a shorter unrelated call always allocates its own slot instead of truncating
  a long one;
* sessions beyond ``--max-sessions`` / ``--kv-pool-gb`` are dropped tiny-first
  (coldest first within a rank), so a utility slot is recycled before a hot
  100k-token thread is torn down;
* admission is **reservation-first**: the KV/session reservation
  (``prompt_tokens + effective max_tokens``, billed at the library's bucket
  geometry and net of any prefix-reusing slot) is computed at arrival.  A
  request whose reservation can never fit the pool or ``ctx`` is refused with
  an OpenAI-format 400/503 before any eviction or engine call; the admission
  gate is strict FIFO (the oldest waiter that cannot fit blocks later arrivals,
  so small requests cannot starve a large one) and only evicts victims once the
  reservation is certain to fit after the planned eviction;
* the decode loop runs on the serving thread and pushes token ids into an
  ``asyncio.Queue`` via ``call_soon_threadsafe``; uvicorn only wakes to
  detokenize and write an SSE frame, so HTTP overhead does not enter the
  inter-token interval;
* cancellation sets the request's ``threading.Event``, which the binding checks
  between decode rounds and between prefill slices, and raises the library's
  cooperative prefill cancel only when the cancelled request is the sole
  in-flight prefill (``cancel_job``), so a cancelled request stops within one
  round / 256-token chunk instead of after a 21-minute prefill;
* client disconnects — SSE ``GeneratorExit``, uvicorn task cancellation, or the
  ``is_disconnected`` poller — abort the engine job, release the admission grant
  at once and count in ``cancelled`` without leaking ``inflight`` /
  ``active_jobs`` / ``reserved_bytes``;
* a background sweeper destroys sessions idle longer than
  ``SONIVA_SESSION_IDLE_TTL_S`` (default 1800 s, 0 disables) so scattered client
  conversations cannot pin every slot forever, and reclaims engine sessions the
  table lost track of (a cancelled first-turn request);
* a ``<think>…</think>`` block in the generation is split out into an OpenAI-style
  ``reasoning_content`` delta (``reasoning.py``), so a thinking-on client that
  re-sends both fields reproduces the generated prefix and keeps the session
  cache instead of cold-prefilling every turn;
* when the request carries ``tools`` (and ``tool_choice`` is not ``"none"``), the
  model's XML ``<tool_call>`` blocks are parsed into OpenAI ``tool_calls``
  (``toolcall.py``) in both the JSON body and the SSE deltas, with
  ``finish_reason: "tool_calls"``;
* SIGTERM drains: in-flight requests are cancelled, the engine thread is joined,
  and only then does the process exit — so a restart never inherits a working set
  still held by a dying prefill.
"""

from __future__ import annotations

import asyncio
import glob
import hashlib
import json
import logging
import math
import os
import re
import secrets
import struct
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, AsyncIterator, Callable, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .binding import EngineError, SonivaEngine, load_sampling
from .reasoning import ThinkSplitter, prompt_opens_think
from .tokenizer import SonivaTokenizer
from .toolcall import (
    ToolCallStreamParser,
    build_parameter_schemas,
    normalize_tool_arguments,
    wants_tool_parsing,
)

log = logging.getLogger("soniva.server")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        log.warning("invalid %s=%r; using %s", name, os.environ.get(name), default)
        return default


# A request is aborted if the engine emits no token for this long. It has to
# cover the longest prefill the server can accept: at ~5 ms/token a full
# 262144-token prompt needs ~1300 s, so the default only suits short contexts.
# Set SONIVA_TOKEN_TIMEOUT to raise it (seconds).
TOKEN_TIMEOUT = float(os.environ.get("SONIVA_TOKEN_TIMEOUT", "600"))

# Queue-wait cap (Sprint A / backlog #2): a waiter that cannot be admitted
# within this many seconds fails fast with an OpenAI-format HTTP 503
# `queue_timeout` and leaves the FIFO cleanly, instead of an invisible
# multi-minute wait (measured queue_wait_ms p90 279 s in v0.2a; the 2026-12-17
# incident waited 15-19 min before the client gave up).  0 disables the cap.
QUEUE_TIMEOUT_S = max(0.0, _env_float("SONIVA_QUEUE_TIMEOUT_S", 180.0))

# Per-session VRAM cost, mirroring the library's pool layout (engine/snv_body.inc):
# 26 KV tensors (24 target + the drafter's 2) at 260 B/token/rank (E4M3 payload +
# one fp32 row scale) across 4 ranks, plus 143.6 MB/rank of fixed GDN/PLE state.
# Used for admission and LRU eviction against the --kv-pool-gb budget.
_SESS_KV_B_PER_TOKEN_PER_RANK = 6760
_SESS_FIXED_B_PER_RANK = 143_600_000
_SESS_RANKS = 4
# The library grows a session's KV region by doubling from 8192 up to ctx
# (`session_ensure`, engine/snv_body.inc), so admission bills the bucket.
_SESS_BUCKET_MIN = 8192
_SESS_BUCKET_MAX = 262144


def _session_bucket_tokens(hist_len: int) -> int:
    """KV bucket (tokens) the library bills for a session of `hist_len` tokens."""
    cap = _SESS_BUCKET_MIN
    while cap < hist_len and cap < _SESS_BUCKET_MAX:
        cap *= 2
    return cap


def _est_session_bytes(hist_len: int) -> int:
    """VRAM bytes for a session whose history is `hist_len` tokens.

    The library grows its KV region by doubling from 8192 up to ctx, so bill the
    bucket, not the exact length.
    """
    cap = _session_bucket_tokens(hist_len)
    return _SESS_RANKS * (_SESS_KV_B_PER_TOKEN_PER_RANK * cap + _SESS_FIXED_B_PER_RANK)


# Prefill transient score-buffer geometry (engine/snv_body.inc): the resident
# S/P buffer is SONIVA_SCORE_CACHE_TOKENS tokens/rank (default 16384 = 151 MB/
# rank); a longer prompt allocates a transient buffer of NQ_L*CPMAX*(4 B S +
# 2 B P) = 6*256*6 = 9216 B per token per rank, freed when its prefill run ends.
_SCORE_CACHE_DEFAULT = 16384
_SCORE_BYTES_PER_TOKEN_PER_RANK = 6 * 256 * 6
_SNV_CMAX = 256
# Minimum live free VRAM per card required at admission.  0 disables the check.
VRAM_FLOOR_BYTES = int(max(0.0, _env_float("SONIVA_VRAM_FLOOR_GB", 1.0)) * (1 << 30))


def _score_cache_tokens(ctx: int) -> int:
    tok = int(_env_float("SONIVA_SCORE_CACHE_TOKENS", float(_SCORE_CACHE_DEFAULT)))
    return max(8192, min(int(ctx), tok))


# Backlog #3: with fused prefill attention (the default) the library allocates
# neither the resident S/P buffer nor a transient one: S and P stay in LDS and
# registers.  SONIVA_FLASH_PREFILL=0 is the legacy S/P path (and the geometry
# above).  Mirror the engine's env flag so admission bills the active path.
def _flash_prefill_enabled() -> bool:
    return os.environ.get("SONIVA_FLASH_PREFILL", "1") != "0"


# Backlog #7: a speculative verify round accepts 1..4 tokens at one timestamp.
# The binding reports the round once via on_round(tokens, ts); the stream emits
# one SSE delta frame per round instead of one per token.  SONIVA_SSE_BATCH=0
# restores per-token frames (A/B control; content is byte-identical).
def _sse_batch_enabled() -> bool:
    return os.environ.get("SONIVA_SSE_BATCH", "1") != "0"


def _est_transient_score_bytes(prompt_tokens: int, ctx: int) -> int:
    """Per-rank transient S/P allocation above the resident cap for this prompt."""
    if _flash_prefill_enabled():
        return 0
    need = ((max(1, int(prompt_tokens)) + _SNV_CMAX - 1) // _SNV_CMAX) * _SNV_CMAX
    return max(0, need - _score_cache_tokens(ctx)) * _SCORE_BYTES_PER_TOKEN_PER_RANK


def _free_vram_bytes() -> Optional[int]:
    """Minimum live free VRAM (bytes) across the AMD DRM cards, or None.

    amdgpu exposes `mem_info_vram_total` / `mem_info_vram_used` (bytes) per card
    in sysfs.  With TP=4 the binding bound is the *minimum* free across cards.
    Returns None where the probe does not exist (controller, CI) — callers skip
    the floor check there.
    """
    best: Optional[int] = None
    for total_path in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_total")):
        dev_dir = os.path.dirname(total_path)
        # Only discrete AMD (amdgpu) GPUs: skip NVIDIA/virtio entries and the
        # small (2 GiB) integrated APU VRAM region on a workstation host.
        try:
            with open(os.path.join(dev_dir, "vendor"), encoding="ascii") as f:
                if f.read().strip().lower() != "0x1002":
                    continue
            with open(total_path, encoding="ascii") as f:
                total = int(f.read().strip())
            with open(os.path.join(dev_dir, "mem_info_vram_used"), encoding="ascii") as f:
                used = int(f.read().strip())
        except (OSError, ValueError):
            continue
        if total < (4 << 30):
            continue
        free = max(0, total - used)
        best = free if best is None else min(best, free)
    return best


@dataclass(frozen=True)
class Reservation:
    """KV/session footprint one request reserves at arrival.

    ``post_turn_tokens`` bounds the session's history after the turn:
    ``prompt_tokens + effective max_tokens`` (the cap is already clamped to
    ``ctx - prompt_tokens``).  ``bytes`` is that footprint at the library's
    bucket geometry; ``marginal_bytes`` is what the pool must *additionally*
    hold when the prompt extends an existing slot, because the slot's current
    bucket is already charged to the pool.  ``reused_hist_len`` is not None
    exactly when the request binds to (extends) an existing session slot.
    """

    prompt_tokens: int = 0
    max_tokens: int = 0
    post_turn_tokens: int = 0
    bytes: int = 0
    marginal_bytes: int = 0
    reused_hist_len: Optional[int] = None
    session_key: str = ""

    @property
    def reused_slot(self) -> bool:
        return self.reused_hist_len is not None


def _reservation(
    prompt_tokens: int,
    max_tokens: int,
    *,
    existing_hist_len: Optional[int] = None,
    session_key: str = "",
) -> Reservation:
    """Compute the KV/session reservation for one request at arrival.

    ``max_tokens`` must be the *effective* cap: already clamped to
    ``ctx - prompt_tokens`` by :func:`_max_tokens`.  When the prompt extends an
    existing slot (prefix reuse) the slot already occupies
    ``_est_session_bytes(existing_hist_len)`` of the pool, so only the growth
    between the old and the new bucket is charged as the marginal reservation.
    """
    prompt_tokens = int(prompt_tokens)
    max_tokens = int(max_tokens)
    post = prompt_tokens + max_tokens
    total = _est_session_bytes(post)
    old = _est_session_bytes(int(existing_hist_len)) if existing_hist_len is not None else 0
    return Reservation(
        prompt_tokens=prompt_tokens,
        max_tokens=max_tokens,
        post_turn_tokens=post,
        bytes=total,
        marginal_bytes=max(0, total - old),
        reused_hist_len=existing_hist_len,
        session_key=session_key,
    )


def _reserve_for(prompt_ids: list[int], max_tokens: int, session_key: str) -> Reservation:
    """Compute the reservation at arrival and refuse it up front if it can never fit."""
    slot = STATE.sessions.get(session_key)
    reservation = _reservation(
        len(prompt_ids),
        max_tokens,
        existing_hist_len=slot.hist_len if slot is not None else None,
        session_key=session_key,
    )
    _check_reservation(reservation)
    return reservation


# ------------------------------------------------------------------- sessions
# The library binds one engine session per key (``soniva_session_create(key)``)
# and reuses the longest prefix of that session's stored history.  Two
# conversations sharing a key therefore truncate each other: a ~500-token
# utility call (auto-title / summary) landing between two turns of a 100k-token
# thread rewrote that slot, and the next main turn cold-prefilled from zero.
# Keys are scoped by conversation root, and only prompts that safely *extend* a
# slot are routed back to it.
_SESS_HEAD_TOKENS = 2048    # tokens fingerprinted to prove "this prompt extends the slot"
_SESS_ROOT_CHARS = 4096     # per-message cap when hashing the conversation root
_SESS_SMALL_TOKENS = 4096   # a slot at or below this is a "tiny utility" slot
# A slot used within this window is hot: eviction recycles cold slots first
# within a size rank, so a hot thread is not torn down between its turns.
HOT_WINDOW_S = float(os.environ.get("SONIVA_SESSION_HOT_S", "900"))


# Idle-TTL session sweeper (v0.2.6): a background task destroys any session
# unused for longer than SESSION_IDLE_TTL_S — freeing its VRAM KV slot and host
# RAM pool bytes — so scattered client conversations cannot pin all slots
# forever (measured 2026-12-17: 16/16 slots held after 41 h uptime, including
# two-day-old smoke-test sessions).  SONIVA_SESSION_IDLE_TTL_S=0 disables.
SESSION_IDLE_TTL_S = _env_float("SONIVA_SESSION_IDLE_TTL_S", 1800.0)
SESSION_SWEEP_INTERVAL_S = max(1.0, _env_float("SONIVA_SESSION_SWEEP_INTERVAL_S", 60.0))


# --------------------------------------------------------------------------- state
@dataclass
class SessionInfo:
    handle: int
    hist_len: int = 0
    last_used: float = 0.0
    swaps: int = 0
    # Fingerprint of the first ``head_len`` prompt tokens of the slot's history.
    # ``_session_scope`` only reuses a slot whose head matches, so an unrelated
    # prompt with a shared system message cannot bind to a long thread.
    head_fp: bytes = b""
    head_len: int = 0
    # Set when a grant has selected this slot as an eviction victim but the
    # engine has not destroyed it yet: it is off the victim list until then.
    evicting: bool = False


@dataclass
class ServingState:
    engine: Optional[SonivaEngine] = None
    tokenizer: Optional[SonivaTokenizer] = None
    model_id: str = "soniva"
    started: float = 0.0
    inflight: int = 0
    waiting: int = 0
    served: int = 0
    cancelled: int = 0
    rejected: int = 0
    evicted: int = 0
    errored: int = 0
    refused: int = 0
    swept: int = 0
    sem: Optional[asyncio.Semaphore] = None
    metrics_path: Optional[str] = None
    # v0.2 admission / session policy
    max_queue: int = 32
    max_sessions: int = 8
    max_concurrent: int = 4
    host_budget_bytes: int = 48 << 30
    sessions: dict[str, SessionInfo] = field(default_factory=dict)
    active_keys: set = field(default_factory=set)
    active_cancels: set = field(default_factory=set)
    # Bytes admitted requests will add to the pool beyond what STATE.sessions
    # already charges (their marginal reservations), released on completion.
    reserved_bytes: int = 0
    # Admission refusal breakdown (code -> count) and queue-wait telemetry
    # (last/max/n admitted waiters), mirrored on /health (Sprint A).
    refused_reasons: dict = field(default_factory=dict)
    queue_wait_ms_last: float = 0.0
    queue_wait_ms_max: float = 0.0
    queue_wait_n: int = 0
    admission: Optional[Any] = None
    stopping: bool = False
    drain_reason: str = ""
    # handle -> (last_used_ms, sightings): engine sessions the table does not
    # track (a cancelled first-turn request creates a library session the server
    # never records) are destroyed after two clean idle sweeps.
    orphan_seen: dict = field(default_factory=dict)
    sweeper: Optional[Any] = None


STATE = ServingState()


# ------------------------------------------------------------------- engine errors
# The engine thread runs the C ABI. Anything it raises — a missing symbol after a
# Python/lib mismatch, a HIP failure, a bad session handle — is a *server* fault,
# not a model stop. Until v0.2.1 those exceptions reached the client as HTTP 200
# with finish_reason "stop" and 0 tokens, indistinguishable from an EOS. They now
# surface as HTTP 500 with a sanitised body: exception class plus message, with
# absolute paths and tracebacks stripped.
_ERR_MAX_CHARS = 300
_PATH_RE = re.compile(r"/[\w.\-]+(?:/[\w.\-]+)*")


def _sanitize_engine_error(text: Optional[str]) -> str:
    """One short line, no paths, no traceback: safe to hand a remote client."""
    if not text:
        return "engine failure"
    s = " ".join(str(text).split())
    s = _PATH_RE.sub("<path>", s)
    return s[:_ERR_MAX_CHARS] or "engine failure"


class EngineFailure(Exception):
    """The engine failed before any token was emitted; answer HTTP 500, not 200."""

    def __init__(self, meta: dict) -> None:
        super().__init__(meta.get("engine_error") or "engine failure")
        self.meta = meta


class AdmissionRefused(HTTPException):
    """A request refused before admission, with an OpenAI-format error body.

    Subclasses HTTPException so the ordinary validation tests and FastAPI's
    routing still see one exception type; the handler registered on the app
    rewrites it into ``{"error": {"message", "type", "code", "param"}}``.
    """

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        code: str,
        err_type: str = "invalid_request_error",
        headers: Optional[dict] = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=message, headers=headers)
        self.message = message
        self.code = code
        self.err_type = err_type


def _note_refusal(code: str, message: str, **fields: Any) -> None:
    """Count and log one admission refusal in the journal (and /health)."""
    STATE.refused += 1
    STATE.refused_reasons[code] = STATE.refused_reasons.get(code, 0) + 1
    extra = " ".join(f"{k}={v}" for k, v in fields.items())
    log.warning("admission refused: code=%s %s msg=%s", code, extra, message)


def _pool_refusal(reservation: Reservation) -> AdmissionRefused:
    """HTTP 503: this reservation needs more than the whole KV pool budget."""
    msg = (
        f"request reservation of {reservation.post_turn_tokens} tokens "
        f"({reservation.prompt_tokens} prompt + {reservation.max_tokens} max_tokens) "
        f"needs {reservation.bytes / (1 << 30):.2f} GiB; the KV pool budget is "
        f"{STATE.host_budget_bytes / (1 << 30):.2f} GiB"
    )
    _note_refusal(
        "insufficient_kv_pool",
        msg,
        tokens=reservation.post_turn_tokens,
        bytes=reservation.bytes,
    )
    return AdmissionRefused(
        503,
        msg,
        code="insufficient_kv_pool",
        err_type="server_error",
    )


def _vram_requirement(reservation: Reservation) -> tuple[int, int, int]:
    """(required free bytes/card, transient score bytes, marginal session bytes)."""
    ctx = _eng().ctx
    transient = _est_transient_score_bytes(reservation.prompt_tokens, ctx)
    per_rank_marginal = (reservation.marginal_bytes + _SESS_RANKS - 1) // _SESS_RANKS
    need = VRAM_FLOOR_BYTES + transient + per_rank_marginal
    return need, transient, per_rank_marginal


def _check_vram_floor(reservation: Reservation) -> None:
    """Refuse with HTTP 503 `insufficient_vram` if live free VRAM is below the floor.

    The bound is the minimum free VRAM across the four TP ranks; required =
    floor + this prompt's transient S/P buffer + the per-rank marginal session
    reservation.  A refusal fires before the prefill touches the engine, so a
    tight card returns a clean 503 instead of dying mid-prefill with an OOM that
    takes all four ranks down.  Skipped when the sysfs probe is unavailable.
    """
    if VRAM_FLOOR_BYTES <= 0:
        return
    free = _free_vram_bytes()
    if free is None:
        return
    need, transient, marginal = _vram_requirement(reservation)
    if free < need:
        msg = (
            f"free GPU VRAM {free / (1 << 30):.2f} GiB/card is below the admission "
            f"floor {need / (1 << 30):.2f} GiB/card (floor "
            f"{VRAM_FLOOR_BYTES / (1 << 30):.2f} + prefill scratch "
            f"{transient / (1 << 30):.2f} + session growth "
            f"{marginal / (1 << 30):.2f}); retry shortly"
        )
        _note_refusal(
            "insufficient_vram",
            msg,
            free_bytes=free,
            need_bytes=need,
            prompt_tokens=reservation.prompt_tokens,
        )
        raise AdmissionRefused(
            503,
            msg,
            code="insufficient_vram",
            err_type="server_error",
            headers={"Retry-After": "5"},
        )


def _check_reservation(reservation: Reservation) -> None:
    """Refuse up front what can never fit — before any eviction or engine work.

    400 when ``prompt + effective max_tokens`` exceeds ``ctx`` (the clamp in
    :func:`_max_tokens` makes this an invariant guard), 503 when the session's
    post-turn footprint is larger than the whole KV pool budget: no eviction
    can make room for it, so it is refused before anything is destroyed.
    503 ``insufficient_vram`` when live free VRAM (minus the prompt's transient
    score buffer and session growth) is below the admission floor.
    """
    ctx = _eng().ctx
    if reservation.post_turn_tokens > ctx:
        raise AdmissionRefused(
            400,
            f"prompt of {reservation.prompt_tokens} tokens + max_tokens "
            f"{reservation.max_tokens} exceeds ctx={ctx}",
            code="context_length_exceeded",
        )
    if reservation.bytes > STATE.host_budget_bytes:
        raise _pool_refusal(reservation)
    _check_vram_floor(reservation)


class _Metrics:
    def __init__(self, path: Optional[str]):
        self.path = path
        self._lock = threading.Lock()
        self.last: Optional[dict] = None

    def write(self, rec: dict) -> None:
        self.last = rec
        if not self.path:
            return
        line = json.dumps(rec, ensure_ascii=False)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


METRICS = _Metrics(os.environ.get("SONIVA_METRICS"))


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


# /debug/last exposes the last request's token ids: opt-in only (`--debug`).
DEBUG = _env_flag("SONIVA_DEBUG")
# Split a ``<think>…</think>`` block out of the generation into ``reasoning_content``.
# On by default: a thinking-on client that re-sends both fields reproduces the
# generated prefix and keeps the session cache.  SONIVA_NO_REASONING_SPLIT=1
# restores the raw single-field shape (A/B control).
DEFAULT_SPLIT_REASONING = not _env_flag("SONIVA_NO_REASONING_SPLIT")
# Optional bearer auth. When set, every route except /health requires
# `Authorization: Bearer <key>`.  Empty/unset means the server is open, so the
# CLI refuses to bind a non-loopback address without it.
API_KEY: Optional[str] = os.environ.get("SONIVA_API_KEY", "").strip() or None


def _eng() -> SonivaEngine:
    if STATE.engine is None:
        raise RuntimeError("engine not loaded")
    return STATE.engine


def _tok() -> SonivaTokenizer:
    if STATE.tokenizer is None:
        raise RuntimeError("tokenizer not loaded")
    return STATE.tokenizer


# --------------------------------------------------------------------------- models
class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Any = None
    name: Optional[str] = None
    tool_calls: Optional[list] = None
    reasoning_content: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    messages: list[ChatMessage]
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repetition_penalty: Optional[float] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    stream: bool = False
    stop: Optional[Any] = None
    seed: Optional[int] = None
    n: int = 1
    stream_options: Optional[dict] = None
    ignore_eos: bool = False
    enable_thinking: Optional[bool] = None
    chat_template_kwargs: Optional[dict] = None
    tools: Optional[list] = None
    tool_choice: Optional[Any] = None
    soniva: Optional[dict] = None
    user: Optional[str] = None


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: Optional[str] = None
    prompt: Any
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    repetition_penalty: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: bool = False
    stop: Optional[Any] = None
    seed: Optional[int] = None
    n: int = 1
    stream_options: Optional[dict] = None
    ignore_eos: bool = False
    echo: bool = False
    soniva: Optional[dict] = None
    user: Optional[str] = None


# --------------------------------------------------------------------------- helpers
def _user_key(request: Request, body: Any) -> str:
    """Caller identity: X-Session-ID > OpenAI `user` > bearer-key hash > "anon".

    This is the *base* of the session key: it identifies who is calling, and is
    what journalctl shows as ``user=``.  Without an explicit ``X-Session-ID`` it
    is scoped per conversation root by :func:`_session_scope`, because one
    session per key lets two conversations of the same caller overwrite each
    other.
    """
    sid = request.headers.get("x-session-id")
    if sid and sid.strip():
        return "sid:" + sid.strip()[:200]
    u = getattr(body, "user", None)
    if u is not None and str(u).strip():
        return "user:" + str(u).strip()[:200]
    auth = request.headers.get("authorization", "")
    if auth.strip():
        return "key:" + hashlib.sha256(auth.strip().encode("utf-8")).hexdigest()[:16]
    return "anon"


def _as_text(content: Any) -> str:
    """Message content as text: strings verbatim, structured parts as JSON."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, sort_keys=True)


def _head_fp(prompt_ids: list[int], n: int) -> bytes:
    """Digest of the first ``n`` prompt tokens (the engine's cache granularity)."""
    n = max(0, min(int(n), len(prompt_ids)))
    if n == 0:
        return b""
    return hashlib.sha256(struct.pack(f"<{n}I", *prompt_ids[:n])).digest()


def _root_tag(messages: Optional[list[dict]], tools: Optional[list]) -> str:
    """Stable 12-hex tag for a conversation root.

    The root is the first system message plus the first user message (and the
    tool schema, which the template renders into the prefix).  Append-only
    growth — assistant replies, tool results, later user turns — leaves it
    unchanged, so a main thread keeps one key across turns, while an unrelated
    utility call hashes to a different key and gets its own slot.
    """
    parts: list[str] = []
    for m in messages or ():
        role = m.get("role")
        content = _as_text(m.get("content"))[:_SESS_ROOT_CHARS]
        if role == "system" and not parts:
            parts.append("system\x00" + content)
        elif role == "user":
            parts.append("user\x00" + content)
            break
    if not parts:
        return "r000000000000"
    if tools:
        blob = json.dumps(tools, ensure_ascii=False, sort_keys=True)
        parts.append("tools\x00" + hashlib.sha256(blob.encode("utf-8")).hexdigest())
    return "r" + hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:12]


def _session_scope(
    request: Request,
    body: Any,
    prompt_ids: list[int],
    messages: Optional[list[dict]] = None,
    tools: Optional[list] = None,
) -> tuple[str, str]:
    """Return ``(caller_base, session_key)`` for this request.

    An explicit ``X-Session-ID`` is the caller's own per-thread separator and is
    used verbatim.  Otherwise the key is ``<base>#<slot>``: an existing slot this
    prompt *extends* (its whole cached history is a prefix of the prompt and the
    head fingerprint matches), else a new slot named after the conversation root.

    The extension rule is what protects a long thread: a ~500-token utility call
    is shorter than that thread's history, so it can never bind to — and
    truncate — the 100k-token slot.  A prompt that extends several slots picks
    the one with the longest cached history, i.e. the most reuse.
    """
    base = _user_key(request, body)
    if base.startswith("sid:"):
        return base, base

    best: Optional[str] = None
    best_len = -1
    for key, info in STATE.sessions.items():
        if not key.startswith(base + "#"):
            continue
        if not info.head_fp or info.head_len > len(prompt_ids):
            continue
        if info.hist_len > len(prompt_ids):
            continue  # binding would truncate this slot's cached history
        if _head_fp(prompt_ids, info.head_len) != info.head_fp:
            continue
        if info.hist_len > best_len:
            best, best_len = key, info.hist_len
    if best is not None:
        return base, best

    tag = _root_tag(messages, tools) if messages is not None else "p" + _head_fp(
        prompt_ids, min(len(prompt_ids), 512)
    ).hex()[:12]
    return base, f"{base}#{tag}"


def _slot_name(base: str, key: str) -> str:
    """Slot suffix for logs: ``r1a2b3c4d5e6f``, or ``-`` for an explicit sid."""
    return key[len(base) + 1:] if key.startswith(base + "#") else "-"


def begin_drain(reason: str) -> None:
    """Cancel in-flight work so shutdown does not wait for a prefill.

    Called from the signal handler.  Sets every active request's cancel event
    and the library's cooperative prefill flag; uvicorn's graceful shutdown then
    only waits for the SSE responses to unwind (~50 ms) before the lifespan
    closes the engine.
    """
    STATE.stopping = True
    STATE.drain_reason = reason
    eng = STATE.engine
    if eng is not None:
        try:
            eng.cancel()
        except Exception:
            log.exception("engine.cancel during drain raised")
    n = len(STATE.active_cancels)
    for ev in list(STATE.active_cancels):
        ev.set()
    gate = STATE.admission
    queued = gate.fail_waiters(f"server draining ({reason}); retry shortly") if gate is not None else 0
    if queued:
        log.warning("drain (%s): refused %d queued request(s)", reason, queued)
    log.warning("drain (%s): cancelled %d in-flight request(s)", reason, n)


def _session_total_bytes() -> int:
    return sum(_est_session_bytes(s.hist_len) for s in STATE.sessions.values())


def _evict_rank(info: SessionInfo, now: float) -> tuple:
    """Eviction order key: utility slots first, long threads last.

    A 500-token title/summary slot is worthless once answered and costs seconds
    to rebuild; a 100k-token coding thread costs minutes of prefill.  Rank 0 =
    tiny and cold, 1 = tiny and hot, 2 = long and cold, 3 = long and hot.
    Within a rank the least recently used goes first.
    """
    tiny = info.hist_len <= _SESS_SMALL_TOKENS
    cold = (now - info.last_used) >= HOT_WINDOW_S
    if tiny:
        rank = 0 if cold else 1
    else:
        rank = 2 if cold else 3
    return (rank, info.last_used, info.hist_len)


@dataclass
class _EvictionPlan:
    """Victims an admission would evict, and the footprint after that."""

    victims: list = field(default_factory=list)
    bytes_after: int = 0
    count_after: int = 0


def _projected_session_count(
    victims: list, session_key: str, active: Optional[set] = None
) -> int:
    """Sessions resident once this request's slot exists and `victims` are gone."""
    active = STATE.active_keys if active is None else active
    live = len(STATE.sessions) - len(victims)
    known = set(STATE.sessions) | set(active)
    add = 0 if session_key in known else 1
    inflight_new = sum(
        1 for k in active if k not in STATE.sessions and k != session_key
    )
    return max(0, live) + inflight_new + add


def _plan_eviction(
    reservation: Reservation,
    session_key: str,
    *,
    active: Optional[set] = None,
    now: Optional[float] = None,
) -> Optional[_EvictionPlan]:
    """Select the victims that make ``reservation`` fit — planning only.

    Nothing is destroyed here: a plan is returned only when the reservation
    fits (the pool budget and the session count) after evicting that minimal
    victim list; ``None`` means it does not fit even after evicting every
    eligible session.  Victims are ranked tiny/cold first (:func:`_evict_rank`),
    so a utility slot is recycled before a long thread, and a session with a
    request in flight — or already selected for eviction — is never a candidate.
    """
    active = STATE.active_keys if active is None else active
    now = time.monotonic() if now is None else now
    budget = STATE.host_budget_bytes
    total = _session_total_bytes() + STATE.reserved_bytes + reservation.marginal_bytes
    count = _projected_session_count([], session_key, active)
    if total <= budget and count <= STATE.max_sessions:
        return _EvictionPlan([], total, count)
    candidates = [
        k
        for k, info in STATE.sessions.items()
        if k != session_key and k not in active and not info.evicting
    ]
    candidates.sort(key=lambda k: _evict_rank(STATE.sessions[k], now))
    victims: list = []
    for k in candidates:
        victims.append(k)
        total -= _est_session_bytes(STATE.sessions[k].hist_len)
        count = _projected_session_count(victims, session_key, active)
        if total <= budget and count <= STATE.max_sessions:
            return _EvictionPlan(victims, total, count)
    return None


async def _destroy_victims(victims: list, *, counter: str = "evicted") -> None:
    """Destroy victims on the engine thread, then drop them from the table.

    ``counter`` names the /health counter to bump and the log verb: ``evicted``
    for admission-driven victims, ``swept`` for the idle-TTL sweeper.
    """
    eng = STATE.engine
    verb = "swept" if counter == "swept" else "evicted"
    for key, info in victims:
        try:
            if eng is not None:
                await asyncio.wrap_future(eng.session_destroy(info.handle))
            setattr(STATE, counter, getattr(STATE, counter) + 1)
            log.info(
                "%s session %s (handle %d, hist %d, ~%.1f GiB host, rank %d)",
                verb,
                key,
                info.handle,
                info.hist_len,
                _est_session_bytes(info.hist_len) / (1 << 30),
                _evict_rank(info, time.monotonic())[0],
            )
        except Exception:
            log.exception("%s session %s failed", verb, key)
        finally:
            if STATE.sessions.get(key) is info:
                STATE.sessions.pop(key, None)


async def _sweep_orphan_sessions(eng, ttl: float, busy: set) -> int:
    """Destroy engine sessions the server's table no longer knows about.

    A generation cancelled before its first token leaves the library session it
    created behind (the table records a slot only on a completed turn), pinning
    a library session slot and its VRAM/host region.  Such a handle is reclaimed
    only when the engine is fully idle, no session key is active or queued, the
    handle's ``last_used`` has been stale for at least ``min(ttl, 600)`` s by the
    library's own monotonic clock (same ``CLOCK_MONOTONIC`` epoch as
    ``time.monotonic``), and it has been seen untracked with the same
    ``last_used`` on two consecutive sweeps.  Handle 0 is the library's
    pre-created default slot and is never touched.
    """
    if busy or eng.active_jobs:
        return 0
    if not (getattr(eng, "has_sessions", False)
            and hasattr(eng, "session_lru") and hasattr(eng, "session_stats")):
        return 0
    try:
        handles = await asyncio.wrap_future(eng.session_lru(64))
    except Exception:
        return 0
    seen = STATE.orphan_seen
    min_stale_ms = min(ttl, 600.0) * 1000.0
    now_ms = time.monotonic() * 1000.0
    swept = 0
    for raw in handles:
        h = int(raw)
        if h == 0 or any(info.handle == h for info in STATE.sessions.values()):
            if h in seen:
                seen.pop(h, None)
            continue
        try:
            st = await asyncio.wrap_future(eng.session_stats(h))
        except Exception:
            seen.pop(h, None)
            continue
        last = int(st.get("last_used_ms", 0))
        if now_ms - last < min_stale_ms:
            seen[h] = (last, 1)
            continue
        prev = seen.get(h)
        if prev is None or prev[0] != last:
            seen[h] = (last, 1)
            continue
        # Second clean sweep with unchanged last_used: an orphan, not a live slot.
        try:
            await asyncio.wrap_future(eng.session_destroy(h))
            STATE.swept += 1
            swept += 1
            log.info(
                "%s orphan engine session handle=%d (hist %s, last_used_ms %d)",
                "swept",
                h,
                st.get("hist_len"),
                last,
            )
        except Exception:
            log.exception("destroying orphan session %d failed", h)
        finally:
            seen.pop(h, None)
    return swept


async def _sweep_idle_sessions(ttl_s: Optional[float] = None) -> int:
    """Reclaim idle sessions: TTL-expired slots plus untracked engine orphans.

    A tracked session whose ``last_used`` exceeds ``SESSION_IDLE_TTL_S`` is
    destroyed on the engine thread (freeing its VRAM KV region and host RAM
    pool bytes) and dropped from the table.  A session with a request in flight
    or queued at the admission gate, or one already selected as an eviction
    victim, is never swept.  ``ttl_s=0`` disables the sweep.  Returns the number
    of sessions reclaimed.
    """
    ttl = SESSION_IDLE_TTL_S if ttl_s is None else float(ttl_s)
    eng = STATE.engine
    if eng is None or ttl <= 0 or STATE.stopping:
        return 0
    now = time.monotonic()
    busy = set(STATE.active_keys)
    gate = STATE.admission
    if gate is not None:
        busy |= gate.pending_keys()
    victims = []
    for key, info in list(STATE.sessions.items()):
        if info.evicting or key in busy:
            continue
        if now - info.last_used > ttl:
            info.evicting = True
            victims.append((key, info))
    await _destroy_victims(victims, counter="swept")
    swept = len(victims)
    if getattr(eng, "has_sessions", False):
        swept += await _sweep_orphan_sessions(eng, ttl, busy)
    if swept:
        log.info("idle sweep: reclaimed %d session(s) (ttl=%.0fs)", swept, ttl)
    return swept


async def _session_sweep_loop() -> None:
    """Background idle-TTL sweeper task, started/stopped by the lifespan."""
    while True:
        try:
            await asyncio.sleep(SESSION_SWEEP_INTERVAL_S)
        except asyncio.CancelledError:
            return
        try:
            await _sweep_idle_sessions()
        except asyncio.CancelledError:
            return
        except Exception:
            log.exception("idle session sweep failed")


@dataclass
class _Waiter:
    reservation: Reservation
    session_key: str
    future: Any = None
    grant: Any = None
    t_enqueue: float = 0.0


@dataclass
class Grant:
    """An admitted request: its reservation and the victims it must destroy."""

    reservation: Reservation
    session_key: str
    victims: list = field(default_factory=list)
    gate: Optional["AdmissionGate"] = None
    released: bool = False


class AdmissionGate:
    """Reservation-first admission: FIFO, capacity-aware, no premature eviction.

    A request is admitted only when (a) a concurrency slot is free, (b) it is
    the oldest waiter — the queue head, (c) no grant is active on the same
    session key (one request per engine session at a time: the session's KV
    and decoder state are shared) and (d) its reservation fits the pool
    budget and session count after evicting the minimal ranked victim list (or
    already fits).  A head waiter that cannot fit blocks later arrivals even if
    one of them would fit, so a stream of small requests cannot starve a large
    one.  Victims are only *selected* here; they are destroyed by the granted
    request before its engine call, and only once the fit is certain.
    """

    def __init__(self, max_concurrent: int) -> None:
        self.max_concurrent = max(1, int(max_concurrent))
        self.active = 0
        self._waiters: "deque[_Waiter]" = deque()
        self._grants: list[Grant] = []

    def waiting(self) -> int:
        return len(self._waiters)

    def pending_keys(self) -> set:
        """Session keys of queued waiters (their admission grant is pending)."""
        return {w.session_key for w in self._waiters}

    async def acquire(
        self,
        reservation: Reservation,
        session_key: str,
        *,
        on_waiter: Optional[Callable[[_Waiter], None]] = None,
        timeout_s: Optional[float] = None,
    ) -> Grant:
        """Wait for a FIFO admission grant for `reservation`.

        A reservation larger than the whole pool can never fit: refuse it here
        (503) without queueing, so it never blocks or evicts anything.

        ``on_waiter`` is called once the waiter is enqueued (before the first
        pump).  The serving layer uses it to attach a disconnect watcher that
        can cancel a queued waiter's future immediately, instead of leaving a
        dead client at the FIFO head until the request is admitted.

        ``timeout_s`` caps the wait (default ``QUEUE_TIMEOUT_S``; 0 disables).
        A waiter that expires is removed from the FIFO cleanly — the next waiter
        becomes the head, so strict FIFO is preserved for everyone still waiting
        — and gets an HTTP 503 ``queue_timeout`` instead of an unbounded wait.
        """
        if reservation.bytes > STATE.host_budget_bytes:
            raise _pool_refusal(reservation)
        timeout = QUEUE_TIMEOUT_S if timeout_s is None else max(0.0, float(timeout_s))
        loop = asyncio.get_running_loop()
        t_enq = time.monotonic()
        waiter = _Waiter(reservation, session_key, loop.create_future(), t_enqueue=t_enq)
        self._waiters.append(waiter)
        if on_waiter is not None:
            on_waiter(waiter)
        self._pump()
        try:
            if timeout > 0:
                try:
                    grant = await asyncio.wait_for(asyncio.shield(waiter.future), timeout)
                except asyncio.TimeoutError:
                    self._discard(waiter)
                    waited = time.monotonic() - t_enq
                    msg = (
                        f"queue timeout: waited {waited:.1f}s for admission "
                        f"(SONIVA_QUEUE_TIMEOUT_S={timeout:g}s); retry with backoff "
                        "or a shorter prompt"
                    )
                    _note_refusal(
                        "queue_timeout",
                        msg,
                        waited_s=round(waited, 1),
                        session=session_key.split("#", 1)[0],
                    )
                    raise AdmissionRefused(
                        503,
                        msg,
                        code="queue_timeout",
                        err_type="server_error",
                        headers={"Retry-After": "5"},
                    ) from None
            else:
                grant = await waiter.future
        except asyncio.CancelledError:
            self._discard(waiter)
            raise
        waited_ms = (time.monotonic() - t_enq) * 1e3
        STATE.queue_wait_n += 1
        STATE.queue_wait_ms_last = waited_ms
        STATE.queue_wait_ms_max = max(STATE.queue_wait_ms_max, waited_ms)
        if waited_ms >= 1000.0:
            log.info(
                "admission granted after %.1fs queue wait (session_key=***)",
                waited_ms / 1e3,
            )
        return grant

    def _discard(self, waiter: "_Waiter") -> None:
        """Undo a waiter that timed out or was cancelled: no grant may leak."""
        if waiter in self._waiters:
            self._waiters.remove(waiter)
            if waiter.future is not None and not waiter.future.done():
                waiter.future.cancel()
            self._pump()
            return
        grant = waiter.grant
        if (
            grant is None
            and waiter.future is not None
            and waiter.future.done()
            and not waiter.future.cancelled()
        ):
            try:
                grant = waiter.future.result()
            except Exception:
                grant = None
        if grant is not None and not getattr(grant, "released", False):
            try:
                self.release(grant)
            except Exception:
                pass

    def _pump(self) -> None:
        """Admit waiters strictly in arrival order while slots are free."""
        while self._waiters and self.active < self.max_concurrent:
            w = self._waiters[0]
            # A cancelled waiter (or any waiter whose future is already done)
            # must be dropped before it can create a ghost grant that pins
            # active_keys and reserved_bytes.
            if w.future is None or w.future.done():
                self._waiters.popleft()
                continue
            if w.session_key in STATE.active_keys:
                # One request per engine session at a time: a session's KV and
                # decoder state are shared, so a second job on the same slot
                # would reset the first mid-prefill/decode (the rc=-4 class).
                # The head waits for its own key's grant to release; later
                # arrivals wait behind it (strict FIFO).
                break
            plan = _plan_eviction(w.reservation, w.session_key)
            if plan is None:
                if self.active == 0:
                    # Nothing in flight can free room: it can never fit.
                    self._waiters.popleft()
                    if not w.future.done():
                        w.future.set_exception(_pool_refusal(w.reservation))
                break
            self._waiters.popleft()
            victims = []
            for k in plan.victims:
                info = STATE.sessions.get(k)
                if info is not None and not info.evicting:
                    info.evicting = True
                    victims.append((k, info))
            grant = Grant(w.reservation, w.session_key, victims, gate=self)
            w.grant = grant
            self.active += 1
            self._grants.append(grant)
            STATE.reserved_bytes += w.reservation.marginal_bytes
            STATE.active_keys.add(w.session_key)
            if not w.future.done():
                w.future.set_result(grant)
            else:
                # Same-tick cancel raced the grant: hand the seat back rather
                # than leaving active_keys/reserved_bytes pinned.
                self.release(grant)

    def release(self, grant: Grant) -> None:
        """Give the concurrency slot back and let the next waiter be evaluated."""
        if grant.released:
            return
        grant.released = True
        self.active = max(0, self.active - 1)
        try:
            self._grants.remove(grant)
        except ValueError:
            pass
        STATE.reserved_bytes = max(
            0, STATE.reserved_bytes - grant.reservation.marginal_bytes
        )
        if all(g.session_key != grant.session_key for g in self._grants):
            STATE.active_keys.discard(grant.session_key)
        self._pump()

    def fail_waiters(self, message: str, status_code: int = 503) -> int:
        """Refuse every queued waiter (drain): nobody stays pinned on an exit."""
        n = 0
        while self._waiters:
            w = self._waiters.popleft()
            if not w.future.done():
                w.future.set_exception(
                    AdmissionRefused(status_code, message, code="server_draining")
                )
                n += 1
        return n


def _gate() -> AdmissionGate:
    """Process-wide admission gate, rebuilt if ``max_concurrent`` changed."""
    gate = STATE.admission
    if gate is None or getattr(gate, "max_concurrent", None) != max(1, STATE.max_concurrent):
        gate = AdmissionGate(STATE.max_concurrent)
        STATE.admission = gate
    return gate


async def _evict_sessions(exclude: Optional[str], active: Optional[set] = None) -> None:
    """Drop sessions until both caps are satisfied (a reservation of nothing).

    Kept as the no-reservation entry point: the admission gate uses
    :func:`_plan_eviction` directly with the request's reservation, and only
    evicts when the reservation is known to fit after the planned victims.
    """
    eng = STATE.engine
    if eng is None or not eng.has_sessions:
        return
    active = set() if active is None else active
    plan = _plan_eviction(Reservation(), exclude or "", active=active)
    if plan is None or not plan.victims:
        return
    victims = []
    for k in plan.victims:
        info = STATE.sessions.get(k)
        if info is not None and not info.evicting:
            info.evicting = True
            victims.append((k, info))
    await _destroy_victims(victims)


def _norm_stop(stop: Any) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    if isinstance(stop, (list, tuple)):
        out = [str(s) for s in stop if s]
        if len(out) > 4:
            raise HTTPException(400, "at most 4 stop sequences are supported")
        return out
    raise HTTPException(400, "stop must be a string or a list of strings")


def _finite(name: str, value: Any) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f"{name} must be a number") from exc
    if not math.isfinite(f):
        raise HTTPException(400, f"{name} must be finite")
    return f


def _max_tokens(body: Any, prompt_len: int) -> int:
    """Validate max_tokens against ctx before the prompt reaches the C ABI.

    The cap is clamped to ``ctx - prompt_len`` so the reservation
    (``prompt_len + effective max_tokens``) never exceeds ``ctx``: a request
    near the window is clamped to the room that is actually left, and one that
    fills the window is refused (400) before any prefill can run.
    """
    ctx = _eng().ctx
    if prompt_len <= 0:
        raise HTTPException(400, "empty prompt")
    if prompt_len >= ctx:
        raise AdmissionRefused(
            400,
            f"prompt of {prompt_len} tokens does not fit ctx={ctx} "
            "(at least one output token must fit)",
            code="context_length_exceeded",
        )
    # OpenAI clients send one or the other; `max_completion_tokens` wins when
    # both are present (it is the newer field). Explicit None checks keep a
    # supplied 0/-1 a validation error instead of silently falling through.
    mt = getattr(body, "max_completion_tokens", None)
    if mt is None:
        mt = getattr(body, "max_tokens", None)
    if mt is None:
        mt = int(os.environ.get("SONIVA_DEFAULT_MAX_TOKENS", "16384"))
    try:
        mt = int(mt)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "max_tokens must be an integer") from exc
    if mt <= 0:
        raise HTTPException(400, "max_tokens must be > 0")
    return min(mt, ctx - prompt_len)


def _validate_prompt_ids(prompt_ids: list[int]) -> None:
    """Length and vocabulary bounds; the same checks the C ABI repeats."""
    ctx = _eng().ctx
    if not prompt_ids:
        raise HTTPException(400, "empty prompt")
    if len(prompt_ids) >= ctx:
        raise AdmissionRefused(
            400,
            f"prompt of {len(prompt_ids)} tokens does not fit ctx={ctx} "
            "(at least one output token must fit)",
            code="context_length_exceeded",
        )
    vocab = _eng().vocab or _tok().vocab_size
    for tid in prompt_ids:
        if tid < 0 or tid >= vocab:
            raise HTTPException(
                400, f"token id {tid} is outside the vocabulary [0, {vocab})"
            )


def _sampling(body: Any) -> tuple[float, float, int, float]:
    defaults = _tok().generation_defaults
    temperature = (
        defaults["temperature"]
        if body.temperature is None
        else _finite("temperature", body.temperature)
    )
    top_p = defaults["top_p"] if body.top_p is None else _finite("top_p", body.top_p)
    top_k = defaults["top_k"] if body.top_k is None else int(body.top_k)
    rep = (
        1.0
        if body.repetition_penalty is None
        else _finite("repetition_penalty", body.repetition_penalty)
    )
    if temperature < 0:
        raise HTTPException(400, "temperature must be >= 0")
    if not (0.0 <= top_p <= 1.0):
        raise HTTPException(400, "top_p must be in [0, 1]")
    if top_k < 0:
        raise HTTPException(400, "top_k must be >= 0")
    if rep <= 0:
        raise HTTPException(400, "repetition_penalty must be > 0")
    try:
        return load_sampling(temperature, top_p, top_k, rep)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def _seed(body: Any) -> int:
    if body.seed is None:
        return 0
    seed = int(body.seed)
    if not (0 <= seed < 2**32):
        raise HTTPException(400, "seed must be in [0, 2**32)")
    return seed


def _usage(prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


class GenerationStream:
    """Async iterator over detokenized text; ``meta`` is set when it finishes."""

    def __init__(
        self,
        request: Request,
        prompt_ids: list[int],
        *,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        seed: int,
        max_tokens: int,
        stop: list[str],
        ignore_eos: bool,
        kind: str,
        session_key: str = "anon",
        user_base: str = "",
        split_reasoning: bool = True,
        start_in_think: bool = False,
        tool_calls: bool = False,
        tool_schemas: Optional[dict] = None,
        reservation: Optional[Reservation] = None,
    ) -> None:
        self.request = request
        self.prompt_ids = prompt_ids
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.repetition_penalty = repetition_penalty
        self.seed = seed
        self.max_tokens = max_tokens
        self.stop = stop
        self.ignore_eos = ignore_eos
        self.kind = kind
        self.session_key = session_key
        # Reservation-first admission: the route computes this at arrival from
        # the prompt, the effective max_tokens and any slot the prompt extends;
        # constructing the stream directly still gets a correct default.
        if reservation is None:
            slot = STATE.sessions.get(session_key)
            reservation = _reservation(
                len(prompt_ids),
                max_tokens,
                existing_hist_len=slot.hist_len if slot is not None else None,
                session_key=session_key,
            )
        self.reservation = reservation
        # ``user_base`` is the caller identity without the slot suffix: journalctl
        # shows it as user=, with slot= naming the conversation slot.
        self.user_base = user_base or session_key
        self.meta: Optional[dict] = None
        self.text = ""
        self.content = ""
        self.reasoning = ""
        self.split_reasoning = split_reasoning
        self._splitter = (
            ThinkSplitter(start_in_think=start_in_think) if split_reasoning else None
        )
        # Qwen emits XML <tool_call> blocks; the parser turns them into OpenAI
        # tool_calls deltas. Off unless the request carries `tools` (or opts in
        # via soniva.parse_tool_calls), so plain chat is untouched.
        self._tools = (
            ToolCallStreamParser(tool_schemas) if tool_calls else None
        )
        self.tool_calls: list[dict] = []
        self.stop_hit = False
        self.sse_batch = _sse_batch_enabled()
        self.rid = f"{'chatcmpl' if kind == 'chat' else 'cmpl'}-{uuid.uuid4().hex[:24]}"
        self.t_request = time.perf_counter()
        # Admission-time refusal (queue timeout / VRAM floor) set before the
        # engine was called: the stream aborts without a turn metric or error.
        self._refused_before_engine = False

    async def __aiter__(self) -> AsyncGenerator[tuple[str, str], None]:
        """Yield ``("reasoning"|"content", text)`` deltas."""
        loop = asyncio.get_running_loop()
        q: "asyncio.Queue[tuple]" = asyncio.Queue()
        cancel = threading.Event()
        engine = _eng()

        def on_token(tid: int, idx: int, ts: float) -> None:
            loop.call_soon_threadsafe(q.put_nowait, ("tok", tid, ts))

        def on_round(tids, ts: float) -> None:
            # Backlog #7: one queue item per verify round (1..4 kept ids).
            loop.call_soon_threadsafe(q.put_nowait, ("round", tids, ts))

        def on_end(res) -> None:
            try:
                loop.call_soon_threadsafe(q.put_nowait, ("end", res))
            except RuntimeError:
                pass

        eos = () if self.ignore_eos else tuple(_tok().eos_ids)

        def abort_engine() -> None:
            """Stop this request's engine job — never another request's.

            The request's own ``cancel`` event is checked by the binding between
            decode rounds, between prefill slices and before the job starts; the
            library's global prefill flag is raised only when this request is the
            sole in-flight prefill (``SonivaEngine.cancel_job``).  A stub engine
            without ``cancel_job`` falls back to the event + global ``cancel()``.
            """
            cancel_job = getattr(engine, "cancel_job", None)
            if cancel_job is not None:
                try:
                    cancel_job(cancel)
                    return
                except Exception:
                    log.exception("engine.cancel_job raised")
            cancel.set()
            try:
                engine.cancel()
            except Exception:
                log.exception("engine.cancel on disconnect raised")

        waiter_box: dict[str, Any] = {"waiter": None}
        disconnected = asyncio.Event()

        def remember_waiter(waiter: Any) -> None:
            """Attach the request's gate waiter so the watcher can abort it."""
            waiter_box["waiter"] = waiter
            if (
                disconnected.is_set()
                and waiter.future is not None
                and not waiter.future.done()
            ):
                waiter.future.cancel()

        async def watch_disconnect() -> None:
            """Poll the socket so a queued or mid-stream close stops within ~50 ms."""
            try:
                while True:
                    await asyncio.sleep(0.05)
                    if await self.request.is_disconnected():
                        disconnected.set()
                        abort_engine()
                        waiter = waiter_box.get("waiter")
                        if (
                            waiter is not None
                            and waiter.future is not None
                            and not waiter.future.done()
                        ):
                            waiter.future.cancel()
                        loop.call_soon_threadsafe(q.put_nowait, ("disconnect", None))
                        return
            except asyncio.CancelledError:
                return

        detok = _tok().new_stream()
        held = ""
        max_hold = max((len(s) for s in self.stop), default=0) - 1 if self.stop else 0
        self.stop_hit = False
        res = None
        cancelled = False

        def take(text: str, final: bool = False) -> str:
            """Apply stop-string logic; return the text safe to emit."""
            nonlocal held
            if self.stop_hit:  # a stop already matched: discard anything later
                held = ""
                return ""
            if not text:
                return ""
            held += text
            if not self.stop:
                out, held = held, ""
                return out
            cut = None
            for s in self.stop:
                i = held.find(s)
                if i >= 0 and (cut is None or i < cut):
                    cut = i
            if cut is not None:
                out = held[:cut]
                held = ""
                self.stop_hit = True
                cancel.set()
                return out
            if final:
                out, held = held, ""
                return out
            safe = len(held) - max_hold
            if safe > 0:
                out = held[:safe]
                held = held[safe:]
                return out
            return ""

        # Admission (OPT-SERVE-02): the KV reservation was computed at arrival.
        # Queue depth is bounded before waiting, so a swarm of agents gets 429
        # instead of unbounded latency.  The admission gate then admits in
        # arrival order (strict FIFO: a head that cannot fit blocks later
        # arrivals), plans evictions before destroying anything, and the
        # granted request destroys its victims only once the fit is certain.
        if STATE.stopping:
            raise HTTPException(
                503, f"server draining ({STATE.drain_reason}); retry shortly"
            )
        if STATE.waiting >= max(1, STATE.max_queue):
            STATE.rejected += 1
            raise HTTPException(
                429,
                f"queue full: {STATE.waiting} requests waiting "
                f"(max_queue={STATE.max_queue}); retry with backoff",
                headers={"Retry-After": "5"},
            )

        STATE.inflight += 1
        STATE.waiting += 1
        grant: Optional[Grant] = None
        gate = _gate()
        STATE.active_cancels.add(cancel)
        watcher: Optional[asyncio.Task] = None
        t_admit = time.perf_counter()
        try:
            # Start the disconnect watcher before waiting at the admission gate:
            # a client that leaves while queued must be removed from the FIFO
            # head immediately, not after it is admitted.
            watcher = asyncio.create_task(watch_disconnect())
            try:
                grant = await gate.acquire(
                    self.reservation,
                    self.session_key,
                    on_waiter=remember_waiter,
                )
            except AdmissionRefused:
                # Admission refusal (queue_timeout / insufficient_kv_pool):
                # the helper already counted and logged it; no turn ran.
                self._refused_before_engine = True
                raise
            except asyncio.CancelledError:
                if disconnected.is_set():
                    # The watcher cancelled the queued waiter's future; this is
                    # a client cancellation, not cancellation of the handler task.
                    cancelled = True
                    abort_engine()
                    return
                raise
            queue_wait_ms = (time.perf_counter() - t_admit) * 1e3
            STATE.waiting -= 1
            if grant.victims:
                # Destroy the planned victims only now that the admission is
                # certain, then let the gate re-evaluate the queue.
                await _destroy_victims(grant.victims)
                gate._pump()
            # A client that gave up while queued should not cost a prefill.
            if await self.request.is_disconnected():
                cancelled = True
                return
            # Live VRAM floor right before prefill (Sprint A): free VRAM can
            # have shrunk while this request waited in the queue.  Refuse 503
            # `insufficient_vram` instead of risking a mid-prefill OOM that
            # would kill the engine and all four ranks.
            try:
                _check_vram_floor(self.reservation)
            except AdmissionRefused:
                self._refused_before_engine = True
                raise
            # Backlog #7: round-batched streaming when the engine can report
            # round boundaries (SonivaEngine.round_callbacks) and batching is on;
            # stub engines without the attribute keep the per-token path.
            stream_cb: dict[str, Any] = {}
            if self.sse_batch and getattr(engine, "round_callbacks", False):
                stream_cb["on_round"] = on_round
            else:
                stream_cb["on_token"] = on_token
            fut = engine.generate(
                self.prompt_ids,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                repetition_penalty=self.repetition_penalty,
                seed=self.seed,
                eos_ids=eos,
                cancel=cancel,
                on_end=on_end,
                session_key=self.session_key,
                **stream_cb,
            )
            self._queue_wait_ms = queue_wait_ms
            while True:
                try:
                    item = await asyncio.wait_for(q.get(), timeout=TOKEN_TIMEOUT)
                except asyncio.TimeoutError:
                    log.warning("req %s: no token for %.0fs, aborting", self.rid, TOKEN_TIMEOUT)
                    cancelled = True
                    abort_engine()
                    break
                if item[0] == "end":
                    res = item[1]
                    break
                if item[0] == "disconnect":
                    cancelled = True
                    break
                if item[0] == "round":
                    # One batched delta per verify round: detokenize every kept
                    # id in order, then apply the stop-string hold once so a stop
                    # sequence can never leak across the batched text.
                    _, tids, _ts = item
                    text = ""
                    for tid in tids:
                        text += detok.push(int(tid))
                    out = take(text)
                    if out:
                        for kind, piece in self._route(out):
                            yield kind, piece
                    continue
                _, tid, _ts = item
                out = take(detok.push(tid))
                if out:
                    for kind, piece in self._route(out):
                        yield kind, piece
            if res is not None and not cancelled:
                out = take(detok.flush(), final=True)
                # Always route the final flush: the tool-call parser may hold
                # state even when the detokenizer had nothing buffered.
                for kind, piece in self._route(out, final=True):
                    yield kind, piece
        except asyncio.CancelledError:
            # Task cancelled by uvicorn: a disconnected non-streaming client, or
            # a queued request whose client left before admission.  The grant (if
            # any) is released in ``finally`` on this same tick.
            cancelled = True
            abort_engine()
            raise
        except GeneratorExit:
            # The SSE generator was closed by the client disconnect: abort the
            # engine job and account the turn as cancelled, not an engine error.
            cancelled = True
            abort_engine()
            raise
        finally:
            if watcher is not None:
                watcher.cancel()
            cancel.set()
            STATE.active_cancels.discard(cancel)
            STATE.inflight -= 1
            if self._refused_before_engine:
                # Refused before the engine ran: no turn metric and no `errored`
                # bump; only release the seat/waiting count.
                if grant is not None:
                    gate.release(grant)
                elif STATE.waiting > 0:
                    STATE.waiting -= 1
            else:
                if cancelled:
                    STATE.cancelled += 1
                    # A cancelled turn's engine session is reset/cleared by the
                    # library (prefill abort) or advanced past what the client
                    # saw (decode abort): drop the slot record so the next turn
                    # is accounted as a fresh slot and the table stays truthful.
                    STATE.sessions.pop(self.session_key, None)
                # Record the session first, then release the grant: the release
                # re-plans queued waiters against the updated session table.
                self._finish(res, cancelled)
                if grant is not None:
                    gate.release(grant)
                elif STATE.waiting > 0:
                    STATE.waiting -= 1

    def _route(self, text: str, final: bool = False) -> list[tuple[str, Any]]:
        """Split ``text`` into typed deltas and accumulate the two streams.

        Kinds: ``reasoning`` (``<think>`` block), ``content`` (visible answer),
        ``tool_call`` (an OpenAI tool-call delta dict) when the request carries
        ``tools``.
        """
        self.text += text
        if self._splitter is None:
            reasoning, content = "", text
        else:
            reasoning, content = self._splitter.push(text)
            if final:
                fr, fc = self._splitter.flush()
                reasoning += fr
                content += fc
        out: list[tuple[str, Any]] = []
        if reasoning:
            self.reasoning += reasoning
            out.append(("reasoning", reasoning))
        if self._tools is None:
            if content:
                self.content += content
                out.append(("content", content))
            return out
        events = self._tools.push(content)
        if final:
            events += self._tools.flush()
            self.tool_calls = self._tools.calls
        for kind, payload in events:
            if kind == "content":
                self.content += payload
            out.append((kind, payload))
        return out

    def _finish(self, res, cancelled: bool) -> None:
        prompt_tokens = len(self.prompt_ids)
        completion = len(res.token_ids) if res is not None else 0
        # A job the engine thread aborted (rc != 0), or one that never produced a
        # result at all, is a failure — not a stop. Masking it as "stop" made a
        # Python/lib mismatch look like the model emitting EOS on token 0.
        failed = (res is not None and res.rc != 0) or (res is None and not cancelled)
        if cancelled:
            finish = "cancelled"
        elif failed:
            finish = "error"
        elif self.stop_hit or (res is not None and res.hit_eos):
            finish = "stop"
        elif completion >= self.max_tokens:
            finish = "length"
        else:
            finish = "stop"
        # A parsed tool call is the terminal reason an OpenAI client dispatches
        # on; keep cancelled/error as they are.
        if self.tool_calls and finish in ("stop", "length"):
            finish = "tool_calls"
        engine_error = (
            _sanitize_engine_error(res.error if res is not None else None)
            if failed
            else None
        )
        if finish == "error":
            STATE.errored += 1

        round_ms = list(res.step_ms) if res is not None else []
        round_tokens = list(res.round_tokens) if res is not None else []
        rounds = len(round_ms)
        decode_s = (res.t_end - res.t_first_token) if (res and res.t_first_token) else 0.0
        # Per-token inter-token latency, amortized over each round's accepted tokens.
        # A greedy MTP round costs one verify+draft cycle but emits 1..4 tokens, so the
        # meaningful pair is (round latency, tokens/round) -> amortized per-token ITL.
        itl = [ms / n for ms, n in zip(round_ms, round_tokens) if n > 0]
        tokens_per_round = (sum(round_tokens) / rounds) if rounds else 0.0
        accepted_per_round = (
            (sum(round_tokens) - rounds) / rounds
        ) if rounds else 0.0
        accept_hist = [0, 0, 0, 0]
        for n in round_tokens:
            if 1 <= n <= 4:
                accept_hist[n - 1] += 1
        self.meta = {
            "id": self.rid,
            "kind": self.kind,
            "model": STATE.model_id,
            "user_id": self.session_key,
            "user_base": self.user_base,
            "session_slot": _slot_name(self.user_base, self.session_key),
            "session": res.session if res is not None else None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion,
            "finish_reason": finish,
            "cancelled": cancelled,
            "engine_error": engine_error,
            "cache_hit_tokens": res.reused_tokens if res is not None else 0,
            "prefill_delta_tokens": (
                res.prefill_delta_tokens if res is not None else prompt_tokens
            ),
            "swap_ms": round(res.swap_ms, 3) if res is not None else 0.0,
            "session_kv_bytes": res.session_kv_bytes if res is not None else 0,
            "session_fixed_bytes": res.session_fixed_bytes if res is not None else 0,
            "ttft_ms": res.ttft_ms if res is not None else None,
            "queue_ms": res.queue_ms if res is not None else None,
            "queue_wait_ms": round(getattr(self, "_queue_wait_ms", 0.0), 3),
            "prefill_ms": res.prefill_ms if res is not None else None,
            "rounds": rounds,
            "tokens_per_round": round(tokens_per_round, 3),
            "accepted_per_round": round(accepted_per_round, 3),
            "accept_hist": accept_hist,
            "split_reasoning": self.split_reasoning,
            "sse_batch": self.sse_batch,
            "reasoning_chars": len(self.reasoning),
            "content_chars": len(self.content),
            "round_p50_ms": _pct(round_ms, 0.50),
            "round_p90_ms": _pct(round_ms, 0.90),
            "round_p99_ms": _pct(round_ms, 0.99),
            "itl_p50_ms": _pct(itl, 0.50),
            "itl_p90_ms": _pct(itl, 0.90),
            "itl_p99_ms": _pct(itl, 0.99),
            "decode_tok_s": (completion / decode_s) if decode_s > 0 else 0.0,
            "tok_s": (completion / decode_s) if decode_s > 0 else 0.0,
            "stream_tok_s": ((completion - 1) / decode_s) if decode_s > 0 and completion > 1 else 0.0,
            "wall_ms": (time.perf_counter() - self.t_request) * 1e3,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            # Reservation computed at arrival (OPT-SERVE-02): the session's
            # post-turn bound, its bucket footprint, what it adds to the pool
            # beyond a reused slot, and whether it bound to an existing slot.
            "reservation_tokens": self.reservation.post_turn_tokens,
            "reservation_bytes": self.reservation.bytes,
            "reservation_marginal_bytes": self.reservation.marginal_bytes,
            "reused_slot": self.reservation.reused_slot,
            "token_ids": list(res.token_ids) if res is not None else [],
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        # Track the session's footprint for LRU eviction.  hist_len is what the
        # engine will hold after this turn: reused prefix + new prefill + output.
        if res is not None and res.session is not None and not cancelled:
            hist_len = res.reused_tokens + res.prefill_delta_tokens + completion
            info = STATE.sessions.get(self.session_key)
            if info is None or info.handle != res.session:
                info = SessionInfo(handle=res.session)
                STATE.sessions[self.session_key] = info
            info.hist_len = hist_len
            info.head_len = min(len(self.prompt_ids), _SESS_HEAD_TOKENS)
            info.head_fp = _head_fp(self.prompt_ids, info.head_len)
            info.last_used = time.monotonic()
            info.swaps += 1 if res.swap else 0
            self.meta["session_hist_tokens"] = hist_len
            self.meta["session_host_bytes"] = _est_session_bytes(hist_len)
        STATE.served += 1
        METRICS.write(self.meta)
        if finish == "error":
            log.error("req %s %s user=%s slot=%s FAILED in engine: %s",
                      self.rid, self.kind, self.user_base,
                      _slot_name(self.user_base, self.session_key), engine_error)
        log.info(
            "req %s %s user=%s slot=%s prompt=%d gen=%d finish=%s ttft=%.1fms "
            "queue=%.0fms cache=%d delta=%d swap=%.1fms rounds=%d tok/round=%.2f "
            "round_p50=%.2fms per-token=%.2fms decode=%.1ftok/s wall=%.0fms",
            self.rid,
            self.kind,
            self.user_base,
            _slot_name(self.user_base, self.session_key),
            prompt_tokens,
            completion,
            finish,
            self.meta["ttft_ms"] or 0.0,
            getattr(self, "_queue_wait_ms", 0.0),
            self.meta["cache_hit_tokens"],
            self.meta["prefill_delta_tokens"],
            self.meta["swap_ms"],
            rounds,
            tokens_per_round,
            self.meta["round_p50_ms"],
            self.meta["itl_p50_ms"],
            self.meta["decode_tok_s"],
            self.meta["wall_ms"],
        )


def _sse(obj: dict) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


def _chunk(
    rid: str,
    created: int,
    model: str,
    delta: dict,
    finish: Optional[str] = None,
    object_: str = "chat.completion.chunk",
    index: int = 0,
) -> dict:
    return {
        "id": rid,
        "object": object_,
        "created": created,
        "model": model,
        "system_fingerprint": "soniva-m4",
        "choices": [{"index": index, "delta": delta, "logprobs": None, "finish_reason": finish}],
    }


# --------------------------------------------------------------------------- app
def _load() -> None:
    model_dir = os.environ.get("SONIVA_MODEL_DIR")
    if not model_dir:
        raise RuntimeError("SONIVA_MODEL_DIR is required")
    lib = os.environ.get("SONIVA_LIB") or None
    max_ctx = int(os.environ.get("SONIVA_MAX_CTX", "65536"))
    STATE.model_id = os.environ.get("SONIVA_MODEL_ID") or os.path.basename(
        os.path.normpath(model_dir)
    )
    STATE.max_queue = int(os.environ.get("SONIVA_MAX_QUEUE", "32"))
    STATE.max_sessions = int(os.environ.get("SONIVA_MAX_SESSIONS", "8"))
    STATE.max_concurrent = max(1, int(os.environ.get("SONIVA_MAX_CONCURRENT", "4")))
    kv_gb = float(os.environ.get("SONIVA_KV_POOL_GB", "5.0"))
    # The library reads this at init, so it must be set before SonivaEngine().
    os.environ["SONIVA_KV_POOL_GB"] = str(kv_gb)
    # The library budget is per card; the server accounts node-wide (all ranks).
    STATE.host_budget_bytes = int(kv_gb * (1 << 30)) * _SESS_RANKS
    STATE.started = time.time()
    log.info("loading tokenizer from %s", model_dir)
    STATE.tokenizer = SonivaTokenizer(model_dir)
    log.info("loading engine (max_ctx=%d)", max_ctx)
    STATE.engine = SonivaEngine(model_dir, max_ctx=max_ctx, lib_path=lib)
    STATE.sem = asyncio.Semaphore(STATE.max_concurrent)
    STATE.admission = AdmissionGate(STATE.max_concurrent)
    STATE.reserved_bytes = 0
    log.info(
        "session policy: max_sessions=%d max_queue=%d max_concurrent=%d "
        "kv_pool=%.1f GiB sessions=%s admission=reservation-first",
        STATE.max_sessions,
        STATE.max_queue,
        STATE.max_concurrent,
        kv_gb,
        STATE.engine.has_sessions,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load()
    log.info("serving %s on %s", STATE.model_id, _eng().version)
    sweeper: Optional[asyncio.Task] = None
    if SESSION_IDLE_TTL_S > 0 and getattr(_eng(), "has_sessions", False):
        sweeper = asyncio.create_task(_session_sweep_loop(), name="soniva-idle-sweeper")
        STATE.sweeper = sweeper
        log.info(
            "idle-TTL sweeper: ttl=%.0fs interval=%.0fs",
            SESSION_IDLE_TTL_S,
            SESSION_SWEEP_INTERVAL_S,
        )
    else:
        log.info(
            "idle-TTL sweeper disabled (idle_ttl_s=%s, sessions=%s)",
            SESSION_IDLE_TTL_S,
            getattr(_eng(), "has_sessions", False),
        )
    try:
        yield
    finally:
        if sweeper is not None:
            sweeper.cancel()
            try:
                await sweeper
            except asyncio.CancelledError:
                pass
        STATE.sweeper = None
        if STATE.engine is not None:
            # close() cancels any in-flight prefill before joining the engine thread,
            # so the process does not exit while the working set is still held.
            t0 = time.perf_counter()
            STATE.engine.close()
            log.info("engine closed in %.1fs", time.perf_counter() - t0)


app = FastAPI(title="soniva-infer", version="0.4.2", lifespan=lifespan)


@app.exception_handler(AdmissionRefused)
async def _admission_refused_handler(_request: Request, exc: AdmissionRefused) -> JSONResponse:
    """Admission refusal in the OpenAI error shape (400 over-ctx, 503 over-pool)."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "message": exc.message,
                "type": exc.err_type,
                "code": exc.code,
                "param": None,
            }
        },
        headers=getattr(exc, "headers", None),
    )


@app.exception_handler(EngineFailure)
async def _engine_failure_handler(_request: Request, exc: EngineFailure) -> JSONResponse:
    """A job the engine thread aborted: HTTP 500, sanitised body, never a fake stop."""
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "type": "engine_error",
                "message": exc.meta.get("engine_error") or "engine failure",
                "code": "engine_failure",
                "request_id": exc.meta.get("id"),
            }
        },
    )


def _auth_denied(path: str, authorization: str) -> Optional[JSONResponse]:
    """Bearer auth for every route except the liveness probe.

    Returns the 401 response to send, or None when the request may proceed.
    """
    key = API_KEY
    if key is None or path == "/health":
        return None
    scheme, _, token = authorization.partition(" ")
    # Compare bytes: compare_digest on str raises for non-ASCII input, and the
    # header is attacker-controlled.
    if scheme.lower() != "bearer" or not secrets.compare_digest(
        token.strip().encode("utf-8"), key.encode("utf-8")
    ):
        return JSONResponse(
            {
                "error": {
                    "message": "invalid or missing API key",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            },
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
    return None


async def _require_api_key(request: Request, call_next):
    """Request/call_next wrapper kept for the auth unit tests."""
    resp = _auth_denied(request.url.path, request.headers.get("authorization", ""))
    if resp is not None:
        return resp
    return await call_next(request)


class _AuthMiddleware:
    """Pure ASGI bearer-auth middleware for every route except ``/health``.

    Deliberately **not** ``@app.middleware("http")`` (Starlette's
    ``BaseHTTPMiddleware``): that wrapper intercepts/wraps the ASGI ``receive``
    channel, so ``Request.is_disconnected()`` inside a route always returned
    False.  The 50 ms disconnect watcher therefore never fired and a client
    closing mid-prefill left the engine prefilling the whole prompt (measured
    live 2026-12-17: 70k-token prefill ran 221 s to completion after the socket
    closed at 2 s).  A pure ASGI middleware passes ``receive`` straight through
    so ``is_disconnected()`` returns ``http.disconnect`` at the next poll.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        auth = ""
        for name, value in scope.get("headers") or []:
            if name.lower() == b"authorization":
                auth = value.decode("latin-1")
                break
        resp = _auth_denied(scope.get("path", ""), auth)
        if resp is not None:
            await resp(scope, receive, send)
            return
        await self.app(scope, receive, send)


app.add_middleware(_AuthMiddleware)


# --------------------------------------------------------------------- endpoints
@app.get("/health")
async def health() -> dict:
    eng = STATE.engine
    sess_host = _session_total_bytes()
    return {
        "status": "ok" if eng is not None else "loading",
        "model": STATE.model_id,
        "engine": {
            "version": eng.version if eng else None,
            "ctx": eng.ctx if eng else None,
            "pos": eng.pos if eng else None,
            "init_s": round(eng.init_s, 1) if eng else None,
        },
        "uptime_s": round(time.time() - STATE.started, 1) if STATE.started else 0.0,
        "inflight": STATE.inflight,
        "waiting": STATE.waiting,
        "max_concurrent": STATE.max_concurrent,
        "active_jobs": eng.active_jobs if eng else 0,
        # Sprint A: queue-wait cap + telemetry and the refusal breakdown.
        "queue_timeout_s": QUEUE_TIMEOUT_S,
        "queue_wait_ms": {
            "last": round(STATE.queue_wait_ms_last, 3),
            "max": round(STATE.queue_wait_ms_max, 3),
            "n": STATE.queue_wait_n,
        },
        "refused_reasons": dict(STATE.refused_reasons),
        "vram": {
            "free_bytes": _free_vram_bytes(),
            "floor_bytes": VRAM_FLOOR_BYTES,
            "flash_prefill": _flash_prefill_enabled(),
            "score_cache_tokens": (
                0 if _flash_prefill_enabled() else (
                    _score_cache_tokens(eng.ctx) if eng else _SCORE_CACHE_DEFAULT
                )
            ),
        },
        "kv_pool": eng.pool_stats() if eng else None,
        "served": STATE.served,
        "cancelled": STATE.cancelled,
        "rejected": STATE.rejected,
        "refused": STATE.refused,
        "evicted": STATE.evicted,
        "errored": STATE.errored,
        "sessions": {
            "count": len(STATE.sessions),
            "max": STATE.max_sessions,
            "host_bytes": sess_host,
            "reserved_bytes": STATE.reserved_bytes,
            "host_budget_bytes": STATE.host_budget_bytes,
            "max_queue": STATE.max_queue,
            "idle_ttl_s": (
                int(SESSION_IDLE_TTL_S)
                if float(SESSION_IDLE_TTL_S).is_integer()
                else SESSION_IDLE_TTL_S
            ),
            "swept": STATE.swept,
            "users": sorted(STATE.sessions)[:32],
        },
        "draining": STATE.stopping,
        "auth_required": API_KEY is not None,
        "debug": DEBUG,
        "tool_calls": True,
        "sse_batch": _sse_batch_enabled(),
    }


@app.get("/v1/models")
async def models() -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id": STATE.model_id,
                "object": "model",
                "created": int(STATE.started or time.time()),
                "owned_by": "soniva-labs",
            }
        ],
    }


def _template_args(body) -> tuple[bool, dict]:
    """Resolve ``enable_thinking`` once and strip the duplicate from kwargs.

    ``render_chat`` takes ``enable_thinking`` explicitly, so passing it again
    through ``chat_template_kwargs`` raises ``TypeError: got multiple values for
    keyword argument`` and surfaced as HTTP 500. Precedence: the top-level
    ``enable_thinking`` field, then the kwargs copy, then the default (True).
    """
    kwargs = dict(body.chat_template_kwargs or {})
    kwargs.pop("add_generation_prompt", None)
    kw_thinking = kwargs.pop("enable_thinking", None)
    if body.enable_thinking is None:
        enable_thinking = True if kw_thinking is None else bool(kw_thinking)
    else:
        enable_thinking = body.enable_thinking
    return enable_thinking, kwargs


async def _start_stream(gen: "GenerationStream"):
    """Pull the first event so an engine failure that emitted no token can be
    answered as HTTP 500 before the response headers go out.

    Returns ``(first_item, iterator)``. Raises :class:`EngineFailure` when the
    engine aborted the job (``rc != 0``) before producing a single delta.
    """
    agen = gen.__aiter__()
    try:
        first = await agen.__anext__()
    except StopAsyncIteration:
        first = None
    meta = gen.meta or {}
    if first is None and meta.get("finish_reason") == "error":
        raise EngineFailure(meta)
    return first, agen


async def _replay(first, agen) -> AsyncIterator[tuple[str, str]]:
    """Re-emit the event pulled by :func:`_start_stream`, then drain the iterator."""
    if first is not None:
        yield first
    async for item in agen:
        yield item


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request):
    if body.n and body.n > 1:
        raise HTTPException(400, "n > 1 is not supported (single sequence per process)")
    if not body.messages:
        raise HTTPException(400, "messages must not be empty")

    enable_thinking, kwargs = _template_args(body)
    split_reasoning = DEFAULT_SPLIT_REASONING
    if body.soniva is not None and body.soniva.get("split_reasoning") is not None:
        split_reasoning = bool(body.soniva["split_reasoning"])
    # Qwen emits XML <tool_call> blocks when the template carries tool defs.
    # Parse them into OpenAI tool_calls only when the request asked for tools
    # (or opted in explicitly), so plain chat is byte-identical to before.
    parse_tools = wants_tool_parsing(
        body.tools,
        body.tool_choice,
        (body.soniva or {}).get("parse_tool_calls"),
    )
    messages = normalize_tool_arguments(
        [m.model_dump(exclude_none=True) for m in body.messages]
    )
    try:
        text = _tok().render_chat(
            messages,
            tools=body.tools,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            **kwargs,
        )
    except ValueError as exc:
        raise HTTPException(400, f"chat template error: {exc}") from exc

    prompt_ids = _tok().encode(text, add_special_tokens=False)
    _validate_prompt_ids(prompt_ids)
    # The template's generation prompt ends with ``<think>`` when thinking is on,
    # so the model's stream starts inside the block and only emits ``</think>``.
    start_in_think = bool(enable_thinking) and prompt_opens_think(text)
    max_tokens = _max_tokens(body, len(prompt_ids))
    temperature, top_p, top_k, rep = _sampling(body)
    stop = _norm_stop(body.stop)
    seed = _seed(body)

    user_base, session_key = _session_scope(
        request, body, prompt_ids, messages, body.tools
    )
    reservation = _reserve_for(prompt_ids, max_tokens, session_key)

    gen = GenerationStream(
        request,
        prompt_ids,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=rep,
        seed=seed,
        max_tokens=max_tokens,
        stop=stop,
        ignore_eos=body.ignore_eos,
        kind="chat",
        session_key=session_key,
        user_base=user_base,
        split_reasoning=split_reasoning,
        start_in_think=start_in_think,
        tool_calls=parse_tools,
        tool_schemas=build_parameter_schemas(body.tools) if parse_tools else None,
        reservation=reservation,
    )

    if not body.stream:
        async for _ in gen:
            pass
        meta = gen.meta or {}
        if meta.get("finish_reason") == "error":
            raise EngineFailure(meta)
        # OpenAI sets content to null when the turn is calls only; an empty
        # string would make clients treat the message as text.
        content = gen.content
        if gen.tool_calls and not content:
            content = None
        message = {"role": "assistant", "content": content}
        if gen.reasoning:
            message["reasoning_content"] = gen.reasoning
        if gen.tool_calls:
            message["tool_calls"] = gen.tool_calls
        choice = {
            "index": 0,
            "message": message,
            "finish_reason": meta.get("finish_reason", "stop"),
        }
        if body.soniva and body.soniva.get("return_token_ids"):
            choice["token_ids"] = meta.get("token_ids", [])
        return {
            "id": gen.rid,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": STATE.model_id,
            "system_fingerprint": "soniva-m4",
            "choices": [choice],
            "usage": _usage(meta.get("prompt_tokens", 0), meta.get("completion_tokens", 0)),
        }

    include_usage = bool((body.stream_options or {}).get("include_usage"))
    created = int(time.time())
    rid, model = gen.rid, STATE.model_id

    first, agen = await _start_stream(gen)

    async def event_stream() -> AsyncIterator[str]:
        try:
            yield _sse(
                _chunk(rid, created, model, {"role": "assistant", "content": ""})
            )
            async for kind, delta in _replay(first, agen):
                if kind == "reasoning":
                    yield _sse(_chunk(rid, created, model, {"reasoning_content": delta}))
                elif kind == "tool_call":
                    yield _sse(_chunk(rid, created, model, {"tool_calls": [delta]}))
                else:
                    yield _sse(_chunk(rid, created, model, {"content": delta}))
            meta = gen.meta or {}
            final = _chunk(
                rid, created, model, {}, finish=meta.get("finish_reason", "stop")
            )
            if body.soniva and body.soniva.get("return_token_ids"):
                final["choices"][0]["token_ids"] = meta.get("token_ids", [])
            yield _sse(final)
            if include_usage:
                yield _sse(
                    {
                        "id": rid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": _usage(
                            meta.get("prompt_tokens", 0), meta.get("completion_tokens", 0)
                        ),
                    }
                )
            yield "data: [DONE]\n\n"
        finally:
            # A client disconnect closes this generator at its yield (GeneratorExit):
            # close the generation iterator deterministically so the admission grant
            # is released and the engine job aborted now, not whenever GC finalizes it.
            await agen.aclose()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/v1/completions")
async def completions(body: CompletionRequest, request: Request):
    if body.n and body.n > 1:
        raise HTTPException(400, "n > 1 is not supported (single sequence per process)")
    prompt = body.prompt
    echo_prefix = ""
    if isinstance(prompt, str):
        prompt_ids = _tok().encode(prompt, add_special_tokens=False)
        echo_prefix = prompt if body.echo else ""
    elif isinstance(prompt, (list, tuple)) and all(isinstance(x, int) for x in prompt):
        prompt_ids = [int(x) for x in prompt]
        echo_prefix = _tok().decode(prompt_ids) if body.echo else ""
    elif isinstance(prompt, (list, tuple)) and len(prompt) == 1 and isinstance(prompt[0], str):
        prompt_ids = _tok().encode(prompt[0], add_special_tokens=False)
        echo_prefix = prompt[0] if body.echo else ""
    else:
        raise HTTPException(400, "prompt must be a string or a list of token ids")
    _validate_prompt_ids(prompt_ids)

    max_tokens = _max_tokens(body, len(prompt_ids))
    temperature, top_p, top_k, rep = _sampling(body)
    stop = _norm_stop(body.stop)
    seed = _seed(body)

    user_base, session_key = _session_scope(request, body, prompt_ids)
    reservation = _reserve_for(prompt_ids, max_tokens, session_key)

    gen = GenerationStream(
        request,
        prompt_ids,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=rep,
        seed=seed,
        max_tokens=max_tokens,
        stop=stop,
        ignore_eos=body.ignore_eos,
        kind="completion",
        session_key=session_key,
        user_base=user_base,
        split_reasoning=False,  # raw completions keep the text verbatim
        reservation=reservation,
    )

    if not body.stream:
        async for _ in gen:
            pass
        meta = gen.meta or {}
        if meta.get("finish_reason") == "error":
            raise EngineFailure(meta)
        choice = {
            "index": 0,
            "text": echo_prefix + gen.text,
            "finish_reason": meta.get("finish_reason", "stop"),
        }
        if body.soniva and body.soniva.get("return_token_ids"):
            choice["token_ids"] = meta.get("token_ids", [])
        return {
            "id": gen.rid,
            "object": "text_completion",
            "created": int(time.time()),
            "model": STATE.model_id,
            "choices": [choice],
            "usage": _usage(meta.get("prompt_tokens", 0), meta.get("completion_tokens", 0)),
        }

    include_usage = bool((body.stream_options or {}).get("include_usage"))
    created = int(time.time())
    rid, model = gen.rid, STATE.model_id

    first, agen = await _start_stream(gen)

    async def event_stream() -> AsyncIterator[str]:
        try:
            if echo_prefix:
                yield _sse(
                    {
                        "id": rid,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [
                            {"index": 0, "text": echo_prefix, "finish_reason": None}
                        ],
                    }
                )
            async for _kind, delta in _replay(first, agen):
                yield _sse(
                    {
                        "id": rid,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "text": delta, "finish_reason": None}],
                    }
                )
            meta = gen.meta or {}
            final = {
                "id": rid,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [
                    {"index": 0, "text": "", "finish_reason": meta.get("finish_reason", "stop")}
                ],
            }
            if body.soniva and body.soniva.get("return_token_ids"):
                final["choices"][0]["token_ids"] = meta.get("token_ids", [])
            yield _sse(final)
            if include_usage:
                yield _sse(
                    {
                        "id": rid,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": _usage(
                            meta.get("prompt_tokens", 0), meta.get("completion_tokens", 0)
                        ),
                    }
                )
            yield "data: [DONE]\n\n"
        finally:
            await agen.aclose()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if DEBUG:
    @app.get("/debug/last")
    async def debug_last() -> dict:
        """Last request metrics (token ids, ITL distribution); `--debug` only."""
        return {"last": METRICS.last}

    @app.get("/debug/sessions")
    async def debug_sessions() -> dict:
        """Per-user session state as the library sees it; `--debug` only.

        The server tracks hist_len analytically; this reads the engine's own
        counters (pos, hist_len, host bytes, swaps, allocation time), which is
        where a prefix-reuse bug shows up.
        """
        eng = STATE.engine
        if eng is None or not eng.has_sessions:
            return {"sessions": [], "note": "library has no session API"}
        out = []
        for key, info in sorted(STATE.sessions.items()):
            try:
                st = await asyncio.wrap_future(eng.session_stats(info.handle))
            except Exception as exc:  # stale handle after eviction
                st = {"error": str(exc)}
            out.append({"user": key, "handle": info.handle,
                        "server_hist_len": info.hist_len, **st})
        return {"sessions": out, "total_host_bytes": _session_total_bytes()}
