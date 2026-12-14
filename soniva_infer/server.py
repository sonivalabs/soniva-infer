"""OpenAI-compatible FastAPI server over ``libsoniva_infer.so``.

Design (v0.2):

* one engine process, one graph-captured VRAM working set, one ``soniva-engine``
  thread (the ABI's threading contract);
* requests are serialised by an ``asyncio.Semaphore(1)`` and queued in the
  engine's job queue, so concurrent hits queue instead of crashing; the queue is
  bounded (``--max-queue``) and overflow is refused with HTTP 429;
* each request carries a **session key** (``X-Session-ID`` header, OpenAI ``user``
  field, or a hash of the bearer key).  One session per user: the engine binds
  that user's state into the VRAM working set (offloading whichever session was
  hot to pinned host RAM) and prefills only the delta against the stored history,
  so an interleaved turn costs a state swap plus a few hundred tokens instead of
  a full prefill;
* sessions beyond ``--max-sessions`` / ``--kv-pool-gb`` are dropped
  least-recently-used first;
* the decode loop runs on the serving thread and pushes token ids into an
  ``asyncio.Queue`` via ``call_soon_threadsafe``; uvicorn only wakes to
  detokenize and write an SSE frame, so HTTP overhead does not enter the
  inter-token interval;
* cancellation sets a ``threading.Event`` checked between decode steps **and**
  the library's cooperative prefill cancel, so a cancelled request stops within
  one 256-token chunk instead of after a 21-minute prefill;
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
import hashlib
import json
import logging
import math
import os
import re
import secrets
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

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

# A request is aborted if the engine emits no token for this long. It has to
# cover the longest prefill the server can accept: at ~5 ms/token a full
# 262144-token prompt needs ~1300 s, so the default only suits short contexts.
# Set SONIVA_TOKEN_TIMEOUT to raise it (seconds).
TOKEN_TIMEOUT = float(os.environ.get("SONIVA_TOKEN_TIMEOUT", "600"))

# Per-session VRAM cost, mirroring the library's pool layout (engine/snv_body.inc):
# 26 KV tensors (24 target + the drafter's 2) at 260 B/token/rank (E4M3 payload +
# one fp32 row scale) across 4 ranks, plus 143.6 MB/rank of fixed GDN/PLE state.
# Used for admission and LRU eviction against the --kv-pool-gb budget.
_SESS_KV_B_PER_TOKEN_PER_RANK = 6760
_SESS_FIXED_B_PER_RANK = 143_600_000
_SESS_RANKS = 4


def _est_session_bytes(hist_len: int) -> int:
    """VRAM bytes for a session whose history is `hist_len` tokens.

    The library grows its KV region by doubling from 8192 up to ctx, so bill the
    bucket, not the exact length.
    """
    cap = 8192
    while cap < hist_len and cap < 262144:
        cap *= 2
    return _SESS_RANKS * (_SESS_KV_B_PER_TOKEN_PER_RANK * cap + _SESS_FIXED_B_PER_RANK)


# --------------------------------------------------------------------------- state
@dataclass
class SessionInfo:
    handle: int
    hist_len: int = 0
    last_used: float = 0.0
    swaps: int = 0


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
    stopping: bool = False
    drain_reason: str = ""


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
    """Session key: X-Session-ID > OpenAI `user` > bearer-key hash > "anon".

    One session per key, so two conversations sharing a key overwrite each
    other.  The bearer hash keeps different API keys apart when no explicit id
    is sent.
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
    log.warning("drain (%s): cancelled %d in-flight request(s)", reason, n)


def _session_total_bytes() -> int:
    return sum(_est_session_bytes(s.hist_len) for s in STATE.sessions.values())


async def _evict_sessions(exclude: Optional[str], active: Optional[set] = None) -> None:
    """Drop least-recently-used sessions until both caps are satisfied.

    Runs while holding a serving slot.  Sessions with a request in flight are
    never evicted: the engine may be holding their state in the working set or
    in a suspended prefill run.
    """
    eng = STATE.engine
    if eng is None or not eng.has_sessions:
        return
    active = active or set()
    while True:
        total = _session_total_bytes()
        over_bytes = total > STATE.host_budget_bytes
        over_count = len(STATE.sessions) >= STATE.max_sessions and exclude not in STATE.sessions
        if not (over_bytes or over_count):
            return
        victims = [k for k in STATE.sessions if k != exclude and k not in active]
        if not victims:
            return
        victim = min(victims, key=lambda k: STATE.sessions[k].last_used)
        info = STATE.sessions.pop(victim)
        try:
            await asyncio.wrap_future(eng.session_destroy(info.handle))
            STATE.evicted += 1
            log.info(
                "evicted session %s (handle %d, hist %d, ~%.1f GiB host)",
                victim,
                info.handle,
                info.hist_len,
                _est_session_bytes(info.hist_len) / (1 << 30),
            )
        except Exception:
            log.exception("evicting session %s failed", victim)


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
    """Validate max_tokens against ctx before the prompt reaches the C ABI."""
    ctx = _eng().ctx
    if prompt_len <= 0:
        raise HTTPException(400, "empty prompt")
    if prompt_len >= ctx:
        raise HTTPException(
            400,
            f"prompt of {prompt_len} tokens does not fit ctx={ctx} "
            "(at least one output token must fit)",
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
        raise HTTPException(
            400,
            f"prompt of {len(prompt_ids)} tokens does not fit ctx={ctx} "
            "(at least one output token must fit)",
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
        split_reasoning: bool = True,
        start_in_think: bool = False,
        tool_calls: bool = False,
        tool_schemas: Optional[dict] = None,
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
        self.rid = f"{'chatcmpl' if kind == 'chat' else 'cmpl'}-{uuid.uuid4().hex[:24]}"
        self.t_request = time.perf_counter()

    async def __aiter__(self) -> AsyncIterator[tuple[str, str]]:
        """Yield ``("reasoning"|"content", text)`` deltas."""
        loop = asyncio.get_running_loop()
        q: "asyncio.Queue[tuple]" = asyncio.Queue()
        cancel = threading.Event()
        engine = _eng()

        def on_token(tid: int, idx: int, ts: float) -> None:
            loop.call_soon_threadsafe(q.put_nowait, ("tok", tid, ts))

        def on_end(res) -> None:
            try:
                loop.call_soon_threadsafe(q.put_nowait, ("end", res))
            except RuntimeError:
                pass

        eos = () if self.ignore_eos else tuple(_tok().eos_ids)

        async def watch_disconnect() -> None:
            """Poll the socket so a mid-stream close cancels within ~50 ms.

            Cancellation reaches the engine twice: the ``cancel`` event stops the
            decode loop between rounds, and ``soniva_cancel`` aborts an in-flight
            prefill at the next 256-token chunk boundary.
            """
            try:
                while True:
                    await asyncio.sleep(0.05)
                    if await self.request.is_disconnected():
                        cancel.set()
                        try:
                            engine.cancel()
                        except Exception:
                            log.exception("engine.cancel on disconnect raised")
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

        # Admission: bounded queue, then one serving slot.  Queue depth is
        # checked before waiting, so a swarm of agents gets 429 instead of
        # unbounded latency.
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
        acquired = False
        STATE.active_cancels.add(cancel)
        watcher: Optional[asyncio.Task] = None
        t_admit = time.perf_counter()
        try:
            sem = STATE.sem
            assert sem is not None
            async with sem:
                acquired = True
                queue_wait_ms = (time.perf_counter() - t_admit) * 1e3
                STATE.waiting -= 1
                await _evict_sessions(exclude=self.session_key, active=STATE.active_keys)
                # A client that gave up while queued should not cost a prefill.
                if await self.request.is_disconnected():
                    cancelled = True
                    return
                watcher = asyncio.create_task(watch_disconnect())
                STATE.active_keys.add(self.session_key)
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
                    on_token=on_token,
                    on_end=on_end,
                    session_key=self.session_key,
                )
                self._queue_wait_ms = queue_wait_ms
                while True:
                    try:
                        item = await asyncio.wait_for(q.get(), timeout=TOKEN_TIMEOUT)
                    except asyncio.TimeoutError:
                        log.warning("req %s: no token for %.0fs, aborting", self.rid, TOKEN_TIMEOUT)
                        cancelled = True
                        cancel.set()
                        engine.cancel()
                        break
                    if item[0] == "end":
                        res = item[1]
                        break
                    if item[0] == "disconnect":
                        cancelled = True
                        break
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
            cancelled = True
            cancel.set()
            try:
                engine.cancel()
            except Exception:
                pass
            raise
        finally:
            if watcher is not None:
                watcher.cancel()
            cancel.set()
            STATE.active_cancels.discard(cancel)
            STATE.inflight -= 1
            if not acquired and STATE.waiting > 0:
                STATE.waiting -= 1
            if cancelled:
                STATE.cancelled += 1
            self._finish(res, cancelled)
            STATE.active_keys.discard(self.session_key)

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
            info.last_used = time.monotonic()
            info.swaps += 1 if res.swap else 0
            self.meta["session_hist_tokens"] = hist_len
            self.meta["session_host_bytes"] = _est_session_bytes(hist_len)
        STATE.served += 1
        METRICS.write(self.meta)
        if finish == "error":
            log.error("req %s %s user=%s FAILED in engine: %s",
                      self.rid, self.kind, self.session_key, engine_error)
        log.info(
            "req %s %s user=%s prompt=%d gen=%d finish=%s ttft=%.1fms "
            "cache=%d delta=%d swap=%.1fms rounds=%d tok/round=%.2f "
            "round_p50=%.2fms per-token=%.2fms decode=%.1ftok/s wall=%.0fms",
            self.rid,
            self.kind,
            self.session_key,
            prompt_tokens,
            completion,
            finish,
            self.meta["ttft_ms"] or 0.0,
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
    log.info(
        "session policy: max_sessions=%d max_queue=%d max_concurrent=%d "
        "kv_pool=%.1f GiB sessions=%s",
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
    yield
    if STATE.engine is not None:
        # close() cancels any in-flight prefill before joining the engine thread,
        # so the process does not exit while the working set is still held.
        t0 = time.perf_counter()
        STATE.engine.close()
        log.info("engine closed in %.1fs", time.perf_counter() - t0)


app = FastAPI(title="soniva-infer", version="0.2.4", lifespan=lifespan)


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


@app.middleware("http")
async def _require_api_key(request: Request, call_next):
    """Bearer auth for every route except the liveness probe."""
    key = API_KEY
    if key is None or request.url.path == "/health":
        return await call_next(request)
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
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
    return await call_next(request)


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
        "kv_pool": eng.pool_stats() if eng else None,
        "served": STATE.served,
        "cancelled": STATE.cancelled,
        "rejected": STATE.rejected,
        "evicted": STATE.evicted,
        "errored": STATE.errored,
        "sessions": {
            "count": len(STATE.sessions),
            "max": STATE.max_sessions,
            "host_bytes": sess_host,
            "host_budget_bytes": STATE.host_budget_bytes,
            "max_queue": STATE.max_queue,
            "users": sorted(STATE.sessions)[:32],
        },
        "draining": STATE.stopping,
        "auth_required": API_KEY is not None,
        "debug": DEBUG,
        "tool_calls": True,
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
        session_key=_user_key(request, body),
        split_reasoning=split_reasoning,
        start_in_think=start_in_think,
        tool_calls=parse_tools,
        tool_schemas=build_parameter_schemas(body.tools) if parse_tools else None,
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
        session_key=_user_key(request, body),
        split_reasoning=False,  # raw completions keep the text verbatim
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
