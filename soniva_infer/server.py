"""OpenAI-compatible FastAPI server over ``libsoniva_infer.so``.

Design (v0.2, M2):

* one engine process, one sequence, one ``soniva-engine`` thread (the ABI's
  threading contract);
* requests are serialised by an ``asyncio.Semaphore(1)`` and queued in the
  engine's job queue, so concurrent hits queue instead of crashing;
* the decode loop runs on the serving thread and pushes token ids into an
  ``asyncio.Queue`` via ``call_soon_threadsafe``; uvicorn only wakes to
  detokenize and write an SSE frame, so HTTP overhead does not enter the
  inter-token interval;
* cancellation sets a ``threading.Event`` checked between decode steps and
  always resets the engine (KV / GDN state / rings) afterwards.  A cancel that
  lands during prefill cannot interrupt the prefill; the next request queues
  behind the in-flight chunk.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import secrets
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .binding import EngineError, SonivaEngine, load_sampling
from .tokenizer import SonivaTokenizer

log = logging.getLogger("soniva.server")


# --------------------------------------------------------------------------- state
@dataclass
class ServingState:
    engine: Optional[SonivaEngine] = None
    tokenizer: Optional[SonivaTokenizer] = None
    model_id: str = "soniva"
    started: float = 0.0
    inflight: int = 0
    served: int = 0
    cancelled: int = 0
    sem: Optional[asyncio.Semaphore] = None
    metrics_path: Optional[str] = None


STATE = ServingState()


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
    soniva: Optional[dict] = None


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


# --------------------------------------------------------------------------- helpers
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
    mt = getattr(body, "max_completion_tokens", None) or getattr(body, "max_tokens", None)
    if mt is None:
        mt = int(os.environ.get("SONIVA_DEFAULT_MAX_TOKENS", "512"))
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
        self.meta: Optional[dict] = None
        self.text = ""
        self.stop_hit = False
        self.rid = f"{'chatcmpl' if kind == 'chat' else 'cmpl'}-{uuid.uuid4().hex[:24]}"
        self.t_request = time.perf_counter()

    async def __aiter__(self) -> AsyncIterator[str]:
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
        )

        async def watch_disconnect() -> None:
            """Poll the socket so a mid-stream close cancels within ~50 ms."""
            try:
                while True:
                    await asyncio.sleep(0.05)
                    if await self.request.is_disconnected():
                        cancel.set()
                        loop.call_soon_threadsafe(q.put_nowait, ("disconnect", None))
                        return
            except asyncio.CancelledError:
                return

        watcher = asyncio.create_task(watch_disconnect())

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

        STATE.inflight += 1
        try:
            sem = STATE.sem
            assert sem is not None
            async with sem:
                while True:
                    try:
                        item = await asyncio.wait_for(q.get(), timeout=600.0)
                    except asyncio.TimeoutError:
                        log.warning("req %s: no token for 600s, aborting", self.rid)
                        cancelled = True
                        cancel.set()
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
                        self.text += out
                        yield out
                if res is not None and not cancelled:
                    out = take(detok.flush(), final=True)
                    if out:
                        self.text += out
                        yield out
        except asyncio.CancelledError:
            cancelled = True
            cancel.set()
            raise
        finally:
            watcher.cancel()
            cancel.set()
            STATE.inflight -= 1
            if cancelled:
                STATE.cancelled += 1
            self._finish(res, cancelled)

    def _finish(self, res, cancelled: bool) -> None:
        prompt_tokens = len(self.prompt_ids)
        completion = len(res.token_ids) if res is not None else 0
        if cancelled or res is None:
            finish = "cancelled"
        elif self.stop_hit or res.hit_eos:
            finish = "stop"
        elif completion >= self.max_tokens:
            finish = "length"
        else:
            finish = "stop"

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
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion,
            "finish_reason": finish,
            "cancelled": cancelled,
            "ttft_ms": res.ttft_ms if res is not None else None,
            "queue_ms": res.queue_ms if res is not None else None,
            "prefill_ms": res.prefill_ms if res is not None else None,
            "rounds": rounds,
            "tokens_per_round": round(tokens_per_round, 3),
            "accepted_per_round": round(accepted_per_round, 3),
            "accept_hist": accept_hist,
            "round_p50_ms": _pct(round_ms, 0.50),
            "round_p90_ms": _pct(round_ms, 0.90),
            "round_p99_ms": _pct(round_ms, 0.99),
            "itl_p50_ms": _pct(itl, 0.50),
            "itl_p90_ms": _pct(itl, 0.90),
            "itl_p99_ms": _pct(itl, 0.99),
            "decode_tok_s": (completion / decode_s) if decode_s > 0 else 0.0,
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
        STATE.served += 1
        METRICS.write(self.meta)
        log.info(
            "req %s %s prompt=%d gen=%d finish=%s ttft=%.1fms rounds=%d "
            "tok/round=%.2f round_p50=%.2fms per-token=%.2fms decode=%.1ftok/s wall=%.0fms",
            self.rid,
            self.kind,
            prompt_tokens,
            completion,
            finish,
            self.meta["ttft_ms"] or 0.0,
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
        "system_fingerprint": "soniva-m3",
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
    STATE.started = time.time()
    log.info("loading tokenizer from %s", model_dir)
    STATE.tokenizer = SonivaTokenizer(model_dir)
    log.info("loading engine (max_ctx=%d)", max_ctx)
    STATE.engine = SonivaEngine(model_dir, max_ctx=max_ctx, lib_path=lib)
    STATE.sem = asyncio.Semaphore(1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load()
    log.info("serving %s on %s", STATE.model_id, _eng().version)
    yield
    if STATE.engine is not None:
        STATE.engine.close()


app = FastAPI(title="soniva-infer", version="0.1.0", lifespan=lifespan)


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
        "served": STATE.served,
        "cancelled": STATE.cancelled,
        "auth_required": API_KEY is not None,
        "debug": DEBUG,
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


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request):
    if body.n and body.n > 1:
        raise HTTPException(400, "n > 1 is not supported (single sequence per process)")
    if not body.messages:
        raise HTTPException(400, "messages must not be empty")

    enable_thinking = True if body.enable_thinking is None else body.enable_thinking
    kwargs = dict(body.chat_template_kwargs or {})
    kwargs.pop("add_generation_prompt", None)
    try:
        text = _tok().render_chat(
            [m.model_dump(exclude_none=True) for m in body.messages],
            tools=body.tools,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            **kwargs,
        )
    except ValueError as exc:
        raise HTTPException(400, f"chat template error: {exc}") from exc

    prompt_ids = _tok().encode(text, add_special_tokens=False)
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
        kind="chat",
    )

    if not body.stream:
        async for _ in gen:
            pass
        meta = gen.meta or {}
        choice = {
            "index": 0,
            "message": {"role": "assistant", "content": gen.text},
            "finish_reason": meta.get("finish_reason", "stop"),
        }
        if body.soniva and body.soniva.get("return_token_ids"):
            choice["token_ids"] = meta.get("token_ids", [])
        return {
            "id": gen.rid,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": STATE.model_id,
            "system_fingerprint": "soniva-m3",
            "choices": [choice],
            "usage": _usage(meta.get("prompt_tokens", 0), meta.get("completion_tokens", 0)),
        }

    include_usage = bool((body.stream_options or {}).get("include_usage"))
    created = int(time.time())
    rid, model = gen.rid, STATE.model_id

    async def event_stream() -> AsyncIterator[str]:
        yield _sse(
            _chunk(rid, created, model, {"role": "assistant", "content": ""})
        )
        async for delta in gen:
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
    )

    if not body.stream:
        async for _ in gen:
            pass
        meta = gen.meta or {}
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
        async for delta in gen:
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