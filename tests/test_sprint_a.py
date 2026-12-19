"""Sprint A — stability & hang-class hardening tests.

Covers the four deliverables of backlog #2 / #9 on the serving layer and the
Python binding (no GPU, no checkpoint required):

    python3 -m unittest tests.test_sprint_a -v

1. FIFO queue-wait timeout (``SONIVA_QUEUE_TIMEOUT_S``): a waiter that cannot be
   admitted in time fails fast with an OpenAI-format HTTP 503 ``queue_timeout``,
   leaves zero leaked ``reserved_bytes`` / ``active_keys``, and never lets a
   later arrival jump the queue head;
2. VRAM-floor 503 ``insufficient_vram`` before the engine is called (arrival and
   post-queue checks), with the transient S/P scratch bound arithmetic;
3. a client disconnect mid-prefill aborts the prefill at the next chunk
   boundary (binding + serving layer) instead of running to completion, and
   leaves ``/health`` clean (``inflight == 0``, ``active_jobs == 0``,
   ``reserved_bytes == 0``);
4. ``AR_SPIN_LIMIT`` expiry surfaces as ``SONIVA_E_AR_TIMEOUT`` (-10): the
   binding raises an ``AllReduce`` engine error and the request fails cleanly.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import sys
import threading
import time
import unittest
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from soniva_infer import binding, server  # noqa: E402
from soniva_infer.binding import E_AR_TIMEOUT, E_CANCELLED, EngineError, GenResult, SonivaEngine, _Job  # noqa: E402

USER = "desk-harness"

_STATE_FIELDS = (
    "engine", "tokenizer", "model_id", "started", "inflight", "waiting", "served",
    "cancelled", "rejected", "refused", "evicted", "errored", "swept", "sem",
    "metrics_path", "max_queue", "max_sessions", "max_concurrent",
    "host_budget_bytes", "sessions", "active_keys", "active_cancels",
    "reserved_bytes", "refused_reasons", "queue_wait_ms_last",
    "queue_wait_ms_max", "queue_wait_n", "admission", "stopping", "drain_reason",
    "orphan_seen", "sweeper",
)


# --------------------------------------------------------------------- stubs
class _Tokenizer:
    vocab_size = 2048
    eos_ids = [0]
    generation_defaults = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}

    def render_chat(self, messages, tools=None, add_generation_prompt=True,
                    enable_thinking=True, **kwargs):
        return "\n".join(f"{m['role']}:{m.get('content')}" for m in messages)

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % self.vocab_size for c in text]

    def decode(self, ids):
        return ""

    def new_stream(self):
        return _CharDetok()


class _CharDetok:
    def push(self, tid):
        return chr(32 + int(tid) % 95)

    def flush(self):
        return ""


class _FakeRequest:
    def __init__(self, disconnected: bool = False) -> None:
        self.disconnected = disconnected

    async def is_disconnected(self) -> bool:
        return self.disconnected


class _FakeEngine:
    """Session-aware fake engine tracking live handles and pool bytes."""

    ctx = 400_000
    vocab = 2048
    version = "stub-sprint-a"
    pos = 0
    init_s = 0.0
    active_jobs = 0
    has_sessions = True

    def __init__(self) -> None:
        self.live_hist: dict[int, int] = {}
        self.orphans: dict[int, dict] = {}
        self.destroyed: list[int] = []
        self.calls: list[dict] = []
        self.handles: dict[str, int] = {}
        self.gen_tokens = 4

    def pool_stats(self):
        committed = sum(server._est_session_bytes(h) for h in self.live_hist.values())
        return {"committed_bytes": committed, "budget_bytes": 16 << 30, "tokens": 0}

    def _done(self, value):
        fut: concurrent.futures.Future = concurrent.futures.Future()
        fut.set_result(value)
        return fut

    def session_destroy(self, handle):
        h = int(handle)
        self.destroyed.append(h)
        self.live_hist.pop(h, None)
        self.orphans.pop(h, None)
        return self._done(0)

    def session_lru(self, max_n: int = 64):
        return self._done((list(self.live_hist) + list(self.orphans))[:max_n])

    def session_stats(self, handle):
        h = int(handle)
        if h in self.orphans:
            return self._done(dict(self.orphans[h]))
        return self._done({"hist_len": self.live_hist.get(h, 0),
                           "last_used_ms": time.monotonic() * 1000.0})

    def cancel(self):
        pass

    def generate(self, prompt_ids, *, session_key="anon", max_tokens=8,
                 on_end=None, on_token=None, cancel=None, **kwargs):
        key = session_key or "anon"
        self.calls.append({"key": key, "prompt_tokens": len(prompt_ids),
                           "max_tokens": max_tokens})
        old = self.live_hist.get(self.handles.get(key, -1), 0)
        handle = self.handles.setdefault(key, len(self.handles) + 1)
        self.live_hist[handle] = len(prompt_ids) + self.gen_tokens
        gen = [7] * max(1, min(self.gen_tokens, max_tokens))
        res = GenResult()
        res.session = handle
        res.reused_tokens = 0
        res.prefill_delta_tokens = len(prompt_ids)
        res.token_ids = gen
        res.hit_eos = True
        res.step_ms = [1.0] * len(gen)
        res.round_tokens = [1] * len(gen)
        res.t_submit = time.perf_counter()
        res.t_first_token = time.perf_counter()
        res.t_end = time.perf_counter()
        if on_end is not None:
            on_end(res)
        fut: concurrent.futures.Future = concurrent.futures.Future()
        fut.set_result(res)
        return fut


class _PrefillEngine(_FakeEngine):
    """Chunked-prefill stub that only aborts between chunks on its cancel event.

    ``active_jobs`` stays 1 while the worker thread runs; the worker checks the
    job's cancel event at every chunk boundary (the binding's contract) and ends
    the job with ``res.cancelled = True`` without emitting tokens.
    """

    ctx = 1_000_000

    def __init__(self, chunk: int = 100, chunk_s: float = 0.01) -> None:
        super().__init__()
        self.chunk = chunk
        self.chunk_s = chunk_s
        self.chunks_total = 0
        self.chunks_done = 0
        self.cancel_job_calls = 0
        self.last_result: GenResult | None = None
        self._threads: list[threading.Thread] = []
        self.started = threading.Event()

    @property
    def active_jobs(self):  # type: ignore[override]
        return sum(1 for t in self._threads if t.is_alive())

    def generate(self, prompt_ids, *, session_key="anon", max_tokens=8,
                 on_end=None, on_token=None, cancel=None, **kwargs):
        key = session_key or "anon"
        self.calls.append({"key": key, "prompt_tokens": len(prompt_ids),
                           "max_tokens": max_tokens})
        self.chunks_total = (len(prompt_ids) + self.chunk - 1) // self.chunk
        self.chunks_done = 0
        fut: concurrent.futures.Future = concurrent.futures.Future()

        def run() -> None:
            res = GenResult()
            res.session = self.handles.setdefault(key, len(self.handles) + 1)
            res.t_submit = time.perf_counter()
            res.t_prefill_start = res.t_submit
            res.t_job_start = res.t_submit
            for _ in range(self.chunks_total):
                if cancel is not None and cancel.is_set():
                    res.cancelled = True
                    res.prefill_delta_tokens = self.chunks_done * self.chunk
                    res.t_prefill_end = time.perf_counter()
                    res.t_end = res.t_prefill_end
                    self.last_result = res
                    if on_end is not None:
                        on_end(res)
                    if not fut.done():
                        fut.set_result(res)
                    return
                time.sleep(self.chunk_s)
                self.chunks_done += 1
                self.started.set()
            # Full prefill finished (should not happen when the test disconnects).
            res.prefill_delta_tokens = len(prompt_ids)
            res.t_prefill_end = time.perf_counter()
            res.token_ids = [7]
            res.hit_eos = True
            res.step_ms = [1.0]
            res.round_tokens = [1]
            res.t_first_token = res.t_prefill_end
            res.t_end = res.t_prefill_end
            self.last_result = res
            if on_end is not None:
                on_end(res)
            if not fut.done():
                fut.set_result(res)

        th = threading.Thread(target=run, name="stub-prefill", daemon=True)
        self._threads.append(th)
        th.start()
        return fut

    def cancel_job(self, cancel):
        self.cancel_job_calls += 1
        cancel.set()


class _Recorder:
    path = None

    def __init__(self) -> None:
        self.last = None
        self.records: list[dict] = []

    def write(self, rec: dict) -> None:
        self.last = rec
        self.records.append(rec)


class _Harness:
    def __init__(self, engine, *, max_sessions: int = 16, max_concurrent: int = 4,
                 host_budget_bytes: int = 64 << 30, max_queue: int = 8) -> None:
        self.engine = engine
        self.max_sessions = max_sessions
        self.max_concurrent = max_concurrent
        self.host_budget_bytes = host_budget_bytes
        self.max_queue = max_queue
        self.snap: dict = {}
        self.recorder = _Recorder()

    def __enter__(self):
        self.snap = {f: getattr(server.STATE, f) for f in _STATE_FIELDS}
        self.snap["METRICS"] = server.METRICS
        self.snap["API_KEY"] = server.API_KEY
        server.STATE.engine = self.engine  # type: ignore[assignment]
        server.STATE.tokenizer = _Tokenizer()  # type: ignore[assignment]
        server.STATE.model_id = "stub"
        server.STATE.started = time.time()
        server.STATE.inflight = 0
        server.STATE.waiting = 0
        server.STATE.served = 0
        server.STATE.cancelled = 0
        server.STATE.rejected = 0
        server.STATE.refused = 0
        server.STATE.evicted = 0
        server.STATE.errored = 0
        server.STATE.swept = 0
        server.STATE.sem = asyncio.Semaphore(self.max_concurrent)
        server.STATE.max_queue = self.max_queue
        server.STATE.max_sessions = self.max_sessions
        server.STATE.max_concurrent = self.max_concurrent
        server.STATE.host_budget_bytes = self.host_budget_bytes
        server.STATE.sessions = {}
        server.STATE.active_keys = set()
        server.STATE.active_cancels = set()
        server.STATE.reserved_bytes = 0
        server.STATE.refused_reasons = {}
        server.STATE.queue_wait_ms_last = 0.0
        server.STATE.queue_wait_ms_max = 0.0
        server.STATE.queue_wait_n = 0
        server.STATE.admission = server.AdmissionGate(self.max_concurrent)
        server.STATE.stopping = False
        server.STATE.drain_reason = ""
        server.STATE.orphan_seen = {}
        server.STATE.sweeper = None
        server.API_KEY = None
        server.METRICS = self.recorder  # type: ignore[assignment]
        return self

    def __exit__(self, *exc):
        for f, v in self.snap.items():
            if f in ("METRICS", "API_KEY"):
                setattr(server, f, v)
            else:
                setattr(server.STATE, f, v)


def _chat(text: str, *, max_tokens: int = 8, **kw) -> dict:
    body = {
        "model": "qwen",
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "enable_thinking": False,
        "user": USER,
    }
    body.update(kw)
    return body


def _stream(request, prompt_ids, **overrides: Any) -> "server.GenerationStream":
    kw: dict[str, Any] = dict(
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        seed=0,
        max_tokens=8,
        stop=[],
        ignore_eos=False,
        kind="chat",
        session_key="user:u#rsprinta",
        user_base="user:u",
    )
    kw.update(overrides)
    return server.GenerationStream(request, prompt_ids, **kw)


async def _health() -> dict:
    return await server.health()


# ----------------------------------------------------------- 1. queue timeout
class QueueTimeoutTest(unittest.TestCase):
    def test_fifo_head_times_out_cleanly_and_next_waiter_is_not_jumped(self):
        engine = _FakeEngine()
        with _Harness(engine, max_concurrent=1) as _h:
            async def go():
                gate = server.STATE.admission
                self.assertIsInstance(gate, server.AdmissionGate)
                holder = await gate.acquire(server._reservation(100, 1), "user:hold#r0")
                holder_bytes = holder.reservation.marginal_bytes
                self.assertEqual(server.STATE.reserved_bytes, holder_bytes)

                first = asyncio.create_task(
                    gate.acquire(server._reservation(100, 1), "user:a#r1", timeout_s=0.10)
                )
                second = asyncio.create_task(
                    gate.acquire(server._reservation(100, 1), "user:b#r2", timeout_s=5.0)
                )
                for _ in range(50):
                    await asyncio.sleep(0.005)
                    if gate.waiting() >= 2:
                        break
                self.assertEqual(gate.waiting(), 2, "both waiters queued")
                self.assertEqual([w.session_key for w in gate._waiters],
                                 ["user:a#r1", "user:b#r2"], "FIFO arrival order")

                with self.assertRaises(server.AdmissionRefused) as cm:
                    await asyncio.wait_for(first, 2.0)
                exc = cm.exception
                self.assertEqual(exc.status_code, 503)
                self.assertEqual(exc.code, "queue_timeout")
                self.assertIn("queue timeout", exc.message)
                # No leaked grant bytes or active keys; the surviving waiter is
                # now the FIFO head and was NOT jumped by anything.
                self.assertEqual(server.STATE.reserved_bytes, holder_bytes)
                self.assertEqual(server.STATE.active_keys, {"user:hold#r0"})
                self.assertEqual(gate.waiting(), 1)
                self.assertEqual([w.session_key for w in gate._waiters], ["user:b#r2"])
                self.assertEqual(server.STATE.refused, 1)
                self.assertEqual(server.STATE.refused_reasons, {"queue_timeout": 1})
                self.assertEqual(server.STATE.queue_wait_n, 1,
                                 "only the holder has been admitted so far")

                gate.release(holder)
                for _ in range(20):
                    await asyncio.sleep(0.005)
                    if second.done():
                        break
                grant2 = await asyncio.wait_for(second, 2.0)
                self.assertEqual(grant2.session_key, "user:b#r2")
                self.assertEqual(server.STATE.reserved_bytes, grant2.reservation.marginal_bytes)
                self.assertEqual(server.STATE.active_keys, {"user:b#r2"})
                self.assertEqual(server.STATE.queue_wait_n, 2)
                gate.release(grant2)
                self.assertEqual(server.STATE.reserved_bytes, 0)
                self.assertEqual(server.STATE.active_keys, set())

            asyncio.run(go())

    def test_route_returns_503_queue_timeout_in_openai_shape(self):
        engine = _FakeEngine()
        old_timeout = server.QUEUE_TIMEOUT_S
        with _Harness(engine, max_concurrent=1) as _h:
            async def go():
                server.QUEUE_TIMEOUT_S = 0.15
                gate = server.STATE.admission
                holder = await gate.acquire(server._reservation(100, 1), "user:hold#r0")
                holder_bytes = holder.reservation.marginal_bytes
                import httpx

                transport = httpx.ASGITransport(app=server.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    r = await c.post("/v1/chat/completions", json=_chat("hello"))
                self.assertEqual(r.status_code, 503, r.text)
                err = r.json()["error"]
                self.assertEqual(err["type"], "server_error")
                self.assertEqual(err["code"], "queue_timeout")
                self.assertIn("queue timeout", err["message"])
                self.assertEqual(engine.calls, [], "refused request never reached the engine")
                self.assertEqual(server.STATE.inflight, 0)
                self.assertEqual(server.STATE.waiting, 0)
                self.assertEqual(server.STATE.served, 0)
                self.assertEqual(server.STATE.errored, 0)
                self.assertEqual(server.STATE.reserved_bytes, holder_bytes)
                self.assertEqual(server.STATE.active_keys, {"user:hold#r0"})
                self.assertEqual(server.STATE.refused_reasons.get("queue_timeout"), 1)
                gate.release(holder)
                self.assertEqual(server.STATE.reserved_bytes, 0)
                self.assertEqual(server.STATE.active_keys, set())

            try:
                asyncio.run(go())
            finally:
                server.QUEUE_TIMEOUT_S = old_timeout


# ------------------------------------------------------------ 2. VRAM floor
class VramFloorTest(unittest.TestCase):
    def test_score_scratch_arithmetic_matches_engine_geometry(self):
        # 9216 B/token/rank above the 16384-token resident S/P buffer on the
        # legacy path (SONIVA_FLASH_PREFILL=0); 0 on the fused path (default).
        old = os.environ.get("SONIVA_FLASH_PREFILL")
        try:
            os.environ["SONIVA_FLASH_PREFILL"] = "0"
            self.assertEqual(server._est_transient_score_bytes(16384, 262144), 0)
            self.assertEqual(server._est_transient_score_bytes(16500, 262144),
                             (16640 - 16384) * 9216)
            self.assertEqual(server._est_transient_score_bytes(262144, 262144),
                             (262144 - 16384) * 9216)
            os.environ.pop("SONIVA_FLASH_PREFILL", None)   # default: fused attention
            self.assertEqual(server._est_transient_score_bytes(262144, 262144), 0)
            self.assertEqual(server._est_transient_score_bytes(65536, 262144), 0)
            os.environ["SONIVA_FLASH_PREFILL"] = "1"
            self.assertEqual(server._est_transient_score_bytes(65536, 262144), 0)
        finally:
            if old is None:
                os.environ.pop("SONIVA_FLASH_PREFILL", None)
            else:
                os.environ["SONIVA_FLASH_PREFILL"] = old

    def test_low_free_vram_refuses_503_insufficient_vram_before_prefill(self):
        engine = _FakeEngine()
        old_probe = server._free_vram_bytes
        old_floor = server.VRAM_FLOOR_BYTES
        try:
            server._free_vram_bytes = lambda: 512 << 20  # 0.5 GiB < 1 GiB floor
            with _Harness(engine) as _h:
                async def go():
                    import httpx

                    transport = httpx.ASGITransport(app=server.app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                        r = await c.post("/v1/chat/completions", json=_chat("hello"))
                    return r

                r = asyncio.run(go())
                self.assertEqual(r.status_code, 503, r.text)
                err = r.json()["error"]
                self.assertEqual(err["code"], "insufficient_vram")
                self.assertEqual(err["type"], "server_error")
                self.assertIn("below the admission floor", err["message"])
                self.assertEqual(engine.calls, [], "no prefill started")
                self.assertEqual(server.STATE.served, 0)
                self.assertEqual(server.STATE.errored, 0)
                self.assertEqual(server.STATE.inflight, 0)
                self.assertEqual(server.STATE.reserved_bytes, 0)
                self.assertEqual(server.STATE.active_keys, set())
                self.assertEqual(server.STATE.refused_reasons.get("insufficient_vram"), 1)
        finally:
            server._free_vram_bytes = old_probe
            server.VRAM_FLOOR_BYTES = old_floor

    def test_post_queue_vram_floor_refusal_releases_grant(self):
        engine = _FakeEngine()
        old_probe = server._free_vram_bytes
        try:
            values = iter([8 << 30, 256 << 20])  # enough at arrival, gone by prefill
            server._free_vram_bytes = lambda: next(values, 256 << 20)
            with _Harness(engine) as _h:
                async def go():
                    import httpx

                    transport = httpx.ASGITransport(app=server.app)
                    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                        r = await c.post("/v1/chat/completions", json=_chat("hello"))
                    return r

                r = asyncio.run(go())
                self.assertEqual(r.status_code, 503, r.text)
                self.assertEqual(r.json()["error"]["code"], "insufficient_vram")
                self.assertEqual(engine.calls, [])
                self.assertEqual(server.STATE.inflight, 0)
                self.assertEqual(server.STATE.waiting, 0)
                self.assertEqual(server.STATE.reserved_bytes, 0)
                self.assertEqual(server.STATE.active_keys, set())
                self.assertEqual(server.STATE.admission.active, 0)
                self.assertEqual(server.STATE.served, 0)
                self.assertEqual(server.STATE.errored, 0)
        finally:
            server._free_vram_bytes = old_probe

    def test_healthy_vram_passes_and_health_exposes_floor(self):
        engine = _FakeEngine()
        old_probe = server._free_vram_bytes
        try:
            server._free_vram_bytes = lambda: 8 << 30
            with _Harness(engine) as _h:
                async def go():
                    r = await server.health()
                    return r

                h = asyncio.run(go())
                self.assertEqual(h["vram"]["free_bytes"], 8 << 30)
                self.assertEqual(h["vram"]["floor_bytes"], server.VRAM_FLOOR_BYTES)
                self.assertIn("queue_timeout_s", h)
                self.assertIn("queue_wait_ms", h)
                self.assertIn("refused_reasons", h)
        finally:
            server._free_vram_bytes = old_probe


# ----------------------------------------- 3. mid-prefill disconnect abort
class MidPrefillDisconnectTest(unittest.TestCase):
    def test_client_disconnect_mid_prefill_aborts_at_chunk_boundary_and_health_clean(self):
        engine = _PrefillEngine(chunk=100, chunk_s=0.01)
        with _Harness(engine, max_concurrent=2) as _h:
            async def go():
                req = _FakeRequest()
                prompt = [1] * 2005  # 21 chunks of 100
                key = "user:u#rprefill00000"
                gen = _stream(req, prompt, session_key=key, max_tokens=4)
                agen = gen.__aiter__()
                nxt = asyncio.create_task(agen.__anext__())

                for _ in range(200):
                    await asyncio.sleep(0.005)
                    if engine.chunks_done >= 2:
                        break
                self.assertGreaterEqual(engine.chunks_done, 2, "prefill started")
                self.assertLess(engine.chunks_done, engine.chunks_total,
                                "prefill still in progress")
                self.assertEqual(engine.active_jobs, 1)
                self.assertEqual(server.STATE.inflight, 1)
                self.assertGreater(server.STATE.reserved_bytes, 0)

                # Client closes the tab mid-prefill.
                req.disconnected = True
                with self.assertRaises(StopAsyncIteration):
                    await asyncio.wait_for(nxt, 2.0)

                # The worker stops at the next chunk boundary well before the
                # full prompt would have completed.
                for _ in range(200):
                    await asyncio.sleep(0.005)
                    if engine.active_jobs == 0:
                        break
                self.assertEqual(engine.cancel_job_calls, 1)
                self.assertEqual(engine.active_jobs, 0, "prefill worker stopped")
                self.assertLess(engine.chunks_done, engine.chunks_total,
                                "aborted before full prompt completion")
                res = engine.last_result
                self.assertIsNotNone(res)
                self.assertTrue(res.cancelled)
                self.assertEqual(res.token_ids, [])
                self.assertEqual(res.prefill_delta_tokens, engine.chunks_done * engine.chunk)

                h = await _health()
                self.assertEqual(h["inflight"], 0)
                self.assertEqual(h["waiting"], 0)
                self.assertEqual(h["active_jobs"], 0)
                self.assertEqual(h["sessions"]["reserved_bytes"], 0)
                self.assertEqual(h["cancelled"], 1)
                self.assertEqual(h["errored"], 0)
                self.assertEqual(server.STATE.active_keys, set())
                self.assertEqual(server.STATE.admission.active, 0)

            asyncio.run(go())

    def test_binding_prefill_aborts_on_cancel_and_reports_partial_delta(self):
        eng = SonivaEngine.__new__(SonivaEngine)
        eng._has_sessions = True
        eng._has_vocab = False
        eng._active = []
        eng._bind = lambda job: None  # type: ignore[assignment]

        cancel = threading.Event()

        class _Lib:
            def __init__(self):
                self.slices = 0
                self.completed = 0
                self.cancel_pending = False
                self.cancel_calls = 0
                self.total = 4096
                self.per_slice = 128

            def soniva_cancel(self):
                self.cancel_calls += 1
                self.cancel_pending = True
                return 0

            def soniva_prefill_slice(self, budget, done, pf):
                self.slices += 1
                if self.slices == 2:
                    cancel.set()  # client disconnects during chunk 2
                if self.cancel_pending:
                    self.cancel_pending = False
                    pf._obj.value = self.completed
                    done._obj.value = 1
                    return E_CANCELLED
                self.completed += self.per_slice
                pf._obj.value = self.completed
                done._obj.value = 1 if self.completed >= self.total else 0
                return 0

        lib = _Lib()
        eng._lib = lib
        job = _Job(
            ids=[1] * 4096, max_tokens=4, temperature=0.0, top_p=1.0, top_k=0,
            repetition_penalty=1.0, seed=0, eos_ids=(), cancel=cancel,
            on_token=None, on_end=None, t_submit=time.perf_counter(),
            session_key="user:u#rprefill00000",
        )
        job.state = "prefill"
        job.handle = 3
        job.res.reused_tokens = 0
        job.res.session = 3

        # Exclusive fast path loops slices until done; the cancel event is seen
        # at the loop boundary and the library flag aborts the following slice.
        eng._prefill(job, exclusive=True)

        self.assertTrue(job.res.cancelled)
        self.assertEqual(job.state, "done")
        self.assertEqual(lib.slices, 3, "cancel raised before the next slice aborts it")
        self.assertEqual(lib.cancel_calls, 1)
        self.assertEqual(job.res.prefill_delta_tokens, 2 * 128,
                         "partial prefill reported (completed chunks before the cancelled slice)")
        self.assertGreater(job.res.t_prefill_end, job.res.t_prefill_start)


# --------------------------------------------------- 4. AR_SPIN_LIMIT surface
class ArSpinLimitTest(unittest.TestCase):
    def _bare_engine(self, lib):
        eng = SonivaEngine.__new__(SonivaEngine)
        eng._lib = lib
        eng._active = []
        eng._has_sessions = True
        eng._has_vocab = False
        eng._bind = lambda job: None  # type: ignore[assignment]
        return eng

    def _job(self, cancel, ends=None):
        job = _Job(
            ids=[1, 2, 3], max_tokens=10, temperature=0.0, top_p=1.0, top_k=0,
            repetition_penalty=1.0, seed=0, eos_ids=(), cancel=cancel,
            on_token=None, on_end=(ends.append if ends is not None else None),
            t_submit=time.perf_counter(), session_key="user:u#rar000",
        )
        job.state = "decode"
        job.handle = 1
        return job

    def test_abi_code_constant(self):
        self.assertEqual(E_AR_TIMEOUT, -10)

    def test_prefill_slice_ar_timeout_raises_engine_error(self):
        eng = self._bare_engine(None)

        class _Lib:
            def soniva_prefill_slice(self, budget, done, pf):
                pf._obj.value = 128
                done._obj.value = 1
                return E_AR_TIMEOUT

        eng._lib = _Lib()
        job = self._job(threading.Event())
        job.state = "prefill"
        job.handle = 2
        with self.assertRaises(EngineError) as cm:
            eng._prefill(job, exclusive=True)
        self.assertIn("AR_SPIN_LIMIT", str(cm.exception))
        self.assertIn("AllReduce", str(cm.exception))

    def test_decode_step_ar_timeout_fails_job_cleanly(self):
        class _Lib:
            def soniva_step(self, cfg, out, n_out):
                return E_AR_TIMEOUT

        ends: list = []
        eng = self._bare_engine(_Lib())
        job = self._job(threading.Event(), ends)
        eng._active = [job]
        eng._schedule()

        self.assertEqual(job.res.rc, -1)
        self.assertIn("AllReduce", job.res.error or "")
        self.assertIn("AR_SPIN_LIMIT", job.res.error or "")
        self.assertEqual(job.state, "done")
        self.assertEqual(len(ends), 1)
        self.assertEqual(eng.active_jobs, 0)

    def test_route_surfaces_ar_timeout_as_500_engine_error(self):
        engine = _FakeEngine()

        def generate(prompt_ids, *, session_key="anon", max_tokens=8,
                     on_end=None, on_token=None, **kwargs):
            res = GenResult()
            res.session = 1
            res.rc = -1
            res.error = "soniva_step rc=-10 (round 0: cross-rank AllReduce spin limit expired)"
            res.t_submit = time.perf_counter()
            res.t_first_token = time.perf_counter()
            res.t_end = res.t_first_token
            if on_end is not None:
                on_end(res)
            fut: concurrent.futures.Future = concurrent.futures.Future()
            fut.set_result(res)
            return fut

        engine.generate = generate  # type: ignore[assignment]
        with _Harness(engine) as _h:
            async def go():
                import httpx

                transport = httpx.ASGITransport(app=server.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    return await c.post("/v1/chat/completions", json=_chat("hello"))

            r = asyncio.run(go())
            self.assertEqual(r.status_code, 500, r.text)
            err = r.json()["error"]
            self.assertEqual(err["type"], "engine_error")
            self.assertIn("AllReduce", err["message"])
            self.assertEqual(server.STATE.errored, 1)
            self.assertEqual(server.STATE.inflight, 0)
            self.assertEqual(server.STATE.reserved_bytes, 0)


class AuthMiddlewareTest(unittest.TestCase):
    def test_auth_middleware_is_pure_asgi_not_basehttp(self):
        """BaseHTTPMiddleware wraps receive so is_disconnected() is always False.

        The disconnect watcher relies on Request.is_disconnected(); keep the
        auth middleware a pure ASGI callable and out of BaseHTTPMiddleware.
        """
        from starlette.middleware.base import BaseHTTPMiddleware

        classes = [getattr(m, "cls", m) for m in server.app.user_middleware]
        self.assertIn(server._AuthMiddleware, classes)
        self.assertFalse(
            any(isinstance(c, type) and issubclass(c, BaseHTTPMiddleware) for c in classes),
            "BaseHTTPMiddleware breaks request.is_disconnected() mid-prefill",
        )


if __name__ == "__main__":
    unittest.main()
