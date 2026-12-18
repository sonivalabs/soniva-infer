"""Lifecycle tests: idle-TTL session sweeper, disconnect cancellation, and the
v0.3.1 AdmissionGate cancellation-race regressions.

Runs without a GPU or a checkpoint:

    python3 -m unittest tests.test_lifecycle -v

Covers:
1. the idle-TTL sweeper evicts expired idle sessions, frees host/pool bytes,
   increments ``swept`` and leaves hot, in-flight, pending-grant and
   already-evicting sessions alone (plus engine orphans from cancelled turns);
2. ``SONIVA_SESSION_IDLE_TTL_S=0`` disables sweeping;
3. a client disconnect mid-stream and while queued at the AdmissionGate or
   cancelled mid-generation aborts the job, increments ``cancelled``, and
   returns ``inflight`` / ``active_jobs`` / ``reserved_bytes`` to 0;
4. the binding's decode loop stops a cancelled job (the library's cooperative
   cancel only reaches prefill) and ``cancel_job`` raises the library flag only
   when the cancelled request is the sole in-flight prefill;
5. a waiter cancelled in the same event-loop tick that ``release()`` pumps it
   never creates a ghost grant, and a client disconnect at the FIFO head leaves
   the queue without pinning ``active_keys`` or ``reserved_bytes``.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib
import os
import sys
import threading
import time
import unittest
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from soniva_infer import server  # noqa: E402
from soniva_infer.binding import (  # noqa: E402
    GenResult,
    SonivaEngine,
    _Job,
)

USER = "desk-harness"

_STATE_FIELDS = (
    "engine", "tokenizer", "model_id", "started", "inflight", "waiting", "served",
    "cancelled", "rejected", "refused", "evicted", "errored", "swept", "sem",
    "metrics_path", "max_queue", "max_sessions", "max_concurrent",
    "host_budget_bytes", "sessions", "active_keys", "active_cancels",
    "reserved_bytes", "admission", "stopping", "drain_reason", "orphan_seen",
    "sweeper",
)


# --------------------------------------------------------------------- stubs
class _Tokenizer:
    """Render chat as role:content; ids are chars; detok emits one char per id."""

    vocab_size = 1024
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
    """Minimal Request stand-in: GenerationStream only calls is_disconnected()."""

    def __init__(self, disconnected: bool = False) -> None:
        self.disconnected = disconnected

    async def is_disconnected(self) -> bool:
        return self.disconnected


class _LiveEngine:
    """Session-aware fake engine tracking live handles and pool bytes.

    ``live_hist`` maps handle -> hist_len for tracked sessions; ``orphans`` maps
    an untracked handle to its ``session_stats`` dict (what a cancelled
    first-turn request leaves behind in the library).
    """

    ctx = 400_000
    vocab = 1024
    version = "stub-lifecycle"
    pos = 0
    init_s = 0.0
    active_jobs = 0
    has_sessions = True

    def __init__(self) -> None:
        self.live_hist: dict[int, int] = {}
        self.orphans: dict[int, dict] = {}
        self.destroyed: list[int] = []
        self.calls: list[dict] = []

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
        handles = (list(self.live_hist) + list(self.orphans))[:max_n]
        return self._done(handles)

    def session_stats(self, handle):
        h = int(handle)
        if h in self.orphans:
            return self._done(dict(self.orphans[h]))
        return self._done({"hist_len": self.live_hist.get(h, 0),
                           "last_used_ms": time.monotonic() * 1000.0})

    def cancel(self):
        pass


class _SlowEngine(_LiveEngine):
    """Engine whose jobs stream tokens only when the test calls emit()/finish().

    ``active_jobs`` honours each job's cancel event the way the real binding
    does after v0.2.6 (a cancelled job is no longer active).
    """

    def __init__(self) -> None:
        super().__init__()
        self.jobs: dict[str, dict] = {}
        self.cancel_job_calls: list = []

    @property
    def active_jobs(self):  # type: ignore[override]
        return sum(
            1 for j in self.jobs.values()
            if not (j["cancel"] is not None and j["cancel"].is_set())
        )

    def generate(self, prompt_ids, *, session_key="anon", max_tokens=8,
                 on_end=None, on_token=None, cancel=None, **kwargs):
        key = session_key or "anon"
        self.calls.append({"key": key, "prompt_tokens": len(prompt_ids),
                           "max_tokens": max_tokens})
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self.jobs[key] = {
            "prompt": list(prompt_ids), "on_token": on_token, "on_end": on_end,
            "cancel": cancel, "max_tokens": max_tokens, "fut": fut,
        }
        return fut

    def emit(self, key: str, tid: int = 65) -> None:
        job = self.jobs[key]
        job["on_token"](tid, 0, time.perf_counter())

    def finish(self, key: str) -> None:
        job = self.jobs.pop(key)
        res = GenResult()
        res.session = 1
        res.token_ids = list(range(8))
        res.hit_eos = True
        res.step_ms = [1.0] * 8
        res.round_tokens = [1] * 8
        res.t_submit = time.perf_counter()
        res.t_first_token = time.perf_counter()
        res.t_end = time.perf_counter()
        if job["on_end"] is not None:
            job["on_end"](res)
        if not job["fut"].done():
            job["fut"].set_result(res)

    def cancel_job(self, cancel):
        self.cancel_job_calls.append(cancel)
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
    """Swap module state for a fake engine and restore it afterwards."""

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


def _make_stream(request, **overrides: Any) -> "server.GenerationStream":
    kw: dict[str, Any] = dict(
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        seed=0,
        max_tokens=64,
        stop=[],
        ignore_eos=False,
        kind="chat",
        session_key="user:u#rtest",
        user_base="user:u",
    )
    kw.update(overrides)
    return server.GenerationStream(request, [1, 2, 3], **kw)


# ------------------------------------------------------------ binding decode
class BindingDecodeCancelTest(unittest.TestCase):
    """binding._decode must honour the per-job cancel event (library cancel
    only interrupts prefill; SONIVA_REQ_STEP never checks the flag)."""

    @staticmethod
    def _bare_engine(lib):
        eng = SonivaEngine.__new__(SonivaEngine)
        eng._lib = lib
        eng._active = []
        eng._has_sessions = True
        eng._has_vocab = False
        eng._bind = lambda job: None  # type: ignore[assignment]
        return eng

    @staticmethod
    def _job(cancel, ends):
        job = _Job(
            ids=[1, 2, 3],
            max_tokens=10,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,
            seed=0,
            eos_ids=(),
            cancel=cancel,
            on_token=None,
            on_end=ends.append,
            t_submit=time.perf_counter(),
            session_key="user:u#rtest",
        )
        job.state = "decode"
        job.handle = 1
        return job

    def test_decode_stops_before_first_round_when_cancelled(self):
        calls = []

        class _Lib:
            def soniva_step(self, cfg, out, n_out):
                calls.append(1)
                return 0

        ev = threading.Event()
        ev.set()
        eng = self._bare_engine(_Lib())
        ends: list = []
        job = self._job(ev, ends)
        eng._active = [job]
        eng._schedule()  # one scheduler pass: _decode + prune done jobs

        self.assertEqual(calls, [], "no soniva_step for a cancelled job")
        self.assertTrue(job.res.cancelled)
        self.assertEqual(job.state, "done")
        self.assertEqual(ends, [job.res])
        self.assertEqual(eng.active_jobs, 0)

    def test_decode_stops_after_the_round_where_cancel_arrives(self):
        ev = threading.Event()

        class _Lib:
            def __init__(self):
                self.steps = 0

            def soniva_step(self, cfg, out, n_out):
                self.steps += 1
                out[0] = 7
                n_out._obj.value = 1
                if self.steps == 1:
                    ev.set()  # client disconnects mid-round 1
                return 0

        lib = _Lib()
        eng = self._bare_engine(lib)
        ends: list = []
        job = self._job(ev, ends)
        eng._active = [job]
        eng._schedule()

        self.assertEqual(lib.steps, 1, "stopped at the round boundary")
        self.assertTrue(job.res.cancelled)
        self.assertEqual(job.res.token_ids, [7])
        self.assertEqual(eng.active_jobs, 0)
        self.assertEqual(len(ends), 1)

    def test_cancel_job_raises_library_flag_only_for_sole_prefill(self):
        class _Lib:
            def __init__(self):
                self.cancel_calls = 0

            def soniva_cancel(self):
                self.cancel_calls += 1
                return 0

        lib = _Lib()
        eng = self._bare_engine(lib)
        ev1, ev2, ev3 = threading.Event(), threading.Event(), threading.Event()
        j1 = self._job(ev1, [])
        j1.state = "prefill"
        j2 = self._job(ev2, [])
        j2.state = "prefill"

        eng._active = [j1]
        eng.cancel_job(ev1)
        self.assertTrue(ev1.is_set())
        self.assertEqual(lib.cancel_calls, 1, "sole prefill: library flag raised")

        ev1.clear()
        lib.cancel_calls = 0
        eng._active = [j1, j2]
        eng.cancel_job(ev1)
        self.assertTrue(ev1.is_set())
        self.assertEqual(lib.cancel_calls, 0,
                         "two active prefills: event only, never another job's")

        j3 = self._job(ev3, [])
        j3.state = "decode"
        eng._active = [j3]
        eng.cancel_job(ev3)
        self.assertTrue(ev3.is_set())
        self.assertEqual(lib.cancel_calls, 0, "decode needs no library flag")


# -------------------------------------------------------- disconnect cancel
class DisconnectCancellationTest(unittest.TestCase):
    def test_client_disconnect_mid_stream_aborts_job_and_cleans_counters(self):
        engine = _SlowEngine()
        with _Harness(engine, max_concurrent=2) as _h:
            async def go():
                req = _FakeRequest()
                gen = _make_stream(req)
                key = gen.session_key
                agen = gen.__aiter__()

                nxt = asyncio.create_task(agen.__anext__())
                for _ in range(50):
                    await asyncio.sleep(0.01)
                    if key in engine.jobs:
                        break
                self.assertIn(key, engine.jobs, "job reached the engine")
                self.assertEqual(engine.active_jobs, 1)
                self.assertEqual(server.STATE.inflight, 1)
                self.assertEqual(server.STATE.waiting, 0)
                self.assertEqual(server.STATE.admission.active, 1)
                self.assertGreater(server.STATE.reserved_bytes, 0)

                engine.emit(key, 65)  # 'a'
                first = await asyncio.wait_for(nxt, 1.0)
                self.assertEqual(first, ("content", "a"))

                # close the tab: the socket poller notices within ~50 ms
                req.disconnected = True
                with self.assertRaises(StopAsyncIteration):
                    await asyncio.wait_for(agen.__anext__(), 2.0)

                self.assertTrue(engine.jobs[key]["cancel"].is_set())
                self.assertEqual(len(engine.cancel_job_calls), 1)
                self.assertEqual(engine.active_jobs, 0)
                self.assertEqual(gen.meta["finish_reason"], "cancelled")
                self.assertTrue(gen.meta["cancelled"])
                # no counter leaked; the cancelled turn is not recorded as a slot
                self.assertEqual(server.STATE.inflight, 0)
                self.assertEqual(server.STATE.cancelled, 1)
                self.assertEqual(server.STATE.waiting, 0)
                self.assertEqual(server.STATE.reserved_bytes, 0)
                self.assertEqual(server.STATE.admission.active, 0)
                self.assertEqual(server.STATE.active_keys, set())
                self.assertEqual(server.STATE.active_cancels, set())
                self.assertNotIn(key, server.STATE.sessions)

            asyncio.run(go())

    def test_generator_close_aborts_engine_and_counts_as_cancelled(self):
        """GeneratorExit (SSE route closed by the client) is a cancellation,
        not an engine error, and releases the grant in the same tick."""
        engine = _SlowEngine()
        with _Harness(engine, max_concurrent=2) as _h:
            async def go():
                gen = _make_stream(_FakeRequest())
                key = gen.session_key
                agen = gen.__aiter__()
                nxt = asyncio.create_task(agen.__anext__())
                for _ in range(50):
                    await asyncio.sleep(0.01)
                    if key in engine.jobs:
                        break
                self.assertIn(key, engine.jobs)
                engine.emit(key, 66)  # 'b'
                self.assertEqual(await asyncio.wait_for(nxt, 1.0), ("content", "b"))

                await agen.aclose()  # what the route's finally does on disconnect

                self.assertTrue(engine.jobs[key]["cancel"].is_set())
                self.assertEqual(server.STATE.inflight, 0)
                self.assertEqual(server.STATE.cancelled, 1)
                self.assertEqual(server.STATE.errored, 0)
                self.assertEqual(server.STATE.reserved_bytes, 0)
                self.assertEqual(server.STATE.admission.active, 0)
                self.assertEqual(gen.meta["finish_reason"], "cancelled")

            asyncio.run(go())

    def test_queued_request_cancel_releases_gate_and_counters(self):
        import httpx

        engine = _SlowEngine()
        with _Harness(engine, max_concurrent=1, host_budget_bytes=64 << 30) as _h:
            async def go():
                gate = server.STATE.admission
                holder = await gate.acquire(
                    server._reservation(100, 1), "user:holder#r0"
                )
                self.assertEqual(gate.active, 1)
                holder_bytes = holder.reservation.marginal_bytes
                self.assertEqual(server.STATE.reserved_bytes, holder_bytes)

                transport = httpx.ASGITransport(app=server.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    task = asyncio.create_task(
                        c.post("/v1/chat/completions", json=_chat("hello"))
                    )
                    for _ in range(100):
                        await asyncio.sleep(0.01)
                        if gate.waiting():
                            break
                    self.assertEqual(gate.waiting(), 1, "request queued at the gate")
                    self.assertEqual(len(gate.pending_keys()), 1)
                    self.assertEqual(server.STATE.inflight, 1)
                    self.assertEqual(server.STATE.waiting, 1)
                    self.assertEqual(engine.calls, [], "not admitted, no engine work")

                    task.cancel()  # client goes away while queued
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    for _ in range(5):
                        await asyncio.sleep(0)

                    self.assertEqual(gate.waiting(), 0)
                    self.assertEqual(gate.pending_keys(), set())
                    self.assertEqual(gate.active, 1, "only the holder keeps a seat")
                    self.assertEqual(server.STATE.inflight, 0)
                    self.assertEqual(server.STATE.waiting, 0)
                    self.assertEqual(server.STATE.cancelled, 1)
                    self.assertEqual(server.STATE.reserved_bytes, holder_bytes,
                                     "cancelled waiter leaked reservation bytes")
                    self.assertEqual(engine.calls, [])

                gate.release(holder)
                self.assertEqual(server.STATE.reserved_bytes, 0)
                self.assertEqual(gate.active, 0)

            asyncio.run(go())

    def test_non_stream_task_cancel_aborts_engine_job(self):
        import httpx

        engine = _SlowEngine()
        with _Harness(engine, max_concurrent=2, host_budget_bytes=64 << 30) as _h:
            async def go():
                transport = httpx.ASGITransport(app=server.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    task = asyncio.create_task(
                        c.post("/v1/chat/completions", json=_chat("hello"))
                    )
                    for _ in range(200):
                        await asyncio.sleep(0.01)
                        if engine.jobs:
                            break
                    self.assertEqual(len(engine.calls), 1)
                    key = next(iter(engine.jobs))
                    engine.emit(key, 65)  # first token emitted, decode in flight
                    await asyncio.sleep(0.02)
                    self.assertEqual(server.STATE.inflight, 1)

                    task.cancel()  # uvicorn cancels the handler on disconnect
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    for _ in range(5):
                        await asyncio.sleep(0)

                    self.assertTrue(engine.jobs[key]["cancel"].is_set())
                    self.assertEqual(engine.active_jobs, 0)
                    self.assertEqual(server.STATE.cancelled, 1)
                    self.assertEqual(server.STATE.inflight, 0)
                    self.assertEqual(server.STATE.waiting, 0)
                    self.assertEqual(server.STATE.reserved_bytes, 0)
                    self.assertEqual(server.STATE.admission.active, 0)
                    self.assertEqual(server.STATE.active_keys, set())

            asyncio.run(go())


# ------------------------------------------- admission cancellation race
class AdmissionCancellationRaceTest(unittest.TestCase):
    """v0.3.1: a cancelled waiter must never create a ghost admission grant."""

    def test_cancel_queued_waiter_same_tick_as_release_does_not_leak_grant(self):
        engine = _SlowEngine()
        with _Harness(engine, max_concurrent=1) as _h:
            async def go():
                gate = server.STATE.admission
                self.assertIsInstance(gate, server.AdmissionGate)
                holder = await gate.acquire(
                    server._reservation(100, 1), "user:holder#r0"
                )
                holder_bytes = holder.reservation.marginal_bytes
                self.assertEqual(server.STATE.reserved_bytes, holder_bytes)

                key = "user:u#rrace0000000"
                gen = _make_stream(_FakeRequest(), session_key=key)
                agen = gen.__aiter__()
                task = asyncio.create_task(agen.__anext__())
                for _ in range(100):
                    await asyncio.sleep(0.01)
                    if gate.waiting():
                        break
                self.assertEqual(gate.waiting(), 1)
                self.assertIn(key, gate.pending_keys())
                self.assertEqual(server.STATE.inflight, 1)
                self.assertEqual(server.STATE.waiting, 1)

                # Exact same event-loop tick: cancelling the request cancels
                # the queued waiter's future, then release() pumps the queue
                # while that future is already done/cancelled.
                task.cancel()
                gate.release(holder)

                with self.assertRaises(asyncio.CancelledError):
                    await task
                for _ in range(5):
                    await asyncio.sleep(0)

                self.assertEqual(server.STATE.reserved_bytes, 0)
                self.assertEqual(server.STATE.inflight, 0)
                self.assertEqual(server.STATE.waiting, 0)
                self.assertEqual(gate.active, 0)
                self.assertEqual(gate.waiting(), 0)
                self.assertEqual(gate.pending_keys(), set())
                self.assertEqual(server.STATE.active_keys, set())
                self.assertEqual(server.STATE.active_cancels, set())
                self.assertEqual(server.STATE.cancelled, 1)
                self.assertEqual(engine.calls, [])

                # The same key must now be admitted immediately, not blocked
                # behind a leaked active_keys entry.
                gen2 = _make_stream(_FakeRequest(), session_key=key)
                agen2 = gen2.__aiter__()
                task2 = asyncio.create_task(agen2.__anext__())
                for _ in range(100):
                    await asyncio.sleep(0.01)
                    if key in engine.jobs:
                        break
                self.assertIn(key, engine.jobs)
                self.assertEqual(server.STATE.inflight, 1)
                self.assertEqual(server.STATE.reserved_bytes,
                                 gen2.reservation.marginal_bytes)
                self.assertIn(key, server.STATE.active_keys)
                engine.emit(key, 65)  # 'a'
                first = await asyncio.wait_for(task2, 1.0)
                self.assertEqual(first, ("content", "a"))
                await agen2.aclose()
                self.assertEqual(server.STATE.inflight, 0)
                self.assertEqual(server.STATE.reserved_bytes, 0)
                self.assertEqual(server.STATE.active_keys, set())

            asyncio.run(go())


class QueuedDisconnectTest(unittest.TestCase):
    def test_client_disconnect_at_fifo_head_is_evicted_from_queue(self):
        engine = _SlowEngine()
        with _Harness(engine, max_concurrent=1) as _h:
            async def go():
                gate = server.STATE.admission
                self.assertIsInstance(gate, server.AdmissionGate)
                holder = await gate.acquire(
                    server._reservation(100, 1), "user:holder#r0"
                )
                holder_bytes = holder.reservation.marginal_bytes

                req = _FakeRequest()
                key = "user:u#rqueuedisc000"
                gen = _make_stream(req, session_key=key)
                agen = gen.__aiter__()
                task = asyncio.create_task(agen.__anext__())
                for _ in range(100):
                    await asyncio.sleep(0.01)
                    if gate.waiting():
                        break
                self.assertEqual(gate.waiting(), 1)
                self.assertEqual(server.STATE.inflight, 1)
                self.assertEqual(server.STATE.waiting, 1)

                req.disconnected = True  # the watcher notices within ~50 ms
                with self.assertRaises(StopAsyncIteration):
                    await asyncio.wait_for(task, 2.0)
                for _ in range(5):
                    await asyncio.sleep(0)

                self.assertEqual(gate.waiting(), 0)
                self.assertEqual(gate.pending_keys(), set())
                self.assertEqual(gate.active, 1, "the holder keeps its seat")
                self.assertEqual(server.STATE.inflight, 0)
                self.assertEqual(server.STATE.waiting, 0)
                self.assertEqual(server.STATE.reserved_bytes, holder_bytes)
                self.assertEqual(server.STATE.active_keys, {"user:holder#r0"})
                self.assertEqual(server.STATE.cancelled, 1)
                self.assertEqual(engine.calls, [])

                gate.release(holder)
                self.assertEqual(server.STATE.reserved_bytes, 0)
                self.assertEqual(gate.active, 0)
                self.assertEqual(server.STATE.active_keys, set())

            asyncio.run(go())


# --------------------------------------------------------------- TTL sweep
class IdleTtlSweeperTest(unittest.TestCase):
    @staticmethod
    def _seed(engine):
        now = time.monotonic()
        cold = f"user:{USER}#rcoldcoldcold"
        hot = f"user:{USER}#rhothothothot"
        inflight = f"user:{USER}#rinflight000"
        pending = f"user:{USER}#rpending0000"
        evicting = f"user:{USER}#revicting000"
        hists = {cold: 5000, hot: 5000, inflight: 5000, pending: 5000, evicting: 5000}
        for handle, (key, hist) in enumerate(hists.items(), start=11):
            server.STATE.sessions[key] = server.SessionInfo(
                handle, hist_len=hist, last_used=now - 3600
            )
            engine.live_hist[handle] = hist
        server.STATE.sessions[hot].last_used = now - 60  # hot: used a minute ago
        server.STATE.sessions[evicting].evicting = True
        server.STATE.active_keys.add(inflight)
        gate = server.STATE.admission
        gate._waiters.append(
            server._Waiter(server._reservation(10, 1), pending)
        )
        return cold, hot, inflight, pending, evicting

    def test_sweeper_evicts_expired_and_leaves_busy_or_hot_sessions(self):
        import httpx

        engine = _LiveEngine()
        with _Harness(engine) as _h:
            cold, hot, inflight, pending, evicting = self._seed(engine)
            host_before = server._session_total_bytes()
            committed_before = engine.pool_stats()["committed_bytes"]

            swept = asyncio.run(server._sweep_idle_sessions())

            self.assertEqual(swept, 1)
            self.assertEqual(engine.destroyed, [11], "only the expired slot goes")
            self.assertEqual(server.STATE.swept, 1)
            self.assertEqual(server.STATE.evicted, 0, "sweeping is not eviction")
            self.assertNotIn(cold, server.STATE.sessions)
            for key in (hot, inflight, pending, evicting):
                self.assertIn(key, server.STATE.sessions, f"{key} must survive")
            # both the host table bytes and the engine pool drop
            self.assertLess(server._session_total_bytes(), host_before)
            self.assertLess(engine.pool_stats()["committed_bytes"], committed_before)
            self.assertEqual(
                host_before - server._session_total_bytes(),
                server._est_session_bytes(5000),
            )

            # /health exposes idle_ttl_s and swept
            async def heal():
                transport = httpx.ASGITransport(app=server.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    return await c.get("/health")

            r = asyncio.run(heal())
            self.assertEqual(r.status_code, 200, r.text)
            body = r.json()
            self.assertEqual(body["sessions"]["idle_ttl_s"], 1800)
            self.assertEqual(body["sessions"]["swept"], 1)
            self.assertEqual(body["sessions"]["count"], 4)

            # a second sweep finds nothing new
            self.assertEqual(asyncio.run(server._sweep_idle_sessions()), 0)
            self.assertEqual(engine.destroyed, [11])

    def test_orphan_engine_session_swept_after_two_quiet_sweeps(self):
        engine = _LiveEngine()
        now_ms = time.monotonic() * 1000.0
        engine.orphans[7] = {"hist_len": 100, "last_used_ms": now_ms - 3_600_000}
        engine.orphans[8] = {"hist_len": 100, "last_used_ms": now_ms - 1_000}  # warm
        engine.orphans[0] = {"hist_len": 0, "last_used_ms": now_ms - 3_600_000}  # default
        with _Harness(engine) as _h:
            # first sighting: recorded, nothing destroyed
            self.assertEqual(asyncio.run(server._sweep_idle_sessions()), 0)
            self.assertEqual(engine.destroyed, [])
            # second sweep with unchanged last_used: the orphan goes
            self.assertEqual(asyncio.run(server._sweep_idle_sessions()), 1)
            self.assertEqual(engine.destroyed, [7])
            self.assertEqual(server.STATE.swept, 1)
            self.assertIn(8, engine.orphans, "recently used handle is not an orphan")
            self.assertIn(0, engine.orphans, "the library default slot is never touched")

    def test_orphan_sweep_skips_while_engine_is_busy(self):
        engine = _LiveEngine()
        now_ms = time.monotonic() * 1000.0
        engine.orphans[7] = {"hist_len": 100, "last_used_ms": now_ms - 3_600_000}
        with _Harness(engine) as _h:
            asyncio.run(server._sweep_idle_sessions())  # first sighting
            engine.active_jobs = 1
            self.assertEqual(asyncio.run(server._sweep_idle_sessions()), 0)
            self.assertEqual(engine.destroyed, [])
            engine.active_jobs = 0
            self.assertEqual(asyncio.run(server._sweep_idle_sessions()), 1)
            self.assertEqual(engine.destroyed, [7])


class TtlZeroDisableTest(unittest.TestCase):
    def test_ttl_zero_disables_sweeping(self):
        import httpx

        old = os.environ.get("SONIVA_SESSION_IDLE_TTL_S")
        os.environ["SONIVA_SESSION_IDLE_TTL_S"] = "0"
        try:
            mod = importlib.reload(server)
            self.assertEqual(mod.SESSION_IDLE_TTL_S, 0.0)

            engine = _LiveEngine()
            now = time.monotonic()
            key = f"user:{USER}#rcoldcoldcold"
            mod.STATE.engine = engine  # type: ignore[assignment]
            mod.STATE.sessions = {
                key: mod.SessionInfo(11, hist_len=500, last_used=now - 99999)
            }
            engine.live_hist[11] = 500

            self.assertEqual(asyncio.run(mod._sweep_idle_sessions()), 0)
            self.assertEqual(engine.destroyed, [])
            self.assertIn(key, mod.STATE.sessions)
            self.assertEqual(mod.STATE.swept, 0)

            async def heal():
                transport = httpx.ASGITransport(app=mod.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    return await c.get("/health")

            r = asyncio.run(heal())
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()["sessions"]["idle_ttl_s"], 0)
        finally:
            if old is None:
                os.environ.pop("SONIVA_SESSION_IDLE_TTL_S", None)
            else:
                os.environ["SONIVA_SESSION_IDLE_TTL_S"] = old
            importlib.reload(server)

    def test_sweep_loop_task_stops_cleanly(self):
        async def go():
            task = asyncio.create_task(server._session_sweep_loop())
            await asyncio.sleep(0.05)
            task.cancel()
            await asyncio.wait_for(task, 1.0)  # returns, no CancelledError escapes
            self.assertTrue(task.done())

        asyncio.run(go())


if __name__ == "__main__":
    unittest.main()
