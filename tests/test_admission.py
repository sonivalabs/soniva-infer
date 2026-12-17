"""Reservation-first admission tests (OPT-SERVE-02).

The server computes a request's KV/session reservation at arrival —
``prompt_tokens + effective max_tokens``, billed at the library's bucket
geometry and net of any prefix-reusing slot — refuses up front what can never
fit, admits queued requests strictly in arrival order (a head that cannot fit
blocks later arrivals), and only evicts victims once the reservation is certain
to fit.  These tests drive the pure helpers, the admission gate and the real
FastAPI routes against a fake engine (no GPU, no checkpoint):

    python3 -m unittest tests.test_admission -v
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import sys
import time
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from soniva_infer import server  # noqa: E402
from soniva_infer.binding import GenResult, _prefill_state  # noqa: E402

USER = "desk-harness"
GEN_TOKENS = 8

# One minimum-bucket session (8192-token KV bucket + fixed state, 4 ranks) and
# one 16384-bucket session: the two yardsticks the eviction tests are built on.
U = server._est_session_bytes(8192)
V = server._est_session_bytes(16384)

_STATE_FIELDS = (
    "engine", "tokenizer", "model_id", "started", "inflight", "waiting", "served",
    "cancelled", "rejected", "refused", "evicted", "errored", "sem", "metrics_path",
    "max_queue", "max_sessions", "max_concurrent", "host_budget_bytes",
    "sessions", "active_keys", "active_cancels", "reserved_bytes", "admission",
    "stopping", "drain_reason",
)


# --------------------------------------------------------------------- stubs
class _Tokenizer:
    """Prefix-preserving stub: rendered text is role:content, ids are chars."""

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
        return _Detok()


class _Detok:
    def push(self, tid):
        return ""

    def flush(self):
        return ""


class _FakeEngine:
    """Session-aware fake engine: longest-common-prefix reuse, destroy tracking."""

    vocab = 1024
    version = "stub-admission"
    pos = 0
    init_s = 0.0
    active_jobs = 0
    has_sessions = True

    def __init__(self, ctx: int = 262144, gen_tokens: int = GEN_TOKENS) -> None:
        self.ctx = ctx
        self.hist: dict[str, list[int]] = {}
        self.handles: dict[str, int] = {}
        self.created: list[str] = []
        self.destroyed: list[int] = []
        self.calls: list[dict] = []
        self.gen_tokens = gen_tokens

    def pool_stats(self):
        return {"committed_bytes": 0, "budget_bytes": 1, "tokens": 0}

    def generate(self, prompt_ids, *, session_key="anon", max_tokens=8,
                 on_end=None, on_token=None, **kwargs):
        key = session_key or "anon"
        self.calls.append(
            {"key": key, "prompt_tokens": len(prompt_ids), "max_tokens": max_tokens}
        )
        old = self.hist.get(key, [])
        reused = 0
        limit = min(len(old), len(prompt_ids))
        while reused < limit and old[reused] == prompt_ids[reused]:
            reused += 1
        if key not in self.handles:
            self.handles[key] = len(self.handles) + 1
            self.created.append(key)
        gen = [7] * max(1, min(self.gen_tokens, max_tokens))
        self.hist[key] = list(prompt_ids) + gen

        res = GenResult()
        res.t_submit = time.perf_counter()
        res.session = self.handles[key]
        res.reused_tokens = reused
        res.prefill_delta_tokens = len(prompt_ids) - reused
        res.token_ids = gen
        res.hit_eos = True
        res.step_ms = [1.0] * len(gen)
        res.round_tokens = [1] * len(gen)
        res.reused_tokens = reused
        res.prefill_delta_tokens = len(prompt_ids) - reused
        res.t_first_token = time.perf_counter()
        res.t_end = time.perf_counter()
        if on_end is not None:
            on_end(res)
        fut: concurrent.futures.Future = concurrent.futures.Future()
        fut.set_result(res)
        return fut

    def cancel(self):
        pass

    def session_destroy(self, handle):
        self.destroyed.append(int(handle))
        fut: concurrent.futures.Future = concurrent.futures.Future()
        fut.set_result(0)
        return fut


class _DeferredEngine(_FakeEngine):
    """Fake engine whose generate() holds the request until the test releases it."""

    def __init__(self, ctx: int = 262144) -> None:
        super().__init__(ctx=ctx)
        self.admitted: list[int] = []          # prompt token counts, in admitted order
        self._pending: list = []

    def generate(self, prompt_ids, *, session_key="anon", max_tokens=8,
                 on_end=None, on_token=None, **kwargs):
        key = session_key or "anon"
        self.admitted.append(len(prompt_ids))
        res = GenResult()
        res.session = self.handles.setdefault(key, len(self.handles) + 1)
        res.token_ids = [7] * max(1, min(self.gen_tokens, max_tokens))
        res.step_ms = [1.0] * len(res.token_ids)
        res.round_tokens = [1] * len(res.token_ids)
        res.t_submit = time.perf_counter()
        res.t_first_token = time.perf_counter()
        res.t_end = time.perf_counter()
        res.hit_eos = True

        def finish() -> None:
            if on_end is not None:
                on_end(res)

        self._pending.append(finish)
        return concurrent.futures.Future()

    def complete_next(self) -> None:
        """Complete the oldest in-flight request (call from the event loop)."""
        self._pending.pop(0)()


class _Recorder:
    path = None

    def __init__(self) -> None:
        self.last = None
        self.records: list[dict] = []

    def write(self, rec: dict) -> None:
        self.last = rec
        self.records.append(rec)

    def meta_for(self, rid: str) -> dict:
        for rec in reversed(self.records):
            if rec.get("id") == rid:
                return rec
        return {}


class _Harness:
    """Swap module state for a fake engine and restore it afterwards."""

    def __init__(self, engine, *, max_sessions: int = 8, max_concurrent: int = 4,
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


async def _post(body: dict, headers: dict | None = None):
    import httpx

    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        return await c.post("/v1/chat/completions", json=body, headers=headers or {})


def _post_one(body: dict, recorder: _Recorder):
    r = asyncio.run(_post(body))
    payload = r.json() if r.status_code == 200 else {}
    return r, recorder.meta_for(payload.get("id", ""))


def _body(**kw):
    base = dict(
        max_tokens=None,
        max_completion_tokens=None,
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=None,
        seed=None,
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


# --------------------------------------------------------------------- tests
class ReservationAccountingTest(unittest.TestCase):
    def test_fresh_slot_reservation_is_prompt_plus_effective_max(self):
        r = server._reservation(1000, 64)
        self.assertEqual(r.prompt_tokens, 1000)
        self.assertEqual(r.max_tokens, 64)
        self.assertEqual(r.post_turn_tokens, 1064, "reservation = prompt + effective max_tokens")
        self.assertEqual(r.bytes, server._est_session_bytes(1064))
        self.assertEqual(r.marginal_bytes, r.bytes, "a fresh slot charges its whole bucket")
        self.assertFalse(r.reused_slot)
        self.assertIsNone(r.reused_hist_len)

    def test_bucket_geometry_mirrors_the_library(self):
        # session_ensure doubles from 8192 up to ctx: the bucket, not the length
        self.assertEqual(server._session_bucket_tokens(1), 8192)
        self.assertEqual(server._session_bucket_tokens(8192), 8192)
        self.assertEqual(server._session_bucket_tokens(8193), 16384)
        self.assertEqual(server._session_bucket_tokens(65536), 65536)
        self.assertEqual(server._session_bucket_tokens(262144), 262144)
        self.assertEqual(
            server._est_session_bytes(262144), 4 * (6760 * 262144 + 143_600_000)
        )

    def test_prefix_reusing_extension_charges_only_the_growth(self):
        # 7600 tokens sits in the 8192 bucket; prompt 9000 + 200 crosses to 16384
        r = server._reservation(9000, 200, existing_hist_len=7600)
        self.assertEqual(r.post_turn_tokens, 9200)
        self.assertTrue(r.reused_slot)
        self.assertEqual(r.reused_hist_len, 7600)
        self.assertEqual(r.bytes, server._est_session_bytes(9200))
        self.assertEqual(
            r.marginal_bytes,
            server._est_session_bytes(9200) - server._est_session_bytes(7600),
        )
        self.assertGreater(r.marginal_bytes, 0)

    def test_reuse_inside_the_same_bucket_has_no_marginal_cost(self):
        r = server._reservation(900, 100, existing_hist_len=800)
        self.assertEqual(r.bytes, server._est_session_bytes(1000))
        self.assertEqual(r.marginal_bytes, 0)

    def test_effective_max_tokens_is_the_clamped_cap(self):
        engine = _FakeEngine(ctx=4096)
        with _Harness(engine) as _h:
            eff = server._max_tokens(_body(max_tokens=100000), 4000)
            self.assertEqual(eff, 96, "clamped to ctx - prompt")
            r = server._reservation(4000, eff)
            self.assertEqual(r.post_turn_tokens, 4096)
            self.assertEqual(r.max_tokens, 96)

    def test_route_records_reservation_for_fresh_and_reused_slots(self):
        engine = _FakeEngine(ctx=400_000)
        with _Harness(engine) as h:
            turn1 = _chat("x" * 1000, max_tokens=8)
            turn2 = {
                "model": "qwen",
                "messages": [
                    {"role": "user", "content": "x" * 1000},
                    {"role": "assistant", "content": ""},
                    {"role": "user", "content": "y" * 2000},
                ],
                "max_tokens": 8,
                "temperature": 0,
                "enable_thinking": False,
                "user": USER,
            }
            (r1, m1) = _post_one(turn1, h.recorder)
            (r2, m2) = _post_one(turn2, h.recorder)

        self.assertEqual(r1.status_code, 200, r1.text)
        self.assertEqual(r2.status_code, 200, r2.text)

        p1, p2 = m1["prompt_tokens"], m2["prompt_tokens"]
        self.assertEqual(m1["reservation_tokens"], p1 + 8)
        self.assertFalse(m1["reused_slot"])
        self.assertEqual(m1["reservation_bytes"], server._est_session_bytes(p1 + 8))
        self.assertEqual(m1["reservation_marginal_bytes"], m1["reservation_bytes"])

        # turn 2 extends turn 1's slot: the reused prefix is already charged
        self.assertTrue(m2["reused_slot"])
        self.assertEqual(m2["reservation_tokens"], p2 + 8)
        prev_hist = m1["prompt_tokens"] + m1["completion_tokens"]
        self.assertEqual(m2["reservation_bytes"], server._est_session_bytes(p2 + 8))
        self.assertEqual(
            m2["reservation_marginal_bytes"],
            server._est_session_bytes(p2 + 8) - server._est_session_bytes(prev_hist),
        )


class OverPoolRefusalTest(unittest.TestCase):
    def test_over_pool_request_refused_up_front_with_zero_evictions(self):
        engine = _FakeEngine(ctx=400_000)
        with _Harness(engine, host_budget_bytes=U - 1, max_sessions=8) as h:
            now = time.monotonic()
            hot_key = f"user:{USER}#r{'a' * 12}"
            engine.handles[hot_key] = 11
            server.STATE.sessions[hot_key] = server.SessionInfo(
                11, hist_len=90_000, last_used=now
            )
            r = asyncio.run(_post(_chat("hi")))

            self.assertEqual(r.status_code, 503, r.text)
            err = r.json()["error"]
            self.assertEqual(err["code"], "insufficient_kv_pool")
            self.assertEqual(err["type"], "server_error")
            self.assertIn("reservation", err["message"])
            # zero evictions, zero engine work, the hot session is intact
            self.assertEqual(engine.destroyed, [])
            self.assertEqual(engine.calls, [])
            self.assertEqual(server.STATE.evicted, 0)
            self.assertEqual(server.STATE.refused, 1)
            self.assertIn(hot_key, server.STATE.sessions)

    def test_fitting_request_evicts_the_minimal_ranked_victim(self):
        engine = _FakeEngine(ctx=400_000)
        now = time.monotonic()
        main_key = f"user:{USER}#r{'a' * 12}"
        util_key = f"user:{USER}#r{'b' * 12}"
        # two minimum-bucket sessions fill the budget: a third must evict one
        with _Harness(engine, host_budget_bytes=2 * U, max_sessions=8) as h:
            engine.handles[main_key] = 11
            engine.handles[util_key] = 12
            server.STATE.sessions = {
                main_key: server.SessionInfo(11, hist_len=7000, last_used=now),
                util_key: server.SessionInfo(12, hist_len=500, last_used=now - 3600),
            }
            r = asyncio.run(_post(_chat("x" * 100)))

            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(engine.destroyed, [12], "utility slot goes, thread stays")
            self.assertEqual(server.STATE.evicted, 1)
            self.assertIn(main_key, server.STATE.sessions)
            self.assertNotIn(util_key, server.STATE.sessions)

    def test_request_that_already_fits_evicts_nothing(self):
        engine = _FakeEngine(ctx=400_000)
        now = time.monotonic()
        main_key = f"user:{USER}#r{'a' * 12}"
        with _Harness(engine, host_budget_bytes=16 * U, max_sessions=8) as h:
            engine.handles[main_key] = 11
            server.STATE.sessions = {
                main_key: server.SessionInfo(11, hist_len=9000, last_used=now),
            }
            r = asyncio.run(_post(_chat("x" * 100)))
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(engine.destroyed, [])
            self.assertEqual(server.STATE.evicted, 0)

    def test_no_premature_eviction_while_a_head_waiter_cannot_fit(self):
        """Nothing is destroyed for a request that cannot fit yet."""
        engine = _FakeEngine(ctx=400_000)
        with _Harness(engine, max_sessions=8, host_budget_bytes=V + U) as h:
            gate = server.STATE.admission
            assert isinstance(gate, server.AdmissionGate)

            async def go():
                # A is admitted and in flight (reservation V); the large waiter
                # also needs V, which together with A exceeds the V + U budget.
                a_grant = await gate.acquire(server._reservation(9000, 1), "user:a#r0")
                self.assertEqual(gate.active, 1)
                large = asyncio.ensure_future(
                    gate.acquire(server._reservation(9000, 1), "user:b#r1")
                )
                for _ in range(4):
                    await asyncio.sleep(0)
                self.assertFalse(large.done(), "the large request must wait, not evict")
                self.assertEqual(gate.waiting(), 1)
                self.assertEqual(server.STATE.evicted, 0, "no eviction before a fit")
                self.assertEqual(engine.destroyed, [])

                # A completes: its session is recorded (evictable) and released.
                server.STATE.sessions["user:a#r0"] = server.SessionInfo(
                    1, hist_len=9000, last_used=time.monotonic()
                )
                gate.release(a_grant)
                for _ in range(4):
                    await asyncio.sleep(0)
                self.assertTrue(large.done(), "large admitted once A is evictable")
                b_grant = large.result()
                self.assertEqual([k for k, _ in b_grant.victims], ["user:a#r0"])
                await server._destroy_victims(b_grant.victims)
                gate.release(b_grant)

            asyncio.run(go())


class ContextBoundaryTest(unittest.TestCase):
    def test_prompt_at_ctx_is_refused_400_in_openai_shape(self):
        engine = _FakeEngine(ctx=4096)
        with _Harness(engine) as _h:
            r = asyncio.run(_post(_chat("x" * 5000)))
            self.assertEqual(r.status_code, 400, r.text)
            err = r.json()["error"]
            self.assertEqual(err["code"], "context_length_exceeded")
            self.assertIn("ctx=4096", err["message"])
            self.assertEqual(engine.calls, [], "no prefill for an over-ctx prompt")
            self.assertEqual(server.STATE.evicted, 0)

    def test_near_ctx_clamps_max_tokens_and_reserves_exactly_ctx(self):
        ctx = 4096
        engine = _FakeEngine(ctx=ctx)
        # rendered prompt is "user:" + content
        content = "x" * (ctx - 1 - len("user:"))
        with _Harness(engine) as h:
            r, meta = _post_one(_chat(content, max_tokens=100_000), h.recorder)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(meta["prompt_tokens"], ctx - 1)
        self.assertEqual(meta["max_tokens"], 1, "clamped to the room left in ctx")
        self.assertEqual(meta["reservation_tokens"], ctx)
        self.assertEqual(meta["reservation_bytes"], server._est_session_bytes(ctx))

    def test_near_ctx_over_pool_is_refused_before_prefill(self):
        ctx = 4096
        engine = _FakeEngine(ctx=ctx)
        content = "x" * (ctx - 1 - len("user:"))
        with _Harness(engine, host_budget_bytes=U - 1) as _h:
            r = asyncio.run(_post(_chat(content, max_tokens=100_000)))
            self.assertEqual(r.status_code, 503, r.text)
            self.assertEqual(r.json()["error"]["code"], "insufficient_kv_pool")
            self.assertEqual(engine.calls, [])

    def test_262144_boundary_arithmetic(self):
        node_budget = 6_979_321_856 * 4  # --kv-pool-gb 6.5 per card, 4 ranks
        r = server._reservation(262143, 1)
        self.assertEqual(r.post_turn_tokens, 262144)
        self.assertEqual(r.bytes, 4 * (6760 * 262144 + 143_600_000))
        self.assertLessEqual(r.bytes, node_budget, "a full-window session fits")
        self.assertGreater(4 * r.bytes, node_budget, "four full-window ones do not")

        engine = _FakeEngine(ctx=262144)
        with _Harness(engine, host_budget_bytes=node_budget) as _h:
            with self.assertRaises(server.AdmissionRefused) as cm:
                server._max_tokens(_body(max_tokens=4), 262144)
            self.assertEqual(cm.exception.status_code, 400)
            self.assertEqual(cm.exception.code, "context_length_exceeded")
            with self.assertRaises(server.AdmissionRefused) as cm:
                server._validate_prompt_ids([1] * 262144)
            self.assertEqual(cm.exception.status_code, 400)
            self.assertEqual(engine.calls, [])

    def test_identical_prompt_goes_straight_to_decode_not_a_slice(self):
        """The rc=-4 (SONIVA_E_NO_PREFILL) guard for a prompt already at position."""
        self.assertEqual(_prefill_state(5, 0, 5), ("decode", 5, 0))
        self.assertEqual(_prefill_state(0, 10, 10), ("decode", 10, 0))
        self.assertEqual(_prefill_state(3, 0, 10), ("prefill", 0, 0))
        self.assertEqual(_prefill_state(0, 0, 1), ("prefill", 0, 0))


class FifoAdmissionTest(unittest.TestCase):
    def test_small_request_does_not_jump_a_queued_large_request(self):
        """Head-of-line FIFO under capacity pressure (max_concurrent=2)."""
        engine = _FakeEngine(ctx=400_000)
        with _Harness(engine, max_concurrent=2, max_sessions=8,
                      host_budget_bytes=V + U) as h:
            gate = server.STATE.admission
            assert isinstance(gate, server.AdmissionGate)

            async def go():
                # A is admitted and in flight: its reservation (V) occupies
                # most of the V + U budget; the second concurrency slot is free.
                a_grant = await gate.acquire(server._reservation(9000, 1), "user:a#r0")
                self.assertEqual(gate.active, 1)

                large = asyncio.ensure_future(
                    gate.acquire(server._reservation(9000, 1), "user:b#r1")
                )
                await asyncio.sleep(0)
                small = asyncio.ensure_future(
                    gate.acquire(server._reservation(100, 1), "user:c#r2")
                )
                for _ in range(4):
                    await asyncio.sleep(0)

                # large is at the head and cannot fit (A is active, not evictable);
                # the small one that *would* fit must not jump the queue.
                self.assertFalse(large.done())
                self.assertFalse(small.done(), "small request jumped the head waiter")
                self.assertEqual(gate.waiting(), 2)
                self.assertEqual(server.STATE.evicted, 0, "no eviction before a fit")

                # A completes: its session becomes a recorded (evictable) slot.
                now = time.monotonic()
                key_a = "user:a#r0"
                server.STATE.sessions[key_a] = server.SessionInfo(
                    1, hist_len=9000, last_used=now
                )
                gate.release(a_grant)
                for _ in range(4):
                    await asyncio.sleep(0)

                self.assertTrue(large.done(), "large request goes next")
                self.assertFalse(small.done(), "small still waits behind the large grant")
                b_grant = large.result()
                self.assertEqual([k for k, _ in b_grant.victims], [key_a])

                # The granted request destroys its victim, then the queue pumps.
                await server._destroy_victims(b_grant.victims)
                gate._pump()
                for _ in range(4):
                    await asyncio.sleep(0)

                self.assertTrue(small.done(), "small request is admitted after large")
                c_grant = small.result()
                self.assertEqual(c_grant.session_key, "user:c#r2")
                self.assertEqual(server.STATE.evicted, 1)

                gate.release(b_grant)
                gate.release(c_grant)

            asyncio.run(go())

    def test_same_session_key_runs_one_at_a_time(self):
        """A second request on a busy session waits; later keys cannot skip it."""
        engine = _FakeEngine(ctx=400_000)
        with _Harness(engine, max_concurrent=4, host_budget_bytes=64 << 30) as h:
            gate = server.STATE.admission
            assert isinstance(gate, server.AdmissionGate)

            async def go():
                order: list[str] = []
                first = await gate.acquire(server._reservation(100, 1), "user:a#r0")
                same = asyncio.ensure_future(
                    gate.acquire(server._reservation(100, 1), "user:a#r0")
                )
                other = asyncio.ensure_future(
                    gate.acquire(server._reservation(100, 1), "user:b#r1")
                )
                same.add_done_callback(lambda t: order.append(t.result().session_key))
                other.add_done_callback(lambda t: order.append(t.result().session_key))
                for _ in range(4):
                    await asyncio.sleep(0)

                # The same-session waiter is the head and cannot run beside the
                # active grant; the later, different-key request waits behind it
                # even though a concurrency slot is free.
                self.assertFalse(same.done())
                self.assertFalse(other.done(), "later arrival must not skip the head")
                self.assertEqual(server.STATE.reserved_bytes, first.reservation.marginal_bytes)

                gate.release(first)
                for _ in range(4):
                    await asyncio.sleep(0)
                self.assertEqual(order, ["user:a#r0", "user:b#r1"])
                gate.release(same.result())
                gate.release(other.result())

            asyncio.run(go())

    def test_concurrency_queue_is_fifo_at_the_route(self):
        """Route-level: with max_concurrent=1 the engine sees arrival order."""
        engine = _DeferredEngine(ctx=400_000)
        with _Harness(engine, max_concurrent=1, host_budget_bytes=64 << 30) as h:
            async def go():
                server.STATE.max_concurrent = 1
                server.STATE.admission = server.AdmissionGate(1)
                import httpx

                transport = httpx.ASGITransport(app=server.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    async def post(text):
                        return await c.post("/v1/chat/completions", json=_chat(text))

                    t1 = asyncio.create_task(post("a" * 10))
                    await asyncio.sleep(0.05)
                    t2 = asyncio.create_task(post("b" * 20))
                    await asyncio.sleep(0.05)
                    t3 = asyncio.create_task(post("c" * 30))
                    await asyncio.sleep(0.05)

                    # prompts are "user:" + text: lengths 15, 25, 35
                    self.assertEqual(engine.admitted, [15],
                                     "only the first request reaches the engine")

                    engine.complete_next()
                    await asyncio.sleep(0.05)
                    self.assertEqual(engine.admitted, [15, 25],
                                     "second request runs before the third")

                    engine.complete_next()
                    await asyncio.sleep(0.05)
                    self.assertEqual(engine.admitted, [15, 25, 35])

                    engine.complete_next()
                    responses = await asyncio.gather(t1, t2, t3)
                    return responses

            responses = asyncio.run(go())
            for r in responses:
                self.assertEqual(r.status_code, 200, r.text)

    def test_over_pool_waiter_is_refused_instead_of_hanging(self):
        engine = _FakeEngine(ctx=400_000)
        with _Harness(engine, host_budget_bytes=U - 1) as _h:
            gate = server.STATE.admission
            assert isinstance(gate, server.AdmissionGate)

            async def go():
                with self.assertRaises(server.AdmissionRefused) as cm:
                    await gate.acquire(server._reservation(10, 10), "user:a#r0")
                return cm.exception

            exc = asyncio.run(go())
            self.assertEqual(exc.status_code, 503)
            self.assertEqual(exc.code, "insufficient_kv_pool")
            self.assertEqual(server.STATE.refused, 1)


if __name__ == "__main__":
    unittest.main()
