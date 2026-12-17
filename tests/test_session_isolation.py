"""Session-slot isolation tests: a utility call must not clobber a long thread.

The library keeps one engine session per key and reuses the longest prefix of
that session's history.  A ~500-token auto-title/summary call sent with the same
``user`` (or bearer key) as a 100k-token coding thread used to overwrite that
slot, so the next main turn cold-prefilled from zero.  These tests drive the real
FastAPI routes against a fake engine that reproduces the library's semantics
(one history per key, longest-common-prefix reuse), and assert the main thread
keeps its slot and its cache hit.

No GPU and no checkpoint needed:

    SONIVA_LIB=/path/libsoniva_infer.so python3 -m unittest tests.test_session_isolation -v
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from soniva_infer import server  # noqa: E402
from soniva_infer.binding import GenResult  # noqa: E402

USER = "desk-harness"
GEN_TOKENS = 8

_STATE_FIELDS = (
    "engine", "tokenizer", "model_id", "started", "inflight", "waiting", "served",
    "cancelled", "rejected", "evicted", "errored", "sem", "metrics_path",
    "max_queue", "max_sessions", "max_concurrent", "host_budget_bytes",
    "sessions", "active_keys", "active_cancels", "stopping", "drain_reason",
)


# --------------------------------------------------------------------- stubs
class _Tokenizer:
    """Prefix-preserving stub: rendered text is the message list, ids are chars."""

    vocab_size = 1024
    eos_ids = [0]
    generation_defaults = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}

    def render_chat(self, messages, tools=None, add_generation_prompt=True,
                    enable_thinking=True, **kwargs):
        # Append-only: turn N+1's text starts with turn N's text, which is what
        # a real chat template does when a turn is appended to the history.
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


class _SessionEngine:
    """Fake engine with the library's session semantics.

    ``soniva_prefill_begin`` reports the longest common prefix between the
    incoming prompt and the slot's stored history, and the slot's history then
    becomes the prompt plus the generated tokens.  That is exactly how a
    same-key utility call truncates a 100k-token thread.
    """

    ctx = 400_000
    vocab = 1024
    version = "stub-sessions"
    pos = 0
    init_s = 0.0
    active_jobs = 0
    has_sessions = True

    def __init__(self, gen_tokens: int = GEN_TOKENS) -> None:
        self.hist: dict[str, list[int]] = {}
        self.handles: dict[str, int] = {}
        self.created: list[str] = []
        self.destroyed: list[int] = []
        self.gen_tokens = gen_tokens

    def pool_stats(self):
        return {"committed_bytes": 0, "budget_bytes": 1, "tokens": 0}

    def generate(self, prompt_ids, *, session_key="anon", max_tokens=8,
                 on_end=None, on_token=None, **kwargs):
        key = session_key or "anon"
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


class _Recorder:
    """METRICS stand-in that keeps every record, so concurrent turns can be matched."""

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
    """Swap the module state for a fake engine, restore it afterwards."""

    def __init__(self, engine, *, max_sessions: int = 16,
                 host_budget_bytes: int = 64 << 30) -> None:
        self.engine = engine
        self.max_sessions = max_sessions
        self.host_budget_bytes = host_budget_bytes
        self.snap: dict = {}
        self.recorder = _Recorder()

    def __enter__(self):
        self.snap = {f: getattr(server.STATE, f) for f in _STATE_FIELDS}
        self.snap["METRICS"] = server.METRICS
        server.STATE.engine = self.engine  # type: ignore[assignment]
        server.STATE.tokenizer = _Tokenizer()  # type: ignore[assignment]
        server.STATE.model_id = "stub"
        server.STATE.started = time.time()
        server.STATE.inflight = 0
        server.STATE.waiting = 0
        server.STATE.served = 0
        server.STATE.cancelled = 0
        server.STATE.rejected = 0
        server.STATE.evicted = 0
        server.STATE.errored = 0
        server.STATE.sem = asyncio.Semaphore(4)
        server.STATE.max_queue = 8
        server.STATE.max_sessions = self.max_sessions
        server.STATE.max_concurrent = 4
        server.STATE.host_budget_bytes = self.host_budget_bytes
        server.STATE.sessions = {}
        server.STATE.active_keys = set()
        server.STATE.active_cancels = set()
        server.STATE.stopping = False
        server.STATE.drain_reason = ""
        server.API_KEY = None
        server.METRICS = self.recorder  # type: ignore[assignment]
        return self

    def __exit__(self, *exc):
        for f, v in self.snap.items():
            if f == "METRICS":
                server.METRICS = v
            else:
                setattr(server.STATE, f, v)


def _chat(messages, **kw):
    body = {
        "model": "qwen",
        "messages": messages,
        "max_tokens": 8,
        "temperature": 0,
        "enable_thinking": False,
        "user": USER,
    }
    body.update(kw)
    return body


def _main_thread():
    """A 100k-token coding thread: stable system prompt, big first user turn."""
    system = {"role": "system", "content": "You are a coding agent. Obey AGENTS.md."}
    first = {"role": "user", "content": "x" * 90_000}
    return system, first


def _utility_call():
    """The auto-title/summary call the desktop harness fires between turns."""
    return [
        {"role": "system", "content": "You write one-line titles for conversations."},
        {"role": "user", "content": "Summarise this thread: " + "z" * 420},
    ]


async def _run_requests(engine, turns, *, max_sessions=16):
    """POST each (body, headers) turn in order, capturing METRICS.last per turn."""
    import httpx

    out = []
    with _Harness(engine, max_sessions=max_sessions) as h:
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            for body, headers in turns:
                r = await c.post("/v1/chat/completions", json=body, headers=headers)
                out.append((r, h.recorder.meta_for(r.json().get("id", ""))))
    return out


# --------------------------------------------------------------------- tests
class SlotIsolationTest(unittest.TestCase):
    def test_utility_call_does_not_clobber_main_thread(self):
        """main turn 1 -> ~500-token utility call -> main turn 2 keeps its cache."""
        engine = _SessionEngine()
        system, first = _main_thread()
        turn1 = _chat([system, first])
        utility = _chat(_utility_call())
        turn2 = _chat([
            system,
            first,
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "y" * 2_000},
        ])

        r1, m1 = None, None
        r2, mu, r3, m3 = None, None, None, None
        results = asyncio.run(_run_requests(
            engine, [(turn1, {}), (utility, {}), (turn2, {})]
        ))
        (r1, m1), (r2, mu), (r3, m3) = results

        self.assertEqual(r1.status_code, 200, r1.text)
        self.assertEqual(r2.status_code, 200, r2.text)
        self.assertEqual(r3.status_code, 200, r3.text)

        # Turn 1 is a cold prefill; the utility call is tiny and shares the caller.
        self.assertEqual(m1["cache_hit_tokens"], 0)
        self.assertGreater(m1["prompt_tokens"], 80_000)
        self.assertLess(mu["prompt_tokens"], 1_000)
        self.assertEqual(mu["user_base"], m1["user_base"], "same caller, as reported")
        self.assertNotEqual(mu["session_slot"], m1["session_slot"],
                            "utility call must get its own slot")

        # Turn 2 lands back on turn 1's slot and reuses the whole prompt.
        self.assertEqual(m3["session_slot"], m1["session_slot"],
                         "main thread must stay on its original slot")
        self.assertEqual(m3["cache_hit_tokens"], m1["prompt_tokens"],
                         "main turn 2 must reuse turn 1's prefix")
        self.assertLess(m3["prefill_delta_tokens"], 3_000,
                        "only the new user message should be prefilled")

        # The engine's stored history: main slot still long, utility slot small.
        main_hist = engine.hist[m1["user_id"]]
        util_hist = engine.hist[mu["user_id"]]
        self.assertGreater(len(main_hist), 90_000)
        self.assertLess(len(util_hist), 1_000)
        self.assertEqual(len(engine.created), 2, engine.created)

    def test_two_concurrent_threads_same_user_do_not_clobber(self):
        """Two distinct threads from one user/key run interleaved on separate slots."""
        engine = _SessionEngine()

        def thread(name):
            system = {"role": "system", "content": f"You are agent {name}. Obey AGENTS.md."}
            first = {"role": "user", "content": name * 60_000}
            return system, first

        sys_a, first_a = thread("a")
        sys_b, first_b = thread("b")
        a1 = _chat([sys_a, first_a])
        b1 = _chat([sys_b, first_b])
        a2 = _chat([sys_a, first_a, {"role": "assistant", "content": ""},
                    {"role": "user", "content": "a" * 1_000}])
        b2 = _chat([sys_b, first_b, {"role": "assistant", "content": ""},
                    {"role": "user", "content": "b" * 1_000}])

        async def go():
            import httpx

            out = []
            with _Harness(engine) as h:
                transport = httpx.ASGITransport(app=server.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    async def post(body):
                        r = await c.post("/v1/chat/completions", json=body)
                        return r, h.recorder.meta_for(r.json().get("id", ""))

                    firsts = await asyncio.gather(post(a1), post(b1))
                    seconds = await asyncio.gather(post(a2), post(b2))
                    out = firsts + seconds
            return out

        (ra1, ma1), (rb1, mb1), (ra2, ma2), (rb2, mb2) = asyncio.run(go())
        for r in (ra1, rb1, ra2, rb2):
            self.assertEqual(r.status_code, 200, r.text)

        self.assertNotEqual(ma1["session_slot"], mb1["session_slot"])
        self.assertEqual(ma2["session_slot"], ma1["session_slot"])
        self.assertEqual(mb2["session_slot"], mb1["session_slot"])
        self.assertEqual(ma2["cache_hit_tokens"], ma1["prompt_tokens"])
        self.assertEqual(mb2["cache_hit_tokens"], mb1["prompt_tokens"])

    def test_explicit_session_id_is_used_verbatim(self):
        """An explicit X-Session-ID stays the caller's own separator."""
        engine = _SessionEngine()
        system, first = _main_thread()
        headers = {"X-Session-ID": "thread-7"}
        results = asyncio.run(_run_requests(engine, [
            (_chat([system, first]), headers),
            (_chat([system, first]), headers),
        ]))
        (r1, m1), (r2, m2) = results
        self.assertEqual(r1.status_code, 200, r1.text)
        self.assertEqual(r2.status_code, 200, r2.text)
        self.assertEqual(m1["user_base"], "sid:thread-7")
        self.assertEqual(m2["user_id"], "sid:thread-7")
        self.assertEqual(m2["session_slot"], "-")
        self.assertEqual(m2["cache_hit_tokens"], m1["prompt_tokens"],
                         "identical prompt on the same explicit id is a full hit")

    def test_bearer_key_is_scoped_per_root(self):
        """Without `user`, the bearer-key hash is the base and roots still separate."""
        engine = _SessionEngine()
        system, first = _main_thread()
        headers = {"Authorization": "Bearer sk-lab"}
        a = _chat([system, first], user=None)
        b = _chat(_utility_call(), user=None)
        (ra, ma), (rb, mb) = asyncio.run(
            _run_requests(engine, [(a, headers), (b, headers)])
        )
        self.assertEqual(ra.status_code, 200, ra.text)
        self.assertEqual(rb.status_code, 200, rb.text)
        self.assertTrue(ma["user_base"].startswith("key:"), ma["user_base"])
        self.assertEqual(mb["user_base"], ma["user_base"])
        self.assertNotEqual(mb["session_slot"], ma["session_slot"])


class EvictionPolicyTest(unittest.TestCase):
    def test_rank_orders_utility_slots_before_long_threads(self):
        now = time.monotonic()
        cases = {
            "tiny cold": server.SessionInfo(1, hist_len=500, last_used=now - 3600),
            "tiny hot": server.SessionInfo(3, hist_len=500, last_used=now),
            "big cold": server.SessionInfo(2, hist_len=100_000, last_used=now - 3600),
            "big hot": server.SessionInfo(4, hist_len=100_000, last_used=now),
        }
        ranked = sorted(cases, key=lambda k: server._evict_rank(cases[k], now))
        self.assertEqual(ranked, ["tiny cold", "tiny hot", "big cold", "big hot"])

    def test_eviction_recycles_cold_utility_slot_not_hot_thread(self):
        engine = _SessionEngine()
        now = time.monotonic()
        main_key = f"user:{USER}#r0123456789ab"
        util_key = f"user:{USER}#rba9876543210"
        engine.handles[main_key] = 11
        engine.handles[util_key] = 12
        with _Harness(engine, max_sessions=2) as _h:
            server.STATE.sessions = {
                main_key: server.SessionInfo(11, hist_len=100_000, last_used=now),
                util_key: server.SessionInfo(12, hist_len=500, last_used=now - 3600),
            }
            asyncio.run(server._evict_sessions(
                exclude=f"user:{USER}#rffffffffffff", active=set()
            ))
            self.assertEqual(engine.destroyed, [12])
            self.assertIn(main_key, server.STATE.sessions)
            self.assertNotIn(util_key, server.STATE.sessions)

    def test_eviction_keeps_the_long_thread_even_when_it_is_cold(self):
        engine = _SessionEngine()
        now = time.monotonic()
        main_key = f"user:{USER}#r0123456789ab"
        util_key = f"user:{USER}#rba9876543210"
        engine.handles[main_key] = 11
        engine.handles[util_key] = 12
        with _Harness(engine, max_sessions=2):
            server.STATE.sessions = {
                main_key: server.SessionInfo(11, hist_len=100_000, last_used=now - 3600),
                util_key: server.SessionInfo(12, hist_len=500, last_used=now),
            }
            asyncio.run(server._evict_sessions(
                exclude=f"user:{USER}#rffffffffffff", active=set()
            ))
            self.assertEqual(engine.destroyed, [12],
                             "a hot 500-token slot still goes before a cold 100k thread")


if __name__ == "__main__":
    unittest.main()
