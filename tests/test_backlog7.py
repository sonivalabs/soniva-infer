"""Backlog #7 tests: parallel host top-k + round-batched SSE.

Layers, none needs a GPU:

1. Engine source structure (``engine/snv_hosttopk.inc``, ``snv_prelude.inc``,
   ``snv_body.inc``): the parallel top-k header is included, the
   ``SONIVA_HOST_PARALLEL`` escape hatch exists, the pool stops at shutdown and
   the shard count is 4.
2. ``engine/test_hosttopk.cpp``: compiled and run with the local C++ compiler
   (skipped when no compiler is present).  Asserts the 4-shard scan + k-way
   merge equals the serial whole-vocab scan *bit-for-bit* and equals
   ``std::partial_sort`` across random, ascending, descending, all-equal and
   tie-heavy logits for K in {1, 2, 20, 40, 1024, 8192}.
3. ``binding._decode`` on_round callback: one call per verify round with the
   kept ids (EOS / max_tokens mid-round trims the list and still rewinds).
4. Serving-layer SSE: one batched ``data:`` frame per verify round (content
   frames == rounds), ``SONIVA_SSE_BATCH=0`` restores per-token frames with the
   same content, multi-byte UTF-8 split across tokens/rounds never emits
   U+FFFD, a stop sequence spanning a batched delta is trimmed without
   leaking, tool-call deltas reassemble, and the usage chunk framing holds.
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import Future

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from soniva_infer import server  # noqa: E402
from soniva_infer.binding import GenResult, SonivaEngine, _Job  # noqa: E402
from soniva_infer.tokenizer import StreamDetokenizer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENGINE = os.path.join(ROOT, "engine")

TOOLS = [{
    "type": "function",
    "function": {
        "name": "terminal",
        "description": "run a shell command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                       "required": ["command"]},
    },
}]


def _read(name: str) -> str:
    with open(os.path.join(ENGINE, name), encoding="utf-8") as f:
        return f.read()


# --------------------------------------------------------------- 1. structure
class EngineStructureTest(unittest.TestCase):
    def test_hosttopk_header(self):
        src = _read("snv_hosttopk.inc")
        self.assertIn("static constexpr int NW = 4;", src)
        self.assertIn("static void topk_scan(", src)
        self.assertIn("static void topk_merge(", src)
        self.assertIn("class Pool", src)
        self.assertIn("static inline bool better(", src)
        # the merge is a strict-order k-way merge, and the scan keeps the same
        # heap comparator as the serial sampler
        self.assertIn("if (better(cand, out[0])) { out[0] = cand; sift_down(out, 0); }", src)

    def test_prelude_wires_parallel_topk(self):
        src = _read("snv_prelude.inc")
        self.assertIn('#include "snv_hosttopk.inc"', src)
        self.assertIn("g_host_pool.run(snvht::NW, snv_ht_shard_job, &job);", src)
        self.assertIn("snvht::topk_merge(g_ht_shards, snvht::NW, K, g_ht_merged);", src)
        self.assertIn("g_host_parallel && K <= SNV_HT_KMAX", src)
        # the serial path is still present as the hatch / fallback
        self.assertIn("if (!sharded) {", src)
        self.assertIn("std::sort(heap.begin(), heap.end(), better);", src)
        # the full-vocab no-truncation branch and the semantics are untouched
        self.assertIn("if (K == VOCAB && !trunc_p)", src)

    def test_body_wires_flag_and_shutdown(self):
        src = _read("snv_body.inc")
        self.assertIn('getenv("SONIVA_HOST_PARALLEL")', src)
        self.assertIn("g_host_parallel = !(getenv(", src)
        self.assertIn("snv_host_pool_stop();", src)

    def test_hosttopk_publish_under_mutex_and_renotify(self):
        """Pool::run must publish gen_ under mu_ (lost-wakeup regression)."""
        src = _read("snv_hosttopk.inc")
        i = src.index("void run(int n, JobFn fn, void *ctx)")
        k = src.index("gen_.fetch_add(1", i)
        j = src.index("fn(0, ctx);", k)
        block = src[i:j]
        self.assertIn("std::lock_guard<std::mutex> lk(mu_);", block)
        self.assertLess(block.index("std::lock_guard"),
                        block.index("gen_.fetch_add(1"))
        self.assertIn("cv_.notify_all();", block[block.index("gen_.fetch_add(1"):])
        self.assertIn("re-notify", src)
        self.assertIn("set_spin_iters", src)
        harness = _read("test_hosttopk.cpp")
        self.assertIn("pool stress", harness)
        self.assertIn("set_spin_iters(spin_iters)", harness)
        self.assertIn("std::_Exit(1)", harness)


# ------------------------------------------------------- 2. C++ harness bit-check
class HostTopkHarnessTest(unittest.TestCase):
    def test_harness_bit_identical_to_serial(self):
        cc = shutil.which("g++") or shutil.which("clang++")
        if not cc:
            self.skipTest("no C++ compiler on this controller")
        src = os.path.join(ENGINE, "test_hosttopk.cpp")
        with tempfile.TemporaryDirectory() as td:
            exe = os.path.join(td, "test_hosttopk")
            cmd = [cc, "-O2", "-std=c++17", "-pthread", "-I", ENGINE, src, "-o", exe]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, f"compile failed:\n{r.stderr[-2000:]}")
            r = subprocess.run([exe], capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("PASS", r.stdout)
            self.assertIn("bit-identical", r.stdout)
            self.assertIn("sharded", r.stdout)


# ------------------------------------------------------- 3. binding on_round API
class _FakeLib:
    """Fake engine: returns the configured token list per soniva_step round."""

    def __init__(self, rounds):
        self.rounds = rounds
        self.i = 0
        self.rewinds = []

    def soniva_step(self, cfg, out, n_out):
        toks = self.rounds[min(self.i, len(self.rounds) - 1)]
        self.i += 1
        for k, t in enumerate(toks):
            out[k] = t
        n_out._obj.value = len(toks)
        return 0

    def soniva_step_rewind(self, keep):
        self.rewinds.append(keep)
        return 0


def _bare_engine(lib):
    eng = SonivaEngine.__new__(SonivaEngine)
    eng._lib = lib
    eng._active = []
    eng._has_sessions = True
    eng._has_vocab = False
    eng._bind = lambda job: None  # type: ignore[assignment]
    return eng


def _job(**kw):
    base = dict(
        ids=[1, 2, 3], max_tokens=16, temperature=0.6, top_p=0.95, top_k=20,
        repetition_penalty=1.0, seed=42, eos_ids=(), cancel=None,
        on_token=None, on_end=None, t_submit=time.perf_counter(),
        session_key="user:u#b7",
    )
    base.update(kw)
    job = _Job(**base)
    job.state = "decode"
    job.handle = 1
    return job


def _run(eng, job, max_passes=20):
    for _ in range(max_passes):
        if job.state == "done":
            break
        eng._schedule()
    return job


class BindingRoundCallbackTest(unittest.TestCase):
    def test_engine_advertises_round_callbacks(self):
        self.assertTrue(getattr(SonivaEngine, "round_callbacks", False))

    def test_on_round_once_per_round_with_kept_ids(self):
        lib = _FakeLib([[11, 12, 13], [21], [31, 32]])
        eng = _bare_engine(lib)
        job = _job(max_tokens=6)
        eng._active = [job]
        rounds, toks = [], []
        job.on_round = lambda tids, ts: rounds.append(list(tids))
        job.on_token = lambda tok, idx, ts: toks.append(tok)
        _run(eng, job)
        self.assertEqual(rounds, [[11, 12, 13], [21], [31, 32]])
        self.assertEqual(toks, [11, 12, 13, 21, 31, 32])
        self.assertEqual(job.res.token_ids, [11, 12, 13, 21, 31, 32])

    def test_on_round_trims_at_eos_and_still_rewinds(self):
        lib = _FakeLib([[5, 0, 7, 8]])
        eng = _bare_engine(lib)
        job = _job(max_tokens=10, eos_ids=(0,))
        eng._active = [job]
        rounds = []
        job.on_round = lambda tids, ts: rounds.append(list(tids))
        _run(eng, job)
        self.assertEqual(rounds, [[5, 0]], "only the committed prefix is reported")
        self.assertEqual(job.res.token_ids, [5, 0])
        self.assertTrue(job.res.hit_eos)
        self.assertEqual(lib.rewinds, [2])

    def test_on_round_trims_at_max_tokens(self):
        lib = _FakeLib([[11, 12, 13]])
        eng = _bare_engine(lib)
        job = _job(max_tokens=2)
        eng._active = [job]
        rounds = []
        job.on_round = lambda tids, ts: rounds.append(list(tids))
        _run(eng, job)
        self.assertEqual(rounds, [[11, 12]])
        self.assertEqual(job.res.token_ids, [11, 12])
        self.assertEqual(lib.rewinds, [2])

    def test_generate_accepts_on_round_and_stores_it_on_job(self):
        class Lib:
            def soniva_ctx(self):
                return 4096

        eng = _bare_engine(Lib())
        eng._jobs = queue.Queue()
        cb = lambda tids, ts: None  # noqa: E731
        fut = eng.generate([1, 2, 3], max_tokens=2, on_round=cb)
        kind, job = eng._jobs.get_nowait()
        self.assertEqual(kind, "gen")
        self.assertIs(job.on_round, cb)
        self.assertIsNone(job.on_token)
        fut.cancel()


# ------------------------------------------------------ 4. SSE batching harness
class _RoundTokenizer:
    """Stub tokenizer: token id -> raw bytes; incremental UTF-8 via the real
    StreamDetokenizer so multi-byte splitting is exercised for real."""

    vocab_size = 64
    eos_ids = [2]
    generation_defaults = {"temperature": 1.0, "top_p": 1.0, "top_k": 0}

    def __init__(self, pieces: list[bytes]) -> None:
        self.pieces = pieces

    def render_chat(self, messages, tools=None, add_generation_prompt=True,
                    enable_thinking=True, **kwargs):
        return "hi"

    def encode(self, text, add_special_tokens=False):
        return [1, 2, 3]

    def decode(self, ids, skip_special_tokens=True):
        return b"".join(self.pieces[i] for i in ids if 0 <= i < len(self.pieces)).decode(
            "utf-8", errors="replace"
        )

    def new_stream(self):
        id2b = {i: b for i, b in enumerate(self.pieces)}
        return StreamDetokenizer(id2b, set())


class _RoundEngine:
    """Stub engine that reports verify rounds via on_round (binding contract)."""

    round_callbacks = True
    ctx = 4096
    vocab = 100
    version = "stub"
    pos = 0
    init_s = 0.0
    active_jobs = 0
    has_sessions = True

    def __init__(self, rounds: list[list[int]]) -> None:
        self.rounds = rounds
        self.saw_kwargs: list[dict] = []

    def pool_stats(self):
        return {"committed_bytes": 0, "budget_bytes": 1, "tokens": 0}

    def generate(self, prompt_ids, *, on_end=None, on_token=None, on_round=None, **kwargs):
        self.saw_kwargs.append({"has_on_round": on_round is not None,
                                "has_on_token": on_token is not None})
        res = GenResult()
        res.token_ids = [t for r in self.rounds for t in r]
        res.hit_eos = True
        res.step_ms = [1.0] * len(self.rounds)
        res.round_tokens = [len(r) for r in self.rounds]
        res.accepted = [max(0, len(r) - 1) for r in self.rounds]
        res.t_first_token = time.perf_counter()
        res.t_end = res.t_first_token
        ts = res.t_first_token
        for r in self.rounds:
            for j, t in enumerate(r):
                if on_token is not None:
                    on_token(t, j, ts)
            if on_round is not None:
                on_round(list(r), ts)
        if on_end is not None:
            on_end(res)
        fut: Future = Future()
        fut.set_result(res)
        return fut

    def cancel(self):
        pass


class _LegacyEngine(_RoundEngine):
    """Stub engine without round_callbacks: the pre-Backlog-#7 contract."""

    round_callbacks = False

    def generate(self, prompt_ids, *, on_end=None, on_token=None, **kwargs):
        assert "on_round" not in kwargs, "legacy engine must not receive on_round"
        return super().generate(prompt_ids, on_end=on_end, on_token=on_token, on_round=None)


class SSERoundBatchTest(unittest.TestCase):
    def _post(self, engine, tokenizer, body: dict, env: dict | None = None):
        old_env = {k: os.environ.get(k) for k in (env or {})}

        async def go():
            old = (server.STATE.engine, server.STATE.tokenizer, server.STATE.sem,
                   server.STATE.sessions, server.STATE.active_keys, server.API_KEY,
                   server.STATE.max_queue)
            server.STATE.engine = engine  # type: ignore[assignment]
            server.STATE.tokenizer = tokenizer  # type: ignore[assignment]
            server.STATE.sem = asyncio.Semaphore(1)
            server.STATE.sessions = {}
            server.STATE.active_keys = set()
            server.STATE.max_queue = 8
            server.API_KEY = None
            try:
                import httpx

                transport = httpx.ASGITransport(app=server.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    return await c.post("/v1/chat/completions", json=body)
            finally:
                (server.STATE.engine, server.STATE.tokenizer, server.STATE.sem,
                 server.STATE.sessions, server.STATE.active_keys, server.API_KEY,
                 server.STATE.max_queue) = old

        try:
            for k, v in (env or {}).items():
                os.environ[k] = v
            return asyncio.run(go())
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    @staticmethod
    def _frames(resp):
        return [
            json.loads(line[len("data: "):])
            for line in resp.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]

    def _body(self, **kw):
        body = {
            "model": "qwen",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32,
            "temperature": 0.6,
            "stream": True,
            "enable_thinking": False,
        }
        body.update(kw)
        return body

    def test_one_content_frame_per_round(self):
        pieces = [b"Hel", b"lo ", b"wor", b"ld", b"!"]
        eng = _RoundEngine([[0, 1, 2], [3], [4]])
        tok = _RoundTokenizer(pieces)
        r = self._post(eng, tok, self._body())
        self.assertEqual(r.status_code, 200, r.text)
        frames = self._frames(r)
        content_frames = [
            f for f in frames
            if f.get("choices") and f["choices"][0]["delta"].get("content")
        ]
        self.assertEqual(len(content_frames), 3,
                         "one content frame per verify round (3 rounds, 5 tokens)")
        content = "".join(f["choices"][0]["delta"].get("content") or "" for f in frames if f.get("choices"))
        self.assertEqual(content, "Hello world!")
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(eng.saw_kwargs[0]["has_on_round"], True)
        self.assertEqual(eng.saw_kwargs[0]["has_on_token"], False)

    def test_sse_batch_escape_hatch_restores_per_token_frames(self):
        pieces = [b"Hel", b"lo ", b"wor", b"ld", b"!"]
        eng = _RoundEngine([[0, 1, 2], [3], [4]])
        tok = _RoundTokenizer(pieces)
        r = self._post(eng, tok, self._body(), env={"SONIVA_SSE_BATCH": "0"})
        self.assertEqual(r.status_code, 200, r.text)
        frames = self._frames(r)
        content_frames = [
            f for f in frames
            if f.get("choices") and f["choices"][0]["delta"].get("content")
        ]
        self.assertEqual(len(content_frames), 5, "one frame per token when batching is off")
        content = "".join(f["choices"][0]["delta"].get("content") or "" for f in frames if f.get("choices"))
        self.assertEqual(content, "Hello world!")
        self.assertEqual(eng.saw_kwargs[0]["has_on_token"], True)
        self.assertEqual(eng.saw_kwargs[0]["has_on_round"], False)

    def test_batched_multibyte_utf8_across_tokens_and_rounds(self):
        # 中 = e4 b8 ad (split inside round 0), 😀 = f0 9f 98 80 (split round 1)
        pieces = [b"\xe4\xb8", b"\xad", b"\xf0\x9f", b"\x98\x80"]
        eng = _RoundEngine([[0, 1], [2, 3]])
        tok = _RoundTokenizer(pieces)
        r = self._post(eng, tok, self._body())
        self.assertEqual(r.status_code, 200, r.text)
        frames = self._frames(r)
        content = "".join(f["choices"][0]["delta"].get("content") or "" for f in frames if f.get("choices"))
        self.assertEqual(content, "\u4e2d\U0001f600")
        self.assertNotIn("\ufffd", content)

    def test_batched_stop_sequence_trimmed_without_leak(self):
        # tokens spell "abcSTOPdef"; the stop spans a round boundary
        pieces = [b"ab", b"cS", b"TO", b"Pd", b"ef"]
        eng = _RoundEngine([[0, 1], [2, 3, 4]])
        tok = _RoundTokenizer(pieces)
        r = self._post(eng, tok, self._body(stop=["STOP"]))
        self.assertEqual(r.status_code, 200, r.text)
        frames = self._frames(r)
        content = "".join(f["choices"][0]["delta"].get("content") or "" for f in frames if f.get("choices"))
        self.assertEqual(content, "abc")
        self.assertNotIn("STOP", content)
        self.assertNotIn("def", content)
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "stop")

    def test_batched_tool_call_streaming(self):
        xml = b"<tool_call>\n<function=terminal>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>"
        pieces = [xml[i:i + 7] for i in range(0, len(xml), 7)]
        rounds = [list(range(i, min(i + 3, len(pieces)))) for i in range(0, len(pieces), 3)]
        eng = _RoundEngine(rounds)
        tok = _RoundTokenizer(pieces)
        r = self._post(eng, tok, self._body(tools=TOOLS))
        self.assertEqual(r.status_code, 200, r.text)
        frames = self._frames(r)
        args = "".join(
            (tc.get("function") or {}).get("arguments", "")
            for f in frames for tc in ((f.get("choices") or [{}])[0].get("delta") or {}).get("tool_calls") or []
        )
        self.assertEqual(json.loads(args), {"command": "ls -la"})
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_batched_usage_chunk_framing(self):
        pieces = [b"4"]
        eng = _RoundEngine([[0]])
        tok = _RoundTokenizer(pieces)
        r = self._post(eng, tok, self._body(max_tokens=1,
                                            stream_options={"include_usage": True}))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.text.rstrip().endswith("data: [DONE]"))
        frames = self._frames(r)
        finish = [f for f in frames if f.get("choices") and f["choices"][0].get("finish_reason")]
        usage = [f for f in frames if f.get("usage") is not None and not f.get("choices")]
        self.assertEqual(len(finish), 1)
        self.assertEqual(finish[0]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(usage), 1)
        self.assertEqual(usage[0]["usage"]["completion_tokens"], 1)
        self.assertEqual(usage[0]["usage"]["prompt_tokens"], 3)

    def test_completions_stream_uses_the_same_batched_rounds(self):
        pieces = [b"Hel", b"lo ", b"wor", b"ld"]
        eng = _RoundEngine([[0, 1], [2, 3]])
        tok = _RoundTokenizer(pieces)

        async def go():
            old = (server.STATE.engine, server.STATE.tokenizer, server.STATE.sem,
                   server.STATE.sessions, server.STATE.active_keys, server.API_KEY,
                   server.STATE.max_queue)
            server.STATE.engine = eng  # type: ignore[assignment]
            server.STATE.tokenizer = tok  # type: ignore[assignment]
            server.STATE.sem = asyncio.Semaphore(1)
            server.STATE.sessions = {}
            server.STATE.active_keys = set()
            server.STATE.max_queue = 8
            server.API_KEY = None
            try:
                import httpx

                transport = httpx.ASGITransport(app=server.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    return await c.post("/v1/completions", json={
                        "model": "qwen", "prompt": "hi", "max_tokens": 8,
                        "temperature": 0.6, "stream": True,
                    })
            finally:
                (server.STATE.engine, server.STATE.tokenizer, server.STATE.sem,
                 server.STATE.sessions, server.STATE.active_keys, server.API_KEY,
                 server.STATE.max_queue) = old

        r = asyncio.run(go())
        self.assertEqual(r.status_code, 200, r.text)
        frames = self._frames(r)
        text_frames = [f for f in frames
                       if f.get("choices") and f["choices"][0].get("text")]
        self.assertEqual(len(text_frames), 2, "one completions frame per verify round")
        text = "".join(f["choices"][0]["text"] for f in text_frames)
        self.assertEqual(text, "Hello world")

    def test_legacy_engine_without_round_callbacks(self):
        pieces = [b"Hel", b"lo"]
        eng = _LegacyEngine([[0], [1]])
        tok = _RoundTokenizer(pieces)
        r = self._post(eng, tok, self._body())
        self.assertEqual(r.status_code, 200, r.text)
        frames = self._frames(r)
        content = "".join(f["choices"][0]["delta"].get("content") or "" for f in frames if f.get("choices"))
        self.assertEqual(content, "Hello")
        self.assertEqual(eng.saw_kwargs[0]["has_on_token"], True)


if __name__ == "__main__":
    unittest.main()
