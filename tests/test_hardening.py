"""Hardening regression tests for the v0.1 public release.

Runs without a GPU or a checkpoint:

    python3 -m unittest discover -s tests -v

Covers the Python half of the audit: sandboxed chat templates, prompt /
max_tokens / sampling validation before the C ABI, the optional bearer auth and
the opt-in /debug/last route.
"""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import HTTPException  # noqa: E402
from jinja2.exceptions import SecurityError  # noqa: E402

from soniva_infer import server  # noqa: E402
from soniva_infer.binding import GenResult, load_sampling  # noqa: E402
from soniva_infer.tokenizer import ChatTemplate  # noqa: E402


class _StubEngine:
    ctx = 16
    vocab = 100


class _StubTokenizer:
    vocab_size = 100
    generation_defaults = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}


def _body(**kw):
    base = dict(
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=None,
        max_tokens=None,
        max_completion_tokens=None,
        seed=None,
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


class ChatTemplateSandboxTest(unittest.TestCase):
    def _template(self, source: str) -> ChatTemplate:
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "chat_template.jinja"), "w", encoding="utf-8") as f:
            f.write(source)
        return ChatTemplate(d)

    def test_generation_tag_still_renders(self):
        tmpl = self._template(
            "{% for m in messages %}{% generation %}{{ m.role }}:{{ m.content }}"
            "{% endgeneration %}\n{% endfor %}"
        )
        out = tmpl.render([{"role": "user", "content": "hi"}])
        self.assertIn("user:hi", out)

    def test_raise_exception_global(self):
        tmpl = self._template("{% if messages|length == 0 %}{{ raise_exception('empty') }}{% endif %}ok")
        self.assertEqual(tmpl.render([{"role": "user", "content": "x"}]), "ok")
        with self.assertRaises(ValueError):
            tmpl.render([])

    def test_dunder_escape_is_blocked(self):
        tmpl = self._template(
            "{{ ''.__class__.__mro__[1].__subclasses__()[0].__init__.__globals__ }}"
        )
        with self.assertRaises(SecurityError):
            tmpl.render([{"role": "user", "content": "x"}])

    def test_os_popen_escape_is_blocked(self):
        tmpl = self._template(
            "{{ cycler.__init__.__globals__.os.popen('id').read() }}"
        )
        with self.assertRaises(SecurityError):
            tmpl.render([{"role": "user", "content": "x"}])


class ValidationTest(unittest.TestCase):
    def setUp(self):
        self._engine, self._tokenizer = server.STATE.engine, server.STATE.tokenizer
        server.STATE.engine = _StubEngine()  # type: ignore[assignment]
        server.STATE.tokenizer = _StubTokenizer()  # type: ignore[assignment]

    def tearDown(self):
        server.STATE.engine, server.STATE.tokenizer = self._engine, self._tokenizer

    def test_prompt_at_ctx_is_rejected(self):
        with self.assertRaises(HTTPException) as cm:
            server._validate_prompt_ids(list(range(16)))
        self.assertEqual(cm.exception.status_code, 400)

    def test_prompt_over_ctx_is_rejected(self):
        with self.assertRaises(HTTPException):
            server._max_tokens(_body(max_tokens=4), 16)

    def test_token_id_outside_vocab_is_rejected(self):
        for bad in (-1, 100, 248320):
            with self.assertRaises(HTTPException) as cm:
                server._validate_prompt_ids([0, bad])
            self.assertEqual(cm.exception.status_code, 400)
            self.assertIn("vocabulary", cm.exception.detail)

    def test_max_tokens_is_clamped_to_room(self):
        self.assertEqual(server._max_tokens(_body(max_tokens=999), 15), 1)

    def test_max_completion_tokens_is_preferred_over_max_tokens(self):
        self.assertEqual(
            server._max_tokens(_body(max_tokens=2, max_completion_tokens=9), 4), 9
        )

    def test_max_completion_tokens_alone_is_used(self):
        self.assertEqual(server._max_tokens(_body(max_completion_tokens=7), 4), 7)

    def test_max_completion_tokens_is_clamped_to_room(self):
        self.assertEqual(server._max_tokens(_body(max_completion_tokens=999), 15), 1)

    def test_max_completion_tokens_zero_does_not_fall_through(self):
        # 0 must be rejected, not silently replaced by max_tokens or the default.
        with self.assertRaises(HTTPException) as cm:
            server._max_tokens(_body(max_tokens=4, max_completion_tokens=0), 4)
        self.assertEqual(cm.exception.status_code, 400)

    def test_default_cap_is_16384_clamped_to_room(self):
        # neither field: 16384 default, clamped to ctx 16 - prompt 4 = 12
        self.assertEqual(server._max_tokens(_body(), 4), 12)

    def test_default_cap_env_override(self):
        old = os.environ.get("SONIVA_DEFAULT_MAX_TOKENS")
        os.environ["SONIVA_DEFAULT_MAX_TOKENS"] = "10"
        try:
            self.assertEqual(server._max_tokens(_body(), 4), 10)
        finally:
            if old is None:
                os.environ.pop("SONIVA_DEFAULT_MAX_TOKENS", None)
            else:
                os.environ["SONIVA_DEFAULT_MAX_TOKENS"] = old

    def test_max_tokens_non_positive_is_rejected(self):
        for mt in (0, -3):
            with self.assertRaises(HTTPException):
                server._max_tokens(_body(max_tokens=mt), 4)

    def test_non_finite_sampling_is_rejected(self):
        for field in ("temperature", "top_p", "repetition_penalty"):
            with self.assertRaises(HTTPException) as cm:
                server._sampling(_body(**{field: float("nan")}))
            self.assertEqual(cm.exception.status_code, 400)
            with self.assertRaises(HTTPException):
                server._sampling(_body(**{field: float("inf")}))

    def test_out_of_range_sampling_is_rejected(self):
        cases = [
            {"temperature": -1.0},
            {"top_p": 1.5},
            {"top_k": -1},
            {"repetition_penalty": 0.0},
        ]
        for kw in cases:
            with self.assertRaises(HTTPException) as cm:
                server._sampling(_body(**kw))
            self.assertEqual(cm.exception.status_code, 400)

    def test_greedy_normalisation(self):
        self.assertEqual(server._sampling(_body(temperature=0)), (0.0, 1.0, 0, 1.0))

    def test_seed_bounds(self):
        self.assertEqual(server._seed(_body(seed=None)), 0)
        self.assertEqual(server._seed(_body(seed=2**32 - 1)), 2**32 - 1)
        for bad in (-1, 2**32):
            with self.assertRaises(HTTPException):
                server._seed(_body(seed=bad))

    def test_load_sampling_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            load_sampling(float("nan"), 0.9, 10, 1.0)
        with self.assertRaises(ValueError):
            load_sampling(0.7, 0.9, -2, 1.0)
        with self.assertRaises(ValueError):
            load_sampling(0.7, 0.9, 10, 0.0)
        # top_p is clamped into [0, 1] rather than rejected.
        self.assertEqual(load_sampling(0.7, 1.5, 10, 1.0), (0.7, 1.0, 10, 1.0))


class AuthTest(unittest.TestCase):
    def _request(self, path="/v1/models", auth=None):
        headers = {} if auth is None else {"authorization": auth}
        return types.SimpleNamespace(url=types.SimpleNamespace(path=path), headers=headers)

    async def _call(self, request, key):
        sentinel = object()

        async def call_next(_req):
            return sentinel

        old = server.API_KEY
        server.API_KEY = key
        try:
            return await server._require_api_key(request, call_next)
        finally:
            server.API_KEY = old

    def test_open_when_unset(self):
        import asyncio

        r = asyncio.run(self._call(self._request(), None))
        self.assertIsNot(r, None)
        self.assertEqual(getattr(r, "status_code", None), None)

    def test_health_is_always_open(self):
        import asyncio

        r = asyncio.run(self._call(self._request(path="/health"), "k"))
        self.assertEqual(getattr(r, "status_code", None), None)

    def test_missing_key_is_401(self):
        import asyncio

        r = asyncio.run(self._call(self._request(), "k"))
        self.assertEqual(r.status_code, 401)
        self.assertEqual(r.headers["www-authenticate"], "Bearer")

    def test_wrong_key_is_401(self):
        import asyncio

        r = asyncio.run(self._call(self._request(auth="Bearer nope"), "k"))
        self.assertEqual(r.status_code, 401)

    def test_right_key_passes(self):
        import asyncio

        r = asyncio.run(self._call(self._request(auth="Bearer k"), "k"))
        self.assertEqual(getattr(r, "status_code", None), None)

    def test_non_bearer_scheme_is_401(self):
        import asyncio

        r = asyncio.run(self._call(self._request(auth="Basic k"), "k"))
        self.assertEqual(r.status_code, 401)

    def test_non_ascii_key_is_401_not_500(self):
        import asyncio

        r = asyncio.run(self._call(self._request(auth="Bearer ключ"), "k"))
        self.assertEqual(r.status_code, 401)


class DebugRouteTest(unittest.TestCase):
    def test_debug_route_absent_by_default(self):
        paths = {getattr(r, "path", None) for r in server.app.routes}
        self.assertNotIn("/debug/last", paths)

    def test_debug_route_present_when_enabled(self):
        os.environ["SONIVA_DEBUG"] = "1"
        try:
            mod = importlib.reload(server)
            paths = {getattr(r, "path", None) for r in mod.app.routes}
            self.assertIn("/debug/last", paths)
        finally:
            os.environ.pop("SONIVA_DEBUG", None)
            importlib.reload(server)


class ChatTemplateKwargsTest(unittest.TestCase):
    """``chat_template_kwargs`` must not duplicate ``enable_thinking``.

    Regression seen on the reference 4x R9700 node (2026-12-13): the route passed
    ``enable_thinking`` explicitly *and* forwarded the copy from
    ``chat_template_kwargs``, so ``{"enable_thinking": false}`` raised
    ``TypeError: render_chat() got multiple values for keyword argument`` and
    surfaced as HTTP 500.
    """

    def _body(self, **kw):
        base = dict(enable_thinking=None, chat_template_kwargs=None)
        base.update(kw)
        return types.SimpleNamespace(**base)

    def test_kwargs_thinking_false_is_consumed(self):
        thinking, kwargs = server._template_args(
            self._body(chat_template_kwargs={"enable_thinking": False})
        )
        self.assertFalse(thinking)
        self.assertNotIn("enable_thinking", kwargs)

    def test_kwargs_thinking_true_is_consumed(self):
        thinking, kwargs = server._template_args(
            self._body(chat_template_kwargs={"enable_thinking": True})
        )
        self.assertTrue(thinking)
        self.assertEqual(kwargs, {})

    def test_top_level_field_wins(self):
        thinking, kwargs = server._template_args(
            self._body(
                enable_thinking=True,
                chat_template_kwargs={"enable_thinking": False},
            )
        )
        self.assertTrue(thinking)
        self.assertNotIn("enable_thinking", kwargs)

    def test_default_is_thinking_on(self):
        thinking, kwargs = server._template_args(self._body())
        self.assertTrue(thinking)
        self.assertEqual(kwargs, {})

    def test_add_generation_prompt_is_stripped(self):
        thinking, kwargs = server._template_args(
            self._body(chat_template_kwargs={"add_generation_prompt": True})
        )
        self.assertTrue(thinking)
        self.assertEqual(kwargs, {})

    def test_other_kwargs_are_forwarded(self):
        thinking, kwargs = server._template_args(
            self._body(
                chat_template_kwargs={
                    "enable_thinking": False,
                    "add_generation_prompt": True,
                    "foo": 1,
                }
            )
        )
        self.assertFalse(thinking)
        self.assertEqual(kwargs, {"foo": 1})

    def test_render_chat_signature_no_longer_collides(self):
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "chat_template.jinja"), "w", encoding="utf-8") as f:
            f.write(
                "{% if enable_thinking %}THINK{% else %}NOTHINK{% endif %}"
                "|{{ extra }}"
            )
        tmpl = ChatTemplate(d)
        thinking, kwargs = server._template_args(
            self._body(chat_template_kwargs={"enable_thinking": False, "extra": "x"})
        )
        out = tmpl.render(
            [{"role": "user", "content": "hi"}],
            add_generation_prompt=True,
            enable_thinking=thinking,
            **kwargs,
        )
        self.assertEqual(out, "NOTHINK|x")


class EngineFailureSurfaceTest(unittest.TestCase):
    """An engine/ABI exception must not be reported as a clean stop.

    Regression seen on the reference 4x R9700 node (2026-12-13): a v0.2.0 Python
    against a v0.2a library raised ``AttributeError: undefined symbol:
    soniva_prefill_begin`` on the engine thread, and the request came back as
    HTTP 200 with ``finish_reason: "stop"``, ``completion_tokens: 0`` and
    ``token_ids: []`` — indistinguishable from the model emitting EOS on token 0.
    v0.2.1 answers HTTP 500 with a sanitised body instead.
    """

    def test_sanitizer_strips_paths_and_newlines(self):
        raw = (
            "AttributeError: undefined symbol: soniva_prefill_begin\n"
            "  File \"/opt/example/lib/python/site-packages/x/binding.py\", line 1"
        )
        msg = server._sanitize_engine_error(raw)
        self.assertNotIn("/opt", msg)
        self.assertNotIn("\n", msg)
        self.assertIn("undefined symbol", msg)

    def test_sanitizer_is_bounded(self):
        msg = server._sanitize_engine_error("x" * 5000)
        self.assertEqual(len(msg), 300)

    def test_sanitizer_handles_empty(self):
        self.assertEqual(server._sanitize_engine_error(None), "engine failure")
        self.assertEqual(server._sanitize_engine_error("   "), "engine failure")

    def test_finish_marks_engine_failure(self):
        """_finish must say "error", not "stop", when the job returned rc != 0."""
        gen = server.GenerationStream(
            types.SimpleNamespace(),
            [1, 2, 3],
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,
            seed=0,
            max_tokens=8,
            stop=[],
            ignore_eos=False,
            kind="chat",
        )
        res = GenResult()
        res.rc = -1
        res.error = "AttributeError: undefined symbol: soniva_prefill_begin"
        gen._finish(res, cancelled=False)
        self.assertEqual(gen.meta["finish_reason"], "error")
        self.assertIn("undefined symbol", gen.meta["engine_error"])
        self.assertEqual(gen.meta["completion_tokens"], 0)

    def test_finish_keeps_eos_as_stop(self):
        """A zero-token stop is still a stop when the engine reported success."""
        gen = server.GenerationStream(
            types.SimpleNamespace(),
            [1, 2, 3],
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,
            seed=0,
            max_tokens=8,
            stop=[],
            ignore_eos=False,
            kind="chat",
        )
        res = GenResult()
        res.hit_eos = True
        gen._finish(res, cancelled=False)
        self.assertEqual(gen.meta["finish_reason"], "stop")
        self.assertIsNone(gen.meta["engine_error"])

    def test_non_stream_request_is_500(self):
        """End-to-end: a failing engine answers 500, not 200 with a fake stop."""
        import asyncio

        import httpx

        async def go():
            old = (server.STATE.engine, server.STATE.tokenizer, server.STATE.sem,
                   server.STATE.sessions, server.STATE.active_keys, server.API_KEY)
            server.STATE.engine = _FailingEngine()
            server.STATE.tokenizer = _StreamStubTokenizer()
            server.STATE.sem = asyncio.Semaphore(1)
            server.STATE.sessions = {}
            server.STATE.active_keys = set()
            server.API_KEY = None
            try:
                transport = httpx.ASGITransport(app=server.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                    body = {
                        "model": "qwen",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 8,
                        "temperature": 0,
                    }
                    r = await c.post("/v1/chat/completions", json=body)
                    rs = await c.post(
                        "/v1/chat/completions", json={**body, "stream": True}
                    )
                    rc = await c.post("/v1/completions", json={"prompt": "hi", "max_tokens": 8})
                    return r, rs, rc
            finally:
                (server.STATE.engine, server.STATE.tokenizer, server.STATE.sem,
                 server.STATE.sessions, server.STATE.active_keys, server.API_KEY) = old

        r, rs, rc = asyncio.run(go())
        for resp in (r, rs, rc):
            self.assertEqual(resp.status_code, 500, resp.text)
            err = resp.json()["error"]
            self.assertEqual(err["type"], "engine_error")
            self.assertIn("undefined symbol", err["message"])
            self.assertNotIn("/opt", err["message"])


class _StreamStubTokenizer:
    vocab_size = 100
    eos_ids = [2]
    generation_defaults = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}

    def render_chat(self, messages, tools=None, add_generation_prompt=True,
                    enable_thinking=True, **kwargs):
        return "hi"

    def encode(self, text, add_special_tokens=False):
        return [1, 2, 3]

    def decode(self, ids):
        return "x"

    def new_stream(self):
        return _StreamStubDetok()


class _StreamStubDetok:
    def push(self, tid):
        return ""

    def flush(self):
        return ""


class _FailingEngine:
    """Every generate() call fails on the engine thread with an ABI error."""

    ctx = 4096
    vocab = 100
    version = "stub-0.2.1"
    pos = 0
    init_s = 0.0
    active_jobs = 0
    has_sessions = True

    def pool_stats(self):
        return {"committed_bytes": 0, "budget_bytes": 1, "tokens": 0}

    def generate(self, prompt_ids, *, on_end=None, on_token=None, **kwargs):
        import concurrent.futures

        res = GenResult()
        res.rc = -1
        res.error = (
            "AttributeError: undefined symbol: soniva_prefill_begin "
            "(/opt/example/lib/libsoniva_infer.so)"
        )
        if on_end is not None:
            on_end(res)
        fut: concurrent.futures.Future = concurrent.futures.Future()
        fut.set_result(res)
        return fut

    def cancel(self):
        pass


if __name__ == "__main__":
    unittest.main()
