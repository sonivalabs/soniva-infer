"""Tests for the Qwen XML ``<tool_call>`` parser (no GPU, no checkpoint).

    python3 -m unittest tests.test_toolcall -v

Three layers:

* parser unit tests — the format, malformed input, whitespace handling;
* streaming/non-streaming equivalence — the same parser runs both paths, so a
  char-by-char feed must reproduce ``parse_tool_calls`` exactly;
* route tests — a stub engine emits a fixed text char by char through the real
  ``/v1/chat/completions`` handler, so the JSON body and the SSE deltas are
  checked end to end (mirrors ``test_hardening.EngineFailureSurfaceTest``).
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import time
import types
import unittest
from concurrent.futures import Future

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from soniva_infer import server  # noqa: E402
from soniva_infer.binding import GenResult  # noqa: E402
from soniva_infer.reasoning import CLOSE as THINK_CLOSE, OPEN as THINK_OPEN  # noqa: E402
from soniva_infer.toolcall import (  # noqa: E402
    ToolCallStreamParser,
    build_parameter_schemas,
    coerce_value,
    normalize_tool_arguments,
    parse_tool_calls,
    wants_tool_parsing,
)

XML = (
    "<tool_call>\n"
    "<function=terminal>\n"
    "<parameter=command>\n"
    "git status --short\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>"
)


def _stream(text: str, cuts: list[int]) -> tuple[str, list[dict], list[dict]]:
    """Feed ``text`` in the pieces delimited by ``cuts``; return the reassembled view."""
    p = ToolCallStreamParser()
    content: list[str] = []
    calls: dict[int, dict] = {}
    events = []
    prev = 0
    for cut in cuts:
        events += p.push(text[prev:cut])
        prev = cut
    events += p.push(text[prev:])
    events += p.flush()
    for kind, payload in events:
        if kind == "content":
            content.append(payload)
            continue
        idx = payload["index"]
        call = calls.setdefault(idx, {"id": None, "name": None, "arguments": ""})
        fn = payload.get("function") or {}
        if payload.get("id"):
            call["id"] = payload["id"]
        if fn.get("name") is not None:
            call["name"] = fn["name"]
        call["arguments"] += fn.get("arguments", "")
    ordered = [calls[i] for i in sorted(calls)]
    return "".join(content), ordered, p.calls


class ParseTest(unittest.TestCase):
    def test_reference_format(self):
        content, calls = parse_tool_calls(XML)
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "terminal")
        self.assertEqual(call["function"]["arguments"], '{"command": "git status --short"}')
        self.assertEqual(json.loads(call["function"]["arguments"]), {"command": "git status --short"})
        self.assertTrue(call["id"].startswith("call_"))

    def test_no_tool_call_is_untouched(self):
        text = "The answer is 4."
        self.assertEqual(parse_tool_calls(text), (text, []))

    def test_text_before_the_call_is_content(self):
        content, calls = parse_tool_calls("Let me check.\n\n" + XML)
        self.assertEqual(content, "Let me check.")
        self.assertEqual(len(calls), 1)

    def test_two_calls(self):
        text = XML + "\n" + XML.replace("git status --short", "ls")
        content, calls = parse_tool_calls(text)
        self.assertEqual(content, "")
        self.assertEqual([c["function"]["name"] for c in calls], ["terminal", "terminal"])
        self.assertEqual(
            [json.loads(c["function"]["arguments"]) for c in calls],
            [{"command": "git status --short"}, {"command": "ls"}],
        )

    def test_multiple_parameters_and_multiline_value(self):
        text = (
            "<tool_call>\n<function=edit>\n"
            "<parameter=path>\n/tmp/a.py\n</parameter>\n"
            "<parameter=body>\ndef f():\n    return 1\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        _, calls = parse_tool_calls(text)
        args = json.loads(calls[0]["function"]["arguments"])
        self.assertEqual(args["path"], "/tmp/a.py")
        self.assertEqual(args["body"], "def f():\n    return 1")

    def test_no_parameters(self):
        _, calls = parse_tool_calls("<tool_call>\n<function=ping>\n</function>\n</tool_call>")
        self.assertEqual(calls[0]["function"]["arguments"], "{}")

    def test_function_without_closing_tool_call_is_accepted(self):
        # The template says "NO suffix" after the call, so a stream that stops
        # right after </function> still carries a complete call.
        _, calls = parse_tool_calls(
            "<tool_call>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>"
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"command": "ls"})

    def test_unterminated_call_is_content_not_a_call(self):
        text = "<tool_call>\n<function=terminal>\n<parameter=command>\ngit st"
        content, calls = parse_tool_calls(text)
        self.assertEqual(calls, [])
        self.assertIn("git st", content)

    def test_unterminated_tool_call_without_function(self):
        content, calls = parse_tool_calls("before <tool_call>\n<function=te")
        self.assertEqual(calls, [])
        self.assertIn("before", content)

    def test_empty_tool_call_block(self):
        content, calls = parse_tool_calls("a<tool_call></tool_call>b")
        self.assertEqual(calls, [])
        self.assertEqual(content, "ab")

    def test_whitespace_only_around_call_is_dropped(self):
        content, calls = parse_tool_calls("\n\n" + XML + "\n\n")
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)

    def test_non_ascii_value(self):
        text = XML.replace("git status --short", "grep -r 'ключ' .")
        _, calls = parse_tool_calls(text)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"])["command"], "grep -r 'ключ' .")

    def test_arguments_json_is_parseable_for_quotes_and_newlines(self):
        text = (
            "<tool_call>\n<function=terminal>\n"
            "<parameter=command>\npython3 -c \"print('a\\nb')\"\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        _, calls = parse_tool_calls(text)
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"])["command"],
            "python3 -c \"print('a\\nb')\"",
        )


class SchemaTest(unittest.TestCase):
    """Schema-aware coercion: XML text -> the type the tool declared."""

    def _parse(self, params: dict, value_xml: str) -> dict:
        text = (
            "<tool_call>\n<function=run>\n"
            f"{value_xml}"
            "</function>\n</tool_call>"
        )
        tools = [{
            "type": "function",
            "function": {"name": "run", "parameters": {
                "type": "object", "properties": params}},
        }]
        _, calls = parse_tool_calls(text, tools)
        return json.loads(calls[0]["function"]["arguments"])

    def test_integer(self):
        args = self._parse({"n": {"type": "integer"}},
                           "<parameter=n>\n42\n</parameter>\n")
        self.assertEqual(args, {"n": 42})
        self.assertIsInstance(args["n"], int)

    def test_number(self):
        args = self._parse({"x": {"type": "number"}},
                           "<parameter=x>\n0.5\n</parameter>\n")
        self.assertEqual(args["x"], 0.5)

    def test_boolean(self):
        args = self._parse({"flag": {"type": "boolean"}},
                           "<parameter=flag>\ntrue\n</parameter>\n")
        self.assertIs(args["flag"], True)

    def test_array(self):
        args = self._parse({"paths": {"type": "array", "items": {"type": "string"}}},
                           '<parameter=paths>\n["a.py", "b.py"]\n</parameter>\n')
        self.assertEqual(args["paths"], ["a.py", "b.py"])

    def test_object(self):
        args = self._parse({"opts": {"type": "object"}},
                           '<parameter=opts>\n{"depth": 2}\n</parameter>\n')
        self.assertEqual(args["opts"], {"depth": 2})

    def test_string_schema_keeps_text(self):
        args = self._parse({"command": {"type": "string"}},
                           "<parameter=command>\n42\n</parameter>\n")
        self.assertEqual(args["command"], "42")

    def test_no_schema_keeps_text(self):
        args = self._parse({}, "<parameter=n>\n42\n</parameter>\n")
        self.assertEqual(args["n"], "42")

    def test_bad_value_falls_back_to_string(self):
        args = self._parse({"n": {"type": "integer"}},
                           "<parameter=n>\nnot a number\n</parameter>\n")
        self.assertEqual(args["n"], "not a number")

    def test_wrong_json_type_falls_back(self):
        args = self._parse({"paths": {"type": "array"}},
                           '<parameter=paths>\n{"a": 1}\n</parameter>\n')
        self.assertEqual(args["paths"], '{"a": 1}')

    def test_anyof_type_is_resolved(self):
        args = self._parse({"n": {"anyOf": [{"type": "integer"}, {"type": "string"}]}},
                           "<parameter=n>\n7\n</parameter>\n")
        self.assertEqual(args["n"], 7)

    def test_coerce_value_direct(self):
        self.assertEqual(coerce_value(" 3 ", {"type": "integer"}), 3)
        self.assertEqual(coerce_value("x", {"type": "integer"}), "x")
        self.assertEqual(coerce_value("False", {"type": "boolean"}), False)
        self.assertEqual(coerce_value("maybe", {"type": "boolean"}), "maybe")
        self.assertEqual(coerce_value(" [1] ", {"type": "array"}), [1])
        self.assertEqual(coerce_value("plain", {"type": "string"}), "plain")

    def test_schema_map_from_flat_tool_shape(self):
        schemas = build_parameter_schemas([{"name": "f", "parameters": {
            "type": "object", "properties": {"a": {"type": "integer"}}}}])
        self.assertEqual(schemas, {"f": {"a": {"type": "integer"}}})

    def test_schema_map_skips_tools_without_properties(self):
        schemas = build_parameter_schemas([{"type": "function", "function": {"name": "f"}}])
        self.assertEqual(schemas, {})

    def test_streaming_coerces_identically(self):
        p = ToolCallStreamParser(build_parameter_schemas([{
            "type": "function",
            "function": {"name": "run", "parameters": {
                "type": "object", "properties": {"n": {"type": "integer"}}}},
        }]))
        text = "<tool_call>\n<function=run>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>"
        events = []
        for i in range(len(text)):
            events += p.push(text[i])
        events += p.flush()
        args = "".join(x["function"]["arguments"] for k, x in events if k == "tool_call")
        self.assertEqual(json.loads(args), {"n": 5})


class StreamEquivalenceTest(unittest.TestCase):
    def test_split_mid_open_tag(self):
        # "<tool_" / "call>" — the OPEN marker straddles a chunk boundary.
        text = "pre " + XML + " post"
        cut = text.index("<tool_call>") + len("<tool_")
        content, streamed, _ = _stream(text, [cut])
        whole = parse_tool_calls(text)
        self.assertEqual(content, whole[0])
        self.assertEqual(len(streamed), 1)
        self.assertEqual(streamed[0]["arguments"], whole[1][0]["function"]["arguments"])

    def test_split_mid_close_tag(self):
        # "</para" / "meter>" — the parameter close straddles a chunk boundary.
        text = XML
        cut = text.index("</parameter>") + len("</para")
        content, streamed, _ = _stream(text, [cut])
        self.assertEqual(content, "")
        self.assertEqual(json.loads(streamed[0]["arguments"]),
                         {"command": "git status --short"})

    def test_split_mid_function_close(self):
        # "</func" / "tion>" — a call only completes when the marker lands.
        text = XML
        cut = text.index("</function>") + len("</func")
        p = ToolCallStreamParser()
        first = [x for k, x in p.push(text[:cut]) if k == "tool_call"]
        self.assertEqual(first, [])
        rest = p.push(text[cut:]) + p.flush()
        self.assertEqual(len([x for k, x in rest if k == "tool_call"]), 3)

    def test_char_by_char_matches_whole(self):
        text = "Let me check.\n\n" + XML + "\nDone."
        whole_content, whole_calls = parse_tool_calls(text)
        content, streamed, _ = _stream(text, list(range(1, len(text))))
        self.assertEqual(content, whole_content)
        self.assertEqual(
            [(c["name"], c["arguments"]) for c in streamed],
            [(c["function"]["name"], c["function"]["arguments"]) for c in whole_calls],
        )

    def test_every_single_cut_matches_whole(self):
        text = "pre " + XML + " post"
        whole = parse_tool_calls(text)
        for cut in range(1, len(text)):
            content, streamed, _ = _stream(text, [cut])
            self.assertEqual(content, whole[0], f"cut={cut}")
            self.assertEqual(
                [(c["name"], c["arguments"]) for c in streamed],
                [(c["function"]["name"], c["function"]["arguments"]) for c in whole[1]],
                f"cut={cut}",
            )

    def test_call_deltas_are_emitted_at_close(self):
        p = ToolCallStreamParser()
        early = [
            payload for kind, payload in p.push(
                "<tool_call>\n<function=terminal>\n<parameter=command>\ngit"
            ) if kind == "tool_call"
        ]
        self.assertEqual(early, [], "no tool_call delta before </function>")
        events = p.push(" status --short\n</parameter>\n</function>\n</tool_call>")
        deltas = [payload for kind, payload in events if kind == "tool_call"]
        self.assertTrue(deltas[0]["id"].startswith("call_"))
        self.assertEqual(deltas[0]["function"], {"name": "terminal", "arguments": ""})
        args = "".join(d["function"]["arguments"] for d in deltas)
        self.assertEqual(json.loads(args), {"command": "git status --short"})

    def test_truncated_call_emits_no_tool_call_delta(self):
        p = ToolCallStreamParser()
        events = p.push("<tool_call>\n<function=terminal>\n<parameter=command>\ngit st")
        events += p.flush()
        self.assertEqual([k for k, _ in events if k == "tool_call"], [])
        self.assertEqual(p.calls, [])
        self.assertIn("git st", "".join(v for k, v in events if k == "content"))

    def test_argument_fragments_are_valid_json_when_joined(self):
        p = ToolCallStreamParser()
        events = p.push(XML)
        events += p.flush()
        frags = "".join(
            payload["function"]["arguments"]
            for kind, payload in events
            if kind == "tool_call"
        )
        self.assertEqual(json.loads(frags), {"command": "git status --short"})

    def test_index_increments_across_calls(self):
        p = ToolCallStreamParser()
        events = p.push(XML + XML)
        events += p.flush()
        indexes = [payload["index"] for kind, payload in events if kind == "tool_call"]
        self.assertEqual(sorted(set(indexes)), [0, 1])

    def test_fuzz_matches_whole(self):
        rng = random.Random(20261214)
        alphabet = [
            "a", " ", "\n", "<", ">", "/", "=", "tool_call", "<tool_call>",
            "</tool_call>", "<function=x>", "</function>", "<parameter=k>",
            "</parameter>", "git status",
        ]
        for _ in range(300):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 30)))
            whole = parse_tool_calls(text)
            cuts = sorted(rng.sample(range(1, len(text) + 1), min(3, len(text))))
            content, streamed, _ = _stream(text, cuts)
            self.assertEqual(content, whole[0], f"text={text!r} cuts={cuts}")
            self.assertEqual(
                [(c["name"], c["arguments"]) for c in streamed],
                [(c["function"]["name"], c["function"]["arguments"]) for c in whole[1]],
                f"text={text!r} cuts={cuts}",
            )

    def test_streaming_calls_list_matches_non_streaming(self):
        p = ToolCallStreamParser()
        p.push(XML)
        p.flush()
        whole = parse_tool_calls(XML)[1]
        self.assertEqual(
            [(c["function"]["name"], c["function"]["arguments"]) for c in p.calls],
            [(c["function"]["name"], c["function"]["arguments"]) for c in whole],
        )


class GateTest(unittest.TestCase):
    def test_tools_enable_parsing(self):
        self.assertTrue(wants_tool_parsing([{"type": "function"}], "auto"))

    def test_no_tools_means_no_parsing(self):
        self.assertFalse(wants_tool_parsing(None, None))
        self.assertFalse(wants_tool_parsing([], "auto"))

    def test_tool_choice_none_disables(self):
        self.assertFalse(wants_tool_parsing([{"type": "function"}], "none"))
        self.assertFalse(wants_tool_parsing([{"type": "function"}], "NONE"))

    def test_override_wins(self):
        self.assertTrue(wants_tool_parsing(None, None, True))
        self.assertFalse(wants_tool_parsing([{"type": "function"}], "auto", False))


class NormalizeTest(unittest.TestCase):
    def test_arguments_string_becomes_dict(self):
        msgs = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "terminal", "arguments": '{"command": "ls"}'}}
                ],
            }
        ]
        out = normalize_tool_arguments(msgs)
        self.assertEqual(
            out[0]["tool_calls"][0]["function"]["arguments"], {"command": "ls"}
        )
        # the input is not mutated
        self.assertIsInstance(msgs[0]["tool_calls"][0]["function"]["arguments"], str)

    def test_unparseable_arguments_are_left_alone(self):
        msgs = [{"role": "assistant", "tool_calls": [
            {"type": "function", "function": {"name": "f", "arguments": "not json"}}
        ]}]
        self.assertEqual(
            normalize_tool_arguments(msgs)[0]["tool_calls"][0]["function"]["arguments"],
            "not json",
        )

    def test_empty_arguments_are_left_alone(self):
        msgs = [{"role": "assistant", "tool_calls": [
            {"type": "function", "function": {"name": "f", "arguments": ""}}
        ]}]
        self.assertEqual(
            normalize_tool_arguments(msgs)[0]["tool_calls"][0]["function"]["arguments"], ""
        )

    def test_messages_without_calls_pass_through(self):
        msgs = [{"role": "user", "content": "hi"}]
        self.assertEqual(normalize_tool_arguments(msgs), msgs)


# ---------------------------------------------------------------- route harness
class _Detok:
    def __init__(self, text: str) -> None:
        self.text = text

    def push(self, tid: int) -> str:
        return self.text[tid] if 0 <= tid < len(self.text) else ""

    def flush(self) -> str:
        return ""


class _TextTokenizer:
    vocab_size = 100
    eos_ids = [2]
    generation_defaults = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}

    def __init__(self, text: str, prompt: str = "hi") -> None:
        self.text = text
        self.prompt = prompt

    def render_chat(self, messages, tools=None, add_generation_prompt=True,
                    enable_thinking=True, **kwargs):
        RENDERED.append((messages, tools))
        return self.prompt

    def encode(self, text, add_special_tokens=False):
        return [1, 2, 3]

    def decode(self, ids):
        return "x"

    def new_stream(self):
        return _Detok(self.text)


class _TextEngine:
    """Emits ``text`` one character per token id (id == char index)."""

    ctx = 4096
    vocab = 100
    version = "stub"
    pos = 0
    init_s = 0.0
    active_jobs = 0
    has_sessions = True

    def __init__(self, text: str) -> None:
        self.text = text

    def pool_stats(self):
        return {"committed_bytes": 0, "budget_bytes": 1, "tokens": 0}

    def generate(self, prompt_ids, *, on_end=None, on_token=None, **kwargs):
        res = GenResult()
        res.token_ids = list(range(len(self.text)))
        res.hit_eos = True
        res.step_ms = [1.0] * max(1, len(self.text))
        res.round_tokens = [1] * max(1, len(self.text))
        res.t_first_token = time.perf_counter()
        res.t_end = time.perf_counter()
        for i in range(len(self.text)):
            if on_token is not None:
                on_token(i, i, 0.0)
        if on_end is not None:
            on_end(res)
        fut: Future = Future()
        fut.set_result(res)
        return fut

    def cancel(self):
        pass


TOOLS = [{
    "type": "function",
    "function": {
        "name": "terminal",
        "description": "run a shell command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                       "required": ["command"]},
    },
}]

TYPED_TOOLS = [{
    "type": "function",
    "function": {
        "name": "terminal",
        "description": "run a shell command",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "integer"},
                "background": {"type": "boolean"},
            },
            "required": ["command"],
        },
    },
}]

RENDERED: list[tuple[list, object]] = []


class RouteTest(unittest.TestCase):
    def _run(self, text, body, prompt: str = "hi"):
        RENDERED.clear()

        async def go():
            old = (server.STATE.engine, server.STATE.tokenizer, server.STATE.sem,
                   server.STATE.sessions, server.STATE.active_keys, server.API_KEY,
                   server.STATE.max_queue)
            server.STATE.engine = _TextEngine(text)  # type: ignore[assignment]
            server.STATE.tokenizer = _TextTokenizer(text, prompt)  # type: ignore[assignment]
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

        return asyncio.run(go())

    def _body(self, **kw):
        body = {
            "model": "qwen",
            "messages": [{"role": "user", "content": "run git status --short"}],
            "max_tokens": 512,
            "temperature": 0,
            "tools": TOOLS,
            "enable_thinking": False,
        }
        body.update(kw)
        return body

    def test_non_streaming_tool_call(self):
        r = self._run(XML, self._body())
        self.assertEqual(r.status_code, 200, r.text)
        choice = r.json()["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertIsNone(choice["message"]["content"],
                          "calls-only turn must carry content: null")
        calls = choice["message"]["tool_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "terminal")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"command": "git status --short"})
        self.assertTrue(calls[0]["id"].startswith("call_"))

    def test_non_streaming_content_before_call(self):
        r = self._run("Let me check.\n\n" + XML, self._body())
        msg = r.json()["choices"][0]["message"]
        self.assertEqual(msg["content"], "Let me check.")
        self.assertEqual(len(msg["tool_calls"]), 1)

    def test_non_streaming_without_tools_is_untouched(self):
        r = self._run(XML, self._body(tools=None))
        choice = r.json()["choices"][0]
        self.assertNotIn("tool_calls", choice["message"])
        self.assertEqual(choice["message"]["content"], XML)
        self.assertEqual(choice["finish_reason"], "stop")

    def test_tool_choice_none_is_untouched(self):
        r = self._run(XML, self._body(tool_choice="none"))
        choice = r.json()["choices"][0]
        self.assertNotIn("tool_calls", choice["message"])
        self.assertEqual(choice["message"]["content"], XML)

    def test_override_forces_parsing_without_tools(self):
        r = self._run(XML, self._body(tools=None, soniva={"parse_tool_calls": True}))
        choice = r.json()["choices"][0]
        self.assertEqual(len(choice["message"]["tool_calls"]), 1)
        self.assertEqual(choice["finish_reason"], "tool_calls")

    def test_streaming_tool_call_deltas(self):
        r = self._run(XML, self._body(stream=True))
        self.assertEqual(r.status_code, 200, r.text)
        frames = [
            json.loads(line[len("data: "):])
            for line in r.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        self.assertTrue(r.text.rstrip().endswith("data: [DONE]"))
        content, args, name, index = "", "", None, None
        for frame in frames:
            delta = frame["choices"][0]["delta"]
            content += delta.get("content") or ""
            for tc in delta.get("tool_calls") or []:
                index = tc["index"]
                name = (tc.get("function") or {}).get("name", name)
                args += (tc.get("function") or {}).get("arguments", "")
        self.assertEqual(content, "")
        self.assertEqual(name, "terminal")
        self.assertEqual(index, 0)
        self.assertEqual(json.loads(args), {"command": "git status --short"})
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_streaming_plain_text_is_unchanged(self):
        r = self._run("The answer is 4.", self._body(stream=True))
        frames = [
            json.loads(line[len("data: "):])
            for line in r.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        content = "".join(
            (f["choices"][0]["delta"].get("content") or "")
            for f in frames if f.get("choices")
        )
        self.assertEqual(content, "The answer is 4.")
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "stop")

    # ---------------------------------------------------- think + prose + call
    def test_think_prose_and_call_non_streaming(self):
        text = "I should look at the repo.\n\n" + THINK_CLOSE + "\n\n" + XML
        r = self._run(text, self._body(enable_thinking=True),
                      prompt="...assistant\n\n" + THINK_OPEN)
        choice = r.json()["choices"][0]
        msg = choice["message"]
        self.assertEqual(msg["reasoning_content"].strip(), "I should look at the repo.")
        # nothing but whitespace outside the call -> calls-only turn
        self.assertIsNone(msg["content"])
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(len(msg["tool_calls"]), 1)

    def test_think_prose_and_call_streaming(self):
        text = "I should look at the repo.\n\n" + THINK_CLOSE + "\n\n" + XML
        r = self._run(text, self._body(stream=True, enable_thinking=True),
                      prompt="...assistant\n\n" + THINK_OPEN)
        frames = [
            json.loads(line[len("data: "):])
            for line in r.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        reasoning, content, args = "", "", ""
        for frame in frames:
            delta = frame["choices"][0]["delta"]
            reasoning += delta.get("reasoning_content") or ""
            content += delta.get("content") or ""
            for tc in delta.get("tool_calls") or []:
                args += (tc.get("function") or {}).get("arguments", "")
        self.assertEqual(reasoning.strip(), "I should look at the repo.")
        self.assertNotIn("<tool_call>", content)
        self.assertEqual(json.loads(args), {"command": "git status --short"})
        self.assertEqual(frames[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_prose_before_call_is_content(self):
        r = self._run("Checking the tree.\n\n" + XML, self._body())
        msg = r.json()["choices"][0]["message"]
        self.assertEqual(msg["content"], "Checking the tree.")
        self.assertEqual(len(msg["tool_calls"]), 1)

    # ------------------------------------------------------------ schema types
    def test_schema_coercion_route(self):
        text = (
            "<tool_call>\n<function=terminal>\n"
            "<parameter=command>\nls -la\n</parameter>\n"
            "<parameter=timeout>\n30\n</parameter>\n"
            "<parameter=background>\ntrue\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        r = self._run(text, self._body(tools=TYPED_TOOLS))
        args = json.loads(r.json()["choices"][0]["message"]["tool_calls"][0]
                          ["function"]["arguments"])
        self.assertEqual(args, {"command": "ls -la", "timeout": 30, "background": True})
        self.assertIsInstance(args["timeout"], int)
        self.assertIsInstance(args["background"], bool)

    def test_schema_coercion_streaming_matches(self):
        text = (
            "<tool_call>\n<function=terminal>\n"
            "<parameter=command>\nls -la\n</parameter>\n"
            "<parameter=timeout>\n30\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        r = self._run(text, self._body(tools=TYPED_TOOLS, stream=True))
        frames = [
            json.loads(line[len("data: "):])
            for line in r.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        args = "".join(
            (tc.get("function") or {}).get("arguments", "")
            for f in frames for tc in (f["choices"][0]["delta"].get("tool_calls") or [])
        )
        self.assertEqual(json.loads(args), {"command": "ls -la", "timeout": 30})

    # --------------------------------------------------- multi-turn round trip
    def test_two_turn_tool_round_trip(self):
        body = self._body(messages=[
            {"role": "user", "content": "what changed in the repo?"},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_abc", "type": "function",
                "function": {"name": "terminal",
                             "arguments": '{"command": "git status --short"}'},
            }]},
            {"role": "tool", "tool_call_id": "call_abc",
             "content": " M server.py\n?? toolcall.py"},
            {"role": "user", "content": "summarise that"},
        ])
        r = self._run("Two files changed.\n", body)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["choices"][0]["message"]["content"], "Two files changed.")
        # render_chat saw the tool_calls with arguments parsed back to a mapping
        msgs, tools = RENDERED[-1]
        self.assertEqual(tools, TOOLS)
        assistant = next(m for m in msgs if m["role"] == "assistant")
        self.assertIsInstance(assistant["tool_calls"][0]["function"]["arguments"], dict)
        self.assertEqual(assistant["tool_calls"][0]["function"]["arguments"],
                         {"command": "git status --short"})
        tool_msg = next(m for m in msgs if m["role"] == "tool")
        self.assertEqual(tool_msg["tool_call_id"], "call_abc")
        self.assertIn("toolcall.py", tool_msg["content"])

    def test_round_trip_preserves_content_null(self):
        body = self._body(messages=[
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "terminal", "arguments": '{"command": "ls"}'},
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "a.py"},
        ])
        r = self._run(XML, body)
        self.assertEqual(r.status_code, 200, r.text)
        msgs, _ = RENDERED[-1]
        assistant = next(m for m in msgs if m["role"] == "assistant")
        # content: null is dropped by exclude_none, not turned into "None"
        self.assertNotIn("content", assistant)
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_1")


if __name__ == "__main__":
    unittest.main()
