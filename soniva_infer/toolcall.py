"""Parse Qwen3.8 XML tool calls into OpenAI ``tool_calls`` — Python only.

The chat template (``chat_template.jinja``) instructs the model to answer a tool
request with:

```xml
<tool_call>
<function=terminal>
<parameter=command>
git status --short
</parameter>
</function>
</tool_call>
```

OpenAI clients expect ``message.tool_calls[*].function.arguments`` as a JSON
*string* and ``finish_reason: "tool_calls"``, so the server has to translate the
XML.  This module does that for both response shapes:

* :class:`ToolCallStreamParser` — incremental, for the SSE path.  It emits
  ``("content", text)`` and ``("tool_call", delta)`` events; the deltas are
  OpenAI-shaped (``index``/``id``/``type``/``function.name`` once, then
  ``function.arguments`` fragments).  Concatenating the fragments yields exactly
  the non-streaming ``arguments`` string.  A call's deltas are emitted together
  when ``</function>`` closes it, never before: a call cut off by a length stop
  must not reach a client as a partial ``tool_calls`` entry.
* :func:`parse_tool_calls` — runs the same parser over a whole generation, so the
  two paths agree by construction.

Chunking cannot change the result.  Text outside a tool call is emitted as it
arrives (a trailing whitespace run is held and re-emitted ahead of the next
delta).  Text *inside* a ``<tool_call>`` region is held until a closing marker is
consumed, and a region that never closes is released verbatim at end of stream —
so a char-by-char feed and a single push produce the same content and the same
calls.

Two format details worth knowing:

* The template writes ``<parameter=k>\\n`` + value + ``\\n</parameter>``, so each
  value is ``strip()``-ed.  Inner newlines and indentation survive.
* A call counts as complete at ``</function>``; ``</tool_call>`` is accepted but
  not required (the template says "NO suffix" after the call, so a stream can end
  right after the function block).  A generation cut off mid-call is reported as
  content, not as a half-parsed call.

No engine or library change is involved: this is a pure transform over the
detokenized text the server already has.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Optional

OPEN = "<tool_call>"
CLOSE = "</tool_call>"
FN_OPEN = "<function="
FN_CLOSE = "</function>"
P_OPEN = "<parameter="
P_CLOSE = "</parameter>"

TEXT, CALL, FN, PARAM = "text", "call", "fn", "param"


def _partial_suffix(text: str, markers: tuple[str, ...]) -> int:
    """Length of the longest suffix of ``text`` that is a proper prefix of a marker."""
    best = 0
    for marker in markers:
        for k in range(min(len(marker) - 1, len(text)), 0, -1):
            if text.endswith(marker[:k]):
                best = max(best, k)
                break
    return best


def build_parameter_schemas(tools: Optional[list]) -> dict[str, dict]:
    """Map function name -> ``{parameter: schema}`` from an OpenAI ``tools`` list.

    Accepts the standard ``{"type": "function", "function": {...}}`` shape and a
    flat ``{"name": ..., "parameters": ...}`` one, so a client that sends either
    still gets typed arguments.  Tools without a ``properties`` mapping are
    skipped: their values stay strings.
    """
    out: dict[str, dict] = {}
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function")
        if not isinstance(fn, dict):
            fn = tool
        name = fn.get("name")
        params = fn.get("parameters") or fn.get("input_schema") or {}
        props = params.get("properties") if isinstance(params, dict) else None
        if isinstance(name, str) and isinstance(props, dict):
            out[name] = {
                key: value
                for key, value in props.items()
                if isinstance(value, dict)
            }
    return out


def _declared_type(schema: Optional[dict]) -> Optional[str]:
    """The schema's ``type``, looking through ``anyOf``/``oneOf`` and unions."""
    if not schema:
        return None
    typ = schema.get("type")
    if isinstance(typ, list):
        return typ[0] if typ else None
    if typ is None:
        for key in ("anyOf", "oneOf", "allOf"):
            alts = schema.get(key)
            if isinstance(alts, list):
                for alt in alts:
                    found = _declared_type(alt) if isinstance(alt, dict) else None
                    if found:
                        return found
    return typ if isinstance(typ, str) else None


def coerce_value(value: str, schema: Optional[dict]) -> Any:
    """Coerce a parameter string per its JSON-schema type.

    The XML carries every value as text; a schema that says ``integer`` means the
    model's ``42`` should reach the client as ``42``, not ``"42"``.  Anything
    that does not parse (or a type with no rule) falls back to the raw string, so
    a malformed value never turns a call into an error.
    """
    typ = _declared_type(schema)
    if typ in (None, "string"):
        return value
    if typ == "integer":
        try:
            return int(value.strip())
        except ValueError:
            return value
    if typ == "number":
        try:
            return float(value.strip())
        except ValueError:
            return value
    if typ == "boolean":
        low = value.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
        return value
    if typ == "null":
        return None if value.strip().lower() in ("", "null", "none") else value
    if typ in ("array", "object"):
        try:
            parsed = json.loads(value)
        except ValueError:
            return value
        if typ == "array" and isinstance(parsed, list):
            return parsed
        if typ == "object" and isinstance(parsed, dict):
            return parsed
        return value
    return value


def wants_tool_parsing(
    tools: Optional[list], tool_choice: Any, override: Any = None
) -> bool:
    """Decide whether a request's generation should be parsed as tool calls.

    ``tools`` present and ``tool_choice`` not ``"none"`` is the OpenAI contract.
    ``soniva.parse_tool_calls`` overrides both ways, for clients that carry the
    tool definitions in the prompt instead of the ``tools`` field.
    """
    if override is not None:
        return bool(override)
    if not tools:
        return False
    if isinstance(tool_choice, str) and tool_choice.strip().lower() == "none":
        return False
    return True


def normalize_tool_arguments(messages: list[dict]) -> list[dict]:
    """Parse assistant ``tool_calls[].function.arguments`` JSON strings into dicts.

    The template renders a re-sent assistant turn with
    ``{% for args_name, args_value in tool_call.arguments|items %}``, so an
    ``arguments`` string (the OpenAI wire shape) makes Jinja iterate a ``str``
    and fail.  Converting it back to a mapping keeps the multi-turn round trip
    working: the client echoes our ``tool_calls`` and the template re-renders
    the exact XML prefix the model produced.
    """
    out: list[dict] = []
    for msg in messages:
        calls = msg.get("tool_calls")
        if not calls:
            out.append(msg)
            continue
        msg = dict(msg)
        norm: list[Any] = []
        for call in calls:
            fn = call.get("function") if isinstance(call, dict) else None
            if isinstance(fn, dict):
                args = fn.get("arguments")
                if isinstance(args, str) and args.strip():
                    try:
                        parsed = json.loads(args)
                    except (TypeError, ValueError):
                        parsed = None
                    if isinstance(parsed, dict):
                        fn = dict(fn)
                        fn["arguments"] = parsed
                        call = dict(call)
                        call["function"] = fn
            norm.append(call)
        msg["tool_calls"] = norm
        out.append(msg)
    return out


class ToolCallStreamParser:
    """Incremental ``<tool_call>`` parser.

    ``push(text)`` returns a list of ``(kind, payload)`` events; ``flush()``
    releases what is held back at end of stream and finalises ``calls``.
    """

    def __init__(self, schemas: Optional[dict[str, dict]] = None) -> None:
        self.schemas = schemas or {}
        self.state = TEXT
        self._buf = ""
        self._raw = ""            # consumed text of the open tool_call region
        self._region_open = False
        self._any_call = False    # a call was already emitted in this region
        self._content_started = False
        self._pending_ws = ""
        self._call: Optional[dict] = None
        self._param_key = ""
        self._index = -1
        self.calls: list[dict] = []

    # ------------------------------------------------------------------ public
    def push(self, text: str) -> list[tuple[str, Any]]:
        self._buf += text
        return self._drain(final=False)

    def flush(self) -> list[tuple[str, Any]]:
        return self._drain(final=True)

    # ------------------------------------------------------------------ content
    def _content(self, text: str, events: list[tuple[str, Any]]) -> None:
        """Emit text outside tool calls, trimming the structural whitespace.

        The model writes a newline before and after a call ("NO suffix" after
        it), so whitespace that only pads a boundary is dropped.  Whitespace
        *inside* a line survives: a trailing run is held and re-emitted ahead
        of the next content delta.
        """
        if not text:
            return
        if not self._content_started:
            text = text.lstrip()
            if not text:
                return
            self._content_started = True
        text = self._pending_ws + text
        self._pending_ws = ""
        body = text.rstrip()
        if body:
            events.append(("content", body))
        self._pending_ws = text[len(body):]

    def _drop_ws(self) -> None:
        self._pending_ws = ""

    # -------------------------------------------------------------------- calls
    def _start_call(self, name: str) -> None:
        self._index += 1
        self._any_call = True
        self._call = {
            "id": "call_" + uuid.uuid4().hex[:24],
            "type": "function",
            "function": {"name": name, "arguments": ""},
            "_schema": self.schemas.get(name) or {},
            "_n_args": 0,
            "_frags": [],
        }

    def _add_arg(self, key: str, value: str) -> None:
        call = self._call
        if call is None:
            return
        # Schema-aware: the XML value is text, the client expects the type its
        # tool definition declared.  Unknown/mismatched types stay strings.
        value = coerce_value(value, (call.get("_schema") or {}).get(key))
        frag = (
            (", " if call["_n_args"] else "{")
            + json.dumps(key, ensure_ascii=False)
            + ": "
            + json.dumps(value, ensure_ascii=False)
        )
        call["_n_args"] += 1
        call["_frags"].append(frag)

    def _close_call(self, events: list[tuple[str, Any]]) -> None:
        """Emit the whole call once ``</function>`` closes it.

        Nothing is emitted while the call is still being generated: a call cut
        off by a length stop must not reach the client as a partial
        ``tool_calls`` entry with unparseable arguments.  Truncated regions are
        released as content instead (see ``_release_unterminated``).
        """
        call = self._call
        if call is None:
            return
        frags = list(call["_frags"])
        if not frags:
            frags = ["{}"]
        else:
            frags.append("}")
        events.append(
            (
                "tool_call",
                {
                    "index": self._index,
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["function"]["name"], "arguments": ""},
                },
            )
        )
        for frag in frags:
            events.append(
                ("tool_call", {"index": self._index, "function": {"arguments": frag}})
            )
        arguments = "".join(frags)
        call["function"]["arguments"] = arguments
        self.calls.append(
            {
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["function"]["name"],
                    "arguments": arguments,
                },
            }
        )
        self._call = None

    def _release_unterminated(self, events: list[tuple[str, Any]]) -> None:
        """End of stream inside a tool_call region: emit it verbatim, no call."""
        raw = self._raw + self._buf
        self._buf = ""
        self._raw = ""
        self._region_open = False
        self._any_call = False
        self._call = None
        self.state = TEXT
        self._content(raw, events)
        self._drop_ws()

    # ------------------------------------------------------------------- engine
    def _drain(self, final: bool) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []
        while True:
            if self.state == TEXT:
                i = self._buf.find(OPEN)
                if i >= 0:
                    self._content(self._buf[:i], events)
                    self._drop_ws()
                    self._buf = self._buf[i + len(OPEN):]
                    self._raw = OPEN
                    self._region_open = True
                    self._any_call = False
                    self.state = CALL
                    continue
                if final:
                    self._content(self._buf, events)
                    self._buf = ""
                    self._drop_ws()
                    break
                hold = _partial_suffix(self._buf, (OPEN,))
                self._content(self._buf[: len(self._buf) - hold], events)
                self._buf = self._buf[len(self._buf) - hold:]
                break

            # Inside a tool_call region nothing is emitted until a closing
            # marker is consumed, so the result does not depend on chunking.
            if self.state == CALL:
                i = self._buf.find(FN_OPEN)
                j = self._buf.find(CLOSE)
                if j >= 0 and (i < 0 or j < i):
                    inner = self._buf[:j]
                    self._buf = self._buf[j + len(CLOSE):]
                    self._raw = ""
                    self._region_open = False
                    self._any_call = False
                    self.state = TEXT
                    self._content(inner, events)
                    self._drop_ws()
                    continue
                if i >= 0:
                    k = self._buf.find(">", i)
                    if k < 0:  # wait for the '>' that closes <function=…>
                        break
                    self._raw += self._buf[i:k + 1]
                    name = self._buf[i + len(FN_OPEN):k].strip()
                    self._buf = self._buf[k + 1:]
                    self._start_call(name)
                    self.state = FN
                    continue
                if final:
                    if self._any_call:
                        # The call was already emitted; drop the trailer.
                        self._buf = ""
                        self._raw = ""
                        self._region_open = False
                        self._any_call = False
                        self.state = TEXT
                        self._drop_ws()
                    else:
                        self._release_unterminated(events)
                    break
                break  # no marker yet: hold the buffer

            if self.state == FN:
                i = self._buf.find(P_OPEN)
                j = self._buf.find(FN_CLOSE)
                if j >= 0 and (i < 0 or j < i):
                    self._raw += self._buf[:j + len(FN_CLOSE)]
                    self._buf = self._buf[j + len(FN_CLOSE):]
                    self._close_call(events)
                    self.state = CALL
                    continue
                if i >= 0:
                    k = self._buf.find(">", i)
                    if k < 0:  # wait for the '>' that closes <parameter=…>
                        break
                    self._raw += self._buf[i:k + 1]
                    self._param_key = self._buf[i + len(P_OPEN):k].strip()
                    self._buf = self._buf[k + 1:]
                    self.state = PARAM
                    continue
                if final:
                    self._release_unterminated(events)
                    break
                break

            # PARAM: buffer the whole value, emit it as one arguments fragment.
            j = self._buf.find(P_CLOSE)
            if j >= 0:
                value = self._buf[:j].strip()
                self._raw += self._buf[:j + len(P_CLOSE)]
                self._buf = self._buf[j + len(P_CLOSE):]
                self._add_arg(self._param_key, value)
                self.state = FN
                continue
            if final:
                self._release_unterminated(events)
                break
            break

        return events


def parse_tool_calls(text: str, tools: Optional[list] = None) -> tuple[str, list[dict]]:
    """Non-streaming helper: ``(content, tool_calls)`` for a whole generation.

    ``content`` is the text outside the tool-call blocks, with the structural
    whitespace around a call removed.  ``tool_calls`` is empty when the
    generation carries none, in which case ``content`` is the untouched text.
    ``tools`` is the request's OpenAI ``tools`` array; its parameter schemas
    decide the JSON type of each argument (see :func:`coerce_value`).
    """
    parser = ToolCallStreamParser(build_parameter_schemas(tools))
    events = parser.push(text)
    events += parser.flush()
    content = "".join(payload for kind, payload in events if kind == "content")
    return content, parser.calls
