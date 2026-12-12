"""Tokenizer, chat template and incremental UTF-8 streaming detokenization.

The checkpoint ships a Qwen-style byte-level BPE (``tokenizer.json``), a
``chat_template.jinja`` with ``{% generation %}`` markers and special tokens
``<|endoftext|>`` (248044) / ``<|im_start|>`` (248045) / ``<|im_end|>`` (248046).

Streaming detokenization does **not** call ``tokenizer.decode`` per chunk:
that function replaces a split multi-byte character with U+FFFD and cannot be
reversed.  Instead we map each token id back to its raw bytes through the
GPT-2 byte-level alphabet, append to a byte buffer, and emit only the longest
prefix that is valid UTF-8.  An incomplete tail (up to 3 bytes) is held until
the next token completes it, so Chinese/emoji never break mid-stream.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Iterable, Optional, Sequence

from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer as _HFTokenizer


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-level alphabet (identical to ``tokenizers`` ByteLevel)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_UNICODE_TO_BYTE = {ch: b for b, ch in _bytes_to_unicode().items()}


def _token_bytes(token: str) -> bytes:
    """Map a byte-level BPE token string back to its raw byte sequence."""
    out = bytearray()
    for ch in token:
        b = _UNICODE_TO_BYTE.get(ch)
        if b is None:  # not a byte-level char: literal text (added tokens)
            out.extend(ch.encode("utf-8"))
        else:
            out.append(b)
    return bytes(out)


def _split_complete_utf8(buf: bytes) -> tuple[str, bytes]:
    """Longest valid UTF-8 prefix of ``buf`` plus the held-back tail."""
    for cut in range(0, 4):
        head = buf[: len(buf) - cut] if cut else buf
        try:
            return head.decode("utf-8"), buf[len(head):]
        except UnicodeDecodeError:
            continue
    # Not an incomplete sequence but genuinely invalid bytes: never happens for
    # a well-formed BPE stream, but do not stall the stream over it.
    return buf.decode("utf-8", errors="replace"), b""


class StreamDetokenizer:
    """Incremental detokenizer: push token ids, get safe UTF-8 text out."""

    def __init__(self, id_to_bytes: dict[int, bytes], special_ids: Iterable[int]):
        self._id2b = id_to_bytes
        self._special = set(special_ids)
        self._buf = b""
        self._raw: list[int] = []

    def push(self, token_id: int) -> str:
        self._raw.append(token_id)
        if token_id in self._special:
            return ""
        self._buf += self._id2b.get(token_id, b"")
        text, self._buf = _split_complete_utf8(self._buf)
        return text

    def flush(self) -> str:
        """Emit whatever is left (call at end of stream)."""
        if not self._buf:
            return ""
        text, self._buf = _split_complete_utf8(self._buf)
        if not text and self._buf:
            text = self._buf.decode("utf-8", errors="replace")
            self._buf = b""
        return text

    @property
    def token_ids(self) -> list[int]:
        return list(self._raw)


class _GenerationTag(Extension):
    """``{% generation %}`` is a transformers extension; render it verbatim."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(
            lineno
        )

    def _render(self, caller):
        return caller()


class _ChatTemplateEnvironment(ImmutableSandboxedEnvironment):
    """Sandboxed Jinja environment for model-supplied chat templates.

    A ``chat_template.jinja`` is code shipped inside a checkpoint, so it must not
    be able to reach the interpreter: ``ImmutableSandboxedEnvironment`` blocks
    dunder attribute access (``__class__``, ``__globals__``, …) and in-place
    mutation of lists/dicts.  The single deliberate exemption is the
    ``{% generation %}`` extension's own render helper, which Jinja calls as a
    method on the extension object.
    """

    def is_safe_attribute(self, obj, attr, value):
        if isinstance(obj, _GenerationTag) and attr == "_render":
            return True
        return super().is_safe_attribute(obj, attr, value)


def _raise_exception(message: str):
    raise ValueError(message)


class ChatTemplate:
    """Jinja chat template loaded from the model directory."""

    def __init__(self, model_dir: str):
        path = os.path.join(model_dir, "chat_template.jinja")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                source = f.read()
        else:
            with open(os.path.join(model_dir, "tokenizer_config.json")) as f:
                source = json.load(f)["chat_template"]
        env = _ChatTemplateEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=[_GenerationTag],
        )
        env.globals["raise_exception"] = _raise_exception
        self._tmpl = env.from_string(source)

    def render(
        self,
        messages: Sequence[dict],
        tools: Optional[Sequence[dict]] = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        **kwargs,
    ) -> str:
        return self._tmpl.render(
            messages=list(messages),
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            **kwargs,
        )


class SonivaTokenizer:
    """Encode/decode + chat template + streaming detokenizer factory."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._tok = _HFTokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))

        with open(os.path.join(model_dir, "vocab.json"), encoding="utf-8") as f:
            vocab: dict[str, int] = json.load(f)
        self._id2b: dict[int, bytes] = {
            idx: _token_bytes(tok) for tok, idx in vocab.items()
        }

        with open(os.path.join(model_dir, "tokenizer_config.json"), encoding="utf-8") as f:
            tok_cfg = json.load(f)
        added = tok_cfg.get("added_tokens_decoder", {})
        self._special_ids: set[int] = set()
        for key, val in added.items():
            tid = int(key)
            if val.get("special"):
                self._special_ids.add(tid)
            else:
                self._id2b[tid] = val["content"].encode("utf-8")

        gen_path = os.path.join(model_dir, "generation_config.json")
        gen_cfg: dict = {}
        if os.path.exists(gen_path):
            with open(gen_path, encoding="utf-8") as f:
                gen_cfg = json.load(f)
        eos = gen_cfg.get("eos_token_id", 248046)
        self.eos_ids: list[int] = list(eos) if isinstance(eos, (list, tuple)) else [eos]
        self.generation_defaults = {
            "temperature": gen_cfg.get("temperature", 1.0),
            "top_p": gen_cfg.get("top_p", 0.95),
            "top_k": gen_cfg.get("top_k", 20),
            "repetition_penalty": 1.0,
        }
        self.vocab_size = len(vocab) + len(added)
        self.template = ChatTemplate(model_dir)

    # ---------------------------------------------------------------- text
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def render_chat(
        self,
        messages: Sequence[dict],
        tools: Optional[Sequence[dict]] = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        **kwargs,
    ) -> str:
        return self.template.render(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            **kwargs,
        )

    def new_stream(self) -> StreamDetokenizer:
        return StreamDetokenizer(self._id2b, self._special_ids)

    @property
    def special_ids(self) -> set[int]:
        return set(self._special_ids)
