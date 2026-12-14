"""Split a generated stream into ``reasoning_content`` and ``content``.

Qwen3.8-Flash-Next emits its thinking inline: the model itself writes
``<think>…</think>`` and the chat template's generation prompt ends at
``<|im_start|>assistant\\n\\n\\n`` (see ``tokenizer.py``).  A client that only
receives ``content`` therefore has to re-send the whole reply — including the
``<think>`` block — as the next turn's ``content``, and the template then
re-renders that turn as ``<|im_start|>assistant\\n\\n\\n{content}``, which
diverges from the generated prefix at the ``<think>`` marker and loses the
session's prefix cache (measured on the 2026-12-11 multi-session run).

Splitting the block out into an OpenAI-style ``reasoning_content`` field makes
the re-render reproduce the generated prefix exactly, so the prefix cache
survives follow-up turns with thinking on.

The splitter is incremental because the markers can straddle token boundaries
(``<th`` + ``ink>``): a trailing partial marker is held until the next delta
completes it.
"""

from __future__ import annotations

OPEN = "<think>"
CLOSE = "</think>"

# Longest marker, used to bound how much text can be held back.
_MAX_MARKER = max(len(OPEN), len(CLOSE))

PRE, THINK, CONTENT = "pre", "think", "content"


def _partial_suffix(text: str) -> int:
    """Length of the longest suffix of ``text`` that is a proper prefix of a marker."""
    best = 0
    for marker in (OPEN, CLOSE):
        for k in range(min(len(marker) - 1, len(text)), 0, -1):
            if text.endswith(marker[:k]):
                best = max(best, k)
                break
    return best


class ThinkSplitter:
    """Incremental ``<think>…</think>`` splitter.

    ``push(text)`` returns ``(reasoning_delta, content_delta)``; ``flush()``
    releases anything still held back.  Text outside the block is content, text
    inside is reasoning, and the markers themselves are never emitted.

    ``start_in_think=True`` covers the shape this checkpoint actually produces:
    the chat template's generation prompt already ends with ``<think>\\n`` (see
    ``tokenizer.py``), so the generated stream carries only the closing
    ``</think>``.  Without the flag the splitter sits in ``PRE``, never sees an
    opening marker, and leaks the whole thinking block into ``content``.
    """

    def __init__(self, start_in_think: bool = False) -> None:
        self.state = THINK if start_in_think else PRE
        self._held = ""
        self._reasoning_started = False

    def push(self, text: str) -> tuple[str, str]:
        if not text and not self._held:
            return "", ""
        buf = self._held + text
        self._held = ""
        reasoning: list[str] = []
        content: list[str] = []

        def emit() -> tuple[str, str]:
            r = "".join(reasoning)
            if r and not self._reasoning_started:
                # The template already wrote ``<think>\n``; drop only the
                # *leading* newlines so the first reasoning delta starts on
                # text. Whitespace inside the block must survive untouched.
                r = r.lstrip()
                self._reasoning_started = bool(r)
            return r, "".join(content)

        while buf:
            if self.state == PRE:
                i = buf.find(OPEN)
                if i < 0:
                    hold = _partial_suffix(buf)
                    if hold:
                        self._held = buf[-hold:]
                        buf = buf[:-hold]
                    if buf:
                        content.append(buf)
                    return emit()
                if i:
                    content.append(buf[:i])
                buf = buf[i + len(OPEN):]
                self.state = THINK
            elif self.state == THINK:
                i = buf.find(CLOSE)
                if i < 0:
                    hold = _partial_suffix(buf)
                    if hold:
                        self._held = buf[-hold:]
                        buf = buf[:-hold]
                    if buf:
                        reasoning.append(buf)
                    return emit()
                if i:
                    reasoning.append(buf[:i])
                buf = buf[i + len(CLOSE):]
                self.state = CONTENT
            else:  # CONTENT: no further markers are meaningful
                content.append(buf)
                buf = ""
        return emit()

    def flush(self) -> tuple[str, str]:
        """Release held text at end of stream into the current state's bucket."""
        held, self._held = self._held, ""
        if not held:
            return "", ""
        if self.state == THINK:
            return held, ""
        return "", held

    @property
    def saw_reasoning(self) -> bool:
        return self.state != PRE


def prompt_opens_think(prompt: str) -> bool:
    """True when the rendered prompt already opened the thinking block.

    The Qwen3.8 chat template ends the generation prompt with ``<think>\\n``
    when thinking is enabled, so the model's own stream starts *inside* the
    block and only ever emits ``</think>``.
    """
    return prompt.rstrip().endswith(OPEN)


def split_text(text: str, start_in_think: bool = False) -> tuple[str, str]:
    """Non-streaming helper: ``(reasoning, content)`` for a complete generation."""
    sp = ThinkSplitter(start_in_think=start_in_think)
    r, c = sp.push(text)
    fr, fc = sp.flush()
    return r + fr, c + fc
