"""Tests for the ``<think>…</think>`` splitter (no GPU, no checkpoint).

    python3 -m unittest tests.test_reasoning -v
"""

from __future__ import annotations

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from soniva_infer.reasoning import (  # noqa: E402
    CLOSE,
    ThinkSplitter,
    prompt_opens_think,
    split_text,
)


def _stream(text: str, cuts: list[int], start_in_think: bool = False) -> tuple[str, str]:
    """Feed ``text`` in the pieces delimited by ``cuts``."""
    sp = ThinkSplitter(start_in_think=start_in_think)
    r: list[str] = []
    c: list[str] = []
    prev = 0
    for cut in cuts:
        dr, dc = sp.push(text[prev:cut])
        r.append(dr)
        c.append(dc)
        prev = cut
    dr, dc = sp.push(text[prev:])
    r.append(dr)
    c.append(dc)
    fr, fc = sp.flush()
    return "".join(r) + fr, "".join(c) + fc


class SplitTest(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(split_text("hello world"), ("", "hello world"))

    def test_block(self):
        r, c = split_text("<think>why\nmore</think>answer")
        self.assertEqual(r, "why\nmore")
        self.assertEqual(c, "answer")

    def test_leading_content_then_block(self):
        r, c = split_text("pre<think>x</think>post")
        self.assertEqual(r, "x")
        self.assertEqual(c, "prepost")

    def test_unterminated(self):
        r, c = split_text("<think>still thinking")
        self.assertEqual(r, "still thinking")
        self.assertEqual(c, "")

    def test_empty_block(self):
        self.assertEqual(split_text("<think></think>ok"), ("", "ok"))

    def test_marker_after_content_is_literal(self):
        # Only the first block counts; a later marker is plain content.
        r, c = split_text("<think>a</think>body<think>tail</think>")
        self.assertEqual(r, "a")
        self.assertEqual(c, "body<think>tail</think>")

    def test_char_by_char_equals_whole(self):
        text = "<think>step 1\nstep 2</think>The answer is 42."
        whole = split_text(text)
        piecemeal = _stream(text, list(range(1, len(text))))
        self.assertEqual(whole, piecemeal)

    def test_marker_split_across_deltas(self):
        text = "<think>hi</think>done"
        for cut in range(1, len(text)):
            self.assertEqual(_stream(text, [cut]), split_text(text), f"cut={cut}")

    def test_empty_pushes(self):
        sp = ThinkSplitter()
        self.assertEqual(sp.push(""), ("", ""))
        self.assertEqual(sp.push(""), ("", ""))
        self.assertEqual(sp.flush(), ("", ""))

    def test_fuzz(self):
        rng = random.Random(1234)
        alphabet = ["a", "b", " ", "\n", "<", ">", "/", "think", "</think>", "<think>"]
        for _ in range(300):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 40)))
            cuts = sorted(rng.sample(range(1, len(text) + 1), min(3, len(text))))
            self.assertEqual(
                _stream(text, cuts), split_text(text), f"text={text!r} cuts={cuts}"
            )

    def test_no_text_lost(self):
        """Every character ends up in exactly one of the two streams."""
        text = "<think>abc</think>def"
        r, c = split_text(text)
        self.assertEqual(len(r) + len(c), len("abcdef"))


class StartInThinkTest(unittest.TestCase):
    """The template opens ``<think>`` in the prompt; the stream only closes it."""

    def test_prompt_opens_think(self):
        self.assertTrue(
            prompt_opens_think("<|im_start|>assistant\n\n\n<think>\n")
        )
        self.assertFalse(
            prompt_opens_think("<|im_start|>assistant\n\n\n<think>\n\n</think>\n\n")
        )
        self.assertFalse(prompt_opens_think("plain prompt"))

    def test_close_only_stream(self):
        # What the model actually emits with thinking on: thinking text, the
        # closing marker, then the answer. The opening marker was in the prompt.
        text = "\n\nwhy\nmore\n\n\n" + CLOSE + "4"
        self.assertEqual(split_text(text, start_in_think=True), ("why\nmore\n\n\n", "4"))

    def test_streamed_across_closing_marker(self):
        text = "\n\nwhy\nmore\n\n\n" + CLOSE + "4"
        start = len(text) - len(CLOSE) - 1
        cuts = [3, 8, start + 2, start + 5]  # split inside the marker
        streamed = _stream(text, cuts, start_in_think=True)
        self.assertEqual(streamed, split_text(text, start_in_think=True))
        self.assertEqual(streamed, ("why\nmore\n\n\n", "4"))

    def test_empty_think_block(self):
        text = "\n\n\n\n" + CLOSE + "4"
        self.assertEqual(split_text(text, start_in_think=True), ("", "4"))

    def test_unterminated_thinking(self):
        r, c = split_text("\n\nstill thinking", start_in_think=True)
        self.assertEqual(r, "still thinking")
        self.assertEqual(c, "")

    def test_char_by_char_preserves_inner_whitespace(self):
        text = "\n\nstep 1\nstep 2\n\n\n" + CLOSE + "done"
        whole = split_text(text, start_in_think=True)
        self.assertEqual(
            _stream(text, list(range(1, len(text))), start_in_think=True), whole
        )
        self.assertEqual(whole, ("step 1\nstep 2\n\n\n", "done"))

    def test_default_behaviour_unchanged(self):
        self.assertEqual(split_text("<think>a</think>b"), ("a", "b"))


if __name__ == "__main__":
    unittest.main()
