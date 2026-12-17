"""Sampled speculative-decoding (temp > 0 rejection sampling) tests.

Two layers, neither needs a GPU:

1. Serving-layer unit tests (always run): ``binding._decode`` must handle the
   engine returning 1..4 tokens on a sampled (temperature > 0) round — split the
   round's tokens into per-token callbacks, record ``round_tokens``/``accepted``,
   roll the engine back with ``soniva_step_rewind(kept)`` when the round
   overshoots ``max_tokens`` or an EOS lands mid-round, and pass the request seed
   only on the first round (the library reseeds its xorshift stream once, then
   draws the pending/draft/accept/residual samples from that one stream).

2. C-ABI guard tests (skipped when the shared library is not built): a sampled
   ``soniva_sampling_cfg`` (temperature > 0, top_p/top_k set) passes the ABI
   validation and is refused with E_NOT_READY before init, not E_INVALID_ARG.

    SONIVA_LIB=/path/libsoniva_infer.so python3 -m unittest tests.test_spec_sampled -v
"""
from __future__ import annotations

import ctypes
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from soniva_infer.binding import SonivaEngine, _Job  # noqa: E402

LIB = os.environ.get("SONIVA_LIB", "libsoniva_infer.so")
VOCAB = 248320
E_INVALID_ARG = -2
E_NOT_READY = -1


class SamplingCfg(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("repetition_penalty", ctypes.c_float),
        ("seed", ctypes.c_uint32),
    ]


class _FakeLib:
    """Fake engine: returns the configured token list per soniva_step round."""

    def __init__(self, rounds):
        self.rounds = rounds
        self.i = 0
        self.cfgs = []
        self.rewinds = []

    def soniva_step(self, cfg, out, n_out):
        c = cfg._obj
        self.cfgs.append((c.temperature, c.top_p, c.top_k, c.repetition_penalty, c.seed))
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
        ids=[1, 2, 3],
        max_tokens=16,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        repetition_penalty=1.0,
        seed=42,
        eos_ids=(),
        cancel=None,
        on_token=None,
        on_end=None,
        t_submit=time.perf_counter(),
        session_key="user:u#spec",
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


class SampledRoundBindingTest(unittest.TestCase):
    def test_multi_token_sampled_rounds_and_max_tokens_rewind(self):
        lib = _FakeLib([[11, 12, 13], [21, 22, 23], [31, 32, 33]])
        eng = _bare_engine(lib)
        job = _job(max_tokens=7)
        eng._active = [job]
        seen = []
        job.on_token = lambda tok, idx, t: seen.append((tok, idx))
        _run(eng, job)

        self.assertEqual(job.res.token_ids, [11, 12, 13, 21, 22, 23, 31])
        self.assertEqual(job.res.round_tokens, [3, 3, 3])
        self.assertEqual(job.res.accepted, [2, 2, 2])
        self.assertEqual(lib.rewinds, [1], "overshooting round rolled back to kept=1")
        self.assertEqual([t for t, _ in seen], job.res.token_ids)
        self.assertEqual([i for _, i in seen], list(range(7)))
        self.assertEqual(job.res.rc, 0)

    def test_eos_inside_sampled_round_rewinds_to_kept(self):
        lib = _FakeLib([[5, 0, 7, 8]])
        eng = _bare_engine(lib)
        job = _job(max_tokens=10, eos_ids=(0,))
        eng._active = [job]
        _run(eng, job)

        self.assertEqual(job.res.token_ids, [5, 0])
        self.assertTrue(job.res.hit_eos)
        self.assertEqual(lib.rewinds, [2], "rewind keeps the EOS token and drops the rest")
        self.assertEqual(job.res.round_tokens, [4])
        self.assertEqual(job.res.accepted, [3])

    def test_sampled_cfg_seed_only_on_first_round(self):
        lib = _FakeLib([[1, 2], [3, 4], [5, 6]])
        eng = _bare_engine(lib)
        job = _job(max_tokens=5, seed=42, temperature=0.6, top_p=0.95, top_k=20)
        eng._active = [job]
        _run(eng, job)

        self.assertEqual(len(lib.cfgs), 3)
        c0 = lib.cfgs[0]
        self.assertAlmostEqual(c0[0], 0.6, places=5)
        self.assertAlmostEqual(c0[1], 0.95, places=5)
        self.assertEqual((c0[2], c0[3], c0[4]), (20, 1.0, 42))
        for c in lib.cfgs[1:]:
            self.assertAlmostEqual(c[0], 0.6, places=5)
            self.assertAlmostEqual(c[1], 0.95, places=5)
            self.assertEqual((c[2], c[3], c[4]), (20, 1.0, 0))
        self.assertEqual(lib.rewinds, [1])

    def test_single_token_sampled_round_no_rewind(self):
        lib = _FakeLib([[9], [8]])
        eng = _bare_engine(lib)
        job = _job(max_tokens=2)
        eng._active = [job]
        _run(eng, job)

        self.assertEqual(job.res.token_ids, [9, 8])
        self.assertEqual(job.res.round_tokens, [1, 1])
        self.assertEqual(job.res.accepted, [0, 0])
        self.assertEqual(lib.rewinds, [])


@unittest.skipUnless(os.path.exists(LIB), "libsoniva_infer.so not built")
class SampledAbiGuardTest(unittest.TestCase):
    """Sampled cfgs pass the C-ABI validation and fail only on engine readiness."""

    @classmethod
    def setUpClass(cls):
        cls.lib = ctypes.CDLL(LIB)
        cls.lib.soniva_step.argtypes = [
            ctypes.POINTER(SamplingCfg),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int),
        ]
        cls.lib.soniva_step.restype = ctypes.c_int

    def _step(self, **kw):
        base = dict(temperature=0.6, top_p=0.95, top_k=20,
                    repetition_penalty=1.0, seed=7)
        base.update(kw)
        cfg = SamplingCfg(**base)
        out = (ctypes.c_int32 * 4)()
        n = ctypes.c_int(0)
        return self.lib.soniva_step(ctypes.byref(cfg), out, ctypes.byref(n))

    def test_valid_sampled_cfg_before_init_is_not_ready(self):
        self.assertEqual(self._step(), E_NOT_READY)
        self.assertEqual(self._step(top_p=1.0, top_k=0), E_NOT_READY)
        self.assertEqual(self._step(temperature=1.0, top_p=0.9, top_k=40,
                                    repetition_penalty=1.15), E_NOT_READY)

    def test_invalid_sampled_cfg_rejected_before_readiness(self):
        self.assertEqual(self._step(temperature=-0.1), E_INVALID_ARG)
        self.assertEqual(self._step(top_p=1.5), E_INVALID_ARG)
        self.assertEqual(self._step(top_k=-3), E_INVALID_ARG)
        self.assertEqual(self._step(repetition_penalty=0.0), E_INVALID_ARG)


if __name__ == "__main__":
    unittest.main()
