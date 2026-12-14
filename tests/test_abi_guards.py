"""C-ABI argument-guard tests for libsoniva_infer.so.

These exercise the validation paths that run *before* any HIP call, so they need
the built library but no GPU and no checkpoint:

    SONIVA_LIB=/opt/soniva/lib/libsoniva_infer.so \
        python3 -m unittest tests.test_abi_guards -v

Run them inside the image (``docker run --rm --entrypoint python3 ...``).
"""

from __future__ import annotations

import ctypes
import os
import unittest

LIB = os.environ.get("SONIVA_LIB", "libsoniva_infer.so")
VOCAB = 248320

OK = 0
E_NOT_READY = -1
E_INVALID_ARG = -2
E_CTX_OVERFLOW = -3
E_NO_PREFILL = -4
E_CANCELLED = -6
E_NO_SESSION = -7
E_TOO_MANY_SESSIONS = -8
E_NOT_BOUND = -9


class SamplingCfg(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("repetition_penalty", ctypes.c_float),
        ("seed", ctypes.c_uint32),
    ]


def _cfg(**kw) -> SamplingCfg:
    base = dict(temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.0, seed=0)
    base.update(kw)
    return SamplingCfg(**base)


def _ids(*vals) -> ctypes.Array:
    return (ctypes.c_int32 * len(vals))(*vals)


class AbiGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = ctypes.CDLL(LIB)
        cls.lib.soniva_init.argtypes = [ctypes.c_char_p, ctypes.c_int]
        cls.lib.soniva_init.restype = ctypes.c_int
        cls.lib.soniva_prefill.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        cls.lib.soniva_prefill.restype = ctypes.c_int
        cls.lib.soniva_step.argtypes = [
            ctypes.POINTER(SamplingCfg),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int),
        ]
        cls.lib.soniva_step.restype = ctypes.c_int
        cls.lib.soniva_vocab.argtypes = []
        cls.lib.soniva_vocab.restype = ctypes.c_int
        cls.lib.soniva_ctx.argtypes = []
        cls.lib.soniva_ctx.restype = ctypes.c_int

    # ------------------------------------------------------------- prefill
    def test_prefill_null_ids(self):
        self.assertEqual(self.lib.soniva_prefill(None, 4), E_INVALID_ARG)

    def test_prefill_non_positive_length(self):
        for n in (0, -1, -1000):
            self.assertEqual(self.lib.soniva_prefill(_ids(1, 2), n), E_INVALID_ARG)

    def test_prefill_over_hard_ctx_ceiling(self):
        # 262145 is above the library's hard ctx ceiling, rejected before init.
        arr = (ctypes.c_int32 * 1)(1)
        self.assertEqual(self.lib.soniva_prefill(arr, 262145), E_INVALID_ARG)

    def test_prefill_negative_token_id(self):
        self.assertEqual(self.lib.soniva_prefill(_ids(0, -1, 5), 3), E_INVALID_ARG)

    def test_prefill_token_id_at_vocab(self):
        self.assertEqual(self.lib.soniva_prefill(_ids(VOCAB), 1), E_INVALID_ARG)
        self.assertEqual(self.lib.soniva_prefill(_ids(VOCAB + 7), 1), E_INVALID_ARG)

    def test_prefill_valid_args_before_init(self):
        # Argument checks pass; the engine is simply not ready.
        self.assertEqual(self.lib.soniva_prefill(_ids(0, 1, 2), 3), E_NOT_READY)

    # ---------------------------------------------------------------- step
    def test_step_null_cfg(self):
        out = (ctypes.c_int32 * 4)(7, 7, 7, 7)
        n = ctypes.c_int(0)
        self.assertEqual(
            self.lib.soniva_step(None, out, ctypes.byref(n)), E_INVALID_ARG
        )

    def test_step_null_outputs(self):
        cfg = _cfg()
        n = ctypes.c_int(0)
        self.assertEqual(
            self.lib.soniva_step(ctypes.byref(cfg), None, ctypes.byref(n)),
            E_INVALID_ARG,
        )
        out = (ctypes.c_int32 * 4)()
        self.assertEqual(self.lib.soniva_step(ctypes.byref(cfg), out, None), E_INVALID_ARG)

    def test_step_non_finite_temperature(self):
        for t in (float("nan"), float("inf"), -0.5):
            self.assertEqual(self._step_cfg(_cfg(temperature=t)), E_INVALID_ARG)

    def test_step_bad_top_p(self):
        for p in (-0.1, 1.5, float("nan")):
            self.assertEqual(self._step_cfg(_cfg(top_p=p)), E_INVALID_ARG)

    def test_step_bad_top_k(self):
        self.assertEqual(self._step_cfg(_cfg(top_k=-1)), E_INVALID_ARG)

    def test_step_bad_repetition_penalty(self):
        for rp in (0.0, -1.0, float("inf")):
            self.assertEqual(self._step_cfg(_cfg(repetition_penalty=rp)), E_INVALID_ARG)

    def test_step_valid_cfg_before_init(self):
        self.assertEqual(self._step_cfg(_cfg(temperature=0.0)), E_NOT_READY)

    def test_step_error_does_not_write_outputs(self):
        out = (ctypes.c_int32 * 4)(7, 7, 7, 7)
        n = ctypes.c_int(99)
        cfg = _cfg(temperature=float("nan"))
        self.assertEqual(
            self.lib.soniva_step(ctypes.byref(cfg), out, ctypes.byref(n)), E_INVALID_ARG
        )
        self.assertEqual(list(out), [7, 7, 7, 7])
        self.assertEqual(n.value, 99)

    def _step_cfg(self, cfg: SamplingCfg) -> int:
        out = (ctypes.c_int32 * 4)()
        n = ctypes.c_int(0)
        return self.lib.soniva_step(ctypes.byref(cfg), out, ctypes.byref(n))

    # ------------------------------------------------------------ metadata
    def test_vocab_exported(self):
        self.assertEqual(self.lib.soniva_vocab(), VOCAB)

    def test_ctx_is_zero_before_init(self):
        self.assertEqual(self.lib.soniva_ctx(), 0)

    def test_init_null_or_empty_model_dir(self):
        self.assertEqual(self.lib.soniva_init(None, 65536), E_INVALID_ARG)
        self.assertEqual(self.lib.soniva_init(b"", 65536), E_INVALID_ARG)

    # ------------------------------------------------------ v0.2 sessions
    def _bind_session(self):
        lib = self.lib
        lib.soniva_session_create.argtypes = [ctypes.c_char_p]
        lib.soniva_session_create.restype = ctypes.c_int64
        lib.soniva_session_bind.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_int)]
        lib.soniva_session_bind.restype = ctypes.c_int
        lib.soniva_session_stats.argtypes = [
            ctypes.c_int64, ctypes.POINTER(ctypes.c_int64)
        ]
        lib.soniva_session_stats.restype = ctypes.c_int
        lib.soniva_session_destroy.argtypes = [ctypes.c_int64]
        lib.soniva_session_destroy.restype = ctypes.c_int
        lib.soniva_session_lru.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.c_int]
        lib.soniva_session_lru.restype = ctypes.c_int
        lib.soniva_prefill_delta.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.soniva_prefill_delta.restype = ctypes.c_int
        lib.soniva_cancel.argtypes = []
        lib.soniva_cancel.restype = ctypes.c_int
        lib.soniva_version.argtypes = []
        lib.soniva_version.restype = ctypes.c_char_p

    def test_session_create_null_key(self):
        self._bind_session()
        self.assertEqual(self.lib.soniva_session_create(None), E_INVALID_ARG)
        self.assertEqual(self.lib.soniva_session_create(b""), E_INVALID_ARG)

    def test_session_create_before_init(self):
        self._bind_session()
        self.assertEqual(self.lib.soniva_session_create(b"u1"), E_NOT_READY)

    def test_session_bad_handles(self):
        self._bind_session()
        sw = ctypes.c_int(0)
        for h in (-1, 64, 9999):
            self.assertEqual(self.lib.soniva_session_bind(h, ctypes.byref(sw)), E_NO_SESSION)
            self.assertEqual(self.lib.soniva_session_destroy(h), E_NO_SESSION)
            out = (ctypes.c_int64 * 8)()
            self.assertEqual(self.lib.soniva_session_stats(h, out), E_NO_SESSION)

    def test_session_bind_null_out(self):
        self._bind_session()
        self.assertEqual(self.lib.soniva_session_bind(0, None), E_INVALID_ARG)

    def test_session_stats_null_out(self):
        self._bind_session()
        self.assertEqual(self.lib.soniva_session_stats(0, None), E_INVALID_ARG)

    def test_session_lru_null_out(self):
        self._bind_session()
        self.assertEqual(self.lib.soniva_session_lru(None, 8), E_INVALID_ARG)

    def test_prefill_delta_guards(self):
        self._bind_session()
        r = ctypes.c_int(0)
        p = ctypes.c_int(0)
        self.assertEqual(
            self.lib.soniva_prefill_delta(None, 4, ctypes.byref(r), ctypes.byref(p)),
            E_INVALID_ARG,
        )
        self.assertEqual(
            self.lib.soniva_prefill_delta(_ids(1, 2), 0, ctypes.byref(r), ctypes.byref(p)),
            E_INVALID_ARG,
        )
        self.assertEqual(
            self.lib.soniva_prefill_delta(_ids(1, 2), 2, None, ctypes.byref(p)),
            E_INVALID_ARG,
        )
        self.assertEqual(
            self.lib.soniva_prefill_delta(_ids(1, VOCAB), 2, ctypes.byref(r), ctypes.byref(p)),
            E_INVALID_ARG,
        )
        # valid args, engine not initialised
        self.assertEqual(
            self.lib.soniva_prefill_delta(_ids(1, 2), 2, ctypes.byref(r), ctypes.byref(p)),
            E_NOT_READY,
        )

    def test_cancel_is_callable_before_init(self):
        self._bind_session()
        self.assertEqual(self.lib.soniva_cancel(), OK)

    def test_step_rewind_guards(self):
        self._bind_session()
        self.lib.soniva_step_rewind.argtypes = [ctypes.c_int]
        self.lib.soniva_step_rewind.restype = ctypes.c_int
        for k in (0, -1, -1000):
            self.assertEqual(self.lib.soniva_step_rewind(k), E_INVALID_ARG)
        # valid argument, engine not initialised
        self.assertEqual(self.lib.soniva_step_rewind(1), E_NOT_READY)

    def test_version_reports_sessions(self):
        self._bind_session()
        v = self.lib.soniva_version().decode()
        self.assertIn("0.2", v)
        self.assertIn("sessions", v)


if __name__ == "__main__":
    unittest.main()
