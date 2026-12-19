"""Backlog #3 — fused causal prefill attention: structural + ABI tests.

No GPU or checkpoint needed for the source-contract tests; the ABI-surface test
uses the built library when ``SONIVA_LIB`` is set.

    python3 -m unittest tests.test_flash_prefill -v

1. ``snv_attn_flash_c`` exists in ``engine/snv_kernels_part2.inc``: a tiled
   causal prefill attention kernel with online softmax (running m/l/alpha in
   f32, bf16 P tile, WMMA QK^T and PV fragments, per-element causal mask);
2. the chunk layer dispatches it by default and ``SONIVA_FLASH_PREFILL=0``
   restores the legacy scores/softmax/pv path (escape hatch);
3. on the fused path the library allocates no S/P score buffer at all
   (``cb[d].S``/``P`` stay null, ``score_ensure``/``score_release`` are no-ops,
   the S/P stride guard is skipped);
4. ``snv_dryrun.hip`` covers the new kernel symbol (the guarded-build spec gate
   in ``verify_bins.py`` fails on any uncovered ``_ZN3snv`` symbol);
5. ``server.py`` mirrors the flag: the transient S/P bound is zero on the
   fused path and the legacy 9216 B/token/rank geometry is kept for =0;
6. the C ABI surface is unchanged (29 ``soniva_*`` exports).
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENGINE = os.path.join(ROOT, "engine")
sys.path.insert(0, ROOT)

FLASH_SYM = "_ZN3snv16snv_attn_flash_cEPK14__hip_bfloat16S2_S2_PS0_iii"


def _read(name: str) -> str:
    with open(os.path.join(ENGINE, name), encoding="utf-8") as f:
        return f.read()


class FlashPrefillSourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isdir(ENGINE):
            raise unittest.SkipTest("engine/ sources not present in this tree")
        cls.part2 = _read("snv_kernels_part2.inc")
        cls.body = _read("snv_body.inc")
        cls.prelude = _read("snv_prelude.inc")
        cls.dryrun = _read("snv_dryrun.hip")

    def test_flash_kernel_defined_with_online_softmax(self):
        src = self.part2
        self.assertIn("snv_attn_flash_c", src)
        self.assertIn("__launch_bounds__(128) snv_attn_flash_c", src)
        # tiled: 16-row tile, 64-position K/V tile, padded LDS strides
        self.assertIn("constexpr int FBR  = 16;", src)
        self.assertIn("constexpr int FBC  = 64;", src)
        self.assertIn("constexpr int FLDQ = HD + 8;", src)
        self.assertIn("constexpr int FLDP = FBC + 8;", src)
        # online softmax state: running max m, sum l, rescale alpha in f32
        self.assertIn("sM[", src)
        self.assertIn("sL[", src)
        self.assertIn("exp2f(m_old - m_new)", src)
        self.assertIn("sL[sr] * alpha + psum", src)
        # WMMA fragments for QK^T (row x col-major) and PV (row x row)
        self.assertIn("FragBc", src)
        self.assertIn("FragBr", src)
        self.assertIn("rw::mma_sync(sf, a, bc, sf)", src)
        # per-element causal mask with the chunked-prefill offset (base + row)
        self.assertIn("const int maxpos = base + row0 + sr;", src)
        self.assertIn("pos0 + col <= maxpos", src)
        # boundary staging so no global read exceeds kvlen
        self.assertIn("kvlen - start", src)
        self.assertIn("kvlen - qstart", src)
        # bf16 P tile + sigmoid gate from the q head's second HD half
        self.assertIn("__float2bfloat16(p[j])", src)
        self.assertIn("1.f / (1.f + expf(-gate))", src)

    def test_chunk_layer_dispatches_flash_by_default(self):
        self.assertIn("snv::snv_attn_flash_c<<<dim3((C + 15) / 16, NQ_L), 128", self.body)
        self.assertIn("if (g_flash_prefill) {", self.body)

    def test_flash_escape_hatch_restores_legacy_path(self):
        self.assertIn("g_flash_prefill", self.prelude)
        self.assertIn('getenv("SONIVA_FLASH_PREFILL")', self.body)
        # legacy three-kernel path stays reachable behind the flag
        self.assertIn("snv_attn_scores_c<<<dim3(ntiles, NQ_L), 128", self.body)
        self.assertIn("snv_attn_softmax_c<<<dim3(1, NQ_L, C), 256", self.body)
        self.assertIn("snv_attn_pv_c<<<dim3(ntiles, NQ_L, 4), 512", self.body)

    def test_no_score_buffer_allocated_on_fused_path(self):
        # static S/P allocation is inside the else branch of the flash gate
        alloc = self.body.index("cb[d].S = (float *)dev_alloc")
        gate = self.body.index("if (g_flash_prefill) {")
        self.assertLess(gate, alloc)
        between = self.body[gate:alloc]
        self.assertIn("cb[d].S = nullptr", between)
        self.assertIn("cb[d].slen = 0", self.body)
        # score_ensure / score_release are no-ops on the fused path
        se = self.body[self.body.index("auto score_ensure"):]
        self.assertIn("if (g_flash_prefill) return;", se[:200])
        sr = self.body[self.body.index("auto score_release"):]
        self.assertIn("if (g_flash_prefill) return;", sr[:200])
        # S/P stride guard skipped
        self.assertIn("if (g_flash_prefill) break;   // no S/P scratch on the fused path",
                      self.body)

    def test_dryrun_spec_covers_flash_kernel(self):
        self.assertIn("K_ATTN_FLASH", self.dryrun)
        self.assertIn(FLASH_SYM, self.dryrun)
        syms = set(re.findall(r"_ZN3snv[A-Za-z0-9_]+", self.dryrun))
        self.assertIn(FLASH_SYM, syms)


class FlashPrefillServerGating(unittest.TestCase):
    def test_transient_score_bound_follows_flag(self):
        from soniva_infer import server

        old = os.environ.get("SONIVA_FLASH_PREFILL")
        try:
            os.environ.pop("SONIVA_FLASH_PREFILL", None)
            self.assertTrue(server._flash_prefill_enabled())
            self.assertEqual(server._est_transient_score_bytes(262144, 262144), 0)
            self.assertEqual(server._est_transient_score_bytes(65536, 262144), 0)
            os.environ["SONIVA_FLASH_PREFILL"] = "0"
            self.assertFalse(server._flash_prefill_enabled())
            self.assertEqual(server._est_transient_score_bytes(262144, 262144),
                             (262144 - 16384) * 9216)
            os.environ["SONIVA_FLASH_PREFILL"] = "1"
            self.assertTrue(server._flash_prefill_enabled())
            self.assertEqual(server._est_transient_score_bytes(262144, 262144), 0)
        finally:
            if old is None:
                os.environ.pop("SONIVA_FLASH_PREFILL", None)
            else:
                os.environ["SONIVA_FLASH_PREFILL"] = old


class FlashPrefillAbiSurface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lib_path = os.environ.get("SONIVA_LIB")
        if not lib_path or not os.path.exists(lib_path):
            raise unittest.SkipTest("SONIVA_LIB not set to a built library")
        cls.lib = ctypes.CDLL(lib_path)

    def test_api_symbols_unchanged(self):
        for sym in (
            "soniva_init", "soniva_prefill", "soniva_step", "soniva_reset",
            "soniva_shutdown", "soniva_version", "soniva_pos", "soniva_ctx",
            "soniva_vocab", "soniva_mtp_stats",
        ):
            self.assertTrue(hasattr(self.lib, sym), sym)

    def test_exported_soniva_symbols_29(self):
        lib_path = os.environ["SONIVA_LIB"]
        readelf = "/opt/rocm/llvm/bin/llvm-readelf"
        if os.path.exists(readelf):
            cmd = [readelf, "--dyn-syms", lib_path]
        else:
            cmd = ["nm", "-D", "--defined-only", lib_path]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode != 0:
            self.skipTest("dynsym reader unavailable")
        soniva = sorted({
            tok.split("@")[0]
            for ln in out.stdout.splitlines()
            for tok in ln.split()
            if tok.startswith("soniva_")
        })
        self.assertEqual(len(soniva), 29, soniva)


if __name__ == "__main__":
    unittest.main()
