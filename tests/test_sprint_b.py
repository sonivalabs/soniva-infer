"""Sprint B — prefill chunk path to roofline: structural regression tests.

These do not need a GPU or the checkpoint; they pin the source contract of the
Sprint B prefill changes so a later edit cannot silently drop them:

    python3 -m unittest tests.test_sprint_b -v

1. the WMMA expert kernels exist in ``engine/snv_kernels_part2.inc`` and the
   chunk layer dispatches them, with the ``SONIVA_PREFILL_OPT=0`` escape hatch
   restoring the legacy ``snv_gate_up_m`` / ``snv_down_m`` pair;
2. ``snv_dryrun.hip`` covers every new kernel symbol (the guarded-build spec
   gate in ``verify_bins.py`` fails on any uncovered ``_ZN3snv`` symbol);
3. the Stage 2 AllReduce drops the self D2D copy: ``snv_ar_sum`` takes the
   local partial pointer directly and skips ``p == rank`` in its loop, and
   ``ar_chunk`` never enqueues a ``p == d`` copy;
4. the C ABI surface is unchanged (29 ``soniva_*`` exports when the library is
   available via ``SONIVA_LIB``).
"""

from __future__ import annotations

import ctypes
import os
import re
import subprocess
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENGINE = os.path.join(ROOT, "engine")


def _read(name: str) -> str:
    with open(os.path.join(ENGINE, name), encoding="utf-8") as f:
        return f.read()


class SprintBSourceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isdir(ENGINE):
            raise unittest.SkipTest("engine/ sources not present in this tree")
        cls.part2 = _read("snv_kernels_part2.inc")
        cls.body = _read("snv_body.inc")
        cls.prelude = _read("snv_prelude.inc")
        cls.dryrun = _read("snv_dryrun.hip")

    def test_wmma_kernels_defined(self):
        self.assertIn("snv_gate_up_wmma", self.part2)
        self.assertIn("snv_down_wmma", self.part2)
        # fp16 WMMA fragments + the measured bank-conflict-free LDS stride
        self.assertIn("rw::hfloat16_t", self.part2)
        self.assertIn("constexpr int LD = 72;", self.part2)

    def test_chunk_layer_dispatches_wmma_by_default(self):
        self.assertIn("snv_gate_up_wmma<<<dim3(128, MI / 64, 4), 128", self.body)
        self.assertIn("snv_down_wmma<<<dim3(128, HID / 64, 4), 128", self.body)

    def test_prefill_opt_escape_hatch(self):
        self.assertIn("g_prefill_opt", self.prelude)
        self.assertIn('getenv("SONIVA_PREFILL_OPT")', self.body)
        # legacy kernels remain reachable behind the flag
        self.assertIn("snv_gate_up_m<<<128, 256", self.body)
        self.assertIn("snv_down_m<<<128, 256", self.body)

    def test_dryrun_spec_covers_new_kernels(self):
        for name in ("snv_gate_up_wmma", "snv_down_wmma"):
            self.assertIn(name, self.dryrun)
        # every _ZN3snv symbol referenced by the new kernels must have a spec
        # entry; check the two WMMA mangled names and the widened ar_sum
        syms = set(re.findall(r"_ZN3snv[A-Za-z0-9_]+", self.dryrun))
        self.assertTrue(any("snv_gate_up_wmma" in s for s in syms))
        self.assertTrue(any("snv_down_wmma" in s for s in syms))
        self.assertTrue(any("snv_ar_sum" in s for s in syms))

    def test_ar_sum_reads_local_partial_and_skips_self_copy(self):
        # snv_ar_sum signature carries the local partial pointer
        m = re.search(r"__global__ void snv_ar_sum\(([^)]*)\)", self.part2, re.S)
        self.assertIsNotNone(m)
        assert m is not None
        self.assertIn("const float4 *__restrict__ self", m.group(1))
        self.assertIn("float4 acc = self[i];", self.part2)
        self.assertIn("if (p == rank) continue;", self.part2)
        # ar_chunk must not enqueue a self D2D copy any more
        ar = self.body[self.body.index("auto ar_chunk"):]
        ar = ar[: ar.index("// per-rank enqueue")]
        self.assertNotIn("hipMemcpyAsync(dst, in", ar)
        self.assertIn("if (p == d) continue;", ar)
        self.assertIn("reinterpret_cast<const float4 *>(in)", ar)


class SprintBAbiSurface(unittest.TestCase):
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
