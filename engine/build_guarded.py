#!/usr/bin/env python3
"""Guarded build of libsoniva_infer.so (OPT-HOST-05) + gate driver.

Builds the library in a staging directory with a +4096 B executable guard on
the gfx1201 code object, emits the custom `.bin` artefacts, and (optionally)
runs the static disassembly gate and the scratch-VRAM dry-run gate.

  python3 build_guarded.py --out-dir ~/stage_gr/build \
      --regen --verify --dryrun [--baseline-so ~/libsoniva_infer.so]

Steps (the locked engine source is never edited):
  1. (--regen) python3 make_libsoniva.py      -> libsoniva.hip (sha asserted)
  2. hipcc ... -c libsoniva.hip               -> host object with .hip_fatbin
  3. llvm-objcopy --dump-section .hip_fatbin <obj> <throwaway>  -> fatbin.orig.bin
     (an explicit output path is mandatory: without it llvm-objcopy rewrites
      the input in place — that dinged the live .so once during bring-up)
  4. clang-offload-bundler --unbundle         -> host part + gfx1201 code object
  5. code_bo.pad_code_object (+4096 B)        -> bins/<name>.guard.bin
  6. clang-offload-bundler (rebundle)
     llvm-objcopy --update-section .hip_fatbin (ET_REL host object)
  7. clang++ -shared                          -> libsoniva_infer.so
  8. round-trip: dump .hip_fatbin from the .so, unbundle, assert == padded bin
  9. optional: verify_bins.py (0 unknown instructions + wait/barrier lint)
     optional: hipcc snv_dryrun.hip; --selftest-timeout; dry-run on guard bin

Everything is staged; nothing under the live libsoniva_infer.so path is touched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import code_bo  # noqa: E402


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, cwd=None, check=True, env=None):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n"
                           f"stdout:\n{p.stdout[-4000:]}\nstderr:\n{p.stderr[-4000:]}")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-dir", default=HERE)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pad", type=int, default=4096)
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--dryrun", action="store_true")
    ap.add_argument("--dryrun-timeout-ms", type=int, default=1000)
    ap.add_argument("--baseline-so", default=None)
    ap.add_argument("--llvm-bin", default="/opt/rocm/llvm/bin")
    ap.add_argument("--rocm-lib", default="/opt/rocm/lib")
    ap.add_argument("--hipcc", default="hipcc")
    args = ap.parse_args()

    eng = os.path.abspath(args.engine_dir)
    out = os.path.abspath(args.out_dir)
    bins = os.path.join(out, "bins")
    os.makedirs(bins, exist_ok=True)
    llvm = args.llvm_bin
    objcopy = os.path.join(llvm, "llvm-objcopy")
    bundler = os.path.join(llvm, "clang-offload-bundler")
    cxx = os.path.join(llvm, "clang++")
    objdump = os.path.join(llvm, "llvm-objdump")

    rep = {"engine_dir": eng, "out_dir": out, "pad": args.pad, "steps": {}}

    # 0. regenerate the generated source (sha-asserted in make_libsoniva.py)
    hip_src = os.path.join(eng, "libsoniva.hip")
    if args.regen:
        run([sys.executable, "make_libsoniva.py"], cwd=eng)
    rep["generated_source_sha256"] = sha256(hip_src)
    rep["locked_engine_source_sha256"] = sha256(os.path.join(eng, "tp4_engine_fp8s.hip"))

    # 1. host object with the embedded fatbin (compile only; no GPU needed)
    obj = os.path.join(out, "libsoniva.o")
    run([args.hipcc, "-O3", "-std=c++17", "--offload-arch=gfx1201", "-fPIC",
         "-I.", "-c", "libsoniva.hip", "-o", obj], cwd=eng)
    rep["steps"]["compile"] = {"object": obj, "bytes": os.path.getsize(obj)}

    # 2. dump and unbundle the fatbin
    fat = os.path.join(out, "fatbin.orig.bin")
    run([objcopy, "--dump-section", f".hip_fatbin={fat}", obj, os.path.join(out, "objcopy.pass")])
    lst = run([bundler, "--list", "--input", fat, "--type=o"]).stdout.split()
    host_t = next(t for t in lst if t.startswith("host-"))
    dev_t = next(t for t in lst if t.startswith("hipv4-") or (t.startswith("hip-") and "amdgcn" in t))
    rep["fatbin_targets"] = lst
    host_part = os.path.join(out, "host.part")
    dev_bin = os.path.join(bins, "snv_gfx1201_code_object.bin")
    run([bundler, "--unbundle", "--type=o", "--input", fat, "--targets", f"{host_t},{dev_t}",
         "--output", host_part, "--output", dev_bin])
    rep["code_object_raw"] = {"path": dev_bin, "bytes": os.path.getsize(dev_bin),
                              "sha256": sha256(dev_bin)}

    # 3. +4096 B guard padding on the executable segment
    raw = open(dev_bin, "rb").read()
    padded = code_bo.pad_code_object(raw, args.pad)
    guard_path = os.path.join(bins, "snv_gfx1201_code_object.guard.bin")
    open(guard_path, "wb").write(padded)
    rep["guard"] = code_bo.verify_guard(raw, padded, args.pad)
    rep["code_object_guard"] = {"path": guard_path, "bytes": len(padded), "sha256": sha256(guard_path),
                                "text_sha256": hashlib.sha256(padded[:code_bo.info(padded)["text_offset"] + code_bo.info(padded)["text_size"] - args.pad]).hexdigest()}
    rep["guard_info"] = code_bo.info(padded)

    # 4. rebundle with the padded code object and patch the host object
    fat_pad = os.path.join(out, "fatbin.guard.bin")
    run([bundler, "--type=o", "--targets", f"{host_t},{dev_t}",
         "--input", host_part, "--input", guard_path, "--output", fat_pad])
    guarded_obj = os.path.join(out, "libsoniva.guarded.o")
    run([objcopy, "--update-section", f".hip_fatbin={fat_pad}", obj, guarded_obj])

    # 5. link the staged library
    so_out = os.path.join(out, "libsoniva_infer.so")
    run([cxx, "-shared", guarded_obj, "-o", so_out, "-L", args.rocm_lib, "-lamdhip64",
         "-Wl,-rpath," + args.rocm_lib])
    rep["library"] = {"path": so_out, "bytes": os.path.getsize(so_out), "sha256": sha256(so_out),
                      "md5": hashlib.md5(open(so_out, "rb").read()).hexdigest()}

    # 6. round-trip: the embedded code object is our padded bin
    fat_rt = os.path.join(out, "fatbin.roundtrip.bin")
    dev_rt = os.path.join(out, "roundtrip.guard.bin")
    run([objcopy, "--dump-section", f".hip_fatbin={fat_rt}", so_out, os.path.join(out, "objcopy.pass")])
    rt_lst = run([bundler, "--list", "--input", fat_rt, "--type=o"]).stdout.split()
    rt_dev = next(t for t in rt_lst if t.startswith("hipv4-") or "amdgcn" in t)
    run([bundler, "--unbundle", "--type=o", "--input", fat_rt, "--targets", rt_dev,
         "--output", dev_rt])
    same = open(dev_rt, "rb").read() == padded
    rep["roundtrip_guard_bin_embedded"] = bool(same)
    if not same:
        raise RuntimeError("round-trip failed: embedded code object != padded .bin")

    # exported ABI symbols (llvm-nm -D equivalent via llvm-readelf --dyn-syms)
    def _dynsyms(path):
        out_txt = run([os.path.join(llvm, "llvm-readelf"), "--dyn-syms", path]).stdout
        names = []
        for ln in out_txt.splitlines():
            f = ln.split()
            if len(f) >= 8 and f[0].endswith(":") and f[0][:-1].isdigit():
                if f[6] != "UND":
                    names.append(f[7].split("@")[0])
        return sorted(names)

    syms = _dynsyms(so_out)
    rep["exported_symbols"] = len(syms)
    rep["soniva_symbols"] = sum(1 for s in syms if s.startswith("soniva_"))

    if args.baseline_so and os.path.exists(args.baseline_so):
        b = os.path.abspath(args.baseline_so)
        rep["baseline"] = {"path": b, "md5": hashlib.md5(open(b, "rb").read()).hexdigest(),
                           "sha256": sha256(b)}
        bsyms = _dynsyms(b)
        rep["baseline"]["nm_diff"] = sorted(set(bsyms) ^ set(syms))
        # baseline device .text vs our device .text (instruction stream identity)
        bf = os.path.join(out, "baseline.fatbin.bin")
        bd = os.path.join(out, "baseline.code_object.bin")
        run([objcopy, "--dump-section", f".hip_fatbin={bf}", b, os.path.join(out, "objcopy.pass")])
        blst = run([bundler, "--list", "--input", bf, "--type=o"]).stdout.split()
        bdev = next(t for t in blst if t.startswith("hipv4-") or "amdgcn" in t)
        run([bundler, "--unbundle", "--type=o", "--input", bf, "--targets", bdev, "--output", bd])
        brow = open(bd, "rb").read()
        bi, ri = code_bo.info(brow), code_bo.info(raw)
        btxt = brow[bi["text_offset"]:bi["text_offset"] + bi["text_size"]]
        rtxt = raw[ri["text_offset"]:ri["text_offset"] + ri["text_size"]]
        rep["baseline"]["device_text_sha256"] = hashlib.sha256(btxt).hexdigest()
        rep["baseline"]["device_text_sha256_ours"] = hashlib.sha256(rtxt).hexdigest()
        rep["baseline"]["device_text_identical"] = btxt == rtxt
        rep["baseline"]["device_text_bytes"] = len(btxt)

    with open(os.path.join(out, "build_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    print(f"built {so_out}  md5={rep['library']['md5']}  sha256={rep['library']['sha256'][:16]}...")
    print(f"  guard: text {rep['guard']['text_size_orig']} -> {rep['guard']['text_size_padded']} B "
          f"(+{args.pad} = {rep['guard']['guard_words']} s_code_end words)")
    print(f"  code object: {rep['code_object_raw']['bytes']} B raw, {rep['code_object_guard']['bytes']} B guarded")
    print(f"  exported: {rep['exported_symbols']} symbols, {rep['soniva_symbols']} soniva_*")
    if "baseline" in rep:
        print(f"  baseline: md5={rep['baseline']['md5']}  device .text identical={rep['baseline']['device_text_identical']}"
              f"  nm_diff={len(rep['baseline']['nm_diff'])}")

    rc = 0
    if args.verify:
        vr = os.path.join(out, "verify_report.json")
        p = subprocess.run([sys.executable, os.path.join(HERE, "verify_bins.py"),
                            guard_path, "--objdump", objdump,
                            "--spec-src", os.path.join(HERE, "snv_dryrun.hip"),
                            "--json", vr])
        rc = max(rc, p.returncode)
    if args.dryrun:
        harness = os.path.join(out, "snv_dryrun")
        run([args.hipcc, "-O2", "-std=c++17", "--offload-arch=gfx1201",
             os.path.join(HERE, "snv_dryrun.hip"), "-o", harness])
        st = subprocess.run([harness, guard_path, "--selftest-timeout"], capture_output=True, text=True)
        print(st.stdout.strip())
        if st.returncode != 0:
            print(f"dryrun selftest failed rc={st.returncode}\n{st.stderr[-2000:]}")
            rc = max(rc, 1)
        dj = os.path.join(out, "dryrun_report.json")
        p = subprocess.run([harness, guard_path, "--timeout-ms", str(args.dryrun_timeout_ms),
                            "--json", dj], capture_output=True, text=True)
        print(p.stdout.strip())
        if p.stderr.strip():
            print(p.stderr.strip()[-2000:])
        if p.returncode != 0:
            rc = max(rc, p.returncode)
        rep["dryrun"] = {"returncode": p.returncode, "json": dj}
        with open(os.path.join(out, "build_report.json"), "w") as f:
            json.dump(rep, f, indent=2)
    return rc


if __name__ == "__main__":
    sys.exit(main())
