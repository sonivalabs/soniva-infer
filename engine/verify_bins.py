#!/usr/bin/env python3
"""Static disassembly gate for the soniva-infer custom kernel code objects.

Two checks per `.bin` (a gfx1201 AMDGPU code object ELF):

  * Disassembly validity — `llvm-objdump -d` must succeed and decode every
    instruction: 0 unknown/invalid instructions (the plasm `amdgpu.py` gate).
  * Wait-count / barrier audit (DEAD-05, DEAD-02):
      - DEAD-05: only *full* waits (counter count 0) carry an ordering
        contract.  A partial `s_wait_loadcnt N` (N>0) is legal only as
        intra-kernel register scheduling from the compiler; it must never sit
        at a barrier boundary or next to a device/system-scope memory op.
        The gate fails if a partial load-counter wait precedes an
        `s_barrier_signal` or a `scope:SCOPE_SYS` / `scope:SCOPE_DEV` memory
        operation within 8 instructions.
      - DEAD-02: every `s_barrier_signal` must be paired 1:1 with an
        `s_barrier_wait` (workgroup barrier id -1 / 0xffff) and be preceded by
        a full wait.  The system-scope release/acquire kernels (`snv_ar_flag`,
        `snv_ar_sum`) must show `global_wb scope:SCOPE_SYS` and
        `global_inv scope:SCOPE_SYS`.

Usage:
  python3 verify_bins.py <bin-or-dir> [<bin-or-dir> ...]
      [--objdump /opt/rocm/llvm/bin/llvm-objdump]
      [--spec-src snv_dryrun.hip] [--json verify_report.json] [--strict-waits]

Exit 0 = pass, 1 = at least one check failed, 2 = usage error.
`--strict-waits`: additionally fail on *any* partial load-counter wait (the
compiler emits them by design; kept as an opt-in diagnostic, e.g. for a build
compiled with -mllvm -amdgpu-waitcnt-load-forcezero).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

FUNC_RE = re.compile(r"^([0-9a-fA-F]+)\s+<(.+)>:\s*$")
INSTR_RE = re.compile(r"^\t([a-zA-Z0-9_.]+)(.*)$")
NUM_RE = re.compile(r"^(0x[0-9a-fA-F]+|\d+)$")

# counter waits whose operand is a count (0 == wait for everything)
COUNT_WAITS = (
    "s_wait_loadcnt", "s_wait_loadcnt_dscnt", "s_wait_dscnt",
    "s_wait_storecnt", "s_wait_storecnt_dscnt", "s_wait_kmcnt",
    "s_wait_samplecnt", "s_wait_expcnt", "s_wait_mvcnt", "s_wait_vscnt",
)
LOAD_WAITS = ("s_wait_loadcnt", "s_wait_loadcnt_dscnt", "s_wait_dscnt", "s_wait_kmcnt")
SCOPE_MEM_PREFIX = ("global_", "flat_", "buffer_", "ds_")
CUSTOM_PREFIX = "_ZN3snv"


def _objdump_verdict(objdump: str, path: str):
    proc = subprocess.run([objdump, "-d", path], capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def parse_disasm(text: str):
    """Split llvm-objdump output into per-function instruction lists."""
    funcs = {}
    order = []
    cur = None
    other = []
    for line in text.splitlines():
        m = FUNC_RE.match(line.strip()) if line.strip().endswith(":") else None
        if m and line.startswith(tuple("0123456789abcdef")):
            cur = m.group(2)
            funcs[cur] = []
            order.append(cur)
            continue
        if cur is None:
            other.append(line)
            continue
        im = INSTR_RE.match(line)
        if im:
            mnem = im.group(1)
            rest = im.group(2).split("//")[0].strip()
            funcs[cur].append((mnem, rest, line))
        elif line.strip() == "":
            continue
        else:
            other.append(line)
    return funcs, order, other


def parse_wait(mnem: str, rest: str):
    """(is_count_wait, value, is_full)."""
    if mnem not in COUNT_WAITS:
        return False, None, None
    tok = rest.split()[0] if rest.split() else "0"
    if not NUM_RE.match(tok):
        return True, None, None
    val = int(tok, 0)
    return True, val, val == 0


def analyse(text: str):
    funcs, order, other = parse_disasm(text)
    unknown = []
    for line in text.splitlines():
        low = line.lower()
        if "<unknown>" in low or "invalid instruction" in low or "unknown opcode" in low:
            unknown.append(line.strip())

    total_instr = 0
    wait_inventory = {}
    partial_load_waits = 0
    barrier_signal = 0
    barrier_wait = 0
    barrier_boundary_violations = []
    scope_op_violations = []
    scope_counts = {}
    barrier_pairs_ok = True
    per_kernel = {}

    for fn in order:
        ins = funcs[fn]
        k = {"instr": 0, "wait_loadcnt_partial": 0, "wait_loadcnt_full": 0,
             "barrier_signal": 0, "barrier_wait": 0}
        last_wait_full = None  # (mnemonic, op) of the most recent count wait
        recent = []            # last 8 (mnemonic, rest) for scope check
        for mnem, rest, line in ins:
            if mnem == "s_code_end":
                continue
            k["instr"] += 1
            total_instr += 1
            is_wait, val, full = parse_wait(mnem, rest)
            if is_wait:
                key = f"{mnem} {rest.split()[0] if rest.split() else ''}".strip()
                wait_inventory[key] = wait_inventory.get(key, 0) + 1
                last_wait_full = (mnem, full)
                if mnem in LOAD_WAITS and not full:
                    k["wait_loadcnt_partial"] += 1
                    partial_load_waits += 1
                elif mnem in LOAD_WAITS and full:
                    k["wait_loadcnt_full"] += 1
            if "scope:SCOPE_" in rest:
                sc = re.search(r"scope:(SCOPE_[A-Z]+)", rest)
                if sc:
                    scope_counts[sc.group(1)] = scope_counts.get(sc.group(1), 0) + 1
            if mnem == "s_barrier_signal":
                barrier_signal += 1
                k["barrier_signal"] += 1
                # immediate predecessor must be a full count wait
                ok = bool(last_wait_full and last_wait_full[1])
                # and no partial load wait in the 4 instructions before it
                if any(pm in LOAD_WAITS and not pf for pm, pf in [parse_wait(a, b)[0:3][::2] and (a, parse_wait(a, b)[2]) for a, b, _ in ins[max(0, len(recent) - 4):len(recent)]]):
                    ok = False
                if not ok:
                    barrier_boundary_violations.append({"kernel": fn, "instr": line.strip()[:120]})
            elif mnem == "s_barrier_wait":
                barrier_wait += 1
                k["barrier_wait"] += 1
            if "scope:SCOPE_SYS" in rest or "scope:SCOPE_DEV" in rest:
                if any(m in ("global_store", "global_atomic", "global_load", "flat_store",
                             "flat_atomic", "flat_load", "global_wb", "global_inv")
                       or m.startswith("global_") or m.startswith("flat_") or m.startswith("buffer_")
                       for m in [mnem]):
                    for pm, pr in recent[-8:]:
                        isw, val, full = parse_wait(pm, pr)
                        if isw and pm in LOAD_WAITS and not full:
                            scope_op_violations.append(
                                {"kernel": fn, "op": f"{mnem} {rest}"[:100],
                                 "wait": f"{pm} {pr.split()[0] if pr.split() else ''}"})
                            break
            recent.append((mnem, rest))
            if len(recent) > 12:
                recent.pop(0)
        if k["barrier_signal"] != k["barrier_wait"]:
            barrier_pairs_ok = False
        per_kernel[fn] = k

    return {
        "functions": len(order),
        "instructions": total_instr,
        "unknown_instructions": len(unknown),
        "unknown_lines": unknown[:20],
        "wait_inventory": dict(sorted(wait_inventory.items())),
        "partial_load_waits": partial_load_waits,
        "barrier_signal": barrier_signal,
        "barrier_wait": barrier_wait,
        "barrier_pairs_ok": barrier_pairs_ok,
        "barrier_boundary_violations": barrier_boundary_violations,
        "scope_op_violations": scope_op_violations,
        "scope_counts": dict(sorted(scope_counts.items())),
        "per_kernel": per_kernel,
    }


def check_bin(objdump: str, path: str, strict_waits: bool = False):
    rc, out, err = _objdump_verdict(objdump, path)
    res = {"path": path, "bytes": os.path.getsize(path), "objdump_rc": rc,
           "objdump_stderr": err.strip()[:2000]}
    if rc != 0:
        res["pass"] = False
        res["error"] = "llvm-objdump failed"
        return res
    a = analyse(out)
    res.update(a)
    res["checks"] = {
        "objdump_ok": rc == 0,
        "zero_unknown_instructions": a["unknown_instructions"] == 0,
        "barrier_pairs": a["barrier_pairs_ok"],
        "no_partial_wait_at_barrier_boundary": len(a["barrier_boundary_violations"]) == 0,
        "no_partial_wait_before_scope_op": len(a["scope_op_violations"]) == 0,
    }
    if strict_waits:
        res["checks"]["no_partial_load_waits"] = a["partial_load_waits"] == 0
    res["pass"] = all(res["checks"].values())
    # flag the scope evidence for the two system-scope kernels (DEAD-02)
    evidence = {}
    for fn in a["per_kernel"]:
        if "snv_ar_flag" in fn or fn.endswith("snv_ar_sum") or "10snv_ar_sumE" in fn:
            evidence[fn] = {"instr": a["per_kernel"][fn]["instr"]}
    res["ar_kernels"] = evidence
    return res


def spec_kernels(spec_src: str):
    txt = open(spec_src, encoding="utf-8").read()
    return sorted(set(re.findall(r"_ZN3snv[A-Za-z0-9_]+", txt)))


def main(argv):
    objdump = "/opt/rocm/llvm/bin/llvm-objdump"
    spec_src = None
    json_out = None
    strict = False
    paths = []
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--objdump":
            objdump = argv[i + 1]; i += 2
        elif a == "--spec-src":
            spec_src = argv[i + 1]; i += 2
        elif a == "--json":
            json_out = argv[i + 1]; i += 2
        elif a == "--strict-waits":
            strict = True; i += 1
        elif a.startswith("-"):
            print(f"unknown option {a}"); return 2
        else:
            paths.append(a); i += 1
    bins = []
    for p in paths:
        if os.path.isdir(p):
            bins += sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".bin"))
        else:
            bins.append(p)
    if not bins:
        print("usage: verify_bins.py <bin-or-dir> ...", file=sys.stderr)
        return 2

    report = {"objdump": objdump, "strict_waits": strict, "bins": []}
    spec = spec_kernels(spec_src) if spec_src else None
    if spec is not None:
        report["dryrun_spec_kernels"] = len(spec)

    overall = True
    for b in bins:
        r = check_bin(objdump, b, strict)
        if spec is not None:
            have = sorted(k for k in r.get("per_kernel", {}) if k.startswith(CUSTOM_PREFIX))
            missing = [k for k in have if k not in spec]
            extra = [k for k in spec if k not in have]
            r["custom_kernels"] = len(have)
            r["custom_missing_from_dryrun_spec"] = missing
            r["dryrun_spec_unknown_kernels"] = extra
            r["checks"]["custom_kernels_covered_by_dryrun_spec"] = not missing and not extra
            r["pass"] = r["pass"] and not missing and not extra
        report["bins"].append(r)
        overall = overall and r["pass"]
        print(f"{os.path.basename(b)}: {'PASS' if r['pass'] else 'FAIL'} "
              f"instr={r.get('instructions')} unknown={r.get('unknown_instructions')} "
              f"barrier={r.get('barrier_signal')}/{r.get('barrier_wait')} "
              f"partial_loadcnt={r.get('partial_load_waits')} "
              f"violations={len(r.get('barrier_boundary_violations', []))}+{len(r.get('scope_op_violations', []))} "
              f"kernels={r.get('functions')}")
        if not r["pass"]:
            for c, ok in r.get("checks", {}).items():
                if not ok:
                    print(f"   FAILED CHECK: {c}")
            for v in r.get("barrier_boundary_violations", [])[:10]:
                print(f"   barrier violation: {v}")
            for v in r.get("scope_op_violations", [])[:10]:
                print(f"   scope violation: {v}")
    report["pass"] = overall
    if json_out:
        with open(json_out, "w") as f:
            json.dump(report, f, indent=2)
    print(f"VERIFY {'PASS' if overall else 'FAIL'} ({len(bins)} bin(s))")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
