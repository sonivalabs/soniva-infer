#!/usr/bin/env python3
"""AMDGPU code-object guard padding (OPT-HOST-05) — pure-stdlib ELF surgery.

The I$ prefetcher fetches past `s_endpgm`; if the code BO ends exactly on a
page boundary that fetch can fault on an unmapped page.  Every custom kernel in
soniva-infer lives in one gfx1201 code object (one ELF inside the
`.hip_fatbin` CLANG_OFFLOAD_BUNDLE); this module appends a +4096 B executable
guard to its RX PT_LOAD segment.

The guard is filled with the `s_code_end` filler (0xBF9F0000) the compiler
already uses to pad kernels inside `.text`, so the extended .text still
disassembles cleanly (0 unknown instructions).

Layout change:
  * insert `pad` guard bytes at the end of the RX segment's file content
  * grow that segment's p_filesz/p_memsz and the .text sh_size by `pad`
  * shift every later file offset (sections, program headers, e_shoff) by `pad`
  * vaddrs are unchanged: the code object has a page-sized vaddr gap between
    the RX segment and the following RW segment, and the guard fills it exactly.

Run `info` for a summary or `pad` for the surgical step:
    python3 code_bo.py pad dev.bin dev.guard.bin [4096]
    python3 code_bo.py info dev.bin
"""
from __future__ import annotations

import json
import struct
import sys

S_CODE_END = 0xBF9F0000
EM_AMDGPU = 224
ET_DYN = 3
PF_X = 0x1
PT_LOAD = 1
SHT_NOBITS = 8


class CodeObjectError(Exception):
    pass


def _guard_bytes(pad: int) -> bytes:
    if pad <= 0 or pad % 4:
        raise CodeObjectError(f"pad {pad} must be a positive multiple of 4")
    return struct.pack("<%dI" % (pad // 4), *([S_CODE_END] * (pad // 4)))


def _parse(b: bytes):
    if len(b) < 64 or b[:4] != b"\x7fELF":
        raise CodeObjectError("not an ELF")
    if b[4] != 2 or b[5] != 1:
        raise CodeObjectError("not ELF64 little-endian")
    e_type, e_machine = struct.unpack_from("<HH", b, 16)
    if e_type != ET_DYN or e_machine != EM_AMDGPU:
        raise CodeObjectError(f"unexpected e_type={e_type} e_machine={e_machine} (want ET_DYN/EM_AMDGPU)")
    (e_phoff, e_shoff, e_flags, e_ehsize, e_phentsize, e_phnum,
     e_shentsize, e_shnum, e_shstrndx) = struct.unpack_from("<QQIHHHHHH", b, 32)
    phdrs = []
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        (p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz,
         p_align) = struct.unpack_from("<IIQQQQQQ", b, off)
        phdrs.append(dict(off=off, type=p_type, flags=p_flags, offset=p_offset,
                          vaddr=p_vaddr, paddr=p_paddr, filesz=p_filesz,
                          memsz=p_memsz, align=p_align))
    shdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        (sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link,
         sh_info, sh_addralign, sh_entsize) = struct.unpack_from("<IIQQQQIIQQ", b, off)
        shdrs.append(dict(off=off, name=sh_name, type=sh_type, flags=sh_flags,
                          addr=sh_addr, offset=sh_offset, size=sh_size,
                          link=sh_link, info=sh_info, align=sh_addralign,
                          entsize=sh_entsize))
    return dict(e_flags=e_flags, e_phoff=e_phoff, e_shoff=e_shoff, e_phnum=e_phnum,
                e_shnum=e_shnum, phdrs=phdrs, shdrs=shdrs)


def _rx_segment(meta):
    rx = [p for p in meta["phdrs"] if p["type"] == PT_LOAD and (p["flags"] & PF_X)]
    if len(rx) != 1:
        raise CodeObjectError(f"expected exactly one executable PT_LOAD, got {len(rx)}")
    return rx[0]


def info(blob: bytes) -> dict:
    """Report the text segment, its guard headroom and the section layout."""
    m = _parse(blob)
    rx = _rx_segment(m)
    text = None
    for s in m["shdrs"]:
        if s["type"] != SHT_NOBITS and s["offset"] == rx["offset"] and s["size"] == rx["filesz"]:
            text = s
            break
    if text is None:
        raise CodeObjectError("no section matches the executable segment (expected .text)")
    rx_end = rx["vaddr"] + rx["memsz"]
    later = [p for p in m["phdrs"] if p["type"] == PT_LOAD and p is not rx and p["offset"] >= rx["offset"] + rx["filesz"]]
    gap = min((p["vaddr"] - rx_end for p in later), default=None)
    tail = blob[rx["offset"] + rx["filesz"] - 16:rx["offset"] + rx["filesz"]]
    tail_words = struct.unpack("<4I", tail) if len(tail) == 16 else ()
    return {
        "elf_bytes": len(blob),
        "e_flags": hex(m["e_flags"]),
        "text_offset": rx["offset"],
        "text_vaddr": rx["vaddr"],
        "text_size": rx["filesz"],
        "text_memsz": rx["memsz"],
        "rx_align": rx["align"],
        "vaddr_gap_to_next_load": gap,
        "tail_words": [hex(w) for w in tail_words],
        "sections": [dict(i=i, name_len=s["name"], type=s["type"], off=s["offset"], size=s["size"])
                     for i, s in enumerate(m["shdrs"])],
    }


def pad_code_object(blob: bytes, pad: int = 4096) -> bytes:
    """Return `blob` with `pad` guard bytes appended to the executable segment."""
    m = _parse(blob)
    b = blob
    rx = _rx_segment(m)
    insert = rx["offset"] + rx["filesz"]

    text = None
    for s in m["shdrs"]:
        if s["type"] != SHT_NOBITS and s["offset"] == rx["offset"] and s["size"] == rx["filesz"]:
            text = s
            break
    if text is None:
        raise CodeObjectError("no .text section matches the executable segment")

    for i, s in enumerate(m["shdrs"]):
        if i == 0 or s["type"] == SHT_NOBITS:
            continue
        if s["offset"] < insert < s["offset"] + s["size"]:
            raise CodeObjectError(f"section {i} straddles the insertion point")
    if m["e_shoff"] < insert:
        raise CodeObjectError("section header table sits before the end of .text")

    rx_end = rx["vaddr"] + rx["memsz"]
    later = [p for p in m["phdrs"] if p["type"] == PT_LOAD and p is not rx
             and p["offset"] >= insert]
    gap = min((p["vaddr"] - rx_end for p in later), default=1 << 60)
    if gap < pad:
        raise CodeObjectError(f"vaddr gap to the next segment is {gap} B < pad {pad} B")

    new = bytearray(b[:insert]) + bytearray(_guard_bytes(pad)) + bytearray(b[insert:])

    for p in m["phdrs"]:
        if p is rx:
            p["filesz"] += pad
            p["memsz"] += pad
        elif p["offset"] >= insert:
            p["offset"] += pad
        struct.pack_into("<IIQQQQQQ", new, p["off"], p["type"], p["flags"], p["offset"],
                         p["vaddr"], p["paddr"], p["filesz"], p["memsz"], p["align"])

    for s in m["shdrs"]:
        if s["offset"] >= insert:
            s["offset"] += pad
        if s is text:
            s["size"] += pad
        # the section header table itself moved if it followed the insertion
        woff = s["off"] + (pad if s["off"] >= insert else 0)
        struct.pack_into("<IIQQQQIIQQ", new, woff, s["name"], s["type"], s["flags"],
                         s["addr"], s["offset"], s["size"], s["link"], s["info"],
                         s["align"], s["entsize"])
    e_shoff = m["e_shoff"] + pad
    struct.pack_into("<Q", new, 40, e_shoff)
    return bytes(new)


def verify_guard(orig: bytes, padded: bytes, pad: int = 4096) -> dict:
    """Assert the padded code object is `orig` + a zero-instruction guard."""
    mo, mp = _parse(orig), _parse(padded)
    rx_o, rx_p = _rx_segment(mo), _rx_segment(mp)
    if len(padded) != len(orig) + pad:
        raise CodeObjectError(f"size {len(padded)} != {len(orig)} + {pad}")
    if rx_p["filesz"] != rx_o["filesz"] + pad or rx_p["memsz"] != rx_o["memsz"] + pad:
        raise CodeObjectError("RX segment did not grow by pad")
    if rx_p["offset"] != rx_o["offset"] or rx_p["vaddr"] != rx_o["vaddr"]:
        raise CodeObjectError("RX segment offset/vaddr moved")
    ins = rx_o["offset"] + rx_o["filesz"]
    if padded[rx_o["offset"]:ins] != orig[rx_o["offset"]:ins]:
        raise CodeObjectError("text content differs")
    guard = padded[ins:ins + pad]
    if guard != _guard_bytes(pad):
        raise CodeObjectError("guard bytes are not s_code_end words")
    # every section's content is preserved; only .text grew and offsets moved
    ti = next(i for i, s in enumerate(mo["shdrs"])
              if s["type"] != SHT_NOBITS and s["offset"] == rx_o["offset"] and s["size"] == rx_o["filesz"])
    for i, (so, sp) in enumerate(zip(mo["shdrs"], mp["shdrs"])):
        if so["type"] == SHT_NOBITS or so["size"] == 0:
            continue
        want_off = so["offset"] + (pad if so["offset"] >= ins else 0)
        if sp["offset"] != want_off:
            raise CodeObjectError(f"section {i} offset {sp['offset']} != {want_off}")
        if i == ti:
            want_size = so["size"] + pad
        else:
            want_size = so["size"]
        if sp["size"] != want_size:
            raise CodeObjectError(f"section {i} size {sp['size']} != {want_size}")
        if i != ti and padded[sp["offset"]:sp["offset"] + sp["size"]] != orig[so["offset"]:so["offset"] + so["size"]]:
            raise CodeObjectError(f"section {i} content differs")
    # section names must still resolve through .shstrtab
    strs = _shstrtab(padded, mp)
    names = []
    for s in mp["shdrs"][1:]:
        end = strs.find(b"\0", s["name"])
        names.append(strs[s["name"]:end].decode(errors="replace"))
    if ".text" not in names:
        raise CodeObjectError("section names lost after padding")
    return {"pad": pad, "text_size_orig": rx_o["filesz"], "text_size_padded": rx_p["filesz"],
            "guard_words": pad // 4, "guard_value": hex(S_CODE_END), "names_ok": True}


def _shstrtab(blob: bytes, meta) -> bytes:
    # e_shstrndx is the last header field of the ELF header
    e_shstrndx = struct.unpack_from("<H", blob, 62)[0]
    s = meta["shdrs"][e_shstrndx]
    return blob[s["offset"]:s["offset"] + s["size"]]


def _main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd = argv[1]
    if cmd == "info":
        print(json.dumps(info(open(argv[2], "rb").read()), indent=2))
        return 0
    if cmd == "pad":
        src, dst = argv[2], argv[3]
        pad = int(argv[4]) if len(argv) > 4 else 4096
        orig = open(src, "rb").read()
        out = pad_code_object(orig, pad)
        rep = verify_guard(orig, out, pad)
        open(dst, "wb").write(out)
        print(json.dumps(dict(src=src, dst=dst, src_bytes=len(orig), dst_bytes=len(out), **rep)))
        return 0
    print(f"unknown command {cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
