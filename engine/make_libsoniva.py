#!/usr/bin/env python3
"""Generate src/libsoniva.hip (the soniva-infer C-ABI library) from the locked
engine source tp4_engine_fp8s.hip by asserted textual surgery.

The locked engine binary and source are never edited. Every replacement asserts
on an exact string so a drift in the engine source fails loudly instead of
silently producing a different library.

  python3 make_libsoniva.py            -> writes libsoniva.hip next to this file
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "tp4_engine_fp8s.hip")
OUT = os.path.join(HERE, "libsoniva.hip")
SRC_SHA = "14538a1dc0778039d293e009fa6348ca7ab0752b1f06a748ef3741765a33eac4"

P1 = os.path.join(HERE, "snv_kernels_part1.inc")
P2 = os.path.join(HERE, "snv_kernels_part2.inc")
P3 = os.path.join(HERE, "snv_pool.inc")
BODY = os.path.join(HERE, "snv_body.inc")


def must(hay: str, needle: str, what: str) -> int:
    if needle not in hay:
        sys.exit(f"assert failed ({what}): {needle[:70]!r} not found")
    return hay.index(needle)


def main() -> None:
    src = open(SRC).read()
    sha = hashlib.sha256(src.encode()).hexdigest()
    if sha != SRC_SHA:
        sys.exit(f"locked engine source changed: sha256 {sha} != {SRC_SHA}")

    # ---- 1. main() -> soniva_setup(), argv out, model_dir in
    old_main = (
        "int main(int argc, char **argv) {\n"
        "  setvbuf(stdout, NULL, _IONBF, 0);\n"
        '  if (argc < 4) { fprintf(stderr, "usage: %s <ckpt_dir> <prompt> <max_new>\\n", argv[0]); return 1; }\n'
        "  std::string dir = argv[1];\n"
    )
    new_main = (
        "static int soniva_setup(const char *model_dir, int max_ctx) {\n"
        "  setvbuf(stdout, NULL, _IONBF, 0);\n"
        "  // locked production flags (README 21/23): eager PARENQ=1 + PIN + FIX2.\n"
        "  // NOGRAPH=1 keeps the plain step() eager (token-prefill + sampled decode);\n"
        "  // the MTP verify pass and drafter chain use their own GV/GC graphs, which are\n"
        "  // independent of NOGRAPH.\n"
        "  if (!getenv(\"NOGRAPH\")) setenv(\"NOGRAPH\", \"1\", 1);\n"
        "  if (!getenv(\"PARENQ\")) setenv(\"PARENQ\", \"1\", 1);\n"
        "  if (!getenv(\"PIN\")) setenv(\"PIN\", \"1\", 1);\n"
        "  if (!getenv(\"FIX2\")) setenv(\"FIX2\", \"1\", 1);\n"
        "  // M3: load the MTP drafter and enable the locked HIP-graph verify/chain path.\n"
        "  if (!getenv(\"MTP\")) setenv(\"MTP\", \"1\", 1);\n"
        "  if (!getenv(\"MTP_CHAIN\")) setenv(\"MTP_CHAIN\", \"3\", 1);\n"
        "  if (!getenv(\"GV\")) setenv(\"GV\", \"1\", 1);\n"
        "  if (!getenv(\"GC\")) setenv(\"GC\", \"1\", 1);\n"
        "  std::string dir = model_dir ? std::string(model_dir) : std::string(\"\");\n"
        '  if (dir.empty()) { fprintf(stderr, "soniva_setup: model_dir required\\n"); return 1; }\n'
    )
    must(src, old_main, "main header")
    src = src.replace(old_main, new_main, 1)

    # ---- 2. ctx from max_ctx
    old_ctx = "  int ctx = 65536;   // KV capacity: must exceed S + max_new"
    new_ctx = "  int ctx = (max_ctx > 0 && max_ctx <= SNV_CTX_MAX) ? max_ctx : 65536;"
    must(src, old_ctx, "ctx line")
    src = src.replace(old_ctx, new_ctx, 1)

    # ---- 3. drop the --test-la block
    la_start = must(src, '  if (argc > 2 && std::string(argv[2]) == "--test-la") {', "test-la start")
    la_end = must(src, "  // ---- PLE projections (replicated) + scratch", "test-la end")
    if la_end <= la_start:
        sys.exit("assert failed: test-la block markers out of order")
    src = src[:la_start] + src[la_end:]

    # ---- 4. drop the prompt parsing
    pr_start = must(src, "  // ---- prompt: comma-separated token ids", "prompt start")
    pr_marker = '  printf("prompt tokens: %zu, max_new %d\\n", prompt.size(), max_new);\n'
    pr_end = src.index(pr_marker, pr_start) + len(pr_marker)
    src = src[:pr_start] + src[pr_end:]

    # ---- 4b. hist is filled from the API, not from a parsed prompt
    old_hist = "  std::vector<int> hist = prompt;"
    must(src, old_hist, "hist init")
    src = src.replace(old_hist, "  std::vector<int> hist;", 1)

    # ---- 5. replace the prefill + generation tail with the API body
    tail_start = must(src, "  // prefill (token-by-token through the decode path), then generate", "tail start")
    src = src[:tail_start]
    src += open(BODY).read()
    src += "\n"

    # ---- 6. insert the chunk kernels + API globals before soniva_setup
    setup_marker = "static int soniva_setup(const char *model_dir, int max_ctx) {"
    at = must(src, setup_marker, "setup marker")
    prelude = (open(os.path.join(HERE, "snv_prelude.inc")).read()
               + open(P1).read()
               + open(P2).read()
               + open(P3).read())
    src = src[:at] + prelude + "\n" + src[at:]

    # ---- 7. append the exported API
    src += open(os.path.join(HERE, "snv_api.inc")).read()

    open(OUT, "w").write(src)
    print(f"wrote {OUT} ({len(src)} bytes)")
    print(f"  engine source sha {sha[:16]}… (locked)")


if __name__ == "__main__":
    main()
