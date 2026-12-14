"""CLI: ``soniva-infer serve``."""

from __future__ import annotations

import argparse
import os
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="soniva-infer",
        description="OpenAI-compatible streaming server for libsoniva_infer.so",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    serve = sub.add_parser("serve", help="run the OpenAI-compatible HTTP server")
    serve.add_argument(
        "--model-dir",
        default=os.environ.get("SONIVA_MODEL_DIR"),
        help="checkpoint directory (tokenizer + weights); default $SONIVA_MODEL_DIR",
    )
    serve.add_argument(
        "--lib",
        default=os.environ.get("SONIVA_LIB"),
        help="path to libsoniva_infer.so; default $SONIVA_LIB or the loader path",
    )
    serve.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind address (default 127.0.0.1: loopback only; use 0.0.0.0 behind a "
        "proxy/firewall and set SONIVA_API_KEY)",
    )
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--debug",
        action="store_true",
        help="enable /debug/last (exposes the last request's token ids); off by default",
    )
    serve.add_argument(
        "--max-ctx",
        type=int,
        default=int(os.environ.get("SONIVA_MAX_CTX", "65536")),
        help="KV capacity in tokens (<= 0 or > 262144 clamps to the library default 65536; "
        "the model's native window is 262144)",
    )
    serve.add_argument(
        "--served-model-name",
        default=os.environ.get("SONIVA_MODEL_ID"),
        help="id returned by /v1/models (default: basename of model dir)",
    )
    serve.add_argument(
        "--metrics",
        default=os.environ.get("SONIVA_METRICS"),
        help="append per-request JSONL metrics to this path",
    )
    serve.add_argument(
        "--max-queue",
        type=int,
        default=int(os.environ.get("SONIVA_MAX_QUEUE", "32")),
        help="requests allowed to wait for the serving slot before HTTP 429 "
        "(default 32; 0 refuses any request that arrives while another runs)",
    )
    serve.add_argument(
        "--max-sessions",
        type=int,
        default=int(os.environ.get("SONIVA_MAX_SESSIONS", "8")),
        help="resident user sessions kept in the KV pool before LRU eviction (default 8)",
    )
    serve.add_argument(
        "--max-concurrent",
        type=int,
        default=int(os.environ.get("SONIVA_MAX_CONCURRENT", "4")),
        help="requests allowed to run concurrently (default 4); the engine "
        "interleaves their decode rounds and prefill slices",
    )
    serve.add_argument(
        "--kv-pool-gb",
        type=float,
        default=float(os.environ.get("SONIVA_KV_POOL_GB", "5.0")),
        help="FP8 KV pool budget per card in GiB (default 5.0); sessions beyond "
        "it are dropped least-recently-used first",
    )
    serve.add_argument("--log-level", default="info")

    args = parser.parse_args(argv)
    if args.cmd != "serve":
        parser.error("unknown command")

    if not args.model_dir:
        parser.error("--model-dir or $SONIVA_MODEL_DIR is required")

    os.environ["SONIVA_MODEL_DIR"] = os.path.abspath(args.model_dir)
    if args.lib:
        os.environ["SONIVA_LIB"] = os.path.abspath(args.lib)
    os.environ["SONIVA_MAX_CTX"] = str(args.max_ctx)
    if args.served_model_name:
        os.environ["SONIVA_MODEL_ID"] = args.served_model_name
    if args.metrics:
        os.environ["SONIVA_METRICS"] = os.path.abspath(args.metrics)
    if args.debug:
        os.environ["SONIVA_DEBUG"] = "1"
    os.environ["SONIVA_MAX_QUEUE"] = str(args.max_queue)
    os.environ["SONIVA_MAX_SESSIONS"] = str(args.max_sessions)
    os.environ["SONIVA_MAX_CONCURRENT"] = str(args.max_concurrent)
    os.environ["SONIVA_KV_POOL_GB"] = str(args.kv_pool_gb)

    api_key = os.environ.get("SONIVA_API_KEY", "").strip()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not api_key:
        print(
            f"warning: binding {args.host} without SONIVA_API_KEY — the API is "
            "unauthenticated; set SONIVA_API_KEY or bind 127.0.0.1",
            file=sys.stderr,
        )

    import asyncio
    import signal

    import uvicorn

    from . import server as srv

    config = uvicorn.Config(
        "soniva_infer.server:app",
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        workers=1,
        access_log=False,
    )
    server = uvicorn.Server(config)

    def _install_signals() -> None:
        """Replace uvicorn's bare handler with drain-then-exit.

        Uvicorn's own SIGTERM handler only sets ``should_exit``; its graceful
        shutdown then waits for in-flight responses, and a 258K-token prefill
        would hold the engine for ~21 minutes.  That is how the v0.1 restart
        ended up with the working set still mapped and the next start dying with
        HIP OOM.  This handler cancels every in-flight request and the library's
        cooperative prefill before letting uvicorn wind down.
        """
        loop = asyncio.get_running_loop()

        def _stop(sig: signal.Signals) -> None:
            srv.begin_drain(f"signal {sig.name}")
            server.should_exit = True

        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, _stop, sig)

    server.install_signal_handlers = _install_signals  # type: ignore[method-assign]
    server.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
