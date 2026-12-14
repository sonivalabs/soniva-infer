"""soniva-infer — OpenAI-compatible serving layer over libsoniva_infer.so.

v0.2b: interleaved multi-user sessions (one active session per user, prefix continuation,
host-RAM state swap), bounded admission, drain-on-SIGTERM.
"""

import logging
import os

__version__ = "0.2.0"


def _configure_logging() -> None:
    """Give the ``soniva`` logger its own handler.

    uvicorn configures only its own loggers; the root logger stays at WARNING, so
    ``log.info`` from the package would be dropped.  One handler on the parent
    ``soniva`` logger keeps the per-request TTFT/ITL/tok-s line visible.
    """
    lg = logging.getLogger("soniva")
    if lg.handlers:
        return
    lg.setLevel(os.environ.get("SONIVA_LOG_LEVEL", "INFO").upper())
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    lg.addHandler(handler)
    lg.propagate = False


_configure_logging()
