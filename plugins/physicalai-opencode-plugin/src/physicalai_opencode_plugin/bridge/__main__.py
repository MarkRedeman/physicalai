# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Entry point for the bridge daemon: ``physicalai-opencode-bridge``.

The TypeScript OpenCode plugin spawns this module and supervises its
lifetime; it can also be run by hand for debugging::

    uv run --project plugins/physicalai-opencode-plugin python -m physicalai_opencode_plugin.bridge

Binds to loopback only — do not widen ``--host`` without isolating the
network, the dashboard exposes camera frames and robot telemetry.
"""

from __future__ import annotations

import argparse

import uvicorn

from .app import BridgeSettings, create_app

_DEFAULT_PORT = 8731


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="physicalai-opencode-bridge", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: loopback only).")
    parser.add_argument("--port", type=int, default=_DEFAULT_PORT, help=f"Bind port (default: {_DEFAULT_PORT}).")
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Let zenoh discovery reach robot owners beyond localhost (default: off).",
    )
    parser.add_argument("--poll-hz", type=float, default=30.0, help="Robot state poll rate (default: 30).")
    parser.add_argument("--history-seconds", type=float, default=120.0, help="Robot state look-back (default: 120).")
    parser.add_argument(
        "--camera-idle-timeout",
        type=float,
        default=10.0,
        help="Seconds an unused camera stays open (default: 10).",
    )
    parser.add_argument(
        "--log-level",
        choices=("trace", "debug", "info", "warning", "error"),
        default="info",
        help="Log level (default: info).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the bridge daemon until interrupted.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv``.

    Returns:
        Process exit code.
    """
    args = _build_parser().parse_args(argv)
    settings = BridgeSettings(
        allow_remote=args.allow_remote,
        poll_hz=args.poll_hz,
        history_seconds=args.history_seconds,
        camera_idle_timeout=args.camera_idle_timeout,
    )
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
