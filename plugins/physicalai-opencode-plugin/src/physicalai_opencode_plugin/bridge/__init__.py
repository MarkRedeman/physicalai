# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Bridge daemon connecting the Physical AI Runtime to the OpenCode plugin.

The daemon runs on localhost only. It observes robots through the zenoh
shared-robot transport (attach-only — it never sends actions) and cameras
through the shared-memory capture transport, and exposes REST/WebSocket
endpoints plus the bundled dashboard SPA.
"""

from __future__ import annotations

from .app import BridgeSettings, create_app

__all__ = ["BridgeSettings", "create_app"]
