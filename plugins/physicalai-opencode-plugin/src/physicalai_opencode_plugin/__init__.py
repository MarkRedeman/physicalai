# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""OpenCode plugin for Physical AI Runtime.

Ships the ``physicalai_opencode_plugin.bridge`` daemon that the
TypeScript OpenCode plugin supervises: it discovers shared robots and
cameras, buffers live robot state, encodes camera frames, and serves a
browser dashboard with joint-position graphs and live video feeds.
"""

from __future__ import annotations
