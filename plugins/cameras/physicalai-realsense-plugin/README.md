---
sidebar_position: 2
sidebar_label: RealSense
---

# PhysicalAI RealSense Camera Plugin

Intel RealSense RGB-D camera plugin for [PhysicalAI](https://github.com/openvinotoolkit/physicalai) and [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio). It registers the stable `realsense` camera type, discovers cameras by serial number, exposes supported RGB stream profiles, and builds the Runtime `RealSenseCamera` adapter.

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/openvinotoolkit/physicalai/tree/main/plugins/cameras/physicalai-realsense-plugin)
[![PyPI version](https://img.shields.io/pypi/v/physicalai-realsense-plugin.svg)](https://pypi.org/project/physicalai-realsense-plugin/)
[![Python versions](https://img.shields.io/pypi/pyversions/physicalai-realsense-plugin.svg)](https://pypi.org/project/physicalai-realsense-plugin/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/openvinotoolkit/physicalai/blob/main/LICENSE)

```bash
uv add physicalai-realsense-plugin
```

![RealSense camera hardware](docs/realsense-hardware.svg)

## Supported Hardware

| Driver class | Cameras / Backends | Studio catalog type | Runtime factory | Discovery |
| --- | --- | --- | --- | --- |
| `RealSenseCamera` | Intel RealSense RGB-D cameras via `pyrealsense2` (`pyrealsense2-macosx` on macOS) | `realsense` | `realsense` | `RealSenseCamera.discover()` / `discover_realsense()` via a RealSense context, keyed by serial number |

### Features

- Color capture is enabled by default; pass `enable_depth=True` to add a depth stream aligned to color. Depth dimensions default to the color dimensions and can be overridden with `depth_width` and `depth_height`.
- Supports `read()`, `read_latest()`, `read_depth()`, and `read_rgbd()`; depth reads require `enable_depth=True`.
- Supports RGB, BGR, and grayscale color modes through `ColorMode`.
- Discovers attached cameras by serial number and queries supported RGB width, height, and FPS profiles without opening a stream.
- Catalog registration is lazy and does not load `pyrealsense2` or access hardware on import.

## Installation

```bash
uv add physicalai-realsense-plugin
```

Requires Python 3.12+. The plugin depends on plain `physicalai` and directly installs `pyrealsense2` on non-macOS platforms, or `pyrealsense2-macosx` on macOS. It does not install a Runtime camera extra. Install Intel's supported librealsense SDK, udev/device permissions, and any platform prerequisites for the target host before use.

## Quick Start

```python
from physicalai_realsense_plugin import RealSenseCamera

serial = RealSenseCamera.discover()[0].device_id

with RealSenseCamera(serial_number=serial, width=640, height=480, fps=30) as camera:
    frame = camera.read()
    print(frame.data.shape)
```

For aligned depth and RGB-D capture:

```python
with RealSenseCamera(serial_number=serial, enable_depth=True) as camera:
    color, depth = camera.read_rgbd()
```

## Physical AI Studio

- Select **Realsense** in the camera catalog.
- Choose an attached camera. Studio stores its stable serial number in the camera fingerprint.
- Choose one of the discovered RGB width, height, and FPS profiles.
- Studio creates a `RealSenseCamera` and owns the `SharedCamera` transport wrapper.

The Studio integration exposes RGB streams only. The Runtime adapter supports direct depth and RGB-D access, but Studio preview, recording, datasets, and policy inputs remain RGB-only.

### Screenshots

![RealSense in Physical AI Studio](docs/realsense-studio.svg)

## Development

```bash
uv sync
uv run pytest plugins/cameras/physicalai-realsense-plugin/tests
```
