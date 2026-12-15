---
sidebar_position: 3
sidebar_label: Basler
---

# PhysicalAI Basler Camera Plugin

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/openvinotoolkit/physicalai/tree/main/plugins/cameras/physicalai-basler-plugin)
[![PyPI version](https://img.shields.io/pypi/v/physicalai-basler-plugin.svg)](https://pypi.org/project/physicalai-basler-plugin/)
[![Python versions](https://img.shields.io/pypi/pyversions/physicalai-basler-plugin.svg)](https://pypi.org/project/physicalai-basler-plugin/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/openvinotoolkit/physicalai/blob/main/LICENSE)

```bash
uv add physicalai-basler-plugin
```

Basler industrial camera driver and catalog integration for [PhysicalAI](https://github.com/openvinotoolkit/physicalai) and [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio). It registers the stable `basler` camera type, discovers cameras by serial number, and builds Runtime `BaslerCamera` instances.

![Basler camera hardware](docs/basler-hardware.svg)

## Supported Hardware

| Driver class | Cameras / Backends | Studio catalog type | Runtime factory | Discovery |
| --- | --- | --- | --- | --- |
| `BaslerCamera` | Basler industrial cameras via the Basler pylon SDK (`pypylon`) | `basler` | `build_basler_camera` | Serial number (`discover_basler()`) |

### Features

- Serial-number-based discovery for attached Basler cameras.
- RGB, BGR, and grayscale output via `ColorMode`.
- Captures the full sensor image and resizes to requested dimensions in software with area interpolation.
- Requested dimensions are clamped to the sensor maximum; upscaling is not supported.
- `read()` with a timeout and `read_latest()` for cached latest-frame access.
- Best-effort FPS configuration; the camera may reject unsupported FPS settings.

## Installation

Install this plugin in the Studio backend environment and restart Studio so it can load the catalog entry point:

```bash
uv add physicalai-basler-plugin
```

The plugin depends on `physicalai` and directly installs `pypylon` and `opencv-python-headless`. Install Basler's supported pylon SDK, configure device permissions, and meet the vendor's platform prerequisites on the target host before use.

## Quick Start

```python
from physicalai_basler_plugin import BaslerCamera

with BaslerCamera(serial_number="12345678", width=640, height=480, fps=30) as camera:
    frame = camera.read()
    print(frame.data.shape)
```

## Physical AI Studio

- Select **Basler** in the camera catalog.
- Choose an attached camera. Studio stores its stable serial number in the camera fingerprint.
- Enter the requested RGB width, height, and FPS.
- Studio creates a plain `BaslerCamera` and owns the `SharedCamera` transport wrapper.

The Runtime Basler adapter has serial discovery but no non-streaming API for enumerating supported profiles. Therefore Studio treats the profile as requested settings. Runtime captures the full sensor image and resizes RGB output when requested; the camera may reject unsupported FPS settings.

### Screenshots

![Basler in Physical AI Studio](docs/basler-studio.svg)

## Development

```bash
uv sync
uv run pytest plugins/cameras/physicalai-basler-plugin/tests
```
