---
sidebar_position: 99
sidebar_label: IP Camera
---

# PhysicalAI IP Camera Plugin

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/openvinotoolkit/physicalai/tree/main/plugins/cameras/physicalai-ip-camera-plugin)
[![PyPI version](https://img.shields.io/pypi/v/physicalai-ip-camera-plugin.svg)](https://pypi.org/project/physicalai-ip-camera-plugin/)
[![Python versions](https://img.shields.io/pypi/pyversions/physicalai-ip-camera-plugin.svg)](https://pypi.org/project/physicalai-ip-camera-plugin/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/openvinotoolkit/physicalai/blob/main/LICENSE)

```bash
uv add physicalai-ip-camera-plugin
```

IP camera driver and catalog integration for [PhysicalAI](https://github.com/openvinotoolkit/physicalai) and [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio). It registers the stable `ipcam` camera type and builds Runtime `IPCamera` instances from a stream endpoint and requested width, height, and FPS.

![IP Camera network stream setup](docs/ip-camera-hardware.svg)

## Supported Hardware

| Driver class | Cameras / Backends | Studio catalog type | Runtime factory | Discovery |
| --- | --- | --- | --- | --- |
| `IPCamera` | RTSP, HTTP, and HTTPS network cameras via OpenCV `VideoCapture` (FFmpeg backend) | `ipcam` | `build_ip_camera` | None (`discover()` returns `[]`; manually configured) |

### Features

- Reads RTSP, HTTP, and HTTPS stream endpoints with a single background reader thread.
- Forces TCP transport for `rtsp://` URLs and applies bounded open/read timeouts.
- RGB, BGR, and grayscale output via `ColorMode`.
- Independent width and height resizing with area interpolation; unspecified axes keep the native delivered size.
- `read()` waits for a newer decoded frame; `read_latest()` returns the latest decoded frame without network I/O.
- Redacts URL credentials from `device_id`, logs, and error messages.
- Does not verify TLS certificates for HTTPS streams; use trusted camera networks.

## Installation

Install this plugin in the Studio backend environment and restart Studio so it can load the catalog entry point:

```bash
uv add physicalai-ip-camera-plugin
```

The plugin depends on `physicalai` and directly installs `opencv-python-headless`. No camera-specific SDK is required.

## Quick Start

```python
from physicalai_ip_camera_plugin import IPCamera

with IPCamera(url="rtsp://cam.example.internal:554/stream", width=640, height=480, fps=30) as camera:
    frame = camera.read()
    print(frame.data.shape)
```

## Physical AI Studio

- Select **IP Camera** in the camera catalog.
- Enter the RTSP, HTTP, or HTTPS stream endpoint. The camera is manually configured; it is not discovered on the local network.
- Select the requested width, height, and FPS stream profile.
- Studio creates a plain Runtime `IPCamera` and owns the shared camera transport wrapper.

The endpoint can contain credentials when required by the camera. Runtime redacts URL credentials from camera identity and log messages. Use trusted camera networks; Runtime does not verify TLS certificates for HTTPS streams.

### Screenshots

![IP Camera in Physical AI Studio](docs/ip-camera-studio.svg)

## Development

```bash
uv sync
uv run pytest plugins/cameras/physicalai-ip-camera-plugin/tests
```
