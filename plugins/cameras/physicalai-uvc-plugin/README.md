---
sidebar_position: 1
sidebar_label: UVC
---

# PhysicalAI UVC Camera Plugin

USB Video Class (UVC) camera plugin for [PhysicalAI](https://github.com/openvinotoolkit/physicalai) and [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio). It provides the `UVCCamera` facade, OmniCamera and Linux V4L2 backends, and a Studio catalog definition registered under the stable `usb_camera` type. Studio owns shared capture, connection lifetimes, and camera claims, while the plugin supplies payload schema, device discovery, stream profiles, and an unconnected camera builder.

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/openvinotoolkit/physicalai/tree/main/plugins/cameras/physicalai-uvc-plugin)
[![PyPI version](https://img.shields.io/pypi/v/physicalai-uvc-plugin.svg)](https://pypi.org/project/physicalai-uvc-plugin/)
[![Python versions](https://img.shields.io/pypi/pyversions/physicalai-uvc-plugin.svg)](https://pypi.org/project/physicalai-uvc-plugin/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/openvinotoolkit/physicalai/blob/main/LICENSE)

```bash
uv add physicalai-uvc-plugin
```

![UVC camera hardware](docs/uvc-hardware.svg)

## Supported Hardware

| Driver class | Cameras / Backends | Studio catalog type | Runtime factory | Discovery |
| --- | --- | --- | --- | --- |
| `UVCCamera` | USB Video Class (UVC) cameras; `OmniCamera` via `pynokhwa` by default on all platforms, and Linux `V4L2Camera` (`backend="v4l2"`) | `usb_camera` | `uvc` | `UVCCamera.discover()` / `discover_uvc()` via OmniCamera, off the Studio event loop |

### Features

- `UVCCamera` facade with `OmniCamera` as the default backend on every platform and a Linux V4L2 backend selected with `backend="v4l2"`.
- Owns the `pynokhwa` dependency and the Linux `PyTurboJPEG` dependency; installing the plugin does not install unrelated camera SDKs.
- Import `UVCCamera` from `physicalai_uvc_plugin`, or continue using the compatible `physicalai.capture.UVCCamera` import. Saved config class paths remain unchanged.
- Discovery and format queries run outside Studio's event loop. Linux discovery repairs UVC devices reporting a zero frame interval before querying their profiles.
- Importing the catalog does not load a native capture SDK or access hardware.
- Linux camera settings are available through `get_settings()` and `apply_settings()` using V4L2 controls.

## Installation

```bash
uv add physicalai-uvc-plugin
```

Requires Python 3.12+. The plugin installs `pynokhwa` on all platforms and `PyTurboJPEG<2` on Linux for the V4L2 backend. A USB UVC camera and a Linux or cross-platform host supported by the selected backend are required.

## Quick Start

```python
from physicalai_uvc_plugin import UVCCamera

with UVCCamera(device=0, width=640, height=480, fps=30) as camera:
    frame = camera.read()
    print(frame.data.shape)
```

On Linux, pass `backend="v4l2"` to select the V4L2 backend explicitly:

```python
with UVCCamera(device=0, backend="v4l2") as camera:
    frame = camera.read()
```

## Physical AI Studio

- Select **USB Camera** in the camera catalog.
- Choose an attached camera. Studio stores the selected Runtime device fingerprint.
- Choose a discovered width, height, and FPS stream profile.
- Studio creates a `UVCCamera` and owns the `SharedCamera` transport wrapper.

Studio runs discovery and format queries off its event loop. On Linux, zero frame intervals on UVC devices are repaired before profiles are queried. Catalog registration does not load the native SDK or touch hardware.

### Screenshots

![UVC in Physical AI Studio](docs/uvc-studio.svg)

## Development

```bash
uv sync
uv run pytest plugins/cameras/physicalai-uvc-plugin/tests
```
