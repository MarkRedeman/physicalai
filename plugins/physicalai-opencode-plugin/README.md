# physicalai-opencode-plugin

[OpenCode](https://opencode.ai) plugin for the Physical AI Runtime: it gives the coding
agent tools to observe your robots and cameras, and serves a browser dashboard with
live joint-position graphs and camera video feeds.

## What it does

The plugin has two halves:

- **TypeScript server part** (`ts/index.ts`) — runs inside the OpenCode server and
  registers observe-only `pai_*` tools, plus supervises the bridge daemon.
- **Python bridge daemon** (`src/physicalai_opencode_plugin/bridge/`) — spawned on
  demand on `127.0.0.1:8731`; discovers robots and cameras through the runtime,
  buffers live state, encodes frames, and serves the dashboard.

| Tool                  | Purpose                                                                           |
| --------------------- | --------------------------------------------------------------------------------- |
| `pai_robots_list`     | Robots reachable over zenoh (from `physicalai robot serve` owners)                |
| `pai_robot_state`     | Latest joint positions, names, and connection status (+ optional min/max history) |
| `pai_cameras_list`    | Discovered local cameras (UVC, RealSense, Basler, IP)                             |
| `pai_camera_snapshot` | Saves one JPEG frame to a file the agent can view                                 |
| `pai_dashboard`       | Opens the live dashboard in a browser                                             |

The tools are **observe-only** — they never send actions to robots. The daemon
attaches to shared-robot owners (zenoh) and never drives hardware.

## Dashboard

Open `http://127.0.0.1:8731/` (or call `pai_dashboard`):

- one card per robot with a live joint-position time series (60 s window) and
  connection status,
- one video tile per discovered camera (MJPEG) with a snapshot link.

## Setup

From the repository root:

```sh
uv sync --extra plugin-opencode
```

Register the plugin in your project's `opencode.json` (already done at the repo root):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [{ "package": "./plugins/physicalai-opencode-plugin" }],
}
```

Remote robots: pass `"options": { "allowRemote": true }` in the plugin entry to let
zenoh discovery reach owners beyond localhost. Other options: `port` (default
`8731`), `uvBin`, `pythonBin` (skip `uv` and run the module with a given
interpreter), `pythonProject`.

## Running the bridge by hand

Useful for debugging:

```sh
uv run --project plugins/physicalai-opencode-plugin python -m physicalai_opencode_plugin.bridge --port 8731
```

Logs from the plugin-supervised daemon land in
`/tmp/physicalai-opencode-bridge.log`.

## Scope and limitations

- Camera frames travel over iceoryx2 shared memory today, so the bridge sees only
  cameras on its own host (plus networked IP/MJPEG cameras). A zenoh camera
  transport for cross-host feeds is planned.
- The daemon binds to loopback only; the dashboard exposes camera frames and robot
  telemetry, so do not widen `--host` without isolating the network.

## Tests

```sh
uv run pytest plugins/physicalai-opencode-plugin/tests
```
