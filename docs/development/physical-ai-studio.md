---
sidebar_position: 4
sidebar_label: Physical AI Studio
---

# Physical AI Studio Development

Physical AI Studio builds its hardware and execution workflows on Physical AI
Runtime. This page explains how Studio consumes Runtime and how to work on both
repositories.

## How Studio consumes Runtime

Studio's backend declares `physicalai` as a dependency and uses Runtime drivers,
inference, and policy execution underneath its own session model.

- **Drivers:** Studio builds and connects Runtime `Robot` and `Camera`
  implementations. Robot and camera plugins keep their Runtime driver code
  independent of Studio imports.
- **Hardware-owner processes:** Drivers returned to Studio are decorated with
  `physicalai.config.export_config`. Studio serializes the disconnected driver
  and reconstructs it in its hardware-owner process.
- **Catalog definitions:** Plugins register robot and camera types with Studio
  through the `physicalai-studio-plugin` SDK and the
  `physicalai.studio.catalog_plugins` entry-point group. Studio generates
  configuration forms from the Pydantic payload models in those catalog
  definitions.

Studio runs its own runtime session rather than
`physicalai.runtime.RobotRuntime` directly. It still uses `physicalai` for the
parts below the loop: robot drivers, `SharedCamera`, `InferenceModel`, and
`physicalai.runtime` policy execution. See
[Runtime session architecture](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/explanation/runtime-session-architecture.md).

## Test local Runtime and plugin changes in Studio

Use `uv run --with-editable` to test local Runtime and plugin checkouts in Studio
without editing either project's `pyproject.toml` or lockfiles.

From your Studio checkout, run:

```bash
cd application/backend
PHYSICALAI_CHECKOUT=/absolute/path/to/physicalai

uv run --frozen --extra xpu \
  --with-editable "$PHYSICALAI_CHECKOUT" \
  --with-editable "$PHYSICALAI_CHECKOUT/plugins/robots/physicalai-so101-plugin" \
  physicalai-studio serve
```

- Replace `xpu` with `cpu` or `cuda` for your hardware, and replace the plugin
  path with the robot or camera plugin you are developing.
- Editable packages use your local Python source changes. Restart the backend to
  load changes unless your development server reloads them automatically.
- Overrides apply only to that invocation and are not saved to dependency
  manifests or lockfiles. `--frozen` prevents updating `uv.lock`; the existing
  lockfile must already be suitable for the base Studio environment.
- Studio's backend and its editable `physicalai-train` dependency share one
  environment, so you do not need to override Runtime sources in
  `library/pyproject.toml` too.
- Include the same override flags when running backend tests. When running
  commands separately from `library/`, pass the Runtime override there as well.

Run Studio without the `--with-editable` flags to use its declared dependencies
again. Before merging, verify that the published Runtime and plugin versions
satisfy Studio's dependency requirements.

## Contributing across both repositories

- [Physical AI Studio contributing guide](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/development/contributing.md)
- [Runtime session architecture](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/explanation/runtime-session-architecture.md)
- [Adding Plugins](adding-plugins.md) for adding a robot or camera plugin that
  works with both Runtime and Studio.
