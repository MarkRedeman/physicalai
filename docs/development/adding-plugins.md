---
sidebar_position: 5
sidebar_label: Adding Plugins
---

# Adding Plugins

Add robot and camera integrations as independently packaged Runtime plugins. A
plugin owns its driver, vendor dependencies, tests, and optional assets. Runtime
supplies the common interfaces, configuration system, control loop, and shared
transports. You can use the driver directly with Runtime and optionally register
it with Physical AI Studio.

## Choose the interface

- **Robot plugin:** implement the `Robot` protocol documented in
  [Robot API Reference](../reference/robot-api.md). Preserve joint and action
  ordering, implement safe connection and disconnection behavior, and derive
  `device_ids` from constructor parameters without hardware I/O.
- **Camera plugin:** implement the `Camera` interface documented in
  [Camera API Reference](../reference/camera-api.md). Preserve frame shapes,
  color modes, sequence numbers, and monotonic timestamp semantics. Camera
  plugins require Python 3.12+.

Keep driver code independent of Studio imports so the driver can run directly
with Runtime.

## Package the plugin

A plugin package has its own `pyproject.toml`, `src/`, and `tests/`. Declare
`physicalai`, `physicalai-studio-plugin` when registering with Studio, and vendor
dependencies in `pyproject.toml`. Keep native imports lazy and do not access
hardware during catalog registration.

Decorate driver classes that Studio constructs with `physicalai.config.export_config`
so Studio can serialize the disconnected driver and construct it in its
hardware-owner process. For camera plugins, preserve existing exported class
paths when migrating a backend.

Include optional robot assets such as URDFs and meshes in the built
distributions. For an existing workspace package, run its tests and build its
wheel from the Runtime repository root. For example:

```bash
uv run --package physicalai-so101-plugin --extra tests pytest plugins/robots/physicalai-so101-plugin/tests
uv build --package physicalai-so101-plugin --wheel
```

```bash
uv run --package physicalai-uvc-plugin --extra tests pytest -c plugins/cameras/physicalai-uvc-plugin/pyproject.toml plugins/cameras/physicalai-uvc-plugin/tests
uv build --package physicalai-uvc-plugin --wheel
```

## Optional Studio catalog registration

Register robot and camera types with Studio through the shared entry-point group:

```toml
[project.entry-points."physicalai.studio.catalog_plugins"]
my-robot = "physicalai_my_robot_plugin.studio_catalog:register_physicalai_studio_plugin"
```

The callable receives Studio's catalog registry and calls
`registry.register_robot(definition)` for robots or
`registry.register_camera(definition)` for cameras. Studio loads these entry
points at backend startup and generates forms from the Pydantic payload models.
Keep catalog `type` identifiers globally unique and stable because Studio
persists them in projects.

- Return a plain, unconnected driver from each async builder, not a `SharedRobot`
  or `SharedCamera`. Studio owns the shared wrapper and connection lifetime.
- Define `RobotCatalogDefinition` or `CameraCatalogDefinition` payloads. Add
  probes, assets, calibration, simulation, or stream profiles only when the
  driver supports those capabilities.
- To make a plugin installable from Studio's curated **Plugins** page, add a
  reviewed entry to Studio's `application/backend/src/plugins/manifest.json`.

## References

- [Robot Plugins](https://github.com/openvinotoolkit/physicalai/blob/main/plugins/robots/README.md)
- [Camera Plugins](https://github.com/openvinotoolkit/physicalai/blob/main/plugins/cameras/README.md)
- [Studio robot plugins guide](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/development/robot-plugins.md)
- [Studio plugin SDK reference](https://github.com/openvinotoolkit/physicalai/blob/main/plugins/physicalai-studio-plugin/README.md)

For local Studio testing of plugin changes, see [Physical AI Studio](physical-ai-studio.md).
