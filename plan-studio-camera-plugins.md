# Studio camera plugins: design and rollout

## Scope and status

An installed Python package can add a camera driver to Physical AI Studio
without adding a React form or a new OpenAPI union member. The plugin provides a
Runtime camera, a Pydantic payload model, and, for hardware discovered by
Studio, a probe. Studio owns the project camera record, the form, camera
claims, and shared transport.

The current Studio stack introduces a local catalog, splits out the built-in
definitions, uses their payload schemas to preserve the existing form, then
loads the definitions from the editable Runtime plugin packages. The first
external packages are **USB/UVC**, **RealSense**, **Basler**, and **IP Camera**.
GenICam retains its schema for existing records but has no catalog builder and
is not available for new cameras. Simulation cameras retain their separate
flow; they are resolved to a stream when the simulated environment runs.

## When a driver appears in the form

The **New camera** form uses two lists. Installing a plugin alone does not make
its hardware driver visible.

1. **Catalog:** Studio calls `GET /api/cameras/catalog`. Each entry has a stable
   `type`, a `display_name`, a `configurable` flag, and a `discoverable` flag.
   An entry is configurable only if it has both a payload model and a builder.
   It is discoverable if it has a probe. Non-configurable entries are never
   offered on the new-camera form.
2. **Detected devices:** Studio calls `GET /api/hardware/cameras`. For a
   discoverable entry, the UI shows the driver only if at least one returned
   device matches the entry's `type`. USB discovery maps Runtime's `uvc` key to
   `usb_camera`; the UI also accepts the legacy `webcam` alias for that type.
   The device picker uses the same device list, filtered by driver, so an
   unrelated camera cannot make a driver appear.

| Driver | When Studio offers it |
| --- | --- |
| USB Camera (`usb_camera`) | The catalog entry is configurable and discovery returns a matching USB camera. |
| Realsense (`realsense`) | The catalog entry is configurable and discovery returns a RealSense device. |
| Basler (`basler`) | The catalog entry is configurable and discovery returns a Basler device. |
| IP Camera (`ipcam`) | Always offered **without a detection requirement** when the IP camera plugin is installed and the existing IP camera feature flag is enabled. The user enters a stream URL; Studio does not scan the network or check that the stream is reachable before offering the driver. |
| GenICam (`genicam`) | Not offered. Its current catalog entry is schema-only. |

The rule generalizes to other plugins: a configurable entry with a probe is
shown only when that probe reports a matching device; a configurable entry
without a probe is a manual configuration option. A device that is plugged in
but not returned as usable does not count. The form uses the default discovery
request; `GET /api/hardware/cameras?all=true` also asks to include devices in
use, which can help diagnose a missing option. Check that the backend can see
the device, that vendor libraries and device permissions are in place, and
that discovery returned a fingerprint. After installing a plugin, restart the
Studio backend so it can load the entry point.

This visibility filter applies to **new** cameras only. Editing a saved camera
looks up its persisted driver even if the device is unplugged or filtered out
of discovery. If the plugin is absent, Studio keeps the saved record and shows
that its integration is unavailable. Reinstalling the plugin restores the
builder without requiring the user to recreate the camera.

For local IP camera testing, enable the Studio `ipcam` extra in the backend,
then set `PUBLIC_ENABLE_IP_CAM=true` for the frontend build or run
`setFeatureFlag('ipcam', true)` in the browser's developer console and reload.

## Plugin contract

The [Studio plugin SDK](plugins/physicalai-studio-plugin/README.md#camera-catalog)
defines the camera catalog API. Robots and cameras share the entry-point group
`physicalai.studio.catalog_plugins`. A distribution may register either type or
both; existing robot-only plugins do not need to change their entry points.

```toml
[project.entry-points."physicalai.studio.catalog_plugins"]
my-camera = "physicalai_my_camera_plugin.studio_catalog:register_physicalai_studio_plugin"
```

```python
from physicalai_studio_plugin import CameraCatalogDefinition, CatalogRegistry


def register_physicalai_studio_plugin(registry: CatalogRegistry) -> None:
    registry.register_camera(
        CameraCatalogDefinition(
            type="my_vendor_camera",
            display_name="My Vendor Camera",
            camera_payload=MyCameraPayload,
            camera_builder=build_my_camera,
            probe=MyCameraProbe(),
        )
    )
```

The `type` is persisted as the camera's `driver`; keep it stable across package
upgrades. A schema-only entry can omit the builder but cannot build a camera.
The browser and database select a registered driver, not a class path or an
arbitrary import target.

### Build without connecting

`BuildCameraCallable` is synchronous and takes one `CatalogCamera` descriptor
containing the type, fingerprint, and validated Pydantic payload. Return a
plain, unconnected `physicalai.capture.Camera` without probing or opening the
device. There is no `CatalogCameraFactory` argument. Decorate the camera class
with `physicalai.config.export_config` so Studio can use
`Config.from_instance()` and wrap the recipe in `SharedCamera`. The Runtime
host consuming that recipe needs the plugin package installed as well.

Camera ownership still uses Studio's matching-settings claims. The current SDK
does not expose exclusive or multi-view claim policies. Add those when a
camera requires them, with tests for conflicts between active holders.

### Probe hardware separately

`CameraProbe` is optional and asynchronous:

- `discover(only_usable=True)` returns `CameraDeviceInfo` entries with stable
  fingerprints and human-readable hardware names. Keep enumeration out of
  import and registration code, and run blocking native SDK work off the
  event loop.
- `query_formats(fingerprint, payload=None)` returns `CameraFormat` entries
  with width, height, and FPS. Grouping by resolution is a Studio API concern.
- `is_online(fingerprint, payload)` checks whether the selected device is
  attached. The SDK supports it, but there is no separate catalog online-status
  HTTP endpoint in this stack.

The Basler probe returns Studio's existing preset profiles until a native,
non-streaming profile API is available. The profiles are not a claim that the
device reported those modes. RealSense still preserves existing color/depth
settings in exported recipes, even though its form does not expose them.

## Schema-driven form

The JSON Schema describes the payload; `x-physicalai-ui` describes what to
render. Studio's **Name** field and the outer record's `driver`, `fingerprint`,
and `hardware_name` remain separate from the vendor payload. Use
`camera_payload_ui(...)` and `camera_field_ui(...)` to declare metadata and
`validate_camera_payload_ui(...)` to check it. Studio also validates UI
metadata during registration.

| UI item | What it does |
| --- | --- |
| `camera_device` | Renders the camera picker and stores the selected fingerprint and hardware name on the outer record. |
| `stream_profile` | Renders Resolution and FPS pickers, disabled until a device is selected. `bind` maps the three profile values to payload fields. `fps_fallback` selects the first or last supported rate if the previous rate is unavailable. |
| `field` | Renders a named payload property. `fingerprint_key` can mirror a manual field into the outer fingerprint. |
| `section`, `info` | Organize controls or display guidance in the schema. |

For USB, RealSense, and Basler the layout shows **Name**, **Camera**,
**Resolution**, and **Frames per second (FPS)**. Internal settings not listed in
the layout stay in the payload and are not rendered as extra inputs. The form
requires a selected hardware profile rather than treating backend resolution
defaults as a user selection.

IP Camera shows **Name** and **Stream URL**. Its schema mirrors the URL into
the fingerprint and seeds `640 × 480 @ 30 FPS` for new forms with
`camera_payload_ui(..., form_defaults=...)`. These form defaults do not change
the Pydantic model's Runtime defaults. Existing saved settings take precedence.

## Studio backend and compatibility

Studio has separate robot and camera registries with a compatible registration
surface. Both can run the same entry points. The camera registry validates the
payload UI metadata, rejects duplicate types, records the owning distribution,
and rolls back a failing entry point's camera registrations without dropping
other plugins. Registration does not enumerate hardware.

The project-camera API keeps special compatibility models for IP Camera,
GenICam, and simulation and uses a generic `DynamicCamera` record for other
plugin types. Studio validates new and updated payloads against the registered
model, while stored records remain readable without their plugin. Preview and
runtime construction require a registered builder. New plugin types do not
require a generated TypeScript union member because the UI fetches their
schemas at runtime.

| Endpoint | Purpose |
| --- | --- |
| `GET /api/cameras/catalog` | Registered definitions and their `configurable`/`discoverable` flags. The built-in form order is preserved. |
| `GET /api/cameras/catalog/{camera_type}/schema` | The registered payload model's JSON Schema, including the form layout. |
| `GET /api/cameras/catalog/{camera_type}/discover` | Devices from one catalog probe, in the hardware picker response shape. Supports `?all=true`. |
| `GET /api/cameras/catalog/{camera_type}/formats` | Profiles from one catalog probe, grouped by resolution. Takes a JSON-encoded `fingerprint` query parameter. |
| `GET /api/hardware/cameras` | Aggregate discovery used by the new-camera form and device picker. Retains the existing Runtime discovery path for built-ins and adds results from other registered probes. A failed external probe does not hide devices from the others. |
| `GET /api/cameras/supported_formats/{driver}` | Profile lookup used by the existing pickers. Preserves legacy results for USB, RealSense, and Basler, and dispatches to the registered probe for other drivers. |

Studio's curated plugin manifest lists camera contributions alongside robot
contributions. Runtime plugin packages own their vendor dependencies, platform
requirements, and driver implementation. Studio loads them in its backend
environment; the current integration branch uses editable packages in the
adjacent Runtime checkout. See the [camera plugin workspace](plugins/cameras/README.md)
for package layout and install guidance.

## Verification and follow-ups

The Studio schema-only change was compared with its parent on **New camera**:
the captured USB, RealSense, and IP forms matched pixel-for-pixel. Basler
visibility was tested with mocked discovery. The external-plugin stack also
tests SDK schema validation, profile selection, hardware-only visibility,
manual IP submission without hardware, discovery and format lookup for
external drivers, and config recipe round trips.

Future work includes integrating Orbbec, ZED SDK, and ZED UVC into the Studio
catalog, documenting and validating their vendor and platform requirements on
target hardware, and adding exclusive or multi-view ownership only where
needed. Until then, keep installed code as the trust boundary, keep credentials
out of logs and transport names, and preserve the persisted camera identifiers.
