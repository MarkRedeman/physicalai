# Plan: Pluggable MuJoCo Scenes and Autopilot Extensions

## Goal

Make it possible for users and third-party packages to add MuJoCo scenes—and optional scripted autopilot code—without modifying `physicalai-mujoco-plugin` or Physical AI Studio.

Scenes should be discoverable through a stable SDK contract, while the plugin keeps ownership of the simulation host, rendering, robot setup, HTTP/leader/autopilot transport, and lifecycle services. Studio should discover, launch, and record scenes through metadata and generic protocols rather than a hardcoded scene list.

## Current Pain Points

Adding `beer_pong_variable` showed how scenes are still wired into multiple parts of the codebase:

- `src/physicalai_mujoco_plugin/scene_registry.py` hardcodes `_SCENES` and `_RESET_FUNCTIONS` and imports every built-in task/helper.
- `src/physicalai_mujoco_plugin/studio_catalog.py` generates catalog scene lists from hardcoded MuJoCo profiles and static `SimulationLaunch.scenes`.
- `src/physicalai_mujoco_plugin/robot.py` checks literal scene IDs for beer-pong leader easing.
- `src/physicalai_mujoco_plugin/control.py` and `conveyor_automation.py` branch on specific task types (`BeerPongTask`, `BucketSortTask`, `BeerPongEpisode`, etc.).
- Tests, README tables, CLI `--scene` choices, and profile/twin/catalog lists duplicate scene IDs.
- Autopilot transport is mostly generic (`/leader` and `/autopilot/v1` in `physicalai_studio_plugin`), but scene-specific episode logic is closely coupled to the MuJoCo plugin orchestrators.
- Some scene behavior needs a real episode lifecycle handshake (`between_episodes` / episode saved) instead of wall-clock timers such as `BEER_PONG_REMOVAL_SETTLE_S`.

## Target Architecture

Separate three responsibilities:

1. **Simulation host** (engine/plugin owned)
   - MuJoCo stepping, robot composition/binding, camera rendering, viewer, HTTP server.
   - Generic `/leader` and `/autopilot/v1` implementation and the virtual leader.
   - Episode book/liveness, leader publishing, viewer/camera services, scene switching.
   - Invoking scene hooks on resets, visual changes, and episode lifecycle events.
   - Owns reusable MuJoCo helpers: scene composition, overview/front camera layout, robot profiles, capture/render pipeline.

2. **Scene package** (built-in or third-party)
   - Declarative manifest with scene metadata and capabilities.
   - XML/assets, optional layout/camera configuration.
   - Reset/task logic, scoring/outcome evaluation, optional scripted demonstrator/autopilot hooks.
   - Optional custom options schema for episode/task parameters.
   - Does not own HTTP routes, `AutopilotClient`, `EpisodeBook`, or leader transport.

3. **Studio** (dataset/UI/recording side)
   - Discovers scene descriptors from simulation/catalog providers.
   - Launches the selected simulation/scene, shows metadata, supported robots/arms, cameras, and autopilot capability.
   - Records episodes through the existing generic `/autopilot/v1` protocol.
   - Does not hardcode individual scene IDs or task logic.

## Proposed SDK Contracts

Place shared scene/autopilot contracts in a small import-safe SDK module (or extend `physicalai-studio-plugin`/a shared `physicalai.simulation` namespace if broader reuse is desired). Keep manifests lazy so listing scenes does not import MuJoCo, compile models, or download assets.

### Scene manifest/spec

Fields:

- `id`, `display_name`, `description`
- engine and compatibility range (initially MuJoCo version range)
- supported robot profiles / arm counts
- scene XML/assets path (relative to package or scene directory)
- cameras and optional overview/viewer camera defaults
- capability flags:
  - `autopilot`
  - `dynamic_geometry`
  - `leader_easing` (or equivalent throw/phase-sensitive behavior flag)
  - `episode_cleanup` / `between_episodes`
- optional task/episode options schema and metadata
- optional source/trust metadata for Studio display

### Provider and scene hooks

```python
class SceneProvider(Protocol):
    def manifest(self) -> SceneManifest: ...
    def create(self, ctx: SceneContext) -> Scene: ...

class Scene(Protocol):
    def reset(self, model, data, rng, options) -> None: ...
    def describe(self) -> dict[str, object]: ...
    def autopilot(self) -> SceneAutopilot | None: ...
    # optional hooks:
    # on_episode_end(...), between_episodes(...), on_visual_change(...)
```

```python
class SceneAutopilot(Protocol):
    def begin_episode(self, model, data, episode_options) -> None: ...
    def step(self, model, data, dt, *, apply: bool) -> np.ndarray | None: ...
    def evaluate(self, model, data) -> EpisodeOutcome | None: ...
    def instruction(self) -> str | None: ...
    def status(self) -> dict[str, object]: ...
    def reset(self) -> None: ...
```

The host supplies `EpisodeBook`/liveness, leader publishing, `/leader`, `/autopilot/v1`, and standard episode event transitions. Explicit lifecycle notifications should replace plugin-specific cleanup timers:

- `episode_started` / `episode_begun` (if needed)
- `episode_ended(outcome)`
- `episode_saved` / `between_episodes` (safe point to change scene state after Studio closes the dataset episode)
- `scene_reset` / manual changes

### Authoring levels

1. **Declarative scene bundle**
   - Directory with manifest + MJCF XML/assets.
   - Uses generic reset/task primitives where possible (spawn zone, target placement, free-object initialization, simple pick/place/put tasks).
   - No Python required for simple scenes.

2. **Code-backed scene package**
   - Python package exposing a `SceneProvider` entry point.
   - Implements reset/task/scoring and optional demonstrator hooks using helper utilities from the MuJoCo plugin.
   - Built-in scenes become reference implementations of this contract.

## Work Plan

### Phase 0 — Define contracts and prove an external scene

- Define `SceneManifest`, `SceneProvider`, `Scene`, `SceneAutopilot`, `EpisodeOutcome`, and lifecycle event types in an import-safe SDK module.
- Add a tiny example external scene package (outside `physicalai-mujoco-plugin`) that registers a scene through an entry point and provides a simple reset/autopilot hook.
- Add unit tests for manifest validation, lazy discovery, and protocol conformance.
- Document versioning/compatibility rules for the scene SDK.

### Phase 1 — Migrate built-ins and remove scene-name/task-type coupling

- Refactor built-in scene registration (`scene_registry.py`) to use the provider/registry contract internally while keeping the current built-in scene IDs and behavior unchanged.
- Add capability flags/hook metadata to `SceneConfig`/task definitions and replace hardcoded checks:
  - `robot.py`: remove literal beer-pong scene ID set; use capability (`leader_easing`/equivalent).
  - `control.py`: replace `isinstance(task, BeerPongTask/BucketSortTask)` wiring with generic scene/task helpers or capability hooks.
  - `conveyor_automation.py`: split scene-specific episode behavior into adapters (`BeerPongEpisodeDriver`, `BucketSortEpisodeDriver`, generic conveyor driver) and route episode lifecycle through hooks.
  - `beer_pong.py` / `bucket_sort.py`: expose describe/reset/visual revision/episode outcome hooks through the new protocol.
- Move explicit between-episode cleanup into the scene hook called by the host after Studio reports episode closure; remove timing workarounds where possible.
- Update existing tests; keep built-in scene behavior and recordings identical.

### Phase 2 — Dynamic discovery in `physicalai-mujoco-plugin`

- Replace hardcoded `_SCENES`/`_RESET_FUNCTIONS` lookup with a composite registry:
  - built-in provider
  - installed third-party providers discovered via entry point group (for example `physicalai.mujoco.scenes` or shared `physicalai.simulation.scenes`)
  - local user/project scene directories (`--scene-dir`, config/env option)
- Keep discovery metadata lazy and isolate import/parse errors per provider/scene; expose diagnostics instead of crashing all scene listing.
- Add validation/CLI support:
  - list available scenes and sources
  - validate a scene bundle/package (manifest, XML compile, robot compatibility, camera names, hooks)
  - `start --scene <id>` resolves dynamically and reports unknown/incompatible scene errors clearly
  - dynamic `--scene` choices in CLI/help and demo scripts
- Update `studio_catalog.py` so `SimulationLaunch.scenes` is generated from the same registry/provider metadata rather than static lists.
- Add a conformance/test helper so scene authors can run reset/episode/camera/autopilot checks.

### Phase 3 — Studio discovery, launch, and recording integration

- Make Studio’s scene catalog dynamic:
  - short term: `SimulationLaunch` exposes a scene-list provider (or callback) backed by the same provider registry, feeding existing `RobotSimulationSceneResponse`/catalog APIs.
  - longer term: support a simulation manifest endpoint such as `GET /scenes` (and capabilities) for hosts that run separately.
- Extend Studio UI/API to show:
  - built-in vs installed vs local/third-party scene source
  - supported robot profiles/arm counts and compatibility errors
  - available cameras, task summary, and autopilot capability
- Extend plugin/scene package management:
  - support installing scene packages from PyPI/local wheel/path or registering local scene directories.
  - surface explicit trust confirmation for executable Python scene packages.
  - allow scene refresh/reload or clear restart guidance; at minimum validate and report metadata errors cleanly.
- Keep Studio recording generic:
  - continue using `/leader` and `/autopilot/v1`; standard MuJoCo virtual leader should work for user scenes without custom `AutopilotSpec`.
  - use scene capability metadata for automatic recording availability and task/options presentation.
  - adopt the explicit episode-saved/between-episodes lifecycle signal instead of fixed timing assumptions.
- Update Studio environment creation/launch payloads to pass scene source/config where needed while preserving existing local launch behavior.

### Phase 4 — Author experience, docs, and rollout

- Publish a scene-authoring guide covering:
  - manifest schema and validation
  - scene lifecycle and autopilot hooks
  - reusable MuJoCo helpers (composition, camera rigs, rendering, episode helpers)
  - local development workflow and packaging/installation
- Add a `scene init` and `scene test`/`validate` workflow with a minimal template (declarative and code-backed variants).
- Document compatibility/version policy and deprecation path for older scene APIs.
- Run built-in and example scenes through the same conformance tests in CI.
- Remove obsolete scene-name lists from docs/tests/scripts once derived listings are solid.

## Testing Strategy

- **SDK unit tests:** manifest schema, lazy loading, entry-point discovery, invalid manifests/providers.
- **Plugin tests:** registry composition (built-ins + external + local), CLI scene resolution, validation messages, provider import failure isolation.
- **Scene conformance kit:** reset determinism, robot/profile compatibility, camera existence, episode start/end/between-episode ordering, autopilot now-and-then leader samples.
- **Existing regression suite:** all current built-in scenes and Studio autopilot recording tests remain green; add at least one external example scene test installed/tested from outside the plugin source tree.
- **Studio tests:** dynamic scene catalog, source/error display, installation/refresh flows, recording a scene provided through a third-party provider.
- **Performance checks:** scene listing must not load MuJoCo models; listing latency and control-loop tick budgets stay within documented limits.

## Risks and Guardrails

- **Third-party code is trusted code:** Python scene packages execute inside the simulation host. Require explicit installation/trust and never auto-install arbitrary packages. Keep manifests/secrets out of untrusted fields.
- **Contract stability:** version the scene SDK protocol (similar to `AUTOPILOT_PROTOCOL = 1`) and publish a compatibility matrix with the MuJoCo plugin and Studio.
- **No behavior regressions:** migrate built-ins behind the new contract before removing old paths; keep existing scene IDs, camera names, dataset feature expectations, and autopilot behavior stable.
- **Keep engine boundaries clean:** Studio must not import MuJoCo or execute scene logic; the MuJoCo host owns engine-specific helpers and scene lifecycle.
- **Avoid over-generalizing:** declarative scenes should stay simple; code hooks should be the escape hatch for specialized physics/calibration/autopilot. Do not force all scenes through the same geometry/task model.
- **Discovery performance/isolation:** provider manifests should be cheap JSON/static metadata; one broken third-party scene must not prevent built-in scenes from loading or starting.

## Open Decisions

- Exact SDK/package location: extend `physicalai-studio-plugin`, add a shared `physicalai.simulation` SDK package, or start in `physicalai-mujoco-plugin` and move later.
- Entry-point group naming and whether Studio and the MuJoCo host share one provider protocol for non-MuJoCo engines.
- Local scene directory location/default search order and whether scene bundles can be installed directly from Studio UI or only via CLI/plugin manager.
- Whether generated/derived scene docs and catalog test expectations should be fully generated or only asserted from registry metadata.
- Final episode lifecycle protocol shape (`between_episodes` request/ack, episode saved event, or host-managed cleanup callback) and backwards compatibility with Studio versions speaking `/autopilot/v1` only.
