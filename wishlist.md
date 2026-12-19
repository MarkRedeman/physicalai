# Maintenance and Feature-Development Wishlist

This list comes from the recent work on the MuJoCo beer-pong scenes, Studio autopilot recording, camera streams, shadows, and viewer updates, plus a review of the repository's current structure and tooling. It is ordered by expected impact: the first section covers changes that make new scenes and integrations safer to add; the rest covers longer-term quality and tooling improvements.

## 1. Make scene capabilities explicit instead of scene-ID checks

Adding `beer_pong_variable` showed how many places encode knowledge about individual scenes:

- `robot.py` contains `sim.scene.scene_id in {"beer_pong", "beer_pong_large", ...}` for leader-target easing.
- `ConveyorAutomation` has growing `if self._beer_pong_task` / `if self._bucket_task` branches for episode preparation, outcomes, deferred removal, and resets.
- `control.py` attaches `BeerPongEpisode` / `BucketSortEpisode` based on task type, while `ConveyorAutomation` also needs to know about those helpers.
- Tests, README tables, Studio catalog expectations, CLI choices (`run_beer_pong_demo.py`), and profile/twin scene lists all duplicate the list of available scene IDs.

**Wish:** give scenes and tasks explicit capabilities and protocols, for example:

- `SceneConfig` flags or capability objects for `autopilot`, `leader_easing`, `between_episodes` lifecycle hooks, `task_kind`, `supports_dynamic_geometry`, `camera_profiles`.
- A `SceneTask` protocol implemented by `BeerPongTask`, `BucketSortTask`, etc., with documented methods for reset, describe, visual revision, episode outcome, and post-episode cleanup.
- Have the CLI, docs, Studio catalog tests, and profile/twin scene lists derive from the registry rather than hand-maintained string lists.

This would remove most of the scattered edits required when another scene is added.

## 2. Replace timer-based episode cleanup with an explicit recording/episode lifecycle

The late-stopping Studio bug and visible cup-removal frame were both symptoms of a weak boundary between simulation state and Studio's episode lifecycle:

- A full viewer rebuild on the table visual change took ~0.55 s, exceeding Studio's fixed 0.5 s follower freshness timeout.
- To keep a scored cup off the recording, `ConveyorAutomation` holds the cup until the next episode begins or until `BEER_PONG_REMOVAL_SETTLE_S` expires. That timer is a proxy for "Studio has finished saving the previous episode."

**Wish:**

- Extend the autopilot protocol (or add a small lifecycle handshake) with an explicit `between_episodes` / `closed` / `saving` signal so a scene knows it can safely change state after the dataset episode closes.
- Move scene cleanup/post-episode work into a first-class hook (`task.on_episode_end(...)`, `task.between_episodes(...)`) instead of plugin-specific timers inside `ConveyorAutomation`.
- Define and test a control-loop timing budget: no synchronous viewer, mesh, or asset work on the simulation tick. Move viewer refreshes and expensive rebuilds to a worker or dirty-queue with coalescing.
- Expose tick duration, camera FPS, last-render/refresh duration, and autopilot episode timing in `/health` or metrics so regressions are visible before they become Studio failures.

## 3. Wrap MuJoCo/Viser rendering behind a maintainable adapter

The camera-stream shadow fix exposed several fragile assumptions:

- Soft shadows depend on a MuJoCo classic-renderer quirk: the shadowless reference pass must keep the shadow pass enabled and move the directional light far away, because disabling shadows drops the shadow-casting directional light from textured surfaces.
- `cameras.py` assumes classic `mujoco.Renderer` internals, face culling/offscreen behavior, and OpenCV for the post-process mask.
- `viewer.py` reaches into `mjviser` private attributes (`_fixed_geom_handles`, `geom_groups_visible`, etc.) and the installed `mjviser` is pinned to a narrow `0.0.x` range because of those internals.
- Table geometry/style changes are pushed through a generic `visual_revision` + `refresh_fixed_geometry` path that rebuilds every fixed-body mesh, even when only two table groups changed.

**Wish:**

- Add a small `RendererBackend`/`ViewerAdapter` boundary with contract tests for the private APIs we rely on.
- Make camera rendering behavior configurable per scene or camera (soft shadows on/off, strength, blur, light handling) and document renderer caveats in one place.
- Keep an option to evaluate MuJoCo's Filament backend when the installed MuJoCo version provides it, while retaining a tested fallback for supported older MuJoCo versions (`>=3.6,<3.17`).
- Support dirty/partial viewer updates (for example, only fixed-body groups whose geometry or material changed) instead of replacing all fixed handles.
- Add headless golden-image/tolerance tests for representative scenes and table styles so shadow/lighting/renderer regressions are caught without relying on manual inspection.

## 4. Add calibration tooling for physically calibrated scenes

Beer pong contains manually measured constants scattered across `beer_pong.py` and `beer_pong_demo.py`:

- Four calibrated release options per rack layout (`swing_time`, `release_time`, `landing_radius`, `landing_angle`).
- Rack layouts with cup positions derived from the throwing geometry.
- Timing constants in `beer_pong_demo.py` and robot pose constants in `beer_pong_demo.py` / `bucket_sort_arms.py`.

When adding the variable-length scene, the team had to reuse the two existing calibrated racks by switching at 1.575 m instead of deriving a smooth rack/throw option for an arbitrary length. An exploratory calibration harness showed that intermediate options are sensitive and discontinuous when naively interpolated.

**Wish:**

- Add a reproducible calibration script (for example `scripts/calibrate_beer_pong.py`) that measures landing positions across target radii and writes/validates calibrated options.
- Support parameterized racks and throws for arbitrary table lengths, with a compact checked-in lookup table and regression tests that run headless games at representative lengths.
- Cover every calibrated preset with at least one full-game CI/smoke test, and make the calibration rationale easy to find next to the constants.
- Generalize the pattern for other physically tuned scenes (bucket sort throw/recovery timings, conveyor placements) so "works in simulation" is reproducible rather than hand-tuned.

## 5. Reduce duplication between scene XML, Python geometry code, and tests

`beer_pong` currently has parallel descriptions of the same world:

- `scene.xml` defines table/legs/lines, cup layout defaults, materials, camera rigs, and assets.
- `beer_pong.py` rewrites table geometry and material IDs by name (`table_top`, `table_leg_*`, `table_line_*`, `table_white`, etc.), repeats constants such as table start, cup radius, height, floor Z, and removed positions.
- Tests and docs repeat scene lists and dimensions; a single new scene required edits in `tests/test_beer_pong.py`, `test_profiles.py`, `test_twins.py`, `test_robot.py`, `test_scene_registry.py`, `test_studio_catalog.py`, README, CHANGELOG, and the demo script.

**Wish:**

- Put scene dimensions/materials/names in one structured source (or generate the XML from Python/`MjSpec` for procedural scenes) and validate that the compiled model matches expected dimensions/materials after reset.
- Add a shared scene metadata table or generator for docs, CLI choices, Studio catalog descriptions, and tests.
- Keep tests focused on behavior and property checks (for example "all scenes listed by the registry appear in the catalog") instead of brittle literal expected lists.

## 6. Make domain randomization explicit, seeded, and reproducible

Scripted scenes use multiple independent random streams:

- `BeerPongTask` uses `self._style_rng` and `self._table_rng` created with `np.random.default_rng()` outside the reset seed, while cup perturbations and ball placement use the passed `rng`.
- This gives desirable variation when a fixed layout seed is used, and it makes every fresh rack change visually, but it also means `--seed` does not reproduce the full scene state.
- Module-scoped test fixtures that share task state plus unseeded style selection produced order-dependent/flaky tests during development.

**Wish:**

- Introduce a scene randomization config/context with explicit streams (layout/ball, visual, table length, object placement), and let callers choose reproducible seeded mode versus forced variation.
- Record the sampled randomization values per episode (seed/values in episode metadata or logs) so recordings can be analyzed or replayed.
- Make tests inject deterministic RNGs/fixtures and avoid module-scoped state coupling; ensure reset/restore helpers explicitly cover all mutable task state.

## 7. Break up large orchestration and task classes

Several central files now carry multiple responsibilities:

- `ConveyorAutomation` combines conveyor logic, bucket-sort episodes, beer-pong episodes, autopilot leader publishing, reset construction, stuck starts, and deferred cup removal.
- `BeerPongTask.evaluate` / `BeerPongTask.__call__` combine scoring, geometry, visual styles, randomization, delayed removal, scoring dwell, and presentation state.
- `ViewerService` combines Viser lifecycle, GUI building, native MuJoCo viewer fallback, scene refreshing, and target-ghost management.
- `MuJoCoRobot` combines simulation stepping, camera/viewer/HTTP services, replay, episode autopilot interaction, and scene loading/switching.

**Wish:**

- Extract scene-specific episode drivers/adapters from `ConveyorAutomation` (e.g., `BeerPongEpisodeDriver`, `BucketSortEpisodeDriver`, generic `AutopilotSession`).
- Split scene XML/model mutation from task state machines, and viewer transport from UI construction.
- Keep high-level orchestrators thin and testable with mocks/fakes; add focused unit tests for each extracted piece.

## 8. Tighten typing and dependency boundaries

- MuJoCo and Viser objects are dynamically typed; source files scatter `# type: ignore`, `# noqa`, and `pyrefly: ignore-errors` suppressions, which makes real type errors easy to miss.
- Several modules use `getattr` on optional scene/task attributes (`visual_revision`, `driven_targets`, etc.) rather than a typed protocol.
- The plugin has its own `pyproject.toml`, while the root `pyproject.toml` configures `ruff`, `pyrefly`, and `mypy` for it; settings such as `target-version = "py311"` and `pyrefly python-version = "3.11"` differ from the plugin's `requires-python = ">=3.12"`.

**Wish:**

- Add lightweight typed wrappers/facades or stubs for the MuJoCo and Viser objects used by the plugin, then enable stricter typing per module instead of per-file global suppressions.
- Define explicit protocols for controls, tasks, scenes, cameras, and viewers.
- Align root/plugin Python/ruff/pyrefly configuration and add package-specific type-check targets in CI/pre-commit.

## 9. Unify tooling versions and test organization

During the recent changes, `uv run ruff` resolved `0.17.7` while `.pre-commit-config.yaml` pinned `v0.15.12`. The two versions disagreed on lint rules (`noqa-comments`) and formatting for existing files, so local `ruff check` could flag files that the configured hook would accept, and `ruff format --check` could propose changes to untouched lines.

Also, repository docs recommend `tests/unit/` and `tests/integration/`, but the MuJoCo plugin has a large flat `tests/` tree with long monolithic files (`test_robot_cameras.py`, `test_beer_pong.py`, `test_services.py`, etc.) and mixed requirements:

- Some tests are pure unit tests; some need real MuJoCo models, LFS assets, or a GL backend; some are opt-in download/smoke tests.
- The full plugin suite runs for several minutes; targeted tests are quick but require knowing which files to select.
- A few tests depend on ordering/shared module state or exact environment details.

**Wish:**

- Pin the same formatter/linter/type-checker versions in `pyproject.toml`, `uv.lock`, and pre-commit (or run pre-commit tools through `uv`), and document one canonical `prek`/`uv` command.
- Reorganize plugin tests into clear fast-unit / model / rendering / integration groups with stable markers, and add a documented fast smoke suite for contributors and CI.
- Add optional CI jobs for headless EGL/OSMesa rendering and slow full-game smoke tests, plus coverage reporting for core modules.
- Keep fixtures isolated (no module-scoped mutable scene state shared across tests).

## 10. Improve documentation structure and discoverability

The MuJoCo plugin README is a large single document mixing:

- User quick-start, CLI flags, Studio integration, camera/viewer instructions, scene catalog, hardware-profile details, and deep implementation/calibration notes.
- Several sections describe timing/rendering/calibration contracts that are easy to miss when changing code.

**Wish:**

- Split operator-facing usage docs from contributor/architecture docs (and keep scene reference tables generated from the registry).
- Add short ADR/design-note files for decisions like soft-shadow post-processing, deferred scored-cup removal, viewer fixed-geometry refresh, and autopilot timing/freshness contracts.
- Add docs checks (broken links, generated scene/CLI tables, example command parsing) to CI.

## 11. Asset, packaging, and offline/compatibility hygiene

- The plugin downloads MuJoCo Menagerie robot models on first use, depends on Git LFS assets for some tests, and uses a generated cup/table asset script.
- Dependencies like `mjviser` are pinned to narrow versions because private APIs are used; MuJoCo is supported across `>=3.6,<3.17` while rendering/features differ across versions.
- `opencv-python-headless` is a runtime dependency even for users who do not need camera-stream post-processing.

**Wish:**

- Add asset manifests/checksums, a prefetch/cache command for CI/offline users, and clear separation of optional rendering/camera dependencies.
- Add a small compatibility matrix job for the lower and upper supported MuJoCo versions (at least import/config/compile/smoke paths).
- Keep generated assets reproducible in CI and document how to regenerate/verify them.

## Suggested order if only a few things are funded

1. Explicit scene/task capability protocols + registry-driven scene lists.
2. Non-blocking viewer/rendering work and explicit Studio episode lifecycle handshake.
3. Calibration script + checked-in tests for every calibrated preset/range.
4. Rendering adapter and golden-image/tolerance tests for camera streams and shadows.
5. Tooling/test-layout cleanup so contributors get fast, deterministic feedback.
