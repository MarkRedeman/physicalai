# Beer pong: sim-to-real deployment guide

This guide describes how to reproduce the simulated `beer_pong` cell in the physical world, calibrate the robot and cameras, record useful training data, and deploy or fine-tune a policy trained on the MuJoCo beer-pong scenes.

The reference setup is **one table-mounted Seeed reBot B601-RS**, the **`beer_pong` / `beer_pong_bounce` / `beer_pong_large` / `beer_pong_variable`** scenes, **ten BPONG-style 16 oz cups**, and a **40 mm orange ping-pong ball**.

`beer_pong_bounce` uses the same variable `1450–1700 mm` table range as `beer_pong_variable`, but scores only when the ball bounces exactly once on the table before entering a cup; use it when training or evaluating a one-bounce policy in the same physical cell.

![Dimensioned top and side views of the beer-pong setup](beer-pong-sim-to-real.svg)

All coordinates below are in millimetres in the simulation world frame unless stated otherwise. The origin is the centre of the robot base on the tabletop plane.

> **Status:** this is an installation and calibration target, not a hardware-validated procedure. The simulation has not validated the complete physical cell, the real camera extrinsics, the wrist-camera mount side, or policy success on hardware. The reBot B601 joint frame and gripper convention were checked against a real B601-RS driver, and the throw was calibrated in simulation at 50 Hz, but the physical throw still needs commissioning. Verify each item on your own hardware before enabling motion.

## At a glance

| Item                    | Target                                                                    |
| ----------------------- | ------------------------------------------------------------------------- |
| Robot                   | Seeed reBot B601-RS, single arm, table-mounted                            |
| Robot base              | `(0, 0, 0)` on tabletop, facing `+X`                                      |
| Table top               | `610 mm` wide (`Y = ±305`), `30 mm` thick, top at `Z = 0`                 |
| Table height            | `750 mm` above floor in the simulation                                    |
| Near table edge         | `X = −200 mm`, `200 mm` behind the base                                   |
| Practice table          | `1450 mm` long, far edge `X = +1250 mm`                                   |
| Large table             | `1700 mm` long, far edge `X = +1500 mm`                                   |
| Variable scene          | Fresh rack randomizes table length between `1450` and `1700 mm`           |
| Cup                     | BPONG-style 16 oz, top OD `92.1 mm`, base OD `57.2 mm`, height `117.5 mm` |
| Cup fill                | Water surface `62 mm` above the base; filled mass `212 g`                 |
| Ball                    | Ø`40 mm`, `2.7 g`, thin-shell ping-pong ball, orange                      |
| Ball spawn              | `X = 220–360 mm`, `Y = ±150 mm`, on the table                             |
| Racks                   | 10 cups in 1-2-3-4 rows, `65 mm` lateral steps, `±4 mm` reset jitter      |
| Default overview camera | Optical centre `(−280, −420, +1350)`, vfov `54°`                          |
| Optional cup camera     | Optical centre `(+1620, +380, +680)`, vfov `45°`                          |
| Wrist camera            | Simulated RealSense D405 on `link6`, vfov `58°`                           |
| Streams                 | `640×480` at `30 fps`                                                     |

## Reference frame and dimensions

### Coordinate conventions

Measure from the **centre of the reBot base on the tabletop plane**, not from a table corner, robot housing edge, or tripod foot.

- **Origin `(0, 0, 0)`:** robot base centre where it meets the tabletop.
- **`+X`:** toward the cups, along the table centreline.
- **`+Y`:** the robot's left when looking into the work area from behind the robot.
- **`+Z`:** vertically upward; the tabletop plane is `Z = 0`, and the floor is `Z = −750 mm`.

Mark the origin and the `+X` / `+Y` axes on the table before mounting anything. Camera calibration, rack placement, ball placement, and evaluation all refer to this single frame.

The scene XML comment calls the overview camera corner "near-left". In the robot frame the camera's actual coordinates are at **negative `Y`**, which is the robot's right when facing `+X`. Use the coordinates and the calibrated transform, not the comment's label.

### Table

The scene models the table as a `610 × L × 30 mm` box with the top surface at `Z = 0`:

| Scene                | Table length                         | Near edge     | Far edge            | Rack used                                                  |
| -------------------- | ------------------------------------ | ------------- | ------------------- | ---------------------------------------------------------- |
| `beer_pong`          | `1450 mm`                            | `X = −200 mm` | `X = +1250 mm`      | Practice rack                                              |
| `beer_pong_bounce`   | Random `1450–1700 mm` per fresh rack | `X = −200 mm` | `X = −200 + length` | Practice up to `1575 mm`; large above, one bounce required |
| `beer_pong_large`    | `1700 mm`                            | `X = −200 mm` | `X = +1500 mm`      | Large rack                                                 |
| `beer_pong_variable` | Random `1450–1700 mm` per fresh rack | `X = −200 mm` | `X = −200 + length` | Practice up to `1575 mm`; large above                      |

Other details:

- Width is fixed at `610 mm`, so `Y = −305 … +305 mm`.
- Top thickness is `30 mm`; tabletop bottom is `Z = −30 mm`.
- Table legs are `50 × 50 mm` posts. Their centres are `60 mm` in from each end and at `Y = ±245 mm`; they run from the tabletop down to `Z = −750 mm`.
- The simulated floor is `750 mm` below the tabletop. Measure your real table height and use the measured value; the tabletop remains the `Z = 0` reference for everything mounted on or above it.
- Painted boundary lines are visual only and have no collision. They are `10 mm` wide and sit roughly `15–20 mm` inside the table edges. The theme can be **blue**, **white**, or **wood**; the variable scene changes style between racks. A table with a different colour or highly reflective finish is a visual domain gap; match the surface or collect real fine-tuning data.
- Cup positions are defined relative to the tabletop frame, not relative to the table's far edge. If you lengthen or shorten the table, verify the leg/far-edge extension and rack coordinates rather than scaling the cups with the table.
- In `beer_pong_variable`, the table length and rack preset change only on a **fresh rack** reset, not between single throws on the same rack.

### Robot

The scene mounts one **reBot B601-RS** at the origin, facing `+X`:

| Property            | Simulation value                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------- |
| Base pose           | `(0, 0, 0)`, yaw `0°` facing `+X`                                                                 |
| Joint channels      | `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_yaw`, `wrist_roll`, `gripper` |
| Public units        | Degrees for joints and gripper                                                                    |
| Shoulder pan range  | `−145 … +145°`                                                                                    |
| Shoulder lift range | `−170 … 0°`                                                                                       |
| Elbow flex          | Model `−180 … 0°`; driver allows down to `−200°`                                                  |
| Wrist flex          | `−90 … +80°`                                                                                      |
| Wrist yaw           | Model about `±89.95°`; driver `−90 … +90°`                                                        |
| Wrist roll          | `−90 … +90°`                                                                                      |
| Gripper             | `−270°` fully open to `0°` fully closed                                                           |
| Fingers             | Two fingers, `0–50 mm` each, `100 mm` full opening                                                |
| Home pose           | `0, −50, −60.7, 75.7, 0, 0°`, gripper open at `−270°`                                             |
| Tool point          | `163 mm` along `link6` from the wrist, between the finger tips                                    |
| Arm reach           | `0.544 m` from the base                                                                           |

The elbow's driver and model limits differ by `20°`. Keep commanded poses away from the `−180 … −200°` region unless you have verified the real arm's clearance and the controller's limit handling. The throw only needs the calibrated subset of the reachable workspace used by the demonstrator.

Dynamics and controller details that matter for sim-to-real:

- Control loop: **50 Hz** (`dt = 0.02 s`, 40 physics substeps per control tick in the simulation).
- Physics timestep: `0.0005 s` (`implicitfast`), elliptic friction cone, 100 solver iterations.
- MIT position gains per joint (`N·m/rad`): `kp = [50, 150, 150, 50, 50, 50]`.
- MIT damping per joint (`N·m·s/rad`): `kd = [3, 10, 10, 5, 4, 4]`.
- Coulomb joint friction (`N·m`): `[0.2, 0.5, 0.5, 0.3, 0.2, 0.2]`; joint damping `0.05 N·m·s/rad`; gravity compensation is enabled.
- The simulation does **not** model the driver's `0.3` velocity feedforward, so the simulated arm can lag a moving target more than the real arm. Real overshoot, servo deadband, friction, and cable loads also differ.

The scripted demonstrator in the simulation uses:

- Grasp TCP at `Z = 0.012 m` (the pads straddle the ball just below its equator; ball centre is at `Z = 0.020 m`).
- Pre-grasp TCP at `Z = 0.060 m`; lift TCP at `Z = 0.075 m`.
- Gripper per-finger opening `0.050 m` open and `0.019 m` on the ball (about `2 mm` total squeeze).
- Phase times: settle `0.40 s`, approach `0.90 s`, descend `0.36 s`, close `0.30 s`, grasp hold `0.16 s`, lift `0.60 s`, wind-up `1.20 s`, wind-up hold `0.40 s`, follow-through up to `5.0 s`, return home `1.50 s`, reset delay `0.60 s`.
- Maximum `40` throws before the scripted demonstrator gives up on a stuck rack.

These timings are calibrations for the simulated MIT servos. On real hardware, verify the grasp height and release timing before assuming the same swing works.

### Cups

The cup is a BPONG-style 16 oz tapered plastic cup filled with water:

| Property               | Value                                  |
| ---------------------- | -------------------------------------- |
| Outer top diameter     | `92.1 mm` (`r = 46.05 mm`)             |
| Outer base diameter    | `57.2 mm` (`r = 28.6 mm`)              |
| Height                 | `117.5 mm`                             |
| Wall thickness         | `1.5 mm`                               |
| Inner top radius       | `44.55 mm`                             |
| Inner base radius      | `27.1 mm`                              |
| Interior floor         | `5 mm` above the cup base              |
| Water surface height   | `62 mm` above the cup base             |
| Filled mass            | `212 g`                                |
| Reset position jitter  | Up to `±4 mm` in `X` and `Y` per reset |
| Minimum centre spacing | `93.1 mm`                              |

The simulation collision model is a compound of 20 thin wall boxes, a bottom cylinder, and a damped water-surface disk at `Z = 62 mm`. Use the same cup geometry, fill level, and approximate total mass as the simulation. The flat blue simulated water surface is not a fluid simulation: real water splashes, wets the ball, and lets the ball sink deeper, so expect a contact/appearance gap.

### Racks

Both racks are 1-2-3-4 pyramids with `65 mm` lateral spacing. Coordinates are nominal cup centres in millimetres relative to the robot base; each reset adds up to `±4 mm` jitter in both axes while rejecting overlapping cups.

| Row | Practice rack `(X, Y)`                                                       | Large rack `(X, Y)`                                                          |
| --- | ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| 1   | `(791.0, 0)`                                                                 | `(874.8, 0)`                                                                 |
| 2   | `(872.4, ±65.0)`                                                             | `(968.0, ±65.0)`                                                             |
| 3   | `(955.0, −130.0)`, `(955.0, 0)`, `(955.0, +130.0)`                           | `(1137.5, −130.0)`, `(1137.5, 0)`, `(1137.5, +130.0)`                        |
| 4   | `(1050.9, −195.0)`, `(1050.9, −65.0)`, `(1050.9, +65.0)`, `(1050.9, +195.0)` | `(1238.5, −195.0)`, `(1238.5, −65.0)`, `(1238.5, +65.0)`, `(1238.5, +195.0)` |

The practice rows are about `0.79`, `0.87`, `0.96`, and `1.05–1.07 m` from the base; the large rows are about `0.87`, `0.97`, `1.14`, and `1.24–1.25 m` from the base. The table extends beyond the last row to leave room for misses and for the optional cup camera.

### Ball

| Property          | Value                                                        |
| ----------------- | ------------------------------------------------------------ |
| Diameter / radius | `40 mm` / `20 mm`                                            |
| Mass              | `2.7 g`                                                      |
| Inertia           | Thin-shell sphere, `7.2 × 10⁻⁷ kg·m²` about each axis        |
| Appearance        | Orange plastic; friction `0.9 0.01 0.0001`                   |
| Spawn rectangle   | `X = 220–360 mm`, `Y = −150 … +150 mm`                       |
| Spawn clearance   | At least `80 mm` horizontally from any cup wall              |
| Spawn height      | `0.5 mm` drop above the table                                |
| Table rebound     | Simulation test target about `0.8` restitution (`0.65–0.95`) |

The ball spawn rectangle was chosen so the B601 can grasp it. Keep real ball placement inside this rectangle and away from cups. The simulated ball has no aerodynamic or spin-dependent drag model; short throws reduce, but do not eliminate, real-world Magnus and drag effects.

### Scoring and episode semantics

A throw scores when the ball passes down through a cup's rim, enters the cup, stays inside, and comes to rest:

- Rim entry: the crossing point at the rim must be within `inner_top_radius − ball_radius + 3 mm` (`44.55 − 20 + 3 = 27.55 mm` radius). In `beer_pong_bounce`, the ball must also bounce exactly once on the table before that rim crossing; direct entries and entries after two or more table bounces do not score.
- Rest: linear speed `≤ 0.08 m/s` and angular speed `≤ 5 rad/s`, while not touching the robot.
- Dwell: the ball must remain inside and at rest for **`1.5 s`**.
- The scored cup and ball stay visible for the rest of a Studio autopilot episode and are removed between episodes. A miss ends the episode as `failure`, so Studio discards it.
- **One Studio episode is one throw**, not one full rack. A ten-cup rack needs **10 successful throws**, and the scripted simulation typically finishes a practice rack in about `11–14` throws (a calibration run completed the large-table rack in `11`). The next fresh rack reset after all ten cups are gone.
- A game is complete when all ten cups are removed. Normal scene reset puts out a fresh rack; do not confuse a fresh rack with a new throw within the same rack.

## Cameras and calibration targets

All camera streams are rendered at **`640×480`, `30 fps`** by default and served as MJPEG at `http://<host>:<port>/cameras/<name>/mjpeg` and single JPEG snapshots at `/cameras/<name>/frame.jpg`. For the default reBot setup, the streamed cameras are **`wrist`** and **`overview`** (plus `chase` if the model has one). The scene XML also defines a **`cup`** camera, but it is not in the default stream list; add it explicitly to the camera list if your dataset includes it, and keep the camera set fixed between recording and deployment.

The simulation renders a pinhole camera with no lens distortion. Real cameras have measured intrinsics, distortion, and rolling-shutter/latency behavior. Match resolution, aspect ratio, crop/resize, FOV, and preprocessing rather than assuming nominal FOV is calibration.

### Default overview camera (corner view)

This is the scene's built-in `overview` camera and the default `shoulder` style in the CLI/viewer. It is the recommended camera for the main policy stream.

| Parameter                                     | Value                                                        |
| --------------------------------------------- | ------------------------------------------------------------ |
| Optical centre in base/table frame            | `(−280, −420, +1350) mm`                                     |
| Height above floor (at `750 mm` table height) | `2100 mm`                                                    |
| `xyaxes` in MuJoCo                            | `0.476624 −0.879107 0.000000` / `0.763023 0.413687 0.496647` |
| Viewing direction (optical axis, `−z_cam`)    | `(0.436606, 0.236714, −0.867952)`                            |
| Image up (`+y_cam`)                           | `(0.763023, 0.413687, 0.496647)`                             |
| Image right (`+x_cam`)                        | `(0.476624, −0.879107, 0.000000)`                            |
| Vertical FOV                                  | `54°`                                                        |
| Horizontal FOV at `4:3`                       | About `68.4°`                                                |
| Downward tilt from horizontal                 | About `60.2°`                                                |
| Aim point used by the viewer                  | `(550, 30, −300) mm`                                         |
| Axis crossing of tabletop `Z = 0`             | About `(+399, −52, 0) mm`                                    |
| Roll                                          | Zero                                                         |

The viewer's aim point is **300 mm below the tabletop plane**, under the table. For an initial physical aim, you can put a temporary marker at the optical axis's tabletop intersection, about `(400, −50, 0) mm`, with the camera optical centre at the listed height. That gets roll, yaw, and tilt close; use calibration for the actual pose. Do not aim at `(550, 30, 0)` on the tabletop, which tilts the view upward relative to the simulation.

Placement notes:

- The camera optical centre is `80 mm` behind the near table edge in `X` and `115 mm` outside the `−Y` side edge.
- Its horizontal distance from the robot base is `sqrt(280² + 420²) ≈ 505 mm`, close to the arm's `544 mm` reach. Use a rigid tripod or table-clamped post outside the arm's swept volume, with locking joints, cable strain relief, and no loose cables near the swing. Keep the camera and mount clear of the ball's thrown arc and of people.
- `1350 mm` is the **optical centre height above the tabletop**, not a mast cut length. If the table is `750 mm` high, the optical centre is `2100 mm` above the floor. Subtract the tripod head/clamp-to-sensor offset when setting the mast, and measure the sensor's horizontal offset from the mounting screw.
- Level the image (zero roll). Match the simulated camera's orientation using the viewing direction and `xyaxes` above, or by solving extrinsics against known tabletop points.

Optional `--overview front` style:

The scene registry also supports a front overview that looks back toward the robot from beyond the far end of the table. It moves the `overview` camera; it is a different dataset view from the corner camera. If you use it, match the physical front camera to the same style and never mix styles in one dataset.

| Scene                | Front distance | Aim `(X, Y, Z)` | Elevation | Resulting eye `(X, Y, Z)` |
| -------------------- | -------------- | --------------- | --------- | ------------------------- |
| `beer_pong`          | `1800 mm`      | `(450, 0, 120)` | `38°`     | `(1868, 0, 1228) mm`      |
| `beer_pong_large`    | `2150 mm`      | `(550, 0, 120)` | `38°`     | `(2244, 0, 1444) mm`      |
| `beer_pong_variable` | `1980 mm`      | `(500, 0, 120)` | `38°`     | `(2060, 0, 1339) mm`      |

### Optional cup camera

The scene XML includes a fixed close-up camera of the ten-cup rack from the far side of the table:

| Parameter                  | Value                                                          |
| -------------------------- | -------------------------------------------------------------- |
| Optical centre             | `(+1620, +380, +680) mm`                                       |
| `xyaxes`                   | `−0.482406 0.875948 0.000000` / `−0.547108 −0.301306 0.780953` |
| Viewing direction          | `(−0.684074, −0.376736, −0.624590)`                            |
| Aim point (from direction) | About `(936, 3, 55) mm`                                        |
| Vertical FOV               | `45°`                                                          |

It is outside the far `+Y` corner, looking back along the table toward the rack. Use it only if your dataset explicitly includes a `cup` camera; it is not streamed by default. Calibrate and lock it like a fixed camera, and do not change its key between recording and deployment.

### Wrist camera (simulated D405)

The reBot profile places a simulated Intel RealSense D405 on Seeed's printed mount (`D405_305_Mount.step`) on `link6`:

| Parameter      | Simulation value                                                                                                                                   |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| Body           | `link6`                                                                                                                                            |
| Local position | `(0.10414, 0, 0.03915) m`                                                                                                                          |
| Mount geometry | `104.14 mm` off the wrist-roll axis (`link6 +x`), `39.15 mm` along `link6 +z`                                                                      |
| Orientation    | D405 front face centre; looks along `(−0.5, 0, 0.866)` in `link6` toward the axis and fingers; image up along `(0.866, 0, 0.5)`, x axis `link6 +y` |
| Mount tilt     | `30°` toward the roll axis                                                                                                                         |
| Vertical FOV   | `58°`                                                                                                                                              |
| Mount clamp    | `57.3 mm` bore on the `57–60 mm` gripper-housing neck, after the wrist-roll joint                                                                  |
| Mount side     | **Assumed** at `link6 +x` in the simulation                                                                                                        |

The camera rolls with the gripper because it sits after the wrist-roll joint. On the real arm, verify which side of the gripper the printed mount faces using the joint signs and a physical check; the simulated side is symmetric/assumed. If the real mount is on the opposite side, update the profile/camera transform rather than silently mirroring the image, and collect fine-tuning data with the corrected view.

The real D405 has its own factory/USB calibration (`fx`, `fy`, `ppx`, `ppy`, distortion) and may expose a different default resolution/aspect ratio. Use its measured intrinsics and match the simulated `640×480` pinhole framing and preprocessing. Perform a hand-eye calibration for `T_link6_camera` (or `T_tcp_camera`) over multiple arm poses, including the home, grasp, and release regions, and verify the transform against the mount CAD geometry.

### Camera calibration procedure

1. **Record the simulated poses.** Save the `xyaxes`/eye values above and the expected camera matrices. If you change the scene XML or front style, record the new values as the target.
2. **Match stream settings.** Set the real camera to `640×480`, `30 fps` if the sensor supports it, with fixed focus, exposure, white balance, and gain. Disable auto-exposure and auto-white-balance drift. Use the same frame rate, colour format, resizing, and crop in recording and deployment.
3. **Measure intrinsics.** Read the RealSense/OpenCV intrinsics and distortion from the camera SDK and verify them with a checkerboard or ArUco calibration at the working distances. If the real camera cannot match `54°` vertical FOV at `4:3`, either choose a lens/crop that does or update the simulated camera and retrain; do not assume the nominal FOV is sufficient.
4. **Calibrate overview extrinsics.** Put a calibration board flat on the tabletop or at known heights at several known `(X, Y, Z)` positions in the robot/table frame. Capture images and solve for the camera-to-base transform. In OpenCV, `solvePnP` returns `x_right, y_down, z_forward`; convert to MuJoCo's `x_right, y_up, z_backward` camera convention before comparing. Check reprojection error (aim for about `1 px`, accept `< 2 px` only with a known reason) and compare the recovered eye/axes with the target pose.
5. **Calibrate the wrist camera.** Mount a small checkerboard in the robot workspace, move the arm through at least 10–20 diverse poses (vary wrist roll, yaw, tilt, and distance), and solve the eye-in-hand transform. Verify the recovered camera origin and optical axis against the `link6` transform and printed mount. Re-check at the grasp and release poses.
6. **Calibrate the optional cup camera** the same way if used. For the fixed front/overview styles, calibrate the actual physical style you will deploy.
7. **Validate with projected landmarks.** Overlay the simulated projection of the base origin, table corners, cup rims, ball spawn corners, and rack row centres onto real frames. Check alignment across the full image, not just at the centre. Re-project the calibrated 3D points and inspect residual trends (e.g., a wrong focal length or lens distortion shows up at the edges). Store the calibration files/version with the dataset and model.
8. **Check timing.** Measure camera frame timestamps and end-to-end latency to the policy/recorder. The simulation renders on its own thread and serves `30 fps`; real cameras, USB, and Studio may add latency. Keep the same camera-to-action timing assumptions in data collection and deployment.

## Lighting, appearance, and domain gaps

The simulation uses three lights plus a low camera-side headlight:

- **Key light:** directional, position `(−0.175, +0.700, 3.357) m`, direction `(0.2, −0.2, −0.959166)` (travels toward `+X, −Y`, downward), warm-white diffuse `(0.85, 0.84, 0.80)`, casts soft shadows. It is above and behind the robot on the `+Y` side.
- **Fill light:** positional at `(1.0, 1.0, 3.5) m`, direction `(−0.227, −0.227, −0.947)`, cutoff `25`, cool diffuse `(0.28, 0.30, 0.33)`, no shadows.
- **Rim light:** positional at `(0.6, −1.5, 2.5) m`, direction `(−0.20, 0.45, −0.87)`, cutoff `30`, diffuse `(0.18, 0.20, 0.24)`, no shadows.
- **Headlight/ambient:** diffuse `0.10`, specular `0.06`, ambient `0.24`.
- **Shadow settings:** `shadowclip = 0.5`, `8192` shadow map, 8 offset samples, with a soft-shadow post-process for camera streams and recordings.

To reduce the lighting gap:

- Use a large, diffuse overhead key from above/behind the robot's `+Y` side, a weaker fill from the far side, and a soft rim light. Avoid direct sun, hard single-point shadows, flickering mains/fluorescent sources, and strong coloured lighting.
- Use matte neutral floor/background surfaces around the table and remove moving clutter, people, chairs, and bright reflections from the camera view. If the overview view sees the floor and wall, make them as plain as the simulated floor/background.
- Lock exposure and white balance across the whole dataset and deployment. Check that the camera's auto-gain does not change when a person or the arm enters the frame.
- Match the table style you train on. The simulation randomizes **blue**, **white**, and **textured wood** tops with painted boundary lines. If you use only one real table style, either pin the simulated style during training or include enough real data for that look.
- Match object appearance where practical: opaque red BPONG-style cups, orange `40 mm` ball, and a blue-tinted/matte water surface at `62 mm`. Real clear water reflects the room and cup walls; blue-tinted water or a matte blue insert at the same level can reduce the appearance gap while preserving ball damping, provided the ball still enters and settles similarly. Do not change the cup geometry or fill mass just to improve appearance.
- Watch material/contact differences: simulated red plastic, water, and ball have fixed specular/shininess values; real cups are often translucent, printed, or glossy. Small logos or ridges can shift both vision features and rim contact.

Other important gaps to test explicitly:

| Gap            | Simulation                                                    | Real world                                                                                    |
| -------------- | ------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| Ball drag/spin | No aerodynamic drag or Magnus model                           | Drag and spin-curved trajectories over `1.0–1.5 m`                                            |
| Water          | Flat damped disk at `62 mm`                                   | Free surface, splash, wet ball, sinking/bouncing                                              |
| Cup compliance | Rigid wall boxes + bottom + water disk                        | Flexible thin plastic, rim deformation, tipping/rolling                                       |
| Table          | Rigid, flat, fixed friction `0.6`                             | Flex, seams, dust, humidity, different friction                                               |
| Robot control  | MIT law at 50 Hz, gravity comp, no `0.3` velocity feedforward | Driver feedforward, latency, backlash, belt/gear compliance, cable drag, gripper pad friction |
| Cameras        | Distortion-free pinhole render, fixed pose/lighting           | Lens distortion, rolling shutter, noise, auto-exposure risk, mount flex, cable tug            |
| Wrist mount    | Side assumed at `link6 +x`                                    | Verify printed mount orientation and actual hand-eye transform                                |
| Rack           | Exact rows + `±4 mm` jitter, minimum `93.1 mm` spacing        | Measure your cups; template/jig and real jitter may differ                                    |

## Physical setup: step-by-step

Complete the phases in order. Do not enable arm motion until the mechanical and safety checks are done.

### Phase 1 — Cell, table, and robot mount

1. **Clear and mark the cell.** Remove unrelated objects from the table and floor. Mark an exclusion zone around the robot's full swing, the thrown-ball path, and the camera tripod/post. Keep people, chairs, and loose cables outside the swing. Provide eye protection for anyone near the throw area and keep a first-aid/cleanup kit for water spills.
2. **Verify emergency stop and power isolation.** Locate and test the robot's E-stop, brake/disable, and power disconnect before mounting or moving anything. Make sure the E-stop is reachable from the operator position without reaching across the arm.
3. **Stabilize the table.** Anchor or brace the table so throws cannot slide it or rock it. Level the top; measure the real top surface height and flatness with a level/straightedge. Use the measured tabletop as `Z = 0`; if the table is not `750 mm` high, keep that height in your notes and update any floor-referenced documentation, not the tabletop frame.
4. **Choose the table length and finish.** For first commissioning, use the `1450 mm` practice table (`X = −200 … +1250`) because its rack is closer. For large-table work, use `1700 mm` (`X = −200 … +1500`); for final validation, use `beer_pong_variable` (random length `1450–1700 mm`). Paint or tape the boundary lines and match the chosen blue/white/wood style, or record the real style for fine-tuning.
5. **Mount the robot base at the origin.** Place the B601 base centre at `(0, 0, 0)` on the tabletop, aligned with the table centreline `Y = 0`, facing exactly `+X`. The near table edge is at `X = −200 mm` (`200 mm` behind the base). Use a fixture/squaring gauge or laser to remove yaw error; tighten the base mounting bolts and check there is no flex under load. Confirm that the base and arm clear the table edge, mounting clamps, and all cables.
6. **Mark axes and reference points.** Mark `+X` along the centreline toward the cups, `+Y` to the robot's left, and the origin at the base centre. Mark the near edge, the practice/large far edges, and the rack/ball-spawn reference tape. Photograph the final cell layout with the axes visible.
7. **Check workspace and camera clearances.** Move the arm slowly by hand (motors disabled or in a safe low-torque mode per the manufacturer's procedure) through the home, grasp, wind-up, release, and return regions. Keep the overview tripod/post outside the swept volume and outside the throw arc. Verify the optional cup camera and wrist cable service loop clear all joints and cups.

### Phase 2 — Cups, ball, fill, and rack

1. **Measure the real cups.** Using calipers, measure top outer diameter, base outer diameter, overall height, and wall thickness on several cups from the batch. Confirm they match the target dimensions within your tolerance (`92.1 / 57.2 / 117.5 / 1.5 mm`). Reject cracked, warped, or mismatched cups. If the real cups differ systematically, update the simulated cup model and collect corresponding fine-tuning data.
2. **Measure the ball.** Verify diameter `40 mm`, mass about `2.7 g`, and orange colour. Check roundness by rolling/visual inspection; discard dented or cracked balls. Use a consistent ball batch for recording and deployment; ball wear changes bounce and grip.
3. **Fill cups consistently.** Fill each cup with water to **`62 mm`** above the base, or to a **total filled mass of about `212 g`** including the cup. Use a scale and a depth gauge/marking jig; the tapered cup makes a volume estimate less reliable than mass/level checks. Use room-temperature water; optional blue dye or a matte blue insert at the same level can better match the simulated water surface, but keep the fill level and mass unchanged. Wipe spills and top up between throws.
4. **Build rack templates/jigs.** Mark the practice rack rows `(791.0, 872.4, 955.0, 1050.9 mm)` and large rack rows `(874.8, 968.0, 1137.5, 1238.5 mm)` with `Y` offsets `0, ±65, ±130, ±195 mm`. Use a thin template that does not touch the cups during scoring or leave visible fiducials in the camera view. Place cups at nominal centres with the simulated `±4 mm` reset jitter if you want to match the distribution; maintain at least `93.1 mm` centre spacing. For the variable scene, build an adjustable far-end extension/rack jig for the `1450–1700 mm` range.
5. **Set the ball spawn zone.** Mark the spawn rectangle `X = 220–360 mm`, `Y = ±150 mm` and verify grasp reachability. Leave at least `80 mm` horizontal clearance from every cup outer wall. Place the ball gently on the table inside the rectangle (the simulated drop is only `0.5 mm`), randomized across the zone during data collection.

### Phase 3 — Overview lighting and cameras

1. **Set up lighting and background.** Install a diffuse overhead key light above/behind the robot's `+Y` side, a weaker fill from the far `+X/+Y` side, and a soft rim from the far `−Y` side, approximating the simulation's rig. Check the rendered overview image for hard shadows, hot spots, glare on cups/table/water, and colour casts. Put a matte neutral floor mat/backdrop around the table and remove moving clutter from the view.
2. **Mount the overview camera.** Place the **optical centre** (sensor, not the tripod head) at `(−280, −420, +1350) mm` relative to the tabletop. For a `750 mm` table, the optical centre is `2100 mm` above the floor. Use a rigid tripod or clamped corner post; account for the head/clamp-to-sensor vertical and horizontal offsets. Check that the post clears the arm, thrown ball, and people, and strain-relieve the USB/power cable.
3. **Coarse-aim and level the overview camera.** Set zero roll, then aim the optical axis along `(0.436606, 0.236714, −0.867952)` in the base frame. As a practical tabletop target, place a temporary marker at about `(+400, −50, 0) mm` (the optical axis crossing of `Z = 0`), or use a plumb/angle setup to reproduce the full `xyaxes` orientation. Remove temporary markers before recording. Remember that the simulation's `look_at` point `(550, 30, −300)` is below the tabletop.
4. **Configure the overview stream.** Set `640×480`, `30 fps`, fixed focus/exposure/white balance/gain. Read the actual intrinsics and distortion. Set the lens/crop to produce a `54°` vertical FOV at `4:3` if possible, or update the simulated camera to match the real optics and retrain. Keep the stream name `overview` and keep preprocessing identical between simulation recording and real deployment.
5. **Calibrate the overview camera.** Use a checkerboard/ArUco board placed at known coordinates on the tabletop (and at a second height if possible). Recover `T_base_camera` with `solvePnP`/hand-eye tooling, convert OpenCV axes to the MuJoCo camera frame, and compare the eye/axes against the target. Aim for reprojection errors around `1 px` and investigate anything above `2 px`. Validate by projecting the base origin, table corners, rack cup rims, and ball spawn corners onto real frames and comparing with the simulated projection/overlay. Save the calibration and timestamp it.
6. **Mount and calibrate the optional cup camera.** If your dataset uses it, place its optical centre at `(+1620, +380, +680) mm` with viewing direction `(−0.684074, −0.376736, −0.624590)`, aim about `(936, 3, 55) mm`, and vfov `45°`; keep it fixed and calibrate it against tabletop markers. Add `cup` explicitly to your camera configuration because it is not in the default stream list. If your dataset does not use it, leave it out consistently.
7. **Mount and calibrate the wrist D405.** Install the D405 on the printed mount at the gripper neck and confirm it sits after the wrist-roll joint and rolls with the gripper. Check the real mount side (`link6 +x` is assumed in simulation) and verify visible fingers/workspace at home, grasp, and release. Read the D405 intrinsics and distortion; perform the eye-in-hand calibration over diverse arm poses; validate reprojection at the grasp and release zones. Ensure the lens is clean and the USB loop cannot pull the camera.
8. **Record the fixed camera configuration.** Freeze the camera set, stream names, resolutions, FOVs, calibration files, exposure settings, lighting state, and software versions. If you use `--overview front` instead of the corner view, configure that pose explicitly and never switch styles during a dataset recording or between recording and deployment.

### Phase 4 — Robot commissioning and motion validation

1. **Verify joint conventions and limits.** With the robot disarmed or in a safe read-only mode, compare live channel names, order, signs, units (degrees), and home readings against the profile: `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_yaw, wrist_roll, gripper`, home `0, −50, −60.7, 75.7, 0, 0°`, gripper `−270°` open to `0°` closed. Confirm the elbow warning: the driver permits `−200°` while the simulation model ends at `−180°`; keep motion clear of the mismatch region. Verify `wrist_yaw` and `wrist_roll` limits.
2. **Verify the gripper and grasp geometry.** Measure finger opening versus reported gripper degrees and confirm `−270°` is fully open (`0.050 m` per finger, `100 mm` total) and `0°` is closed. Check the gripper pads, compliance, and friction; the simulated grasp uses `0.019 m` per finger on the `40 mm` ball (about `2 mm` squeeze) and TCP `Z = 0.012 m`. Test ball pickup and hold with the arm stationary or supported first, then during a slow lift and small swing. A ball that slips or wedges out indicates a pad/opening/height mismatch that must be fixed before recording.
3. **Check controller behavior and timing.** Confirm the driver runs at the intended `50 Hz` control rate with the documented MIT gains, damping, gravity compensation, and limits. Because the simulation omits the `0.3` velocity feedforward, expect slightly different tracking lag on the real arm. Check small moves for oscillation, overshoot, and following error; tune only under the robot's safety procedure and record the actual controller configuration and gains. Compare recorded joint/EEF trajectories with the simulated demonstrator at matching phases.
4. **Dry-run the scripted/teleoperated motion path.** With low speed/limited torque and the E-stop in hand, move through the home pose, ball approach, pregrasp, grasp, lift, wind-up, release point, follow-through, and return. Check the gripper and ball clear the table, cups, camera post, and cables. Use light/empty cups for the first mechanical clearance tests, then filled cups for calibration and recording. Do not let the arm strike the table, camera mount, or cup rims.
5. **Establish the physical scoring check.** The simulation scores automatically; the real cell needs an explicit success/failure label. Define a repeatable criterion matching the simulation: ball enters the cup, settles, stays inside for `1.5 s`, and is not touched by the robot. Record outcomes manually or with a validated camera/operator label. For Studio real recordings, preserve the same episode/task/action metadata as the simulation dataset so the fine-tuning pipeline treats both sources consistently.
6. **Run a safety gate before data collection.** Verify an E-stop test, workspace exclusion, spill response, and a full slow-motion cycle with no collisions. Only then enable normal-speed autonomous or scripted throws. Record the gate result and keep a signed/dated cell checklist.

### Phase 5 — End-to-end validation and deployment

1. **Validate the zero-shot simulation policy or demonstrator baseline.** Before collecting large real datasets, run a small number of real throws (e.g., `10–20`) at reduced speed and with full safety controls. Log all attempts, including misses, with video from both cameras and joint/action traces. Categorize failures: grasp slip, release timing/aim, table bounce, cup tip, ball bounce-out, lighting/exposure, camera mismatch, latency, or operator/recording error.
2. **Calibrate systematic offsets first.** If misses are consistently left/right, short/long, or early/late, check camera extrinsics, ball/table friction, release timing, gripper opening, and table height before collecting thousands of episodes. Correct calibration and physical setup errors; reserve learned fine-tuning for residual gaps that calibration cannot remove.
3. **Collect real fine-tuning data.** Use the same cameras, stream names, rate, frame size, preprocessing, action space, and metadata as simulation. Record successful throws across the cup rows, ball spawn rectangle, table lengths/styles, and realistic lighting variations; keep a held-out day/lighting/rack split. Include retries and a small number of recoveries if the policy must handle misses. Remove or exclude known corrupt recordings (dropped frames, camera auto-exposure jumps, collisions, E-stop interruptions).
4. **Fine-tune, then validate closed-loop.** Fine-tune from the best simulation checkpoint, mix in simulation replay if your training pipeline supports it, and evaluate checkpoints on both simulated and real closed-loop throws. Only deploy a checkpoint that passes the acceptance gates below and has been tested across the full physical cell, including safety checks.

## Training recommendations

These are starting points, not measured results for this scene. The right values depend on the policy architecture, action chunk length, camera inputs, GPU, and whether you train from scratch or fine-tune a pretrained policy. Always validate closed-loop rather than choosing a checkpoint by loss alone.

### What counts as an episode

- In the Studio autopilot workflow, **one episode = one throw**. A successful throw scores and removes one cup and is kept; a missed throw is `failure` and Studio discards it automatically.
- A full rack needs **10 successful throws** (the scripted simulation demonstrator usually finishes in about `11–14` throws, with misses retried within the same rack).
- A recorded successful throw is roughly **`8–12 s`** of simulation, about **`250–360` frames at `30 fps`**, depending on when the episode ends; measure your own recordings because the action/observation sampling rate and episode trimming affect the frame count.
- Dataset sizes below are in **successful throw episodes**, not full-rack games. Divide by 10 to get approximate full-rack resets: e.g., `600` episodes is about `60` full racks.

### How many episodes to record

| Stage           | Successful throw episodes | Approx. full racks | Purpose and coverage                                                                                                         |
| --------------- | ------------------------- | ------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| Smoke / overfit | `20–50`                   | `2–5`              | Verify recording, action alignment, schema, and that a tiny policy can overfit and run closed-loop. Do not judge robustness. |
| Pilot           | `200–400`                 | `20–40`            | First usable policy; test hyperparameters, action horizon, and fairness of evaluation; find failure modes.                   |
| Baseline        | `600–1000`                | `60–100`           | Recommended first serious single-table dataset. Each of the 10 cup positions appears many times across ball spawns.          |
| Robust          | `1500–3000`               | `150–300`          | Multiple table styles/lengths, broader spawn coverage, and the variable scene.                                               |

Practical coverage targets:

- **Per table/length bucket:** about `100–300` successful throws for each condition you care about (practice `1450 mm`, large `1700 mm`, and the variable range). If one policy must handle the variable scene, include random lengths across the whole `1450–1700 mm` range and both rack presets, not just the two endpoints.
- **Per table style:** about `100–200` episodes per style if you deploy across blue/white/wood. If you only use one real table style, pin the simulated style or collect enough real data for that style.
- **Per cup row:** make sure each row (1 through 4) and both sides (`Y` positive/negative) are well represented; do not let the nearest row dominate. Aim for at least `50–100` samples of each cup before moving to a robust dataset.
- **Ball spawn:** cover the full `X = 220–360 mm`, `Y = ±150 mm` rectangle, including near/far and left/right corners. The simulation samples this rectangle on each throw; check the real placement distribution matches.
- **Robot/scene variety:** vary seeds and reset layouts; do not collect all episodes from one fixed rack seed. For `beer_pong_variable`, make fresh-rack resets span short, medium, and long tables and all three table styles.

Recording controls:

- Use the Studio automatic-recording workflow on the simulation for the scripted demonstrator; it produces successful throws with the correct task/action semantics and discards misses.
- Keep one camera set and one overview style per dataset. Do not switch the overview camera during recording; the dataset features and policy expect the recorded view.
- Check every new collection batch with a few visual samples and a frame/action sanity check: same camera names, `640×480`, expected fps, expected channel order and units, and plausible action ranges.

### Training duration and checkpointing

Use closed-loop simulation success for model selection. Save checkpoints frequently and evaluate on a fixed held-out set of throw seeds and racks.

| Policy family                           | Starting range                                                           | Typical single-GPU wall time                                      | Checkpoint cadence / early stop                                                    |
| --------------------------------------- | ------------------------------------------------------------------------ | ----------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| BC / ACT-style imitation                | `30k–100k` gradient steps, batch `8–64` depending memory/action chunking | Order of a few hours; up to a workday for the largest data/config | Every `5k–10k` steps; stop after `2–3` evaluations without closed-loop improvement |
| Diffusion policy                        | `50k–150k` gradient steps, batch `64–128`                                | Order of several hours to about a day                             | Every `10k` steps; use validation loss only as a smoke signal                      |
| VLA / large pretrained policy fine-tune | `10k–50k` gradient steps (possibly LoRA/adapters), batch sized to memory | Order of several hours to about a day                             | Every `2k–5k` steps; evaluate the real closed-loop task early and often            |

Epochs are less useful than steps for large datasets; if your trainer reports epochs, expect roughly `20–100` epochs over the baseline dataset with early stopping. For tiny smoke datasets (`20–50` episodes), a few hundred epochs are fine because the goal is only to prove the pipeline and overfit.

Simulation hyperparameter suggestions to start from:

- Normalize actions/observations consistently with the simulation channels; keep joint angles in degrees and the gripper in the same `−270 … 0°` convention between sim and real. Do not silently convert or clip one side differently.
- Weight or balance the camera streams the same way in recording and deployment. If you use both `overview` and `wrist`, check both are present on real hardware with the same names and timing.
- Action chunking/horizon should be long enough to smooth the 50 Hz demonstrator but short enough to react to ball/cup contact. Validate by closed-loop replay, not offline loss.
- Use a learning-rate schedule with warmup for Transformers/VLAs; start with a lower learning rate for fine-tuning than pretraining (`0.1–0.3×` when adapting a sim checkpoint, or about `1e-5–1e-4` for end-to-end adaptation; use the trainer's recommended range for LoRA/adapters).

### Simulation evaluation gates

Evaluation is part of training, not an afterthought. Build a fixed simulation evaluation suite before tuning:

- At least `50–100` throws (e.g., `5–10` full racks) for smoke checks; `200–500` throws across conditions for a release candidate.
- Evaluate **per-throw success**, **grasp success**, **full-rack completion within a throw budget** (e.g., `15–20` throws for 10 cups, allowing misses to be retried), and **throws per rack**, broken down by cup row, table length, table style, and ball spawn quadrant.
- Suggested simulation targets for a deployable candidate: `≥ 90–95%` per-throw success on the conditions you train, `≥ 85%` in every table-length/style bucket, `≥ 95%` grasp success, and `≥ 85–90%` full-rack completion within the throw budget. For the variable scene target at least `≥ 80–85%` per bucket until real fine-tuning data is included.
- Check worst-case behavior: misses that hit cups, cups knocked over, ball rolling off the table, arm stalling, collisions, and timeouts. A slightly lower but safe and recoverable success rate is better than a brittle high-score policy.
- Watch videos and trajectories at each checkpoint, not just scalar metrics; record failure clips for analysis.

### Real-world fine-tuning

A simulation checkpoint is the starting point. The physical cell will have residual gaps in contact dynamics, camera calibration, lighting, ball drag/spin, and timing that are easiest to close with a small, well-chosen real dataset.

| Real data tier     | Successful real throws | Use                                                                                                                                            |
| ------------------ | ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Minimum adaptation | `30–100`               | First real fine-tune or head/offset adaptation; enough to reveal and start correcting systematic gaps if the simulation model is already close |
| Preferred          | `100–300`              | Reliable fine-tuning across cup rows, spawn zones, and day-to-day lighting; keep `20%` as held-out validation                                  |
| Robust deployment  | `300–1000`             | Multiple table styles/lengths, lighting conditions, and recovery cases; needed if the policy must generalize across physical setups            |

Recommended fine-tuning practice:

1. **Freeze the evaluation cell first.** Define the real train and held-out conditions (e.g., day/lighting, rack length, cup style) before collecting. Keep held-out data truly unseen.
2. **Mix simulation replay with real data.** Start with a mix such as `70–90%` simulation / `10–30%` real batches, or use a real-data sampling weight that gives each real episode roughly `2–5×` the weight of a simulation episode. Revisit the ratio if the policy forgets simulation behavior or overfits the real table.
3. **Adapt with a small learning rate.** Fine-tune from the best simulation checkpoint with `2k–20k` steps or roughly `10–50` passes over the real subset, depending on model size. Use early stopping on the real held-out closed-loop metric. For a VLA, LoRA/adapters are a safer first step than full-parameter tuning.
4. **Keep action/camera metadata identical.** Real episodes must use the same stream names, camera resolution/fps/preprocessing, channel order, units, home pose convention, and action convention as simulation. Camera calibration and fixed exposure are part of the model input, not just documentation.
5. **Calibrate before you fine-tune.** Re-check the grasp height, gripper squeeze, release timing, cup fill mass, and camera extrinsics on the real cell. If every miss is a few centimetres in the same direction, fix the calibration; learned fine-tuning will otherwise bake in a systematic offset.
6. **Record successes and targeted recoveries.** Imitation data should mostly be successful, complete throws. Add recovery episodes only if the policy is expected to retry after a miss or handle a disturbed rack; label and balance them deliberately.
7. **Re-evaluate both domains after fine-tuning.** Confirm the fine-tuned model still succeeds in simulation (no catastrophic forgetting) and gains on the real held-out conditions. Keep a frozen baseline model and evaluation videos for comparison.

### Real-world evaluation protocol

1. **Start safe.** Use the lowest practical speed/torque limits, an operator with the E-stop, and a clear exclusion zone. Use light/empty cups for the first mechanical smoke test; switch to filled cups matching `212 g` and `62 mm` for the real evaluation.
2. **Run enough trials.** `20–30` throws is only a smoke test. For a reliable estimate, run at least `50–100` throws per condition, and more when comparing close candidates or measuring a low success rate. Report the number of attempts and confidence interval, not only successes.
3. **Log every attempt.** Record outcome (`success`, `miss`, `knockover`, `grasp slip`, `collision`, `E-stop`), cup index/row, ball spawn location, table length/style, lighting/day, latency, and operator. Keep the video and joint/action logs for failures.
4. **Use the same scoring definition as simulation.** Score only when the ball enters the cup and rests inside for `1.5 s` without touching the robot. Do not count a cup knocked over, a ball that bounces out, or a ball wedged under the gripper.
5. **Track safety and efficiency.** Count collisions with cameras/posts/cups, dropped-ball recoveries, time per throw, and throws per rack. A policy that succeeds slowly with occasional camera strikes is not deployment-ready.
6. **Use acceptance gates.** Suggested gates before calling a cell ready: no unsafe behavior across the full validation run; grasp success `≥ 95%`; per-throw success at or above your agreed requirement (for example `80%+` per throw after fine-tuning, with full-rack completion within `15–20` throws); consistent performance across held-out lighting and table conditions; and a written rollback/E-stop procedure. Adjust the numeric targets to your demo risk tolerance.

## Troubleshooting

| Symptom                                        | Likely cause                                                                               | Check / action                                                                                                                                      |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Policy misses consistently left/right          | Overview/wrist extrinsics or optical centre offset; camera rolled; wrong FOV/preprocessing | Re-project known points; verify `xyaxes`/eye and intrinsics; check roll and `640×480` crop; recalibrate                                             |
| Policy misses consistently short/long          | Release timing, table height/flex, ball drag/rebound, cup mass/friction                    | Compare release pose/timing and ball bounce with sim; check table height and ball batch; adjust calibration; fine-tune with real data               |
| Ball slips out during wind-up                  | Gripper opening/pad friction or grasp height; real ball surface/weight                     | Verify `0.019 m` per-finger grasp and TCP `Z = 0.012 m`; inspect pads; replace worn balls; test slow lift before full swing                         |
| Ball bounces out of cup                        | Real ball restitution, rim contact, water splash, cup compliance                           | Check cup fill/mass and ball batch; reduce release speed/spin; collect real fine-tuning data; consider blue water/matte surface only for appearance |
| Cups tip or rack drifts                        | Table friction, jitter/placement spacing, cup mass distribution                            | Check cup spacing `≥ 93.1 mm`, fill mass, table surface; keep template clear of cups and camera view                                                |
| Exposure or colour shifts mid-run              | Auto-exposure/auto-white-balance, people entering frame, flicker                           | Lock exposure/WB/focus; fix lighting; use diffused non-flickering light; re-record affected data                                                    |
| Wrist view differs from simulation             | Mount side, hand-eye transform, lens FOV, cable tug                                        | Verify printed mount side and `link6 +x` assumption; recalibrate hand-eye; check service loop and lens                                              |
| Arm oscillates or lags differently             | Gains, feedforward, friction, payload, control rate                                        | Check 50 Hz loop and MIT gains/gravity compensation; tune safely; record real controller config; fine-tune                                          |
| Camera/arm timing mismatch                     | USB/stream latency, dropped frames, different fps                                          | Measure timestamps; cap stream at 30 fps; avoid extra buffering; check dropped frames in every episode                                              |
| Policy works in sim, fails on real table style | Table colour/texture/shadow domain gap                                                     | Match style/lighting or include real episodes across styles; evaluate held-out day/style                                                            |
| Sim evaluation looks good but real grasp fails | Sim contact/gripper gap or camera calibration                                              | Run the real safety gate; check TCP/grasp height and pads; add real fine-tuning data                                                                |

## What is checked and what still needs hardware validation

Checked in the repository and simulation:

- The table, cup, ball, rack, lighting, camera, and controller parameters listed above are the scene/profile values used by the simulation.
- The reBot B601 profile's joint frame and gripper convention were checked against a real B601-RS driver, and the profile models MIT gains, gravity compensation, and fitted joint friction/damping.
- The simulation demonstrator was calibrated to finish the practice and large racks within the throw ranges described in the plugin README.
- The overview camera pose frames the full `1.45 m` and `1.70 m` tables in the simulated renders.

Still to verify on your hardware:

- Physical cell stability, table height/flatness, robot mounting stiffness, and cable/camera clearances (especially the corner camera post near the arm's reach).
- Real overview/cup/wrist camera intrinsics, distortion, extrinsics, rolling shutter, latency, and the actual wrist mount side.
- Real ball/table/cup/water contact parameters, ball spin/drag, and cup tipping behavior.
- Real grasp squeeze/pad friction and release timing with the physical B601 and gripper.
- Real closed-loop policy success rate and safety under every condition you intend to deploy.
- Structural safety of tripods, clamps, table anchors, and the E-stop procedure. This diagram is an installation target, not a certified engineering or safety drawing.
