---
sidebar_position: 5
sidebar_label: Physical AI Studio
---

# Physical AI Studio and Runtime

Physical AI Runtime works standalone. You do not need Physical AI Studio, PyTorch
training, or Lightning to run the runtime package or deploy an exported policy.

## How Studio uses Runtime

[Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/index.md)
is a local-first web application for the robot-learning workflow. Its backend
depends on the `physicalai` package and uses Runtime components underneath for:

- **Hardware discovery** through robot and camera plugins and their probes.
- **Teleoperation**, including the leader and follower robots configured in a
  Studio environment.
- **Recording**, using Runtime camera capture and shared-camera transport.
- **Execution**, running a policy on robot hardware with Runtime inference and
  policy execution components.

Plugin packages declare their Studio integration separately from their Runtime
drivers, so a driver can be used directly with Runtime without running Studio.
See [Robot Plugins](https://github.com/openvinotoolkit/physicalai/blob/main/plugins/robots/README.md)
and [Camera Plugins](https://github.com/openvinotoolkit/physicalai/blob/main/plugins/cameras/README.md).

## From Studio to a standalone Runtime deployment

You can record demonstrations, train a policy, and export it in Studio, then
deploy the export on Runtime without Studio or the training environment
installed. Studio can also generate a runtime configuration for an environment
or model export; machine-specific values such as serial port paths and camera
device paths are flagged for you to update on the deployment host.

- [Physical AI Studio documentation](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/index.md)
- [Export from Studio and run without Studio](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/getting-started/studio-to-runtime.md)

For the Runtime side of that workflow, see [Installation](installation.md) and
[Run a Policy](run-a-policy.md).
