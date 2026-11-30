/**
 * OpenCode plugin for the Physical AI Runtime.
 *
 * Server part: registers observe-only `pai_*` tools for discovering
 * robots and cameras over the runtime's transports, supervises the
 * Python bridge daemon (`physicalai-opencode-bridge`), implements the
 * Pai RPC contract for the Desktop GUI panel, and relays live robot
 * state samples from the bridge WebSocket to RPC subscribers.
 *
 * Register the plugin from the project's opencode.json:
 *
 *   { "plugins": [{ "package": "./plugins/physicalai-opencode-plugin" }] }
 */
import { Plugin } from "@opencode/plugin";
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Bridge, bridgeError, type PaiOptions } from "./bridge";
import {
  Pai,
  type CameraEntry,
  type RobotEntry,
  type StateSampleData,
} from "./rpc";

const ROBOTS_POLL_MS = 5_000;

export default Plugin.define({
  id: "physicalai",
  async setup(ctx) {
    const options = (ctx.options ?? {}) as PaiOptions;
    const bridge = new Bridge(options);

    await ctx.tool.transform((editor) => {
      editor.namespace({
        name: "pai",
        description:
          "Physical AI Runtime: discover robots and cameras, read live joint state, capture snapshots, and open the dashboard. Observe-only — these tools never send actions to robots.",
      });

      editor.add({
        name: "robots_list",
        description:
          "List robots reachable over the runtime's zenoh transport (hardware owners started with 'physicalai robot serve', including remote ones when allowRemote is enabled).",
        input: {
          type: "object",
          properties: {},
          required: [],
          additionalProperties: false,
        },
        options: { namespace: "pai", codemode: true },
        execute: async () => {
          try {
            const body = (await bridge.getJson("/api/robots")) as {
              robots: RobotEntry[];
            };
            const lines = body.robots.map(
              (robot) =>
                `${robot.name}: ${robot.connected ? "connected" : "not attached"} — ` +
                `${robot.joint_names?.length ?? "?"} joints`,
            );
            return {
              content: [
                {
                  type: "text",
                  text: lines.length ? lines.join("\n") : "no robots reachable",
                },
              ],
            };
          } catch (error) {
            bridgeError(error);
          }
        },
      });

      editor.add({
        name: "robot_state",
        description:
          "Read a robot's latest joint positions and connection status. Optionally summarize per-joint min/max over a recent window to see whether it moved.",
        input: {
          type: "object",
          properties: {
            name: {
              type: "string",
              description: "Robot name from pai_robots_list.",
            },
            history_seconds: {
              type: "number",
              description:
                "Optional look-back window in seconds for per-joint min/max statistics.",
            },
          },
          required: ["name"],
          additionalProperties: false,
        },
        options: { namespace: "pai", codemode: true },
        execute: async (raw) => {
          const { name, history_seconds } = raw as {
            name: string;
            history_seconds?: number;
          };
          try {
            const state = (await bridge.getJson(
              `/api/robots/${encodeURIComponent(name)}/state`,
            )) as Record<string, unknown>;
            let text = JSON.stringify(state, null, 2);
            if (history_seconds && history_seconds > 0) {
              const history = (await bridge.getJson(
                `/api/robots/${encodeURIComponent(name)}/history?seconds=${history_seconds}`,
              )) as { samples: Array<{ positions: number[] }> };
              const joints = (state.joint_positions as number[]) ?? [];
              const stats = joints.map((_, j) => {
                const values = history.samples
                  .map((sample) => sample.positions[j])
                  .filter((v) => v != null);
                return values.length
                  ? { min: Math.min(...values), max: Math.max(...values) }
                  : { min: null, max: null };
              });
              text += `\n\nper-joint min/max over the last ${history_seconds}s:\n${JSON.stringify(stats)}`;
            }
            return { content: [{ type: "text", text }] };
          } catch (error) {
            bridgeError(error);
          }
        },
      });

      editor.add({
        name: "cameras_list",
        description:
          "List cameras discovered on this host (UVC, RealSense, Basler, IP), with ids for snapshot/stream.",
        input: {
          type: "object",
          properties: {},
          required: [],
          additionalProperties: false,
        },
        options: { namespace: "pai", codemode: true },
        execute: async () => {
          try {
            const cameras = (await bridge.getJson(
              "/api/cameras",
            )) as CameraEntry[];
            const lines = cameras.map(
              (camera) =>
                `${camera.camera_id}: ${camera.name || camera.device_id}` +
                ` (${camera.camera_type}${camera.model ? `, ${camera.model}` : ""})`,
            );
            return {
              content: [
                {
                  type: "text",
                  text: lines.length ? lines.join("\n") : "no cameras found",
                },
              ],
            };
          } catch (error) {
            bridgeError(error);
          }
        },
      });

      editor.add({
        name: "camera_snapshot",
        description:
          "Capture one JPEG frame from a camera and save it to a file. Use the file path with the Read tool to view the image.",
        input: {
          type: "object",
          properties: {
            camera_id: {
              type: "string",
              description: "Camera id from pai_cameras_list.",
            },
            max_side: {
              type: "number",
              description:
                "Optional bound on the longest image edge in pixels.",
            },
          },
          required: ["camera_id"],
          additionalProperties: false,
        },
        options: { namespace: "pai", codemode: true },
        execute: async (raw) => {
          const { camera_id, max_side } = raw as {
            camera_id: string;
            max_side?: number;
          };
          try {
            const query = new URLSearchParams({
              camera_id,
              ...(max_side ? { max_side: String(max_side) } : {}),
            });
            const jpeg = await bridge.getBuffer(
              `/api/cameras/snapshot?${query}`,
            );
            const directory = path.join(os.tmpdir(), "physicalai-opencode");
            fs.mkdirSync(directory, { recursive: true });
            const safeId = camera_id.replace(/[^a-zA-Z0-9_-]+/g, "_");
            const file = path.join(
              directory,
              `snapshot-${safeId}-${Date.now()}.jpg`,
            );
            fs.writeFileSync(file, Buffer.from(jpeg));
            return {
              content: [
                {
                  type: "text",
                  text: `Snapshot saved to ${file}\nUse the Read tool on this path to view the image.`,
                },
              ],
            };
          } catch (error) {
            bridgeError(error);
          }
        },
      });

      editor.add({
        name: "dashboard",
        description:
          "Open the live dashboard in a browser: joint-position graphs per robot and live video feeds for every camera.",
        input: {
          type: "object",
          properties: {},
          required: [],
          additionalProperties: false,
        },
        options: { namespace: "pai", codemode: true },
        execute: async () => {
          try {
            await bridge.ensure();
            const opener =
              process.platform === "darwin"
                ? "open"
                : process.platform === "win32"
                  ? "cmd"
                  : "xdg-open";
            spawn(
              opener,
              process.platform === "win32"
                ? ["/c", "start", bridge.baseUrl]
                : [bridge.baseUrl],
              {
                stdio: "ignore",
                detached: true,
              },
            ).unref();
            return {
              content: [
                {
                  type: "text",
                  text: `Dashboard available at ${bridge.baseUrl} (opened in your browser)`,
                },
              ],
            };
          } catch (error) {
            bridgeError(error);
          }
        },
      });
    });

    // ── RPC for the Desktop GUI panel ───────────────────────────────────
    const registration = await ctx.rpc.register(Pai, {
      status: async () => {
        const up = await bridge.healthy();
        return { url: bridge.baseUrl, up };
      },
      robots: async () => {
        try {
          const body = (await bridge.getJson("/api/robots")) as {
            robots: RobotEntry[];
          };
          return { robots: body.robots };
        } catch (error) {
          bridgeError(error);
        }
      },
      cameras: async () => {
        try {
          const cameras = (await bridge.getJson(
            "/api/cameras",
          )) as CameraEntry[];
          return { cameras };
        } catch (error) {
          bridgeError(error);
        }
      },
    });

    // Relay live robot state from the bridge WebSocket to RPC event
    // subscribers (the Desktop panel's joint graphs).
    const sockets = new Map<string, WebSocket>();
    let stopped = false;

    function reconcile(name: string, present: boolean): void {
      if (present || stopped) return;
      const socket = sockets.get(name);
      if (socket) {
        socket.close();
        sockets.delete(name);
      }
    }

    function connect(name: string): void {
      if (stopped || sockets.has(name)) return;
      const socket = bridge.openStateSocket(
        name,
        (sample) => {
          const data = sample as StateSampleData;
          void registration.events.emit("state", {
            name,
            t: data.t,
            positions: data.positions,
            connected: data.connected,
          });
        },
        () => {
          sockets.delete(name);
        },
      );
      sockets.set(name, socket);
    }

    const relay = setInterval(() => {
      void (async () => {
        let names: string[] = [];
        try {
          const body = (await bridge.getJson("/api/robots")) as {
            robots: RobotEntry[];
          };
          names = body.robots.map((robot) => robot.name);
        } catch {
          // Bridge down: drop all sockets and retry on the next tick.
        }
        const alive = new Set(names);
        for (const name of [...sockets.keys()])
          reconcile(name, alive.has(name));
        if (alive.size === 0) return;
        for (const name of names) connect(name);
      })();
    }, ROBOTS_POLL_MS);

    return () => {
      stopped = true;
      clearInterval(relay);
      for (const socket of sockets.values()) socket.close();
      sockets.clear();
      bridge.stop();
    };
  },
});
