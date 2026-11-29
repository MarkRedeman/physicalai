/**
 * OpenCode plugin for the Physical AI Runtime.
 *
 * Server part: registers observe-only `pai_*` tools for discovering
 * robots and cameras over the runtime's transports, and supervises the
 * Python bridge daemon (`physicalai-opencode-bridge`) that does the
 * actual zenoh/capture work and serves the live dashboard.
 *
 * Register the plugin from the project's opencode.json:
 *
 *   { "plugins": [{ "package": "./plugins/physicalai-opencode-plugin" }] }
 */
import { Plugin } from "@opencode/plugin"
import { spawn, type ChildProcess } from "node:child_process"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"
import { fileURLToPath } from "node:url"

const DEFAULT_PORT = 8731
const START_TIMEOUT_MS = 30_000
const REQUEST_TIMEOUT_MS = 30_000

/** Plugin options, set via the object form in opencode.json(c). */
interface PaiOptions {
  /** Port the bridge daemon listens on (default 8731). */
  port?: number
  /** Directory holding the bridge's pyproject.toml (default: this package). */
  pythonProject?: string
  /** Run `python -m physicalai_opencode_plugin.bridge` with this interpreter instead of `uv`. */
  pythonBin?: string
  /** uv executable to use (default "uv"). */
  uvBin?: string
  /** Let zenoh discovery reach robot owners beyond localhost (default false). */
  allowRemote?: boolean
}

/** The plugin root: `ts/index.ts` sits one level below it. */
const PLUGIN_ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)))

function bridgeArgs(options: PaiOptions, port: number): { cmd: string; args: string[] } {
  const project = path.resolve(PLUGIN_ROOT, options.pythonProject ?? ".")
  const flags = ["--port", String(port)]
  if (options.allowRemote) flags.push("--allow-remote")
  if (options.pythonBin) {
    return { cmd: options.pythonBin, args: ["-m", "physicalai_opencode_plugin.bridge", ...flags] }
  }
  return {
    cmd: options.uvBin ?? "uv",
    args: ["run", "--project", project, "python", "-m", "physicalai_opencode_plugin.bridge", ...flags],
  }
}

export default Plugin.define({
  id: "physicalai",
  async setup(ctx) {
    const options = (ctx.options ?? {}) as PaiOptions
    const port = options.port ?? DEFAULT_PORT
    const baseUrl = `http://127.0.0.1:${port}`

    let child: ChildProcess | null = null
    let starting: Promise<void> | null = null

    async function healthy(): Promise<boolean> {
      try {
        const response = await fetch(`${baseUrl}/api/health`, { signal: AbortSignal.timeout(2_000) })
        return response.ok
      } catch {
        return false
      }
    }

    /** Spawn the bridge daemon (unless one already answers) and wait for health. */
    async function ensureDaemon(): Promise<void> {
      if (await healthy()) return
      starting ??= (async () => {
        const { cmd, args } = bridgeArgs(options, port)
        const logPath = path.join(os.tmpdir(), "physicalai-opencode-bridge.log")
        const log = fs.openSync(logPath, "a")
        child = spawn(cmd, args, { stdio: ["ignore", log, log] })
        child.on("exit", (code) => {
          if (code !== null && code !== 0) {
            console.error(`[physicalai] bridge exited with code ${code}; log: ${logPath}`)
          }
        })
        const deadline = Date.now() + START_TIMEOUT_MS
        while (Date.now() < deadline) {
          if (await healthy()) return
          await new Promise((resolve) => setTimeout(resolve, 300))
        }
        throw new Error(`[physicalai] bridge daemon failed to start on port ${port}; log: ${logPath}`)
      })()
      try {
        await starting
      } finally {
        starting = null
      }
    }

    async function getJson(route: string): Promise<unknown> {
      await ensureDaemon()
      const response = await fetch(`${baseUrl}${route}`, { signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) })
      const body = await response.text()
      if (!response.ok) throw new Error(`[physicalai] ${route} failed (${response.status}): ${body}`)
      return JSON.parse(body)
    }

    function toolError(error: unknown): never {
      const message = error instanceof Error ? error.message : String(error)
      throw new Error(
        `${message} — check that the bridge can run: 'uv sync' at the repo root, and that port ${port} is free.`,
      )
    }

    await ctx.tool.transform((editor) => {
      editor.namespace({
        name: "pai",
        description:
          "Physical AI Runtime: discover robots and cameras, read live joint state, capture snapshots, and open the dashboard. Observe-only — these tools never send actions to robots.",
      })

      editor.add({
        name: "robots_list",
        description:
          "List robots reachable over the runtime's zenoh transport (hardware owners started with 'physicalai robot serve', including remote ones when allowRemote is enabled).",
        input: { type: "object", properties: {}, required: [], additionalProperties: false },
        options: { namespace: "pai", codemode: true },
        execute: async () => {
          try {
            const body = (await getJson("/api/robots")) as { robots: Array<Record<string, unknown>> }
            const lines = body.robots.map(
              (robot) =>
                `${robot.name}: ${robot.connected ? "connected" : "not attached"} — ` +
                `${(robot.joint_names as string[] | null)?.length ?? "?"} joints`,
            )
            return { content: [{ type: "text", text: lines.length ? lines.join("\n") : "no robots reachable" }] }
          } catch (error) {
            toolError(error)
          }
        },
      })

      editor.add({
        name: "robot_state",
        description:
          "Read a robot's latest joint positions and connection status. Optionally summarize per-joint min/max over a recent window to see whether it moved.",
        input: {
          type: "object",
          properties: {
            name: { type: "string", description: "Robot name from pai_robots_list." },
            history_seconds: {
              type: "number",
              description: "Optional look-back window in seconds for per-joint min/max statistics.",
            },
          },
          required: ["name"],
          additionalProperties: false,
        },
        options: { namespace: "pai", codemode: true },
        execute: async (raw) => {
          const { name, history_seconds } = raw as { name: string; history_seconds?: number }
          try {
            const state = (await getJson(`/api/robots/${encodeURIComponent(name)}/state`)) as Record<string, unknown>
            let text = JSON.stringify(state, null, 2)
            if (history_seconds && history_seconds > 0) {
              const history = (await getJson(
                `/api/robots/${encodeURIComponent(name)}/history?seconds=${history_seconds}`,
              )) as {
                samples: Array<{ positions: number[] }>
              }
              const joints = (state.joint_positions as number[]) ?? []
              const stats = joints.map((_, j) => {
                const values = history.samples.map((sample) => sample.positions[j]).filter((v) => v != null)
                return values.length
                  ? { min: Math.min(...values), max: Math.max(...values) }
                  : { min: null, max: null }
              })
              text += `\n\nper-joint min/max over the last ${history_seconds}s:\n${JSON.stringify(stats)}`
            }
            return { content: [{ type: "text", text }] }
          } catch (error) {
            toolError(error)
          }
        },
      })

      editor.add({
        name: "cameras_list",
        description: "List cameras discovered on this host (UVC, RealSense, Basler, IP), with ids for snapshot/stream.",
        input: { type: "object", properties: {}, required: [], additionalProperties: false },
        options: { namespace: "pai", codemode: true },
        execute: async () => {
          try {
            const cameras = (await getJson("/api/cameras")) as Array<Record<string, unknown>>
            const lines = cameras.map(
              (camera) =>
                `${camera.camera_id}: ${camera.name || camera.device_id}` +
                ` (${camera.camera_type}${camera.model ? `, ${camera.model}` : ""})`,
            )
            return { content: [{ type: "text", text: lines.length ? lines.join("\n") : "no cameras found" }] }
          } catch (error) {
            toolError(error)
          }
        },
      })

      editor.add({
        name: "camera_snapshot",
        description:
          "Capture one JPEG frame from a camera and save it to a file. Use the file path with the Read tool to view the image.",
        input: {
          type: "object",
          properties: {
            camera_id: { type: "string", description: "Camera id from pai_cameras_list." },
            max_side: { type: "number", description: "Optional bound on the longest image edge in pixels." },
          },
          required: ["camera_id"],
          additionalProperties: false,
        },
        options: { namespace: "pai", codemode: true },
        execute: async (raw) => {
          const { camera_id, max_side } = raw as { camera_id: string; max_side?: number }
          try {
            await ensureDaemon()
            const query = new URLSearchParams({ camera_id, ...(max_side ? { max_side: String(max_side) } : {}) })
            const response = await fetch(`${baseUrl}/api/cameras/snapshot?${query}`, {
              signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
            })
            if (!response.ok) throw new Error(await response.text())
            const directory = path.join(os.tmpdir(), "physicalai-opencode")
            fs.mkdirSync(directory, { recursive: true })
            const safeId = camera_id.replace(/[^a-zA-Z0-9_-]+/g, "_")
            const file = path.join(directory, `snapshot-${safeId}-${Date.now()}.jpg`)
            fs.writeFileSync(file, Buffer.from(await response.arrayBuffer()))
            return {
              content: [
                {
                  type: "text",
                  text: `Snapshot saved to ${file}\nUse the Read tool on this path to view the image.`,
                },
              ],
            }
          } catch (error) {
            toolError(error)
          }
        },
      })

      editor.add({
        name: "dashboard",
        description:
          "Open the live dashboard in a browser: joint-position graphs per robot and live video feeds for every camera.",
        input: { type: "object", properties: {}, required: [], additionalProperties: false },
        options: { namespace: "pai", codemode: true },
        execute: async () => {
          try {
            await ensureDaemon()
            const opener =
              process.platform === "darwin"
                ? "open"
                : process.platform === "win32"
                  ? "cmd"
                  : "xdg-open"
            const childOpener = spawn(opener, process.platform === "win32" ? ["/c", "start", baseUrl] : [baseUrl], {
              stdio: "ignore",
              detached: true,
            }).unref()
            void childOpener
            return {
              content: [{ type: "text", text: `Dashboard available at ${baseUrl} (opened in your browser)` }],
            }
          } catch (error) {
            toolError(error)
          }
        },
      })
    })

    // Stop a bridge daemon this plugin instance spawned.
    return () => {
      child?.kill()
      child = null
    }
  },
})
