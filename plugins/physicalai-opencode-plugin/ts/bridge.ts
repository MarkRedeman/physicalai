/**
 * Bridge daemon supervision shared by the server part and its tools.
 *
 * The Python daemon (physicalai_opencode_plugin.bridge) does the actual
 * zenoh/capture work on localhost; this module spawns it lazily, health
 * checks it, and exposes typed-ish JSON helpers over its HTTP API.
 */
import { spawn, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const DEFAULT_PORT = 8731;
const START_TIMEOUT_MS = 30_000;
const REQUEST_TIMEOUT_MS = 30_000;

/** Plugin options, set via the object form in opencode.json(c). */
export interface PaiOptions {
  /** Port the bridge daemon listens on (default 8731). */
  port?: number;
  /** Directory holding the bridge's pyproject.toml (default: this package). */
  pythonProject?: string;
  /** Run `python -m physicalai_opencode_plugin.bridge` with this interpreter instead of `uv`. */
  pythonBin?: string;
  /** uv executable to use (default "uv"). */
  uvBin?: string;
  /** Let zenoh discovery reach robot owners beyond localhost (default false). */
  allowRemote?: boolean;
}

/** The plugin root: `ts/` sits one level below it. */
export const PLUGIN_ROOT = path.dirname(
  path.dirname(fileURLToPath(import.meta.url)),
);

export function bridgeArgs(
  options: PaiOptions,
  port: number,
): { cmd: string; args: string[] } {
  const project = path.resolve(PLUGIN_ROOT, options.pythonProject ?? ".");
  const flags = ["--port", String(port)];
  if (options.allowRemote) flags.push("--allow-remote");
  if (options.pythonBin) {
    return {
      cmd: options.pythonBin,
      args: ["-m", "physicalai_opencode_plugin.bridge", ...flags],
    };
  }
  return {
    cmd: options.uvBin ?? "uv",
    args: [
      "run",
      "--project",
      project,
      "python",
      "-m",
      "physicalai_opencode_plugin.bridge",
      ...flags,
    ],
  };
}

export class Bridge {
  readonly baseUrl: string;
  private readonly options: PaiOptions;
  private child: ChildProcess | null = null;
  private starting: Promise<void> | null = null;

  constructor(options: PaiOptions) {
    this.options = options;
    this.baseUrl = `http://127.0.0.1:${options.port ?? DEFAULT_PORT}`;
  }

  async healthy(): Promise<boolean> {
    try {
      const response = await fetch(`${this.baseUrl}/api/health`, {
        signal: AbortSignal.timeout(2_000),
      });
      return response.ok;
    } catch {
      return false;
    }
  }

  /** Spawn the bridge daemon (unless one already answers) and wait for health. */
  async ensure(): Promise<void> {
    if (await this.healthy()) return;
    this.starting ??= this.start();
    try {
      await this.starting;
    } finally {
      this.starting = null;
    }
  }

  private async start(): Promise<void> {
    const { cmd, args } = bridgeArgs(
      this.options,
      this.options.port ?? DEFAULT_PORT,
    );
    const logPath = path.join(os.tmpdir(), "physicalai-opencode-bridge.log");
    const log = fs.openSync(logPath, "a");
    this.child = spawn(cmd, args, { stdio: ["ignore", log, log] });
    this.child.on("exit", (code) => {
      if (code !== null && code !== 0) {
        console.error(
          `[physicalai] bridge exited with code ${code}; log: ${logPath}`,
        );
      }
    });
    const deadline = Date.now() + START_TIMEOUT_MS;
    while (Date.now() < deadline) {
      if (await this.healthy()) return;
      await new Promise((resolve) => setTimeout(resolve, 300));
    }
    throw new Error(
      `[physicalai] bridge daemon failed to start on port ${this.options.port ?? DEFAULT_PORT}; log: ${logPath}`,
    );
  }

  async getJson(route: string): Promise<unknown> {
    await this.ensure();
    const response = await fetch(`${this.baseUrl}${route}`, {
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    const body = await response.text();
    if (!response.ok)
      throw new Error(
        `[physicalai] ${route} failed (${response.status}): ${body}`,
      );
    return JSON.parse(body);
  }

  async getBuffer(route: string): Promise<ArrayBuffer> {
    await this.ensure();
    const response = await fetch(`${this.baseUrl}${route}`, {
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    if (!response.ok)
      throw new Error(
        `[physicalai] ${route} failed (${response.status}): ${await response.text()}`,
      );
    return response.arrayBuffer();
  }

  /** Open a WebSocket to the bridge for live robot state samples. */
  openStateSocket(
    name: string,
    onSample: (sample: unknown) => void,
    onDown: () => void,
  ): WebSocket {
    const ws = new WebSocket(
      `${this.baseUrl.replace(/^http/, "ws")}/ws/robots/${encodeURIComponent(name)}/state`,
    );
    ws.onmessage = (event) => onSample(JSON.parse(String(event.data)));
    ws.onclose = () => onDown();
    ws.onerror = () => onDown();
    return ws;
  }

  stop(): void {
    this.child?.kill();
    this.child = null;
  }
}

/** Wrap a tool or RPC failure with setup guidance for the user. */
export function bridgeError(error: unknown): never {
  const message = error instanceof Error ? error.message : String(error);
  const port = "8731";
  throw new Error(
    `${message} — check that the bridge can run: 'uv sync --extra plugin-opencode' at the repo root, and that port ${port} is free.`,
  );
}
