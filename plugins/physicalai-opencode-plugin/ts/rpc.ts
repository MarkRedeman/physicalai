/**
 * Typed RPC contract between the physicalai server part and its clients
 * (the Desktop GUI panel). The server part implements every method by
 * proxying to the bridge daemon's localhost HTTP API and relays live
 * robot state samples through the `state` event.
 */
import { Rpc } from "@opencode/plugin/rpc";

export interface RobotEntry {
  name: string;
  attached: boolean;
  connected: boolean;
  joint_names: string[] | null;
  last_sample_age: number | null;
  metadata: Record<string, unknown>;
}

export interface CameraEntry {
  camera_id: string;
  camera_type: string;
  device_id: string;
  name: string;
  model: string | null;
  manufacturer: string | null;
  index: number;
  open: boolean;
}

export interface StateSampleData {
  name: string;
  t: number;
  positions: number[];
  connected: boolean;
}

export const Pai = Rpc.define({
  id: "physicalai",
  methods: {
    /** Bridge base URL and reachability, for direct <img>/video sources. */
    status: {
      input: { type: "object", additionalProperties: false },
      output: {
        type: "object",
        properties: { url: { type: "string" }, up: { type: "boolean" } },
        required: ["url", "up"],
        additionalProperties: false,
      },
    },
    robots: {
      input: { type: "object", additionalProperties: false },
      output: {
        type: "object",
        properties: { robots: { type: "array", items: { type: "object" } } },
        required: ["robots"],
        additionalProperties: false,
      },
    },
    cameras: {
      input: { type: "object", additionalProperties: false },
      output: {
        type: "object",
        properties: { cameras: { type: "array", items: { type: "object" } } },
        required: ["cameras"],
        additionalProperties: false,
      },
    },
  },
  events: {
    /** Live joint-state sample relayed from the bridge WebSocket. */
    state: {
      schema: {
        type: "object",
        properties: {
          name: { type: "string" },
          t: { type: "number" },
          positions: { type: "array", items: { type: "number" } },
          connected: { type: "boolean" },
        },
        required: ["name", "t", "positions", "connected"],
        additionalProperties: false,
      },
    },
  },
});
