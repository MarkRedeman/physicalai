/**
 * GUI part (OpenCode Desktop, experimental): a side panel with live
 * joint-position graphs per robot and MJPEG camera tiles.
 *
 * Data comes from the server part over the Pai RPC contract: polled
 * robot/camera lists, plus live joint samples relayed through the
 * `state` event from the bridge daemon's WebSocket.
 */
import {
  Command,
  MenuItem,
  Panel,
  Plugin,
  usePlugin,
  type PanelTab,
} from "@opencode/plugin/gui";
import {
  For,
  Show,
  createEffect,
  createSignal,
  onCleanup,
  onMount,
} from "solid-js";
import uPlot from "uplot";
import {
  Pai,
  type CameraEntry,
  type RobotEntry,
  type StateSampleData,
} from "../ts/rpc";
import { definition } from "./definition";

const COLORS = [
  "#4493f8",
  "#3fb950",
  "#d29922",
  "#f85149",
  "#ab7df8",
  "#39c5cf",
  "#e3b341",
  "#f778ba",
];
const WINDOW_MS = 60_000;
const POLL_MS = 5_000;

interface Sample {
  t: number; // ms since epoch (uPlot's x unit)
  positions: number[];
  connected: boolean;
}

// ── Window setup ──────────────────────────────────────────────────────────

const setup: Plugin.Setup<typeof definition> = (ctx) => {
  const robotsTab: PanelTab = {
    id: "robots",
    get title() {
      return "Robots";
    },
  };
  const camerasTab: PanelTab = {
    id: "cameras",
    get title() {
      return "Cameras";
    },
  };

  ctx.add(Panel, {
    id: "main",
    region: "side",
    list: (input) =>
      input.open
        .filter((id) => id === "robots" || id === "cameras")
        .map((id) => (id === "robots" ? robotsTab : camerasTab)),
    render: (props) =>
      props.tab.id === "cameras" ? <CamerasView /> : <RobotsView />,
  });

  ctx.add(MenuItem, (): MenuItem => ({
    menu: "session.panel",
    id: "open",
    title: "Physical AI",
    icon: "server",
    description: "live robots and cameras",
    run: () => {
      const session = ctx.sessions.current();
      if (session) ctx.layout.open(`${ctx.id}:robots`, session);
    },
  }));

  ctx.add(Command, {
    id: "open",
    title: "Open Physical AI panel",
    keywords: "robots cameras joints",
    run: () => {
      const session = ctx.sessions.current();
      if (session) ctx.layout.toggle(`${ctx.id}:robots`, session);
    },
  });
};

export default Plugin.define({ ...definition, setup });

// ── Robots tab ────────────────────────────────────────────────────────────

function RobotsView() {
  const ctx = usePlugin<typeof definition>();
  const [robots, setRobots] = createSignal<RobotEntry[]>([]);
  const [error, setError] = createSignal(false);
  // Rolling sample buffers per robot, keyed by name; `tick` bumps on
  // every event so charts know to redraw.
  const buffers = new Map<string, Sample[]>();
  const [tick, setTick] = createSignal(0);

  const rpc = () => ctx.client.rpc(Pai);

  const poll = async () => {
    try {
      const result = (await rpc().robots({})) as { robots: RobotEntry[] };
      const list = result.robots;
      setRobots(list);
      setError(false);
      for (const name of [...buffers.keys()]) {
        if (!list.some((robot) => robot.name === name)) buffers.delete(name);
      }
    } catch {
      setError(true);
    }
  };

  onMount(() => {
    void poll();
    const interval = setInterval(() => void poll(), POLL_MS);
    const unsubscribe = rpc().events.on("state", (event) => {
      const data = event.data as unknown as StateSampleData;
      const buffer = buffers.get(data.name) ?? [];
      buffer.push({
        t: data.t,
        positions: data.positions,
        connected: data.connected,
      });
      const cutoff = data.t - WINDOW_MS;
      while (buffer.length && buffer[0].t < cutoff) buffer.shift();
      buffers.set(data.name, buffer);
      setTick(tick() + 1);
    });
    onCleanup(() => {
      clearInterval(interval);
      unsubscribe();
    });
  });

  return (
    <div
      style={{
        padding: "10px",
        "font-size": "12px",
        display: "flex",
        "flex-direction": "column",
        gap: "12px",
        overflow: "auto",
      }}
    >
      <Show
        when={!error()}
        fallback={
          <span style={{ color: "var(--text-muted-color, #8b949e)" }}>
            bridge unreachable — tools will start it on first use
          </span>
        }
      >
        <Show
          when={robots().length > 0}
          fallback={
            <span style={{ color: "var(--text-muted-color, #8b949e)" }}>
              no robots reachable
            </span>
          }
        >
          <For each={robots()}>
            {(robot) => (
              <div
                style={{
                  border: "1px solid var(--border-color, #30363d)",
                  "border-radius": "8px",
                  overflow: "hidden",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    "align-items": "center",
                    gap: "8px",
                    padding: "6px 10px",
                  }}
                >
                  <strong>{robot.name}</strong>
                  <span
                    style={{ color: robot.connected ? "#3fb950" : "#f85149" }}
                  >
                    {robot.connected ? "live" : "offline"}
                  </span>
                  <span
                    style={{
                      color: "var(--text-muted-color, #8b949e)",
                      "margin-left": "auto",
                    }}
                  >
                    {robot.joint_names?.length ?? "?"} joints
                  </span>
                </div>
                <JointChart
                  name={robot.name}
                  jointNames={robot.joint_names}
                  buffer={buffers}
                  tick={tick}
                />
              </div>
            )}
          </For>
        </Show>
      </Show>
    </div>
  );
}

function JointChart(props: {
  name: string;
  jointNames: string[] | null;
  buffer: Map<string, Sample[]>;
  tick: () => number;
}) {
  let container!: HTMLDivElement;
  let plot: uPlot | undefined;

  const series = () => {
    const buffer = props.buffer.get(props.name) ?? [];
    const width = buffer.length
      ? buffer[0].positions.length
      : (props.jointNames?.length ?? 0);
    const labels = props.jointNames?.length
      ? props.jointNames
      : Array.from({ length: width }, (_, i) => `j${i}`);
    const xs = buffer.map((sample) => sample.t);
    return [
      xs,
      ...labels.map((_, j) =>
        buffer.map((sample) => sample.positions[j] ?? null),
      ),
    ];
  };

  onMount(() => {
    const labels = props.jointNames?.length ? props.jointNames : [];
    plot = new uPlot(
      {
        width: container.clientWidth || 280,
        height: 180,
        series: [
          {},
          ...labels.map((label, i) => ({
            label,
            stroke: COLORS[i % COLORS.length],
            width: 1.5,
          })),
        ],
        axes: [
          {
            stroke: "#8b949e",
            grid: { stroke: "#21262d" },
            ticks: { stroke: "#30363d" },
          },
          {
            stroke: "#8b949e",
            grid: { stroke: "#21262d" },
            ticks: { stroke: "#30363d" },
          },
        ],
        legend: { show: true, live: false },
      },
      series() as unknown as uPlot.AlignedData,
      container,
    );
    const resize = new ResizeObserver(() => {
      if (container.clientWidth > 0)
        plot?.setSize({ width: container.clientWidth, height: 180 });
    });
    resize.observe(container);
    onCleanup(() => {
      resize.disconnect();
      plot?.destroy();
    });
  });

  createEffect(() => {
    props.tick();
    if (plot) plot.setData(series() as unknown as uPlot.AlignedData);
  });

  return <div ref={container} style={{ padding: "4px" }} />;
}

// ── Cameras tab ───────────────────────────────────────────────────────────

function CamerasView() {
  const ctx = usePlugin<typeof definition>();
  const [cameras, setCameras] = createSignal<CameraEntry[]>([]);
  const [url, setUrl] = createSignal<string | null>(null);
  const [error, setError] = createSignal(false);

  onMount(() => {
    const poll = async () => {
      try {
        const status = (await ctx.client.rpc(Pai).status({})) as {
          url: string;
          up: boolean;
        };
        setUrl(status.up ? status.url : null);
        const result = (await ctx.client.rpc(Pai).cameras({})) as {
          cameras: CameraEntry[];
        };
        setCameras(result.cameras);
        setError(false);
      } catch {
        setError(true);
      }
    };
    void poll();
    const interval = setInterval(() => void poll(), POLL_MS);
    onCleanup(() => clearInterval(interval));
  });

  return (
    <div
      style={{
        padding: "10px",
        "font-size": "12px",
        display: "flex",
        "flex-direction": "column",
        gap: "12px",
        overflow: "auto",
      }}
    >
      <Show
        when={!error() && url()}
        fallback={
          <span style={{ color: "var(--text-muted-color, #8b949e)" }}>
            {error()
              ? "bridge unreachable — tools will start it on first use"
              : "no cameras found"}
          </span>
        }
      >
        <For each={cameras()}>
          {(camera) => (
            <div
              style={{
                border: "1px solid var(--border-color, #30363d)",
                "border-radius": "8px",
                overflow: "hidden",
              }}
            >
              <img
                src={`${url()}/api/cameras/stream.mjpeg?camera_id=${encodeURIComponent(camera.camera_id)}`}
                alt={camera.name || camera.device_id}
                style={{
                  width: "100%",
                  "aspect-ratio": "4 / 3",
                  "object-fit": "contain",
                  background: "#010409",
                }}
              />
              <div style={{ display: "flex", gap: "8px", padding: "6px 10px" }}>
                <strong>{camera.name || camera.device_id}</strong>
                <span
                  style={{
                    color: "var(--text-muted-color, #8b949e)",
                    "margin-left": "auto",
                  }}
                >
                  {camera.camera_type}
                </span>
              </div>
            </div>
          )}
        </For>
      </Show>
    </div>
  );
}
