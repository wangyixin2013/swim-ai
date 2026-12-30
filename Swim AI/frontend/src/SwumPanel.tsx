import { useEffect, useState, useRef } from "react";
import { api } from "./api";
import type { Clip } from "./main";
type Point = [number, number, number, number?];
export type SwumData = {
  key: string;
  pipeline?: string;
  pose3d?: { review: number; flips: number };
  frames: number;
  fit?: {
    start: number;
    end: number;
    period: number;
    assumptions: string;
    peak_flexion_deg?: Record<string, { ik: number; exported: number }>;
  };
  result?: {
    mean: number;
    cycles?: { mean: number; velocity: number[]; net_force: number[] }[];
    deviation_deg?: number[];
    caution?: string;
    velocity: number[];
    net_force: number[];
    velocity_phase: number[];
    force_phase: number[];
  };
};
const links = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];
function Chart({
  values,
  phase,
  label,
  unit,
  color,
}: {
  values: number[];
  phase: number[];
  label: string;
  unit: string;
  color: string;
}) {
  const low = Math.min(0, ...values),
    high = Math.max(0, ...values);
  const y = (v: number) => 80 - (72 * (v - low)) / (high - low || 1);
  return (
    <div style={{ marginTop: 12 }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          fontSize: 13,
          gap: 8,
        }}
      >
        <strong>{label}</strong>
        <span>
          {Math.min(...values).toFixed(2)} to {Math.max(...values).toFixed(2)}{" "}
          {unit}
        </span>
      </div>
      <svg
        viewBox="0 0 600 88"
        style={{ width: "100%", display: "block" }}
        aria-label={label}
        role="img"
      >
        <path d={"M0 " + y(0) + " H600"} stroke="#b3c9d9" />
        <polyline
          points={values
            .map((v, i) => [phase[i] * 600, y(v)].join(","))
            .join(" ")}
          fill="none"
          stroke={color}
          strokeWidth="2.4"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
    </div>
  );
}
type View = {
  xyz: Point[][];
  angles: number[][];
  review: boolean[];
  visible: boolean[][];
  repairs?: {
    names: string[];
    interpolated: number[][];
    outliers: number[][];
    unsupported: number[][];
    depth_interpolated: number[][];
    depth_missing: number[][];
    collapse: boolean[];
  };
};
function ThreeView({
  route,
  i,
  seek,
}: {
  route: string;
  i: number;
  seek: (i: number) => void;
}) {
  const [view, setView] = useState<View>(),
    [yaw, rotate] = useState(30),
    [err, setErr] = useState(false);
  useEffect(() => {
    const ctrl = new AbortController();
    api<View>(route + "pose3d.json", { signal: ctrl.signal })
      .then(setView)
      .catch(() => {
        if (!ctrl.signal.aborted) setErr(true);
      });
    return () => ctrl.abort();
  }, [route]);
  if (err) return <p>3D preview unavailable. Check the project ZIP.</p>;
  if (!view || !view.xyz[i]) return <p>Loading 3D joints…</p>;
  const fixes = view.repairs;
  const labels = (ids: number[]) =>
    ids.map((k) => fixes?.names[k].replace("_", " ")).join(", ") || "none";
  const rad = (yaw * Math.PI) / 180,
    cs = Math.cos(rad),
    sn = Math.sin(rad);
  const pts = view.xyz[i].map(([x, y, z]) => [
    160 + 106 * (cs * x + sn * z),
    134 + 106 * y,
    cs * z - sn * x,
  ]);
  const colors = ["#ffbb66", "#41dfcc"];
  const next = view.review.findIndex((v, j) => v && j > i),
    first = view.review.indexOf(true);
  return (
    <section
      style={{
        background: "#102944",
        color: "#e4f4ff",
        borderRadius: 12,
        padding: 14,
        fontSize: 13,
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "baseline",
          justifyContent: "space-between",
          gap: 8,
        }}
      >
        <strong>
          {fixes ? "3D IK" : "3D pose"} · Frame {i}
        </strong>
        <span style={{ color: view.review[i] ? "#ffc678" : "#afccdf" }}>
          {view.review[i] ? "Review this pose" : "Estimated depth"}
        </span>
      </div>
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          gap: 10,
        }}
      >
        <svg
          role="img"
          aria-label="Estimated 3D skeleton, centred on the hips"
          viewBox="0 0 320 268"
          style={{ flex: "1 1 210px", height: 205, maxWidth: "100%" }}
        >
          {[50, 80, 110, 140, 170, 200, 230].map((v) => (
            <path key={v} d={"M12 " + v + "h296"} stroke="#204361" />
          ))}
          {[...links, [0, 5], [0, 6]]
            .sort(([a], [b]) => pts[b][2] - pts[a][2])
            .map(([a, b]) => (
              <line
                key={a + "_" + b}
                x1={pts[a][0]}
                y1={pts[a][1]}
                x2={pts[b][0]}
                y2={pts[b][1]}
                stroke={a % 2 === b % 2 ? colors[b % 2] : "#bad7ee"}
                strokeWidth={3.8}
                strokeLinecap="round"
              />
            ))}
          {pts.map(([x, y], j) => (
            <circle
              key={j}
              cx={x}
              cy={y}
              r={j < 5 ? 2 : 4}
              fill={j === 0 ? "white" : colors[j % 2]}
              stroke="#102944"
            />
          ))}
        </svg>
        <div style={{ flex: "1 1 185px" }}>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr 1fr",
              gap: 10,
              fontVariantNumeric: "tabular-nums",
            }}
          >
            <span>Flexion</span>
            <b style={{ color: colors[1] }}>Left</b>
            <b style={{ color: colors[0] }}>Right</b>
            {["Knee", "Elbow"].map((name, j) => (
              <div style={{ display: "contents" }} key={name}>
                <b>{name}</b>
                {[2 * j, 2 * j + 1].map((k) => (
                  <span key={k}>
                    {view.angles[i][k].toFixed(1)}°
                    {view.visible[i][k] ? "" : "*"}
                  </span>
                ))}
              </div>
            ))}
          </div>
          <p style={{ fontSize: 12, color: "#c6d9e8" }}>
            0° is straight. *{" "}
            {fixes ? "Repaired or incomplete input." : "Low visibility."}
          </p>
          <label>
            Rotate view · {yaw}°
            <input
              style={{ width: "100%", accentColor: "#41dfcc" }}
              type="range"
              min="-180"
              max="180"
              value={yaw}
              onChange={(e) => rotate(Number(e.target.value))}
            />
          </label>
        </div>
      </div>
      <div
        style={{
          display: "flex",
          gap: 10,
          alignItems: "center",
          flexWrap: "wrap",
        }}
      >
        <label style={{ flex: "1 1 140px" }}>
          Frame{" "}
          <input
            style={{ width: "100%", accentColor: "#41dfcc" }}
            type="range"
            min="0"
            max={view.xyz.length - 1}
            value={i}
            onChange={(e) => seek(Number(e.target.value))}
          />
        </label>
        {first >= 0 && (
          <button
            style={{
              color: "#ffcb88",
              background: "transparent",
              border: "1px solid #658098",
              borderRadius: 9,
              padding: 7,
            }}
            onClick={() => seek(next >= 0 ? next : first)}
          >
            Next flagged frame
          </button>
        )}
      </div>
      {fixes && (
        <div
          style={{
            borderTop: "1px solid #38546f",
            paddingTop: 8,
            lineHeight: 1.55,
            marginTop: 8,
            fontSize: 12,
          }}
        >
          <div>
            <b style={{ color: "#fdc876" }}>2D interpolation</b> ·{" "}
            {labels(fixes.interpolated[i])}
          </div>
          {fixes.unsupported[i].length > 0 && (
            <div>Unsupported · {labels(fixes.unsupported[i])}</div>
          )}
          <div>
            {fixes.collapse[i] ? "Raw 3D pose unstable. " : ""}Depth priors ·{" "}
            {fixes.depth_interpolated[i].length} interpolated ·{" "}
            {fixes.depth_missing[i].length} missing
          </div>
        </div>
      )}
    </section>
  );
}
export function SwumPanel({ clip, data }: { clip: Clip; data: SwumData }) {
  const route = "videos/" + clip.id + "/swum/" + data.key + "/";
  const [frames, setFrames] = useState<Point[][]>([]),
    [time, setTime] = useState(0),
    [error, setError] = useState("");
  const player = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    let active = true;
    api<Point[][]>(route + "skeleton.json")
      .then((r) => {
        if (active) setFrames(r);
      })
      .catch(() => {
        if (active) setError("Skeleton unavailable. Check the CSV.");
      });
    return () => {
      active = false;
    };
  }, [route]);
  useEffect(() => {
    let id = 0;
    const el = player.current;
    if (!el) return;
    function tick() {
      if (el && !el.paused) {
        setTime(el.currentTime);
        id = requestAnimationFrame(tick);
      }
    }
    el.addEventListener("play", tick);
    return () => {
      el.removeEventListener("play", tick);
      cancelAnimationFrame(id);
    };
  }, []);
  const i = Math.min(data.frames - 1, Math.floor(time * clip.fps + 1e-5)),
    p = frames[i] || [];
  const ok = (j: number) =>
    p[j] &&
    p[j][2] >= 0.3 &&
    p[j][0] >= 0 &&
    p[j][0] <= 1 &&
    p[j][1] >= 0 &&
    p[j][1] <= 1;
  const { fit, result } = data;
  const direct = data.pipeline === "direct-ik-v3";
  const [cycle, setCycle] = useState(9);
  const selected = result?.cycles?.[cycle] ?? result;
  const deviation = result?.deviation_deg?.[cycle];
  return (
    <div
      style={{
        padding: "10px",
        border: "1px solid #d8e6ef",
        borderRadius: 16,
        marginTop: 10,
      }}
    >
      <div
        style={{
          position: "relative",
          margin: "auto",
          width: "100%",
          maxWidth: (clip.width / clip.height) * 410,
        }}
      >
        <video
          ref={player}
          controls
          muted
          playsInline
          preload="metadata"
          style={{
            width: "100%",
            display: "block",
            borderRadius: 10,
            aspectRatio: clip.width / clip.height,
          }}
          src={"/api/videos/" + clip.id + "/media"}
          onLoadedMetadata={(e) => {
            e.currentTarget.currentTime = fit?.start || 0;
          }}
          onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
          onSeeked={(e) => setTime(e.currentTarget.currentTime)}
        />
        <svg
          viewBox="0 0 1000 1000"
          preserveAspectRatio="none"
          style={{
            pointerEvents: "none",
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
          }}
        >
          {links.map(
            ([a, b]) =>
              ok(a) &&
              ok(b) && (
                <line
                  key={a + "-" + b}
                  x1={p[a][0] * 1000}
                  y1={p[a][1] * 1000}
                  x2={p[b][0] * 1000}
                  y2={p[b][1] * 1000}
                  vectorEffect="non-scaling-stroke"
                  strokeWidth="2.6"
                  stroke={a % 2 ? "#42ffce" : "#ffe17e"}
                />
              ),
          )}
          {p.map(
            (v, j) =>
              ok(j) && (
                <ellipse
                  key={j}
                  cx={v[0] * 1000}
                  cy={v[1] * 1000}
                  rx="5"
                  ry={(5 * clip.width) / clip.height}
                  stroke="#132d42"
                  strokeWidth="1.3"
                  vectorEffect="non-scaling-stroke"
                  fill={v[3] ? "#ffad28" : "white"}
                />
              ),
          )}
        </svg>
      </div>
      <div
        style={{
          fontSize: 13,
          display: "flex",
          flexWrap: "wrap",
          gap: 12,
          paddingTop: 10,
          alignItems: "center",
        }}
      >
        <span>{error || "Frame " + i + " / " + (data.frames - 1)}</span>
        {fit && (
          <button
            style={{ color: "#15569c" }}
            onClick={() => {
              if (player.current) player.current.currentTime = fit.start;
            }}
          >
            Go to fitted cycle
          </button>
        )}
        <a href={"/api/" + route + "pose17.csv"} download>
          2D joints
        </a>
        {(direct || data.pipeline === "swimxyz-ik-v2") && (
          <>
            <a href={"/api/" + route + "repairs.csv"} download>
              Repairs CSV
            </a>
            <a href={"/api/" + route + "raw_lifter.csv"} download>
              Before IK CSV
            </a>
          </>
        )}
        {data.pose3d && (
          <>
            {[
              ["joints3d.csv", "3D joints"],
              ["angles3d.csv", "3D angles"],
              ...(!direct ? [["smpl.csv", "SMPL rotations"]] : []),
              ...(fit?.peak_flexion_deg
                ? [["rotation_check.csv", "Rotation check"]]
                : []),
              ...(result?.cycles ? [["cycles.csv", "10 cycles"]] : []),
            ].map(([file, name]) => (
              <a key={file} href={"/api/" + route + file} download>
                {name} CSV
              </a>
            ))}
          </>
        )}
        <a href={"/api/" + route + "project.zip"} download>
          {fit ? "SWUM project" : "Pose files"} ZIP
        </a>
      </div>
      {data.pose3d && (
        <div style={{ marginTop: 12 }}>
          <ThreeView
            route={route}
            i={i}
            seek={(index) => {
              const el = player.current;
              if (el) {
                el.pause();
                el.currentTime = (index + 0.1) / clip.fps;
                setTime(el.currentTime);
              }
            }}
          />
          <div style={{ fontSize: 12, marginTop: 6, color: "#536a7c" }}>
            {direct || data.pipeline === "swimxyz-ik-v2"
              ? "Amber dots show interpolated 2D positions. The IK skeleton uses assumed segment lengths. Depth remains uncertain."
              : "The overlay shows 2D detections. The 3D view shows the lifter estimate before SMPL fitting."}
          </div>
        </div>
      )}
      {fit?.peak_flexion_deg && (
        <details style={{ marginTop: 12, fontSize: 13 }}>
          <summary style={{ cursor: "pointer" }}>
            Peak flexion · IK and SWUM input
          </summary>
          <table
            style={{
              width: "100%",
              textAlign: "right",
              marginTop: 8,
              fontVariantNumeric: "tabular-nums",
            }}
          >
            <thead>
              <tr>
                <th style={{ textAlign: "left" }}>Joint</th>
                <th>IK</th>
                <th>SWUM input</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(fit.peak_flexion_deg).map(([name, v]) => (
                <tr key={name}>
                  <td
                    style={{ textAlign: "left", textTransform: "capitalize" }}
                  >
                    {name.replace("_", " ")}
                  </td>
                  <td>{v.ik.toFixed(1)}°</td>
                  <td>{v.exported.toFixed(1)}°</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p>
            The export uses smoothed segment directions. The rotation check CSV
            compares every input frame.
          </p>
        </details>
      )}
      {result && selected && (
        <>
          {result.caution && (
            <div
              style={{
                marginTop: 12,
                padding: 10,
                borderRadius: 6,
                background: "#fff1d6",
                color: "#7a4203",
                fontSize: 13,
              }}
            >
              {result.caution}
            </div>
          )}
          {result.cycles && (
            <div
              style={{
                display: "flex",
                alignItems: "center",
                flexWrap: "wrap",
                gap: 10,
                marginTop: 16,
                fontSize: 13,
              }}
            >
              <label>
                Simulated cycle{" "}
                <select
                  value={cycle}
                  onChange={(e) => setCycle(Number(e.target.value))}
                >
                  {result.cycles.map((_, j) => (
                    <option key={j} value={j}>
                      {j + 1} of {result.cycles!.length}
                    </option>
                  ))}
                </select>
              </label>
              <span>Mean {selected.mean.toFixed(3)} m/s</span>
              {deviation != null && (
                <span>{deviation.toFixed(1)}° off course</span>
              )}
            </div>
          )}
          <Chart
            values={selected.velocity}
            phase={result.velocity_phase}
            unit="m/s"
            color="#078980"
            label="Simulated forward velocity"
          />
          <Chart
            values={selected.net_force}
            phase={result.force_phase}
            unit="N"
            color="#276bc6"
            label="Simulated net fluid force · forward axis"
          />
          <div style={{ fontSize: 12, color: "#49617b" }}>
            {result.cycles ? "One repeated stroke" : "Final simulated cycle"} ·
            0–100% · {fit?.period.toFixed(2)} s
          </div>
        </>
      )}
      {fit && (
        <p style={{ fontSize: 13, color: "#445c75", marginBottom: 2 }}>
          {fit.assumptions} Simulation estimates only.
        </p>
      )}
    </div>
  );
}
