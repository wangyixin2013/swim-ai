import { useEffect, useRef, useState, useMemo } from "react";
import { Download, Play, Pause } from "lucide-react";
import { api } from "./api";
import type { Clip } from "./main";
type Sample = {
  frame_index?: number;
  left_hip_score?: number;
  right_hip_score?: number;
  left_shoulder_score?: number;
  right_shoulder_score?: number;
  pose_rejection?: string;
  speed_gap?: string;
  raw_speed_px_s?: number | null;
  speed_source?: "tracked" | "linear" | "missing";
  seconds: number;
  speed_px_s: number | null;
  point: [number, number] | null;
  relative_percent: number | null;
};
type Run = {
  settings: { start: number; end: number; camera: string; target?: string };
  samples: Sample[];
  usable: number;
  width: number;
  height: number;
};
function Summary({ data, clip }: { data: Run; clip: Clip }) {
  const base = "/api/videos/" + clip.id;
  const { start, end } = data.settings;
  const rows = data.samples;
  const [t, setTime] = useState(start),
    [playing, setPlaying] = useState(false),
    [fallback, setFallback] = useState(false);
  const player = useRef<HTMLVideoElement>(null);
  const n = Math.max(
    0,
    Math.min(
      rows.length - 1,
      Math.round(
        ((t - rows[0].seconds) /
          (rows[rows.length - 1].seconds - rows[0].seconds)) *
          (rows.length - 1),
      ),
    ),
  );
  const current = rows[n];
  useEffect(() => {
    if (!playing) return;
    let id = 0,
      prev = performance.now(),
      time = t;
    function tick(now: number) {
      const el = player.current;
      if (fallback) time += (now - prev) / 1000;
      else if (el) time = el.currentTime;
      prev = now;
      if (time >= end) {
        el?.pause();
        setTime(end);
        setPlaying(false);
        return;
      }
      setTime(time);
      id = requestAnimationFrame(tick);
    }
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, fallback]);
  function seek(time: number) {
    const value = Math.max(start, Math.min(end, time));
    setTime(value);
    if (player.current) player.current.currentTime = value;
    if (fallback) setPlaying(false);
  }
  function toggle() {
    if (t >= end - 0.025) seek(start);
    if (fallback) {
      setPlaying(!playing);
      return;
    }
    const el = player.current;
    if (!el) return;
    if (playing) el.pause();
    else el.play().catch(() => setFallback(true));
  }
  const x = (time: number) => (700 * (time - start)) / (end - start);
  const { path, y } = useMemo(() => {
    const vals = rows.flatMap((r) =>
      r.speed_px_s == null ? [] : [r.speed_px_s],
    );
    const low = Math.min(...vals, 0),
      high = Math.max(...vals, 1);

    const y = (v: number) => 70 - (62 * (v - low)) / (high - low);
    const path = rows
      .map((r, i) =>
        r.speed_px_s === null
          ? ""
          : (rows[i - 1]?.speed_px_s == null ? "M" : "L") +
            x(r.seconds).toFixed(1) +
            " " +
            y(r.speed_px_s).toFixed(1),
      )
      .join(" ");
    return { path, y };
  }, [rows, start, end]);
  function download() {
    const extra = rows[0].frame_index !== undefined;
    const audit = rows[0].speed_source !== undefined;
    const header =
      "seconds,speed_px_s,relative_percent" +
      (extra
        ? ",frame_index,hip_x_fraction,hip_y_fraction,left_hip_score,right_hip_score,left_shoulder_score,right_shoulder_score,pose_rejection,speed_gap"
        : "") +
      (audit ? ",raw_speed_px_s,speed_source" : "");
    const csv =
      header +
      "\n" +
      rows
        .map((r) =>
          [
            r.seconds,
            r.speed_px_s,
            r.relative_percent,
            ...(extra
              ? [
                  r.frame_index,
                  r.point?.[0],
                  r.point?.[1],
                  r.left_hip_score,
                  r.right_hip_score,
                  r.left_shoulder_score,
                  r.right_shoulder_score,
                  r.pose_rejection,
                  r.speed_gap,
                ]
              : []),
            ...(audit ? [r.raw_speed_px_s, r.speed_source] : []),
          ].join(","),
        )
        .join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download =
      (data.settings.target === "waist" ? "waist-" : "motion-") +
      clip.id.slice(0, 8) +
      "-" +
      start +
      ".csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  return (
    <div className="replay">
      <div className="movie" onClick={toggle}>
        <div
          className="picture"
          style={{
            aspectRatio: clip.width + "/" + clip.height,
            width: "min(100%, " + (39 * clip.width) / clip.height + "vh)",
          }}
        >
          {fallback ? (
            <img
              alt="Tracked frame"
              src={base + "/frame?seconds=" + current.seconds}
            />
          ) : (
            <video
              playsInline
              muted
              ref={player}
              preload="auto"
              src={base + "/media"}
              onLoadedMetadata={(e) => {
                e.currentTarget.currentTime = start;
              }}
              onPlay={() => setPlaying(true)}
              onPause={() => setPlaying(false)}
              onEnded={() => {
                setTime(end);
                setPlaying(false);
              }}
              onError={() => setFallback(true)}
            />
          )}
          {current.point && (
            <span
              className="reticle"
              style={{
                left: current.point[0] * 100 + "%",
                top: current.point[1] * 100 + "%",
              }}
            />
          )}
        </div>
        <div className="reading">
          {current.speed_px_s === null
            ? "Tracking gap"
            : current.speed_px_s.toFixed(1) +
              " px/s" +
              (current.speed_source === "linear" ? " · Interpolated" : "")}
        </div>
      </div>
      <div className="transport">
        <button onClick={toggle} aria-label={playing ? "Pause" : "Play"}>
          {playing ? (
            <Pause size={17} />
          ) : (
            <Play fill="currentColor" size={17} />
          )}
        </button>
        <span>{t.toFixed(2)} s</span>
        <input
          aria-label="Seek video"
          type="range"
          min={start}
          max={end}
          step={0.01}
          value={t}
          onChange={(e) => seek(+e.target.value)}
        />
        <span>{end.toFixed(2)} s</span>
      </div>
      <div className="graph">
        <div className="statline">
          <b>
            {data.settings.target === "waist"
              ? "Waist speed"
              : "Projected speed"}
          </b>
          <span>
            {data.usable}/{rows.length} samples · {data.width} × {data.height}{" "}
            px
          </span>
          <button aria-label="Download CSV" onClick={download}>
            <Download size={15} /> CSV
          </button>
        </div>
        <svg
          viewBox="0 0 700 80"
          preserveAspectRatio="none"
          role="img"
          aria-label="Signed speed over time"
          onClick={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            seek(
              start + ((end - start) * (e.clientX - rect.left)) / rect.width,
            );
          }}
        >
          {[8, 39, 70].map((a) => (
            <path
              key={a}
              d={"M0 " + a + "h700"}
              stroke="#dfebf3"
              strokeDasharray="4 4"
            />
          ))}
          <path d={"M0 " + y(0) + "h700"} stroke="#acc4d5" />
          <path
            d={path}
            stroke="#038d94"
            strokeWidth="2.5"
            vectorEffect="non-scaling-stroke"
            fill="none"
          />
          <path d={"M" + x(t) + " 0v80"} stroke="#1762cb" strokeWidth="2" />
          {current.speed_px_s !== null && (
            <circle cx={x(t)} cy={y(current.speed_px_s)} r={4} fill="#1762cb" />
          )}
        </svg>
        <div className="axis">
          <span>{start.toFixed(2)} s</span>
          <span>Image motion · px/s</span>
          <span>{end.toFixed(2)} s</span>
        </div>
      </div>
    </div>
  );
}
export function Replay({ clip, run }: { clip: Clip; run: string }) {
  const [data, setData] = useState<Run | null>(null),
    [error, setError] = useState("");
  useEffect(() => {
    api<Run>("videos/" + clip.id + "/runs/" + run)
      .then(setData)
      .catch((e) => setError(e.message));
  }, [clip.id, run]);
  return data ? (
    <Summary data={data} clip={clip} />
  ) : (
    <p>{error || "Loading analysis…"}</p>
  );
}
