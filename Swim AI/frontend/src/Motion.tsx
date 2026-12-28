import { useEffect, useRef, useState, type PointerEvent } from "react";
import { Activity, Download, RotateCcw } from "lucide-react";
import { api } from "./api";
import "./motion.css";

type Box = [number, number, number, number];
type Point = [number, number];
type Camera = "fixed" | "moving";
type Run = {
  settings: {
    camera: Camera;
    start: number;
    seconds: number;
    torso: Box;
    band: Box | null;
  };
  width: number;
  height: number;
  usable: number;
  samples: {
    seconds: number;
    speed_px_s: number | null;
    relative_percent: number | null;
    points: Point[];
  }[];
};

function Plot({
  run,
  i,
  seek,
}: {
  run: Run;
  i: number;
  seek: (index: number) => void;
}) {
  const samples = run.samples;
  const relative = samples.every((s) => s.relative_percent !== null);
  const values = samples.map((s) =>
    relative ? s.relative_percent : s.speed_px_s,
  );
  const available = values.filter((v): v is number => v !== null);
  const high = Math.ceil(Math.max(relative ? 100 : 1, ...available)),
    low = Math.floor(Math.min(0, ...available));
  const x = (n: number) => (n * 560) / (samples.length - 1),
    y = (v: number) => 8 + (94 * (high - v)) / (high - low);
  const current = values[i];
  return (
    <div className="plot">
      <div className="line">
        <b>{relative ? "Relative speed" : "Projected speed"}</b>
        <strong>
          {current === null
            ? "Tracking gap"
            : current.toFixed(1) + (relative ? "%" : " px/s")}
        </strong>
      </div>
      <div
        className="chart"
        onClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          seek(
            Math.min(
              samples.length - 1,
              Math.max(
                0,
                Math.round(
                  ((samples.length - 1) * (e.clientX - r.left)) / r.width,
                ),
              ),
            ),
          );
        }}
      >
        <svg
          viewBox="0 0 560 110"
          preserveAspectRatio="none"
          aria-label="Speed over time"
        >
          {[8, 55, 102].map((a) => (
            <path key={a} d={"M0 " + a + " H560"} stroke="#d4e3ef" />
          ))}
          {relative && (
            <path
              d={"M0 " + y(100) + " H560"}
              stroke="#6888aa"
              strokeDasharray="5 5"
            />
          )}
          {values.map((v, n) =>
            v === null ? null : (
              <g key={n}>
                {n > 0 && values[n - 1] !== null && (
                  <line
                    x1={x(n - 1)}
                    x2={x(n)}
                    y1={y(values[n - 1]!)}
                    y2={y(v)}
                    stroke="#007b87"
                    strokeWidth="2.6"
                  />
                )}
                <circle
                  cx={x(n)}
                  cy={y(v)}
                  r={n === i ? 5 : 1.6}
                  fill="#007b87"
                />
              </g>
            ),
          )}
          <path d={"M" + x(i) + " 0 V110"} stroke="#1266d6" strokeWidth={2} />
        </svg>
      </div>
      <div className="line">
        <small>{samples[0].seconds.toFixed(2)} s</small>
        <b>{samples[i].seconds.toFixed(2)} s</b>
        <small>{samples.at(-1)!.seconds.toFixed(2)} s</small>
      </div>
      <input
        type="range"
        min={0}
        max={samples.length - 1}
        value={i}
        aria-label="Review tracking"
        onChange={(e) => seek(+e.target.value)}
      />
      <p>
        {relative
          ? "100% is the mean projected speed over this interval."
          : "Gaps prevent normalization. Missing speeds are left blank."}{" "}
        Review the dots for drift. Values describe waist motion in the image,
        not water speed.
      </p>
    </div>
  );
}

export function Motion({
  clip,
}: {
  clip: { id: string; mode: string; duration: number };
}) {
  const url = "videos/" + clip.id;
  const [camera, setCamera] = useState(clip.mode),
    [start, setStart] = useState("0"),
    [seconds, setSeconds] = useState(4);
  const [torso, setTorso] = useState<Box | null>(null),
    [band, setBand] = useState<Box | null>(null);
  const [target, setTarget] = useState<"torso" | "band">("torso");
  const [run, setRun] = useState<Run | null>(null),
    [review, setReview] = useState(false),
    [index, setIndex] = useState(0);
  const [busy, setBusy] = useState(true),
    [error, setError] = useState(""),
    [loaded, setLoaded] = useState(""),
    [broken, setBroken] = useState("");
  const origin = useRef<Point | null>(null);
  const sample = review ? run?.samples[index] : null;
  const src =
    "/api/" + url + "/frame?seconds=" + (sample?.seconds ?? Number(start));
  const ready = loaded === src && broken !== src;
  function show(data: Run) {
    setRun(data);
    setReview(true);
    setIndex(0);
    setCamera(data.settings.camera);
    setStart(String(data.settings.start));
    setSeconds(data.settings.seconds);
    setTorso(data.settings.torso);
    setBand(data.settings.band);
    setTarget("torso");
    setError("");
  }
  useEffect(() => {
    let live = true;
    api<Run | null>(url + "/velocity")
      .then((r) => {
        if (live && r) show(r);
      })
      .catch((e) => {
        if (live) setError(e.message);
      })
      .finally(() => {
        if (live) setBusy(false);
      });
    return () => {
      live = false;
    };
  }, [url]);
  if (clip.mode === "flume")
    return (
      <p className="note">
        In an infinite pool a swimmer can hold position against the current.
        This tracker needs a fixed or panning view of a swimmer travelling down
        a pool. Water speed is unavailable here.
      </p>
    );
  function xy(e: PointerEvent<HTMLDivElement>): Point {
    const r = e.currentTarget.getBoundingClientRect();
    const bound = (v: number) => Math.min(1, Math.max(0, v));
    return [
      bound((e.clientX - r.left) / r.width),
      bound((e.clientY - r.top) / r.height),
    ];
  }
  function move(e: PointerEvent<HTMLDivElement>) {
    if (!origin.current) return;
    const [x, y] = xy(e),
      [a, b] = origin.current;
    const box: Box = [
      Math.min(x, a),
      Math.min(y, b),
      Math.abs(a - x),
      Math.abs(b - y),
    ];
    (target === "torso" ? setTorso : setBand)(box);
  }
  async function analyze() {
    setBusy(true);
    setError("");
    try {
      show(
        await api<Run>(url + "/velocity", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            camera,
            start: +start,
            seconds,
            torso,
            band: camera === "moving" ? band : null,
          }),
        }),
      );
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="motion" aria-busy={busy}>
      {review && run ? (
        <div className="line">
          <b>
            {run.settings.camera === "moving" ? "Moving" : "Fixed"} camera ·{" "}
            {run.usable}/{run.samples.length} usable
          </b>
          <button onClick={() => setReview(false)}>
            <RotateCcw size={15} />
            Adjust
          </button>
        </div>
      ) : (
        <>
          <fieldset disabled={busy}>
            <label>
              Camera
              <select
                value={camera}
                onChange={(e) => {
                  setCamera(e.target.value);
                  setTarget("torso");
                  setBand(null);
                }}
              >
                <option value="unknown" disabled>
                  Choose view
                </option>
                <option value="fixed">Fixed</option>
                <option value="moving">Moving</option>
              </select>
            </label>
            <label>
              Start (s)
              <input
                type="number"
                min={0}
                max={clip.duration}
                step={0.1}
                value={start}
                onChange={(e) => {
                  setStart(e.target.value);
                  setTorso(null);
                  setBand(null);
                  setTarget("torso");
                  setError("");
                }}
              />
            </label>
            <label>
              Length
              <select
                value={seconds}
                onChange={(e) => setSeconds(+e.target.value)}
              >
                {[1, 2, 3, 4, 5, 6].map((v) => (
                  <option key={v} value={v}>
                    {v} s
                  </option>
                ))}
              </select>
            </label>
          </fieldset>
          <div className="line tools">
            <button
              aria-pressed={target === "torso"}
              onClick={() => setTarget("torso")}
            >
              1 · Waist {torso ? "✓" : ""}
            </button>
            {camera === "moving" && (
              <button
                aria-pressed={target === "band"}
                onClick={() => setTarget("band")}
              >
                2 · Pool {band ? "✓" : ""}
              </button>
            )}
          </div>
          <p>
            {target === "torso"
              ? "Drag a tight box around a textured part of the waist or swimsuit. Use one continuous view."
              : "Drag across a wide strip of pool floor or wall. Avoid swimmers, ripples and overlays."}
          </p>
        </>
      )}
      <div className="frameWrap">
        <div
          className={"markFrame" + (review ? " review" : "")}
          onPointerDown={(e) => {
            if (!e.isPrimary || e.button !== 0 || review || !ready || busy)
              return;
            e.currentTarget.setPointerCapture(e.pointerId);
            origin.current = xy(e);
            setError("");
          }}
          onPointerMove={move}
          onPointerUp={(e) => {
            if (!origin.current) return;
            move(e);
            origin.current = null;
            if (camera === "moving" && target === "torso" && !band)
              setTarget("band");
          }}
          onPointerCancel={() => (origin.current = null)}
        >
          <img
            key={src}
            alt="Tracking frame"
            src={src}
            draggable={false}
            onLoad={() => {
              setLoaded(src);
              setBroken("");
            }}
            onError={() => setBroken(src)}
          />
          {ready &&
            !review &&
            [torso, band].map(
              (box, n) =>
                box && (
                  <span
                    key={n}
                    className={"box box" + n}
                    style={{
                      left: box[0] * 100 + "%",
                      top: box[1] * 100 + "%",
                      width: box[2] * 100 + "%",
                      height: box[3] * 100 + "%",
                    }}
                  />
                ),
            )}
          {ready &&
            sample?.points.map(([x, y], n) => (
              <i key={n} style={{ left: x * 100 + "%", top: y * 100 + "%" }} />
            ))}
        </div>
      </div>
      {broken === src && (
        <p role="alert">Frame unavailable. Try an earlier start.</p>
      )}
      {error && <p role="alert">{error}</p>}
      {review && run ? (
        <>
          <Plot run={run} i={index} seek={setIndex} />
          <div className="line">
            <small>
              OpenCV · {run.width} × {run.height} px
            </small>
            <a href={"/api/" + url + "/velocity.csv"} download>
              <Download size={16} />
              Download CSV
            </a>
          </div>
        </>
      ) : (
        <div className="line end">
          <button
            className="run"
            disabled={
              busy ||
              !ready ||
              !torso ||
              !start ||
              +start < 0 ||
              camera === "unknown" ||
              (camera === "moving" && !band)
            }
            onClick={analyze}
          >
            <Activity size={17} />
            {busy ? "Working…" : "Run tracking"}
          </button>
          {run ? (
            <button disabled={busy} onClick={() => show(run)}>
              Last result
            </button>
          ) : (
            <small>
              {camera === "unknown"
                ? "Choose the camera setup."
                : "OpenCV · up to 6 seconds"}
            </small>
          )}
        </div>
      )}
    </div>
  );
}
