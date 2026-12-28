import { Ask } from "./Ask";
import { Motion } from "./Motion";
import { api } from "./api";
import { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  Waves,
  Upload,
  Video,
  MoveHorizontal,
  CircleHelp,
  ArrowUpRight,
  Trash2,
  X,
  Film,
  Search,
  Play,
  Plus,
  Check,
  BookOpen,
  LoaderCircle,
  HardDrive,
} from "lucide-react";
import "./style.css";

type Clip = {
  id: string;
  name: string;
  fps: number;
  duration: number;
  width: number;
  height: number;
  frames: number;
  mode: Mode;
  created: string;
  size: number;
};
const modes = {
  fixed: ["Fixed camera", "Stationary poolside or underwater view", Video],
  moving: ["Moving camera", "Camera follows the swimmer", MoveHorizontal],
  flume: ["Infinite pool", "Stationary camera with flowing water", Waves],
  unknown: ["Unspecified", "Use for unknown or mixed footage", CircleHelp],
} as const;
type Mode = keyof typeof modes;
const bytes = (n: number) =>
  n < 1048576 ? Math.ceil(n / 1024) + " KB" : (n / 1048576).toFixed(1) + " MB";
const duration = (n: number) =>
  Math.floor(n / 60) + ":" + String(Math.floor(n % 60)).padStart(2, "0");
function Pool() {
  return (
    <svg
      className="pool"
      aria-hidden
      viewBox="0 0 700 300"
      preserveAspectRatio="xMidYMid slice"
    >
      <defs>
        <linearGradient id="deep" x1="0" x2="1" y1=".8" y2=".05">
          <stop stopColor="#05306c" />
          <stop offset=".52" stopColor="#055dc0" />
          <stop offset="1" stopColor="#13cacc" />
        </linearGradient>
        <pattern
          id="grid"
          width="26"
          height="26"
          patternUnits="userSpaceOnUse"
          patternTransform="rotate(-41)"
        >
          <path
            d="M26 0H0V26"
            stroke="white"
            fill="none"
            opacity=".14"
            strokeWidth="1.5"
          />
        </pattern>
        <linearGradient id="shade">
          <stop stopColor="#052759" stopOpacity=".86" />
          <stop offset=".52" stopColor="#043480" stopOpacity=".46" />
          <stop offset="1" stopColor="#043480" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path fill="url(#deep)" d="M0 0H700V300H0Z" />
      <path fill="url(#grid)" d="M0 0H700V300H0Z" />
      <g transform="rotate(-41 520 152)">
        {[-198, -66, 66, 198].map((y) => (
          <g key={y}>
            <path
              d={"M100 " + (154 + y) + "h900"}
              stroke="#001f55"
              strokeWidth="12"
              opacity=".3"
            />
            <path
              d={"M100 " + (150 + y) + "h900"}
              stroke="#003679"
              strokeWidth="7"
            />
            <path
              d={"M100 " + (150 + y) + "h900"}
              stroke="#e0fbff"
              strokeWidth="7"
              strokeDasharray="6 2"
            />
            <path
              d={"M100 " + (150 + y) + "h900"}
              stroke="#ff8a45"
              strokeWidth="7"
              strokeDasharray="6 2 6 2 6 2 6 2 6 2 6 138"
            />
          </g>
        ))}
        {[-132, 0, 132].map((y) => (
          <path
            key={y}
            d={"M55 " + (150 + y) + "H646m0 -24v48"}
            stroke="#023c86"
            strokeWidth="11"
            opacity=".6"
          />
        ))}
      </g>
      <path fill="url(#shade)" d="M0 0H700V300H0Z" />
    </svg>
  );
}
function App() {
  const [tab, setTab] = useState("playback");
  const [clips, setClips] = useState<Clip[]>([]),
    [filter, setFilter] = useState(""),
    [error, setError] = useState(""),
    [db, setDb] = useState("");
  const [file, setFile] = useState<File | null>(null),
    [mode, setMode] = useState<Mode>("unknown"),
    [busy, setBusy] = useState(false),
    [drag, setDrag] = useState(false);
  const [selected, setSelected] = useState<Clip | null>(null),
    [failed, setFailed] = useState(false);
  const input = useRef<HTMLInputElement>(null),
    dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    Promise.all([api<Clip[]>("videos"), api<{ database: string }>("health")])
      .then(([items, h]) => {
        setClips(items);
        setDb(h.database);
      })
      .catch(() =>
        setError(
          "Could not reach the local server. Restart SwimAI and refresh this page.",
        ),
      );
  }, []);
  useEffect(() => {
    if (selected) {
      setFailed(false);
      dialog.current?.showModal();
    } else {
      dialog.current?.close();
      setTab("playback");
    }
  }, [selected]);
  function choose(f?: File) {
    if (!f || busy) return;
    setFile(null);
    if (
      !/\.(mp4|mov|webm|avi|m4v)$/i.test(f.name) ||
      !f.size ||
      f.size > 250 * 1048576
    ) {
      setError("Select a non-empty MP4, MOV, M4V, WebM or AVI up to 250 MiB.");
      return;
    }
    setError("");
    setFile(f);
  }
  async function save() {
    if (!file || busy) return;
    setBusy(true);
    setError("");
    const body = new FormData();
    body.append("file", file);
    body.append("mode", mode);
    try {
      const clip = await api<Clip>("videos", { method: "POST", body });
      setClips((prev) => [clip, ...prev.filter((c) => c.id !== clip.id)]);
      setFile(null);
      setMode("unknown");
      setFilter("");
      setSelected(clip);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function remove(c: Clip) {
    if (
      !confirm(
        "Delete the saved copy of “" +
          c.name +
          "” from SwimAI? The original stays on your computer.",
      )
    )
      return;
    setError("");
    try {
      await api("videos/" + c.id, { method: "DELETE" });
      setClips((prev) => prev.filter((x) => x.id !== c.id));
    } catch (e) {
      setError((e as Error).message);
    }
  }
  const visible = clips.filter((c) =>
    c.name.toLowerCase().includes(filter.trim().toLowerCase()),
  );
  return (
    <>
      <header>
        <nav>
          <div className="brand">
            <span>
              <Waves size={25} />
            </span>
            SwimAI
          </div>
          <span className="status">
            <i className={db ? "on" : ""} />
            {db ? "Local server" : "Connecting"}
          </span>
          <a href="/docs" target="_blank" rel="noreferrer">
            <BookOpen size={16} /> API docs <ArrowUpRight size={15} />
          </a>
        </nav>
      </header>
      <main>
        <h1>Video library</h1>
        <p className="intro">
          Import a swim clip and record how it was filmed.
        </p>
        <div className="workflow">
          <section
            className={"drop " + (drag ? "drag" : "")}
            onDragOver={(e) => {
              e.preventDefault();
              setDrag(true);
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDrag(false);
              choose(e.dataTransfer.files[0]);
            }}
          >
            <Pool />
            <input
              hidden
              ref={input}
              type="file"
              accept=".mp4,.m4v,.mov,.webm,.avi"
              onChange={(e) => {
                choose(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
            <div className="stage">
              <div className="eyebrow">
                <Upload size={16} /> VIDEO IMPORT
              </div>
              <h2 title={file?.name}>
                {file ? file.name : "Drop a clip here"}
              </h2>
              <p>
                {file
                  ? bytes(file.size)
                  : "MP4, MOV, M4V, WebM or AVI · Up to 250 MiB"}
              </p>
              <div className="actions">
                {file ? (
                  <>
                    <button
                      className="primary"
                      disabled={!db || busy}
                      onClick={save}
                    >
                      {busy ? (
                        <LoaderCircle className="spin" />
                      ) : (
                        <Check size={18} />
                      )}
                      {busy ? "Saving…" : "Save to library"}
                    </button>
                    <button
                      className="cancel"
                      disabled={busy}
                      onClick={() => {
                        setFile(null);
                        setError("");
                      }}
                    >
                      Cancel
                    </button>
                  </>
                ) : (
                  <button
                    className="primary"
                    onClick={() => input.current?.click()}
                  >
                    <Plus size={19} />
                    Choose video
                  </button>
                )}
              </div>
            </div>
          </section>
          <section className="setup">
            <h2>Recording setup</h2>
            {(Object.keys(modes) as Mode[]).map((k) => {
              const [name, desc, Icon] = modes[k];
              return (
                <label key={k} className={mode === k ? "active" : ""}>
                  <Icon size={19} />
                  <span>
                    {name}
                    <small>{desc}</small>
                  </span>
                  <input
                    type="radio"
                    name="mode"
                    checked={k === mode}
                    disabled={busy}
                    onChange={() => setMode(k)}
                  />
                </label>
              );
            })}
          </section>
        </div>
        {error && <p role="alert">{error}</p>}
        <div className="bar">
          <h2>
            Saved clips <em>{clips.length}</em>
          </h2>
          <label className="search">
            <Search size={17} />
            <input
              aria-label="Search clips"
              placeholder="Search clips"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            />
          </label>
        </div>
        <section className="list">
          {visible.length === 0 ? (
            <div className="empty">
              <Film size={28} />
              <strong>
                {clips.length ? "No matching videos" : "No clips yet"}
              </strong>
              <span>
                {clips.length
                  ? "Try another filename."
                  : "Your saved videos and recording details will appear here."}
              </span>
            </div>
          ) : (
            visible.map((c) => (
              <article key={c.id}>
                <button className="row" onClick={() => setSelected(c)}>
                  <span className="thumb">
                    <img alt="" src={"/api/videos/" + c.id + "/preview"} />
                    <Play size={17} fill="white" />
                  </span>
                  <span className="name">
                    {c.name}
                    <small>
                      {c.width} × {c.height} · {c.fps.toFixed(2)} fps ·{" "}
                      {bytes(c.size)}
                    </small>
                  </span>
                  <span className="mode">{modes[c.mode][0]}</span>
                  <span>{duration(c.duration)}</span>
                </button>
                <button
                  className="del"
                  title="Delete saved copy"
                  aria-label={"Delete " + c.name}
                  onClick={() => remove(c)}
                >
                  <Trash2 size={17} />
                </button>
              </article>
            ))
          )}
        </section>
        <footer>
          <HardDrive size={16} />{" "}
          {db === "postgresql" ? "PostgreSQL" : "SQLite"} · Video files stay on
          this computer
        </footer>
      </main>
      <dialog ref={dialog} onClose={() => setSelected(null)}>
        {selected && (
          <>
            <div className="detail">
              <h2>{selected.name}</h2>
              <button aria-label="Close" onClick={() => setSelected(null)}>
                <X />
              </button>
            </div>
            <div className="switch">
              <button
                aria-pressed={tab === "playback"}
                onClick={() => setTab("playback")}
              >
                Playback
              </button>
              <button
                aria-pressed={tab === "motion"}
                onClick={() => setTab("motion")}
              >
                Motion analysis
              </button>
              <button
                aria-pressed={tab === "chat"}
                onClick={() => setTab("chat")}
              >
                Ask SwimAI
              </button>
            </div>
            {tab === "chat" ? (
              <Ask key={selected.id} id={selected.id} />
            ) : tab === "motion" ? (
              <Motion key={selected.id} clip={selected} />
            ) : (
              <>
                <video
                  controls
                  preload="metadata"
                  poster={"/api/videos/" + selected.id + "/preview"}
                  src={"/api/videos/" + selected.id + "/media"}
                  onError={() => setFailed(true)}
                />
                {failed && (
                  <p>Browser playback unavailable. Try an H.264 MP4.</p>
                )}
                <dl>
                  {Object.entries({
                    "Recording setup": modes[selected.mode][0],
                    Dimensions: selected.width + " × " + selected.height,
                    Duration: selected.duration.toFixed(2) + " s",
                    "Frame rate": selected.fps.toFixed(2) + " fps",
                    Frames: selected.frames,
                    "File size": bytes(selected.size),
                  }).map(([k, v]) => (
                    <div key={k}>
                      <dt>{k}</dt>
                      <dd>{v}</dd>
                    </div>
                  ))}
                </dl>
              </>
            )}
          </>
        )}
      </dialog>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
