import { Thread } from "./Thread";
import { api } from "./api";
import { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  Waves,
  Upload,
  ArrowUpRight,
  Trash2,
  Film,
  Search,
  Play,
  Plus,
  BookOpen,
  LoaderCircle,
  ChevronRight,
} from "lucide-react";
import "./style.css";
import "./conversation.css";
export type Clip = {
  id: string;
  name: string;
  fps: number;
  duration: number;
  width: number;
  height: number;
  size: number;
  mode: string;
};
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
  const [clips, setClips] = useState<Clip[]>([]),
    [filter, setFilter] = useState(""),
    [db, setDb] = useState(""),
    [error, setError] = useState("");
  const [drag, setDrag] = useState(false),
    [busy, setBusy] = useState("");
  const [opened, setOpened] = useState<string[]>([]);
  const [selected, setSelected] = useState(location.hash.slice(1));
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    function route() {
      setSelected(location.hash.slice(1));
      window.scrollTo(0, 0);
    }
    window.addEventListener("hashchange", route);
    Promise.all([api<Clip[]>("videos"), api<{ database: string }>("health")])
      .then(([v, h]) => {
        setClips(v);
        setDb(h.database);
      })
      .catch(() =>
        setError("Could not reach SwimAI. Restart the local server."),
      );
    return () => window.removeEventListener("hashchange", route);
  }, []);
  async function add(files: File[]) {
    if (!files.length || busy) return;
    setError("");
    setFilter("");
    const errors: string[] = [];
    for (const [i, f] of files.entries()) {
      setBusy("Saving " + (i + 1) + " of " + files.length);
      try {
        if (!f.size || f.size > 250 * 1048576)
          throw new Error("Choose a nonempty clip up to 250 MiB.");
        const body = new FormData();
        body.append("file", f);
        const clip = await api<Clip>("videos", { method: "POST", body });
        setClips((prev) => [clip, ...prev]);
      } catch (e) {
        errors.push(f.name + " · " + (e as Error).message);
      }
    }
    setBusy("");
    setError(errors.join("\n"));
  }
  async function remove(c: Clip) {
    if (
      !confirm(
        "Delete the saved copy of " +
          c.name +
          " and its analysis and chat history? The original file stays on your computer.",
      )
    )
      return;
    try {
      await api("videos/" + c.id, { method: "DELETE" });
      setClips((prev) => prev.filter((x) => x.id !== c.id));
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  }
  useEffect(() => {
    if (!selected)
      api<string[]>("threads")
        .then(setOpened)
        .catch(() => {});
  }, [selected]);
  const clip = clips.find((c) => c.id === selected);
  if (clip) return <Thread key={clip.id} clip={clip} />;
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
        <p className="intro">Analyze a clip in 3D and ask about your stroke.</p>
        <section
          className={"drop upload-area " + (drag ? "drag" : "")}
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            add(Array.from(e.dataTransfer.files));
          }}
        >
          <Pool />
          <input
            hidden
            ref={input}
            type="file"
            multiple
            accept=".mp4,.m4v,.mov,.webm,.avi"
            onChange={(e) => {
              add(Array.from(e.target.files || []));
              e.target.value = "";
            }}
          />
          <div className="stage">
            <div className="eyebrow">
              <Upload size={16} /> VIDEO IMPORT
            </div>
            <h2>Drop swim videos here</h2>
            <p>MP4, MOV, M4V, WebM or AVI · 250 MiB per clip</p>
            <div className="actions">
              <button
                className="primary"
                disabled={!!busy || !db}
                onClick={() => input.current?.click()}
              >
                {busy ? (
                  <LoaderCircle className="spin" size={17} />
                ) : (
                  <Plus size={18} />
                )}
                {busy || "Choose videos"}
              </button>
            </div>
          </div>
        </section>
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
          {!visible.length ? (
            <div className="empty">
              <Film size={28} />
              <strong>
                {clips.length ? "No matching videos" : "No clips yet"}
              </strong>
              <span>
                {clips.length
                  ? "Try another filename."
                  : "Each video gets its own saved chat."}
              </span>
            </div>
          ) : (
            visible.map((c) => (
              <article key={c.id}>
                <button
                  className="row"
                  onClick={() => {
                    location.hash = c.id;
                  }}
                >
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
                  <span>{duration(c.duration)}</span>
                  <span className="openclip">
                    {opened.includes(c.id) ? "Open chat" : "Analyze 3D"}{" "}
                    <ChevronRight size={16} />
                  </span>
                </button>
                <button
                  className="del"
                  aria-label={"Delete " + c.name}
                  onClick={() => remove(c)}
                >
                  <Trash2 size={17} />
                </button>
              </article>
            ))
          )}
        </section>
        <footer>Videos and conversations are stored on this computer.</footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
