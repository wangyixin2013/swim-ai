import { useEffect, useState, useRef } from "react";
import {
  ArrowLeft,
  ArrowUp,
  RefreshCw,
  Waves,
  LoaderCircle,
  ChevronDown,
} from "lucide-react";
import { api } from "./api";
import type { Clip } from "./main";
import { SwumPanel, type SwumData } from "./SwumPanel";
import { Replay } from "./Replay";
type Message = {
  role: "user" | "assistant";
  kind?: string;
  text: string;
  run?: string;
  target?: string;
  swum?: SwumData;
  source?: string;
  evidence?: { name: string; result: string }[];
};
type State = {
  job: null | { state: string; progress: number; target?: string };
  replying: boolean;
  messages: Message[];
};

export function Thread({ clip }: { clip: Clip }) {
  const path = "videos/" + clip.id;
  const [state, setState] = useState<State | null>(null),
    [question, setQuestion] = useState(""),
    [error, setError] = useState(""),
    [pending, setPending] = useState(""),
    [retry, setRetry] = useState(0);

  const job = state?.job;
  const busy = !!job || !!pending || !!state?.replying || !state;
  const messages = state?.messages || [];
  const latest = messages.map((m) => !!m.run).lastIndexOf(true);
  const hipMode =
    [...messages]
      .reverse()
      .find((m) => m.kind === "analysis" || m.kind === "notice")?.target ===
    "waist";
  const showEnd = useRef(false);
  useEffect(() => {
    let active = true;
    async function open() {
      try {
        const res = await api<State>(path + "/open", { method: "POST" });
        if (active) {
          setState(res);
          if (res.messages.length > 1) showEnd.current = true;
        }
      } catch (e) {
        if (active) setError((e as Error).message);
      }
    }
    open();
    return () => {
      active = false;
    };
  }, [path, retry]);
  useEffect(() => {
    if (!job && !state?.replying) return;
    let active = true;
    const id = window.setTimeout(async () => {
      try {
        const res = await api<State>(path + "/thread");
        if (active) setState(res);
      } catch (e) {
        if (active)
          setError("Connection interrupted. Reconnect to see the result.");
      }
    }, 650);
    return () => {
      active = false;
      window.clearTimeout(id);
    };
  }, [state, retry]);
  useEffect(() => {
    if (showEnd.current || messages.length > 1 || pending)
      window.scrollTo(0, document.documentElement.scrollHeight);
  }, [messages.length, pending, !!job]);
  async function send(text: string, again = false) {
    if (busy || (!again && !text.trim())) return;
    setError("");
    setPending(again ? "rerun" : text.trim());
    setQuestion("");
    try {
      const res = await api<State>(
        path + (again ? "/open?again=true" : "/message"),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: again ? undefined : JSON.stringify({ question: text.trim() }),
        },
      );
      setState(res);
    } catch (e) {
      setError((e as Error).message);
      if (!again) setQuestion(text);
    } finally {
      setPending("");
    }
  }
  return (
    <div className="thread">
      <header>
        <nav>
          <a className="back" href="#">
            <ArrowLeft size={18} />
            Library
          </a>
          <div className="clipTitle">
            {clip.name}
            <small>
              {clip.duration.toFixed(2)} s · {clip.fps.toFixed(2)} fps
            </small>
          </div>
          <button
            className="again"
            disabled={busy}
            onClick={() => send("", true)}
          >
            <RefreshCw size={15} />
            Analyze 3D
          </button>
        </nav>
      </header>
      <main className="transcript">
        {messages.map((m, i) =>
          m.role === "user" ? (
            <div className="bubble" key={i}>
              {m.text}
            </div>
          ) : (
            <div className="assistant" key={i}>
              <div className="assistantLabel">
                <span>
                  <Waves size={17} />
                </span>
                SwimAI{" "}
                <small>
                  {m.swum
                    ? m.swum.pipeline
                      ? m.swum.pipeline === "direct-ik-v3"
                        ? "3D · Direct IK → SWUM"
                        : m.swum.pipeline === "swimxyz-ik-v2"
                          ? "Previous 3D · IK + SMPL"
                          : "Previous 3D · SwimXYZ + SMPL"
                      : "Previous SWUM · 2D fit"
                    : m.run
                      ? m.target === "waist"
                        ? "Waist · ViTPose"
                        : "Motion · Contrast"
                      : m.source === "tools"
                        ? "Tool output"
                        : m.source === "measurements"
                          ? "Tracking data"
                          : m.source || ""}
                </small>
              </div>
              {m.run &&
                (i === latest ? (
                  <Replay run={m.run} clip={clip} />
                ) : (
                  <details>
                    <summary>
                      Previous analysis <ChevronDown size={14} />
                    </summary>
                    <Previous run={m.run} clip={clip} />
                  </details>
                ))}
              {m.kind === "notice" && (
                <video
                  className="raw"
                  controls
                  playsInline
                  preload="metadata"
                  poster={"/api/" + path + "/preview"}
                  src={"/api/" + path + "/media"}
                />
              )}
              {m.swum && <SwumPanel data={m.swum} clip={clip} />}
              <p>{m.text}</p>
              {!!m.evidence?.length && (
                <details open={m.source === "tools"}>
                  <summary>Tools used · {m.evidence.length}</summary>
                  {m.evidence.map((e, j) => (
                    <div className="fact" key={j}>
                      <b>{e.name}</b> {e.result}
                    </div>
                  ))}
                </details>
              )}
            </div>
          ),
        )}
        {pending && pending !== "rerun" && (
          <div className="bubble">{pending}</div>
        )}
        {busy && !error && (
          <div role="status" className="working">
            <LoaderCircle className="spin" size={18} />
            {job
              ? job.state === "queued"
                ? "Queued for analysis…"
                : (job.target === "swum"
                    ? job.progress >= 89
                      ? "Running SWUM · "
                      : job.progress >= 79
                        ? job.progress < 81
                          ? "Lifting poses into 3D · "
                          : job.progress < 84
                            ? "Fitting constrained skeleton · "
                            : "Fitting cycle · "
                        : "Tracking 17 joints · "
                    : job.target === "waist"
                      ? "Tracking hips with ViTPose · "
                      : "Tracking motion · ") +
                  job.progress +
                  "%"
              : pending === "rerun"
                ? "Starting analysis…"
                : !state
                  ? "Opening chat…"
                  : "Working on your question…"}
          </div>
        )}
        {error && (
          <p role="alert">
            {error}{" "}
            {(!state || job || state.replying) && (
              <button
                onClick={() => {
                  setError("");
                  setRetry((v) => v + 1);
                }}
              >
                Reconnect
              </button>
            )}
          </p>
        )}
      </main>
      <div className="dock">
        <div className="composer">
          {!busy && messages.length > 0 && (
            <div className="ideas">
              <button onClick={() => send("Run SWUM breaststroke")}>
                Run 3D + SWUM
              </button>
              {clip.mode !== "flume" && (
                <button
                  onClick={() =>
                    send(hipMode ? "Track contrast" : "Track waist")
                  }
                >
                  {hipMode ? "Track contrast" : "Track waist"}
                </button>
              )}
              {[
                "Joint repairs",
                "Knee angles",
                "Stroke rate",
                "Simulation summary",
                "Analyze the first " +
                  Math.min(3, Math.floor(clip.duration) || clip.duration) +
                  " seconds",
              ].map((q) => (
                <button key={q} onClick={() => send(q)}>
                  {q}
                </button>
              ))}
            </div>
          )}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              send(question);
            }}
          >
            <input
              aria-label="Message SwimAI"
              maxLength={600}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask “Knee angles at frame 120” or “Run SWUM from 2 to 8 seconds”"
            />
            <button aria-label="Send" disabled={busy || !question.trim()}>
              <ArrowUp size={20} />
            </button>
          </form>
          <small>
            Chat saved with this clip · Estimates are in image pixels per second
          </small>
        </div>
      </div>
    </div>
  );
}
function Previous(props: { run: string; clip: Clip }) {
  const ref = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const d = ref.current!.closest("details")!;
    const update = () => setVisible(d.open);
    d.addEventListener("toggle", update);
    return () => d.removeEventListener("toggle", update);
  }, []);
  return <div ref={ref}>{visible && <Replay {...props} />}</div>;
}
