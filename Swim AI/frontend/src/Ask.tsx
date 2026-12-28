import { useState } from "react";
import { Bot, FlaskConical, Send, LoaderCircle } from "lucide-react";
import { api } from "./api";
import "./ask.css";

type Reply = {
  answer: string;
  source: string;
  evidence: { name: string; result: string }[];
};
const examples = [
  "When was I slowest?",
  "How consistent was my speed?",
  "How reliable is the tracking?",
  "What is the video frame rate?",
];
export function Ask({ id }: { id: string }) {
  const [question, setQuestion] = useState("");
  const [submitted, setSubmitted] = useState("");
  const [result, setResult] = useState<Reply | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  async function run(prompt?: string) {
    if (busy) return;
    const ask = prompt?.trim();
    setSubmitted(ask || "");
    setError("");
    setResult(null);
    setBusy(ask ? "Asking Qwen3…" : "Checking tools…");
    try {
      const response = await api<Reply>(
        "videos/" + id + (ask ? "/ask" : "/tools"),
        ask
          ? {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ question: ask }),
            }
          : undefined,
      );
      setResult(response);
      if (ask) setQuestion("");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy("");
    }
  }
  return (
    <div className="ask-panel">
      <div className="ask-title">
        <Bot size={22} />
        <b>Ask SwimAI</b>
        <span>Local · Qwen3 4B</span>
      </div>
      <p>
        Ask about this clip or its latest tracking run. Each question starts
        fresh.
      </p>
      <div className="questions">
        {examples.map((q) => (
          <button key={q} disabled={!!busy} onClick={() => run(q)}>
            {q}
          </button>
        ))}
      </div>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (question.trim()) run(question);
        }}
      >
        <input
          aria-label="Question"
          placeholder="Ask about this clip…"
          value={question}
          disabled={!!busy}
          maxLength={600}
          onChange={(e) => setQuestion(e.target.value)}
        />
        <button disabled={!question.trim() || !!busy} type="submit">
          <Send size={16} />
          Ask
        </button>
      </form>
      <div aria-live="polite">
        {submitted && <b className="asked">{submitted}</b>}
        {busy && (
          <div className="ask-title">
            <LoaderCircle className="spin" size={16} />
            {busy}
          </div>
        )}
        {error && <p role="alert">{error}</p>}
        {result && (
          <div className="answer">
            <strong>
              {result.source === "tools"
                ? "Tool output"
                : "Qwen3 · Local model"}
            </strong>
            <p>{result.answer}</p>
            <details open={result.source === "tools"}>
              <summary>Tools used · {result.evidence.length}</summary>
              {result.evidence.map((item, n) => (
                <div key={n}>
                  <code>{item.name}</code>
                  <p>{item.result}</p>
                </div>
              ))}
            </details>
          </div>
        )}
      </div>
      <div className="test-tools">
        <button disabled={!!busy} onClick={() => run()}>
          <FlaskConical size={16} />
          Test tools
        </button>
        <span>Works without Ollama</span>
      </div>
      <details>
        <summary>Local setup</summary>
        <p>
          Install and open{" "}
          <a
            href="https://ollama.com/download/windows"
            target="_blank"
            rel="noreferrer"
          >
            Ollama for Windows
          </a>
          . In a new PowerShell window run <code>ollama pull qwen3:4b</code>{" "}
          once. The model receives your question and tool results. It cannot see
          the video.
        </p>
      </details>
    </div>
  );
}
