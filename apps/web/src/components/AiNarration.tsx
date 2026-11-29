"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";

import { Spinner } from "@/components/states";
import { useMode } from "@/lib/mode";

export type NarratePayload =
  | { kind: "dataset"; dataSourceId: string }
  | { kind: "chart"; dataSourceId: string; chartTitle: string; chartData: Record<string, unknown> }
  | { kind: "results"; runId: string }
  | { kind: "learn"; runId: string; question: string };

export function AiNarration({
  label,
  payload,
  compact = false,
}: {
  label: string;
  payload: NarratePayload;
  compact?: boolean;
}) {
  const { mode } = useMode();
  const qc = useQueryClient();
  const [text, setText] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const run = async (override?: NarratePayload) => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setStreaming(true);
    setError(null);
    setText("");

    try {
      const res = await fetch("/api/ai/narrate", {
        method: "POST",
        credentials: "same-origin",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ ...(override ?? payload), mode }),
        signal: ctrl.signal,
      });
      if (!res.ok) {
        const errBody = (await res.json().catch(() => null)) as { error?: string } | null;
        throw new Error(errBody?.error ?? `AI request failed (${res.status})`);
      }
      const reader = res.body?.getReader();
      if (!reader) throw new Error("Streaming not supported by this browser.");
      const decoder = new TextDecoder();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        setText((prev) => prev + decoder.decode(value, { stream: true }));
      }
      void qc.invalidateQueries({ queryKey: ["ai", "usage"] });
    } catch (err) {
      if ((err as { name?: string })?.name !== "AbortError") {
        setError(err instanceof Error ? err.message : "Could not generate explanation.");
      }
    } finally {
      setStreaming(false);
    }
  };

  return (
    <div className={compact ? "ai-inline" : "ai-panel panel panel__body"}>
      <div className="train-form__actions">
        <button
          type="button"
          className={compact ? "btn" : "btn btn--primary"}
          onClick={() => void run()}
          disabled={streaming}
          aria-busy={streaming}
        >
          {streaming && <Spinner />}
          {text ? "Refresh explanation" : label}
        </button>
        {streaming && (
          <button type="button" className="btn btn--quiet" onClick={() => abortRef.current?.abort()}>
            Stop
          </button>
        )}
      </div>

      {error && (
        <p className="field__help field__help--error gap-above" role="alert">
          {error}
        </p>
      )}

      {text && (
        <p className="ai-panel__text gap-above" aria-live="polite">
          {text}
        </p>
      )}
    </div>
  );
}

const LEARN_TOPICS = [
  "Why did Kortex use cross-validation here?",
  "Why was this ranking metric chosen?",
  "How does feature importance work for this run?",
];

export function LearnDeepDive({ runId }: { runId: string }) {
  const qc = useQueryClient();
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const ask = async (q: string) => {
    const trimmed = q.trim();
    if (!trimmed) return;
    setStreaming(true);
    setError(null);
    setAnswer("");
    try {
      const res = await fetch("/api/ai/narrate", {
        method: "POST",
        credentials: "same-origin",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ kind: "learn", mode: "learn", runId, question: trimmed }),
      });
      if (!res.ok) {
        const errBody = (await res.json().catch(() => null)) as { error?: string } | null;
        throw new Error(errBody?.error ?? `AI request failed (${res.status})`);
      }
      const reader = res.body?.getReader();
      if (!reader) throw new Error("Streaming not supported.");
      const decoder = new TextDecoder();
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        setAnswer((prev) => prev + decoder.decode(value, { stream: true }));
      }
      void qc.invalidateQueries({ queryKey: ["ai", "usage"] });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not answer question.");
    } finally {
      setStreaming(false);
    }
  };

  return (
    <section className="region panel panel__body" aria-labelledby="learn-dive-head">
      <div className="region__head">
        <h2 id="learn-dive-head">Learn more about this run</h2>
        <p>Ask a question in the context of your dataset and leaderboard.</p>
      </div>
      <div className="train-form__actions">
        {LEARN_TOPICS.map((t) => (
          <button
            key={t}
            type="button"
            className="btn"
            disabled={streaming}
            onClick={() => {
              setQuestion(t);
              void ask(t);
            }}
          >
            {t}
          </button>
        ))}
      </div>
      <form
        className="inline-form gap-above"
        onSubmit={(e) => {
          e.preventDefault();
          void ask(question);
        }}
      >
        <div className="inline-form__row">
          <input
            type="text"
            className="input"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask about your models, folds, or metrics..."
            aria-label="Question about this run"
          />
          <button type="submit" className="btn btn--primary" disabled={streaming || question.trim().length < 2}>
            {streaming && <Spinner />}
            Ask
          </button>
        </div>
      </form>
      {error && (
        <p className="field__help field__help--error gap-above" role="alert">
          {error}
        </p>
      )}
      {answer && (
        <p className="ai-panel__text gap-above" aria-live="polite">
          {answer}
        </p>
      )}
    </section>
  );
}
