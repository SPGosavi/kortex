"use client";

import { useQueryClient } from "@tanstack/react-query";
import { motion } from "framer-motion";
import { Award, Check, Copy, Download, ExternalLink, Share2, SlidersHorizontal, Target } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useMemo, useState } from "react";

import { AiNarration, LearnDeepDive } from "@/components/AiNarration";
import { AppShell } from "@/components/AppShell";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { ErrorState, Spinner, TableSkeleton } from "@/components/states";
import { useToast } from "@/components/Toast";
import { formatNumber, formatPct, formatWhen } from "@/lib/format";
import { useMode, type Mode } from "@/lib/mode";
import {
  keys,
  useCancelRun,
  useExportBundle,
  usePredict,
  useProject,
  useRevokeShareRun,
  useRun,
  useSelectCandidate,
  useShareRun,
} from "@/lib/queries";
import type { FeatureImportanceItem, ModelCandidate, RunStatus, TrainingRun } from "@/lib/types";

interface LiveCandidate {
  name: string;
  status: string;
  primary_metric: string;
  primary_score: number | null;
  train_seconds: number | null;
  error: string | null;
}

const LOWER_IS_BETTER = new Set(["mae", "rmse", "mape"]);

const RUN_STATUS: Record<RunStatus, { label: string; chip: string }> = {
  QUEUED: { label: "Queued", chip: "chip--cool" },
  RUNNING: { label: "Training", chip: "chip--amber" },
  DONE: { label: "Done", chip: "chip--ok" },
  FAILED: { label: "Failed", chip: "chip--bad" },
  CANCELLED: { label: "Cancelled", chip: "" },
};

type RunTab = "compare" | "predict" | "export";

export default function RunPage() {
  const { id } = useParams<{ id: string }>();
  const { mode } = useMode();
  const qc = useQueryClient();
  const [liveStatus, setLiveStatus] = useState<RunStatus | null>(null);
  const [liveRows, setLiveRows] = useState<LiveCandidate[]>([]);
  const [tab, setTab] = useState<RunTab>("compare");

  const awaitingDbSync = liveStatus === "DONE" || liveStatus === "FAILED" || liveStatus === "CANCELLED";
  const runQuery = useRun(id, awaitingDbSync);
  const run = runQuery.data;
  const project = useProject(run?.projectId ?? "");
  const cancelRun = useCancelRun(id);
  const shareRun = useShareRun(id);
  const revokeShare = useRevokeShareRun(id);
  const { notify } = useToast();

  const handleShare = () => {
    shareRun.mutate(undefined, {
      onSuccess: async (data) => {
        const fullUrl = `${window.location.origin}${data.path}`;
        try {
          await navigator.clipboard.writeText(fullUrl);
          notify("Public read-only link copied to clipboard", "ok");
        } catch {
          notify(`Share link ready: ${data.path}`, "ok");
        }
      },
      onError: (err) => notify(err.message, "bad"),
    });
  };

  const activeStatus = liveStatus ?? run?.status;
  const isActive = activeStatus === "QUEUED" || activeStatus === "RUNNING";
  const showResults = Boolean(
    run && (run.status === "DONE" || (run.status === "CANCELLED" && (run.candidates?.length ?? 0) > 0)),
  );
  const showLiveLeaderboard = Boolean(
    run &&
      !showResults &&
      activeStatus !== "FAILED" &&
      !(run.status === "CANCELLED" && (run.candidates?.length ?? 0) === 0),
  );

  useEffect(() => {
    if (!run) return;
    if (run.status !== "QUEUED" && run.status !== "RUNNING") return;

    const es = new EventSource(`/api/runs/${id}/events`, { withCredentials: true });
    es.addEventListener("run.started", () => {
      setLiveStatus("RUNNING");
    });
    es.addEventListener("run.model_complete", (ev) => {
      try {
        const data = JSON.parse((ev as MessageEvent).data) as LiveCandidate;
        setLiveStatus("RUNNING");
        setLiveRows((prev) => {
          const next = prev.filter((r) => r.name !== data.name);
          next.push(data);
          return next;
        });
      } catch {
        // ignore malformed event
      }
    });
    const finish = (nextStatus?: RunStatus) => {
      if (nextStatus) setLiveStatus(nextStatus);
      es.close();
      void qc.invalidateQueries({ queryKey: keys.run(id) });
    };
    es.addEventListener("run.completed", () => finish("DONE"));
    es.addEventListener("run.failed", () => finish("FAILED"));
    es.addEventListener("run.cancelled", () => finish("CANCELLED"));
    es.addEventListener("run.snapshot", () => finish());

    return () => es.close();
  }, [id, qc, run?.status]);

  const crumbs = [
    { label: "Projects", href: "/projects" },
    ...(run ? [{ label: project.data?.name ?? "Project", href: `/projects/${run.projectId}` }] : []),
    { label: run ? `${run.targetColumn} run` : "Training run" },
  ];

  return (
    <AppShell crumbs={crumbs}>
      {runQuery.isLoading && <TableSkeleton rows={5} label="Loading training run" />}
      {runQuery.isError && (
        <ErrorState title="This training run didn't open" error={runQuery.error} onRetry={() => runQuery.refetch()} />
      )}
      {run && (
        <>
          <div className="page-head">
            <div>
              <h1>Predict {run.targetColumn}</h1>
              <p>
                Started {formatWhen(run.createdAt)}
                {mode === "learn" ? `, ${run.cvFolds}-fold CV, ${run.timeBudgetSec}s budget` : ""}.
              </p>
            </div>
            <div className="run-head__actions">
              <span className={`chip ${RUN_STATUS[activeStatus ?? run.status].chip}`}>
                {isActive && <Spinner />}
                {RUN_STATUS[activeStatus ?? run.status].label}
              </span>
              {showResults && (
                <>
                  <button
                    type="button"
                    className="btn"
                    onClick={handleShare}
                    disabled={shareRun.isPending}
                    aria-busy={shareRun.isPending}
                  >
                    {run.shareToken ? <Copy size={14} aria-hidden="true" /> : <Share2 size={14} aria-hidden="true" />}
                    {run.shareToken ? "Copy share link" : "Share run"}
                  </button>
                  {run.shareToken && (
                    <>
                      <Link className="btn btn--quiet" href={`/s/${run.shareToken}`} target="_blank">
                        Open public view
                        <ExternalLink size={14} aria-hidden="true" />
                      </Link>
                      <button
                        type="button"
                        className="btn btn--quiet"
                        onClick={() =>
                          revokeShare.mutate(undefined, {
                            onSuccess: () => notify("Public share link revoked", "info"),
                          })
                        }
                        disabled={revokeShare.isPending}
                      >
                        Revoke
                      </button>
                    </>
                  )}
                </>
              )}
              {isActive && (
                <button
                  type="button"
                  className="btn"
                  onClick={() => cancelRun.mutate()}
                  disabled={cancelRun.isPending}
                  aria-busy={cancelRun.isPending}
                >
                  Cancel run
                </button>
              )}
            </div>
          </div>

          <dl className="panels readings" aria-label="Run summary">
            <div className="reading">
              <dt>Target</dt>
              <dd>{run.targetColumn}</dd>
            </div>
            <div className="reading">
              <dt>Problem</dt>
              <dd>
                {run.problemType
                  ? mode === "learn"
                    ? run.problemType.toLowerCase()
                    : run.problemType === "CLASSIFICATION"
                      ? "Category"
                      : "Number"
                  : "auto"}
              </dd>
            </div>
            <div className="reading">
              <dt>Metric</dt>
              <dd>{run.primaryMetric ?? "auto"}</dd>
            </div>
            <div className="reading">
              <dt>Models</dt>
              <dd>{run.status === "DONE" ? (run.candidates?.length ?? 0) : liveRows.length}</dd>
            </div>
          </dl>

          {activeStatus === "FAILED" && (
            <div className="error region" role="alert">
              <strong>Training failed</strong>
              <p>{run.error ?? "The training worker stopped with an unexpected error."}</p>
            </div>
          )}

          {activeStatus === "CANCELLED" && (
            <div className="panel panel__body region" role="status">
              <strong>Run cancelled</strong>
              <p className="gap-above">
                You cancelled this training run.{" "}
                <Link className="link" href={`/projects/${run.projectId}`}>
                  Back to project
                </Link>
              </p>
            </div>
          )}

          {showLiveLeaderboard && (
            <>
              <ColdStartBanner active={activeStatus === "QUEUED"} stage="training" />
              <LiveLeaderboard rows={liveRows} metric={run.primaryMetric ?? "score"} status={activeStatus ?? run.status} />
            </>
          )}

          {showResults && (
            <>
              <div className="tabs region" role="tablist" aria-label="Run views">
                <button
                  type="button"
                  role="tab"
                  aria-selected={tab === "compare"}
                  onClick={() => setTab("compare")}
                >
                  <SlidersHorizontal size={14} aria-hidden="true" className="inline-icon" />
                  Compare models
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={tab === "predict"}
                  onClick={() => setTab("predict")}
                >
                  <Target size={14} aria-hidden="true" className="inline-icon" />
                  Predict
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={tab === "export"}
                  onClick={() => setTab("export")}
                >
                  <Download size={14} aria-hidden="true" className="inline-icon" />
                  Export
                </button>
              </div>

              {tab === "compare" && <CompareView run={run} mode={mode} />}
              {tab === "predict" && <PredictView run={run} mode={mode} />}
              {tab === "export" && <ExportView run={run} />}
            </>
          )}
        </>
      )}
    </AppShell>
  );
}

function LiveLeaderboard({
  rows,
  metric,
  status,
}: {
  rows: LiveCandidate[];
  metric: string;
  status: RunStatus;
}) {
  const lowerBetter = LOWER_IS_BETTER.has(metric);
  const sorted = useMemo(() => {
    const done = rows
      .filter((r) => r.status === "done" && r.primary_score !== null)
      .sort((a, b) =>
        lowerBetter
          ? (a.primary_score ?? 0) - (b.primary_score ?? 0)
          : (b.primary_score ?? 0) - (a.primary_score ?? 0),
      );
    const other = rows.filter((r) => r.status !== "done" || r.primary_score === null);
    return [...done, ...other];
  }, [rows, lowerBetter]);

  return (
    <section className="region" aria-labelledby="live-head">
      <div className="region__head">
        <h2 id="live-head">Live leaderboard</h2>
        <p role="status" aria-live="polite">
          {status === "QUEUED"
            ? "Waiting for a training worker..."
            : status === "DONE"
              ? "Finalizing results and saving model artifacts..."
              : status === "CANCELLED"
                ? "Stopping run and saving completed models..."
                : rows.length === 0
                  ? "Training started. Models appear here as each finishes."
                  : `${rows.length} model${rows.length === 1 ? "" : "s"} finished so far.`}
        </p>
      </div>
      {sorted.length === 0 ? (
        <TableSkeleton rows={4} label="Waiting for models to finish" />
      ) : (
        <div className="table-wrap">
          <table className="table table--stack">
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Status</th>
                <th scope="col" className="num">
                  Score ({metric})
                </th>
                <th scope="col" className="num">
                  Time
                </th>
              </tr>
            </thead>
            <tbody>
              {sorted.map((r, i) => (
                <tr key={r.name}>
                  <th scope="row" className="table__name">
                    {r.name}
                    {i === 0 && r.status === "done" && (
                      <>
                        {" "}
                        <span className="chip chip--cool">Leading</span>
                      </>
                    )}
                    {r.error && <span className="table__sub">{r.error}</span>}
                  </th>
                  <td data-label="Status">
                    <span className={`chip ${r.status === "done" ? "chip--ok" : "chip--bad"}`}>{r.status}</span>
                  </td>
                  <td data-label="Score" className="num measured measured--ink">
                    {r.primary_score !== null ? formatNumber(r.primary_score) : "failed"}
                  </td>
                  <td data-label="Time" className="num measured">
                    {r.train_seconds !== null ? `${formatNumber(r.train_seconds)}s` : ""}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

function CompareView({ run, mode }: { run: TrainingRun; mode: Mode }) {
  const { notify } = useToast();
  const selectCandidate = useSelectCandidate(run.id);
  const candidates = run.candidates ?? [];
  const defaultInspect =
    candidates.find((c) => c.isSelected)?.id ??
    candidates.find((c) => c.isRecommended)?.id ??
    candidates[0]?.id ??
    "";
  const [inspectedId, setInspectedId] = useState(defaultInspect);
  const inspected = candidates.find((c) => c.id === inspectedId) ?? candidates[0];

  return (
    <>
      <section className="region" aria-labelledby="leaderboard-head">
        <div className="region__head">
          <h2 id="leaderboard-head">Leaderboard</h2>
          <p>
            Kortex marks the top scorer as Recommended, but you choose which model to use.
          </p>
        </div>
        <div className="table-wrap">
          <table className="table table--stack">
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Status</th>
                <th scope="col" className="num">
                  Score ({run.primaryMetric ?? "primary"})
                </th>
                {mode === "learn" && <th scope="col">CV Folds</th>}
                <th scope="col" className="num">
                  Time
                </th>
                <th scope="col" className="num">
                  Choice
                </th>
              </tr>
            </thead>
            <tbody>
              {candidates.map((c) => (
                <tr
                  key={c.id}
                  className={inspected?.id === c.id ? "row--active" : undefined}
                >
                  <th scope="row" className="table__name">
                    <button type="button" className="link" onClick={() => setInspectedId(c.id)}>
                      {c.algorithm}
                    </button>{" "}
                    {c.isRecommended && (
                      <span className="chip chip--cool">
                        <Award size={12} aria-hidden="true" />
                        Recommended
                      </span>
                    )}{" "}
                    {c.isSelected && (
                      <span className="chip chip--amber">
                        <Check size={12} aria-hidden="true" />
                        Selected
                      </span>
                    )}
                    {c.error && <span className="table__sub">{c.error}</span>}
                  </th>
                  <td data-label="Status">
                    <span className={`chip ${c.status === "done" ? "chip--ok" : "chip--bad"}`}>{c.status}</span>
                  </td>
                  <td data-label="Score" className="num measured measured--ink">
                    {c.primaryScore !== null ? formatNumber(c.primaryScore) : "failed"}
                  </td>
                  {mode === "learn" && (
                    <td data-label="CV Folds" className="measured">
                      {c.cvScores && c.cvScores.length > 0
                        ? c.cvScores.map((s) => formatNumber(s)).join(" / ")
                        : "n/a"}
                    </td>
                  )}
                  <td data-label="Time" className="num measured">
                    {c.trainSeconds !== null ? `${formatNumber(c.trainSeconds)}s` : ""}
                  </td>
                  <td data-label="Choice" className="num">
                    {c.status === "done" && (
                      <button
                        type="button"
                        className={c.isSelected ? "btn btn--primary" : "btn"}
                        disabled={c.isSelected || selectCandidate.isPending}
                        onClick={() =>
                          selectCandidate.mutate(c.id, {
                            onSuccess: () => notify(`Selected ${c.algorithm}`, "ok"),
                          })
                        }
                      >
                        {c.isSelected ? "Selected" : "Use model"}
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {inspected && <CandidateDetails candidate={inspected} mode={mode} />}

      {run.featureImportance && run.featureImportance.length > 0 && (
        <FeatureImportanceSection items={run.featureImportance} mode={mode} />
      )}

      <section className="region" aria-label="AI results summary">
        <AiNarration label="Explain results" payload={{ kind: "results", runId: run.id }} />
      </section>

      {mode === "learn" && <LearnDeepDive runId={run.id} />}
    </>
  );
}

function CandidateDetails({ candidate, mode }: { candidate: ModelCandidate; mode: Mode }) {
  const metrics = candidate.metrics ?? {};
  const scalarMetrics = Object.entries(metrics).filter(
    ([k, v]) => typeof v === "number" && k !== "confusion_matrix",
  ) as [string, number][];
  const cm = Array.isArray(metrics.confusion_matrix) ? (metrics.confusion_matrix as number[][]) : null;

  return (
    <section className="region" aria-labelledby="details-head">
      <div className="region__head">
        <h2 id="details-head">{candidate.algorithm} metrics</h2>
        <p>
          {mode === "learn"
            ? "Out-of-fold cross-validation metrics across all folds."
            : "How well this model performed on held-out folds."}
        </p>
      </div>
      <div className="panel panel__body">
        <dl className="metric-grid">
          {scalarMetrics.map(([k, v]) => (
            <div key={k} className="metric-item">
              <dt>{k.replace(/_/g, " ")}</dt>
              <dd className="measured measured--ink">{formatNumber(v)}</dd>
            </div>
          ))}
        </dl>
        {cm && cm.length > 0 && (
          <div className="gap-above">
            <h3>Confusion matrix</h3>
            <div className="table-wrap gap-above">
              <table className="table cm-table">
                <tbody>
                  {cm.map((row, ri) => (
                    <tr key={ri}>
                      {row.map((val, ci) => (
                        <td key={ci} className={`num measured ${ri === ci ? "measured--ink" : ""}`}>
                          {val}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

function FeatureImportanceSection({ items, mode }: { items: FeatureImportanceItem[]; mode: Mode }) {
  const top = items.slice(0, 12);
  const maxVal = Math.max(...top.map((i) => Math.abs(i.importance)), 1e-9);

  return (
    <section className="region" aria-labelledby="importance-head">
      <div className="region__head">
        <h2 id="importance-head">What drives predictions</h2>
        <p>
          {mode === "learn"
            ? "Permutation importance on the recommended model."
            : "Columns that mattered most when making predictions."}
        </p>
      </div>
      <div className="panel panel__body">
        <ul className="bar-list">
          {top.map((item) => {
            const share = Math.max(0, Math.min(1, Math.abs(item.importance) / maxVal));
            return (
              <li key={item.feature} className="bar-list__item">
                <span className="table__name">{item.feature}</span>
                <span className="share__bar" aria-hidden="true">
                  <motion.span
                    className="share__fill"
                    initial={{ scaleX: 0 }}
                    animate={{ scaleX: share }}
                    transition={{ duration: 0.35 }}
                  />
                </span>
                <span className="measured measured--ink">
                  {formatNumber(item.importance)}
                  {mode === "learn" ? ` +/- ${formatNumber(item.std)}` : ""}
                </span>
              </li>
            );
          })}
        </ul>
      </div>
    </section>
  );
}

function PredictView({ run, mode }: { run: TrainingRun; mode: Mode }) {
  const candidates = (run.candidates ?? []).filter((c) => c.status === "done");
  const defaultCandidate =
    candidates.find((c) => c.isSelected)?.id ??
    candidates.find((c) => c.isRecommended)?.id ??
    candidates[0]?.id ??
    "";
  const [candidateId, setCandidateId] = useState(defaultCandidate);
  const [values, setValues] = useState<Record<string, string>>(() =>
    Object.fromEntries(run.featureNames.map((f) => [f, ""])),
  );
  const [batchRows, setBatchRows] = useState<Record<string, unknown>[] | null>(null);
  const [batchPreds, setBatchPreds] = useState<(string | number | boolean | null)[] | null>(null);
  const [batchError, setBatchError] = useState<string | null>(null);
  const [batchNotice, setBatchNotice] = useState<string | null>(null);
  const predict = usePredict(run.id);

  const parseCsvLine = (line: string): string[] => {
    const out: string[] = [];
    let cur = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i += 1) {
      const ch = line[i];
      if (inQuotes) {
        if (ch === '"' && line[i + 1] === '"') {
          cur += '"';
          i += 1;
        } else if (ch === '"') {
          inQuotes = false;
        } else {
          cur += ch;
        }
      } else if (ch === '"') {
        inQuotes = true;
      } else if (ch === ",") {
        out.push(cur.trim());
        cur = "";
      } else {
        cur += ch;
      }
    }
    out.push(cur.trim());
    return out;
  };

  const parseValue = (raw: string): unknown => {
    const trimmed = raw.trim();
    if (trimmed === "") return null;
    const num = Number(trimmed);
    return Number.isFinite(num) ? num : trimmed;
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const row: Record<string, unknown> = {};
    for (const f of run.featureNames) {
      row[f] = parseValue(values[f] ?? "");
    }
    setBatchPreds(null);
    predict.mutate({ candidateId: candidateId || undefined, rows: [row] });
  };

  const handleCsvUpload = async (file: File) => {
    setBatchError(null);
    setBatchNotice(null);
    setBatchPreds(null);
    const text = await file.text();
    const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) {
      setBatchError("The CSV needs a header row and at least one data row.");
      return;
    }
    const totalDataRows = lines.length - 1;
    if (totalDataRows > 500) {
      setBatchNotice(`CSV has ${totalDataRows.toLocaleString("en-US")} rows; scoring the first 500 rows.`);
    }
    const headers = parseCsvLine(lines[0]);
    const parsed: Record<string, unknown>[] = [];
    for (const line of lines.slice(1, 501)) {
      const cells = parseCsvLine(line);
      const obj: Record<string, unknown> = {};
      headers.forEach((h, i) => {
        obj[h] = parseValue(cells[i] ?? "");
      });
      parsed.push(obj);
    }
    setBatchRows(parsed);
    try {
      const res = await predict.mutateAsync({ candidateId: candidateId || undefined, rows: parsed });
      setBatchPreds(res.predictions);
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : "Batch scoring failed.");
    }
  };

  const downloadBatchCsv = () => {
    if (!batchRows || !batchPreds) return;
    const cols = [...Object.keys(batchRows[0] ?? {}), `${run.targetColumn}_pred`];
    const csvLines = [
      cols.join(","),
      ...batchRows.map((row, idx) =>
        cols
          .map((c) => {
            const val = c === `${run.targetColumn}_pred` ? batchPreds[idx] : row[c];
            return val === null || val === undefined ? "" : JSON.stringify(String(val));
          })
          .join(","),
      ),
    ];
    const blob = new Blob([csvLines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "predictions.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const pred = !batchPreds ? predict.data?.predictions?.[0] : undefined;
  const probs = !batchPreds ? predict.data?.probabilities?.[0] : undefined;

  return (
    <section className="region" aria-labelledby="predict-head">
      <div className="region__head">
        <h2 id="predict-head">Predict {run.targetColumn}</h2>
        <p>Enter values for one row and score it with your trained pipeline.</p>
      </div>
      <form className="panel panel__body train-form" onSubmit={handleSubmit}>
        {candidates.length > 1 && (
          <div className="field" style={{ maxWidth: "24rem" }}>
            <label htmlFor="predict-model">Model</label>
            <select
              id="predict-model"
              className="input"
              value={candidateId}
              onChange={(e) => setCandidateId(e.target.value)}
            >
              {candidates.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.algorithm}
                  {c.isSelected ? " (Selected)" : c.isRecommended ? " (Recommended)" : ""}
                </option>
              ))}
            </select>
          </div>
        )}

        <div className="train-form__grid">
          {run.featureNames.map((f) => (
            <div key={f} className="field">
              <label htmlFor={`feat-${f}`}>{f}</label>
              <input
                id={`feat-${f}`}
                className="input"
                type="text"
                value={values[f] ?? ""}
                placeholder={mode === "learn" ? "value or leave blank" : "Enter value"}
                onChange={(e) => setValues((prev) => ({ ...prev, [f]: e.target.value }))}
              />
            </div>
          ))}
        </div>

        {predict.isError && (
          <p className="field__help field__help--error" role="alert">
            {predict.error.message}
          </p>
        )}

        <div className="train-form__actions">
          <button type="submit" className="btn btn--primary" disabled={predict.isPending} aria-busy={predict.isPending}>
            {predict.isPending && <Spinner />}
            Predict
          </button>
          <label className="btn">
            <input
              type="file"
              accept=".csv"
              style={{ display: "none" }}
              onChange={(e) => {
                const file = e.currentTarget.files?.[0];
                if (file) void handleCsvUpload(file);
                e.currentTarget.value = "";
              }}
            />
            Batch score CSV (up to 500 rows)
          </label>
          {batchRows && batchPreds && (
            <button type="button" className="btn" onClick={downloadBatchCsv}>
              Download predictions.csv ({batchPreds.length} rows)
            </button>
          )}
        </div>

        {batchNotice && (
          <p className="field__help" role="status">
            {batchNotice}
          </p>
        )}

        {batchError && (
          <p className="field__help field__help--error" role="alert">
            {batchError}
          </p>
        )}

        {!batchPreds && predict.data && (
          <div className="predict-result" role="status">
            <div>
              <span className="field__help">Predicted {run.targetColumn}</span>
              <div className="predict-result__value measured measured--ink">{String(pred ?? "n/a")}</div>
            </div>
            {probs && (
              <ul className="bar-list gap-above">
                {Object.entries(probs)
                  .sort(([, a], [, b]) => b - a)
                  .map(([label, prob]) => (
                    <li key={label} className="bar-list__item">
                      <span>{label}</span>
                      <span className="share__bar" aria-hidden="true">
                        <span className="share__fill" style={{ ["--share" as string]: prob }} />
                      </span>
                      <span className="measured">{formatPct(prob)}</span>
                    </li>
                  ))}
              </ul>
            )}
          </div>
        )}
      </form>
    </section>
  );
}

function ExportView({ run }: { run: TrainingRun }) {
  const candidates = (run.candidates ?? []).filter((c) => c.status === "done");
  const defaultCandidate =
    candidates.find((c) => c.isSelected)?.id ??
    candidates.find((c) => c.isRecommended)?.id ??
    candidates[0]?.id ??
    "";
  const [candidateId, setCandidateId] = useState(defaultCandidate);
  const exportBundle = useExportBundle(run.id);
  const [activeFile, setActiveFile] = useState("predict.py");
  const [copied, setCopied] = useState(false);

  const files = exportBundle.data?.files;
  const filenames = files ? Object.keys(files) : [];

  const copyFile = async (text: string) => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const downloadText = (name: string, content: string) => {
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="region" aria-labelledby="export-head">
      <div className="region__head">
        <h2 id="export-head">Export runnable bundle</h2>
        <p>Download the trained pipeline and generate a standalone Python script and notebook.</p>
      </div>
      <div className="panel panel__body train-form">
        {candidates.length > 1 && (
          <div className="field" style={{ maxWidth: "24rem" }}>
            <label htmlFor="export-model">Model</label>
            <select
              id="export-model"
              className="input"
              value={candidateId}
              onChange={(e) => setCandidateId(e.target.value)}
            >
              {candidates.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.algorithm}
                  {c.isSelected ? " (Selected)" : c.isRecommended ? " (Recommended)" : ""}
                </option>
              ))}
            </select>
          </div>
        )}

        <div className="train-form__actions">
          <button
            type="button"
            className="btn btn--primary"
            disabled={exportBundle.isPending}
            aria-busy={exportBundle.isPending}
            onClick={() => exportBundle.mutate(candidateId || undefined)}
          >
            {exportBundle.isPending && <Spinner />}
            Generate code bundle
          </button>
          {candidateId && (
            <a className="btn" href={`/api/runs/${run.id}/candidates/${candidateId}/artifact`} download>
              Download model (.joblib)
            </a>
          )}
        </div>

        {exportBundle.isError && (
          <p className="field__help field__help--error" role="alert">
            {exportBundle.error.message}
          </p>
        )}

        {files && filenames.length > 0 && (
          <div className="gap-above">
            <div className="tabs" role="tablist" aria-label="Exported files">
              {filenames.map((name) => (
                <button
                  key={name}
                  type="button"
                  role="tab"
                  aria-selected={(activeFile in files ? activeFile : filenames[0]) === name}
                  onClick={() => setActiveFile(name)}
                >
                  {name}
                </button>
              ))}
            </div>
            {(() => {
              const current = activeFile in files ? activeFile : filenames[0];
              const content = files[current] ?? "";
              return (
                <div className="gap-above">
                  <div className="train-form__actions">
                    <button type="button" className="btn" onClick={() => copyFile(content)}>
                      {copied ? "Copied" : `Copy ${current}`}
                    </button>
                    <button type="button" className="btn" onClick={() => downloadText(current, content)}>
                      Download {current}
                    </button>
                  </div>
                  <pre className="code-block gap-above">
                    <code>{content}</code>
                  </pre>
                </div>
              );
            })()}
          </div>
        )}
      </div>
    </section>
  );
}
