"use client";

import { motion } from "framer-motion";
import { ArrowLeft, Check, Play, Share2, ShieldAlert } from "lucide-react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useId, useState } from "react";

import { compileStepCode, describeStep, type RecipeStepItem } from "@/components/CleanExploreTabs";
import { KortexMark } from "@/components/KortexMark";
import { ErrorState, Spinner, TableSkeleton } from "@/components/states";
import { authClient } from "@/lib/auth-client";
import { formatCount, formatNumber, formatWhen } from "@/lib/format";
import { useMode, type Mode } from "@/lib/mode";
import { useSharedRun } from "@/lib/queries";
import type { ModelCandidate } from "@/lib/types";

export default function SharedRunPage() {
  const { token } = useParams<{ token: string }>();
  const router = useRouter();
  const { mode, setMode } = useMode();
  const shared = useSharedRun(token);
  const [guestBusy, setGuestBusy] = useState(false);

  const launchGuest = async () => {
    setGuestBusy(true);
    const { error } = await authClient.signIn.anonymous();
    if (error) {
      setGuestBusy(false);
      router.push("/sign-in");
      return;
    }
    router.push("/projects");
    router.refresh();
  };

  const run = shared.data;
  const candidates = run?.candidates ?? [];
  const defaultInspect =
    candidates.find((c) => c.isSelected)?.id ??
    candidates.find((c) => c.isRecommended)?.id ??
    candidates[0]?.id ??
    "";
  const [inspectedId, setInspectedId] = useState("");
  const inspected =
    candidates.find((c) => c.id === (inspectedId || defaultInspect)) ?? candidates[0];
  const recipeSteps = (run?.dataset.recipe?.steps ?? []) as RecipeStepItem[];

  return (
    <>
      <header className="topbar">
        <div className="container topbar__inner">
          <Link href="/" className="wordmark">
            <KortexMark />
            <span>Kortex</span>
          </Link>
          <span className="chip chip--cool">
            <Share2 size={12} aria-hidden="true" />
            Read-only run
          </span>
          <div className="topbar__end">
            <SharedModeSwitch mode={mode} setMode={setMode} />
            <button
              type="button"
              className="btn btn--primary"
              onClick={() => void launchGuest()}
              disabled={guestBusy}
              aria-busy={guestBusy}
            >
              {guestBusy ? <Spinner /> : <Play size={14} aria-hidden="true" />}
              Try live demo
            </button>
          </div>
        </div>
      </header>

      <main className="container main">
        <div className="gap-below">
          <Link href="/" className="link back-link">
            <ArrowLeft size={14} aria-hidden="true" />
            Back to Kortex overview
          </Link>
        </div>

        {shared.isLoading && <TableSkeleton rows={5} label="Loading shared training run" />}
        {shared.isError && (
          <ErrorState
            title="This shared run is unavailable"
            error={shared.error}
            onRetry={() => shared.refetch()}
          />
        )}

        {run && (
          <motion.div
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.2 }}
          >
            <div className="page-head">
              <div>
                <h1>Predict {run.targetColumn}</h1>
                <p>
                  {run.dataSource.filename ?? "Dataset"}
                  {run.finishedAt ? `, finished ${formatWhen(run.finishedAt)}` : ""}
                  {mode === "learn" ? `, ${run.cvFolds}-fold CV, dataset v${run.dataset.version}` : ""}.
                </p>
              </div>
              <span className="chip chip--ok">
                <Check size={12} aria-hidden="true" />
                {run.status === "DONE" ? "Completed" : run.status}
              </span>
            </div>

            <dl className="panels readings" aria-label="Run summary">
              <div className="reading">
                <dt>Target</dt>
                <dd>{run.targetColumn}</dd>
              </div>
              <div className="reading">
                <dt>Metric</dt>
                <dd>{run.primaryMetric ?? "auto"}</dd>
              </div>
              <div className="reading">
                <dt>Rows</dt>
                <dd>{formatCount(run.dataSource.rowCount)}</dd>
              </div>
              <div className="reading">
                <dt>Models trained</dt>
                <dd>{candidates.length}</dd>
              </div>
            </dl>

            {run.aiSummary && (
              <section className="region panel panel__body" aria-labelledby="shared-summary-head">
                <h2 id="shared-summary-head">Run summary</h2>
                <p className="ai-panel__text gap-above">{run.aiSummary}</p>
              </section>
            )}

            {run.dataSource.leakageWarnings.length > 0 && (
              <section className="region" aria-labelledby="shared-warnings-head">
                <div className="region__head">
                  <h2 id="shared-warnings-head">Profile leakage checks</h2>
                  <p>Columns flagged automatically before training.</p>
                </div>
                <ul className="step-list">
                  {run.dataSource.leakageWarnings.map((w) => (
                    <li key={`${w.column}-${w.kind}`} className="step-item">
                      <div className="step-item__info">
                        <span className="chip chip--amber">
                          <ShieldAlert size={12} aria-hidden="true" />
                          {w.column}
                        </span>
                        <span>{w.message}</span>
                      </div>
                    </li>
                  ))}
                </ul>
              </section>
            )}

            {recipeSteps.length > 0 && (
              <section className="region panel panel__body" aria-labelledby="shared-recipe-head">
                <div className="region__head">
                  <h2 id="shared-recipe-head">Applied recipe (v{run.dataset.version})</h2>
                  <p>Compiled into the sklearn pipeline so every fold and prediction runs identical transforms.</p>
                </div>
                <ul className="step-list">
                  {recipeSteps.map((s) => (
                    <li key={s.id} className="step-item">
                      <div>
                        <span className="table__name">{describeStep(s)}</span>
                        {s.reason && <span className="table__sub">{s.reason}</span>}
                        {mode === "learn" && <code className="table__sub measured">{compileStepCode(s)}</code>}
                      </div>
                      <span className={`chip ${s.source === "ai" ? "chip--amber" : "chip--cool"}`}>
                        {s.source}
                      </span>
                    </li>
                  ))}
                </ul>
              </section>
            )}

            <section className="region" aria-labelledby="shared-leaderboard-head">
              <div className="region__head">
                <h2 id="shared-leaderboard-head">Leaderboard</h2>
                <p>Click a model name to inspect its fold metrics and confusion matrix.</p>
              </div>
              <div className="table-wrap">
                <table className="table table--stack">
                  <thead>
                    <tr>
                      <th scope="col">Model</th>
                      <th scope="col" className="num">
                        Score ({run.primaryMetric ?? "primary"})
                      </th>
                      {mode === "learn" && <th scope="col">CV Folds</th>}
                      <th scope="col" className="num">
                        Time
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
                          {c.isRecommended && <span className="chip chip--cool">Recommended</span>}{" "}
                          {c.isSelected && <span className="chip chip--amber">Selected</span>}
                        </th>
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
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            {inspected && <SharedCandidateDetails candidate={inspected} mode={mode} />}

            {run.featureImportance && run.featureImportance.length > 0 && (
              <section className="region" aria-labelledby="shared-imp-head">
                <div className="region__head">
                  <h2 id="shared-imp-head">What drives predictions</h2>
                  <p>
                    {mode === "learn"
                      ? "Permutation importance on the recommended model."
                      : "Columns that mattered most when making predictions."}
                  </p>
                </div>
                <div className="panel panel__body">
                  <ul className="bar-list">
                    {(() => {
                      const top = run.featureImportance.slice(0, 12);
                      const maxVal = Math.max(...top.map((i) => Math.abs(i.importance)), 1e-9);
                      return top.map((item) => {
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
                      });
                    })()}
                  </ul>
                </div>
              </section>
            )}
          </motion.div>
        )}
      </main>
    </>
  );
}

function SharedModeSwitch({ mode, setMode }: { mode: Mode; setMode: (m: Mode) => void }) {
  const name = useId();
  return (
    <div className="switch" role="radiogroup" aria-label="Detail level">
      {(
        [
          { value: "simple", label: "Simple" },
          { value: "learn", label: "Learn" },
        ] as const
      ).map((o) => (
        <label key={o.value}>
          <input
            type="radio"
            name={name}
            value={o.value}
            checked={mode === o.value}
            onChange={() => setMode(o.value)}
          />
          {o.label}
        </label>
      ))}
    </div>
  );
}

function SharedCandidateDetails({ candidate, mode }: { candidate: ModelCandidate; mode: Mode }) {
  const metrics = candidate.metrics ?? {};
  const scalarMetrics = Object.entries(metrics).filter(
    ([k, v]) => typeof v === "number" && k !== "confusion_matrix",
  ) as [string, number][];
  const cm = Array.isArray(metrics.confusion_matrix) ? (metrics.confusion_matrix as number[][]) : null;

  return (
    <section className="region" aria-labelledby="shared-details-head">
      <div className="region__head">
        <h2 id="shared-details-head">{candidate.algorithm} metrics</h2>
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
