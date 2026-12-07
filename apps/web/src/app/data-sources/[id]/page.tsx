"use client";

import { AlertTriangle, BarChart3, Database, FlaskConical, Wand2 } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";

import { AiNarration } from "@/components/AiNarration";
import { AppShell } from "@/components/AppShell";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import {
  buildInitialPendingSteps,
  CleanTab,
  ExploreTab,
  type RecipeStepItem,
} from "@/components/CleanExploreTabs";
import { Histogram } from "@/components/Histogram";
import { ErrorState, Spinner, TableSkeleton } from "@/components/states";
import { asSentence, formatBytes, formatCount, formatNumber, formatPct, formatWhen, SEMANTIC_LABEL } from "@/lib/format";
import { useMode, type Mode } from "@/lib/mode";
import { useDataSource, useProject, useStartRun } from "@/lib/queries";
import type { ColumnProfile, DataSource, LeakageWarning, ProblemTypeEnum, TargetSuggestion } from "@/lib/types";

export default function ProfilePage() {
  const { id } = useParams<{ id: string }>();
  const ds = useDataSource(id);
  const project = useProject(ds.data?.projectId ?? "");
  const filename = ds.data?.filename ?? "Data source";

  const crumbs = [
    { label: "Projects", href: "/projects" },
    ...(ds.data ? [{ label: project.data?.name ?? "Project", href: `/projects/${ds.data.projectId}` }] : []),
    { label: filename },
  ];

  return (
    <AppShell crumbs={crumbs}>
      {ds.isLoading && <ProfileSkeleton label="Loading the profile" />}
      {ds.isError && <ErrorState title="This data source didn't open" error={ds.error} onRetry={() => ds.refetch()} />}
      {ds.data && <Profile ds={ds.data} />}
    </AppShell>
  );
}

function Profile({ ds }: { ds: DataSource }) {
  const { mode } = useMode();

  if (ds.status === "FAILED") {
    return (
      <>
        <Head ds={ds} />
        <div className="error" role="alert">
          <strong>Kortex couldn&rsquo;t read {ds.filename}</strong>
          <p>{ds.error ?? "The file couldn't be read. Open it in a spreadsheet app, save it again, then add it again."}</p>
          <div>
            <Link className="btn" href={`/projects/${ds.projectId}`}>
              Back to the project
            </Link>
          </div>
        </div>
      </>
    );
  }

  if (ds.status === "PROFILING" || !ds.profile) {
    return (
      <>
        <Head ds={ds} />
        <ColdStartBanner active stage="profiling" />
        <ProfileSkeleton label={`Profiling ${ds.filename}. Its columns appear here when it finishes.`} visible />
      </>
    );
  }

  const profile = ds.profile;
  const warnings = ds.leakageWarnings ?? [];
  const warnedColumns = new Map(warnings.map((w) => [w.column, w]));
  // An identifier is never something to predict, even if it looks numeric.
  const idColumns = new Set(profile.columns.filter((c) => c.semantic_type === "id").map((c) => c.name));
  const suggestions = ((profile.target_suggestions ?? []) as unknown as TargetSuggestion[]).filter(
    (s) => !idColumns.has(s.column),
  );
  const defaultTarget =
    suggestions[0]?.column ??
    profile.columns.find((c) => !idColumns.has(c.name))?.name ??
    profile.columns[0]?.name ??
    "";
  const recipeStorageKey = `kortex.recipe.${ds.id}`;
  const [selectedTarget, setSelectedTarget] = useState(defaultTarget);
  const [tab, setTab] = useState<"profile" | "clean" | "explore" | "train">("profile");
  const [steps, setSteps] = useState<RecipeStepItem[]>(() => {
    if (typeof window === "undefined") return [];
    try {
      const saved = window.sessionStorage.getItem(recipeStorageKey);
      const parsed: unknown = saved ? JSON.parse(saved) : null;
      return Array.isArray(parsed) ? (parsed as RecipeStepItem[]) : [];
    } catch {
      return [];
    }
  });
  const [pendingSteps, setPendingSteps] = useState<RecipeStepItem[]>(() =>
    buildInitialPendingSteps(warnings),
  );

  useEffect(() => {
    try {
      window.sessionStorage.setItem(recipeStorageKey, JSON.stringify(steps));
    } catch {
      // ignore storage quota errors
    }
  }, [recipeStorageKey, steps]);

  useEffect(() => {
    if (!selectedTarget && defaultTarget) setSelectedTarget(defaultTarget);
  }, [defaultTarget, selectedTarget]);

  const pickTarget = (col: string) => {
    setSelectedTarget(col);
    setTab("train");
  };

  return (
    <>
      <Head ds={ds} />

      <dl className="panels readings" aria-label="Measured">
        <Reading label="Rows" value={formatCount(profile.row_count)} />
        <Reading label="Columns" value={formatCount(profile.column_count)} />
        <Reading label="Duplicate rows" value={formatCount(profile.duplicate_rows)} />
        <Reading label="File size" value={formatBytes(ds.sizeBytes)} />
      </dl>

      <div className="tabs region" role="tablist" aria-label="Dataset workflow">
        <button type="button" role="tab" aria-selected={tab === "profile"} onClick={() => setTab("profile")}>
          <Database size={14} aria-hidden="true" className="inline-icon" />
          Profile
        </button>
        <button type="button" role="tab" aria-selected={tab === "clean"} onClick={() => setTab("clean")}>
          <Wand2 size={14} aria-hidden="true" className="inline-icon" />
          Clean{steps.length > 0 ? ` (${steps.length})` : ""}
        </button>
        <button type="button" role="tab" aria-selected={tab === "explore"} onClick={() => setTab("explore")}>
          <BarChart3 size={14} aria-hidden="true" className="inline-icon" />
          Explore
        </button>
        <button type="button" role="tab" aria-selected={tab === "train"} onClick={() => setTab("train")}>
          <FlaskConical size={14} aria-hidden="true" className="inline-icon" />
          Train
        </button>
      </div>

      {tab === "profile" && (
        <>
          <div className="region">
            <AiNarration
              label="Summarize dataset"
              payload={{ kind: "dataset", dataSourceId: ds.id }}
            />
          </div>

          {warnings.length > 0 && <Warnings warnings={warnings} />}

          {suggestions.length > 0 && (
            <Targets suggestions={suggestions} mode={mode} selectedTarget={selectedTarget} onPick={pickTarget} />
          )}

          <section className="region" aria-labelledby="columns-head">
            <div className="region__head">
              <h2 id="columns-head">Columns</h2>
              <p>{mode === "learn" ? "Types are inferred from the values, not the header." : "What Kortex found in each column."}</p>
            </div>
            <div className="table-wrap">
              <table className="table table--stack">
                <thead>
                  <tr>
                    <th scope="col">Column</th>
                    <th scope="col">Type</th>
                    <th scope="col">Missing</th>
                    <th scope="col" className="num">Distinct</th>
                    <th scope="col">Values</th>
                  </tr>
                </thead>
                <tbody>
                  {profile.columns.map((c) => (
                    <ColumnRow key={c.name} column={c} warning={warnedColumns.get(c.name)} mode={mode} />
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      {tab === "clean" && (
        <CleanTab
          dataSourceId={ds.id}
          targetColumn={selectedTarget || defaultTarget}
          columns={profile.columns}
          steps={steps}
          onStepsChange={setSteps}
          pendingSteps={pendingSteps}
          onPendingChange={setPendingSteps}
          mode={mode}
        />
      )}

      {tab === "explore" && (
        <ExploreTab
          dataSourceId={ds.id}
          targetColumn={selectedTarget || defaultTarget}
          steps={steps}
        />
      )}

      {tab === "train" && (
        <TrainSection
          dataSourceId={ds.id}
          columns={profile.columns}
          suggestions={suggestions}
          targetColumn={selectedTarget || defaultTarget}
          onTargetChange={setSelectedTarget}
          recipeSteps={steps}
          mode={mode}
        />
      )}
    </>
  );
}

function Head({ ds }: { ds: DataSource }) {
  return (
    <div className="page-head">
      <div>
        <h1>{ds.filename}</h1>
        <p>
          Added {formatWhen(ds.createdAt)}
          {ds.sheetName ? `, sheet ${ds.sheetName}` : ""}.
        </p>
      </div>
    </div>
  );
}

function Reading({ label, value }: { label: string; value: string }) {
  return (
    <div className="reading">
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}

function Warnings({ warnings }: { warnings: LeakageWarning[] }) {
  return (
    <p className="check-line" role="note">
      <span className="chip chip--amber">
        <AlertTriangle size={12} aria-hidden="true" />
        {warnings.length === 1 ? "1 column to check" : `${warnings.length} columns to check`}
      </span>{" "}
      before training:{" "}
      {warnings.map((w, i) => (
        <span key={`${w.column}-${w.kind}`}>
          {i > 0 && ", "}
          <a className="link" href={`#col-${encodeURIComponent(w.column)}`}>
            {w.column}
          </a>
        </span>
      ))}
    </p>
  );
}

function Targets({
  suggestions,
  mode,
  selectedTarget,
  onPick,
}: {
  suggestions: TargetSuggestion[];
  mode: Mode;
  selectedTarget: string;
  onPick: (column: string) => void;
}) {
  const shown = mode === "learn" ? suggestions : suggestions.slice(0, 3);
  return (
    <section className="region" aria-labelledby="targets-head">
      <div className="region__head">
        <h2 id="targets-head">Columns you could predict</h2>
        <p>Ranked by how much they look like an outcome. Click one to use it for training.</p>
      </div>
      <ul className="suggestions">
        {shown.map((s) => (
          <li key={s.column} className="suggestion">
            <button
              type="button"
              className="link table__name"
              onClick={() => onPick(s.column)}
              aria-pressed={selectedTarget === s.column}
            >
              {s.column}
            </button>
            <p>
              {s.problem_type === "classification" ? "Predicts a category." : "Predicts a number."}{" "}
              {mode === "learn" && asSentence(s.reason)}
            </p>
            {mode === "learn" ? (
              <span className="measured">{formatPct(s.confidence)} confidence</span>
            ) : (
              <span className="chip chip--cool">{s.problem_type === "classification" ? "Category" : "Number"}</span>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}

const METRICS: Record<ProblemTypeEnum, { value: string; label: string }[]> = {
  CLASSIFICATION: [
    { value: "f1_macro", label: "Macro F1 (balanced)" },
    { value: "accuracy", label: "Accuracy" },
    { value: "roc_auc", label: "ROC-AUC" },
    { value: "pr_auc", label: "PR-AUC" },
  ],
  REGRESSION: [
    { value: "rmse", label: "RMSE (lower is better)" },
    { value: "mae", label: "MAE (lower is better)" },
    { value: "r2", label: "R2 score" },
    { value: "mape", label: "MAPE (lower is better)" },
  ],
};

function TrainSection({
  dataSourceId,
  columns,
  suggestions,
  targetColumn,
  onTargetChange,
  recipeSteps,
  mode,
}: {
  dataSourceId: string;
  columns: ColumnProfile[];
  suggestions: TargetSuggestion[];
  targetColumn: string;
  onTargetChange: (col: string) => void;
  recipeSteps: RecipeStepItem[];
  mode: Mode;
}) {
  const startRun = useStartRun(dataSourceId);
  const suggestion = suggestions.find((s) => s.column === targetColumn);
  const colInfo = columns.find((c) => c.name === targetColumn);
  const inferredType: ProblemTypeEnum =
    suggestion?.problem_type === "regression" ||
    (!suggestion && colInfo && (colInfo.semantic_type === "numeric" || colInfo.semantic_type === "currency") && colInfo.unique_count > 15)
      ? "REGRESSION"
      : "CLASSIFICATION";

  const [problemType, setProblemType] = useState<ProblemTypeEnum>(inferredType);
  const [primaryMetric, setPrimaryMetric] = useState<string>(METRICS[inferredType][0].value);
  const [cvFolds, setCvFolds] = useState(5);
  const [timeBudgetSec, setTimeBudgetSec] = useState(60);

  useEffect(() => {
    setProblemType(inferredType);
    setPrimaryMetric(METRICS[inferredType][0].value);
  }, [inferredType, targetColumn]);

  const handleTypeChange = (next: ProblemTypeEnum) => {
    setProblemType(next);
    setPrimaryMetric(METRICS[next][0].value);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!targetColumn) return;
    startRun.mutate({
      targetColumn,
      problemType,
      primaryMetric,
      recipe: recipeSteps.length > 0 ? { schema_version: 1, steps: recipeSteps } : undefined,
      cvFolds,
      timeBudgetSec,
    });
  };

  return (
    <section className="region" aria-labelledby="train-head">
      <div className="region__head">
        <h2 id="train-head">Train models</h2>
        <p>
          {mode === "learn"
            ? "Trains all candidate algorithms with k-fold cross-validation so you can compare them."
            : "Pick what you want to predict and Kortex will train and rank candidate models."}
        </p>
      </div>
      <form className="panel panel__body train-form" onSubmit={handleSubmit}>
        <div className="train-form__grid">
          <div className="field">
            <label htmlFor="train-target">Column to predict</label>
            <select
              id="train-target"
              className="input"
              value={targetColumn}
              onChange={(e) => onTargetChange(e.target.value)}
            >
              {columns.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name}
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label htmlFor="train-type">Prediction type</label>
            <select
              id="train-type"
              className="input"
              value={problemType}
              onChange={(e) => handleTypeChange(e.target.value as ProblemTypeEnum)}
            >
              <option value="CLASSIFICATION">Category (Classification)</option>
              <option value="REGRESSION">Number (Regression)</option>
            </select>
          </div>

          <div className="field">
            <label htmlFor="train-metric">Ranking metric</label>
            <select
              id="train-metric"
              className="input"
              value={primaryMetric}
              onChange={(e) => setPrimaryMetric(e.target.value)}
            >
              {METRICS[problemType].map((m) => (
                <option key={m.value} value={m.value}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>

          {mode === "learn" && (
            <>
              <div className="field">
                <label htmlFor="train-folds">Cross-validation folds</label>
                <input
                  id="train-folds"
                  className="input"
                  type="number"
                  min={2}
                  max={10}
                  value={cvFolds}
                  onChange={(e) => setCvFolds(Math.max(2, Math.min(10, Number(e.target.value) || 5)))}
                />
              </div>
              <div className="field">
                <label htmlFor="train-budget">Time budget (seconds)</label>
                <input
                  id="train-budget"
                  className="input"
                  type="number"
                  min={10}
                  max={600}
                  step={5}
                  value={timeBudgetSec}
                  onChange={(e) => setTimeBudgetSec(Math.max(10, Math.min(600, Number(e.target.value) || 60)))}
                />
              </div>
            </>
          )}
        </div>

        {startRun.isError && (
          <p className="field__help field__help--error" role="alert">
            {startRun.error.message}
          </p>
        )}

        <div className="train-form__actions">
          <button type="submit" className="btn btn--primary" disabled={!targetColumn || startRun.isPending} aria-busy={startRun.isPending}>
            {startRun.isPending && <Spinner />}
            Start training
          </button>
          {suggestion && (
            <span className="field__help">
              Suggested: {suggestion.column} ({suggestion.problem_type})
            </span>
          )}
        </div>
      </form>
    </section>
  );
}

function ColumnRow({ column: c, warning, mode }: { column: ColumnProfile; warning?: LeakageWarning; mode: Mode }) {
  const label = SEMANTIC_LABEL[c.semantic_type] ?? { simple: c.semantic_type, learn: c.semantic_type };
  const missingWarn = c.null_pct > 0.3;
  return (
    <tr id={`col-${encodeURIComponent(c.name)}`} className={warning ? "row--warn" : undefined}>
      <th scope="row" className="table__name">
        {c.name}
        {warning && (
          <span className="table__sub row__warning">
            {warning.message}
            {mode === "learn" && (
              <span className="measured">
                {" "}
                {warning.kind.replace("_", " ")}, {warning.severity}
                {warning.score !== null && warning.score !== undefined ? `, score ${formatNumber(warning.score)}` : ""}
              </span>
            )}
          </span>
        )}
      </th>
      <td data-label="Type">
        <span>
          <span className="chip chip--cool">{mode === "learn" ? label.learn : label.simple}</span>
          {mode === "learn" && <span className="table__sub measured">{c.dtype}</span>}
        </span>
      </td>
      <td data-label="Missing">
        {c.null_count === 0 ? (
          <span className="measured measured--ink">none</span>
        ) : (
          <div className="share">
            <span className="measured measured--ink">
              {mode === "learn" ? `${formatCount(c.null_count)}, ${formatPct(c.null_pct)}` : formatPct(c.null_pct)}
            </span>
            <span className="share__bar" aria-hidden="true">
              <span className={`share__fill${missingWarn ? " share__fill--warn" : ""}`} style={{ ["--share" as string]: c.null_pct }} />
            </span>
          </div>
        )}
      </td>
      <td data-label="Distinct" className="num measured measured--ink">
        <span>
          {formatCount(c.unique_count)}
          {mode === "learn" && <span className="table__sub">{formatPct(c.unique_pct)}</span>}
        </span>
      </td>
      <td data-label="Values">
        <Values column={c} mode={mode} />
      </td>
    </tr>
  );
}

function Values({ column: c, mode }: { column: ColumnProfile; mode: Mode }) {
  if (c.semantic_type === "id") {
    return (
      <ul className="values" aria-label={`Example values in ${c.name}`}>
        {c.sample_values.slice(0, 3).map((v, i) => (
          <li key={i} className="measured">
            {String(v)}
          </li>
        ))}
        <li className="values__pct">a new value on every row</li>
      </ul>
    );
  }
  const s = c.numeric_summary;
  if (s) {
    return (
      <div>
        <span className="measured measured--ink">
          {formatNumber(s.min)} to {formatNumber(s.max)}
        </span>
        {mode === "learn" && (
          <>
            <Histogram column={c.name} summary={s} />
            <dl className="stats">
              <dt>mean</dt>
              <dd className="measured">{formatNumber(s.mean)}</dd>
              <dt>median</dt>
              <dd className="measured">{formatNumber(s.median)}</dd>
              <dt>std</dt>
              <dd className="measured">{formatNumber(s.std)}</dd>
            </dl>
          </>
        )}
      </div>
    );
  }
  const top = c.top_values ?? [];
  if (top.length > 0) {
    const limit = mode === "learn" ? 5 : 3;
    const shown = top.slice(0, limit);
    const more = c.unique_count - shown.length;
    return (
      <ul className="values" aria-label={`Most common values in ${c.name}`}>
        {shown.map((v) => (
          <li key={v.value}>
            <span className="measured">{v.value}</span>
            <span className="measured values__pct">
              {mode === "learn" ? `${formatCount(v.count)}, ${formatPct(v.pct)}` : formatPct(v.pct)}
            </span>
          </li>
        ))}
        {more > 0 && <li className="values__pct">and {formatCount(more)} more</li>}
      </ul>
    );
  }
  return (
    <ul className="values" aria-label={`Example values in ${c.name}`}>
      {c.sample_values.slice(0, 3).map((v, i) => (
        <li key={i} className="measured">
          {String(v)}
        </li>
      ))}
    </ul>
  );
}

function ProfileSkeleton({ label, visible = false }: { label: string; visible?: boolean }) {
  return (
    <>
      {visible && (
        <p role="status" className="gap-below">
          {label}
        </p>
      )}
      <div className="panels readings" aria-hidden="true">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="reading">
            <span className="skeleton" />
          </div>
        ))}
      </div>
      <div className="region">
        <TableSkeleton rows={6} label={label} />
      </div>
    </>
  );
}
