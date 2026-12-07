"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { AnimatePresence, motion } from "framer-motion";
import { ArrowDown, ArrowUp, Check, Cpu, Eye, Sparkles, Trash2, Undo2, X } from "lucide-react";
import { useEffect, useState } from "react";

import { AiNarration } from "@/components/AiNarration";
import { ErrorState, Spinner, TableSkeleton } from "@/components/states";
import { useToast } from "@/components/Toast";
import { api } from "@/lib/api";
import { formatCount, formatNumber } from "@/lib/format";
import { type Mode } from "@/lib/mode";
import { useAutoFeatures, useDatasetExplore, useDatasetPreview } from "@/lib/queries";
import type { ColumnProfile, LeakageWarning } from "@/lib/types";

export interface RecipeStepItem {
  id: string;
  op: string;
  enabled: boolean;
  source: "user" | "ai" | "auto";
  reason?: string;
  [key: string]: unknown;
}

export function buildInitialPendingSteps(warnings: LeakageWarning[]): RecipeStepItem[] {
  const dropCols = warnings
    .filter((w) => w.recommended_action === "drop_columns")
    .map((w) => w.column);
  if (dropCols.length === 0) return [];
  return [
    {
      id: "suggest-drop-flagged",
      op: "drop_columns",
      columns: dropCols,
      enabled: true,
      source: "ai",
      reason: `Drop flagged column(s): ${dropCols.join(", ")}.`,
    },
  ];
}

export function describeStep(step: RecipeStepItem): string {
  const cols = Array.isArray(step.columns) ? (step.columns as string[]).join(", ") : "";
  switch (step.op) {
    case "drop_columns":
      return `Drop columns: ${cols}`;
    case "drop_rows_na":
      return `Drop rows with missing values (${String(step.how ?? "any")})`;
    case "drop_duplicates":
      return "Remove duplicate rows";
    case "coerce_numeric":
      return `Parse numbers in ${cols}`;
    case "coerce_datetime":
      return `Parse dates in ${cols}`;
    case "impute":
      return `Fill missing in ${cols} (${String(step.strategy ?? "median")})`;
    case "encode":
      return `Encode categories in ${cols} (${String(step.method ?? "onehot")})`;
    case "scale":
      return `Scale numbers in ${cols} (${String(step.method ?? "standard")})`;
    case "clip_outliers":
      return `Clip outliers in ${cols} (${String(step.method ?? "iqr")})`;
    case "derive":
      return `Engineer feature: ${String(step.name ?? "derived")}`;
    default:
      return step.op;
  }
}

export function compileStepCode(step: RecipeStepItem): string {
  const cols = JSON.stringify(step.columns ?? []);
  switch (step.op) {
    case "drop_columns":
      return `df = df.drop(columns=${cols}, errors="ignore")`;
    case "drop_rows_na":
      return `df = df.dropna(subset=${step.columns ? cols : "None"}, how=${JSON.stringify(step.how ?? "any")})`;
    case "drop_duplicates":
      return "df = df.drop_duplicates()";
    case "coerce_numeric":
      return `StepTransformer(CoerceNumericStep(columns=${cols}, strip_pattern=${JSON.stringify(step.strip_pattern ?? "auto")}))`;
    case "coerce_datetime":
      return `StepTransformer(CoerceDatetimeStep(columns=${cols}))`;
    case "impute":
      return `SimpleImputer(strategy=${JSON.stringify(step.strategy ?? "median")})  # columns=${cols}`;
    case "encode":
      return step.method === "ordinal"
        ? `OrdinalEncoder(handle_unknown="use_encoded_value")  # columns=${cols}`
        : `OneHotEncoder(handle_unknown="ignore")  # columns=${cols}`;
    case "scale":
      return `StandardScaler()  # method=${JSON.stringify(step.method ?? "standard")}, columns=${cols}`;
    case "clip_outliers":
      return `StepTransformer(ClipOutliersStep(columns=${cols}, method=${JSON.stringify(step.method ?? "iqr")}))`;
    case "derive":
      return `StepTransformer(DeriveStep(name=${JSON.stringify(step.name ?? "feature")}, expr=${JSON.stringify(step.expr ?? {})}))`;
    default:
      return `StepTransformer(${step.op})`;
  }
}

export function CleanTab({
  dataSourceId,
  targetColumn,
  columns,
  steps,
  onStepsChange,
  pendingSteps,
  onPendingChange,
  mode,
}: {
  dataSourceId: string;
  targetColumn?: string;
  columns: ColumnProfile[];
  steps: RecipeStepItem[];
  onStepsChange: (next: RecipeStepItem[]) => void;
  pendingSteps: RecipeStepItem[];
  onPendingChange: (next: RecipeStepItem[]) => void;
  mode: Mode;
}) {
  const qc = useQueryClient();
  const { notify } = useToast();
  const preview = useDatasetPreview(dataSourceId);
  const autoFeatures = useAutoFeatures(dataSourceId);
  const [undoStack, setUndoStack] = useState<RecipeStepItem[][]>([]);
  const [op, setOp] = useState("drop_columns");
  const [col, setCol] = useState(columns[0]?.name ?? "");
  const [strategy, setStrategy] = useState("median");
  const [fillValue, setFillValue] = useState("0");
  const [showBefore, setShowBefore] = useState(false);
  const [lastInteractionId, setLastInteractionId] = useState<string | null>(null);

  const suggest = useMutation({
    mutationFn: () =>
      api.post<{ interactionId: string | null; steps: RecipeStepItem[]; rejectedCount: number }>(
        "/ai/suggest-recipe",
        {
          dataSourceId,
          targetColumn: targetColumn || undefined,
          existingSteps: steps,
        },
      ),
    onSuccess: (data) => {
      setLastInteractionId(data.interactionId);
      const existingIds = new Set([...steps, ...pendingSteps].map((s) => s.id));
      const fresh = data.steps.filter((s) => !existingIds.has(s.id));
      if (fresh.length > 0) {
        onPendingChange([...pendingSteps, ...fresh]);
      }
      void qc.invalidateQueries({ queryKey: ["ai", "usage"] });
    },
  });

  const sendFeedback = (accepted: boolean) => {
    if (!lastInteractionId) return;
    void api.post(`/ai/interactions/${lastInteractionId}/feedback`, { accepted }).catch(() => {});
  };

  const commit = (next: RecipeStepItem[]) => {
    setUndoStack((u) => [...u.slice(-14), steps]);
    onStepsChange(next);
  };

  const undo = () => {
    const prev = undoStack[undoStack.length - 1];
    if (!prev) return;
    setUndoStack((u) => u.slice(0, -1));
    onStepsChange(prev);
  };

  const addStep = () => {
    const id = `step-${Date.now().toString(36)}`;
    let item: RecipeStepItem;
    if (op === "drop_duplicates") {
      item = { id, op, enabled: true, source: "user" };
    } else if (op === "drop_rows_na") {
      item = { id, op, how: "any", columns: col ? [col] : null, enabled: true, source: "user" };
    } else if (op === "impute") {
      let parsedFill: string | number | undefined;
      if (strategy === "constant") {
        const trimmed = fillValue.trim();
        const selectedCol = columns.find((c) => c.name === col);
        const isNumCol = selectedCol?.semantic_type === "numeric" || selectedCol?.semantic_type === "currency";
        if (trimmed === "") {
          parsedFill = isNumCol ? 0 : "missing";
        } else {
          const num = Number(trimmed);
          parsedFill = Number.isFinite(num) ? num : trimmed;
        }
      }
      item = {
        id,
        op,
        columns: [col],
        strategy,
        ...(strategy === "constant" ? { fill_value: parsedFill } : {}),
        enabled: true,
        source: "user",
      };
    } else if (op === "encode") {
      item = { id, op, columns: [col], method: "onehot", enabled: true, source: "user" };
    } else if (op === "scale") {
      item = { id, op, columns: [col], method: "standard", enabled: true, source: "user" };
    } else if (op === "clip_outliers") {
      item = { id, op, columns: [col], method: "iqr", enabled: true, source: "user" };
    } else {
      item = { id, op, columns: [col], enabled: true, source: "user" };
    }
    commit([...steps, item]);
  };

  const move = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= steps.length) return;
    const copy = [...steps];
    [copy[index], copy[target]] = [copy[target], copy[index]];
    commit(copy);
  };

  const acceptPending = (item: RecipeStepItem) => {
    onPendingChange(pendingSteps.filter((p) => p.id !== item.id));
    commit([...steps, item]);
    sendFeedback(true);
  };

  const acceptAllPending = () => {
    if (pendingSteps.length === 0) return;
    commit([...steps, ...pendingSteps]);
    onPendingChange([]);
    sendFeedback(true);
  };

  const rejectPending = (id: string) => {
    onPendingChange(pendingSteps.filter((p) => p.id !== id));
    sendFeedback(false);
  };

  const runPreview = () => {
    preview.mutate({
      recipe: { schema_version: 1, steps },
      limit: 20,
    });
  };

  const runAutoFeatures = () => {
    if (!targetColumn) return;
    autoFeatures.mutate(
      {
        targetColumn,
        recipe: steps.length > 0 ? { schema_version: 1, steps } : undefined,
      },
      {
        onSuccess: (data) => {
          const existingIds = new Set([...steps, ...pendingSteps].map((s) => s.id));
          const fresh = (data.steps as RecipeStepItem[]).filter((s) => !existingIds.has(s.id));
          if (fresh.length > 0) {
            onPendingChange([...pendingSteps, ...fresh]);
            notify(
              `Proposed ${fresh.length} CV-verified feature${fresh.length === 1 ? "" : "s"}`,
              "ok",
            );
          } else {
            notify("No candidate transforms improved the baseline CV score.", "info");
          }
        },
        onError: (err) => notify(err.message, "bad"),
      },
    );
  };

  return (
    <div className="region">
      {pendingSteps.length > 0 && (
        <section className="panel panel__body gap-below" aria-label="Suggested cleaning steps">
          <div className="region__head">
            <div>
              <h2>Suggested steps</h2>
              <p>Review before applying. Nothing runs automatically.</p>
            </div>
            <button type="button" className="btn btn--primary" onClick={acceptAllPending}>
              <Check size={14} aria-hidden="true" />
              Accept all safe ({pendingSteps.length})
            </button>
          </div>
          <ul className="step-list">
            <AnimatePresence initial={false}>
              {pendingSteps.map((p) => (
                <motion.li
                  key={p.id}
                  className="step-item step-item--pending"
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -4 }}
                  transition={{ duration: 0.18 }}
                >
                  <div>
                    <span className="table__name">{describeStep(p)}</span>
                    {p.reason && <span className="table__sub">{p.reason}</span>}
                    {mode === "learn" && <code className="table__sub measured">{compileStepCode(p)}</code>}
                  </div>
                  <div className="train-form__actions">
                    <button type="button" className="btn btn--primary" onClick={() => acceptPending(p)}>
                      <Check size={14} aria-hidden="true" />
                      Accept
                    </button>
                    <button type="button" className="btn btn--quiet" onClick={() => rejectPending(p.id)}>
                      <X size={14} aria-hidden="true" />
                      Reject
                    </button>
                  </div>
                </motion.li>
              ))}
            </AnimatePresence>
          </ul>
        </section>
      )}

      <section className="panel panel__body" aria-labelledby="clean-head">
        <div className="region__head">
          <h2 id="clean-head">Cleaning recipe</h2>
          <p>
            {mode === "learn"
              ? "Steps compile into the sklearn Pipeline so training and prediction apply identical transforms."
              : "Add steps in order. Kortex replays them automatically when training."}
          </p>
        </div>

        <div className="train-form__grid">
          <div className="field">
            <label htmlFor="clean-op">Operation</label>
            <select id="clean-op" className="input" value={op} onChange={(e) => setOp(e.target.value)}>
              <option value="drop_columns">Drop column</option>
              <option value="drop_duplicates">Remove duplicate rows</option>
              <option value="drop_rows_na">Drop rows with missing</option>
              <option value="coerce_numeric">Parse numbers</option>
              <option value="coerce_datetime">Parse dates</option>
              <option value="impute">Fill missing values</option>
              <option value="encode">Encode categories</option>
              <option value="scale">Scale numbers</option>
              <option value="clip_outliers">Clip outliers</option>
            </select>
          </div>

          {op !== "drop_duplicates" && (
            <div className="field">
              <label htmlFor="clean-col">Column</label>
              <select id="clean-col" className="input" value={col} onChange={(e) => setCol(e.target.value)}>
                {columns.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name}
                  </option>
                ))}
              </select>
            </div>
          )}

          {op === "impute" && (
            <>
              <div className="field">
                <label htmlFor="clean-strategy">Strategy</label>
                <select id="clean-strategy" className="input" value={strategy} onChange={(e) => setStrategy(e.target.value)}>
                  <option value="median">Median</option>
                  <option value="mean">Mean</option>
                  <option value="most_frequent">Most frequent</option>
                  <option value="constant">Constant</option>
                </select>
              </div>
              {strategy === "constant" && (
                <div className="field">
                  <label htmlFor="clean-fill-value">Fill value</label>
                  <input
                    id="clean-fill-value"
                    type="text"
                    className="input"
                    value={fillValue}
                    onChange={(e) => setFillValue(e.target.value)}
                    placeholder="0 or missing"
                  />
                </div>
              )}
            </>
          )}
        </div>

        <div className="train-form__actions gap-above">
          <button type="button" className="btn" onClick={addStep}>
            Add step
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => suggest.mutate()}
            disabled={suggest.isPending}
            aria-busy={suggest.isPending}
          >
            {suggest.isPending ? <Spinner /> : <Sparkles size={14} aria-hidden="true" />}
            Suggest cleaning steps (AI)
          </button>
          <button
            type="button"
            className="btn"
            onClick={runAutoFeatures}
            disabled={!targetColumn || autoFeatures.isPending}
            aria-busy={autoFeatures.isPending}
            title={targetColumn ? `Evaluate ratio, log1p, and date features against ${targetColumn}` : "Select a target first"}
          >
            {autoFeatures.isPending ? <Spinner /> : <Cpu size={14} aria-hidden="true" />}
            Auto-engineer features
          </button>
          <button type="button" className="btn btn--primary" onClick={runPreview} disabled={preview.isPending}>
            {preview.isPending ? <Spinner /> : <Eye size={14} aria-hidden="true" />}
            Preview changes
          </button>
          <button type="button" className="btn btn--quiet" onClick={undo} disabled={undoStack.length === 0}>
            <Undo2 size={14} aria-hidden="true" />
            Undo
          </button>
        </div>

        {suggest.isError && (
          <p className="field__help field__help--error gap-above" role="alert">
            {suggest.error.message}
          </p>
        )}

        {steps.length > 0 && (
          <ul className="step-list gap-above">
            {steps.map((s, idx) => (
              <li key={s.id} className="step-item">
                <div>
                  <label className="step-item__check">
                    <input
                      type="checkbox"
                      checked={s.enabled}
                      onChange={() =>
                        commit(steps.map((item) => (item.id === s.id ? { ...item, enabled: !item.enabled } : item)))
                      }
                    />
                    <span className={s.enabled ? "table__name" : "measured"}>{describeStep(s)}</span>
                  </label>
                  {mode === "learn" && <code className="table__sub measured">{compileStepCode(s)}</code>}
                </div>
                <div className="train-form__actions">
                  <button type="button" className="btn btn--quiet" onClick={() => move(idx, -1)} disabled={idx === 0} aria-label="Move step up">
                    <ArrowUp size={14} aria-hidden="true" />
                    Up
                  </button>
                  <button
                    type="button"
                    className="btn btn--quiet"
                    onClick={() => move(idx, 1)}
                    disabled={idx === steps.length - 1}
                    aria-label="Move step down"
                  >
                    <ArrowDown size={14} aria-hidden="true" />
                    Down
                  </button>
                  <button
                    type="button"
                    className="btn btn--quiet"
                    onClick={() => commit(steps.filter((item) => item.id !== s.id))}
                    aria-label="Remove step"
                  >
                    <Trash2 size={14} aria-hidden="true" />
                    Remove
                  </button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>

      {preview.isError && <ErrorState title="Preview failed" error={preview.error} onRetry={runPreview} />}

      {preview.data && (
        <section className="region panel panel__body" aria-label="Before and after preview">
          <div className="region__head">
            <h3>
              Preview:{" "}
              <span className="measured">
                {formatCount(preview.data.before_row_count)} → {formatCount(preview.data.after_row_count)} rows,{" "}
                {preview.data.before_columns.length} → {preview.data.after_columns.length} columns
              </span>
            </h3>
            <button type="button" className="btn btn--quiet" onClick={() => setShowBefore((b) => !b)}>
              {showBefore ? "Show after" : "Show before"}
            </button>
          </div>
          {preview.data.issues.length > 0 && (
            <ul className="field__help field__help--error">
              {preview.data.issues.map((issue, i) => (
                <li key={i}>{issue.message}</li>
              ))}
            </ul>
          )}
          {(() => {
            const cols = showBefore ? preview.data.before_columns : preview.data.after_columns;
            const rows = showBefore ? preview.data.before_rows : preview.data.after_rows;
            return (
              <div className="table-wrap gap-above">
                <table className="table">
                  <thead>
                    <tr>
                      {cols.slice(0, 10).map((c) => (
                        <th key={c} scope="col">
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.slice(0, 10).map((r, ri) => (
                      <tr key={ri}>
                        {cols.slice(0, 10).map((c) => (
                          <td key={c} className="measured">
                            {r[c] === null || r[c] === undefined ? "null" : String(r[c])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          })()}
        </section>
      )}
    </div>
  );
}

export function ExploreTab({
  dataSourceId,
  targetColumn,
  steps,
}: {
  dataSourceId: string;
  targetColumn: string;
  steps: RecipeStepItem[];
}) {
  const explore = useDatasetExplore(dataSourceId);

  const stepsKey = JSON.stringify(steps);

  useEffect(() => {
    explore.mutate({
      targetColumn: targetColumn || undefined,
      recipe: steps.length > 0 ? { schema_version: 1, steps } : undefined,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dataSourceId, targetColumn, stepsKey]);

  if (explore.isPending) return <TableSkeleton rows={4} label="Computing correlations and plots" />;
  if (explore.isError) {
    return (
      <ErrorState
        title="Explore failed"
        error={explore.error}
        onRetry={() =>
          explore.mutate({
            targetColumn: targetColumn || undefined,
            recipe: steps.length > 0 ? { schema_version: 1, steps } : undefined,
          })
        }
      />
    );
  }
  if (!explore.data) return null;

  const { correlation, target_relations } = explore.data;
  const cols = correlation.columns;

  return (
    <div className="region">
      <section className="panel panel__body" aria-labelledby="corr-head">
        <div className="region__head">
          <h2 id="corr-head">Correlation heatmap</h2>
          <p>Numeric relationships (-1 cool blue to +1 amber).</p>
        </div>
        {cols.length < 2 ? (
          <p className="field__help">Need at least two numeric columns to compute correlations.</p>
        ) : (
          <div className="table-wrap">
            <table className="table heatmap">
              <thead>
                <tr>
                  <th />
                  {cols.map((c) => (
                    <th key={c} scope="col" className="heatmap__col">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {cols.map((rowName, r) => (
                  <tr key={rowName}>
                    <th scope="row" className="table__name">
                      {rowName}
                    </th>
                    {cols.map((colName, c) => {
                      const val = correlation.matrix[r]?.[c] ?? 0;
                      const bg =
                        val >= 0
                          ? `color-mix(in oklch, var(--color-accent) ${Math.round(Math.abs(val) * 65)}%, var(--color-paper-3))`
                          : `color-mix(in oklch, var(--color-cool) ${Math.round(Math.abs(val) * 65)}%, var(--color-paper-3))`;
                      return (
                        <td
                          key={colName}
                          className="heatmap__cell measured"
                          style={{ background: bg }}
                          title={`${rowName} vs ${colName}: ${val}`}
                        >
                          {val.toFixed(2)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {cols.length >= 2 && (
          <div className="gap-above">
            <AiNarration
              compact
              label="Explain this"
              payload={{
                kind: "chart",
                dataSourceId,
                chartTitle: "Correlation heatmap",
                chartData: correlation,
              }}
            />
          </div>
        )}
      </section>

      {target_relations.length > 0 && (
        <section className="region panel panel__body" aria-labelledby="rel-head">
          <div className="region__head">
            <h2 id="rel-head">Relationship to {targetColumn}</h2>
            <p>How numeric features vary across your target.</p>
          </div>
          <div className="train-form__grid">
            {target_relations.map((rel) => (
              <div key={rel.column} className="panel panel__body">
                <h3 className="table__name">{rel.column}</h3>
                {rel.kind === "correlation" ? (
                  <p className="measured gap-above">Correlation: {formatNumber(rel.score ?? 0)}</p>
                ) : (
                  <ul className="bar-list gap-above">
                    {(() => {
                      const maxAbs = Math.max(...rel.groups.map((g) => Math.abs(g.value)), 1e-9);
                      return rel.groups.map((g) => (
                        <li key={g.label} className="bar-list__item">
                          <span className="measured">{g.label}</span>
                          <span className="share__bar" aria-hidden="true">
                            <span
                              className="share__fill"
                              style={{ ["--share" as string]: Math.abs(g.value) / maxAbs }}
                            />
                          </span>
                          <span className="measured measured--ink">{formatNumber(g.value)}</span>
                        </li>
                      ));
                    })()}
                  </ul>
                )}
              </div>
            ))}
          </div>
          <div className="gap-above">
            <AiNarration
              compact
              label="Explain this"
              payload={{
                kind: "chart",
                dataSourceId,
                chartTitle: `Relationship to ${targetColumn}`,
                chartData: { target_column: targetColumn, target_relations },
              }}
            />
          </div>
        </section>
      )}
    </div>
  );
}
