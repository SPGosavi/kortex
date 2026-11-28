"use client";

import Link from "next/link";
import { useParams } from "next/navigation";

import { AppShell } from "@/components/AppShell";
import { Histogram } from "@/components/Histogram";
import { ErrorState, TableSkeleton } from "@/components/states";
import { asSentence, formatBytes, formatCount, formatNumber, formatPct, formatWhen, SEMANTIC_LABEL } from "@/lib/format";
import { useMode, type Mode } from "@/lib/mode";
import { useDataSource, useProject } from "@/lib/queries";
import type { ColumnProfile, DataSource, LeakageWarning, TargetSuggestion } from "@/lib/types";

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

  return (
    <>
      <Head ds={ds} />

      <dl className="panels readings" aria-label="Measured">
        <Reading label="Rows" value={formatCount(profile.row_count)} />
        <Reading label="Columns" value={formatCount(profile.column_count)} />
        <Reading label="Duplicate rows" value={formatCount(profile.duplicate_rows)} />
        <Reading label="File size" value={formatBytes(ds.sizeBytes)} />
      </dl>

      {warnings.length > 0 && <Warnings warnings={warnings} />}

      {suggestions.length > 0 && <Targets suggestions={suggestions} mode={mode} />}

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

function Targets({ suggestions, mode }: { suggestions: TargetSuggestion[]; mode: Mode }) {
  const shown = mode === "learn" ? suggestions : suggestions.slice(0, 3);
  return (
    <section className="region" aria-labelledby="targets-head">
      <div className="region__head">
        <h2 id="targets-head">Columns you could predict</h2>
        <p>Ranked by how much they look like an outcome. You choose when you train.</p>
      </div>
      <ul className="suggestions">
        {shown.map((s) => (
          <li key={s.column} className="suggestion">
            <span className="table__name">{s.column}</span>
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
