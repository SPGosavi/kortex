"use client";

import Link from "next/link";
import { useParams } from "next/navigation";

import { AppShell } from "@/components/AppShell";
import { ColdStartBanner } from "@/components/ColdStartBanner";
import { DropZone } from "@/components/DropZone";
import { EmptyState, ErrorState, Spinner, TableSkeleton } from "@/components/states";
import { formatBytes, formatCount, formatNumber, formatWhen } from "@/lib/format";
import { useAddSample, useDataSources, useProject, useProjectRuns, useSamples } from "@/lib/queries";
import type { DataSourceStatus, RunStatus } from "@/lib/types";

export default function ProjectPage() {
  const { id } = useParams<{ id: string }>();
  const project = useProject(id);
  const name = project.data?.name ?? "Project";

  return (
    <AppShell crumbs={[{ label: "Projects", href: "/projects" }, { label: name }]}>
      {project.isError ? (
        <ErrorState title="This project didn't open" error={project.error} onRetry={() => project.refetch()} />
      ) : (
        <>
          <div className="page-head">
            <div>
              <h1>{project.isLoading ? <span className="skeleton" style={{ width: "12ch", height: "1em" }} /> : name}</h1>
              <p>Add a spreadsheet. Kortex profiles every column before you train anything.</p>
            </div>
          </div>

          <section className="region" aria-label="Add data">
            <div className="connect">
              <DropZone projectId={id} />
              <SampleShelf projectId={id} />
            </div>
          </section>

          <DataSources projectId={id} />
          <ProjectRuns projectId={id} />
        </>
      )}
    </AppShell>
  );
}

function SampleShelf({ projectId }: { projectId: string }) {
  const samples = useSamples();
  const add = useAddSample(projectId);

  return (
    <div className="panels samples" aria-labelledby="samples-head">
      <div className="samples__head">
        <h2 id="samples-head">Or use a sample</h2>
      </div>
      {samples.isLoading &&
        [0, 1, 2].map((i) => (
          <div key={i} className="sample" aria-hidden="true">
            <span className="skeleton" />
          </div>
        ))}
      {samples.isError && (
        <div className="sample">
          <p>The samples didn&rsquo;t load. {samples.error.message}</p>
        </div>
      )}
      {samples.data?.map((s) => (
        <div key={s.id} className="sample">
          <div>
            <h3>{s.name}</h3>
            <p>
              {s.description} <span className="measured">{s.filename}, {formatBytes(s.sizeBytes)}</span>
            </p>
          </div>
          <button
            type="button"
            className="btn"
            onClick={() => add.mutate(s.id)}
            disabled={!s.available || add.isPending}
            aria-busy={add.isPending && add.variables === s.id}
            title={s.available ? undefined : "This sample isn't installed on this server"}
          >
            {add.isPending && add.variables === s.id && <Spinner />}
            Add
            <span className="visually-hidden"> {s.name}</span>
          </button>
        </div>
      ))}
      {add.isError && (
        <div className="sample">
          <p className="field__help--error" role="alert">
            {add.error.message}
          </p>
        </div>
      )}
    </div>
  );
}

const STATUS: Record<DataSourceStatus, { label: string; chip: string }> = {
  PROFILING: { label: "Profiling", chip: "chip--cool" },
  READY: { label: "Ready", chip: "chip--ok" },
  FAILED: { label: "Failed", chip: "chip--bad" },
};

function DataSources({ projectId }: { projectId: string }) {
  const sources = useDataSources(projectId);
  const isProfiling = Boolean(sources.data?.some((d) => d.status === "PROFILING"));

  return (
    <section className="region" aria-labelledby="sources-head">
      <div className="region__head">
        <h2 id="sources-head">Data sources</h2>
        {isProfiling && (
          <p role="status">Profiling runs in the background. This list updates automatically.</p>
        )}
      </div>

      <ColdStartBanner active={isProfiling} stage="profiling" />

      {sources.isLoading && <TableSkeleton rows={2} label="Loading data sources" />}
      {sources.isError && <ErrorState error={sources.error} onRetry={() => sources.refetch()} />}
      {sources.data?.length === 0 && (
        <EmptyState title="Nothing added yet">
          A profile needs data first. Add a spreadsheet or a sample above, and it appears here while
          Kortex reads its columns.
        </EmptyState>
      )}
      {sources.data && sources.data.length > 0 && (
        <div className="table-wrap">
          <table className="table table--sources">
            <colgroup>
              <col className="c-file" />
              <col className="c-status" />
              <col className="c-num" />
              <col className="c-num" />
              <col className="c-num" />
              <col className="c-when" />
            </colgroup>
            <thead>
              <tr>
                <th scope="col">File</th>
                <th scope="col">Status</th>
                <th scope="col" className="num">Rows</th>
                <th scope="col" className="num">Columns</th>
                <th scope="col" className="num">Size</th>
                <th scope="col" className="when">Added</th>
              </tr>
            </thead>
            <tbody>
              {sources.data.map((d) => (
                <tr key={d.id}>
                  <td className="table__name">
                    {d.status === "READY" ? (
                      <Link href={`/data-sources/${d.id}`}>{d.filename}</Link>
                    ) : (
                      d.filename
                    )}
                    {d.status === "FAILED" && d.error && <span className="table__sub">{d.error}</span>}
                  </td>
                  <td>
                    <span className={`chip ${STATUS[d.status].chip}`}>{STATUS[d.status].label}</span>
                  </td>
                  <td className="num measured measured--ink">{formatCount(d.rowCount)}</td>
                  <td className="num measured measured--ink">{formatCount(d.columnCount)}</td>
                  <td className="num measured">{formatBytes(d.sizeBytes)}</td>
                  <td className="measured when">{formatWhen(d.createdAt)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

const RUN_STATUS: Record<RunStatus, { label: string; chip: string }> = {
  QUEUED: { label: "Queued", chip: "chip--cool" },
  RUNNING: { label: "Training", chip: "chip--amber" },
  DONE: { label: "Done", chip: "chip--ok" },
  FAILED: { label: "Failed", chip: "chip--bad" },
  CANCELLED: { label: "Cancelled", chip: "" },
};

function ProjectRuns({ projectId }: { projectId: string }) {
  const runs = useProjectRuns(projectId);

  if (runs.isLoading || (runs.data && runs.data.length === 0)) return null;

  return (
    <section className="region" aria-labelledby="runs-head">
      <div className="region__head">
        <h2 id="runs-head">Training runs</h2>
        <p>Open any run to inspect its leaderboard, compare models, or predict.</p>
      </div>
      {runs.isError && <ErrorState error={runs.error} onRetry={() => runs.refetch()} />}
      {runs.data && runs.data.length > 0 && (
        <div className="table-wrap">
          <table className="table table--stack">
            <thead>
              <tr>
                <th scope="col">Target</th>
                <th scope="col">Status</th>
                <th scope="col">Metric</th>
                <th scope="col">Recommended</th>
                <th scope="col" className="num">Best score</th>
                <th scope="col">Started</th>
              </tr>
            </thead>
            <tbody>
              {runs.data.map((r) => {
                const top = r.candidates?.find((c) => c.isSelected) ?? r.candidates?.find((c) => c.isRecommended) ?? r.candidates?.[0];
                const badge = RUN_STATUS[r.status];
                return (
                  <tr key={r.id}>
                    <th scope="row" className="table__name">
                      <Link href={`/runs/${r.id}`}>{r.targetColumn}</Link>
                    </th>
                    <td data-label="Status">
                      <span className={`chip ${badge.chip}`}>{badge.label}</span>
                    </td>
                    <td data-label="Metric" className="measured">{r.primaryMetric ?? "auto"}</td>
                    <td data-label="Recommended">{r.recommendedModel ?? "pending"}</td>
                    <td data-label="Best score" className="num measured measured--ink">
                      {top?.primaryScore !== null && top?.primaryScore !== undefined ? formatNumber(top.primaryScore) : "pending"}
                    </td>
                    <td data-label="Started" className="measured">{formatWhen(r.createdAt)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
