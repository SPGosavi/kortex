"use client";

import Link from "next/link";
import { useParams } from "next/navigation";

import { AppShell } from "@/components/AppShell";
import { DropZone } from "@/components/DropZone";
import { EmptyState, ErrorState, Spinner, TableSkeleton } from "@/components/states";
import { formatBytes, formatCount, formatWhen } from "@/lib/format";
import { useAddSample, useDataSources, useProject, useSamples } from "@/lib/queries";
import type { DataSourceStatus } from "@/lib/types";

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

  return (
    <section className="region" aria-labelledby="sources-head">
      <div className="region__head">
        <h2 id="sources-head">Data sources</h2>
        {sources.data?.some((d) => d.status === "PROFILING") && (
          <p role="status">Profiling runs in the background. This list updates by itself.</p>
        )}
      </div>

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
