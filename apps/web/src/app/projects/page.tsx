"use client";

import { FolderPlus, Sparkles } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";

import { AppShell } from "@/components/AppShell";
import { EmptyState, ErrorState, Spinner, TableSkeleton } from "@/components/states";
import { formatCount, formatWhen } from "@/lib/format";
import { useCreateProject, useProjects, useSamples, useStartFromSample } from "@/lib/queries";

export default function ProjectsPage() {
  const projects = useProjects();
  const isEmpty = projects.data?.length === 0;

  return (
    <AppShell crumbs={[{ label: "Projects" }]}>
      <div className="page-head">
        <div>
          <h1>Projects</h1>
          <p>Each project holds the spreadsheets you add and the models trained on them.</p>
        </div>
        <NewProject primary={!isEmpty && !projects.isLoading} />
      </div>

      {projects.isLoading && <TableSkeleton label="Loading your projects" />}
      {projects.isError && <ErrorState error={projects.error} onRetry={() => projects.refetch()} />}
      {isEmpty && <FirstProject />}
      {projects.data && projects.data.length > 0 && (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th scope="col">Name</th>
                <th scope="col" className="num">Data sources</th>
                <th scope="col" className="num">Training runs</th>
                <th scope="col">Created</th>
              </tr>
            </thead>
            <tbody>
              {projects.data.map((p) => (
                <tr key={p.id}>
                  <td className="table__name">
                    <Link href={`/projects/${p.id}`}>{p.name}</Link>
                  </td>
                  <td className="num measured measured--ink">{formatCount(p.dataSourceCount)}</td>
                  <td className="num measured measured--ink">{formatCount(p.runCount)}</td>
                  <td className="measured">{formatWhen(p.createdAt)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </AppShell>
  );
}

function NewProject({ primary }: { primary: boolean }) {
  const router = useRouter();
  const create = useCreateProject();
  const [error, setError] = useState<string | null>(null);

  const onSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const input = e.currentTarget.elements.namedItem("name") as HTMLInputElement;
    const name = input.value.trim();
    if (!name) {
      setError("Give the project a name, like the question you want answered.");
      input.focus();
      return;
    }
    setError(null);
    create.mutate(name, {
      onSuccess: (p) => router.push(`/projects/${p.id}`),
      onError: (err) => setError(err.message),
    });
  };

  return (
    <form className="inline-form" onSubmit={onSubmit} noValidate aria-label="New project">
      <label htmlFor="project-name">New project</label>
      <div className="inline-form__row">
        <input
          id="project-name"
          name="name"
          className="input"
          placeholder="Customer churn"
          maxLength={120}
          autoComplete="off"
          aria-invalid={error ? true : undefined}
          aria-describedby="project-name-help"
        />
        <button
          type="submit"
          className={`btn${primary ? " btn--primary" : ""}`}
          disabled={create.isPending}
          aria-busy={create.isPending}
        >
          {create.isPending ? <Spinner /> : <FolderPlus size={14} aria-hidden="true" />}
          Create project
        </button>
      </div>
      <p id="project-name-help" className={`field__help${error ? " field__help--error" : ""}`}>
        {error ?? ""}
      </p>
    </form>
  );
}

function FirstProject() {
  const samples = useSamples();
  const start = useStartFromSample();
  const available = samples.data?.filter((s) => s.available) ?? [];
  const [first, ...rest] = available;

  return (
    <>
      <EmptyState
        title="No projects yet"
        actions={
          first && (
            <>
              <button
                type="button"
                className="btn btn--primary"
                onClick={() => start.mutate(first)}
                disabled={start.isPending}
                aria-busy={start.isPending && start.variables?.id === first.id}
              >
                {start.isPending && start.variables?.id === first.id ? <Spinner /> : <Sparkles size={14} aria-hidden="true" />}
                Open {first.name}
              </button>
              {rest.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className="btn"
                  onClick={() => start.mutate(s)}
                  disabled={start.isPending}
                  aria-busy={start.isPending && start.variables?.id === s.id}
                >
                  {start.isPending && start.variables?.id === s.id && <Spinner />}
                  Open {s.name}
                </button>
              ))}
            </>
          )
        }
      >
        A project holds one question and the data that answers it. Name one above, or open a
        sample dataset to see how Kortex works.
      </EmptyState>
      {start.isError && (
        <div className="gap-above">
          <ErrorState title="The sample didn't open" error={start.error} />
        </div>
      )}
    </>
  );
}
