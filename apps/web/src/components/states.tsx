import type { ReactNode } from "react";

import { ApiError } from "@/lib/api";

export function Spinner() {
  return <span className="spinner keep-motion" aria-hidden="true" />;
}

/** A skeleton in the shape of a table: what's coming, not a generic spinner. */
export function TableSkeleton({ rows = 4, label }: { rows?: number; label: string }) {
  return (
    <div role="status" aria-live="polite">
      <span className="visually-hidden">{label}</span>
      {Array.from({ length: rows }, (_, i) => (
        <span key={i} className="skeleton skeleton--row" aria-hidden="true" />
      ))}
    </div>
  );
}

export function ErrorState({
  error,
  title = "That didn't load",
  onRetry,
}: {
  error: unknown;
  title?: string;
  onRetry?: () => void;
}) {
  const message =
    error instanceof ApiError || error instanceof Error ? error.message : "Something went wrong.";
  return (
    <div className="error" role="alert">
      <strong>{title}</strong>
      <p>{message}</p>
      {onRetry && (
        <div>
          <button type="button" className="btn" onClick={onRetry}>
            Try again
          </button>
        </div>
      )}
    </div>
  );
}

export function EmptyState({
  title,
  children,
  actions,
}: {
  title: string;
  children: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <div className="empty">
      <h2>{title}</h2>
      <p>{children}</p>
      {actions && <div className="empty__actions">{actions}</div>}
    </div>
  );
}
