"use client";

import Link from "next/link";
import { useEffect } from "react";

export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error(error);
  }, [error]);

  return (
    <main className="container main">
      <div className="error" role="alert">
        <h1>Something went wrong</h1>
        <p>{error.message || "An unexpected error occurred while rendering this page."}</p>
        <div className="train-form__actions gap-above">
          <button type="button" className="btn btn--primary" onClick={reset}>
            Try again
          </button>
          <Link href="/projects" className="btn">
            Back to projects
          </Link>
        </div>
      </div>
    </main>
  );
}
