import Link from "next/link";

export default function NotFound() {
  return (
    <main className="container main">
      <div className="empty">
        <h1>Page not found</h1>
        <p>The project, data source, or training run you asked for isn&rsquo;t here.</p>
        <div className="empty__actions">
          <Link href="/projects" className="btn btn--primary">
            Go to projects
          </Link>
        </div>
      </div>
    </main>
  );
}
