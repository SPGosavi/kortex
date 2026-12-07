"use client";

import { useQuery } from "@tanstack/react-query";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useRef, useState, type FormEvent } from "react";

import { KortexMark } from "@/components/KortexMark";
import { Spinner } from "@/components/states";
import { api } from "@/lib/api";
import { authClient, safeNext } from "@/lib/auth-client";
import type { AppConfig } from "@/lib/types";

type Tab = "sign-in" | "create";

export default function SignInPage() {
  return (
    <Suspense>
      <SignIn />
    </Suspense>
  );
}

function SignIn() {
  const router = useRouter();
  const params = useSearchParams();
  const next = safeNext(params.get("next"));
  const upgrading = params.has("upgrade");
  const [tab, setTab] = useState<Tab>(params.get("tab") === "create" || upgrading ? "create" : "sign-in");
  const [guestBusy, setGuestBusy] = useState(false);
  const [guestError, setGuestError] = useState<string | null>(null);
  const config = useQuery({ queryKey: ["config"], queryFn: () => api.get<AppConfig>("/config") });

  const done = () => {
    router.replace(next);
    router.refresh();
  };

  const tryAsGuest = async () => {
    setGuestBusy(true);
    setGuestError(null);
    const { error } = await authClient.signIn.anonymous();
    if (error) {
      setGuestBusy(false);
      setGuestError(error.message ?? "Guest sign-in didn't work. Try again in a moment.");
      return;
    }
    done();
  };

  return (
    <main className="container auth">
      <section className="auth__pitch" aria-labelledby="pitch">
        <span className="wordmark">
          <KortexMark />
          <span>Kortex</span>
        </span>
        {upgrading ? (
          <>
            <h1 id="pitch">Keep the work you did as a guest.</h1>
            <p className="lead">Create an account and your guest projects move into it.</p>
          </>
        ) : (
          <>
            <h1 id="pitch">Train a model on your own spreadsheet.</h1>
            <p className="lead">Upload a CSV, see what&rsquo;s inside, and pick the model that wins.</p>
            <ol className="auth__steps">
              <li>Upload a spreadsheet, or start from a sample</li>
              <li>Read its profile: types, gaps, likely targets</li>
              <li>Train several models and choose one yourself</li>
            </ol>
            <div>
              <button
                type="button"
                className="btn btn--primary"
                onClick={tryAsGuest}
                disabled={guestBusy}
                aria-busy={guestBusy}
              >
                {guestBusy && <Spinner />}
                Try it as a guest
              </button>
              <p className="field__help" aria-live="polite">
                {guestError ?? "No email needed. Create an account later to keep your work."}
              </p>
            </div>
          </>
        )}
      </section>

      <section className="panel auth__card" aria-label="Your account">
        <div className="tabs" role="tablist" aria-label="Account">
          <button type="button" role="tab" id="tab-sign-in" aria-controls="panel-account" aria-selected={tab === "sign-in"} onClick={() => setTab("sign-in")}>
            Sign in
          </button>
          <button type="button" role="tab" id="tab-create" aria-controls="panel-account" aria-selected={tab === "create"} onClick={() => setTab("create")}>
            Create account
          </button>
        </div>
        <div id="panel-account" role="tabpanel" aria-labelledby={tab === "create" ? "tab-create" : "tab-sign-in"}>
          <EmailForm key={tab} tab={tab} onDone={done} />
        </div>
        {config.data?.auth.github && (
          <>
            <div className="divider">or</div>
            <GitHubButton next={next} />
          </>
        )}
      </section>
    </main>
  );
}

function EmailForm({ tab, onDone }: { tab: Tab; onDone: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [invalid, setInvalid] = useState<Record<string, string>>({});
  const formRef = useRef<HTMLFormElement>(null);
  const creating = tab === "create";

  const validate = (form: HTMLFormElement) => {
    const problems: Record<string, string> = {};
    const data = new FormData(form);
    const email = String(data.get("email") ?? "").trim();
    const password = String(data.get("password") ?? "");
    if (creating && !String(data.get("name") ?? "").trim()) problems.name = "Add the name you'd like to see in Kortex.";
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) problems.email = "That email looks incomplete. Write it as name@example.com.";
    if (password.length < 8) problems.password = "Use at least 8 characters.";
    return problems;
  };

  const onSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = e.currentTarget;
    const problems = validate(form);
    setInvalid(problems);
    setError(null);
    const first = Object.keys(problems)[0];
    if (first) {
      form.querySelector<HTMLInputElement>(`[name="${first}"]`)?.focus();
      return;
    }
    const data = new FormData(form);
    const email = String(data.get("email")).trim();
    const password = String(data.get("password"));
    setBusy(true);
    const { error: authError } = creating
      ? await authClient.signUp.email({ email, password, name: String(data.get("name")).trim() })
      : await authClient.signIn.email({ email, password });
    if (authError) {
      setBusy(false);
      setError(
        authError.status === 401
          ? "That email and password don't match an account."
          : (authError.message ?? "That didn't work. Try again in a moment."),
      );
      return;
    }
    onDone();
  };

  const field = (name: string, label: string, props: React.InputHTMLAttributes<HTMLInputElement>, help?: string) => (
    <div className="field">
      <label htmlFor={`f-${name}`}>{label}</label>
      <input
        id={`f-${name}`}
        name={name}
        className="input"
        aria-invalid={invalid[name] ? true : undefined}
        aria-describedby={`f-${name}-help`}
        onBlur={() => {
          if (!invalid[name] || !formRef.current) return;
          const problems = validate(formRef.current);
          setInvalid((cur) => ({ ...cur, [name]: problems[name] ?? "" }));
        }}
        {...props}
      />
      <p id={`f-${name}-help`} className={`field__help${invalid[name] ? " field__help--error" : ""}`}>
        {invalid[name] || help || ""}
      </p>
    </div>
  );

  return (
    <form ref={formRef} onSubmit={onSubmit} noValidate>
      {creating && field("name", "Name", { type: "text", autoComplete: "name", required: true })}
      {field("email", "Email", { type: "email", autoComplete: "email", inputMode: "email", required: true })}
      {field(
        "password",
        "Password",
        { type: "password", autoComplete: creating ? "new-password" : "current-password", required: true, minLength: 8 },
        creating ? "At least 8 characters." : undefined,
      )}
      <button type="submit" className="btn btn--block" disabled={busy} aria-busy={busy}>
        {busy && <Spinner />}
        {creating ? "Create account" : "Sign in"}
      </button>
      <p className="field__help field__help--error" role="alert">
        {error ?? ""}
      </p>
    </form>
  );
}

function GitHubButton({ next }: { next: string }) {
  const [busy, setBusy] = useState(false);
  return (
    <button
      type="button"
      className="btn btn--block"
      disabled={busy}
      aria-busy={busy}
      onClick={async () => {
        setBusy(true);
        const { error } = await authClient.signIn.social({ provider: "github", callbackURL: next });
        if (error) setBusy(false);
      }}
    >
      {busy && <Spinner />}
      Sign in with GitHub
    </button>
  );
}
