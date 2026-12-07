"use client";

import { useQuery } from "@tanstack/react-query";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useId, useState, type ReactNode } from "react";

import { KortexMark } from "@/components/KortexMark";
import { api } from "@/lib/api";
import { authClient } from "@/lib/auth-client";
import { useMode, type Mode } from "@/lib/mode";
import type { Me } from "@/lib/types";

export interface Crumb {
  label: string;
  href?: string;
}

export function useMe() {
  return useQuery({ queryKey: ["me"], queryFn: () => api.get<Me>("/me"), staleTime: 60_000 });
}

interface AiUsage {
  aiTokensUsed: number;
  totalCostCents: number;
  interactions: number;
}

export function useAiUsage() {
  return useQuery({
    queryKey: ["ai", "usage"],
    queryFn: () => api.get<AiUsage>("/ai/usage"),
    staleTime: 30_000,
  });
}

export function AppShell({ crumbs = [], children }: { crumbs?: Crumb[]; children: ReactNode }) {
  const me = useMe();
  const usage = useAiUsage();
  return (
    <>
      <header className="topbar">
        <div className="container topbar__inner">
          <Link href="/projects" className="wordmark" aria-label="Kortex, your projects">
            <KortexMark />
            <span>Kortex</span>
          </Link>
          {crumbs.length > 0 && (
            <nav className="crumbs" aria-label="Breadcrumb">
              <ol>
                {crumbs.map((c, i) =>
                  c.href && i < crumbs.length - 1 ? (
                    <li key={i}>
                      <Link href={c.href}>{c.label}</Link>
                    </li>
                  ) : (
                    <li key={i}>
                      <span aria-current="page">{c.label}</span>
                    </li>
                  ),
                )}
              </ol>
            </nav>
          )}
          <div className="topbar__end">
            {usage.data && (
              <span
                className="measured ai-meter"
                title={`${usage.data.interactions} AI call(s), $${(usage.data.totalCostCents / 100).toFixed(4)} estimated`}
              >
                {usage.data.aiTokensUsed.toLocaleString("en-US")} tok · ${(usage.data.totalCostCents / 100).toFixed(3)}
              </span>
            )}
            <ModeSwitch />
            <Account me={me.data} />
          </div>
        </div>
      </header>
      {me.data?.isAnonymous && (
        <div className="guest-band" role="note">
          <div className="container guest-band__inner">
            <span>You&rsquo;re trying Kortex as a guest. Guest projects are kept for this browser only.</span>
            <Link href="/sign-in?tab=create&upgrade=1">Create an account to keep them</Link>
          </div>
        </div>
      )}
      <main className="container main">{children}</main>
    </>
  );
}

function ModeSwitch() {
  const { mode, setMode } = useMode();
  const name = useId();
  const options: { value: Mode; label: string; hint: string }[] = [
    { value: "simple", label: "Simple", hint: "Plain words and the essentials" },
    { value: "learn", label: "Learn", hint: "Every measurement, and how it was made" },
  ];
  return (
    <div className="switch" role="radiogroup" aria-label="Detail level">
      {options.map((o) => (
        <label key={o.value} title={o.hint}>
          <input
            type="radio"
            name={name}
            value={o.value}
            checked={mode === o.value}
            onChange={() => setMode(o.value)}
          />
          {o.label}
        </label>
      ))}
    </div>
  );
}

function Account({ me }: { me?: Me }) {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const signOut = async () => {
    setBusy(true);
    await authClient.signOut().catch(() => {});
    router.replace("/sign-in");
    router.refresh();
  };
  return (
    <div className="account">
      {me && <span className="account__who">{me.isAnonymous ? "Guest" : me.email}</span>}
      <button type="button" className="btn btn--quiet" onClick={signOut} disabled={busy} aria-busy={busy}>
        Sign out
      </button>
    </div>
  );
}
