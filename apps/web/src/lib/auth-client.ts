import { anonymousClient } from "better-auth/client/plugins";
import { createAuthClient } from "better-auth/react";

// Same origin (ADR-005): no baseURL needed, cookies are first-party.
export const authClient = createAuthClient({ plugins: [anonymousClient()] });

/** Only same-site relative paths, so `?next=` can't send anyone elsewhere. */
export function safeNext(next: string | null | undefined, fallback = "/projects"): string {
  return next && next.startsWith("/") && !next.startsWith("//") ? next : fallback;
}
