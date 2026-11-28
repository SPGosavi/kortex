import { prismaAdapter } from "@better-auth/prisma-adapter";
import type { PrismaClient } from "@prisma/client";
import { betterAuth } from "better-auth";
import { anonymous } from "better-auth/plugins";

export interface AuthOptions {
  /** Public origin of the site, e.g. https://kortex.duckdns.org (web + API share it). */
  baseURL: string;
  secret: string;
  /** Extra origins allowed to call auth endpoints (dev servers). */
  trustedOrigins?: string[];
  github?: { clientId: string; clientSecret: string };
}

export const AUTH_BASE_PATH = "/api/auth";

/**
 * Better Auth, mounted inside the BFF (ADR-005). Web and API are served from one
 * origin, so sessions are plain first-party cookies: no tokens, no CORS.
 */
export function createAuth(db: PrismaClient, opts: AuthOptions) {
  return betterAuth({
    appName: "Kortex",
    baseURL: opts.baseURL,
    basePath: AUTH_BASE_PATH,
    secret: opts.secret,
    trustedOrigins: opts.trustedOrigins,
    database: prismaAdapter(db, { provider: "postgresql" }),
    emailAndPassword: { enabled: true, minPasswordLength: 8, maxPasswordLength: 128 },
    socialProviders: opts.github ? { github: opts.github } : {},
    session: {
      expiresIn: 60 * 60 * 24 * 7,
      updateAge: 60 * 60 * 24,
      // Signed cookie cache: most requests skip the session lookup in Postgres.
      cookieCache: { enabled: true, maxAge: 5 * 60 },
    },
    rateLimit: { enabled: true, window: 60, max: 100 },
    advanced: {
      // Caddy sets X-Forwarded-For (overwriting client-supplied values). Safe because
      // the BFF is only reachable through Caddy, never directly from the internet.
      ipAddress: { ipAddressHeaders: ["x-forwarded-for"] },
    },
    plugins: [
      // "Try it as a guest": a real account without an email. If the guest later
      // signs up, their projects move to the new account.
      anonymous({
        emailDomainName: "guest.kortex.invalid",
        onLinkAccount: async ({ anonymousUser, newUser }) => {
          await db.project.updateMany({
            where: { userId: anonymousUser.user.id },
            data: { userId: newUser.user.id },
          });
        },
      }),
    ],
  });
}

export type Auth = ReturnType<typeof createAuth>;
