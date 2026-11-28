import type { PrismaClient } from "@prisma/client";
import { fromNodeHeaders } from "better-auth/node";
import type { RequestHandler } from "express";
import { z } from "zod";

import { HttpError } from "../http/errors.js";
import type { Auth } from "./betterAuth.js";

export { AUTH_BASE_PATH, createAuth, type Auth } from "./betterAuth.js";

export interface AuthUser {
  id: string;
  email: string;
  isAnonymous: boolean;
}

declare global {
  // eslint-disable-next-line @typescript-eslint/no-namespace
  namespace Express {
    interface Request {
      user?: AuthUser;
    }
  }
}

const Email = z.string().email().max(254);

/**
 * Attaches `req.user` from the Better Auth session cookie. Doesn't reject:
 * routes call `requireUser` so public endpoints stay public.
 *
 * With `devAuth`, an `x-dev-user: <email>` header also authenticates (creating
 * the user if needed). For curl/testing only; `loadConfig` refuses it in production.
 */
export function sessionAuth(auth: Auth, db: PrismaClient, devAuth: boolean): RequestHandler {
  return async (req, _res, next) => {
    const devEmail = devAuth ? req.header("x-dev-user") : undefined;
    if (devEmail) {
      const parsed = Email.safeParse(devEmail.toLowerCase());
      if (!parsed.success) throw new HttpError(401, "Invalid x-dev-user header");
      const user = await db.user.upsert({
        where: { email: parsed.data },
        create: { email: parsed.data, name: parsed.data.split("@")[0] },
        update: {},
      });
      req.user = { id: user.id, email: user.email, isAnonymous: false };
      return next();
    }

    const session = await auth.api.getSession({ headers: fromNodeHeaders(req.headers) });
    if (session) {
      req.user = {
        id: session.user.id,
        email: session.user.email,
        isAnonymous: Boolean((session.user as { isAnonymous?: boolean | null }).isAnonymous),
      };
    }
    next();
  };
}

export function requireUser(req: Express.Request): AuthUser {
  if (!req.user) throw new HttpError(401, "Sign in required");
  return req.user;
}

export function requireAdmin(adminEmails: string[]): RequestHandler {
  return (req, _res, next) => {
    const user = requireUser(req);
    if (!adminEmails.includes(user.email.toLowerCase())) throw new HttpError(403, "Admins only");
    next();
  };
}

const SAFE_METHODS = new Set(["GET", "HEAD", "OPTIONS"]);

/**
 * CSRF defense in depth for cookie-authenticated writes. Session cookies are
 * SameSite=Lax already; this also rejects state-changing requests whose Origin
 * (sent by every modern browser on POST/PUT/DELETE) isn't ours. Requests without
 * an Origin (curl, server-to-server) carry no browser cookies to abuse.
 */
export function sameOriginWrites(allowedOrigins: string[]): RequestHandler {
  const allowed = new Set(allowedOrigins);
  return (req, _res, next) => {
    const origin = req.header("origin");
    if (!SAFE_METHODS.has(req.method) && origin && !allowed.has(origin)) {
      throw new HttpError(403, "Cross-origin request rejected");
    }
    next();
  };
}
