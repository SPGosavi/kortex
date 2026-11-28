import type { PrismaClient } from "@prisma/client";
import type { RequestHandler } from "express";
import { z } from "zod";

import { HttpError } from "./http/errors.js";

export interface AuthUser {
  id: string;
  email: string;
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
 * Development-only auth: the caller is `x-dev-user` (an email) or the default
 * dev user. Replaced by the real provider once it's chosen (Plan Appendix B).
 * `loadConfig` refuses to start with this in production.
 */
export function devAuth(db: PrismaClient, defaultEmail: string): RequestHandler {
  const cache = new Map<string, AuthUser>();
  return async (req, _res, next) => {
    const parsed = Email.safeParse((req.header("x-dev-user") ?? defaultEmail).toLowerCase());
    if (!parsed.success) throw new HttpError(401, "Invalid x-dev-user header");
    const email = parsed.data;
    let user = cache.get(email);
    if (!user) {
      user = await db.user.upsert({
        where: { email },
        create: { email },
        update: {},
        select: { id: true, email: true },
      });
      cache.set(email, user);
    }
    req.user = user;
    next();
  };
}

export function requireUser(req: Express.Request): AuthUser {
  if (!req.user) throw new HttpError(401, "Not authenticated");
  return req.user;
}

export function requireAdmin(adminEmails: string[]): RequestHandler {
  return (req, _res, next) => {
    const user = requireUser(req);
    if (!adminEmails.includes(user.email)) throw new HttpError(403, "Admins only");
    next();
  };
}
