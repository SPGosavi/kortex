import { createBullBoard } from "@bull-board/api";
import { BullMQAdapter } from "@bull-board/api/bullMQAdapter";
import { ExpressAdapter } from "@bull-board/express";
import { ContractError } from "@kortex/contracts";
import { toNodeHandler } from "better-auth/node";
import express, { type ErrorRequestHandler } from "express";
import { pinoHttp } from "pino-http";
import { z, ZodError } from "zod";

import {
  AUTH_BASE_PATH,
  requireAdmin,
  requireUser,
  sameOriginWrites,
  sessionAuth,
  type Auth,
} from "../auth/index.js";
import { HttpError } from "./errors.js";
import { apiRouter, type RouteDeps } from "./routes.js";

export interface AppDeps extends RouteDeps {
  auth: Auth;
  githubEnabled: boolean;
  devAuth: boolean;
  adminEmails: string[];
  allowedOrigins: string[];
}

/**
 * Everything lives under /api: in production Caddy serves the web app on `/` and
 * proxies `/api/*` here, so the browser sees one origin (ADR-005).
 */
export function createApp(deps: AppDeps): express.Express {
  const app = express();
  app.disable("x-powered-by");
  // Caddy in front (same host or Docker network): trust X-Forwarded-* from private addresses only.
  app.set("trust proxy", "loopback, uniquelocal");
  app.use(
    pinoHttp({
      logger: deps.logger,
      autoLogging: { ignore: (req) => req.url === "/api/health" || req.url === "/api/ping" },
    }),
  );

  // Lightweight liveness ping (does not query Neon/Postgres so keep-alive checks don't burn CU-hours).
  app.get("/api/ping", (_req, res) => {
    res.json({ status: "ok", service: "kortex-bff" });
  });

  app.get("/api/health", async (_req, res) => {
    await Promise.all([deps.db.$queryRaw`SELECT 1`, deps.redis.ping()]);
    res.json({ status: "ok", service: "kortex-bff" });
  });

  // Better Auth reads the raw body itself, so it goes before express.json().
  app.all(`${AUTH_BASE_PATH}/*splat`, toNodeHandler(deps.auth));

  app.use(express.json({ limit: "1mb" }));
  app.use(sameOriginWrites(deps.allowedOrigins));
  app.use(sessionAuth(deps.auth, deps.db, deps.devAuth));

  app.get("/api/me", (req, res) => {
    res.json(requireUser(req));
  });

  // Public: what the sign-in screen can offer.
  app.get("/api/config", (_req, res) => {
    res.json({ auth: { emailPassword: true, guest: true, github: deps.githubEnabled } });
  });

  const board = new ExpressAdapter();
  board.setBasePath("/api/admin/queues");
  createBullBoard({
    queues: [new BullMQAdapter(deps.queues.profile), new BullMQAdapter(deps.queues.train)],
    serverAdapter: board,
  });
  app.use("/api/admin/queues", requireAdmin(deps.adminEmails), board.getRouter());

  app.use("/api", apiRouter(deps));

  app.use((_req, _res, next) => next(new HttpError(404, "Not found")));
  app.use(errorHandler);
  return app;
}

const errorHandler: ErrorRequestHandler = (err, req, res, _next) => {
  if (res.headersSent) return;
  if (err instanceof HttpError) {
    res.status(err.status).json({ error: err.message, details: err.details });
  } else if (err instanceof ZodError) {
    res.status(400).json({ error: "Invalid request", details: z.flattenError(err) });
  } else if (err instanceof SyntaxError && "body" in err) {
    res.status(400).json({ error: "Malformed JSON body" });
  } else {
    if (err instanceof ContractError) req.log.error({ err }, "contract violation");
    else req.log.error({ err }, "unhandled error");
    res.status(500).json({ error: "Internal server error" });
  }
};
