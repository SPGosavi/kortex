import { createBullBoard } from "@bull-board/api";
import { BullMQAdapter } from "@bull-board/api/bullMQAdapter";
import { ExpressAdapter } from "@bull-board/express";
import { ContractError } from "@kortex/contracts";
import express, { type ErrorRequestHandler } from "express";
import { pinoHttp } from "pino-http";
import { ZodError } from "zod";

import { devAuth, requireAdmin } from "../auth.js";
import { HttpError } from "./errors.js";
import { apiRouter, type RouteDeps } from "./routes.js";

export interface AppDeps extends RouteDeps {
  devUserEmail: string;
  adminEmails: string[];
}

export function createApp(deps: AppDeps): express.Express {
  const app = express();
  app.disable("x-powered-by");
  app.use(pinoHttp({ logger: deps.logger, autoLogging: { ignore: (req) => req.url === "/health" } }));

  app.get("/health", async (_req, res) => {
    await Promise.all([deps.db.$queryRaw`SELECT 1`, deps.redis.ping()]);
    res.json({ status: "ok", service: "kortex-bff" });
  });

  app.use(express.json({ limit: "1mb" }));
  app.use(devAuth(deps.db, deps.devUserEmail));

  const board = new ExpressAdapter();
  board.setBasePath("/admin/queues");
  createBullBoard({
    queues: [new BullMQAdapter(deps.queues.profile), new BullMQAdapter(deps.queues.train)],
    serverAdapter: board,
  });
  app.use("/admin/queues", requireAdmin(deps.adminEmails), board.getRouter());

  app.use(apiRouter(deps));

  app.use((_req, _res, next) => next(new HttpError(404, "Not found")));
  app.use(errorHandler);
  return app;
}

const errorHandler: ErrorRequestHandler = (err, req, res, _next) => {
  if (res.headersSent) return;
  if (err instanceof HttpError) {
    res.status(err.status).json({ error: err.message, details: err.details });
  } else if (err instanceof ZodError) {
    res.status(400).json({ error: "Invalid request", details: err.flatten() });
  } else if (err instanceof SyntaxError && "body" in err) {
    res.status(400).json({ error: "Malformed JSON body" });
  } else {
    if (err instanceof ContractError) req.log.error({ err }, "contract violation");
    else req.log.error({ err }, "unhandled error");
    res.status(500).json({ error: "Internal server error" });
  }
};
