import type { PrismaClient } from "@prisma/client";
import type { RequestHandler } from "express";
import { Redis } from "ioredis";
import type { Logger } from "pino";

import { requireUser } from "../auth/index.js";
import { isStreamId, isTerminalEvent, readRunEvents, streamKey } from "../queues/progress.js";
import { runDto } from "./dto.js";
import { HttpError } from "./errors.js";
import { ownedRun } from "./ownership.js";

const TERMINAL_STATUS = new Set(["DONE", "FAILED", "CANCELLED"]);
const HEARTBEAT_MS = 15_000;

/**
 * `GET /runs/:id/events` — live training progress over SSE.
 *
 * Each SSE `id:` is the Redis Stream entry ID, so a reconnecting EventSource
 * (which sends `Last-Event-ID`) resumes exactly where it left off. When the run
 * is finished and nothing newer is left to replay, the server sends one
 * `run.snapshot` event (the run from Postgres) and closes; clients should
 * `close()` their EventSource on `run.completed` / `run.failed` /
 * `run.cancelled` / `run.snapshot`.
 */
export function runEventsHandler(deps: {
  db: PrismaClient;
  redisUrl: string;
  logger: Logger;
}): RequestHandler {
  const { db, redisUrl, logger } = deps;

  return async (req, res) => {
    const user = requireUser(req);
    const run = await ownedRun(db, user.id, String(req.params.id));
    const lastEventId =
      req.header("last-event-id") ??
      (typeof req.query.lastEventId === "string" ? req.query.lastEventId : "0");
    if (!isStreamId(lastEventId)) throw new HttpError(400, "Invalid Last-Event-ID");

    const reader = new Redis(redisUrl, { maxRetriesPerRequest: null });
    reader.on("error", () => {}); // failures surface as rejected XREADs below
    let closed = false;
    req.on("close", () => {
      closed = true;
      reader.disconnect();
    });

    res.writeHead(200, {
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache, no-transform",
      Connection: "keep-alive",
      "X-Accel-Buffering": "no",
    });
    res.flushHeaders();
    res.write("retry: 3000\n\n");
    const heartbeat = setInterval(() => res.write(": ping\n\n"), HEARTBEAT_MS);

    const send = (event: string, data: unknown, id?: string) => {
      res.write(`${id ? `id: ${id}\n` : ""}event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    };
    const sendSnapshot = async () => {
      const latest = await db.trainingRun.findUniqueOrThrow({
        where: { id: run.id },
        include: { candidates: { orderBy: { rank: "asc" } } },
      });
      send("run.snapshot", runDto(latest));
    };
    const nothingNewer = async () => {
      const next = await reader.xrange(streamKey(run.id), `(${lastEventId}`, "+", "COUNT", 1);
      return next.length === 0;
    };

    try {
      if (TERMINAL_STATUS.has(run.status)) {
        // Finished: replay whatever is left in the stream, or (stream fully consumed
        // or expired after 24h) send the final state once.
        const replayable =
          lastEventId === "0"
            ? (await reader.xlen(streamKey(run.id))) > 0
            : !(await nothingNewer());
        if (!replayable) {
          await sendSnapshot();
          return;
        }
      }

      const shouldStop = async () => {
        if (closed) return true;
        const current = await db.trainingRun.findUnique({
          where: { id: run.id },
          select: { status: true },
        });
        return !current || TERMINAL_STATUS.has(current.status);
      };

      let sawTerminal = false;
      for await (const event of readRunEvents(reader, run.id, { lastEventId, shouldStop })) {
        send(event.type, event, event.id);
        sawTerminal = isTerminalEvent(event.type);
      }
      // Finished without a terminal stream event (e.g. the worker was killed and the
      // reconciler failed the run): tell the client the final state.
      if (!sawTerminal && !closed) await sendSnapshot();
    } catch (err) {
      if (!closed) logger.warn({ err, runId: run.id }, "SSE stream error");
    } finally {
      clearInterval(heartbeat);
      reader.disconnect();
      res.end();
    }
  };
}
