import type { Redis } from "ioredis";

/** Mirrors `apps/ml/workers/progress.py` (ADR-004). */
export const streamKey = (runId: string) => `kortex:run:${runId}:events`;
export const cancelKey = (runId: string) => `kortex:run:${runId}:cancel`;

export interface RunEvent {
  /** Redis Stream entry ID — also the SSE `id:` / `Last-Event-ID`. */
  id: string;
  type: string;
  [field: string]: unknown;
}

const TERMINAL = new Set(["run.completed", "run.failed", "run.cancelled"]);

export const isTerminalEvent = (type: string) => TERMINAL.has(type);

/** Valid SSE resume cursor: "0" or a Redis Stream entry ID. */
export const isStreamId = (id: string) => id === "0" || /^\d+-\d+$/.test(id);

/**
 * Yields a run's progress events, starting after `lastEventId` ("0" = from the
 * beginning), until a terminal event arrives or `shouldStop` (checked whenever a
 * `BLOCK` times out with nothing new) returns true. Needs a dedicated
 * connection because `XREAD BLOCK` holds it.
 */
export async function* readRunEvents(
  redis: Redis,
  runId: string,
  {
    lastEventId = "0",
    blockMs = 5000,
    shouldStop,
  }: { lastEventId?: string; blockMs?: number; shouldStop?: () => Promise<boolean> } = {},
): AsyncGenerator<RunEvent> {
  let cursor = lastEventId;
  for (;;) {
    const res = await redis.xread("BLOCK", blockMs, "STREAMS", streamKey(runId), cursor);
    if (!res) {
      if (shouldStop && (await shouldStop())) return;
      continue;
    }
    for (const [, entries] of res) {
      for (const [id, fields] of entries) {
        cursor = id;
        const dataIdx = fields.indexOf("data");
        if (dataIdx === -1) continue;
        const event = { id, ...JSON.parse(fields[dataIdx + 1]) } as RunEvent;
        yield event;
        if (TERMINAL.has(event.type)) return;
      }
    }
  }
}
