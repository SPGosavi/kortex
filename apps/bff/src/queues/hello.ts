/**
 * Cross-language BullMQ hello-world (Plan §6, step 9).
 *
 * Enqueues one job on `kortex-hello` for the Python worker
 * (`apps/ml/workers/hello_worker.py`), then prints the progress it streams back
 * through Redis Streams.
 *
 *   pnpm --filter @kortex/bff hello --models 5 --delay 1
 *   pnpm --filter @kortex/bff hello --cancel-after 2
 */
import { Queue } from "bullmq";
import { Redis } from "ioredis";
import { parseArgs } from "node:util";

import { cancelKey, readRunEvents } from "./progress.js";

export const HELLO_QUEUE = "kortex-hello";

/** Must match `HelloJob` in `apps/ml/workers/hello_worker.py`. */
export interface HelloJob {
  run_id: string;
  models: number;
  model_delay_sec: number;
}

async function main() {
  const { values } = parseArgs({
    // pnpm forwards a literal "--" separator; drop it.
    args: process.argv.slice(2).filter((a) => a !== "--"),
    options: {
      models: { type: "string", default: "5" },
      delay: { type: "string", default: "1" },
      "cancel-after": { type: "string" },
    },
  });
  const redisUrl = process.env.REDIS_URL ?? "redis://localhost:6379";
  const cancelAfter = values["cancel-after"] ? Number(values["cancel-after"]) : undefined;

  // Producer connection fails fast; the reader gets its own blocking connection.
  const connection = new Redis(redisUrl, { maxRetriesPerRequest: 1 });
  const reader = new Redis(redisUrl, { maxRetriesPerRequest: null });
  const queue = new Queue<HelloJob>(HELLO_QUEUE, { connection });

  const runId = `hello-${Date.now()}`;
  const payload: HelloJob = {
    run_id: runId,
    models: Number(values.models),
    model_delay_sec: Number(values.delay),
  };

  try {
    await queue.add("hello", payload, {
      jobId: runId,
      attempts: 2,
      backoff: { type: "exponential", delay: 1000 },
      removeOnComplete: 100,
      removeOnFail: false,
    });
    console.log(`[hello] enqueued ${runId} on '${HELLO_QUEUE}'`);

    let modelsDone = 0;
    for await (const event of readRunEvents(reader, runId)) {
      console.log(`[hello] ${event.id}  ${event.type}`, event.name ?? "", event.primary_score ?? "");
      if (event.type === "run.model_complete" && ++modelsDone === cancelAfter) {
        await connection.set(cancelKey(runId), "1", "EX", 3600);
        console.log("[hello] cancel requested");
      }
    }
  } finally {
    await queue.close();
    connection.disconnect();
    reader.disconnect();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
