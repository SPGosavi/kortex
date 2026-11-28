import type { PrismaClient } from "@prisma/client";
import type { Job, Queue } from "bullmq";
import type { Logger } from "pino";

import { profileJobId, type Queues, type createQueueEvents } from "../queues/queues.js";
import {
  applyProfileResult,
  applyTrainResult,
  enqueueProfile,
  enqueueTrain,
  failDataSource,
  failRun,
  markRunStarted,
} from "./pipeline.js";

interface Deps {
  db: PrismaClient;
  queues: Queues;
  logger: Logger;
}

function returnValue(job: Job): unknown {
  const rv: unknown = job.returnvalue;
  return typeof rv === "string" ? JSON.parse(rv) : rv;
}

async function finalState(queue: Queue, jobId: string) {
  const job = await queue.getJob(jobId);
  return job ? { job, state: await job.getState() } : undefined;
}

/**
 * Persist worker results as they happen. Events can be missed (BFF restart),
 * so `reconcile` below is the safety net, not an alternative.
 */
export function wireQueueEvents(
  { db, queues, logger }: Deps,
  events: ReturnType<typeof createQueueEvents>,
) {
  const safely = (what: string, fn: () => Promise<void>) =>
    fn().catch((err) => logger.error({ err }, `queue event handler failed: ${what}`));

  events.profile.on("completed", ({ jobId }) =>
    safely("profile.completed", async () => {
      const job = await queues.profile.getJob(jobId);
      if (job) await applyProfileResult(db, job.data.data_source_id, returnValue(job));
    }),
  );
  events.profile.on("failed", ({ jobId, failedReason }) =>
    safely("profile.failed", async () => {
      const found = await finalState(queues.profile, jobId);
      if (found?.state === "failed") {
        await failDataSource(db, found.job.data.data_source_id, failedReason);
      }
    }),
  );

  events.train.on("active", ({ jobId }) => safely("train.active", () => markRunStarted(db, jobId)));
  events.train.on("completed", ({ jobId }) =>
    safely("train.completed", async () => {
      const job = await queues.train.getJob(jobId);
      if (job) await applyTrainResult(db, jobId, returnValue(job));
    }),
  );
  events.train.on("failed", ({ jobId, failedReason }) =>
    safely("train.failed", async () => {
      // `failed` also fires for attempts that will be retried; only a job in the
      // failed set is really finished.
      const found = await finalState(queues.train, jobId);
      if (found?.state === "failed") await failRun(db, jobId, failedReason);
    }),
  );
}

/**
 * Bring Postgres and the queues back in agreement:
 * - enqueue rows that were committed but never enqueued (Redis was down),
 * - apply results whose `completed`/`failed` event was missed.
 * Safe to run any time: jobIds dedupe and every write is conditional.
 */
export async function reconcile({ db, queues, logger }: Deps, staleAfterMs: number) {
  const cutoff = new Date(Date.now() - staleAfterMs);

  const profiling = await db.dataSource.findMany({
    where: { status: "PROFILING", updatedAt: { lt: cutoff } },
    take: 100,
  });
  for (const ds of profiling) {
    const found = await finalState(queues.profile, profileJobId(ds.id));
    if (!found) {
      logger.warn({ dataSourceId: ds.id }, "reconcile: re-enqueueing profile job");
      await enqueueProfile(queues, ds);
    } else if (found.state === "completed") {
      await applyProfileResult(db, ds.id, returnValue(found.job));
    } else if (found.state === "failed") {
      await failDataSource(db, ds.id, found.job.failedReason ?? "profile failed");
    }
  }

  const runs = await db.trainingRun.findMany({
    where: { status: { in: ["QUEUED", "RUNNING"] }, updatedAt: { lt: cutoff } },
    include: { dataset: { include: { dataSource: true } } },
    take: 100,
  });
  for (const run of runs) {
    const found = await finalState(queues.train, run.id);
    if (!found) {
      if (run.status === "QUEUED") {
        logger.warn({ runId: run.id }, "reconcile: re-enqueueing train job");
        await enqueueTrain(queues, run, run.dataset, run.dataset.dataSource);
      } else {
        await failRun(db, run.id, "Training job was lost (worker or Redis data gone).");
      }
    } else if (found.state === "completed") {
      await applyTrainResult(db, run.id, returnValue(found.job));
    } else if (found.state === "failed") {
      await failRun(db, run.id, found.job.failedReason ?? "training failed");
    } else if (found.state === "active" && run.status === "QUEUED") {
      await markRunStarted(db, run.id);
    }
  }
}

export function startReconciler(deps: Deps, intervalMs: number) {
  let running = false;
  const tick = async () => {
    if (running) return;
    running = true;
    try {
      await reconcile(deps, intervalMs);
    } catch (err) {
      deps.logger.error({ err }, "reconcile failed");
    } finally {
      running = false;
    }
  };
  const timer = setInterval(tick, intervalMs);
  timer.unref();
  void tick();
  return () => clearInterval(timer);
}
