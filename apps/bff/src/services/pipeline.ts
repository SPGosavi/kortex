import { parseContract } from "@kortex/contracts";
import type { DataSource, Dataset, Prisma, PrismaClient, TrainingRun } from "@prisma/client";

import { profileJobId, type ProfileJob, type Queues, type TrainJob } from "../queues/queues.js";

type Db = PrismaClient | Prisma.TransactionClient;

const PROBLEM_TYPE_IN = { CLASSIFICATION: "classification", REGRESSION: "regression" } as const;
const PROBLEM_TYPE_OUT = { classification: "CLASSIFICATION", regression: "REGRESSION" } as const;

// ── Enqueue ────────────────────────────────────────────────────────────────

let lastWakeAt = 0;

export function wakeMlService(): void {
  const mlUrl = process.env.ML_SERVICE_URL?.trim();
  if (!mlUrl) return;
  const now = Date.now();
  if (now - lastWakeAt < 20_000) return;
  lastWakeAt = now;
  // Fire-and-forget: wakes sleeping ML web services (e.g. Render free tier) when jobs are queued or polled.
  void fetch(`${mlUrl.replace(/\/+$/, "")}/health`, {
    signal: AbortSignal.timeout(60_000),
  }).catch(() => {});
}

export async function enqueueProfile(queues: Queues, ds: DataSource): Promise<void> {
  if (!ds.storageKey || !ds.filename) throw new Error(`DataSource ${ds.id} has no stored file`);
  const job: ProfileJob = parseContract("ProfileJob", {
    data_source_id: ds.id,
    storage_key: ds.storageKey,
    filename: ds.filename,
    sheet_name: ds.sheetName,
  });
  await queues.profile.add("profile", job, { jobId: profileJobId(ds.id) });
  wakeMlService();
}

export async function enqueueTrain(
  queues: Queues,
  run: TrainingRun,
  dataset: Dataset,
  ds: DataSource,
): Promise<void> {
  if (!ds.storageKey || !ds.filename) throw new Error(`DataSource ${ds.id} has no stored file`);
  const job: TrainJob = parseContract("TrainJob", {
    run_id: run.id,
    storage_key: ds.storageKey,
    filename: ds.filename,
    sheet_name: ds.sheetName,
    target_column: run.targetColumn,
    problem_type: run.problemType ? PROBLEM_TYPE_IN[run.problemType] : null,
    primary_metric: run.primaryMetric,
    recipe: dataset.recipe as Record<string, unknown>,
    cv_folds: run.cvFolds,
    time_budget_sec: run.timeBudgetSec,
  });
  // jobId = runId: BullMQ ignores a duplicate add, so re-enqueueing is safe.
  await queues.train.add("train", job, { jobId: run.id });
  wakeMlService();
}

// ── Results (the BFF is the only writer to Postgres; workers return contracts) ──

export async function applyProfileResult(db: Db, dataSourceId: string, raw: unknown) {
  const result = parseContract("ProfileResult", raw);
  await db.dataSource.updateMany({
    where: { id: dataSourceId, status: "PROFILING" },
    data: {
      status: "READY",
      rowCount: result.row_count,
      columnCount: result.column_count,
      profile: result.profile as unknown as Prisma.InputJsonValue,
      leakageWarnings: result.leakage_warnings as unknown as Prisma.InputJsonValue,
      error: null,
    },
  });
}

export async function failDataSource(db: Db, dataSourceId: string, reason: string) {
  await db.dataSource.updateMany({
    where: { id: dataSourceId, status: "PROFILING" },
    data: { status: "FAILED", error: reason.slice(0, 2000) },
  });
}

export async function markRunStarted(db: Db, runId: string) {
  await db.trainingRun.updateMany({
    where: { id: runId, status: "QUEUED" },
    data: { status: "RUNNING", startedAt: new Date() },
  });
}

export async function failRun(db: Db, runId: string, reason: string) {
  await db.trainingRun.updateMany({
    where: { id: runId, status: { in: ["QUEUED", "RUNNING"] } },
    data: { status: "FAILED", error: reason.slice(0, 2000), finishedAt: new Date() },
  });
}

/** Idempotent: a run that's already finished is left alone. */
export async function applyTrainResult(db: PrismaClient, runId: string, raw: unknown) {
  const result = parseContract("TrainResult", raw);
  await db.$transaction(async (tx) => {
    const run = await tx.trainingRun.findUnique({ where: { id: runId }, select: { status: true } });
    if (!run || (run.status !== "QUEUED" && run.status !== "RUNNING")) return;

    if (result.candidates.length > 0) {
      await tx.modelCandidate.deleteMany({ where: { runId } });
      await tx.modelCandidate.createMany({
        data: result.candidates.map((c, rank) => ({
          runId,
          rank,
          algorithm: c.algorithm,
          status: c.status,
          primaryScore: c.primary_score,
          metrics: c.metrics as Prisma.InputJsonValue,
          cvScores: c.cv_scores,
          trainSeconds: c.train_seconds,
          artifactKey: c.artifact_key,
          error: c.error,
          isRecommended: c.is_recommended,
        })),
      });
    }

    await tx.trainingRun.update({
      where: { id: runId },
      data: {
        status: result.outcome === "cancelled" ? "CANCELLED" : "DONE",
        problemType: result.problem_type ? PROBLEM_TYPE_OUT[result.problem_type] : null,
        primaryMetric: result.primary_metric,
        recommendedModel: result.recommended_model,
        featureNames: result.feature_names,
        classLabels: result.class_labels ?? undefined,
        featureImportance: result.feature_importance as unknown as Prisma.InputJsonValue,
        finishedAt: new Date(),
      },
    });
  });
}
