import { randomBytes, randomUUID } from "node:crypto";
import { Readable } from "node:stream";

import type { Prisma, PrismaClient } from "@prisma/client";
import { Router } from "express";
import type { Redis } from "ioredis";
import type { Logger } from "pino";
import { z } from "zod";

import { requireUser } from "../auth/index.js";
import { createMlClient } from "../ml.js";
import { cancelKey } from "../queues/progress.js";
import type { Queues } from "../queues/queues.js";
import { enqueueProfile, enqueueTrain, wakeMlService } from "../services/pipeline.js";
import { findSample, listSamples, openSample } from "../samples.js";
import { datasetKey, type ObjectStore } from "../storage.js";
import { aiRouter } from "./aiRoutes.js";
import { DEMO_SHARED_RUN } from "./demoSnapshot.js";
import { candidateDto, dataSourceDto, dataSourceSummaryDto, projectDto, runDto } from "./dto.js";
import { HttpError, notFound } from "./errors.js";
import { ownedDataSource, ownedProject, ownedRun } from "./ownership.js";
import { runEventsHandler } from "./sse.js";
import { storeUpload } from "./upload.js";

export interface RouteDeps {
  db: PrismaClient;
  queues: Queues;
  store: ObjectStore;
  redis: Redis;
  redisUrl: string;
  logger: Logger;
  maxUploadBytes: number;
  samplesDir: string;
}

const CreateProject = z.object({ name: z.string().trim().min(1).max(120) });
const AddSample = z.object({ sample: z.string().min(1).max(64) });

const CreateRun = z.object({
  targetColumn: z.string().min(1),
  problemType: z.enum(["CLASSIFICATION", "REGRESSION"]).optional(),
  primaryMetric: z.string().min(1).max(32).optional(),
  recipe: z
    .looseObject({ steps: z.array(z.record(z.string(), z.unknown())).max(100) })
    .default({ steps: [] }),
  cvFolds: z.number().int().min(2).max(10).default(5),
  timeBudgetSec: z.number().int().min(1).max(3600).default(60),
});

const PredictBody = z.object({
  candidateId: z.string().min(1).optional(),
  rows: z.array(z.record(z.string(), z.unknown())).min(1).max(500),
});

const ExportBody = z.object({
  candidateId: z.string().min(1).optional(),
});

const PreviewBody = z.object({
  recipe: z
    .looseObject({ steps: z.array(z.record(z.string(), z.unknown())).max(100) })
    .optional(),
  limit: z.number().int().min(1).max(100).default(25),
});

const ExploreBody = z.object({
  targetColumn: z.string().min(1).optional(),
  recipe: z
    .looseObject({ steps: z.array(z.record(z.string(), z.unknown())).max(100) })
    .optional(),
});

const AutoFeaturesBody = z.object({
  targetColumn: z.string().min(1),
  problemType: z.enum(["CLASSIFICATION", "REGRESSION"]).optional(),
  primaryMetric: z.string().min(1).max(32).optional(),
  recipe: z
    .looseObject({ steps: z.array(z.record(z.string(), z.unknown())).max(100) })
    .optional(),
  cvFolds: z.number().int().min(2).max(5).default(3),
  maxFeatures: z.number().int().min(1).max(3).default(3),
});

const ImportUrlBody = z.object({
  url: z.url().max(2000),
  tableIndex: z.number().int().min(0).max(20).default(0),
});

export function apiRouter(deps: RouteDeps): Router {
  const { db, queues, store, redis, logger } = deps;
  const r = Router();

  // ── Projects ──────────────────────────────────────────────────────────────
  r.get("/projects", async (req, res) => {
    const user = requireUser(req);
    const projects = await db.project.findMany({
      where: { userId: user.id },
      orderBy: { createdAt: "desc" },
      include: { _count: { select: { dataSources: true, runs: true } } },
    });
    res.json(projects.map(projectDto));
  });

  r.get("/projects/:id", async (req, res) => {
    const user = requireUser(req);
    res.json(projectDto(await ownedProject(db, user.id, req.params.id)));
  });

  r.post("/projects", async (req, res) => {
    const user = requireUser(req);
    const { name } = CreateProject.parse(req.body);
    const project = await db.project.create({ data: { userId: user.id, name } });
    res.status(201).json(projectDto(project));
  });

  r.get("/projects/:id/data-sources", async (req, res) => {
    const user = requireUser(req);
    const project = await ownedProject(db, user.id, req.params.id);
    const sources = await db.dataSource.findMany({
      where: { projectId: project.id },
      orderBy: { createdAt: "desc" },
    });
    if (sources.some((s) => s.status === "PROFILING")) wakeMlService();
    res.json(sources.map(dataSourceSummaryDto));
  });

  r.get("/projects/:id/runs", async (req, res) => {
    const user = requireUser(req);
    const project = await ownedProject(db, user.id, req.params.id);
    const runs = await db.trainingRun.findMany({
      where: { projectId: project.id },
      orderBy: { createdAt: "desc" },
      include: { candidates: { orderBy: { rank: "asc" } } },
    });
    if (runs.some((run) => run.status === "QUEUED")) wakeMlService();
    res.json(runs.map(runDto));
  });

  // ── Upload → storage → DataSource → profile job ───────────────────────────
  const registerDataSource = async (
    projectId: string,
    id: string,
    file: { key: string; filename: string; sizeBytes: number; sheetName?: string | null },
  ) => {
    const ds = await db.dataSource.create({
      data: {
        id,
        projectId,
        kind: /\.xlsx?$/i.test(file.filename) ? "EXCEL" : "CSV",
        status: "PROFILING",
        filename: file.filename,
        sheetName: file.sheetName || null,
        storageKey: file.key,
        sizeBytes: BigInt(file.sizeBytes),
      },
    });
    try {
      await enqueueProfile(queues, ds);
    } catch (err) {
      // Row is committed; the reconciler enqueues it once Redis is back.
      logger.error({ err, dataSourceId: ds.id }, "enqueue profile failed");
    }
    return ds;
  };

  r.post("/projects/:id/data-sources", async (req, res) => {
    const user = requireUser(req);
    const project = await ownedProject(db, user.id, req.params.id);
    const id = randomUUID();
    const upload = await storeUpload(req, store, id, deps.maxUploadBytes);
    const ds = await registerDataSource(project.id, id, {
      ...upload,
      sheetName: upload.fields.sheetName,
    });
    res.status(202).json(dataSourceDto(ds));
  });

  // ── Sample datasets (one click, no file needed) ───────────────────────────
  r.get("/samples", async (req, res) => {
    requireUser(req);
    res.json(await listSamples(deps.samplesDir));
  });

  r.post("/projects/:id/samples", async (req, res) => {
    const user = requireUser(req);
    const project = await ownedProject(db, user.id, req.params.id);
    const { sample: sampleId } = AddSample.parse(req.body);
    const sample = findSample(sampleId);
    if (!sample) throw notFound("Sample");
    const id = randomUUID();
    const key = datasetKey(id, sample.file);
    let sizeBytes: number;
    try {
      ({ sizeBytes } = await store.putStream(key, openSample(deps.samplesDir, sample)));
    } catch (err) {
      logger.error({ err, sample: sample.id }, "sample copy failed");
      throw new HttpError(503, "That sample isn't available on this server");
    }
    const ds = await registerDataSource(project.id, id, { key, filename: sample.file, sizeBytes });
    res.status(202).json(dataSourceDto(ds));
  });

  r.post("/projects/:id/import-url", async (req, res) => {
    const user = requireUser(req);
    const project = await ownedProject(db, user.id, req.params.id);
    const body = ImportUrlBody.parse(req.body);
    const id = randomUUID();
    const key = datasetKey(id, "web_table.csv");
    const mlUrl = process.env.ML_SERVICE_URL ?? "http://localhost:8000";
    const mlRes = await fetch(`${mlUrl}/import-url`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url: body.url,
        table_index: body.tableIndex,
        storage_key: key,
      }),
    });
    if (!mlRes.ok) {
      const detail = (await mlRes.json().catch(() => null)) as { detail?: string } | null;
      throw new HttpError(
        mlRes.status >= 400 && mlRes.status < 500 ? 400 : 502,
        detail?.detail ?? `URL import failed (${mlRes.status})`,
      );
    }
    const extracted = (await mlRes.json()) as {
      filename: string;
      size_bytes: number;
    };
    const ds = await registerDataSource(project.id, id, {
      key,
      filename: extracted.filename || "web_table.csv",
      sizeBytes: extracted.size_bytes,
    });
    res.status(202).json(dataSourceDto(ds));
  });

  r.get("/data-sources/:id", async (req, res) => {
    const user = requireUser(req);
    const ds = await ownedDataSource(db, user.id, req.params.id);
    if (ds.status === "PROFILING") wakeMlService();
    res.json(dataSourceDto(ds));
  });

  r.post("/excel/sheets", async (req, res) => {
    requireUser(req);
    const contentType = req.headers["content-type"];
    if (!contentType?.includes("multipart/form-data")) {
      throw new HttpError(400, "Multipart form upload required");
    }
    const mlUrl = process.env.ML_SERVICE_URL ?? "http://localhost:8000";
    const mlRes = await fetch(`${mlUrl}/sheets`, {
      method: "POST",
      headers: { "content-type": contentType },
      body: Readable.toWeb(req) as unknown as BodyInit,
      // @ts-expect-error Node 22 fetch supports duplex on ReadableStream bodies
      duplex: "half",
    });
    if (!mlRes.ok) {
      const detail = await mlRes.text().catch(() => "");
      throw new HttpError(400, `Could not read Excel sheets (${mlRes.status}): ${detail}`);
    }
    res.json(await mlRes.json());
  });

  r.post("/data-sources/:id/auto-features", async (req, res) => {
    const user = requireUser(req);
    const ds = await ownedDataSource(db, user.id, req.params.id);
    if (!ds.storageKey || !ds.filename) throw new HttpError(409, "Data source has no stored file");
    if (ds.status !== "READY") throw new HttpError(409, "Data source must be profiled first");
    const body = AutoFeaturesBody.parse(req.body ?? {});
    const mlUrl = process.env.ML_SERVICE_URL ?? "http://localhost:8000";
    const mlRes = await fetch(`${mlUrl}/features/propose`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        storage_key: ds.storageKey,
        filename: ds.filename,
        sheet_name: ds.sheetName,
        target_column: body.targetColumn,
        problem_type: body.problemType ? body.problemType.toLowerCase() : null,
        primary_metric: body.primaryMetric ?? null,
        recipe: body.recipe ? { schema_version: 1, ...body.recipe } : null,
        cv_folds: body.cvFolds,
        max_features: body.maxFeatures,
      }),
    });
    if (!mlRes.ok) {
      const detail = (await mlRes.json().catch(() => null)) as { detail?: string } | null;
      throw new HttpError(
        mlRes.status >= 400 && mlRes.status < 500 ? 400 : 502,
        detail?.detail ?? `Auto-feature proposal failed (${mlRes.status})`,
      );
    }
    res.json(await mlRes.json());
  });

  r.post("/data-sources/:id/preview", async (req, res) => {
    const user = requireUser(req);
    const ds = await ownedDataSource(db, user.id, req.params.id);
    if (!ds.storageKey || !ds.filename) throw new HttpError(409, "Data source has no stored file");
    const body = PreviewBody.parse(req.body ?? {});
    const mlUrl = process.env.ML_SERVICE_URL ?? "http://localhost:8000";
    const mlRes = await fetch(`${mlUrl}/dataset/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        storage_key: ds.storageKey,
        filename: ds.filename,
        sheet_name: ds.sheetName,
        recipe: body.recipe ? { schema_version: 1, ...body.recipe } : null,
        limit: body.limit,
      }),
    });
    if (!mlRes.ok) {
      const detail = await mlRes.text().catch(() => "");
      throw new HttpError(502, `Preview failed (${mlRes.status}): ${detail}`);
    }
    res.json(await mlRes.json());
  });

  r.post("/data-sources/:id/auto-features", async (req, res) => {
    const user = requireUser(req);
    const ds = await ownedDataSource(db, user.id, req.params.id);
    if (!ds.storageKey || !ds.filename) throw new HttpError(409, "Data source has no stored file");
    if (ds.status !== "READY") throw new HttpError(409, "Data source must be profiled first");
    const body = AutoFeaturesBody.parse(req.body ?? {});
    const mlUrl = process.env.ML_SERVICE_URL ?? "http://localhost:8000";
    const mlRes = await fetch(`${mlUrl}/features/propose`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        storage_key: ds.storageKey,
        filename: ds.filename,
        sheet_name: ds.sheetName,
        target_column: body.targetColumn,
        problem_type: body.problemType ? body.problemType.toLowerCase() : null,
        primary_metric: body.primaryMetric ?? null,
        recipe: body.recipe ? { schema_version: 1, ...body.recipe } : null,
        cv_folds: body.cvFolds,
        max_features: body.maxFeatures,
      }),
    });
    if (!mlRes.ok) {
      const detail = (await mlRes.json().catch(() => null)) as { detail?: string } | null;
      throw new HttpError(
        mlRes.status >= 400 && mlRes.status < 500 ? 400 : 502,
        detail?.detail ?? `Auto-feature proposal failed (${mlRes.status})`,
      );
    }
    res.json(await mlRes.json());
  });

  r.post("/data-sources/:id/explore", async (req, res) => {
    const user = requireUser(req);
    const ds = await ownedDataSource(db, user.id, req.params.id);
    if (!ds.storageKey || !ds.filename) throw new HttpError(409, "Data source has no stored file");
    const body = ExploreBody.parse(req.body ?? {});
    const mlUrl = process.env.ML_SERVICE_URL ?? "http://localhost:8000";
    const mlRes = await fetch(`${mlUrl}/dataset/explore`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        storage_key: ds.storageKey,
        filename: ds.filename,
        sheet_name: ds.sheetName,
        target_column: body.targetColumn ?? null,
        recipe: body.recipe ? { schema_version: 1, ...body.recipe } : null,
      }),
    });
    if (!mlRes.ok) {
      const detail = await mlRes.text().catch(() => "");
      throw new HttpError(502, `Explore failed (${mlRes.status}): ${detail}`);
    }
    res.json(await mlRes.json());
  });

  r.post("/data-sources/:id/auto-features", async (req, res) => {
    const user = requireUser(req);
    const ds = await ownedDataSource(db, user.id, req.params.id);
    if (!ds.storageKey || !ds.filename) throw new HttpError(409, "Data source has no stored file");
    if (ds.status !== "READY") throw new HttpError(409, "Data source must be profiled first");
    const body = AutoFeaturesBody.parse(req.body ?? {});
    const mlUrl = process.env.ML_SERVICE_URL ?? "http://localhost:8000";
    const mlRes = await fetch(`${mlUrl}/features/propose`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        storage_key: ds.storageKey,
        filename: ds.filename,
        sheet_name: ds.sheetName,
        target_column: body.targetColumn,
        problem_type: body.problemType ? body.problemType.toLowerCase() : null,
        primary_metric: body.primaryMetric ?? null,
        recipe: body.recipe ? { schema_version: 1, ...body.recipe } : null,
        cv_folds: body.cvFolds,
        max_features: body.maxFeatures,
      }),
    });
    if (!mlRes.ok) {
      const detail = (await mlRes.json().catch(() => null)) as { detail?: string } | null;
      throw new HttpError(
        mlRes.status >= 400 && mlRes.status < 500 ? 400 : 502,
        detail?.detail ?? `Auto-feature proposal failed (${mlRes.status})`,
      );
    }
    res.json(await mlRes.json());
  });

  // ── Runs ──────────────────────────────────────────────────────────────────
  r.post("/data-sources/:id/runs", async (req, res) => {
    const user = requireUser(req);
    const ds = await ownedDataSource(db, user.id, req.params.id);
    const body = CreateRun.parse(req.body);

    if (ds.status === "PROFILING") throw new HttpError(409, "Data source is still being profiled");
    if (ds.status === "FAILED") throw new HttpError(409, `Data source failed: ${ds.error ?? ""}`);
    const columns = ((ds.profile as { columns?: { name: string }[] } | null)?.columns ?? []).map(
      (c) => c.name,
    );
    if (!columns.includes(body.targetColumn)) {
      throw new HttpError(400, `Unknown target column '${body.targetColumn}'`, { columns });
    }

    const { run, dataset } = await db.$transaction(async (tx) => {
      const dataset = await resolveDatasetVersion(tx, ds.id, body.recipe);
      const run = await tx.trainingRun.create({
        data: {
          projectId: ds.projectId,
          datasetId: dataset.id,
          targetColumn: body.targetColumn,
          problemType: body.problemType,
          primaryMetric: body.primaryMetric,
          cvFolds: body.cvFolds,
          timeBudgetSec: body.timeBudgetSec,
        },
      });
      return { run, dataset };
    });
    try {
      await enqueueTrain(queues, run, dataset, ds);
    } catch (err) {
      logger.error({ err, runId: run.id }, "enqueue train failed");
    }
    res.status(202).json(runDto(run));
  });

  r.get("/runs/:id", async (req, res) => {
    const user = requireUser(req);
    const owned = await ownedRun(db, user.id, req.params.id);
    const run = await db.trainingRun.findUniqueOrThrow({
      where: { id: owned.id },
      include: { candidates: { orderBy: { rank: "asc" } } },
    });
    if (run.status === "QUEUED") wakeMlService();
    res.json(runDto(run));
  });

  // ── Shareable read-only run links ─────────────────────────────────────────
  r.post("/runs/:id/share", async (req, res) => {
    const user = requireUser(req);
    const owned = await ownedRun(db, user.id, req.params.id);
    if (owned.status !== "DONE" && owned.status !== "CANCELLED") {
      throw new HttpError(409, "Finish training before sharing this run");
    }
    if (owned.shareToken) {
      res.json({ shareToken: owned.shareToken, path: `/s/${owned.shareToken}` });
      return;
    }
    const shareToken = randomBytes(9).toString("base64url");
    const updated = await db.trainingRun.update({
      where: { id: owned.id },
      data: { shareToken },
    });
    res.json({ shareToken: updated.shareToken, path: `/s/${updated.shareToken}` });
  });

  r.delete("/runs/:id/share", async (req, res) => {
    const user = requireUser(req);
    const owned = await ownedRun(db, user.id, req.params.id);
    await db.trainingRun.update({
      where: { id: owned.id },
      data: { shareToken: null },
    });
    res.json({ ok: true });
  });

  // Public: read-only snapshot for /s/:token (no authentication required).
  r.get("/shared/:token", async (req, res) => {
    const token = String(req.params.token ?? "").trim();
    if (!/^[A-Za-z0-9_-]{3,32}$/.test(token)) throw notFound("Shared run");

    const run = await db.trainingRun.findUnique({
      where: { shareToken: token },
      include: {
        candidates: { orderBy: { rank: "asc" } },
        dataset: { include: { dataSource: true } },
      },
    });
    if (!run) {
      if (token === "demo") {
        res.json(DEMO_SHARED_RUN);
        return;
      }
      throw notFound("Shared run");
    }

    res.json({
      id: run.id,
      shareToken: run.shareToken,
      status: run.status,
      targetColumn: run.targetColumn,
      problemType: run.problemType,
      primaryMetric: run.primaryMetric,
      cvFolds: run.cvFolds,
      timeBudgetSec: run.timeBudgetSec,
      recommendedModel: run.recommendedModel,
      featureNames: run.featureNames ?? [],
      classLabels: run.classLabels ?? null,
      featureImportance: run.featureImportance ?? null,
      createdAt: run.createdAt,
      finishedAt: run.finishedAt,
      dataset: {
        version: run.dataset.version,
        recipe: run.dataset.recipe,
      },
      dataSource: {
        filename: run.dataset.dataSource.filename,
        kind: run.dataset.dataSource.kind,
        rowCount: run.dataset.dataSource.rowCount,
        columnCount: run.dataset.dataSource.columnCount,
        leakageWarnings: run.dataset.dataSource.leakageWarnings ?? [],
      },
      candidates: run.candidates.map(candidateDto),
      aiSummary: null,
    });
  });

  r.get("/runs/:id/events", runEventsHandler(deps));

  r.post("/runs/:id/cancel", async (req, res) => {
    const user = requireUser(req);
    const run = await ownedRun(db, user.id, req.params.id);
    if (run.status !== "QUEUED" && run.status !== "RUNNING") {
      throw new HttpError(409, `Run is already ${run.status.toLowerCase()}`);
    }
    const job = await queues.train.getJob(run.id);
    const state = job ? await job.getState() : "missing";
    if (job && (state === "waiting" || state === "delayed" || state === "prioritized")) {
      await job.remove();
    }
    if (state !== "active") {
      // Never started (or job gone): cancel directly.
      await db.trainingRun.updateMany({
        where: { id: run.id, status: { in: ["QUEUED", "RUNNING"] } },
        data: { status: "CANCELLED", finishedAt: new Date() },
      });
    } else {
      // Running: the worker checks this key between models (ADR-004).
      await redis.set(cancelKey(run.id), "1", "EX", 3600);
    }
    res.status(202).json({ id: run.id, cancelRequested: true });
  });

  // Human-in-the-loop: the user picks the model; "recommended" is only a hint.
  r.post("/runs/:id/candidates/:candidateId/select", async (req, res) => {
    const user = requireUser(req);
    const run = await ownedRun(db, user.id, req.params.id);
    if (run.status !== "DONE" && run.status !== "CANCELLED") {
      throw new HttpError(409, "Run hasn't finished");
    }
    const candidate = await db.modelCandidate.findFirst({
      where: { id: req.params.candidateId, runId: run.id, status: "done" },
    });
    if (!candidate) throw notFound("Candidate");
    await db.$transaction([
      db.modelCandidate.updateMany({ where: { runId: run.id }, data: { isSelected: false } }),
      db.modelCandidate.update({ where: { id: candidate.id }, data: { isSelected: true } }),
    ]);
    res.json({ runId: run.id, selectedCandidateId: candidate.id });
  });

  const resolveCandidate = async (runId: string, candidateId?: string) => {
    const candidates = await db.modelCandidate.findMany({
      where: { runId, status: "done" },
      orderBy: { rank: "asc" },
    });
    if (candidateId) {
      const match = candidates.find((c) => c.id === candidateId);
      if (!match) throw notFound("Candidate");
      return match;
    }
    const chosen =
      candidates.find((c) => c.isSelected) ??
      candidates.find((c) => c.isRecommended) ??
      candidates[0];
    if (!chosen) throw new HttpError(409, "No trained models are available for this run");
    return chosen;
  };

  r.post("/runs/:id/predict", async (req, res) => {
    const user = requireUser(req);
    const run = await ownedRun(db, user.id, req.params.id);
    if (run.status !== "DONE" && run.status !== "CANCELLED") {
      throw new HttpError(409, "Run hasn't finished");
    }
    const body = PredictBody.parse(req.body);
    const candidate = await resolveCandidate(run.id, body.candidateId);
    if (!candidate.artifactKey) {
      throw new HttpError(409, "This model has no saved artifact for prediction");
    }

    const mlUrl = process.env.ML_SERVICE_URL ?? "http://localhost:8000";
    const mlRes = await fetch(`${mlUrl}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        artifact_key: candidate.artifactKey,
        rows: body.rows,
        feature_names: run.featureNames,
        class_labels: run.classLabels ?? null,
      }),
    });
    if (!mlRes.ok) {
      const detail = await mlRes.text().catch(() => "");
      throw new HttpError(502, `Prediction failed (${mlRes.status}): ${detail}`);
    }
    const result = (await mlRes.json()) as {
      predictions: unknown[];
      probabilities: Record<string, number>[] | null;
    };
    res.json({
      candidateId: candidate.id,
      algorithm: candidate.algorithm,
      ...result,
    });
  });

  r.post("/runs/:id/export", async (req, res) => {
    const user = requireUser(req);
    const owned = await ownedRun(db, user.id, req.params.id);
    if (owned.status !== "DONE" && owned.status !== "CANCELLED") {
      throw new HttpError(409, "Run hasn't finished");
    }
    const body = ExportBody.parse(req.body ?? {});
    const run = await db.trainingRun.findUniqueOrThrow({
      where: { id: owned.id },
      include: { dataset: true },
    });
    const candidate = await resolveCandidate(run.id, body.candidateId);
    const rawRecipe = (run.dataset.recipe as Record<string, unknown> | null) ?? {};
    const recipe = { schema_version: 1, steps: [], ...rawRecipe } as Parameters<
      ReturnType<typeof createMlClient>["exportBundle"]
    >[0]["recipe"];
    const files = await createMlClient().exportBundle({
      recipe,
      model_name: candidate.algorithm,
      target_column: run.targetColumn,
      feature_names: Array.isArray(run.featureNames) ? (run.featureNames as string[]) : [],
      problem_type: run.problemType === "REGRESSION" ? "regression" : "classification",
    });
    res.json({
      candidateId: candidate.id,
      algorithm: candidate.algorithm,
      files,
    });
  });

  r.get("/runs/:id/candidates/:candidateId/artifact", async (req, res) => {
    const user = requireUser(req);
    const run = await ownedRun(db, user.id, req.params.id);
    const candidate = await db.modelCandidate.findFirst({
      where: { id: req.params.candidateId, runId: run.id, status: "done" },
    });
    if (!candidate?.artifactKey) throw notFound("Model artifact");
    const bytes = await store.getBytes(candidate.artifactKey);
    const safeName = candidate.algorithm.replace(/[^A-Za-z0-9._-]+/g, "_");
    res.setHeader("Content-Type", "application/octet-stream");
    res.setHeader("Content-Disposition", `attachment; filename="${safeName}.joblib"`);
    res.send(bytes);
  });

  r.use(aiRouter(deps));

  return r;
}

/** Reuse the latest dataset version if its recipe is identical, else add a new version. */
async function resolveDatasetVersion(
  tx: Prisma.TransactionClient,
  dataSourceId: string,
  recipe: Record<string, unknown>,
) {
  const latest = await tx.dataset.findFirst({
    where: { dataSourceId },
    orderBy: { version: "desc" },
  });
  if (latest && stableJson(latest.recipe) === stableJson(recipe)) return latest;
  return tx.dataset.create({
    data: {
      dataSourceId,
      version: (latest?.version ?? 0) + 1,
      recipe: recipe as Prisma.InputJsonValue,
      parentId: latest?.id,
    },
  });
}

function stableJson(value: unknown): string {
  return JSON.stringify(value, (_k, v) =>
    v && typeof v === "object" && !Array.isArray(v)
      ? Object.fromEntries(Object.entries(v).sort(([a], [b]) => a.localeCompare(b)))
      : v,
  );
}
