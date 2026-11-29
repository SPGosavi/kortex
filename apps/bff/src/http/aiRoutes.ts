import { Router } from "express";
import { z } from "zod";

import { streamNarration } from "../ai/service.js";
import { requireUser } from "../auth/index.js";
import { HttpError } from "./errors.js";
import { ownedDataSource, ownedRun } from "./ownership.js";
import type { RouteDeps } from "./routes.js";

const NarrateBody = z.discriminatedUnion("kind", [
  z.object({
    kind: z.literal("dataset"),
    mode: z.enum(["simple", "learn"]).default("simple"),
    dataSourceId: z.string().min(1),
  }),
  z.object({
    kind: z.literal("chart"),
    mode: z.enum(["simple", "learn"]).default("simple"),
    dataSourceId: z.string().min(1),
    chartTitle: z.string().min(1).max(160),
    chartData: z.record(z.string(), z.unknown()),
  }),
  z.object({
    kind: z.literal("results"),
    mode: z.enum(["simple", "learn"]).default("simple"),
    runId: z.string().min(1),
  }),
  z.object({
    kind: z.literal("learn"),
    mode: z.enum(["simple", "learn"]).default("learn"),
    runId: z.string().min(1),
    question: z.string().trim().min(2).max(400),
  }),
]);

export function aiRouter(deps: RouteDeps): Router {
  const { db, redis, logger } = deps;
  const r = Router();

  r.get("/ai/usage", async (req, res) => {
    const user = requireUser(req);
    const [u, agg] = await Promise.all([
      db.user.findUnique({ where: { id: user.id }, select: { aiTokensUsed: true } }),
      db.aiInteraction.aggregate({
        where: { userId: user.id },
        _sum: { costCents: true, inputTokens: true, outputTokens: true },
        _count: { id: true },
      }),
    ]);
    res.json({
      aiTokensUsed: u?.aiTokensUsed ?? 0,
      totalCostCents: Number((agg._sum.costCents ?? 0).toFixed(4)),
      interactions: agg._count.id,
    });
  });

  r.post("/ai/narrate", async (req, res) => {
    const user = requireUser(req);
    const body = NarrateBody.parse(req.body);

    let context: Record<string, unknown>;
    if (body.kind === "dataset") {
      const ds = await ownedDataSource(db, user.id, body.dataSourceId);
      if (ds.status !== "READY" || !ds.profile) {
        throw new HttpError(409, "Data source must be profiled before narrating");
      }
      const profile = ds.profile as Record<string, unknown>;
      const cols = Array.isArray(profile.columns)
        ? (profile.columns as Record<string, unknown>[]).slice(0, 25).map((c) => ({
            name: c.name,
            semantic_type: c.semantic_type,
            null_pct: c.null_pct,
            unique_count: c.unique_count,
          }))
        : [];
      context = {
        filename: ds.filename,
        row_count: profile.row_count,
        column_count: profile.column_count,
        duplicate_rows: profile.duplicate_rows,
        target_suggestions: profile.target_suggestions,
        leakage_warnings: ds.leakageWarnings,
        columns: cols,
      };
    } else if (body.kind === "chart") {
      const ds = await ownedDataSource(db, user.id, body.dataSourceId);
      context = {
        filename: ds.filename,
        chartTitle: body.chartTitle,
        chartData: body.chartData,
      };
    } else {
      const owned = await ownedRun(db, user.id, body.runId);
      const run = await db.trainingRun.findUniqueOrThrow({
        where: { id: owned.id },
        include: { candidates: { orderBy: { rank: "asc" } } },
      });
      context = {
        targetColumn: run.targetColumn,
        problemType: run.problemType,
        primaryMetric: run.primaryMetric,
        cvFolds: run.cvFolds,
        recommendedModel: run.recommendedModel,
        candidates: run.candidates.map((c) => ({
          algorithm: c.algorithm,
          status: c.status,
          primaryScore: c.primaryScore,
          trainSeconds: c.trainSeconds,
          isRecommended: c.isRecommended,
          isSelected: c.isSelected,
        })),
        featureImportance: Array.isArray(run.featureImportance)
          ? (run.featureImportance as unknown[]).slice(0, 10)
          : [],
        ...(body.kind === "learn" ? { question: body.question } : {}),
      };
    }

    const abort = new AbortController();
    req.on("close", () => abort.abort());

    let headersSent = false;
    await streamNarration({
      db,
      redis,
      logger,
      userId: user.id,
      feature: body.kind,
      mode: body.mode,
      context,
      abortSignal: abort.signal,
      onChunk: (text) => {
        if (!headersSent) {
          headersSent = true;
          res.setHeader("Content-Type", "text/plain; charset=utf-8");
          res.setHeader("Cache-Control", "no-cache, no-transform");
        }
        res.write(text);
      },
    });

    if (!headersSent) {
      res.setHeader("Content-Type", "text/plain; charset=utf-8");
    }
    res.end();
  });

  return r;
}
