import type { DataSource, ModelCandidate, Project, TrainingRun } from "@prisma/client";

// Prisma rows → JSON. Keeps BigInt out of res.json and hides internal fields.

export const projectDto = (
  p: Project & { _count?: { dataSources: number; runs: number } },
) => ({
  id: p.id,
  name: p.name,
  createdAt: p.createdAt,
  dataSourceCount: p._count?.dataSources,
  runCount: p._count?.runs,
});

export const dataSourceDto = (ds: DataSource) => ({
  ...dataSourceSummaryDto(ds),
  profile: ds.profile,
  leakageWarnings: ds.leakageWarnings,
});

/** For lists: everything but the (large) profile. */
export const dataSourceSummaryDto = (ds: DataSource) => ({
  id: ds.id,
  projectId: ds.projectId,
  kind: ds.kind,
  status: ds.status,
  filename: ds.filename,
  sheetName: ds.sheetName,
  sizeBytes: Number(ds.sizeBytes),
  rowCount: ds.rowCount,
  columnCount: ds.columnCount,
  error: ds.error,
  createdAt: ds.createdAt,
});

export const candidateDto = (c: ModelCandidate) => ({
  id: c.id,
  rank: c.rank,
  algorithm: c.algorithm,
  status: c.status,
  primaryScore: c.primaryScore,
  metrics: c.metrics,
  cvScores: c.cvScores,
  trainSeconds: c.trainSeconds,
  error: c.error,
  isRecommended: c.isRecommended,
  isSelected: c.isSelected,
});

export const runDto = (run: TrainingRun & { candidates?: ModelCandidate[] }) => ({
  id: run.id,
  projectId: run.projectId,
  datasetId: run.datasetId,
  status: run.status,
  targetColumn: run.targetColumn,
  problemType: run.problemType,
  primaryMetric: run.primaryMetric,
  cvFolds: run.cvFolds,
  timeBudgetSec: run.timeBudgetSec,
  recommendedModel: run.recommendedModel,
  featureNames: run.featureNames,
  classLabels: run.classLabels,
  featureImportance: run.featureImportance,
  error: run.error,
  shareToken: run.shareToken,
  createdAt: run.createdAt,
  startedAt: run.startedAt,
  finishedAt: run.finishedAt,
  candidates: run.candidates?.map(candidateDto),
});
