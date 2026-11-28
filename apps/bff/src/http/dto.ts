import type { DataSource, ModelCandidate, Project, TrainingRun } from "@prisma/client";

// Prisma rows → JSON. Keeps BigInt out of res.json and hides internal fields.

export const projectDto = (p: Project) => ({
  id: p.id,
  name: p.name,
  createdAt: p.createdAt,
});

export const dataSourceDto = (ds: DataSource) => ({
  id: ds.id,
  projectId: ds.projectId,
  kind: ds.kind,
  status: ds.status,
  filename: ds.filename,
  sheetName: ds.sheetName,
  sizeBytes: Number(ds.sizeBytes),
  rowCount: ds.rowCount,
  columnCount: ds.columnCount,
  profile: ds.profile,
  leakageWarnings: ds.leakageWarnings,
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
  createdAt: run.createdAt,
  startedAt: run.startedAt,
  finishedAt: run.finishedAt,
  candidates: run.candidates?.map(candidateDto),
});
