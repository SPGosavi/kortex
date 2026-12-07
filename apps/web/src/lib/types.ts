import type { ColumnProfile, DatasetProfile, LeakageWarning } from "@kortex/contracts";

export type { ColumnProfile, DatasetProfile, LeakageWarning };

export interface Me {
  id: string;
  email: string;
  isAnonymous: boolean;
}

export interface Project {
  id: string;
  name: string;
  createdAt: string;
  dataSourceCount?: number;
  runCount?: number;
}

export type DataSourceStatus = "PROFILING" | "READY" | "FAILED";

export interface DataSourceSummary {
  id: string;
  projectId: string;
  kind: "CSV" | "EXCEL";
  status: DataSourceStatus;
  filename: string | null;
  sheetName: string | null;
  sizeBytes: number;
  rowCount: number | null;
  columnCount: number | null;
  error: string | null;
  createdAt: string;
}

export interface DataSource extends DataSourceSummary {
  profile: DatasetProfile | null;
  leakageWarnings: LeakageWarning[] | null;
}

export interface Sample {
  id: string;
  name: string;
  description: string;
  suggestedTarget: string;
  filename: string;
  sizeBytes: number | null;
  available: boolean;
}

export interface TargetSuggestion {
  column: string;
  problem_type: "classification" | "regression";
  confidence: number;
  reason: string;
}

export interface AppConfig {
  auth: { emailPassword: boolean; guest: boolean; github: boolean };
}

export type RunStatus = "QUEUED" | "RUNNING" | "DONE" | "FAILED" | "CANCELLED";
export type ProblemTypeEnum = "CLASSIFICATION" | "REGRESSION";

export interface FeatureImportanceItem {
  feature: string;
  importance: number;
  std: number;
}

export interface ModelCandidate {
  id: string;
  rank: number;
  algorithm: string;
  status: "done" | "failed" | string;
  primaryScore: number | null;
  metrics: Record<string, unknown> | null;
  cvScores: number[] | null;
  trainSeconds: number | null;
  error: string | null;
  isRecommended: boolean;
  isSelected: boolean;
}

export interface TrainingRun {
  id: string;
  projectId: string;
  datasetId: string;
  status: RunStatus;
  targetColumn: string;
  problemType: ProblemTypeEnum | null;
  primaryMetric: string | null;
  cvFolds: number;
  timeBudgetSec: number;
  recommendedModel: string | null;
  featureNames: string[];
  classLabels: string[] | null;
  featureImportance: FeatureImportanceItem[] | null;
  error: string | null;
  shareToken?: string | null;
  createdAt: string;
  startedAt: string | null;
  finishedAt: string | null;
  candidates?: ModelCandidate[];
}

export interface SharedRun {
  id: string;
  shareToken: string;
  status: RunStatus;
  targetColumn: string;
  problemType: ProblemTypeEnum | null;
  primaryMetric: string | null;
  cvFolds: number;
  timeBudgetSec: number;
  recommendedModel: string | null;
  featureNames: string[];
  classLabels: string[] | null;
  featureImportance: FeatureImportanceItem[] | null;
  createdAt: string;
  finishedAt: string | null;
  dataset: {
    version: number;
    recipe: { schema_version?: number; steps?: Record<string, unknown>[] } | null;
  };
  dataSource: {
    filename: string | null;
    kind: string;
    rowCount: number | null;
    columnCount: number | null;
    leakageWarnings: LeakageWarning[];
  };
  candidates: ModelCandidate[];
  aiSummary: string | null;
}

export interface AutoFeaturesResponse {
  problem_type: "classification" | "regression";
  metric: string;
  baseline_score: number;
  final_score: number;
  steps: Record<string, unknown>[];
  evaluations: {
    step_id: string;
    name: string;
    kind: string;
    before_score: number;
    after_score: number;
    delta: number;
    kept: boolean;
  }[];
}

export interface CreateRunInput {
  targetColumn: string;
  problemType?: ProblemTypeEnum;
  primaryMetric?: string;
  recipe?: { schema_version: 1; steps: Record<string, unknown>[] };
  cvFolds?: number;
  timeBudgetSec?: number;
}

export interface PreviewIssue {
  step_id: string | null;
  severity: "error" | "warning";
  message: string;
}

export interface DatasetPreviewResponse {
  before_columns: string[];
  before_row_count: number;
  before_rows: Record<string, unknown>[];
  after_columns: string[];
  after_row_count: number;
  after_rows: Record<string, unknown>[];
  issues: PreviewIssue[];
}

export interface TargetRelation {
  column: string;
  kind: "correlation" | "group_mean";
  score: number | null;
  groups: { label: string; value: number }[];
}

export interface DatasetExploreResponse {
  correlation: { columns: string[]; matrix: number[][] };
  target_column: string | null;
  target_relations: TargetRelation[];
}

export interface PredictResponse {
  candidateId: string;
  algorithm: string;
  predictions: (string | number | boolean | null)[];
  probabilities: Record<string, number>[] | null;
}

export interface ExportResponse {
  candidateId: string;
  algorithm: string;
  files: Record<string, string>;
}
