/* Generated from schema/contracts.schema.json (apps/ml/workers/contracts.py). Do not edit. */

/**
 * Generated from apps/ml/workers/contracts.py. Do not edit by hand.
 */
export interface KortexContracts {
  ProfileJob?: ProfileJob;
  ProfileResult?: ProfileResult;
  TrainJob?: TrainJob;
  TrainResult?: TrainResult;
}
/**
 * ``jobId`` = ``profile-{data_source_id}``.
 */
export interface ProfileJob {
  data_source_id: string;
  filename: string;
  sheet_name?: string | null;
  storage_key: string;
  target_column?: string | null;
}
export interface ProfileResult {
  column_count: number;
  leakage_warnings: LeakageWarning[];
  profile: DatasetProfile;
  row_count: number;
}
export interface LeakageWarning {
  column: string;
  kind: "identifier" | "perfect_predictor" | "target_duplicate" | "constant";
  message: string;
  recommended_action?: string;
  score?: number | null;
  severity: "high" | "medium" | "low";
}
export interface DatasetProfile {
  column_count: number;
  columns: ColumnProfile[];
  duplicate_rows: number;
  memory_bytes: number;
  row_count: number;
  target_suggestions?: {
    [k: string]: unknown;
  }[];
}
export interface ColumnProfile {
  dtype: string;
  name: string;
  null_count: number;
  null_pct: number;
  numeric_summary?: NumericSummary | null;
  sample_values: unknown[];
  semantic_type: "id" | "categorical" | "numeric" | "datetime" | "text" | "currency" | "boolean";
  top_values?: ValueCount[];
  unique_count: number;
  unique_pct: number;
  warnings?: string[];
}
export interface NumericSummary {
  histogram_counts: number[];
  histogram_edges: number[];
  max: number;
  mean: number;
  median: number;
  min: number;
  q25: number;
  q75: number;
  std: number;
}
export interface ValueCount {
  count: number;
  pct: number;
  value: string;
}
/**
 * ``jobId`` = ``run_id`` (BullMQ ignores a duplicate add, ADR-004).
 */
export interface TrainJob {
  cv_folds?: number;
  filename: string;
  primary_metric?: string | null;
  problem_type?: ("classification" | "regression") | null;
  recipe?: {
    [k: string]: unknown;
  } | null;
  run_id: string;
  sheet_name?: string | null;
  storage_key: string;
  target_column: string;
  time_budget_sec?: number | null;
}
export interface TrainResult {
  candidates: CandidateResult[];
  class_labels: string[] | null;
  feature_importance: FeatureImportance[];
  feature_names: string[];
  outcome: "completed" | "cancelled";
  primary_metric: string | null;
  problem_type: ("classification" | "regression") | null;
  recommended_model: string | null;
  run_id: string;
}
export interface CandidateResult {
  algorithm: string;
  artifact_key: string | null;
  cv_scores: number[];
  error: string | null;
  is_recommended: boolean;
  metrics: {
    [k: string]: unknown;
  };
  primary_metric: string;
  primary_score: number | null;
  status: "done" | "failed";
  train_seconds: number;
}
export interface FeatureImportance {
  feature: string;
  importance: number;
  std: number;
}
