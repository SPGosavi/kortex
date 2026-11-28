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
