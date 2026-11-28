import type { ProblemType, Recipe } from "@kortex/types";

export interface HealthResponse {
  status: string;
  service: string;
}

export interface TrainRequest {
  rows: Record<string, unknown>[];
  target_column: string;
  problem_type?: ProblemType;
  primary_metric?: string;
  recipe?: Recipe;
  cv_folds?: number;
  time_budget_sec?: number;
}

export class KortexMlClient {
  constructor(private readonly baseUrl: string) {}

  async health(): Promise<HealthResponse> {
    const res = await fetch(`${this.baseUrl}/health`);
    if (!res.ok) throw new Error(`ML health check failed: ${res.status}`);
    return res.json() as Promise<HealthResponse>;
  }
}
