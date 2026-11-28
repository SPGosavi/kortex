export type { components, operations, paths } from "./schema";
import type { components, operations } from "./schema";

export type ValidateRecipeRequest = components["schemas"]["ValidateRecipeRequest"];
export type ApplyRecipeRequest = components["schemas"]["ApplyRecipeRequest"];
export type TrainJsonRequest = components["schemas"]["TrainJsonRequest"];
export type ExportRequest = components["schemas"]["ExportRequest"];
export type ProfileResponse = components["schemas"]["ProfileResponse"];
export type ValidationIssue = components["schemas"]["ValidationIssue"];

export type HealthResponse =
  operations["health_health_get"]["responses"][200]["content"]["application/json"];

export class KortexMlClient {
  constructor(private readonly baseUrl: string) {}

  private async postJson<TReq, TRes>(path: string, body: TReq): Promise<TRes> {
    const res = await fetch(`${this.baseUrl}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      throw new Error(`ML request ${path} failed (${res.status}): ${await res.text()}`);
    }
    return res.json() as Promise<TRes>;
  }

  async health(): Promise<HealthResponse> {
    const res = await fetch(`${this.baseUrl}/health`);
    if (!res.ok) throw new Error(`ML health check failed: ${res.status}`);
    return res.json() as Promise<HealthResponse>;
  }

  validateRecipe(body: ValidateRecipeRequest): Promise<ValidationIssue[]> {
    return this.postJson("/recipe/validate", body);
  }

  applyRecipe(body: ApplyRecipeRequest): Promise<Record<string, unknown>> {
    return this.postJson("/recipe/apply", body);
  }

  train(body: TrainJsonRequest): Promise<Record<string, unknown>> {
    return this.postJson("/train", body);
  }

  exportBundle(body: ExportRequest): Promise<Record<string, string>> {
    return this.postJson("/export", body);
  }
}
