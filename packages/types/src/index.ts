import { z } from "zod";

export const StepSourceSchema = z.enum(["user", "ai", "auto"]);
export type StepSource = z.infer<typeof StepSourceSchema>;

export const ProblemTypeSchema = z.enum(["classification", "regression"]);
export type ProblemType = z.infer<typeof ProblemTypeSchema>;

export const RunStatusSchema = z.enum([
  "QUEUED",
  "RUNNING",
  "DONE",
  "FAILED",
  "CANCELLED",
]);
export type RunStatus = z.infer<typeof RunStatusSchema>;

export const RecipeStepBaseSchema = z.object({
  id: z.string().regex(/^[a-z0-9_-]{1,64}$/),
  op: z.string(),
  enabled: z.boolean().default(true),
  source: StepSourceSchema.default("user"),
  reason: z.string().max(500).nullable().optional(),
});

export const RecipeSchema = z.object({
  schema_version: z.literal(1).default(1),
  steps: z.array(RecipeStepBaseSchema.passthrough()).max(100).default([]),
});

export type Recipe = z.infer<typeof RecipeSchema>;
