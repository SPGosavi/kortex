import type { PrismaClient } from "@prisma/client";
import { generateObject } from "ai";
import type { Logger } from "pino";
import { z } from "zod";

import { createMlClient } from "../ml.js";
import { HttpError } from "../http/errors.js";
import { estimateCostCents, resolveModel } from "./gateway.js";

export const SUGGEST_PROMPT_VERSION = "suggest-recipe@v1";
export const MAX_SUGGESTED_STEPS = 12;
export const MAX_DROP_COLUMN_RATIO = 0.3;

export const ALLOWED_SUGGEST_OPS = new Set([
  "drop_columns",
  "drop_rows_na",
  "drop_duplicates",
  "coerce_numeric",
  "coerce_datetime",
  "impute",
  "encode",
  "scale",
  "clip_outliers",
]);

const ALLOWED_OPS_TUPLE = [
  "drop_columns",
  "drop_rows_na",
  "drop_duplicates",
  "coerce_numeric",
  "coerce_datetime",
  "impute",
  "encode",
  "scale",
  "clip_outliers",
] as const;

// Strict JSON Schema for LLM structured outputs: all fields required (nullable instead of optional)
// and no min/max constraints that strict providers (Groq/OpenAI) reject.
const StrictSuggestedStepSchema = z.object({
  op: z.enum(ALLOWED_OPS_TUPLE),
  columns: z.array(z.string()).nullable(),
  how: z.enum(["any", "all"]).nullable(),
  strategy: z.enum(["median", "mean", "most_frequent", "constant"]).nullable(),
  method: z.string().nullable(),
  strip_pattern: z
    .enum(["auto", "currency", "percent", "thousands_sep", "magnitude", "unit_suffix"])
    .nullable(),
  reason: z.string(),
});

const SuggestedRecipeSchema = z.object({
  steps: z.array(StrictSuggestedStepSchema),
});

export interface RawSuggestedStepInput {
  op: (typeof ALLOWED_OPS_TUPLE)[number];
  columns?: string[] | null;
  how?: "any" | "all" | null;
  strategy?: "median" | "mean" | "most_frequent" | "constant" | null;
  method?: string | null;
  strip_pattern?: "auto" | "currency" | "percent" | "thousands_sep" | "magnitude" | "unit_suffix" | null;
  reason: string;
}

export interface GuardedStep {
  id: string;
  op: string;
  enabled: boolean;
  source: "ai";
  reason: string;
  columns?: string[];
  how?: "any" | "all";
  strategy?: "median" | "mean" | "most_frequent" | "constant";
  fill_value?: string | number;
  method?: string;
  strip_pattern?: string;
}

export function applySuggestionGuardrails(args: {
  rawSteps: RawSuggestedStepInput[];
  columns: string[];
  targetColumn?: string | null;
  maxSteps?: number;
  maxDropRatio?: number;
}): { steps: GuardedStep[]; rejectedCount: number } {
  const {
    rawSteps,
    columns,
    targetColumn,
    maxSteps = MAX_SUGGESTED_STEPS,
    maxDropRatio = MAX_DROP_COLUMN_RATIO,
  } = args;

  const validCols = new Set(columns);
  const maxDrops = Math.floor(columns.length * maxDropRatio);
  let droppedCount = 0;
  let rejectedCount = 0;
  const accepted: GuardedStep[] = [];

  for (const raw of rawSteps) {
    if (accepted.length >= maxSteps) {
      rejectedCount += 1;
      continue;
    }
    const reason = raw.reason.trim().slice(0, 240);
    if (!ALLOWED_SUGGEST_OPS.has(raw.op) || reason.length < 4) {
      rejectedCount += 1;
      continue;
    }

    const stepId = `ai-${accepted.length + 1}-${raw.op.replaceAll("_", "-")}`;
    const base: GuardedStep = {
      id: stepId,
      op: raw.op,
      enabled: true,
      source: "ai",
      reason,
    };

    if (raw.op === "drop_duplicates") {
      accepted.push(base);
      continue;
    }

    const cols = (raw.columns ?? []).filter((c) => validCols.has(c));

    if (raw.op === "drop_columns") {
      const safeCols = cols.filter((c) => c !== targetColumn);
      if (safeCols.length === 0 || droppedCount + safeCols.length > maxDrops) {
        rejectedCount += 1;
        continue;
      }
      droppedCount += safeCols.length;
      accepted.push({ ...base, columns: safeCols });
      continue;
    }

    if (raw.op === "drop_rows_na") {
      accepted.push({
        ...base,
        how: raw.how ?? "any",
        ...(cols.length > 0 ? { columns: cols } : {}),
      });
      continue;
    }

    if (cols.length === 0) {
      rejectedCount += 1;
      continue;
    }

    if (raw.op === "impute") {
      const strategy = raw.strategy ?? "median";
      accepted.push({
        ...base,
        columns: cols,
        strategy,
        ...(strategy === "constant" ? { fill_value: "missing" } : {}),
      });
    } else if (raw.op === "coerce_numeric") {
      accepted.push({ ...base, columns: cols, strip_pattern: raw.strip_pattern ?? "auto" });
    } else if (raw.op === "encode") {
      const method = raw.method === "ordinal" ? "ordinal" : "onehot";
      accepted.push({ ...base, columns: cols, method });
    } else if (raw.op === "scale") {
      const method = raw.method === "minmax" || raw.method === "robust" ? raw.method : "standard";
      accepted.push({ ...base, columns: cols, method });
    } else if (raw.op === "clip_outliers") {
      const method = raw.method === "zscore" ? "zscore" : "iqr";
      accepted.push({ ...base, columns: cols, method });
    } else {
      accepted.push({ ...base, columns: cols });
    }
  }

  return { steps: accepted, rejectedCount };
}

export async function suggestCleaningRecipe(args: {
  db: PrismaClient;
  logger: Logger;
  userId: string;
  columns: string[];
  targetColumn?: string | null;
  profileSummary: Record<string, unknown>;
  leakageWarnings: unknown;
  existingSteps?: Record<string, unknown>[];
}): Promise<{
  interactionId: string | null;
  steps: GuardedStep[];
  rejectedCount: number;
}> {
  const { db, logger, userId, columns, targetColumn, profileSummary, leakageWarnings, existingSteps } = args;
  const resolved = resolveModel();
  const started = Date.now();

  const system =
    "You are Kortex, a tabular data-cleaning planner. Propose up to 12 safe, minimal, high-impact cleaning steps " +
    "using ONLY the allowed operations and ONLY existing column names. Never drop the target column. " +
    "Set unused step fields to null. Give each step a clear, concise 1-sentence reason (max 240 chars). Do not use em dashes.";

  const prompt = JSON.stringify({
    targetColumn: targetColumn ?? null,
    columns,
    profile: profileSummary,
    leakageWarnings,
    existingSteps: existingSteps ?? [],
  });

  let object: z.infer<typeof SuggestedRecipeSchema>;
  let usage: Awaited<ReturnType<typeof generateObject>>["usage"];
  try {
    const res = await generateObject({
      model: resolved.model,
      schema: SuggestedRecipeSchema,
      system,
      prompt: `Propose cleaning steps for this dataset:\n${prompt}`,
      maxOutputTokens: 2048,
    });
    object = res.object;
    usage = res.usage;
  } catch (err) {
    logger.error({ err, provider: resolved.provider, model: resolved.modelId }, "AI suggest-recipe failed");
    const msg = err instanceof Error ? err.message : "Unknown error";
    throw new HttpError(502, `AI suggestion failed (${resolved.provider}/${resolved.modelId}): ${msg}`);
  }

  const latencyMs = Date.now() - started;
  const guarded = applySuggestionGuardrails({
    rawSteps: object.steps,
    columns,
    targetColumn,
  });

  // Validate against Python Recipe compiler before showing to the user.
  let compiledSteps = guarded.steps;
  let rejectedCount = guarded.rejectedCount;
  if (compiledSteps.length > 0) {
    try {
      const ml = createMlClient();
      const issues = await ml.validateRecipe({
        recipe: {
          schema_version: 1,
          steps: compiledSteps as Parameters<typeof ml.validateRecipe>[0]["recipe"]["steps"],
        },
        columns,
        target_column: targetColumn ?? null,
      });
      const badIds = new Set(
        issues.filter((i) => i.severity === "error" && i.step_id).map((i) => i.step_id as string),
      );
      if (badIds.size > 0) {
        rejectedCount += badIds.size;
        compiledSteps = compiledSteps.filter((s) => !badIds.has(s.id));
      }
    } catch (err) {
      logger.warn({ err }, "ML recipe validation failed during suggest");
    }
  }

  let interactionId: string | null = null;
  try {
    const inputTokens = usage.inputTokens ?? 0;
    const outputTokens = usage.outputTokens ?? 0;
    const costCents = estimateCostCents(resolved.modelId, inputTokens, outputTokens);
    const [row] = await db.$transaction([
      db.aiInteraction.create({
        data: {
          userId,
          feature: "suggest_recipe",
          promptVersion: SUGGEST_PROMPT_VERSION,
          model: resolved.modelId,
          inputTokens,
          outputTokens,
          costCents,
          latencyMs,
        },
      }),
      db.user.update({
        where: { id: userId },
        data: { aiTokensUsed: { increment: inputTokens + outputTokens } },
      }),
    ]);
    interactionId = row.id;
  } catch (err) {
    logger.warn({ err }, "AiInteraction telemetry failed");
  }

  return { interactionId, steps: compiledSteps, rejectedCount };
}
