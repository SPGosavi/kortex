import { createHash } from "node:crypto";

import type { PrismaClient } from "@prisma/client";
import { streamText } from "ai";
import type { Redis } from "ioredis";
import type { Logger } from "pino";

import { estimateCostCents, resolveModel } from "./gateway.js";
import { buildPrompt, type AiFeature, type AiMode } from "./prompts.js";
import { HttpError } from "../http/errors.js";

const CACHE_TTL_SEC = 60 * 60 * 24;

export function contentHash(
  feature: AiFeature,
  version: string,
  mode: AiMode,
  context: Record<string, unknown>,
): string {
  return createHash("sha256")
    .update(JSON.stringify({ feature, version, mode, context }))
    .digest("hex");
}

export const aiCacheKey = (hash: string) => `kortex:ai:cache:${hash}`;

export interface StreamNarrationArgs {
  db: PrismaClient;
  redis: Redis;
  logger: Logger;
  userId: string;
  feature: AiFeature;
  mode: AiMode;
  context: Record<string, unknown>;
  abortSignal?: AbortSignal;
  onChunk: (text: string) => void;
}

export interface StreamNarrationResult {
  cached: boolean;
  model: string;
  promptVersion: string;
}

export async function streamNarration(
  args: StreamNarrationArgs,
): Promise<StreamNarrationResult> {
  const { db, redis, logger, userId, feature, mode, context, abortSignal, onChunk } = args;
  const { system, prompt, version } = buildPrompt(feature, mode, context);
  const hash = contentHash(feature, version, mode, context);
  const key = aiCacheKey(hash);

  try {
    const cached = await redis.get(key);
    if (cached) {
      onChunk(cached);
      return { cached: true, model: "cache", promptVersion: version };
    }
  } catch (err) {
    logger.warn({ err }, "AI cache read failed");
  }

  const resolved = resolveModel();
  const started = Date.now();
  let streamError: unknown = null;
  const result = streamText({
    model: resolved.model,
    system,
    prompt,
    maxOutputTokens: 1200,
    abortSignal,
    onError: ({ error }) => {
      streamError = error;
      logger.error(
        { err: error, provider: resolved.provider, model: resolved.modelId },
        "AI provider stream error",
      );
    },
  });

  let fullText = "";
  for await (const delta of result.textStream) {
    fullText += delta;
    onChunk(delta);
  }

  const wasAborted = Boolean(abortSignal?.aborted);
  if (!fullText.trim() && !wasAborted) {
    const detail = streamError instanceof Error ? ` (${streamError.message})` : "";
    throw new HttpError(
      502,
      `AI provider (${resolved.provider}/${resolved.modelId}) returned no output${detail}. Check your API key or try again.`,
    );
  }

  const latencyMs = Date.now() - started;

  // Off the request path: cache complete responses only + record AiInteraction telemetry.
  void (async () => {
    try {
      if (!wasAborted && !streamError && fullText.trim()) {
        await redis.set(key, fullText, "EX", CACHE_TTL_SEC);
      }
    } catch (err) {
      logger.warn({ err }, "AI cache write failed");
    }
    try {
      const usage = await result.usage;
      const inputTokens = usage.inputTokens ?? 0;
      const outputTokens = usage.outputTokens ?? 0;
      const costCents = estimateCostCents(resolved.modelId, inputTokens, outputTokens);
      await db.$transaction([
        db.aiInteraction.create({
          data: {
            userId,
            feature,
            promptVersion: version,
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
    } catch (err) {
      logger.warn({ err }, "AiInteraction telemetry failed");
    }
  })();

  return { cached: false, model: resolved.modelId, promptVersion: version };
}
