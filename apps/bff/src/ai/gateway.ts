import { createGoogleGenerativeAI } from "@ai-sdk/google";
import { createGroq } from "@ai-sdk/groq";
import type { LanguageModel } from "ai";

import { HttpError } from "../http/errors.js";

export type LlmProvider = "gemini" | "groq";

export interface ResolvedModel {
  provider: LlmProvider;
  modelId: string;
  model: LanguageModel;
}

export function resolveModel(env: NodeJS.ProcessEnv = process.env): ResolvedModel {
  const preferred = (env.LLM_PROVIDER ?? "gemini").toLowerCase();
  const geminiKey = env.GEMINI_API_KEY?.trim();
  const groqKey = env.GROQ_API_KEY?.trim();

  if (preferred === "groq" && groqKey) {
    const groq = createGroq({ apiKey: groqKey });
    const modelId = env.GROQ_MODEL?.trim() || "openai/gpt-oss-120b";
    return { provider: "groq", modelId, model: groq(modelId) };
  }

  if (geminiKey) {
    const google = createGoogleGenerativeAI({ apiKey: geminiKey });
    const modelId = env.GEMINI_MODEL?.trim() || "gemini-3.8-flash";
    return { provider: "gemini", modelId, model: google(modelId) };
  }

  if (groqKey) {
    const groq = createGroq({ apiKey: groqKey });
    const modelId = env.GROQ_MODEL?.trim() || "openai/gpt-oss-120b";
    return { provider: "groq", modelId, model: groq(modelId) };
  }

  throw new HttpError(
    503,
    "AI narration isn't configured on this server (set GEMINI_API_KEY or GROQ_API_KEY in .env).",
  );
}

/** Rough per-million-token pricing in cents (flash/free-tier defaults). */
export function estimateCostCents(
  modelId: string,
  inputTokens: number,
  outputTokens: number,
): number {
  const isGroq = modelId.includes("llama") || modelId.includes("gpt-oss");
  const inPerM = isGroq ? 59 : 10; // cents per 1M input tokens
  const outPerM = isGroq ? 79 : 40; // cents per 1M output tokens
  const cents = (inputTokens * inPerM + outputTokens * outPerM) / 1_000_000;
  return Number(cents.toFixed(6));
}
