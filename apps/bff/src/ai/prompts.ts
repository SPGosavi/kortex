export type AiFeature = "dataset" | "chart" | "results" | "learn";
export type AiMode = "simple" | "learn";

export const PROMPT_VERSIONS: Record<AiFeature, string> = {
  dataset: "dataset@v1",
  chart: "chart@v1",
  results: "results@v1",
  learn: "learn@v1",
};

const TONE: Record<AiMode, string> = {
  simple:
    "Write in plain, everyday English for a non-technical analyst. Avoid jargon, skip formulas, and keep it to 3-5 short sentences.",
  learn:
    "Write for a curious student learning machine learning. Explain the 'why' behind the numbers and mention relevant ML concepts clearly in 4-6 sentences.",
};

const GUARD =
  "Only cite columns, numbers, and model names present in the JSON context. Never invent values. Do not use em dashes.";

export function buildPrompt(
  feature: AiFeature,
  mode: AiMode,
  context: Record<string, unknown>,
): { system: string; prompt: string; version: string } {
  const version = PROMPT_VERSIONS[feature];
  const system = `You are Kortex, a concise tabular machine-learning assistant. ${TONE[mode]} ${GUARD}`;
  const json = JSON.stringify(context);

  switch (feature) {
    case "dataset":
      return {
        version,
        system,
        prompt: `Summarize this dataset profile: what the data looks like, the best column to predict (if any), and any data quality or leakage warnings to watch out for.\n\nContext:\n${json}`,
      };
    case "chart":
      return {
        version,
        system,
        prompt: `Explain what this visualization shows, highlighting the strongest patterns or relationships and what they mean for modeling.\n\nContext:\n${json}`,
      };
    case "results":
      return {
        version,
        system,
        prompt: `Narrate these training results: explain which model performed best, how it compared to the others, and which features mattered most.\n\nContext:\n${json}`,
      };
    case "learn":
      return {
        version,
        system,
        prompt: `Answer the user's question in the context of their specific dataset and training run.\n\nContext:\n${json}`,
      };
  }
}
