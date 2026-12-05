import { describe, expect, it } from "vitest";

import { estimateCostCents, resolveModel } from "../src/ai/gateway.js";
import { buildPrompt, PROMPT_VERSIONS } from "../src/ai/prompts.js";
import { contentHash } from "../src/ai/service.js";
import { applySuggestionGuardrails } from "../src/ai/suggest.js";

describe("AI narration helpers", () => {
  it("builds versioned prompts tailored to Simple vs Learn mode", () => {
    const simple = buildPrompt("dataset", "simple", { filename: "iris.csv", row_count: 150 });
    const learn = buildPrompt("dataset", "learn", { filename: "iris.csv", row_count: 150 });
    expect(simple.version).toBe(PROMPT_VERSIONS.dataset);
    expect(simple.system).toContain("non-technical analyst");
    expect(learn.system).toContain("learning machine learning");
    expect(simple.prompt).toContain("iris.csv");
  });

  it("produces deterministic content hashes for caching", () => {
    const a = contentHash("results", "results@v1", "simple", { runId: "1", score: 0.91 });
    const b = contentHash("results", "results@v1", "simple", { runId: "1", score: 0.91 });
    const c = contentHash("results", "results@v1", "learn", { runId: "1", score: 0.91 });
    expect(a).toBe(b);
    expect(a).not.toBe(c);
  });

  it("estimates token cost in cents", () => {
    expect(estimateCostCents("gemini-2.0-flash", 1000, 500)).toBeGreaterThan(0);
    expect(estimateCostCents("llama-3.3-70b-versatile", 1000, 500)).toBeGreaterThan(0);
  });

  it("throws 503 when no provider API key is configured", () => {
    expect(() => resolveModel({ LLM_PROVIDER: "gemini" } as NodeJS.ProcessEnv)).toThrow(
      /not configured|isn't configured/i,
    );
  });

  it("enforces recipe suggestion guardrails (no target drop, <=30% drops, max steps)", () => {
    const columns = ["id", "a", "b", "c", "d", "e", "f", "g", "h", "churn"];
    // 10 columns -> max 3 drops (30%)
    const res = applySuggestionGuardrails({
      columns,
      targetColumn: "churn",
      rawSteps: [
        { op: "drop_columns", columns: ["churn"], reason: "Attempt to drop target" },
        { op: "drop_columns", columns: ["id", "a"], reason: "Drop ID and noisy column" },
        { op: "drop_columns", columns: ["b", "c"], reason: "Exceeds 30% drop limit" },
        { op: "impute", columns: ["d", "nonexistent"], strategy: "median", reason: "Fill missing d" },
        { op: "impute", columns: ["e"], strategy: "constant", reason: "Constant fill for e" },
      ],
    });
    expect(res.steps).toHaveLength(3);
    expect(res.steps[0].op).toBe("drop_columns");
    expect(res.steps[0].columns).toEqual(["id", "a"]);
    expect(res.steps[1].op).toBe("impute");
    expect(res.steps[1].columns).toEqual(["d"]);
    expect(res.steps[2].op).toBe("impute");
    expect(res.steps[2].fill_value).toBe("missing");
    expect(res.rejectedCount).toBe(2);
  });
});
