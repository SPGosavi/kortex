import { ContractError, QUEUES, parseContract } from "@kortex/contracts";
import { describe, expect, it } from "vitest";

import { isStreamId, isTerminalEvent } from "../src/queues/progress.js";

describe("contracts", () => {
  it("exposes queue names from the Python source of truth", () => {
    expect(QUEUES).toEqual({ profile: "kortex-profile", train: "kortex-train" });
  });

  it("accepts a valid TrainJob", () => {
    const job = parseContract("TrainJob", {
      run_id: "r1",
      storage_key: "datasets/d/x.csv",
      filename: "x.csv",
      target_column: "y",
      cv_folds: 5,
    });
    expect(job.run_id).toBe("r1");
  });

  it("rejects unknown fields and out-of-range values", () => {
    const bad = {
      run_id: "r1",
      storage_key: "k",
      filename: "x.csv",
      target_column: "y",
      cv_folds: 50,
      surprise: true,
    };
    expect(() => parseContract("TrainJob", bad)).toThrow(ContractError);
  });

  it("validates worker results", () => {
    expect(() =>
      parseContract("TrainResult", { run_id: "r1", outcome: "completed" }),
    ).toThrow(ContractError); // missing fields Python always emits
    const cancelled = {
      run_id: "r1",
      outcome: "cancelled",
      problem_type: null,
      primary_metric: null,
      recommended_model: null,
      feature_names: [],
      class_labels: null,
      candidates: [],
      feature_importance: [],
    };
    expect(parseContract("TrainResult", cancelled).outcome).toBe("cancelled");
  });
});

describe("progress helpers", () => {
  it.each([
    ["0", true],
    ["1795879499703-0", true],
    ["abc", false],
    ["1-2-3", false],
    ["", false],
  ])("isStreamId(%j) = %s", (id, ok) => expect(isStreamId(id)).toBe(ok));

  it("knows terminal events", () => {
    expect(isTerminalEvent("run.completed")).toBe(true);
    expect(isTerminalEvent("run.model_complete")).toBe(false);
  });
});
