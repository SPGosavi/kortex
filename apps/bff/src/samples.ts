import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

/**
 * One-click sample datasets (Plan Phase 3, Connect): a guest can try Kortex
 * without hunting for a CSV. Files ship in the repo's `dataset/` folder
 * (override with SAMPLES_DIR in a container).
 */
export interface Sample {
  id: string;
  name: string;
  file: string;
  /** What the data is and what you'd predict, in one line. */
  description: string;
  suggestedTarget: string;
}

export const SAMPLES: Sample[] = [
  {
    id: "iris",
    name: "Iris flowers",
    file: "Iris.csv",
    description: "Petal and sepal measurements. Predict the species.",
    suggestedTarget: "Species",
  },
  {
    id: "laptop-prices",
    name: "Laptop prices",
    file: "laptop_prices.csv",
    description: "Specs and prices of laptops. Predict the price.",
    suggestedTarget: "Price ($)",
  },
  {
    id: "netflix",
    name: "Netflix titles",
    file: "netflix1.csv",
    description: "Films and shows with ratings and genres. Predict movie or TV show.",
    suggestedTarget: "type",
  },
];

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
export const DEFAULT_SAMPLES_DIR = path.join(REPO_ROOT, "dataset");

export function findSample(id: string): Sample | undefined {
  return SAMPLES.find((s) => s.id === id);
}

export async function listSamples(dir: string) {
  return Promise.all(
    SAMPLES.map(async (s) => {
      const sizeBytes = await stat(path.join(dir, s.file)).then(
        (st) => st.size,
        () => null,
      );
      return { id: s.id, name: s.name, description: s.description, suggestedTarget: s.suggestedTarget, filename: s.file, sizeBytes, available: sizeBytes !== null };
    }),
  );
}

export function openSample(dir: string, sample: Sample) {
  return createReadStream(path.join(dir, sample.file));
}
