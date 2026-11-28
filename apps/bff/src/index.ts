import { KortexMlClient } from "@kortex/api-client";

export function createMlClient(url = process.env.ML_SERVICE_URL ?? "http://localhost:8000") {
  return new KortexMlClient(url);
}
