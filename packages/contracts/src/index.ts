import Ajv2020 from "ajv/dist/2020.js";

import schema from "../schema/contracts.schema.json" with { type: "json" };
import type { KortexContracts } from "./types.js";

export type * from "./types.js";

export type ContractName = keyof KortexContracts;
export type Contract<K extends ContractName> = NonNullable<KortexContracts[K]>;

/** BullMQ queue names, defined in apps/ml/workers/contracts.py. */
export const QUEUES = schema["x-queues"] as { profile: string; train: string };

export class ContractError extends Error {
  constructor(
    readonly contract: ContractName,
    readonly issues: string[],
  ) {
    super(`Invalid ${contract}: ${issues.join("; ")}`);
    this.name = "ContractError";
  }
}

const ajv = new Ajv2020({ allErrors: true });
ajv.addKeyword("x-queues");
ajv.addSchema(schema);

/** Validate `data` against a contract; throws `ContractError` if it doesn't match. */
export function parseContract<K extends ContractName>(name: K, data: unknown): Contract<K> {
  const validate = ajv.getSchema(`${schema.$id}#/$defs/${name}`);
  if (!validate) throw new Error(`Unknown contract: ${name}`);
  if (!validate(data)) {
    throw new ContractError(
      name,
      (validate.errors ?? []).map((e) => `${e.instancePath || "/"} ${e.message ?? "invalid"}`),
    );
  }
  return data as Contract<K>;
}
