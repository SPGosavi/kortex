"""Export queue job contracts to packages/contracts/schema/contracts.schema.json.

The TS side generates types from this file (``pnpm --filter @kortex/contracts generate``)
and validates payloads against it at runtime. Run after changing workers/contracts.py:

    uv run python -m scripts.export_contracts
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic.json_schema import models_json_schema

from workers.contracts import CONTRACTS, PROFILE_QUEUE, TRAIN_QUEUE

OUT = Path(__file__).resolve().parents[3] / "packages" / "contracts" / "schema" / "contracts.schema.json"


def _strip_property_titles(node: Any) -> Any:
    """Drop Pydantic's per-field titles so TS codegen inlines types instead of
    emitting an alias per field (``RunId``, ``Filename1``, ...)."""
    if isinstance(node, dict):
        out = {k: _strip_property_titles(v) for k, v in node.items()}
        if isinstance(out.get("properties"), dict):
            for prop in out["properties"].values():
                if isinstance(prop, dict):
                    prop.pop("title", None)
        return out
    if isinstance(node, list):
        return [_strip_property_titles(v) for v in node]
    return node


def build_schema() -> dict[str, Any]:
    # Jobs use validation mode (defaulted fields are optional for the producer);
    # results use serialization mode (Python always emits every field).
    _, defs = models_json_schema(
        [
            (model, "serialization" if name.endswith("Result") else "validation")
            for name, model in CONTRACTS.items()
        ],
        ref_template="#/$defs/{model}",
    )
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://kortex.dev/contracts.schema.json",
        "title": "KortexContracts",
        "description": "Generated from apps/ml/workers/contracts.py. Do not edit by hand.",
        "x-queues": {"profile": PROFILE_QUEUE, "train": TRAIN_QUEUE},
        # Root properties exist only so TS codegen emits a type per contract.
        "type": "object",
        "properties": {name: {"$ref": f"#/$defs/{name}"} for name in CONTRACTS},
        "$defs": _strip_property_titles(defs["$defs"]),
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build_schema(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
