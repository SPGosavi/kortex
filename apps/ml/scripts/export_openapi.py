"""Export the FastAPI OpenAPI schema to packages/api-client/openapi.json."""

from __future__ import annotations

import json
from pathlib import Path

from api.main import app


def main() -> None:
    out = Path(__file__).resolve().parents[3] / "packages" / "api-client" / "openapi.json"
    out.write_text(json.dumps(app.openapi(), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
