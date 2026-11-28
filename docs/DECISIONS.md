# Kortex Architecture Decision Records (ADRs)

This log documents the key architectural decisions made while turning the legacy Django AutoML prototype into **Kortex**.

---

## ADR-001: FastAPI + Framework-Free `core/` over Django

- **Status:** Accepted (2026-11-28)
- **Context:** The legacy prototype concentrated HTTP handling, pandas cleaning, scikit-learn training, Plotly JSON serialization, and zip/script codegen inside a single 1,099-line `app/views.py` coupled to Django ORM models.
- **Decision:** Extract all ML, profiling, recipe, and AutoML logic into pure, framework-free Python modules under `apps/ml/core/`, and expose them through a thin FastAPI layer (`apps/ml/api/`) with Pydantic schemas.
- **Consequences:**
  - `core/` is unit-tested directly with `pytest` without booting a web server or database.
  - FastAPI emits an OpenAPI schema from Pydantic models, which generates the typed TypeScript client in `packages/api-client`.
  - Long-running training jobs can run in RQ workers without coupling to request-response lifecycles.

---

## ADR-002: Separate Node.js BFF (Express 5 + BullMQ) for Realtime & Orchestration

- **Status:** Accepted (2026-11-28)
- **Context:** Kortex needs streaming multipart file uploads to S3/R2, hundreds of concurrent long-lived SSE connections for live leaderboard updates, multi-step job orchestration, and token-by-token LLM streaming.
- **Decision:** Introduce a TypeScript Node.js Backend-for-Frontend (`apps/bff`) using Express 5, BullMQ, Redis pub/sub, and Auth.js, leaving Python (`apps/ml`) dedicated to compute.
- **Consequences:**
  - `model.fit()` in Python holds the GIL; isolating SSE fan-out, streaming uploads, and LLM proxying in Node prevents compute jobs from stalling realtime connections.
  - BullMQ provides retries, backoff, dead-letter queues, and resumable `Last-Event-ID` SSE replay via Redis.
  - *Fallback:* If deployment simplicity becomes a higher priority, Node BFF routes can be collapsed into Next.js route handlers while keeping the Python ML service separate.

---

## ADR-003: Declarative Cleaning Recipes over Mutated DataFrames

- **Status:** Accepted (2026-11-28)
- **Context:** The legacy app serialized entire mutated DataFrames into a SQLite `TextField` (bloating `db.sqlite3` to 39 MB for 92 rows), used `eval()` on stored strings, and trained on the raw uploaded file — silently discarding the user's cleaning steps.
- **Decision:** Represent all data cleaning and feature engineering as an ordered, versioned JSON `Recipe` (`apps/ml/core/recipe/schema.py`) with `extra="forbid"`, strict `Stage` separation (`RESHAPE` vs `TRANSFORM`), and compilation into an `sklearn.pipeline.Pipeline` (`compiler.py`).
- **Consequences:**
  - Database rows store ~1–3 KB of JSON instead of pickled DataFrames; raw files live in S3/MinIO.
  - Training and inference share the exact same compiled pipeline, eliminating train/serve skew and per-fold leakage.
  - AI suggestions emit allowlisted recipe steps (never executable Python), making every proposal reviewable, diffable, undoable, and deterministically exportable to `.py` / `.ipynb`.
