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
  - Long-running training jobs can run in RQ workers without coupling to request-response lifecycles. *(Superseded by ADR-004: Python workers use BullMQ.)*

---

## ADR-002: Separate Node.js BFF (Express 5 + BullMQ) for Realtime & Orchestration

- **Status:** Accepted (2026-11-28)
- **Context:** Kortex needs streaming multipart file uploads to S3/R2, hundreds of concurrent long-lived SSE connections for live leaderboard updates, multi-step job orchestration, and token-by-token LLM streaming.
- **Decision:** Introduce a TypeScript Node.js Backend-for-Frontend (`apps/bff`) using Express 5, BullMQ, Redis pub/sub, and Auth.js, leaving Python (`apps/ml`) dedicated to compute. *(Auth.js replaced by Better Auth, see ADR-005.)*
- **Consequences:**
  - `model.fit()` in Python holds the GIL; isolating SSE fan-out, streaming uploads, and LLM proxying in Node prevents compute jobs from stalling realtime connections.
  - BullMQ provides retries, backoff, dead-letter queues, and resumable `Last-Event-ID` SSE replay via Redis. *(Refined by ADR-004: progress moves from pub/sub to Redis Streams, and BullMQ is shared with Python.)*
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

---

## ADR-004: BullMQ (Node + Python) for Jobs, Redis Streams for Progress; Kafka Deferred to an Optional Event Log

- **Status:** Accepted (2026-11-28). Supersedes the RQ part of ADR-001 and the Redis pub/sub part of ADR-002.
- **Context:**
  - ADR-001 and ADR-002 implied two queue systems that can't share jobs: BullMQ in Node and RQ in Python. Progress went over Redis pub/sub plus a separate replay list (`workers/train_worker.py`).
  - Kafka was evaluated as a single replacement for all three. Kortex's background work is a job-queue problem: run a task, retry it with backoff, dedupe it, cancel it, and report its progress. Kafka is an event log. Using it as the job queue meant hand-building retries, a dead-letter queue, a transactional outbox, and partition pause/resume to survive training runs longer than `max.poll.interval.ms`. It also added a ~1 GB broker that is hard to host for $0.
  - BullMQ now has an official Python package (`bullmq` on PyPI), so Node and Python can share one queue system.
- **Decision:**
  - **Jobs:** BullMQ queues `profile` and `train`, produced by the BFF (`FlowProducer` for profile → train) and consumed by Python `bullmq` Workers. `jobId = runId` for dedupe; retries via `attempts` + exponential backoff; failed jobs are kept and act as the dead-letter queue (inspected in Bull Board).
  - **Progress:** one Redis Stream per run (`kortex:run:{runId}:events`, `MAXLEN ~ 1000`, 24h expiry). Workers `XADD`; the BFF `XREAD`s and fans out over SSE. The Stream entry ID is the SSE `Last-Event-ID`, so resuming is a single `XREAD` from that ID.
  - **Cancellation:** the BFF sets `kortex:run:{runId}:cancel`; the worker checks it between models.
  - **Consistency:** commit the `TrainingRun` row (`QUEUED`) first, then enqueue. A periodic reconciler re-enqueues stale `QUEUED` runs, which is safe because of `jobId` dedupe. No outbox in the core product.
  - **Redis** runs with `maxmemory-policy noeviction`, with the cache in a separate DB or prefix.
  - **Kafka** is used only in optional Phase 10 as an event log (outbox → Kafka → independent consumers for model stats, AI cost, and audit), and must never be on the critical path. It will get its own ADR (ADR-005) if built.
  - **RQ and Redis pub/sub are dropped.**
- **Consequences:**
  - One queue technology across both languages, with retries, backoff, dedupe, and a dashboard out of the box. Less custom infrastructure to build and test.
  - Redis becomes critical infrastructure (queues + progress), not just a cache. It must not evict keys, and it must not be exposed publicly.
  - **Stalled-job risk:** the Python worker is asyncio, so a `.fit()` that blocks the event loop stops lock renewal. BullMQ then marks the job stalled and another worker re-runs it. Training must run in `asyncio.to_thread` or a process pool, with a sensible `lockDuration` and an idempotent `QUEUED` status check before starting.
  - The Python `bullmq` port is less mature than the Node one. It will be validated with a cross-language hello-world before Phase 2 work starts. *Fallback:* keep BullMQ in Node and hand jobs to RQ through a small FastAPI enqueue endpoint.
  - BullMQ workers poll Redis even when idle, which can exhaust request-metered free Redis tiers. Self-hosted Redis (the $0 deployment plan) avoids this.
  - `workers/train_worker.py` changes: `_publish_event` is replaced by an injected `ProgressPublisher` (Redis Streams implementation + in-memory fake for tests), and job input becomes a claim-check (`dataset_id`, `storage_key`, `recipe_version`) instead of an in-memory DataFrame. `pyproject.toml` drops `rq` and adds `bullmq`.
- **Amendment (2026-11-28, Phase 2 implementation):**
  - **The BFF is the only writer to Postgres.** Python workers read inputs from object storage, stream progress to Redis, and return a contract (`ProfileResult` / `TrainResult`, defined in `apps/ml/workers/contracts.py`) as the BullMQ job's return value. The BFF persists it on the `completed` event. A reconciler (every `RECONCILE_INTERVAL_MS`) applies results whose event was missed and re-enqueues rows committed while Redis was down. This replaces the "worker checks `TrainingRun.status`" idea: idempotency comes from `jobId` dedupe plus conditional writes (`updateMany … where status in (QUEUED, RUNNING)`).
  - **Contracts are generated, not hand-written:** Pydantic → `packages/contracts/schema/contracts.schema.json` → TS types (`json-schema-to-typescript`) + runtime validation (Ajv) on both enqueue and result. A Python test and a CI step fail on drift.
  - **No FlowProducer:** profiling is enqueued at upload, and starting a run requires the data source to be `READY` (409 otherwise), so there's no parent/child dependency to express.
  - Bad input (invalid payload, missing file, unknown target column) raises BullMQ's `UnrecoverableError`, so it fails once instead of burning retries.

---

## ADR-005: Better Auth in the BFF, Web + API on One Origin (Oracle VM behind Caddy)

- **Status:** Accepted (2026-11-28). Supersedes the Auth.js and Vercel parts of ADR-002 and the plan's "Vercel for web" deployment.
- **Context:**
  - Auth.js, the original choice, now announces that it *"is now part of Better Auth"* and points new projects to a migration guide. Starting on it means building on a library its maintainers are moving away from.
  - Clerk requires *"a domain you own"* for production instances, which breaks the $0 budget.
  - With web on Vercel (`*.vercel.app`) and the API on the Oracle VM (`*.duckdns.org`), every request is cross-site. Cookie sessions then need `SameSite=None`, which Safari blocks by default, or bearer tokens held in JavaScript plus CORS, plus a workaround for `EventSource`, which can't send an `Authorization` header. The author already shipped that pattern (Vercel + Render, token auth) in a previous project; this one deliberately tries the other approach.
- **Decision:**
  - **Better Auth**, mounted inside the Express BFF at `/api/auth/*` (Prisma adapter, same Postgres). Enabled: email/password, GitHub OAuth (when `GITHUB_CLIENT_ID`/`SECRET` are set), and the **anonymous plugin** for "Try it as a guest". When a guest signs up, `onLinkAccount` moves their projects to the new account.
  - **One origin.** Production: Caddy on the Oracle VM serves `https://<domain>/` → Next.js and `https://<domain>/api/*` → BFF (`infra/Caddyfile`). Development: the Next.js dev server proxies `/api` to the BFF. Every BFF route lives under `/api`.
  - **Sessions are first-party, `HttpOnly`, `SameSite=Lax` cookies.** There's no CORS and there are no tokens in JavaScript. SSE uses the same cookie.
  - **CSRF:** `SameSite=Lax`, plus `sameOriginWrites`, which rejects state-changing requests whose `Origin` isn't `PUBLIC_URL` or `TRUSTED_ORIGINS`. Better Auth also checks `Origin` on its own endpoints.
  - **Rate limiting** reads the client IP from `X-Forwarded-For`. That's safe only because the BFF is reachable solely through Caddy, which overwrites the header for untrusted clients.
  - The dev stub survives as an opt-in testing shortcut (`DEV_AUTH=true` + `x-dev-user` header). `loadConfig` refuses it in production, and also refuses a non-https `PUBLIC_URL` there.
  - The request logger redacts `cookie`, `authorization`, `x-dev-user`, and `set-cookie`.
- **Consequences:**
  - The simplest auth model possible: cookies just work in every browser, including Safari.
  - Live progress and 100 MB uploads go straight from Caddy to the BFF, with no serverless proxy limits in between. Verified end to end through Caddy: guest sign-in → upload → profile → train, with SSE events arriving as they happen.
  - The VM hosts the web app too (roughly 300 MB more RAM out of 12 GB). Vercel's preview deploys and global CDN are given up. Vercel can still host previews later, pointed at a staging API.
  - Users live in the existing `User` table (Better Auth's fields were added: `emailVerified`, `image`, `isAnonymous`, plus `Session`, `Account`, and `Verification` tables in migration `0003_better_auth`). The Better Auth CLI wants to `@@map` tables to lowercase names; those lines are removed so existing tables aren't renamed.
  - Guests can start training runs, so per-user quotas (Phase 2 "rate limiting & quotas") matter more before going public.
