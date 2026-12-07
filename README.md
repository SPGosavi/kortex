<div align="center">

<h1>
  <img src="apps/web/src/app/icon.svg" width="42" height="42" alt="Kortex logo" valign="middle" />
  &nbsp;Kortex
</h1>

<p>
  <a href="https://github.com/SPGosavi/kortex/actions/workflows/ci.yml"><img src="https://github.com/SPGosavi/kortex/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Next.js-16%20App%20Router-000000?style=flat" alt="Next.js 16 App Router" />
  <img src="https://img.shields.io/badge/TypeScript-5.x-3178C6?style=flat" alt="TypeScript 5.x" />
  <img src="https://img.shields.io/badge/Backend-Express%205%20%2B%20Node%2022-339933?style=flat" alt="Express 5 + Node 22" />
  <img src="https://img.shields.io/badge/ML-FastAPI%20%2B%20scikit--learn-009688?style=flat" alt="FastAPI + scikit-learn" />
  <br />
  <img src="https://img.shields.io/badge/Database-PostgreSQL%20%2B%20Prisma-4169E1?style=flat" alt="PostgreSQL + Prisma" />
  <img src="https://img.shields.io/badge/Queue-BullMQ%20%2B%20Redis%20Streams-DC382D?style=flat" alt="BullMQ + Redis Streams" />
  <img src="https://img.shields.io/badge/AI-Groq%20%2B%20Gemini-F55036?style=flat" alt="Groq + Gemini" />
</p>

<h3>Human-in-the-Loop AutoML with Verifiable Recipes &amp; Live Cross-Validation</h3>

<p>
  Kortex bridges the gap between raw spreadsheets and production-ready ML models without hiding the work. Users upload a CSV, Excel sheet, or public web table, review leakage checks and AI-proposed cleaning steps, compare cross-validated models streaming live, and export a standalone runnable pipeline.
</p>

<p>
  <a href="https://kortex-omega.vercel.app"><strong>Live Demo</strong></a> ·
  <a href="https://kortex-omega.vercel.app/s/demo"><strong>Sample Run</strong></a> ·
  <a href="docs/ARCHITECTURE.md"><strong>Architecture</strong></a> ·
  <a href="docs/DECISIONS.md"><strong>ADRs</strong></a>
</p>

</div>

---

![Kortex System Architecture](docs/architecture.svg)

## Architecture Highlights

- **Three-tier split where each boundary earns its keep:** Next.js 16 (`apps/web`) handles rendering and proxies `/api/*` so browser sessions stay first-party `HttpOnly` cookies. Express 5 (`apps/bff`) handles streaming uploads, Better Auth, concurrent SSE progress fan-out, and LLM streaming. FastAPI + `scikit-learn` (`apps/ml`) runs profiling, recipe compilation, cross-validation, explainability, and codegen in Python.
- **Declarative cleaning recipes (`apps/ml/core/recipe/`):** Every cleaning or feature operation is a typed Pydantic discriminated union (`extra="forbid"`, zero `eval()`). `RESHAPE` steps run at train time; `TRANSFORM` steps compile into an `sklearn.pipeline.Pipeline` so training and inference share identical transforms.
- **Cross-language BullMQ + Redis Streams:** Node enqueues claim-check jobs (`storageKey`, `recipe`) onto `kortex-profile` and `kortex-train` via BullMQ. Python workers process jobs in `asyncio.to_thread` and publish `run.*` progress events to Redis Streams, giving resumable SSE via `Last-Event-ID`.
- **Safe GenAI + CV-verified Auto Feature Engineering:** LLM cleaning suggestions use structured JSON (`generateObject`), pass strict guardrails (max 12 steps, never drop target, max 30% column drops), and validate against Python `POST /recipe/validate`. Lightweight Auto Feature Engineering (`date_parts`, `log1p`, `ratio`) keeps candidate transforms only when k-fold CV improves.
- **Human-in-the-loop selection & zero-drift export:** AutoML evaluates all candidates, marks the top scorer as `Recommended`, lets you pick the model you want, mint read-only `/s/<token>` share links, score rows in-browser, or export `.joblib`, `predict.py`, `pipeline.ipynb`, and `Dockerfile`.
- **Free-tier production engineering:** Runs on Vercel Hobby + Render Free (`infra/Dockerfile.ml.slim` with `EMBED_WORKER=true`, `ML_N_JOBS=1`, `MAX_TRAIN_ROWS=15000`, and `/api/ping` + `wakeMlService()` cold-start pre-warming) + Neon Postgres + Redis Cloud + Supabase Storage.

Further design notes: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Repository layout

| Path | What |
|---|---|
| `apps/ml` | FastAPI service + Python BullMQ workers (recipes, profiling, AutoML, auto-features, URL table import) |
| `apps/bff` | Node backend-for-frontend (Express 5, Better Auth, BullMQ producers, SSE, AI gateway, Prisma) |
| `apps/web` | Next.js 16 frontend (App Router, Console design system, Framer Motion, Lucide) |
| `packages/*` | Shared TS packages (generated OpenAPI client, Pydantic-to-Ajv queue contracts, recipe types) |
| `infra` | Production Dockerfiles (`Dockerfile.ml.slim`, `Dockerfile.ml`, `Dockerfile.bff`, `Dockerfile.web`), Caddyfile |
| `scripts/dev` | Local development helpers |

## Web routes

| Route | What |
|---|---|
| `/` | Public showcase page with one-click Guest Live Demo, interactive Simple/Learn preview, and system diagram |
| `/s/:token` | Public read-only shared run page (recipe lineage, leaderboard, metrics, feature importance) |
| `/sign-in` | Try it as a guest, email/password, create an account, GitHub (when configured) |
| `/projects` | Your projects; the empty state opens a sample dataset in one click |
| `/projects/:id` | Connect: upload `.csv`/`.xlsx`/`.xls` with live progress, import a web URL table, or add a sample |
| `/data-sources/:id` | Profile, Clean (AI-suggested + CV-verified auto-features + manual timeline), Explore, and Train |
| `/runs/:id` | Live SSE leaderboard, Compare (human-in-the-loop selection, AI narration, share link), Predict, and Export |

The **Simple / Learn** switch in the header changes how much each screen explains: plain-word types and summaries in Simple, inferred dtypes, histograms, CV fold scores, and compiled `sklearn` step code in Learn.

## Prerequisites

- **Node.js 22+** and **pnpm 9** (`corepack enable`, or run commands as `corepack pnpm ...`)
- **Python 3.11+** and **[uv](https://docs.astral.sh/uv/)**
- Postgres and Redis: **either** Docker **or** the Docker-free setup below

## Local setup

```powershell
cp .env.example .env      # then set BETTER_AUTH_SECRET (command in the file)
pnpm install
cd apps/ml; uv sync --all-extras; cd ../..
```

### Option A: Docker

```powershell
docker compose up
```

### Option B: No Docker (Windows)

| Service | How |
|---|---|
| **Redis** | `./scripts/dev/redis.ps1` (downloads a portable Windows build into `.devtools/` with `maxmemory-policy noeviction`). On macOS/Linux, use `brew install redis` / `apt install redis-server`. |
| **Postgres** | `pnpm dev:db` runs [PGlite](https://pglite.dev) in `.data/pglite`. Alternatively point `DATABASE_URL` at Neon or local Postgres 16. |
| **File storage** | `STORAGE_DRIVER=local` (default) writes files under `.data/storage/`. |

## Running locally

```powershell
./scripts/dev/redis.ps1                                       # 1. Redis
pnpm dev:db                                                   # 2. Postgres (PGlite)
pnpm --filter @kortex/bff db:migrate                          #    once, and after schema changes
cd apps/ml; uv run --env-file ../../.env python -m workers.main   # 3. Python workers
pnpm --filter @kortex/bff dev                                 # 4. BFF on :4000
pnpm --filter @kortex/web dev                                 # 5. Web app on http://localhost:3000
```

Open **http://localhost:3000** and click **Launch live demo (Guest)**.

## Tests and checks

```powershell
cd apps/ml; uv run ruff check .; uv run pytest -v   # Python lint + unit tests
pnpm --filter @kortex/bff test                       # BFF vitest suite
pnpm --filter @kortex/bff typecheck                  # BFF TypeScript check
pnpm --filter @kortex/web typecheck                  # Web TypeScript check

# After changing apps/ml/workers/contracts.py:
cd apps/ml; uv run python -m scripts.export_contracts; cd ../..
pnpm --filter @kortex/contracts generate
```

## Production self-hosting (Docker + Caddy)

```bash
cp .env.example .env
# Set BETTER_AUTH_SECRET, PUBLIC_URL=https://your-domain, KORTEX_DOMAIN=your-domain,
# and GROQ_API_KEY or GEMINI_API_KEY
docker compose -f docker-compose.prod.yml up -d --build
```
