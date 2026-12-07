# Kortex

**Live Demo:** [https://kortex-omega.vercel.app](https://kortex-omega.vercel.app) · **Sample Run:** [https://kortex-omega.vercel.app/s/demo](https://kortex-omega.vercel.app/s/demo)

Upload a spreadsheet (or import an HTML table from a public URL), inspect what is in it, review every cleaning and feature step, train multiple cross-validated models, choose the winner yourself, and export a runnable package.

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
