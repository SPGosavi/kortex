# Kortex

Upload a spreadsheet, get a working prediction model, and understand why it works,
without writing code.

> Work in progress. Architecture and decisions: [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Repository layout

| Path | What |
|---|---|
| `apps/ml` | FastAPI service + Python BullMQ workers (recipes, profiling, AutoML) |
| `apps/bff` | Node backend-for-frontend (Express, BullMQ producers, SSE) |
| `apps/web` | Next.js frontend |
| `packages/*` | Shared TS packages (generated API client, types) |
| `scripts/dev` | Local development helpers |

## Prerequisites

- **Node.js 20+** and **pnpm 9** (`corepack enable`, or run commands as `corepack pnpm …`)
- **Python 3.11+** and **[uv](https://docs.astral.sh/uv/)**
- Postgres and Redis: **either** Docker **or** the Docker-free setup below

## Local setup

```powershell
cp .env.example .env
pnpm install
cd apps/ml; uv sync --all-extras; cd ../..
```

The app code (`uv`, `pnpm`) always runs directly on your machine. Docker, if you use it,
only runs Postgres, Redis, and MinIO.

### Option A: Docker

Needs Docker Desktop (about 3–6 GB of disk, 2–4 GB of RAM while running).

```powershell
docker compose up
```

### Option B: no Docker (Windows, under 0.5 GB)

| Service | How |
|---|---|
| **Redis** | `./scripts/dev/redis.ps1`. Downloads a ~15 MB Windows build into `.devtools/` on first run and starts it with the settings BullMQ needs. It's a community build ([redis-windows](https://github.com/redis-windows/redis-windows)), fine for development. On macOS/Linux, use `brew install redis` / `apt install redis-server` and set `maxmemory-policy noeviction`. |
| **Postgres** | A free [Neon](https://neon.tech) database: paste its connection string into `DATABASE_URL`. Or install Postgres 16 locally. |
| **File storage** | Nothing to install. `STORAGE_DRIVER=local` (the default) saves files under `.data/storage/`. |

If PowerShell blocks the script, run it once with
`powershell -ExecutionPolicy Bypass -File scripts/dev/redis.ps1`.

## Running things

```powershell
# Python tests
cd apps/ml; uv run pytest

# ML API (http://localhost:8000/docs)
cd apps/ml; uv run uvicorn api.main:app --reload

# Cross-language queue check: Python worker in one terminal…
cd apps/ml; uv run python -m workers.hello_worker
# …Node producer in another. Prints the run's progress events as they stream back.
pnpm --filter @kortex/bff hello --models 5 --delay 1 --cancel-after 3
```

Set `REDIS_URL` if Redis isn't on `redis://localhost:6379`.

## Deployment

- **Web:** Vercel (builds Next.js from the repo; no Docker involved).
- **Everything else:** one Oracle Cloud Always Free VM running `docker-compose.yml`.
- **Fallback:** local-only plus a demo video.
