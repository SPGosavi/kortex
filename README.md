# Kortex

Upload a spreadsheet, get a working prediction model, and understand why it works,
without writing code.

> Work in progress. Architecture and decisions: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Repository layout

| Path | What |
|---|---|
| `apps/ml` | FastAPI service + Python BullMQ workers (recipes, profiling, AutoML) |
| `apps/bff` | Node backend-for-frontend (Express, BullMQ producers, SSE) |
| `apps/web` | Next.js frontend |
| `packages/*` | Shared TS packages (generated API client, queue contracts, types) |
| `scripts/dev` | Local development helpers |

## Prerequisites

- **Node.js 22+** and **pnpm 9** (`corepack enable`, or run commands as `corepack pnpm …`)
- **Python 3.11+** and **[uv](https://docs.astral.sh/uv/)**
- Postgres and Redis: **either** Docker **or** the Docker-free setup below

## Local setup

```powershell
cp .env.example .env      # then set BETTER_AUTH_SECRET (command in the file)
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
| **Postgres** | `pnpm dev:db` runs [PGlite](https://pglite.dev) (Postgres compiled to WebAssembly, installed with `pnpm install`), with data in `.data/pglite`. Use the PGlite `DATABASE_URL` from `.env.example` (it disables prepared statements, which PGlite's single shared session can't handle across restarts). Dev only. Alternatives: a free [Neon](https://neon.tech) database or a local Postgres 16. |
| **File storage** | Nothing to install. `STORAGE_DRIVER=local` (the default) saves files under `.data/storage/`. |

If PowerShell blocks the script, run it once with
`powershell -ExecutionPolicy Bypass -File scripts/dev/redis.ps1`.

## Running the stack

Five terminals (four with Docker, which covers the first two):

```powershell
./scripts/dev/redis.ps1                                       # 1. Redis
pnpm dev:db                                                   # 2. Postgres (PGlite)
pnpm --filter @kortex/bff db:migrate                          #    once, and after schema changes
cd apps/ml; uv run --env-file ../../.env python -m workers.main   # 3. Python workers
pnpm --filter @kortex/bff dev                                 # 4. BFF on :4000
pnpm --filter @kortex/web dev                                 # 5. Web app on http://localhost:3000
```

Open **http://localhost:3000** and click **Try it as a guest**. The web dev server forwards
`/api` to the BFF, so the browser sees one origin, exactly like production (ADR-005).

PGlite accepts one connection at a time: run `db:migrate` **before** starting the BFF (or
stop the BFF to migrate).

To call the BFF without the web app (`TRUSTED_ORIGINS` in `.env.example` allows
`http://localhost:4000`):

```powershell
$api = "http://localhost:4000/api"; $o = "Origin: http://localhost:4000"
curl.exe -c jar.txt -H $o -X POST "$api/auth/sign-in/anonymous"          # guest session cookie
$p = '{"name":"Demo"}' | curl.exe -b jar.txt -H $o -H "content-type: application/json" -d "@-" "$api/projects" | ConvertFrom-Json
curl.exe -b jar.txt -H $o -F "file=@dataset/Iris.csv" "$api/projects/$($p.id)/data-sources"   # PROFILING → READY
# POST $api/data-sources/:id/runs {"targetColumn":"Species"} → GET $api/runs/:id/events streams the leaderboard
```

Bull Board (queue dashboard) is at http://localhost:4000/api/admin/queues for emails in `ADMIN_EMAILS`.

### Web app

Next.js 16 (App Router) in `apps/web`, styled with plain CSS on design tokens
(`src/app/tokens.css`, built with the Hallmark design skill, theme "Console": graphite
panels, amber for what *you* act on, cool blue for what Kortex *measured*). Screens so far:

| Route | What |
|---|---|
| `/sign-in` | Try it as a guest, sign in, create an account, GitHub (when configured) |
| `/projects` | Your projects; the empty state opens a sample dataset in one click |
| `/projects/:id` | Connect: upload with live progress, or add a sample; data sources refresh while profiling |
| `/data-sources/:id` | Profile, Clean (AI-suggested + manual recipe timeline), Explore (heatmap & target plots), and Train |
| `/runs/:id` | Live SSE leaderboard, Compare (human-in-the-loop selection, feature importance, AI narration), Predict (single + batch CSV), and Export |

The **Simple / Learn** switch in the top bar changes how much each screen explains:
plain-word types and essentials in Simple, inferred dtypes, histograms, statistics and
confidence scores in Learn.

### Auth

[Better Auth](https://www.better-auth.com) runs inside the BFF at `/api/auth/*` (ADR-005):
email/password, GitHub (set `GITHUB_CLIENT_ID`/`GITHUB_CLIENT_SECRET`), and **guest
accounts** (`POST /api/auth/sign-in/anonymous`). A guest who signs up keeps their
projects. Sessions are first-party `HttpOnly` cookies, because web and API share one
origin. Every lookup is scoped to the signed-in user.

For scripted testing only, `DEV_AUTH=true` lets an `x-dev-user: <email>` header stand in
for a session (refused in production).

### BFF API (all under `/api`)

| Method & path | What |
|---|---|
| `/api/auth/*` | Better Auth: `sign-up/email`, `sign-in/email`, `sign-in/social`, `sign-in/anonymous`, `sign-out`, `get-session`, … |
| `GET /api/me` | Current user (`401` if signed out) |
| `GET /api/config` | Public: which sign-in methods are on (GitHub only when configured) |
| `GET/POST /api/projects` | List (with data source and run counts) / create projects |
| `GET /api/projects/:id` | One project |
| `GET /api/samples` | The sample datasets (Iris, laptop prices, Netflix) |
| `POST /api/projects/:id/samples` | Add a sample to a project: `{"sample":"iris"}`; it's profiled like an upload |
| `GET/POST /api/projects/:id/data-sources` | List / upload (`multipart`, field `file`; `.csv`/`.xlsx`/`.xls`). Upload streams to storage and queues profiling. |
| `GET /api/data-sources/:id` | Status (`PROFILING` → `READY`/`FAILED`), profile, leakage warnings |
| `POST /api/data-sources/:id/runs` | Start training: `targetColumn`, optional `problemType`, `primaryMetric`, `recipe`, `cvFolds`, `timeBudgetSec` |
| `GET /api/runs/:id` | Run + ranked candidates |
| `GET /api/runs/:id/events` | SSE progress. Resumable via `Last-Event-ID`; ends with a terminal event or `run.snapshot` |
| `POST /api/runs/:id/cancel` | Cancel a queued or running run |
| `POST /api/runs/:id/candidates/:cid/select` | Pick the model (human-in-the-loop) |

## Tests and checks

```powershell
cd apps/ml; uv run pytest                    # Python
pnpm --filter @kortex/bff test               # BFF (vitest)

# After changing apps/ml/workers/contracts.py:
cd apps/ml; uv run python -m scripts.export_contracts; cd ../..
pnpm --filter @kortex/contracts generate

# Cross-language queue smoke test (hello-world):
cd apps/ml; uv run python -m workers.hello_worker
pnpm --filter @kortex/bff hello --models 5 --delay 1 --cancel-after 3
```

Set `REDIS_URL` if Redis isn't on `redis://localhost:6379`.

## Deployment

One origin on one Oracle Cloud Always Free VM (ADR-005):

```
https://<domain>/        → Next.js
https://<domain>/api/*   → BFF (Express + Better Auth)
                           ↳ Redis · Postgres · Python workers (Docker network only)
```

[Caddy](https://caddyserver.com) (`infra/Caddyfile`) terminates HTTPS with automatic
Let's Encrypt certificates and routes by path. Only ports 80/443 are exposed.

```bash
docker compose -f docker-compose.prod.yml up -d --build
```
