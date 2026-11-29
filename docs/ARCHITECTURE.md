# Kortex Architecture

> Upload a spreadsheet, get a working prediction model, and understand why it works, without writing code.

## System Topology

```mermaid
flowchart LR
  Browser["Browser (Next.js 16)"] -->|"/ & /api/*"| Caddy["Caddy Edge (80/443)"]
  Caddy -->|"/"| Web["Next.js App (:3000)"]
  Caddy -->|"/api/*"| BFF["Node BFF — Express 5 (:4000)"]
  BFF -->|"Metadata & Auth"| PG["Postgres (Prisma)"]
  BFF -->|"BullMQ + Streams + AI Cache"| Redis["Redis 7 (noeviction)"]
  BFF -->|"Dataset & Model Bytes"| Store["Object Store (.data/storage)"]
  BFF -->|"Sync HTTP (/predict, /export, /dataset/*)"| ML["FastAPI ML (:8000)"]
  BFF -->|"Streaming LLM / JSON Schema"| LLM["Gemini / Groq (Vercel AI SDK)"]
  Redis -->|"kortex-profile / kortex-train"| Worker["Python BullMQ Workers"]
  Worker -->|"Read CSV/Excel, Write .joblib"| Store
  Worker -->|"run.* Stream Events"| Redis
```

## Service Boundaries

| Service | Responsibility | Why it is separate |
|---|---|---|
| **Web (`apps/web`)** | Next.js 16 App Router, Console design system, Simple/Learn toggle | Owns UI rendering and client state; proxies `/api/*` in dev to match Caddy's single-origin setup (ADR-005). |
| **BFF (`apps/bff`)** | Better Auth sessions, `busboy` streaming uploads, BullMQ producers, SSE fan-out, AI gateway, Prisma DB writer | Node handles concurrent SSE connections, streaming uploads, and LLM token streaming without GIL contention. Single writer to Postgres. |
| **ML API (`apps/ml/api`)** | Thin FastAPI routers over `core/` for `/predict`, `/export`, `/sheets`, `/dataset/preview`, `/dataset/explore`, `/recipe/validate` | Keeps pandas/scikit-learn/LightGBM/XGBoost in Python. |
| **ML Workers (`apps/ml/workers`)** | Python `bullmq` workers for `kortex-profile` and `kortex-train` | Runs CPU-bound profiling and k-fold CV training in `asyncio.to_thread`, publishing progress to Redis Streams. |

## Core Guarantees

1. **Declarative Cleaning Recipes (`apps/ml/core/recipe/`)**
   - Every cleaning/feature step is a Pydantic discriminated union (`extra="forbid"`, no `eval()`).
   - `RESHAPE` steps run at train time; `TRANSFORM` steps compile into an `sklearn.pipeline.Pipeline` so training and inference apply identical transforms.
2. **Safe GenAI (`apps/bff/src/ai/`)**
   - Narration endpoints stream token-by-token and cache by SHA-256 content hash in Redis.
   - AI cleaning suggestions use structured JSON output (`generateObject`), pass through `applySuggestionGuardrails` (max 12 steps, never drop target, max 30% column drops, allowlisted ops only), and are validated against Python `POST /recipe/validate` before ever reaching the UI as pending steps.
3. **Human-in-the-Loop Selection**
   - AutoML trains and cross-validates all candidate models, marks the top scorer as `Recommended`, and lets the user explicitly select which model to deploy, predict with, or export.
4. **Single-Origin Production Edge (ADR-005)**
   - `docker-compose.prod.yml` publishes only Caddy (`80/443`). Postgres, Redis, ML API, ML Workers, BFF, and Web remain on the private Docker network.

## Production Deployment

```bash
cp .env.example .env
# Set BETTER_AUTH_SECRET, PUBLIC_URL=https://your-domain, KORTEX_DOMAIN=your-domain,
# and GEMINI_API_KEY or GROQ_API_KEY
docker compose -f docker-compose.prod.yml up -d --build
```
