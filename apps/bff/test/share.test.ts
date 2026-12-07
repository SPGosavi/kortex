import { EventEmitter } from "node:events";

import type { PrismaClient } from "@prisma/client";
import express, { type ErrorRequestHandler } from "express";
import type { Redis } from "ioredis";
import pino from "pino";
import { describe, expect, it, vi } from "vitest";

import { sessionAuth, type Auth } from "../src/auth/index.js";
import { HttpError } from "../src/http/errors.js";
import { apiRouter } from "../src/http/routes.js";
import type { Queues } from "../src/queues/queues.js";
import type { ObjectStore } from "../src/storage.js";

function makeTestApp(dbOverrides: Record<string, unknown> = {}) {
  const db = {
    user: {
      upsert: vi.fn(async ({ create }: { create: { email: string } }) => ({
        id: "user-1",
        email: create.email,
      })),
    },
    trainingRun: {
      findFirst: vi.fn(async () => null),
      findUnique: vi.fn(async () => null),
      update: vi.fn(async ({ data }: { data: { shareToken: string | null } }) => ({
        id: "run-1",
        shareToken: data.shareToken,
      })),
    },
    ...dbOverrides,
  } as unknown as PrismaClient;

  const auth = {
    api: { getSession: vi.fn(async () => null) },
  } as unknown as Auth;

  const app = express();
  app.use(sessionAuth(auth, db, true));
  app.use(
    "/api",
    apiRouter({
      db,
      queues: { profile: {}, train: {} } as unknown as Queues,
      store: {} as ObjectStore,
      redis: { ping: async () => "PONG" } as unknown as Redis,
      redisUrl: "redis://localhost:6379",
      logger: pino({ level: "silent" }),
      maxUploadBytes: 1024 * 1024,
      samplesDir: ".",
    }),
  );
  const errorHandler: ErrorRequestHandler = (err, _req, res, _next) => {
    if (err instanceof HttpError) {
      res.status(err.status).json({ error: err.message });
      return;
    }
    res.status(500).json({ error: "Internal server error" });
  };
  app.use(errorHandler);
  return app;
}

async function invoke(
  app: express.Express,
  method: string,
  url: string,
  headers: Record<string, string> = {},
): Promise<{ status: number; body: Record<string, unknown> }> {
  return new Promise((resolve, reject) => {
    const normalized = Object.fromEntries(
      Object.entries(headers).map(([k, v]) => [k.toLowerCase(), v]),
    );
    const req = new EventEmitter() as express.Request & EventEmitter;
    req.method = method.toUpperCase();
    req.url = url;
    req.originalUrl = url;
    req.headers = normalized;
    req.header = ((name: string) => normalized[name.toLowerCase()]) as express.Request["header"];

    const resHeaders = new Map<string, string>();
    let statusCode = 200;
    const chunks: Buffer[] = [];
    const res = new EventEmitter() as express.Response & EventEmitter;
    Object.defineProperty(res, "statusCode", {
      get: () => statusCode,
      set: (v: number) => {
        statusCode = v;
      },
    });
    res.locals = {};
    res.setHeader = (k: string, v: string | number | readonly string[]) => {
      resHeaders.set(k.toLowerCase(), Array.isArray(v) ? v.join(", ") : String(v));
      return res;
    };
    res.getHeader = (k: string) => resHeaders.get(k.toLowerCase());
    res.removeHeader = (k: string) => {
      resHeaders.delete(k.toLowerCase());
    };
    res.status = (code: number) => {
      statusCode = code;
      return res;
    };
    res.json = (data: unknown) => {
      resolve({ status: statusCode, body: (data ?? {}) as Record<string, unknown> });
      return res;
    };
    res.send = (data: unknown) => {
      const text = typeof data === "string" ? data : Buffer.concat(chunks).toString("utf8");
      try {
        resolve({ status: statusCode, body: JSON.parse(text) });
      } catch {
        resolve({ status: statusCode, body: { raw: text } });
      }
      return res;
    };
    res.end = (chunk?: unknown) => {
      if (chunk) chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk)));
      const text = Buffer.concat(chunks).toString("utf8");
      try {
        resolve({ status: statusCode, body: text ? JSON.parse(text) : {} });
      } catch {
        resolve({ status: statusCode, body: { raw: text } });
      }
      return res;
    };

    (app as unknown as (req: unknown, res: unknown, next: (err?: unknown) => void) => void)(
      req,
      res,
      (err?: unknown) => {
        if (err) reject(err);
      },
    );
  });
}

describe("shareable run links", () => {
  it("serves public demo run snapshot without auth", async () => {
    const app = makeTestApp();
    const res = await invoke(app, "GET", "/api/shared/demo");
    expect(res.status).toBe(200);
    expect(res.body.shareToken).toBe("demo");
    expect(res.body.targetColumn).toBe("Species");
    expect((res.body.candidates as unknown[]).length).toBeGreaterThan(0);
    expect((res.body.dataSource as { filename: string }).filename).toBe("Iris.csv");
  });

  it("rejects malformed or missing share tokens with 404", async () => {
    const app = makeTestApp();
    const bad = await invoke(app, "GET", "/api/shared/$$");
    expect(bad.status).toBe(404);
    const missing = await invoke(app, "GET", "/api/shared/nonexistent123");
    expect(missing.status).toBe(404);
  });

  it("requires authentication to mint or revoke a share link", async () => {
    const app = makeTestApp();
    const unauth = await invoke(app, "POST", "/api/runs/run-1/share");
    expect(unauth.status).toBe(401);
  });

  it("creates and revokes a share token for an owned completed run", async () => {
    const updateMock = vi.fn(async ({ data }: { data: { shareToken: string | null } }) => ({
      id: "run-1",
      shareToken: data.shareToken,
    }));
    const app = makeTestApp({
      trainingRun: {
        findFirst: vi.fn(async () => ({
          id: "run-1",
          status: "DONE",
          shareToken: null,
        })),
        findUnique: vi.fn(async () => null),
        update: updateMock,
      },
    });

    const created = await invoke(app, "POST", "/api/runs/run-1/share", {
      "x-dev-user": "tester@example.com",
    });
    expect(created.status).toBe(200);
    expect(created.body.shareToken).toMatch(/^[A-Za-z0-9_-]{8,}$/);
    expect(created.body.path).toBe(`/s/${created.body.shareToken}`);

    const revoked = await invoke(app, "DELETE", "/api/runs/run-1/share", {
      "x-dev-user": "tester@example.com",
    });
    expect(revoked.status).toBe(200);
    expect(revoked.body.ok).toBe(true);
    expect(updateMock).toHaveBeenLastCalledWith({
      where: { id: "run-1" },
      data: { shareToken: null },
    });
  });
});
