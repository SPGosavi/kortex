import type { NextFunction, Request, Response } from "express";
import { describe, expect, it } from "vitest";

import { sameOriginWrites } from "../src/auth/index.js";
import { loadConfig } from "../src/config.js";
import { HttpError } from "../src/http/errors.js";

const run = (method: string, origin?: string) => {
  const mw = sameOriginWrites(["https://kortex.example.com"]);
  const req = { method, header: (n: string) => (n === "origin" ? origin : undefined) } as Request;
  let passed = false;
  const next: NextFunction = () => {
    passed = true;
  };
  try {
    mw(req, {} as Response, next);
  } catch (err) {
    return err;
  }
  return passed;
};

describe("sameOriginWrites (CSRF)", () => {
  it("allows reads from anywhere", () => {
    expect(run("GET", "https://evil.example")).toBe(true);
  });
  it("allows writes from our origin", () => {
    expect(run("POST", "https://kortex.example.com")).toBe(true);
  });
  it("allows writes without an Origin (non-browser clients carry no cookies)", () => {
    expect(run("DELETE")).toBe(true);
  });
  it("rejects writes from other origins", () => {
    const err = run("POST", "https://evil.example");
    expect(err).toBeInstanceOf(HttpError);
    expect((err as HttpError).status).toBe(403);
  });
});

describe("loadConfig", () => {
  const base = {
    DATABASE_URL: "postgresql://x",
    BETTER_AUTH_SECRET: "x".repeat(32),
  } as NodeJS.ProcessEnv;

  it("derives allowed origins from PUBLIC_URL + TRUSTED_ORIGINS", () => {
    const c = loadConfig({ ...base, PUBLIC_URL: "http://localhost:3000/", TRUSTED_ORIGINS: "http://localhost:4000" });
    expect(c.allowedOrigins).toEqual(["http://localhost:3000", "http://localhost:4000"]);
    expect(c.github).toBeUndefined();
  });

  it("requires a long secret", () => {
    expect(() => loadConfig({ ...base, BETTER_AUTH_SECRET: "short" })).toThrow();
  });

  it("refuses DEV_AUTH and plain http in production", () => {
    const prod = { ...base, NODE_ENV: "production", PUBLIC_URL: "https://kortex.example.com" };
    expect(() => loadConfig(prod as NodeJS.ProcessEnv)).not.toThrow();
    expect(() => loadConfig({ ...prod, DEV_AUTH: "true" } as NodeJS.ProcessEnv)).toThrow(/DEV_AUTH/);
    expect(() =>
      loadConfig({ ...prod, PUBLIC_URL: "http://kortex.example.com" } as NodeJS.ProcessEnv),
    ).toThrow(/https/);
  });

  it("enables GitHub only when both id and secret are set", () => {
    expect(loadConfig({ ...base, GITHUB_CLIENT_ID: "id" }).github).toBeUndefined();
    expect(
      loadConfig({ ...base, GITHUB_CLIENT_ID: "id", GITHUB_CLIENT_SECRET: "s" }).github,
    ).toEqual({ clientId: "id", clientSecret: "s" });
  });
});
