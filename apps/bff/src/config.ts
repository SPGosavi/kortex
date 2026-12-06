import { z } from "zod";

const csv = z
  .string()
  .default("")
  .transform((v) =>
    v
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean),
  );

const EnvSchema = z
  .object({
    NODE_ENV: z.enum(["development", "test", "production"]).default("development"),
    PORT: z.coerce.number().int().positive().default(4000),
    DATABASE_URL: z.string().min(1),
    REDIS_URL: z.string().default("redis://localhost:6379"),
    STORAGE_DRIVER: z.enum(["local", "s3"]).default("local"),
    LOCAL_STORAGE_DIR: z.string().optional(),
    S3_ENDPOINT: z.string().optional(),
    S3_ACCESS_KEY: z.string().optional(),
    S3_SECRET_KEY: z.string().optional(),
    S3_BUCKET: z.string().optional(),
    S3_REGION: z.string().default("us-east-1"),
    S3_FORCE_PATH_STYLE: z
      .enum(["true", "false"])
      .optional()
      .transform((v) => (v === undefined ? undefined : v === "true")),
    SAMPLES_DIR: z.string().optional(),
    MAX_UPLOAD_MB: z.coerce.number().positive().default(100),

    // Auth (ADR-005). PUBLIC_URL is the single origin serving both web and API.
    PUBLIC_URL: z.string().url().default("http://localhost:3000"),
    BETTER_AUTH_SECRET: z.string().min(32, "BETTER_AUTH_SECRET must be at least 32 characters"),
    // Extra origins allowed to send cookies (e.g. hitting the BFF directly on :4000 in dev).
    TRUSTED_ORIGINS: csv,
    GITHUB_CLIENT_ID: z.string().optional(),
    GITHUB_CLIENT_SECRET: z.string().optional(),

    // Dev/testing shortcut: when true, an `x-dev-user: <email>` header authenticates as
    // that user without a session (handy for curl). Refused in production.
    DEV_AUTH: z
      .enum(["true", "false"])
      .default("false")
      .transform((v) => v === "true"),
    ADMIN_EMAILS: csv.transform((list) => list.map((e) => e.toLowerCase())),
    RECONCILE_INTERVAL_MS: z.coerce.number().int().positive().default(60_000),
  })
  .transform((c) => ({
    ...c,
    github:
      c.GITHUB_CLIENT_ID && c.GITHUB_CLIENT_SECRET
        ? { clientId: c.GITHUB_CLIENT_ID, clientSecret: c.GITHUB_CLIENT_SECRET }
        : undefined,
    allowedOrigins: [new URL(c.PUBLIC_URL).origin, ...c.TRUSTED_ORIGINS],
  }));

export type Config = z.infer<typeof EnvSchema>;

export function loadConfig(env: NodeJS.ProcessEnv = process.env): Config {
  const config = EnvSchema.parse(env);
  if (config.NODE_ENV === "production") {
    if (config.DEV_AUTH) throw new Error("DEV_AUTH must not be enabled in production.");
    if (!config.PUBLIC_URL.startsWith("https://")) {
      throw new Error("PUBLIC_URL must be https in production (secure cookies).");
    }
  }
  return config;
}
