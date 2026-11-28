import { z } from "zod";

const EnvSchema = z.object({
  NODE_ENV: z.enum(["development", "test", "production"]).default("development"),
  PORT: z.coerce.number().int().positive().default(4000),
  DATABASE_URL: z.string().min(1),
  REDIS_URL: z.string().default("redis://localhost:6379"),
  STORAGE_DRIVER: z.enum(["local", "s3"]).default("local"),
  LOCAL_STORAGE_DIR: z.string().optional(),
  MAX_UPLOAD_MB: z.coerce.number().positive().default(100),
  // Temporary until the auth provider is chosen (Plan Appendix B): every request
  // is treated as DEV_USER_EMAIL, or the `x-dev-user` header if present.
  DEV_AUTH: z
    .enum(["true", "false"])
    .default("false")
    .transform((v) => v === "true"),
  DEV_USER_EMAIL: z.string().email().default("dev@kortex.local"),
  ADMIN_EMAILS: z
    .string()
    .default("")
    .transform((v) =>
      v
        .split(",")
        .map((s) => s.trim().toLowerCase())
        .filter(Boolean),
    ),
  RECONCILE_INTERVAL_MS: z.coerce.number().int().positive().default(60_000),
});

export type Config = z.infer<typeof EnvSchema>;

export function loadConfig(env: NodeJS.ProcessEnv = process.env): Config {
  const config = EnvSchema.parse(env);
  if (!config.DEV_AUTH) {
    throw new Error(
      "No auth provider is wired up yet. Set DEV_AUTH=true for local development " +
        "(never in production).",
    );
  }
  if (config.DEV_AUTH && config.NODE_ENV === "production") {
    throw new Error("DEV_AUTH must not be enabled in production.");
  }
  return config;
}
