import { PrismaClient } from "@prisma/client";
import { Redis } from "ioredis";
import { pino } from "pino";

import { createAuth } from "./auth/index.js";
import { loadConfig } from "./config.js";
import { DEFAULT_SAMPLES_DIR } from "./samples.js";
import { createApp } from "./http/app.js";
import { createQueueEvents, createQueues } from "./queues/queues.js";
import { startReconciler, wireQueueEvents } from "./services/sync.js";
import { createStore } from "./storage.js";

async function main() {
  const config = loadConfig();
  const logger = pino({
    level: config.NODE_ENV === "production" ? "info" : "debug",
    // Never log credentials: session cookies would let anyone with log access
    // impersonate the user.
    redact: {
      paths: [
        "req.headers.cookie",
        "req.headers.authorization",
        'req.headers["x-dev-user"]',
        'res.headers["set-cookie"]',
      ],
      censor: "[redacted]",
    },
  });
  const db = new PrismaClient();
  // ioredis reconnects on its own; without listeners it prints "Unhandled error event".
  let lastRedisLog = 0;
  const onRedisError = (err: Error) => {
    if (Date.now() - lastRedisLog > 10_000) {
      lastRedisLog = Date.now();
      logger.warn({ err: err.message }, "redis connection error (retrying)");
    }
  };
  const redis = new Redis(config.REDIS_URL, { maxRetriesPerRequest: 1 });
  redis.on("error", onRedisError);
  const queues = createQueues(config.REDIS_URL, onRedisError);
  const events = createQueueEvents(config.REDIS_URL, onRedisError);
  const store = createStore(
    config.STORAGE_DRIVER,
    config.LOCAL_STORAGE_DIR,
    config.STORAGE_DRIVER === "s3"
      ? {
          bucket: config.S3_BUCKET ?? "",
          endpoint: config.S3_ENDPOINT || undefined,
          region: config.S3_REGION,
          accessKey: config.S3_ACCESS_KEY || undefined,
          secretKey: config.S3_SECRET_KEY || undefined,
          forcePathStyle: config.S3_FORCE_PATH_STYLE,
        }
      : undefined,
  );

  wireQueueEvents({ db, queues, logger }, events);
  const stopReconciler = startReconciler({ db, queues, logger }, config.RECONCILE_INTERVAL_MS);

  const app = createApp({
    db,
    queues,
    store,
    redis,
    redisUrl: config.REDIS_URL,
    logger,
    maxUploadBytes: config.MAX_UPLOAD_MB * 1024 * 1024,
    auth: createAuth(db, {
      baseURL: config.PUBLIC_URL,
      secret: config.BETTER_AUTH_SECRET,
      trustedOrigins: config.TRUSTED_ORIGINS,
      github: config.github,
    }),
    devAuth: config.DEV_AUTH,
    githubEnabled: Boolean(config.github),
    samplesDir: config.SAMPLES_DIR || DEFAULT_SAMPLES_DIR,
    adminEmails: config.ADMIN_EMAILS,
    allowedOrigins: config.allowedOrigins,
  });
  const server = app.listen(config.PORT, () =>
    logger.info(`kortex-bff listening on http://localhost:${config.PORT}/api (public: ${config.PUBLIC_URL})`),
  );

  const shutdown = async () => {
    logger.info("shutting down");
    stopReconciler();
    server.close();
    await Promise.allSettled([events.close(), queues.close(), db.$disconnect()]);
    redis.disconnect();
    process.exit(0);
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
