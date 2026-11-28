import { PrismaClient } from "@prisma/client";
import { Redis } from "ioredis";
import { pino } from "pino";

import { loadConfig } from "./config.js";
import { createApp } from "./http/app.js";
import { createQueueEvents, createQueues } from "./queues/queues.js";
import { startReconciler, wireQueueEvents } from "./services/sync.js";
import { createStore } from "./storage.js";

async function main() {
  const config = loadConfig();
  const logger = pino({ level: config.NODE_ENV === "production" ? "info" : "debug" });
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
  const store = createStore(config.STORAGE_DRIVER, config.LOCAL_STORAGE_DIR);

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
    devUserEmail: config.DEV_USER_EMAIL,
    adminEmails: config.DEV_AUTH ? [config.DEV_USER_EMAIL, ...config.ADMIN_EMAILS] : config.ADMIN_EMAILS,
  });
  const server = app.listen(config.PORT, () =>
    logger.info(`kortex-bff listening on http://localhost:${config.PORT}`),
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
