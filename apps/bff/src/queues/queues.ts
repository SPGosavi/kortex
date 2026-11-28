import { QUEUES, type Contract } from "@kortex/contracts";
import { Queue, QueueEvents } from "bullmq";
import { Redis } from "ioredis";

export type ProfileJob = Contract<"ProfileJob">;
export type TrainJob = Contract<"TrainJob">;

export const profileJobId = (dataSourceId: string) => `profile-${dataSourceId}`;

export interface Queues {
  profile: Queue<ProfileJob>;
  train: Queue<TrainJob>;
  close(): Promise<void>;
}

/**
 * Producer side. `maxRetriesPerRequest: 1` so an HTTP request fails fast when
 * Redis is down instead of hanging; the reconciler re-enqueues later.
 */
export function createQueues(redisUrl: string, onError?: (err: Error) => void): Queues {
  const connection = new Redis(redisUrl, { maxRetriesPerRequest: 1 });
  connection.on("error", (err) => onError?.(err));
  const profile = new Queue<ProfileJob>(QUEUES.profile, {
    connection,
    defaultJobOptions: {
      attempts: 3,
      backoff: { type: "exponential", delay: 2000 },
      removeOnComplete: { age: 7 * 86400 },
      removeOnFail: false,
    },
  });
  const train = new Queue<TrainJob>(QUEUES.train, {
    connection,
    defaultJobOptions: {
      attempts: 2,
      backoff: { type: "exponential", delay: 5000 },
      removeOnComplete: { age: 7 * 86400 },
      removeOnFail: false,
    },
  });
  profile.on("error", (err) => onError?.(err));
  train.on("error", (err) => onError?.(err));
  return {
    profile,
    train,
    async close() {
      await Promise.all([profile.close(), train.close()]);
      connection.disconnect();
    },
  };
}

/** Blocking readers need `maxRetriesPerRequest: null` so they survive Redis restarts. */
export function createQueueEvents(redisUrl: string, onError?: (err: Error) => void) {
  const connection = new Redis(redisUrl, { maxRetriesPerRequest: null });
  connection.on("error", (err) => onError?.(err));
  const profile = new QueueEvents(QUEUES.profile, { connection });
  const train = new QueueEvents(QUEUES.train, { connection });
  profile.on("error", (err) => onError?.(err));
  train.on("error", (err) => onError?.(err));
  return {
    profile,
    train,
    async close() {
      await Promise.all([profile.close(), train.close()]);
      connection.disconnect();
    },
  };
}
