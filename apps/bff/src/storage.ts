import { randomUUID } from "node:crypto";
import { createWriteStream } from "node:fs";
import { mkdir, readFile, rename, rm, stat } from "node:fs/promises";
import path from "node:path";
import type { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";

/**
 * Object storage. Same contract as apps/ml/core/storage.py: identical key rules
 * and the same default directory, so the BFF writes what the Python workers read.
 */
export interface ObjectStore {
  putStream(key: string, body: Readable): Promise<{ sizeBytes: number }>;
  getBytes(key: string): Promise<Buffer>;
  exists(key: string): Promise<boolean>;
  delete(key: string): Promise<void>;
}

const SEGMENT = /^[A-Za-z0-9._-]+$/;

export function validateKey(key: string): string {
  const parts = key.split("/");
  if (!key || parts.some((p) => p === "" || p === "." || p === ".." || !SEGMENT.test(p))) {
    throw new Error(`Invalid storage key: ${JSON.stringify(key)}`);
  }
  return key;
}

export const datasetKey = (dataSourceId: string, filename: string) =>
  validateKey(`datasets/${dataSourceId}/${filename}`);

/** Reduce an uploaded filename to a safe key segment, keeping the extension. */
export function safeFilename(original: string): string {
  const base = path.basename(original.replaceAll("\\", "/"));
  const cleaned = base
    .replace(/[^A-Za-z0-9._-]+/g, "_")
    .replace(/^[._]+/, "")
    .slice(-120);
  return cleaned || "upload";
}

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
export const DEFAULT_LOCAL_DIR = path.join(REPO_ROOT, ".data", "storage");

export class LocalFileStore implements ObjectStore {
  readonly root: string;

  constructor(root: string) {
    this.root = path.resolve(root);
  }

  private resolve(key: string): string {
    return path.join(this.root, ...validateKey(key).split("/"));
  }

  async putStream(key: string, body: Readable): Promise<{ sizeBytes: number }> {
    const target = this.resolve(key);
    await mkdir(path.dirname(target), { recursive: true });
    const tmp = `${target}.${randomUUID()}.tmp`;
    try {
      await pipeline(body, createWriteStream(tmp));
      await rename(tmp, target);
    } catch (err) {
      await rm(tmp, { force: true });
      throw err;
    }
    return { sizeBytes: (await stat(target)).size };
  }

  getBytes(key: string): Promise<Buffer> {
    return readFile(this.resolve(key));
  }

  async exists(key: string): Promise<boolean> {
    try {
      return (await stat(this.resolve(key))).isFile();
    } catch {
      return false;
    }
  }

  async delete(key: string): Promise<void> {
    await rm(this.resolve(key), { force: true });
  }
}

export function createStore(driver: "local" | "s3", localDir?: string): ObjectStore {
  if (driver === "s3") {
    throw new Error("STORAGE_DRIVER=s3 isn't implemented yet. Use STORAGE_DRIVER=local.");
  }
  return new LocalFileStore(localDir || DEFAULT_LOCAL_DIR);
}
