import {
  DeleteObjectCommand,
  GetObjectCommand,
  HeadObjectCommand,
  S3Client,
} from "@aws-sdk/client-s3";
import { Upload } from "@aws-sdk/lib-storage";
import { randomUUID } from "node:crypto";
import { createWriteStream } from "node:fs";
import { mkdir, readFile, rename, rm, stat } from "node:fs/promises";
import path from "node:path";
import { PassThrough, type Readable } from "node:stream";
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

export interface S3StoreOptions {
  bucket: string;
  endpoint?: string;
  region?: string;
  accessKey?: string;
  secretKey?: string;
  forcePathStyle?: boolean;
}

export class S3Store implements ObjectStore {
  readonly bucket: string;
  private readonly client: S3Client;

  constructor(opts: S3StoreOptions, client?: S3Client) {
    if (!opts.bucket) throw new Error("S3_BUCKET must be set when STORAGE_DRIVER=s3.");
    this.bucket = opts.bucket;
    this.client =
      client ??
      new S3Client({
        region: opts.region || "us-east-1",
        ...(opts.endpoint ? { endpoint: opts.endpoint } : {}),
        forcePathStyle: opts.forcePathStyle ?? Boolean(opts.endpoint),
        ...(opts.accessKey && opts.secretKey
          ? { credentials: { accessKeyId: opts.accessKey, secretAccessKey: opts.secretKey } }
          : {}),
      });
  }

  async putStream(key: string, body: Readable): Promise<{ sizeBytes: number }> {
    const validKey = validateKey(key);
    let sizeBytes = 0;
    const counter = new PassThrough();
    counter.on("data", (chunk: Buffer | string) => {
      sizeBytes += typeof chunk === "string" ? Buffer.byteLength(chunk) : chunk.byteLength;
    });

    const upload = new Upload({
      client: this.client,
      params: { Bucket: this.bucket, Key: validKey, Body: counter },
    });

    await Promise.all([pipeline(body, counter), upload.done()]);
    return { sizeBytes };
  }

  async getBytes(key: string): Promise<Buffer> {
    const res = await this.client.send(
      new GetObjectCommand({ Bucket: this.bucket, Key: validateKey(key) }),
    );
    if (!res.Body) throw new Error(`Empty body returned for ${key}`);
    return Buffer.from(await res.Body.transformToByteArray());
  }

  async exists(key: string): Promise<boolean> {
    try {
      await this.client.send(
        new HeadObjectCommand({ Bucket: this.bucket, Key: validateKey(key) }),
      );
      return true;
    } catch (err) {
      const meta = (err as { $metadata?: { httpStatusCode?: number }; name?: string }) ?? {};
      if (meta.$metadata?.httpStatusCode === 404 || meta.name === "NotFound") return false;
      throw err;
    }
  }

  async delete(key: string): Promise<void> {
    await this.client.send(
      new DeleteObjectCommand({ Bucket: this.bucket, Key: validateKey(key) }),
    );
  }
}

export function createStore(
  driver: "local" | "s3",
  localDir?: string,
  s3?: S3StoreOptions,
): ObjectStore {
  if (driver === "s3") {
    if (!s3) throw new Error("S3 configuration is required when STORAGE_DRIVER=s3.");
    return new S3Store(s3);
  }
  return new LocalFileStore(localDir || DEFAULT_LOCAL_DIR);
}
