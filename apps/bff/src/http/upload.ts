import busboy from "busboy";
import type { Request } from "express";

import { datasetKey, safeFilename, type ObjectStore } from "../storage.js";
import { HttpError } from "./errors.js";

const ALLOWED = /\.(csv|xlsx|xls)$/i;

export interface StoredUpload {
  key: string;
  filename: string;
  sizeBytes: number;
  fields: Record<string, string>;
}

/**
 * Streams the single `file` part of a multipart request straight into object
 * storage under `datasets/{dataSourceId}/...`. Never buffers the file in memory.
 */
export function storeUpload(
  req: Request,
  store: ObjectStore,
  dataSourceId: string,
  maxBytes: number,
): Promise<StoredUpload> {
  return new Promise((resolve, reject) => {
    let bb: busboy.Busboy;
    try {
      bb = busboy({ headers: req.headers, limits: { files: 1, fields: 20, fileSize: maxBytes } });
    } catch {
      reject(new HttpError(400, "Expected a multipart/form-data upload"));
      return;
    }

    const fields: Record<string, string> = {};
    let upload: Promise<Omit<StoredUpload, "fields">> | undefined;
    let tooLarge = false;
    let badType: string | undefined;

    bb.on("field", (name, value) => {
      fields[name] = value;
    });

    bb.on("file", (name, file, info) => {
      if (name !== "file" || upload) {
        file.resume();
        return;
      }
      const original = info.filename ?? "";
      if (!ALLOWED.test(original)) {
        badType = original || "(no filename)";
        file.resume();
        return;
      }
      const filename = safeFilename(original);
      const key = datasetKey(dataSourceId, filename);
      file.on("limit", () => {
        tooLarge = true;
      });
      upload = store.putStream(key, file).then(({ sizeBytes }) => ({ key, filename, sizeBytes }));
    });

    bb.on("error", (err) => reject(new HttpError(400, `Upload failed: ${String(err)}`)));
    bb.on("close", async () => {
      try {
        if (badType) throw new HttpError(415, "Only .csv, .xlsx and .xls files are supported");
        if (!upload) throw new HttpError(400, "Missing 'file' field");
        const stored = await upload;
        if (tooLarge) {
          await store.delete(stored.key);
          throw new HttpError(413, `File exceeds ${Math.round(maxBytes / 1024 / 1024)} MB`);
        }
        if (stored.sizeBytes === 0) {
          await store.delete(stored.key);
          throw new HttpError(400, "Uploaded file is empty");
        }
        resolve({ ...stored, fields });
      } catch (err) {
        reject(err);
      }
    });

    req.pipe(bb);
  });
}
