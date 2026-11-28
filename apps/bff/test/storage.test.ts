import { mkdtemp, readdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { Readable } from "node:stream";

import { describe, expect, it } from "vitest";

import { LocalFileStore, datasetKey, safeFilename, validateKey } from "../src/storage.js";

describe("storage keys (mirror apps/ml/core/storage.py)", () => {
  it.each(["", "../secret", "datasets/../../x", "/abs", "a//b", "a/./b", "a\\b", "C:/x", "a/b/"])(
    "rejects %j",
    (key) => expect(() => validateKey(key)).toThrow(),
  );

  it("builds dataset keys", () => {
    expect(datasetKey("ds_1", "iris.csv")).toBe("datasets/ds_1/iris.csv");
  });

  it.each([
    ["Iris.csv", "Iris.csv"],
    ["my data (final).xlsx", "my_data_final_.xlsx"],
    ["..\\..\\evil.csv", "evil.csv"],
    ["../../etc/passwd.csv", "passwd.csv"],
    [".hidden.csv", "hidden.csv"],
    ["", "upload"],
  ])("safeFilename(%j) = %j", (input, expected) => {
    expect(safeFilename(input)).toBe(expected);
    expect(() => validateKey(safeFilename(input))).not.toThrow();
  });
});

describe("LocalFileStore", () => {
  it("streams to disk atomically and reads back", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "kortex-store-"));
    const store = new LocalFileStore(root);
    const key = datasetKey("ds_1", "a.csv");

    expect(await store.exists(key)).toBe(false);
    const { sizeBytes } = await store.putStream(key, Readable.from(["a,b\n", "1,2\n"]));
    expect(sizeBytes).toBe(8);
    expect((await store.getBytes(key)).toString()).toBe("a,b\n1,2\n");
    expect(await readdir(path.join(root, "datasets", "ds_1"))).toEqual(["a.csv"]);

    await store.delete(key);
    expect(await store.exists(key)).toBe(false);
  });

  it("leaves no temp file when the source stream fails", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "kortex-store-"));
    const store = new LocalFileStore(root);
    const failing = new Readable({
      read() {
        this.destroy(new Error("client went away"));
      },
    });
    await expect(store.putStream(datasetKey("ds_2", "b.csv"), failing)).rejects.toThrow();
    expect(await readdir(path.join(root, "datasets", "ds_2"))).toEqual([]);
  });
});
