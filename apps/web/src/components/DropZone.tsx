"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState, type DragEvent } from "react";

import { uploadFile } from "@/lib/api";
import { formatBytes } from "@/lib/format";
import { keys } from "@/lib/queries";

const ACCEPT = [".csv", ".xlsx", ".xls"];
const MAX_BYTES = 100 * 1024 * 1024;

type Upload =
  | { state: "idle" }
  | { state: "pick-sheet"; file: File; sheets: string[]; selected: string }
  | { state: "uploading"; name: string; size: number; progress: number }
  | { state: "error"; message: string };

export function DropZone({ projectId }: { projectId: string }) {
  const qc = useQueryClient();
  const [over, setOver] = useState(false);
  const [upload, setUpload] = useState<Upload>({ state: "idle" });
  const abort = useRef<AbortController | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const doUpload = async (file: File, sheetName?: string) => {
    abort.current = new AbortController();
    setUpload({ state: "uploading", name: file.name, size: file.size, progress: 0 });
    try {
      await uploadFile(
        `/projects/${projectId}/data-sources`,
        file,
        (progress) => setUpload((u) => (u.state === "uploading" ? { ...u, progress } : u)),
        abort.current.signal,
        sheetName ? { sheetName } : undefined,
      );
      setUpload({ state: "idle" });
      await qc.invalidateQueries({ queryKey: keys.sources(projectId) });
    } catch (err) {
      setUpload({ state: "error", message: err instanceof Error ? err.message : "The upload didn't finish." });
    } finally {
      if (inputRef.current) inputRef.current.value = "";
    }
  };

  const start = async (file: File) => {
    const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    if (!ACCEPT.includes(ext)) {
      setUpload({ state: "error", message: `${file.name} isn't a spreadsheet Kortex can read. Use a .csv, .xlsx or .xls file.` });
      return;
    }
    if (file.size > MAX_BYTES) {
      setUpload({ state: "error", message: `${file.name} is ${formatBytes(file.size)}. The limit is ${formatBytes(MAX_BYTES)}.` });
      return;
    }
    if (ext === ".xlsx" || ext === ".xls") {
      try {
        const form = new FormData();
        form.append("file", file);
        const res = await fetch("/api/excel/sheets", { method: "POST", credentials: "same-origin", body: form });
        if (res.ok) {
          const data = (await res.json()) as { sheets?: string[] };
          if (data.sheets && data.sheets.length > 1) {
            setUpload({ state: "pick-sheet", file, sheets: data.sheets, selected: data.sheets[0] });
            return;
          }
        }
      } catch {
        // fall back to default first sheet
      }
    }
    await doUpload(file);
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    const file = e.dataTransfer.files[0];
    if (file && upload.state !== "uploading") void start(file);
  };

  const busy = upload.state === "uploading";

  return (
    <div
      className="dropzone"
      data-over={over}
      onDragOver={(e) => {
        e.preventDefault();
        if (!busy) setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={onDrop}
    >
      <h2>Add a spreadsheet</h2>
      <p>Drop a .csv or Excel file here, up to {formatBytes(MAX_BYTES)}. Kortex profiles it as soon as it lands.</p>

      {upload.state === "pick-sheet" ? (
        <div className="progress">
          <div className="field">
            <label htmlFor="excel-sheet-select">Choose a sheet in {upload.file.name}</label>
            <select
              id="excel-sheet-select"
              className="input"
              value={upload.selected}
              onChange={(e) => {
                const val = e.target.value;
                setUpload((u) => (u.state === "pick-sheet" ? { ...u, selected: val } : u));
              }}
            >
              {upload.sheets.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>
          <div className="train-form__actions">
            <button type="button" className="btn btn--primary" onClick={() => void doUpload(upload.file, upload.selected)}>
              Upload sheet
            </button>
            <button type="button" className="btn btn--quiet" onClick={() => setUpload({ state: "idle" })}>
              Cancel
            </button>
          </div>
        </div>
      ) : upload.state === "uploading" ? (
        <div className="progress" role="status" aria-live="polite">
          <span>
            Uploading {upload.name}{" "}
            <span className="measured">
              {Math.round(upload.progress * 100)}% of {formatBytes(upload.size)}
            </span>
          </span>
          <div className="progress__track" aria-hidden="true">
            <div className="progress__fill" style={{ ["--p" as string]: upload.progress }} />
          </div>
          <div>
            <button type="button" className="btn btn--quiet" onClick={() => abort.current?.abort()}>
              Cancel upload
            </button>
          </div>
        </div>
      ) : (
        <label className="btn">
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPT.join(",")}
            onChange={(e) => {
              const file = e.currentTarget.files?.[0];
              if (file) void start(file);
            }}
          />
          Choose a file
        </label>
      )}

      {upload.state === "error" && (
        <p className="field__help field__help--error" role="alert">
          {upload.message}
        </p>
      )}
    </div>
  );
}
