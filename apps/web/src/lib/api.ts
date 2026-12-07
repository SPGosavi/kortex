export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly details?: unknown,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

let signingOutRedirect = false;

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, {
      method,
      credentials: "same-origin",
      headers: body === undefined ? undefined : { "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(0, "Kortex can't be reached. Check your connection and try again.");
  }
  if (
    res.status === 401 &&
    typeof window !== "undefined" &&
    window.location.pathname !== "/sign-in" &&
    window.location.pathname !== "/" &&
    !window.location.pathname.startsWith("/s/")
  ) {
    if (!signingOutRedirect) {
      signingOutRedirect = true;
      // Session expired or invalid: clear the cookie and tell proxy not to bounce back.
      await fetch("/api/auth/sign-out", { method: "POST", credentials: "same-origin" }).catch(() => {});
      window.location.assign(`/sign-in?expired=1&next=${encodeURIComponent(window.location.pathname)}`);
    }
  }
  const data: unknown = res.headers.get("content-type")?.includes("json")
    ? await res.json().catch(() => null)
    : null;
  if (!res.ok) {
    const message =
      (data as { error?: string; message?: string } | null)?.error ??
      (data as { message?: string } | null)?.message ??
      `Request failed (${res.status})`;
    throw new ApiError(res.status, message, (data as { details?: unknown } | null)?.details);
  }
  return data as T;
}

export const api = {
  get: <T>(path: string) => request<T>("GET", path),
  post: <T>(path: string, body?: unknown) => request<T>("POST", path, body ?? {}),
  delete: <T>(path: string) => request<T>("DELETE", path),
};

/** Multipart upload with progress (fetch can't report upload progress). */
export function uploadFile(
  path: string,
  file: File,
  onProgress: (fraction: number) => void,
  signal?: AbortSignal,
  fields?: Record<string, string>,
): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api${path}`);
    xhr.withCredentials = true;
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress(e.loaded / e.total);
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response);
      else reject(new ApiError(xhr.status, xhr.response?.error ?? `Upload failed (${xhr.status})`));
    };
    xhr.onerror = () => reject(new ApiError(0, "The upload was interrupted. Check your connection and try again."));
    xhr.onabort = () => reject(new ApiError(0, "Upload cancelled."));
    signal?.addEventListener("abort", () => xhr.abort());
    const form = new FormData();
    if (fields) {
      for (const [k, v] of Object.entries(fields)) {
        if (v) form.append(k, v);
      }
    }
    form.append("file", file);
    xhr.send(form);
  });
}
