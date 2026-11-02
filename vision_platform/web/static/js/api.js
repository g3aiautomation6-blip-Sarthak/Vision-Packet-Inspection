// REST client: JSON envelopes, CSRF header, readable errors, background-task polling, batched uploads.

export class ApiError extends Error {
  constructor(message, status = 0, code = "", details = null) {
    super(message);
    this.status = status; this.code = code; this.details = details;
  }
}

async function request(method, url, { json, form, signal } = {}) {
  const headers = { Accept: "application/json" };
  if (method !== "GET") headers["X-VP-Request"] = "1";
  let bodyData;
  if (json !== undefined) { headers["Content-Type"] = "application/json"; bodyData = JSON.stringify(json); }
  else if (form !== undefined) bodyData = form;
  let res;
  try {
    res = await fetch(url, { method, headers, body: bodyData, signal, credentials: "same-origin" });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError("The backend is not reachable. Is the platform server running?", 0, "offline");
  }
  let payload;
  try { payload = await res.json(); }
  catch { throw new ApiError(`Server returned HTTP ${res.status} without a JSON body`, res.status, "bad_response"); }
  if (!res.ok || !payload.ok) {
    const e = payload.error || {};
    throw new ApiError(e.message || `HTTP ${res.status}`, res.status, e.code, e.details);
  }
  return payload.data;
}

export const api = {
  get: (url, opts) => request("GET", url, opts),
  post: (url, json = {}, opts) => request("POST", url, { ...opts, json }),
  put: (url, json = {}) => request("PUT", url, { json }),
  del: (url, json) => request("DELETE", url, json === undefined ? {} : { json }),
  form: (url, formData) => request("POST", url, { form: formData }),
};

export function qs(params) {
  const p = new URLSearchParams();
  Object.entries(params || {}).forEach(([k, v]) => { if (v !== undefined && v !== null && v !== "") p.set(k, v); });
  const s = p.toString();
  return s ? `?${s}` : "";
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Poll a background task until it ends. onUpdate(task) on every poll. Resolves with the final task; rejects on
 *  failure (ApiError with the backend's message). */
export async function waitTask(task, onUpdate, interval = 700) {
  let t = task;
  for (;;) {
    if (onUpdate) onUpdate(t);
    if (t.status !== "running") break;
    await sleep(interval);
    t = await api.get(`/api/tasks/${t.id}`);
  }
  if (t.status === "failed") throw new ApiError(t.error || "task failed", 500, "task_failed");
  return t;
}

/** Upload files into a staging area. items: [{file, path}] (path = relative path for folder uploads).
 *  Sent in batches; onProgress(sentBytes, totalBytes). Returns {upload_id, saved, rejected}. */
export async function uploadFiles(kind, items, onProgress, signal) {
  const { upload_id } = await api.post("/api/uploads", { kind });
  const total = items.reduce((s, it) => s + it.file.size, 0);
  let sent = 0, saved = 0;
  const rejected = [];
  let batch = [], batchBytes = 0;
  const flush = async () => {
    if (!batch.length) return;
    const fd = new FormData();
    batch.forEach((it) => { fd.append("files", it.file, it.file.name); fd.append("paths", it.path || it.file.name); });
    const r = await request("POST", `/api/uploads/${upload_id}/files`, { form: fd, signal });
    saved += r.saved; rejected.push(...r.rejected);
    sent += batchBytes;
    if (onProgress) onProgress(sent, total);
    batch = []; batchBytes = 0;
  };
  try {
    for (const it of items) {
      batch.push(it); batchBytes += it.file.size;
      if (batch.length >= 40 || batchBytes > 48 * 2 ** 20) await flush();
    }
    await flush();
  } catch (e) {
    api.del(`/api/uploads/${upload_id}`).catch(() => {});
    throw e;
  }
  return { upload_id, saved, rejected };
}
