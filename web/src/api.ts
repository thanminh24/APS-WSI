import type React from "react";
import type {
  HistoryItem,
  QueryGroups,
  RunResult,
  TraceStep,
  ViewInfo,
} from "./types";

export const MAX_UPLOAD_BYTES = 4 * 1024 * 1024;

export interface ViewsResponse {
  views: ViewInfo[];
  expertOpinionAvailable: boolean;
}

export async function getViews(): Promise<ViewsResponse> {
  const r = await fetch("/api/views");
  const d = await r.json();
  return {
    views: d.views || [],
    expertOpinionAvailable: Boolean(d.expert_opinion_available),
  };
}

export async function getQueries(dataset: string): Promise<QueryGroups> {
  const r = await fetch(`/api/views/${encodeURIComponent(dataset)}/queries`);
  const d = await r.json();
  return d.groups || { tool_using: d.queries || [], quick: [] };
}

export async function getHistory(): Promise<HistoryItem[]> {
  const r = await fetch("/api/history");
  const d = await r.json();
  return d.runs || [];
}

export async function getRun(runId: string): Promise<RunResult | null> {
  const r = await fetch(`/api/runs/${runId}`);
  return r.ok ? ((await r.json()) as RunResult) : null;
}

export interface RunRequest {
  dataset: string;
  mode: "replay" | "live";
  queryId: string;
  file: File | null;
}

/** Start a run; returns the run id or the server's error text. */
export async function createRun(
  req: RunRequest,
): Promise<{ runId: string } | { error: string }> {
  let resp: Response;
  if (req.file) {
    const form = new FormData();
    form.append("dataset", req.dataset);
    form.append("mode", req.mode);
    form.append("file", req.file);
    resp = await fetch("/api/runs", { method: "POST", body: form });
  } else {
    resp = await fetch("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        dataset: req.dataset,
        query_id: req.queryId,
        mode: req.mode,
      }),
    });
  }
  const data = await resp.json();
  if (!resp.ok) {
    return { error: data.detail || "Failed to start run. Try again." };
  }
  return { runId: data.run_id as string };
}

export interface StreamHandlers {
  onStage: (index: number) => void;
  onStep: (step: TraceStep) => void;
  onResult: (result: RunResult) => void;
  onError: (message: string) => void;
  onDone: () => void;
}

/** Follow a run's server-sent events; returns a function that closes it. */
export function followRun(runId: string, h: StreamHandlers): () => void {
  const src = new EventSource(`/api/runs/${runId}/events`);
  let finished = false;
  const finish = () => {
    finished = true;
    src.close();
  };
  src.addEventListener("stage", (ev) => {
    h.onStage(Number(JSON.parse((ev as MessageEvent).data).index));
  });
  src.addEventListener("step", (ev) => {
    h.onStep(JSON.parse((ev as MessageEvent).data) as TraceStep);
  });
  src.addEventListener("result", (ev) => {
    h.onResult(JSON.parse((ev as MessageEvent).data) as RunResult);
  });
  src.addEventListener("error", (ev) => {
    if (finished) return;
    // Server-sent `event: error` carries JSON in data. Native EventSource
    // connection errors do not; during long Live runs the browser may also
    // fire those while reconnecting, so ignore them unless the socket is dead.
    const raw = (ev as MessageEvent).data;
    if (!raw) {
      if (src.readyState !== EventSource.CLOSED) return;
      finish();
      h.onError("Connection lost. Run again to retry.");
      return;
    }
    let message = "Run failed";
    try {
      message = JSON.parse(raw).message || message;
    } catch {
      /* keep default */
    }
    finish();
    h.onError(message);
  });
  src.addEventListener("done", () => {
    finish();
    h.onDone();
  });
  return finish;
}

/**
 * Thumbnails come straight from the Hugging Face dataset, one file per image,
 * so nothing has to be downloaded or committed. Set VITE_THUMB_BASE to point at
 * another host; an empty value turns this off and uses the local API only.
 */
const THUMB_BASE: string = (
  (import.meta.env.VITE_THUMB_BASE as string | undefined) ??
  "https://huggingface.co/datasets/johnseenun/thesis-thumbs/resolve/main"
).replace(/\/$/, "");

/** Folder names in the Hub repo that differ from the dataset id. */
const THUMB_FOLDERS: Record<string, string> = {
  "ebr-coarse30": "ebr",
  ai4skin: "AI4SKIN",
};

/** img props for a backend thumb path: Hub first, local API if that fails. */
export function thumbProps(image: string): {
  src: string;
  onError?: (e: React.SyntheticEvent<HTMLImageElement>) => void;
} {
  const m = THUMB_BASE && /^\/api\/thumbs\/([^/]+)\/(.+)$/.exec(image);
  if (!m) return { src: image };
  const folder = THUMB_FOLDERS[m[1]] ?? m[1];
  return {
    src: `${THUMB_BASE}/${encodeURIComponent(folder)}/thumbs/${m[2]}.png`,
    onError: (e) => {
      const el = e.currentTarget;
      if (!el.src.endsWith(image)) el.src = image;
    },
  };
}
