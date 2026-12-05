import type { QueryGroups, ViewInfo } from "../types";

export type Mode = "replay" | "live";

interface Props {
  /** Mobile drawer state. */
  open: boolean;
  onClose: () => void;
  /** Desktop: collapsed to a slim rail that opens over the page on hover. */
  collapsed: boolean;
  views: ViewInfo[];
  dataset: string;
  onDataset: (v: string) => void;
  groups: QueryGroups;
  queryId: string;
  onQuery: (v: string) => void;
  mode: Mode;
  onMode: (v: Mode) => void;
  file: File | null;
  onFile: (f: File | null) => void;
  running: boolean;
  onRun: () => void;
  hasRecordedRuns: boolean;
  expertOpinionAvailable: boolean;
}

function Label(props: { children: string }) {
  return (
    <span className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-zinc-400">
      {props.children}
    </span>
  );
}

export default function Sidebar(p: Props) {
  const pinned = !p.collapsed;
  // Collapsed on desktop: a slim rail that opens over the page on hover or
  // keyboard focus, so the slide keeps its width.
  const open = "lg:group-hover:opacity-100 lg:group-focus-within:opacity-100";
  return (
    <>
      <div
        className={`fixed inset-0 z-30 bg-ink/60 lg:hidden ${p.open ? "" : "hidden"}`}
        onClick={p.onClose}
        aria-hidden="true"
      />
      <div className="group lg:sticky lg:top-[6.5rem] lg:z-30 lg:h-[calc(100vh-6.5rem)]">
        <aside
          id="controls"
          aria-label="Run controls"
          className={`fixed inset-y-0 left-0 z-40 w-[19rem] max-w-[88vw] overflow-hidden bg-ink text-zinc-100 transition-transform lg:absolute lg:z-30 lg:h-full lg:max-w-none lg:translate-x-0 lg:transition-[width] lg:duration-200 ${
            p.open ? "translate-x-0" : "-translate-x-full"
          } ${
            pinned
              ? "lg:w-[19rem]"
              : "lg:w-14 lg:group-hover:w-[19rem] lg:group-hover:shadow-2xl lg:group-focus-within:w-[19rem] lg:group-focus-within:shadow-2xl"
          }`}
        >
          {/* Rail shown while collapsed */}
          {!pinned && (
            <div
              className="absolute inset-y-0 left-0 hidden w-14 flex-col items-center gap-4 py-4 lg:flex lg:group-hover:hidden lg:group-focus-within:hidden"
              aria-hidden="true"
            >
              <span className="text-lg text-brand">»</span>
            </div>
          )}

          <div
            className={`h-full w-[19rem] max-w-[88vw] overflow-y-auto p-5 ${
              pinned ? "" : `lg:opacity-0 ${open}`
            }`}
          >
            <div className="mb-5 flex justify-end lg:hidden">
              <button
                type="button"
                className="btn-ghost-dark"
                onClick={p.onClose}
              >
                Close
              </button>
            </div>

            <div className="space-y-4">
              <label className="block">
                <Label>Dataset</Label>
                <select
                  className="dark-field"
                  name="dataset"
                  value={p.dataset}
                  onChange={(e) => p.onDataset(e.target.value)}
                >
                  {p.views.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <Label>Query slide</Label>
                <select
                  className="dark-field"
                  name="query"
                  value={p.queryId}
                  disabled={!!p.file}
                  onChange={(e) => p.onQuery(e.target.value)}
                >
                  {p.hasRecordedRuns ? (
                    <>
                      <optgroup
                        label={`Agent used tools (${p.groups.tool_using.length})`}
                      >
                        {p.groups.tool_using.map((q) => (
                          <option key={q} value={q}>
                            {q}
                          </option>
                        ))}
                      </optgroup>
                      <optgroup
                        label={`Finished at once (${p.groups.quick.length})`}
                      >
                        {p.groups.quick.map((q) => (
                          <option key={q} value={q}>
                            {q}
                          </option>
                        ))}
                      </optgroup>
                    </>
                  ) : (
                    <optgroup label={`Query slides (${p.groups.quick.length})`}>
                      {p.groups.quick.map((q) => (
                        <option key={q} value={q}>
                          {q}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
              </label>

              <div>
                <Label>Or upload an embedding</Label>
                <div className="flex gap-2">
                  <label className="btn-ghost-dark min-w-0 flex-1 cursor-pointer focus-within:outline focus-within:outline-[3px] focus-within:outline-offset-2 focus-within:outline-brand">
                    <span className="truncate">
                      {p.file ? p.file.name : "Choose .pt file"}
                    </span>
                    <input
                      type="file"
                      name="embedding"
                      accept=".pt"
                      className="sr-only-input"
                      onChange={(e) => {
                        p.onFile(e.target.files?.[0] || null);
                        e.target.value = "";
                      }}
                    />
                  </label>
                  {p.file && (
                    <button
                      type="button"
                      className="btn-ghost-dark"
                      onClick={() => p.onFile(null)}
                    >
                      Clear
                    </button>
                  )}
                </div>
                {p.file && (
                  <p className="mt-2 text-xs text-zinc-400">
                    Uploads always run Live. The query list is ignored until
                    you clear the file.
                  </p>
                )}
              </div>

              <label className="block">
                <Label>Mode</Label>
                <select
                  className="dark-field"
                  name="mode"
                  value={p.mode}
                  disabled={!!p.file}
                  onChange={(e) => p.onMode(e.target.value as Mode)}
                >
                  <option value="replay">Replay (recorded run)</option>
                  <option value="live">Live</option>
                </select>
              </label>

              {!p.file && p.mode === "replay" && !p.hasRecordedRuns && (
                <p className="rounded-lg border border-zinc-700 bg-raised px-3 py-2 text-xs text-zinc-300">
                  No recorded runs available for this dataset. Switch to Live
                  mode to run queries.
                </p>
              )}

              {(p.mode === "live" || !!p.file) && !p.expertOpinionAvailable && (
                <p className="rounded-lg border border-amber-500/40 bg-amber-950/50 px-3 py-2 text-xs text-amber-200">
                  Expert Opinion disabled: PRISM2 server not available;
                  continuing without it.
                </p>
              )}

              <button
                type="button"
                className="btn-brand"
                disabled={
                  p.running ||
                  (!p.file && !p.queryId) ||
                  (!p.file && p.mode === "replay" && !p.hasRecordedRuns)
                }
                onClick={p.onRun}
              >
                {p.running ? "Running…" : "Run Query"}
              </button>
            </div>
          </div>
        </aside>
      </div>
    </>
  );
}
