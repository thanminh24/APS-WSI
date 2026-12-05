import { useEffect, useRef, useState } from "react";
import {
  MAX_UPLOAD_BYTES,
  createRun,
  followRun,
  getHistory,
  getQueries,
  getRun,
  getViews,
} from "./api";
import Compare from "./components/Compare";
import History from "./components/History";
import ProgressBar from "./components/ProgressBar";
import ReportSheet from "./components/ReportSheet";
import Results from "./components/Results";
import Sidebar, { type Mode } from "./components/Sidebar";
import Trace from "./components/Trace";
import { STAGES, stepsOf } from "./derive";
import type {
  HistoryItem,
  QueryGroups,
  RunResult,
  TraceStep,
  ViewInfo,
} from "./types";

type Tab = "run" | "history";

function readUrl() {
  const p = new URLSearchParams(window.location.search);
  return {
    tab: (p.get("tab") === "history" ? "history" : "run") as Tab,
    dataset: p.get("dataset") || "",
    query: p.get("query") || "",
    mode: (p.get("mode") === "live" ? "live" : "replay") as Mode,
  };
}

export default function App() {
  const initial = useRef(readUrl()).current;
  const [tab, setTab] = useState<Tab>(initial.tab);
  const [views, setViews] = useState<ViewInfo[]>([]);
  const [prism2Available, setPrism2Available] = useState(true);
  const [dataset, setDataset] = useState(initial.dataset);
  const [groups, setGroups] = useState<QueryGroups>({
    tool_using: [],
    quick: [],
  });
  const [queryId, setQueryId] = useState("");
  const [mode, setMode] = useState<Mode>(initial.mode);
  const [file, setFile] = useState<File | null>(null);
  const [stage, setStage] = useState(-1);
  const [running, setRunning] = useState(false);
  const [steps, setSteps] = useState<TraceStep[]>([]);
  const [result, setResult] = useState<RunResult | null>(null);
  const [error, setError] = useState("");
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [drawer, setDrawer] = useState(false);
  const stopRef = useRef<(() => void) | null>(null);
  const wantedQuery = useRef(initial.query);

  const closeStream = () => {
    stopRef.current?.();
    stopRef.current = null;
  };

  useEffect(() => closeStream, []);

  useEffect(() => {
    if (!drawer) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setDrawer(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [drawer]);

  useEffect(() => {
    getViews()
      .then(({ views: list, expertOpinionAvailable }) => {
        setViews(list);
        setPrism2Available(expertOpinionAvailable);
        setDataset((cur) =>
          list.some((v) => v.id === cur) ? cur : list[0]?.id || "",
        );
      })
      .catch(() => setError("Failed to load views. Check the API server."));
  }, []);

  useEffect(() => {
    if (!dataset) return;
    getQueries(dataset)
      .then((g) => {
        setGroups(g);
        const all = [...g.tool_using, ...g.quick];
        const wanted = wantedQuery.current;
        wantedQuery.current = "";
        setQueryId(
          wanted && all.includes(wanted)
            ? wanted
            : g.tool_using[0] || g.quick[0] || "",
        );
      })
      .catch(() => setError("Failed to load queries. Check the API server."));
  }, [dataset]);

  useEffect(() => {
    const p = new URLSearchParams();
    if (tab !== "run") p.set("tab", tab);
    if (dataset) p.set("dataset", dataset);
    if (queryId && !file) p.set("query", queryId);
    if (mode !== "replay") p.set("mode", mode);
    const qs = p.toString();
    window.history.replaceState(
      null,
      "",
      `${window.location.pathname}${qs ? `?${qs}` : ""}`,
    );
    document.title =
      tab === "history"
        ? "History · APS-WSI"
        : result
          ? `${result.lead.label} · APS-WSI`
          : "APS-WSI";
  }, [tab, dataset, queryId, mode, file, result]);

  useEffect(() => {
    if (tab === "history") {
      getHistory()
        .then(setHistory)
        .catch(() => setError("Failed to load history. Reload to try again."));
    }
  }, [tab]);

  const startRun = async () => {
    setDrawer(false);
    closeStream();
    setError("");
    setResult(null);
    setSteps([]);
    setStage(0);
    setRunning(true);
    try {
      const out = await createRun({ dataset, mode, queryId, file });
      if ("error" in out) {
        setError(out.error);
        setRunning(false);
        return;
      }
      stopRef.current = followRun(out.runId, {
        onStage: (i) => setStage(i + 1),
        onStep: (s) => setSteps((prev) => [...prev, s]),
        onResult: (r) => {
          setResult(r);
          setSteps(stepsOf(r));
        },
        onError: (m) => {
          setError(m);
          setRunning(false);
        },
        onDone: () => {
          setStage(STAGES.length);
          setRunning(false);
        },
      });
    } catch {
      setError("Network error starting run. Check the API server.");
      setRunning(false);
    }
  };

  const pickFile = (picked: File | null) => {
    if (picked && picked.size > MAX_UPLOAD_BYTES) {
      setError("Embedding file is over 4 MB. Choose a smaller .pt file.");
      return;
    }
    setError("");
    setFile(picked);
    if (picked) setMode("live");
  };

  const openHistoryRun = async (runId: string) => {
    setError("");
    closeStream();
    setRunning(false);
    const data = await getRun(runId);
    if (!data) {
      setError("Run record not found. Pick another run.");
      return;
    }
    setResult(data);
    setSteps(stepsOf(data));
    setStage(STAGES.length);
    setTab("run");
  };

  // Open while choosing a query, slim once a slide is being viewed.
  const collapsed = running || !!result;
  const activeView = views.find((v) => v.id === dataset);
  const datasetName = activeView?.name || dataset;
  const hasRecordedRuns = activeView?.has_recorded_runs ?? true;
  const expertOpinionAvailable = file
    ? prism2Available
    : (activeView?.expert_opinion_available ?? prism2Available);
  const failed =
    !running && !!error && stage >= 0 && stage < STAGES.length && !result;
  const querySlide = file ? file.name : queryId;
  const compareData = result
    ? {
        query_id: result.query_id,
        image: result.image,
        lead: result.lead,
        cases: result.cases,
      }
    : querySlide
      ? {
          query_id: querySlide,
          image: file ? "" : `/api/thumbs/${encodeURIComponent(dataset)}/${encodeURIComponent(queryId)}`,
          lead: null,
          cases: [],
        }
      : null;

  const printReport = () => {
    if (!result) return;
    const prev = document.title;
    document.title = `APS-WSI report ${result.query_id}`;
    window.addEventListener(
      "afterprint",
      () => {
        document.title = prev;
      },
      { once: true },
    );
    window.print();
  };

  const tabs: { id: Tab; label: string }[] = [
    { id: "run", label: "Run" },
    { id: "history", label: "History" },
  ];

  return (
    <>
      <a
        href="#main"
        className="absolute left-2 top-[-4rem] z-50 print:hidden rounded-lg bg-brand px-4 py-2.5 font-semibold text-ink focus-visible:top-2"
      >
        Skip to main content
      </a>

      <header className="sticky top-0 z-[35] print:hidden">
        <div className="flex h-14 items-center justify-between gap-4 bg-ink px-4 text-white lg:px-8">
          <div className="flex min-w-0 items-center gap-3">
            {tab === "run" && (
              <button
                type="button"
                className="btn-ghost-dark !min-h-10 !px-2.5 lg:hidden"
                aria-label="Open run controls"
                aria-expanded={drawer}
                aria-controls="controls"
                onClick={() => setDrawer(true)}
              >
                <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true">
                  <path
                    d="M3 5h14M3 10h14M3 15h14"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                  />
                </svg>
              </button>
            )}
            <h1 className="text-lg font-bold tracking-wide" translate="no">
              APS-WSI
            </h1>
            {tab === "run" ? (
              <span className="hidden min-w-0 items-center gap-2 border-l border-edge pl-3 text-sm text-zinc-300 md:flex">
                <span>{datasetName || "No dataset"}</span>
                {querySlide && (
                  <>
                    <span aria-hidden="true" className="text-zinc-500">/</span>
                    <span className="truncate font-mono text-xs" translate="no">
                      {querySlide}
                    </span>
                  </>
                )}
                <span className="ml-1 flex-none rounded-full bg-raised px-2.5 py-0.5 text-xs font-semibold text-brand">
                  {mode === "live" ? "Live" : "Replay"}
                </span>
              </span>
            ) : (
              <span className="hidden border-l border-edge pl-3 text-sm text-zinc-400 md:inline">
                History
              </span>
            )}
          </div>
          <nav aria-label="Sections" className="flex flex-none gap-1">
            {tabs.map((t) => (
              <button
                key={t.id}
                type="button"
                aria-current={tab === t.id ? "page" : undefined}
                onClick={() => setTab(t.id)}
                className={`min-h-10 rounded-full px-3 text-sm font-medium sm:px-4 transition-colors ${
                  tab === t.id
                    ? "bg-brand text-ink"
                    : "text-zinc-300 hover:bg-raised hover:text-white"
                }`}
              >
                {t.label}
              </button>
            ))}
          </nav>
        </div>
        {tab === "run" && (
          <ProgressBar stage={stage} running={running} failed={failed} />
        )}
      </header>

      <div
        className={`print:hidden ${
          tab !== "run"
            ? ""
            : collapsed
              ? "lg:grid lg:grid-cols-[3.5rem_minmax(0,1fr)]"
              : "lg:grid lg:grid-cols-[19rem_minmax(0,1fr)]"
        }`}
      >
        {tab === "run" && (
          <Sidebar
            open={drawer}
            onClose={() => setDrawer(false)}
            views={views}
            dataset={dataset}
            onDataset={setDataset}
            groups={groups}
            queryId={queryId}
            onQuery={setQueryId}
            mode={mode}
            onMode={setMode}
            file={file}
            onFile={pickFile}
            running={running}
            onRun={startRun}
            collapsed={collapsed}
            hasRecordedRuns={hasRecordedRuns}
            expertOpinionAvailable={expertOpinionAvailable}
          />
        )}

        <main id="main" className="mx-auto w-full max-w-[1360px] p-4 lg:p-8">
          <div role="alert">
            {error && tab === "run" && (
              <p className="mb-5 rounded-xl border border-fail/30 bg-red-50 px-4 py-3 text-fail">
                {error}
              </p>
            )}
          </div>
          {tab === "run" && (mode === "live" || !!file) && !expertOpinionAvailable && (
            <p
              role="status"
              className="mb-5 rounded-xl border border-amber-300 bg-amber-50 px-4 py-2.5 text-sm text-amber-900"
            >
              Expert Opinion disabled: PRISM2 server not available; continuing
              without it.
            </p>
          )}

          {tab === "history" ? (
            <History
              items={history}
              error={error}
              onOpen={openHistoryRun}
            />
          ) : (
            <div className="space-y-5">
              {compareData && (
                <Compare
                  key={result ? result.run_id : `pre-${dataset}-${querySlide}`}
                  data={compareData}
                  running={running}
                />
              )}
              {result && <Results key={`r-${result.run_id}`} data={result} steps={steps} />}
              {(steps.length > 0 || running) && (
                <Trace
                  steps={steps}
                  running={running}
                  canPrint={!!result && !running}
                  onPrint={printReport}
                />
              )}
            </div>
          )}
        </main>
      </div>

      <footer className="px-4 pb-8 pt-2 text-center text-sm text-muted print:hidden">
        Research prototype. Not for clinical use.
      </footer>
      {result && (
        <div className="hidden print:block">
          <ReportSheet data={result} steps={steps} />
        </div>
      )}
    </>
  );
}
