import { STAGES } from "../derive";
import type { TraceStep } from "../types";

const STATUS_TEXT: Record<TraceStep["status"], string> = {
  info: "Info",
  ok: "OK",
  warn: "Warning",
  fail: "Failed",
};

const BADGE: Record<TraceStep["status"], string> = {
  info: "border-info text-info",
  ok: "border-ok text-ok",
  warn: "border-warn text-warn",
  fail: "border-fail text-fail",
};

const RAIL: Record<TraceStep["status"], string> = {
  info: "border-l-edge",
  ok: "border-l-ok",
  warn: "border-l-warn",
  fail: "border-l-fail",
};

export default function Trace(props: {
  steps: TraceStep[];
  running: boolean;
  canPrint: boolean;
  onPrint: () => void;
}) {
  const used = STAGES.filter((name) =>
    props.steps.some((s) => s.stage === name),
  );
  return (
    <section className="panel p-6" aria-labelledby="trace-h">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <h2 id="trace-h" className="text-base font-semibold">
          Run trace
        </h2>
        <div className="flex items-center gap-3">
          {!props.canPrint && (
            <span className="text-sm text-muted">
              Available when the run is done.
            </span>
          )}
          <button
            type="button"
            disabled={!props.canPrint}
            onClick={props.onPrint}
            className="min-h-10 rounded-lg border border-brand bg-brand px-4 text-sm font-semibold text-white transition-colors hover:border-brand-hover hover:bg-brand-hover disabled:cursor-default disabled:border-line disabled:bg-line disabled:text-muted disabled:hover:border-line disabled:hover:bg-line"
          >
            Print Report
          </button>
        </div>
      </div>
      <div aria-live="polite">
        {used.map((name) => (
          <details key={name} className="group border-t border-line py-2" open>
            <summary className="cursor-pointer py-1 font-semibold">
              {name}
            </summary>
            {props.steps
              .filter((s) => s.stage === name)
              .map((s, i) => (
                <div
                  key={i}
                  className={`my-2.5 ml-1 border-l-[3px] pl-3 ${RAIL[s.status]}`}
                >
                  <div
                    className="font-mono text-sm [overflow-wrap:anywhere]"
                    translate="no"
                  >
                    <span
                      className={`mr-1 rounded border px-1.5 font-sans text-[11px] font-semibold uppercase tracking-wide ${BADGE[s.status]}`}
                    >
                      {STATUS_TEXT[s.status]}
                    </span>
                    {s.title}
                  </div>
                  {s.lines.length > 0 && (
                    <ul className="mt-1 list-disc pl-5 text-sm text-muted [overflow-wrap:anywhere]">
                      {s.lines.map((line, j) => (
                        <li key={j}>{line}</li>
                      ))}
                    </ul>
                  )}
                </div>
              ))}
          </details>
        ))}
        {props.running && <p className="text-muted">Working…</p>}
      </div>
    </section>
  );
}
