import { statsOf } from "../derive";
import type { RunResult, TraceStep } from "../types";

function Stat(props: {
  label: string;
  value: string;
  hint?: string;
}) {
  return (
    <div className="panel flex items-center gap-4 p-5">
      <div className="min-w-0">
        <div className="text-xs font-semibold uppercase tracking-wider text-muted">
          {props.label}
        </div>
        <div className="truncate text-2xl font-bold tabular-nums">
          {props.value}
        </div>
        {props.hint && <div className="text-sm text-muted">{props.hint}</div>}
      </div>
    </div>
  );
}

export default function Results(props: {
  data: RunResult;
  steps: TraceStep[];
}) {
  const res = props.data;
  const st = statsOf(res, props.steps);

  return (
    <div className="space-y-5">
      <section className="panel p-6" aria-labelledby="explain-h">
        <h2 id="explain-h" className="mb-3 text-base font-semibold">
          Explanation
        </h2>
        {res.explanation.length === 0 ? (
          <p className="text-muted">
            No explanation was produced for this run.
          </p>
        ) : (
          <ul className="space-y-3 pl-5 marker:text-brand">
            {res.explanation.map((line, i) => (
              <li key={i} className="list-disc [overflow-wrap:anywhere]">
                {line}
              </li>
            ))}
          </ul>
        )}
      </section>

      <div className="grid gap-4 sm:grid-cols-2">
        <Stat label="Similar cases" value={String(st.matches)} hint="Retrieved from the bank" />
        <Stat label="Lead family" value={st.family} hint="Of the closest case" />
      </div>
    </div>
  );
}
