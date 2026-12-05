import { STAGES } from "../derive";

/**
 * Horizontal run progress. `stage` counts the finished stages, so the stage
 * in progress is STAGES[stage]. A negative value means no run yet.
 */
export default function ProgressBar(props: {
  stage: number;
  running: boolean;
  failed: boolean;
}) {
  const { stage, running } = props;
  const finished = stage >= STAGES.length;
  const current = STAGES[Math.min(Math.max(stage, 0), STAGES.length - 1)];
  const status = props.failed
    ? "Stopped"
    : running
      ? `${current}…`
      : finished
        ? "Done"
        : "Ready";

  return (
    <div className="flex h-12 items-center gap-4 border-b border-line bg-card px-4 lg:px-8">
      <ol aria-label="Run progress" className="flex min-w-0 flex-1 gap-2">
        {STAGES.map((name, i) => {
          const done = i < stage;
          const now = i === stage && !finished;
          return (
            <li
              key={name}
              aria-current={now && running ? "step" : undefined}
              className="min-w-0 flex-1"
            >
              <div
                aria-hidden="true"
                className={`h-1.5 rounded-full ${
                  done
                    ? "bg-brand"
                    : now && running
                      ? "animate-pulse bg-brand/50"
                      : now && props.failed
                        ? "bg-fail"
                        : "bg-line"
                }`}
              />
              <div
                className={`mt-1 truncate text-xs ${
                  now && running
                    ? "font-semibold text-ink"
                    : done
                      ? "text-ink"
                      : "text-muted"
                } ${now ? "" : "max-sm:hidden"}`}
              >
                <span className="tabular-nums">{i + 1}</span> {name}
                <span className="sr-only">
                  {done ? " (done)" : now && running ? " (in progress)" : " (waiting)"}
                </span>
              </div>
            </li>
          );
        })}
      </ol>
      <span
        className="w-24 flex-none text-right text-sm font-medium text-muted"
        aria-live="polite"
      >
        {status}
      </span>
    </div>
  );
}
