import { formatTime } from "../derive";
import type { HistoryItem } from "../types";

export default function History(props: {
  items: HistoryItem[];
  error: string;
  onOpen: (runId: string) => void;
}) {
  return (
    <section className="panel p-6" aria-labelledby="history-h">
      <h2 id="history-h" className="mb-4 text-base font-semibold">
        Past runs
      </h2>
      <div role="alert">
        {props.error && (
          <p className="mb-3 rounded-lg border border-fail/30 bg-red-50 px-4 py-2.5 text-fail">
            {props.error}
          </p>
        )}
      </div>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="text-xs uppercase tracking-wider text-muted">
              {["Time", "Dataset", "Query", "Most similar diagnosis", "Mode"].map(
                (h) => (
                  <th key={h} scope="col" className="px-3 pb-3 font-semibold">
                    {h}
                  </th>
                ),
              )}
            </tr>
          </thead>
          <tbody>
            {props.items.map((h) => (
              <tr key={h.run_id} className="border-t border-line hover:bg-brand-tint">
                <td className="px-3 py-3 text-muted">{formatTime(h.created_at)}</td>
                <td className="px-3 py-3">{h.dataset}</td>
                <td className="px-3 py-3" translate="no">
                  <button
                    type="button"
                    className="min-h-11 font-semibold text-brand-text underline underline-offset-2 hover:text-brand-hover"
                    onClick={() => props.onOpen(h.run_id)}
                  >
                    {h.query_id}
                  </button>
                </td>
                <td className="px-3 py-3 font-semibold">{h.lead}</td>
                <td className="px-3 py-3">{h.mode}</td>
              </tr>
            ))}
            {props.items.length === 0 && (
              <tr>
                <td colSpan={5} className="px-3 py-6 text-muted">
                  No past runs yet. Run a query to see it here.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
