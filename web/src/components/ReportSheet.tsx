import { thumbProps } from "../api";
import { formatTime, statsOf } from "../derive";
import type { RunResult, TraceStep } from "../types";

const STATUS_TEXT: Record<TraceStep["status"], string> = {
  info: "Info",
  ok: "OK",
  warn: "Warning",
  fail: "Failed",
};

function Section(props: { n: number; title: string; children: React.ReactNode }) {
  return (
    <section className="mt-5 break-inside-avoid">
      <h2 className="border-b border-black pb-1 text-[11pt] font-bold uppercase tracking-wide">
        {props.n}. {props.title}
      </h2>
      <div className="mt-2">{props.children}</div>
    </section>
  );
}

function Row(props: { k: string; v: React.ReactNode }) {
  return (
    <tr className="align-top">
      <th className="w-44 py-0.5 pr-3 text-left font-semibold">{props.k}</th>
      <td className="py-0.5">{props.v}</td>
    </tr>
  );
}

function Blank(props: { k: string; tall?: boolean }) {
  return (
    <div className="mt-3">
      <div className="text-[9pt] font-semibold">{props.k}</div>
      <div className={`border-b border-black ${props.tall ? "h-16" : "h-6"}`} />
    </div>
  );
}

/** Print-only report. Shown by the print stylesheet, never on screen. */
export default function ReportSheet(props: {
  data: RunResult;
  steps: TraceStep[];
}) {
  const res = props.data;
  const st = statsOf(res, props.steps);
  const printed = new Intl.DateTimeFormat(navigator.languages as string[], {
    dateStyle: "long",
    timeStyle: "short",
  }).format(new Date());
  const verification = props.steps.filter((s) => s.stage === "Verification");
  const flagged = verification.filter(
    (s) => s.status === "warn" || s.status === "fail",
  );
  const modeText =
    String(res.mode).toLowerCase() === "live"
      ? "Live run"
      : "Replay of a recorded run";

  return (
    <article className="mx-auto max-w-[180mm] text-[10pt] leading-snug text-black">
      <header className="flex items-start justify-between border-b-2 border-black pb-2">
        <div>
          <div className="text-[16pt] font-bold" translate="no">
            APS-WSI
          </div>
          <div className="text-[11pt] font-semibold">
            Digital Pathology Similarity Report
          </div>
        </div>
        <div className="text-right text-[9pt]">
          <div>Printed {printed}</div>
          <div translate="no">Run {res.run_id}</div>
        </div>
      </header>

      <p className="mt-3 border border-black p-2 text-[9pt] font-semibold">
        Decision-support output from a research prototype. It lists the most
        similar labelled cases and is not a diagnosis. It has not been
        validated for clinical use and must be reviewed by a qualified
        pathologist.
      </p>

      <Section n={1} title="Specimen and request">
        <table className="w-full">
          <tbody>
            <Row k="Query slide" v={<span translate="no">{res.query_id}</span>} />
            <Row k="Reference dataset" v={res.dataset_name || res.dataset} />
            <Row k="Run time" v={formatTime(res.created_at)} />
            <Row k="Run type" v={modeText} />
            <Row k="Patient and accession no." v="Not recorded in this system" />
            <Row k="Clinical information" v="Not recorded in this system" />
          </tbody>
        </table>
        {res.image && (
          <img
            {...thumbProps(res.image)}
            alt={`Query slide ${res.query_id}`}
            width={320}
            height={240}
            className="mt-3 h-auto w-64 border border-black"
          />
        )}
      </Section>

      <Section n={2} title="Method">
        <p>
          The embedding of the query slide was compared with a labelled
          reference bank. An agent reviewed the candidates with search and
          morphology tools. The five closest cases were then listed, explained,
          and checked by rule checks and a grader.
        </p>
      </Section>

      <Section n={3} title="Result">
        <table className="w-full">
          <tbody>
            <Row
              k="Most similar diagnosis"
              v={<strong>{res.lead.label || "Not available"}</strong>}
            />
            <Row k="Family" v={res.lead.family || "Not available"} />
          </tbody>
        </table>
        {res.cases.length === 0 ? (
          <p className="mt-2">No similar cases were returned.</p>
        ) : (
          <table className="mt-3 w-full border-collapse">
            <thead>
              <tr className="border-y border-black text-left text-[9pt]">
                <th className="py-1 pr-2">Rank</th>
                <th className="py-1 pr-2">Preview</th>
                <th className="py-1 pr-2">Case</th>
                <th className="py-1 pr-2">Diagnosis label</th>
                <th className="py-1">Family</th>
              </tr>
            </thead>
            <tbody>
              {res.cases.map((c, i) => (
                <tr key={c.id} className="break-inside-avoid border-b border-neutral-400 align-middle">
                  <td className="py-1 pr-2 tabular-nums">{i + 1}</td>
                  <td className="py-1 pr-2">
                    <img
                      {...thumbProps(c.image)}
                      alt=""
                      width={64}
                      height={48}
                      className="h-12 w-16 border border-neutral-500 object-cover"
                    />
                  </td>
                  <td className="py-1 pr-2" translate="no">
                    {c.id}
                  </td>
                  <td className="py-1 pr-2">{c.label}</td>
                  <td className="py-1">{c.family}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Section>

      <Section n={4} title="Comment">
        {res.explanation.length === 0 ? (
          <p>No explanation was produced for this run.</p>
        ) : (
          <ol className="list-decimal space-y-1 pl-5">
            {res.explanation.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ol>
        )}
      </Section>

      <Section n={5} title="Verification and audit trail">
        <p>
          {st.checks.total === 0
            ? "No statements were graded for this run."
            : `${st.checks.ok} of ${st.checks.total} statements were supported by the grader; ${st.checks.flagged} flagged.`}{" "}
          The agent took {st.agentSteps} steps.
        </p>
        {flagged.length > 0 && (
          <ul className="mt-1 list-disc pl-5">
            {flagged.map((s, i) => (
              <li key={i}>
                {s.title} ({STATUS_TEXT[s.status]})
              </li>
            ))}
          </ul>
        )}
        <table className="mt-2 w-full border-collapse text-[9pt]">
          <tbody>
            {props.steps.map((s, i) => (
              <tr key={i} className="break-inside-avoid border-b border-neutral-300 align-top">
                <td className="w-24 py-0.5 pr-2 font-semibold">{s.stage}</td>
                <td className="py-0.5 pr-2" translate="no">
                  {s.title}
                </td>
                <td className="w-16 py-0.5 text-right">{STATUS_TEXT[s.status]}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Section>

      <Section n={6} title="Pathologist review">
        <Blank k="Final diagnosis" tall />
        <div className="grid grid-cols-2 gap-6">
          <Blank k="Reviewing pathologist" />
          <Blank k="Date" />
        </div>
        <Blank k="Signature" />
      </Section>

      <footer className="mt-6 border-t border-black pt-2 text-[8pt]">
        Research prototype. Not for clinical use. Images in this report are
        low-resolution previews, not the slide used for retrieval.
      </footer>
    </article>
  );
}
