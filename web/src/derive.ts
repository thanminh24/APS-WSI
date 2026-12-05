import type { RunResult, TraceStep } from "./types";

export const STAGES = [
  "Retrieval",
  "Agent",
  "Layout",
  "Explanation",
  "Verification",
];

export function stepsOf(data: RunResult): TraceStep[] {
  if (data.steps) return data.steps;
  return (data.calls || []).map((c) => ({
    stage: "Agent",
    title: `${c.id} ${c.tool}(${c.args})`,
    lines: [c.reason],
    status: "info" as const,
  }));
}

export interface RunStats {
  matches: number;
  family: string;
  agentSteps: number;
  checks: { total: number; ok: number; flagged: number };
}

/** Numbers shown in the stat cards, all taken from the run itself. */
export function statsOf(data: RunResult, steps: TraceStep[]): RunStats {
  const checks = steps.filter((s) => s.stage === "Verification");
  const flagged = checks.filter(
    (s) => s.status === "warn" || s.status === "fail",
  ).length;
  return {
    matches: data.cases.length,
    family: data.lead.family,
    agentSteps: steps.filter((s) => s.stage === "Agent").length,
    checks: {
      total: checks.length,
      ok: checks.length - flagged,
      flagged,
    },
  };
}

export function formatTime(raw: string): string {
  const d = new Date(raw);
  if (Number.isNaN(d.getTime())) return raw;
  return new Intl.DateTimeFormat(navigator.languages as string[], {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(d);
}
