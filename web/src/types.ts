export interface ViewInfo {
  id: string;
  name: string;
  view: string;
  query_count: number;
  has_recorded_runs?: boolean;
  expert_opinion_available?: boolean;
}

export interface RankedCase {
  id: string;
  label: string;
  family: string;
  image: string;
}

export interface ToolCallItem {
  id: string;
  tool: string;
  args: string;
  reason: string;
}

export interface TraceStep {
  stage: string;
  title: string;
  lines: string[];
  status: "info" | "ok" | "warn" | "fail";
}

export interface QueryGroups {
  tool_using: string[];
  quick: string[];
}

export interface RunResult {
  run_id: string;
  created_at: string;
  dataset: string;
  dataset_name: string;
  query_id: string;
  image: string;
  mode: string;
  expert_opinion_enabled?: boolean;
  lead: {
    label: string;
    family: string;
  };
  cases: RankedCase[];
  explanation: string[];
  steps?: TraceStep[];
  calls?: ToolCallItem[];
}

export interface HistoryItem {
  run_id: string;
  created_at: string;
  dataset: string;
  dataset_id: string;
  query_id: string;
  lead: string;
  mode: string;
}
