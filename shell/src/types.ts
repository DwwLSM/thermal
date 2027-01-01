export type StreamKind = "intent" | "execution";

export type LayoutMode = "single" | "split" | "drawer";

export interface EventRecord {
  seq: number;
  ts: string;
  run_id: string;
  stream: StreamKind;
  type: string;
  phase: string;
  tier: string;
  payload: Record<string, unknown>;
}

export interface RunTelemetry {
  run_id: string;
  event_count: number;
  tokens_in: number;
  tokens_out: number;
  iterations: number;
  tier: string;
  rejections: number;
  escalations: number;
  halt_reason: string;
  exit_code: number;
  total_latency_ms: number;
  final_phase: string;
}

export interface PreFilterState {
  passed: boolean;
  errors: string[];
  allowlist: string[];
  acceptance_command: string;
}

export interface IntentAuditState {
  approved: boolean;
  summary: string;
  violations: string[];
}

export interface EscalationReport {
  observed_facts: string[];
  conflict_point: string;
  blocker: string;
}

export interface SessionState {
  run_id: string;
  phase: string;
  tier: string;
  proposal_md: string;
  plan_md: string;
  jsonl_log_path: string;
  diff_artifact_path: string;
  plan_rejections: number;
  conflict_demo: boolean;
  can_rollback: boolean;
  telemetry: RunTelemetry;
  prefilter?: PreFilterState;
  intent_audit?: IntentAuditState;
  escalation?: EscalationReport;
}

export interface ApiReply {
  ok: boolean;
  error?: string;
  state?: SessionState;
}
