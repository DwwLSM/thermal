export type StreamKind = "intent" | "execution";

export type LayoutMode = "single" | "split" | "drawer";

export type StageMode = "intent" | "execution";

export type InspectorTab = "files" | "docs" | "trajectory" | "preview";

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

export type GuaranteeVerdict = "PASS" | "WARN" | "FAIL";

export interface GuaranteeCheck {
  guarantee: string;
  status: GuaranteeVerdict;
  evidence: string;
}

export interface VerificationCommandEvidence {
  command: string;
  exit_code: number;
  summary?: string;
  stdout_preview?: string;
  stderr_preview?: string;
}

export interface PreviewDiagnostics {
  php_lint_ok?: boolean;
  http_status?: number;
  php_errors?: number;
  console_errors?: number;
  sql_count?: number;
}

export interface DeliveryReport {
  verdict: GuaranteeVerdict;
  summary: string;
  checks: GuaranteeCheck[];
  changed_files: string[];
  verification_commands: VerificationCommandEvidence[];
  preview_diagnostics?: PreviewDiagnostics;
  residual_notes: string[];
  generated_at: string;
  auditor: "llm" | "deterministic";
}

export type TemplateRuntimeKind = "none" | "php-preview";

export interface IntentTemplateParam {
  name: string;
  label?: string;
  default_value?: string;
  description?: string;
}

export interface IntentTemplate {
  slug: string;
  title: string;
  description: string;
  track: string;
  runtime?: TemplateRuntimeKind;
  params: IntentTemplateParam[];
  body: string;
  updated_at: string;
  builtin?: boolean;
}

export interface TemplatesReply {
  ok: boolean;
  templates_dir?: string;
  templates?: IntentTemplate[];
  template?: IntentTemplate;
  error?: string;
}

export interface TemplateInstantiateReply {
  ok: boolean;
  slug?: string;
  proposal_md?: string;
  state?: SessionState;
  error?: string;
}

export interface WorkspaceInfo {
  path: string;
  exists: boolean;
  is_git_repo: boolean;
  is_clean: boolean;
  branch: string;
}

export interface WorkspaceTreeEntry {
  name: string;
  path: string;
  type: "dir" | "file";
  bytes: number;
  modified?: boolean;
}

export interface WorkspaceTreeReply {
  ok: boolean;
  path?: string;
  entries?: WorkspaceTreeEntry[];
  error?: string;
}

export interface WorkspaceFileReply {
  ok: boolean;
  path?: string;
  bytes?: number;
  binary?: boolean;
  truncated?: boolean;
  content?: string;
  error?: string;
}

export interface WorkspaceGitReply {
  ok: boolean;
  workspace?: WorkspaceInfo;
  status_lines?: string[];
  diff?: string;
  error?: string;
}

export interface IntentChatMessage {
  role: "user" | "assistant";
  content: string;
  reasoning?: string;
  ts: string;
}

export interface SessionSummary {
  id: string;
  title: string;
  workspace_path: string;
  updated_at: string;
  phase: string;
  tier: string;
  message_count: number;
  event_count: number;
}

export interface SessionsReply {
  ok: boolean;
  active_session_id?: string;
  sessions?: SessionSummary[];
  error?: string;
}

export interface SessionLoadReply {
  ok: boolean;
  state?: SessionState;
  events?: EventRecord[];
  error?: string;
}

export interface EndpointCompat {
  supports_developer_role: boolean;
  max_tokens_field: string;
  thinking_format: string;
}

export interface MaskedEndpointConfig {
  base_url: string;
  api_key_env: string;
  has_api_key: boolean;
  api_key_source: "config" | "env" | "none";
  api_key_masked: string;
  model: string;
  timeout_ms: number;
  compat: EndpointCompat;
}

export interface MaskedProviderProfile {
  id: string;
  name: string;
  preset: string;
  base_url: string;
  api_key_env: string;
  has_api_key: boolean;
  api_key_source: "config" | "env" | "none";
  api_key_masked: string;
  models: string[];
  timeout_ms: number;
  compat: EndpointCompat;
}

export type ExecutionMode = "read-only" | "workspace-write" | "danger-full-access";

export type IsolationLevel = "full" | "partial" | "none";

export interface SandboxCapabilities {
  level: IsolationLevel;
  backend: string;
  os: string;
  process_tree_kill: boolean;
  env_scrubbing: boolean;
  network_isolated: boolean;
  filesystem_confined: boolean;
  detail: string;
}

export interface SandboxInfoReply {
  ok: boolean;
  capabilities: SandboxCapabilities;
  mode: ExecutionMode;
  strict_mode: boolean;
  allow_network: boolean;
  error?: string;
}

export interface SecretMetadata {
  name: string;
  masked_preview: string;
  enabled: boolean;
  updated_at: string;
  storage_backend?: string;
}

export interface SecretsReply {
  ok: boolean;
  backend?: string;
  secrets?: SecretMetadata[];
  session_only?: boolean;
  error?: string;
}

export interface PermissionsConfig {
  executing_allowlist: string[];
  deny_patterns?: string[];
  ask_patterns?: string[];
  execution_mode?: ExecutionMode;
  strict_mode?: boolean;
  allow_network?: boolean;
  max_iterations: number;
  max_plan_rejections: number;
  auto_rollback: boolean;
}

export interface MaskedUserConfig {
  config_path: string;
  l1: MaskedEndpointConfig;
  l2: MaskedEndpointConfig;
  intent?: MaskedEndpointConfig;
  providers?: MaskedProviderProfile[];
  intent_provider_id?: string;
  l1_provider_id?: string;
  l2_provider_id?: string;
  permissions?: PermissionsConfig;
  sandbox?: SandboxCapabilities;
  planner_tier: "L1" | "L2";
  workspace_path: string;
  recent_workspaces: string[];
  mock_mode: boolean;
}

export interface ConfigReply {
  ok: boolean;
  error?: string;
  config?: MaskedUserConfig;
  workspace?: WorkspaceInfo;
}

export interface ConfigTestReply {
  ok: boolean;
  http_status: number;
  latency_ms: number;
  model: string;
  base_url: string;
  reply_preview?: string;
  error?: string;
}

export interface WorkspaceReply {
  ok: boolean;
  error?: string;
  supported?: boolean;
  cancelled?: boolean;
  workspace?: WorkspaceInfo;
  recent_workspaces?: string[];
}

export interface SessionState {
  run_id: string;
  title?: string;
  phase: string;
  tier: string;
  busy: boolean;
  status_message: string;
  proposal_md: string;
  plan_md: string;
  active_runtime?: TemplateRuntimeKind;
  diff_preview: string;
  jsonl_log_path: string;
  diff_artifact_path: string;
  plan_rejections: number;
  conflict_demo: boolean;
  mock_mode: boolean;
  can_rollback: boolean;
  workspace: WorkspaceInfo;
  intent_messages: IntentChatMessage[];
  telemetry: RunTelemetry;
  prefilter?: PreFilterState;
  intent_audit?: IntentAuditState;
  escalation?: EscalationReport;
  delivery_report?: DeliveryReport;
}

export interface ApiReply {
  ok: boolean;
  error?: string;
  reply?: string;
  reasoning?: string;
  streaming?: boolean;
  proposal_updated?: boolean;
  template_saved?: string;
  state?: SessionState;
}

export interface WebGpuStatus {
  supported: boolean;
  adapterInfo?: string;
  state: "unloaded" | "loading" | "ready" | "error";
  modelId: string;
  progress: number;
  progressText: string;
  cached?: boolean;
  error?: string;
}

export interface LocalEngineStatus {
  connected: boolean;
  url: string;
  version?: string;
  error?: string;
}

export interface PhpPreviewStatus {
  ready: boolean;
  loading: boolean;
  url: string;
  status: number;
  title: string;
  phpErrorCount: number;
  consoleErrorCount: number;
  sqlCount: number;
  embedUrl: string;
  error?: string;
}
