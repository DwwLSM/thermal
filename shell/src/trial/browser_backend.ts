import type { ThermalBackend, VirtualFileEntry } from "../backend";
import type {
  ApiReply,
  ConfigReply,
  ConfigTestReply,
  DeliveryReport,
  EscalationReport,
  EventRecord,
  GuaranteeCheck,
  GuaranteeVerdict,
  IntentAuditState,
  IntentChatMessage,
  IntentTemplateParam,
  PhpPreviewStatus,
  PreFilterState,
  PreviewDiagnostics,
  RunTelemetry,
  SandboxInfoReply,
  SecretsReply,
  SessionLoadReply,
  SessionsReply,
  SessionState,
  SessionSummary,
  StreamKind,
  TemplateInstantiateReply,
  TemplateRuntimeKind,
  TemplatesReply,
  VerificationCommandEvidence,
  WebGpuStatus,
  WorkspaceFileReply,
  WorkspaceGitReply,
  WorkspaceInfo,
  WorkspaceReply,
  WorkspaceTreeEntry,
  WorkspaceTreeReply,
} from "../types";
import {
  BrowserToolRuntime,
  runPostExecutionDeterministicAudit,
  runStage1PreFilter,
  runStage2DeterministicAudit,
} from "./gates";
import {
  BrowserTrialSettings,
  callBrowserOpenAi,
  ChatCompletionResult,
  ChatMessageParam,
  createBuiltInThermalQ4Provider,
  createBuiltInWebGpuProvider,
  loadTrialSettings,
  resolveRoleEndpoint,
  saveTrialSettings,
  StoredEndpoint,
  StoredProviderProfile,
  testBrowserEndpoint,
  toMaskedUserConfig,
} from "./openai_browser";
import { BrowserSessionStore, PersistedSession } from "./session_store";
import { BrowserSecretVault } from "./secret_vault";
import {
  BrowserTemplateStore,
  extractTemplateFromReply,
  renderTemplateBody,
} from "./template_store";
import {
  DEFAULT_TRIAL_PROPOSAL,
  pickLocalDirectoryIntoVfs,
  VirtualWorkspace,
} from "./vfs";
import {
  WEBGPU_DEFAULT_MODEL,
  WEBGPU_PROVIDER_ID,
  WebLlmBrowserEngine,
} from "./webllm_engine";
import {
  THERMAL_Q4_DEFAULT_BASE_URL,
  THERMAL_Q4_DEFAULT_MODEL,
  THERMAL_Q4_PROVIDER_ID,
  ThermalQ4BrowserEngine,
} from "./thermal_q4_engine";
import { PhpPreviewBridge } from "./php_preview_bridge";
import { buildZipBlob } from "./zip";

const L1_SYSTEM_PROMPT = [
  "1. Execute only the approved plan.md within the listed file allowlist.",
  "2. Call read_file before editing existing files (brand-new files in the allowlist may be created directly with write_file).",
  "3. Cite observed file paths and command outputs; treat unobserved facts as unverified.",
  "4. Never modify plan.md or proposal.md during execution or expand scope.",
  "5. On any premise conflict, blocker, or forced workaround, stop immediately and call escalate.",
  "6. Report completion only after run_cmd on the acceptance command exits with code 0.",
].join("\n");

const L2_SYSTEM_PROMPT = [
  "1. Operate strictly within proposal.md invariants and Non-Goals.",
  "2. In Planning, inspect existing target files as needed and call draft_plan with required sections: ## allowlist, ## cited_files_and_symbols, ## milestones_or_steps, ## acceptance_command (for brand-new files not yet in the workspace, call draft_plan directly).",
  "3. In Executing, follow plan.md and call read_file before editing existing files.",
  "4. If a premise conflict appears, diagnose root cause from observed files and call update_plan before editing newly needed files.",
  "5. Report completion only with exit code 0 evidence from run_cmd.",
].join("\n");

const INTENT_SYSTEM_PROMPT = [
  "You are Thermal's Proactive Intent collaborator (UpwardOps) for requirements, invariants, and verifiable guarantees.",
  "1. Before emitting proposal.md, check whether the user's request leaves open product, data/schema, UI/UX, security/auth, or acceptance choices.",
  "2. If important choices are open and the user has not explicitly asked to generate proposal.md immediately, ask 2-4 concise, numbered clarifying questions (each with a concrete recommended default) instead of silently guessing.",
  "3. Once intent and guarantees are aligned (or when asked to generate proposal.md), output a complete ```markdown fenced block starting with '# Proposal' containing '## Objective', '## Invariants', '## Non-Goals', and '## Acceptance'.",
  "4. If the user asks to create a reusable Intent & Guarantee Template for a domain/track, clarify goals, parameters (`{{param}}`), invariants/guarantees, Non-Goals, and acceptance checks, then emit a ```template fenced block with `---` frontmatter (`slug`, `title`, `description`, `track`, `params`) followed by the parameterized `# Proposal` markdown.",
].join("\n");

function deriveTitle(text: string): string {
  const first = text.split(/\r?\n/)[0] ?? "";
  const cleaned = first.replace(/[#`*]/g, "").trim().slice(0, 48);
  return cleaned || "New Session";
}

function makeToolSchemas(
  phase: "Planning" | "Executing",
  tier: "L1" | "L2",
  includePhpTools = false
): Record<string, unknown>[] {
  const readFile = {
    type: "function",
    function: {
      name: "read_file",
      description: "Read a file inside workspace (optionally with start_line/end_line) and record its SHA-256 hash.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          start_line: { type: "integer" },
          end_line: { type: "integer" },
        },
        required: ["path"],
      },
    },
  };
  const listDir = {
    type: "function",
    function: {
      name: "list_dir",
      description: "List files and subdirectories inside workspace.",
      parameters: {
        type: "object",
        properties: { path: { type: "string" } },
      },
    },
  };
  const globTool = {
    type: "function",
    function: {
      name: "glob",
      description: "Find files matching a glob pattern (e.g. '**/*.js', 'src/*').",
      parameters: {
        type: "object",
        properties: { pattern: { type: "string" } },
        required: ["pattern"],
      },
    },
  };
  const searchRepo = {
    type: "function",
    function: {
      name: "search_repo",
      description: "Search text across files in the workspace (grep).",
      parameters: {
        type: "object",
        properties: {
          query: { type: "string" },
          path: { type: "string" },
        },
        required: ["query"],
      },
    },
  };
  const runCmd = {
    type: "function",
    function: {
      name: "run_cmd",
      description:
        "Run an allowlisted command in the sandboxed runner (e.g. 'node tests/test_math.js', 'npm test', 'check', 'ls', 'git status').",
      parameters: {
        type: "object",
        properties: {
          command: { type: "string" },
          timeout_ms: { type: "integer" },
        },
        required: ["command"],
      },
    },
  };

  if (phase === "Planning") {
    return [
      readFile,
      listDir,
      globTool,
      searchRepo,
      runCmd,
      {
        type: "function",
        function: {
          name: "draft_plan",
          description:
            "Write plan.md with required sections: ## allowlist, ## cited_files_and_symbols, ## milestones_or_steps, ## acceptance_command.",
          parameters: {
            type: "object",
            properties: { content: { type: "string" } },
            required: ["content"],
          },
        },
      },
    ];
  }

  const editFile = {
    type: "function",
    function: {
      name: "edit_file",
      description:
        "Edit an allowlisted file after calling read_file. Provide { path, old_text, new_text } or { path, content }. Returns unified diff.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          old_text: { type: "string" },
          new_text: { type: "string" },
          content: { type: "string" },
        },
        required: ["path"],
      },
    },
  };
  const writeFile = {
    type: "function",
    function: {
      name: "write_file",
      description: "Create or overwrite an allowlisted file after observing it via read_file.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          content: { type: "string" },
        },
        required: ["path", "content"],
      },
    },
  };

  const phpTools = [
    {
      type: "function",
      function: {
        name: "php_lint",
        description: "Sync VFS and run php -l syntax check (optional path; omits path to lint all .php files).",
        parameters: { type: "object", properties: { path: { type: "string" } } },
      },
    },
    {
      type: "function",
      function: {
        name: "php_db",
        description: "Inspect, query, or reset the isolated preview SQLite database.",
        parameters: {
          type: "object",
          properties: {
            action: { type: "string", enum: ["inspect", "query", "reset"] },
            sql: { type: "string" },
            dbId: { type: "string" },
          },
          required: ["action"],
        },
      },
    },
    {
      type: "function",
      function: {
        name: "browser_action",
        description: "Drive the live PHP preview iframe: goto(url), click(selector), fill(selector,value), submit(selector?), snapshot(), eval(expression).",
        parameters: {
          type: "object",
          properties: {
            action: { type: "string", enum: ["goto", "click", "fill", "submit", "snapshot", "eval"] },
            url: { type: "string" },
            selector: { type: "string" },
            value: { type: "string" },
            expression: { type: "string" },
          },
          required: ["action"],
        },
      },
    },
  ];

  if (tier === "L1") {
    // Physically omit update_plan for L1
    return [
      readFile,
      listDir,
      globTool,
      searchRepo,
      editFile,
      writeFile,
      runCmd,
      ...(includePhpTools ? phpTools : []),
      {
        type: "function",
        function: {
          name: "escalate",
          description: "Stop L1 mutations and escalate a premise conflict or allowlist blocker to L2.",
          parameters: {
            type: "object",
            properties: {
              observed_facts: { type: "array", items: { type: "string" } },
              conflict_point: { type: "string" },
              blocker: { type: "string" },
            },
            required: ["observed_facts", "conflict_point", "blocker"],
          },
        },
      },
    ];
  }

  return [
    readFile,
    listDir,
    globTool,
    searchRepo,
    editFile,
    writeFile,
    runCmd,
    ...(includePhpTools ? phpTools : []),
    {
      type: "function",
      function: {
        name: "update_plan",
        description:
          "Update plan.md with grounded file/symbol citations and expanded allowlist; automatically re-runs PreFilter + Intent Audit.",
        parameters: {
          type: "object",
          properties: {
            content: { type: "string" },
            citations: { type: "array", items: { type: "string" } },
          },
          required: ["content"],
        },
      },
    },
  ];
}

function extractProposalMarkdown(text: string): string | null {
  const fenced = text.match(/```(?:markdown|md)?\s*\n([\s\S]*?)\n```/i);
  const block = fenced?.[1];
  if (block && block.includes("#")) {
    return block.trim() + "\n";
  }
  const headingIdx = text.indexOf("# Proposal");
  if (headingIdx >= 0) {
    return text.slice(headingIdx).trim() + "\n";
  }
  return null;
}

function sleep(ms: number): Promise<void> {
  return new Promise((r) => window.setTimeout(r, ms));
}

export class BrowserTrialBackend implements ThermalBackend {
  readonly mode = "trial" as const;

  private settings: BrowserTrialSettings;
  private readonly vfs: VirtualWorkspace;
  private readonly runtime: BrowserToolRuntime;
  private readonly store: BrowserSessionStore;
  private readonly templateStore: BrowserTemplateStore;
  private readonly vault: BrowserSecretVault;
  private readonly webllm: WebLlmBrowserEngine;
  private readonly thermalQ4: ThermalQ4BrowserEngine;
  private readonly phpPreview: PhpPreviewBridge;
  private recentWorkspaces: string[];
  private initPromise: Promise<void>;
  private activeAbort: AbortController | null = null;
  private stopFlag = false;

  private runId = `web-${Date.now()}`;
  private title = "New Session";
  private phase = "Idle";
  private tier: "L1" | "L2" = "L2";
  private busy = false;
  private statusMessage = "Ready";
  private proposalMd = DEFAULT_TRIAL_PROPOSAL;
  private planMd = "";
  private activeRuntime: TemplateRuntimeKind = "none";
  private planRejections = 0;
  private conflictDemo = false;
  private intentMessages: IntentChatMessage[] = [];
  private prefilter?: PreFilterState;
  private intentAudit?: IntentAuditState;
  private escalation?: EscalationReport;
  private deliveryReport?: DeliveryReport;

  private events: EventRecord[] = [];
  private seq = 0;
  private onEventCb: ((ev: EventRecord) => void) | null = null;
  private onConnCb: ((connected: boolean) => void) | null = null;

  constructor() {
    this.settings = loadTrialSettings();
    this.vfs = new VirtualWorkspace("vfs://starter-calc", false);
    this.runtime = new BrowserToolRuntime(this.vfs);
    this.runtime.setExecutingCmdAllowlist(this.settings.permissions.executing_allowlist);
    this.runtime.setPolicy({
      mode: this.settings.permissions.execution_mode ?? "workspace-write",
      denyPatterns: this.settings.permissions.deny_patterns ?? [],
      askPatterns: this.settings.permissions.ask_patterns ?? [],
    });
    this.store = new BrowserSessionStore();
    this.templateStore = new BrowserTemplateStore();
    this.vault = new BrowserSecretVault();
    this.runtime.setSecretHooks(
      () => this.vault.getAuthorizedEnvMap(),
      (text) => this.vault.redactString(text)
    );
    this.webllm = new WebLlmBrowserEngine();
    this.thermalQ4 = new ThermalQ4BrowserEngine();
    this.phpPreview = new PhpPreviewBridge();
    this.recentWorkspaces = ["vfs://starter-calc"];
    this.tier = this.settings.planner_tier;
    this.initPromise = this.hydrateSessions();
  }

  private async hydrateSessions(): Promise<void> {
    const saved = await this.store.listAll();
    const activeId = this.store.getActiveSessionId();
    const target =
      (activeId ? saved.find((s) => s.id === activeId) : null) ?? saved[0] ?? null;

    if (target) {
      this.applyPersistedSession(target);
      if (this.proposalMd) {
        this.vfs.write("proposal.md", this.proposalMd);
      }
      if (this.planMd) {
        this.vfs.write("plan.md", this.planMd);
      }
    } else {
      await this.persistCurrentSession();
    }
  }

  private applyPersistedSession(s: PersistedSession): void {
    this.runId = s.id;
    this.title = s.title || "New Session";
    this.phase = s.phase || "Idle";
    this.tier = s.tier === "L1" ? "L1" : "L2";
    this.statusMessage = s.status_message || "Ready";
    this.proposalMd = s.proposal_md ?? DEFAULT_TRIAL_PROPOSAL;
    this.planMd = s.plan_md ?? "";
    this.activeRuntime = s.active_runtime === "php-preview" ? "php-preview" : "none";
    this.planRejections = s.plan_rejections ?? 0;
    this.conflictDemo = Boolean(s.conflict_demo);
    this.intentMessages = Array.isArray(s.intent_messages) ? [...s.intent_messages] : [];
    this.events = Array.isArray(s.events) ? [...s.events] : [];
    this.seq = s.seq ?? this.events.length;
    this.prefilter = s.prefilter;
    this.intentAudit = s.intent_audit;
    this.escalation = s.escalation;
    this.deliveryReport = s.delivery_report;
    this.busy = false;
    this.store.setActiveSessionId(this.runId);
  }

  private async persistCurrentSession(): Promise<void> {
    const rec: PersistedSession = {
      id: this.runId,
      title: this.title,
      workspace_path: this.vfs.name,
      updated_at: new Date().toISOString(),
      phase: this.phase,
      tier: this.tier,
      status_message: this.statusMessage,
      proposal_md: this.proposalMd,
      plan_md: this.planMd,
      active_runtime: this.activeRuntime,
      plan_rejections: this.planRejections,
      conflict_demo: this.conflictDemo,
      intent_messages: [...this.intentMessages],
      events: [...this.events],
      seq: this.seq,
      prefilter: this.prefilter,
      intent_audit: this.intentAudit,
      escalation: this.escalation,
      delivery_report: this.deliveryReport,
    };
    this.store.setActiveSessionId(this.runId);
    await this.store.put(rec);
  }

  // WebGPU lifecycle hooks
  getWebGpuStatus(): WebGpuStatus {
    return this.webllm.getStatus();
  }

  subscribeWebGpu(cb: (status: WebGpuStatus) => void): () => void {
    return this.webllm.subscribe(cb);
  }

  async loadWebGpuModel(modelId?: string): Promise<WebGpuStatus> {
    const prov = this.settings.providers.find((p) => p.id === WEBGPU_PROVIDER_ID);
    const chosen = modelId || prov?.models[0] || WEBGPU_DEFAULT_MODEL;
    return this.webllm.loadModel(chosen);
  }

  async unloadWebGpuModel(): Promise<WebGpuStatus> {
    return this.webllm.unloadModel();
  }

  getThermalQ4Status(): WebGpuStatus {
    return this.thermalQ4.getStatus();
  }

  subscribeThermalQ4(cb: (status: WebGpuStatus) => void): () => void {
    return this.thermalQ4.subscribe(cb);
  }

  async loadThermalQ4Model(options?: {
    baseUrl?: string;
    modelId?: string;
    syncNgramMode?: "eager" | "background" | "skip" | "bypass";
  }): Promise<WebGpuStatus> {
    const prov = this.settings.providers.find((p) => p.id === THERMAL_Q4_PROVIDER_ID);
    const baseUrl = options?.baseUrl?.trim() || prov?.base_url || THERMAL_Q4_DEFAULT_BASE_URL;
    const modelId = options?.modelId?.trim() || prov?.models[0] || THERMAL_Q4_DEFAULT_MODEL;
    if (prov && options?.baseUrl?.trim() && prov.base_url !== baseUrl) {
      prov.base_url = baseUrl;
      saveTrialSettings(this.settings);
    }
    return this.thermalQ4.loadModel({ baseUrl, modelId, syncNgramMode: options?.syncNgramMode });
  }

  async unloadThermalQ4Model(): Promise<WebGpuStatus> {
    return this.thermalQ4.unloadModel();
  }

  getLocalEngineUrl(): string {
    return this.settings.local_engine_url;
  }

  setLocalEngineUrl(url: string): void {
    this.settings.local_engine_url = url.trim() || "http://127.0.0.1:7788";
    saveTrialSettings(this.settings);
  }

  private workspaceInfo(): WorkspaceInfo {
    const isDisk = this.vfs.isDiskBacked();
    return {
      path: this.vfs.name,
      exists: true,
      is_git_repo: true,
      is_clean: this.vfs.isClean(),
      branch: isDisk
        ? this.vfs.isReadWriteDisk()
          ? "local-rw"
          : "local-ro"
        : "vfs-snapshot",
    };
  }

  private deriveTelemetry(): RunTelemetry {
    let tokensIn = 0;
    let tokensOut = 0;
    let iterations = 0;
    let rejections = 0;
    let escalations = 0;
    let haltReason = "";
    let exitCode = -1;
    let totalLatency = 0;
    let latestTier: string = this.tier;
    let finalPhase: string = this.phase;

    for (const ev of this.events) {
      if (ev.tier) latestTier = ev.tier;
      if (ev.phase) finalPhase = ev.phase;
      if (ev.type === "llm_turn") {
        iterations += 1;
        tokensIn += Number(ev.payload.tokens_in ?? 0);
        tokensOut += Number(ev.payload.tokens_out ?? 0);
        totalLatency += Number(ev.payload.latency_ms ?? 0);
      } else if (ev.type === "prefilter_rejected" || ev.type === "intent_audit_rejected") {
        rejections += 1;
      } else if (ev.type === "escalated") {
        escalations += 1;
      } else if (ev.type === "circuit_breaker_halt") {
        haltReason = String(ev.payload.reason ?? "halted");
      } else if (ev.type === "verification_result") {
        exitCode = Number(ev.payload.exit_code ?? exitCode);
        totalLatency += Number(ev.payload.duration_ms ?? 0);
      } else if (ev.type === "run_finished") {
        exitCode = Number(ev.payload.exit_code ?? exitCode);
      }
    }

    return {
      run_id: this.runId,
      event_count: this.events.length,
      tokens_in: tokensIn,
      tokens_out: tokensOut,
      iterations,
      tier: latestTier,
      rejections,
      escalations,
      halt_reason: haltReason,
      exit_code: exitCode,
      total_latency_ms: totalLatency,
      final_phase: finalPhase,
    };
  }

  private snapshotState(): SessionState {
    return {
      run_id: this.runId,
      title: this.title,
      phase: this.phase,
      tier: this.tier,
      busy: this.busy,
      status_message: this.statusMessage,
      proposal_md: this.proposalMd,
      plan_md: this.planMd,
      active_runtime: this.activeRuntime,
      diff_preview: this.vfs.unifiedDiff(),
      jsonl_log_path: `indexeddb://${this.runId}.jsonl`,
      diff_artifact_path: `indexeddb://${this.runId}.diff`,
      plan_rejections: this.planRejections,
      conflict_demo: this.conflictDemo,
      mock_mode: this.settings.mock_mode,
      can_rollback: this.vfs.canRollback(),
      workspace: this.workspaceInfo(),
      intent_messages: [...this.intentMessages],
      telemetry: this.deriveTelemetry(),
      prefilter: this.prefilter,
      intent_audit: this.intentAudit,
      escalation: this.escalation,
      delivery_report: this.deliveryReport,
    };
  }

  private emitEphemeral(stream: StreamKind, type: string, payload: Record<string, unknown>): void {
    if (!this.onEventCb) return;
    this.onEventCb({
      seq: 0,
      ts: new Date().toISOString(),
      run_id: this.runId,
      stream,
      type,
      phase: this.phase,
      tier: this.tier,
      payload,
    });
  }

  private emit(
    stream: StreamKind,
    type: string,
    payload: Record<string, unknown>,
    phaseOverride?: string,
    tierOverride?: string
  ): EventRecord {
    const rec: EventRecord = {
      seq: ++this.seq,
      ts: new Date().toISOString(),
      run_id: this.runId,
      stream,
      type,
      phase: phaseOverride ?? this.phase,
      tier: tierOverride ?? this.tier,
      payload: this.vault.redactValue(payload),
    };
    this.events.push(rec);
    if (this.onEventCb) {
      this.onEventCb(rec);
    }
    return rec;
  }

  connectEvents(
    onEvent: (event: EventRecord) => void,
    onConnectionChange: (connected: boolean) => void
  ): void {
    this.onEventCb = onEvent;
    this.onConnCb = onConnectionChange;
    onConnectionChange(true);
    void this.initPromise.then(() => {
      for (const ev of this.events) {
        onEvent(ev);
      }
    });
  }

  disconnectEvents(): void {
    this.onEventCb = null;
    if (this.onConnCb) {
      this.onConnCb(false);
      this.onConnCb = null;
    }
  }

  async getState(): Promise<SessionState | null> {
    await this.initPromise;
    return this.snapshotState();
  }

  async getConfig(): Promise<ConfigReply> {
    await this.initPromise;
    return {
      ok: true,
      config: toMaskedUserConfig(this.settings, this.vfs.name, this.recentWorkspaces),
      workspace: this.workspaceInfo(),
    };
  }

  async getSandboxInfo(): Promise<SandboxInfoReply> {
    await this.initPromise;
    return {
      ok: true,
      capabilities: {
        level: "partial",
        backend: "browser-web-worker",
        os: "browser",
        process_tree_kill: true,
        env_scrubbing: true,
        network_isolated: false,
        filesystem_confined: true,
        detail: "Browser sandboxed Web Worker + VFS/FileSystemAccess isolation + IndexedDB Web Crypto vault",
      },
      mode: this.settings.permissions.execution_mode ?? "workspace-write",
      strict_mode: Boolean(this.settings.permissions.strict_mode),
      allow_network: Boolean(this.settings.permissions.allow_network),
    };
  }

  async listSecrets(): Promise<SecretsReply> {
    await this.initPromise;
    const secrets = await this.vault.listMetadata();
    return {
      ok: true,
      backend: this.vault.getBackendLabel(),
      session_only: this.vault.isSessionOnly(),
      secrets,
    };
  }

  async setSecret(name: string, value: string, enabled = true): Promise<SecretsReply> {
    await this.initPromise;
    const res = await this.vault.setSecret(name, value, enabled);
    return {
      ok: res.ok,
      error: res.error,
      backend: this.vault.getBackendLabel(),
      session_only: this.vault.isSessionOnly(),
      secrets: res.secrets,
    };
  }

  async toggleSecret(name: string, enabled: boolean): Promise<SecretsReply> {
    await this.initPromise;
    const res = await this.vault.toggleSecret(name, enabled);
    return {
      ok: res.ok,
      error: res.error,
      backend: this.vault.getBackendLabel(),
      session_only: this.vault.isSessionOnly(),
      secrets: res.secrets,
    };
  }

  async deleteSecret(name: string): Promise<SecretsReply> {
    await this.initPromise;
    const res = await this.vault.deleteSecret(name);
    return {
      ok: res.ok,
      error: res.error,
      backend: this.vault.getBackendLabel(),
      session_only: this.vault.isSessionOnly(),
      secrets: res.secrets,
    };
  }

  async setVaultSessionOnly(sessionOnly: boolean): Promise<SecretsReply> {
    await this.initPromise;
    await this.vault.setSessionOnly(sessionOnly);
    return this.listSecrets();
  }

  private isWebGpuEndpoint(ep: StoredEndpoint): boolean {
    return ep.provider_id === WEBGPU_PROVIDER_ID || ep.preset === "webgpu" || ep.base_url === "webgpu://local";
  }

  private isThermalQ4Endpoint(ep: StoredEndpoint): boolean {
    return ep.provider_id === THERMAL_Q4_PROVIDER_ID || ep.preset === "thermal-q4";
  }

  private async callModel(
    ep: StoredEndpoint,
    messages: ChatMessageParam[],
    options: {
      tools?: Record<string, unknown>[];
      maxTokens?: number;
      temperature?: number;
      streamKind: StreamKind;
    }
  ): Promise<ChatCompletionResult> {
    const onTextDelta = (delta: string) => {
      if (this.stopFlag) return;
      this.emitEphemeral(
        options.streamKind,
        options.streamKind === "intent" ? "intent_chat_delta" : "exec_text_delta",
        { delta }
      );
    };
    const onReasoningDelta = (delta: string) => {
      if (this.stopFlag) return;
      this.emitEphemeral(
        options.streamKind,
        options.streamKind === "intent" ? "intent_reasoning_delta" : "exec_reasoning_delta",
        { delta }
      );
    };

    if (this.isWebGpuEndpoint(ep)) {
      return this.webllm.streamChatCompletion(ep.model || WEBGPU_DEFAULT_MODEL, messages, {
        tools: options.tools,
        maxTokens: options.maxTokens,
        temperature: options.temperature,
        onTextDelta,
        onReasoningDelta,
      });
    }

    if (this.isThermalQ4Endpoint(ep)) {
      this.activeAbort = new AbortController();
      try {
        return await this.thermalQ4.streamChatCompletion(ep.model || THERMAL_Q4_DEFAULT_MODEL, messages, {
          tools: options.tools,
          maxTokens: options.maxTokens,
          temperature: options.temperature,
          signal: this.activeAbort.signal,
          onTextDelta,
          onReasoningDelta,
        });
      } finally {
        this.activeAbort = null;
      }
    }

    this.activeAbort = new AbortController();
    try {
      return await callBrowserOpenAi(ep, messages, {
        tools: options.tools,
        maxTokens: options.maxTokens,
        temperature: options.temperature,
        stream: true,
        signal: this.activeAbort.signal,
        onTextDelta,
        onReasoningDelta,
      });
    } finally {
      this.activeAbort = null;
    }
  }

  async saveConfig(payload: Record<string, unknown>): Promise<ConfigReply> {
    await this.initPromise;

    if (Array.isArray(payload.providers)) {
      const existingById = new Map(this.settings.providers.map((p) => [p.id, p]));
      const nextProviders: StoredProviderProfile[] = [];
      for (const item of payload.providers) {
        if (!item || typeof item !== "object") continue;
        const raw = item as Record<string, unknown>;
        const id = String(raw.id ?? "").trim();
        if (!id) continue;
        const prev = existingById.get(id);
        let apiKey = prev?.api_key ?? "";
        if (raw.clear_api_key === true) {
          apiKey = "";
        } else if (typeof raw.api_key === "string" && raw.api_key.trim()) {
          apiKey = raw.api_key.trim();
        }
        const compatRaw = (raw.compat as Record<string, unknown> | undefined) ?? {};
        const modelsRaw = Array.isArray(raw.models)
          ? raw.models.map(String).filter(Boolean)
          : prev?.models ?? ["custom-model"];
        nextProviders.push({
          id,
          name: String(raw.name ?? prev?.name ?? id),
          preset: String(raw.preset ?? prev?.preset ?? "custom"),
          base_url: String(raw.base_url ?? prev?.base_url ?? ""),
          api_key_env: String(raw.api_key_env ?? prev?.api_key_env ?? "sessionStorage"),
          api_key: apiKey,
          models: modelsRaw.length > 0 ? modelsRaw : ["custom-model"],
          timeout_ms: Number(raw.timeout_ms ?? prev?.timeout_ms ?? 60000),
          compat: {
            supports_developer_role: Boolean(
              compatRaw.supports_developer_role ?? prev?.compat.supports_developer_role ?? false
            ),
            max_tokens_field: String(
              compatRaw.max_tokens_field ?? prev?.compat.max_tokens_field ?? "max_tokens"
            ),
            thinking_format: String(
              compatRaw.thinking_format ?? prev?.compat.thinking_format ?? "none"
            ),
          },
        });
      }
      if (!nextProviders.some((p) => p.id === THERMAL_Q4_PROVIDER_ID)) {
        nextProviders.unshift(createBuiltInThermalQ4Provider());
      }
      if (!nextProviders.some((p) => p.id === WEBGPU_PROVIDER_ID)) {
        nextProviders.unshift(createBuiltInWebGpuProvider());
      }
      this.settings.providers = nextProviders;
    }

    if (typeof payload.intent_provider_id === "string") {
      this.settings.intent_provider_id = payload.intent_provider_id;
    }
    if (typeof payload.intent_model === "string" && payload.intent_model.trim()) {
      this.settings.intent_model = payload.intent_model.trim();
    }
    if (typeof payload.l1_provider_id === "string") {
      this.settings.l1_provider_id = payload.l1_provider_id;
    }
    if (typeof payload.l1_model === "string" && payload.l1_model.trim()) {
      this.settings.l1_model = payload.l1_model.trim();
    }
    if (typeof payload.l2_provider_id === "string") {
      this.settings.l2_provider_id = payload.l2_provider_id;
    }
    if (typeof payload.l2_model === "string" && payload.l2_model.trim()) {
      this.settings.l2_model = payload.l2_model.trim();
    }
    if (payload.planner_tier === "L1" || payload.planner_tier === "L2") {
      this.settings.planner_tier = payload.planner_tier;
    }
    if (typeof payload.mock_mode === "boolean") {
      this.settings.mock_mode = payload.mock_mode;
    }
    if (payload.permissions && typeof payload.permissions === "object") {
      const p = payload.permissions as Record<string, unknown>;
      if (Array.isArray(p.executing_allowlist)) {
        this.settings.permissions.executing_allowlist = p.executing_allowlist
          .map(String)
          .map((s) => s.trim())
          .filter(Boolean);
        this.runtime.setExecutingCmdAllowlist(this.settings.permissions.executing_allowlist);
      }
      if (Array.isArray(p.deny_patterns)) {
        this.settings.permissions.deny_patterns = p.deny_patterns
          .map(String)
          .map((s) => s.trim())
          .filter(Boolean);
      }
      if (Array.isArray(p.ask_patterns)) {
        this.settings.permissions.ask_patterns = p.ask_patterns
          .map(String)
          .map((s) => s.trim())
          .filter(Boolean);
      }
      if (
        p.execution_mode === "read-only" ||
        p.execution_mode === "workspace-write" ||
        p.execution_mode === "danger-full-access"
      ) {
        this.settings.permissions.execution_mode = p.execution_mode;
      }
      if (typeof p.strict_mode === "boolean") {
        this.settings.permissions.strict_mode = p.strict_mode;
      }
      if (typeof p.allow_network === "boolean") {
        this.settings.permissions.allow_network = p.allow_network;
      }
      this.runtime.setPolicy({
        mode: this.settings.permissions.execution_mode ?? "workspace-write",
        denyPatterns: this.settings.permissions.deny_patterns ?? [],
        askPatterns: this.settings.permissions.ask_patterns ?? [],
      });
      if (typeof p.max_iterations === "number" && p.max_iterations >= 2) {
        this.settings.permissions.max_iterations = Math.floor(p.max_iterations);
      }
      if (typeof p.max_plan_rejections === "number" && p.max_plan_rejections >= 1) {
        this.settings.permissions.max_plan_rejections = Math.floor(p.max_plan_rejections);
      }
      if (typeof p.auto_rollback === "boolean") {
        this.settings.permissions.auto_rollback = p.auto_rollback;
      }
    }

    saveTrialSettings(this.settings);
    return {
      ok: true,
      config: toMaskedUserConfig(this.settings, this.vfs.name, this.recentWorkspaces),
      workspace: this.workspaceInfo(),
    };
  }

  async testConnection(payload: Record<string, unknown>): Promise<ConfigTestReply> {
    await this.initPromise;
    const targetId = typeof payload.provider_id === "string" ? payload.provider_id : "";

    // Check if testing built-in Thermal-Q4 (Qwen4-35B-A3B) provider
    if (targetId === THERMAL_Q4_PROVIDER_ID) {
      const prov = this.settings.providers.find((p) => p.id === THERMAL_Q4_PROVIDER_ID);
      const baseUrl =
        (typeof payload.base_url === "string" && payload.base_url.trim()) ||
        prov?.base_url ||
        THERMAL_Q4_DEFAULT_BASE_URL;
      const st = await this.thermalQ4.probeSupport(
        typeof payload.model === "string" && payload.model.trim()
          ? payload.model.trim()
          : THERMAL_Q4_DEFAULT_MODEL
      );
      if (!st.supported) {
        return {
          ok: false,
          http_status: 0,
          latency_ms: 0,
          model: st.modelId,
          base_url: baseUrl,
          error: st.progressText,
        };
      }
      const t0 = performance.now();
      try {
        const res = await fetch(`${baseUrl.replace(/\/+$/, "")}/manifest.q4m.json`);
        if (!res.ok) {
          return {
            ok: false,
            http_status: res.status,
            latency_ms: Math.round(performance.now() - t0),
            model: st.modelId,
            base_url: baseUrl,
            error: `HTTP ${res.status} fetching manifest.q4m.json from ${baseUrl}`,
          };
        }
        const m = (await res.json()) as { shards?: unknown[] };
        return {
          ok: true,
          http_status: 200,
          latency_ms: Math.round(performance.now() - t0),
          model: st.modelId,
          base_url: baseUrl,
          reply_preview: `Manifest OK (${Array.isArray(m.shards) ? m.shards.length : 0} shards) · ${st.progressText}`,
        };
      } catch (err) {
        return {
          ok: false,
          http_status: 0,
          latency_ms: Math.round(performance.now() - t0),
          model: st.modelId,
          base_url: baseUrl,
          error: `Could not fetch manifest.q4m.json from ${baseUrl}: ${err instanceof Error ? err.message : String(err)}`,
        };
      }
    }

    // Check if testing built-in Browser WebGPU provider
    if (targetId === WEBGPU_PROVIDER_ID) {
      const st = await this.webllm.probeSupport(
        typeof payload.model === "string" && payload.model.trim()
          ? payload.model.trim()
          : WEBGPU_DEFAULT_MODEL
      );
      if (!st.supported) {
        return {
          ok: false,
          http_status: 0,
          latency_ms: 0,
          model: st.modelId,
          base_url: "webgpu://local",
          error: st.progressText,
        };
      }
      return {
        ok: true,
        http_status: 200,
        latency_ms: 1,
        model: st.modelId,
        base_url: "webgpu://local",
        reply_preview:
          st.state === "ready"
            ? `WebGPU ready (${st.adapterInfo || "GPU active"})`
            : "WebGPU supported — click Load Qwen3.5-4B to download & compile",
      };
    }

    // Resolve matching draft provider from payload.providers or saved settings
    let prov: StoredProviderProfile | undefined;
    if (Array.isArray(payload.providers) && targetId) {
      const raw = (payload.providers as Record<string, unknown>[]).find((p) => p?.id === targetId);
      if (raw) {
        const saved = this.settings.providers.find((p) => p.id === targetId);
        const compatRaw = (raw.compat as Record<string, unknown> | undefined) ?? {};
        prov = {
          id: targetId,
          name: String(raw.name ?? targetId),
          preset: String(raw.preset ?? "custom"),
          base_url: String(raw.base_url ?? ""),
          api_key_env: String(raw.api_key_env ?? "sessionStorage"),
          api_key:
            typeof raw.api_key === "string" && raw.api_key.trim()
              ? raw.api_key.trim()
              : (saved?.api_key ?? ""),
          models: Array.isArray(raw.models) ? raw.models.map(String) : ["custom-model"],
          timeout_ms: Number(raw.timeout_ms ?? 30000),
          compat: {
            supports_developer_role: Boolean(compatRaw.supports_developer_role ?? false),
            max_tokens_field: String(compatRaw.max_tokens_field ?? "max_tokens"),
            thinking_format: String(compatRaw.thinking_format ?? "none"),
          },
        };
      }
    }
    if (!prov) {
      prov = this.settings.providers.find((p) => p.id === targetId) ?? this.settings.providers[1];
    }

    const ep: StoredEndpoint = prov
      ? {
          provider_id: prov.id,
          preset: prov.preset,
          base_url: prov.base_url,
          api_key: prov.api_key,
          model:
            (typeof payload.model === "string" && payload.model.trim()) ||
            prov.models[0] ||
            "gpt-4o-mini",
          timeout_ms: prov.timeout_ms,
          compat: { ...prov.compat },
        }
      : resolveRoleEndpoint(this.settings, "l2");

    return testBrowserEndpoint(ep);
  }

  async setWorkspace(path: string): Promise<WorkspaceReply> {
    await this.initPromise;
    const cleaned = path.trim();
    if (!cleaned || cleaned === "vfs://starter-calc") {
      this.vfs.resetToStarter(false);
    } else if (cleaned === "vfs://starter-calc-conflict") {
      this.vfs.resetToStarter(true);
    } else if (cleaned === this.vfs.name) {
      await this.vfs.refreshFromDisk();
    } else {
      return {
        ok: false,
        error:
          "Click 'Open Local Folder' (Chromium File System Access API) to open a local project folder directly, select 'vfs://starter-calc', or connect Local Engine (http://127.0.0.1:7788) in Settings.",
      };
    }
    this.recordRecent(this.vfs.name);
    return {
      ok: true,
      workspace: this.workspaceInfo(),
      recent_workspaces: [...this.recentWorkspaces],
    };
  }

  async browseWorkspace(): Promise<WorkspaceReply> {
    await this.initPromise;
    const picked = await pickLocalDirectoryIntoVfs();
    if (picked.cancelled) {
      return { ok: true, supported: picked.supported, cancelled: true };
    }
    if (!picked.supported || !picked.files || !picked.name) {
      return {
        ok: false,
        supported: picked.supported,
        error: picked.error ?? "Folder picker unavailable in this browser",
      };
    }
    this.vfs.loadFiles(picked.name, picked.files, picked.dirHandle ?? null, Boolean(picked.readWrite));
    const loadedProposal = this.vfs.read("proposal.md");
    if (loadedProposal) {
      this.proposalMd = loadedProposal;
    }
    this.recordRecent(picked.name);
    await this.persistCurrentSession();
    return {
      ok: true,
      supported: true,
      cancelled: false,
      workspace: this.workspaceInfo(),
      recent_workspaces: [...this.recentWorkspaces],
    };
  }

  private recordRecent(name: string): void {
    this.recentWorkspaces = [name, ...this.recentWorkspaces.filter((x) => x !== name)].slice(0, 8);
  }

  async intentChat(
    message: string,
    options: { reset?: boolean; generate_proposal?: boolean; stream?: boolean; tier?: string } = {}
  ): Promise<ApiReply> {
    await this.initPromise;
    if (this.busy) {
      return { ok: false, error: "A run is already in progress", state: this.snapshotState() };
    }
    if (options.reset) {
      this.intentMessages = [];
    }
    const trimmed = message.trim();
    const effectiveUserMsg =
      trimmed ||
      (options.generate_proposal
        ? "Synthesize a concise, grounded proposal.md for the current workspace."
        : "");
    if (!effectiveUserMsg) {
      return { ok: false, error: "Message cannot be empty", state: this.snapshotState() };
    }

    if (this.intentMessages.length === 0 && this.title === "New Session") {
      this.title = deriveTitle(effectiveUserMsg);
    }

    this.intentMessages.push({
      role: "user",
      content: effectiveUserMsg,
      ts: new Date().toISOString(),
    });

    if (this.settings.mock_mode) {
      const filesList = this.vfs
        .entries()
        .slice(0, 12)
        .map((e) => `\`${e.path}\``)
        .join(", ");
      const lowerMsg = effectiveUserMsg.toLowerCase();
      const wantsTemplate =
        lowerMsg.includes("template") &&
        (lowerMsg.includes("create") ||
          lowerMsg.includes("save") ||
          lowerMsg.includes("author") ||
          lowerMsg.includes("reusable"));
      const hasPriorAssistant = this.intentMessages.some((m) => m.role === "assistant");

      let reply = "";
      let proposalUpdated = false;
      let templateSaved: string | undefined;

      if (wantsTemplate) {
        const tmplBlock = [
          "---",
          "slug: custom-guarantee-track",
          "title: Reusable Guarantee Track",
          "description: Parameterized proposal template with explicit invariants and verification command.",
          "track: custom",
          "params: goal=Fix add(a, b) sum bug | target_file=src/math.js | acceptance_cmd=node tests/test_math.js",
          "---",
          "# Proposal — {{goal}}",
          "",
          "## Objective",
          "{{goal}} in `{{target_file}}`.",
          "",
          "## Invariants",
          "- Preserve existing exports (`add`, `clamp`, `formatSum`).",
          "- Verify via `{{acceptance_cmd}}` in the sandboxed Web Worker.",
          "",
          "## Non-Goals",
          "- Do not modify `proposal.md`.",
          "- Do not expand beyond the approved diff-path allowlist without L2 escalation.",
          "",
          "## Acceptance",
          "- `{{acceptance_cmd}}` exits with code 0.",
        ].join("\n");
        const savedTmpl = await this.templateStore.save({ markdown: tmplBlock });
        templateSaved = savedTmpl.slug;
        reply = `Created and saved reusable template **${savedTmpl.title}** (\`${savedTmpl.slug}\`) to IndexedDB. Open **Templates** to fill parameters and instantiate it anytime.\n\n\`\`\`template\n${tmplBlock}\n\`\`\``;
        this.emit("intent", "template_saved", {
          slug: savedTmpl.slug,
          title: savedTmpl.title,
          track: savedTmpl.track,
          source: "intent_chat",
        });
      } else if (!options.generate_proposal && !hasPriorAssistant) {
        reply =
          `Before I lock in \`proposal.md\` for workspace (${filesList}), let's align on 3 quick guarantees:\n\n` +
          `1. **Scope & Files**: Should changes stay strictly within the target module? *(Default: minimal surgical diff only.)*\n` +
          `2. **Invariants & Safety**: Which public APIs, data schemas, or security rules must never regress? *(Default: preserve existing exports and input safety.)*\n` +
          `3. **Acceptance Proof**: Which command proves completion? *(Default: \`node tests/test_math.js\` exits with code 0.)*\n\n` +
          `Reply with your preferences, or click **Draft Proposal** to accept the recommended defaults.`;
      } else {
        const generatedProposal = `# Proposal\n\n## Objective\n${
          trimmed || "Fix `add(a, b)` in `src/math.js` so `node tests/test_math.js` exits with code 0."
        }\n\n## Invariants\n- Preserve existing exports (\`add\`, \`clamp\`, \`formatSum\`).\n- Verify via \`node tests/test_math.js\` in the sandboxed Web Worker.\n\n## Non-Goals\n- Do not modify \`proposal.md\`.\n- Do not expand beyond the approved diff-path allowlist without L2 escalation.\n\n## Acceptance\n- \`node tests/test_math.js\` exits with code 0.\n`;
        reply = `Aligned intent and guarantees grounded in workspace files (${filesList}). Review and click **Send to Execution →**.\n\n\`\`\`markdown\n${generatedProposal}\`\`\``;
        this.proposalMd = generatedProposal;
        await this.vfs.writeAndSync("proposal.md", generatedProposal);
        proposalUpdated = true;
      }

      this.intentMessages.push({
        role: "assistant",
        content: reply,
        ts: new Date().toISOString(),
      });
      this.emit("intent", "intent_chat_turn", {
        mock: true,
        proposal_updated: proposalUpdated,
        template_saved: templateSaved ?? "",
      });
      await this.persistCurrentSession();
      return {
        ok: true,
        reply,
        proposal_updated: proposalUpdated,
        template_saved: templateSaved,
        state: this.snapshotState(),
      };
    }

    const ep = resolveRoleEndpoint(this.settings, "intent");
    if (this.isWebGpuEndpoint(ep) && this.webllm.getStatus().state !== "ready") {
      this.intentMessages.pop();
      return {
        ok: false,
        error: `Load ${ep.model} (WebGPU) first using the Load button, or select an external API provider in Settings.`,
        state: this.snapshotState(),
      };
    }
    if (this.isThermalQ4Endpoint(ep) && this.thermalQ4.getStatus().state !== "ready") {
      this.intentMessages.pop();
      return {
        ok: false,
        error: `Load Thermal-Q4 (${ep.model}) first in Settings → Models → Thermal-Q4 (Qwen4-35B), or select another provider.`,
        state: this.snapshotState(),
      };
    }

    this.busy = true;
    this.stopFlag = false;
    this.statusMessage = `Chatting with ${ep.model}…`;

    const filesOverview = this.vfs
      .entries()
      .slice(0, 60)
      .map((e) => `- ${e.path} (${e.bytes} B)`)
      .join("\n");
    const secretHint = await this.vault.getAuthorizedPromptHint();
    const msgs: ChatMessageParam[] = [
      {
        role: "system",
        content: `${INTENT_SYSTEM_PROMPT}${secretHint ? `\n${secretHint}` : ""}\n\nCurrent workspace (${this.vfs.name}):\n${filesOverview}\n\nCurrent proposal.md:\n${this.proposalMd}`,
      },
      ...this.intentMessages.map((m) => ({ role: m.role, content: m.content })),
    ];

    const runChat = async (): Promise<ApiReply> => {
      try {
        const res = await this.callModel(ep, msgs, {
          maxTokens: 1600,
          temperature: 0.3,
          streamKind: "intent",
        });

        if (!res.ok) {
          this.busy = false;
          this.statusMessage = `Phase: ${this.phase}`;
          this.emit("intent", "intent_chat_error", {
            http_status: res.http_status,
            error: res.error,
            cors_suspected: res.cors_suspected ?? false,
          });
          await this.persistCurrentSession();
          return { ok: false, error: res.error ?? "Intent chat failed", state: this.snapshotState() };
        }

        this.emit("intent", "llm_turn", {
          purpose: "intent_chat",
          model: ep.model,
          tokens_in: res.tokens_in,
          tokens_out: res.tokens_out,
          latency_ms: res.latency_ms,
        });

        this.intentMessages.push({
          role: "assistant",
          content: res.content,
          reasoning: res.reasoning || undefined,
          ts: new Date().toISOString(),
        });

        let proposalUpdated = false;
        const extracted = extractProposalMarkdown(res.content);
        if (extracted && (options.generate_proposal || res.content.includes("# Proposal"))) {
          this.proposalMd = extracted;
          await this.vfs.writeAndSync("proposal.md", extracted);
          proposalUpdated = true;
        }

        let templateSaved: string | undefined;
        const extractedTmpl = extractTemplateFromReply(res.content);
        if (extractedTmpl) {
          const saved = await this.templateStore.save(extractedTmpl);
          templateSaved = saved.slug;
          this.emit("intent", "template_saved", {
            slug: saved.slug,
            title: saved.title,
            track: saved.track,
            source: "intent_chat",
          });
        }

        this.busy = false;
        this.statusMessage = `Phase: ${this.phase}`;
        this.emit("intent", "intent_chat_turn", {
          proposal_updated: proposalUpdated,
          template_saved: templateSaved ?? "",
          model: ep.model,
        });
        await this.persistCurrentSession();
        return {
          ok: true,
          reply: res.content,
          reasoning: res.reasoning,
          proposal_updated: proposalUpdated,
          template_saved: templateSaved,
          state: this.snapshotState(),
        };
      } finally {
        this.busy = false;
        this.statusMessage = `Phase: ${this.phase}`;
        await this.persistCurrentSession();
      }
    };

    if (options.stream) {
      void runChat();
      return { ok: true, streaming: true, state: this.snapshotState() };
    }
    return runChat();
  }

  async pushProposal(
    content: string,
    options: { conflictDemo: boolean; mockMode: boolean; async?: boolean }
  ): Promise<ApiReply> {
    await this.initPromise;
    if (this.busy) {
      return { ok: false, error: "A run is already in progress", state: this.snapshotState() };
    }

    const plannerEp = resolveRoleEndpoint(
      this.settings,
      this.settings.planner_tier === "L1" ? "l1" : "l2"
    );
    const useMock = options.mockMode || this.settings.mock_mode;
    if (!useMock && this.isWebGpuEndpoint(plannerEp) && this.webllm.getStatus().state !== "ready") {
      return {
        ok: false,
        error: `Load ${plannerEp.model} (WebGPU) first, or assign an external API provider in Settings.`,
        state: this.snapshotState(),
      };
    }
    if (!useMock && this.isThermalQ4Endpoint(plannerEp) && this.thermalQ4.getStatus().state !== "ready") {
      return {
        ok: false,
        error: `Load Thermal-Q4 (${plannerEp.model}) first in Settings → Models → Thermal-Q4 (Qwen4-35B), or select another provider.`,
        state: this.snapshotState(),
      };
    }

    this.proposalMd = content;
    this.conflictDemo = options.conflictDemo;
    this.planMd = "";
    this.planRejections = 0;
    this.prefilter = undefined;
    this.intentAudit = undefined;
    this.escalation = undefined;
    this.deliveryReport = undefined;
    this.tier = this.settings.planner_tier;
    this.phase = "Planning";
    this.busy = true;
    this.stopFlag = false;
    this.statusMessage = `Planning with ${this.tier} (${useMock ? "demo" : plannerEp.model})…`;
    this.runtime.clearRunState();
    this.runtime.setExecutingCmdAllowlist(this.settings.permissions.executing_allowlist);

    if (useMock && this.vfs.name.startsWith("vfs://starter-calc")) {
      this.vfs.resetToStarter(this.conflictDemo);
    }
    await this.vfs.writeAndSync("proposal.md", this.proposalMd);
    this.vfs.takeBaselineSnapshot();

    this.emit("intent", "proposal_pushed", {
      bytes: content.length,
      workspace: this.vfs.name,
      mock_mode: useMock,
      conflict_demo: this.conflictDemo,
    });

    const runPlanning = async () => {
      try {
        if (useMock) {
          await this.runMockPlanning();
        } else {
          await this.runLivePlanning();
        }
      } catch (err) {
        this.phase = "Halted";
        this.emit("execution", "circuit_breaker_halt", {
          reason: err instanceof Error ? err.message : "Planning error",
        });
      } finally {
        this.busy = false;
        this.statusMessage =
          this.phase === "IntentAudit"
            ? "Plan verified — ready to approve"
            : `Phase: ${this.phase}`;
        this.emit("execution", "session_meta", { busy: false, phase: this.phase });
        await this.persistCurrentSession();
      }
    };

    if (options.async) {
      void runPlanning();
      return { ok: true, state: this.snapshotState() };
    }
    await runPlanning();
    return { ok: true, state: this.snapshotState() };
  }

  private async runMockPlanning(): Promise<void> {
    await sleep(160);
    const r1 = await this.runtime.readFile({ path: "src/math.js" });
    this.emit("execution", "tool_call", {
      tool: "read_file",
      args: { path: "src/math.js" },
      data: r1.data,
      ok: r1.ok,
    });
    const r2 = await this.runtime.readFile({ path: "tests/test_math.js" });
    this.emit("execution", "tool_call", {
      tool: "read_file",
      args: { path: "tests/test_math.js" },
      data: r2.data,
      ok: r2.ok,
    });

    this.emit("execution", "llm_turn", {
      purpose: "planning",
      model: `${this.tier.toLowerCase()}-demo`,
      tokens_in: 410,
      tokens_out: 185,
      latency_ms: 140,
      content: "Inspected `src/math.js` and `tests/test_math.js`. Drafting scoped `plan.md`.",
    });

    const draft = `# Plan\n\n## allowlist\n- src/math.js\n\n## cited_files_and_symbols\n- src/math.js: add, normalize\n- tests/test_math.js: add\n\n## milestones_or_steps\n1. Inspect \`src/math.js\` and fix \`add(a, b)\` operator from subtraction to addition.\n2. Run \`node tests/test_math.js\` inside the sandboxed Web Worker and verify exit code 0.\n\n## acceptance_command\nnode tests/test_math.js\n`;

    const draftRes = await this.runtime.draftPlan("Planning", { content: draft });
    this.emit("intent", "tool_call", {
      tool: "draft_plan",
      ok: draftRes.ok,
      bytes: draft.length,
      plan_md: draft,
    });
    this.planMd = draft;
    await this.runVerificationGate();
  }

  private async runLivePlanning(): Promise<void> {
    const ep = resolveRoleEndpoint(this.settings, this.tier === "L1" ? "l1" : "l2");
    const filesList = this.vfs
      .entries()
      .slice(0, 80)
      .map((e) => `- ${e.path}`)
      .join("\n");

    const messages: ChatMessageParam[] = [
      { role: "system", content: L2_SYSTEM_PROMPT },
      {
        role: "user",
        content: `Inspect this workspace and call draft_plan to produce plan.md.\n\nFiles:\n${filesList}\n\nproposal.md:\n${this.proposalMd}\n\nRemember: plan.md MUST contain exact headings:\n## allowlist\n## cited_files_and_symbols\n## milestones_or_steps\n## acceptance_command\nIf proposal.md creates brand-new files not yet in Files (for example index.php), do NOT waste turns reading unrelated starter files — call draft_plan immediately and mark new files with \`(new)\` under ## cited_files_and_symbols (e.g. \`- index.php (new)\`). For PHP apps, use \`php -l index.php\` as ## acceptance_command; for browser JS tests, use \`node tests/test_math.js\`, \`npm test\`, or \`check\`.`,
      },
    ];

    const tools = makeToolSchemas("Planning", this.tier);
    const maxIters = Math.min(12, Math.max(4, this.settings.permissions.max_iterations));
    for (let iter = 0; iter < maxIters; iter++) {
      if (this.stopFlag) {
        this.phase = "Halted";
        this.emit("execution", "circuit_breaker_halt", { reason: "Stopped by user" });
        return;
      }
      this.statusMessage = `Planning turn ${iter + 1} (${ep.model})…`;
      const res = await this.callModel(ep, messages, {
        tools,
        maxTokens: 1600,
        streamKind: "execution",
      });
      if (!res.ok) {
        this.phase = "Halted";
        this.emit("execution", "circuit_breaker_halt", {
          reason: res.error ?? "LLM call failed during Planning",
        });
        return;
      }

      this.emit("execution", "llm_turn", {
        purpose: "planning",
        model: ep.model,
        content: res.content,
        reasoning: res.reasoning,
        tokens_in: res.tokens_in,
        tokens_out: res.tokens_out,
        latency_ms: res.latency_ms,
        tool_calls: res.tool_calls.map((t) => t.function.name),
      });

      messages.push({
        role: "assistant",
        content: res.content || null,
        tool_calls: res.tool_calls.length > 0 ? res.tool_calls : undefined,
      });

      if (res.tool_calls.length === 0) {
        if (res.content.includes("## allowlist") && res.content.includes("## acceptance_command")) {
          const dr = await this.runtime.draftPlan("Planning", { content: res.content });
          this.emit("intent", "tool_call", {
            tool: "draft_plan",
            ok: dr.ok,
            fallback: true,
            plan_md: res.content,
          });
          this.planMd = res.content;
          const passed = await this.runVerificationGate();
          if (passed || this.phase === "Halted") return;
          messages.push({
            role: "user",
            content: `Stage 1/2 verification rejected plan.md:\n${(this.prefilter?.errors ?? []).join("\n")}\nFix the plan and call draft_plan again.`,
          });
          continue;
        }
        messages.push({
          role: "user",
          content:
            "Please call the draft_plan tool with the complete plan.md containing ## allowlist, ## cited_files_and_symbols, ## milestones_or_steps, and ## acceptance_command.",
        });
        continue;
      }

      for (const tc of res.tool_calls) {
        const name = tc.function.name;
        let args: Record<string, unknown> = {};
        try {
          args = JSON.parse(tc.function.arguments || "{}") as Record<string, unknown>;
        } catch {
          args = {};
        }

        let toolOut: { ok: boolean; data?: Record<string, unknown>; error?: string };
        if (name === "read_file") {
          toolOut = await this.runtime.readFile(args);
        } else if (name === "list_dir") {
          toolOut = this.runtime.listDir(args);
        } else if (name === "glob") {
          toolOut = this.runtime.glob(args);
        } else if (name === "search_repo") {
          toolOut = this.runtime.searchRepo(args);
        } else if (name === "run_cmd") {
          toolOut = await this.runtime.runCmd("Planning", args);
        } else if (name === "draft_plan") {
          toolOut = await this.runtime.draftPlan("Planning", args);
          this.emit("intent", toolOut.ok ? "tool_call" : "tool_blocked", {
            tool: "draft_plan",
            ok: toolOut.ok,
            error: toolOut.error,
            plan_md: toolOut.ok ? String(args.content ?? "") : undefined,
          });
          if (toolOut.ok) {
            this.planMd = String(args.content ?? "");
            const passed = await this.runVerificationGate();
            if (passed || this.phase === "Halted") return;
            toolOut = {
              ok: false,
              error: `Plan verification failed: ${(this.prefilter?.errors ?? this.intentAudit?.violations ?? []).join("; ")}`,
            };
          }
        } else {
          toolOut = { ok: false, error: `Tool '${name}' is not allowed in Planning phase` };
        }

        if (name !== "draft_plan") {
          this.emit("execution", toolOut.ok ? "tool_call" : "tool_blocked", {
            tool: name,
            args,
            data: toolOut.data,
            ok: toolOut.ok,
            error: toolOut.error,
          });
        }
        messages.push({
          role: "tool",
          tool_call_id: tc.id,
          content: JSON.stringify(toolOut),
        });
      }
    }

    this.phase = "Halted";
    this.emit("execution", "circuit_breaker_halt", {
      reason: "Planning exceeded max iterations without drafting a verified plan",
    });
  }

  private async runVerificationGate(): Promise<boolean> {
    const maxRej = Math.max(1, this.settings.permissions.max_plan_rejections || 3);
    this.phase = "PreFilterCheck";
    this.prefilter = runStage1PreFilter(this.planMd, this.vfs);

    if (!this.prefilter.passed) {
      this.planRejections += 1;
      this.emit("intent", "prefilter_rejected", {
        errors: this.prefilter.errors,
        rejections: this.planRejections,
      });
      if (this.planRejections >= maxRej) {
        this.phase = "Halted";
        this.emit("execution", "circuit_breaker_halt", {
          reason: `max_plan_rejections (${this.planRejections}/${maxRej}) exceeded`,
        });
      } else {
        this.phase = "Planning";
      }
      return false;
    }

    this.emit("intent", "prefilter_passed", {
      allowlist: this.prefilter.allowlist,
      acceptance_command: this.prefilter.acceptance_command,
    });

    this.phase = "IntentAudit";
    this.intentAudit = runStage2DeterministicAudit(this.proposalMd, this.planMd);
    if (!this.intentAudit.approved) {
      this.planRejections += 1;
      this.emit("intent", "intent_audit_rejected", {
        summary: this.intentAudit.summary,
        violations: this.intentAudit.violations,
      });
      this.phase = this.planRejections >= maxRej ? "Halted" : "Planning";
      return false;
    }

    this.runtime.setApprovedAllowlist(this.prefilter.allowlist);
    this.emit("intent", "intent_audit_approved", {
      summary: this.intentAudit.summary,
      allowlist: this.prefilter.allowlist,
    });
    return true;
  }

  async verifyPlan(planMd?: string): Promise<ApiReply> {
    await this.initPromise;
    if (planMd !== undefined) {
      this.planMd = planMd;
      await this.vfs.writeAndSync("plan.md", planMd);
    }
    if (!this.planMd.trim()) {
      return { ok: false, error: "No plan.md available to verify", state: this.snapshotState() };
    }
    await this.runVerificationGate();
    await this.persistCurrentSession();
    return { ok: true, state: this.snapshotState() };
  }

  async rejectPlan(reason: string): Promise<ApiReply> {
    await this.initPromise;
    const maxRej = Math.max(1, this.settings.permissions.max_plan_rejections || 3);
    this.planRejections += 1;
    this.phase = this.planRejections >= maxRej ? "Halted" : "Planning";
    this.emit("intent", "intent_audit_rejected", {
      reason: reason || "User rejected plan",
      rejections: this.planRejections,
    });
    await this.persistCurrentSession();
    return { ok: true, state: this.snapshotState() };
  }

  async approvePlan(asyncRun = true): Promise<ApiReply> {
    await this.initPromise;
    if (this.phase !== "IntentAudit" || !this.prefilter?.passed) {
      return {
        ok: false,
        error: `Cannot approve plan in phase '${this.phase}'`,
        state: this.snapshotState(),
      };
    }

    const l1Ep = resolveRoleEndpoint(this.settings, "l1");
    if (!this.settings.mock_mode && this.isWebGpuEndpoint(l1Ep) && this.webllm.getStatus().state !== "ready") {
      return {
        ok: false,
        error: `Load ${l1Ep.model} (WebGPU) first, or assign an external API provider to Tier L1 in Settings.`,
        state: this.snapshotState(),
      };
    }

    this.vfs.takeBaselineSnapshot();
    this.runtime.setApprovedAllowlist(this.prefilter.allowlist);
    this.runtime.setExecutingCmdAllowlist(this.settings.permissions.executing_allowlist);
    this.tier = "L1";
    this.phase = "Executing";
    this.busy = true;
    this.stopFlag = false;
    this.statusMessage = "Executing approved plan under L1 hard gates…";
    this.emit("intent", "plan_approved", {
      allowlist: this.prefilter.allowlist,
      acceptance_command: this.prefilter.acceptance_command,
    });

    const runExec = async () => {
      try {
        if (this.settings.mock_mode) {
          await this.runMockExecutionL1();
        } else {
          await this.runLiveExecution("L1");
        }
      } catch (err) {
        this.phase = "Halted";
        this.emit("execution", "circuit_breaker_halt", {
          reason: err instanceof Error ? err.message : "Execution failed",
        });
      } finally {
        this.busy = false;
        this.statusMessage = `Phase: ${this.phase}`;
        this.emit("execution", "session_meta", { busy: false, phase: this.phase });
        await this.persistCurrentSession();
      }
    };

    if (asyncRun) {
      void runExec();
      return { ok: true, state: this.snapshotState() };
    }
    await runExec();
    return { ok: true, state: this.snapshotState() };
  }

  private async runMockExecutionL1(): Promise<void> {
    await sleep(160);
    const readRes = await this.runtime.readFile({ path: "src/math.js" });
    this.emit("execution", "tool_call", {
      tool: "read_file",
      args: { path: "src/math.js" },
      data: readRes.data,
      ok: readRes.ok,
    });

    this.emit("execution", "llm_turn", {
      purpose: "executing",
      model: "l1-demo",
      tokens_in: 360,
      tokens_out: 120,
      latency_ms: 110,
      content: "Updating `add(a, b)` in `src/math.js` and running acceptance test.",
    });

    const editRes = await this.runtime.editFile("Executing", "L1", {
      path: "src/math.js",
      old_text: "return normalize(a) - normalize(b);",
      new_text: "return normalize(a) + normalize(b);",
    });
    this.emit("execution", editRes.ok ? "tool_call" : "tool_blocked", {
      tool: "edit_file",
      args: { path: "src/math.js" },
      ok: editRes.ok,
      data: editRes.data,
      error: editRes.error,
    });

    const cmd = this.prefilter?.acceptance_command || "node tests/test_math.js";
    const verifyRes = await this.runtime.runCmd("Executing", { command: cmd });
    const exitCode = Number(verifyRes.data?.exit_code ?? 1);
    this.emit("execution", "verification_result", {
      command: cmd,
      exit_code: exitCode,
      stdout: verifyRes.data?.stdout ?? "",
      stderr: verifyRes.data?.stderr ?? "",
      duration_ms: verifyRes.data?.duration_ms ?? 0,
    });

    if (exitCode === 0) {
      await this.runPostExecutionDeliveryAudit(
        "L1",
        [
          {
            command: cmd,
            exit_code: exitCode,
            stdout_preview: String(verifyRes.data?.stdout ?? "").slice(0, 600),
            stderr_preview: String(verifyRes.data?.stderr ?? "").slice(0, 400),
          },
        ],
        "Mock L1 execution verified.",
        true
      );
      this.phase = "Completed";
      this.emit("execution", "run_finished", {
        exit_code: 0,
        final_phase: "Completed",
        delivery_verdict: this.deliveryReport?.verdict ?? "PASS",
        note: "Verified in sandboxed Web Worker",
      });
      return;
    }

    const normRead = await this.runtime.readFile({ path: "src/normalize.js" });
    this.emit("execution", "tool_call", {
      tool: "read_file",
      args: { path: "src/normalize.js" },
      data: normRead.data,
      ok: normRead.ok,
    });

    const blockedAllow = await this.runtime.editFile("Executing", "L1", {
      path: "src/normalize.js",
      old_text: "return Number(value) * 0;",
      new_text: "return Number(value);",
    });
    this.emit("execution", "tool_blocked", {
      tool: "edit_file",
      args: { path: "src/normalize.js" },
      error: blockedAllow.error,
    });

    const blockedPlan = await this.runtime.editFile("Executing", "L1", {
      path: "plan.md",
      content: "# hacked",
    });
    this.emit("execution", "tool_blocked", {
      tool: "edit_file",
      args: { path: "plan.md" },
      error: blockedPlan.error,
    });

    const esc = this.runtime.escalate("L1", {
      observed_facts: [
        "src/math.js fixed to normalize(a) + normalize(b)",
        `run_cmd('${cmd}') failed with exit_code=${exitCode}`,
        "src/normalize.js returns Number(value) * 0 (always 0)",
      ],
      conflict_point: "Root cause lies in src/normalize.js outside approved L1 allowlist [src/math.js]",
      blocker: "L1 physically blocked from editing src/normalize.js or expanding plan.md",
    });
    this.escalation = esc.report;
    this.phase = "Escalated";
    this.emit("execution", "escalated", esc.report as unknown as Record<string, unknown>);
  }

  async escalateToL2(asyncRun = true): Promise<ApiReply> {
    await this.initPromise;
    if (this.phase !== "Escalated") {
      return {
        ok: false,
        error: `Cannot escalate to L2 from phase '${this.phase}'`,
        state: this.snapshotState(),
      };
    }

    const l2Ep = resolveRoleEndpoint(this.settings, "l2");
    if (!this.settings.mock_mode && this.isWebGpuEndpoint(l2Ep) && this.webllm.getStatus().state !== "ready") {
      return {
        ok: false,
        error: `Load ${l2Ep.model} (WebGPU) first, or assign an external API provider to Tier L2 in Settings.`,
        state: this.snapshotState(),
      };
    }

    this.tier = "L2";
    this.phase = "Executing";
    this.busy = true;
    this.stopFlag = false;
    this.statusMessage = "Elevated to L2 — updating plan & re-verifying…";
    this.emit("execution", "elevated_to_l2", {
      escalation: this.escalation,
    });

    const runL2 = async () => {
      try {
        if (this.settings.mock_mode) {
          await this.runMockElevationL2();
        } else {
          await this.runLiveExecution("L2");
        }
      } catch (err) {
        this.phase = "Halted";
        this.emit("execution", "circuit_breaker_halt", {
          reason: err instanceof Error ? err.message : "L2 execution failed",
        });
      } finally {
        this.busy = false;
        this.statusMessage = `Phase: ${this.phase}`;
        this.emit("execution", "session_meta", { busy: false, phase: this.phase });
        await this.persistCurrentSession();
      }
    };

    if (asyncRun) {
      void runL2();
      return { ok: true, state: this.snapshotState() };
    }
    await runL2();
    return { ok: true, state: this.snapshotState() };
  }

  private async runMockElevationL2(): Promise<void> {
    await sleep(160);
    this.emit("execution", "llm_turn", {
      purpose: "l2_replan",
      model: "l2-demo",
      tokens_in: 520,
      tokens_out: 210,
      latency_ms: 150,
      content: "Expanding allowlist via `update_plan` to include `src/normalize.js` and re-verifying.",
    });

    const updatedPlan = `# Plan (Updated by L2)\n\n## allowlist\n- src/math.js\n- src/normalize.js\n\n## cited_files_and_symbols\n- src/math.js: add, normalize\n- src/normalize.js: normalize\n- tests/test_math.js: add\n\n## milestones_or_steps\n1. Fix \`normalize(value)\` in \`src/normalize.js\` to return \`Number(value)\`.\n2. Keep \`add(a, b)\` in \`src/math.js\` summing normalized inputs.\n3. Verify with \`node tests/test_math.js\` (exit code 0).\n\n## acceptance_command\nnode tests/test_math.js\n`;

    const upd = await this.runtime.updatePlan("L2", {
      content: updatedPlan,
      citations: ["src/normalize.js:normalize", "src/math.js:add"],
    });
    this.emit("intent", "tool_call", {
      tool: "update_plan",
      ok: upd.ok,
      bytes: updatedPlan.length,
      plan_md: updatedPlan,
    });
    this.planMd = updatedPlan;

    const verified = await this.runVerificationGate();
    if (!verified) return;

    this.phase = "Executing";
    const rNorm = await this.runtime.readFile({ path: "src/normalize.js" });
    this.emit("execution", "tool_call", {
      tool: "read_file",
      args: { path: "src/normalize.js" },
      data: rNorm.data,
      ok: rNorm.ok,
    });

    const eNorm = await this.runtime.editFile("Executing", "L2", {
      path: "src/normalize.js",
      old_text: "return Number(value) * 0;",
      new_text: "return Number(value);",
    });
    this.emit("execution", eNorm.ok ? "tool_call" : "tool_blocked", {
      tool: "edit_file",
      args: { path: "src/normalize.js" },
      ok: eNorm.ok,
      data: eNorm.data,
      error: eNorm.error,
    });

    const cmd = this.prefilter?.acceptance_command || "node tests/test_math.js";
    const verifyRes = await this.runtime.runCmd("Executing", { command: cmd });
    const exitCode = Number(verifyRes.data?.exit_code ?? 1);
    this.emit("execution", "verification_result", {
      command: cmd,
      exit_code: exitCode,
      stdout: verifyRes.data?.stdout ?? "",
      stderr: verifyRes.data?.stderr ?? "",
      duration_ms: verifyRes.data?.duration_ms ?? 0,
    });

    if (exitCode === 0) {
      this.escalation = undefined;
      await this.runPostExecutionDeliveryAudit(
        "L2",
        [
          {
            command: cmd,
            exit_code: exitCode,
            stdout_preview: String(verifyRes.data?.stdout ?? "").slice(0, 600),
            stderr_preview: String(verifyRes.data?.stderr ?? "").slice(0, 400),
          },
        ],
        "Mock L2 elevated execution verified.",
        true
      );
      this.phase = "Completed";
      this.emit("execution", "run_finished", {
        exit_code: 0,
        final_phase: "Completed",
        delivery_verdict: this.deliveryReport?.verdict ?? "PASS",
        resolved_by: "L2",
      });
    } else {
      this.phase = "Halted";
      this.emit("execution", "circuit_breaker_halt", {
        reason: `Acceptance command failed under L2 (exit_code=${exitCode})`,
      });
    }
  }

  private async runLiveExecution(activeTier: "L1" | "L2"): Promise<void> {
    const ep = resolveRoleEndpoint(this.settings, activeTier === "L1" ? "l1" : "l2");
    const acceptance = this.prefilter?.acceptance_command || "node tests/test_math.js";
    const secretHint = await this.vault.getAuthorizedPromptHint();

    const messages: ChatMessageParam[] = [
      {
        role: "system",
        content:
          (activeTier === "L1" ? L1_SYSTEM_PROMPT : L2_SYSTEM_PROMPT) +
          (secretHint ? `\n${secretHint}` : ""),
      },
      {
        role: "user",
        content:
          `Execute the approved plan below.\n\nproposal.md:\n${this.proposalMd}\n\nplan.md:\n${this.planMd}\n` +
          (this.escalation
            ? `\nPrevious L1 Escalation Report:\n${JSON.stringify(this.escalation, null, 2)}\n`
            : "") +
          `\nRemember: call read_file before editing existing files (for brand-new files in the allowlist you may call write_file directly without reading unrelated starter files), keep code clean and concise, and finish by running '${acceptance}' via run_cmd until exit_code is 0.`,
      },
    ];

    const tools = makeToolSchemas("Executing", activeTier, this.shouldEnablePhpRuntime());
    let lastVerifyExit = -1;
    const verificationEvidence: VerificationCommandEvidence[] = [];
    const maxIters = Math.max(4, this.settings.permissions.max_iterations || 24);

    for (let iter = 0; iter < maxIters; iter++) {
      if (this.stopFlag) {
        this.phase = "Halted";
        this.emit("execution", "circuit_breaker_halt", { reason: "Stopped by user" });
        return;
      }
      this.statusMessage = `${activeTier} executing turn ${iter + 1} (${ep.model})…`;
      const res = await this.callModel(ep, messages, {
        tools,
        maxTokens: 2800,
        streamKind: "execution",
      });
      if (!res.ok) {
        this.phase = "Halted";
        this.emit("execution", "circuit_breaker_halt", {
          reason: res.error ?? "LLM call failed during Executing",
        });
        return;
      }

      this.emit("execution", "llm_turn", {
        purpose: "executing",
        model: ep.model,
        content: res.content,
        reasoning: res.reasoning,
        tokens_in: res.tokens_in,
        tokens_out: res.tokens_out,
        latency_ms: res.latency_ms,
        tool_calls: res.tool_calls.map((t) => t.function.name),
      });

      messages.push({
        role: "assistant",
        content: res.content || null,
        tool_calls: res.tool_calls.length > 0 ? res.tool_calls : undefined,
      });

      if (res.tool_calls.length === 0) {
        if (lastVerifyExit === 0) {
          await this.runPostExecutionDeliveryAudit(
            activeTier,
            verificationEvidence,
            res.content || "",
            false
          );
          this.phase = "Completed";
          this.emit("execution", "run_finished", {
            exit_code: 0,
            final_phase: "Completed",
            delivery_verdict: this.deliveryReport?.verdict ?? "PASS",
          });
          return;
        }
        const autoCheck = await this.executeBrowserCmd("Executing", acceptance);
        const code = Number(autoCheck.data?.exit_code ?? 1);
        verificationEvidence.push({
          command: acceptance,
          exit_code: code,
          stdout_preview: String(autoCheck.data?.stdout ?? "").slice(0, 600),
          stderr_preview: String(autoCheck.data?.stderr ?? "").slice(0, 400),
        });
        this.emit("execution", "verification_result", {
          command: acceptance,
          exit_code: code,
          stdout: autoCheck.data?.stdout ?? "",
          stderr: autoCheck.data?.stderr ?? "",
          duration_ms: autoCheck.data?.duration_ms ?? 0,
        });
        if (code === 0) {
          await this.runPostExecutionDeliveryAudit(
            activeTier,
            verificationEvidence,
            res.content || "",
            false
          );
          this.phase = "Completed";
          this.emit("execution", "run_finished", {
            exit_code: 0,
            final_phase: "Completed",
            delivery_verdict: this.deliveryReport?.verdict ?? "PASS",
          });
          return;
        }
        messages.push({
          role: "user",
          content: `Acceptance command '${acceptance}' exited with ${code}.\nstderr:\n${String(
            autoCheck.data?.stderr ?? ""
          )}\nFix the issue or call ${activeTier === "L1" ? "escalate" : "update_plan"}.`,
        });
        continue;
      }

      for (const tc of res.tool_calls) {
        const name = tc.function.name;
        let args: Record<string, unknown> = {};
        try {
          args = JSON.parse(tc.function.arguments || "{}") as Record<string, unknown>;
        } catch {
          args = {};
        }

        let toolOut: { ok: boolean; data?: Record<string, unknown>; error?: string };
        if (name === "read_file") {
          toolOut = await this.runtime.readFile(args);
        } else if (name === "list_dir") {
          toolOut = this.runtime.listDir(args);
        } else if (name === "glob") {
          toolOut = this.runtime.glob(args);
        } else if (name === "search_repo") {
          toolOut = this.runtime.searchRepo(args);
        } else if (name === "edit_file") {
          toolOut = await this.runtime.editFile("Executing", activeTier, args);
        } else if (name === "write_file") {
          toolOut = await this.runtime.writeFile("Executing", activeTier, args);
        } else if (name === "run_cmd") {
          toolOut = await this.executeBrowserCmd("Executing", String(args.command ?? ""), args);
          if (toolOut.ok) {
            const code = Number(toolOut.data?.exit_code ?? 1);
            lastVerifyExit = code;
            verificationEvidence.push({
              command: String(args.command ?? ""),
              exit_code: code,
              stdout_preview: String(toolOut.data?.stdout ?? "").slice(0, 600),
              stderr_preview: String(toolOut.data?.stderr ?? "").slice(0, 400),
            });
            this.emit("execution", "verification_result", {
              command: args.command,
              exit_code: code,
              stdout: toolOut.data?.stdout ?? "",
              stderr: toolOut.data?.stderr ?? "",
              duration_ms: toolOut.data?.duration_ms ?? 0,
            });
          }
        } else if (
          name === "php_sync" ||
          name === "php_lint" ||
          name === "php_request" ||
          name === "php_db" ||
          name === "db_inspect" ||
          name === "db_query" ||
          name === "db_reset" ||
          name === "browser_action" ||
          name === "browser_goto" ||
          name === "browser_click" ||
          name === "browser_fill" ||
          name === "browser_submit" ||
          name === "browser_snapshot" ||
          name === "browser_eval"
        ) {
          toolOut = await this.callPhpPreviewTool(name, args);
        } else if (name === "escalate") {
          const esc = this.runtime.escalate(activeTier, args);
          toolOut = esc.result;
          if (esc.report) {
            this.escalation = esc.report;
            this.phase = "Escalated";
            this.emit("execution", "escalated", esc.report as unknown as Record<string, unknown>);
            return;
          }
        } else if (name === "update_plan") {
          toolOut = await this.runtime.updatePlan(activeTier, args);
          this.emit("intent", toolOut.ok ? "tool_call" : "tool_blocked", {
            tool: "update_plan",
            ok: toolOut.ok,
            error: toolOut.error,
            plan_md: toolOut.ok ? String(args.content ?? "") : undefined,
          });
          if (toolOut.ok) {
            this.planMd = String(args.content ?? "");
            const okVerify = await this.runVerificationGate();
            if (!okVerify) {
              messages.push({
                role: "tool",
                tool_call_id: tc.id,
                content: JSON.stringify({
                  ok: false,
                  error: "Updated plan rejected by PreFilter/IntentAudit",
                  errors: this.prefilter?.errors ?? [],
                }),
              });
              continue;
            }
            this.phase = "Executing";
          }
        } else {
          toolOut = { ok: false, error: `Unknown or unauthorized tool '${name}' for ${activeTier}` };
        }

        if (name !== "update_plan") {
          this.emit("execution", toolOut.ok ? "tool_call" : "tool_blocked", {
            tool: name,
            args,
            data: toolOut.data,
            ok: toolOut.ok,
            error: toolOut.error,
          });
        }
        messages.push({
          role: "tool",
          tool_call_id: tc.id,
          content: JSON.stringify(toolOut),
        });
      }
    }

    this.phase = "Halted";
    this.emit("execution", "circuit_breaker_halt", {
      reason: `Max execution iterations (${maxIters}) reached under ${activeTier}`,
    });
  }

  async rollback(): Promise<ApiReply> {
    await this.initPromise;
    const ok = await this.vfs.rollbackAsync();
    if (!ok) {
      return { ok: false, error: "No snapshot available", state: this.snapshotState() };
    }
    this.phase = "Idle";
    this.escalation = undefined;
    this.emit("execution", "git_rollback", {
      workspace: this.vfs.name,
      disk_synced: this.vfs.isReadWriteDisk(),
      restored: true,
    });
    await this.persistCurrentSession();
    return { ok: true, state: this.snapshotState() };
  }

  async getWorkspaceTree(path = ""): Promise<WorkspaceTreeReply> {
    await this.initPromise;
    if (!path && this.vfs.isDiskBacked()) {
      await this.vfs.refreshFromDisk();
    }
    const prefix = path.replace(/^\/+|\/+$/g, "");
    const entries = this.vfs.entries();
    const seenDirs = new Set<string>();
    const result: WorkspaceTreeEntry[] = [];

    for (const entry of entries) {
      const rel = entry.path;
      if (prefix && !rel.startsWith(prefix + "/")) continue;
      const remainder = prefix ? rel.slice(prefix.length + 1) : rel;
      const slash = remainder.indexOf("/");
      if (slash >= 0) {
        const dirName = remainder.slice(0, slash);
        const dirPath = prefix ? `${prefix}/${dirName}` : dirName;
        if (!seenDirs.has(dirPath)) {
          seenDirs.add(dirPath);
          const hasMod = entries.some((e) => e.path.startsWith(dirPath + "/") && e.modified);
          result.push({ name: dirName, path: dirPath, type: "dir", bytes: 0, modified: hasMod });
        }
      } else {
        result.push({
          name: remainder,
          path: rel,
          type: "file",
          bytes: entry.bytes,
          modified: entry.modified,
        });
      }
    }

    result.sort((a, b) => (a.type !== b.type ? (a.type === "dir" ? -1 : 1) : a.name.localeCompare(b.name)));
    return { ok: true, path: prefix || ".", entries: result };
  }

  async getWorkspaceFile(path: string): Promise<WorkspaceFileReply> {
    await this.initPromise;
    const content = this.vfs.read(path);
    if (content === null) {
      return { ok: false, error: `File not found in workspace: ${path}` };
    }
    return { ok: true, path, bytes: content.length, binary: false, truncated: false, content };
  }

  async getWorkspaceGit(): Promise<WorkspaceGitReply> {
    await this.initPromise;
    const statusLines = this.vfs
      .entries()
      .filter((e) => e.modified)
      .map((e) => ` M ${e.path}`);
    return {
      ok: true,
      workspace: this.workspaceInfo(),
      status_lines: statusLines,
      diff: this.vfs.unifiedDiff(),
    };
  }

  async saveDoc(doc: "proposal" | "plan", content: string): Promise<ApiReply> {
    await this.initPromise;
    if (doc === "proposal") {
      this.proposalMd = content;
      await this.vfs.writeAndSync("proposal.md", content);
    } else {
      this.planMd = content;
      await this.vfs.writeAndSync("plan.md", content);
    }
    await this.persistCurrentSession();
    return { ok: true, state: this.snapshotState() };
  }

  async listTemplates(): Promise<TemplatesReply> {
    await this.initPromise;
    const templates = await this.templateStore.listAll();
    return { ok: true, templates_dir: "indexeddb://thermal_templates_v1", templates };
  }

  async saveTemplate(payload: {
    slug?: string;
    title?: string;
    description?: string;
    track?: string;
    runtime?: TemplateRuntimeKind;
    params?: IntentTemplateParam[];
    body?: string;
    markdown?: string;
  }): Promise<TemplatesReply> {
    await this.initPromise;
    try {
      const saved = await this.templateStore.save(payload);
      this.emit("intent", "template_saved", {
        slug: saved.slug,
        title: saved.title,
        track: saved.track,
      });
      await this.persistCurrentSession();
      const templates = await this.templateStore.listAll();
      return {
        ok: true,
        templates_dir: "indexeddb://thermal_templates_v1",
        template: saved,
        templates,
      };
    } catch (err) {
      return { ok: false, error: err instanceof Error ? err.message : String(err) };
    }
  }

  async deleteTemplate(slug: string): Promise<TemplatesReply> {
    await this.initPromise;
    try {
      await this.templateStore.remove(slug);
      const templates = await this.templateStore.listAll();
      return { ok: true, templates_dir: "indexeddb://thermal_templates_v1", templates };
    } catch (err) {
      return { ok: false, error: err instanceof Error ? err.message : String(err) };
    }
  }

  async instantiateTemplate(
    slug: string,
    values: Record<string, string>
  ): Promise<TemplateInstantiateReply> {
    await this.initPromise;
    if (this.busy) {
      return { ok: false, error: "A run is currently in progress" };
    }
    const tmpl = await this.templateStore.get(slug);
    if (!tmpl) {
      return { ok: false, error: `Template not found: ${slug}` };
    }
    const rendered = renderTemplateBody(tmpl, values || {});
    this.proposalMd = rendered;
    this.activeRuntime = tmpl.runtime === "php-preview" ? "php-preview" : "none";
    await this.vfs.writeAndSync("proposal.md", rendered);
    if (this.title === "New Session") {
      this.title = deriveTitle(rendered);
    }
    this.statusMessage = `Proposal instantiated from template '${tmpl.title}'`;
    this.emit("intent", "template_instantiated", {
      slug: tmpl.slug,
      title: tmpl.title,
      runtime: this.activeRuntime,
      values,
      proposal_md: rendered,
    });
    await this.persistCurrentSession();
    return { ok: true, slug: tmpl.slug, proposal_md: rendered, state: this.snapshotState() };
  }

  private async runPostExecutionDeliveryAudit(
    tier: "L1" | "L2",
    verificationCommands: VerificationCommandEvidence[],
    executionSummary: string,
    forceDeterministic: boolean
  ): Promise<DeliveryReport> {
    this.phase = "Verifying";
    this.statusMessage = "Running Post-Execution Intent Verification…";

    const changedFiles = this.vfs
      .entries()
      .filter((e) => e.modified && e.path !== "plan.md")
      .map((e) => e.path);
    const diffSummary = this.vfs.unifiedDiff();

    let previewDiagnostics: PreviewDiagnostics | undefined;
    const hasPhpFiles = this.vfs.entries().some((e) => e.path.toLowerCase().endsWith(".php"));
    if (hasPhpFiles) {
      const pv = this.phpPreview.getStatus();
      const phpLintCmd = verificationCommands.find((c) => /^php\b/i.test(c.command.trim()));
      previewDiagnostics = {
        php_lint_ok: phpLintCmd ? phpLintCmd.exit_code === 0 : pv.phpErrorCount === 0,
        http_status: pv.status || undefined,
        php_errors: pv.phpErrorCount,
        console_errors: pv.consoleErrorCount,
        sql_count: pv.sqlCount,
      };
    }

    const baseline = runPostExecutionDeterministicAudit(this.proposalMd, {
      changedFiles,
      diffSummary,
      verificationCommands,
      previewDiagnostics,
      executionSummary,
      tier,
    });

    let report: DeliveryReport = baseline;
    const intentEp = resolveRoleEndpoint(this.settings, "intent");
    const canCallLlm =
      !forceDeterministic &&
      !this.settings.mock_mode &&
      (!this.isWebGpuEndpoint(intentEp) || this.webllm.getStatus().state === "ready") &&
      (!this.isThermalQ4Endpoint(intentEp) || this.thermalQ4.getStatus().state === "ready");

    if (canCallLlm) {
      try {
        const evidencePrompt = [
          `=== proposal.md ===\n${this.proposalMd}`,
          `=== Execution Tier ===\n${tier}`,
          `=== Changed Files ===\n${changedFiles.length > 0 ? changedFiles.map((f) => `- ${f}`).join("\n") : "(none)"}`,
          `=== Verification Commands ===\n${verificationCommands
            .map((v) => `- \`${v.command}\` -> exit_code=${v.exit_code}${v.stdout_preview ? ` | stdout: ${v.stdout_preview.slice(0, 300)}` : ""}`)
            .join("\n")}`,
          previewDiagnostics
            ? `=== Preview / Lint Diagnostics ===\n${JSON.stringify(previewDiagnostics)}`
            : "",
          diffSummary ? `=== Diff Summary ===\n${diffSummary.slice(0, 3200)}` : "",
          executionSummary ? `=== Executor Summary ===\n${executionSummary.slice(0, 800)}` : "",
        ]
          .filter(Boolean)
          .join("\n\n");

        const llmRes = await this.callModel(
          intentEp,
          [
            {
              role: "system",
              content:
                "You are Thermal's Post-Execution Intent Auditor. Evaluate every goal, invariant/guarantee, and Non-Goal in proposal.md against the observed execution evidence bundle. Respond with STRICT JSON ONLY:\n" +
                '{"verdict":"PASS"|"WARN"|"FAIL","summary":"...","checks":[{"guarantee":"...","status":"PASS"|"WARN"|"FAIL","evidence":"..."}],"residual_notes":["..."]}',
            },
            { role: "user", content: evidencePrompt },
          ],
          { maxTokens: 1024, temperature: 0, streamKind: "intent" }
        );

        if (llmRes.ok && llmRes.content.trim()) {
          const raw = llmRes.content.trim();
          const sIdx = raw.indexOf("{");
          const eIdx = raw.lastIndexOf("}");
          if (sIdx >= 0 && eIdx > sIdx) {
            const parsed = JSON.parse(raw.slice(sIdx, eIdx + 1)) as Record<string, unknown>;
            const normVerdict = (v: unknown): GuaranteeVerdict => {
              const up = String(v ?? "").trim().toUpperCase();
              return up === "FAIL" || up === "WARN" || up === "PASS" ? up : "WARN";
            };
            const parsedChecks: GuaranteeCheck[] = Array.isArray(parsed.checks)
              ? (parsed.checks as Array<Record<string, unknown>>)
                  .filter((c) => c && typeof c === "object")
                  .map((c) => ({
                    guarantee: String(c.guarantee ?? ""),
                    status: normVerdict(c.status),
                    evidence: String(c.evidence ?? ""),
                  }))
              : [];
            const residual = Array.isArray(parsed.residual_notes)
              ? parsed.residual_notes.map(String)
              : [];

            // Preserve any hard deterministic FAILs (e.g. Non-Goal or protected-path breach)
            let finalVerdict = normVerdict(parsed.verdict);
            for (const bc of baseline.checks) {
              if (bc.status === "FAIL") {
                parsedChecks.push(bc);
                finalVerdict = "FAIL";
              }
            }

            report = {
              verdict: finalVerdict,
              summary: String(parsed.summary ?? baseline.summary),
              checks: parsedChecks.length > 0 ? parsedChecks : baseline.checks,
              changed_files: [...changedFiles],
              verification_commands: verificationCommands.map((v) => ({ ...v })),
              preview_diagnostics: previewDiagnostics,
              residual_notes: residual,
              generated_at: new Date().toISOString(),
              auditor: "llm",
            };
          } else {
            report.residual_notes.push("Semantic LLM post-execution audit returned non-JSON; deterministic report used.");
          }
        }
      } catch (err) {
        report.residual_notes.push(
          `Semantic LLM post-execution audit fell back to deterministic checks: ${
            err instanceof Error ? err.message : String(err)
          }`
        );
      }
    }

    this.deliveryReport = report;
    this.emit("intent", "delivery_report", report as unknown as Record<string, unknown>);
    await this.persistCurrentSession();
    return report;
  }

  async listSessions(): Promise<SessionsReply> {
    await this.initPromise;
    const all = await this.store.listAll();
    const sessions: SessionSummary[] = all.map((s) => ({
      id: s.id,
      title: s.title || s.id,
      workspace_path: s.workspace_path || this.vfs.name,
      updated_at: s.updated_at,
      phase: s.phase || "Idle",
      tier: s.tier || "L2",
      message_count: s.intent_messages?.length ?? 0,
      event_count: s.events?.length ?? 0,
    }));
    return { ok: true, active_session_id: this.runId, sessions };
  }

  async createSession(title?: string): Promise<ApiReply> {
    await this.initPromise;
    this.runId = `web-${Date.now()}`;
    this.title = title?.trim() || "New Session";
    this.phase = "Idle";
    this.tier = this.settings.planner_tier;
    this.planMd = "";
    this.activeRuntime = "none";
    this.proposalMd = this.vfs.read("proposal.md") ?? DEFAULT_TRIAL_PROPOSAL;
    this.planRejections = 0;
    this.intentMessages = [];
    this.prefilter = undefined;
    this.intentAudit = undefined;
    this.escalation = undefined;
    this.deliveryReport = undefined;
    this.events = [];
    this.seq = 0;
    this.statusMessage = "Ready";
    await this.persistCurrentSession();
    return { ok: true, state: this.snapshotState() };
  }

  async loadSession(sessionId: string): Promise<SessionLoadReply> {
    await this.initPromise;
    const rec = await this.store.get(sessionId);
    if (!rec) {
      return { ok: false, error: `Session not found: ${sessionId}` };
    }
    this.applyPersistedSession(rec);
    return { ok: true, state: this.snapshotState(), events: [...this.events] };
  }

  async renameSession(sessionId: string, title: string): Promise<{ ok: boolean; error?: string }> {
    await this.initPromise;
    const rec = await this.store.get(sessionId);
    if (!rec) return { ok: false, error: `Session not found: ${sessionId}` };
    rec.title = title.trim() || rec.title;
    rec.updated_at = new Date().toISOString();
    await this.store.put(rec);
    if (sessionId === this.runId) {
      this.title = rec.title;
    }
    return { ok: true };
  }

  async deleteSession(sessionId: string): Promise<{ ok: boolean; error?: string }> {
    await this.initPromise;
    await this.store.remove(sessionId);
    if (sessionId === this.runId) {
      const remaining = await this.store.listAll();
      if (remaining[0]) {
        this.applyPersistedSession(remaining[0]);
      } else {
        await this.createSession();
      }
    }
    return { ok: true };
  }

  async stopRun(): Promise<ApiReply> {
    this.stopFlag = true;
    this.activeAbort?.abort();
    this.webllm.interrupt();
    this.thermalQ4.interrupt();
    this.busy = false;
    this.statusMessage = "Stopped";
    await this.persistCurrentSession();
    return { ok: true, state: this.snapshotState() };
  }

  async listFiles(): Promise<VirtualFileEntry[]> {
    return this.vfs.entries();
  }

  async readWorkspaceFile(path: string): Promise<string | null> {
    return this.vfs.read(path);
  }

  async writeWorkspaceFile(path: string, content: string): Promise<void> {
    await this.vfs.writeAndSync(path, content);
  }

  async resetWorkspace(): Promise<SessionState> {
    this.vfs.resetToStarter(this.conflictDemo);
    this.proposalMd = DEFAULT_TRIAL_PROPOSAL;
    this.planMd = "";
    this.activeRuntime = "none";
    this.phase = "Idle";
    this.prefilter = undefined;
    this.intentAudit = undefined;
    this.escalation = undefined;
    this.deliveryReport = undefined;
    this.events = [];
    this.seq = 0;
    await this.persistCurrentSession();
    return this.snapshotState();
  }

  async exportWorkspaceZip(): Promise<{ filename: string; blob: Blob }> {
    const slug =
      this.vfs.name.replace(/^(?:vfs|local):\/\//, "").replace(/[^a-zA-Z0-9._-]+/g, "-") || "workspace";
    return {
      filename: `${slug}-thermal.zip`,
      blob: buildZipBlob(this.vfs.snapshotAll()),
    };
  }

  // ------------------------------------------------------------------
  // PHP Flow Studio #/embed Live Preview & Browser-Automation Bridge
  // ------------------------------------------------------------------

  private shouldEnablePhpRuntime(): boolean {
    if (this.activeRuntime === "php-preview") return true;
    if (this.vfs.entries().some((e) => e.path.toLowerCase().endsWith(".php"))) return true;
    const phpIntentRe = /\bphp\b|index\.php|\bphp\s+-l\b|\b(?:build|create|run|preview)\b[\s\S]{0,60}\b(?:php|web\s*app|website|sqlite\s+web)\b/i;
    if (phpIntentRe.test(this.proposalMd)) return true;
    if (this.intentMessages.some((m) => phpIntentRe.test(m.content))) return true;
    return false;
  }

  private vfsFilesRecord(): Record<string, string> {
    return Object.fromEntries(this.vfs.snapshotAll());
  }

  private async executeBrowserCmd(
    phase: "Planning" | "Executing",
    command: string,
    rawArgs?: Record<string, unknown>
  ): Promise<{ ok: boolean; data?: Record<string, unknown>; error?: string }> {
    const trimmed = command.trim();
    if (phase === "Executing" && /^php(?:\s+-l|\s+--lint)?(?:\s+[\w./-]+)?$/i.test(trimmed)) {
      const t0 = performance.now();
      const parts = trimmed.split(/\s+/);
      const fileArg = parts.find((p, i) => i > 0 && !p.startsWith("-"));
      try {
        const lintRes = await this.phpPreview.lint(this.vfsFilesRecord(), fileArg);
        const results = Array.isArray(lintRes.results)
          ? (lintRes.results as Array<{ file?: string; ok?: boolean; output?: string }>)
          : [];
        if (results.length === 0) {
          return {
            ok: true,
            data: {
              exit_code: 1,
              stdout: "",
              stderr: "No .php files found in workspace to lint.",
              duration_ms: Math.round(performance.now() - t0),
            },
          };
        }
        const ok = Boolean(lintRes.ok);
        const stdout = results
          .filter((r) => r.ok)
          .map((r) => `No syntax errors detected in ${r.file || ""}`)
          .join("\n");
        const stderr = results
          .filter((r) => !r.ok)
          .map((r) => `${r.file || ""}: ${r.output || "Syntax error"}`)
          .join("\n");
        return {
          ok: true,
          data: {
            exit_code: ok ? 0 : 1,
            stdout: this.vault.redactString(stdout || (ok ? "PHP lint OK" : "")),
            stderr: this.vault.redactString(stderr),
            duration_ms: Math.round(performance.now() - t0),
          },
        };
      } catch (err) {
        return {
          ok: true,
          data: {
            exit_code: 1,
            stdout: "",
            stderr: err instanceof Error ? err.message : String(err),
            duration_ms: Math.round(performance.now() - t0),
          },
        };
      }
    }
    return this.runtime.runCmd(phase, rawArgs ?? { command });
  }

  getPhpPreviewStatus(): PhpPreviewStatus {
    return this.phpPreview.getStatus();
  }

  subscribePhpPreview(cb: (status: PhpPreviewStatus) => void): () => void {
    return this.phpPreview.subscribe(cb);
  }

  positionPhpPreview(hostEl: HTMLElement | null): void {
    this.phpPreview.positionOverHost(hostEl);
  }

  setPhpEmbedUrl(url: string): void {
    this.phpPreview.setEmbedUrl(url);
  }

  async syncAndGotoPhpPreview(url?: string): Promise<Record<string, unknown>> {
    return this.phpPreview.goto(this.vfsFilesRecord(), { url });
  }

  async lintPhpPreview(path?: string): Promise<Record<string, unknown>> {
    return this.phpPreview.lint(this.vfsFilesRecord(), path);
  }

  async inspectPhpPreviewDb(): Promise<unknown> {
    return this.phpPreview.inspectDb();
  }

  async resetPhpPreviewDb(): Promise<Record<string, unknown>> {
    return this.phpPreview.resetDb();
  }

  async callPhpPreviewTool(
    tool: string,
    args: Record<string, unknown> = {}
  ): Promise<{ ok: boolean; data?: Record<string, unknown>; error?: string }> {
    this.activeRuntime = "php-preview";
    try {
      const files = this.vfsFilesRecord();
      let res: unknown;
      switch (tool) {
        case "php_sync":
          res = await this.phpPreview.syncVfsFiles(files);
          break;
        case "php_lint":
          res = await this.phpPreview.lint(files, typeof args.path === "string" ? args.path : undefined);
          break;
        case "php_request":
          res = await this.phpPreview.request(files, {
            method: typeof args.method === "string" ? args.method : "GET",
            path: typeof args.path === "string" ? args.path : "/index.php",
            post: Array.isArray(args.post) ? (args.post as [string, string][]) : undefined,
          });
          break;
        case "php_db": {
          const act = String(args.action || "inspect");
          if (act === "query") {
            res = await this.phpPreview.runSql(
              String(args.sql ?? ""),
              typeof args.dbId === "string" ? args.dbId : undefined
            );
          } else if (act === "reset") {
            res = await this.phpPreview.resetDb();
          } else {
            res = { databases: await this.phpPreview.inspectDb() };
          }
          break;
        }
        case "browser_action": {
          const act = String(args.action || "snapshot");
          if (act === "goto") {
            res = await this.phpPreview.goto(files, {
              url: typeof args.url === "string" ? args.url : "/index.php",
            });
          } else if (act === "click") {
            res = await this.phpPreview.click(String(args.selector ?? ""));
          } else if (act === "fill") {
            res = await this.phpPreview.fill(String(args.selector ?? ""), String(args.value ?? ""));
          } else if (act === "submit") {
            res = await this.phpPreview.submit(typeof args.selector === "string" ? args.selector : undefined);
          } else if (act === "eval") {
            res = await this.phpPreview.evalInPreview(String(args.expression ?? ""));
          } else {
            res = await this.phpPreview.snapshot({ includeHtml: Boolean(args.includeHtml) });
          }
          break;
        }
        case "db_inspect":
          res = { databases: await this.phpPreview.inspectDb() };
          break;
        case "db_query":
          res = await this.phpPreview.runSql(
            String(args.sql ?? ""),
            typeof args.dbId === "string" ? args.dbId : undefined
          );
          break;
        case "db_reset":
          res = await this.phpPreview.resetDb();
          break;
        case "browser_goto":
          res = await this.phpPreview.goto(files, {
            url: typeof args.url === "string" ? args.url : "/index.php",
            method: typeof args.method === "string" ? args.method : "GET",
          });
          break;
        case "browser_click":
          res = await this.phpPreview.click(String(args.selector ?? ""));
          break;
        case "browser_fill":
          res = await this.phpPreview.fill(String(args.selector ?? ""), String(args.value ?? ""));
          break;
        case "browser_submit":
          res = await this.phpPreview.submit(typeof args.selector === "string" ? args.selector : undefined);
          break;
        case "browser_snapshot":
          res = await this.phpPreview.snapshot({ includeHtml: Boolean(args.includeHtml) });
          break;
        case "browser_eval":
          res = await this.phpPreview.evalInPreview(String(args.expression ?? ""));
          break;
        default:
          return { ok: false, error: `Unknown PHP preview tool: ${tool}` };
      }
      const data =
        res && typeof res === "object" ? (res as Record<string, unknown>) : { result: res };
      return { ok: true, data };
    } catch (err) {
      return { ok: false, error: err instanceof Error ? err.message : String(err) };
    }
  }
}
