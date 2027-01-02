import type { ThermalBackend } from "./backend";
import type {
  ApiReply,
  ConfigReply,
  ConfigTestReply,
  EventRecord,
  IntentTemplateParam,
  SandboxInfoReply,
  SecretsReply,
  SessionLoadReply,
  SessionsReply,
  SessionState,
  TemplateInstantiateReply,
  TemplateRuntimeKind,
  TemplatesReply,
  WorkspaceFileReply,
  WorkspaceGitReply,
  WorkspaceReply,
  WorkspaceTreeReply,
} from "./types";

export type { ThermalBackend, VirtualFileEntry } from "./backend";

export class HttpBackend implements ThermalBackend {
  readonly mode = "desktop" as const;
  private readonly baseUrl: string;
  private eventSource: EventSource | null = null;

  constructor(baseUrl = "") {
    this.baseUrl = baseUrl.replace(/\/$/, "");
  }

  async getState(): Promise<SessionState | null> {
    const res = await fetch(`${this.baseUrl}/api/state`);
    const data = (await res.json()) as ApiReply;
    return data.state ?? null;
  }

  async getConfig(): Promise<ConfigReply> {
    const res = await fetch(`${this.baseUrl}/api/config`);
    return (await res.json()) as ConfigReply;
  }

  async saveConfig(payload: Record<string, unknown>): Promise<ConfigReply> {
    return this.post<ConfigReply>("/api/config", payload);
  }

  async testConnection(payload: Record<string, unknown>): Promise<ConfigTestReply> {
    return this.post<ConfigTestReply>("/api/config/test", payload);
  }

  async getSandboxInfo(): Promise<SandboxInfoReply> {
    const res = await fetch(`${this.baseUrl}/api/sandbox`);
    return (await res.json()) as SandboxInfoReply;
  }

  async listSecrets(): Promise<SecretsReply> {
    const res = await fetch(`${this.baseUrl}/api/secrets`);
    return (await res.json()) as SecretsReply;
  }

  async setSecret(name: string, value: string, enabled = true): Promise<SecretsReply> {
    return this.post<SecretsReply>("/api/secrets", { name, value, enabled });
  }

  async toggleSecret(name: string, enabled: boolean): Promise<SecretsReply> {
    return this.post<SecretsReply>("/api/secrets/toggle", { name, enabled });
  }

  async deleteSecret(name: string): Promise<SecretsReply> {
    return this.post<SecretsReply>("/api/secrets/delete", { name });
  }

  async setWorkspace(path: string): Promise<WorkspaceReply> {
    return this.post<WorkspaceReply>("/api/workspace", { path });
  }

  async browseWorkspace(initialDir?: string): Promise<WorkspaceReply> {
    return this.post<WorkspaceReply>(
      "/api/workspace/browse",
      initialDir ? { initial_dir: initialDir } : {}
    );
  }

  async getWorkspaceTree(path = ""): Promise<WorkspaceTreeReply> {
    const q = path ? `?path=${encodeURIComponent(path)}` : "";
    const res = await fetch(`${this.baseUrl}/api/workspace/tree${q}`);
    return (await res.json()) as WorkspaceTreeReply;
  }

  async getWorkspaceFile(path: string): Promise<WorkspaceFileReply> {
    const res = await fetch(`${this.baseUrl}/api/workspace/file?path=${encodeURIComponent(path)}`);
    return (await res.json()) as WorkspaceFileReply;
  }

  async getWorkspaceGit(): Promise<WorkspaceGitReply> {
    const res = await fetch(`${this.baseUrl}/api/workspace/git`);
    return (await res.json()) as WorkspaceGitReply;
  }

  async saveDoc(doc: "proposal" | "plan", content: string): Promise<ApiReply> {
    return this.post<ApiReply>("/api/docs", { doc, content });
  }

  async listTemplates(): Promise<TemplatesReply> {
    const res = await fetch(`${this.baseUrl}/api/templates`);
    return (await res.json()) as TemplatesReply;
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
    return this.post<TemplatesReply>("/api/templates", payload as Record<string, unknown>);
  }

  async deleteTemplate(slug: string): Promise<TemplatesReply> {
    return this.post<TemplatesReply>("/api/templates/delete", { slug });
  }

  async instantiateTemplate(
    slug: string,
    values: Record<string, string>
  ): Promise<TemplateInstantiateReply> {
    return this.post<TemplateInstantiateReply>("/api/templates/instantiate", { slug, values });
  }

  async listSessions(): Promise<SessionsReply> {
    const res = await fetch(`${this.baseUrl}/api/sessions`);
    return (await res.json()) as SessionsReply;
  }

  async createSession(title?: string): Promise<ApiReply> {
    return this.post<ApiReply>("/api/sessions", title ? { title } : {});
  }

  async loadSession(sessionId: string): Promise<SessionLoadReply> {
    return this.post<SessionLoadReply>("/api/sessions/load", { session_id: sessionId });
  }

  async renameSession(sessionId: string, title: string): Promise<{ ok: boolean; error?: string }> {
    return this.post<{ ok: boolean; error?: string }>("/api/sessions/rename", {
      session_id: sessionId,
      title,
    });
  }

  async deleteSession(sessionId: string): Promise<{ ok: boolean; error?: string }> {
    return this.post<{ ok: boolean; error?: string }>("/api/sessions/delete", {
      session_id: sessionId,
    });
  }

  async stopRun(): Promise<ApiReply> {
    return this.post<ApiReply>("/api/stop", {});
  }

  async intentChat(
    message: string,
    options: { reset?: boolean; generate_proposal?: boolean; stream?: boolean; tier?: string } = {}
  ): Promise<ApiReply> {
    return this.post<ApiReply>("/api/intent/chat", {
      message,
      reset: options.reset ?? false,
      generate_proposal: options.generate_proposal ?? false,
      stream: options.stream ?? false,
      ...(options.tier ? { tier: options.tier } : {}),
    });
  }

  async pushProposal(
    content: string,
    options: { conflictDemo: boolean; mockMode: boolean; async?: boolean }
  ): Promise<ApiReply> {
    return this.post<ApiReply>("/api/proposal", {
      content,
      conflict_demo: options.conflictDemo,
      mock_mode: options.mockMode,
      async: options.async ?? true,
    });
  }

  async verifyPlan(planMd?: string): Promise<ApiReply> {
    return this.post<ApiReply>("/api/verify", planMd !== undefined ? { plan_md: planMd } : {});
  }

  async approvePlan(asyncRun = true): Promise<ApiReply> {
    return this.post<ApiReply>("/api/plan/approve", { async: asyncRun });
  }

  async rejectPlan(reason: string): Promise<ApiReply> {
    return this.post<ApiReply>("/api/plan/reject", { reason });
  }

  async escalateToL2(asyncRun = true): Promise<ApiReply> {
    return this.post<ApiReply>("/api/escalate/l2", { async: asyncRun });
  }

  async rollback(): Promise<ApiReply> {
    return this.post<ApiReply>("/api/rollback", {});
  }

  connectEvents(
    onEvent: (event: EventRecord) => void,
    onConnectionChange: (connected: boolean) => void
  ): void {
    this.disconnectEvents();
    const es = new EventSource(`${this.baseUrl}/api/events`);
    this.eventSource = es;

    const knownEvents = [
      "session_meta",
      "intent_chat_delta",
      "intent_reasoning_delta",
      "exec_text_delta",
      "exec_reasoning_delta",
      "intent_chat_turn",
      "intent_chat_error",
      "template_saved",
      "template_instantiated",
      "proposal_pushed",
      "llm_turn",
      "tool_call",
      "tool_blocked",
      "prefilter_passed",
      "prefilter_rejected",
      "intent_audit_approved",
      "intent_audit_rejected",
      "plan_approved",
      "escalated",
      "elevated_to_l2",
      "verification_result",
      "delivery_report",
      "run_finished",
      "circuit_breaker_halt",
      "git_rollback",
    ];

    const handleMessage = (ev: MessageEvent<string>): void => {
      try {
        const parsed = JSON.parse(ev.data) as EventRecord;
        onEvent(parsed);
      } catch {
        // Ignore heartbeat comments.
      }
    };

    for (const name of knownEvents) {
      es.addEventListener(name, handleMessage as EventListener);
    }
    es.onmessage = handleMessage;
    es.onopen = () => onConnectionChange(true);
    es.onerror = () => onConnectionChange(false);
  }

  disconnectEvents(): void {
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }
  }

  private async post<T>(path: string, body: Record<string, unknown>): Promise<T> {
    const res = await fetch(`${this.baseUrl}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return (await res.json()) as T;
  }
}

export const ThermalApiClient = HttpBackend;

export async function createBackend(): Promise<ThermalBackend> {
  if (import.meta.env.VITE_THERMAL_MODE === "trial") {
    const { createWebWorkbenchBackend } = await import("./trial/web_bridge");
    return createWebWorkbenchBackend();
  }
  return new HttpBackend("");
}
