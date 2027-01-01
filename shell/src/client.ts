import type { ThermalBackend } from "./backend";
import { BrowserTrialBackend } from "./trial/browser_backend";
import type {
  ApiReply,
  ConfigReply,
  ConfigTestReply,
  EventRecord,
  SessionState,
  WorkspaceReply,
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

  async setWorkspace(path: string): Promise<WorkspaceReply> {
    return this.post<WorkspaceReply>("/api/workspace", { path });
  }

  async browseWorkspace(initialDir?: string): Promise<WorkspaceReply> {
    return this.post<WorkspaceReply>(
      "/api/workspace/browse",
      initialDir ? { initial_dir: initialDir } : {}
    );
  }

  async intentChat(
    message: string,
    options: { reset?: boolean; generate_proposal?: boolean } = {}
  ): Promise<ApiReply> {
    return this.post<ApiReply>("/api/intent/chat", {
      message,
      reset: options.reset ?? false,
      generate_proposal: options.generate_proposal ?? false,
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
      "intent_chat_turn",
      "intent_chat_error",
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

// Backwards-compatible alias for desktop bridge consumers
export const ThermalApiClient = HttpBackend;

export function createBackend(): ThermalBackend {
  if (import.meta.env.VITE_THERMAL_MODE === "trial") {
    return new BrowserTrialBackend();
  }
  return new HttpBackend("");
}
