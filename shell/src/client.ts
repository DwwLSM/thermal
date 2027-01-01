import type { ApiReply, EventRecord, SessionState } from "./types";

export class ThermalApiClient {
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

  async pushProposal(content: string, conflictDemo: boolean): Promise<ApiReply> {
    return this.post("/api/proposal", { content, conflict_demo: conflictDemo });
  }

  async verifyPlan(planMd?: string): Promise<ApiReply> {
    return this.post("/api/verify", planMd !== undefined ? { plan_md: planMd } : {});
  }

  async approvePlan(): Promise<ApiReply> {
    return this.post("/api/plan/approve", {});
  }

  async rejectPlan(reason: string): Promise<ApiReply> {
    return this.post("/api/plan/reject", { reason });
  }

  async escalateToL2(): Promise<ApiReply> {
    return this.post("/api/escalate/l2", {});
  }

  async rollback(): Promise<ApiReply> {
    return this.post("/api/rollback", {});
  }

  connectEvents(
    onEvent: (event: EventRecord) => void,
    onConnectionChange: (connected: boolean) => void
  ): void {
    this.disconnectEvents();
    const es = new EventSource(`${this.baseUrl}/api/events`);
    this.eventSource = es;

    const knownEvents = [
      "proposal_pushed",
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
        // Ignore non-JSON heartbeat comments.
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

  private async post(path: string, body: Record<string, unknown>): Promise<ApiReply> {
    const res = await fetch(`${this.baseUrl}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return (await res.json()) as ApiReply;
  }
}
