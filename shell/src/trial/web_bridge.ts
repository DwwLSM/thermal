import type { ThermalBackend, VirtualFileEntry } from "../backend";
import { HttpBackend } from "../client";
import type {
  ApiReply,
  ConfigReply,
  ConfigTestReply,
  EventRecord,
  IntentTemplateParam,
  LocalEngineStatus,
  PhpPreviewStatus,
  SandboxInfoReply,
  SecretsReply,
  SessionLoadReply,
  SessionsReply,
  SessionState,
  TemplateInstantiateReply,
  TemplateRuntimeKind,
  TemplatesReply,
  WebGpuStatus,
  WorkspaceFileReply,
  WorkspaceGitReply,
  WorkspaceReply,
  WorkspaceTreeReply,
} from "../types";
import { BrowserTrialBackend } from "./browser_backend";

export class WebWorkbenchBackend implements ThermalBackend {
  readonly mode = "trial" as const;

  private readonly browserBackend: BrowserTrialBackend;
  private localBackend: HttpBackend | null = null;
  private localStatus: LocalEngineStatus;
  private eventCb: ((ev: EventRecord) => void) | null = null;
  private connCb: ((connected: boolean) => void) | null = null;

  constructor() {
    this.browserBackend = new BrowserTrialBackend();
    this.localStatus = {
      connected: false,
      url: this.browserBackend.getLocalEngineUrl(),
    };
  }

  private active(): ThermalBackend {
    return this.localBackend ?? this.browserBackend;
  }

  getLocalEngineStatus(): LocalEngineStatus {
    return { ...this.localStatus };
  }

  async connectLocalEngine(rawUrl: string): Promise<LocalEngineStatus> {
    const url = rawUrl.trim().replace(/\/+$/, "") || "http://127.0.0.1:7788";
    this.browserBackend.setLocalEngineUrl(url);
    try {
      const controller = new AbortController();
      const timer = window.setTimeout(() => controller.abort(), 5000);
      const res = await fetch(`${url}/api/health`, {
        method: "GET",
        signal: controller.signal,
      }).finally(() => window.clearTimeout(timer));

      if (!res.ok) {
        this.localStatus = {
          connected: false,
          url,
          error: `Local engine responded with HTTP ${res.status}`,
        };
        return this.getLocalEngineStatus();
      }
      const data = (await res.json()) as { ok?: boolean; name?: string; version?: string };
      if (!data.ok || data.name !== "thermal-core") {
        this.localStatus = {
          connected: false,
          url,
          error: "Endpoint did not identify as thermal-core",
        };
        return this.getLocalEngineStatus();
      }

      this.browserBackend.disconnectEvents();
      this.localBackend?.disconnectEvents();
      this.localBackend = new HttpBackend(url);
      this.localStatus = {
        connected: true,
        url,
        version: data.version || "local",
      };
      if (this.eventCb && this.connCb) {
        this.localBackend.connectEvents(this.eventCb, this.connCb);
      }
      return this.getLocalEngineStatus();
    } catch (err) {
      const isAbort = err instanceof DOMException && err.name === "AbortError";
      this.localStatus = {
        connected: false,
        url,
        error: isAbort
          ? `Timed out reaching ${url}. Start local Thermal (thermal.exe or ./thermal --no-open) first.`
          : `Could not reach ${url}. Make sure local Thermal v0.2+ is running (CORS allows https://dwwlsm.github.io).`,
      };
      return this.getLocalEngineStatus();
    }
  }

  async disconnectLocalEngine(): Promise<LocalEngineStatus> {
    this.localBackend?.disconnectEvents();
    this.localBackend = null;
    this.localStatus = {
      connected: false,
      url: this.localStatus.url,
    };
    if (this.eventCb && this.connCb) {
      this.browserBackend.connectEvents(this.eventCb, this.connCb);
    }
    return this.getLocalEngineStatus();
  }

  // WebGPU hooks
  getWebGpuStatus(): WebGpuStatus {
    return this.browserBackend.getWebGpuStatus();
  }

  subscribeWebGpu(cb: (status: WebGpuStatus) => void): () => void {
    return this.browserBackend.subscribeWebGpu(cb);
  }

  loadWebGpuModel(modelId?: string): Promise<WebGpuStatus> {
    return this.browserBackend.loadWebGpuModel(modelId);
  }

  unloadWebGpuModel(): Promise<WebGpuStatus> {
    return this.browserBackend.unloadWebGpuModel();
  }

  getThermalQ4Status(): WebGpuStatus {
    return this.browserBackend.getThermalQ4Status();
  }

  subscribeThermalQ4(cb: (status: WebGpuStatus) => void): () => void {
    return this.browserBackend.subscribeThermalQ4(cb);
  }

  loadThermalQ4Model(options?: {
    baseUrl?: string;
    modelId?: string;
    syncNgramMode?: "eager" | "background" | "skip" | "bypass";
  }): Promise<WebGpuStatus> {
    return this.browserBackend.loadThermalQ4Model(options);
  }

  unloadThermalQ4Model(): Promise<WebGpuStatus> {
    return this.browserBackend.unloadThermalQ4Model();
  }

  // Delegated ThermalBackend methods
  getState(): Promise<SessionState | null> {
    return this.active().getState();
  }
  getConfig(): Promise<ConfigReply> {
    return this.active().getConfig();
  }
  saveConfig(payload: Record<string, unknown>): Promise<ConfigReply> {
    return this.active().saveConfig(payload);
  }
  testConnection(payload: Record<string, unknown>): Promise<ConfigTestReply> {
    return this.active().testConnection(payload);
  }
  getSandboxInfo(): Promise<SandboxInfoReply> {
    return this.active().getSandboxInfo();
  }
  listSecrets(): Promise<SecretsReply> {
    return this.active().listSecrets();
  }
  setSecret(name: string, value: string, enabled = true): Promise<SecretsReply> {
    return this.active().setSecret(name, value, enabled);
  }
  toggleSecret(name: string, enabled: boolean): Promise<SecretsReply> {
    return this.active().toggleSecret(name, enabled);
  }
  deleteSecret(name: string): Promise<SecretsReply> {
    return this.active().deleteSecret(name);
  }
  setVaultSessionOnly(sessionOnly: boolean): Promise<SecretsReply> {
    if (this.localBackend) {
      return this.localBackend.listSecrets();
    }
    return this.browserBackend.setVaultSessionOnly(sessionOnly);
  }
  setWorkspace(path: string): Promise<WorkspaceReply> {
    return this.active().setWorkspace(path);
  }
  browseWorkspace(initialDir?: string): Promise<WorkspaceReply> {
    return this.active().browseWorkspace(initialDir);
  }
  getWorkspaceTree(path?: string): Promise<WorkspaceTreeReply> {
    return this.active().getWorkspaceTree(path);
  }
  getWorkspaceFile(path: string): Promise<WorkspaceFileReply> {
    return this.active().getWorkspaceFile(path);
  }
  getWorkspaceGit(): Promise<WorkspaceGitReply> {
    return this.active().getWorkspaceGit();
  }
  saveDoc(doc: "proposal" | "plan", content: string): Promise<ApiReply> {
    return this.active().saveDoc(doc, content);
  }
  listTemplates(): Promise<TemplatesReply> {
    return this.active().listTemplates();
  }
  saveTemplate(payload: {
    slug?: string;
    title?: string;
    description?: string;
    track?: string;
    runtime?: TemplateRuntimeKind;
    params?: IntentTemplateParam[];
    body?: string;
    markdown?: string;
  }): Promise<TemplatesReply> {
    return this.active().saveTemplate(payload);
  }
  deleteTemplate(slug: string): Promise<TemplatesReply> {
    return this.active().deleteTemplate(slug);
  }
  instantiateTemplate(
    slug: string,
    values: Record<string, string>
  ): Promise<TemplateInstantiateReply> {
    return this.active().instantiateTemplate(slug, values);
  }
  listSessions(): Promise<SessionsReply> {
    return this.active().listSessions();
  }
  createSession(title?: string): Promise<ApiReply> {
    return this.active().createSession(title);
  }
  loadSession(sessionId: string): Promise<SessionLoadReply> {
    return this.active().loadSession(sessionId);
  }
  renameSession(sessionId: string, title: string): Promise<{ ok: boolean; error?: string }> {
    return this.active().renameSession(sessionId, title);
  }
  deleteSession(sessionId: string): Promise<{ ok: boolean; error?: string }> {
    return this.active().deleteSession(sessionId);
  }
  stopRun(): Promise<ApiReply> {
    return this.active().stopRun();
  }
  intentChat(
    message: string,
    options?: { reset?: boolean; generate_proposal?: boolean; stream?: boolean; tier?: string }
  ): Promise<ApiReply> {
    return this.active().intentChat(message, options);
  }
  pushProposal(
    content: string,
    options: { conflictDemo: boolean; mockMode: boolean; async?: boolean }
  ): Promise<ApiReply> {
    return this.active().pushProposal(content, options);
  }
  verifyPlan(planMd?: string): Promise<ApiReply> {
    return this.active().verifyPlan(planMd);
  }
  approvePlan(asyncRun?: boolean): Promise<ApiReply> {
    return this.active().approvePlan(asyncRun);
  }
  rejectPlan(reason: string): Promise<ApiReply> {
    return this.active().rejectPlan(reason);
  }
  escalateToL2(asyncRun?: boolean): Promise<ApiReply> {
    return this.active().escalateToL2(asyncRun);
  }
  rollback(): Promise<ApiReply> {
    return this.active().rollback();
  }

  connectEvents(
    onEvent: (event: EventRecord) => void,
    onConnectionChange: (connected: boolean) => void
  ): void {
    this.eventCb = onEvent;
    this.connCb = onConnectionChange;
    this.active().connectEvents(onEvent, onConnectionChange);
  }

  disconnectEvents(): void {
    this.active().disconnectEvents();
    this.eventCb = null;
    this.connCb = null;
  }

  // VFS helpers (available when in browser mode)
  listFiles(): Promise<VirtualFileEntry[]> {
    return this.browserBackend.listFiles();
  }
  readWorkspaceFile(path: string): Promise<string | null> {
    return this.browserBackend.readWorkspaceFile(path);
  }
  writeWorkspaceFile(path: string, content: string): Promise<void> {
    return this.browserBackend.writeWorkspaceFile(path, content);
  }
  resetWorkspace(): Promise<SessionState> {
    return this.browserBackend.resetWorkspace();
  }
  exportWorkspaceZip(): Promise<{ filename: string; blob: Blob }> {
    return this.browserBackend.exportWorkspaceZip();
  }

  // PHP Flow Studio #/embed preview & browser automation bridge (trial mode only)
  getPhpPreviewStatus(): PhpPreviewStatus {
    return this.browserBackend.getPhpPreviewStatus();
  }
  subscribePhpPreview(cb: (status: PhpPreviewStatus) => void): () => void {
    return this.browserBackend.subscribePhpPreview(cb);
  }
  positionPhpPreview(hostEl: HTMLElement | null): void {
    this.browserBackend.positionPhpPreview(hostEl);
  }
  setPhpEmbedUrl(url: string): void {
    this.browserBackend.setPhpEmbedUrl(url);
  }
  syncAndGotoPhpPreview(url?: string): Promise<Record<string, unknown>> {
    return this.browserBackend.syncAndGotoPhpPreview(url);
  }
  lintPhpPreview(path?: string): Promise<Record<string, unknown>> {
    return this.browserBackend.lintPhpPreview(path);
  }
  inspectPhpPreviewDb(): Promise<unknown> {
    return this.browserBackend.inspectPhpPreviewDb();
  }
  resetPhpPreviewDb(): Promise<Record<string, unknown>> {
    return this.browserBackend.resetPhpPreviewDb();
  }
  callPhpPreviewTool(
    tool: string,
    args?: Record<string, unknown>
  ): Promise<{ ok: boolean; data?: Record<string, unknown>; error?: string }> {
    return this.browserBackend.callPhpPreviewTool(tool, args);
  }
}

export function createWebWorkbenchBackend(): ThermalBackend {
  return new WebWorkbenchBackend();
}
