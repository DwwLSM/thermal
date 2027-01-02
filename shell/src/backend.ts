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
} from "./types";

export type BackendMode = "desktop" | "trial";

export interface VirtualFileEntry {
  path: string;
  bytes: number;
  modified: boolean;
}

export interface ThermalBackend {
  readonly mode: BackendMode;

  getState(): Promise<SessionState | null>;
  getConfig(): Promise<ConfigReply>;
  saveConfig(payload: Record<string, unknown>): Promise<ConfigReply>;
  testConnection(payload: Record<string, unknown>): Promise<ConfigTestReply>;
  getSandboxInfo(): Promise<SandboxInfoReply>;
  listSecrets(): Promise<SecretsReply>;
  setSecret(name: string, value: string, enabled?: boolean): Promise<SecretsReply>;
  toggleSecret(name: string, enabled: boolean): Promise<SecretsReply>;
  deleteSecret(name: string): Promise<SecretsReply>;
  setVaultSessionOnly?(sessionOnly: boolean): Promise<SecretsReply>;
  setWorkspace(path: string): Promise<WorkspaceReply>;
  browseWorkspace(initialDir?: string): Promise<WorkspaceReply>;

  // Workspace explorer & git API
  getWorkspaceTree(path?: string): Promise<WorkspaceTreeReply>;
  getWorkspaceFile(path: string): Promise<WorkspaceFileReply>;
  getWorkspaceGit(): Promise<WorkspaceGitReply>;
  saveDoc(doc: "proposal" | "plan", content: string): Promise<ApiReply>;

  // Intent & Guarantee Template Factory API
  listTemplates(): Promise<TemplatesReply>;
  saveTemplate(payload: {
    slug?: string;
    title?: string;
    description?: string;
    track?: string;
    runtime?: TemplateRuntimeKind;
    params?: IntentTemplateParam[];
    body?: string;
    markdown?: string;
  }): Promise<TemplatesReply>;
  deleteTemplate(slug: string): Promise<TemplatesReply>;
  instantiateTemplate(
    slug: string,
    values: Record<string, string>
  ): Promise<TemplateInstantiateReply>;

  // Multi-session persistence API
  listSessions(): Promise<SessionsReply>;
  createSession(title?: string): Promise<ApiReply>;
  loadSession(sessionId: string): Promise<SessionLoadReply>;
  renameSession(sessionId: string, title: string): Promise<{ ok: boolean; error?: string }>;
  deleteSession(sessionId: string): Promise<{ ok: boolean; error?: string }>;
  stopRun(): Promise<ApiReply>;

  intentChat(
    message: string,
    options?: { reset?: boolean; generate_proposal?: boolean; stream?: boolean; tier?: string }
  ): Promise<ApiReply>;

  pushProposal(
    content: string,
    options: { conflictDemo: boolean; mockMode: boolean; async?: boolean }
  ): Promise<ApiReply>;

  verifyPlan(planMd?: string): Promise<ApiReply>;
  approvePlan(asyncRun?: boolean): Promise<ApiReply>;
  rejectPlan(reason: string): Promise<ApiReply>;
  escalateToL2(asyncRun?: boolean): Promise<ApiReply>;
  rollback(): Promise<ApiReply>;

  connectEvents(
    onEvent: (event: EventRecord) => void,
    onConnectionChange: (connected: boolean) => void
  ): void;
  disconnectEvents(): void;

  // Optional in-browser VFS hooks (trial mode only)
  listFiles?(): Promise<VirtualFileEntry[]>;
  readWorkspaceFile?(path: string): Promise<string | null>;
  writeWorkspaceFile?(path: string, content: string): Promise<void>;
  resetWorkspace?(): Promise<SessionState>;
  exportWorkspaceZip?(): Promise<{ filename: string; blob: Blob }>;

  // Optional WebGPU & Local Engine Bridge hooks (online web build only)
  getWebGpuStatus?(): WebGpuStatus;
  subscribeWebGpu?(cb: (status: WebGpuStatus) => void): () => void;
  loadWebGpuModel?(modelId?: string): Promise<WebGpuStatus>;
  unloadWebGpuModel?(): Promise<WebGpuStatus>;
  getThermalQ4Status?(): WebGpuStatus;
  subscribeThermalQ4?(cb: (status: WebGpuStatus) => void): () => void;
  loadThermalQ4Model?(options?: {
    baseUrl?: string;
    modelId?: string;
    syncNgramMode?: "eager" | "background" | "skip" | "bypass";
  }): Promise<WebGpuStatus>;
  unloadThermalQ4Model?(): Promise<WebGpuStatus>;
  getLocalEngineStatus?(): LocalEngineStatus;
  connectLocalEngine?(url: string): Promise<LocalEngineStatus>;
  disconnectLocalEngine?(): Promise<LocalEngineStatus>;

  // Optional PHP Flow Studio #/embed preview & browser-control hooks (trial mode only)
  getPhpPreviewStatus?(): PhpPreviewStatus;
  subscribePhpPreview?(cb: (status: PhpPreviewStatus) => void): () => void;
  positionPhpPreview?(hostEl: HTMLElement | null): void;
  setPhpEmbedUrl?(url: string): void;
  syncAndGotoPhpPreview?(url?: string): Promise<Record<string, unknown>>;
  lintPhpPreview?(path?: string): Promise<Record<string, unknown>>;
  inspectPhpPreviewDb?(): Promise<unknown>;
  resetPhpPreviewDb?(): Promise<Record<string, unknown>>;
  callPhpPreviewTool?(tool: string, args?: Record<string, unknown>): Promise<{ ok: boolean; data?: Record<string, unknown>; error?: string }>;
}
