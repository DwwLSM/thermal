import type {
  ApiReply,
  ConfigReply,
  ConfigTestReply,
  EventRecord,
  SessionState,
  WorkspaceReply,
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
  setWorkspace(path: string): Promise<WorkspaceReply>;
  browseWorkspace(initialDir?: string): Promise<WorkspaceReply>;

  intentChat(
    message: string,
    options?: { reset?: boolean; generate_proposal?: boolean }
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

  // Optional in-browser VFS inspection & export hooks (implemented by BrowserTrialBackend)
  listFiles?(): Promise<VirtualFileEntry[]>;
  readWorkspaceFile?(path: string): Promise<string | null>;
  writeWorkspaceFile?(path: string, content: string): Promise<void>;
  resetWorkspace?(): Promise<SessionState>;
  exportWorkspaceZip?(): Promise<{ filename: string; blob: Blob }>;
}
