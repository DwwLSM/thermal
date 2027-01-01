import "./styles.css";
import { createBackend, type ThermalBackend, type VirtualFileEntry } from "./client";
import type {
  ConfigTestReply,
  EventRecord,
  LayoutMode,
  MaskedUserConfig,
  SessionState,
  StreamKind,
  WorkspaceInfo,
} from "./types";

const DESKTOP_DOWNLOAD_URL = "https://dwwlsm.github.io/thermal/#download";

const DEFAULT_PROPOSAL = `# Proposal

## Objective
Describe the target behavior and acceptance criteria for the selected repository.

## Invariants
- Preserve existing public interfaces and passing tests.

## Non-Goals
- Do not modify \`proposal.md\` or unrelated modules.
`;

const AUTO_EXPAND_EVENTS = new Set([
  "prefilter_rejected",
  "intent_audit_rejected",
  "tool_blocked",
  "escalated",
  "circuit_breaker_halt",
]);

interface PaletteAction {
  id: string;
  label: string;
  shortcut?: string;
  run: () => void | Promise<void>;
}

interface SettingsDraft {
  baseUrl: string;
  apiKeyInput: string;
  clearApiKey: boolean;
  l1Model: string;
  l2Model: string;
  plannerTier: "L1" | "L2";
  supportsDeveloperRole: boolean;
  maxTokensField: string;
  thinkingFormat: string;
  mockMode: boolean;
  workspaceInput: string;
}

interface UiState {
  connected: boolean;
  busy: boolean;
  chatBusy: boolean;
  settingsOpen: boolean;
  settingsBusy: boolean;
  testResult: ConfigTestReply | null;
  settingsFeedback: string;
  errorBanner: string;
  layoutMode: LayoutMode;
  focusedStream: StreamKind;
  drawerOpen: boolean;
  conflictDemo: boolean;
  paletteOpen: boolean;
  paletteQuery: string;
  chatInput: string;
  proposalDraft: string;
  userConfig: MaskedUserConfig | null;
  workspace: WorkspaceInfo | null;
  session: SessionState | null;
  events: EventRecord[];
  expandedSeqs: Set<number>;
  draft: SettingsDraft;
  vfsFiles: VirtualFileEntry[];
  vfsOpen: boolean;
  vfsSelectedPath: string;
  vfsSelectedContent: string;
  vfsHtmlPreview: string | null;
}

const api: ThermalBackend = createBackend();
const isTrialMode = import.meta.env.VITE_THERMAL_MODE === "trial";

const state: UiState = {
  connected: false,
  busy: false,
  chatBusy: false,
  settingsOpen: false,
  settingsBusy: false,
  testResult: null,
  settingsFeedback: "",
  errorBanner: "",
  layoutMode: window.innerWidth >= 1024 ? "split" : "single",
  focusedStream: "intent",
  drawerOpen: false,
  conflictDemo: false,
  paletteOpen: false,
  paletteQuery: "",
  chatInput: "",
  proposalDraft: DEFAULT_PROPOSAL,
  userConfig: null,
  workspace: null,
  session: null,
  events: [],
  expandedSeqs: new Set<number>(),
  draft: {
    baseUrl: "https://api.openai.com/v1",
    apiKeyInput: "",
    clearApiKey: false,
    l1Model: "gpt-4o-mini",
    l2Model: "gpt-4o",
    plannerTier: "L2",
    supportsDeveloperRole: true,
    maxTokensField: "max_tokens",
    thinkingFormat: "none",
    mockMode: isTrialMode,
    workspaceInput: "",
  },
  vfsFiles: [],
  vfsOpen: false,
  vfsSelectedPath: "",
  vfsSelectedContent: "",
  vfsHtmlPreview: null,
};

let pollTimer: number | null = null;

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function shortWorkspaceName(path: string): string {
  if (!path) return "No workspace";
  const parts = path.replace(/\\/g, "/").split("/").filter(Boolean);
  return parts[parts.length - 1] ?? path;
}

function syncDraftFromConfig(cfg: MaskedUserConfig, ws?: WorkspaceInfo): void {
  state.userConfig = cfg;
  if (ws) state.workspace = ws;
  state.draft = {
    baseUrl: cfg.l2.base_url || cfg.l1.base_url || "https://api.openai.com/v1",
    apiKeyInput: "",
    clearApiKey: false,
    l1Model: cfg.l1.model || "gpt-4o-mini",
    l2Model: cfg.l2.model || "gpt-4o",
    plannerTier: cfg.planner_tier,
    supportsDeveloperRole: cfg.l2.compat.supports_developer_role,
    maxTokensField: cfg.l2.compat.max_tokens_field || "max_tokens",
    thinkingFormat: cfg.l2.compat.thinking_format || "none",
    mockMode: cfg.mock_mode,
    workspaceInput: ws?.path || cfg.workspace_path || "",
  };
}

async function refreshVfsSnapshot(): Promise<void> {
  if (!isTrialMode || !api.listFiles) return;
  state.vfsFiles = await api.listFiles();
  if (state.vfsSelectedPath && api.readWorkspaceFile) {
    const content = await api.readWorkspaceFile(state.vfsSelectedPath);
    if (content !== null) {
      state.vfsSelectedContent = content;
    }
  } else if (state.vfsFiles.length > 0 && api.readWorkspaceFile) {
    const preferred =
      state.vfsFiles.find((f) => f.path === "src/math.js") ?? state.vfsFiles[0];
    if (preferred) {
      state.vfsSelectedPath = preferred.path;
      state.vfsSelectedContent = (await api.readWorkspaceFile(preferred.path)) ?? "";
    }
  }
  if (api.readWorkspaceFile) {
    state.vfsHtmlPreview = await api.readWorkspaceFile("index.html");
  }
}

async function triggerVfsZipExport(): Promise<void> {
  if (!api.exportWorkspaceZip) return;
  const { filename, blob } = await api.exportWorkspaceZip();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function startPollingIfBusy(): void {
  if (pollTimer !== null) return;
  pollTimer = window.setInterval(async () => {
    try {
      const s = await api.getState();
      if (s) {
        state.session = s;
        state.workspace = s.workspace;
        await refreshVfsSnapshot();
        render();
        if (!s.busy && pollTimer !== null) {
          window.clearInterval(pollTimer);
          pollTimer = null;
        }
      }
    } catch {
      // Keep waiting silently until reconnect.
    }
  }, 500);
}

function getPrimaryAction(): { label: string; run: () => Promise<void> } {
  const phase = state.session?.phase ?? "Idle";
  if (phase === "IntentAudit") {
    return {
      label: "Approve Plan",
      run: async () => {
        await runApiCall(() => api.approvePlan(true));
        if (state.layoutMode === "single") {
          state.focusedStream = "execution";
        }
        startPollingIfBusy();
      },
    };
  }
  if (phase === "Escalated") {
    return {
      label: "Escalate to L2",
      run: async () => {
        await runApiCall(() => api.escalateToL2(true));
        startPollingIfBusy();
      },
    };
  }
  if (phase === "Halted" && state.session?.can_rollback) {
    return {
      label: "Rollback",
      run: async () => {
        await runApiCall(() => api.rollback());
      },
    };
  }
  return {
    label: "Push Proposal",
    run: async () => {
      const isMock = state.userConfig?.mock_mode ?? false;
      if (!isMock && !state.userConfig?.l2.has_api_key) {
        state.errorBanner = "Configure your OpenAI-compatible API Key in Settings (or enable Offline Mock Mode).";
        state.settingsOpen = true;
        render();
        return;
      }
      state.events = [];
      state.expandedSeqs.clear();
      await runApiCall(() =>
        api.pushProposal(state.proposalDraft, {
          conflictDemo: state.conflictDemo,
          mockMode: isMock,
          async: true,
        })
      );
      startPollingIfBusy();
    },
  };
}

async function runApiCall(fn: () => Promise<{ ok: boolean; error?: string; state?: SessionState }>): Promise<void> {
  state.busy = true;
  state.errorBanner = "";
  render();
  try {
    const reply = await fn();
    if (reply.state) {
      state.session = reply.state;
      state.workspace = reply.state.workspace;
    }
    await refreshVfsSnapshot();
    if (!reply.ok && reply.error) {
      state.errorBanner = reply.error;
    }
  } catch (err) {
    state.errorBanner =
      err instanceof Error
        ? err.message
        : isTrialMode
          ? "Browser trial action failed"
          : "Failed to reach thermal-core on 127.0.0.1";
  } finally {
    state.busy = false;
    render();
  }
}

async function sendIntentChat(generateProposal = false): Promise<void> {
  const msg = state.chatInput.trim();
  if (!msg && !generateProposal) return;

  const isMock = state.userConfig?.mock_mode ?? false;
  if (!isMock && !state.userConfig?.l2.has_api_key) {
    state.errorBanner = "Configure your API key in Settings before chatting (or enable Offline Mock Mode).";
    state.settingsOpen = true;
    render();
    return;
  }

  state.chatBusy = true;
  state.errorBanner = "";
  render();
  try {
    const res = await api.intentChat(msg, { generate_proposal: generateProposal });
    if (res.state) {
      state.session = res.state;
      if (res.proposal_updated && res.state.proposal_md) {
        state.proposalDraft = res.state.proposal_md;
      }
    }
    if (res.ok) {
      state.chatInput = "";
    } else if (res.error) {
      state.errorBanner = res.error;
    }
  } catch (err) {
    state.errorBanner = err instanceof Error ? err.message : "Intent chat request failed";
  } finally {
    state.chatBusy = false;
    render();
  }
}

function buildConfigPayloadFromDraft(): Record<string, unknown> {
  return {
    base_url: state.draft.baseUrl.trim(),
    api_key: state.draft.apiKeyInput.trim(),
    clear_api_key: state.draft.clearApiKey,
    l1_model: state.draft.l1Model.trim(),
    l2_model: state.draft.l2Model.trim(),
    planner_tier: state.draft.plannerTier,
    mock_mode: state.draft.mockMode,
    compat: {
      supports_developer_role: state.draft.supportsDeveloperRole,
      max_tokens_field: state.draft.maxTokensField.trim() || "max_tokens",
      thinking_format: state.draft.thinkingFormat,
    },
  };
}

function getPaletteActions(): PaletteAction[] {
  return [
    {
      id: "open-settings",
      label: "Settings & Workspace Picker (Base URL, API Key, Models)",
      shortcut: ",",
      run: () => {
        state.settingsOpen = true;
        state.testResult = null;
        state.settingsFeedback = "";
      },
    },
    {
      id: "layout-single",
      label: "Layout: Single-Pane Focus",
      shortcut: "1",
      run: () => {
        state.layoutMode = "single";
        state.drawerOpen = false;
      },
    },
    {
      id: "layout-split",
      label: "Layout: Split View (Intent + Execution)",
      shortcut: "2",
      run: () => {
        state.layoutMode = "split";
        state.drawerOpen = false;
      },
    },
    {
      id: "layout-drawer",
      label: "Layout: Focus + Slide-Over Drawer",
      shortcut: "3",
      run: () => {
        state.layoutMode = "drawer";
        state.drawerOpen = true;
      },
    },
    {
      id: "switch-stream",
      label: `Focus ${state.focusedStream === "intent" ? "Execution" : "Intent"} Stream`,
      run: () => {
        state.focusedStream = state.focusedStream === "intent" ? "execution" : "intent";
      },
    },
    {
      id: "toggle-conflict",
      label: `Conflict Interception Demo (Mock): ${state.conflictDemo ? "ON" : "OFF"}`,
      run: () => {
        state.conflictDemo = !state.conflictDemo;
      },
    },
    {
      id: "verify-plan",
      label: "Re-Verify plan.md (PreFilter + Intent Audit)",
      run: async () => {
        await runApiCall(() => api.verifyPlan(state.session?.plan_md));
      },
    },
    {
      id: "reject-plan",
      label: "Reject Plan (Return to Planning)",
      run: async () => {
        await runApiCall(() => api.rejectPlan("Rejected via command palette"));
      },
    },
    {
      id: "rollback",
      label: "Rollback Workspace to Git Baseline",
      run: async () => {
        await runApiCall(() => api.rollback());
      },
    },
    {
      id: "collapse-all",
      label: "Collapse All Execution Details",
      run: () => {
        state.expandedSeqs.clear();
        state.vfsOpen = false;
      },
    },
    ...(isTrialMode
      ? [
          {
            id: "export-zip",
            label: "Export Virtual Workspace (.zip)",
            run: async () => {
              await triggerVfsZipExport();
            },
          },
          {
            id: "reset-vfs",
            label: "Reset Virtual Workspace to Starter Project",
            run: async () => {
              if (!api.resetWorkspace) return;
              state.session = await api.resetWorkspace();
              state.workspace = state.session.workspace;
              state.proposalDraft = state.session.proposal_md;
              state.events = [];
              state.expandedSeqs.clear();
              await refreshVfsSnapshot();
            },
          },
        ]
      : []),
  ];
}

function renderEventList(stream: StreamKind): string {
  const filtered = state.events.filter((ev) => ev.stream === stream);
  if (filtered.length === 0) {
    return `<div class="empty-note">No ${stream} stream events recorded yet.</div>`;
  }
  return filtered
    .map((ev) => {
      const isAlert =
        ev.type === "prefilter_rejected" ||
        ev.type === "intent_audit_rejected" ||
        ev.type === "tool_blocked" ||
        ev.type === "circuit_breaker_halt";
      const isWarn = ev.type === "escalated";
      const isOpen = state.expandedSeqs.has(ev.seq);
      const cls = isAlert ? "event-item alert" : isWarn ? "event-item warn" : "event-item";
      return `
        <details class="${cls}" data-seq="${ev.seq}" ${isOpen ? "open" : ""}>
          <summary class="event-summary">
            <span>#${ev.seq} ${escapeHtml(ev.type)}</span>
            <span class="pill">${escapeHtml(ev.phase)}${ev.tier ? ` · ${escapeHtml(ev.tier)}` : ""}</span>
          </summary>
          <pre class="event-payload">${escapeHtml(JSON.stringify(ev.payload, null, 2))}</pre>
        </details>
      `;
    })
    .join("");
}

function renderIntentSurface(extraClass = ""): string {
  const pf = state.session?.prefilter;
  const audit = state.session?.intent_audit;
  const messages = state.session?.intent_messages ?? [];
  const planMd = state.session?.plan_md ?? "";
  return `
    <section class="surface ${extraClass}" aria-label="Intent Stream">
      <div class="surface-header">
        <span>Intent Stream · Chat, proposal.md &amp; Audit</span>
        <span>${state.userConfig?.mock_mode ? "Mock Mode" : escapeHtml(state.userConfig?.l2.model || "L2")}</span>
      </div>
      <div class="surface-body">
        <div class="card">
          <div class="card-title">
            <span>Intent Chat</span>
            <span class="pill">${messages.length} msgs</span>
          </div>
          <div class="chat-thread">
            ${
              messages.length === 0
                ? `<div class="empty-note">Describe your task to scope invariants &amp; Non-Goals, then synthesize proposal.md.</div>`
                : messages
                    .map(
                      (m) =>
                        `<div class="chat-bubble ${m.role}">${escapeHtml(m.content)}</div>`
                    )
                    .join("")
            }
          </div>
          <div class="chat-composer">
            <textarea
              id="intent-chat-input"
              class="chat-input"
              placeholder="Ask to scope a change or refine proposal.md... (Enter to send, Shift+Enter newline)"
              ${state.chatBusy ? "disabled" : ""}
            >${escapeHtml(state.chatInput)}</textarea>
            <div class="chat-footer">
              <button id="btn-gen-proposal" class="ghost-btn" ${state.chatBusy ? "disabled" : ""}>
                Generate proposal.md
              </button>
              <button id="btn-send-chat" class="ghost-btn" ${state.chatBusy ? "disabled" : ""}>
                ${state.chatBusy ? "Thinking..." : "Send"}
              </button>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-title">
            <span>proposal.md (Intent Authority)</span>
            <span class="pill">Editable</span>
          </div>
          <textarea id="proposal-editor" class="editor">${escapeHtml(state.proposalDraft)}</textarea>
        </div>

        ${
          pf
            ? `<div class="card">
                <div class="card-title">
                  <span>Bidirectional Verification Gate</span>
                  <span class="pill ${pf.passed && audit?.approved ? "ok" : "danger"}">
                    ${pf.passed ? (audit?.approved ? "VERIFIED" : "AUDIT REJECTED") : "PREFILTER REJECTED"}
                  </span>
                </div>
                <div class="telemetry-row">
                  <span>allowlist: ${escapeHtml(pf.allowlist.join(", ") || "none")}</span>
                  <span>acceptance: ${escapeHtml(pf.acceptance_command || "none")}</span>
                </div>
                ${
                  pf.errors.length > 0
                    ? `<pre class="event-payload">${escapeHtml(pf.errors.join("\n"))}</pre>`
                    : ""
                }
                ${
                  planMd
                    ? `<details class="event-item" style="margin-top:8px">
                        <summary class="event-summary"><span>plan.md (generated)</span><span class="pill">${planMd.length} B</span></summary>
                        <pre class="event-payload">${escapeHtml(planMd)}</pre>
                      </details>`
                    : ""
                }
              </div>`
            : ""
        }

        ${renderEventList("intent")}
      </div>
    </section>
  `;
}

function renderExecutionSurface(extraClass = ""): string {
  const tel = state.session?.telemetry;
  const esc = state.session?.escalation;
  const diff = state.session?.diff_preview ?? "";
  return `
    <section class="surface ${extraClass}" aria-label="Execution Stream">
      <div class="surface-header">
        <span>Execution Stream · JSONL Trace</span>
        <span>${escapeHtml(state.session?.run_id || "idle")}</span>
      </div>
      <div class="surface-body">
        ${
          tel
            ? `<div class="card">
                <div class="card-title">
                  <span>Derived JSONL Telemetry</span>
                  <span class="pill ${tel.exit_code === 0 ? "ok" : ""}">exit=${tel.exit_code}</span>
                </div>
                <div class="telemetry-row">
                  <span>tier=${escapeHtml(tel.tier)}</span>
                  <span>events=${tel.event_count}</span>
                  <span>iters=${tel.iterations}</span>
                  <span>rejections=${tel.rejections}</span>
                  <span>escalations=${tel.escalations}</span>
                  <span>tokens=${tel.tokens_in}/${tel.tokens_out}</span>
                </div>
              </div>`
            : ""
        }

        ${
          esc
            ? `<div class="card" style="border-color: rgba(245, 185, 66, 0.55)">
                <div class="card-title">
                  <span>L1 Escalation Report</span>
                  <span class="pill warn">Escalated</span>
                </div>
                <pre class="event-payload">${escapeHtml(JSON.stringify(esc, null, 2))}</pre>
              </div>`
            : ""
        }

        ${
          diff
            ? `<details class="event-item">
                <summary class="event-summary"><span>${isTrialMode ? "VFS Diff Preview" : "Git Diff Preview"}</span><span class="pill">${diff.length} B</span></summary>
                <pre class="event-payload">${escapeHtml(diff)}</pre>
              </details>`
            : ""
        }

        ${
          isTrialMode
            ? `<details id="vfs-explorer" class="event-item" ${state.vfsOpen ? "open" : ""}>
                <summary class="event-summary">
                  <span>Workspace Files (In-Browser VFS)</span>
                  <span class="pill">${state.vfsFiles.length} files</span>
                </summary>
                <div class="vfs-panel">
                  <div class="vfs-toolbar">
                    <div class="vfs-file-pills">
                      ${state.vfsFiles
                        .map(
                          (f) =>
                            `<button class="pill clickable ${f.path === state.vfsSelectedPath ? "ok" : ""}" data-vfs-file="${escapeHtml(f.path)}">${escapeHtml(f.path)}${f.modified ? " *" : ""}</button>`
                        )
                        .join("")}
                    </div>
                    <div class="inline-row">
                      <button id="btn-vfs-reset" class="ghost-btn">Reset</button>
                      <button id="btn-vfs-export" class="ghost-btn">Export .zip</button>
                    </div>
                  </div>
                  ${
                    state.vfsSelectedPath
                      ? `<textarea id="vfs-file-editor" class="editor vfs-editor" spellcheck="false">${escapeHtml(state.vfsSelectedContent)}</textarea>
                         <div class="vfs-hint">
                           <span>${escapeHtml(state.vfsSelectedPath)} · Web Worker JS sandbox (node/npm test/check) · Full native shell &amp; Git available in <a href="${DESKTOP_DOWNLOAD_URL}" target="_blank" rel="noopener noreferrer">Desktop binary</a>.</span>
                           <button id="btn-vfs-save-file" class="ghost-btn">Save File</button>
                         </div>`
                      : ""
                  }
                </div>
              </details>`
            : ""
        }

        ${
          isTrialMode && state.vfsHtmlPreview
            ? `<details class="event-item">
                <summary class="event-summary"><span>Live HTML Preview (Sandboxed iframe)</span><span class="pill">index.html</span></summary>
                <iframe class="vfs-iframe" sandbox="allow-scripts" srcdoc="${escapeHtml(state.vfsHtmlPreview)}"></iframe>
              </details>`
            : ""
        }

        ${renderEventList("execution")}
      </div>
    </section>
  `;
}

function renderSettingsModal(): string {
  if (!state.settingsOpen) return "";
  const cfg = state.userConfig;
  const ws = state.workspace;
  const keyBadge = cfg?.l2.has_api_key
    ? `Saved (${cfg.l2.api_key_source}): ${cfg.l2.api_key_masked}`
    : "No API key configured";

  return `
    <div id="settings-backdrop" class="modal-backdrop">
      <div class="settings-modal" role="dialog" aria-label="Settings and Workspace">
        <div class="settings-header">
          <span class="settings-title">Thermal Settings &amp; Workspace</span>
          <button id="btn-close-settings" class="ghost-btn">Esc</button>
        </div>

        <div class="field-grid">
          <div class="field full">
            <label>Target Workspace Folder</label>
            <div class="inline-row">
              <input id="set-workspace" type="text" value="${escapeHtml(state.draft.workspaceInput)}" placeholder="C:/path/to/your/repo" />
              <button id="btn-browse-ws" class="ghost-btn">Browse…</button>
              <button id="btn-apply-ws" class="ghost-btn">Use</button>
            </div>
            <div class="status-note ${ws?.exists ? (ws.is_git_repo ? "ok" : "") : "danger"}">
              ${
                isTrialMode
                  ? `In-Browser VFS (${escapeHtml(ws?.path || "vfs://starter-calc")}) · ${ws?.is_clean ? "clean snapshot" : "modified"} · Use Browse… on Chromium to load a local folder, or install Desktop for native shell &amp; Git.`
                  : ws
                    ? ws.exists
                      ? ws.is_git_repo
                        ? `Git repo (${escapeHtml(ws.branch || "HEAD")}) · ${ws.is_clean ? "clean" : "modified"}`
                        : "Directory exists (not a Git repo; rollback disabled)"
                      : "Directory does not exist"
                    : "Select a local project directory"
              }
            </div>
            ${
              cfg && cfg.recent_workspaces.length > 0
                ? `<div class="recent-list">
                    ${cfg.recent_workspaces
                      .map(
                        (rw) =>
                          `<button class="pill clickable" data-recent-ws="${escapeHtml(rw)}">${escapeHtml(shortWorkspaceName(rw))}</button>`
                      )
                      .join("")}
                  </div>`
                : ""
            }
          </div>

          <div class="field full">
            <label>OpenAI-Compatible Base URL</label>
            <input id="set-base-url" type="text" value="${escapeHtml(state.draft.baseUrl)}" placeholder="https://api.openai.com/v1" />
          </div>

          <div class="field full">
            <label>API Key (${escapeHtml(keyBadge)} — leave blank to keep existing)</label>
            <div class="inline-row">
              <input id="set-api-key" type="password" value="${escapeHtml(state.draft.apiKeyInput)}" placeholder="sk-..." autocomplete="off" />
              <label style="display:flex;align-items:center;gap:5px;white-space:nowrap">
                <input id="set-clear-key" type="checkbox" ${state.draft.clearApiKey ? "checked" : ""} /> Clear
              </label>
            </div>
          </div>

          <div class="field">
            <label>L1 Model (Fast Execution)</label>
            <input id="set-l1-model" type="text" value="${escapeHtml(state.draft.l1Model)}" />
          </div>

          <div class="field">
            <label>L2 Model (Planner / Escalation)</label>
            <input id="set-l2-model" type="text" value="${escapeHtml(state.draft.l2Model)}" />
          </div>

          <div class="field">
            <label>Planner Tier</label>
            <select id="set-planner-tier">
              <option value="L2" ${state.draft.plannerTier === "L2" ? "selected" : ""}>L2 (Recommended)</option>
              <option value="L1" ${state.draft.plannerTier === "L1" ? "selected" : ""}>L1 (Benchmarking)</option>
            </select>
          </div>

          <div class="field">
            <label>Thinking Format</label>
            <select id="set-thinking-fmt">
              <option value="none" ${state.draft.thinkingFormat === "none" ? "selected" : ""}>none</option>
              <option value="reasoning_content" ${state.draft.thinkingFormat === "reasoning_content" ? "selected" : ""}>reasoning_content</option>
              <option value="think_tags" ${state.draft.thinkingFormat === "think_tags" ? "selected" : ""}>think_tags</option>
            </select>
          </div>

          <div class="field">
            <label>Max Tokens Field</label>
            <input id="set-max-tokens-field" type="text" value="${escapeHtml(state.draft.maxTokensField)}" />
          </div>

          <div class="field" style="justify-content:center">
            <label style="display:flex;align-items:center;gap:6px;margin-top:14px">
              <input id="set-dev-role" type="checkbox" ${state.draft.supportsDeveloperRole ? "checked" : ""} />
              supports_developer_role
            </label>
            <label style="display:flex;align-items:center;gap:6px;margin-top:4px">
              <input id="set-mock-mode" type="checkbox" ${state.draft.mockMode ? "checked" : ""} />
              ${isTrialMode ? "Offline Demo Mode (no API key needed)" : "Offline Mock Mode (no API calls)"}
            </label>
          </div>
        </div>

        ${
          state.testResult
            ? `<div class="status-note ${state.testResult.ok ? "ok" : "danger"}">
                ${
                  state.testResult.ok
                    ? `Connected · HTTP ${state.testResult.http_status} · ${state.testResult.latency_ms}ms · model=${escapeHtml(state.testResult.model)}`
                    : `Connection failed · HTTP ${state.testResult.http_status} · ${escapeHtml(state.testResult.error || "Unknown error")}`
                }
              </div>`
            : ""
        }
        ${state.settingsFeedback ? `<div class="status-note ok">${escapeHtml(state.settingsFeedback)}</div>` : ""}

        <div class="settings-footer">
          <span class="status-note">${escapeHtml(cfg?.config_path || "")}</span>
          <div class="inline-row">
            <button id="btn-test-conn" class="ghost-btn" ${state.settingsBusy ? "disabled" : ""}>
              ${state.settingsBusy ? "Testing..." : "Test Connection"}
            </button>
            <button id="btn-save-settings" class="primary-btn" ${state.settingsBusy ? "disabled" : ""}>
              Save Settings
            </button>
          </div>
        </div>
      </div>
    </div>
  `;
}

function renderPalette(): string {
  if (!state.paletteOpen) return "";
  const q = state.paletteQuery.trim().toLowerCase();
  const actions = getPaletteActions().filter(
    (a) => q.length === 0 || a.label.toLowerCase().includes(q)
  );
  return `
    <div id="palette-backdrop" class="modal-backdrop">
      <div class="palette" role="dialog" aria-label="Command Palette">
        <input
          id="palette-input"
          class="palette-input"
          type="text"
          placeholder="Type a command (settings, layout, verify, reject, rollback)..."
          value="${escapeHtml(state.paletteQuery)}"
        />
        <div class="palette-list">
          ${actions
            .map(
              (a) => `
              <button class="palette-item" data-action-id="${a.id}">
                <span>${escapeHtml(a.label)}</span>
                ${a.shortcut ? `<span class="palette-shortcut">${escapeHtml(a.shortcut)}</span>` : ""}
              </button>
            `
            )
            .join("")}
        </div>
      </div>
    </div>
  `;
}

function render(): void {
  const root = document.getElementById("app");
  if (!root) return;

  const phase = state.session?.phase ?? "Idle";
  const phaseClass =
    phase === "Completed"
      ? "ok"
      : phase === "Escalated"
        ? "warn"
        : phase === "Halted"
          ? "danger"
          : "";

  const isRunning = state.busy || (state.session?.busy ?? false);
  const primary = getPrimaryAction();

  const wsLabel = shortWorkspaceName(state.workspace?.path || state.userConfig?.workspace_path || "");
  const modelLabel = state.userConfig?.mock_mode
    ? isTrialMode
      ? "demo"
      : "mock"
    : state.userConfig?.l2.has_api_key
      ? state.userConfig.l2.model
      : "configure API";

  let workspaceHtml = "";
  if (state.layoutMode === "split") {
    workspaceHtml = `${renderIntentSurface()}${renderExecutionSurface()}`;
  } else if (state.layoutMode === "drawer") {
    const mainIsIntent = state.focusedStream === "intent";
    const mainHtml = mainIsIntent
      ? renderIntentSurface("surface-main")
      : renderExecutionSurface("surface-main");
    const drawerHtml = state.drawerOpen
      ? mainIsIntent
        ? renderExecutionSurface("surface-drawer")
        : renderIntentSurface("surface-drawer")
      : "";
    workspaceHtml = `${mainHtml}${drawerHtml}`;
  } else {
    workspaceHtml =
      state.focusedStream === "intent" ? renderIntentSurface() : renderExecutionSurface();
  }

  root.innerHTML = `
    <header class="topbar">
      <div class="brand-group">
        <span class="brand">Thermal</span>
        ${isTrialMode ? `<span class="pill trial-pill">Web Trial (In-Browser VFS)</span>` : ""}
        <span class="pill ${phaseClass}">${escapeHtml(phase)}</span>
        <span class="pill ${state.connected ? "ok" : ""}">${isTrialMode ? "VFS" : state.connected ? "SSE" : "Offline"}</span>
        <button id="context-pill" class="pill clickable ${!state.userConfig?.mock_mode && !state.userConfig?.l2.has_api_key ? "warn" : ""}" title="Open Settings & Workspace">
          ${escapeHtml(wsLabel)} · ${escapeHtml(modelLabel)}
        </button>
      </div>
      <div class="topbar-right">
        ${
          isTrialMode
            ? `<a class="ghost-btn desktop-link" href="${DESKTOP_DOWNLOAD_URL}" target="_blank" rel="noopener noreferrer">Download Desktop</a>`
            : ""
        }
        <button id="palette-trigger" class="kbd-hint" title="Command Palette">⌘K</button>
        <button id="primary-action" class="primary-btn" ${isRunning ? "disabled" : ""}>
          ${escapeHtml(isRunning ? "Running..." : primary.label)}
        </button>
      </div>
    </header>
    ${state.errorBanner ? `<div class="banner-error">${escapeHtml(state.errorBanner)}</div>` : ""}
    ${state.session?.busy && state.session.status_message ? `<div class="banner-info">${escapeHtml(state.session.status_message)}</div>` : ""}
    <main class="workspace layout-${state.layoutMode}">
      ${workspaceHtml}
    </main>
    ${renderPalette()}
    ${renderSettingsModal()}
  `;

  bindDomEvents(primary.run);
}

function bindDomEvents(runPrimary: () => Promise<void>): void {
  const editor = document.getElementById("proposal-editor") as HTMLTextAreaElement | null;
  if (editor) {
    editor.addEventListener("input", () => {
      state.proposalDraft = editor.value;
    });
  }

  const chatInput = document.getElementById("intent-chat-input") as HTMLTextAreaElement | null;
  if (chatInput) {
    chatInput.addEventListener("input", () => {
      state.chatInput = chatInput.value;
    });
    chatInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        void sendIntentChat(false);
      }
    });
  }

  document.getElementById("btn-send-chat")?.addEventListener("click", () => {
    void sendIntentChat(false);
  });

  document.getElementById("btn-gen-proposal")?.addEventListener("click", () => {
    void sendIntentChat(true);
  });

  document.getElementById("primary-action")?.addEventListener("click", () => {
    void runPrimary();
  });

  document.getElementById("context-pill")?.addEventListener("click", () => {
    state.settingsOpen = true;
    state.testResult = null;
    state.settingsFeedback = "";
    render();
  });

  document.getElementById("palette-trigger")?.addEventListener("click", () => {
    state.paletteOpen = true;
    state.paletteQuery = "";
    render();
    (document.getElementById("palette-input") as HTMLInputElement | null)?.focus();
  });

  document.querySelectorAll<HTMLDetailsElement>("details[data-seq]").forEach((el) => {
    el.addEventListener("toggle", () => {
      const seq = Number(el.dataset.seq);
      if (el.open) state.expandedSeqs.add(seq);
      else state.expandedSeqs.delete(seq);
    });
  });

  // In-Browser VFS explorer bindings (trial mode only)
  const vfsExplorer = document.getElementById("vfs-explorer") as HTMLDetailsElement | null;
  vfsExplorer?.addEventListener("toggle", () => {
    state.vfsOpen = vfsExplorer.open;
  });

  document.querySelectorAll<HTMLButtonElement>("[data-vfs-file]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = btn.dataset.vfsFile;
      if (!target || !api.readWorkspaceFile) return;
      state.vfsSelectedPath = target;
      state.vfsSelectedContent = (await api.readWorkspaceFile(target)) ?? "";
      state.vfsOpen = true;
      render();
    });
  });

  const vfsEditor = document.getElementById("vfs-file-editor") as HTMLTextAreaElement | null;
  vfsEditor?.addEventListener("input", () => {
    state.vfsSelectedContent = vfsEditor.value;
  });

  document.getElementById("btn-vfs-save-file")?.addEventListener("click", async () => {
    if (!state.vfsSelectedPath || !api.writeWorkspaceFile) return;
    await api.writeWorkspaceFile(state.vfsSelectedPath, state.vfsSelectedContent);
    if (state.vfsSelectedPath === "proposal.md") {
      state.proposalDraft = state.vfsSelectedContent;
    }
    await refreshVfsSnapshot();
    const s = await api.getState();
    if (s) state.session = s;
    render();
  });

  document.getElementById("btn-vfs-export")?.addEventListener("click", () => {
    void triggerVfsZipExport();
  });

  document.getElementById("btn-vfs-reset")?.addEventListener("click", async () => {
    if (!api.resetWorkspace) return;
    state.session = await api.resetWorkspace();
    state.workspace = state.session.workspace;
    state.proposalDraft = state.session.proposal_md;
    state.events = [];
    state.expandedSeqs.clear();
    await refreshVfsSnapshot();
    render();
  });

  // Palette bindings
  const pBackdrop = document.getElementById("palette-backdrop");
  pBackdrop?.addEventListener("click", (ev) => {
    if (ev.target === pBackdrop) {
      state.paletteOpen = false;
      render();
    }
  });

  const paletteInput = document.getElementById("palette-input") as HTMLInputElement | null;
  if (paletteInput) {
    paletteInput.focus();
    paletteInput.setSelectionRange(paletteInput.value.length, paletteInput.value.length);
    paletteInput.addEventListener("input", () => {
      state.paletteQuery = paletteInput.value;
      render();
    });
  }

  document.querySelectorAll<HTMLButtonElement>("[data-action-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.actionId;
      const action = getPaletteActions().find((a) => a.id === id);
      state.paletteOpen = false;
      state.paletteQuery = "";
      if (action) {
        void Promise.resolve(action.run()).then(() => render());
      } else {
        render();
      }
    });
  });

  // Settings modal bindings
  const sBackdrop = document.getElementById("settings-backdrop");
  sBackdrop?.addEventListener("click", (ev) => {
    if (ev.target === sBackdrop) {
      state.settingsOpen = false;
      render();
    }
  });
  document.getElementById("btn-close-settings")?.addEventListener("click", () => {
    state.settingsOpen = false;
    render();
  });

  const bindInput = (id: string, onChange: (val: string) => void): void => {
    const el = document.getElementById(id) as HTMLInputElement | HTMLSelectElement | null;
    el?.addEventListener("input", () => onChange(el.value));
    el?.addEventListener("change", () => onChange(el.value));
  };
  const bindCheck = (id: string, onChange: (val: boolean) => void): void => {
    const el = document.getElementById(id) as HTMLInputElement | null;
    el?.addEventListener("change", () => onChange(el.checked));
  };

  bindInput("set-workspace", (v) => (state.draft.workspaceInput = v));
  bindInput("set-base-url", (v) => (state.draft.baseUrl = v));
  bindInput("set-api-key", (v) => (state.draft.apiKeyInput = v));
  bindInput("set-l1-model", (v) => (state.draft.l1Model = v));
  bindInput("set-l2-model", (v) => (state.draft.l2Model = v));
  bindInput("set-planner-tier", (v) => (state.draft.plannerTier = v === "L1" ? "L1" : "L2"));
  bindInput("set-thinking-fmt", (v) => (state.draft.thinkingFormat = v));
  bindInput("set-max-tokens-field", (v) => (state.draft.maxTokensField = v));
  bindCheck("set-clear-key", (v) => (state.draft.clearApiKey = v));
  bindCheck("set-dev-role", (v) => (state.draft.supportsDeveloperRole = v));
  bindCheck("set-mock-mode", (v) => (state.draft.mockMode = v));

  document.querySelectorAll<HTMLButtonElement>("[data-recent-ws]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = btn.dataset.recentWs;
      if (!target) return;
      const res = await api.setWorkspace(target);
      if (res.workspace) {
        state.workspace = res.workspace;
        state.draft.workspaceInput = res.workspace.path;
      }
      if (res.recent_workspaces && state.userConfig) {
        state.userConfig.recent_workspaces = res.recent_workspaces;
      }
      render();
    });
  });

  document.getElementById("btn-browse-ws")?.addEventListener("click", async () => {
    state.settingsBusy = true;
    render();
    try {
      const res = await api.browseWorkspace(state.draft.workspaceInput);
      if (res.ok && res.workspace && !res.cancelled) {
        state.workspace = res.workspace;
        state.draft.workspaceInput = res.workspace.path;
        if (res.recent_workspaces && state.userConfig) {
          state.userConfig.recent_workspaces = res.recent_workspaces;
        }
        await refreshVfsSnapshot();
        const s = await api.getState();
        if (s) {
          state.session = s;
          if (s.proposal_md) state.proposalDraft = s.proposal_md;
        }
        state.settingsFeedback = `Workspace selected: ${res.workspace.path}`;
      } else if (res.error) {
        state.errorBanner = res.error;
      }
    } finally {
      state.settingsBusy = false;
      render();
    }
  });

  document.getElementById("btn-apply-ws")?.addEventListener("click", async () => {
    const res = await api.setWorkspace(state.draft.workspaceInput.trim());
    if (res.ok && res.workspace) {
      state.workspace = res.workspace;
      state.draft.workspaceInput = res.workspace.path;
      if (res.recent_workspaces && state.userConfig) {
        state.userConfig.recent_workspaces = res.recent_workspaces;
      }
      state.settingsFeedback = `Workspace updated: ${res.workspace.path}`;
      state.errorBanner = "";
    } else if (res.error) {
      state.errorBanner = res.error;
    }
    render();
  });

  document.getElementById("btn-test-conn")?.addEventListener("click", async () => {
    state.settingsBusy = true;
    state.testResult = null;
    render();
    try {
      state.testResult = await api.testConnection({
        ...buildConfigPayloadFromDraft(),
        tier: "l2",
      });
    } catch (err) {
      state.testResult = {
        ok: false,
        http_status: 0,
        latency_ms: 0,
        model: state.draft.l2Model,
        base_url: state.draft.baseUrl,
        error: err instanceof Error ? err.message : "Test request failed",
      };
    } finally {
      state.settingsBusy = false;
      render();
    }
  });

  document.getElementById("btn-save-settings")?.addEventListener("click", async () => {
    state.settingsBusy = true;
    state.settingsFeedback = "";
    render();
    try {
      const res = await api.saveConfig(buildConfigPayloadFromDraft());
      if (res.ok && res.config) {
        syncDraftFromConfig(res.config, res.workspace);
        state.settingsFeedback = isTrialMode
          ? "Settings saved to sessionStorage (browser-only)."
          : "Settings saved to OS user config.";
        state.errorBanner = "";
      } else if (res.error) {
        state.errorBanner = res.error;
      }
    } finally {
      state.settingsBusy = false;
      render();
    }
  });
}

window.addEventListener("keydown", (ev) => {
  if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "k") {
    ev.preventDefault();
    state.paletteOpen = !state.paletteOpen;
    state.paletteQuery = "";
    render();
    return;
  }
  if (ev.key === "Escape") {
    if (state.paletteOpen || state.settingsOpen) {
      state.paletteOpen = false;
      state.settingsOpen = false;
      render();
    }
    return;
  }
  const tag = (ev.target as HTMLElement | null)?.tagName;
  if (tag === "TEXTAREA" || tag === "INPUT" || tag === "SELECT") return;

  if (ev.key === ",") {
    state.settingsOpen = !state.settingsOpen;
    render();
  } else if (ev.key === "1") {
    state.layoutMode = "single";
    state.drawerOpen = false;
    render();
  } else if (ev.key === "2") {
    state.layoutMode = "split";
    state.drawerOpen = false;
    render();
  } else if (ev.key === "3") {
    state.layoutMode = "drawer";
    state.drawerOpen = true;
    render();
  }
});

async function bootstrap(): Promise<void> {
  render();
  try {
    const [cfgReply, initial] = await Promise.all([api.getConfig(), api.getState()]);
    if (cfgReply.ok && cfgReply.config) {
      syncDraftFromConfig(cfgReply.config, cfgReply.workspace);
    }
    if (initial) {
      state.session = initial;
      state.workspace = initial.workspace;
      if (initial.proposal_md) {
        state.proposalDraft = initial.proposal_md;
      }
      if (initial.busy) {
        startPollingIfBusy();
      }
    }
    await refreshVfsSnapshot();
  } catch {
    // Bridge may still be starting; SSE reconnects automatically.
  }

  api.connectEvents(
    (ev) => {
      if (!state.events.some((existing) => existing.seq === ev.seq && existing.run_id === ev.run_id)) {
        state.events.push(ev);
        if (AUTO_EXPAND_EVENTS.has(ev.type)) {
          state.expandedSeqs.add(ev.seq);
        }
        render();
      }
      // Refresh full state snapshot on milestone phase events
      if (
        ev.type === "prefilter_passed" ||
        ev.type === "prefilter_rejected" ||
        ev.type === "intent_audit_approved" ||
        ev.type === "intent_audit_rejected" ||
        ev.type === "escalated" ||
        ev.type === "run_finished" ||
        ev.type === "circuit_breaker_halt" ||
        ev.type === "git_rollback"
      ) {
        void api.getState().then(async (s) => {
          if (s) {
            state.session = s;
            await refreshVfsSnapshot();
            render();
          }
        });
      }
    },
    (connected) => {
      state.connected = connected;
      render();
    }
  );
  render();
}

void bootstrap();
