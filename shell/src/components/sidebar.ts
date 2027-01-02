import { CLOSE_ICON_SVG } from "../icons";
import { escapeHtml } from "../markdown";
import type { MaskedUserConfig, SessionSummary, WorkspaceInfo } from "../types";

function repoBaseName(path: string): string {
  if (!path) return "No Workspace";
  const cleaned = path.replace(/[\\/]+$/, "");
  const parts = cleaned.split(/[\\/]/);
  return parts[parts.length - 1] || cleaned;
}

export function renderSidebar(params: {
  collapsed: boolean;
  workspace: WorkspaceInfo | null;
  config: MaskedUserConfig | null;
  sessions: SessionSummary[];
  activeSessionId: string;
  authorizedSecretCount?: number;
  totalSecretCount?: number;
}): string {
  const {
    collapsed,
    workspace,
    config,
    sessions,
    activeSessionId,
    authorizedSecretCount = 0,
    totalSecretCount = 0,
  } = params;
  const wsPath = workspace?.path || config?.workspace_path || "";
  const wsName = repoBaseName(wsPath);
  const recents = Array.from(new Set([wsPath, ...(config?.recent_workspaces ?? [])].filter(Boolean)));

  const recentOptions = recents
    .map(
      (p) =>
        `<option value="${escapeHtml(p)}" ${p === wsPath ? "selected" : ""}>${escapeHtml(repoBaseName(p))}</option>`
    )
    .join("");

  const sessionItems = sessions.length
    ? sessions
        .map((s) => {
          const active = s.id === activeSessionId;
          const phaseClass =
            s.phase === "Completed"
              ? "success"
              : s.phase === "Escalated"
                ? "warn"
                : s.phase === "Halted"
                  ? "error"
                  : s.phase === "ExecutingL1" || s.phase === "ExecutingL2" || s.phase === "Planning"
                    ? "running"
                    : "";
          return `
            <div class="session-item ${active ? "active" : ""}" data-load-session="${escapeHtml(s.id)}">
              <div class="session-meta">
                <div class="session-title">${escapeHtml(s.title || s.id)}</div>
                <div class="session-sub">
                  <span class="phase-dot ${phaseClass}"></span>
                  <span>${escapeHtml(s.phase || "Idle")}</span>
                </div>
              </div>
              <div class="session-actions">
                <button type="button" class="session-act-btn" data-rename-session="${escapeHtml(s.id)}" title="Rename">✎</button>
                <button type="button" class="session-act-btn danger" data-delete-session="${escapeHtml(s.id)}" title="Delete">${CLOSE_ICON_SVG}</button>
              </div>
            </div>
          `;
        })
        .join("")
    : `<div style="padding:14px 10px;color:var(--text-muted);font-size:12px">No saved sessions yet. Start chatting to create one.</div>`;

  return `
    <aside class="sidebar ${collapsed ? "collapsed" : ""}" id="left-sidebar">
      <div class="sidebar-top">
        <div class="brand">
          <div class="brand-mark">T</div>
          <span>Thermal</span>
          <span class="brand-ver">0.3</span>
        </div>
        <button type="button" class="icon-btn" id="btn-collapse-sidebar" title="Collapse Sidebar (Ctrl+B)">◧</button>
      </div>

      <div class="ws-section">
        <div class="ws-card">
          <div class="ws-card-row">
            <span class="ws-name" title="${escapeHtml(wsPath)}">${escapeHtml(wsName)}</span>
            ${
              workspace?.is_git_repo
                ? `<span class="ws-branch"><span class="ws-dot ${workspace.is_clean ? "" : "dirty"}"></span>${escapeHtml(workspace.branch || "git")}</span>`
                : `<span class="ws-branch">local</span>`
            }
          </div>
          <div class="ws-path-sub" title="${escapeHtml(wsPath)}">${escapeHtml(wsPath || "Select a project folder")}</div>
          <div class="ws-actions">
            <select class="ws-select" id="sidebar-ws-select" title="Switch Workspace">
              ${recentOptions || `<option value="">Select workspace…</option>`}
            </select>
            <button type="button" class="pill-btn" id="btn-sidebar-browse" style="padding:3px 8px;font-size:11.5px" title="Browse local folder">Open</button>
          </div>
        </div>
      </div>

      <div class="sessions-header">
        <span class="section-label">Sessions</span>
        <button type="button" class="new-session-btn" id="btn-new-session">+ New</button>
      </div>

      <div class="sessions-list">${sessionItems}</div>

      <div class="sidebar-bottom">
        <button type="button" class="sidebar-footer-btn" id="btn-open-templates" title="Intent & Guarantee Templates">
          <span class="sidebar-footer-ico">📋</span>
          <span>Templates</span>
        </button>
        <button type="button" class="sidebar-footer-btn" id="btn-open-keys" title="Keys & Secret Vault">
          <span class="sidebar-footer-ico">🔑</span>
          <span>Keys</span>
          ${
            totalSecretCount > 0
              ? `<span class="keys-count-badge" title="${authorizedSecretCount} enabled for session">${authorizedSecretCount}/${totalSecretCount}</span>`
              : ""
          }
        </button>
        <button type="button" class="sidebar-footer-btn" id="btn-open-settings" title="Settings">
          <span class="sidebar-footer-ico">⚙</span>
          <span>Settings</span>
        </button>
        <button type="button" class="sidebar-footer-btn" id="btn-open-palette" title="Command Palette (Ctrl+K)">
          <span class="sidebar-footer-ico">⌘</span>
          <span>Palette</span>
        </button>
      </div>
    </aside>
  `;
}
