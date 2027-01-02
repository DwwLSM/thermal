import { renderUnifiedDiff } from "../diff_view";
import { CLOSE_ICON_SVG } from "../icons";
import { escapeHtml, guessLanguageFromPath, highlightCode, renderMarkdown } from "../markdown";
import { renderDeliveryReportCard } from "./stage";
import type {
  EventRecord,
  InspectorTab,
  PhpPreviewStatus,
  SessionState,
  WorkspaceGitReply,
  WorkspaceTreeEntry,
} from "../types";

export interface InspectorState {
  open: boolean;
  tab: InspectorTab;
  treeByPath: Record<string, WorkspaceTreeEntry[]>;
  expandedDirs: Set<string>;
  selectedFile: string | null;
  selectedFileContent: string;
  selectedFileBinary: boolean;
  selectedFileTruncated: boolean;
  showGitDiff: boolean;
  gitInfo: WorkspaceGitReply | null;
  activeDoc: "proposal" | "plan" | "report";
  editingDoc: boolean;
  docDraft: string;
}

function renderTreeNodes(
  treeByPath: Record<string, WorkspaceTreeEntry[]>,
  expandedDirs: Set<string>,
  selectedFile: string | null,
  dirPath: string,
  depth: number
): string {
  const entries = treeByPath[dirPath] ?? [];
  if (entries.length === 0 && depth === 0) {
    return `<div style="padding:12px;color:var(--text-muted);font-size:12px">No files found in workspace.</div>`;
  }
  const rows: string[] = [];
  for (const e of entries) {
    const pad = 8 + depth * 14;
    if (e.type === "dir") {
      const open = expandedDirs.has(e.path);
      rows.push(
        `<div class="tree-row" style="padding-left:${pad}px" data-toggle-dir="${escapeHtml(e.path)}">` +
          `<span class="tree-name"><span>${open ? "▾" : "▸"}</span><span>${escapeHtml(e.name)}/</span></span>` +
          `${e.modified ? `<span class="tree-mod-dot" title="Modified"></span>` : ""}` +
        `</div>`
      );
      if (open) {
        rows.push(renderTreeNodes(treeByPath, expandedDirs, selectedFile, e.path, depth + 1));
      }
    } else {
      const isSelected = selectedFile === e.path;
      rows.push(
        `<div class="tree-row ${isSelected ? "active" : ""}" style="padding-left:${pad + 12}px" data-open-file="${escapeHtml(e.path)}">` +
          `<span class="tree-name">${escapeHtml(e.name)}</span>` +
          `${e.modified ? `<span class="tree-mod-dot" title="Modified"></span>` : ""}` +
        `</div>`
      );
    }
  }
  return rows.join("");
}

export function renderInspectorDrawer(params: {
  insp: InspectorState;
  state: SessionState | null;
  events: EventRecord[];
  isTrial: boolean;
  phpRuntimeEnabled?: boolean;
  phpPreviewStatus?: PhpPreviewStatus | null;
}): string {
  const { insp, state, events, isTrial, phpRuntimeEnabled = false, phpPreviewStatus } = params;
  const showPhpPreview = isTrial && phpRuntimeEnabled;
  const activeTab: InspectorTab =
    insp.tab === "preview" && !showPhpPreview ? "files" : insp.tab;
  const cls = insp.open ? "inspector" : "inspector collapsed";

  let bodyHtml = "";
  if (activeTab === "files") {
    const treeHtml = renderTreeNodes(insp.treeByPath, insp.expandedDirs, insp.selectedFile, "", 0);
    const diffText = insp.gitInfo?.diff || state?.diff_preview || "";
    const statusCount = insp.gitInfo?.status_lines?.length ?? 0;

    let viewerHead = insp.showGitDiff
      ? `Git Diff (${statusCount} changed)`
      : insp.selectedFile
        ? insp.selectedFile
        : "Select a file";

    let viewerBody = "";
    if (insp.showGitDiff) {
      viewerBody = renderUnifiedDiff(diffText);
    } else if (!insp.selectedFile) {
      viewerBody = `<div style="color:var(--text-muted);padding:12px">Click any file in the tree to inspect its contents, or switch to Git Diff.</div>`;
    } else if (insp.selectedFileBinary) {
      viewerBody = `<div style="color:var(--text-muted);padding:12px">Binary file preview omitted.</div>`;
    } else {
      const lang = guessLanguageFromPath(insp.selectedFile);
      const shouldWrap = /\.(md|markdown|txt)$/i.test(insp.selectedFile);
      viewerBody = `<pre class="${shouldWrap ? "file-pre-wrap" : ""}" style="margin:0">${highlightCode(insp.selectedFileContent, lang)}</pre>${
        insp.selectedFileTruncated
          ? `<div style="color:var(--amber);margin-top:8px">Preview truncated at 512 KB.</div>`
          : ""
      }`;
    }

    bodyHtml = `
      <div class="files-toolbar">
        <div style="display:flex;gap:6px">
          <button type="button" class="pill-btn ${!insp.showGitDiff ? "active" : ""}" id="btn-files-mode">Files</button>
          <button type="button" class="pill-btn ${insp.showGitDiff ? "active" : ""}" id="btn-gitdiff-mode">
            Git Diff${statusCount > 0 ? ` (${statusCount})` : ""}
          </button>
        </div>
        <div style="display:flex;gap:4px">
          ${isTrial ? `<button type="button" class="pill-btn" id="btn-export-zip" title="Export VFS ZIP">ZIP</button>` : ""}
          <button type="button" class="icon-btn" id="btn-refresh-tree" title="Refresh files">↻</button>
        </div>
      </div>
      <div class="file-tree">${treeHtml}</div>
      <div class="file-viewer">
        <div class="file-viewer-head">
          <span>${escapeHtml(viewerHead)}</span>
          ${
            !insp.showGitDiff && insp.selectedFile
              ? `<button type="button" class="md-copy-btn" data-mention-file="${escapeHtml(insp.selectedFile)}">@ Mention</button>`
              : ""
          }
        </div>
        <div class="file-viewer-body">${viewerBody}</div>
      </div>
    `;
  } else if (activeTab === "docs") {
    const rawDoc =
      insp.activeDoc === "proposal"
        ? (state?.proposal_md ?? "")
        : insp.activeDoc === "plan"
          ? (state?.plan_md ?? "")
          : "";
    const contentHtml =
      insp.activeDoc === "report"
        ? state?.delivery_report
          ? renderDeliveryReportCard(state.delivery_report)
          : `<div style="color:var(--text-muted);font-size:13px">No Delivery Report yet. Complete an execution run to trigger Post-Execution Intent Verification.</div>`
        : insp.editingDoc
          ? `<textarea class="docs-editor" id="docs-editor-ta">${escapeHtml(insp.docDraft)}</textarea>`
          : rawDoc.trim()
            ? renderMarkdown(rawDoc)
            : `<div style="color:var(--text-muted);font-size:13px">No <code>${insp.activeDoc}.md</code> yet. Chat in Intent or click Edit to write one.</div>`;

    bodyHtml = `
      <div class="docs-toolbar">
        <div class="segmented docs-seg">
          <button type="button" class="seg-btn ${insp.activeDoc === "proposal" ? "active" : ""}" data-doc-tab="proposal">proposal.md</button>
          <button type="button" class="seg-btn ${insp.activeDoc === "plan" ? "active" : ""}" data-doc-tab="plan">plan.md</button>
          <button type="button" class="seg-btn ${insp.activeDoc === "report" ? "active" : ""}" data-doc-tab="report">Report${state?.delivery_report ? ` (${escapeHtml(state.delivery_report.verdict)})` : ""}</button>
        </div>
        <div class="docs-actions">
          ${
            insp.activeDoc === "report"
              ? ""
              : insp.editingDoc
                ? `<button type="button" class="btn btn-primary btn-xs" id="btn-save-doc">Save</button>
                   <button type="button" class="btn btn-ghost btn-xs" id="btn-cancel-doc">Cancel</button>`
                : `<button type="button" class="btn btn-ghost btn-xs" id="btn-edit-doc">Edit</button>
                   ${
                     insp.activeDoc === "proposal" && rawDoc.trim()
                       ? `<button type="button" class="btn btn-ghost btn-xs" id="btn-doc-save-template" title="Save proposal.md as reusable template">Template</button>
                          <button type="button" class="btn btn-primary btn-xs" id="btn-doc-push" title="Send proposal.md to Execution">Send</button>`
                       : insp.activeDoc === "plan" && rawDoc.trim()
                         ? `<button type="button" class="btn btn-ghost btn-xs" id="btn-doc-verify">Verify</button>`
                         : ""
                   }`
          }
        </div>
      </div>
      <div class="docs-content">${contentHtml}</div>
    `;
  } else if (showPhpPreview && activeTab === "preview") {
    const pv = phpPreviewStatus;
    const urlVal = pv?.url || "/index.php";
    const statusCode = pv?.status ? String(pv.status) : "—";
    const phpErrs = pv?.phpErrorCount ?? 0;
    const jsErrs = pv?.consoleErrorCount ?? 0;
    const sqlCount = pv?.sqlCount ?? 0;
    bodyHtml = `
      <div class="files-toolbar" style="flex-wrap:wrap;gap:6px">
        <form id="form-php-preview-url" style="display:flex;gap:4px;flex:1 1 180px;min-width:0">
          <input
            type="text"
            id="input-php-preview-url"
            value="${escapeHtml(urlVal)}"
            spellcheck="false"
            style="flex:1;min-width:0;padding:4px 8px;border-radius:6px;border:1px solid var(--border);background:var(--bg-elev);color:var(--text);font-family:var(--font-mono);font-size:12px"
          />
          <button type="submit" class="pill-btn active" id="btn-php-preview-go" title="Sync VFS and open URL">Go</button>
        </form>
        <div style="display:flex;gap:4px;align-items:center">
          <button type="button" class="pill-btn" id="btn-php-preview-lint" title="Run php -l syntax check">Lint</button>
          <button type="button" class="pill-btn" id="btn-php-preview-reset-db" title="Reset SQLite DB">Reset DB</button>
        </div>
      </div>
      <div style="display:flex;gap:10px;align-items:center;padding:6px 10px;border-bottom:1px solid var(--border);font-size:11.5px;color:var(--text-muted);font-family:var(--font-mono)">
        <span>HTTP ${escapeHtml(statusCode)}</span>
        <span style="color:${phpErrs > 0 ? "var(--red)" : "var(--green)"}">PHP Err: ${phpErrs}</span>
        <span style="color:${jsErrs > 0 ? "var(--red)" : "var(--green)"}">JS Err: ${jsErrs}</span>
        <span>SQL: ${sqlCount}</span>
      </div>
      ${
        pv?.error
          ? `<div style="padding:10px;color:var(--red);font-size:12px;border-bottom:1px solid var(--border)">${escapeHtml(pv.error)}</div>`
          : ""
      }
      <div id="php-preview-host" style="flex:1 1 auto;min-height:360px;position:relative;background:#0b1020"></div>
    `;
  } else {
    // Trajectory tab — ALL raw telemetry & turn-by-turn inspection lives strictly here
    const tel = state?.telemetry;
    const totalTok = (tel?.tokens_in ?? 0) + (tel?.tokens_out ?? 0);
    const exitDisplay = tel && tel.exit_code >= 0 ? String(tel.exit_code) : "—";

    const trajRows = events
      .filter((ev) => !ev.type.endsWith("_delta"))
      .map((ev) => {
        const badgeCls =
          ev.type.includes("blocked") || ev.type.includes("rejected") || ev.type.includes("halt")
            ? "blocked"
            : ev.type === "tool_call"
              ? "edit"
              : ev.type === "llm_turn"
                ? "cmd"
                : "read";
        const label =
          ev.type === "tool_call" || ev.type === "tool_blocked"
            ? `${ev.type}: ${String(ev.payload.tool ?? "")}`
            : ev.type;
        const meta =
          ev.type === "llm_turn"
            ? `${Number(ev.payload.tokens_in ?? 0) + Number(ev.payload.tokens_out ?? 0)} tok · ${Number(ev.payload.latency_ms ?? 0)}ms`
            : ev.tier || ev.phase;
        return `
          <details class="traj-item">
            <summary>
              <span style="display:flex;align-items:center;gap:6px;min-width:0">
                <span class="tool-badge ${badgeCls}">${escapeHtml(label)}</span>
              </span>
              <span style="font-family:var(--font-mono);font-size:11px;color:var(--text-muted)">${escapeHtml(meta)}</span>
            </summary>
            <pre class="traj-payload">${escapeHtml(JSON.stringify(ev.payload, null, 2))}</pre>
          </details>
        `;
      })
      .join("");

    bodyHtml = `
      <div class="telemetry-grid">
        <div class="tel-cell"><div class="tel-label">Tier</div><div class="tel-val">${escapeHtml(tel?.tier || state?.tier || "L2")}</div></div>
        <div class="tel-cell"><div class="tel-label">Iters</div><div class="tel-val">${tel?.iterations ?? 0}</div></div>
        <div class="tel-cell"><div class="tel-label">Exit Code</div><div class="tel-val">${exitDisplay}</div></div>
        <div class="tel-cell"><div class="tel-label">Tokens</div><div class="tel-val">${totalTok.toLocaleString()}</div></div>
        <div class="tel-cell"><div class="tel-label">Escalations</div><div class="tel-val">${tel?.escalations ?? 0}</div></div>
        <div class="tel-cell"><div class="tel-label">Latency</div><div class="tel-val">${tel?.total_latency_ms ?? 0}ms</div></div>
      </div>
      <div class="traj-list">
        ${
          trajRows ||
          `<div style="color:var(--text-muted);font-size:12.5px;padding:12px">No trajectory events recorded yet.</div>`
        }
      </div>
    `;
  }

  return `
    <aside class="${cls}" id="inspector-drawer">
      <div class="inspector-head">
        <div class="inspector-tabs">
          <button type="button" class="insp-tab ${activeTab === "files" ? "active" : ""}" data-insp-tab="files">Files</button>
          <button type="button" class="insp-tab ${activeTab === "docs" ? "active" : ""}" data-insp-tab="docs">Docs</button>
          <button type="button" class="insp-tab ${activeTab === "trajectory" ? "active" : ""}" data-insp-tab="trajectory">Trajectory</button>
          ${
            showPhpPreview
              ? `<button type="button" class="insp-tab ${activeTab === "preview" ? "active" : ""}" data-insp-tab="preview">Preview</button>`
              : ""
          }
        </div>
        <button type="button" class="icon-btn" id="btn-close-inspector" title="Close Inspector">${CLOSE_ICON_SVG}</button>
      </div>
      <div class="inspector-body">${bodyHtml}</div>
    </aside>
  `;
}
