import { CLOSE_ICON_SVG } from "../icons";
import { escapeHtml, renderMarkdown } from "../markdown";
import type { IntentTemplate, TemplateRuntimeKind } from "../types";

export interface TemplateModalDraft {
  mode: "browse" | "use" | "edit";
  selectedSlug: string;
  paramValues: Record<string, string>;
  editSlug: string;
  editTitle: string;
  editTrack: string;
  editRuntime: TemplateRuntimeKind;
  editDescription: string;
  editBody: string;
  saving: boolean;
}

function previewRenderedBody(tmpl: IntentTemplate, values: Record<string, string>): string {
  let out = tmpl.body;
  for (const p of tmpl.params) {
    const val = (values[p.name] ?? "").trim() || (p.default_value ?? "").trim() || `<${p.name}>`;
    const re = new RegExp(`\\{\\{\\s*${p.name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\s*\\}\\}`, "g");
    out = out.replace(re, val);
  }
  return out;
}

export function renderTemplatesModal(params: {
  open: boolean;
  templates: IntentTemplate[];
  templatesDir: string;
  draft: TemplateModalDraft;
}): string {
  const { open, templates, templatesDir, draft } = params;
  if (!open) return "";

  const selected = templates.find((t) => t.slug === draft.selectedSlug) ?? templates[0] ?? null;

  const listHtml = templates
    .map((t) => {
      const active = selected?.slug === t.slug && draft.mode !== "edit";
      const hasRuntime = t.runtime && t.runtime !== "none";
      return `
        <button type="button" class="tmpl-list-item ${active ? "active" : ""}" data-select-tmpl="${escapeHtml(t.slug)}">
          <div class="tmpl-list-top">
            <span class="tmpl-list-title">${escapeHtml(t.title)}</span>
            <span class="tmpl-track-pill">${escapeHtml(t.track || "general")}</span>
          </div>
          <div class="tmpl-list-sub">
            <code>${escapeHtml(t.slug)}</code> · ${t.params.length} param${t.params.length === 1 ? "" : "s"}${
              hasRuntime ? ` · ${escapeHtml(t.runtime!)}` : ""
            }${t.builtin ? " · built-in" : ""}
          </div>
        </button>
      `;
    })
    .join("");

  let rightPaneHtml = "";
  if (draft.mode === "edit") {
    rightPaneHtml = `
      <div class="tmpl-pane">
        <div class="tmpl-pane-head">
          <div>
            <strong>${draft.editSlug ? `Edit Template: ${escapeHtml(draft.editSlug)}` : "Author New Intent & Guarantee Template"}</strong>
            <div class="tmpl-sub-hint">Use <code>{{param_name}}</code> placeholders anywhere in the markdown body; parameters are auto-discovered.</div>
          </div>
        </div>
        <div class="tmpl-form-grid">
          <label class="tmpl-field">
            <span>Title</span>
            <input type="text" id="tmpl-edit-title" value="${escapeHtml(draft.editTitle)}" placeholder="e.g. Safe REST Endpoint" />
          </label>
          <label class="tmpl-field">
            <span>Slug</span>
            <input type="text" id="tmpl-edit-slug" value="${escapeHtml(draft.editSlug)}" placeholder="e.g. safe-rest-endpoint" />
          </label>
          <label class="tmpl-field">
            <span>Track / Domain</span>
            <input type="text" id="tmpl-edit-track" value="${escapeHtml(draft.editTrack)}" placeholder="e.g. web-php, backend, bugfix" />
          </label>
          <label class="tmpl-field">
            <span>Bound Runtime</span>
            <select id="tmpl-edit-runtime" class="tmpl-select">
              <option value="none" ${draft.editRuntime !== "php-preview" ? "selected" : ""}>none (Generic workspace)</option>
              <option value="php-preview" ${draft.editRuntime === "php-preview" ? "selected" : ""}>php-preview (PHP + SQLite live preview)</option>
            </select>
          </label>
          <label class="tmpl-field tmpl-field-full">
            <span>Description</span>
            <input type="text" id="tmpl-edit-desc" value="${escapeHtml(draft.editDescription)}" placeholder="Short description of goals & guarantees" />
          </label>
        </div>
        <label class="tmpl-field" style="flex:1;min-height:200px">
          <span>Parameterized <code>proposal.md</code> Template Body</span>
          <textarea class="tmpl-body-ta" id="tmpl-edit-body" spellcheck="false">${escapeHtml(draft.editBody)}</textarea>
        </label>
        <div class="tmpl-actions">
          <button type="button" class="btn btn-primary" id="btn-save-template" ${draft.saving ? "disabled" : ""}>${draft.saving ? "Saving…" : "Save Template"}</button>
          <button type="button" class="btn btn-ghost" id="btn-cancel-edit-template">Cancel</button>
        </div>
      </div>
    `;
  } else if (selected) {
    const paramInputs =
      selected.params.length > 0
        ? selected.params
            .map((p) => {
              const val = draft.paramValues[p.name] ?? p.default_value ?? "";
              return `
                <label class="tmpl-field">
                  <span>${escapeHtml(p.label || p.name)} <code>{{${escapeHtml(p.name)}}}</code></span>
                  <input
                    type="text"
                    data-tmpl-param="${escapeHtml(p.name)}"
                    value="${escapeHtml(val)}"
                    placeholder="${escapeHtml(p.default_value || p.description || p.name)}"
                  />
                </label>
              `;
            })
            .join("")
        : `<div class="tmpl-sub-hint">This template has no parameters and instantiates directly.</div>`;

    const renderedPreview = previewRenderedBody(selected, draft.paramValues);
    rightPaneHtml = `
      <div class="tmpl-pane">
        <div class="tmpl-pane-head">
          <div>
            <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
              <strong>${escapeHtml(selected.title)}</strong>
              <span class="tmpl-track-pill">${escapeHtml(selected.track || "general")}</span>
              ${
                selected.runtime && selected.runtime !== "none"
                  ? `<span class="tmpl-track-pill runtime">${escapeHtml(selected.runtime)}</span>`
                  : ""
              }
              ${selected.builtin ? `<span class="tmpl-track-pill">built-in</span>` : ""}
            </div>
            <div class="tmpl-sub-hint">${escapeHtml(selected.description || "Reusable Intent & Guarantee Template")}</div>
          </div>
          <div style="display:flex;gap:6px">
            <button type="button" class="btn btn-ghost btn-sm" id="btn-edit-selected-template">Edit / Clone</button>
            ${
              !selected.builtin
                ? `<button type="button" class="btn btn-danger btn-sm" id="btn-delete-selected-template">Delete</button>`
                : ""
            }
          </div>
        </div>
        <div class="tmpl-params-grid">${paramInputs}</div>
        <div class="tmpl-preview-label">Rendered <code>proposal.md</code> Preview</div>
        <div class="tmpl-preview-box">${renderMarkdown(renderedPreview)}</div>
        <div class="tmpl-actions">
          <button type="button" class="btn btn-primary" id="btn-apply-template">Apply to proposal.md</button>
          <button type="button" class="btn btn-emerald" id="btn-apply-and-push-template">Apply &amp; Execute →</button>
        </div>
      </div>
    `;
  } else {
    rightPaneHtml = `<div class="tmpl-pane"><div class="tmpl-sub-hint">No templates found. Click "+ New Template" or "Co-Author in Chat".</div></div>`;
  }

  return `
    <div class="modal-backdrop" id="templates-backdrop">
      <div class="modal-shell tmpl-modal" role="dialog" aria-modal="true" aria-label="Intent & Guarantee Templates">
        <div class="modal-head">
          <div>
            <strong>Intent &amp; Guarantee Templates</strong>
            <div class="tmpl-sub-hint">Stored in <code>${escapeHtml(templatesDir || ".thermal/templates/")}</code></div>
          </div>
          <div style="display:flex;gap:6px;align-items:center">
            <button type="button" class="btn btn-ghost btn-sm" id="btn-coauthor-template-chat">Co-Author in Chat</button>
            <button type="button" class="btn btn-primary btn-sm" id="btn-new-template">+ New Template</button>
            <button type="button" class="icon-btn" id="btn-close-templates" title="Close">${CLOSE_ICON_SVG}</button>
          </div>
        </div>
        <div class="tmpl-modal-body">
          <div class="tmpl-sidebar">${listHtml}</div>
          ${rightPaneHtml}
        </div>
      </div>
    </div>
  `;
}
