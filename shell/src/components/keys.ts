import { CLOSE_ICON_SVG } from "../icons";
import { escapeHtml } from "../markdown";
import { COMMON_SECRET_SLOTS } from "../secret_patterns";
import type { SecretMetadata } from "../types";

export interface KeysModalParams {
  open: boolean;
  secrets: SecretMetadata[];
  backend: string;
  draftName: string;
  draftValue: string;
  draftEnabled: boolean;
  saving: boolean;
  isTrial: boolean;
  localEngineConnected: boolean;
  sessionOnly: boolean;
}

function formatBackendLabel(backend: string): string {
  switch (backend) {
    case "windows-credential-manager":
      return "Windows Credential Manager";
    case "macos-keychain":
      return "macOS Keychain";
    case "aes-256-gcm-file":
      return "Encrypted Vault (~/.thermal · AES-256-GCM)";
    case "indexeddb-aes-gcm-non-extractable":
      return "IndexedDB · Web Crypto AES-GCM (Non-extractable)";
    case "session-only-memory":
      return "Session-only (Cleared on tab close)";
    default:
      return backend || "Local Vault";
  }
}

export function renderKeysModal(params: KeysModalParams): string {
  if (!params.open) return "";
  const {
    secrets,
    backend,
    draftName,
    draftValue,
    draftEnabled,
    saving,
    isTrial,
    localEngineConnected,
    sessionOnly,
  } = params;

  const existingNames = new Set(secrets.map((s) => s.name));
  const slotHintsHtml = COMMON_SECRET_SLOTS.map((slot) => {
    const exists = existingNames.has(slot.name);
    return `
      <button
        type="button"
        class="allow-chip keys-slot-chip ${exists ? "configured" : ""}"
        data-key-slot="${escapeHtml(slot.name)}"
        title="${escapeHtml(slot.label)} (${escapeHtml(slot.placeholder)})"
      >
        <span>${exists ? "✓ " : "+ "}${escapeHtml(slot.name)}</span>
      </button>
    `;
  }).join("");

  const listHtml =
    secrets.length > 0
      ? secrets
          .map(
            (s) => `
          <div class="key-row">
            <div class="key-row-main">
              <div class="key-row-head">
                <span class="key-name">$${escapeHtml(s.name)}</span>
                <span class="key-mask">${escapeHtml(s.masked_preview || "••••")}</span>
              </div>
              <div class="key-row-sub">
                ${
                  s.enabled
                    ? `<span class="key-status-on">● Authorized for child processes</span>`
                    : `<span class="key-status-off">○ Stored (not injected into session)</span>`
                }
              </div>
            </div>
            <div class="key-row-actions">
              <label class="key-toggle" title="Allow child processes in this session to receive $${escapeHtml(s.name)}">
                <input type="checkbox" data-toggle-secret="${escapeHtml(s.name)}" ${s.enabled ? "checked" : ""} />
                <span>Allow</span>
              </label>
              <button type="button" class="btn btn-danger btn-sm" data-delete-secret="${escapeHtml(s.name)}" title="Delete secret">Delete</button>
            </div>
          </div>
        `
          )
          .join("")
      : `<div class="key-empty">No secrets stored yet. Click a slot below or add a custom key — values stay strictly outside your workspace &amp; Git repo.</div>`;

  const showSessionOnlyToggle = isTrial && !localEngineConnected;

  return `
    <div class="modal-backdrop" id="keys-backdrop">
      <div class="keys-modal" role="dialog" aria-modal="true" aria-label="Keys and Secrets Vault">
        <div class="settings-head">
          <div style="display:flex;align-items:center;gap:10px">
            <h3>Keys &amp; Secret Vault</h3>
            <span class="sandbox-pill partial" style="font-size:11px">${escapeHtml(formatBackendLabel(backend))}</span>
          </div>
          <button type="button" class="icon-btn" id="btn-close-keys" title="Close">${CLOSE_ICON_SVG}</button>
        </div>

        <div class="settings-content">
          <div class="keys-notice">
            <strong>Blind Injection &amp; Auto-Redaction:</strong> Only secret <em>names</em> are shown to the model. Enabled values are injected strictly into scrubbed child-process environments, and any leaked plaintext/URL/Base64 output is automatically scrubbed as <code>[REDACTED:NAME]</code>.
          </div>

          ${
            showSessionOnlyToggle
              ? `<div class="settings-card" style="padding:10px 14px">
                  <label style="display:flex;align-items:center;justify-content:space-between;gap:10px;cursor:pointer;font-size:12.5px">
                    <span>
                      <strong>Session-only mode (shared machine)</strong>
                      <span style="display:block;font-size:11.5px;color:var(--text-muted)">
                        Keep keys in memory only (cleared when tab closes) instead of encrypted IndexedDB.
                      </span>
                    </span>
                    <input type="checkbox" id="keys-session-only" ${sessionOnly ? "checked" : ""} />
                  </label>
                </div>`
              : ""
          }

          <div class="settings-card">
            <div class="section-label">Stored Secrets (${secrets.length})</div>
            <div class="keys-list">${listHtml}</div>
          </div>

          <div class="settings-card">
            <div class="section-label">Add or Update Secret</div>
            <div class="allowlist-chips" style="margin-bottom:4px">${slotHintsHtml}</div>
            <div class="field-row-2">
              <div class="field-group">
                <label class="field-label">Key Name (Env Var)</label>
                <input
                  class="field-input"
                  id="key-draft-name"
                  value="${escapeHtml(draftName)}"
                  placeholder="HF_TOKEN"
                  autocomplete="off"
                />
              </div>
              <div class="field-group">
                <label class="field-label">Secret Value</label>
                <input
                  class="field-input"
                  id="key-draft-value"
                  type="password"
                  value="${escapeHtml(draftValue)}"
                  placeholder="Paste secret token…"
                  autocomplete="off"
                />
              </div>
            </div>
            <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap">
              <label style="display:flex;align-items:center;gap:8px;cursor:pointer;font-size:12.5px">
                <input type="checkbox" id="key-draft-enabled" ${draftEnabled ? "checked" : ""} />
                <span>Authorize for child processes in this session</span>
              </label>
              <button type="button" class="btn btn-primary btn-sm" id="btn-save-secret" ${saving ? "disabled" : ""}>
                ${saving ? "Saving…" : "+ Save Secret"}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  `;
}
