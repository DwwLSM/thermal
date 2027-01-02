import { CHECK_ICON_SVG, CLOSE_ICON_SVG, ERROR_ICON_SVG } from "../icons";
import { escapeHtml } from "../markdown";
import type {
  ConfigTestReply,
  ExecutionMode,
  LocalEngineStatus,
  MaskedProviderProfile,
  MaskedUserConfig,
  PermissionsConfig,
  SandboxInfoReply,
  WebGpuStatus,
  WorkspaceInfo,
} from "../types";

export type SettingsTab = "models" | "permissions" | "workspace" | "general";

export interface ProviderPreset {
  id: string;
  name: string;
  preset: string;
  base_url: string;
  api_key_env: string;
  models: string[];
  supports_developer_role: boolean;
  max_tokens_field: string;
  thinking_format: string;
}

export const PROVIDER_PRESETS: ProviderPreset[] = [
  {
    id: "deepseek",
    name: "DeepSeek",
    preset: "deepseek",
    base_url: "https://api.deepseek.com/v1",
    api_key_env: "DEEPSEEK_API_KEY",
    models: ["deepseek-chat", "deepseek-reasoner"],
    supports_developer_role: false,
    max_tokens_field: "max_tokens",
    thinking_format: "reasoning_content",
  },
  {
    id: "openai",
    name: "OpenAI",
    preset: "openai",
    base_url: "https://api.openai.com/v1",
    api_key_env: "OPENAI_API_KEY",
    models: ["gpt-4o-mini", "gpt-4o", "o3-mini"],
    supports_developer_role: true,
    max_tokens_field: "max_tokens",
    thinking_format: "none",
  },
  {
    id: "openrouter",
    name: "OpenRouter",
    preset: "openrouter",
    base_url: "https://openrouter.ai/api/v1",
    api_key_env: "OPENROUTER_API_KEY",
    models: ["deepseek/deepseek-chat-v3-0324", "anthropic/claude-3.7-sonnet", "openai/gpt-4o-mini"],
    supports_developer_role: true,
    max_tokens_field: "max_tokens",
    thinking_format: "reasoning_content",
  },
  {
    id: "ollama",
    name: "Ollama (Local)",
    preset: "ollama",
    base_url: "http://127.0.0.1:11434/v1",
    api_key_env: "",
    models: ["qwen2.5-coder:14b", "deepseek-r1:14b"],
    supports_developer_role: false,
    max_tokens_field: "max_tokens",
    thinking_format: "think_tags",
  },
  {
    id: "vllm",
    name: "vLLM (Local)",
    preset: "vllm",
    base_url: "http://127.0.0.1:8000/v1",
    api_key_env: "",
    models: ["Qwen/Qwen2.5-Coder-32B-Instruct"],
    supports_developer_role: false,
    max_tokens_field: "max_tokens",
    thinking_format: "think_tags",
  },
  {
    id: "custom",
    name: "Custom OpenAI-Compatible",
    preset: "custom",
    base_url: "https://api.example.com/v1",
    api_key_env: "OPENAI_API_KEY",
    models: ["custom-model"],
    supports_developer_role: true,
    max_tokens_field: "max_tokens",
    thinking_format: "none",
  },
];

export interface EditableProvider extends MaskedProviderProfile {
  draft_api_key?: string;
  clear_api_key?: boolean;
}

export interface SettingsDraft {
  providers: EditableProvider[];
  selectedProviderId: string;
  intentProviderId: string;
  intentModel: string;
  l1ProviderId: string;
  l1Model: string;
  l2ProviderId: string;
  l2Model: string;
  plannerTier: "L1" | "L2";
  permissions: PermissionsConfig;
  workspacePath: string;
  mockMode: boolean;
}

export function buildSettingsDraft(cfg: MaskedUserConfig): SettingsDraft {
  const existing = cfg.providers && cfg.providers.length > 0
    ? cfg.providers.map((p) => ({ ...p, models: [...p.models], compat: { ...p.compat } }))
    : [
        {
          id: "default",
          name: "Configured Endpoint",
          preset: "custom",
          base_url: cfg.l2.base_url,
          api_key_env: cfg.l2.api_key_env,
          has_api_key: cfg.l2.has_api_key,
          api_key_source: cfg.l2.api_key_source,
          api_key_masked: cfg.l2.api_key_masked,
          models: Array.from(new Set([cfg.l1.model, cfg.l2.model].filter(Boolean))),
          timeout_ms: cfg.l2.timeout_ms,
          compat: { ...cfg.l2.compat },
        },
      ];

  const firstId = existing[0]?.id ?? "deepseek";
  return {
    providers: existing,
    selectedProviderId: cfg.l2_provider_id || firstId,
    intentProviderId: cfg.intent_provider_id || "",
    intentModel: cfg.intent?.model || cfg.l2.model,
    l1ProviderId: cfg.l1_provider_id || "",
    l1Model: cfg.l1.model,
    l2ProviderId: cfg.l2_provider_id || "",
    l2Model: cfg.l2.model,
    plannerTier: cfg.planner_tier,
    permissions: {
      executing_allowlist: [...(cfg.permissions?.executing_allowlist ?? [
        "cmake", "ctest", "ninja", "git status", "git diff", "git log", "pnpm", "npm", "node", "python",
      ])],
      deny_patterns: [...(cfg.permissions?.deny_patterns ?? [])],
      ask_patterns: [...(cfg.permissions?.ask_patterns ?? [])],
      execution_mode: (cfg.permissions?.execution_mode ?? "workspace-write") as ExecutionMode,
      strict_mode: Boolean(cfg.permissions?.strict_mode),
      allow_network: Boolean(cfg.permissions?.allow_network),
      max_iterations: cfg.permissions?.max_iterations ?? 24,
      max_plan_rejections: cfg.permissions?.max_plan_rejections ?? 3,
      auto_rollback: cfg.permissions?.auto_rollback ?? true,
    },
    workspacePath: cfg.workspace_path,
    mockMode: cfg.mock_mode,
  };
}

export function renderSettingsModal(params: {
  open: boolean;
  tab: SettingsTab;
  draft: SettingsDraft;
  config: MaskedUserConfig | null;
  workspace: WorkspaceInfo | null;
  testResult: ConfigTestReply | null;
  testing: boolean;
  saving: boolean;
  isTrial: boolean;
  webGpuStatus?: WebGpuStatus | null;
  thermalQ4Status?: WebGpuStatus | null;
  localEngineStatus?: LocalEngineStatus | null;
  localEngineUrlDraft?: string;
  localEngineConnecting?: boolean;
  sandboxInfo?: SandboxInfoReply | null;
}): string {
  if (!params.open) return "";
  const {
    tab,
    draft,
    config,
    workspace,
    testResult,
    testing,
    saving,
    isTrial,
    webGpuStatus,
    thermalQ4Status,
    localEngineStatus,
    localEngineUrlDraft,
    localEngineConnecting,
    sandboxInfo,
  } = params;
  const activeProv =
    draft.providers.find((p) => p.id === draft.selectedProviderId) ?? draft.providers[0];

  let bodyHtml = "";
  if (tab === "models") {
    const providerPills = draft.providers
      .map((p) => {
        const isGpu = p.preset === "webgpu";
        const isQ4 = p.preset === "thermal-q4";
        const dotCls = isGpu
          ? webGpuStatus?.state === "ready"
            ? "success"
            : webGpuStatus?.state === "loading"
              ? "running"
              : webGpuStatus?.supported
                ? "warn"
                : "error"
          : isQ4
            ? thermalQ4Status?.state === "ready"
              ? "success"
              : thermalQ4Status?.state === "loading"
                ? "running"
                : thermalQ4Status?.supported
                  ? "warn"
                  : "error"
          : p.has_api_key || p.preset === "ollama" || p.preset === "vllm"
            ? "success"
            : "";
        return (
          `<button type="button" class="provider-pill ${p.id === activeProv?.id ? "active" : ""}" data-select-provider="${escapeHtml(p.id)}">` +
          `<span class="phase-dot ${dotCls}"></span>` +
          `${escapeHtml(p.name || p.id)}</button>`
        );
      })
      .join("");

    const presetOptions = PROVIDER_PRESETS.map(
      (pr) => `<option value="${escapeHtml(pr.preset)}">+ Add ${escapeHtml(pr.name)}</option>`
    ).join("");

    const providerSelectOpts = (selected: string) =>
      `<option value="">(Direct / Default)</option>` +
      draft.providers
        .map(
          (p) =>
            `<option value="${escapeHtml(p.id)}" ${p.id === selected ? "selected" : ""}>${escapeHtml(p.name || p.id)}</option>`
        )
        .join("");

    const keyStatus = activeProv?.draft_api_key
      ? "New key pending save"
      : activeProv?.has_api_key
        ? `Saved (${activeProv.api_key_masked || "configured"})`
        : "Not set";

    const isWebGpuActive = activeProv?.preset === "webgpu";
    const isThermalQ4Active = activeProv?.preset === "thermal-q4";
    const gpuPct = Math.round((webGpuStatus?.progress ?? 0) * 100);
    const gpuModelName = activeProv?.models[0] || "Qwen3.5-4B-q4f16_1-MLC";
    const q4Pct = Math.round((thermalQ4Status?.progress ?? 0) * 100);
    const q4ModelName = activeProv?.models[0] || "Qwen4-35B-A3B-Q4B";

    const providerCardHtml = !activeProv
      ? ""
      : isWebGpuActive
        ? `<div class="settings-card">
            <div class="field-row-2">
              <div class="field-group">
                <label class="field-label">Provider</label>
                <input class="field-input" id="prov-name" value="${escapeHtml(activeProv.name)}" readonly />
              </div>
              <div class="field-group">
                <label class="field-label">Built-in WebGPU Model (prebuiltAppConfig)</label>
                <input class="field-input" id="prov-models" value="${escapeHtml(activeProv.models.join(", "))}" />
              </div>
            </div>

            <div class="webgpu-box">
              <div class="webgpu-box-head">
                <span class="phase-dot ${
                  webGpuStatus?.state === "ready"
                    ? "success"
                    : webGpuStatus?.state === "loading"
                      ? "running"
                      : webGpuStatus?.supported
                        ? "warn"
                        : "error"
                }"></span>
                <strong>${
                  webGpuStatus?.state === "ready"
                    ? "WebGPU Model Loaded & Ready"
                    : webGpuStatus?.state === "loading"
                      ? `Loading ${escapeHtml(gpuModelName)} (${gpuPct}%)`
                      : webGpuStatus?.supported
                        ? "WebGPU Detected · Ready to Load"
                        : "WebGPU Unavailable"
                }</strong>
              </div>
              <div class="webgpu-progress-text">${escapeHtml(
                webGpuStatus?.progressText ||
                  "Click below to download & compile Qwen3.5-4B (~2.4 GB cached in browser storage)."
              )}</div>
              ${
                webGpuStatus?.state === "loading"
                  ? `<div class="webgpu-progress-track"><div class="webgpu-progress-fill" style="width:${Math.max(3, gpuPct)}%"></div></div>`
                  : ""
              }
              <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:4px">
                ${
                  webGpuStatus?.state === "ready"
                    ? `<button type="button" class="btn btn-ghost btn-sm" id="btn-webgpu-unload">Unload from GPU</button>`
                    : `<button type="button" class="btn btn-primary btn-sm" id="btn-webgpu-load" ${
                        webGpuStatus?.state === "loading" || webGpuStatus?.supported === false
                          ? "disabled"
                          : ""
                      }>${
                        webGpuStatus?.state === "loading"
                          ? `Loading… ${gpuPct}%`
                          : `Load ${escapeHtml(gpuModelName.split("-")[0] || "Qwen3.5-4B")} (WebGPU, ~2.4 GB cached locally)`
                      }</button>`
                }
                <button type="button" class="btn btn-ghost btn-sm" id="btn-apply-all-roles">
                  Use for All Roles
                </button>
              </div>
            </div>
          </div>`
        : isThermalQ4Active
        ? `<div class="settings-card">
            <div class="field-row-2">
              <div class="field-group">
                <label class="field-label">Engine</label>
                <input class="field-input" id="prov-name" value="${escapeHtml(activeProv.name)}" readonly />
              </div>
              <div class="field-group">
                <label class="field-label">Model ID</label>
                <input class="field-input" id="prov-models" value="${escapeHtml(activeProv.models.join(", "))}" />
              </div>
            </div>
            <div class="field-group">
              <label class="field-label">Shard Base URL (CORS + HTTP-Range — Local Dev Server or Hugging Face Hub)</label>
              <input class="field-input" id="prov-url" value="${escapeHtml(activeProv.base_url)}" placeholder="http://127.0.0.1:8791/packed-q4b" />
            </div>

            <div class="webgpu-box">
              <div class="webgpu-box-head">
                <span class="phase-dot ${
                  thermalQ4Status?.state === "ready"
                    ? "success"
                    : thermalQ4Status?.state === "loading"
                      ? "running"
                      : thermalQ4Status?.supported
                        ? "warn"
                        : "error"
                }"></span>
                <strong>${
                  thermalQ4Status?.state === "ready"
                    ? "Thermal-Q4 Loaded & Ready (C++23/WASM + WebGPU)"
                    : thermalQ4Status?.state === "loading"
                      ? `Loading ${escapeHtml(q4ModelName)} (${q4Pct}%)`
                      : thermalQ4Status?.supported
                        ? "Thermal-Q4 · Ready to Load Qwen4-35B-A3B"
                        : "WebGPU Unavailable"
                }</strong>
              </div>
              <div class="webgpu-progress-text">${escapeHtml(
                thermalQ4Status?.progressText ||
                  "Set a CORS + HTTP-Range shard URL (manifest.q4m.json + .q4b/.q4n/.q4t) and click Load. Repeat boots skip SHA-256 re-hashing via OPFS metadata."
              )}</div>
              ${
                thermalQ4Status?.state === "loading"
                  ? `<div class="webgpu-progress-track"><div class="webgpu-progress-fill" style="width:${Math.max(3, q4Pct)}%"></div></div>`
                  : ""
              }
              <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:4px">
                ${
                  thermalQ4Status?.state === "ready"
                    ? `<button type="button" class="btn btn-ghost btn-sm" id="btn-thermal-q4-unload">Unload from GPU</button>`
                    : `<button type="button" class="btn btn-primary btn-sm" id="btn-thermal-q4-load" ${
                        thermalQ4Status?.state === "loading" || thermalQ4Status?.supported === false
                          ? "disabled"
                          : ""
                      }>${
                        thermalQ4Status?.state === "loading"
                          ? `Loading… ${q4Pct}%`
                          : "Load Thermal-Q4 (Qwen4-35B-A3B WebGPU)"
                      }</button>`
                }
                <button type="button" class="btn btn-ghost btn-sm" id="btn-test-conn" ${testing ? "disabled" : ""}>
                  ${testing ? "Checking…" : "Check Manifest"}
                </button>
                <button type="button" class="btn btn-ghost btn-sm" id="btn-apply-all-roles">
                  Use for All Roles
                </button>
              </div>
              ${
                testResult
                  ? `<div class="test-result ${testResult.ok ? "ok" : "err"}" style="margin-top:8px">${
                      testResult.ok
                        ? `${CHECK_ICON_SVG} ${escapeHtml(testResult.reply_preview || "Manifest reachable")}`
                        : `${ERROR_ICON_SVG} ${escapeHtml(testResult.error ?? "Manifest check failed")}`
                    }</div>`
                  : ""
              }
            </div>
          </div>`
        : `<div class="settings-card">
              <div class="field-row-2">
                <div class="field-group">
                  <label class="field-label">Provider Name</label>
                  <input class="field-input" id="prov-name" value="${escapeHtml(activeProv.name)}" />
                </div>
                <div class="field-group">
                  <label class="field-label">Base URL</label>
                  <input class="field-input" id="prov-url" value="${escapeHtml(activeProv.base_url)}" placeholder="https://api.deepseek.com/v1" />
                </div>
              </div>

              <div class="field-row-2">
                <div class="field-group">
                  <label class="field-label">
                    <span>API Key</span>
                    <span style="color:var(--text-muted);font-size:11px">${escapeHtml(keyStatus)}</span>
                  </label>
                  <input class="field-input" id="prov-key" type="password" value="${escapeHtml(activeProv.draft_api_key ?? "")}" placeholder="${activeProv.has_api_key ? "Leave blank to keep saved key" : "sk-..."}" autocomplete="off" />
                </div>
                <div class="field-group">
                  <label class="field-label">Models (comma-separated)</label>
                  <input class="field-input" id="prov-models" value="${escapeHtml(activeProv.models.join(", "))}" placeholder="deepseek-chat, deepseek-reasoner" />
                </div>
              </div>

              <div class="field-row-3">
                <div class="field-group">
                  <label class="field-label">Thinking Format</label>
                  <select class="field-select" id="prov-thinking">
                    <option value="none" ${activeProv.compat.thinking_format === "none" ? "selected" : ""}>none</option>
                    <option value="reasoning_content" ${activeProv.compat.thinking_format === "reasoning_content" ? "selected" : ""}>reasoning_content (DeepSeek)</option>
                    <option value="think_tags" ${activeProv.compat.thinking_format === "think_tags" ? "selected" : ""}>&lt;think&gt; tags</option>
                  </select>
                </div>
                <div class="field-group">
                  <label class="field-label">Max Tokens Field</label>
                  <select class="field-select" id="prov-maxtokens">
                    <option value="max_tokens" ${activeProv.compat.max_tokens_field === "max_tokens" ? "selected" : ""}>max_tokens</option>
                    <option value="max_completion_tokens" ${activeProv.compat.max_tokens_field === "max_completion_tokens" ? "selected" : ""}>max_completion_tokens</option>
                  </select>
                </div>
                <div class="field-group">
                  <label class="field-label">Developer Role</label>
                  <select class="field-select" id="prov-devrole">
                    <option value="true" ${activeProv.compat.supports_developer_role ? "selected" : ""}>Supported (developer)</option>
                    <option value="false" ${!activeProv.compat.supports_developer_role ? "selected" : ""}>Fallback to system</option>
                  </select>
                </div>
              </div>

              <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap">
                <div style="display:flex;gap:8px">
                  <button type="button" class="btn btn-ghost btn-sm" id="btn-test-conn" ${testing ? "disabled" : ""}>
                    ${testing ? "Testing…" : "Test Connection"}
                  </button>
                  <button type="button" class="btn btn-ghost btn-sm" id="btn-apply-all-roles">
                    Use for All Roles
                  </button>
                </div>
                ${
                  draft.providers.length > 1 && activeProv.preset !== "webgpu" && activeProv.preset !== "thermal-q4"
                    ? `<button type="button" class="btn btn-danger btn-sm" id="btn-remove-provider">Remove</button>`
                    : ""
                }
              </div>

              ${
                testResult
                  ? `<div class="test-result ${testResult.ok ? "ok" : "err"}">${
                      testResult.ok
                        ? `${CHECK_ICON_SVG} Connected (${testResult.http_status}, ${testResult.latency_ms}ms) · ${escapeHtml(testResult.model)}`
                        : `${ERROR_ICON_SVG} Failed (HTTP ${testResult.http_status}): ${escapeHtml(testResult.error ?? "Connection error")}`
                    }</div>`
                  : ""
              }
            </div>`;

    bodyHtml = `
      <div class="field-group">
        <div class="field-label">
          <span>Model Providers${isTrial ? " (Built-in WebGPU + External APIs)" : ""}</span>
          <select class="tier-select" id="add-provider-preset">
            <option value="">+ Add Provider Preset…</option>
            ${presetOptions}
          </select>
        </div>
        <div class="provider-pills">${providerPills}</div>
      </div>

      ${providerCardHtml}

      <div class="settings-card">
        <div class="section-label">Active Tier &amp; Role Assignments</div>
        <div class="field-row-2">
          <div class="field-group">
            <label class="field-label">Intent Chat Provider</label>
            <select class="field-select" id="role-intent-prov">${providerSelectOpts(draft.intentProviderId)}</select>
          </div>
          <div class="field-group">
            <label class="field-label">Intent Model</label>
            <input class="field-input" id="role-intent-model" value="${escapeHtml(draft.intentModel)}" />
          </div>
        </div>
        <div class="field-row-2">
          <div class="field-group">
            <label class="field-label">Tier L1 (Fast Executor) Provider</label>
            <select class="field-select" id="role-l1-prov">${providerSelectOpts(draft.l1ProviderId)}</select>
          </div>
          <div class="field-group">
            <label class="field-label">Tier L1 Model</label>
            <input class="field-input" id="role-l1-model" value="${escapeHtml(draft.l1Model)}" />
          </div>
        </div>
        <div class="field-row-2">
          <div class="field-group">
            <label class="field-label">Tier L2 (Planner &amp; Escalation) Provider</label>
            <select class="field-select" id="role-l2-prov">${providerSelectOpts(draft.l2ProviderId)}</select>
          </div>
          <div class="field-group">
            <label class="field-label">Tier L2 Model</label>
            <input class="field-input" id="role-l2-model" value="${escapeHtml(draft.l2Model)}" />
          </div>
        </div>
      </div>
    `;
  } else if (tab === "permissions") {
    const caps = sandboxInfo?.capabilities ?? config?.sandbox;
    const execMode = draft.permissions.execution_mode ?? "workspace-write";
    const chips = draft.permissions.executing_allowlist
      .map(
        (cmd, idx) =>
          `<span class="allow-chip"><span>${escapeHtml(cmd)}</span><button type="button" data-remove-allow="${idx}">×</button></span>`
      )
      .join("");
    const denyChips = (draft.permissions.deny_patterns ?? [])
      .map(
        (cmd, idx) =>
          `<span class="allow-chip deny"><span>${escapeHtml(cmd)}</span><button type="button" data-remove-deny="${idx}">×</button></span>`
      )
      .join("");
    const askChips = (draft.permissions.ask_patterns ?? [])
      .map(
        (cmd, idx) =>
          `<span class="allow-chip ask"><span>${escapeHtml(cmd)}</span><button type="button" data-remove-ask="${idx}">×</button></span>`
      )
      .join("");

    bodyHtml = `
      <div class="settings-card">
        <div class="section-label">OS Sandbox &amp; Execution Policy (Deny &gt; Ask &gt; Allow)</div>
        ${
          caps
            ? `<div class="sandbox-cap-box">
                <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap">
                  <span class="sandbox-pill ${escapeHtml(caps.level)}">
                    <span class="phase-dot ${caps.level === "full" ? "success" : caps.level === "partial" ? "warn" : "error"}"></span>
                    OS Isolation: ${escapeHtml(caps.level.toUpperCase())} · ${escapeHtml(caps.backend)}
                  </span>
                  <span class="sandbox-cap-flags">
                    Tree-kill: ${caps.process_tree_kill ? CHECK_ICON_SVG : ERROR_ICON_SVG} · Env scrub: ${caps.env_scrubbing ? CHECK_ICON_SVG : ERROR_ICON_SVG} · Net: ${caps.network_isolated ? CHECK_ICON_SVG : ERROR_ICON_SVG} · FS: ${caps.filesystem_confined ? CHECK_ICON_SVG : ERROR_ICON_SVG}
                  </span>
                </div>
                <div style="font-size:12px;color:var(--text-secondary)">${escapeHtml(caps.detail)}</div>
              </div>`
            : ""
        }
        <div class="field-group">
          <label class="field-label">Execution Mode</label>
          <select class="field-select" id="perm-exec-mode">
            <option value="read-only" ${execMode === "read-only" ? "selected" : ""}>read-only — Workspace reads only; no file writes or mutating commands</option>
            <option value="workspace-write" ${execMode === "workspace-write" ? "selected" : ""}>workspace-write (Default) — Writes confined to workspace; network denied unless approved</option>
            <option value="danger-full-access" ${execMode === "danger-full-access" ? "selected" : ""}>danger-full-access — Explicit opt-in only</option>
          </select>
        </div>
        <label style="display:flex;align-items:center;gap:8px;cursor:pointer;font-size:13px">
          <input type="checkbox" id="perm-strict-mode" ${draft.permissions.strict_mode ? "checked" : ""} />
          <span><strong>Strict Mode</strong> — Hard-block command execution if OS-level sandbox is unavailable (<code>none</code>)</span>
        </label>
        <label style="display:flex;align-items:center;gap:8px;cursor:pointer;font-size:13px">
          <input type="checkbox" id="perm-allow-network" ${draft.permissions.allow_network ? "checked" : ""} />
          <span>Allow network commands (<code>curl</code>, <code>git push</code>, etc.) in <code>workspace-write</code> mode</span>
        </label>
        <div style="font-size:11.5px;color:var(--text-muted)">Anti-self-escalation guards always block writes to <code>.git/hooks</code>, <code>.git/*</code>, <code>.thermal/*</code>, and host config/secret stores.</div>
      </div>

      <div class="settings-card">
        <div class="section-label">Explicit Deny &amp; Ask Rules (Higher Precedence than Allow)</div>
        <div class="field-row-2">
          <div class="field-group">
            <label class="field-label">Deny Prefixes (Always Block)</label>
            <div class="allowlist-chips">${denyChips || `<span style="font-size:11.5px;color:var(--text-muted)">None</span>`}</div>
            <div style="display:flex;gap:6px">
              <input class="field-input" id="new-deny-cmd" placeholder="e.g. rm, git push --force…" />
              <button type="button" class="btn btn-ghost btn-sm" id="btn-add-deny">Add</button>
            </div>
          </div>
          <div class="field-group">
            <label class="field-label">Ask Prefixes (Fail-Closed Headless)</label>
            <div class="allowlist-chips">${askChips || `<span style="font-size:11.5px;color:var(--text-muted)">None</span>`}</div>
            <div style="display:flex;gap:6px">
              <input class="field-input" id="new-ask-cmd" placeholder="e.g. npm publish, git push…" />
              <button type="button" class="btn btn-ghost btn-sm" id="btn-add-ask">Add</button>
            </div>
          </div>
        </div>
      </div>

      <div class="settings-card">
        <div class="section-label">Command Allowlist (Executing Phase)</div>
        <div class="workflow-desc">Only commands matching these prefixes may run via <code>run_cmd</code>. Direct <code>argv</code> spawn blocks shell chaining and Windows <code>%VAR%</code>/<code>^</code> bypasses.</div>
        <div class="allowlist-chips">${chips}</div>
        <div style="display:flex;gap:8px">
          <input class="field-input" id="new-allow-cmd" placeholder="Add allowed command prefix (e.g. cargo test, pytest)…" />
          <button type="button" class="btn btn-ghost" id="btn-add-allow">Add</button>
        </div>
      </div>

      <div class="settings-card">
        <div class="section-label">Circuit Breaker &amp; Safety Gates</div>
        <div class="field-row-2">
          <div class="field-group">
            <label class="field-label">Max Iterations per Run</label>
            <input class="field-input" type="number" min="2" max="200" id="perm-max-iter" value="${draft.permissions.max_iterations}" />
          </div>
          <div class="field-group">
            <label class="field-label">Max Plan Rejections</label>
            <input class="field-input" type="number" min="1" max="20" id="perm-max-rej" value="${draft.permissions.max_plan_rejections}" />
          </div>
        </div>
        <label style="display:flex;align-items:center;gap:8px;cursor:pointer;font-size:13px">
          <input type="checkbox" id="perm-auto-rollback" ${draft.permissions.auto_rollback ? "checked" : ""} />
          <span>Auto-preserve Git diff artifact &amp; enable clean rollback on circuit-breaker halt</span>
        </label>
      </div>
    `;
  } else if (tab === "workspace") {
    const recents = (config?.recent_workspaces ?? [])
      .map(
        (wp) =>
          `<button type="button" class="popover-item" data-pick-recent="${escapeHtml(wp)}"><span class="popover-cmd">${escapeHtml(wp)}</span><span class="popover-desc">Switch</span></button>`
      )
      .join("");

    bodyHtml = `
      <div class="settings-card">
        <div class="section-label">${isTrial && !localEngineStatus?.connected ? "Active Browser Workspace (Local Folder or Starter VFS)" : "Active Local Workspace"}</div>
        <div style="display:flex;gap:8px">
          <input class="field-input" id="ws-path-input" value="${escapeHtml(draft.workspacePath)}" placeholder="${isTrial ? "vfs://starter-calc or click Open Local Folder…" : "C:/path/to/project"}" />
          <button type="button" class="btn btn-ghost" id="btn-ws-browse">${isTrial && !localEngineStatus?.connected ? "Open Local Folder…" : "Browse…"}</button>
          <button type="button" class="btn btn-primary" id="btn-ws-apply">Open</button>
        </div>
        ${
          isTrial && !localEngineStatus?.connected
            ? `<div style="font-size:12px;color:var(--text-muted)">In Chromium browsers, <strong>Open Local Folder</strong> grants direct read/write access (with snapshot rollback) to any local folder. Or switch back to <code>vfs://starter-calc</code> anytime.</div>`
            : ""
        }
        ${
          workspace
            ? `<div style="font-size:12px;color:var(--text-secondary);display:flex;gap:12px;flex-wrap:wrap">
                <span>Exists: <strong>${workspace.exists ? "Yes" : "No"}</strong></span>
                <span>Snapshot/Git: <strong>${workspace.is_git_repo ? "Yes" : "No"}</strong></span>
                ${workspace.branch ? `<span>Mode/Branch: <code>${escapeHtml(workspace.branch)}</code></span>` : ""}
                <span>Status: <strong>${workspace.is_clean ? "Clean" : "Modified"}</strong></span>
              </div>`
            : ""
        }
      </div>

      ${
        isTrial
          ? `<div class="settings-card">
              <div class="section-label">Connect Local Engine (Native Shell &amp; Git)</div>
              <div class="workflow-desc">Running local <code>thermal</code>? Connect this online workbench directly to your local <code>thermal-core</code> server to unlock native shell commands, real Git commits/rollbacks, and unrestricted local API routing.</div>
              <div style="display:flex;gap:8px">
                <input class="field-input" id="local-engine-url" value="${escapeHtml(localEngineUrlDraft ?? localEngineStatus?.url ?? "http://127.0.0.1:7788")}" placeholder="http://127.0.0.1:7788" ${localEngineStatus?.connected ? "disabled" : ""} />
                ${
                  localEngineStatus?.connected
                    ? `<button type="button" class="btn btn-danger" id="btn-local-disconnect">Disconnect</button>`
                    : `<button type="button" class="btn btn-emerald" id="btn-local-connect" ${localEngineConnecting ? "disabled" : ""}>${localEngineConnecting ? "Connecting…" : "Connect"}</button>`
                }
              </div>
              ${
                localEngineStatus?.connected
                  ? `<div class="test-result ok">${CHECK_ICON_SVG} Connected to local thermal-core (${escapeHtml(localEngineStatus.version || "local")}) at ${escapeHtml(localEngineStatus.url)}</div>`
                  : localEngineStatus?.error
                    ? `<div class="test-result err">${ERROR_ICON_SVG} ${escapeHtml(localEngineStatus.error)}</div>`
                    : ""
              }
            </div>`
          : ""
      }

      ${
        recents
          ? `<div class="settings-card">
              <div class="section-label">Recent Workspaces</div>
              <div>${recents}</div>
            </div>`
          : ""
      }
    `;
  } else {
    bodyHtml = `
      <div class="settings-card">
        <div class="section-label">Planner &amp; Execution Defaults</div>
        <div class="field-group">
          <label class="field-label">Default Planner Tier</label>
          <select class="field-select" id="gen-planner-tier">
            <option value="L2" ${draft.plannerTier === "L2" ? "selected" : ""}>Tier L2 (Recommended — minimizes plan churn)</option>
            <option value="L1" ${draft.plannerTier === "L1" ? "selected" : ""}>Tier L1 (Fast / Benchmark)</option>
          </select>
        </div>
        ${
          isTrial
            ? `<label style="display:flex;align-items:center;gap:8px;cursor:pointer;font-size:13px">
                <input type="checkbox" id="gen-mock-mode" ${draft.mockMode ? "checked" : ""} />
                <span>Offline Demo Mode (zero API key simulation in browser VFS)</span>
              </label>
              <div style="font-size:12px;color:var(--text-muted)">API keys in Web Trial stay strictly in browser <code>sessionStorage</code> and call your configured endpoint directly.</div>`
            : `<div style="font-size:12px;color:var(--text-muted)">Settings are stored outside your Git repository at <code>${escapeHtml(config?.config_path ?? "OS user config dir")}</code>. API keys are masked on read.</div>`
        }
      </div>

      <div class="settings-card">
        <div class="section-label">Keyboard Shortcuts</div>
        <div style="display:grid;grid-template-columns:1fr auto;gap:8px;font-size:12.5px;color:var(--text-secondary)">
          <span>Command Palette</span><span class="kbd">Ctrl / ⌘ K</span>
          <span>Toggle Left Sidebar</span><span class="kbd">Ctrl / ⌘ B</span>
          <span>Toggle Right Inspector Drawer</span><span class="kbd">Ctrl / ⌘ I</span>
          <span>Send Message</span><span class="kbd">Enter</span>
          <span>New Line in Composer</span><span class="kbd">Shift + Enter</span>
        </div>
      </div>
    `;
  }

  return `
    <div class="modal-backdrop" id="settings-backdrop">
      <div class="settings-modal" role="dialog" aria-modal="true" aria-label="Settings">
        <nav class="settings-nav">
          <div class="settings-nav-title">Settings</div>
          <button type="button" class="settings-nav-btn ${tab === "models" ? "active" : ""}" data-settings-tab="models">Models &amp; Providers</button>
          <button type="button" class="settings-nav-btn ${tab === "permissions" ? "active" : ""}" data-settings-tab="permissions">Permissions &amp; Gates</button>
          <button type="button" class="settings-nav-btn ${tab === "workspace" ? "active" : ""}" data-settings-tab="workspace">Workspace</button>
          <button type="button" class="settings-nav-btn ${tab === "general" ? "active" : ""}" data-settings-tab="general">General</button>
        </nav>
        <div class="settings-main">
          <div class="settings-head">
            <h3>${
              tab === "models"
                ? "Models & Providers"
                : tab === "permissions"
                  ? "Permissions & Gates"
                  : tab === "workspace"
                    ? "Workspace"
                    : "General"
            }</h3>
            <button type="button" class="icon-btn" id="btn-close-settings" title="Close">${CLOSE_ICON_SVG}</button>
          </div>
          <div class="settings-content">${bodyHtml}</div>
          <div class="settings-footer">
            <span class="settings-footer-path" title="${escapeHtml(config?.config_path ?? "")}">${escapeHtml(config?.config_path ?? "")}</span>
            <div class="settings-footer-actions">
              <button type="button" class="btn btn-ghost" id="btn-cancel-settings">Cancel</button>
              <button type="button" class="btn btn-primary" id="btn-save-settings" ${saving ? "disabled" : ""}>${saving ? "Saving…" : "Save Changes"}</button>
            </div>
          </div>
        </div>
      </div>
    </div>
  `;
}
