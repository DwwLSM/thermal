import type {
  ConfigTestReply,
  EndpointCompat,
  MaskedEndpointConfig,
  MaskedProviderProfile,
  MaskedUserConfig,
  PermissionsConfig,
} from "../types";
import { WEBGPU_DEFAULT_MODEL, WEBGPU_PROVIDER_ID } from "./webllm_engine";
import {
  THERMAL_Q4_DEFAULT_BASE_URL,
  THERMAL_Q4_DEFAULT_MODEL,
  THERMAL_Q4_PROVIDER_ID,
} from "./thermal_q4_engine";

export interface StoredEndpoint {
  provider_id: string;
  preset: string;
  base_url: string;
  api_key: string;
  model: string;
  timeout_ms: number;
  compat: EndpointCompat;
}

export interface StoredProviderProfile {
  id: string;
  name: string;
  preset: string;
  base_url: string;
  api_key_env: string;
  api_key: string;
  models: string[];
  timeout_ms: number;
  compat: EndpointCompat;
}

export interface BrowserTrialSettings {
  providers: StoredProviderProfile[];
  intent_provider_id: string;
  intent_model: string;
  l1_provider_id: string;
  l1_model: string;
  l2_provider_id: string;
  l2_model: string;
  planner_tier: "L1" | "L2";
  permissions: PermissionsConfig;
  mock_mode: boolean;
  local_engine_url: string;
}

export interface ChatMessageParam {
  role: "system" | "developer" | "user" | "assistant" | "tool";
  content: string | null;
  tool_call_id?: string;
  tool_calls?: OpenAiToolCall[];
}

export interface OpenAiToolCall {
  id: string;
  type: "function";
  function: {
    name: string;
    arguments: string;
  };
}

export interface ChatCompletionResult {
  ok: boolean;
  http_status: number;
  latency_ms: number;
  content: string;
  reasoning: string;
  tool_calls: OpenAiToolCall[];
  tokens_in: number;
  tokens_out: number;
  error?: string;
  cors_suspected?: boolean;
}

const CONFIG_STORAGE_KEY = "thermal_web_config_v2";
const SECRETS_SESSION_KEY = "thermal_web_secrets_v2";

export function maskSecret(secret: string): string {
  if (!secret) return "";
  if (secret.length <= 6) return "****";
  return `${secret.slice(0, 3)}****${secret.slice(-4)}`;
}

export function createBuiltInWebGpuProvider(): StoredProviderProfile {
  return {
    id: WEBGPU_PROVIDER_ID,
    name: "Browser WebGPU",
    preset: "webgpu",
    base_url: "webgpu://local",
    api_key_env: "On-device WebGPU (No API key required)",
    api_key: "",
    models: [WEBGPU_DEFAULT_MODEL],
    timeout_ms: 120000,
    compat: {
      supports_developer_role: false,
      max_tokens_field: "max_tokens",
      thinking_format: "think_tags",
    },
  };
}

export function createBuiltInThermalQ4Provider(): StoredProviderProfile {
  return {
    id: THERMAL_Q4_PROVIDER_ID,
    name: "Thermal-Q4 (Qwen4-35B)",
    preset: "thermal-q4",
    base_url: THERMAL_Q4_DEFAULT_BASE_URL,
    api_key_env: "On-device WebGPU · C++23/WASM (No API key required)",
    api_key: "",
    models: [THERMAL_Q4_DEFAULT_MODEL],
    timeout_ms: 300000,
    compat: {
      supports_developer_role: false,
      max_tokens_field: "max_tokens",
      thinking_format: "think_tags",
    },
  };
}

export function defaultTrialSettings(): BrowserTrialSettings {
  return {
    providers: [
      createBuiltInWebGpuProvider(),
      createBuiltInThermalQ4Provider(),
      {
        id: "openrouter",
        name: "OpenRouter",
        preset: "openrouter",
        base_url: "https://openrouter.ai/api/v1",
        api_key_env: "sessionStorage",
        api_key: "",
        models: ["deepseek/deepseek-chat-v3-0324", "anthropic/claude-3.7-sonnet", "openai/gpt-4o-mini"],
        timeout_ms: 60000,
        compat: {
          supports_developer_role: true,
          max_tokens_field: "max_tokens",
          thinking_format: "reasoning_content",
        },
      },
      {
        id: "deepseek",
        name: "DeepSeek",
        preset: "deepseek",
        base_url: "https://api.deepseek.com/v1",
        api_key_env: "sessionStorage",
        api_key: "",
        models: ["deepseek-chat", "deepseek-reasoner"],
        timeout_ms: 60000,
        compat: {
          supports_developer_role: false,
          max_tokens_field: "max_tokens",
          thinking_format: "reasoning_content",
        },
      },
    ],
    intent_provider_id: WEBGPU_PROVIDER_ID,
    intent_model: WEBGPU_DEFAULT_MODEL,
    l1_provider_id: WEBGPU_PROVIDER_ID,
    l1_model: WEBGPU_DEFAULT_MODEL,
    l2_provider_id: WEBGPU_PROVIDER_ID,
    l2_model: WEBGPU_DEFAULT_MODEL,
    planner_tier: "L2",
    permissions: {
      executing_allowlist: ["node", "npm test", "test", "check", "php", "git status", "git diff", "ls"],
      deny_patterns: [],
      ask_patterns: [],
      execution_mode: "workspace-write",
      strict_mode: false,
      allow_network: false,
      max_iterations: 24,
      max_plan_rejections: 3,
      auto_rollback: true,
    },
    // Real execution by default (WebGPU or external API); offline mock demo is strictly optional.
    mock_mode: false,
    local_engine_url: "http://127.0.0.1:7788",
  };
}

function loadSessionSecrets(): Record<string, string> {
  try {
    const raw = window.sessionStorage.getItem(SECRETS_SESSION_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    const out: Record<string, string> = {};
    for (const [k, v] of Object.entries(parsed)) {
      if (typeof v === "string") out[k] = v;
    }
    return out;
  } catch {
    return {};
  }
}

function saveSessionSecrets(providers: StoredProviderProfile[]): void {
  try {
    const map: Record<string, string> = {};
    for (const p of providers) {
      if (p.api_key.trim()) map[p.id] = p.api_key.trim();
    }
    window.sessionStorage.setItem(SECRETS_SESSION_KEY, JSON.stringify(map));
  } catch {
    // Ignore storage errors
  }
}

export function loadTrialSettings(): BrowserTrialSettings {
  const fallback = defaultTrialSettings();
  const secrets = loadSessionSecrets();
  try {
    const raw = window.localStorage.getItem(CONFIG_STORAGE_KEY);
    if (!raw) {
      // Attach any session secrets onto default providers
      for (const p of fallback.providers) {
        if (secrets[p.id]) p.api_key = secrets[p.id]!;
      }
      return fallback;
    }
    const parsed = JSON.parse(raw) as Partial<BrowserTrialSettings>;
    const loadedProviders: StoredProviderProfile[] = Array.isArray(parsed.providers)
      ? parsed.providers.map((p) => ({
          id: String(p.id || "custom"),
          name: String(p.name || p.id || "Provider"),
          preset: String(p.preset || "custom"),
          base_url: String(p.base_url || ""),
          api_key_env: String(p.api_key_env || "sessionStorage"),
          api_key: secrets[String(p.id)] ?? "",
          models: Array.isArray(p.models) && p.models.length > 0 ? p.models.map(String) : ["custom-model"],
          timeout_ms: Number(p.timeout_ms) || 60000,
          compat: {
            supports_developer_role: Boolean(p.compat?.supports_developer_role),
            max_tokens_field: String(p.compat?.max_tokens_field || "max_tokens"),
            thinking_format: String(p.compat?.thinking_format || "none"),
          },
        }))
      : [...fallback.providers];

    // Guarantee built-in Browser WebGPU & Thermal-Q4 providers are always available
    if (!loadedProviders.some((p) => p.id === THERMAL_Q4_PROVIDER_ID)) {
      loadedProviders.unshift(createBuiltInThermalQ4Provider());
    }
    if (!loadedProviders.some((p) => p.id === WEBGPU_PROVIDER_ID)) {
      loadedProviders.unshift(createBuiltInWebGpuProvider());
    }

    return {
      providers: loadedProviders,
      intent_provider_id: parsed.intent_provider_id ?? fallback.intent_provider_id,
      intent_model: parsed.intent_model || fallback.intent_model,
      l1_provider_id: parsed.l1_provider_id ?? fallback.l1_provider_id,
      l1_model: parsed.l1_model || fallback.l1_model,
      l2_provider_id: parsed.l2_provider_id ?? fallback.l2_provider_id,
      l2_model: parsed.l2_model || fallback.l2_model,
      planner_tier: parsed.planner_tier === "L1" ? "L1" : "L2",
      permissions: {
        executing_allowlist:
          Array.isArray(parsed.permissions?.executing_allowlist) &&
          parsed.permissions!.executing_allowlist.length > 0
            ? parsed.permissions!.executing_allowlist.map(String)
            : [...fallback.permissions.executing_allowlist],
        deny_patterns: Array.isArray(parsed.permissions?.deny_patterns)
          ? parsed.permissions!.deny_patterns.map(String)
          : [],
        ask_patterns: Array.isArray(parsed.permissions?.ask_patterns)
          ? parsed.permissions!.ask_patterns.map(String)
          : [],
        execution_mode:
          parsed.permissions?.execution_mode === "read-only" ||
          parsed.permissions?.execution_mode === "danger-full-access"
            ? parsed.permissions.execution_mode
            : "workspace-write",
        strict_mode: Boolean(parsed.permissions?.strict_mode),
        allow_network: Boolean(parsed.permissions?.allow_network),
        max_iterations: Number(parsed.permissions?.max_iterations) || fallback.permissions.max_iterations,
        max_plan_rejections:
          Number(parsed.permissions?.max_plan_rejections) || fallback.permissions.max_plan_rejections,
        auto_rollback:
          typeof parsed.permissions?.auto_rollback === "boolean"
            ? parsed.permissions.auto_rollback
            : fallback.permissions.auto_rollback,
      },
      mock_mode: typeof parsed.mock_mode === "boolean" ? parsed.mock_mode : false,
      local_engine_url:
        typeof parsed.local_engine_url === "string" && parsed.local_engine_url.trim()
          ? parsed.local_engine_url.trim()
          : fallback.local_engine_url,
    };
  } catch {
    return fallback;
  }
}

export function saveTrialSettings(s: BrowserTrialSettings): void {
  saveSessionSecrets(s.providers);
  try {
    // Strip plaintext api_key before persisting non-secret config in localStorage
    const stripped = {
      ...s,
      providers: s.providers.map((p) => ({ ...p, api_key: "" })),
    };
    window.localStorage.setItem(CONFIG_STORAGE_KEY, JSON.stringify(stripped));
  } catch {
    // Ignore storage quota errors
  }
}

export function resolveRoleEndpoint(
  s: BrowserTrialSettings,
  role: "intent" | "l1" | "l2"
): StoredEndpoint {
  const providerId =
    role === "intent"
      ? s.intent_provider_id
      : role === "l1"
        ? s.l1_provider_id
        : s.l2_provider_id;
  const modelOverride =
    role === "intent" ? s.intent_model : role === "l1" ? s.l1_model : s.l2_model;

  const prov =
    s.providers.find((p) => p.id === providerId) ??
    s.providers.find((p) => p.id === WEBGPU_PROVIDER_ID) ??
    s.providers[0] ??
    createBuiltInWebGpuProvider();

  return {
    provider_id: prov.id,
    preset: prov.preset,
    base_url: prov.base_url,
    api_key: prov.api_key,
    model: modelOverride || prov.models[0] || WEBGPU_DEFAULT_MODEL,
    timeout_ms: prov.timeout_ms,
    compat: { ...prov.compat },
  };
}

export function toMaskedUserConfig(
  s: BrowserTrialSettings,
  workspacePath: string,
  recent: string[]
): MaskedUserConfig {
  const maskEp = (ep: StoredEndpoint): MaskedEndpointConfig => {
    const isWebGpu =
      ep.provider_id === WEBGPU_PROVIDER_ID ||
      ep.preset === "webgpu" ||
      ep.provider_id === THERMAL_Q4_PROVIDER_ID ||
      ep.preset === "thermal-q4";
    const hasKey = isWebGpu || ep.api_key.trim().length > 0;
    return {
      base_url: ep.base_url,
      api_key_env: isWebGpu ? "WebGPU (on-device)" : "sessionStorage (browser only)",
      has_api_key: hasKey,
      api_key_source: hasKey ? "config" : "none",
      api_key_masked: isWebGpu ? "WebGPU local" : maskSecret(ep.api_key.trim()),
      model: ep.model,
      timeout_ms: ep.timeout_ms,
      compat: { ...ep.compat },
    };
  };

  const maskedProviders: MaskedProviderProfile[] = s.providers.map((p) => {
    const isWebGpu =
      p.id === WEBGPU_PROVIDER_ID ||
      p.preset === "webgpu" ||
      p.id === THERMAL_Q4_PROVIDER_ID ||
      p.preset === "thermal-q4";
    const hasKey = isWebGpu || p.api_key.trim().length > 0;
    return {
      id: p.id,
      name: p.name,
      preset: p.preset,
      base_url: p.base_url,
      api_key_env: p.api_key_env,
      has_api_key: hasKey,
      api_key_source: hasKey ? "config" : "none",
      api_key_masked: isWebGpu ? "WebGPU local" : maskSecret(p.api_key.trim()),
      models: [...p.models],
      timeout_ms: p.timeout_ms,
      compat: { ...p.compat },
    };
  });

  return {
    config_path: "Browser IndexedDB + sessionStorage (keys never leave your browser)",
    intent: maskEp(resolveRoleEndpoint(s, "intent")),
    l1: maskEp(resolveRoleEndpoint(s, "l1")),
    l2: maskEp(resolveRoleEndpoint(s, "l2")),
    providers: maskedProviders,
    intent_provider_id: s.intent_provider_id,
    l1_provider_id: s.l1_provider_id,
    l2_provider_id: s.l2_provider_id,
    permissions: {
      ...s.permissions,
      executing_allowlist: [...s.permissions.executing_allowlist],
      deny_patterns: [...(s.permissions.deny_patterns ?? [])],
      ask_patterns: [...(s.permissions.ask_patterns ?? [])],
    },
    sandbox: {
      level: "partial",
      backend: "browser-web-worker",
      os: "browser",
      process_tree_kill: true,
      env_scrubbing: true,
      network_isolated: false,
      filesystem_confined: true,
      detail: "Browser sandboxed Web Worker + VFS/FileSystemAccess isolation + IndexedDB Web Crypto vault",
    },
    planner_tier: s.planner_tier,
    workspace_path: workspacePath,
    recent_workspaces: recent,
    mock_mode: s.mock_mode,
  };
}

function buildEndpointUrl(baseUrl: string): string {
  const clean = baseUrl.trim().replace(/\/+$/, "");
  if (clean.endsWith("/chat/completions")) return clean;
  return `${clean}/chat/completions`;
}

function extractThinkTags(raw: string): { content: string; reasoning: string } {
  let content = raw;
  const thoughts: string[] = [];
  content = content.replace(/<think>([\s\S]*?)<\/think>/gi, (_, inner: string) => {
    const trimmed = inner.trim();
    if (trimmed) thoughts.push(trimmed);
    return "";
  });
  return { content: content.trim(), reasoning: thoughts.join("\n") };
}

export async function callBrowserOpenAi(
  ep: StoredEndpoint,
  messages: ChatMessageParam[],
  options: {
    tools?: Record<string, unknown>[];
    maxTokens?: number;
    temperature?: number;
    stream?: boolean;
    signal?: AbortSignal;
    onTextDelta?: (delta: string) => void;
    onReasoningDelta?: (delta: string) => void;
  } = {}
): Promise<ChatCompletionResult> {
  const started = performance.now();
  const url = buildEndpointUrl(ep.base_url);

  const normalizedMessages = messages.map((m) => {
    const role =
      m.role === "system" && ep.compat.supports_developer_role ? "developer" : m.role;
    const out: Record<string, unknown> = { role, content: m.content };
    if (m.tool_call_id) out.tool_call_id = m.tool_call_id;
    if (m.tool_calls && m.tool_calls.length > 0) out.tool_calls = m.tool_calls;
    return out;
  });

  const wantStream = Boolean(options.stream && (options.onTextDelta || options.onReasoningDelta));
  const body: Record<string, unknown> = {
    model: ep.model,
    messages: normalizedMessages,
    temperature: options.temperature ?? 0.2,
  };
  const maxTokensField = ep.compat.max_tokens_field?.trim() || "max_tokens";
  body[maxTokensField] = options.maxTokens ?? 1800;
  if (options.tools && options.tools.length > 0) {
    body.tools = options.tools;
    body.tool_choice = "auto";
  }
  if (wantStream) {
    body.stream = true;
    body.stream_options = { include_usage: true };
  }

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  if (ep.api_key.trim()) {
    headers.Authorization = `Bearer ${ep.api_key.trim()}`;
  }

  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), ep.timeout_ms || 60000);
  const onExternalAbort = () => controller.abort();
  options.signal?.addEventListener("abort", onExternalAbort);

  try {
    const res = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    const contentType = res.headers.get("content-type") ?? "";

    if (!res.ok) {
      const rawText = await res.text();
      let detail = rawText.slice(0, 320);
      try {
        const parsedErr = JSON.parse(rawText) as { error?: { message?: string } };
        if (parsedErr.error?.message) detail = parsedErr.error.message;
      } catch {
        // Keep raw slice
      }
      return {
        ok: false,
        http_status: res.status,
        latency_ms: Math.round(performance.now() - started),
        content: "",
        reasoning: "",
        tool_calls: [],
        tokens_in: 0,
        tokens_out: 0,
        error: `HTTP ${res.status}: ${detail}`,
      };
    }

    // Handle SSE streaming response
    if (wantStream && res.body && contentType.includes("text/event-stream")) {
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let sseBuf = "";
      let content = "";
      let reasoning = "";
      let tokensIn = 0;
      let tokensOut = 0;
      const callsByIdx = new Map<number, OpenAiToolCall>();

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        sseBuf += decoder.decode(value, { stream: true });
        const lines = sseBuf.split(/\r?\n/);
        sseBuf = lines.pop() ?? "";

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (!payload || payload === "[DONE]") continue;
          try {
            const chunk = JSON.parse(payload) as {
              choices?: Array<{
                delta?: {
                  content?: string | null;
                  reasoning_content?: string | null;
                  tool_calls?: Array<{
                    index?: number;
                    id?: string;
                    function?: { name?: string; arguments?: string };
                  }>;
                };
              }>;
              usage?: { prompt_tokens?: number; completion_tokens?: number };
            };
            if (chunk.usage) {
              tokensIn = chunk.usage.prompt_tokens ?? tokensIn;
              tokensOut = chunk.usage.completion_tokens ?? tokensOut;
            }
            const delta = chunk.choices?.[0]?.delta;
            if (!delta) continue;
            if (typeof delta.reasoning_content === "string" && delta.reasoning_content) {
              reasoning += delta.reasoning_content;
              options.onReasoningDelta?.(delta.reasoning_content);
            }
            if (typeof delta.content === "string" && delta.content) {
              content += delta.content;
              options.onTextDelta?.(delta.content);
            }
            if (Array.isArray(delta.tool_calls)) {
              for (const tc of delta.tool_calls) {
                const idx = tc.index ?? 0;
                const prev = callsByIdx.get(idx) ?? {
                  id: tc.id || `call_${Date.now()}_${idx}`,
                  type: "function" as const,
                  function: { name: "", arguments: "" },
                };
                if (tc.id) prev.id = tc.id;
                if (tc.function?.name) prev.function.name += tc.function.name;
                if (tc.function?.arguments) prev.function.arguments += tc.function.arguments;
                callsByIdx.set(idx, prev);
              }
            }
          } catch {
            // Ignore malformed SSE chunks
          }
        }
      }

      if (ep.compat.thinking_format === "think_tags" || content.includes("<think>")) {
        const split = extractThinkTags(content);
        content = split.content;
        if (split.reasoning) {
          reasoning = reasoning ? `${reasoning}\n${split.reasoning}` : split.reasoning;
        }
      }

      return {
        ok: true,
        http_status: res.status,
        latency_ms: Math.round(performance.now() - started),
        content,
        reasoning,
        tool_calls: [...callsByIdx.values()].filter((c) => c.function.name),
        tokens_in: tokensIn,
        tokens_out: tokensOut,
      };
    }

    // Standard JSON completion response
    const rawText = await res.text();
    const latency = Math.round(performance.now() - started);
    const parsed = JSON.parse(rawText) as {
      choices?: Array<{
        message?: {
          content?: string | null;
          reasoning_content?: string;
          tool_calls?: OpenAiToolCall[];
        };
      }>;
      usage?: { prompt_tokens?: number; completion_tokens?: number };
    };

    const msg = parsed.choices?.[0]?.message;
    const rawContent = typeof msg?.content === "string" ? msg.content : "";
    let reasoning = typeof msg?.reasoning_content === "string" ? msg.reasoning_content : "";
    let content = rawContent;

    if (ep.compat.thinking_format === "think_tags" || rawContent.includes("<think>")) {
      const split = extractThinkTags(rawContent);
      content = split.content;
      if (split.reasoning) {
        reasoning = reasoning ? `${reasoning}\n${split.reasoning}` : split.reasoning;
      }
    }

    return {
      ok: true,
      http_status: res.status,
      latency_ms: latency,
      content,
      reasoning,
      tool_calls: Array.isArray(msg?.tool_calls) ? msg.tool_calls : [],
      tokens_in: parsed.usage?.prompt_tokens ?? 0,
      tokens_out: parsed.usage?.completion_tokens ?? 0,
    };
  } catch (err) {
    const latency = Math.round(performance.now() - started);
    const isAbort = err instanceof DOMException && err.name === "AbortError";
    const errMsg = options.signal?.aborted
      ? "Stopped by user."
      : isAbort
        ? `Request timed out after ${ep.timeout_ms}ms.`
        : `Browser request blocked (likely CORS or network error). Direct browser calls require the provider to allow cross-origin requests from ${window.location.origin}. Use a CORS-enabled OpenAI-compatible endpoint (e.g. OpenRouter, local Ollama with OLLAMA_ORIGINS=*), switch to the built-in Browser WebGPU model, or connect Local Engine (http://127.0.0.1:7788).`;
    return {
      ok: false,
      http_status: 0,
      latency_ms: latency,
      content: "",
      reasoning: "",
      tool_calls: [],
      tokens_in: 0,
      tokens_out: 0,
      error: errMsg,
      cors_suspected: !isAbort,
    };
  } finally {
    window.clearTimeout(timer);
    options.signal?.removeEventListener("abort", onExternalAbort);
  }
}

export async function testBrowserEndpoint(ep: StoredEndpoint): Promise<ConfigTestReply> {
  if (!ep.base_url.trim()) {
    return {
      ok: false,
      http_status: 0,
      latency_ms: 0,
      model: ep.model,
      base_url: ep.base_url,
      error: "Base URL is required",
    };
  }
  const res = await callBrowserOpenAi(
    ep,
    [{ role: "user", content: "Reply with the single word OK." }],
    { maxTokens: 16, temperature: 0 }
  );
  return {
    ok: res.ok,
    http_status: res.http_status,
    latency_ms: res.latency_ms,
    model: ep.model,
    base_url: ep.base_url,
    reply_preview: res.ok ? res.content.slice(0, 80) : undefined,
    error: res.error,
  };
}
