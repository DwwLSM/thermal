import type { ConfigTestReply, EndpointCompat, MaskedUserConfig } from "../types";

export interface StoredEndpoint {
  base_url: string;
  api_key: string;
  model: string;
  timeout_ms: number;
  compat: EndpointCompat;
}

export interface BrowserTrialSettings {
  l1: StoredEndpoint;
  l2: StoredEndpoint;
  planner_tier: "L1" | "L2";
  mock_mode: boolean;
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

const SESSION_KEY = "thermal_trial_config_v1";

export function maskSecret(secret: string): string {
  if (!secret) return "";
  if (secret.length <= 6) return "****";
  return `${secret.slice(0, 3)}****${secret.slice(-4)}`;
}

export function defaultTrialSettings(): BrowserTrialSettings {
  const compat: EndpointCompat = {
    supports_developer_role: false,
    max_tokens_field: "max_tokens",
    thinking_format: "none",
  };
  return {
    l1: {
      base_url: "https://api.openai.com/v1",
      api_key: "",
      model: "gpt-4o-mini",
      timeout_ms: 45000,
      compat: { ...compat },
    },
    l2: {
      base_url: "https://api.openai.com/v1",
      api_key: "",
      model: "gpt-4o",
      timeout_ms: 60000,
      compat: { ...compat },
    },
    planner_tier: "L2",
    // Start in Offline Demo Mode when no BYOK key is configured so visitors can try immediately
    mock_mode: true,
  };
}

export function loadTrialSettings(): BrowserTrialSettings {
  const fallback = defaultTrialSettings();
  try {
    const raw = window.sessionStorage.getItem(SESSION_KEY);
    if (!raw) return fallback;
    const parsed = JSON.parse(raw) as Partial<BrowserTrialSettings>;
    return {
      l1: {
        ...fallback.l1,
        ...(parsed.l1 ?? {}),
        compat: { ...fallback.l1.compat, ...(parsed.l1?.compat ?? {}) },
      },
      l2: {
        ...fallback.l2,
        ...(parsed.l2 ?? {}),
        compat: { ...fallback.l2.compat, ...(parsed.l2?.compat ?? {}) },
      },
      planner_tier: parsed.planner_tier === "L1" ? "L1" : "L2",
      mock_mode: typeof parsed.mock_mode === "boolean" ? parsed.mock_mode : fallback.mock_mode,
    };
  } catch {
    return fallback;
  }
}

export function saveTrialSettings(s: BrowserTrialSettings): void {
  try {
    window.sessionStorage.setItem(SESSION_KEY, JSON.stringify(s));
  } catch {
    // Ignore restricted storage environments.
  }
}

export function toMaskedUserConfig(
  s: BrowserTrialSettings,
  workspacePath: string,
  recent: string[]
): MaskedUserConfig {
  const maskEp = (ep: StoredEndpoint) => ({
    base_url: ep.base_url,
    api_key_env: "sessionStorage (browser only)",
    has_api_key: ep.api_key.trim().length > 0,
    api_key_source: (ep.api_key.trim().length > 0 ? "config" : "none") as "config" | "env" | "none",
    api_key_masked: maskSecret(ep.api_key.trim()),
    model: ep.model,
    timeout_ms: ep.timeout_ms,
    compat: { ...ep.compat },
  });

  return {
    config_path: "sessionStorage (browser-only · never sent to Thermal servers)",
    l1: maskEp(s.l1),
    l2: maskEp(s.l2),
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

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  if (ep.api_key.trim()) {
    headers.Authorization = `Bearer ${ep.api_key.trim()}`;
  }

  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), ep.timeout_ms || 45000);

  try {
    const res = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    const latency = Math.round(performance.now() - started);
    const rawText = await res.text();

    if (!res.ok) {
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
        latency_ms: latency,
        content: "",
        reasoning: "",
        tool_calls: [],
        tokens_in: 0,
        tokens_out: 0,
        error: `HTTP ${res.status}: ${detail}`,
      };
    }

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
    const corsHint = isAbort
      ? `Request timed out after ${ep.timeout_ms}ms.`
      : `Browser request blocked (likely CORS or network error). Direct browser calls require the provider to allow cross-origin requests from ${window.location.origin}. Use a CORS-enabled OpenAI-compatible endpoint (e.g. OpenRouter, Groq, or local Ollama with OLLAMA_ORIGINS=*), or download the local Thermal desktop binary which has no browser CORS restrictions.`;
    return {
      ok: false,
      http_status: 0,
      latency_ms: latency,
      content: "",
      reasoning: "",
      tool_calls: [],
      tokens_in: 0,
      tokens_out: 0,
      error: corsHint,
      cors_suspected: !isAbort,
    };
  } finally {
    window.clearTimeout(timer);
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
