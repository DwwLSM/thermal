import type { ChatCompletionResult, ChatMessageParam, OpenAiToolCall } from "./openai_browser";
import type { WebGpuStatus } from "../types";

export const WEBGPU_PROVIDER_ID = "browser-webgpu";
export const WEBGPU_DEFAULT_MODEL = "Qwen3.5-4B-q4f16_1-MLC";

interface WebLlmModule {
  CreateWebWorkerMLCEngine: typeof import("@mlc-ai/web-llm").CreateWebWorkerMLCEngine;
  hasModelInCache: typeof import("@mlc-ai/web-llm").hasModelInCache;
  functionCallingModelIds: typeof import("@mlc-ai/web-llm").functionCallingModelIds;
  prebuiltAppConfig: typeof import("@mlc-ai/web-llm").prebuiltAppConfig;
}

type MLCEngineInstance = Awaited<ReturnType<WebLlmModule["CreateWebWorkerMLCEngine"]>>;

function buildToolSystemInstruction(tools: Record<string, unknown>[]): string {
  const compact = tools.map((t) => {
    const fn = (t.function as Record<string, unknown> | undefined) ?? t;
    return {
      name: fn.name,
      description: fn.description,
      parameters: fn.parameters,
    };
  });
  return [
    "",
    "# Tools",
    "You may invoke tools by emitting one or more <tool_call> XML blocks containing valid JSON:",
    '<tool_call>{"name": "<tool_name>", "arguments": { ... }}</tool_call>',
    "Available tools:",
    "<tools>",
    JSON.stringify(compact),
    "</tools>",
    "When calling a tool, emit the <tool_call> block with exact argument names and wait for <tool_response>.",
  ].join("\n");
}

function parseToolCallsFromText(raw: string): { cleaned: string; toolCalls: OpenAiToolCall[] } {
  const toolCalls: OpenAiToolCall[] = [];
  let idx = 0;

  const tryPush = (jsonStr: string): boolean => {
    const trimmed = jsonStr.trim();
    if (!trimmed) return false;
    try {
      const parsed = JSON.parse(trimmed) as {
        name?: string;
        arguments?: unknown;
        parameters?: unknown;
      };
      if (typeof parsed.name !== "string" || !parsed.name.trim()) return false;
      const argsObj = parsed.arguments ?? parsed.parameters ?? {};
      const argsStr = typeof argsObj === "string" ? argsObj : JSON.stringify(argsObj);
      toolCalls.push({
        id: `webgpu_call_${Date.now()}_${++idx}`,
        type: "function",
        function: {
          name: parsed.name.trim(),
          arguments: argsStr,
        },
      });
      return true;
    } catch {
      return false;
    }
  };

  let cleaned = raw.replace(/<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/gi, (full, inner: string) => {
    return tryPush(inner) ? "" : full;
  });

  // Fallback: fenced ```tool_call or ```json blocks containing {"name": ..., "arguments": ...}
  if (toolCalls.length === 0) {
    cleaned = cleaned.replace(
      /```(?:tool_call|json)\s*\n([\s\S]*?)\n```/gi,
      (full, inner: string) => {
        return tryPush(inner) ? "" : full;
      }
    );
  }

  return { cleaned: cleaned.trim(), toolCalls };
}

class ThinkStreamSplitter {
  private inThink = false;
  private carry = "";
  private fullReasoning = "";
  private fullContent = "";

  feed(
    chunk: string,
    onText?: (delta: string) => void,
    onReasoning?: (delta: string) => void
  ): void {
    let buf = this.carry + chunk;
    this.carry = "";

    while (buf.length > 0) {
      if (this.inThink) {
        const closeIdx = buf.indexOf("</think>");
        if (closeIdx >= 0) {
          const rPart = buf.slice(0, closeIdx);
          if (rPart) {
            this.fullReasoning += rPart;
            onReasoning?.(rPart);
          }
          buf = buf.slice(closeIdx + "</think>".length);
          this.inThink = false;
          continue;
        }
        // Keep up to 8 chars if partial closing tag at tail
        const partial = buf.lastIndexOf("<");
        if (partial >= 0 && buf.length - partial < "</think>".length) {
          const safe = buf.slice(0, partial);
          if (safe) {
            this.fullReasoning += safe;
            onReasoning?.(safe);
          }
          this.carry = buf.slice(partial);
          return;
        }
        this.fullReasoning += buf;
        onReasoning?.(buf);
        return;
      } else {
        const openIdx = buf.indexOf("<think>");
        if (openIdx >= 0) {
          const tPart = buf.slice(0, openIdx);
          if (tPart) {
            this.fullContent += tPart;
            onText?.(tPart);
          }
          buf = buf.slice(openIdx + "<think>".length);
          this.inThink = true;
          continue;
        }
        const partial = buf.lastIndexOf("<");
        if (partial >= 0 && buf.length - partial < "<think>".length) {
          const safe = buf.slice(0, partial);
          if (safe) {
            this.fullContent += safe;
            onText?.(safe);
          }
          this.carry = buf.slice(partial);
          return;
        }
        this.fullContent += buf;
        onText?.(buf);
        return;
      }
    }
  }

  finish(onText?: (delta: string) => void, onReasoning?: (delta: string) => void): {
    content: string;
    reasoning: string;
  } {
    if (this.carry) {
      if (this.inThink) {
        this.fullReasoning += this.carry;
        onReasoning?.(this.carry);
      } else {
        this.fullContent += this.carry;
        onText?.(this.carry);
      }
      this.carry = "";
    }
    return {
      content: this.fullContent.trim(),
      reasoning: this.fullReasoning.trim(),
    };
  }
}

export class WebLlmBrowserEngine {
  private webllmMod: WebLlmModule | null = null;
  private engine: MLCEngineInstance | null = null;
  private worker: Worker | null = null;
  private loadingPromise: Promise<WebGpuStatus> | null = null;
  private listeners = new Set<(status: WebGpuStatus) => void>();

  private status: WebGpuStatus = {
    supported: false,
    state: "unloaded",
    modelId: WEBGPU_DEFAULT_MODEL,
    progress: 0,
    progressText: "Not loaded — click to download & compile (~2.4 GB cached locally)",
    cached: false,
  };

  constructor() {
    void this.probeSupport();
  }

  private notify(): void {
    const snap = this.getStatus();
    for (const cb of this.listeners) {
      cb(snap);
    }
  }

  getStatus(): WebGpuStatus {
    return { ...this.status };
  }

  subscribe(cb: (status: WebGpuStatus) => void): () => void {
    this.listeners.add(cb);
    cb(this.getStatus());
    return () => {
      this.listeners.delete(cb);
    };
  }

  private async importWebLlm(): Promise<WebLlmModule> {
    if (this.webllmMod) return this.webllmMod;
    if (import.meta.env.VITE_THERMAL_MODE !== "trial") {
      throw new Error("WebLLM is only available in the online web build.");
    }
    const mod = await import("@mlc-ai/web-llm");
    this.webllmMod = mod as unknown as WebLlmModule;
    return this.webllmMod;
  }

  async probeSupport(modelId = WEBGPU_DEFAULT_MODEL): Promise<WebGpuStatus> {
    const nav = typeof navigator !== "undefined" ? (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } }) : undefined;
    if (!nav?.gpu) {
      this.status = {
        ...this.status,
        supported: false,
        modelId,
        state: "unloaded",
        progressText:
          "WebGPU unavailable in this browser. Use Chromium/Edge/Chrome 113+ with hardware WebGPU, configure an external API provider, or connect Local Engine.",
      };
      this.notify();
      return this.getStatus();
    }

    try {
      const adapter = await nav.gpu.requestAdapter();
      if (!adapter) {
        this.status = {
          ...this.status,
          supported: false,
          modelId,
          state: "unloaded",
          progressText:
            "WebGPU API detected, but no compatible GPU adapter was found. Configure an external API provider or connect Local Engine.",
        };
        this.notify();
        return this.getStatus();
      }
      let cached = false;
      try {
        if (this.webllmMod) {
          cached = await this.webllmMod.hasModelInCache(modelId, this.webllmMod.prebuiltAppConfig);
        } else if (typeof caches !== "undefined") {
          const names = await caches.keys();
          cached = names.some((n) => n.toLowerCase().includes("webllm"));
        }
      } catch {
        cached = false;
      }
      this.status = {
        ...this.status,
        supported: true,
        modelId,
        cached,
        progressText:
          this.status.state === "ready"
            ? this.status.progressText
            : cached
              ? `${modelId} cached locally — click Load to initialize WebGPU shaders`
              : `Ready to load ${modelId} (~2.4 GB downloaded once & cached in browser)`,
      };
      this.notify();
    } catch {
      this.status = {
        ...this.status,
        supported: false,
        modelId,
        progressText: "Unable to initialize WebGPU adapter. Use an external API provider or Local Engine.",
      };
      this.notify();
    }
    return this.getStatus();
  }

  async loadModel(modelId = WEBGPU_DEFAULT_MODEL): Promise<WebGpuStatus> {
    if (this.status.state === "ready" && this.engine && this.status.modelId === modelId) {
      return this.getStatus();
    }
    if (this.loadingPromise) {
      return this.loadingPromise;
    }

    this.loadingPromise = (async () => {
      const probed = await this.probeSupport(modelId);
      if (!probed.supported) {
        this.status = {
          ...this.status,
          state: "error",
          error: probed.progressText,
        };
        this.notify();
        return this.getStatus();
      }

      this.status = {
        ...this.status,
        modelId,
        state: "loading",
        progress: 0.01,
        progressText: `Starting WebGPU worker for ${modelId}…`,
        error: undefined,
      };
      this.notify();

      try {
        const mod = await this.importWebLlm();
        if (this.engine) {
          await this.engine.reload(modelId);
        } else {
          if (this.worker) {
            this.worker.terminate();
            this.worker = null;
          }
          this.worker = new Worker(new URL("./webllm_worker.ts", import.meta.url), {
            type: "module",
          });
          this.engine = await mod.CreateWebWorkerMLCEngine(this.worker, modelId, {
            appConfig: mod.prebuiltAppConfig,
            initProgressCallback: (report) => {
              this.status = {
                ...this.status,
                state: "loading",
                modelId,
                progress: Math.max(0, Math.min(1, report.progress ?? 0)),
                progressText: report.text || `Loading ${modelId}…`,
              };
              this.notify();
            },
          });
        }

        let vendor = "";
        try {
          vendor = await this.engine.getGPUVendor();
        } catch {
          vendor = "";
        }

        this.status = {
          supported: true,
          adapterInfo: vendor || undefined,
          state: "ready",
          modelId,
          progress: 1,
          progressText: `${modelId} ready on WebGPU${vendor ? ` (${vendor})` : ""}`,
          cached: true,
          error: undefined,
        };
        this.notify();
        return this.getStatus();
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        this.status = {
          ...this.status,
          state: "error",
          error: `WebGPU load failed: ${msg}`,
          progressText: `Load failed: ${msg}`,
        };
        this.notify();
        return this.getStatus();
      } finally {
        this.loadingPromise = null;
      }
    })();

    return this.loadingPromise;
  }

  async unloadModel(): Promise<WebGpuStatus> {
    try {
      if (this.engine) {
        await this.engine.unload();
        this.engine = null;
      }
      if (this.worker) {
        this.worker.terminate();
        this.worker = null;
      }
    } catch {
      // Ignore cleanup errors
    }
    this.status = {
      ...this.status,
      state: "unloaded",
      progress: 0,
      progressText: "Unloaded from GPU memory — cached weights remain in browser storage",
      error: undefined,
    };
    this.notify();
    return this.getStatus();
  }

  interrupt(): void {
    try {
      this.engine?.interruptGenerate();
    } catch {
      // Ignore if idle
    }
  }

  isReadyFor(modelId: string): boolean {
    return this.status.state === "ready" && this.engine !== null && this.status.modelId === modelId;
  }

  async streamChatCompletion(
    modelId: string,
    messages: ChatMessageParam[],
    options: {
      tools?: Record<string, unknown>[];
      maxTokens?: number;
      temperature?: number;
      onTextDelta?: (delta: string) => void;
      onReasoningDelta?: (delta: string) => void;
    } = {}
  ): Promise<ChatCompletionResult> {
    const started = performance.now();
    if (!this.engine || this.status.state !== "ready") {
      return {
        ok: false,
        http_status: 0,
        latency_ms: 0,
        content: "",
        reasoning: "",
        tool_calls: [],
        tokens_in: 0,
        tokens_out: 0,
        error: `WebGPU model '${modelId}' is not loaded yet. Click "Load ${modelId} (WebGPU)" first or switch to an external API provider in Settings.`,
      };
    }
    if (this.status.modelId !== modelId) {
      const loaded = await this.loadModel(modelId);
      if (loaded.state !== "ready") {
        return {
          ok: false,
          http_status: 0,
          latency_ms: Math.round(performance.now() - started),
          content: "",
          reasoning: "",
          tool_calls: [],
          tokens_in: 0,
          tokens_out: 0,
          error: loaded.error || `Failed to load WebGPU model ${modelId}`,
        };
      }
    }

    const mod = await this.importWebLlm();
    const hasTools = Array.isArray(options.tools) && options.tools.length > 0;
    const nativeTools = hasTools && mod.functionCallingModelIds.includes(modelId);

    const formattedMessages: Array<{ role: "system" | "user" | "assistant" | "tool"; content: string; tool_call_id?: string }> = [];
    let systemInjected = false;
    const toolSuffix = hasTools && !nativeTools ? buildToolSystemInstruction(options.tools!) : "";

    for (const m of messages) {
      if (m.role === "system" || m.role === "developer") {
        const base = m.content ?? "";
        formattedMessages.push({
          role: "system",
          content: !systemInjected && toolSuffix ? `${base}\n${toolSuffix}` : base,
        });
        systemInjected = true;
      } else if (m.role === "tool") {
        if (nativeTools) {
          formattedMessages.push({
            role: "tool",
            content: m.content ?? "",
            tool_call_id: m.tool_call_id,
          });
        } else {
          formattedMessages.push({
            role: "user",
            content: `<tool_response>\n${m.content ?? ""}\n</tool_response>`,
          });
        }
      } else if (m.role === "assistant") {
        let text = m.content ?? "";
        if (!nativeTools && m.tool_calls && m.tool_calls.length > 0) {
          const serializedCalls = m.tool_calls
            .map((tc) => `<tool_call>{"name": ${JSON.stringify(tc.function.name)}, "arguments": ${tc.function.arguments || "{}"}}</tool_call>`)
            .join("\n");
          text = text ? `${text}\n${serializedCalls}` : serializedCalls;
        }
        formattedMessages.push({ role: "assistant", content: text || " " });
      } else {
        formattedMessages.push({ role: "user", content: m.content ?? "" });
      }
    }
    if (!systemInjected && toolSuffix) {
      formattedMessages.unshift({ role: "system", content: toolSuffix.trim() });
    }

    try {
      const req: Record<string, unknown> = {
        messages: formattedMessages,
        stream: true,
        stream_options: { include_usage: true },
        temperature: options.temperature ?? 0.25,
        max_tokens: options.maxTokens ?? 1600,
      };
      if (nativeTools && options.tools) {
        req.tools = options.tools;
        req.tool_choice = "auto";
      }

      const asyncIter = (await this.engine.chat.completions.create(
        req as unknown as Parameters<MLCEngineInstance["chat"]["completions"]["create"]>[0]
      )) as AsyncIterable<{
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
      }>;

      const splitter = new ThinkStreamSplitter();
      let extraReasoning = "";
      let tokensIn = 0;
      let tokensOut = 0;
      const nativeCallsByIdx = new Map<number, OpenAiToolCall>();

      for await (const chunk of asyncIter) {
        if (chunk.usage) {
          tokensIn = chunk.usage.prompt_tokens ?? tokensIn;
          tokensOut = chunk.usage.completion_tokens ?? tokensOut;
        }
        const delta = chunk.choices?.[0]?.delta;
        if (!delta) continue;
        if (typeof delta.reasoning_content === "string" && delta.reasoning_content) {
          extraReasoning += delta.reasoning_content;
          options.onReasoningDelta?.(delta.reasoning_content);
        }
        if (typeof delta.content === "string" && delta.content) {
          splitter.feed(delta.content, options.onTextDelta, options.onReasoningDelta);
        }
        if (Array.isArray(delta.tool_calls)) {
          for (const tc of delta.tool_calls) {
            const i = tc.index ?? 0;
            const prev = nativeCallsByIdx.get(i) ?? {
              id: tc.id || `webgpu_call_${Date.now()}_${i}`,
              type: "function" as const,
              function: { name: "", arguments: "" },
            };
            if (tc.id) prev.id = tc.id;
            if (tc.function?.name) prev.function.name += tc.function.name;
            if (tc.function?.arguments) prev.function.arguments += tc.function.arguments;
            nativeCallsByIdx.set(i, prev);
          }
        }
      }

      const fin = splitter.finish(options.onTextDelta, options.onReasoningDelta);
      let finalContent = fin.content;
      const finalReasoning = [extraReasoning, fin.reasoning].filter(Boolean).join("\n").trim();
      let toolCalls = [...nativeCallsByIdx.values()].filter((c) => c.function.name);

      if (hasTools && toolCalls.length === 0) {
        const parsed = parseToolCallsFromText(finalContent);
        finalContent = parsed.cleaned;
        toolCalls = parsed.toolCalls;
      }

      return {
        ok: true,
        http_status: 200,
        latency_ms: Math.round(performance.now() - started),
        content: finalContent,
        reasoning: finalReasoning,
        tool_calls: toolCalls,
        tokens_in: tokensIn,
        tokens_out: tokensOut,
      };
    } catch (err) {
      return {
        ok: false,
        http_status: 0,
        latency_ms: Math.round(performance.now() - started),
        content: "",
        reasoning: "",
        tool_calls: [],
        tokens_in: 0,
        tokens_out: 0,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }
}
