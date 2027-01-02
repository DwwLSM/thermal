import type { ChatCompletionResult, ChatMessageParam, OpenAiToolCall } from "./openai_browser";
import type { WebGpuStatus } from "../types";

export const THERMAL_Q4_PROVIDER_ID = "thermal-q4-webgpu";
export const THERMAL_Q4_DEFAULT_MODEL = "Qwen4-35B-A3B-Q4B";
export const THERMAL_Q4_DEFAULT_BASE_URL =
  "https://huggingface.co/dawenwenL/Qwen4-35B-A3B-Thermal-Q4/resolve/main";

type ThermalQ4Module = typeof import("./vendor/thermal-q4/index.mjs");
type ThermalQ4EngineInstance = ReturnType<ThermalQ4Module["createThermalQ4Engine"]>;

export class ThermalQ4BrowserEngine {
  private mod: ThermalQ4Module | null = null;
  private engine: ThermalQ4EngineInstance | null = null;
  private loadingPromise: Promise<WebGpuStatus> | null = null;
  private loadedBaseUrl = "";
  private listeners = new Set<(status: WebGpuStatus) => void>();

  private status: WebGpuStatus = {
    supported: false,
    state: "unloaded",
    modelId: THERMAL_Q4_DEFAULT_MODEL,
    progress: 0,
    progressText:
      "Not loaded — set a CORS + HTTP-Range shard URL (local server or Hugging Face Hub) and click Load Thermal-Q4",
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

  private async importThermalQ4(): Promise<ThermalQ4Module> {
    if (this.mod) return this.mod;
    if (import.meta.env.VITE_THERMAL_MODE !== "trial") {
      throw new Error("Thermal-Q4 WebGPU runtime is only available in the online web build.");
    }
    const loaded = await import("./vendor/thermal-q4/index.mjs");
    this.mod = loaded;
    return loaded;
  }

  async probeSupport(modelId = THERMAL_Q4_DEFAULT_MODEL): Promise<WebGpuStatus> {
    const nav =
      typeof navigator !== "undefined"
        ? (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } })
        : undefined;
    if (!nav?.gpu) {
      this.status = {
        ...this.status,
        supported: false,
        modelId,
        state: "unloaded",
        progressText:
          "WebGPU unavailable in this browser. Use Chrome/Edge 113+ with hardware WebGPU, configure an external API, or connect Local Engine.",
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
          progressText: "WebGPU API detected, but no compatible GPU adapter was found.",
        };
        this.notify();
        return this.getStatus();
      }
      const coi = Boolean(typeof globalThis !== "undefined" && globalThis.crossOriginIsolated);
      this.status = {
        ...this.status,
        supported: true,
        modelId,
        progressText:
          this.status.state === "ready"
            ? this.status.progressText
            : `WebGPU ready (WASM ${coi ? "MT-SIMD128 + pthreads" : "ST-SIMD128 + M5 prefetch"}). Configure shard Base URL and click Load.`,
      };
      this.notify();
    } catch {
      this.status = {
        ...this.status,
        supported: false,
        modelId,
        progressText: "Unable to initialize WebGPU adapter.",
      };
      this.notify();
    }
    return this.getStatus();
  }

  async loadModel(options: {
    baseUrl: string;
    modelId?: string;
    executionMode?: "AUTO" | "UMA_RESIDENT" | "DISCRETE_VRAM_LRU" | "LOW_MEM_STREAM";
    syncNgramMode?: "eager" | "background" | "skip" | "bypass";
  }): Promise<WebGpuStatus> {
    const modelId = options.modelId || THERMAL_Q4_DEFAULT_MODEL;
    const baseUrl = (options.baseUrl || THERMAL_Q4_DEFAULT_BASE_URL).trim().replace(/\/+$/, "");

    if (this.status.state === "ready" && this.engine && this.loadedBaseUrl === baseUrl) {
      return this.getStatus();
    }
    if (this.loadingPromise) {
      return this.loadingPromise;
    }

    this.loadingPromise = (async () => {
      const probed = await this.probeSupport(modelId);
      if (!probed.supported) {
        this.status = { ...this.status, state: "error", error: probed.progressText };
        this.notify();
        return this.getStatus();
      }
      if (!baseUrl || !/^https?:\/\//i.test(baseUrl)) {
        const msg =
          "Enter a valid HTTP(S) Shard Base URL (e.g. http://127.0.0.1:8791/packed-q4b or a Hugging Face Hub resolve/main URL).";
        this.status = { ...this.status, state: "error", error: msg, progressText: msg };
        this.notify();
        return this.getStatus();
      }

      this.status = {
        ...this.status,
        modelId,
        state: "loading",
        progress: 0.02,
        progressText: `Starting Thermal-Q4 worker (${baseUrl})…`,
        error: undefined,
      };
      this.notify();

      try {
        const mod = await this.importThermalQ4();
        if (!this.engine) {
          this.engine = mod.createThermalQ4Engine({
            onStatus: (st) => {
              // Do not downgrade an already-ready engine back to "loading" when
              // background Layer-1 N-gram PLE sync emits progress updates.
              const alreadyReady = this.status.state === "ready" && st.state === "loading";
              this.status = {
                ...this.status,
                modelId,
                state: alreadyReady ? "ready" : st.state,
                progress: alreadyReady ? 1 : st.progress,
                progressText: st.progressText,
                error: st.error,
              };
              this.notify();
            },
            onNgramAttached: () => {
              this.status = {
                ...this.status,
                state: "ready",
                progress: 1,
                progressText: `${modelId} ready on WebGPU (Layer-1 N-gram PLE hot-attached)`,
                error: undefined,
              };
              this.notify();
            },
          });
        }

        const res = await this.engine.load({
          baseUrl,
          executionMode: options.executionMode ?? "AUTO",
          useOpfs: true,
          verifyOpfsShards: true,
          syncNgramMode: options.syncNgramMode ?? "background",
          preferPthreads: true,
          maxKvTokens: 4096,
        });

        const wasm = (res.wasm as { variant?: string; hasPthreads?: boolean } | undefined) ?? {};
        const eng = (res.engine as { executionMode?: string; pleMode?: string } | undefined) ?? {};
        const adapter = (res.adapter as { vendor?: string; architecture?: string } | undefined) ?? {};
        const adapterLabel = [adapter.vendor, adapter.architecture].filter(Boolean).join("/");

        this.loadedBaseUrl = baseUrl;
        this.status = {
          supported: true,
          adapterInfo: adapterLabel || undefined,
          state: "ready",
          modelId,
          progress: 1,
          progressText: `${modelId} ready (${eng.executionMode || "AUTO"}, WASM-${(wasm.variant || "st").toUpperCase()}, PLE=${eng.pleMode || "bypass"})`,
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
          error: `Thermal-Q4 load failed: ${msg}`,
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
        await this.engine.dispose();
        this.engine = null;
      }
    } catch {
      // Ignore teardown errors
    }
    this.loadedBaseUrl = "";
    this.status = {
      ...this.status,
      state: "unloaded",
      progress: 0,
      progressText: "Unloaded Thermal-Q4 from GPU memory — verified OPFS shards remain cached locally",
      error: undefined,
    };
    this.notify();
    return this.getStatus();
  }

  interrupt(): void {
    try {
      this.engine?.interrupt();
    } catch {
      // Ignore if idle
    }
  }

  async streamChatCompletion(
    modelId: string,
    messages: ChatMessageParam[],
    options: {
      tools?: Record<string, unknown>[];
      maxTokens?: number;
      temperature?: number;
      reasoningEffort?: "none" | "low" | "medium" | "high";
      signal?: AbortSignal;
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
        error: `Thermal-Q4 (${modelId}) is not loaded yet. Open Settings → Models → Thermal-Q4 (Qwen4-35B-A3B) and click Load.`,
      };
    }

    try {
      const stream = await this.engine.chat.completions.create(
        {
          model: modelId || THERMAL_Q4_DEFAULT_MODEL,
          messages,
          tools: options.tools,
          stream: true,
          max_tokens: options.maxTokens ?? 1600,
          temperature: options.temperature ?? 0.2,
          reasoning_effort: options.reasoningEffort ?? "none",
        },
        options.signal ? { signal: options.signal } : undefined
      );

      let content = "";
      let reasoning = "";
      let tokensIn = 0;
      let tokensOut = 0;
      const callsByIdx = new Map<number, OpenAiToolCall>();

      for await (const chunk of stream) {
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
              id: tc.id || `q4_call_${Date.now()}_${idx}`,
              type: "function" as const,
              function: { name: "", arguments: "" },
            };
            if (tc.id) prev.id = tc.id;
            if (tc.function?.name) prev.function.name += tc.function.name;
            if (tc.function?.arguments) prev.function.arguments += tc.function.arguments;
            callsByIdx.set(idx, prev);
          }
        }
      }

      const parsedCalls = [...callsByIdx.values()].filter((c) => c.function.name);
      let finalContent = content.trim();
      let finalToolCalls = parsedCalls;

      // Fallback: if the model emitted a raw JSON tool call object in plain text
      // (e.g. {"name": "draft_plan", "arguments": {...}}) without <tool_call> tags,
      // extract it into structured OpenAiToolCall entries so Planning & Executing
      // never treat raw JSON tool calls as markdown body text.
      if (finalToolCalls.length === 0 && options.tools && options.tools.length > 0 && finalContent.includes('"name"')) {
        const allowedNames = new Set(
          options.tools
            .map((t) => ((t as { function?: { name?: string } }).function?.name ?? "").trim())
            .filter(Boolean)
        );
        const extracted: OpenAiToolCall[] = [];
        let scanFrom = 0;
        while (scanFrom < finalContent.length) {
          const braceStart = finalContent.indexOf("{", scanFrom);
          if (braceStart < 0) break;
          let depth = 0;
          let inStr = false;
          let esc = false;
          let braceEnd = -1;
          for (let i = braceStart; i < finalContent.length; i++) {
            const ch = finalContent[i]!;
            if (inStr) {
              if (esc) {
                esc = false;
              } else if (ch === "\\") {
                esc = true;
              } else if (ch === '"') {
                inStr = false;
              }
            } else {
              if (ch === '"') inStr = true;
              else if (ch === "{") depth++;
              else if (ch === "}") {
                depth--;
                if (depth === 0) {
                  braceEnd = i;
                  break;
                }
              }
            }
          }
          if (braceEnd < 0) break;
          const candidate = finalContent.slice(braceStart, braceEnd + 1);
          try {
            const obj = JSON.parse(candidate) as { name?: unknown; arguments?: unknown };
            if (typeof obj.name === "string" && allowedNames.has(obj.name)) {
              const argStr =
                typeof obj.arguments === "string"
                  ? obj.arguments
                  : JSON.stringify(obj.arguments ?? {});
              extracted.push({
                id: `q4_json_call_${Date.now()}_${extracted.length}`,
                type: "function",
                function: { name: obj.name, arguments: argStr },
              });
            }
          } catch {
            // Not valid JSON; keep scanning
          }
          scanFrom = braceEnd + 1;
        }
        if (extracted.length > 0) {
          finalToolCalls = extracted;
        }
      }

      return {
        ok: true,
        http_status: 200,
        latency_ms: Math.round(performance.now() - started),
        content: finalContent,
        reasoning: reasoning.trim(),
        tool_calls: finalToolCalls,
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
