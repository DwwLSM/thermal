export const THERMAL_Q4_DEFAULT_MODEL: string;

export interface Q4ToolCall {
  id: string;
  type: "function";
  function: {
    name: string;
    arguments: string;
  };
}

export interface Q4ChatMessage {
  role: "system" | "developer" | "user" | "assistant" | "tool";
  content: string | null;
  reasoning_content?: string;
  tool_call_id?: string;
  tool_calls?: Q4ToolCall[];
}

export interface Q4ChatCompletionRequest {
  model?: string;
  messages: Q4ChatMessage[];
  tools?: Record<string, unknown>[];
  stream?: boolean;
  max_tokens?: number;
  max_completion_tokens?: number;
  temperature?: number;
  draft_k?: number;
  reasoning_effort?: "none" | "low" | "medium" | "high";
  preserve_thinking?: boolean;
  signal?: AbortSignal;
}

export interface Q4ChatCompletionChunk {
  id: string;
  object: "chat.completion.chunk";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    delta: {
      content?: string;
      reasoning_content?: string;
      tool_calls?: Array<{
        index: number;
        id?: string;
        type?: "function";
        function?: { name?: string; arguments?: string };
      }>;
    };
    finish_reason: "stop" | "tool_calls" | "length" | "abort" | null;
  }>;
  usage?: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
}

export interface Q4ChatCompletionResponse {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    message: {
      role: "assistant";
      content: string | null;
      reasoning_content?: string;
      tool_calls?: Q4ToolCall[];
    };
    finish_reason: "stop" | "tool_calls" | "length" | "abort";
  }>;
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
  thermal_q4_metrics?: Record<string, unknown>;
}

export interface Q4EngineStatus {
  supported: boolean;
  state: "unloaded" | "loading" | "ready" | "error";
  modelId: string;
  progress: number;
  progressText: string;
  error?: string;
}

export interface Q4LoadOptions {
  baseUrl: string;
  cacheDirName?: string;
  executionMode?: "AUTO" | "UMA_RESIDENT" | "DISCRETE_VRAM_LRU" | "LOW_MEM_STREAM";
  expertCacheMiB?: number | null;
  hostRamCacheMiB?: number | null;
  expertSourceMode?: "opfs" | "http" | null;
  useOpfs?: boolean;
  verifyOpfsShards?: boolean;
  enableMtp?: boolean | null;
  enableCpuCoexec?: boolean | null;
  syncNgramMode?: "eager" | "background" | "skip" | "bypass";
  preferPthreads?: boolean;
  layersPerSubmit?: number;
  maxKvTokens?: number;
}

export interface Q4StreamIterable extends AsyncIterable<Q4ChatCompletionChunk> {
  requestId: string;
  completion: Promise<Record<string, unknown>>;
}

export class ThermalQ4Engine {
  constructor(options?: {
    onStatus?: (status: Q4EngineStatus) => void;
    onNgramProgress?: (ev: Record<string, unknown>) => void;
    onNgramAttached?: (ev: Record<string, unknown>) => void;
  });

  chat: {
    completions: {
      create(
        params: Q4ChatCompletionRequest & { stream: true },
        requestOptions?: { signal?: AbortSignal }
      ): Promise<Q4StreamIterable>;
      create(
        params: Q4ChatCompletionRequest & { stream?: false },
        requestOptions?: { signal?: AbortSignal }
      ): Promise<Q4ChatCompletionResponse>;
    };
  };

  getStatus(): Q4EngineStatus;
  subscribe(cb: (status: Q4EngineStatus) => void): () => void;
  load(options: Q4LoadOptions): Promise<Record<string, unknown>>;
  syncNgramInBackground(): Promise<Record<string, unknown>>;
  getTelemetry(): Promise<Record<string, unknown>>;
  clearCache(cacheDirName?: string): Promise<{ cleared: boolean }>;
  interrupt(requestId?: string | null): void;
  unload(): Promise<{ unloaded: boolean }>;
  dispose(): Promise<void>;
}

export function createThermalQ4Engine(options?: {
  onStatus?: (status: Q4EngineStatus) => void;
  onNgramProgress?: (ev: Record<string, unknown>) => void;
  onNgramAttached?: (ev: Record<string, unknown>) => void;
}): ThermalQ4Engine;
