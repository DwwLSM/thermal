// @upwardops/thermal-q4 — OpenAI-Compatible Worker Facade for Qwen4-35B-A3B
// Exposes `engine.chat.completions.create({ ..., stream: true }, { signal })`
// backed by our standalone C++23/WASM + WebGPU runtime (`thermal-q4`).

export {
  QWEN4_SPECIAL_IDS,
  Qwen4StreamParser,
  buildQwen4ToolsInstruction,
  encodeQwen4Chat,
  formatQwen4ChatSegments,
  parseSingleToolCallPayload,
  parseToolCallsFromText,
} from './chat_template.mjs';

export { loadThermalQ4Wasm } from './wasm_loader.mjs';

export const THERMAL_Q4_DEFAULT_MODEL = 'Qwen4-35B-A3B-Q4B';

class AsyncChunkQueue {
  constructor() {
    this.items = [];
    this.waiters = [];
    this.done = false;
    this.error = null;
  }

  push(item) {
    if (this.done) return;
    if (this.waiters.length > 0) {
      const w = this.waiters.shift();
      w.resolve({ value: item, done: false });
    } else {
      this.items.push(item);
    }
  }

  finish() {
    if (this.done) return;
    this.done = true;
    while (this.waiters.length > 0) {
      const w = this.waiters.shift();
      w.resolve({ value: undefined, done: true });
    }
  }

  fail(err) {
    if (this.done) return;
    this.done = true;
    this.error = err;
    while (this.waiters.length > 0) {
      const w = this.waiters.shift();
      w.reject(err);
    }
  }

  [Symbol.asyncIterator]() {
    return {
      next: () => {
        if (this.items.length > 0) {
          return Promise.resolve({ value: this.items.shift(), done: false });
        }
        if (this.error) {
          return Promise.reject(this.error);
        }
        if (this.done) {
          return Promise.resolve({ value: undefined, done: true });
        }
        return new Promise((resolve, reject) => {
          this.waiters.push({ resolve, reject });
        });
      },
    };
  }
}

export class ThermalQ4Engine {
  constructor({ onStatus = null, onNgramProgress = null, onNgramAttached = null } = {}) {
    this.worker = null;
    this._seq = 1;
    this._pending = new Map();
    this._streams = new Map(); // requestId -> AsyncChunkQueue
    this._statusListeners = new Set();
    if (onStatus) this._statusListeners.add(onStatus);
    this._onNgramProgress = onNgramProgress;
    this._onNgramAttached = onNgramAttached;
    this._activeRequestId = null;

    this.status = {
      supported: typeof navigator !== 'undefined' && Boolean(navigator.gpu),
      state: 'unloaded', // 'unloaded' | 'loading' | 'ready' | 'error'
      modelId: THERMAL_Q4_DEFAULT_MODEL,
      progress: 0,
      progressText: 'Thermal-Q4 not loaded — configure shard URL & click Load',
      error: undefined,
    };

    this.chat = {
      completions: {
        create: (params, requestOptions = {}) => this._createChatCompletion(params, requestOptions),
      },
    };
  }

  _ensureWorker() {
    if (this.worker) return this.worker;
    this.worker = new Worker(new URL('./engine_worker.mjs', import.meta.url), { type: 'module' });
    this.worker.onmessage = (ev) => {
      const msg = ev.data || {};
      if (msg.type === 'status') {
        this.status = { ...this.status, ...msg.payload };
        for (const cb of this._statusListeners) cb(this.getStatus());
        return;
      }
      if (msg.type === 'ngram_progress') {
        if (this._onNgramProgress) this._onNgramProgress(msg.payload);
        return;
      }
      if (msg.type === 'ngram_attached') {
        if (this._onNgramAttached) this._onNgramAttached(msg.payload);
        return;
      }
      if (msg.type === 'chat_chunk') {
        const q = this._streams.get(msg.requestId);
        if (q) q.push(msg.chunk);
        return;
      }
      const { id, ok, result, error } = msg;
      const entry = this._pending.get(id);
      if (!entry) return;
      this._pending.delete(id);
      if (ok) entry.resolve(result);
      else entry.reject(new Error(error || 'Thermal-Q4 worker error'));
    };
    this.worker.onerror = (ev) => {
      const err = new Error(ev.message || 'Thermal-Q4 worker crashed');
      for (const entry of this._pending.values()) entry.reject(err);
      this._pending.clear();
      for (const q of this._streams.values()) q.fail(err);
      this._streams.clear();
    };
    return this.worker;
  }

  _call(cmd, payload) {
    const worker = this._ensureWorker();
    return new Promise((resolve, reject) => {
      const id = this._seq++;
      this._pending.set(id, { resolve, reject });
      worker.postMessage({ id, cmd, payload });
    });
  }

  getStatus() {
    return { ...this.status };
  }

  subscribe(cb) {
    this._statusListeners.add(cb);
    cb(this.getStatus());
    return () => this._statusListeners.delete(cb);
  }

  async load(options) {
    let cachedProfile = null;
    try {
      const raw = typeof localStorage !== 'undefined' ? localStorage.getItem('thermal_q4_hw_profile_v1') : null;
      if (raw) cachedProfile = JSON.parse(raw);
    } catch {
      cachedProfile = null;
    }
    const res = await this._call('init', { cachedProfile, ...options });
    return res;
  }

  async syncNgramInBackground() {
    return this._call('sync_ngram', {});
  }

  async getTelemetry() {
    if (!this.worker) {
      return { loaded: false, status: this.getStatus() };
    }
    return this._call('telemetry', {});
  }

  async clearCache(cacheDirName = 'thermal-q4-qwen4-35b-a3b') {
    return this._call('clear_cache', { cacheDirName });
  }

  interrupt(requestId = null) {
    if (!this.worker) return;
    this.worker.postMessage({
      cmd: 'abort',
      payload: { requestId: requestId || this._activeRequestId, abortDownload: true },
    });
  }

  async unload() {
    if (!this.worker) return { unloaded: true };
    return this._call('unload', {});
  }

  async dispose() {
    try {
      await this.unload();
    } catch {
      // ignore
    }
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this._pending.clear();
    this._streams.clear();
  }

  _createChatCompletion(params = {}, requestOptions = {}) {
    const requestId = `chatcmpl_q4_${Date.now()}_${this._seq}`;
    const signal = requestOptions?.signal || params?.signal || null;
    const isStream = Boolean(params.stream);

    const payload = {
      requestId,
      model: params.model || THERMAL_Q4_DEFAULT_MODEL,
      messages: params.messages || [],
      tools: params.tools || null,
      maxTokens: params.max_tokens || params.max_completion_tokens || 1024,
      draftK: params.draft_k !== undefined ? params.draft_k : null,
      reasoningEffort: params.reasoning_effort ?? 'medium',
      preserveThinking: Boolean(params.preserve_thinking),
    };

    const queue = new AsyncChunkQueue();
    this._streams.set(requestId, queue);
    this._activeRequestId = requestId;

    const onAbort = () => {
      this.interrupt(requestId);
    };
    if (signal) {
      if (signal.aborted) {
        this._streams.delete(requestId);
        const err = new Error('Generation aborted');
        err.name = 'AbortError';
        return Promise.reject(err);
      }
      signal.addEventListener('abort', onAbort, { once: true });
    }

    const donePromise = this._call('generate_chat', payload)
      .then((res) => {
        queue.finish();
        return res;
      })
      .catch((err) => {
        queue.fail(err);
        throw err;
      })
      .finally(() => {
        this._streams.delete(requestId);
        if (this._activeRequestId === requestId) this._activeRequestId = null;
        if (signal) signal.removeEventListener('abort', onAbort);
      });

    if (isStream) {
      // Return AsyncIterable immediately (with `.completion` promise attached for detailed metrics)
      const iterable = {
        requestId,
        completion: donePromise,
        [Symbol.asyncIterator]: () => queue[Symbol.asyncIterator](),
      };
      return Promise.resolve(iterable);
    }

    return donePromise.then((res) => ({
      id: res.id,
      object: 'chat.completion',
      created: Math.floor(Date.now() / 1000),
      model: res.model,
      choices: [
        {
          index: 0,
          message: {
            role: 'assistant',
            content: res.content || null,
            ...(res.reasoning ? { reasoning_content: res.reasoning } : {}),
            ...(res.tool_calls && res.tool_calls.length > 0 ? { tool_calls: res.tool_calls } : {}),
          },
          finish_reason: res.finish_reason,
        },
      ],
      usage: res.usage,
      thermal_q4_metrics: res.metrics,
    }));
  }
}

export function createThermalQ4Engine(options = {}) {
  return new ThermalQ4Engine(options);
}
