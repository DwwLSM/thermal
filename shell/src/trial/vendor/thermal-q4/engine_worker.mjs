// Dedicated Web Worker for @upwardops/thermal-q4
// Owns WASM (auto ST / optional MT when crossOriginIsolated === true), WebGPU device,
// OpfsShardDownloader (resumable HTTP Range + persisted SHA-256), UmaResidentEngine,
// and streaming Qwen4 chat/completions with AbortSignal cancellation.

import { OpfsShardDownloader, checkOpfsStorageQuota } from './runtime/opfs_downloader.mjs';
import { UmaResidentEngine } from './runtime/uma_engine.mjs';
import { loadThermalQ4Wasm } from './wasm_loader.mjs';
import {
  QWEN4_SPECIAL_IDS,
  Qwen4StreamParser,
  encodeQwen4Chat,
} from './chat_template.mjs';

let wasmInfo = null;
let device = null;
let adapterInfo = null;
let downloader = null;
let engine = null;
let manifest = null;
let loadedConfig = null;
let tokenizerLoaded = false;

// Active generation abort flags by requestId
const abortedRequests = new Set();
let activeRequestId = null;
let activeDownloadAbort = null;

function emitStatus(payload) {
  self.postMessage({ type: 'status', payload });
}

async function ensureWasm(preferPthreads = true) {
  if (wasmInfo) return wasmInfo;
  wasmInfo = await loadThermalQ4Wasm({ preferPthreads });
  return wasmInfo;
}

async function acquireWebGpuDevice() {
  if (device) return { device, adapterInfo };
  if (!navigator.gpu) {
    throw new Error('WebGPU (navigator.gpu) is unavailable in this browser.');
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    throw new Error('No compatible WebGPU adapter found.');
  }

  const info = adapter.info || {};
  const hasF16 = adapter.features.has('shader-f16');
  const hasSubgroups = adapter.features.has('subgroups');
  const requiredFeatures = [];
  if (hasF16) requiredFeatures.push('shader-f16');
  if (hasSubgroups) requiredFeatures.push('subgroups');

  const reqLimits = {
    maxBufferSize: Math.min(adapter.limits.maxBufferSize, 2048 * 1024 * 1024),
    maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 2048 * 1024 * 1024),
  };

  device = await adapter.requestDevice({ requiredFeatures, requiredLimits: reqLimits });
  device.lost.then((lostInfo) => {
    emitStatus({ state: 'error', error: `WebGPU device lost: ${lostInfo?.message || lostInfo?.reason || 'unknown'}` });
    device = null;
  });

  adapterInfo = {
    vendor: info.vendor || 'unknown',
    architecture: info.architecture || 'unknown',
    device: info.device || '',
    description: info.description || '',
    hasF16,
    hasSubgroups,
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
  };
  return { device, adapterInfo };
}

async function loadTokenizerIntoWasm(mod, { baseUrl, cacheDirName, useOpfs, dl }) {
  let bytes = null;
  if (useOpfs && dl) {
    try {
      await dl.ensureShard('tokenizer.q4t', { expectedBytes: 0, expectedSha256: '' });
      const root = await navigator.storage.getDirectory();
      const dir = await root.getDirectoryHandle(cacheDirName, { create: false });
      const fh = await dir.getFileHandle('tokenizer.q4t', { create: false });
      bytes = new Uint8Array(await (await fh.getFile()).arrayBuffer());
    } catch {
      bytes = null;
    }
  }
  if (!bytes) {
    const url = `${baseUrl.replace(/\/+$/, '')}/tokenizer.q4t`;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Failed to fetch ${url}: HTTP ${resp.status}`);
    bytes = new Uint8Array(await resp.arrayBuffer());
  }
  const ptr = mod._malloc(bytes.byteLength);
  try {
    mod.HEAPU8.set(bytes, ptr);
    const ok = mod._thermal_q4_tok_load(ptr, bytes.byteLength);
    if (!ok) throw new Error('Failed to load tokenizer.q4t into WASM');
  } finally {
    mod._free(ptr);
  }
  tokenizerLoaded = true;
  return { vocabSize: mod._thermal_q4_tok_vocab_size(), bytes: bytes.byteLength };
}

function decodeTokenIds(mod, ids) {
  if (!ids || ids.length === 0) return '';
  const ptr = mod._malloc(ids.length * 4);
  try {
    const u32 = new Uint32Array(ids.length);
    for (let i = 0; i < ids.length; ++i) u32[i] = ids[i] >>> 0;
    mod.HEAPU32.set(u32, ptr >>> 2);
    const strPtr = mod._thermal_q4_tok_decode(ptr, ids.length);
    return mod.UTF8ToString(strPtr);
  } finally {
    mod._free(ptr);
  }
}

async function handleInit(payload) {
  const {
    baseUrl,
    cacheDirName = 'thermal-q4-qwen4-35b-a3b',
    executionMode = 'AUTO', // 'AUTO' | 'UMA_RESIDENT' | 'DISCRETE_VRAM_LRU' | 'LOW_MEM_STREAM'
    expertCacheMiB = null,
    hostRamCacheMiB = null,
    expertSourceMode = null,
    useOpfs = true,
    verifyOpfsShards = true,
    enableMtp = null,
    enableCpuCoexec = null,
    syncNgramMode = 'background', // 'eager' | 'background' | 'skip' | 'bypass'
    preferPthreads = true,
    layersPerSubmit = 4,
    maxKvTokens = 2048,
    cachedProfile = null,
  } = payload || {};

  if (!baseUrl) {
    throw new Error('Thermal-Q4 requires a configured shard baseUrl (e.g. local HTTP-Range server or Hugging Face Hub URL).');
  }

  // Clean up any previous instance
  await handleUnload();

  activeDownloadAbort = new AbortController();
  const signal = activeDownloadAbort.signal;

  emitStatus({ state: 'loading', progress: 0.02, progressText: 'Initializing C++23 WASM & WebGPU device…' });
  const wInfo = await ensureWasm(preferPthreads);
  const { device: dev, adapterInfo: aInfo } = await acquireWebGpuDevice();

  downloader = new OpfsShardDownloader({
    baseUrl,
    cacheDirName,
    wasmMod: wInfo.mod,
    onProgress: (ev) => {
      emitStatus({
        state: 'loading',
        progress: ev.overallProgress !== undefined ? 0.05 + ev.overallProgress * 0.55 : 0.3,
        progressText:
          ev.phase === 'cached'
            ? `Cached ${ev.filename}${ev.skippedRehash ? ' (verified metadata)' : ' (SHA-256 verified)'}`
            : ev.phase === 'verifying'
              ? `Verifying SHA-256 for ${ev.filename}…`
              : `Downloading ${ev.filename} (${Math.round(((ev.loaded || 0) / Math.max(1, ev.total || 1)) * 100)}%)…`,
        downloadEvent: ev,
      });
    },
  });

  emitStatus({ state: 'loading', progress: 0.05, progressText: 'Fetching manifest.q4m.json…' });
  manifest = await downloader.fetchManifest({ signal });

  // Resolve execution mode from explicit override or cached/heuristic hardware profile
  let resolvedMode = executionMode;
  if (resolvedMode === 'AUTO') {
    if (cachedProfile && cachedProfile.execution_mode) {
      resolvedMode = cachedProfile.execution_mode;
    } else {
      const v = (aInfo.vendor || '').toLowerCase();
      const arch = (aInfo.architecture || '').toLowerCase();
      const isUma = v.includes('intel') || v.includes('apple') || arch.includes('xe-lpg');
      resolvedMode = isUma ? 'UMA_RESIDENT' : 'DISCRETE_VRAM_LRU';
    }
  }

  const wantMtp = enableMtp !== null ? Boolean(enableMtp) : (resolvedMode !== 'LOW_MEM_STREAM');
  let downloadSummary = null;
  if (useOpfs && verifyOpfsShards) {
    // For UMA_RESIDENT, cache & verify all core model + optional MTP shards in OPFS.
    // For pooled modes when expertSourceMode === 'opfs', also ensure all shards are cached in OPFS.
    const needFullModelInOpfs = resolvedMode === 'UMA_RESIDENT' || expertSourceMode === 'opfs';
    if (needFullModelInOpfs) {
      downloadSummary = await downloader.ensureCoreShards(manifest, {
        includeMtp: wantMtp,
        includeTokenizer: true,
        signal,
      });
    } else {
      // Pooled HTTP-Range skeleton mode: ensure tokenizer is cached, verify quota cleanly
      const tokRes = await downloader.ensureShard('tokenizer.q4t', { signal });
      downloadSummary = { results: [tokRes], stats: { ...downloader.stats } };
    }
  }

  emitStatus({ state: 'loading', progress: 0.62, progressText: 'Loading static BPE tokenizer (248,320 vocab)…' });
  const tokInfo = await loadTokenizerIntoWasm(wInfo.mod, {
    baseUrl,
    cacheDirName,
    useOpfs,
    dl: downloader,
  });

  emitStatus({ state: 'loading', progress: 0.66, progressText: `Streaming Qwen4-35B-A3B into WebGPU (${resolvedMode})…` });
  engine = new UmaResidentEngine({
    device: dev,
    wasmMod: wInfo.mod,
    hasSubgroups: aInfo.hasSubgroups,
    maxKvTokens,
    layersPerSubmit,
  });

  // Progressive boot: handle ngram.q4n via OpfsShardDownloader (with persisted SHA-256)
  // so repeat boots skip re-hashing AND background sync hot-attaches cleanly!
  const engineSyncMode = syncNgramMode === 'bypass' ? 'bypass' : 'skip';
  const initRes = await engine.init({
    manifest,
    baseUrl,
    useOpfs: Boolean(useOpfs && (resolvedMode === 'UMA_RESIDENT' || expertSourceMode === 'opfs')),
    executionMode: resolvedMode,
    expertCacheMiB,
    hostRamCacheMiB,
    expertSourceMode: expertSourceMode || (useOpfs && resolvedMode === 'UMA_RESIDENT' ? 'opfs' : 'http'),
    enableMtp: wantMtp,
    enableCpuCoexec,
    syncNgramMode: engineSyncMode,
    cacheDirName,
    onProgress: (ev) => {
      const frac = ev.total ? (ev.loaded || 0) / ev.total : 0;
      emitStatus({
        state: 'loading',
        progress: 0.66 + Math.min(0.32, frac * 0.32),
        progressText: `Uploading ${ev.filename || 'weights'} to WebGPU (${Math.round(frac * 100)}%)…`,
      });
    },
  });

  // Kick off eager or background ngram.q4n sync with persisted SHA-256 metadata & hotAttach()!
  let ngramSyncResult = null;
  const ngramShard = (manifest.shards || []).find((s) => s.kind === 'ngram');
  if (ngramShard && syncNgramMode !== 'bypass' && syncNgramMode !== 'skip') {
    const runNgramSync = async () => {
      const res = await downloader.ensureNgramShard(manifest, {
        signal,
        onProgress: (ev) => {
          self.postMessage({ type: 'ngram_progress', payload: ev });
        },
      });
      if (res.verified && engine && engine.pleClient) {
        const att = await engine.pleClient.hotAttach({
          cacheDirName,
          filename: ngramShard.filename,
          manifestTensors: manifest.tensors,
        });
        engine.pleMode = att.mode;
        engine.pleInitInfo = att;
        self.postMessage({ type: 'ngram_attached', payload: { ...res, attach: att } });
        return { ...res, attach: att };
      }
      return res;
    };

    if (syncNgramMode === 'eager') {
      emitStatus({ state: 'loading', progress: 0.96, progressText: 'Verifying / syncing Layer-1 N-gram PLE (ngram.q4n)…' });
      ngramSyncResult = await runNgramSync();
    } else if (syncNgramMode === 'background') {
      // Progressive boot: ready immediately; ngram.q4n syncs & hot-attaches in background!
      void runNgramSync().catch((err) => {
        self.postMessage({
          type: 'ngram_error',
          payload: { error: err instanceof Error ? err.message : String(err) },
        });
      });
    }
  }

  activeDownloadAbort = null;
  loadedConfig = {
    baseUrl,
    cacheDirName,
    executionMode: resolvedMode,
    useOpfs,
    syncNgramMode,
  };

  const readyPayload = {
    ready: true,
    wasm: {
      variant: wInfo.variant,
      crossOriginIsolated: wInfo.crossOriginIsolated,
      hasPthreads: wInfo.hasPthreads,
      hasSimd128: wInfo.hasSimd128,
      version: wInfo.mod.UTF8ToString(wInfo.mod._thermal_q4_version()),
    },
    adapter: aInfo,
    tokenizer: tokInfo,
    engine: initRes,
    download: downloadSummary ? downloadSummary.stats : null,
    ngramSync: ngramSyncResult,
  };
  emitStatus({
    state: 'ready',
    progress: 1,
    progressText: `Qwen4-35B-A3B ready (${resolvedMode}, WASM-${wInfo.variant.toUpperCase()}, PLE=${engine.pleMode})`,
  });
  return readyPayload;
}

async function handleGenerateChat(id, payload) {
  if (!engine || !wasmInfo || !tokenizerLoaded) {
    throw new Error('Thermal-Q4 engine is not loaded yet.');
  }
  const {
    requestId = `q4_${id}`,
    model = 'Qwen4-35B-A3B-Q4B',
    messages = [],
    tools = null,
    maxTokens = 1024,
    draftK = null,
    reasoningEffort = 'medium',
    preserveThinking = false,
  } = payload || {};

  abortedRequests.delete(requestId);
  activeRequestId = requestId;
  const started = performance.now();

  const promptIds = encodeQwen4Chat(wasmInfo.mod, messages, {
    tools,
    addGenerationPrompt: true,
    reasoningEffort,
    preserveThinking,
  });

  const startInThink = reasoningEffort === 'low' || reasoningEffort === 'medium' || reasoningEffort === 'high';
  const parser = new Qwen4StreamParser({ startInThink });
  const effectiveDraftK = draftK !== null
    ? Math.max(0, Math.min(3, Number(draftK)))
    : (engine.mtp ? 3 : 0);

  // Incremental UTF-8 safe token decoding (handles multi-byte UTF-8 sequences split across BPE tokens!)
  const generatedIds = [];
  let prevDecodedLen = 0;

  const emitChunk = (delta, finishReason = null, usage = null) => {
    self.postMessage({
      type: 'chat_chunk',
      requestId,
      chunk: {
        id: requestId,
        object: 'chat.completion.chunk',
        created: Math.floor(Date.now() / 1000),
        model,
        choices: [
          {
            index: 0,
            delta,
            finish_reason: finishReason,
          },
        ],
        ...(usage ? { usage } : {}),
      },
    });
  };

  try {
    const genRes = await engine.generateSpeculative(Array.from(promptIds), maxTokens, {
      draftK: effectiveDraftK,
      stopTokens: [QWEN4_SPECIAL_IDS.ENDOFTEXT, QWEN4_SPECIAL_IDS.IM_END],
      shouldAbort: () => abortedRequests.has(requestId),
      onToken: (tokId) => {
        generatedIds.push(tokId);
        const fullText = decodeTokenIds(wasmInfo.mod, generatedIds);
        // Avoid emitting trailing Unicode replacement char while multi-byte UTF-8 sequence is mid-flight
        if (fullText.endsWith('\uFFFD')) return;
        const deltaStr = fullText.slice(prevDecodedLen);
        if (!deltaStr) return;
        prevDecodedLen = fullText.length;

        parser.feed(deltaStr, {
          onText: (t) => emitChunk({ content: t }),
          onReasoning: (r) => emitChunk({ reasoning_content: r }),
          onToolCall: (tc, idx) =>
            emitChunk({
              tool_calls: [
                {
                  index: idx,
                  id: tc.id,
                  type: 'function',
                  function: {
                    name: tc.function.name,
                    arguments: tc.function.arguments,
                  },
                },
              ],
            }),
        });
      },
    });

    // Flush any remaining decoded bytes + parser carry
    const finalFull = decodeTokenIds(wasmInfo.mod, generatedIds);
    if (finalFull.length > prevDecodedLen) {
      const tail = finalFull.slice(prevDecodedLen);
      parser.feed(tail, {
        onText: (t) => emitChunk({ content: t }),
        onReasoning: (r) => emitChunk({ reasoning_content: r }),
        onToolCall: (tc, idx) =>
          emitChunk({
            tool_calls: [
              {
                index: idx,
                id: tc.id,
                type: 'function',
                function: { name: tc.function.name, arguments: tc.function.arguments },
              },
            ],
          }),
      });
    }
    const fin = parser.finish({
      onText: (t) => emitChunk({ content: t }),
      onReasoning: (r) => emitChunk({ reasoning_content: r }),
      onToolCall: (tc, idx) =>
        emitChunk({
          tool_calls: [
            {
              index: idx,
              id: tc.id,
              type: 'function',
              function: { name: tc.function.name, arguments: tc.function.arguments },
            },
          ],
        }),
    });

    const finishReason = genRes.aborted
      ? 'abort'
      : fin.toolCalls.length > 0
        ? 'tool_calls'
        : genRes.generatedTokens >= maxTokens
          ? 'length'
          : 'stop';

    const usage = {
      prompt_tokens: promptIds.length,
      completion_tokens: genRes.generatedTokens,
      total_tokens: promptIds.length + genRes.generatedTokens,
    };

    emitChunk({}, finishReason, usage);

    return {
      id: requestId,
      model,
      aborted: Boolean(genRes.aborted),
      finish_reason: finishReason,
      content: fin.content,
      reasoning: fin.reasoning,
      tool_calls: fin.toolCalls,
      usage,
      metrics: {
        latencyMs: Number((performance.now() - started).toFixed(1)),
        prefillMs: genRes.prefillMs,
        decodeMs: genRes.decodeMs,
        tokPerSec: genRes.tokPerSec,
        acceptanceRate: genRes.acceptanceRate,
        draftK: effectiveDraftK,
        pleMode: engine.pleMode,
      },
    };
  } finally {
    if (activeRequestId === requestId) activeRequestId = null;
    abortedRequests.delete(requestId);
  }
}

async function handleTelemetry() {
  const quota = await checkOpfsStorageQuota(0);
  const cacheStats = engine ? await engine.getCacheStats() : null;
  const pleStats = engine && engine.pleClient ? await engine.pleClient.stats() : null;
  const verifiedMeta = downloader ? await downloader.getVerifiedMetadata() : null;
  return {
    loaded: Boolean(engine),
    config: loadedConfig,
    wasm: wasmInfo
      ? {
          variant: wasmInfo.variant,
          crossOriginIsolated: wasmInfo.crossOriginIsolated,
          hasPthreads: wasmInfo.hasPthreads,
          hasSimd128: wasmInfo.hasSimd128,
        }
      : null,
    adapter: adapterInfo,
    memoryBreakdown: engine ? engine.memoryBreakdown : null,
    pleMode: engine ? engine.pleMode : 'bypass',
    pleStats,
    cacheStats,
    downloaderStats: downloader ? { ...downloader.stats } : null,
    verifiedShardCount: verifiedMeta ? Object.keys(verifiedMeta.shards || {}).length : 0,
    quota,
  };
}

async function handleUnload() {
  if (activeDownloadAbort) {
    try { activeDownloadAbort.abort(); } catch { /* ignore */ }
    activeDownloadAbort = null;
  }
  if (activeRequestId) {
    abortedRequests.add(activeRequestId);
  }
  if (engine) {
    await engine.destroy();
    engine = null;
  }
  if (device) {
    try { device.destroy(); } catch { /* ignore */ }
    device = null;
  }
  loadedConfig = null;
  emitStatus({ state: 'unloaded', progress: 0, progressText: 'Thermal-Q4 unloaded from GPU memory.' });
  return { unloaded: true };
}

self.onmessage = async (ev) => {
  const { id, cmd, payload } = ev.data || {};
  try {
    if (cmd === 'abort') {
      const reqId = payload?.requestId || activeRequestId;
      if (reqId) abortedRequests.add(reqId);
      if (activeDownloadAbort && payload?.abortDownload) activeDownloadAbort.abort();
      if (id !== undefined) self.postMessage({ id, ok: true, result: { aborted: true } });
      return;
    }
    if (cmd === 'init') {
      const res = await handleInit(payload);
      self.postMessage({ id, ok: true, result: res });
    } else if (cmd === 'generate_chat') {
      const res = await handleGenerateChat(id, payload);
      self.postMessage({ id, ok: true, result: res });
    } else if (cmd === 'sync_ngram') {
      if (!downloader || !manifest) throw new Error('Downloader/manifest not initialized');
      const res = await downloader.ensureNgramShard(manifest, {
        onProgress: (p) => self.postMessage({ type: 'ngram_progress', payload: p }),
      });
      if (res.verified && engine && engine.pleClient) {
        const ngramShard = (manifest.shards || []).find((s) => s.kind === 'ngram');
        const att = await engine.pleClient.hotAttach({
          cacheDirName: loadedConfig?.cacheDirName || 'thermal-q4-qwen4-35b-a3b',
          filename: ngramShard.filename,
          manifestTensors: manifest.tensors,
        });
        engine.pleMode = att.mode;
        engine.pleInitInfo = att;
        self.postMessage({ id, ok: true, result: { ...res, attach: att } });
      } else {
        self.postMessage({ id, ok: true, result: res });
      }
    } else if (cmd === 'telemetry') {
      const res = await handleTelemetry();
      self.postMessage({ id, ok: true, result: res });
    } else if (cmd === 'clear_cache') {
      if (!downloader) {
        downloader = new OpfsShardDownloader({
          cacheDirName: payload?.cacheDirName || 'thermal-q4-qwen4-35b-a3b',
        });
      }
      await downloader.clearCache();
      self.postMessage({ id, ok: true, result: { cleared: true } });
    } else if (cmd === 'unload') {
      const res = await handleUnload();
      self.postMessage({ id, ok: true, result: res });
    } else {
      throw new Error(`Unknown Thermal-Q4 worker command: ${cmd}`);
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (cmd === 'init') {
      emitStatus({ state: 'error', error: msg, progressText: `Load failed: ${msg}` });
    }
    if (id !== undefined) {
      self.postMessage({ id, ok: false, error: msg });
    }
  }
};
