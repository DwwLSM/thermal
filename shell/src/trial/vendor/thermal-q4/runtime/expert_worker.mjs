// Thermal-Q4 Dedicated Expert Fetcher & 1-Layer-Ahead SPSC Prefetch Worker
// Serves micro-experts (`[gate_up_proj | down_proj]`, 1.008 MiB Q2_K or 1.320 MiB Q3_K)
// from OPFS (`FileSystemSyncAccessHandle`) or HTTP Range (`dev_server` / HF Hub)
// into a fixed 16-slot staging ring (~20.6 MiB, zero GC churn) for DISCRETE_VRAM_LRU
// (Profile B) and LOW_MEM_STREAM (Profile C).

const MAX_EXPERT_BYTES = 1351680; // Q3_K: 901,120 (gate_up) + 450,560 (down)
const STAGING_SLOTS = 16;         // Fixed 16-slot double-buffered prefetch ring (~20.6 MiB)

let sourceMode = 'http'; // 'opfs' | 'http'
let baseUrl = '';
let cacheDirName = 'thermal-q4-qwen4-35b-a3b';
let opfsDir = null;

// key = (layer << 16) | expert -> { guShard, guOffset, guBytes, dnShard, dnOffset, dnBytes, totalBytes, quant }
const expertCatalog = new Map();
// shardFilename -> FileSystemSyncAccessHandle (when sourceMode === 'opfs')
const shardHandles = new Map();

// Fixed zero-GC 16-slot SPSC staging ring for 1-layer-ahead async prefetch
const ringBuffers = Array.from({ length: STAGING_SLOTS }, () => new Uint8Array(MAX_EXPERT_BYTES));
const ringSlotKey = new Int32Array(STAGING_SLOTS).fill(-1);
const ringSlotLen = new Uint32Array(STAGING_SLOTS);
let ringCursor = 0;

// key -> slotIndex (currently staged in ringBuffers)
const stagedMap = new Map();
// key -> Promise<slotIndex> (in-flight prefetch so demand fetch joins without duplicate I/O!)
const inflightMap = new Map();

const stats = {
  prefetchRequested: 0,
  prefetchCompleted: 0,
  prefetchHits: 0,
  prefetchInflightHits: 0,
  demandReads: 0,
  bytesRead: 0,
  totalFetchMs: 0,
  fetchCalls: 0,
};

function makeKey(layerId, expertId) {
  return ((layerId & 0xFFFF) << 16) | (expertId & 0xFFFF);
}

function closeHandles() {
  for (const h of shardHandles.values()) {
    try { h.close(); } catch { /* ignore */ }
  }
  shardHandles.clear();
}

function clearRing() {
  stagedMap.clear();
  inflightMap.clear();
  ringSlotKey.fill(-1);
  ringSlotLen.fill(0);
  ringCursor = 0;
}

async function initWorker({ manifestTensors = [], baseUrl: url = '', sourceMode: mode = 'http', cacheDirName: dir = 'thermal-q4-qwen4-35b-a3b' }) {
  closeHandles();
  clearRing();
  expertCatalog.clear();
  sourceMode = mode;
  baseUrl = (url || '').replace(/\/$/, '');
  cacheDirName = dir;
  opfsDir = null;

  // Build fast catalog of all routed experts (target layers only: model.language_model.layers.*)
  const partial = new Map();
  const re = /^model\.language_model\.layers\.(\d+)\.expert\.(\d+)\.(gate_up_proj|down_proj)$/;
  for (const t of manifestTensors) {
    const m = re.exec(t.name);
    if (!m) continue;
    const layer = Number(m[1]);
    const exp = Number(m[2]);
    const kind = m[3];
    const key = makeKey(layer, exp);
    let rec = partial.get(key);
    if (!rec) {
      rec = { layer, exp, quant: t.quant };
      partial.set(key, rec);
    }
    if (kind === 'gate_up_proj') {
      rec.guShard = t.shard;
      rec.guOffset = t.offset;
      rec.guBytes = t.bytes;
    } else {
      rec.dnShard = t.shard;
      rec.dnOffset = t.offset;
      rec.dnBytes = t.bytes;
    }
  }
  for (const [key, rec] of partial.entries()) {
    if (rec.guShard && rec.dnShard) {
      rec.totalBytes = rec.guBytes + rec.dnBytes;
      expertCatalog.set(key, rec);
    }
  }

  // If OPFS mode requested, open available shard SyncAccessHandles (fallback to HTTP Range for missing shards)
  let opfsOpenCount = 0;
  if (sourceMode === 'opfs' && navigator.storage && navigator.storage.getDirectory) {
    try {
      const root = await navigator.storage.getDirectory();
      opfsDir = await root.getDirectoryHandle(cacheDirName, { create: true });
      const uniqueShards = new Set();
      for (const rec of expertCatalog.values()) {
        uniqueShards.add(rec.guShard);
        uniqueShards.add(rec.dnShard);
      }
      for (const sh of uniqueShards) {
        try {
          const fh = await opfsDir.getFileHandle(sh, { create: false });
          const handle = await fh.createSyncAccessHandle();
          shardHandles.set(sh, handle);
          opfsOpenCount++;
        } catch {
          // Shard not cached in OPFS yet -> will fallback cleanly to HTTP Range if baseUrl is set
        }
      }
    } catch {
      opfsDir = null;
    }
  }

  return {
    catalogExperts: expertCatalog.size,
    sourceMode,
    opfsOpenShards: opfsOpenCount,
    stagingSlots: STAGING_SLOTS,
    stagingMiB: Number(((STAGING_SLOTS * MAX_EXPERT_BYTES) / (1024 * 1024)).toFixed(2)),
  };
}

async function readRangeBytes(shardName, offset, byteLen, dstU8, dstOffset) {
  const handle = shardHandles.get(shardName);
  if (handle) {
    const view = dstU8.subarray(dstOffset, dstOffset + byteLen);
    const got = handle.read(view, { at: offset });
    if (got !== byteLen) {
      throw new Error(`OPFS short read on ${shardName}@${offset}: ${got}/${byteLen}`);
    }
    stats.bytesRead += byteLen;
    return;
  }
  if (!baseUrl) {
    throw new Error(`Shard ${shardName} not open in OPFS and no baseUrl provided`);
  }
  const url = `${baseUrl}/${shardName}`;
  const resp = await fetch(url, {
    headers: { Range: `bytes=${offset}-${offset + byteLen - 1}` },
  });
  if (resp.status !== 206 && resp.status !== 200) {
    throw new Error(`Range GET ${url} [${offset}-${offset + byteLen - 1}] failed: HTTP ${resp.status}`);
  }
  const buf = await resp.arrayBuffer();
  const u8 = new Uint8Array(buf);
  if (u8.byteLength < byteLen) {
    throw new Error(`HTTP short range on ${shardName}@${offset}: ${u8.byteLength}/${byteLen}`);
  }
  dstU8.set(u8.subarray(0, byteLen), dstOffset);
  stats.bytesRead += byteLen;
}

// Loads a single expert `[gate_up | down]` into `dstU8` at `dstOffset`.
// Coalesces into ONE range read whenever gate_up and down are adjacent in the same shard!
async function loadExpertInto(rec, dstU8, dstOffset) {
  if (rec.guShard === rec.dnShard && (rec.guOffset + rec.guBytes === rec.dnOffset)) {
    await readRangeBytes(rec.guShard, rec.guOffset, rec.totalBytes, dstU8, dstOffset);
  } else {
    // Issue both reads concurrently in HTTP mode or back-to-back in OPFS sync mode
    if (shardHandles.has(rec.guShard) && shardHandles.has(rec.dnShard)) {
      await readRangeBytes(rec.guShard, rec.guOffset, rec.guBytes, dstU8, dstOffset);
      await readRangeBytes(rec.dnShard, rec.dnOffset, rec.dnBytes, dstU8, dstOffset + rec.guBytes);
    } else {
      await Promise.all([
        readRangeBytes(rec.guShard, rec.guOffset, rec.guBytes, dstU8, dstOffset),
        readRangeBytes(rec.dnShard, rec.dnOffset, rec.dnBytes, dstU8, dstOffset + rec.guBytes),
      ]);
    }
  }
}

function allocStagingSlot() {
  const slot = ringCursor;
  ringCursor = (ringCursor + 1) % STAGING_SLOTS;
  const oldKey = ringSlotKey[slot];
  if (oldKey !== -1 && stagedMap.get(oldKey) === slot) {
    stagedMap.delete(oldKey);
  }
  ringSlotKey[slot] = -1;
  ringSlotLen[slot] = 0;
  return slot;
}

// Fire-and-forget 1-layer-ahead async prefetch into the fixed 16-slot SPSC staging ring.
function startPrefetch(items) {
  if (!items || !items.length) return;
  // Cap per-call prefetch to half the ring (8 slots) so we never clobber recent entries
  const limit = Math.min(items.length, STAGING_SLOTS >>> 1);
  for (let i = 0; i < limit; ++i) {
    const [layerId, expertId] = items[i];
    const key = makeKey(layerId, expertId);
    if (stagedMap.has(key) || inflightMap.has(key)) continue;
    const rec = expertCatalog.get(key);
    if (!rec) continue;

    stats.prefetchRequested++;
    const slot = allocStagingSlot();
    const p = loadExpertInto(rec, ringBuffers[slot], 0)
      .then(() => {
        ringSlotKey[slot] = key;
        ringSlotLen[slot] = rec.totalBytes;
        stagedMap.set(key, slot);
        inflightMap.delete(key);
        stats.prefetchCompleted++;
        return slot;
      })
      .catch(() => {
        inflightMap.delete(key);
        return -1;
      });
    inflightMap.set(key, p);
  }
}

// Fetches all requested cold-miss experts for the current layer in ONE zero-copy Transferable payload.
async function fetchExperts(items) {
  const t0 = performance.now();
  const n = items.length;
  if (n === 0) {
    return { buffer: new ArrayBuffer(0), metas: [], elapsedMs: 0 };
  }

  let totalBytes = 0;
  const recs = new Array(n);
  const offsets = new Array(n);
  for (let i = 0; i < n; ++i) {
    const [layerId, expertId] = items[i];
    const key = makeKey(layerId, expertId);
    const rec = expertCatalog.get(key);
    if (!rec) throw new Error(`Unknown expert L${layerId}.E${expertId}`);
    recs[i] = { key, rec };
    offsets[i] = totalBytes;
    totalBytes += rec.totalBytes;
  }

  const outBuf = new ArrayBuffer(totalBytes);
  const outU8 = new Uint8Array(outBuf);
  const metas = new Array(n);

  const jobs = new Array(n);
  for (let i = 0; i < n; ++i) {
    const { key, rec } = recs[i];
    const off = offsets[i];
    metas[i] = {
      layerId: rec.layer,
      expertId: rec.exp,
      byteOffset: off,
      byteLength: rec.totalBytes,
      guBytes: rec.guBytes,
      dnBytes: rec.dnBytes,
      quant: rec.quant,
    };

    const stagedSlot = stagedMap.get(key);
    if (stagedSlot !== undefined && ringSlotKey[stagedSlot] === key) {
      outU8.set(ringBuffers[stagedSlot].subarray(0, rec.totalBytes), off);
      stats.prefetchHits++;
      jobs[i] = Promise.resolve();
      continue;
    }

    const inflight = inflightMap.get(key);
    if (inflight) {
      stats.prefetchInflightHits++;
      jobs[i] = inflight.then(async (slot) => {
        if (slot >= 0 && ringSlotKey[slot] === key) {
          outU8.set(ringBuffers[slot].subarray(0, rec.totalBytes), off);
        } else {
          stats.demandReads++;
          await loadExpertInto(rec, outU8, off);
        }
      });
      continue;
    }

    stats.demandReads++;
    jobs[i] = loadExpertInto(rec, outU8, off);
  }

  await Promise.all(jobs);
  const elapsedMs = performance.now() - t0;
  stats.totalFetchMs += elapsedMs;
  stats.fetchCalls++;

  return { buffer: outBuf, metas, elapsedMs };
}

self.onmessage = async (ev) => {
  const { id, cmd, payload } = ev.data || {};
  try {
    if (cmd === 'init') {
      const res = await initWorker(payload || {});
      self.postMessage({ id, ok: true, result: res });
    } else if (cmd === 'prefetch') {
      startPrefetch(payload?.items || []);
      // No response needed for fire-and-forget prefetch when id is omitted
      if (id !== undefined) {
        self.postMessage({ id, ok: true, result: { queued: true } });
      }
    } else if (cmd === 'fetch_experts') {
      const res = await fetchExperts(payload?.items || []);
      self.postMessage({ id, ok: true, result: res }, [res.buffer]);
    } else if (cmd === 'reset_stats') {
      stats.prefetchRequested = 0;
      stats.prefetchCompleted = 0;
      stats.prefetchHits = 0;
      stats.prefetchInflightHits = 0;
      stats.demandReads = 0;
      stats.bytesRead = 0;
      stats.totalFetchMs = 0;
      stats.fetchCalls = 0;
      clearRing();
      self.postMessage({ id, ok: true, result: { reset: true } });
    } else if (cmd === 'stats') {
      self.postMessage({
        id,
        ok: true,
        result: {
          ...stats,
          bytesReadMiB: Number((stats.bytesRead / (1024 * 1024)).toFixed(2)),
          avgFetchMs: stats.fetchCalls > 0 ? Number((stats.totalFetchMs / stats.fetchCalls).toFixed(2)) : 0,
        },
      });
    } else if (cmd === 'close') {
      closeHandles();
      clearRing();
      self.postMessage({ id, ok: true, result: { closed: true } });
    } else {
      throw new Error(`Unknown expert worker command: ${cmd}`);
    }
  } catch (err) {
    if (id !== undefined) {
      self.postMessage({ id, ok: false, error: err && err.stack ? err.stack : String(err) });
    }
  }
};
