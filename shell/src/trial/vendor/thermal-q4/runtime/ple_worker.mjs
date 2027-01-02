// Thermal-Q4 Dedicated Layer-1 (1-indexed Layer-2) N-gram PLE Worker
// Holds an exclusive OPFS FileSystemSyncAccessHandle to `ngram.q4n` (~11.5 GB Q4_0, 0 MB GPU)
// and overlaps 16 random 72-byte reads (~1.15 KB/token) with Layer 0 GPU execution.
// Supports progressive-boot bypass when `ngram.q4n` is absent and hot-attach on completion.

import createThermalQ4Module from '../wasm/thermal-q4-st.js';

const HEAD_DIM = 128;              // ple_embed_dim (2048) / 16 heads
const Q4_0_BLOCKS_PER_ROW = 4;     // 128 / 32
const Q4_0_ROW_BYTES = 4 * 18;     // 72 bytes per 128-dim Q4_0 row
const NUM_HEADS = 16;              // 2 orders (2-gram, 3-gram) x 8 heads
const EOS_TOKEN_ID = 248044;

let mod = null;
let syncHandle = null;
let mode = 'bypass'; // 'bypass' | 'opfs'
let hashParams = null; // { multPtr, vocabPtr, offPtr, eosId }
let shardLayout = [];  // [{ offset, rows, rowStart, rowEnd }]

// Pre-allocated zero-GC scratch buffers inside Worker & WASM
let pOutRows16 = 0;
let pQ4RowIn = 0;
let pF32RowOut = 0;
const rowReadBuf = new Uint8Array(Q4_0_ROW_BYTES);
const pleVec2048 = new Float32Array(NUM_HEADS * HEAD_DIM);
const latenciesMs = [];
const batchLatenciesMs = [];
const batchUniqueReads = [];

async function ensureWasm() {
  if (mod) return mod;
  mod = await createThermalQ4Module();
  pOutRows16 = mod._malloc(16 * 8);
  pQ4RowIn = mod._malloc(Q4_0_ROW_BYTES);
  pF32RowOut = mod._malloc(HEAD_DIM * 4);
  return mod;
}

function freeHashParams() {
  if (!mod || !hashParams) return;
  if (hashParams.multPtr) mod._free(hashParams.multPtr);
  if (hashParams.vocabPtr) mod._free(hashParams.vocabPtr);
  if (hashParams.offPtr) mod._free(hashParams.offPtr);
  hashParams = null;
}

function closeHandle() {
  if (syncHandle) {
    try {
      syncHandle.close();
    } catch {
      // ignore
    }
    syncHandle = null;
  }
}

function allocCopyBytes(u8) {
  const ptr = mod._malloc(Math.max(8, u8.byteLength));
  mod.HEAPU8.set(u8, ptr);
  return ptr;
}

function readExact(handle, byteOffset, byteLen) {
  const buf = new Uint8Array(byteLen);
  const got = handle.read(buf, { at: byteOffset });
  if (got !== byteLen) {
    throw new Error(`OPFS SyncAccessHandle short read at ${byteOffset}: got ${got}/${byteLen}`);
  }
  return buf;
}

async function attachNgramOpfs({ cacheDirName = 'thermal-q4-cache', filename = 'ngram.q4n', manifestTensors = [] }) {
  await ensureWasm();
  closeHandle();
  freeHashParams();
  shardLayout = [];
  mode = 'bypass';

  if (!navigator.storage || !navigator.storage.getDirectory) {
    return { attached: false, mode: 'bypass', reason: 'OPFS unavailable' };
  }

  let fh;
  try {
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle(cacheDirName, { create: true });
    fh = await dir.getFileHandle(filename, { create: false });
  } catch {
    return { attached: false, mode: 'bypass', reason: `${filename} not in OPFS (progressive boot)` };
  }

  syncHandle = await fh.createSyncAccessHandle();
  const fileSize = syncHandle.getSize();
  if (fileSize < 64) {
    closeHandle();
    return { attached: false, mode: 'bypass', reason: `${filename} truncated` };
  }

  // Parse manifest tensor table for ngram.q4n (multipliers, vocab_sizes, offsets, shard_0..N)
  const ngTensors = manifestTensors.filter((t) => t.shard === filename);
  let multRec = null;
  let vocabRec = null;
  let offRec = null;
  const shardRecs = [];

  for (const t of ngTensors) {
    if (t.name.endsWith('layer_multipliers')) multRec = t;
    else if (t.name.endsWith('ngram_heads_vocab_sizes')) vocabRec = t;
    else if (t.name.endsWith('ngram_heads_offsets')) offRec = t;
    else if (t.name.includes('ngram_embedding.shard_')) {
      const m = /shard_(\d+)\.weight/.exec(t.name);
      shardRecs.push({ idx: m ? Number(m[1]) : shardRecs.length, rec: t });
    }
  }
  shardRecs.sort((a, b) => a.idx - b.idx);

  let rowCursor = 0;
  for (const item of shardRecs) {
    const rows = item.rec.dims[0];
    shardLayout.push({
      offset: item.rec.offset,
      rows,
      rowStart: rowCursor,
      rowEnd: rowCursor + rows,
    });
    rowCursor += rows;
  }

  if (multRec && vocabRec && offRec) {
    const multBytes = readExact(syncHandle, multRec.offset, multRec.bytes);
    const vocabBytes = readExact(syncHandle, vocabRec.offset, vocabRec.bytes);
    const offBytes = readExact(syncHandle, offRec.offset, offRec.bytes);
    hashParams = {
      multPtr: allocCopyBytes(multBytes),
      vocabPtr: allocCopyBytes(vocabBytes),
      offPtr: allocCopyBytes(offBytes),
      eosId: EOS_TOKEN_ID,
    };
  } else {
    hashParams = { multPtr: 0, vocabPtr: 0, offPtr: 0, eosId: EOS_TOKEN_ID };
  }

  mode = shardLayout.length > 0 ? 'opfs' : 'bypass';
  return {
    attached: mode === 'opfs',
    mode,
    fileBytes: fileSize,
    shardCount: shardLayout.length,
    totalRows: rowCursor,
  };
}

function findShardForRow(globalRow) {
  // Binary search across sorted contiguous shards (O(log 128) = <= 7 steps)
  let lo = 0;
  let hi = shardLayout.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const s = shardLayout[mid];
    if (globalRow < s.rowStart) hi = mid - 1;
    else if (globalRow >= s.rowEnd) lo = mid + 1;
    else return s;
  }
  return null;
}

function lookupToken({ tok_m2, tok_m1, tok_0 }) {
  const t0 = performance.now();
  if (mode !== 'opfs' || !syncHandle || shardLayout.length === 0) {
    pleVec2048.fill(0);
    return {
      mode: 'bypass',
      elapsedMs: performance.now() - t0,
      pleVec: new Float32Array(pleVec2048),
      rowIds: null,
    };
  }

  mod._thermal_q4_ple_hash_c(
    hashParams.multPtr,
    hashParams.vocabPtr,
    hashParams.offPtr,
    hashParams.eosId,
    tok_m2 >>> 0,
    tok_m1 >>> 0,
    tok_0 >>> 0,
    pOutRows16
  );

  const rowIdsU64 = new BigUint64Array(mod.HEAPU8.buffer, pOutRows16, NUM_HEADS);
  const totalRows = shardLayout[shardLayout.length - 1].rowEnd;
  const rowIds = new Array(NUM_HEADS);

  for (let h = 0; h < NUM_HEADS; ++h) {
    let r = Number(rowIdsU64[h]);
    if (r >= totalRows) r = r % totalRows; // Safe modulo for sliced/synthetic fixtures
    rowIds[h] = r;
    const sh = findShardForRow(r);
    const localRow = r - sh.rowStart;
    const fileOff = sh.offset + localRow * Q4_0_ROW_BYTES;
    syncHandle.read(rowReadBuf, { at: fileOff });

    mod.HEAPU8.set(rowReadBuf, pQ4RowIn);
    mod._thermal_q4_dequant_q4_0_row_c(pQ4RowIn, HEAD_DIM, pF32RowOut);
    const decoded = new Float32Array(mod.HEAPF32.buffer, pF32RowOut, HEAD_DIM);
    pleVec2048.set(decoded, h * HEAD_DIM);
  }

  const elapsedMs = performance.now() - t0;
  latenciesMs.push(elapsedMs);
  return {
    mode: 'opfs',
    elapsedMs,
    pleVec: new Float32Array(pleVec2048),
    rowIds,
  };
}

// Upfront batched PLE lookup for B = 1 + K candidate tokens in ONE Worker call!
// Computes all B * 16 row IDs, deduplicates repeated rows across tokens, and sorts
// unique file offsets in ascending LBA order to maximize NVMe / OS page-cache locality.
function lookupBatch({ triplets = [] }) {
  const t0 = performance.now();
  const B = triplets.length;
  const outBatch = new Float32Array(B * NUM_HEADS * HEAD_DIM);
  if (B === 0 || mode !== 'opfs' || !syncHandle || shardLayout.length === 0) {
    return {
      mode: mode === 'opfs' ? 'opfs' : 'bypass',
      batchSize: B,
      uniqueReads: 0,
      elapsedMs: performance.now() - t0,
      pleVecBatch: outBatch,
    };
  }

  const totalRows = shardLayout[shardLayout.length - 1].rowEnd;
  // Map globalRow -> { fileOff, targets: [outFloatOffset, ...] }
  const uniqueMap = new Map();

  for (let b = 0; b < B; ++b) {
    const [tok_m2, tok_m1, tok_0] = triplets[b];
    mod._thermal_q4_ple_hash_c(
      hashParams.multPtr,
      hashParams.vocabPtr,
      hashParams.offPtr,
      hashParams.eosId,
      tok_m2 >>> 0,
      tok_m1 >>> 0,
      tok_0 >>> 0,
      pOutRows16
    );
    const rowIdsU64 = new BigUint64Array(mod.HEAPU8.buffer, pOutRows16, NUM_HEADS);
    const tokBase = b * NUM_HEADS * HEAD_DIM;
    for (let h = 0; h < NUM_HEADS; ++h) {
      let r = Number(rowIdsU64[h]);
      if (r >= totalRows) r = r % totalRows;
      let entry = uniqueMap.get(r);
      if (!entry) {
        const sh = findShardForRow(r);
        const fileOff = sh.offset + (r - sh.rowStart) * Q4_0_ROW_BYTES;
        entry = { fileOff, targets: [tokBase + h * HEAD_DIM] };
        uniqueMap.set(r, entry);
      } else {
        entry.targets.push(tokBase + h * HEAD_DIM);
      }
    }
  }

  // Sort unique reads in ascending file-offset order for better NVMe / OS prefetch locality
  const reads = Array.from(uniqueMap.values());
  reads.sort((a, b) => a.fileOff - b.fileOff);

  for (let i = 0; i < reads.length; ++i) {
    const item = reads[i];
    syncHandle.read(rowReadBuf, { at: item.fileOff });
    mod.HEAPU8.set(rowReadBuf, pQ4RowIn);
    mod._thermal_q4_dequant_q4_0_row_c(pQ4RowIn, HEAD_DIM, pF32RowOut);
    const decoded = new Float32Array(mod.HEAPF32.buffer, pF32RowOut, HEAD_DIM);
    const tgts = item.targets;
    for (let j = 0; j < tgts.length; ++j) {
      outBatch.set(decoded, tgts[j]);
    }
  }

  const elapsedMs = performance.now() - t0;
  batchLatenciesMs.push(elapsedMs);
  batchUniqueReads.push(reads.length);
  return {
    mode: 'opfs',
    batchSize: B,
    uniqueReads: reads.length,
    elapsedMs,
    pleVecBatch: outBatch,
  };
}

function summarizeMs(arr) {
  if (arr.length === 0) return { count: 0, p50Ms: 0, p95Ms: 0, maxMs: 0 };
  const sorted = [...arr].sort((a, b) => a - b);
  const p50 = sorted[Math.floor(sorted.length * 0.5)];
  const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
  return {
    count: sorted.length,
    p50Ms: Number(p50.toFixed(3)),
    p95Ms: Number(p95.toFixed(3)),
    maxMs: Number(sorted[sorted.length - 1].toFixed(3)),
  };
}

function computeStats() {
  const single = summarizeMs(latenciesMs);
  const batch = summarizeMs(batchLatenciesMs);
  const avgUnique = batchUniqueReads.length
    ? Number((batchUniqueReads.reduce((a, b) => a + b, 0) / batchUniqueReads.length).toFixed(1))
    : 0;
  return { ...single, batch: { ...batch, avgUniqueReads: avgUnique } };
}

async function syncNgramFromUrl({
  cacheDirName = 'thermal-q4-cache',
  filename = 'ngram.q4n',
  baseUrl,
  expectedBytes = 0,
  manifestTensors = [],
  chunkBytes = 16 * 1024 * 1024,
}) {
  if (!navigator.storage || !navigator.storage.getDirectory) {
    throw new Error('OPFS unavailable for ngram.q4n sync');
  }
  const root = await navigator.storage.getDirectory();
  const dir = await root.getDirectoryHandle(cacheDirName, { create: true });

  // Check if already fully cached in OPFS
  try {
    const existingFh = await dir.getFileHandle(filename, { create: false });
    const existingFile = await existingFh.getFile();
    if (expectedBytes > 0 && existingFile.size === expectedBytes) {
      // Check no incomplete .sync.json marker remains
      let incomplete = false;
      try {
        await dir.getFileHandle(`${filename}.sync`, { create: false });
        incomplete = true;
      } catch { /* complete */ }
      if (!incomplete) {
        const att = await attachNgramOpfs({ cacheDirName, filename, manifestTensors });
        return { synced: true, fromOpfs: true, ...att };
      }
    }
  } catch { /* cache miss */ }

  if (!baseUrl) {
    throw new Error(`Missing ${filename} in OPFS and no baseUrl provided`);
  }
  const url = baseUrl.replace(/\/$/, '') + '/' + filename;
  let totalBytes = expectedBytes;
  if (!totalBytes) {
    const head = await fetch(url, { method: 'HEAD' });
    if (!head.ok) throw new Error(`HEAD ${url} failed: HTTP ${head.status}`);
    totalBytes = Number(head.headers.get('Content-Length') || '0');
  }
  if (!totalBytes) throw new Error(`Unknown size for ${url}`);

  // Close any open handle before writing
  closeHandle();

  // Resume offset from small marker file if present
  let offset = 0;
  const markerName = `${filename}.sync`;
  try {
    const mfh = await dir.getFileHandle(markerName, { create: false });
    const txt = await (await mfh.getFile()).text();
    const meta = JSON.parse(txt);
    if (meta.totalBytes === totalBytes && meta.offset > 0 && meta.offset <= totalBytes) {
      offset = meta.offset;
    }
  } catch { /* fresh download */ }

  const fh = await dir.getFileHandle(filename, { create: true });
  const sh = await fh.createSyncAccessHandle();
  if (offset === 0 || sh.getSize() < offset) {
    offset = 0;
    sh.truncate(totalBytes);
  }

  const mfh = await dir.getFileHandle(markerName, { create: true });
  const msh = await mfh.createSyncAccessHandle();
  const saveMarker = (off) => {
    const bytes = new TextEncoder().encode(JSON.stringify({ totalBytes, offset: off }));
    msh.truncate(bytes.byteLength);
    msh.write(bytes, { at: 0 });
  };
  saveMarker(offset);

  try {
    while (offset < totalBytes) {
      const end = Math.min(offset + chunkBytes - 1, totalBytes - 1);
      const resp = await fetch(url, { headers: { Range: `bytes=${offset}-${end}` } });
      if (resp.status !== 206 && resp.status !== 200) {
        throw new Error(`Range GET ${url} [${offset}-${end}] failed: HTTP ${resp.status}`);
      }
      const chunk = new Uint8Array(await resp.arrayBuffer());
      sh.write(chunk, { at: offset });
      offset += chunk.byteLength;
      if ((offset % (64 * 1024 * 1024)) === 0 || offset >= totalBytes) {
        saveMarker(offset);
      }
      self.postMessage({
        type: 'progress',
        phase: 'sync_ngram',
        filename,
        loaded: offset,
        total: totalBytes,
      });
      if (resp.status === 200) break;
    }
    sh.flush();
    sh.close();
    msh.close();
    try { await dir.removeEntry(markerName); } catch { /* ignore */ }
  } catch (err) {
    try { sh.close(); } catch { /* ignore */ }
    try { msh.close(); } catch { /* ignore */ }
    throw err;
  }

  const att = await attachNgramOpfs({ cacheDirName, filename, manifestTensors });
  return { synced: true, fromOpfs: false, ...att };
}

self.onmessage = async (ev) => {
  const { id, cmd, payload } = ev.data || {};
  try {
    if (cmd === 'init' || cmd === 'hot_attach') {
      const res = await attachNgramOpfs(payload || {});
      self.postMessage({ id, ok: true, result: res });
    } else if (cmd === 'sync_from_url') {
      const res = await syncNgramFromUrl(payload || {});
      self.postMessage({ id, ok: true, result: res });
    } else if (cmd === 'lookup') {
      const res = lookupToken(payload);
      self.postMessage({ id, ok: true, result: res }, [res.pleVec.buffer]);
    } else if (cmd === 'lookup_batch') {
      const res = lookupBatch(payload || {});
      self.postMessage({ id, ok: true, result: res }, [res.pleVecBatch.buffer]);
    } else if (cmd === 'reset_stats') {
      latenciesMs.length = 0;
      batchLatenciesMs.length = 0;
      batchUniqueReads.length = 0;
      self.postMessage({ id, ok: true, result: { reset: true } });
    } else if (cmd === 'stats') {
      self.postMessage({ id, ok: true, result: { mode, ...computeStats() } });
    } else if (cmd === 'close') {
      closeHandle();
      freeHashParams();
      self.postMessage({ id, ok: true, result: { closed: true } });
    } else {
      throw new Error(`Unknown PLE worker command: ${cmd}`);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: err && err.stack ? err.stack : String(err) });
  }
};
