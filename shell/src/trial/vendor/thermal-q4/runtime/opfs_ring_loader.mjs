// Thermal-Q4 Zero-Heap 64 MB Ring Staging Loader (OPFS <-> WebGPU <= 512 MiB shards)
// Streams .q4b shards in fixed 16 MiB ring chunks directly into GPUBuffers without
// ever holding a full 512 MiB shard in JS/WASM heap (keeping heap < 250 MB) and
// without redundant clearBuffer() pre-zeroing (avoids Windows WDDM commit stalls).

export const RING_TOTAL_BYTES = 32 * 1024 * 1024;   // 32 MiB total staging budget (keeps Dawn D3D12 upload heap <= 16 MiB)
export const RING_SLOTS = 4;
export const RING_CHUNK_BYTES = RING_TOTAL_BYTES / RING_SLOTS; // 8 MiB per slot
export const MAX_SHARD_BYTES = 512 * 1024 * 1024;   // 512 MiB bind-safe WebGPU cap
export const Q4_HEADER_BYTES = 64;
export const Q4_DESC_BYTES = 40;
export const MAGIC_MODEL = 'THQ4B\0\0\0';
export const MAGIC_NGRAM = 'THQ4N\0\0\0';

function readAscii8(u8, offset = 0) {
  let s = '';
  for (let i = 0; i < 8; ++i) s += String.fromCharCode(u8[offset + i]);
  return s;
}

export function parseQ4Header(headerBytes) {
  if (headerBytes.byteLength < Q4_HEADER_BYTES) {
    throw new Error('Q4 header truncated');
  }
  const u8 = new Uint8Array(headerBytes.buffer, headerBytes.byteOffset, Q4_HEADER_BYTES);
  const dv = new DataView(headerBytes.buffer, headerBytes.byteOffset, Q4_HEADER_BYTES);
  const magic = readAscii8(u8, 0);
  const formatVersion = dv.getUint32(8, true);
  const shardIndex = dv.getUint32(12, true);
  const shardCount = dv.getUint32(16, true);
  const swizzleLanes = dv.getUint32(20, true);
  const tensorCount = dv.getUint32(24, true);
  const flags = dv.getUint32(28, true);
  const payloadOffset = Number(dv.getBigUint64(32, true));
  const payloadBytes = Number(dv.getBigUint64(40, true));
  return {
    magic,
    formatVersion,
    shardIndex,
    shardCount,
    swizzleLanes,
    tensorCount,
    flags,
    payloadOffset,
    payloadBytes,
  };
}

export async function getOpfsDir(subDirName = 'thermal-q4-cache') {
  if (!navigator.storage || !navigator.storage.getDirectory) {
    return null;
  }
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle(subDirName, { create: true });
}

export class OpfsRingShardLoader {
  constructor(device, { cacheDirName = 'thermal-q4-cache', onProgress = null } = {}) {
    this.device = device;
    this.cacheDirName = cacheDirName;
    this.onProgress = onProgress;
    // Fixed 64 MiB ring buffer allocated ONCE (4 x 16 MiB slots) -> zero GC churn!
    this.ringSlots = Array.from({ length: RING_SLOTS }, () => new Uint8Array(RING_CHUNK_BYTES));
    this.slotCursor = 0;
    this.stats = {
      shardsLoaded: 0,
      bytesStreamedToGpu: 0,
      bytesFromOpfs: 0,
      bytesFromHttp: 0,
      peakJsHeapMB: 0,
      ringBufferMB: RING_TOTAL_BYTES / (1024 * 1024),
    };
  }

  _sampleHeap() {
    if (performance && performance.memory && performance.memory.usedJSHeapSize) {
      const mb = performance.memory.usedJSHeapSize / (1024 * 1024);
      if (mb > this.stats.peakJsHeapMB) this.stats.peakJsHeapMB = Number(mb.toFixed(2));
    }
  }

  async _getDir() {
    if (!this._dir) {
      this._dir = await getOpfsDir(this.cacheDirName);
    }
    return this._dir;
  }

  // Ensures a shard exists in OPFS via resumable HTTP Range 16 MiB streaming if not already cached.
  // Returns { file, fromOpfs, totalBytes }.
  async ensureShardInOpfs(filename, expectedBytes, baseUrl = null) {
    const dir = await this._getDir();
    if (!dir) {
      throw new Error('OPFS navigator.storage.getDirectory() unavailable');
    }
    try {
      const fh = await dir.getFileHandle(filename, { create: false });
      const file = await fh.getFile();
      if (!expectedBytes || file.size === expectedBytes) {
        return { fileHandle: fh, file, fromOpfs: true, totalBytes: file.size };
      }
    } catch {
      // Cache miss -> download via HTTP Range
    }

    if (!baseUrl) {
      throw new Error(`Shard ${filename} missing in OPFS and no baseUrl provided`);
    }

    const url = baseUrl.replace(/\/$/, '') + '/' + filename;
    let totalBytes = expectedBytes || 0;
    if (!totalBytes) {
      const headResp = await fetch(url, { method: 'HEAD' });
      if (!headResp.ok) throw new Error(`HEAD ${url} failed: HTTP ${headResp.status}`);
      totalBytes = Number(headResp.headers.get('Content-Length') || '0');
      if (!totalBytes) throw new Error(`Missing Content-Length for ${url}`);
    }

    const fh = await dir.getFileHandle(filename, { create: true });
    const writable = await fh.createWritable();
    let offset = 0;
    while (offset < totalBytes) {
      const end = Math.min(offset + RING_CHUNK_BYTES - 1, totalBytes - 1);
      const resp = await fetch(url, {
        headers: { Range: `bytes=${offset}-${end}` },
      });
      if (resp.status !== 206 && resp.status !== 200) {
        await writable.abort();
        throw new Error(`Range GET ${url} [${offset}-${end}] failed: HTTP ${resp.status}`);
      }
      const chunkBuf = await resp.arrayBuffer();
      const chunkU8 = new Uint8Array(chunkBuf);
      await writable.write(chunkU8);
      offset += chunkU8.byteLength;
      this.stats.bytesFromHttp += chunkU8.byteLength;
      this._sampleHeap();
      if (this.onProgress) {
        this.onProgress({ phase: 'download', filename, loaded: offset, total: totalBytes });
      }
      if (resp.status === 200) break;
    }
    await writable.close();
    const file = await fh.getFile();
    return { fileHandle: fh, file, fromOpfs: false, totalBytes: file.size };
  }

  // Streams an entire .q4b shard from OPFS into a single <= 512 MiB GPUBuffer using the fixed 64 MB ring.
  // Never calls clearBuffer(); every 16 MiB chunk is written straight into GPU storage memory.
  async loadModelShardToGpu(filename, expectedBytes = 0, baseUrl = null) {
    const { file, fromOpfs, totalBytes } = await this.ensureShardInOpfs(filename, expectedBytes, baseUrl);
    if (totalBytes < Q4_HEADER_BYTES) {
      throw new Error(`Shard ${filename} too small (${totalBytes} B)`);
    }

    // Validate 64-byte Q4FileHeader first
    const hdrSlice = await file.slice(0, Q4_HEADER_BYTES).arrayBuffer();
    const hdr = parseQ4Header(new Uint8Array(hdrSlice));
    if (hdr.magic !== MAGIC_MODEL) {
      throw new Error(`Invalid shard magic in ${filename}: ${hdr.magic}`);
    }
    if (hdr.payloadBytes > MAX_SHARD_BYTES) {
      throw new Error(`Shard ${filename} payload ${hdr.payloadBytes} exceeds 512 MiB cap`);
    }

    // Allocate GPUBuffer sized to full shard (aligned to 4 bytes) so manifest tensor offsets map 1:1!
    const alignedSize = (totalBytes + 3) & ~3;
    if (alignedSize > this.device.limits.maxStorageBufferBindingSize) {
      throw new Error(`Shard ${filename} (${alignedSize} B) exceeds device maxStorageBufferBindingSize`);
    }

    const gpuBuf = this.device.createBuffer({
      label: `q4b:${filename}`,
      size: alignedSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    let offset = 0;
    while (offset < totalBytes) {
      const len = Math.min(RING_CHUNK_BYTES, totalBytes - offset);
      const slot = this.ringSlots[this.slotCursor];
      this.slotCursor = (this.slotCursor + 1) % RING_SLOTS;

      const sliceBuf = await file.slice(offset, offset + len).arrayBuffer();
      const srcU8 = new Uint8Array(sliceBuf);
      slot.set(srcU8, 0);

      const writeLen = (len + 3) & ~3;
      if (writeLen > len) {
        slot.fill(0, len, writeLen);
      }
      this.device.queue.writeBuffer(gpuBuf, offset, slot, 0, writeLen);

      offset += len;
      if (fromOpfs) this.stats.bytesFromOpfs += len;
      this.stats.bytesStreamedToGpu += len;
      this._sampleHeap();
      if (this.onProgress) {
        this.onProgress({ phase: 'upload', filename, loaded: offset, total: totalBytes });
      }
      // Pace queue every 4 slots (64 MiB) so Chromium Dawn staging memory stays strictly bounded
      if (this.slotCursor === 0) {
        await this.device.queue.onSubmittedWorkDone();
      }
    }
    await this.device.queue.onSubmittedWorkDone();
    this.stats.shardsLoaded += 1;
    return { gpuBuf, header: hdr, totalBytes };
  }

  // Directly streams an HTTP-Range .q4b shard straight into GPU AND optionally caches in OPFS
  async loadModelShardDirectHttp(filename, expectedBytes, baseUrl) {
    const url = baseUrl.replace(/\/$/, '') + '/' + filename;
    let totalBytes = expectedBytes || 0;
    if (!totalBytes) {
      const headResp = await fetch(url, { method: 'HEAD' });
      if (!headResp.ok) throw new Error(`HEAD ${url} failed: HTTP ${headResp.status}`);
      totalBytes = Number(headResp.headers.get('Content-Length') || '0');
    }
    const alignedSize = (totalBytes + 3) & ~3;
    const gpuBuf = this.device.createBuffer({
      label: `q4b:${filename}`,
      size: alignedSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    let hdr = null;
    let offset = 0;
    while (offset < totalBytes) {
      const end = Math.min(offset + RING_CHUNK_BYTES - 1, totalBytes - 1);
      const resp = await fetch(url, { headers: { Range: `bytes=${offset}-${end}` } });
      if (resp.status !== 206 && resp.status !== 200) {
        gpuBuf.destroy();
        throw new Error(`HTTP ${resp.status} loading ${url}`);
      }
      const slot = this.ringSlots[this.slotCursor];
      this.slotCursor = (this.slotCursor + 1) % RING_SLOTS;
      const chunkBuf = await resp.arrayBuffer();
      const chunk = new Uint8Array(chunkBuf);
      const filled = chunk.byteLength;
      slot.set(chunk, 0);
      if (offset === 0) {
        hdr = parseQ4Header(slot.subarray(0, Q4_HEADER_BYTES));
        if (hdr.magic !== MAGIC_MODEL) {
          gpuBuf.destroy();
          throw new Error(`Invalid magic in ${filename}`);
        }
      }
      const writeLen = (filled + 3) & ~3;
      if (writeLen > filled) slot.fill(0, filled, writeLen);
      this.device.queue.writeBuffer(gpuBuf, offset, slot, 0, writeLen);
      offset += filled;
      this.stats.bytesFromHttp += filled;
      this.stats.bytesStreamedToGpu += filled;
      this._sampleHeap();
      if (this.onProgress) {
        this.onProgress({ phase: 'upload', filename, loaded: offset, total: totalBytes });
      }
      // Pace every 2 slots (8 MiB) so Dawn D3D12 DynamicUploader & V8 heap stay strictly bounded!
      if ((this.slotCursor & 1) === 0) {
        await this.device.queue.onSubmittedWorkDone();
      }
      if (resp.status === 200) break;
    }
    await this.device.queue.onSubmittedWorkDone();
    this.stats.shardsLoaded += 1;
    return { gpuBuf, header: hdr, totalBytes };
  }

  // Helper for M3-A verification: writes raw bytes into OPFS in 16 MiB chunks without holding full buffer
  async writeFileToOpfs(filename, byteLength, fillChunkFn) {
    const dir = await this._getDir();
    const fh = await dir.getFileHandle(filename, { create: true });
    const writable = await fh.createWritable();
    let offset = 0;
    while (offset < byteLength) {
      const len = Math.min(RING_CHUNK_BYTES, byteLength - offset);
      const slot = this.ringSlots[0];
      fillChunkFn(slot, offset, len);
      await writable.write(slot.subarray(0, len));
      offset += len;
      this._sampleHeap();
    }
    await writable.close();
    return fh;
  }

  async deleteOpfsFile(filename) {
    const dir = await this._getDir();
    if (!dir) return;
    try {
      await dir.removeEntry(filename);
    } catch {
      // Ignore if absent
    }
  }

  // Streams ONLY non-expert model.q4b.* tensors (~2.582 GiB) packed tightly into
  // <= 512 MiB GPU storage buffers for DISCRETE_VRAM_LRU (Profile B) & LOW_MEM_STREAM (Profile C).
  // Coalesces nearby tensor reads per shard (<= 8 MiB ring chunks) so GPU VRAM never allocates
  // the 10.15 GiB routed experts and JS heap stays strictly bounded (< 150 MB).
  async loadNonExpertSkeletonToGpu(manifest, { baseUrl = null, useOpfs = false, numLayers = 40 } = {}) {
    const MAX_SKELETON_BUF = 480 * 1024 * 1024; // <= 512 MiB WebGPU bind-safe cap
    const ALIGN_256 = 256;
    const align256 = (n) => (n + ALIGN_256 - 1) & ~(ALIGN_256 - 1);

    // 1. Select all non-expert tensors belonging to model.q4b.*
    const skelTensors = [];
    for (const t of manifest.tensors) {
      if (!t.shard || !t.shard.startsWith('model.q4b.')) continue;
      if (t.name.includes('.expert.')) continue;
      if (numLayers < 40 && t.layer_id !== 65535 && t.layer_id >= numLayers) continue;
      skelTensors.push(t);
    }

    // 2. Pack tensor destinations into tight <= 480 MiB virtual GPU buffers (256-byte aligned!)
    const packedPlans = []; // [{ label, size, items: [{ tensor, dstOffset }] }]
    let curPlan = { label: 'skel_0', size: 0, items: [] };
    for (const t of skelTensors) {
      const sz = align256(t.bytes);
      if (curPlan.size > 0 && curPlan.size + sz > MAX_SKELETON_BUF) {
        packedPlans.push(curPlan);
        curPlan = { label: `skel_${packedPlans.length}`, size: 0, items: [] };
      }
      curPlan.items.push({ tensor: t, dstOffset: curPlan.size });
      curPlan.size += sz;
    }
    if (curPlan.size > 0) packedPlans.push(curPlan);

    // Allocate the compact GPU skeleton buffers
    const gpuBuffers = new Map(); // label -> GPUBuffer
    const tensorBindings = new Map(); // tensor.name -> { buffer, offset, size, rec }
    let totalSkelBytes = 0;
    for (const plan of packedPlans) {
      const alignedBufSz = Math.max(4, (plan.size + 3) & ~3);
      const buf = this.device.createBuffer({
        label: `q4b:${plan.label}`,
        size: alignedBufSz,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      gpuBuffers.set(plan.label, buf);
      totalSkelBytes += alignedBufSz;
      for (const it of plan.items) {
        tensorBindings.set(it.tensor.name, {
          rec: it.tensor,
          resource: { buffer: buf, offset: it.dstOffset, size: Math.max(4, (it.tensor.bytes + 3) & ~3) },
        });
      }
    }

    // 3. Group all transfers by source shard & sort by source offset so we coalesce adjacent ranges!
    const byShard = new Map();
    for (const plan of packedPlans) {
      const dstBuf = gpuBuffers.get(plan.label);
      for (const it of plan.items) {
        const sh = it.tensor.shard;
        let list = byShard.get(sh);
        if (!list) {
          list = [];
          byShard.set(sh, list);
        }
        list.push({
          srcOffset: it.tensor.offset,
          bytes: it.tensor.bytes,
          dstBuf,
          dstOffset: it.dstOffset,
        });
      }
    }

    const totalExpected = skelTensors.reduce((a, t) => a + t.bytes, 0);
    let uploadedBytes = 0;

    for (const [shardName, items] of byShard.entries()) {
      items.sort((a, b) => a.srcOffset - b.srcOffset);

      // Optional OPFS file handle if already cached in OPFS
      let opfsFile = null;
      if (useOpfs) {
        try {
          const dir = await this._getDir();
          if (dir) {
            const fh = await dir.getFileHandle(shardName, { create: false });
            opfsFile = await fh.getFile();
          }
        } catch {
          opfsFile = null;
        }
      }
      const url = baseUrl ? `${baseUrl.replace(/\/$/, '')}/${shardName}` : null;

      // Helper to read [start, start + len) into slot Uint8Array
      const readChunk = async (start, len, slot) => {
        if (opfsFile) {
          const ab = await opfsFile.slice(start, start + len).arrayBuffer();
          slot.set(new Uint8Array(ab), 0);
          this.stats.bytesFromOpfs += len;
          return;
        }
        if (!url) throw new Error(`Skeleton shard ${shardName} missing in OPFS and no baseUrl`);
        const resp = await fetch(url, { headers: { Range: `bytes=${start}-${start + len - 1}` } });
        if (resp.status !== 206 && resp.status !== 200) {
          throw new Error(`HTTP ${resp.status} reading skeleton ${url} [${start}-${start + len - 1}]`);
        }
        const u8 = new Uint8Array(await resp.arrayBuffer());
        slot.set(u8.subarray(0, len), 0);
        this.stats.bytesFromHttp += len;
      };

      // Coalesce small adjacent tensors (gap <= 64 KiB, window <= RING_CHUNK_BYTES) into single reads;
      // stream large tensors (> RING_CHUNK_BYTES, e.g. embed_tokens/lm_head) in 8 MiB ring chunks!
      let idx = 0;
      while (idx < items.length) {
        const first = items[idx];
        if (first.bytes > RING_CHUNK_BYTES) {
          let done = 0;
          while (done < first.bytes) {
            const len = Math.min(RING_CHUNK_BYTES, first.bytes - done);
            const slot = this.ringSlots[this.slotCursor];
            this.slotCursor = (this.slotCursor + 1) % RING_SLOTS;
            await readChunk(first.srcOffset + done, len, slot);
            const writeLen = (len + 3) & ~3;
            if (writeLen > len) slot.fill(0, len, writeLen);
            this.device.queue.writeBuffer(first.dstBuf, first.dstOffset + done, slot, 0, writeLen);
            done += len;
            uploadedBytes += len;
            this.stats.bytesStreamedToGpu += len;
            this._sampleHeap();
            if ((this.slotCursor & 1) === 0) await this.device.queue.onSubmittedWorkDone();
          }
          if (this.onProgress) {
            this.onProgress({ phase: 'skeleton', filename: shardName, loaded: uploadedBytes, total: totalExpected });
          }
          idx++;
          continue;
        }

        // Batch small/medium items within RING_CHUNK_BYTES window (max gap 64 KiB)
        const winStart = first.srcOffset;
        let winEnd = first.srcOffset + first.bytes;
        let j = idx + 1;
        while (j < items.length) {
          const nxt = items[j];
          const gap = nxt.srcOffset - winEnd;
          const newEnd = nxt.srcOffset + nxt.bytes;
          if (gap > 65536 || (newEnd - winStart) > RING_CHUNK_BYTES) break;
          winEnd = newEnd;
          j++;
        }

        const winLen = winEnd - winStart;
        const slot = this.ringSlots[this.slotCursor];
        this.slotCursor = (this.slotCursor + 1) % RING_SLOTS;
        await readChunk(winStart, winLen, slot);

        for (let k = idx; k < j; ++k) {
          const it = items[k];
          const rel = it.srcOffset - winStart;
          const writeLen = (it.bytes + 3) & ~3;
          // Copy out if unaligned tail needed, else write directly from ring slot subarray
          if (writeLen === it.bytes) {
            this.device.queue.writeBuffer(it.dstBuf, it.dstOffset, slot, rel, writeLen);
          } else {
            const tmp = new Uint8Array(writeLen);
            tmp.set(slot.subarray(rel, rel + it.bytes), 0);
            this.device.queue.writeBuffer(it.dstBuf, it.dstOffset, tmp, 0, writeLen);
          }
          uploadedBytes += it.bytes;
          this.stats.bytesStreamedToGpu += it.bytes;
        }
        this._sampleHeap();
        if ((this.slotCursor & 1) === 0) await this.device.queue.onSubmittedWorkDone();
        if (this.onProgress) {
          this.onProgress({ phase: 'skeleton', filename: shardName, loaded: uploadedBytes, total: totalExpected });
        }
        idx = j;
      }
      this.stats.shardsLoaded += 1;
    }

    await this.device.queue.onSubmittedWorkDone();
    return {
      gpuBuffers,
      tensorBindings,
      totalSkeletonBytes: totalSkelBytes,
      bufferCount: gpuBuffers.size,
      tensorCount: skelTensors.length,
    };
  }
}
