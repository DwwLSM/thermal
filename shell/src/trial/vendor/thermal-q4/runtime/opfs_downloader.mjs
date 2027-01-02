// Thermal-Q4 Resumable CORS + HTTP-Range OPFS Shard Downloader
// Targets Hugging Face Hub or local Range dev servers via configurable `baseUrl`.
// Features:
//   - navigator.storage.estimate() quota preflight check
//   - Resumable 16 MiB HTTP Range streaming with `.sync` checkpoints & AbortSignal cancellation
//   - O(1)-RAM streaming SHA-256 verification via C++23 WASM FIPS 180-4 SHA-256
//   - Persisted `verified_shards.json` metadata in OPFS so repeat boots skip re-hashing cached shards
//   - Progressive boot helper (core model + tokenizer first; `ngram.q4n` background sync & hot-attach)

const DEFAULT_CHUNK_BYTES = 16 * 1024 * 1024; // 16 MiB streaming chunks (O(1) RAM)
const VERIFIED_META_FILE = 'verified_shards.json';

function normalizeBaseUrl(baseUrl) {
  return String(baseUrl || '').trim().replace(/\/+$/, '');
}

function makeAbortError(msg = 'Download aborted') {
  const err = new Error(msg);
  err.name = 'AbortError';
  return err;
}

// Streaming SHA-256 wrapper backed by C++23 WASM `_thermal_q4_sha256_*` (O(1) heap for 10+ GiB files!)
// Falls back to pure-JS FIPS 180-4 incremental hasher if wasmMod is omitted.
class StreamingSha256 {
  constructor(wasmMod = null) {
    this.mod = wasmMod && wasmMod._thermal_q4_sha256_reset ? wasmMod : null;
    this.pBuf = 0;
    this.pBufCap = 0;
    if (!this.mod) {
      this._initJs();
    } else {
      this.mod._thermal_q4_sha256_reset();
    }
  }

  _initJs() {
    this._h = new Uint32Array([
      0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ]);
    this._buf = new Uint8Array(64);
    this._bufLen = 0;
    this._totalBytes = 0;
    this._w = new Uint32Array(64);
    this._k = StreamingSha256._K;
  }

  _transformJs(block, offset) {
    const w = this._w;
    const K = this._k;
    for (let i = 0; i < 16; ++i) {
      const j = offset + i * 4;
      w[i] = ((block[j] << 24) | (block[j + 1] << 16) | (block[j + 2] << 8) | block[j + 3]) >>> 0;
    }
    for (let i = 16; i < 64; ++i) {
      const s0 = (((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^ ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^ (w[i - 15] >>> 3)) >>> 0;
      const s1 = (((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^ ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^ (w[i - 2] >>> 10)) >>> 0;
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let [a, b, c, d, e, f, g, h] = this._h;
    for (let i = 0; i < 64; ++i) {
      const S1 = (((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7))) >>> 0;
      const ch = ((e & f) ^ (~e & g)) >>> 0;
      const t1 = (h + S1 + ch + K[i] + w[i]) >>> 0;
      const S0 = (((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10))) >>> 0;
      const maj = ((a & b) ^ (a & c) ^ (b & c)) >>> 0;
      const t2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + t1) >>> 0;
      d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    this._h[0] = (this._h[0] + a) >>> 0;
    this._h[1] = (this._h[1] + b) >>> 0;
    this._h[2] = (this._h[2] + c) >>> 0;
    this._h[3] = (this._h[3] + d) >>> 0;
    this._h[4] = (this._h[4] + e) >>> 0;
    this._h[5] = (this._h[5] + f) >>> 0;
    this._h[6] = (this._h[6] + g) >>> 0;
    this._h[7] = (this._h[7] + h) >>> 0;
  }

  update(u8) {
    if (!u8 || u8.byteLength === 0) return;
    if (this.mod) {
      const CHUNK = 4 * 1024 * 1024; // 4 MiB WASM scratch window
      if (!this.pBuf) {
        this.pBufCap = CHUNK;
        this.pBuf = this.mod._malloc(this.pBufCap);
      }
      let off = 0;
      while (off < u8.byteLength) {
        const n = Math.min(this.pBufCap, u8.byteLength - off);
        this.mod.HEAPU8.set(u8.subarray(off, off + n), this.pBuf);
        this.mod._thermal_q4_sha256_update(this.pBuf, n);
        off += n;
      }
      return;
    }

    let off = 0;
    const len = u8.byteLength;
    this._totalBytes += len;
    if (this._bufLen > 0) {
      const take = Math.min(64 - this._bufLen, len);
      this._buf.set(u8.subarray(0, take), this._bufLen);
      this._bufLen += take;
      off += take;
      if (this._bufLen === 64) {
        this._transformJs(this._buf, 0);
        this._bufLen = 0;
      }
    }
    while (off + 64 <= len) {
      this._transformJs(u8, off);
      off += 64;
    }
    if (off < len) {
      this._buf.set(u8.subarray(off), 0);
      this._bufLen = len - off;
    }
  }

  finalHex() {
    if (this.mod) {
      const ptr = this.mod._thermal_q4_sha256_final_hex();
      const hex = this.mod.UTF8ToString(ptr);
      this.dispose();
      return hex;
    }
    const bitHi = Math.floor((this._totalBytes * 8) / 0x100000000) >>> 0;
    const bitLo = (this._totalBytes * 8) >>> 0;
    this._buf[this._bufLen++] = 0x80;
    if (this._bufLen > 56) {
      this._buf.fill(0, this._bufLen, 64);
      this._transformJs(this._buf, 0);
      this._bufLen = 0;
    }
    this._buf.fill(0, this._bufLen, 56);
    const dv = new DataView(this._buf.buffer);
    dv.setUint32(56, bitHi, false);
    dv.setUint32(60, bitLo, false);
    this._transformJs(this._buf, 0);
    let out = '';
    for (let i = 0; i < 8; ++i) {
      out += this._h[i].toString(16).padStart(8, '0');
    }
    return out;
  }

  dispose() {
    if (this.mod && this.pBuf) {
      try { this.mod._free(this.pBuf); } catch { /* ignore */ }
      this.pBuf = 0;
      this.pBufCap = 0;
    }
  }
}

StreamingSha256._K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

export async function checkOpfsStorageQuota(requiredBytes = 0) {
  if (!navigator.storage || !navigator.storage.estimate) {
    return {
      supported: false,
      usageBytes: 0,
      quotaBytes: 0,
      availableBytes: 0,
      requiredBytes,
      sufficient: true,
    };
  }
  const est = await navigator.storage.estimate();
  const usageBytes = est.usage || 0;
  const quotaBytes = est.quota || 0;
  const availableBytes = Math.max(0, quotaBytes - usageBytes);
  return {
    supported: true,
    usageBytes,
    quotaBytes,
    availableBytes,
    requiredBytes,
    sufficient: requiredBytes <= 0 || availableBytes >= requiredBytes,
  };
}

export class OpfsShardDownloader {
  constructor({
    baseUrl,
    cacheDirName = 'thermal-q4-qwen4-35b-a3b',
    wasmMod = null,
    chunkBytes = DEFAULT_CHUNK_BYTES,
    onProgress = null,
  } = {}) {
    this.baseUrl = normalizeBaseUrl(baseUrl);
    this.cacheDirName = cacheDirName;
    this.wasmMod = wasmMod;
    this.chunkBytes = chunkBytes;
    this.onProgress = onProgress;
    this._dir = null;
    this._verifiedMeta = null;
    this.stats = {
      shardsVerifiedFromMeta: 0,
      shardsRehashed: 0,
      shardsDownloaded: 0,
      bytesDownloaded: 0,
    };
  }

  setBaseUrl(baseUrl) {
    this.baseUrl = normalizeBaseUrl(baseUrl);
  }

  async _getDir() {
    if (!this._dir) {
      if (!navigator.storage || !navigator.storage.getDirectory) {
        throw new Error('OPFS (navigator.storage.getDirectory) is unavailable in this browser.');
      }
      const root = await navigator.storage.getDirectory();
      this._dir = await root.getDirectoryHandle(this.cacheDirName, { create: true });
    }
    return this._dir;
  }

  async _readJsonFile(filename) {
    const dir = await this._getDir();
    try {
      const fh = await dir.getFileHandle(filename, { create: false });
      const txt = await (await fh.getFile()).text();
      return JSON.parse(txt);
    } catch {
      return null;
    }
  }

  async _writeTextFile(filename, text) {
    const dir = await this._getDir();
    const fh = await dir.getFileHandle(filename, { create: true });
    const bytes = new TextEncoder().encode(text);
    if (typeof fh.createSyncAccessHandle === 'function') {
      const sh = await fh.createSyncAccessHandle();
      try {
        sh.truncate(bytes.byteLength);
        sh.write(bytes, { at: 0 });
        sh.flush();
      } finally {
        sh.close();
      }
    } else {
      const writable = await fh.createWritable();
      await writable.write(bytes);
      await writable.close();
    }
  }

  async _removeIfExists(filename) {
    const dir = await this._getDir();
    try {
      await dir.removeEntry(filename);
    } catch {
      // ignore if absent
    }
  }

  async _loadVerifiedMeta() {
    if (this._verifiedMeta) return this._verifiedMeta;
    const data = await this._readJsonFile(VERIFIED_META_FILE);
    if (data && data.version === 1 && data.shards && typeof data.shards === 'object') {
      this._verifiedMeta = data;
    } else {
      this._verifiedMeta = { version: 1, shards: {} };
    }
    return this._verifiedMeta;
  }

  async _recordVerifiedShard(filename, sha256, bytes) {
    const meta = await this._loadVerifiedMeta();
    meta.shards[filename] = {
      sha256: String(sha256 || '').toLowerCase(),
      bytes,
      verifiedAt: new Date().toISOString(),
      baseUrl: this.baseUrl,
    };
    await this._writeTextFile(VERIFIED_META_FILE, JSON.stringify(meta, null, 2));
  }

  async getVerifiedMetadata() {
    const meta = await this._loadVerifiedMeta();
    return JSON.parse(JSON.stringify(meta));
  }

  // Computes streaming SHA-256 over an existing OPFS File in O(1) RAM
  async hashOpfsFile(filename, { maxBytes = null, signal = null } = {}) {
    const dir = await this._getDir();
    const fh = await dir.getFileHandle(filename, { create: false });
    const file = await fh.getFile();
    const limit = maxBytes !== null ? Math.min(maxBytes, file.size) : file.size;
    const hasher = new StreamingSha256(this.wasmMod);
    try {
      let off = 0;
      while (off < limit) {
        if (signal && signal.aborted) throw makeAbortError();
        const len = Math.min(this.chunkBytes, limit - off);
        const ab = await file.slice(off, off + len).arrayBuffer();
        hasher.update(new Uint8Array(ab));
        off += len;
      }
      return hasher.finalHex();
    } catch (err) {
      hasher.dispose();
      throw err;
    }
  }

  // Checks if `filename` is already cached in OPFS with matching size & persisted SHA-256 metadata.
  // Skips re-hashing on repeat boots when metadata matches!
  async checkCachedShard(filename, expectedBytes = 0, expectedSha256 = '') {
    const dir = await this._getDir();
    const wantHash = String(expectedSha256 || '').toLowerCase();

    // Any incomplete `.sync` marker means download was interrupted
    let hasSyncMarker = false;
    try {
      await dir.getFileHandle(`${filename}.sync`, { create: false });
      hasSyncMarker = true;
    } catch { /* complete */ }
    if (hasSyncMarker) {
      return { cached: false, complete: false, skippedRehash: false, fileBytes: 0 };
    }

    let file;
    try {
      const fh = await dir.getFileHandle(filename, { create: false });
      file = await fh.getFile();
    } catch {
      return { cached: false, complete: false, skippedRehash: false, fileBytes: 0 };
    }

    if (expectedBytes > 0 && file.size !== expectedBytes) {
      return { cached: false, complete: false, skippedRehash: false, fileBytes: file.size };
    }

    const meta = await this._loadVerifiedMeta();
    const rec = meta.shards[filename];
    if (
      rec &&
      rec.bytes === file.size &&
      (!wantHash || rec.sha256 === wantHash)
    ) {
      return {
        cached: true,
        complete: true,
        skippedRehash: true,
        sha256: rec.sha256,
        fileBytes: file.size,
      };
    }

    // File exists with matching size but no verified metadata yet -> hash once & persist metadata
    return {
      cached: true,
      complete: true,
      skippedRehash: false,
      needsVerifyHash: true,
      fileBytes: file.size,
    };
  }

  // Fetches manifest.q4m.json (from baseUrl, caching a copy in OPFS for offline inspection)
  async fetchManifest({ signal = null } = {}) {
    if (!this.baseUrl) {
      const cached = await this._readJsonFile('manifest.q4m.json');
      if (cached) return cached;
      throw new Error('No baseUrl configured and manifest.q4m.json not cached in OPFS');
    }
    const url = `${this.baseUrl}/manifest.q4m.json`;
    const resp = await fetch(url, { signal });
    if (!resp.ok) {
      throw new Error(`Failed to fetch manifest ${url}: HTTP ${resp.status}`);
    }
    const txt = await resp.text();
    const manifest = JSON.parse(txt);
    try {
      await this._writeTextFile('manifest.q4m.json', txt);
    } catch {
      // Non-fatal if OPFS unavailable
    }
    return manifest;
  }

  // Ensures a single file/shard is downloaded into OPFS, resumable via HTTP Range,
  // verified by SHA-256 (skipping re-hash if persisted in `verified_shards.json`).
  async ensureShard(
    filename,
    { expectedBytes = 0, expectedSha256 = '', signal = null, onProgress = null } = {}
  ) {
    const wantHash = String(expectedSha256 || '').toLowerCase();
    const report = (info) => {
      if (onProgress) onProgress(info);
      if (this.onProgress) this.onProgress(info);
    };

    // 1. Fast path: already cached + verified metadata matches -> skip re-hashing!
    const status = await this.checkCachedShard(filename, expectedBytes, wantHash);
    if (status.cached && status.skippedRehash) {
      this.stats.shardsVerifiedFromMeta++;
      report({
        phase: 'cached',
        filename,
        loaded: status.fileBytes,
        total: status.fileBytes,
        fromOpfs: true,
        skippedRehash: true,
      });
      return {
        filename,
        fromOpfs: true,
        skippedRehash: true,
        verified: true,
        sha256: status.sha256,
        totalBytes: status.fileBytes,
      };
    }

    // 2. Existing file without metadata: stream-hash once and persist metadata if valid!
    if (status.cached && status.needsVerifyHash) {
      report({ phase: 'verifying', filename, loaded: 0, total: status.fileBytes });
      const actualHash = await this.hashOpfsFile(filename, { signal });
      this.stats.shardsRehashed++;
      if (!wantHash || actualHash === wantHash) {
        await this._recordVerifiedShard(filename, actualHash, status.fileBytes);
        report({
          phase: 'cached',
          filename,
          loaded: status.fileBytes,
          total: status.fileBytes,
          fromOpfs: true,
          skippedRehash: false,
        });
        return {
          filename,
          fromOpfs: true,
          skippedRehash: false,
          verified: true,
          sha256: actualHash,
          totalBytes: status.fileBytes,
        };
      }
      // Corrupted unverified cache file -> remove and re-download cleanly
      await this._removeIfExists(filename);
    }

    if (!this.baseUrl) {
      throw new Error(`Shard ${filename} missing in OPFS and no baseUrl provided`);
    }

    const url = `${this.baseUrl}/${filename}`;
    let totalBytes = expectedBytes || 0;
    if (!totalBytes) {
      const head = await fetch(url, { method: 'HEAD', signal });
      if (!head.ok) {
        throw new Error(`HEAD ${url} failed: HTTP ${head.status}`);
      }
      totalBytes = Number(head.headers.get('Content-Length') || '0');
    }
    if (!totalBytes) {
      throw new Error(`Unable to determine size for ${url}`);
    }

    const dir = await this._getDir();
    const markerName = `${filename}.sync`;

    // Check for resumable `.sync` checkpoint
    let resumeOffset = 0;
    const prevMarker = await this._readJsonFile(markerName);
    if (
      prevMarker &&
      prevMarker.totalBytes === totalBytes &&
      prevMarker.offset > 0 &&
      prevMarker.offset < totalBytes &&
      (!wantHash || !prevMarker.sha256 || prevMarker.sha256 === wantHash)
    ) {
      try {
        const efh = await dir.getFileHandle(filename, { create: false });
        const ef = await efh.getFile();
        if (ef.size >= prevMarker.offset) {
          resumeOffset = prevMarker.offset;
        }
      } catch {
        resumeOffset = 0;
      }
    }

    const fh = await dir.getFileHandle(filename, { create: true });
    const useSync = typeof fh.createSyncAccessHandle === 'function';
    const hasher = new StreamingSha256(this.wasmMod);

    try {
      // If resuming from offset > 0, seed streaming SHA-256 with the already-downloaded prefix [0..resumeOffset)
      if (resumeOffset > 0) {
        const existingFile = await fh.getFile();
        let off = 0;
        while (off < resumeOffset) {
          if (signal && signal.aborted) throw makeAbortError();
          const len = Math.min(this.chunkBytes, resumeOffset - off);
          const ab = await existingFile.slice(off, off + len).arrayBuffer();
          hasher.update(new Uint8Array(ab));
          off += len;
        }
      }

      let offset = resumeOffset;
      if (useSync) {
        const sh = await fh.createSyncAccessHandle();
        try {
          if (offset === 0 || sh.getSize() < offset) {
            offset = 0;
            sh.truncate(totalBytes);
          }
          await this._writeTextFile(markerName, JSON.stringify({ totalBytes, offset, sha256: wantHash }));

          while (offset < totalBytes) {
            if (signal && signal.aborted) throw makeAbortError();
            const end = Math.min(offset + this.chunkBytes - 1, totalBytes - 1);
            const resp = await fetch(url, {
              headers: { Range: `bytes=${offset}-${end}` },
              signal,
            });
            if (resp.status !== 206 && resp.status !== 200) {
              throw new Error(`Range GET ${url} [${offset}-${end}] failed: HTTP ${resp.status}`);
            }
            const chunk = new Uint8Array(await resp.arrayBuffer());
            if (resp.status === 200 && offset > 0) {
              // Server ignored Range -> restart cleanly from 0
              offset = 0;
              sh.truncate(chunk.byteLength);
              sh.write(chunk, { at: 0 });
              hasher.dispose();
              const fresh = new StreamingSha256(this.wasmMod);
              fresh.update(chunk);
              offset = chunk.byteLength;
              sh.flush();
              sh.close();
              const actualHash = fresh.finalHex();
              if (wantHash && actualHash !== wantHash) {
                await this._removeIfExists(filename);
                await this._removeIfExists(markerName);
                throw new Error(`SHA-256 mismatch for ${filename}: expected ${wantHash}, got ${actualHash}`);
              }
              await this._removeIfExists(markerName);
              await this._recordVerifiedShard(filename, actualHash, offset);
              this.stats.shardsDownloaded++;
              this.stats.bytesDownloaded += offset;
              report({ phase: 'downloaded', filename, loaded: offset, total: totalBytes, fromOpfs: false });
              return { filename, fromOpfs: false, skippedRehash: false, verified: true, sha256: actualHash, totalBytes: offset };
            }

            sh.write(chunk, { at: offset });
            hasher.update(chunk);
            offset += chunk.byteLength;
            this.stats.bytesDownloaded += chunk.byteLength;
            await this._writeTextFile(markerName, JSON.stringify({ totalBytes, offset, sha256: wantHash }));
            report({ phase: 'download', filename, loaded: offset, total: totalBytes, fromOpfs: false });
            if (resp.status === 200) break;
          }
          sh.flush();
        } finally {
          sh.close();
        }
      } else {
        // Main-thread fallback using FileSystemWritableFileStream (keepExistingData when resuming!)
        const writable = await fh.createWritable({ keepExistingData: offset > 0 });
        try {
          if (offset > 0) await writable.seek(offset);
          await this._writeTextFile(markerName, JSON.stringify({ totalBytes, offset, sha256: wantHash }));
          while (offset < totalBytes) {
            if (signal && signal.aborted) {
              await writable.close();
              throw makeAbortError();
            }
            const end = Math.min(offset + this.chunkBytes - 1, totalBytes - 1);
            const resp = await fetch(url, {
              headers: { Range: `bytes=${offset}-${end}` },
              signal,
            });
            if (resp.status !== 206 && resp.status !== 200) {
              await writable.abort();
              throw new Error(`Range GET ${url} [${offset}-${end}] failed: HTTP ${resp.status}`);
            }
            const chunk = new Uint8Array(await resp.arrayBuffer());
            await writable.write(chunk);
            hasher.update(chunk);
            offset += chunk.byteLength;
            this.stats.bytesDownloaded += chunk.byteLength;
            await this._writeTextFile(markerName, JSON.stringify({ totalBytes, offset, sha256: wantHash }));
            report({ phase: 'download', filename, loaded: offset, total: totalBytes, fromOpfs: false });
            if (resp.status === 200) break;
          }
          await writable.close();
        } catch (err) {
          try { await writable.abort(); } catch { /* ignore */ }
          throw err;
        }
      }

      const actualHash = hasher.finalHex();
      if (wantHash && actualHash !== wantHash) {
        await this._removeIfExists(filename);
        await this._removeIfExists(markerName);
        throw new Error(`SHA-256 mismatch for ${filename}: expected ${wantHash}, got ${actualHash}`);
      }

      await this._removeIfExists(markerName);
      await this._recordVerifiedShard(filename, actualHash, offset);
      this.stats.shardsDownloaded++;
      report({ phase: 'downloaded', filename, loaded: offset, total: totalBytes, fromOpfs: false });
      return {
        filename,
        fromOpfs: false,
        skippedRehash: false,
        verified: true,
        sha256: actualHash,
        totalBytes: offset,
      };
    } catch (err) {
      hasher.dispose();
      throw err;
    }
  }

  // Computes total uncached bytes for a list of shard descriptors before downloading
  async planDownload(shardSpecs) {
    let totalBytes = 0;
    let remainingBytes = 0;
    const items = [];
    for (const s of shardSpecs) {
      const sz = s.total_bytes || s.bytes || 0;
      totalBytes += sz;
      const st = await this.checkCachedShard(s.filename, sz, s.sha256 || '');
      const needBytes = st.cached && st.skippedRehash ? 0 : sz;
      remainingBytes += needBytes;
      items.push({ ...s, cached: st.cached && st.skippedRehash, remainingBytes: needBytes });
    }
    const quota = await checkOpfsStorageQuota(remainingBytes);
    return { totalBytes, remainingBytes, quota, items };
  }

  // Progressive boot: ensures tokenizer + model shards (+ optional MTP) are cached & SHA-256 verified in OPFS.
  async ensureCoreShards(
    manifest,
    { includeMtp = true, includeTokenizer = true, signal = null, onProgress = null } = {}
  ) {
    const specs = [];
    if (includeTokenizer) {
      specs.push({ filename: 'tokenizer.q4t', total_bytes: 0, sha256: '' });
    }
    for (const s of manifest.shards || []) {
      if (s.kind === 'model') specs.push(s);
      else if (includeMtp && s.kind === 'mtp') specs.push(s);
    }

    const plan = await this.planDownload(specs);
    if (!plan.quota.sufficient) {
      const availGiB = (plan.quota.availableBytes / 1073741824).toFixed(2);
      const needGiB = (plan.remainingBytes / 1073741824).toFixed(2);
      throw new Error(`Insufficient browser OPFS storage quota: need ${needGiB} GiB, only ${availGiB} GiB available.`);
    }

    const results = [];
    let completedBytes = 0;
    const grandTotal = plan.totalBytes || 1;
    for (let i = 0; i < specs.length; ++i) {
      const s = specs[i];
      const res = await this.ensureShard(s.filename, {
        expectedBytes: s.total_bytes || 0,
        expectedSha256: s.sha256 || '',
        signal,
        onProgress: (ev) => {
          const overallLoaded = completedBytes + (ev.loaded || 0);
          const payload = {
            ...ev,
            shardIndex: i + 1,
            shardCount: specs.length,
            overallLoaded,
            overallTotal: grandTotal,
            overallProgress: Math.min(1, overallLoaded / grandTotal),
          };
          if (onProgress) onProgress(payload);
        },
      });
      completedBytes += res.totalBytes || (s.total_bytes || 0);
      results.push(res);
    }
    return { results, quota: plan.quota, stats: { ...this.stats } };
  }

  // Background progressive-boot sync for `ngram.q4n` (~10.73 GiB) with persisted SHA-256 verification.
  async ensureNgramShard(manifest, { signal = null, onProgress = null } = {}) {
    const ngramShard = (manifest.shards || []).find((s) => s.kind === 'ngram');
    if (!ngramShard) {
      return { presentInManifest: false, verified: false };
    }
    const res = await this.ensureShard(ngramShard.filename, {
      expectedBytes: ngramShard.total_bytes || 0,
      expectedSha256: ngramShard.sha256 || '',
      signal,
      onProgress,
    });
    return { presentInManifest: true, ...res };
  }

  async clearCache() {
    const dir = await this._getDir();
    const names = [];
    for await (const [name] of dir.entries()) {
      names.push(name);
    }
    for (const name of names) {
      await this._removeIfExists(name);
    }
    this._verifiedMeta = { version: 1, shards: {} };
  }
}
