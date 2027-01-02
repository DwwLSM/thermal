// Thermal-Q4 Tier-2 Host RAM Expert Cache (`L1 VRAM Pool -> L2 Host RAM -> L3 OPFS/HTTP`)
//
// Stores cold/evicted routed MoE experts (`[gate_up_proj | down_proj]`, 1.008 MiB Q2_K or
// 1.320 MiB Q3_K) in fixed-size <= 32 MiB typed-array slabs with O(1) LRU eviction and
// in-place slot reuse:
//   - Never allocates a single multi-GB ArrayBuffer (respects Chromium per-ArrayBuffer limits)
//   - Lazy on-demand slab growth up to configurable `budgetMiB`
//   - Wraps every slab allocation in try/catch -> gracefully caps capacity on low-RAM hosts
//   - Zero-copy hot path: `get()` returns `{ slab, byteOffset, byteLength, guBytes, dnBytes }`
//     directly usable with `GPUQueue.writeBuffer()` and `HEAPU8.set()` with zero GC churn.

const MIB = 1024 * 1024;
export const Q2_EXPERT_BYTES = 1032192; // 688,128 (gate_up) + 344,064 (down) = 1,032,192 B (0.984 MiB)
export const Q3_EXPERT_BYTES = 1351680; // 901,120 (gate_up) + 450,560 (down) = 1,351,680 B (1.289 MiB)

const Q2_SLOTS_PER_SLAB = 32; // 32 * 1,032,192 = 33,030,144 B (31.50 MiB <= 32 MiB)
const Q3_SLOTS_PER_SLAB = 24; // 24 * 1,351,680 = 32,440,320 B (30.94 MiB <= 32 MiB)

export function resolveDefaultHostRamCacheMiB(deviceMemoryGb = null) {
  let memGb = deviceMemoryGb;
  if (memGb === null || memGb === undefined) {
    if (typeof navigator !== 'undefined' && typeof navigator.deviceMemory === 'number') {
      memGb = navigator.deviceMemory;
    }
  }
  if (typeof memGb === 'number' && memGb > 0) {
    if (memGb >= 8) return 8192; // 8 GiB lazy cap (~8,000+ experts on 16-32 GB machines; OOM-guarded on 8 GB)
    if (memGb >= 4) return 1536; // 1.5 GiB lazy cap
    return 512;
  }
  return 4096;
}

function makeKey(layerId, expertId) {
  return ((layerId & 0xffff) << 16) | (expertId & 0xffff);
}

class QuantSlabPool {
  constructor(slotBytes, slotsPerSlab, slabAllocator) {
    this.slotBytes = slotBytes;
    this.slotsPerSlab = slotsPerSlab;
    this.slabBytes = slotBytes * slotsPerSlab;
    this.slabAllocator = slabAllocator;
    this.slabs = [];       // Uint8Array[]
    this.freeSlots = [];   // Array<{ slabIdx: number, slotIdx: number, byteOffset: number }>
    this.lru = new Map();  // key -> { slabIdx, slotIdx, byteOffset, byteLength, guBytes, dnBytes }
  }

  get residentCount() {
    return this.lru.size;
  }

  get allocatedBytes() {
    return this.slabs.length * this.slabBytes;
  }

  get residentBytes() {
    return this.lru.size * this.slotBytes;
  }

  has(key) {
    return this.lru.has(key);
  }

  get(key) {
    const entry = this.lru.get(key);
    if (!entry) return null;
    // O(1) LRU promotion via Map insertion order
    this.lru.delete(key);
    this.lru.set(key, entry);
    return {
      slab: this.slabs[entry.slabIdx],
      byteOffset: entry.byteOffset,
      byteLength: entry.byteLength,
      guBytes: entry.guBytes,
      dnBytes: entry.dnBytes,
    };
  }

  tryGrowSlab(remainingBudgetBytes) {
    if (remainingBudgetBytes < this.slabBytes) return false;
    let slab;
    try {
      slab = this.slabAllocator(this.slabBytes);
    } catch {
      return null; // Signals hard OOM cap
    }
    if (!slab || slab.byteLength < this.slabBytes) return null;
    const slabIdx = this.slabs.length;
    this.slabs.push(slab);
    for (let s = this.slotsPerSlab - 1; s >= 0; --s) {
      this.freeSlots.push({ slabIdx, slotIdx: s, byteOffset: s * this.slotBytes });
    }
    return true;
  }

  evictOldestForReuse() {
    const iter = this.lru.entries().next();
    if (iter.done) return null;
    const [oldKey, oldEntry] = iter.value;
    this.lru.delete(oldKey);
    return oldEntry;
  }

  put(key, srcU8, srcOffset, byteLength, guBytes, dnBytes, getRemainingBudget, onAllocationCap) {
    if (byteLength > this.slotBytes) {
      return { admitted: false, evicted: false };
    }

    const existing = this.lru.get(key);
    if (existing) {
      this.slabs[existing.slabIdx].set(srcU8.subarray(srcOffset, srcOffset + byteLength), existing.byteOffset);
      existing.byteLength = byteLength;
      existing.guBytes = guBytes;
      existing.dnBytes = dnBytes;
      this.lru.delete(key);
      this.lru.set(key, existing);
      return { admitted: false, evicted: false };
    }

    let slot = null;
    let evicted = false;

    if (this.freeSlots.length > 0) {
      slot = this.freeSlots.pop();
    } else {
      const rem = getRemainingBudget();
      const grew = this.tryGrowSlab(rem);
      if (grew === true) {
        slot = this.freeSlots.pop();
      } else {
        if (grew === null && onAllocationCap) onAllocationCap();
        const reused = this.evictOldestForReuse();
        if (!reused) return { admitted: false, evicted: false };
        slot = { slabIdx: reused.slabIdx, slotIdx: reused.slotIdx, byteOffset: reused.byteOffset };
        evicted = true;
      }
    }

    this.slabs[slot.slabIdx].set(srcU8.subarray(srcOffset, srcOffset + byteLength), slot.byteOffset);
    this.lru.set(key, {
      slabIdx: slot.slabIdx,
      slotIdx: slot.slotIdx,
      byteOffset: slot.byteOffset,
      byteLength,
      guBytes,
      dnBytes,
    });
    return { admitted: true, evicted };
  }

  clear() {
    this.lru.clear();
    this.freeSlots.length = 0;
    this.slabs.length = 0;
  }
}

export class HostRamExpertCache {
  constructor({
    budgetMiB = null,
    q2SlotBytes = Q2_EXPERT_BYTES,
    q3SlotBytes = Q3_EXPERT_BYTES,
    q2SlotsPerSlab = Q2_SLOTS_PER_SLAB,
    q3SlotsPerSlab = Q3_SLOTS_PER_SLAB,
    slabAllocator = (bytes) => new Uint8Array(bytes),
  } = {}) {
    const resolvedMiB = budgetMiB === null || budgetMiB === undefined
      ? resolveDefaultHostRamCacheMiB()
      : Math.max(0, Number(budgetMiB) || 0);
    this.budgetMiB = resolvedMiB;
    this.maxBytes = Math.floor(resolvedMiB * MIB);
    this.enabled = this.maxBytes >= Math.min(q2SlotBytes * q2SlotsPerSlab, q3SlotBytes * q3SlotsPerSlab);
    this.allocationCapped = false;

    this.q2Pool = new QuantSlabPool(q2SlotBytes, q2SlotsPerSlab, slabAllocator);
    this.q3Pool = new QuantSlabPool(q3SlotBytes, q3SlotsPerSlab, slabAllocator);

    this._resetCounters();
  }

  _resetCounters() {
    this.lookups = 0;
    this.hits = 0;
    this.misses = 0;
    this.admissions = 0;
    this.evictions = 0;
    this.bytesServed = 0;
  }

  get allocatedBytes() {
    return this.q2Pool.allocatedBytes + this.q3Pool.allocatedBytes;
  }

  get residentBytes() {
    return this.q2Pool.residentBytes + this.q3Pool.residentBytes;
  }

  get residentSlots() {
    return this.q2Pool.residentCount + this.q3Pool.residentCount;
  }

  _poolFor(isQ3) {
    return isQ3 ? this.q3Pool : this.q2Pool;
  }

  has(layerId, expertId, isQ3 = false) {
    if (!this.enabled) return false;
    return this._poolFor(isQ3).has(makeKey(layerId, expertId));
  }

  get(layerId, expertId, isQ3 = false) {
    if (!this.enabled) return null;
    this.lookups++;
    const hit = this._poolFor(isQ3).get(makeKey(layerId, expertId));
    if (hit) {
      this.hits++;
      this.bytesServed += hit.byteLength;
      return hit;
    }
    this.misses++;
    return null;
  }

  put(layerId, expertId, isQ3, srcU8, srcOffset, byteLength, guBytes, dnBytes) {
    if (!this.enabled) return false;
    const pool = this._poolFor(isQ3);
    const key = makeKey(layerId, expertId);
    const res = pool.put(
      key,
      srcU8,
      srcOffset,
      byteLength,
      guBytes,
      dnBytes,
      () => (this.allocationCapped ? 0 : Math.max(0, this.maxBytes - this.allocatedBytes)),
      () => {
        this.allocationCapped = true;
      }
    );
    if (res.admitted) this.admissions++;
    if (res.evicted) this.evictions++;
    return res.admitted;
  }

  resetStats() {
    this._resetCounters();
  }

  clear() {
    this.q2Pool.clear();
    this.q3Pool.clear();
    this.allocationCapped = false;
    this._resetCounters();
  }

  stats() {
    const hitRatePct = this.lookups > 0 ? Number(((this.hits * 100) / this.lookups).toFixed(2)) : 0;
    return {
      enabled: this.enabled,
      budgetMiB: Number(this.budgetMiB.toFixed(1)),
      allocatedMiB: Number((this.allocatedBytes / MIB).toFixed(2)),
      residentMiB: Number((this.residentBytes / MIB).toFixed(2)),
      residentSlots: this.residentSlots,
      q2Resident: this.q2Pool.residentCount,
      q3Resident: this.q3Pool.residentCount,
      slabsAllocated: this.q2Pool.slabs.length + this.q3Pool.slabs.length,
      allocationCapped: this.allocationCapped,
      lookups: this.lookups,
      hits: this.hits,
      misses: this.misses,
      l3Fallbacks: this.misses,
      hitRatePct,
      admissions: this.admissions,
      evictions: this.evictions,
      bytesServedMiB: Number((this.bytesServed / MIB).toFixed(2)),
    };
  }
}
