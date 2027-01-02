// Thermal-Q4 Zero-Allocation UMA_RESIDENT WebGPU Decode & Native MTP Speculative Engine (Qwen4-35B-A3B)
// Pre-allocates 100% of GPU scratch buffers, KV caches, GDN recurrent/snapshot/replay states,
// MTP buffers, uniform parameter buffers, and compute bind groups once at init().
// Zero createBuffer() / createBindGroup() allocations occur during token generation.

import { OpfsRingShardLoader } from './opfs_ring_loader.mjs';
import { HostRamExpertCache } from './host_ram_cache.mjs';

const BLOCK_ELEMS = { FP16: 1, Q8_0: 32, Q4_0: 32, Q3_K: 256, Q2_K: 256, IQ2_M: 256 };
const MAX_BATCH = 4; // Supports B = 1 + K with K in {0, 1, 2, 3}

function align4(n) {
  return (n + 3) & ~3;
}

function makeStorage(device, label, bytes, extraUsage = 0) {
  return device.createBuffer({
    label,
    size: Math.max(4, align4(bytes)),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extraUsage,
  });
}

function makeUniform(device, label, u32OrBytes) {
  const bytes = u32OrBytes instanceof Uint8Array
    ? u32OrBytes
    : new Uint8Array(u32OrBytes.buffer, u32OrBytes.byteOffset, u32OrBytes.byteLength);
  const sz = Math.max(16, (bytes.byteLength + 15) & ~15);
  const buf = device.createBuffer({
    label,
    size: sz,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buf, 0, bytes);
  return buf;
}

function packU32F32(items) {
  const ab = new ArrayBuffer(items.length * 4);
  const dv = new DataView(ab);
  for (let i = 0; i < items.length; ++i) {
    const it = items[i];
    if (typeof it === 'object' && it.f !== undefined) dv.setFloat32(i * 4, it.f, true);
    else dv.setUint32(i * 4, it >>> 0, true);
  }
  return new Uint8Array(ab);
}

// K-parallel swizzle-16 quantized GEMV (Q8_0 / Q4_0) & wide 128-thread FP16 GEMV for discrete GPUs.
// Splits K-blocks across K_SPLIT=16 threads per row (workgroup_size(16, 16) = 256 threads = 8 warps),
// saturating all SMs on low/medium-row matrices (32..8192 rows) while keeping coalesced 16-lane tile loads
// and identical deterministic reduction across B=1..4 (bit-exact K=0 vs K=3).
function makeQ8KSplitWgsl(B, K_SPLIT = 16) {
  return `
struct GemvParams {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    _pad: u32,
};
@group(0) @binding(0) var<uniform> params: GemvParams;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> x_vec: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

fn load_u16_weights(u16_idx: u32) -> u32 {
    let w = weights[u16_idx >> 1u];
    return (w >> ((u16_idx & 1u) * 16u)) & 0xFFFFu;
}
fn fma_dot4(a: vec4<f32>, b: vec4<f32>, acc: f32) -> f32 {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, acc))));
}
const SWIZZLE_LANES: u32 = 16u;
const U16_PER_BLK: u32 = 17u;
const K_SPLIT: u32 = ${K_SPLIT}u;
var<workgroup> wg_acc: array<vec4<f32>, ${16 * K_SPLIT}u>;

@compute @workgroup_size(16u, ${K_SPLIT}u)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let ks = lid.y;
    let tile = wid.x;
    let row = tile * SWIZZLE_LANES + lane;
    let is_active = row < params.rows;
    let nb = params.blocks_per_row;
    let x_stride_v4 = params.cols / 4u;
    let tile_lanes = min(SWIZZLE_LANES, params.rows - tile * SWIZZLE_LANES);
    let tile_base_u16 = tile * SWIZZLE_LANES * nb * U16_PER_BLK;

    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (is_active) {
        let blocks_per_split = (nb + K_SPLIT - 1u) / K_SPLIT;
        let b_start = ks * blocks_per_split;
        let b_end = min(nb, b_start + blocks_per_split);
        for (var b: u32 = b_start; b < b_end; b = b + 1u) {
            let h_d = load_u16_weights(tile_base_u16 + b * U16_PER_BLK * tile_lanes + lane);
            let d = unpack2x16float(h_d).x;
            let x_blk_v4 = b * 8u;
            var sq = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            for (var g: u32 = 0u; g < 8u; g = g + 1u) {
                let qb = tile_base_u16 + (b * U16_PER_BLK + 1u + g * 2u) * tile_lanes + lane;
                let h0 = load_u16_weights(qb);
                let h1 = load_u16_weights(qb + tile_lanes);
                let qv = vec4<f32>(
                    f32((i32((h0 & 0xFFu) << 24u)) >> 24),
                    f32((i32(((h0 >> 8u) & 0xFFu) << 24u)) >> 24),
                    f32((i32((h1 & 0xFFu) << 24u)) >> 24),
                    f32((i32(((h1 >> 8u) & 0xFFu) << 24u)) >> 24));
                sq.x = fma_dot4(qv, x_vec[0u * x_stride_v4 + x_blk_v4 + g], sq.x);
                ${B >= 2 ? 'sq.y = fma_dot4(qv, x_vec[1u * x_stride_v4 + x_blk_v4 + g], sq.y);' : ''}
                ${B >= 3 ? 'sq.z = fma_dot4(qv, x_vec[2u * x_stride_v4 + x_blk_v4 + g], sq.z);' : ''}
                ${B >= 4 ? 'sq.w = fma_dot4(qv, x_vec[3u * x_stride_v4 + x_blk_v4 + g], sq.w);' : ''}
            }
            acc = fma(vec4<f32>(d), sq, acc);
        }
    }
    let idx = ks * 16u + lane;
    wg_acc[idx] = acc;
    workgroupBarrier();
    ${K_SPLIT >= 16 ? 'if (ks < 8u) { wg_acc[idx] = wg_acc[idx] + wg_acc[idx + 128u]; } workgroupBarrier();' : ''}
    ${K_SPLIT >= 8 ? 'if (ks < 4u) { wg_acc[idx] = wg_acc[idx] + wg_acc[idx + 64u]; } workgroupBarrier();' : ''}
    ${K_SPLIT >= 4 ? 'if (ks < 2u) { wg_acc[idx] = wg_acc[idx] + wg_acc[idx + 32u]; } workgroupBarrier();' : ''}
    if (ks == 0u && is_active) {
        let tot = wg_acc[lane] + wg_acc[lane + 16u];
        y_out[0u * params.rows + row] = tot.x;
        ${B >= 2 ? 'y_out[1u * params.rows + row] = tot.y;' : ''}
        ${B >= 3 ? 'y_out[2u * params.rows + row] = tot.z;' : ''}
        ${B >= 4 ? 'y_out[3u * params.rows + row] = tot.w;' : ''}
    }
}
`;
}

function makeQ4KSplitWgsl(B, K_SPLIT = 16) {
  return `
struct GemvParams {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    _pad: u32,
};
@group(0) @binding(0) var<uniform> params: GemvParams;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> x_vec: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

fn load_u16_weights(u16_idx: u32) -> u32 {
    let w = weights[u16_idx >> 1u];
    return (w >> ((u16_idx & 1u) * 16u)) & 0xFFFFu;
}
fn fma_dot4(a: vec4<f32>, b: vec4<f32>, acc: f32) -> f32 {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, acc))));
}
fn sum4(v: vec4<f32>) -> f32 { return (v.x + v.y) + (v.z + v.w); }
const SWIZZLE_LANES: u32 = 16u;
const U16_PER_BLK: u32 = 9u;
const K_SPLIT: u32 = ${K_SPLIT}u;
var<workgroup> wg_acc: array<vec4<f32>, ${16 * K_SPLIT}u>;

@compute @workgroup_size(16u, ${K_SPLIT}u)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let ks = lid.y;
    let tile = wid.x;
    let row = tile * SWIZZLE_LANES + lane;
    let is_active = row < params.rows;
    let nb = params.blocks_per_row;
    let x_stride_v4 = params.cols / 4u;
    let tile_lanes = min(SWIZZLE_LANES, params.rows - tile * SWIZZLE_LANES);
    let tile_base_u16 = tile * SWIZZLE_LANES * nb * U16_PER_BLK;

    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (is_active) {
        let blocks_per_split = (nb + K_SPLIT - 1u) / K_SPLIT;
        let b_start = ks * blocks_per_split;
        let b_end = min(nb, b_start + blocks_per_split);
        for (var b: u32 = b_start; b < b_end; b = b + 1u) {
            let h_d = load_u16_weights(tile_base_u16 + b * U16_PER_BLK * tile_lanes + lane);
            let d = unpack2x16float(h_d).x;
            let x_blk_v4 = b * 8u;
            var sq = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            var sx = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            for (var g: u32 = 0u; g < 4u; g = g + 1u) {
                let qb = tile_base_u16 + (b * U16_PER_BLK + 1u + g * 2u) * tile_lanes + lane;
                let h0 = load_u16_weights(qb);
                let h1 = load_u16_weights(qb + tile_lanes);
                let qlo = vec4<f32>(f32(h0 & 0xFu), f32((h0 >> 8u) & 0xFu), f32(h1 & 0xFu), f32((h1 >> 8u) & 0xFu));
                let qhi = vec4<f32>(f32((h0 >> 4u) & 0xFu), f32((h0 >> 12u) & 0xFu), f32((h1 >> 4u) & 0xFu), f32((h1 >> 12u) & 0xFu));
                { let xlo = x_vec[0u * x_stride_v4 + x_blk_v4 + g]; let xhi = x_vec[0u * x_stride_v4 + x_blk_v4 + 4u + g]; sq.x = fma_dot4(qhi, xhi, fma_dot4(qlo, xlo, sq.x)); sx.x = sx.x + sum4(xlo + xhi); }
                ${B >= 2 ? '{ let xlo = x_vec[1u * x_stride_v4 + x_blk_v4 + g]; let xhi = x_vec[1u * x_stride_v4 + x_blk_v4 + 4u + g]; sq.y = fma_dot4(qhi, xhi, fma_dot4(qlo, xlo, sq.y)); sx.y = sx.y + sum4(xlo + xhi); }' : ''}
                ${B >= 3 ? '{ let xlo = x_vec[2u * x_stride_v4 + x_blk_v4 + g]; let xhi = x_vec[2u * x_stride_v4 + x_blk_v4 + 4u + g]; sq.z = fma_dot4(qhi, xhi, fma_dot4(qlo, xlo, sq.z)); sx.z = sx.z + sum4(xlo + xhi); }' : ''}
                ${B >= 4 ? '{ let xlo = x_vec[3u * x_stride_v4 + x_blk_v4 + g]; let xhi = x_vec[3u * x_stride_v4 + x_blk_v4 + 4u + g]; sq.w = fma_dot4(qhi, xhi, fma_dot4(qlo, xlo, sq.w)); sx.w = sx.w + sum4(xlo + xhi); }' : ''}
            }
            acc = fma(vec4<f32>(d), sq - 8.0 * sx, acc);
        }
    }
    let idx = ks * 16u + lane;
    wg_acc[idx] = acc;
    workgroupBarrier();
    ${K_SPLIT >= 16 ? 'if (ks < 8u) { wg_acc[idx] = wg_acc[idx] + wg_acc[idx + 128u]; } workgroupBarrier();' : ''}
    ${K_SPLIT >= 8 ? 'if (ks < 4u) { wg_acc[idx] = wg_acc[idx] + wg_acc[idx + 64u]; } workgroupBarrier();' : ''}
    ${K_SPLIT >= 4 ? 'if (ks < 2u) { wg_acc[idx] = wg_acc[idx] + wg_acc[idx + 32u]; } workgroupBarrier();' : ''}
    if (ks == 0u && is_active) {
        let tot = wg_acc[lane] + wg_acc[lane + 16u];
        y_out[0u * params.rows + row] = tot.x;
        ${B >= 2 ? 'y_out[1u * params.rows + row] = tot.y;' : ''}
        ${B >= 3 ? 'y_out[2u * params.rows + row] = tot.z;' : ''}
        ${B >= 4 ? 'y_out[3u * params.rows + row] = tot.w;' : ''}
    }
}
`;
}

function makeFp16WideWgsl(B) {
  return `
struct GemvParams {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    _pad: u32,
};
@group(0) @binding(0) var<uniform> params: GemvParams;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> x_vec: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

fn fma_dot4(a: vec4<f32>, b: vec4<f32>, acc: f32) -> f32 {
    return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, acc))));
}
var<workgroup> wg_acc: array<vec4<f32>, 128u>;

@compute @workgroup_size(128u)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let row = wid.x;
    if (row >= params.rows) { return; }
    let cols_v4 = params.cols / 4u;
    let row_u32 = row * (params.cols / 2u);
    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var i: u32 = tid; i < cols_v4; i = i + 128u) {
        let p0 = unpack2x16float(weights[row_u32 + i * 2u + 0u]);
        let p1 = unpack2x16float(weights[row_u32 + i * 2u + 1u]);
        let wv = vec4<f32>(p0.x, p0.y, p1.x, p1.y);
        acc.x = fma_dot4(wv, x_vec[i], acc.x);
        ${B >= 2 ? 'acc.y = fma_dot4(wv, x_vec[cols_v4 + i], acc.y);' : ''}
        ${B >= 3 ? 'acc.z = fma_dot4(wv, x_vec[2u * cols_v4 + i], acc.z);' : ''}
        ${B >= 4 ? 'acc.w = fma_dot4(wv, x_vec[3u * cols_v4 + i], acc.w);' : ''}
    }
    wg_acc[tid] = acc;
    workgroupBarrier();
    if (tid < 64u) { wg_acc[tid] = wg_acc[tid] + wg_acc[tid + 64u]; } workgroupBarrier();
    if (tid < 32u) { wg_acc[tid] = wg_acc[tid] + wg_acc[tid + 32u]; } workgroupBarrier();
    if (tid < 16u) { wg_acc[tid] = wg_acc[tid] + wg_acc[tid + 16u]; } workgroupBarrier();
    if (tid < 8u)  { wg_acc[tid] = wg_acc[tid] + wg_acc[tid + 8u]; }  workgroupBarrier();
    if (tid < 4u)  { wg_acc[tid] = wg_acc[tid] + wg_acc[tid + 4u]; }  workgroupBarrier();
    if (tid < 2u)  { wg_acc[tid] = wg_acc[tid] + wg_acc[tid + 2u]; }  workgroupBarrier();
    if (tid == 0u) {
        let tot = wg_acc[0u] + wg_acc[1u];
        y_out[0u * params.rows + row] = tot.x;
        ${B >= 2 ? 'y_out[1u * params.rows + row] = tot.y;' : ''}
        ${B >= 3 ? 'y_out[2u * params.rows + row] = tot.z;' : ''}
        ${B >= 4 ? 'y_out[3u * params.rows + row] = tot.w;' : ''}
    }
}
`;
}

// Grouped-by-expertId MoeRoutedGemvPooled (Q2_K / Q3_K, swizzle-16):
// Deduplicates shared experts across B=1..4 tokens so each unique expert's weights are read ONCE
// per batch while executing bit-exact per-token dot/FMA accumulation!
// Worklist layout: [slot_base_u32, group_count (1..4), tk0, tk1, tk2, tk3] (6 u32s / group).
function makeMoePooledGroupedWgsl(quant, perKInput) {
  const perK = perKInput ? 'true' : 'false';
  const header = `
const SWIZZLE_LANES: u32 = 16u;
const PER_K_INPUT: bool = ${perK};
struct MoePooledParams {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    work_count: u32,
    extra_u32_offset: u32,
    top_k: u32,
    _pad0: u32,
    _pad1: u32,
};
@group(0) @binding(0) var<uniform> params: MoePooledParams;
@group(0) @binding(1) var<storage, read> pool_weights: array<u32>;
@group(0) @binding(2) var<storage, read> worklist: array<u32>;
@group(0) @binding(3) var<storage, read> x_vec: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y_out: array<f32>;
`;
  if (quant === 'Q2_K') {
    return header + `
const WORDS_PER_BLK: u32 = 21u;
@compute @workgroup_size(64u)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let wi = gid.y;
    if (row >= params.rows || wi >= params.work_count) { return; }
    let wbase = wi * 6u;
    let exp_base_u32 = worklist[wbase + 0u] + params.extra_u32_offset;
    let cnt = worklist[wbase + 1u];
    let tk0 = worklist[wbase + 2u];
    let tk1 = worklist[wbase + 3u];
    let tk2 = worklist[wbase + 4u];
    let tk3 = worklist[wbase + 5u];
    let cols_v4 = params.cols / 4u;
    let xb0 = select((tk0 / params.top_k) * cols_v4, tk0 * cols_v4, PER_K_INPUT);
    let xb1 = select((tk1 / params.top_k) * cols_v4, tk1 * cols_v4, PER_K_INPUT);
    let xb2 = select((tk2 / params.top_k) * cols_v4, tk2 * cols_v4, PER_K_INPUT);
    let xb3 = select((tk3 / params.top_k) * cols_v4, tk3 * cols_v4, PER_K_INPUT);
    let nb = params.blocks_per_row;
    let tile = row / SWIZZLE_LANES;
    let lane = row % SWIZZLE_LANES;
    let tile_lanes = min(SWIZZLE_LANES, params.rows - tile * SWIZZLE_LANES);
    let tile_base_u32 = exp_base_u32 + tile * SWIZZLE_LANES * nb * WORDS_PER_BLK;
    let ones4 = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    let sh0 = vec4<u32>(0u, 2u, 4u, 6u);
    let sh1 = vec4<u32>(8u, 10u, 12u, 14u);
    let sh2 = vec4<u32>(16u, 18u, 20u, 22u);
    let sh3 = vec4<u32>(24u, 26u, 28u, 30u);
    let m3  = vec4<u32>(3u, 3u, 3u, 3u);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    for (var b: u32 = 0u; b < nb; b = b + 1u) {
        let blk_u32 = tile_base_u32 + b * WORDS_PER_BLK * tile_lanes + lane;
        let w0  = pool_weights[blk_u32 + 0u * tile_lanes];
        let sc0 = pool_weights[blk_u32 + 1u * tile_lanes];
        let sc1 = pool_weights[blk_u32 + 2u * tile_lanes];
        let sc2 = pool_weights[blk_u32 + 3u * tile_lanes];
        let sc3 = pool_weights[blk_u32 + 4u * tile_lanes];
        let dm = unpack2x16float(w0);
        let d = dm.x;
        let dmin = dm.y;
        let b_v4 = b * 64u;

        for (var sw: u32 = 0u; sw < 4u; sw = sw + 1u) {
            var sc_word: u32 = sc0;
            if (sw == 1u) { sc_word = sc1; }
            else if (sw == 2u) { sc_word = sc2; }
            else if (sw == 3u) { sc_word = sc3; }
            for (var sub: u32 = 0u; sub < 4u; sub = sub + 1u) {
                let sb = sw * 4u + sub;
                let sc_byte = (sc_word >> (sub * 8u)) & 0xFFu;
                let eff_sc = d * f32(sc_byte & 0xFu);
                let eff_m  = dmin * f32((sc_byte >> 4u) & 0xFu);
                let qw = pool_weights[tile_base_u32 + (b * WORDS_PER_BLK + 5u + sb) * tile_lanes + lane];
                let q0 = vec4<f32>((vec4<u32>(qw) >> sh0) & m3);
                let q1 = vec4<f32>((vec4<u32>(qw) >> sh1) & m3);
                let q2 = vec4<f32>((vec4<u32>(qw) >> sh2) & m3);
                let q3 = vec4<f32>((vec4<u32>(qw) >> sh3) & m3);
                let sb_v4 = b_v4 + sb * 4u;
                {
                    let xv = xb0 + sb_v4;
                    let x0 = x_vec[xv + 0u]; let x1 = x_vec[xv + 1u]; let x2 = x_vec[xv + 2u]; let x3 = x_vec[xv + 3u];
                    acc0 = fma(eff_sc, dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3), acc0) - eff_m * dot(ones4, x0 + x1 + x2 + x3);
                }
                if (cnt >= 2u) {
                    let xv = xb1 + sb_v4;
                    let x0 = x_vec[xv + 0u]; let x1 = x_vec[xv + 1u]; let x2 = x_vec[xv + 2u]; let x3 = x_vec[xv + 3u];
                    acc1 = fma(eff_sc, dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3), acc1) - eff_m * dot(ones4, x0 + x1 + x2 + x3);
                }
                if (cnt >= 3u) {
                    let xv = xb2 + sb_v4;
                    let x0 = x_vec[xv + 0u]; let x1 = x_vec[xv + 1u]; let x2 = x_vec[xv + 2u]; let x3 = x_vec[xv + 3u];
                    acc2 = fma(eff_sc, dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3), acc2) - eff_m * dot(ones4, x0 + x1 + x2 + x3);
                }
                if (cnt >= 4u) {
                    let xv = xb3 + sb_v4;
                    let x0 = x_vec[xv + 0u]; let x1 = x_vec[xv + 1u]; let x2 = x_vec[xv + 2u]; let x3 = x_vec[xv + 3u];
                    acc3 = fma(eff_sc, dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3), acc3) - eff_m * dot(ones4, x0 + x1 + x2 + x3);
                }
            }
        }
    }
    y_out[tk0 * params.rows + row] = acc0;
    if (cnt >= 2u) { y_out[tk1 * params.rows + row] = acc1; }
    if (cnt >= 3u) { y_out[tk2 * params.rows + row] = acc2; }
    if (cnt >= 4u) { y_out[tk3 * params.rows + row] = acc3; }
}
`;
  }
  return header + `
fn load_u16_pool_weights(u16_idx: u32) -> u32 {
    let w = pool_weights[u16_idx >> 1u];
    return (w >> ((u16_idx & 1u) * 16u)) & 0xFFFFu;
}
const U16_PER_BLK: u32 = 55u;
@compute @workgroup_size(64u)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let wi = gid.y;
    if (row >= params.rows || wi >= params.work_count) { return; }
    let wbase = wi * 6u;
    let exp_base_u16 = (worklist[wbase + 0u] + params.extra_u32_offset) * 2u;
    let cnt = worklist[wbase + 1u];
    let tk0 = worklist[wbase + 2u];
    let tk1 = worklist[wbase + 3u];
    let tk2 = worklist[wbase + 4u];
    let tk3 = worklist[wbase + 5u];
    let cols_v4 = params.cols / 4u;
    let xb0 = select((tk0 / params.top_k) * cols_v4, tk0 * cols_v4, PER_K_INPUT);
    let xb1 = select((tk1 / params.top_k) * cols_v4, tk1 * cols_v4, PER_K_INPUT);
    let xb2 = select((tk2 / params.top_k) * cols_v4, tk2 * cols_v4, PER_K_INPUT);
    let xb3 = select((tk3 / params.top_k) * cols_v4, tk3 * cols_v4, PER_K_INPUT);
    let nb = params.blocks_per_row;
    let tile = row / SWIZZLE_LANES;
    let lane = row % SWIZZLE_LANES;
    let tile_lanes = min(SWIZZLE_LANES, params.rows - tile * SWIZZLE_LANES);
    let tile_base_u16 = exp_base_u16 + tile * SWIZZLE_LANES * nb * U16_PER_BLK;
    let ones4 = vec4<f32>(1.0, 1.0, 1.0, 1.0);

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    for (var b: u32 = 0u; b < nb; b = b + 1u) {
        let blk = tile_base_u16 + b * U16_PER_BLK * tile_lanes + lane;
        let h_d = load_u16_pool_weights(blk + 0u * tile_lanes);
        let hs0 = load_u16_pool_weights(blk + 1u * tile_lanes);
        let hs1 = load_u16_pool_weights(blk + 2u * tile_lanes);
        let hs2 = load_u16_pool_weights(blk + 3u * tile_lanes);
        let hs3 = load_u16_pool_weights(blk + 4u * tile_lanes);
        let d = unpack2x16float(h_d).x;
        var sc_pairs = array<u32, 4>(hs0, hs1, hs2, hs3);
        let b_v4 = b * 64u;

        for (var sb: u32 = 0u; sb < 8u; sb = sb + 1u) {
            let sc_u8 = (sc_pairs[sb >> 1u] >> ((sb & 1u) * 8u)) & 0xFFu;
            let sc_i8 = (i32(sc_u8 << 24u)) >> 24;
            let eff_scale = d * f32(sc_i8);
            let q_off = 5u + sb * 6u;
            let qb = tile_base_u16 + (b * U16_PER_BLK + q_off) * tile_lanes + lane;
            let u0 = load_u16_pool_weights(qb + 0u * tile_lanes);
            let u1 = load_u16_pool_weights(qb + 1u * tile_lanes);
            let u2 = load_u16_pool_weights(qb + 2u * tile_lanes);
            let u3 = load_u16_pool_weights(qb + 3u * tile_lanes);
            let u4 = load_u16_pool_weights(qb + 4u * tile_lanes);
            let u5 = load_u16_pool_weights(qb + 5u * tile_lanes);
            let g0 = u0 | ((u1 & 0xFFu) << 16u);
            let g1 = (u1 >> 8u) | (u2 << 8u);
            let g2 = u3 | ((u4 & 0xFFu) << 16u);
            let g3 = (u4 >> 8u) | (u5 << 8u);
            var groups = array<u32, 4>(g0, g1, g2, g3);

            var sq0: f32 = 0.0; var sx0: f32 = 0.0;
            var sq1: f32 = 0.0; var sx1: f32 = 0.0;
            var sq2: f32 = 0.0; var sx2: f32 = 0.0;
            var sq3: f32 = 0.0; var sx3: f32 = 0.0;
            let sb_v4 = b_v4 + sb * 8u;
            for (var g: u32 = 0u; g < 4u; g = g + 1u) {
                let bits = groups[g];
                let qa = vec4<f32>(f32((bits >> 0u) & 7u), f32((bits >> 3u) & 7u), f32((bits >> 6u) & 7u), f32((bits >> 9u) & 7u));
                let qb_v = vec4<f32>(f32((bits >> 12u) & 7u), f32((bits >> 15u) & 7u), f32((bits >> 18u) & 7u), f32((bits >> 21u) & 7u));
                let goff = sb_v4 + g * 2u;
                { let xa = x_vec[xb0 + goff]; let xb = x_vec[xb0 + goff + 1u]; sq0 = sq0 + dot(qa, xa) + dot(qb_v, xb); sx0 = sx0 + dot(ones4, xa + xb); }
                if (cnt >= 2u) { let xa = x_vec[xb1 + goff]; let xb = x_vec[xb1 + goff + 1u]; sq1 = sq1 + dot(qa, xa) + dot(qb_v, xb); sx1 = sx1 + dot(ones4, xa + xb); }
                if (cnt >= 3u) { let xa = x_vec[xb2 + goff]; let xb = x_vec[xb2 + goff + 1u]; sq2 = sq2 + dot(qa, xa) + dot(qb_v, xb); sx2 = sx2 + dot(ones4, xa + xb); }
                if (cnt >= 4u) { let xa = x_vec[xb3 + goff]; let xb = x_vec[xb3 + goff + 1u]; sq3 = sq3 + dot(qa, xa) + dot(qb_v, xb); sx3 = sx3 + dot(ones4, xa + xb); }
            }
            acc0 = fma(eff_scale, sq0 - 4.0 * sx0, acc0);
            if (cnt >= 2u) { acc1 = fma(eff_scale, sq1 - 4.0 * sx1, acc1); }
            if (cnt >= 3u) { acc2 = fma(eff_scale, sq2 - 4.0 * sx2, acc2); }
            if (cnt >= 4u) { acc3 = fma(eff_scale, sq3 - 4.0 * sx3, acc3); }
        }
    }
    y_out[tk0 * params.rows + row] = acc0;
    if (cnt >= 2u) { y_out[tk1 * params.rows + row] = acc1; }
    if (cnt >= 3u) { y_out[tk2 * params.rows + row] = acc2; }
    if (cnt >= 4u) { y_out[tk3 * params.rows + row] = acc3; }
}
`;
}

export class PleWorkerClient {
  constructor(onProgress = null) {
    this.worker = new Worker(new URL('./ple_worker.mjs', import.meta.url), { type: 'module' });
    this.onProgress = onProgress;
    this._seq = 1;
    this._pending = new Map();
    this.worker.onmessage = (ev) => {
      const msg = ev.data || {};
      if (msg.type === 'progress') {
        if (this.onProgress) this.onProgress(msg);
        return;
      }
      const { id, ok, result, error } = msg;
      const entry = this._pending.get(id);
      if (!entry) return;
      this._pending.delete(id);
      if (ok) entry.resolve(result);
      else entry.reject(new Error(error || 'PLE worker error'));
    };
  }

  _call(cmd, payload) {
    return new Promise((resolve, reject) => {
      const id = this._seq++;
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, cmd, payload });
    });
  }

  init(opts) { return this._call('init', opts); }
  hotAttach(opts) { return this._call('hot_attach', opts); }
  syncFromUrl(opts) { return this._call('sync_from_url', opts); }
  lookup(tok_m2, tok_m1, tok_0) { return this._call('lookup', { tok_m2, tok_m1, tok_0 }); }
  lookupBatch(triplets) { return this._call('lookup_batch', { triplets }); }
  resetStats() { return this._call('reset_stats', {}); }
  stats() { return this._call('stats', {}); }
  async close() {
    try { await this._call('close', {}); } catch { /* ignore */ }
    this.worker.terminate();
  }
}

export class ExpertWorkerClient {
  constructor() {
    this.worker = new Worker(new URL('./expert_worker.mjs', import.meta.url), { type: 'module' });
    this._seq = 1;
    this._pending = new Map();
    this.worker.onmessage = (ev) => {
      const { id, ok, result, error } = ev.data || {};
      if (id === undefined) return;
      const entry = this._pending.get(id);
      if (!entry) return;
      this._pending.delete(id);
      if (ok) entry.resolve(result);
      else entry.reject(new Error(error || 'Expert worker error'));
    };
  }

  _call(cmd, payload) {
    return new Promise((resolve, reject) => {
      const id = this._seq++;
      this._pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, cmd, payload });
    });
  }

  init(opts) { return this._call('init', opts); }
  prefetch(items) {
    if (!items || !items.length) return;
    // Fire-and-forget 1-layer-ahead async prefetch into the Worker's fixed 16-slot staging ring
    this.worker.postMessage({ cmd: 'prefetch', payload: { items } });
  }
  fetchExperts(items) { return this._call('fetch_experts', { items }); }
  resetStats() { return this._call('reset_stats', {}); }
  stats() { return this._call('stats', {}); }
  async close() {
    try { await this._call('close', {}); } catch { /* ignore */ }
    this.worker.terminate();
  }
}

export class UmaResidentEngine {
  constructor({ device, wasmMod, hasSubgroups = true, maxKvTokens = 2048, layersPerSubmit = 4 }) {
    this.device = device;
    this.mod = wasmMod;
    this.hasSubgroups = hasSubgroups;
    this.maxKvTokens = maxKvTokens;
    this.layersPerSubmit = layersPerSubmit;

    this.executionMode = 'UMA_RESIDENT'; // 'UMA_RESIDENT' | 'DISCRETE_VRAM_LRU' | 'LOW_MEM_STREAM'
    this.isPooledMode = false;
    this.hasMtpWeights = false;
    this.manifest = null;
    this.shardBuffers = new Map();   // filename -> GPUBuffer
    this.skeletonBindings = null;    // non-expert bindings for pooled modes
    this.tensorIndex = new Map();    // tensor name -> record
    this.pipelines = new Map();
    this.layers = [];
    this.mtp = null;
    this.scratch = {};
    this.dynamicUniforms = {};
    this.staticUniforms = [];
    this.pleClient = null;
    this.pleMode = 'bypass';
    this.expertClient = null;
    this.expertPool = null;
    this.hostRamCache = null;
    this._cpuCoexecUploadF32 = null;
    this.pCacheMeta = 0;
    this.lastLayerExperts = [];
    this.prevLayerExperts = [];
    this.prefetchMode = 'streak2'; // 'streak2' | 'always' | 'off'
    this.cpuCoexecEnabled = false;
    this.cpuCoexecScratch = null;
    this.cpuCoexecStats = {
      enabled: false,
      pthreadsActive: false,
      simd128Active: false,
      expertsExecuted: 0,
      batchesExecuted: 0,
      totalMs: 0,
      bytesSavedGpuUpload: 0,
    };
    this.memoryBreakdown = {};
    this.decodeAllocCount = 0;       // Instrumented counter proving 0 allocations in hot loop!
    this.pos = 0;
    this.mtpCommittedPos = 0;
    this.tokHistory = [248044, 248044]; // [t-2, t-1] initialized to EOS
    this.stepProfile = this._newStepProfile();
  }

  _newStepProfile() {
    return {
      passes: 0,
      tokens: 0,
      totalMs: 0,
      mapAsyncMs: 0,
      cacheResolveMs: 0,
      fetchMs: 0,
      writeBufMs: 0,
      worklistWriteMs: 0,
      pleWaitMs: 0,
      cpuCoexecMs: 0,
      submitMs: 0,
      totalChunksTouched: 0,
      totalMisses: 0,
      totalL3Misses: 0,
      zeroMissLayers: 0,
      totalGroupsDispatched: 0,
    };
  }

  resetStepProfile() {
    this.stepProfile = this._newStepProfile();
  }

  getStepProfileSummary() {
    const p = this.stepProfile;
    const n = Math.max(1, p.passes);
    const totalLayers = n * Math.max(1, this.layers.length);
    const known = p.mapAsyncMs + p.cacheResolveMs + p.fetchMs + p.writeBufMs + p.worklistWriteMs + p.pleWaitMs + p.cpuCoexecMs + p.submitMs;
    const gpuTail = Math.max(0, p.totalMs - known);
    return {
      passes: p.passes,
      tokens: p.tokens,
      avgPassMs: Number((p.totalMs / n).toFixed(2)),
      mapAsyncMs: Number((p.mapAsyncMs / n).toFixed(2)),
      cacheResolveMs: Number((p.cacheResolveMs / n).toFixed(2)),
      fetchMs: Number((p.fetchMs / n).toFixed(2)),
      writeBufMs: Number((p.writeBufMs / n).toFixed(2)),
      worklistWriteMs: Number((p.worklistWriteMs / n).toFixed(2)),
      pleWaitMs: Number((p.pleWaitMs / n).toFixed(2)),
      cpuCoexecMs: Number((p.cpuCoexecMs / n).toFixed(2)),
      submitMs: Number((p.submitMs / n).toFixed(2)),
      gpuTailMs: Number((gpuTail / n).toFixed(2)),
      avgChunksPerLayer: Number((p.totalChunksTouched / totalLayers).toFixed(2)),
      avgGroupsPerLayer: Number((p.totalGroupsDispatched / totalLayers).toFixed(2)),
      zeroMissLayerPct: Number(((p.zeroMissLayers / totalLayers) * 100).toFixed(1)),
      avgMissesPerPass: Number((p.totalMisses / n).toFixed(1)),
      avgL3MissesPerPass: Number((p.totalL3Misses / n).toFixed(1)),
    };
  }

  _getWgslEx(kid, targetId, useSg, wgSize, quantFmt, swizzleLanes, hidden, hcLr, headDim, flagA, batchSize = 1, embedRepeatHc = 1) {
    const ptr = this.mod._thermal_q4_kernel_wgsl_ex_ptr(
      kid, targetId, useSg ? 1 : 0, wgSize, quantFmt, swizzleLanes,
      hidden, hcLr, headDim, flagA, batchSize, embedRepeatHc);
    const len = this.mod._thermal_q4_kernel_wgsl_len();
    return this.mod.UTF8ToString(ptr, len);
  }

  async _compile(name, code, layout = 'auto') {
    const sm = this.device.createShaderModule({ label: name, code });
    const info = await sm.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length > 0) {
      throw new Error(`WGSL compile error in ${name}: ${errs.map((e) => e.message).join('; ')}`);
    }
    const pipe = await this.device.createComputePipelineAsync({
      label: name,
      layout,
      compute: { module: sm, entryPoint: 'main' },
    });
    this.pipelines.set(name, pipe);
    return pipe;
  }

  _bindingForTensor(name) {
    if (this.skeletonBindings && this.skeletonBindings.has(name)) {
      return this.skeletonBindings.get(name);
    }
    const rec = this.tensorIndex.get(name);
    if (!rec) throw new Error(`Missing tensor in manifest: ${name}`);
    const buf = this.shardBuffers.get(rec.shard);
    if (!buf) throw new Error(`Missing loaded GPU shard: ${rec.shard} for ${name}`);
    return {
      rec,
      resource: { buffer: buf, offset: rec.offset, size: Math.max(4, align4(rec.bytes)) },
    };
  }

  _bg(pipeOrLayout, resources) {
    const layout = typeof pipeOrLayout === 'string'
      ? this.pipelines.get(pipeOrLayout).getBindGroupLayout(0)
      : pipeOrLayout;
    const entries = resources.map((res, binding) => ({
      binding,
      resource: res && res.buffer ? res : { buffer: res },
    }));
    return this.device.createBindGroup({ layout, entries });
  }

  _createSharedLayouts() {
    this.gemvLayout = this.device.createBindGroupLayout({
      label: 'bgl_quant_gemv',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.gemvPipeLayout = this.device.createPipelineLayout({
      label: 'pl_quant_gemv',
      bindGroupLayouts: [this.gemvLayout],
    });

    this.hcUpCombLayout = this.device.createBindGroupLayout({
      label: 'bgl_hc_up_combine',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.hcUpCombPipeLayout = this.device.createPipelineLayout({
      label: 'pl_hc_up_combine',
      bindGroupLayouts: [this.hcUpCombLayout],
    });

    this.hcUpFinalLayout = this.device.createBindGroupLayout({
      label: 'bgl_hc_up_final',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.hcUpFinalPipeLayout = this.device.createPipelineLayout({
      label: 'pl_hc_up_final',
      bindGroupLayouts: [this.hcUpFinalLayout],
    });
  }

  // Helper to create a pre-bound QuantGemv op sharing ONE bind group across B = 1..4!
  _makeGemvOp(tensorName, xBuf, yBuf) {
    const { rec, resource } = this._bindingForTensor(tensorName);
    const rows = rec.dims[0];
    const cols = rec.dims[1];
    const nb = cols / BLOCK_ELEMS[rec.quant];
    const sw = rec.quant === 'FP16' ? 0 : rec.swizzle_lanes;
    const useKSplitQ = this.isPooledMode && sw === 16 && rows <= 32768 && (rec.quant === 'Q8_0' || rec.quant === 'Q4_0');
    const useWideFp16 = this.isPooledMode && rec.quant === 'FP16' && rows <= 512;
    const baseName = useKSplitQ
      ? `gemv_ksplit_${rec.quant}_16`
      : (useWideFp16 ? 'gemv_wide_FP16_0' : `gemv_${rec.quant}_${sw}`);
    const uBuf = makeUniform(this.device, `uG:${tensorName}`, new Uint32Array([rows, cols, nb, 0]));
    this.staticUniforms.push(uBuf);
    const pipes = [
      null,
      this.pipelines.get(`${baseName}_b1`),
      this.pipelines.get(`${baseName}_b2`),
      this.pipelines.get(`${baseName}_b3`),
      this.pipelines.get(`${baseName}_b4`),
    ];
    const gx = useKSplitQ
      ? Math.ceil(rows / 16)
      : (useWideFp16 ? rows : (rec.quant === 'FP16' ? Math.ceil(rows / 4) : Math.ceil(rows / 64)));
    return {
      pipes,
      pipe: pipes[1],
      bg: this._bg(this.gemvLayout, [uBuf, resource, xBuf, yBuf]),
      gx,
    };
  }

  _buildLayer(pfx, lIdx, isQsa, hasPle, { kvWriteU, qsaAttnU, isMtp = false }) {
    const { hiddenSize: H, hcCount: HC, numExperts, topK, moeInter } = this.cfg;
    const sc = this.scratch;
    const du = this.dynamicUniforms;
    const hcH = HC * H;
    const layer = { index: lIdx, isQsa, hasPle, isMtp };

    if (hasPle) {
      layer.pleKeyOp = this._makeGemvOp(`${pfx}.ple.key_proj.weight`, sc.pleEmb, sc.pleKey);
      layer.pleValOp = this._makeGemvOp(`${pfx}.ple.value_proj.weight`, sc.pleEmb, sc.pleVal);
      const nk = this._bindingForTensor(`${pfx}.ple.norm_key.weight`);
      const nq = this._bindingForTensor(`${pfx}.ple.norm_query.weight`);
      const nc = this._bindingForTensor(`${pfx}.ple.norm_conv.weight`);
      const normsBuf = makeStorage(this.device, `pleNorms_L${lIdx}`, 3 * hcH * 2);
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(nk.resource.buffer, nk.resource.offset, normsBuf, 0, hcH * 2);
      enc.copyBufferToBuffer(nq.resource.buffer, nq.resource.offset, normsBuf, hcH * 2, hcH * 2);
      enc.copyBufferToBuffer(nc.resource.buffer, nc.resource.offset, normsBuf, 2 * hcH * 2, hcH * 2);
      this.device.queue.submit([enc.finish()]);

      const convW = this._bindingForTensor(`${pfx}.ple.conv1d.weight`);
      layer.pleNormsBuf = normsBuf;
      layer.pleStepBg = this._bg('ple_step', [
        du.ple, sc.hyperA, sc.pleKey, sc.pleVal, normsBuf, convW.resource, sc.pleConvState, sc.hyperB,
      ]);
      layer.pleReplayBg = this._bg('ple_step', [
        du.ple, sc.pleVerifyHidIn, sc.pleVerifyKey, sc.pleVerifyVal, normsBuf, convW.resource, sc.pleConvState, sc.hyperB,
      ]);
    }

    layer.attnHc = {
      rmsBg: this._bg('rmsnorm', [du.hcRms, sc.hyperA, this._bindingForTensor(`${pfx}.attn_hyper_connection.hc_norm.weight`).resource, sc.hcNormScratch]),
      downOp: this._makeGemvOp(`${pfx}.attn_hyper_connection.input_mix_weight_down.weight`, sc.hcNormScratch, sc.hcHDownRaw),
      injOp: this._makeGemvOp(`${pfx}.attn_hyper_connection.block_inject_weight.weight`, sc.hcNormScratch, sc.hcInjRaw),
      upBg: this._bg(this.hcUpCombLayout, [
        sc.hcNormScratch, sc.hcHDownRaw,
        this._bindingForTensor(`${pfx}.attn_hyper_connection.input_mix_weight_up.weight`).resource,
        sc.mixed, sc.hcInjRaw, sc.injectW,
      ]),
    };
    layer.attnHcInjBg = this._bg('hc_inject', [du.inject, sc.hyperA, sc.subOut, sc.injectW, sc.hyperB]);

    if (!isQsa) {
      const convState = makeStorage(this.device, `gdnConvSt_L${lIdx}`, 8192 * 3 * 4, GPUBufferUsage.COPY_SRC);
      const recState = makeStorage(this.device, `gdnRecSt_L${lIdx}`, 32 * 128 * 128 * 4, GPUBufferUsage.COPY_SRC);
      const convStateSnap = this.hasMtpWeights ? makeStorage(this.device, `gdnConvSnap_L${lIdx}`, 8192 * 3 * 4, GPUBufferUsage.COPY_SRC) : null;
      const recStateSnap = this.hasMtpWeights ? makeStorage(this.device, `gdnRecSnap_L${lIdx}`, 32 * 128 * 128 * 4, GPUBufferUsage.COPY_SRC) : null;
      const verifyQkvRaw = this.hasMtpWeights ? makeStorage(this.device, `gdnVQkv_L${lIdx}`, MAX_BATCH * 8192 * 4) : null;
      const verifyZ = this.hasMtpWeights ? makeStorage(this.device, `gdnVZ_L${lIdx}`, MAX_BATCH * 4096 * 4) : null;
      const verifyA = this.hasMtpWeights ? makeStorage(this.device, `gdnVA_L${lIdx}`, MAX_BATCH * 32 * 4) : null;
      const verifyB = this.hasMtpWeights ? makeStorage(this.device, `gdnVB_L${lIdx}`, MAX_BATCH * 32 * 4) : null;

      const gdnParamsBuf = makeStorage(this.device, `gdnParamsF16_L${lIdx}`, (32 + 32 + 128) * 2);
      const al = this._bindingForTensor(`${pfx}.linear_attn.A_log`);
      const db = this._bindingForTensor(`${pfx}.linear_attn.dt_bias`);
      const nw = this._bindingForTensor(`${pfx}.linear_attn.norm.weight`);
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(al.resource.buffer, al.resource.offset, gdnParamsBuf, 0, 32 * 2);
      enc.copyBufferToBuffer(db.resource.buffer, db.resource.offset, gdnParamsBuf, 32 * 2, 32 * 2);
      enc.copyBufferToBuffer(nw.resource.buffer, nw.resource.offset, gdnParamsBuf, 64 * 2, 128 * 2);
      this.device.queue.submit([enc.finish()]);

      const convW = this._bindingForTensor(`${pfx}.linear_attn.conv1d.weight`).resource;
      layer.gdn = {
        convState,
        recState,
        convStateSnap,
        recStateSnap,
        verifyQkvRaw,
        verifyZ,
        verifyA,
        verifyB,
        gdnParamsBuf,
        inQkv: this._makeGemvOp(`${pfx}.linear_attn.in_proj_qkv.weight`, sc.mixed, sc.gdnQkvRaw),
        inZ: this._makeGemvOp(`${pfx}.linear_attn.in_proj_z.weight`, sc.mixed, sc.gdnZ),
        inA: this._makeGemvOp(`${pfx}.linear_attn.in_proj_a.weight`, sc.mixed, sc.gdnA),
        inB: this._makeGemvOp(`${pfx}.linear_attn.in_proj_b.weight`, sc.mixed, sc.gdnB),
        convBg: this._bg('gdn_conv', [du.gdnConv, sc.gdnQkvRaw, convW, convState, sc.gdnQkvConv]),
        stepBg: this._bg('gdn_step', [du.gdnStep, sc.gdnQkvConv, sc.gdnZ, sc.gdnA, sc.gdnB, gdnParamsBuf, recState, sc.gdnOut]),
        replayConvBg: verifyQkvRaw ? this._bg('gdn_conv', [du.gdnConv, verifyQkvRaw, convW, convState, sc.gdnQkvConv]) : null,
        replayStepBg: verifyZ ? this._bg('gdn_step', [du.gdnStep, sc.gdnQkvConv, verifyZ, verifyA, verifyB, gdnParamsBuf, recState, sc.gdnOut]) : null,
        outProj: this._makeGemvOp(`${pfx}.linear_attn.out_proj.weight`, sc.gdnOut, sc.subOut),
      };
    } else {
      const kvSlots = 2 * this.maxKvTokens;
      const tag = isMtp ? 'MTP' : `L${lIdx}`;
      const kQ = makeStorage(this.device, `qsaKQ_${tag}`, kvSlots * 32 * 4);
      const kSc = makeStorage(this.device, `qsaKSc_${tag}`, kvSlots * 8 * 4);
      const vQ = makeStorage(this.device, `qsaVQ_${tag}`, kvSlots * 32 * 4);
      const vSc = makeStorage(this.device, `qsaVSc_${tag}`, kvSlots * 8 * 4);

      layer.qsa = {
        kQ, kSc, vQ, vSc,
        qProj: this._makeGemvOp(`${pfx}.self_attn.q_proj.weight`, sc.mixed, sc.qsaQGate),
        kProj: this._makeGemvOp(`${pfx}.self_attn.k_proj.weight`, sc.mixed, sc.qsaK),
        vProj: this._makeGemvOp(`${pfx}.self_attn.v_proj.weight`, sc.mixed, sc.qsaV),
        splitBg: this._bg('qsa_split_q_gate', [du.qsaSplit, sc.qsaQGate, sc.qsaQ, sc.qsaGate]),
        qNormBg: this._bg('rmsnorm', [du.qNorm, sc.qsaQ, this._bindingForTensor(`${pfx}.self_attn.q_norm.weight`).resource, sc.qsaQNorm]),
        kNormBg: this._bg('rmsnorm', [du.kNorm, sc.qsaK, this._bindingForTensor(`${pfx}.self_attn.k_norm.weight`).resource, sc.qsaKNorm]),
        ropeQBg: this._bg('mrope_256', [du.ropeQ, sc.qsaPosIds, sc.qsaQNorm, sc.ropeInvFreq]),
        ropeKBg: this._bg('mrope_256', [du.ropeK, sc.qsaPosIds, sc.qsaKNorm, sc.ropeInvFreq]),
        kvWriteBg: this._bg('qsa_kv_write', [kvWriteU, sc.qsaKNorm, sc.qsaV, kQ, kSc, vQ, vSc]),
        attnBg: this._bg('qsa_attn_nvfp4', [
          qsaAttnU, sc.qsaQNorm, sc.qsaGate, sc.qsaSelectedIdx, kQ, kSc, vQ, vSc, sc.qsaAttnOut,
        ]),
        oProj: this._makeGemvOp(`${pfx}.self_attn.o_proj.weight`, sc.qsaAttnOut, sc.subOut),
      };
    }

    layer.mlpHc = {
      rmsBg: this._bg('rmsnorm', [du.hcRms, sc.hyperB, this._bindingForTensor(`${pfx}.mlp_hyper_connection.hc_norm.weight`).resource, sc.hcNormScratch]),
      downOp: this._makeGemvOp(`${pfx}.mlp_hyper_connection.input_mix_weight_down.weight`, sc.hcNormScratch, sc.hcHDownRaw),
      injOp: this._makeGemvOp(`${pfx}.mlp_hyper_connection.block_inject_weight.weight`, sc.hcNormScratch, sc.hcInjRaw),
      upBg: this._bg(this.hcUpCombLayout, [
        sc.hcNormScratch, sc.hcHDownRaw,
        this._bindingForTensor(`${pfx}.mlp_hyper_connection.input_mix_weight_up.weight`).resource,
        sc.mixed, sc.hcInjRaw, sc.injectW,
      ]),
    };
    layer.mlpHcInjBg = this._bg('hc_inject', [du.inject, sc.hyperB, sc.subOut, sc.injectW, sc.hyperA]);

    const usePooledExperts = this.isPooledMode && !isMtp;
    const exp0Gu = this.tensorIndex.get(`${pfx}.expert.0.gate_up_proj`);
    const exp0Dn = this.tensorIndex.get(`${pfx}.expert.0.down_proj`);
    if (!exp0Gu || !exp0Dn) throw new Error(`Missing expert 0 in ${pfx}`);
    const expQuant = exp0Gu.quant;

    if (usePooledExperts) {
      layer.moe = {
        pooled: true,
        expQuant,
        isQ3: expQuant === 'Q3_K',
        guBytes: exp0Gu.bytes,
        dnBytes: exp0Dn.bytes,
        slotBytes: exp0Gu.bytes + exp0Dn.bytes,
        downOffU32: exp0Gu.bytes >>> 2,
        blkElems: BLOCK_ELEMS[expQuant],
        routerGemv: this._makeGemvOp(`${pfx}.mlp.gate.weight`, sc.mixed, sc.routerLogits),
        routerTopkBg: this._bg('moe_router', [du.router, sc.routerLogits, sc.topkIds, sc.topkWeights]),
        routedSwigluBg: this._bg('swiglu_split', [du.swigluRouted, sc.routedGateUp, sc.routedAct]),
        sharedGateOp: this._makeGemvOp(`${pfx}.mlp.shared_expert.gate_proj.weight`, sc.mixed, sc.sharedGate),
        sharedUpOp: this._makeGemvOp(`${pfx}.mlp.shared_expert.up_proj.weight`, sc.mixed, sc.sharedUp),
        sharedSwigluBg: this._bg('swiglu_split', [du.swigluShared, sc.sharedGateUp, sc.sharedAct]),
        sharedDownOp: this._makeGemvOp(`${pfx}.mlp.shared_expert.down_proj.weight`, sc.sharedAct, sc.sharedOut),
        sharedGateLogitOp: this._makeGemvOp(`${pfx}.mlp.shared_expert_gate.weight`, sc.mixed, sc.sharedGateLogit),
        scatterBg: this._bg('moe_scatter', [du.scatter, sc.routedDown, sc.topkWeights, sc.sharedOut, sc.sharedGateLogit, sc.subOut]),
      };
    } else {
      const gateUpOffsets = new Uint32Array(numExperts);
      const downOffsets = new Uint32Array(numExperts);
      let expShardGu = null;
      let expShardDown = null;
      let expShardGuName = null;
      let expShardDnName = null;
      for (let e = 0; e < numExperts; ++e) {
        const guRec = this.tensorIndex.get(`${pfx}.expert.${e}.gate_up_proj`);
        const dnRec = this.tensorIndex.get(`${pfx}.expert.${e}.down_proj`);
        if (!guRec || !dnRec) throw new Error(`Missing expert ${e} in ${pfx}`);
        if (e === 0) {
          expShardGuName = guRec.shard;
          expShardDnName = dnRec.shard;
          expShardGu = this.shardBuffers.get(guRec.shard);
          expShardDown = this.shardBuffers.get(dnRec.shard);
        } else if (guRec.shard !== expShardGuName || dnRec.shard !== expShardDnName) {
          throw new Error(`${pfx} expert ${e} split across shards (${guRec.shard}/${dnRec.shard} vs ${expShardGuName}/${expShardDnName})`);
        }
        gateUpOffsets[e] = guRec.offset >>> 2;
        downOffsets[e] = dnRec.offset >>> 2;
      }
      const guOffBuf = makeStorage(this.device, `expGuOff_${isMtp ? 'MTP' : `L${lIdx}`}`, numExperts * 4);
      const dnOffBuf = makeStorage(this.device, `expDnOff_${isMtp ? 'MTP' : `L${lIdx}`}`, numExperts * 4);
      this.device.queue.writeBuffer(guOffBuf, 0, gateUpOffsets);
      this.device.queue.writeBuffer(dnOffBuf, 0, downOffsets);

      const blkElemsExp = BLOCK_ELEMS[expQuant];
      const uRoutedGu = makeUniform(this.device, `uRGu_${isMtp ? 'MTP' : `L${lIdx}`}`, new Uint32Array([2 * moeInter, H, H / blkElemsExp, topK]));
      const uRoutedDn = makeUniform(this.device, `uRDn_${isMtp ? 'MTP' : `L${lIdx}`}`, new Uint32Array([H, moeInter, moeInter / blkElemsExp, topK]));
      this.staticUniforms.push(uRoutedGu, uRoutedDn);
      const guPipe = `moe_routed_${expQuant}_shared`;
      const dnPipe = `moe_routed_${expQuant}_perk`;

      layer.moe = {
        pooled: false,
        guOffBuf,
        dnOffBuf,
        routerGemv: this._makeGemvOp(`${pfx}.mlp.gate.weight`, sc.mixed, sc.routerLogits),
        routerTopkBg: this._bg('moe_router', [du.router, sc.routerLogits, sc.topkIds, sc.topkWeights]),
        routedGuPipe: this.pipelines.get(guPipe),
        routedGuBg: this._bg(guPipe, [uRoutedGu, expShardGu, guOffBuf, sc.topkIds, sc.mixed, sc.routedGateUp]),
        routedSwigluBg: this._bg('swiglu_split', [du.swigluRouted, sc.routedGateUp, sc.routedAct]),
        routedDnPipe: this.pipelines.get(dnPipe),
        routedDnBg: this._bg(dnPipe, [uRoutedDn, expShardDown, dnOffBuf, sc.topkIds, sc.routedAct, sc.routedDown]),
        sharedGateOp: this._makeGemvOp(`${pfx}.mlp.shared_expert.gate_proj.weight`, sc.mixed, sc.sharedGate),
        sharedUpOp: this._makeGemvOp(`${pfx}.mlp.shared_expert.up_proj.weight`, sc.mixed, sc.sharedUp),
        sharedSwigluBg: this._bg('swiglu_split', [du.swigluShared, sc.sharedGateUp, sc.sharedAct]),
        sharedDownOp: this._makeGemvOp(`${pfx}.mlp.shared_expert.down_proj.weight`, sc.sharedAct, sc.sharedOut),
        sharedGateLogitOp: this._makeGemvOp(`${pfx}.mlp.shared_expert_gate.weight`, sc.mixed, sc.sharedGateLogit),
        scatterBg: this._bg('moe_scatter', [du.scatter, sc.routedDown, sc.topkWeights, sc.sharedOut, sc.sharedGateLogit, sc.subOut]),
      };
    }

    return layer;
  }

  _initExpertCachePool({ expertCacheMiB }) {
    const Q3_SLOT_BYTES = 1351680; // 901,120 (gate_up) + 450,560 (down)
    const Q2_SLOT_BYTES = 1032192; // 688,128 (gate_up) + 344,064 (down)
    const BYPASS_SLOTS = MAX_BATCH * this.cfg.topK; // 32 transient slots for TinyLFU-rejected cold scans
    const BYPASS_SLOT_BYTES = Q3_SLOT_BYTES;
    // 2-tier compact MAP_WRITE | COPY_SRC staging rings (small: 2.58 MiB for 1-2 misses/layer,
    // med: 5.16 MiB for 3-5 misses/layer; rare >5-miss layers fall back to writeBuffer).
    // Minimizes Chrome Mojo MAP_WRITE IPC flush bytes per layer while avoiding Dawn writeBuffer copy.
    const UPLOAD_RING_SLOTS = 4;
    const UPLOAD_STAGE_SMALL_BYTES = 2 * Q3_SLOT_BYTES; // 2,703,360 B (2.58 MiB: 2 Q3 or 2 Q2)
    const UPLOAD_STAGE_MED_BYTES = 4 * Q3_SLOT_BYTES;   // 5,406,720 B (5.16 MiB: 4 Q3 or 5 Q2)
    const WL_STRIDE = 6; // [slotBaseU32, count, tk0, tk1, tk2, tk3]
    const WL_BYTES = MAX_BATCH * this.cfg.topK * WL_STRIDE * 4;
    const deviceMaxBind = Math.min(
      this.device.limits?.maxStorageBufferBindingSize || (512 * 1024 * 1024),
      this.device.limits?.maxBufferSize || (512 * 1024 * 1024)
    );
    // Consolidate expert pool chunks up to ~1.94 GiB on 2 GiB-capable discrete GPUs (2-3 chunks total),
    // while keeping <= 480 MiB chunks on 512 MiB-capped adapters.
    const MAX_CHUNK_BYTES = deviceMaxBind >= 1024 * 1024 * 1024
      ? Math.min(deviceMaxBind - 64 * 1024 * 1024, 1984 * 1024 * 1024)
      : Math.min(deviceMaxBind, 480 * 1024 * 1024);

    const totalBudgetBytes = Math.max(256, expertCacheMiB) * 1024 * 1024;
    const q3BudgetBytes = Math.floor(totalBudgetBytes * 0.125);
    const capQ3 = Math.min(1024, Math.max(64, Math.floor(q3BudgetBytes / Q3_SLOT_BYTES)));
    const maxPerChunkQ3 = Math.floor(MAX_CHUNK_BYTES / Q3_SLOT_BYTES);
    const q3ChunkCount = Math.ceil(capQ3 / maxPerChunkQ3);
    const slotsPerChunkQ3 = Math.ceil(capQ3 / q3ChunkCount);

    const remBudget = Math.max(64 * Q2_SLOT_BYTES, totalBudgetBytes - capQ3 * Q3_SLOT_BYTES);
    const capQ2 = Math.min(9216, Math.max(64, Math.floor(remBudget / Q2_SLOT_BYTES)));
    const maxPerChunkQ2 = Math.floor(MAX_CHUNK_BYTES / Q2_SLOT_BYTES);
    const q2ChunkCount = Math.ceil(capQ2 / maxPerChunkQ2);
    const slotsPerChunkQ2 = Math.ceil(capQ2 / q2ChunkCount);

    // Initialize C++23 WASM DualQuantExpertCache (zero allocations on hot path!)
    this.mod._thermal_q4_cache_init(capQ2, capQ3, slotsPerChunkQ2, slotsPerChunkQ3);
    if (!this.pCacheMeta) {
      this.pCacheMeta = this.mod._malloc(16);
    }

    const sc = this.scratch;
    const chunks = [];
    let poolVramBytes = 0;

    // 1. Q3_K pool chunks [0 .. q3ChunkCount - 1]
    for (let c = 0; c < q3ChunkCount; ++c) {
      const nSlots = Math.min(slotsPerChunkQ3, capQ3 - c * slotsPerChunkQ3);
      const byteSize = nSlots * Q3_SLOT_BYTES;
      const buf = makeStorage(this.device, `expPool_Q3_c${c}`, byteSize);
      const worklistBuf = makeStorage(this.device, `wl_Q3_c${c}`, WL_BYTES);
      const uGu = makeUniform(this.device, `uPoolGu_Q3_c${c}`, new Uint32Array(8));
      const uDn = makeUniform(this.device, `uPoolDn_Q3_c${c}`, new Uint32Array(8));
      chunks.push({
        id: chunks.length,
        kind: 'Q3_K',
        slotBytes: Q3_SLOT_BYTES,
        slotU32s: Q3_SLOT_BYTES >>> 2,
        nSlots,
        byteSize,
        buf,
        worklistBuf,
        uGu,
        uDn,
        wlU32: new Uint32Array(MAX_BATCH * this.cfg.topK * WL_STRIDE),
        uGuU32: new Uint32Array(8),
        uDnU32: new Uint32Array(8),
        wlLen: 0,
        pipeGuQ3: this.pipelines.get('moe_pooled_Q3_K_shared'),
        pipeDnQ3: this.pipelines.get('moe_pooled_Q3_K_perk'),
        bgGuQ3: this._bg('moe_pooled_Q3_K_shared', [uGu, buf, worklistBuf, sc.mixed, sc.routedGateUp]),
        bgDnQ3: this._bg('moe_pooled_Q3_K_perk', [uDn, buf, worklistBuf, sc.routedAct, sc.routedDown]),
      });
      poolVramBytes += byteSize;
    }

    // 2. Q2_K pool chunks [q3ChunkCount .. q3ChunkCount + q2ChunkCount - 1]
    for (let c = 0; c < q2ChunkCount; ++c) {
      const nSlots = Math.min(slotsPerChunkQ2, capQ2 - c * slotsPerChunkQ2);
      const byteSize = nSlots * Q2_SLOT_BYTES;
      const buf = makeStorage(this.device, `expPool_Q2_c${c}`, byteSize);
      const worklistBuf = makeStorage(this.device, `wl_Q2_c${c}`, WL_BYTES);
      const uGu = makeUniform(this.device, `uPoolGu_Q2_c${c}`, new Uint32Array(8));
      const uDn = makeUniform(this.device, `uPoolDn_Q2_c${c}`, new Uint32Array(8));
      chunks.push({
        id: chunks.length,
        kind: 'Q2_K',
        slotBytes: Q2_SLOT_BYTES,
        slotU32s: Q2_SLOT_BYTES >>> 2,
        nSlots,
        byteSize,
        buf,
        worklistBuf,
        uGu,
        uDn,
        wlU32: new Uint32Array(MAX_BATCH * this.cfg.topK * WL_STRIDE),
        uGuU32: new Uint32Array(8),
        uDnU32: new Uint32Array(8),
        wlLen: 0,
        pipeGuQ2: this.pipelines.get('moe_pooled_Q2_K_shared'),
        pipeDnQ2: this.pipelines.get('moe_pooled_Q2_K_perk'),
        bgGuQ2: this._bg('moe_pooled_Q2_K_shared', [uGu, buf, worklistBuf, sc.mixed, sc.routedGateUp]),
        bgDnQ2: this._bg('moe_pooled_Q2_K_perk', [uDn, buf, worklistBuf, sc.routedAct, sc.routedDown]),
      });
      poolVramBytes += byteSize;
    }

    // 3. Transient TinyLFU-Reject Bypass Chunk (index = q3ChunkCount + q2ChunkCount, ~41.25 MiB)
    const bypassBytes = BYPASS_SLOTS * BYPASS_SLOT_BYTES;
    const bypassBuf = makeStorage(this.device, 'expPool_Bypass', bypassBytes);
    const bypassWl = makeStorage(this.device, 'wl_Bypass', WL_BYTES);
    const bypassUGu = makeUniform(this.device, 'uPoolGu_Bypass', new Uint32Array(8));
    const bypassUDn = makeUniform(this.device, 'uPoolDn_Bypass', new Uint32Array(8));
    const bypassChunkIdx = chunks.length;
    chunks.push({
      id: bypassChunkIdx,
      kind: 'BYPASS',
      slotBytes: BYPASS_SLOT_BYTES,
      slotU32s: BYPASS_SLOT_BYTES >>> 2,
      nSlots: BYPASS_SLOTS,
      byteSize: bypassBytes,
      buf: bypassBuf,
      worklistBuf: bypassWl,
      uGu: bypassUGu,
      uDn: bypassUDn,
      wlU32: new Uint32Array(MAX_BATCH * this.cfg.topK * WL_STRIDE),
      uGuU32: new Uint32Array(8),
      uDnU32: new Uint32Array(8),
      wlLen: 0,
      pipeGuQ3: this.pipelines.get('moe_pooled_Q3_K_shared'),
      pipeDnQ3: this.pipelines.get('moe_pooled_Q3_K_perk'),
      bgGuQ3: this._bg('moe_pooled_Q3_K_shared', [bypassUGu, bypassBuf, bypassWl, sc.mixed, sc.routedGateUp]),
      bgDnQ3: this._bg('moe_pooled_Q3_K_perk', [bypassUDn, bypassBuf, bypassWl, sc.routedAct, sc.routedDown]),
      pipeGuQ2: this.pipelines.get('moe_pooled_Q2_K_shared'),
      pipeDnQ2: this.pipelines.get('moe_pooled_Q2_K_perk'),
      bgGuQ2: this._bg('moe_pooled_Q2_K_shared', [bypassUGu, bypassBuf, bypassWl, sc.mixed, sc.routedGateUp]),
      bgDnQ2: this._bg('moe_pooled_Q2_K_perk', [bypassUDn, bypassBuf, bypassWl, sc.routedAct, sc.routedDown]),
    });

    const makeUploadRing = (prefix, sizeBytes) => Array.from({ length: UPLOAD_RING_SLOTS }, (_, idx) => ({
      buf: this.device.createBuffer({
        label: `${prefix}_${idx}`,
        size: sizeBytes,
        usage: GPUBufferUsage.MAP_WRITE | GPUBufferUsage.COPY_SRC,
        mappedAtCreation: true,
      }),
      pendingMap: null,
    }));
    const uploadRingSmall = makeUploadRing('expUploadSmall', UPLOAD_STAGE_SMALL_BYTES);
    const uploadRingMed = makeUploadRing('expUploadMed', UPLOAD_STAGE_MED_BYTES);

    this.expertPool = {
      chunks,
      bypassChunkIdx,
      uploadRingSmall,
      uploadRingMed,
      uploadStageSmallBytes: UPLOAD_STAGE_SMALL_BYTES,
      uploadStageMedBytes: UPLOAD_STAGE_MED_BYTES,
      uploadCursorSmall: 0,
      uploadCursorMed: 0,
      capQ2,
      capQ3,
      totalSlots: capQ2 + capQ3,
      q2ChunkCount,
      q3ChunkCount,
      poolVramBytes,
      bypassBytes,
      slotBytesQ2: Q2_SLOT_BYTES,
      slotBytesQ3: Q3_SLOT_BYTES,
    };
    this.lastLayerExperts = Array.from({ length: this.cfg.numLayers }, () => []);
    this.prevLayerExperts = Array.from({ length: this.cfg.numLayers }, () => new Set());
  }

  // Loads manifest + streams weights according to executionMode:
  //   - 'UMA_RESIDENT': streams full model.q4b.part* shards (12.73 GiB) + optional mtp.q4b.part000
  //   - 'DISCRETE_VRAM_LRU': streams 2.58 GiB non-expert skeleton + mtp + TinyLFU+LRU expert pool (~3.7 GiB)
  //   - 'LOW_MEM_STREAM': streams 2.58 GiB non-expert skeleton + compact expert pool (~1.0 GiB), progressive PLE
  async init({
    manifest,
    baseUrl = null,
    useOpfs = true,
    executionMode = 'UMA_RESIDENT', // 'UMA_RESIDENT' | 'DISCRETE_VRAM_LRU' | 'LOW_MEM_STREAM'
    expertCacheMiB = null,          // null -> auto (3700 MiB for DISCRETE_VRAM_LRU, 1024 MiB for LOW_MEM_STREAM)
    hostRamCacheMiB = null,         // null -> auto Tier-2 Host RAM slab budget (0 disables L2 RAM cache)
    expertSourceMode = null,        // 'opfs' | 'http' (defaults to useOpfs ? 'opfs' : 'http')
    enableMtp = null,               // null -> true for UMA/DISCRETE_VRAM_LRU, false for LOW_MEM_STREAM
    enableCpuCoexec = null,         // null -> auto-enable in pooled mode ONLY when COI + MT WASM pthreads active
    syncNgramMode = 'eager',        // 'eager' | 'background' | 'skip' | 'bypass'
    cacheDirName = 'thermal-q4-cache',
    numLayers = 40,
    hiddenSize = 2048,
    hcCount = 4,
    hcLowRank = 256,
    vocabSize = 248320,
    numExperts = 256,
    topK = 8,
    moeInter = 512,
    onProgress = null,
  }) {
    this.manifest = manifest;
    this.executionMode = executionMode;
    this.isPooledMode = (executionMode === 'DISCRETE_VRAM_LRU' || executionMode === 'LOW_MEM_STREAM');
    const wantMtp = (enableMtp !== null) ? Boolean(enableMtp) : (executionMode !== 'LOW_MEM_STREAM');
    const targetCacheMiB = (expertCacheMiB !== null)
      ? Number(expertCacheMiB)
      : (executionMode === 'LOW_MEM_STREAM' ? 1024 : 3900);
    const expSrcMode = expertSourceMode || (useOpfs ? 'opfs' : 'http');
    const hasPthreads = Boolean(this.mod._thermal_q4_has_pthreads && this.mod._thermal_q4_has_pthreads() === 1);
    const hasSimd128 = Boolean(this.mod._thermal_q4_has_simd128 && this.mod._thermal_q4_has_simd128() === 1);
    const isCoi = Boolean(globalThis.crossOriginIsolated);
    // Default cpuCoexec to false in DISCRETE_VRAM_LRU (avoids 40x mixedReadback.mapAsync stalls on
    // discrete GPUs where L1 VRAM + L2 Host RAM covers ~99%+); auto-enable only in LOW_MEM_STREAM.
    this.cpuCoexecEnabled = this.isPooledMode && (
      enableCpuCoexec !== null
        ? Boolean(enableCpuCoexec) && Boolean(this.mod._thermal_q4_simd_experts_batch_c)
        : (executionMode === 'LOW_MEM_STREAM' && isCoi && hasPthreads && Boolean(this.mod._thermal_q4_simd_experts_batch_c))
    );
    this.cpuCoexecStats = {
      enabled: this.cpuCoexecEnabled,
      pthreadsActive: hasPthreads && isCoi,
      simd128Active: hasSimd128,
      expertsExecuted: 0,
      batchesExecuted: 0,
      totalMs: 0,
      bytesSavedGpuUpload: 0,
    };

    this.cfg = { numLayers, hiddenSize, hcCount, hcLowRank, vocabSize, numExperts, topK, moeInter };
    this.tensorIndex.clear();
    for (const t of manifest.tensors) {
      this.tensorIndex.set(t.name, t);
    }

    // 1. Stream weights into GPU according to executionMode
    const loader = new OpfsRingShardLoader(this.device, { cacheDirName, onProgress });
    let skeletonVramBytes = 0;
    let mtpVramBytes = 0;
    let umaModelVramBytes = 0;

    const mtpShards = wantMtp ? manifest.shards.filter((s) => s.kind === 'mtp') : [];
    if (this.isPooledMode) {
      // Stream ONLY non-expert skeleton (~2.582 GiB) into compact <= 480 MiB GPU buffers!
      const skel = await loader.loadNonExpertSkeletonToGpu(manifest, { baseUrl, useOpfs, numLayers });
      for (const [k, buf] of skel.gpuBuffers.entries()) {
        this.shardBuffers.set(k, buf);
      }
      this.skeletonBindings = skel.tensorBindings;
      skeletonVramBytes = skel.totalSkeletonBytes;
      // Load optional pinned MTP shard (~0.467 GiB)
      for (const s of mtpShards) {
        const loaded = useOpfs
          ? await loader.loadModelShardToGpu(s.filename, s.total_bytes, baseUrl)
          : await loader.loadModelShardDirectHttp(s.filename, s.total_bytes, baseUrl);
        this.shardBuffers.set(s.filename, loaded.gpuBuf);
        mtpVramBytes += loaded.totalBytes;
      }
      // Initialize Tier-2 Host RAM slab cache (L1 VRAM -> L2 Host RAM -> L3 OPFS/HTTP)
      if (this.hostRamCache) this.hostRamCache.clear();
      this.hostRamCache = new HostRamExpertCache({ budgetMiB: hostRamCacheMiB });
      this._cpuCoexecUploadF32 = new Float32Array(hiddenSize);

      // Initialize dedicated OPFS/HTTP Expert Fetcher & 1-Layer-Ahead SPSC Prefetch Worker
      this.expertClient = new ExpertWorkerClient();
      this.expertWorkerInfo = await this.expertClient.init({
        manifestTensors: manifest.tensors,
        baseUrl,
        sourceMode: expSrcMode,
        cacheDirName,
      });
    } else {
      let modelShards = manifest.shards.filter((s) => s.kind === 'model');
      if (numLayers < 40) {
        const neededShards = new Set();
        for (const t of manifest.tensors) {
          if (t.shard && t.shard.startsWith('model.q4b.')) {
            if (t.layer_id === 65535 || t.layer_id < numLayers) {
              neededShards.add(t.shard);
            }
          }
        }
        modelShards = modelShards.filter((s) => neededShards.has(s.filename));
      }
      const shardsToLoad = [...modelShards, ...mtpShards];
      for (const s of shardsToLoad) {
        const loaded = useOpfs
          ? await loader.loadModelShardToGpu(s.filename, s.total_bytes, baseUrl)
          : await loader.loadModelShardDirectHttp(s.filename, s.total_bytes, baseUrl);
        this.shardBuffers.set(s.filename, loaded.gpuBuf);
        if (s.kind === 'mtp') mtpVramBytes += loaded.totalBytes;
        else umaModelVramBytes += loaded.totalBytes;
      }
    }
    this.loaderStats = { ...loader.stats };
    const hasMtpWeights = mtpShards.length > 0 && this.tensorIndex.has('mtp.pre_fc_norm_hidden.weight');
    this.hasMtpWeights = hasMtpWeights;

    // 2. Attach dedicated Layer-1 OPFS PLE Worker
    this.pleClient = new PleWorkerClient(onProgress);
    const ngramShard = manifest.shards.find((s) => s.kind === 'ngram');
    let pleInit = (syncNgramMode === 'bypass')
      ? { attached: false, mode: 'bypass', reason: 'forced bypass' }
      : await this.pleClient.init({
          cacheDirName,
          filename: 'ngram.q4n',
          manifestTensors: manifest.tensors,
        });
    if (pleInit.mode !== 'opfs' && ngramShard && baseUrl && syncNgramMode !== 'skip' && syncNgramMode !== 'bypass') {
      const syncOpts = {
        cacheDirName,
        filename: ngramShard.filename,
        baseUrl,
        expectedBytes: ngramShard.total_bytes,
        manifestTensors: manifest.tensors,
      };
      if (syncNgramMode === 'eager') {
        pleInit = await this.pleClient.syncFromUrl(syncOpts);
      } else if (syncNgramMode === 'background') {
        this.pleSyncPromise = this.pleClient.syncFromUrl(syncOpts).then((res) => {
          this.pleMode = res.mode;
          this.pleInitInfo = res;
          return res;
        });
      }
    }
    this.pleMode = pleInit.mode;
    this.pleInitInfo = pleInit;

    // 3. Compile specialized pipelines ONCE (including batched B = 1..4 GEMV & HC + Q4_0 MoE for MTP!)
    this._createSharedLayouts();
    const tgt = this.hasSubgroups ? 0 : 3;
    const sg = this.hasSubgroups;
    const H = hiddenSize;
    const LR = hcLowRank;

    const compileJobs = [
      this._compile('embed_q4_sw0', this._getWgslEx(12, tgt, false, 64, 2, 0, H, LR, 256, 0, 1, 1)),
      this._compile('embed_q4_sw16', this._getWgslEx(12, tgt, false, 64, 2, 16, H, LR, 256, 0, 1, 1)),
      this._compile('embed_q4_1s_sw0', this._getWgslEx(12, tgt, false, 64, 2, 0, H, LR, 256, 0, 1, 0)),
      this._compile('embed_q4_1s_sw16', this._getWgslEx(12, tgt, false, 64, 2, 16, H, LR, 256, 0, 1, 0)),
      this._compile('rmsnorm', this._getWgslEx(0, tgt, sg, 64, 0, 0, H, LR, 256, 0)),
      this._compile('hc_inject', this._getWgslEx(2, tgt, false, 64, 0, 0, H, LR, 256, 0)),
      this._compile('mrope_256', this._getWgslEx(3, tgt, false, 64, 0, 0, H, LR, 256, 0)),
      this._compile('gdn_conv', this._getWgslEx(4, tgt, false, 64, 0, 0, H, LR, 128, 0)),
      this._compile('gdn_step', this._getWgslEx(5, tgt, sg, 128, 0, 0, H, LR, 128, 0)),
      this._compile('qsa_split_q_gate', this._getWgslEx(17, tgt, false, 64, 0, 0, H, LR, 256, 0)),
      this._compile('qsa_kv_write', this._getWgslEx(15, tgt, false, 16, 0, 0, H, LR, 256, 1)),
      this._compile('qsa_attn_nvfp4', this._getWgslEx(7, tgt, sg, 256, 0, 0, H, LR, 256, 1)),
      this._compile('moe_router', this._getWgslEx(8, tgt, false, numExperts, 0, 0, H, LR, 256, 0)),
      this._compile('swiglu_split', this._getWgslEx(13, tgt, false, 64, 0, 0, H, LR, 256, 0)),
      this._compile('moe_scatter', this._getWgslEx(10, tgt, false, 64, 0, 0, H, LR, 256, 0)),
      this._compile('ple_step', this._getWgslEx(11, tgt, sg, 64, 0, 0, H, LR, 256, 0)),
      this._compile('argmax', this._getWgslEx(16, tgt, false, 256, 0, 0, H, LR, 256, 0)),
      // GPU-indirect routed MoE GEMVs (Q2_K, Q3_K for target; Q4_0 for mtp.layers.0)
      this._compile('moe_routed_Q2_K_shared', this._getWgslEx(14, tgt, false, 64, 4, 16, H, LR, 256, 0)),
      this._compile('moe_routed_Q2_K_perk', this._getWgslEx(14, tgt, false, 64, 4, 16, H, LR, 256, 1)),
      this._compile('moe_routed_Q3_K_shared', this._getWgslEx(14, tgt, false, 64, 3, 16, H, LR, 256, 0)),
      this._compile('moe_routed_Q3_K_perk', this._getWgslEx(14, tgt, false, 64, 3, 16, H, LR, 256, 1)),
      this._compile('moe_routed_Q4_0_shared', this._getWgslEx(14, tgt, false, 64, 2, 16, H, LR, 256, 0)),
      this._compile('moe_routed_Q4_0_perk', this._getWgslEx(14, tgt, false, 64, 2, 16, H, LR, 256, 1)),
    ];
    if (this.isPooledMode) {
      compileJobs.push(
        this._compile('moe_pooled_Q2_K_shared', makeMoePooledGroupedWgsl('Q2_K', false)),
        this._compile('moe_pooled_Q2_K_perk', makeMoePooledGroupedWgsl('Q2_K', true)),
        this._compile('moe_pooled_Q3_K_shared', makeMoePooledGroupedWgsl('Q3_K', false)),
        this._compile('moe_pooled_Q3_K_perk', makeMoePooledGroupedWgsl('Q3_K', true)),
      );
    }
    for (let B = 1; B <= MAX_BATCH; ++B) {
      compileJobs.push(
        this._compile(`hc_up_combine_b${B}`, this._getWgslEx(18, tgt, false, 64, 0, 0, H, LR, 256, 1, B), this.hcUpCombPipeLayout),
        this._compile(`hc_up_final_b${B}`, this._getWgslEx(18, tgt, false, 64, 0, 0, H, LR, 256, 0, B), this.hcUpFinalPipeLayout),
        this._compile(`gemv_FP16_0_b${B}`, this._getWgslEx(9, tgt, false, 64, 0, 0, H, LR, 256, 0, B), this.gemvPipeLayout),
        this._compile(`gemv_Q8_0_16_b${B}`, this._getWgslEx(9, tgt, false, 64, 1, 16, H, LR, 256, 0, B), this.gemvPipeLayout),
        this._compile(`gemv_Q8_0_0_b${B}`, this._getWgslEx(9, tgt, false, 64, 1, 0, H, LR, 256, 0, B), this.gemvPipeLayout),
        this._compile(`gemv_Q4_0_16_b${B}`, this._getWgslEx(9, tgt, false, 64, 2, 16, H, LR, 256, 0, B), this.gemvPipeLayout),
        this._compile(`gemv_Q4_0_0_b${B}`, this._getWgslEx(9, tgt, false, 64, 2, 0, H, LR, 256, 0, B), this.gemvPipeLayout),
      );
      if (this.isPooledMode) {
        compileJobs.push(
          this._compile(`gemv_ksplit_Q8_0_16_b${B}`, makeQ8KSplitWgsl(B, 16), this.gemvPipeLayout),
          this._compile(`gemv_ksplit_Q4_0_16_b${B}`, makeQ4KSplitWgsl(B, 16), this.gemvPipeLayout),
          this._compile(`gemv_wide_FP16_0_b${B}`, makeFp16WideWgsl(B), this.gemvPipeLayout),
        );
      }
    }
    await Promise.all(compileJobs);

    // 4. Pre-allocate ALL shared B_MAX=4 scratch & dynamic uniform buffers ONCE (zero alloc during decode!)
    const hcH = hcCount * H;
    const sc = this.scratch;
    sc.hyperA = makeStorage(this.device, 'hyperA', MAX_BATCH * hcH * 4, GPUBufferUsage.COPY_SRC);
    sc.hyperB = makeStorage(this.device, 'hyperB', MAX_BATCH * hcH * 4, GPUBufferUsage.COPY_SRC);
    sc.finalLastHyper = makeStorage(this.device, 'finalLastHyper', hcH * 4, GPUBufferUsage.COPY_SRC);
    sc.hcNormScratch = makeStorage(this.device, 'hcNormScratch', MAX_BATCH * hcH * 4);
    sc.hcHDownRaw = makeStorage(this.device, 'hcHDownRaw', MAX_BATCH * LR * 4);
    sc.hcInjRaw = makeStorage(this.device, 'hcInjRaw', MAX_BATCH * hcCount * 4);
    sc.mixed = makeStorage(this.device, 'mixed', MAX_BATCH * H * 4, GPUBufferUsage.COPY_SRC);
    sc.injectW = makeStorage(this.device, 'injectW', MAX_BATCH * hcCount * 4);
    sc.subOut = makeStorage(this.device, 'subOut', MAX_BATCH * H * 4);

    // GDN scratch (B_MAX=4)
    sc.gdnQkvRaw = makeStorage(this.device, 'gdnQkvRaw', MAX_BATCH * 8192 * 4, GPUBufferUsage.COPY_SRC);
    sc.gdnQkvConv = makeStorage(this.device, 'gdnQkvConv', MAX_BATCH * 8192 * 4);
    sc.gdnZ = makeStorage(this.device, 'gdnZ', MAX_BATCH * 4096 * 4, GPUBufferUsage.COPY_SRC);
    sc.gdnA = makeStorage(this.device, 'gdnA', MAX_BATCH * 32 * 4, GPUBufferUsage.COPY_SRC);
    sc.gdnB = makeStorage(this.device, 'gdnB', MAX_BATCH * 32 * 4, GPUBufferUsage.COPY_SRC);
    sc.gdnOut = makeStorage(this.device, 'gdnOut', MAX_BATCH * 4096 * 4);

    // QSA scratch (B_MAX=4)
    sc.qsaQGate = makeStorage(this.device, 'qsaQGate', MAX_BATCH * 8192 * 4);
    sc.qsaQ = makeStorage(this.device, 'qsaQ', MAX_BATCH * 4096 * 4);
    sc.qsaQNorm = makeStorage(this.device, 'qsaQNorm', MAX_BATCH * 4096 * 4);
    sc.qsaGate = makeStorage(this.device, 'qsaGate', MAX_BATCH * 4096 * 4);
    sc.qsaK = makeStorage(this.device, 'qsaK', MAX_BATCH * 512 * 4);
    sc.qsaKNorm = makeStorage(this.device, 'qsaKNorm', MAX_BATCH * 512 * 4);
    sc.qsaV = makeStorage(this.device, 'qsaV', MAX_BATCH * 512 * 4);
    sc.qsaAttnOut = makeStorage(this.device, 'qsaAttnOut', MAX_BATCH * 4096 * 4);
    sc.qsaPosIds = makeStorage(this.device, 'qsaPosIds', 3 * MAX_BATCH * 4);
    sc.qsaSelectedIdx = makeStorage(this.device, 'qsaSelectedIdx', this.maxKvTokens * 4);
    const initSel = new Int32Array(this.maxKvTokens);
    for (let i = 0; i < this.maxKvTokens; ++i) initSel[i] = i;
    this.device.queue.writeBuffer(sc.qsaSelectedIdx, 0, initSel);

    // CPU FP64-precomputed RoPE inv_freq[32]
    const pInv = this.mod._malloc(32 * 4);
    this.mod._thermal_q4_rope_inv_freq_c(pInv, 64, 10000000.0);
    const invFreq = new Float32Array(this.mod.HEAPF32.subarray(pInv >>> 2, (pInv >>> 2) + 32));
    this.mod._free(pInv);
    sc.ropeInvFreq = makeStorage(this.device, 'ropeInvFreq', 32 * 4);
    this.device.queue.writeBuffer(sc.ropeInvFreq, 0, invFreq);

    // MoE scratch (B_MAX=4)
    sc.routerLogits = makeStorage(this.device, 'routerLogits', MAX_BATCH * numExperts * 4);
    sc.topkIds = makeStorage(this.device, 'topkIds', MAX_BATCH * topK * 4, GPUBufferUsage.COPY_SRC);
    sc.topkWeights = makeStorage(this.device, 'topkWeights', MAX_BATCH * topK * 4);
    if (this.isPooledMode) {
      sc.topkReadback = this.device.createBuffer({
        label: 'topkReadback',
        size: MAX_BATCH * topK * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      if (this.cpuCoexecEnabled) {
        sc.mixedReadback = this.device.createBuffer({
          label: 'mixedReadback',
          size: MAX_BATCH * H * 4,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        // Pre-allocate zero-GC WASM linear memory buffers for up to MAX_BATCH * topK (32) bypassed experts
        const maxJobs = MAX_BATCH * topK;
        const maxWeightSlot = 1351680; // Q3_K max expert bytes
        this.cpuCoexecScratch = {
          maxJobs,
          maxWeightSlot,
          pWeights: this.mod._malloc(maxJobs * maxWeightSlot),
          pX: this.mod._malloc(MAX_BATCH * H * 4),
          pY: this.mod._malloc(maxJobs * H * 4),
          pDesc: this.mod._malloc(maxJobs * 8 * 4),
        };
      }
    }
    sc.routedGateUp = makeStorage(this.device, 'routedGateUp', MAX_BATCH * topK * 2 * moeInter * 4);
    sc.routedAct = makeStorage(this.device, 'routedAct', MAX_BATCH * topK * moeInter * 4);
    sc.routedDown = makeStorage(this.device, 'routedDown', MAX_BATCH * topK * H * 4);
    sc.sharedGate = makeStorage(this.device, 'sharedGate', MAX_BATCH * moeInter * 4, GPUBufferUsage.COPY_SRC);
    sc.sharedUp = makeStorage(this.device, 'sharedUp', MAX_BATCH * moeInter * 4, GPUBufferUsage.COPY_SRC);
    sc.sharedGateUp = makeStorage(this.device, 'sharedGateUp', MAX_BATCH * 2 * moeInter * 4);
    sc.sharedAct = makeStorage(this.device, 'sharedAct', MAX_BATCH * moeInter * 4);
    sc.sharedOut = makeStorage(this.device, 'sharedOut', MAX_BATCH * H * 4);
    sc.sharedGateLogit = makeStorage(this.device, 'sharedGateLogit', MAX_BATCH * 4);

    // Layer-1 PLE scratch + rollback snapshot & replay buffers
    sc.pleEmb = makeStorage(this.device, 'pleEmb', MAX_BATCH * 2048 * 4);
    sc.pleKey = makeStorage(this.device, 'pleKey', MAX_BATCH * hcH * 4, GPUBufferUsage.COPY_SRC);
    sc.pleVal = makeStorage(this.device, 'pleVal', MAX_BATCH * H * 4, GPUBufferUsage.COPY_SRC);
    sc.pleConvState = makeStorage(this.device, 'pleConvState', hcH * 9 * 4, GPUBufferUsage.COPY_SRC);
    sc.pleConvStateSnap = makeStorage(this.device, 'pleConvStateSnap', hcH * 9 * 4, GPUBufferUsage.COPY_SRC);
    sc.pleVerifyHidIn = makeStorage(this.device, 'pleVerifyHidIn', MAX_BATCH * hcH * 4);
    sc.pleVerifyKey = makeStorage(this.device, 'pleVerifyKey', MAX_BATCH * hcH * 4);
    sc.pleVerifyVal = makeStorage(this.device, 'pleVerifyVal', MAX_BATCH * H * 4);

    // Logits & 32-byte batched argmax readback (up to 4 tokens x 8 bytes)
    sc.logits = makeStorage(this.device, 'logits', MAX_BATCH * vocabSize * 4, GPUBufferUsage.COPY_SRC);
    sc.argmaxOut = makeStorage(this.device, 'argmaxOut', MAX_BATCH * 8, GPUBufferUsage.COPY_SRC);
    sc.readback32 = this.device.createBuffer({
      label: 'argmaxReadback32',
      size: MAX_BATCH * 8,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    // Dynamic per-batch uniforms (updated via queue.writeBuffer, zero allocations!)
    const du = this.dynamicUniforms;
    du.embed = makeUniform(this.device, 'uEmbed', new Uint32Array([0, vocabSize, H / 32, 1, 0, 0, 0, 0]));
    du.hcRms = makeUniform(this.device, 'uHcRms', packU32F32([hcCount, H, { f: 1e-6 }, hcCount]));
    du.inject = makeUniform(this.device, 'uInject', new Uint32Array([1, 0, 0, 0]));
    du.router = makeUniform(this.device, 'uRouter', new Uint32Array([1, 1, 0, 0]));
    du.swigluRouted = makeUniform(this.device, 'uSwigluR', new Uint32Array([topK, moeInter, 0, 0]));
    du.swigluShared = makeUniform(this.device, 'uSwigluS', new Uint32Array([1, moeInter, 0, 0]));
    du.scatter = makeUniform(this.device, 'uScatter', new Uint32Array([1, 0, 0, 0]));
    du.gdnConv = makeUniform(this.device, 'uGdnConv', new Uint32Array([8192, 1, 4, 3]));
    du.gdnStep = makeUniform(this.device, 'uGdnStep', packU32F32([16, 32, 1, { f: 1e-6 }]));
    du.qsaSplit = makeUniform(this.device, 'uQsaSplit', new Uint32Array([16, 0, 0, 0]));
    du.qNorm = makeUniform(this.device, 'uQNorm', packU32F32([1, 256, { f: 1e-6 }, 16]));
    du.kNorm = makeUniform(this.device, 'uKNorm', packU32F32([1, 256, { f: 1e-6 }, 2]));
    du.ropeQ = makeUniform(this.device, 'uRopeQ', new Uint32Array([1, 16, 0, 0]));
    du.ropeK = makeUniform(this.device, 'uRopeK', new Uint32Array([1, 2, 0, 0]));
    du.kvWrite = makeUniform(this.device, 'uKvWrite', new Uint32Array([0, this.maxKvTokens, 2, 1]));
    du.qsaAttn = makeUniform(this.device, 'uQsaAttn', packU32F32([16, 2, 1, this.maxKvTokens, { f: 1.0 / 16.0 }, 1, 0, 0]));
    du.ple = makeUniform(this.device, 'uPle', packU32F32([{ f: 1e-6 }, { f: 1.0 / Math.sqrt(H) }, 1, 0]));

    const uHcRmsB1 = makeUniform(this.device, 'uHcRmsB1', packU32F32([hcCount, H, { f: 1e-6 }, hcCount]));
    const uArgmax = makeUniform(this.device, 'uArgmax', new Uint32Array([vocabSize, 0, 0, 0]));
    this.staticUniforms.push(uHcRmsB1, uArgmax);

    // Target 4-stream Embed op
    const embedBind = this._bindingForTensor('model.language_model.embed_tokens.weight');
    const embedPipeName = embedBind.rec.swizzle_lanes > 1 ? 'embed_q4_sw16' : 'embed_q4_sw0';
    this.embedOp = {
      pipe: this.pipelines.get(embedPipeName),
      bg: this._bg(embedPipeName, [du.embed, embedBind.resource, sc.hyperA]),
      gx: Math.ceil(H / 64),
    };

    // Initialize Dual-Quant TinyLFU + LRU Expert Cache Pool & Pre-Bound Chunk Worklists (if pooled mode)
    if (this.isPooledMode) {
      this._initExpertCachePool({ expertCacheMiB: targetCacheMiB });
    }

    // Build all target backbone layers
    this.layers = [];
    for (let l = 0; l < numLayers; ++l) {
      const pfx = `model.language_model.layers.${l}`;
      const isQsa = ((l + 1) % 4 === 0);
      const hasPle = (l === 1) && this.tensorIndex.has(`${pfx}.ple.key_proj.weight`);
      this.layers.push(this._buildLayer(pfx, l, isQsa, hasPle, { kvWriteU: du.kvWrite, qsaAttnU: du.qsaAttn, isMtp: false }));
    }

    // Target Final HC Mixer (batched B = 1..4 on sc.hyperA, AND B = 1 last-token-only on sc.finalLastHyper)
    const finalNormRes = this._bindingForTensor('model.language_model.hyper_connection_mixer.hc_norm.weight').resource;
    const finalUpRes = this._bindingForTensor('model.language_model.hyper_connection_mixer.input_mix_weight_up.weight').resource;
    this.finalHc = {
      rmsBg: this._bg('rmsnorm', [du.hcRms, sc.hyperA, finalNormRes, sc.hcNormScratch]),
      rmsLastBg: this._bg('rmsnorm', [uHcRmsB1, sc.finalLastHyper, finalNormRes, sc.hcNormScratch]),
      downOp: this._makeGemvOp('model.language_model.hyper_connection_mixer.input_mix_weight_down.weight', sc.hcNormScratch, sc.hcHDownRaw),
      upBg: this._bg(this.hcUpFinalLayout, [sc.hcNormScratch, sc.hcHDownRaw, finalUpRes, sc.mixed]),
    };
    this.lmHeadOp = this._makeGemvOp('lm_head.weight', sc.mixed, sc.logits);
    this.argmaxBg = this._bg('argmax', [uArgmax, sc.logits, sc.argmaxOut]);

    // 5. Optional Native 1-Layer MTP Draft Head (pinned in mtp.q4b.part000, sharing embed_tokens + lm_head!)
    this.mtp = null;
    if (hasMtpWeights) {
      sc.mtpEmbedRaw = makeStorage(this.device, 'mtpEmbedRaw', MAX_BATCH * H * 4);
      sc.mtpEmbNorm = makeStorage(this.device, 'mtpEmbNorm', MAX_BATCH * H * 4);
      sc.mtpEmbProj = makeStorage(this.device, 'mtpEmbProj', MAX_BATCH * H * 4);
      sc.mtpHiddenIn = makeStorage(this.device, 'mtpHiddenIn', MAX_BATCH * hcH * 4, GPUBufferUsage.COPY_SRC);
      sc.mtpHiddenNorm = makeStorage(this.device, 'mtpHiddenNorm', MAX_BATCH * hcH * 4, GPUBufferUsage.COPY_SRC);
      sc.mtpStreamIn = makeStorage(this.device, 'mtpStreamIn', hcH * 4);
      sc.mtpStreamOut = makeStorage(this.device, 'mtpStreamOut', hcH * 4, GPUBufferUsage.COPY_SRC);
      sc.mtpHiddenProj = makeStorage(this.device, 'mtpHiddenProj', MAX_BATCH * hcH * 4);
      sc.mtpAuxHyper = makeStorage(this.device, 'mtpAuxHyper', hcH * 4, GPUBufferUsage.COPY_SRC);
      sc.mtpLastTargetHyper = makeStorage(this.device, 'mtpLastTargetHyper', hcH * 4, GPUBufferUsage.COPY_SRC);
      sc.mtpPrefillChunkHyper = makeStorage(this.device, 'mtpPrefillChunkHyper', MAX_BATCH * hcH * 4, GPUBufferUsage.COPY_SRC);
      sc.mtpOnesInject = makeStorage(this.device, 'mtpOnesInject', MAX_BATCH * hcCount * 4);
      const ones = new Float32Array(MAX_BATCH * hcCount);
      ones.fill(1.0);
      this.device.queue.writeBuffer(sc.mtpOnesInject, 0, ones);

      du.mtpEmbRms = makeUniform(this.device, 'uMtpEmbRms', packU32F32([1, H, { f: 1e-6 }, 1]));
      du.mtpHidRms = makeUniform(this.device, 'uMtpHidRms', packU32F32([1, hcH, { f: 1e-6 }, 1]));

      const embed1sPipe = embedBind.rec.swizzle_lanes > 1 ? 'embed_q4_1s_sw16' : 'embed_q4_1s_sw0';
      const mtpLayer = this._buildLayer('mtp.layers.0', 0, true, false, { kvWriteU: du.kvWrite, qsaAttnU: du.qsaAttn, isMtp: true });
      const mtpFinalNormRes = this._bindingForTensor('mtp.hyper_connection_mixer.hc_norm.weight').resource;
      const mtpFinalUpRes = this._bindingForTensor('mtp.hyper_connection_mixer.input_mix_weight_up.weight').resource;

      this.mtp = {
        embedOp: {
          pipe: this.pipelines.get(embed1sPipe),
          bg: this._bg(embed1sPipe, [du.embed, embedBind.resource, sc.mtpEmbedRaw]),
          gx: Math.ceil(H / 64),
        },
        preFcEmbRmsBg: this._bg('rmsnorm', [du.mtpEmbRms, sc.mtpEmbedRaw, this._bindingForTensor('mtp.pre_fc_norm_embedding.weight').resource, sc.mtpEmbNorm]),
        fcEmbOp: this._makeGemvOp('mtp.fc_embedding.weight', sc.mtpEmbNorm, sc.mtpEmbProj),
        // Single full-width 8192-dim zero-centered RMSNorm (grounded against vLLM/SGLang/Ollama!)
        preFcHidRmsBg: this._bg('rmsnorm', [du.mtpHidRms, sc.mtpHiddenIn, this._bindingForTensor('mtp.pre_fc_norm_hidden.weight').resource, sc.mtpHiddenNorm]),
        fcHidOp: this._makeGemvOp('mtp.fc_hidden.weight', sc.mtpStreamIn, sc.mtpStreamOut),
        fuseAddBg: this._bg('hc_inject', [du.inject, sc.mtpHiddenProj, sc.mtpEmbProj, sc.mtpOnesInject, sc.hyperA]),
        layer: mtpLayer,
        finalHc: {
          rmsBg: this._bg('rmsnorm', [uHcRmsB1, sc.mtpAuxHyper, mtpFinalNormRes, sc.hcNormScratch]),
          downOp: this._makeGemvOp('mtp.hyper_connection_mixer.input_mix_weight_down.weight', sc.hcNormScratch, sc.hcHDownRaw),
          upBg: this._bg(this.hcUpFinalLayout, [sc.hcNormScratch, sc.hcHDownRaw, mtpFinalUpRes, sc.mixed]),
        },
      };
    }

    await this.device.queue.onSubmittedWorkDone();
    const stateEstBytes = this.hasMtpWeights ? (147 * 1024 * 1024) : (78 * 1024 * 1024);
    const poolBytes = this.expertPool ? (this.expertPool.poolVramBytes + this.expertPool.bypassBytes) : 0;
    const totalEstVramBytes = (this.isPooledMode ? skeletonVramBytes : umaModelVramBytes) + mtpVramBytes + poolBytes + stateEstBytes;
    this.memoryBreakdown = {
      executionMode: this.executionMode,
      skeletonMiB: Number((skeletonVramBytes / (1024 * 1024)).toFixed(1)),
      umaModelMiB: Number((umaModelVramBytes / (1024 * 1024)).toFixed(1)),
      mtpMiB: Number((mtpVramBytes / (1024 * 1024)).toFixed(1)),
      expertPoolMiB: this.expertPool ? Number((this.expertPool.poolVramBytes / (1024 * 1024)).toFixed(1)) : 0,
      bypassBufMiB: this.expertPool ? Number((this.expertPool.bypassBytes / (1024 * 1024)).toFixed(1)) : 0,
      stateEstMiB: Number((stateEstBytes / (1024 * 1024)).toFixed(1)),
      totalEstVramGiB: Number((totalEstVramBytes / 1073741824).toFixed(3)),
      expertCacheSlots: this.expertPool ? this.expertPool.totalSlots : (numLayers * numExperts),
      q2Slots: this.expertPool ? this.expertPool.capQ2 : 0,
      q3Slots: this.expertPool ? this.expertPool.capQ3 : 0,
      q2Chunks: this.expertPool ? this.expertPool.q2ChunkCount : 0,
      q3Chunks: this.expertPool ? this.expertPool.q3ChunkCount : 0,
      cpuCoexecEnabled: this.cpuCoexecEnabled,
      pthreadsActive: this.cpuCoexecStats.pthreadsActive,
      simd128Active: this.cpuCoexecStats.simd128Active,
      hostRamCacheBudgetMiB: this.hostRamCache ? this.hostRamCache.budgetMiB : 0,
      hostRamCacheEnabled: this.hostRamCache ? this.hostRamCache.enabled : false,
    };

    return {
      executionMode: this.executionMode,
      layers: this.layers.length,
      mtpLoaded: this.mtp !== null,
      pleMode: this.pleMode,
      pleInitInfo: this.pleInitInfo,
      loaderStats: this.loaderStats,
      memoryBreakdown: this.memoryBreakdown,
      expertWorkerInfo: this.expertWorkerInfo || null,
    };
  }

  _updateBatchUniforms(tokenIds, basePos, B) {
    const { hiddenSize: H, hcCount: HC, vocabSize, topK, moeInter } = this.cfg;
    const du = this.dynamicUniforms;
    const t0 = tokenIds[0] >>> 0;
    const t1 = (tokenIds[1] ?? 0) >>> 0;
    const t2 = (tokenIds[2] ?? 0) >>> 0;
    const t3 = (tokenIds[3] ?? 0) >>> 0;

    this.device.queue.writeBuffer(du.embed, 0, new Uint32Array([t0, vocabSize, H / 32, B, t0, t1, t2, t3]));
    this.device.queue.writeBuffer(du.hcRms, 0, packU32F32([HC, H, { f: 1e-6 }, B * HC]));
    this.device.queue.writeBuffer(du.inject, 0, new Uint32Array([B, 0, 0, 0]));
    this.device.queue.writeBuffer(du.router, 0, new Uint32Array([B, 1, 0, 0]));
    this.device.queue.writeBuffer(du.swigluRouted, 0, new Uint32Array([B * topK, moeInter, 0, 0]));
    this.device.queue.writeBuffer(du.swigluShared, 0, new Uint32Array([B, moeInter, 0, 0]));
    this.device.queue.writeBuffer(du.scatter, 0, new Uint32Array([B, 0, 0, 0]));
    this.device.queue.writeBuffer(du.gdnConv, 0, new Uint32Array([8192, B, 4, 3]));
    this.device.queue.writeBuffer(du.gdnStep, 0, packU32F32([16, 32, B, { f: 1e-6 }]));
    this.device.queue.writeBuffer(du.qsaSplit, 0, new Uint32Array([B * 16, 0, 0, 0]));
    this.device.queue.writeBuffer(du.qNorm, 0, packU32F32([1, 256, { f: 1e-6 }, B * 16]));
    this.device.queue.writeBuffer(du.kNorm, 0, packU32F32([1, 256, { f: 1e-6 }, B * 2]));
    this.device.queue.writeBuffer(du.ropeQ, 0, new Uint32Array([B, 16, 0, 0]));
    this.device.queue.writeBuffer(du.ropeK, 0, new Uint32Array([B, 2, 0, 0]));
    this.device.queue.writeBuffer(du.kvWrite, 0, new Uint32Array([basePos, this.maxKvTokens, 2, B]));
    this.device.queue.writeBuffer(du.qsaAttn, 0, packU32F32([16, 2, Math.min(basePos + 1, this.maxKvTokens), this.maxKvTokens, { f: 1.0 / 16.0 }, B, 0, 0]));
    this.device.queue.writeBuffer(du.ple, 0, packU32F32([{ f: 1e-6 }, { f: 1.0 / Math.sqrt(H) }, B, 0]));

    const posArr = new Uint32Array(3 * B);
    for (let a = 0; a < 3; ++a) {
      for (let t = 0; t < B; ++t) posArr[a * B + t] = basePos + t;
    }
    this.device.queue.writeBuffer(this.scratch.qsaPosIds, 0, posArr);
  }

  _encodeLayer(enc, layer, B = 1, captureSnapshot = false) {
    const { hiddenSize: H, hcCount: HC, moeInter, topK } = this.cfg;
    const sc = this.scratch;
    const hcH = HC * H;
    let pass = null;
    const openPass = () => { if (!pass) pass = enc.beginComputePass(); return pass; };
    const closePass = () => { if (pass) { pass.end(); pass = null; } };
    const run = (pipe, bg, gx, gy = 1, gz = 1) => {
      const p = openPass();
      p.setPipeline(pipe);
      p.setBindGroup(0, bg);
      p.dispatchWorkgroups(gx, gy, gz);
    };
    const runOp = (op, batch = B) => run(op.pipes[batch], op.bg, op.gx);

    // Optional Layer-1 PLE residual add (writes hyperB -> copy back to hyperA)
    if (layer.hasPle && this.pleMode === 'opfs') {
      runOp(layer.pleKeyOp);
      runOp(layer.pleValOp);
      if (captureSnapshot) {
        closePass();
        enc.copyBufferToBuffer(sc.pleConvState, 0, sc.pleConvStateSnap, 0, hcH * 9 * 4);
        enc.copyBufferToBuffer(sc.hyperA, 0, sc.pleVerifyHidIn, 0, B * hcH * 4);
        enc.copyBufferToBuffer(sc.pleKey, 0, sc.pleVerifyKey, 0, B * hcH * 4);
        enc.copyBufferToBuffer(sc.pleVal, 0, sc.pleVerifyVal, 0, B * H * 4);
      }
      run(this.pipelines.get('ple_step'), layer.pleStepBg, HC);
      closePass();
      enc.copyBufferToBuffer(sc.hyperB, 0, sc.hyperA, 0, B * hcH * 4);
    }

    // Parallel Attn Hyper-Connection Mix (reads W_down / W_up ONCE across all B tokens!)
    run(this.pipelines.get('rmsnorm'), layer.attnHc.rmsBg, B * HC);
    runOp(layer.attnHc.downOp);
    runOp(layer.attnHc.injOp);
    run(this.pipelines.get(`hc_up_combine_b${B}`), layer.attnHc.upBg, Math.ceil(H / 4));

    if (!layer.isQsa) {
      runOp(layer.gdn.inQkv);
      runOp(layer.gdn.inZ);
      runOp(layer.gdn.inA);
      runOp(layer.gdn.inB);
      if (captureSnapshot) {
        closePass();
        enc.copyBufferToBuffer(layer.gdn.convState, 0, layer.gdn.convStateSnap, 0, 8192 * 3 * 4);
        enc.copyBufferToBuffer(layer.gdn.recState, 0, layer.gdn.recStateSnap, 0, 32 * 128 * 128 * 4);
        enc.copyBufferToBuffer(sc.gdnQkvRaw, 0, layer.gdn.verifyQkvRaw, 0, B * 8192 * 4);
        enc.copyBufferToBuffer(sc.gdnZ, 0, layer.gdn.verifyZ, 0, B * 4096 * 4);
        enc.copyBufferToBuffer(sc.gdnA, 0, layer.gdn.verifyA, 0, B * 32 * 4);
        enc.copyBufferToBuffer(sc.gdnB, 0, layer.gdn.verifyB, 0, B * 32 * 4);
      }
      run(this.pipelines.get('gdn_conv'), layer.gdn.convBg, Math.ceil(8192 / 64));
      run(this.pipelines.get('gdn_step'), layer.gdn.stepBg, 32);
      runOp(layer.gdn.outProj);
    } else {
      runOp(layer.qsa.qProj);
      runOp(layer.qsa.kProj);
      runOp(layer.qsa.vProj);
      run(this.pipelines.get('qsa_split_q_gate'), layer.qsa.splitBg, Math.ceil((B * 4096) / 64));
      run(this.pipelines.get('rmsnorm'), layer.qsa.qNormBg, B * 16);
      run(this.pipelines.get('rmsnorm'), layer.qsa.kNormBg, B * 2);
      run(this.pipelines.get('mrope_256'), layer.qsa.ropeQBg, Math.ceil((B * 16 * 32) / 64));
      run(this.pipelines.get('mrope_256'), layer.qsa.ropeKBg, Math.ceil((B * 2 * 32) / 64));
      run(this.pipelines.get('qsa_kv_write'), layer.qsa.kvWriteBg, 2, B);
      run(this.pipelines.get('qsa_attn_nvfp4'), layer.qsa.attnBg, 16, B);
      runOp(layer.qsa.oProj);
    }

    // Attn Hyper-Connection Inject (hyperA -> hyperB)
    run(this.pipelines.get('hc_inject'), layer.attnHcInjBg, Math.ceil((B * hcH) / 64));

    // Parallel MLP Hyper-Connection Mix (reads hyperB)
    run(this.pipelines.get('rmsnorm'), layer.mlpHc.rmsBg, B * HC);
    runOp(layer.mlpHc.downOp);
    runOp(layer.mlpHc.injOp);
    run(this.pipelines.get(`hc_up_combine_b${B}`), layer.mlpHc.upBg, Math.ceil(H / 4));

    // MoE Block (zero CPU round-trip!)
    runOp(layer.moe.routerGemv);
    run(this.pipelines.get('moe_router'), layer.moe.routerTopkBg, B);
    run(layer.moe.routedGuPipe, layer.moe.routedGuBg, Math.ceil((2 * moeInter) / 64), topK, B);
    run(this.pipelines.get('swiglu_split'), layer.moe.routedSwigluBg, Math.ceil((B * topK * moeInter) / 64));
    run(layer.moe.routedDnPipe, layer.moe.routedDnBg, Math.ceil(H / 64), topK, B);

    // Gated Shared Expert (W_gate, W_up, W_down read ONCE across all B tokens!)
    runOp(layer.moe.sharedGateOp);
    runOp(layer.moe.sharedUpOp);
    closePass();
    for (let t = 0; t < B; ++t) {
      enc.copyBufferToBuffer(sc.sharedGate, t * moeInter * 4, sc.sharedGateUp, (t * 2) * moeInter * 4, moeInter * 4);
      enc.copyBufferToBuffer(sc.sharedUp, t * moeInter * 4, sc.sharedGateUp, (t * 2 + 1) * moeInter * 4, moeInter * 4);
    }
    run(this.pipelines.get('swiglu_split'), layer.moe.sharedSwigluBg, Math.ceil((B * moeInter) / 64));
    runOp(layer.moe.sharedDownOp);
    runOp(layer.moe.sharedGateLogitOp);
    run(this.pipelines.get('moe_scatter'), layer.moe.scatterBg, Math.ceil((B * H) / 64));

    // MLP Hyper-Connection Inject (hyperB -> hyperA)
    run(this.pipelines.get('hc_inject'), layer.mlpHcInjBg, Math.ceil((B * hcH) / 64));
    closePass();
  }

  // Pooled Mode Phase 1: PLE (L1) + Attn HC + GDN/QSA + Attn Inject + MLP HC + Router + Shared Expert + copy topkIds!
  _encodeLayerPhase1(enc, layer, B = 1, captureSnapshot = false) {
    const { hiddenSize: H, hcCount: HC, moeInter, topK } = this.cfg;
    const sc = this.scratch;
    const hcH = HC * H;
    let pass = null;
    const openPass = () => { if (!pass) pass = enc.beginComputePass(); return pass; };
    const closePass = () => { if (pass) { pass.end(); pass = null; } };
    const run = (pipe, bg, gx, gy = 1, gz = 1) => {
      const p = openPass();
      p.setPipeline(pipe);
      p.setBindGroup(0, bg);
      p.dispatchWorkgroups(gx, gy, gz);
    };
    const runOp = (op, batch = B) => run(op.pipes[batch], op.bg, op.gx);

    if (layer.hasPle && this.pleMode === 'opfs') {
      runOp(layer.pleKeyOp);
      runOp(layer.pleValOp);
      if (captureSnapshot) {
        closePass();
        enc.copyBufferToBuffer(sc.pleConvState, 0, sc.pleConvStateSnap, 0, hcH * 9 * 4);
        enc.copyBufferToBuffer(sc.hyperA, 0, sc.pleVerifyHidIn, 0, B * hcH * 4);
        enc.copyBufferToBuffer(sc.pleKey, 0, sc.pleVerifyKey, 0, B * hcH * 4);
        enc.copyBufferToBuffer(sc.pleVal, 0, sc.pleVerifyVal, 0, B * H * 4);
      }
      run(this.pipelines.get('ple_step'), layer.pleStepBg, HC);
      closePass();
      enc.copyBufferToBuffer(sc.hyperB, 0, sc.hyperA, 0, B * hcH * 4);
    }

    run(this.pipelines.get('rmsnorm'), layer.attnHc.rmsBg, B * HC);
    runOp(layer.attnHc.downOp);
    runOp(layer.attnHc.injOp);
    run(this.pipelines.get(`hc_up_combine_b${B}`), layer.attnHc.upBg, Math.ceil(H / 4));

    if (!layer.isQsa) {
      runOp(layer.gdn.inQkv);
      runOp(layer.gdn.inZ);
      runOp(layer.gdn.inA);
      runOp(layer.gdn.inB);
      if (captureSnapshot) {
        closePass();
        enc.copyBufferToBuffer(layer.gdn.convState, 0, layer.gdn.convStateSnap, 0, 8192 * 3 * 4);
        enc.copyBufferToBuffer(layer.gdn.recState, 0, layer.gdn.recStateSnap, 0, 32 * 128 * 128 * 4);
        enc.copyBufferToBuffer(sc.gdnQkvRaw, 0, layer.gdn.verifyQkvRaw, 0, B * 8192 * 4);
        enc.copyBufferToBuffer(sc.gdnZ, 0, layer.gdn.verifyZ, 0, B * 4096 * 4);
        enc.copyBufferToBuffer(sc.gdnA, 0, layer.gdn.verifyA, 0, B * 32 * 4);
        enc.copyBufferToBuffer(sc.gdnB, 0, layer.gdn.verifyB, 0, B * 32 * 4);
      }
      run(this.pipelines.get('gdn_conv'), layer.gdn.convBg, Math.ceil(8192 / 64));
      run(this.pipelines.get('gdn_step'), layer.gdn.stepBg, 32);
      runOp(layer.gdn.outProj);
    } else {
      runOp(layer.qsa.qProj);
      runOp(layer.qsa.kProj);
      runOp(layer.qsa.vProj);
      run(this.pipelines.get('qsa_split_q_gate'), layer.qsa.splitBg, Math.ceil((B * 4096) / 64));
      run(this.pipelines.get('rmsnorm'), layer.qsa.qNormBg, B * 16);
      run(this.pipelines.get('rmsnorm'), layer.qsa.kNormBg, B * 2);
      run(this.pipelines.get('mrope_256'), layer.qsa.ropeQBg, Math.ceil((B * 16 * 32) / 64));
      run(this.pipelines.get('mrope_256'), layer.qsa.ropeKBg, Math.ceil((B * 2 * 32) / 64));
      run(this.pipelines.get('qsa_kv_write'), layer.qsa.kvWriteBg, 2, B);
      run(this.pipelines.get('qsa_attn_nvfp4'), layer.qsa.attnBg, 16, B);
      runOp(layer.qsa.oProj);
    }

    run(this.pipelines.get('hc_inject'), layer.attnHcInjBg, Math.ceil((B * hcH) / 64));

    run(this.pipelines.get('rmsnorm'), layer.mlpHc.rmsBg, B * HC);
    runOp(layer.mlpHc.downOp);
    runOp(layer.mlpHc.injOp);
    run(this.pipelines.get(`hc_up_combine_b${B}`), layer.mlpHc.upBg, Math.ceil(H / 4));

    // Router + Shared Expert (single fused Phase 1 submit per layer avoids extra D3D12 command list overhead)
    runOp(layer.moe.routerGemv);
    run(this.pipelines.get('moe_router'), layer.moe.routerTopkBg, B);
    runOp(layer.moe.sharedGateOp);
    runOp(layer.moe.sharedUpOp);
    closePass();
    for (let t = 0; t < B; ++t) {
      enc.copyBufferToBuffer(sc.sharedGate, t * moeInter * 4, sc.sharedGateUp, (t * 2) * moeInter * 4, moeInter * 4);
      enc.copyBufferToBuffer(sc.sharedUp, t * moeInter * 4, sc.sharedGateUp, (t * 2 + 1) * moeInter * 4, moeInter * 4);
    }
    run(this.pipelines.get('swiglu_split'), layer.moe.sharedSwigluBg, Math.ceil((B * moeInter) / 64));
    runOp(layer.moe.sharedDownOp);
    runOp(layer.moe.sharedGateLogitOp);
    closePass();

    // Readback tiny topkIds (32..128 bytes) for C++23 TinyLFU+LRU cache resolution
    enc.copyBufferToBuffer(sc.topkIds, 0, sc.topkReadback, 0, B * topK * 4);
    if (this.cpuCoexecEnabled && sc.mixedReadback) {
      enc.copyBufferToBuffer(sc.mixed, 0, sc.mixedReadback, 0, B * H * 4);
    }
  }

  // Pooled Mode Phase 3: Dispatches MoeRoutedGemvPooled ONLY for touched chunks + SwiGLU + Scatter + MLP Inject
  _encodeLayerPhase3(enc, layer, B, touchedChunks) {
    const { hiddenSize: H, hcCount: HC, moeInter, topK } = this.cfg;
    const hcH = HC * H;
    const isQ3 = layer.moe.isQ3;
    const p = enc.beginComputePass();
    const gxGu = Math.ceil((2 * moeInter) / 64);
    const gxDn = Math.ceil(H / 64);

    for (let i = 0; i < touchedChunks.length; ++i) {
      const { chunk, count } = touchedChunks[i];
      p.setPipeline(isQ3 ? chunk.pipeGuQ3 : chunk.pipeGuQ2);
      p.setBindGroup(0, isQ3 ? chunk.bgGuQ3 : chunk.bgGuQ2);
      p.dispatchWorkgroups(gxGu, count, 1);
    }
    p.setPipeline(this.pipelines.get('swiglu_split'));
    p.setBindGroup(0, layer.moe.routedSwigluBg);
    p.dispatchWorkgroups(Math.ceil((B * topK * moeInter) / 64));

    for (let i = 0; i < touchedChunks.length; ++i) {
      const { chunk, count } = touchedChunks[i];
      p.setPipeline(isQ3 ? chunk.pipeDnQ3 : chunk.pipeDnQ2);
      p.setBindGroup(0, isQ3 ? chunk.bgDnQ3 : chunk.bgDnQ2);
      p.dispatchWorkgroups(gxDn, count, 1);
    }
    p.setPipeline(this.pipelines.get('moe_scatter'));
    p.setBindGroup(0, layer.moe.scatterBg);
    p.dispatchWorkgroups(Math.ceil((B * H) / 64));

    p.setPipeline(this.pipelines.get('hc_inject'));
    p.setBindGroup(0, layer.mlpHcInjBg);
    p.dispatchWorkgroups(Math.ceil((B * hcH) / 64));
    p.end();
  }

  // Resolves Layer `l` active experts via C++23 WASM DualQuantExpertCache, issues 1-layer-ahead
  // async prefetch for Layer `l+1`, uploads any misses/bypasses (or runs bypassed cold scans on
  // CPU WASM SIMD128 thread pool when cpuCoexecEnabled!), and prepares compact per-chunk worklists.
  async _resolveAndUploadLayerExperts(layer, topkIds, B, mixedF32 = null) {
    const tResolve0 = performance.now();
    const l = layer.index;
    const isQ3 = layer.moe.isQ3;
    const pool = this.expertPool;
    const { hiddenSize: H, moeInter, topK } = this.cfg;
    const totalTk = B * topK;
    const useCpuBypass = this.cpuCoexecEnabled && mixedF32 && this.cpuCoexecScratch;

    this.mod._thermal_q4_cache_begin_epoch();
    const metaBase = this.pCacheMeta >>> 2;

    // Deduplicate active experts in this layer batch so each unique expert is resolved & uploaded once
    const expLoc = new Map(); // expId -> { chunkId, slotBaseU32, cpuBypass?: boolean }
    const misses = [];        // [{ layerId, expId, chunkId, dstByteOffset, cpuBypass?: boolean }]
    const uniqueExps = [];
    let bypassCursor = 0;

    for (let i = 0; i < totalTk; ++i) {
      const expId = topkIds[i] >>> 0;
      if (expLoc.has(expId)) continue;
      uniqueExps.push(expId);

      const outcome = this.mod._thermal_q4_cache_access(l, expId, isQ3 ? 1 : 0, 1, this.pCacheMeta);
      const chunkId = this.mod.HEAPU32[metaBase + 1];
      const slotInChunk = this.mod.HEAPU32[metaBase + 2];

      if (outcome === 0) {
        // Cache HIT in VRAM pool -> zero I/O!
        const ch = pool.chunks[chunkId];
        expLoc.set(expId, { chunkId, slotBaseU32: slotInChunk * ch.slotU32s, cpuBypass: false });
      } else if (outcome === 1) {
        // Cache MISS admitted into VRAM pool -> fetch & write into assigned slot
        const ch = pool.chunks[chunkId];
        expLoc.set(expId, { chunkId, slotBaseU32: slotInChunk * ch.slotU32s, cpuBypass: false });
        misses.push({
          layerId: l,
          expId,
          chunkId,
          dstByteOffset: slotInChunk * ch.slotBytes,
          cpuBypass: false,
        });
      } else if (useCpuBypass) {
        // TinyLFU-REJECTED cold scan -> execute on CPU WASM SIMD128 worker pool over DDR5!
        // Uploads ONLY 8 KB FP32 output vector to GPU sc.routedDown instead of 1.0–1.32 MiB weights!
        expLoc.set(expId, { chunkId: -1, slotBaseU32: 0, cpuBypass: true });
        misses.push({
          layerId: l,
          expId,
          chunkId: -1,
          dstByteOffset: 0,
          cpuBypass: true,
        });
      } else {
        // TinyLFU-REJECTED cold scan -> stream through transient GPU bypassBuf without evicting hot experts!
        const bCh = pool.chunks[pool.bypassChunkIdx];
        const bSlot = bypassCursor++;
        expLoc.set(expId, { chunkId: pool.bypassChunkIdx, slotBaseU32: bSlot * bCh.slotU32s, cpuBypass: false });
        misses.push({
          layerId: l,
          expId,
          chunkId: pool.bypassChunkIdx,
          dstByteOffset: bSlot * bCh.slotBytes,
          cpuBypass: false,
        });
      }
    }

    // Record active set (maintaining 2-step history for streak2 high-precision prefetch!)
    this.prevLayerExperts[l] = new Set(this.lastLayerExperts[l]);
    this.lastLayerExperts[l] = uniqueExps;

    // Kick off 1-layer-ahead async OPFS/HTTP prefetch for Layer l + 1 BEFORE awaiting current misses!
    if (this.prefetchMode !== 'off' && l + 1 < this.layers.length) {
      const nextPredicted = this.lastLayerExperts[l + 1];
      if (nextPredicted && nextPredicted.length > 0) {
        const nextPrevSet = this.prevLayerExperts[l + 1];
        const nextIsQ3 = this.layers[l + 1].moe.isQ3 ? 1 : 0;
        const toPrefetch = [];
        for (let i = 0; i < nextPredicted.length; ++i) {
          const ne = nextPredicted[i];
          if (this.prefetchMode === 'streak2' && (!nextPrevSet || !nextPrevSet.has(ne))) {
            continue;
          }
          if ((this.mod._thermal_q4_cache_peek(l + 1, ne, nextIsQ3) >>> 0) === 0xFFFFFFFF) {
            if (!this.hostRamCache || !this.hostRamCache.has(l + 1, ne, Boolean(nextIsQ3))) {
              toPrefetch.push([l + 1, ne]);
            }
          }
        }
        if (toPrefetch.length > 0) {
          this.expertClient.prefetch(toPrefetch);
        }
      }
    }

    // Resolve L1 VRAM misses against Tier-2 Host RAM slab cache FIRST (zero-copy, 0 ms I/O, 0 worker IPC!).
    // Stage up to 5.16 MiB/layer via pre-mapped MAP_WRITE | COPY_SRC ring (overflow falls back to writeBuffer).
    const cacheResolveMs = performance.now() - tResolve0;
    let fetchMs = 0;
    let writeBufMs = 0;
    let cpuCoexecMs = 0;
    let l3MissCount = 0;
    let uploadStageEntry = null;
    const gpuCopies = []; // [{ srcOff, dstBuf, dstOff, byteLength }]
    const cpuBypassData = new Map(); // expId -> { guPtr, dnPtr, byteLength }

    if (misses.length > 0) {
      let cpuWeightCursor = 0;
      const l3Misses = [];
      const gpuSrcs = [];

      for (let i = 0; i < misses.length; ++i) {
        const m = misses[i];
        const l2Hit = this.hostRamCache ? this.hostRamCache.get(m.layerId, m.expId, isQ3) : null;
        if (l2Hit) {
          if (m.cpuBypass) {
            const cs = this.cpuCoexecScratch;
            const dstPtr = cs.pWeights + cpuWeightCursor * cs.maxWeightSlot;
            this.mod.HEAPU8.set(l2Hit.slab.subarray(l2Hit.byteOffset, l2Hit.byteOffset + l2Hit.byteLength), dstPtr);
            cpuBypassData.set(m.expId, {
              guPtr: dstPtr,
              dnPtr: dstPtr + l2Hit.guBytes,
              byteLength: l2Hit.byteLength,
            });
            cpuWeightCursor++;
            this.cpuCoexecStats.bytesSavedGpuUpload += l2Hit.byteLength;
          } else {
            gpuSrcs.push({
              dstBuf: pool.chunks[m.chunkId].buf,
              dstOff: m.dstByteOffset,
              slab: l2Hit.slab,
              srcOff: l2Hit.byteOffset,
              byteLength: l2Hit.byteLength,
            });
          }
        } else {
          l3Misses.push(m);
        }
      }

      if (l3Misses.length > 0) {
        l3MissCount = l3Misses.length;
        const tf0 = performance.now();
        const reqItems = l3Misses.map((m) => [m.layerId, m.expId]);
        const fetched = await this.expertClient.fetchExperts(reqItems);
        fetchMs = performance.now() - tf0;
        const srcU8 = new Uint8Array(fetched.buffer);

        for (let i = 0; i < l3Misses.length; ++i) {
          const m = l3Misses[i];
          const meta = fetched.metas[i];
          // Admit into Tier-2 Host RAM cache so future VRAM misses & evictions serve from DDR5 RAM!
          if (this.hostRamCache && this.hostRamCache.enabled) {
            this.hostRamCache.put(
              m.layerId,
              m.expId,
              isQ3,
              srcU8,
              meta.byteOffset,
              meta.byteLength,
              meta.guBytes,
              meta.dnBytes
            );
          }
          if (m.cpuBypass) {
            const cs = this.cpuCoexecScratch;
            const dstPtr = cs.pWeights + cpuWeightCursor * cs.maxWeightSlot;
            this.mod.HEAPU8.set(srcU8.subarray(meta.byteOffset, meta.byteOffset + meta.byteLength), dstPtr);
            cpuBypassData.set(m.expId, {
              guPtr: dstPtr,
              dnPtr: dstPtr + meta.guBytes,
              byteLength: meta.byteLength,
            });
            cpuWeightCursor++;
            this.cpuCoexecStats.bytesSavedGpuUpload += meta.byteLength;
          } else {
            gpuSrcs.push({
              dstBuf: pool.chunks[m.chunkId].buf,
              dstOff: m.dstByteOffset,
              slab: srcU8,
              srcOff: meta.byteOffset,
              byteLength: meta.byteLength,
            });
          }
        }
      }

      if (gpuSrcs.length > 0) {
        const tw0 = performance.now();
        let totalBytes = 0;
        for (let i = 0; i < gpuSrcs.length; ++i) totalBytes += gpuSrcs[i].byteLength;
        const useSmall = totalBytes <= pool.uploadStageSmallBytes;
        const ring = useSmall ? pool.uploadRingSmall : pool.uploadRingMed;
        const stageCap = useSmall ? pool.uploadStageSmallBytes : pool.uploadStageMedBytes;
        const stEntry = useSmall
          ? ring[(pool.uploadCursorSmall++) % ring.length]
          : ring[(pool.uploadCursorMed++) % ring.length];
        if (stEntry.pendingMap) {
          await stEntry.pendingMap;
          stEntry.pendingMap = null;
        }
        if (stEntry.buf.mapState !== 'mapped') {
          await stEntry.buf.mapAsync(GPUMapMode.WRITE);
        }
        const dstU8 = new Uint8Array(stEntry.buf.getMappedRange());
        let cursor = 0;
        const overflow = [];
        for (let i = 0; i < gpuSrcs.length; ++i) {
          const g = gpuSrcs[i];
          if (cursor + g.byteLength <= stageCap) {
            dstU8.set(g.slab.subarray(g.srcOff, g.srcOff + g.byteLength), cursor);
            gpuCopies.push({ srcOff: cursor, dstBuf: g.dstBuf, dstOff: g.dstOff, byteLength: g.byteLength });
            cursor += g.byteLength;
          } else {
            overflow.push(g);
          }
        }
        stEntry.buf.unmap();
        if (gpuCopies.length > 0) {
          uploadStageEntry = stEntry;
        } else {
          stEntry.pendingMap = stEntry.buf.mapAsync(GPUMapMode.WRITE);
        }
        for (let i = 0; i < overflow.length; ++i) {
          const g = overflow[i];
          this.device.queue.writeBuffer(g.dstBuf, g.dstOff, g.slab, g.srcOff, g.byteLength);
        }
        writeBufMs = performance.now() - tw0;
      }
    }

    // Execute any CPU-bypassed cold experts concurrently on WASM SIMD128 thread pool & upload ONLY 8 KB/expert!
    if (cpuBypassData.size > 0) {
      const tCpu0 = performance.now();
      const cs = this.cpuCoexecScratch;
      const quantFmtId = isQ3 ? 3 : 4; // QuantFormat::Q3_K = 3, QuantFormat::Q2_K = 4
      // Copy B * H input activations into WASM linear memory once
      this.mod.HEAPF32.set(mixedF32.subarray(0, B * H), cs.pX >>> 2);

      const jobTkIndices = [];
      let descIdx = cs.pDesc >>> 2;
      for (let tkIdx = 0; tkIdx < totalTk; ++tkIdx) {
        const expId = topkIds[tkIdx] >>> 0;
        const info = cpuBypassData.get(expId);
        if (!info) continue;
        const tokIdx = Math.floor(tkIdx / topK);
        const jobIdx = jobTkIndices.length;
        jobTkIndices.push(tkIdx);
        this.mod.HEAPU32[descIdx++] = info.guPtr >>> 0;
        this.mod.HEAPU32[descIdx++] = info.dnPtr >>> 0;
        this.mod.HEAPU32[descIdx++] = (cs.pX + tokIdx * H * 4) >>> 0;
        this.mod.HEAPU32[descIdx++] = (cs.pY + jobIdx * H * 4) >>> 0;
        this.mod.HEAPU32[descIdx++] = quantFmtId;
        this.mod.HEAPU32[descIdx++] = 16; // swizzle_lanes
        this.mod.HEAPU32[descIdx++] = H;
        this.mod.HEAPU32[descIdx++] = moeInter;
      }

      const numJobs = jobTkIndices.length;
      if (numJobs > 0) {
        this.mod._thermal_q4_simd_experts_batch_c(cs.pDesc, numJobs, 4);
        // Upload ONLY 8 KB (2048 floats) per CPU-executed expert directly into sc.routedDown[tkIdx * H * 4]!
        const yF32Base = cs.pY >>> 2;
        const yCopy = this._cpuCoexecUploadF32 || (this._cpuCoexecUploadF32 = new Float32Array(H));
        for (let j = 0; j < numJobs; ++j) {
          const tkIdx = jobTkIndices[j];
          yCopy.set(this.mod.HEAPF32.subarray(yF32Base + j * H, yF32Base + (j + 1) * H));
          this.device.queue.writeBuffer(this.scratch.routedDown, tkIdx * H * 4, yCopy);
        }
        this.cpuCoexecStats.expertsExecuted += numJobs;
        this.cpuCoexecStats.batchesExecuted += 1;
        cpuCoexecMs = (performance.now() - tCpu0);
        this.cpuCoexecStats.totalMs += cpuCoexecMs;
      }
    }

    // Assemble deduplicated per-chunk GPU worklists [slotBaseU32, count (1..4), tk0, tk1, tk2, tk3]
    // so shared experts across B=1..4 tokens are read ONCE per batch!
    const tWl0 = performance.now();
    const chunks = pool.chunks;
    for (let c = 0; c < chunks.length; ++c) chunks[c].wlLen = 0;
    const expGroupPos = new Map(); // expId -> base index in chunk.wlU32

    for (let tkIdx = 0; tkIdx < totalTk; ++tkIdx) {
      const expId = topkIds[tkIdx] >>> 0;
      const loc = expLoc.get(expId);
      if (loc.cpuBypass) continue;
      const ch = chunks[loc.chunkId];
      let gPos = expGroupPos.get(expId);
      if (gPos !== undefined && ch.wlU32[gPos + 1] < 4) {
        const cnt = ch.wlU32[gPos + 1];
        ch.wlU32[gPos + 2 + cnt] = tkIdx;
        ch.wlU32[gPos + 1] = cnt + 1;
      } else {
        gPos = ch.wlLen;
        ch.wlU32[gPos + 0] = loc.slotBaseU32;
        ch.wlU32[gPos + 1] = 1;
        ch.wlU32[gPos + 2] = tkIdx;
        ch.wlU32[gPos + 3] = 0;
        ch.wlU32[gPos + 4] = 0;
        ch.wlU32[gPos + 5] = 0;
        ch.wlLen = gPos + 6;
        expGroupPos.set(expId, gPos);
      }
    }

    const touchedChunks = [];
    let totalGroups = 0;
    const blkElems = layer.moe.blkElems;
    const downOffU32 = layer.moe.downOffU32;
    for (let c = 0; c < chunks.length; ++c) {
      const chunk = chunks[c];
      if (chunk.wlLen === 0) continue;
      const count = chunk.wlLen / 6;
      totalGroups += count;
      this.device.queue.writeBuffer(chunk.worklistBuf, 0, chunk.wlU32, 0, chunk.wlLen);
      const uGu = chunk.uGuU32;
      uGu[0] = 2 * moeInter; uGu[1] = H; uGu[2] = H / blkElems; uGu[3] = count; uGu[4] = 0; uGu[5] = topK; uGu[6] = 0; uGu[7] = 0;
      this.device.queue.writeBuffer(chunk.uGu, 0, uGu);
      const uDn = chunk.uDnU32;
      uDn[0] = H; uDn[1] = moeInter; uDn[2] = moeInter / blkElems; uDn[3] = count; uDn[4] = downOffU32; uDn[5] = topK; uDn[6] = 0; uDn[7] = 0;
      this.device.queue.writeBuffer(chunk.uDn, 0, uDn);
      touchedChunks.push({ chunk, count });
    }
    const worklistWriteMs = performance.now() - tWl0;

    return {
      touchedChunks,
      uploadStageEntry,
      gpuCopies,
      totalGroups,
      missCount: misses.length,
      l3MissCount,
      cacheResolveMs,
      fetchMs,
      writeBufMs,
      worklistWriteMs,
      cpuCoexecMs,
    };
  }

  // Batched B in 1..4 target forward pass with upfront batched Layer-1 OPFS PLE lookup.
  // Leaves all B pre-final-mixer 4-stream hidden states in sc.hyperA[0 .. B*8192*4].
  async stepBatch(tokenIds, { computeLogits = true, logitsLastOnly = false, captureSnapshot = false, onTrace = null } = {}) {
    const B = tokenIds.length;
    if (B < 1 || B > MAX_BATCH) throw new Error(`stepBatch supports B in 1..${MAX_BATCH}, got ${B}`);
    const t0 = performance.now();
    const { hiddenSize: H, hcCount: HC } = this.cfg;
    const hcH = HC * H;
    const basePos = this.pos;

    // 1. Issue ALL B Layer-1 OPFS PLE lookups upfront in ONE batch BEFORE Layer 0!
    let plePromise = Promise.resolve(null);
    if (this.pleClient) {
      if (B === 1) {
        plePromise = this.pleClient.lookup(this.tokHistory[0], this.tokHistory[1], tokenIds[0]);
      } else {
        const triplets = new Array(B);
        let h0 = this.tokHistory[0];
        let h1 = this.tokHistory[1];
        for (let i = 0; i < B; ++i) {
          const tok = tokenIds[i] >>> 0;
          triplets[i] = [h0, h1, tok];
          h0 = h1;
          h1 = tok;
        }
        plePromise = this.pleClient.lookupBatch(triplets);
      }
    }

    this._updateBatchUniforms(tokenIds, basePos, B);

    let pleRes = null;
    let pleWaitMs = 0;

    if (this.isPooledMode) {
      // Pooled Mode (DISCRETE_VRAM_LRU / LOW_MEM_STREAM):
      // Fuses expert staging DMA copy + Layer l Phase 3 + Layer l+1 Phase 1 into ONE GPU submit per layer!
      const enc0 = this.device.createCommandEncoder();
      {
        const p = enc0.beginComputePass();
        p.setPipeline(this.embedOp.pipe);
        p.setBindGroup(0, this.embedOp.bg);
        p.dispatchWorkgroups(this.embedOp.gx, B, 1);
        p.end();
      }
      this._encodeLayerPhase1(enc0, this.layers[0], B, captureSnapshot);
      this.device.queue.submit([enc0.finish()]);
      if (onTrace) await onTrace(`pos=${basePos} B=${B} pooled submitted embed+L0.P1`);

      const readBytes = B * this.cfg.topK * 4;
      const mixedReadBytes = B * H * 4;
      const prof = this.stepProfile;
      for (let l = 0; l < this.layers.length; ++l) {
        const tMap0 = performance.now();
        let topkIds;
        let mixedF32 = null;
        if (this.cpuCoexecEnabled && this.scratch.mixedReadback) {
          await Promise.all([
            this.scratch.topkReadback.mapAsync(GPUMapMode.READ, 0, readBytes),
            this.scratch.mixedReadback.mapAsync(GPUMapMode.READ, 0, mixedReadBytes),
          ]);
          topkIds = new Uint32Array(this.scratch.topkReadback.getMappedRange(0, readBytes).slice(0));
          mixedF32 = new Float32Array(this.scratch.mixedReadback.getMappedRange(0, mixedReadBytes).slice(0));
          this.scratch.topkReadback.unmap();
          this.scratch.mixedReadback.unmap();
        } else {
          await this.scratch.topkReadback.mapAsync(GPUMapMode.READ, 0, readBytes);
          topkIds = new Uint32Array(this.scratch.topkReadback.getMappedRange(0, readBytes).slice(0));
          this.scratch.topkReadback.unmap();
        }
        prof.mapAsyncMs += (performance.now() - tMap0);

        const rExp = await this._resolveAndUploadLayerExperts(this.layers[l], topkIds, B, mixedF32);
        const { touchedChunks } = rExp;
        prof.cacheResolveMs += rExp.cacheResolveMs;
        prof.fetchMs += rExp.fetchMs;
        prof.writeBufMs += rExp.writeBufMs;
        prof.worklistWriteMs += rExp.worklistWriteMs;
        prof.cpuCoexecMs += rExp.cpuCoexecMs;
        prof.totalChunksTouched += touchedChunks.length;
        prof.totalGroupsDispatched += rExp.totalGroups;
        prof.totalMisses += rExp.missCount;
        prof.totalL3Misses += rExp.l3MissCount;
        if (rExp.missCount === 0) prof.zeroMissLayers += 1;

        // Before encoding Layer 1 Phase 1, await overlapped upfront Layer-1 PLE batch & upload!
        if (l === 0) {
          const tPleWait0 = performance.now();
          pleRes = await plePromise;
          pleWaitMs = performance.now() - tPleWait0;
          prof.pleWaitMs += pleWaitMs;
          if (pleRes && pleRes.mode === 'opfs') {
            const vec = B === 1 ? pleRes.pleVec : pleRes.pleVecBatch;
            this.device.queue.writeBuffer(this.scratch.pleEmb, 0, vec);
          }
          if (onTrace) await onTrace(`pos=${basePos} B=${B} ple=${pleRes?.mode} (${pleWaitMs.toFixed(2)}ms)`);
        }

        const tSub0 = performance.now();
        const encNext = this.device.createCommandEncoder();
        if (rExp.uploadStageEntry && rExp.gpuCopies.length > 0) {
          const stBuf = rExp.uploadStageEntry.buf;
          for (let ci = 0; ci < rExp.gpuCopies.length; ++ci) {
            const cp = rExp.gpuCopies[ci];
            encNext.copyBufferToBuffer(stBuf, cp.srcOff, cp.dstBuf, cp.dstOff, cp.byteLength);
          }
        }
        this._encodeLayerPhase3(encNext, this.layers[l], B, touchedChunks);
        if (l + 1 < this.layers.length) {
          this._encodeLayerPhase1(encNext, this.layers[l + 1], B, captureSnapshot);
        } else if (computeLogits) {
          // Fuse finalHc + lm_head + argmax + readback32 directly into Layer 39's submit!
          this._encodeFinalLogits(encNext, B, logitsLastOnly);
        }
        this.device.queue.submit([encNext.finish()]);
        if (rExp.uploadStageEntry) {
          rExp.uploadStageEntry.pendingMap = rExp.uploadStageEntry.buf.mapAsync(GPUMapMode.WRITE);
        }
        prof.submitMs += (performance.now() - tSub0);
      }
      prof.passes += 1;
      prof.tokens += B;
      prof.totalMs += (performance.now() - t0);
    } else {
      // UMA_RESIDENT Fast Path (100% unchanged zero-CPU-sync routed MoE!)
      // 2. Submit 1: Batched Embed + Layer 0 (overlaps with upfront batched OPFS PLE lookup!)
      const enc0 = this.device.createCommandEncoder();
      {
        const p = enc0.beginComputePass();
        p.setPipeline(this.embedOp.pipe);
        p.setBindGroup(0, this.embedOp.bg);
        p.dispatchWorkgroups(this.embedOp.gx, B, 1);
        p.end();
      }
      this._encodeLayer(enc0, this.layers[0], B, captureSnapshot);
      this.device.queue.submit([enc0.finish()]);
      if (onTrace) await onTrace(`pos=${basePos} B=${B} submitted embed+L0`);

      // 3. Await overlapped upfront PLE batch & upload B * 8 KB in one writeBuffer before Layer 1
      const tPleWait0 = performance.now();
      pleRes = await plePromise;
      pleWaitMs = performance.now() - tPleWait0;
      if (pleRes && pleRes.mode === 'opfs') {
        const vec = B === 1 ? pleRes.pleVec : pleRes.pleVecBatch;
        this.device.queue.writeBuffer(this.scratch.pleEmb, 0, vec);
      }
      if (onTrace) await onTrace(`pos=${basePos} B=${B} ple=${pleRes?.mode} (${pleWaitMs.toFixed(2)}ms)`);

      // 4. Submit Layers 1..(N-1) in paced chunks (D3D12 residency pacing)
      const LAYERS_PER_SUBMIT = this.layersPerSubmit || 8;
      await this.device.queue.onSubmittedWorkDone();
      if (onTrace) await onTrace(`pos=${basePos} B=${B} L0 done`);
      for (let lStart = 1; lStart < this.layers.length; lStart += LAYERS_PER_SUBMIT) {
        const lEnd = Math.min(this.layers.length, lStart + LAYERS_PER_SUBMIT);
        const encChunk = this.device.createCommandEncoder();
        for (let l = lStart; l < lEnd; ++l) {
          this._encodeLayer(encChunk, this.layers[l], B, captureSnapshot);
        }
        this.device.queue.submit([encChunk.finish()]);
        await this.device.queue.onSubmittedWorkDone();
        if (onTrace) await onTrace(`pos=${basePos} B=${B} L${lStart}..${lEnd - 1} done`);
      }
    }

    let nextTokens = null;
    let maxLogits = null;

    if (computeLogits) {
      if (!this.isPooledMode) {
        const encFinal = this.device.createCommandEncoder();
        this._encodeFinalLogits(encFinal, B, logitsLastOnly);
        this.device.queue.submit([encFinal.finish()]);
      }
      if (onTrace) {
        await this.device.queue.onSubmittedWorkDone();
        await onTrace(`pos=${basePos} B=${B} final+lm_head done, awaiting mapAsync`);
      }

      const readCount = (logitsLastOnly && B > 1) ? 1 : B;
      await this.scratch.readback32.mapAsync(GPUMapMode.READ, 0, readCount * 8);
      const mapped = this.scratch.readback32.getMappedRange(0, readCount * 8);
      const dv = new DataView(mapped);
      nextTokens = new Array(readCount);
      maxLogits = new Array(readCount);
      for (let i = 0; i < readCount; ++i) {
        nextTokens[i] = dv.getUint32(i * 8, true);
        maxLogits[i] = dv.getFloat32(i * 8 + 4, true);
      }
      this.scratch.readback32.unmap();
    }

    // Advance state as if all B tokens were committed (caller calls rollbackRecurrentStates if accepted < B-1)
    let h0 = this.tokHistory[0];
    let h1 = this.tokHistory[1];
    for (let i = 0; i < B; ++i) {
      h0 = h1;
      h1 = tokenIds[i] >>> 0;
    }
    this.tokHistory = [h0, h1];
    this.pos = Math.min(basePos + B, this.maxKvTokens - 1);

    return {
      nextTokens,
      maxLogits,
      stepMs: performance.now() - t0,
      pleWorkerMs: pleRes ? pleRes.elapsedMs : 0,
      pleWaitMs,
      pleUniqueReads: pleRes && pleRes.uniqueReads !== undefined ? pleRes.uniqueReads : (pleRes?.mode === 'opfs' ? 16 : 0),
      pleMode: pleRes ? pleRes.mode : 'bypass',
    };
  }

  // Encodes final Hyper-Connection mixer + lm_head + argmax + readback32 copy into an existing CommandEncoder.
  _encodeFinalLogits(encFinal, B, logitsLastOnly) {
    const { hiddenSize: H, hcCount: HC } = this.cfg;
    const hcH = HC * H;
    if (logitsLastOnly && B > 1) {
      encFinal.copyBufferToBuffer(this.scratch.hyperA, (B - 1) * hcH * 4, this.scratch.finalLastHyper, 0, hcH * 4);
      const p = encFinal.beginComputePass();
      p.setPipeline(this.pipelines.get('rmsnorm'));
      p.setBindGroup(0, this.finalHc.rmsLastBg);
      p.dispatchWorkgroups(HC);
      p.setPipeline(this.finalHc.downOp.pipes[1]);
      p.setBindGroup(0, this.finalHc.downOp.bg);
      p.dispatchWorkgroups(this.finalHc.downOp.gx);
      p.setPipeline(this.pipelines.get('hc_up_final_b1'));
      p.setBindGroup(0, this.finalHc.upBg);
      p.dispatchWorkgroups(Math.ceil(H / 4));
      p.setPipeline(this.lmHeadOp.pipes[1]);
      p.setBindGroup(0, this.lmHeadOp.bg);
      p.dispatchWorkgroups(this.lmHeadOp.gx);
      p.setPipeline(this.pipelines.get('argmax'));
      p.setBindGroup(0, this.argmaxBg);
      p.dispatchWorkgroups(1);
      p.end();
      encFinal.copyBufferToBuffer(this.scratch.argmaxOut, 0, this.scratch.readback32, 0, 8);
    } else {
      const p = encFinal.beginComputePass();
      p.setPipeline(this.pipelines.get('rmsnorm'));
      p.setBindGroup(0, this.finalHc.rmsBg);
      p.dispatchWorkgroups(B * HC);
      p.setPipeline(this.finalHc.downOp.pipes[B]);
      p.setBindGroup(0, this.finalHc.downOp.bg);
      p.dispatchWorkgroups(this.finalHc.downOp.gx);
      p.setPipeline(this.pipelines.get(`hc_up_final_b${B}`));
      p.setBindGroup(0, this.finalHc.upBg);
      p.dispatchWorkgroups(Math.ceil(H / 4));
      p.setPipeline(this.lmHeadOp.pipes[B]);
      p.setBindGroup(0, this.lmHeadOp.bg);
      p.dispatchWorkgroups(this.lmHeadOp.gx);
      p.setPipeline(this.pipelines.get('argmax'));
      p.setBindGroup(0, this.argmaxBg);
      p.dispatchWorkgroups(B);
      p.end();
      encFinal.copyBufferToBuffer(this.scratch.argmaxOut, 0, this.scratch.readback32, 0, B * 8);
    }
  }

  // Exact single-token B = 1 decode step (100% compatible with M3-A & M3-B baseline!)
  async stepToken(tokenId, onTrace = null) {
    const res = await this.stepBatch([tokenId], { computeLogits: true, captureSnapshot: false, onTrace });
    return {
      nextToken: res.nextTokens[0],
      maxLogit: res.maxLogits[0],
      stepMs: res.stepMs,
      pleWorkerMs: res.pleWorkerMs,
      pleWaitMs: res.pleWaitMs,
      pleMode: res.pleMode,
    };
  }

  // Exact snapshot-and-replay rollback for all 30 GDN layers + Layer-1 PLE after partial draft rejection!
  // Touches only ~69 MiB of state buffers (0 weight shards) -> ~2-3 ms, bit-exact with B = 1!
  async rollbackRecurrentStates(keepCount) {
    const t0 = performance.now();
    const { hiddenSize: H, hcCount: HC } = this.cfg;
    const hcH = HC * H;
    const du = this.dynamicUniforms;
    const sc = this.scratch;

    this.device.queue.writeBuffer(du.gdnConv, 0, new Uint32Array([8192, keepCount, 4, 3]));
    this.device.queue.writeBuffer(du.gdnStep, 0, packU32F32([16, 32, keepCount, { f: 1e-6 }]));
    this.device.queue.writeBuffer(du.ple, 0, packU32F32([{ f: 1e-6 }, { f: 1.0 / Math.sqrt(H) }, keepCount, 0]));

    const enc = this.device.createCommandEncoder();
    for (const layer of this.layers) {
      if (layer.hasPle && this.pleMode === 'opfs') {
        enc.copyBufferToBuffer(sc.pleConvStateSnap, 0, sc.pleConvState, 0, hcH * 9 * 4);
        const p = enc.beginComputePass();
        p.setPipeline(this.pipelines.get('ple_step'));
        p.setBindGroup(0, layer.pleReplayBg);
        p.dispatchWorkgroups(HC);
        p.end();
      }
      if (layer.gdn) {
        enc.copyBufferToBuffer(layer.gdn.convStateSnap, 0, layer.gdn.convState, 0, 8192 * 3 * 4);
        enc.copyBufferToBuffer(layer.gdn.recStateSnap, 0, layer.gdn.recState, 0, 32 * 128 * 128 * 4);
        const p = enc.beginComputePass();
        p.setPipeline(this.pipelines.get('gdn_conv'));
        p.setBindGroup(0, layer.gdn.replayConvBg);
        p.dispatchWorkgroups(Math.ceil(8192 / 64));
        p.setPipeline(this.pipelines.get('gdn_step'));
        p.setBindGroup(0, layer.gdn.replayStepBg);
        p.dispatchWorkgroups(32);
        p.end();
      }
    }
    this.device.queue.submit([enc.finish()]);
    return performance.now() - t0;
  }

  // Native 1-Layer MTP Forward (exact Qwen4ExpMultiTokenPredictor equations):
  //   Fuses (hyperSrcBuf[t], embed_tokens[tokenIds[t]]) at MTP positions [startPos .. startPos + B - 1],
  //   runs mtp.layers.0 (QSA + MoE + 4-HC), saves last row's 4-stream state into sc.mtpAuxHyper,
  //   and optionally runs mtp.hyper_connection_mixer + shared lm_head + argmax on the last row.
  async mtpForwardBatch(tokenIds, hyperSrcBuf, startPos, { runLmHeadOnLast = true } = {}) {
    if (!this.mtp) throw new Error('MTP weights not loaded');
    const B = tokenIds.length;
    if (B < 1 || B > MAX_BATCH) throw new Error(`mtpForwardBatch supports B in 1..${MAX_BATCH}, got ${B}`);
    const t0 = performance.now();
    const { hiddenSize: H, hcCount: HC } = this.cfg;
    const hcH = HC * H;
    const sc = this.scratch;
    const du = this.dynamicUniforms;
    const mtp = this.mtp;

    this._updateBatchUniforms(tokenIds, startPos, B);
    this.device.queue.writeBuffer(du.mtpEmbRms, 0, packU32F32([1, H, { f: 1e-6 }, B]));
    this.device.queue.writeBuffer(du.mtpHidRms, 0, packU32F32([1, hcH, { f: 1e-6 }, B]));

    const enc = this.device.createCommandEncoder();
    // 1. Copy incoming 4-stream hidden states BEFORE mtp.layers.0 reuses sc.hyperA
    enc.copyBufferToBuffer(hyperSrcBuf, 0, sc.mtpHiddenIn, 0, B * hcH * 4);

    // 2. Embed tokens (1-stream) -> pre_fc_norm_embedding -> fc_embedding; pre_fc_norm_hidden (8192-dim!)
    {
      const p = enc.beginComputePass();
      p.setPipeline(mtp.embedOp.pipe);
      p.setBindGroup(0, mtp.embedOp.bg);
      p.dispatchWorkgroups(mtp.embedOp.gx, B, 1);

      p.setPipeline(this.pipelines.get('rmsnorm'));
      p.setBindGroup(0, mtp.preFcEmbRmsBg);
      p.dispatchWorkgroups(B);

      p.setPipeline(mtp.fcEmbOp.pipes[B]);
      p.setBindGroup(0, mtp.fcEmbOp.bg);
      p.dispatchWorkgroups(mtp.fcEmbOp.gx);

      p.setPipeline(this.pipelines.get('rmsnorm'));
      p.setBindGroup(0, mtp.preFcHidRmsBg);
      p.dispatchWorkgroups(B);
      p.end();
    }

    // 3. Apply shared fc_hidden [2048, 2048] across all 4 HC streams (B=4 GEMM reads fc_hidden ONCE per token!)
    for (let t = 0; t < B; ++t) {
      enc.copyBufferToBuffer(sc.mtpHiddenNorm, t * hcH * 4, sc.mtpStreamIn, 0, hcH * 4);
      const p = enc.beginComputePass();
      p.setPipeline(mtp.fcHidOp.pipes[HC]);
      p.setBindGroup(0, mtp.fcHidOp.bg);
      p.dispatchWorkgroups(mtp.fcHidOp.gx);
      p.end();
      enc.copyBufferToBuffer(sc.mtpStreamOut, 0, sc.mtpHiddenProj, t * hcH * 4, hcH * 4);
    }

    // 4. Broadcast add: hyperA[t, s, d] = mtpHiddenProj[t, s, d] + mtpEmbProj[t, d] * 1.0
    {
      const p = enc.beginComputePass();
      p.setPipeline(this.pipelines.get('hc_inject'));
      p.setBindGroup(0, mtp.fuseAddBg);
      p.dispatchWorkgroups(Math.ceil((B * hcH) / 64));
      p.end();
    }

    // 5. Run mtp.layers.0 (QSA NVFP4 KV + Q4_0 MoE + 4-stream HC) -> writes multi_hidden into sc.hyperA
    this._encodeLayer(enc, mtp.layer, B, false);

    // 6. Save last row's 4-stream output into sc.mtpAuxHyper for next draft step
    enc.copyBufferToBuffer(sc.hyperA, (B - 1) * hcH * 4, sc.mtpAuxHyper, 0, hcH * 4);

    // 7. Optional final mixer + shared lm_head + argmax on last row ONLY (B = 1)
    if (runLmHeadOnLast) {
      const p = enc.beginComputePass();
      p.setPipeline(this.pipelines.get('rmsnorm'));
      p.setBindGroup(0, mtp.finalHc.rmsBg);
      p.dispatchWorkgroups(HC);
      p.setPipeline(mtp.finalHc.downOp.pipes[1]);
      p.setBindGroup(0, mtp.finalHc.downOp.bg);
      p.dispatchWorkgroups(mtp.finalHc.downOp.gx);
      p.setPipeline(this.pipelines.get('hc_up_final_b1'));
      p.setBindGroup(0, mtp.finalHc.upBg);
      p.dispatchWorkgroups(Math.ceil(H / 4));
      p.setPipeline(this.lmHeadOp.pipes[1]);
      p.setBindGroup(0, this.lmHeadOp.bg);
      p.dispatchWorkgroups(this.lmHeadOp.gx);
      p.setPipeline(this.pipelines.get('argmax'));
      p.setBindGroup(0, this.argmaxBg);
      p.dispatchWorkgroups(1);
      p.end();
      enc.copyBufferToBuffer(sc.argmaxOut, 0, sc.readback32, 0, 8);
    }

    this.device.queue.submit([enc.finish()]);

    let nextToken = -1;
    let maxLogit = 0;
    if (runLmHeadOnLast) {
      await sc.readback32.mapAsync(GPUMapMode.READ, 0, 8);
      const mapped = sc.readback32.getMappedRange(0, 8);
      const dv = new DataView(mapped);
      nextToken = dv.getUint32(0, true);
      maxLogit = dv.getFloat32(4, true);
      sc.readback32.unmap();
    }

    return { nextToken, maxLogit, stepMs: performance.now() - t0 };
  }

  // Full End-to-End Native 1-Layer MTP Speculative Generation (greedy bit-exact with K = 0!)
  async generateSpeculative(
    promptIds,
    maxNewTokens,
    { draftK = 3, stopTokens = [248044, 248046], onToken = null, onTrace = null, signal = null, shouldAbort = null } = {}
  ) {
    if (!this.mtp && draftK > 0) throw new Error('MTP weights not loaded for draftK > 0');
    if (draftK < 0 || draftK > 3) throw new Error(`draftK must be in 0..3, got ${draftK}`);
    const isAborted = () => Boolean((signal && signal.aborted) || (shouldAbort && shouldAbort()));
    const stopSet = new Set(stopTokens);
    const hcH = this.cfg.hcCount * this.cfg.hiddenSize;

    await this.resetState();
    if (this.pleClient) await this.pleClient.resetStats();

    // 1. Batched Prefill (target chunks of B <= 4 + synced MTP KV slots 0 .. P-2)
    const tPrefill0 = performance.now();
    const P = promptIds.length;
    let firstNextTok = 0;
    let aborted = false;
    const prefillChunkSize = draftK > 0 ? MAX_BATCH : 1; // Keep K=0 baseline 100% pure B=1!

    if (draftK === 0) {
      let lastRes = null;
      for (let i = 0; i < P; ++i) {
        if (isAborted()) { aborted = true; break; }
        lastRes = await this.stepToken(promptIds[i], i === 0 ? onTrace : null);
      }
      if (!aborted && lastRes) firstNextTok = lastRes.nextToken;
    } else {
      // Carry chunk tail hidden state across chunk boundary so MTP slot S gets (H_S, promptIds[S+1])
      let offset = 0;
      let havePrevTail = false;
      while (offset < P) {
        if (isAborted()) { aborted = true; break; }
        const chunkLen = Math.min(prefillChunkSize, P - offset);
        const chunkIds = promptIds.slice(offset, offset + chunkLen);
        const isLastChunk = (offset + chunkLen === P);
        const res = await this.stepBatch(chunkIds, {
          computeLogits: isLastChunk,
          logitsLastOnly: true,
          captureSnapshot: false,
        });
        if (isLastChunk) firstNextTok = res.nextTokens[0];

        // Copy all chunkLen hidden states out of sc.hyperA BEFORE any mtpForwardBatch overwrites sc.hyperA!
        {
          const encCp = this.device.createCommandEncoder();
          encCp.copyBufferToBuffer(this.scratch.hyperA, 0, this.scratch.mtpPrefillChunkHyper, 0, chunkLen * hcH * 4);
          this.device.queue.submit([encCp.finish()]);
        }
        if (havePrevTail) {
          // Pair previous chunk's last hidden state (in sc.mtpLastTargetHyper) with chunkIds[0] at slot offset-1
          await this.mtpForwardBatch([chunkIds[0]], this.scratch.mtpLastTargetHyper, offset - 1, { runLmHeadOnLast: false });
          this.mtpCommittedPos = offset;
        }
        // Pair intra-chunk slots [offset .. offset + chunkLen - 2] with chunkIds[1 .. chunkLen - 1]
        if (chunkLen > 1) {
          const intraNextIds = chunkIds.slice(1);
          await this.mtpForwardBatch(intraNextIds, this.scratch.mtpPrefillChunkHyper, offset, { runLmHeadOnLast: false });
          this.mtpCommittedPos = offset + chunkLen - 1;
        }
        // Save current chunk's last hidden state into sc.mtpLastTargetHyper for next chunk / first decode settle
        {
          const encCp2 = this.device.createCommandEncoder();
          encCp2.copyBufferToBuffer(this.scratch.mtpPrefillChunkHyper, (chunkLen - 1) * hcH * 4, this.scratch.mtpLastTargetHyper, 0, hcH * 4);
          this.device.queue.submit([encCp2.finish()]);
        }
        havePrevTail = true;
        offset += chunkLen;
      }
    }
    const prefillMs = performance.now() - tPrefill0;

    // 2. Decode Loop (reset per-pass micro-profiler so breakdown measures pure decode passes)
    this.resetStepProfile();
    const tDecode0 = performance.now();
    const genIds = [];
    let verifyPasses = 0;
    let draftedTokens = 0;
    let acceptedDrafts = 0;
    const verifyMsList = [];
    const mtpMsList = [];
    const rollbackMsList = [];
    const pleWaitMsList = [];
    const pleUniqueList = [];

    if (!aborted && draftK === 0) {
      let nextTok = firstNextTok;
      for (let step = 0; step < maxNewTokens; ++step) {
        if (isAborted()) { aborted = true; break; }
        if (stopSet.has(nextTok)) break;
        genIds.push(nextTok);
        if (onToken) onToken(nextTok);
        if (genIds.length >= maxNewTokens || isAborted()) {
          if (isAborted()) aborted = true;
          break;
        }
        const res = await this.stepToken(nextTok);
        verifyPasses++;
        verifyMsList.push(res.stepMs);
        pleWaitMsList.push(res.pleWaitMs);
        nextTok = res.nextToken;
      }
    } else if (!aborted) {
      let tCur = firstNextTok;
      // Pending settled MTP pairs: initially 1 pair (H_{P-1} in sc.mtpLastTargetHyper, tCur) at mtpCommittedPos = P - 1
      let pendingHyperBuf = this.scratch.mtpLastTargetHyper;
      let pendingMtpTokens = [tCur];

      while (genIds.length < maxNewTokens && !stopSet.has(tCur)) {
        if (isAborted()) { aborted = true; break; }
        genIds.push(tCur);
        if (onToken) onToken(tCur);
        if (genIds.length >= maxNewTokens || isAborted()) {
          if (isAborted()) aborted = true;
          break;
        }

        // Limit draftK near maxNewTokens so we don't waste drafts past the cap
        const remAfterCur = maxNewTokens - genIds.length;
        const activeK = Math.min(draftK, remAfterCur);
        if (activeK <= 0) break;

        // Phase A: MTP Settle (pending pairs -> writes committed KV slots & produces draft_0!) + Draft d_1 .. d_{K-1}
        const tMtp0 = performance.now();
        const settleStartPos = this.mtpCommittedPos;
        const r0 = await this.mtpForwardBatch(pendingMtpTokens, pendingHyperBuf, settleStartPos, { runLmHeadOnLast: true });
        this.mtpCommittedPos = settleStartPos + pendingMtpTokens.length;

        const drafts = [r0.nextToken];
        let prevDraft = r0.nextToken;
        for (let i = 1; i < activeK; ++i) {
          if (stopSet.has(prevDraft)) break;
          const ri = await this.mtpForwardBatch([prevDraft], this.scratch.mtpAuxHyper, this.mtpCommittedPos + i - 1, { runLmHeadOnLast: true });
          drafts.push(ri.nextToken);
          prevDraft = ri.nextToken;
        }
        mtpMsList.push(performance.now() - tMtp0);
        const curK = drafts.length;
        draftedTokens += curK;

        // Phase B: Target Batched Verification (B = 1 + curK) with upfront batched Layer-1 OPFS PLE lookup!
        const basePos = this.pos;
        const baseHist = [this.tokHistory[0], this.tokHistory[1]];
        const verifyInput = [tCur, ...drafts];
        const vRes = await this.stepBatch(verifyInput, {
          computeLogits: true,
          logitsLastOnly: false,
          captureSnapshot: true,
        });
        verifyPasses++;
        verifyMsList.push(vRes.stepMs);
        pleWaitMsList.push(vRes.pleWaitMs);
        pleUniqueList.push(vRes.pleUniqueReads);

        // Phase C: Exact Greedy Acceptance Loop
        let accepted = 0;
        while (accepted < curK && vRes.nextTokens[accepted] === drafts[accepted]) {
          accepted++;
        }
        acceptedDrafts += accepted;

        // Emit accepted draft tokens (stopping immediately if any accepted draft is EOS/IM_END!)
        let hitStop = false;
        for (let a = 0; a < accepted; ++a) {
          const dt = drafts[a];
          if (stopSet.has(dt)) {
            hitStop = true;
            break;
          }
          if (genIds.length < maxNewTokens) {
            genIds.push(dt);
            if (onToken) onToken(dt);
          }
        }
        if (hitStop || genIds.length >= maxNewTokens) break;

        const tNext = vRes.nextTokens[accepted]; // Guaranteed exact target token!

        // Phase D: Exact State Commit / Rollback
        const keepCount = accepted + 1; // Committed slots: tCur + drafts[0 .. accepted-1]
        if (accepted < curK) {
          const rbMs = await this.rollbackRecurrentStates(keepCount);
          rollbackMsList.push(rbMs);
        } else {
          rollbackMsList.push(0);
        }
        // Reset exact target pos & tokHistory to match `keepCount` committed tokens
        this.pos = Math.min(basePos + keepCount, this.maxKvTokens - 1);
        let h0 = baseHist[0];
        let h1 = baseHist[1];
        for (let i = 0; i < keepCount; ++i) {
          h0 = h1;
          h1 = verifyInput[i] >>> 0;
        }
        this.tokHistory = [h0, h1];

        // Next settle pairs: (H_{basePos + 0..accepted} already in sc.hyperA, [drafts[0..accepted-1], tNext])
        pendingHyperBuf = this.scratch.hyperA;
        pendingMtpTokens = [...drafts.slice(0, accepted), tNext];
        tCur = tNext;
      }
    }

    const decodeMs = performance.now() - tDecode0;
    const pleStats = this.pleClient ? await this.pleClient.stats() : null;
    const mean = (arr) => (arr.length ? Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(2)) : 0);
    const jsHeapMB = performance.memory?.usedJSHeapSize
      ? Number((performance.memory.usedJSHeapSize / (1024 * 1024)).toFixed(2))
      : 0;

    return {
      aborted,
      draftK,
      promptTokens: P,
      generatedTokens: genIds.length,
      generatedIds: genIds,
      prefillMs: Number(prefillMs.toFixed(1)),
      decodeMs: Number(decodeMs.toFixed(1)),
      tokPerSec: decodeMs > 0 ? Number(((genIds.length * 1000) / decodeMs).toFixed(2)) : 0,
      msPerTok: genIds.length > 0 ? Number((decodeMs / genIds.length).toFixed(2)) : 0,
      verifyPasses,
      draftedTokens,
      acceptedDrafts,
      acceptanceRate: draftedTokens > 0 ? Number(((acceptedDrafts * 100) / draftedTokens).toFixed(1)) : 0,
      meanTokensPerPass: verifyPasses > 0 ? Number((genIds.length / verifyPasses).toFixed(2)) : 0,
      avgVerifyMs: mean(verifyMsList),
      avgMtpMs: mean(mtpMsList),
      avgRollbackMs: mean(rollbackMsList),
      avgPleWaitMs: mean(pleWaitMsList),
      avgPleUniqueReads: mean(pleUniqueList),
      jsHeapMB,
      pleStats,
    };
  }

  // Zeroes all recurrent GDN conv/state buffers, Layer-1 PLE conv state, and resets KV positions for a new prompt
  async resetState() {
    const enc = this.device.createCommandEncoder();
    for (const layer of this.layers) {
      if (layer.gdn) {
        enc.clearBuffer(layer.gdn.convState);
        enc.clearBuffer(layer.gdn.recState);
      }
    }
    if (this.scratch.pleConvState) {
      enc.clearBuffer(this.scratch.pleConvState);
    }
    this.device.queue.submit([enc.finish()]);
    await this.device.queue.onSubmittedWorkDone();
    this.pos = 0;
    this.mtpCommittedPos = 0;
    this.tokHistory = [248044, 248044];
  }

  async getCacheStats() {
    if (!this.isPooledMode) return null;
    const ptr = this.mod._thermal_q4_cache_stats_json();
    const cache = JSON.parse(this.mod.UTF8ToString(ptr));
    const worker = this.expertClient ? await this.expertClient.stats() : null;
    const cpuCoexec = {
      ...this.cpuCoexecStats,
      totalMs: Number(this.cpuCoexecStats.totalMs.toFixed(2)),
      avgMsPerExpert: this.cpuCoexecStats.expertsExecuted > 0
        ? Number((this.cpuCoexecStats.totalMs / this.cpuCoexecStats.expertsExecuted).toFixed(2))
        : 0,
      bytesSavedGpuUploadMiB: Number((this.cpuCoexecStats.bytesSavedGpuUpload / (1024 * 1024)).toFixed(2)),
    };
    const hostRamCache = this.hostRamCache ? this.hostRamCache.stats() : null;
    const stepProfile = this.getStepProfileSummary();
    return { cache, hostRamCache, stepProfile, worker, cpuCoexec };
  }

  async resetCache() {
    if (!this.isPooledMode) return;
    this.mod._thermal_q4_cache_reset();
    this.lastLayerExperts = Array.from({ length: this.cfg.numLayers }, () => []);
    this.prevLayerExperts = Array.from({ length: this.cfg.numLayers }, () => new Set());
    this.cpuCoexecStats.expertsExecuted = 0;
    this.cpuCoexecStats.batchesExecuted = 0;
    this.cpuCoexecStats.totalMs = 0;
    this.cpuCoexecStats.bytesSavedGpuUpload = 0;
    if (this.hostRamCache) this.hostRamCache.clear();
    if (this.expertClient) await this.expertClient.resetStats();
  }

  async destroy() {
    if (this.hostRamCache) {
      this.hostRamCache.clear();
      this.hostRamCache = null;
    }
    this._cpuCoexecUploadF32 = null;
    if (this.cpuCoexecScratch) {
      try { this.mod._free(this.cpuCoexecScratch.pWeights); } catch { /* ignore */ }
      try { this.mod._free(this.cpuCoexecScratch.pX); } catch { /* ignore */ }
      try { this.mod._free(this.cpuCoexecScratch.pY); } catch { /* ignore */ }
      try { this.mod._free(this.cpuCoexecScratch.pDesc); } catch { /* ignore */ }
      this.cpuCoexecScratch = null;
    }
    if (this.pleClient) {
      await this.pleClient.close();
      this.pleClient = null;
    }
    if (this.expertClient) {
      await this.expertClient.close();
      this.expertClient = null;
    }
    if (this.pCacheMeta) {
      this.mod._free(this.pCacheMeta);
      this.pCacheMeta = 0;
    }
    if (this.expertPool) {
      for (const ring of [this.expertPool.uploadRingSmall, this.expertPool.uploadRingMed]) {
        if (!ring) continue;
        for (const st of ring) {
          try { st.buf?.destroy(); } catch { /* ignore */ }
        }
      }
      for (const ch of this.expertPool.chunks) {
        try { ch.buf?.destroy(); } catch { /* ignore */ }
        try { ch.worklistBuf?.destroy(); } catch { /* ignore */ }
        try { ch.uGu?.destroy(); } catch { /* ignore */ }
        try { ch.uDn?.destroy(); } catch { /* ignore */ }
      }
      this.expertPool = null;
    }
    this.skeletonBindings = null;
    for (const buf of this.shardBuffers.values()) {
      try { buf.destroy(); } catch { /* ignore */ }
    }
    this.shardBuffers.clear();
    for (const buf of Object.values(this.scratch)) {
      if (buf && typeof buf.destroy === 'function') {
        try { buf.destroy(); } catch { /* ignore */ }
      }
    }
    for (const buf of Object.values(this.dynamicUniforms)) {
      if (buf && typeof buf.destroy === 'function') {
        try { buf.destroy(); } catch { /* ignore */ }
      }
    }
    for (const buf of this.staticUniforms) {
      try { buf.destroy(); } catch { /* ignore */ }
    }
    this.staticUniforms = [];
    const destroyLayerBufs = (layer) => {
      if (!layer) return;
      if (layer.pleNormsBuf) try { layer.pleNormsBuf.destroy(); } catch { /* ignore */ }
      if (layer.gdn) {
        for (const k of ['convState', 'recState', 'convStateSnap', 'recStateSnap', 'verifyQkvRaw', 'verifyZ', 'verifyA', 'verifyB', 'gdnParamsBuf']) {
          try { layer.gdn[k]?.destroy(); } catch { /* ignore */ }
        }
      }
      if (layer.qsa) {
        for (const k of ['kQ', 'kSc', 'vQ', 'vSc']) {
          try { layer.qsa[k]?.destroy(); } catch { /* ignore */ }
        }
      }
      if (layer.moe) {
        try { layer.moe.guOffBuf?.destroy(); } catch { /* ignore */ }
        try { layer.moe.dnOffBuf?.destroy(); } catch { /* ignore */ }
      }
    };
    for (const layer of this.layers) destroyLayerBufs(layer);
    if (this.mtp) destroyLayerBufs(this.mtp.layer);
    this.layers = [];
    this.mtp = null;
  }
}
