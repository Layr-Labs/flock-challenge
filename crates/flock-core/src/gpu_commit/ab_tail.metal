// Post-Cb3 GPU Ab tail-steal (`witgen_ab_seeded_tile` + `ab_inv_ntt_tile`).
//
// Runs strictly AFTER L0 GPU Commit (`Cb3` + `tail_fill`) and BEFORE `R1`/`R2`
// start, stealing unpublished trailing units (`unit >= r2_published_quads`)
// from `precompute_ab_hetero` on the otherwise-idle GPU.
//
// `ab_inv_ntt_tile` is 16-lane `uint4`-vectorized (4 threads/row, 32 rows in
// parallel at 128 threads/TG, 8 blocks = 224 rows = 7 exact iterations/TG,
// 100% lane utilization, 16,384 B TGSM `T_u4[1024]`, SWAR `GF(2^8)` multiply,
// Horner `x`-shift reduction).

#include <metal_stdlib>
using namespace metal;

struct AbTileParams {
    ulong init;
    uint blk_start;
    uint n_blks;
};

static inline uint ab_seed_mix(ulong z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    return uint(z ^ (z >> 31));
}

static inline uint ab_rotr(uint x, uint n) {
    return (x >> n) | (x << (32u - n));
}

static inline void ab_flush_64b(
    device uint4* dst_u4,
    threadgroup uint4* stg_sg,
    uint local_blk_base,
    uint sl,
    uint u4_off
) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint w_in_4 = sl & 3u;
    uint b_off = sl >> 2u;
    for (uint k = 0u; k < 4u; k++) {
        uint b_in_sg = (k << 3u) + b_off;
        uint lblk = local_blk_base + b_in_sg;
        dst_u4[(lblk << 7u) + u4_off + w_in_4] = stg_sg[b_in_sg * 9u + w_in_4];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void ab_flush_128b(
    device uint4* dst_u4,
    threadgroup uint4* stg_sg,
    uint local_blk_base,
    uint sl,
    uint out_chunk
) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint w_in_8 = sl & 7u;
    uint b_off = sl >> 3u;
    for (uint k = 0u; k < 8u; k++) {
        uint b_in_sg = (k << 2u) + b_off;
        uint lblk = local_blk_base + b_in_sg;
        dst_u4[(lblk << 7u) + (out_chunk << 3u) + w_in_8] = stg_sg[b_in_sg * 9u + w_in_8];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void ab_push64_pair(
    ulong wa,
    ulong wb,
    thread ulong& pa,
    thread ulong& pb,
    thread uint& used,
    thread uint& buf_idx,
    thread uint& out_chunk,
    threadgroup ulong* stg_a_u64,
    threadgroup uint4* stg_a_sg,
    threadgroup ulong* stg_b_u64,
    threadgroup uint4* stg_b_sg,
    device uint4* a_u4,
    device uint4* b_u4,
    uint local_blk_base,
    uint sl
) {
    ulong ea, eb;
    if (used == 0u) {
        ea = wa; pa = 0ul;
        eb = wb; pb = 0ul;
    } else {
        ea = pa | (wa << used); pa = wa >> (64u - used);
        eb = pb | (wb << used); pb = wb >> (64u - used);
    }
    stg_a_u64[sl * 18u + buf_idx] = ea;
    stg_b_u64[sl * 18u + buf_idx] = eb;
    buf_idx++;
    if (buf_idx == 16u) {
        ab_flush_128b(a_u4, stg_a_sg, local_blk_base, sl, out_chunk);
        ab_flush_128b(b_u4, stg_b_sg, local_blk_base, sl, out_chunk);
        buf_idx = 0u;
        out_chunk++;
    }
}

static inline void ab_push_bits_pair(
    ulong va,
    ulong vb,
    uint width,
    thread ulong& pa,
    thread ulong& pb,
    thread uint& used,
    thread uint& buf_idx,
    thread uint& out_chunk,
    threadgroup ulong* stg_a_u64,
    threadgroup uint4* stg_a_sg,
    threadgroup ulong* stg_b_u64,
    threadgroup uint4* stg_b_sg,
    device uint4* a_u4,
    device uint4* b_u4,
    uint local_blk_base,
    uint sl
) {
    uint room = 64u - used;
    if (width < room) {
        pa |= (va << used);
        pb |= (vb << used);
        used += width;
    } else {
        stg_a_u64[sl * 18u + buf_idx] = pa | (va << used);
        stg_b_u64[sl * 18u + buf_idx] = pb | (vb << used);
        buf_idx++;
        if (buf_idx == 16u) {
            ab_flush_128b(a_u4, stg_a_sg, local_blk_base, sl, out_chunk);
            ab_flush_128b(b_u4, stg_b_sg, local_blk_base, sl, out_chunk);
            buf_idx = 0u;
            out_chunk++;
        }
        if (width == room) {
            pa = 0ul;
            pb = 0ul;
            used = 0u;
        } else {
            pa = va >> room;
            pb = vb >> room;
            used = width - room;
        }
    }
}

static inline uint ab_add_parts(uint x, uint y, thread uint& a_part, thread uint& b_part) {
    uint s = x + y;
    a_part = (s ^ y) & 0x7fffffffu;
    b_part = (s ^ x) & 0x7fffffffu;
    return s;
}

static inline void ab_g(
    thread uint& a,
    thread uint& b,
    thread uint& c,
    thread uint& d,
    uint mx,
    uint my,
    thread ulong& pa,
    thread ulong& pb,
    thread uint& used,
    thread uint& buf_idx,
    thread uint& out_chunk,
    threadgroup ulong* stg_a_u64,
    threadgroup uint4* stg_a_sg,
    threadgroup ulong* stg_b_u64,
    threadgroup uint4* stg_b_sg,
    device uint4* a_u4,
    device uint4* b_u4,
    uint local_blk_base,
    uint sl
) {
    uint a0, b0, a1p, b1p, a2p, b2p, a3p, b3p, a4p, b4p, a5p, b5p;
    uint tmp0 = ab_add_parts(a, b, a0, b0);
    uint a1 = ab_add_parts(tmp0, mx, a1p, b1p);
    uint d1 = ab_rotr(d ^ a1, 16u);
    uint c_1 = ab_add_parts(c, d1, a2p, b2p);
    uint b1 = ab_rotr(b ^ c_1, 12u);
    uint tmp1 = ab_add_parts(a1, b1, a3p, b3p);
    uint a2 = ab_add_parts(tmp1, my, a4p, b4p);
    uint d2 = ab_rotr(d1 ^ a2, 8u);
    uint c_2 = ab_add_parts(c_1, d2, a5p, b5p);
    uint b_new = ab_rotr(b1 ^ c_2, 7u);
    uint d_new = d2;

    ulong wa0 = ulong(a0)  | (ulong(a1p) << 31) | (ulong(a2p) << 62);
    ulong wa1 = (ulong(a2p) >> 2) | (ulong(a3p) << 29) | (ulong(a4p) << 60);
    ulong wa2 = (ulong(a4p) >> 4) | (ulong(a5p) << 27) | (ulong(b_new) << 58);
    ulong wa3 = (ulong(b_new) >> 6) | (ulong(d_new) << 26);

    ulong wb0 = ulong(b0)  | (ulong(b1p) << 31) | (ulong(b2p) << 62);
    ulong wb1 = (ulong(b2p) >> 2) | (ulong(b3p) << 29) | (ulong(b4p) << 60);
    ulong wb2 = (ulong(b4p) >> 4) | (ulong(b5p) << 27) | (0xfffffffful << 58);
    ulong wb3 = 0x03fffffffffffffful;

    ab_push64_pair(wa0, wb0, pa, pb, used, buf_idx, out_chunk, stg_a_u64, stg_a_sg, stg_b_u64, stg_b_sg, a_u4, b_u4, local_blk_base, sl);
    ab_push64_pair(wa1, wb1, pa, pb, used, buf_idx, out_chunk, stg_a_u64, stg_a_sg, stg_b_u64, stg_b_sg, a_u4, b_u4, local_blk_base, sl);
    ab_push64_pair(wa2, wb2, pa, pb, used, buf_idx, out_chunk, stg_a_u64, stg_a_sg, stg_b_u64, stg_b_sg, a_u4, b_u4, local_blk_base, sl);
    ab_push_bits_pair(wa3, wb3, 58u, pa, pb, used, buf_idx, out_chunk, stg_a_u64, stg_a_sg, stg_b_u64, stg_b_sg, a_u4, b_u4, local_blk_base, sl);

    a = a2;
    b = b_new;
    c = c_2;
    d = d_new;
}

kernel void witgen_ab_seeded_tile(
    device uint4* a_u4 [[buffer(0)]],
    device uint4* b_u4 [[buffer(1)]],
    constant AbTileParams& P [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]]
) {
    threadgroup uint4 stg_a[2][32 * 9];
    threadgroup uint4 stg_b[2][32 * 9];
    uint sg = lid >> 5u;
    uint sl = lid & 31u;
    threadgroup uint4* stg_a_sg = stg_a[sg];
    threadgroup ulong* stg_a_u64 = (threadgroup ulong*)stg_a_sg;
    threadgroup uint4* stg_b_sg = stg_b[sg];
    threadgroup ulong* stg_b_u64 = (threadgroup ulong*)stg_b_sg;

    uint local_blk = tgid * 64u + lid;
    uint local_blk_base = local_blk - sl;
    uint blk = P.blk_start + local_blk;

    constexpr ulong GOLDEN = 0x9E3779B97F4A7C15ul;
    ulong st = P.init + (25ul * ulong(blk)) * GOLDEN;

    uint cv[8];
    for (uint i = 0u; i < 8u; i++) {
        st += GOLDEN;
        cv[i] = ab_seed_mix(st);
    }
    uint m[16];
    for (uint i = 0u; i < 16u; i++) {
        st += GOLDEN;
        m[i] = ab_seed_mix(st);
    }
    st += GOLDEN;
    uint counter_lo = ab_seed_mix(st);
    const uint counter_hi = 0u;
    const uint block_len = 64u;
    const uint flags = 11u;

    // Words 8..16: m[0..16] shifted left 1 bit with bit 0 = 1 (a = z, b = ~0ul).
    stg_a_u64[sl * 18u + 0u] = 1ul | (ulong(m[0]) << 1) | (ulong(m[1]) << 33);
    stg_a_u64[sl * 18u + 1u] = ulong(m[1] >> 31) | (ulong(m[2]) << 1) | (ulong(m[3]) << 33);
    stg_a_u64[sl * 18u + 2u] = ulong(m[3] >> 31) | (ulong(m[4]) << 1) | (ulong(m[5]) << 33);
    stg_a_u64[sl * 18u + 3u] = ulong(m[5] >> 31) | (ulong(m[6]) << 1) | (ulong(m[7]) << 33);
    stg_a_u64[sl * 18u + 4u] = ulong(m[7] >> 31) | (ulong(m[8]) << 1) | (ulong(m[9]) << 33);
    stg_a_u64[sl * 18u + 5u] = ulong(m[9] >> 31) | (ulong(m[10]) << 1) | (ulong(m[11]) << 33);
    stg_a_u64[sl * 18u + 6u] = ulong(m[11] >> 31) | (ulong(m[12]) << 1) | (ulong(m[13]) << 33);
    stg_a_u64[sl * 18u + 7u] = ulong(m[13] >> 31) | (ulong(m[14]) << 1) | (ulong(m[15]) << 33);
    for (uint i = 0u; i < 8u; i++) stg_b_u64[sl * 18u + i] = ~0ul;
    ab_flush_64b(a_u4, stg_a_sg, local_blk_base, sl, 4u);
    ab_flush_64b(b_u4, stg_b_sg, local_blk_base, sl, 4u);

    // Words 16..18 at start of chunk 1 (a = z, b = ~0ul).
    stg_a_u64[sl * 18u + 0u] = ulong(m[15] >> 31) | (ulong(counter_lo) << 1) | (ulong(counter_hi) << 33);
    stg_a_u64[sl * 18u + 1u] = ulong(counter_hi >> 31) | (ulong(block_len) << 1) | (ulong(flags) << 33);
    stg_b_u64[sl * 18u + 0u] = ~0ul;
    stg_b_u64[sl * 18u + 1u] = ~0ul;

    ulong pa = ulong(flags >> 31u);
    ulong pb = 1ul;
    uint used = 1u;
    uint buf_idx = 2u;
    uint out_chunk = 1u;

    uint v[16];
    for (uint i = 0u; i < 8u; i++) v[i] = cv[i];
    v[8]  = 0x6a09e667u;
    v[9]  = 0xbb67ae85u;
    v[10] = 0x3c6ef372u;
    v[11] = 0xa54ff53au;
    v[12] = counter_lo;
    v[13] = counter_hi;
    v[14] = block_len;
    v[15] = flags;

    for (uint round = 0u; round < 7u; round++) {
        ab_g(v[0], v[4], v[8],  v[12], m[0],  m[1],  pa, pb, used, buf_idx, out_chunk, stg_a_u64, stg_a_sg, stg_b_u64, stg_b_sg, a_u4, b_u4, local_blk_base, sl);
        ab_g(v[1], v[5], v[9],  v[13], m[2],  m[3],  pa, pb, used, buf_idx, out_chunk, stg_a_u64, stg_a_sg, stg_b_u64, stg_b_sg, a_u4, b_u4, local_blk_base, sl);
        ab_g(v[2], v[6], v[10], v[14], m[4],  m[5],  pa, pb, used, buf_idx, out_chunk, stg_a_u64, stg_a_sg, stg_b_u64, stg_b_sg, a_u4, b_u4, local_blk_base, sl);
        ab_g(v[3], v[7], v[11], v[15], m[6],  m[7],  pa, pb, used, buf_idx, out_chunk, stg_a_u64, stg_a_sg, stg_b_u64, stg_b_sg, a_u4, b_u4, local_blk_base, sl);
        ab_g(v[0], v[5], v[10], v[15], m[8],  m[9],  pa, pb, used, buf_idx, out_chunk, stg_a_u64, stg_a_sg, stg_b_u64, stg_b_sg, a_u4, b_u4, local_blk_base, sl);
        ab_g(v[1], v[6], v[11], v[12], m[10], m[11], pa, pb, used, buf_idx, out_chunk, stg_a_u64, stg_a_sg, stg_b_u64, stg_b_sg, a_u4, b_u4, local_blk_base, sl);
        ab_g(v[2], v[7], v[8],  v[13], m[12], m[13], pa, pb, used, buf_idx, out_chunk, stg_a_u64, stg_a_sg, stg_b_u64, stg_b_sg, a_u4, b_u4, local_blk_base, sl);
        ab_g(v[3], v[4], v[9],  v[14], m[14], m[15], pa, pb, used, buf_idx, out_chunk, stg_a_u64, stg_a_sg, stg_b_u64, stg_b_sg, a_u4, b_u4, local_blk_base, sl);

        if (round < 6u) {
            uint t0  = m[2],  t1  = m[6],  t2  = m[3],  t3  = m[10];
            uint t4  = m[7],  t5  = m[0],  t6  = m[4],  t7  = m[13];
            uint t8  = m[1],  t9  = m[11], t10 = m[12], t11 = m[5];
            uint t12 = m[9],  t13 = m[14], t14 = m[15], t15 = m[8];
            m[0] = t0;  m[1] = t1;  m[2] = t2;  m[3] = t3;
            m[4] = t4;  m[5] = t5;  m[6] = t6;  m[7] = t7;
            m[8] = t8;  m[9] = t9;  m[10] = t10; m[11] = t11;
            m[12] = t12; m[13] = t13; m[14] = t14; m[15] = t15;
        }
    }

    // Push out_hi[0..8] (v[w+8] ^ cv[w], 8 x 32 bits = 4 words): completes
    // out_chunk 14 (words 224..239) and leaves final 49 bits of word 240 in pa/pb.
    for (uint w = 0u; w < 8u; w++) {
        ab_push_bits_pair(
            ulong(v[w + 8u] ^ cv[w]),
            0xfffffffful,
            32u,
            pa, pb, used, buf_idx, out_chunk,
            stg_a_u64, stg_a_sg, stg_b_u64, stg_b_sg,
            a_u4, b_u4, local_blk_base, sl
        );
    }

    // Word 240 (first word of out_chunk 15, u4_off = 120): final pending bits.
    stg_a_u64[sl * 18u + 0u] = pa;
    stg_b_u64[sl * 18u + 0u] = pb;
    for (uint j = 1u; j < 8u; j++) {
        stg_a_u64[sl * 18u + j] = 0ul;
        stg_b_u64[sl * 18u + j] = 0ul;
    }
    ab_flush_64b(a_u4, stg_a_sg, local_blk_base, sl, 120u);
    ab_flush_64b(b_u4, stg_b_sg, local_blk_base, sl, 120u);

    // Words 0..8: cv[0..8] + out_lo[0..8] (64B at u4_off = 0, a = z, b = ~0ul).
    for (uint i = 0u; i < 4u; i++) {
        stg_a_u64[sl * 18u + i] = ulong(cv[2u * i]) | (ulong(cv[2u * i + 1u]) << 32);
    }
    for (uint i = 0u; i < 4u; i++) {
        uint o0 = v[2u * i] ^ v[2u * i + 8u];
        uint o1 = v[2u * i + 1u] ^ v[2u * i + 9u];
        stg_a_u64[sl * 18u + 4u + i] = ulong(o0) | (ulong(o1) << 32);
    }
    for (uint i = 0u; i < 8u; i++) stg_b_u64[sl * 18u + i] = ~0ul;
    ab_flush_64b(a_u4, stg_a_sg, local_blk_base, sl, 0u);
    ab_flush_64b(b_u4, stg_b_sg, local_blk_base, sl, 0u);
}

// 16-lane SWAR GF(2^8) multiply by x (AES poly 0x11b).
static inline uint4 gf8_mulx_u4(uint4 a) {
    uint4 hi = (a >> 7u) & 0x01010101u;
    return ((a & 0x7f7f7f7fu) << 1u) ^ (hi * 0x1bu);
}

// 16-lane SWAR GF(2^8) multiply a * b (AES poly 0x11b), bit=0 peeled, bit=7 no trailing mulx.
static inline uint4 gf8_mul_u4(uint4 a, uint4 b) {
    uint4 acc = a & ((b & 0x01010101u) * 0xffu);
    for (uint bit = 1u; bit < 8u; bit++) {
        a = gf8_mulx_u4(a);
        uint4 m = ((b >> bit) & 0x01010101u) * 0xffu;
        acc ^= a & m;
    }
    return acc;
}

// Apply InvNttTableByteSingleGf8 to a 64-bit word for 16 consecutive lanes
// (`q_col` in 0..3): 8 uint4 TGSM loads + 7 uint4 XORs.
static inline uint4 apply_inv_t_u4(ulong w, uint q_col, threadgroup const uint4* T) {
    uint4 v = T[((w)        & 255ul) * 4u + (q_col)];
    v ^=      T[((w >> 8u)  & 255ul) * 4u + (q_col)].zwxy;
    v ^=      T[((w >> 16u) & 255ul) * 4u + (q_col ^ 1u)];
    v ^=      T[((w >> 24u) & 255ul) * 4u + (q_col ^ 1u)].zwxy;
    v ^=      T[((w >> 32u) & 255ul) * 4u + (q_col ^ 2u)];
    v ^=      T[((w >> 40u) & 255ul) * 4u + (q_col ^ 2u)].zwxy;
    v ^=      T[((w >> 48u) & 255ul) * 4u + (q_col ^ 3u)];
    v ^=      T[((w >> 56u) & 255ul) * 4u + (q_col ^ 3u)].zwxy;
    return v;
}

// Apply InvNttTableByteSingleGf8 to `wb` via its complement `nb = ~wb`:
// `T(wb) = 0x01010101 ^ T(nb)`, skipping any zero byte of `nb` (100% SIMD-uniform
// across all 8 blocks of the same `(row, k)` in BLAKE3 static-B layout!).
static inline uint4 apply_inv_t_b_sparse_u4(ulong wb, uint q_col, threadgroup const uint4* T) {
    ulong nb = ~wb;
    uint4 v = uint4(0x01010101u);
    uint b0 = uint(nb & 255ul);        if (b0) v ^= T[b0 * 4u + (q_col)];
    uint b1 = uint((nb >> 8u) & 255ul);  if (b1) v ^= T[b1 * 4u + (q_col)].zwxy;
    uint b2 = uint((nb >> 16u) & 255ul); if (b2) v ^= T[b2 * 4u + (q_col ^ 1u)];
    uint b3 = uint((nb >> 24u) & 255ul); if (b3) v ^= T[b3 * 4u + (q_col ^ 1u)].zwxy;
    uint b4 = uint((nb >> 32u) & 255ul); if (b4) v ^= T[b4 * 4u + (q_col ^ 2u)];
    uint b5 = uint((nb >> 40u) & 255ul); if (b5) v ^= T[b5 * 4u + (q_col ^ 2u)].zwxy;
    uint b6 = uint((nb >> 48u) & 255ul); if (b6) v ^= T[b6 * 4u + (q_col ^ 3u)];
    uint b7 = uint((nb >> 56u) & 255ul); if (b7) v ^= T[b7 * 4u + (q_col ^ 3u)].zwxy;
    return v;
}

// Kernel 2: 16-lane uint4-vectorized, SIMD-uniform-row GF(2^8) inv-NTT + mul
// + Horner reduction. Dispatch: `grid = n_blks / 8`, `tpg = 128` (4 SIMD groups
// x 8 blocks/SIMD x 4 threads/row; each SIMD group processes 7 distinct rows
// across the same 8 blocks so `row`, `k0`, `k1`, `wb == ~0ul`, and `~wb` zero
// bytes are 100% SIMD-uniform!).
kernel void ab_inv_ntt_tile(
    device const ulong* a_u64  [[buffer(0)]],
    device const ulong* b_u64  [[buffer(1)]],
    device uint4* out_ab_u4    [[buffer(2)]],
    device const uint4* inv_t  [[buffer(3)]],
    constant AbTileParams& P   [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]]
) {
    threadgroup uint4 T[1024u]; // 16,384 B = 256 x 4 uint4
    for (uint i = lid; i < 1024u; i += 128u) {
        T[i] = inv_t[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint q_col = lid & 3u;
    const uint bi    = (lid >> 2u) & 7u; // 0..7: 8 blocks in same SIMD group
    const uint sg    = lid >> 5u;        // 0..3: 4 SIMD groups, 7 rows each
    const uint lblk  = tgid * 8u + bi;
    const uint gblk  = P.blk_start + lblk;
    const uint blk_w = lblk * 256u;
    const ulong blk_out = ulong(gblk) << 7u;

    const uint row0 = 2u + sg * 7u;
    for (uint r = 0u; r < 7u; r++) {
        const uint row = row0 + r;
        const uint row_w = blk_w + row * 8u;
        const uint k0 = (row == 2u) ? 2u : 0u;
        const uint k1 = (row == 29u) ? 4u : 8u;

        uint4 acc = uint4(0u);
        for (uint k = k1; k > k0; ) {
            k--;
            acc = gf8_mulx_u4(acc);
            const ulong wb = b_u64[row_w + k];
            if (wb == 0ul) {
                continue;
            }
            const ulong wa = a_u64[row_w + k];
            const uint4 av = apply_inv_t_u4(wa, q_col, T);
            if (wb == ~0ul) {
                acc ^= av;
            } else {
                const uint4 bv = apply_inv_t_b_sparse_u4(wb, q_col, T);
                acc ^= gf8_mul_u4(av, bv);
            }
        }
        if (row == 2u) {
            acc = gf8_mulx_u4(gf8_mulx_u4(acc));
        }
        out_ab_u4[blk_out + (row << 2u) + q_col] = acc;
    }
}

// Kernel 3: GPU root-compacted lincheck stripe emitter for GPU-stolen blocks.
// Eliminates post-steal CPU `AbStripeEmitter::finish` (`fallback_groups -> 0`).
// Dispatch: `grid = n_groups` (`n_blks / 8`), `tpg = 256` (8 SIMD groups x 4 row-slots
// = 32 rows in parallel per group, 8 threads/row for the 8 blocks of the group).
struct AbRootRow {
    uint lo_word;
    uint pad;
    ulong lo_mask;
    ulong hi_mask;
};

struct AbStripeParams {
    uint group_start;
    uint n_rows;
    uint group_u64s;
    uint pad;
};

static inline ulong transpose_8x8_bits(ulong x) {
    ulong t = (x ^ (x >> 7u)) & 0x00AA00AA00AA00AAul;
    x = x ^ t ^ (t << 7u);
    t = (x ^ (x >> 14u)) & 0x0000CCCC0000CCCCul;
    x = x ^ t ^ (t << 14u);
    t = (x ^ (x >> 28u)) & 0x00000000F0F0F0F0ul;
    x = x ^ t ^ (t << 28u);
    return x;
}

kernel void ab_root_stripe_tile(
    device const ulong* a_u64        [[buffer(0)]],
    device const ulong* b_u64        [[buffer(1)]],
    device ulong* stripe_u64         [[buffer(2)]],
    constant AbRootRow* rows         [[buffer(3)]],
    constant AbStripeParams& S       [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid  [[thread_position_in_threadgroup]],
    ushort sl [[thread_index_in_simdgroup]]
) {
    const uint local_g = tgid;
    const uint dst_g = S.group_start + local_g;
    const uint lane = lid & 7u;      // 0..7: block index in group (and output byte-col c)
    const uint r_slot = lid >> 3u;   // 0..31: row slot
    const ushort base_sl = sl & ushort(0xFFF8u);
    const ulong ab_grp_base = (ulong(local_g) * 8ul + ulong(lane)) * 256ul;
    const ulong dst_grp_base = ulong(dst_g) * ulong(S.group_u64s);

    for (uint j = r_slot; j < S.n_rows; j += 32u) {
        const AbRootRow row = rows[j];
        const ulong idx0 = ab_grp_base + ulong(row.lo_word);
        ulong w = (a_u64[idx0] & b_u64[idx0]) & row.lo_mask;
        if (row.hi_mask != 0ul) {
            w |= (a_u64[idx0 + 1ul] & b_u64[idx0 + 1ul]) & row.hi_mask;
        }
        const uint2 w2 = as_type<uint2>(w);
        const uint bshift = (lane & 3u) * 8u;
        const bool hi_half = (lane >= 4u);
        uint col_lo = 0u;
        uint col_hi = 0u;
        for (uint r = 0u; r < 4u; r++) {
            uint2 wr = simd_shuffle(w2, ushort(base_sl + r));
            uint b = ((hi_half ? wr.y : wr.x) >> bshift) & 0xffu;
            col_lo |= (b << (r * 8u));
        }
        for (uint r = 0u; r < 4u; r++) {
            uint2 wr = simd_shuffle(w2, ushort(base_sl + 4u + r));
            uint b = ((hi_half ? wr.y : wr.x) >> bshift) & 0xffu;
            col_hi |= (b << (r * 8u));
        }
        ulong col = ulong(col_lo) | (ulong(col_hi) << 32u);
        stripe_u64[dst_grp_base + ulong(j) * 8ul + ulong(lane)] = transpose_8x8_bits(col);
    }
}
