// G66_2T_256_peel: 4+6+6+4 L0 NTT pass fusion (Pass A l=4,f=6,s=10 and
// Pass B l=10,f=6,s=4). 256 threads/TG (8 SIMD groups, 128 columns/TG, 2
// threads/column: lo_half sl=0..15 holds rows 0..31, hi_half sl=16..31 holds
// rows 32..63 in uint4 e[32]). 0 B tile SRAM, 100% byte-16 tables, 17,920 B TG
// SRAM (tabB[1024] + twl[96], zero dead pad).
//
// Empirical Metal timestamp ablation (Apple Silicon, k=5 ranked 738 MiB):
//   - 256 thr/TG (128 cols/TG) vs 128 thr/TG (64 cols/TG, 24 KiB pad):
//     halves table builds across the grid (484 vs 968 TGs/blk Pass A ZL; 8 vs
//     16 TGs/blk Pass B), halves stores/thread per build (4 vs 8), doubles
//     active threads/TG, frees 6,656 B SRAM under AGX G16 Dynamic Caching
//     (-31.5%, 58.32 -> 39.96 ms).
//   - gf_mul_byte16_x2_peel: peels wasted i=7 gf_shl16(0) and eliminates
//     dynamic va[i>>1] vector indexing via direct .w/.z/.y/.x shifts
//     (-5.3% extra -> -35.1% total, 58.32 -> 37.83 ms, -20.49 ms!).
//   - j=0: 1 table in tabB[0..511] (2 stores/thr) + simd_shuffle_xor(16).
//   - j=1..4: direct cooperative 256-thread tabB[1024] pair builds (4 stores/thr).
//   - j=5: SIBLING_D0 (mul_d0_s10 on Pass A, mul_d0_s4 on Pass B) keeps 2
//     butterflies/table (full dual-chain ILP) and halves barriers (8 vs 16).
//   - Butterfly loops carry `unroll(disable)` so LLVM keeps code compact
//     (zero I-cache bloat), while the 32-element global load/store loops stay
//     unrolled for full MLP.

#include <metal_stdlib>
using namespace metal;

struct NttParams {
    uint log_d;   // log2 of positions
    uint l;       // first fused layer
    uint f;       // number of fused layers (6)
    uint s;       // log_d - l - f
};

struct NttParamsZt {
    uint log_d;   // log2 of positions
    uint l;       // first fused layer
    uint f;       // number of fused layers (6)
    uint s;       // log_d - l - f
    uint zt;      // dead tail lanes of odd positions (0: none, 7: ranked)
};

static inline uint4 gf_mulx(uint4 v) {
    uint carry = v.w >> 31u;
    uint4 r;
    r.w = (v.w << 1u) | (v.z >> 31u);
    r.z = (v.z << 1u) | (v.y >> 31u);
    r.y = (v.y << 1u) | (v.x >> 31u);
    r.x = (v.x << 1u) ^ (carry * 0x87u);
    return r;
}

static inline uint4 gf_shl4(uint4 a) {
    uint h = a.w >> 28u;
    uint4 r;
    r.w = (a.w << 4u) | (a.z >> 28u);
    r.z = (a.z << 4u) | (a.y >> 28u);
    r.y = (a.y << 4u) | (a.x >> 28u);
    r.x = (a.x << 4u) ^ ((h << 7u) ^ (h << 2u) ^ (h << 1u) ^ h);
    return r;
}

static inline uint4 gf_shl8(uint4 a) {
    uint h = a.w >> 24u;
    uint4 r;
    r.w = (a.w << 8u) | (a.z >> 24u);
    r.z = (a.z << 8u) | (a.y >> 24u);
    r.y = (a.y << 8u) | (a.x >> 24u);
    r.x = (a.x << 8u) ^ ((h << 7u) ^ (h << 2u) ^ (h << 1u) ^ h);
    return r;
}

static inline uint4 gf_shl16(uint4 a) {
    uint h = a.w >> 16u;
    uint4 r;
    r.w = (a.w << 16u) | (a.z >> 16u);
    r.z = (a.z << 16u) | (a.y >> 16u);
    r.y = (a.y << 16u) | (a.x >> 16u);
    r.x = (a.x << 16u) ^ ((h << 7u) ^ (h << 2u) ^ (h << 1u) ^ h);
    return r;
}

// Peeled i=7 + direct .w/.z/.y/.x extraction (zero wasted first gf_shl16, zero dynamic va[i>>1]).
static inline void gf_mul_byte16_x2(uint4 va, uint4 vb,
                                    threadgroup const uint4* tab,
                                    thread uint4& ra, thread uint4& rb)
{
    uint ha = va.w >> 16u, hb = vb.w >> 16u;
    uint4 a = tab[ha & 255u] ^ tab[256u + (ha >> 8u)];
    uint4 b = tab[hb & 255u] ^ tab[256u + (hb >> 8u)];

    a = gf_shl16(a); b = gf_shl16(b);
    a ^= tab[va.w & 255u] ^ tab[256u + ((va.w >> 8u) & 255u)];
    b ^= tab[vb.w & 255u] ^ tab[256u + ((vb.w >> 8u) & 255u)];

    a = gf_shl16(a); b = gf_shl16(b);
    a ^= tab[(va.z >> 16u) & 255u] ^ tab[256u + (va.z >> 24u)];
    b ^= tab[(vb.z >> 16u) & 255u] ^ tab[256u + (vb.z >> 24u)];

    a = gf_shl16(a); b = gf_shl16(b);
    a ^= tab[va.z & 255u] ^ tab[256u + ((va.z >> 8u) & 255u)];
    b ^= tab[vb.z & 255u] ^ tab[256u + ((vb.z >> 8u) & 255u)];

    a = gf_shl16(a); b = gf_shl16(b);
    a ^= tab[(va.y >> 16u) & 255u] ^ tab[256u + (va.y >> 24u)];
    b ^= tab[(vb.y >> 16u) & 255u] ^ tab[256u + (vb.y >> 24u)];

    a = gf_shl16(a); b = gf_shl16(b);
    a ^= tab[va.y & 255u] ^ tab[256u + ((va.y >> 8u) & 255u)];
    b ^= tab[vb.y & 255u] ^ tab[256u + ((vb.y >> 8u) & 255u)];

    a = gf_shl16(a); b = gf_shl16(b);
    a ^= tab[(va.x >> 16u) & 255u] ^ tab[256u + (va.x >> 24u)];
    b ^= tab[(vb.x >> 16u) & 255u] ^ tab[256u + (vb.x >> 24u)];

    a = gf_shl16(a); b = gf_shl16(b);
    a ^= tab[va.x & 255u] ^ tab[256u + ((va.x >> 8u) & 255u)];
    b ^= tab[vb.x & 255u] ^ tab[256u + ((vb.x >> 8u) & 255u)];

    ra = a;
    rb = b;
}

static inline uint4 shuf_xor16(uint4 v) {
    return uint4(
        simd_shuffle_xor(v.x, ushort(16)),
        simd_shuffle_xor(v.y, ushort(16)),
        simd_shuffle_xor(v.z, ushort(16)),
        simd_shuffle_xor(v.w, ushort(16))
    );
}

// 256-thread cooperative build of ONE 512-entry byte16 table (2 lane-linear
// stores/thread). Caller places the publishing barrier.
static inline void gf_build_byte16_one_256(
    threadgroup uint4* tab, uint4 tw, uint lid)
{
    const uint t = lid >> 7u;      // 0: b*tw, 1: b*(tw*x^8)
    const uint u = lid & 127u;     // entry bits 0..6
    const uint4 e0 = t ? gf_shl8(tw) : tw;
    const uint4 f0 = gf_shl4(e0);
    const uint4 e1 = gf_mulx(e0), e2 = gf_mulx(e1), e3 = gf_mulx(e2);
    const uint4 f1 = gf_mulx(f0), f2 = gf_mulx(f1), f3 = gf_mulx(f2);
    uint4 A = uint4(0u);
    if (u & 1u)  { A ^= e0; }
    if (u & 2u)  { A ^= e1; }
    if (u & 4u)  { A ^= e2; }
    if (u & 8u)  { A ^= e3; }
    if (u & 16u) { A ^= f0; }
    if (u & 32u) { A ^= f1; }
    if (u & 64u) { A ^= f2; }
    threadgroup uint4* dst = &tab[(t << 8u) + u];
    dst[0u]   = A;
    dst[128u] = A ^ f3;
}

// 256-thread cooperative build of TWO 512-entry byte16 tables in parallel:
// threads 0..127 build twl[k_lo] into tabB[0..511], threads 128..255 build
// twl[k_hi] into tabB[512..1023] (4 lane-linear stores/thread -> 2x faster).
static inline void gf_build_byte16_pair_256(
    threadgroup uint4* tabB, threadgroup const uint4* twl,
    uint k_lo, uint k_hi, uint lid)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hidx = lid >> 7u;         // 0: tabB[0..511], 1: tabB[512..1023]
    const uint t    = (lid >> 6u) & 1u;  // 0: b*tw, 1: b*(tw*x^8)
    const uint u    = lid & 63u;         // entry bits 0..5
    const uint k    = hidx ? k_hi : k_lo;
    const uint4 e0  = twl[t * 48u + k];
    const uint4 f0  = gf_shl4(e0);
    const uint4 e1  = gf_mulx(e0), e2 = gf_mulx(e1), e3 = gf_mulx(e2);
    const uint4 f1  = gf_mulx(f0), f2 = gf_mulx(f1), f3 = gf_mulx(f2);
    uint4 A = uint4(0u);
    if (u & 1u)  { A ^= e0; }
    if (u & 2u)  { A ^= e1; }
    if (u & 4u)  { A ^= e2; }
    if (u & 8u)  { A ^= e3; }
    if (u & 16u) { A ^= f0; }
    if (u & 32u) { A ^= f1; }
    const uint4 A2 = A ^ f2;
    threadgroup uint4* dst = &tabB[(hidx << 9u) + (t << 8u) + u];
    dst[0u]   = A;
    dst[64u]  = A2;
    dst[128u] = A ^ f3;
    dst[192u] = A2 ^ f3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---------------------------------------------------------------------------
// SIBLING_D0 sparse constant multiplications for j=5: v * evals[s_bot][1]
// mod P(x), P(x) = x^128 + x^7 + x^2 + x + 1, unreduced + single-pass reduce.
// ---------------------------------------------------------------------------

#define ACC_SHL(v, K, a0, a1, a2, a3, a4) \
    a0 ^= (v.x << (K)); \
    a1 ^= (v.y << (K)) | (v.x >> (32u - (K))); \
    a2 ^= (v.z << (K)) | (v.y >> (32u - (K))); \
    a3 ^= (v.w << (K)) | (v.z >> (32u - (K))); \
    a4 ^= (v.w >> (32u - (K)));

static inline uint4 gf_reduce_h2(uint u0, uint u1, uint u2, uint u3, uint h0, uint h1) {
    u0 ^= h0 ^ (h0 << 1u) ^ (h0 << 2u) ^ (h0 << 7u);
    u1 ^= (h0 >> 31u) ^ (h0 >> 30u) ^ (h0 >> 25u)
        ^ h1 ^ (h1 << 1u) ^ (h1 << 2u) ^ (h1 << 7u);
    u2 ^= (h1 >> 31u) ^ (h1 >> 30u) ^ (h1 >> 25u);
    return uint4(u0, u1, u2, u3);
}

// Pass B j=5: s_bot=4 (L=15): 0x10116 -> bits 1,2,4,8,16
static inline uint4 mul_d0_s4(uint4 v) {
    uint u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u, h0 = 0u;
    ACC_SHL(v, 1u,  u0, u1, u2, u3, h0)
    ACC_SHL(v, 2u,  u0, u1, u2, u3, h0)
    ACC_SHL(v, 4u,  u0, u1, u2, u3, h0)
    ACC_SHL(v, 8u,  u0, u1, u2, u3, h0)
    ACC_SHL(v, 16u, u0, u1, u2, u3, h0)
    u0 ^= h0 ^ (h0 << 1u) ^ (h0 << 2u) ^ (h0 << 7u);
    return uint4(u0, u1, u2, u3);
}

// Pass A j=5: s_bot=10 (L=9): 0x1_0100_0001_1000_4194 -> bits 2,4,7,8,14,28,32,56,64
static inline uint4 mul_d0_s10(uint4 v) {
    uint u0 = 0u, u1 = v.x, u2 = v.y ^ v.x, u3 = v.z ^ v.y;
    uint h0 = v.w ^ v.z, h1 = v.w;
    ACC_SHL(v, 2u,  u0, u1, u2, u3, h0)
    ACC_SHL(v, 4u,  u0, u1, u2, u3, h0)
    ACC_SHL(v, 7u,  u0, u1, u2, u3, h0)
    ACC_SHL(v, 8u,  u0, u1, u2, u3, h0)
    ACC_SHL(v, 14u, u0, u1, u2, u3, h0)
    ACC_SHL(v, 28u, u0, u1, u2, u3, h0)
    ACC_SHL(v, 24u, u1, u2, u3, h0, h1)
    return gf_reduce_h2(u0, u1, u2, u3, h0, h1);
}

// ---------------------------------------------------------------------------
// Shared 256-thread 6-layer radix-64 compute body:
//   - j=0: simd_shuffle_xor(16) + 1 byte-16 table (2 stores/thr)
//   - j=1..4: direct cooperative tabB[1024] pair builds (4 stores/thr)
//   - j=5: SIBLING_D0 pair builds (46 twiddles in twl[96], stride 48)
//   - 100% peeled gf_mul_byte16_x2 dual-chain ILP on every layer
// ---------------------------------------------------------------------------

#define G6_NU _Pragma("clang loop unroll(disable)")

#define G6_PREFETCH_TWL(L_BASE) \
    if (lid >= 1u && lid < 47u) { \
        uint jj, cj; \
        if (lid < 31u) { \
            const uint q = lid + 1u; \
            jj = 31u - clz(q); \
            cj = q - (1u << jj); \
        } else { \
            jj = 5u; \
            cj = (lid - 31u) << 1u; \
        } \
        const uint4 tw = twiddles[(1u << ((L_BASE) + jj)) - 1u + (B << jj) + cj]; \
        twl[lid] = tw; \
        twl[48u + lid] = gf_shl8(tw); \
    }

#define G6_COMPUTE_BODY(L_BASE, D0_J5) \
    { \
        const uint4 tw0_ = twiddles[((1u << (L_BASE)) - 1u) + B]; \
        gf_build_byte16_one_256(&tabB[0u], tw0_, lid); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    /* j=0: 1 table in tabB[0..511], simd_shuffle_xor(16) across lo/hi halves */ \
    G6_NU for (uint k = 0u; k < 16u; k += 2u) { \
        uint4 ua = e[k], ub = e[k + 1u], va = e[16u + k], vb = e[17u + k]; \
        const uint4 ya = shuf_xor16(hi_half ? ua : va); \
        const uint4 yb = shuf_xor16(hi_half ? ub : vb); \
        ua = hi_half ? ya : ua; ub = hi_half ? yb : ub; \
        va = hi_half ? va : ya; vb = hi_half ? vb : yb; \
        uint4 pa, pb; \
        gf_mul_byte16_x2(va, vb, &tabB[0u], pa, pb); \
        ua ^= pa; va ^= ua; ub ^= pb; vb ^= ub; \
        const uint4 za = shuf_xor16(hi_half ? ua : va); \
        const uint4 zb = shuf_xor16(hi_half ? ub : vb); \
        e[k]       = hi_half ? za : ua; \
        e[k + 1u]  = hi_half ? zb : ub; \
        e[16u + k] = hi_half ? va : za; \
        e[17u + k] = hi_half ? vb : zb; \
    } \
    /* j=1: 1 direct pair of tables (c_lo=0, c_hi=1) */ \
    gf_build_byte16_pair_256(tabB, twl, 1u, 2u, lid); \
    G6_NU for (uint k = 0u; k < 16u; k += 2u) { \
        uint4 pa, pb; \
        gf_mul_byte16_x2(e[16u + k], e[17u + k], my_tab, pa, pb); \
        e[k]       ^= pa; e[16u + k] ^= e[k]; \
        e[k + 1u]  ^= pb; e[17u + k] ^= e[k + 1u]; \
    } \
    /* j=2: 2 direct pairs of tables (c_lo={0,1}, c_hi={2,3}) */ \
    G6_NU for (uint cl = 0u; cl < 2u; cl++) { \
        gf_build_byte16_pair_256(tabB, twl, 3u + cl, 5u + cl, lid); \
        const uint base = cl << 4u; \
        G6_NU for (uint k = 0u; k < 8u; k += 2u) { \
            uint4 pa, pb; \
            gf_mul_byte16_x2(e[base + 8u + k], e[base + 9u + k], my_tab, pa, pb); \
            e[base + k]      ^= pa; e[base + 8u + k] ^= e[base + k]; \
            e[base + k + 1u] ^= pb; e[base + 9u + k] ^= e[base + k + 1u]; \
        } \
    } \
    /* j=3: 4 direct pairs of tables (c_lo={0..3}, c_hi={4..7}) */ \
    G6_NU for (uint cl = 0u; cl < 4u; cl++) { \
        gf_build_byte16_pair_256(tabB, twl, 7u + cl, 11u + cl, lid); \
        const uint base = cl << 3u; \
        G6_NU for (uint k = 0u; k < 4u; k += 2u) { \
            uint4 pa, pb; \
            gf_mul_byte16_x2(e[base + 4u + k], e[base + 5u + k], my_tab, pa, pb); \
            e[base + k]      ^= pa; e[base + 4u + k] ^= e[base + k]; \
            e[base + k + 1u] ^= pb; e[base + 5u + k] ^= e[base + k + 1u]; \
        } \
    } \
    /* j=4: 8 direct pairs of tables (c_lo={0..7}, c_hi={8..15}) */ \
    G6_NU for (uint cl = 0u; cl < 8u; cl++) { \
        gf_build_byte16_pair_256(tabB, twl, 15u + cl, 23u + cl, lid); \
        const uint base = cl << 2u; \
        uint4 pa, pb; \
        gf_mul_byte16_x2(e[base + 2u], e[base + 3u], my_tab, pa, pb); \
        e[base]      ^= pa; e[base + 2u] ^= e[base]; \
        e[base + 1u] ^= pb; e[base + 3u] ^= e[base + 1u]; \
    } \
    /* j=5: 8 sibling pairs (2 butterflies/table -> full dual-chain ILP!) */ \
    G6_NU for (uint p = 0u; p < 8u; p++) { \
        gf_build_byte16_pair_256(tabB, twl, 31u + p, 39u + p, lid); \
        const uint base = p << 2u; \
        uint4 pa, pb; \
        const uint4 evb = e[base + 3u]; \
        gf_mul_byte16_x2(e[base + 1u], evb, my_tab, pa, pb); \
        pb ^= D0_J5(evb); \
        e[base]      ^= pa; e[base + 1u] ^= e[base]; \
        e[base + 2u] ^= pb; e[base + 3u] ^= e[base + 2u]; \
    }

#define ZL_COL(C, POS, LN) { \
    const uint q_ = (C) / 121u; \
    const uint m_ = (C) - q_ * 121u; \
    const uint o_ = m_ >= 64u ? 1u : 0u; \
    POS = pblk + (q_ << 1u) + o_; \
    LN = m_ - (o_ << 6u); \
}

// ---------------------------------------------------------------------------
// Pass A (l=4, f=6, s=10) — zero-lane compacted (484 TGs/block, 128 cols/TG).
// ---------------------------------------------------------------------------
[[max_total_threads_per_threadgroup(256)]]
kernel void ntt_g6_2t_b16_p1_zl(device uint4* data           [[buffer(0)]],
                                device const uint4* twiddles [[buffer(1)]],
                                constant NttParams& P        [[buffer(2)]],
                                uint tgid [[threadgroup_position_in_grid]],
                                uint lid  [[thread_index_in_threadgroup]])
{
    threadgroup uint4 tabB[1024u];  // 16,384 B
    threadgroup uint4 twl[96u];     //  1,536 B -> 17,920 B exact

    const uint sg = lid >> 5u;
    const uint sl = lid & 31u;
    const bool hi_half = sl >= 16u;
    const uint col_in_tg = (sg << 4u) | (sl & 15u); // 0..127
    threadgroup const uint4* my_tab = hi_half ? &tabB[512u] : &tabB[0u];

    const uint B = tgid / 484u;
    const uint g = tgid - B * 484u;
    const uint pblk = B << 16u;

    G6_PREFETCH_TWL(4u)

    uint4 e[32];
    {
        uint pos, ln;
        ZL_COL((g << 7u) + col_in_tg, pos, ln)
        const uint base_idx = ((pos + (hi_half ? (32u << 10u) : 0u)) << 6u) + ln;
        for (uint i = 0u; i < 32u; i++) {
            e[i] = data[base_idx + (i << 16u)];
        }
    }

    G6_COMPUTE_BODY(4u, mul_d0_s10)

    {
        uint pos, ln;
        ZL_COL((g << 7u) + col_in_tg, pos, ln)
        const uint base_idx = ((pos + (hi_half ? (32u << 10u) : 0u)) << 6u) + ln;
        for (uint i = 0u; i < 32u; i++) {
            data[base_idx + (i << 16u)] = e[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Pass A (l=4, f=6, s=10) — dense fallback (512 TGs/block, 2 r/TG, zt == 0).
// ---------------------------------------------------------------------------
[[max_total_threads_per_threadgroup(256)]]
kernel void ntt_g6_2t_b16_p1_dense(device uint4* data           [[buffer(0)]],
                                   device const uint4* twiddles [[buffer(1)]],
                                   constant NttParams& P        [[buffer(2)]],
                                   uint tgid [[threadgroup_position_in_grid]],
                                   uint lid  [[thread_index_in_threadgroup]])
{
    threadgroup uint4 tabB[1024u];  // 16,384 B
    threadgroup uint4 twl[96u];     //  1,536 B -> 17,920 B exact

    const uint sg = lid >> 5u;      // 0..7 (0..3 -> r0, 4..7 -> r0+1)
    const uint sl = lid & 31u;
    const bool hi_half = sl >= 16u;
    const uint r_off = sg >> 2u;    // 0 or 1
    const uint ln = ((sg & 3u) << 4u) | (sl & 15u);
    threadgroup const uint4* my_tab = hi_half ? &tabB[512u] : &tabB[0u];

    const uint B = tgid >> 9u;
    const uint r = ((tgid & 511u) << 1u) + r_off;
    const uint pos = (B << 16u) + r;

    G6_PREFETCH_TWL(4u)

    uint4 e[32];
    const uint base_idx = ((pos + (hi_half ? (32u << 10u) : 0u)) << 6u) + ln;
    for (uint i = 0u; i < 32u; i++) {
        e[i] = data[base_idx + (i << 16u)];
    }

    G6_COMPUTE_BODY(4u, mul_d0_s10)

    for (uint i = 0u; i < 32u; i++) {
        data[base_idx + (i << 16u)] = e[i];
    }
}

// ---------------------------------------------------------------------------
// Pass B (l=10, f=6, s=4) — dense (8 TGs/block, 2 consecutive r per TG),
// branchless dead-lane load skip on odd r (r_off == 1), unconditional store
// (stores 0 to dead lanes as required by from_z_zero_store_from).
// ---------------------------------------------------------------------------
[[max_total_threads_per_threadgroup(256)]]
kernel void ntt_g6_2t_b16_p2(device uint4* data           [[buffer(0)]],
                             device const uint4* twiddles [[buffer(1)]],
                             constant NttParamsZt& P      [[buffer(2)]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint lid  [[thread_index_in_threadgroup]])
{
    threadgroup uint4 tabB[1024u];  // 16,384 B
    threadgroup uint4 twl[96u];     //  1,536 B -> 17,920 B exact

    const uint sg = lid >> 5u;      // 0..7 (0..3 -> even r, 4..7 -> odd r)
    const uint sl = lid & 31u;
    const bool hi_half = sl >= 16u;
    const uint r_off = sg >> 2u;    // 0 (even r) or 1 (odd r)
    const uint ln = ((sg & 3u) << 4u) | (sl & 15u);
    threadgroup const uint4* my_tab = hi_half ? &tabB[512u] : &tabB[0u];

    const uint B = tgid >> 3u;
    const uint r = ((tgid & 7u) << 1u) + r_off;
    const uint pos = (B << 10u) + r;

    G6_PREFETCH_TWL(10u)

    uint4 e[32];
    const bool dead = (r_off != 0u) && (ln >= 64u - P.zt);
    const uint ld_ln = dead ? (63u - P.zt) : ln;
    const uint row_off = (pos + (hi_half ? (32u << 4u) : 0u)) << 6u;
    const uint base_ld = row_off + ld_ln;
    for (uint i = 0u; i < 32u; i++) {
        e[i] = select(data[base_ld + (i << 10u)], uint4(0u), bool4(dead));
    }

    G6_COMPUTE_BODY(10u, mul_d0_s4)

    const uint base_st = row_off + ln;
    for (uint i = 0u; i < 32u; i++) {
        data[base_st + (i << 10u)] = e[i];
    }
}
