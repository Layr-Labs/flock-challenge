// R2-CS kernel, high-occupancy constant-cache byte-table + 128-bit reduced
// Horner form with b == 1 step and SIMD zero-operand product skip.
//
// Structural cuts over the 29 KiB TG-SRAM U256u form:
// 1. Host copies the already-built 32 KiB 8x256 byte table right after the
//    256-entry nibble table in buffer(4) (`tab8 = nib_tab_dev + 256u`), read
//    through the read-only constant cache: deletes 29,184 B of TG SRAM, 3
//    per-TG barriers, and all per-TG table builds, while cutting fold loads
//    from 9 (7 byte + 2 nibble) to 8 with zero-word skips.
// 2. 128-bit reduced Horner accumulators (`uint4 h1, hi, wa, wb`, 16 regs vs
//    32 regs) with `gf_mul_x` and `threadgroup uint4 red[64]` (1,024 B TG SRAM
//    vs 29,184 B: 28.5x reduction, unlocking 4+ TG/core occupancy).
// 3. `__attribute__((noinline))` on `zc_r2_cs_gf_mul128` reduces live register
//    ranges and I-cache footprint across the inner loop and epilogue.
// 4. `simd_any` zero-operand check skips `zc_r2_cs_gf_mul128` whenever all 32
//    lanes of a SIMD group have a zero multiplicand (common on constant-b rows).

static inline uint4 zc_r2_cs_gf_reduce_u32(uint4 lo, uint4 hi) {
    uint ov = (hi.w >> 31) ^ (hi.w >> 30) ^ (hi.w >> 25);
    uint4 t = hi ^ (hi << 1) ^ (hi << 2) ^ (hi << 7);
    t.yzw ^= (hi.xyz >> 31) ^ (hi.xyz >> 30) ^ (hi.xyz >> 25);
    t.x ^= ov ^ (ov << 1) ^ (ov << 2) ^ (ov << 7);
    return lo ^ t;
}

static inline uint4 zc_r2_cs_gf_mul_x(uint4 h) {
    uint c = h.w >> 31;
    return uint4(
        (h.x << 1) ^ (c * 0x87u),
        (h.y << 1) | (h.x >> 31),
        (h.z << 1) | (h.y >> 31),
        (h.w << 1) | (h.z >> 31)
    );
}

static inline uint4 zc_r2_cs_simd_parity_xor_u4(uint4 v, ushort width) {
    for (ushort o = width >> 1; o >= 2; o >>= 1) {
        v ^= simd_shuffle_xor(v, o);
    }
    return v;
}

__attribute__((noinline))
static uint4 zc_r2_cs_gf_mul128(uint4 a, uint4 b) {
    uint4 p0 = zc_r2_cs_clmul64_u16(a.xy, b.xy);
    uint4 p2 = zc_r2_cs_clmul64_u16(a.zw, b.zw);
    uint4 pm = zc_r2_cs_clmul64_u16(a.xy ^ a.zw, b.xy ^ b.zw) ^ p0 ^ p2;
    return zc_r2_cs_gf_reduce_u32(
        uint4(p0.x, p0.y, p0.z ^ pm.x, p0.w ^ pm.y),
        uint4(p2.x ^ pm.z, p2.y ^ pm.w, p2.z, p2.w)
    );
}

static inline uint4 zc_r2_cs_fold8_const(uint lo, uint hi, constant uint4* tab8, bool zero_ok) {
    uint4 r = uint4(0u);
    if (lo != 0u || !zero_ok) {
        uchar4 a = as_type<uchar4>(lo);
        r ^= tab8[a.x] ^ tab8[256u + a.y] ^ tab8[512u + a.z] ^ tab8[768u + a.w];
    }
    if (hi != 0u || !zero_ok) {
        uchar4 b = as_type<uchar4>(hi);
        r ^= tab8[1024u + b.x] ^ tab8[1280u + b.y] ^ tab8[1536u + b.z] ^ tab8[1792u + b.w];
    }
    return r;
}

kernel void zc_r2_products_horner_cs(
    device const uint4* a_in  [[buffer(0)]],
    device const uint4* b_in  [[buffer(1)]],
    device const uint4* eq_lo [[buffer(2)]],
    device const uint4* eq_hi [[buffer(3)]],
    constant uint4*     nib_tab_dev [[buffer(4)]],
    device uint4*       partials    [[buffer(5)]],
    constant ZcR2Params& p          [[buffer(6)]],
    device uint4*       cs_anchors  [[buffer(7)]],
    device uint4*       cs_deltas   [[buffer(8)]],
    constant ZcR2CsLayout& cl       [[buffer(9)]],
    device atomic_uint* cs_flag     [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid  [[thread_index_in_threadgroup]],
    ushort simd_width [[threads_per_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]],
    ushort simd_lane  [[thread_index_in_simdgroup]])
{
    threadgroup uint4 red[64];
    constant uint4* tab8 = nib_tab_dev + 256u;
    bool zero_ok = all((tab8[0u] | tab8[256u] | tab8[512u] | tab8[768u]
                      | tab8[1024u] | tab8[1280u] | tab8[1536u] | tab8[1792u]) == uint4(0u));
    // Whether the all-ones row folds to exactly ONE (the table is a
    // partition of unity): the premise of the b == 1 step for live pairs.
    bool c_one = all(zc_r2_cs_fold8_const(0xffffffffu, 0xffffffffu, tab8, zero_ok) == uint4(1u, 0u, 0u, 0u));

    uint hi_chunk = tgid >> 2;
    bool skip_store = (hi_chunk < cl.pad1);
    // lid bits -> window bit 0 = bit 5, window bits 1..4 = bits 1..4,
    // window bit 5 = bit 7, class bit 0 = bit 0, class bit 1 = bit 6.
    uint block = lid >> 5;
    uint window = ((tgid & 3u) << 6) | ((block >> 2) << 5) | (lid & 30u) | (block & 1u);
    uint small_class = (((block >> 1) & 1u) << 1) | (lid & 1u);
    bool odd_lane = (small_class & 1u) != 0u;
    uint4 h1 = uint4(0u);
    uint4 hi = uint4(0u);
    uint4 wa = uint4(0u);
    uint4 wb = uint4(0u);
    bool head_bad = false;
    for (uint step = 0u; step < (p.xpt & 0x7fffffffu); step++) {
        uint medium = 15u - step;
        uint x_lo = (window << 6) | (medium << 2) | small_class;
        uint pair_idx = hi_chunk * p.lo_size + x_lo;
        // A padded pair folds to zero (no loads, folds or stores).
        bool pad = (pair_idx & p.mask) >= p.useful;
        uint4 a0 = uint4(0u);
        uint4 a1 = uint4(0u);
        uint4 b0 = uint4(0u);
        uint4 b1 = uint4(0u);
        uint4 ar = uint4(0u);
        uint4 br = uint4(0u);
        uint pib = pair_idx & 127u;
        bool cap_row = (cl.pad0 != 0u) && (pib < 8u || pib == 118u || pib == 119u);
        if (!pad) {
            br = b_in[pair_idx];
            if (!skip_store || !cap_row) {
                ar = a_in[pair_idx];
            }
        }
        // b == 1 step: every pair of the SIMD group is padded or has all-ones
        // b rows folding to ONE.
        if (simd_all(pad || (c_one && ((br.x & br.z) & (br.y & br.w)) == 0xffffffffu))) {
            if (cap_row) {
                if (!skip_store && !pad) {
                    a0 = zc_r2_cs_fold8_const(ar.x, ar.y, tab8, zero_ok);
                    zc_r2_cs_store(pair_idx, ar, br, a0, uint4(1u, 0u, 0u, 0u), cs_anchors, cs_deltas, cl);
                }
                h1 = zc_r2_cs_gf_mul_x(h1);
                hi = zc_r2_cs_gf_mul_x(hi);
                wa = zc_r2_cs_gf_mul_x(wa);
                wb = zc_r2_cs_gf_mul_x(wb);
                continue;
            }
            if (!pad) {
                a0 = zc_r2_cs_fold8_const(ar.x, ar.y, tab8, zero_ok);
                a1 = zc_r2_cs_fold8_const(ar.z, ar.w, tab8, zero_ok);
                if (!skip_store) {
                    zc_r2_cs_store(pair_idx, ar, br, a0, uint4(1u, 0u, 0u, 0u), cs_anchors, cs_deltas, cl);
                }
            }
            uint4 pa0 = simd_shuffle_xor(a0, ushort(1));
            uint4 pa1 = simd_shuffle_xor(a1, ushort(1));
            bool lone = pad != (((pair_idx ^ 1u) & p.mask) >= p.useful);
            uint4 w0 = odd_lane ? a0 : (lone ? a0 ^ pa0 : uint4(0u));
            uint4 w1 = (!odd_lane && lone) ? a1 ^ pa1 : uint4(0u);
            h1 = zc_r2_cs_gf_mul_x(h1) ^ a1;
            hi = zc_r2_cs_gf_mul_x(hi);
            wa = zc_r2_cs_gf_mul_x(wa) ^ w0;
            wb = zc_r2_cs_gf_mul_x(wb) ^ w1;
            continue;
        }
        if (!pad) {
            if (skip_store && cap_row) {
                ar = a_in[pair_idx];
            }
            a0 = zc_r2_cs_fold8_const(ar.x, ar.y, tab8, zero_ok);
            a1 = zc_r2_cs_fold8_const(ar.z, ar.w, tab8, zero_ok);
            b0 = zc_r2_cs_fold8_const(br.x, br.y, tab8, zero_ok);
            b1 = zc_r2_cs_fold8_const(br.z, br.w, tab8, zero_ok);
            if (!skip_store) {
                zc_r2_cs_store(pair_idx, ar, br, a0, b0, cs_anchors, cs_deltas, cl);
            }
            if (cl.hc != 0u && (pair_idx & 127u) < 8u) {
                head_bad = head_bad || ((br.x & br.z) & (br.y & br.w)) != 0xffffffffu;
            }
            if (cl.pad0 != 0u) {
                uint pib = pair_idx & 127u;
                head_bad = head_bad || pib < 8u || pib == 118u || pib == 119u;
            }
        }
        #pragma clang loop unroll(disable)
        for (uint k = 0u; k < 4u; k++) {
            uint4 x = a1;
            uint4 y = b1;
            if (k == 1u) {
                x = a0 ^ a1;
                y = b0 ^ b1;
            } else if (k >= 2u) {
                bool send_a1 = k == 3u && odd_lane;
                uint4 su = send_a1 ? a1 : (k == 3u ? a0 ^ a1 : a0);
                uint4 sv = send_a1 ? b1 : (k == 3u ? b0 ^ b1 : b0);
                uint4 ru = simd_shuffle_xor(su, ushort(1));
                uint4 rv = simd_shuffle_xor(sv, ushort(1));
                if (k == 2u) {
                    x = odd_lane ? a0 : a0 ^ ru;
                    y = odd_lane ? b0 : b0 ^ rv;
                } else {
                    x = odd_lane ? (a0 ^ a1) ^ ru : a1 ^ ru;
                    y = odd_lane ? (b0 ^ b1) ^ rv : b1 ^ rv;
                }
            }
            h1 = zc_r2_cs_gf_mul_x(h1);
            if (simd_any(((x.x | x.y | x.z | x.w) != 0u) && ((y.x | y.y | y.z | y.w) != 0u))) {
                h1 ^= zc_r2_cs_gf_mul128(x, y);
            }
            uint4 th = h1; h1 = hi; hi = wa; wa = wb; wb = th;
        }
    }
    if (head_bad) {
        atomic_store_explicit(cs_flag, 1u, memory_order_relaxed);
    }
    uint4 e = eq_lo[window * 4u + small_class];
    uint4 lam = eq_lo[window * 4u + (small_class | 1u)];
    {
        uint4 r0 = h1;
        uint4 r1 = hi;
        uint4 r2 = wa;
        uint4 r3 = wb;
        #pragma clang loop unroll(disable)
        for (uint k = 0u; k < 4u; k++) {
            uint4 t = zc_r2_cs_simd_parity_xor_u4(zc_r2_cs_gf_mul128(k < 2u ? e : lam, r0), simd_width);
            uint4 tr = r0; r0 = r1; r1 = r2; r2 = r3; r3 = tr;
            if (simd_lane < 2u) {
                red[(uint(simd_group) * 4u + k) * 2u + uint(simd_lane)] = t;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 8u) {
        uint acc = (0x33221010u >> (4u * lid)) & 0xfu;
        uint par = (0x10011100u >> (4u * lid)) & 0xfu;
        uint4 s = uint4(0u);
        for (uint g = 0u; g < 256u / uint(simd_width); g++) {
            s ^= red[(g * 4u + acc) * 2u + par];
        }
        partials[tgid * 8u + lid] = zc_r2_cs_gf_mul128(eq_hi[hi_chunk], s);
    }
}
