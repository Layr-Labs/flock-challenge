//! Zerocheck 5+6 GPU prefix arm (see `ENV_NO_ZC_T56_GPU`): geometry of the
//! ranked composed rounds-5+6 pass, the per-launch constants, and the CPU
//! finish of the kernel's raw slot banks. The Metal backend is
//! `imp::t56_metal` (macOS/aarch64 only); under `cfg(test)` the [`emu`]
//! transliteration of its kernel checks the arithmetic and the input layouts
//! against the portable reference.
//!
//! The arm's input is the K pass GPU prefix arm's output buffers, read in
//! place: the packed a layout (244 entries per 256 logical inputs) and the
//! b-one-packed b layout (56 entries per 64 logical inputs). Chunk `c` of the
//! 5+6 pass reads entries `c * IN_A..` of a and `c * IN_B..` of b.

#![cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]

use crate::field::{F128, F256Unreduced};

/// Chunks (`hi_size`) of the ranked 5+6 pass.
pub(crate) const HI: usize = 512;
/// `lo_size` of the ranked 5+6 pass.
pub(crate) const LO: usize = 4096;
/// Folded outputs per chunk and array (`2 * lo_size`).
pub(crate) const OUT: usize = 2 * LO;
/// Packed a input entries per chunk: `4 * OUT` logical inputs, 244 per 256.
pub(crate) const IN_A: usize = 4 * OUT / 256 * 244;
/// b-one-packed b input entries per chunk: 56 per 64 logical inputs.
pub(crate) const IN_B: usize = 4 * OUT / 64 * 56;
/// Message slots per chunk.
pub(crate) const SLOTS: usize = 26;
/// Groups of eight outputs per chunk; group `y` is weighted by
/// `eq_lo[4 * y + 3]`.
pub(crate) const GROUPS: usize = OUT / 8;
/// F128 entries of the per-launch constants: the `rho_a` and `rho_b`
/// nibble tables (512 each), then `eq_odd` ([`GROUPS`]).
pub(crate) const CONSTS: usize = 1024 + GROUPS;
/// F128 entries of the word-32 constant-cache table layout: four 256-entry
/// byte tables for `rho_a` (`0..1024`), four for `rho_b` (`1024..2048`),
/// then `eq_odd` (`2048..2048 + GROUPS`).
pub(crate) const CONSTS_B32: usize = 2048 + GROUPS;
/// Raw slot-bank entries per chunk (four threadgroups of 32), each an
/// unreduced 256-bit sum `[r0, r1, r2, r3]`.
pub(crate) const BANKS: usize = 128;

/// Message slot of bank entry `e % 32 = 8 * round + lane` (rounds a, b,
/// c, d of the kernel).
pub(crate) const SLOT: [u8; 32] = [
    25, 0, 8, 1, 16, 2, 9, 3, //
    10, 4, 5, 12, 11, 6, 7, 13, //
    17, 20, 18, 21, 19, 23, 24, 22, //
    14, 14, 14, 14, 15, 15, 15, 15,
];

/// Per-launch constants: the `rho_a` then the `rho_b` nibble table
/// (bank `k` for byte `k` of the 16: `[32 k + n] = rho * (n << 8k)` and
/// `[32 k + 16 + n] = rho * ((n << 4) << 8k)`, the layout the kernel's
/// `mul_rho16` reads), then `eq_odd[y] = eq_lo[4 y + 3]`. Each entry is the
/// XOR of the `rho * x^p` of its set bits `p`, and `rho * x^p` is `rho`
/// times `x` applied `p` times, so every entry is the exact product.
pub(crate) fn consts_into(out: &mut [F128], rho_a: F128, rho_b: F128, eq_lo: &[F128]) {
    assert_eq!(out.len(), CONSTS);
    assert_eq!(eq_lo.len(), LO);
    let mut i = 0;
    for rho in [rho_a, rho_b] {
        let mut pw = [F128::ZERO; 128];
        pw[0] = rho;
        for p in 1..128 {
            pw[p] = crate::field::mul_by_x(pw[p - 1]);
        }
        for bank in 0..16 {
            for half in 0..2 {
                for n in 0..16usize {
                    let mut v = F128::ZERO;
                    for b in 0..4 {
                        if (n >> b) & 1 == 1 {
                            v += pw[8 * bank + 4 * half + b];
                        }
                    }
                    out[i] = v;
                    i += 1;
                }
            }
        }
    }
    for y in 0..GROUPS {
        out[1024 + y] = eq_lo[4 * y + 3];
    }
}

/// Fill four 256-entry byte tables (`4 * 256 = 1024` F128s) for `rho`
/// (`out[256 * bp + v] = rho * (v << (8 * bp))`) using O(1) XOR recurrence.
pub(crate) fn byte32_into(out: &mut [F128], rho: F128) {
    debug_assert_eq!(out.len(), 1024);
    let mut cur = rho;
    for bp in 0..4 {
        let tab = &mut out[bp * 256..(bp + 1) * 256];
        tab[0] = F128::ZERO;
        for bit in 0..8 {
            let stride = 1usize << bit;
            let val = cur;
            for j in 0..stride {
                tab[stride + j] = tab[j] + val;
            }
            cur = crate::field::mul_by_x(cur);
        }
    }
}

/// Per-launch constants in the word-32 constant-cache layout: `rho_a`
/// (`0..1024`), `rho_b` (`1024..2048`), then `eq_odd[y] = eq_lo[4 y + 3]`
/// (`2048..2048 + GROUPS`).
pub(crate) fn consts_b32_into(out: &mut [F128], rho_a: F128, rho_b: F128, eq_lo: &[F128]) {
    assert_eq!(out.len(), CONSTS_B32);
    assert_eq!(eq_lo.len(), LO);
    byte32_into(&mut out[..1024], rho_a);
    byte32_into(&mut out[1024..2048], rho_b);
    for y in 0..GROUPS {
        out[2048 + y] = eq_lo[4 * y + 3];
    }
}

const FIRST_LANE: [usize; SLOTS] = {
    let mut first = [0; SLOTS];
    let mut lane = SLOT.len();
    while lane != 0 {
        lane -= 1;
        first[SLOT[lane] as usize] = lane;
    }
    first
};

/// Reduce the joined raw limbs before returning a GPU message slot.
#[inline]
fn reduce_slot_bank(sum: F256Unreduced) -> F128 {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        // x^128 = 0x87. Fold the highest limb into the middle two,
        // then fold the updated third limb into the two result limbs.
        // SAFETY: PMULL is enabled by cfg. All operands are register values.
        unsafe {
            let lo = vcombine_u64(vcreate_u64(sum.r0), vcreate_u64(sum.r1));
            let hi = vcombine_u64(vcreate_u64(sum.r2), vcreate_u64(sum.r3));
            let modulus = vreinterpretq_p64_u64(vdupq_n_u64(0x87));
            let top = vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(hi), modulus));
            let middle = veorq_u64(vextq_u64::<1>(lo, hi), top);
            let fold = vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(middle), modulus));
            let result = veorq_u64(vzip1q_u64(lo, middle), fold);
            F128::new(vgetq_lane_u64::<0>(result), vgetq_lane_u64::<1>(result))
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little")))]
    sum.reduce()
}

pub(crate) fn finish_bank_groups<const GROUPS: usize>(banks: &[[u64; 4]]) -> [F128; SLOTS] {
    let (groups, tail) = banks.as_chunks::<32>();
    assert!(tail.is_empty());
    let groups: &[_; GROUPS] = groups.try_into().expect("wrong slot bank count");
    let lane_sum = |lane: usize| {
        let read = |[r0, r1, r2, r3]: [u64; 4]| F256Unreduced { r0, r1, r2, r3 };
        let first = read(groups[0][lane]);
        if GROUPS == 4 {
            (first ^ read(groups[1][lane])) ^ (read(groups[2][lane]) ^ read(groups[3][lane]))
        } else {
            const { assert!(GROUPS == 1 || GROUPS == 4) };
            first
        }
    };
    core::array::from_fn(|slot| {
        let lane = FIRST_LANE[slot];
        let first = lane_sum(lane);
        let sum = if lane < 24 {
            first
        } else {
            (first ^ lane_sum(lane + 1)) ^ (lane_sum(lane + 2) ^ lane_sum(lane + 3))
        };
        reduce_slot_bank(sum)
    })
}

pub(crate) fn finish_banks(banks: &[[u64; 4]]) -> [F128; SLOTS] {
    finish_bank_groups::<4>(banks)
}

#[cfg(test)]
pub(crate) mod emu {
    //! Line-by-line transliteration of `zc_t56_fold` (one threadgroup's
    //! eight simdgroups run lane by lane).
    use super::*;
    use crate::field::F256Unreduced as U256k;

    const Z4: F128 = F128::ZERO;

    fn x4(a: F128, b: F128) -> F128 {
        F128 { lo: a.lo ^ b.lo, hi: a.hi ^ b.hi }
    }

    pub(crate) fn clmul32(a: u32, b: u32) -> u64 {
        const M: [u64; 4] = [0x1111111111111111, 0x2222222222222222, 0x4444444444444444, 0x8888888888888888];
        let am = [a & 0x11111111, a & 0x22222222, a & 0x44444444, a & 0x88888888].map(u64::from);
        let bm = [b & 0x11111111, b & 0x22222222, b & 0x44444444, b & 0x88888888].map(u64::from);
        let m = |x: u64, y: u64| x.wrapping_mul(y);
        let r0 = (m(am[0], bm[0]) ^ m(am[1], bm[3]) ^ m(am[2], bm[2]) ^ m(am[3], bm[1])) & M[0];
        let r1 = (m(am[0], bm[1]) ^ m(am[1], bm[0]) ^ m(am[2], bm[3]) ^ m(am[3], bm[2])) & M[1];
        let r2 = (m(am[0], bm[2]) ^ m(am[1], bm[1]) ^ m(am[2], bm[0]) ^ m(am[3], bm[3])) & M[2];
        let r3 = (m(am[0], bm[3]) ^ m(am[1], bm[2]) ^ m(am[2], bm[1]) ^ m(am[3], bm[0])) & M[3];
        r0 | r1 | r2 | r3
    }

    fn clmul64(a: u64, b: u64) -> (u64, u64) {
        let (al, ah) = (a as u32, (a >> 32) as u32);
        let (bl, bh) = (b as u32, (b >> 32) as u32);
        let p_lo = clmul32(al, bl);
        let p_hi = clmul32(ah, bh);
        let p_mid = clmul32(al ^ ah, bl ^ bh) ^ p_lo ^ p_hi;
        (p_lo ^ (p_mid << 32), p_hi ^ (p_mid >> 32))
    }

    fn clmul128(a: F128, b: F128) -> U256k {
        let p0 = clmul64(a.lo, b.lo);
        let p2 = clmul64(a.hi, b.hi);
        let mut pm = clmul64(a.lo ^ a.hi, b.lo ^ b.hi);
        pm.0 ^= p0.0 ^ p2.0;
        pm.1 ^= p0.1 ^ p2.1;
        U256k { r0: p0.0, r1: p0.1 ^ pm.0, r2: p2.0 ^ pm.1, r3: p2.1 }
    }

    fn gf_reduce(p: U256k) -> F128 {
        let (h0, h1) = (p.r2, p.r3);
        let mut t0 = h0 ^ (h0 << 1) ^ (h0 << 2) ^ (h0 << 7);
        let t1 = h1 ^ (h1 << 1) ^ (h1 << 2) ^ (h1 << 7) ^ (h0 >> 63) ^ (h0 >> 62) ^ (h0 >> 57);
        let ov = (h1 >> 63) ^ (h1 >> 62) ^ (h1 >> 57);
        t0 ^= ov ^ (ov << 1) ^ (ov << 2) ^ (ov << 7);
        F128 { lo: p.r0 ^ t0, hi: p.r1 ^ t1 }
    }

    fn mul_rho16(x: F128, nib: &[F128]) -> F128 {
        let mut acc = Z4;
        let w = [x.lo as u32, (x.lo >> 32) as u32, x.hi as u32, (x.hi >> 32) as u32];
        for word in 0..4 {
            for j in 0..4 {
                let b = ((w[word] >> (8 * j)) & 0xff) as usize;
                let bank = word * 4 + j;
                acc = x4(acc, x4(nib[bank * 32 + (b & 15)], nib[bank * 32 + 16 + (b >> 4)]));
            }
        }
        acc
    }

    fn xor_lanes(v: &[F128; 32], m: usize) -> [F128; 32] {
        std::array::from_fn(|lane| x4(v[lane], v[lane ^ m]))
    }

    fn xor_lanes4(v: &[U256k; 32], m: usize) -> [U256k; 32] {
        std::array::from_fn(|lane| v[lane] ^ v[lane ^ m])
    }

    /// The kernel's input loads for output `o` of a chunk: the four
    /// logical inputs of a (packed) and of b (b-one-packed).
    fn load(ai: &[F128], bi: &[F128], o: usize) -> ([F128; 4], [F128; 4]) {
        let l = o & 7;
        let y = o >> 3;
        let blk = y >> 1;
        let half = y & 1;
        let tail = half != 0 && l == 7;
        let sup = (blk >> 2) * 244;
        let a = if tail {
            [ai[sup + 240 + (blk & 3)], Z4, Z4, Z4]
        } else {
            let p = sup + 60 * (blk & 3) + (half << 5) + (l << 2);
            [ai[p], ai[p + 1], ai[p + 2], ai[p + 3]]
        };
        let bm = blk * 56;
        let b = if half == 0 && l == 0 {
            [F128::ONE; 4]
        } else if tail {
            [bi[bm + 55], Z4, Z4, Z4]
        } else {
            let q = bm + (half << 5) + (l << 2) - 4;
            let b3 = if half != 0 && l == 6 { F128::ONE } else { bi[q + 3] };
            [bi[q], bi[q + 1], bi[q + 2], b3]
        };
        (a, b)
    }

    /// `zc_t56_fold` threadgroup `4 * chunk + quarter` over one chunk's
    /// inputs (`ai`: [`IN_A`], `bi`: [`IN_B`]) and outputs ([`OUT`] each);
    /// returns its 32 bank entries.
    fn fold_threadgroup(
        quarter: usize,
        ai: &[F128],
        bi: &[F128],
        ao: &mut [F128],
        bo: &mut [F128],
        consts: &[F128],
    ) -> [U256k; 32] {
        let nib = &consts[..1024];
        let eq_odd = &consts[1024..];
        let mut red = [U256k::ZERO; 256];
        for sg in 0..8 {
            let mut acc_a = [U256k::ZERO; 32];
            let mut acc_b = [U256k::ZERO; 32];
            let mut acc_c = [U256k::ZERO; 32];
            let mut acc_d = [U256k::ZERO; 32];
            let mut qa = [Z4; 32];
            let mut qb = [Z4; 32];
            for j in 0..8usize {
                let mut wa = [Z4; 32];
                let mut fb = [Z4; 32];
                for lane in 0..32 {
                    let lid = 32 * sg + lane;
                    let o = (quarter << 11) + (j << 8) + lid;
                    let ([a0, a1, a2, a3], [b0, b1, b2, b3]) = load(ai, bi, o);
                    let fa0 = x4(a0, mul_rho16(x4(a0, a1), &nib[..512]));
                    let fa1 = x4(a2, mul_rho16(x4(a2, a3), &nib[..512]));
                    let fa = x4(fa0, mul_rho16(x4(fa0, fa1), &nib[512..]));
                    let fb0 = x4(b0, mul_rho16(x4(b0, b1), &nib[..512]));
                    let fb1 = x4(b2, mul_rho16(x4(b2, b3), &nib[..512]));
                    let fbv = x4(fb0, mul_rho16(x4(fb0, fb1), &nib[512..]));
                    ao[o] = fa;
                    bo[o] = fbv;
                    wa[lane] = gf_reduce(clmul128(eq_odd[o >> 3], fa));
                    fb[lane] = fbv;
                }
                let (pa, pb) = (xor_lanes(&wa, 1), xor_lanes(&fb, 1));
                let (ea, eb) = (xor_lanes(&wa, 2), xor_lanes(&fb, 2));
                let (qsa, qsb) = (xor_lanes(&ea, 1), xor_lanes(&eb, 1));
                let (ha, hb) = (xor_lanes(&wa, 4), xor_lanes(&fb, 4));
                let (h1a, h1b) = (xor_lanes(&ha, 1), xor_lanes(&hb, 1));
                let (h2a, h2b) = (xor_lanes(&ha, 2), xor_lanes(&hb, 2));
                let (hha, hhb) = (xor_lanes(&h1a, 2), xor_lanes(&h1b, 2));
                for lane in 0..32 {
                    let l = lane & 7;
                    let sel_b = ((l ^ (l >> 1)) & 1) != 0;
                    let (x, y) = if sel_b { (pa[lane], pb[lane]) } else { (ea[lane], eb[lane]) };
                    acc_b[lane] ^= clmul128(x, y);
                    if (l & 3) == (j & 3) {
                        qa[lane] = qsa[lane];
                        qb[lane] = qsb[lane];
                    }
                    let ca = if l < 4 { ha[lane] } else if sel_b { h1a[lane] } else { h2a[lane] };
                    let cb = if l < 4 { hb[lane] } else if sel_b { h1b[lane] } else { h2b[lane] };
                    acc_c[lane] ^= clmul128(ca, cb);
                    let (x, y) = if l == 0 { (hha[lane], hhb[lane]) } else { (wa[lane], fb[lane]) };
                    acc_a[lane] ^= clmul128(x, y);
                    if (j & 3) == 3 {
                        acc_d[lane] ^= clmul128(qa[lane], qb[lane]);
                    }
                }
            }
            for m in [8, 16] {
                acc_a = xor_lanes4(&acc_a, m);
                acc_b = xor_lanes4(&acc_b, m);
                acc_c = xor_lanes4(&acc_c, m);
                acc_d = xor_lanes4(&acc_d, m);
            }
            for lane in 0..8 {
                let base = sg * 32 + lane;
                red[base] = acc_a[lane];
                red[base + 8] = acc_b[lane];
                red[base + 16] = acc_c[lane];
                red[base + 24] = acc_d[lane];
            }
        }
        std::array::from_fn(|lid| {
            let mut s = red[lid];
            for k in 1..8 {
                s ^= red[(k << 5) + lid];
            }
            s
        })
    }

    /// The kernel over one chunk (its four threadgroups) plus the CPU's
    /// bank finish: outputs into `ao`, `bo`; returns the chunk's slots.
    pub(crate) fn emulate_chunk(
        ai: &[F128],
        bi: &[F128],
        ao: &mut [F128],
        bo: &mut [F128],
        consts: &[F128],
    ) -> [F128; SLOTS] {
        assert_eq!((ai.len(), bi.len(), ao.len(), bo.len()), (IN_A, IN_B, OUT, OUT));
        let mut banks = Vec::with_capacity(BANKS);
        for quarter in 0..4 {
            let tg = fold_threadgroup(quarter, ai, bi, ao, bo, consts);
            banks.extend(tg.iter().map(|u| [u.r0, u.r1, u.r2, u.r3]));
        }
        finish_banks(&banks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand(state: &mut u64) -> F128 {
        let mut next = || {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        };
        F128::new(next(), next())
    }

    /// One chunk's logical inputs in the K pass's output conventions
    /// (inputs 61..63 of every 64 zero; b inputs 0..3 and 59 one), packed
    /// into the arm's input layouts.
    fn chunk_inputs(seed: u64) -> (Vec<F128>, Vec<F128>, Vec<F128>, Vec<F128>) {
        let mut s = seed;
        let n = 4 * OUT;
        let mut a = vec![F128::ZERO; n];
        let mut b = vec![F128::ZERO; n];
        for i in 0..n {
            let k = i % 64;
            if k < 61 {
                a[i] = rand(&mut s);
                b[i] = if k < 4 || k == 59 { F128::ONE } else { rand(&mut s) };
            }
        }
        let mut pa = Vec::with_capacity(IN_A);
        for sup in a.chunks_exact(256) {
            for blk in sup.chunks_exact(64) {
                pa.extend_from_slice(&blk[..60]);
            }
            pa.extend(sup.chunks_exact(64).map(|blk| blk[60]));
        }
        let mut pb = Vec::with_capacity(IN_B);
        for blk in b.chunks_exact(64) {
            pb.extend_from_slice(&blk[4..59]);
            pb.push(blk[60]);
        }
        assert_eq!((pa.len(), pb.len()), (IN_A, IN_B));
        (a, b, pa, pb)
    }

    #[test]
    fn t56_emulator_matches_cpu_tri_chunk() {
        for seed in [0x9e37_79b9_7f4a_7c15u64, 0x0123_4567_89ab_cdef] {
            let (a, b, pa, pb) = chunk_inputs(seed);
            let mut s = seed.rotate_left(17) | 1;
            let rhos = [rand(&mut s), rand(&mut s)];
            let eq_lo: Vec<F128> = (0..LO).map(|_| rand(&mut s)).collect();
            let mut consts = vec![F128::ZERO; CONSTS];
            consts_into(&mut consts, rhos[0], rhos[1], &eq_lo);
            let (mut ga, mut gb) = (vec![F128::ZERO; OUT], vec![F128::ZERO; OUT]);
            let slots = emu::emulate_chunk(&pa, &pb, &mut ga, &mut gb, &consts);
            let (mut ca, mut cb) = (vec![F128::ZERO; OUT], vec![F128::ZERO; OUT]);
            let want = crate::zerocheck::multilinear::tri_chunk_scalar(&a, &b, &mut ca, &mut cb, &rhos, &eq_lo);
            assert!(ga == ca && gb == cb, "outputs differ");
            assert_eq!(slots, want);
        }
    }

    #[test]
    fn slot_bank_gather_matches_raw_scatter_for_both_layouts() {
        fn check<const GROUPS: usize>(banks: &[[u64; 4]]) {
            let mut want = [F128::ZERO; SLOTS];
            for (i, &[r0, r1, r2, r3]) in banks.iter().enumerate() {
                want[SLOT[i % 32] as usize] += F256Unreduced { r0, r1, r2, r3 }.reduce();
            }
            assert_eq!(finish_bank_groups::<GROUPS>(banks), want);
        }

        let mut seed = 0x9e37_79b9_7f4a_7c15;
        let banks: [[u64; 4]; BANKS] = core::array::from_fn(|_| {
            let a = rand(&mut seed);
            let b = rand(&mut seed);
            [a.lo, a.hi, b.lo, b.hi]
        });
        check::<1>(&banks[..32]);
        check::<4>(&banks);
    }

    #[test]
    fn t56_slot_map_covers_every_slot() {
        let mut seen = [0usize; SLOTS];
        for &s in &SLOT {
            seen[s as usize] += 1;
        }
        assert!(seen.iter().all(|&c| c > 0));
    }
}
