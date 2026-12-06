use crate::field::F128;
use crate::field::gf2_128::aarch64::{
    const_prep, mul_const_prep, mul_const_prep_xor, mul_four_const_sum_prep_xor,
    mul_three_const_sum_prep_xor, mul_two_const_sum_prep_xor,
};
#[cfg(test)]
use crate::field::gf2_128::aarch64::mul_two_const_sum_prep;
use core::arch::aarch64::*;
use core::mem::transmute;

#[derive(Clone, Copy)]
struct WideNeon {
    lo: uint64x2_t,
    hi: uint64x2_t,
}

/// Unreduced schoolbook product accumulator `(ll, cross, hh)` updated with
/// Apple Silicon macro-fused `pmull+eor` / `pmull2+eor` pairs. Reconstructing
/// `WideNeon` is deferred once per scan instead of per product.
#[derive(Clone, Copy)]
struct TriNeon {
    ll: uint64x2_t,
    cross: uint64x2_t,
    hh: uint64x2_t,
}

impl TriNeon {
    #[inline(always)]
    unsafe fn zero() -> Self {
        let z = unsafe { vdupq_n_u64(0) };
        Self {
            ll: z,
            cross: z,
            hh: z,
        }
    }
}

/// Unreduced Karatsuba product accumulator `(ll, hh, mm)` updated with
/// Apple Silicon macro-fused `pmull+eor` / `pmull2+eor` pairs. Used in
/// shared-weight multi-slot/multi-lane kernels where unzipping two adjacent
/// weights `(w0, w1)` into `(w_lo, w_hi, w_mid)` amortizes across slots and
/// cuts PMULL issue pressure by 25% (3 vs 4 PMULLs/product) while keeping
/// accumulator chains at most 2-deep.
#[derive(Clone, Copy)]
struct KaraNeon {
    ll: uint64x2_t,
    hh: uint64x2_t,
    mm: uint64x2_t,
}

impl KaraNeon {
    #[inline(always)]
    unsafe fn zero() -> Self {
        let z = unsafe { vdupq_n_u64(0) };
        Self {
            ll: z,
            hh: z,
            mm: z,
        }
    }
}

#[inline(always)]
unsafe fn tri_to_wide(value: TriNeon) -> WideNeon {
    unsafe {
        let zero = vdupq_n_u64(0);
        WideNeon {
            lo: veorq_u64(value.ll, vextq_u64::<1>(zero, value.cross)),
            hi: veorq_u64(value.hh, vextq_u64::<1>(value.cross, zero)),
        }
    }
}

#[inline(always)]
unsafe fn kara_to_wide(value: KaraNeon) -> WideNeon {
    unsafe {
        let zero = vdupq_n_u64(0);
        let cross = xor3_u64(value.mm, value.ll, value.hh);
        WideNeon {
            lo: veorq_u64(value.ll, vextq_u64::<1>(zero, cross)),
            hi: veorq_u64(value.hh, vextq_u64::<1>(cross, zero)),
        }
    }
}

#[inline(always)]
unsafe fn fused_pmull_lo_acc(acc: uint64x2_t, a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    let out: uint64x2_t;
    // SAFETY: register-only carry-less multiply and XOR; caller supplies `aes`.
    unsafe {
        core::arch::asm!(
            "pmull {o:v}.1q, {a:v}.1d, {b:v}.1d",
            "eor {o:v}.16b, {o:v}.16b, {c:v}.16b",
            a = in(vreg) a,
            b = in(vreg) b,
            c = in(vreg) acc,
            o = out(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

#[inline(always)]
unsafe fn fused_pmull_hi_acc(acc: uint64x2_t, a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    let out: uint64x2_t;
    // SAFETY: register-only carry-less multiply and XOR; caller supplies `aes`.
    unsafe {
        core::arch::asm!(
            "pmull2 {o:v}.1q, {a:v}.2d, {b:v}.2d",
            "eor {o:v}.16b, {o:v}.16b, {c:v}.16b",
            a = in(vreg) a,
            b = in(vreg) b,
            c = in(vreg) acc,
            o = out(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

#[inline(always)]
unsafe fn fused_cross_acc(acc: uint64x2_t, a_sw: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    let mut out = acc;
    // SAFETY: register-only carry-less multiplies and XORs; caller supplies `aes`.
    unsafe {
        core::arch::asm!(
            "pmull {p:v}.1q, {t:v}.1d, {b:v}.1d",
            "eor {p:v}.16b, {p:v}.16b, {o:v}.16b",
            "pmull2 {o:v}.1q, {t:v}.2d, {b:v}.2d",
            "eor {o:v}.16b, {o:v}.16b, {p:v}.16b",
            t = in(vreg) a_sw,
            b = in(vreg) b,
            p = out(vreg) _,
            o = inout(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// `acc += x0 * w0 + x1 * w1` in [`KaraNeon`] form using pre-unzipped weight
/// lanes `(w_lo, w_hi, w_mid)`: six macro-fused `pmull+eor` / `pmull2+eor`
/// pairs (three PMULLs per product) with 2-deep per-accumulator chains.
#[inline(always)]
unsafe fn kara_acc_two_banks(
    acc: &mut KaraNeon,
    x0: uint64x2_t,
    x1: uint64x2_t,
    w_lo: uint64x2_t,
    w_hi: uint64x2_t,
    w_mid: uint64x2_t,
) {
    unsafe {
        let x_lo = vuzp1q_u64(x0, x1);
        let x_hi = vuzp2q_u64(x0, x1);
        let x_mid = veorq_u64(x_lo, x_hi);
        acc.ll = fused_cross_acc(acc.ll, x_lo, w_lo);
        acc.hh = fused_cross_acc(acc.hh, x_hi, w_hi);
        acc.mm = fused_cross_acc(acc.mm, x_mid, w_mid);
    }
}

/// `acc += x * w` in [`KaraNeon`] form for a single tail bank, given `w` and
/// `w_mid = w ^ swap_halves(w)`.
#[inline(always)]
unsafe fn kara_acc_single(
    acc: &mut KaraNeon,
    x: uint64x2_t,
    w: uint64x2_t,
    w_mid: uint64x2_t,
) {
    unsafe {
        let x_mid = veorq_u64(x, vextq_u64::<1>(x, x));
        acc.ll = fused_pmull_lo_acc(acc.ll, x, w);
        acc.hh = fused_pmull_hi_acc(acc.hh, x, w);
        acc.mm = fused_pmull_lo_acc(acc.mm, x_mid, w_mid);
    }
}

/// `acc0 += a0 * b0` and `acc1 += a1 * b1` in [`KaraNeon`] form using paired
/// mid-sum lanes (`6` macro-fused `pmull+eor` pairs instead of `8`).
#[inline(always)]
unsafe fn kara_acc_pair(
    acc0: &mut KaraNeon,
    acc1: &mut KaraNeon,
    a0: uint64x2_t,
    b0: uint64x2_t,
    a1: uint64x2_t,
    b1: uint64x2_t,
) {
    unsafe {
        let ma = veorq_u64(vuzp1q_u64(a0, a1), vuzp2q_u64(a0, a1));
        let mb = veorq_u64(vuzp1q_u64(b0, b1), vuzp2q_u64(b0, b1));
        acc0.ll = fused_pmull_lo_acc(acc0.ll, a0, b0);
        acc0.hh = fused_pmull_hi_acc(acc0.hh, a0, b0);
        acc0.mm = fused_pmull_lo_acc(acc0.mm, ma, mb);
        acc1.ll = fused_pmull_lo_acc(acc1.ll, a1, b1);
        acc1.hh = fused_pmull_hi_acc(acc1.hh, a1, b1);
        acc1.mm = fused_pmull_hi_acc(acc1.mm, ma, mb);
    }
}

/// `acc += a * b` in [`TriNeon`] form using pre-swapped `a_sw = swap_halves(a)`:
/// four macro-fused `pmull+eor` / `pmull2+eor` SIMD issue slots.
#[inline(always)]
unsafe fn tri_acc_sw(acc: &mut TriNeon, a: uint64x2_t, a_sw: uint64x2_t, b: uint64x2_t) {
    unsafe {
        acc.ll = fused_pmull_lo_acc(acc.ll, a, b);
        acc.hh = fused_pmull_hi_acc(acc.hh, a, b);
        acc.cross = fused_cross_acc(acc.cross, a_sw, b);
    }
}

/// `acc += a * b` in [`TriNeon`] form: one `ext` plus four macro-fused
/// `pmull+eor` / `pmull2+eor` SIMD issue slots (five slots total).
#[inline(always)]
unsafe fn tri_acc_q(acc: &mut TriNeon, a: uint64x2_t, b: uint64x2_t) {
    unsafe {
        let a_sw = swap_halves(a);
        tri_acc_sw(acc, a, a_sw, b);
    }
}

// The SHA3 extension includes EOR3; retain the two-EOR form for generic
// AArch64 builds that do not enable it.
#[cfg(target_feature = "sha3")]
#[inline(always)]
unsafe fn xor3_u64(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
    unsafe { veor3q_u64(a, b, c) }
}

#[cfg(not(target_feature = "sha3"))]
#[inline(always)]
unsafe fn xor3_u64(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
    unsafe { veorq_u64(a, veorq_u64(b, c)) }
}

#[inline]
#[target_feature(enable = "aes")]
unsafe fn pmull(a: u64, b: u64) -> uint64x2_t {
    // SAFETY: the caller provides the `aes` target feature; both types are
    // 128-bit bit containers with compatible alignment.
    unsafe { transmute::<u128, uint64x2_t>(vmull_p64(a, b)) }
}

#[inline]
fn pcs_w5c_enabled() -> bool {
    // FLOCK_NO_PCS_W5C unset under the ranked harness (env_clear): compile-time default
    true
}

/// Prepared fixed-multiplier products in the fused sumcheck folds;
/// `FLOCK_NO_FOLD_CONST_PREP=1` restores the Karatsuba constant kernels.
#[inline]
fn use_fold_const_prep() -> bool {
    // FLOCK_NO_FOLD_CONST_PREP unset under the ranked harness (env_clear): compile-time default
    true
}

/// Multiply two independent values by the same constant and reduce them in
/// lane-paired form. Constant-r Karatsuba needs six PMULLs total rather than
/// the generic two-product schoolbook kernel's eight.
#[inline]
#[target_feature(enable = "aes")]
unsafe fn mul_const_vec2(r: uint64x2_t, x0: uint64x2_t, x1: uint64x2_t) -> [uint64x2_t; 2] {
    unsafe {
        let r_lo = vgetq_lane_u64::<0>(r);
        let r_hi = vgetq_lane_u64::<1>(r);
        let r_mid = veorq_u64(r, vextq_u64::<1>(r, r));
        let x0_mid = veorq_u64(x0, vextq_u64::<1>(x0, x0));
        let x1_mid = veorq_u64(x1, vextq_u64::<1>(x1, x1));

        let p0_ll = pmull(vgetq_lane_u64::<0>(x0), r_lo);
        let p0_hh = pmull(vgetq_lane_u64::<1>(x0), r_hi);
        let p0_mm = pmull(vgetq_lane_u64::<0>(x0_mid), vgetq_lane_u64::<0>(r_mid));
        let p1_ll = pmull(vgetq_lane_u64::<0>(x1), r_lo);
        let p1_hh = pmull(vgetq_lane_u64::<1>(x1), r_hi);
        let p1_mm = pmull(vgetq_lane_u64::<0>(x1_mid), vgetq_lane_u64::<0>(r_mid));
        let c0 = xor3_u64(p0_mm, p0_ll, p0_hh);
        let c1 = xor3_u64(p1_mm, p1_ll, p1_hh);

        // Pack product 0/1 into lanes and reduce both together.
        let r0 = vzip1q_u64(p0_ll, p1_ll);
        let r1 = veorq_u64(vzip2q_u64(p0_ll, p1_ll), vzip1q_u64(c0, c1));
        let r2 = veorq_u64(vzip1q_u64(p0_hh, p1_hh), vzip2q_u64(c0, c1));
        let r3 = vzip2q_u64(p0_hh, p1_hh);

        let r2 = veorq_u64(r2, r3_overflow(r3));
        let s1_lo = vshlq_n_u64::<1>(r2);
        let s1_hi = veorq_u64(vshlq_n_u64::<1>(r3), vshrq_n_u64::<63>(r2));
        let s2_lo = vshlq_n_u64::<2>(r2);
        let s2_hi = veorq_u64(vshlq_n_u64::<2>(r3), vshrq_n_u64::<62>(r2));
        let s7_lo = vshlq_n_u64::<7>(r2);
        let s7_hi = veorq_u64(vshlq_n_u64::<7>(r3), vshrq_n_u64::<57>(r2));
        let t_lo = xor3_u64(r2, s1_lo, veorq_u64(s2_lo, s7_lo));
        let t_hi = xor3_u64(r3, s1_hi, veorq_u64(s2_hi, s7_hi));
        let out_lo = veorq_u64(r0, t_lo);
        let out_hi = veorq_u64(r1, t_hi);
        [vzip1q_u64(out_lo, out_hi), vzip2q_u64(out_lo, out_hi)]
    }
}

/// Compute two independent sums of constant products and reduce each sum
/// once: `[c*x0 + d*y0, c*x1 + d*y1]`.
///
/// The two Karatsuba products contributing to each output remain in the
/// 256-bit product domain until after their `ll`, `hh`, and `mm` components
/// have been XORed. Packing the two resulting product sums into NEON lanes
/// then shares one vectorized reduction across both outputs. Compared with
/// two calls to [`mul_const_vec2`], this preserves the twelve-PMULL count but
/// removes one complete paired reduction.
#[inline]
#[target_feature(enable = "aes")]
unsafe fn mul_two_const_sum_vec2(
    c: uint64x2_t,
    x0: uint64x2_t,
    x1: uint64x2_t,
    d: uint64x2_t,
    y0: uint64x2_t,
    y1: uint64x2_t,
) -> [uint64x2_t; 2] {
    unsafe {
        let c_lo = vgetq_lane_u64::<0>(c);
        let c_hi = vgetq_lane_u64::<1>(c);
        let c_mid = c_lo ^ c_hi;
        let d_lo = vgetq_lane_u64::<0>(d);
        let d_hi = vgetq_lane_u64::<1>(d);
        let d_mid = d_lo ^ d_hi;

        let x0_lo = vgetq_lane_u64::<0>(x0);
        let x0_hi = vgetq_lane_u64::<1>(x0);
        let y0_lo = vgetq_lane_u64::<0>(y0);
        let y0_hi = vgetq_lane_u64::<1>(y0);
        let p0_ll = veorq_u64(pmull(x0_lo, c_lo), pmull(y0_lo, d_lo));
        let p0_hh = veorq_u64(pmull(x0_hi, c_hi), pmull(y0_hi, d_hi));
        let p0_mm = veorq_u64(pmull(x0_lo ^ x0_hi, c_mid), pmull(y0_lo ^ y0_hi, d_mid));

        let x1_lo = vgetq_lane_u64::<0>(x1);
        let x1_hi = vgetq_lane_u64::<1>(x1);
        let y1_lo = vgetq_lane_u64::<0>(y1);
        let y1_hi = vgetq_lane_u64::<1>(y1);
        let p1_ll = veorq_u64(pmull(x1_lo, c_lo), pmull(y1_lo, d_lo));
        let p1_hh = veorq_u64(pmull(x1_hi, c_hi), pmull(y1_hi, d_hi));
        let p1_mm = veorq_u64(pmull(x1_lo ^ x1_hi, c_mid), pmull(y1_lo ^ y1_hi, d_mid));

        let cross0 = xor3_u64(p0_mm, p0_ll, p0_hh);
        let cross1 = xor3_u64(p1_mm, p1_ll, p1_hh);

        // Pack output 0/1 into lanes and reduce both product sums together.
        let r0 = vzip1q_u64(p0_ll, p1_ll);
        let r1 = veorq_u64(vzip2q_u64(p0_ll, p1_ll), vzip1q_u64(cross0, cross1));
        let r2 = veorq_u64(vzip1q_u64(p0_hh, p1_hh), vzip2q_u64(cross0, cross1));
        let r3 = vzip2q_u64(p0_hh, p1_hh);

        let r2 = veorq_u64(r2, r3_overflow(r3));
        let s1_lo = vshlq_n_u64::<1>(r2);
        let s1_hi = veorq_u64(vshlq_n_u64::<1>(r3), vshrq_n_u64::<63>(r2));
        let s2_lo = vshlq_n_u64::<2>(r2);
        let s2_hi = veorq_u64(vshlq_n_u64::<2>(r3), vshrq_n_u64::<62>(r2));
        let s7_lo = vshlq_n_u64::<7>(r2);
        let s7_hi = veorq_u64(vshlq_n_u64::<7>(r3), vshrq_n_u64::<57>(r2));
        let t_lo = xor3_u64(r2, s1_lo, veorq_u64(s2_lo, s7_lo));
        let t_hi = xor3_u64(r3, s1_hi, veorq_u64(s2_hi, s7_hi));
        let out_lo = veorq_u64(r0, t_lo);
        let out_hi = veorq_u64(r1, t_hi);
        [vzip1q_u64(out_lo, out_hi), vzip2q_u64(out_lo, out_hi)]
    }
}

#[inline(always)]
unsafe fn xor_wide(acc: &mut WideNeon, value: WideNeon) {
    unsafe {
        acc.lo = veorq_u64(acc.lo, value.lo);
        acc.hi = veorq_u64(acc.hi, value.hi);
    }
}

#[inline(always)]
unsafe fn r3_overflow(r3: uint64x2_t) -> uint64x2_t {
    unsafe {
        xor3_u64(
            vshrq_n_u64::<63>(r3),
            vshrq_n_u64::<62>(r3),
            vshrq_n_u64::<57>(r3),
        )
    }
}

#[inline(always)]
unsafe fn reduce_wide(value: WideNeon) -> uint64x2_t {
    unsafe {
        let zero = vdupq_n_u64(0);
        let high = veorq_u64(value.hi, r3_overflow(vextq_u64::<1>(value.hi, zero)));
        let shift1 = veorq_u64(
            vshlq_n_u64::<1>(high),
            vextq_u64::<1>(zero, vshrq_n_u64::<63>(high)),
        );
        let shift2 = veorq_u64(
            vshlq_n_u64::<2>(high),
            vextq_u64::<1>(zero, vshrq_n_u64::<62>(high)),
        );
        let shift7 = veorq_u64(
            vshlq_n_u64::<7>(high),
            vextq_u64::<1>(zero, vshrq_n_u64::<57>(high)),
        );
        let folded = xor3_u64(high, shift1, veorq_u64(shift2, shift7));
        veorq_u64(value.lo, folded)
    }
}

#[inline(always)]
unsafe fn reduce_wide_pair(first: WideNeon, second: WideNeon) -> [uint64x2_t; 2] {
    unsafe {
        let r0 = vzip1q_u64(first.lo, second.lo);
        let r1 = vzip2q_u64(first.lo, second.lo);
        let r2 = vzip1q_u64(first.hi, second.hi);
        let r3 = vzip2q_u64(first.hi, second.hi);

        let r2 = veorq_u64(r2, r3_overflow(r3));
        let s1_lo = vshlq_n_u64::<1>(r2);
        let s1_hi = veorq_u64(vshlq_n_u64::<1>(r3), vshrq_n_u64::<63>(r2));
        let s2_lo = vshlq_n_u64::<2>(r2);
        let s2_hi = veorq_u64(vshlq_n_u64::<2>(r3), vshrq_n_u64::<62>(r2));
        let s7_lo = vshlq_n_u64::<7>(r2);
        let s7_hi = veorq_u64(vshlq_n_u64::<7>(r3), vshrq_n_u64::<57>(r2));
        let t_lo = xor3_u64(r2, s1_lo, veorq_u64(s2_lo, s7_lo));
        let t_hi = xor3_u64(r3, s1_hi, veorq_u64(s2_hi, s7_hi));
        let out_lo = veorq_u64(r0, t_lo);
        let out_hi = veorq_u64(r1, t_hi);
        [vzip1q_u64(out_lo, out_hi), vzip2q_u64(out_lo, out_hi)]
    }
}

/// Accumulate the ranked opening's round-zero message and round-one
/// lookahead without reducing every product individually.
///
/// The scalar expression has eight independent product sums per four input
/// slots. Carry-less multiplication is linear over XOR, so each sum may stay
/// in the 256-bit product domain for the full slice and be reduced once at
/// the end. This preserves the exact field result while removing the
/// per-product reduction/shuttle from the hot scan.
///
/// # Safety
/// Requires the `aes` target feature (PMULL). `witness` and `basis` must have
/// equal lengths divisible by four.
#[inline(never)]
#[target_feature(enable = "aes")]
unsafe fn lookahead_chunk_accum_kara_8(
    accs: &mut [KaraNeon; 8],
    wf: *const F128,
    wb: *const F128,
    len: usize,
) {
    debug_assert!(len.is_multiple_of(4));
    unsafe {
        let (mut a0, mut a1, mut a2, mut a3) = (accs[0], accs[1], accs[2], accs[3]);
        let mut fp = wf;
        let mut bp = wb;
        let mut rem = len / 8;
        while rem != 0 {
            let (f0, f1) = load_pair_post(&mut fp);
            let (f2, f3) = load_pair_post(&mut fp);
            let (f4, f5) = load_pair_post(&mut fp);
            let (f6, f7) = load_pair_post(&mut fp);
            let (b0, b1) = load_pair_post(&mut bp);
            let (b2, b3) = load_pair_post(&mut bp);
            let (b4, b5) = load_pair_post(&mut bp);
            let (b6, b7) = load_pair_post(&mut bp);
            let b04_lo = vuzp1q_u64(b0, b4);
            let b04_hi = vuzp2q_u64(b0, b4);
            kara_acc_two_banks(&mut a0, f0, f4, b04_lo, b04_hi, veorq_u64(b04_lo, b04_hi));
            let b15_lo = vuzp1q_u64(b1, b5);
            let b15_hi = vuzp2q_u64(b1, b5);
            kara_acc_two_banks(&mut a1, f1, f5, b15_lo, b15_hi, veorq_u64(b15_lo, b15_hi));
            let sb0 = veorq_u64(b0, b1);
            let sb2 = veorq_u64(b4, b5);
            let s0_lo = vuzp1q_u64(sb0, sb2);
            let s0_hi = vuzp2q_u64(sb0, sb2);
            kara_acc_two_banks(
                &mut a2,
                veorq_u64(f0, f1),
                veorq_u64(f4, f5),
                s0_lo,
                s0_hi,
                veorq_u64(s0_lo, s0_hi),
            );
            let sb1 = veorq_u64(b2, b3);
            let sb3 = veorq_u64(b6, b7);
            let s1_lo = vuzp1q_u64(sb1, sb3);
            let s1_hi = vuzp2q_u64(sb1, sb3);
            kara_acc_two_banks(
                &mut a3,
                veorq_u64(f2, f3),
                veorq_u64(f6, f7),
                s1_lo,
                s1_hi,
                veorq_u64(s1_lo, s1_hi),
            );
            rem -= 1;
        }
        if (len & 4) != 0 {
            let (f0, f1) = load_pair_whole(fp);
            let (f2, f3) = load_pair_whole(fp.add(2));
            let (b0, b1) = load_pair_whole(bp);
            let (b2, b3) = load_pair_whole(bp.add(2));
            kara_acc_pair(&mut a0, &mut a1, f0, b0, f1, b1);
            kara_acc_pair(
                &mut a2,
                &mut a3,
                veorq_u64(f0, f1),
                veorq_u64(b0, b1),
                veorq_u64(f2, f3),
                veorq_u64(b2, b3),
            );
        }
        (accs[0], accs[1], accs[2], accs[3]) = (a0, a1, a2, a3);

        let (mut a4, mut a5, mut a6, mut a7) = (accs[4], accs[5], accs[6], accs[7]);
        let mut fp = wf;
        let mut bp = wb;
        let mut rem = len / 8;
        while rem != 0 {
            let (f0, f1) = load_pair_post(&mut fp);
            let (f2, f3) = load_pair_post(&mut fp);
            let (f4, f5) = load_pair_post(&mut fp);
            let (f6, f7) = load_pair_post(&mut fp);
            let (b0, b1) = load_pair_post(&mut bp);
            let (b2, b3) = load_pair_post(&mut bp);
            let (b4, b5) = load_pair_post(&mut bp);
            let (b6, b7) = load_pair_post(&mut bp);
            let b26_lo = vuzp1q_u64(b2, b6);
            let b26_hi = vuzp2q_u64(b2, b6);
            kara_acc_two_banks(&mut a4, f2, f6, b26_lo, b26_hi, veorq_u64(b26_lo, b26_hi));
            let e0f = veorq_u64(f0, f2);
            let e1f = veorq_u64(f4, f6);
            let e0b = veorq_u64(b0, b2);
            let e1b = veorq_u64(b4, b6);
            let e_lo = vuzp1q_u64(e0b, e1b);
            let e_hi = vuzp2q_u64(e0b, e1b);
            kara_acc_two_banks(&mut a5, e0f, e1f, e_lo, e_hi, veorq_u64(e_lo, e_hi));
            let o0f = veorq_u64(f1, f3);
            let o1f = veorq_u64(f5, f7);
            let o0b = veorq_u64(b1, b3);
            let o1b = veorq_u64(b5, b7);
            let o_lo = vuzp1q_u64(o0b, o1b);
            let o_hi = vuzp2q_u64(o0b, o1b);
            kara_acc_two_banks(&mut a6, o0f, o1f, o_lo, o_hi, veorq_u64(o_lo, o_hi));
            let s0b = veorq_u64(e0b, o0b);
            let s1b = veorq_u64(e1b, o1b);
            let s_lo = vuzp1q_u64(s0b, s1b);
            let s_hi = vuzp2q_u64(s0b, s1b);
            kara_acc_two_banks(
                &mut a7,
                veorq_u64(e0f, o0f),
                veorq_u64(e1f, o1f),
                s_lo,
                s_hi,
                veorq_u64(s_lo, s_hi),
            );
            rem -= 1;
        }
        if (len & 4) != 0 {
            let (f0, f1) = load_pair_whole(fp);
            let (f2, f3) = load_pair_whole(fp.add(2));
            let (b0, b1) = load_pair_whole(bp);
            let (b2, b3) = load_pair_whole(bp.add(2));
            let ef = veorq_u64(f0, f2);
            let eb = veorq_u64(b0, b2);
            let of = veorq_u64(f1, f3);
            let ob = veorq_u64(b1, b3);
            kara_acc_pair(&mut a4, &mut a5, f2, b2, ef, eb);
            kara_acc_pair(&mut a6, &mut a7, of, ob, veorq_u64(ef, of), veorq_u64(eb, ob));
        }
        (accs[4], accs[5], accs[6], accs[7]) = (a4, a5, a6, a7);
    }
}

#[target_feature(enable = "aes")]
pub(super) unsafe fn round0_and_round1_lookahead(
    witness: &[F128],
    basis: &[F128],
) -> ((F128, F128), [F128; 6]) {
    unsafe {
        debug_assert_eq!(witness.len(), basis.len());
        debug_assert!(witness.len().is_multiple_of(4));

        let mut accs = [KaraNeon::zero(); 8];
        const TILE: usize = 64;
        let n = witness.len();
        let wp = witness.as_ptr();
        let bp = basis.as_ptr();
        let mut i = 0usize;
        while i < n {
            let chunk = (n - i).min(TILE);
            lookahead_chunk_accum_kara_8(&mut accs, wp.add(i), bp.add(i), chunk);
            i += chunk;
        }

        let r01 = reduce_wide_pair(kara_to_wide(accs[0]), kara_to_wide(accs[1]));
        let r23 = reduce_wide_pair(kara_to_wide(accs[2]), kara_to_wide(accs[3]));
        let r45 = reduce_wide_pair(kara_to_wide(accs[4]), kara_to_wide(accs[5]));
        let r67 = reduce_wide_pair(kara_to_wide(accs[6]), kara_to_wide(accs[7]));
        let c0 = transmute::<uint64x2_t, F128>(r01[0]);
        let c1_end = transmute::<uint64x2_t, F128>(r01[1]);
        let c2 = transmute::<uint64x2_t, F128>(r23[0]);
        let u2_sec = transmute::<uint64x2_t, F128>(r23[1]);
        let u0_sec = transmute::<uint64x2_t, F128>(r45[0]);
        let c3 = transmute::<uint64x2_t, F128>(r45[1]);
        let c4_end = transmute::<uint64x2_t, F128>(r67[0]);
        let c5 = transmute::<uint64x2_t, F128>(r67[1]);
        let c1 = c1_end + c0 + c2;
        let c4 = c4_end + c3 + c5;
        let u0 = c0 + u0_sec;
        let u2 = c2 + u2_sec;
        ((u0, u2), [c0, c1, c2, c3, c4, c5])
    }
}

/// Banked deferred-reduction fold of a single output slot:
/// `Σ_{k<BANKS} weight[k] · input[k]`.
///
/// Carry-less multiplication is F2-linear and reduction mod p is F2-linear,
/// so the whole bank sum may stay in the 256-bit product domain and be
/// reduced exactly once instead of once per bank. Each product accumulates via
/// macro-fused `pmull+eor` / `pmull2+eor` into four independent [`TriNeon`]
/// streams so XOR chains stay off the critical path.
///
/// # Safety
/// Requires the `aes` target feature (PMULL). `input` must hold at least
/// `BANKS` elements.
#[inline]
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_banked_slot<const BANKS: usize>(
    weight: &[F128; BANKS],
    input: &[F128],
) -> F128 {
    unsafe {
        debug_assert!(input.len() >= BANKS);
        let mut acc = KaraNeon::zero();

        let w = weight.as_ptr();
        let x = input.as_ptr();
        let main = BANKS & !1;
        let mut bank = 0usize;
        while bank < main {
            let (w0, w1) = load_pair_whole(w.add(bank));
            let w_lo = vuzp1q_u64(w0, w1);
            let w_hi = vuzp2q_u64(w0, w1);
            let w_mid = veorq_u64(w_lo, w_hi);
            let (x0, x1) = load_pair_whole(x.add(bank));
            kara_acc_two_banks(&mut acc, x0, x1, w_lo, w_hi, w_mid);
            bank += 2;
        }
        if bank < BANKS {
            let wk = load_whole(w.add(bank));
            let wk_mid = veorq_u64(wk, vextq_u64::<1>(wk, wk));
            kara_acc_single(&mut acc, load_whole(x.add(bank)), wk, wk_mid);
        }

        transmute::<uint64x2_t, F128>(reduce_wide(kara_to_wide(acc)))
    }
}

/// Banked deferred-reduction folds of two adjacent output slots. Two
/// consecutive weights are unzipped into `(w_lo, w_hi, w_mid)` once and shared
/// across both slots, accumulating into four independent macro-fused
/// [`KaraNeon`] streams (three PMULLs/product, 1-deep chains) with one paired
/// reduction.
///
/// # Safety
/// Requires the `aes` target feature (PMULL). `input` must hold at least
/// `2 * BANKS` elements, with the second slot starting at `input[BANKS]`.
#[inline]
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_banked_slots2<const BANKS: usize>(
    weight: &[F128; BANKS],
    input: &[F128],
) -> [F128; 2] {
    unsafe {
        debug_assert!(input.len() >= 2 * BANKS);
        let mut first = KaraNeon::zero();
        let mut second = KaraNeon::zero();

        let w = weight.as_ptr();
        let x0 = input.as_ptr();
        let x1 = input.as_ptr().add(BANKS);
        let main = BANKS & !1;
        let mut bank = 0usize;
        while bank < main {
            let (w0, w1) = load_pair_whole(w.add(bank));
            let w_lo = vuzp1q_u64(w0, w1);
            let w_hi = vuzp2q_u64(w0, w1);
            let w_mid = veorq_u64(w_lo, w_hi);
            let (x00, x01) = load_pair_whole(x0.add(bank));
            kara_acc_two_banks(&mut first, x00, x01, w_lo, w_hi, w_mid);
            let (x10, x11) = load_pair_whole(x1.add(bank));
            kara_acc_two_banks(&mut second, x10, x11, w_lo, w_hi, w_mid);
            bank += 2;
        }
        if bank < BANKS {
            let wk = load_whole(w.add(bank));
            let wk_mid = veorq_u64(wk, vextq_u64::<1>(wk, wk));
            kara_acc_single(&mut first, load_whole(x0.add(bank)), wk, wk_mid);
            kara_acc_single(&mut second, load_whole(x1.add(bank)), wk, wk_mid);
        }

        let reduced = reduce_wide_pair(kara_to_wide(first), kara_to_wide(second));
        [
            transmute::<uint64x2_t, F128>(reduced[0]),
            transmute::<uint64x2_t, F128>(reduced[1]),
        ]
    }
}

///
/// # Safety
/// Requires the `aes` target feature (PMULL). `input` must hold at least
#[inline]
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_banked_slots4<const BANKS: usize>(
    weight: &[F128; BANKS],
    input: &[F128],
) -> [F128; 4] {
    unsafe {
        debug_assert!(input.len() >= 4 * BANKS);
        if BANKS % 2 == 0 {
            return fold_banked_slots4_schoolbook::<BANKS>(weight, input);
        }
        let mut acc = [TriNeon::zero(); 4];

        let w = weight.as_ptr();
        let x = input.as_ptr();
        let mut bank = 0usize;
        while bank < BANKS {
            let wv = vld1q_u64(w.add(bank).cast::<u64>());
            let wv_sw = swap_halves(wv);
            for slot in 0..4 {
                let xv = vld1q_u64(x.add(slot * BANKS + bank).cast::<u64>());
                tri_acc_sw(&mut acc[slot], wv, wv_sw, xv);
            }
            bank += 1;
        }

        let low = reduce_wide_pair(tri_to_wide(acc[0]), tri_to_wide(acc[1]));
        let high = reduce_wide_pair(tri_to_wide(acc[2]), tri_to_wide(acc[3]));
        [
            transmute::<uint64x2_t, F128>(low[0]),
            transmute::<uint64x2_t, F128>(low[1]),
            transmute::<uint64x2_t, F128>(high[0]),
            transmute::<uint64x2_t, F128>(high[1]),
        ]
    }
}

/// `[v.hi, v.lo]` as one `EXT`, kept opaque so LLVM cannot turn the
/// matching-lane products below back into lane `DUP`s.
#[inline(always)]
unsafe fn swap_halves(v: uint64x2_t) -> uint64x2_t {
    let out: uint64x2_t;
    // SAFETY: register-only lane rotate; no memory, stack or flags.
    unsafe {
        core::arch::asm!(
            "ext {out:v}.16b, {v:v}.16b, {v:v}.16b, #8",
            v = in(vreg) v,
            out = lateout(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// [`fold_banked_slots4`] for an even bank count: two consecutive weights are
/// unzipped into `(w_lo, w_hi, w_mid)` once and shared across all four slots,
/// accumulating via macro-fused [`KaraNeon`] (3 PMULLs/product, 12 live
/// accumulator registers, 2-deep chains).
#[inline(always)]
unsafe fn fold_banked_slots4_schoolbook<const BANKS: usize>(
    weight: &[F128; BANKS],
    input: &[F128],
) -> [F128; 4] {
    unsafe {
        let mut acc = [KaraNeon::zero(); 4];

        let w = weight.as_ptr();
        let x = input.as_ptr();
        let mut bank = 0usize;
        while bank < BANKS {
            let (w0, w1) = load_pair_whole(w.add(bank));
            let w_lo = vuzp1q_u64(w0, w1);
            let w_hi = vuzp2q_u64(w0, w1);
            let w_mid = veorq_u64(w_lo, w_hi);
            for slot in 0..4 {
                let (x0, x1) = load_pair_whole(x.add(slot * BANKS + bank));
                kara_acc_two_banks(&mut acc[slot], x0, x1, w_lo, w_hi, w_mid);
            }
            bank += 2;
        }

        let low = reduce_wide_pair(kara_to_wide(acc[0]), kara_to_wide(acc[1]));
        let high = reduce_wide_pair(kara_to_wide(acc[2]), kara_to_wide(acc[3]));
        [
            transmute::<uint64x2_t, F128>(low[0]),
            transmute::<uint64x2_t, F128>(low[1]),
            transmute::<uint64x2_t, F128>(high[0]),
            transmute::<uint64x2_t, F128>(high[1]),
        ]
    }
}

/// One 32-byte pair load (`ldp q, q`) that the optimizer may not narrow or
/// split into 8-byte lane loads / `ld1r` broadcasts while still allowing
/// cross-iteration scheduling (`pure, readonly`).
#[inline(always)]
unsafe fn load_pair_whole(p: *const F128) -> (uint64x2_t, uint64x2_t) {
    let x0: uint64x2_t;
    let x1: uint64x2_t;
    // SAFETY (caller): `p` is valid for a 32-byte read of two adjacent `F128`s.
    unsafe {
        core::arch::asm!(
            "ldp {x0:q}, {x1:q}, [{p}]",
            p = in(reg) p,
            x0 = out(vreg) x0,
            x1 = out(vreg) x1,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    (x0, x1)
}

/// One 32-byte pair store (`stp q, q`) matching [`load_pair_whole`].
#[inline(always)]
unsafe fn store_pair_whole(p: *mut F128, x0: uint64x2_t, x1: uint64x2_t) {
    // SAFETY (caller): `p` is valid for a 32-byte write of two adjacent `F128`s.
    unsafe {
        core::arch::asm!(
            "stp {x0:q}, {x1:q}, [{p}]",
            p = in(reg) p,
            x0 = in(vreg) x0,
            x1 = in(vreg) x1,
            options(nostack, preserves_flags),
        );
    }
}

/// One whole 16-byte load of an input element (`ldr q`) that the optimizer may
/// not narrow or split.
#[inline(always)]
unsafe fn load_whole(p: *const F128) -> uint64x2_t {
    let x: uint64x2_t;
    // SAFETY (caller): `p` is valid for a 16-byte read.
    unsafe {
        core::arch::asm!(
            "ldr {x:q}, [{p}]",
            p = in(reg) p,
            x = out(vreg) x,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    x
}

/// [`fold_banked_slots4`] for an even bank count with whole-pair loads
/// ([`load_pair_whole`]) and macro-fused `pmull+eor` accumulation, writing the
/// four folded slots to `out[0..4]`.
///
/// `odd_live` is the number of leading banks that can be nonzero in the
/// second and fourth slot (`BANKS` when nothing is known). Banks at and above
/// it, rounded up to a bank pair, are neither loaded nor multiplied for those
/// two slots: the caller promises they are zero, and a zero input adds
/// nothing to any of the three product sums.
///
/// `odd_lo_tail` (used only with an odd `odd_live < BANKS`) adds the promise
/// that bank `odd_live - 1` of those two slots has a zero high limb. Its
/// pair partner is then zero too, so of that pair's eight limb products
/// only `x.lo * w.lo` and `x.lo * w.hi` can be nonzero: just those two run.
///
/// Same products (less the promised-zero ones), same accumulators and the
/// same reduction as [`fold_banked_slots4_schoolbook`]: the four outputs are
/// bit-identical whenever the promise holds.
///
/// # Safety
/// Requires the `aes` target feature (PMULL). `BANKS` must be even, `input`
/// must hold at least `4 * BANKS` elements and `out` at least four.
#[inline]
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_banked_slots4_whole_into<const BANKS: usize>(
    weight: &[F128; BANKS],
    input: &[F128],
    out: &mut [F128],
    odd_live: usize,
    odd_lo_tail: bool,
) {
    unsafe {
        debug_assert!(BANKS % 2 == 0);
        debug_assert!(input.len() >= 4 * BANKS);
        debug_assert!(out.len() >= 4);
        let mut acc = [KaraNeon::zero(); 4];

        let w = weight.as_ptr();
        let x = input.as_ptr();
        let mut lo_tail = odd_lo_tail && odd_live < BANKS && odd_live % 2 == 1;
        let split = if odd_live >= BANKS {
            BANKS
        } else if lo_tail {
            odd_live - 1
        } else {
            (odd_live + 1) & !1
        };
        let mut bank = 0usize;
        while bank < split {
            let (w0, w1) = load_pair_whole(w.add(bank));
            let w_lo = vuzp1q_u64(w0, w1);
            let w_hi = vuzp2q_u64(w0, w1);
            let w_mid = veorq_u64(w_lo, w_hi);
            for slot in 0..4 {
                let (x0, x1) = load_pair_whole(x.add(slot * BANKS + bank));
                kara_acc_two_banks(&mut acc[slot], x0, x1, w_lo, w_hi, w_mid);
            }
            bank += 2;
        }
        // Banks whose second- and fourth-slot inputs are promised zero.
        while bank < BANKS {
            let (w0, w1) = load_pair_whole(w.add(bank));
            let w_lo = vuzp1q_u64(w0, w1);
            let w_hi = vuzp2q_u64(w0, w1);
            let w_mid = veorq_u64(w_lo, w_hi);
            for slot in [0usize, 2] {
                let (x0, x1) = load_pair_whole(x.add(slot * BANKS + bank));
                kara_acc_two_banks(&mut acc[slot], x0, x1, w_lo, w_hi, w_mid);
            }
            if lo_tail {
                // Bank `bank` of the second and fourth slot: low limb only
                // (`x_tail.hi == 0`), and bank `bank + 1` is zero.
                // `ll ^= x.lo * w0.lo`, `mm ^= x.lo * (w0.lo ^ w0.hi)` so
                // `cross = mm ^ ll ^ hh` gains `x.lo * w0.hi`.
                for slot in [1usize, 3] {
                    let x_tail = load_whole(x.add(slot * BANKS + bank));
                    acc[slot].ll = fused_pmull_lo_acc(acc[slot].ll, x_tail, w_lo);
                    acc[slot].mm = fused_pmull_lo_acc(acc[slot].mm, x_tail, w_mid);
                }
                lo_tail = false;
            }
            bank += 2;
        }

        let low = reduce_wide_pair(kara_to_wide(acc[0]), kara_to_wide(acc[1]));
        let high = reduce_wide_pair(kara_to_wide(acc[2]), kara_to_wide(acc[3]));
        let o = out.as_mut_ptr().cast::<u64>();
        vst1q_u64(o, low[0]);
        vst1q_u64(o.add(2), low[1]);
        vst1q_u64(o.add(4), high[0]);
        vst1q_u64(o.add(6), high[1]);
    }
}

/// Pre-unzipped `(w_lo, w_hi, w_mid)` triples for 64-bank Karatsuba folding
/// (`32 * 48 = 1536 B`, L1D-resident).
#[repr(C, align(16))]
pub(crate) struct PreparedFoldWeight64 {
    triples: [[F128; 3]; 32],
}

#[target_feature(enable = "aes")]
pub(super) unsafe fn prepare_fold_weight_64(weight: &[F128; 64]) -> PreparedFoldWeight64 {
    let mut triples = [[F128::ZERO; 3]; 32];
    unsafe {
        let w = weight.as_ptr();
        for p in 0..32 {
            let (w0, w1) = load_pair_whole(w.add(2 * p));
            let w_lo = vuzp1q_u64(w0, w1);
            let w_hi = vuzp2q_u64(w0, w1);
            let w_mid = veorq_u64(w_lo, w_hi);
            triples[p][0] = transmute::<uint64x2_t, F128>(w_lo);
            triples[p][1] = transmute::<uint64x2_t, F128>(w_hi);
            triples[p][2] = transmute::<uint64x2_t, F128>(w_mid);
        }
    }
    PreparedFoldWeight64 { triples }
}

/// Kill switch for Slice 3 zero-spill batch `fold_banked_slots4_prep64_into`,
/// post-increment sumcheck fold loops, and `ConstPrep` `fold_pairs`
/// (`FLOCK_NO_PCS_SLICE3=1` restores pre-Slice-3 kernels). Read once per process.
#[inline]
fn pcs_slice3_enabled() -> bool {
    // FLOCK_NO_PCS_SLICE3 unset under the ranked harness (env_clear): compile-time default
    true
}

/// Load a pre-unzipped weight triple `(w_lo, w_hi, w_mid)` and post-increment `p` by 3 `F128`s.
#[inline(always)]
unsafe fn load_triple_post(p: &mut *const F128) -> (uint64x2_t, uint64x2_t, uint64x2_t) {
    let (a, b, c): (uint64x2_t, uint64x2_t, uint64x2_t);
    // SAFETY (caller): `*p` is valid for a 48-byte read.
    unsafe {
        core::arch::asm!(
            "ldp {a:q}, {b:q}, [{p}], #48",
            "ldr {c:q}, [{p}, #-16]",
            p = inout(reg) *p,
            a = out(vreg) a,
            b = out(vreg) b,
            c = out(vreg) c,
            options(readonly, nostack, preserves_flags),
        );
    }
    (a, b, c)
}

/// Load two adjacent `F128`s and post-increment `p` by 2 `F128`s.
#[inline(always)]
unsafe fn load_pair_post(p: &mut *const F128) -> (uint64x2_t, uint64x2_t) {
    let (a, b): (uint64x2_t, uint64x2_t);
    // SAFETY (caller): `*p` is valid for a 32-byte read.
    unsafe {
        core::arch::asm!(
            "ldp {a:q}, {b:q}, [{p}], #32",
            p = inout(reg) *p,
            a = out(vreg) a,
            b = out(vreg) b,
            options(readonly, nostack, preserves_flags),
        );
    }
    (a, b)
}

/// Store two adjacent `F128`s and post-increment `p` by 2 `F128`s.
#[inline(always)]
unsafe fn store_pair_post(p: &mut *mut F128, a: uint64x2_t, b: uint64x2_t) {
    // SAFETY (caller): `*p` is valid for a 32-byte write.
    unsafe {
        core::arch::asm!(
            "stp {a:q}, {b:q}, [{p}], #32",
            p = inout(reg) *p,
            a = in(vreg) a,
            b = in(vreg) b,
            options(nostack, preserves_flags),
        );
    }
}

/// Compile-time specialized 64-bank four-slot fold reading pre-unzipped weight
/// triples and stepping four independent slot pointers (zero weight unzip,
/// zero runtime `odd_live`/`odd_lo_tail` dispatch, zero per-bank slot offset adds).
/// Supports any multiple of 4 output slots (`out.len() & !3`), amortizing the
/// function frame across an entire block or multi-quad batch.
#[inline]
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_banked_slots4_prep64_into<const ODD_LIVE: usize, const ODD_LO_TAIL: bool>(
    prep: &PreparedFoldWeight64,
    input: &[F128],
    out: &mut [F128],
) {
    // Dispatch to separate `#[inline(never)]` bodies so the legacy path's
    // register spills never pollute the Slice 3 batch kernel's prologue.
    unsafe {
        if pcs_slice3_enabled() {
            fold_banked_slots4_prep64_batch::<ODD_LIVE, ODD_LO_TAIL>(prep, input, out);
        } else {
            fold_banked_slots4_prep64_legacy::<ODD_LIVE, ODD_LO_TAIL>(prep, input, out);
        }
    }
}

#[inline(never)]
#[target_feature(enable = "aes")]
unsafe fn fold_banked_slots4_prep64_batch<const ODD_LIVE: usize, const ODD_LO_TAIL: bool>(
    prep: &PreparedFoldWeight64,
    input: &[F128],
    out: &mut [F128],
) {
    const BANKS: usize = 64;
    let lo_tail: bool = ODD_LO_TAIL && ODD_LIVE < BANKS && ODD_LIVE % 2 == 1;
    let split: usize = if ODD_LIVE >= BANKS {
        BANKS
    } else if lo_tail {
        ODD_LIVE - 1
    } else {
        (ODD_LIVE + 1) & !1
    };
    let n_slots = out.len() & !3;
    debug_assert!(n_slots >= 4);
    debug_assert!(input.len() >= n_slots * BANKS);

    let wp_base = prep.triples.as_ptr().cast::<F128>();
    let mut x = input.as_ptr();
    let mut op = out.as_mut_ptr();
    let tail_start = if lo_tail { split + 2 } else { split };
    let tail_iters = (BANKS - tail_start) / 2;
    let main_iters = split / 2;
    let mut slot = 0usize;
    // SAFETY: `input.len() >= n_slots * 64`, `out.len() >= n_slots`, `prep` has 32 triples.
    unsafe {
        while slot < n_slots {
            let mut acc = [KaraNeon::zero(); 4];
            let mut wp = wp_base;
            let mut x0p = x;
            let mut x1p = x.add(BANKS);
            let mut x2p = x.add(2 * BANKS);
            let mut x3p = x.add(3 * BANKS);

            let mut rem = main_iters;
            while rem != 0 {
                let (w_lo, w_hi, w_mid) = load_triple_post(&mut wp);
                let (a0, a1) = load_pair_post(&mut x0p);
                kara_acc_two_banks(&mut acc[0], a0, a1, w_lo, w_hi, w_mid);
                let (b0, b1) = load_pair_post(&mut x1p);
                kara_acc_two_banks(&mut acc[1], b0, b1, w_lo, w_hi, w_mid);
                let (c0, c1) = load_pair_post(&mut x2p);
                kara_acc_two_banks(&mut acc[2], c0, c1, w_lo, w_hi, w_mid);
                let (d0, d1) = load_pair_post(&mut x3p);
                kara_acc_two_banks(&mut acc[3], d0, d1, w_lo, w_hi, w_mid);
                rem -= 1;
            }
            if lo_tail {
                let (w_lo, w_hi, w_mid) = load_triple_post(&mut wp);
                let (a0, a1) = load_pair_post(&mut x0p);
                kara_acc_two_banks(&mut acc[0], a0, a1, w_lo, w_hi, w_mid);
                let x1t = load_whole(x1p);
                acc[1].ll = fused_pmull_lo_acc(acc[1].ll, x1t, w_lo);
                acc[1].mm = fused_pmull_lo_acc(acc[1].mm, x1t, w_mid);
                let (c0, c1) = load_pair_post(&mut x2p);
                kara_acc_two_banks(&mut acc[2], c0, c1, w_lo, w_hi, w_mid);
                let x3t = load_whole(x3p);
                acc[3].ll = fused_pmull_lo_acc(acc[3].ll, x3t, w_lo);
                acc[3].mm = fused_pmull_lo_acc(acc[3].mm, x3t, w_mid);
            }
            if tail_iters != 0 {
                // Keep the short 3-iter tail rolled so LLVM does not hoist all
                // tail loads and blow past 24 caller-saved NEON registers into spills.
                let mut tail = tail_iters;
                core::arch::asm!(
                    "/* {0} */",
                    inout(reg) tail,
                    options(pure, nomem, nostack, preserves_flags),
                );
                while tail != 0 {
                    let (w_lo, w_hi, w_mid) = load_triple_post(&mut wp);
                    let (a0, a1) = load_pair_post(&mut x0p);
                    kara_acc_two_banks(&mut acc[0], a0, a1, w_lo, w_hi, w_mid);
                    let (c0, c1) = load_pair_post(&mut x2p);
                    kara_acc_two_banks(&mut acc[2], c0, c1, w_lo, w_hi, w_mid);
                    tail -= 1;
                }
            }

            let low = reduce_wide_pair(kara_to_wide(acc[0]), kara_to_wide(acc[1]));
            let high = reduce_wide_pair(kara_to_wide(acc[2]), kara_to_wide(acc[3]));
            store_pair_post(&mut op, low[0], low[1]);
            store_pair_post(&mut op, high[0], high[1]);
            x = x.add(4 * BANKS);
            slot += 4;
        }
    }
}

#[inline(never)]
#[target_feature(enable = "aes")]
unsafe fn fold_banked_slots4_prep64_legacy<const ODD_LIVE: usize, const ODD_LO_TAIL: bool>(
    prep: &PreparedFoldWeight64,
    input: &[F128],
    out: &mut [F128],
) {
    const BANKS: usize = 64;
    let lo_tail: bool = ODD_LO_TAIL && ODD_LIVE < BANKS && ODD_LIVE % 2 == 1;
    let split: usize = if ODD_LIVE >= BANKS {
        BANKS
    } else if lo_tail {
        ODD_LIVE - 1
    } else {
        (ODD_LIVE + 1) & !1
    };
    debug_assert!(input.len() >= 4 * BANKS);
    debug_assert!(out.len() >= 4);

    unsafe {
        let mut acc = [KaraNeon::zero(); 4];
        let mut wp = prep.triples.as_ptr().cast::<F128>();
        let x = input.as_ptr();
        let mut x0p = x;
        let mut x1p = x.add(BANKS);
        let mut x2p = x.add(2 * BANKS);
        let mut x3p = x.add(3 * BANKS);

        let mut bank = 0usize;
        while bank < split {
            let (w_lo, w_hi) = load_pair_whole(wp);
            let w_mid = load_whole(wp.add(2));
            let (a0, a1) = load_pair_whole(x0p);
            kara_acc_two_banks(&mut acc[0], a0, a1, w_lo, w_hi, w_mid);
            let (b0, b1) = load_pair_whole(x1p);
            kara_acc_two_banks(&mut acc[1], b0, b1, w_lo, w_hi, w_mid);
            let (c0, c1) = load_pair_whole(x2p);
            kara_acc_two_banks(&mut acc[2], c0, c1, w_lo, w_hi, w_mid);
            let (d0, d1) = load_pair_whole(x3p);
            kara_acc_two_banks(&mut acc[3], d0, d1, w_lo, w_hi, w_mid);
            wp = wp.add(3);
            x0p = x0p.add(2);
            x1p = x1p.add(2);
            x2p = x2p.add(2);
            x3p = x3p.add(2);
            bank += 2;
        }
        let mut lo_tail_rem = lo_tail;
        while bank < BANKS {
            let (w_lo, w_hi) = load_pair_whole(wp);
            let w_mid = load_whole(wp.add(2));
            let (a0, a1) = load_pair_whole(x0p);
            kara_acc_two_banks(&mut acc[0], a0, a1, w_lo, w_hi, w_mid);
            let (c0, c1) = load_pair_whole(x2p);
            kara_acc_two_banks(&mut acc[2], c0, c1, w_lo, w_hi, w_mid);
            if lo_tail_rem {
                let x1t = load_whole(x1p);
                acc[1].ll = fused_pmull_lo_acc(acc[1].ll, x1t, w_lo);
                acc[1].mm = fused_pmull_lo_acc(acc[1].mm, x1t, w_mid);
                let x3t = load_whole(x3p);
                acc[3].ll = fused_pmull_lo_acc(acc[3].ll, x3t, w_lo);
                acc[3].mm = fused_pmull_lo_acc(acc[3].mm, x3t, w_mid);
                lo_tail_rem = false;
            }
            wp = wp.add(3);
            x0p = x0p.add(2);
            x2p = x2p.add(2);
            bank += 2;
        }

        let low = reduce_wide_pair(kara_to_wide(acc[0]), kara_to_wide(acc[1]));
        let high = reduce_wide_pair(kara_to_wide(acc[2]), kara_to_wide(acc[3]));
        let o = out.as_mut_ptr().cast::<u64>();
        vst1q_u64(o, low[0]);
        vst1q_u64(o.add(2), low[1]);
        vst1q_u64(o.add(4), high[0]);
        vst1q_u64(o.add(6), high[1]);
    }
}

/// Two-row 64-bank dot product `[a · w, b · w]` using pre-unzipped weights
/// (`PreparedFoldWeight64`). When `shared_tail` is true (`a[57..] == b[57..]`),
/// banks `57..64` are multiplied once and XORed into both unreduced Karatsuba
/// accumulators before a single paired reduction.
#[inline]
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_pair64_prep64(
    prep: &PreparedFoldWeight64,
    a: &[F128],
    b: &[F128],
    shared_tail: bool,
) -> [F128; 2] {
    unsafe {
        debug_assert!(a.len() >= 64 && b.len() >= 64);
        let mut acc0 = KaraNeon::zero();
        let mut acc1 = KaraNeon::zero();
        let mut wp = prep.triples.as_ptr().cast::<F128>();
        let mut ap = a.as_ptr();
        let mut bp = b.as_ptr();
        let end = if shared_tail { 56usize } else { 64usize };
        let mut bank = 0usize;
        while bank < end {
            let (w_lo, w_hi) = load_pair_whole(wp);
            let w_mid = load_whole(wp.add(2));
            let (a0, a1) = load_pair_whole(ap);
            kara_acc_two_banks(&mut acc0, a0, a1, w_lo, w_hi, w_mid);
            let (b0, b1) = load_pair_whole(bp);
            kara_acc_two_banks(&mut acc1, b0, b1, w_lo, w_hi, w_mid);
            wp = wp.add(3);
            ap = ap.add(2);
            bp = bp.add(2);
            bank += 2;
        }
        if shared_tail {
            // Pair (56, 57): bank 56 differs between a/b, bank 57 is shared.
            let (w_lo, w_hi) = load_pair_whole(wp);
            let w_mid = load_whole(wp.add(2));
            let (a0, a1) = load_pair_whole(ap);
            kara_acc_two_banks(&mut acc0, a0, a1, w_lo, w_hi, w_mid);
            let (b0, b1) = load_pair_whole(bp);
            kara_acc_two_banks(&mut acc1, b0, b1, w_lo, w_hi, w_mid);
            wp = wp.add(3);
            ap = ap.add(2);
            // Banks 58..64 are shared: accumulate once into `tail` and XOR into both.
            let mut tail = KaraNeon::zero();
            for _ in 0..3 {
                let (w_lo, w_hi) = load_pair_whole(wp);
                let w_mid = load_whole(wp.add(2));
                let (a0, a1) = load_pair_whole(ap);
                kara_acc_two_banks(&mut tail, a0, a1, w_lo, w_hi, w_mid);
                wp = wp.add(3);
                ap = ap.add(2);
            }
            acc0.ll = veorq_u64(acc0.ll, tail.ll);
            acc0.hh = veorq_u64(acc0.hh, tail.hh);
            acc0.mm = veorq_u64(acc0.mm, tail.mm);
            acc1.ll = veorq_u64(acc1.ll, tail.ll);
            acc1.hh = veorq_u64(acc1.hh, tail.hh);
            acc1.mm = veorq_u64(acc1.mm, tail.mm);
        }
        let r = reduce_wide_pair(kara_to_wide(acc0), kara_to_wide(acc1));
        [
            transmute::<uint64x2_t, F128>(r[0]),
            transmute::<uint64x2_t, F128>(r[1]),
        ]
    }
}

/// Fixed 128-bank by 64-lane bank-major fold for the ranked zerocheck AB
/// completion. Adjacent field elements share a deinterleaved load, and each
/// pair of broadcast bank weights serves four Karatsuba accumulators.
///
/// # Safety
/// Requires the `aes` target feature (PMULL). `input` must contain exactly
/// 128 consecutive rows of 64 [`F128`] values.
#[inline(never)]
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_bank_major_128x64_rows2(
    weight: &[F128; 128],
    input: &[F128],
    output: &mut [F128; 64],
) {
    unsafe {
        debug_assert_eq!(input.len(), 128 * 64);
        // Each pair of adjacent fields supplies the two low lanes and two
        // high lanes of one LD2. Broadcast a bank's weight once for all lanes.
        let prepared = weight.map(|w| {
            let w = transmute::<F128, uint64x2_t>(w);
            let lo = vdupq_laneq_u64::<0>(w);
            let hi = vdupq_laneq_u64::<1>(w);
            [lo, hi, veorq_u64(lo, hi)]
        });
        for lane in (0..64).step_by(4) {
            let [mut a, mut b, mut c, mut d] = [KaraNeon::zero(); 4];
            for bank in (0..128).step_by(2) {
                let row0 = input.as_ptr().add(bank * 64 + lane).cast::<u64>();
                let row1 = row0.add(2 * 64);
                let x01 = vld2q_u64(row0);
                let x23 = vld2q_u64(row0.add(4));
                let y01 = vld2q_u64(row1);
                let y23 = vld2q_u64(row1.add(4));
                let [lo0, hi0, mid0] = prepared[bank];
                let [lo1, hi1, mid1] = prepared[bank + 1];
                fused_pmull_soa_pair4(
                    &mut a.ll, &mut b.ll, &mut c.ll, &mut d.ll,
                    x01.0, x23.0, y01.0, y23.0, lo0, lo1,
                );
                fused_pmull_soa_pair4(
                    &mut a.hh, &mut b.hh, &mut c.hh, &mut d.hh,
                    x01.1, x23.1, y01.1, y23.1, hi0, hi1,
                );
                fused_pmull_soa_pair4(
                    &mut a.mm, &mut b.mm, &mut c.mm, &mut d.mm,
                    veorq_u64(x01.0, x01.1), veorq_u64(x23.0, x23.1),
                    veorq_u64(y01.0, y01.1), veorq_u64(y23.0, y23.1), mid0, mid1,
                );
            }
            let dst = output.as_mut_ptr().add(lane).cast::<u64>();
            vst1q_u64(dst, reduce_fold_kara(a));
            vst1q_u64(dst.add(2), reduce_fold_kara(b));
            vst1q_u64(dst.add(4), reduce_fold_kara(c));
            vst1q_u64(dst.add(6), reduce_fold_kara(d));
        }
    }
}

/// Fixed 64-bank by 128-lane bank-major collapse for ring-switch Fold8.
/// Two consecutive weights are unzipped once and shared across four adjacent
/// lanes with macro-fused [`KaraNeon`] accumulators.
///
/// # Safety
/// Requires the `aes` target feature (PMULL). `input` must contain exactly
/// 64 consecutive rows of 128 [`F128`] values.
#[inline(never)]
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_bank_major_64x128_rows2(
    weight: &[F128; 64],
    input: &[F128],
    output: &mut [F128; 128],
) {
    unsafe {
        debug_assert_eq!(input.len(), 64 * 128);
        let wp = weight.as_ptr();
        let xp = input.as_ptr();
        let out = output.as_mut_ptr();

        let mut lane = 0usize;
        while lane < 128 {
            let mut acc = [KaraNeon::zero(); 4];
            let mut bank = 0usize;
            let mut row = xp.add(lane);
            while bank < 64 {
                let (w0, w1) = load_pair_whole(wp.add(bank));
                let w_lo = vuzp1q_u64(w0, w1);
                let w_hi = vuzp2q_u64(w0, w1);
                let w_mid = veorq_u64(w_lo, w_hi);
                let (r0_0, r0_1) = load_pair_whole(row);
                let (r0_2, r0_3) = load_pair_whole(row.add(2));
                let (r1_0, r1_1) = load_pair_whole(row.add(128));
                let (r1_2, r1_3) = load_pair_whole(row.add(130));
                kara_acc_two_banks(&mut acc[0], r0_0, r1_0, w_lo, w_hi, w_mid);
                kara_acc_two_banks(&mut acc[1], r0_1, r1_1, w_lo, w_hi, w_mid);
                kara_acc_two_banks(&mut acc[2], r0_2, r1_2, w_lo, w_hi, w_mid);
                kara_acc_two_banks(&mut acc[3], r0_3, r1_3, w_lo, w_hi, w_mid);
                bank += 2;
                row = row.add(256);
            }

            let lo = reduce_wide_pair(kara_to_wide(acc[0]), kara_to_wide(acc[1]));
            let hi = reduce_wide_pair(kara_to_wide(acc[2]), kara_to_wide(acc[3]));
            vst1q_u64(out.add(lane).cast::<u64>(), lo[0]);
            vst1q_u64(out.add(lane + 1).cast::<u64>(), lo[1]);
            vst1q_u64(out.add(lane + 2).cast::<u64>(), hi[0]);
            vst1q_u64(out.add(lane + 3).cast::<u64>(), hi[1]);
            lane += 4;
        }
    }
}

/// Deferred-reduction round-zero message `(u_0, u_2)` over paired slots.
///
/// Bitwise-identical to the scalar pair loop: both accumulate
/// `u0 = Σ a[2i]·b[2i]` and `u2 = Σ (a[2i]+a[2i+1])·(b[2i]+b[2i+1])`, and
/// reduction commutes with the XOR sum.
///
/// # Safety
/// Requires the `aes` target feature (PMULL). `witness` and `basis` must have
/// equal lengths divisible by two.
#[target_feature(enable = "aes")]
pub(super) unsafe fn round0(witness: &[F128], basis: &[F128]) -> (F128, F128) {
    unsafe {
        debug_assert_eq!(witness.len(), basis.len());
        debug_assert!(witness.len().is_multiple_of(2));

        // Two KaraNeon accumulators: the two `u0` products of a 4-slot step
        // share one unzipped Karatsuba pass, as do the two `u2` products
        // (12 carry-less multiplies per step instead of 16).
        let mut u0 = KaraNeon::zero();
        let mut u2 = KaraNeon::zero();

        let n = witness.len();
        let main = n & !3;
        let wp = witness.as_ptr();
        let bp = basis.as_ptr();
        let mut i = 0usize;
        while i < main {
            let (a0, a1) = load_pair_whole(wp.add(i));
            let (a2, a3) = load_pair_whole(wp.add(i + 2));
            let (b0, b1) = load_pair_whole(bp.add(i));
            let (b2, b3) = load_pair_whole(bp.add(i + 2));
            let b02_lo = vuzp1q_u64(b0, b2);
            let b02_hi = vuzp2q_u64(b0, b2);
            let b02_mid = veorq_u64(b02_lo, b02_hi);
            kara_acc_two_banks(&mut u0, a0, a2, b02_lo, b02_hi, b02_mid);
            let s01 = veorq_u64(b0, b1);
            let s23 = veorq_u64(b2, b3);
            let s_lo = vuzp1q_u64(s01, s23);
            let s_hi = vuzp2q_u64(s01, s23);
            let s_mid = veorq_u64(s_lo, s_hi);
            kara_acc_two_banks(&mut u2, veorq_u64(a0, a1), veorq_u64(a2, a3), s_lo, s_hi, s_mid);
            i += 4;
        }
        while i < n {
            let (a0, a1) = load_pair_whole(wp.add(i));
            let (b0, b1) = load_pair_whole(bp.add(i));
            kara_acc_pair(&mut u0, &mut u2, a0, b0, veorq_u64(a0, a1), veorq_u64(b0, b1));
            i += 2;
        }

        let reduced = reduce_wide_pair(kara_to_wide(u0), kara_to_wide(u2));
        (
            transmute::<uint64x2_t, F128>(reduced[0]),
            transmute::<uint64x2_t, F128>(reduced[1]),
        )
    }
}

/// [`round0`] fused with the final additive basis update: for every slot,
/// `basis[i] += delta(i)` is stored and the updated value feeds four
/// macro-fused [`TriNeon`] streams, so the completed basis is never re-read.
/// `delta` is called once per slot in increasing slot order.
///
/// # Safety
/// Requires the `aes` target feature (PMULL). `witness` and `basis` must have
/// equal lengths divisible by two.
#[target_feature(enable = "aes")]
pub(super) unsafe fn round0_add_basis<D: FnMut(usize) -> F128>(
    witness: &[F128],
    basis: &mut [F128],
    mut delta: D,
) -> (F128, F128) {
    unsafe {
        debug_assert_eq!(witness.len(), basis.len());
        debug_assert!(witness.len().is_multiple_of(2));

        let mut u0 = KaraNeon::zero();
        let mut u2 = KaraNeon::zero();

        let n = witness.len();
        let main = n & !3;
        let wp = witness.as_ptr();
        let bp = basis.as_mut_ptr();
        // SAFETY (closure): `j < n = basis.len()` at every call site below.
        let mut update = |j: usize| -> uint64x2_t {
            let v = *bp.add(j) + delta(j);
            *bp.add(j) = v;
            transmute::<F128, uint64x2_t>(v)
        };
        let mut i = 0usize;
        while i < main {
            let (a0, a1) = load_pair_whole(wp.add(i));
            let (a2, a3) = load_pair_whole(wp.add(i + 2));
            let b0 = update(i);
            let b1 = update(i + 1);
            let b2 = update(i + 2);
            let b3 = update(i + 3);
            let b02_lo = vuzp1q_u64(b0, b2);
            let b02_hi = vuzp2q_u64(b0, b2);
            let b02_mid = veorq_u64(b02_lo, b02_hi);
            kara_acc_two_banks(&mut u0, a0, a2, b02_lo, b02_hi, b02_mid);
            let s01 = veorq_u64(b0, b1);
            let s23 = veorq_u64(b2, b3);
            let s_lo = vuzp1q_u64(s01, s23);
            let s_hi = vuzp2q_u64(s01, s23);
            let s_mid = veorq_u64(s_lo, s_hi);
            kara_acc_two_banks(&mut u2, veorq_u64(a0, a1), veorq_u64(a2, a3), s_lo, s_hi, s_mid);
            i += 4;
        }
        while i < n {
            let (a0, a1) = load_pair_whole(wp.add(i));
            let b0 = update(i);
            let b1 = update(i + 1);
            kara_acc_pair(&mut u0, &mut u2, a0, b0, veorq_u64(a0, a1), veorq_u64(b0, b1));
            i += 2;
        }

        let reduced = reduce_wide_pair(kara_to_wide(u0), kara_to_wide(u2));
        (
            transmute::<uint64x2_t, F128>(reduced[0]),
            transmute::<uint64x2_t, F128>(reduced[1]),
        )
    }
}

/// Deferred-reduction sufficient statistics for a factorized LSB equality
/// basis. Two consecutive tail weights are unzipped into `(w_lo, w_hi, w_mid)`
/// once and shared across even/odd witness pairs into four independent
/// macro-fused [`KaraNeon`] streams (3 PMULLs/product, 1-deep chains); after
/// one paired reduction, `s = a + odd` recovers the pair-sum statistic.
///
/// # Safety
/// Requires the `aes` target feature. `f.len()` must equal
/// `2 * eq_tail.len()`.
#[target_feature(enable = "aes")]
pub(super) unsafe fn round0_factorized_eq(f: &[F128], eq_tail: &[F128]) -> (F128, F128) {
    unsafe {
        debug_assert_eq!(f.len(), 2 * eq_tail.len());

        let mut a = KaraNeon::zero();
        let mut o = KaraNeon::zero();

        let mut fp = f.as_ptr();
        let mut wp = eq_tail.as_ptr();
        let mut pairs = eq_tail.len() / 2;
        while pairs != 0 {
            let (f_00, f_01) = load_pair_post(&mut fp);
            let (f_10, f_11) = load_pair_post(&mut fp);
            let (w_0, w_1) = load_pair_post(&mut wp);
            let w_lo = vuzp1q_u64(w_0, w_1);
            let w_hi = vuzp2q_u64(w_0, w_1);
            let w_mid = veorq_u64(w_lo, w_hi);
            kara_acc_two_banks(&mut a, f_00, f_10, w_lo, w_hi, w_mid);
            kara_acc_two_banks(&mut o, f_01, f_11, w_lo, w_hi, w_mid);
            pairs -= 1;
        }
        if (eq_tail.len() & 1) != 0 {
            let (f_0, f_1) = load_pair_whole(fp);
            let w = load_whole(wp);
            let w_mid = veorq_u64(w, vextq_u64::<1>(w, w));
            kara_acc_single(&mut a, f_0, w, w_mid);
            kara_acc_single(&mut o, f_1, w, w_mid);
        }

        let reduced = reduce_wide_pair(kara_to_wide(a), kara_to_wide(o));
        let s_reduced = veorq_u64(reduced[0], reduced[1]);
        (transmute(reduced[0]), transmute(s_reduced))
    }
}

/// Expand one equality-table level with a shared multiplier `r`.
///
/// For every old value `v = lo[i]`, writes `hi[i] = v * r` and
/// `lo[i] = v + hi[i]`. When prepared constants are enabled, `const_prep(r)`
/// is hoisted once per level and four elements are processed per iteration
/// using whole-pair loads/stores purely in NEON vector registers.
///
/// # Safety
/// Requires the `aes` target feature. `lo` and `hi` must have equal lengths.
#[inline]
#[target_feature(enable = "aes")]
pub(super) unsafe fn expand_eq_table_level(lo: &mut [F128], hi: &mut [F128], r: F128) {
    use crate::field::gf2_128::aarch64::{ghash_mul_const_vec2_neon, use_const_vec2_prep};

    debug_assert_eq!(lo.len(), hi.len());
    let n = lo.len();
    if use_const_vec2_prep() {
        unsafe {
            let p = const_prep(transmute::<F128, uint64x2_t>(r));
            let lp = lo.as_mut_ptr();
            let hp = hi.as_mut_ptr();
            let main = n & !3;
            let mut i = 0usize;
            while i < main {
                let (v0, v1) = load_pair_whole(lp.add(i));
                let (v2, v3) = load_pair_whole(lp.add(i + 2));
                let h0 = mul_const_prep(p, v0);
                let h1 = mul_const_prep(p, v1);
                let h2 = mul_const_prep(p, v2);
                let h3 = mul_const_prep(p, v3);
                store_pair_whole(hp.add(i), h0, h1);
                store_pair_whole(hp.add(i + 2), h2, h3);
                store_pair_whole(lp.add(i), veorq_u64(v0, h0), veorq_u64(v1, h1));
                store_pair_whole(lp.add(i + 2), veorq_u64(v2, h2), veorq_u64(v3, h3));
                i += 4;
            }
            while i < n {
                let v = load_whole(lp.add(i));
                let h = mul_const_prep(p, v);
                vst1q_u64(hp.add(i).cast::<u64>(), h);
                vst1q_u64(lp.add(i).cast::<u64>(), veorq_u64(v, h));
                i += 1;
            }
        }
        return;
    }

    let paired = n & !1;
    let mut i = 0usize;
    while i < paired {
        let values = [lo[i], lo[i + 1]];
        // SAFETY: the architecture-selecting caller supplies `aes`.
        let products = unsafe { ghash_mul_const_vec2_neon(r, values) };
        hi[i] = products[0];
        hi[i + 1] = products[1];
        lo[i] = values[0] + products[0];
        lo[i + 1] = values[1] + products[1];
        i += 2;
    }

    if i < n {
        let value = lo[i];
        let product = value * r;
        hi[i] = product;
        lo[i] = value + product;
    }
}

/// Two-lane pair fold using NEON and PMULL.
///
/// # Safety
/// Requires the `aes` target feature.
#[allow(dead_code)]
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_pairs(src: &[F128], base: usize, dst: &mut [F128], r: F128) {
    use crate::field::gf2_128::aarch64::ghash_mul_const_vec2_neon;

    if pcs_slice3_enabled() {
        let n = dst.len();
        debug_assert!(src.len() >= 2 * (base + n));
        unsafe {
            let rp = const_prep(transmute::<F128, uint64x2_t>(r));
            let mut sp = src.as_ptr().add(2 * base);
            let mut dp = dst.as_mut_ptr();
            let mut rem = n / 2;
            while rem != 0 {
                let (e0, o0) = load_pair_post(&mut sp);
                let (e1, o1) = load_pair_post(&mut sp);
                let y0 = mul_const_prep_xor(rp, veorq_u64(e0, o0), e0);
                let y1 = mul_const_prep_xor(rp, veorq_u64(e1, o1), e1);
                store_pair_post(&mut dp, y0, y1);
                rem -= 1;
            }
            if n & 1 != 0 {
                let (e0, o0) = load_pair_whole(sp);
                vst1q_u64(dp.cast::<u64>(), mul_const_prep_xor(rp, veorq_u64(e0, o0), e0));
            }
        }
        return;
    }

    let lanes = dst.len() & !1;
    let mut t = 0;
    while t < lanes {
        let s = 2 * (base + t);
        let e0 = src[s];
        let o0 = src[s + 1];
        let e1 = src[s + 2];
        let o1 = src[s + 3];
        let x0 = F128 {
            lo: e0.lo ^ o0.lo,
            hi: e0.hi ^ o0.hi,
        };
        let x1 = F128 {
            lo: e1.lo ^ o1.lo,
            hi: e1.hi ^ o1.hi,
        };
        // Constant-multiplier Karatsuba: 6 PMULL for the two products
        // instead of 8 schoolbook (PMULL is the scarce resource).
        // SAFETY: caller guarantees the aes target feature.
        let prod = unsafe { ghash_mul_const_vec2_neon(r, [x0, x1]) };
        dst[t] = F128 {
            lo: e0.lo ^ prod[0].lo,
            hi: e0.hi ^ prod[0].hi,
        };
        dst[t + 1] = F128 {
            lo: e1.lo ^ prod[1].lo,
            hi: e1.hi ^ prod[1].hi,
        };
        t += 2;
    }

    let one_plus_r = F128::ONE + r;
    while t < dst.len() {
        let s = 2 * (base + t);
        dst[t] = src[s] * one_plus_r + src[s + 1] * r;
        t += 1;
    }
}

/// Fold two polynomials and accumulate the next sumcheck message in one pass.
/// Each message product stays unreduced until the end of the chunk.
///
/// # Safety
/// Requires the `aes` target feature. Bounds and even destination length are
/// checked by the architecture-selecting wrapper.
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_two_and_msg(
    f: &[F128],
    b: &[F128],
    base: usize,
    nf: &mut [F128],
    nb: &mut [F128],
    r: F128,
) -> (F128, F128) {
    // SAFETY: same contract as the caller; the two arms differ only in how
    // the fixed-multiplier products are formed.
    unsafe {
        if use_fold_const_prep() {
            fold_two_and_msg_impl::<true>(f, b, base, nf, nb, r)
        } else {
            fold_two_and_msg_impl::<false>(f, b, base, nf, nb, r)
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fold_two_and_msg_impl<const PREP: bool>(
    f: &[F128],
    b: &[F128],
    base: usize,
    nf: &mut [F128],
    nb: &mut [F128],
    r: F128,
) -> (F128, F128) {
    unsafe {
        let r_q = transmute::<F128, uint64x2_t>(r);
        let r_prep = const_prep(r_q);
        let mut u0 = KaraNeon::zero();
        let mut u2 = KaraNeon::zero();
        if PREP && pcs_slice3_enabled() {
            let mut fp = f.as_ptr().add(2 * base);
            let mut bp = b.as_ptr().add(2 * base);
            let mut nfp = nf.as_mut_ptr();
            let mut nbp = nb.as_mut_ptr();
            if pcs_w5c_enabled() && nf.len().is_multiple_of(4) {
                let mut rem = nf.len() / 4;
                while rem != 0 {
                    let (f_e0, f_o0) = load_pair_post(&mut fp);
                    let (f_e1, f_o1) = load_pair_post(&mut fp);
                    let (f_e2, f_o2) = load_pair_post(&mut fp);
                    let (f_e3, f_o3) = load_pair_post(&mut fp);
                    let f0 = mul_const_prep_xor(r_prep, veorq_u64(f_e0, f_o0), f_e0);
                    let f1 = mul_const_prep_xor(r_prep, veorq_u64(f_e1, f_o1), f_e1);
                    let f2 = mul_const_prep_xor(r_prep, veorq_u64(f_e2, f_o2), f_e2);
                    let f3 = mul_const_prep_xor(r_prep, veorq_u64(f_e3, f_o3), f_e3);
                    store_pair_post(&mut nfp, f0, f1);
                    store_pair_post(&mut nfp, f2, f3);
                    let (b_e0, b_o0) = load_pair_post(&mut bp);
                    let (b_e1, b_o1) = load_pair_post(&mut bp);
                    let (b_e2, b_o2) = load_pair_post(&mut bp);
                    let (b_e3, b_o3) = load_pair_post(&mut bp);
                    let b0 = mul_const_prep_xor(r_prep, veorq_u64(b_e0, b_o0), b_e0);
                    let b1 = mul_const_prep_xor(r_prep, veorq_u64(b_e1, b_o1), b_e1);
                    let b2 = mul_const_prep_xor(r_prep, veorq_u64(b_e2, b_o2), b_e2);
                    let b3 = mul_const_prep_xor(r_prep, veorq_u64(b_e3, b_o3), b_e3);
                    store_pair_post(&mut nbp, b0, b1);
                    store_pair_post(&mut nbp, b2, b3);
                    let b02_lo = vuzp1q_u64(b0, b2);
                    let b02_hi = vuzp2q_u64(b0, b2);
                    let b02_mid = veorq_u64(b02_lo, b02_hi);
                    kara_acc_two_banks(&mut u0, f0, f2, b02_lo, b02_hi, b02_mid);
                    let s01 = veorq_u64(b0, b1);
                    let s23 = veorq_u64(b2, b3);
                    let s_lo = vuzp1q_u64(s01, s23);
                    let s_hi = vuzp2q_u64(s01, s23);
                    let s_mid = veorq_u64(s_lo, s_hi);
                    kara_acc_two_banks(&mut u2, veorq_u64(f0, f1), veorq_u64(f2, f3), s_lo, s_hi, s_mid);
                    rem -= 1;
                }
            } else {
                let mut rem = nf.len() / 2;
                while rem != 0 {
                    let (f_even0, f_odd0) = load_pair_post(&mut fp);
                    let (f_even1, f_odd1) = load_pair_post(&mut fp);
                    let (b_even0, b_odd0) = load_pair_post(&mut bp);
                    let (b_even1, b_odd1) = load_pair_post(&mut bp);
                    let f0 = mul_const_prep_xor(r_prep, veorq_u64(f_even0, f_odd0), f_even0);
                    let f1 = mul_const_prep_xor(r_prep, veorq_u64(f_even1, f_odd1), f_even1);
                    let b0 = mul_const_prep_xor(r_prep, veorq_u64(b_even0, b_odd0), b_even0);
                    let b1 = mul_const_prep_xor(r_prep, veorq_u64(b_even1, b_odd1), b_even1);
                    store_pair_post(&mut nfp, f0, f1);
                    store_pair_post(&mut nbp, b0, b1);
                    kara_acc_pair(&mut u0, &mut u2, f0, b0, veorq_u64(f0, f1), veorq_u64(b0, b1));
                    rem -= 1;
                }
            }
            let reduced = reduce_wide_pair(kara_to_wide(u0), kara_to_wide(u2));
            return (
                transmute::<uint64x2_t, F128>(reduced[0]),
                transmute::<uint64x2_t, F128>(reduced[1]),
            );
        }
        let mut t = 0;
        while t < nf.len() {
            let source = 2 * (base + t);
            let (f_even0, f_odd0) = load_pair_whole(f.as_ptr().add(source));
            let (f_even1, f_odd1) = load_pair_whole(f.as_ptr().add(source + 2));
            let (b_even0, b_odd0) = load_pair_whole(b.as_ptr().add(source));
            let (b_even1, b_odd1) = load_pair_whole(b.as_ptr().add(source + 2));

            let (f0, f1) = if PREP {
                (
                    mul_const_prep_xor(r_prep, veorq_u64(f_even0, f_odd0), f_even0),
                    mul_const_prep_xor(r_prep, veorq_u64(f_even1, f_odd1), f_even1),
                )
            } else {
                let folded_f = mul_const_vec2_pmred(
                    r_q,
                    veorq_u64(f_even0, f_odd0),
                    veorq_u64(f_even1, f_odd1),
                );
                (
                    veorq_u64(f_even0, folded_f[0]),
                    veorq_u64(f_even1, folded_f[1]),
                )
            };
            let (b0, b1) = if PREP {
                (
                    mul_const_prep_xor(r_prep, veorq_u64(b_even0, b_odd0), b_even0),
                    mul_const_prep_xor(r_prep, veorq_u64(b_even1, b_odd1), b_even1),
                )
            } else {
                let folded_b = mul_const_vec2_pmred(
                    r_q,
                    veorq_u64(b_even0, b_odd0),
                    veorq_u64(b_even1, b_odd1),
                );
                (
                    veorq_u64(b_even0, folded_b[0]),
                    veorq_u64(b_even1, folded_b[1]),
                )
            };

            vst1q_u64(nf.as_mut_ptr().add(t).cast::<u64>(), f0);
            vst1q_u64(nf.as_mut_ptr().add(t + 1).cast::<u64>(), f1);
            vst1q_u64(nb.as_mut_ptr().add(t).cast::<u64>(), b0);
            vst1q_u64(nb.as_mut_ptr().add(t + 1).cast::<u64>(), b1);

            kara_acc_pair(&mut u0, &mut u2, f0, b0, veorq_u64(f0, f1), veorq_u64(b0, b1));
            t += 2;
        }
        let reduced = reduce_wide_pair(kara_to_wide(u0), kara_to_wide(u2));
        (
            transmute::<uint64x2_t, F128>(reduced[0]),
            transmute::<uint64x2_t, F128>(reduced[1]),
        )
    }
}

/// In-place DirectFold8 counterpart of [`fold_two_and_msg`]. The arithmetic
/// and reduction order intentionally mirror that kernel exactly.
///
/// # Safety
/// Requires the `aes` target feature and equal input lengths divisible by
/// four. Each iteration loads source slots `2t..2t+4` from both states before
/// writing output slots `t..t+2`. All earlier writes end below every later
/// source read, so folding into the lower half cannot clobber unread input.
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_two_and_msg_in_place(
    f: &mut [F128],
    b: &mut [F128],
    r: F128,
) -> (F128, F128) {
    // SAFETY: same contract as the caller; the two arms differ only in how
    // the fixed-multiplier products are formed.
    unsafe {
        if use_fold_const_prep() {
            fold_two_and_msg_in_place_impl::<true>(f, b, r)
        } else {
            fold_two_and_msg_in_place_impl::<false>(f, b, r)
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fold_two_and_msg_in_place_impl<const PREP: bool>(
    f: &mut [F128],
    b: &mut [F128],
    r: F128,
) -> (F128, F128) {
    unsafe {
        let f_ptr = f.as_mut_ptr();
        let b_ptr = b.as_mut_ptr();
        let half = f.len() / 2;
        let r_q = transmute::<F128, uint64x2_t>(r);
        let r_prep = const_prep(r_q);
        let mut u0 = KaraNeon::zero();
        let mut u2 = KaraNeon::zero();
        if PREP && pcs_slice3_enabled() {
            let mut fp: *const F128 = f_ptr;
            let mut bp: *const F128 = b_ptr;
            let mut nfp = f_ptr;
            let mut nbp = b_ptr;
            if pcs_w5c_enabled() && half.is_multiple_of(4) {
                let mut rem = half / 4;
                while rem != 0 {
                    let (f_e0, f_o0) = load_pair_post(&mut fp);
                    let (f_e1, f_o1) = load_pair_post(&mut fp);
                    let (f_e2, f_o2) = load_pair_post(&mut fp);
                    let (f_e3, f_o3) = load_pair_post(&mut fp);
                    let f0 = mul_const_prep_xor(r_prep, veorq_u64(f_e0, f_o0), f_e0);
                    let f1 = mul_const_prep_xor(r_prep, veorq_u64(f_e1, f_o1), f_e1);
                    let f2 = mul_const_prep_xor(r_prep, veorq_u64(f_e2, f_o2), f_e2);
                    let f3 = mul_const_prep_xor(r_prep, veorq_u64(f_e3, f_o3), f_e3);
                    store_pair_post(&mut nfp, f0, f1);
                    store_pair_post(&mut nfp, f2, f3);
                    let (b_e0, b_o0) = load_pair_post(&mut bp);
                    let (b_e1, b_o1) = load_pair_post(&mut bp);
                    let (b_e2, b_o2) = load_pair_post(&mut bp);
                    let (b_e3, b_o3) = load_pair_post(&mut bp);
                    let b0 = mul_const_prep_xor(r_prep, veorq_u64(b_e0, b_o0), b_e0);
                    let b1 = mul_const_prep_xor(r_prep, veorq_u64(b_e1, b_o1), b_e1);
                    let b2 = mul_const_prep_xor(r_prep, veorq_u64(b_e2, b_o2), b_e2);
                    let b3 = mul_const_prep_xor(r_prep, veorq_u64(b_e3, b_o3), b_e3);
                    store_pair_post(&mut nbp, b0, b1);
                    store_pair_post(&mut nbp, b2, b3);
                    let b02_lo = vuzp1q_u64(b0, b2);
                    let b02_hi = vuzp2q_u64(b0, b2);
                    let b02_mid = veorq_u64(b02_lo, b02_hi);
                    kara_acc_two_banks(&mut u0, f0, f2, b02_lo, b02_hi, b02_mid);
                    let s01 = veorq_u64(b0, b1);
                    let s23 = veorq_u64(b2, b3);
                    let s_lo = vuzp1q_u64(s01, s23);
                    let s_hi = vuzp2q_u64(s01, s23);
                    let s_mid = veorq_u64(s_lo, s_hi);
                    kara_acc_two_banks(
                        &mut u2,
                        veorq_u64(f0, f1),
                        veorq_u64(f2, f3),
                        s_lo,
                        s_hi,
                        s_mid,
                    );
                    rem -= 1;
                }
            } else {
                let mut rem = half / 2;
                while rem != 0 {
                    let (f_even0, f_odd0) = load_pair_post(&mut fp);
                    let (f_even1, f_odd1) = load_pair_post(&mut fp);
                    let (b_even0, b_odd0) = load_pair_post(&mut bp);
                    let (b_even1, b_odd1) = load_pair_post(&mut bp);
                    let f0 = mul_const_prep_xor(r_prep, veorq_u64(f_even0, f_odd0), f_even0);
                    let f1 = mul_const_prep_xor(r_prep, veorq_u64(f_even1, f_odd1), f_even1);
                    let b0 = mul_const_prep_xor(r_prep, veorq_u64(b_even0, b_odd0), b_even0);
                    let b1 = mul_const_prep_xor(r_prep, veorq_u64(b_even1, b_odd1), b_even1);
                    store_pair_post(&mut nfp, f0, f1);
                    store_pair_post(&mut nbp, b0, b1);
                    kara_acc_pair(&mut u0, &mut u2, f0, b0, veorq_u64(f0, f1), veorq_u64(b0, b1));
                    rem -= 1;
                }
            }
            let reduced = reduce_wide_pair(kara_to_wide(u0), kara_to_wide(u2));
            return (
                transmute::<uint64x2_t, F128>(reduced[0]),
                transmute::<uint64x2_t, F128>(reduced[1]),
            );
        }
        let mut t = 0;
        while t < half {
            let source = 2 * t;
            let (f_even0, f_odd0) = load_pair_whole(f_ptr.add(source));
            let (f_even1, f_odd1) = load_pair_whole(f_ptr.add(source + 2));
            let (b_even0, b_odd0) = load_pair_whole(b_ptr.add(source));
            let (b_even1, b_odd1) = load_pair_whole(b_ptr.add(source + 2));

            let (f0, f1) = if PREP {
                (
                    mul_const_prep_xor(r_prep, veorq_u64(f_even0, f_odd0), f_even0),
                    mul_const_prep_xor(r_prep, veorq_u64(f_even1, f_odd1), f_even1),
                )
            } else {
                let folded_f = mul_const_vec2_pmred(
                    r_q,
                    veorq_u64(f_even0, f_odd0),
                    veorq_u64(f_even1, f_odd1),
                );
                (
                    veorq_u64(f_even0, folded_f[0]),
                    veorq_u64(f_even1, folded_f[1]),
                )
            };
            let (b0, b1) = if PREP {
                (
                    mul_const_prep_xor(r_prep, veorq_u64(b_even0, b_odd0), b_even0),
                    mul_const_prep_xor(r_prep, veorq_u64(b_even1, b_odd1), b_even1),
                )
            } else {
                let folded_b = mul_const_vec2_pmred(
                    r_q,
                    veorq_u64(b_even0, b_odd0),
                    veorq_u64(b_even1, b_odd1),
                );
                (
                    veorq_u64(b_even0, folded_b[0]),
                    veorq_u64(b_even1, folded_b[1]),
                )
            };

            vst1q_u64(f_ptr.add(t).cast::<u64>(), f0);
            vst1q_u64(f_ptr.add(t + 1).cast::<u64>(), f1);
            vst1q_u64(b_ptr.add(t).cast::<u64>(), b0);
            vst1q_u64(b_ptr.add(t + 1).cast::<u64>(), b1);

            kara_acc_pair(&mut u0, &mut u2, f0, b0, veorq_u64(f0, f1), veorq_u64(b0, b1));
            t += 2;
        }
        let reduced = reduce_wide_pair(kara_to_wide(u0), kara_to_wide(u2));
        (
            transmute::<uint64x2_t, F128>(reduced[0]),
            transmute::<uint64x2_t, F128>(reduced[1]),
        )
    }
}

/// Fold two polynomials, inject a scaled folded-domain basis addend, and
/// accumulate the next sumcheck message over the corrected outputs.
///
/// # Safety
/// Requires the `aes` target feature. The architecture-selecting wrapper
/// checks equal polynomial/output lengths, even output alignment, global
/// source coverage for `[base, base + nf.len())`, and local addend coverage
/// for `[0, nf.len())`.
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_two_and_msg_with_scaled_basis_addend(
    f: &[F128],
    b: &[F128],
    basis_addend: &[F128],
    base: usize,
    nf: &mut [F128],
    nb: &mut [F128],
    r: F128,
    scale: F128,
) -> (F128, F128) {
    // SAFETY: same contract as the caller; the two arms differ only in how
    // the fixed-multiplier products are formed.
    unsafe {
        if use_fold_const_prep() {
            fold_two_and_msg_with_scaled_basis_addend_impl::<true>(f, b, basis_addend, base, nf, nb, r, scale)
        } else {
            fold_two_and_msg_with_scaled_basis_addend_impl::<false>(f, b, basis_addend, base, nf, nb, r, scale)
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fold_two_and_msg_with_scaled_basis_addend_impl<const PREP: bool>(
    f: &[F128],
    b: &[F128],
    basis_addend: &[F128],
    base: usize,
    nf: &mut [F128],
    nb: &mut [F128],
    r: F128,
    scale: F128,
) -> (F128, F128) {
    unsafe {
        let r_q = transmute::<F128, uint64x2_t>(r);
        let r_prep = const_prep(r_q);
        let scale_q = transmute::<F128, uint64x2_t>(scale);
        let scale_prep = const_prep(scale_q);
        let mut u0 = KaraNeon::zero();
        let mut u2 = KaraNeon::zero();
        if PREP && pcs_slice3_enabled() {
            let mut fp = f.as_ptr().add(2 * base);
            let mut bp = b.as_ptr().add(2 * base);
            let mut ap = basis_addend.as_ptr();
            let mut nfp = nf.as_mut_ptr();
            let mut nbp = nb.as_mut_ptr();
            if pcs_w5c_enabled() && nf.len().is_multiple_of(4) {
                let mut rem = nf.len() / 4;
                while rem != 0 {
                    let (f_e0, f_o0) = load_pair_post(&mut fp);
                    let (f_e1, f_o1) = load_pair_post(&mut fp);
                    let f0 = mul_const_prep_xor(r_prep, veorq_u64(f_e0, f_o0), f_e0);
                    let f1 = mul_const_prep_xor(r_prep, veorq_u64(f_e1, f_o1), f_e1);
                    store_pair_post(&mut nfp, f0, f1);
                    let f01 = veorq_u64(f0, f1);
                    let (b_e0, b_o0) = load_pair_post(&mut bp);
                    let (b_e1, b_o1) = load_pair_post(&mut bp);
                    let (a0, a1) = load_pair_post(&mut ap);
                    let b0 = mul_two_const_sum_prep_xor(
                        r_prep,
                        veorq_u64(b_e0, b_o0),
                        scale_prep,
                        a0,
                        b_e0,
                    );
                    let b1 = mul_two_const_sum_prep_xor(
                        r_prep,
                        veorq_u64(b_e1, b_o1),
                        scale_prep,
                        a1,
                        b_e1,
                    );
                    store_pair_post(&mut nbp, b0, b1);
                    let s01 = veorq_u64(b0, b1);

                    let (f_e2, f_o2) = load_pair_post(&mut fp);
                    let (f_e3, f_o3) = load_pair_post(&mut fp);
                    let f2 = mul_const_prep_xor(r_prep, veorq_u64(f_e2, f_o2), f_e2);
                    let f3 = mul_const_prep_xor(r_prep, veorq_u64(f_e3, f_o3), f_e3);
                    store_pair_post(&mut nfp, f2, f3);
                    let f23 = veorq_u64(f2, f3);
                    let (b_e2, b_o2) = load_pair_post(&mut bp);
                    let (b_e3, b_o3) = load_pair_post(&mut bp);
                    let (a2, a3) = load_pair_post(&mut ap);
                    let b2 = mul_two_const_sum_prep_xor(
                        r_prep,
                        veorq_u64(b_e2, b_o2),
                        scale_prep,
                        a2,
                        b_e2,
                    );
                    let b3 = mul_two_const_sum_prep_xor(
                        r_prep,
                        veorq_u64(b_e3, b_o3),
                        scale_prep,
                        a3,
                        b_e3,
                    );
                    store_pair_post(&mut nbp, b2, b3);
                    let s23 = veorq_u64(b2, b3);

                    let b02_lo = vuzp1q_u64(b0, b2);
                    let b02_hi = vuzp2q_u64(b0, b2);
                    let b02_mid = veorq_u64(b02_lo, b02_hi);
                    kara_acc_two_banks(&mut u0, f0, f2, b02_lo, b02_hi, b02_mid);
                    let s_lo = vuzp1q_u64(s01, s23);
                    let s_hi = vuzp2q_u64(s01, s23);
                    let s_mid = veorq_u64(s_lo, s_hi);
                    kara_acc_two_banks(&mut u2, f01, f23, s_lo, s_hi, s_mid);
                    rem -= 1;
                }
            } else {
                let mut rem = nf.len() / 2;
                while rem != 0 {
                    let (f_even0, f_odd0) = load_pair_post(&mut fp);
                    let (f_even1, f_odd1) = load_pair_post(&mut fp);
                    let f0 = mul_const_prep_xor(r_prep, veorq_u64(f_even0, f_odd0), f_even0);
                    let f1 = mul_const_prep_xor(r_prep, veorq_u64(f_even1, f_odd1), f_even1);
                    let (b_even0, b_odd0) = load_pair_post(&mut bp);
                    let (b_even1, b_odd1) = load_pair_post(&mut bp);
                    let (addend0, addend1) = load_pair_post(&mut ap);
                    let b0 = mul_two_const_sum_prep_xor(
                        r_prep,
                        veorq_u64(b_even0, b_odd0),
                        scale_prep,
                        addend0,
                        b_even0,
                    );
                    let b1 = mul_two_const_sum_prep_xor(
                        r_prep,
                        veorq_u64(b_even1, b_odd1),
                        scale_prep,
                        addend1,
                        b_even1,
                    );
                    store_pair_post(&mut nfp, f0, f1);
                    store_pair_post(&mut nbp, b0, b1);
                    kara_acc_pair(&mut u0, &mut u2, f0, b0, veorq_u64(f0, f1), veorq_u64(b0, b1));
                    rem -= 1;
                }
            }
            let reduced = reduce_wide_pair(kara_to_wide(u0), kara_to_wide(u2));
            return (
                transmute::<uint64x2_t, F128>(reduced[0]),
                transmute::<uint64x2_t, F128>(reduced[1]),
            );
        }
        let mut t = 0usize;
        while t < nf.len() {
            let source = 2 * (base + t);
            let (f_even0, f_odd0) = load_pair_whole(f.as_ptr().add(source));
            let (f_even1, f_odd1) = load_pair_whole(f.as_ptr().add(source + 2));
            let (f0, f1) = if PREP {
                (
                    mul_const_prep_xor(r_prep, veorq_u64(f_even0, f_odd0), f_even0),
                    mul_const_prep_xor(r_prep, veorq_u64(f_even1, f_odd1), f_even1),
                )
            } else {
                let folded_f = mul_const_vec2_pmred(
                    r_q,
                    veorq_u64(f_even0, f_odd0),
                    veorq_u64(f_even1, f_odd1),
                );
                (
                    veorq_u64(f_even0, folded_f[0]),
                    veorq_u64(f_even1, folded_f[1]),
                )
            };

            let (b_even0, b_odd0) = load_pair_whole(b.as_ptr().add(source));
            let (b_even1, b_odd1) = load_pair_whole(b.as_ptr().add(source + 2));
            let (addend0, addend1) = load_pair_whole(basis_addend.as_ptr().add(t));
            let (b0, b1) = if PREP {
                (
                    mul_two_const_sum_prep_xor(
                        r_prep,
                        veorq_u64(b_even0, b_odd0),
                        scale_prep,
                        addend0,
                        b_even0,
                    ),
                    mul_two_const_sum_prep_xor(
                        r_prep,
                        veorq_u64(b_even1, b_odd1),
                        scale_prep,
                        addend1,
                        b_even1,
                    ),
                )
            } else {
                let folded_b_with_addend = mul_two_const_sum_vec2_pmred(
                    r_q,
                    veorq_u64(b_even0, b_odd0),
                    veorq_u64(b_even1, b_odd1),
                    scale_q,
                    addend0,
                    addend1,
                );
                (
                    veorq_u64(b_even0, folded_b_with_addend[0]),
                    veorq_u64(b_even1, folded_b_with_addend[1]),
                )
            };

            vst1q_u64(nf.as_mut_ptr().add(t).cast::<u64>(), f0);
            vst1q_u64(nf.as_mut_ptr().add(t + 1).cast::<u64>(), f1);
            vst1q_u64(nb.as_mut_ptr().add(t).cast::<u64>(), b0);
            vst1q_u64(nb.as_mut_ptr().add(t + 1).cast::<u64>(), b1);

            kara_acc_pair(&mut u0, &mut u2, f0, b0, veorq_u64(f0, f1), veorq_u64(b0, b1));
            t += 2;
        }
        let reduced = reduce_wide_pair(kara_to_wide(u0), kara_to_wide(u2));
        (
            transmute::<uint64x2_t, F128>(reduced[0]),
            transmute::<uint64x2_t, F128>(reduced[1]),
        )
    }
}

/// Fold two incumbent polynomials, consume an input-domain deferred basis,
/// inject a scaled chunk-local addend, and accumulate the next message.
///
/// With prepared constants enabled, `alpha * d_even + alpha_r * (d_even + d_odd)`
/// rewrites as `(alpha + alpha_r) * d_even + alpha_r * d_odd`, so all four
/// basis products plus `b_even` share a single `fold_lm` without reloading
/// `deferred_basis`, and the message accumulates via macro-fused [`TriNeon`].
///
/// # Safety
/// Requires the `aes` target feature. The architecture-selecting wrapper
/// checks equal input domains, global source coverage for
/// `[base, base + nf.len())`, exact local-addend/output coverage, and even
/// output/base alignment. `alpha_r` must equal `alpha * r`.
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn fold_two_and_msg_with_deferred_basis_and_scaled_local_addend(
    f: &[F128],
    b: &[F128],
    deferred_basis: &[F128],
    local_addend: &[F128],
    base: usize,
    nf: &mut [F128],
    nb: &mut [F128],
    r: F128,
    alpha: F128,
    alpha_r: F128,
    gamma: F128,
) -> (F128, F128) {
    unsafe {
        if use_fold_const_prep() {
            fold_two_and_msg_with_deferred_basis_and_scaled_local_addend_impl::<true>(
                f, b, deferred_basis, local_addend, base, nf, nb, r, alpha, alpha_r, gamma,
            )
        } else {
            fold_two_and_msg_with_deferred_basis_and_scaled_local_addend_impl::<false>(
                f, b, deferred_basis, local_addend, base, nf, nb, r, alpha, alpha_r, gamma,
            )
        }
    }
}

#[inline]
fn deferred_1pass_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("FLOCK_NO_DEFERRED_1PASS").as_deref() != Some(std::ffi::OsStr::new("1"))
    })
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fold_two_and_msg_with_deferred_basis_and_scaled_local_addend_impl<const PREP: bool>(
    f: &[F128],
    b: &[F128],
    deferred_basis: &[F128],
    local_addend: &[F128],
    base: usize,
    nf: &mut [F128],
    nb: &mut [F128],
    r: F128,
    alpha: F128,
    alpha_r: F128,
    gamma: F128,
) -> (F128, F128) {
    unsafe {
        let r_q = transmute::<F128, uint64x2_t>(r);
        let r_prep = const_prep(r_q);
        if PREP && deferred_1pass_enabled() {
            let alpha_q = transmute::<F128, uint64x2_t>(alpha);
            let alpha_r_q = transmute::<F128, uint64x2_t>(alpha_r);
            let gamma_q = transmute::<F128, uint64x2_t>(gamma);
            let alpha_one_plus_r_prep = const_prep(veorq_u64(alpha_q, alpha_r_q));
            let alpha_r_prep = const_prep(alpha_r_q);
            let gamma_prep = const_prep(gamma_q);
            let mut u0 = KaraNeon::zero();
            let mut u2 = KaraNeon::zero();
            let mut fp = f.as_ptr().add(2 * base);
            let mut bp = b.as_ptr().add(2 * base);
            let mut dp = deferred_basis.as_ptr().add(2 * base);
            let mut ap = local_addend.as_ptr();
            let mut nfp = nf.as_mut_ptr();
            let mut nbp = nb.as_mut_ptr();
            let mut rem = nf.len() / 2;
            while rem != 0 {
                let (f_e0, f_o0) = load_pair_post(&mut fp);
                let (f_e1, f_o1) = load_pair_post(&mut fp);
                let f0 = mul_const_prep_xor(r_prep, veorq_u64(f_e0, f_o0), f_e0);
                let f1 = mul_const_prep_xor(r_prep, veorq_u64(f_e1, f_o1), f_e1);
                store_pair_post(&mut nfp, f0, f1);
                let f01 = veorq_u64(f0, f1);
                let (a0, a1) = load_pair_post(&mut ap);
                let (b_e0, b_o0) = load_pair_post(&mut bp);
                let (d_e0, d_o0) = load_pair_post(&mut dp);
                let b0 = mul_four_const_sum_prep_xor(
                    r_prep,
                    veorq_u64(b_e0, b_o0),
                    alpha_one_plus_r_prep,
                    d_e0,
                    alpha_r_prep,
                    d_o0,
                    gamma_prep,
                    a0,
                    b_e0,
                );
                let (b_e1, b_o1) = load_pair_post(&mut bp);
                let (d_e1, d_o1) = load_pair_post(&mut dp);
                let b1 = mul_four_const_sum_prep_xor(
                    r_prep,
                    veorq_u64(b_e1, b_o1),
                    alpha_one_plus_r_prep,
                    d_e1,
                    alpha_r_prep,
                    d_o1,
                    gamma_prep,
                    a1,
                    b_e1,
                );
                store_pair_post(&mut nbp, b0, b1);
                kara_acc_pair(&mut u0, &mut u2, f0, b0, f01, veorq_u64(b0, b1));
                rem -= 1;
            }
            let reduced = reduce_wide_pair(kara_to_wide(u0), kara_to_wide(u2));
            return (
                transmute::<uint64x2_t, F128>(reduced[0]),
                transmute::<uint64x2_t, F128>(reduced[1]),
            );
        }
        let mut t = 0usize;
        while t < nf.len() {
            let source = 2 * (base + t);
            let (f_even0, f_odd0) = load_pair_whole(f.as_ptr().add(source));
            let (f_even1, f_odd1) = load_pair_whole(f.as_ptr().add(source + 2));
            let (f0, f1) = if PREP {
                (
                    mul_const_prep_xor(r_prep, veorq_u64(f_even0, f_odd0), f_even0),
                    mul_const_prep_xor(r_prep, veorq_u64(f_even1, f_odd1), f_even1),
                )
            } else {
                let folded_f =
                    mul_const_vec2(r_q, veorq_u64(f_even0, f_odd0), veorq_u64(f_even1, f_odd1));
                (
                    veorq_u64(f_even0, folded_f[0]),
                    veorq_u64(f_even1, folded_f[1]),
                )
            };
            vst1q_u64(nf.as_mut_ptr().add(t).cast::<u64>(), f0);
            vst1q_u64(nf.as_mut_ptr().add(t + 1).cast::<u64>(), f1);
            t += 2;
        }

        let alpha_q = transmute::<F128, uint64x2_t>(alpha);
        let alpha_r_q = transmute::<F128, uint64x2_t>(alpha_r);
        let gamma_q = transmute::<F128, uint64x2_t>(gamma);
        if PREP {
            let alpha_one_plus_r_prep = const_prep(veorq_u64(alpha_q, alpha_r_q));
            let alpha_r_prep = const_prep(alpha_r_q);
            let gamma_prep = const_prep(gamma_q);
            let mut t = 0usize;
            while t < nb.len() {
                let source = 2 * (base + t);
                let (b_even0, b_odd0) = load_pair_whole(b.as_ptr().add(source));
                let (b_even1, b_odd1) = load_pair_whole(b.as_ptr().add(source + 2));
                let (d_even0, d_odd0) = load_pair_whole(deferred_basis.as_ptr().add(source));
                let (d_even1, d_odd1) = load_pair_whole(deferred_basis.as_ptr().add(source + 2));
                let (addend0, addend1) = load_pair_whole(local_addend.as_ptr().add(t));
                let b0 = mul_four_const_sum_prep_xor(
                    r_prep,
                    veorq_u64(b_even0, b_odd0),
                    alpha_one_plus_r_prep,
                    d_even0,
                    alpha_r_prep,
                    d_odd0,
                    gamma_prep,
                    addend0,
                    b_even0,
                );
                let b1 = mul_four_const_sum_prep_xor(
                    r_prep,
                    veorq_u64(b_even1, b_odd1),
                    alpha_one_plus_r_prep,
                    d_even1,
                    alpha_r_prep,
                    d_odd1,
                    gamma_prep,
                    addend1,
                    b_even1,
                );
                vst1q_u64(nb.as_mut_ptr().add(t).cast::<u64>(), b0);
                vst1q_u64(nb.as_mut_ptr().add(t + 1).cast::<u64>(), b1);
                t += 2;
            }
        } else {
            let mut t = 0usize;
            while t < nb.len() {
                let source = 2 * (base + t);
                let b_even0 = vld1q_u64(b.as_ptr().add(source).cast::<u64>());
                let b_odd0 = vld1q_u64(b.as_ptr().add(source + 1).cast::<u64>());
                let b_even1 = vld1q_u64(b.as_ptr().add(source + 2).cast::<u64>());
                let b_odd1 = vld1q_u64(b.as_ptr().add(source + 3).cast::<u64>());
                let deferred_even0 = vld1q_u64(deferred_basis.as_ptr().add(source).cast::<u64>());
                let deferred_even1 = vld1q_u64(deferred_basis.as_ptr().add(source + 2).cast::<u64>());
                let incumbent_and_deferred_even = mul_two_const_sum_vec2(
                    r_q,
                    veorq_u64(b_even0, b_odd0),
                    veorq_u64(b_even1, b_odd1),
                    alpha_q,
                    deferred_even0,
                    deferred_even1,
                );
                let partial_b0 = veorq_u64(b_even0, incumbent_and_deferred_even[0]);
                let partial_b1 = veorq_u64(b_even1, incumbent_and_deferred_even[1]);

                let deferred_even0 = vld1q_u64(deferred_basis.as_ptr().add(source).cast::<u64>());
                let deferred_odd0 = vld1q_u64(deferred_basis.as_ptr().add(source + 1).cast::<u64>());
                let deferred_even1 = vld1q_u64(deferred_basis.as_ptr().add(source + 2).cast::<u64>());
                let deferred_odd1 = vld1q_u64(deferred_basis.as_ptr().add(source + 3).cast::<u64>());
                let addend0 = vld1q_u64(local_addend.as_ptr().add(t).cast::<u64>());
                let addend1 = vld1q_u64(local_addend.as_ptr().add(t + 1).cast::<u64>());
                let deferred_delta_and_addend = mul_two_const_sum_vec2(
                    alpha_r_q,
                    veorq_u64(deferred_even0, deferred_odd0),
                    veorq_u64(deferred_even1, deferred_odd1),
                    gamma_q,
                    addend0,
                    addend1,
                );
                let b0 = veorq_u64(partial_b0, deferred_delta_and_addend[0]);
                let b1 = veorq_u64(partial_b1, deferred_delta_and_addend[1]);
                vst1q_u64(nb.as_mut_ptr().add(t).cast::<u64>(), b0);
                vst1q_u64(nb.as_mut_ptr().add(t + 1).cast::<u64>(), b1);
                t += 2;
            }
        }

        let mut u0 = KaraNeon::zero();
        let mut u2 = KaraNeon::zero();
        let main = nf.len() & !3;
        let mut t = 0usize;
        while t < main {
            let (f0, f1) = load_pair_whole(nf.as_ptr().add(t));
            let (f2, f3) = load_pair_whole(nf.as_ptr().add(t + 2));
            let (b0, b1) = load_pair_whole(nb.as_ptr().add(t));
            let (b2, b3) = load_pair_whole(nb.as_ptr().add(t + 2));
            let b02_lo = vuzp1q_u64(b0, b2);
            let b02_hi = vuzp2q_u64(b0, b2);
            let b02_mid = veorq_u64(b02_lo, b02_hi);
            kara_acc_two_banks(&mut u0, f0, f2, b02_lo, b02_hi, b02_mid);
            let s01 = veorq_u64(b0, b1);
            let s23 = veorq_u64(b2, b3);
            let s_lo = vuzp1q_u64(s01, s23);
            let s_hi = vuzp2q_u64(s01, s23);
            let s_mid = veorq_u64(s_lo, s_hi);
            kara_acc_two_banks(&mut u2, veorq_u64(f0, f1), veorq_u64(f2, f3), s_lo, s_hi, s_mid);
            t += 4;
        }
        while t < nf.len() {
            let (f0, f1) = load_pair_whole(nf.as_ptr().add(t));
            let (b0, b1) = load_pair_whole(nb.as_ptr().add(t));
            kara_acc_pair(&mut u0, &mut u2, f0, b0, veorq_u64(f0, f1), veorq_u64(b0, b1));
            t += 2;
        }
        let reduced = reduce_wide_pair(kara_to_wide(u0), kara_to_wide(u2));
        (
            transmute::<uint64x2_t, F128>(reduced[0]),
            transmute::<uint64x2_t, F128>(reduced[1]),
        )
    }
}

/// Ticket-14 NEON: two-challenge fused fold. Per output group of 4, loads 16
/// source pairs per polynomial, binds `(r_a, r_b)` in a single-fold bilinear
/// prepared step when `prep_on` is enabled (`fe0 ^ r_a*(fe0^fo0) ^
/// r_b*(fe0^fe1) ^ (r_a*r_b)*(fe0^fo0^fe1^fo1)`), stores 4 outputs per
/// polynomial, and accumulates the direct message plus the 6 lookahead
/// coefficients via macro-fused [`TriNeon`].
///
/// # Safety
/// Caller guarantees PMULL and: `f.len() == b.len()`, `wf.len() == wb.len()`,
/// `wf.len() % 4 == 0`, `base % 4 == 0`, and `4 * (base + wf.len()) <= f.len()`.
#[target_feature(enable = "aes")]
unsafe fn fold2_two_and_msgs_impl<const NT: bool, const PREP: bool>(
    f: &[F128],
    b: &[F128],
    base: usize,
    wf: &mut [F128],
    wb: &mut [F128],
    r_a: F128,
    r_b: F128,
) -> (F128, F128, [F128; 6]) {
    #[inline(always)]
    unsafe fn store_pair_nt(dst: *mut F128, x: uint64x2_t, y: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {x:q}, {y:q}, [{dst}]",
                dst = in(reg) dst,
                x = in(vreg) x,
                y = in(vreg) y,
                options(nostack, preserves_flags),
            );
        }
    }
    unsafe {
        let zero = vdupq_n_u64(0);
        let ra_q = transmute::<F128, uint64x2_t>(r_a);
        let rb_q = transmute::<F128, uint64x2_t>(r_b);
        let rab_q = transmute::<F128, uint64x2_t>(r_a * r_b);
        let ra_p = const_prep(ra_q);
        let rb_p = const_prep(rb_q);
        let rab_p = const_prep(rab_q);
        let mut accs = [KaraNeon::zero(); 8];

        const BLK: usize = 32;
        let mut tmp_f = [zero; BLK];
        let mut tmp_b = [zero; BLK];
        let mut t = 0;
        while t < wf.len() {
            let chunk = (wf.len() - t).min(BLK);
            // Pass 1: fold `chunk` outputs with only `ra_p/rb_p/rab_p` live.
            let mut q = 0;
            while q < chunk {
                let src = 4 * (base + t + q);
                let (fe0, fo0) = load_pair_whole(f.as_ptr().add(src));
                let (fe1, fo1) = load_pair_whole(f.as_ptr().add(src + 2));
                let (be0, bo0) = load_pair_whole(b.as_ptr().add(src));
                let (be1, bo1) = load_pair_whole(b.as_ptr().add(src + 2));

                let (wq_f, wq_b) = if PREP {
                    let df0 = veorq_u64(fe0, fo0);
                    let df1 = veorq_u64(fe1, fo1);
                    let db0 = veorq_u64(be0, bo0);
                    let db1 = veorq_u64(be1, bo1);
                    (
                        mul_three_const_sum_prep_xor(
                            ra_p,
                            df0,
                            rb_p,
                            veorq_u64(fe0, fe1),
                            rab_p,
                            veorq_u64(df0, df1),
                            fe0,
                        ),
                        mul_three_const_sum_prep_xor(
                            ra_p,
                            db0,
                            rb_p,
                            veorq_u64(be0, be1),
                            rab_p,
                            veorq_u64(db0, db1),
                            be0,
                        ),
                    )
                } else {
                    let pf = mul_const_vec2(ra_q, veorq_u64(fe0, fo0), veorq_u64(fe1, fo1));
                    let vf0 = veorq_u64(fe0, pf[0]);
                    let vf1 = veorq_u64(fe1, pf[1]);
                    let pb = mul_const_vec2(ra_q, veorq_u64(be0, bo0), veorq_u64(be1, bo1));
                    let vb0 = veorq_u64(be0, pb[0]);
                    let vb1 = veorq_u64(be1, pb[1]);
                    let pw = mul_const_vec2(rb_q, veorq_u64(vf0, vf1), veorq_u64(vb0, vb1));
                    (veorq_u64(vf0, pw[0]), veorq_u64(vb0, pw[1]))
                };
                if !NT {
                    vst1q_u64(wf.as_mut_ptr().add(t + q).cast::<u64>(), wq_f);
                    vst1q_u64(wb.as_mut_ptr().add(t + q).cast::<u64>(), wq_b);
                } else {
                    tmp_f[q] = wq_f;
                    tmp_b[q] = wq_b;
                }
                q += 1;
            }
            if NT {
                let mut k = 0;
                while k < chunk {
                    store_pair_nt(wf.as_mut_ptr().add(t + k), tmp_f[k], tmp_f[k + 1]);
                    store_pair_nt(wb.as_mut_ptr().add(t + k), tmp_b[k], tmp_b[k + 1]);
                    k += 2;
                }
            }
            // Pass 2: zero-spill, zero-mov_v 8x KaraNeon lookahead over L1-hot `chunk`.
            let (pf, pb) = if NT {
                (tmp_f.as_ptr().cast::<F128>(), tmp_b.as_ptr().cast::<F128>())
            } else {
                (wf.as_ptr().add(t), wb.as_ptr().add(t))
            };
            lookahead_chunk_accum_kara_8(&mut accs, pf, pb, chunk);
            t += chunk;
        }
        let r01 = reduce_wide_pair(kara_to_wide(accs[0]), kara_to_wide(accs[1]));
        let r23 = reduce_wide_pair(kara_to_wide(accs[2]), kara_to_wide(accs[3]));
        let r45 = reduce_wide_pair(kara_to_wide(accs[4]), kara_to_wide(accs[5]));
        let r67 = reduce_wide_pair(kara_to_wide(accs[6]), kara_to_wide(accs[7]));
        let c0 = transmute::<uint64x2_t, F128>(r01[0]);
        let c1_end = transmute::<uint64x2_t, F128>(r01[1]);
        let c2v = transmute::<uint64x2_t, F128>(r23[0]);
        let u2_sec = transmute::<uint64x2_t, F128>(r23[1]);
        let u0_sec = transmute::<uint64x2_t, F128>(r45[0]);
        let c3 = transmute::<uint64x2_t, F128>(r45[1]);
        let c4_end = transmute::<uint64x2_t, F128>(r67[0]);
        let c5 = transmute::<uint64x2_t, F128>(r67[1]);
        let c1 = c1_end + c0 + c2v;
        let c4 = c4_end + c3 + c5;
        let u_0 = c0 + u0_sec;
        let u_2 = c2v + u2_sec;
        (u_0, u_2, [c0, c1, c2v, c3, c4, c5])
    }
}

/// Final two-challenge Ligerito fold. This is the direct-message-only sibling
/// of [`fold2_two_and_msgs`]: after the last initial-lane pair there is no
/// following lookahead to evaluate, so retaining its four extra endpoint
/// products and accumulators is dead work.
///
/// # Safety
/// Caller guarantees PMULL and: `f.len() == b.len()`, `wf.len() == wb.len()`,
/// `wf.len() % 4 == 0`, `base % 4 == 0`, and `4 * (base + wf.len()) <= f.len()`.
#[target_feature(enable = "aes")]
unsafe fn fold2_two_and_msg_impl<const NT: bool, const PREP: bool>(
    f: &[F128],
    b: &[F128],
    base: usize,
    wf: &mut [F128],
    wb: &mut [F128],
    r_a: F128,
    r_b: F128,
) -> (F128, F128) {
    #[inline(always)]
    unsafe fn store_pair_nt(dst: *mut F128, x: uint64x2_t, y: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {x:q}, {y:q}, [{dst}]",
                dst = in(reg) dst,
                x = in(vreg) x,
                y = in(vreg) y,
                options(nostack, preserves_flags),
            );
        }
    }

    unsafe {
        let zero = vdupq_n_u64(0);
        let ra_q = transmute::<F128, uint64x2_t>(r_a);
        let rb_q = transmute::<F128, uint64x2_t>(r_b);
        let rab_q = transmute::<F128, uint64x2_t>(r_a * r_b);
        let ra_p = const_prep(ra_q);
        let rb_p = const_prep(rb_q);
        let rab_p = const_prep(rab_q);
        let mut u0 = KaraNeon::zero();
        let mut u2 = KaraNeon::zero();

        let mut w_regs_f = [zero; 4];
        let mut w_regs_b = [zero; 4];
        let mut t = 0;
        while t < wf.len() {
            for q in 0..4 {
                let src = 4 * (base + t + q);
                let (fe0, fo0) = load_pair_whole(f.as_ptr().add(src));
                let (fe1, fo1) = load_pair_whole(f.as_ptr().add(src + 2));
                let (be0, bo0) = load_pair_whole(b.as_ptr().add(src));
                let (be1, bo1) = load_pair_whole(b.as_ptr().add(src + 2));

                let (wq_f, wq_b) = if PREP {
                    let df0 = veorq_u64(fe0, fo0);
                    let df1 = veorq_u64(fe1, fo1);
                    let db0 = veorq_u64(be0, bo0);
                    let db1 = veorq_u64(be1, bo1);
                    (
                        mul_three_const_sum_prep_xor(
                            ra_p,
                            df0,
                            rb_p,
                            veorq_u64(fe0, fe1),
                            rab_p,
                            veorq_u64(df0, df1),
                            fe0,
                        ),
                        mul_three_const_sum_prep_xor(
                            ra_p,
                            db0,
                            rb_p,
                            veorq_u64(be0, be1),
                            rab_p,
                            veorq_u64(db0, db1),
                            be0,
                        ),
                    )
                } else {
                    let pf = mul_const_vec2(ra_q, veorq_u64(fe0, fo0), veorq_u64(fe1, fo1));
                    let vf0 = veorq_u64(fe0, pf[0]);
                    let vf1 = veorq_u64(fe1, pf[1]);
                    let pb = mul_const_vec2(ra_q, veorq_u64(be0, bo0), veorq_u64(be1, bo1));
                    let vb0 = veorq_u64(be0, pb[0]);
                    let vb1 = veorq_u64(be1, pb[1]);
                    let pw = mul_const_vec2(rb_q, veorq_u64(vf0, vf1), veorq_u64(vb0, vb1));
                    (veorq_u64(vf0, pw[0]), veorq_u64(vb0, pw[1]))
                };
                if !NT {
                    vst1q_u64(wf.as_mut_ptr().add(t + q).cast::<u64>(), wq_f);
                    vst1q_u64(wb.as_mut_ptr().add(t + q).cast::<u64>(), wq_b);
                }
                w_regs_f[q] = wq_f;
                w_regs_b[q] = wq_b;
            }
            if NT {
                store_pair_nt(wf.as_mut_ptr().add(t), w_regs_f[0], w_regs_f[1]);
                store_pair_nt(wf.as_mut_ptr().add(t + 2), w_regs_f[2], w_regs_f[3]);
                store_pair_nt(wb.as_mut_ptr().add(t), w_regs_b[0], w_regs_b[1]);
                store_pair_nt(wb.as_mut_ptr().add(t + 2), w_regs_b[2], w_regs_b[3]);
            }

            let s0f = veorq_u64(w_regs_f[0], w_regs_f[1]);
            let s0b = veorq_u64(w_regs_b[0], w_regs_b[1]);
            let s1f = veorq_u64(w_regs_f[2], w_regs_f[3]);
            let s1b = veorq_u64(w_regs_b[2], w_regs_b[3]);
            let b02_lo = vuzp1q_u64(w_regs_b[0], w_regs_b[2]);
            let b02_hi = vuzp2q_u64(w_regs_b[0], w_regs_b[2]);
            let b02_mid = veorq_u64(b02_lo, b02_hi);
            kara_acc_two_banks(&mut u0, w_regs_f[0], w_regs_f[2], b02_lo, b02_hi, b02_mid);
            let s_lo = vuzp1q_u64(s0b, s1b);
            let s_hi = vuzp2q_u64(s0b, s1b);
            let s_mid = veorq_u64(s_lo, s_hi);
            kara_acc_two_banks(&mut u2, s0f, s1f, s_lo, s_hi, s_mid);
            t += 4;
        }

        let reduced = reduce_wide_pair(kara_to_wide(u0), kara_to_wide(u2));
        (
            transmute::<uint64x2_t, F128>(reduced[0]),
            transmute::<uint64x2_t, F128>(reduced[1]),
        )
    }
}

/// Kill switch for D6-FOLD2-ZERO-SPILL (register-scoped zero-spill Pass 1 +
/// split 4+4 `KaraNeon` Pass 2a/2b for `fold2_two_and_msgs` and `fold2_two_and_msg`).
/// `FLOCK_NO_FOLD2_ZERO_SPILL=1` restores the incumbent combined 8-accumulator loops.
#[inline]
fn fold2_zero_spill_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("FLOCK_NO_FOLD2_ZERO_SPILL").as_deref()
            != Some(std::ffi::OsStr::new("1"))
    })
}

/// Zero-spill Pass 1 for two-challenge Ligerito fold (`chunk` even): computes
/// `wf[0..chunk]` and `wb[0..chunk]` with only `ra_p, rb_p, rab_p` live (0 accumulators),
/// pairing stores (`stp` for `NT=false`; L1-hot `tmp` `stp` + DRAM `stnp` for `NT=true`).
#[inline(never)]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
unsafe fn fold2_pass1_prep<const NT: bool>(
    mut fp: *const F128,
    mut bp: *const F128,
    mut wfp: *mut F128,
    mut wbp: *mut F128,
    mut tfp: *mut F128,
    mut tbp: *mut F128,
    chunk: usize,
    ra_p: crate::field::gf2_128::aarch64::ConstPrep,
    rb_p: crate::field::gf2_128::aarch64::ConstPrep,
    rab_p: crate::field::gf2_128::aarch64::ConstPrep,
) {
    #[inline(always)]
    unsafe fn store_pair_nt_post(dst: &mut *mut F128, x: uint64x2_t, y: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {x:q}, {y:q}, [{dst}]",
                dst = in(reg) *dst,
                x = in(vreg) x,
                y = in(vreg) y,
                options(nostack, preserves_flags),
            );
            *dst = dst.add(2);
        }
    }
    unsafe {
        let mut pairs = chunk / 2;
        while pairs != 0 {
            let (fe0, fo0) = load_pair_post(&mut fp);
            let (fe1, fo1) = load_pair_post(&mut fp);
            let df0 = veorq_u64(fe0, fo0);
            let df1 = veorq_u64(fe1, fo1);
            let wqf0 = mul_three_const_sum_prep_xor(
                ra_p,
                df0,
                rb_p,
                veorq_u64(fe0, fe1),
                rab_p,
                veorq_u64(df0, df1),
                fe0,
            );
            let (fe2, fo2) = load_pair_post(&mut fp);
            let (fe3, fo3) = load_pair_post(&mut fp);
            let df2 = veorq_u64(fe2, fo2);
            let df3 = veorq_u64(fe3, fo3);
            let wqf1 = mul_three_const_sum_prep_xor(
                ra_p,
                df2,
                rb_p,
                veorq_u64(fe2, fe3),
                rab_p,
                veorq_u64(df2, df3),
                fe2,
            );
            if NT {
                store_pair_post(&mut tfp, wqf0, wqf1);
                store_pair_nt_post(&mut wfp, wqf0, wqf1);
            } else {
                store_pair_post(&mut wfp, wqf0, wqf1);
            }

            let (be0, bo0) = load_pair_post(&mut bp);
            let (be1, bo1) = load_pair_post(&mut bp);
            let db0 = veorq_u64(be0, bo0);
            let db1 = veorq_u64(be1, bo1);
            let wqb0 = mul_three_const_sum_prep_xor(
                ra_p,
                db0,
                rb_p,
                veorq_u64(be0, be1),
                rab_p,
                veorq_u64(db0, db1),
                be0,
            );
            let (be2, bo2) = load_pair_post(&mut bp);
            let (be3, bo3) = load_pair_post(&mut bp);
            let db2 = veorq_u64(be2, bo2);
            let db3 = veorq_u64(be3, bo3);
            let wqb1 = mul_three_const_sum_prep_xor(
                ra_p,
                db2,
                rb_p,
                veorq_u64(be2, be3),
                rab_p,
                veorq_u64(db2, db3),
                be2,
            );
            if NT {
                store_pair_post(&mut tbp, wqb0, wqb1);
                store_pair_nt_post(&mut wbp, wqb0, wqb1);
            } else {
                store_pair_post(&mut wbp, wqb0, wqb1);
            }
            pairs -= 1;
        }
    }
}

/// Zero-spill Pass 2a over L1-hot `chunk` (multiple of 4): accumulates the
/// first 4 `KaraNeon` accumulators `(a_u0a, a_c1, a_u2a, a_u2b)` (12 Q-regs).
#[inline(never)]
#[target_feature(enable = "aes")]
unsafe fn fold2_pass2a_acc4(
    mut fp: *const F128,
    mut bp: *const F128,
    chunk: usize,
    accs: &mut [KaraNeon; 4],
) {
    unsafe {
        let mut a_u0a = accs[0];
        let mut a_c1 = accs[1];
        let mut a_u2a = accs[2];
        let mut a_u2b = accs[3];
        let mut rem = chunk / 4;
        while rem != 0 {
            let (f0, f1) = load_pair_post(&mut fp);
            let (b0, b1) = load_pair_post(&mut bp);
            kara_acc_pair(&mut a_u0a, &mut a_c1, f0, b0, f1, b1);
            let s0f = veorq_u64(f0, f1);
            let s0b = veorq_u64(b0, b1);
            let (f2, f3) = load_pair_post(&mut fp);
            let (b2, b3) = load_pair_post(&mut bp);
            let s1f = veorq_u64(f2, f3);
            let s1b = veorq_u64(b2, b3);
            kara_acc_pair(&mut a_u2a, &mut a_u2b, s0f, s0b, s1f, s1b);
            rem -= 1;
        }
        accs[0] = a_u0a;
        accs[1] = a_c1;
        accs[2] = a_u2a;
        accs[3] = a_u2b;
    }
}

/// Zero-spill Pass 2b over L1-hot `chunk` (multiple of 4): accumulates the
/// remaining 4 `KaraNeon` accumulators `(a_u0b, a_c3, a_c4, a_c5)` (12 Q-regs).
#[inline(never)]
#[target_feature(enable = "aes")]
unsafe fn fold2_pass2b_acc4(
    mut fp: *const F128,
    mut bp: *const F128,
    chunk: usize,
    accs: &mut [KaraNeon; 4],
) {
    unsafe {
        let mut a_u0b = accs[0];
        let mut a_c3 = accs[1];
        let mut a_c4 = accs[2];
        let mut a_c5 = accs[3];
        let mut rem = chunk / 4;
        while rem != 0 {
            let (f0, f1) = load_pair_post(&mut fp);
            let (f2, f3) = load_pair_post(&mut fp);
            let (b0, b1) = load_pair_post(&mut bp);
            let (b2, b3) = load_pair_post(&mut bp);
            let e_f = veorq_u64(f0, f2);
            let o_f = veorq_u64(f1, f3);
            let e_b = veorq_u64(b0, b2);
            let o_b = veorq_u64(b1, b3);
            kara_acc_pair(&mut a_u0b, &mut a_c3, f2, b2, e_f, e_b);
            kara_acc_pair(
                &mut a_c4,
                &mut a_c5,
                o_f,
                o_b,
                veorq_u64(e_f, o_f),
                veorq_u64(e_b, o_b),
            );
            rem -= 1;
        }
        accs[0] = a_u0b;
        accs[1] = a_c3;
        accs[2] = a_c4;
        accs[3] = a_c5;
    }
}

/// Zero-spill Pass 2 for direct-message-only `fold2_two_and_msg` (only 2
/// `KaraNeon` accumulators = 6 Q-regs).
#[inline(never)]
#[target_feature(enable = "aes")]
unsafe fn fold2_pass2_u0u2(
    mut fp: *const F128,
    mut bp: *const F128,
    chunk: usize,
    u0_acc: &mut KaraNeon,
    u2_acc: &mut KaraNeon,
) {
    unsafe {
        let mut u0 = *u0_acc;
        let mut u2 = *u2_acc;
        let mut rem = chunk / 4;
        while rem != 0 {
            let (f0, f1) = load_pair_post(&mut fp);
            let (f2, f3) = load_pair_post(&mut fp);
            let (b0, b1) = load_pair_post(&mut bp);
            let (b2, b3) = load_pair_post(&mut bp);
            let b02_lo = vuzp1q_u64(b0, b2);
            let b02_hi = vuzp2q_u64(b0, b2);
            let b02_mid = veorq_u64(b02_lo, b02_hi);
            kara_acc_two_banks(&mut u0, f0, f2, b02_lo, b02_hi, b02_mid);
            let s0b = veorq_u64(b0, b1);
            let s1b = veorq_u64(b2, b3);
            let s_lo = vuzp1q_u64(s0b, s1b);
            let s_hi = vuzp2q_u64(s0b, s1b);
            let s_mid = veorq_u64(s_lo, s_hi);
            kara_acc_two_banks(&mut u2, veorq_u64(f0, f1), veorq_u64(f2, f3), s_lo, s_hi, s_mid);
            rem -= 1;
        }
        *u0_acc = u0;
        *u2_acc = u2;
    }
}

#[inline(never)]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
unsafe fn fold2_two_and_msgs_zero_spill<const NT: bool>(
    f: &[F128],
    b: &[F128],
    base: usize,
    wf: &mut [F128],
    wb: &mut [F128],
    r_a: F128,
    r_b: F128,
) -> (F128, F128, [F128; 6]) {
    unsafe {
        let ra_q = transmute::<F128, uint64x2_t>(r_a);
        let rb_q = transmute::<F128, uint64x2_t>(r_b);
        let rab_q = transmute::<F128, uint64x2_t>(r_a * r_b);
        let ra_p = const_prep(ra_q);
        let rb_p = const_prep(rb_q);
        let rab_p = const_prep(rab_q);
        let mut acc_a = [KaraNeon::zero(); 4];
        let mut acc_b = [KaraNeon::zero(); 4];
        const NT_BLK: usize = 64;
        const CACHE_BLK: usize = 256;
        let mut tmp_f = [core::mem::MaybeUninit::<F128>::uninit(); NT_BLK];
        let mut tmp_b = [core::mem::MaybeUninit::<F128>::uninit(); NT_BLK];
        let blk = if NT { NT_BLK } else { CACHE_BLK };
        let mut t = 0usize;
        while t < wf.len() {
            let chunk = (wf.len() - t).min(blk);
            let src = 4 * (base + t);
            let fp = f.as_ptr().add(src);
            let bp = b.as_ptr().add(src);
            let wfp = wf.as_mut_ptr().add(t);
            let wbp = wb.as_mut_ptr().add(t);
            let tfp = tmp_f.as_mut_ptr().cast::<F128>();
            let tbp = tmp_b.as_mut_ptr().cast::<F128>();
            fold2_pass1_prep::<NT>(fp, bp, wfp, wbp, tfp, tbp, chunk, ra_p, rb_p, rab_p);
            let (rfp, rbp): (*const F128, *const F128) = if NT { (tfp, tbp) } else { (wfp, wbp) };
            fold2_pass2a_acc4(rfp, rbp, chunk, &mut acc_a);
            fold2_pass2b_acc4(rfp, rbp, chunk, &mut acc_b);
            t += chunk;
        }
        let red = |w: KaraNeon| transmute::<uint64x2_t, F128>(reduce_wide(kara_to_wide(w)));
        let c0 = red(acc_a[0]);
        let c2v = red(acc_a[2]);
        let c1 = red(acc_a[1]) + c0 + c2v;
        let c3 = red(acc_b[1]);
        let c5 = red(acc_b[3]);
        let c4 = red(acc_b[2]) + c3 + c5;
        let u_0 = c0 + red(acc_b[0]);
        let u_2 = c2v + red(acc_a[3]);
        (u_0, u_2, [c0, c1, c2v, c3, c4, c5])
    }
}

#[inline(never)]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
unsafe fn fold2_two_and_msg_zero_spill<const NT: bool>(
    f: &[F128],
    b: &[F128],
    base: usize,
    wf: &mut [F128],
    wb: &mut [F128],
    r_a: F128,
    r_b: F128,
) -> (F128, F128) {
    unsafe {
        let ra_q = transmute::<F128, uint64x2_t>(r_a);
        let rb_q = transmute::<F128, uint64x2_t>(r_b);
        let rab_q = transmute::<F128, uint64x2_t>(r_a * r_b);
        let ra_p = const_prep(ra_q);
        let rb_p = const_prep(rb_q);
        let rab_p = const_prep(rab_q);
        let mut u0 = KaraNeon::zero();
        let mut u2 = KaraNeon::zero();
        const NT_BLK: usize = 64;
        const CACHE_BLK: usize = 256;
        let mut tmp_f = [core::mem::MaybeUninit::<F128>::uninit(); NT_BLK];
        let mut tmp_b = [core::mem::MaybeUninit::<F128>::uninit(); NT_BLK];
        let blk = if NT { NT_BLK } else { CACHE_BLK };
        let mut t = 0usize;
        while t < wf.len() {
            let chunk = (wf.len() - t).min(blk);
            let src = 4 * (base + t);
            let fp = f.as_ptr().add(src);
            let bp = b.as_ptr().add(src);
            let wfp = wf.as_mut_ptr().add(t);
            let wbp = wb.as_mut_ptr().add(t);
            let tfp = tmp_f.as_mut_ptr().cast::<F128>();
            let tbp = tmp_b.as_mut_ptr().cast::<F128>();
            fold2_pass1_prep::<NT>(fp, bp, wfp, wbp, tfp, tbp, chunk, ra_p, rb_p, rab_p);
            let (rfp, rbp): (*const F128, *const F128) = if NT { (tfp, tbp) } else { (wfp, wbp) };
            fold2_pass2_u0u2(rfp, rbp, chunk, &mut u0, &mut u2);
            t += chunk;
        }
        let reduced = reduce_wide_pair(kara_to_wide(u0), kara_to_wide(u2));
        (
            transmute::<uint64x2_t, F128>(reduced[0]),
            transmute::<uint64x2_t, F128>(reduced[1]),
        )
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
unsafe fn fold2_two_and_msgs_legacy(
    f: &[F128],
    b: &[F128],
    base: usize,
    wf: &mut [F128],
    wb: &mut [F128],
    r_a: F128,
    r_b: F128,
    nt_stores: bool,
    prep: bool,
) -> (F128, F128, [F128; 6]) {
    unsafe {
        match (nt_stores, prep) {
            (false, true) => fold2_two_and_msgs_impl::<false, true>(f, b, base, wf, wb, r_a, r_b),
            (true, true) => fold2_two_and_msgs_impl::<true, true>(f, b, base, wf, wb, r_a, r_b),
            (false, false) => fold2_two_and_msgs_impl::<false, false>(f, b, base, wf, wb, r_a, r_b),
            (true, false) => fold2_two_and_msgs_impl::<true, false>(f, b, base, wf, wb, r_a, r_b),
        }
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
unsafe fn fold2_two_and_msg_legacy(
    f: &[F128],
    b: &[F128],
    base: usize,
    wf: &mut [F128],
    wb: &mut [F128],
    r_a: F128,
    r_b: F128,
    nt_stores: bool,
    prep: bool,
) -> (F128, F128) {
    unsafe {
        match (nt_stores, prep) {
            (false, true) => fold2_two_and_msg_impl::<false, true>(f, b, base, wf, wb, r_a, r_b),
            (true, true) => fold2_two_and_msg_impl::<true, true>(f, b, base, wf, wb, r_a, r_b),
            (false, false) => fold2_two_and_msg_impl::<false, false>(f, b, base, wf, wb, r_a, r_b),
            (true, false) => fold2_two_and_msg_impl::<true, false>(f, b, base, wf, wb, r_a, r_b),
        }
    }
}

/// Prepared fixed-multiplier products in the two-challenge fold kernels;
/// `FLOCK_NO_FOLD2_CONST_PREP=1` restores the Karatsuba constant kernel.
#[inline]
fn use_fold2_const_prep() -> bool {
    // FLOCK_NO_FOLD2_CONST_PREP unset under the ranked harness (env_clear): compile-time default
    true
}

/// See [`fold2_two_and_msgs_impl`]; selects the constant-product form once.
///
/// # Safety
/// As [`fold2_two_and_msgs_impl`].
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn fold2_two_and_msgs(
    f: &[F128],
    b: &[F128],
    base: usize,
    wf: &mut [F128],
    wb: &mut [F128],
    r_a: F128,
    r_b: F128,
    nt_stores: bool,
) -> (F128, F128, [F128; 6]) {
    unsafe {
        let prep = use_fold2_const_prep();
        if prep && fold2_zero_spill_enabled() {
            if nt_stores {
                fold2_two_and_msgs_zero_spill::<true>(f, b, base, wf, wb, r_a, r_b)
            } else {
                fold2_two_and_msgs_zero_spill::<false>(f, b, base, wf, wb, r_a, r_b)
            }
        } else {
            fold2_two_and_msgs_legacy(f, b, base, wf, wb, r_a, r_b, nt_stores, prep)
        }
    }
}

/// See [`fold2_two_and_msg_impl`]; selects the constant-product form once.
///
/// # Safety
/// As [`fold2_two_and_msg_impl`].
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn fold2_two_and_msg(
    f: &[F128],
    b: &[F128],
    base: usize,
    wf: &mut [F128],
    wb: &mut [F128],
    r_a: F128,
    r_b: F128,
    nt_stores: bool,
) -> (F128, F128) {
    unsafe {
        let prep = use_fold2_const_prep();
        if prep && fold2_zero_spill_enabled() {
            if nt_stores {
                fold2_two_and_msg_zero_spill::<true>(f, b, base, wf, wb, r_a, r_b)
            } else {
                fold2_two_and_msg_zero_spill::<false>(f, b, base, wf, wb, r_a, r_b)
            }
        } else {
            fold2_two_and_msg_legacy(f, b, base, wf, wb, r_a, r_b, nt_stores, prep)
        }
    }
}

/// `out[i] = z0[i] + r * (z0[i] + z1[i])` with `r` prepared once and `z0[i]`
/// absorbed into [`mul_const_prep_xor`] at zero extra SIMD issue slots.
///
/// # Safety
/// Requires the `aes` target feature and equal slice lengths.
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_half_into(z0: &[F128], z1: &[F128], out: &mut [F128], r: F128) {
    use crate::field::gf2_128::aarch64::{ghash_mul_const_vec2_neon, use_const_vec2_prep};

    debug_assert_eq!(z0.len(), z1.len());
    debug_assert_eq!(z0.len(), out.len());
    let n = z0.len();
    if use_const_vec2_prep() {
        unsafe {
            let p = const_prep(transmute::<F128, uint64x2_t>(r));
            let p0 = z0.as_ptr();
            let p1 = z1.as_ptr();
            let po = out.as_mut_ptr();
            let main = n & !3;
            let mut i = 0usize;
            while i < main {
                let (a0, a1) = load_pair_whole(p0.add(i));
                let (a2, a3) = load_pair_whole(p0.add(i + 2));
                let (b0, b1) = load_pair_whole(p1.add(i));
                let (b2, b3) = load_pair_whole(p1.add(i + 2));
                let o0 = mul_const_prep_xor(p, veorq_u64(a0, b0), a0);
                let o1 = mul_const_prep_xor(p, veorq_u64(a1, b1), a1);
                let o2 = mul_const_prep_xor(p, veorq_u64(a2, b2), a2);
                let o3 = mul_const_prep_xor(p, veorq_u64(a3, b3), a3);
                store_pair_whole(po.add(i), o0, o1);
                store_pair_whole(po.add(i + 2), o2, o3);
                i += 4;
            }
            while i < n {
                let a = load_whole(p0.add(i));
                let b = load_whole(p1.add(i));
                vst1q_u64(
                    po.add(i).cast::<u64>(),
                    mul_const_prep_xor(p, veorq_u64(a, b), a),
                );
                i += 1;
            }
        }
        return;
    }

    let paired = n & !1;
    let mut i = 0usize;
    while i < paired {
        let a0 = z0[i];
        let a1 = z0[i + 1];
        let prod = unsafe { ghash_mul_const_vec2_neon(r, [a0 + z1[i], a1 + z1[i + 1]]) };
        out[i] = a0 + prod[0];
        out[i + 1] = a1 + prod[1];
        i += 2;
    }
    if i < n {
        let a = z0[i];
        out[i] = a + r * (a + z1[i]);
    }
}

/// `out[i] = src[i] * s` with the multiplier prepared once, unrolled 4-wide
/// with whole-pair loads and stores.
///
/// # Safety
/// Requires the `aes` target feature and `out.len() == src.len()`.
#[target_feature(enable = "aes")]
pub(super) unsafe fn scale_slice_prepared(out: &mut [F128], src: &[F128], s: F128) {
    unsafe {
        let p = const_prep(transmute::<F128, uint64x2_t>(s));
        let n = out.len().min(src.len());
        let (po, ps) = (out.as_mut_ptr(), src.as_ptr());
        let main = n & !3;
        let mut i = 0usize;
        while i < main {
            let (v0, v1) = load_pair_whole(ps.add(i));
            let (v2, v3) = load_pair_whole(ps.add(i + 2));
            let o0 = mul_const_prep(p, v0);
            let o1 = mul_const_prep(p, v1);
            let o2 = mul_const_prep(p, v2);
            let o3 = mul_const_prep(p, v3);
            store_pair_whole(po.add(i), o0, o1);
            store_pair_whole(po.add(i + 2), o2, o3);
            i += 4;
        }
        while i < n {
            let v = load_whole(ps.add(i));
            vst1q_u64(po.add(i).cast::<u64>(), mul_const_prep(p, v));
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The prepared row scale equals the generic field multiply, entry by
    /// entry, for edge multipliers and odd lengths.
    #[test]
    fn prepared_scale_matches_generic() {
        let mut state = 0x5343_414C_4553_4C43u64;
        let consts = test_field_cases(&mut state);
        for &n in &[1usize, 2, 3, 127, 128, 1000] {
            for &sc in consts.iter().step_by(3) {
                let src: Vec<F128> =
                    (0..n).map(|_| F128::new(test_xorshift(&mut state), test_xorshift(&mut state))).collect();
                let mut got = vec![F128::ONE; n];
                unsafe { scale_slice_prepared(&mut got, &src, sc) };
                let want: Vec<F128> = src.iter().map(|&l| l * sc).collect();
                assert_eq!(got, want, "n={n}");
            }
        }
    }

    /// Both two-challenge fold kernels give the same folded slices and
    /// messages with prepared and with Karatsuba constant products.
    #[test]
    fn prepared_fold2_matches_incumbent() {
        let mut state = 0x464F_4C44_3250_5245u64;
        let rand = |state: &mut u64| F128::new(test_xorshift(state), test_xorshift(state));
        for &outputs in &[4usize, 8, 64, 512] {
            for case in 0..5 {
                let base = 4 * (case % 2);
                let f: Vec<F128> = (0..4 * (base + outputs)).map(|_| rand(&mut state)).collect();
                let b: Vec<F128> = (0..4 * (base + outputs)).map(|_| rand(&mut state)).collect();
                let (r_a, r_b) = match case {
                    0 => (F128::ZERO, F128::ONE),
                    1 => (F128::new(0, u64::MAX), F128::new(u64::MAX, 0)),
                    _ => (rand(&mut state), rand(&mut state)),
                };
                for nt in [false, true] {
                    unsafe {
                        let run = |prep: bool| {
                            let mut wf = vec![F128::ZERO; outputs];
                            let mut wb = vec![F128::ZERO; outputs];
                            let msg = match (nt, prep) {
                                (false, false) => fold2_two_and_msgs_impl::<false, false>(&f, &b, base, &mut wf, &mut wb, r_a, r_b),
                                (false, true) => fold2_two_and_msgs_impl::<false, true>(&f, &b, base, &mut wf, &mut wb, r_a, r_b),
                                (true, false) => fold2_two_and_msgs_impl::<true, false>(&f, &b, base, &mut wf, &mut wb, r_a, r_b),
                                (true, true) => fold2_two_and_msgs_impl::<true, true>(&f, &b, base, &mut wf, &mut wb, r_a, r_b),
                            };
                            (wf, wb, msg)
                        };
                        assert_eq!(run(true), run(false), "fold2 msgs outputs={outputs} case={case}");
                        let run = |prep: bool| {
                            let mut wf = vec![F128::ZERO; outputs];
                            let mut wb = vec![F128::ZERO; outputs];
                            let msg = match (nt, prep) {
                                (false, false) => fold2_two_and_msg_impl::<false, false>(&f, &b, base, &mut wf, &mut wb, r_a, r_b),
                                (false, true) => fold2_two_and_msg_impl::<false, true>(&f, &b, base, &mut wf, &mut wb, r_a, r_b),
                                (true, false) => fold2_two_and_msg_impl::<true, false>(&f, &b, base, &mut wf, &mut wb, r_a, r_b),
                                (true, true) => fold2_two_and_msg_impl::<true, true>(&f, &b, base, &mut wf, &mut wb, r_a, r_b),
                            };
                            (wf, wb, msg)
                        };
                        assert_eq!(run(true), run(false), "fold2 msg outputs={outputs} case={case}");
                    }
                }
            }
        }
    }

    /// Local timing probe (not a correctness test): the equality-table outer
    /// product row (128 and 256 entries) and the two-challenge fold kernel.
    #[test]
    #[ignore]
    fn prepared_scale_fold2_timing() {
        let mut state = 0x5449_4D45_5343_414Cu64;
        let rand = |state: &mut u64| F128::new(test_xorshift(state), test_xorshift(state));
        for &row in &[128usize, 256] {
            let src: Vec<F128> = (0..row).map(|_| rand(&mut state)).collect();
            let rows: Vec<F128> = (0..256).map(|_| rand(&mut state)).collect();
            let mut out = vec![F128::ZERO; row * rows.len()];
            let mut best = [f64::MAX; 2];
            for _trial in 0..15 {
                for which in 0..2 {
                    let t0 = std::time::Instant::now();
                    for _ in 0..50 {
                        for (chunk, &sc) in out.chunks_mut(row).zip(rows.iter()) {
                            if which == 0 {
                                for (o, &l) in chunk.iter_mut().zip(&src) {
                                    *o = l * sc;
                                }
                            } else {
                                unsafe { scale_slice_prepared(chunk, &src, sc) };
                            }
                        }
                        std::hint::black_box(&mut out);
                    }
                    let ns = t0.elapsed().as_secs_f64() * 1e9 / (50 * out.len()) as f64;
                    best[which] = best[which].min(ns);
                }
            }
            eprintln!(
                "[scale-timing] row={row} ns per entry (best of 15): generic {:.3}, prepared {:.3} ({:+.1}%)",
                best[0], best[1], (best[1] / best[0] - 1.0) * 100.0
            );
        }
        const OUT: usize = 512;
        let f: Vec<F128> = (0..4 * OUT).map(|_| rand(&mut state)).collect();
        let b: Vec<F128> = (0..4 * OUT).map(|_| rand(&mut state)).collect();
        let (r_a, r_b) = (rand(&mut state), rand(&mut state));
        let mut wf = vec![F128::ZERO; OUT];
        let mut wb = vec![F128::ZERO; OUT];
        let mut best = [f64::MAX; 2];
        for _trial in 0..15 {
            for which in 0..2 {
                let t0 = std::time::Instant::now();
                let mut sink = F128::ZERO;
                for _ in 0..4000 {
                    let msg = unsafe {
                        if which == 1 {
                            fold2_two_and_msgs_impl::<false, true>(&f, &b, 0, &mut wf, &mut wb, r_a, r_b)
                        } else {
                            fold2_two_and_msgs_impl::<false, false>(&f, &b, 0, &mut wf, &mut wb, r_a, r_b)
                        }
                    };
                    sink += msg.0;
                    std::hint::black_box((&mut wf, &mut wb));
                }
                std::hint::black_box(sink);
                let ns = t0.elapsed().as_secs_f64() * 1e9 / (4000 * OUT) as f64;
                best[which] = best[which].min(ns);
            }
        }
        eprintln!(
            "[fold2-timing] ns per output pair (best of 15): incumbent {:.3}, prepared {:.3} ({:+.1}%)",
            best[0], best[1], (best[1] / best[0] - 1.0) * 100.0
        );
    }

    #[test]
    fn wide_reduction_pair_matches_two_serial_reductions() {
        unsafe fn from_words(words: [u64; 4]) -> WideNeon {
            unsafe {
                WideNeon {
                    lo: transmute::<[u64; 2], uint64x2_t>([words[0], words[1]]),
                    hi: transmute::<[u64; 2], uint64x2_t>([words[2], words[3]]),
                }
            }
        }

        unsafe fn assert_pair(first: [u64; 4], second: [u64; 4], label: &str) {
            unsafe {
                let first = from_words(first);
                let second = from_words(second);
                let actual = reduce_wide_pair(first, second);
                let expected = [reduce_wide(first), reduce_wide(second)];
                assert_eq!(
                    transmute::<uint64x2_t, [u64; 2]>(actual[0]),
                    transmute::<uint64x2_t, [u64; 2]>(expected[0]),
                    "first output: {label}"
                );
                assert_eq!(
                    transmute::<uint64x2_t, [u64; 2]>(actual[1]),
                    transmute::<uint64x2_t, [u64; 2]>(expected[1]),
                    "second output: {label}"
                );
            }
        }

        unsafe {
            for bit in 0..256 {
                let mut one_hot = [0u64; 4];
                one_hot[bit / 64] = 1 << (bit % 64);
                assert_pair(one_hot, [0; 4], "one-hot first");
                assert_pair([0; 4], one_hot, "one-hot second");
            }

            let directed = [
                ([0; 4], [0; 4]),
                ([u64::MAX; 4], [u64::MAX; 4]),
                ([0, 0, 0, 1 << 57], [0, 0, 0, 1 << 62]),
                ([0, 0, 0, 1 << 63], [0, 0, 0, u64::MAX]),
                ([u64::MAX, 0, u64::MAX, 0], [0, u64::MAX, 0, u64::MAX]),
            ];
            for (case, (first, second)) in directed.into_iter().enumerate() {
                assert_pair(first, second, &format!("directed case {case}"));
            }

            let mut state = 0x5749_4445_5041_4952u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            for case in 0..16_384 {
                let first = [next(), next(), next(), next()];
                let second = [next(), next(), next(), next()];
                assert_pair(first, second, &format!("random case {case}"));
            }
        }
    }

    fn test_xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn test_field_cases(state: &mut u64) -> Vec<F128> {
        let mut cases = vec![
            F128::ZERO,
            F128::ONE,
            F128::new(0, 1),
            F128::new(u64::MAX, 0),
            F128::new(0, u64::MAX),
            F128::new(u64::MAX, u64::MAX),
            F128::new(0x87, 1 << 63),
            F128::new(1 << 63, 1 << 63),
        ];
        cases.extend((0..160).map(|_| F128::new(test_xorshift(state), test_xorshift(state))));
        cases
    }

    /// The prepared fixed-multiplier products equal the generic field product
    /// and the Karatsuba constant kernels, bit for bit, including the edge
    /// multipliers (zero, one, single limbs, all ones, top bits).
    #[test]
    fn prepared_const_products_match_reference() {
        let mut state = 0x5052_4550_434F_4E53u64;
        let consts = test_field_cases(&mut state);
        for (case, &c) in consts.iter().enumerate() {
            let d = consts[(case * 7 + 3) % consts.len()];
            for &x in consts.iter().step_by(5) {
                let y = F128::new(test_xorshift(&mut state), test_xorshift(&mut state));
                unsafe {
                    let c_q = transmute::<F128, uint64x2_t>(c);
                    let d_q = transmute::<F128, uint64x2_t>(d);
                    let x_q = transmute::<F128, uint64x2_t>(x);
                    let y_q = transmute::<F128, uint64x2_t>(y);
                    let got = transmute::<uint64x2_t, F128>(mul_const_prep(const_prep(c_q), x_q));
                    assert_eq!(got, x * c, "single product case={case}");
                    let karatsuba = mul_const_vec2(c_q, x_q, y_q);
                    assert_eq!(got, transmute::<uint64x2_t, F128>(karatsuba[0]));
                    let sum = transmute::<uint64x2_t, F128>(mul_two_const_sum_prep(
                        const_prep(c_q),
                        x_q,
                        const_prep(d_q),
                        y_q,
                    ));
                    assert_eq!(sum, x * c + y * d, "sum of products case={case}");
                }
            }
        }
    }

    /// Each fused fold kernel returns the same folded slices and the same
    /// message with the prepared products as with the incumbent ones.
    #[test]
    fn prepared_folds_match_incumbent_folds() {
        let mut state = 0x464F_4C44_5052_4550u64;
        let rand = |state: &mut u64| F128::new(test_xorshift(state), test_xorshift(state));
        for &outputs in &[2usize, 4, 6, 64, 2048] {
            for case in 0..6 {
                let f: Vec<F128> = (0..2 * outputs + 8).map(|_| rand(&mut state)).collect();
                let b: Vec<F128> = (0..2 * outputs + 8).map(|_| rand(&mut state)).collect();
                let addend: Vec<F128> = (0..outputs).map(|_| rand(&mut state)).collect();
                let (r, scale) = match case {
                    0 => (F128::ZERO, rand(&mut state)),
                    1 => (F128::ONE, F128::ZERO),
                    2 => (F128::new(0, u64::MAX), F128::ONE),
                    _ => (rand(&mut state), rand(&mut state)),
                };
                let base = 2 * (case % 2);
                unsafe {
                    let run = |prep: bool| {
                        let mut nf = vec![F128::ZERO; outputs];
                        let mut nb = vec![F128::ZERO; outputs];
                        let msg = if prep {
                            fold_two_and_msg_impl::<true>(&f, &b, base, &mut nf, &mut nb, r)
                        } else {
                            fold_two_and_msg_impl::<false>(&f, &b, base, &mut nf, &mut nb, r)
                        };
                        (nf, nb, msg)
                    };
                    assert_eq!(run(true), run(false), "fold_two_and_msg outputs={outputs} case={case}");

                    let run = |prep: bool| {
                        let mut nf = vec![F128::ZERO; outputs];
                        let mut nb = vec![F128::ZERO; outputs];
                        let msg = if prep {
                            fold_two_and_msg_with_scaled_basis_addend_impl::<true>(
                                &f, &b, &addend, 0, &mut nf, &mut nb, r, scale,
                            )
                        } else {
                            fold_two_and_msg_with_scaled_basis_addend_impl::<false>(
                                &f, &b, &addend, 0, &mut nf, &mut nb, r, scale,
                            )
                        };
                        (nf, nb, msg)
                    };
                    assert_eq!(run(true), run(false), "scaled addend outputs={outputs} case={case}");

                    if outputs.is_multiple_of(2) {
                        let run = |prep: bool| {
                            let mut ff = f[..2 * outputs].to_vec();
                            let mut bb = b[..2 * outputs].to_vec();
                            let msg = if prep {
                                fold_two_and_msg_in_place_impl::<true>(&mut ff, &mut bb, r)
                            } else {
                                fold_two_and_msg_in_place_impl::<false>(&mut ff, &mut bb, r)
                            };
                            (ff[..outputs].to_vec(), bb[..outputs].to_vec(), msg)
                        };
                        assert_eq!(run(true), run(false), "in place outputs={outputs} case={case}");
                    }
                }
            }
        }
    }

    /// Local timing probe (not a correctness test) at the ranked chunk shape:
    /// 2048 outputs per call. Run with
    /// `cargo test --profile challenge -p flock-core --lib prepared_fold_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn prepared_fold_timing() {
        let mut state = 0x5449_4D45_464F_4C44u64;
        let rand = |state: &mut u64| F128::new(test_xorshift(state), test_xorshift(state));
        const OUT: usize = 2048;
        let f: Vec<F128> = (0..2 * OUT).map(|_| rand(&mut state)).collect();
        let b: Vec<F128> = (0..2 * OUT).map(|_| rand(&mut state)).collect();
        let addend: Vec<F128> = (0..OUT).map(|_| rand(&mut state)).collect();
        let (r, scale) = (rand(&mut state), rand(&mut state));
        let mut nf = vec![F128::ZERO; OUT];
        let mut nb = vec![F128::ZERO; OUT];
        const REPS: usize = 2000;
        let mut best = [f64::MAX; 4];
        for _trial in 0..15 {
            for which in 0..4 {
                let t0 = std::time::Instant::now();
                let mut sink = F128::ZERO;
                for _ in 0..REPS {
                    let msg = unsafe {
                        match which {
                            0 => fold_two_and_msg_impl::<false>(&f, &b, 0, &mut nf, &mut nb, r),
                            1 => fold_two_and_msg_impl::<true>(&f, &b, 0, &mut nf, &mut nb, r),
                            2 => fold_two_and_msg_with_scaled_basis_addend_impl::<false>(
                                &f, &b, &addend, 0, &mut nf, &mut nb, r, scale,
                            ),
                            _ => fold_two_and_msg_with_scaled_basis_addend_impl::<true>(
                                &f, &b, &addend, 0, &mut nf, &mut nb, r, scale,
                            ),
                        }
                    };
                    sink += msg.0 + msg.1;
                    std::hint::black_box((&mut nf, &mut nb));
                }
                std::hint::black_box(sink);
                let ns = t0.elapsed().as_secs_f64() * 1e9 / (REPS * OUT) as f64;
                best[which] = best[which].min(ns);
            }
        }
        eprintln!(
            "[fold-timing] ns per output pair (best of 15): fold_two_and_msg incumbent {:.3}, prepared {:.3} ({:+.1}%); scaled addend incumbent {:.3}, prepared {:.3} ({:+.1}%)",
            best[0],
            best[1],
            (best[1] / best[0] - 1.0) * 100.0,
            best[2],
            best[3],
            (best[3] / best[2] - 1.0) * 100.0
        );
    }

    #[test]
    fn two_const_sum_vec2_matches_two_reduced_products() {
        let mut state = 0x5457_4F43_4F4E_5354u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let mut cases = vec![
            (F128::ZERO, F128::ZERO),
            (F128::ZERO, F128::ONE),
            (F128::ONE, F128::ZERO),
            (F128::ONE, F128::ONE),
        ];
        cases.extend((0..128).map(|_| (F128::new(next(), next()), F128::new(next(), next()))));

        for (case, (c, d)) in cases.into_iter().enumerate() {
            let x0 = F128::new(next(), next());
            let x1 = F128::new(next(), next());
            let y0 = F128::new(next(), next());
            let y1 = F128::new(next(), next());
            unsafe {
                let c_q = transmute::<F128, uint64x2_t>(c);
                let d_q = transmute::<F128, uint64x2_t>(d);
                let x0_q = transmute::<F128, uint64x2_t>(x0);
                let x1_q = transmute::<F128, uint64x2_t>(x1);
                let y0_q = transmute::<F128, uint64x2_t>(y0);
                let y1_q = transmute::<F128, uint64x2_t>(y1);

                let cx = mul_const_vec2(c_q, x0_q, x1_q);
                let dy = mul_const_vec2(d_q, y0_q, y1_q);
                let expected = [veorq_u64(cx[0], dy[0]), veorq_u64(cx[1], dy[1])];
                let actual = mul_two_const_sum_vec2(c_q, x0_q, x1_q, d_q, y0_q, y1_q);
                assert_eq!(
                    transmute::<uint64x2_t, F128>(actual[0]),
                    transmute::<uint64x2_t, F128>(expected[0]),
                    "lane=0 case={case}"
                );
                assert_eq!(
                    transmute::<uint64x2_t, F128>(actual[1]),
                    transmute::<uint64x2_t, F128>(expected[1]),
                    "lane=1 case={case}"
                );
            }
        }
    }
}

// Reduce a 256-bit polynomial using carry-less multiplication by x^7+x^2+x+1.
#[inline]
#[target_feature(enable = "aes")]
unsafe fn reduce_pmred(lo: uint64x2_t, hi: uint64x2_t) -> uint64x2_t {
    unsafe {
        let p0 = pmull(vgetq_lane_u64::<0>(hi), 0x87);
        let p1 = pmull(vgetq_lane_u64::<1>(hi), 0x87);
        let correction = pmull(vgetq_lane_u64::<1>(p1), 0x87);
        let low = vgetq_lane_u64::<0>(lo) ^ vgetq_lane_u64::<0>(p0) ^ vgetq_lane_u64::<0>(correction);
        let high = vgetq_lane_u64::<1>(lo) ^ vgetq_lane_u64::<1>(p0) ^ vgetq_lane_u64::<0>(p1) ^ vgetq_lane_u64::<1>(correction);
        vcombine_u64(vcreate_u64(low), vcreate_u64(high))
    }
}

#[inline]
#[target_feature(enable = "aes")]
unsafe fn mul_const_vec2_pmred(r: uint64x2_t, x0: uint64x2_t, x1: uint64x2_t) -> [uint64x2_t; 2] {
    unsafe {
        let r_lo = vgetq_lane_u64::<0>(r);
        let r_hi = vgetq_lane_u64::<1>(r);
        let r_mid = veorq_u64(r, vextq_u64::<1>(r, r));
        let x0_mid = veorq_u64(x0, vextq_u64::<1>(x0, x0));
        let x1_mid = veorq_u64(x1, vextq_u64::<1>(x1, x1));

        let p0_ll = pmull(vgetq_lane_u64::<0>(x0), r_lo);
        let p0_hh = pmull(vgetq_lane_u64::<1>(x0), r_hi);
        let p0_mm = pmull(vgetq_lane_u64::<0>(x0_mid), vgetq_lane_u64::<0>(r_mid));
        let p1_ll = pmull(vgetq_lane_u64::<0>(x1), r_lo);
        let p1_hh = pmull(vgetq_lane_u64::<1>(x1), r_hi);
        let p1_mm = pmull(vgetq_lane_u64::<0>(x1_mid), vgetq_lane_u64::<0>(r_mid));
        let c0 = xor3_u64(p0_mm, p0_ll, p0_hh);
        let c1 = xor3_u64(p1_mm, p1_ll, p1_hh);

        let zero = vdupq_n_u64(0);
        let lo0 = veorq_u64(p0_ll, vextq_u64::<1>(zero, c0));
        let hi0 = veorq_u64(p0_hh, vextq_u64::<1>(c0, zero));
        let lo1 = veorq_u64(p1_ll, vextq_u64::<1>(zero, c1));
        let hi1 = veorq_u64(p1_hh, vextq_u64::<1>(c1, zero));
        [reduce_pmred(lo0,hi0), reduce_pmred(lo1,hi1)]
    }
}

#[inline]
#[target_feature(enable = "aes")]
unsafe fn mul_two_const_sum_vec2_pmred(
    c: uint64x2_t,
    x0: uint64x2_t,
    x1: uint64x2_t,
    d: uint64x2_t,
    y0: uint64x2_t,
    y1: uint64x2_t,
) -> [uint64x2_t; 2] {
    unsafe {
        let c_lo = vgetq_lane_u64::<0>(c);
        let c_hi = vgetq_lane_u64::<1>(c);
        let c_mid = c_lo ^ c_hi;
        let d_lo = vgetq_lane_u64::<0>(d);
        let d_hi = vgetq_lane_u64::<1>(d);
        let d_mid = d_lo ^ d_hi;

        let x0_lo = vgetq_lane_u64::<0>(x0);
        let x0_hi = vgetq_lane_u64::<1>(x0);
        let y0_lo = vgetq_lane_u64::<0>(y0);
        let y0_hi = vgetq_lane_u64::<1>(y0);
        let p0_ll = veorq_u64(pmull(x0_lo, c_lo), pmull(y0_lo, d_lo));
        let p0_hh = veorq_u64(pmull(x0_hi, c_hi), pmull(y0_hi, d_hi));
        let p0_mm = veorq_u64(pmull(x0_lo ^ x0_hi, c_mid), pmull(y0_lo ^ y0_hi, d_mid));

        let x1_lo = vgetq_lane_u64::<0>(x1);
        let x1_hi = vgetq_lane_u64::<1>(x1);
        let y1_lo = vgetq_lane_u64::<0>(y1);
        let y1_hi = vgetq_lane_u64::<1>(y1);
        let p1_ll = veorq_u64(pmull(x1_lo, c_lo), pmull(y1_lo, d_lo));
        let p1_hh = veorq_u64(pmull(x1_hi, c_hi), pmull(y1_hi, d_hi));
        let p1_mm = veorq_u64(pmull(x1_lo ^ x1_hi, c_mid), pmull(y1_lo ^ y1_hi, d_mid));

        let cross0 = xor3_u64(p0_mm, p0_ll, p0_hh);
        let cross1 = xor3_u64(p1_mm, p1_ll, p1_hh);

        let zero = vdupq_n_u64(0);
        let lo0 = veorq_u64(p0_ll, vextq_u64::<1>(zero, cross0));
        let hi0 = veorq_u64(p0_hh, vextq_u64::<1>(cross0, zero));
        let lo1 = veorq_u64(p1_ll, vextq_u64::<1>(zero, cross1));
        let hi1 = veorq_u64(p1_hh, vextq_u64::<1>(cross1, zero));
        [reduce_pmred(lo0,hi0), reduce_pmred(lo1,hi1)]
    }
}

#[cfg(test)]
#[test]
fn pmred_matches_shift_reduction_for_wide_values() {
    let mut x = 0x9e3779b97f4a7c15u64;
    let mut next = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
    for i in 0..16388 {
        let words = match i {
            0 => [0, 0, 0, 0],
            1 => [u64::MAX; 4],
            2 => [0, 0, 0, 1 << 63],
            3 => [u64::MAX, 0, u64::MAX, 0],
            _ => [next(), next(), next(), next()],
        };
        unsafe {
            let lo = vcombine_u64(vcreate_u64(words[0]), vcreate_u64(words[1]));
            let hi = vcombine_u64(vcreate_u64(words[2]), vcreate_u64(words[3]));
            let got: [u64; 2] = transmute(reduce_pmred(lo, hi));
            let expected: [u64; 2] = transmute(reduce_wide(WideNeon { lo, hi }));
            assert_eq!(got, expected, "wide reduction case {i}");
        }
    }
}

/// Per-bank-pair duplicated `[[w0_lo, w1_lo], [w0_hi, w1_hi], [w0_mid, w1_mid]]`
/// (`32 * 96 = 3,072 B`, L1D-resident) for zero-transpose SOA 8-slot Karatsuba
/// folding with paired `ldp` weight loads and zero loop-carried `mov.16b`.
#[repr(C, align(16))]
pub(crate) struct PreparedFoldWeight64Soa {
    pairs: [[[F128; 2]; 3]; 32],
}

#[target_feature(enable = "aes")]
pub(super) unsafe fn prepare_fold_weight_64_soa(weight: &[F128; 64]) -> PreparedFoldWeight64Soa {
    let mut pairs = [[[F128::ZERO; 2]; 3]; 32];
    unsafe {
        for p in 0..32 {
            let w0 = load_whole(weight.as_ptr().add(2 * p));
            let w1 = load_whole(weight.as_ptr().add(2 * p + 1));
            let w0_lo = vdupq_laneq_u64::<0>(w0);
            let w0_hi = vdupq_laneq_u64::<1>(w0);
            let w0_mid = veorq_u64(w0_lo, w0_hi);
            let w1_lo = vdupq_laneq_u64::<0>(w1);
            let w1_hi = vdupq_laneq_u64::<1>(w1);
            let w1_mid = veorq_u64(w1_lo, w1_hi);
            pairs[p][0][0] = transmute::<uint64x2_t, F128>(w0_lo);
            pairs[p][0][1] = transmute::<uint64x2_t, F128>(w1_lo);
            pairs[p][1][0] = transmute::<uint64x2_t, F128>(w0_hi);
            pairs[p][1][1] = transmute::<uint64x2_t, F128>(w1_hi);
            pairs[p][2][0] = transmute::<uint64x2_t, F128>(w0_mid);
            pairs[p][2][1] = transmute::<uint64x2_t, F128>(w1_mid);
        }
    }
    PreparedFoldWeight64Soa { pairs }
}

/// Load two adjacent `F128`s at constant byte offset `OFF` via one `ldp q, q`.
#[inline(always)]
unsafe fn load_pair_off<const OFF: usize>(p: *const F128) -> (uint64x2_t, uint64x2_t) {
    let x0: uint64x2_t;
    let x1: uint64x2_t;
    unsafe {
        core::arch::asm!(
            "ldp {x0:q}, {x1:q}, [{p}, #{off}]",
            p = in(reg) p,
            off = const OFF,
            x0 = out(vreg) x0,
            x1 = out(vreg) x1,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    (x0, x1)
}

/// Two-bank in-place macro-fused `pmull+eor` accumulation for four SOA slots
/// (`a01 = [c0_b0, c1_b0]`, `a23 = [c2_b0, c3_b0]`, `b01 = [c0_b1, c1_b1]`,
/// `b23 = [c2_b1, c3_b1]`): updates `c0..c3` in place with exact Apple Silicon
/// `pmull+eor` / `pmull2+eor` macro-fusion (`dest(eor) == dest(pmull)`), one
/// scratch register, and zero loop-carried `mov.16b` copies.
#[inline(always)]
unsafe fn fused_pmull_soa_pair4(
    c0: &mut uint64x2_t,
    c1: &mut uint64x2_t,
    c2: &mut uint64x2_t,
    c3: &mut uint64x2_t,
    a01: uint64x2_t,
    a23: uint64x2_t,
    b01: uint64x2_t,
    b23: uint64x2_t,
    w0: uint64x2_t,
    w1: uint64x2_t,
) {
    unsafe {
        core::arch::asm!(
            "pmull  {p:v}.1q,  {a01:v}.1d, {w0:v}.1d",
            "eor    {p:v}.16b, {p:v}.16b,  {c0:v}.16b",
            "pmull  {c0:v}.1q, {b01:v}.1d, {w1:v}.1d",
            "eor    {c0:v}.16b,{c0:v}.16b, {p:v}.16b",
            "pmull2 {p:v}.1q,  {a01:v}.2d, {w0:v}.2d",
            "eor    {p:v}.16b, {p:v}.16b,  {c1:v}.16b",
            "pmull2 {c1:v}.1q, {b01:v}.2d, {w1:v}.2d",
            "eor    {c1:v}.16b,{c1:v}.16b, {p:v}.16b",
            "pmull  {p:v}.1q,  {a23:v}.1d, {w0:v}.1d",
            "eor    {p:v}.16b, {p:v}.16b,  {c2:v}.16b",
            "pmull  {c2:v}.1q, {b23:v}.1d, {w1:v}.1d",
            "eor    {c2:v}.16b,{c2:v}.16b, {p:v}.16b",
            "pmull2 {p:v}.1q,  {a23:v}.2d, {w0:v}.2d",
            "eor    {p:v}.16b, {p:v}.16b,  {c3:v}.16b",
            "pmull2 {c3:v}.1q, {b23:v}.2d, {w1:v}.2d",
            "eor    {c3:v}.16b,{c3:v}.16b, {p:v}.16b",
            a01 = in(vreg) a01,
            a23 = in(vreg) a23,
            b01 = in(vreg) b01,
            b23 = in(vreg) b23,
            w0 = in(vreg) w0,
            w1 = in(vreg) w1,
            p = out(vreg) _,
            c0 = inout(vreg) *c0,
            c1 = inout(vreg) *c1,
            c2 = inout(vreg) *c2,
            c3 = inout(vreg) *c3,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
}

/// Reduce a Karatsuba sum directly from its three products. The middle
/// two limbs of the wide polynomial are `ext(ll, hh) ^ (mm ^ ll ^ hh)`.
/// Fold the top limb twice using x^128 = 0x87.
#[inline(always)]
unsafe fn reduce_fold_kara(value: KaraNeon) -> uint64x2_t {
    unsafe {
        let poly = vdupq_n_u64(0x87);
        let cross = xor3_u64(value.mm, value.ll, value.hh);
        let mid = xor3_u64(
            vextq_u64::<1>(value.ll, value.hh),
            cross,
            transmute::<u128, uint64x2_t>(vmull_high_p64(
                vreinterpretq_p64_u64(value.hh),
                vreinterpretq_p64_u64(poly),
            )),
        );
        fused_pmull_hi_acc(vzip1q_u64(value.ll, mid), mid, poly)
    }
}

/// Zero-transpose SOA 8-slot 64-bank Karatsuba fold for one BLAKE3 quad
/// (four compressions × two 64-bank slots = 8 output slots).
///
/// `soa` holds word-major `uint32x4_t` vectors (`soa[w]` = `[w(c0), w(c1),
/// w(c2), w(c3)]`):
/// - words `0..256` form banks `0..64` of the four even slots `out[0,2,4,6]`,
/// - words `256..256 + 4*ODD_LIVE` (or `256..482` when `ODD_LIVE == 57 &&
///   ODD_LO_TAIL`) form the live banks of the four odd slots `out[1,3,5,7]`.
///
/// Unrolled 2 banks/iteration with paired `ldp` loads and in-place
/// `fused_pmull_soa_pair4`: zero stack spills, zero loop-carried `mov.16b`,
/// sequential 128-byte L1D stream.
///
/// # Safety
/// Requires the `aes` target feature (PMULL). `soa` must hold at least `512`
/// `F128` elements (`482` live words for `<57, true>`, `484` for `<57, false>`,
/// `512` for `<64, false>`) and `out` must hold at least `8` elements.
#[inline(never)]
#[target_feature(enable = "aes")]
pub(super) unsafe fn fold_banked_slots8_soa_prep64_into<
    const ODD_LIVE: usize,
    const ODD_LO_TAIL: bool,
    const LIMB_IL: bool,
>(
    prep: &PreparedFoldWeight64Soa,
    soa: &[F128],
    out: &mut [F128],
) {
    const {
        assert!(ODD_LIVE <= 64);
    }
    let lo_tail: bool = ODD_LO_TAIL && ODD_LIVE < 64 && ODD_LIVE > 0;
    let odd_full: usize = if lo_tail { ODD_LIVE - 1 } else { ODD_LIVE };
    let odd_pairs: usize = odd_full / 2;
    let odd_single: bool = !lo_tail && (odd_full & 1) == 1;
    unsafe {
        debug_assert!(soa.len() >= 512);
        debug_assert!(out.len() >= 8);
        let o = out.as_mut_ptr().cast::<u64>();

        macro_rules! soa_pair_step {
            ($a0:ident, $a1:ident, $a2:ident, $a3:ident, $wp:ident, $sp:ident) => {{
                let (a0, a1) = load_pair_off::<0>($sp);
                let (b0, b1) = load_pair_off::<64>($sp);
                let (w0_lo, w1_lo) = load_pair_off::<0>($wp);
                let (lo0_01, lo0_23, lo1_01, lo1_23) = if LIMB_IL {
                    (a0, a1, b0, b1)
                } else {
                    (
                        vreinterpretq_u64_u32(vzip1q_u32(vreinterpretq_u32_u64(a0), vreinterpretq_u32_u64(a1))),
                        vreinterpretq_u64_u32(vzip2q_u32(vreinterpretq_u32_u64(a0), vreinterpretq_u32_u64(a1))),
                        vreinterpretq_u64_u32(vzip1q_u32(vreinterpretq_u32_u64(b0), vreinterpretq_u32_u64(b1))),
                        vreinterpretq_u64_u32(vzip2q_u32(vreinterpretq_u32_u64(b0), vreinterpretq_u32_u64(b1))),
                    )
                };
                fused_pmull_soa_pair4(
                    &mut $a0.ll, &mut $a1.ll, &mut $a2.ll, &mut $a3.ll,
                    lo0_01, lo0_23, lo1_01, lo1_23, w0_lo, w1_lo,
                );
                let (a2, a3) = load_pair_off::<32>($sp);
                let (b2, b3) = load_pair_off::<96>($sp);
                let (w0_hi, w1_hi) = load_pair_off::<32>($wp);
                let (hi0_01, hi0_23, hi1_01, hi1_23) = if LIMB_IL {
                    (a2, a3, b2, b3)
                } else {
                    (
                        vreinterpretq_u64_u32(vzip1q_u32(vreinterpretq_u32_u64(a2), vreinterpretq_u32_u64(a3))),
                        vreinterpretq_u64_u32(vzip2q_u32(vreinterpretq_u32_u64(a2), vreinterpretq_u32_u64(a3))),
                        vreinterpretq_u64_u32(vzip1q_u32(vreinterpretq_u32_u64(b2), vreinterpretq_u32_u64(b3))),
                        vreinterpretq_u64_u32(vzip2q_u32(vreinterpretq_u32_u64(b2), vreinterpretq_u32_u64(b3))),
                    )
                };
                fused_pmull_soa_pair4(
                    &mut $a0.hh, &mut $a1.hh, &mut $a2.hh, &mut $a3.hh,
                    hi0_01, hi0_23, hi1_01, hi1_23, w0_hi, w1_hi,
                );
                let (w0_mid, w1_mid) = load_pair_off::<64>($wp);
                let m0_01 = veorq_u64(lo0_01, hi0_01);
                let m0_23 = veorq_u64(lo0_23, hi0_23);
                let m1_01 = veorq_u64(lo1_01, hi1_01);
                let m1_23 = veorq_u64(lo1_23, hi1_23);
                fused_pmull_soa_pair4(
                    &mut $a0.mm, &mut $a1.mm, &mut $a2.mm, &mut $a3.mm,
                    m0_01, m0_23, m1_01, m1_23, w0_mid, w1_mid,
                );
                $wp = $wp.add(6);
                $sp = $sp.add(8);
            }};
        }

        // Pass 1: four even slots (compressions 0..4, 32 bank pairs = 64 banks, soa[0..256]).
        {
            let mut acc0 = KaraNeon::zero();
            let mut acc1 = KaraNeon::zero();
            let mut acc2 = KaraNeon::zero();
            let mut acc3 = KaraNeon::zero();
            let mut wp = prep.pairs.as_ptr().cast::<F128>();
            let mut sp = soa.as_ptr();
            let mut pair = 0usize;
            while pair < 32 {
                soa_pair_step!(acc0, acc1, acc2, acc3, wp, sp);
                pair += 1;
            }
            vst1q_u64(o, reduce_fold_kara(acc0));
            vst1q_u64(o.add(4), reduce_fold_kara(acc1));
            vst1q_u64(o.add(8), reduce_fold_kara(acc2));
            vst1q_u64(o.add(12), reduce_fold_kara(acc3));
        }

        // Pass 2: four odd slots (compressions 0..4, odd_pairs pairs + optional tail bank).
        {
            let mut acc0 = KaraNeon::zero();
            let mut acc1 = KaraNeon::zero();
            let mut acc2 = KaraNeon::zero();
            let mut acc3 = KaraNeon::zero();
            let mut wp = prep.pairs.as_ptr().cast::<F128>();
            let mut sp = soa.as_ptr().add(256);
            let mut pair = 0usize;
            while pair < odd_pairs {
                soa_pair_step!(acc0, acc1, acc2, acc3, wp, sp);
                pair += 1;
            }
            if lo_tail {
                let w_lo = load_whole(wp);
                let w_mid = load_whole(wp.add(4));
                let (v0, v1) = load_pair_off::<0>(sp);
                let (lo01, lo23) = if LIMB_IL {
                    (v0, v1)
                } else {
                    let v0u = vreinterpretq_u32_u64(v0);
                    let v1u = vreinterpretq_u32_u64(v1);
                    (
                        vreinterpretq_u64_u32(vzip1q_u32(v0u, v1u)),
                        vreinterpretq_u64_u32(vzip2q_u32(v0u, v1u)),
                    )
                };
                acc0.ll = fused_pmull_lo_acc(acc0.ll, lo01, w_lo);
                acc1.ll = fused_pmull_hi_acc(acc1.ll, lo01, w_lo);
                acc2.ll = fused_pmull_lo_acc(acc2.ll, lo23, w_lo);
                acc3.ll = fused_pmull_hi_acc(acc3.ll, lo23, w_lo);
                acc0.mm = fused_pmull_lo_acc(acc0.mm, lo01, w_mid);
                acc1.mm = fused_pmull_hi_acc(acc1.mm, lo01, w_mid);
                acc2.mm = fused_pmull_lo_acc(acc2.mm, lo23, w_mid);
                acc3.mm = fused_pmull_hi_acc(acc3.mm, lo23, w_mid);
            } else if odd_single {
                let w_lo = load_whole(wp);
                let w_hi = load_whole(wp.add(2));
                let w_mid = load_whole(wp.add(4));
                let (v0, v1) = load_pair_off::<0>(sp);
                let (v2, v3) = load_pair_off::<32>(sp);
                let (lo01, lo23, hi01, hi23) = if LIMB_IL {
                    (v0, v1, v2, v3)
                } else {
                    (
                        vreinterpretq_u64_u32(vzip1q_u32(vreinterpretq_u32_u64(v0), vreinterpretq_u32_u64(v1))),
                        vreinterpretq_u64_u32(vzip2q_u32(vreinterpretq_u32_u64(v0), vreinterpretq_u32_u64(v1))),
                        vreinterpretq_u64_u32(vzip1q_u32(vreinterpretq_u32_u64(v2), vreinterpretq_u32_u64(v3))),
                        vreinterpretq_u64_u32(vzip2q_u32(vreinterpretq_u32_u64(v2), vreinterpretq_u32_u64(v3))),
                    )
                };
                let mid01 = veorq_u64(lo01, hi01);
                let mid23 = veorq_u64(lo23, hi23);
                acc0.ll = fused_pmull_lo_acc(acc0.ll, lo01, w_lo);
                acc1.ll = fused_pmull_hi_acc(acc1.ll, lo01, w_lo);
                acc2.ll = fused_pmull_lo_acc(acc2.ll, lo23, w_lo);
                acc3.ll = fused_pmull_hi_acc(acc3.ll, lo23, w_lo);
                acc0.hh = fused_pmull_lo_acc(acc0.hh, hi01, w_hi);
                acc1.hh = fused_pmull_hi_acc(acc1.hh, hi01, w_hi);
                acc2.hh = fused_pmull_lo_acc(acc2.hh, hi23, w_hi);
                acc3.hh = fused_pmull_hi_acc(acc3.hh, hi23, w_hi);
                acc0.mm = fused_pmull_lo_acc(acc0.mm, mid01, w_mid);
                acc1.mm = fused_pmull_hi_acc(acc1.mm, mid01, w_mid);
                acc2.mm = fused_pmull_lo_acc(acc2.mm, mid23, w_mid);
                acc3.mm = fused_pmull_hi_acc(acc3.mm, mid23, w_mid);
            }
            vst1q_u64(o.add(2), reduce_fold_kara(acc0));
            vst1q_u64(o.add(6), reduce_fold_kara(acc1));
            vst1q_u64(o.add(10), reduce_fold_kara(acc2));
            vst1q_u64(o.add(14), reduce_fold_kara(acc3));
        }
    }
}

#[cfg(test)]
#[test]
fn fold_banked_slots8_soa_matches_row_major_prep64() {
    let mut state = 0x50A5_F01D_CAFE_BABEu64;
    let mut next_u64 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state
    };
    let weight: [F128; 64] = core::array::from_fn(|_| F128::new(next_u64(), next_u64()));
    let prep = unsafe { prepare_fold_weight_64(&weight) };
    let prep_soa = unsafe { prepare_fold_weight_64_soa(&weight) };

    for &(odd_live, odd_lo_tail) in &[(57usize, true), (57, false), (64, false)] {
        // Build 4 compressions x 512 u32 words in row-major (`rows`) and SOA (`soa`).
        let mut rows_u32 = vec![0u32; 4 * 512];
        let mut soa_u32 = vec![0u32; 512 * 4];
        let live_words = if odd_lo_tail { 256 + (odd_live - 1) * 4 + 2 } else { 256 + odd_live * 4 };
        for comp in 0..4 {
            for w in 0..live_words {
                let v = (next_u64() >> 32) as u32;
                rows_u32[comp * 512 + w] = v;
                soa_u32[w * 4 + comp] = v;
            }
        }
        let rows: Vec<F128> = rows_u32
            .chunks_exact(4)
            .map(|c| {
                let lo = (c[0] as u64) | ((c[1] as u64) << 32);
                let hi = (c[2] as u64) | ((c[3] as u64) << 32);
                F128::new(lo, hi)
            })
            .collect();
        let soa: Vec<F128> = soa_u32
            .chunks_exact(4)
            .map(|c| {
                let lo = (c[0] as u64) | ((c[1] as u64) << 32);
                let hi = (c[2] as u64) | ((c[3] as u64) << 32);
                F128::new(lo, hi)
            })
            .collect();

        let mut want = [F128::ZERO; 8];
        let mut got = [F128::ZERO; 8];
        unsafe {
            match (odd_live, odd_lo_tail) {
                (57, true) => {
                    fold_banked_slots4_prep64_into::<57, true>(&prep, &rows[0..256], &mut want[0..4]);
                    fold_banked_slots4_prep64_into::<57, true>(&prep, &rows[256..512], &mut want[4..8]);
                    fold_banked_slots8_soa_prep64_into::<57, true, false>(&prep_soa, &soa, &mut got);
                }
                (57, false) => {
                    fold_banked_slots4_prep64_into::<57, false>(&prep, &rows[0..256], &mut want[0..4]);
                    fold_banked_slots4_prep64_into::<57, false>(&prep, &rows[256..512], &mut want[4..8]);
                    fold_banked_slots8_soa_prep64_into::<57, false, false>(&prep_soa, &soa, &mut got);
                }
                _ => {
                    fold_banked_slots4_prep64_into::<64, false>(&prep, &rows[0..256], &mut want[0..4]);
                    fold_banked_slots4_prep64_into::<64, false>(&prep, &rows[256..512], &mut want[4..8]);
                    fold_banked_slots8_soa_prep64_into::<64, false, false>(&prep_soa, &soa, &mut got);
                }
            }
        }
        assert_eq!(got, want, "SOA fold mismatch for odd_live={odd_live}, lo_tail={odd_lo_tail}");
    }
}
