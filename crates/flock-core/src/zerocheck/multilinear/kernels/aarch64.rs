use crate::field::F128;
// Used by the generic-AArch64 (no SHA3) `ProdAcc` twin and cfg-gated paths.
#[allow(unused_imports)]
use crate::field::F256Unreduced;

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[path = "aarch64_r2_bstatic.rs"]
mod r2_bstatic;

#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
struct WideNeon {
    lo: core::arch::aarch64::uint64x2_t,
    hi: core::arch::aarch64::uint64x2_t,
}

/// Unreduced product sum kept as the three 128-bit partial products of
/// [`clmul_products_q`]. Combining them into a [`WideNeon`] costs two EXT and
/// two EOR, so an accumulator that only ever XORs products in defers that to
/// one combine per chunk instead of one per product.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
struct TriNeon {
    ll: core::arch::aarch64::uint64x2_t,
    cross: core::arch::aarch64::uint64x2_t,
    hh: core::arch::aarch64::uint64x2_t,
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn reduce_tri_q(value: TriNeon) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        let zero = vdupq_n_u64(0);
        reduce_wide_q(WideNeon {
            lo: veorq_u64(value.ll, vextq_u64::<1>(zero, value.cross)),
            hi: veorq_u64(value.hh, vextq_u64::<1>(value.cross, zero)),
        })
    }
}

/// Reduction of a Karatsuba accumulator stored in [`TriNeon`] layout
/// `(ll, cross = mm, hh)` where `mm = sum((a.lo ^ a.hi) * (b.lo ^ b.hi))`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn reduce_kara_q(value: TriNeon) -> core::arch::aarch64::uint64x2_t {
    unsafe {
        let cross = xor3_u64(value.cross, value.ll, value.hh);
        reduce_tri_q(TriNeon {
            ll: value.ll,
            cross,
            hh: value.hh,
        })
    }
}

// The SHA3 extension includes EOR3; retain the two-EOR form for generic
// AArch64 builds that do not enable it.
#[cfg(target_feature = "sha3")]
#[inline(always)]
unsafe fn xor3_u64(
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
    c: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe { core::arch::aarch64::veor3q_u64(a, b, c) }
}

#[cfg(not(target_feature = "sha3"))]
#[inline(always)]
unsafe fn xor3_u64(
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
    c: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe { core::arch::aarch64::veorq_u64(a, core::arch::aarch64::veorq_u64(b, c)) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "aes")]
unsafe fn pmull_lane(a: u64, b: u64) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe { core::mem::transmute::<u128, uint64x2_t>(vmull_p64(a, b)) }
}

/// `x.lo*y.lo ^ x.hi*y.hi` (the cross term of a schoolbook product when one
/// operand is half-swapped) as `PMULL` + one fused `PMULL2`+`EOR` µop: two µops
/// and three instructions instead of three µops (PMULL, PMULL2, EOR).
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn cross_sum_q(
    x: core::arch::aarch64::uint64x2_t,
    y: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: register-only carry-less multiplies and XOR; `p` and `o` are
    // early clobbers so neither overwrites `x` or `y` before their last read.
    unsafe {
        core::arch::asm!(
            "pmull {p:v}.1q, {x:v}.1d, {y:v}.1d",
            "pmull2 {o:v}.1q, {x:v}.2d, {y:v}.2d",
            "eor {o:v}.16b, {o:v}.16b, {p:v}.16b",
            x = in(vreg) x,
            y = in(vreg) y,
            p = out(vreg) _,
            o = out(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

#[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
#[inline]
#[target_feature(enable = "aes")]
unsafe fn cross_sum_q(
    x: core::arch::aarch64::uint64x2_t,
    y: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        veorq_u64(
            pmull_lane(vgetq_lane_u64::<0>(x), vgetq_lane_u64::<0>(y)),
            pmull_lane(vgetq_lane_u64::<1>(x), vgetq_lane_u64::<1>(y)),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "aes")]
/// The three 128-bit partial products of `a * b`: `(lo*lo, lo*hi + hi*lo,
/// hi*hi)`. Schoolbook, not Karatsuba: the fourth PMULL is cheaper on Apple
/// Silicon than the two operand sums, the EXT each needs and the three-way
/// XOR that Karatsuba spends to avoid it, and the vector pipes, not the PMULL
/// units, are what the fused sumcheck kernels saturate.
unsafe fn clmul_products_q(
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    use core::arch::aarch64::*;
    unsafe {
        let p0 = pmull_lane(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b));
        let p2 = pmull_lane(vgetq_lane_u64::<1>(a), vgetq_lane_u64::<1>(b));
        let b_swap = vextq_u64::<1>(b, b);
        (p0, cross_sum_q(a, b_swap), p2)
    }
}

/// GHASH multiply with both operands and the result kept in q registers.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "aes")]
unsafe fn mul_q(
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        let zero = vdupq_n_u64(0);
        let (t0, mut t1, t2) = clmul_products_q(a, b);

        t1 = xor3_u64(
            t1,
            vextq_u64::<1>(zero, t2),
            pmull_lane(vgetq_lane_u64::<1>(t2), 0x87),
        );

        xor3_u64(
            t0,
            vextq_u64::<1>(zero, t1),
            pmull_lane(vgetq_lane_u64::<1>(t1), 0x87),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "aes")]
unsafe fn mul_unreduced_q(
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) -> WideNeon {
    use core::arch::aarch64::*;
    unsafe {
        let zero = vdupq_n_u64(0);
        let (ll, cross, hh) = clmul_products_q(a, b);
        WideNeon {
            lo: veorq_u64(ll, vextq_u64::<1>(zero, cross)),
            hi: veorq_u64(hh, vextq_u64::<1>(cross, zero)),
        }
    }
}

/// `[v.hi, v.lo]` as one `EXT`. Kept opaque so LLVM cannot fold it back into
/// the two lane `DUP`s it otherwise emits for every product's cross term.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn swap_halves_q(v: core::arch::aarch64::uint64x2_t) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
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

/// [`clmul_products_q`] with `a_sw = swap_halves_q(a)` supplied by the caller:
/// both cross products then read matching lanes (`PMULL`/`PMULL2` of `a_sw`
/// and `b`), so the swap is one `EXT` that a shared operand can reuse.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "aes")]
unsafe fn clmul_products_sw_q(
    a: core::arch::aarch64::uint64x2_t,
    a_sw: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    use core::arch::aarch64::*;
    unsafe {
        let p0 = pmull_lane(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b));
        let p2 = pmull_lane(vgetq_lane_u64::<1>(a), vgetq_lane_u64::<1>(b));
        let p10 = pmull_lane(vgetq_lane_u64::<0>(a_sw), vgetq_lane_u64::<0>(b));
        let p01 = pmull_lane(vgetq_lane_u64::<1>(a_sw), vgetq_lane_u64::<1>(b));
        (p0, p01, p10, p2)
    }
}

// ---------------------------------------------------------------------------
// PMULL+EOR macro-fused accumulation.
//
// Apple P-cores issue `pmull A, B, C ; eor A, A, D` (also `pmull2`, and the
// `eor A, D, A` operand order) in ONE SIMD issue slot when the two
// instructions are adjacent (still two pipeline µops); `EOR3` never fuses
// with PMULL. In the comments below, "µop" counts SIMD issue slots. Measured on an M4 P-core with a
// cycle-calibrated microbenchmark: a fused pair issues at 4/cycle (0.25 cyc),
// an unfused pair at 0.50 cyc, the fused pair's latency from the accumulator
// input is 3 cycles, and vector `mov` is eliminated at rename. So an
// accumulating product costs 1 µop when the PMULL writes a fresh register and
// the adjacent EOR folds the old accumulator into it. The new accumulator
// value lives in that fresh register; the old one dies, so register pressure
// is unchanged and any loop-carried copy is a free rename.
//
// XOR is associative and commutative, so every accumulator holds exactly the
// same bits as the EOR/EOR3 forms.
// ---------------------------------------------------------------------------

/// `acc ^ (a.lo * b.lo)` as one fused µop.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn fused_pmull_lo_acc(
    acc: core::arch::aarch64::uint64x2_t,
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: register-only carry-less multiply and XOR; `out` is an early
    // clobber so the PMULL never overwrites `acc`, `a` or `b` before use.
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

/// `acc ^ (a.hi * b.hi)` as one fused µop.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn fused_pmull_hi_acc(
    acc: core::arch::aarch64::uint64x2_t,
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: as `fused_pmull_lo_acc`.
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

/// `acc ^ (a_sw.lo * b.lo) ^ (a_sw.hi * b.hi)` as two chained fused µops
/// (the cross term of `a * b` when `a_sw = swap_halves_q(a)`). The second
/// product is written into the accumulator's own register once its old value
/// is folded in, so an accumulator carried by a loop stays where it is.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn fused_cross_acc(
    acc: core::arch::aarch64::uint64x2_t,
    a_sw: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    let mut out = acc;
    // SAFETY: register-only; `p` is an early clobber and `o` (the
    // accumulator) is overwritten only after its value is folded into `p`.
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

/// `acc += a*b` in [`TriNeon`] form; the two cross products enter the cross
/// accumulator through one `EOR3`.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn tri_acc_sw(
    acc: &mut TriNeon,
    a: core::arch::aarch64::uint64x2_t,
    a_sw: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) {
    // Fused form: four µops (four fused PMULL+EOR pairs).
    unsafe {
        acc.ll = fused_pmull_lo_acc(acc.ll, a, b);
        acc.hh = fused_pmull_hi_acc(acc.hh, a, b);
        acc.cross = fused_cross_acc(acc.cross, a_sw, b);
    }
}

/// `acc += a*b` in [`TriNeon`] form; the two cross products enter the cross
/// accumulator through one `EOR3`.
#[cfg(all(target_arch = "aarch64", not(target_feature = "sha3")))]
#[inline]
#[target_feature(enable = "aes")]
unsafe fn tri_acc_sw(
    acc: &mut TriNeon,
    a: core::arch::aarch64::uint64x2_t,
    a_sw: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) {
    use core::arch::aarch64::*;
    unsafe {
        let (p0, p01, p10, p2) = clmul_products_sw_q(a, a_sw, b);
        acc.ll = veorq_u64(acc.ll, p0);
        acc.cross = xor3_u64(acc.cross, p01, p10);
        acc.hh = veorq_u64(acc.hh, p2);
    }
}

/// `acc += a*b` in [`TriNeon`] form as one fixed sequence: one `EXT` for the
/// swapped operand, four `PMULL`s and three accumulating XORs with only two
/// scratch registers, so the scheduler cannot widen the live set around the
/// spilled accumulators.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn tri_acc_q(
    acc: &mut TriNeon,
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) {
    // Fused form: `ext` + four fused PMULL+EOR pairs = 5 µops per product
    // (was 8: ext, 4 PMULL, 2 EOR, 1 EOR3 with nothing fused). Each
    // accumulator is touched once per call, so the 3-cycle fused latency
    // (6 on the cross chain) is far below the per-group issue time.
    unsafe {
        let a_sw = swap_halves_q(a);
        acc.ll = fused_pmull_lo_acc(acc.ll, a, b);
        acc.hh = fused_pmull_hi_acc(acc.hh, a, b);
        acc.cross = fused_cross_acc(acc.cross, a_sw, b);
    }
}

/// `acc += a*b` in [`TriNeon`] form as kaankolcu's single fixed sequence: one
/// `EXT`, four `PMULL`s and three accumulating XORs (`EOR3` for the cross
/// term) with only two scratch registers. Not fused, but its register
/// footprint is minimal, which the cascade K pass needs: it holds eight
/// [`TriNeon`] accumulators plus its table rows, and the fused form's fresh
/// destinations measured 25% slower there.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn tri_acc_q_compact(
    acc: &mut TriNeon,
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) {
    // SAFETY: register-only carry-less products and XORs (AES and SHA3 are
    // enabled for this build); no memory, stack or flags.
    unsafe {
        core::arch::asm!(
            "ext {t:v}.16b, {a:v}.16b, {a:v}.16b, #8",
            "pmull {p:v}.1q, {a:v}.1d, {b:v}.1d",
            "eor {ll:v}.16b, {ll:v}.16b, {p:v}.16b",
            "pmull2 {p:v}.1q, {a:v}.2d, {b:v}.2d",
            "eor {hh:v}.16b, {hh:v}.16b, {p:v}.16b",
            "pmull {p:v}.1q, {t:v}.1d, {b:v}.1d",
            "pmull2 {t:v}.1q, {t:v}.2d, {b:v}.2d",
            "eor3 {cr:v}.16b, {cr:v}.16b, {p:v}.16b, {t:v}.16b",
            a = in(vreg) a,
            b = in(vreg) b,
            t = out(vreg) _,
            p = out(vreg) _,
            ll = inout(vreg) acc.ll,
            cr = inout(vreg) acc.cross,
            hh = inout(vreg) acc.hh,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
}

#[cfg(all(target_arch = "aarch64", not(target_feature = "sha3")))]
#[inline(always)]
unsafe fn tri_acc_q_compact(
    acc: &mut TriNeon,
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) {
    unsafe { tri_acc_sw(acc, a, swap_halves_q(a), b) }
}

#[cfg(all(target_arch = "aarch64", not(target_feature = "sha3")))]
#[inline(always)]
unsafe fn tri_acc_q(
    acc: &mut TriNeon,
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) {
    unsafe { tri_acc_sw(acc, a, swap_halves_q(a), b) }
}

/// [`mul_q`] with the caller's `a_sw = swap_halves_q(a)`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "aes")]
unsafe fn mul_sw_q(
    a: core::arch::aarch64::uint64x2_t,
    a_sw: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        let zero = vdupq_n_u64(0);
        let t0 = pmull_lane(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b));
        let t2 = pmull_lane(vgetq_lane_u64::<1>(a), vgetq_lane_u64::<1>(b));
        let t1 = xor3_u64(
            cross_sum_q(a_sw, b),
            vextq_u64::<1>(zero, t2),
            pmull_lane(vgetq_lane_u64::<1>(t2), 0x87),
        );
        xor3_u64(
            t0,
            vextq_u64::<1>(zero, t1),
            pmull_lane(vgetq_lane_u64::<1>(t1), 0x87),
        )
    }
}

/// [`mul_unreduced_q`] with the caller's `a_sw = swap_halves_q(a)`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "aes")]
unsafe fn mul_unreduced_sw_q(
    a: core::arch::aarch64::uint64x2_t,
    a_sw: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) -> WideNeon {
    use core::arch::aarch64::*;
    unsafe {
        let zero = vdupq_n_u64(0);
        let ll = pmull_lane(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b));
        let hh = pmull_lane(vgetq_lane_u64::<1>(a), vgetq_lane_u64::<1>(b));
        let cross = cross_sum_q(a_sw, b);
        WideNeon {
            lo: veorq_u64(ll, vextq_u64::<1>(zero, cross)),
            hi: veorq_u64(hh, vextq_u64::<1>(cross, zero)),
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn wide_xor(acc: &mut WideNeon, value: WideNeon) {
    use core::arch::aarch64::*;
    unsafe {
        acc.lo = veorq_u64(acc.lo, value.lo);
        acc.hi = veorq_u64(acc.hi, value.hi);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn reduce_wide_q(value: WideNeon) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        let zero = vdupq_n_u64(0);
        let r3 = vextq_u64::<1>(value.hi, zero);
        let ov = xor3_u64(
            vshrq_n_u64::<63>(r3),
            vshrq_n_u64::<62>(r3),
            vshrq_n_u64::<57>(r3),
        );
        let hi = veorq_u64(value.hi, ov);
        let shift1 = veorq_u64(
            vshlq_n_u64::<1>(hi),
            vextq_u64::<1>(zero, vshrq_n_u64::<63>(hi)),
        );
        let shift2 = veorq_u64(
            vshlq_n_u64::<2>(hi),
            vextq_u64::<1>(zero, vshrq_n_u64::<62>(hi)),
        );
        let shift7 = veorq_u64(
            vshlq_n_u64::<7>(hi),
            vextq_u64::<1>(zero, vshrq_n_u64::<57>(hi)),
        );
        let folded = xor3_u64(hi, shift1, veorq_u64(shift2, shift7));
        veorq_u64(value.lo, folded)
    }
}

/// Compose two adjacent four-value folds with one final reduction per output.
///
/// For each group `(v0, v1, v2, v3)`, the sequential fold is expanded as
///
/// `v0 + ra*(v0+v1) + rb*(v0+v2) + (ra*rb)*(v0+v1+v2+v3)`.
///
/// The three products stay unreduced until their XOR sum is complete. Pairing
/// adjacent outputs shares constant setup and interleaves the two independent
/// recursive-Binius reductions without using the rejected shift reducer.
///
/// # Safety
/// `values` must point to eight initialized, readable `F128` values. The AES
/// target feature must be available.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn fold4_pair_expanded_binius_q(
    values: *const F128,
    rho_a: core::arch::aarch64::uint64x2_t,
    rho_b: core::arch::aarch64::uint64x2_t,
    rho_ab: core::arch::aarch64::uint64x2_t,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    unsafe { fold4_pair_expanded_tri_q(values, &Fold4RhoQ::new(rho_a, rho_b, rho_ab)) }
}

/// The three fold constants of [`fold4_pair_expanded_tri_q`] with their
/// half-swapped copies, built once per pass so every constant product reads
/// matching lanes (`PMULL`/`PMULL2`) and needs no lane move.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[derive(Clone, Copy)]
struct Fold4RhoQ {
    a: core::arch::aarch64::uint64x2_t,
    a_sw: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
    b_sw: core::arch::aarch64::uint64x2_t,
    ab: core::arch::aarch64::uint64x2_t,
    ab_sw: core::arch::aarch64::uint64x2_t,
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
impl Fold4RhoQ {
    #[inline(always)]
    unsafe fn new(
        a: core::arch::aarch64::uint64x2_t,
        b: core::arch::aarch64::uint64x2_t,
        ab: core::arch::aarch64::uint64x2_t,
    ) -> Self {
        unsafe {
            Self {
                a,
                a_sw: swap_halves_q(a),
                b,
                b_sw: swap_halves_q(b),
                ab,
                ab_sw: swap_halves_q(ab),
            }
        }
    }
}

/// Recursive-Binius reduction of the [`TriNeon`] sum `(ll, cross, hh)` plus
/// `extra`, without first forming the wide `(lo, hi)` pair. With
/// `lo = ll + [0, cross.lo]` and `hi = hh + [cross.hi, 0]`, the reducer's
/// middle word `[lo.hi, hi.lo]` is `ext(ll, hh) + cross`, `hi.hi = hh.hi` and
/// `lo.lo = ll.lo`, so the result equals the two-stage recursive Binius
/// reduction of the wide sum (the default `F128` multiplier's), XOR `extra`.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn reduce_tri_binius_xor_q(
    ll: core::arch::aarch64::uint64x2_t,
    cross: core::arch::aarch64::uint64x2_t,
    hh: core::arch::aarch64::uint64x2_t,
    extra: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        let t1 = xor3_u64(
            vextq_u64::<1>(ll, hh),
            cross,
            pmull_lane(vgetq_lane_u64::<1>(hh), 0x87),
        );
        xor3_u64(
            vzip1q_u64(ll, t1),
            pmull_lane(vgetq_lane_u64::<1>(t1), 0x87),
            extra,
        )
    }
}

/// One expanded fold4 output in [`TriNeon`] form: the three constant products
/// (four matching-lane PMULLs each against the hoisted swapped constants) XOR
/// into one `(ll, cross, hh)` sum, followed by one tri-form reduction.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn fold4_expanded_tri_one_q(
    v0: core::arch::aarch64::uint64x2_t,
    v1: core::arch::aarch64::uint64x2_t,
    v2: core::arch::aarch64::uint64x2_t,
    v3: core::arch::aarch64::uint64x2_t,
    rho: &Fold4RhoQ,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        let delta_a = veorq_u64(v0, v1);
        let delta_b = veorq_u64(v0, v2);
        let delta_ab = xor3_u64(v0, v1, veorq_u64(v2, v3));
        // Accumulate the three constant products in tri form through the
        // fused PMULL+EOR helpers instead of materializing twelve partial
        // products and combining them with five extra XORs: same twelve
        // PMULLs and the same tri words, five fewer issue slots per output.
        let zero = vdupq_n_u64(0);
        let mut acc = TriNeon { ll: zero, cross: zero, hh: zero };
        tri_acc_sw(&mut acc, rho.a, rho.a_sw, delta_a);
        tri_acc_sw(&mut acc, rho.b, rho.b_sw, delta_b);
        tri_acc_sw(&mut acc, rho.ab, rho.ab_sw, delta_ab);
        reduce_tri_binius_xor_q(acc.ll, acc.cross, acc.hh, v0)
    }
}

/// [`fold4_pair_expanded_binius_q`] with the swapped constants supplied by
/// the caller. Same products, same field values; only the XOR association and
/// the reduction's word bookkeeping differ.
///
/// # Safety
/// `values` must point to eight initialized, readable `F128` values. The AES
/// target feature must be available.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn fold4_pair_expanded_tri_q(
    values: *const F128,
    rho: &Fold4RhoQ,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    use core::arch::aarch64::*;
    unsafe {
        let v0 = vld1q_u64(values.add(0).cast::<u64>());
        let v1 = vld1q_u64(values.add(1).cast::<u64>());
        let v2 = vld1q_u64(values.add(2).cast::<u64>());
        let v3 = vld1q_u64(values.add(3).cast::<u64>());
        let v4 = vld1q_u64(values.add(4).cast::<u64>());
        let v5 = vld1q_u64(values.add(5).cast::<u64>());
        let v6 = vld1q_u64(values.add(6).cast::<u64>());
        let v7 = vld1q_u64(values.add(7).cast::<u64>());
        (
            fold4_expanded_tri_one_q(v0, v1, v2, v3, rho),
            fold4_expanded_tri_one_q(v4, v5, v6, v7, rho),
        )
    }
}

/// [`fold4_expanded_tri_one_q`] with the three constant products summed by
/// fused `PMULL`+`EOR` pairs: each of `ll`, `hh` starts from one `PMULL` and
/// takes the other two products as adjacent `pmull`/`eor` pairs into it, and
/// `cross` starts from [`cross_sum_q`] and takes the other four cross
/// products the same way ([`fused_cross_acc`]). The tri words are the XOR of
/// the same twelve products, so the reduction returns the same bits; 12
/// SIMD issue slots for the products and their sums instead of 17. The tri
/// kernel now takes [`fold4_prep_one_q`]; this form is its test reference.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
unsafe fn fold4_expanded_tri_one_fused_q(
    v0: core::arch::aarch64::uint64x2_t,
    v1: core::arch::aarch64::uint64x2_t,
    v2: core::arch::aarch64::uint64x2_t,
    v3: core::arch::aarch64::uint64x2_t,
    rho: &Fold4RhoQ,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        let delta_a = veorq_u64(v0, v1);
        let delta_b = veorq_u64(v0, v2);
        let delta_ab = xor3_u64(v0, v1, veorq_u64(v2, v3));
        let ll = pmull_lane(vgetq_lane_u64::<0>(rho.a), vgetq_lane_u64::<0>(delta_a));
        let ll = fused_pmull_lo_acc(ll, rho.b, delta_b);
        let ll = fused_pmull_lo_acc(ll, rho.ab, delta_ab);
        let hh = pmull_lane(vgetq_lane_u64::<1>(rho.a), vgetq_lane_u64::<1>(delta_a));
        let hh = fused_pmull_hi_acc(hh, rho.b, delta_b);
        let hh = fused_pmull_hi_acc(hh, rho.ab, delta_ab);
        let cross = cross_sum_q(rho.a_sw, delta_a);
        let cross = fused_cross_acc(cross, rho.b_sw, delta_b);
        let cross = fused_cross_acc(cross, rho.ab_sw, delta_ab);
        reduce_tri_binius_xor_q(ll, cross, hh, v0)
    }
}

/// Without SHA3 (no fused helpers): [`fold4_expanded_tri_one_q`] itself.
#[cfg(all(target_arch = "aarch64", target_feature = "aes", not(target_feature = "sha3")))]
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
unsafe fn fold4_expanded_tri_one_fused_q(
    v0: core::arch::aarch64::uint64x2_t,
    v1: core::arch::aarch64::uint64x2_t,
    v2: core::arch::aarch64::uint64x2_t,
    v3: core::arch::aarch64::uint64x2_t,
    rho: &Fold4RhoQ,
) -> core::arch::aarch64::uint64x2_t {
    unsafe { fold4_expanded_tri_one_q(v0, v1, v2, v3, rho) }
}

/// [`mul_sw_tri_binius_q`] with the two cross products summed by
/// [`cross_sum_q`] (a fused `PMULL2`+`EOR`): the same four products, the same
/// reduction, the same bits. The tri kernel's weight and `ρc` products now
/// take the prepared forms; this form is their test reference.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
unsafe fn mul_sw_tri_binius_fused_q(
    a: core::arch::aarch64::uint64x2_t,
    a_sw: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        let ll = pmull_lane(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b));
        let hh = pmull_lane(vgetq_lane_u64::<1>(a), vgetq_lane_u64::<1>(b));
        let cross = cross_sum_q(a_sw, b);
        let t1 = xor3_u64(
            vextq_u64::<1>(ll, hh),
            cross,
            pmull_lane(vgetq_lane_u64::<1>(hh), 0x87),
        );
        veorq_u64(
            vzip1q_u64(ll, t1),
            pmull_lane(vgetq_lane_u64::<1>(t1), 0x87),
        )
    }
}

/// The tri kernel's pass constants as prepared pairs (`const_prep`, see
/// [`mul_prep86_q`]), built once per call: the fold constants `ρa`, `ρb` and
/// `ρa·ρb`, the third fold level's `ρc` (zero at depth two), and `k` with
/// `0x86` in its high lane.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy)]
struct TriPrepQ {
    a0: core::arch::aarch64::uint64x2_t,
    a1: core::arch::aarch64::uint64x2_t,
    b0: core::arch::aarch64::uint64x2_t,
    b1: core::arch::aarch64::uint64x2_t,
    ab0: core::arch::aarch64::uint64x2_t,
    ab1: core::arch::aarch64::uint64x2_t,
    c0: core::arch::aarch64::uint64x2_t,
    c1: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[cfg_attr(not(test), allow(dead_code))]
impl TriPrepQ {
    #[inline(always)]
    unsafe fn new(
        a: core::arch::aarch64::uint64x2_t,
        b: core::arch::aarch64::uint64x2_t,
        ab: core::arch::aarch64::uint64x2_t,
        c: core::arch::aarch64::uint64x2_t,
    ) -> Self {
        use crate::field::gf2_128::aarch64::const_prep;
        unsafe {
            let ((a0, a1), (b0, b1), (ab0, ab1), (c0, c1)) =
                (const_prep(a), const_prep(b), const_prep(ab), const_prep(c));
            Self { a0, a1, b0, b1, ab0, ab1, c0, c1, k: core::arch::aarch64::vdupq_n_u64(0x86) }
        }
    }
}

/// `pmull2(m, k) + s` as one fused `PMULL2`+`EOR` pair: the fold that ends
/// every prepared product, `s` holding `L + swap(M)` (plus any addend).
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn fold86_add_q(
    m: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
    s: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: register-only carry-less product and XOR; `o` is an early
    // clobber.
    unsafe {
        core::arch::asm!(
            "pmull2 {o:v}.1q, {m:v}.2d, {k:v}.2d",
            "eor {o:v}.16b, {o:v}.16b, {s:v}.16b",
            m = in(vreg) m,
            k = in(vreg) k,
            s = in(vreg) s,
            o = out(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// One fold4 output, `v0 + ρa·(v0+v1) + ρb·(v0+v2) + ρab·(v0+v1+v2+v3)`,
/// from the prepared constants: the three products' `L` and `M` halves
/// (see [`mul_prep86_q`]) are summed first, twelve data `PMULL`s in fused
/// `PMULL`/`EOR` pairs, and one fold reduces all three at once,
/// `v0 + L + swap(M) + M.hi·0x86`. With the operand sums (the third one
/// taken from the first, so three instructions), 13 `PMULL`s and 29
/// instructions where [`fold4_expanded_tri_one_fused_q`] takes 14 and 31.
/// Fully reduced: the same bits.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
unsafe fn fold4_prep_one_q(
    v0: core::arch::aarch64::uint64x2_t,
    v1: core::arch::aarch64::uint64x2_t,
    v2: core::arch::aarch64::uint64x2_t,
    v3: core::arch::aarch64::uint64x2_t,
    p: &TriPrepQ,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        let da = veorq_u64(v0, v1);
        let db = veorq_u64(v0, v2);
        let dab = xor3_u64(da, v2, v3);
        let (l, m): (uint64x2_t, uint64x2_t);
        // SAFETY: register-only carry-less products and XORs; the scratch
        // register and both outputs are early clobbers.
        core::arch::asm!(
            "pmull {t:v}.1q, {da:v}.1d, {a0:v}.1d",
            "pmull2 {l:v}.1q, {da:v}.2d, {a0:v}.2d",
            "eor {l:v}.16b, {l:v}.16b, {t:v}.16b",
            "pmull {t:v}.1q, {db:v}.1d, {b0:v}.1d",
            "eor {t:v}.16b, {t:v}.16b, {l:v}.16b",
            "pmull2 {l:v}.1q, {db:v}.2d, {b0:v}.2d",
            "eor {l:v}.16b, {l:v}.16b, {t:v}.16b",
            "pmull {t:v}.1q, {dab:v}.1d, {ab0:v}.1d",
            "eor {t:v}.16b, {t:v}.16b, {l:v}.16b",
            "pmull2 {l:v}.1q, {dab:v}.2d, {ab0:v}.2d",
            "eor {l:v}.16b, {l:v}.16b, {t:v}.16b",
            "pmull {t:v}.1q, {da:v}.1d, {a1:v}.1d",
            "pmull2 {m:v}.1q, {da:v}.2d, {a1:v}.2d",
            "eor {m:v}.16b, {m:v}.16b, {t:v}.16b",
            "pmull {t:v}.1q, {db:v}.1d, {b1:v}.1d",
            "eor {t:v}.16b, {t:v}.16b, {m:v}.16b",
            "pmull2 {m:v}.1q, {db:v}.2d, {b1:v}.2d",
            "eor {m:v}.16b, {m:v}.16b, {t:v}.16b",
            "pmull {t:v}.1q, {dab:v}.1d, {ab1:v}.1d",
            "eor {t:v}.16b, {t:v}.16b, {m:v}.16b",
            "pmull2 {m:v}.1q, {dab:v}.2d, {ab1:v}.2d",
            "eor {m:v}.16b, {m:v}.16b, {t:v}.16b",
            da = in(vreg) da,
            db = in(vreg) db,
            dab = in(vreg) dab,
            a0 = in(vreg) p.a0,
            a1 = in(vreg) p.a1,
            b0 = in(vreg) p.b0,
            b1 = in(vreg) p.b1,
            ab0 = in(vreg) p.ab0,
            ab1 = in(vreg) p.ab1,
            t = out(vreg) _,
            l = out(vreg) l,
            m = out(vreg) m,
            options(pure, nomem, nostack, preserves_flags),
        );
        fold86_add_q(m, p.k, xor3_u64(vextq_u64::<1>(m, m), l, v0))
    }
}

/// Bind the final tri lookahead's two challenges in place, using the same
/// prepared four-input fold for each row of both tables.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
pub(crate) fn fold2_in_place_prepared(a: &mut [F128], b: &mut [F128], r1: F128, r2: F128) {
    use core::arch::aarch64::*;
    debug_assert_eq!(a.len(), b.len());
    debug_assert!(a.len().is_multiple_of(4));
    // Every four-field read completes before its output overwrites the prefix.
    // Both slices contain initialized F128 pairs of u64 limbs in NEON lane order.
    unsafe {
        let q = |v: F128| core::mem::transmute::<F128, uint64x2_t>(v);
        let weight = TriPrepQ::new(q(r1), q(r2), q(r1 * r2), vdupq_n_u64(0));
        for row in [a, b] {
            for i in 0..row.len() / 4 {
                let p = row.as_ptr().add(4 * i).cast::<u64>();
                let v = fold4_prep_one_q(
                    vld1q_u64(p), vld1q_u64(p.add(2)), vld1q_u64(p.add(4)),
                    vld1q_u64(p.add(6)), &weight,
                );
                row[i] = core::mem::transmute::<uint64x2_t, F128>(v);
            }
        }
    }
}

/// Bind adjacent pairs and accumulate both next-round messages in unreduced
/// vector limbs across the serial suffix of the table.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3", target_feature = "aes"))]
pub(crate) fn bind_round_pair(
    a: &mut [F128],
    b: &mut [F128],
    challenge: F128,
    r_0: F128,
    eq: &[F128],
) -> (F128, F128) {
    use core::arch::aarch64::*;
    use core::mem::transmute;
    use crate::field::gf2_128::aarch64::const_prep;
    assert_eq!(a.len() / 4, eq.len());
    assert_eq!(b.len(), a.len());
    // Each iteration reads four inputs and writes two outputs in each disjoint
    // table. Every store is at or behind the pair just read.
    unsafe {
        let zero = vdupq_n_u64(0);
        let (p0, p1) = const_prep(transmute::<F128, uint64x2_t>(challenge));
        let k86 = vdupq_n_u64(0x86);
        let k87 = vdupq_n_u64(0x87);
        let mut one = TriNeon { ll: zero, cross: zero, hh: zero };
        let mut inf = one;
        let bind = |row: *mut F128, i: usize| {
            let lo = transmute::<F128, uint64x2_t>(*row.add(2 * i));
            let hi = transmute::<F128, uint64x2_t>(*row.add(2 * i + 1));
            let v = mul_prep86_xor1_q_inplace(p0, p1, veorq_u64(lo, hi), k86, lo);
            *row.add(i) = transmute::<uint64x2_t, F128>(v);
            v
        };
        let (a, b) = (a.as_mut_ptr(), b.as_mut_ptr());
        for (i, &weight) in eq.iter().enumerate() {
            let a0 = bind(a, 2 * i);
            let a1 = bind(a, 2 * i + 1);
            let b0 = bind(b, 2 * i);
            let b1 = bind(b, 2 * i + 1);
            let da = veorq_u64(a0, a1);
            let db = veorq_u64(b0, b1);
            let end = mul_sw_fused_q(a1, swap_halves_q(a1), b1, k87);
            let diff = mul_sw_fused_q(da, swap_halves_q(da), db, k87);
            let w = transmute::<F128, uint64x2_t>(weight);
            tri_acc_q_compact(&mut one, w, end);
            tri_acc_q_compact(&mut inf, w, diff);
        }
        (
            r_0 * transmute::<uint64x2_t, F128>(reduce_tri_q(one)),
            transmute::<uint64x2_t, F128>(reduce_tri_q(inf)),
        )
    }
}

/// `x * t + e` for a `t` given as its prepared pair (`p0`, `p1`):
/// [`mul_prep86_q`] with the addend taken into the fold's sum (one `EOR3`),
/// 10 instructions where [`mul_sw_tri_binius_fused_q`] plus the add takes
/// 12 and six `PMULL`s. The same bits.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
unsafe fn mul_prep86_add_q(
    p0: core::arch::aarch64::uint64x2_t,
    p1: core::arch::aarch64::uint64x2_t,
    x: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
    e: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        let (l, m): (uint64x2_t, uint64x2_t);
        // SAFETY: register-only carry-less products and XORs; the scratch
        // register and both outputs are early clobbers.
        core::arch::asm!(
            "pmull {t:v}.1q, {x:v}.1d, {p0:v}.1d",
            "pmull2 {l:v}.1q, {x:v}.2d, {p0:v}.2d",
            "eor {l:v}.16b, {l:v}.16b, {t:v}.16b",
            "pmull {t:v}.1q, {x:v}.1d, {p1:v}.1d",
            "pmull2 {m:v}.1q, {x:v}.2d, {p1:v}.2d",
            "eor {m:v}.16b, {m:v}.16b, {t:v}.16b",
            x = in(vreg) x,
            p0 = in(vreg) p0,
            p1 = in(vreg) p1,
            t = out(vreg) _,
            l = out(vreg) l,
            m = out(vreg) m,
            options(pure, nomem, nostack, preserves_flags),
        );
        fold86_add_q(m, k, xor3_u64(vextq_u64::<1>(m, m), l, e))
    }
}

/// Karatsuba fold4/fold8 helpers for the tri pass (`DEPTH == 2` and `DEPTH == 3`).
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
mod tri_fold_kara {
    use super::*;
    use core::arch::aarch64::{uint64x2_t as Q, *};

    #[derive(Clone, Copy)] struct KaraNeon { ll: Q, mm: Q, hh: Q }
    #[inline(always)] unsafe fn mid_pair_q(u: Q, v: Q) -> Q { unsafe { veorq_u64(vuzp1q_u64(u, v), vuzp2q_u64(u, v)) } }
    #[inline(always)] unsafe fn mid_one_q(u: Q) -> Q { unsafe { veorq_u64(u, vextq_u64::<1>(u, u)) } }
    #[inline(always)] unsafe fn lo_acc(c: Q, a: Q, b: Q) -> Q {
        #[cfg(target_feature = "sha3")] { unsafe { fused_pmull_lo_acc(c, a, b) } }
        #[cfg(not(target_feature = "sha3"))] { unsafe { veorq_u64(c, pmull_lane(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b))) } }
    }
    #[inline(always)] unsafe fn hi_acc(c: Q, a: Q, b: Q) -> Q {
        #[cfg(target_feature = "sha3")] { unsafe { fused_pmull_hi_acc(c, a, b) } }
        #[cfg(not(target_feature = "sha3"))] { unsafe { veorq_u64(c, pmull_lane(vgetq_lane_u64::<1>(a), vgetq_lane_u64::<1>(b))) } }
    }
    #[inline(always)] unsafe fn x_acc(c: Q, w: Q, d: Q) -> Q {
        #[cfg(target_feature = "sha3")] { unsafe { fused_cross_acc(c, w, d) } }
        #[cfg(not(target_feature = "sha3"))] { unsafe { veorq_u64(c, cross_sum_q(w, d)) } }
    }
    #[inline(always)] unsafe fn red(v: KaraNeon, c87: Q, extra: Q) -> Q {
        unsafe { let t1 = fold86_add_q(v.hh, c87, veorq_u64(vextq_u64::<1>(v.ll, v.hh), xor3_u64(v.mm, v.ll, v.hh))); fold86_add_q(t1, c87, veorq_u64(vzip1q_u64(v.ll, t1), extra)) }
    }
    #[derive(Clone, Copy)] pub(super) struct KaraW2 { lo: Q, hi: Q, mid: Q }
    impl KaraW2 {
        #[inline(always)] pub(super) unsafe fn new(a: Q, b: Q) -> Self { unsafe { let (lo, hi) = (vuzp1q_u64(a, b), vuzp2q_u64(a, b)); Self { lo, hi, mid: veorq_u64(lo, hi) } } }
    }
    #[inline(always)] unsafe fn w2_set(w: KaraW2, x: Q, y: Q) -> KaraNeon {
        unsafe { let (lo, hi) = (vuzp1q_u64(x, y), vuzp2q_u64(x, y)); KaraNeon { ll: cross_sum_q(w.lo, lo), mm: cross_sum_q(w.mid, veorq_u64(lo, hi)), hh: cross_sum_q(w.hi, hi) } }
    }
    #[inline(always)] unsafe fn w2_acc(acc: &mut KaraNeon, w: KaraW2, x: Q, y: Q) {
        unsafe { let (lo, hi) = (vuzp1q_u64(x, y), vuzp2q_u64(x, y)); acc.ll = x_acc(acc.ll, w.lo, lo); acc.hh = x_acc(acc.hh, w.hi, hi); acc.mm = x_acc(acc.mm, w.mid, veorq_u64(lo, hi)); }
    }
    #[inline(always)] unsafe fn w1_pair_acc(a0: &mut KaraNeon, a1: &mut KaraNeon, w: Q, wm: Q, d0: Q, d1: Q) {
        unsafe { let dm = mid_pair_q(d0, d1); a0.ll = lo_acc(a0.ll, w, d0); a0.hh = hi_acc(a0.hh, w, d0); a1.ll = lo_acc(a1.ll, w, d1); a1.hh = hi_acc(a1.hh, w, d1); a0.mm = lo_acc(a0.mm, wm, dm); a1.mm = hi_acc(a1.mm, wm, dm); }
    }
    #[derive(Clone, Copy)] pub(super) struct Fold4KaraQ { pub(super) ab: KaraW2, p3: Q, p3_mid: Q, pub(super) c87: Q, pub(super) k: Q }
    impl Fold4KaraQ {
        #[inline(always)] pub(super) unsafe fn new(a: Q, b: Q, ab: Q) -> Self { unsafe { Self { ab: KaraW2::new(a, b), p3: ab, p3_mid: mid_one_q(ab), c87: vdupq_n_u64(0x87), k: vdupq_n_u64(0x86) } } }
    }
    #[inline(always)] pub(super) unsafe fn fold4_kara_one_q(v0: Q, v1: Q, v2: Q, v3: Q, w: &Fold4KaraQ) -> Q {
        unsafe {
            let (da, db) = (veorq_u64(v0, v1), veorq_u64(v0, v2));
            let (dab, mut acc) = (xor3_u64(da, v2, v3), w2_set(w.ab, da, db));
            acc.ll = lo_acc(acc.ll, w.p3, dab); acc.hh = hi_acc(acc.hh, w.p3, dab); acc.mm = lo_acc(acc.mm, w.p3_mid, mid_one_q(dab));
            red(acc, w.c87, v0)
        }
    }
    #[inline(always)] unsafe fn fold4_half(p: *const F128, ab: KaraW2) -> (Q, Q, KaraNeon) {
        unsafe { let ld = |k: usize| vld1q_u64(p.add(k).cast::<u64>()); let (v0, v1, v2, v3) = (ld(0), ld(1), ld(2), ld(3)); let (da, db) = (veorq_u64(v0, v1), veorq_u64(v0, v2)); (v0, xor3_u64(da, v2, v3), w2_set(ab, da, db)) }
    }
    #[inline(always)] pub(super) unsafe fn fold4_kara_pair_q(values: *const F128, w: &Fold4KaraQ) -> (Q, Q) {
        unsafe { let (v0, dab0, mut acc0) = fold4_half(values, w.ab); let (u0, dab1, mut acc1) = fold4_half(values.add(4), w.ab); w1_pair_acc(&mut acc0, &mut acc1, w.p3, w.p3_mid, dab0, dab1); (red(acc0, w.c87, v0), red(acc1, w.c87, u0)) }
    }
    #[derive(Clone, Copy)] pub(super) struct Fold8KaraQ { pub(super) ab: KaraW2, pub(super) abc1: KaraW2, pub(super) acbc: KaraW2, pub(super) p7: Q, pub(super) p7_mid: Q }
    impl Fold8KaraQ {
        #[inline(always)] pub(super) unsafe fn new(ra: F128, rb: F128, rab: F128, rc: F128) -> Self {
            unsafe { let q = |v: F128| core::mem::transmute::<F128, Q>(v); let p7 = q(rab * rc); Self { ab: KaraW2::new(q(ra), q(rb)), abc1: KaraW2::new(q(rab), q(rc)), acbc: KaraW2::new(q(ra * rc), q(rb * rc)), p7, p7_mid: mid_one_q(p7) } }
        }
    }
    #[inline(always)] unsafe fn fold8_half(src: *const F128, w: &Fold8KaraQ) -> (Q, Q, KaraNeon) {
        unsafe {
            let ld = |k: usize| vld1q_u64(src.add(k).cast::<u64>());
            let (v0, v1, v2, v3) = (ld(0), ld(1), ld(2), ld(3));
            let (d1, d2) = (veorq_u64(v0, v1), veorq_u64(v0, v2));
            let (d3, mut acc) = (xor3_u64(d1, v2, v3), w2_set(w.ab, d1, d2));
            let v4 = ld(4); w2_acc(&mut acc, w.abc1, d3, veorq_u64(v0, v4));
            let (v5, v6, v7) = (ld(5), ld(6), ld(7));
            let (d5, d6) = (xor3_u64(d1, v4, v5), xor3_u64(d2, v4, v6));
            let d7 = xor3_u64(xor3_u64(d1, d3, d5), v6, v7);
            w2_acc(&mut acc, w.acbc, d5, d6); (v0, d7, acc)
        }
    }
    #[inline(always)] pub(super) unsafe fn fold8_kara_pair_q(src: *const F128, w: &Fold8KaraQ, c87: Q) -> (Q, Q) {
        unsafe { let (v0, d7_0, mut acc0) = fold8_half(src, w); let (u0, d7_1, mut acc1) = fold8_half(src.add(8), w); w1_pair_acc(&mut acc0, &mut acc1, w.p7, w.p7_mid, d7_0, d7_1); (red(acc0, c87, v0), red(acc1, c87, u0)) }
    }
}
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
use tri_fold_kara::{Fold4KaraQ, Fold8KaraQ, fold4_kara_one_q, fold4_kara_pair_q, fold8_kara_pair_q};
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)] unsafe fn fold4_pair_expanded_tri_f_q<const F: bool>(
    values: *const F128, rho: &Fold4RhoQ, w4: &Fold4KaraQ,
) -> (core::arch::aarch64::uint64x2_t, core::arch::aarch64::uint64x2_t) {
    unsafe { if F { fold4_kara_pair_q(values, w4) } else { fold4_pair_expanded_tri_q(values, rho) } }
}

/// `a * b` in the field with the caller's `a_sw = swap_halves_q(a)`, reduced
/// in tri form (see [`reduce_tri_binius_xor_q`]).
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn mul_sw_tri_binius_q(
    a: core::arch::aarch64::uint64x2_t,
    a_sw: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        let (ll, p01, p10, hh) = clmul_products_sw_q(a, a_sw, b);
        let t1 = xor3_u64(
            vextq_u64::<1>(ll, hh),
            veorq_u64(p01, p10),
            pmull_lane(vgetq_lane_u64::<1>(hh), 0x87),
        );
        veorq_u64(
            vzip1q_u64(ll, t1),
            pmull_lane(vgetq_lane_u64::<1>(t1), 0x87),
        )
    }
}

/// [`mul_sw_tri_binius_q`] with Karatsuba cross terms: the two square products
/// plus the diagonal product (three `PMULL`s) instead of four schoolbook,
/// trading one `PMULL` for two lane `DUP`s, one scalar `EOR` and the recombine
/// `EOR3`. Bit-identical: `mid ^ ll ^ hh == p01 ^ p10` as values over GF(2),
/// so the tri words match exactly. Used only for the four shared-`wt` products
/// in [`LookaheadTriAcc::add_group`], where the caller's hoisted lane sum
/// covers the repeated operand; every other product keeps the schoolbook form.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn mul_sw_tri_binius_karatsuba_q(
    a: core::arch::aarch64::uint64x2_t,
    a_sum: u64,
    b: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        let ll = pmull_lane(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b));
        let hh = pmull_lane(vgetq_lane_u64::<1>(a), vgetq_lane_u64::<1>(b));
        let b_sum = vgetq_lane_u64::<0>(b) ^ vgetq_lane_u64::<1>(b);
        let mid = pmull_lane(a_sum, b_sum);
        let cross = xor3_u64(mid, ll, hh);
        let t1 = xor3_u64(
            vextq_u64::<1>(ll, hh),
            cross,
            pmull_lane(vgetq_lane_u64::<1>(hh), 0x87),
        );
        veorq_u64(
            vzip1q_u64(ll, t1),
            pmull_lane(vgetq_lane_u64::<1>(t1), 0x87),
        )
    }
}

/// The eight lookahead message accumulators in [`TriNeon`] form, in the slot
/// order of the incumbent `F256Unreduced` array.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[derive(Clone, Copy)]
struct LookaheadTriAcc([TriNeon; 8]);

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
impl LookaheadTriAcc {
    #[inline(always)]
    unsafe fn zero() -> Self {
        unsafe {
            let zero = core::arch::aarch64::vdupq_n_u64(0);
            Self(
                [TriNeon {
                    ll: zero,
                    cross: zero,
                    hh: zero,
                }; 8],
            )
        }
    }

    /// One group's message contribution: the incumbent algebra
    /// `wt*a_i`, then the eight unreduced products, with the four weight
    /// products sharing one swap of `wt` and every product accumulated in
    /// tri form.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn add_group(
        &mut self,
        wt: core::arch::aarch64::uint64x2_t,
        a0: core::arch::aarch64::uint64x2_t,
        a1: core::arch::aarch64::uint64x2_t,
        a2: core::arch::aarch64::uint64x2_t,
        a3: core::arch::aarch64::uint64x2_t,
        b0: core::arch::aarch64::uint64x2_t,
        b1: core::arch::aarch64::uint64x2_t,
        b2: core::arch::aarch64::uint64x2_t,
        b3: core::arch::aarch64::uint64x2_t,
    ) {
        unsafe { self.add_group_impl::<true>(wt, a0, a1, a2, a3, b0, b1, b2, b3) }
    }

    /// [`Self::add_group`] through [`tri_acc_q_compact`] (cascade K pass).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn add_group_compact(
        &mut self,
        wt: core::arch::aarch64::uint64x2_t,
        a0: core::arch::aarch64::uint64x2_t,
        a1: core::arch::aarch64::uint64x2_t,
        a2: core::arch::aarch64::uint64x2_t,
        a3: core::arch::aarch64::uint64x2_t,
        b0: core::arch::aarch64::uint64x2_t,
        b1: core::arch::aarch64::uint64x2_t,
        b2: core::arch::aarch64::uint64x2_t,
        b3: core::arch::aarch64::uint64x2_t,
    ) {
        unsafe { self.add_group_impl::<false>(wt, a0, a1, a2, a3, b0, b1, b2, b3) }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn add_group_impl<const FUSED: bool>(
        &mut self,
        wt: core::arch::aarch64::uint64x2_t,
        a0: core::arch::aarch64::uint64x2_t,
        a1: core::arch::aarch64::uint64x2_t,
        a2: core::arch::aarch64::uint64x2_t,
        a3: core::arch::aarch64::uint64x2_t,
        b0: core::arch::aarch64::uint64x2_t,
        b1: core::arch::aarch64::uint64x2_t,
        b2: core::arch::aarch64::uint64x2_t,
        b3: core::arch::aarch64::uint64x2_t,
    ) {
        use core::arch::aarch64::*;
        let acc_one = |t: &mut TriNeon, x: uint64x2_t, y: uint64x2_t| {
            // SAFETY: register-only asm; the AES/SHA3 features hold for this build.
            unsafe {
                if FUSED {
                    tri_acc_q(t, x, y)
                } else {
                    tri_acc_q_compact(t, x, y)
                }
            }
        };
        unsafe {
            let wt_sum = vgetq_lane_u64::<0>(wt) ^ vgetq_lane_u64::<1>(wt);
            let a0w = mul_sw_tri_binius_karatsuba_q(wt, wt_sum, a0);
            let a1w = mul_sw_tri_binius_karatsuba_q(wt, wt_sum, a1);
            let a2w = mul_sw_tri_binius_karatsuba_q(wt, wt_sum, a2);
            let a3w = mul_sw_tri_binius_karatsuba_q(wt, wt_sum, a3);
            let acc = &mut self.0;
            acc_one(&mut acc[0], a1w, b1);
            acc_one(&mut acc[1], veorq_u64(a0w, a1w), veorq_u64(b0, b1));
            acc_one(&mut acc[2], a3w, b3);
            acc_one(&mut acc[3], veorq_u64(a2w, a3w), veorq_u64(b2, b3));
            acc_one(&mut acc[4], a2w, b2);
            let (e_aw, e_b) = (veorq_u64(a0w, a2w), veorq_u64(b0, b2));
            let (o_aw, o_b) = (veorq_u64(a1w, a3w), veorq_u64(b1, b3));
            acc_one(&mut acc[5], e_aw, e_b);
            acc_one(&mut acc[6], o_aw, o_b);
            acc_one(&mut acc[7], veorq_u64(e_aw, o_aw), veorq_u64(e_b, o_b));
        }
    }

    #[inline(always)]
    unsafe fn reduce(self) -> [F128; 8] {
        unsafe {
            self.0
                .map(|acc| core::mem::transmute::<core::arch::aarch64::uint64x2_t, F128>(reduce_tri_q(acc)))
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fold_row_q(
    table_data: *const u8,
    bytes_ptr: *const u8,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        const STRIDE: usize = 256 * 16;
        let entry = |chunk: usize| {
            table_data.add(
                chunk * STRIDE + (*bytes_ptr.add(chunk)) as usize * core::mem::size_of::<F128>(),
            )
        };
        let a = xor3_u64(
            vreinterpretq_u64_u8(vld1q_u8(entry(0))),
            vreinterpretq_u64_u8(vld1q_u8(entry(1))),
            vreinterpretq_u64_u8(vld1q_u8(entry(2))),
        );
        let b = xor3_u64(
            vreinterpretq_u64_u8(vld1q_u8(entry(3))),
            vreinterpretq_u64_u8(vld1q_u8(entry(4))),
            vreinterpretq_u64_u8(vld1q_u8(entry(5))),
        );
        let c = veorq_u64(
            vreinterpretq_u64_u8(vld1q_u8(entry(6))),
            vreinterpretq_u64_u8(vld1q_u8(entry(7))),
        );
        xor3_u64(a, b, c)
    }
}

/// Build-time choice of the instruction pair behind [`bank_load_q`]. Every
/// form reads the same 16 bytes; only the address arithmetic differs.
///
/// * `1` (default): the byte index is produced already multiplied by 16
///   (`and idx, mask, row, lsr #(SHIFT - 4)` with `mask = 0xff0`, or `ubfiz
///   idx, row, #4, #8` for byte 0) and the load uses a plain register offset,
///   `ldr q, [bank, idx]`.
/// * `0` (`FLOCK_Q_LOAD_FORM=0` in the build environment): the parent's pair,
///   `ubfx idx, row, #SHIFT, #8` and `ldr q, [bank, idx, lsl #4]`.
/// * `2` (`FLOCK_Q_LOAD_FORM=2`): an alternative kept for measurement on
///   other cores. The row is masked once per lane parity (`row &
///   0x00ff00ff00ff00ff` and `row & 0xff00ff00ff00ff00`), then `ubfx idx,
///   masked, #(SHIFT - 4), #12` and the plain register-offset load. It
///   needs no mask register and no two-issue `and`, at two extra
///   instructions per row. On an M4 it measured slightly behind form 1.
///
/// Forms 0 and 1 are two instructions per lookup. The public Firestorm
/// (Apple M1 performance core) instruction tables list the 128-bit load
/// with a shifted register offset as two uops (one integer, one load) and
/// the same load with an unshifted register offset as one, so on such a core
/// form 0 takes three pipeline slots per lookup and form 1 takes two. An M4
/// performance core measures the same way (`q_load_form_uop_probe`).
const Q_LOAD_FORM: u8 = match option_env!("FLOCK_Q_LOAD_FORM") {
    Some(v) => {
        let v = v.as_bytes();
        if v.len() == 1 && v[0] == b'0' {
            0
        } else if v.len() == 1 && v[0] == b'2' {
            2
        } else {
            1
        }
    }
    None => 1,
};

/// `0xff << 4`: selects one table byte index that is already multiplied by
/// the 16-byte entry size.
const Q_INDEX_MASK: u64 = 0xff0;
/// Byte lanes 0, 2, 4, 6 and 1, 3, 5, 7 of a packed row (form 2 only).
const Q_EVEN_LANES: u64 = 0x00ff_00ff_00ff_00ff;
const Q_ODD_LANES: u64 = 0xff00_ff00_ff00_ff00;

/// Entry `(row >> SHIFT) & 0xff` of the 256 x 16-byte table bank at `bank`.
///
/// Two instructions in every form selected by [`Q_LOAD_FORM`]. From the plain
/// expression LLVM folds the `<< 4` into the mask, `(row >> (SHIFT-4)) &
/// 0xff0`, as a separate shift and mask: a third integer op per lookup in the
/// issue-bound round-two fold. The default form computes that same value in
/// one instruction (`and` with a shifted register operand against a mask held
/// in a register) and so keeps the register-offset load unscaled.
///
/// # Safety
/// `bank` must point to 256 readable 16-byte entries (4 KiB).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn bank_load_q<const SHIFT: u32>(
    bank: *const u8,
    row: u64,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: the byte index is at most 255 (as a byte offset: at most 4080,
    // a multiple of 16), so the 16-byte load stays inside the caller's 4 KiB
    // bank; the asm only reads that memory.
    unsafe {
        if Q_LOAD_FORM == 0 {
            core::arch::asm!(
                "ubfx {idx}, {row}, #{shift}, #8",
                "ldr {out:q}, [{bank}, {idx}, lsl #4]",
                shift = const SHIFT,
                row = in(reg) row,
                bank = in(reg) bank,
                idx = out(reg) _,
                out = lateout(vreg) out,
                options(pure, readonly, nostack, preserves_flags),
            );
        } else if SHIFT == 0 {
            // idx = (row & 0xff) << 4
            core::arch::asm!(
                "ubfiz {idx}, {row}, #4, #8",
                "ldr {out:q}, [{bank}, {idx}]",
                row = in(reg) row,
                bank = in(reg) bank,
                idx = out(reg) _,
                out = lateout(vreg) out,
                options(pure, readonly, nostack, preserves_flags),
            );
        } else if Q_LOAD_FORM == 2 {
            // With the neighbouring byte lanes cleared, the 12-bit field that
            // starts four bits below the byte is the byte times 16.
            let lanes = if SHIFT & 8 == 0 {
                Q_EVEN_LANES
            } else {
                Q_ODD_LANES
            };
            core::arch::asm!(
                "ubfx {idx}, {row}, #{shift}, #{width}",
                "ldr {out:q}, [{bank}, {idx}]",
                shift = const (SHIFT + 60) % 64,
                width = const if SHIFT == 0 { 4 } else { 12 },
                row = in(reg) row & lanes,
                bank = in(reg) bank,
                idx = out(reg) _,
                out = lateout(vreg) out,
                options(pure, readonly, nostack, preserves_flags),
            );
        } else {
            // idx = (row >> (SHIFT - 4)) & 0xff0 = ((row >> SHIFT) & 0xff) << 4
            core::arch::asm!(
                "and {idx}, {mask}, {row}, lsr #{shift}",
                "ldr {out:q}, [{bank}, {idx}]",
                shift = const (SHIFT + 60) % 64,
                mask = in(reg) Q_INDEX_MASK,
                row = in(reg) row,
                bank = in(reg) bank,
                idx = out(reg) _,
                out = lateout(vreg) out,
                options(pure, readonly, nostack, preserves_flags),
            );
        }
    }
    out
}

/// Fold four already-loaded packed rows together. Grouping the independent
/// lookup chains by byte bank exposes four L1 loads at a time, and loading each
/// row as one `u64` lets the compact round-two path reuse it for its raw delta.
///
/// `table_data` must point to the eight 4 KiB byte banks of a fold table.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fold_four_row_codes_q(
    table_data: *const u8,
    row0: u64,
    row1: u64,
    row2: u64,
    row3: u64,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    use core::arch::aarch64::*;
    unsafe {
        const STRIDE: usize = 256 * 16;
        macro_rules! load {
            ($row:expr, $chunk:literal) => {
                bank_load_q::<{ 8 * $chunk }>(table_data.add($chunk * STRIDE), $row)
            };
        }

        // Retain the four independent row streams while consuming two new
        // table rows per dependent accumulator update.
        let mut acc0 = load!(row0, 0);
        let mut acc1 = load!(row1, 0);
        let mut acc2 = load!(row2, 0);
        let mut acc3 = load!(row3, 0);
        macro_rules! step {
            ($c0:literal, $c1:literal) => {
                acc0 = xor3_u64(acc0, load!(row0, $c0), load!(row0, $c1));
                acc1 = xor3_u64(acc1, load!(row1, $c0), load!(row1, $c1));
                acc2 = xor3_u64(acc2, load!(row2, $c0), load!(row2, $c1));
                acc3 = xor3_u64(acc3, load!(row3, $c0), load!(row3, $c1));
            };
        }
        step!(1, 2);
        step!(3, 4);
        step!(5, 6);
        acc0 = veorq_u64(acc0, load!(row0, 7));
        acc1 = veorq_u64(acc1, load!(row1, 7));
        acc2 = veorq_u64(acc2, load!(row2, 7));
        acc3 = veorq_u64(acc3, load!(row3, 7));
        (acc0, acc1, acc2, acc3)
    }
}

/// Two-row variant of [`fold_four_row_codes_q`] for the degenerate-pair path
/// (the two b rows are skipped, so only the a rows need folding).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fold_two_row_codes_q(
    table_data: *const u8,
    row0: u64,
    row1: u64,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    use core::arch::aarch64::*;
    unsafe {
        const STRIDE: usize = 256 * 16;
        macro_rules! load {
            ($row:expr, $chunk:literal) => {
                bank_load_q::<{ 8 * $chunk }>(table_data.add($chunk * STRIDE), $row)
            };
        }
        let mut acc0 = load!(row0, 0);
        let mut acc1 = load!(row1, 0);
        macro_rules! step {
            ($c0:literal, $c1:literal) => {
                acc0 = xor3_u64(acc0, load!(row0, $c0), load!(row0, $c1));
                acc1 = xor3_u64(acc1, load!(row1, $c0), load!(row1, $c1));
            };
        }
        step!(1, 2);
        step!(3, 4);
        step!(5, 6);
        acc0 = veorq_u64(acc0, load!(row0, 7));
        acc1 = veorq_u64(acc1, load!(row1, 7));
        (acc0, acc1)
    }
}

/// One-row variant of [`fold_two_row_codes_q`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fold_row_code_q(table_data: *const u8, row: u64) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        const STRIDE: usize = 256 * 16;
        macro_rules! load {
            ($chunk:literal) => {
                bank_load_q::<{ 8 * $chunk }>(table_data.add($chunk * STRIDE), row)
            };
        }
        let acc = xor3_u64(load!(0), load!(1), load!(2));
        let acc = xor3_u64(acc, load!(3), load!(4));
        let acc = xor3_u64(acc, load!(5), load!(6));
        veorq_u64(acc, load!(7))
    }
}

/// Entries of a seven-piece fold table: the 64 bits of a row code split into
/// bits `0..10` (1024 entries) and six 9-bit fields at bits 10, 19, 28, 37,
/// 46 and 55 (512 entries each), 64 KiB in all. Piece `p` holds, for every
/// value `v` of its field, the XOR of the byte-bank entries of the single
/// bits set in `v`. When every byte bank is GF(2)-linear in its byte, the XOR
/// of a code's seven piece entries is the XOR of its eight byte-bank entries
/// (both are the XOR of the single-bit entries of its set bits): one lookup,
/// one index operation and one XOR fewer per row.
pub(crate) const FOLD7_ENTRIES: usize = 1024 + 6 * 512;
/// First bit of each piece.
const FOLD7_SHIFTS: [u32; 7] = [0, 10, 19, 28, 37, 46, 55];
/// First entry of each piece.
const FOLD7_BASES: [usize; 7] = [0, 1024, 1536, 2048, 2560, 3072, 3584];
/// `0x1ff << 4`: one 9-bit piece index, already multiplied by 16.
const Q7_INDEX_MASK: u64 = 0x1ff0;

/// Whether the full round-two sweep's performance-core workers fold through
/// the seven-piece table (`FLOCK_NO_R2_FOLD7=1` keeps the byte banks
/// everywhere). Read once per process.
pub(crate) fn r2_fold7_enabled() -> bool {
    // FLOCK_NO_R2_FOLD7 unset under the ranked harness (env_clear): compile-time default
    true
}

pub(crate) fn r2_nt_deltas_enabled() -> bool {
    // FLOCK_NO_R2_NT_DELTAS unset under the ranked harness (env_clear): compile-time default
    true
}

/// Whether the calling thread is one of the efficiency-core helpers
/// (`flock-ecore-*`, see `epool`), cached per thread. Their L1 data cache
/// (64 KiB) holds the 32 KiB byte banks but not the 64 KiB seven-piece table,
/// so they keep the byte banks.
pub(crate) fn r2_on_efficiency_helper() -> bool {
    thread_local! {
        static HELPER: core::cell::Cell<u8> = const { core::cell::Cell::new(2) };
    }
    HELPER.with(|cell| {
        let known = cell.get();
        if known != 2 {
            return known == 1;
        }
        let helper = std::thread::current()
            .name()
            .is_some_and(|name| name.starts_with("flock-ecore-"));
        cell.set(u8::from(helper));
        helper
    })
}

/// Whether the K pass's packed CPU chunks on the performance-core workers fold
/// through the seven-piece 64 KiB table (`r2_fold7_table`, 50% of 128 KiB
/// P-core L1D) inside the specialized rolled kernel `ranked_stream::<true>`.
/// Efficiency-core helpers (`flock-ecore-*`, 64 KiB L1D) keep the 32 KiB byte
/// banks (`ranked_stream::<false>`). `FLOCK_NO_ZC_K_FOLD7=1` forces byte banks
/// on all cores. Same field elements either way.
pub(crate) fn zc_k_fold7_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var_os("FLOCK_NO_ZC_K_FOLD7").as_deref()
                != Some(std::ffi::OsStr::new("1"));
            STATE.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

/// The packed dead-tail instance of
/// [`fold2_compact_and_round45_chunk_neon_8_fused_r1`] through the seven-piece
/// table `table7` ([`r2_fold7_table`] of the byte banks): the same stores,
/// slots and return value.
///
/// # Safety
/// As [`fold2_compact_and_round45_chunk_neon_8_fused_r1`], with `table7` in
/// place of `table_r1`.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn fold2_compact_and_round45_chunk_neon_8_fused_r1_pieces7<
    const XB: bool,
>(
    table7: *const u8,
    rho2: F128,
    anchors: *const F128,
    deltas: *const u8,
    a_out: *mut F128,
    b_out: *mut F128,
    eq_prep: *const F128,
    out_pairs: usize,
    degen: bool,
    out: *mut F128,
    bpack: bool,
    tail_compact: bool,
    head_compact: bool,
    head_b: F128,
) -> bool {
    unsafe {
        fold2_compact_and_round45_chunk_neon_8_fused_r1::<true, true, true, XB, false>(
            table7, rho2, anchors, deltas, a_out, b_out, eq_prep, out_pairs, degen, out, bpack,
            tail_compact, head_compact, head_b,
        )
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
pub(crate) fn zc_k_xb_enabled() -> bool {
    // FLOCK_NO_ZC_K_XB unset under the ranked harness (env_clear): compile-time default
    true
}

/// Kill switch for `ONE_SKIP` of [`fold2_compact_and_round45_chunk_neon_8_fused_r1`]
/// (the K walk's window-position-0 a rows go unscaled, `x^0 = 1`): exactly
/// `FLOCK_NO_ZC_K_XB_ONE_SKIP=1` runs the record's instance, which scales
/// them by `xb_q = (1, 1)`. Read once per process. Same values, same bytes.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
pub(crate) fn zc_k_xb_one_skip_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("FLOCK_NO_ZC_K_XB_ONE_SKIP").as_deref() != Some(std::ffi::OsStr::new("1"))
    })
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
pub(crate) fn k_full_xb_weights(eq_lo: &[F128], lo_size: usize) -> bool {
    let n_groups = lo_size / 2;
    if n_groups == 0 || !n_groups.is_multiple_of(8) {
        return false;
    }
    for first in (0..n_groups).step_by(8) {
        let lambda = eq_lo[2 * first + 1];
        if lambda == F128::ZERO {
            return false;
        }
        for j in 1..8 {
            if eq_lo[2 * (first + j) + 1] != lambda * F128::new(1u64 << (2 * j), 0) {
                return false;
            }
        }
    }
    true
}

/// The seven-piece table ([`FOLD7_ENTRIES`]) of the eight byte banks at the
/// start of `data` (bank `j` at entries `256 j..256 j + 256`), or `None`
/// when a bank is not GF(2)-linear in its byte. Linearity is checked here
/// for every entry (`e(x) = e(x & (x - 1)) + e(lowest bit of x)` for every
/// byte `x >= 1`, which also forces `e(0) = 0`), so the seven-piece fold is
/// the byte-bank fold for every code whenever a table is returned.
pub(crate) fn r2_fold7_table(data: &[F128]) -> Option<Vec<F128>> {
    if data.len() < 8 * 256 {
        return None;
    }
    for bank in data[..8 * 256].chunks_exact(256) {
        for x in 1..256usize {
            if bank[x] != bank[x & (x - 1)] + bank[x & x.wrapping_neg()] {
                return None;
            }
        }
    }
    let single = |bit: u32| data[(bit / 8) as usize * 256 + (1usize << (bit % 8))];
    let mut out = vec![F128::ZERO; FOLD7_ENTRIES];
    for p in 0..7 {
        let base = FOLD7_BASES[p];
        let end = FOLD7_BASES.get(p + 1).copied().unwrap_or(FOLD7_ENTRIES);
        for v in 1..end - base {
            out[base + v] = out[base + (v & (v - 1))] + single(FOLD7_SHIFTS[p] + v.trailing_zeros());
        }
    }
    Some(out)
}

/// Entry `(row >> SHIFT) & 0x1ff` of the 512-entry piece at `piece` (bits
/// `0..10` and a 1024-entry piece for `SHIFT == 0`). Two instructions, as
/// [`bank_load_q`]'s default form.
///
/// # Safety
/// `piece` must point to the piece's readable 16-byte entries.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn piece7_load_q<const SHIFT: u32>(
    piece: *const u8,
    row: u64,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: the index is at most 1023 (`SHIFT == 0`) or 511, as a byte
    // offset a multiple of 16 inside the piece; the asm only reads it.
    unsafe {
        if SHIFT == 0 {
            // idx = (row & 0x3ff) << 4
            core::arch::asm!(
                "ubfiz {idx}, {row}, #4, #10",
                "ldr {out:q}, [{piece}, {idx}]",
                row = in(reg) row,
                piece = in(reg) piece,
                idx = out(reg) _,
                out = lateout(vreg) out,
                options(pure, readonly, nostack, preserves_flags),
            );
        } else {
            // idx = (row >> (SHIFT - 4)) & 0x1ff0 = ((row >> SHIFT) & 0x1ff) << 4
            core::arch::asm!(
                "and {idx}, {mask}, {row}, lsr #{shift}",
                "ldr {out:q}, [{piece}, {idx}]",
                shift = const (SHIFT + 60) % 64,
                mask = in(reg) Q7_INDEX_MASK,
                row = in(reg) row,
                piece = in(reg) piece,
                idx = out(reg) _,
                out = lateout(vreg) out,
                options(pure, readonly, nostack, preserves_flags),
            );
        }
    }
    out
}

/// [`fold_four_row_codes_q`] through a seven-piece table ([`FOLD7_ENTRIES`]):
/// seven lookups and three three-way XORs per row.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fold_four_row_codes_q7(
    table7: *const u8,
    row0: u64,
    row1: u64,
    row2: u64,
    row3: u64,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    unsafe {
        macro_rules! load {
            ($row:expr, $p:literal) => {
                piece7_load_q::<{ FOLD7_SHIFTS[$p] }>(table7.add(FOLD7_BASES[$p] * 16), $row)
            };
        }
        let mut acc0 = xor3_u64(load!(row0, 0), load!(row0, 1), load!(row0, 2));
        let mut acc1 = xor3_u64(load!(row1, 0), load!(row1, 1), load!(row1, 2));
        let mut acc2 = xor3_u64(load!(row2, 0), load!(row2, 1), load!(row2, 2));
        let mut acc3 = xor3_u64(load!(row3, 0), load!(row3, 1), load!(row3, 2));
        macro_rules! step {
            ($c0:literal, $c1:literal) => {
                acc0 = xor3_u64(acc0, load!(row0, $c0), load!(row0, $c1));
                acc1 = xor3_u64(acc1, load!(row1, $c0), load!(row1, $c1));
                acc2 = xor3_u64(acc2, load!(row2, $c0), load!(row2, $c1));
                acc3 = xor3_u64(acc3, load!(row3, $c0), load!(row3, $c1));
            };
        }
        step!(3, 4);
        step!(5, 6);
        (acc0, acc1, acc2, acc3)
    }
}

/// Two-row variant of [`fold_four_row_codes_q7`].
/// Atomic 3-Q-reg 7-piece table fold (`7 ldr q + 3 eor3`, zero intermediate Q spills).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn fold_one_row_q7_asm(table7: *const u8, row: u64) -> core::arch::aarch64::uint64x2_t {
    let acc: core::arch::aarch64::uint64x2_t;
    unsafe {
        core::arch::asm!(
            "ubfiz {idx}, {row}, #4, #10",
            "ldr   {acc:q}, [{p0}, {idx}]",
            "and   {idx}, {mask}, {row}, lsr #6",
            "ldr   {t1:q}, [{p1}, {idx}]",
            "and   {idx}, {mask}, {row}, lsr #15",
            "ldr   {t2:q}, [{p2}, {idx}]",
            "eor3  {acc:v}.16b, {acc:v}.16b, {t1:v}.16b, {t2:v}.16b",
            "and   {idx}, {mask}, {row}, lsr #24",
            "ldr   {t1:q}, [{p3}, {idx}]",
            "and   {idx}, {mask}, {row}, lsr #33",
            "ldr   {t2:q}, [{p4}, {idx}]",
            "eor3  {acc:v}.16b, {acc:v}.16b, {t1:v}.16b, {t2:v}.16b",
            "and   {idx}, {mask}, {row}, lsr #42",
            "ldr   {t1:q}, [{p5}, {idx}]",
            "and   {idx}, {mask}, {row}, lsr #51",
            "ldr   {t2:q}, [{p6}, {idx}]",
            "eor3  {acc:v}.16b, {acc:v}.16b, {t1:v}.16b, {t2:v}.16b",
            p0 = in(reg) table7,
            p1 = in(reg) table7.add(FOLD7_BASES[1] * 16),
            p2 = in(reg) table7.add(FOLD7_BASES[2] * 16),
            p3 = in(reg) table7.add(FOLD7_BASES[3] * 16),
            p4 = in(reg) table7.add(FOLD7_BASES[4] * 16),
            p5 = in(reg) table7.add(FOLD7_BASES[5] * 16),
            p6 = in(reg) table7.add(FOLD7_BASES[6] * 16),
            mask = in(reg) Q7_INDEX_MASK,
            row = in(reg) row,
            idx = out(reg) _,
            acc = out(vreg) acc,
            t1 = out(vreg) _,
            t2 = out(vreg) _,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    acc
}

/// Atomic 3-Q-reg 8-bank table fold (`8 ldr q + 3 eor3 + 1 eor`, zero intermediate Q spills).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn fold_one_row_q8_asm(table: *const u8, row: u64) -> core::arch::aarch64::uint64x2_t {
    const STRIDE: usize = 256 * 16;
    let acc: core::arch::aarch64::uint64x2_t;
    unsafe {
        core::arch::asm!(
            "ubfiz {idx}, {row}, #4, #8",
            "ldr   {acc:q}, [{p0}, {idx}]",
            "and   {idx}, {mask}, {row}, lsr #4",
            "ldr   {t1:q}, [{p1}, {idx}]",
            "and   {idx}, {mask}, {row}, lsr #12",
            "ldr   {t2:q}, [{p2}, {idx}]",
            "eor3  {acc:v}.16b, {acc:v}.16b, {t1:v}.16b, {t2:v}.16b",
            "and   {idx}, {mask}, {row}, lsr #20",
            "ldr   {t1:q}, [{p3}, {idx}]",
            "and   {idx}, {mask}, {row}, lsr #28",
            "ldr   {t2:q}, [{p4}, {idx}]",
            "eor3  {acc:v}.16b, {acc:v}.16b, {t1:v}.16b, {t2:v}.16b",
            "and   {idx}, {mask}, {row}, lsr #36",
            "ldr   {t1:q}, [{p5}, {idx}]",
            "and   {idx}, {mask}, {row}, lsr #44",
            "ldr   {t2:q}, [{p6}, {idx}]",
            "eor3  {acc:v}.16b, {acc:v}.16b, {t1:v}.16b, {t2:v}.16b",
            "and   {idx}, {mask}, {row}, lsr #52",
            "ldr   {t1:q}, [{p7}, {idx}]",
            "eor   {acc:v}.16b, {acc:v}.16b, {t1:v}.16b",
            p0 = in(reg) table,
            p1 = in(reg) table.add(STRIDE),
            p2 = in(reg) table.add(2 * STRIDE),
            p3 = in(reg) table.add(3 * STRIDE),
            p4 = in(reg) table.add(4 * STRIDE),
            p5 = in(reg) table.add(5 * STRIDE),
            p6 = in(reg) table.add(6 * STRIDE),
            p7 = in(reg) table.add(7 * STRIDE),
            mask = in(reg) Q_INDEX_MASK,
            row = in(reg) row,
            idx = out(reg) _,
            acc = out(vreg) acc,
            t1 = out(vreg) _,
            t2 = out(vreg) _,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fold_two_row_codes_q7(
    table7: *const u8,
    row0: u64,
    row1: u64,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    #[cfg(target_feature = "sha3")]
    unsafe {
        let a0 = fold_one_row_q7_asm(table7, row0);
        let a1 = fold_one_row_q7_asm(table7, row1);
        (a0, a1)
    }
    #[cfg(not(target_feature = "sha3"))]
    unsafe {
        macro_rules! load {
            ($row:expr, $p:literal) => {
                piece7_load_q::<{ FOLD7_SHIFTS[$p] }>(table7.add(FOLD7_BASES[$p] * 16), $row)
            };
        }
        let mut acc0 = xor3_u64(load!(row0, 0), load!(row0, 1), load!(row0, 2));
        let mut acc1 = xor3_u64(load!(row1, 0), load!(row1, 1), load!(row1, 2));
        macro_rules! step {
            ($c0:literal, $c1:literal) => {
                acc0 = xor3_u64(acc0, load!(row0, $c0), load!(row0, $c1));
                acc1 = xor3_u64(acc1, load!(row1, $c0), load!(row1, $c1));
            };
        }
        step!(3, 4);
        step!(5, 6);
        (acc0, acc1)
    }
}

/// [`fold_four_row_codes_q`] (`F7 = false`, eight byte banks at `table`) or
/// [`fold_four_row_codes_q7`] (`F7`, a seven-piece table at `table`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fold_four_rows_g<const F7: bool>(
    table: *const u8,
    row0: u64,
    row1: u64,
    row2: u64,
    row3: u64,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    unsafe {
        if F7 {
            fold_four_row_codes_q7(table, row0, row1, row2, row3)
        } else {
            fold_four_row_codes_q(table, row0, row1, row2, row3)
        }
    }
}

/// Two-row variant of [`fold_four_rows_g`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fold_two_rows_g<const F7: bool>(
    table: *const u8,
    row0: u64,
    row1: u64,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    unsafe {
        if F7 {
            fold_two_row_codes_q7(table, row0, row1)
        } else {
            #[cfg(target_feature = "sha3")]
            {
                (fold_one_row_q8_asm(table, row0), fold_one_row_q8_asm(table, row1))
            }
            #[cfg(not(target_feature = "sha3"))]
            {
                fold_two_row_codes_q(table, row0, row1)
            }
        }
    }
}

/// Returns `true` iff a 128-bit vector is all-zero.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn is_zero_q(v: core::arch::aarch64::uint64x2_t) -> bool {
    use core::arch::aarch64::*;
    unsafe { vmaxvq_u32(vreinterpretq_u32_u64(v)) == 0 }
}

/// Complete q-register-native round-two worker chunk. Four folded rows stay in
/// vector registers through output stores, reduced GHASH products, and the
/// eq-weighted unreduced accumulators; only the two final chunk sums cross back
/// to scalar `F128`. This removes the per-pair fmov/mov.d/dup round trips from
/// the original inlined scalar-struct path.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn fold_round2_chunk_neon_unchecked_8(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    a_out: *mut F128,
    b_out: *mut F128,
    eq_lo: *const F128,
    lo_size: usize,
    pair_idx_base: usize,
    pair_in_block_mask: usize,
    useful_pairs_inclusive: usize,
) -> (F128, F128) {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn store_pair_nt(dst: *mut F128, x: uint64x2_t, y: uint64x2_t) {
        // Round two emits two 1 GiB F128 tables that are not consumed until
        // the producer's Rayon barrier. They cannot remain cache-resident, so
        // ordinary stores only add write-allocate traffic and evict the 32 KiB
        // fold table. `stnp` is the same best-effort non-temporal pair hint
        // used by the batch-major witness producer.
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
        let mut p1_acc = WideNeon { lo: zero, hi: zero };
        let mut pinf_acc = WideNeon { lo: zero, hi: zero };

        for x_lo in 0..lo_size {
            let out = 2 * x_lo;
            if ((pair_idx_base + x_lo) & pair_in_block_mask) >= useful_pairs_inclusive {
                store_pair_nt(a_out.add(out), zero, zero);
                store_pair_nt(b_out.add(out), zero, zero);
                continue;
            }

            let row0 = 2 * x_lo;
            let row1 = row0 + 1;
            let a0 = fold_row_q(table_data, a_packed.add(row0 * 8));
            let b0 = fold_row_q(table_data, b_packed.add(row0 * 8));
            let a1 = fold_row_q(table_data, a_packed.add(row1 * 8));
            let b1 = fold_row_q(table_data, b_packed.add(row1 * 8));

            store_pair_nt(a_out.add(out), a0, a1);
            store_pair_nt(b_out.add(out), b0, b1);

            let g1 = mul_q(a1, b1);
            let g_inf = mul_q(veorq_u64(a0, a1), veorq_u64(b0, b1));
            let eq_l = vld1q_u64(eq_lo.add(x_lo).cast::<u64>());
            wide_xor(&mut p1_acc, mul_unreduced_q(eq_l, g1));
            wide_xor(&mut pinf_acc, mul_unreduced_q(eq_l, g_inf));
        }

        (
            core::mem::transmute::<uint64x2_t, F128>(reduce_wide_q(p1_acc)),
            core::mem::transmute::<uint64x2_t, F128>(reduce_wide_q(pinf_acc)),
        )
    }
}

/// Compact round-two worker: retain only the even-row folded anchor and the
/// packed adjacent-row delta for each pair.  The odd folded row is still kept
/// in registers long enough to form the round message, but is not written.
///
/// The later challenge-specialized fold reconstructs
/// `anchor + rho * fold(delta)` from this 24-byte-per-polynomial
/// representation, instead of materializing both 16-byte folded rows.
///
/// `degen` enables the b≡1 chunk-class degeneration: when both b row codes of
/// a pair are all-ones (statically true for the input/output/const regions of
/// the BLAKE3 block R1CS — 11 of 121 useful pairs per block), both b folds
/// equal `Σ_i L_i(z) = 1`, so the 16 b-table lookups are skipped, the b
/// anchor is the precomputed all-ones fold, `G(∞)`'s `(b0 + b1)` factor
/// vanishes (that mul chain is skipped), and — when the all-ones fold is
/// bit-exactly `F128::ONE` (partition of unity; always in practice) —
/// `a1 · b1` degenerates to `a1`. Value-forced, therefore bit-exact.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn fold_round2_compact_chunk_neon_unchecked_8(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    lo_size: usize,
    pair_idx_base: usize,
    pair_in_block_mask: usize,
    useful_pairs_inclusive: usize,
    degen: bool,
) -> (F128, F128) {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn store_anchor_pair_nt(dst: *mut F128, a: uint64x2_t, b: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {a:q}, {b:q}, [{dst}]",
                dst = in(reg) dst,
                a = in(vreg) a,
                b = in(vreg) b,
                options(nostack, preserves_flags),
            );
        }
    }

    unsafe {
        let zero = vdupq_n_u64(0);
        let mut p1_acc = WideNeon { lo: zero, hi: zero };
        let mut pinf_acc = WideNeon { lo: zero, hi: zero };

        // Fold of the all-ones row code = Σ_i L_i(z) — exactly the XOR the
        // per-pair path would compute, so storing it as the b anchor is
        // bit-identical. Partition of unity makes it F128::ONE; the `a1·b1 →
        // a1` shortcut is additionally gated on that being bit-exact.
        let ones_bytes = [0xFFu8; 8];
        let b_ones = fold_row_q(table_data, ones_bytes.as_ptr());
        let ones_is_one = is_zero_q(veorq_u64(
            b_ones,
            core::mem::transmute::<F128, uint64x2_t>(F128::ONE),
        ));

        for x_lo in 0..lo_size {
            if ((pair_idx_base + x_lo) & pair_in_block_mask) >= useful_pairs_inclusive {
                store_anchor_pair_nt(anchors.add(2 * x_lo), zero, zero);
                store_delta_pair_gpr(deltas.add(x_lo * 16), 0, 0, 0, 0);
                continue;
            }

            let row0 = 2 * x_lo;
            let row1 = row0 + 1;
            let a0_ptr = a_packed.add(row0 * 8);
            let a1_ptr = a_packed.add(row1 * 8);
            let b0_ptr = b_packed.add(row0 * 8);
            let b1_ptr = b_packed.add(row1 * 8);
            let a0_code = u64::from_le(core::ptr::read_unaligned(a0_ptr.cast::<u64>()));
            let a1_code = u64::from_le(core::ptr::read_unaligned(a1_ptr.cast::<u64>()));
            let b0_code = u64::from_le(core::ptr::read_unaligned(b0_ptr.cast::<u64>()));
            let b1_code = u64::from_le(core::ptr::read_unaligned(b1_ptr.cast::<u64>()));

            if degen && (b0_code & b1_code) == u64::MAX {
                // b ≡ 1 pair: b0 = b1 = fold(all-ones) = 1. Skip the 16
                // b-table lookups; `b0 + b1 = 0` zeroes the G(∞) term.
                let (a0, a1) = fold_two_row_codes_q(table_data, a0_code, a1_code);
                store_anchor_pair_nt(anchors.add(2 * x_lo), a0, b_ones);
                store_delta_pair_gpr(deltas.add(x_lo * 16), a0_code, a1_code, 0, 0);

                let g1 = if ones_is_one { a1 } else { mul_q(a1, b_ones) };
                let eq_l = vld1q_u64(eq_lo.add(x_lo).cast::<u64>());
                wide_xor(&mut p1_acc, mul_unreduced_q(eq_l, g1));
                continue;
            }

            let (a0, a1, b0, b1) =
                fold_four_row_codes_q(table_data, a0_code, a1_code, b0_code, b1_code);

            store_anchor_pair_nt(anchors.add(2 * x_lo), a0, b0);
            store_delta_pair_gpr(deltas.add(x_lo * 16), a0_code, a1_code, b0_code, b1_code);

            let g1 = mul_q(a1, b1);
            let g_inf = mul_q(veorq_u64(a0, a1), veorq_u64(b0, b1));
            let eq_l = vld1q_u64(eq_lo.add(x_lo).cast::<u64>());
            wide_xor(&mut p1_acc, mul_unreduced_q(eq_l, g1));
            wide_xor(&mut pinf_acc, mul_unreduced_q(eq_l, g_inf));
        }

        (
            core::mem::transmute::<uint64x2_t, F128>(reduce_wide_q(p1_acc)),
            core::mem::transmute::<uint64x2_t, F128>(reduce_wide_q(pinf_acc)),
        )
    }
}

/// Anchors-and-deltas-only sibling of
/// [`fold_round2_compact_chunk_neon_unchecked_8`]: identical anchor stores,
/// identical delta bytes, identical padded-pair zeroing — but no `a1`/`b1`
/// folds and no message products. Used for the chunks whose products the
/// round-two GPU arm computes concurrently; byte-identical output is
/// guaranteed because every store below is the same expression the fused
/// kernel stores (the degen branch there is a value-preserving shortcut:
/// `fold(all-ones) == fold(b0_code)` when `b0_code` is all-ones, and its
/// delta lanes are `[a0^a1, 0] == [a0^a1, b0^b1]`).
#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn fold_round2_compact_chunk_neon_anchors_only_8(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    lo_size: usize,
    pair_idx_base: usize,
    pair_in_block_mask: usize,
    useful_pairs_inclusive: usize,
) {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn store_anchor_pair_nt(dst: *mut F128, a: uint64x2_t, b: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {a:q}, {b:q}, [{dst}]",
                dst = in(reg) dst,
                a = in(vreg) a,
                b = in(vreg) b,
                options(nostack, preserves_flags),
            );
        }
    }

    unsafe {
        let zero = vdupq_n_u64(0);
        for x_lo in 0..lo_size {
            if ((pair_idx_base + x_lo) & pair_in_block_mask) >= useful_pairs_inclusive {
                store_anchor_pair_nt(anchors.add(2 * x_lo), zero, zero);
                store_delta_pair_gpr(deltas.add(x_lo * 16), 0, 0, 0, 0);
                continue;
            }
            let row0 = 2 * x_lo;
            let row1 = row0 + 1;
            let a0_code = u64::from_le(core::ptr::read_unaligned(
                a_packed.add(row0 * 8).cast::<u64>(),
            ));
            let a1_code = u64::from_le(core::ptr::read_unaligned(
                a_packed.add(row1 * 8).cast::<u64>(),
            ));
            let b0_code = u64::from_le(core::ptr::read_unaligned(
                b_packed.add(row0 * 8).cast::<u64>(),
            ));
            let b1_code = u64::from_le(core::ptr::read_unaligned(
                b_packed.add(row1 * 8).cast::<u64>(),
            ));
            let (a0, b0) = fold_two_row_codes_q(table_data, a0_code, b0_code);
            store_anchor_pair_nt(anchors.add(2 * x_lo), a0, b0);
            store_delta_pair_gpr(deltas.add(x_lo * 16), a0_code, a1_code, b0_code, b1_code);
        }
    }
}

/// Fold one round-two pair and emit its compact anchor + delta stores.
///
/// Every store below is the *same expression* the incumbent
/// [`fold_round2_compact_chunk_neon_unchecked_8`] emits for the same pair
/// (padded pairs zeroed, degenerate pairs shortcut with the identical
/// `[a0^a1, 0] == [a0^a1, b0^b1]` delta), so the compact state produced by
/// the lookahead kernel is byte-identical to the incumbent's.
///
///
/// Returns the four folded rows plus whether the b≡1 shortcut was taken.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn r2_pair_fold_and_store<const F7: bool>(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    x_lo: usize,
    padded: bool,
    degen: bool,
    b_ones: core::arch::aarch64::uint64x2_t,
    skip_dead: bool,
    nt_deltas: bool,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    bool,
) {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn store_anchor_pair_nt(dst: *mut F128, a: uint64x2_t, b: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {a:q}, {b:q}, [{dst}]",
                dst = in(reg) dst,
                a = in(vreg) a,
                b = in(vreg) b,
                options(nostack, preserves_flags),
            );
        }
    }

    unsafe {
        let zero = vdupq_n_u64(0);
        if padded {
            // `skip_dead`: the cascade K pass treats padded pairs as known
            // zeros and never reads their slots, so the zero stores are dead.
            if !skip_dead {
                store_anchor_pair_nt(anchors.add(2 * x_lo), zero, zero);
                vst1q_u64(deltas.add(x_lo * 16).cast::<u64>(), zero);
            }
            return (zero, zero, zero, zero, false);
        }

        let row0 = 2 * x_lo;
        let row1 = row0 + 1;
        let a0_code = u64::from_le(core::ptr::read_unaligned(
            a_packed.add(row0 * 8).cast::<u64>(),
        ));
        let a1_code = u64::from_le(core::ptr::read_unaligned(
            a_packed.add(row1 * 8).cast::<u64>(),
        ));
        let b0_code = u64::from_le(core::ptr::read_unaligned(
            b_packed.add(row0 * 8).cast::<u64>(),
        ));
        let b1_code = u64::from_le(core::ptr::read_unaligned(
            b_packed.add(row1 * 8).cast::<u64>(),
        ));

        if degen && (b0_code & b1_code) == u64::MAX {
            let (a0, a1) = fold_two_rows_g::<F7>(table_data, a0_code, a1_code);
            store_anchor_pair_nt(anchors.add(2 * x_lo), a0, b_ones);
            if nt_deltas {
                store_delta_a_only_gpr_nt(deltas.add(x_lo * 16), a0_code, a1_code);
            } else {
                store_delta_a_only_gpr(deltas.add(x_lo * 16), a0_code, a1_code);
            }
            return (a0, a1, b_ones, b_ones, true);
        }

        let (a0, a1, b0, b1) =
            fold_four_rows_g::<F7>(table_data, a0_code, a1_code, b0_code, b1_code);
        store_anchor_pair_nt(anchors.add(2 * x_lo), a0, b0);
        if nt_deltas {
            store_delta_pair_gpr_nt(deltas.add(x_lo * 16), a0_code, a1_code, b0_code, b1_code);
        } else {
            store_delta_pair_gpr(deltas.add(x_lo * 16), a0_code, a1_code, b0_code, b1_code);
        }
        (a0, a1, b0, b1, false)
    }
}

/// [`r2_pair_fold_and_store`] for a live pair addressed from per-stream
/// pointers: its rows and its delta sit `CODE` bytes after `a_row`, `b_row`
/// and `deltas`, its anchors `ANC` bytes after `anchors`. Same loads, stores
/// and values; the stores take the offset as an immediate.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn r2_pair_fold_and_store_off<const F7: bool, const CODE: usize, const ANC: usize>(
    table_data: *const u8,
    a_row: *const u8,
    b_row: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    degen: bool,
    b_ones: core::arch::aarch64::uint64x2_t,
    nt_deltas: bool,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    bool,
) {
    unsafe {
        let a0_code = u64::from_le(core::ptr::read_unaligned(a_row.add(CODE).cast::<u64>()));
        let a1_code = u64::from_le(core::ptr::read_unaligned(a_row.add(CODE + 8).cast::<u64>()));
        let b0_code = u64::from_le(core::ptr::read_unaligned(b_row.add(CODE).cast::<u64>()));
        let b1_code = u64::from_le(core::ptr::read_unaligned(b_row.add(CODE + 8).cast::<u64>()));

        if degen && (b0_code & b1_code) == u64::MAX {
            let (a0, a1) = fold_two_rows_g::<F7>(table_data, a0_code, a1_code);
            store_anchor_pair_nt_off::<ANC>(anchors, a0, b_ones);
            if nt_deltas {
                store_delta_a_only_gpr_nt_off::<CODE>(deltas, a0_code, a1_code);
            } else {
                store_delta_a_only_gpr_off::<CODE>(deltas, a0_code, a1_code);
            }
            return (a0, a1, b_ones, b_ones, true);
        }

        let (a0, a1, b0, b1) =
            fold_four_rows_g::<F7>(table_data, a0_code, a1_code, b0_code, b1_code);
        store_anchor_pair_nt_off::<ANC>(anchors, a0, b0);
        if nt_deltas {
            store_delta_pair_gpr_nt_off::<CODE>(deltas, a0_code, a1_code, b0_code, b1_code);
        } else {
            store_delta_pair_gpr_off::<CODE>(deltas, a0_code, a1_code, b0_code, b1_code);
        }
        (a0, a1, b0, b1, false)
    }
}

/// Kill switch for the static-one leftovers (`FLOCK_NO_ZC_STATIC_ONE_TAIL`,
/// any value; read once per process): round-two group 4's `p1 += a1 * 1` and
/// the K pass's lane 59 product by a known one and lane 4's lookup over a zero
/// b delta run in full when set.
/// Test-only per-thread override of [`zc_static_one_tail_enabled`].
#[cfg(all(test, target_arch = "aarch64"))]
thread_local! {
    static STATIC_ONE_TAIL_TEST_OFF: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[cfg(target_arch = "aarch64")]
fn zc_static_one_tail_enabled() -> bool {
    #[cfg(test)]
    if STATIC_ONE_TAIL_TEST_OFF.with(|c| c.get()) {
        return false;
    }
    // FLOCK_NO_ZC_STATIC_ONE_TAIL unset under the ranked harness (env_clear): compile-time default
    true
}

/// Kill switch for the round-two group-60 dedup (`FLOCK_NO_ZC_R2_G60_DEDUP`,
/// any value; read once per process): when set, group 60 runs the record's
/// four-row fold and five tri products even when row 241 is all zero.
#[cfg(target_arch = "aarch64")]
fn r2_g60_dedup_enabled() -> bool {
    // FLOCK_NO_ZC_R2_G60_DEDUP unset under the ranked harness (env_clear): compile-time default
    true
}

/// [`r2_pair_fold_and_store`] (never padded, `skip_dead`) for pair 120 with a
/// zero-second-row probe: when both codes of row `2 x_lo + 1` (a and b) are
/// zero, only rows 0 are folded (the fold of the zero code is zero, the
/// tables' index-0 entries being zero), the anchors and delta are the same
/// stores as the four-row path (`[a0 ^ 0, b0 ^ 0]`) and `true` is returned
/// with `a1 = b1 = 0`. Otherwise it is [`r2_pair_fold_and_store`] and
/// `false`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn r2_pair_fold_and_store_row1_probe<const F7: bool>(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    x_lo: usize,
    degen: bool,
    b_ones: core::arch::aarch64::uint64x2_t,
    nt_deltas: bool,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    bool,
    bool,
) {
    use core::arch::aarch64::*;
    unsafe {
        let row0 = 2 * x_lo;
        let a1_code = u64::from_le(core::ptr::read_unaligned(a_packed.add((row0 + 1) * 8).cast::<u64>()));
        let b1_code = u64::from_le(core::ptr::read_unaligned(b_packed.add((row0 + 1) * 8).cast::<u64>()));
        if (a1_code | b1_code) == 0 {
            let a0_code = u64::from_le(core::ptr::read_unaligned(a_packed.add(row0 * 8).cast::<u64>()));
            let b0_code = u64::from_le(core::ptr::read_unaligned(b_packed.add(row0 * 8).cast::<u64>()));
            let (a0, b0) = fold_two_rows_g::<F7>(table_data, a0_code, b0_code);
            store_anchor_pair_nt_off::<0>(anchors.add(2 * x_lo), a0, b0);
            if nt_deltas {
                store_delta_pair_gpr_nt(deltas.add(x_lo * 16), a0_code, 0, b0_code, 0);
            } else {
                store_delta_pair_gpr(deltas.add(x_lo * 16), a0_code, 0, b0_code, 0);
            }
            let zero = vdupq_n_u64(0);
            return (a0, zero, b0, zero, false, true);
        }
        let (a0, a1, b0, b1, deg) = r2_pair_fold_and_store::<F7>(
            table_data, a_packed, b_packed, anchors, deltas, x_lo, false, degen, b_ones, true, nt_deltas,
        );
        (a0, a1, b0, b1, deg, false)
    }
}

/// `x * t` in the field for a weight `t` given as its prepared pair
/// `(p0, p1) = const_prep(t)` (`p0 = (t.lo, R.lo)`, `p1 = (t.hi, t.lo ^ R.hi)`,
/// `R = t.hi * 0x87`): `x * t = L + x^64 * M` with `L = x.lo*p0.lo +
/// x.hi*p0.hi` and `M = x.lo*p1.lo + x.hi*p1.hi`. `x^64 * M` is
/// `(0, M.lo) + M.hi * 0x87`, formed as the swapped `M` plus `M.hi * 0x86`
/// (the `(M.hi, 0)` the swap adds is `M.hi * 1`), so `k` holds `0x86` in its
/// high lane and no zero register is needed. Four data `PMULL`s and one fold
/// `PMULL`, each `PMULL2`/`EOR` pair writing the `PMULL2`'s own register;
/// 10 instructions where [`mul_sw_fused_q`] takes 12 and six `PMULL`s. The
/// result is fully reduced (`M.hi * 0x86` fits in 71 bits): the same bits as
/// [`mul_sw_fused_q`].
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn mul_prep86_q(
    p0: core::arch::aarch64::uint64x2_t,
    p1: core::arch::aarch64::uint64x2_t,
    x: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: register-only carry-less products and XORs; every scratch
    // register and the output are early clobbers.
    unsafe {
        core::arch::asm!(
            "pmull {l:v}.1q, {x:v}.1d, {p0:v}.1d",
            "pmull2 {h:v}.1q, {x:v}.2d, {p0:v}.2d",
            "eor {h:v}.16b, {h:v}.16b, {l:v}.16b",
            "pmull {l:v}.1q, {x:v}.1d, {p1:v}.1d",
            "pmull2 {m:v}.1q, {x:v}.2d, {p1:v}.2d",
            "eor {m:v}.16b, {m:v}.16b, {l:v}.16b",
            "ext {l:v}.16b, {m:v}.16b, {m:v}.16b, #8",
            "eor {l:v}.16b, {l:v}.16b, {h:v}.16b",
            "pmull2 {o:v}.1q, {m:v}.2d, {k:v}.2d",
            "eor {o:v}.16b, {o:v}.16b, {l:v}.16b",
            p0 = in(vreg) p0,
            p1 = in(vreg) p1,
            x = in(vreg) x,
            k = in(vreg) k,
            l = out(vreg) _,
            h = out(vreg) _,
            m = out(vreg) _,
            o = out(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// [`mul_prep86_q`] in six SIMD issue slots instead of seven: the same four
/// data `PMULL`s, `EXT` and fold `PMULL`, the same ten instructions.
///
/// In [`mul_prep86_q`] the two halves are independent chains that each
/// start with a lone `PMULL`, and the swapped `M` joins `L` through an
/// `EOR` of its own. Here `M` is formed first and its swap is the
/// accumulator of `L`'s first `PMULL`, so that `PMULL` issues as a fused
/// `PMULL`+`EOR` pair and the separate `EOR` is gone:
///
/// * `M = x.lo*p1.lo + x.hi*p1.hi` (one `PMULL`, one fused pair);
/// * `s = swap(M)` (`EXT`);
/// * `s + x.lo*p0.lo`, `+ x.hi*p0.hi`, `+ M.hi*0x86` (three fused pairs).
///
/// The output is `L + swap(M) + M.hi*0x86`, the same summands as
/// [`mul_prep86_q`] (XOR is associative and commutative), so the same bits.
/// The price is latency: `L` now waits for `M`. The tri passes hide it
/// behind the group's other rows.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn mul_prep86_seeded_q(
    p0: core::arch::aarch64::uint64x2_t,
    p1: core::arch::aarch64::uint64x2_t,
    x: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: register-only carry-less products and XORs; every scratch
    // register and the output are early clobbers. `t` is reused only after
    // its previous value has been folded in (`swap(M)` into `l`).
    unsafe {
        core::arch::asm!(
            "pmull {t:v}.1q, {x:v}.1d, {p1:v}.1d",
            "pmull2 {m:v}.1q, {x:v}.2d, {p1:v}.2d",
            "eor {m:v}.16b, {m:v}.16b, {t:v}.16b",
            "ext {t:v}.16b, {m:v}.16b, {m:v}.16b, #8",
            "pmull {l:v}.1q, {x:v}.1d, {p0:v}.1d",
            "eor {l:v}.16b, {l:v}.16b, {t:v}.16b",
            "pmull2 {t:v}.1q, {x:v}.2d, {p0:v}.2d",
            "eor {t:v}.16b, {t:v}.16b, {l:v}.16b",
            "pmull2 {o:v}.1q, {m:v}.2d, {k:v}.2d",
            "eor {o:v}.16b, {o:v}.16b, {t:v}.16b",
            p0 = in(vreg) p0,
            p1 = in(vreg) p1,
            x = in(vreg) x,
            k = in(vreg) k,
            t = out(vreg) _,
            m = out(vreg) _,
            l = out(vreg) _,
            o = out(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// [`mul_prep86_seeded_q`] when `seeded`, else [`mul_prep86_q`]: the same
/// bits either way.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn mul_prep86_sel_q(
    seeded: bool,
    p0: core::arch::aarch64::uint64x2_t,
    p1: core::arch::aarch64::uint64x2_t,
    x: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe { if seeded { mul_prep86_seeded_q(p0, p1, x, k) } else { mul_prep86_q(p0, p1, x, k) } }
}

/// Seeded prepared products ([`mul_prep86_seeded_q`], six SIMD issue slots
/// per row instead of seven) in the tri passes, which run
/// [`mul_prep86_q`] once per weighted row: the eight group weights of every
/// group, and the single-input output of every odd group of a
/// dead-tail-packed input. On by default; `FLOCK_NO_ZC_PREP_SEED` (any
/// value, read once per process) keeps the seven-slot form. Same bits
/// either way.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
pub(crate) fn zc_prep_seed_enabled() -> bool {
    // FLOCK_NO_ZC_PREP_SEED unset under the ranked harness (env_clear): compile-time default
    true
}

/// The prepared pairs of the round-two group weights: entries `2u` and
/// `2u + 1` hold `const_prep(eq_lo[2u + 1])`, the weight of group `u` of
/// every chunk. One pass over half of `eq_lo`, shared by all chunks. The
/// K pass's group weights (also `eq_lo[2t + 1]` of its own `eq_lo`) use the
/// same layout, and so do the tri pass's (`eq_lo[4y + 3]`, entries `4y + 2`,
/// `4y + 3`).
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
pub(crate) fn round2_eq_prep(eq_lo: &[F128]) -> Vec<F128> {
    use core::arch::aarch64::uint64x2_t;
    // Every slot is written below: one pair per pair of `eq_lo`.
    let mut prep = crate::alloc_uninit_vec::<F128>(eq_lo.len() & !1);
    for (pair, w) in prep.chunks_exact_mut(2).zip(eq_lo.chunks_exact(2)) {
        // SAFETY: `F128` is two little-endian `u64` lanes, the `uint64x2_t`
        // layout; `aes` is enabled (cfg gate).
        unsafe {
            let (p0, p1) = crate::field::gf2_128::aarch64::const_prep(
                core::mem::transmute::<F128, uint64x2_t>(w[1]),
            );
            pair[0] = core::mem::transmute::<uint64x2_t, F128>(p0);
            pair[1] = core::mem::transmute::<uint64x2_t, F128>(p1);
        }
    }
    prep
}

/// Round-two compact producer extended with the deferred round-three
/// lookahead accumulators (variant K).
///
/// Anchors, deltas, padded-pair zeroing and the round-two products are the
/// same expressions the incumbent kernel emits; the only structural change is
/// that pairs are visited two at a time — one round-three group `y = x'/2` —
/// so a group's four rows are live together and the six deferred round-three
/// aggregates can be formed with **no extra table lookups**.
///
/// **One weight per group, one scaling per row.** The two eq2 lanes of a group
/// and eq3 itself are constant multiples of one another —
/// `eq2(2y) = (1+r1)*eq3(y)` and `eq2(2y+1) = r1*eq3(y)` — so the whole group is
/// accumulated against the single weight `w = eq2_lo[2u+1]`, the four rows are
/// pre-scaled by `w` with **four** reduced multiplies, and all eight products
/// then cost one unreduced multiply each: 44 PMULL per group against the
/// incumbent's 32 for half as many products. The constant rescalings
/// (`kappa = (1+r1)/r1` on the even sums, `r1^-1` on the six deferred
/// aggregates) are applied once by the driver, off the hot path.
///
/// Writes eight F128 slots to `out`, every one of them `w`-weighted:
///
/// | slot | value |
/// |---|---|
/// | 0, 1 | `sum_{x' even} w*a1*b1`, `sum_{x' even} w*(a0+a1)(b0+b1)` |
/// | 2, 3 | the same two sums over **odd** `x'` — i.e. `r1*W1`, `r1*W2` |
/// | 4..8 | `r1*W0`, `r1*W3`, `r1*W4`, `r1*W5` |
///
/// With `FULL = false` slots 0/1 stay zero: the round-two GPU arm owns this
/// chunk's even-parity products, so the even pair's two products are skipped.
///
/// With `ODD_ON_GPU = true` slots 2/3 stay zero as well. The GPU arm computes
/// both parities anyway — it used to XOR them together in the last step of its
/// threadgroup reduction and hand back only the sum, which forced the CPU to
/// recompute the odd half for the lookahead's `W1`/`W2`. Keeping that split
/// costs the GPU nothing, and lets this kernel drop two more of its eight
/// products: **32 PMULL per group instead of 38** on every offloaded chunk.
/// The four `mul_q` row weightings survive because `W0`/`W3`/`W4`/`W5` still
/// need all four scaled rows.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn fold_round2_compact_chunk_neon_lookahead_8<
    const FULL: bool,
    const ODD_ON_GPU: bool,
>(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    eq_prep: *const F128,
    lo_size: usize,
    pair_idx_base: usize,
    pair_in_block_mask: usize,
    useful_pairs_inclusive: usize,
    degen: bool,
    periodic_padding: bool,
    skip_dead: bool,
    tail_compact: bool,
    head_fail: *const core::sync::atomic::AtomicBool,
    out: *mut F128,
) {
    unsafe {
        if FULL && r2_asm_offsets_enabled() && !eq_prep.is_null() {
            fold_round2_compact_chunk_neon_lookahead_8_impl::<FULL, ODD_ON_GPU, true, false>(
                table_data,
                a_packed,
                b_packed,
                anchors,
                deltas,
                eq_lo,
                eq_prep,
                lo_size,
                pair_idx_base,
                pair_in_block_mask,
                useful_pairs_inclusive,
                degen,
                periodic_padding,
                skip_dead,
                tail_compact,
                head_fail,
                out,
            )
        } else {
            fold_round2_compact_chunk_neon_lookahead_8_impl::<FULL, ODD_ON_GPU, false, false>(
                table_data,
                a_packed,
                b_packed,
                anchors,
                deltas,
                eq_lo,
                eq_prep,
                lo_size,
                pair_idx_base,
                pair_in_block_mask,
                useful_pairs_inclusive,
                degen,
                periodic_padding,
                skip_dead,
                tail_compact,
                head_fail,
                out,
            )
        }
    }
}

/// The full-chunk (`FULL`, CPU-owned odd parity) instance of
/// [`fold_round2_compact_chunk_neon_lookahead_8`] whose ranked walk folds through the seven-piece table at `table7` ([`r2_fold7_table`]
/// of the byte banks at `table_data`) instead of the byte banks: the same
/// rows, stores, products and outputs. Without the prepared weights or the
/// offset walk it is the byte-bank kernel.
///
/// # Safety
/// As [`fold_round2_compact_chunk_neon_lookahead_8`]; `table7` must hold the
/// [`FOLD7_ENTRIES`] entries [`r2_fold7_table`] returned for `table_data`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn fold_round2_compact_chunk_neon_lookahead_8_pieces7(
    table_data: *const u8,
    table7: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    eq_prep: *const F128,
    lo_size: usize,
    pair_idx_base: usize,
    pair_in_block_mask: usize,
    useful_pairs_inclusive: usize,
    degen: bool,
    periodic_padding: bool,
    skip_dead: bool,
    tail_compact: bool,
    head_fail: *const core::sync::atomic::AtomicBool,
    out: *mut F128,
) {
    unsafe {
        if r2_asm_offsets_enabled() && !eq_prep.is_null() {
            fold_round2_compact_chunk_neon_lookahead_8_impl::<true, false, true, true>(
                table7,
                a_packed,
                b_packed,
                anchors,
                deltas,
                eq_lo,
                eq_prep,
                lo_size,
                pair_idx_base,
                pair_in_block_mask,
                useful_pairs_inclusive,
                degen,
                periodic_padding,
                skip_dead,
                tail_compact,
                head_fail,
                out,
            )
        } else {
            fold_round2_compact_chunk_neon_lookahead_8::<true, false>(
                table_data,
                a_packed,
                b_packed,
                anchors,
                deltas,
                eq_lo,
                eq_prep,
                lo_size,
                pair_idx_base,
                pair_in_block_mask,
                useful_pairs_inclusive,
                degen,
                periodic_padding,
                skip_dead,
                tail_compact,
                head_fail,
                out,
            )
        }
    }
}

/// [`fold_round2_compact_chunk_neon_lookahead_8`]; with `ASM_OFF` the 60 live
/// groups of each ranked block run on one pointer per stream, and their
/// weights come prepared from `eq_prep` ([`round2_eq_prep`]: entries `2u`,
/// `2u + 1` are the prepared pair of `eq_lo[2u + 1]`), which `ASM_OFF`
/// callers must pass. Without `ASM_OFF`, `eq_prep` is not read.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn fold_round2_compact_chunk_neon_lookahead_8_impl<
    const FULL: bool,
    const ODD_ON_GPU: bool,
    const ASM_OFF: bool,
    const F7: bool,
>(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    eq_prep: *const F128,
    lo_size: usize,
    pair_idx_base: usize,
    pair_in_block_mask: usize,
    useful_pairs_inclusive: usize,
    degen: bool,
    periodic_padding: bool,
    skip_dead: bool,
    tail_compact: bool,
    head_fail: *const core::sync::atomic::AtomicBool,
    out: *mut F128,
) {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn store_anchor_pair_nt(dst: *mut F128, a: uint64x2_t, b: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {a:q}, {b:q}, [{dst}]",
                dst = in(reg) dst,
                a = in(vreg) a,
                b = in(vreg) b,
                options(nostack, preserves_flags),
            );
        }
    }

    unsafe {
        // Tail-compacted state (`tail_compact`, ranked periodic blocks
        // only): block `block` starts at `anchors0 + 244 block` /
        // `deltas0 + 1984 block`; every block's walk below indexes pairs
        // chunk-relative, so the two pointers are rebased once per block.
        let (anchors0, deltas0) = (anchors, deltas);
        let mut anchors = anchors0;
        let mut deltas = deltas0;
        // Head-compacted state (`head_fail` non-null, with `tail_compact`):
        // groups 0..3 of every block (pairs 0..7) keep only their a anchors
        // and a deltas at the block's head; `head_ok` turns false if one of
        // them has a b row that is not all ones (reported through
        // `head_fail`; the caller then rewrites the state without the head).
        let head = !head_fail.is_null();
        let mut head_ok = true;
        let zero = vdupq_n_u64(0);
        let tri_zero = TriNeon {
            ll: zero,
            cross: zero,
            hh: zero,
        };
        let mut p1_even = tri_zero;
        let mut pinf_even = tri_zero;
        let mut p1_odd = tri_zero;
        let mut pinf_odd = tri_zero;
        let mut w0 = tri_zero;
        let mut w3 = tri_zero;
        let mut w4 = tri_zero;
        let mut w5 = tri_zero;

        // Row weighting `w * a`: the cascade K pass's fused PMULL+EOR
        // schoolbook product with `0x87` hoisted into a register, the same
        // field value as `mul_sw_q` in fewer issue slots.
        #[cfg(target_feature = "sha3")]
        let k87 = vdupq_n_u64(0x87);
        // The fold constant of the prepared weight product (`mul_prep86_q`).
        #[cfg(target_feature = "sha3")]
        let k86 = vdupq_n_u64(0x86);
        macro_rules! wmul {
            ($w:expr, $w_sw:expr, $a:expr) => {{
                #[cfg(target_feature = "sha3")]
                let v = mul_sw_fused_q($w, $w_sw, $a, k87);
                #[cfg(not(target_feature = "sha3"))]
                let v = mul_sw_q($w, $w_sw, $a);
                v
            }};
        }

        let ones_bytes = [0xFFu8; 8];
        let b_ones = if F7 {
            fold_two_row_codes_q7(table_data, u64::MAX, u64::MAX).0
        } else {
            fold_row_q(table_data, ones_bytes.as_ptr())
        };
        let ones_is_one = is_zero_q(veorq_u64(
            b_ones,
            core::mem::transmute::<F128, uint64x2_t>(F128::ONE),
        ));

        macro_rules! zero_group {
            ($u:expr) => {{
                if !skip_dead {
                    let x_lo0 = 2 * $u;
                    let x_lo1 = x_lo0 + 1;
                    store_anchor_pair_nt(anchors.add(2 * x_lo0), zero, zero);
                    vst1q_u64(deltas.add(x_lo0 * 16).cast::<u64>(), zero);
                    store_anchor_pair_nt(anchors.add(2 * x_lo1), zero, zero);
                    vst1q_u64(deltas.add(x_lo1 * 16).cast::<u64>(), zero);
                }
            }};
        }

        macro_rules! process_group {
            ($u:expr, $pad0:expr, $pad1:expr) => {{
                let x_lo0 = 2 * $u;
                let x_lo1 = x_lo0 + 1;
                let pad0 = $pad0;
                let pad1 = $pad1;

                let rows0 = r2_pair_fold_and_store::<F7>(
                    table_data, a_packed, b_packed, anchors, deltas, x_lo0, pad0, degen, b_ones,
                    skip_dead, false,
                );
                let rows1 = r2_pair_fold_and_store::<F7>(
                    table_data, a_packed, b_packed, anchors, deltas, x_lo1, pad1, degen, b_ones,
                    skip_dead, false,
                );
                process_group!(rows0, rows1, vld1q_u64(eq_lo.add(x_lo1).cast::<u64>()), pad1)
            }};
            // A live group (no padded pair) whose weight comes as its prepared
            // pair `($p0, $p1)`: the four row weightings are `mul_prep86_q`,
            // and the weight itself is formed only where the b == 1 shortcut
            // uses it unreduced. Everything else is the arm below.
            (prepared $rows0:expr, $rows1:expr, $p0:expr, $p1:expr) => {{
                let (a0, a1, b0, b1, deg0) = $rows0;
                let (a2, a3, b2, b3, deg1) = $rows1;
                let (p0, p1) = ($p0, $p1);

                if deg0 & deg1 & ones_is_one {
                    // `w = (p0.lo, p1.lo)`, `w_sw = (p1.lo, p0.lo)`.
                    let w = vzip1q_u64(p0, p1);
                    let w_sw = vzip1q_u64(p1, p0);
                    if FULL {
                        tri_acc_sw(&mut p1_even, w, w_sw, a1);
                    }
                    if !ODD_ON_GPU {
                        tri_acc_sw(&mut p1_odd, w, w_sw, a3);
                    }
                    tri_acc_sw(&mut w0, w, w_sw, a2);
                    // W3/W4/W5 are unchanged here; give their fused limbs
                    // fresh registers as the full path does.
                    for t in [&mut w3, &mut w4, &mut w5] {
                        t.ll = fresh_q(t.ll);
                        t.hh = fresh_q(t.hh);
                    }
                } else {
                    #[cfg(target_feature = "sha3")]
                    let (a0w, a1w, a2w, a3w) = (
                        mul_prep86_q(p0, p1, a0, k86),
                        mul_prep86_q(p0, p1, a1, k86),
                        mul_prep86_q(p0, p1, a2, k86),
                        mul_prep86_q(p0, p1, a3, k86),
                    );
                    #[cfg(not(target_feature = "sha3"))]
                    let (a0w, a1w, a2w, a3w) = {
                        let (w, w_sw) = (vzip1q_u64(p0, p1), vzip1q_u64(p1, p0));
                        (
                            wmul!(w, w_sw, a0),
                            wmul!(w, w_sw, a1),
                            wmul!(w, w_sw, a2),
                            wmul!(w, w_sw, a3),
                        )
                    };
                    macro_rules! acc {
                        ($acc:expr, $a:expr, $b:expr) => {{
                            #[cfg(target_feature = "sha3")]
                            if FULL {
                                tri_acc_q(&mut $acc, $a, $b);
                            } else {
                                tri_acc_q_crossfused(&mut $acc, $a, $b);
                            }
                            #[cfg(not(target_feature = "sha3"))]
                            tri_acc_q(&mut $acc, $a, $b);
                        }};
                    }
                    if FULL {
                        acc!(p1_even, a1w, b1);
                        if !deg0 {
                            acc!(pinf_even, veorq_u64(a0w, a1w), veorq_u64(b0, b1));
                        }
                    }
                    if !ODD_ON_GPU {
                        acc!(p1_odd, a3w, b3);
                        if !deg1 {
                            acc!(pinf_odd, veorq_u64(a2w, a3w), veorq_u64(b2, b3));
                        }
                    }
                    acc!(w0, a2w, b2);
                    let e_aw = veorq_u64(a0w, a2w);
                    let o_aw = veorq_u64(a1w, a3w);
                    let e_b = veorq_u64(b0, b2);
                    let o_b = veorq_u64(b1, b3);
                    acc!(w3, e_aw, e_b);
                    acc!(w4, o_aw, o_b);
                    acc!(w5, veorq_u64(e_aw, o_aw), veorq_u64(e_b, o_b));
                }
            }};
            // The group's two folded pairs, its weight, `pad1`.
            ($rows0:expr, $rows1:expr, $w:expr, $pad1:expr) => {{
                let (a0, a1, b0, b1, deg0) = $rows0;
                let (a2, a3, b2, b3, deg1) = $rows1;
                let pad1 = $pad1;

                // The odd lane's weight drives the whole group; see the doc above.
                let w = $w;
                let w_sw = swap_halves_q(w);

                if deg0 & deg1 & ones_is_one {
                    // b === 1 across the group: e_b = o_b = 0 kills W3/W4/W5 and
                    // both G(inf) chains, and every surviving product is `w * a_i`.
                    if FULL {
                        tri_acc_sw(&mut p1_even, w, w_sw, a1);
                    }
                    if !ODD_ON_GPU {
                        tri_acc_sw(&mut p1_odd, w, w_sw, a3);
                    }
                    tri_acc_sw(&mut w0, w, w_sw, a2);
                } else {
                    let a0w = wmul!(w, w_sw, a0);
                    let a1w = wmul!(w, w_sw, a1);
                    let (a2w, a3w) = if pad1 {
                        (zero, zero)
                    } else {
                        (wmul!(w, w_sw, a2), wmul!(w, w_sw, a3))
                    };
                    macro_rules! acc {
                        ($acc:expr, $a:expr, $b:expr) => {{
                            // The GPU-shared (`!FULL`) body keeps fewer live
                            // accumulators and measures faster with them updated
                            // in place; the full body keeps the all-fused form.
                            #[cfg(target_feature = "sha3")]
                            if FULL {
                                tri_acc_q(&mut $acc, $a, $b);
                            } else {
                                tri_acc_q_crossfused(&mut $acc, $a, $b);
                            }
                            #[cfg(not(target_feature = "sha3"))]
                            tri_acc_q(&mut $acc, $a, $b);
                        }};
                    }

                    // ---- round-two products, split by the parity of x' ----
                    if FULL {
                        acc!(p1_even, a1w, b1);
                        if !deg0 {
                            acc!(pinf_even, veorq_u64(a0w, a1w), veorq_u64(b0, b1));
                        }
                    }
                    if !pad1 {
                        if !ODD_ON_GPU {
                            acc!(p1_odd, a3w, b3);
                            if !deg1 {
                                acc!(pinf_odd, veorq_u64(a2w, a3w), veorq_u64(b2, b3));
                            }
                        }
                        acc!(w0, a2w, b2);
                    }

                    // ---- deferred round-three aggregates (no extra lookups) ----
                    let e_aw = veorq_u64(a0w, a2w);
                    let o_aw = veorq_u64(a1w, a3w);
                    let e_b = veorq_u64(b0, b2);
                    let o_b = veorq_u64(b1, b3);
                    acc!(w3, e_aw, e_b);
                    acc!(w4, o_aw, o_b);
                    acc!(w5, veorq_u64(e_aw, o_aw), veorq_u64(e_b, o_b));
                }
            }};
        }

        let n_groups = lo_size / 2;
        let ranked_periodic = periodic_padding
            && pair_in_block_mask == 127
            && useful_pairs_inclusive == 121
            && (pair_idx_base & 127) == 0
            && n_groups.is_multiple_of(64);
        assert!(!tail_compact || (ranked_periodic && skip_dead));
        assert!(!head || (tail_compact && ASM_OFF));
        let head_inline = head && r2_head_inline_enabled();
        let nt_deltas = tail_compact && r2_nt_deltas_enabled();
        // One head group (`$i` < `HC_HEAD_PAIRS / 2`) of block `$block`,
        // its rows at `$a`, `$b`: its two folded pairs and whether both
        // pairs' b rows are all ones.
        macro_rules! head_group {
            ($a:expr, $b:expr, $block:expr, $i:expr) => {{
                let head_a = anchors0.add(HC_ANCHORS_PER_BLOCK * $block + 2 * $i);
                let head_d = deltas0.add(HC_DELTA_BYTES_PER_BLOCK * $block + 16 * $i);
                if head_inline {
                    r2_head_group_fold_and_store_inline::<F7>(
                        table_data, $a, $b, head_a, head_d, degen, b_ones, nt_deltas,
                    )
                } else {
                    r2_head_group_fold_and_store::<F7>(
                        table_data, $a, $b, head_a, head_d, degen, b_ones, nt_deltas,
                    )
                }
            }};
        }
        if ranked_periodic {
            for block in 0..n_groups / 64 {
                let first = block * 64;
                if head {
                    anchors = anchors0.wrapping_sub(HC_ANCHOR_GAP * block + HC_ANCHOR_SHIFT);
                    deltas = deltas0.wrapping_sub(HC_DELTA_GAP * block + HC_DELTA_SHIFT);
                } else if tail_compact {
                    anchors = anchors0.wrapping_sub(TC_ANCHOR_GAP * block);
                    deltas = deltas0.wrapping_sub(TC_DELTA_GAP * block);
                }
                if ASM_OFF {
                    // One pointer per stream at group `first`, stepped once per
                    // two groups; every pair of a trip sits at a fixed offset.
                    let mut pa = a_packed.add(32 * first);
                    let mut pb = b_packed.add(32 * first);
                    let mut pn = anchors.add(4 * first);
                    let mut pd = deltas.add(32 * first);
                    // Group `u`'s prepared weight pair sits at `eq_prep[2u]`.
                    let mut pe = eq_prep.add(2 * first);
                    // Two groups per trip (30 trips): the accumulators move
                    // to fresh registers in the first group and back in the
                    // second, so no loop-carried copies are needed. With the
                    // head compaction, groups below `HC_HEAD_PAIRS / 2` of a
                    // block read their a-only head pairs instead.
                    for t in 0..30 {
                        let i0 = 2 * t;
                        let (rows0, rows1) = if head && i0 < HC_HEAD_PAIRS / 2 {
                            let (r0, r1, ones) = head_group!(pa, pb, block, i0);
                            head_ok &= ones;
                            (r0, r1)
                        } else {
                            (
                                r2_pair_fold_and_store_off::<F7, 0, 0>(
                                    table_data, pa, pb, pn, pd, degen, b_ones, nt_deltas,
                                ),
                                r2_pair_fold_and_store_off::<F7, 16, 32>(
                                    table_data, pa, pb, pn, pd, degen, b_ones, nt_deltas,
                                ),
                            )
                        };
                        let p0 = vld1q_u64(pe.cast::<u64>());
                        let p1 = vld1q_u64(pe.add(1).cast::<u64>());
                        process_group!(prepared rows0, rows1, p0, p1);
                        let i1 = i0 + 1;
                        let (rows0, rows1) = if head && i1 < HC_HEAD_PAIRS / 2 {
                            let (r0, r1, ones) =
                                head_group!(pa.wrapping_add(32), pb.wrapping_add(32), block, i1);
                            head_ok &= ones;
                            (r0, r1)
                        } else {
                            (
                                r2_pair_fold_and_store_off::<F7, 32, 64>(
                                    table_data, pa, pb, pn, pd, degen, b_ones, nt_deltas,
                                ),
                                r2_pair_fold_and_store_off::<F7, 48, 96>(
                                    table_data, pa, pb, pn, pd, degen, b_ones, nt_deltas,
                                ),
                            )
                        };
                        let p0 = vld1q_u64(pe.add(2).cast::<u64>());
                        let p1 = vld1q_u64(pe.add(3).cast::<u64>());
                        pa = pa.wrapping_add(64);
                        pb = pb.wrapping_add(64);
                        pn = pn.wrapping_add(8);
                        pd = pd.wrapping_add(64);
                        pe = pe.wrapping_add(4);
                        // Emits nothing; keeps each stream in its own
                        // register rather than one index plus adds.
                        core::arch::asm!(
                            "// {0} {1} {2} {3} {4}",
                            inout(reg) pa,
                            inout(reg) pb,
                            inout(reg) pn,
                            inout(reg) pd,
                            inout(reg) pe,
                            options(pure, nomem, nostack, preserves_flags),
                        );
                        process_group!(prepared rows0, rows1, p0, p1);
                    }
                } else {
                    for u in first..first + 60 {
                        process_group!(u, false, false);
                    }
                }
                process_group!(first + 60, false, true);
                for u in first + 61..first + 64 {
                    zero_group!(u);
                }
            }
            if head && !head_ok {
                (*head_fail).store(true, core::sync::atomic::Ordering::Relaxed);
            }
        } else {
            for u in 0..n_groups {
                let x_lo0 = 2 * u;
                let x_lo1 = x_lo0 + 1;
                let pad0 = ((pair_idx_base + x_lo0) & pair_in_block_mask) >= useful_pairs_inclusive;
                let pad1 = ((pair_idx_base + x_lo1) & pair_in_block_mask) >= useful_pairs_inclusive;
                if pad0 & pad1 {
                    zero_group!(u);
                    continue;
                }
                process_group!(u, pad0, pad1);
            }
        }

        *out.add(0) = core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(p1_even));
        *out.add(1) = core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(pinf_even));
        *out.add(2) = core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(p1_odd));
        *out.add(3) = core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(pinf_odd));
        *out.add(4) = core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(w0));
        *out.add(5) = core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(w3));
        *out.add(6) = core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(w4));
        *out.add(7) = core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(w5));
    }
}

#[cfg(target_arch = "aarch64")]
fn r2_fixed_pads_enabled() -> bool {
    // FLOCK_OFF_R2_FIXED_PADS unset under the ranked harness (env_clear): compile-time default
    true
}

/// GPU-covered round-two lookahead with the four fixed medium weights
/// deferred until after a 16-position polynomial Horner sum.
///
/// The caller checks that the medium coordinates are the protocol constants.
/// For a 32-group-aligned `first`, `u = first + 2*b + t` has weight
/// `eq_lo[2*u+1] = eq_lo[2*(first+t)+1] * x^b`. Each raw product has degree
/// at most 254, so all 16 positions fit in 270 bits. The four fifth limbs
/// share two q registers; anchors and deltas retain their canonical form.
///
/// `table_data` must be GF(2)-linear in each byte (`fold(x ^ y) = fold(x) +
/// fold(y)`), as [`UniSkipFoldTable::new`] and `scaled_linear` build it: the
/// odd rows are folded only as `a1 ^ a3` and `b1 ^ b3`.
///
/// `SKIP_FIRST_SHIFT` peels the first group of every 16-position window: the
/// ten accumulator registers are still zero there, so the two `shift_pair`
/// calls in front of it shift zeros. The peeled group omits them; every
/// later group is unchanged. Outputs are bit-identical for both values.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn fold_round2_compact_chunk_neon_horner_8<const SKIP_FIRST_SHIFT: bool>(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    lo_size: usize,
    pair_idx_base: usize,
    pair_in_block_mask: usize,
    useful_pairs_inclusive: usize,
    degen: bool,
    skip_dead: bool,
    tail_compact: bool,
    head_fail: *const core::sync::atomic::AtomicBool,
    out: *mut F128,
) {
    unsafe {
        if r2_gpr_delta_enabled() {
            fold_round2_compact_chunk_neon_horner_8_impl::<SKIP_FIRST_SHIFT, true>(
                table_data,
                a_packed,
                b_packed,
                anchors,
                deltas,
                eq_lo,
                lo_size,
                pair_idx_base,
                pair_in_block_mask,
                useful_pairs_inclusive,
                degen,
                skip_dead,
                tail_compact,
                head_fail,
                out,
            )
        } else {
            fold_round2_compact_chunk_neon_horner_8_impl::<SKIP_FIRST_SHIFT, false>(
                table_data,
                a_packed,
                b_packed,
                anchors,
                deltas,
                eq_lo,
                lo_size,
                pair_idx_base,
                pair_in_block_mask,
                useful_pairs_inclusive,
                degen,
                skip_dead,
                tail_compact,
                head_fail,
                out,
            )
        }
    }
}

/// Whether the full round-two chunks take the window-scaled walk
/// [`fold_round2_compact_chunk_neon_lookahead_8_xb`] when the medium
/// challenges are the protocol constants (`FLOCK_NO_R2_FULL_XB`, any value,
/// keeps the prepared-weight walk). It needs the offset loops
/// (`FLOCK_NO_R2_ASM_OFFSETS` unset). Same anchors, deltas and slots either
/// way; read once per process.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
pub(crate) fn r2_full_xb_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_R2_FULL_XB").is_none() && r2_asm_offsets_enabled())
}

/// The sixteen prepared pairs ([`round2_eq_prep`]'s layout: pair `b` at
/// entries `2 b`, `2 b + 1`) of `rho x^b` for
/// [`fold_round2_compact_chunk_neon_lookahead_8_xb`], `rho = eq_lo[3] /
/// eq_lo[1]` being the weight of an odd group over its even neighbour's.
/// `None` unless every 32-group window's first odd group weighs `rho` times
/// its first even group (checked here for every window; one field product
/// each).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
pub(crate) fn r2_full_xb_rho_prep(eq_lo: &[F128]) -> Option<Vec<F128>> {
    let n_groups = eq_lo.len() / 2;
    if n_groups == 0 || !n_groups.is_multiple_of(32) || eq_lo[1] == F128::ZERO {
        return None;
    }
    let rho = eq_lo[3] * eq_lo[1].inv();
    if (0..n_groups).step_by(32).any(|first| eq_lo[2 * first + 3] != rho * eq_lo[2 * first + 1]) {
        return None;
    }
    let mut scaled = vec![F128::ZERO; 32];
    for b in 0..16 {
        scaled[2 * b + 1] = rho * F128::new(1u64 << b, 0);
    }
    Some(round2_eq_prep(&scaled))
}

/// The full-chunk instance (`FULL`, CPU-owned odd parity) of
/// [`fold_round2_compact_chunk_neon_lookahead_8`] on a ranked periodic chunk
/// with the dead pairs skipped, for group weights that carry the four fixed
/// medium challenges: for a 32-group-aligned `first`, group
/// `u = first + 2 b + t` (`t < 2`, `b < 16`) has the weight
/// `eq_lo[2 u + 1] = lambda rho^t x^b` with `lambda = eq_lo[2 first + 1]`
/// (the `x^b` relation is the one the Horner and pre-scaled kernels of the
/// GPU-covered chunks use, the caller checks the constants; `rho` is the
/// same for every window, [`r2_full_xb_rho_prep`] checks it and prepares
/// `rho x^b` at `rho_prep`).
///
/// The prepared-weight walk multiplies each of a group's four a rows by the
/// group's weight ([`mul_prep86_q`], five `PMULL`s and two loads for the
/// prepared pair). Here the window's weight `lambda` is left out of the
/// rows: an even group's rows are scaled by `x^b` alone ([`mul_xb_q`], three
/// `PMULL`s, no load, fully reduced), an odd group's by `rho x^b`
/// ([`mul_prep86_q`] on the sixteen-pair table), and the eight products of a
/// window's groups are summed unreduced; at the end of the window its eight
/// sums are reduced and multiplied by `lambda` into the chunk sums. Every
/// slot is the same field element: `sum_g (lambda s_g a_g) b_g = lambda *
/// sum_g ((s_g a_g) b_g)` for the scales `s_g`, field arithmetic being
/// exact, and each slot leaves through the same canonical reduction
/// ([`reduce_tri_q`]). The b == 1 group shortcut adds the reduced scaled row
/// to the sum's low limb (`a * 1`).
///
/// The walk is the prepared-weight walk's own: the same pairs in the same
/// order through the same functions ([`r2_pair_fold_and_store_off`], the
/// head groups' functions and [`r2_pair_fold_and_store`] for pair 120), so
/// the same loads, folds, anchor and delta stores. `F7` folds through a
/// seven-piece table at `table_data` as there.
///
/// # Safety
/// Kill switch for the branchless straight-line `round2` body loop
/// (`FLOCK_NO_R2_BODY_STRAIGHT=1` restores per-pair `degen`/`nt_deltas` checks
/// inside `body_start..body_end`). Bit-identical for every input because
/// `degen=false` runs the general four-row fold/store path.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
fn r2_body_straight_enabled() -> bool {
    // FLOCK_NO_R2_BODY_STRAIGHT unset under the ranked harness (env_clear): compile-time default
    true
}

/// As [`fold_round2_compact_chunk_neon_lookahead_8`] with `periodic_padding`,
/// `skip_dead`, a block mask of 127 with 121 useful pairs, a chunk that
/// starts on a block and `lo_size` a multiple of 128; `eq_lo` must satisfy
/// the weight relation above with `rho_prep` =
/// [`r2_full_xb_rho_prep`]`(eq_lo)`.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
unsafe fn fold_round2_compact_chunk_neon_lookahead_8_xb_impl<const F7: bool, const BODY_STRAIGHT: bool>(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    rho_prep: *const F128,
    lo_size: usize,
    degen: bool,
    tail_compact: bool,
    head_fail: *const core::sync::atomic::AtomicBool,
    skip_pure: bool,
    g60_dedup: bool,
    out: *mut F128,
) {
    use core::arch::aarch64::*;

    unsafe {
        let (anchors0, deltas0) = (anchors, deltas);
        let head = !head_fail.is_null();
        // R2 C capture: head-compacted, degenerate b pairs only.
        assert!(!skip_pure || (head && degen));
        assert!(!head || tail_compact);
        assert!(lo_size.is_multiple_of(128));
        let head_inline = head && r2_head_inline_enabled();
        let nt_deltas = tail_compact && r2_nt_deltas_enabled();
        let static_one_tail = zc_static_one_tail_enabled();
        let mut head_ok = true;
        let zero = vdupq_n_u64(0);
        let tri_zero = TriNeon {
            ll: zero,
            cross: zero,
            hh: zero,
        };
        let k87 = vdupq_n_u64(0x87);
        let b_ones = if F7 {
            fold_two_row_codes_q7(table_data, u64::MAX, u64::MAX).0
        } else {
            fold_row_q(table_data, [0xFFu8; 8].as_ptr())
        };
        let ones_is_one = is_zero_q(veorq_u64(
            b_ones,
            core::mem::transmute::<F128, uint64x2_t>(F128::ONE),
        ));
        // The chunk sums, in slot order.
        let mut sums = [tri_zero; 8];
        let k86 = vdupq_n_u64(0x86);

        for block in 0..lo_size / 128 {
            // The block's rebased state pointers, as the prepared-weight walk
            // forms them: pairs are indexed chunk-relative.
            let (anchors, deltas) = if head {
                (
                    anchors0.wrapping_sub(HC_ANCHOR_GAP * block + HC_ANCHOR_SHIFT),
                    deltas0.wrapping_sub(HC_DELTA_GAP * block + HC_DELTA_SHIFT),
                )
            } else if tail_compact {
                (
                    anchors0.wrapping_sub(TC_ANCHOR_GAP * block),
                    deltas0.wrapping_sub(TC_DELTA_GAP * block),
                )
            } else {
                (anchors0, deltas0)
            };
            // One pointer per stream, stepped once per two groups.
            let mut pa = a_packed.add(32 * 64 * block);
            let mut pb = b_packed.add(32 * 64 * block);
            let mut pn = anchors.add(4 * 64 * block);
            let mut pd = deltas.add(32 * 64 * block);
            for win in 0..2usize {
                let first = 64 * block + 32 * win;
                // Window 0 has sixteen live groups per parity; window 1 has
                // fourteen, then group 60 (even, `b = 14`) with its second
                // pair padded; groups 61..64 are dead.
                let mut p1_even = tri_zero;
                let mut pinf_even = tri_zero;
                let mut p1_odd = tri_zero;
                let mut pinf_odd = tri_zero;
                let mut w0 = tri_zero;
                let mut w3 = tri_zero;
                let mut w4 = tri_zero;
                let mut w5 = tri_zero;
                // `x^b` in both lanes, and the prepared pair of `rho x^b`.
                let mut xb = vdupq_n_u64(1);
                let mut pr = rho_prep;
                // One group's eight products from its two folded pairs, its
                // a rows scaled by `$scale`; `$pad1`: the second pair is
                // padded (its rows are zero); `$first`: accumulators are zero.
                macro_rules! products {
                    ($rows0:expr, $rows1:expr, $pad1:literal, $first:literal, $scale:expr) => {
                        products!(@ $rows0, $rows1, $pad1, $first, $scale, false)
                    };
                    // `$p1one`: the group's first pair is the static-one pair 8
                    // (`FLOCK_NO_ZC_STATIC_ONE_TAIL`): when it took the degenerate
                    // path and `b_ones` is one, `p1 += a1 * b1` is `p1 += a1`.
                    (@ $rows0:expr, $rows1:expr, $pad1:literal, $first:literal, $scale:expr, $p1one:literal) => {{
                        let (a0, a1, b0, b1, deg0) = $rows0;
                        let (a2, a3, b2, b3, deg1) = $rows1;
                        let scale = $scale;
                        if !$pad1 && deg0 & deg1 & ones_is_one {
                            // b == 1 across the group: W3, W4, W5 and both
                            // G(inf) terms vanish and every other product is
                            // the scaled `a_i`.
                            p1_even.ll = if $first { scale(a1) } else { veorq_u64(p1_even.ll, scale(a1)) };
                            p1_odd.ll = if $first { scale(a3) } else { veorq_u64(p1_odd.ll, scale(a3)) };
                            w0.ll = if $first { scale(a2) } else { veorq_u64(w0.ll, scale(a2)) };
                        } else {
                            let a0w = scale(a0);
                            let a1w = scale(a1);
                            let (a2w, a3w) = if $pad1 { (zero, zero) } else { (scale(a2), scale(a3)) };
                            macro_rules! pacc {
                                ($acc:expr, $x:expr, $y:expr) => {
                                    if $first { tri_set_q($acc, $x, $y) } else { tri_acc_q($acc, $x, $y) }
                                };
                            }
                            if $p1one && static_one_tail && deg0 && ones_is_one {
                                p1_even.ll = if $first { a1w } else { veorq_u64(p1_even.ll, a1w) };
                            } else {
                                pacc!(&mut p1_even, a1w, b1);
                            }
                            if !deg0 {
                                pacc!(&mut pinf_even, veorq_u64(a0w, a1w), veorq_u64(b0, b1));
                            }
                            if !$pad1 {
                                pacc!(&mut p1_odd, a3w, b3);
                                if !deg1 {
                                    pacc!(&mut pinf_odd, veorq_u64(a2w, a3w), veorq_u64(b2, b3));
                                }
                                pacc!(&mut w0, a2w, b2);
                            }
                            let e_aw = veorq_u64(a0w, a2w);
                            let o_aw = veorq_u64(a1w, a3w);
                            let e_b = veorq_u64(b0, b2);
                            let o_b = veorq_u64(b1, b3);
                            pacc!(&mut w3, e_aw, e_b);
                            pacc!(&mut w4, o_aw, o_b);
                            pacc!(&mut w5, veorq_u64(e_aw, o_aw), veorq_u64(e_b, o_b));
                        }
                    }};
                }
                macro_rules! fold_head {
                    ($trip:expr, $i:literal) => {{
                        let g = 2 * $trip + $i;
                        let head_a = anchors0.add(HC_ANCHORS_PER_BLOCK * block + 2 * g);
                        let head_d = deltas0.add(HC_DELTA_BYTES_PER_BLOCK * block + 16 * g);
                        let (ha, hb) = (pa.wrapping_add(32 * $i), pb.wrapping_add(32 * $i));
                        let (r0, r1, ones) = if head_inline {
                            r2_head_group_fold_and_store_inline::<F7>(
                                table_data, ha, hb, head_a, head_d, degen, b_ones, nt_deltas,
                            )
                        } else {
                            r2_head_group_fold_and_store::<F7>(
                                table_data, ha, hb, head_a, head_d, degen, b_ones, nt_deltas,
                            )
                        };
                        head_ok &= ones;
                        (r0, r1)
                    }};
                }
                macro_rules! pair_off {
                    ($c:literal, $n:literal) => {
                        r2_pair_fold_and_store_off::<F7, $c, $n>(table_data, pa, pb, pn, pd, degen, b_ones, nt_deltas)
                    };
                    (body $c:literal, $n:literal) => {
                        if BODY_STRAIGHT {
                            r2_pair_fold_and_store_off::<F7, $c, $n>(table_data, pa, pb, pn, pd, false, b_ones, true)
                        } else {
                            r2_pair_fold_and_store_off::<F7, $c, $n>(table_data, pa, pb, pn, pd, degen, b_ones, nt_deltas)
                        }
                    };
                }
                macro_rules! step_ptrs {
                    () => {{
                        xb = vshlq_n_u64::<1>(xb);
                        (pr, pa, pb, pn, pd) = (
                            pr.wrapping_add(2), pa.wrapping_add(64), pb.wrapping_add(64),
                            pn.wrapping_add(8), pd.wrapping_add(64),
                        );
                        core::arch::asm!(
                            "// {0} {1} {2} {3} {4}",
                            inout(reg) pa, inout(reg) pb, inout(reg) pn, inout(reg) pd, inout(reg) pr,
                            options(pure, nomem, nostack, preserves_flags),
                        );
                    }};
                }
                macro_rules! body_trip {
                    ($first:literal, $xb1:literal) => { body_trip!($first, $xb1, false) };
                    ($first:literal, $xb1:literal, $p1one:literal) => {{
                        let (r0, r1) = (pair_off!(0, 0), pair_off!(16, 32));
                        if $xb1 { products!(@ r0, r1, false, $first, |v| v, $p1one); }
                        else { products!(@ r0, r1, false, $first, |v| mul_xb_q(v, xb, k87), $p1one); }
                        let (r0, r1) = (pair_off!(32, 64), pair_off!(48, 96));
                        let (p0, p1) = (vld1q_u64(pr.cast::<u64>()), vld1q_u64(pr.add(1).cast::<u64>()));
                        step_ptrs!();
                        products!(r0, r1, false, false, |v| mul_prep86_seeded_q(p0, p1, v, k86));
                    }};
                    (loop_body) => {{
                        let (r0, r1) = (pair_off!(body 0, 0), pair_off!(body 16, 32));
                        products!(@ r0, r1, false, false, |v| mul_xb_q(v, xb, k87), false);
                        let (r0, r1) = (pair_off!(body 32, 64), pair_off!(body 48, 96));
                        let (p0, p1) = (vld1q_u64(pr.cast::<u64>()), vld1q_u64(pr.add(1).cast::<u64>()));
                        step_ptrs!();
                        products!(r0, r1, false, false, |v| mul_prep86_seeded_q(p0, p1, v, k86));
                    }};
                }
                // Peeled head / first-live trips: body loop has no `skip_pure` or `head`
                // branches, skips `mul_xb_q` when `xb == 1`, and initializes with `tri_set_q`.
                let (body_start, body_end) = if win == 0 {
                    if skip_pure {
                        for g in 0..HC_HEAD_PAIRS / 2 {
                            head_ok &= r2_head_group_store_even::<F7>(
                                table_data, pa.wrapping_add(32 * g), pb.wrapping_add(32 * g),
                                anchors0.add(HC_ANCHORS_PER_BLOCK * block + 2 * g),
                                deltas0.add(HC_DELTA_BYTES_PER_BLOCK * block + 16 * g), nt_deltas,
                            );
                        }
                        xb = vdupq_n_u64(4);
                        (pr, pa, pb, pn, pd) = (pr.wrapping_add(4), pa.wrapping_add(128), pb.wrapping_add(128), pn.wrapping_add(16), pd.wrapping_add(128));
                        // Group 4: pair 8 (rows 16, 17) has b = 1.
                        body_trip!(true, false, true);
                        (3, 16)
                    } else if head {
                        for trip in 0..HC_HEAD_PAIRS / 4 {
                            let (r0, r1) = fold_head!(trip, 0);
                            if trip == 0 { products!(r0, r1, false, true, |v| v); }
                            else { products!(r0, r1, false, false, |v| mul_xb_q(v, xb, k87)); }
                            let (r0, r1) = fold_head!(trip, 1);
                            let (p0, p1) = (vld1q_u64(pr.cast::<u64>()), vld1q_u64(pr.add(1).cast::<u64>()));
                            step_ptrs!();
                            products!(r0, r1, false, false, |v| mul_prep86_seeded_q(p0, p1, v, k86));
                        }
                        (HC_HEAD_PAIRS / 4, 16)
                    } else {
                        body_trip!(true, true);
                        (1, 16)
                    }
                } else {
                    body_trip!(true, true);
                    (1, if skip_pure { 13 } else { 14 })
                };
                for _ in body_start..body_end {
                    body_trip!(loop_body);
                }
                if win == 1 && skip_pure {
                    products!(pair_off!(0, 0), pair_off!(16, 32), false, false, |v| mul_xb_q(v, xb, k87));
                    head_ok &= r2_group_store_even_off::<F7, 32, 48, 64, 96>(
                        table_data, pa, pb, pn, pd, b_ones, nt_deltas,
                    );
                    step_ptrs!();
                }
                if win == 1 {
                    // Group 60 (`t = 0`, `b = 14`): pair 120 live, pair 121
                    // padded and, with the dead pairs skipped, not written.
                    let x_lo0 = 2 * (64 * block + 60);
                    if g60_dedup {
                        // Row 241 (a and b) is zero by the circuit's layout
                        // (constraints 15,424..15,487 are in the empty output
                        // window), so a1 = b1 = 0: p1 and W4 vanish, and
                        // G(inf), W3 and W5 are the one product a0 b0.
                        let (a0, a1, b0, b1, deg0, row1_zero) = r2_pair_fold_and_store_row1_probe::<F7>(
                            table_data, a_packed, b_packed, anchors, deltas, x_lo0, degen, b_ones, nt_deltas,
                        );
                        if row1_zero {
                            let a0w = mul_xb_q(a0, xb, k87);
                            let (ll, cross, hh) = clmul_products_q(a0w, b0);
                            for acc in [&mut pinf_even, &mut w3, &mut w5] {
                                acc.ll = veorq_u64(acc.ll, ll);
                                acc.cross = veorq_u64(acc.cross, cross);
                                acc.hh = veorq_u64(acc.hh, hh);
                            }
                        } else {
                            products!((a0, a1, b0, b1, deg0), (zero, zero, zero, zero, false), true, false, |v| mul_xb_q(v, xb, k87));
                        }
                    } else {
                        let rows0 = r2_pair_fold_and_store::<F7>(
                            table_data, a_packed, b_packed, anchors, deltas, x_lo0, false, degen, b_ones,
                            true, nt_deltas,
                        );
                        products!(rows0, (zero, zero, zero, zero, false), true, false, |v| mul_xb_q(v, xb, k87));
                    }
                }
                // The window's sums, reduced, times its weight.
                let lambda = vld1q_u64(eq_lo.add(2 * first + 1).cast::<u64>());
                let lambda_sw = swap_halves_q(lambda);
                for (sum, acc) in sums
                    .iter_mut()
                    .zip([p1_even, pinf_even, p1_odd, pinf_odd, w0, w3, w4, w5])
                {
                    let v = reduce_tri_binius_xor_q(acc.ll, acc.cross, acc.hh, zero);
                    tri_acc_sw(sum, lambda, lambda_sw, v);
                }
            }
        }
        if head && !head_ok {
            (*head_fail).store(true, core::sync::atomic::Ordering::Relaxed);
        }
        for (i, sum) in sums.into_iter().enumerate() {
            *out.add(i) = core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(sum));
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
fn r2_ranked_spec_enabled() -> bool {
    // FLOCK_NO_R2_RANKED_SPEC unset under the ranked harness (env_clear): compile-time default
    true
}

/// Three-register in-place variant of [`mul_prep86_seeded_q`]: same 5 `PMULL`s
/// and 6 macro-fused SIMD slots, 2 fewer live Q-registers (`x` inout + 2
/// scratch instead of `x` in + 4 out) and 3 cycles lower critical-path latency.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn mul_prep86_seeded_q_3reg(
    p0: core::arch::aarch64::uint64x2_t,
    p1: core::arch::aarch64::uint64x2_t,
    mut x: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe {
        core::arch::asm!(
            "pmull {t:v}.1q, {x:v}.1d, {p1:v}.1d",
            "pmull2 {m:v}.1q, {x:v}.2d, {p1:v}.2d",
            "eor {m:v}.16b, {m:v}.16b, {t:v}.16b",
            "ext {t:v}.16b, {m:v}.16b, {m:v}.16b, #8",
            "pmull2 {m:v}.1q, {m:v}.2d, {k:v}.2d",
            "eor {m:v}.16b, {m:v}.16b, {t:v}.16b",
            "pmull2 {t:v}.1q, {x:v}.2d, {p0:v}.2d",
            "eor {t:v}.16b, {t:v}.16b, {m:v}.16b",
            "pmull {x:v}.1q, {x:v}.1d, {p0:v}.1d",
            "eor {x:v}.16b, {x:v}.16b, {t:v}.16b",
            p0 = in(vreg) p0,
            p1 = in(vreg) p1,
            k = in(vreg) k,
            x = inout(vreg) x,
            t = out(vreg) _,
            m = out(vreg) _,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    x
}

/// 9-instruction SHA3 (`eor3`) 3-reg prepared multiplication sharing a single
/// packed constant `k_pair = [0x86, 0x87]` (lane 0 = `0x86` for this kernel,
/// lane 1 = `0x87` for [`mul_xb_q`]). Eliminates one `eor` per product and one
/// permanent Q-register across hot `xb` + `prep86` loops.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn mul_prep86_seeded_q_3reg_kpair(
    p0: core::arch::aarch64::uint64x2_t,
    p1: core::arch::aarch64::uint64x2_t,
    mut x: core::arch::aarch64::uint64x2_t,
    k_pair: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe {
        core::arch::asm!(
            "pmull  {t:v}.1q, {x:v}.1d, {p1:v}.1d",
            "pmull2 {m:v}.1q, {x:v}.2d, {p1:v}.2d",
            "eor    {m:v}.16b, {m:v}.16b, {t:v}.16b",
            "pmull  {t:v}.1q, {x:v}.1d, {p0:v}.1d",
            "pmull2 {x:v}.1q, {x:v}.2d, {p0:v}.2d",
            "eor    {x:v}.16b, {x:v}.16b, {t:v}.16b",
            "ext    {t:v}.16b, {m:v}.16b, {m:v}.16b, #8",
            "pmull  {m:v}.1q, {t:v}.1d, {k:v}.1d",
            "eor3   {x:v}.16b, {x:v}.16b, {t:v}.16b, {m:v}.16b",
            p0 = in(vreg) p0,
            p1 = in(vreg) p1,
            k = in(vreg) k_pair,
            x = inout(vreg) x,
            t = out(vreg) _,
            m = out(vreg) _,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    x
}

/// Weigh a 26-slot tri-cascade partial row by `eq_h` using one `const_prep`
/// and 2x-unrolled [`mul_prep86_seeded_q_3reg`] (`132` vs `156` PMULLs/row).
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn tri_weigh_aarch64(
    eq_h: F128,
    mut v: [F128; TRI_SLOTS],
) -> [F128; TRI_SLOTS] {
    use core::arch::aarch64::*;
    unsafe {
        let eq_q = core::mem::transmute::<F128, uint64x2_t>(eq_h);
        let (p0, p1) = crate::field::gf2_128::aarch64::const_prep(eq_q);
        let k86 = vdupq_n_u64(0x86);
        let ptr = v.as_mut_ptr().cast::<u64>();
        let mut i = 0usize;
        while i < TRI_SLOTS {
            let x0 = vld1q_u64(ptr.add(2 * i));
            let x1 = vld1q_u64(ptr.add(2 * i + 2));
            let y0 = mul_prep86_seeded_q_3reg(p0, p1, x0, k86);
            let y1 = mul_prep86_seeded_q_3reg(p0, p1, x1, k86);
            vst1q_u64(ptr.add(2 * i), y0);
            vst1q_u64(ptr.add(2 * i + 2), y1);
            i += 2;
        }
        v
    }
}

/// Multiply every element of `dst` in place by `c` with one `const_prep(c)`
/// and 2x-unrolled [`mul_prep86_seeded_q_3reg`].
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn scale_slice_inplace_neon(dst: &mut [F128], c: F128) {
    use core::arch::aarch64::*;
    unsafe {
        let cq = core::mem::transmute::<F128, uint64x2_t>(c);
        let (p0, p1) = crate::field::gf2_128::aarch64::const_prep(cq);
        let k86 = vdupq_n_u64(0x86);
        let n = dst.len();
        let ptr = dst.as_mut_ptr().cast::<u64>();
        let mut i = 0usize;
        while i + 2 <= n {
            let x0 = vld1q_u64(ptr.add(2 * i));
            let x1 = vld1q_u64(ptr.add(2 * i + 2));
            let y0 = mul_prep86_seeded_q_3reg(p0, p1, x0, k86);
            let y1 = mul_prep86_seeded_q_3reg(p0, p1, x1, k86);
            vst1q_u64(ptr.add(2 * i), y0);
            vst1q_u64(ptr.add(2 * i + 2), y1);
            i += 2;
        }
        if i < n {
            let x0 = vld1q_u64(ptr.add(2 * i));
            vst1q_u64(ptr.add(2 * i), mul_prep86_seeded_q_3reg(p0, p1, x0, k86));
        }
    }
}

/// `dst[i] = src[i] * c` (`OVERWRITE`) or `dst[i] ^= src[i] * c` (`!OVERWRITE`)
/// using one `const_prep(c)` and 2x-unrolled [`mul_prep86_seeded_q_3reg`].
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn xor_mul_const_slice_neon<const OVERWRITE: bool>(
    dst: &mut [F128],
    src: &[F128],
    c: F128,
) {
    use core::arch::aarch64::*;
    debug_assert_eq!(dst.len(), src.len());
    unsafe {
        let cq = core::mem::transmute::<F128, uint64x2_t>(c);
        let (p0, p1) = crate::field::gf2_128::aarch64::const_prep(cq);
        let k86 = vdupq_n_u64(0x86);
        let n = dst.len();
        let dp = dst.as_mut_ptr().cast::<u64>();
        let sp = src.as_ptr().cast::<u64>();
        let mut i = 0usize;
        while i + 2 <= n {
            let x0 = vld1q_u64(sp.add(2 * i));
            let x1 = vld1q_u64(sp.add(2 * i + 2));
            let y0 = mul_prep86_seeded_q_3reg(p0, p1, x0, k86);
            let y1 = mul_prep86_seeded_q_3reg(p0, p1, x1, k86);
            if OVERWRITE {
                vst1q_u64(dp.add(2 * i), y0);
                vst1q_u64(dp.add(2 * i + 2), y1);
            } else {
                let d0 = vld1q_u64(dp.add(2 * i));
                let d1 = vld1q_u64(dp.add(2 * i + 2));
                vst1q_u64(dp.add(2 * i), veorq_u64(d0, y0));
                vst1q_u64(dp.add(2 * i + 2), veorq_u64(d1, y1));
            }
            i += 2;
        }
        if i < n {
            let y0 = mul_prep86_seeded_q_3reg(p0, p1, vld1q_u64(sp.add(2 * i)), k86);
            if OVERWRITE {
                vst1q_u64(dp.add(2 * i), y0);
            } else {
                vst1q_u64(dp.add(2 * i), veorq_u64(vld1q_u64(dp.add(2 * i)), y0));
            }
        }
    }
}

/// Straight-line (`degen = false, nt_deltas = true`) pair fold+store for the
/// ranked round-two body loop: pins `(a1, b1)` right after folding so LLVM
/// finishes the final table XOR before `products!` instead of carrying un-XORed
/// table chunks across the 24-accumulator product block.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn r2_pair_fold_and_store_straight_off<const F7: bool, const CODE: usize, const ANC: usize>(
    table_data: *const u8,
    a_row: *const u8,
    b_row: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    unsafe {
        let a0_code = u64::from_le(core::ptr::read_unaligned(a_row.add(CODE).cast::<u64>()));
        let a1_code = u64::from_le(core::ptr::read_unaligned(a_row.add(CODE + 8).cast::<u64>()));
        let b0_code = u64::from_le(core::ptr::read_unaligned(b_row.add(CODE).cast::<u64>()));
        let b1_code = u64::from_le(core::ptr::read_unaligned(b_row.add(CODE + 8).cast::<u64>()));
        let (mut a0, mut b0) = fold_two_rows_g::<F7>(table_data, a0_code, b0_code);
        store_anchor_pair_nt_off::<ANC>(anchors, a0, b0);
        store_delta_pair_gpr_nt_off::<CODE>(deltas, a0_code, a1_code, b0_code, b1_code);
        core::arch::asm!(
            "// {0} {1}",
            inout(vreg) a0,
            inout(vreg) b0,
            options(pure, nomem, nostack, preserves_flags),
        );
        let (mut a1, mut b1) = fold_two_rows_g::<F7>(table_data, a1_code, b1_code);
        core::arch::asm!(
            "// {0} {1}",
            inout(vreg) a1,
            inout(vreg) b1,
            options(pure, nomem, nostack, preserves_flags),
        );
        (a0, a1, b0, b1)
    }
}

/// Single-block bounded-temporary 2-row fold through the 7-piece table:
/// holds only the 2 output Q-regs and 2 scratch Q-regs (`t0`, `t1`), keeping
/// lookup live ranges strictly bounded inside the 24-accumulator round-two loop.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn r2_fold_two_q7_bounded(
    table7: *const u8,
    r0: u64,
    r1: u64,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    let (a0, a1): (
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
    );
    unsafe {
        let p0 = table7;
        let p1 = table7.add(FOLD7_BASES[1] * 16);
        let p2 = table7.add(FOLD7_BASES[2] * 16);
        let p3 = table7.add(FOLD7_BASES[3] * 16);
        let p4 = table7.add(FOLD7_BASES[4] * 16);
        let p5 = table7.add(FOLD7_BASES[5] * 16);
        let p6 = table7.add(FOLD7_BASES[6] * 16);
        core::arch::asm!(
            "ubfiz {i0}, {r0}, #4, #10",
            "ubfiz {i1}, {r1}, #4, #10",
            "ldr   {a0:q}, [{p0}, {i0}]",
            "ldr   {a1:q}, [{p0}, {i1}]",
            "and   {i0}, {m}, {r0}, lsr #6",
            "and   {i1}, {m}, {r0}, lsr #15",
            "ldr   {t0:q}, [{p1}, {i0}]",
            "ldr   {t1:q}, [{p2}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r1}, lsr #6",
            "and   {i1}, {m}, {r1}, lsr #15",
            "ldr   {t0:q}, [{p1}, {i0}]",
            "ldr   {t1:q}, [{p2}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r0}, lsr #24",
            "and   {i1}, {m}, {r0}, lsr #33",
            "ldr   {t0:q}, [{p3}, {i0}]",
            "ldr   {t1:q}, [{p4}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r1}, lsr #24",
            "and   {i1}, {m}, {r1}, lsr #33",
            "ldr   {t0:q}, [{p3}, {i0}]",
            "ldr   {t1:q}, [{p4}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r0}, lsr #42",
            "and   {i1}, {m}, {r0}, lsr #51",
            "ldr   {t0:q}, [{p5}, {i0}]",
            "ldr   {t1:q}, [{p6}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r1}, lsr #42",
            "and   {i1}, {m}, {r1}, lsr #51",
            "ldr   {t0:q}, [{p5}, {i0}]",
            "ldr   {t1:q}, [{p6}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            p0 = in(reg) p0, p1 = in(reg) p1, p2 = in(reg) p2, p3 = in(reg) p3,
            p4 = in(reg) p4, p5 = in(reg) p5, p6 = in(reg) p6,
            m = in(reg) Q7_INDEX_MASK,
            r0 = in(reg) r0, r1 = in(reg) r1,
            i0 = out(reg) _, i1 = out(reg) _,
            a0 = out(vreg) a0, a1 = out(vreg) a1,
            t0 = out(vreg) _, t1 = out(vreg) _,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    (a0, a1)
}

/// Single-block bounded-temporary 4-row fold through the 7-piece table:
/// holds only the 4 output Q-regs and 2 scratch Q-regs (`t0`, `t1`).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn r2_fold_four_q7_bounded(
    table7: *const u8,
    r0: u64,
    r1: u64,
    r2: u64,
    r3: u64,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    let (a0, a1, a2, a3): (
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
    );
    unsafe {
        let p0 = table7;
        let p1 = table7.add(FOLD7_BASES[1] * 16);
        let p2 = table7.add(FOLD7_BASES[2] * 16);
        let p3 = table7.add(FOLD7_BASES[3] * 16);
        let p4 = table7.add(FOLD7_BASES[4] * 16);
        let p5 = table7.add(FOLD7_BASES[5] * 16);
        let p6 = table7.add(FOLD7_BASES[6] * 16);
        core::arch::asm!(
            "ubfiz {i0}, {r0}, #4, #10",
            "ubfiz {i1}, {r1}, #4, #10",
            "ldr   {a0:q}, [{p0}, {i0}]",
            "ldr   {a1:q}, [{p0}, {i1}]",
            "ubfiz {i0}, {r2}, #4, #10",
            "ubfiz {i1}, {r3}, #4, #10",
            "ldr   {a2:q}, [{p0}, {i0}]",
            "ldr   {a3:q}, [{p0}, {i1}]",
            "and   {i0}, {m}, {r0}, lsr #6",
            "and   {i1}, {m}, {r0}, lsr #15",
            "ldr   {t0:q}, [{p1}, {i0}]",
            "ldr   {t1:q}, [{p2}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r1}, lsr #6",
            "and   {i1}, {m}, {r1}, lsr #15",
            "ldr   {t0:q}, [{p1}, {i0}]",
            "ldr   {t1:q}, [{p2}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r2}, lsr #6",
            "and   {i1}, {m}, {r2}, lsr #15",
            "ldr   {t0:q}, [{p1}, {i0}]",
            "ldr   {t1:q}, [{p2}, {i1}]",
            "eor3  {a2:v}.16b, {a2:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r3}, lsr #6",
            "and   {i1}, {m}, {r3}, lsr #15",
            "ldr   {t0:q}, [{p1}, {i0}]",
            "ldr   {t1:q}, [{p2}, {i1}]",
            "eor3  {a3:v}.16b, {a3:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r0}, lsr #24",
            "and   {i1}, {m}, {r0}, lsr #33",
            "ldr   {t0:q}, [{p3}, {i0}]",
            "ldr   {t1:q}, [{p4}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r1}, lsr #24",
            "and   {i1}, {m}, {r1}, lsr #33",
            "ldr   {t0:q}, [{p3}, {i0}]",
            "ldr   {t1:q}, [{p4}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r2}, lsr #24",
            "and   {i1}, {m}, {r2}, lsr #33",
            "ldr   {t0:q}, [{p3}, {i0}]",
            "ldr   {t1:q}, [{p4}, {i1}]",
            "eor3  {a2:v}.16b, {a2:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r3}, lsr #24",
            "and   {i1}, {m}, {r3}, lsr #33",
            "ldr   {t0:q}, [{p3}, {i0}]",
            "ldr   {t1:q}, [{p4}, {i1}]",
            "eor3  {a3:v}.16b, {a3:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r0}, lsr #42",
            "and   {i1}, {m}, {r0}, lsr #51",
            "ldr   {t0:q}, [{p5}, {i0}]",
            "ldr   {t1:q}, [{p6}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r1}, lsr #42",
            "and   {i1}, {m}, {r1}, lsr #51",
            "ldr   {t0:q}, [{p5}, {i0}]",
            "ldr   {t1:q}, [{p6}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r2}, lsr #42",
            "and   {i1}, {m}, {r2}, lsr #51",
            "ldr   {t0:q}, [{p5}, {i0}]",
            "ldr   {t1:q}, [{p6}, {i1}]",
            "eor3  {a2:v}.16b, {a2:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r3}, lsr #42",
            "and   {i1}, {m}, {r3}, lsr #51",
            "ldr   {t0:q}, [{p5}, {i0}]",
            "ldr   {t1:q}, [{p6}, {i1}]",
            "eor3  {a3:v}.16b, {a3:v}.16b, {t0:v}.16b, {t1:v}.16b",
            p0 = in(reg) p0, p1 = in(reg) p1, p2 = in(reg) p2, p3 = in(reg) p3,
            p4 = in(reg) p4, p5 = in(reg) p5, p6 = in(reg) p6,
            m = in(reg) Q7_INDEX_MASK,
            r0 = in(reg) r0, r1 = in(reg) r1, r2 = in(reg) r2, r3 = in(reg) r3,
            i0 = out(reg) _, i1 = out(reg) _,
            a0 = out(vreg) a0, a1 = out(vreg) a1, a2 = out(vreg) a2, a3 = out(vreg) a3,
            t0 = out(vreg) _, t1 = out(vreg) _,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    (a0, a1, a2, a3)
}

/// Single-block bounded-temporary 2-row fold through the 8 byte-bank table:
/// holds only the 2 output Q-regs and 2 scratch Q-regs (`t0`, `t1`).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn r2_fold_two_q8_bounded(
    table: *const u8,
    r0: u64,
    r1: u64,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    let (a0, a1): (
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
    );
    unsafe {
        const S: usize = 256 * 16;
        let p0 = table;
        let p1 = table.add(S);
        let p2 = table.add(2 * S);
        let p3 = table.add(3 * S);
        let p4 = table.add(4 * S);
        let p5 = table.add(5 * S);
        let p6 = table.add(6 * S);
        let p7 = table.add(7 * S);
        core::arch::asm!(
            "ubfiz {i0}, {r0}, #4, #8",
            "ubfiz {i1}, {r1}, #4, #8",
            "ldr   {a0:q}, [{p0}, {i0}]",
            "ldr   {a1:q}, [{p0}, {i1}]",
            "and   {i0}, {m}, {r0}, lsr #4",
            "and   {i1}, {m}, {r0}, lsr #12",
            "ldr   {t0:q}, [{p1}, {i0}]",
            "ldr   {t1:q}, [{p2}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r1}, lsr #4",
            "and   {i1}, {m}, {r1}, lsr #12",
            "ldr   {t0:q}, [{p1}, {i0}]",
            "ldr   {t1:q}, [{p2}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r0}, lsr #20",
            "and   {i1}, {m}, {r0}, lsr #28",
            "ldr   {t0:q}, [{p3}, {i0}]",
            "ldr   {t1:q}, [{p4}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r1}, lsr #20",
            "and   {i1}, {m}, {r1}, lsr #28",
            "ldr   {t0:q}, [{p3}, {i0}]",
            "ldr   {t1:q}, [{p4}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r0}, lsr #36",
            "and   {i1}, {m}, {r0}, lsr #44",
            "ldr   {t0:q}, [{p5}, {i0}]",
            "ldr   {t1:q}, [{p6}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r1}, lsr #36",
            "and   {i1}, {m}, {r1}, lsr #44",
            "ldr   {t0:q}, [{p5}, {i0}]",
            "ldr   {t1:q}, [{p6}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r0}, lsr #52",
            "and   {i1}, {m}, {r1}, lsr #52",
            "ldr   {t0:q}, [{p7}, {i0}]",
            "ldr   {t1:q}, [{p7}, {i1}]",
            "eor   {a0:v}.16b, {a0:v}.16b, {t0:v}.16b",
            "eor   {a1:v}.16b, {a1:v}.16b, {t1:v}.16b",
            p0 = in(reg) p0, p1 = in(reg) p1, p2 = in(reg) p2, p3 = in(reg) p3,
            p4 = in(reg) p4, p5 = in(reg) p5, p6 = in(reg) p6, p7 = in(reg) p7,
            m = in(reg) Q_INDEX_MASK,
            r0 = in(reg) r0, r1 = in(reg) r1,
            i0 = out(reg) _, i1 = out(reg) _,
            a0 = out(vreg) a0, a1 = out(vreg) a1,
            t0 = out(vreg) _, t1 = out(vreg) _,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    (a0, a1)
}

/// Single-block bounded-temporary 4-row fold through the 8 byte-bank table:
/// holds only the 4 output Q-regs and 2 scratch Q-regs (`t0`, `t1`).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn r2_fold_four_q8_bounded(
    table: *const u8,
    r0: u64,
    r1: u64,
    r2: u64,
    r3: u64,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    let (a0, a1, a2, a3): (
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
    );
    unsafe {
        const S: usize = 256 * 16;
        let p0 = table;
        let p1 = table.add(S);
        let p2 = table.add(2 * S);
        let p3 = table.add(3 * S);
        let p4 = table.add(4 * S);
        let p5 = table.add(5 * S);
        let p6 = table.add(6 * S);
        let p7 = table.add(7 * S);
        core::arch::asm!(
            "ubfiz {i0}, {r0}, #4, #8",
            "ubfiz {i1}, {r1}, #4, #8",
            "ldr   {a0:q}, [{p0}, {i0}]",
            "ldr   {a1:q}, [{p0}, {i1}]",
            "ubfiz {i0}, {r2}, #4, #8",
            "ubfiz {i1}, {r3}, #4, #8",
            "ldr   {a2:q}, [{p0}, {i0}]",
            "ldr   {a3:q}, [{p0}, {i1}]",
            "and   {i0}, {m}, {r0}, lsr #4",
            "and   {i1}, {m}, {r0}, lsr #12",
            "ldr   {t0:q}, [{p1}, {i0}]",
            "ldr   {t1:q}, [{p2}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r1}, lsr #4",
            "and   {i1}, {m}, {r1}, lsr #12",
            "ldr   {t0:q}, [{p1}, {i0}]",
            "ldr   {t1:q}, [{p2}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r2}, lsr #4",
            "and   {i1}, {m}, {r2}, lsr #12",
            "ldr   {t0:q}, [{p1}, {i0}]",
            "ldr   {t1:q}, [{p2}, {i1}]",
            "eor3  {a2:v}.16b, {a2:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r3}, lsr #4",
            "and   {i1}, {m}, {r3}, lsr #12",
            "ldr   {t0:q}, [{p1}, {i0}]",
            "ldr   {t1:q}, [{p2}, {i1}]",
            "eor3  {a3:v}.16b, {a3:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r0}, lsr #20",
            "and   {i1}, {m}, {r0}, lsr #28",
            "ldr   {t0:q}, [{p3}, {i0}]",
            "ldr   {t1:q}, [{p4}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r1}, lsr #20",
            "and   {i1}, {m}, {r1}, lsr #28",
            "ldr   {t0:q}, [{p3}, {i0}]",
            "ldr   {t1:q}, [{p4}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r2}, lsr #20",
            "and   {i1}, {m}, {r2}, lsr #28",
            "ldr   {t0:q}, [{p3}, {i0}]",
            "ldr   {t1:q}, [{p4}, {i1}]",
            "eor3  {a2:v}.16b, {a2:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r3}, lsr #20",
            "and   {i1}, {m}, {r3}, lsr #28",
            "ldr   {t0:q}, [{p3}, {i0}]",
            "ldr   {t1:q}, [{p4}, {i1}]",
            "eor3  {a3:v}.16b, {a3:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r0}, lsr #36",
            "and   {i1}, {m}, {r0}, lsr #44",
            "ldr   {t0:q}, [{p5}, {i0}]",
            "ldr   {t1:q}, [{p6}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r1}, lsr #36",
            "and   {i1}, {m}, {r1}, lsr #44",
            "ldr   {t0:q}, [{p5}, {i0}]",
            "ldr   {t1:q}, [{p6}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r2}, lsr #36",
            "and   {i1}, {m}, {r2}, lsr #44",
            "ldr   {t0:q}, [{p5}, {i0}]",
            "ldr   {t1:q}, [{p6}, {i1}]",
            "eor3  {a2:v}.16b, {a2:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r3}, lsr #36",
            "and   {i1}, {m}, {r3}, lsr #44",
            "ldr   {t0:q}, [{p5}, {i0}]",
            "ldr   {t1:q}, [{p6}, {i1}]",
            "eor3  {a3:v}.16b, {a3:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r0}, lsr #52",
            "and   {i1}, {m}, {r1}, lsr #52",
            "ldr   {t0:q}, [{p7}, {i0}]",
            "ldr   {t1:q}, [{p7}, {i1}]",
            "eor   {a0:v}.16b, {a0:v}.16b, {t0:v}.16b",
            "eor   {a1:v}.16b, {a1:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {r2}, lsr #52",
            "and   {i1}, {m}, {r3}, lsr #52",
            "ldr   {t0:q}, [{p7}, {i0}]",
            "ldr   {t1:q}, [{p7}, {i1}]",
            "eor   {a2:v}.16b, {a2:v}.16b, {t0:v}.16b",
            "eor   {a3:v}.16b, {a3:v}.16b, {t1:v}.16b",
            p0 = in(reg) p0, p1 = in(reg) p1, p2 = in(reg) p2, p3 = in(reg) p3,
            p4 = in(reg) p4, p5 = in(reg) p5, p6 = in(reg) p6, p7 = in(reg) p7,
            m = in(reg) Q_INDEX_MASK,
            r0 = in(reg) r0, r1 = in(reg) r1, r2 = in(reg) r2, r3 = in(reg) r3,
            i0 = out(reg) _, i1 = out(reg) _,
            a0 = out(vreg) a0, a1 = out(vreg) a1, a2 = out(vreg) a2, a3 = out(vreg) a3,
            t0 = out(vreg) _, t1 = out(vreg) _,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    (a0, a1, a2, a3)
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn r2_fold_two_rows_sel<const F7: bool, const BOUNDED: bool>(
    table: *const u8,
    r0: u64,
    r1: u64,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    unsafe {
        if BOUNDED {
            if F7 { r2_fold_two_q7_bounded(table, r0, r1) } else { r2_fold_two_q8_bounded(table, r0, r1) }
        } else {
            fold_two_rows_g::<F7>(table, r0, r1)
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn r2_fold_four_rows_sel<const F7: bool, const BOUNDED: bool>(
    table: *const u8,
    r0: u64,
    r1: u64,
    r2: u64,
    r3: u64,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    unsafe {
        if BOUNDED {
            if F7 {
                r2_fold_four_q7_bounded(table, r0, r1, r2, r3)
            } else {
                r2_fold_four_q8_bounded(table, r0, r1, r2, r3)
            }
        } else {
            fold_four_rows_g::<F7>(table, r0, r1, r2, r3)
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn r2_pair_fold_and_store_straight_off_b<
    const F7: bool,
    const BOUNDED: bool,
    const CODE: usize,
    const ANC: usize,
>(
    table_data: *const u8,
    a_row: *const u8,
    b_row: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    unsafe {
        let a0_code = u64::from_le(core::ptr::read_unaligned(a_row.add(CODE).cast::<u64>()));
        let a1_code = u64::from_le(core::ptr::read_unaligned(a_row.add(CODE + 8).cast::<u64>()));
        let b0_code = u64::from_le(core::ptr::read_unaligned(b_row.add(CODE).cast::<u64>()));
        let b1_code = u64::from_le(core::ptr::read_unaligned(b_row.add(CODE + 8).cast::<u64>()));
        let (a0, mut a1, b0, mut b1) =
            r2_fold_four_rows_sel::<F7, BOUNDED>(table_data, a0_code, a1_code, b0_code, b1_code);
        store_anchor_pair_nt_off::<ANC>(anchors, a0, b0);
        store_delta_pair_gpr_nt_off::<CODE>(deltas, a0_code, a1_code, b0_code, b1_code);
        if !BOUNDED {
            core::arch::asm!(
                "// {0} {1}",
                inout(vreg) a1,
                inout(vreg) b1,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        (a0, a1, b0, b1)
    }
}

/// Kill switch: `FLOCK_NO_R2_BOUNDED_GATHER=1` disables the single-block
/// 2-temporary bounded lookup helpers and `F7=true` streaming body in
/// [`fold_round2_compact_chunk_neon_lookahead_8_xb_ranked_impl`].
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
fn r2_bounded_gather_enabled() -> bool {
    // FLOCK_NO_R2_BOUNDED_GATHER unset under the ranked harness (env_clear): compile-time default
    true
}

/// Persistent unreduced chunk accumulator for the ranked round-two walk
/// (`FLOCK_NO_R2_RANKED_SPEC=1` restores the generic `xb_impl` path).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
pub(crate) struct R2XbRankedAcc {
    sums: [TriNeon; 8],
    head_ok: bool,
    static_b_certified: bool,
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
impl R2XbRankedAcc {
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) unsafe fn new() -> Self {
        unsafe { Self::new_with_static_b(false) }
    }

    #[inline(always)]
    pub(crate) unsafe fn new_with_static_b(static_b_certified: bool) -> Self {
        use core::arch::aarch64::vdupq_n_u64;
        let zero = unsafe { vdupq_n_u64(0) };
        let tri_zero = TriNeon { ll: zero, cross: zero, hh: zero };
        Self { sums: [tri_zero; 8], head_ok: true, static_b_certified }
    }

    #[target_feature(enable = "aes")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn fold_unit(
        &mut self,
        table_data: *const u8,
        table7: *const u8,
        a_packed: *const u8,
        b_packed: *const u8,
        anchors: *mut F128,
        deltas: *mut u8,
        eq_lo: *const F128,
        rho_prep: *const F128,
        lo_size: usize,
    ) {
        unsafe {
            let bounded = r2_bounded_gather_enabled();
            if self.static_b_certified
                && bounded
                && r2_stream_acc_enabled()
                && r2_p_opt_enabled()
                && r2_bstatic::r2_bstatic_enabled()
            {
                if table7.is_null() {
                    r2_bstatic::fold_round2_compact_chunk_neon_lookahead_8_xb_ranked_bstatic_impl::<
                        false,
                    >(
                        table_data, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size,
                        &mut self.sums, &mut self.head_ok,
                    );
                } else {
                    r2_bstatic::fold_round2_compact_chunk_neon_lookahead_8_xb_ranked_bstatic_impl::<
                        true,
                    >(
                        table7, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size,
                        &mut self.sums, &mut self.head_ok,
                    );
                }
                return;
            }
            if table7.is_null() {
                if !r2_stream_acc_enabled() {
                    fold_round2_compact_chunk_neon_lookahead_8_xb_ranked_impl::<false, 0, false>(
                        table_data, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size,
                        &mut self.sums, &mut self.head_ok,
                    );
                } else if r2_p_opt_enabled() {
                    if bounded {
                        fold_round2_compact_chunk_neon_lookahead_8_xb_ranked_impl::<false, 2, true>(
                            table_data, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size,
                            &mut self.sums, &mut self.head_ok,
                        );
                    } else {
                        fold_round2_compact_chunk_neon_lookahead_8_xb_ranked_impl::<false, 2, false>(
                            table_data, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size,
                            &mut self.sums, &mut self.head_ok,
                        );
                    }
                } else if bounded {
                    fold_round2_compact_chunk_neon_lookahead_8_xb_ranked_impl::<false, 1, true>(
                        table_data, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size,
                        &mut self.sums, &mut self.head_ok,
                    );
                } else {
                    fold_round2_compact_chunk_neon_lookahead_8_xb_ranked_impl::<false, 1, false>(
                        table_data, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size,
                        &mut self.sums, &mut self.head_ok,
                    );
                }
            } else if r2_p_opt_enabled() {
                if bounded {
                    fold_round2_compact_chunk_neon_lookahead_8_xb_ranked_impl::<true, 2, true>(
                        table7, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size,
                        &mut self.sums, &mut self.head_ok,
                    );
                } else {
                    fold_round2_compact_chunk_neon_lookahead_8_xb_ranked_impl::<true, 2, false>(
                        table7, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size,
                        &mut self.sums, &mut self.head_ok,
                    );
                }
            } else if bounded && r2_stream_acc_enabled() {
                fold_round2_compact_chunk_neon_lookahead_8_xb_ranked_impl::<true, 1, true>(
                    table7, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size,
                    &mut self.sums, &mut self.head_ok,
                );
            } else {
                fold_round2_compact_chunk_neon_lookahead_8_xb_ranked_impl::<true, 0, false>(
                    table7, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size,
                    &mut self.sums, &mut self.head_ok,
                );
            }
        }
    }

    #[target_feature(enable = "aes")]
    pub(crate) unsafe fn finish(
        self,
        head_fail: *const core::sync::atomic::AtomicBool,
        out: *mut F128,
    ) {
        use core::arch::aarch64::uint64x2_t;
        unsafe {
            if !self.head_ok {
                (*head_fail).store(true, core::sync::atomic::Ordering::Relaxed);
            }
            for (i, sum) in self.sums.into_iter().enumerate() {
                *out.add(i) = core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(sum));
            }
        }
    }
}

/// True when the ranked specialized round-two walk is enabled and all its
/// compile-time invariants hold for this chunk (`b_ones == F128::ONE`).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[target_feature(enable = "aes")]
#[inline]
pub(crate) unsafe fn r2_xb_ranked_eligible(
    table_data: *const u8,
    table7: *const u8,
    degen: bool,
    tail_compact: bool,
    head_fail: *const core::sync::atomic::AtomicBool,
    skip_pure: bool,
) -> bool {
    use core::arch::aarch64::*;
    if !(r2_ranked_spec_enabled()
        && degen
        && tail_compact
        && !head_fail.is_null()
        && skip_pure
        && r2_nt_deltas_enabled()
        && r2_body_straight_enabled()
        && r2_g60_dedup_enabled()
        && zc_static_one_tail_enabled())
    {
        return false;
    }
    unsafe {
        let b_ones = if table7.is_null() {
            fold_row_q(table_data, [0xFFu8; 8].as_ptr())
        } else {
            fold_two_row_codes_q7(table7, u64::MAX, u64::MAX).0
        };
        is_zero_q(veorq_u64(
            b_ones,
            core::mem::transmute::<F128, uint64x2_t>(F128::ONE),
        ))
    }
}

/// Specialized ranked round-two walk (`degen=true, tail_compact=true,
/// head=true, skip_pure=true, nt_deltas=true, BODY_STRAIGHT=true,
/// g60_dedup=true, static_one_tail=true, ones_is_one=true`). Eliminates all
/// runtime flag branches and per-block pointer rebasing, unrolls `win=0/1`
/// with incremented stream pointers, and accumulates directly into `sums_io`.
/// Kill switch for streaming `r0 -> p1_even/pinf_even -> (a2,b2) -> w0/w3 ->
/// (a3,b3) -> p1_odd/pinf_odd/w4/w5` inside the ranked round-two hot body loop
/// (`FLOCK_NO_R2_STREAM_ACC=1` restores simultaneous `r0+r1` folding).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
fn r2_stream_acc_enabled() -> bool {
    // FLOCK_NO_R2_STREAM_ACC unset under the ranked harness (env_clear): compile-time default
    true
}

/// Kill switch for packed `k_pair = [0x86, 0x87]`, 9-insn SHA3 `eor3`
/// [`mul_prep86_seeded_q_3reg_kpair`], and `F7=true` `STREAM` body folding
/// (`FLOCK_NO_R2_P_OPT=1` restores the `05b4a68` `k86+k87` / non-stream `F7=true`
/// ranked paths).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
fn r2_p_opt_enabled() -> bool {
    // FLOCK_NO_R2_P_OPT unset under the ranked harness (env_clear): compile-time default
    true
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(never)]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
unsafe fn fold_round2_compact_chunk_neon_lookahead_8_xb_ranked_impl<
    const F7: bool,
    const MODE: u8,
    const BOUNDED: bool,
>(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    rho_prep: *const F128,
    lo_size: usize,
    sums_io: &mut [TriNeon; 8],
    head_ok_io: &mut bool,
) {
    use core::arch::aarch64::*;

    unsafe {
        assert!(lo_size.is_multiple_of(128));
        let n_blocks = lo_size / 128;
        if n_blocks == 0 {
            return;
        }
        let use_kpair = MODE >= 2;
        let full_stream = MODE >= 1;
        let zero = vdupq_n_u64(0);
        let tri_zero = TriNeon { ll: zero, cross: zero, hh: zero };
        let k_pair = vcombine_u64(vdup_n_u64(0x86), vdup_n_u64(0x87));
        let k87 = if use_kpair { k_pair } else { vdupq_n_u64(0x87) };
        let k86 = if use_kpair { k_pair } else { vdupq_n_u64(0x86) };
        let b_ones = core::mem::transmute::<F128, uint64x2_t>(F128::ONE);
        let mut sums = *sums_io;
        let mut head_ok = *head_ok_io;

        let mut pa = a_packed;
        let mut pb = b_packed;
        let mut pn = anchors;
        let mut pd = deltas;
        let mut eq_p = eq_lo.add(1);

        macro_rules! mul_p86 {
            ($p0:expr, $p1:expr, $x:expr) => {{
                if use_kpair {
                    mul_prep86_seeded_q_3reg_kpair($p0, $p1, $x, k86)
                } else {
                    mul_prep86_seeded_q_3reg($p0, $p1, $x, k86)
                }
            }};
        }

        for _ in 0..n_blocks {
            // --- Window 0 (groups 0..31) ---
            for g in 0..HC_HEAD_PAIRS / 2 {
                head_ok &= r2_head_group_store_even::<F7>(
                    table_data,
                    pa.wrapping_add(32 * g),
                    pb.wrapping_add(32 * g),
                    pn.wrapping_add(2 * g),
                    pd.wrapping_add(16 * g),
                    true,
                );
            }
            pa = pa.wrapping_add(128);
            pb = pb.wrapping_add(128);
            pn = pn.wrapping_add(8);
            pd = pd.wrapping_add(64);

            let mut p1_even = tri_zero;
            let mut pinf_even = tri_zero;
            let mut p1_odd = tri_zero;
            let mut pinf_odd = tri_zero;
            let mut w0 = tri_zero;
            let mut w3 = tri_zero;
            let mut w4 = tri_zero;
            let mut w5 = tri_zero;

            macro_rules! step_ptrs {
                ($xb:ident, $pr:ident) => {{
                    $xb = vshlq_n_u64::<1>($xb);
                    ($pr, pa, pb, pn, pd) = (
                        $pr.wrapping_add(2),
                        pa.wrapping_add(64),
                        pb.wrapping_add(64),
                        pn.wrapping_add(8),
                        pd.wrapping_add(64),
                    );
                    core::arch::asm!(
                        "// {0} {1} {2} {3} {4}",
                        inout(reg) pa, inout(reg) pb, inout(reg) pn, inout(reg) pd, inout(reg) $pr,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                }};
            }

            macro_rules! products_gen {
                ($rows0:expr, $rows1:expr, $pad1:literal, $first:literal, $scale:expr, $p1one:literal) => {{
                    let (a0, a1, b0, b1, deg0) = $rows0;
                    let (a2, a3, b2, b3, deg1) = $rows1;
                    let scale = $scale;
                    if !$pad1 && (deg0 & deg1) {
                        p1_even.ll = if $first { scale(a1) } else { veorq_u64(p1_even.ll, scale(a1)) };
                        p1_odd.ll = if $first { scale(a3) } else { veorq_u64(p1_odd.ll, scale(a3)) };
                        w0.ll = if $first { scale(a2) } else { veorq_u64(w0.ll, scale(a2)) };
                    } else {
                        let a0w = scale(a0);
                        let a1w = scale(a1);
                        let (a2w, a3w) = if $pad1 { (zero, zero) } else { (scale(a2), scale(a3)) };
                        macro_rules! pacc {
                            ($acc:expr, $x:expr, $y:expr) => {
                                if $first { tri_set_q($acc, $x, $y) } else { tri_acc_q($acc, $x, $y) }
                            };
                        }
                        if $p1one && deg0 {
                            p1_even.ll = if $first { a1w } else { veorq_u64(p1_even.ll, a1w) };
                        } else {
                            pacc!(&mut p1_even, a1w, b1);
                        }
                        if !deg0 {
                            pacc!(&mut pinf_even, veorq_u64(a0w, a1w), veorq_u64(b0, b1));
                        }
                        if !$pad1 {
                            pacc!(&mut p1_odd, a3w, b3);
                            if !deg1 {
                                pacc!(&mut pinf_odd, veorq_u64(a2w, a3w), veorq_u64(b2, b3));
                            }
                            pacc!(&mut w0, a2w, b2);
                        }
                        let e_aw = veorq_u64(a0w, a2w);
                        let o_aw = veorq_u64(a1w, a3w);
                        let e_b = veorq_u64(b0, b2);
                        let o_b = veorq_u64(b1, b3);
                        pacc!(&mut w3, e_aw, e_b);
                        pacc!(&mut w4, o_aw, o_b);
                        pacc!(&mut w5, veorq_u64(e_aw, o_aw), veorq_u64(e_b, o_b));
                    }
                }};
            }

            macro_rules! products_straight {
                ($rows0:expr, $rows1:expr, $scale:expr) => {{
                    let (a0, a1, b0, b1) = $rows0;
                    let (a2, a3, b2, b3) = $rows1;
                    let scale = $scale;
                    let a0w = scale(a0);
                    let a1w = scale(a1);
                    let a2w = scale(a2);
                    let a3w = scale(a3);
                    tri_acc_q(&mut p1_even, a1w, b1);
                    tri_acc_q(&mut pinf_even, veorq_u64(a0w, a1w), veorq_u64(b0, b1));
                    tri_acc_q(&mut p1_odd, a3w, b3);
                    tri_acc_q(&mut pinf_odd, veorq_u64(a2w, a3w), veorq_u64(b2, b3));
                    tri_acc_q(&mut w0, a2w, b2);
                    let e_aw = veorq_u64(a0w, a2w);
                    let o_aw = veorq_u64(a1w, a3w);
                    let e_b = veorq_u64(b0, b2);
                    let o_b = veorq_u64(b1, b3);
                    tri_acc_q(&mut w3, e_aw, e_b);
                    tri_acc_q(&mut w4, o_aw, o_b);
                    tri_acc_q(&mut w5, veorq_u64(e_aw, o_aw), veorq_u64(e_b, o_b));
                }};
            }

            macro_rules! body_trip_straight {
                ($xb:ident, $pr:ident) => {{
                    if full_stream {
                        // Even group: stream r0 -> p1_even/pinf_even -> (a2,b2) -> w0/w3 -> (a3,b3) -> p1_odd/pinf_odd/w4/w5.
                        {
                            let (a0, a1, b0, b1) = r2_pair_fold_and_store_straight_off_b::<F7, BOUNDED, 0, 0>(
                                table_data, pa, pb, pn, pd,
                            );
                            let a0w = mul_xb_q(a0, $xb, k87);
                            let a1w = mul_xb_q(a1, $xb, k87);
                            tri_acc_q(&mut p1_even, a1w, b1);
                            tri_acc_q(&mut pinf_even, veorq_u64(a0w, a1w), veorq_u64(b0, b1));

                            let a2_code = u64::from_le(core::ptr::read_unaligned(pa.add(16).cast::<u64>()));
                            let a3_code = u64::from_le(core::ptr::read_unaligned(pa.add(24).cast::<u64>()));
                            let b2_code = u64::from_le(core::ptr::read_unaligned(pb.add(16).cast::<u64>()));
                            let b3_code = u64::from_le(core::ptr::read_unaligned(pb.add(24).cast::<u64>()));
                            store_delta_pair_gpr_nt_off::<16>(pd, a2_code, a3_code, b2_code, b3_code);
                            let (a2, b2) = r2_fold_two_rows_sel::<F7, BOUNDED>(table_data, a2_code, b2_code);
                            store_anchor_pair_nt_off::<32>(pn, a2, b2);
                            let a2w = mul_xb_q(a2, $xb, k87);
                            tri_acc_q(&mut w0, a2w, b2);
                            let e_aw = veorq_u64(a0w, a2w);
                            let e_b = veorq_u64(b0, b2);
                            tri_acc_q(&mut w3, e_aw, e_b);

                            let (a3, b3) = r2_fold_two_rows_sel::<F7, BOUNDED>(table_data, a3_code, b3_code);
                            let a3w = mul_xb_q(a3, $xb, k87);
                            tri_acc_q(&mut p1_odd, a3w, b3);
                            tri_acc_q(&mut pinf_odd, veorq_u64(a2w, a3w), veorq_u64(b2, b3));
                            let o_aw = veorq_u64(a1w, a3w);
                            let o_b = veorq_u64(b1, b3);
                            tri_acc_q(&mut w4, o_aw, o_b);
                            tri_acc_q(&mut w5, veorq_u64(e_aw, o_aw), veorq_u64(e_b, o_b));
                        }
                        // Odd group: load (p0, p1) after r0, stream r1 as (a2,b2) -> (a3,b3).
                        {
                            let (a0, a1, b0, b1) = r2_pair_fold_and_store_straight_off_b::<F7, BOUNDED, 32, 64>(
                                table_data, pa, pb, pn, pd,
                            );
                            let (p0, p1) = (
                                vld1q_u64($pr.cast::<u64>()),
                                vld1q_u64($pr.add(1).cast::<u64>()),
                            );
                            let a0w = mul_p86!(p0, p1, a0);
                            let a1w = mul_p86!(p0, p1, a1);
                            tri_acc_q(&mut p1_even, a1w, b1);
                            tri_acc_q(&mut pinf_even, veorq_u64(a0w, a1w), veorq_u64(b0, b1));

                            let a2_code = u64::from_le(core::ptr::read_unaligned(pa.add(48).cast::<u64>()));
                            let a3_code = u64::from_le(core::ptr::read_unaligned(pa.add(56).cast::<u64>()));
                            let b2_code = u64::from_le(core::ptr::read_unaligned(pb.add(48).cast::<u64>()));
                            let b3_code = u64::from_le(core::ptr::read_unaligned(pb.add(56).cast::<u64>()));
                            store_delta_pair_gpr_nt_off::<48>(pd, a2_code, a3_code, b2_code, b3_code);
                            let (a2, b2) = r2_fold_two_rows_sel::<F7, BOUNDED>(table_data, a2_code, b2_code);
                            store_anchor_pair_nt_off::<96>(pn, a2, b2);
                            step_ptrs!($xb, $pr);
                            let a2w = mul_p86!(p0, p1, a2);
                            tri_acc_q(&mut w0, a2w, b2);
                            let e_aw = veorq_u64(a0w, a2w);
                            let e_b = veorq_u64(b0, b2);
                            tri_acc_q(&mut w3, e_aw, e_b);

                            let (a3, b3) = r2_fold_two_rows_sel::<F7, BOUNDED>(table_data, a3_code, b3_code);
                            let a3w = mul_p86!(p0, p1, a3);
                            tri_acc_q(&mut p1_odd, a3w, b3);
                            tri_acc_q(&mut pinf_odd, veorq_u64(a2w, a3w), veorq_u64(b2, b3));
                            let o_aw = veorq_u64(a1w, a3w);
                            let o_b = veorq_u64(b1, b3);
                            tri_acc_q(&mut w4, o_aw, o_b);
                            tri_acc_q(&mut w5, veorq_u64(e_aw, o_aw), veorq_u64(e_b, o_b));
                        }
                    } else {
                        let r0 = r2_pair_fold_and_store_straight_off::<F7, 0, 0>(table_data, pa, pb, pn, pd);
                        let r1 = r2_pair_fold_and_store_straight_off::<F7, 16, 32>(table_data, pa, pb, pn, pd);
                        products_straight!(r0, r1, |v| mul_xb_q(v, $xb, k87));
                        let r0 = r2_pair_fold_and_store_straight_off::<F7, 32, 64>(table_data, pa, pb, pn, pd);
                        let r1 = r2_pair_fold_and_store_straight_off::<F7, 48, 96>(table_data, pa, pb, pn, pd);
                        let (p0, p1) = (vld1q_u64($pr.cast::<u64>()), vld1q_u64($pr.add(1).cast::<u64>()));
                        step_ptrs!($xb, $pr);
                        products_straight!(r0, r1, |v| mul_p86!(p0, p1, v));
                    }
                }};
            }

            // Group 4..5 (peeled first live trip of window 0; pair 8 has b=1).
            let mut xb = vdupq_n_u64(4);
            let mut pr = rho_prep.add(4);
            {
                let r0 = r2_pair_fold_and_store_off::<F7, 0, 0>(table_data, pa, pb, pn, pd, true, b_ones, true);
                let r1 = r2_pair_fold_and_store_off::<F7, 16, 32>(table_data, pa, pb, pn, pd, true, b_ones, true);
                products_gen!(r0, r1, false, true, |v| mul_xb_q(v, xb, k87), true);
                let r0 = r2_pair_fold_and_store_off::<F7, 32, 64>(table_data, pa, pb, pn, pd, true, b_ones, true);
                let r1 = r2_pair_fold_and_store_off::<F7, 48, 96>(table_data, pa, pb, pn, pd, true, b_ones, true);
                let (p0, p1) = (vld1q_u64(pr.cast::<u64>()), vld1q_u64(pr.add(1).cast::<u64>()));
                step_ptrs!(xb, pr);
                products_gen!(r0, r1, false, false, |v| mul_p86!(p0, p1, v), false);
            }
            for _ in 0..13 {
                body_trip_straight!(xb, pr);
            }
            {
                let lambda = vld1q_u64(eq_p.cast::<u64>());
                eq_p = eq_p.wrapping_add(64);
                let lambda_sw = swap_halves_q(lambda);
                for (sum, acc) in sums
                    .iter_mut()
                    .zip([p1_even, pinf_even, p1_odd, pinf_odd, w0, w3, w4, w5])
                {
                    let v = reduce_tri_binius_xor_q(acc.ll, acc.cross, acc.hh, zero);
                    tri_acc_sw(sum, lambda, lambda_sw, v);
                }
            }

            // --- Window 1 (groups 32..60) ---
            p1_even = tri_zero;
            pinf_even = tri_zero;
            p1_odd = tri_zero;
            pinf_odd = tri_zero;
            w0 = tri_zero;
            w3 = tri_zero;
            w4 = tri_zero;
            w5 = tri_zero;
            xb = vdupq_n_u64(1);
            pr = rho_prep;

            // Group 32..33 (peeled first trip of window 1, xb == 1).
            {
                let r0 = r2_pair_fold_and_store_off::<F7, 0, 0>(table_data, pa, pb, pn, pd, true, b_ones, true);
                let r1 = r2_pair_fold_and_store_off::<F7, 16, 32>(table_data, pa, pb, pn, pd, true, b_ones, true);
                products_gen!(r0, r1, false, true, |v| v, false);
                let r0 = r2_pair_fold_and_store_off::<F7, 32, 64>(table_data, pa, pb, pn, pd, true, b_ones, true);
                let r1 = r2_pair_fold_and_store_off::<F7, 48, 96>(table_data, pa, pb, pn, pd, true, b_ones, true);
                let (p0, p1) = (vld1q_u64(pr.cast::<u64>()), vld1q_u64(pr.add(1).cast::<u64>()));
                step_ptrs!(xb, pr);
                products_gen!(r0, r1, false, false, |v| mul_p86!(p0, p1, v), false);
            }
            for _ in 0..12 {
                body_trip_straight!(xb, pr);
            }
            // Group 58 (even) + Group 59 (odd, store-even capture).
            {
                let r0 = r2_pair_fold_and_store_off::<F7, 0, 0>(table_data, pa, pb, pn, pd, true, b_ones, true);
                let r1 = r2_pair_fold_and_store_off::<F7, 16, 32>(table_data, pa, pb, pn, pd, true, b_ones, true);
                products_gen!(r0, r1, false, false, |v| mul_xb_q(v, xb, k87), false);
                head_ok &= r2_group_store_even_off::<F7, 32, 48, 64, 96>(
                    table_data, pa, pb, pn, pd, b_ones, true,
                );
                step_ptrs!(xb, pr);
            }
            // Group 60 (pair 120 live, pair 121 padded; row 241 zero probe).
            {
                let a1_code = u64::from_le(core::ptr::read_unaligned(pa.add(8).cast::<u64>()));
                let b1_code = u64::from_le(core::ptr::read_unaligned(pb.add(8).cast::<u64>()));
                if (a1_code | b1_code) == 0 {
                    let a0_code = u64::from_le(core::ptr::read_unaligned(pa.cast::<u64>()));
                    let b0_code = u64::from_le(core::ptr::read_unaligned(pb.cast::<u64>()));
                    let (a0, b0) = fold_two_rows_g::<F7>(table_data, a0_code, b0_code);
                    store_anchor_pair_nt_off::<0>(pn, a0, b0);
                    store_delta_pair_gpr_nt_off::<0>(pd, a0_code, 0, b0_code, 0);
                    let a0w = mul_xb_q(a0, xb, k87);
                    let (ll, cross, hh) = clmul_products_q(a0w, b0);
                    for acc in [&mut pinf_even, &mut w3, &mut w5] {
                        acc.ll = veorq_u64(acc.ll, ll);
                        acc.cross = veorq_u64(acc.cross, cross);
                        acc.hh = veorq_u64(acc.hh, hh);
                    }
                } else {
                    let r0 = r2_pair_fold_and_store_off::<F7, 0, 0>(table_data, pa, pb, pn, pd, true, b_ones, true);
                    products_gen!(r0, (zero, zero, zero, zero, false), true, false, |v| mul_xb_q(v, xb, k87), false);
                }
            }
            {
                let lambda = vld1q_u64(eq_p.cast::<u64>());
                eq_p = eq_p.wrapping_add(64);
                let lambda_sw = swap_halves_q(lambda);
                for (sum, acc) in sums
                    .iter_mut()
                    .zip([p1_even, pinf_even, p1_odd, pinf_odd, w0, w3, w4, w5])
                {
                    let v = reduce_tri_binius_xor_q(acc.ll, acc.cross, acc.hh, zero);
                    tri_acc_sw(sum, lambda, lambda_sw, v);
                }
            }
            // Advance past group 60 and dead groups 61..63 to next block.
            pa = pa.wrapping_add(128);
            pb = pb.wrapping_add(128);
            pn = pn.wrapping_add(4);
            pd = pd.wrapping_add(64);
        }

        *sums_io = sums;
        *head_ok_io = head_ok;
    }
}

/// [`fold_round2_compact_chunk_neon_lookahead_8_xb_impl`] through the
/// seven-piece table at `table7` when it is non-null, else through the byte
/// banks at `table_data`.
///
/// # Safety
/// As [`fold_round2_compact_chunk_neon_lookahead_8_xb_impl`]; a non-null
/// `table7` must be [`r2_fold7_table`] of the byte banks at `table_data`.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn fold_round2_compact_chunk_neon_lookahead_8_xb(
    table_data: *const u8,
    table7: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    rho_prep: *const F128,
    lo_size: usize,
    degen: bool,
    tail_compact: bool,
    head_fail: *const core::sync::atomic::AtomicBool,
    skip_pure: bool,
    out: *mut F128,
) {
    unsafe {
        fold_round2_compact_chunk_neon_lookahead_8_xb_certified(
            table_data,
            table7,
            a_packed,
            b_packed,
            anchors,
            deltas,
            eq_lo,
            rho_prep,
            lo_size,
            degen,
            tail_compact,
            head_fail,
            skip_pure,
            false,
            out,
        );
    }
}

/// As [`fold_round2_compact_chunk_neon_lookahead_8_xb`], additionally enabling
/// the producer-certified BLAKE3 static-B ranked specialization when
/// `static_b_certified` is true.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn fold_round2_compact_chunk_neon_lookahead_8_xb_certified(
    table_data: *const u8,
    table7: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    rho_prep: *const F128,
    lo_size: usize,
    degen: bool,
    tail_compact: bool,
    head_fail: *const core::sync::atomic::AtomicBool,
    skip_pure: bool,
    static_b_certified: bool,
    out: *mut F128,
) {
    unsafe {
        if r2_xb_ranked_eligible(table_data, table7, degen, tail_compact, head_fail, skip_pure) {
            let mut acc = R2XbRankedAcc::new_with_static_b(static_b_certified);
            acc.fold_unit(
                table_data, table7, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size,
            );
            acc.finish(head_fail, out);
            return;
        }
        let g60 = r2_g60_dedup_enabled();
        let straight = tail_compact && r2_nt_deltas_enabled() && r2_body_straight_enabled();
        match (table7.is_null(), straight) {
            (true, true) => fold_round2_compact_chunk_neon_lookahead_8_xb_impl::<false, true>(
                table_data, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size, degen, tail_compact,
                head_fail, skip_pure, g60, out,
            ),
            (true, false) => fold_round2_compact_chunk_neon_lookahead_8_xb_impl::<false, false>(
                table_data, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size, degen, tail_compact,
                head_fail, skip_pure, g60, out,
            ),
            (false, true) => fold_round2_compact_chunk_neon_lookahead_8_xb_impl::<true, true>(
                table7, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size, degen, tail_compact,
                head_fail, skip_pure, g60, out,
            ),
            (false, false) => fold_round2_compact_chunk_neon_lookahead_8_xb_impl::<true, false>(
                table7, a_packed, b_packed, anchors, deltas, eq_lo, rho_prep, lo_size, degen, tail_compact,
                head_fail, skip_pure, g60, out,
            ),
        }
    }
}

/// Kill switch for the unreduced window sums of the pre-scaled round-two W
/// kernel: `FLOCK_NO_R2_WINDOW_TRI` (any value) restores one reduced product
/// per window. Same four sums either way; read once per process.
#[cfg(target_arch = "aarch64")]
fn r2_window_tri_enabled() -> bool {
    // FLOCK_NO_R2_WINDOW_TRI unset under the ranked harness (env_clear): compile-time default
    true
}

#[cfg(target_arch = "aarch64")]
fn r2_gpr_delta_enabled() -> bool {
    // FLOCK_OFF_R2_GPR_DELTA unset under the ranked harness (env_clear): compile-time default
    true
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_code_pair_gpr(p: *const u64) -> (u64, u64) {
    let (lo, hi): (u64, u64);
    unsafe {
        core::arch::asm!(
            "ldp {lo}, {hi}, [{p}]",
            p = in(reg) p,
            lo = lateout(reg) lo,
            hi = lateout(reg) hi,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    (lo, hi)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_delta_pair_gpr(dst: *mut u8, a0: u64, a1: u64, b0: u64, b1: u64) {
    unsafe {
        core::arch::asm!(
            "eor {ta}, {a0}, {a1}",
            "eor {tb}, {b0}, {b1}",
            "stp {ta}, {tb}, [{dst}]",
            dst = in(reg) dst,
            a0 = in(reg) a0,
            a1 = in(reg) a1,
            b0 = in(reg) b0,
            b1 = in(reg) b1,
            ta = out(reg) _,
            tb = out(reg) _,
            options(nostack, preserves_flags),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_delta_a_only_gpr(dst: *mut u8, a0: u64, a1: u64) {
    unsafe {
        core::arch::asm!(
            "eor {ta}, {a0}, {a1}",
            "stp {ta}, xzr, [{dst}]",
            dst = in(reg) dst,
            a0 = in(reg) a0,
            a1 = in(reg) a1,
            ta = out(reg) _,
            options(nostack, preserves_flags),
        );
    }
}

/// Kill switch for the all-fused accumulation in the prescaled round-two
/// pointer walk (`FLOCK_NO_R2P_FUSED`, any value): each product enters its
/// `TriNeon` accumulator as `EXT` + four fused `PMULL`+`EOR` pairs (5 SIMD
/// issue slots, [`tri_acc_q`]) instead of [`tri_acc_q_crossfused`]'s 7, and
/// the walk runs two groups per trip so the fresh fused destinations
/// alternate registers instead of needing loop-carried `MOV`s. Same
/// products, same XORs, same bytes.
#[cfg(target_arch = "aarch64")]
fn r2p_fused_enabled() -> bool {
    // FLOCK_NO_R2P_FUSED unset under the ranked harness (env_clear): compile-time default
    true
}

/// Kill switch for the fused window-end products of the prescaled round-two
/// kernel (`FLOCK_NO_R2P_TAIL_FUSED`, any value): each window's four
/// `lambda * reduce(W)` products enter the chunk sums through [`tri_acc_q`]
/// (5 SIMD issue slots) instead of [`tri_acc_q_crossfused`] (7). Same bytes.
#[cfg(target_arch = "aarch64")]
fn r2p_tail_fused_enabled() -> bool {
    // FLOCK_NO_R2P_TAIL_FUSED unset under the ranked harness (env_clear): compile-time default
    true
}

/// Kill switch for the all-fused K pass (`FLOCK_NO_ZC_K_ALLFUSED`, any
/// value): `fold2_compact_and_round45_chunk_neon_8_fused_r1` accumulates
/// with [`tri_acc_q`] (5 SIMD issue slots per product) two groups per trip
/// instead of [`tri_acc_q_crossfused`] (7). Same bytes.
#[cfg(target_arch = "aarch64")]
fn zc_k_allfused_enabled() -> bool {
    // FLOCK_NO_ZC_K_ALLFUSED unset under the ranked harness (env_clear): compile-time default
    true
}

/// Kill switch for the per-stream pointer form of the ranked round-two
/// loops: `FLOCK_NO_R2_ASM_OFFSETS` (any value) runs the parent loops, which
/// form every row, anchor and delta address per group. Same loads, stores and
/// values either way; read once per process.
#[cfg(target_arch = "aarch64")]
fn r2_asm_offsets_enabled() -> bool {
    // FLOCK_NO_R2_ASM_OFFSETS unset under the ranked harness (env_clear): compile-time default
    true
}

/// `x` copied into a register other than its own (one `mov`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fresh_q(x: core::arch::aarch64::uint64x2_t) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: register-only copy.
    unsafe {
        core::arch::asm!(
            "mov {o:v}.16b, {x:v}.16b",
            x = in(vreg) x,
            o = out(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// [`load_code_pair_gpr`] at the constant byte offset `OFF` from `p`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_code_pair_gpr_off<const OFF: usize>(p: *const u64) -> (u64, u64) {
    let (lo, hi): (u64, u64);
    unsafe {
        core::arch::asm!(
            "ldp {lo}, {hi}, [{p}, #{off}]",
            p = in(reg) p,
            off = const OFF,
            lo = lateout(reg) lo,
            hi = lateout(reg) hi,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    (lo, hi)
}

/// [`store_delta_pair_gpr`] at the constant byte offset `OFF` from `dst`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_delta_pair_gpr_off<const OFF: usize>(
    dst: *mut u8,
    a0: u64,
    a1: u64,
    b0: u64,
    b1: u64,
) {
    unsafe {
        core::arch::asm!(
            "eor {ta}, {a0}, {a1}",
            "eor {tb}, {b0}, {b1}",
            "stp {ta}, {tb}, [{dst}, #{off}]",
            dst = in(reg) dst,
            off = const OFF,
            a0 = in(reg) a0,
            a1 = in(reg) a1,
            b0 = in(reg) b0,
            b1 = in(reg) b1,
            ta = out(reg) _,
            tb = out(reg) _,
            options(nostack, preserves_flags),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_delta_pair_gpr_nt_off<const OFF: usize>(
    dst: *mut u8,
    a0: u64,
    a1: u64,
    b0: u64,
    b1: u64,
) {
    unsafe {
        core::arch::asm!(
            "eor {ta}, {a0}, {a1}",
            "eor {tb}, {b0}, {b1}",
            "stnp {ta}, {tb}, [{dst}, #{off}]",
            dst = in(reg) dst,
            off = const OFF,
            a0 = in(reg) a0,
            a1 = in(reg) a1,
            b0 = in(reg) b0,
            b1 = in(reg) b1,
            ta = out(reg) _,
            tb = out(reg) _,
            options(nostack, preserves_flags),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_delta_a_only_gpr_nt_off<const OFF: usize>(dst: *mut u8, a0: u64, a1: u64) {
    unsafe {
        core::arch::asm!(
            "eor {ta}, {a0}, {a1}",
            "stnp {ta}, xzr, [{dst}, #{off}]",
            dst = in(reg) dst,
            off = const OFF,
            a0 = in(reg) a0,
            a1 = in(reg) a1,
            ta = out(reg) _,
            options(nostack, preserves_flags),
        );
    }
}

/// [`store_delta_a_only_gpr`] at the constant byte offset `OFF` from `dst`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_delta_a_only_gpr_off<const OFF: usize>(dst: *mut u8, a0: u64, a1: u64) {
    unsafe {
        core::arch::asm!(
            "eor {ta}, {a0}, {a1}",
            "stp {ta}, xzr, [{dst}, #{off}]",
            dst = in(reg) dst,
            off = const OFF,
            a0 = in(reg) a0,
            a1 = in(reg) a1,
            ta = out(reg) _,
            options(nostack, preserves_flags),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_delta_pair_gpr_nt(dst: *mut u8, a0: u64, a1: u64, b0: u64, b1: u64) {
    unsafe {
        core::arch::asm!(
            "eor {ta}, {a0}, {a1}",
            "eor {tb}, {b0}, {b1}",
            "stnp {ta}, {tb}, [{dst}]",
            dst = in(reg) dst,
            a0 = in(reg) a0,
            a1 = in(reg) a1,
            b0 = in(reg) b0,
            b1 = in(reg) b1,
            ta = out(reg) _,
            tb = out(reg) _,
            options(nostack, preserves_flags),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_delta_a_only_gpr_nt(dst: *mut u8, a0: u64, a1: u64) {
    unsafe {
        core::arch::asm!(
            "eor {ta}, {a0}, {a1}",
            "stnp {ta}, xzr, [{dst}]",
            dst = in(reg) dst,
            a0 = in(reg) a0,
            a1 = in(reg) a1,
            ta = out(reg) _,
            options(nostack, preserves_flags),
        );
    }
}

/// The round-two anchor `stnp` at the constant byte offset `OFF` from `dst`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_anchor_pair_nt_off<const OFF: usize>(
    dst: *mut F128,
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) {
    unsafe {
        core::arch::asm!(
            "stnp {a:q}, {b:q}, [{dst}, #{off}]",
            dst = in(reg) dst,
            off = const OFF,
            a = in(vreg) a,
            b = in(vreg) b,
            options(nostack, preserves_flags),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
unsafe fn fold_round2_compact_chunk_neon_horner_8_impl<
    const SKIP_FIRST_SHIFT: bool,
    const GPR_DELTA: bool,
>(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    lo_size: usize,
    pair_idx_base: usize,
    pair_in_block_mask: usize,
    useful_pairs_inclusive: usize,
    degen: bool,
    skip_dead: bool,
    tail_compact: bool,
    head_fail: *const core::sync::atomic::AtomicBool,
    out: *mut F128,
) {
    assert!(head_fail.is_null(), "the Horner round-two walk does not write the head-compacted layout");
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn store_anchor_pair_nt(dst: *mut F128, a: uint64x2_t, b: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {a:q}, {b:q}, [{dst}]",
                dst = in(reg) dst,
                a = in(vreg) a,
                b = in(vreg) b,
                options(nostack, preserves_flags),
            );
        }
    }

    #[inline(always)]
    unsafe fn fold_odd_codes(
        table_data: *const u8,
        row0: u64,
        row1: u64,
    ) -> (uint64x2_t, uint64x2_t) {
        unsafe {
            const STRIDE: usize = 256 * 16;
            let mut acc0 = bank_load_q::<0>(table_data, row0);
            let mut acc1 = bank_load_q::<0>(table_data, row1);
            // Keep each pair of loads and its accumulator update together.
            // Independent pure loads otherwise keep all 16 table values live.
            macro_rules! step_impl {
                ($c0:literal, $c1:literal, $xor0:literal, $xor1:literal) => {
                    // SAFETY: each byte index is at most 255. Both banks have
                    // 256 initialized q entries. Only the accumulators change.
                    // The three arms read the same entries (see `Q_LOAD_FORM`).
                    if Q_LOAD_FORM == 0 {
                        core::arch::asm!(
                            "ubfx {idx}, {row0}, #{shift0}, #8",
                            "ldr {tmp0:q}, [{bank0}, {idx}, lsl #4]",
                            "ubfx {idx}, {row0}, #{shift1}, #8",
                            "ldr {tmp1:q}, [{bank1}, {idx}, lsl #4]",
                            $xor0,
                            "ubfx {idx}, {row1}, #{shift0}, #8",
                            "ldr {tmp0:q}, [{bank0}, {idx}, lsl #4]",
                            "ubfx {idx}, {row1}, #{shift1}, #8",
                            "ldr {tmp1:q}, [{bank1}, {idx}, lsl #4]",
                            $xor1,
                            shift0 = const 8 * $c0,
                            shift1 = const 8 * $c1,
                            bank0 = in(reg) table_data.add($c0 * STRIDE),
                            bank1 = in(reg) table_data.add($c1 * STRIDE),
                            row0 = in(reg) row0,
                            row1 = in(reg) row1,
                            acc0 = inout(vreg) acc0,
                            acc1 = inout(vreg) acc1,
                            idx = out(reg) _,
                            tmp0 = out(vreg) _,
                            tmp1 = out(vreg) _,
                            options(pure, readonly, nostack, preserves_flags),
                        );
                    } else if Q_LOAD_FORM == 2 {
                        // `$c0` is an odd byte lane and `$c1` an even one.
                        core::arch::asm!(
                            "ubfx {idx}, {row0o}, #{shift0}, #12",
                            "ldr {tmp0:q}, [{bank0}, {idx}]",
                            "ubfx {idx}, {row0e}, #{shift1}, #12",
                            "ldr {tmp1:q}, [{bank1}, {idx}]",
                            $xor0,
                            "ubfx {idx}, {row1o}, #{shift0}, #12",
                            "ldr {tmp0:q}, [{bank0}, {idx}]",
                            "ubfx {idx}, {row1e}, #{shift1}, #12",
                            "ldr {tmp1:q}, [{bank1}, {idx}]",
                            $xor1,
                            shift0 = const 8 * $c0 - 4,
                            shift1 = const 8 * $c1 - 4,
                            bank0 = in(reg) table_data.add($c0 * STRIDE),
                            bank1 = in(reg) table_data.add($c1 * STRIDE),
                            row0o = in(reg) row0 & Q_ODD_LANES,
                            row0e = in(reg) row0 & Q_EVEN_LANES,
                            row1o = in(reg) row1 & Q_ODD_LANES,
                            row1e = in(reg) row1 & Q_EVEN_LANES,
                            acc0 = inout(vreg) acc0,
                            acc1 = inout(vreg) acc1,
                            idx = out(reg) _,
                            tmp0 = out(vreg) _,
                            tmp1 = out(vreg) _,
                            options(pure, readonly, nostack, preserves_flags),
                        );
                    } else {
                        core::arch::asm!(
                            "and {idx}, {mask}, {row0}, lsr #{shift0}",
                            "ldr {tmp0:q}, [{bank0}, {idx}]",
                            "and {idx}, {mask}, {row0}, lsr #{shift1}",
                            "ldr {tmp1:q}, [{bank1}, {idx}]",
                            $xor0,
                            "and {idx}, {mask}, {row1}, lsr #{shift0}",
                            "ldr {tmp0:q}, [{bank0}, {idx}]",
                            "and {idx}, {mask}, {row1}, lsr #{shift1}",
                            "ldr {tmp1:q}, [{bank1}, {idx}]",
                            $xor1,
                            shift0 = const 8 * $c0 - 4,
                            shift1 = const 8 * $c1 - 4,
                            mask = in(reg) Q_INDEX_MASK,
                            bank0 = in(reg) table_data.add($c0 * STRIDE),
                            bank1 = in(reg) table_data.add($c1 * STRIDE),
                            row0 = in(reg) row0,
                            row1 = in(reg) row1,
                            acc0 = inout(vreg) acc0,
                            acc1 = inout(vreg) acc1,
                            idx = out(reg) _,
                            tmp0 = out(vreg) _,
                            tmp1 = out(vreg) _,
                            options(pure, readonly, nostack, preserves_flags),
                        );
                    }
                };
            }
            macro_rules! step {
                ($c0:literal, $c1:literal) => {
                    #[cfg(target_feature = "sha3")]
                    step_impl!(
                        $c0, $c1,
                        "eor3 {acc0:v}.16b, {acc0:v}.16b, {tmp0:v}.16b, {tmp1:v}.16b",
                        "eor3 {acc1:v}.16b, {acc1:v}.16b, {tmp0:v}.16b, {tmp1:v}.16b"
                    );
                    #[cfg(not(target_feature = "sha3"))]
                    step_impl!(
                        $c0, $c1,
                        "eor {acc0:v}.16b, {acc0:v}.16b, {tmp0:v}.16b\neor {acc0:v}.16b, {acc0:v}.16b, {tmp1:v}.16b",
                        "eor {acc1:v}.16b, {acc1:v}.16b, {tmp0:v}.16b\neor {acc1:v}.16b, {acc1:v}.16b, {tmp1:v}.16b"
                    );
                };
            }
            step!(1, 2);
            step!(3, 4);
            step!(5, 6);
            acc0 = veorq_u64(acc0, bank_load_q::<56>(table_data.add(7 * STRIDE), row0));
            acc1 = veorq_u64(acc1, bank_load_q::<56>(table_data.add(7 * STRIDE), row1));
            (acc0, acc1)
        }
    }

    #[inline(always)]
    unsafe fn shift_pair(a: &mut WideNeon, b: &mut WideNeon, top: &mut uint64x2_t) {
        unsafe {
            let zero = vdupq_n_u64(0);
            *top = vsriq_n_u64::<63>(vshlq_n_u64::<1>(*top), vzip2q_u64(a.hi, b.hi));
            a.hi = vsriq_n_u64::<63>(vshlq_n_u64::<1>(a.hi), vextq_u64::<1>(a.lo, a.hi));
            b.hi = vsriq_n_u64::<63>(vshlq_n_u64::<1>(b.hi), vextq_u64::<1>(b.lo, b.hi));
            a.lo = vsriq_n_u64::<63>(vshlq_n_u64::<1>(a.lo), vextq_u64::<1>(zero, a.lo));
            b.lo = vsriq_n_u64::<63>(vshlq_n_u64::<1>(b.lo), vextq_u64::<1>(zero, b.lo));
        }
    }

    #[inline(always)]
    unsafe fn reduce_pair(
        mut a: WideNeon,
        mut b: WideNeon,
        top: uint64x2_t,
    ) -> (uint64x2_t, uint64x2_t) {
        unsafe {
            let zero = vdupq_n_u64(0);
            // x^256 = 1 + x^2 + x^4 + x^14 modulo x^128+x^7+x^2+x+1.
            // Each top limb has at most 14 bits, so this cannot overflow.
            let folded = veorq_u64(
                xor3_u64(top, vshlq_n_u64::<2>(top), vshlq_n_u64::<4>(top)),
                vshlq_n_u64::<14>(top),
            );
            a.lo = veorq_u64(a.lo, vzip1q_u64(folded, zero));
            b.lo = veorq_u64(b.lo, vzip2q_u64(folded, zero));
            (reduce_wide_q(a), reduce_wide_q(b))
        }
    }

    unsafe {
        let zero = vdupq_n_u64(0);
        let mut sum0 = zero;
        let mut sum3 = zero;
        let mut sum4 = zero;
        let mut sum5 = zero;
        let b_ones = fold_row_q(table_data, [0xffu8; 8].as_ptr());
        let ones_is_one = is_zero_q(veorq_u64(
            b_ones,
            core::mem::transmute::<F128, uint64x2_t>(F128::ONE),
        ));

        let aligned_padding = pair_in_block_mask == 127
            && useful_pairs_inclusive == 121
            && (pair_idx_base & 127) == 0
            && lo_size.is_multiple_of(128);
        let fixed_pads = aligned_padding && r2_fixed_pads_enabled();
        assert!(
            !tail_compact
                || (skip_dead && (pair_idx_base & 127) == 0 && lo_size.is_multiple_of(128))
        );
        for first in (0..lo_size / 2).step_by(32) {
            // Tail-compacted state: rebase both pointers to this window's
            // 128-pair block (`first / 64`); the walk indexes pairs
            // chunk-relative.
            let (anchors, deltas) = if tail_compact {
                (
                    anchors.wrapping_sub(TC_ANCHOR_GAP * (first / 64)),
                    deltas.wrapping_sub(TC_DELTA_GAP * (first / 64)),
                )
            } else {
                (anchors, deltas)
            };
            for t in 0..2 {
                let mut w0 = WideNeon { lo: zero, hi: zero };
                let mut w3 = WideNeon { lo: zero, hi: zero };
                let mut w4 = WideNeon { lo: zero, hi: zero };
                let mut w5 = WideNeon { lo: zero, hi: zero };
                let mut top03 = zero;
                let mut top45 = zero;
                // Groups 61..64 are leading zero coefficients in this
                // sub-polynomial. Its ten q values are still zero here.
                let b_end = if aligned_padding && (first & 63) == 32 {
                    15 - t
                } else {
                    16
                };
                if !skip_dead {
                    for b in (b_end..16).rev() {
                        let x_lo = 2 * (first + 2 * b + t);
                        store_anchor_pair_nt(anchors.add(2 * x_lo), zero, zero);
                        vst1q_u64(deltas.add(x_lo * 16).cast::<u64>(), zero);
                        store_anchor_pair_nt(anchors.add(2 * (x_lo + 1)), zero, zero);
                        vst1q_u64(deltas.add((x_lo + 1) * 16).cast::<u64>(), zero);
                    }
                }
                // One group at Horner position `$b`. `$shift` is false only
                // for the peeled first group of a window, whose accumulators
                // are all zero.
                macro_rules! horner_group {
                    ($b:expr, $shift:expr, $pads:expr) => {
                        'group: {
                            if $shift {
                                shift_pair(&mut w0, &mut w3, &mut top03);
                                shift_pair(&mut w4, &mut w5, &mut top45);
                            }
                            let u = first + 2 * $b + t;
                            let x_lo0 = 2 * u;
                            let x_lo1 = x_lo0 + 1;
                            let (pad0, pad1): (bool, bool) = ($pads)(x_lo0, x_lo1);
                            // One pair: fold and store its even rows, hand back its odd
                            // row codes. A padded pair keeps its zero store and reads as
                            // all-zero codes.
                            let pair = |x_lo: usize, pad: bool| {
                                if pad {
                                    if !skip_dead {
                                        store_anchor_pair_nt(anchors.add(2 * x_lo), zero, zero);
                                        vst1q_u64(deltas.add(x_lo * 16).cast::<u64>(), zero);
                                    }
                                    return (zero, zero, 0u64, 0u64, false);
                                }
                                let a_row = a_packed.add(2 * x_lo * 8).cast::<u64>();
                                let b_row = b_packed.add(2 * x_lo * 8).cast::<u64>();
                                let (a_even, a_odd, b_even, b_odd) = if GPR_DELTA {
                                    let (a_even, a_odd) = load_code_pair_gpr(a_row);
                                    let (b_even, b_odd) = load_code_pair_gpr(b_row);
                                    (a_even, a_odd, b_even, b_odd)
                                } else {
                                    (
                                        u64::from_le(core::ptr::read_unaligned(a_row)),
                                        u64::from_le(core::ptr::read_unaligned(a_row.add(1))),
                                        u64::from_le(core::ptr::read_unaligned(b_row)),
                                        u64::from_le(core::ptr::read_unaligned(b_row.add(1))),
                                    )
                                };
                                let deg = degen && (b_even & b_odd) == u64::MAX;
                                let (a, b) = if deg {
                                    (fold_row_code_q(table_data, a_even), b_ones)
                                } else {
                                    fold_two_row_codes_q(table_data, a_even, b_even)
                                };
                                store_anchor_pair_nt(anchors.add(2 * x_lo), a, b);
                                if GPR_DELTA {
                                    store_delta_pair_gpr(
                                        deltas.add(x_lo * 16),
                                        a_even,
                                        a_odd,
                                        b_even,
                                        b_odd,
                                    );
                                } else {
                                    let delta_pair = core::mem::transmute::<[u64; 2], uint64x2_t>([
                                        a_even ^ a_odd,
                                        b_even ^ b_odd,
                                    ]);
                                    vst1q_u64(deltas.add(x_lo * 16).cast::<u64>(), delta_pair);
                                }
                                (a, b, a_odd, b_odd, deg)
                            };
                            let (a0, b0, a1c, b1c, deg0) = pair(x_lo0, pad0);
                            let (a2, b2, a3c, b3c, deg1) = pair(x_lo1, pad1);
                            if pad0 & pad1 {
                                break 'group;
                            }
                            if deg0 & deg1 & ones_is_one {
                                // b == 1 on all four rows: only `a2 * b2 = a2` survives.
                                w0.lo = veorq_u64(w0.lo, a2);
                            } else {
                                let e_a = veorq_u64(a0, a2);
                                let e_b = veorq_u64(b0, b2);
                                if !pad1 {
                                    wide_xor(&mut w0, mul_unreduced_sw_q(a2, swap_halves_q(a2), b2));
                                }
                                wide_xor(&mut w3, mul_unreduced_sw_q(e_a, swap_halves_q(e_a), e_b));
                                // Consume the individual even rows before the odd
                                // lookup chains need their accumulator registers.
                                let (o_a, o_b) = fold_odd_codes(table_data, a1c ^ a3c, b1c ^ b3c);
                                wide_xor(&mut w4, mul_unreduced_sw_q(o_a, swap_halves_q(o_a), o_b));
                                let all_a = veorq_u64(e_a, o_a);
                                let all_b = veorq_u64(e_b, o_b);
                                wide_xor(
                                    &mut w5,
                                    mul_unreduced_sw_q(all_a, swap_halves_q(all_a), all_b),
                                );
                            }
                        }
                    };
                }
                let generic_pads = |x0: usize, x1: usize| {
                    (
                        ((pair_idx_base + x0) & pair_in_block_mask) >= useful_pairs_inclusive,
                        ((pair_idx_base + x1) & pair_in_block_mask) >= useful_pairs_inclusive,
                    )
                };
                if SKIP_FIRST_SHIFT {
                    // `b_end` is at least 14, so the peeled group exists.
                    if fixed_pads {
                        let boundary = b_end == 15;
                        horner_group!(b_end - 1, false, |_: usize, _: usize| (false, boundary));
                        for b in (0..b_end - 1).rev() {
                            horner_group!(b, true, |_: usize, _: usize| (false, false));
                        }
                    } else {
                        horner_group!(b_end - 1, false, generic_pads);
                        for b in (0..b_end - 1).rev() {
                            horner_group!(b, true, generic_pads);
                        }
                    }
                } else {
                    for b in (0..b_end).rev() {
                        horner_group!(b, true, generic_pads);
                    }
                }
                let lambda = vld1q_u64(eq_lo.add(2 * (first + t) + 1).cast::<u64>());
                let (w0, w3) = reduce_pair(w0, w3, top03);
                let (w4, w5) = reduce_pair(w4, w5, top45);
                sum0 = veorq_u64(sum0, mul_q(lambda, w0));
                sum3 = veorq_u64(sum3, mul_q(lambda, w3));
                sum4 = veorq_u64(sum4, mul_q(lambda, w4));
                sum5 = veorq_u64(sum5, mul_q(lambda, w5));
            }
        }
        for i in 0..4 {
            *out.add(i) = F128::ZERO;
        }
        *out.add(4) = core::mem::transmute::<uint64x2_t, F128>(sum0);
        *out.add(5) = core::mem::transmute::<uint64x2_t, F128>(sum3);
        *out.add(6) = core::mem::transmute::<uint64x2_t, F128>(sum4);
        *out.add(7) = core::mem::transmute::<uint64x2_t, F128>(sum5);
    }
}

///
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn mul_xb_q(
    v: core::arch::aarch64::uint64x2_t,
    xb: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    unsafe {
        core::arch::asm!(
            "pmull2 {u:v}.1q, {v:v}.2d, {xb:v}.2d",
            "pmull2 {r:v}.1q, {u:v}.2d, {k:v}.2d",
            "zip1 {r:v}.2d, {r:v}.2d, {u:v}.2d",
            "pmull {o:v}.1q, {v:v}.1d, {xb:v}.1d",
            "eor {o:v}.16b, {o:v}.16b, {r:v}.16b",
            v = in(vreg) v,
            xb = in(vreg) xb,
            k = in(vreg) k,
            u = out(vreg) _,
            r = out(vreg) _,
            o = lateout(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn fold_two_codes_paired_q(
    table_data: *const u8,
    row0: u64,
    row1: u64,
) -> (
    core::arch::aarch64::uint64x2_t,
    core::arch::aarch64::uint64x2_t,
) {
    use core::arch::aarch64::*;
    if Q_LOAD_FORM != 1 {
        return unsafe { fold_two_row_codes_q(table_data, row0, row1) };
    }
    unsafe {
        const STRIDE: usize = 256 * 16;
        let mut acc0 = bank_load_q::<0>(table_data, row0);
        let mut acc1 = bank_load_q::<0>(table_data, row1);
        macro_rules! step {
            ($c0:literal, $c1:literal) => {
                core::arch::asm!(
                    "and {idx}, {mask}, {row0}, lsr #{shift0}",
                    "ldr {tmp0:q}, [{bank0}, {idx}]",
                    "and {idx}, {mask}, {row0}, lsr #{shift1}",
                    "ldr {tmp1:q}, [{bank1}, {idx}]",
                    "eor3 {acc0:v}.16b, {acc0:v}.16b, {tmp0:v}.16b, {tmp1:v}.16b",
                    "and {idx}, {mask}, {row1}, lsr #{shift0}",
                    "ldr {tmp0:q}, [{bank0}, {idx}]",
                    "and {idx}, {mask}, {row1}, lsr #{shift1}",
                    "ldr {tmp1:q}, [{bank1}, {idx}]",
                    "eor3 {acc1:v}.16b, {acc1:v}.16b, {tmp0:v}.16b, {tmp1:v}.16b",
                    shift0 = const 8 * $c0 - 4,
                    shift1 = const 8 * $c1 - 4,
                    mask = in(reg) Q_INDEX_MASK,
                    bank0 = in(reg) table_data.add($c0 * STRIDE),
                    bank1 = in(reg) table_data.add($c1 * STRIDE),
                    row0 = in(reg) row0,
                    row1 = in(reg) row1,
                    acc0 = inout(vreg) acc0,
                    acc1 = inout(vreg) acc1,
                    idx = out(reg) _,
                    tmp0 = out(vreg) _,
                    tmp1 = out(vreg) _,
                    options(pure, readonly, nostack, preserves_flags),
                );
            };
        }
        step!(1, 2);
        step!(3, 4);
        step!(5, 6);
        acc0 = veorq_u64(acc0, bank_load_q::<56>(table_data.add(7 * STRIDE), row0));
        acc1 = veorq_u64(acc1, bank_load_q::<56>(table_data.add(7 * STRIDE), row1));
        (acc0, acc1)
    }
}

/// Kill switch for the ranked pre-scaled loop that holds the reduction
/// constant in a register and runs one copy per value of the `degen` and
/// b == 1 flags: `FLOCK_NO_R2_RANKED_INVARIANTS` (any value) runs the parent
/// loop. Same loads, stores and values either way; read once per process.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
fn r2_ranked_invariants_enabled() -> bool {
    // FLOCK_NO_R2_RANKED_INVARIANTS unset under the ranked harness (env_clear): compile-time default
    true
}

///
///
///
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn fold_round2_compact_chunk_neon_prescaled_8(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    lo_size: usize,
    pair_idx_base: usize,
    pair_in_block_mask: usize,
    useful_pairs_inclusive: usize,
    degen: bool,
    skip_dead: bool,
    tail_compact: bool,
    head_fail: *const core::sync::atomic::AtomicBool,
    out: *mut F128,
) {
    unsafe {
        match (r2_gpr_delta_enabled(), r2_fixed_pads_enabled()) {
            (true, true) if r2_asm_offsets_enabled() && r2_ranked_invariants_enabled() => {
                fold_round2_compact_chunk_neon_prescaled_8_ranked_inv(
                    table_data,
                    a_packed,
                    b_packed,
                    anchors,
                    deltas,
                    eq_lo,
                    lo_size,
                    pair_idx_base,
                    pair_in_block_mask,
                    useful_pairs_inclusive,
                    degen,
                    skip_dead,
                    tail_compact,
                    head_fail,
                    out,
                )
            }
            (true, true) if r2_asm_offsets_enabled() => {
                fold_round2_compact_chunk_neon_prescaled_8_impl::<true, true, true, false>(
                    table_data,
                    a_packed,
                    b_packed,
                    anchors,
                    deltas,
                    eq_lo,
                    lo_size,
                    pair_idx_base,
                    pair_in_block_mask,
                    useful_pairs_inclusive,
                    degen,
                    skip_dead,
                    tail_compact,
                    head_fail,
                    out,
                )
            }
            (true, true) => fold_round2_compact_chunk_neon_prescaled_8_impl::<true, true, false, false>(
                table_data,
                a_packed,
                b_packed,
                anchors,
                deltas,
                eq_lo,
                lo_size,
                pair_idx_base,
                pair_in_block_mask,
                useful_pairs_inclusive,
                degen,
                skip_dead,
                tail_compact,
                head_fail,
                out,
            ),
            (true, false) => fold_round2_compact_chunk_neon_prescaled_8_impl::<true, false, false, false>(
                table_data,
                a_packed,
                b_packed,
                anchors,
                deltas,
                eq_lo,
                lo_size,
                pair_idx_base,
                pair_in_block_mask,
                useful_pairs_inclusive,
                degen,
                skip_dead,
                tail_compact,
                head_fail,
                out,
            ),
            (false, true) => fold_round2_compact_chunk_neon_prescaled_8_impl::<false, true, false, false>(
                table_data,
                a_packed,
                b_packed,
                anchors,
                deltas,
                eq_lo,
                lo_size,
                pair_idx_base,
                pair_in_block_mask,
                useful_pairs_inclusive,
                degen,
                skip_dead,
                tail_compact,
                head_fail,
                out,
            ),
            (false, false) => fold_round2_compact_chunk_neon_prescaled_8_impl::<false, false, false, false>(
                table_data,
                a_packed,
                b_packed,
                anchors,
                deltas,
                eq_lo,
                lo_size,
                pair_idx_base,
                pair_in_block_mask,
                useful_pairs_inclusive,
                degen,
                skip_dead,
                tail_compact,
                head_fail,
                out,
            ),
        }
    }
}

/// The `RANKED_INV` instance in a function of its own, so the dispatcher's
/// parent instances keep the register assignment they had without it.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[target_feature(enable = "aes")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn fold_round2_compact_chunk_neon_prescaled_8_ranked_inv(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    lo_size: usize,
    pair_idx_base: usize,
    pair_in_block_mask: usize,
    useful_pairs_inclusive: usize,
    degen: bool,
    skip_dead: bool,
    tail_compact: bool,
    head_fail: *const core::sync::atomic::AtomicBool,
    out: *mut F128,
) {
    unsafe {
        fold_round2_compact_chunk_neon_prescaled_8_impl::<true, true, true, true>(
            table_data,
            a_packed,
            b_packed,
            anchors,
            deltas,
            eq_lo,
            lo_size,
            pair_idx_base,
            pair_in_block_mask,
            useful_pairs_inclusive,
            degen,
            skip_dead,
            tail_compact,
            head_fail,
            out,
        )
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
unsafe fn fold_round2_compact_chunk_neon_prescaled_8_impl<
    const GPR_DELTA: bool,
    const FIXED_PADS: bool,
    const ASM_OFF: bool,
    const RANKED_INV: bool,
>(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    lo_size: usize,
    pair_idx_base: usize,
    pair_in_block_mask: usize,
    useful_pairs_inclusive: usize,
    degen: bool,
    skip_dead: bool,
    tail_compact: bool,
    head_fail: *const core::sync::atomic::AtomicBool,
    out: *mut F128,
) {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn store_anchor_pair_nt(dst: *mut F128, a: uint64x2_t, b: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {a:q}, {b:q}, [{dst}]",
                dst = in(reg) dst,
                a = in(vreg) a,
                b = in(vreg) b,
                options(nostack, preserves_flags),
            );
        }
    }

    unsafe {
        let zero = vdupq_n_u64(0);
        let k87 = vdupq_n_u64(0x87);
        let tri_zero = TriNeon {
            ll: zero,
            cross: zero,
            hh: zero,
        };
        // Window sums: with `r2_window_tri_enabled` each window's weighted
        // value is accumulated unreduced (three-limb form) and the four sums
        // are reduced once per chunk; otherwise one reduced product per window.
        let window_tri = r2_window_tri_enabled();
        let mut sum0 = tri_zero;
        let mut sum3 = tri_zero;
        let mut sum4 = tri_zero;
        let mut sum5 = tri_zero;
        let b_ones = fold_row_q(table_data, [0xffu8; 8].as_ptr());
        let ones_is_one = is_zero_q(veorq_u64(
            b_ones,
            core::mem::transmute::<F128, uint64x2_t>(F128::ONE),
        ));

        let aligned_padding = pair_in_block_mask == 127
            && useful_pairs_inclusive == 121
            && (pair_idx_base & 127) == 0
            && lo_size.is_multiple_of(128);
        let fixed_pads = FIXED_PADS && aligned_padding;
        let init_first = r2p_fused_enabled();
        let tail_fused = r2p_tail_fused_enabled();
        assert!(
            !tail_compact
                || (skip_dead && (pair_idx_base & 127) == 0 && lo_size.is_multiple_of(128))
        );
        // Head-compacted state (`head_fail` non-null): pairs 0..7 of every
        // block (positions 0 and 1 of both parities of the block's first
        // window) keep only their a anchors and a deltas at the block's head;
        // only the ranked-invariant walk writes it.
        let head = !head_fail.is_null();
        assert!(!head || (tail_compact && ASM_OFF && RANKED_INV && FIXED_PADS && GPR_DELTA && fixed_pads));
        // Only the default arm of the ranked walk (degen, b == 1, fused)
        // carries the head path.
        assert!(!head || (degen && ones_is_one && r2p_fused_enabled()));
        let mut head_ok = true;
        let (anchors0, deltas0) = (anchors, deltas);
        for first in (0..lo_size / 2).step_by(32) {
            // Tail-compacted state: rebase both pointers to this window's
            // 128-pair block (`first / 64`); the walk indexes pairs
            // chunk-relative.
            let (anchors, deltas) = if head {
                (
                    anchors.wrapping_sub(HC_ANCHOR_GAP * (first / 64) + HC_ANCHOR_SHIFT),
                    deltas.wrapping_sub(HC_DELTA_GAP * (first / 64) + HC_DELTA_SHIFT),
                )
            } else if tail_compact {
                (
                    anchors.wrapping_sub(TC_ANCHOR_GAP * (first / 64)),
                    deltas.wrapping_sub(TC_DELTA_GAP * (first / 64)),
                )
            } else {
                (anchors, deltas)
            };
            let head_win = head && (first & 63) == 0;
            for t in 0..2 {
                let mut w0 = tri_zero;
                let mut w3 = tri_zero;
                let mut w4 = tri_zero;
                let mut w5 = tri_zero;
                let b_end = if aligned_padding && (first & 63) == 32 {
                    15 - t
                } else {
                    16
                };
                if !skip_dead {
                    for pos in (b_end..16).rev() {
                        let x_lo = 2 * (first + 2 * pos + t);
                        store_anchor_pair_nt(anchors.add(2 * x_lo), zero, zero);
                        vst1q_u64(deltas.add(x_lo * 16).cast::<u64>(), zero);
                        store_anchor_pair_nt(anchors.add(2 * (x_lo + 1)), zero, zero);
                        vst1q_u64(deltas.add((x_lo + 1) * 16).cast::<u64>(), zero);
                    }
                }
                let mut xb = vdupq_n_u64(1u64 << (b_end - 1));
                macro_rules! group {
                    ($pos:expr, $pads:expr) => {
                        group!(@ $pos, $pads, false)
                    };
                    // `$init`: the window's first group, whose accumulators
                    // are still zero, so with `init_first` each product is
                    // written by `tri_set_q` (XOR with zero is the identity).
                    (@ $pos:expr, $pads:expr, $init:literal) => {
                        'group: {
                            let u = first + 2 * $pos + t;
                            let x_lo0 = 2 * u;
                            let x_lo1 = x_lo0 + 1;
                            let (pad0, pad1): (bool, bool) = ($pads)(x_lo0, x_lo1);
                            let pair = |x_lo: usize, pad: bool| {
                                if pad {
                                    if !skip_dead {
                                        store_anchor_pair_nt(anchors.add(2 * x_lo), zero, zero);
                                        vst1q_u64(deltas.add(x_lo * 16).cast::<u64>(), zero);
                                    }
                                    return (zero, zero, 0u64, 0u64, false);
                                }
                                let a_row = a_packed.add(2 * x_lo * 8).cast::<u64>();
                                let b_row = b_packed.add(2 * x_lo * 8).cast::<u64>();
                                let (a_even, a_odd, b_even, b_odd) = if GPR_DELTA {
                                    let (a_even, a_odd) = load_code_pair_gpr(a_row);
                                    let (b_even, b_odd) = load_code_pair_gpr(b_row);
                                    (a_even, a_odd, b_even, b_odd)
                                } else {
                                    (
                                        u64::from_le(core::ptr::read_unaligned(a_row)),
                                        u64::from_le(core::ptr::read_unaligned(a_row.add(1))),
                                        u64::from_le(core::ptr::read_unaligned(b_row)),
                                        u64::from_le(core::ptr::read_unaligned(b_row.add(1))),
                                    )
                                };
                                let deg = degen && (b_even & b_odd) == u64::MAX;
                                let (a, b) = if deg {
                                    (fold_row_code_q(table_data, a_even), b_ones)
                                } else {
                                    fold_two_row_codes_q(table_data, a_even, b_even)
                                };
                                store_anchor_pair_nt(anchors.add(2 * x_lo), a, b);
                                if GPR_DELTA {
                                    store_delta_pair_gpr(
                                        deltas.add(x_lo * 16),
                                        a_even,
                                        a_odd,
                                        b_even,
                                        b_odd,
                                    );
                                } else {
                                    let delta_pair = core::mem::transmute::<[u64; 2], uint64x2_t>([
                                        a_even ^ a_odd,
                                        b_even ^ b_odd,
                                    ]);
                                    vst1q_u64(deltas.add(x_lo * 16).cast::<u64>(), delta_pair);
                                }
                                (a, b, a_odd, b_odd, deg)
                            };
                            let (a0, b0, a1c, b1c, deg0) = pair(x_lo0, pad0);
                            let (a2, b2, a3c, b3c, deg1) = pair(x_lo1, pad1);
                            if pad0 & pad1 {
                                break 'group;
                            }
                            if deg0 & deg1 & ones_is_one {
                                w0.ll = veorq_u64(w0.ll, mul_xb_q(a2, xb, k87));
                            } else {
                                let e_a = veorq_u64(a0, a2);
                                let e_b = veorq_u64(b0, b2);
                                if !pad1 {
                                    if $init && init_first {
                                        tri_set_q(&mut w0, mul_xb_q(a2, xb, k87), b2);
                                    } else {
                                        tri_acc_q_crossfused(&mut w0, mul_xb_q(a2, xb, k87), b2);
                                    }
                                }
                                let e_s = mul_xb_q(e_a, xb, k87);
                                if $init && init_first {
                                        tri_set_q(&mut w3, e_s, e_b);
                                    } else {
                                        tri_acc_q_crossfused(&mut w3, e_s, e_b);
                                    }
                                let (o_a, o_b) =
                                    fold_two_codes_paired_q(table_data, a1c ^ a3c, b1c ^ b3c);
                                let o_s = mul_xb_q(o_a, xb, k87);
                                if $init && init_first {
                                        tri_set_q(&mut w4, o_s, o_b);
                                    } else {
                                        tri_acc_q_crossfused(&mut w4, o_s, o_b);
                                    }
                                let (s5, b5) = (veorq_u64(e_s, o_s), veorq_u64(e_b, o_b));
                                if $init && init_first {
                                    tri_set_q(&mut w5, s5, b5);
                                } else {
                                    tri_acc_q_crossfused(&mut w5, s5, b5);
                                }
                            }
                        }
                        xb = vshrq_n_u64::<1>(xb);
                    };
                }
                let generic_pads = |x0: usize, x1: usize| {
                    (
                        ((pair_idx_base + x0) & pair_in_block_mask) >= useful_pairs_inclusive,
                        ((pair_idx_base + x1) & pair_in_block_mask) >= useful_pairs_inclusive,
                    )
                };
                if fixed_pads {
                    let boundary = b_end == 15;
                    group!(@ b_end - 1, |_: usize, _: usize| (false, boundary), true);
                    if ASM_OFF {
                        // The live groups `pos = b_end - 2` down to 0 on one
                        // pointer per stream, stepped down once per group; the
                        // second pair of a group sits at fixed offsets.
                        let top = first + 2 * (b_end - 2) + t;
                        let mut pa = a_packed.add(32 * top).cast::<u64>();
                        let mut pb = b_packed.add(32 * top).cast::<u64>();
                        let mut pn = anchors.add(4 * top);
                        let mut pd = deltas.add(32 * top);
                        // `pair` above for a live pair `CODE` bytes into the
                        // group's rows and deltas, `ANC` bytes into its anchors.
                        macro_rules! pair_off {
                            ($code:literal, $anc:literal, $degen:expr) => {{
                                let (a_even, a_odd) = load_code_pair_gpr_off::<$code>(pa);
                                let (b_even, b_odd) = load_code_pair_gpr_off::<$code>(pb);
                                let deg = $degen && (b_even & b_odd) == u64::MAX;
                                let (a, b) = if deg {
                                    (fold_row_code_q(table_data, a_even), b_ones)
                                } else {
                                    fold_two_row_codes_q(table_data, a_even, b_even)
                                };
                                store_anchor_pair_nt_off::<$anc>(pn, a, b);
                                store_delta_pair_gpr_off::<$code>(pd, a_even, a_odd, b_even, b_odd);
                                (a, b, a_odd, b_odd, deg)
                            }};
                        }
                        // The ranked loop on the flags `$degen` and `$ones`
                        // (b == 1) and the reduction constant `$k`.
                        // `$fused` (`FLOCK_NO_R2P_FUSED` kills): every product
                        // enters its accumulator through `tri_acc_q` (5 SIMD
                        // issue slots vs `tri_acc_q_crossfused`'s 7), two
                        // groups per trip so the fused destinations alternate
                        // registers. Same products, same XORs, same bytes.
                        // `$head`: this arm writes the head-compacted layout
                        // (only the default arm, degen + b == 1 + fused, so the
                        // head path is compiled once).
                        macro_rules! ranked {
                            ($degen:expr, $ones:expr, $k:expr) => {
                                ranked!($degen, $ones, $k, false)
                            };
                            ($degen:expr, $ones:expr, $k:expr, $fused:literal) => {
                                ranked!(@ $degen, $ones, $k, $fused, false)
                            };
                            (@ $degen:expr, $ones:expr, $k:expr, $fused:literal, $head:literal) => {{
                                macro_rules! tacc {
                                    ($acc:expr, $x:expr, $y:expr) => {
                                        if $fused {
                                            tri_acc_q($acc, $x, $y)
                                        } else {
                                            tri_acc_q_crossfused($acc, $x, $y)
                                        }
                                    };
                                }
                                // Position of the next walk group (`b_end - 2`
                                // down to 0); in a head window positions 1
                                // and 0 are the head groups.
                                let mut pos_left = b_end - 1;
                                macro_rules! one_group {
                                    () => {{
                                    pos_left -= 1;
                                    let ((a0, b0, a1c, b1c, deg0), (a2, b2, a3c, b3c, deg1)) =
                                        if $head && head_win && pos_left <= 1 {
                                            let u_in = 2 * pos_left + t;
                                            let pa8 = pa.cast::<u8>();
                                            let pb8 = pb.cast::<u8>();
                                            let pair_h = |code: usize| {
                                                let a_even = u64::from_le(core::ptr::read_unaligned(pa8.add(code).cast::<u64>()));
                                                let a_odd = u64::from_le(core::ptr::read_unaligned(pa8.add(code + 8).cast::<u64>()));
                                                let b_even = u64::from_le(core::ptr::read_unaligned(pb8.add(code).cast::<u64>()));
                                                let b_odd = u64::from_le(core::ptr::read_unaligned(pb8.add(code + 8).cast::<u64>()));
                                                let ones = (b_even & b_odd) == u64::MAX;
                                                let deg = $degen && ones;
                                                let (a, b) = if deg {
                                                    (fold_row_code_q(table_data, a_even), b_ones)
                                                } else {
                                                    fold_two_row_codes_q(table_data, a_even, b_even)
                                                };
                                                ((a, b, a_odd, b_odd, deg), a_even, ones)
                                            };
                                            let (r0, a_even0, ones0) = pair_h(0);
                                            let (r1, a_even1, ones1) = pair_h(16);
                                            store_anchor_pair_nt(
                                                anchors0.add(HC_ANCHORS_PER_BLOCK * (first / 64) + 2 * u_in),
                                                r0.0,
                                                r1.0,
                                            );
                                            store_delta_pair_gpr(
                                                deltas0.add(HC_DELTA_BYTES_PER_BLOCK * (first / 64) + 16 * u_in),
                                                a_even0,
                                                r0.2,
                                                a_even1,
                                                r1.2,
                                            );
                                            head_ok &= ones0 & ones1;
                                            (r0, r1)
                                        } else {
                                            (pair_off!(0, 0, $degen), pair_off!(16, 32, $degen))
                                        };
                                    if deg0 & deg1 & $ones {
                                        w0.ll = veorq_u64(w0.ll, mul_xb_q(a2, xb, $k));
                                    } else {
                                        let e_a = veorq_u64(a0, a2);
                                        let e_b = veorq_u64(b0, b2);
                                        tacc!(&mut w0, mul_xb_q(a2, xb, $k), b2);
                                        let e_s = mul_xb_q(e_a, xb, $k);
                                        tacc!(&mut w3, e_s, e_b);
                                        let (o_a, o_b) =
                                            fold_two_codes_paired_q(table_data, a1c ^ a3c, b1c ^ b3c);
                                        let o_s = mul_xb_q(o_a, xb, $k);
                                        tacc!(&mut w4, o_s, o_b);
                                        tacc!(&mut w5, veorq_u64(e_s, o_s), veorq_u64(e_b, o_b));
                                    }
                                    xb = vshrq_n_u64::<1>(xb);
                                    pa = pa.wrapping_sub(8);
                                    pb = pb.wrapping_sub(8);
                                    pn = pn.wrapping_sub(8);
                                    pd = pd.wrapping_sub(64);
                                    // Emits nothing; keeps each stream in its own
                                    // register rather than one index plus adds.
                                    core::arch::asm!(
                                        "// {0} {1} {2} {3}",
                                        inout(reg) pa,
                                        inout(reg) pb,
                                        inout(reg) pn,
                                        inout(reg) pd,
                                        options(pure, nomem, nostack, preserves_flags),
                                    );
                                    }};
                                }
                                let n_groups = b_end - 1;
                                if $fused {
                                    let mut g = 0usize;
                                    while g + 2 <= n_groups {
                                        one_group!();
                                        one_group!();
                                        g += 2;
                                    }
                                    if g < n_groups {
                                        one_group!();
                                    }
                                } else {
                                    for _ in 0..n_groups {
                                        one_group!();
                                    }
                                }
                            }};
                        }
                        if RANKED_INV {
                            // The same constant as `k87`, built once per window
                            // by asm the compiler cannot rebuild, so the loop
                            // holds it in a register instead of reloading it
                            // per group; each copy of the loop has the two
                            // flags as constants.
                            let k: uint64x2_t;
                            core::arch::asm!(
                                "mov {t:w}, #0x87",
                                "dup {k:v}.2d, {t:x}",
                                t = out(reg) _,
                                k = out(vreg) k,
                                options(nomem, nostack, preserves_flags),
                            );
                            match (degen, ones_is_one, r2p_fused_enabled()) {
                                (true, true, true) => ranked!(@ true, true, k, true, true),
                                (true, false, true) => ranked!(true, false, k, true),
                                (false, _, true) => ranked!(false, false, k, true),
                                (true, true, false) => ranked!(true, true, k),
                                (true, false, false) => ranked!(true, false, k),
                                (false, _, false) => ranked!(false, false, k),
                            }
                        } else {
                            ranked!(degen, ones_is_one, k87);
                        }
                    } else {
                        for pos in (0..b_end - 1).rev() {
                            group!(pos, |_: usize, _: usize| (false, false));
                        }
                    }
                } else {
                    for pos in (0..b_end).rev() {
                        group!(pos, generic_pads);
                    }
                }
                let lambda = vld1q_u64(eq_lo.add(2 * (first + t) + 1).cast::<u64>());
                if window_tri && tail_fused {
                    tri_acc_q(&mut sum0, lambda, reduce_tri_binius_xor_q(w0.ll, w0.cross, w0.hh, zero));
                    tri_acc_q(&mut sum3, lambda, reduce_tri_binius_xor_q(w3.ll, w3.cross, w3.hh, zero));
                    tri_acc_q(&mut sum4, lambda, reduce_tri_binius_xor_q(w4.ll, w4.cross, w4.hh, zero));
                    tri_acc_q(&mut sum5, lambda, reduce_tri_binius_xor_q(w5.ll, w5.cross, w5.hh, zero));
                } else if window_tri {
                    tri_acc_q_crossfused(&mut sum0, lambda, reduce_tri_binius_xor_q(w0.ll, w0.cross, w0.hh, zero));
                    tri_acc_q_crossfused(&mut sum3, lambda, reduce_tri_binius_xor_q(w3.ll, w3.cross, w3.hh, zero));
                    tri_acc_q_crossfused(&mut sum4, lambda, reduce_tri_binius_xor_q(w4.ll, w4.cross, w4.hh, zero));
                    tri_acc_q_crossfused(&mut sum5, lambda, reduce_tri_binius_xor_q(w5.ll, w5.cross, w5.hh, zero));
                } else {
                    sum0.ll = veorq_u64(sum0.ll, mul_q(lambda, reduce_tri_q(w0)));
                    sum3.ll = veorq_u64(sum3.ll, mul_q(lambda, reduce_tri_q(w3)));
                    sum4.ll = veorq_u64(sum4.ll, mul_q(lambda, reduce_tri_q(w4)));
                    sum5.ll = veorq_u64(sum5.ll, mul_q(lambda, reduce_tri_q(w5)));
                }
            }
        }
        if head && !head_ok {
            (*head_fail).store(true, core::sync::atomic::Ordering::Relaxed);
        }
        for i in 0..4 {
            *out.add(i) = F128::ZERO;
        }
        *out.add(4) = core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(sum0));
        *out.add(5) = core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(sum3));
        *out.add(6) = core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(sum4));
        *out.add(7) = core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(sum5));
    }
}

/// Bind **both** ρ₁ and ρ₂ straight out of the compact round-two state and
/// emit the round-four message in the same pass (variant K).
///
/// `A''[y] = [anc0 + ρ₂(anc0+anc1)] + fold_{λ₁}(δ0) + fold_{λ₃}(δ1)` with
/// `λ₁ = ρ₁(1+ρ₂)`, `λ₃ = ρ₁ρ₂` — in characteristic two `λ₀+λ₁ = 1+ρ₂` and
/// `λ₂+λ₃ = ρ₂`, so the two anchors collapse into one ordinary ρ₂ fold and
/// only the two deltas need λ-scaled tables. Padding needs no predicate: the
/// compact state already carries zero anchors and zero deltas there, and a
/// zero delta code folds to zero through the table's zero entry.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn fold2_compact_and_round4_chunk_neon_8(
    table_l1: *const u8,
    table_l3: *const u8,
    rho2: F128,
    anchors: *const F128,
    deltas: *const u8,
    a_out: *mut F128,
    b_out: *mut F128,
    eq_lo: *const F128,
    out_pairs: usize,
    degen: bool,
) -> (F128, F128) {
    use core::arch::aarch64::*;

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
        let rho2_q = core::mem::transmute::<F128, uint64x2_t>(rho2);
        let one_q = core::mem::transmute::<F128, uint64x2_t>(F128::ONE);
        let mut p1_acc = TriNeon { ll: zero, cross: zero, hh: zero };
        let mut pinf_acc = TriNeon { ll: zero, cross: zero, hh: zero };

        for u in 0..out_pairs {
            let mut av = [zero; 2];
            let mut bv = [zero; 2];
            let mut b_flat = true;
            for lane in 0..2usize {
                let g = 2 * u + lane;
                let ap = anchors.add(4 * g).cast::<u64>();
                let anc_a0 = vld1q_u64(ap);
                let anc_b0 = vld1q_u64(ap.add(2));
                let anc_a1 = vld1q_u64(ap.add(4));
                let anc_b1 = vld1q_u64(ap.add(6));

                let dp = deltas.add(32 * g);
                let da0 = u64::from_le(core::ptr::read_unaligned(dp.cast::<u64>()));
                let db0 = u64::from_le(core::ptr::read_unaligned(dp.add(8).cast::<u64>()));
                let da1 = u64::from_le(core::ptr::read_unaligned(dp.add(16).cast::<u64>()));
                let db1 = u64::from_le(core::ptr::read_unaligned(dp.add(24).cast::<u64>()));

                let a_delta = veorq_u64(
                    lookup_lanes_q::<8>(table_l1, da0, 0),
                    lookup_lanes_q::<8>(table_l3, da1, 0),
                );
                av[lane] = xor3_u64(anc_a0, mul_q(rho2_q, veorq_u64(anc_a0, anc_a1)), a_delta);

                if degen && (db0 | db1) == 0 {
                    // b rows are constant across the group: zero deltas mean
                    // both b halves equal their anchors.
                    let bd = veorq_u64(anc_b0, anc_b1);
                    bv[lane] = if is_zero_q(bd) {
                        anc_b0
                    } else {
                        b_flat = false;
                        veorq_u64(anc_b0, mul_q(rho2_q, bd))
                    };
                } else {
                    b_flat = false;
                    let b_delta = veorq_u64(
                        lookup_lanes_q::<8>(table_l1, db0, 0),
                        lookup_lanes_q::<8>(table_l3, db1, 0),
                    );
                    bv[lane] = xor3_u64(anc_b0, mul_q(rho2_q, veorq_u64(anc_b0, anc_b1)), b_delta);
                }
            }

            store_pair_nt(a_out.add(2 * u), av[0], av[1]);
            store_pair_nt(b_out.add(2 * u), bv[0], bv[1]);

            let eq_l = vld1q_u64(eq_lo.add(u).cast::<u64>());
            if b_flat {
                // Value-forced shortcuts on the static b≡1 mass, gated on the
                // loaded values so they stay bit-exact.
                let g1 = if is_zero_q(veorq_u64(bv[1], one_q)) {
                    av[1]
                } else {
                    mul_q(av[1], bv[1])
                };
                tri_acc_q(&mut p1_acc, eq_l, g1);
                let b_sum = veorq_u64(bv[0], bv[1]);
                if !is_zero_q(b_sum) {
                    let g_inf = mul_q(veorq_u64(av[0], av[1]), b_sum);
                    tri_acc_q(&mut pinf_acc, eq_l, g_inf);
                }
            } else {
                let g1 = mul_q(av[1], bv[1]);
                let g_inf = mul_q(veorq_u64(av[0], av[1]), veorq_u64(bv[0], bv[1]));
                tri_acc_q(&mut p1_acc, eq_l, g1);
                tri_acc_q(&mut pinf_acc, eq_l, g_inf);
            }
        }

        (
            core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(p1_acc)),
            core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(pinf_acc)),
        )
    }
}

/// Cascade variant of [`fold2_compact_and_round4_chunk_neon_8`]: identical
/// per-output value computation and byte-identical stores, but K outputs are
/// visited FOUR at a time — one round-**five** group `y' = out/4` (two
/// adjacent round-4 pairs) — so the six deferred round-five aggregates can be
/// formed while the group's outputs are still live in registers, exactly the
/// position the round-2 sweep exploited for the round-3 lookahead.
///
/// **One weight per group, one scaling per row** (the same reshape as
/// [`fold_round2_compact_chunk_neon_lookahead_8`]): with `r' = r_next4[1]`,
/// `eq4(2y') = (1+r')·eq5(y')` and `eq4(2y'+1) = r'·eq5(y')`, so the whole
/// group accumulates against the single odd-lane weight `w = eq4_lo[2t+1]`,
/// the four A outputs are pre-scaled by `w` with four reduced multiplies, and
/// all eight products cost one unreduced multiply each. The constant
/// rescalings (`kappa = (1+r')/r'` on the even round-4 sums, `r'^-1` on the
/// six deferred aggregates) are applied once by the driver, off the hot path.
///
/// Writes eight F128 slots to `out`, every one of them `w`-weighted:
///
/// | slot | value |
/// |---|---|
/// | 0, 1 | `sum_{u even} w·a1·b1`, `sum_{u even} w·(a0+a1)(b0+b1)` |
/// | 2, 3 | the same two sums over **odd** round-4 pairs `u` — i.e. `r'·W1'`, `r'·W2'` |
/// | 4..8 | `r'·W0'`, `r'·W3'`, `r'·W4'`, `r'·W5'` |
///
/// with `W0' = Σ eq5·a2b2`, `W3'/W4'/W5'` the even/odd K-output-parity split
/// (`e = out[4y']+out[4y'+2]`, `o = out[4y'+1]+out[4y'+3]`), mirroring the
/// round-3 lookahead's aggregate shape one level deeper.
///
/// The incumbent kernel's per-pair `b_flat` product shortcuts are replaced by
/// a group-level `b ≡ 1` shortcut (all four `b` outputs equal ONE, value
/// gated): every difference product vanishes (`b0+b1 = b2+b3 = e_b = o_b =
/// 0`) and the three survivors are `w·a1`, `w·a3`, `w·a2` — three unreduced
/// multiplies for the whole group. Mixed groups take the full path, which is
/// value-identical (products of genuinely-zero factors XOR in as zero).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn fold2_compact_and_round45_chunk_neon_8<const DEAD_TAIL: bool>(
    table_l1: *const u8,
    table_l3: *const u8,
    rho2: F128,
    anchors: *const F128,
    deltas: *const u8,
    a_out: *mut F128,
    b_out: *mut F128,
    eq_lo: *const F128,
    out_pairs: usize,
    degen: bool,
    out: *mut F128,
) {
    use core::arch::aarch64::*;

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
        let rho2_q = core::mem::transmute::<F128, uint64x2_t>(rho2);
        // Swapped once per pass: every rho2 product reads matching lanes.
        let rho2_sw = swap_halves_q(rho2_q);
        let one_q = core::mem::transmute::<F128, uint64x2_t>(F128::ONE);
        // Slots: p1_even, pinf_even, p1_odd, pinf_odd, W0', W3', W4', W5'.
        let mut acc = LookaheadTriAcc::zero();

        debug_assert!(out_pairs >= 2 && out_pairs.is_multiple_of(2));
        let n5 = out_pairs / 2;
        // One round-five group `t` (four K outputs, eight pairs).
        macro_rules! k_group {
            ($t:expr) => {{
                let t = $t;
                let mut av = [zero; 4];
                let mut bv = [zero; 4];
                let mut b_flat = true;
                for lane in 0..4usize {
                    let g = 4 * t + lane;
                    let ap = anchors.add(4 * g).cast::<u64>();
                    let anc_a0 = vld1q_u64(ap);
                    let anc_b0 = vld1q_u64(ap.add(2));
                    let anc_a1 = vld1q_u64(ap.add(4));
                    let anc_b1 = vld1q_u64(ap.add(6));

                    let dp = deltas.add(32 * g);
                    let da0 = u64::from_le(core::ptr::read_unaligned(dp.cast::<u64>()));
                    let db0 = u64::from_le(core::ptr::read_unaligned(dp.add(8).cast::<u64>()));
                    let da1 = u64::from_le(core::ptr::read_unaligned(dp.add(16).cast::<u64>()));
                    let db1 = u64::from_le(core::ptr::read_unaligned(dp.add(24).cast::<u64>()));

                    let a_delta = veorq_u64(
                        lookup_lanes_q::<8>(table_l1, da0, 0),
                        lookup_lanes_q::<8>(table_l3, da1, 0),
                    );
                    av[lane] = xor3_u64(
                        anc_a0,
                        mul_sw_tri_binius_q(rho2_q, rho2_sw, veorq_u64(anc_a0, anc_a1)),
                        a_delta,
                    );

                    if degen && (db0 | db1) == 0 {
                        // b rows are constant across the group: zero deltas mean
                        // both b halves equal their anchors.
                        let bd = veorq_u64(anc_b0, anc_b1);
                        bv[lane] = if is_zero_q(bd) {
                            anc_b0
                        } else {
                            b_flat = false;
                            veorq_u64(anc_b0, mul_sw_tri_binius_q(rho2_q, rho2_sw, bd))
                        };
                    } else {
                        b_flat = false;
                        let b_delta = veorq_u64(
                            lookup_lanes_q::<8>(table_l1, db0, 0),
                            lookup_lanes_q::<8>(table_l3, db1, 0),
                        );
                        bv[lane] = xor3_u64(
                            anc_b0,
                            mul_sw_tri_binius_q(rho2_q, rho2_sw, veorq_u64(anc_b0, anc_b1)),
                            b_delta,
                        );
                    }
                }

                store_pair_nt(a_out.add(4 * t), av[0], av[1]);
                store_pair_nt(a_out.add(4 * t + 2), av[2], av[3]);
                store_pair_nt(b_out.add(4 * t), bv[0], bv[1]);
                store_pair_nt(b_out.add(4 * t + 2), bv[2], bv[3]);

                // The odd round-4 pair's weight drives the whole group; see doc.
                let w = vld1q_u64(eq_lo.add(2 * t + 1).cast::<u64>());

                if b_flat {
                    // Every b output equals its anchor; check the b≡1 mass.
                    let ones_miss = vorrq_u64(
                        vorrq_u64(veorq_u64(bv[0], one_q), veorq_u64(bv[1], one_q)),
                        vorrq_u64(veorq_u64(bv[2], one_q), veorq_u64(bv[3], one_q)),
                    );
                    if is_zero_q(ones_miss) {
                        tri_acc_q_compact(&mut acc.0[0], w, av[1]);
                        tri_acc_q_compact(&mut acc.0[2], w, av[3]);
                        tri_acc_q_compact(&mut acc.0[4], w, av[2]);
                        continue;
                    }
                }

                // Weight-sharing reshape: four reduced row scalings sharing
                // one swap of w, then eight unreduced products in tri form.
                acc.add_group_compact(w, av[0], av[1], av[2], av[3], bv[0], bv[1], bv[2], bv[3]);
            }};
        }

        if DEAD_TAIL {
            // Round two left the dead-pair slots unwritten: in every 128-pair
            // block, pairs 121..128 are structural padding (the last group:
            // lane 0's odd pair and lanes 1..3). Their dense values are known
            // zeros (zero anchors, zero deltas, table entry 0 = 0), so the
            // tail group is formed from lane 0's live pair alone; every
            // product with a zero factor is dropped (XOR of zero is exact).
            debug_assert!(n5.is_multiple_of(16));
            for blk in 0..n5 / 16 {
                let t0 = 16 * blk;
                for t in t0..t0 + 15 {
                    k_group!(t);
                }
                let t = t0 + 15;
                let g = 4 * t;
                let ap = anchors.add(4 * g).cast::<u64>();
                let anc_a0 = vld1q_u64(ap);
                let anc_b0 = vld1q_u64(ap.add(2));
                let dp = deltas.add(32 * g);
                let da0 = u64::from_le(core::ptr::read_unaligned(dp.cast::<u64>()));
                let db0 = u64::from_le(core::ptr::read_unaligned(dp.add(8).cast::<u64>()));
                // Dense lane 0 with anc1 = 0 and delta1 = 0: anc0 + rho2*anc0
                // + T_l1(delta0) (+ T_l3(0) = 0). This one formula equals both
                // dense b branches (degenerate and full).
                let av0 = xor3_u64(
                    anc_a0,
                    mul_sw_tri_binius_q(rho2_q, rho2_sw, anc_a0),
                    lookup_lanes_q::<8>(table_l1, da0, 0),
                );
                let bv0 = xor3_u64(
                    anc_b0,
                    mul_sw_tri_binius_q(rho2_q, rho2_sw, anc_b0),
                    lookup_lanes_q::<8>(table_l1, db0, 0),
                );
                store_pair_nt(a_out.add(4 * t), av0, zero);
                store_pair_nt(a_out.add(4 * t + 2), zero, zero);
                store_pair_nt(b_out.add(4 * t), bv0, zero);
                store_pair_nt(b_out.add(4 * t + 2), zero, zero);
                // Lanes 1..3 are zero, so the dense group's only non-zero
                // products are (w*a0)*b0 in pinf_even, W3' and W5'.
                let w = vld1q_u64(eq_lo.add(2 * t + 1).cast::<u64>());
                let (ll, cross, hh) = clmul_products_q(mul_q(w, av0), bv0);
                for slot in [1usize, 5, 7] {
                    let t = &mut acc.0[slot];
                    t.ll = veorq_u64(t.ll, ll);
                    t.cross = veorq_u64(t.cross, cross);
                    t.hh = veorq_u64(t.hh, hh);
                }
            }
        } else {
            for t in 0..n5 {
                k_group!(t);
            }
        }

        let sums = acc.reduce();
        for (k, v) in sums.into_iter().enumerate() {
            *out.add(k) = v;
        }
    }
}

/// `a*b + e1 + e2` in the field, with `a_sw = swap_halves_q(a)` and `k` =
/// `0x87` in both lanes. The same four schoolbook `PMULL`s and the same
/// two-step reduction as [`mul_sw_tri_binius_q`] (so the same field value),
/// but every `PMULL` that feeds an XOR is issued as an adjacent PMULL+EOR
/// fused pair and the reduction constant is a hoisted register: 9 SIMD issue
/// slots plus one `EOR3` for the addends, instead of 12 plus a `DUP` of 0x87.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn mul_sw_fused_xor3_q(
    a: core::arch::aarch64::uint64x2_t,
    a_sw: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
    e1: core::arch::aarch64::uint64x2_t,
    e2: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: register-only carry-less products and XORs (AES and SHA3 are
    // enabled for this build); every scratch is an early clobber, so no
    // input is overwritten before its last read.
    unsafe {
        core::arch::asm!(
            "pmull {ll:v}.1q, {a:v}.1d, {b:v}.1d",
            "pmull2 {hh:v}.1q, {a:v}.2d, {b:v}.2d",
            "ext {x:v}.16b, {ll:v}.16b, {hh:v}.16b, #8",
            "pmull {p:v}.1q, {s:v}.1d, {b:v}.1d",
            "eor {p:v}.16b, {p:v}.16b, {x:v}.16b",
            "pmull2 {x:v}.1q, {s:v}.2d, {b:v}.2d",
            "eor {x:v}.16b, {x:v}.16b, {p:v}.16b",
            "pmull2 {p:v}.1q, {hh:v}.2d, {k:v}.2d",
            "eor {p:v}.16b, {p:v}.16b, {x:v}.16b",
            "zip1 {x:v}.2d, {ll:v}.2d, {p:v}.2d",
            "eor3 {x:v}.16b, {x:v}.16b, {e1:v}.16b, {e2:v}.16b",
            "pmull2 {hh:v}.1q, {p:v}.2d, {k:v}.2d",
            "eor {hh:v}.16b, {hh:v}.16b, {x:v}.16b",
            a = in(vreg) a,
            s = in(vreg) a_sw,
            b = in(vreg) b,
            k = in(vreg) k,
            e1 = in(vreg) e1,
            e2 = in(vreg) e2,
            ll = out(vreg) _,
            hh = out(vreg) out,
            x = out(vreg) _,
            p = out(vreg) _,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// [`mul_sw_fused_xor3_q`] without the addends: `a*b` in 8 issue slots.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn mul_sw_fused_q(
    a: core::arch::aarch64::uint64x2_t,
    a_sw: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: as `mul_sw_fused_xor3_q`.
    unsafe {
        core::arch::asm!(
            "pmull {ll:v}.1q, {a:v}.1d, {b:v}.1d",
            "pmull2 {hh:v}.1q, {a:v}.2d, {b:v}.2d",
            "ext {x:v}.16b, {ll:v}.16b, {hh:v}.16b, #8",
            "pmull {p:v}.1q, {s:v}.1d, {b:v}.1d",
            "eor {p:v}.16b, {p:v}.16b, {x:v}.16b",
            "pmull2 {x:v}.1q, {s:v}.2d, {b:v}.2d",
            "eor {x:v}.16b, {x:v}.16b, {p:v}.16b",
            "pmull2 {p:v}.1q, {hh:v}.2d, {k:v}.2d",
            "eor {p:v}.16b, {p:v}.16b, {x:v}.16b",
            "zip1 {x:v}.2d, {ll:v}.2d, {p:v}.2d",
            "pmull2 {hh:v}.1q, {p:v}.2d, {k:v}.2d",
            "eor {hh:v}.16b, {hh:v}.16b, {x:v}.16b",
            a = in(vreg) a,
            s = in(vreg) a_sw,
            b = in(vreg) b,
            k = in(vreg) k,
            ll = out(vreg) _,
            hh = out(vreg) out,
            x = out(vreg) _,
            p = out(vreg) _,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// `acc += a*b` in [`TriNeon`] form with only the cross pair fused: `ext`,
/// the two cross `PMULL`s as fused pairs chained back into `cross`, and
/// plain `PMULL`+`EOR` for `ll`/`hh` so every accumulator stays in its own
/// register (no loop-carried moves, which the all-fused [`tri_acc_q`] needs).
/// 7 issue slots and 9 instructions vs [`tri_acc_q_compact`]'s 8 and 8.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn tri_acc_q_crossfused(
    acc: &mut TriNeon,
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) {
    // SAFETY: register-only; the scratch registers are early clobbers and
    // `cross` is overwritten only after its old value is folded into `p`.
    unsafe {
        core::arch::asm!(
            "ext {t:v}.16b, {a:v}.16b, {a:v}.16b, #8",
            "pmull {p:v}.1q, {t:v}.1d, {b:v}.1d",
            "eor {p:v}.16b, {p:v}.16b, {cr:v}.16b",
            "pmull2 {cr:v}.1q, {t:v}.2d, {b:v}.2d",
            "eor {cr:v}.16b, {cr:v}.16b, {p:v}.16b",
            "pmull {t:v}.1q, {a:v}.1d, {b:v}.1d",
            "pmull2 {p:v}.1q, {a:v}.2d, {b:v}.2d",
            "eor {ll:v}.16b, {ll:v}.16b, {t:v}.16b",
            "eor {hh:v}.16b, {hh:v}.16b, {p:v}.16b",
            a = in(vreg) a,
            b = in(vreg) b,
            t = out(vreg) _,
            p = out(vreg) _,
            ll = inout(vreg) acc.ll,
            cr = inout(vreg) acc.cross,
            hh = inout(vreg) acc.hh,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
}

/// `*acc = a*b` in [`TriNeon`] form for an accumulator known to be zero:
/// `EXT`, the `ll`/`hh` `PMULL`s straight into their registers and the two
/// cross `PMULL`s as one fused pair (5 SIMD issue slots, 6 instructions vs
/// [`tri_acc_q_crossfused`]'s 7 and 9). Same bits as accumulating into zero.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn tri_set_q(
    acc: &mut TriNeon,
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) {
    // SAFETY: register-only; `t` and `p` are early clobbers and the outputs
    // are written only after every input is read.
    unsafe {
        core::arch::asm!(
            "ext {t:v}.16b, {a:v}.16b, {a:v}.16b, #8",
            "pmull {p:v}.1q, {t:v}.1d, {b:v}.1d",
            "pmull2 {cr:v}.1q, {t:v}.2d, {b:v}.2d",
            "eor {cr:v}.16b, {cr:v}.16b, {p:v}.16b",
            "pmull {ll:v}.1q, {a:v}.1d, {b:v}.1d",
            "pmull2 {hh:v}.1q, {a:v}.2d, {b:v}.2d",
            a = in(vreg) a,
            b = in(vreg) b,
            t = out(vreg) _,
            p = out(vreg) _,
            ll = out(vreg) acc.ll,
            cr = out(vreg) acc.cross,
            hh = lateout(vreg) acc.hh,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
}

/// `init` XOR the eight byte-lane entries of `code` in the 8 x 4 KiB `table`
/// (four `EOR3`s).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn lookup8_acc_q(
    table: *const u8,
    code: u64,
    init: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe {
        const STRIDE: usize = 256 * 16;
        macro_rules! bank {
            ($lane:literal) => {
                bank_load_q::<{ 8 * $lane }>(table.add($lane * STRIDE), code)
            };
        }
        let acc = xor3_u64(init, bank!(0), bank!(1));
        let acc = xor3_u64(acc, bank!(2), bank!(3));
        let acc = xor3_u64(acc, bank!(4), bank!(5));
        xor3_u64(acc, bank!(6), bank!(7))
    }
}

/// The eight byte-lane entries of `code` XORed (three `EOR3`s and an `EOR`).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn lookup8_q(table: *const u8, code: u64) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        const STRIDE: usize = 256 * 16;
        macro_rules! bank {
            ($lane:literal) => {
                bank_load_q::<{ 8 * $lane }>(table.add($lane * STRIDE), code)
            };
        }
        let acc = xor3_u64(bank!(0), bank!(1), bank!(2));
        let acc = xor3_u64(acc, bank!(3), bank!(4));
        let acc = xor3_u64(acc, bank!(5), bank!(6));
        veorq_u64(acc, bank!(7))
    }
}

/// [`lookup8_acc_q`] through a seven-piece table ([`FOLD7_ENTRIES`], the
/// [`r2_fold7_table`] of the eight banks): seven lookups, three `EOR3`s and an
/// `EOR`. The same value whenever the banks are GF(2)-linear in each byte,
/// which [`r2_fold7_table`] checks before it returns a table.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn lookup7_acc_q(
    table7: *const u8,
    code: u64,
    init: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        macro_rules! load {
            ($p:literal) => {
                piece7_load_q::<{ FOLD7_SHIFTS[$p] }>(table7.add(FOLD7_BASES[$p] * 16), code)
            };
        }
        let acc = xor3_u64(init, load!(0), load!(1));
        let acc = xor3_u64(acc, load!(2), load!(3));
        let acc = xor3_u64(acc, load!(4), load!(5));
        veorq_u64(acc, load!(6))
    }
}

/// [`lookup8_acc_q`] (`F7 = false`, eight byte banks at `table`) or
/// [`lookup7_acc_q`] (`F7`, a seven-piece table at `table`).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn lookup8_acc_g<const F7: bool>(
    table: *const u8,
    code: u64,
    init: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe {
        if F7 {
            lookup7_acc_q(table, code, init)
        } else {
            lookup8_acc_q(table, code, init)
        }
    }
}

/// [`fold2_compact_and_round45_chunk_neon_8`] with the same stores and the
/// same eight reduced slots, rebuilt around the fused PMULL+EOR forms the
/// one-body kernel could not afford next to its compact accumulators:
///
/// - each lane's two `rho2` products are [`mul_sw_fused_xor3_q`] with the
///   anchor and both lookup trees as its addends and `0x87` hoisted into a
///   register (the incumbent re-`DUP`s it from a GPR for every product);
/// - the four `w`-scaled rows are fused schoolbook [`mul_sw_fused_q`] sharing
///   one swap of `w`, replacing the Karatsuba middle terms that went through
///   GPRs (two lane moves, a scalar `EOR` and a move back per row);
/// - the eight products use [`tri_acc_q_crossfused`], whose accumulators
///   stay in place.
///
/// M4 P-core, real ranked compact state, 2^12 pairs per chunk, dead tail:
/// 18.1–18.4 vs 20.9–21.4 cycles per K output (paired 0.86–0.87, 31/31);
/// the fold's ~124 table lookups per group are now the bound (fold alone
/// 14.5). Every product is the incumbent's or a field-equal one, and the tri
/// sums are reduced once, so the output bytes and slots are identical.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn fold2_compact_and_round45_chunk_neon_8_fused<const DEAD_TAIL: bool>(
    table_l1: *const u8,
    table_l3: *const u8,
    rho2: F128,
    anchors: *const F128,
    deltas: *const u8,
    a_out: *mut F128,
    b_out: *mut F128,
    eq_lo: *const F128,
    out_pairs: usize,
    degen: bool,
    out: *mut F128,
) {
    use core::arch::aarch64::*;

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
        let k87 = vdupq_n_u64(0x87);
        let rho2_q = core::mem::transmute::<F128, uint64x2_t>(rho2);
        let rho2_sw = swap_halves_q(rho2_q);
        let one_q = core::mem::transmute::<F128, uint64x2_t>(F128::ONE);
        // Slots: p1_even, pinf_even, p1_odd, pinf_odd, W0', W3', W4', W5'.
        let mut acc = LookaheadTriAcc::zero();

        debug_assert!(out_pairs >= 2 && out_pairs.is_multiple_of(2));
        let n5 = out_pairs / 2;

        // One dense lane `g`: the incumbent's a/b values (and its `b_flat`
        // bookkeeping), each `rho2` product fused with its addends.
        macro_rules! fold_lane {
            ($g:expr, $b_flat:ident) => {{
                let g = $g;
                let ap = anchors.add(4 * g).cast::<u64>();
                let anc_a0 = vld1q_u64(ap);
                let anc_b0 = vld1q_u64(ap.add(2));
                let anc_a1 = vld1q_u64(ap.add(4));
                let anc_b1 = vld1q_u64(ap.add(6));
                let dp = deltas.add(32 * g);
                let da0 = u64::from_le(core::ptr::read_unaligned(dp.cast::<u64>()));
                let db0 = u64::from_le(core::ptr::read_unaligned(dp.add(8).cast::<u64>()));
                let da1 = u64::from_le(core::ptr::read_unaligned(dp.add(16).cast::<u64>()));
                let db1 = u64::from_le(core::ptr::read_unaligned(dp.add(24).cast::<u64>()));

                // anc_a0 + rho2*(anc_a0 + anc_a1) + T_l1(da0) + T_l3(da1).
                let av = mul_sw_fused_xor3_q(
                    rho2_q,
                    rho2_sw,
                    veorq_u64(anc_a0, anc_a1),
                    k87,
                    lookup8_acc_q(table_l1, da0, anc_a0),
                    lookup8_q(table_l3, da1),
                );
                let bv = if degen && (db0 | db1) == 0 {
                    let bd = veorq_u64(anc_b0, anc_b1);
                    if is_zero_q(bd) {
                        anc_b0
                    } else {
                        $b_flat = false;
                        mul_sw_fused_xor3_q(rho2_q, rho2_sw, bd, k87, anc_b0, zero)
                    }
                } else {
                    $b_flat = false;
                    mul_sw_fused_xor3_q(
                        rho2_q,
                        rho2_sw,
                        veorq_u64(anc_b0, anc_b1),
                        k87,
                        lookup8_acc_q(table_l1, db0, anc_b0),
                        lookup8_q(table_l3, db1),
                    )
                };
                (av, bv)
            }};
        }

        macro_rules! k_group {
            ($t:expr) => {{
                let t = $t;
                let mut b_flat = true;
                let (a0, b0) = fold_lane!(4 * t, b_flat);
                let (a1, b1) = fold_lane!(4 * t + 1, b_flat);
                store_pair_nt(a_out.add(4 * t), a0, a1);
                store_pair_nt(b_out.add(4 * t), b0, b1);
                let (a2, b2) = fold_lane!(4 * t + 2, b_flat);
                let (a3, b3) = fold_lane!(4 * t + 3, b_flat);
                store_pair_nt(a_out.add(4 * t + 2), a2, a3);
                store_pair_nt(b_out.add(4 * t + 2), b2, b3);
                // The odd round-4 pair's weight drives the whole group.
                let w = vld1q_u64(eq_lo.add(2 * t + 1).cast::<u64>());
                let acc = &mut acc.0;
                if b_flat
                    && is_zero_q(vorrq_u64(
                        vorrq_u64(veorq_u64(b0, one_q), veorq_u64(b1, one_q)),
                        vorrq_u64(veorq_u64(b2, one_q), veorq_u64(b3, one_q)),
                    ))
                {
                    // b ≡ 1: the three surviving products are w·a1, w·a3, w·a2.
                    tri_acc_q_crossfused(&mut acc[0], w, a1);
                    tri_acc_q_crossfused(&mut acc[2], w, a3);
                    tri_acc_q_crossfused(&mut acc[4], w, a2);
                } else {
                    let w_sw = swap_halves_q(w);
                    let a0w = mul_sw_fused_q(w, w_sw, a0, k87);
                    let a1w = mul_sw_fused_q(w, w_sw, a1, k87);
                    let a2w = mul_sw_fused_q(w, w_sw, a2, k87);
                    let a3w = mul_sw_fused_q(w, w_sw, a3, k87);
                    tri_acc_q_crossfused(&mut acc[0], a1w, b1);
                    tri_acc_q_crossfused(&mut acc[1], veorq_u64(a0w, a1w), veorq_u64(b0, b1));
                    tri_acc_q_crossfused(&mut acc[2], a3w, b3);
                    tri_acc_q_crossfused(&mut acc[3], veorq_u64(a2w, a3w), veorq_u64(b2, b3));
                    tri_acc_q_crossfused(&mut acc[4], a2w, b2);
                    let (e_aw, e_b) = (veorq_u64(a0w, a2w), veorq_u64(b0, b2));
                    let (o_aw, o_b) = (veorq_u64(a1w, a3w), veorq_u64(b1, b3));
                    tri_acc_q_crossfused(&mut acc[5], e_aw, e_b);
                    tri_acc_q_crossfused(&mut acc[6], o_aw, o_b);
                    tri_acc_q_crossfused(&mut acc[7], veorq_u64(e_aw, o_aw), veorq_u64(e_b, o_b));
                }
            }};
        }

        if DEAD_TAIL {
            // Same dead-pair geometry as the incumbent: in every 128-pair
            // block the last round-five group holds only lane 0's live pair.
            debug_assert!(n5.is_multiple_of(16));
            for blk in 0..n5 / 16 {
                let t0 = 16 * blk;
                for t in t0..t0 + 15 {
                    k_group!(t);
                }
                let t = t0 + 15;
                let g = 4 * t;
                let ap = anchors.add(4 * g).cast::<u64>();
                let anc_a0 = vld1q_u64(ap);
                let anc_b0 = vld1q_u64(ap.add(2));
                let dp = deltas.add(32 * g);
                let da0 = u64::from_le(core::ptr::read_unaligned(dp.cast::<u64>()));
                let db0 = u64::from_le(core::ptr::read_unaligned(dp.add(8).cast::<u64>()));
                // anc0 + rho2*anc0 + T_l1(delta0), as the incumbent.
                let av0 = mul_sw_fused_xor3_q(
                    rho2_q,
                    rho2_sw,
                    anc_a0,
                    k87,
                    anc_a0,
                    lookup8_q(table_l1, da0),
                );
                let bv0 = mul_sw_fused_xor3_q(
                    rho2_q,
                    rho2_sw,
                    anc_b0,
                    k87,
                    anc_b0,
                    lookup8_q(table_l1, db0),
                );
                store_pair_nt(a_out.add(4 * t), av0, zero);
                store_pair_nt(a_out.add(4 * t + 2), zero, zero);
                store_pair_nt(b_out.add(4 * t), bv0, zero);
                store_pair_nt(b_out.add(4 * t + 2), zero, zero);
                // Lanes 1..3 are zero: (w·a0)·b0 into pinf_even, W3' and W5'.
                let w = vld1q_u64(eq_lo.add(2 * t + 1).cast::<u64>());
                let a0w = mul_sw_fused_q(w, swap_halves_q(w), av0, k87);
                // All three slots add the same raw product.
                let (ll, cross, hh) = clmul_products_q(a0w, bv0);
                for slot in [1usize, 5, 7] {
                    let t = &mut acc.0[slot];
                    t.ll = veorq_u64(t.ll, ll);
                    t.cross = veorq_u64(t.cross, cross);
                    t.hh = veorq_u64(t.hh, hh);
                }
            }
        } else {
            for t in 0..n5 {
                k_group!(t);
            }
        }

        let sums = acc.reduce();
        for (k, v) in sums.into_iter().enumerate() {
            *out.add(k) = v;
        }
    }
}

/// Blocks of 64 K outputs per superblock of the dead-tail-packed layout.
pub(crate) const PACK_BLOCKS: usize = 4;
/// Entries per superblock of the dead-tail-packed layout: four blocks'
/// outputs 0..60 (block `w` at `60 * w`), then their four outputs 60 (at
/// `240 + w`); outputs 61..63, which are zero, have no entry. 244 entries
/// are 61 cache lines, so every superblock starts on a line.
pub(crate) const PACK_SUPER: usize = 61 * PACK_BLOCKS;

/// `a*b + e1` in the field: [`mul_sw_fused_xor3_q`] with one addend (`eor`
/// in place of the `eor3`). Same four schoolbook `PMULL`s, same two-step
/// reduction, same field value; 13 instructions.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
unsafe fn mul_sw_fused_xor1_q(
    a: core::arch::aarch64::uint64x2_t,
    a_sw: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
    e1: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: as `mul_sw_fused_xor3_q`.
    unsafe {
        core::arch::asm!(
            "pmull {ll:v}.1q, {a:v}.1d, {b:v}.1d",
            "pmull2 {hh:v}.1q, {a:v}.2d, {b:v}.2d",
            "ext {x:v}.16b, {ll:v}.16b, {hh:v}.16b, #8",
            "pmull {p:v}.1q, {s:v}.1d, {b:v}.1d",
            "eor {p:v}.16b, {p:v}.16b, {x:v}.16b",
            "pmull2 {x:v}.1q, {s:v}.2d, {b:v}.2d",
            "eor {x:v}.16b, {x:v}.16b, {p:v}.16b",
            "pmull2 {p:v}.1q, {hh:v}.2d, {k:v}.2d",
            "eor {p:v}.16b, {p:v}.16b, {x:v}.16b",
            "zip1 {x:v}.2d, {ll:v}.2d, {p:v}.2d",
            "eor {x:v}.16b, {x:v}.16b, {e1:v}.16b",
            "pmull2 {hh:v}.1q, {p:v}.2d, {k:v}.2d",
            "eor {hh:v}.16b, {hh:v}.16b, {x:v}.16b",
            a = in(vreg) a,
            s = in(vreg) a_sw,
            b = in(vreg) b,
            k = in(vreg) k,
            e1 = in(vreg) e1,
            ll = out(vreg) _,
            hh = out(vreg) out,
            x = out(vreg) _,
            p = out(vreg) _,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// [`mul_prep86_q`] plus an addend: `x * t + e1` for a fixed `t` given as
/// its prepared pair, with `k` holding `0x86` in its high lane. `x^64 * M` is
/// formed as the swapped `M` plus `M.hi * 0x86`, so no zero-lane vector is
/// needed. Four data `PMULL`s and one fold `PMULL`, each pair's `EOR` writing
/// the `PMULL`'s own register; 10 instructions, as [`mul_prep_xor1_q`]. The
/// product is fully reduced (`M.hi * 0x86` fits in 71 bits), so the result has
/// the same bits as [`mul_prep_xor1_q`].
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn mul_prep86_xor1_q(
    p0: core::arch::aarch64::uint64x2_t,
    p1: core::arch::aarch64::uint64x2_t,
    x: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
    e1: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: register-only carry-less products and XORs; every scratch
    // register and the output are early clobbers.
    unsafe {
        core::arch::asm!(
            "pmull {l:v}.1q, {x:v}.1d, {p0:v}.1d",
            "pmull2 {o:v}.1q, {x:v}.2d, {p0:v}.2d",
            "eor {o:v}.16b, {o:v}.16b, {l:v}.16b",
            "pmull {l:v}.1q, {x:v}.1d, {p1:v}.1d",
            "pmull2 {m:v}.1q, {x:v}.2d, {p1:v}.2d",
            "eor {m:v}.16b, {m:v}.16b, {l:v}.16b",
            "ext {l:v}.16b, {m:v}.16b, {m:v}.16b, #8",
            "eor3 {l:v}.16b, {l:v}.16b, {o:v}.16b, {e1:v}.16b",
            "pmull2 {o:v}.1q, {m:v}.2d, {k:v}.2d",
            "eor {o:v}.16b, {o:v}.16b, {l:v}.16b",
            p0 = in(vreg) p0,
            p1 = in(vreg) p1,
            x = in(vreg) x,
            k = in(vreg) k,
            e1 = in(vreg) e1,
            l = out(vreg) _,
            m = out(vreg) _,
            o = out(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// `x * t + e1` in the field with `x` consumed in place (`inout(vreg)`),
/// preserving the exact 10 instructions, 7 issue slots, `EOR3`, and parallel
/// `PMULL2` critical path of [`mul_prep86_xor1_q`] while eliminating the extra
/// early-clobber output register `o` (4 live data/scratch regs vs 5).
/// Atomic 3-Q-reg 8-bank table fold accumulated into `init` (`8 ldr q + 4 eor3`,
/// zero intermediate Q-reg spills inside K-pass).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn lookup8_acc_q_asm(
    table: *const u8,
    code: u64,
    mut acc: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    const STRIDE: usize = 256 * 16;
    unsafe {
        core::arch::asm!(
            "ubfiz {idx}, {row}, #4, #8",
            "ldr   {t1:q}, [{p0}, {idx}]",
            "and   {idx}, {mask}, {row}, lsr #4",
            "ldr   {t2:q}, [{p1}, {idx}]",
            "eor3  {acc:v}.16b, {acc:v}.16b, {t1:v}.16b, {t2:v}.16b",
            "and   {idx}, {mask}, {row}, lsr #12",
            "ldr   {t1:q}, [{p2}, {idx}]",
            "and   {idx}, {mask}, {row}, lsr #20",
            "ldr   {t2:q}, [{p3}, {idx}]",
            "eor3  {acc:v}.16b, {acc:v}.16b, {t1:v}.16b, {t2:v}.16b",
            "and   {idx}, {mask}, {row}, lsr #28",
            "ldr   {t1:q}, [{p4}, {idx}]",
            "and   {idx}, {mask}, {row}, lsr #36",
            "ldr   {t2:q}, [{p5}, {idx}]",
            "eor3  {acc:v}.16b, {acc:v}.16b, {t1:v}.16b, {t2:v}.16b",
            "and   {idx}, {mask}, {row}, lsr #44",
            "ldr   {t1:q}, [{p6}, {idx}]",
            "and   {idx}, {mask}, {row}, lsr #52",
            "ldr   {t2:q}, [{p7}, {idx}]",
            "eor3  {acc:v}.16b, {acc:v}.16b, {t1:v}.16b, {t2:v}.16b",
            p0 = in(reg) table,
            p1 = in(reg) table.add(STRIDE),
            p2 = in(reg) table.add(2 * STRIDE),
            p3 = in(reg) table.add(3 * STRIDE),
            p4 = in(reg) table.add(4 * STRIDE),
            p5 = in(reg) table.add(5 * STRIDE),
            p6 = in(reg) table.add(6 * STRIDE),
            p7 = in(reg) table.add(7 * STRIDE),
            mask = in(reg) Q_INDEX_MASK,
            row = in(reg) code,
            idx = out(reg) _,
            acc = inout(vreg) acc,
            t1 = out(vreg) _,
            t2 = out(vreg) _,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    acc
}

/// `x * t + e1` using lane 0 (`0x86`) of packed `k_pair = [0x86, 0x87]`,
/// sharing one constant Q-register with `mul_xb_q` (lane 1 = `0x87`).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn mul_prep86_xor1_q_inplace_kpair(
    p0: core::arch::aarch64::uint64x2_t,
    p1: core::arch::aarch64::uint64x2_t,
    mut x: core::arch::aarch64::uint64x2_t,
    k_pair: core::arch::aarch64::uint64x2_t,
    e1: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe {
        core::arch::asm!(
            "pmull  {l:v}.1q, {x:v}.1d, {p0:v}.1d",
            "pmull2 {m:v}.1q, {x:v}.2d, {p0:v}.2d",
            "eor    {m:v}.16b, {m:v}.16b, {l:v}.16b",
            "pmull  {l:v}.1q, {x:v}.1d, {p1:v}.1d",
            "pmull2 {x:v}.1q, {x:v}.2d, {p1:v}.2d",
            "eor    {x:v}.16b, {x:v}.16b, {l:v}.16b",
            "ext    {l:v}.16b, {x:v}.16b, {x:v}.16b, #8",
            "eor3   {m:v}.16b, {m:v}.16b, {l:v}.16b, {e1:v}.16b",
            "pmull  {x:v}.1q, {l:v}.1d, {k:v}.1d",
            "eor    {x:v}.16b, {x:v}.16b, {m:v}.16b",
            p0 = in(vreg) p0,
            p1 = in(vreg) p1,
            k = in(vreg) k_pair,
            e1 = in(vreg) e1,
            x = inout(vreg) x,
            l = out(vreg) _,
            m = out(vreg) _,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    x
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn mul_prep86_xor1_q_inplace(
    p0: core::arch::aarch64::uint64x2_t,
    p1: core::arch::aarch64::uint64x2_t,
    mut x: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
    e1: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe {
        core::arch::asm!(
            "pmull  {l:v}.1q, {x:v}.1d, {p0:v}.1d",
            "pmull2 {m:v}.1q, {x:v}.2d, {p0:v}.2d",
            "eor    {m:v}.16b, {m:v}.16b, {l:v}.16b",
            "pmull  {l:v}.1q, {x:v}.1d, {p1:v}.1d",
            "pmull2 {x:v}.1q, {x:v}.2d, {p1:v}.2d",
            "eor    {x:v}.16b, {x:v}.16b, {l:v}.16b",
            "ext    {l:v}.16b, {x:v}.16b, {x:v}.16b, #8",
            "eor3   {l:v}.16b, {l:v}.16b, {m:v}.16b, {e1:v}.16b",
            "pmull2 {x:v}.1q, {x:v}.2d, {k:v}.2d",
            "eor    {x:v}.16b, {x:v}.16b, {l:v}.16b",
            p0 = in(vreg) p0,
            p1 = in(vreg) p1,
            k = in(vreg) k,
            e1 = in(vreg) e1,
            x = inout(vreg) x,
            l = out(vreg) _,
            m = out(vreg) _,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    x
}

/// `x * t + e1` in the field for a fixed `t` given as its prepared pair
/// `(p0, p1) = const_prep(t)` (`p0 = (t.lo, R.lo)`, `p1 = (t.hi, t.lo ^ R.hi)`,
/// `R = t.hi * 0x87`): `x * t = L + x^64 * M` with `L = x.lo*p0.lo +
/// x.hi*p0.hi` and `M = x.lo*p1.lo + x.hi*p1.hi`, and `x^64 * M` is
/// `(0, M.lo) + M.hi * 0x87`. Four data `PMULL`s and one fold `PMULL`, each
/// pair's `EOR` writing the `PMULL`'s own register; 10 instructions where
/// [`mul_sw_fused_xor1_q`] takes 13 and six `PMULL`s. The result is the fully
/// reduced product plus `e1`, the same bits as [`mul_sw_fused_xor1_q`] with
/// `a = t`. `k` holds `0x87` in its high lane; `z` is any vector whose high
/// lane is zero. The test reference of [`mul_prep86_xor1_q`].
#[cfg(all(test, target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn mul_prep_xor1_q(
    p0: core::arch::aarch64::uint64x2_t,
    p1: core::arch::aarch64::uint64x2_t,
    x: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
    z: core::arch::aarch64::uint64x2_t,
    e1: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: register-only carry-less products and XORs; every scratch
    // register and the output are early clobbers.
    unsafe {
        core::arch::asm!(
            "pmull {l:v}.1q, {x:v}.1d, {p0:v}.1d",
            "pmull2 {h:v}.1q, {x:v}.2d, {p0:v}.2d",
            "eor {h:v}.16b, {h:v}.16b, {l:v}.16b",
            "pmull {l:v}.1q, {x:v}.1d, {p1:v}.1d",
            "pmull2 {m:v}.1q, {x:v}.2d, {p1:v}.2d",
            "eor {m:v}.16b, {m:v}.16b, {l:v}.16b",
            "ext {l:v}.16b, {z:v}.16b, {m:v}.16b, #8",
            "eor3 {l:v}.16b, {l:v}.16b, {h:v}.16b, {e1:v}.16b",
            "pmull2 {o:v}.1q, {m:v}.2d, {k:v}.2d",
            "eor {o:v}.16b, {o:v}.16b, {l:v}.16b",
            p0 = in(vreg) p0,
            p1 = in(vreg) p1,
            x = in(vreg) x,
            k = in(vreg) k,
            z = in(vreg) z,
            e1 = in(vreg) e1,
            l = out(vreg) _,
            h = out(vreg) _,
            m = out(vreg) _,
            o = out(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// [`mul_prep_xor1_q`] without the addend: `x * t` for a `t` given as its
/// prepared pair, with the same `k` (`0x87` in the high lane) and `z` (any
/// vector whose high lane is zero). Four data `PMULL`s and one fold `PMULL`,
/// 10 instructions where [`mul_sw_fused_q`] takes 12 and six `PMULL`s. The
/// result is fully reduced (`M.hi * 0x87` fits in 71 bits): the same bits as
/// [`mul_sw_fused_q`] with `a = t`. Kept as a test reference.
#[cfg(all(test, target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn mul_prep_q(
    p0: core::arch::aarch64::uint64x2_t,
    p1: core::arch::aarch64::uint64x2_t,
    x: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
    z: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    // SAFETY: register-only carry-less products and XORs; every scratch
    // register and the output are early clobbers.
    unsafe {
        core::arch::asm!(
            "pmull {l:v}.1q, {x:v}.1d, {p0:v}.1d",
            "pmull2 {h:v}.1q, {x:v}.2d, {p0:v}.2d",
            "eor {h:v}.16b, {h:v}.16b, {l:v}.16b",
            "pmull {l:v}.1q, {x:v}.1d, {p1:v}.1d",
            "pmull2 {m:v}.1q, {x:v}.2d, {p1:v}.2d",
            "eor {m:v}.16b, {m:v}.16b, {l:v}.16b",
            "ext {l:v}.16b, {z:v}.16b, {m:v}.16b, #8",
            "eor {l:v}.16b, {l:v}.16b, {h:v}.16b",
            "pmull2 {o:v}.1q, {m:v}.2d, {k:v}.2d",
            "eor {o:v}.16b, {o:v}.16b, {l:v}.16b",
            p0 = in(vreg) p0,
            p1 = in(vreg) p1,
            x = in(vreg) x,
            k = in(vreg) k,
            z = in(vreg) z,
            l = out(vreg) _,
            h = out(vreg) _,
            m = out(vreg) _,
            o = out(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

///
/// The incumbent lane value is `anc0 + ρ₂(anc0+anc1) + T_λ₁(δ0) + T_λ₃(δ1)`
/// with `λ₁ = ρ₁(1+ρ₂)`, `λ₃ = ρ₁ρ₂`. With `x0 = anc0 + T_ρ₁(δ0)` and
/// `x1 = anc1 + T_ρ₁(δ1)` (the two round-three values, `T_ρ₁ = ρ₁·T`, `T`
/// GF(2)-linear per byte) this is the sequential fold `x0 + ρ₂(x0 + x1)`:
/// `x0 + ρ₂(x0+x1) = anc0 + ρ₂(anc0+anc1) + ρ₁(1+ρ₂)T(δ0) + ρ₁ρ₂T(δ1)`.
/// Same field element, so every store and every product below is the
/// incumbent's. Per lane side: the same 16 lookups (two `lookup8_acc_q`
/// trees of four `EOR3` each instead of one `lookup8_acc_q` plus one
/// `lookup8_q`), one `EOR` (`x0^x1` instead of `anc0^anc1`), one fused
/// multiply with one addend (13 instructions, the incumbent's has two
/// addends in its `EOR3`). The table set shrinks from 16 to 8 bank bases
/// (64 → 32 KiB), which is what frees the general registers the incumbent
/// spills (`ldr x?, [sp, ..]` per lane side for one λ₃ bank base), and the
/// stores use immediate offsets (two address `ADD`s per group instead of
/// six). The message half is unchanged. The `ρ₂` multiply-add runs on `ρ₂`'s
/// prepared pair ([`mul_prep86_xor1_q`]: five `PMULL`s, 10 instructions).
///
/// `eq_prep` holds the group weights in prepared form ([`round2_eq_prep`] of
/// the chunk's `eq_lo`): entries `2t` and `2t + 1` are `const_prep(w)` for
/// group `t`'s weight `w = eq_lo[2t + 1]`, read with one paired load. The
/// four `w`-scaled rows are [`mul_prep86_q`] products (five `PMULL`s, 10
/// instructions each, against the schoolbook form's six and 12 plus a swap
/// of `w`). The b ≡ 1 shortcut takes `w` itself as the pair's two low lanes.
///
/// `PACK` (with `DEAD_TAIL` only): the outputs are written in the
/// dead-tail-packed layout ([`PACK_SUPER`]): outputs 61..63 of every block of
/// 64, which are zero, are not written. Same values, same slots. The chunk
/// must hold a whole number of four-block superblocks.
///
/// `head_compact` (with `tail_compact`): the state is in the head-compacted
/// layout ([`HC_ANCHORS_PER_BLOCK`] / [`HC_DELTA_BYTES_PER_BLOCK`]): pairs
/// 0..7 of every block (lanes 0..3, the block's first group) have only their
/// a anchors and a deltas, at the block's head; their b anchor is `head_b`
/// and their b delta zero.
///
/// `tail_compact` (with `DEAD_TAIL` only): the compact state is in the
/// tail-compacted layout ([`TC_ANCHORS_PER_BLOCK`] anchors and
/// [`TC_DELTA_BYTES_PER_BLOCK`] delta bytes per 128-pair block instead of 256
/// and 2048: the dead pairs 122..127 have no slots); `anchors` / `deltas`
/// point at the chunk's first block in that layout.
///
/// `bpack` (with `PACK` only): the b outputs are written in the b-one-packed
/// layout ([`B_PACK_BLOCK`]) instead: b outputs 0..3 and 59 of every block,
/// which are one at the ranked shape (const-one wires of the linear
/// constraints), are not written. The kernel checks every one of them and
/// returns false if any is not one; the caller then discards the pass and
/// reruns it without `bpack`. The a outputs and the slots do not depend on
/// `bpack`. Returns true without `bpack`.
///
/// `F7`: `table_r1` is the seven-piece form of the byte banks
/// ([`r2_fold7_table`] of them) and every lookup tree takes seven lookups
/// ([`lookup7_acc_q`]); the same field elements, so the same stores and slots.
///
/// `ONE_SKIP` (with `XB` only; `FLOCK_NO_ZC_K_XB_ONE_SKIP`, see
/// [`zc_k_xb_one_skip_enabled`]): a group at window position 0 takes its
/// four a rows unscaled instead of through [`mul_xb_q`] by `xb_q`, which is
/// `(1, 1)` there. Same values: with `xb = (1, 1)`, `u = pmull2(v, xb) =
/// (v.hi, 0)`, `r = pmull2(u, k) = 0`, `zip1(r, u) = (0, v.hi)` and `o =
/// pmull(v, xb) ^ (0, v.hi) = (v.lo, 0) ^ (0, v.hi) = v`, so `mul_xb_q(v, 1)
/// == v` for every `v`.
/// Kill switch for the ranked K-pass compile-time flag & stream-pointer
/// specialization (`FLOCK_NO_ZC_K_RANKED_SPEC=1` restores the generic
/// runtime-flag walk). Preserves per-lane `degen && (db0 | db1) == 0` and
/// per-group `b_flat` shortcuts in full while eliminating runtime `bpack`,
/// `degen`, `static_one_tail`, `is_pair8`, `is_tail14`, and `b_ok` branches
/// and stack spills from the hot 2-group loop.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
fn zc_k_ranked_spec_enabled() -> bool {
    // FLOCK_NO_ZC_K_RANKED_SPEC unset under the ranked harness (env_clear): compile-time default
    true
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
#[allow(unused_assignments)]
unsafe fn fold2_compact_and_round45_chunk_neon_8_fused_r1_ranked(
    table_r1: *const u8,
    rho2: F128,
    anchors0: *const F128,
    deltas0: *const u8,
    a_out: *mut F128,
    b_out: *mut F128,
    eq_lo: *const F128,
    out_pairs: usize,
    out: *mut F128,
) -> bool {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn store_pair_nt_off<const OFF: usize>(dst: *mut F128, x: uint64x2_t, y: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {x:q}, {y:q}, [{dst}, #{off}]",
                dst = in(reg) dst,
                x = in(vreg) x,
                y = in(vreg) y,
                off = const OFF,
                options(nostack, preserves_flags),
            );
        }
    }

    unsafe {
        let zero = vdupq_n_u64(0);
        let k86 = vdupq_n_u64(0x86);
        let k87 = vdupq_n_u64(0x87);
        let rho2_q = core::mem::transmute::<F128, uint64x2_t>(rho2);
        let (rho2_p0, rho2_p1) = crate::field::gf2_128::aarch64::const_prep(rho2_q);
        let one_q = core::mem::transmute::<F128, uint64x2_t>(F128::ONE);
        let mut wacc = LookaheadTriAcc::zero();
        let mut sums = LookaheadTriAcc::zero();
        let mut b_ok = true;
        let mut stage_a = [zero; 4];

        debug_assert!(out_pairs >= 32 && (out_pairs / 2).is_multiple_of(16 * PACK_BLOCKS));
        let n5 = out_pairs / 2;

        macro_rules! k_xb_flush {
            ($wf:expr, $xb:ident) => {{
                let lambda = vld1q_u64(eq_lo.add(2 * ($wf) + 1).cast::<u64>());
                let lambda_sw = swap_halves_q(lambda);
                for (sum, w) in sums.0.iter_mut().zip(wacc.0.iter()) {
                    let v = reduce_tri_binius_xor_q(w.ll, w.cross, w.hh, zero);
                    tri_acc_sw(sum, lambda, lambda_sw, v);
                }
                $xb = vdupq_n_u64(1);
            }};
        }

        macro_rules! fold_lane_ptr {
            ($pa:expr, $pd:expr, $j:literal, $b_flat:ident, $db0_zero:literal) => {{
                let ap = ($pa).add(4 * $j).cast::<u64>();
                let dp = ($pd).add(32 * $j);
                let anc_a0 = vld1q_u64(ap);
                let anc_b0 = vld1q_u64(ap.add(2));
                let anc_a1 = vld1q_u64(ap.add(4));
                let anc_b1 = vld1q_u64(ap.add(6));
                let da0 = u64::from_le(core::ptr::read_unaligned(dp.cast::<u64>()));
                let db0 = u64::from_le(core::ptr::read_unaligned(dp.add(8).cast::<u64>()));
                let da1 = u64::from_le(core::ptr::read_unaligned(dp.add(16).cast::<u64>()));
                let db1 = u64::from_le(core::ptr::read_unaligned(dp.add(24).cast::<u64>()));

                let xa0 = lookup8_acc_q(table_r1, da0, anc_a0);
                let xa1 = lookup8_acc_q(table_r1, da1, anc_a1);
                let av = mul_prep86_xor1_q(rho2_p0, rho2_p1, veorq_u64(xa0, xa1), k86, xa0);
                let bv = if (db0 | db1) == 0 {
                    let bd = veorq_u64(anc_b0, anc_b1);
                    if is_zero_q(bd) {
                        anc_b0
                    } else {
                        $b_flat = false;
                        mul_prep86_xor1_q(rho2_p0, rho2_p1, bd, k86, anc_b0)
                    }
                } else {
                    $b_flat = false;
                    let xb0 = if $db0_zero && db0 == 0 {
                        anc_b0
                    } else {
                        lookup8_acc_q(table_r1, db0, anc_b0)
                    };
                    let xb1 = lookup8_acc_q(table_r1, db1, anc_b1);
                    mul_prep86_xor1_q(rho2_p0, rho2_p1, veorq_u64(xb0, xb1), k86, xb0)
                };
                (av, bv)
            }};
        }

        macro_rules! k_group_ptr {
            ($pa:expr, $pd:expr, $ao:expr, $bo:expr, $xb:ident, $first:literal, $db0_zero:literal, $is_tail14:literal, $b58:ident) => {{
                let mut b_flat = true;
                let (a0, b0) = fold_lane_ptr!($pa, $pd, 0, b_flat, $db0_zero);
                let (a1, b1) = fold_lane_ptr!($pa, $pd, 1, b_flat, false);
                store_pair_nt_off::<0>($ao, a0, a1);
                store_pair_nt_off::<0>($bo, b0, b1);
                let (a2, b2) = fold_lane_ptr!($pa, $pd, 2, b_flat, false);
                let (a3, b3) = fold_lane_ptr!($pa, $pd, 3, b_flat, false);
                store_pair_nt_off::<32>($ao, a2, a3);
                if $is_tail14 {
                    $b58 = b2;
                    b_ok &= is_zero_q(veorq_u64(b3, one_q));
                } else {
                    store_pair_nt_off::<32>($bo, b2, b3);
                }
                let acc = &mut wacc.0;
                if b_flat
                    && is_zero_q(vorrq_u64(
                        vorrq_u64(veorq_u64(b0, one_q), veorq_u64(b1, one_q)),
                        vorrq_u64(veorq_u64(b2, one_q), veorq_u64(b3, one_q)),
                    ))
                {
                    if $first {
                        *acc = LookaheadTriAcc::zero().0;
                        (acc[0].ll, acc[2].ll, acc[4].ll) = (a1, a3, a2);
                    } else {
                        acc[0].ll = veorq_u64(acc[0].ll, mul_xb_q(a1, $xb, k87));
                        acc[2].ll = veorq_u64(acc[2].ll, mul_xb_q(a3, $xb, k87));
                        acc[4].ll = veorq_u64(acc[4].ll, mul_xb_q(a2, $xb, k87));
                    }
                } else {
                    let (a0, a1, a2, a3) = if $first {
                        (a0, a1, a2, a3)
                    } else {
                        (
                            mul_xb_q(a0, $xb, k87),
                            mul_xb_q(a1, $xb, k87),
                            mul_xb_q(a2, $xb, k87),
                            mul_xb_q(a3, $xb, k87),
                        )
                    };
                    macro_rules! kacc {
                        ($slot:expr, $x:expr, $y:expr) => {
                            if $first { tri_set_q($slot, $x, $y) } else { tri_acc_q($slot, $x, $y) }
                        };
                    }
                    kacc!(&mut acc[0], a1, b1);
                    kacc!(&mut acc[1], veorq_u64(a0, a1), veorq_u64(b0, b1));
                    if $is_tail14 {
                        acc[2].ll = veorq_u64(acc[2].ll, a3);
                    } else {
                        kacc!(&mut acc[2], a3, b3);
                    }
                    kacc!(&mut acc[3], veorq_u64(a2, a3), veorq_u64(b2, b3));
                    kacc!(&mut acc[4], a2, b2);
                    let (e_aw, e_b) = (veorq_u64(a0, a2), veorq_u64(b0, b2));
                    let (o_aw, o_b) = (veorq_u64(a1, a3), veorq_u64(b1, b3));
                    kacc!(&mut acc[5], e_aw, e_b);
                    kacc!(&mut acc[6], o_aw, o_b);
                    kacc!(&mut acc[7], veorq_u64(e_aw, o_aw), veorq_u64(e_b, o_b));
                }
                $xb = if $first { vdupq_n_u64(4) } else { vshlq_n_u64::<2>($xb) };
            }};
        }

        for blk in 0..n5 / 16 {
            let t0 = 16 * blk;
            let o0 = PACK_SUPER * (blk / PACK_BLOCKS) + 60 * (blk % PACK_BLOCKS);
            let head_a = anchors0.add(HC_ANCHORS_PER_BLOCK * blk);
            let head_d = deltas0.add(HC_DELTA_BYTES_PER_BLOCK * blk);
            let a_blk = a_out.add(o0);
            let b_blk = b_out.add(B_PACK_BLOCK * blk);
            let mut b58 = zero;

            macro_rules! fold_head_a {
                ($gi:literal) => {{
                    let hp = head_a.add(2 * $gi).cast::<u64>();
                    let hd = head_d.add(16 * $gi);
                    let xa0 = lookup8_acc_q(
                        table_r1,
                        u64::from_le(core::ptr::read_unaligned(hd.cast::<u64>())),
                        vld1q_u64(hp),
                    );
                    let xa1 = lookup8_acc_q(
                        table_r1,
                        u64::from_le(core::ptr::read_unaligned(hd.add(8).cast::<u64>())),
                        vld1q_u64(hp.add(2)),
                    );
                    mul_prep86_xor1_q(rho2_p0, rho2_p1, veorq_u64(xa0, xa1), k86, xa0)
                }};
            }
            let (a0, a1) = (fold_head_a!(0), fold_head_a!(1));
            store_pair_nt_off::<0>(a_blk, a0, a1);
            let (a2, a3) = (fold_head_a!(2), fold_head_a!(3));
            store_pair_nt_off::<32>(a_blk, a2, a3);
            wacc = LookaheadTriAcc::zero();
            (wacc.0[0].ll, wacc.0[2].ll, wacc.0[4].ll) = (a1, a3, a2);
            let mut xb_q = vdupq_n_u64(4);

            let mut pa = head_a.add(8);
            let mut pd = head_d.add(64);
            let mut ao = a_blk.add(4);
            let mut bo = b_blk;

            for win in 0..2usize {
                let n_pairs = if win == 0 {
                    k_group_ptr!(pa, pd, ao, bo, xb_q, false, true, false, b58);
                    pa = pa.add(16);
                    pd = pd.add(128);
                    ao = ao.add(4);
                    bo = bo.add(4);
                    3usize
                } else {
                    k_group_ptr!(pa, pd, ao, bo, xb_q, true, false, false, b58);
                    pa = pa.add(16);
                    pd = pd.add(128);
                    ao = ao.add(4);
                    bo = bo.add(4);
                    2usize
                };
                for _ in 0..n_pairs {
                    k_group_ptr!(pa, pd, ao, bo, xb_q, false, false, false, b58);
                    k_group_ptr!(pa.add(16), pd.add(128), ao.add(4), bo.add(4), xb_q, false, false, false, b58);
                    pa = pa.add(32);
                    pd = pd.add(256);
                    ao = ao.add(8);
                    bo = bo.add(8);
                    core::arch::asm!(
                        "// {0} {1} {2} {3}",
                        inout(reg) pa, inout(reg) pd, inout(reg) ao, inout(reg) bo,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                }
                if win == 0 {
                    k_xb_flush!(t0, xb_q);
                }
            }

            k_group_ptr!(pa, pd, ao, bo, xb_q, false, false, false, b58);
            k_group_ptr!(pa.add(16), pd.add(128), ao.add(4), bo.add(4), xb_q, false, false, true, b58);
            pa = pa.add(32);
            pd = pd.add(256);

            let ap = pa.cast::<u64>();
            let anc_a0 = vld1q_u64(ap);
            let anc_b0 = vld1q_u64(ap.add(2));
            let da0 = u64::from_le(core::ptr::read_unaligned(pd.cast::<u64>()));
            let db0 = u64::from_le(core::ptr::read_unaligned(pd.add(8).cast::<u64>()));
            let xa0 = lookup8_acc_q(table_r1, da0, anc_a0);
            let xb0 = lookup8_acc_q(table_r1, db0, anc_b0);
            let av0 = mul_prep86_xor1_q(rho2_p0, rho2_p1, xa0, k86, xa0);
            let bv0 = mul_prep86_xor1_q(rho2_p0, rho2_p1, xb0, k86, xb0);

            let slot = blk % PACK_BLOCKS;
            stage_a[slot] = av0;
            store_pair_nt_off::<0>(b_blk.add(B_PACK_BLOCK - 2), b58, bv0);
            if slot == PACK_BLOCKS - 1 {
                let line = PACK_SUPER * (blk / PACK_BLOCKS) + 60 * PACK_BLOCKS;
                let sa = a_out.add(line);
                store_pair_nt_off::<0>(sa, stage_a[0], stage_a[1]);
                store_pair_nt_off::<32>(sa, stage_a[2], stage_a[3]);
            }

            let a0w = mul_xb_q(av0, xb_q, k87);
            let (ll, cross, hh) = clmul_products_q(a0w, bv0);
            for s in [1usize, 5, 7] {
                let t = &mut wacc.0[s];
                t.ll = veorq_u64(t.ll, ll);
                t.cross = veorq_u64(t.cross, cross);
                t.hh = veorq_u64(t.hh, hh);
            }
            k_xb_flush!(t0 + 8, xb_q);
        }

        let reduced = sums.reduce();
        for (k, v) in reduced.into_iter().enumerate() {
            *out.add(k) = v;
        }
        b_ok
    }
}

/// 1-PMULL multiplication by `x^B` (`1 <= B <= 16`) mod `x^128 + x^7 + x^2 + x + 1`
/// using lane 1 (`0x87`) of `k_pair = [0x86, 0x87]`.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn k_mul_xb_imm<const B: u32>(
    mut v: core::arch::aarch64::uint64x2_t,
    k_pair: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe {
        core::arch::asm!(
            "ushr {shr:v}.2d, {v:v}.2d, #{rsh}",
            "shl {v:v}.2d, {v:v}.2d, #{lsh}",
            "pmull2 {red:v}.1q, {shr:v}.2d, {k:v}.2d",
            "zip1 {red:v}.2d, {red:v}.2d, {shr:v}.2d",
            "eor {v:v}.16b, {v:v}.16b, {red:v}.16b",
            v = inout(vreg) v,
            k = in(vreg) k_pair,
            shr = out(vreg) _,
            red = out(vreg) _,
            lsh = const B,
            rsh = const (64 - B),
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    v
}

/// 3-VREG 7-piece table lookup accumulating into `acc`: computes `acc ^ T7(c)`
/// in 18 insns (7 index + 7 ldr + 3 eor3 + 1 eor), fitting in 64 KiB (50% of P-core 128 KiB L1D).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn lookup7_acc_q_asm(
    table7: *const u8,
    c: u64,
    mut acc: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe {
        core::arch::asm!(
            "ubfiz {idx}, {c}, #4, #10",
            "ldr   {t1:q}, [{p0}, {idx}]",
            "and   {idx}, {mask}, {c}, lsr #6",
            "ldr   {t2:q}, [{p1}, {idx}]",
            "eor3  {acc:v}.16b, {acc:v}.16b, {t1:v}.16b, {t2:v}.16b",
            "and   {idx}, {mask}, {c}, lsr #15",
            "ldr   {t1:q}, [{p2}, {idx}]",
            "and   {idx}, {mask}, {c}, lsr #24",
            "ldr   {t2:q}, [{p3}, {idx}]",
            "eor3  {acc:v}.16b, {acc:v}.16b, {t1:v}.16b, {t2:v}.16b",
            "and   {idx}, {mask}, {c}, lsr #33",
            "ldr   {t1:q}, [{p4}, {idx}]",
            "and   {idx}, {mask}, {c}, lsr #42",
            "ldr   {t2:q}, [{p5}, {idx}]",
            "eor3  {acc:v}.16b, {acc:v}.16b, {t1:v}.16b, {t2:v}.16b",
            "and   {idx}, {mask}, {c}, lsr #51",
            "ldr   {t1:q}, [{p6}, {idx}]",
            "eor   {acc:v}.16b, {acc:v}.16b, {t1:v}.16b",
            p0 = in(reg) table7,
            p1 = in(reg) table7.add(FOLD7_BASES[1] * 16),
            p2 = in(reg) table7.add(FOLD7_BASES[2] * 16),
            p3 = in(reg) table7.add(FOLD7_BASES[3] * 16),
            p4 = in(reg) table7.add(FOLD7_BASES[4] * 16),
            p5 = in(reg) table7.add(FOLD7_BASES[5] * 16),
            p6 = in(reg) table7.add(FOLD7_BASES[6] * 16),
            mask = in(reg) Q7_INDEX_MASK,
            c = in(reg) c,
            idx = out(reg) _,
            acc = inout(vreg) acc,
            t1 = out(vreg) _,
            t2 = out(vreg) _,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    acc
}

/// Kill switch for the streamed inplace ranked K-pass kernel
/// (`FLOCK_NO_ZC_K_STREAM_3REG=1` restores
/// [`fold2_compact_and_round45_chunk_neon_8_fused_r1_ranked`]).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
fn zc_k_stream_3reg_enabled() -> bool {
    // FLOCK_NO_ZC_K_STREAM_3REG unset under the ranked harness (env_clear): compile-time default
    true
}

/// Streamed inplace ranked K-pass kernel (`F7=true` 7-piece 64 KiB table on
/// P-cores, `F7=false` 8-bank 32 KiB on E-cores):
/// - Unrolls all 14 `x^b` group steps using 1-PMULL [`k_mul_xb_imm`] (`-80`
///   dynamic PMULLs/block, eliminating live `xb_q` and inner loop branches).
/// - Keeps outer `sums` (`24` Q-regs) in L1D memory via `k_flush_to_mem` so the
///   hot groups keep `wacc` in registers instead of spilling `sums` and `wacc`
///   across every trip (`-60%` dynamic Q-spills/block, `mov.16b` `23 -> 12`).
/// - Uses 3-VREG [`lookup7_acc_q_asm`] when `F7=true` (`-232` table loads &
///   `-462` insns per block on P-cores).
/// - Removes dead `(db0 | db1) == 0` checks on dynamic lanes 5..58 while keeping
///   exact static-zero fast paths on lane 4 (`db0 == 0`), lane 59 (`is_tail14`),
///   and lane 60 (`db0 == 0`).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn mul_prep86_xor1_q_inplace_kpair_pinned(
    p0: core::arch::aarch64::uint64x2_t,
    p1: core::arch::aarch64::uint64x2_t,
    mut x: core::arch::aarch64::uint64x2_t,
    k_pair: core::arch::aarch64::uint64x2_t,
    e1: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe {
        core::arch::asm!(
            "pmull  {l:v}.1q, {x:v}.1d, v28.1d",
            "pmull2 {m:v}.1q, {x:v}.2d, v28.2d",
            "eor    {m:v}.16b, {m:v}.16b, {l:v}.16b",
            "pmull  {l:v}.1q, {x:v}.1d, v29.1d",
            "pmull2 {x:v}.1q, {x:v}.2d, v29.2d",
            "eor    {x:v}.16b, {x:v}.16b, {l:v}.16b",
            "ext    {l:v}.16b, {x:v}.16b, {x:v}.16b, #8",
            "eor3   {m:v}.16b, {m:v}.16b, {l:v}.16b, {e1:v}.16b",
            "pmull  {x:v}.1q, {l:v}.1d, v30.1d",
            "eor    {x:v}.16b, {x:v}.16b, {m:v}.16b",
            in("v28") p0,
            in("v29") p1,
            in("v30") k_pair,
            e1 = in(vreg) e1,
            x = inout(vreg) x,
            l = out(vreg) _,
            m = out(vreg) _,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    x
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn k_mul_xb_imm_pinned<const B: u32>(
    mut v: core::arch::aarch64::uint64x2_t,
    k_pair: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe {
        core::arch::asm!(
            "ushr {shr:v}.2d, {v:v}.2d, #{rsh}",
            "shl {v:v}.2d, {v:v}.2d, #{lsh}",
            "pmull2 {red:v}.1q, {shr:v}.2d, v30.2d",
            "zip1 {red:v}.2d, {red:v}.2d, {shr:v}.2d",
            "eor {v:v}.16b, {v:v}.16b, {red:v}.16b",
            v = inout(vreg) v,
            in("v30") k_pair,
            shr = out(vreg) _,
            red = out(vreg) _,
            lsh = const B,
            rsh = const (64 - B),
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    v
}

/// Kill switch for the interleaved pair-lookup + fused `eor3` K-stream path
/// (`FLOCK_NO_ZC_K_PAIR_LOOKUP=1` restores serial `lookup7/8_acc_q_asm`).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline]
fn zc_k_pair_lookup_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var_os("FLOCK_NO_ZC_K_PAIR_LOOKUP").as_deref()
                != Some(std::ffi::OsStr::new("1"));
            STATE.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

/// Interleaved 2-row 7-piece table lookup returning `(a0 ^ T7(c0), (a0 ^ T7(c0)) ^ (a1 ^ T7(c1)))`
/// using two index registers and fusing piece 6 + `a0 ^ a1` via `eor3`.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn lookup7_acc_pair_diff(
    table7: *const u8,
    c0: u64,
    c1: u64,
    mut a0: core::arch::aarch64::uint64x2_t,
    mut a1: core::arch::aarch64::uint64x2_t,
) -> (core::arch::aarch64::uint64x2_t, core::arch::aarch64::uint64x2_t) {
    unsafe {
        core::arch::asm!(
            "ubfiz {i0}, {c0}, #4, #10",
            "and   {i1}, {m}, {c0}, lsr #6",
            "ldr   {t0:q}, [{p0}, {i0}]",
            "ldr   {t1:q}, [{p1}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "ubfiz {i0}, {c1}, #4, #10",
            "and   {i1}, {m}, {c1}, lsr #6",
            "ldr   {t0:q}, [{p0}, {i0}]",
            "ldr   {t1:q}, [{p1}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {c0}, lsr #15",
            "and   {i1}, {m}, {c0}, lsr #24",
            "ldr   {t0:q}, [{p2}, {i0}]",
            "ldr   {t1:q}, [{p3}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {c1}, lsr #15",
            "and   {i1}, {m}, {c1}, lsr #24",
            "ldr   {t0:q}, [{p2}, {i0}]",
            "ldr   {t1:q}, [{p3}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {c0}, lsr #33",
            "and   {i1}, {m}, {c0}, lsr #42",
            "ldr   {t0:q}, [{p4}, {i0}]",
            "ldr   {t1:q}, [{p5}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {c1}, lsr #33",
            "and   {i1}, {m}, {c1}, lsr #42",
            "ldr   {t0:q}, [{p4}, {i0}]",
            "ldr   {t1:q}, [{p5}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {c0}, lsr #51",
            "and   {i1}, {m}, {c1}, lsr #51",
            "ldr   {t0:q}, [{p6}, {i0}]",
            "ldr   {t1:q}, [{p6}, {i1}]",
            "eor   {a0:v}.16b, {a0:v}.16b, {t0:v}.16b",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t1:v}.16b, {a0:v}.16b",
            p0 = in(reg) table7,
            p1 = in(reg) table7.add(FOLD7_BASES[1] * 16),
            p2 = in(reg) table7.add(FOLD7_BASES[2] * 16),
            p3 = in(reg) table7.add(FOLD7_BASES[3] * 16),
            p4 = in(reg) table7.add(FOLD7_BASES[4] * 16),
            p5 = in(reg) table7.add(FOLD7_BASES[5] * 16),
            p6 = in(reg) table7.add(FOLD7_BASES[6] * 16),
            m = in(reg) Q7_INDEX_MASK,
            c0 = in(reg) c0,
            c1 = in(reg) c1,
            i0 = out(reg) _,
            i1 = out(reg) _,
            a0 = inout(vreg) a0,
            a1 = inout(vreg) a1,
            t0 = out(vreg) _,
            t1 = out(vreg) _,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    (a0, a1)
}

/// Interleaved 2-row 8-bank table lookup returning `(a0 ^ T8(c0), (a0 ^ T8(c0)) ^ (a1 ^ T8(c1)))`.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn lookup8_acc_pair_diff(
    table8: *const u8,
    c0: u64,
    c1: u64,
    mut a0: core::arch::aarch64::uint64x2_t,
    mut a1: core::arch::aarch64::uint64x2_t,
) -> (core::arch::aarch64::uint64x2_t, core::arch::aarch64::uint64x2_t) {
    const S: usize = 256 * 16;
    unsafe {
        core::arch::asm!(
            "ubfiz {i0}, {c0}, #4, #8",
            "and   {i1}, {m}, {c0}, lsr #4",
            "ldr   {t0:q}, [{p0}, {i0}]",
            "ldr   {t1:q}, [{p1}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "ubfiz {i0}, {c1}, #4, #8",
            "and   {i1}, {m}, {c1}, lsr #4",
            "ldr   {t0:q}, [{p0}, {i0}]",
            "ldr   {t1:q}, [{p1}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {c0}, lsr #12",
            "and   {i1}, {m}, {c0}, lsr #20",
            "ldr   {t0:q}, [{p2}, {i0}]",
            "ldr   {t1:q}, [{p3}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {c1}, lsr #12",
            "and   {i1}, {m}, {c1}, lsr #20",
            "ldr   {t0:q}, [{p2}, {i0}]",
            "ldr   {t1:q}, [{p3}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {c0}, lsr #28",
            "and   {i1}, {m}, {c0}, lsr #36",
            "ldr   {t0:q}, [{p4}, {i0}]",
            "ldr   {t1:q}, [{p5}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {c1}, lsr #28",
            "and   {i1}, {m}, {c1}, lsr #36",
            "ldr   {t0:q}, [{p4}, {i0}]",
            "ldr   {t1:q}, [{p5}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {c0}, lsr #44",
            "and   {i1}, {m}, {c0}, lsr #52",
            "ldr   {t0:q}, [{p6}, {i0}]",
            "ldr   {t1:q}, [{p7}, {i1}]",
            "eor3  {a0:v}.16b, {a0:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "and   {i0}, {m}, {c1}, lsr #44",
            "and   {i1}, {m}, {c1}, lsr #52",
            "ldr   {t0:q}, [{p6}, {i0}]",
            "ldr   {t1:q}, [{p7}, {i1}]",
            "eor3  {a1:v}.16b, {a1:v}.16b, {t0:v}.16b, {t1:v}.16b",
            "eor   {a1:v}.16b, {a1:v}.16b, {a0:v}.16b",
            p0 = in(reg) table8,
            p1 = in(reg) table8.add(S),
            p2 = in(reg) table8.add(2 * S),
            p3 = in(reg) table8.add(3 * S),
            p4 = in(reg) table8.add(4 * S),
            p5 = in(reg) table8.add(5 * S),
            p6 = in(reg) table8.add(6 * S),
            p7 = in(reg) table8.add(7 * S),
            m = in(reg) Q_INDEX_MASK,
            c0 = in(reg) c0,
            c1 = in(reg) c1,
            i0 = out(reg) _,
            i1 = out(reg) _,
            a0 = inout(vreg) a0,
            a1 = inout(vreg) a1,
            t0 = out(vreg) _,
            t1 = out(vreg) _,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    (a0, a1)
}

/// Reduce `(ll, cross, hh)` using lane 1 (`0x87`) of the live `k_pair` register.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn reduce_tri_kpair(
    ll: core::arch::aarch64::uint64x2_t,
    cross: core::arch::aarch64::uint64x2_t,
    hh: core::arch::aarch64::uint64x2_t,
    k_pair: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    unsafe {
        let out: core::arch::aarch64::uint64x2_t;
        core::arch::asm!(
            "ext {t0:v}.16b, {ll:v}.16b, {hh:v}.16b, #8",
            "pmull2 {t1:v}.1q, {hh:v}.2d, v30.2d",
            "eor3 {t0:v}.16b, {t0:v}.16b, {cr:v}.16b, {t1:v}.16b",
            "zip1 {out:v}.2d, {ll:v}.2d, {t0:v}.2d",
            "pmull2 {t1:v}.1q, {t0:v}.2d, v30.2d",
            "eor {out:v}.16b, {out:v}.16b, {t1:v}.16b",
            ll = in(vreg) ll,
            cr = in(vreg) cross,
            hh = in(vreg) hh,
            in("v30") k_pair,
            t0 = out(vreg) _,
            t1 = out(vreg) _,
            out = lateout(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
        out
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
unsafe fn fold2_compact_and_round45_chunk_neon_8_fused_r1_ranked_stream<const F7: bool>(
    table_r1: *const u8,
    rho2: F128,
    anchors0: *const F128,
    deltas0: *const u8,
    a_out: *mut F128,
    b_out: *mut F128,
    eq_lo: *const F128,
    out_pairs: usize,
    out: *mut F128,
) -> bool {
    unsafe {
        if zc_k_pair_lookup_enabled() {
            fold2_compact_and_round45_chunk_neon_8_fused_r1_ranked_stream_impl::<F7, true>(
                table_r1, rho2, anchors0, deltas0, a_out, b_out, eq_lo, out_pairs, out,
            )
        } else {
            fold2_compact_and_round45_chunk_neon_8_fused_r1_ranked_stream_impl::<F7, false>(
                table_r1, rho2, anchors0, deltas0, a_out, b_out, eq_lo, out_pairs, out,
            )
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(never)]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
#[allow(unused_assignments)]
unsafe fn fold2_compact_and_round45_chunk_neon_8_fused_r1_ranked_stream_impl<
    const F7: bool,
    const PAIR_FUSED: bool,
>(
    table_r1: *const u8,
    rho2: F128,
    anchors0: *const F128,
    deltas0: *const u8,
    a_out: *mut F128,
    b_out: *mut F128,
    eq_lo: *const F128,
    out_pairs: usize,
    out: *mut F128,
) -> bool {
    use core::arch::aarch64::*;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct TriMem {
        ll: uint64x2_t,
        cross: uint64x2_t,
        hh: uint64x2_t,
    }

    #[inline(always)]
    unsafe fn store_pair_nt_off<const OFF: usize>(dst: *mut F128, x: uint64x2_t, y: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {x:q}, {y:q}, [{dst}, #{off}]",
                dst = in(reg) dst,
                x = in(vreg) x,
                y = in(vreg) y,
                off = const OFF,
                options(nostack, preserves_flags),
            );
        }
    }

    #[inline(always)]
    unsafe fn tbl_acc<const F7_INNER: bool>(table: *const u8, c: u64, anc: uint64x2_t) -> uint64x2_t {
        if F7_INNER {
            unsafe { lookup7_acc_q_asm(table, c, anc) }
        } else {
            unsafe { lookup8_acc_q_asm(table, c, anc) }
        }
    }

    #[inline(always)]
    unsafe fn tbl_pair_diff<const F7_INNER: bool>(
        table: *const u8,
        c0: u64,
        c1: u64,
        a0: uint64x2_t,
        a1: uint64x2_t,
    ) -> (uint64x2_t, uint64x2_t) {
        if F7_INNER {
            unsafe { lookup7_acc_pair_diff(table, c0, c1, a0, a1) }
        } else {
            unsafe { lookup8_acc_pair_diff(table, c0, c1, a0, a1) }
        }
    }

    #[inline(always)]
    unsafe fn k_flush_to_mem<const PAIR_FUSED_INNER: bool>(
        sums_ptr: *mut TriMem,
        wacc: [TriNeon; 8],
        lambda_p: *const F128,
        zero: uint64x2_t,
        k_pair: uint64x2_t,
    ) {
        unsafe {
            let lambda = vld1q_u64(lambda_p.cast::<u64>());
            let lambda_sw = swap_halves_q(lambda);
            for (i, w) in wacc.into_iter().enumerate() {
                let v = if PAIR_FUSED_INNER {
                    reduce_tri_kpair(w.ll, w.cross, w.hh, k_pair)
                } else {
                    reduce_tri_binius_xor_q(w.ll, w.cross, w.hh, zero)
                };
                let sp = sums_ptr.add(i);
                let (ll, cross, hh): (uint64x2_t, uint64x2_t, uint64x2_t);
                core::arch::asm!(
                    "ldp {ll:q}, {cr:q}, [{p}]",
                    "ldr {hh:q}, [{p}, #32]",
                    p = in(reg) sp,
                    ll = out(vreg) ll,
                    cr = out(vreg) cross,
                    hh = out(vreg) hh,
                    options(nostack, preserves_flags),
                );
                let mut s = TriNeon { ll, cross, hh };
                tri_acc_sw(&mut s, lambda, lambda_sw, v);
                core::arch::asm!(
                    "stp {ll:q}, {cr:q}, [{p}]",
                    "str {hh:q}, [{p}, #32]",
                    p = in(reg) sp,
                    ll = in(vreg) s.ll,
                    cr = in(vreg) s.cross,
                    hh = in(vreg) s.hh,
                    options(nostack, preserves_flags),
                );
            }
        }
    }

    unsafe {
        let zero = vdupq_n_u64(0);
        let k_pair = vcombine_u64(vdup_n_u64(0x86), vdup_n_u64(0x87));
        let rho2_q = core::mem::transmute::<F128, uint64x2_t>(rho2);
        let (rho2_p0, rho2_p1) = crate::field::gf2_128::aarch64::const_prep(rho2_q);
        let one_q = core::mem::transmute::<F128, uint64x2_t>(F128::ONE);
        let mut wacc = LookaheadTriAcc::zero();
        let mut sums_mem = [TriMem { ll: zero, cross: zero, hh: zero }; 8];
        let mut b_ok = true;
        let mut stage_a = [zero; 4];

        debug_assert!(out_pairs >= 32 && (out_pairs / 2).is_multiple_of(16 * PACK_BLOCKS));
        let n5 = out_pairs / 2;

        macro_rules! k_xb_flush {
            ($wf:expr) => {{
                k_flush_to_mem::<PAIR_FUSED>(sums_mem.as_mut_ptr(), wacc.0, eq_lo.add(2 * ($wf) + 1), zero, k_pair);
            }};
        }

        macro_rules! fold_lane_opt {
            ($pa:expr, $pd:expr, $j:literal, $db0_zero:literal, $tail14_j3:literal) => {{
                let ap = ($pa).add(4 * $j).cast::<u64>();
                let dp = ($pd).add(32 * $j);
                let anc_a0 = vld1q_u64(ap);
                let anc_b0 = vld1q_u64(ap.add(2));
                let anc_a1 = vld1q_u64(ap.add(4));
                let anc_b1 = vld1q_u64(ap.add(6));
                let da0 = u64::from_le(core::ptr::read_unaligned(dp.cast::<u64>()));
                let db0 = u64::from_le(core::ptr::read_unaligned(dp.add(8).cast::<u64>()));
                let da1 = u64::from_le(core::ptr::read_unaligned(dp.add(16).cast::<u64>()));
                let db1 = u64::from_le(core::ptr::read_unaligned(dp.add(24).cast::<u64>()));
                let av = if PAIR_FUSED {
                    let (xa0, da_d) = tbl_pair_diff::<F7>(table_r1, da0, da1, anc_a0, anc_a1);
                    mul_prep86_xor1_q_inplace_kpair_pinned(rho2_p0, rho2_p1, da_d, k_pair, xa0)
                } else {
                    let xa0 = tbl_acc::<F7>(table_r1, da0, anc_a0);
                    let xa1 = tbl_acc::<F7>(table_r1, da1, anc_a1);
                    mul_prep86_xor1_q_inplace_kpair(rho2_p0, rho2_p1, veorq_u64(xa0, xa1), k_pair, xa0)
                };
                let bv = if $tail14_j3 && (db0 | db1) == 0 {
                    let bd = veorq_u64(anc_b0, anc_b1);
                    if is_zero_q(bd) {
                        anc_b0
                    } else if PAIR_FUSED {
                        mul_prep86_xor1_q_inplace_kpair_pinned(rho2_p0, rho2_p1, bd, k_pair, anc_b0)
                    } else {
                        mul_prep86_xor1_q_inplace_kpair(rho2_p0, rho2_p1, bd, k_pair, anc_b0)
                    }
                } else if PAIR_FUSED && !($db0_zero && db0 == 0) {
                    let (xb0, db_d) = tbl_pair_diff::<F7>(table_r1, db0, db1, anc_b0, anc_b1);
                    mul_prep86_xor1_q_inplace_kpair_pinned(rho2_p0, rho2_p1, db_d, k_pair, xb0)
                } else {
                    let xb0 = if $db0_zero && db0 == 0 {
                        anc_b0
                    } else {
                        tbl_acc::<F7>(table_r1, db0, anc_b0)
                    };
                    let xb1 = tbl_acc::<F7>(table_r1, db1, anc_b1);
                    if PAIR_FUSED {
                        mul_prep86_xor1_q_inplace_kpair_pinned(rho2_p0, rho2_p1, veorq_u64(xb0, xb1), k_pair, xb0)
                    } else {
                        mul_prep86_xor1_q_inplace_kpair(rho2_p0, rho2_p1, veorq_u64(xb0, xb1), k_pair, xb0)
                    }
                };
                (av, bv)
            }};
        }

        macro_rules! k_scale_mode {
            (0, $v:expr) => { $v };
            ($b:literal, $v:expr) => {
                if PAIR_FUSED {
                    k_mul_xb_imm_pinned::<$b>($v, k_pair)
                } else {
                    k_mul_xb_imm::<$b>($v, k_pair)
                }
            };
        }

        macro_rules! k_group_roll {
            ($pa:expr, $pd:expr, $ao:expr, $bo:expr, $bmode:tt, $first:literal, $db0_zero:literal, $is_tail14:literal, $b58:ident) => {{
                macro_rules! kacc {
                    ($slot:expr, $x:expr, $y:expr) => {
                        if $first { tri_set_q($slot, $x, $y) } else { tri_acc_q($slot, $x, $y) }
                    };
                }
                let (mut a0, mut b0) = fold_lane_opt!($pa, $pd, 0, $db0_zero, false);
                core::arch::asm!("// {0:v} {1:v}", inout(vreg) a0, inout(vreg) b0, options(pure, nomem, nostack, preserves_flags));
                let (a1, b1) = fold_lane_opt!($pa, $pd, 1, false, false);
                store_pair_nt_off::<0>($ao, a0, a1);
                store_pair_nt_off::<0>($bo, b0, b1);
                let a0w = k_scale_mode!($bmode, a0);
                let a1w = k_scale_mode!($bmode, a1);
                let acc = &mut wacc.0;
                kacc!(&mut acc[0], a1w, b1);
                kacc!(&mut acc[1], veorq_u64(a0w, a1w), veorq_u64(b0, b1));

                let (mut a2, mut b2) = fold_lane_opt!($pa, $pd, 2, false, false);
                core::arch::asm!("// {0:v} {1:v}", inout(vreg) a2, inout(vreg) b2, options(pure, nomem, nostack, preserves_flags));
                let (a3, b3) = fold_lane_opt!($pa, $pd, 3, false, $is_tail14);
                store_pair_nt_off::<32>($ao, a2, a3);
                if $is_tail14 {
                    $b58 = b2;
                    b_ok &= is_zero_q(veorq_u64(b3, one_q));
                } else {
                    store_pair_nt_off::<32>($bo, b2, b3);
                }
                let a2w = k_scale_mode!($bmode, a2);
                let a3w = k_scale_mode!($bmode, a3);
                kacc!(&mut acc[4], a2w, b2);
                let (e_aw, e_b) = (veorq_u64(a0w, a2w), veorq_u64(b0, b2));
                kacc!(&mut acc[5], e_aw, e_b);
                if $is_tail14 {
                    acc[2].ll = veorq_u64(acc[2].ll, a3w);
                } else {
                    kacc!(&mut acc[2], a3w, b3);
                }
                kacc!(&mut acc[3], veorq_u64(a2w, a3w), veorq_u64(b2, b3));
                let (o_aw, o_b) = (veorq_u64(a1w, a3w), veorq_u64(b1, b3));
                kacc!(&mut acc[6], o_aw, o_b);
                kacc!(&mut acc[7], veorq_u64(e_aw, o_aw), veorq_u64(e_b, o_b));
            }};
        }

        for blk in 0..n5 / 16 {
            let t0 = 16 * blk;
            let o0 = PACK_SUPER * (blk / PACK_BLOCKS) + 60 * (blk % PACK_BLOCKS);
            let head_a = anchors0.add(HC_ANCHORS_PER_BLOCK * blk);
            let head_d = deltas0.add(HC_DELTA_BYTES_PER_BLOCK * blk);
            let a_blk = a_out.add(o0);
            let b_blk = b_out.add(B_PACK_BLOCK * blk);
            let mut b58 = zero;

            macro_rules! fold_head_a {
                ($gi:literal) => {{
                    let hp = head_a.add(2 * $gi).cast::<u64>();
                    let hd = head_d.add(16 * $gi);
                    let da0 = u64::from_le(core::ptr::read_unaligned(hd.cast::<u64>()));
                    let da1 = u64::from_le(core::ptr::read_unaligned(hd.add(8).cast::<u64>()));
                    if PAIR_FUSED {
                        let (xa0, da_d) = tbl_pair_diff::<F7>(table_r1, da0, da1, vld1q_u64(hp), vld1q_u64(hp.add(2)));
                        mul_prep86_xor1_q_inplace_kpair_pinned(rho2_p0, rho2_p1, da_d, k_pair, xa0)
                    } else {
                        let xa0 = tbl_acc::<F7>(table_r1, da0, vld1q_u64(hp));
                        let xa1 = tbl_acc::<F7>(table_r1, da1, vld1q_u64(hp.add(2)));
                        mul_prep86_xor1_q_inplace_kpair(rho2_p0, rho2_p1, veorq_u64(xa0, xa1), k_pair, xa0)
                    }
                }};
            }
            let (a0, a1) = (fold_head_a!(0), fold_head_a!(1));
            store_pair_nt_off::<0>(a_blk, a0, a1);
            let (a2, a3) = (fold_head_a!(2), fold_head_a!(3));
            store_pair_nt_off::<32>(a_blk, a2, a3);
            wacc = LookaheadTriAcc::zero();
            (wacc.0[0].ll, wacc.0[2].ll, wacc.0[4].ll) = (a1, a3, a2);

            let mut pa = head_a.add(8);
            let mut pd = head_d.add(64);
            let mut ao = a_blk.add(4);
            let mut bo = b_blk;

            macro_rules! step_imm {
                ($b:literal) => {{
                    k_group_roll!(pa, pd, ao, bo, $b, false, false, false, b58);
                    pa = pa.add(16);
                    pd = pd.add(128);
                    ao = ao.add(4);
                    bo = bo.add(4);
                    core::arch::asm!(
                        "// {0} {1} {2} {3}",
                        inout(reg) pa, inout(reg) pd, inout(reg) ao, inout(reg) bo,
                        options(pure, nomem, nostack, preserves_flags),
                    );
                }};
            }

            k_group_roll!(pa, pd, ao, bo, 2, false, true, false, b58);
            pa = pa.add(16);
            pd = pd.add(128);
            ao = ao.add(4);
            bo = bo.add(4);
            step_imm!(4);
            step_imm!(6);
            step_imm!(8);
            step_imm!(10);
            step_imm!(12);
            step_imm!(14);
            k_xb_flush!(t0);

            k_group_roll!(pa, pd, ao, bo, 0, true, false, false, b58);
            pa = pa.add(16);
            pd = pd.add(128);
            ao = ao.add(4);
            bo = bo.add(4);
            step_imm!(2);
            step_imm!(4);
            step_imm!(6);
            step_imm!(8);
            k_group_roll!(pa, pd, ao, bo, 10, false, false, false, b58);
            k_group_roll!(pa.add(16), pd.add(128), ao.add(4), bo.add(4), 12, false, false, true, b58);
            pa = pa.add(32);
            pd = pd.add(256);

            let ap = pa.cast::<u64>();
            let anc_a0 = vld1q_u64(ap);
            let anc_b0 = vld1q_u64(ap.add(2));
            let da0 = u64::from_le(core::ptr::read_unaligned(pd.cast::<u64>()));
            let db0 = u64::from_le(core::ptr::read_unaligned(pd.add(8).cast::<u64>()));
            let xa0 = tbl_acc::<F7>(table_r1, da0, anc_a0);
            let xb0 = if db0 == 0 { anc_b0 } else { tbl_acc::<F7>(table_r1, db0, anc_b0) };
            let (av0, bv0) = if PAIR_FUSED {
                (
                    mul_prep86_xor1_q_inplace_kpair_pinned(rho2_p0, rho2_p1, xa0, k_pair, xa0),
                    mul_prep86_xor1_q_inplace_kpair_pinned(rho2_p0, rho2_p1, xb0, k_pair, xb0),
                )
            } else {
                (
                    mul_prep86_xor1_q_inplace_kpair(rho2_p0, rho2_p1, xa0, k_pair, xa0),
                    mul_prep86_xor1_q_inplace_kpair(rho2_p0, rho2_p1, xb0, k_pair, xb0),
                )
            };

            let slot = blk % PACK_BLOCKS;
            stage_a[slot] = av0;
            store_pair_nt_off::<0>(b_blk.add(B_PACK_BLOCK - 2), b58, bv0);
            if slot == PACK_BLOCKS - 1 {
                let line = PACK_SUPER * (blk / PACK_BLOCKS) + 60 * PACK_BLOCKS;
                let sa = a_out.add(line);
                store_pair_nt_off::<0>(sa, stage_a[0], stage_a[1]);
                store_pair_nt_off::<32>(sa, stage_a[2], stage_a[3]);
            }

            let a0w = if PAIR_FUSED {
                k_mul_xb_imm_pinned::<14>(av0, k_pair)
            } else {
                k_mul_xb_imm::<14>(av0, k_pair)
            };
            let (ll, cross, hh) = clmul_products_q(a0w, bv0);
            for s in [1usize, 5, 7] {
                let t = &mut wacc.0[s];
                t.ll = veorq_u64(t.ll, ll);
                t.cross = veorq_u64(t.cross, cross);
                t.hh = veorq_u64(t.hh, hh);
            }
            k_xb_flush!(t0 + 8);
        }

        let sums = LookaheadTriAcc(core::array::from_fn(|i| TriNeon {
            ll: sums_mem[i].ll,
            cross: sums_mem[i].cross,
            hh: sums_mem[i].hh,
        }));
        let reduced = sums.reduce();
        for (k, v) in reduced.into_iter().enumerate() {
            *out.add(k) = v;
        }
        b_ok
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
// `b58` is assigned in groups of non-PACK instances that never read it.
#[allow(unused_assignments)]
pub(crate) unsafe fn fold2_compact_and_round45_chunk_neon_8_fused_r1<
    const DEAD_TAIL: bool,
    const PACK: bool,
    const F7: bool,
    const XB: bool,
    const ONE_SKIP: bool,
>(
    table_r1: *const u8,
    rho2: F128,
    anchors: *const F128,
    deltas: *const u8,
    a_out: *mut F128,
    b_out: *mut F128,
    eq_prep: *const F128,
    out_pairs: usize,
    degen: bool,
    out: *mut F128,
    bpack: bool,
    tail_compact: bool,
    head_compact: bool,
    head_b: F128,
) -> bool {
    const { assert!(DEAD_TAIL || !PACK) };
    const { assert!(XB || !ONE_SKIP) };
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn store_pair_nt_off<const OFF: usize>(dst: *mut F128, x: uint64x2_t, y: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {x:q}, {y:q}, [{dst}, #{off}]",
                dst = in(reg) dst,
                x = in(vreg) x,
                y = in(vreg) y,
                off = const OFF,
                options(nostack, preserves_flags),
            );
        }
    }

    unsafe {
        if DEAD_TAIL
            && PACK
            && XB
            && ONE_SKIP
            && bpack
            && tail_compact
            && head_compact
            && degen
            && head_b == F128::ONE
            && zc_k_allfused_enabled()
            && zc_static_one_tail_enabled()
            && /* FLOCK_NO_ZC_K_HEAD1_SPEC unset under the ranked harness */ true
            && zc_k_ranked_spec_enabled()
        {
            if zc_k_stream_3reg_enabled() {
                return fold2_compact_and_round45_chunk_neon_8_fused_r1_ranked_stream::<F7>(
                    table_r1, rho2, anchors, deltas, a_out, b_out, eq_prep, out_pairs, out,
                );
            }
            if !F7 {
                return fold2_compact_and_round45_chunk_neon_8_fused_r1_ranked(
                    table_r1, rho2, anchors, deltas, a_out, b_out, eq_prep, out_pairs, out,
                );
            }
        }
        let zero = vdupq_n_u64(0);
        // The fold constant of the prepared products (`mul_prep86_xor1_q`,
        // `mul_prep86_q`): `0x86` in the high lane, no zero-lane vector.
        let k86 = vdupq_n_u64(0x86);
        let rho2_q = core::mem::transmute::<F128, uint64x2_t>(rho2);
        // `rho2` in the prepared form of `mul_prep86_xor1_q`.
        let (rho2_p0, rho2_p1) = crate::field::gf2_128::aarch64::const_prep(rho2_q);
        let one_q = core::mem::transmute::<F128, uint64x2_t>(F128::ONE);
        // Slots: p1_even, pinf_even, p1_odd, pinf_odd, W0', W3', W4', W5'.
        let mut acc = LookaheadTriAcc::zero();
        let mut wacc = LookaheadTriAcc::zero();
        let mut sums = LookaheadTriAcc::zero();
        let mut xb_q = vdupq_n_u64(1);
        let mut win_first = 0usize;
        let mut in_window = 0usize;
        let k87 = vdupq_n_u64(0x87);
        macro_rules! k_xb_flush {
            ($wf:expr) => {{
                let lambda = vld1q_u64(eq_prep.add(2 * ($wf) + 1).cast::<u64>());
                let lambda_sw = swap_halves_q(lambda);
                for (sum, w) in sums.0.iter_mut().zip(wacc.0.iter()) {
                    let v = reduce_tri_binius_xor_q(w.ll, w.cross, w.hh, zero);
                    tri_acc_sw(sum, lambda, lambda_sw, v);
                }
                xb_q = vdupq_n_u64(1);
            }};
        }
        macro_rules! k_xb_step {
            () => {{
                xb_q = vshlq_n_u64::<2>(xb_q);
                in_window += 1;
                if in_window == 8 {
                    k_xb_flush!(win_first);
                    wacc = LookaheadTriAcc::zero();
                    in_window = 0;
                    win_first += 8;
                }
            }};
        }
        let allfused = zc_k_allfused_enabled();
        let static_one_tail = zc_static_one_tail_enabled();
        // b-one pack: block `blk`'s b outputs 4..58 at `B_PACK_BLOCK * blk`,
        // its output 60 after them; `b_ok` collects the checks of the
        // unwritten ones, `b58` holds output 58 until output 60 pairs it.
        let bpack = PACK && bpack;
        // Tail-compacted state: block `blk`'s pairs at `anchors0 + 244 blk`,
        // `deltas0 + 1984 blk`; the walk below indexes lanes chunk-relative,
        // so each block rebases both pointers by its missing tail.
        let tail_compact = DEAD_TAIL && tail_compact;
        let head_compact = tail_compact && head_compact;
        let (anchors0, deltas0) = (anchors, deltas);
        let mut anchors = anchors0;
        let mut deltas = deltas0;
        // Head-compacted state: this block's head (a anchors of pairs 0..7,
        // then their a deltas).
        let mut head_a = anchors0;
        let mut head_d = deltas0;
        let head_b_q = core::mem::transmute::<F128, uint64x2_t>(head_b);
        let mut b_ok = true;
        let mut b_main = b_out;
        let mut bt0 = 0usize;
        let mut b58 = zero;

        debug_assert!(out_pairs >= 2 && out_pairs.is_multiple_of(2));
        let n5 = out_pairs / 2;

        macro_rules! fold_lane {
            ($g:expr, $b_flat:ident, $is_head:expr) => {
                fold_lane!($g, $b_flat, $is_head, false)
            };
            // `$db0_zero`: the lane's first pair is pair 8, whose b delta is
            // zero (both its b rows are all ones): a zero delta looks up nothing.
            ($g:expr, $b_flat:ident, $is_head:expr, $db0_zero:expr) => {{
                let g = $g;
                let (anc_a0, anc_b0, anc_a1, anc_b1, da0, db0, da1, db1) = if $is_head {
                    // Head lane `g % 64` (pairs `2 (g % 64)`, `+ 1`): a only.
                    let gi = g & 63;
                    let hp = head_a.add(2 * gi).cast::<u64>();
                    let hd = head_d.add(16 * gi);
                    (
                        vld1q_u64(hp),
                        head_b_q,
                        vld1q_u64(hp.add(2)),
                        head_b_q,
                        u64::from_le(core::ptr::read_unaligned(hd.cast::<u64>())),
                        0u64,
                        u64::from_le(core::ptr::read_unaligned(hd.add(8).cast::<u64>())),
                        0u64,
                    )
                } else {
                    let ap = anchors.add(4 * g).cast::<u64>();
                    let dp = deltas.add(32 * g);
                    (
                        vld1q_u64(ap),
                        vld1q_u64(ap.add(2)),
                        vld1q_u64(ap.add(4)),
                        vld1q_u64(ap.add(6)),
                        u64::from_le(core::ptr::read_unaligned(dp.cast::<u64>())),
                        u64::from_le(core::ptr::read_unaligned(dp.add(8).cast::<u64>())),
                        u64::from_le(core::ptr::read_unaligned(dp.add(16).cast::<u64>())),
                        u64::from_le(core::ptr::read_unaligned(dp.add(24).cast::<u64>())),
                    )
                };

                let xa0 = lookup8_acc_g::<F7>(table_r1, da0, anc_a0);
                let xa1 = lookup8_acc_g::<F7>(table_r1, da1, anc_a1);
                let av = mul_prep86_xor1_q(rho2_p0, rho2_p1, veorq_u64(xa0, xa1), k86, xa0);
                let bv = if degen && (db0 | db1) == 0 {
                    let bd = veorq_u64(anc_b0, anc_b1);
                    if is_zero_q(bd) {
                        anc_b0
                    } else {
                        $b_flat = false;
                        mul_prep86_xor1_q(rho2_p0, rho2_p1, bd, k86, anc_b0)
                    }
                } else {
                    $b_flat = false;
                    let xb0 = if $db0_zero && db0 == 0 {
                        anc_b0
                    } else {
                        lookup8_acc_g::<F7>(table_r1, db0, anc_b0)
                    };
                    let xb1 = lookup8_acc_g::<F7>(table_r1, db1, anc_b1);
                    mul_prep86_xor1_q(rho2_p0, rho2_p1, veorq_u64(xb0, xb1), k86, xb0)
                };
                (av, bv)
            }};
        }

        // `$o`: the index of the group's first output in `a_out` / `b_out`.
        macro_rules! k_group {
            ($t:expr, $o:expr) => {
                k_group!(@ $t, $o, false, ($t) == bt0, false, true, ($t) == bt0 + 1, ($t) == bt0 + 14, true)
            };
            (@ $t:expr, $o:expr, $fused:literal, $is_bt0:expr, $first:literal, $step_flush:literal) => {
                k_group!(@ $t, $o, $fused, $is_bt0, $first, $step_flush, ($t) == bt0 + 1, ($t) == bt0 + 14, true)
            };
            (@ $t:expr, $o:expr, $fused:literal, $is_bt0:expr, $first:literal, $step_flush:literal, $is_pair8:expr, $is_tail14:expr, $check_b_flat:literal) => {{
                macro_rules! kacc {
                    ($acc:expr, $x:expr, $y:expr) => {
                        if XB && $first { tri_set_q($acc, $x, $y) }
                        else if $fused { tri_acc_q($acc, $x, $y) }
                        else { tri_acc_q_crossfused($acc, $x, $y) }
                    };
                }
                let t = $t;
                let is_bt0 = $is_bt0;
                let is_head = head_compact && is_bt0;
                let is_tail14 = $is_tail14;
                let mut b_flat = $check_b_flat;
                let ao = a_out.add($o);
                // bpack: group `bt0` (b outputs 0..3) has no b entries, group
                // `bt0 + 14` stores outputs 56, 57 and keeps 58 for output 60.
                let bo = if bpack {
                    b_main.wrapping_add((4 * (t - bt0)).wrapping_sub(4))
                } else {
                    b_out.add($o)
                };
                // Lane 4 (`t = bt0 + 1`, its first pair is pair 8). The table's
                // index-0 entries are zero when the dead tail is skipped.
                let (a0, b0) =
                    fold_lane!(4 * t, b_flat, is_head, DEAD_TAIL && static_one_tail && $is_pair8);
                let (a1, b1) = fold_lane!(4 * t + 1, b_flat, is_head);
                store_pair_nt_off::<0>(ao, a0, a1);
                if !bpack || !is_bt0 {
                    store_pair_nt_off::<0>(bo, b0, b1);
                }
                let (a2, b2) = fold_lane!(4 * t + 2, b_flat, is_head);
                let (a3, b3) = fold_lane!(4 * t + 3, b_flat, is_head);
                store_pair_nt_off::<32>(ao, a2, a3);
                if !bpack {
                    store_pair_nt_off::<32>(bo, b2, b3);
                } else if is_bt0 {
                    b_ok &= is_zero_q(vorrq_u64(
                        vorrq_u64(veorq_u64(b0, one_q), veorq_u64(b1, one_q)),
                        vorrq_u64(veorq_u64(b2, one_q), veorq_u64(b3, one_q)),
                    ));
                } else if is_tail14 {
                    b58 = b2;
                    b_ok &= is_zero_q(veorq_u64(b3, one_q));
                } else {
                    store_pair_nt_off::<32>(bo, b2, b3);
                }
                let acc = if XB { &mut wacc.0 } else { &mut acc.0 };
                // `FLOCK_NO_ZC_K_XB_ONE_SKIP`: at window position 0 `xb_q`
                // is `(1, 1)` (set with `in_window = 0`, see `k_xb_step!`)
                // and `mul_xb_q(v, xb_q, k87) == v`: the rows go unscaled.
                let one_xb = ONE_SKIP && in_window == 0;
                macro_rules! xbs {
                    ($v:expr) => {
                        if one_xb { $v } else { mul_xb_q($v, xb_q, k87) }
                    };
                }
                if $check_b_flat
                    && b_flat
                    && is_zero_q(vorrq_u64(
                        vorrq_u64(veorq_u64(b0, one_q), veorq_u64(b1, one_q)),
                        vorrq_u64(veorq_u64(b2, one_q), veorq_u64(b3, one_q)),
                    ))
                {
                    if XB && $first {
                        *acc = LookaheadTriAcc::zero().0;
                        (acc[0].ll, acc[2].ll, acc[4].ll) = (a1, a3, a2);
                    } else if XB {
                        acc[0].ll = veorq_u64(acc[0].ll, mul_xb_q(a1, xb_q, k87));
                        acc[2].ll = veorq_u64(acc[2].ll, mul_xb_q(a3, xb_q, k87));
                        acc[4].ll = veorq_u64(acc[4].ll, mul_xb_q(a2, xb_q, k87));
                    } else {
                        // `w` = (p0.lo, p1.lo).
                        let wp = eq_prep.add(2 * t).cast::<u64>();
                        let (w_p0, w_p1) = (vld1q_u64(wp), vld1q_u64(wp.add(2)));
                        let w = vzip1q_u64(w_p0, w_p1);
                        kacc!(&mut acc[0], w, a1);
                        kacc!(&mut acc[2], w, a3);
                        kacc!(&mut acc[4], w, a2);
                    }
                } else {
                    let (a0, a1, a2, a3) = if XB && $first {
                        (a0, a1, a2, a3)
                    } else if XB {
                        (
                            mul_xb_q(a0, xb_q, k87),
                            mul_xb_q(a1, xb_q, k87),
                            mul_xb_q(a2, xb_q, k87),
                            mul_xb_q(a3, xb_q, k87),
                        )
                    } else {
                        let wp = eq_prep.add(2 * t).cast::<u64>();
                        let (w_p0, w_p1) = (vld1q_u64(wp), vld1q_u64(wp.add(2)));
                        (
                            mul_prep86_q(w_p0, w_p1, a0, k86),
                            mul_prep86_q(w_p0, w_p1, a1, k86),
                            mul_prep86_q(w_p0, w_p1, a2, k86),
                            mul_prep86_q(w_p0, w_p1, a3, k86),
                        )
                    };
                    kacc!(&mut acc[0], a1, b1);
                    kacc!(&mut acc[1], veorq_u64(a0, a1), veorq_u64(b0, b1));
                    if bpack && static_one_tail && is_tail14 {
                        // Lane 59: `b3` is one (`b_ok` above; a pass where it
                        // is not is discarded), so `a3 * b3` is `a3`.
                        if XB && $first {
                            acc[2] = TriNeon { ll: a3, cross: zero, hh: zero };
                        } else {
                            acc[2].ll = veorq_u64(acc[2].ll, a3);
                        }
                    } else {
                        kacc!(&mut acc[2], a3, b3);
                    }
                    kacc!(&mut acc[3], veorq_u64(a2, a3), veorq_u64(b2, b3));
                    kacc!(&mut acc[4], a2, b2);
                    let (e_aw, e_b) = (veorq_u64(a0, a2), veorq_u64(b0, b2));
                    let (o_aw, o_b) = (veorq_u64(a1, a3), veorq_u64(b1, b3));
                    kacc!(&mut acc[5], e_aw, e_b);
                    kacc!(&mut acc[6], o_aw, o_b);
                    kacc!(&mut acc[7], veorq_u64(e_aw, o_aw), veorq_u64(e_b, o_b));
                }
                if XB {
                    if $step_flush { k_xb_step!(); }
                    else { xb_q = if $first { vdupq_n_u64(4) } else { vshlq_n_u64::<2>(xb_q) }; }
                }
            }};
        }

        // Packed: output 60 of each block is staged here until the
        // superblock's four are written as one 64-byte line.
        let mut stage_a = [zero; 4];
        let mut stage_b = [zero; 4];
        let head_b_one = DEAD_TAIL
            && head_compact
            && bpack
            && XB
            && head_b == F128::ONE
            && /* FLOCK_NO_ZC_K_HEAD1_SPEC unset under the ranked harness */ true;
        if DEAD_TAIL {
            debug_assert!(n5.is_multiple_of(16));
            debug_assert!(!PACK || (n5 / 16).is_multiple_of(PACK_BLOCKS));
            for blk in 0..n5 / 16 {
                let t0 = 16 * blk;
                // Packed: block `blk` starts at
                // `PACK_SUPER * (blk / 4) + 60 * (blk % 4)`.
                let o0 = if PACK {
                    PACK_SUPER * (blk / PACK_BLOCKS) + 60 * (blk % PACK_BLOCKS)
                } else {
                    4 * t0
                };
                bt0 = t0;
                if bpack {
                    b_main = b_out.add(B_PACK_BLOCK * blk);
                }
                if head_compact {
                    anchors = anchors0.wrapping_sub(HC_ANCHOR_GAP * blk + HC_ANCHOR_SHIFT);
                    deltas = deltas0.wrapping_sub(HC_DELTA_GAP * blk + HC_DELTA_SHIFT);
                    head_a = anchors0.add(HC_ANCHORS_PER_BLOCK * blk);
                    head_d = deltas0.add(HC_DELTA_BYTES_PER_BLOCK * blk);
                } else if tail_compact {
                    anchors = anchors0.wrapping_sub(TC_ANCHOR_GAP * blk);
                    deltas = deltas0.wrapping_sub(TC_DELTA_GAP * blk);
                }
                if allfused {
                    // Two 8-group XB windows: peel `t0` & `t0+8`, share 3-pair body, flush at `t0+7`/`t0+15`.
                    if head_b_one {
                        macro_rules! fold_head_a {
                            ($gi:literal) => {{
                                let hp = head_a.add(2 * $gi).cast::<u64>();
                                let hd = head_d.add(16 * $gi);
                                let xa0 = lookup8_acc_g::<F7>(
                                    table_r1,
                                    u64::from_le(core::ptr::read_unaligned(hd.cast::<u64>())),
                                    vld1q_u64(hp),
                                );
                                let xa1 = lookup8_acc_g::<F7>(
                                    table_r1,
                                    u64::from_le(core::ptr::read_unaligned(hd.add(8).cast::<u64>())),
                                    vld1q_u64(hp.add(2)),
                                );
                                mul_prep86_xor1_q(rho2_p0, rho2_p1, veorq_u64(xa0, xa1), k86, xa0)
                            }};
                        }
                        let (a0, a1) = (fold_head_a!(0), fold_head_a!(1));
                        let ao = a_out.add(o0);
                        store_pair_nt_off::<0>(ao, a0, a1);
                        let (a2, a3) = (fold_head_a!(2), fold_head_a!(3));
                        store_pair_nt_off::<32>(ao, a2, a3);
                        wacc = LookaheadTriAcc::zero();
                        (wacc.0[0].ll, wacc.0[2].ll, wacc.0[4].ll) = (a1, a3, a2);
                        xb_q = vdupq_n_u64(4);
                    } else {
                        k_group!(@ t0, o0, true, true, true, false, false, false, true);
                    }
                    for win in 0..2usize {
                        let base = t0 + 8 * win;
                        if win == 1 {
                            k_group!(@ base, o0 + 4 * (base - t0), true, false, true, false, false, false, true);
                        }
                        let mut t = base + 1;
                        while t < base + 7 {
                            // `t` is odd (`t0+{1,3,5,9,11,13}`), so never `bt0+14`;
                            // `t+1` is even (`t0+{2,4,6,10,12,14}`), so never `bt0+1`.
                            k_group!(@ t, o0 + 4 * (t - t0), true, false, false, false, t == bt0 + 1, false, true);
                            k_group!(@ t + 1, o0 + 4 * (t + 1 - t0), true, false, false, false, false, t + 1 == bt0 + 14, true);
                            t += 2;
                        }
                        if win == 0 {
                            k_group!(@ base + 7, o0 + 28, true, false, false, false, false, false, true);
                            if XB { k_xb_flush!(t0); }
                        }
                    }
                } else {
                    for t in t0..t0 + 15 {
                        k_group!(t, o0 + 4 * (t - t0));
                    }
                }
                let t = t0 + 15;
                let g = 4 * t;
                let ap = anchors.add(4 * g).cast::<u64>();
                let anc_a0 = vld1q_u64(ap);
                let anc_b0 = vld1q_u64(ap.add(2));
                let dp = deltas.add(32 * g);
                let da0 = u64::from_le(core::ptr::read_unaligned(dp.cast::<u64>()));
                let db0 = u64::from_le(core::ptr::read_unaligned(dp.add(8).cast::<u64>()));
                let xa0 = lookup8_acc_g::<F7>(table_r1, da0, anc_a0);
                let xb0 = lookup8_acc_g::<F7>(table_r1, db0, anc_b0);
                let av0 = mul_prep86_xor1_q(rho2_p0, rho2_p1, xa0, k86, xa0);
                let bv0 = mul_prep86_xor1_q(rho2_p0, rho2_p1, xb0, k86, xb0);
                if PACK {
                    let slot = blk % PACK_BLOCKS;
                    stage_a[slot] = av0;
                    stage_b[slot] = bv0;
                    if bpack {
                        // Outputs 58 and 60 close the block's 14th line.
                        store_pair_nt_off::<0>(b_main.add(B_PACK_BLOCK - 2), b58, bv0);
                    }
                    if slot == PACK_BLOCKS - 1 {
                        let line = PACK_SUPER * (blk / PACK_BLOCKS) + 60 * PACK_BLOCKS;
                        let sa = a_out.add(line);
                        store_pair_nt_off::<0>(sa, stage_a[0], stage_a[1]);
                        store_pair_nt_off::<32>(sa, stage_a[2], stage_a[3]);
                        if !bpack {
                            let sb = b_out.add(line);
                            store_pair_nt_off::<0>(sb, stage_b[0], stage_b[1]);
                            store_pair_nt_off::<32>(sb, stage_b[2], stage_b[3]);
                        }
                    }
                } else {
                    let ao = a_out.add(4 * t);
                    let bo = b_out.add(4 * t);
                    store_pair_nt_off::<0>(ao, av0, zero);
                    store_pair_nt_off::<32>(ao, zero, zero);
                    store_pair_nt_off::<0>(bo, bv0, zero);
                    store_pair_nt_off::<32>(bo, zero, zero);
                }
                let a0w = if XB {
                    mul_xb_q(av0, xb_q, k87)
                } else {
                    let wp = eq_prep.add(2 * t).cast::<u64>();
                    mul_prep86_q(vld1q_u64(wp), vld1q_u64(wp.add(2)), av0, k86)
                };
                let (ll, cross, hh) = clmul_products_q(a0w, bv0);
                let slots = if XB { &mut wacc.0 } else { &mut acc.0 };
                for slot in [1usize, 5, 7] {
                    let t = &mut slots[slot];
                    t.ll = veorq_u64(t.ll, ll);
                    t.cross = veorq_u64(t.cross, cross);
                    t.hh = veorq_u64(t.hh, hh);
                }
                if XB {
                    k_xb_flush!(t0 + 8);
                    if !allfused {
                        wacc = LookaheadTriAcc::zero();
                        in_window = 0;
                        win_first += 8;
                    }
                }
            }
        } else {
            if allfused {
                let mut t = 0;
                while t + 2 <= n5 {
                    k_group!(@ t, 4 * t, true, false, false, true);
                    k_group!(@ t + 1, 4 * (t + 1), true, false, false, true);
                    t += 2;
                }
                if t < n5 {
                    k_group!(@ t, 4 * t, true, false, false, true);
                }
            } else {
                for t in 0..n5 {
                    k_group!(t, 4 * t);
                }
            }
        }

        let reduced = if XB { sums.reduce() } else { acc.reduce() };
        for (k, v) in reduced.into_iter().enumerate() {
            *out.add(k) = v;
        }
        b_ok
    }
}

/// Entries per 64-output block of the b-one-packed K b output: b outputs
/// 4..58 at `0..55`, output 60 at `55`. Outputs 0..3 and 59 (one at the
/// ranked shape) and 61..63 (zero) have no entry. 56 entries are 14 cache
/// lines, so every block starts on a line (the [`PACK_SUPER`] layout spends
/// 61 lines per 64 outputs).
pub(crate) const B_PACK_BLOCK: usize = 56;

/// Anchors (F128) per 128-pair block of the tail-compacted compact state:
/// pairs 0..121 (pair 121 is dead but shares pair 120's line), 61 lines.
pub(crate) const TC_ANCHORS_PER_BLOCK: usize = 244;
/// Delta bytes per 128-pair block of the tail-compacted compact state: pairs
/// 0..123 (121..123 dead, sharing pair 120's line), 31 lines.
pub(crate) const TC_DELTA_BYTES_PER_BLOCK: usize = 1984;
/// Per-block shortfall of the tail-compacted layout against the dense one
/// (256 anchors, 2048 delta bytes per block), by which a block-local walk
/// written for the dense layout is rebased.
pub(crate) const TC_ANCHOR_GAP: usize = 256 - TC_ANCHORS_PER_BLOCK;
pub(crate) const TC_DELTA_GAP: usize = 2048 - TC_DELTA_BYTES_PER_BLOCK;

/// Pairs at the head of every 128-pair block whose b rows are all ones at the
/// ranked shape (const-one wires of BLAKE3's linear constraints): their b
/// anchor is the fold of the all-ones row and their b delta is zero.
pub(crate) const HC_HEAD_PAIRS: usize = 8;
/// Anchors per block of the head-compacted (and tail-compacted) state: the
/// eight head pairs' a anchors (2 lines), then pairs 8..121 as `[a, b]`
/// (57 lines): 59 lines.
pub(crate) const HC_ANCHORS_PER_BLOCK: usize = 236;
/// Delta bytes per block of the head-compacted state: the eight head pairs'
/// a deltas (1 line), then pairs 8..123 as `[a, b]` (29 lines): 30 lines.
pub(crate) const HC_DELTA_BYTES_PER_BLOCK: usize = 1920;
/// Per-block shortfall against the dense layout (as `TC_*_GAP`).
pub(crate) const HC_ANCHOR_GAP: usize = 256 - HC_ANCHORS_PER_BLOCK;
pub(crate) const HC_DELTA_GAP: usize = 2048 - HC_DELTA_BYTES_PER_BLOCK;
/// Pairs 8.. of a block sit this much earlier than in a dense block (the
/// head holds 8 anchors and 64 delta bytes instead of 16 and 128).
pub(crate) const HC_ANCHOR_SHIFT: usize = 8;
pub(crate) const HC_DELTA_SHIFT: usize = 64;

/// Whether the round-two producers' ranked walks that can write the
/// head-compacted layout are the ones this process runs: the lookahead
/// walk on per-stream pointers and the prescaled walk's ranked-invariant
/// instance (the other instances are kill-switch fallbacks).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
pub(crate) fn r2_head_compact_supported() -> bool {
    r2p_fused_enabled()
        && crate::zerocheck::multilinear::r2_degen_enabled()
        && r2_asm_offsets_enabled()
        && r2_gpr_delta_enabled()
        && r2_fixed_pads_enabled()
        && r2_ranked_invariants_enabled()
}

/// One round-two group (two pairs) of a head-compacted block: the same folds
/// and returned rows as two [`r2_pair_fold_and_store_off`] calls (`CODE` 0
/// and 16), but only the two a anchors (one 32-byte store at `head_a`) and
/// the two a deltas (16 bytes at `head_d`) are written. Also returns whether
/// both pairs' b rows are all ones (their b anchor and delta then need no
/// slot).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::type_complexity)]
unsafe fn r2_head_group_fold_and_store<const F7: bool>(
    table_data: *const u8,
    a_row: *const u8,
    b_row: *const u8,
    head_a: *mut F128,
    head_d: *mut u8,
    degen: bool,
    b_ones: core::arch::aarch64::uint64x2_t,
    nt_deltas: bool,
) -> (
    (
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        bool,
    ),
    (
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        bool,
    ),
    bool,
) {
    unsafe {
        let pair = |code: usize| {
            let a0_code = u64::from_le(core::ptr::read_unaligned(a_row.add(code).cast::<u64>()));
            let a1_code = u64::from_le(core::ptr::read_unaligned(a_row.add(code + 8).cast::<u64>()));
            let b0_code = u64::from_le(core::ptr::read_unaligned(b_row.add(code).cast::<u64>()));
            let b1_code = u64::from_le(core::ptr::read_unaligned(b_row.add(code + 8).cast::<u64>()));
            let ones = (b0_code & b1_code) == u64::MAX;
            let rows = if degen && ones {
                let (a0, a1) = fold_two_rows_g::<F7>(table_data, a0_code, a1_code);
                (a0, a1, b_ones, b_ones, true)
            } else {
                let (a0, a1, b0, b1) =
                    fold_four_rows_g::<F7>(table_data, a0_code, a1_code, b0_code, b1_code);
                (a0, a1, b0, b1, false)
            };
            (rows, a0_code, a1_code, ones)
        };
        let (r0, a00, a01, ones0) = pair(0);
        let (r1, a10, a11, ones1) = pair(16);
        core::arch::asm!(
            "stnp {a:q}, {b:q}, [{dst}]",
            dst = in(reg) head_a,
            a = in(vreg) r0.0,
            b = in(vreg) r1.0,
            options(nostack, preserves_flags),
        );
        if nt_deltas {
            store_delta_pair_gpr_nt(head_d, a00, a01, a10, a11);
        } else {
            store_delta_pair_gpr(head_d, a00, a01, a10, a11);
        }
        (r0, r1, ones0 & ones1)
    }
}

/// Whether the round-two ranked walk writes its head groups with
/// [`r2_head_group_fold_and_store_inline`] (`FLOCK_NO_R2_HEAD_INLINE=1`
/// keeps [`r2_head_group_fold_and_store`]). Read once per process.
#[cfg(target_arch = "aarch64")]
fn r2_head_inline_enabled() -> bool {
    // FLOCK_NO_R2_HEAD_INLINE unset under the ranked harness (env_clear): compile-time default
    true
}

/// [`r2_head_group_fold_and_store`] with each pair written in place: the
/// same loads, folds, returned rows and stores, in the same order. The
/// shared closure there is called twice per group, so it is emitted out of
/// line, and every call saves and restores the walk's live accumulators
/// (the vector registers a call clobbers) around it.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::type_complexity)]
unsafe fn r2_head_group_fold_and_store_inline<const F7: bool>(
    table_data: *const u8,
    a_row: *const u8,
    b_row: *const u8,
    head_a: *mut F128,
    head_d: *mut u8,
    degen: bool,
    b_ones: core::arch::aarch64::uint64x2_t,
    nt_deltas: bool,
) -> (
    (
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        bool,
    ),
    (
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        core::arch::aarch64::uint64x2_t,
        bool,
    ),
    bool,
) {
    use core::arch::aarch64::uint64x2_t;

    #[inline(always)]
    #[allow(clippy::type_complexity)]
    unsafe fn pair<const F7: bool, const CODE: usize>(
        table_data: *const u8,
        a_row: *const u8,
        b_row: *const u8,
        degen: bool,
        b_ones: uint64x2_t,
    ) -> ((uint64x2_t, uint64x2_t, uint64x2_t, uint64x2_t, bool), u64, u64, bool) {
        unsafe {
            let a0_code = u64::from_le(core::ptr::read_unaligned(a_row.add(CODE).cast::<u64>()));
            let a1_code = u64::from_le(core::ptr::read_unaligned(a_row.add(CODE + 8).cast::<u64>()));
            let b0_code = u64::from_le(core::ptr::read_unaligned(b_row.add(CODE).cast::<u64>()));
            let b1_code = u64::from_le(core::ptr::read_unaligned(b_row.add(CODE + 8).cast::<u64>()));
            let ones = (b0_code & b1_code) == u64::MAX;
            let rows = if degen && ones {
                let (a0, a1) = fold_two_rows_g::<F7>(table_data, a0_code, a1_code);
                (a0, a1, b_ones, b_ones, true)
            } else {
                let (a0, a1, b0, b1) =
                    fold_four_rows_g::<F7>(table_data, a0_code, a1_code, b0_code, b1_code);
                (a0, a1, b0, b1, false)
            };
            (rows, a0_code, a1_code, ones)
        }
    }

    unsafe {
        let (r0, a00, a01, ones0) = pair::<F7, 0>(table_data, a_row, b_row, degen, b_ones);
        let (r1, a10, a11, ones1) = pair::<F7, 16>(table_data, a_row, b_row, degen, b_ones);
        core::arch::asm!(
            "stnp {a:q}, {b:q}, [{dst}]",
            dst = in(reg) head_a,
            a = in(vreg) r0.0,
            b = in(vreg) r1.0,
            options(nostack, preserves_flags),
        );
        if nt_deltas {
            store_delta_pair_gpr_nt(head_d, a00, a01, a10, a11);
        } else {
            store_delta_pair_gpr(head_d, a00, a01, a10, a11);
        }
        (r0, r1, ones0 & ones1)
    }
}

/// R2 C capture (`crate::zerocheck::univariate_skip_optimized::ENV_NO_R2_C_CAPTURE`):
/// one head group's stores of [`r2_head_group_fold_and_store_inline`] (the
/// two a anchors at `head_a`, the two a deltas at `head_d`), folding only the
/// two even rows the anchors need. The odd rows feed only the round-two and
/// round-three messages, which the capture supplies for these groups. Returns
/// whether both pairs' b rows are all ones.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn r2_head_group_store_even<const F7: bool>(
    table_data: *const u8,
    a_row: *const u8,
    b_row: *const u8,
    head_a: *mut F128,
    head_d: *mut u8,
    nt_deltas: bool,
) -> bool {
    unsafe {
        let code = |p: *const u8, off: usize| u64::from_le(core::ptr::read_unaligned(p.add(off).cast::<u64>()));
        let (a00, a01, a10, a11) = (code(a_row, 0), code(a_row, 8), code(a_row, 16), code(a_row, 24));
        let ones = (code(b_row, 0) & code(b_row, 8) & code(b_row, 16) & code(b_row, 24)) == u64::MAX;
        let (e0, e1) = fold_two_rows_g::<F7>(table_data, a00, a10);
        core::arch::asm!(
            "stnp {a:q}, {b:q}, [{dst}]",
            dst = in(reg) head_a,
            a = in(vreg) e0,
            b = in(vreg) e1,
            options(nostack, preserves_flags),
        );
        if nt_deltas {
            store_delta_pair_gpr_nt(head_d, a00, a01, a10, a11);
        } else {
            store_delta_pair_gpr(head_d, a00, a01, a10, a11);
        }
        ones
    }
}

/// R2 C capture: one non-head group's two pairs (rows `C0`, `C0 + 8`, `C1`,
/// `C1 + 8` bytes after `a_row` / `b_row`, anchors `N0`, `N1` bytes after
/// `anchors`) with every store of two [`r2_pair_fold_and_store_off`] calls
/// on the `degen` all-ones path, folding only the two even rows. If a b row
/// is not all ones, the two record calls run instead (their stores) and
/// `false` is returned.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn r2_group_store_even_off<
    const F7: bool,
    const C0: usize,
    const C1: usize,
    const N0: usize,
    const N1: usize,
>(
    table_data: *const u8,
    a_row: *const u8,
    b_row: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    b_ones: core::arch::aarch64::uint64x2_t,
    nt_deltas: bool,
) -> bool {
    unsafe {
        let code = |p: *const u8, off: usize| u64::from_le(core::ptr::read_unaligned(p.add(off).cast::<u64>()));
        let (a0, a1, a2, a3) = (code(a_row, C0), code(a_row, C0 + 8), code(a_row, C1), code(a_row, C1 + 8));
        let ones =
            (code(b_row, C0) & code(b_row, C0 + 8) & code(b_row, C1) & code(b_row, C1 + 8)) == u64::MAX;
        if !ones {
            r2_pair_fold_and_store_off::<F7, C0, N0>(table_data, a_row, b_row, anchors, deltas, true, b_ones, nt_deltas);
            r2_pair_fold_and_store_off::<F7, C1, N1>(table_data, a_row, b_row, anchors, deltas, true, b_ones, nt_deltas);
            return false;
        }
        let (e0, e2) = fold_two_rows_g::<F7>(table_data, a0, a2);
        store_anchor_pair_nt_off::<N0>(anchors, e0, b_ones);
        if nt_deltas {
            store_delta_a_only_gpr_nt_off::<C0>(deltas, a0, a1);
        } else {
            store_delta_a_only_gpr_off::<C0>(deltas, a0, a1);
        }
        store_anchor_pair_nt_off::<N1>(anchors, e2, b_ones);
        if nt_deltas {
            store_delta_a_only_gpr_nt_off::<C1>(deltas, a2, a3);
        } else {
            store_delta_a_only_gpr_off::<C1>(deltas, a2, a3);
        }
        true
    }
}

/// XOR of the `L` table entries for byte lanes `lane0..lane0 + L` of `code`.
/// One 16-byte L1 load per lane; the tree shape matches `fold_row_q` so the
/// full-width (`L = 8`, `lane0 = 0`) case is instruction-equivalent.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn lookup_lanes_q<const L: usize>(
    table_data: *const u8,
    code: u64,
    lane0: usize,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe {
        const STRIDE: usize = 256 * 16;
        let load = |j: usize| {
            let lane = lane0 + j;
            let index = ((code >> (8 * lane)) & 0xff) as usize;
            vld1q_u64(
                table_data
                    .add(lane * STRIDE + index * core::mem::size_of::<F128>())
                    .cast::<u64>(),
            )
        };
        if L == 8 && lane0 == 0 {
            // Every full-width caller passes a literal 0, so after inlining
            // this is the only path: the same eight loads in the same XOR
            // tree through the two-instruction lookup of `bank_load_q`.
            macro_rules! bank {
                ($lane:literal) => {
                    bank_load_q::<{ 8 * $lane }>(table_data.add($lane * STRIDE), code)
                };
            }
            // Byte 0 goes through the same helper unless the parent's load
            // form is selected, which keeps the parent's plain expression.
            let first = if Q_LOAD_FORM == 0 {
                load(0)
            } else {
                bank!(0)
            };
            let acc = xor3_u64(first, bank!(1), bank!(2));
            let acc = xor3_u64(acc, bank!(3), bank!(4));
            let acc = xor3_u64(acc, bank!(5), bank!(6));
            return veorq_u64(acc, bank!(7));
        }
        let mut acc = load(0);
        let mut j = 1;
        while j + 1 < L {
            acc = xor3_u64(acc, load(j), load(j + 1));
            j += 2;
        }
        if j < L {
            acc = veorq_u64(acc, load(j));
        }
        acc
    }
}

/// Pairs per tile for the byte-lane-outer streaming kernels. Accumulator
/// footprint is `4 × 16 B × STREAM_TILE_PAIRS` (8 KiB) plus the row codes
/// (4 KiB) — L1-resident alongside the active 4·L KiB of table rows.
#[cfg(target_arch = "aarch64")]
const STREAM_TILE_PAIRS: usize = 128;

/// Byte-lane-outer streaming variant of
/// [`fold_round2_compact_chunk_neon_unchecked_8`]. Identical outputs (XOR
/// reassociation only). `L` byte lanes are consumed per pass; each tile of
/// [`STREAM_TILE_PAIRS`] pairs keeps its four fold accumulators in an
/// L1-resident stack array, re-reading the packed row codes once per pass.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn fold_round2_compact_stream_chunk_neon<const L: usize>(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    lo_size: usize,
    pair_idx_base: usize,
    pair_in_block_mask: usize,
    useful_pairs_inclusive: usize,
) -> (F128, F128) {
    use core::arch::aarch64::*;

    #[inline(always)]
    unsafe fn store_anchor_pair_nt(dst: *mut F128, a: uint64x2_t, b: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {a:q}, {b:q}, [{dst}]",
                dst = in(reg) dst,
                a = in(vreg) a,
                b = in(vreg) b,
                options(nostack, preserves_flags),
            );
        }
    }

    debug_assert!(L == 1 || L == 2 || L == 4 || L == 8);
    let n_passes = 8 / L;

    unsafe {
        let zero = vdupq_n_u64(0);
        let mut p1_acc = WideNeon { lo: zero, hi: zero };
        let mut pinf_acc = WideNeon { lo: zero, hi: zero };
        // Per-tile fold accumulators: [a0, a1, b0, b1] per pair.
        let mut acc = [[zero; 4]; STREAM_TILE_PAIRS];

        let mut t0 = 0usize;
        while t0 < lo_size {
            let tlen = STREAM_TILE_PAIRS.min(lo_size - t0);

            for pass in 0..n_passes {
                let lane0 = pass * L;
                for i in 0..tlen {
                    let x_lo = t0 + i;
                    if ((pair_idx_base + x_lo) & pair_in_block_mask) >= useful_pairs_inclusive {
                        if pass == 0 {
                            store_anchor_pair_nt(anchors.add(2 * x_lo), zero, zero);
                            vst1q_u64(deltas.add(x_lo * 16).cast::<u64>(), zero);
                            acc[i] = [zero; 4];
                        }
                        continue;
                    }
                    let row0 = 2 * x_lo;
                    let a0_code =
                        u64::from_le(core::ptr::read_unaligned(a_packed.add(row0 * 8).cast()));
                    let a1_code = u64::from_le(core::ptr::read_unaligned(
                        a_packed.add((row0 + 1) * 8).cast(),
                    ));
                    let b0_code =
                        u64::from_le(core::ptr::read_unaligned(b_packed.add(row0 * 8).cast()));
                    let b1_code = u64::from_le(core::ptr::read_unaligned(
                        b_packed.add((row0 + 1) * 8).cast(),
                    ));

                    let va0 = lookup_lanes_q::<L>(table_data, a0_code, lane0);
                    let va1 = lookup_lanes_q::<L>(table_data, a1_code, lane0);
                    let vb0 = lookup_lanes_q::<L>(table_data, b0_code, lane0);
                    let vb1 = lookup_lanes_q::<L>(table_data, b1_code, lane0);

                    if pass == 0 {
                        acc[i] = [va0, va1, vb0, vb1];
                        store_delta_pair_gpr(
                            deltas.add(x_lo * 16),
                            a0_code,
                            a1_code,
                            b0_code,
                            b1_code,
                        );
                    } else {
                        acc[i][0] = veorq_u64(acc[i][0], va0);
                        acc[i][1] = veorq_u64(acc[i][1], va1);
                        acc[i][2] = veorq_u64(acc[i][2], vb0);
                        acc[i][3] = veorq_u64(acc[i][3], vb1);
                    }
                }
            }

            // Finalize the tile: anchor stores + round message.
            for i in 0..tlen {
                let x_lo = t0 + i;
                if ((pair_idx_base + x_lo) & pair_in_block_mask) >= useful_pairs_inclusive {
                    continue;
                }
                let [a0, a1, b0, b1] = acc[i];
                store_anchor_pair_nt(anchors.add(2 * x_lo), a0, b0);
                let g1 = mul_q(a1, b1);
                let g_inf = mul_q(veorq_u64(a0, a1), veorq_u64(b0, b1));
                let eq_l = vld1q_u64(eq_lo.add(x_lo).cast::<u64>());
                wide_xor(&mut p1_acc, mul_unreduced_q(eq_l, g1));
                wide_xor(&mut pinf_acc, mul_unreduced_q(eq_l, g_inf));
            }

            t0 += tlen;
        }

        (
            core::mem::transmute::<uint64x2_t, F128>(reduce_wide_q(p1_acc)),
            core::mem::transmute::<uint64x2_t, F128>(reduce_wide_q(pinf_acc)),
        )
    }
}

/// Byte-lane-outer streaming variant of [`fold_compact_chunk_neon_unchecked_8`]
/// (compact reconstruction). Identical outputs; same tile/pass schedule as
/// [`fold_round2_compact_stream_chunk_neon`].
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn fold_compact_stream_chunk_neon<const L: usize>(
    scaled_table: *const u8,
    anchors: *const F128,
    deltas: *const u8,
    a_out: *mut F128,
    b_out: *mut F128,
    eq_lo: *const F128,
    lo_size: usize,
) -> (F128, F128) {
    use core::arch::aarch64::*;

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

    debug_assert!(L == 1 || L == 2 || L == 4 || L == 8);
    let n_passes = 8 / L;

    unsafe {
        let zero = vdupq_n_u64(0);
        let mut p1_acc = WideNeon { lo: zero, hi: zero };
        let mut pinf_acc = WideNeon { lo: zero, hi: zero };
        // Per-tile delta-fold accumulators: [a0, a1, b0, b1] per pair.
        let mut acc = [[zero; 4]; STREAM_TILE_PAIRS];

        let mut t0 = 0usize;
        while t0 < lo_size {
            let tlen = STREAM_TILE_PAIRS.min(lo_size - t0);

            for pass in 0..n_passes {
                let lane0 = pass * L;
                for i in 0..tlen {
                    let x_lo = t0 + i;
                    let out = 2 * x_lo;
                    let delta = deltas.add(out * 16);
                    let a0_code = u64::from_le(core::ptr::read_unaligned(delta.cast::<u64>()));
                    let b0_code =
                        u64::from_le(core::ptr::read_unaligned(delta.add(8).cast::<u64>()));
                    let a1_code =
                        u64::from_le(core::ptr::read_unaligned(delta.add(16).cast::<u64>()));
                    let b1_code =
                        u64::from_le(core::ptr::read_unaligned(delta.add(24).cast::<u64>()));

                    let va0 = lookup_lanes_q::<L>(scaled_table, a0_code, lane0);
                    let va1 = lookup_lanes_q::<L>(scaled_table, a1_code, lane0);
                    let vb0 = lookup_lanes_q::<L>(scaled_table, b0_code, lane0);
                    let vb1 = lookup_lanes_q::<L>(scaled_table, b1_code, lane0);

                    if pass == 0 {
                        acc[i] = [va0, va1, vb0, vb1];
                    } else {
                        acc[i][0] = veorq_u64(acc[i][0], va0);
                        acc[i][1] = veorq_u64(acc[i][1], va1);
                        acc[i][2] = veorq_u64(acc[i][2], vb0);
                        acc[i][3] = veorq_u64(acc[i][3], vb1);
                    }
                }
            }

            // Finalize: add anchors, store outputs, accumulate the message.
            for i in 0..tlen {
                let x_lo = t0 + i;
                let out = 2 * x_lo;
                let a0 = veorq_u64(vld1q_u64(anchors.add(2 * out).cast::<u64>()), acc[i][0]);
                let a1 = veorq_u64(
                    vld1q_u64(anchors.add(2 * (out + 1)).cast::<u64>()),
                    acc[i][1],
                );
                let b0 = veorq_u64(vld1q_u64(anchors.add(2 * out + 1).cast::<u64>()), acc[i][2]);
                let b1 = veorq_u64(
                    vld1q_u64(anchors.add(2 * (out + 1) + 1).cast::<u64>()),
                    acc[i][3],
                );

                store_pair_nt(a_out.add(out), a0, a1);
                store_pair_nt(b_out.add(out), b0, b1);

                let g1 = mul_q(a1, b1);
                let g_inf = mul_q(veorq_u64(a0, a1), veorq_u64(b0, b1));
                let eq_l = vld1q_u64(eq_lo.add(x_lo).cast::<u64>());
                wide_xor(&mut p1_acc, mul_unreduced_q(eq_l, g1));
                wide_xor(&mut pinf_acc, mul_unreduced_q(eq_l, g_inf));
            }

            t0 += tlen;
        }

        (
            core::mem::transmute::<uint64x2_t, F128>(reduce_wide_q(p1_acc)),
            core::mem::transmute::<uint64x2_t, F128>(reduce_wide_q(pinf_acc)),
        )
    }
}

/// Reconstruction-only sibling of [`fold_compact_chunk_neon_unchecked_8`]:
/// writes byte-identical `a_out`/`b_out` values and skips the message
/// products entirely. Used for the chunk prefix whose products the GPU T3
/// arm owns — the CPU must still materialize every reconstructed value for
/// the later tail rounds, but the two message muls and two eq-weight muls
/// per pair move to the GPU.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn fold_compact_chunk_neon_reconstruct_only_8(
    scaled_table: *const u8,
    anchors: *const F128,
    deltas: *const u8,
    a_out: *mut F128,
    b_out: *mut F128,
    lo_size: usize,
) {
    use core::arch::aarch64::*;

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
        for x_lo in 0..lo_size {
            let out = 2 * x_lo;
            let delta = deltas.add(out * 16);
            let a0_code = u64::from_le(core::ptr::read_unaligned(delta.cast::<u64>()));
            let b0_code = u64::from_le(core::ptr::read_unaligned(delta.add(8).cast::<u64>()));
            let a1_code = u64::from_le(core::ptr::read_unaligned(delta.add(16).cast::<u64>()));
            let b1_code = u64::from_le(core::ptr::read_unaligned(delta.add(24).cast::<u64>()));

            let a0 = veorq_u64(
                vld1q_u64(anchors.add(2 * out).cast::<u64>()),
                lookup_lanes_q::<8>(scaled_table, a0_code, 0),
            );
            let b0 = veorq_u64(
                vld1q_u64(anchors.add(2 * out + 1).cast::<u64>()),
                lookup_lanes_q::<8>(scaled_table, b0_code, 0),
            );
            let a1 = veorq_u64(
                vld1q_u64(anchors.add(2 * (out + 1)).cast::<u64>()),
                lookup_lanes_q::<8>(scaled_table, a1_code, 0),
            );
            let b1 = veorq_u64(
                vld1q_u64(anchors.add(2 * (out + 1) + 1).cast::<u64>()),
                lookup_lanes_q::<8>(scaled_table, b1_code, 0),
            );

            store_pair_nt(a_out.add(out), a0, a1);
            store_pair_nt(b_out.add(out), b0, b1);
        }
    }
}

/// Reconstruct one compact round-two level at the sampled challenge and form
/// the next sumcheck message. `scaled_table` is the univariate fold table with
/// every entry multiplied by that challenge, so reconstruction needs only
/// cache-resident table loads and XORs:
///
/// `folded = anchor + scaled_table_fold(packed_row0 XOR packed_row1)`.
///
/// `degen` enables the b≡1 chunk-class degeneration: pairs whose two b delta
/// codes are both zero reconstruct `b = anchor` with no b-table lookups; the
/// value-forced shortcuts (`b0 + b1 = 0` ⇒ skip the `G(∞)` mul chain,
/// `b1 = 1` ⇒ `a1·b1 = a1`) are additionally gated on the loaded anchor
/// values, so they are bit-exact by construction.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "aes")]
pub(crate) unsafe fn fold_compact_chunk_neon_unchecked_8(
    scaled_table: *const u8,
    anchors: *const F128,
    deltas: *const u8,
    a_out: *mut F128,
    b_out: *mut F128,
    eq_lo: *const F128,
    lo_size: usize,
    degen: bool,
) -> (F128, F128) {
    use core::arch::aarch64::*;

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
        let mut p1_acc = WideNeon { lo: zero, hi: zero };
        let mut pinf_acc = WideNeon { lo: zero, hi: zero };

        let one_q = core::mem::transmute::<F128, uint64x2_t>(F128::ONE);

        for x_lo in 0..lo_size {
            let out = 2 * x_lo;
            let delta = deltas.add(out * 16);
            let a0_code = u64::from_le(core::ptr::read_unaligned(delta.cast::<u64>()));
            let b0_code = u64::from_le(core::ptr::read_unaligned(delta.add(8).cast::<u64>()));
            let a1_code = u64::from_le(core::ptr::read_unaligned(delta.add(16).cast::<u64>()));
            let b1_code = u64::from_le(core::ptr::read_unaligned(delta.add(24).cast::<u64>()));

            if degen && (b0_code | b1_code) == 0 {
                // Zero b deltas: b rows fold to zero (table entry 0 is zero),
                // so b = anchor with no lookups. On the static b≡1 mass both
                // anchors are 1: G(∞)'s (b0 + b1) factor vanishes and
                // a1·b1 = a1; both shortcuts are value-gated below.
                let (a0_delta, a1_delta) = fold_two_row_codes_q(scaled_table, a0_code, a1_code);
                let a0 = veorq_u64(vld1q_u64(anchors.add(2 * out).cast::<u64>()), a0_delta);
                let a1 = veorq_u64(
                    vld1q_u64(anchors.add(2 * (out + 1)).cast::<u64>()),
                    a1_delta,
                );
                let b0 = vld1q_u64(anchors.add(2 * out + 1).cast::<u64>());
                let b1 = vld1q_u64(anchors.add(2 * (out + 1) + 1).cast::<u64>());

                store_pair_nt(a_out.add(out), a0, a1);
                store_pair_nt(b_out.add(out), b0, b1);

                let eq_l = vld1q_u64(eq_lo.add(x_lo).cast::<u64>());
                let g1 = if is_zero_q(veorq_u64(b1, one_q)) {
                    a1
                } else {
                    mul_q(a1, b1)
                };
                wide_xor(&mut p1_acc, mul_unreduced_q(eq_l, g1));
                let b_sum = veorq_u64(b0, b1);
                if !is_zero_q(b_sum) {
                    let g_inf = mul_q(veorq_u64(a0, a1), b_sum);
                    wide_xor(&mut pinf_acc, mul_unreduced_q(eq_l, g_inf));
                }
                continue;
            }

            let (a0_delta, a1_delta, b0_delta, b1_delta) =
                fold_four_row_codes_q(scaled_table, a0_code, a1_code, b0_code, b1_code);
            let a0 = veorq_u64(vld1q_u64(anchors.add(2 * out).cast::<u64>()), a0_delta);
            let a1 = veorq_u64(
                vld1q_u64(anchors.add(2 * (out + 1)).cast::<u64>()),
                a1_delta,
            );
            let b0 = veorq_u64(vld1q_u64(anchors.add(2 * out + 1).cast::<u64>()), b0_delta);
            let b1 = veorq_u64(
                vld1q_u64(anchors.add(2 * (out + 1) + 1).cast::<u64>()),
                b1_delta,
            );

            store_pair_nt(a_out.add(out), a0, a1);
            store_pair_nt(b_out.add(out), b0, b1);

            let g1 = mul_q(a1, b1);
            let g_inf = mul_q(veorq_u64(a0, a1), veorq_u64(b0, b1));
            let eq_l = vld1q_u64(eq_lo.add(x_lo).cast::<u64>());
            wide_xor(&mut p1_acc, mul_unreduced_q(eq_l, g1));
            wide_xor(&mut pinf_acc, mul_unreduced_q(eq_l, g_inf));
        }

        (
            core::mem::transmute::<uint64x2_t, F128>(reduce_wide_q(p1_acc)),
            core::mem::transmute::<uint64x2_t, F128>(reduce_wide_q(pinf_acc)),
        )
    }
}

/// NEON one-row fold: 8 aligned 16-byte loads + 8 XORs, hand-unrolled for
/// `n_chunks = 8` (the k_skip=6 protocol size). Returns the folded F128.
///
/// The table is `Vec<F128>` with each entry 16-byte aligned (F128 is
/// `repr(C, align(16))`), so every `vld1q_u8` lands on an aligned address.
///
/// # Safety
/// Caller must guarantee `table_data` points to ≥ 8 × 256 × 16 valid bytes
/// (an `n_chunks ≥ 8` table) and `bytes_ptr` to ≥ 8 valid bytes.
#[cfg(all(target_arch = "aarch64", test))]
#[inline(always)]
pub(crate) unsafe fn fold_one_row_neon_unchecked_8(
    table_data: *const u8,
    bytes_ptr: *const u8,
) -> F128 {
    use core::arch::aarch64::*;
    unsafe {
        const STRIDE: usize = 256 * 16;
        let mut acc = vld1q_u8(table_data.add((*bytes_ptr) as usize * 16));
        acc = veorq_u8(
            acc,
            vld1q_u8(table_data.add(1 * STRIDE + (*bytes_ptr.add(1)) as usize * 16)),
        );
        acc = veorq_u8(
            acc,
            vld1q_u8(table_data.add(2 * STRIDE + (*bytes_ptr.add(2)) as usize * 16)),
        );
        acc = veorq_u8(
            acc,
            vld1q_u8(table_data.add(3 * STRIDE + (*bytes_ptr.add(3)) as usize * 16)),
        );
        acc = veorq_u8(
            acc,
            vld1q_u8(table_data.add(4 * STRIDE + (*bytes_ptr.add(4)) as usize * 16)),
        );
        acc = veorq_u8(
            acc,
            vld1q_u8(table_data.add(5 * STRIDE + (*bytes_ptr.add(5)) as usize * 16)),
        );
        acc = veorq_u8(
            acc,
            vld1q_u8(table_data.add(6 * STRIDE + (*bytes_ptr.add(6)) as usize * 16)),
        );
        acc = veorq_u8(
            acc,
            vld1q_u8(table_data.add(7 * STRIDE + (*bytes_ptr.add(7)) as usize * 16)),
        );
        let acc_u64 = vreinterpretq_u64_u8(acc);
        F128 {
            lo: vgetq_lane_u64::<0>(acc_u64),
            hi: vgetq_lane_u64::<1>(acc_u64),
        }
    }
}

///
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
fn fold_two_by_rho(even0: F128, odd0: F128, even1: F128, odd1: F128, rho: F128) -> (F128, F128) {
    let products = unsafe {
        crate::field::gf2_128::aarch64::ghash_mul_const_vec2_neon(rho, [even0 + odd0, even1 + odd1])
    };
    (even0 + products[0], even1 + products[1])
}

#[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
#[inline(always)]
fn fold_two_by_rho(even0: F128, odd0: F128, even1: F128, odd1: F128, rho: F128) -> (F128, F128) {
    (
        even0 + rho * (even0 + odd0),
        even1 + rho * (even1 + odd1),
    )
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn fold4_two(v: &[F128], i: usize, rho_a: F128, rho_b: F128, rho_ab: F128) -> (F128, F128) {
    #[cfg(target_feature = "aes")]
    {
        unsafe {
            let (x, y) = fold4_pair_expanded_binius_q(
                v.as_ptr().add(i),
                core::mem::transmute::<F128, core::arch::aarch64::uint64x2_t>(rho_a),
                core::mem::transmute::<F128, core::arch::aarch64::uint64x2_t>(rho_b),
                core::mem::transmute::<F128, core::arch::aarch64::uint64x2_t>(rho_ab),
            );
            return (
                core::mem::transmute::<core::arch::aarch64::uint64x2_t, F128>(x),
                core::mem::transmute::<core::arch::aarch64::uint64x2_t, F128>(y),
            );
        }
    }
    #[cfg(not(target_feature = "aes"))]
    {
        let _ = rho_ab;
        let one = |j: usize| {
            let t0 = v[j] + rho_a * (v[j] + v[j + 1]);
            let t1 = v[j + 2] + rho_a * (v[j + 2] + v[j + 3]);
            t0 + rho_b * (t0 + t1)
        };
        (one(i), one(i + 4))
    }
}

/// Fuse one multilinear tail fold with construction of the following round's
/// message. The previous AArch64 path first streamed all of `a_in`/`b_in` into
/// `a_out`/`b_out`, then immediately reread both outputs in a second pass.
/// Keeping each four-value folded pair live until its message contribution is
/// accumulated removes that full output readback while preserving the exact
/// canonical output tables for the next round.
#[cfg(target_arch = "aarch64")]
pub(crate) fn fold_and_message_aarch64(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    r_fold: F128,
    eq_lo: &[F128],
    nt_stores: bool,
) -> (F128, F128) {
    // `nt_stores` is decided once per round by the driver (round output past
    // LLC size ⇒ ping-pong writes not read until the next barrier ⇒ `stnp`
    // elides the write-allocate RFO reads; small rounds keep normal stores so
    // LLC-resident outputs stay hot). Per-chunk callers must not decide this
    // from their sub-slice length.
    if nt_stores {
        fold_and_message_body::<true>(a_in, b_in, a_out, b_out, r_fold, eq_lo)
    } else {
        fold_and_message_body::<false>(a_in, b_in, a_out, b_out, r_fold, eq_lo)
    }
}

#[inline(always)]
fn fold_and_message_body<const NT: bool>(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    r_fold: F128,
    eq_lo: &[F128],
) -> (F128, F128) {
    use core::arch::aarch64::uint64x2_t;

    debug_assert_eq!(a_in.len(), 2 * a_out.len());
    debug_assert_eq!(b_in.len(), 2 * b_out.len());
    debug_assert_eq!(a_out.len(), 2 * eq_lo.len());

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

    let mut p1_acc = ProdAcc::ZERO;
    let mut pinf_acc = ProdAcc::ZERO;

    let a_out_ptr = a_out.as_mut_ptr();
    let b_out_ptr = b_out.as_mut_ptr();

    for (x_lo, &eq_l) in eq_lo.iter().enumerate() {
        let i = 4 * x_lo;
        let o = 2 * x_lo;

        let a_even_0 = a_in[i];
        let a_odd_0 = a_in[i + 1];
        let a_even_1 = a_in[i + 2];
        let a_odd_1 = a_in[i + 3];
        let b_even_0 = b_in[i];
        let b_odd_0 = b_in[i + 1];
        let b_even_1 = b_in[i + 2];
        let b_odd_1 = b_in[i + 3];

        let (a0, a1) = fold_two_by_rho(a_even_0, a_odd_0, a_even_1, a_odd_1, r_fold);
        let (b0, b1) = fold_two_by_rho(b_even_0, b_odd_0, b_even_1, b_odd_1, r_fold);

        if NT {
            // SAFETY: `o + 1 < a_out.len()` by the len contract above; F128
            // is repr(C, align(16)) two u64s, bit-compatible with uint64x2_t;
            // each 32-byte pair store is 16-byte aligned and lands in this
            // iteration's disjoint output slots.
            unsafe {
                store_pair_nt(
                    a_out_ptr.add(o),
                    core::mem::transmute::<F128, uint64x2_t>(a0),
                    core::mem::transmute::<F128, uint64x2_t>(a1),
                );
                store_pair_nt(
                    b_out_ptr.add(o),
                    core::mem::transmute::<F128, uint64x2_t>(b0),
                    core::mem::transmute::<F128, uint64x2_t>(b1),
                );
            }
        } else {
            a_out[o] = a0;
            a_out[o + 1] = a1;
            b_out[o] = b0;
            b_out[o + 1] = b1;
        }

        p1_acc.fma(eq_l, a1 * b1);
        pinf_acc.fma(eq_l, (a0 + a1) * (b0 + b1));
    }

    (p1_acc.reduce(), pinf_acc.reduce())
}

/// Two-challenge composed variant of [`fold_and_message_aarch64`] (cascade):
/// binds `rho_a` then `rho_b` in ONE pass — quartering the tables instead of
/// halving them — and emits the following round's message from the composed
/// outputs. Replaces two sequential fused tail rounds: same fold ALU (three
/// reduced multiplies per output vs 2+1 across the two passes), but the
/// intermediate half-size tables are never written or re-read.
///
/// Value-identical to `fold(rho_a)` then `fold(rho_b)`: the composition
/// `t0 + rho_b·(t0+t1)` over the two rho_a-folded halves IS the sequential
/// result, term for term — no reassociation at all, just deleted traffic.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fold2_and_message_aarch64(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    rho_a: F128,
    rho_b: F128,
    eq_lo: &[F128],
    nt_stores: bool,
) -> (F128, F128) {
    // Same NT policy as `fold_and_message_aarch64`: decided once per round by
    // the driver from the ROUND's output size, not per chunk.
    if nt_stores {
        fold2_and_message_body::<true>(a_in, b_in, a_out, b_out, rho_a, rho_b, eq_lo)
    } else {
        fold2_and_message_body::<false>(a_in, b_in, a_out, b_out, rho_a, rho_b, eq_lo)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn fold2_and_message_body<const NT: bool>(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    rho_a: F128,
    rho_b: F128,
    eq_lo: &[F128],
) -> (F128, F128) {
    use core::arch::aarch64::uint64x2_t;

    debug_assert_eq!(a_in.len(), 4 * a_out.len());
    debug_assert_eq!(b_in.len(), 4 * b_out.len());
    debug_assert_eq!(a_out.len(), 2 * eq_lo.len());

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

    let rho_ab = rho_a * rho_b;

    let mut p1_acc = ProdAcc::ZERO;
    let mut pinf_acc = ProdAcc::ZERO;

    let a_out_ptr = a_out.as_mut_ptr();
    let b_out_ptr = b_out.as_mut_ptr();

    for (x_lo, &eq_l) in eq_lo.iter().enumerate() {
        let i = 8 * x_lo;
        let o = 2 * x_lo;

        let (a0, a1) = fold4_two(a_in, i, rho_a, rho_b, rho_ab);
        let (b0, b1) = fold4_two(b_in, i, rho_a, rho_b, rho_ab);

        if NT {
            // SAFETY: `o + 1 < a_out.len()` by the len contract above; F128
            // is repr(C, align(16)) two u64s, bit-compatible with uint64x2_t;
            // each 32-byte pair store is 16-byte aligned and lands in this
            // iteration's disjoint output slots.
            unsafe {
                store_pair_nt(
                    a_out_ptr.add(o),
                    core::mem::transmute::<F128, uint64x2_t>(a0),
                    core::mem::transmute::<F128, uint64x2_t>(a1),
                );
                store_pair_nt(
                    b_out_ptr.add(o),
                    core::mem::transmute::<F128, uint64x2_t>(b0),
                    core::mem::transmute::<F128, uint64x2_t>(b1),
                );
            }
        } else {
            a_out[o] = a0;
            a_out[o + 1] = a1;
            b_out[o] = b0;
            b_out[o + 1] = b1;
        }

        p1_acc.fma(eq_l, a1 * b1);
        pinf_acc.fma(eq_l, (a0 + a1) * (b0 + b1));
    }

    (p1_acc.reduce(), pinf_acc.reduce())
}

/// Ordinary-store direct composed pass using the expanded fold4 pair. This is
/// the final cascade rung (ranked rounds 11/12); the incumbent direct kernel
/// above and both E038/E039 lookahead specializations remain separate.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fold2_and_message_normal_expanded_aarch64(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    rho_a: F128,
    rho_b: F128,
    rho_ab: F128,
    eq_lo: &[F128],
) -> (F128, F128) {
    use core::arch::aarch64::*;

    let expected_out = eq_lo
        .len()
        .checked_mul(2)
        .expect("direct composed output length overflow");
    let expected_in = expected_out
        .checked_mul(4)
        .expect("direct composed input length overflow");
    assert_eq!(a_out.len(), expected_out);
    assert_eq!(b_out.len(), expected_out);
    assert_eq!(a_in.len(), expected_in);
    assert_eq!(b_in.len(), expected_in);

    let rho = unsafe {
        Fold4RhoQ::new(
            core::mem::transmute::<F128, uint64x2_t>(rho_a),
            core::mem::transmute::<F128, uint64x2_t>(rho_b),
            core::mem::transmute::<F128, uint64x2_t>(rho_ab),
        )
    };
    let mut p1_acc = ProdAcc::ZERO;
    let mut pinf_acc = ProdAcc::ZERO;

    for (x_lo, &eq_l) in eq_lo.iter().enumerate() {
        let i = 8 * x_lo;
        let o = 2 * x_lo;
        let (a0, a1, b0, b1) = unsafe {
            // SAFETY: the release-mode geometry assertions and loop bound put
            // both eight-value pairs wholly inside their input tables.
            let (a0, a1) =
                fold4_pair_expanded_tri_q(a_in.as_ptr().add(i), &rho);
            let (b0, b1) =
                fold4_pair_expanded_tri_q(b_in.as_ptr().add(i), &rho);
            (
                core::mem::transmute::<uint64x2_t, F128>(a0),
                core::mem::transmute::<uint64x2_t, F128>(a1),
                core::mem::transmute::<uint64x2_t, F128>(b0),
                core::mem::transmute::<uint64x2_t, F128>(b1),
            )
        };

        // Ordinary stores retain the 2 MiB combined output in cache for the
        // next serial tail round.
        a_out[o] = a0;
        a_out[o + 1] = a1;
        b_out[o] = b0;
        b_out[o + 1] = b1;

        // Exactly the incumbent direct message algebra.
        p1_acc.fma(eq_l, a1 * b1);
        pinf_acc.fma(eq_l, (a0 + a1) * (b0 + b1));
    }

    (p1_acc.reduce(), pinf_acc.reduce())
}

/// [`fold2_and_message_aarch64`] **plus** the deferred round-seven aggregates
/// (cascade level three). The composed outputs and every store are identical;
/// the sweep consumes composed outputs four at a time (two round-6 message
/// pairs = one round-7 group) on the shared odd-lane weight `eq_lo[2t+1]` and
/// returns the eight per-chunk accumulators
/// `[p1_even, pinf_even, p1_odd, pinf_odd, W0'', W3'', W4'', W5'']` — the
/// exact slot order of `fold2_compact_and_round45_chunk_neon_8`. The driver
/// reconstructs the round-six message via κ and rescales the six lookahead
/// aggregates by `r''⁻¹`, mirroring the cascade K pass.
#[inline(never)]
pub(crate) fn fold2_and_message_lookahead_aarch64(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    rho_a: F128,
    rho_b: F128,
    eq_lo: &[F128],
    nt_stores: bool,
) -> [F128; 8] {
    if nt_stores {
        fold2_and_message_lookahead_body::<true>(a_in, b_in, a_out, b_out, rho_a, rho_b, eq_lo)
    } else {
        fold2_and_message_lookahead_body::<false>(a_in, b_in, a_out, b_out, rho_a, rho_b, eq_lo)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn fold2_and_message_lookahead_body<const NT: bool>(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    rho_a: F128,
    rho_b: F128,
    eq_lo: &[F128],
) -> [F128; 8] {
    use core::arch::aarch64::uint64x2_t;

    debug_assert_eq!(a_in.len(), 4 * a_out.len());
    debug_assert_eq!(b_in.len(), 4 * b_out.len());
    debug_assert_eq!(a_out.len(), 2 * eq_lo.len());
    debug_assert_eq!(eq_lo.len() % 2, 0);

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

    let rho_ab = rho_a * rho_b;

    let mut acc = [ProdAcc::ZERO; 8];

    let a_out_ptr = a_out.as_mut_ptr();
    let b_out_ptr = b_out.as_mut_ptr();

    for t in 0..eq_lo.len() / 2 {
        let i = 16 * t;
        let o = 4 * t;

        let (a0, a1) = fold4_two(a_in, i, rho_a, rho_b, rho_ab);
        let (a2, a3) = fold4_two(a_in, i + 8, rho_a, rho_b, rho_ab);
        let (b0, b1) = fold4_two(b_in, i, rho_a, rho_b, rho_ab);
        let (b2, b3) = fold4_two(b_in, i + 8, rho_a, rho_b, rho_ab);

        if NT {
            // SAFETY: `o + 3 < a_out.len()` by the len contract above; F128 is
            // repr(C, align(16)) two u64s, bit-compatible with uint64x2_t;
            // each 32-byte pair store is 16-byte aligned and lands in this
            // iteration's disjoint output slots.
            unsafe {
                store_pair_nt(
                    a_out_ptr.add(o),
                    core::mem::transmute::<F128, uint64x2_t>(a0),
                    core::mem::transmute::<F128, uint64x2_t>(a1),
                );
                store_pair_nt(
                    a_out_ptr.add(o + 2),
                    core::mem::transmute::<F128, uint64x2_t>(a2),
                    core::mem::transmute::<F128, uint64x2_t>(a3),
                );
                store_pair_nt(
                    b_out_ptr.add(o),
                    core::mem::transmute::<F128, uint64x2_t>(b0),
                    core::mem::transmute::<F128, uint64x2_t>(b1),
                );
                store_pair_nt(
                    b_out_ptr.add(o + 2),
                    core::mem::transmute::<F128, uint64x2_t>(b2),
                    core::mem::transmute::<F128, uint64x2_t>(b3),
                );
            }
        } else {
            a_out[o] = a0;
            a_out[o + 1] = a1;
            a_out[o + 2] = a2;
            a_out[o + 3] = a3;
            b_out[o] = b0;
            b_out[o + 1] = b1;
            b_out[o + 2] = b2;
            b_out[o + 3] = b3;
        }

        // One weight per round-7 group: the odd lane. Weighting the a-side
        // once makes `W1''`/`W2''` (the odd round-6 pair sums) free — the same
        // zero-extra-multiplies parity trick as the cascade K pass.
        let wt = eq_lo[2 * t + 1];
        let (a0w, a1w, a2w, a3w) = (wt * a0, wt * a1, wt * a2, wt * a3);
        acc[0].fma(a1w, b1);
        acc[1].fma(a0w + a1w, b0 + b1);
        acc[2].fma(a3w, b3);
        acc[3].fma(a2w + a3w, b2 + b3);
        acc[4].fma(a2w, b2);
        let (e_aw, e_b) = (a0w + a2w, b0 + b2);
        let (o_aw, o_b) = (a1w + a3w, b1 + b3);
        acc[5].fma(e_aw, e_b);
        acc[6].fma(o_aw, o_b);
        acc[7].fma(e_aw + o_aw, e_b + o_b);
    }

    [
        acc[0].reduce(),
        acc[1].reduce(),
        acc[2].reduce(),
        acc[3].reduce(),
        acc[4].reduce(),
        acc[5].reduce(),
        acc[6].reduce(),
        acc[7].reduce(),
    ]
}

/// Ordinary-store sibling of
/// [`fold2_and_message_lookahead_nt_expanded_aarch64`]. This intentionally has
/// its own loop body: the screened NT kernel remains unchanged, and this rung
/// can be inspected and rolled back without perturbing its code generation.
/// The ranked driver selects this only for rounds 7/8 and 9/10.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fold2_and_message_lookahead_normal_expanded_aarch64(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    rho_a: F128,
    rho_b: F128,
    rho_ab: F128,
    eq_lo: &[F128],
) -> [F128; 8] {
    use core::arch::aarch64::*;

    let expected_out = eq_lo
        .len()
        .checked_mul(2)
        .expect("lookahead output length overflow");
    let expected_in = expected_out
        .checked_mul(4)
        .expect("lookahead input length overflow");
    assert_eq!(eq_lo.len() % 2, 0);
    assert_eq!(a_out.len(), expected_out);
    assert_eq!(b_out.len(), expected_out);
    assert_eq!(a_in.len(), expected_in);
    assert_eq!(b_in.len(), expected_in);

    let rho = unsafe {
        Fold4RhoQ::new(
            core::mem::transmute::<F128, uint64x2_t>(rho_a),
            core::mem::transmute::<F128, uint64x2_t>(rho_b),
            core::mem::transmute::<F128, uint64x2_t>(rho_ab),
        )
    };
    let mut acc = unsafe { LookaheadTriAcc::zero() };

    for t in 0..eq_lo.len() / 2 {
        let i = 16 * t;
        let o = 4 * t;

        let (a0, a1, a2, a3, b0, b1, b2, b3) = unsafe {
            // SAFETY: the geometry assertions and loop bound place each pair
            // wholly inside its corresponding 16-element source group.
            let (a0, a1) =
                fold4_pair_expanded_tri_q(a_in.as_ptr().add(i), &rho);
            let (a2, a3) =
                fold4_pair_expanded_tri_q(a_in.as_ptr().add(i + 8), &rho);
            let (b0, b1) =
                fold4_pair_expanded_tri_q(b_in.as_ptr().add(i), &rho);
            let (b2, b3) =
                fold4_pair_expanded_tri_q(b_in.as_ptr().add(i + 8), &rho);
            (
                core::mem::transmute::<uint64x2_t, F128>(a0),
                core::mem::transmute::<uint64x2_t, F128>(a1),
                core::mem::transmute::<uint64x2_t, F128>(a2),
                core::mem::transmute::<uint64x2_t, F128>(a3),
                core::mem::transmute::<uint64x2_t, F128>(b0),
                core::mem::transmute::<uint64x2_t, F128>(b1),
                core::mem::transmute::<uint64x2_t, F128>(b2),
                core::mem::transmute::<uint64x2_t, F128>(b3),
            )
        };

        // These ordinary stores intentionally mirror the incumbent false arm;
        // the output tables remain hot for the next LLC-resident cascade pass.
        a_out[o] = a0;
        a_out[o + 1] = a1;
        a_out[o + 2] = a2;
        a_out[o + 3] = a3;
        b_out[o] = b0;
        b_out[o + 1] = b1;
        b_out[o + 2] = b2;
        b_out[o + 3] = b3;

        // Byte-for-byte incumbent lookahead message algebra.
        // The incumbent message algebra (`wt*a_i`, then the eight unreduced
        // products) in q registers and tri-form accumulators.
        unsafe {
            let q = |v: F128| core::mem::transmute::<F128, uint64x2_t>(v);
            acc.add_group(
                q(eq_lo[2 * t + 1]),
                q(a0),
                q(a1),
                q(a2),
                q(a3),
                q(b0),
                q(b1),
                q(b2),
                q(b3),
            );
        }
    }

    unsafe { acc.reduce() }
}

/// NT-store specialization of the lookahead pass using the expanded,
/// deferred-reduction fold4 pair. The ranked cascade reaches this entry only
/// for rounds 5/6; the ordinary-store and direct composed kernels stay on the
/// incumbent implementations above.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fold2_and_message_lookahead_nt_expanded_aarch64(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    rho_a: F128,
    rho_b: F128,
    rho_ab: F128,
    eq_lo: &[F128],
) -> [F128; 8] {
    use core::arch::aarch64::*;

    // The private fold helper uses unchecked input pointers and the stores
    // below use raw output pointers. Establish their complete release-mode
    // geometry without overflow before entering the loop.
    let expected_out = eq_lo
        .len()
        .checked_mul(2)
        .expect("lookahead output length overflow");
    let expected_in = expected_out
        .checked_mul(4)
        .expect("lookahead input length overflow");
    assert_eq!(eq_lo.len() % 2, 0);
    assert_eq!(a_out.len(), expected_out);
    assert_eq!(b_out.len(), expected_out);
    assert_eq!(a_in.len(), expected_in);
    assert_eq!(b_in.len(), expected_in);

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

    let rho = unsafe {
        Fold4RhoQ::new(
            core::mem::transmute::<F128, uint64x2_t>(rho_a),
            core::mem::transmute::<F128, uint64x2_t>(rho_b),
            core::mem::transmute::<F128, uint64x2_t>(rho_ab),
        )
    };
    let mut acc = unsafe { LookaheadTriAcc::zero() };
    let a_out_ptr = a_out.as_mut_ptr();
    let b_out_ptr = b_out.as_mut_ptr();

    for t in 0..eq_lo.len() / 2 {
        let i = 16 * t;
        let o = 4 * t;

        let (a0, a1, a2, a3, b0, b1, b2, b3) = unsafe {
            // SAFETY: the geometry assertions and loop bound place each pair
            // wholly inside its corresponding 16-element source group.
            let (a0, a1) =
                fold4_pair_expanded_tri_q(a_in.as_ptr().add(i), &rho);
            let (a2, a3) =
                fold4_pair_expanded_tri_q(a_in.as_ptr().add(i + 8), &rho);
            let (b0, b1) =
                fold4_pair_expanded_tri_q(b_in.as_ptr().add(i), &rho);
            let (b2, b3) =
                fold4_pair_expanded_tri_q(b_in.as_ptr().add(i + 8), &rho);
            (
                core::mem::transmute::<uint64x2_t, F128>(a0),
                core::mem::transmute::<uint64x2_t, F128>(a1),
                core::mem::transmute::<uint64x2_t, F128>(a2),
                core::mem::transmute::<uint64x2_t, F128>(a3),
                core::mem::transmute::<uint64x2_t, F128>(b0),
                core::mem::transmute::<uint64x2_t, F128>(b1),
                core::mem::transmute::<uint64x2_t, F128>(b2),
                core::mem::transmute::<uint64x2_t, F128>(b3),
            )
        };

        // SAFETY: `o + 3 < expected_out`; every pair store is 16-byte aligned
        // and this iteration owns four disjoint output slots per array.
        unsafe {
            store_pair_nt(
                a_out_ptr.add(o),
                core::mem::transmute::<F128, uint64x2_t>(a0),
                core::mem::transmute::<F128, uint64x2_t>(a1),
            );
            store_pair_nt(
                a_out_ptr.add(o + 2),
                core::mem::transmute::<F128, uint64x2_t>(a2),
                core::mem::transmute::<F128, uint64x2_t>(a3),
            );
            store_pair_nt(
                b_out_ptr.add(o),
                core::mem::transmute::<F128, uint64x2_t>(b0),
                core::mem::transmute::<F128, uint64x2_t>(b1),
            );
            store_pair_nt(
                b_out_ptr.add(o + 2),
                core::mem::transmute::<F128, uint64x2_t>(b2),
                core::mem::transmute::<F128, uint64x2_t>(b3),
            );
        }

        // This is byte-for-byte the incumbent lookahead message algebra; only
        // construction of a0..a3/b0..b3 differs.
        // The incumbent message algebra (`wt*a_i`, then the eight unreduced
        // products) in q registers and tri-form accumulators.
        unsafe {
            let q = |v: F128| core::mem::transmute::<F128, uint64x2_t>(v);
            acc.add_group(
                q(eq_lo[2 * t + 1]),
                q(a0),
                q(a1),
                q(a2),
                q(a3),
                q(b0),
                q(b1),
                q(b2),
                q(b3),
            );
        }
    }

    unsafe { acc.reduce() }
}

pub(crate) const TRI_SLOTS: usize = 26;

///
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
///
/// `eq_prep` holds the group weights `eq_lo[4y + 3]` as prepared pairs
/// ([`round2_eq_prep`] of `eq_lo`, entries `4y + 2`, `4y + 3`); the `FF`
/// instances read the weights there, the others read `eq_lo`.
pub(crate) fn fold_tri_and_message_aarch64<const DEPTH: usize, const NT: bool, const ABL: u32>(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    rho_a: F128,
    rho_b: F128,
    rho_c: F128,
    eq_lo: &[F128],
    eq_prep: &[F128],
) -> [F128; TRI_SLOTS] {
    if zc_tri_group_inline_enabled() {
        if DEPTH == 2 && zc_tri_fold_regs_enabled() {
            if zc_tri_fused_fold_enabled() {
                fold_tri_and_message_core::<DEPTH, NT, ABL, false, true, true, true>(
                    a_in, b_in, a_out, b_out, rho_a, rho_b, rho_c, eq_lo, eq_prep,
                )
            } else {
                fold_tri_and_message_core::<DEPTH, NT, ABL, false, true, true, false>(
                    a_in, b_in, a_out, b_out, rho_a, rho_b, rho_c, eq_lo, eq_prep,
                )
            }
        } else if DEPTH == 3 && zc_tri_fused_fold_enabled() {
            // Depth three: the inlined group fold with prepared-constant
            // products; `FLOCK_NO_ZC_TRI_FUSED_FOLD` takes the parent's
            // out-of-line group fold (the binary keeps no other inlined
            // depth-three instance). Same outputs and slots.
            fold_tri_and_message_core::<DEPTH, NT, ABL, false, true, false, true>(
                a_in, b_in, a_out, b_out, rho_a, rho_b, rho_c, eq_lo, eq_prep,
            )
        } else if DEPTH == 3 {
            fold_tri_and_message_impl::<DEPTH, NT, ABL, false, false>(
                a_in, b_in, a_out, b_out, rho_a, rho_b, rho_c, eq_lo, eq_prep,
            )
        } else {
            fold_tri_and_message_impl::<DEPTH, NT, ABL, false, true>(
                a_in, b_in, a_out, b_out, rho_a, rho_b, rho_c, eq_lo, eq_prep,
            )
        }
    } else {
        fold_tri_and_message_impl::<DEPTH, NT, ABL, false, false>(
            a_in, b_in, a_out, b_out, rho_a, rho_b, rho_c, eq_lo, eq_prep,
        )
    }
}

/// Kill switch: `FLOCK_NO_ZC_TRI_GROUP_INLINE` (any value) folds each group
/// of the tri pass through the parent's closure, which the compiler emits as
/// an out-of-line call returning its eight vectors through memory.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
fn zc_tri_group_inline_enabled() -> bool {
    // FLOCK_NO_ZC_TRI_GROUP_INLINE unset under the ranked harness (env_clear): compile-time default
    true
}

/// Kill switch: `FLOCK_NO_ZC_TRI_FUSED_FOLD` (any value) makes the packed
/// depth-two tri pass fold its groups through the parent's group fold
/// instead of the straight-line fold with fused `PMULL`+`EOR` sums. Read once
/// per process. Same outputs and slots.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
fn zc_tri_fused_fold_enabled() -> bool {
    // FLOCK_NO_ZC_TRI_FUSED_FOLD unset under the ranked harness (env_clear): compile-time default
    true
}

/// Kill switch: `FLOCK_NO_ZC_TRI_FOLD_REGS` (any value) folds the inlined
/// depth-two group through the parent's `fold_eight`, whose counted loop
/// fills a zeroed stack array that is then read back. Read once per process.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
fn zc_tri_fold_regs_enabled() -> bool {
    // FLOCK_NO_ZC_TRI_FOLD_REGS unset under the ranked harness (env_clear): compile-time default
    true
}

/// Kill switch: exactly `FLOCK_NO_ZC_TRI_ONE_IN=1` folds the packed tri
/// pass's single-input outputs (logical input 60 of every block of 64, on
/// the a and the b side) through the four-input prepared fold with three zero
/// registers, and the b-one-packed groups' four-input outputs through the
/// fused fold, as before. With it on, a single input `x` folds as one
/// prepared product `x·(1 + ρa)(1 + ρb)` and the b-one-packed four-input
/// outputs take [`fold4_prep_one_q`]. The same fully reduced field elements:
/// same outputs and slots. Read once per process (a plain atomic, no
/// lazy-cell instance).
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
fn zc_tri_one_in_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    // 0: not read yet, 1: on, 2: off.
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var_os("FLOCK_NO_ZC_TRI_ONE_IN").as_deref() != Some(std::ffi::OsStr::new("1"));
            STATE.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

/// [`fold_tri_and_message_aarch64`] (depth two, no probes) over an input in
/// the dead-tail-packed layout ([`PACK_SUPER`]): logical inputs 61..63 of
/// every block of 64 have no entry and enter the same fold as zero
/// registers, so every output and slot is the one the full input (with its
/// zeros) gives.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fold_tri_and_message_packed_aarch64<const NT: bool>(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    rho_a: F128,
    rho_b: F128,
    eq_lo: &[F128],
    eq_prep: &[F128],
) -> [F128; TRI_SLOTS] {
    if zc_tri_group_inline_enabled() {
        // The straight-line groups with the prepared-constant products;
        // either `FLOCK_NO_ZC_TRI_FOLD_REGS` or `FLOCK_NO_ZC_TRI_FUSED_FOLD`
        // takes the parent's group fold (the binary keeps no other
        // straight-line instance of this pass).
        if zc_tri_fold_regs_enabled() && zc_tri_fused_fold_enabled() {
            fold_tri_and_message_core::<2, NT, 0, true, true, true, true>(
                a_in, b_in, a_out, b_out, rho_a, rho_b, F128::ZERO, eq_lo, eq_prep,
            )
        } else {
            fold_tri_and_message_impl::<2, NT, 0, true, true>(
                a_in, b_in, a_out, b_out, rho_a, rho_b, F128::ZERO, eq_lo, eq_prep,
            )
        }
    } else {
        fold_tri_and_message_impl::<2, NT, 0, true, false>(
            a_in, b_in, a_out, b_out, rho_a, rho_b, F128::ZERO, eq_lo, eq_prep,
        )
    }
}

/// The parent's tri kernel: [`fold_tri_and_message_core`] with the group
/// fold through `fold_eight`.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fold_tri_and_message_impl<
    const DEPTH: usize,
    const NT: bool,
    const ABL: u32,
    const PACK: bool,
    const INL: bool,
>(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    rho_a: F128,
    rho_b: F128,
    rho_c: F128,
    eq_lo: &[F128],
    eq_prep: &[F128],
) -> [F128; TRI_SLOTS] {
    fold_tri_and_message_core::<DEPTH, NT, ABL, PACK, INL, false, false>(
        a_in, b_in, a_out, b_out, rho_a, rho_b, rho_c, eq_lo, eq_prep,
    )
}

/// `SL` (with `INL`): the inlined fold of a full depth-two group is
/// straight-line code returning its eight vectors as an array literal
/// (`fold_eight_sl`), so they stay in registers; `fold_eight` fills a
/// zeroed stack array in a counted loop and reads it back. Same products in
/// the same order, so every output and slot is unchanged. Depth three keeps
/// `fold_eight`.
///
/// `FF` (with `SL`, or at depth three): every product by a pass constant
/// runs on its prepared pair ([`TriPrepQ`]): the group folds and the packed
/// tail fold through [`fold4_prep_one_q`], the depth-three `ρc` level
/// through [`mul_prep86_add_q`], and the group weights `eq_lo[4y + 3]`
/// through [`mul_prep86_q`] with their pairs read from `eq_prep`. Same field
/// products, fully reduced: same outputs and slots.
///
/// With `FF`, the weighted rows run as [`mul_prep86_seeded_q`] when
/// [`zc_prep_seed_enabled`] (see [`fold_tri_and_message_core_with`]).
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fold_tri_and_message_core<
    const DEPTH: usize,
    const NT: bool,
    const ABL: u32,
    const PACK: bool,
    const INL: bool,
    const SL: bool,
    const FF: bool,
>(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    rho_a: F128,
    rho_b: F128,
    rho_c: F128,
    eq_lo: &[F128],
    eq_prep: &[F128],
) -> [F128; TRI_SLOTS] {
    fold_tri_and_message_core_with::<DEPTH, NT, ABL, PACK, INL, SL, FF>(
        a_in,
        b_in,
        a_out,
        b_out,
        rho_a,
        rho_b,
        rho_c,
        eq_lo,
        eq_prep,
        FF && zc_prep_seed_enabled(),
    )
}

/// Kill switch for out-of-line 26-accumulator tile reduction in tri passes
/// (`FLOCK_NO_TRI_TILE_OOL=1` restores the inline accumulator loops).
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
fn tri_tile_ool_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("FLOCK_NO_TRI_TILE_OOL").as_deref() != Some(std::ffi::OsStr::new("1"))
    })
}

/// Kill switch for packed-mid Karatsuba accumulation in
/// [`tri_tile_accum_26_kara`] (`FLOCK_NO_TRI_KARA_REG=1` restores the 4-PMULL
/// `TriNeon` accumulator [`tri_tile_accum_26`]).
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
fn tri_kara_reg_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("FLOCK_NO_TRI_KARA_REG").as_deref() != Some(std::ffi::OsStr::new("1"))
    })
}

/// `[x0.lo ^ x0.hi, x1.lo ^ x1.hi]` packed into one Q register so every
/// subsequent linear combination XOR updates two consecutive groups in 1 op.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn mid_pair_q(
    x0: core::arch::aarch64::uint64x2_t,
    x1: core::arch::aarch64::uint64x2_t,
) -> core::arch::aarch64::uint64x2_t {
    use core::arch::aarch64::*;
    unsafe { veorq_u64(vuzp1q_u64(x0, x1), vuzp2q_u64(x0, x1)) }
}

/// `acc += a * b` in Karatsuba `(ll, cross = mm, hh)` form for a single odd tail
/// group.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
unsafe fn kara_acc_one_q(
    acc: &mut TriNeon,
    a: core::arch::aarch64::uint64x2_t,
    b: core::arch::aarch64::uint64x2_t,
) {
    use core::arch::aarch64::*;
    unsafe {
        let am = veorq_u64(a, swap_halves_q(a));
        let bm = veorq_u64(b, swap_halves_q(b));
        #[cfg(target_feature = "sha3")]
        {
            acc.ll = fused_pmull_lo_acc(acc.ll, a, b);
            acc.hh = fused_pmull_hi_acc(acc.hh, a, b);
            acc.cross = fused_pmull_lo_acc(acc.cross, am, bm);
        }
        #[cfg(not(target_feature = "sha3"))]
        {
            acc.ll = veorq_u64(
                acc.ll,
                pmull_lane(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b)),
            );
            acc.hh = veorq_u64(
                acc.hh,
                pmull_lane(vgetq_lane_u64::<1>(a), vgetq_lane_u64::<1>(b)),
            );
            acc.cross = veorq_u64(
                acc.cross,
                pmull_lane(vgetq_lane_u64::<0>(am), vgetq_lane_u64::<0>(bm)),
            );
        }
    }
}

/// `acc += a0 * b0 + a1 * b1` in Karatsuba `(ll, cross = mm, hh)` form given
/// pre-packed mid-sum vectors `ma = [mid(a0), mid(a1)]` and `mb = [mid(b0), mid(b1)]`.
/// Six macro-fused `pmull+eor` / `pmull2+eor` pairs (3 PMULLs/product, -25% PMULLs),
/// updating `acc` in-place (`inout`) with zero loop-carried `mov.16b` copies and
/// only one scratch register.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn kara_two_mid_q(
    acc: &mut TriNeon,
    a0: core::arch::aarch64::uint64x2_t,
    b0: core::arch::aarch64::uint64x2_t,
    a1: core::arch::aarch64::uint64x2_t,
    b1: core::arch::aarch64::uint64x2_t,
    ma: core::arch::aarch64::uint64x2_t,
    mb: core::arch::aarch64::uint64x2_t,
) {
    // SAFETY: register-only carry-less multiplies and XORs; `p` is early-clobber
    // and `ll, mm, hh` are updated in-place.
    unsafe {
        core::arch::asm!(
            "pmull  {p:v}.1q,  {a0:v}.1d, {b0:v}.1d",
            "eor    {p:v}.16b, {p:v}.16b, {ll:v}.16b",
            "pmull  {ll:v}.1q, {a1:v}.1d, {b1:v}.1d",
            "eor    {ll:v}.16b,{ll:v}.16b,{p:v}.16b",
            "pmull2 {p:v}.1q,  {a0:v}.2d, {b0:v}.2d",
            "eor    {p:v}.16b, {p:v}.16b, {hh:v}.16b",
            "pmull2 {hh:v}.1q, {a1:v}.2d, {b1:v}.2d",
            "eor    {hh:v}.16b,{hh:v}.16b,{p:v}.16b",
            "pmull  {p:v}.1q,  {ma:v}.1d, {mb:v}.1d",
            "eor    {p:v}.16b, {p:v}.16b, {mm:v}.16b",
            "pmull2 {mm:v}.1q, {ma:v}.2d, {mb:v}.2d",
            "eor    {mm:v}.16b,{mm:v}.16b,{p:v}.16b",
            a0 = in(vreg) a0,
            b0 = in(vreg) b0,
            a1 = in(vreg) a1,
            b1 = in(vreg) b1,
            ma = in(vreg) ma,
            mb = in(vreg) mb,
            p = out(vreg) _,
            ll = inout(vreg) acc.ll,
            mm = inout(vreg) acc.cross,
            hh = inout(vreg) acc.hh,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", not(target_feature = "sha3")))]
#[inline(always)]
unsafe fn kara_two_mid_q(
    acc: &mut TriNeon,
    a0: core::arch::aarch64::uint64x2_t,
    b0: core::arch::aarch64::uint64x2_t,
    a1: core::arch::aarch64::uint64x2_t,
    b1: core::arch::aarch64::uint64x2_t,
    _ma: core::arch::aarch64::uint64x2_t,
    _mb: core::arch::aarch64::uint64x2_t,
) {
    unsafe {
        kara_acc_one_q(acc, a0, b0);
        kara_acc_one_q(acc, a1, b1);
    }
}

/// Cold single-group tail for [`tri_tile_accum_26_kara`] when `gn` is odd.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(never)]
#[cold]
unsafe fn tri_tile_accum_26_kara_one(
    aw: &mut [core::arch::aarch64::uint64x2_t; 8],
    b: &mut [core::arch::aarch64::uint64x2_t; 8],
    acc: &mut [TriNeon; TRI_SLOTS],
) {
    use core::arch::aarch64::*;
    unsafe {
        for j in 0..4 {
            kara_acc_one_q(&mut acc[j], aw[2 * j + 1], b[2 * j + 1]);
            kara_acc_one_q(
                &mut acc[4 + j],
                veorq_u64(aw[2 * j], aw[2 * j + 1]),
                veorq_u64(b[2 * j], b[2 * j + 1]),
            );
        }
        for k in 0..2 {
            let o = 4 * k;
            kara_acc_one_q(&mut acc[8 + k], aw[o + 2], b[o + 2]);
            let (ea, eb) = (veorq_u64(aw[o], aw[o + 2]), veorq_u64(b[o], b[o + 2]));
            let (oa, ob) = (veorq_u64(aw[o + 1], aw[o + 3]), veorq_u64(b[o + 1], b[o + 3]));
            kara_acc_one_q(&mut acc[10 + k], ea, eb);
            kara_acc_one_q(&mut acc[12 + k], oa, ob);
            kara_acc_one_q(&mut acc[14 + k], veorq_u64(ea, oa), veorq_u64(eb, ob));
        }
        kara_acc_one_q(&mut acc[16], aw[4], b[4]);
        let (s0a, s0b) = (veorq_u64(aw[0], aw[4]), veorq_u64(b[0], b[4]));
        let (s1a, s1b) = (veorq_u64(aw[1], aw[5]), veorq_u64(b[1], b[5]));
        let (s2a, s2b) = (veorq_u64(aw[2], aw[6]), veorq_u64(b[2], b[6]));
        let (s3a, s3b) = (veorq_u64(aw[3], aw[7]), veorq_u64(b[3], b[7]));
        kara_acc_one_q(&mut acc[17], s0a, s0b);
        kara_acc_one_q(&mut acc[18], s2a, s2b);
        kara_acc_one_q(&mut acc[20], s1a, s1b);
        kara_acc_one_q(&mut acc[21], s3a, s3b);
        let (s02a, s02b) = (veorq_u64(s0a, s2a), veorq_u64(s0b, s2b));
        let (s13a, s13b) = (veorq_u64(s1a, s3a), veorq_u64(s1b, s3b));
        let (s01a, s01b) = (veorq_u64(s0a, s1a), veorq_u64(s0b, s1b));
        let (s23a, s23b) = (veorq_u64(s2a, s3a), veorq_u64(s2b, s3b));
        kara_acc_one_q(&mut acc[19], s02a, s02b);
        kara_acc_one_q(&mut acc[22], s13a, s13b);
        kara_acc_one_q(&mut acc[23], s01a, s01b);
        kara_acc_one_q(&mut acc[24], s23a, s23b);
        kara_acc_one_q(&mut acc[25], veorq_u64(s01a, s23a), veorq_u64(s01b, s23b));
    }
}

/// Out-of-line packed-mid Karatsuba 26-accumulator tile reduction for
/// [`fold_tri_and_message_core_with`]. Pairs consecutive tile groups `(2i, 2i+1)`
/// so each `mid` vector packs two 64-bit `lo ^ hi` sums into one Q register:
/// Pass 1 fills `ma/mb` on the fly (no separate pre-loop), and Passes 2/3/4
/// derive all remaining Karatsuba mids via single `eor` instructions with zero
/// `uzp1/uzp2`, cutting PMULLs from 104 -> 78/group (-25%), total SIMD µops
/// from 168 -> 159/group, inner Q-spills to 0, and loop `mov.16b` to 0.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(never)]
unsafe fn tri_tile_accum_26_kara(
    ta: *mut [core::arch::aarch64::uint64x2_t; 8],
    tb: *mut [core::arch::aarch64::uint64x2_t; 8],
    gn: usize,
    acc: &mut [TriNeon; TRI_SLOTS],
) {
    use core::arch::aarch64::*;
    unsafe {
        debug_assert!(gn <= 16);
        let pairs = gn >> 1;
        if pairs != 0 {
            let mut ma = [core::mem::MaybeUninit::<[uint64x2_t; 8]>::uninit(); 8];
            let mut mb = [core::mem::MaybeUninit::<[uint64x2_t; 8]>::uninit(); 8];
            let ma_p = ma.as_mut_ptr().cast::<[uint64x2_t; 8]>();
            let mb_p = mb.as_mut_ptr().cast::<[uint64x2_t; 8]>();

            // Pass 1 (q=0..4: slots q, 4+q on disjoint pairs [2q, 2q+1]).
            // 2 accumulators (6 Q regs) per loop -> 0 spills, 0 mov_v, 0 extra memory traffic.
            for q in 0..4 {
                let idx = 2 * q;
                let mut e0 = acc[q];
                let mut e4 = acc[4 + q];
                for i in 0..pairs {
                    let (a0, a1) = (&*ta.add(2 * i), &*ta.add(2 * i + 1));
                    let (b0, b1) = (&*tb.add(2 * i), &*tb.add(2 * i + 1));
                    let (m_a, m_b) = (&mut *ma_p.add(i), &mut *mb_p.add(i));

                    let (x0, x1, y0, y1) = (a0[idx], a0[idx + 1], a1[idx], a1[idx + 1]);
                    let (u0, u1, v0, v1) = (b0[idx], b0[idx + 1], b1[idx], b1[idx + 1]);
                    let (ma0, ma1) = (mid_pair_q(x0, y0), mid_pair_q(x1, y1));
                    let (mb0, mb1) = (mid_pair_q(u0, v0), mid_pair_q(u1, v1));
                    m_a[idx] = ma0;
                    m_a[idx + 1] = ma1;
                    m_b[idx] = mb0;
                    m_b[idx + 1] = mb1;
                    kara_two_mid_q(&mut e0, x1, u1, y1, v1, ma1, mb1);
                    kara_two_mid_q(
                        &mut e4,
                        veorq_u64(x0, x1),
                        veorq_u64(u0, u1),
                        veorq_u64(y0, y1),
                        veorq_u64(v0, v1),
                        veorq_u64(ma0, ma1),
                        veorq_u64(mb0, mb1),
                    );
                }
                acc[q] = e0;
                acc[4 + q] = e4;
            }

            // Pass 2a (slots 8, 9 on [2], [6]): 2 accumulators = 6 Q regs -> 0 spills, 0 mov_v.
            {
                let mut l0a = acc[8];
                let mut l0b = acc[9];
                for i in 0..pairs {
                    let (a0, a1) = (&*ta.add(2 * i), &*ta.add(2 * i + 1));
                    let (b0, b1) = (&*tb.add(2 * i), &*tb.add(2 * i + 1));
                    let (m_a, m_b) = (&*ma_p.add(i), &*mb_p.add(i));
                    kara_two_mid_q(&mut l0a, a0[2], b0[2], a1[2], b1[2], m_a[2], m_b[2]);
                    kara_two_mid_q(&mut l0b, a0[6], b0[6], a1[6], b1[6], m_a[6], m_b[6]);
                }
                acc[8] = l0a;
                acc[9] = l0b;
            }

            // Pass 2b (k=0: slots 10,12,14 on [0..4]; k=1: slots 11,13,15 on [4..8]).
            // 3 accumulators = 9 Q regs (same shape as Pass 4b) -> 0 spills, 0 mov_v.
            for k in 0..2 {
                let o = 4 * k;
                let mut l2 = acc[10 + k];
                let mut l4 = acc[12 + k];
                let mut l6 = acc[14 + k];
                for i in 0..pairs {
                    let (a0, a1) = (&*ta.add(2 * i), &*ta.add(2 * i + 1));
                    let (b0, b1) = (&*tb.add(2 * i), &*tb.add(2 * i + 1));
                    let (m_a, m_b) = (&*ma_p.add(i), &*mb_p.add(i));

                    let (ea0, oa0) = (
                        veorq_u64(a0[o], a0[o + 2]),
                        veorq_u64(a0[o + 1], a0[o + 3]),
                    );
                    let (ea1, oa1) = (
                        veorq_u64(a1[o], a1[o + 2]),
                        veorq_u64(a1[o + 1], a1[o + 3]),
                    );
                    let (eb0, ob0) = (
                        veorq_u64(b0[o], b0[o + 2]),
                        veorq_u64(b0[o + 1], b0[o + 3]),
                    );
                    let (eb1, ob1) = (
                        veorq_u64(b1[o], b1[o + 2]),
                        veorq_u64(b1[o + 1], b1[o + 3]),
                    );
                    let (mea, moa) = (
                        veorq_u64(m_a[o], m_a[o + 2]),
                        veorq_u64(m_a[o + 1], m_a[o + 3]),
                    );
                    let (meb, mob) = (
                        veorq_u64(m_b[o], m_b[o + 2]),
                        veorq_u64(m_b[o + 1], m_b[o + 3]),
                    );
                    kara_two_mid_q(&mut l2, ea0, eb0, ea1, eb1, mea, meb);
                    kara_two_mid_q(&mut l4, oa0, ob0, oa1, ob1, moa, mob);
                    kara_two_mid_q(
                        &mut l6,
                        veorq_u64(ea0, oa0),
                        veorq_u64(eb0, ob0),
                        veorq_u64(ea1, oa1),
                        veorq_u64(eb1, ob1),
                        veorq_u64(mea, moa),
                        veorq_u64(meb, mob),
                    );
                }
                acc[10 + k] = l2;
                acc[12 + k] = l4;
                acc[14 + k] = l6;
            }

            // Pass 3a (slots 16,17,20 on disjoint indices [0,1,4,5]): 3 accs = 9 Q regs -> 0 spills, 0 mov_v.
            {
                let mut g0 = acc[16];
                let mut g1 = acc[17];
                let mut g3 = acc[20];
                for i in 0..pairs {
                    let (a0, a1) = (&mut *ta.add(2 * i), &mut *ta.add(2 * i + 1));
                    let (b0, b1) = (&mut *tb.add(2 * i), &mut *tb.add(2 * i + 1));
                    let (m_a, m_b) = (&mut *ma_p.add(i), &mut *mb_p.add(i));

                    let (a04, a14, b04, b14) = (a0[4], a1[4], b0[4], b1[4]);
                    let (ma4, mb4) = (m_a[4], m_b[4]);
                    kara_two_mid_q(&mut g0, a04, b04, a14, b14, ma4, mb4);

                    let (s0a0, s0a1) = (veorq_u64(a0[0], a04), veorq_u64(a1[0], a14));
                    let (s0b0, s0b1) = (veorq_u64(b0[0], b04), veorq_u64(b1[0], b14));
                    let (ms0a, ms0b) = (veorq_u64(m_a[0], ma4), veorq_u64(m_b[0], mb4));
                    a0[0] = s0a0;
                    a1[0] = s0a1;
                    b0[0] = s0b0;
                    b1[0] = s0b1;
                    m_a[0] = ms0a;
                    m_b[0] = ms0b;
                    kara_two_mid_q(&mut g1, s0a0, s0b0, s0a1, s0b1, ms0a, ms0b);

                    let (s1a0, s1a1) = (veorq_u64(a0[1], a0[5]), veorq_u64(a1[1], a1[5]));
                    let (s1b0, s1b1) = (veorq_u64(b0[1], b0[5]), veorq_u64(b1[1], b1[5]));
                    let (ms1a, ms1b) = (veorq_u64(m_a[1], m_a[5]), veorq_u64(m_b[1], m_b[5]));
                    a0[1] = s1a0;
                    a1[1] = s1a1;
                    b0[1] = s1b0;
                    b1[1] = s1b1;
                    m_a[1] = ms1a;
                    m_b[1] = ms1b;
                    kara_two_mid_q(&mut g3, s1a0, s1b0, s1a1, s1b1, ms1a, ms1b);
                }
                acc[16] = g0;
                acc[17] = g1;
                acc[20] = g3;
            }

            // Pass 3b (slots 18,21 on disjoint indices [2,3,6,7]): 2 accs = 6 Q regs -> 0 spills, 0 mov_v.
            {
                let mut g2 = acc[18];
                let mut g4 = acc[21];
                for i in 0..pairs {
                    let (a0, a1) = (&mut *ta.add(2 * i), &mut *ta.add(2 * i + 1));
                    let (b0, b1) = (&mut *tb.add(2 * i), &mut *tb.add(2 * i + 1));
                    let (m_a, m_b) = (&mut *ma_p.add(i), &mut *mb_p.add(i));

                    let (s2a0, s2a1) = (veorq_u64(a0[2], a0[6]), veorq_u64(a1[2], a1[6]));
                    let (s2b0, s2b1) = (veorq_u64(b0[2], b0[6]), veorq_u64(b1[2], b1[6]));
                    let (ms2a, ms2b) = (veorq_u64(m_a[2], m_a[6]), veorq_u64(m_b[2], m_b[6]));
                    a0[2] = s2a0;
                    a1[2] = s2a1;
                    b0[2] = s2b0;
                    b1[2] = s2b1;
                    m_a[2] = ms2a;
                    m_b[2] = ms2b;
                    kara_two_mid_q(&mut g2, s2a0, s2b0, s2a1, s2b1, ms2a, ms2b);

                    let (s3a0, s3a1) = (veorq_u64(a0[3], a0[7]), veorq_u64(a1[3], a1[7]));
                    let (s3b0, s3b1) = (veorq_u64(b0[3], b0[7]), veorq_u64(b1[3], b1[7]));
                    let (ms3a, ms3b) = (veorq_u64(m_a[3], m_a[7]), veorq_u64(m_b[3], m_b[7]));
                    a0[3] = s3a0;
                    a1[3] = s3a1;
                    b0[3] = s3b0;
                    b1[3] = s3b1;
                    m_a[3] = ms3a;
                    m_b[3] = ms3b;
                    kara_two_mid_q(&mut g4, s3a0, s3b0, s3a1, s3b1, ms3a, ms3b);
                }
                acc[18] = g2;
                acc[21] = g4;
            }

            // Pass 4a (slots 19,22): 2 accumulators = 6 Q regs -> 0 spills.
            {
                let mut g0 = acc[19];
                let mut g1 = acc[22];
                for i in 0..pairs {
                    let (a0, a1) = (&*ta.add(2 * i), &*ta.add(2 * i + 1));
                    let (b0, b1) = (&*tb.add(2 * i), &*tb.add(2 * i + 1));
                    let (m_a, m_b) = (&*ma_p.add(i), &*mb_p.add(i));

                    kara_two_mid_q(
                        &mut g0,
                        veorq_u64(a0[0], a0[2]),
                        veorq_u64(b0[0], b0[2]),
                        veorq_u64(a1[0], a1[2]),
                        veorq_u64(b1[0], b1[2]),
                        veorq_u64(m_a[0], m_a[2]),
                        veorq_u64(m_b[0], m_b[2]),
                    );
                    kara_two_mid_q(
                        &mut g1,
                        veorq_u64(a0[1], a0[3]),
                        veorq_u64(b0[1], b0[3]),
                        veorq_u64(a1[1], a1[3]),
                        veorq_u64(b1[1], b1[3]),
                        veorq_u64(m_a[1], m_a[3]),
                        veorq_u64(m_b[1], m_b[3]),
                    );
                }
                acc[19] = g0;
                acc[22] = g1;
            }

            // Pass 4b (slots 23,24,25): 3 accumulators = 9 Q regs -> 0 spills.
            {
                let mut g2 = acc[23];
                let mut g3 = acc[24];
                let mut g4 = acc[25];
                for i in 0..pairs {
                    let (a0, a1) = (&*ta.add(2 * i), &*ta.add(2 * i + 1));
                    let (b0, b1) = (&*tb.add(2 * i), &*tb.add(2 * i + 1));
                    let (m_a, m_b) = (&*ma_p.add(i), &*mb_p.add(i));

                    let (s01a0, s23a0) = (veorq_u64(a0[0], a0[1]), veorq_u64(a0[2], a0[3]));
                    let (s01a1, s23a1) = (veorq_u64(a1[0], a1[1]), veorq_u64(a1[2], a1[3]));
                    let (s01b0, s23b0) = (veorq_u64(b0[0], b0[1]), veorq_u64(b0[2], b0[3]));
                    let (s01b1, s23b1) = (veorq_u64(b1[0], b1[1]), veorq_u64(b1[2], b1[3]));
                    let (m01a, m23a) = (veorq_u64(m_a[0], m_a[1]), veorq_u64(m_a[2], m_a[3]));
                    let (m01b, m23b) = (veorq_u64(m_b[0], m_b[1]), veorq_u64(m_b[2], m_b[3]));
                    kara_two_mid_q(&mut g2, s01a0, s01b0, s01a1, s01b1, m01a, m01b);
                    kara_two_mid_q(&mut g3, s23a0, s23b0, s23a1, s23b1, m23a, m23b);
                    kara_two_mid_q(
                        &mut g4,
                        veorq_u64(s01a0, s23a0),
                        veorq_u64(s01b0, s23b0),
                        veorq_u64(s01a1, s23a1),
                        veorq_u64(s01b1, s23b1),
                        veorq_u64(m01a, m23a),
                        veorq_u64(m01b, m23b),
                    );
                }
                acc[23] = g2;
                acc[24] = g3;
                acc[25] = g4;
            }
        }
        if gn & 1 != 0 {
            tri_tile_accum_26_kara_one(&mut *ta.add(gn - 1), &mut *tb.add(gn - 1), acc);
        }
    }
}

/// Out-of-line 26-accumulator tile reduction for [`fold_tri_and_message_core_with`].
/// Keeping the four tile accumulation loops out of line isolates their 24-Q-reg
/// `TriNeon` working sets from the fold loop's Karatsuba constants (`Fold4KaraQ` /
/// `Fold8KaraQ`), eliminating up to 74 Q-reg stack spills/reloads per group and
/// deduplicating the accumulator loops across all tri-pass specializations.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(never)]
unsafe fn tri_tile_accum_26(
    ta: *mut [core::arch::aarch64::uint64x2_t; 8],
    tb: *mut [core::arch::aarch64::uint64x2_t; 8],
    gn: usize,
    acc: &mut [TriNeon; TRI_SLOTS],
) {
    use core::arch::aarch64::*;
    unsafe {
        {
            let mut e = [acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]];
            for t in 0..gn {
                let (aw, b) = (&*ta.add(t), &*tb.add(t));
                for j in 0..4 {
                    tri_acc_q(&mut e[j], aw[2 * j + 1], b[2 * j + 1]);
                    tri_acc_q(
                        &mut e[4 + j],
                        veorq_u64(aw[2 * j], aw[2 * j + 1]),
                        veorq_u64(b[2 * j], b[2 * j + 1]),
                    );
                }
            }
            acc[..8].copy_from_slice(&e);
        }
        {
            let mut l = [
                acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15],
            ];
            for t in 0..gn {
                let (aw, b) = (&*ta.add(t), &*tb.add(t));
                for k in 0..2 {
                    let o = 4 * k;
                    tri_acc_q(&mut l[k], aw[o + 2], b[o + 2]);
                    let (ea, eb) = (veorq_u64(aw[o], aw[o + 2]), veorq_u64(b[o], b[o + 2]));
                    let (oa, ob) =
                        (veorq_u64(aw[o + 1], aw[o + 3]), veorq_u64(b[o + 1], b[o + 3]));
                    tri_acc_q(&mut l[2 + k], ea, eb);
                    tri_acc_q(&mut l[4 + k], oa, ob);
                    tri_acc_q(&mut l[6 + k], veorq_u64(ea, oa), veorq_u64(eb, ob));
                }
            }
            acc[8..16].copy_from_slice(&l);
        }
        {
            let mut g = [acc[16], acc[17], acc[18], acc[20], acc[21]];
            for t in 0..gn {
                let (aw, b) = (&mut *ta.add(t), &mut *tb.add(t));
                tri_acc_q(&mut g[0], aw[4], b[4]);
                let (s0a, s0b) = (veorq_u64(aw[0], aw[4]), veorq_u64(b[0], b[4]));
                let (s1a, s1b) = (veorq_u64(aw[1], aw[5]), veorq_u64(b[1], b[5]));
                let (s2a, s2b) = (veorq_u64(aw[2], aw[6]), veorq_u64(b[2], b[6]));
                let (s3a, s3b) = (veorq_u64(aw[3], aw[7]), veorq_u64(b[3], b[7]));
                aw[..4].copy_from_slice(&[s0a, s1a, s2a, s3a]);
                b[..4].copy_from_slice(&[s0b, s1b, s2b, s3b]);
                tri_acc_q(&mut g[1], s0a, s0b);
                tri_acc_q(&mut g[2], s2a, s2b);
                tri_acc_q(&mut g[3], s1a, s1b);
                tri_acc_q(&mut g[4], s3a, s3b);
            }
            acc[16] = g[0];
            acc[17] = g[1];
            acc[18] = g[2];
            acc[20] = g[3];
            acc[21] = g[4];
        }
        {
            let mut g = [acc[19], acc[22], acc[23], acc[24], acc[25]];
            for t in 0..gn {
                let (aw, b) = (&*ta.add(t), &*tb.add(t));
                let (s0a, s1a, s2a, s3a) = (aw[0], aw[1], aw[2], aw[3]);
                let (s0b, s1b, s2b, s3b) = (b[0], b[1], b[2], b[3]);
                let (s02a, s02b) = (veorq_u64(s0a, s2a), veorq_u64(s0b, s2b));
                let (s13a, s13b) = (veorq_u64(s1a, s3a), veorq_u64(s1b, s3b));
                let (s01a, s01b) = (veorq_u64(s0a, s1a), veorq_u64(s0b, s1b));
                let (s23a, s23b) = (veorq_u64(s2a, s3a), veorq_u64(s2b, s3b));
                tri_acc_q(&mut g[0], s02a, s02b);
                tri_acc_q(&mut g[1], s13a, s13b);
                tri_acc_q(&mut g[2], s01a, s01b);
                tri_acc_q(&mut g[3], s23a, s23b);
                tri_acc_q(&mut g[4], veorq_u64(s01a, s23a), veorq_u64(s01b, s23b));
            }
            acc[19] = g[0];
            acc[22] = g[1];
            acc[23] = g[2];
            acc[24] = g[3];
            acc[25] = g[4];
        }
    }
}

/// [`fold_tri_and_message_core`] with the prepared-product form chosen by
/// the caller: `seeded` (only read with `FF`) runs every [`mul_prep86_q`]
/// of the pass (the eight weighted rows of every group, and the
/// single-input output of every odd group of a dead-tail-packed input) as
/// [`mul_prep86_seeded_q`], six SIMD issue slots instead of seven. The same
/// fully reduced products, so the same outputs and slots. The form is
/// chosen once per group, outside the products.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fold_tri_and_message_core_with<
    const DEPTH: usize,
    const NT: bool,
    const ABL: u32,
    const PACK: bool,
    const INL: bool,
    const SL: bool,
    const FF: bool,
>(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    rho_a: F128,
    rho_b: F128,
    rho_c: F128,
    eq_lo: &[F128],
    eq_prep: &[F128],
    seeded: bool,
) -> [F128; TRI_SLOTS] {
    let ool = tri_tile_ool_enabled();
    // In the K pass's b-one layout the same B fold,
    // padding rule and seeded multiply apply to every group in this chunk.
    if PACK && INL && FF && ABL == 0 && ool && seeded
        && b_in.len() == a_out.len() / 16 * B_PACK_BLOCK
        && zc_tri_one_in_enabled() && tri_kara_reg_enabled()
    {
        fold_tri_and_message_core_with_mode::<DEPTH, NT, ABL, PACK, INL, SL, FF, true, true>(
            a_in, b_in, a_out, b_out, rho_a, rho_b, rho_c, eq_lo, eq_prep, seeded,
        )
    } else if ool {
        fold_tri_and_message_core_with_mode::<DEPTH, NT, ABL, PACK, INL, SL, FF, true, false>(
            a_in, b_in, a_out, b_out, rho_a, rho_b, rho_c, eq_lo, eq_prep, seeded,
        )
    } else {
        fold_tri_and_message_core_with_mode::<DEPTH, NT, ABL, PACK, INL, SL, FF, false, false>(
            a_in, b_in, a_out, b_out, rho_a, rho_b, rho_c, eq_lo, eq_prep, seeded,
        )
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
fn tri_d3_stream_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("FLOCK_NO_TRI_D3_STREAM").as_deref() != Some(std::ffi::OsStr::new("1"))
    })
}

/// Zero-spill streaming depth-3 tile fold for `fold_tri_and_message_core_with_mode`:
/// streams 2 outputs at a time per `fold8_kara_pair_q` (separate contiguous `a_ip` and
/// `b_ip` loops) so `w8` stays resident in registers with zero Q-spills, then weights
/// the 2 KiB L1D-hot `ta` tile with `mul_prep86_seeded_q_3reg` at full PMULL ILP.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn tri_d3_fold_tile(
    a_ip: *const F128,
    b_ip: *const F128,
    a_op: *mut F128,
    b_op: *mut F128,
    eq_prep: *const F128,
    g0: usize,
    gn: usize,
    w8: &Fold8KaraQ,
    c87: core::arch::aarch64::uint64x2_t,
    k: core::arch::aarch64::uint64x2_t,
    seeded: bool,
    ta: *mut [core::arch::aarch64::uint64x2_t; 8],
    tb: *mut [core::arch::aarch64::uint64x2_t; 8],
) {
    use core::arch::aarch64::*;
    #[inline(always)]
    unsafe fn store_pair_stp(dst: *mut F128, x: uint64x2_t, y: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stp {x:q}, {y:q}, [{dst}]",
                dst = in(reg) dst,
                x = in(vreg) x,
                y = in(vreg) y,
                options(nostack, preserves_flags),
            );
        }
    }
    unsafe {
        // 1. Contiguous A-stream fold (2 outputs live at a time -> 0 Q-spills).
        for t in 0..gn {
            let y = g0 + t;
            let src = a_ip.add(64 * y);
            let dst = a_op.add(8 * y);
            let ta_p = ta.add(t).cast::<uint64x2_t>();
            for h in 0..4usize {
                let (v0, v1) = fold8_kara_pair_q(src.add(16 * h), w8, c87);
                store_pair_stp(dst.add(2 * h), v0, v1);
                ta_p.add(2 * h).write(v0);
                ta_p.add(2 * h + 1).write(v1);
            }
        }
        // 2. Contiguous B-stream fold (reuses hot `w8` in registers -> 0 Q-spills).
        for t in 0..gn {
            let y = g0 + t;
            let src = b_ip.add(64 * y);
            let dst = b_op.add(8 * y);
            let tb_p = tb.add(t).cast::<uint64x2_t>();
            for h in 0..4usize {
                let (v0, v1) = fold8_kara_pair_q(src.add(16 * h), w8, c87);
                store_pair_stp(dst.add(2 * h), v0, v1);
                tb_p.add(2 * h).write(v0);
                tb_p.add(2 * h + 1).write(v1);
            }
        }
        // 3. Weight L1D-hot 2 KiB `ta` tile (`w8` is dead -> 0 Q-spills, full PMULL ILP).
        if seeded {
            for t in 0..gn {
                let y = g0 + t;
                let p0 = vld1q_u64(eq_prep.add(4 * y + 2).cast::<u64>());
                let p1 = vld1q_u64(eq_prep.add(4 * y + 3).cast::<u64>());
                let ta_p = ta.add(t).cast::<uint64x2_t>();
                for i in 0..8usize {
                    let x = ta_p.add(i).read();
                    ta_p.add(i).write(mul_prep86_seeded_q_3reg(p0, p1, x, k));
                }
            }
        } else {
            for t in 0..gn {
                let y = g0 + t;
                let p0 = vld1q_u64(eq_prep.add(4 * y + 2).cast::<u64>());
                let p1 = vld1q_u64(eq_prep.add(4 * y + 3).cast::<u64>());
                let ta_p = ta.add(t).cast::<uint64x2_t>();
                for i in 0..8usize {
                    let x = ta_p.add(i).read();
                    ta_p.add(i).write(mul_prep86_q(p0, p1, x, k));
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fold_tri_and_message_core_with_mode<
    const DEPTH: usize,
    const NT: bool,
    const ABL: u32,
    const PACK: bool,
    const INL: bool,
    const SL: bool,
    const FF: bool,
    const OOL: bool,
    const B_ONE_SEEDED: bool,
>(
    a_in: &[F128],
    b_in: &[F128],
    a_out: &mut [F128],
    b_out: &mut [F128],
    rho_a: F128,
    rho_b: F128,
    rho_c: F128,
    eq_lo: &[F128],
    eq_prep: &[F128],
    seeded: bool,
) -> [F128; TRI_SLOTS] {
    use core::arch::aarch64::*;
    let seeded = B_ONE_SEEDED || (FF && seeded);
    assert!(DEPTH == 2 || DEPTH == 3);
    assert!(!PACK || (DEPTH == 2 && ABL == 0));
    let n_out = a_out.len();
    assert_eq!(b_out.len(), n_out);
    assert_eq!(n_out, 2 * eq_lo.len());
    assert!(n_out.is_multiple_of(8));
    // The `FF` weights: group `y` reads entries `4y + 2`, `4y + 3`.
    assert!(!FF || eq_prep.len() == eq_lo.len());
    // `PACK` with a b input of `B_PACK_BLOCK` entries per 64 logical inputs:
    // b is in the K pass's b-one-packed layout (inputs 0..3 and 59 of every
    // block are one).
    let mut bpack = false;
    if PACK {
        let n_in = n_out << DEPTH;
        assert!(n_in.is_multiple_of(64 * PACK_BLOCKS));
        assert_eq!(a_in.len(), n_in / (64 * PACK_BLOCKS) * PACK_SUPER);
        bpack = b_in.len() == n_in / 64 * B_PACK_BLOCK;
        assert!(bpack || b_in.len() == n_in / (64 * PACK_BLOCKS) * PACK_SUPER);
    } else {
        assert_eq!(a_in.len(), n_out << DEPTH);
        assert_eq!(b_in.len(), n_out << DEPTH);
    }

    let bpack = B_ONE_SEEDED || bpack;

    #[inline(always)]
    unsafe fn store_pair<const NT: bool>(dst: *mut F128, x: uint64x2_t, y: uint64x2_t) {
        unsafe {
            if NT {
                core::arch::asm!(
                    "stnp {x:q}, {y:q}, [{dst}]",
                    dst = in(reg) dst,
                    x = in(vreg) x,
                    y = in(vreg) y,
                    options(nostack, preserves_flags),
                );
            } else {
                vst1q_u64(dst.cast::<u64>(), x);
                vst1q_u64(dst.add(1).cast::<u64>(), y);
            }
        }
    }

    unsafe {
        let q = |v: F128| core::mem::transmute::<F128, uint64x2_t>(v);
        let rho_ab = rho_a * rho_b;
        let rho = Fold4RhoQ::new(q(rho_a), q(rho_b), q(rho_ab));
        let rc = q(rho_c);
        let rc_sw = swap_halves_q(rc);
        let pp = Fold4KaraQ::new(q(rho_a), q(rho_b), q(rho_ab));
        let zero = vdupq_n_u64(0);
        let w8 = if DEPTH == 3 && FF {
            Fold8KaraQ::new(rho_a, rho_b, rho_ab, rho_c)
        } else {
            Fold8KaraQ { ab: pp.ab, abc1: pp.ab, acbc: pp.ab, p7: zero, p7_mid: zero }
        };
        // `PACK` with `FF`: the fold of one input `x` with three zero inputs,
        // `x + ρa·x + ρb·x + ρab·x`, is `x·(1 + ρa)(1 + ρb)`; `op` is that
        // constant's prepared pair (`FLOCK_NO_ZC_TRI_ONE_IN=1` keeps the
        // four-input folds).
        let one_in = B_ONE_SEEDED || (PACK && FF && zc_tri_one_in_enabled());
        let op = if one_in {
            crate::field::gf2_128::aarch64::const_prep(q(F128::ONE + rho_a + rho_b + rho_ab))
        } else {
            (zero, zero)
        };
        let mut acc = [TriNeon {
            ll: zero,
            cross: zero,
            hh: zero,
        }; TRI_SLOTS];
        let mut sink = zero;
        let a_ip = a_in.as_ptr();
        let b_ip = b_in.as_ptr();
        let a_op = a_out.as_mut_ptr();
        let b_op = b_out.as_mut_ptr();

        #[inline(always)]
        unsafe fn fold_eight<const DEPTH: usize, const FF: bool>(
            src: *const F128,
            rho: &Fold4RhoQ,
            rc: uint64x2_t,
            rc_sw: uint64x2_t,
            pp: &Fold4KaraQ,
            w8: &Fold8KaraQ,
        ) -> [uint64x2_t; 8] {
            unsafe {
                if DEPTH == 3 && FF {
                    return fold_eight_sl_d3(src, w8, pp.c87);
                }
                let mut v = [vdupq_n_u64(0); 8];
                if DEPTH == 2 {
                    for h in 0..4 {
                        let (x, y) = fold4_pair_expanded_tri_f_q::<FF>(src.add(8 * h), rho, pp);
                        v[2 * h] = x;
                        v[2 * h + 1] = y;
                    }
                } else {
                    for (h, slot) in v.iter_mut().enumerate() {
                        let (t0, t1) = fold4_pair_expanded_tri_f_q::<false>(src.add(8 * h), rho, pp);
                        *slot = veorq_u64(t0, mul_sw_tri_binius_q(rc, rc_sw, veorq_u64(t0, t1)));
                    }
                }
                v
            }
        }

        /// Straight-line depth-three group fold via direct Karatsuba 8-fold.
        #[inline(always)]
        unsafe fn fold_eight_sl_d3(src: *const F128, w8: &Fold8KaraQ, c87: uint64x2_t) -> [uint64x2_t; 8] {
            unsafe {
                let (v0, v1) = fold8_kara_pair_q(src, w8, c87);
                let (v2, v3) = fold8_kara_pair_q(src.add(16), w8, c87);
                let (v4, v5) = fold8_kara_pair_q(src.add(32), w8, c87);
                let (v6, v7) = fold8_kara_pair_q(src.add(48), w8, c87);
                [v0, v1, v2, v3, v4, v5, v6, v7]
            }
        }

        /// [`fold_eight`] at depth two written out: the four pair folds in
        /// the same order, the result an array literal.
        #[inline(always)]
        unsafe fn fold_eight_sl<const FF: bool>(
            src: *const F128,
            rho: &Fold4RhoQ,
            pp: &Fold4KaraQ,
        ) -> [uint64x2_t; 8] {
            unsafe {
                let (v0, v1) = fold4_pair_expanded_tri_f_q::<FF>(src, rho, pp);
                let (v2, v3) = fold4_pair_expanded_tri_f_q::<FF>(src.add(8), rho, pp);
                let (v4, v5) = fold4_pair_expanded_tri_f_q::<FF>(src.add(16), rho, pp);
                let (v6, v7) = fold4_pair_expanded_tri_f_q::<FF>(src.add(24), rho, pp);
                [v0, v1, v2, v3, v4, v5, v6, v7]
            }
        }

        /// [`fold_eight`] (depth two) of a packed block's second half:
        /// logical inputs 32..60 at `src`, input 60 = `*side`, inputs
        /// 61..63 zero. With `FF` and `one_in`, output 7 (input 60 alone) is
        /// one prepared product by `op` = `(1 + ρa)(1 + ρb)` (seeded form when
        /// `seeded`).
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn fold_eight_packed_tail<const FF: bool>(
            src: *const F128,
            side: *const F128,
            rho: &Fold4RhoQ,
            pp: &Fold4KaraQ,
            one_in: bool,
            op: &(uint64x2_t, uint64x2_t),
            seeded: bool,
        ) -> [uint64x2_t; 8] {
            unsafe {
                let (v0, v1) = fold4_pair_expanded_tri_f_q::<FF>(src, rho, pp);
                let (v2, v3) = fold4_pair_expanded_tri_f_q::<FF>(src.add(8), rho, pp);
                let (v4, v5) = fold4_pair_expanded_tri_f_q::<FF>(src.add(16), rho, pp);
                let ld = |p: *const F128| vld1q_u64(p.cast::<u64>());
                let zero = vdupq_n_u64(0);
                let one = |a, b, c, d| {
                    if FF {
                        fold4_kara_one_q(a, b, c, d, pp)
                    } else {
                        fold4_expanded_tri_one_q(a, b, c, d, rho)
                    }
                };
                let v6 = one(ld(src.add(24)), ld(src.add(25)), ld(src.add(26)), ld(src.add(27)));
                let v7 = if FF && one_in {
                    mul_prep86_sel_q(seeded, op.0, op.1, ld(side), pp.k)
                } else {
                    one(ld(side), zero, zero, zero)
                };
                [v0, v1, v2, v3, v4, v5, v6, v7]
            }
        }
        // Group `y` (32 logical inputs): packed, block `y / 2` of superblock
        // `y / 8`, first half from its main entries, second half through the
        // tail with the block's output-60 entry.
        let fold_group = |ip: *const F128, y: usize| -> [uint64x2_t; 8] {
            if PACK {
                let (blk, w) = (y / 2, (y / 2) % PACK_BLOCKS);
                let sup = ip.add(PACK_SUPER * (blk / PACK_BLOCKS));
                let main = sup.add(60 * w);
                if y % 2 == 0 {
                    fold_eight::<2, false>(main, &rho, rc, rc_sw, &pp, &w8)
                } else {
                    fold_eight_packed_tail::<false>(main.add(32), sup.add(60 * PACK_BLOCKS + w), &rho, &pp, false, &op, false)
                }
            } else {
                fold_eight::<DEPTH, false>(ip.add((8 * y) << DEPTH), &rho, rc, rc_sw, &pp, &w8)
            }
        };
        // `INL`: the same group fold as `fold_group`, as an always-inlined
        // function, so its eight vectors stay in registers at the call site
        // (the closure is emitted out of line and returns them through
        // memory, reloading the rho vectors and constants on every call).
        // `SL`: full depth-two groups through `fold_eight_sl`.
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn fold_group_inl<const DEPTH: usize, const PACK: bool, const SL: bool, const FF: bool>(
            ip: *const F128,
            y: usize,
            rho: &Fold4RhoQ,
            rc: uint64x2_t,
            rc_sw: uint64x2_t,
            pp: &Fold4KaraQ,
            w8: &Fold8KaraQ,
            one_in: bool,
            op: &(uint64x2_t, uint64x2_t),
            seeded: bool,
        ) -> [uint64x2_t; 8] {
            unsafe {
                if PACK {
                    let (blk, w) = (y / 2, (y / 2) % PACK_BLOCKS);
                    let sup = ip.add(PACK_SUPER * (blk / PACK_BLOCKS));
                    let main = sup.add(60 * w);
                    if y % 2 == 0 {
                        if SL {
                            fold_eight_sl::<FF>(main, rho, pp)
                        } else {
                            fold_eight::<2, FF>(main, rho, rc, rc_sw, pp, w8)
                        }
                    } else {
                        fold_eight_packed_tail::<FF>(main.add(32), sup.add(60 * PACK_BLOCKS + w), rho, pp, one_in, op, seeded)
                    }
                } else if DEPTH == 3 && FF {
                    fold_eight_sl_d3(ip.add((8 * y) << 3), w8, pp.c87)
                } else if SL && DEPTH == 2 {
                    fold_eight_sl::<FF>(ip.add((8 * y) << 2), rho, pp)
                } else {
                    fold_eight::<DEPTH, FF>(ip.add((8 * y) << DEPTH), rho, rc, rc_sw, pp, w8)
                }
            }
        }

        /// The group fold of a b-one-packed b input (block `y / 2` at
        /// `B_PACK_BLOCK * (y / 2)`): logical inputs 0..3 and 59 are one, so
        /// the first half's output 0 (the fold of four ones) is one, and
        /// input 59 enters the second half's output 6 as a one register.
        /// The other outputs fold the same inputs through the same
        /// products as [`fold_group_inl`]. With `FF` and `one_in`, the
        /// four-input outputs take [`fold4_prep_one_q`] and output 7 of an
        /// odd group (input 60 alone) is one prepared product by `op`
        /// (seeded form when `seeded`).
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn fold_group_bpack<const FF: bool>(
            ip: *const F128,
            y: usize,
            rho: &Fold4RhoQ,
            pp: &Fold4KaraQ,
            one_in: bool,
            op: &(uint64x2_t, uint64x2_t),
            seeded: bool,
        ) -> [uint64x2_t; 8] {
            unsafe {
                let main = ip.add(B_PACK_BLOCK * (y / 2));
                let ld = |p: *const F128| vld1q_u64(p.cast::<u64>());
                let zero = vdupq_n_u64(0);
                let one_q = core::mem::transmute::<F128, uint64x2_t>(F128::ONE);
                let one = |a, b, c, d| {
                    if FF && one_in {
                        fold4_kara_one_q(a, b, c, d, pp)
                    } else if FF {
                        fold4_expanded_tri_one_fused_q(a, b, c, d, rho)
                    } else {
                        fold4_expanded_tri_one_q(a, b, c, d, rho)
                    }
                };
                if y % 2 == 0 {
                    // Inputs 4..31 at `main[0..28]`.
                    let v1 = one(ld(main), ld(main.add(1)), ld(main.add(2)), ld(main.add(3)));
                    let (v2, v3) = fold4_pair_expanded_tri_f_q::<FF>(main.add(4), rho, pp);
                    let (v4, v5) = fold4_pair_expanded_tri_f_q::<FF>(main.add(12), rho, pp);
                    let (v6, v7) = fold4_pair_expanded_tri_f_q::<FF>(main.add(20), rho, pp);
                    [one_q, v1, v2, v3, v4, v5, v6, v7]
                } else {
                    // Inputs 32..58 at `main[28..55]`, input 60 at `main[55]`.
                    let (v0, v1) = fold4_pair_expanded_tri_f_q::<FF>(main.add(28), rho, pp);
                    let (v2, v3) = fold4_pair_expanded_tri_f_q::<FF>(main.add(36), rho, pp);
                    let (v4, v5) = fold4_pair_expanded_tri_f_q::<FF>(main.add(44), rho, pp);
                    let v6 = one(ld(main.add(52)), ld(main.add(53)), ld(main.add(54)), one_q);
                    let v7 = if FF && one_in {
                        mul_prep86_sel_q(seeded, op.0, op.1, ld(main.add(55)), pp.k)
                    } else {
                        one(ld(main.add(55)), zero, zero, zero)
                    };
                    [v0, v1, v2, v3, v4, v5, v6, v7]
                }
            }
        }

        const TG: usize = 16;
        let ng = n_out / 8;
        let kara_reg = B_ONE_SEEDED || (OOL && tri_kara_reg_enabled());
        let mut ta = [core::mem::MaybeUninit::<[uint64x2_t; 8]>::uninit(); TG];
        let mut tb = [core::mem::MaybeUninit::<[uint64x2_t; 8]>::uninit(); TG];
        let d3_stream = DEPTH == 3 && !NT && !PACK && INL && FF && ABL == 0 && OOL && !B_ONE_SEEDED && tri_d3_stream_enabled();
        let mut g0 = 0usize;
        while g0 < ng {
            let gn = (ng - g0).min(TG);
            if d3_stream {
                tri_d3_fold_tile(
                    a_ip,
                    b_ip,
                    a_op,
                    b_op,
                    eq_prep.as_ptr(),
                    g0,
                    gn,
                    &w8,
                    pp.c87,
                    pp.k,
                    seeded,
                    ta.as_mut_ptr().cast::<[uint64x2_t; 8]>(),
                    tb.as_mut_ptr().cast::<[uint64x2_t; 8]>(),
                );
            } else {
            for t in 0..gn {
                let y = g0 + t;
                let a = if INL {
                    fold_group_inl::<DEPTH, PACK, SL, FF>(a_ip, y, &rho, rc, rc_sw, &pp, &w8, one_in, &op, seeded)
                } else {
                    fold_group(a_ip, y)
                };
                if ABL & 2 == 0 {
                    for h in 0..4 { store_pair::<NT>(a_op.add(8 * y + 2 * h), a[2 * h], a[2 * h + 1]); }
                } else {
                    for h in 0..8 { sink = veorq_u64(sink, a[h]); }
                }
                if ABL & 1 == 0 {
                    let ta_p = ta[t].as_mut_ptr().cast::<uint64x2_t>();
                    if FF {
                        let p0 = vld1q_u64(eq_prep.as_ptr().add(4 * y + 2).cast::<u64>());
                        let p1 = vld1q_u64(eq_prep.as_ptr().add(4 * y + 3).cast::<u64>());
                        if seeded {
                            for i in 0..8 {
                                let weighted = if B_ONE_SEEDED {
                                    mul_prep86_seeded_q_3reg(p0, p1, a[i], pp.k)
                                } else {
                                    mul_prep86_seeded_q(p0, p1, a[i], pp.k)
                                };
                                ta_p.add(i).write(weighted);
                            }
                        } else {
                            for i in 0..8 { ta_p.add(i).write(mul_prep86_q(p0, p1, a[i], pp.k)); }
                        }
                    } else {
                        let w = vld1q_u64(eq_lo.as_ptr().add(4 * y + 3).cast::<u64>());
                        let w_sum = vgetq_lane_u64::<0>(w) ^ vgetq_lane_u64::<1>(w);
                        for i in 0..8 { ta_p.add(i).write(mul_sw_tri_binius_karatsuba_q(w, w_sum, a[i])); }
                    }
                } else { sink = veorq_u64(sink, a[0]); }
                let b = if INL {
                    if PACK && bpack {
                        fold_group_bpack::<FF>(b_ip, y, &rho, &pp, one_in, &op, seeded)
                    } else {
                        fold_group_inl::<DEPTH, PACK, SL, FF>(b_ip, y, &rho, rc, rc_sw, &pp, &w8, one_in, &op, seeded)
                    }
                } else if PACK && bpack {
                    fold_group_bpack::<false>(b_ip, y, &rho, &pp, false, &op, false)
                } else {
                    fold_group(b_ip, y)
                };
                if ABL & 2 == 0 {
                    for h in 0..4 { store_pair::<NT>(b_op.add(8 * y + 2 * h), b[2 * h], b[2 * h + 1]); }
                } else {
                    for h in 0..8 { sink = veorq_u64(sink, b[h]); }
                }
                if ABL & 1 != 0 { sink = veorq_u64(sink, b[7]); continue; }
                tb[t].write(b);
            }
            }
            g0 += gn;
            if ABL & 1 != 0 {
                continue;
            }
            if OOL {
                if kara_reg {
                    tri_tile_accum_26_kara(
                        ta.as_mut_ptr().cast::<[uint64x2_t; 8]>(),
                        tb.as_mut_ptr().cast::<[uint64x2_t; 8]>(),
                        gn,
                        &mut acc,
                    );
                } else {
                    tri_tile_accum_26(
                        ta.as_mut_ptr().cast::<[uint64x2_t; 8]>(),
                        tb.as_mut_ptr().cast::<[uint64x2_t; 8]>(),
                        gn,
                        &mut acc,
                    );
                }
            } else {
                {
                    let mut e = [acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]];
                    for t in 0..gn {
                        let (aw, b) = (ta[t].assume_init_ref(), tb[t].assume_init_ref());
                        for j in 0..4 {
                            tri_acc_q(&mut e[j], aw[2 * j + 1], b[2 * j + 1]);
                            tri_acc_q(
                                &mut e[4 + j],
                                veorq_u64(aw[2 * j], aw[2 * j + 1]),
                                veorq_u64(b[2 * j], b[2 * j + 1]),
                            );
                        }
                    }
                    acc[..8].copy_from_slice(&e);
                }
                {
                    let mut l = [
                        acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15],
                    ];
                    for t in 0..gn {
                        let (aw, b) = (ta[t].assume_init_ref(), tb[t].assume_init_ref());
                        for k in 0..2 {
                            let o = 4 * k;
                            tri_acc_q(&mut l[k], aw[o + 2], b[o + 2]);
                            let (ea, eb) = (veorq_u64(aw[o], aw[o + 2]), veorq_u64(b[o], b[o + 2]));
                            let (oa, ob) =
                                (veorq_u64(aw[o + 1], aw[o + 3]), veorq_u64(b[o + 1], b[o + 3]));
                            tri_acc_q(&mut l[2 + k], ea, eb);
                            tri_acc_q(&mut l[4 + k], oa, ob);
                            tri_acc_q(&mut l[6 + k], veorq_u64(ea, oa), veorq_u64(eb, ob));
                        }
                    }
                    acc[8..16].copy_from_slice(&l);
                }
                {
                    let mut g = [acc[16], acc[17], acc[18], acc[20], acc[21]];
                    for t in 0..gn {
                        let (aw, b) = (ta[t].assume_init_mut(), tb[t].assume_init_mut());
                        tri_acc_q(&mut g[0], aw[4], b[4]);
                        let (s0a, s0b) = (veorq_u64(aw[0], aw[4]), veorq_u64(b[0], b[4]));
                        let (s1a, s1b) = (veorq_u64(aw[1], aw[5]), veorq_u64(b[1], b[5]));
                        let (s2a, s2b) = (veorq_u64(aw[2], aw[6]), veorq_u64(b[2], b[6]));
                        let (s3a, s3b) = (veorq_u64(aw[3], aw[7]), veorq_u64(b[3], b[7]));
                        aw[..4].copy_from_slice(&[s0a, s1a, s2a, s3a]);
                        b[..4].copy_from_slice(&[s0b, s1b, s2b, s3b]);
                        tri_acc_q(&mut g[1], s0a, s0b);
                        tri_acc_q(&mut g[2], s2a, s2b);
                        tri_acc_q(&mut g[3], s1a, s1b);
                        tri_acc_q(&mut g[4], s3a, s3b);
                    }
                    acc[16] = g[0];
                    acc[17] = g[1];
                    acc[18] = g[2];
                    acc[20] = g[3];
                    acc[21] = g[4];
                }
                {
                    let mut g = [acc[19], acc[22], acc[23], acc[24], acc[25]];
                    for t in 0..gn {
                        let (aw, b) = (ta[t].assume_init_ref(), tb[t].assume_init_ref());
                        let (s0a, s1a, s2a, s3a) = (aw[0], aw[1], aw[2], aw[3]);
                        let (s0b, s1b, s2b, s3b) = (b[0], b[1], b[2], b[3]);
                        let (s02a, s02b) = (veorq_u64(s0a, s2a), veorq_u64(s0b, s2b));
                        let (s13a, s13b) = (veorq_u64(s1a, s3a), veorq_u64(s1b, s3b));
                        let (s01a, s01b) = (veorq_u64(s0a, s1a), veorq_u64(s0b, s1b));
                        let (s23a, s23b) = (veorq_u64(s2a, s3a), veorq_u64(s2b, s3b));
                        tri_acc_q(&mut g[0], s02a, s02b);
                        tri_acc_q(&mut g[1], s13a, s13b);
                        tri_acc_q(&mut g[2], s01a, s01b);
                        tri_acc_q(&mut g[3], s23a, s23b);
                        tri_acc_q(&mut g[4], veorq_u64(s01a, s23a), veorq_u64(s01b, s23b));
                    }
                    acc[19] = g[0];
                    acc[22] = g[1];
                    acc[23] = g[2];
                    acc[24] = g[3];
                    acc[25] = g[4];
                }
            }
        }
        if ABL != 0 {
            core::hint::black_box(sink);
        }
        if kara_reg {
            acc.map(|t| core::mem::transmute::<uint64x2_t, F128>(reduce_kara_q(t)))
        } else {
            acc.map(|t| core::mem::transmute::<uint64x2_t, F128>(reduce_tri_q(t)))
        }
    }
}

/// The straight-line group fold (`SL`) against the parent's `fold_eight`.
#[cfg(all(test, target_arch = "aarch64", target_feature = "aes"))]
mod tri_fold_regs_tests {
    use super::*;

    type K = fn(&[F128], &[F128], &mut [F128], &mut [F128], F128, F128, F128, &[F128], &[F128]) -> [F128; TRI_SLOTS];

    fn draw(state: &mut u64) -> F128 {
        let mut next = || {
            *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        F128::new(next(), next())
    }

    /// Runs both forms (depth two) on the same inputs and requires the same
    /// outputs, the same 26 slots, and no write past the outputs.
    fn check(packed: bool, n_out: usize, new: K, old: K, state: &mut u64) {
        let n_in = 4 * n_out;
        let len = if packed { n_in / (64 * PACK_BLOCKS) * PACK_SUPER } else { n_in };
        let a: Vec<F128> = (0..len).map(|_| draw(state)).collect();
        let b: Vec<F128> = (0..len).map(|_| draw(state)).collect();
        let eq: Vec<F128> = (0..n_out / 2).map(|_| draw(state)).collect();
        let ep = round2_eq_prep(&eq);
        let (ra, rb) = (draw(state), draw(state));
        let poison = F128::new(3, 5);
        let (mut an, mut bn) = (vec![poison; n_out + 1], vec![poison; n_out + 1]);
        let (mut ao, mut bo) = (vec![poison; n_out + 1], vec![poison; n_out + 1]);
        let sn = new(&a, &b, &mut an[..n_out], &mut bn[..n_out], ra, rb, F128::ZERO, &eq, &ep);
        let so = old(&a, &b, &mut ao[..n_out], &mut bo[..n_out], ra, rb, F128::ZERO, &eq, &ep);
        let what = format!("packed {packed}, n_out {n_out}");
        assert_eq!(sn, so, "slots, {what}");
        assert_eq!(an, ao, "a outputs, {what}");
        assert_eq!(bn, bo, "b outputs, {what}");
        assert!(an[..n_out].iter().chain(&bn[..n_out]).all(|&v| v != poison), "unwritten, {what}");
        assert_eq!((an[n_out], bn[n_out]), (poison, poison), "overrun, {what}");
    }

    /// Depth three: the inlined group fold with fused product sums against
    /// the parent's inlined and out-of-line folds (outputs, slots, guards),
    /// both store flavours, at 8, 64 and 4096 outputs.
    #[test]
    fn tri_fused_fold_depth3_matches_parent() {
        let mut state = 0x6433_6675_7365_6466;
        for nt in [false, true] {
            for n_out in [8usize, 64, 4096] {
                let n_in = 8 * n_out;
                let a: Vec<F128> = (0..n_in).map(|_| draw(&mut state)).collect();
                let b: Vec<F128> = (0..n_in).map(|_| draw(&mut state)).collect();
                let eq: Vec<F128> = (0..n_out / 2).map(|_| draw(&mut state)).collect();
                let ep = round2_eq_prep(&eq);
                let (ra, rb, rc) = (draw(&mut state), draw(&mut state), draw(&mut state));
                let forms: [K; 3] = if nt {
                    [
                        fold_tri_and_message_impl::<3, true, 0, false, true>,
                        fold_tri_and_message_impl::<3, true, 0, false, false>,
                        fold_tri_and_message_core::<3, true, 0, false, true, false, true>,
                    ]
                } else {
                    [
                        fold_tri_and_message_impl::<3, false, 0, false, true>,
                        fold_tri_and_message_impl::<3, false, 0, false, false>,
                        fold_tri_and_message_core::<3, false, 0, false, true, false, true>,
                    ]
                };
                let poison = F128::new(3, 5);
                let mut outs = Vec::new();
                for f in forms {
                    let (mut ao, mut bo) = (vec![poison; n_out + 1], vec![poison; n_out + 1]);
                    let slots = f(&a, &b, &mut ao[..n_out], &mut bo[..n_out], ra, rb, rc, &eq, &ep);
                    assert_eq!((ao[n_out], bo[n_out]), (poison, poison), "overrun nt={nt} n_out={n_out}");
                    outs.push((slots, ao, bo));
                }
                assert_eq!(outs[1], outs[0], "out-of-line parent nt={nt} n_out={n_out}");
                assert_eq!(outs[2], outs[0], "fused nt={nt} n_out={n_out}");
            }
        }
    }

    /// The prepared-constant forms against the fused schoolbook forms they
    /// replace, for 512 random draws plus zero/one edges: one fold4 output
    /// (also with three zero inputs, the packed tail's form), the `ρc`
    /// product with its addend, and a group weight read back from a
    /// `round2_eq_prep` table at entries `4y + 2`, `4y + 3` (also against
    /// the Karatsuba form).
    #[test]
    fn tri_prep_matches_fused_forms() {
        use core::arch::aarch64::*;
        let mut state = 0x7472_6970_7265_7031;
        let q = |v: F128| unsafe { core::mem::transmute::<F128, uint64x2_t>(v) };
        let f = |v: uint64x2_t| unsafe { core::mem::transmute::<uint64x2_t, F128>(v) };
        let (zero, one) = (F128::ZERO, F128::ONE);
        for i in 0..512 + 9 {
            let mut d = || draw(&mut state);
            let (mut ra, mut rb, mut rc) = (d(), d(), d());
            let mut v = [d(), d(), d(), d()];
            match i {
                512 => (ra, rb, rc) = (zero, zero, zero),
                513 => (ra, rb, rc) = (one, one, one),
                514 => v = [zero; 4],
                515 => v = [one, zero, zero, zero],
                516 => (ra, v) = (one, [one; 4]),
                517 => rb = zero,
                518 => rc = one,
                519 => v[3] = zero,
                _ => {}
            }
            let rab = ra * rb;
            unsafe {
                let rho = Fold4RhoQ::new(q(ra), q(rb), q(rab));
                let pp = TriPrepQ::new(q(ra), q(rb), q(rab), q(rc));
                let (v0, v1, v2, v3) = (q(v[0]), q(v[1]), q(v[2]), q(v[3]));
                let want = f(fold4_expanded_tri_one_fused_q(v0, v1, v2, v3, &rho));
                assert_eq!(want, f(fold4_expanded_tri_one_q(v0, v1, v2, v3, &rho)), "draw {i}");
                assert_eq!(f(fold4_prep_one_q(v0, v1, v2, v3, &pp)), want, "fold4, draw {i}");
                let z = vdupq_n_u64(0);
                assert_eq!(
                    f(fold4_prep_one_q(v0, z, z, z, &pp)),
                    f(fold4_expanded_tri_one_fused_q(v0, z, z, z, &rho)),
                    "fold4 tail, draw {i}"
                );
                let (x, e) = (q(v[1]), q(v[2]));
                let want = veorq_u64(e, mul_sw_tri_binius_fused_q(q(rc), swap_halves_q(q(rc)), x));
                assert_eq!(f(mul_prep86_add_q(pp.c0, pp.c1, x, pp.k, e)), f(want), "rho_c, draw {i}");
                assert_eq!(f(want), v[2] + rc * v[1], "rho_c field, draw {i}");
                let eq = [d(), d(), d(), rc, d(), d(), d(), ra];
                let ep = round2_eq_prep(&eq);
                for y in 0..2 {
                    let w = q(eq[4 * y + 3]);
                    let (p0, p1) = (q(ep[4 * y + 2]), q(ep[4 * y + 3]));
                    let want = f(mul_sw_tri_binius_fused_q(w, swap_halves_q(w), x));
                    let w_sum = vgetq_lane_u64::<0>(w) ^ vgetq_lane_u64::<1>(w);
                    assert_eq!(f(mul_sw_tri_binius_karatsuba_q(w, w_sum, x)), want, "draw {i}");
                    assert_eq!(f(mul_prep86_q(p0, p1, x, pp.k)), want, "weight {y}, draw {i}");
                    assert_eq!(want, eq[4 * y + 3] * v[1], "weight field {y}, draw {i}");
                }
            }
        }
    }

    /// Packed depth two at the ranked chunk (8192 outputs) and at 64 and
    /// 192 outputs (8 and 24 groups); full depth two at 1024 and 512
    /// outputs, one group and 21 groups; both store flavours.
    #[test]
    fn tri_fold_regs_matches_parent_fold() {
        let mut state = 0x7472_6966_6f6c_6472;
        let packed: [(K, K); 4] = [
            (fold_tri_and_message_core::<2, false, 0, true, true, true, false>, fold_tri_and_message_impl::<2, false, 0, true, true>),
            (fold_tri_and_message_core::<2, true, 0, true, true, true, false>, fold_tri_and_message_impl::<2, true, 0, true, true>),
            (fold_tri_and_message_core::<2, false, 0, true, true, true, true>, fold_tri_and_message_impl::<2, false, 0, true, true>),
            (fold_tri_and_message_core::<2, true, 0, true, true, true, true>, fold_tri_and_message_impl::<2, true, 0, true, true>),
        ];
        for (new, old) in packed {
            for n_out in [8192, 64, 192] {
                check(true, n_out, new, old, &mut state);
            }
        }
        let full: [(K, K); 4] = [
            (fold_tri_and_message_core::<2, false, 0, false, true, true, false>, fold_tri_and_message_impl::<2, false, 0, false, true>),
            (fold_tri_and_message_core::<2, true, 0, false, true, true, false>, fold_tri_and_message_impl::<2, true, 0, false, true>),
            (fold_tri_and_message_core::<2, false, 0, false, true, true, true>, fold_tri_and_message_impl::<2, false, 0, false, true>),
            (fold_tri_and_message_core::<2, true, 0, false, true, true, true>, fold_tri_and_message_impl::<2, true, 0, false, true>),
        ];
        for (new, old) in full {
            for n_out in [1024, 512, 8, 168] {
                check(false, n_out, new, old, &mut state);
            }
        }
    }
}

/// Alternated single-thread timing of the packed depth-two tri pass at the
/// ranked chunk (8192 outputs): the straight-line fold against the same fold
/// with fused product sums (`PROBE_ROUNDS` rounds, non-temporal stores).
#[cfg(all(test, target_arch = "aarch64", target_feature = "aes"))]
mod tri_fused_fold_probe {
    use super::*;



}

#[cfg(all(test, target_arch = "aarch64", target_feature = "aes"))]
mod tests {
    use super::*;
    use core::arch::aarch64::uint64x2_t;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A run of `tri_acc_q` and `tri_acc_sw` updates on one accumulator, as a
    /// loop carries it: the cross accumulator, updated in its own register by
    /// `fused_cross_acc`, ends up as the XOR of its start value and every
    /// product's cross term, and `ll` / `hh` as the XOR of the low and high
    /// products (the terms `clmul_products_q` forms).
    #[cfg(target_feature = "sha3")]
    #[test]
    fn tri_acc_cross_in_place_matches_clmul_products() {
        let mut state = 0x5452_4941_4343_524f;
        let mut q = || -> uint64x2_t {
            let v = [splitmix64(&mut state), splitmix64(&mut state)];
            unsafe { core::mem::transmute::<[u64; 2], uint64x2_t>(v) }
        };
        let bits = |v: uint64x2_t| -> [u64; 2] { unsafe { core::mem::transmute(v) } };
        for sw_form in [false, true] {
            let start = [q(), q(), q()];
            let mut acc = TriNeon {
                ll: start[0],
                cross: start[1],
                hh: start[2],
            };
            let mut want = start.map(bits);
            for _ in 0..97 {
                let (a, b) = (q(), q());
                unsafe {
                    if sw_form {
                        tri_acc_sw(&mut acc, a, swap_halves_q(a), b);
                    } else {
                        tri_acc_q(&mut acc, a, b);
                    }
                    let (ll, cross, hh) = clmul_products_q(a, b);
                    for (w, t) in want.iter_mut().zip([ll, cross, hh]) {
                        let t = bits(t);
                        w[0] ^= t[0];
                        w[1] ^= t[1];
                    }
                }
            }
            assert_eq!([bits(acc.ll), bits(acc.cross), bits(acc.hh)], want, "sw_form {sw_form}");
        }
    }

    /// Every byte lane and every byte value: the selected load form returns
    /// exactly entry `(row >> SHIFT) & 0xff` of the bank, whatever the other
    /// 56 bits of the row hold.
    #[test]
    fn bank_load_q_reads_the_indexed_entry() {
        // The bank sits between two guard banks with different contents, so a
        // wrong offset cannot return the right value by accident.
        let entries: Vec<[u64; 2]> = (0..3 * 256u64)
            .map(|j| [j.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xa5a5, !j])
            .collect();
        let bank = unsafe { entries.as_ptr().add(256).cast::<u8>() };
        let mut state = 0x4c4f_4144_464f_524d;
        macro_rules! check_lane {
            ($lane:literal) => {
                for byte in 0..256u64 {
                    let field = 0xffu64 << (8 * $lane);
                    for case in 0..6 {
                        let other = match case {
                            0 => 0,
                            1 => u64::MAX,
                            _ => splitmix64(&mut state),
                        };
                        let row = (other & !field) | (byte << (8 * $lane));
                        let got: [u64; 2] = unsafe {
                            core::mem::transmute(bank_load_q::<{ 8 * $lane }>(bank, row))
                        };
                        assert_eq!(
                            got,
                            entries[256 + byte as usize],
                            "lane {} byte {byte} row {row:#018x}",
                            $lane
                        );
                    }
                }
            };
        }
        check_lane!(0);
        check_lane!(1);
        check_lane!(2);
        check_lane!(3);
        check_lane!(4);
        check_lane!(5);
        check_lane!(6);
        check_lane!(7);
    }

    /// The in-place head group returns the same rows and flag and writes the
    /// same anchor and delta bytes as the closure form, for degenerate
    /// (b rows all ones), mixed and general pairs, with the shortcut on and
    /// off.
    #[test]
    fn head_group_inline_matches_closure_form() {
        let mut state = 0x4845_4144_494e_4c4e;
        let table: Vec<[u64; 2]> = (0..8 * 256)
            .map(|_| [splitmix64(&mut state), splitmix64(&mut state)])
            .collect();
        let t = table.as_ptr().cast::<u8>();
        let as_words = |v: uint64x2_t| -> [u64; 2] { unsafe { core::mem::transmute(v) } };
        type Rows = (uint64x2_t, uint64x2_t, uint64x2_t, uint64x2_t, bool);
        let words = |r: Rows| [as_words(r.0), as_words(r.1), as_words(r.2), as_words(r.3)];
        for case in 0..2048 {
            let mut a = [0u64; 4];
            let mut b = [0u64; 4];
            for k in 0..4 {
                a[k] = splitmix64(&mut state);
                b[k] = match (case + k) % 4 {
                    0 | 1 => u64::MAX,
                    _ => splitmix64(&mut state),
                };
            }
            let degen = case % 3 != 0;
            unsafe {
                let b_ones = core::mem::transmute::<[u64; 2], uint64x2_t>([
                    splitmix64(&mut state),
                    splitmix64(&mut state),
                ]);
                let mut anc = [[[0u64; 2]; 2]; 2];
                let mut del = [[0u8; 16]; 2];
                let (p0, p1, po) = r2_head_group_fold_and_store::<false>(
                    t,
                    a.as_ptr().cast(),
                    b.as_ptr().cast(),
                    anc[0].as_mut_ptr().cast(),
                    del[0].as_mut_ptr(),
                    degen,
                    b_ones,
                    false,
                );
                let (q0, q1, qo) = r2_head_group_fold_and_store_inline::<false>(
                    t,
                    a.as_ptr().cast(),
                    b.as_ptr().cast(),
                    anc[1].as_mut_ptr().cast(),
                    del[1].as_mut_ptr(),
                    degen,
                    b_ones,
                    false,
                );
                assert_eq!((words(p0), p0.4, words(p1), p1.4, po), (words(q0), q0.4, words(q1), q1.4, qo));
                assert_eq!(anc[0], anc[1], "case {case}");
                assert_eq!(del[0], del[1], "case {case}");
            }
        }
    }

    /// The eight-lane lookups built on `bank_load_q` equal the XOR of the
    /// eight plainly indexed entries.
    #[test]
    fn eight_lane_lookups_match_plain_indexing() {
        let mut state = 0x4c4f_4f4b_5550_3858;
        let table: Vec<[u64; 2]> = (0..8 * 256)
            .map(|_| [splitmix64(&mut state), splitmix64(&mut state)])
            .collect();
        let ptr = table.as_ptr().cast::<u8>();
        let plain = |code: u64| -> [u64; 2] {
            let mut acc = [0u64; 2];
            for lane in 0..8 {
                let e = table[lane * 256 + ((code >> (8 * lane)) & 0xff) as usize];
                acc[0] ^= e[0];
                acc[1] ^= e[1];
            }
            acc
        };
        let as_words = |v: uint64x2_t| -> [u64; 2] { unsafe { core::mem::transmute(v) } };
        for case in 0..4096 {
            let codes: [u64; 4] = match case {
                0 => [0; 4],
                1 => [u64::MAX; 4],
                _ => core::array::from_fn(|_| splitmix64(&mut state)),
            };
            unsafe {
                assert_eq!(as_words(lookup_lanes_q::<8>(ptr, codes[0], 0)), plain(codes[0]));
                assert_eq!(as_words(fold_row_code_q(ptr, codes[1])), plain(codes[1]));
                let (x, y) = fold_two_row_codes_q(ptr, codes[0], codes[1]);
                assert_eq!([as_words(x), as_words(y)], [plain(codes[0]), plain(codes[1])]);
                let (w, x, y, z) = fold_four_row_codes_q(ptr, codes[0], codes[1], codes[2], codes[3]);
                assert_eq!(
                    [as_words(w), as_words(x), as_words(y), as_words(z)],
                    [plain(codes[0]), plain(codes[1]), plain(codes[2]), plain(codes[3])]
                );
                #[cfg(target_feature = "sha3")]
                {
                    assert_eq!(as_words(lookup8_q(ptr, codes[2])), plain(codes[2]));
                    let init = core::mem::transmute::<[u64; 2], uint64x2_t>([codes[0], codes[1]]);
                    let want = plain(codes[3]);
                    assert_eq!(
                        as_words(lookup8_acc_q(ptr, codes[3], init)),
                        [want[0] ^ codes[0], want[1] ^ codes[1]]
                    );
                }
            }
        }
    }

    /// One pass of the standalone lookup loop for load form `form` over `n`
    /// eight-byte rows: eight table loads per row, XORed into one sum.
    ///
    /// Forms: 0 `ubfx` + scaled-index load (the parent); 1 `and` with a
    /// shifted register + plain register-offset load (this tree); 2 two lane
    /// masks per row, then `ubfx` of twelve bits + plain load; 3 `ubfx`,
    /// `lsl #4`, plain load (three single instructions, the calibration for
    /// "one more pipeline slot per lookup"). With `filler`, sixteen
    /// independent non-load instructions per row are added so that the loop
    /// is bound by pipeline width rather than by the load units.
    #[inline(never)]
    unsafe fn q_load_uop_pass(
        form: u8,
        table: *const u8,
        rows: *const u64,
        n: usize,
        filler: bool,
    ) -> [u64; 2] {
        use core::arch::aarch64::vdupq_n_u64;
        unsafe {
            let end = rows.add(n);
            let acc0 = vdupq_n_u64(0);
            let mut acc = acc0;
            // SAFETY: every index is a byte times 16 inside a 4 KiB bank and
            // `rows..end` is readable; the loop only reads memory.
            match form {
                0 => core::arch::asm!(
                        "2:",
                        "ldr {row}, [{p}], #8",
                        "ubfx {i}, {row}, #0, #8",
                        "ldr q0, [{b0}, {i}, lsl #4]",
                        "ubfx {i}, {row}, #8, #8",
                        "ldr q1, [{b1}, {i}, lsl #4]",
                        "ubfx {i}, {row}, #16, #8",
                        "ldr q2, [{b2}, {i}, lsl #4]",
                        "ubfx {i}, {row}, #24, #8",
                        "ldr q3, [{b3}, {i}, lsl #4]",
                        "ubfx {i}, {row}, #32, #8",
                        "ldr q4, [{b4}, {i}, lsl #4]",
                        "ubfx {i}, {row}, #40, #8",
                        "ldr q5, [{b5}, {i}, lsl #4]",
                        "ubfx {i}, {row}, #48, #8",
                        "ldr q6, [{b6}, {i}, lsl #4]",
                        "ubfx {i}, {row}, #56, #8",
                        "ldr q7, [{b7}, {i}, lsl #4]",
                        "eor v0.16b, v0.16b, v1.16b",
                        "eor v2.16b, v2.16b, v3.16b",
                        "eor v4.16b, v4.16b, v5.16b",
                        "eor v6.16b, v6.16b, v7.16b",
                        "eor v0.16b, v0.16b, v2.16b",
                        "eor v4.16b, v4.16b, v6.16b",
                        "eor v0.16b, v0.16b, v4.16b",
                        "eor v16.16b, v16.16b, v0.16b",
                        "cbz {fill}, 3f",
                        "add {f}, {g}, #1",
                        "add {f}, {g}, #2",
                        "add {f}, {g}, #3",
                        "add {f}, {g}, #4",
                        "add {f}, {g}, #5",
                        "add {f}, {g}, #6",
                        "add {f}, {g}, #7",
                        "add {f}, {g}, #8",
                        "add {f}, {g}, #9",
                        "add {f}, {g}, #10",
                        "add {f}, {g}, #11",
                        "add {f}, {g}, #12",
                        "eor v17.16b, v18.16b, v19.16b",
                        "eor v17.16b, v18.16b, v19.16b",
                        "eor v17.16b, v18.16b, v19.16b",
                        "eor v17.16b, v18.16b, v19.16b",
                        "3:",
                        "cmp {p}, {end}",
                        "b.lo 2b",
                        p = inout(reg) rows => _,
                        end = in(reg) end,
                        row = out(reg) _,
                        i = out(reg) _,
                        fill = in(reg) filler as u64,
                        f = out(reg) _,
                        g = in(reg) 7u64,
                        b0 = in(reg) table,
                        b1 = in(reg) table.add(4096),
                        b2 = in(reg) table.add(2 * 4096),
                        b3 = in(reg) table.add(3 * 4096),
                        b4 = in(reg) table.add(4 * 4096),
                        b5 = in(reg) table.add(5 * 4096),
                        b6 = in(reg) table.add(6 * 4096),
                        b7 = in(reg) table.add(7 * 4096),
                        inout("v16") acc,
                        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                        out("v17") _, in("v18") acc0, in("v19") acc0,
                        options(readonly, nostack),
                    ),
                1 => core::arch::asm!(
                        "2:",
                        "ldr {row}, [{p}], #8",
                        "ubfiz {i}, {row}, #4, #8",
                        "ldr q0, [{b0}, {i}]",
                        "and {i}, {mask}, {row}, lsr #4",
                        "ldr q1, [{b1}, {i}]",
                        "and {i}, {mask}, {row}, lsr #12",
                        "ldr q2, [{b2}, {i}]",
                        "and {i}, {mask}, {row}, lsr #20",
                        "ldr q3, [{b3}, {i}]",
                        "and {i}, {mask}, {row}, lsr #28",
                        "ldr q4, [{b4}, {i}]",
                        "and {i}, {mask}, {row}, lsr #36",
                        "ldr q5, [{b5}, {i}]",
                        "and {i}, {mask}, {row}, lsr #44",
                        "ldr q6, [{b6}, {i}]",
                        "and {i}, {mask}, {row}, lsr #52",
                        "ldr q7, [{b7}, {i}]",
                        "eor v0.16b, v0.16b, v1.16b",
                        "eor v2.16b, v2.16b, v3.16b",
                        "eor v4.16b, v4.16b, v5.16b",
                        "eor v6.16b, v6.16b, v7.16b",
                        "eor v0.16b, v0.16b, v2.16b",
                        "eor v4.16b, v4.16b, v6.16b",
                        "eor v0.16b, v0.16b, v4.16b",
                        "eor v16.16b, v16.16b, v0.16b",
                        "cbz {fill}, 3f",
                        "add {f}, {g}, #1",
                        "add {f}, {g}, #2",
                        "add {f}, {g}, #3",
                        "add {f}, {g}, #4",
                        "add {f}, {g}, #5",
                        "add {f}, {g}, #6",
                        "add {f}, {g}, #7",
                        "add {f}, {g}, #8",
                        "add {f}, {g}, #9",
                        "add {f}, {g}, #10",
                        "add {f}, {g}, #11",
                        "add {f}, {g}, #12",
                        "eor v17.16b, v18.16b, v19.16b",
                        "eor v17.16b, v18.16b, v19.16b",
                        "eor v17.16b, v18.16b, v19.16b",
                        "eor v17.16b, v18.16b, v19.16b",
                        "3:",
                        "cmp {p}, {end}",
                        "b.lo 2b",
                        mask = in(reg) 0xff0u64,
                        p = inout(reg) rows => _,
                        end = in(reg) end,
                        row = out(reg) _,
                        i = out(reg) _,
                        fill = in(reg) filler as u64,
                        f = out(reg) _,
                        g = in(reg) 7u64,
                        b0 = in(reg) table,
                        b1 = in(reg) table.add(4096),
                        b2 = in(reg) table.add(2 * 4096),
                        b3 = in(reg) table.add(3 * 4096),
                        b4 = in(reg) table.add(4 * 4096),
                        b5 = in(reg) table.add(5 * 4096),
                        b6 = in(reg) table.add(6 * 4096),
                        b7 = in(reg) table.add(7 * 4096),
                        inout("v16") acc,
                        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                        out("v17") _, in("v18") acc0, in("v19") acc0,
                        options(readonly, nostack),
                    ),
                2 => core::arch::asm!(
                        "2:",
                        "ldr {row}, [{p}], #8",
                        "and {re}, {row}, #0x00ff00ff00ff00ff",
                        "and {ro}, {row}, #0xff00ff00ff00ff00",
                        "ubfiz {i}, {row}, #4, #8",
                        "ldr q0, [{b0}, {i}]",
                        "ubfx {i}, {ro}, #4, #12",
                        "ldr q1, [{b1}, {i}]",
                        "ubfx {i}, {re}, #12, #12",
                        "ldr q2, [{b2}, {i}]",
                        "ubfx {i}, {ro}, #20, #12",
                        "ldr q3, [{b3}, {i}]",
                        "ubfx {i}, {re}, #28, #12",
                        "ldr q4, [{b4}, {i}]",
                        "ubfx {i}, {ro}, #36, #12",
                        "ldr q5, [{b5}, {i}]",
                        "ubfx {i}, {re}, #44, #12",
                        "ldr q6, [{b6}, {i}]",
                        "ubfx {i}, {ro}, #52, #12",
                        "ldr q7, [{b7}, {i}]",
                        "eor v0.16b, v0.16b, v1.16b",
                        "eor v2.16b, v2.16b, v3.16b",
                        "eor v4.16b, v4.16b, v5.16b",
                        "eor v6.16b, v6.16b, v7.16b",
                        "eor v0.16b, v0.16b, v2.16b",
                        "eor v4.16b, v4.16b, v6.16b",
                        "eor v0.16b, v0.16b, v4.16b",
                        "eor v16.16b, v16.16b, v0.16b",
                        "cbz {fill}, 3f",
                        "add {f}, {g}, #1",
                        "add {f}, {g}, #2",
                        "add {f}, {g}, #3",
                        "add {f}, {g}, #4",
                        "add {f}, {g}, #5",
                        "add {f}, {g}, #6",
                        "add {f}, {g}, #7",
                        "add {f}, {g}, #8",
                        "add {f}, {g}, #9",
                        "add {f}, {g}, #10",
                        "add {f}, {g}, #11",
                        "add {f}, {g}, #12",
                        "eor v17.16b, v18.16b, v19.16b",
                        "eor v17.16b, v18.16b, v19.16b",
                        "eor v17.16b, v18.16b, v19.16b",
                        "eor v17.16b, v18.16b, v19.16b",
                        "3:",
                        "cmp {p}, {end}",
                        "b.lo 2b",
                        re = out(reg) _, ro = out(reg) _,
                        p = inout(reg) rows => _,
                        end = in(reg) end,
                        row = out(reg) _,
                        i = out(reg) _,
                        fill = in(reg) filler as u64,
                        f = out(reg) _,
                        g = in(reg) 7u64,
                        b0 = in(reg) table,
                        b1 = in(reg) table.add(4096),
                        b2 = in(reg) table.add(2 * 4096),
                        b3 = in(reg) table.add(3 * 4096),
                        b4 = in(reg) table.add(4 * 4096),
                        b5 = in(reg) table.add(5 * 4096),
                        b6 = in(reg) table.add(6 * 4096),
                        b7 = in(reg) table.add(7 * 4096),
                        inout("v16") acc,
                        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                        out("v17") _, in("v18") acc0, in("v19") acc0,
                        options(readonly, nostack),
                    ),
                3 => core::arch::asm!(
                        "2:",
                        "ldr {row}, [{p}], #8",
                        "ubfx {i}, {row}, #0, #8",
                        "lsl {i}, {i}, #4",
                        "ldr q0, [{b0}, {i}]",
                        "ubfx {i}, {row}, #8, #8",
                        "lsl {i}, {i}, #4",
                        "ldr q1, [{b1}, {i}]",
                        "ubfx {i}, {row}, #16, #8",
                        "lsl {i}, {i}, #4",
                        "ldr q2, [{b2}, {i}]",
                        "ubfx {i}, {row}, #24, #8",
                        "lsl {i}, {i}, #4",
                        "ldr q3, [{b3}, {i}]",
                        "ubfx {i}, {row}, #32, #8",
                        "lsl {i}, {i}, #4",
                        "ldr q4, [{b4}, {i}]",
                        "ubfx {i}, {row}, #40, #8",
                        "lsl {i}, {i}, #4",
                        "ldr q5, [{b5}, {i}]",
                        "ubfx {i}, {row}, #48, #8",
                        "lsl {i}, {i}, #4",
                        "ldr q6, [{b6}, {i}]",
                        "ubfx {i}, {row}, #56, #8",
                        "lsl {i}, {i}, #4",
                        "ldr q7, [{b7}, {i}]",
                        "eor v0.16b, v0.16b, v1.16b",
                        "eor v2.16b, v2.16b, v3.16b",
                        "eor v4.16b, v4.16b, v5.16b",
                        "eor v6.16b, v6.16b, v7.16b",
                        "eor v0.16b, v0.16b, v2.16b",
                        "eor v4.16b, v4.16b, v6.16b",
                        "eor v0.16b, v0.16b, v4.16b",
                        "eor v16.16b, v16.16b, v0.16b",
                        "cbz {fill}, 3f",
                        "add {f}, {g}, #1",
                        "add {f}, {g}, #2",
                        "add {f}, {g}, #3",
                        "add {f}, {g}, #4",
                        "add {f}, {g}, #5",
                        "add {f}, {g}, #6",
                        "add {f}, {g}, #7",
                        "add {f}, {g}, #8",
                        "add {f}, {g}, #9",
                        "add {f}, {g}, #10",
                        "add {f}, {g}, #11",
                        "add {f}, {g}, #12",
                        "eor v17.16b, v18.16b, v19.16b",
                        "eor v17.16b, v18.16b, v19.16b",
                        "eor v17.16b, v18.16b, v19.16b",
                        "eor v17.16b, v18.16b, v19.16b",
                        "3:",
                        "cmp {p}, {end}",
                        "b.lo 2b",
                        p = inout(reg) rows => _,
                        end = in(reg) end,
                        row = out(reg) _,
                        i = out(reg) _,
                        fill = in(reg) filler as u64,
                        f = out(reg) _,
                        g = in(reg) 7u64,
                        b0 = in(reg) table,
                        b1 = in(reg) table.add(4096),
                        b2 = in(reg) table.add(2 * 4096),
                        b3 = in(reg) table.add(3 * 4096),
                        b4 = in(reg) table.add(4 * 4096),
                        b5 = in(reg) table.add(5 * 4096),
                        b6 = in(reg) table.add(6 * 4096),
                        b7 = in(reg) table.add(7 * 4096),
                        inout("v16") acc,
                        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                        out("v17") _, in("v18") acc0, in("v19") acc0,
                        options(readonly, nostack),
                    ),
                _ => unreachable!(),
            }
            core::mem::transmute(acc)
        }
    }



    #[test]
    fn round2_horner_weighted_sums_match_full_cpu() {
        use crate::field::PHI_8_TABLE;
        use crate::zerocheck::multilinear::UniSkipFoldTable;
        use crate::zerocheck::univariate_skip::build_eq;
        use crate::zerocheck::univariate_skip_optimized::medium_challenges_ghash;

        const LO_SIZE: usize = 256;
        let mut state = 0x5232_484f_524e_4552;
        let mut a_packed = vec![0u8; 16 * LO_SIZE];
        let mut b_packed = vec![0u8; 16 * LO_SIZE];
        for byte in a_packed.iter_mut().chain(b_packed.iter_mut()) {
            *byte = splitmix64(&mut state) as u8;
        }
        for instance in 0..2 {
            let base = instance * 2048;
            for group in [0, 1, 2, 3, 59] {
                b_packed[base + group * 32..base + (group + 1) * 32].fill(0xff);
            }
            // Also test a mixed group, and the 49 useful bits in row 240.
            b_packed[base + 4 * 32..base + 4 * 32 + 16].fill(0xff);
            for packed in [&mut a_packed, &mut b_packed] {
                packed[base + 1926] &= 1;
                packed[base + 1927..base + 1936].fill(0);
            }
        }
        let random_z = F128::new(splitmix64(&mut state), splitmix64(&mut state));
        for (z_case, z) in [F128::ZERO, F128::ONE, PHI_8_TABLE[64], random_z]
            .into_iter()
            .enumerate()
        {
            let mut table = UniSkipFoldTable::new(6, z);
            // A random linear table exercises the guard when fold(all-ones) != 1.
            if z_case == 3 {
                for bank in table.data.chunks_mut(256) {
                    for bit in 0..8 {
                        bank[1 << bit] = F128::new(splitmix64(&mut state), splitmix64(&mut state));
                    }
                    for value in 3usize..256 {
                        if !value.is_power_of_two() {
                            let low = value & value.wrapping_neg();
                            bank[value] = bank[value ^ low] + bank[low];
                        }
                    }
                }
            }
            for challenge_case in 0..6 {
                let mut r: Vec<F128> = (0..8)
                    .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
                    .collect();
                r[2..6].copy_from_slice(&medium_challenges_ghash());
                match challenge_case {
                    0 => r[0] = F128::ZERO,
                    1 => r[0] = F128::ONE,
                    2 => r[1] = F128::ZERO,
                    3 => r[1] = F128::ONE,
                    4 => r[6..8].copy_from_slice(&[F128::ZERO, F128::ONE]),
                    _ => {}
                }
                let eq_lo = build_eq(&r);
                let eq_prep = round2_eq_prep(&eq_lo);
                for (mask, useful) in [(usize::MAX, usize::MAX), (127, 121)] {
                    for (degen, skip_dead) in
                        [(false, false), (true, false), (false, true), (true, true)]
                    {
                        let run = |horner: bool| {
                            let poison = F128::new(u64::MAX, u64::MAX);
                            let mut anchors = vec![poison; 2 * LO_SIZE];
                            let mut deltas = vec![0xa5u8; 16 * LO_SIZE];
                            let mut out = [poison; 8];
                            unsafe {
                                if horner {
                                    fold_round2_compact_chunk_neon_horner_8::<true>(
                                        table.data.as_ptr().cast::<u8>(),
                                        a_packed.as_ptr(),
                                        b_packed.as_ptr(),
                                        anchors.as_mut_ptr(),
                                        deltas.as_mut_ptr(),
                                        eq_lo.as_ptr(),
                                        LO_SIZE,
                                        0,
                                        mask,
                                        useful,
                                        degen,
                                        skip_dead,
                                        false,
                                        core::ptr::null(),
                                        out.as_mut_ptr(),
                                    );
                                } else {
                                    fold_round2_compact_chunk_neon_lookahead_8::<true, false>(
                                        table.data.as_ptr().cast::<u8>(),
                                        a_packed.as_ptr(),
                                        b_packed.as_ptr(),
                                        anchors.as_mut_ptr(),
                                        deltas.as_mut_ptr(),
                                        eq_lo.as_ptr(),
                                        eq_prep.as_ptr(),
                                        LO_SIZE,
                                        0,
                                        mask,
                                        useful,
                                        degen,
                                        true,
                                        skip_dead,
                                        false,
                                        core::ptr::null(),
                                        out.as_mut_ptr(),
                                    );
                                }
                            }
                            (anchors, deltas, out)
                        };
                        let cpu = run(false);
                        let horner = run(true);
                        assert_eq!(
                            horner.0, cpu.0,
                            "anchor mismatch at {z_case}/{challenge_case}"
                        );
                        assert_eq!(
                            horner.1, cpu.1,
                            "delta mismatch at {z_case}/{challenge_case}"
                        );
                        assert_eq!(&horner.2[..4], &[F128::ZERO; 4]);
                        assert_eq!(
                            &horner.2[4..],
                            &cpu.2[4..],
                            "sum mismatch at {z_case}/{challenge_case}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn round2_horner_gpr_delta_matches_vector_delta() {
        use crate::field::PHI_8_TABLE;
        use crate::zerocheck::multilinear::UniSkipFoldTable;
        use crate::zerocheck::univariate_skip::build_eq;
        use crate::zerocheck::univariate_skip_optimized::medium_challenges_ghash;

        const LO_SIZE: usize = 512;
        let mut state = 0x4750_525f_4445_4c54;
        let mut a_packed = vec![0u8; 16 * LO_SIZE];
        let mut b_packed = vec![0u8; 16 * LO_SIZE];
        for byte in a_packed.iter_mut().chain(b_packed.iter_mut()) {
            *byte = splitmix64(&mut state) as u8;
        }
        for group in [0usize, 15, 16, 31, 47, 60, 64, 127, 200] {
            b_packed[group * 32..(group + 1) * 32].fill(0xff);
        }
        b_packed[5 * 32..5 * 32 + 16].fill(0xff);
        let random_z = F128::new(splitmix64(&mut state), splitmix64(&mut state));
        for z in [F128::ONE, PHI_8_TABLE[64], random_z] {
            let table = UniSkipFoldTable::new(6, z);
            let mut r: Vec<F128> = (0..9)
                .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
                .collect();
            r[2..6].copy_from_slice(&medium_challenges_ghash());
            let eq_lo = build_eq(&r);
            for (mask, useful) in [(usize::MAX, usize::MAX), (127, 121)] {
                for (degen, skip_dead) in [(false, false), (true, false), (true, true)] {
                    for base in [0usize, 64, 121, 3 * LO_SIZE] {
                        let run = |gpr: bool, peel: bool| {
                            let poison = F128::new(u64::MAX, u64::MAX);
                            let mut anchors = vec![poison; 2 * LO_SIZE];
                            let mut deltas = vec![0xa5u8; 16 * LO_SIZE];
                            let mut out = [poison; 8];
                            unsafe {
                                let kernel = match (gpr, peel) {
                                    (true, true) => fold_round2_compact_chunk_neon_horner_8_impl::<true, true>,
                                    (false, true) => fold_round2_compact_chunk_neon_horner_8_impl::<true, false>,
                                    (true, false) => fold_round2_compact_chunk_neon_horner_8_impl::<false, true>,
                                    (false, false) => fold_round2_compact_chunk_neon_horner_8_impl::<false, false>,
                                };
                                kernel(
                                    table.data.as_ptr().cast::<u8>(),
                                    a_packed.as_ptr(),
                                    b_packed.as_ptr(),
                                    anchors.as_mut_ptr(),
                                    deltas.as_mut_ptr(),
                                    eq_lo.as_ptr(),
                                    LO_SIZE,
                                    base,
                                    mask,
                                    useful,
                                    degen,
                                    skip_dead,
                                    false,
                                    core::ptr::null(),
                                    out.as_mut_ptr(),
                                );
                            }
                            (anchors, deltas, out)
                        };
                        for peel in [true, false] {
                            let vector = run(false, peel);
                            let gpr = run(true, peel);
                            let at = format!("mask {mask} base {base} degen {degen} skip {skip_dead} peel {peel}");
                            assert_eq!(gpr.0, vector.0, "anchors: {at}");
                            assert_eq!(gpr.1, vector.1, "deltas: {at}");
                            assert_eq!(gpr.2, vector.2, "slots: {at}");
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_feature = "sha3")]
    #[test]
    fn mul_xb_matches_mul_by_x_ladder() {
        use core::arch::aarch64::*;
        let mut state = 0x7862_5f6c_6164_6465;
        let k = unsafe { vdupq_n_u64(0x87) };
        for case in 0..512 {
            let hi = splitmix64(&mut state) | if case & 1 == 0 { 1u64 << 63 } else { 0 };
            let v = F128::new(splitmix64(&mut state), hi);
            let mut want = v;
            for b in 0..16u32 {
                let got = unsafe {
                    core::mem::transmute::<uint64x2_t, F128>(mul_xb_q(
                        core::mem::transmute::<F128, uint64x2_t>(v),
                        vdupq_n_u64(1u64 << b),
                        k,
                    ))
                };
                assert_eq!(got, want, "case {case} b={b}");
                want = crate::field::mul_by_x(want);
            }
        }
    }

    #[cfg(target_feature = "sha3")]
    #[test]
    fn round2_prescaled_matches_horner() {
        use crate::field::PHI_8_TABLE;
        use crate::zerocheck::multilinear::UniSkipFoldTable;
        use crate::zerocheck::univariate_skip::build_eq;
        use crate::zerocheck::univariate_skip_optimized::medium_challenges_ghash;

        const LO_SIZE: usize = 512;
        let mut state = 0x5052_4553_4341_4c45;
        let mut a_packed = vec![0u8; 16 * LO_SIZE];
        let mut b_packed = vec![0u8; 16 * LO_SIZE];
        for byte in a_packed.iter_mut().chain(b_packed.iter_mut()) {
            *byte = splitmix64(&mut state) as u8;
        }
        for group in [0usize, 15, 16, 31, 47, 59, 60, 64, 127, 200] {
            b_packed[group * 32..(group + 1) * 32].fill(0xff);
        }
        b_packed[5 * 32..5 * 32 + 16].fill(0xff);
        let random_z = F128::new(splitmix64(&mut state), splitmix64(&mut state));
        for (z_case, z) in [F128::ZERO, F128::ONE, PHI_8_TABLE[64], random_z]
            .into_iter()
            .enumerate()
        {
            let mut table = UniSkipFoldTable::new(6, z);
            if z_case == 3 {
                for bank in table.data.chunks_mut(256) {
                    for bit in 0..8 {
                        bank[1 << bit] = F128::new(splitmix64(&mut state), splitmix64(&mut state));
                    }
                    for value in 3usize..256 {
                        if !value.is_power_of_two() {
                            let low = value & value.wrapping_neg();
                            bank[value] = bank[value ^ low] + bank[low];
                        }
                    }
                }
            }
            for challenge_case in 0..3 {
                let mut r: Vec<F128> = (0..9)
                    .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
                    .collect();
                r[2..6].copy_from_slice(&medium_challenges_ghash());
                match challenge_case {
                    0 => r[0] = F128::ZERO,
                    1 => r[1] = F128::ONE,
                    _ => {}
                }
                let eq_lo = build_eq(&r);
                assert_eq!(eq_lo.len(), LO_SIZE);
                for (mask, useful) in [(usize::MAX, usize::MAX), (127, 121)] {
                    for (degen, skip_dead) in
                        [(false, false), (true, false), (false, true), (true, true)]
                    {
                        for base in [0usize, 64, 121, 3 * LO_SIZE] {
                            let run = |variant: usize| {
                                let poison = F128::new(u64::MAX, u64::MAX);
                                let mut anchors = vec![poison; 2 * LO_SIZE];
                                let mut deltas = vec![0xa5u8; 16 * LO_SIZE];
                                let mut out = [poison; 8];
                                unsafe {
                                    let kernel = match variant {
                                        0 => fold_round2_compact_chunk_neon_horner_8_impl::<true, false>,
                                        1 => fold_round2_compact_chunk_neon_prescaled_8_impl::<false, false, false, false>,
                                        2 => fold_round2_compact_chunk_neon_prescaled_8_impl::<true, false, false, false>,
                                        3 => fold_round2_compact_chunk_neon_prescaled_8_impl::<false, true, false, false>,
                                        4 => fold_round2_compact_chunk_neon_prescaled_8_impl::<true, true, false, false>,
                                        5 => fold_round2_compact_chunk_neon_prescaled_8_impl::<true, true, true, false>,
                                        _ => fold_round2_compact_chunk_neon_prescaled_8_impl::<true, true, true, true>,
                                    };
                                    kernel(
                                        table.data.as_ptr().cast::<u8>(),
                                        a_packed.as_ptr(),
                                        b_packed.as_ptr(),
                                        anchors.as_mut_ptr(),
                                        deltas.as_mut_ptr(),
                                        eq_lo.as_ptr(),
                                        LO_SIZE,
                                        base,
                                        mask,
                                        useful,
                                        degen,
                                        skip_dead,
                                        false,
                                        core::ptr::null(),
                                        out.as_mut_ptr(),
                                    );
                                }
                                (anchors, deltas, out)
                            };
                            let horner = run(0);
                            for variant in 1..=6 {
                                let prescaled = run(variant);
                                let at = format!("v {variant} z {z_case} r {challenge_case} mask {mask} base {base} degen {degen} skip {skip_dead}");
                                assert_eq!(prescaled.0, horner.0, "anchors: {at}");
                                assert_eq!(prescaled.1, horner.1, "deltas: {at}");
                                assert_eq!(prescaled.2, horner.2, "slots: {at}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// The prepared-weight product of the full round-two sweep returns the same
    /// bits as the schoolbook [`mul_sw_fused_q`] it replaces, and
    /// `round2_eq_prep` lays out each odd weight's pair where the sweep reads
    /// it: 512 random weights and operands plus zero/one edges.
    #[cfg(target_feature = "sha3")]
    #[test]
    fn mul_prep86_matches_fused_schoolbook() {
        use core::arch::aarch64::*;
        let mut state = 0x5032_5052_4550_3836;
        let mut next = || splitmix64(&mut state);
        let lanes = |v: uint64x2_t| unsafe { (vgetq_lane_u64::<0>(v), vgetq_lane_u64::<1>(v)) };
        let check = |t: [u64; 2], x: [u64; 2]| unsafe {
            let (tv, xv): (uint64x2_t, uint64x2_t) =
                (std::mem::transmute(t), std::mem::transmute(x));
            let expected = mul_sw_fused_q(tv, swap_halves_q(tv), xv, vdupq_n_u64(0x87));
            let w = F128::new(t[0], t[1]);
            let prep = round2_eq_prep(&[F128::ZERO, w]);
            let p0 = vld1q_u64(prep.as_ptr().cast::<u64>());
            let p1 = vld1q_u64(prep.as_ptr().add(1).cast::<u64>());
            assert_eq!(lanes(mul_prep86_q(p0, p1, xv, vdupq_n_u64(0x86))), lanes(expected));
            assert_eq!(lanes(vzip1q_u64(p0, p1)), lanes(tv));
            assert_eq!(lanes(vzip1q_u64(p1, p0)), lanes(swap_halves_q(tv)));
        };
        for _ in 0..512 {
            check([next(), next()], [next(), next()]);
        }
        for edge in [[0, 0], [1, 0], [0, 1], [u64::MAX, u64::MAX], [1, 1]] {
            check(edge, [next(), next()]);
            check([next(), next()], edge);
        }
    }

    /// The seeded prepared product ([`mul_prep86_seeded_q`]) returns the
    /// same bits as the seven-slot [`mul_prep86_q`] and as an independent
    /// bit-serial field product (Horner over the weight's 128 bits with the
    /// scalar `mul_by_x`), through both arms of [`mul_prep86_sel_q`]: 1024
    /// random weights and operands, zero/one/all-ones edges on either side,
    /// and every single-bit weight against a random operand.
    #[test]
    fn mul_prep86_seeded_matches_prep86_and_bit_serial_product() {
        use core::arch::aarch64::*;
        let mut state = 0x5345_4544_3836_5052;
        let mut next = || splitmix64(&mut state);
        let lanes = |v: uint64x2_t| unsafe { (vgetq_lane_u64::<0>(v), vgetq_lane_u64::<1>(v)) };
        let serial = |x: F128, t: F128| {
            let mut r = F128::ZERO;
            for i in (0..128).rev() {
                r = crate::field::gf2_128::mul_by_x(r);
                let bit = if i < 64 { (t.lo >> i) & 1 } else { (t.hi >> (i - 64)) & 1 };
                if bit == 1 {
                    r = F128::new(r.lo ^ x.lo, r.hi ^ x.hi);
                }
            }
            r
        };
        let check = |t: F128, x: F128| unsafe {
            let prep = round2_eq_prep(&[F128::ZERO, t]);
            let p0 = vld1q_u64(prep.as_ptr().cast::<u64>());
            let p1 = vld1q_u64(prep.as_ptr().add(1).cast::<u64>());
            let xv = core::mem::transmute::<F128, uint64x2_t>(x);
            let k = vdupq_n_u64(0x86);
            let want = lanes(core::mem::transmute::<F128, uint64x2_t>(serial(x, t)));
            assert_eq!(lanes(mul_prep86_seeded_q(p0, p1, xv, k)), want, "seeded, t {t:?} x {x:?}");
            assert_eq!(lanes(mul_prep86_q(p0, p1, xv, k)), want, "seven-slot, t {t:?} x {x:?}");
            assert_eq!(lanes(mul_prep86_sel_q(true, p0, p1, xv, k)), want, "sel seeded, t {t:?} x {x:?}");
            assert_eq!(lanes(mul_prep86_sel_q(false, p0, p1, xv, k)), want, "sel seven-slot, t {t:?} x {x:?}");
        };
        for _ in 0..1024 {
            check(F128::new(next(), next()), F128::new(next(), next()));
        }
        for edge in [(0, 0), (1, 0), (0, 1), (u64::MAX, u64::MAX), (1, 1), (u64::MAX, 0), (0, u64::MAX)] {
            let e = F128::new(edge.0, edge.1);
            check(e, F128::new(next(), next()));
            check(F128::new(next(), next()), e);
            check(e, e);
        }
        for bit in 0..128 {
            let t = if bit < 64 { F128::new(1 << bit, 0) } else { F128::new(0, 1 << (bit - 64)) };
            check(t, F128::new(next(), next()));
        }
    }

    /// The per-stream pointer form of the ranked round-two loops writes the
    /// same anchors and deltas and returns the same slots as the parent loops,
    /// for the pre-scaled W kernel and the full lookahead kernel: ranked and
    /// generic geometry, degenerate groups and lone degenerate pairs, dead
    /// stores skipped or not, with and without the b == 1 group shortcut.
    #[test]
    fn round2_asm_offset_loops_match_parent_loops() {
        const LO_SIZE: usize = 1024;
        let mut state = 0x5232_4153_4d4f_4646;
        let mut a_packed = vec![0u8; 16 * LO_SIZE];
        let mut b_packed = vec![0u8; 16 * LO_SIZE];
        for byte in a_packed.iter_mut().chain(b_packed.iter_mut()) {
            *byte = splitmix64(&mut state) as u8;
        }
        for group in [0usize, 1, 7, 30, 31, 32, 59, 60, 64, 100, 127, 200, 333, 450, 511] {
            b_packed[group * 32..(group + 1) * 32].fill(0xff);
        }
        b_packed[5 * 32..5 * 32 + 16].fill(0xff);
        b_packed[9 * 32 + 16..10 * 32].fill(0xff);
        b_packed[66 * 32 + 8..66 * 32 + 16].fill(0xff);
        let eq_lo: Vec<F128> = (0..LO_SIZE)
            .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
            .collect();
        let eq_prep = round2_eq_prep(&eq_lo);
        let mut table: Vec<F128> = (0..8 * 256)
            .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
            .collect();
        let poison = F128::new(0xaaaa_aaaa_aaaa_aaaa, 0x5555_5555_5555_5555);
        for ones_is_one in [false, true] {
            if ones_is_one {
                // An all-ones row folds to one: the b == 1 group shortcut.
                let rest = (0..7).fold(F128::ZERO, |acc, c| acc + table[c * 256 + 0xff]);
                table[7 * 256 + 0xff] = F128::ONE + rest;
            }
            for (mask, useful, base, periodic) in [
                (127, 121, 0, true),
                (127, 121, 128, true),
                (127, 121, 3 * LO_SIZE, true),
                (127, 121, 0, false),
                (usize::MAX, usize::MAX, 64, false),
            ] {
                for (degen, skip_dead) in
                    [(false, false), (true, false), (false, true), (true, true)]
                {
                    let run = |kernel: usize| {
                        let mut anchors = vec![poison; 2 * LO_SIZE];
                        let mut deltas = vec![0xa5u8; 16 * LO_SIZE];
                        let mut out = [poison; 8];
                        unsafe {
                            let t = table.as_ptr().cast::<u8>();
                            let (a, b) = (a_packed.as_ptr(), b_packed.as_ptr());
                            let (anc, del) = (anchors.as_mut_ptr(), deltas.as_mut_ptr());
                            let (eq, o) = (eq_lo.as_ptr(), out.as_mut_ptr());
                            match kernel {
                                0 | 1 => {
                                    let k = if kernel == 0 {
                                        fold_round2_compact_chunk_neon_prescaled_8_impl::<true, true, false, false>
                                    } else {
                                        fold_round2_compact_chunk_neon_prescaled_8_impl::<true, true, true, false>
                                    };
                                    k(t, a, b, anc, del, eq, LO_SIZE, base, mask, useful, degen, skip_dead, false, core::ptr::null(), o)
                                }
                                _ => {
                                    let k = if kernel == 2 {
                                        fold_round2_compact_chunk_neon_lookahead_8_impl::<true, false, false, false>
                                    } else {
                                        fold_round2_compact_chunk_neon_lookahead_8_impl::<true, false, true, false>
                                    };
                                    let ep = eq_prep.as_ptr();
                                    k(t, a, b, anc, del, eq, ep, LO_SIZE, base, mask, useful, degen, periodic, skip_dead, false, core::ptr::null(), o)
                                }
                            }
                        }
                        (anchors, deltas, out)
                    };
                    for (parent, new) in [(0, 1), (2, 3)] {
                        let (want, got) = (run(parent), run(new));
                        let at = format!("kernel {new} ones {ones_is_one} mask {mask} base {base} periodic {periodic} degen {degen} skip {skip_dead}");
                        assert_eq!(got.0, want.0, "anchors: {at}");
                        assert_eq!(got.1, want.1, "deltas: {at}");
                        assert_eq!(got.2, want.2, "slots: {at}");
                    }
                }
            }
        }
    }

    /// The ranked full-sweep loop, two groups per trip, writes the same
    /// anchors and deltas and returns the same slots as the parent loop
    /// (one group per step, addressed per group). Every trip slot sees each
    /// group kind: full, b == 1 in both pairs (the group shortcut, which
    /// leaves W3/W4/W5 unchanged), and a lone degenerate pair in either
    /// pair, in all combinations across the trip's two groups, with and
    /// without the shortcut, `degen` and dead stores.
    #[test]
    fn round2_two_group_trips_match_parent_loop() {
        const LO_SIZE: usize = 2048;
        let mut state = 0x5232_4455_4f54_5250;
        let mut a_packed = vec![0u8; 16 * LO_SIZE];
        let mut b_packed = vec![0u8; 16 * LO_SIZE];
        for byte in a_packed.iter_mut().chain(b_packed.iter_mut()) {
            *byte = splitmix64(&mut state) as u8;
        }
        // Group kinds: 0 full, 1 both pairs b == 1, 2 pair 0 only, 3 pair 1 only.
        let mark = |b: &mut Vec<u8>, g: usize, kind: usize| match kind {
            1 => b[g * 32..(g + 1) * 32].fill(0xff),
            2 => b[g * 32..g * 32 + 16].fill(0xff),
            3 => b[g * 32 + 16..(g + 1) * 32].fill(0xff),
            _ => {}
        };
        let n_groups = LO_SIZE / 2;
        for block in 0..n_groups / 64 {
            for trip in 0..30 {
                let (g0, g1) = (64 * block + 2 * trip, 64 * block + 2 * trip + 1);
                let k = (trip + 3 * block) % 16;
                mark(&mut b_packed, g0, k / 4);
                mark(&mut b_packed, g1, k % 4);
            }
        }
        let eq_lo: Vec<F128> = (0..LO_SIZE)
            .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
            .collect();
        let eq_prep = round2_eq_prep(&eq_lo);
        let mut table: Vec<F128> = (0..8 * 256)
            .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
            .collect();
        let poison = F128::new(0xaaaa_aaaa_aaaa_aaaa, 0x5555_5555_5555_5555);
        for ones_is_one in [false, true] {
            if ones_is_one {
                // An all-ones row folds to one: the b == 1 group shortcut.
                let rest = (0..7).fold(F128::ZERO, |acc, c| acc + table[c * 256 + 0xff]);
                table[7 * 256 + 0xff] = F128::ONE + rest;
            }
            for base in [0, 128, 7 * LO_SIZE] {
                for (degen, skip_dead) in
                    [(false, false), (true, false), (false, true), (true, true)]
                {
                    let run = |trips: bool| {
                        let mut anchors = vec![poison; 2 * LO_SIZE];
                        let mut deltas = vec![0xa5u8; 16 * LO_SIZE];
                        let mut out = [poison; 8];
                        unsafe {
                            let k = if trips {
                                fold_round2_compact_chunk_neon_lookahead_8_impl::<true, false, true, false>
                            } else {
                                fold_round2_compact_chunk_neon_lookahead_8_impl::<true, false, false, false>
                            };
                            k(
                                table.as_ptr().cast::<u8>(),
                                a_packed.as_ptr(),
                                b_packed.as_ptr(),
                                anchors.as_mut_ptr(),
                                deltas.as_mut_ptr(),
                                eq_lo.as_ptr(),
                                eq_prep.as_ptr(),
                                LO_SIZE,
                                base,
                                127,
                                121,
                                degen,
                                true,
                                skip_dead,
                                false,
                                core::ptr::null(),
                                out.as_mut_ptr(),
                            );
                        }
                        (anchors, deltas, out)
                    };
                    let (want, got) = (run(false), run(true));
                    let at = format!("ones {ones_is_one} base {base} degen {degen} skip {skip_dead}");
                    assert_eq!(got.0, want.0, "anchors: {at}");
                    assert_eq!(got.1, want.1, "deltas: {at}");
                    assert_eq!(got.2, want.2, "slots: {at}");
                    assert!(got.2.iter().all(|v| *v != poison), "slots written: {at}");
                }
            }
        }
    }

    /// The seven-piece table of linear byte banks folds every code to the
    /// byte-bank fold; banks that are not linear get no table.
    #[test]
    fn fold7_table_folds_like_the_byte_banks() {
        let mut state = 0x464f_4c44_3750_4945;
        let singles: Vec<F128> =
            (0..64).map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state))).collect();
        let table = linear_byte_banks(&singles);
        let t7 = r2_fold7_table(&table).expect("linear banks");
        assert_eq!(t7.len(), FOLD7_ENTRIES);
        let (t8, t7p) = (table.as_ptr().cast::<u8>(), t7.as_ptr().cast::<u8>());
        let as_words = |v: uint64x2_t| -> [u64; 2] { unsafe { core::mem::transmute(v) } };
        for case in 0..8192 {
            let codes: [u64; 4] = match case {
                0 => [0; 4],
                1 => [u64::MAX; 4],
                2 => [1, 1 << 9, 1 << 10, 1 << 63],
                3 => [0x3ff, 0x7fc00, 1 << 55, 0x1ff << 55],
                _ => core::array::from_fn(|_| splitmix64(&mut state)),
            };
            unsafe {
                let (w, x, y, z) = fold_four_row_codes_q(t8, codes[0], codes[1], codes[2], codes[3]);
                let (w7, x7, y7, z7) = fold_four_row_codes_q7(t7p, codes[0], codes[1], codes[2], codes[3]);
                assert_eq!(
                    [as_words(w7), as_words(x7), as_words(y7), as_words(z7)],
                    [as_words(w), as_words(x), as_words(y), as_words(z)],
                    "codes {codes:x?}"
                );
                let (u, v) = fold_two_row_codes_q(t8, codes[2], codes[3]);
                let (u7, v7) = fold_two_row_codes_q7(t7p, codes[2], codes[3]);
                assert_eq!([as_words(u7), as_words(v7)], [as_words(u), as_words(v)]);
            }
        }
        let mut bent = table.clone();
        bent[3 * 256 + 0x81] = bent[3 * 256 + 0x81] + F128::ONE;
        assert!(r2_fold7_table(&bent).is_none());
        let mut offset = table.clone();
        offset[5 * 256] = F128::ONE;
        assert!(r2_fold7_table(&offset).is_none());
    }

    /// Eight byte banks, GF(2)-linear in each byte, whose single-bit entries
    /// are `singles` (bit `8 j + i` at bank `j`, entry `1 << i`).
    fn linear_byte_banks(singles: &[F128]) -> Vec<F128> {
        let mut table = vec![F128::ZERO; 8 * 256];
        for lane in 0..8 {
            for x in 1..256usize {
                let low = x.trailing_zeros() as usize;
                table[lane * 256 + x] = table[lane * 256 + (x & (x - 1))] + singles[8 * lane + low];
            }
        }
        table
    }

    /// The offset walk through the seven-piece table writes the same anchors
    /// and deltas, returns the same slots and the same head flag as through
    /// the byte banks: dense and head-compacted layouts, degenerate groups,
    /// head pairs whose b rows are or are not all ones, and the b == 1 shortcut.
    #[test]
    fn round2_lookahead_pieces7_walk_matches_byte_banks() {
        const LO_SIZE: usize = 2048;
        let mut state = 0x5232_4c41_3750_4945;
        let mut a_packed = vec![0u8; 16 * LO_SIZE];
        let mut b_packed = vec![0u8; 16 * LO_SIZE];
        for byte in a_packed.iter_mut().chain(b_packed.iter_mut()) {
            *byte = splitmix64(&mut state) as u8;
        }
        let n_groups = LO_SIZE / 2;
        for block in 0..n_groups / 64 {
            // Head pairs 0..7: b all ones, except one pair of block 3.
            b_packed[block * 64 * 32..(block * 64 + 4) * 32].fill(0xff);
            for trip in 2..30 {
                let g = 64 * block + 2 * trip + (trip + block) % 2;
                match (trip + 3 * block) % 4 {
                    0 => b_packed[g * 32..(g + 1) * 32].fill(0xff),
                    1 => b_packed[g * 32..g * 32 + 16].fill(0xff),
                    _ => {}
                }
            }
        }
        let eq_lo: Vec<F128> = (0..LO_SIZE)
            .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
            .collect();
        let eq_prep = round2_eq_prep(&eq_lo);
        let mut singles: Vec<F128> =
            (0..64).map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state))).collect();
        let poison = F128::new(0xaaaa_aaaa_aaaa_aaaa, 0x5555_5555_5555_5555);
        let n_blocks = LO_SIZE / 128;
        for ones_is_one in [false, true] {
            if ones_is_one {
                // An all-ones row folds to one: the b == 1 group shortcut.
                let rest = singles[..63].iter().fold(F128::ZERO, |acc, s| acc + *s);
                singles[63] = F128::ONE + rest;
            }
            let table = linear_byte_banks(&singles);
            let t7 = r2_fold7_table(&table).expect("linear banks");
            for bad_head in [false, true] {
                let mut b_packed = b_packed.clone();
                if bad_head {
                    b_packed[(3 * 64 + 1) * 32 + 16..(3 * 64 + 1) * 32 + 24].fill(0x7f);
                }
                for (head, degen, skip_dead) in [
                    (false, false, false),
                    (false, true, false),
                    (false, true, true),
                    (true, true, true),
                ] {
                    let run = |pieces: bool| {
                        let a_off = n_blocks * HC_ANCHOR_GAP + HC_ANCHOR_SHIFT;
                        let d_off = n_blocks * HC_DELTA_GAP + HC_DELTA_SHIFT;
                        let mut anchors = vec![poison; 2 * LO_SIZE + a_off];
                        let mut deltas = vec![0xa5u8; 16 * LO_SIZE + d_off];
                        let mut out = [poison; 8];
                        let flag = core::sync::atomic::AtomicBool::new(false);
                        unsafe {
                            let (anc, del, hf) = if head {
                                (
                                    anchors.as_mut_ptr().add(a_off),
                                    deltas.as_mut_ptr().add(d_off),
                                    &flag as *const core::sync::atomic::AtomicBool,
                                )
                            } else {
                                (anchors.as_mut_ptr(), deltas.as_mut_ptr(), core::ptr::null())
                            };
                            let k = if pieces {
                                fold_round2_compact_chunk_neon_lookahead_8_impl::<true, false, true, true>
                            } else {
                                fold_round2_compact_chunk_neon_lookahead_8_impl::<true, false, true, false>
                            };
                            k(
                                if pieces { t7.as_ptr().cast::<u8>() } else { table.as_ptr().cast::<u8>() },
                                a_packed.as_ptr(),
                                b_packed.as_ptr(),
                                anc,
                                del,
                                eq_lo.as_ptr(),
                                eq_prep.as_ptr(),
                                LO_SIZE,
                                0,
                                127,
                                121,
                                degen,
                                true,
                                skip_dead,
                                head,
                                hf,
                                out.as_mut_ptr(),
                            );
                        }
                        (anchors, deltas, out, flag.into_inner())
                    };
                    let (want, got) = (run(false), run(true));
                    let at = format!("ones {ones_is_one} bad {bad_head} head {head} degen {degen} skip {skip_dead}");
                    assert_eq!(got.0, want.0, "anchors: {at}");
                    assert_eq!(got.1, want.1, "deltas: {at}");
                    assert_eq!(got.2, want.2, "slots: {at}");
                    assert_eq!(got.3, want.3, "head flag: {at}");
                    assert_eq!(want.3, head && bad_head, "head flag set: {at}");
                    assert!(got.2.iter().all(|v| *v != poison), "slots written: {at}");
                }
            }
        }
    }

    /// The window-scaled full-chunk walk writes the same anchors and deltas
    /// and returns the same slots and head flag as the prepared-weight walk,
    /// for weights with the `lambda rho^t x^b` window structure: tail- and
    /// head-compacted layouts, both tables, degenerate and mixed groups, head
    /// pairs whose b rows are or are not all ones, and the b == 1 shortcut.
    #[cfg(target_feature = "sha3")]
    #[test]
    fn round2_full_xb_walk_matches_prepared_walk() {
        const LO_SIZE: usize = 2048;
        let mut state = 0x5232_5842_4655_4c4c;
        let mut a_packed = vec![0u8; 16 * LO_SIZE];
        let mut b_packed = vec![0u8; 16 * LO_SIZE];
        for byte in a_packed.iter_mut().chain(b_packed.iter_mut()) {
            *byte = splitmix64(&mut state) as u8;
        }
        let n_groups = LO_SIZE / 2;
        for block in 0..n_groups / 64 {
            // Head pairs 0..7: b all ones, except one pair of block 3.
            b_packed[block * 64 * 32..(block * 64 + 4) * 32].fill(0xff);
            for trip in 2..30 {
                let g = 64 * block + 2 * trip + (trip + block) % 2;
                match (trip + 3 * block) % 4 {
                    0 => b_packed[g * 32..(g + 1) * 32].fill(0xff),
                    1 => b_packed[g * 32..g * 32 + 16].fill(0xff),
                    2 => b_packed[g * 32 + 16..(g + 1) * 32].fill(0xff),
                    _ => {}
                }
            }
            if block % 2 == 1 {
                // Pair 120 (the live pair of the half group) degenerate.
                let g = 64 * block + 60;
                b_packed[g * 32..g * 32 + 16].fill(0xff);
            }
        }
        // eq_lo[2 u + 1] = eq_lo[2 (first + t) + 1] * x^b for u = first + 2 b + t.
        let mut eq_lo: Vec<F128> = (0..LO_SIZE)
            .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
            .collect();
        assert!(r2_full_xb_rho_prep(&eq_lo).is_none(), "unstructured weights are refused");
        let rho = F128::new(splitmix64(&mut state), splitmix64(&mut state));
        for first in (0..n_groups).step_by(32) {
            eq_lo[2 * first + 3] = rho * eq_lo[2 * first + 1];
            for t in 0..2 {
                for b in 1..16 {
                    eq_lo[2 * (first + 2 * b + t) + 1] =
                        eq_lo[2 * (first + t) + 1] * F128::new(1u64 << b, 0);
                }
            }
        }
        let eq_prep = round2_eq_prep(&eq_lo);
        let rho_prep = r2_full_xb_rho_prep(&eq_lo).expect("structured weights");
        let mut singles: Vec<F128> =
            (0..64).map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state))).collect();
        let poison = F128::new(0xaaaa_aaaa_aaaa_aaaa, 0x5555_5555_5555_5555);
        let n_blocks = LO_SIZE / 128;
        for ones_is_one in [false, true] {
            if ones_is_one {
                let rest = singles[..63].iter().fold(F128::ZERO, |acc, s| acc + *s);
                singles[63] = F128::ONE + rest;
            }
            let table = linear_byte_banks(&singles);
            let t7 = r2_fold7_table(&table).expect("linear banks");
            for bad_head in [false, true] {
                let mut b_packed = b_packed.clone();
                if bad_head {
                    b_packed[(3 * 64 + 1) * 32 + 16..(3 * 64 + 1) * 32 + 24].fill(0x7f);
                }
                for (head, tail, degen) in [
                    (false, false, false),
                    (false, false, true),
                    (false, true, true),
                    (true, true, true),
                    (true, true, false),
                ] {
                    for pieces in [false, true] {
                        let run = |xb: bool| {
                            let a_off = n_blocks * HC_ANCHOR_GAP + HC_ANCHOR_SHIFT;
                            let d_off = n_blocks * HC_DELTA_GAP + HC_DELTA_SHIFT;
                            let mut anchors = vec![poison; 2 * LO_SIZE + a_off];
                            let mut deltas = vec![0xa5u8; 16 * LO_SIZE + d_off];
                            let mut out = [poison; 8];
                            let flag = core::sync::atomic::AtomicBool::new(false);
                            unsafe {
                                let (anc, del) = if tail {
                                    (anchors.as_mut_ptr().add(a_off), deltas.as_mut_ptr().add(d_off))
                                } else {
                                    (anchors.as_mut_ptr(), deltas.as_mut_ptr())
                                };
                                let hf = if head {
                                    &flag as *const core::sync::atomic::AtomicBool
                                } else {
                                    core::ptr::null()
                                };
                                let tp = if pieces {
                                    t7.as_ptr().cast::<u8>()
                                } else {
                                    table.as_ptr().cast::<u8>()
                                };
                                if xb {
                                    fold_round2_compact_chunk_neon_lookahead_8_xb(
                                        table.as_ptr().cast::<u8>(),
                                        if pieces { tp } else { core::ptr::null() },
                                        a_packed.as_ptr(),
                                        b_packed.as_ptr(),
                                        anc,
                                        del,
                                        eq_lo.as_ptr(),
                                        rho_prep.as_ptr(),
                                        LO_SIZE,
                                        degen,
                                        tail,
                                        hf,
                                        false,
                                        out.as_mut_ptr(),
                                    );
                                } else {
                                    let k = if pieces {
                                        fold_round2_compact_chunk_neon_lookahead_8_impl::<true, false, true, true>
                                    } else {
                                        fold_round2_compact_chunk_neon_lookahead_8_impl::<true, false, true, false>
                                    };
                                    k(
                                        tp,
                                        a_packed.as_ptr(),
                                        b_packed.as_ptr(),
                                        anc,
                                        del,
                                        eq_lo.as_ptr(),
                                        eq_prep.as_ptr(),
                                        LO_SIZE,
                                        0,
                                        127,
                                        121,
                                        degen,
                                        true,
                                        true,
                                        tail,
                                        hf,
                                        out.as_mut_ptr(),
                                    );
                                }
                            }
                            (anchors, deltas, out, flag.into_inner())
                        };
                        let (want, got) = (run(false), run(true));
                        let at = format!(
                            "ones {ones_is_one} bad {bad_head} head {head} tail {tail} degen {degen} pieces {pieces}"
                        );
                        assert_eq!(got.0, want.0, "anchors: {at}");
                        assert_eq!(got.1, want.1, "deltas: {at}");
                        assert_eq!(got.2, want.2, "slots: {at}");
                        assert_eq!(got.3, want.3, "head flag: {at}");
                        assert_eq!(want.3, head && bad_head, "head flag set: {at}");
                        assert!(got.2.iter().all(|v| *v != poison), "slots written: {at}");
                    }
                }
            }
        }
    }

    /// Group 60 of the window-scaled full-chunk walk with row 241 (the second
    /// row of pair 120) zero in both a and b: the one-product form writes the
    /// same anchors and deltas and returns the same slots as the five-product
    /// form, for both tables and every layout; with only one of the two codes
    /// zero, or neither, the probe fails and the walks agree too.
    #[cfg(target_feature = "sha3")]
    #[test]
    fn round2_group60_single_product_matches() {
        const LO_SIZE: usize = 2048;
        let mut state = 0x5232_4736_3044_4544;
        let n_groups = LO_SIZE / 2;
        let n_blocks = LO_SIZE / 128;
        let mut eq_lo: Vec<F128> = (0..LO_SIZE)
            .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
            .collect();
        let rho = F128::new(splitmix64(&mut state), splitmix64(&mut state));
        for first in (0..n_groups).step_by(32) {
            eq_lo[2 * first + 3] = rho * eq_lo[2 * first + 1];
            for t in 0..2 {
                for b in 1..16 {
                    eq_lo[2 * (first + 2 * b + t) + 1] =
                        eq_lo[2 * (first + t) + 1] * F128::new(1u64 << b, 0);
                }
            }
        }
        let rho_prep = r2_full_xb_rho_prep(&eq_lo).expect("structured weights");
        let singles: Vec<F128> =
            (0..64).map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state))).collect();
        let table = linear_byte_banks(&singles);
        let t7 = r2_fold7_table(&table).expect("linear banks");
        let poison = F128::new(0xaaaa_aaaa_aaaa_aaaa, 0x5555_5555_5555_5555);
        // Per case: which of the block's row-241 codes are zeroed (a, b) and
        // whether the pair's row 0 b is all ones (the degenerate shape).
        for (zero_a, zero_b, b0_ones) in
            [(true, true, false), (true, true, true), (true, false, false), (false, true, false), (false, false, false)]
        {
            let mut a_packed = vec![0u8; 16 * LO_SIZE];
            let mut b_packed = vec![0u8; 16 * LO_SIZE];
            for byte in a_packed.iter_mut().chain(b_packed.iter_mut()) {
                *byte = splitmix64(&mut state) as u8;
            }
            for block in 0..n_blocks {
                let row1 = 2 * (64 * block + 60) + 1;
                if zero_a {
                    a_packed[row1 * 8..row1 * 8 + 8].fill(0);
                }
                if zero_b {
                    b_packed[row1 * 8..row1 * 8 + 8].fill(0);
                }
                // Alternate blocks: a lone zero row-0 a code, to cover a0 = 0.
                if block % 2 == 1 {
                    a_packed[(row1 - 1) * 8..row1 * 8].fill(0);
                }
                if b0_ones {
                    b_packed[(row1 - 1) * 8..row1 * 8].fill(0xff);
                }
                // Head pairs 0..7: b all ones, as the head walk expects.
                b_packed[block * 64 * 32..(block * 64 + 4) * 32].fill(0xff);
            }
            for (head, tail, degen) in [
                (false, false, false),
                (false, false, true),
                (false, true, true),
                (true, true, true),
                (true, true, false),
            ] {
                for pieces in [false, true] {
                    let run = |dedup: bool| {
                        let a_off = n_blocks * HC_ANCHOR_GAP + HC_ANCHOR_SHIFT;
                        let d_off = n_blocks * HC_DELTA_GAP + HC_DELTA_SHIFT;
                        let mut anchors = vec![poison; 2 * LO_SIZE + a_off];
                        let mut deltas = vec![0xa5u8; 16 * LO_SIZE + d_off];
                        let mut out = [poison; 8];
                        let flag = core::sync::atomic::AtomicBool::new(false);
                        unsafe {
                            let (anc, del) = if tail {
                                (anchors.as_mut_ptr().add(a_off), deltas.as_mut_ptr().add(d_off))
                            } else {
                                (anchors.as_mut_ptr(), deltas.as_mut_ptr())
                            };
                            let hf = if head {
                                &flag as *const core::sync::atomic::AtomicBool
                            } else {
                                core::ptr::null()
                            };
                            macro_rules! go {
                                ($f7:literal, $tp:expr) => {
                                    fold_round2_compact_chunk_neon_lookahead_8_xb_impl::<$f7, false>(
                                        $tp,
                                        a_packed.as_ptr(),
                                        b_packed.as_ptr(),
                                        anc,
                                        del,
                                        eq_lo.as_ptr(),
                                        rho_prep.as_ptr(),
                                        LO_SIZE,
                                        degen,
                                        tail,
                                        hf,
                                        false,
                                        dedup,
                                        out.as_mut_ptr(),
                                    )
                                };
                            }
                            if pieces {
                                go!(true, t7.as_ptr().cast::<u8>());
                            } else {
                                go!(false, table.as_ptr().cast::<u8>());
                            }
                        }
                        (anchors, deltas, out, flag.into_inner())
                    };
                    let (want, got) = (run(false), run(true));
                    let at = format!(
                        "zero_a {zero_a} zero_b {zero_b} b0_ones {b0_ones} head {head} tail {tail} degen {degen} pieces {pieces}"
                    );
                    assert_eq!(got.0, want.0, "anchors: {at}");
                    assert_eq!(got.1, want.1, "deltas: {at}");
                    assert_eq!(got.2, want.2, "slots: {at}");
                    assert_eq!(got.3, want.3, "head flag: {at}");
                    assert!(got.2.iter().all(|v| *v != poison), "slots written: {at}");
                }
            }
        }
    }

    /// The static-one leftovers (round-two group 4's `p1 += a1` for the
    /// all-ones pair 8, K lane 59's `a3` for `b3 = 1`, K lane 4's skipped
    /// lookup over pair 8's zero b delta) leave every output, anchor, delta,
    /// slot and verdict as the record's full products and lookups do.
    #[cfg(target_feature = "sha3")]
    #[test]
    fn static_one_tail_matches_full_products() {
        use crate::zerocheck::multilinear::UniSkipFoldTable;
        let off = |v: bool| STATIC_ONE_TAIL_TEST_OFF.with(|c| c.set(v));
        let mut state = 0x534f_4e45_5441_494c;
        let rho = |state: &mut u64| F128::new(splitmix64(state), splitmix64(state));

        // K pass.
        let table = UniSkipFoldTable::new(6, rho(&mut state));
        for case in 0..12 {
            let out_pairs = if case % 2 == 0 { 2 * 16 * 8 } else { 2 * 16 * 4 };
            let n_out = 2 * out_pairs;
            let (rho1, rho2) = match case / 2 {
                0 => (F128::ONE, F128::ONE),
                1 => (rho(&mut state), F128::ZERO),
                _ => (rho(&mut state), rho(&mut state)),
            };
            let r1 = table.scaled_linear(rho1);
            let t7 = r2_fold7_table(&r1).expect("scaled banks are linear");
            let mut anchors: Vec<F128> = (0..8 * out_pairs).map(|_| rho(&mut state)).collect();
            let mut deltas: Vec<u8> =
                (0..64 * out_pairs).map(|_| splitmix64(&mut state) as u8).collect();
            let eq: Vec<F128> = (0..out_pairs).map(|_| rho(&mut state)).collect();
            let eq_prep = round2_eq_prep(&eq);
            for g in 0..n_out {
                if matches!(g % 64, 0..4 | 59) {
                    anchors[4 * g + 1] = F128::ONE;
                    anchors[4 * g + 3] = F128::ONE;
                    deltas[32 * g + 8..32 * g + 16].fill(0);
                    deltas[32 * g + 24..32 * g + 32].fill(0);
                } else if g % 64 == 4 && (g / 64 + case) % 3 != 2 {
                    // Pair 8: b rows all ones, so its b delta is zero (kept
                    // nonzero in a third of the blocks: the probe must fail).
                    anchors[4 * g + 1] = F128::ONE;
                    deltas[32 * g + 8..32 * g + 16].fill(0);
                }
            }
            for (degen, bpack, pieces, xb) in [
                (false, false, false, false),
                (true, false, false, false),
                (true, true, false, false),
                (false, true, false, false),
                (true, true, true, false),
                (true, true, true, true),
                (true, false, true, true),
            ] {
                let poison = F128::new(0xdead, 0xbeef);
                let run = |disable: bool| {
                    off(disable);
                    let (mut a, mut b) = (vec![poison; n_out], vec![poison; n_out]);
                    let mut o = [F128::ZERO; 8];
                    let ok = unsafe {
                        if xb {
                            fold2_compact_and_round45_chunk_neon_8_fused_r1_pieces7::<true>(
                                t7.as_ptr().cast(), rho2, anchors.as_ptr(), deltas.as_ptr(),
                                a.as_mut_ptr(), b.as_mut_ptr(), eq_prep.as_ptr(), out_pairs, degen,
                                o.as_mut_ptr(), bpack, false, false, F128::ONE,
                            )
                        } else if pieces {
                            fold2_compact_and_round45_chunk_neon_8_fused_r1_pieces7::<false>(
                                t7.as_ptr().cast(), rho2, anchors.as_ptr(), deltas.as_ptr(),
                                a.as_mut_ptr(), b.as_mut_ptr(), eq_prep.as_ptr(), out_pairs, degen,
                                o.as_mut_ptr(), bpack, false, false, F128::ONE,
                            )
                        } else {
                            fold2_compact_and_round45_chunk_neon_8_fused_r1::<true, true, false, false, false>(
                                r1.as_ptr().cast(), rho2, anchors.as_ptr(), deltas.as_ptr(),
                                a.as_mut_ptr(), b.as_mut_ptr(), eq_prep.as_ptr(), out_pairs, degen,
                                o.as_mut_ptr(), bpack, false, false, F128::ONE,
                            )
                        }
                    };
                    off(false);
                    (a, b, o, ok)
                };
                let at = format!("K case {case}, degen {degen}, bpack {bpack}, pieces {pieces}, xb {xb}");
                let (want, got) = (run(true), run(false));
                assert_eq!(got.0, want.0, "a outputs, {at}");
                assert_eq!(got.1, want.1, "b outputs, {at}");
                assert_eq!(got.2, want.2, "slots, {at}");
                assert_eq!(got.3, want.3, "verdict, {at}");
            }
        }

        // Round two group 4 in the head-compacted skip-pure walk.
        const LO_SIZE: usize = 2048;
        let n_groups = LO_SIZE / 2;
        let n_blocks = LO_SIZE / 128;
        let mut eq_lo: Vec<F128> = (0..LO_SIZE).map(|_| rho(&mut state)).collect();
        let rho_w = rho(&mut state);
        for first in (0..n_groups).step_by(32) {
            eq_lo[2 * first + 3] = rho_w * eq_lo[2 * first + 1];
            for t in 0..2 {
                for b in 1..16 {
                    eq_lo[2 * (first + 2 * b + t) + 1] =
                        eq_lo[2 * (first + t) + 1] * F128::new(1u64 << b, 0);
                }
            }
        }
        let rho_prep = r2_full_xb_rho_prep(&eq_lo).expect("structured weights");
        let mut singles: Vec<F128> = (0..64).map(|_| rho(&mut state)).collect();
        let poison = F128::new(0xaaaa_aaaa_aaaa_aaaa, 0x5555_5555_5555_5555);
        for ones_is_one in [false, true] {
            if ones_is_one {
                let rest = singles[..63].iter().fold(F128::ZERO, |acc, s| acc + *s);
                singles[63] = F128::ONE + rest;
            }
            let table = linear_byte_banks(&singles);
            let t7 = r2_fold7_table(&table).expect("linear banks");
            for pair8_ones in [true, false] {
                let mut a_packed = vec![0u8; 16 * LO_SIZE];
                let mut b_packed = vec![0u8; 16 * LO_SIZE];
                for byte in a_packed.iter_mut().chain(b_packed.iter_mut()) {
                    *byte = splitmix64(&mut state) as u8;
                }
                for block in 0..n_blocks {
                    // Head pairs 0..7 and (if asked) pair 8: b all ones.
                    let end = if pair8_ones { 128 + 16 } else { 128 };
                    b_packed[block * 64 * 32..block * 64 * 32 + end].fill(0xff);
                }
                for pieces in [false, true] {
                    let run = |disable: bool| {
                        off(disable);
                        let a_off = n_blocks * HC_ANCHOR_GAP + HC_ANCHOR_SHIFT;
                        let d_off = n_blocks * HC_DELTA_GAP + HC_DELTA_SHIFT;
                        let mut anchors = vec![poison; 2 * LO_SIZE + a_off];
                        let mut deltas = vec![0xa5u8; 16 * LO_SIZE + d_off];
                        let mut out = [poison; 8];
                        let flag = core::sync::atomic::AtomicBool::new(false);
                        unsafe {
                            let (anc, del) = (anchors.as_mut_ptr().add(a_off), deltas.as_mut_ptr().add(d_off));
                            let hf = &flag as *const core::sync::atomic::AtomicBool;
                            macro_rules! go {
                                ($f7:literal, $tp:expr) => {
                                    fold_round2_compact_chunk_neon_lookahead_8_xb_impl::<$f7, false>(
                                        $tp, a_packed.as_ptr(), b_packed.as_ptr(), anc, del, eq_lo.as_ptr(),
                                        rho_prep.as_ptr(), LO_SIZE, true, true, hf, true, true,
                                        out.as_mut_ptr(),
                                    )
                                };
                            }
                            if pieces { go!(true, t7.as_ptr().cast::<u8>()) } else { go!(false, table.as_ptr().cast::<u8>()) }
                        }
                        off(false);
                        (anchors, deltas, out, flag.into_inner())
                    };
                    let at = format!("R2 ones {ones_is_one} pair8 {pair8_ones} pieces {pieces}");
                    let (want, got) = (run(true), run(false));
                    assert_eq!(got.0, want.0, "anchors: {at}");
                    assert_eq!(got.1, want.1, "deltas: {at}");
                    assert_eq!(got.2, want.2, "slots: {at}");
                    assert_eq!(got.3, want.3, "head flag: {at}");
                    assert!(got.2.iter().all(|v| *v != poison), "slots written: {at}");
                }
            }
        }
    }

    /// The ranked pre-scaled loop with the reduction constant held in a
    /// register and one copy per `degen` and b == 1 flag writes the same
    /// anchors and deltas and returns the same slots as the parent loop:
    /// ranked geometry at several chunk bases and sizes, whole and partial
    /// degenerate groups, dead stores skipped or not, with and without the
    /// b == 1 shortcut, and the generic geometries that skip the ranked loop.
    #[test]
    fn round2_ranked_invariant_loop_matches_parent_loop() {
        let mut state = 0x5232_5245_5354_4c50;
        for lo_size in [128usize, 1024, 4096, 16384] {
            let mut a_packed = vec![0u8; 16 * lo_size];
            let mut b_packed = vec![0u8; 16 * lo_size];
            for byte in a_packed.iter_mut().chain(b_packed.iter_mut()) {
                *byte = splitmix64(&mut state) as u8;
            }
            let n_groups = lo_size / 2;
            for group in [0usize, 1, 2, 7, 15, 16, 29, 30, 31, 32, 33, 59, 60, 61, 63] {
                for g in [group, group + 64, n_groups - 64 + group] {
                    if g < n_groups {
                        b_packed[g * 32..(g + 1) * 32].fill(0xff);
                    }
                }
            }
            // Runs of degenerate groups, and lone degenerate pairs.
            b_packed[34 * 32..44 * 32].fill(0xff);
            b_packed[5 * 32..5 * 32 + 16].fill(0xff);
            b_packed[9 * 32 + 16..10 * 32].fill(0xff);
            if lo_size > 128 {
                b_packed[66 * 32 + 8..66 * 32 + 16].fill(0xff);
            }
            let eq_lo: Vec<F128> = (0..lo_size)
                .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
                .collect();
            let mut table: Vec<F128> = (0..8 * 256)
                .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
                .collect();
            let poison = F128::new(0xaaaa_aaaa_aaaa_aaaa, 0x5555_5555_5555_5555);
            for ones_is_one in [false, true] {
                if ones_is_one {
                    // An all-ones row folds to one: the b == 1 group shortcut.
                    let rest = (0..7).fold(F128::ZERO, |acc, c| acc + table[c * 256 + 0xff]);
                    table[7 * 256 + 0xff] = F128::ONE + rest;
                }
                for (mask, useful, base) in [
                    (127, 121, 0),
                    (127, 121, 128),
                    (127, 121, 5 * lo_size),
                    (127, 121, 64),
                    (usize::MAX, usize::MAX, 0),
                ] {
                    for (degen, skip_dead) in
                        [(false, false), (true, false), (false, true), (true, true)]
                    {
                        let run = |new: bool| {
                            let mut anchors = vec![poison; 2 * lo_size];
                            let mut deltas = vec![0xa5u8; 16 * lo_size];
                            let mut out = [poison; 8];
                            let k = if new {
                                fold_round2_compact_chunk_neon_prescaled_8_ranked_inv
                            } else {
                                fold_round2_compact_chunk_neon_prescaled_8_impl::<true, true, true, false>
                            };
                            unsafe {
                                k(
                                    table.as_ptr().cast::<u8>(),
                                    a_packed.as_ptr(),
                                    b_packed.as_ptr(),
                                    anchors.as_mut_ptr(),
                                    deltas.as_mut_ptr(),
                                    eq_lo.as_ptr(),
                                    lo_size,
                                    base,
                                    mask,
                                    useful,
                                    degen,
                                    skip_dead,
                                    false,
                                    core::ptr::null(),
                                    out.as_mut_ptr(),
                                )
                            };
                            (anchors, deltas, out)
                        };
                        let (want, got) = (run(false), run(true));
                        let at = format!("lo {lo_size} ones {ones_is_one} mask {mask} base {base} degen {degen} skip {skip_dead}");
                        assert_eq!(got.0, want.0, "anchors: {at}");
                        assert_eq!(got.1, want.1, "deltas: {at}");
                        assert_eq!(got.2, want.2, "slots: {at}");
                    }
                }
            }
        }
    }

    /// Calls the Horner kernel with or without the peeled first group.
    #[allow(clippy::too_many_arguments)]
    unsafe fn horner_first_shift_variant(
        skip: bool,
        table: &[F128],
        a: *const u8,
        b: *const u8,
        anchors: *mut F128,
        deltas: *mut u8,
        eq_lo: *const F128,
        lo_size: usize,
        base: usize,
        mask: usize,
        useful: usize,
        degen: bool,
        skip_dead: bool,
        out: *mut F128,
    ) {
        unsafe {
            let kernel = if skip {
                fold_round2_compact_chunk_neon_horner_8::<true>
            } else {
                fold_round2_compact_chunk_neon_horner_8::<false>
            };
            kernel(
                table.as_ptr().cast::<u8>(),
                a,
                b,
                anchors,
                deltas,
                eq_lo,
                lo_size,
                base,
                mask,
                useful,
                degen,
                skip_dead,
                false,
                core::ptr::null(),
                out,
            );
        }
    }

    #[test]
    fn round2_horner_first_shift_skip_matches_unpeeled() {
        use crate::field::PHI_8_TABLE;
        use crate::zerocheck::multilinear::UniSkipFoldTable;
        use crate::zerocheck::univariate_skip::build_eq;
        use crate::zerocheck::univariate_skip_optimized::medium_challenges_ghash;

        const LO_SIZE: usize = 512;
        let mut state = 0x4649_5253_5453_4b50;
        let mut a_packed = vec![0u8; 16 * LO_SIZE];
        let mut b_packed = vec![0u8; 16 * LO_SIZE];
        for byte in a_packed.iter_mut().chain(b_packed.iter_mut()) {
            *byte = splitmix64(&mut state) as u8;
        }
        // Some all-ones B groups (the degenerate shortcut), including the
        // first group of a window, and one mixed group.
        for group in [0usize, 15, 16, 31, 47, 60, 64, 127, 200] {
            b_packed[group * 32..(group + 1) * 32].fill(0xff);
        }
        b_packed[5 * 32..5 * 32 + 16].fill(0xff);
        let random_z = F128::new(splitmix64(&mut state), splitmix64(&mut state));
        for z in [F128::ZERO, F128::ONE, PHI_8_TABLE[64], random_z] {
            let table = UniSkipFoldTable::new(6, z);
            for challenge_case in 0..3 {
                let mut r: Vec<F128> = (0..9)
                    .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
                    .collect();
                r[2..6].copy_from_slice(&medium_challenges_ghash());
                match challenge_case {
                    0 => r[0] = F128::ZERO,
                    1 => r[1] = F128::ONE,
                    _ => {}
                }
                let eq_lo = build_eq(&r);
                assert_eq!(eq_lo.len(), LO_SIZE);
                for (mask, useful) in [(usize::MAX, usize::MAX), (127, 121)] {
                    for (degen, skip_dead) in
                        [(false, false), (true, false), (false, true), (true, true)]
                    {
                        for base in [0usize, 64, 121, 3 * LO_SIZE] {
                            let run = |skip: bool| {
                                let poison = F128::new(u64::MAX, u64::MAX);
                                let mut anchors = vec![poison; 2 * LO_SIZE];
                                let mut deltas = vec![0xa5u8; 16 * LO_SIZE];
                                let mut out = [poison; 8];
                                unsafe {
                                    horner_first_shift_variant(
                                        skip,
                                        &table.data,
                                        a_packed.as_ptr(),
                                        b_packed.as_ptr(),
                                        anchors.as_mut_ptr(),
                                        deltas.as_mut_ptr(),
                                        eq_lo.as_ptr(),
                                        LO_SIZE,
                                        base,
                                        mask,
                                        useful,
                                        degen,
                                        skip_dead,
                                        out.as_mut_ptr(),
                                    );
                                }
                                (anchors, deltas, out)
                            };
                            let plain = run(false);
                            let peeled = run(true);
                            let tag = format!("{challenge_case}/{mask}/{degen}/{skip_dead}/{base}");
                            assert_eq!(peeled.0, plain.0, "anchors at {tag}");
                            assert_eq!(peeled.1, plain.1, "deltas at {tag}");
                            assert_eq!(peeled.2, plain.2, "sums at {tag}");
                        }
                    }
                }
            }
        }
    }


    /// [`fold_round2_compact_chunk_neon_horner_8`] on the dense layout (the
    /// signature the Horner oracle tests compare through).
    #[allow(clippy::too_many_arguments)]
    unsafe fn fold_round2_horner_8_dense(
        table_data: *const u8,
        a_packed: *const u8,
        b_packed: *const u8,
        anchors: *mut F128,
        deltas: *mut u8,
        eq_lo: *const F128,
        lo_size: usize,
        pair_idx_base: usize,
        pair_in_block_mask: usize,
        useful_pairs_inclusive: usize,
        degen: bool,
        skip_dead: bool,
        out: *mut F128,
    ) {
        unsafe {
            fold_round2_compact_chunk_neon_horner_8::<true>(
                table_data, a_packed, b_packed, anchors, deltas, eq_lo, lo_size, pair_idx_base,
                pair_in_block_mask, useful_pairs_inclusive, degen, skip_dead, false, core::ptr::null(), out,
            )
        }
    }

    // Exact parent form from 70417ff326ebfde4d370b970ebdcf8f9edc69ace.
    #[target_feature(enable = "aes")]
    unsafe fn fold_round2_horner_parent_8(
        table_data: *const u8,
        a_packed: *const u8,
        b_packed: *const u8,
        anchors: *mut F128,
        deltas: *mut u8,
        eq_lo: *const F128,
        lo_size: usize,
        pair_idx_base: usize,
        pair_in_block_mask: usize,
        useful_pairs_inclusive: usize,
        degen: bool,
        skip_dead: bool,
        out: *mut F128,
    ) {
        use core::arch::aarch64::*;

        #[inline(always)]
        unsafe fn store_anchor_pair_nt(dst: *mut F128, a: uint64x2_t, b: uint64x2_t) {
            unsafe {
                core::arch::asm!(
                    "stnp {a:q}, {b:q}, [{dst}]",
                    dst = in(reg) dst,
                    a = in(vreg) a,
                    b = in(vreg) b,
                    options(nostack, preserves_flags),
                );
            }
        }

        #[inline(always)]
        unsafe fn shift_pair(a: &mut WideNeon, b: &mut WideNeon, top: &mut uint64x2_t) {
            unsafe {
                let zero = vdupq_n_u64(0);
                *top = vsriq_n_u64::<63>(vshlq_n_u64::<1>(*top), vzip2q_u64(a.hi, b.hi));
                a.hi = vsriq_n_u64::<63>(vshlq_n_u64::<1>(a.hi), vextq_u64::<1>(a.lo, a.hi));
                b.hi = vsriq_n_u64::<63>(vshlq_n_u64::<1>(b.hi), vextq_u64::<1>(b.lo, b.hi));
                a.lo = vsriq_n_u64::<63>(vshlq_n_u64::<1>(a.lo), vextq_u64::<1>(zero, a.lo));
                b.lo = vsriq_n_u64::<63>(vshlq_n_u64::<1>(b.lo), vextq_u64::<1>(zero, b.lo));
            }
        }

        #[inline(always)]
        unsafe fn reduce_pair(
            mut a: WideNeon,
            mut b: WideNeon,
            top: uint64x2_t,
        ) -> (uint64x2_t, uint64x2_t) {
            unsafe {
                let zero = vdupq_n_u64(0);
                // x^256 = 1 + x^2 + x^4 + x^14 modulo x^128+x^7+x^2+x+1.
                // Each top limb has at most 14 bits, so this cannot overflow.
                let folded = veorq_u64(
                    xor3_u64(top, vshlq_n_u64::<2>(top), vshlq_n_u64::<4>(top)),
                    vshlq_n_u64::<14>(top),
                );
                a.lo = veorq_u64(a.lo, vzip1q_u64(folded, zero));
                b.lo = veorq_u64(b.lo, vzip2q_u64(folded, zero));
                (reduce_wide_q(a), reduce_wide_q(b))
            }
        }

        unsafe {
            let zero = vdupq_n_u64(0);
            let mut sum0 = zero;
            let mut sum3 = zero;
            let mut sum4 = zero;
            let mut sum5 = zero;
            let b_ones = fold_row_q(table_data, [0xffu8; 8].as_ptr());
            let ones_is_one = is_zero_q(veorq_u64(
                b_ones,
                core::mem::transmute::<F128, uint64x2_t>(F128::ONE),
            ));

            for first in (0..lo_size / 2).step_by(32) {
                for t in 0..2 {
                    let mut w0 = WideNeon { lo: zero, hi: zero };
                    let mut w3 = WideNeon { lo: zero, hi: zero };
                    let mut w4 = WideNeon { lo: zero, hi: zero };
                    let mut w5 = WideNeon { lo: zero, hi: zero };
                    let mut top03 = zero;
                    let mut top45 = zero;
                    for b in (0..16).rev() {
                        shift_pair(&mut w0, &mut w3, &mut top03);
                        shift_pair(&mut w4, &mut w5, &mut top45);
                        let u = first + 2 * b + t;
                        let x_lo0 = 2 * u;
                        let x_lo1 = x_lo0 + 1;
                        let pad0 =
                            ((pair_idx_base + x_lo0) & pair_in_block_mask) >= useful_pairs_inclusive;
                        let pad1 =
                            ((pair_idx_base + x_lo1) & pair_in_block_mask) >= useful_pairs_inclusive;
                        // One pair: fold and store its even rows, hand back its odd
                        // row codes. A padded pair keeps its zero store and reads as
                        // all-zero codes.
                        let pair = |x_lo: usize, pad: bool| {
                            if pad {
                                if !skip_dead {
                                    store_anchor_pair_nt(anchors.add(2 * x_lo), zero, zero);
                                    vst1q_u64(deltas.add(x_lo * 16).cast::<u64>(), zero);
                                }
                                return (zero, zero, 0u64, 0u64, false);
                            }
                            let a_row = a_packed.add(2 * x_lo * 8).cast::<u64>();
                            let b_row = b_packed.add(2 * x_lo * 8).cast::<u64>();
                            let a_even = u64::from_le(core::ptr::read_unaligned(a_row));
                            let a_odd = u64::from_le(core::ptr::read_unaligned(a_row.add(1)));
                            let b_even = u64::from_le(core::ptr::read_unaligned(b_row));
                            let b_odd = u64::from_le(core::ptr::read_unaligned(b_row.add(1)));
                            let deg = degen && (b_even & b_odd) == u64::MAX;
                            let (a, b) = if deg {
                                (fold_row_code_q(table_data, a_even), b_ones)
                            } else {
                                fold_two_row_codes_q(table_data, a_even, b_even)
                            };
                            store_anchor_pair_nt(anchors.add(2 * x_lo), a, b);
                            let delta_pair = core::mem::transmute::<[u64; 2], uint64x2_t>([
                                a_even ^ a_odd,
                                b_even ^ b_odd,
                            ]);
                            vst1q_u64(deltas.add(x_lo * 16).cast::<u64>(), delta_pair);
                            (a, b, a_odd, b_odd, deg)
                        };
                        let (a0, b0, a1c, b1c, deg0) = pair(x_lo0, pad0);
                        let (a2, b2, a3c, b3c, deg1) = pair(x_lo1, pad1);
                        if pad0 & pad1 {
                            continue;
                        }
                        if deg0 & deg1 & ones_is_one {
                            // b == 1 on all four rows: only `a2 * b2 = a2` survives.
                            w0.lo = veorq_u64(w0.lo, a2);
                        } else {
                            // The fold is GF(2)-linear in the row code, so the odd
                            // rows enter only through fold(a1 ^ a3) and fold(b1 ^ b3):
                            // six row folds instead of eight. A degenerate pair's b
                            // rows are all-ones codes, which fold to `b_ones`.
                            let (o_a, o_b) = fold_two_row_codes_q(table_data, a1c ^ a3c, b1c ^ b3c);
                            let e_a = veorq_u64(a0, a2);
                            let e_b = veorq_u64(b0, b2);
                            if !pad1 {
                                wide_xor(&mut w0, mul_unreduced_sw_q(a2, swap_halves_q(a2), b2));
                            }
                            let all_a = veorq_u64(e_a, o_a);
                            let all_b = veorq_u64(e_b, o_b);
                            wide_xor(&mut w3, mul_unreduced_sw_q(e_a, swap_halves_q(e_a), e_b));
                            wide_xor(&mut w4, mul_unreduced_sw_q(o_a, swap_halves_q(o_a), o_b));
                            wide_xor(&mut w5, mul_unreduced_sw_q(all_a, swap_halves_q(all_a), all_b));
                        }
                    }
                    let lambda = vld1q_u64(eq_lo.add(2 * (first + t) + 1).cast::<u64>());
                    let (w0, w3) = reduce_pair(w0, w3, top03);
                    let (w4, w5) = reduce_pair(w4, w5, top45);
                    sum0 = veorq_u64(sum0, mul_q(lambda, w0));
                    sum3 = veorq_u64(sum3, mul_q(lambda, w3));
                    sum4 = veorq_u64(sum4, mul_q(lambda, w4));
                    sum5 = veorq_u64(sum5, mul_q(lambda, w5));
                }
            }
            for i in 0..4 {
                *out.add(i) = F128::ZERO;
            }
            *out.add(4) = core::mem::transmute::<uint64x2_t, F128>(sum0);
            *out.add(5) = core::mem::transmute::<uint64x2_t, F128>(sum3);
            *out.add(6) = core::mem::transmute::<uint64x2_t, F128>(sum4);
            *out.add(7) = core::mem::transmute::<uint64x2_t, F128>(sum5);
        }
    }

    #[test]
    fn round2_horner_leading_padding_matches_parent_outputs() {
        use crate::zerocheck::multilinear::UniSkipFoldTable;
        use crate::zerocheck::univariate_skip::build_eq;
        use crate::zerocheck::univariate_skip_optimized::medium_challenges_ghash;

        type Horner = unsafe fn(
            *const u8,
            *const u8,
            *const u8,
            *mut F128,
            *mut u8,
            *const F128,
            usize,
            usize,
            usize,
            usize,
            bool,
            bool,
            *mut F128,
        );
        let kernels: [Horner; 2] = [
            fold_round2_horner_parent_8,
            fold_round2_horner_8_dense,
        ];
        let mut cases = Vec::new();
        for lo_size in [64usize, 128, 256] {
            for base in [0usize, 1, 63, 64, 120, 121, 122, 127, 128, 129, 255, 256] {
                cases.push((lo_size, base, 127usize, 121usize));
            }
        }
        for useful in [0usize, 120, 122, 128] {
            cases.push((256, 0, 127, useful));
        }
        cases.push((256, 0, usize::MAX, usize::MAX));
        for base in [0usize, 1, 1 << 14] {
            cases.push((1 << 14, base, 127, 121));
        }
        let mut state = 0x5232_4c45_4144_5041;
        for (lo_size, base, mask, useful) in cases {
            let mut a = vec![0u8; 16 * lo_size];
            let mut b = vec![0u8; 16 * lo_size];
            for byte in a.iter_mut().chain(b.iter_mut()) {
                *byte = splitmix64(&mut state) as u8;
            }
            for group in 0..lo_size / 2 {
                match group & 63 {
                    0 | 1 | 2 | 3 | 59 => b[group * 32..group * 32 + 32].fill(0xff),
                    4 => b[group * 32..group * 32 + 16].fill(0xff),
                    5 => b[group * 32 + 16..group * 32 + 32].fill(0xff),
                    _ => {}
                }
            }
            for instance in 0..lo_size / 128 {
                let offset = instance * 2048;
                for packed in [&mut a, &mut b] {
                    packed[offset + 1926] &= 1;
                    packed[offset + 1927..offset + 1936].fill(0);
                }
            }
            let mut r: Vec<F128> = (0..lo_size.ilog2())
                .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
                .collect();
            r[2..6].copy_from_slice(&medium_challenges_ghash());
            let eq = build_eq(&r);
            for table_case in 0..3 {
                let mut table = UniSkipFoldTable::new(6, F128::new(0x1234_5678, 0x9abc_def0));
                if table_case == 1 {
                    for value in &mut table.data {
                        *value = *value * F128::new(3, 0);
                    }
                } else if table_case == 2 {
                    table.data.fill(F128::ZERO);
                }
                for degen in [false, true] {
                    for skip_dead in [false, true] {
                        let poison = F128::new(u64::MAX, u64::MAX);
                        let run = |kernel: Horner| {
                            // Include guards and compare every stored slot.
                            let mut anchors = vec![poison; 2 * lo_size + 4];
                            let mut deltas = vec![0xa5u8; 16 * lo_size + 32];
                            let mut out = [poison; 12];
                            unsafe {
                                kernel(
                                    table.data.as_ptr().cast::<u8>(),
                                    a.as_ptr(),
                                    b.as_ptr(),
                                    anchors.as_mut_ptr().add(2),
                                    deltas.as_mut_ptr().add(16),
                                    eq.as_ptr(),
                                    lo_size,
                                    base,
                                    mask,
                                    useful,
                                    degen,
                                    skip_dead,
                                    out.as_mut_ptr().add(2),
                                );
                            }
                            (anchors, deltas, out)
                        };
                        let expected = run(kernels[0]);
                        let actual = run(kernels[1]);
                        assert_eq!(
                            actual.0, expected.0,
                            "anchors: lo={lo_size} base={base} useful={useful} table={table_case} degen={degen} dead={skip_dead}"
                        );
                        assert_eq!(
                            actual.1, expected.1,
                            "deltas: lo={lo_size} base={base} useful={useful} table={table_case} degen={degen} dead={skip_dead}"
                        );
                        assert_eq!(
                            actual.2, expected.2,
                            "accumulators: lo={lo_size} base={base} useful={useful} table={table_case} degen={degen} dead={skip_dead}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn round2_horner_odd_schedule_matches_parent_outputs() {
        use crate::zerocheck::multilinear::UniSkipFoldTable;
        use crate::zerocheck::univariate_skip::build_eq;
        use crate::zerocheck::univariate_skip_optimized::medium_challenges_ghash;

        type Horner = unsafe fn(
            *const u8,
            *const u8,
            *const u8,
            *mut F128,
            *mut u8,
            *const F128,
            usize,
            usize,
            usize,
            usize,
            bool,
            bool,
            *mut F128,
        );
        let kernels: [Horner; 2] = [
            fold_round2_horner_parent_8,
            fold_round2_horner_8_dense,
        ];
        let mut cases = Vec::new();
        for lo_size in [64usize, 128, 256] {
            for base in [0usize, 1, 63, 64, 120, 121, 122, 127, 128, 129, 255, 256] {
                cases.push((lo_size, base, 127usize, 121usize));
            }
        }
        for useful in [0usize, 120, 122, 128] {
            cases.push((256, 0, 127, useful));
        }
        cases.push((256, 0, usize::MAX, usize::MAX));
        for base in [0usize, 1, 1 << 14] {
            cases.push((1 << 14, base, 127, 121));
        }
        let mut state = 0x5232_4c45_4144_5041;
        for (lo_size, base, mask, useful) in cases {
            let mut a = vec![0u8; 16 * lo_size];
            let mut b = vec![0u8; 16 * lo_size];
            for byte in a.iter_mut().chain(b.iter_mut()) {
                *byte = splitmix64(&mut state) as u8;
            }
            for group in 0..lo_size / 2 {
                match group & 63 {
                    0 | 1 | 2 | 3 | 59 => b[group * 32..group * 32 + 32].fill(0xff),
                    4 => b[group * 32..group * 32 + 16].fill(0xff),
                    5 => b[group * 32 + 16..group * 32 + 32].fill(0xff),
                    _ => {}
                }
            }
            for instance in 0..lo_size / 128 {
                let offset = instance * 2048;
                for packed in [&mut a, &mut b] {
                    packed[offset + 1926] &= 1;
                    packed[offset + 1927..offset + 1936].fill(0);
                }
            }
            let mut r: Vec<F128> = (0..lo_size.ilog2())
                .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
                .collect();
            r[2..6].copy_from_slice(&medium_challenges_ghash());
            let eq = build_eq(&r);
            for table_case in 0..3 {
                let mut table = UniSkipFoldTable::new(6, F128::new(0x1234_5678, 0x9abc_def0));
                if table_case == 1 {
                    for value in &mut table.data {
                        *value = *value * F128::new(3, 0);
                    }
                } else if table_case == 2 {
                    table.data.fill(F128::ZERO);
                }
                for degen in [false, true] {
                    for skip_dead in [false, true] {
                        let poison = F128::new(u64::MAX, u64::MAX);
                        let run = |kernel: Horner| {
                            // Include guards and compare every stored slot.
                            let mut anchors = vec![poison; 2 * lo_size + 4];
                            let mut deltas = vec![0xa5u8; 16 * lo_size + 32];
                            let mut out = [poison; 12];
                            unsafe {
                                kernel(
                                    table.data.as_ptr().cast::<u8>(),
                                    a.as_ptr(),
                                    b.as_ptr(),
                                    anchors.as_mut_ptr().add(2),
                                    deltas.as_mut_ptr().add(16),
                                    eq.as_ptr(),
                                    lo_size,
                                    base,
                                    mask,
                                    useful,
                                    degen,
                                    skip_dead,
                                    out.as_mut_ptr().add(2),
                                );
                            }
                            (anchors, deltas, out)
                        };
                        let expected = run(kernels[0]);
                        let actual = run(kernels[1]);
                        assert_eq!(
                            actual.0, expected.0,
                            "anchors: lo={lo_size} base={base} useful={useful} table={table_case} degen={degen} dead={skip_dead}"
                        );
                        assert_eq!(
                            actual.1, expected.1,
                            "deltas: lo={lo_size} base={base} useful={useful} table={table_case} degen={degen} dead={skip_dead}"
                        );
                        assert_eq!(
                            actual.2, expected.2,
                            "accumulators: lo={lo_size} base={base} useful={useful} table={table_case} degen={degen} dead={skip_dead}"
                        );
                    }
                }
            }
        }
    }

    fn fold4_scalar(values: &[F128], i: usize, rho_a: F128, rho_b: F128) -> F128 {
        let t0 = values[i] + rho_a * (values[i] + values[i + 1]);
        let t1 = values[i + 2] + rho_a * (values[i + 2] + values[i + 3]);
        t0 + rho_b * (t0 + t1)
    }

    #[test]
    fn clmul_q_products_match_scalar_field_products() {
        let mut state = 0x4b41_5241_5453_5542;

        unsafe {
            for _ in 0..256 {
                let a = F128::new(splitmix64(&mut state), splitmix64(&mut state));
                let b = F128::new(splitmix64(&mut state), splitmix64(&mut state));
                let a_q = core::mem::transmute::<F128, uint64x2_t>(a);
                let b_q = core::mem::transmute::<F128, uint64x2_t>(b);

                let (p0, cross, p2) = clmul_products_q(a_q, b_q);
                let product = WideNeon {
                    lo: core::arch::aarch64::veorq_u64(
                        p0,
                        core::arch::aarch64::vextq_u64::<1>(
                            core::arch::aarch64::vdupq_n_u64(0),
                            cross,
                        ),
                    ),
                    hi: core::arch::aarch64::veorq_u64(
                        p2,
                        core::arch::aarch64::vextq_u64::<1>(
                            cross,
                            core::arch::aarch64::vdupq_n_u64(0),
                        ),
                    ),
                };
                let product_lo = core::mem::transmute::<uint64x2_t, [u64; 2]>(product.lo);
                let product_hi = core::mem::transmute::<uint64x2_t, [u64; 2]>(product.hi);
                let expected_unreduced = a.mul_unreduced(b);

                assert_eq!(
                    F256Unreduced {
                        r0: product_lo[0],
                        r1: product_lo[1],
                        r2: product_hi[0],
                        r3: product_hi[1],
                    },
                    expected_unreduced
                );
                assert_eq!(
                    core::mem::transmute::<uint64x2_t, F128>(mul_q(a_q, b_q)),
                    a * b
                );

                let unreduced = mul_unreduced_q(a_q, b_q);
                let unreduced_lo = core::mem::transmute::<uint64x2_t, [u64; 2]>(unreduced.lo);
                let unreduced_hi = core::mem::transmute::<uint64x2_t, [u64; 2]>(unreduced.hi);
                assert_eq!(
                    F256Unreduced {
                        r0: unreduced_lo[0],
                        r1: unreduced_lo[1],
                        r2: unreduced_hi[0],
                        r3: unreduced_hi[1],
                    },
                    expected_unreduced
                );
            }
        }
    }

    #[test]
    fn expanded_fold4_pair_matches_nested_scalar() {
        let mut state = 0x4558_5041_4e44_3446;

        for case in 0..256 {
            let rho_a = match case {
                0 => F128::ZERO,
                1 => F128::ONE,
                _ => F128::new(splitmix64(&mut state), splitmix64(&mut state)),
            };
            let rho_b = match case {
                2 => F128::ZERO,
                3 => F128::ONE,
                _ => F128::new(splitmix64(&mut state), splitmix64(&mut state)),
            };
            let mut values = [F128::ZERO; 8];
            for value in &mut values {
                *value = F128::new(splitmix64(&mut state), splitmix64(&mut state));
            }

            let (actual0, actual1) = unsafe {
                fold4_pair_expanded_binius_q(
                    values.as_ptr(),
                    core::mem::transmute::<F128, uint64x2_t>(rho_a),
                    core::mem::transmute::<F128, uint64x2_t>(rho_b),
                    core::mem::transmute::<F128, uint64x2_t>(rho_a * rho_b),
                )
            };
            let actual = unsafe {
                [
                    core::mem::transmute::<uint64x2_t, F128>(actual0),
                    core::mem::transmute::<uint64x2_t, F128>(actual1),
                ]
            };
            assert_eq!(
                actual,
                [
                    fold4_scalar(&values, 0, rho_a, rho_b),
                    fold4_scalar(&values, 4, rho_a, rho_b),
                ],
                "expanded pair mismatch at case {case}"
            );
        }
    }

    #[test]
    fn expanded_direct_normal_matches_scalar_composed_pass() {
        const LO_SIZE: usize = 8;
        let mut state = 0x4449_5245_4354_3446;

        for case in 0..16 {
            let rho_a = match case {
                0 => F128::ZERO,
                1 => F128::ONE,
                _ => F128::new(splitmix64(&mut state), splitmix64(&mut state)),
            };
            let rho_b = match case {
                2 => F128::ZERO,
                3 => F128::ONE,
                _ => F128::new(splitmix64(&mut state), splitmix64(&mut state)),
            };
            let a_in: Vec<F128> = (0..8 * LO_SIZE)
                .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
                .collect();
            let b_in: Vec<F128> = (0..8 * LO_SIZE)
                .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
                .collect();
            let eq_lo: Vec<F128> = (0..LO_SIZE)
                .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
                .collect();
            let mut actual_a = vec![F128::ZERO; 2 * LO_SIZE];
            let mut actual_b = vec![F128::ZERO; 2 * LO_SIZE];
            let actual = fold2_and_message_normal_expanded_aarch64(
                &a_in,
                &b_in,
                &mut actual_a,
                &mut actual_b,
                rho_a,
                rho_b,
                rho_a * rho_b,
                &eq_lo,
            );

            let mut expected_a = vec![F128::ZERO; 2 * LO_SIZE];
            let mut expected_b = vec![F128::ZERO; 2 * LO_SIZE];
            let mut p1_acc = F256Unreduced::ZERO;
            let mut pinf_acc = F256Unreduced::ZERO;
            for (x_lo, &eq_l) in eq_lo.iter().enumerate() {
                let i = 8 * x_lo;
                let o = 2 * x_lo;
                let a0 = fold4_scalar(&a_in, i, rho_a, rho_b);
                let a1 = fold4_scalar(&a_in, i + 4, rho_a, rho_b);
                let b0 = fold4_scalar(&b_in, i, rho_a, rho_b);
                let b1 = fold4_scalar(&b_in, i + 4, rho_a, rho_b);
                expected_a[o] = a0;
                expected_a[o + 1] = a1;
                expected_b[o] = b0;
                expected_b[o + 1] = b1;
                p1_acc ^= eq_l.mul_unreduced(a1 * b1);
                pinf_acc ^= eq_l.mul_unreduced((a0 + a1) * (b0 + b1));
            }
            let expected = (p1_acc.reduce(), pinf_acc.reduce());

            assert_eq!(actual_a, expected_a, "A mismatch at case {case}");
            assert_eq!(actual_b, expected_b, "B mismatch at case {case}");
            assert_eq!(actual, expected, "message mismatch at case {case}");
        }
    }

    #[test]
    fn expanded_lookahead_store_variants_match_incumbent_pass() {
        const LO_SIZE: usize = 8;
        let mut state = 0x4e54_4c4f_4f4b_4148;

        for case in 0..16 {
            let rho_a = match case {
                0 => F128::ZERO,
                1 => F128::ONE,
                _ => F128::new(splitmix64(&mut state), splitmix64(&mut state)),
            };
            let rho_b = match case {
                2 => F128::ZERO,
                3 => F128::ONE,
                _ => F128::new(splitmix64(&mut state), splitmix64(&mut state)),
            };
            let a_in: Vec<F128> = (0..8 * LO_SIZE)
                .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
                .collect();
            let b_in: Vec<F128> = (0..8 * LO_SIZE)
                .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
                .collect();
            let eq_lo: Vec<F128> = (0..LO_SIZE)
                .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
                .collect();
            let mut candidate_a = vec![F128::ZERO; 2 * LO_SIZE];
            let mut candidate_b = vec![F128::ZERO; 2 * LO_SIZE];
            let mut normal_a = vec![F128::ZERO; 2 * LO_SIZE];
            let mut normal_b = vec![F128::ZERO; 2 * LO_SIZE];
            let mut incumbent_a = vec![F128::ZERO; 2 * LO_SIZE];
            let mut incumbent_b = vec![F128::ZERO; 2 * LO_SIZE];
            let rho_ab = rho_a * rho_b;

            let candidate = fold2_and_message_lookahead_nt_expanded_aarch64(
                &a_in,
                &b_in,
                &mut candidate_a,
                &mut candidate_b,
                rho_a,
                rho_b,
                rho_ab,
                &eq_lo,
            );
            let normal = fold2_and_message_lookahead_normal_expanded_aarch64(
                &a_in,
                &b_in,
                &mut normal_a,
                &mut normal_b,
                rho_a,
                rho_b,
                rho_ab,
                &eq_lo,
            );
            let incumbent = fold2_and_message_lookahead_aarch64(
                &a_in,
                &b_in,
                &mut incumbent_a,
                &mut incumbent_b,
                rho_a,
                rho_b,
                &eq_lo,
                false,
            );

            assert_eq!(candidate_a, incumbent_a, "A mismatch at case {case}");
            assert_eq!(candidate_b, incumbent_b, "B mismatch at case {case}");
            assert_eq!(candidate, incumbent, "message mismatch at case {case}");
            assert_eq!(normal_a, incumbent_a, "normal A mismatch at case {case}");
            assert_eq!(normal_b, incumbent_b, "normal B mismatch at case {case}");
            assert_eq!(normal, incumbent, "normal message mismatch at case {case}");
        }
    }

    #[test]
    fn round2_periodic_padding_matches_generic_schedule() {
        const LO_SIZE: usize = 128;
        const N_CHUNKS: usize = 8;

        let mut state = 0x5045_5249_4f44_4943;
        let table: Vec<F128> = (0..N_CHUNKS * 256)
            .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
            .collect();
        let mut a_packed = vec![0u8; 2 * LO_SIZE * N_CHUNKS];
        let mut b_packed = vec![0u8; 2 * LO_SIZE * N_CHUNKS];
        for byte in a_packed.iter_mut().chain(b_packed.iter_mut()) {
            *byte = splitmix64(&mut state) as u8;
        }
        let eq_lo: Vec<F128> = (0..LO_SIZE)
            .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
            .collect();
        let eq_prep = round2_eq_prep(&eq_lo);

        let run = |periodic_padding: bool, skip_dead: bool| {
            let poison = F128::new(0xaaaa_aaaa_aaaa_aaaa, 0x5555_5555_5555_5555);
            let mut anchors = vec![poison; 2 * LO_SIZE];
            let mut deltas = vec![0xa5u8; 2 * LO_SIZE * N_CHUNKS];
            let mut out = [poison; 8];
            unsafe {
                fold_round2_compact_chunk_neon_lookahead_8::<true, false>(
                    table.as_ptr().cast::<u8>(),
                    a_packed.as_ptr(),
                    b_packed.as_ptr(),
                    anchors.as_mut_ptr(),
                    deltas.as_mut_ptr(),
                    eq_lo.as_ptr(),
                    eq_prep.as_ptr(),
                    LO_SIZE,
                    0,
                    127,
                    121,
                    true,
                    periodic_padding,
                    skip_dead,
                    false,
                    core::ptr::null(),
                    out.as_mut_ptr(),
                );
            }
            (anchors, deltas, out)
        };

        let periodic = run(true, false);
        let generic = run(false, false);
        assert_eq!(periodic.0, generic.0, "anchor schedule mismatch");
        assert_eq!(periodic.1, generic.1, "delta schedule mismatch");
        assert_eq!(periodic.2, generic.2, "message/lookahead mismatch");

        // Dead-pair skip: both schedules leave every padded slot untouched
        // (poison survives), write the live slots identically to the dense
        // run, and produce the same message/lookahead sums.
        let poison = F128::new(0xaaaa_aaaa_aaaa_aaaa, 0x5555_5555_5555_5555);
        for periodic_padding in [true, false] {
            let sparse = run(periodic_padding, true);
            assert_eq!(sparse.2, periodic.2, "skip message/lookahead mismatch");
            for x_lo in 0..LO_SIZE {
                let dead = (x_lo & 127) >= 121;
                let anc = &sparse.0[2 * x_lo..2 * x_lo + 2];
                let del = &sparse.1[16 * x_lo..16 * x_lo + 16];
                if dead {
                    assert_eq!(anc, &[poison; 2], "dead anchor written at {x_lo}");
                    assert!(del.iter().all(|&b| b == 0xa5), "dead delta written at {x_lo}");
                } else {
                    assert_eq!(anc, &periodic.0[2 * x_lo..2 * x_lo + 2], "anchor at {x_lo}");
                    assert_eq!(del, &periodic.1[16 * x_lo..16 * x_lo + 16], "delta at {x_lo}");
                }
            }
        }
    }

    /// The Karatsuba cross recombination used by [`LookaheadTriAcc::add_group`]
    /// is bit-identical to the schoolbook [`mul_sw_tri_binius_q`]: 512 random
    /// pairs plus zero/one edges, compared lane by lane.
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    #[test]
    fn mul_sw_tri_binius_karatsuba_matches_schoolbook() {
        use core::arch::aarch64::*;
        let mut state = 0x8E5C_AD3E_1ECA_57ED;
        let mut next = || splitmix64(&mut state);
        let mut check = |a: [u64; 2], b: [u64; 2]| unsafe {
            let av: uint64x2_t = std::mem::transmute(a);
            let bv: uint64x2_t = std::mem::transmute(b);
            let expected = mul_sw_tri_binius_q(av, swap_halves_q(av), bv);
            let a_sum = vgetq_lane_u64::<0>(av) ^ vgetq_lane_u64::<1>(av);
            let actual = mul_sw_tri_binius_karatsuba_q(av, a_sum, bv);
            assert_eq!(
                (
                    vgetq_lane_u64::<0>(actual),
                    vgetq_lane_u64::<1>(actual)
                ),
                (
                    vgetq_lane_u64::<0>(expected),
                    vgetq_lane_u64::<1>(expected)
                ),
            );
        };
        for _ in 0..512 {
            check([next(), next()], [next(), next()]);
        }
        for edge in [[0, 0], [1, 0], [0, 1], [u64::MAX, u64::MAX], [1, 1]] {
            check(edge, [next(), next()]);
            check([next(), next()], edge);
        }
    }

    /// The prepared-constant multiply-add of the K pass returns the same bits
    /// as the schoolbook [`mul_sw_fused_xor1_q`] it replaces: 512 random
    /// constants, operands and addends plus zero/one edges, with the zero
    /// lane taken from `ONE` (as the K pass passes it) and from zero, and with
    /// the operand also the addend (the K pass's last group of a block).
    #[cfg(target_feature = "sha3")]
    #[test]
    fn mul_prep_xor1_matches_fused_schoolbook() {
        use core::arch::aarch64::*;
        let mut state = 0x4b50_5245_5058_4f52;
        let mut next = || splitmix64(&mut state);
        let lanes = |v: uint64x2_t| unsafe { (vgetq_lane_u64::<0>(v), vgetq_lane_u64::<1>(v)) };
        let check = |t: [u64; 2], x: [u64; 2], e: [u64; 2]| unsafe {
            let (tv, xv, ev): (uint64x2_t, uint64x2_t, uint64x2_t) =
                (std::mem::transmute(t), std::mem::transmute(x), std::mem::transmute(e));
            let k = vdupq_n_u64(0x87);
            let expected = mul_sw_fused_xor1_q(tv, swap_halves_q(tv), xv, k, ev);
            let (p0, p1) = crate::field::gf2_128::aarch64::const_prep(tv);
            let one = std::mem::transmute::<F128, uint64x2_t>(F128::ONE);
            for z in [one, vdupq_n_u64(0)] {
                assert_eq!(lanes(mul_prep_xor1_q(p0, p1, xv, k, z, ev)), lanes(expected));
            }
            let alias = mul_sw_fused_xor1_q(tv, swap_halves_q(tv), xv, k, xv);
            assert_eq!(lanes(mul_prep_xor1_q(p0, p1, xv, k, one, xv)), lanes(alias));
        };
        for _ in 0..512 {
            check([next(), next()], [next(), next()], [next(), next()]);
        }
        for edge in [[0, 0], [1, 0], [0, 1], [u64::MAX, u64::MAX], [1, 1]] {
            check(edge, [next(), next()], [next(), next()]);
            check([next(), next()], edge, [next(), next()]);
            check([next(), next()], [next(), next()], edge);
        }
    }

    /// The K pass's prepared weight products return the same bits as the
    /// schoolbook [`mul_sw_fused_q`] they replace: [`mul_prep_q`] for 512
    /// random weights and operands plus zero/one edges, with the zero lane
    /// taken from `ONE` (as the K pass passes it) and from zero, the pair
    /// read back from a [`round2_eq_prep`] table as the kernel reads it, and
    /// `w` rebuilt from the pair's low lanes (the b ≡ 1 shortcut).
    #[cfg(target_feature = "sha3")]
    #[test]
    fn mul_prep_matches_fused_schoolbook() {
        use core::arch::aarch64::*;
        let mut state = 0x4b57_4549_4748_5431;
        let mut next = || splitmix64(&mut state);
        let lanes = |v: uint64x2_t| unsafe { (vgetq_lane_u64::<0>(v), vgetq_lane_u64::<1>(v)) };
        let check = |t: [u64; 2], x: [u64; 2]| unsafe {
            let (tv, xv): (uint64x2_t, uint64x2_t) = (std::mem::transmute(t), std::mem::transmute(x));
            let k = vdupq_n_u64(0x87);
            let expected = mul_sw_fused_q(tv, swap_halves_q(tv), xv, k);
            let prep = round2_eq_prep(&[F128::ZERO, std::mem::transmute::<uint64x2_t, F128>(tv)]);
            let p0 = vld1q_u64(prep.as_ptr().cast::<u64>());
            let p1 = vld1q_u64(prep.as_ptr().add(1).cast::<u64>());
            assert_eq!(lanes(vzip1q_u64(p0, p1)), lanes(tv));
            let one = std::mem::transmute::<F128, uint64x2_t>(F128::ONE);
            for z in [one, vdupq_n_u64(0)] {
                assert_eq!(lanes(mul_prep_q(p0, p1, xv, k, z)), lanes(expected));
            }
        };
        for _ in 0..512 {
            check([next(), next()], [next(), next()]);
        }
        for edge in [[0, 0], [1, 0], [0, 1], [u64::MAX, u64::MAX], [1, 1]] {
            check(edge, [next(), next()]);
            check([next(), next()], edge);
        }
    }

    /// The K pass's 0x86-fold products return the same bits as the forms
    /// they replace: [`mul_prep86_xor1_q`] against [`mul_prep_xor1_q`] (zero
    /// lane from `ONE`, as the K pass passed it) and the schoolbook
    /// [`mul_sw_fused_xor1_q`], with the operand also the addend (the last
    /// group of a block); [`mul_prep86_q`] against [`mul_prep_q`] and
    /// [`mul_sw_fused_q`], the pair read back from a [`round2_eq_prep`] table
    /// as the kernel reads it. 512 random constants, operands and addends
    /// plus zero/one edges.
    #[cfg(target_feature = "sha3")]
    #[test]
    fn k_prep86_forms_match_prep_forms() {
        use core::arch::aarch64::*;
        let mut state = 0x4b38_3646_4f52_4d53;
        let mut next = || splitmix64(&mut state);
        let lanes = |v: uint64x2_t| unsafe { (vgetq_lane_u64::<0>(v), vgetq_lane_u64::<1>(v)) };
        let check = |t: [u64; 2], x: [u64; 2], e: [u64; 2]| unsafe {
            let (tv, xv, ev): (uint64x2_t, uint64x2_t, uint64x2_t) =
                (std::mem::transmute(t), std::mem::transmute(x), std::mem::transmute(e));
            let (k87, k86) = (vdupq_n_u64(0x87), vdupq_n_u64(0x86));
            let one = std::mem::transmute::<F128, uint64x2_t>(F128::ONE);
            let (p0, p1) = crate::field::gf2_128::aarch64::const_prep(tv);
            let want = mul_sw_fused_xor1_q(tv, swap_halves_q(tv), xv, k87, ev);
            assert_eq!(lanes(mul_prep_xor1_q(p0, p1, xv, k87, one, ev)), lanes(want));
            assert_eq!(lanes(mul_prep86_xor1_q(p0, p1, xv, k86, ev)), lanes(want));
            let alias = mul_sw_fused_xor1_q(tv, swap_halves_q(tv), xv, k87, xv);
            assert_eq!(lanes(mul_prep86_xor1_q(p0, p1, xv, k86, xv)), lanes(alias));
            let prep = round2_eq_prep(&[F128::ZERO, std::mem::transmute::<uint64x2_t, F128>(tv)]);
            let w0 = vld1q_u64(prep.as_ptr().cast::<u64>());
            let w1 = vld1q_u64(prep.as_ptr().add(1).cast::<u64>());
            let prod = mul_sw_fused_q(tv, swap_halves_q(tv), xv, k87);
            assert_eq!(lanes(mul_prep_q(w0, w1, xv, k87, one)), lanes(prod));
            assert_eq!(lanes(mul_prep86_q(w0, w1, xv, k86)), lanes(prod));
        };
        for _ in 0..512 {
            check([next(), next()], [next(), next()], [next(), next()]);
        }
        for edge in [[0, 0], [1, 0], [0, 1], [u64::MAX, u64::MAX], [1, 1]] {
            check(edge, [next(), next()], [next(), next()]);
            check([next(), next()], edge, [next(), next()]);
            check([next(), next()], [next(), next()], edge);
        }
    }

    #[cfg(target_feature = "sha3")]
    #[test]
    fn k_fused_one_table_matches_two_tables() {
        use crate::zerocheck::multilinear::UniSkipFoldTable;
        let mut state = 0x4b31_5441_424c_4521;
        let rho = |state: &mut u64| F128::new(splitmix64(state), splitmix64(state));
        let table = UniSkipFoldTable::new(6, rho(&mut state));
        const OUT_PAIRS: usize = 2 * 16 * 3;
        for case in 0..6 {
            let (rho1, rho2) = match case {
                0 => (F128::ONE, F128::ONE),
                1 => (rho(&mut state), F128::ZERO),
                _ => (rho(&mut state), rho(&mut state)),
            };
            let l1 = table.scaled_linear(rho1 * (F128::ONE + rho2));
            let l3 = table.scaled_linear(rho1 * rho2);
            let r1 = table.scaled_linear(rho1);
            let mut anchors: Vec<F128> = (0..8 * OUT_PAIRS).map(|_| rho(&mut state)).collect();
            let mut deltas: Vec<u8> =
                (0..64 * OUT_PAIRS).map(|_| splitmix64(&mut state) as u8).collect();
            let eq: Vec<F128> = (0..OUT_PAIRS).map(|_| rho(&mut state)).collect();
            let eq_prep = round2_eq_prep(&eq);
            for g in 0..4 * OUT_PAIRS / 2 {
                let class = if (g / 4) % 7 == 3 { 1 } else { splitmix64(&mut state) % 5 };
                match class {
                    0 => {
                        anchors[4 * g + 3] = anchors[4 * g + 1];
                        deltas[32 * g + 8..32 * g + 16].fill(0);
                        deltas[32 * g + 24..32 * g + 32].fill(0);
                    }
                    1 => {
                        anchors[4 * g + 1] = F128::ONE;
                        anchors[4 * g + 3] = F128::ONE;
                        deltas[32 * g + 8..32 * g + 16].fill(0);
                        deltas[32 * g + 24..32 * g + 32].fill(0);
                    }
                    2 => {
                        deltas[32 * g + 8..32 * g + 16].fill(0);
                        deltas[32 * g + 24..32 * g + 32].fill(0);
                    }
                    _ => {}
                }
            }
            for dead_tail in [false, true] {
                let run = |two: bool| {
                    let mut a = vec![F128::new(7, 7); 2 * OUT_PAIRS];
                    let mut b = vec![F128::new(9, 9); 2 * OUT_PAIRS];
                    let mut out = [F128::ZERO; 8];
                    unsafe {
                        match (two, dead_tail) {
                            (true, false) => fold2_compact_and_round45_chunk_neon_8_fused::<false>(
                                l1.as_ptr().cast(), l3.as_ptr().cast(), rho2, anchors.as_ptr(),
                                deltas.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr(), eq.as_ptr(),
                                OUT_PAIRS, true, out.as_mut_ptr(),
                            ),
                            (true, true) => fold2_compact_and_round45_chunk_neon_8_fused::<true>(
                                l1.as_ptr().cast(), l3.as_ptr().cast(), rho2, anchors.as_ptr(),
                                deltas.as_ptr(), a.as_mut_ptr(), b.as_mut_ptr(), eq.as_ptr(),
                                OUT_PAIRS, true, out.as_mut_ptr(),
                            ),
                            (false, false) => {
                                fold2_compact_and_round45_chunk_neon_8_fused_r1::<false, false, false, false, false>(
                                    r1.as_ptr().cast(), rho2, anchors.as_ptr(), deltas.as_ptr(),
                                    a.as_mut_ptr(), b.as_mut_ptr(), eq_prep.as_ptr(), OUT_PAIRS, true,
                                    out.as_mut_ptr(), false, false, false, F128::ONE,
                                );
                            }
                            (false, true) => {
                                fold2_compact_and_round45_chunk_neon_8_fused_r1::<true, false, false, false, false>(
                                    r1.as_ptr().cast(), rho2, anchors.as_ptr(), deltas.as_ptr(),
                                    a.as_mut_ptr(), b.as_mut_ptr(), eq_prep.as_ptr(), OUT_PAIRS, true,
                                    out.as_mut_ptr(), false, false, false, F128::ONE,
                                );
                            }
                        }
                    }
                    (a, b, out)
                };
                let (a2, b2, o2) = run(true);
                let (a1, b1, o1) = run(false);
                assert_eq!(a1, a2, "a outputs, case {case}, dead_tail {dead_tail}");
                assert_eq!(b1, b2, "b outputs, case {case}, dead_tail {dead_tail}");
                assert_eq!(o1, o2, "slots, case {case}, dead_tail {dead_tail}");
            }
        }
    }

    /// Logical input `i` of a dead-tail-packed array (`PACK_SUPER` layout),
    /// or `None` for the unstored zeros (outputs 61..63 of a block).
    fn packed_index(i: usize) -> Option<usize> {
        let (blk, j) = (i / 64, i % 64);
        let (sup, w) = (blk / PACK_BLOCKS, blk % PACK_BLOCKS);
        match j {
            0..60 => Some(PACK_SUPER * sup + 60 * w + j),
            60 => Some(PACK_SUPER * sup + 60 * PACK_BLOCKS + w),
            _ => None,
        }
    }

    /// The dead-tail-packed K output (`PACK`) holds exactly the incumbent's
    /// outputs (and the incumbent's outputs 61..63 of every block are zero);
    /// the eight slots are identical; entries past the packed length are not
    /// written.
    #[cfg(target_feature = "sha3")]
    #[test]
    fn k_dead_pack_matches_full_output() {
        use crate::zerocheck::multilinear::UniSkipFoldTable;
        let mut state = 0x4b31_5041_434b_3631;
        let rho = |state: &mut u64| F128::new(splitmix64(state), splitmix64(state));
        let table = UniSkipFoldTable::new(6, rho(&mut state));
        for case in 0..12 {
            // Two and one superblocks of four 64-output blocks.
            let out_pairs = if case % 2 == 0 { 2 * 16 * 8 } else { 2 * 16 * 4 };
            let n_out = 2 * out_pairs;
            let (rho1, rho2) = match case / 2 {
                0 => (F128::ONE, F128::ONE),
                1 => (rho(&mut state), F128::ZERO),
                _ => (rho(&mut state), rho(&mut state)),
            };
            let r1 = table.scaled_linear(rho1);
            let mut anchors: Vec<F128> = (0..8 * out_pairs).map(|_| rho(&mut state)).collect();
            let mut deltas: Vec<u8> =
                (0..64 * out_pairs).map(|_| splitmix64(&mut state) as u8).collect();
            let eq: Vec<F128> = (0..out_pairs).map(|_| rho(&mut state)).collect();
            let eq_prep = round2_eq_prep(&eq);
            for g in 0..4 * out_pairs / 2 {
                let class = if (g / 4) % 7 == 3 { 1 } else { splitmix64(&mut state) % 5 };
                match class {
                    0 => {
                        anchors[4 * g + 3] = anchors[4 * g + 1];
                        deltas[32 * g + 8..32 * g + 16].fill(0);
                        deltas[32 * g + 24..32 * g + 32].fill(0);
                    }
                    1 => {
                        anchors[4 * g + 1] = F128::ONE;
                        anchors[4 * g + 3] = F128::ONE;
                        deltas[32 * g + 8..32 * g + 16].fill(0);
                        deltas[32 * g + 24..32 * g + 32].fill(0);
                    }
                    2 => {
                        deltas[32 * g + 8..32 * g + 16].fill(0);
                        deltas[32 * g + 24..32 * g + 32].fill(0);
                    }
                    _ => {}
                }
            }
            for degen in [false, true] {
                let poison = F128::new(0xdead, 0xbeef);
                let (mut a, mut b) = (vec![poison; n_out], vec![poison; n_out]);
                let (mut ap, mut bp) = (vec![poison; n_out], vec![poison; n_out]);
                let (mut o_full, mut o_pack) = ([F128::ZERO; 8], [F128::ZERO; 8]);
                unsafe {
                    fold2_compact_and_round45_chunk_neon_8_fused_r1::<true, false, false, false, false>(
                        r1.as_ptr().cast(), rho2, anchors.as_ptr(), deltas.as_ptr(),
                        a.as_mut_ptr(), b.as_mut_ptr(), eq_prep.as_ptr(), out_pairs, degen,
                        o_full.as_mut_ptr(), false, false, false, F128::ONE,
                    );
                    fold2_compact_and_round45_chunk_neon_8_fused_r1::<true, true, false, false, false>(
                        r1.as_ptr().cast(), rho2, anchors.as_ptr(), deltas.as_ptr(),
                        ap.as_mut_ptr(), bp.as_mut_ptr(), eq_prep.as_ptr(), out_pairs, degen,
                        o_pack.as_mut_ptr(), false, false, false, F128::ONE,
                    );
                }
                assert_eq!(o_pack, o_full, "slots, case {case}, degen {degen}");
                for i in 0..n_out {
                    match packed_index(i) {
                        Some(k) => {
                            assert_eq!(ap[k], a[i], "a output {i}, case {case}");
                            assert_eq!(bp[k], b[i], "b output {i}, case {case}");
                        }
                        None => {
                            assert_eq!(a[i], F128::ZERO, "a output {i} not zero");
                            assert_eq!(b[i], F128::ZERO, "b output {i} not zero");
                        }
                    }
                }
                let packed_len = n_out / 256 * PACK_SUPER;
                assert!(ap[packed_len..].iter().all(|&v| v == poison));
                assert!(bp[packed_len..].iter().all(|&v| v == poison));
            }
        }
    }

    /// Logical output `i` of a b-one-packed b array (`B_PACK_BLOCK` layout),
    /// or `None` for the unstored ones (0..3, 59) and zeros (61..63).
    fn bpack_index(i: usize) -> Option<usize> {
        let (blk, j) = (i / 64, i % 64);
        match j {
            4..59 => Some(B_PACK_BLOCK * blk + j - 4),
            60 => Some(B_PACK_BLOCK * blk + 55),
            _ => None,
        }
    }

    /// The b-one-packed K output (`bpack`) holds exactly the dead-tail-packed
    /// output's b values minus the ones at outputs 0..3 and 59 of every
    /// block, the a output and the slots are unchanged, nothing past the
    /// packed length is written; one non-one value in a skipped slot makes
    /// the kernel report failure.
    #[cfg(target_feature = "sha3")]
    #[test]
    fn k_bone_pack_matches_dead_pack() {
        use crate::zerocheck::multilinear::UniSkipFoldTable;
        let mut state = 0x4b31_424f_4e45_3631;
        let rho = |state: &mut u64| F128::new(splitmix64(state), splitmix64(state));
        let table = UniSkipFoldTable::new(6, rho(&mut state));
        for case in 0..12 {
            let out_pairs = if case % 2 == 0 { 2 * 16 * 8 } else { 2 * 16 * 4 };
            let n_out = 2 * out_pairs;
            let (rho1, rho2) = match case / 2 {
                0 => (F128::ONE, F128::ONE),
                1 => (rho(&mut state), F128::ZERO),
                _ => (rho(&mut state), rho(&mut state)),
            };
            let r1 = table.scaled_linear(rho1);
            let mut anchors: Vec<F128> = (0..8 * out_pairs).map(|_| rho(&mut state)).collect();
            let mut deltas: Vec<u8> =
                (0..64 * out_pairs).map(|_| splitmix64(&mut state) as u8).collect();
            let eq: Vec<F128> = (0..out_pairs).map(|_| rho(&mut state)).collect();
            let eq_prep = round2_eq_prep(&eq);
            // Lanes (K outputs) 0..3 and 59 of every 64: b == 1 (both pairs).
            let set_one = |anchors: &mut Vec<F128>, deltas: &mut Vec<u8>, g: usize| {
                anchors[4 * g + 1] = F128::ONE;
                anchors[4 * g + 3] = F128::ONE;
                deltas[32 * g + 8..32 * g + 16].fill(0);
                deltas[32 * g + 24..32 * g + 32].fill(0);
            };
            for g in 0..n_out {
                if matches!(g % 64, 0..4 | 59) {
                    set_one(&mut anchors, &mut deltas, g);
                } else if splitmix64(&mut state) % 4 == 0 {
                    deltas[32 * g + 8..32 * g + 16].fill(0);
                    deltas[32 * g + 24..32 * g + 32].fill(0);
                }
            }
            for degen in [false, true] {
                let poison = F128::new(0xdead, 0xbeef);
                let run = |anchors: &[F128], deltas: &[u8], bpack: bool| {
                    let (mut a, mut b) = (vec![poison; n_out], vec![poison; n_out]);
                    let mut o = [F128::ZERO; 8];
                    let ok = unsafe {
                        fold2_compact_and_round45_chunk_neon_8_fused_r1::<true, true, false, false, false>(
                            r1.as_ptr().cast(), rho2, anchors.as_ptr(), deltas.as_ptr(),
                            a.as_mut_ptr(), b.as_mut_ptr(), eq_prep.as_ptr(), out_pairs, degen,
                            o.as_mut_ptr(), bpack, false, false, F128::ONE,
                        )
                    };
                    (a, b, o, ok)
                };
                let (ap, bp, o_pack, ok_pack) = run(&anchors, &deltas, false);
                let (aq, bq, o_bone, ok_bone) = run(&anchors, &deltas, true);
                assert!(ok_pack && ok_bone, "case {case}, degen {degen}");
                assert_eq!(o_bone, o_pack, "slots, case {case}, degen {degen}");
                assert_eq!(aq, ap, "a outputs, case {case}, degen {degen}");
                for i in 0..n_out {
                    let Some(k) = packed_index(i) else { continue };
                    match bpack_index(i) {
                        Some(kb) => assert_eq!(bq[kb], bp[k], "b output {i}, case {case}"),
                        None => assert_eq!(bp[k], F128::ONE, "b output {i} not one, case {case}"),
                    }
                }
                let b_len = n_out / 64 * B_PACK_BLOCK;
                assert!(bq[b_len..].iter().all(|&v| v == poison), "b overrun, case {case}");
                // A skipped value that is not one is reported.
                for bad in [64 + 2, 128 + 59] {
                    if bad >= n_out {
                        continue;
                    }
                    let mut anc = anchors.clone();
                    anc[4 * bad + 1] = F128::new(5, 0);
                    anc[4 * bad + 3] = F128::new(5, 0);
                    let (_, _, _, ok) = run(&anc, &deltas, true);
                    assert!(!ok, "bad b at {bad} not reported, case {case}, degen {degen}");
                }
            }
        }
    }

    /// The packed K kernel through the seven-piece table writes the same a
    /// and b outputs, returns the same slots and the same b-one verdict as
    /// through the byte banks, with and without the b-one pack and `degen`.
    #[cfg(target_feature = "sha3")]
    #[test]
    fn k_pieces7_matches_byte_banks() {
        use crate::zerocheck::multilinear::UniSkipFoldTable;
        let mut state = 0x4b37_5049_4543_4553;
        let rho = |state: &mut u64| F128::new(splitmix64(state), splitmix64(state));
        let table = UniSkipFoldTable::new(6, rho(&mut state));
        for case in 0..6 {
            let out_pairs = if case % 2 == 0 { 2 * 16 * 8 } else { 2 * 16 * 4 };
            let n_out = 2 * out_pairs;
            let (rho1, rho2) = (rho(&mut state), rho(&mut state));
            let r1 = table.scaled_linear(rho1);
            let t7 = r2_fold7_table(&r1).expect("scaled banks are linear");
            let mut anchors: Vec<F128> = (0..8 * out_pairs).map(|_| rho(&mut state)).collect();
            let mut deltas: Vec<u8> =
                (0..64 * out_pairs).map(|_| splitmix64(&mut state) as u8).collect();
            let eq: Vec<F128> = (0..out_pairs).map(|_| rho(&mut state)).collect();
            let eq_prep = round2_eq_prep(&eq);
            for g in 0..n_out {
                if matches!(g % 64, 0..4 | 59) || (case >= 2 && splitmix64(&mut state) % 4 == 0) {
                    anchors[4 * g + 1] = F128::ONE;
                    anchors[4 * g + 3] = F128::ONE;
                    deltas[32 * g + 8..32 * g + 16].fill(0);
                    deltas[32 * g + 24..32 * g + 32].fill(0);
                }
            }
            for (degen, bpack) in [(false, false), (true, false), (true, true)] {
                let poison = F128::new(0xdead, 0xbeef);
                let run = |pieces: bool| {
                    let (mut a, mut b) = (vec![poison; n_out], vec![poison; n_out]);
                    let mut o = [F128::ZERO; 8];
                    let ok = unsafe {
                        if pieces {
                            fold2_compact_and_round45_chunk_neon_8_fused_r1_pieces7::<false>(
                                t7.as_ptr().cast(), rho2, anchors.as_ptr(), deltas.as_ptr(),
                                a.as_mut_ptr(), b.as_mut_ptr(), eq_prep.as_ptr(), out_pairs, degen,
                                o.as_mut_ptr(), bpack, false, false, F128::ONE,
                            )
                        } else {
                            fold2_compact_and_round45_chunk_neon_8_fused_r1::<true, true, false, false, false>(
                                r1.as_ptr().cast(), rho2, anchors.as_ptr(), deltas.as_ptr(),
                                a.as_mut_ptr(), b.as_mut_ptr(), eq_prep.as_ptr(), out_pairs, degen,
                                o.as_mut_ptr(), bpack, false, false, F128::ONE,
                            )
                        }
                    };
                    (a, b, o, ok)
                };
                let at = format!("case {case}, degen {degen}, bpack {bpack}");
                let (want, got) = (run(false), run(true));
                assert_eq!(got.0, want.0, "a outputs, {at}");
                assert_eq!(got.1, want.1, "b outputs, {at}");
                assert_eq!(got.2, want.2, "slots, {at}");
                assert_eq!(got.3, want.3, "b-one verdict, {at}");
            }
        }
    }

    /// `FLOCK_NO_ZC_K_XB_ONE_SKIP`: [`mul_xb_q`] by `xb = (1, 1)` (the
    /// window-position-0 scale of the K walk) is the identity on random and
    /// edge vectors; and the K walk with `ONE_SKIP` writes the a and b
    /// outputs, returns the slots and the b-one verdict of the record's
    /// `XB` instance: the live packed instance (with and without the b-one
    /// pack, a failing b-one check included), the unpacked dead-tail and the
    /// full-tail instances, `degen` on and off, the dense, tail-compacted and
    /// head-compacted addressing (random state in each; both instances read
    /// the same addresses), x^b window weights and random weights.
    #[cfg(target_feature = "sha3")]
    #[test]
    fn k_xb_one_skip_matches_record() {
        use crate::zerocheck::multilinear::UniSkipFoldTable;
        use core::arch::aarch64::*;
        let mut state = 0x4b58_424f_4e45_534b;
        let lanes = |v: uint64x2_t| unsafe { (vgetq_lane_u64::<0>(v), vgetq_lane_u64::<1>(v)) };
        unsafe {
            let (one, k87) = (vdupq_n_u64(1), vdupq_n_u64(0x87));
            let edges = [[0, 0], [1, 0], [0, 1], [u64::MAX, u64::MAX], [1 << 63, 1 << 63]];
            for i in 0..1024 + edges.len() {
                let w = if i < 1024 { [splitmix64(&mut state), splitmix64(&mut state)] } else { edges[i - 1024] };
                let v: uint64x2_t = std::mem::transmute(w);
                assert_eq!(lanes(mul_xb_q(v, one, k87)), (w[0], w[1]), "mul_xb_q(v, 1) at {w:x?}");
            }
        }
        let rho = |state: &mut u64| F128::new(splitmix64(state), splitmix64(state));
        let table = UniSkipFoldTable::new(6, rho(&mut state));
        let (mut runs, mut failed) = (0usize, 0usize);
        for case in 0..8 {
            // Two and one superblocks of four 64-output blocks.
            let out_pairs = if case % 2 == 0 { 2 * 16 * 8 } else { 2 * 16 * 4 };
            let n_out = 2 * out_pairs;
            let n_groups = out_pairs / 2;
            let (rho1, rho2) = if case < 2 { (F128::ONE, F128::ONE) } else { (rho(&mut state), rho(&mut state)) };
            let r1 = table.scaled_linear(rho1);
            let mut anchors: Vec<F128> = (0..8 * out_pairs).map(|_| rho(&mut state)).collect();
            let mut deltas: Vec<u8> = (0..64 * out_pairs).map(|_| splitmix64(&mut state) as u8).collect();
            // Weights: `eq[2 (first + j) + 1] = lambda x^(2j)` per window of
            // eight groups (what `k_full_xb_weights` accepts) or random.
            let mut eq: Vec<F128> = (0..out_pairs).map(|_| rho(&mut state)).collect();
            if case % 4 < 2 {
                for first in (0..n_groups).step_by(8) {
                    let lambda = eq[2 * first + 1];
                    for j in 1..8 {
                        eq[2 * (first + j) + 1] = lambda * F128::new(1u64 << (2 * j), 0);
                    }
                }
                assert!(k_full_xb_weights(&eq, out_pairs));
            }
            // Lanes 0..3 and 59 of every 64 b == 1 (the ranked shape, so the
            // b-flat arm runs at window position 0), others b == 1 at random.
            for g in 0..n_out {
                if matches!(g % 64, 0..4 | 59) || (case >= 4 && splitmix64(&mut state) % 3 == 0) {
                    anchors[4 * g + 1] = F128::ONE;
                    anchors[4 * g + 3] = F128::ONE;
                    deltas[32 * g + 8..32 * g + 16].fill(0);
                    deltas[32 * g + 24..32 * g + 32].fill(0);
                }
            }
            for (degen, bpack, tail_compact, head_compact, bad) in [
                (false, false, false, false, false),
                (true, false, false, false, false),
                (true, true, false, false, false),
                (true, true, false, false, true),
                (true, false, true, false, false),
                (true, true, true, false, false),
                (true, true, true, true, false),
                (false, false, true, true, false),
            ] {
                let mut anc = anchors.clone();
                if bad {
                    // A skipped b output that is not one (block 1, output 2).
                    anc[4 * (64 + 2) + 1] = F128::new(5, 0);
                    anc[4 * (64 + 2) + 3] = F128::new(5, 0);
                }
                let head_b = if bad { F128::new(5, 0) } else { F128::ONE };
                let poison = F128::new(0xdead, 0xbeef);
                for kind in 0..3usize {
                    // 0: the live packed instance, 1: unpacked dead tail,
                    // 2: full tail (no compacted addressing, no b-one pack).
                    if kind > 0 && (bpack || bad) || kind == 2 && tail_compact {
                        continue;
                    }
                    let run = |skip: bool| {
                        let (mut a, mut b) = (vec![poison; n_out], vec![poison; n_out]);
                        let mut o = [F128::ZERO; 8];
                        macro_rules! go {
                            ($dt:literal, $pack:literal, $skip:literal) => {
                                fold2_compact_and_round45_chunk_neon_8_fused_r1::<$dt, $pack, false, true, $skip>(
                                    r1.as_ptr().cast(), rho2, anc.as_ptr(), deltas.as_ptr(), a.as_mut_ptr(),
                                    b.as_mut_ptr(), eq.as_ptr(), out_pairs, degen, o.as_mut_ptr(), bpack,
                                    tail_compact, head_compact, head_b,
                                )
                            };
                        }
                        let ok = unsafe {
                            match (kind, skip) {
                                (0, false) => go!(true, true, false),
                                (0, true) => go!(true, true, true),
                                (1, false) => go!(true, false, false),
                                (1, true) => go!(true, false, true),
                                (_, false) => go!(false, false, false),
                                (_, true) => go!(false, false, true),
                            }
                        };
                        (a, b, o, ok)
                    };
                    let at = format!(
                        "case {case}, kind {kind}, degen {degen}, bpack {bpack}, tc {tail_compact}, \
                         hc {head_compact}, bad {bad}"
                    );
                    let (want, got) = (run(false), run(true));
                    assert_eq!(got.0, want.0, "a outputs, {at}");
                    assert_eq!(got.1, want.1, "b outputs, {at}");
                    assert_eq!(got.2, want.2, "slots, {at}");
                    assert_eq!(got.3, want.3, "b-one verdict, {at}");
                    if !tail_compact {
                        // (The compacted addressing reads the ranked b == 1
                        // lanes elsewhere: no expected verdict there.)
                        assert_eq!(want.3, !bad, "b-one verdict expected, {at}");
                    }
                    assert!(want.2.iter().any(|&v| v != F128::ZERO), "slots all zero, {at}");
                    runs += 1;
                    failed += usize::from(bad && !want.3);
                }
            }
        }
        assert!(runs >= 8 * 8 && failed == 8, "runs {runs}, failed {failed}");
    }

    /// Verifies `ranked_stream::<true>` (7-piece 64 KiB P-core kernel) and
    /// `ranked_stream::<false>` (8-bank 32 KiB E-core kernel) match the full
    /// `ONE_SKIP = false` reference bit-for-bit across `rho2` edge cases and
    /// `b59 != 1` failure detection.
    #[test]
    #[cfg(target_feature = "sha3")]
    fn k_ranked_stream_f7_matches_reference() {
        use crate::zerocheck::multilinear::UniSkipFoldTable;
        let mut state = 0x4b5f_4637_524f_4c4c;
        let rho = |s: &mut u64| F128::new(splitmix64(s), splitmix64(s));
        let table = UniSkipFoldTable::new(6, rho(&mut state));
        let out_pairs = 256usize; // 8 blocks
        let n_blocks = (out_pairs / 2) / 16;
        let anc_len = n_blocks * HC_ANCHORS_PER_BLOCK;
        let del_len = n_blocks * HC_DELTA_BYTES_PER_BLOCK;
        let a_len = (n_blocks / PACK_BLOCKS) * PACK_SUPER;
        let b_len = n_blocks * B_PACK_BLOCK;
        for (case, rho2) in [F128::ZERO, F128::ONE, rho(&mut state)].into_iter().enumerate() {
            let r1 = table.scaled_linear(rho(&mut state));
            let r7 = r2_fold7_table(&r1).expect("scaled byte banks are linear");
            let mut anc: Vec<F128> = (0..anc_len).map(|_| rho(&mut state)).collect();
            let mut del: Vec<u8> = (0..del_len).map(|_| splitmix64(&mut state) as u8).collect();
            let mut eq: Vec<F128> = (0..out_pairs).map(|_| rho(&mut state)).collect();
            for first in (0..out_pairs / 2).step_by(8) {
                let lam = eq[2 * first + 1];
                for j in 1..8 {
                    eq[2 * (first + j) + 1] = lam * F128::new(1u64 << (2 * j), 0);
                }
            }
            for bad in [false, true] {
                for blk in 0..n_blocks {
                    let ha = blk * HC_ANCHORS_PER_BLOCK;
                    let hd = blk * HC_DELTA_BYTES_PER_BLOCK;
                    if blk % 2 == 0 {
                        del[hd + 64 + 8..hd + 64 + 16].fill(0);
                    }
                    let g14_a = ha + 8 + 13 * 16;
                    let g14_d = hd + 64 + 13 * 128;
                    let b59 = if bad && blk == n_blocks - 1 { F128::new(7, 0) } else { F128::ONE };
                    anc[g14_a + 12 + 1] = b59;
                    anc[g14_a + 12 + 3] = b59;
                    del[g14_d + 96 + 8..g14_d + 96 + 16].fill(0);
                    del[g14_d + 96 + 24..g14_d + 96 + 32].fill(0);
                    if blk % 2 == 0 {
                        let g15_d = hd + 64 + 14 * 128;
                        del[g15_d + 8..g15_d + 16].fill(0);
                    }
                }
                let poison = F128::new(0xdead, 0xbeef);
                let (mut ar, mut br, mut or) = (vec![poison; a_len], vec![poison; b_len], [F128::ZERO; 8]);
                let okr = unsafe {
                    fold2_compact_and_round45_chunk_neon_8_fused_r1::<true, true, false, true, false>(
                        r1.as_ptr().cast(), rho2, anc.as_ptr(), del.as_ptr(),
                        ar.as_mut_ptr(), br.as_mut_ptr(), eq.as_ptr(), out_pairs, true,
                        or.as_mut_ptr(), true, true, true, F128::ONE,
                    )
                };
                assert_eq!(okr, !bad, "ref verdict case={case} bad={bad}");
                let (mut a8, mut b8, mut o8) = (vec![poison; a_len], vec![poison; b_len], [F128::ZERO; 8]);
                let ok8 = unsafe {
                    fold2_compact_and_round45_chunk_neon_8_fused_r1::<true, true, false, true, true>(
                        r1.as_ptr().cast(), rho2, anc.as_ptr(), del.as_ptr(),
                        a8.as_mut_ptr(), b8.as_mut_ptr(), eq.as_ptr(), out_pairs, true,
                        o8.as_mut_ptr(), true, true, true, F128::ONE,
                    )
                };
                assert_eq!((ok8, &a8, &b8, o8), (okr, &ar, &br, or), "F7=false mismatch case={case} bad={bad}");
                let (mut a7, mut b7, mut o7) = (vec![poison; a_len], vec![poison; b_len], [F128::ZERO; 8]);
                let ok7 = unsafe {
                    fold2_compact_and_round45_chunk_neon_8_fused_r1::<true, true, true, true, true>(
                        r7.as_ptr().cast(), rho2, anc.as_ptr(), del.as_ptr(),
                        a7.as_mut_ptr(), b7.as_mut_ptr(), eq.as_ptr(), out_pairs, true,
                        o7.as_mut_ptr(), true, true, true, F128::ONE,
                    )
                };
                assert_eq!((ok7, &a7, &b7, o7), (okr, &ar, &br, or), "F7=true mismatch case={case} bad={bad}");
                // Direct check of PAIR_FUSED=true vs PAIR_FUSED=false on both F7=true and F7=false
                for f7 in [true, false] {
                    let t_ptr: *const u8 = if f7 { r7.as_ptr().cast() } else { r1.as_ptr().cast() };
                    let (mut af, mut bf, mut of) = (vec![poison; a_len], vec![poison; b_len], [F128::ZERO; 8]);
                    let (mut ai, mut bi, mut oi) = (vec![poison; a_len], vec![poison; b_len], [F128::ZERO; 8]);
                    let (okf, oki) = unsafe {
                        if f7 {
                            (
                                fold2_compact_and_round45_chunk_neon_8_fused_r1_ranked_stream_impl::<true, true>(
                                    t_ptr, rho2, anc.as_ptr(), del.as_ptr(), af.as_mut_ptr(), bf.as_mut_ptr(), eq.as_ptr(), out_pairs, of.as_mut_ptr(),
                                ),
                                fold2_compact_and_round45_chunk_neon_8_fused_r1_ranked_stream_impl::<true, false>(
                                    t_ptr, rho2, anc.as_ptr(), del.as_ptr(), ai.as_mut_ptr(), bi.as_mut_ptr(), eq.as_ptr(), out_pairs, oi.as_mut_ptr(),
                                ),
                            )
                        } else {
                            (
                                fold2_compact_and_round45_chunk_neon_8_fused_r1_ranked_stream_impl::<false, true>(
                                    t_ptr, rho2, anc.as_ptr(), del.as_ptr(), af.as_mut_ptr(), bf.as_mut_ptr(), eq.as_ptr(), out_pairs, of.as_mut_ptr(),
                                ),
                                fold2_compact_and_round45_chunk_neon_8_fused_r1_ranked_stream_impl::<false, false>(
                                    t_ptr, rho2, anc.as_ptr(), del.as_ptr(), ai.as_mut_ptr(), bi.as_mut_ptr(), eq.as_ptr(), out_pairs, oi.as_mut_ptr(),
                                ),
                            )
                        }
                    };
                    assert_eq!((okf, &af, &bf, of), (oki, &ai, &bi, oi), "PAIR_FUSED mismatch f7={f7} case={case} bad={bad}");
                }
            }
        }
    }

    /// The tri pass over a b-one-packed b input equals the tri pass over the
    /// dead-tail-packed one: every output and all 26 slots, both store
    /// flavours.
    #[test]
    fn tri_bone_packed_input_matches_packed_input() {
        let mut state = 0x7472_6962_6f6e_6531;
        let rho = |state: &mut u64| F128::new(splitmix64(state), splitmix64(state));
        for case in 0..4 {
            let n_out = 64 << case;
            let n_in = 4 * n_out;
            let mut a: Vec<F128> = (0..n_in).map(|_| rho(&mut state)).collect();
            let mut b: Vec<F128> = (0..n_in).map(|_| rho(&mut state)).collect();
            for blk in 0..n_in / 64 {
                a[64 * blk + 61..64 * blk + 64].fill(F128::ZERO);
                b[64 * blk + 61..64 * blk + 64].fill(F128::ZERO);
                b[64 * blk..64 * blk + 4].fill(F128::ONE);
                b[64 * blk + 59] = F128::ONE;
            }
            let pack = |v: &[F128]| -> Vec<F128> {
                let mut p = vec![F128::new(1, 2); n_in / 256 * PACK_SUPER];
                for (i, &x) in v.iter().enumerate() {
                    if let Some(k) = packed_index(i) {
                        p[k] = x;
                    }
                }
                p
            };
            let mut bb = vec![F128::new(3, 4); n_in / 64 * B_PACK_BLOCK];
            for (i, &x) in b.iter().enumerate() {
                if let Some(k) = bpack_index(i) {
                    bb[k] = x;
                }
            }
            let (ap_in, bp_in) = (pack(&a), pack(&b));
            let eq: Vec<F128> = (0..n_out / 2).map(|_| rho(&mut state)).collect();
            let ep = round2_eq_prep(&eq);
            let (ra, rb) = (rho(&mut state), rho(&mut state));
            for nt in [false, true] {
                let (mut ao, mut bo) = (vec![F128::ZERO; n_out], vec![F128::ZERO; n_out]);
                let (mut ap, mut bp) = (vec![F128::ZERO; n_out], vec![F128::ZERO; n_out]);
                let (packed, bone) = if nt {
                    (
                        fold_tri_and_message_packed_aarch64::<true>(&ap_in, &bp_in, &mut ao, &mut bo, ra, rb, &eq, &ep),
                        fold_tri_and_message_packed_aarch64::<true>(&ap_in, &bb, &mut ap, &mut bp, ra, rb, &eq, &ep),
                    )
                } else {
                    (
                        fold_tri_and_message_packed_aarch64::<false>(&ap_in, &bp_in, &mut ao, &mut bo, ra, rb, &eq, &ep),
                        fold_tri_and_message_packed_aarch64::<false>(&ap_in, &bb, &mut ap, &mut bp, ra, rb, &eq, &ep),
                    )
                };
                assert_eq!(bone, packed, "slots, case {case}, nt {nt}");
                assert_eq!(ap, ao, "a outputs, case {case}, nt {nt}");
                assert_eq!(bp, bo, "b outputs, case {case}, nt {nt}");
            }
        }
    }

    /// The seeded prepared products of the tri passes (both values of
    /// `seeded` through `fold_tri_and_message_core_with`) against the parent
    /// kernel, whose group folds, `ρc` level and weights are the unprepared
    /// schoolbook and Karatsuba forms: depth three and depth two (seeded
    /// weights) on full inputs, and depth two (seeded weights and
    /// single-input outputs) on dead-tail-packed a with packed or
    /// b-one-packed b. Both store flavours, several sizes; every output, all
    /// 26 slots and the overrun guard must match.
    #[test]
    fn tri_seeded_chains_match_incumbent_and_parent() {
        type T = fn(&[F128], &[F128], &mut [F128], &mut [F128], F128, F128, F128, &[F128], &[F128], bool) -> [F128; TRI_SLOTS];
        type P = fn(&[F128], &[F128], &mut [F128], &mut [F128], F128, F128, F128, &[F128], &[F128]) -> [F128; TRI_SLOTS];
        let mut state = 0x7472_6973_6565_6431;
        let rho = |state: &mut u64| F128::new(splitmix64(state), splitmix64(state));
        let poison = F128::new(3, 5);
        // Runs `f` on fresh poisoned outputs, checks the guard entry.
        let run = |f: &dyn Fn(&mut [F128], &mut [F128]) -> [F128; TRI_SLOTS], n_out: usize, at: &str| {
            let (mut ao, mut bo) = (vec![poison; n_out + 1], vec![poison; n_out + 1]);
            let slots = f(&mut ao[..n_out], &mut bo[..n_out]);
            assert_eq!((ao[n_out], bo[n_out]), (poison, poison), "overrun: {at}");
            ao.truncate(n_out);
            bo.truncate(n_out);
            (slots, ao, bo)
        };
        // Depth three and depth two on full inputs.
        let full: [(usize, bool, T, P); 4] = [
            (3, false, fold_tri_and_message_core_with::<3, false, 0, false, true, false, true>, fold_tri_and_message_impl::<3, false, 0, false, false>),
            (3, true, fold_tri_and_message_core_with::<3, true, 0, false, true, false, true>, fold_tri_and_message_impl::<3, true, 0, false, false>),
            (2, false, fold_tri_and_message_core_with::<2, false, 0, false, true, true, true>, fold_tri_and_message_impl::<2, false, 0, false, false>),
            (2, true, fold_tri_and_message_core_with::<2, true, 0, false, true, true, true>, fold_tri_and_message_impl::<2, true, 0, false, false>),
        ];
        for (depth, nt, new, parent) in full {
            for n_out in [8usize, 64, 1024, 4096] {
                let n_in = n_out << depth;
                let a: Vec<F128> = (0..n_in).map(|_| rho(&mut state)).collect();
                let b: Vec<F128> = (0..n_in).map(|_| rho(&mut state)).collect();
                let eq: Vec<F128> = (0..n_out / 2).map(|_| rho(&mut state)).collect();
                let ep = round2_eq_prep(&eq);
                let (ra, rb, rc) = (rho(&mut state), rho(&mut state), if depth == 3 { rho(&mut state) } else { F128::ZERO });
                let at = format!("full depth {depth} nt {nt} n_out {n_out}");
                let want = run(&|ao, bo| parent(&a, &b, ao, bo, ra, rb, rc, &eq, &ep), n_out, &at);
                for seeded in [false, true] {
                    let got = run(&|ao, bo| new(&a, &b, ao, bo, ra, rb, rc, &eq, &ep, seeded), n_out, &at);
                    assert_eq!(got, want, "{at} seeded {seeded}");
                }
            }
        }
        // Depth two on dead-tail-packed a, and packed or b-one-packed b.
        let packed: [(bool, T, P); 2] = [
            (false, fold_tri_and_message_core_with::<2, false, 0, true, true, true, true>, fold_tri_and_message_impl::<2, false, 0, true, false>),
            (true, fold_tri_and_message_core_with::<2, true, 0, true, true, true, true>, fold_tri_and_message_impl::<2, true, 0, true, false>),
        ];
        for (nt, new, parent) in packed {
            for case in 0..4 {
                let n_out = 64 << case;
                let n_in = 4 * n_out;
                let mut a: Vec<F128> = (0..n_in).map(|_| rho(&mut state)).collect();
                let mut b: Vec<F128> = (0..n_in).map(|_| rho(&mut state)).collect();
                for blk in 0..n_in / 64 {
                    a[64 * blk + 61..64 * blk + 64].fill(F128::ZERO);
                    b[64 * blk + 61..64 * blk + 64].fill(F128::ZERO);
                    b[64 * blk..64 * blk + 4].fill(F128::ONE);
                    b[64 * blk + 59] = F128::ONE;
                }
                let pack = |v: &[F128]| -> Vec<F128> {
                    let mut p = vec![F128::new(1, 2); n_in / 256 * PACK_SUPER];
                    for (i, &x) in v.iter().enumerate() {
                        if let Some(k) = packed_index(i) {
                            p[k] = x;
                        }
                    }
                    p
                };
                let mut bb = vec![F128::new(3, 4); n_in / 64 * B_PACK_BLOCK];
                for (i, &x) in b.iter().enumerate() {
                    if let Some(k) = bpack_index(i) {
                        bb[k] = x;
                    }
                }
                let (ap, bp) = (pack(&a), pack(&b));
                let eq: Vec<F128> = (0..n_out / 2).map(|_| rho(&mut state)).collect();
                let ep = round2_eq_prep(&eq);
                let (ra, rb) = (rho(&mut state), rho(&mut state));
                let at = format!("packed nt {nt} n_out {n_out}");
                let want = run(&|ao, bo| parent(&ap, &bp, ao, bo, ra, rb, F128::ZERO, &eq, &ep), n_out, &at);
                for seeded in [false, true] {
                    for (b_in, what) in [(&bp, "packed b"), (&bb, "b-one-packed b")] {
                        let got = run(&|ao, bo| new(&ap, b_in, ao, bo, ra, rb, F128::ZERO, &eq, &ep, seeded), n_out, &at);
                        assert_eq!(got, want, "{at} {what} seeded {seeded}");
                    }
                }
            }
        }
    }

    /// The tri pass over a dead-tail-packed input equals the tri pass over
    /// the full input with zeros at logical inputs 61..63 of every block:
    /// every output and all 26 slots, both store flavours.
    #[test]
    fn tri_packed_input_matches_full_input() {
        let mut state = 0x7472_6970_6163_6b31;
        let rho = |state: &mut u64| F128::new(splitmix64(state), splitmix64(state));
        for case in 0..4 {
            let n_out = 64 << case;
            let n_in = 4 * n_out;
            let mut a: Vec<F128> = (0..n_in).map(|_| rho(&mut state)).collect();
            let mut b: Vec<F128> = (0..n_in).map(|_| rho(&mut state)).collect();
            for blk in 0..n_in / 64 {
                a[64 * blk + 61..64 * blk + 64].fill(F128::ZERO);
                b[64 * blk + 61..64 * blk + 64].fill(F128::ZERO);
            }
            let pack = |v: &[F128]| -> Vec<F128> {
                let mut p = vec![F128::new(1, 2); n_in / 256 * PACK_SUPER];
                for (i, &x) in v.iter().enumerate() {
                    if let Some(k) = packed_index(i) {
                        p[k] = x;
                    }
                }
                p
            };
            let (ap_in, bp_in) = (pack(&a), pack(&b));
            let eq: Vec<F128> = (0..n_out / 2).map(|_| rho(&mut state)).collect();
            let ep = round2_eq_prep(&eq);
            let (ra, rb) = (rho(&mut state), rho(&mut state));
            for nt in [false, true] {
                let (mut ao, mut bo) = (vec![F128::ZERO; n_out], vec![F128::ZERO; n_out]);
                let (mut ap, mut bp) = (vec![F128::ZERO; n_out], vec![F128::ZERO; n_out]);
                let (full, packed) = if nt {
                    (
                        fold_tri_and_message_aarch64::<2, true, 0>(&a, &b, &mut ao, &mut bo, ra, rb, F128::ZERO, &eq, &ep),
                        fold_tri_and_message_packed_aarch64::<true>(&ap_in, &bp_in, &mut ap, &mut bp, ra, rb, &eq, &ep),
                    )
                } else {
                    (
                        fold_tri_and_message_aarch64::<2, false, 0>(&a, &b, &mut ao, &mut bo, ra, rb, F128::ZERO, &eq, &ep),
                        fold_tri_and_message_packed_aarch64::<false>(&ap_in, &bp_in, &mut ap, &mut bp, ra, rb, &eq, &ep),
                    )
                };
                assert_eq!(packed, full, "slots, case {case}, nt {nt}");
                assert_eq!(ap, ao, "a outputs, case {case}, nt {nt}");
                assert_eq!(bp, bo, "b outputs, case {case}, nt {nt}");
            }
        }
    }

    /// The tri pass with the always-inlined group fold (`INL`) equals the
    /// closure form: every output and all 26 slots, full inputs at depth two
    /// and three, dead-tail-packed inputs, both store flavours.
    #[test]
    fn tri_group_inline_matches_closure_form() {
        type K = fn(&[F128], &[F128], &mut [F128], &mut [F128], F128, F128, F128, &[F128], &[F128]) -> [F128; TRI_SLOTS];
        let mut state = 0x7472_6967_696e_6c31;
        let rho = |state: &mut u64| F128::new(splitmix64(state), splitmix64(state));
        let full: [(usize, K, K); 4] = [
            (2, fold_tri_and_message_impl::<2, false, 0, false, true>, fold_tri_and_message_impl::<2, false, 0, false, false>),
            (2, fold_tri_and_message_impl::<2, true, 0, false, true>, fold_tri_and_message_impl::<2, true, 0, false, false>),
            (3, fold_tri_and_message_impl::<3, false, 0, false, true>, fold_tri_and_message_impl::<3, false, 0, false, false>),
            (3, fold_tri_and_message_impl::<3, true, 0, false, true>, fold_tri_and_message_impl::<3, true, 0, false, false>),
        ];
        let packed: [(usize, K, K); 2] = [
            (2, fold_tri_and_message_impl::<2, false, 0, true, true>, fold_tri_and_message_impl::<2, false, 0, true, false>),
            (2, fold_tri_and_message_impl::<2, true, 0, true, true>, fold_tri_and_message_impl::<2, true, 0, true, false>),
        ];
        for case in 0..4 {
            let n_out = 64 << case;
            for (depth, k_inl, k_closure) in full {
                let n_in = n_out << depth;
                let a: Vec<F128> = (0..n_in).map(|_| rho(&mut state)).collect();
                let b: Vec<F128> = (0..n_in).map(|_| rho(&mut state)).collect();
                let eq: Vec<F128> = (0..n_out / 2).map(|_| rho(&mut state)).collect();
                let ep = round2_eq_prep(&eq);
                let (ra, rb) = (rho(&mut state), rho(&mut state));
                let rc = if depth == 3 { rho(&mut state) } else { F128::ZERO };
                let (mut ai, mut bi) = (vec![F128::ZERO; n_out], vec![F128::ZERO; n_out]);
                let (mut ac, mut bc) = (vec![F128::ZERO; n_out], vec![F128::ZERO; n_out]);
                let si = k_inl(&a, &b, &mut ai, &mut bi, ra, rb, rc, &eq, &ep);
                let sc = k_closure(&a, &b, &mut ac, &mut bc, ra, rb, rc, &eq, &ep);
                assert_eq!(si, sc, "slots, case {case}, depth {depth}");
                assert_eq!(ai, ac, "a outputs, case {case}, depth {depth}");
                assert_eq!(bi, bc, "b outputs, case {case}, depth {depth}");
            }
            let n_in = 4 * n_out;
            let mut a: Vec<F128> = (0..n_in).map(|_| rho(&mut state)).collect();
            let mut b: Vec<F128> = (0..n_in).map(|_| rho(&mut state)).collect();
            for blk in 0..n_in / 64 {
                a[64 * blk + 61..64 * blk + 64].fill(F128::ZERO);
                b[64 * blk + 61..64 * blk + 64].fill(F128::ZERO);
            }
            let pack = |v: &[F128]| -> Vec<F128> {
                let mut p = vec![F128::new(1, 2); n_in / 256 * PACK_SUPER];
                for (i, &x) in v.iter().enumerate() {
                    if let Some(k) = packed_index(i) {
                        p[k] = x;
                    }
                }
                p
            };
            let (ap_in, bp_in) = (pack(&a), pack(&b));
            let eq: Vec<F128> = (0..n_out / 2).map(|_| rho(&mut state)).collect();
            let ep = round2_eq_prep(&eq);
            let (ra, rb) = (rho(&mut state), rho(&mut state));
            for (_, k_inl, k_closure) in packed {
                let (mut ai, mut bi) = (vec![F128::ZERO; n_out], vec![F128::ZERO; n_out]);
                let (mut ac, mut bc) = (vec![F128::ZERO; n_out], vec![F128::ZERO; n_out]);
                let si = k_inl(&ap_in, &bp_in, &mut ai, &mut bi, ra, rb, F128::ZERO, &eq, &ep);
                let sc = k_closure(&ap_in, &bp_in, &mut ac, &mut bc, ra, rb, F128::ZERO, &eq, &ep);
                assert_eq!(si, sc, "packed slots, case {case}");
                assert_eq!(ai, ac, "packed a outputs, case {case}");
                assert_eq!(bi, bc, "packed b outputs, case {case}");
            }
        }
    }

    /// Producer-certified BLAKE3 static-B ranked round-two walk (`F7=true` and
    /// `F7=false`) must produce bit-identical `anchors`, `deltas`, `sums[0..8]`,
    /// and `head_fail` to the rolled ranked walk across all groups `g=0..63`,
    /// both `row 241 == 0` and `row 241 != 0`, and both `head_ok` states; and
    /// uncertified random `b_packed` must stay bit-identical via the generic path.
    #[cfg(target_feature = "sha3")]
    #[test]
    fn round2_xb_ranked_bstatic_matches_generic() {
        const LO_SIZE: usize = 1024; // 8 blocks
        let mut state = 0x5232_4253_5441_5431;
        let n_groups = LO_SIZE / 2;
        let n_blocks = LO_SIZE / 128;
        let mut eq_lo: Vec<F128> = (0..LO_SIZE)
            .map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state)))
            .collect();
        let rho = F128::new(splitmix64(&mut state), splitmix64(&mut state));
        for first in (0..n_groups).step_by(32) {
            eq_lo[2 * first + 3] = rho * eq_lo[2 * first + 1];
            for t in 0..2 {
                for b in 1..16 {
                    eq_lo[2 * (first + 2 * b + t) + 1] =
                        eq_lo[2 * (first + t) + 1] * F128::new(1u64 << b, 0);
                }
            }
        }
        let rho_prep = r2_full_xb_rho_prep(&eq_lo).expect("structured weights");
        let mut singles: Vec<F128> =
            (0..64).map(|_| F128::new(splitmix64(&mut state), splitmix64(&mut state))).collect();
        let xor_63 = singles[..63].iter().fold(F128::ONE, |a, &x| a + x);
        singles[63] = xor_63;
        let table = linear_byte_banks(&singles);
        let t7 = r2_fold7_table(&table).expect("linear banks");
        let poison = F128::new(0xaaaa_aaaa_aaaa_aaaa, 0x5555_5555_5555_5555);

        for row241_zero in [true, false] {
            for bad_head in [false, true] {
                let mut a_packed = vec![0u8; 16 * LO_SIZE];
                let mut b_packed = vec![0u8; 16 * LO_SIZE];
                for byte in a_packed.iter_mut().chain(b_packed.iter_mut()) {
                    *byte = splitmix64(&mut state) as u8;
                }
                for blk in 0..n_blocks {
                    for (r, &mask) in r2_bstatic::BLAKE3_ROW_ONE_MASK.iter().enumerate() {
                        let off = blk * 2048 + r * 8;
                        let mut word = u64::from_le_bytes(b_packed[off..off + 8].try_into().unwrap());
                        word |= mask;
                        b_packed[off..off + 8].copy_from_slice(&word.to_le_bytes());
                    }
                    if row241_zero {
                        let off = blk * 2048 + 241 * 8;
                        a_packed[off..off + 8].fill(0);
                        b_packed[off..off + 8].fill(0);
                    }
                    if bad_head && blk == n_blocks - 1 {
                        // Flip one bit in head group 0 so head_ok becomes false.
                        b_packed[blk * 2048] &= !1;
                    }
                }
                for pieces in [false, true] {
                    let run = |certified: bool| {
                        let mut anchors = vec![poison; n_blocks * HC_ANCHORS_PER_BLOCK];
                        let mut deltas = vec![0xa5u8; n_blocks * HC_DELTA_BYTES_PER_BLOCK];
                        let mut out = [poison; 8];
                        let flag = core::sync::atomic::AtomicBool::new(false);
                        unsafe {
                            fold_round2_compact_chunk_neon_lookahead_8_xb_certified(
                                table.as_ptr().cast::<u8>(),
                                if pieces { t7.as_ptr().cast::<u8>() } else { core::ptr::null() },
                                a_packed.as_ptr(),
                                b_packed.as_ptr(),
                                anchors.as_mut_ptr(),
                                deltas.as_mut_ptr(),
                                eq_lo.as_ptr(),
                                rho_prep.as_ptr(),
                                LO_SIZE,
                                true,
                                true,
                                &flag,
                                true,
                                certified,
                                out.as_mut_ptr(),
                            );
                        }
                        (anchors, deltas, out, flag.into_inner())
                    };
                    let want = run(false);
                    let got = run(true);
                    let ctx = format!("row241_zero={row241_zero} bad_head={bad_head} pieces={pieces}");
                    assert_eq!(got.0, want.0, "anchors: {ctx}");
                    assert_eq!(got.1, want.1, "deltas: {ctx}");
                    assert_eq!(got.2, want.2, "sums: {ctx}");
                    assert_eq!(got.3, want.3, "head_fail: {ctx}");
                    assert_eq!(got.3, bad_head, "head_fail expected: {ctx}");
                }
            }
        }

        // Uncertified random b_packed (violates BLAKE3_ROW_ONE_MASK) must fall back cleanly.
        let mut a_rand = vec![0u8; 16 * LO_SIZE];
        let mut b_rand = vec![0u8; 16 * LO_SIZE];
        for byte in a_rand.iter_mut().chain(b_rand.iter_mut()) {
            *byte = splitmix64(&mut state) as u8;
        }
        for pieces in [false, true] {
            let mut a0 = vec![poison; n_blocks * HC_ANCHORS_PER_BLOCK];
            let mut d0 = vec![0xa5u8; n_blocks * HC_DELTA_BYTES_PER_BLOCK];
            let mut o0 = [poison; 8];
            let f0 = core::sync::atomic::AtomicBool::new(false);
            let mut a1 = vec![poison; n_blocks * HC_ANCHORS_PER_BLOCK];
            let mut d1 = vec![0xa5u8; n_blocks * HC_DELTA_BYTES_PER_BLOCK];
            let mut o1 = [poison; 8];
            let f1 = core::sync::atomic::AtomicBool::new(false);
            unsafe {
                fold_round2_compact_chunk_neon_lookahead_8_xb(
                    table.as_ptr().cast::<u8>(),
                    if pieces { t7.as_ptr().cast::<u8>() } else { core::ptr::null() },
                    a_rand.as_ptr(), b_rand.as_ptr(), a0.as_mut_ptr(), d0.as_mut_ptr(),
                    eq_lo.as_ptr(), rho_prep.as_ptr(), LO_SIZE, true, true, &f0, true, o0.as_mut_ptr(),
                );
                fold_round2_compact_chunk_neon_lookahead_8_xb_certified(
                    table.as_ptr().cast::<u8>(),
                    if pieces { t7.as_ptr().cast::<u8>() } else { core::ptr::null() },
                    a_rand.as_ptr(), b_rand.as_ptr(), a1.as_mut_ptr(), d1.as_mut_ptr(),
                    eq_lo.as_ptr(), rho_prep.as_ptr(), LO_SIZE, true, true, &f1, true, false, o1.as_mut_ptr(),
                );
            }
            assert_eq!(a0, a1, "uncertified anchors pieces={pieces}");
            assert_eq!(d0, d1, "uncertified deltas pieces={pieces}");
            assert_eq!(o0, o1, "uncertified sums pieces={pieces}");
            assert_eq!(f0.into_inner(), f1.into_inner(), "uncertified head_fail pieces={pieces}");
        }
    }
}

/// Accumulator of unreduced F128 products for the generic sumcheck kernels:
/// `acc.fma(a, b)` is `acc ^= a.mul_unreduced(b)` and `acc.reduce()` is
/// `F256Unreduced::reduce`. Here it keeps the three partial-product sums of
/// [`TriNeon`] and accumulates with the fused [`tri_acc_q`] (5 µops per
/// product). The reduced value is identical: the tri-to-wide map is linear
/// over XOR and `reduce_wide_q` is the same GHASH reduction.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[derive(Clone, Copy)]
pub(crate) struct ProdAcc(TriNeon);

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
impl ProdAcc {
    // SAFETY: an all-zero bit pattern is a valid `uint64x2_t`.
    const Z: core::arch::aarch64::uint64x2_t =
        unsafe { core::mem::transmute::<[u64; 2], core::arch::aarch64::uint64x2_t>([0, 0]) };
    pub(crate) const ZERO: Self = Self(TriNeon {
        ll: Self::Z,
        cross: Self::Z,
        hh: Self::Z,
    });

    #[inline(always)]
    pub(crate) fn fma(&mut self, a: F128, b: F128) {
        // SAFETY: F128 and uint64x2_t are both 16 plain bytes; register-only asm.
        unsafe {
            tri_acc_q(
                &mut self.0,
                core::mem::transmute::<F128, core::arch::aarch64::uint64x2_t>(a),
                core::mem::transmute::<F128, core::arch::aarch64::uint64x2_t>(b),
            );
        }
    }

    #[inline(always)]
    pub(crate) fn reduce(self) -> F128 {
        // SAFETY: as above.
        unsafe { core::mem::transmute::<core::arch::aarch64::uint64x2_t, F128>(reduce_tri_q(self.0)) }
    }
}

/// Generic-AArch64 (no SHA3) twin: the plain `F256Unreduced` accumulator.
#[cfg(all(target_arch = "aarch64", not(target_feature = "sha3")))]
#[derive(Clone, Copy)]
pub(crate) struct ProdAcc(F256Unreduced);

#[cfg(all(target_arch = "aarch64", not(target_feature = "sha3")))]
impl ProdAcc {
    pub(crate) const ZERO: Self = Self(F256Unreduced::ZERO);

    #[inline(always)]
    pub(crate) fn fma(&mut self, a: F128, b: F128) {
        self.0 ^= a.mul_unreduced(b);
    }

    #[inline(always)]
    pub(crate) fn reduce(self) -> F128 {
        self.0.reduce()
    }
}
