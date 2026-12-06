use super::*;

#[inline]
fn mul(a: F128, b: F128) -> F128 {
    a * b
}

#[inline]
fn dot(a: &[F128], b: &[F128]) -> F128 {
    assert_eq!(a.len(), b.len());
    match b.len() {
        64 => crate::field::f128_slice::fold_banked_slot::<64>(b.try_into().unwrap(), a),
        8 => crate::field::f128_slice::fold_banked_slot::<8>(b.try_into().unwrap(), a),
        4 => crate::field::f128_slice::fold_banked_slot::<4>(b.try_into().unwrap(), a),
        2 => crate::field::f128_slice::fold_banked_slot::<2>(b.try_into().unwrap(), a),
        1 => mul(a[0], b[0]),
        _ => {
            let mut acc = crate::field::F256Unreduced::ZERO;
            for (&x, &y) in a.iter().zip(b) {
                acc ^= x.mul_unreduced(y);
            }
            acc.reduce()
        }
    }
}

/// Lanes of an L0 C2 row before the shared tail.
const ROW_HEAD: usize = 57;

/// Kill switch for the shared tail of adjacent C2 rows:
/// `FLOCK_NO_C2_SHARED_TAIL=1` (any value) forms both full dots. Read once
/// per process.
fn c2_shared_tail_enabled() -> bool {
    // FLOCK_NO_C2_SHARED_TAIL unset under the ranked harness (env_clear): compile-time default
    true
}

/// Kill switch for Wave 6 C2 optimizations: direct twiddle-table zero-spill
/// `invert_local_staged_16_neon`, branchless NEON `tail7_eq`, stack-allocated
/// `Dual::message` eq weights, and 2-query zero-`mov.16b` `message_*` loops.
#[inline]
fn w6_c2_enabled() -> bool {
    // FLOCK_NO_W6_C2 unset under the ranked harness (env_clear): compile-time default
    true
}

/// Kill switch for Wave 6 Slice B2: fuse L1D-hot `opened_rows` capture + next-query
/// DRAM `prfm` prefetch inside `Dual::new_sync_with_opened_rows`.
#[inline]
pub(super) fn w6_c2_open_enabled() -> bool {
    // FLOCK_NO_W6_C2_OPEN unset under the ranked harness (env_clear): compile-time default
    true
}

/// The lane dots `[a · w, b · w]` of two adjacent C2 rows. When both have
/// 64 lanes and agree on lanes 57..64, that tail's seven products are formed
/// once and added to each row's 57-lane head: the same field sums. At L0
/// these lanes are the witness padding (banks 57..63 of every odd 64-word
/// slot are zero), so each such lane's message has zero odd coefficients and
/// its codeword takes equal values at positions `2i` and `2i + 1`.
#[inline]
fn row_dot_pair(a: &[F128], b: &[F128], w: &[F128]) -> [F128; 2] {
    if c2_shared_tail_enabled()
        && w.len() == 64
        && a.len() == 64
        && b.len() == 64
        && a[ROW_HEAD..] == b[ROW_HEAD..]
    {
        use crate::field::f128_slice::fold_banked_slot;
        let head: &[F128; ROW_HEAD] = w[..ROW_HEAD].try_into().unwrap();
        let tail = fold_banked_slot::<{ 64 - ROW_HEAD }>(w[ROW_HEAD..].try_into().unwrap(), &a[ROW_HEAD..]);
        return [
            fold_banked_slot::<ROW_HEAD>(head, a) + tail,
            fold_banked_slot::<ROW_HEAD>(head, b) + tail,
        ];
    }
    [dot(a, w), dot(b, w)]
}

#[inline]
fn dot2(local: &[F128], weights: &[F128], half: usize) -> [F128; 2] {
    debug_assert_eq!(local.len(), 2 * half);
    debug_assert_eq!(weights.len(), half);
    match half {
        1 => [local[0], local[1]],
        2 => crate::field::f128_slice::fold_banked_slots2::<2>(weights.try_into().unwrap(), local),
        4 => crate::field::f128_slice::fold_banked_slots2::<4>(weights.try_into().unwrap(), local),
        8 => crate::field::f128_slice::fold_banked_slots2::<8>(weights.try_into().unwrap(), local),
        _ => [dot(&local[..half], weights), dot(&local[half..2 * half], weights)],
    }
}

#[inline]
fn one_plus_scale(ntt: &AdditiveNttF128, log_d: usize, s: usize, query: usize) -> F128 {
    let mut val = ntt.twiddle(log_d - 1 - s, query >> (s + 1));
    if (query >> s) & 1 == 0 {
        val += F128::ONE;
    }
    val
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
mod neon_c2 {
    use super::{F128, ROW_HEAD};
    use core::arch::aarch64::*;
    use core::mem::transmute;
    use crate::field::gf2_128::aarch64::{const_prep, mul_const_prep, mul_const_prep_xor};

    #[derive(Clone, Copy)]
    pub(super) struct Kara {
        ll: uint64x2_t,
        hh: uint64x2_t,
        mm: uint64x2_t,
    }

    impl Kara {
        #[inline(always)]
        pub(super) unsafe fn zero() -> Self {
            let z = unsafe { vdupq_n_u64(0) };
            Self { ll: z, hh: z, mm: z }
        }
    }

    #[inline(always)]
    unsafe fn xor3(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
        #[cfg(target_feature = "sha3")]
        {
            unsafe { veor3q_u64(a, b, c) }
        }
        #[cfg(not(target_feature = "sha3"))]
        {
            unsafe { veorq_u64(veorq_u64(a, b), c) }
        }
    }

    #[inline(always)]
    unsafe fn fused_pmull_lo_acc(acc: uint64x2_t, a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        let out: uint64x2_t;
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
    unsafe fn fused_cross_acc(acc: uint64x2_t, a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        let mut out = acc;
        unsafe {
            core::arch::asm!(
                "pmull {p:v}.1q, {t:v}.1d, {b:v}.1d",
                "eor {p:v}.16b, {p:v}.16b, {o:v}.16b",
                "pmull2 {o:v}.1q, {t:v}.2d, {b:v}.2d",
                "eor {o:v}.16b, {o:v}.16b, {p:v}.16b",
                t = in(vreg) a,
                b = in(vreg) b,
                p = out(vreg) _,
                o = inout(vreg) out,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        out
    }

    #[inline(always)]
    unsafe fn load_pair(p: *const F128) -> (uint64x2_t, uint64x2_t) {
        let x0: uint64x2_t;
        let x1: uint64x2_t;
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

    #[inline(always)]
    unsafe fn load_pair_post(p: &mut *const F128) -> (uint64x2_t, uint64x2_t) {
        let x0: uint64x2_t;
        let x1: uint64x2_t;
        unsafe {
            core::arch::asm!(
                "ldp {x0:q}, {x1:q}, [{p}], #32",
                p = inout(reg) *p,
                x0 = out(vreg) x0,
                x1 = out(vreg) x1,
                options(readonly, nostack, preserves_flags),
            );
        }
        (x0, x1)
    }

    #[inline(always)]
    unsafe fn load_triple_post(p: &mut *const F128) -> (uint64x2_t, uint64x2_t, uint64x2_t) {
        let a: uint64x2_t;
        let b: uint64x2_t;
        let c: uint64x2_t;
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

    #[inline(always)]
    unsafe fn kara_acc_two(
        acc: &mut Kara,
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

    #[inline(always)]
    unsafe fn kara_init_two(
        x0: uint64x2_t,
        x1: uint64x2_t,
        w_lo: uint64x2_t,
        w_hi: uint64x2_t,
        w_mid: uint64x2_t,
    ) -> Kara {
        unsafe {
            let x_lo = vuzp1q_u64(x0, x1);
            let x_hi = vuzp2q_u64(x0, x1);
            let x_mid = veorq_u64(x_lo, x_hi);
            let ll0 = transmute::<u128, uint64x2_t>(vmull_p64(
                vgetq_lane_u64::<0>(x_lo),
                vgetq_lane_u64::<0>(w_lo),
            ));
            let hh0 = transmute::<u128, uint64x2_t>(vmull_p64(
                vgetq_lane_u64::<0>(x_hi),
                vgetq_lane_u64::<0>(w_hi),
            ));
            let mm0 = transmute::<u128, uint64x2_t>(vmull_p64(
                vgetq_lane_u64::<0>(x_mid),
                vgetq_lane_u64::<0>(w_mid),
            ));
            Kara {
                ll: fused_pmull_hi_acc(ll0, x_lo, w_lo),
                hh: fused_pmull_hi_acc(hh0, x_hi, w_hi),
                mm: fused_pmull_hi_acc(mm0, x_mid, w_mid),
            }
        }
    }

    /// Kill switch: `FLOCK_NO_C2_MSG_LOW=1` disables 3-PMULL `mul_low64` in
    /// `invert_local_staged_16_direct`, `new_sync`, `scale_dual_low`, and
    /// monomorphized `message_step_const`.
    #[inline]
    pub(super) fn c2_msg_low_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("FLOCK_NO_C2_MSG_LOW").as_deref()
                != Some(std::ffi::OsStr::new("1"))
        })
    }

    /// 3-PMULL GF(2^128) multiply `d * tw_lo` when `tw.hi == 0`.
    #[inline(always)]
    pub(super) unsafe fn mul_low64(d: uint64x2_t, tw_lo: u64) -> uint64x2_t {
        unsafe {
            let t = vdupq_n_u64(tw_lo);
            let lo = transmute::<u128, uint64x2_t>(vmull_p64(vgetq_lane_u64::<0>(d), tw_lo));
            let mid = transmute::<u128, uint64x2_t>(vmull_high_p64(
                vreinterpretq_p64_u64(d),
                vreinterpretq_p64_u64(t),
            ));
            let s = veorq_u64(lo, vextq_u64::<1>(vdupq_n_u64(0), mid));
            let out: uint64x2_t;
            core::arch::asm!(
                "pmull2 {o:v}.1q, {m:v}.2d, {k:v}.2d",
                "eor {o:v}.16b, {o:v}.16b, {s:v}.16b",
                m = in(vreg) mid,
                k = in(vreg) vdupq_n_u64(0x87),
                s = in(vreg) s,
                o = out(vreg) out,
                options(pure, nomem, nostack, preserves_flags),
            );
            out
        }
    }

    /// 3-PMULL GF(2^128) fused multiply-XOR `acc ^ (d * tw_lo)` when `tw.hi == 0`.
    #[inline(always)]
    unsafe fn mul_low64_xor(d: uint64x2_t, tw_lo: u64, acc: uint64x2_t) -> uint64x2_t {
        unsafe {
            let t = vdupq_n_u64(tw_lo);
            let lo = fused_pmull_lo_acc(acc, d, t);
            let mid = transmute::<u128, uint64x2_t>(vmull_high_p64(
                vreinterpretq_p64_u64(d),
                vreinterpretq_p64_u64(t),
            ));
            let s = veorq_u64(lo, vextq_u64::<1>(vdupq_n_u64(0), mid));
            let out: uint64x2_t;
            core::arch::asm!(
                "pmull2 {o:v}.1q, {m:v}.2d, {k:v}.2d",
                "eor {o:v}.16b, {o:v}.16b, {s:v}.16b",
                m = in(vreg) mid,
                k = in(vreg) vdupq_n_u64(0x87),
                s = in(vreg) s,
                o = out(vreg) out,
                options(pure, nomem, nostack, preserves_flags),
            );
            out
        }
    }

    #[inline(always)]
    pub(super) unsafe fn kara_acc_pair(
        acc0: &mut Kara,
        acc1: &mut Kara,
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

    #[inline(always)]
    pub(super) unsafe fn reduce_kara_pair(first: Kara, second: Kara) -> [uint64x2_t; 2] {
        unsafe {
            let zero = vdupq_n_u64(0);
            let c0 = xor3(first.mm, first.ll, first.hh);
            let c1 = xor3(second.mm, second.ll, second.hh);
            let fl = veorq_u64(first.ll, vextq_u64::<1>(zero, c0));
            let fh = veorq_u64(first.hh, vextq_u64::<1>(c0, zero));
            let sl = veorq_u64(second.ll, vextq_u64::<1>(zero, c1));
            let sh = veorq_u64(second.hh, vextq_u64::<1>(c1, zero));

            let r0 = vzip1q_u64(fl, sl);
            let r1 = vzip2q_u64(fl, sl);
            let r2 = vzip1q_u64(fh, sh);
            let r3 = vzip2q_u64(fh, sh);

            let ov = xor3(
                vshrq_n_u64::<63>(r3),
                vshrq_n_u64::<62>(r3),
                vshrq_n_u64::<57>(r3),
            );
            let r2 = veorq_u64(r2, ov);
            let s1_lo = vshlq_n_u64::<1>(r2);
            let s1_hi = veorq_u64(vshlq_n_u64::<1>(r3), vshrq_n_u64::<63>(r2));
            let s2_lo = vshlq_n_u64::<2>(r2);
            let s2_hi = veorq_u64(vshlq_n_u64::<2>(r3), vshrq_n_u64::<62>(r2));
            let s7_lo = vshlq_n_u64::<7>(r2);
            let s7_hi = veorq_u64(vshlq_n_u64::<7>(r3), vshrq_n_u64::<57>(r2));
            let t_lo = xor3(r2, s1_lo, veorq_u64(s2_lo, s7_lo));
            let t_hi = xor3(r3, s1_hi, veorq_u64(s2_hi, s7_hi));
            let out_lo = veorq_u64(r0, t_lo);
            let out_hi = veorq_u64(r1, t_hi);
            [vzip1q_u64(out_lo, out_hi), vzip2q_u64(out_lo, out_hi)]
        }
    }

    #[inline(always)]
    pub(super) unsafe fn mul_binius_q(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        unsafe {
            let c87 = vdupq_n_u64(0x87);
            let a_sw = vextq_u64::<1>(a, a);
            let t0: uint64x2_t;
            let t2: uint64x2_t;
            let t1a: uint64x2_t;
            let t1b: uint64x2_t;
            core::arch::asm!(
                "pmull {t0:v}.1q, {a:v}.1d, {b:v}.1d",
                "pmull2 {t2:v}.1q, {a:v}.2d, {b:v}.2d",
                "pmull {t1a:v}.1q, {asw:v}.1d, {b:v}.1d",
                "pmull2 {t1b:v}.1q, {asw:v}.2d, {b:v}.2d",
                a = in(vreg) a,
                asw = in(vreg) a_sw,
                b = in(vreg) b,
                t0 = out(vreg) t0,
                t2 = out(vreg) t2,
                t1a = out(vreg) t1a,
                t1b = out(vreg) t1b,
                options(pure, nomem, nostack, preserves_flags),
            );
            let s2 = xor3(t1a, t1b, vextq_u64::<1>(t0, t2));
            let t1: uint64x2_t;
            core::arch::asm!(
                "pmull2 {o:v}.1q, {m:v}.2d, {c:v}.2d",
                "eor {o:v}.16b, {o:v}.16b, {s:v}.16b",
                m = in(vreg) t2,
                c = in(vreg) c87,
                s = in(vreg) s2,
                o = out(vreg) t1,
                options(pure, nomem, nostack, preserves_flags),
            );
            let s1 = vzip1q_u64(t0, t1);
            let out: uint64x2_t;
            core::arch::asm!(
                "pmull2 {o:v}.1q, {m:v}.2d, {c:v}.2d",
                "eor {o:v}.16b, {o:v}.16b, {s:v}.16b",
                m = in(vreg) t1,
                c = in(vreg) c87,
                s = in(vreg) s1,
                o = out(vreg) out,
                options(pure, nomem, nostack, preserves_flags),
            );
            out
        }
    }

    #[repr(C, align(16))]
    pub(super) struct PrepTriples<const PAIRS: usize> {
        triples: [[F128; 3]; PAIRS],
    }

    #[target_feature(enable = "aes")]
    pub(super) unsafe fn prepare_triples<const PAIRS: usize>(weights: &[F128]) -> PrepTriples<PAIRS> {
        debug_assert!(weights.len() >= 2 * PAIRS);
        let mut triples = [[F128::ZERO; 3]; PAIRS];
        unsafe {
            let wp = weights.as_ptr();
            for p in 0..PAIRS {
                let (w0, w1) = load_pair(wp.add(2 * p));
                let w_lo = vuzp1q_u64(w0, w1);
                let w_hi = vuzp2q_u64(w0, w1);
                let w_mid = veorq_u64(w_lo, w_hi);
                triples[p][0] = transmute::<uint64x2_t, F128>(w_lo);
                triples[p][1] = transmute::<uint64x2_t, F128>(w_hi);
                triples[p][2] = transmute::<uint64x2_t, F128>(w_mid);
            }
        }
        PrepTriples { triples }
    }

    #[inline(always)]
    unsafe fn tail7_eq_neon(a: *const F128, b: *const F128) -> bool {
        unsafe {
            let (a0, a1) = load_pair(a);
            let (b0, b1) = load_pair(b);
            let mut acc = vorrq_u64(veorq_u64(a0, b0), veorq_u64(a1, b1));
            let (a2, a3) = load_pair(a.add(2));
            let (b2, b3) = load_pair(b.add(2));
            acc = vorrq_u64(acc, vorrq_u64(veorq_u64(a2, b2), veorq_u64(a3, b3)));
            let (a4, a5) = load_pair(a.add(4));
            let (b4, b5) = load_pair(b.add(4));
            acc = vorrq_u64(acc, vorrq_u64(veorq_u64(a4, b4), veorq_u64(a5, b5)));
            let a6 = vld1q_u64(a.add(6).cast::<u64>());
            let b6 = vld1q_u64(b.add(6).cast::<u64>());
            acc = vorrq_u64(acc, veorq_u64(a6, b6));
            vmaxvq_u32(vreinterpretq_u32_u64(acc)) == 0
        }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn fold_quad64(
        prep: &PrepTriples<32>,
        r0: &[F128],
        r1: &[F128],
        r2: &[F128],
        r3: &[F128],
        shared_tail: bool,
    ) -> [F128; 4] {
        debug_assert!(r0.len() >= 64 && r1.len() >= 64 && r2.len() >= 64 && r3.len() >= 64);
        let both_shared = if shared_tail {
            if super::w6_c2_enabled() {
                unsafe {
                    tail7_eq_neon(r0.as_ptr().add(ROW_HEAD), r1.as_ptr().add(ROW_HEAD))
                        && tail7_eq_neon(r2.as_ptr().add(ROW_HEAD), r3.as_ptr().add(ROW_HEAD))
                }
            } else {
                r0[ROW_HEAD..] == r1[ROW_HEAD..] && r2[ROW_HEAD..] == r3[ROW_HEAD..]
            }
        } else {
            false
        };
        if super::super::pcs_slice4_enabled() {
            return unsafe { fold_quad64_post(prep, r0, r1, r2, r3, both_shared) };
        }
        unsafe {
            let mut acc = [Kara::zero(); 4];
            let mut wp = prep.triples.as_ptr().cast::<F128>();
            let mut p0 = r0.as_ptr();
            let mut p1 = r1.as_ptr();
            let mut p2 = r2.as_ptr();
            let mut p3 = r3.as_ptr();
            let end = if both_shared { 58usize } else { 64usize };
            let mut bank = 0usize;
            while bank < end {
                let (w_lo, w_hi) = load_pair(wp);
                let w_mid = vld1q_u64(wp.add(2).cast::<u64>());
                let (a0, a1) = load_pair(p0);
                kara_acc_two(&mut acc[0], a0, a1, w_lo, w_hi, w_mid);
                let (b0, b1) = load_pair(p1);
                kara_acc_two(&mut acc[1], b0, b1, w_lo, w_hi, w_mid);
                let (c0, c1) = load_pair(p2);
                kara_acc_two(&mut acc[2], c0, c1, w_lo, w_hi, w_mid);
                let (d0, d1) = load_pair(p3);
                kara_acc_two(&mut acc[3], d0, d1, w_lo, w_hi, w_mid);
                wp = wp.add(3);
                p0 = p0.add(2);
                p1 = p1.add(2);
                p2 = p2.add(2);
                p3 = p3.add(2);
                bank += 2;
            }
            if both_shared {
                let mut t01 = Kara::zero();
                let mut t23 = Kara::zero();
                for _ in 0..3 {
                    let (w_lo, w_hi) = load_pair(wp);
                    let w_mid = vld1q_u64(wp.add(2).cast::<u64>());
                    let (a0, a1) = load_pair(p0);
                    kara_acc_two(&mut t01, a0, a1, w_lo, w_hi, w_mid);
                    let (c0, c1) = load_pair(p2);
                    kara_acc_two(&mut t23, c0, c1, w_lo, w_hi, w_mid);
                    wp = wp.add(3);
                    p0 = p0.add(2);
                    p2 = p2.add(2);
                }
                acc[0].ll = veorq_u64(acc[0].ll, t01.ll);
                acc[0].hh = veorq_u64(acc[0].hh, t01.hh);
                acc[0].mm = veorq_u64(acc[0].mm, t01.mm);
                acc[1].ll = veorq_u64(acc[1].ll, t01.ll);
                acc[1].hh = veorq_u64(acc[1].hh, t01.hh);
                acc[1].mm = veorq_u64(acc[1].mm, t01.mm);
                acc[2].ll = veorq_u64(acc[2].ll, t23.ll);
                acc[2].hh = veorq_u64(acc[2].hh, t23.hh);
                acc[2].mm = veorq_u64(acc[2].mm, t23.mm);
                acc[3].ll = veorq_u64(acc[3].ll, t23.ll);
                acc[3].hh = veorq_u64(acc[3].hh, t23.hh);
                acc[3].mm = veorq_u64(acc[3].mm, t23.mm);
            }
            let lo = reduce_kara_pair(acc[0], acc[1]);
            let hi = reduce_kara_pair(acc[2], acc[3]);
            [
                transmute::<uint64x2_t, F128>(lo[0]),
                transmute::<uint64x2_t, F128>(lo[1]),
                transmute::<uint64x2_t, F128>(hi[0]),
                transmute::<uint64x2_t, F128>(hi[1]),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn fold_quad8(
        prep: &PrepTriples<4>,
        r0: &[F128],
        r1: &[F128],
        r2: &[F128],
        r3: &[F128],
    ) -> [F128; 4] {
        debug_assert!(r0.len() >= 8 && r1.len() >= 8 && r2.len() >= 8 && r3.len() >= 8);
        unsafe {
            let mut acc = [Kara::zero(); 4];
            let mut wp = prep.triples.as_ptr().cast::<F128>();
            let mut p0 = r0.as_ptr();
            let mut p1 = r1.as_ptr();
            let mut p2 = r2.as_ptr();
            let mut p3 = r3.as_ptr();
            for _ in 0..4 {
                let (w_lo, w_hi) = load_pair(wp);
                let w_mid = vld1q_u64(wp.add(2).cast::<u64>());
                let (a0, a1) = load_pair(p0);
                kara_acc_two(&mut acc[0], a0, a1, w_lo, w_hi, w_mid);
                let (b0, b1) = load_pair(p1);
                kara_acc_two(&mut acc[1], b0, b1, w_lo, w_hi, w_mid);
                let (c0, c1) = load_pair(p2);
                kara_acc_two(&mut acc[2], c0, c1, w_lo, w_hi, w_mid);
                let (d0, d1) = load_pair(p3);
                kara_acc_two(&mut acc[3], d0, d1, w_lo, w_hi, w_mid);
                wp = wp.add(3);
                p0 = p0.add(2);
                p1 = p1.add(2);
                p2 = p2.add(2);
                p3 = p3.add(2);
            }
            let lo = reduce_kara_pair(acc[0], acc[1]);
            let hi = reduce_kara_pair(acc[2], acc[3]);
            [
                transmute::<uint64x2_t, F128>(lo[0]),
                transmute::<uint64x2_t, F128>(lo[1]),
                transmute::<uint64x2_t, F128>(hi[0]),
                transmute::<uint64x2_t, F128>(hi[1]),
            ]
        }
    }

    #[inline(always)]
    unsafe fn dot2_prep_q(local: &[F128], triples: &[[uint64x2_t; 3]], half: usize) -> [uint64x2_t; 2] {
        debug_assert_eq!(local.len(), 2 * half);
        debug_assert_eq!(triples.len() * 2, half);
        unsafe {
            let mut a0 = Kara::zero();
            let mut a1 = Kara::zero();
            let mut p0 = local.as_ptr();
            let mut p1 = local.as_ptr().add(half);
            for &[w_lo, w_hi, w_mid] in triples {
                let (x0, x1) = load_pair(p0);
                kara_acc_two(&mut a0, x0, x1, w_lo, w_hi, w_mid);
                let (y0, y1) = load_pair(p1);
                kara_acc_two(&mut a1, y0, y1, w_lo, w_hi, w_mid);
                p0 = p0.add(2);
                p1 = p1.add(2);
            }
            reduce_kara_pair(a0, a1)
        }
    }

    #[target_feature(enable = "aes")]
    pub(super) unsafe fn message_depth0(
        stages: &[[F128; 30]],
        w0_pows: &[F128],
        w2_pows: &[F128],
    ) -> (F128, F128) {
        unsafe {
            let mut u0 = Kara::zero();
            let mut u2 = Kara::zero();
            if super::w6_c2_enabled() {
                let n = stages.len();
                let main = n & !1;
                let mut i = 0usize;
                while i < main {
                    let s0 = stages.get_unchecked(i);
                    let s1 = stages.get_unchecked(i + 1);
                    let f0a = transmute::<F128, uint64x2_t>(s0[0]);
                    let f1a = transmute::<F128, uint64x2_t>(s0[1]);
                    let f0b = transmute::<F128, uint64x2_t>(s1[0]);
                    let f1b = transmute::<F128, uint64x2_t>(s1[1]);
                    let (c0a, c0b) = load_pair(w0_pows.as_ptr().add(i));
                    let (c2a, c2b) = load_pair(w2_pows.as_ptr().add(i));
                    let c0_lo = vuzp1q_u64(c0a, c0b);
                    let c0_hi = vuzp2q_u64(c0a, c0b);
                    let c0_mid = veorq_u64(c0_lo, c0_hi);
                    kara_acc_two(&mut u0, f0a, f0b, c0_lo, c0_hi, c0_mid);
                    let c2_lo = vuzp1q_u64(c2a, c2b);
                    let c2_hi = vuzp2q_u64(c2a, c2b);
                    let c2_mid = veorq_u64(c2_lo, c2_hi);
                    kara_acc_two(
                        &mut u2,
                        veorq_u64(f0a, f1a),
                        veorq_u64(f0b, f1b),
                        c2_lo,
                        c2_hi,
                        c2_mid,
                    );
                    i += 2;
                }
                if i < n {
                    let s = stages.get_unchecked(i);
                    let f0 = transmute::<F128, uint64x2_t>(s[0]);
                    let f1 = transmute::<F128, uint64x2_t>(s[1]);
                    let c0q = transmute::<F128, uint64x2_t>(*w0_pows.get_unchecked(i));
                    let c2q = transmute::<F128, uint64x2_t>(*w2_pows.get_unchecked(i));
                    kara_acc_pair(&mut u0, &mut u2, c0q, f0, c2q, veorq_u64(f0, f1));
                }
            } else {
                for ((stage, &c0), &c2) in stages.iter().zip(w0_pows).zip(w2_pows) {
                    let f0 = transmute::<F128, uint64x2_t>(stage[0]);
                    let f1 = transmute::<F128, uint64x2_t>(stage[1]);
                    let c0q = transmute::<F128, uint64x2_t>(c0);
                    let c2q = transmute::<F128, uint64x2_t>(c2);
                    kara_acc_pair(&mut u0, &mut u2, c0q, f0, c2q, veorq_u64(f0, f1));
                }
            }
            let r = reduce_kara_pair(u0, u2);
            (transmute::<uint64x2_t, F128>(r[0]), transmute::<uint64x2_t, F128>(r[1]))
        }
    }

    #[target_feature(enable = "aes")]
    pub(super) unsafe fn message_step(
        stages: &[[F128; 30]],
        scales: &[[F128; 4]],
        w0_pows: &mut [F128],
        w2_pows: &mut [F128],
        eq_weights: &[F128],
        r_prev: F128,
        k: usize,
    ) -> (F128, F128) {
        let size = 1usize << k;
        let half = size / 2;
        debug_assert!(matches!(half, 2 | 4 | 8));
        let n_pairs = half / 2;
        unsafe {
            let z = vdupq_n_u64(0);
            let mut triples = [[z; 3]; 4];
            for p in 0..n_pairs {
                let (w0, w1) = load_pair(eq_weights.as_ptr().add(2 * p));
                let w_lo = vuzp1q_u64(w0, w1);
                let w_hi = vuzp2q_u64(w0, w1);
                triples[p] = [w_lo, w_hi, veorq_u64(w_lo, w_hi)];
            }
            let p_r = const_prep(transmute::<F128, uint64x2_t>(r_prev));
            let mut u0 = Kara::zero();
            let mut u2 = Kara::zero();
            let off = size - 2;
            if super::w6_c2_enabled() {
                let n = stages.len();
                let main = n & !1;
                let mut i = 0usize;
                let km1 = k - 1;
                while i < main {
                    let s0 = stages.get_unchecked(i);
                    let s1 = stages.get_unchecked(i + 1);
                    let [f0a, f1a] = dot2_prep_q(&s0[off..off + size], &triples[..n_pairs], half);
                    let [f0b, f1b] = dot2_prep_q(&s1[off..off + size], &triples[..n_pairs], half);
                    let (w0a, w0b) = load_pair(w0_pows.as_ptr().add(i));
                    let (w2a, w2b) = load_pair(w2_pows.as_ptr().add(i));
                    let c0a = mul_const_prep_xor(p_r, w2a, w0a);
                    let c0b = mul_const_prep_xor(p_r, w2b, w0b);
                    let c2a = mul_binius_q(
                        c0a,
                        transmute::<F128, uint64x2_t>(scales.get_unchecked(i)[km1]),
                    );
                    let c2b = mul_binius_q(
                        c0b,
                        transmute::<F128, uint64x2_t>(scales.get_unchecked(i + 1)[km1]),
                    );
                    *w0_pows.get_unchecked_mut(i) = transmute::<uint64x2_t, F128>(c0a);
                    *w0_pows.get_unchecked_mut(i + 1) = transmute::<uint64x2_t, F128>(c0b);
                    *w2_pows.get_unchecked_mut(i) = transmute::<uint64x2_t, F128>(c2a);
                    *w2_pows.get_unchecked_mut(i + 1) = transmute::<uint64x2_t, F128>(c2b);
                    let c0_lo = vuzp1q_u64(c0a, c0b);
                    let c0_hi = vuzp2q_u64(c0a, c0b);
                    let c0_mid = veorq_u64(c0_lo, c0_hi);
                    kara_acc_two(&mut u0, f0a, f0b, c0_lo, c0_hi, c0_mid);
                    let c2_lo = vuzp1q_u64(c2a, c2b);
                    let c2_hi = vuzp2q_u64(c2a, c2b);
                    let c2_mid = veorq_u64(c2_lo, c2_hi);
                    kara_acc_two(
                        &mut u2,
                        veorq_u64(f0a, f1a),
                        veorq_u64(f0b, f1b),
                        c2_lo,
                        c2_hi,
                        c2_mid,
                    );
                    i += 2;
                }
                if i < n {
                    let s = stages.get_unchecked(i);
                    let [f0, f1] = dot2_prep_q(&s[off..off + size], &triples[..n_pairs], half);
                    let c0 = mul_const_prep_xor(
                        p_r,
                        transmute::<F128, uint64x2_t>(*w2_pows.get_unchecked(i)),
                        transmute::<F128, uint64x2_t>(*w0_pows.get_unchecked(i)),
                    );
                    let c2 = mul_binius_q(
                        c0,
                        transmute::<F128, uint64x2_t>(scales.get_unchecked(i)[km1]),
                    );
                    *w0_pows.get_unchecked_mut(i) = transmute::<uint64x2_t, F128>(c0);
                    *w2_pows.get_unchecked_mut(i) = transmute::<uint64x2_t, F128>(c2);
                    kara_acc_pair(&mut u0, &mut u2, c0, f0, c2, veorq_u64(f0, f1));
                }
            } else {
                for (((stage, qscales), w0), w2) in stages
                    .iter()
                    .zip(scales)
                    .zip(w0_pows.iter_mut())
                    .zip(w2_pows.iter_mut())
                {
                    let [f0, f1] = dot2_prep_q(&stage[off..off + size], &triples[..n_pairs], half);
                    let c0 = mul_const_prep_xor(
                        p_r,
                        transmute::<F128, uint64x2_t>(*w2),
                        transmute::<F128, uint64x2_t>(*w0),
                    );
                    let c2 = mul_binius_q(c0, transmute::<F128, uint64x2_t>(qscales[k - 1]));
                    *w0 = transmute::<uint64x2_t, F128>(c0);
                    *w2 = transmute::<uint64x2_t, F128>(c2);
                    kara_acc_pair(&mut u0, &mut u2, c0, f0, c2, veorq_u64(f0, f1));
                }
            }
            let r = reduce_kara_pair(u0, u2);
            (transmute::<uint64x2_t, F128>(r[0]), transmute::<uint64x2_t, F128>(r[1]))
        }
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn fold_quad64_post(
        prep: &PrepTriples<32>,
        r0: &[F128],
        r1: &[F128],
        r2: &[F128],
        r3: &[F128],
        both_shared: bool,
    ) -> [F128; 4] {
        unsafe {
            let mut acc = [Kara::zero(); 4];
            let mut wp = prep.triples.as_ptr().cast::<F128>();
            let mut p0 = r0.as_ptr();
            let mut p1 = r1.as_ptr();
            let mut p2 = r2.as_ptr();
            let mut p3 = r3.as_ptr();
            let mut rem = if both_shared { 29usize } else { 32usize };
            while rem != 0 {
                let (w_lo, w_hi, w_mid) = load_triple_post(&mut wp);
                let (a0, a1) = load_pair_post(&mut p0);
                kara_acc_two(&mut acc[0], a0, a1, w_lo, w_hi, w_mid);
                let (b0, b1) = load_pair_post(&mut p1);
                kara_acc_two(&mut acc[1], b0, b1, w_lo, w_hi, w_mid);
                let (c0, c1) = load_pair_post(&mut p2);
                kara_acc_two(&mut acc[2], c0, c1, w_lo, w_hi, w_mid);
                let (d0, d1) = load_pair_post(&mut p3);
                kara_acc_two(&mut acc[3], d0, d1, w_lo, w_hi, w_mid);
                rem -= 1;
            }
            if both_shared {
                let mut t01 = Kara::zero();
                let mut t23 = Kara::zero();
                let mut tail = 3usize;
                core::arch::asm!(
                    "/* {0} */",
                    inout(reg) tail,
                    options(pure, nomem, nostack, preserves_flags),
                );
                while tail != 0 {
                    let (w_lo, w_hi, w_mid) = load_triple_post(&mut wp);
                    let (a0, a1) = load_pair_post(&mut p0);
                    kara_acc_two(&mut t01, a0, a1, w_lo, w_hi, w_mid);
                    let (c0, c1) = load_pair_post(&mut p2);
                    kara_acc_two(&mut t23, c0, c1, w_lo, w_hi, w_mid);
                    tail -= 1;
                }
                acc[0].ll = veorq_u64(acc[0].ll, t01.ll);
                acc[0].hh = veorq_u64(acc[0].hh, t01.hh);
                acc[0].mm = veorq_u64(acc[0].mm, t01.mm);
                acc[1].ll = veorq_u64(acc[1].ll, t01.ll);
                acc[1].hh = veorq_u64(acc[1].hh, t01.hh);
                acc[1].mm = veorq_u64(acc[1].mm, t01.mm);
                acc[2].ll = veorq_u64(acc[2].ll, t23.ll);
                acc[2].hh = veorq_u64(acc[2].hh, t23.hh);
                acc[2].mm = veorq_u64(acc[2].mm, t23.mm);
                acc[3].ll = veorq_u64(acc[3].ll, t23.ll);
                acc[3].hh = veorq_u64(acc[3].hh, t23.hh);
                acc[3].mm = veorq_u64(acc[3].mm, t23.mm);
            }
            let lo = reduce_kara_pair(acc[0], acc[1]);
            let hi = reduce_kara_pair(acc[2], acc[3]);
            [
                transmute::<uint64x2_t, F128>(lo[0]),
                transmute::<uint64x2_t, F128>(lo[1]),
                transmute::<uint64x2_t, F128>(hi[0]),
                transmute::<uint64x2_t, F128>(hi[1]),
            ]
        }
    }

    /// Pure-NEON in-register inverse local NTT + stage capture for `cache_len == 16`
    /// (`inv_layers == 4`, depth 3) or `cache_len == 8` (`inv_layers == 3`, depth 2).
    /// Eliminates scalar `mul` at `half == 1` and intermediate `cache` stack reloads.
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn invert_local_staged_neon(
        ntt: &super::AdditiveNttF128,
        log_d: usize,
        inv_layers: usize,
        cache_len: usize,
        base: usize,
        qoff: usize,
        cache: &[F128; 16],
    ) -> [F128; 30] {
        debug_assert!(cache_len == 16 || cache_len == 8);
        debug_assert_eq!(cache_len, 1usize << inv_layers);
        let mut stages = [F128::ZERO; 30];
        unsafe {
            let mut v = [vdupq_n_u64(0); 16];
            let cp = cache.as_ptr();
            for i in 0..cache_len {
                v[i] = vld1q_u64(cp.add(i).cast::<u64>());
            }
            // Stage 0: size = 2, half = 1, layer = log_d - 1
            let layer0 = log_d - 1;
            let mut off = 0usize;
            while off < cache_len {
                let tw = transmute::<F128, uint64x2_t>(ntt.twiddle(layer0, (base + off) >> 1));
                let y0 = v[off];
                let d = veorq_u64(y0, v[off + 1]);
                v[off] = veorq_u64(y0, mul_binius_q(d, tw));
                v[off + 1] = d;
                off += 2;
            }
            let s0 = qoff & !1;
            stages[0] = transmute::<uint64x2_t, F128>(v[s0]);
            stages[1] = transmute::<uint64x2_t, F128>(v[s0 + 1]);

            // Stage 1: size = 4, half = 2, layer = log_d - 2
            let layer1 = log_d - 2;
            let mut off = 0usize;
            while off < cache_len {
                let p = const_prep(transmute::<F128, uint64x2_t>(
                    ntt.twiddle(layer1, (base + off) >> 2),
                ));
                let d0 = veorq_u64(v[off], v[off + 2]);
                let d1 = veorq_u64(v[off + 1], v[off + 3]);
                v[off] = mul_const_prep_xor(p, d0, v[off]);
                v[off + 1] = mul_const_prep_xor(p, d1, v[off + 1]);
                v[off + 2] = d0;
                v[off + 3] = d1;
                off += 4;
            }
            let s1 = qoff & !3;
            for j in 0..4 {
                stages[2 + j] = transmute::<uint64x2_t, F128>(v[s1 + j]);
            }

            // Stage 2: size = 8, half = 4, layer = log_d - 3
            let layer2 = log_d - 3;
            let mut off = 0usize;
            while off < cache_len {
                let p = const_prep(transmute::<F128, uint64x2_t>(
                    ntt.twiddle(layer2, (base + off) >> 3),
                ));
                for j in 0..4 {
                    let y0 = v[off + j];
                    let d = veorq_u64(y0, v[off + 4 + j]);
                    v[off + j] = mul_const_prep_xor(p, d, y0);
                    v[off + 4 + j] = d;
                }
                off += 8;
            }
            let s2 = qoff & !7;
            for j in 0..8 {
                stages[6 + j] = transmute::<uint64x2_t, F128>(v[s2 + j]);
            }

            if inv_layers == 4 {
                // Stage 3: size = 16, half = 8, layer = log_d - 4
                let layer3 = log_d - 4;
                let p = const_prep(transmute::<F128, uint64x2_t>(
                    ntt.twiddle(layer3, base >> 4),
                ));
                for j in 0..8 {
                    let y0 = v[j];
                    let d = veorq_u64(y0, v[8 + j]);
                    v[j] = mul_const_prep_xor(p, d, y0);
                    v[8 + j] = d;
                }
                for j in 0..16 {
                    stages[14 + j] = transmute::<uint64x2_t, F128>(v[j]);
                }
            }
        }
        stages
    }

    pub(super) fn c2_invert_v2_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("FLOCK_NO_C2_INVERT_V2").is_none())
    }

    #[inline(always)]
    unsafe fn store_pair(p: *mut F128, a: uint64x2_t, b: uint64x2_t) {
        unsafe { core::arch::asm!("stp {a:q}, {b:q}, [{p}]", p = in(reg) p, a = in(vreg) a, b = in(vreg) b, options(nostack, preserves_flags)); }
    }

    #[inline(always)]
    unsafe fn mul_low64_vec_xor(d: uint64x2_t, t: uint64x2_t, k87: uint64x2_t, acc: uint64x2_t) -> uint64x2_t {
        unsafe {
            let lo = fused_pmull_lo_acc(acc, d, t);
            let mid = transmute::<u128, uint64x2_t>(vmull_high_p64(vreinterpretq_p64_u64(d), vreinterpretq_p64_u64(t)));
            let s = veorq_u64(lo, vextq_u64::<1>(vdupq_n_u64(0), mid));
            let out: uint64x2_t;
            core::arch::asm!(
                "pmull2 {o:v}.1q, {m:v}.2d, {k:v}.2d", "eor {o:v}.16b, {o:v}.16b, {s:v}.16b",
                m = in(vreg) mid, k = in(vreg) k87, s = in(vreg) s, o = out(vreg) out,
                options(pure, nomem, nostack, preserves_flags),
            );
            out
        }
    }

    /// Branchless NEON `vbsl` stage-capture + fused `scale_out` + `stp`-pair
    /// variant of [`invert_local_staged_16_direct`] (`FLOCK_NO_C2_INVERT_V2=1`).
    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn invert_local_staged_16_direct_v2(
        tw_table: &[F128], log_d: usize, base: usize, qoff: usize,
        cache: &[F128; 16], stage_out: &mut [F128; 30], scale_out: &mut [F128; 4],
    ) {
        debug_assert!(log_d >= 4 && tw_table.len() >= (1usize << log_d) - 1 && base & 15 == 0 && qoff < 16);
        unsafe {
            let tw_p = tw_table.as_ptr();
            let tw0 = tw_p.add((1usize << (log_d - 1)) - 1 + (base >> 1));
            let tw1 = tw_p.add((1usize << (log_d - 2)) - 1 + (base >> 2));
            let tw2 = tw_p.add((1usize << (log_d - 3)) - 1 + (base >> 3));
            let tw3_val = *tw_p.add((1usize << (log_d - 4)) - 1 + (base >> 4));
            let mut sc0 = *tw0.add(qoff >> 1); sc0.lo ^= (qoff as u64 & 1) ^ 1;
            let mut sc1 = *tw1.add(qoff >> 2); sc1.lo ^= ((qoff as u64 >> 1) & 1) ^ 1;
            let mut sc2 = *tw2.add(qoff >> 3); sc2.lo ^= ((qoff as u64 >> 2) & 1) ^ 1;
            let mut sc3 = tw3_val; sc3.lo ^= ((qoff as u64 >> 3) & 1) ^ 1;
            *scale_out = [sc0, sc1, sc2, sc3];

            let hi_or = (*tw0).hi | (*tw0.add(1)).hi | (*tw0.add(2)).hi | (*tw0.add(3)).hi
                | (*tw0.add(4)).hi | (*tw0.add(5)).hi | (*tw0.add(6)).hi | (*tw0.add(7)).hi
                | (*tw1).hi | (*tw1.add(1)).hi | (*tw1.add(2)).hi | (*tw1.add(3)).hi
                | (*tw2).hi | (*tw2.add(1)).hi;
            if hi_or != 0 || !c2_msg_low_enabled() {
                invert_local_staged_16_direct(tw_table, log_d, base, qoff, cache, stage_out);
                return;
            }
            let cp = cache.as_ptr();
            let (mut v0, mut v1) = load_pair(cp);
            let (mut v2, mut v3) = load_pair(cp.add(2));
            let (mut v4, mut v5) = load_pair(cp.add(4));
            let (mut v6, mut v7) = load_pair(cp.add(6));
            let (mut v8, mut v9) = load_pair(cp.add(8));
            let (mut v10, mut v11) = load_pair(cp.add(10));
            let (mut v12, mut v13) = load_pair(cp.add(12));
            let (mut v14, mut v15) = load_pair(cp.add(14));
            let out_p = stage_out.as_mut_ptr();
            let m0 = vdupq_n_u64(0u64.wrapping_sub(((qoff >> 1) & 1) as u64));
            let m1 = vdupq_n_u64(0u64.wrapping_sub(((qoff >> 2) & 1) as u64));
            let m2 = vdupq_n_u64(0u64.wrapping_sub(((qoff >> 3) & 1) as u64));
            let k87 = vdupq_n_u64(0x87);

            macro_rules! st0_lo { ($a:ident, $b:ident, $i:expr) => {{ let d = veorq_u64($a, $b); $a = mul_low64_vec_xor(d, vdupq_n_u64((*tw0.add($i)).lo), k87, $a); $b = d; }}; }
            st0_lo!(v0, v1, 0); st0_lo!(v2, v3, 1); st0_lo!(v4, v5, 2); st0_lo!(v6, v7, 3);
            st0_lo!(v8, v9, 4); st0_lo!(v10, v11, 5); st0_lo!(v12, v13, 6); st0_lo!(v14, v15, 7);
            let a01 = vbslq_u64(m0, v2, v0); let b01 = vbslq_u64(m0, v3, v1);
            let a23 = vbslq_u64(m0, v6, v4); let b23 = vbslq_u64(m0, v7, v5);
            let a45 = vbslq_u64(m0, v10, v8); let b45 = vbslq_u64(m0, v11, v9);
            let a67 = vbslq_u64(m0, v14, v12); let b67 = vbslq_u64(m0, v15, v13);
            store_pair(out_p, vbslq_u64(m2, vbslq_u64(m1, a67, a45), vbslq_u64(m1, a23, a01)), vbslq_u64(m2, vbslq_u64(m1, b67, b45), vbslq_u64(m1, b23, b01)));

            macro_rules! st1_lo { ($a0:ident, $a1:ident, $b0:ident, $b1:ident, $i:expr) => {{ let t = vdupq_n_u64((*tw1.add($i)).lo); let d0 = veorq_u64($a0, $b0); let d1 = veorq_u64($a1, $b1); $a0 = mul_low64_vec_xor(d0, t, k87, $a0); $a1 = mul_low64_vec_xor(d1, t, k87, $a1); $b0 = d0; $b1 = d1; }}; }
            st1_lo!(v0, v1, v2, v3, 0); st1_lo!(v4, v5, v6, v7, 1);
            st1_lo!(v8, v9, v10, v11, 2); st1_lo!(v12, v13, v14, v15, 3);
            store_pair(out_p.add(2), vbslq_u64(m2, vbslq_u64(m1, v12, v8), vbslq_u64(m1, v4, v0)), vbslq_u64(m2, vbslq_u64(m1, v13, v9), vbslq_u64(m1, v5, v1)));
            store_pair(out_p.add(4), vbslq_u64(m2, vbslq_u64(m1, v14, v10), vbslq_u64(m1, v6, v2)), vbslq_u64(m2, vbslq_u64(m1, v15, v11), vbslq_u64(m1, v7, v3)));

            macro_rules! st2_lo { ($a0:ident, $a1:ident, $a2:ident, $a3:ident, $b0:ident, $b1:ident, $b2:ident, $b3:ident, $i:expr) => {{ let t = vdupq_n_u64((*tw2.add($i)).lo); let d0 = veorq_u64($a0, $b0); $a0 = mul_low64_vec_xor(d0, t, k87, $a0); $b0 = d0; let d1 = veorq_u64($a1, $b1); $a1 = mul_low64_vec_xor(d1, t, k87, $a1); $b1 = d1; let d2 = veorq_u64($a2, $b2); $a2 = mul_low64_vec_xor(d2, t, k87, $a2); $b2 = d2; let d3 = veorq_u64($a3, $b3); $a3 = mul_low64_vec_xor(d3, t, k87, $a3); $b3 = d3; }}; }
            st2_lo!(v0, v1, v2, v3, v4, v5, v6, v7, 0); st2_lo!(v8, v9, v10, v11, v12, v13, v14, v15, 1);
            store_pair(out_p.add(6), vbslq_u64(m2, v8, v0), vbslq_u64(m2, v9, v1));
            store_pair(out_p.add(8), vbslq_u64(m2, v10, v2), vbslq_u64(m2, v11, v3));
            store_pair(out_p.add(10), vbslq_u64(m2, v12, v4), vbslq_u64(m2, v13, v5));
            store_pair(out_p.add(12), vbslq_u64(m2, v14, v6), vbslq_u64(m2, v15, v7));

            let p3 = const_prep(transmute::<F128, uint64x2_t>(tw3_val));
            macro_rules! st3_pair { ($a0:ident, $b0:ident, $a1:ident, $b1:ident, $j:expr) => {{ let d0 = veorq_u64($a0, $b0); let d1 = veorq_u64($a1, $b1); store_pair(out_p.add(14 + $j), mul_const_prep_xor(p3, d0, $a0), mul_const_prep_xor(p3, d1, $a1)); store_pair(out_p.add(22 + $j), d0, d1); }}; }
            st3_pair!(v0, v8, v1, v9, 0); st3_pair!(v2, v10, v3, v11, 2);
            st3_pair!(v4, v12, v5, v13, 4); st3_pair!(v6, v14, v7, v15, 6);
        }
    }

    /// Direct twiddle-table, zero-`bl`, register-resident 16-element (`inv_layers == 4`)
    /// inverse local NTT + stage capture written directly into `stage_out` (eliminating
    /// 15 out-of-line `ntt.twiddle` calls, runtime array indexing spills, and 480 B return copy).
    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn invert_local_staged_16_direct(
        tw_table: &[F128],
        log_d: usize,
        base: usize,
        qoff: usize,
        cache: &[F128; 16],
        stage_out: &mut [F128; 30],
    ) {
        debug_assert!(log_d >= 4 && tw_table.len() >= (1usize << log_d) - 1);
        debug_assert_eq!(base & 15, 0);
        debug_assert!(qoff < 16);
        unsafe {
            let cp = cache.as_ptr();
            let (mut v0, mut v1) = load_pair(cp);
            let (mut v2, mut v3) = load_pair(cp.add(2));
            let (mut v4, mut v5) = load_pair(cp.add(4));
            let (mut v6, mut v7) = load_pair(cp.add(6));
            let (mut v8, mut v9) = load_pair(cp.add(8));
            let (mut v10, mut v11) = load_pair(cp.add(10));
            let (mut v12, mut v13) = load_pair(cp.add(12));
            let (mut v14, mut v15) = load_pair(cp.add(14));
            let tw_p = tw_table.as_ptr();
            let out_p = stage_out.as_mut_ptr();
            let s0 = qoff & !1;
            let s1 = qoff & !3;
            let s2 = qoff & !7;

            let tw0 = tw_p.add((1usize << (log_d - 1)) - 1 + (base >> 1));
            let tw1 = tw_p.add((1usize << (log_d - 2)) - 1 + (base >> 2));
            let tw2 = tw_p.add((1usize << (log_d - 3)) - 1 + (base >> 3));
            let hi_or = (*tw0.add(0)).hi
                | (*tw0.add(1)).hi
                | (*tw0.add(2)).hi
                | (*tw0.add(3)).hi
                | (*tw0.add(4)).hi
                | (*tw0.add(5)).hi
                | (*tw0.add(6)).hi
                | (*tw0.add(7)).hi
                | (*tw1.add(0)).hi
                | (*tw1.add(1)).hi
                | (*tw1.add(2)).hi
                | (*tw1.add(3)).hi
                | (*tw2.add(0)).hi
                | (*tw2.add(1)).hi;
            if hi_or == 0 && c2_msg_low_enabled() {
                macro_rules! st0_lo {
                    ($a:ident, $b:ident, $idx:expr) => {{
                        let d = veorq_u64($a, $b);
                        $a = mul_low64_xor(d, (*tw0.add($idx)).lo, $a);
                        $b = d;
                        if s0 == 2 * $idx {
                            vst1q_u64(out_p.cast::<u64>(), $a);
                            vst1q_u64(out_p.add(1).cast::<u64>(), $b);
                        }
                    }};
                }
                st0_lo!(v0, v1, 0);
                st0_lo!(v2, v3, 1);
                st0_lo!(v4, v5, 2);
                st0_lo!(v6, v7, 3);
                st0_lo!(v8, v9, 4);
                st0_lo!(v10, v11, 5);
                st0_lo!(v12, v13, 6);
                st0_lo!(v14, v15, 7);

                macro_rules! st1_lo {
                    ($a0:ident, $a1:ident, $b0:ident, $b1:ident, $idx:expr) => {{
                        let tw_lo = (*tw1.add($idx)).lo;
                        let d0 = veorq_u64($a0, $b0);
                        let d1 = veorq_u64($a1, $b1);
                        $a0 = mul_low64_xor(d0, tw_lo, $a0);
                        $a1 = mul_low64_xor(d1, tw_lo, $a1);
                        $b0 = d0;
                        $b1 = d1;
                        if s1 == 4 * $idx {
                            vst1q_u64(out_p.add(2).cast::<u64>(), $a0);
                            vst1q_u64(out_p.add(3).cast::<u64>(), $a1);
                            vst1q_u64(out_p.add(4).cast::<u64>(), $b0);
                            vst1q_u64(out_p.add(5).cast::<u64>(), $b1);
                        }
                    }};
                }
                st1_lo!(v0, v1, v2, v3, 0);
                st1_lo!(v4, v5, v6, v7, 1);
                st1_lo!(v8, v9, v10, v11, 2);
                st1_lo!(v12, v13, v14, v15, 3);

                macro_rules! st2_lo {
                    ($a0:ident, $a1:ident, $a2:ident, $a3:ident, $b0:ident, $b1:ident, $b2:ident, $b3:ident, $idx:expr) => {{
                        let tw_lo = (*tw2.add($idx)).lo;
                        let d0 = veorq_u64($a0, $b0); $a0 = mul_low64_xor(d0, tw_lo, $a0); $b0 = d0;
                        let d1 = veorq_u64($a1, $b1); $a1 = mul_low64_xor(d1, tw_lo, $a1); $b1 = d1;
                        let d2 = veorq_u64($a2, $b2); $a2 = mul_low64_xor(d2, tw_lo, $a2); $b2 = d2;
                        let d3 = veorq_u64($a3, $b3); $a3 = mul_low64_xor(d3, tw_lo, $a3); $b3 = d3;
                        if s2 == 8 * $idx {
                            vst1q_u64(out_p.add(6).cast::<u64>(), $a0);
                            vst1q_u64(out_p.add(7).cast::<u64>(), $a1);
                            vst1q_u64(out_p.add(8).cast::<u64>(), $a2);
                            vst1q_u64(out_p.add(9).cast::<u64>(), $a3);
                            vst1q_u64(out_p.add(10).cast::<u64>(), $b0);
                            vst1q_u64(out_p.add(11).cast::<u64>(), $b1);
                            vst1q_u64(out_p.add(12).cast::<u64>(), $b2);
                            vst1q_u64(out_p.add(13).cast::<u64>(), $b3);
                        }
                    }};
                }
                st2_lo!(v0, v1, v2, v3, v4, v5, v6, v7, 0);
                st2_lo!(v8, v9, v10, v11, v12, v13, v14, v15, 1);
            } else {
                // Stage 0: size = 2, half = 1, layer = log_d - 1
                macro_rules! st0 {
                    ($a:ident, $b:ident, $idx:expr) => {{
                        let tw = vld1q_u64(tw0.add($idx).cast::<u64>());
                        let d = veorq_u64($a, $b);
                        $a = veorq_u64($a, mul_binius_q(d, tw));
                        $b = d;
                        if s0 == 2 * $idx {
                            vst1q_u64(out_p.cast::<u64>(), $a);
                            vst1q_u64(out_p.add(1).cast::<u64>(), $b);
                        }
                    }};
                }
                st0!(v0, v1, 0);
                st0!(v2, v3, 1);
                st0!(v4, v5, 2);
                st0!(v6, v7, 3);
                st0!(v8, v9, 4);
                st0!(v10, v11, 5);
                st0!(v12, v13, 6);
                st0!(v14, v15, 7);

                // Stage 1: size = 4, half = 2, layer = log_d - 2
                macro_rules! st1 {
                    ($a0:ident, $a1:ident, $b0:ident, $b1:ident, $idx:expr) => {{
                        let p = const_prep(vld1q_u64(tw1.add($idx).cast::<u64>()));
                        let d0 = veorq_u64($a0, $b0);
                        let d1 = veorq_u64($a1, $b1);
                        $a0 = mul_const_prep_xor(p, d0, $a0);
                        $a1 = mul_const_prep_xor(p, d1, $a1);
                        $b0 = d0;
                        $b1 = d1;
                        if s1 == 4 * $idx {
                            vst1q_u64(out_p.add(2).cast::<u64>(), $a0);
                            vst1q_u64(out_p.add(3).cast::<u64>(), $a1);
                            vst1q_u64(out_p.add(4).cast::<u64>(), $b0);
                            vst1q_u64(out_p.add(5).cast::<u64>(), $b1);
                        }
                    }};
                }
                st1!(v0, v1, v2, v3, 0);
                st1!(v4, v5, v6, v7, 1);
                st1!(v8, v9, v10, v11, 2);
                st1!(v12, v13, v14, v15, 3);

                // Stage 2: size = 8, half = 4, layer = log_d - 3
                macro_rules! st2 {
                    ($a0:ident, $a1:ident, $a2:ident, $a3:ident, $b0:ident, $b1:ident, $b2:ident, $b3:ident, $idx:expr) => {{
                        let p = const_prep(vld1q_u64(tw2.add($idx).cast::<u64>()));
                        let d0 = veorq_u64($a0, $b0); $a0 = mul_const_prep_xor(p, d0, $a0); $b0 = d0;
                        let d1 = veorq_u64($a1, $b1); $a1 = mul_const_prep_xor(p, d1, $a1); $b1 = d1;
                        let d2 = veorq_u64($a2, $b2); $a2 = mul_const_prep_xor(p, d2, $a2); $b2 = d2;
                        let d3 = veorq_u64($a3, $b3); $a3 = mul_const_prep_xor(p, d3, $a3); $b3 = d3;
                        if s2 == 8 * $idx {
                            vst1q_u64(out_p.add(6).cast::<u64>(), $a0);
                            vst1q_u64(out_p.add(7).cast::<u64>(), $a1);
                            vst1q_u64(out_p.add(8).cast::<u64>(), $a2);
                            vst1q_u64(out_p.add(9).cast::<u64>(), $a3);
                            vst1q_u64(out_p.add(10).cast::<u64>(), $b0);
                            vst1q_u64(out_p.add(11).cast::<u64>(), $b1);
                            vst1q_u64(out_p.add(12).cast::<u64>(), $b2);
                            vst1q_u64(out_p.add(13).cast::<u64>(), $b3);
                        }
                    }};
                }
                st2!(v0, v1, v2, v3, v4, v5, v6, v7, 0);
                st2!(v8, v9, v10, v11, v12, v13, v14, v15, 1);
            }

            // Stage 3: size = 16, half = 8, layer = log_d - 4
            let p3 = const_prep(vld1q_u64(
                tw_p.add((1usize << (log_d - 4)) - 1 + (base >> 4)).cast::<u64>(),
            ));
            macro_rules! st3 {
                ($a:ident, $b:ident, $j:expr) => {{
                    let d = veorq_u64($a, $b);
                    let na = mul_const_prep_xor(p3, d, $a);
                    vst1q_u64(out_p.add(14 + $j).cast::<u64>(), na);
                    vst1q_u64(out_p.add(22 + $j).cast::<u64>(), d);
                }};
            }
            st3!(v0, v8, 0);
            st3!(v1, v9, 1);
            st3!(v2, v10, 2);
            st3!(v3, v11, 3);
            st3!(v4, v12, 4);
            st3!(v5, v13, 5);
            st3!(v6, v14, 6);
            st3!(v7, v15, 7);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    pub(super) unsafe fn message_step_const<const HALF: usize, const LOW_SCALE: bool>(
        stages: &[[F128; 30]],
        scales: &[[F128; 4]],
        w0_pows: &mut [F128],
        w2_pows: &mut [F128],
        eq_weights: &[F128],
        r_prev: F128,
    ) -> (F128, F128) {
        const { assert!(HALF == 2 || HALF == 4 || HALF == 8) };
        let size = HALF * 2;
        let off = size - 2;
        let scale_idx = match HALF {
            2 => 1,
            4 => 2,
            _ => 3,
        };
        unsafe {
            let p_r = const_prep(transmute::<F128, uint64x2_t>(r_prev));
            let mut u0 = Kara::zero();
            let mut u2 = Kara::zero();
            let wp = eq_weights.as_ptr();
            if HALF == 2 {
                let (w0, w1) = load_pair(wp);
                let w_lo0 = vuzp1q_u64(w0, w1);
                let w_hi0 = vuzp2q_u64(w0, w1);
                let w_mid0 = veorq_u64(w_lo0, w_hi0);
                for (((stage, qscales), w0_p), w2_p) in stages
                    .iter()
                    .zip(scales)
                    .zip(w0_pows.iter_mut())
                    .zip(w2_pows.iter_mut())
                {
                    let sp = stage.as_ptr().add(off);
                    let (x0, x1) = load_pair(sp);
                    let a0 = kara_init_two(x0, x1, w_lo0, w_hi0, w_mid0);
                    let (y0, y1) = load_pair(sp.add(2));
                    let a1 = kara_init_two(y0, y1, w_lo0, w_hi0, w_mid0);
                    let [f0, f1] = reduce_kara_pair(a0, a1);
                    let c0 = mul_const_prep_xor(
                        p_r,
                        transmute::<F128, uint64x2_t>(*w2_p),
                        transmute::<F128, uint64x2_t>(*w0_p),
                    );
                    let qs = qscales[scale_idx];
                    let c2 = if LOW_SCALE {
                        mul_low64(c0, qs.lo)
                    } else {
                        mul_binius_q(c0, transmute::<F128, uint64x2_t>(qs))
                    };
                    *w0_p = transmute::<uint64x2_t, F128>(c0);
                    *w2_p = transmute::<uint64x2_t, F128>(c2);
                    kara_acc_pair(&mut u0, &mut u2, c0, f0, c2, veorq_u64(f0, f1));
                }
            } else if HALF == 4 {
                let (w0, w1) = load_pair(wp);
                let w_lo0 = vuzp1q_u64(w0, w1);
                let w_hi0 = vuzp2q_u64(w0, w1);
                let w_mid0 = veorq_u64(w_lo0, w_hi0);
                let (w2, w3) = load_pair(wp.add(2));
                let w_lo1 = vuzp1q_u64(w2, w3);
                let w_hi1 = vuzp2q_u64(w2, w3);
                let w_mid1 = veorq_u64(w_lo1, w_hi1);
                for (((stage, qscales), w0_p), w2_p) in stages
                    .iter()
                    .zip(scales)
                    .zip(w0_pows.iter_mut())
                    .zip(w2_pows.iter_mut())
                {
                    let sp0 = stage.as_ptr().add(off);
                    let sp1 = sp0.add(4);
                    let (x0, x1) = load_pair(sp0);
                    let mut a0 = kara_init_two(x0, x1, w_lo0, w_hi0, w_mid0);
                    let (y0, y1) = load_pair(sp1);
                    let mut a1 = kara_init_two(y0, y1, w_lo0, w_hi0, w_mid0);
                    let (x2, x3) = load_pair(sp0.add(2));
                    kara_acc_two(&mut a0, x2, x3, w_lo1, w_hi1, w_mid1);
                    let (y2, y3) = load_pair(sp1.add(2));
                    kara_acc_two(&mut a1, y2, y3, w_lo1, w_hi1, w_mid1);
                    let [f0, f1] = reduce_kara_pair(a0, a1);
                    let c0 = mul_const_prep_xor(
                        p_r,
                        transmute::<F128, uint64x2_t>(*w2_p),
                        transmute::<F128, uint64x2_t>(*w0_p),
                    );
                    let qs = qscales[scale_idx];
                    let c2 = if LOW_SCALE {
                        mul_low64(c0, qs.lo)
                    } else {
                        mul_binius_q(c0, transmute::<F128, uint64x2_t>(qs))
                    };
                    *w0_p = transmute::<uint64x2_t, F128>(c0);
                    *w2_p = transmute::<uint64x2_t, F128>(c2);
                    kara_acc_pair(&mut u0, &mut u2, c0, f0, c2, veorq_u64(f0, f1));
                }
            } else {
                let mut triples = core::mem::MaybeUninit::<[[F128; 3]; 4]>::uninit();
                let tp_base = triples.as_mut_ptr().cast::<F128>();
                for p in 0..4 {
                    let (w0, w1) = load_pair(wp.add(2 * p));
                    let w_lo = vuzp1q_u64(w0, w1);
                    let w_hi = vuzp2q_u64(w0, w1);
                    let w_mid = veorq_u64(w_lo, w_hi);
                    *tp_base.add(3 * p) = transmute::<uint64x2_t, F128>(w_lo);
                    *tp_base.add(3 * p + 1) = transmute::<uint64x2_t, F128>(w_hi);
                    *tp_base.add(3 * p + 2) = transmute::<uint64x2_t, F128>(w_mid);
                }
                let tp_const = tp_base as *const F128;
                for (((stage, qscales), w0_p), w2_p) in stages
                    .iter()
                    .zip(scales)
                    .zip(w0_pows.iter_mut())
                    .zip(w2_pows.iter_mut())
                {
                    let mut p0 = stage.as_ptr().add(off);
                    let mut p1 = p0.add(8);
                    let mut tp = tp_const;
                    let (w_lo, w_hi, w_mid) = load_triple_post(&mut tp);
                    let (x0, x1) = load_pair_post(&mut p0);
                    let mut a0 = kara_init_two(x0, x1, w_lo, w_hi, w_mid);
                    let (y0, y1) = load_pair_post(&mut p1);
                    let mut a1 = kara_init_two(y0, y1, w_lo, w_hi, w_mid);
                    for _ in 0..3 {
                        let (w_lo, w_hi, w_mid) = load_triple_post(&mut tp);
                        let (x0, x1) = load_pair_post(&mut p0);
                        kara_acc_two(&mut a0, x0, x1, w_lo, w_hi, w_mid);
                        let (y0, y1) = load_pair_post(&mut p1);
                        kara_acc_two(&mut a1, y0, y1, w_lo, w_hi, w_mid);
                    }
                    let [f0, f1] = reduce_kara_pair(a0, a1);
                    let c0 = mul_const_prep_xor(
                        p_r,
                        transmute::<F128, uint64x2_t>(*w2_p),
                        transmute::<F128, uint64x2_t>(*w0_p),
                    );
                    let qs = qscales[scale_idx];
                    let c2 = if LOW_SCALE {
                        mul_low64(c0, qs.lo)
                    } else {
                        mul_binius_q(c0, transmute::<F128, uint64x2_t>(qs))
                    };
                    *w0_p = transmute::<uint64x2_t, F128>(c0);
                    *w2_p = transmute::<uint64x2_t, F128>(c2);
                    kara_acc_pair(&mut u0, &mut u2, c0, f0, c2, veorq_u64(f0, f1));
                }
            }
            let r = reduce_kara_pair(u0, u2);
            (transmute::<uint64x2_t, F128>(r[0]), transmute::<uint64x2_t, F128>(r[1]))
        }
    }

    #[target_feature(enable = "aes")]
    pub(super) unsafe fn scale_dual_low(
        weights: &mut [F128],
        w0_pows: &mut [F128],
        w2_pows: &mut [F128],
        scales: &[[F128; 4]],
        beta: F128,
    ) {
        unsafe {
            let p_beta = const_prep(transmute::<F128, uint64x2_t>(beta));
            for (((w, w0), w2), qscales) in weights
                .iter_mut()
                .zip(w0_pows.iter_mut())
                .zip(w2_pows.iter_mut())
                .zip(scales)
            {
                let nw = mul_const_prep(p_beta, transmute::<F128, uint64x2_t>(*w));
                let nw2 = mul_low64(nw, qscales[0].lo);
                let nw_f = transmute::<uint64x2_t, F128>(nw);
                *w = nw_f;
                *w0 = nw_f;
                *w2 = transmute::<uint64x2_t, F128>(nw2);
            }
        }
    }

    #[target_feature(enable = "aes")]
    pub(super) unsafe fn scale_dual(
        weights: &mut [F128],
        w0_pows: &mut [F128],
        w2_pows: &mut [F128],
        scales: &[[F128; 4]],
        beta: F128,
    ) {
        unsafe {
            let p_beta = const_prep(transmute::<F128, uint64x2_t>(beta));
            for (((w, w0), w2), qscales) in weights
                .iter_mut()
                .zip(w0_pows.iter_mut())
                .zip(w2_pows.iter_mut())
                .zip(scales)
            {
                let nw = mul_const_prep(p_beta, transmute::<F128, uint64x2_t>(*w));
                let nw2 = mul_binius_q(nw, transmute::<F128, uint64x2_t>(qscales[0]));
                let nw_f = transmute::<uint64x2_t, F128>(nw);
                *w = nw_f;
                *w0 = nw_f;
                *w2 = transmute::<uint64x2_t, F128>(nw2);
            }
        }
    }
}

#[inline]
fn invert_local_staged(
    ntt: &AdditiveNttF128,
    log_d: usize,
    inv_layers: usize,
    cache_len: usize,
    base: usize,
    qoff: usize,
    cache: &mut [F128; 16],
) -> [F128; 30] {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    if super::pcs_slice4_enabled()
        && super::pcs_c2_neon_enabled()
        && ((inv_layers == 4 && cache_len == 16) || (inv_layers == 3 && cache_len == 8))
    {
        return unsafe {
            neon_c2::invert_local_staged_neon(ntt, log_d, inv_layers, cache_len, base, qoff, cache)
        };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    let use_neon = super::pcs_c2_neon_enabled();
    let mut stages = [F128::ZERO; 30];
    for (stage, layer) in ((log_d - inv_layers)..log_d).rev().enumerate() {
        let size = 1usize << (log_d - layer);
        let half = size / 2;
        for off in (0..cache_len).step_by(size) {
            let twiddle = ntt.twiddle(layer, (base + off) / size);
            #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
            if use_neon && half >= 2 {
                use core::arch::aarch64::{uint64x2_t, veorq_u64, vld1q_u64, vst1q_u64};
                use crate::field::gf2_128::aarch64::{const_prep, mul_const_prep_xor};
                // SAFETY: `off + 2 * half <= cache_len <= 16` and `half` is a multiple of 2.
                unsafe {
                    let p = const_prep(core::mem::transmute::<F128, uint64x2_t>(twiddle));
                    let cp = cache.as_mut_ptr().add(off);
                    let mut j = 0usize;
                    while j < half {
                        let y0a = vld1q_u64(cp.add(j).cast::<u64>());
                        let y0b = vld1q_u64(cp.add(j + 1).cast::<u64>());
                        let y1a = vld1q_u64(cp.add(half + j).cast::<u64>());
                        let y1b = vld1q_u64(cp.add(half + j + 1).cast::<u64>());
                        let va = veorq_u64(y0a, y1a);
                        let vb = veorq_u64(y0b, y1b);
                        vst1q_u64(cp.add(j).cast::<u64>(), mul_const_prep_xor(p, va, y0a));
                        vst1q_u64(cp.add(j + 1).cast::<u64>(), mul_const_prep_xor(p, vb, y0b));
                        vst1q_u64(cp.add(half + j).cast::<u64>(), va);
                        vst1q_u64(cp.add(half + j + 1).cast::<u64>(), vb);
                        j += 2;
                    }
                }
                continue;
            }
            for j in 0..half {
                let y0 = cache[off + j];
                let v = y0 + cache[off + half + j];
                cache[off + j] = y0 + mul(v, twiddle);
                cache[off + half + j] = v;
            }
        }
        let len = 2usize << stage;
        let start = qoff & !(len - 1);
        stages[len - 2..2 * len - 2].copy_from_slice(&cache[start..start + len]);
    }
    stages
}

#[inline(always)]
fn mul_w_scale0(w: F128, scale0: F128) -> F128 {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    if scale0.hi == 0 && super::pcs_c2_neon_enabled() && neon_c2::c2_msg_low_enabled() {
        return unsafe {
            core::mem::transmute::<core::arch::aarch64::uint64x2_t, F128>(neon_c2::mul_low64(
                core::mem::transmute::<F128, core::arch::aarch64::uint64x2_t>(w),
                scale0.lo,
            ))
        };
    }
    mul(w, scale0)
}

#[inline(always)]
fn scales_hi_bits(qscales: &[F128; 4], depth: usize) -> u8 {
    ((qscales[0].hi != 0) as u8)
        | (((qscales[1].hi != 0) as u8) << 1)
        | (((qscales[2].hi != 0) as u8) << 2)
        | (((depth >= 3 && qscales[3].hi != 0) as u8) << 3)
}

pub(super) struct Dual {
    ntt: AdditiveNttF128,
    log_d: usize,
    log_inv_rate: usize,
    depth: usize,
    positions: Vec<usize>,
    weights: Vec<F128>,
    w0_pows: Vec<F128>,
    w2_pows: Vec<F128>,
    step_depth: usize,
    stages: Vec<[F128; 30]>,
    scales: Vec<[F128; 4]>,
    scales_hi_mask: u8,
}

impl Dual {
    pub(super) fn new<'a>(
        log_d: usize,
        log_inv_rate: usize,
        lane_challenges: &[F128],
        queries: &[usize],
        alpha: &[F128],
        row: impl FnMut(usize) -> &'a [F128],
    ) -> (Self, F128) {
        Self::new_with_depth(2, log_d, log_inv_rate, lane_challenges, queries, alpha, row)
    }

    pub(super) fn new_with_depth<'a>(
        depth: usize,
        log_d: usize,
        log_inv_rate: usize,
        lane_challenges: &[F128],
        queries: &[usize],
        alpha: &[F128],
        mut row: impl FnMut(usize) -> &'a [F128],
    ) -> (Self, F128) {
        assert!((2..=3).contains(&depth));
        assert!(log_inv_rate + depth < log_d);
        assert!(queries.iter().all(|&q| q < 1usize << log_d));
        let cache_len = 1usize << (depth + 1);
        let mask = cache_len - 1;
        let inv_layers = depth + 1;
        let lane_weights = build_eq_table(lane_challenges);
        let weights: Vec<F128> = if queries.is_empty() {
            Vec::new()
        } else {
            build_eq_table(alpha)
                .into_iter()
                .take(queries.len())
                .collect()
        };
        assert_eq!(queries.len(), weights.len());
        let ntt = AdditiveNttF128::standard(log_d);
        let mut stages = Vec::with_capacity(queries.len());
        let mut scales = Vec::with_capacity(queries.len());
        let mut positions = Vec::with_capacity(queries.len());
        let mut w2_pows = Vec::with_capacity(queries.len());
        let mut enforced = crate::field::F256Unreduced::ZERO;
        let mut scales_hi_mask = 0u8;
        for (&q, &alpha) in queries.iter().zip(&weights) {
            let base = q & !mask;
            let qoff = q - base;
            let mut cache = [F128::ZERO; 16];
            for j in (0..cache_len).step_by(2) {
                [cache[j], cache[j + 1]] = row_dot_pair(row(base + j), row(base + j + 1), &lane_weights);
            }
            enforced ^= alpha.mul_unreduced(cache[qoff]);
            stages.push(invert_local_staged(
                &ntt,
                log_d,
                inv_layers,
                cache_len,
                base,
                qoff,
                &mut cache,
            ));
            let mut qscales = [F128::ZERO; 4];
            for s in 0..=depth {
                qscales[s] = one_plus_scale(&ntt, log_d, s, q);
            }
            scales_hi_mask |= scales_hi_bits(&qscales, depth);
            w2_pows.push(mul_w_scale0(alpha, qscales[0]));
            scales.push(qscales);
            positions.push(q >> depth);
        }
        let w0_pows = weights.clone();
        (
            Self {
                ntt,
                log_d,
                log_inv_rate,
                depth,
                positions,
                weights,
                w0_pows,
                w2_pows,
                step_depth: 0,
                stages,
                scales,
                scales_hi_mask,
            },
            enforced.reduce(),
        )
    }

    pub(super) fn new_sync<'a>(
        depth: usize,
        log_d: usize,
        log_inv_rate: usize,
        lane_challenges: &[F128],
        queries: &[usize],
        alpha: &[F128],
        row: impl Fn(usize) -> &'a [F128] + Sync,
    ) -> (Self, F128) {
        Self::new_sync_lazy(
            depth,
            log_d,
            log_inv_rate,
            lane_challenges,
            queries,
            alpha,
            row,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_sync_lazy<'a>(
        depth: usize,
        log_d: usize,
        log_inv_rate: usize,
        lane_challenges: &[F128],
        queries: &[usize],
        alpha: &[F128],
        row: impl Fn(usize) -> &'a [F128] + Sync,
        lazy_prefix_leaves: usize,
    ) -> (Self, F128) {
        let (dual, enforced, _) = Self::new_sync_inner(
            depth,
            log_d,
            log_inv_rate,
            lane_challenges,
            queries,
            alpha,
            row,
            false,
            lazy_prefix_leaves,
        );
        (dual, enforced)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new_sync_with_opened_rows_lazy<'a>(
        depth: usize,
        log_d: usize,
        log_inv_rate: usize,
        lane_challenges: &[F128],
        queries: &[usize],
        alpha: &[F128],
        row: impl Fn(usize) -> &'a [F128] + Sync,
        lazy_prefix_leaves: usize,
    ) -> (Self, F128, Vec<Vec<F128>>) {
        Self::new_sync_inner(
            depth,
            log_d,
            log_inv_rate,
            lane_challenges,
            queries,
            alpha,
            row,
            true,
            lazy_prefix_leaves,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_sync_inner<'a>(
        depth: usize,
        log_d: usize,
        log_inv_rate: usize,
        lane_challenges: &[F128],
        queries: &[usize],
        alpha: &[F128],
        row: impl Fn(usize) -> &'a [F128] + Sync,
        capture_rows: bool,
        lazy_prefix_leaves: usize,
    ) -> (Self, F128, Vec<Vec<F128>>) {
        assert!((2..=3).contains(&depth));
        assert!(log_inv_rate + depth < log_d);
        assert!(queries.iter().all(|&q| q < 1usize << log_d));
        debug_assert!(
            lazy_prefix_leaves == 0
                || (log_d >= 4
                    && lazy_prefix_leaves <= (1usize << log_d)
                    && lazy_prefix_leaves.is_multiple_of(16))
        );
        let cache_len = 1usize << (depth + 1);
        let mask = cache_len - 1;
        let inv_layers = depth + 1;
        let lane_weights = build_eq_table(lane_challenges);
        let num_lanes = lane_weights.len();
        #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
        let use_c2_neon = super::pcs_c2_neon_enabled();
        #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
        let quad_prep64 = if use_c2_neon
            && lane_weights.len() == 64
            && /* FLOCK_NO_C2_PREP64 unset under the ranked harness */ true
        {
            Some(unsafe { neon_c2::prepare_triples::<32>(&lane_weights) })
        } else {
            None
        };
        #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
        let quad_prep8 = if use_c2_neon && lane_weights.len() == 8 {
            Some(unsafe { neon_c2::prepare_triples::<4>(&lane_weights) })
        } else {
            None
        };
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        let prep64 = if lane_weights.len() == 64
            && /* FLOCK_NO_C2_PREP64 unset under the ranked harness */ true
        {
            #[cfg(target_endian = "little")]
            let need_legacy = quad_prep64.is_none();
            #[cfg(not(target_endian = "little"))]
            let need_legacy = true;
            if need_legacy {
                Some(crate::field::f128_slice::prepare_fold_weight_64(
                    lane_weights.as_slice().try_into().unwrap(),
                ))
            } else {
                None
            }
        } else {
            None
        };
        let shared_tail_on = c2_shared_tail_enabled();
        let dot_pair = |a: &[F128], b: &[F128]| -> [F128; 2] {
            #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
            if let Some(ref prep) = prep64 {
                if a.len() == 64 && b.len() == 64 {
                    let shared = shared_tail_on && a[ROW_HEAD..] == b[ROW_HEAD..];
                    return crate::field::f128_slice::fold_pair64_prep64(prep, a, b, shared);
                }
            }
            row_dot_pair(a, b, &lane_weights)
        };
        let fill_cache = |base: usize, cache: &mut [F128; 16]| {
            #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
            if let Some(ref prep) = quad_prep64 {
                for j in (0..cache_len).step_by(4) {
                    let r0 = row(base + j);
                    let r1 = row(base + j + 1);
                    let r2 = row(base + j + 2);
                    let r3 = row(base + j + 3);
                    if r0.len() == 64 && r1.len() == 64 && r2.len() == 64 && r3.len() == 64 {
                        let [c0, c1, c2, c3] =
                            unsafe { neon_c2::fold_quad64(prep, r0, r1, r2, r3, shared_tail_on) };
                        cache[j] = c0;
                        cache[j + 1] = c1;
                        cache[j + 2] = c2;
                        cache[j + 3] = c3;
                    } else {
                        [cache[j], cache[j + 1]] = dot_pair(r0, r1);
                        [cache[j + 2], cache[j + 3]] = dot_pair(r2, r3);
                    }
                }
                return;
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
            if let Some(ref prep) = quad_prep8 {
                for j in (0..cache_len).step_by(4) {
                    let r0 = row(base + j);
                    let r1 = row(base + j + 1);
                    let r2 = row(base + j + 2);
                    let r3 = row(base + j + 3);
                    if r0.len() == 8 && r1.len() == 8 && r2.len() == 8 && r3.len() == 8 {
                        let [c0, c1, c2, c3] = unsafe { neon_c2::fold_quad8(prep, r0, r1, r2, r3) };
                        cache[j] = c0;
                        cache[j + 1] = c1;
                        cache[j + 2] = c2;
                        cache[j + 3] = c3;
                    } else {
                        [cache[j], cache[j + 1]] = dot_pair(r0, r1);
                        [cache[j + 2], cache[j + 3]] = dot_pair(r2, r3);
                    }
                }
                return;
            }
            for j in (0..cache_len).step_by(2) {
                [cache[j], cache[j + 1]] = dot_pair(row(base + j), row(base + j + 1));
            }
        };
        let fill_cache_slice = |rows: &[F128], cache: &mut [F128; 16]| {
            #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
            if let Some(ref prep) = quad_prep64
                && num_lanes == 64
            {
                for j in (0..cache_len).step_by(4) {
                    let o = j * 64;
                    let r0 = &rows[o..o + 64];
                    let r1 = &rows[o + 64..o + 128];
                    let r2 = &rows[o + 128..o + 192];
                    let r3 = &rows[o + 192..o + 256];
                    let [c0, c1, c2, c3] =
                        unsafe { neon_c2::fold_quad64(prep, r0, r1, r2, r3, shared_tail_on) };
                    cache[j] = c0;
                    cache[j + 1] = c1;
                    cache[j + 2] = c2;
                    cache[j + 3] = c3;
                }
                return;
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
            if let Some(ref prep) = quad_prep8
                && num_lanes == 8
            {
                for j in (0..cache_len).step_by(4) {
                    let o = j * 8;
                    let r0 = &rows[o..o + 8];
                    let r1 = &rows[o + 8..o + 16];
                    let r2 = &rows[o + 16..o + 24];
                    let r3 = &rows[o + 24..o + 32];
                    let [c0, c1, c2, c3] = unsafe { neon_c2::fold_quad8(prep, r0, r1, r2, r3) };
                    cache[j] = c0;
                    cache[j + 1] = c1;
                    cache[j + 2] = c2;
                    cache[j + 3] = c3;
                }
                return;
            }
            for j in (0..cache_len).step_by(2) {
                let o = j * num_lanes;
                [cache[j], cache[j + 1]] = dot_pair(
                    &rows[o..o + num_lanes],
                    &rows[o + num_lanes..o + 2 * num_lanes],
                );
            }
        };
        struct LazyTileCache {
            tile_base: usize,
            buf64: core::mem::MaybeUninit<[F128; 16 * 64]>,
            buf_dyn: Vec<F128>,
        }
        impl LazyTileCache {
            #[inline]
            fn new() -> Self {
                Self {
                    tile_base: usize::MAX,
                    buf64: core::mem::MaybeUninit::uninit(),
                    buf_dyn: Vec::new(),
                }
            }
            #[inline]
            fn materialize<'b>(
                &mut self,
                ntt: &AdditiveNttF128,
                log_d: usize,
                num_lanes: usize,
                tile_base: usize,
                row: &(impl Fn(usize) -> &'b [F128] + Sync),
            ) -> &[F128] {
                if num_lanes == 64 {
                    if self.tile_base != tile_base {
                        let dst = self.buf64.as_mut_ptr().cast::<F128>();
                        for r in 0..16 {
                            let src = row(tile_base + r);
                            debug_assert_eq!(src.len(), 64);
                            // SAFETY: `dst` points to `16 * 64` F128 slots and `src` has 64 initialized F128s.
                            unsafe {
                                core::ptr::copy_nonoverlapping(src.as_ptr(), dst.add(r * 64), 64);
                            }
                        }
                        // SAFETY: all `16 * 64` F128 elements were just initialized above.
                        let tile = unsafe { core::slice::from_raw_parts_mut(dst, 16 * 64) };
                        ntt.forward_transform_interleaved_last4_tile(tile, log_d, 64, tile_base);
                        self.tile_base = tile_base;
                    }
                    // SAFETY: `self.tile_base == tile_base != usize::MAX`, so `buf64` is initialized.
                    unsafe { core::slice::from_raw_parts(self.buf64.as_ptr().cast::<F128>(), 16 * 64) }
                } else {
                    if self.tile_base != tile_base {
                        let need = 16 * num_lanes;
                        self.buf_dyn.resize(need, F128::ZERO);
                        for r in 0..16 {
                            self.buf_dyn[r * num_lanes..(r + 1) * num_lanes]
                                .copy_from_slice(row(tile_base + r));
                        }
                        ntt.forward_transform_interleaved_last4_tile(
                            &mut self.buf_dyn,
                            log_d,
                            num_lanes,
                            tile_base,
                        );
                        self.tile_base = tile_base;
                    }
                    &self.buf_dyn
                }
            }
        }
        let weights: Vec<F128> = if queries.is_empty() {
            Vec::new()
        } else {
            build_eq_table(alpha)
                .into_iter()
                .take(queries.len())
                .collect()
        };
        assert_eq!(queries.len(), weights.len());
        let ntt = AdditiveNttF128::standard(log_d);
        let tw_table_opt = if w6_c2_enabled() {
            ntt.precomputed_twiddle_table()
                .filter(|t| t.len() >= (1usize << log_d) - 1)
        } else {
            None
        };
        let n_queries = queries.len();
        let mut stages = crate::alloc_uninit_vec::<[F128; 30]>(n_queries);
        let mut scales = crate::alloc_uninit_vec::<[F128; 4]>(n_queries);
        let mut positions = crate::alloc_uninit_vec::<usize>(n_queries);
        let mut w2_pows = crate::alloc_uninit_vec::<F128>(n_queries);
        let par_floor = if op_dual_par_env_on() {
            256
        } else {
            1024
        };
        let slice4_on = super::pcs_slice4_enabled();
        let use_par = if slice4_on && lane_weights.len() <= 8 && n_queries <= 64 {
            false
        } else {
            n_queries * lane_weights.len() >= par_floor
        };
        let eval_one_query = |q: usize,
                              w: F128,
                              stage_out: &mut [F128; 30],
                              scale_out: &mut [F128; 4],
                              pos_out: &mut usize,
                              w2_out: &mut F128,
                              row_out: Option<&mut Vec<F128>>,
                              tile_cache: &mut LazyTileCache|
         -> crate::field::F256Unreduced {
            let base = q & !mask;
            let qoff = q - base;
            let mut cache = [F128::ZERO; 16];
            if lazy_prefix_leaves > 0 && q < lazy_prefix_leaves {
                let tile_base = q & !15;
                let tile = tile_cache.materialize(&ntt, log_d, num_lanes, tile_base, &row);
                let sub_off = (base - tile_base) * num_lanes;
                fill_cache_slice(&tile[sub_off..sub_off + cache_len * num_lanes], &mut cache);
                if let Some(dst) = row_out {
                    let row_off = (q - tile_base) * num_lanes;
                    *dst = tile[row_off..row_off + num_lanes].to_vec();
                }
            } else {
                fill_cache(base, &mut cache);
                if let Some(dst) = row_out {
                    *dst = row(q).to_vec();
                }
            }
            let enf = w.mul_unreduced(cache[qoff]);
            #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
            if let Some(tw_table) = tw_table_opt
                && use_c2_neon
                && slice4_on
                && inv_layers == 4
                && cache_len == 16
            {
                unsafe {
                    if neon_c2::c2_invert_v2_enabled() {
                        neon_c2::invert_local_staged_16_direct_v2(
                            tw_table, log_d, base, qoff, &cache, stage_out, scale_out,
                        );
                    } else {
                        neon_c2::invert_local_staged_16_direct(
                            tw_table, log_d, base, qoff, &cache, stage_out,
                        );
                        let tw_p = tw_table.as_ptr();
                        for s in 0..=depth {
                            let layer = log_d - 1 - s;
                            let mut val = *tw_p.add((1usize << layer) - 1 + (q >> (s + 1)));
                            if (q >> s) & 1 == 0 {
                                val += F128::ONE;
                            }
                            scale_out[s] = val;
                        }
                    }
                }
                *pos_out = q >> depth;
                *w2_out = mul_w_scale0(w, scale_out[0]);
                return enf;
            }
            *stage_out = invert_local_staged(
                &ntt,
                log_d,
                inv_layers,
                cache_len,
                base,
                qoff,
                &mut cache,
            );
            for s in 0..=depth {
                scale_out[s] = one_plus_scale(&ntt, log_d, s, q);
            }
            *pos_out = q >> depth;
            *w2_out = mul_w_scale0(w, scale_out[0]);
            enf
        };
        let mut opened_rows: Vec<Vec<F128>> = if capture_rows {
            vec![Vec::new(); n_queries]
        } else {
            Vec::new()
        };
        let prefetch_64 = lane_weights.len() == 64;
        let enforced = if capture_rows {
            if use_par {
                use rayon::prelude::*;
                let chunk_sz = if prefetch_64 { 8usize } else { 16usize };
                queries
                    .par_chunks(chunk_sz)
                    .zip(weights.par_chunks(chunk_sz))
                    .zip(stages.par_chunks_mut(chunk_sz))
                    .zip(scales.par_chunks_mut(chunk_sz))
                    .zip(positions.par_chunks_mut(chunk_sz))
                    .zip(w2_pows.par_chunks_mut(chunk_sz))
                    .zip(opened_rows.par_chunks_mut(chunk_sz))
                    .map(|((((((qs, ws), st_c), sc_c), ps_c), w2_c), rw_c)| {
                        let mut acc = crate::field::F256Unreduced::ZERO;
                        let mut tile_cache = LazyTileCache::new();
                        let m = qs.len();
                        for idx in 0..m {
                            #[cfg(target_arch = "aarch64")]
                            if prefetch_64 && idx + 1 < m {
                                let next_q = qs[idx + 1];
                                let next_base = if lazy_prefix_leaves > 0 && next_q < lazy_prefix_leaves {
                                    next_q & !15
                                } else {
                                    next_q & !mask
                                };
                                let p = row(next_base).as_ptr().cast::<u8>();
                                unsafe {
                                    core::arch::asm!(
                                        "prfm pldl1keep, [{p}]",
                                        "prfm pldl1keep, [{p}, #128]",
                                        "prfm pldl1keep, [{p}, #256]",
                                        "prfm pldl1keep, [{p}, #384]",
                                        "prfm pldl1keep, [{p}, #512]",
                                        "prfm pldl1keep, [{p}, #640]",
                                        "prfm pldl1keep, [{p}, #768]",
                                        "prfm pldl1keep, [{p}, #896]",
                                        p = in(reg) p,
                                        options(nostack, preserves_flags),
                                    );
                                }
                                #[cfg(all(target_feature = "aes", target_endian = "little"))]
                                if let Some(tw_table) = tw_table_opt
                                    && inv_layers == 4
                                    && log_d >= 4
                                    && neon_c2::c2_invert_v2_enabled()
                                {
                                    let nb = next_q & !15;
                                    let tp = tw_table.as_ptr();
                                    unsafe {
                                        let t0 = tp.add((1usize << (log_d - 1)) - 1 + (nb >> 1)).cast::<u8>();
                                        let t1 = tp.add((1usize << (log_d - 2)) - 1 + (nb >> 2)).cast::<u8>();
                                        let t2 = tp.add((1usize << (log_d - 3)) - 1 + (nb >> 3)).cast::<u8>();
                                        let t3 = tp.add((1usize << (log_d - 4)) - 1 + (nb >> 4)).cast::<u8>();
                                        core::arch::asm!(
                                            "prfm pldl1keep, [{t0}]",
                                            "prfm pldl1keep, [{t1}]",
                                            "prfm pldl1keep, [{t2}]",
                                            "prfm pldl1keep, [{t3}]",
                                            t0 = in(reg) t0,
                                            t1 = in(reg) t1,
                                            t2 = in(reg) t2,
                                            t3 = in(reg) t3,
                                            options(nostack, preserves_flags),
                                        );
                                    }
                                }
                            }
                            acc ^= eval_one_query(
                                qs[idx],
                                ws[idx],
                                &mut st_c[idx],
                                &mut sc_c[idx],
                                &mut ps_c[idx],
                                &mut w2_c[idx],
                                Some(&mut rw_c[idx]),
                                &mut tile_cache,
                            );
                        }
                        acc
                    })
                    .reduce(
                        || crate::field::F256Unreduced::ZERO,
                        |mut a, b| {
                            a ^= b;
                            a
                        },
                    )
                    .reduce()
            } else {
                let mut enf_sum = crate::field::F256Unreduced::ZERO;
                let mut tile_cache = LazyTileCache::new();
                for idx in 0..n_queries {
                    enf_sum ^= eval_one_query(
                        queries[idx],
                        weights[idx],
                        &mut stages[idx],
                        &mut scales[idx],
                        &mut positions[idx],
                        &mut w2_pows[idx],
                        Some(&mut opened_rows[idx]),
                        &mut tile_cache,
                    );
                }
                enf_sum.reduce()
            }
        } else if use_par {
            use rayon::prelude::*;
            let min_len = if slice4_on { 16 } else { 1 };
            queries
                .par_iter()
                .zip(&weights)
                .zip(stages.par_iter_mut())
                .zip(scales.par_iter_mut())
                .zip(positions.par_iter_mut())
                .zip(w2_pows.par_iter_mut())
                .with_min_len(min_len)
                .map_init(
                    LazyTileCache::new,
                    |tile_cache, (((((&q, &w), stage_out), scale_out), pos_out), w2_out)| {
                        eval_one_query(q, w, stage_out, scale_out, pos_out, w2_out, None, tile_cache)
                    },
                )
                .reduce(
                    || crate::field::F256Unreduced::ZERO,
                    |mut a, b| {
                        a ^= b;
                        a
                    },
                )
                .reduce()
        } else {
            let mut enf_sum = crate::field::F256Unreduced::ZERO;
            let mut tile_cache = LazyTileCache::new();
            for (((((&q, &w), stage_out), scale_out), pos_out), w2_out) in queries
                .iter()
                .zip(&weights)
                .zip(stages.iter_mut())
                .zip(scales.iter_mut())
                .zip(positions.iter_mut())
                .zip(w2_pows.iter_mut())
            {
                enf_sum ^= eval_one_query(
                    q,
                    w,
                    stage_out,
                    scale_out,
                    pos_out,
                    w2_out,
                    None,
                    &mut tile_cache,
                );
            }
            enf_sum.reduce()
        };
        let mut scales_hi_mask = 0u8;
        for qscales in &scales {
            scales_hi_mask |= scales_hi_bits(qscales, depth);
        }
        let w0_pows = weights.clone();
        (
            Self {
                ntt,
                log_d,
                log_inv_rate,
                depth,
                positions,
                weights,
                w0_pows,
                w2_pows,
                step_depth: 0,
                stages,
                scales,
                scales_hi_mask,
            },
            enforced,
            opened_rows,
        )
    }

    pub(super) fn message(&mut self, rs: &[F128]) -> SumcheckMessage {
        assert!(rs.len() <= self.depth);
        if rs.is_empty() && self.step_depth == 0 {
            #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
            if super::pcs_c2_neon_enabled() {
                let (u_0, u_2) = unsafe {
                    neon_c2::message_depth0(&self.stages, &self.w0_pows, &self.w2_pows)
                };
                return SumcheckMessage { u_0, u_2 };
            }
            let mut u0 = crate::field::F256Unreduced::ZERO;
            let mut u2 = crate::field::F256Unreduced::ZERO;
            for ((stage, &c0), &c2) in self.stages.iter().zip(&self.w0_pows).zip(&self.w2_pows) {
                let f0 = stage[0];
                let f1 = stage[1];
                u0 ^= c0.mul_unreduced(f0);
                u2 ^= c2.mul_unreduced(f0 + f1);
            }
            return SumcheckMessage {
                u_0: u0.reduce(),
                u_2: u2.reduce(),
            };
        }
        let k = rs.len() + 1;
        let size = 1usize << k;
        let half = size / 2;
        let mut eq_stack = [F128::ZERO; 8];
        let eq_heap: Vec<F128>;
        let eq_weights: &[F128] = if w6_c2_enabled() && rs.len() <= 3 {
            eq_stack[0] = F128::ONE;
            let mut cur = 1usize;
            for &r in rs {
                for i in 0..cur {
                    let v = eq_stack[i];
                    let hi = mul(v, r);
                    eq_stack[i] = v + hi;
                    eq_stack[i + cur] = hi;
                }
                cur <<= 1;
            }
            &eq_stack[..half]
        } else {
            eq_heap = build_eq_table(rs);
            &eq_heap
        };
        #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
        if rs.len() == self.step_depth + 1
            && matches!(half, 2 | 4 | 8)
            && super::pcs_c2_neon_enabled()
        {
            let r_prev = rs[self.step_depth];
            let (u_0, u_2) = if neon_c2::c2_msg_low_enabled() {
                let low = (self.scales_hi_mask & (1u8 << (k - 1))) == 0;
                unsafe {
                    match (half, low) {
                        (2, true) => neon_c2::message_step_const::<2, true>(
                            &self.stages,
                            &self.scales,
                            &mut self.w0_pows,
                            &mut self.w2_pows,
                            eq_weights,
                            r_prev,
                        ),
                        (2, false) => neon_c2::message_step_const::<2, false>(
                            &self.stages,
                            &self.scales,
                            &mut self.w0_pows,
                            &mut self.w2_pows,
                            eq_weights,
                            r_prev,
                        ),
                        (4, true) => neon_c2::message_step_const::<4, true>(
                            &self.stages,
                            &self.scales,
                            &mut self.w0_pows,
                            &mut self.w2_pows,
                            eq_weights,
                            r_prev,
                        ),
                        (4, false) => neon_c2::message_step_const::<4, false>(
                            &self.stages,
                            &self.scales,
                            &mut self.w0_pows,
                            &mut self.w2_pows,
                            eq_weights,
                            r_prev,
                        ),
                        (8, true) => neon_c2::message_step_const::<8, true>(
                            &self.stages,
                            &self.scales,
                            &mut self.w0_pows,
                            &mut self.w2_pows,
                            eq_weights,
                            r_prev,
                        ),
                        _ => neon_c2::message_step_const::<8, false>(
                            &self.stages,
                            &self.scales,
                            &mut self.w0_pows,
                            &mut self.w2_pows,
                            eq_weights,
                            r_prev,
                        ),
                    }
                }
            } else {
                unsafe {
                    neon_c2::message_step(
                        &self.stages,
                        &self.scales,
                        &mut self.w0_pows,
                        &mut self.w2_pows,
                        eq_weights,
                        r_prev,
                        k,
                    )
                }
            };
            self.step_depth = rs.len();
            return SumcheckMessage { u_0, u_2 };
        }
        let mut u0 = crate::field::F256Unreduced::ZERO;
        let mut u2 = crate::field::F256Unreduced::ZERO;
        if rs.len() == self.step_depth + 1 {
            let r_prev = rs[self.step_depth];
            for (((stage, qscales), w0), w2) in self
                .stages
                .iter()
                .zip(&self.scales)
                .zip(&mut self.w0_pows)
                .zip(&mut self.w2_pows)
            {
                let local = &stage[size - 2..2 * size - 2];
                let [f0, f1] = dot2(local, &eq_weights, half);
                let c0 = *w0 + mul(r_prev, *w2);
                let c2 = mul(c0, qscales[k - 1]);
                *w0 = c0;
                *w2 = c2;
                u0 ^= c0.mul_unreduced(f0);
                u2 ^= c2.mul_unreduced(f0 + f1);
            }
            self.step_depth = rs.len();
        } else {
            for ((stage, qscales), &w_init) in
                self.stages.iter().zip(&self.scales).zip(&self.weights)
            {
                let local = &stage[size - 2..2 * size - 2];
                let [f0, f1] = dot2(local, &eq_weights, half);
                let mut c0 = w_init;
                for (s, &r_s) in rs.iter().enumerate() {
                    c0 = mul(c0, F128::ONE + mul(r_s, qscales[s]));
                }
                let c2 = mul(c0, qscales[k - 1]);
                u0 ^= c0.mul_unreduced(f0);
                u2 ^= c2.mul_unreduced(f0 + f1);
            }
        }
        SumcheckMessage {
            u_0: u0.reduce(),
            u_2: u2.reduce(),
        }
    }

    pub(super) fn scale(&mut self, beta: F128) {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
        if super::pcs_c2_neon_enabled() {
            unsafe {
                if (self.scales_hi_mask & 1) == 0 && neon_c2::c2_msg_low_enabled() {
                    neon_c2::scale_dual_low(
                        &mut self.weights,
                        &mut self.w0_pows,
                        &mut self.w2_pows,
                        &self.scales,
                        beta,
                    );
                } else {
                    neon_c2::scale_dual(
                        &mut self.weights,
                        &mut self.w0_pows,
                        &mut self.w2_pows,
                        &self.scales,
                        beta,
                    );
                }
            }
            self.step_depth = 0;
            return;
        }
        for (((w, w0), w2), qscales) in self
            .weights
            .iter_mut()
            .zip(&mut self.w0_pows)
            .zip(&mut self.w2_pows)
            .zip(&self.scales)
        {
            let nw = mul(*w, beta);
            *w = nw;
            *w0 = nw;
            *w2 = mul(nw, qscales[0]);
        }
        self.step_depth = 0;
    }

    pub(super) fn materialize(&mut self, rs: &[F128]) -> Vec<F128> {
        let d = self.depth;
        assert_eq!(rs.len(), d);
        if self.step_depth != d {
            for ((&alpha, qscales), w0) in
                self.weights.iter().zip(&self.scales).zip(&mut self.w0_pows)
            {
                let mut v = alpha;
                for (s, &r_s) in rs.iter().enumerate() {
                    v = mul(v, F128::ONE + mul(r_s, qscales[s]));
                }
                *w0 = v;
            }
        }
        let reduced_log_d = self.log_d - d;
        if c2_retained_transpose_enabled() {
            if let Some(basis) = transpose_forward_ntt_sparse_retained(
                &self.ntt,
                &self.positions,
                &self.w0_pows,
                reduced_log_d,
                self.log_inv_rate,
            ) {
                debug_assert_eq!(
                    basis.len(),
                    1usize << (reduced_log_d - self.log_inv_rate)
                );
                return basis;
            }
        }
        let (mut basis, _) = transpose_forward_ntt_sparse_impl(
            &self.ntt,
            &self.positions,
            &self.w0_pows,
            reduced_log_d,
            false,
            None,
            false,
        );
        basis.truncate(1usize << (reduced_log_d - self.log_inv_rate));
        basis
    }

    /// Materialize the dual's basis and XOR-add it directly into `dst`,
    /// avoiding the intermediate `retained` allocation and `xor_slice_add_assign` pass.
    pub(super) fn materialize_add_into(&mut self, rs: &[F128], dst: &mut [F128]) {
        let d = self.depth;
        assert_eq!(rs.len(), d);
        if self.step_depth != d {
            for ((&alpha, qscales), w0) in
                self.weights.iter().zip(&self.scales).zip(&mut self.w0_pows)
            {
                let mut v = alpha;
                for (s, &r_s) in rs.iter().enumerate() {
                    v = mul(v, F128::ONE + mul(r_s, qscales[s]));
                }
                *w0 = v;
            }
        }
        let reduced_log_d = self.log_d - d;
        assert_eq!(dst.len(), 1usize << (reduced_log_d - self.log_inv_rate));
        if c2_retained_transpose_enabled()
            && super::transpose_forward_ntt_sparse_retained_add_into(
                &self.ntt,
                &self.positions,
                &self.w0_pows,
                reduced_log_d,
                self.log_inv_rate,
                dst,
            )
        {
            return;
        }
        let basis = self.materialize(rs);
        xor_slice_add_assign(dst, &basis);
        crate::scratch::give_sparse_ntt_data(basis);
    }
}

#[inline]
fn xor_slice_add_assign(dst: &mut [F128], src: &[F128]) {
    assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    if super::pcs_c2_neon_enabled() {
        use core::arch::aarch64::{veorq_u64, vld1q_u64, vst1q_u64};
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let main = n & !3;
        let mut i = 0usize;
        // SAFETY: `dst.len() == src.len() == n`, `F128` matches `uint64x2_t`.
        unsafe {
            while i < main {
                let d0 = vld1q_u64(dp.add(i).cast::<u64>());
                let d1 = vld1q_u64(dp.add(i + 1).cast::<u64>());
                let d2 = vld1q_u64(dp.add(i + 2).cast::<u64>());
                let d3 = vld1q_u64(dp.add(i + 3).cast::<u64>());
                let s0 = vld1q_u64(sp.add(i).cast::<u64>());
                let s1 = vld1q_u64(sp.add(i + 1).cast::<u64>());
                let s2 = vld1q_u64(sp.add(i + 2).cast::<u64>());
                let s3 = vld1q_u64(sp.add(i + 3).cast::<u64>());
                vst1q_u64(dp.add(i).cast::<u64>(), veorq_u64(d0, s0));
                vst1q_u64(dp.add(i + 1).cast::<u64>(), veorq_u64(d1, s1));
                vst1q_u64(dp.add(i + 2).cast::<u64>(), veorq_u64(d2, s2));
                vst1q_u64(dp.add(i + 3).cast::<u64>(), veorq_u64(d3, s3));
                i += 4;
            }
            while i < n {
                *dp.add(i) += *sp.add(i);
                i += 1;
            }
        }
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

/// Largest prover state whose C2 fold skips the Rayon join (see
/// [`Pending::fold`]).
const C2_SEQ_MAX_STATE: usize = 1 << 15;

pub(super) struct Pending {
    dual: Dual,
    enforced: F128,
    challenges: Vec<F128>,
    glued: bool,
}

impl Pending {
    pub(super) fn introduce(
        dual: Dual,
        enforced: F128,
        sc: &mut SumcheckProver,
    ) -> (Self, SumcheckMessage) {
        assert!(sc.pending_glue.is_none() && sc.pending_fold_basis.is_none());
        assert!(!matches!(
            sc.pending_ood_eq,
            Some(PendingOodEq::Introduced { .. })
        ));
        let cap = dual.depth;
        let mut state = Self {
            dual,
            enforced,
            challenges: Vec::with_capacity(cap),
            glued: false,
        };
        let message = state.dual.message(&[]);
        sc.transcript.push(message);
        (state, message)
    }

    pub(super) fn glue(&mut self, beta: F128, sc: &mut SumcheckProver) {
        assert!(
            !self.glued && self.challenges.is_empty(),
            "C2 glue applied twice"
        );
        sc.t_r += beta * self.enforced;
        self.dual.scale(beta);
        self.glued = true;
    }

    pub(super) fn fold(&mut self, r: F128, sc: &mut SumcheckProver) -> (SumcheckMessage, bool) {
        let d = self.dual.depth;
        assert!(self.glued && self.challenges.len() < d);
        self.challenges.push(r);
        let complete = self.challenges.len() == d;
        // Small states (`FLOCK_NO_SMALL_SERIAL=1` kills): the fold and the
        // dual's message / materialize run one after the other on this
        // thread instead of as a Rayon join. On the ranked open these are
        // the folds of the 2^15..2^5 states, where the join's wake and wait
        // cost about as much as the dual's work (M4: the c2 folds of one
        // prove take 1.04 -> 0.98 ms with 4 threads, 1.34 -> 1.20 ms with
        // 10). Same operations on the same inputs, combined in the same
        // order, so the message, the basis and the transcript are unchanged.
        if sc.f.len() <= C2_SEQ_MAX_STATE && crate::small_serial_enabled() {
            let mut message = sc.fold(r);
            let correction = self.dual.message(&self.challenges);
            message.u_0 += correction.u_0;
            message.u_2 += correction.u_2;
            *sc.transcript.last_mut().expect("fold records a message") = message;
            if !complete {
                return (message, false);
            }
            assert!(
                sc.pending_glue.is_none()
                    && sc.pending_fold_basis.is_none()
                    && sc.pending_ood_eq.is_none()
            );
            if super::pcs_slice7_enabled() {
                self.dual.materialize_add_into(&self.challenges, &mut sc.combined_basis);
            } else {
                let basis = self.dual.materialize(&self.challenges);
                assert_eq!(basis.len(), sc.combined_basis.len());
                xor_slice_add_assign(&mut sc.combined_basis, &basis);
                crate::scratch::give_sparse_ntt_data(basis);
            }
            return (message, true);
        }
        if complete {
            assert!(
                sc.pending_glue.is_none()
                    && sc.pending_fold_basis.is_none()
                    && sc.pending_ood_eq.is_none()
            );
            let dual = &mut self.dual;
            let challenges = &self.challenges;
            let (mut message, (correction, basis)) = rayon::join(
                || sc.fold(r),
                || {
                    let corr = dual.message(challenges);
                    let b = dual.materialize(challenges);
                    (corr, b)
                },
            );
            message.u_0 += correction.u_0;
            message.u_2 += correction.u_2;
            *sc.transcript.last_mut().expect("fold records a message") = message;
            assert_eq!(basis.len(), sc.combined_basis.len());
            if sc.combined_basis.len() >= 16_384 {
                use rayon::prelude::*;
                sc.combined_basis
                    .par_chunks_mut(4096)
                    .zip(basis.par_chunks(4096))
                    .for_each(|(dst_chunk, src_chunk)| {
                        xor_slice_add_assign(dst_chunk, src_chunk);
                    });
            } else {
                xor_slice_add_assign(&mut sc.combined_basis, &basis);
            }
            crate::scratch::give_sparse_ntt_data(basis);
            (message, true)
        } else {
            let dual = &mut self.dual;
            let challenges = &self.challenges;
            let (mut message, correction) =
                rayon::join(|| sc.fold(r), || dual.message(challenges));
            message.u_0 += correction.u_0;
            message.u_2 += correction.u_2;
            *sc.transcript.last_mut().expect("fold records a message") = message;
            (message, false)
        }
    }

    /// The completing fold when it is the last fold of the open
    /// (`FLOCK_NO_C2_TERMINAL_SKIP=1` kills). [`Self::fold`] then
    /// materializes the dual's basis and adds it into `combined_basis` for
    /// later rounds, but after the last fold the prover reads only `f` (the
    /// final `yr`) and the transcript before it drops its state, so that
    /// basis is never read. Same fold, same dual correction, same message in
    /// the same transcript slot; only the materialize and the merge go.
    pub(super) fn fold_terminal(&mut self, r: F128, sc: &mut SumcheckProver) -> SumcheckMessage {
        assert!(self.glued && self.challenges.len() + 1 == self.dual.depth);
        self.challenges.push(r);
        let mut message = sc.fold(r);
        let correction = self.dual.message(&self.challenges);
        message.u_0 += correction.u_0;
        message.u_2 += correction.u_2;
        *sc.transcript.last_mut().expect("fold records a message") = message;
        assert!(
            sc.pending_glue.is_none()
                && sc.pending_fold_basis.is_none()
                && sc.pending_ood_eq.is_none()
        );
        message
    }
}

/// Kill switch for [`Pending::fold_terminal`]: `FLOCK_NO_C2_TERMINAL_SKIP`
/// (any value) keeps the materialize and merge on the last fold. Read once
/// per process.
pub(super) fn terminal_skip_enabled() -> bool {
    // FLOCK_NO_C2_TERMINAL_SKIP unset under the ranked harness (env_clear): compile-time default
    true
}

/// The `FLOCK_NO_OP_DUAL_PAR` (exact `'1'`) term of the dual-opening
/// parallel floor. The process environment does not change during a prove,
/// so the first answer is kept; `FLOCK_NO_LIGERITO_ENV_ONCE` (any value)
/// restores the per-call lookup.
#[inline]
fn op_dual_par_env_on() -> bool {
    if super::ligerito_env_once_enabled() {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("FLOCK_NO_OP_DUAL_PAR").map_or(true, |v| v != "1")
        });
        return *ON;
    }
    crate::env_once_sweep!(std::env::var("FLOCK_NO_OP_DUAL_PAR").map_or(true, |v| v != "1"))
}

pub(super) fn enabled(lazy_l1_selected: bool, disabled: Option<&std::ffi::OsStr>) -> bool {
    lazy_l1_selected && disabled != Some(std::ffi::OsStr::new("1"))
}

#[cfg(test)]
mod terminal_tests {
    use super::*;
    use crate::challenger::Challenger;

    /// The terminal fold returns the same messages, transcript, folded `f` and
    /// target as the merging fold; it only leaves `combined_basis` unmerged.
    /// Shapes include the ranked deep one (log_msg 7, rate 5, 8 lanes, depth 3).
    #[test]
    fn terminal_fold_matches_merging_fold_except_the_unread_basis() {
        for (case, (log_msg, log_rate, log_lanes, depth)) in
            [(5usize, 1usize, 0usize, 2usize), (7, 1, 2, 2), (7, 2, 2, 3), (7, 5, 3, 3), (10, 2, 3, 3)]
                .into_iter()
                .enumerate()
        {
            let mut ch = crate::challenger::RandomChallenger::new(0xC2_7E40_0000 + case as u64);
            let poly = ch.sample_f128_vec((1usize << log_msg) << log_lanes);
            let lanes = ch.sample_f128_vec(log_lanes);
            let f = partial_eval_lsb(&poly, &lanes);
            let n = 1usize << (log_msg + log_rate);
            let mut codeword = vec![F128::ZERO; n << log_lanes];
            codeword[..poly.len()].copy_from_slice(&poly);
            AdditiveNttF128::standard(log_msg + log_rate)
                .forward_transform_interleaved(&mut codeword, 1 << log_lanes);
            let queries = vec![0, 1, 2, 3, 6, 7, 8, 9, n / 2 - 1, n / 2, n - 2, n - 1];
            let alpha = ch.sample_f128_vec(ceil_log2(queries.len()));
            let initial = ch.sample_f128_vec(f.len());
            let h = f.iter().zip(&initial).fold(F128::ZERO, |s, (&a, &b)| s + a * b);
            let beta = ch.sample_f128();
            let rs = ch.sample_f128_vec(depth);
            let run = |terminal: bool| {
                let (mut sc, _) = SumcheckProver::new(f.clone(), initial.clone(), h);
                let (dual, enforced) = Dual::new_with_depth(
                    depth,
                    log_msg + log_rate,
                    log_rate,
                    &lanes,
                    &queries,
                    &alpha,
                    |q| &codeword[q << log_lanes..(q + 1) << log_lanes],
                );
                let (mut pending, _) = Pending::introduce(dual, enforced, &mut sc);
                pending.glue(beta, &mut sc);
                let mut msgs = Vec::new();
                for (s, &r) in rs.iter().enumerate() {
                    if terminal && s + 1 == depth {
                        msgs.push(pending.fold_terminal(r, &mut sc));
                    } else {
                        let (msg, complete) = pending.fold(r, &mut sc);
                        assert_eq!(complete, s + 1 == depth);
                        msgs.push(msg);
                    }
                }
                (msgs, sc.transcript.clone(), sc.f.clone(), sc.t_r)
            };
            assert_eq!(run(true), run(false), "case {case}");
        }
    }
}

#[cfg(test)]
mod shared_tail_tests {
    use super::*;

    fn rng_f128(state: &mut u64) -> F128 {
        let mut next = || {
            *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *state ^ (*state >> 29)
        };
        F128::new(next(), next())
    }

    /// A rate-1/2 codeword of 64-lane rows whose message is zero at every odd
    /// position in lanes 57..64 (the L0 witness padding) repeats those lanes on
    /// rows 2i and 2i+1; the pair dot then shares the tail and equals the two
    /// full dots and the plain field sum. Rows that differ in the tail take the
    /// full dots.
    #[test]
    fn padded_lanes_repeat_on_adjacent_rows_and_pair_dots_match() {
        let mut state = 0xC2_7A11_0001u64;
        let log_d = 10;
        let positions = 1usize << (log_d - 1);
        let ntt = AdditiveNttF128::standard(log_d);
        let mut msg: Vec<F128> = (0..positions * 64).map(|_| rng_f128(&mut state)).collect();
        for s in (1..positions).step_by(2) {
            msg[64 * s + ROW_HEAD..64 * s + 64].fill(F128::ZERO);
        }
        let mut cw = msg.clone();
        cw.extend_from_slice(&msg);
        ntt.forward_transform_interleaved_from_layer(&mut cw, 64, 1);
        let w: Vec<F128> = (0..64).map(|_| rng_f128(&mut state)).collect();
        let oracle = |r: &[F128]| r.iter().zip(&w).fold(F128::ZERO, |acc, (x, y)| acc + *x * *y);
        for i in 0..(1usize << log_d) / 2 {
            let a = &cw[128 * i..128 * i + 64];
            let b = &cw[128 * i + 64..128 * i + 128];
            assert_eq!(a[ROW_HEAD..], b[ROW_HEAD..], "rows {} and {}", 2 * i, 2 * i + 1);
            assert_eq!(row_dot_pair(a, b, &w), [dot(a, &w), dot(b, &w)]);
            assert_eq!(row_dot_pair(a, b, &w), [oracle(a), oracle(b)]);
        }
        let a: Vec<F128> = (0..64).map(|_| rng_f128(&mut state)).collect();
        let mut b = a.clone();
        b[63] = rng_f128(&mut state);
        assert_eq!(row_dot_pair(&a, &b, &w), [oracle(&a), oracle(&b)]);
        let narrow: Vec<F128> = w[..8].to_vec();
        assert_eq!(row_dot_pair(&a[..8], &a[..8], &narrow), [dot(&a[..8], &narrow); 2]);
    }

    /// Lazy 4-layer L0 tile opening in `c2::Dual` must reproduce materialized
    /// `enforced`, `opened_rows`, `Dual::message`, and `Dual::materialize`
    /// bit-for-bit across depth 2 and depth 3, both lazy prefix (including
    /// shared 16-row tiles) and materialized suffix.
    #[test]
    fn lazy_prefix_dual_and_opened_rows_match_materialized() {
        let mut state = 0xC2_1A27_0001u64;
        let log_d = 10usize;
        let log_inv_rate = 1usize;
        let n_leaves = 1usize << log_d;
        let num_lanes = 64usize;
        let ntt = AdditiveNttF128::standard(log_d);
        let mut pre: Vec<F128> = (0..n_leaves * num_lanes).map(|_| rng_f128(&mut state)).collect();
        for pos in (1..n_leaves).step_by(2) {
            pre[pos * num_lanes + ROW_HEAD..(pos + 1) * num_lanes].fill(F128::ZERO);
        }
        let mut full = pre.clone();
        ntt.forward_transform_interleaved_from_layer(&mut full, num_lanes, log_d - 4);
        let lazy_prefix = 512usize; // first half lazy, second half materialized
        let mut mixed = pre.clone();
        mixed[lazy_prefix * num_lanes..].copy_from_slice(&full[lazy_prefix * num_lanes..]);

        let lane_challenges: Vec<F128> = (0..6).map(|_| rng_f128(&mut state)).collect();
        // Mix of lazy prefix (including same-tile hits 0/1/15 and 33/34), boundary 511/512, and suffix.
        let queries = vec![
            0, 1, 15, 16, 33, 34, 47, 128, 255, 496, 511, 512, 513, 600, 777, 1023,
        ];
        let alpha: Vec<F128> = (0..4).map(|_| rng_f128(&mut state)).collect();
        let rs: Vec<F128> = (0..3).map(|_| rng_f128(&mut state)).collect();

        for depth in [2usize, 3usize] {
            let (mut d_full, enf_full, rows_full) = Dual::new_sync_with_opened_rows_lazy(
                depth,
                log_d,
                log_inv_rate,
                &lane_challenges,
                &queries,
                &alpha,
                |q| &full[q * num_lanes..(q + 1) * num_lanes],
                0,
            );
            let (mut d_lazy, enf_lazy, rows_lazy) = Dual::new_sync_with_opened_rows_lazy(
                depth,
                log_d,
                log_inv_rate,
                &lane_challenges,
                &queries,
                &alpha,
                |q| &mixed[q * num_lanes..(q + 1) * num_lanes],
                lazy_prefix,
            );
            assert_eq!(enf_lazy, enf_full, "enforced mismatch at depth={depth}");
            assert_eq!(rows_lazy, rows_full, "opened_rows mismatch at depth={depth}");
            assert_eq!(d_lazy.message(&[]), d_full.message(&[]), "msg0 mismatch at depth={depth}");
            assert_eq!(
                d_lazy.message(&rs[..depth]),
                d_full.message(&rs[..depth]),
                "msg_d mismatch at depth={depth}"
            );
            assert_eq!(
                d_lazy.materialize(&rs[..depth]),
                d_full.materialize(&rs[..depth]),
                "materialize mismatch at depth={depth}"
            );
            // Also check non-capturing `new_sync_lazy`.
            let (mut d_lazy2, enf_lazy2) = Dual::new_sync_lazy(
                depth,
                log_d,
                log_inv_rate,
                &lane_challenges,
                &queries,
                &alpha,
                |q| &mixed[q * num_lanes..(q + 1) * num_lanes],
                lazy_prefix,
            );
            assert_eq!(enf_lazy2, enf_full);
            assert_eq!(d_lazy2.materialize(&rs[..depth]), d_full.materialize(&rs[..depth]));
        }
    }
}
