//! Producer-certified BLAKE3 static-B specialized round-two walk (`wave-cpu1`).
//!
//! Skips statically-1 `b` pieces (`fold(b) == F128::ONE ^ fold(!b)` with `mov #1; fmov d`)
//! while preserving 4-chain `fold4` ILP on both P-cores (`F7=true`) and E-cores (`F7=false`),
//! and replaces 3-PMULL `mul_xb_q` + live `xb` Q-reg with 1-PMULL in-place `mul_xb_imm::<B>`.

use core::arch::aarch64::*;
use super::{
    FOLD7_BASES, HC_HEAD_PAIRS, Q7_INDEX_MASK, Q_INDEX_MASK, TriNeon,
    clmul_products_q, r2_fold_four_rows_sel,
    r2_fold_two_rows_sel, r2_group_store_even_off, r2_head_group_store_even,
    r2_pair_fold_and_store_off, reduce_tri_binius_xor_q, store_anchor_pair_nt_off,
    store_delta_a_only_gpr_nt_off, store_delta_pair_gpr_nt_off, swap_halves_q,
    tri_acc_sw, tri_set_q,
};
use crate::field::F128;

pub(crate) fn r2_bstatic_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var_os("FLOCK_NO_R2_BSTATIC").as_deref()
                != Some(std::ffi::OsStr::new("1"));
            STATE.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

#[cfg(any(debug_assertions, test))]
pub(crate) const BLAKE3_ROW_ONE_MASK: [u64; 256] = {
    let mut m = [0u64; 256];
    let mut bit = 0usize;
    while bit < 1153 { m[bit / 64] |= 1u64 << (bit % 64); bit += 1; }
    let mut g = 0usize;
    while g < 56 {
        let mut k = 186usize;
        while k < 250 {
            let b = 1153 + g * 250 + k;
            m[b / 64] |= 1u64 << (b % 64);
            k += 1;
        }
        g += 1;
    }
    let mut k = 0usize;
    while k < 256 {
        let b = 15153 + k;
        m[b / 64] |= 1u64 << (b % 64);
        k += 1;
    }
    m
};

#[inline(always)]
unsafe fn mul_xb_imm<const B: u32>(mut v: uint64x2_t, k_pair: uint64x2_t) -> uint64x2_t {
    unsafe {
        core::arch::asm!(
            "ushr {shr:v}.2d, {v:v}.2d, #{rsh}",
            "shl {v:v}.2d, {v:v}.2d, #{lsh}",
            "pmull2 {red:v}.1q, {shr:v}.2d, {k:v}.2d",
            "zip1 {red:v}.2d, {red:v}.2d, {shr:v}.2d",
            "eor {v:v}.16b, {v:v}.16b, {red:v}.16b",
            v = inout(vreg) v, k = in(vreg) k_pair, shr = out(vreg) _, red = out(vreg) _,
            lsh = const B, rsh = const (64 - B),
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    v
}

/// Fused `PMULL+EOR` on `ll`/`hh` plus single-temp in-place `PMULL+PMULL2+EOR3`
/// on `cross` (reuses dead `a_sw` and updates `acc.cross` in-place, cutting 1
/// NEON op, halving cross latency chain, and freeing 1 Q-register per call).
#[inline(always)]
unsafe fn tri_acc_eor3(acc: &mut TriNeon, a: uint64x2_t, b: uint64x2_t) {
    unsafe {
        let a_sw = swap_halves_q(a);
        let (ll, hh): (uint64x2_t, uint64x2_t);
        core::arch::asm!(
            "pmull {o:v}.1q, {a:v}.1d, {b:v}.1d",
            "eor {o:v}.16b, {o:v}.16b, {c:v}.16b",
            a = in(vreg) a, b = in(vreg) b, c = in(vreg) acc.ll, o = out(vreg) ll,
            options(nomem, nostack, preserves_flags),
        );
        acc.ll = ll;
        core::arch::asm!(
            "pmull2 {o:v}.1q, {a:v}.2d, {b:v}.2d",
            "eor {o:v}.16b, {o:v}.16b, {c:v}.16b",
            a = in(vreg) a, b = in(vreg) b, c = in(vreg) acc.hh, o = out(vreg) hh,
            options(nomem, nostack, preserves_flags),
        );
        acc.hh = hh;
        let mut cr = acc.cross;
        core::arch::asm!(
            "pmull {t:v}.1q, {a:v}.1d, {b:v}.1d",
            "pmull2 {a:v}.1q, {a:v}.2d, {b:v}.2d",
            "eor3 {c:v}.16b, {c:v}.16b, {t:v}.16b, {a:v}.16b",
            a = inout(vreg) a_sw => _, b = in(vreg) b, c = inout(vreg) cr, t = out(vreg) _,
            options(nomem, nostack, preserves_flags),
        );
        acc.cross = cr;
    }
}

#[inline(always)]
unsafe fn flush8_tri(sums_ptr: *mut TriNeon, eq_ptr: *const F128, accs: [TriNeon; 8]) {
    unsafe {
        let zero = vdupq_n_u64(0);
        let lambda = vld1q_u64(eq_ptr.cast::<u64>());
        let lambda_sw = swap_halves_q(lambda);
        for (k, acc) in accs.into_iter().enumerate() {
            let v = reduce_tri_binius_xor_q(acc.ll, acc.cross, acc.hh, zero);
            tri_acc_sw(&mut *sums_ptr.add(k), lambda, lambda_sw, v);
        }
    }
}

macro_rules! q7_idx {
    (i0, $r:literal, 0) => { concat!("ubfiz {i0}, {", $r, "}, #4, #10
") };
    (i1, $r:literal, 0) => { concat!("ubfiz {i1}, {", $r, "}, #4, #10
") };
    (i0, $r:literal, 1) => { concat!("and {i0}, {m}, {", $r, "}, lsr #6
") };
    (i1, $r:literal, 1) => { concat!("and {i1}, {m}, {", $r, "}, lsr #6
") };
    (i0, $r:literal, 2) => { concat!("and {i0}, {m}, {", $r, "}, lsr #15
") };
    (i1, $r:literal, 2) => { concat!("and {i1}, {m}, {", $r, "}, lsr #15
") };
    (i0, $r:literal, 3) => { concat!("and {i0}, {m}, {", $r, "}, lsr #24
") };
    (i1, $r:literal, 3) => { concat!("and {i1}, {m}, {", $r, "}, lsr #24
") };
    (i0, $r:literal, 4) => { concat!("and {i0}, {m}, {", $r, "}, lsr #33
") };
    (i1, $r:literal, 4) => { concat!("and {i1}, {m}, {", $r, "}, lsr #33
") };
    (i0, $r:literal, 5) => { concat!("and {i0}, {m}, {", $r, "}, lsr #42
") };
    (i1, $r:literal, 5) => { concat!("and {i1}, {m}, {", $r, "}, lsr #42
") };
    (i0, $r:literal, 6) => { concat!("and {i0}, {m}, {", $r, "}, lsr #51
") };
    (i1, $r:literal, 6) => { concat!("and {i1}, {m}, {", $r, "}, lsr #51
") };
}

macro_rules! q8_idx {
    (i0, $r:literal, 0) => { concat!("ubfiz {i0}, {", $r, "}, #4, #8
") };
    (i1, $r:literal, 0) => { concat!("ubfiz {i1}, {", $r, "}, #4, #8
") };
    (i0, $r:literal, 1) => { concat!("and {i0}, {m}, {", $r, "}, lsr #4
") };
    (i1, $r:literal, 1) => { concat!("and {i1}, {m}, {", $r, "}, lsr #4
") };
    (i0, $r:literal, 2) => { concat!("and {i0}, {m}, {", $r, "}, lsr #12
") };
    (i1, $r:literal, 2) => { concat!("and {i1}, {m}, {", $r, "}, lsr #12
") };
    (i0, $r:literal, 3) => { concat!("and {i0}, {m}, {", $r, "}, lsr #20
") };
    (i1, $r:literal, 3) => { concat!("and {i1}, {m}, {", $r, "}, lsr #20
") };
    (i0, $r:literal, 4) => { concat!("and {i0}, {m}, {", $r, "}, lsr #28
") };
    (i1, $r:literal, 4) => { concat!("and {i1}, {m}, {", $r, "}, lsr #28
") };
    (i0, $r:literal, 5) => { concat!("and {i0}, {m}, {", $r, "}, lsr #36
") };
    (i1, $r:literal, 5) => { concat!("and {i1}, {m}, {", $r, "}, lsr #36
") };
    (i0, $r:literal, 6) => { concat!("and {i0}, {m}, {", $r, "}, lsr #44
") };
    (i1, $r:literal, 6) => { concat!("and {i1}, {m}, {", $r, "}, lsr #44
") };
    (i0, $r:literal, 7) => { concat!("and {i0}, {m}, {", $r, "}, lsr #52
") };
    (i1, $r:literal, 7) => { concat!("and {i1}, {m}, {", $r, "}, lsr #52
") };
}

macro_rules! q_pair {
    ($im:ident, $o:literal, $r:literal, $a:tt, $b:tt) => {
        concat!(
            $im!(i0, $r, $a),
            $im!(i1, $r, $b),
            "ldr {t0:q}, [{p", stringify!($a), "}, {i0}]
",
            "ldr {t1:q}, [{p", stringify!($b), "}, {i1}]
",
            "eor3 {", $o, ":v}.16b, {", $o, ":v}.16b, {t0:v}.16b, {t1:v}.16b
"
        )
    };
}

macro_rules! q_rem2 {
    ($im:ident, $o0:literal, $r0:literal, $p0:tt, $o1:literal, $r1:literal, $p1:tt) => {
        concat!(
            $im!(i0, $r0, $p0),
            $im!(i1, $r1, $p1),
            "ldr {t0:q}, [{p", stringify!($p0), "}, {i0}]
",
            "ldr {t1:q}, [{p", stringify!($p1), "}, {i1}]
",
            "eor {", $o0, ":v}.16b, {", $o0, ":v}.16b, {t0:v}.16b
",
            "eor {", $o1, ":v}.16b, {", $o1, ":v}.16b, {t1:v}.16b
"
        )
    };
}

macro_rules! q_rem1 {
    ($im:ident, $o0:literal, $r0:literal, $p0:tt) => {
        concat!(
            $im!(i0, $r0, $p0),
            "ldr {t0:q}, [{p", stringify!($p0), "}, {i0}]
",
            "eor {", $o0, ":v}.16b, {", $o0, ":v}.16b, {t0:v}.16b
"
        )
    };
}

macro_rules! q_init_b {
    (q7, full, one) => {
        concat!(
            "ubfiz {i0}, {ra0}, #4, #10
ubfiz {i1}, {ra1}, #4, #10
",
            "ldr {a0:q}, [{p0}, {i0}]
ldr {a1:q}, [{p0}, {i1}]
",
            "ubfiz {i0}, {rb0}, #4, #10
ldr {b0:q}, [{p0}, {i0}]
",
            "mov {i0:w}, #1
fmov {b1:d}, {i0}
"
        )
    };
    (q7, one, full) => {
        concat!(
            "ubfiz {i0}, {ra0}, #4, #10
ubfiz {i1}, {ra1}, #4, #10
",
            "ldr {a0:q}, [{p0}, {i0}]
ldr {a1:q}, [{p0}, {i1}]
",
            "ubfiz {i0}, {rb1}, #4, #10
ldr {b1:q}, [{p0}, {i0}]
",
            "mov {i0:w}, #1
fmov {b0:d}, {i0}
"
        )
    };
    (q7, one, one) => {
        concat!(
            "ubfiz {i0}, {ra0}, #4, #10
ubfiz {i1}, {ra1}, #4, #10
",
            "ldr {a0:q}, [{p0}, {i0}]
ldr {a1:q}, [{p0}, {i1}]
",
            "mov {i0:w}, #1
fmov {b0:d}, {i0}
fmov {b1:d}, {i0}
"
        )
    };
    (q8, full, one) => {
        concat!(
            "ubfiz {i0}, {ra0}, #4, #8
ubfiz {i1}, {ra1}, #4, #8
",
            "ldr {a0:q}, [{p0}, {i0}]
ldr {a1:q}, [{p0}, {i1}]
",
            "ubfiz {i0}, {rb0}, #4, #8
ldr {b0:q}, [{p0}, {i0}]
",
            "mov {i0:w}, #1
fmov {b1:d}, {i0}
"
        )
    };
    (q8, one, full) => {
        concat!(
            "ubfiz {i0}, {ra0}, #4, #8
ubfiz {i1}, {ra1}, #4, #8
",
            "ldr {a0:q}, [{p0}, {i0}]
ldr {a1:q}, [{p0}, {i1}]
",
            "ubfiz {i0}, {rb1}, #4, #8
ldr {b1:q}, [{p0}, {i0}]
",
            "mov {i0:w}, #1
fmov {b0:d}, {i0}
"
        )
    };
    (q8, one, one) => {
        concat!(
            "ubfiz {i0}, {ra0}, #4, #8
ubfiz {i1}, {ra1}, #4, #8
",
            "ldr {a0:q}, [{p0}, {i0}]
ldr {a1:q}, [{p0}, {i1}]
",
            "mov {i0:w}, #1
fmov {b0:d}, {i0}
fmov {b1:d}, {i0}
"
        )
    };
}

macro_rules! run_q7_f4 {
    ($tbl:expr, $ra0:expr, $ra1:expr, $rb0:expr, $rb1:expr, $body:expr) => {{
        let (a0, a1, b0, b1): (uint64x2_t, uint64x2_t, uint64x2_t, uint64x2_t);
        let p0 = $tbl;
        let p1 = $tbl.add(FOLD7_BASES[1] * 16);
        let p2 = $tbl.add(FOLD7_BASES[2] * 16);
        let p3 = $tbl.add(FOLD7_BASES[3] * 16);
        let p4 = $tbl.add(FOLD7_BASES[4] * 16);
        let p5 = $tbl.add(FOLD7_BASES[5] * 16);
        let p6 = $tbl.add(FOLD7_BASES[6] * 16);
        core::arch::asm!(
            $body,
            p0 = in(reg) p0, p1 = in(reg) p1, p2 = in(reg) p2, p3 = in(reg) p3,
            p4 = in(reg) p4, p5 = in(reg) p5, p6 = in(reg) p6,
            m = in(reg) Q7_INDEX_MASK,
            ra0 = in(reg) $ra0, ra1 = in(reg) $ra1, rb0 = in(reg) $rb0, rb1 = in(reg) $rb1,
            i0 = out(reg) _, i1 = out(reg) _,
            a0 = out(vreg) a0, a1 = out(vreg) a1, b0 = out(vreg) b0, b1 = out(vreg) b1,
            t0 = out(vreg) _, t1 = out(vreg) _,
            options(pure, readonly, nostack, preserves_flags),
        );
        (a0, a1, b0, b1)
    }};
}

macro_rules! run_q8_f4 {
    ($tbl:expr, $ra0:expr, $ra1:expr, $rb0:expr, $rb1:expr, $body:expr) => {{
        const S: usize = 256 * 16;
        let (a0, a1, b0, b1): (uint64x2_t, uint64x2_t, uint64x2_t, uint64x2_t);
        let p0 = $tbl; let p1 = $tbl.add(S); let p2 = $tbl.add(2*S); let p3 = $tbl.add(3*S);
        let p4 = $tbl.add(4*S); let p5 = $tbl.add(5*S); let p6 = $tbl.add(6*S); let p7 = $tbl.add(7*S);
        core::arch::asm!(
            $body,
            p0 = in(reg) p0, p1 = in(reg) p1, p2 = in(reg) p2, p3 = in(reg) p3,
            p4 = in(reg) p4, p5 = in(reg) p5, p6 = in(reg) p6, p7 = in(reg) p7,
            m = in(reg) Q_INDEX_MASK,
            ra0 = in(reg) $ra0, ra1 = in(reg) $ra1, rb0 = in(reg) $rb0, rb1 = in(reg) $rb1,
            i0 = out(reg) _, i1 = out(reg) _,
            a0 = out(vreg) a0, a1 = out(vreg) a1, b0 = out(vreg) b0, b1 = out(vreg) b1,
            t0 = out(vreg) _, t1 = out(vreg) _,
            options(pure, readonly, nostack, preserves_flags),
        );
        (a0, a1, b0, b1)
    }};
}

macro_rules! run_q7_f2 {
    ($tbl:expr, $ra:expr, $rb:expr, $body:expr) => {{
        let (ao, bo): (uint64x2_t, uint64x2_t);
        let p0 = $tbl;
        let p1 = $tbl.add(FOLD7_BASES[1] * 16);
        let p2 = $tbl.add(FOLD7_BASES[2] * 16);
        let p3 = $tbl.add(FOLD7_BASES[3] * 16);
        let p4 = $tbl.add(FOLD7_BASES[4] * 16);
        let p5 = $tbl.add(FOLD7_BASES[5] * 16);
        let p6 = $tbl.add(FOLD7_BASES[6] * 16);
        core::arch::asm!(
            $body,
            p0 = in(reg) p0, p1 = in(reg) p1, p2 = in(reg) p2, p3 = in(reg) p3,
            p4 = in(reg) p4, p5 = in(reg) p5, p6 = in(reg) p6,
            m = in(reg) Q7_INDEX_MASK,
            ra = in(reg) $ra, rb = in(reg) $rb,
            i0 = out(reg) _, i1 = out(reg) _,
            ao = out(vreg) ao, bo = out(vreg) bo,
            t0 = out(vreg) _, t1 = out(vreg) _,
            options(pure, readonly, nostack, preserves_flags),
        );
        (ao, bo)
    }};
}

macro_rules! run_q8_f2 {
    ($tbl:expr, $ra:expr, $rb:expr, $body:expr) => {{
        const S: usize = 256 * 16;
        let (ao, bo): (uint64x2_t, uint64x2_t);
        let p0 = $tbl; let p1 = $tbl.add(S); let p2 = $tbl.add(2*S); let p3 = $tbl.add(3*S);
        let p4 = $tbl.add(4*S); let p5 = $tbl.add(5*S); let p6 = $tbl.add(6*S); let p7 = $tbl.add(7*S);
        core::arch::asm!(
            $body,
            p0 = in(reg) p0, p1 = in(reg) p1, p2 = in(reg) p2, p3 = in(reg) p3,
            p4 = in(reg) p4, p5 = in(reg) p5, p6 = in(reg) p6, p7 = in(reg) p7,
            m = in(reg) Q_INDEX_MASK,
            ra = in(reg) $ra, rb = in(reg) $rb,
            i0 = out(reg) _, i1 = out(reg) _,
            ao = out(vreg) ao, bo = out(vreg) bo,
            t0 = out(vreg) _, t1 = out(vreg) _,
            options(pure, readonly, nostack, preserves_flags),
        );
        (ao, bo)
    }};
}

macro_rules! p7 { ($o:literal, $r:literal, $a:tt, $b:tt) => { q_pair!(q7_idx, $o, $r, $a, $b) }; }
macro_rules! p8 { ($o:literal, $r:literal, $a:tt, $b:tt) => { q_pair!(q8_idx, $o, $r, $a, $b) }; }
macro_rules! a7 { ($a:tt, $b:tt) => { concat!(p7!("a0","ra0",$a,$b), p7!("a1","ra1",$a,$b)) }; }
macro_rules! a8 { ($a:tt, $b:tt) => { concat!(p8!("a0","ra0",$a,$b), p8!("a1","ra1",$a,$b)) }; }
macro_rules! r7_1 { ($o:literal, $r:literal, $p:tt) => { q_rem1!(q7_idx, $o, $r, $p) }; }
macro_rules! r7_2 { ($o0:literal, $r0:literal, $p0:tt, $o1:literal, $r1:literal, $p1:tt) => { q_rem2!(q7_idx, $o0, $r0, $p0, $o1, $r1, $p1) }; }
macro_rules! r8_1 { ($o:literal, $r:literal, $p:tt) => { q_rem1!(q8_idx, $o, $r, $p) }; }
macro_rules! r8_2 { ($o0:literal, $r0:literal, $p0:tt, $o1:literal, $r1:literal, $p1:tt) => { q_rem2!(q8_idx, $o0, $r0, $p0, $o1, $r1, $p1) }; }

#[inline(always)]
unsafe fn fold4_bstatic<
    const F7: bool, const VM0_7: u8, const VM1_7: u8, const VM0_8: u8, const VM1_8: u8,
>(tbl: *const u8, a0c: u64, a1c: u64, b0c: u64, b1c: u64) -> (uint64x2_t, uint64x2_t, uint64x2_t, uint64x2_t) {
    unsafe {
        if F7 {
            let r0 = if VM0_7 == 0x7f { b0c } else { !b0c };
            let r1 = if VM1_7 == 0x7f { b1c } else { !b1c };
            match (VM0_7, VM1_7) {
                (0x7f, 0x7f) => r2_fold_four_rows_sel::<true, true>(tbl, a0c, a1c, b0c, b1c),
                (0x01, 0x7f) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, one, full), a7!(1,2), p7!("b1", "rb1", 1, 2), a7!(3,4), p7!("b1", "rb1", 3, 4), a7!(5,6), p7!("b1", "rb1", 5, 6), r7_1!("b0", "rb0", 0))),
                (0x03, 0x7e) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, one, one), a7!(1,2), p7!("b0", "rb0", 0, 1), p7!("b1", "rb1", 1, 2), a7!(3,4), p7!("b1", "rb1", 3, 4), a7!(5,6), p7!("b1", "rb1", 5, 6))),
                (0x07, 0x7c) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, one, one), a7!(1,2), p7!("b0", "rb0", 0, 1), p7!("b1", "rb1", 2, 3), a7!(3,4), p7!("b1", "rb1", 4, 5), a7!(5,6), r7_2!("b0", "rb0", 2, "b1", "rb1", 6))),
                (0x0f, 0x78) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, one, one), a7!(1,2), p7!("b0", "rb0", 0, 1), p7!("b1", "rb1", 3, 4), a7!(3,4), p7!("b0", "rb0", 2, 3), p7!("b1", "rb1", 5, 6), a7!(5,6))),
                (0x1f, 0x70) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, one, one), a7!(1,2), p7!("b0", "rb0", 0, 1), p7!("b1", "rb1", 4, 5), a7!(3,4), p7!("b0", "rb0", 2, 3), a7!(5,6), r7_2!("b0", "rb0", 4, "b1", "rb1", 6))),
                (0x3f, 0x60) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, one, one), a7!(1,2), p7!("b0", "rb0", 0, 1), p7!("b1", "rb1", 5, 6), a7!(3,4), p7!("b0", "rb0", 2, 3), a7!(5,6), p7!("b0", "rb0", 4, 5))),
                (0x40, 0x7f) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, one, full), a7!(1,2), p7!("b1", "rb1", 1, 2), a7!(3,4), p7!("b1", "rb1", 3, 4), a7!(5,6), p7!("b1", "rb1", 5, 6), r7_1!("b0", "rb0", 6))),
                (0x60, 0x7f) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, one, full), a7!(1,2), p7!("b0", "rb0", 5, 6), p7!("b1", "rb1", 1, 2), a7!(3,4), p7!("b1", "rb1", 3, 4), a7!(5,6), p7!("b1", "rb1", 5, 6))),
                (0x70, 0x7f) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, one, full), a7!(1,2), p7!("b0", "rb0", 4, 5), p7!("b1", "rb1", 1, 2), a7!(3,4), p7!("b1", "rb1", 3, 4), a7!(5,6), p7!("b1", "rb1", 5, 6), r7_1!("b0", "rb0", 6))),
                (0x78, 0x7f) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, one, full), a7!(1,2), p7!("b0", "rb0", 3, 4), p7!("b1", "rb1", 1, 2), a7!(3,4), p7!("b0", "rb0", 5, 6), p7!("b1", "rb1", 3, 4), a7!(5,6), p7!("b1", "rb1", 5, 6))),
                (0x7c, 0x7f) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, one, full), a7!(1,2), p7!("b0", "rb0", 2, 3), p7!("b1", "rb1", 1, 2), a7!(3,4), p7!("b0", "rb0", 4, 5), p7!("b1", "rb1", 3, 4), a7!(5,6), p7!("b1", "rb1", 5, 6), r7_1!("b0", "rb0", 6))),
                (0x7e, 0x7f) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, one, full), a7!(1,2), p7!("b0", "rb0", 1, 2), p7!("b1", "rb1", 1, 2), a7!(3,4), p7!("b0", "rb0", 3, 4), p7!("b1", "rb1", 3, 4), a7!(5,6), p7!("b0", "rb0", 5, 6), p7!("b1", "rb1", 5, 6))),
                (0x7f, 0x01) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, full, one), a7!(1,2), p7!("b0", "rb0", 1, 2), a7!(3,4), p7!("b0", "rb0", 3, 4), a7!(5,6), p7!("b0", "rb0", 5, 6), r7_1!("b1", "rb1", 0))),
                (0x7f, 0x03) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, full, one), a7!(1,2), p7!("b0", "rb0", 1, 2), p7!("b1", "rb1", 0, 1), a7!(3,4), p7!("b0", "rb0", 3, 4), a7!(5,6), p7!("b0", "rb0", 5, 6))),
                (0x7f, 0x07) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, full, one), a7!(1,2), p7!("b0", "rb0", 1, 2), p7!("b1", "rb1", 0, 1), a7!(3,4), p7!("b0", "rb0", 3, 4), a7!(5,6), p7!("b0", "rb0", 5, 6), r7_1!("b1", "rb1", 2))),
                (0x7f, 0x0f) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, full, one), a7!(1,2), p7!("b0", "rb0", 1, 2), p7!("b1", "rb1", 0, 1), a7!(3,4), p7!("b0", "rb0", 3, 4), p7!("b1", "rb1", 2, 3), a7!(5,6), p7!("b0", "rb0", 5, 6))),
                (0x7f, 0x1f) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, full, one), a7!(1,2), p7!("b0", "rb0", 1, 2), p7!("b1", "rb1", 0, 1), a7!(3,4), p7!("b0", "rb0", 3, 4), p7!("b1", "rb1", 2, 3), a7!(5,6), p7!("b0", "rb0", 5, 6), r7_1!("b1", "rb1", 4))),
                (0x7f, 0x3f) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, full, one), a7!(1,2), p7!("b0", "rb0", 1, 2), p7!("b1", "rb1", 0, 1), a7!(3,4), p7!("b0", "rb0", 3, 4), p7!("b1", "rb1", 2, 3), a7!(5,6), p7!("b0", "rb0", 5, 6), p7!("b1", "rb1", 4, 5))),
                (0x7f, 0x40) => run_q7_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q7, full, one), a7!(1,2), p7!("b0", "rb0", 1, 2), a7!(3,4), p7!("b0", "rb0", 3, 4), a7!(5,6), p7!("b0", "rb0", 5, 6), r7_1!("b1", "rb1", 6))),
                _ => unreachable!(),
            }
        } else {
            let r0 = if VM0_8 == 0xff { b0c } else { !b0c };
            let r1 = if VM1_8 == 0xff { b1c } else { !b1c };
            match (VM0_8, VM1_8) {
                (0xff, 0xff) => r2_fold_four_rows_sel::<false, true>(tbl, a0c, a1c, b0c, b1c),
                (0x01, 0xff) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, one, full), a8!(1,2), p8!("b1", "rb1", 1, 2), a8!(3,4), p8!("b1", "rb1", 3, 4), a8!(5,6), p8!("b1", "rb1", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_2!("b0", "rb0", 0, "b1", "rb1", 7))),
                (0x03, 0xfe) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, one, one), a8!(1,2), p8!("b0", "rb0", 0, 1), p8!("b1", "rb1", 1, 2), a8!(3,4), p8!("b1", "rb1", 3, 4), a8!(5,6), p8!("b1", "rb1", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_1!("b1", "rb1", 7))),
                (0x07, 0xfc) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, one, one), a8!(1,2), p8!("b0", "rb0", 0, 1), p8!("b1", "rb1", 2, 3), a8!(3,4), p8!("b1", "rb1", 4, 5), a8!(5,6), p8!("b1", "rb1", 6, 7), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_1!("b0", "rb0", 2))),
                (0x0f, 0xf8) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, one, one), a8!(1,2), p8!("b0", "rb0", 0, 1), p8!("b1", "rb1", 3, 4), a8!(3,4), p8!("b0", "rb0", 2, 3), p8!("b1", "rb1", 5, 6), a8!(5,6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_1!("b1", "rb1", 7))),
                (0x1f, 0xf0) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, one, one), a8!(1,2), p8!("b0", "rb0", 0, 1), p8!("b1", "rb1", 4, 5), a8!(3,4), p8!("b0", "rb0", 2, 3), p8!("b1", "rb1", 6, 7), a8!(5,6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_1!("b0", "rb0", 4))),
                (0x3f, 0xe0) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, one, one), a8!(1,2), p8!("b0", "rb0", 0, 1), p8!("b1", "rb1", 5, 6), a8!(3,4), p8!("b0", "rb0", 2, 3), a8!(5,6), p8!("b0", "rb0", 4, 5), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_1!("b1", "rb1", 7))),
                (0x7f, 0xc0) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, one, one), a8!(1,2), p8!("b0", "rb0", 0, 1), p8!("b1", "rb1", 6, 7), a8!(3,4), p8!("b0", "rb0", 2, 3), a8!(5,6), p8!("b0", "rb0", 4, 5), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_1!("b0", "rb0", 6))),
                (0x80, 0xff) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, one, full), a8!(1,2), p8!("b1", "rb1", 1, 2), a8!(3,4), p8!("b1", "rb1", 3, 4), a8!(5,6), p8!("b1", "rb1", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_2!("b0", "rb0", 7, "b1", "rb1", 7))),
                (0xc0, 0xff) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, one, full), a8!(1,2), p8!("b0", "rb0", 6, 7), p8!("b1", "rb1", 1, 2), a8!(3,4), p8!("b1", "rb1", 3, 4), a8!(5,6), p8!("b1", "rb1", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_1!("b1", "rb1", 7))),
                (0xe0, 0xff) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, one, full), a8!(1,2), p8!("b0", "rb0", 5, 6), p8!("b1", "rb1", 1, 2), a8!(3,4), p8!("b1", "rb1", 3, 4), a8!(5,6), p8!("b1", "rb1", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_2!("b0", "rb0", 7, "b1", "rb1", 7))),
                (0xf0, 0xff) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, one, full), a8!(1,2), p8!("b0", "rb0", 4, 5), p8!("b1", "rb1", 1, 2), a8!(3,4), p8!("b0", "rb0", 6, 7), p8!("b1", "rb1", 3, 4), a8!(5,6), p8!("b1", "rb1", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_1!("b1", "rb1", 7))),
                (0xf8, 0xff) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, one, full), a8!(1,2), p8!("b0", "rb0", 3, 4), p8!("b1", "rb1", 1, 2), a8!(3,4), p8!("b0", "rb0", 5, 6), p8!("b1", "rb1", 3, 4), a8!(5,6), p8!("b1", "rb1", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_2!("b0", "rb0", 7, "b1", "rb1", 7))),
                (0xfc, 0xff) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, one, full), a8!(1,2), p8!("b0", "rb0", 2, 3), p8!("b1", "rb1", 1, 2), a8!(3,4), p8!("b0", "rb0", 4, 5), p8!("b1", "rb1", 3, 4), a8!(5,6), p8!("b0", "rb0", 6, 7), p8!("b1", "rb1", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_1!("b1", "rb1", 7))),
                (0xfe, 0xff) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, one, full), a8!(1,2), p8!("b0", "rb0", 1, 2), p8!("b1", "rb1", 1, 2), a8!(3,4), p8!("b0", "rb0", 3, 4), p8!("b1", "rb1", 3, 4), a8!(5,6), p8!("b0", "rb0", 5, 6), p8!("b1", "rb1", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_2!("b0", "rb0", 7, "b1", "rb1", 7))),
                (0xff, 0x01) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, full, one), a8!(1,2), p8!("b0", "rb0", 1, 2), a8!(3,4), p8!("b0", "rb0", 3, 4), a8!(5,6), p8!("b0", "rb0", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_2!("b0", "rb0", 7, "b1", "rb1", 0))),
                (0xff, 0x03) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, full, one), a8!(1,2), p8!("b0", "rb0", 1, 2), p8!("b1", "rb1", 0, 1), a8!(3,4), p8!("b0", "rb0", 3, 4), a8!(5,6), p8!("b0", "rb0", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_1!("b0", "rb0", 7))),
                (0xff, 0x07) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, full, one), a8!(1,2), p8!("b0", "rb0", 1, 2), p8!("b1", "rb1", 0, 1), a8!(3,4), p8!("b0", "rb0", 3, 4), a8!(5,6), p8!("b0", "rb0", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_2!("b0", "rb0", 7, "b1", "rb1", 2))),
                (0xff, 0x0f) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, full, one), a8!(1,2), p8!("b0", "rb0", 1, 2), p8!("b1", "rb1", 0, 1), a8!(3,4), p8!("b0", "rb0", 3, 4), p8!("b1", "rb1", 2, 3), a8!(5,6), p8!("b0", "rb0", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_1!("b0", "rb0", 7))),
                (0xff, 0x1f) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, full, one), a8!(1,2), p8!("b0", "rb0", 1, 2), p8!("b1", "rb1", 0, 1), a8!(3,4), p8!("b0", "rb0", 3, 4), p8!("b1", "rb1", 2, 3), a8!(5,6), p8!("b0", "rb0", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_2!("b0", "rb0", 7, "b1", "rb1", 4))),
                (0xff, 0x3f) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, full, one), a8!(1,2), p8!("b0", "rb0", 1, 2), p8!("b1", "rb1", 0, 1), a8!(3,4), p8!("b0", "rb0", 3, 4), p8!("b1", "rb1", 2, 3), a8!(5,6), p8!("b0", "rb0", 5, 6), p8!("b1", "rb1", 4, 5), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_1!("b0", "rb0", 7))),
                (0xff, 0x7f) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, full, one), a8!(1,2), p8!("b0", "rb0", 1, 2), p8!("b1", "rb1", 0, 1), a8!(3,4), p8!("b0", "rb0", 3, 4), p8!("b1", "rb1", 2, 3), a8!(5,6), p8!("b0", "rb0", 5, 6), p8!("b1", "rb1", 4, 5), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_2!("b0", "rb0", 7, "b1", "rb1", 6))),
                (0xff, 0x80) => run_q8_f4!(tbl, a0c, a1c, r0, r1, concat!(q_init_b!(q8, full, one), a8!(1,2), p8!("b0", "rb0", 1, 2), a8!(3,4), p8!("b0", "rb0", 3, 4), a8!(5,6), p8!("b0", "rb0", 5, 6), r8_2!("a0", "ra0", 7, "a1", "ra1", 7), r8_2!("b0", "rb0", 7, "b1", "rb1", 7))),
                _ => unreachable!(),
            }
        }
    }
}

#[inline(always)]
unsafe fn fold2_bstatic<const F7: bool, const VM_7: u8, const VM_8: u8>(
    tbl: *const u8, ac: u64, bc: u64,
) -> (uint64x2_t, uint64x2_t) {
    unsafe {
        if F7 {
            match VM_7 {
                0x7f => r2_fold_two_rows_sel::<true, true>(tbl, ac, bc),
                0x01 => run_q7_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #10\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p7!("ao", "ra", 1, 2), p7!("ao", "ra", 3, 4), p7!("ao", "ra", 5, 6), r7_1!("bo", "rb", 0))),
                0x03 => run_q7_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #10\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p7!("ao", "ra", 1, 2), p7!("bo", "rb", 0, 1), p7!("ao", "ra", 3, 4), p7!("ao", "ra", 5, 6))),
                0x07 => run_q7_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #10\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p7!("ao", "ra", 1, 2), p7!("bo", "rb", 0, 1), p7!("ao", "ra", 3, 4), p7!("ao", "ra", 5, 6), r7_1!("bo", "rb", 2))),
                0x0f => run_q7_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #10\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p7!("ao", "ra", 1, 2), p7!("bo", "rb", 0, 1), p7!("ao", "ra", 3, 4), p7!("bo", "rb", 2, 3), p7!("ao", "ra", 5, 6))),
                0x1f => run_q7_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #10\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p7!("ao", "ra", 1, 2), p7!("bo", "rb", 0, 1), p7!("ao", "ra", 3, 4), p7!("bo", "rb", 2, 3), p7!("ao", "ra", 5, 6), r7_1!("bo", "rb", 4))),
                0x3f => run_q7_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #10\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p7!("ao", "ra", 1, 2), p7!("bo", "rb", 0, 1), p7!("ao", "ra", 3, 4), p7!("bo", "rb", 2, 3), p7!("ao", "ra", 5, 6), p7!("bo", "rb", 4, 5))),
                0x40 => run_q7_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #10\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p7!("ao", "ra", 1, 2), p7!("ao", "ra", 3, 4), p7!("ao", "ra", 5, 6), r7_1!("bo", "rb", 6))),
                0x60 => run_q7_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #10\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p7!("ao", "ra", 1, 2), p7!("bo", "rb", 5, 6), p7!("ao", "ra", 3, 4), p7!("ao", "ra", 5, 6))),
                0x70 => run_q7_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #10\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p7!("ao", "ra", 1, 2), p7!("bo", "rb", 4, 5), p7!("ao", "ra", 3, 4), p7!("ao", "ra", 5, 6), r7_1!("bo", "rb", 6))),
                0x78 => run_q7_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #10\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p7!("ao", "ra", 1, 2), p7!("bo", "rb", 3, 4), p7!("ao", "ra", 3, 4), p7!("bo", "rb", 5, 6), p7!("ao", "ra", 5, 6))),
                0x7c => run_q7_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #10\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p7!("ao", "ra", 1, 2), p7!("bo", "rb", 2, 3), p7!("ao", "ra", 3, 4), p7!("bo", "rb", 4, 5), p7!("ao", "ra", 5, 6), r7_1!("bo", "rb", 6))),
                0x7e => run_q7_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #10\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p7!("ao", "ra", 1, 2), p7!("bo", "rb", 1, 2), p7!("ao", "ra", 3, 4), p7!("bo", "rb", 3, 4), p7!("ao", "ra", 5, 6), p7!("bo", "rb", 5, 6))),
                _ => unreachable!(),
            }
        } else {
            match VM_8 {
                0xff => r2_fold_two_rows_sel::<false, true>(tbl, ac, bc),
                0x01 => run_q8_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #8\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p8!("ao", "ra", 1, 2), p8!("ao", "ra", 3, 4), p8!("ao", "ra", 5, 6), r8_2!("ao", "ra", 7, "bo", "rb", 0))),
                0x03 => run_q8_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #8\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p8!("ao", "ra", 1, 2), p8!("bo", "rb", 0, 1), p8!("ao", "ra", 3, 4), p8!("ao", "ra", 5, 6), r8_1!("ao", "ra", 7))),
                0x07 => run_q8_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #8\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p8!("ao", "ra", 1, 2), p8!("bo", "rb", 0, 1), p8!("ao", "ra", 3, 4), p8!("ao", "ra", 5, 6), r8_2!("ao", "ra", 7, "bo", "rb", 2))),
                0x0f => run_q8_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #8\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p8!("ao", "ra", 1, 2), p8!("bo", "rb", 0, 1), p8!("ao", "ra", 3, 4), p8!("bo", "rb", 2, 3), p8!("ao", "ra", 5, 6), r8_1!("ao", "ra", 7))),
                0x1f => run_q8_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #8\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p8!("ao", "ra", 1, 2), p8!("bo", "rb", 0, 1), p8!("ao", "ra", 3, 4), p8!("bo", "rb", 2, 3), p8!("ao", "ra", 5, 6), r8_2!("ao", "ra", 7, "bo", "rb", 4))),
                0x3f => run_q8_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #8\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p8!("ao", "ra", 1, 2), p8!("bo", "rb", 0, 1), p8!("ao", "ra", 3, 4), p8!("bo", "rb", 2, 3), p8!("ao", "ra", 5, 6), p8!("bo", "rb", 4, 5), r8_1!("ao", "ra", 7))),
                0x7f => run_q8_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #8\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p8!("ao", "ra", 1, 2), p8!("bo", "rb", 0, 1), p8!("ao", "ra", 3, 4), p8!("bo", "rb", 2, 3), p8!("ao", "ra", 5, 6), p8!("bo", "rb", 4, 5), r8_2!("ao", "ra", 7, "bo", "rb", 6))),
                0x80 => run_q8_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #8\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p8!("ao", "ra", 1, 2), p8!("ao", "ra", 3, 4), p8!("ao", "ra", 5, 6), r8_2!("ao", "ra", 7, "bo", "rb", 7))),
                0xc0 => run_q8_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #8\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p8!("ao", "ra", 1, 2), p8!("bo", "rb", 6, 7), p8!("ao", "ra", 3, 4), p8!("ao", "ra", 5, 6), r8_1!("ao", "ra", 7))),
                0xe0 => run_q8_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #8\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p8!("ao", "ra", 1, 2), p8!("bo", "rb", 5, 6), p8!("ao", "ra", 3, 4), p8!("ao", "ra", 5, 6), r8_2!("ao", "ra", 7, "bo", "rb", 7))),
                0xf0 => run_q8_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #8\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p8!("ao", "ra", 1, 2), p8!("bo", "rb", 4, 5), p8!("ao", "ra", 3, 4), p8!("bo", "rb", 6, 7), p8!("ao", "ra", 5, 6), r8_1!("ao", "ra", 7))),
                0xf8 => run_q8_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #8\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p8!("ao", "ra", 1, 2), p8!("bo", "rb", 3, 4), p8!("ao", "ra", 3, 4), p8!("bo", "rb", 5, 6), p8!("ao", "ra", 5, 6), r8_2!("ao", "ra", 7, "bo", "rb", 7))),
                0xfc => run_q8_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #8\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p8!("ao", "ra", 1, 2), p8!("bo", "rb", 2, 3), p8!("ao", "ra", 3, 4), p8!("bo", "rb", 4, 5), p8!("ao", "ra", 5, 6), p8!("bo", "rb", 6, 7), r8_1!("ao", "ra", 7))),
                0xfe => run_q8_f2!(tbl, ac, !bc, concat!("ubfiz {i0}, {ra}, #4, #8\nldr {ao:q}, [{p0}, {i0}]\nmov {i0:w}, #1\nfmov {bo:d}, {i0}\n", p8!("ao", "ra", 1, 2), p8!("bo", "rb", 1, 2), p8!("ao", "ra", 3, 4), p8!("bo", "rb", 3, 4), p8!("ao", "ra", 5, 6), p8!("bo", "rb", 5, 6), r8_2!("ao", "ra", 7, "bo", "rb", 7))),
                _ => unreachable!(),
            }
        }
    }
}

/// Rho-factored Even/Odd split round-two static-B walk.
///
/// Within each 32-group window (`first`, `first + 32`), `r2_full_xb_rho_prep`
/// guarantees `eq_lo[2*(first + 2*b + t) + 1] = eq_lo[2*(first + t) + 1] * x^b`
/// for `t in {0, 1}`, `b in 0..16`. Splitting each window into an even pass
/// flushed with `eq_lo[2*first + 1]` and an odd pass flushed with
/// `eq_lo[2*first + 3]` eliminates all 108 `mul_prep86_seeded_q_3reg_kpair`
/// calls and 54 `rho_prep` loads per block (using 5-op `mul_xb_imm` on both
/// parities) while cutting Q-register spills nearly in half and replacing
/// `cross` double-`eor` with single-temp in-place `eor3`.
#[inline(never)]
#[target_feature(enable = "aes")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn fold_round2_compact_chunk_neon_lookahead_8_xb_ranked_bstatic_impl<
    const F7: bool,
>(
    table_data: *const u8,
    a_packed: *const u8,
    b_packed: *const u8,
    anchors: *mut F128,
    deltas: *mut u8,
    eq_lo: *const F128,
    _rho_prep: *const F128,
    lo_size: usize,
    sums_io: &mut [TriNeon; 8],
    head_ok_io: &mut bool,
) {
    unsafe {
        assert!(lo_size.is_multiple_of(128));
        let n_blocks = lo_size / 128;
        if n_blocks == 0 { return; }
        let sums_ptr = sums_io.as_mut_ptr();
        let k_pair = vcombine_u64(vdup_n_u64(0x86), vdup_n_u64(0x87));
        let mut head_ok = *head_ok_io;
        let (mut pa_blk, mut pb_blk, mut pn_blk, mut pd_blk, mut eq_p) =
            (a_packed, b_packed, anchors, deltas, eq_lo.add(1));

        macro_rules! mul_xb0 {
            (0, $v:expr) => { $v };
            ($b:literal, $v:expr) => { mul_xb_imm::<$b>($v, k_pair) };
        }
        macro_rules! tri_op {
            (true,  $acc:expr, $a:expr, $b:expr) => { tri_set_q($acc, $a, $b) };
            (false, $acc:expr, $a:expr, $b:expr) => { tri_acc_eor3($acc, $a, $b) };
        }
        macro_rules! grp_step {
            ($first:tt, $pa:ident, $pb:ident, $pn:ident, $pd:ident,
             $c:literal, $a:literal, $b:tt,
             $v0:literal, $v1:literal, $v2:literal, $v3:literal,
             $w0:literal, $w1:literal, $w2:literal, $w3:literal,
             $p1e:ident, $pie:ident, $p1o:ident, $pio:ident, $a0s:ident, $a3s:ident, $a4s:ident, $a5s:ident) => {{
                let a0c = u64::from_le(core::ptr::read_unaligned($pa.add($c).cast::<u64>()));
                let a1c = u64::from_le(core::ptr::read_unaligned($pa.add($c + 8).cast::<u64>()));
                let b0c = u64::from_le(core::ptr::read_unaligned($pb.add($c).cast::<u64>()));
                let b1c = u64::from_le(core::ptr::read_unaligned($pb.add($c + 8).cast::<u64>()));
                let (a0, a1, b0, b1) = fold4_bstatic::<F7, $v0, $v1, $w0, $w1>(table_data, a0c, a1c, b0c, b1c);
                store_anchor_pair_nt_off::<$a>($pn, a0, b0);
                store_delta_pair_gpr_nt_off::<$c>($pd, a0c, a1c, b0c, b1c);
                let a0w = mul_xb0!($b, a0);
                let a1w = mul_xb0!($b, a1);
                tri_op!($first, &mut $p1e, a1w, b1);
                tri_op!($first, &mut $pie, veorq_u64(a0w, a1w), veorq_u64(b0, b1));
                let a2c = u64::from_le(core::ptr::read_unaligned($pa.add($c + 16).cast::<u64>()));
                let a3c = u64::from_le(core::ptr::read_unaligned($pa.add($c + 24).cast::<u64>()));
                let b2c = u64::from_le(core::ptr::read_unaligned($pb.add($c + 16).cast::<u64>()));
                let b3c = u64::from_le(core::ptr::read_unaligned($pb.add($c + 24).cast::<u64>()));
                store_delta_pair_gpr_nt_off::<{ $c + 16 }>($pd, a2c, a3c, b2c, b3c);
                let (a2, b2) = fold2_bstatic::<F7, $v2, $w2>(table_data, a2c, b2c);
                store_anchor_pair_nt_off::<{ $a + 32 }>($pn, a2, b2);
                let a2w = mul_xb0!($b, a2);
                tri_op!($first, &mut $a0s, a2w, b2);
                let (e_aw, e_b) = (veorq_u64(a0w, a2w), veorq_u64(b0, b2));
                tri_op!($first, &mut $a3s, e_aw, e_b);
                let (a3, b3) = fold2_bstatic::<F7, $v3, $w3>(table_data, a3c, b3c);
                let a3w = mul_xb0!($b, a3);
                tri_op!($first, &mut $p1o, a3w, b3);
                tri_op!($first, &mut $pio, veorq_u64(a2w, a3w), veorq_u64(b2, b3));
                let (o_aw, o_b) = (veorq_u64(a1w, a3w), veorq_u64(b1, b3));
                tri_op!($first, &mut $a4s, o_aw, o_b);
                tri_op!($first, &mut $a5s, veorq_u64(e_aw, o_aw), veorq_u64(e_b, o_b));
            }};
        }
        macro_rules! barrier4 {
            ($pa:ident, $pb:ident, $pn:ident, $pd:ident) => {{
                core::arch::asm!(
                    "// {0} {1} {2} {3}",
                    inout(reg) $pa, inout(reg) $pb, inout(reg) $pn, inout(reg) $pd,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }};
        }

        for _ in 0..n_blocks {
            #[cfg(debug_assertions)]
            for r in (16..236).chain(core::iter::once(240)) {
                let mask = BLAKE3_ROW_ONE_MASK[r];
                if mask != 0 {
                    let row = u64::from_le(core::ptr::read_unaligned(pb_blk.add(r * 8).cast::<u64>()));
                    debug_assert_eq!((!row) & mask, 0, "static-B violated row {r}");
                }
            }
            let b_ones = core::mem::transmute::<F128, uint64x2_t>(F128::ONE);
            let zero = vdupq_n_u64(0);
            let tz = TriNeon { ll: zero, cross: zero, hh: zero };
            for g in 0..HC_HEAD_PAIRS / 2 {
                head_ok &= r2_head_group_store_even::<F7>(
                    table_data, pa_blk.wrapping_add(32 * g), pb_blk.wrapping_add(32 * g),
                    pn_blk.wrapping_add(2 * g), pd_blk.wrapping_add(16 * g), true,
                );
            }
            let (pa0, pb0, pn0, pd0) = (
                pa_blk.wrapping_add(128), pb_blk.wrapping_add(128),
                pn_blk.wrapping_add(8), pd_blk.wrapping_add(64),
            );

            // Half 0 — Even groups (g = 4, 6, ..., 30; flushed with eq_lo[2*first + 1])
            {
                let (mut pa, mut pb, mut pn, mut pd) = (pa0, pb0, pn0, pd0);
                barrier4!(pa, pb, pn, pd);
                let (mut p1e, mut pie, mut p1o, mut pio) = (tz, tz, tz, tz);
                let (mut w0, mut w3, mut w4, mut w5) = (tz, tz, tz, tz);
                { // g=4 (even, B=2, deg0=true)
                    let a0c = u64::from_le(core::ptr::read_unaligned(pa.cast::<u64>()));
                    let a1c = u64::from_le(core::ptr::read_unaligned(pa.add(8).cast::<u64>()));
                    let (a0, a1) = r2_fold_two_rows_sel::<F7, true>(table_data, a0c, a1c);
                    store_anchor_pair_nt_off::<0>(pn, a0, b_ones);
                    store_delta_a_only_gpr_nt_off::<0>(pd, a0c, a1c);
                    let (a0w, a1w) = (mul_xb_imm::<2>(a0, k_pair), mul_xb_imm::<2>(a1, k_pair));
                    p1e.ll = a1w;
                    let a2c = u64::from_le(core::ptr::read_unaligned(pa.add(16).cast::<u64>()));
                    let a3c = u64::from_le(core::ptr::read_unaligned(pa.add(24).cast::<u64>()));
                    let b2c = u64::from_le(core::ptr::read_unaligned(pb.add(16).cast::<u64>()));
                    let b3c = u64::from_le(core::ptr::read_unaligned(pb.add(24).cast::<u64>()));
                    let (a2, a3, b2, b3) = r2_fold_four_rows_sel::<F7, true>(table_data, a2c, a3c, b2c, b3c);
                    store_anchor_pair_nt_off::<32>(pn, a2, b2);
                    store_delta_pair_gpr_nt_off::<16>(pd, a2c, a3c, b2c, b3c);
                    let (a2w, a3w) = (mul_xb_imm::<2>(a2, k_pair), mul_xb_imm::<2>(a3, k_pair));
                    tri_set_q(&mut p1o, a3w, b3);
                    tri_set_q(&mut pio, veorq_u64(a2w, a3w), veorq_u64(b2, b3));
                    tri_set_q(&mut w0, a2w, b2);
                    let (e_aw, o_aw) = (veorq_u64(a0w, a2w), veorq_u64(a1w, a3w));
                    let (e_b, o_b) = (veorq_u64(b_ones, b2), veorq_u64(b_ones, b3));
                    tri_set_q(&mut w3, e_aw, e_b);
                    tri_set_q(&mut w4, o_aw, o_b);
                    tri_set_q(&mut w5, veorq_u64(e_aw, o_aw), veorq_u64(e_b, o_b));
                }
                grp_step!(false, pa,pb,pn,pd, 64,  128, 3, 0x3f,0x60,0x7f,0x7f, 0x7f,0xc0,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 128, 256, 4, 0x1f,0x70,0x7f,0x7f, 0x3f,0xe0,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 192, 384, 5, 0x0f,0x78,0x7f,0x7f, 0x0f,0xf8,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 256, 512, 6, 0x03,0x7e,0x7f,0x7f, 0x07,0xfc,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 320, 640, 7, 0x01,0x7f,0x7f,0x7f, 0x01,0xff,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 384, 768, 8, 0x40,0x7f,0x7f,0x3f, 0x80,0xff,0xff,0x7f, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 448, 896, 9, 0x70,0x7f,0x7f,0x1f, 0xe0,0xff,0xff,0x1f, p1e,pie,p1o,pio,w0,w3,w4,w5);
                pa = pa.wrapping_add(512); pb = pb.wrapping_add(512); pn = pn.wrapping_add(64); pd = pd.wrapping_add(512);
                barrier4!(pa, pb, pn, pd);
                grp_step!(false, pa,pb,pn,pd, 0,   0,   10, 0x78,0x7f,0x7f,0x07, 0xf0,0xff,0xff,0x0f, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 64,  128, 11, 0x7c,0x7f,0x7f,0x03, 0xfc,0xff,0xff,0x03, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 128, 256, 12, 0x7f,0x7f,0x7f,0x01, 0xfe,0xff,0xff,0x01, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 192, 384, 13, 0x7f,0x7f,0x3f,0x40, 0xff,0xff,0x7f,0xc0, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 256, 512, 14, 0x7f,0x7f,0x1f,0x70, 0xff,0xff,0x3f,0xe0, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 320, 640, 15, 0x7f,0x7f,0x0f,0x78, 0xff,0xff,0x0f,0xf8, p1e,pie,p1o,pio,w0,w3,w4,w5);
                flush8_tri(sums_ptr, eq_p, [p1e,pie,p1o,pio,w0,w3,w4,w5]);
            }

            // Half 0 — Odd groups (g = 5, 7, ..., 31; flushed with eq_lo[2*first + 3])
            {
                let (mut pa, mut pb, mut pn, mut pd) = (
                    pa0.wrapping_add(32), pb0.wrapping_add(32),
                    pn0.wrapping_add(4), pd0.wrapping_add(32),
                );
                barrier4!(pa, pb, pn, pd);
                let (mut p1e, mut pie, mut p1o, mut pio) = (tz, tz, tz, tz);
                let (mut w0, mut w3, mut w4, mut w5) = (tz, tz, tz, tz);
                grp_step!(true,  pa,pb,pn,pd, 0,   0,   2, 0x7f,0x40,0x7f,0x7f, 0xff,0x80,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 64,  128, 3, 0x3f,0x60,0x7f,0x7f, 0x3f,0xe0,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 128, 256, 4, 0x0f,0x78,0x7f,0x7f, 0x1f,0xf0,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 192, 384, 5, 0x07,0x7c,0x7f,0x7f, 0x07,0xfc,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 256, 512, 6, 0x03,0x7e,0x7f,0x7f, 0x03,0xfe,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 320, 640, 7, 0x40,0x7f,0x7f,0x7f, 0x80,0xff,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 384, 768, 8, 0x60,0x7f,0x7f,0x1f, 0xc0,0xff,0xff,0x3f, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 448, 896, 9, 0x70,0x7f,0x7f,0x0f, 0xf0,0xff,0xff,0x1f, p1e,pie,p1o,pio,w0,w3,w4,w5);
                pa = pa.wrapping_add(512); pb = pb.wrapping_add(512); pn = pn.wrapping_add(64); pd = pd.wrapping_add(512);
                barrier4!(pa, pb, pn, pd);
                grp_step!(false, pa,pb,pn,pd, 0,   0,   10, 0x7c,0x7f,0x7f,0x07, 0xf8,0xff,0xff,0x07, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 64,  128, 11, 0x7e,0x7f,0x7f,0x01, 0xfe,0xff,0xff,0x03, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 128, 256, 12, 0x7f,0x7f,0x7f,0x40, 0xff,0xff,0xff,0x80, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 192, 384, 13, 0x7f,0x7f,0x3f,0x60, 0xff,0xff,0x7f,0xc0, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 256, 512, 14, 0x7f,0x7f,0x0f,0x70, 0xff,0xff,0x1f,0xf0, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 320, 640, 15, 0x7f,0x7f,0x07,0x7c, 0xff,0xff,0x0f,0xf8, p1e,pie,p1o,pio,w0,w3,w4,w5);
                flush8_tri(sums_ptr, eq_p.add(2), [p1e,pie,p1o,pio,w0,w3,w4,w5]);
            }
            eq_p = eq_p.wrapping_add(64);
            let (pa1, pb1, pn1, pd1) = (
                pa0.wrapping_add(896), pb0.wrapping_add(896),
                pn0.wrapping_add(112), pd0.wrapping_add(896),
            );

            // Half 1 — Even groups (g = 32, 34, ..., 60; flushed with eq_lo[2*first + 1])
            {
                let (mut pa, mut pb, mut pn, mut pd) = (pa1, pb1, pn1, pd1);
                barrier4!(pa, pb, pn, pd);
                let (mut p1e, mut pie, mut p1o, mut pio) = (tz, tz, tz, tz);
                let (mut w0, mut w3, mut w4, mut w5) = (tz, tz, tz, tz);
                grp_step!(true,  pa,pb,pn,pd, 0,   0,   0, 0x7f,0x7f,0x03,0x7c, 0xff,0xff,0x07,0xfc, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 64,  128, 1, 0x7f,0x7f,0x01,0x7f, 0xff,0xff,0x01,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 128, 256, 2, 0x7f,0x7f,0x40,0x7f, 0xff,0xff,0x80,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 192, 384, 3, 0x7f,0x3f,0x60,0x7f, 0xff,0x3f,0xe0,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 256, 512, 4, 0x7f,0x0f,0x78,0x7f, 0xff,0x1f,0xf0,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 320, 640, 5, 0x7f,0x07,0x7c,0x7f, 0xff,0x07,0xfc,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 384, 768, 6, 0x7f,0x03,0x7e,0x7f, 0xff,0x03,0xfe,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 448, 896, 7, 0x7f,0x40,0x7f,0x7f, 0xff,0x80,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                pa = pa.wrapping_add(512); pb = pb.wrapping_add(512); pn = pn.wrapping_add(64); pd = pd.wrapping_add(512);
                barrier4!(pa, pb, pn, pd);
                grp_step!(false, pa,pb,pn,pd, 0,   0,   8,  0x3f,0x60,0x7f,0x7f, 0x7f,0xc0,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 64,  128, 9,  0x1f,0x70,0x7f,0x7f, 0x1f,0xf0,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 128, 256, 10, 0x07,0x7c,0x7f,0x7f, 0x0f,0xf8,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 192, 384, 11, 0x03,0x7e,0x7f,0x7f, 0x03,0xfe,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 256, 512, 12, 0x01,0x7f,0x7f,0x7f, 0x01,0xff,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 320, 640, 13, 0x40,0x7f,0x7f,0x3f, 0xc0,0xff,0xff,0x7f, p1e,pie,p1o,pio,w0,w3,w4,w5);
                { // g=60 (even, B=14)
                    let a1_code = u64::from_le(core::ptr::read_unaligned(pa.add(392).cast::<u64>()));
                    let b1_code = u64::from_le(core::ptr::read_unaligned(pb.add(392).cast::<u64>()));
                    if (a1_code | b1_code) == 0 {
                        let a0_code = u64::from_le(core::ptr::read_unaligned(pa.add(384).cast::<u64>()));
                        let b0_code = u64::from_le(core::ptr::read_unaligned(pb.add(384).cast::<u64>()));
                        let (a0, b0) = fold2_bstatic::<F7, 0x60, 0xc0>(table_data, a0_code, b0_code);
                        store_anchor_pair_nt_off::<768>(pn, a0, b0);
                        store_delta_pair_gpr_nt_off::<384>(pd, a0_code, 0, b0_code, 0);
                        let a0w = mul_xb_imm::<14>(a0, k_pair);
                        let (ll, cross, hh) = clmul_products_q(a0w, b0);
                        for acc in [&mut pie, &mut w3, &mut w5] {
                            acc.ll = veorq_u64(acc.ll, ll);
                            acc.cross = veorq_u64(acc.cross, cross);
                            acc.hh = veorq_u64(acc.hh, hh);
                        }
                    } else {
                        let (a0, a1, b0, b1, deg0) = r2_pair_fold_and_store_off::<F7, 384, 768>(
                            table_data, pa, pb, pn, pd, true, b_ones, true,
                        );
                        let (a0w, a1w) = (mul_xb_imm::<14>(a0, k_pair), mul_xb_imm::<14>(a1, k_pair));
                        tri_acc_eor3(&mut p1e, a1w, b1);
                        if !deg0 { tri_acc_eor3(&mut pie, veorq_u64(a0w, a1w), veorq_u64(b0, b1)); }
                        tri_acc_eor3(&mut w3, a0w, b0);
                        tri_acc_eor3(&mut w4, a1w, b1);
                        tri_acc_eor3(&mut w5, veorq_u64(a0w, a1w), veorq_u64(b0, b1));
                    }
                }
                flush8_tri(sums_ptr, eq_p, [p1e,pie,p1o,pio,w0,w3,w4,w5]);
            }

            // Half 1 — Odd groups (g = 33, 35, ..., 59; flushed with eq_lo[2*first + 3])
            {
                let (mut pa, mut pb, mut pn, mut pd) = (
                    pa1.wrapping_add(32), pb1.wrapping_add(32),
                    pn1.wrapping_add(4), pd1.wrapping_add(32),
                );
                barrier4!(pa, pb, pn, pd);
                let (mut p1e, mut pie, mut p1o, mut pio) = (tz, tz, tz, tz);
                let (mut w0, mut w3, mut w4, mut w5) = (tz, tz, tz, tz);
                grp_step!(true,  pa,pb,pn,pd, 0,   0,   0, 0x7f,0x7f,0x03,0x7e, 0xff,0xff,0x03,0xfe, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 64,  128, 1, 0x7f,0x7f,0x01,0x7f, 0xff,0xff,0x01,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 128, 256, 2, 0x7f,0x3f,0x60,0x7f, 0xff,0x7f,0xc0,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 192, 384, 3, 0x7f,0x1f,0x70,0x7f, 0xff,0x3f,0xe0,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 256, 512, 4, 0x7f,0x0f,0x78,0x7f, 0xff,0x0f,0xf8,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 320, 640, 5, 0x7f,0x03,0x7e,0x7f, 0xff,0x07,0xfc,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 384, 768, 6, 0x7f,0x01,0x7f,0x7f, 0xff,0x01,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 448, 896, 7, 0x7f,0x40,0x7f,0x7f, 0xff,0x80,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                pa = pa.wrapping_add(512); pb = pb.wrapping_add(512); pn = pn.wrapping_add(64); pd = pd.wrapping_add(512);
                barrier4!(pa, pb, pn, pd);
                grp_step!(false, pa,pb,pn,pd, 0,   0,   8,  0x1f,0x70,0x7f,0x7f, 0x3f,0xe0,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 64,  128, 9,  0x0f,0x78,0x7f,0x7f, 0x1f,0xf0,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 128, 256, 10, 0x07,0x7c,0x7f,0x7f, 0x07,0xfc,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 192, 384, 11, 0x01,0x7f,0x7f,0x7f, 0x03,0xfe,0xff,0xff, p1e,pie,p1o,pio,w0,w3,w4,w5);
                grp_step!(false, pa,pb,pn,pd, 256, 512, 12, 0x40,0x7f,0x7f,0x3f, 0x80,0xff,0xff,0x7f, p1e,pie,p1o,pio,w0,w3,w4,w5);
                head_ok &= r2_group_store_even_off::<F7, 0, 16, 0, 32>(
                    table_data, pa1.wrapping_add(864), pb1.wrapping_add(864),
                    pn1.wrapping_add(108), pd1.wrapping_add(864), b_ones, true,
                );
                flush8_tri(sums_ptr, eq_p.add(2), [p1e,pie,p1o,pio,w0,w3,w4,w5]);
            }
            eq_p = eq_p.wrapping_add(64);
            pa_blk = pa1.wrapping_add(1024); pb_blk = pb1.wrapping_add(1024);
            pn_blk = pn1.wrapping_add(116);  pd_blk = pd1.wrapping_add(960);
        }
        *head_ok_io = head_ok;
    }
}
