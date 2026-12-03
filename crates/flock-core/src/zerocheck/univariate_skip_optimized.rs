//! Round-1 prover message — fully optimized (shift_reduce + extract_c, scalar).
//!
//! NOTE (r858): this file is restored to the promoted kernel tree (r851
//! `63b290a`, pre-r852) — the r852/r853 lo-band task-split is reverted. Board
//! verdict on the split tree after 3 fresh draws (829607e1, 43861e33,
//! 79954f4d): medians 148.042/147.945/147.763 ms, ranks 5/12/16 of the 24
//! 8/8 family runs, exact Mann-Whitney P=0.37 vs the pre-split tree — no
//! measurable benefit, and the split never drew below 147.763 while the
//! promoted pre-split tree drew 147.690/147.713/147.733/147.748. The split was
//! theory (M4 P/E-core draining) never validated on the board; this draw
//! returns the draw stream to the exact code of the current frontier
//! (54b8dbf). Content delta vs r851 = this comment only.
//!
//! Scalar Rust implementation (no NEON). Three layered optimizations on top of
//! the [`super::round1_extract_c`] scaffold:
//!
//! 1. **Geometric small-eq + shift_reduce inner** (3 inner-most rest-dims).
//!    Protocol fixes the three small challenges to
//!    `r[k_skip..k_skip+3] = φ_8([0xF7, 0x53, 0xB5])`, which makes
//!    `eq_small[K] = C_s · α^K` (geometric in α, the AES root in GHASH).
//!    The shift_reduce trick computes
//!    `Σ_K eq_small[K] · φ_8(y_K)  =  C_s · φ_8(reduce(Σ_K y_K << K))`,
//!    replacing 8 F128 mults per lane with 8 u16 XOR-shifts + one F_8
//!    reduction.
//!
//! 2. **Geometric medium-eq + convert table** (4 next rest-dims).
//!    Protocol fixes the four medium challenges to
//!    `β_i = γ^{2^{i-1}} / (1 + γ^{2^{i-1}})`, which makes
//!    `eq_med[b] = γ^b / D` for `D = ∏(1+γ^{2^{i-1}})`.
//!    Precomputed table `convert[b][v] = γ^b · φ_8(v)` (64 KB) reduces the
//!    per-lane medium-eq sum from 16 F128 mults to 16 lookups + 16 XORs.
//!
//! 3. **D⁻¹ absorbed into eq_lo.**
//!    Pre-scale `eq_lo[i] ← eq_lo[i] · D⁻¹` once before the loop; this cancels
//!    the `1/D` from the medium-eq factorization, leaving only the `C_s`
//!    factor in the relative output scaling.
//!
//! Net output relationship vs the naive / structural versions:
//!   `C_s · (res_AB[i] + res_C_lifted[i])  ==  naive_p_ab[i] + naive_p_c[i]`
//! with `C_s = φ_8(0x1C)`.
//!
//! This variant is hardcoded for `k_skip = 6` (ell=64, n_chunks=8, N_INNER=7).

use std::sync::OnceLock;

use crate::field::{F8, F128, PHI_8_TABLE, mul_by_x, phi8};
use crate::ntt::InvNttTableByteSingleGf8;
use crate::r1cs::{ROUND1_MIXED_ONE_ROWS, Round1PinnedOnePrefixStatement};

use super::PaddingSpec;
use super::univariate_skip::{
    SplitEqGhash, build_eq, build_eq_scaled, ntt_extend_f128_vec_ghash, pack_bits,
};

mod kernels;

#[cfg(all(test, target_arch = "aarch64"))]
use kernels::aarch64::{
    bit_transpose_64bytes_neon, shift_reduce_inner_ab_fused_neon,
    shift_reduce_inner_ab_fused_neon_checked, shift_reduce_inner_ab_neon,
};
#[cfg(all(test, target_arch = "aarch64"))]
use kernels::bit_transpose_64bytes_scalar;
#[cfg(all(
    test,
    any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "gfni")
    )
))]
use kernels::shift_reduce_inner_ab_scalar;
#[cfg(all(
    test,
    target_arch = "x86_64",
    target_feature = "gfni",
    target_feature = "avx512f",
    target_feature = "avx512bw"
))]
use kernels::x86_64::shift_reduce_inner_ab_x86_avx512;
#[cfg(all(test, target_arch = "x86_64", target_feature = "gfni"))]
use kernels::x86_64::shift_reduce_inner_ab_x86_sse;

pub use kernels::{StaticBCertScope, static_b_cert_scope};

// ---------------------------------------------------------------------------
// Protocol constants — fixed by the optimization design.
// ---------------------------------------------------------------------------

/// Number of variables folded in round 1 for the shift_reduce variant.
pub const K_SKIP: usize = 6;
const ELL: usize = 64;
const N_CHUNKS: usize = 8;
/// Total inner-most dims absorbed by the optimization: 3 small + 4 medium.
const N_INNER: usize = 7;
const N_MEDIUM: usize = 4;

/// The three small-eq challenges (as F_8 values, then embedded via φ_8).
/// Choosing these specific values is what makes `eq_small[K] = C_s · α^K`.
///
/// **Soundness dependency.** These three constants — together with the
/// four medium constants returned by [`medium_challenges_ghash`] — must be
/// **F₂-linearly independent** in F₁₂₈. Zerocheck soundness relies on this
/// (a witness aligned with the friendly subspace would otherwise let the
/// prover cancel the URM message), and so does Ligerito's L0 list-collapse
/// argument (the SZ bound `(m−7)/|F|` for MLE collisions at `r` requires
/// the seven friendly coords to span a 7-dim F₂-subspace). Asserted by
/// `tests::friendly_challenges_f2_independent`.
pub const SMALL_CHAL_F8: [u8; 3] = [0xF7, 0x53, 0xB5];

/// `C_s` as an F_8 value. Verified empirically by the C++ project.
pub const C_S_F8: u8 = 0x1C;

/// Pure selector shared by the two Apple/AES fixed-inverse micro-candidates.
/// Only a literal `"1"` disables the selected arm.
#[inline(always)]
fn apple_inverse_literal_selected(platform_supported: bool, kill: Option<&str>) -> bool {
    platform_supported && kill != Some("1")
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", target_feature = "aes"))]
#[inline]
fn medium_challenge_literals_enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let kill = std::env::var("FLOCK_NO_ZC_MEDIUM_CONST_LITERALS").ok();
        apple_inverse_literal_selected(true, kill.as_deref())
    });
    *ENABLED
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64", target_feature = "aes")))]
#[inline(always)]
fn medium_challenge_literals_enabled() -> bool {
    false
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", target_feature = "aes"))]
#[inline]
fn c_s_inverse_literal_enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let kill = std::env::var("FLOCK_NO_ZC_C_S_INV_LITERAL").ok();
        apple_inverse_literal_selected(true, kill.as_deref())
    });
    *ENABLED
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64", target_feature = "aes")))]
#[inline(always)]
fn c_s_inverse_literal_enabled() -> bool {
    false
}

// Fixed-inverse literals for the remaining preprocessing constants (port of
// pepedesigner's unpromoted `755c0d7`). Each replaces a runtime field
// inversion (Fermat / Euclid) or per-call challenge arithmetic with its exact
// compile-time representation; each is verified against the runtime oracle by
// `apple_fixed_inverse_literals_match_runtime_field_oracles`, and each has an
// exact-`"1"` kill switch restoring the incumbent computation.
#[cfg(all(target_os = "macos", target_arch = "aarch64", target_feature = "aes"))]
#[inline]
fn d_inv_literal_enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let kill = std::env::var("FLOCK_NO_ZC_D_INV_LITERAL").ok();
        apple_inverse_literal_selected(true, kill.as_deref())
    });
    *ENABLED
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64", target_feature = "aes")))]
#[inline(always)]
fn d_inv_literal_enabled() -> bool {
    false
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", target_feature = "aes"))]
#[inline]
fn d_hi_inv_literal_enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let kill = std::env::var("FLOCK_NO_ZC_D_HI_INV_LITERAL").ok();
        apple_inverse_literal_selected(true, kill.as_deref())
    });
    *ENABLED
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64", target_feature = "aes")))]
#[inline(always)]
fn d_hi_inv_literal_enabled() -> bool {
    false
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", target_feature = "aes"))]
#[inline]
fn c_2_small_literal_enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let kill = std::env::var("FLOCK_NO_ZC_C_2_LITERAL").ok();
        apple_inverse_literal_selected(true, kill.as_deref())
    });
    *ENABLED
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64", target_feature = "aes")))]
#[inline(always)]
fn c_2_small_literal_enabled() -> bool {
    false
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", target_feature = "aes"))]
#[inline]
fn alpha_inv_literal_enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let kill = std::env::var("FLOCK_NO_ZC_ALPHA_INV_LITERAL").ok();
        apple_inverse_literal_selected(true, kill.as_deref())
    });
    *ENABLED
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64", target_feature = "aes")))]
#[inline(always)]
fn alpha_inv_literal_enabled() -> bool {
    false
}

const MEDIUM_CHALLENGES_GHASH_LITERAL: [F128; 4] = [
    F128 {
        lo: 0xffff_ffff_ffff_ff83,
        hi: 0xffff_ffff_ffff_ffff,
    },
    F128 {
        lo: 0x5555_5555_5555_557f,
        hi: 0x5555_5555_5555_5555,
    },
    F128 {
        lo: 0xeeee_eeee_eeee_ee9a,
        hi: 0xeeee_eeee_eeee_eeee,
    },
    F128 {
        lo: 0xd3d3_d3d3_d3d3_d3b9,
        hi: 0xd3d3_d3d3_d3d3_d3d3,
    },
];

const C_S_INV_GHASH_LITERAL: F128 = F128 {
    lo: 0x9904_8380_6bff_be0d,
    hi: 0x71af_641f_08db_d1a0,
};

/// `D⁻¹` literal for `D = (1+γ)(1+γ²)(1+γ⁴)(1+γ⁸)` (port of pepedesigner's
/// unpromoted `755c0d7`; oracle-checked against `compute_d_inv`).
const D_INV_GHASH_LITERAL: F128 = F128 {
    lo: 0xadd9_add9_add9_ad8c,
    hi: 0xadd9_add9_add9_add9,
};

/// `D_hi⁻¹` literal for `D_hi = (1+γ⁴)(1+γ⁸)` (same port; oracle-checked
/// against `compute_d_hi_inv`).
const D_HI_INV_GHASH_LITERAL: F128 = F128 {
    lo: 0x2fc1_2fc1_2fc1_2fd6,
    hi: 0x2fc1_2fc1_2fc1_2fc1,
};

/// `C_2 = (1 + φ_8(0x53)) · (1 + φ_8(0xB5))` literal (same port;
/// oracle-checked against `c_2_small_f128`'s runtime computation).
const C_2_SMALL_GHASH_LITERAL: F128 = F128 {
    lo: 0x29c2_d5f0_e387_11f5,
    hi: 0x7009_e616_ae59_e6a2,
};

/// `α⁻¹ = φ_8(0x02)⁻¹` literal (same port; oracle-checked against
/// `alpha_inv_f128`'s runtime computation).
const ALPHA_INV_GHASH_LITERAL: F128 = F128 {
    lo: 0x65f4_d24a_569c_4b3e,
    hi: 0xc326_348c_aa99_58aa,
};

/// The constant `C_s = φ_8(0x1C) ∈ F_{2^128}` — the relative scaling factor
/// between this optimized output and the naive output.
pub fn c_s_f128() -> F128 {
    phi8(F8(C_S_F8))
}

/// The three F_128 small challenges (embeddings of [`SMALL_CHAL_F8`]) — caller
/// must place these at `r[k_skip..k_skip+3]` for the naive cross-check to
/// produce a result related to the optimized output by exactly `C_s`.
pub fn small_challenges_ghash() -> [F128; 3] {
    [
        phi8(F8(SMALL_CHAL_F8[0])),
        phi8(F8(SMALL_CHAL_F8[1])),
        phi8(F8(SMALL_CHAL_F8[2])),
    ]
}

/// The four F_128 medium challenges `β_i = γ^{2^{i-1}} / (1 + γ^{2^{i-1}})`.
/// Caller must place these at `r[k_skip+3..k_skip+7]` for the naive
/// cross-check.
fn medium_challenges_ghash_reference() -> [F128; 4] {
    let g1 = F128 {
        lo: 1u64 << 1,
        hi: 0,
    }; // γ^1
    let g2 = F128 {
        lo: 1u64 << 2,
        hi: 0,
    }; // γ^2
    let g4 = F128 {
        lo: 1u64 << 4,
        hi: 0,
    }; // γ^4
    let g8 = F128 {
        lo: 1u64 << 8,
        hi: 0,
    }; // γ^8
    [
        g1 * (F128::ONE + g1).inv(),
        g2 * (F128::ONE + g2).inv(),
        g4 * (F128::ONE + g4).inv(),
        g8 * (F128::ONE + g8).inv(),
    ]
}

pub fn medium_challenges_ghash() -> [F128; 4] {
    if medium_challenge_literals_enabled() {
        MEDIUM_CHALLENGES_GHASH_LITERAL
    } else {
        medium_challenges_ghash_reference()
    }
}

#[inline]
fn c_s_inv_f128() -> F128 {
    if c_s_inverse_literal_enabled() {
        C_S_INV_GHASH_LITERAL
    } else {
        c_s_f128().inv()
    }
}

/// `C_2 = (1+r_2)(1+r_3)` where `r_2 = φ_8(0x53)` (= `α^2/(1+α^2)`),
/// `r_3 = φ_8(0xB5)` (= `α^4/(1+α^4)`). This is the residual small-eq
/// constant after the first small friendly bit (`b_3[0]`, indexed by
/// `r[k_skip] = φ_8(α)`) has been pulled out for the s_hat_v_c bank split:
///
/// ```text
/// eq([r[k_skip+1], r[k_skip+2]], (b_3[1], b_3[2])) = C_2 · α^{2 b_3[1] + 4 b_3[2]}
/// ```
///
/// Used in [`round1_shift_reduce_extract_c_packed_padded_with_s_hat_v`] to
/// post-scale the raw bank values into canonical `s_hat_v_c` (which
/// `ring_switch::fold_1b_rows` would produce against suffix `r[k_skip+1..m]`).
pub fn c_2_small_f128() -> F128 {
    if c_2_small_literal_enabled() {
        return C_2_SMALL_GHASH_LITERAL;
    }
    let r_2 = phi8(F8(SMALL_CHAL_F8[1]));
    let r_3 = phi8(F8(SMALL_CHAL_F8[2]));
    (F128::ONE + r_2) * (F128::ONE + r_3)
}

/// `α⁻¹` in F_128, as a subfield-embedded F_8 element. Used to strip the
/// extra `α` factor from `s_hat_v_c`'s bank 1 (the K-odd lattice's raw
/// contribution is `α · α^{2 b_3[1] + 4 b_3[2]}`; canonical wants just
/// `α^{2 b_3[1] + 4 b_3[2]}`).
pub fn alpha_inv_f128() -> F128 {
    if alpha_inv_literal_enabled() {
        return ALPHA_INV_GHASH_LITERAL;
    }
    // α in F_8 = byte 0x02 (the polynomial generator). Its inverse is α^254;
    // F8::inv computes it via the standard extended Euclidean / power table.
    phi8(F8(0x02).inv())
}

/// `D = (1+γ)(1+γ^2)(1+γ^4)(1+γ^8)`; `D⁻¹` cancels the medium-eq normalization.
fn compute_d_inv() -> F128 {
    let g1 = F128 {
        lo: 1u64 << 1,
        hi: 0,
    };
    let g2 = F128 {
        lo: 1u64 << 2,
        hi: 0,
    };
    let g4 = F128 {
        lo: 1u64 << 4,
        hi: 0,
    };
    let g8 = F128 {
        lo: 1u64 << 8,
        hi: 0,
    };
    ((F128::ONE + g1) * (F128::ONE + g2) * (F128::ONE + g4) * (F128::ONE + g8)).inv()
}

static D_INV_CACHE: OnceLock<F128> = OnceLock::new();
fn d_inv() -> F128 {
    if d_inv_literal_enabled() {
        return D_INV_GHASH_LITERAL;
    }
    *D_INV_CACHE.get_or_init(compute_d_inv)
}

/// `D_hi = (1+gamma^4)(1+gamma^8)`.  Direct-fold4 retains the two low
/// medium coordinates instead of collapsing all four here, so its C banks
/// absorb only the normalization belonging to the two high coordinates.
fn compute_d_hi_inv() -> F128 {
    let g4 = F128 {
        lo: 1u64 << 4,
        hi: 0,
    };
    let g8 = F128 {
        lo: 1u64 << 8,
        hi: 0,
    };
    ((F128::ONE + g4) * (F128::ONE + g8)).inv()
}

static D_HI_INV_CACHE: OnceLock<F128> = OnceLock::new();
fn d_hi_inv() -> F128 {
    if d_hi_inv_literal_enabled() {
        return D_HI_INV_GHASH_LITERAL;
    }
    *D_HI_INV_CACHE.get_or_init(compute_d_hi_inv)
}

// ---------------------------------------------------------------------------
// Convert table: γ^b · φ_8(v) for b ∈ [0, 16), v ∈ [0, 256).
// 16 × 256 × 16 bytes = 64 KB. Computed once, cached via OnceLock.
// ---------------------------------------------------------------------------

const CONVERT_TABLE_SIZE: usize = 16 * 256;

static CONVERT_TABLE_CACHE: OnceLock<Vec<F128>> = OnceLock::new();

fn build_convert_table() -> Vec<F128> {
    let mut gamma_pow = [F128::ZERO; 16];
    gamma_pow[0] = F128::ONE;
    for b in 1..16 {
        gamma_pow[b] = mul_by_x(gamma_pow[b - 1]);
    }
    let mut table = vec![F128::ZERO; CONVERT_TABLE_SIZE];
    for b in 0..16 {
        let g_b = gamma_pow[b];
        for v in 0..256 {
            table[b * 256 + v] = g_b * PHI_8_TABLE[v];
        }
    }
    table
}

fn convert_table() -> &'static [F128] {
    CONVERT_TABLE_CACHE.get_or_init(build_convert_table)
}

// ---------------------------------------------------------------------------
// Mask → field tables for the eight-bank C drain.
//
// The C banks reduce to u16 masks (see `kernels::accumulate_c_banks`), so the
// only field work left on the C side is `F128 { lo: mask } * eq_lo_scaled[x]`.
// That map is F2-linear in the mask's 16 bits, so it is a pair of 256-row
// lookups instead of a multiply:
//
//     F128 { lo: m } * eq  ==  T_lo[m & 0xff] + T_hi[m >> 8]
//     T_lo[v] = F128 { lo: v } * eq,   T_hi[v] = F128 { lo: v << 8 } * eq
//
// `eq_lo_scaled` is fixed for the whole round-1 sweep, so the tables are built
// ONCE per prove (not per kernel call) and shared read-only across every x_hi
// worker: 2^n_lo * 512 * 16 B = 8 MiB at the ranked shape, of which only the
// 8 KiB slice for the current `x_outer_lo` is hot. Building per call instead
// would cost ~4 GiB of L1 stores per prove.
//
// Each row is built from the 16 basis elements `X^b * eq` by XOR doubling —
// `X^b * eq` is `mul_by_x` applied b times, so the whole build is 15 shifts +
// 510 XORs per `x_outer_lo`, ~0.5 M stores per prove.
// ---------------------------------------------------------------------------

/// F128 entries per `x_outer_lo`: two 256-row halves (low mask byte, high).
const C_MASK_TABLE_STRIDE: usize = 512;

fn build_c_mask_tables(eq_lo_scaled: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;

    // Fully overwritten below (every index of both halves is written before it
    // is read), so an uninitialized scratch buffer is sound and skips an 8 MiB
    // zeroing pass.
    let mut tables = crate::scratch::take_f128(eq_lo_scaled.len() * C_MASK_TABLE_STRIDE);
    tables
        .par_chunks_mut(C_MASK_TABLE_STRIDE)
        .zip(eq_lo_scaled.par_iter())
        .for_each(|(slot, eq)| {
            let mut basis = [F128::ZERO; 16];
            basis[0] = *eq;
            for b in 1..16 {
                basis[b] = mul_by_x(basis[b - 1]);
            }
            let (t_lo, t_hi) = slot.split_at_mut(256);
            for (half, table) in [t_lo, t_hi].into_iter().enumerate() {
                table[0] = F128::ZERO;
                for b in 0..8 {
                    let (done, rest) = table.split_at_mut(1 << b);
                    let add = basis[half * 8 + b];
                    for (out, seen) in rest[..1 << b].iter_mut().zip(done.iter()) {
                        *out = *seen + add;
                    }
                }
            }
        });
    tables
}

// ---------------------------------------------------------------------------
// Four-retained-coordinate C statistic for experimental direct-fold4.
//
// The incumbent eight banks retain the two small suffix coordinates.  The
// direct-fold4 consumer needs the next two (the low medium coordinates) as
// well.  Write b_med = q + 4h, q,h in [0,4).  For each q and small-bit bank K
// we accumulate
//
//   eq_outer / D_hi * sum_h gamma^(4h) bit_K(C[q + 4h]).
//
// Re-applying eq([beta_0,beta_1], q) = gamma^q / D_lo collapses these 32
// banks exactly to the incumbent eight-bank statistic.  Keeping this
// identity explicit gives the Fold4 experiment a strong local oracle before
// it is allowed onto the ranked proof path.
// ---------------------------------------------------------------------------

const N_C_FOLD4_GROUPS: usize = 4;
const N_C_FOLD4_BANKS: usize = N_C_FOLD4_GROUPS * N_C_BANKS;
const C_FOLD4_MASK_TABLE_STRIDE: usize = 16;
const C_FOLD4_PAIR_MASK_TABLE_STRIDE: usize = 256;

/// Build the tiny mask table for the retained-medium C drain.  A four-bit
/// index selects polynomial-basis exponents {0,4,8,12}, not {0,1,2,3}.
#[cfg_attr(not(test), allow(dead_code))]
fn build_c_fold4_mask_tables(eq_lo_hi_scaled: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;

    let mut tables = crate::scratch::take_f128(eq_lo_hi_scaled.len() * C_FOLD4_MASK_TABLE_STRIDE);
    tables
        .par_chunks_mut(C_FOLD4_MASK_TABLE_STRIDE)
        .zip(eq_lo_hi_scaled.par_iter())
        .for_each(|(slot, eq)| {
            let mut basis = [F128::ZERO; N_C_FOLD4_GROUPS];
            basis[0] = *eq;
            for h in 1..N_C_FOLD4_GROUPS {
                let mut next = basis[h - 1];
                for _ in 0..N_C_FOLD4_GROUPS {
                    next = mul_by_x(next);
                }
                basis[h] = next;
            }

            slot[0] = F128::ZERO;
            for h in 0..N_C_FOLD4_GROUPS {
                let (done, rest) = slot.split_at_mut(1 << h);
                let add = basis[h];
                for (out, seen) in rest[..1 << h].iter_mut().zip(done.iter()) {
                    *out = *seen + add;
                }
            }
        });
    tables
}

/// Fuse two adjacent low-coordinate Fold4 tables.  If their four-bit masks
/// are `a` and `b`, respectively, entry `a | (b << 4)` is exactly
/// `T_even[a] + T_odd[b]`.  The paired C kernel can therefore replace two
/// field-table loads and two accumulator read/modify/writes with one of each.
/// A final unpaired low slot uses an all-zero odd table.
fn build_c_fold4_pair_mask_tables(eq_lo_hi_scaled: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;

    let n_pairs = eq_lo_hi_scaled.len().div_ceil(2);
    let mut tables = crate::scratch::take_f128(n_pairs * C_FOLD4_PAIR_MASK_TABLE_STRIDE);
    tables
        .par_chunks_mut(C_FOLD4_PAIR_MASK_TABLE_STRIDE)
        .enumerate()
        .for_each(|(pair, slot)| {
            let mut singles = [[F128::ZERO; C_FOLD4_MASK_TABLE_STRIDE]; 2];
            for side in 0..2 {
                let Some(eq) = eq_lo_hi_scaled.get(2 * pair + side).copied() else {
                    continue;
                };
                let mut basis = [F128::ZERO; N_C_FOLD4_GROUPS];
                basis[0] = eq;
                for h in 1..N_C_FOLD4_GROUPS {
                    let mut next = basis[h - 1];
                    for _ in 0..N_C_FOLD4_GROUPS {
                        next = mul_by_x(next);
                    }
                    basis[h] = next;
                }
                for h in 0..N_C_FOLD4_GROUPS {
                    let (done, rest) = singles[side].split_at_mut(1 << h);
                    let add = basis[h];
                    for (out, seen) in rest[..1 << h].iter_mut().zip(done.iter()) {
                        *out = *seen + add;
                    }
                }
            }

            for b in 0..C_FOLD4_MASK_TABLE_STRIDE {
                for a in 0..C_FOLD4_MASK_TABLE_STRIDE {
                    slot[a | (b << 4)] = singles[0][a] + singles[1][b];
                }
            }
        });
    tables
}

/// Portable correctness kernel for the 32-bank direct-fold4 C statistic.
/// Architecture-specific acceleration is deliberately downstream of the
/// collapse oracle: this version is simple enough to audit instruction by
/// instruction and is also useful as a differential reference.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn accumulate_c_fold4_banks_scalar(
    c_block: &[u8; (1 << N_MEDIUM) * ELL],
    n_b_med: usize,
    mask_table: &[F128],
    partial_c: &mut [[F128; ELL]; N_C_FOLD4_BANKS],
) {
    debug_assert!(n_b_med <= 1 << N_MEDIUM);
    debug_assert_eq!(mask_table.len(), C_FOLD4_MASK_TABLE_STRIDE);

    let mut transposed = [[0u8; ELL]; 1 << N_MEDIUM];
    for b_med in 0..n_b_med {
        let row: &[u8; ELL] = c_block[b_med * ELL..(b_med + 1) * ELL]
            .try_into()
            .expect("64 c-bytes per medium position");
        bit_transpose_64bytes(row, &mut transposed[b_med]);
    }

    for lane in 0..ELL {
        let mut masks = [0u16; N_C_BANKS];
        for (b_med, row) in transposed.iter().enumerate().take(n_b_med) {
            let c = row[lane];
            for (k, mask) in masks.iter_mut().enumerate() {
                *mask |= u16::from((c >> k) & 1) << b_med;
            }
        }

        for q in 0..N_C_FOLD4_GROUPS {
            for (k, mask) in masks.iter().copied().enumerate() {
                let mut nibble = 0usize;
                for h in 0..N_C_FOLD4_GROUPS {
                    nibble |= usize::from((mask >> (q + N_C_FOLD4_GROUPS * h)) & 1) << h;
                }
                partial_c[q * N_C_BANKS + k][lane] += mask_table[nibble];
            }
        }
    }
}

/// Portable reference for one retained-medium `q` group.  Unlike the
/// 32-bank oracle above, this touches only rows `q + 4h` and maintains only
/// the eight small-bit banks that belong to that group.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn accumulate_c_fold4_q_banks_scalar(
    c_block: &[u8; (1 << N_MEDIUM) * ELL],
    n_b_med: usize,
    q: usize,
    mask_table: &[F128],
    partial_c: &mut [[F128; ELL]; N_C_BANKS],
) {
    debug_assert!(n_b_med <= 1 << N_MEDIUM);
    debug_assert!(q < N_C_FOLD4_GROUPS);
    debug_assert_eq!(mask_table.len(), C_FOLD4_MASK_TABLE_STRIDE);

    let mut transposed = [[0u8; ELL]; N_C_FOLD4_GROUPS];
    for (h, row_out) in transposed.iter_mut().enumerate() {
        let b_med = q + N_C_FOLD4_GROUPS * h;
        if b_med < n_b_med {
            let row: &[u8; ELL] = c_block[b_med * ELL..(b_med + 1) * ELL]
                .try_into()
                .expect("64 c-bytes per medium position");
            bit_transpose_64bytes(row, row_out);
        }
    }

    for lane in 0..ELL {
        for (k, bank) in partial_c.iter_mut().enumerate() {
            let mut nibble = 0usize;
            for (h, row) in transposed.iter().enumerate() {
                nibble |= usize::from((row[lane] >> k) & 1) << h;
            }
            bank[lane] += mask_table[nibble];
        }
    }
}

/// Portable differential reference for the paired q-local drain. Padding for
/// the two adjacent blocks remains independent; a missing row contributes a
/// zero nibble on only its own half of the eight-bit table index.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn accumulate_c_fold4_q_pair_banks_scalar(
    c_block_even: &[u8; (1 << N_MEDIUM) * ELL],
    n_b_med_even: usize,
    c_block_odd: &[u8; (1 << N_MEDIUM) * ELL],
    n_b_med_odd: usize,
    q: usize,
    pair_mask_table: &[F128],
    partial_c: &mut [[F128; ELL]; N_C_BANKS],
) {
    debug_assert!(n_b_med_even <= 1 << N_MEDIUM);
    debug_assert!(n_b_med_odd <= 1 << N_MEDIUM);
    debug_assert!(q < N_C_FOLD4_GROUPS);
    debug_assert_eq!(pair_mask_table.len(), C_FOLD4_PAIR_MASK_TABLE_STRIDE);

    let mut transposed = [[[0u8; ELL]; N_C_FOLD4_GROUPS]; 2];
    for (side, (c_block, n_b_med)) in [(c_block_even, n_b_med_even), (c_block_odd, n_b_med_odd)]
        .into_iter()
        .enumerate()
    {
        for (h, row_out) in transposed[side].iter_mut().enumerate() {
            let b_med = q + N_C_FOLD4_GROUPS * h;
            if b_med < n_b_med {
                let row: &[u8; ELL] = c_block[b_med * ELL..(b_med + 1) * ELL]
                    .try_into()
                    .expect("64 c-bytes per medium position");
                bit_transpose_64bytes(row, row_out);
            }
        }
    }

    for lane in 0..ELL {
        for (k, bank) in partial_c.iter_mut().enumerate() {
            let mut index = 0usize;
            for (side, rows) in transposed.iter().enumerate() {
                let mut nibble = 0usize;
                for (h, row) in rows.iter().enumerate() {
                    nibble |= usize::from((row[lane] >> k) & 1) << h;
                }
                index |= nibble << (4 * side);
            }
            bank[lane] += pair_mask_table[index];
        }
    }
}

/// Re-apply the two retained medium-coordinate eq weights.  The output must
/// be byte-identical to the incumbent full-medium eight-bank accumulator.
fn collapse_c_fold4_banks(banks: &[[F128; ELL]; N_C_FOLD4_BANKS]) -> [[F128; ELL]; N_C_BANKS] {
    let medium = medium_challenges_ghash();
    let low_eq = build_eq(&medium[..2]);
    let mut out = [[F128::ZERO; ELL]; N_C_BANKS];
    for q in 0..N_C_FOLD4_GROUPS {
        for k in 0..N_C_BANKS {
            let src = &banks[q * N_C_BANKS + k];
            for lane in 0..ELL {
                out[k][lane] += low_eq[q] * src[lane];
            }
        }
    }
    out
}

#[inline]
pub fn bit_transpose_64bytes(input: &[u8; 64], output: &mut [u8; 64]) {
    kernels::bit_transpose_64bytes(input, output);
}

/// Register form of [`bit_transpose_64bytes`] (input and output bytes 0..64 as
/// four 16-byte vectors, in order).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn bit_transpose_64bytes_neon_regs(
    v0: core::arch::aarch64::uint8x16_t,
    v1: core::arch::aarch64::uint8x16_t,
    v2: core::arch::aarch64::uint8x16_t,
    v3: core::arch::aarch64::uint8x16_t,
) -> [core::arch::aarch64::uint64x2_t; 4] {
    // SAFETY: NEON is baseline on aarch64; the kernel only reads its arguments.
    unsafe { kernels::aarch64::bit_transpose_64bytes_neon_regs(v0, v1, v2, v3) }
}

/// Provenance class for the large compact-AB backing after round two has
/// overwritten every byte and its final reader immediately recycles it. The
/// tag vouches only for full object initialization, never for byte values.
const AB_COMPACT_R2_FULL_INIT_TAG: u64 = 0xA8F1_2002_0000_0001;
static AB_COMPACT_BACKING_TOKEN_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static AB_COMPACT_BACKING_TOKEN_MISSES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Monotonic receipt for same-process warmup→timed provenance reuse.
pub fn ab_compact_backing_token_counts() -> (usize, usize) {
    (
        AB_COMPACT_BACKING_TOKEN_HITS.load(std::sync::atomic::Ordering::Relaxed),
        AB_COMPACT_BACKING_TOKEN_MISSES.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Challenge-independent AB half of the optimized round-1 kernel.
///
/// The storage has exactly the same byte length and block layout as either
/// packed input: every `(x_outer, b_med)` consumes one 64-byte A block and one
/// 64-byte B block and produces one 64-byte transformed block. Keeping this
/// in a separate scratch allocation is intentional: round 2 still needs the
/// original A and B tables after the round-1 transcript challenge is sampled.
pub struct Round1AbInner {
    storage: Vec<F128>,
    representation: Round1AbRepresentation,
    /// The storage came back through the scratch pool's provenance-token
    /// path with a HIT: this exact allocation was parked through the tagged
    /// release of an earlier prove's AB transform and never left pool custody
    /// since. The round-one GPU completion arm reuses its cached no-copy view
    /// of the allocation only on such a hit (allocation identity), and
    /// re-wraps otherwise. Never read by any CPU computation.
    provenance_hit: bool,
    /// Optional early-launched round-one AB GPU prefix (`ENV_NO_D7_AB_EARLY`),
    /// started at `commit arm root` while the AB arm finishes its trailing
    /// chunks. Consumed by Phase 4; abandoned cleanly before `storage` drops
    /// or is donated to round two.
    early_gpu: std::sync::Mutex<Option<std::sync::Arc<AbEarlyGpuState>>>,
}

/// Representation carried with the large round-one AB transform backing.
/// An omitted buffer is a residual component and must never reach a consumer
/// that assumes all sixteen medium rows were materialized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Round1AbRepresentation {
    Complete,
    Blake3IdentityPrefixOmitted { output_window: bool },
    Blake3MixedOnesOmitted,
}

impl Round1AbRepresentation {
    #[inline]
    fn first_materialized_b_med(self, within_hash_outer: usize) -> usize {
        match self {
            Self::Blake3IdentityPrefixOmitted { .. } | Self::Blake3MixedOnesOmitted
                if within_hash_outer == 0 => 2,
            _ => 0,
        }
    }

    #[inline]
    fn materialized_b_med_end(self, within_hash_outer: usize, n_b_med: usize) -> usize {
        if self.omits_output_window() && within_hash_outer == 1 {
            debug_assert_eq!(n_b_med, 15);
            14
        } else {
            n_b_med
        }
    }

    #[inline]
    fn omits_mixed_ones(self) -> bool {
        self == Self::Blake3MixedOnesOmitted
    }

    #[inline]
    fn omits_output_window(self) -> bool {
        matches!(self, Self::Blake3IdentityPrefixOmitted { output_window: true } | Self::Blake3MixedOnesOmitted)
    }
}

impl Round1AbInner {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        unsafe {
            core::slice::from_raw_parts(
                self.storage.as_ptr() as *const u8,
                self.storage.len() * core::mem::size_of::<F128>(),
            )
        }
    }

    /// Resident scratch bytes retained until the challenge-weighted finish.
    pub fn len_bytes(&self) -> usize {
        self.storage.len() * core::mem::size_of::<F128>()
    }

    #[inline]
    fn assert_complete(&self, consumer: &str) {
        assert_eq!(
            self.representation,
            Round1AbRepresentation::Complete,
            "{consumer} cannot consume an identity-prefix residual AB transform"
        );
    }

    #[inline]
    pub(crate) fn identity_prefix_was_omitted(&self) -> bool {
        self.representation != Round1AbRepresentation::Complete
    }

    #[inline]
    pub(crate) fn output_window_was_omitted(&self) -> bool {
        self.representation.omits_output_window()
    }

    #[inline]
    pub(crate) fn mixed_ones_were_omitted(&self) -> bool {
        self.representation.omits_mixed_ones()
    }

    fn take_early_gpu(&self) -> Option<std::sync::Arc<AbEarlyGpuState>> {
        self.early_gpu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    fn cleanup_early_gpu(&mut self) {
        if let Some(state) = self
            .early_gpu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            state.disarm_and_abandon();
        }
    }

    /// Donate the now-dead transform to a byte-oriented scratch consumer
    /// without changing the allocation's element type or deallocation layout.
    pub(crate) fn into_scratch_bytes(mut self) -> crate::scratch::ScratchBytes {
        self.cleanup_early_gpu();
        // Round1's backing is fully initialized: a cold provenance miss was
        // raw-zeroed before any slice existed, while a hit names this exact
        // allocation after a prior full R2 overwrite. R2 may read slices on
        // portable targets, but cannot mint the next token until its complete
        // overwrite has joined and called `mark_fully_initialized`.
        crate::scratch::ScratchBytes::from_initialized_f128_for_full_overwrite(
            core::mem::take(&mut self.storage),
            AB_COMPACT_R2_FULL_INIT_TAG,
        )
    }
}

impl Drop for Round1AbInner {
    fn drop(&mut self) {
        self.cleanup_early_gpu();
        crate::scratch::give_f128(core::mem::take(&mut self.storage));
    }
}

/// Kill switch for the non-temporal store flavor of the deferred AB
/// precompute output: `FLOCK_NO_ZC_AB_PRE_NT=1` restores the incumbent plain
/// cached stores as a same-binary control. Store flavor only — the bytes
/// written are identical.
pub const ENV_NO_ZC_AB_PRE_NT: &str = "FLOCK_NO_ZC_AB_PRE_NT";

fn ab_pre_nt_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os(ENV_NO_ZC_AB_PRE_NT).is_none())
}

/// Kill switch for the register-direct `stnp` drain of the AB precompute
/// rows: `FLOCK_NO_ZC_AB_PRE_NT_DIRECT=1` restores the incumbent stack-bounce
/// flavor (kernel `vst1q` into a 64-byte temporary, then an `ldp`/`stnp`
/// copy) as a same-binary control. Only meaningful while the NT drain itself
/// is on; store flavor only — the bytes written are identical.
pub const ENV_NO_ZC_AB_PRE_NT_DIRECT: &str = "FLOCK_NO_ZC_AB_PRE_NT_DIRECT";

fn ab_pre_nt_direct_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os(ENV_NO_ZC_AB_PRE_NT_DIRECT).is_none())
}

/// Kill switch for the QS3 compacted AB-precompute store. Default ON: the
/// dead tail rows `[n_b_med, 16)` of each `x_outer` chunk are left untouched
/// instead of being zero-filled, because no `ab_inner` consumer ever reads
/// them (see the drop of the tail loop in
/// [`precompute_round1_ab_inner_packed_padded_with_flavor`]). Set exactly
/// `FLOCK_NO_AB_COMPACT_STORE=1` to restore the incumbent zero-fill as a
/// same-binary A/B control; any other value (or unset) keeps the compacted
/// path. The live region is byte-identical either way, so the proof bytes are
/// unchanged — the switch exists purely for screening the memory-traffic win.
pub const ENV_NO_AB_COMPACT_STORE: &str = "FLOCK_NO_AB_COMPACT_STORE";

fn ab_compact_store_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os(ENV_NO_AB_COMPACT_STORE).as_deref() != Some(std::ffi::OsStr::new("1"))
    })
}

/// Non-temporal 64-byte store (L1 stack bounce → `stnp` pair burst), the same
/// best-effort cache-bypass idiom as the witness stripe drain. The precompute
/// output is a 512 MiB write-once surface whose consumer runs tens of
/// milliseconds later (after the commitment root), so its lines are never
/// usefully cache-resident; plain stores cost a write-allocate RFO read of
/// every line while the streamed GPU commit is saturating the same memory
/// system.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_nt_64(src: *const u8, dst: *mut u8) {
    unsafe {
        core::arch::asm!(
            "ldp {t0:q}, {t1:q}, [{src}]",
            "stnp {t0:q}, {t1:q}, [{dst}]",
            "ldp {t0:q}, {t1:q}, [{src}, #32]",
            "stnp {t0:q}, {t1:q}, [{dst}, #32]",
            src = in(reg) src,
            dst = in(reg) dst,
            t0 = out(vreg) _,
            t1 = out(vreg) _,
            options(nostack)
        );
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn store_nt_64(src: *const u8, dst: *mut u8) {
    unsafe { core::ptr::copy_nonoverlapping(src, dst, 64) };
}

/// Precompute the challenge-independent AB transform. A C1 statement receipt
/// requires the caller's separate producer guarantee: A=C=Z and B=1 in each
/// block's first 1,024 bits. With the output extension, bits 15,360..15,409
/// also have A=C=Z, B=1 and bits 15,409..15,872 have A=B=C=0.
/// None retains the complete transform.
pub fn precompute_round1_ab_inner_packed_padded(
    a_packed: &[u8],
    b_packed: &[u8],
    m: usize,
    k_skip: usize,
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
    identity_prefix: Option<Round1PinnedOnePrefixStatement>,
) -> Round1AbInner {
    precompute_round1_ab_inner_packed_padded_with_tail(
        a_packed,
        b_packed,
        m,
        k_skip,
        inv_table,
        padding,
        identity_prefix,
        None,
    )
}

/// [`precompute_round1_ab_inner_packed_padded`] whose hetero-queue main-pool
/// workers each call `tail` once the precompute queue is empty, before the
/// drain waits for its helper broadcast. `tail` never touches the precompute
/// output, so the result is byte-identical to the plain call; the ranked
/// prover passes the deferred lincheck stripe's help drain here. Ignored on
/// the non-hetero path.
#[allow(clippy::too_many_arguments)]
pub fn precompute_round1_ab_inner_packed_padded_with_tail(
    a_packed: &[u8],
    b_packed: &[u8],
    m: usize,
    k_skip: usize,
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
    identity_prefix: Option<Round1PinnedOnePrefixStatement>,
    tail: Option<&(dyn Fn() + Sync)>,
) -> Round1AbInner {
    precompute_round1_ab_inner_packed_padded_body(
        a_packed,
        b_packed,
        m,
        k_skip,
        inv_table,
        padding,
        ab_pre_nt_enabled(),
        ab_compact_store_enabled(),
        true,
        identity_prefix,
        tail,
        None,
        None,
        None,
    )
}

/// [`precompute_round1_ab_inner_packed_padded_with_tail`] with optional early
/// GPU prefix launch handle ([`AbEarlyGpuHandle`]).
#[allow(clippy::too_many_arguments)]
pub fn precompute_round1_ab_inner_packed_padded_with_tail_and_early(
    a_packed: &[u8],
    b_packed: &[u8],
    m: usize,
    k_skip: usize,
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
    identity_prefix: Option<Round1PinnedOnePrefixStatement>,
    tail: Option<&(dyn Fn() + Sync)>,
    early_gpu: Option<AbEarlyGpuHandle>,
) -> Round1AbInner {
    precompute_round1_ab_inner_packed_padded_body(
        a_packed,
        b_packed,
        m,
        k_skip,
        inv_table,
        padding,
        ab_pre_nt_enabled(),
        ab_compact_store_enabled(),
        true,
        identity_prefix,
        tail,
        None,
        None,
        early_gpu.map(|h| h.state),
    )
}

// ---------------------------------------------------------------------------
// Early commit-root GPU `zc_ab_gather_steal` launch (`D7-AB-GPU-STEAL`)
// ---------------------------------------------------------------------------

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn build_ab_gpu_bmask(
    within_outer_mask: usize,
    b_med_counts: &[u8],
    representation: Round1AbRepresentation,
) -> [u32; 16] {
    let mut bmask = [0u32; 16];
    for bot in 0..16usize {
        let w = bot & within_outer_mask;
        let n_b_med = b_med_counts[w] as usize;
        if n_b_med == 0 {
            continue;
        }
        let first = representation.first_materialized_b_med(w);
        let end = representation.materialized_b_med_end(w, n_b_med);
        for row in bmask.iter_mut().take(end.min(16)).skip(first) {
            *row |= 1 << bot;
        }
    }
    bmask
}

fn resolve_ab_representation(
    m: usize,
    padding: &PaddingSpec,
    identity_prefix: Option<Round1PinnedOnePrefixStatement>,
) -> Round1AbRepresentation {
    if let Some(statement) = identity_prefix {
        assert!(m >= padding.k_log, "C1 requires complete blocks");
        assert_eq!(padding.k_log, 14, "C1 requires 16,384-bit blocks");
        assert_eq!(padding.useful_bits_per_block, 15_409);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let mixed_residual_enabled = kernels::aarch64::ab_mixed_row_residual_enabled()
            && crate::env_once_sweep!(std::env::var_os("FLOCK_NO_ZC_AB_C_MIXED_RECOVERY").is_none());
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let mixed_residual_enabled = false;
        if mixed_residual_enabled
            && (m == 32 || cfg!(test))
            && statement.includes_output_window()
            && statement.includes_mixed_ones()
        {
            Round1AbRepresentation::Blake3MixedOnesOmitted
        } else {
            Round1AbRepresentation::Blake3IdentityPrefixOmitted {
                output_window: statement.includes_output_window(),
            }
        }
    } else {
        Round1AbRepresentation::Complete
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
struct EarlyGpuChallenge {
    r: Vec<F128>,
    e_top: Vec<F128>,
    eq_bot: Vec<F128>,
    eq_hi: Vec<F128>,
}

struct EarlyGpuLaunchState {
    ab_buf: Option<(usize, usize, bool)>,
    prefix_done: bool,
    launched: bool,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    challenge: Option<EarlyGpuChallenge>,
    job: Option<AbGpuPrefix>,
}

struct AbEarlyGpuState {
    #[cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]
    m: usize,
    #[cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]
    k_skip: usize,
    #[cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]
    n_lo: usize,
    #[cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]
    n_hi: usize,
    #[cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]
    chunks: usize,
    prefix_jobs: usize,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    bmask: [u32; 16],
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    basis: &'static [F128; 128],
    prefix_jobs_remaining: std::sync::atomic::AtomicUsize,
    launch: std::sync::Mutex<EarlyGpuLaunchState>,
}

impl AbEarlyGpuState {
    fn register_ab_buf(&self, ptr: usize, len: usize, provenance_hit: bool) {
        let mut g = self.launch.lock().unwrap_or_else(|e| e.into_inner());
        g.ab_buf = Some((ptr, len, provenance_hit));
        self.try_launch_locked(&mut g);
    }

    fn note_prefix_job_done(&self) {
        if self
            .prefix_jobs_remaining
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
            == 1
        {
            let mut g = self.launch.lock().unwrap_or_else(|e| e.into_inner());
            g.prefix_done = true;
            self.try_launch_locked(&mut g);
        }
    }

    fn try_launch_locked(&self, g: &mut EarlyGpuLaunchState) {
        if g.launched || !g.prefix_done {
            return;
        }
        let Some((ab_ptr, ab_len, provenance_hit)) = g.ab_buf else {
            return;
        };
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(ch) = g.challenge.as_ref() {
            g.launched = true;
            // SAFETY: `g` holds `launch`, keeping `ab_buf` live for submit;
            // `g.prefix_done == true` establishes happens-before over every
            // byte in `[0 .. self.chunks << 22)` and nothing writes those
            // chunks again; any job stored in `g.job` is joined or abandoned
            // before `storage` is freed or donated to round two.
            if let Some(job) = unsafe {
                crate::gpu_commit::launch_zc_ab_completion_ptr(
                    ab_ptr as *const u8,
                    ab_len,
                    provenance_hit,
                    self.chunks,
                    &self.bmask,
                    self.basis,
                    &ch.e_top,
                    &ch.eq_bot,
                    &ch.eq_hi,
                )
            } {
                g.job = Some(AbGpuPrefix { job });
            }
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let _ = (ab_ptr, ab_len, provenance_hit);
    }

    fn take_if_r_matches(&self, r: &[F128], n_lo: usize, n_hi: usize) -> Option<AbGpuPrefix> {
        let mut g = self.launch.lock().unwrap_or_else(|e| e.into_inner());
        g.ab_buf = None;
        g.launched = true;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let matched = self.n_lo == n_lo
                && self.n_hi == n_hi
                && g.challenge
                    .as_ref()
                    .is_some_and(|ch| ch.r.as_slice() == r);
            if matched {
                return g.job.take();
            }
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let _ = (r, n_lo, n_hi);
        let orphan = g.job.take();
        drop(g);
        if let Some(prefix) = orphan {
            prefix.abandon();
        }
        None
    }

    fn disarm_and_abandon(&self) {
        let orphan = {
            let mut g = self.launch.lock().unwrap_or_else(|e| e.into_inner());
            g.ab_buf = None;
            g.launched = true;
            g.job.take()
        };
        if let Some(prefix) = orphan {
            prefix.abandon();
        }
    }
}

struct AbEarlyBufGuard<'a> {
    state: &'a AbEarlyGpuState,
    armed: bool,
}

impl Drop for AbEarlyBufGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.state.disarm_and_abandon();
        }
    }
}

/// Shared handle linking `commit arm root` (only when the AB arm is still
/// running) with `precompute_ab_hetero` to launch `zc_ab_gather_steal(0..offer)`
/// on the idle GPU before Phase 4 begins.
#[derive(Clone)]
pub struct AbEarlyGpuHandle {
    state: std::sync::Arc<AbEarlyGpuState>,
}

impl AbEarlyGpuHandle {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        m: usize,
        k_skip: usize,
        padding: &PaddingSpec,
        identity_prefix: Option<Round1PinnedOnePrefixStatement>,
        producer_unit_bytes: Option<usize>,
        allow_early_gpu: bool,
    ) -> Option<Self> {
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = (m, k_skip, padding, identity_prefix, producer_unit_bytes, allow_early_gpu);
            None
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            if !allow_early_gpu
                || !crate::gpu_commit::d7_ab_early_enabled()
                || !crate::gpu_commit::zc_ab_mode_is_admitted()
                || crate::gpu_commit::zc_ab_mode_is_disabled()
                || !zc_ab_pre_hetero_enabled()
                || k_skip != K_SKIP
                || m < k_skip + N_INNER
            {
                return None;
            }
            let r_outer_len = m - k_skip - N_INNER;
            let n_hi = fold4_n_hi_from_env().min(r_outer_len);
            let n_lo = r_outer_len - n_hi;
            if n_lo != 12 || n_hi == 0 || n_hi > 7 {
                return None;
            }
            let hi_size = 1usize << n_hi;
            let share = crate::gpu_commit::d7_ab_early_offer();
            let chunks = share.min(hi_size);
            if chunks == 0 {
                return None;
            }
            let (within_outer_mask, b_med_counts) = build_b_med_counts(padding);
            if within_outer_mask >= 16 || b_med_counts.len() <= within_outer_mask {
                return None;
            }
            let basis = ab_completion_convert_basis()?;
            let representation = resolve_ab_representation(m, padding, identity_prefix);
            const OUTER_BYTES: usize = (1 << N_MEDIUM) * 64;
            let total_bytes = (1usize << m) / 8;
            let n_chunks = total_bytes / OUTER_BYTES;
            let chunks_per_job = ab_pre_chunks_per_job(n_chunks);
            let big_lo_size = 1usize << n_lo;
            let (job_chunks, n_jobs) = if let Some(unit_bytes) =
                producer_unit_bytes.filter(|_| zc_ab_producer_fused_enabled())
            {
                if unit_bytes == 0 || !unit_bytes.is_multiple_of(OUTER_BYTES) {
                    return None;
                }
                let unit_chunks = unit_bytes / OUTER_BYTES;
                if !n_chunks.is_multiple_of(unit_chunks) {
                    return None;
                }
                let n_units = n_chunks / unit_chunks;
                let units_per_job = match chunks_per_job / unit_chunks {
                    0 | 1 => 1,
                    u => u & !1,
                };
                let jc = units_per_job * unit_chunks;
                let nj = n_units.div_ceil(units_per_job);
                if nj * units_per_job != n_units {
                    return None;
                }
                (jc, nj)
            } else {
                let nj = n_chunks.div_ceil(chunks_per_job);
                if nj * chunks_per_job != n_chunks {
                    return None;
                }
                (chunks_per_job, nj)
            };
            if job_chunks == 0 || !big_lo_size.is_multiple_of(job_chunks) {
                return None;
            }
            let jobs_per_x_hi = big_lo_size / job_chunks;
            if n_jobs != hi_size * jobs_per_x_hi {
                return None;
            }
            let prefix_jobs = chunks * jobs_per_x_hi;
            let bmask = build_ab_gpu_bmask(within_outer_mask, &b_med_counts, representation);
            Some(Self {
                state: std::sync::Arc::new(AbEarlyGpuState {
                    m,
                    k_skip,
                    n_lo,
                    n_hi,
                    chunks,
                    prefix_jobs,
                    bmask,
                    basis,
                    prefix_jobs_remaining: std::sync::atomic::AtomicUsize::new(prefix_jobs),
                    launch: std::sync::Mutex::new(EarlyGpuLaunchState {
                        ab_buf: None,
                        prefix_done: prefix_jobs == 0,
                        launched: false,
                        challenge: None,
                        job: None,
                    }),
                }),
            })
        }
    }

    /// Publish L0-root-derived `r` on the commit thread (~4 µs, zero CPU table
    /// build) and launch `zc_ab_gather_steal(0..chunks)` immediately if the
    /// leading prefix jobs have finished writing `ab_inner`.
    pub fn publish_root_challenge(&self, r: &[F128]) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            if r.len() != self.state.m {
                return;
            }
            let r_outer = &r[self.state.k_skip + N_INNER..];
            let r_lo = &r_outer[..self.state.n_lo];
            let ch = EarlyGpuChallenge {
                r: r.to_vec(),
                e_top: build_eq_scaled(&r_lo[4..], d_inv()),
                eq_bot: build_eq(&r_lo[..4]),
                eq_hi: build_eq(&r_outer[self.state.n_lo..]),
            };
            let mut g = self.state.launch.lock().unwrap_or_else(|e| e.into_inner());
            g.challenge = Some(ch);
            self.state.try_launch_locked(&mut g);
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let _ = r;
    }
}

/// Producer of deferred packed A/B rows for the round-one AB precompute.
///
/// A witness generator may hand the prover A/B buffers whose rows are not
/// written yet, together with this producer.  The buffers are cut into
/// units of `unit_bytes` bytes of A (and the same range of B); a multiple of
/// the precompute's 1 KiB outer chunk.
/// `produce(unit, a_scratch, b_scratch, primed)` must materialise unit
/// `unit` of both buffers (bytes `unit * unit_bytes .. (unit + 1) *
/// unit_bytes`), exactly as the eager generator would have left them.  When
/// the scratch pointers are non-null, the scratch pair must also hold those
/// same `unit_bytes` bytes of A and of B when it returns.  `primed` says the
/// pair was last filled by this same producer, so bytes that are the same
/// for every unit may be left in place; with `primed == false` every byte
/// must be written.  It must be callable concurrently for distinct units
/// from any thread.
///
/// The precompute calls it exactly once per unit before it returns, so both
/// buffers are complete for every later reader (zerocheck round two).  On
/// the fused path the transform of a unit reads the scratch copy, which is
/// still in L1, instead of streaming the rows back from DRAM.
#[derive(Clone, Copy)]
pub struct Round1AbProducer<'a> {
    pub unit_bytes: usize,
    pub produce: &'a (dyn Fn(usize, *mut u8, *mut u8, bool) + Sync),
}

/// Kill switch of the round-two A/B rebuild: with
/// `FLOCK_NO_R2_AB_REBUILD=1` the round-one AB precompute publishes every
/// deferred A/B row to the global buffers and round two reads them there
/// (the record path). By default a deferred-producer prove whose round-two
/// GPU arm reads at most the R2-CS share ceiling's prefix
/// (`gpu_commit::ZC_R2_CS_SHARE_CEIL_PCT` of round two's chunks)
/// publishes only that prefix, and round two's CPU walk rebuilds every later
/// chunk's rows from the same producer into worker scratch and reads them
/// there (see [`round2_ab_rebuild_scope`]). Same rows, same proof. Read once
/// per process.
pub const ENV_NO_R2_AB_REBUILD: &str = "FLOCK_NO_R2_AB_REBUILD";

fn r2_ab_rebuild_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os(ENV_NO_R2_AB_REBUILD).as_deref() != Some(std::ffi::OsStr::new("1"))
    })
}

/// Set once something in this process found the rebuild's published prefix
/// short of what a reader wanted (a GPU share above it, a shape mismatch):
/// every later prove takes the record path.
static R2_AB_REBUILD_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Latch the round-two A/B rebuild off for the rest of the process.
pub(crate) fn round2_ab_rebuild_latch_off() {
    R2_AB_REBUILD_OFF.store(true, std::sync::atomic::Ordering::Relaxed);
}

type AbProduceFn = dyn Fn(usize, *mut u8, *mut u8, bool) + Sync;

/// One prove's round-two A/B rebuild (see [`round2_ab_rebuild_scope`]).
#[derive(Clone, Copy)]
pub(crate) struct Round2AbRebuild {
    a: usize,
    b: usize,
    len: usize,
    /// Leading bytes of A (and of B) whose rows are in the buffers (the
    /// GPU arm reads within them).
    pub(crate) published: usize,
    /// Round two's CPU walk rebuilds every chunk at or past this byte
    /// offset (at most `published`) and reads the buffers below it.
    pub(crate) rebuild_from: usize,
    pub(crate) unit_bytes: usize,
    /// The producer, its lifetime erased: only reachable while the scope
    /// that registered it lives (see [`round2_ab_rebuild_scope`]).
    produce: &'static AbProduceFn,
    /// Unique per registration (a worker scratch filled for one id is not
    /// primed for another).
    pub(crate) id: u64,
}

impl Round2AbRebuild {
    /// Write unit `unit`'s rows into the scratch pair (`primed` as in
    /// [`Round1AbProducer`]); units at or past the published prefix leave the
    /// global rows unwritten.
    ///
    /// # Safety
    /// Both scratch pointers valid for `unit_bytes` bytes; the registering
    /// scope is alive.
    #[inline(always)]
    pub(crate) unsafe fn produce_into(&self, unit: usize, a_scratch: *mut u8, b_scratch: *mut u8, primed: bool) {
        (self.produce)(unit, a_scratch, b_scratch, primed)
    }

    /// Publish every row past the prefix to the global buffers (the record
    /// path's buffers, for a reader that reads them there).
    pub(crate) fn complete_globals(&self) {
        use rayon::prelude::*;
        let produce = self.produce;
        (self.published / self.unit_bytes..self.len / self.unit_bytes)
            .into_par_iter()
            .with_min_len(64)
            .for_each(|unit| produce(unit, core::ptr::null_mut(), core::ptr::null_mut(), false));
    }
}

static R2_AB_REBUILDS: std::sync::Mutex<Vec<Round2AbRebuild>> = std::sync::Mutex::new(Vec::new());
static R2_AB_REBUILD_NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Registration of a prove's round-two A/B rebuild; dropping it withdraws
/// the registration (round two normally takes it first).
pub struct Round2AbRebuildScope<'a> {
    id: u64,
    _producer: core::marker::PhantomData<&'a ()>,
}

impl Drop for Round2AbRebuildScope<'_> {
    fn drop(&mut self) {
        let mut list = R2_AB_REBUILDS.lock().unwrap_or_else(|e| e.into_inner());
        list.retain(|r| r.id != self.id);
    }
}

/// Bytes of A (and of B) the AB arm must publish for the next prove when
/// round two rebuilds the rest; `None` = the record path (publish every
/// row). `total_bytes` is the byte length of each buffer (`2^m / 8`). The
/// prefix is the R2-CS share ceiling's chunks of the lookahead sweep, and is
/// offered only while the round-two GPU arm's next launch reads within it
/// (`gpu_commit::zc_r2_gpu_read_bound`; a launch that would read past it
/// anyway is clamped to it and latches the rebuild off).
pub fn round2_ab_rebuild_published_bytes(total_bytes: usize) -> Option<usize> {
    let (cap, hi_size, chunk_bytes) = round2_ab_rebuild_geometry(total_bytes)?;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let gpu_reads = crate::gpu_commit::zc_r2_gpu_read_bound(hi_size);
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let gpu_reads = {
        let _ = hi_size;
        0usize
    };
    (gpu_reads <= cap).then_some(cap * chunk_bytes)
}

/// Byte offset past which round two's CPU walk rebuilds the rows of a prove
/// whose buffers hold complete rows (no deferred producer, e.g. the warm-up
/// prove that calibrates the R2-CS share): the same chunks a deferred prove
/// rebuilds, so the calibration prices the walk the timed proves run.
/// `None` = the record path. `total_bytes` as in
/// [`round2_ab_rebuild_published_bytes`].
pub fn round2_ab_rebuild_complete_from_bytes(total_bytes: usize) -> Option<usize> {
    let (cap, _, chunk_bytes) = round2_ab_rebuild_geometry(total_bytes)?;
    Some(round2_ab_rebuild_cpu_from(cap * chunk_bytes))
}

/// Where round two's CPU walk starts rebuilding, for a prove whose AB arm
/// published `published` bytes: right past the published prefix.
pub fn round2_ab_rebuild_cpu_from(published: usize) -> usize {
    published
}

/// `(cap chunks, hi_size, chunk bytes)` of the rebuild for `total_bytes`
/// buffers, or `None` (switch, latch, shape).
fn round2_ab_rebuild_geometry(total_bytes: usize) -> Option<(usize, usize, usize)> {
    if !r2_ab_rebuild_enabled() || R2_AB_REBUILD_OFF.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    if !total_bytes.is_power_of_two() {
        return None;
    }
    let m = (total_bytes * 8).trailing_zeros() as usize;
    let (hi_size, chunk_bytes) = crate::zerocheck::multilinear::round2_lookahead_chunk_geometry(m)?;
    if hi_size * chunk_bytes != total_bytes {
        return None;
    }
    let cap = hi_size * crate::gpu_commit::ZC_R2_CS_SHARE_CEIL_PCT / 100;
    (cap > 0 && cap < hi_size).then_some((cap, hi_size, chunk_bytes))
}

/// Register a prove's round-two A/B rebuild: the leading `published` bytes
/// of `a_packed` / `b_packed` hold their rows (the AB arm published only
/// those; all of them for complete buffers), and round two (which takes this
/// registration, matched by the buffers' addresses and length) rebuilds
/// every chunk at or past `rebuild_from` through `producer` into worker
/// scratch. A reader that needs the global rows past the prefix publishes
/// them first (`Round2AbRebuild::complete_globals`).
///
/// # Safety
/// While the scope lives: both buffers are valid for `len` bytes and written
/// by nothing but `producer`; `producer` keeps the [`Round1AbProducer`]
/// contract, except that called with non-null scratch for a unit at or past
/// `rebuild_from / unit_bytes` it writes only the scratch pair, and called
/// with null scratch it writes the unit's global rows. The leading
/// `published` bytes of both buffers are complete before round two runs.
pub unsafe fn round2_ab_rebuild_scope<'a>(
    a_packed: *const u8,
    b_packed: *const u8,
    len: usize,
    published: usize,
    rebuild_from: usize,
    producer: Round1AbProducer<'a>,
) -> Round2AbRebuildScope<'a> {
    assert!(producer.unit_bytes > 0 && published.is_multiple_of(producer.unit_bytes));
    assert!(rebuild_from <= published && rebuild_from.is_multiple_of(producer.unit_bytes));
    assert!(published <= len && len.is_multiple_of(producer.unit_bytes));
    let id = R2_AB_REBUILD_NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: the registration (the only holder of this reference) is
    // withdrawn when the scope drops, before `'a` ends; round two copies it
    // out only while the prove that owns the scope runs.
    let produce: &'static AbProduceFn = unsafe {
        core::mem::transmute::<&'a (dyn Fn(usize, *mut u8, *mut u8, bool) + Sync + 'a), &'static AbProduceFn>(
            producer.produce,
        )
    };
    let mut list = R2_AB_REBUILDS.lock().unwrap_or_else(|e| e.into_inner());
    list.push(Round2AbRebuild {
        a: a_packed as usize,
        b: b_packed as usize,
        len,
        published,
        rebuild_from,
        unit_bytes: producer.unit_bytes,
        produce,
        id,
    });
    Round2AbRebuildScope { id, _producer: core::marker::PhantomData }
}

/// Take the round-two A/B rebuild registered for these buffers, if any
/// (once: a later round two over a recycled allocation finds nothing).
pub(crate) fn round2_ab_rebuild_take(a_packed: &[u8], b_packed: &[u8]) -> Option<Round2AbRebuild> {
    let mut list = R2_AB_REBUILDS.lock().unwrap_or_else(|e| e.into_inner());
    let at = list.iter().position(|r| {
        r.a == a_packed.as_ptr() as usize && r.b == b_packed.as_ptr() as usize && r.len == a_packed.len() && r.len == b_packed.len()
    })?;
    Some(list.swap_remove(at))
}

/// Same-binary control for the fused producer path: with exactly
/// `FLOCK_NO_ZC_AB_PRODUCER_FUSED=1` every unit is produced up front (no
/// scratch) and the incumbent precompute then reads the buffers.
pub const ENV_NO_ZC_AB_PRODUCER_FUSED: &str = "FLOCK_NO_ZC_AB_PRODUCER_FUSED";

fn zc_ab_producer_fused_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os(ENV_NO_ZC_AB_PRODUCER_FUSED).as_deref()
            != Some(std::ffi::OsStr::new("1"))
    })
}

/// Whether [`precompute_round1_ab_inner_packed_padded_produced`] takes the
/// fused arm, i.e. calls the producer with worker scratch, one job's units
/// in ascending order on one thread, every job starting at an even unit.
pub fn zc_ab_producer_fused_active() -> bool {
    zc_ab_producer_fused_enabled() && zc_ab_pre_hetero_enabled()
}

/// [`precompute_round1_ab_inner_packed_padded_with_tail`] for A/B buffers
/// whose rows are deferred to `producer` (see [`Round1AbProducer`]).  The
/// output is byte-identical to producing every unit first and then calling
/// the plain function.
///
/// # Safety
/// `a_packed` / `b_packed` must each be valid for `2^m / 8` bytes for the
/// duration of the call, and nothing but `producer` may write them during
/// it.  They are raw pointers because the producer writes the buffers
/// while the precompute runs; shared slices are formed only over ranges
/// whose production has completed.
#[allow(clippy::too_many_arguments)]
pub unsafe fn precompute_round1_ab_inner_packed_padded_produced(
    a_packed: *const u8,
    b_packed: *const u8,
    m: usize,
    k_skip: usize,
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
    identity_prefix: Option<Round1PinnedOnePrefixStatement>,
    tail: Option<&(dyn Fn() + Sync)>,
    producer: Round1AbProducer<'_>,
) -> Round1AbInner {
    // SAFETY: caller upholds `precompute_round1_ab_inner_packed_padded_produced` contract.
    unsafe {
        precompute_round1_ab_inner_packed_padded_produced_with_early(
            a_packed,
            b_packed,
            m,
            k_skip,
            inv_table,
            padding,
            identity_prefix,
            tail,
            producer,
            None,
        )
    }
}

/// [`precompute_round1_ab_inner_packed_padded_produced`] with optional early
/// GPU prefix launch handle ([`AbEarlyGpuHandle`]).
///
/// # Safety
/// Same as [`precompute_round1_ab_inner_packed_padded_produced`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn precompute_round1_ab_inner_packed_padded_produced_with_early(
    a_packed: *const u8,
    b_packed: *const u8,
    m: usize,
    k_skip: usize,
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
    identity_prefix: Option<Round1PinnedOnePrefixStatement>,
    tail: Option<&(dyn Fn() + Sync)>,
    producer: Round1AbProducer<'_>,
    early_gpu: Option<AbEarlyGpuHandle>,
) -> Round1AbInner {
    const OUTER_BYTES: usize = (1 << N_MEDIUM) * 64;
    let total_bytes = (1usize << m) / 8;
    assert!(producer.unit_bytes > 0 && producer.unit_bytes.is_multiple_of(OUTER_BYTES));
    assert!(total_bytes.is_multiple_of(producer.unit_bytes));
    let fused = zc_ab_producer_fused_enabled() && zc_ab_pre_hetero_enabled();
    if !fused {
        produce_all_ab_units(producer, total_bytes / producer.unit_bytes);
    }
    // SAFETY: on the fused path the body never reads through these slices
    // (every row comes from the producer's scratch); otherwise every unit
    // was produced above and the buffers are no longer written.
    let (a_packed, b_packed) = unsafe {
        (
            core::slice::from_raw_parts(a_packed, total_bytes),
            core::slice::from_raw_parts(b_packed, total_bytes),
        )
    };
    precompute_round1_ab_inner_packed_padded_body(
        a_packed,
        b_packed,
        m,
        k_skip,
        inv_table,
        padding,
        ab_pre_nt_enabled(),
        ab_compact_store_enabled(),
        true,
        identity_prefix,
        tail,
        fused.then_some(producer),
        None,
        early_gpu.map(|h| h.state),
    )
}

/// Produce every deferred A/B unit without a scratch copy (the non-fused
/// control and every route that does not run the two-pool queue).
fn produce_all_ab_units(producer: Round1AbProducer<'_>, n_units: usize) {
    const UNITS_PER_JOB: usize = 64;
    crate::epool::run_hetero_chunks_stateful_with_tail(
        n_units.div_ceil(UNITS_PER_JOB),
        || (),
        |_, job| {
            let start = job * UNITS_PER_JOB;
            for unit in start..(start + UNITS_PER_JOB).min(n_units) {
                (producer.produce)(unit, core::ptr::null_mut(), core::ptr::null_mut(), false);
            }
        },
        None,
    );
}

/// Full-write scratch arm for the untimed exact-contention replay. It never
/// consumes or advances compact-backing provenance. The optional C1 receipt
/// has the same producer precondition as the normal precompute above.
pub fn precompute_round1_ab_inner_packed_padded_for_exact_tune(
    a_packed: &[u8],
    b_packed: &[u8],
    m: usize,
    k_skip: usize,
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
    identity_prefix: Option<Round1PinnedOnePrefixStatement>,
) -> Round1AbInner {
    precompute_round1_ab_inner_packed_padded_body(
        a_packed,
        b_packed,
        m,
        k_skip,
        inv_table,
        padding,
        ab_pre_nt_enabled(),
        false,
        false,
        identity_prefix,
        None,
        None,
        None,
        None,
    )
}

/// Output backing for repeated exact-tune replays: allocated and zeroed
/// ONCE (untimed, before the split sweep), then reused by every replay.
///
/// The plain replay above takes a scratch buffer per call, finds no
/// provenance token, and so zero-fills all `2^m / 8` bytes on one thread
/// before any transform job starts, then stores every dead tail row. The
/// timed prove's arm does neither (its backing is a token hit, so it skips
/// the fill and takes the compact store arm). The fill is a single-threaded
/// 512 MiB memset at the very start of each replay: it delays the replay's
/// real work by milliseconds and adds a burst of write traffic that the
/// GPU prefix and the CPU suffix of the graph sample then contend with, so
/// every sweep sample saw more A/B work left (and more memory traffic) than
/// the timed commit window does. A backing that every byte of has been
/// written lets the replay take the timed prove's own store arm: the
/// replay's output is discarded, so which bytes the compact arm leaves
/// alone never matters, only that all of them are initialized.
pub struct ExactTuneBacking(Vec<F128>);

impl ExactTuneBacking {
    /// Zeroed backing for an `m`-variable A/B replay.
    pub fn zeroed(m: usize) -> Self {
        let n = (1usize << m) / 8 / core::mem::size_of::<F128>();
        let mut v = crate::scratch::take_f128(n);
        // SAFETY: exclusively owned, `n` F128s long; zero is a valid F128.
        unsafe { core::ptr::write_bytes(v.as_mut_ptr().cast::<u8>(), 0, n * core::mem::size_of::<F128>()) };
        Self(v)
    }
}

impl Drop for ExactTuneBacking {
    fn drop(&mut self) {
        crate::scratch::give_f128(core::mem::take(&mut self.0));
    }
}

/// [`precompute_round1_ab_inner_packed_padded_for_exact_tune`] into a
/// reused, fully initialized [`ExactTuneBacking`], with the timed prove's
/// store flavor (compact dead-row skip). Returns the backing for the next
/// replay. The transform output is discarded by every caller.
#[allow(clippy::too_many_arguments)]
pub fn precompute_round1_ab_inner_packed_padded_for_exact_tune_into(
    a_packed: &[u8],
    b_packed: &[u8],
    m: usize,
    k_skip: usize,
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
    identity_prefix: Option<Round1PinnedOnePrefixStatement>,
    backing: ExactTuneBacking,
) -> ExactTuneBacking {
    let mut inner = precompute_round1_ab_inner_packed_padded_body(
        a_packed,
        b_packed,
        m,
        k_skip,
        inv_table,
        padding,
        ab_pre_nt_enabled(),
        ab_compact_store_enabled(),
        false,
        identity_prefix,
        None,
        None,
        Some(backing),
        None,
    );
    ExactTuneBacking(core::mem::take(&mut inner.storage))
}

/// Store-flavor-parameterized body; the public wrapper passes the latched env
/// choices, tests compare arms byte-for-byte in one process. `nt` selects the
/// non-temporal drain vs the incumbent cached store; `compact` selects the
/// QS3 tail-skip vs the incumbent zero-fill of the dead skipped-`b_med` rows.
#[cfg(test)]
fn precompute_round1_ab_inner_packed_padded_with_flavor(
    a_packed: &[u8],
    b_packed: &[u8],
    m: usize,
    k_skip: usize,
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
    nt: bool,
    compact: bool,
    identity_prefix: Option<Round1PinnedOnePrefixStatement>,
) -> Round1AbInner {
    precompute_round1_ab_inner_packed_padded_body(
        a_packed, b_packed, m, k_skip, inv_table, padding, nt, compact, true, identity_prefix,
        None, None, None, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn precompute_round1_ab_inner_packed_padded_body(
    a_packed: &[u8],
    b_packed: &[u8],
    m: usize,
    k_skip: usize,
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
    nt: bool,
    compact: bool,
    use_provenance: bool,
    identity_prefix: Option<Round1PinnedOnePrefixStatement>,
    tail: Option<&(dyn Fn() + Sync)>,
    producer: Option<Round1AbProducer<'_>>,
    backing: Option<ExactTuneBacking>,
    early_gpu: Option<std::sync::Arc<AbEarlyGpuState>>,
) -> Round1AbInner {
    use rayon::prelude::*;

    assert_eq!(k_skip, K_SKIP, "optimized variant is k_skip=6 only");
    assert!(
        m >= k_skip + N_INNER,
        "m must be ≥ k_skip + N_INNER ({}) for the shift_reduce optimization",
        k_skip + N_INNER
    );
    let total_bytes = (1usize << m) / 8;
    assert_eq!(a_packed.len(), total_bytes);
    assert_eq!(b_packed.len(), total_bytes);
    assert_eq!(inv_table.k, k_skip);
    assert_eq!(total_bytes % core::mem::size_of::<F128>(), 0);

    let representation = resolve_ab_representation(m, padding, identity_prefix);

    let (within_outer_mask, b_med_counts) = build_b_med_counts(padding);
    // The BLAKE3 R1CS has two 8192-bit windows per 16384-bit block. Besides
    // the full all-ones B rows at b_med 0/1 and the single-K0 tail, two mixed
    // rows have fixed one-valued K subsets: K0..1 at first-window b_med 2 and
    // K4..7 at second-window b_med 13. Restrict runtime sniffing to these five
    // candidates; every other block enters the generic kernel directly.
    let blake3_static_layout = padding.k_log == 14 && padding.useful_bits_per_block == 15_409;
    let static_b_context = kernels::prepare_static_b_context(inv_table, blake3_static_layout);
    const OUTER_BYTES: usize = (1 << N_MEDIUM) * 64;
    debug_assert_eq!(OUTER_BYTES, (1 << N_INNER) * N_CHUNKS);

    // Compact stores leave dead tail rows unwritten, yet the completion path
    // forms ordinary block references spanning those rows. Admit sparse
    // writes only on an exact allocation returned from a prior full R2
    // overwrite. A cold miss still has scratch's uninitialized contract, so
    // raw-zero the complete allocation before constructing any reference and
    // force the historical full-store arm for that warmup/fail-safe proof.
    let storage_len = total_bytes / core::mem::size_of::<F128>();
    let from_backing = backing.is_some();
    let (mut storage, token_hit) = if let Some(mut b) = backing {
        // Fully initialized by construction (`ExactTuneBacking::zeroed`):
        // treat as a hit so the fill is skipped and the compact arm runs.
        assert_eq!(b.0.len(), storage_len);
        (core::mem::take(&mut b.0), true)
    } else if use_provenance {
        crate::scratch::take_f128_with_token(storage_len, AB_COMPACT_R2_FULL_INIT_TAG)
    } else {
        (crate::scratch::take_f128(storage_len), false)
    };
    // Allocation identity only (see `Round1AbInner::provenance_hit`): a
    // tuner-supplied backing reports `token_hit` without any provenance.
    let provenance_hit = use_provenance && token_hit && !from_backing;
    if use_provenance && token_hit {
        AB_COMPACT_BACKING_TOKEN_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else if use_provenance {
        AB_COMPACT_BACKING_TOKEN_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if !token_hit {
        // SAFETY: `storage` is exclusively owned and exposes exactly
        // `total_bytes`; zero is a valid object representation for F128.
        unsafe { core::ptr::write_bytes(storage.as_mut_ptr().cast::<u8>(), 0, total_bytes) };
    }
    if use_provenance && crate::zc_timing_env_on() {
        let (hits, misses) = ab_compact_backing_token_counts();
        eprintln!("[ab-compact-provenance] token_hit={token_hit} totals(hit={hits},miss={misses})");
    }
    let compact = compact && token_hit;
    let out_ptr = storage.as_mut_ptr().cast::<u8>();

    if zc_ab_pre_hetero_enabled() {
        let n_chunks = total_bytes / OUTER_BYTES;
        if let Some(early) = early_gpu.as_deref() {
            early.register_ab_buf(out_ptr as usize, total_bytes, provenance_hit);
        }
        let mut buf_guard = early_gpu
            .as_deref()
            .map(|state| AbEarlyBufGuard { state, armed: true });
        let ranked_fast_policy = ranked_ab_pre_fast_policy_hoist_shape(
            m,
            k_skip,
            n_chunks,
            padding.k_log,
            padding.useful_bits_per_block,
            rayon::current_num_threads(),
            crate::epool::helper_pool().map_or(0, rayon::ThreadPool::current_num_threads),
            kernels::static_b_context_is_prepared(static_b_context),
            zc_ab_pre_fast_policy_hoist_enabled(),
        ) && kernels::fast_shift_reduce_enabled();
        if ranked_fast_policy {
            if nt && ab_pre_nt_direct_enabled() {
                precompute_ab_hetero::<{ kernels::AB_FAST_POLICY_FORCE_FAST }, true>(
                    a_packed,
                    b_packed,
                    inv_table,
                    within_outer_mask,
                    &b_med_counts,
                    blake3_static_layout,
                    static_b_context,
                    nt,
                    compact,
                    representation,
                    n_chunks,
                    out_ptr,
                    tail,
                    producer,
                    early_gpu.as_deref(),
                );
            } else {
                precompute_ab_hetero::<{ kernels::AB_FAST_POLICY_FORCE_FAST }, false>(
                    a_packed,
                    b_packed,
                    inv_table,
                    within_outer_mask,
                    &b_med_counts,
                    blake3_static_layout,
                    static_b_context,
                    nt,
                    compact,
                    representation,
                    n_chunks,
                    out_ptr,
                    tail,
                    producer,
                    early_gpu.as_deref(),
                );
            }
        } else {
            precompute_ab_hetero::<{ kernels::AB_FAST_POLICY_PROCESS }, false>(
                a_packed,
                b_packed,
                inv_table,
                within_outer_mask,
                &b_med_counts,
                blake3_static_layout,
                static_b_context,
                nt,
                compact,
                representation,
                n_chunks,
                out_ptr,
                tail,
                producer,
                early_gpu.as_deref(),
            );
        }
        if let Some(g) = buf_guard.as_mut() {
            g.armed = false;
        }
        drop(buf_guard);
        return Round1AbInner {
            storage,
            representation,
            provenance_hit,
            early_gpu: std::sync::Mutex::new(early_gpu),
        };
    }

    assert!(
        producer.is_none(),
        "a deferred A/B producer requires the two-pool precompute queue"
    );
    let out_bytes: &mut [u8] =
        unsafe { core::slice::from_raw_parts_mut(out_ptr, total_bytes) };
    out_bytes
        .par_chunks_mut(OUTER_BYTES)
        .enumerate()
        .for_each_init(
            || ([F8::ZERO; ELL], [F8::ZERO; ELL]),
            |(a_col, b_col), (x_outer, out_outer)| {
                precompute_ab_one_chunk::<{ kernels::AB_FAST_POLICY_PROCESS }, false>(
                    a_packed,
                    b_packed,
                    inv_table,
                    within_outer_mask,
                    &b_med_counts,
                    blake3_static_layout,
                    static_b_context,
                    nt,
                    compact,
                    representation,
                    x_outer,
                    x_outer * OUTER_BYTES,
                    out_outer,
                    a_col,
                    b_col,
                    None,
                    0,
                );
            },
        );

    Round1AbInner {
        storage,
        representation,
        provenance_hit,
        early_gpu: std::sync::Mutex::new(None),
    }
}

/// Use a deeper queue for the sequential block-cyclic scheduler so the ranked
#[inline]
fn ab_pre_chunks_per_job(n_chunks: usize) -> usize {
    n_chunks.div_ceil(2048).max(1)
}

/// Ranked-shape selector for resolving the process-wide Horner policy once
/// before the AB queue starts. Every other shape retains the incumbent
/// per-row policy lookup so this codegen specialization cannot perturb
/// library callers or differently provisioned workers.
#[allow(clippy::too_many_arguments)]
fn ranked_ab_pre_fast_policy_hoist_shape(
    m: usize,
    k_skip: usize,
    n_chunks: usize,
    k_log: usize,
    useful_bits_per_block: usize,
    main_threads: usize,
    helper_threads: usize,
    prepared_static_b: bool,
    enabled: bool,
) -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && enabled
        && m == 32
        && k_skip == K_SKIP
        && n_chunks == (1 << 19)
        && k_log == 14
        && useful_bits_per_block == 15_409
        && main_threads == 10
        && helper_threads == 4
        && prepared_static_b
}

/// Exact same-binary rollback for the ranked AB policy specialization.
pub const ENV_NO_ZC_AB_PRE_FAST_POLICY_HOIST: &str = "FLOCK_NO_ZC_AB_PRE_FAST_POLICY_HOIST";

fn zc_ab_pre_fast_policy_hoist_enabled() -> bool {
    crate::env_once_sweep!(
        std::env::var_os(ENV_NO_ZC_AB_PRE_FAST_POLICY_HOIST).as_deref()
            != Some(std::ffi::OsStr::new("1"))
    )
}

/// Compile-time default for the QS5 hetero AB-precompute drain (the ranked
/// decision must be a constant; ranked workers run with a cleared
/// environment). A/B-CONTROL: set exactly `FLOCK_NO_ZC_AB_PRE_HETERO=1` for
/// the incumbent main-pool-only drain, same binary, byte-identical output.
pub const ZC_AB_PRE_HETERO_DEFAULT: bool = true;
pub const ENV_NO_ZC_AB_PRE_HETERO: &str = "FLOCK_NO_ZC_AB_PRE_HETERO";

fn zc_ab_pre_hetero_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        ZC_AB_PRE_HETERO_DEFAULT
            && std::env::var_os(ENV_NO_ZC_AB_PRE_HETERO).as_deref()
                != Some(std::ffi::OsStr::new("1"))
    })
}

/// Drain the ranked AB precompute through both core clusters. The const policy
/// lets the ranked arm fold away the process-wide Horner flag inside the hot
/// row dispatcher. `FORCE_DIRECT` additionally folds away the direct-store
/// OnceLock lookup and stack-bounce alternative after the caller has checked
/// both `nt` and the process-wide direct-store kill switch.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn precompute_ab_hetero<const FAST_POLICY: u8, const FORCE_DIRECT: bool>(
    a_packed: &[u8],
    b_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    blake3_static_layout: bool,
    static_b_context: Option<kernels::StaticBContext>,
    nt: bool,
    compact: bool,
    representation: Round1AbRepresentation,
    n_chunks: usize,
    out_ptr: *mut u8,
    tail: Option<&(dyn Fn() + Sync)>,
    producer: Option<Round1AbProducer<'_>>,
    early_gpu: Option<&AbEarlyGpuState>,
) {
    // This is a private specialization contract, but keep it checked in
    // release builds so a future caller cannot accidentally select
    // non-temporal direct stores while requesting the cached-store mode.
    if FORCE_DIRECT {
        assert!(
            nt,
            "FORCE_DIRECT requires the non-temporal AB-precompute mode"
        );
    }

    const OUTER_BYTES: usize = (1 << N_MEDIUM) * 64;
    // Process each queue-owned slab monotonically. This removes permutation
    // generation and maximizes spatial locality; queue-level heterogeneity still
    // distributes independent slabs dynamically.
    let chunks_per_job = ab_pre_chunks_per_job(n_chunks);
    let out_base = crate::epool::SyncPtr(out_ptr);
    // Resolve the rollback once before worker/row dispatch; no table setup.
    #[cfg(target_arch = "aarch64")]
    let transform_trim = ab_transform_trim_enabled();
    #[cfg(not(target_arch = "aarch64"))]
    let transform_trim = std::env::var_os("FLOCK_NO_TRANSFORM_TRIM").as_deref()
        != Some(std::ffi::OsStr::new("1"));
    if let Some(producer) = producer {
        // Deferred A/B rows: each job produces its units one at a time into
        // a worker-local scratch and transforms them from there, so the
        // precompute never streams A/B back from DRAM.  Jobs keep the plain
        // drain's size, rounded down to whole units; every chunk still
        // writes only its own disjoint 1 KiB of output, so the bytes are
        // identical to the plain drain's.
        let unit_bytes = producer.unit_bytes;
        let unit_chunks = unit_bytes / OUTER_BYTES;
        assert!(unit_chunks > 0 && unit_bytes.is_multiple_of(OUTER_BYTES));
        assert!(n_chunks.is_multiple_of(unit_chunks));
        let n_units = n_chunks / unit_chunks;
        // Even, so unit pairs (2u, 2u + 1) always share a job and a thread
        // (the producer may pair them; see `zc_ab_producer_fused_active`).
        // 42 at the ranked shape, unchanged.
        let units_per_job = match chunks_per_job / unit_chunks {
            0 | 1 => 1,
            u => u & !1,
        };
        let n_jobs = n_units.div_ceil(units_per_job);
        // Every chunk's static-B window run, when each has one: a worker
        // with a unit form then writes those rows with one call per unit.
        let window_runs = ab_window_unit_runs::<FAST_POLICY, FORCE_DIRECT>(
            inv_table,
            within_outer_mask,
            b_med_counts,
            blake3_static_layout,
            static_b_context,
            nt,
            representation,
        );
        #[cfg(target_arch = "aarch64")]
        let static_b_certified =
            kernels::aarch64::is_static_b_certified(b_packed.as_ptr(), b_packed.len());
        #[cfg(not(target_arch = "aarch64"))]
        let static_b_certified = false;
        crate::epool::run_hetero_chunks_stateful_with_tail(
            n_jobs,
            || {
                #[cfg(target_arch = "aarch64")]
                kernels::aarch64::ab_kara_note_worker();
                let window_plan = ab_window_rows_worker_plan_with_trim(transform_trim);
                (
                    [F8::ZERO; ELL],
                    [F8::ZERO; ELL],
                    AbUnitScratch::new(unit_bytes),
                    window_plan,
                    ab_window_unit_worker_plan(window_plan, static_b_certified).zip(window_runs),
                    ab_mixed_row_worker_plan(),
                )
            },
            |(a_col, b_col, scratch, window_plan, window_unit, mixed_plan), job| {
                let window_plan = *window_plan;
                let window_unit = *window_unit;
                let mixed_plan = *mixed_plan;
                let unit_start = job * units_per_job;
                let unit_end = (unit_start + units_per_job).min(n_units);
                for unit in unit_start..unit_end {
                    let (a_unit, b_unit) =
                        scratch.fill(unit, |a, b, primed| (producer.produce)(unit, a, b, primed));
                    // SAFETY: this job owns the output of its units.
                    unsafe {
                        precompute_ab_unit::<FAST_POLICY, FORCE_DIRECT>(
                            a_unit,
                            b_unit,
                            inv_table,
                            within_outer_mask,
                            b_med_counts,
                            blake3_static_layout,
                            static_b_context,
                            nt,
                            compact,
                            representation,
                            unit * unit_chunks,
                            unit_chunks,
                            0,
                            out_base.ptr().add(unit * unit_chunks * OUTER_BYTES),
                            a_col,
                            b_col,
                            window_plan,
                            window_unit,
                            mixed_plan,
                            static_b_certified,
                        );
                    }
                }
                if let Some(early) = early_gpu
                    && job < early.prefix_jobs
                {
                    early.note_prefix_job_done();
                }
            },
            tail,
        );
        return;
    }
    let n_jobs = n_chunks.div_ceil(chunks_per_job);
    crate::epool::run_hetero_chunks_stateful_with_tail(
        n_jobs,
        || {
            #[cfg(target_arch = "aarch64")]
            kernels::aarch64::ab_kara_note_worker();
            (
                [F8::ZERO; ELL],
                [F8::ZERO; ELL],
                ab_window_rows_worker_plan_with_trim(transform_trim),
                ab_mixed_row_worker_plan(),
            )
        },
        |(a_col, b_col, window_plan, mixed_plan), job| {
            let window_plan = *window_plan;
            let mixed_plan = *mixed_plan;
            let chunk_start = job * chunks_per_job;
            let chunk_end = (chunk_start + chunks_per_job).min(n_chunks);
            let slab_len = chunk_end - chunk_start;
            for offset in 0..slab_len {
                let x_outer = chunk_start + offset;
                // aarch64: this drain walks its slab monotonically, so the
                // next chunk's packed rows are known. Start their lines while
                // this chunk is transformed; the hint addresses are inside
                // the two packed slices because `next + 1 < n_chunks`.
                #[cfg(target_arch = "aarch64")]
                if offset + 8 < slab_len {
                    let next = (x_outer + 8) * OUTER_BYTES;
                    for line in 0..8 {
                        // SAFETY: `next + 1023 < a_packed.len()` by the guard.
                        unsafe {
                            core::arch::asm!(
                                "prfm pldl1keep, [{p}]",
                                p = in(reg) a_packed.as_ptr().add(next + line * 128),
                                options(nostack, preserves_flags, readonly)
                            );
                            core::arch::asm!(
                                "prfm pldl1keep, [{p}]",
                                p = in(reg) b_packed.as_ptr().add(next + line * 128),
                                options(nostack, preserves_flags, readonly)
                            );
                        }
                    }
                }
                // SAFETY: offset is within this queue job's disjoint output slab.
                let out_outer = unsafe {
                    core::slice::from_raw_parts_mut(
                        out_base.ptr().add(x_outer * OUTER_BYTES),
                        OUTER_BYTES,
                    )
                };
                precompute_ab_one_chunk::<FAST_POLICY, FORCE_DIRECT>(
                    a_packed,
                    b_packed,
                    inv_table,
                    within_outer_mask,
                    b_med_counts,
                    blake3_static_layout,
                    static_b_context,
                    nt,
                    compact,
                    representation,
                    x_outer,
                    x_outer * OUTER_BYTES,
                    out_outer,
                    a_col,
                    b_col,
                    window_plan,
                    mixed_plan,
                );
            }
            if let Some(early) = early_gpu
                && job < early.prefix_jobs
            {
                early.note_prefix_job_done();
            }
        },
        tail,
    );
}

/// Paired scratch slots (`FLOCK_NO_AB_PAIR_SCRATCH=1` kills): the fused arm
/// writes unit `u` to slot `u & 1` of a two-unit scratch laid out as
/// `[A(2s) A(2s+1) | B(2s) B(2s+1)]`, so right after an odd unit is produced
/// the A rows (and the B rows) of the unit pair `(u - 1, u)` sit back to back
/// in the worker's L1. A producer that consumes unit pairs (the root lincheck
/// stripe: one stripe group = 8 blocks = two quads) can then read both quads
/// in place instead of keeping its own copy of the even one. The transform
/// reads the same bytes either way.
pub const ENV_NO_AB_PAIR_SCRATCH: &str = "FLOCK_NO_AB_PAIR_SCRATCH";

fn ab_pair_scratch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os(ENV_NO_AB_PAIR_SCRATCH).as_deref() != Some(std::ffi::OsStr::new("1"))
    })
}

/// Whether the fused arm hands the producer paired scratch slots: for an odd
/// unit `u` whose even partner `u - 1` was the previous unit produced on the
/// same worker, `a_scratch - unit_bytes` / `b_scratch - unit_bytes` still
/// hold unit `u - 1`'s complete A / B rows. A producer must still check that
/// the partner was produced into exactly those addresses (see
/// `prover::AbStripeEmitter`); anything else is not guaranteed.
pub fn zc_ab_pair_scratch_active() -> bool {
    zc_ab_producer_fused_active() && ab_pair_scratch_enabled()
}

/// Worker-local copy of one deferred A/B unit: `unit_bytes` of A followed by
/// `unit_bytes` of B, 64-byte aligned; with paired slots (see
/// [`ENV_NO_AB_PAIR_SCRATCH`]) two units, `[A0 A1 | B0 B1]`.
struct AbUnitScratch {
    storage: Vec<u8>,
    offset: usize,
    unit_bytes: usize,
    paired: bool,
    /// Per slot: a complete fill of this slot already wrote the per-block
    /// constant chunks, so the producer may skip them (`primed`). Each of
    /// the two paired slots is primed by its own first fill.
    primed: [bool; 2],
}

impl AbUnitScratch {
    fn new(unit_bytes: usize) -> Self {
        Self::with_pairing(unit_bytes, ab_pair_scratch_enabled())
    }

    fn with_pairing(unit_bytes: usize, paired: bool) -> Self {
        let slots = if paired { 2 } else { 1 };
        let len = 2 * slots * unit_bytes + 64;
        let storage = AB_UNIT_SCRATCH_CACHE
            .with(|cell| cell.take())
            .filter(|v| v.len() == len && ab_unit_scratch_reuse_enabled())
            .unwrap_or_else(|| vec![0u8; len]);
        let offset = storage.as_ptr().align_offset(64);
        assert!(offset < 64);
        Self {
            storage,
            offset,
            unit_bytes,
            paired,
            primed: [false; 2],
        }
    }

    /// Run `produce(a_scratch, b_scratch, primed)` for unit `unit` and return
    /// the two filled halves. `primed` is true iff this exact slot was filled
    /// before (by this worker, this drain).
    #[inline(always)]
    fn fill(&mut self, unit: usize, produce: impl FnOnce(*mut u8, *mut u8, bool)) -> (&[u8], &[u8]) {
        let unit_bytes = self.unit_bytes;
        if self.paired {
            let slot = unit & 1;
            let primed = self.primed[slot];
            let all = &mut self.storage[self.offset..self.offset + 4 * unit_bytes];
            let (a2, b2) = all.split_at_mut(2 * unit_bytes);
            let s = slot * unit_bytes;
            let (a, b) = (&mut a2[s..s + unit_bytes], &mut b2[s..s + unit_bytes]);
            produce(a.as_mut_ptr(), b.as_mut_ptr(), primed);
            self.primed[slot] = true;
            return (a, b);
        }
        let primed = self.primed[0];
        let both = &mut self.storage[self.offset..self.offset + 2 * unit_bytes];
        let (a, b) = both.split_at_mut(unit_bytes);
        produce(a.as_mut_ptr(), b.as_mut_ptr(), primed);
        self.primed[0] = true;
        (a, b)
    }
}

impl Drop for AbUnitScratch {
    fn drop(&mut self) {
        let storage = core::mem::take(&mut self.storage);
        if !storage.is_empty() && ab_unit_scratch_reuse_enabled() {
            let _ = AB_UNIT_SCRATCH_CACHE.try_with(|cell| cell.set(Some(storage)));
        }
    }
}

std::thread_local! {
    static AB_UNIT_SCRATCH_CACHE: std::cell::Cell<Option<Vec<u8>>> =
        const { std::cell::Cell::new(None) };
}

pub const ENV_NO_AB_UNIT_SCRATCH_REUSE: &str = "FLOCK_NO_AB_UNIT_SCRATCH_REUSE";

fn ab_unit_scratch_reuse_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os(ENV_NO_AB_UNIT_SCRATCH_REUSE).as_deref() != Some(std::ffi::OsStr::new("1"))
    })
}

/// Kill switch for the per-worker window-rows plan: any value of
/// `FLOCK_NO_ZC_AB_WINDOW_PLAN` makes every chunk pick its static-B window
/// rows through the switch chain in `precompute_ab_one_chunk` again. Read
/// once per process. The same instance runs either way.
pub const ENV_NO_ZC_AB_WINDOW_PLAN: &str = "FLOCK_NO_ZC_AB_WINDOW_PLAN";

#[cfg(target_arch = "aarch64")]
fn ab_window_plan_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os(ENV_NO_ZC_AB_WINDOW_PLAN).is_none())
}

/// One instance of the static-B window rows; every instance takes these
/// arguments.
type AbWindowRows =
    fn(usize, &[u8], &[u8], &InvNttTableByteSingleGf8, usize, &'static [[u8; 64]; 248], &mut [u8], bool);

/// The window-rows instance the switch chain in [`precompute_ab_one_chunk`]
/// calls on this thread: [`ab_window_rows_plan_with_trim`] with the
/// process's `FLOCK_NO_TRANSFORM_TRIM` switch, so a worker's plan and the
/// chain pick the same instance. Out of line: the chain is a switch-only
/// arm of the drain bodies, which keep one call there.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn ab_window_rows_plan() -> AbWindowRows {
    ab_window_rows_plan_with_trim(ab_transform_trim_enabled())
}

/// `FLOCK_NO_TRANSFORM_TRIM=1` (exactly "1", as [`precompute_ab_hetero`]
/// reads it) turns the complemented static-B basis off; read once per
/// process for the per-chunk chain.
#[cfg(target_arch = "aarch64")]
fn ab_transform_trim_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("FLOCK_NO_TRANSFORM_TRIM").as_deref() != Some(std::ffi::OsStr::new("1"))
    })
}

/// The window-rows instance for this thread: the same checks in the same
/// order as the switch chain. Every input is a per-process switch except the
/// per-thread plain flag of `ab_kara_enabled`, which `ab_kara_note_worker`
/// sets before a worker's first job, so a worker resolves this right after
/// that call. The chain's `bstatic_horner_window_rows_hoisted::<V>` and
/// `bstatic_horner_window_rows::<V>` call `rows::<V, true>` and
/// `rows::<V, false>`. `trim` selects the complemented static-B basis
/// ([`kernels::aarch64::ABV_TRANSFORM_TRIM`]) of the two default instances;
/// without it they take the plain instance, which writes the same rows.
#[cfg(target_arch = "aarch64")]
fn ab_window_rows_plan_with_trim(trim: bool) -> AbWindowRows {
    use kernels::aarch64 as k;
    use kernels::aarch64::bstatic_horner_window_rows_impl as rows;
    // The default instances: the main-pool Karatsuba rows and the helper
    // rows, both with one bounds check per window and the complemented
    // static-B basis. Every kill switch, `FLOCK_NO_TRANSFORM_TRIM` included,
    // takes the plain instance (the same bytes): only these two forms of the
    // main-pool and helper rows exist.
    const MAIN: u32 = k::AB_Z_VARIANT
        | k::ABV_INLINE_WINDOW
        | k::ABV_KARA_XOR16
        | k::ABV_BSTATIC_Z
        | k::ABV_KARA_SLOT
        | k::ABV_HORNER2
        | k::ABV_TRANSFORM_TRIM;
    const HELPER: u32 = k::AB_HZ_VARIANT | k::ABV_HORNER2 | k::ABV_TRANSFORM_TRIM;
    if k::ab_kara_enabled() {
        if trim
            && k::ab_kara_unscaled_enabled()
            && k::ab_z_enabled()
            && k::ab_kara_xor16_enabled()
            && k::ab_bstatic_z_enabled()
            && k::ab_row_setup_hoist_enabled()
            && k::ab_kara_slot_enabled()
            && !k::ab_z_mt_enabled()
            && k::ab_horner2_enabled()
        {
            rows::<MAIN, true>
        } else {
            rows::<0, false>
        }
    } else if k::ab_hz_helper_enabled() && k::ab_horner2_enabled() {
        // Lean: only the hoisted helper instance exists; its kill switches
        // take the plain instance, which writes the same rows, as every other
        // AB kill switch does.
        if trim && k::ab_row_setup_hoist_enabled() && k::ab_hz_hoist_enabled() {
            rows::<HELPER, true>
        } else {
            rows::<0, false>
        }
    } else {
        rows::<0, false>
    }
}

/// A worker's `window_plan` for [`precompute_ab_one_chunk`], resolved on the
/// worker thread after `ab_kara_note_worker`; `None` (the per-chunk chain)
/// with [`ENV_NO_ZC_AB_WINDOW_PLAN`] set. `trim` as in
/// [`ab_window_rows_plan_with_trim`], resolved once per drain.
fn ab_window_rows_worker_plan_with_trim(trim: bool) -> Option<AbWindowRows> {
    #[cfg(target_arch = "aarch64")]
    if ab_window_plan_enabled() {
        return Some(ab_window_rows_plan_with_trim(trim));
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = trim;
    None
}

/// Kill switch for the per-worker mixed-row plan: exactly
/// `FLOCK_NO_ZC_AB_MIXED_PLAN=1` makes the two mixed const-one rows of a
/// chunk resolve their route per row again
/// (`kernels::aarch64::ab_mixed_row_direct`, the record's call). Read once
/// per process. The same kernel runs on the same row either way.
pub const ENV_NO_ZC_AB_MIXED_PLAN: &str = "FLOCK_NO_ZC_AB_MIXED_PLAN";

#[cfg(target_arch = "aarch64")]
fn ab_mixed_plan_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os(ENV_NO_ZC_AB_MIXED_PLAN).as_deref() != Some(std::ffi::OsStr::new("1"))
    })
}

/// A worker's `mixed_plan` for [`precompute_ab_one_chunk`]: resolved on the
/// worker thread after `ab_kara_note_worker` (see
/// `kernels::aarch64::ab_mixed_row_plan`); 0 (the per-row route) with
/// [`ENV_NO_ZC_AB_MIXED_PLAN`] set to 1 and off aarch64.
fn ab_mixed_row_worker_plan() -> u8 {
    #[cfg(target_arch = "aarch64")]
    if ab_mixed_plan_enabled() {
        return kernels::aarch64::ab_mixed_row_plan();
    }
    0
}

/// Kill switch for the unit window-rows call: any value of
/// `FLOCK_NO_ZC_AB_WINDOW_UNIT_CALL` makes every chunk of a producer unit
/// call its static-B window rows itself again. Read once per process. The
/// same rows are written either way.
pub const ENV_NO_ZC_AB_WINDOW_UNIT_CALL: &str = "FLOCK_NO_ZC_AB_WINDOW_UNIT_CALL";

#[cfg(target_arch = "aarch64")]
fn ab_window_unit_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os(ENV_NO_ZC_AB_WINDOW_UNIT_CALL).is_none())
}

/// The unit form of a window-rows instance (see
/// `bstatic_horner_window_unit_impl`).
type AbWindowUnit = fn(
    usize,
    usize,
    &[u8],
    &[u8],
    &InvNttTableByteSingleGf8,
    usize,
    [&'static [[u8; 64]; 248]; 2],
    &mut [u8],
    bool,
);

/// A unit form with the static partials of windows 0 and 1.
type AbWindowUnitRun = (AbWindowUnit, [&'static [[u8; 64]; 248]; 2]);

/// The unit form of the window-rows instance `rows`, which runs the same
/// rows with the same arguments for each chunk. The default instances of
/// the main-pool workers and of the helper threads (the complemented
/// static-B basis) have one; `None` keeps one call per chunk.
#[cfg(target_arch = "aarch64")]
fn ab_window_unit_plan(rows: AbWindowRows, certified: bool) -> Option<AbWindowUnit> {
    use kernels::aarch64::{
        self as k, bstatic_horner_window_rows_impl as per_chunk, bstatic_horner_window_unit_impl as unit,
    };
    const MAIN: u32 = k::AB_Z_VARIANT
        | k::ABV_INLINE_WINDOW
        | k::ABV_KARA_XOR16
        | k::ABV_BSTATIC_Z
        | k::ABV_KARA_SLOT
        | k::ABV_HORNER2;
    const HELPER: u32 = k::AB_HZ_VARIANT | k::ABV_HORNER2;
    let cert = certified && k::ab_certified_enabled();
    if core::ptr::fn_addr_eq(rows, per_chunk::<{ MAIN | k::ABV_TRANSFORM_TRIM }, true> as AbWindowRows) {
        if cert {
            Some(unit::<{ MAIN | k::ABV_TRANSFORM_TRIM | k::ABV_BSTATIC_CERTIFIED }, true>)
        } else {
            Some(unit::<{ MAIN | k::ABV_TRANSFORM_TRIM }, true>)
        }
    } else if core::ptr::fn_addr_eq(rows, per_chunk::<{ HELPER | k::ABV_TRANSFORM_TRIM }, true> as AbWindowRows) {
        if cert {
            Some(unit::<{ HELPER | k::ABV_TRANSFORM_TRIM | k::ABV_BSTATIC_CERTIFIED }, true>)
        } else {
            Some(unit::<{ HELPER | k::ABV_TRANSFORM_TRIM }, true>)
        }
    } else {
        None
    }
}

/// A worker's unit form of its `window_plan`; `None` with
/// [`ENV_NO_ZC_AB_WINDOW_UNIT_CALL`] set or without a plan.
#[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))]
fn ab_window_unit_worker_plan(window_plan: Option<AbWindowRows>, certified: bool) -> Option<AbWindowUnit> {
    #[cfg(target_arch = "aarch64")]
    if ab_window_unit_enabled() {
        return window_plan.and_then(|rows| ab_window_unit_plan(rows, certified));
    }
    None
}

/// The static partials of windows 0 and 1 when every chunk of a drain with
/// these arguments has a static-B window run: `static_run` of
/// [`precompute_ab_one_chunk_with`], the same expression for each window of
/// a block (at most two). `None` otherwise.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))]
fn ab_window_unit_runs<const FAST_POLICY: u8, const FORCE_DIRECT: bool>(
    inv_table: &InvNttTableByteSingleGf8,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    blake3_static_layout: bool,
    static_b_context: Option<kernels::StaticBContext>,
    nt: bool,
    representation: Round1AbRepresentation,
) -> Option<[&'static [[u8; 64]; 248]; 2]> {
    #[cfg(target_arch = "aarch64")]
    {
        let direct = if FORCE_DIRECT {
            true
        } else {
            nt && ab_pre_nt_direct_enabled()
        };
        if !blake3_static_layout || (nt && !direct) || within_outer_mask > 1 {
            return None;
        }
        let run = |within_hash_outer: usize| {
            let n_b_med = *b_med_counts.get(within_hash_outer)? as usize;
            let first_b_med = representation.first_materialized_b_med(within_hash_outer);
            let ab_end = representation.materialized_b_med_end(within_hash_outer, n_b_med);
            kernels::aarch64::bstatic_horner_window_run::<FAST_POLICY>(
                static_b_context,
                inv_table,
                within_hash_outer,
                n_b_med,
            )
            .filter(|&(lo, hi, _)| first_b_med <= lo && hi <= ab_end)
            .map(|(_, _, partials)| partials)
        };
        let first = run(0)?;
        Some([first, if within_outer_mask == 1 { run(1)? } else { first }])
    }
    #[cfg(not(target_arch = "aarch64"))]
    None
}

/// The chunks `x_outer..x_outer + unit_chunks` of one producer unit, read at
/// `chunk_byte_base + local * OUTER_BYTES` and written to
/// `out_unit + local * OUTER_BYTES`. With `window_unit` (from
/// [`ab_window_unit_worker_plan`] and [`ab_window_unit_runs`] for the same
/// drain) one call of the unit form writes the static-B window rows of every
/// chunk, then each chunk writes its other rows; the rows are disjoint and
/// nothing reads the output. `None`: each chunk runs whole, as before.
///
/// # Safety
/// `out_unit` must be valid for `unit_chunks * OUTER_BYTES` bytes of writes
/// that nothing else accesses during the call.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn precompute_ab_unit<const FAST_POLICY: u8, const FORCE_DIRECT: bool>(
    a_unit: &[u8],
    b_unit: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    blake3_static_layout: bool,
    static_b_context: Option<kernels::StaticBContext>,
    nt: bool,
    compact: bool,
    representation: Round1AbRepresentation,
    x_outer: usize,
    unit_chunks: usize,
    chunk_byte_base: usize,
    out_unit: *mut u8,
    a_col: &mut [F8; ELL],
    b_col: &mut [F8; ELL],
    window_plan: Option<AbWindowRows>,
    window_unit: Option<AbWindowUnitRun>,
    mixed_plan: u8,
    static_b_certified: bool,
) {
    const OUTER_BYTES: usize = (1 << N_MEDIUM) * 64;
    let direct = if FORCE_DIRECT {
        true
    } else {
        nt && ab_pre_nt_direct_enabled()
    };
    let window_run_done = if let Some((rows, partials)) = window_unit {
        // SAFETY: the caller's contract.
        let out = unsafe { core::slice::from_raw_parts_mut(out_unit, unit_chunks * OUTER_BYTES) };
        rows(x_outer, within_outer_mask, a_unit, b_unit, inv_table, chunk_byte_base, partials, out, direct);
        true
    } else {
        false
    };
    #[cfg(target_arch = "aarch64")]
    if window_run_done
        && compact
        && representation.omits_mixed_ones()
        && within_outer_mask == 1
        && direct
        && blake3_static_layout
        && static_b_context.is_some()
        && x_outer.is_multiple_of(2)
        && unit_chunks > 0
        && unit_chunks.is_multiple_of(2)
        && b_med_counts == [16, 15]
    {
        // SAFETY: the caller's contract; `window_unit` already wrote rows
        // `3..16` (even chunks) and `0..13` (odd chunks), leaving only
        // residual mixed rows `b_med = 2` (even) and `b_med = 13` (odd).
        let out = unsafe { core::slice::from_raw_parts_mut(out_unit, unit_chunks * OUTER_BYTES) };
        kernels::aarch64::ab_mixed_rows_residual_unit(
            a_unit,
            b_unit,
            inv_table,
            chunk_byte_base,
            unit_chunks,
            out,
            true,
            static_b_certified,
        );
        return;
    }
    for local in 0..unit_chunks {
        // SAFETY: chunk `local` lies inside the unit (the caller's contract).
        let out_outer =
            unsafe { core::slice::from_raw_parts_mut(out_unit.add(local * OUTER_BYTES), OUTER_BYTES) };
        precompute_ab_one_chunk_with::<FAST_POLICY, FORCE_DIRECT>(
            a_unit,
            b_unit,
            inv_table,
            within_outer_mask,
            b_med_counts,
            blake3_static_layout,
            static_b_context,
            nt,
            compact,
            representation,
            x_outer + local,
            chunk_byte_base + local * OUTER_BYTES,
            out_outer,
            a_col,
            b_col,
            window_plan,
            window_run_done,
            mixed_plan,
        );
    }
}

/// One `x_outer`'s worth of the challenge-independent AB transform — the
/// exact loop body both precompute drains share, factored out so the QS5
/// hetero queue and the incumbent `par_chunks_mut` cannot diverge.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn precompute_ab_one_chunk<const FAST_POLICY: u8, const FORCE_DIRECT: bool>(
    a_packed: &[u8],
    b_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    blake3_static_layout: bool,
    static_b_context: Option<kernels::StaticBContext>,
    nt: bool,
    compact: bool,
    representation: Round1AbRepresentation,
    x_outer: usize,
    chunk_byte_base: usize,
    out_outer: &mut [u8],
    a_col: &mut [F8; ELL],
    b_col: &mut [F8; ELL],
    // The worker's window-rows instance (see `ab_window_rows_worker_plan`);
    // `None` picks it per chunk through the switch chain below.
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))] window_plan: Option<AbWindowRows>,
    // The worker's mixed-row plan (see `ab_mixed_row_worker_plan`); 0 picks
    // the mixed rows' route per row.
    mixed_plan: u8,
) {
    precompute_ab_one_chunk_with::<FAST_POLICY, FORCE_DIRECT>(
        a_packed,
        b_packed,
        inv_table,
        within_outer_mask,
        b_med_counts,
        blake3_static_layout,
        static_b_context,
        nt,
        compact,
        representation,
        x_outer,
        chunk_byte_base,
        out_outer,
        a_col,
        b_col,
        window_plan,
        false,
        mixed_plan,
    );
}

/// [`precompute_ab_one_chunk`]; with `window_run_done` the unit's
/// window-rows call (see [`precompute_ab_unit`]) already wrote this chunk's
/// static-B window run, and the chunk writes its other rows only.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn precompute_ab_one_chunk_with<const FAST_POLICY: u8, const FORCE_DIRECT: bool>(
    a_packed: &[u8],
    b_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    blake3_static_layout: bool,
    static_b_context: Option<kernels::StaticBContext>,
    nt: bool,
    compact: bool,
    representation: Round1AbRepresentation,
    x_outer: usize,
    chunk_byte_base: usize,
    out_outer: &mut [u8],
    a_col: &mut [F8; ELL],
    b_col: &mut [F8; ELL],
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))] window_plan: Option<AbWindowRows>,
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))] window_run_done: bool,
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))] mixed_plan: u8,
) {
    // `chunk_byte_base` is where this chunk's 1 KiB of rows starts inside
    // `a_packed` / `b_packed`: `x_outer * OUTER_BYTES` for the complete
    // buffers, a unit-local offset for a producer scratch.
    let within_hash_outer = x_outer & within_outer_mask;
    let n_b_med = b_med_counts[within_hash_outer] as usize;
    let first_b_med = representation.first_materialized_b_med(within_hash_outer);
    // C1b changes only AB's materialized range. Keep n_b_med unchanged for
    // static-B dispatch (especially mixed row 13), C and tail initialization.
    let ab_end = representation.materialized_b_med_end(within_hash_outer, n_b_med);
    debug_assert!(first_b_med <= n_b_med);

    // NT arm: the kernel drains each 64-byte block to the big buffer with
    // `stnp` (write-once lines, consumer runs after the commit root). By
    // default the kernel stores non-temporally straight from its accumulator
    // registers; `FLOCK_NO_ZC_AB_PRE_NT_DIRECT=1` restores the incumbent
    // stack bounce (kernel `vst1q` into `tmp`, then an `ldp`/`stnp` copy —
    // six extra memory ops and a store-to-load forward per row). Control arm
    // (`FLOCK_NO_ZC_AB_PRE_NT=1`) is the incumbent cached kernel write.
    // All three flavors are byte-identical.
    let direct = if FORCE_DIRECT {
        true
    } else {
        nt && ab_pre_nt_direct_enabled()
    };
    let mut tmp = [0u8; 64];
    // Static-B window rows (every row the dispatcher would hand to the Horner
    // static-B kernel) run as one unrolled sequence of direct per-arm calls,
    // skipping the per-row sniff chain and jump table. Same kernels, same
    // bytes; any layout the run does not cover keeps the per-row loop.
    #[cfg(target_arch = "aarch64")]
    let static_run = if blake3_static_layout && !(nt && !direct) {
        kernels::aarch64::bstatic_horner_window_run::<FAST_POLICY>(
            static_b_context,
            inv_table,
            within_hash_outer,
            n_b_med,
        )
        .filter(|&(lo, hi, _)| first_b_med <= lo && hi <= ab_end)
    } else {
        None
    };
    #[cfg(target_arch = "aarch64")]
    let (run_lo, run_hi) = static_run.map_or((ab_end, ab_end), |(lo, hi, _)| (lo, hi));
    #[cfg(not(target_arch = "aarch64"))]
    let (run_lo, run_hi) = (ab_end, ab_end);
    // With `window_run_done` the unit's window-rows call already wrote rows
    // `[run_lo, run_hi)` of this chunk.
    #[cfg(target_arch = "aarch64")]
    if let Some((_, _, partials)) = static_run.filter(|_| !window_run_done) {
        // Same rows, same bytes: the Karatsuba table apply (18 loads per
        // word) or, with `FLOCK_NO_ZC_AB_KARA=1`, the plain apply (32). The
        // first arm runs the twelve-XOR Karatsuba recombination, the low-byte
        // z form of static B words and one bounds check per window; any of
        // `FLOCK_NO_ZC_AB_KARA_XOR16`, `FLOCK_NO_ZC_AB_BSTATIC_Z` or
        // `FLOCK_NO_ZC_AB_ROW_SETUP_HOIST` (any value) takes the arms below.
        if let Some(rows) = window_plan {
            // The instance `ab_window_rows_plan` picks on this thread, picked
            // once per worker (`FLOCK_NO_ZC_AB_WINDOW_PLAN` picks it per chunk).
            rows(
                within_hash_outer,
                a_packed,
                b_packed,
                inv_table,
                chunk_byte_base,
                partials,
                out_outer,
                direct,
            );
        } else {
            // The instance `ab_window_rows_plan` picks on this thread.
            (ab_window_rows_plan())(
                within_hash_outer,
                a_packed,
                b_packed,
                inv_table,
                chunk_byte_base,
                partials,
                out_outer,
                direct,
            );
        }
    }
    for b_med in (first_b_med..run_lo).chain(run_hi..ab_end) {
        let dst: &mut [u8; 64] = if nt && !direct {
            &mut tmp
        } else {
            (&mut out_outer[b_med * 64..(b_med + 1) * 64])
                .try_into()
                .expect("one transformed b_med block")
        };
        let const_one_mask = if blake3_static_layout && within_hash_outer == 0 && b_med == 2 {
            0x03
        } else if blake3_static_layout && within_hash_outer == 1 && b_med + 2 == n_b_med {
            0xf0
        } else {
            0
        };
        // A certified mixed omission leaves just the residual products.
        // Otherwise keep the worker's planned kernel, per-row route and
        // generic fallback.
        #[cfg(target_arch = "aarch64")]
        let done = const_one_mask != 0
            && match (representation.omits_mixed_ones(), mixed_plan) {
                (true, _) => {
                    kernels::aarch64::ab_mixed_row_residual(
                        a_packed,
                        b_packed,
                        inv_table,
                        chunk_byte_base,
                        b_med,
                        const_one_mask == 0x03,
                        dst,
                        direct,
                    );
                    true
                }
                (false, kernels::aarch64::AB_MIXED_PLAN_VL) => kernels::aarch64::ab_mixed_row_planned::<true>(
                    a_packed,
                    b_packed,
                    inv_table,
                    chunk_byte_base,
                    b_med,
                    const_one_mask == 0x03,
                    dst,
                    direct,
                ),
                (false, kernels::aarch64::AB_MIXED_PLAN_V0) => kernels::aarch64::ab_mixed_row_planned::<false>(
                    a_packed,
                    b_packed,
                    inv_table,
                    chunk_byte_base,
                    b_med,
                    const_one_mask == 0x03,
                    dst,
                    direct,
                ),
                _ => kernels::aarch64::ab_mixed_row_direct(
                    a_packed,
                    b_packed,
                    inv_table,
                    chunk_byte_base,
                    b_med,
                    const_one_mask == 0x03,
                    dst,
                    direct,
                ),
            };
        #[cfg(not(target_arch = "aarch64"))]
        let done = false;
        if !done {
            shift_reduce_inner_ab::<FAST_POLICY>(
                a_packed,
                b_packed,
                inv_table,
                chunk_byte_base,
                b_med,
                dst,
                a_col,
                b_col,
                !blake3_static_layout || (within_hash_outer == 0 && b_med < 2),
                !blake3_static_layout || (within_hash_outer == 1 && b_med + 1 == n_b_med),
                const_one_mask,
                if blake3_static_layout {
                    within_hash_outer
                } else {
                    usize::MAX
                },
                static_b_context,
                direct,
            );
        }
        if nt && !direct {
            // SAFETY: `b_med < n_b_med ≤ OUTER_BYTES / 64`, so the
            // 64 destination bytes are in-bounds of `out_outer`.
            unsafe { store_nt_64(tmp.as_ptr(), out_outer.as_mut_ptr().add(b_med * 64)) };
        }
    }
    // QS3 compacted store. The tail rows `[n_b_med, 16)` of this
    // chunk are dead: every `ab_inner` consumer iterates exactly
    // `0..n_b_med` — the AB completion (`accumulate_convert_ab`),
    // the fused/split `accumulate_convert_with_s_hat_v` AB half,
    // and the Fold4 AB arm all bound their per-`b_med` reads by the
    // same `n_b_med`; C reads the packed witness, not `ab_inner`;
    // and round two overwrites the whole donated buffer
    // (`into_scratch_bytes` → compact `deltas`) before reading it.
    // So zeroing the tail is pure write traffic. At the ranked
    // BLAKE3 shape (k_log=14, useful=15_409) window 1 has
    // `n_b_med = 15`, i.e. one dead 64-byte row per window-1 chunk:
    // 2^18 chunks × 64 B = 16 MiB, ~3% of the 512 MiB precompute
    // write surface. The AB precompute runs concurrently with the
    // streamed GPU commit, which saturates the same memory system,
    // so dropping these stores pays as CONTENTION RELIEF on the
    // commit arm rather than on the precompute's own wall. The kill
    // switch restores the incumbent zero-fill for a same-binary A/B;
    // both leave the live region byte-identical, so the proof is
    // unchanged.
    if !compact {
        if nt {
            let tail = &mut out_outer[n_b_med * 64..];
            debug_assert_eq!(tail.len() % 64, 0);
            let zero = [0u8; 64];
            for i in 0..tail.len() / 64 {
                // SAFETY: chunk `i` is 64 in-bounds bytes of `tail`.
                unsafe { store_nt_64(zero.as_ptr(), tail.as_mut_ptr().add(i * 64)) };
            }
        } else {
            out_outer[n_b_med * 64..].fill(0);
        }
    }
}

// ---------------------------------------------------------------------------
// Shift_reduce inner kernel (AB only — extract_c handles C separately).
//
// For one medium-position b_med and the 8 small-positions K ∈ 0..8:
//   1. Look up NTT-extended A,B at chunk `chunk_byte_base + (b_med*8 + K)*8`.
//   2. y_K[lane] = ntt_a[lane] · ntt_b[lane]  (in F_8).
//   3. acc[lane] ^= (y_K[lane] as u16) << K   (no reduction yet).
// At the end, reduce each acc[lane] back to a u8 in F_8.
//
// Output `out[lane]` is the F_8 representative of Σ_K x^K · y_K[lane] mod p.
// ---------------------------------------------------------------------------

fn shift_reduce_inner_ab<const FAST_POLICY: u8>(
    a_packed: &[u8],
    b_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    chunk_byte_base: usize,
    b_med: usize,
    out: &mut [u8; 64],
    a_col: &mut [F8],
    b_col: &mut [F8],
    check_all_ones: bool,
    check_single_k0: bool,
    const_one_mask: u8,
    bstatic_w: usize,
    static_b_context: Option<kernels::StaticBContext>,
    nt_store: bool,
) {
    kernels::shift_reduce_inner_ab::<FAST_POLICY>(
        a_packed,
        b_packed,
        inv_table,
        chunk_byte_base,
        b_med,
        out,
        a_col,
        b_col,
        check_all_ones,
        check_single_k0,
        const_one_mask,
        bstatic_w,
        static_b_context,
        nt_store,
    );
}

// ---------------------------------------------------------------------------
// Main optimized round-1 prover message.
// ---------------------------------------------------------------------------

/// Compute the round-1 prover message via the full shift_reduce + extract_c
/// optimization, in scalar Rust.
///
/// Output relative to [`super::round1_naive`]:
///   `C_s · (res_AB[i] + res_C_lifted[i]) = naive_p_ab[i] + naive_p_c[i]`
///
/// Preconditions:
/// - `k_skip == K_SKIP` (= 6)
/// - `m >= k_skip + N_INNER` (= 13)
/// - `r.len() == m`. `r[k_skip..k_skip+7]` must hold the protocol-fixed small
///   + medium constants (see [`small_challenges_ghash`] /
///   [`medium_challenges_ghash`]) for the naive cross-check to line up. Only
///   `r[k_skip+7..m]` is used internally.
/// - `inv_table.k == k_skip`.
pub fn round1_shift_reduce_extract_c(
    a: &[bool],
    b: &[bool],
    c: &[bool],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
) -> (Vec<F128>, Vec<F128>) {
    assert_eq!(a.len(), 1usize << m);
    assert_eq!(b.len(), 1usize << m);
    assert_eq!(c.len(), 1usize << m);
    let a_packed = pack_bits(a);
    let b_packed = pack_bits(b);
    let c_packed = pack_bits(c);
    round1_shift_reduce_extract_c_packed(&a_packed, &b_packed, &c_packed, m, k_skip, r, inv_table)
}

// Per-worker scratch + local accumulator. ~6 KB total, stack-allocated.
struct WorkerState {
    partial_ab: [F128; ELL],
    partial_c: [F128; ELL],
    chunk_ab_bytes: [[u8; 64]; 1 << N_MEDIUM],
    chunk_c_bytes: [[u8; 64]; 1 << N_MEDIUM],
    a_col: [F8; ELL],
    b_col: [F8; ELL],
    local_res_ab: [F128; ELL],
    local_res_c_s: [F128; ELL],
}

impl WorkerState {
    fn new() -> Self {
        Self {
            partial_ab: [F128::ZERO; ELL],
            partial_c: [F128::ZERO; ELL],
            chunk_ab_bytes: [[0u8; 64]; 1 << N_MEDIUM],
            chunk_c_bytes: [[0u8; 64]; 1 << N_MEDIUM],
            a_col: [F8::ZERO; ELL],
            b_col: [F8::ZERO; ELL],
            local_res_ab: [F128::ZERO; ELL],
            local_res_c_s: [F128::ZERO; ELL],
        }
    }
}

/// Process one outer x_hi value: middle-loop over x_outer_lo (reset `partial_ab/c`,
/// run shift_reduce_inner + bit_transpose + convert+apply), then outer fold by
/// `eq_hi_val` into `state.local_res_ab/c_s`.
///
/// Called per-x_hi by both the parallel public function and the serial test oracle.
///
/// `within_outer_mask` and `b_med_counts` together encode the per-block padding
/// pattern (see [`PaddingSpec`]). For each x_outer, `within_hash_outer =
/// x_outer & within_outer_mask` is the position of its 8192-bit window within
/// a block, and `b_med_counts[within_hash_outer]` tells the kernel how many
/// of the 16 b_med 512-bit sub-windows are worth processing — the rest fall
/// entirely in zero padding and are skipped. Pass `within_outer_mask = 0` and
/// `b_med_counts = &[1 << N_MEDIUM]` to disable skipping.
#[inline]
#[allow(clippy::too_many_arguments)]
fn process_one_x_hi(
    x_hi: usize,
    big_lo_size: usize,
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    eq_lo_scaled: &[F128],
    eq_hi_val: F128,
    convert: &[F128],
    state: &mut WorkerState,
) {
    state.partial_ab.iter_mut().for_each(|p| *p = F128::ZERO);
    state.partial_c.iter_mut().for_each(|p| *p = F128::ZERO);

    let n_lo = n_lo_and_inner - N_INNER;

    for x_outer_lo in 0..big_lo_size {
        let x_outer = x_outer_lo | (x_hi << n_lo);
        let within_hash_outer = x_outer & within_outer_mask;
        let n_b_med = b_med_counts[within_hash_outer] as usize;
        if n_b_med == 0 {
            continue;
        }

        let chunk_byte_base = ((x_outer_lo << N_INNER) | (x_hi << n_lo_and_inner)) * N_CHUNKS;

        let eq_lo_val = eq_lo_scaled[x_outer_lo];

        // Two paths: when n_b_med == 16 (the full case — true for every
        // x_outer_lo on the dense path, and for most of them on the padded
        // path too), use compile-time loop bounds so the SIMD XOR chain
        // unrolls. The slow path handles the rare boundary window where
        // n_b_med < 16.
        if n_b_med == (1 << N_MEDIUM) {
            for b_med in 0..(1 << N_MEDIUM) {
                shift_reduce_inner_ab::<{ kernels::AB_FAST_POLICY_PROCESS }>(
                    a_packed,
                    b_packed,
                    inv_table,
                    chunk_byte_base,
                    b_med,
                    &mut state.chunk_ab_bytes[b_med],
                    &mut state.a_col,
                    &mut state.b_col,
                    true,
                    true,
                    0,
                    usize::MAX,
                    None,
                    false,
                );
                let byte_base_b = chunk_byte_base + b_med * N_CHUNKS * 8;
                let c_in: &[u8; 64] = (&c_packed[byte_base_b..byte_base_b + 64])
                    .try_into()
                    .expect("64 c-bytes per medium position");
                bit_transpose_64bytes(c_in, &mut state.chunk_c_bytes[b_med]);
            }

            kernels::accumulate_convert(
                &state.chunk_ab_bytes,
                &state.chunk_c_bytes,
                1 << N_MEDIUM,
                convert,
                eq_lo_val,
                &mut state.partial_ab,
                &mut state.partial_c,
            );
        } else {
            // Partial path: n_b_med ∈ (0, 1 << N_MEDIUM). At most one
            // within_hash_outer value per [`PaddingSpec`] lands here (the
            // window straddling the useful/padding boundary), so the tighter
            // loop wins despite losing the SIMD chain unroll.
            for b_med in 0..n_b_med {
                shift_reduce_inner_ab::<{ kernels::AB_FAST_POLICY_PROCESS }>(
                    a_packed,
                    b_packed,
                    inv_table,
                    chunk_byte_base,
                    b_med,
                    &mut state.chunk_ab_bytes[b_med],
                    &mut state.a_col,
                    &mut state.b_col,
                    true,
                    true,
                    0,
                    usize::MAX,
                    None,
                    false,
                );
                let byte_base_b = chunk_byte_base + b_med * N_CHUNKS * 8;
                let c_in: &[u8; 64] = (&c_packed[byte_base_b..byte_base_b + 64])
                    .try_into()
                    .expect("64 c-bytes per medium position");
                bit_transpose_64bytes(c_in, &mut state.chunk_c_bytes[b_med]);
            }

            kernels::accumulate_convert(
                &state.chunk_ab_bytes,
                &state.chunk_c_bytes,
                n_b_med,
                convert,
                eq_lo_val,
                &mut state.partial_ab,
                &mut state.partial_c,
            );
        }
    }

    // Outer fold by eq_hi.
    for lane in 0..ELL {
        state.local_res_ab[lane] += eq_hi_val * state.partial_ab[lane];
        state.local_res_c_s[lane] += eq_hi_val * state.partial_c[lane];
    }
}

// ---------------------------------------------------------------------------
// Fusion: eight-bank C accumulator that produces s_hat_v_c AND the four-bank
// (quad) sufficient statistic alongside round 1.
//
// The only structural change from `process_one_x_hi` is in the C-side inner
// loop: instead of one `cf_c` accumulator collapsing all 3 small bits, all
// three are kept as routing dims — `K = b_3[0] + 2 b_3[1] + 4 b_3[2]`, i.e.
// eight single-bit banks instead of the previous even/odd (`0x55`/`0xAA`)
// split on `b_3[0]` alone. `b_3[0]` is ring-switch's packed-prefix bit `b_7`;
// `b_3[1]`, `b_3[2]` are the two PCS suffix coordinates the C claim retains.
//
// The banks are accumulated **α-free** (see `kernels::accumulate_c_banks`):
// bank `K`'s raw value over the 16 `b_med` is just the u16 mask of bit `K`,
// so the C side spends no convert-table gather at all. Re-applying `α^K` and
// summing over the parity classes of `K` reconstructs the previous two banks
// exactly — the same F_2-linearity of φ_8 the `0x55`/`0xAA` split relied on,
// one level finer — so the wire `res_c_s` and `s_hat_v_c` are unchanged.
// ---------------------------------------------------------------------------

/// Number of α-free single-bit-`K` C banks: `K = b_3[0] + 2 b_3[1] + 4 b_3[2]`.
const N_C_BANKS: usize = 8;

/// Per-worker scratch + local accumulator for the eight-bank C variant.
/// Identical to [`WorkerState`] except `partial_c` and `local_res_c_s` are
/// split per `K`.
struct WorkerStateWithSHatV {
    partial_ab: [F128; ELL],
    partial_c: [[F128; ELL]; N_C_BANKS],
    chunk_ab_bytes: [[u8; 64]; 1 << N_MEDIUM],
    a_col: [F8; ELL],
    b_col: [F8; ELL],
    local_res_ab: [F128; ELL],
    local_res_c_s: [[F128; ELL]; N_C_BANKS],
}

/// Allocate the widened Fold4 banks directly on the heap. Constructing the
/// complete 32 KiB array as a `Box::new` argument can first materialize it on
/// an epool helper's smaller stack; the boxed-slice conversion allocates and
/// initializes in heap storage before the zero-copy fixed-length conversion.
fn zero_c_fold4_banks() -> Box<[[F128; ELL]; N_C_FOLD4_BANKS]> {
    let banks = vec![[F128::ZERO; ELL]; N_C_FOLD4_BANKS].into_boxed_slice();
    match banks.try_into() {
        Ok(banks) => banks,
        Err(_) => unreachable!("fixed direct-fold4 bank count"),
    }
}

/// Allocate one retained-medium group directly on the heap.  Each C worker
/// owns only 8 KiB of accumulator state, leaving room in a performance core's
/// L1 data cache for masks, table lines, and the current witness rows.
fn zero_c_fold4_q_banks() -> Box<[[F128; ELL]; N_C_BANKS]> {
    let banks = vec![[F128::ZERO; ELL]; N_C_BANKS].into_boxed_slice();
    match banks.try_into() {
        Ok(banks) => banks,
        Err(_) => unreachable!("fixed direct-fold4 q-bank count"),
    }
}

#[inline]
fn precomputed_ab_rows(ab_inner: &[u8], byte_base: usize) -> &[[u8; 64]; 1 << N_MEDIUM] {
    let bytes = &ab_inner[byte_base..byte_base + (1 << N_MEDIUM) * 64];
    // SAFETY: both source and target have alignment one and the slice above
    // proves the complete 1024-byte extent. `[[u8; 64]; 16]` has no padding,
    // so this changes only the borrow's shape, not its byte representation.
    unsafe { &*bytes.as_ptr().cast::<[[u8; 64]; 1 << N_MEDIUM]>() }
}

impl WorkerStateWithSHatV {
    fn new() -> Self {
        Self {
            partial_ab: [F128::ZERO; ELL],
            partial_c: [[F128::ZERO; ELL]; N_C_BANKS],
            chunk_ab_bytes: [[0u8; 64]; 1 << N_MEDIUM],
            a_col: [F8::ZERO; ELL],
            b_col: [F8::ZERO; ELL],
            local_res_ab: [F128::ZERO; ELL],
            local_res_c_s: [[F128::ZERO; ELL]; N_C_BANKS],
        }
    }
}

/// Eight-bank C variant of [`process_one_x_hi`]. AB-side and witness traffic
/// unchanged; the only modification is the C-side inner loop now maintains
/// eight α-free single-bit-`K` banks instead of one convert-table sum.
#[inline]
#[allow(clippy::too_many_arguments)]
fn process_one_x_hi_with_s_hat_v(
    x_hi: usize,
    big_lo_size: usize,
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    inv_table: &InvNttTableByteSingleGf8,
    eq_lo_scaled: &[F128],
    eq_hi_val: F128,
    convert: &[F128],
    mask_tables: &[F128],
    state: &mut WorkerStateWithSHatV,
) {
    state.partial_ab.iter_mut().for_each(|p| *p = F128::ZERO);
    state
        .partial_c
        .iter_mut()
        .for_each(|bank| bank.iter_mut().for_each(|p| *p = F128::ZERO));

    let n_lo = n_lo_and_inner - N_INNER;

    for x_outer_lo in 0..big_lo_size {
        let x_outer = x_outer_lo | (x_hi << n_lo);
        let within_hash_outer = x_outer & within_outer_mask;
        let n_b_med = b_med_counts[within_hash_outer] as usize;
        if n_b_med == 0 {
            continue;
        }

        let chunk_byte_base = ((x_outer_lo << N_INNER) | (x_hi << n_lo_and_inner)) * N_CHUNKS;
        let eq_lo_val = eq_lo_scaled[x_outer_lo];
        let c_tables =
            &mask_tables[x_outer_lo * C_MASK_TABLE_STRIDE..(x_outer_lo + 1) * C_MASK_TABLE_STRIDE];
        // The C side reads the packed witness directly: the fused mask kernel
        // subsumes the per-`b_med` `bit_transpose_64bytes` this path used to run.
        let c_rows: &[u8; (1 << N_MEDIUM) * 64] = (&c_packed
            [chunk_byte_base..chunk_byte_base + (1 << N_MEDIUM) * 64])
            .try_into()
            .expect("sixteen 64-byte c rows per x_outer_lo");

        if n_b_med == (1 << N_MEDIUM) {
            for b_med in 0..(1 << N_MEDIUM) {
                shift_reduce_inner_ab::<{ kernels::AB_FAST_POLICY_PROCESS }>(
                    a_packed,
                    b_packed,
                    inv_table,
                    chunk_byte_base,
                    b_med,
                    &mut state.chunk_ab_bytes[b_med],
                    &mut state.a_col,
                    &mut state.b_col,
                    true,
                    true,
                    0,
                    usize::MAX,
                    None,
                    false,
                );
            }

            kernels::accumulate_convert_with_s_hat_v(
                &state.chunk_ab_bytes,
                c_rows,
                1 << N_MEDIUM,
                convert,
                eq_lo_val,
                c_tables,
                &mut state.partial_ab,
                &mut state.partial_c,
            );
        } else {
            for b_med in 0..n_b_med {
                shift_reduce_inner_ab::<{ kernels::AB_FAST_POLICY_PROCESS }>(
                    a_packed,
                    b_packed,
                    inv_table,
                    chunk_byte_base,
                    b_med,
                    &mut state.chunk_ab_bytes[b_med],
                    &mut state.a_col,
                    &mut state.b_col,
                    true,
                    true,
                    0,
                    usize::MAX,
                    None,
                    false,
                );
            }

            kernels::accumulate_convert_with_s_hat_v(
                &state.chunk_ab_bytes,
                c_rows,
                n_b_med,
                convert,
                eq_lo_val,
                c_tables,
                &mut state.partial_ab,
                &mut state.partial_c,
            );
        }
    }

    // Outer fold by eq_hi (per bank).
    for lane in 0..ELL {
        state.local_res_ab[lane] += eq_hi_val * state.partial_ab[lane];
    }
    for (res, partial) in state.local_res_c_s.iter_mut().zip(&state.partial_c) {
        for lane in 0..ELL {
            res[lane] += eq_hi_val * partial[lane];
        }
    }
}

/// Challenge-weighted half of [`process_one_x_hi_with_s_hat_v`] when the AB
/// shift-reduce blocks were produced earlier. C remains live and is handled
/// exactly as in the fused path so wire output and `s_hat_v_c` stay identical.
#[inline]
#[allow(clippy::too_many_arguments)]
fn process_one_x_hi_with_precomputed_ab(
    x_hi: usize,
    big_lo_size: usize,
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    ab_inner: &[u8],
    c_packed: &[u8],
    eq_lo_scaled: &[F128],
    eq_hi_val: F128,
    convert: &[F128],
    mask_tables: &[F128],
    split_ab_c: bool,
    direct_ab_rows: bool,
    c_drain4: bool,
    state: &mut WorkerStateWithSHatV,
) {
    state.partial_ab.iter_mut().for_each(|p| *p = F128::ZERO);
    state
        .partial_c
        .iter_mut()
        .for_each(|bank| bank.iter_mut().for_each(|p| *p = F128::ZERO));

    let n_lo = n_lo_and_inner - N_INNER;

    if split_ab_c {
        // AB's 64 KiB convert table is exactly the cache-residency boundary on
        // the efficiency cores.  The old per-window AB→C alternation touched
        // a disjoint 8 KiB C table between every two AB uses.  Complete the AB
        // population first, then drain C in a second linear pass; the witness
        // bytes read are unchanged and characteristic-two accumulation makes
        // the reordering bit-exact.
        for x_outer_lo in 0..big_lo_size {
            let x_outer = x_outer_lo | (x_hi << n_lo);
            let within_hash_outer = x_outer & within_outer_mask;
            let n_b_med = b_med_counts[within_hash_outer] as usize;
            if n_b_med == 0 {
                continue;
            }

            let chunk_byte_base = ((x_outer_lo << N_INNER) | (x_hi << n_lo_and_inner)) * N_CHUNKS;
            let chunk_ab_bytes = if direct_ab_rows {
                precomputed_ab_rows(ab_inner, chunk_byte_base)
            } else {
                for b_med in 0..n_b_med {
                    let byte_base_b = chunk_byte_base + b_med * N_CHUNKS * 8;
                    state.chunk_ab_bytes[b_med]
                        .copy_from_slice(&ab_inner[byte_base_b..byte_base_b + 64]);
                }
                &state.chunk_ab_bytes
            };
            kernels::accumulate_convert_ab(
                chunk_ab_bytes,
                0,
                n_b_med,
                convert,
                eq_lo_scaled[x_outer_lo],
                &mut state.partial_ab,
            );
        }

        for x_outer_lo in 0..big_lo_size {
            let x_outer = x_outer_lo | (x_hi << n_lo);
            let within_hash_outer = x_outer & within_outer_mask;
            let n_b_med = b_med_counts[within_hash_outer] as usize;
            if n_b_med == 0 {
                continue;
            }

            let chunk_byte_base = ((x_outer_lo << N_INNER) | (x_hi << n_lo_and_inner)) * N_CHUNKS;
            let c_rows: &[u8; (1 << N_MEDIUM) * 64] = (&c_packed
                [chunk_byte_base..chunk_byte_base + (1 << N_MEDIUM) * 64])
                .try_into()
                .expect("sixteen 64-byte c rows per x_outer_lo");
            let c_tables = &mask_tables
                [x_outer_lo * C_MASK_TABLE_STRIDE..(x_outer_lo + 1) * C_MASK_TABLE_STRIDE];
            kernels::accumulate_c_banks_with_policy(
                c_rows,
                n_b_med,
                c_tables,
                &mut state.partial_c,
                c_drain4,
            );
        }
    } else {
        for x_outer_lo in 0..big_lo_size {
            let x_outer = x_outer_lo | (x_hi << n_lo);
            let within_hash_outer = x_outer & within_outer_mask;
            let n_b_med = b_med_counts[within_hash_outer] as usize;
            if n_b_med == 0 {
                continue;
            }

            let chunk_byte_base = ((x_outer_lo << N_INNER) | (x_hi << n_lo_and_inner)) * N_CHUNKS;
            let eq_lo_val = eq_lo_scaled[x_outer_lo];
            let c_tables = &mask_tables
                [x_outer_lo * C_MASK_TABLE_STRIDE..(x_outer_lo + 1) * C_MASK_TABLE_STRIDE];
            // The C side reads the packed witness directly: the fused mask kernel
            // subsumes the per-`b_med` `bit_transpose_64bytes` this path used to run.
            let c_rows: &[u8; (1 << N_MEDIUM) * 64] = (&c_packed
                [chunk_byte_base..chunk_byte_base + (1 << N_MEDIUM) * 64])
                .try_into()
                .expect("sixteen 64-byte c rows per x_outer_lo");

            let chunk_ab_bytes = if direct_ab_rows {
                precomputed_ab_rows(ab_inner, chunk_byte_base)
            } else {
                for b_med in 0..n_b_med {
                    let byte_base_b = chunk_byte_base + b_med * N_CHUNKS * 8;
                    state.chunk_ab_bytes[b_med]
                        .copy_from_slice(&ab_inner[byte_base_b..byte_base_b + 64]);
                }
                &state.chunk_ab_bytes
            };

            kernels::accumulate_convert_with_s_hat_v(
                chunk_ab_bytes,
                c_rows,
                n_b_med,
                convert,
                eq_lo_val,
                c_tables,
                &mut state.partial_ab,
                &mut state.partial_c,
            );
        }
    }

    for lane in 0..ELL {
        state.local_res_ab[lane] += eq_hi_val * state.partial_ab[lane];
    }
    for (res, partial) in state.local_res_c_s.iter_mut().zip(&state.partial_c) {
        for lane in 0..ELL {
            res[lane] += eq_hi_val * partial[lane];
        }
    }
}

/// AB job for the experimental direct-fold4 capture.  It remains one pass per
/// `x_hi`; splitting C into four q-local jobs must not multiply AB traffic.
#[inline]
#[allow(clippy::too_many_arguments)]
fn process_one_x_hi_with_precomputed_ab_fold4_ab(
    x_hi: usize,
    big_lo_size: usize,
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    ab_inner: &[u8],
    representation: Round1AbRepresentation,
    eq_lo_scaled: &[F128],
    eq_hi_val: F128,
    convert: &[F128],
    timing_cpu_ns: Option<&[std::sync::atomic::AtomicU64; 3]>,
    partial_ab: &mut [F128; ELL],
) {
    partial_ab.fill(F128::ZERO);

    let n_lo = n_lo_and_inner - N_INNER;

    // Ranked AB policy: its 64 KiB table stays resident for the complete band.
    let t_ab = timing_cpu_ns.map(|_| std::time::Instant::now());
    for x_outer_lo in 0..big_lo_size {
        let x_outer = x_outer_lo | (x_hi << n_lo);
        let within_hash_outer = x_outer & within_outer_mask;
        let n_b_med = b_med_counts[within_hash_outer] as usize;
        if n_b_med == 0 {
            continue;
        }
        let chunk_byte_base = ((x_outer_lo << N_INNER) | (x_hi << n_lo_and_inner)) * N_CHUNKS;
        let first_b_med = representation.first_materialized_b_med(within_hash_outer);
        kernels::accumulate_convert_ab(
            precomputed_ab_rows(ab_inner, chunk_byte_base),
            first_b_med,
            representation.materialized_b_med_end(within_hash_outer, n_b_med),
            convert,
            eq_lo_scaled[x_outer_lo],
            partial_ab,
        );
    }
    if let (Some(totals), Some(start)) = (timing_cpu_ns, t_ab) {
        totals[0].fetch_add(
            start.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    let t_high = timing_cpu_ns.map(|_| std::time::Instant::now());
    for value in partial_ab {
        *value *= eq_hi_val;
    }
    if let (Some(totals), Some(start)) = (timing_cpu_ns, t_high) {
        totals[2].fetch_add(
            start.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

// ---------------------------------------------------------------------------
// eq_lo tensor fold for the ranked AB completion drain.
//
// The drain above pays one GHASH multiply per lane per chunk:
// `partial_ab[lane] += converted_ab[lane] * eq_lo_scaled[x_lo]`, i.e.
// 2^n_hi * 2^n_lo * ELL = 33.5 M multiplies per prove at the ranked shape
// (n_hi = 7, n_lo = 12, ELL = 64). None of them is necessary.
//
// `eq_lo` is a tensor product over its challenge bits (`build_eq` gives bit i
// of the index to `r_lo[i]`), so splitting `x_lo = w·2^s + u` factors it
// exactly:
//
//     eq_lo_scaled[w·2^s + u] == eq_top_scaled[w] * eq_bot[u]
//     eq_top_scaled = build_eq(r_lo[s..]) · D^-1,  eq_bot = build_eq(r_lo[..s])
//
// F128 multiplication is F2-bilinear, so the `eq_top[w]` factor can be pushed
// through the whole gather chain and pre-multiplied into the convert table
// once per prove (`T_w[i] = convert[i] * eq_top_scaled[w]`, 2^(n_lo-s) tables
// of 64 KiB), and the `eq_bot[u]` factor can be deferred out of the chunk loop
// into 2^s per-worker banks:
//
//     bank[u][lane]    ^= gather(T_w, chunk)[lane]        (no multiply)
//     partial_ab[lane]  = XOR_u eq_bot[u] * bank[u][lane]  (once per band)
//
// which is the same sum of the same products, re-associated — bit-identical,
// not merely equal. The multiply count drops to
// 2^(n_lo-s)·|convert| + 2^n_hi·2^s·ELL ≈ 1.2 M per prove.
//
// `s` trades table footprint against bank footprint. The default keeps
// `AB_EQ_FOLD_TABLE_BITS` bits in the table index, so the ranked shape gets 32
// tables (2 MiB total, small enough to stay resident in the efficiency
// cluster's L2 as well as the performance cluster's) whose hot window is one
// 64 KiB table per 2^s consecutive chunks — exactly the incumbent convert
// table's residency — and 128 banks (128 KiB per worker, L2-resident on both
// core types). Both pools of `run_hetero_chunks` run the same `s`; nothing in
// the mechanism is core-type specific, and the E-core arm sees the same
// 64 KiB hot table it sees today. `FLOCK_ZC_AB_EQ_FOLD_S` overrides it for
// tuning sweeps.
// ---------------------------------------------------------------------------

/// Kill switch for the `eq_lo` tensor fold in the ranked AB completion:
/// exactly `FLOCK_NO_ZC_AB_EQ_FOLD=1` restores the incumbent per-chunk
/// multiply as a same-binary control. Output is bit-identical either way.
pub const ENV_NO_ZC_AB_EQ_FOLD: &str = "FLOCK_NO_ZC_AB_EQ_FOLD";

/// Tuning seam for the fold's bank/table split `s` (see the block comment):
/// an integer in `0..=16`, clamped to `n_lo`. Unset picks the default from
/// `n_lo`. Invalid values fail loudly, like the Fold4 split seam — silently
/// accepting a typo would make component profiles incomparable.
pub const ENV_ZC_AB_EQ_FOLD_S: &str = "FLOCK_ZC_AB_EQ_FOLD_S";

/// Exact same-binary rollback for the ranked bank-major deferred reduction:
/// only literal `FLOCK_NO_ZC_AB_BANK_DEFERRED=1` restores the scalar bank by
/// lane collapse. The surrounding tensor fold and final `eq_hi` multiply are
/// unchanged.
pub const ENV_NO_ZC_AB_BANK_DEFERRED: &str = "FLOCK_NO_ZC_AB_BANK_DEFERRED";

/// `x_lo` bits kept in the pre-scaled table index; the rest select the bank.
const AB_EQ_FOLD_TABLE_BITS: usize = 5;

/// Fold policy for [`round1_shift_reduce_ab_packed_padded_with_precomputed`].
/// Threaded as an argument rather than read from the environment inside the
/// drain so the differential test can run both arms in one process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AbEqFold {
    /// Incumbent: one multiply per lane per chunk.
    Off,
    /// Banked fold with `s` low `x_lo` bits; `None` takes the default for the
    /// shape.
    On(Option<usize>),
}

impl AbEqFold {
    /// Resolved bank-index width, or `None` when the fold is off.
    fn bank_bits(self, n_lo: usize) -> Option<usize> {
        match self {
            AbEqFold::Off => None,
            AbEqFold::On(explicit) => Some(
                explicit
                    .unwrap_or_else(|| n_lo.saturating_sub(AB_EQ_FOLD_TABLE_BITS))
                    .min(n_lo),
            ),
        }
    }
}

fn ab_eq_fold_from_env() -> AbEqFold {
    static POLICY: OnceLock<AbEqFold> = OnceLock::new();
    *POLICY.get_or_init(|| {
        if std::env::var_os(ENV_NO_ZC_AB_EQ_FOLD).as_deref() == Some(std::ffi::OsStr::new("1")) {
            return AbEqFold::Off;
        }
        AbEqFold::On(std::env::var_os(ENV_ZC_AB_EQ_FOLD_S).map(|value| {
            value
                .to_str()
                .and_then(|text| text.parse::<usize>().ok())
                .filter(|s| *s <= 16)
                .expect("FLOCK_ZC_AB_EQ_FOLD_S must be an integer in 0..=16")
        }))
    })
}

fn zc_ab_bank_deferred_enabled() -> bool {
    crate::env_once_sweep!(zc_ab_bank_deferred_enabled_from_value(
        std::env::var_os(ENV_NO_ZC_AB_BANK_DEFERRED).as_deref()
    ))
}

fn zc_ab_bank_deferred_enabled_from_value(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("1"))
}

/// Restrict the fixed architecture kernel to the one geometry it was built
/// for. Shape and provisioning are explicit inputs so selector tests can
/// reject each near miss without mutating process-global state.
#[allow(clippy::too_many_arguments)]
fn ranked_ab_bank_deferred_shape(
    m: usize,
    k_skip: usize,
    n_hi: usize,
    n_lo: usize,
    bank_bits: usize,
    bank_len: usize,
    k_log: usize,
    useful_bits_per_block: usize,
    main_threads: usize,
    enabled: bool,
) -> bool {
    cfg!(all(
        target_os = "macos",
        target_arch = "aarch64",
        target_feature = "aes"
    )) && enabled
        && m == 32
        && k_skip == K_SKIP
        && n_hi == 7
        && n_lo == 12
        && bank_bits == 7
        && bank_len == 128 * ELL
        && ELL == 64
        && k_log == 14
        && useful_bits_per_block == 15_409
        && main_threads == 10
}

std::thread_local! {
    /// Per-worker `u`-banks for the folded drain (`2^s * ELL` F128). Held per
    /// thread so no band allocates: both `run_hetero_chunks` pools reuse the
    /// same buffer across every band and every prove.
    static AB_EQ_FOLD_BANKS: std::cell::RefCell<Vec<F128>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Tensor factors of the scaled lo-eq weight for a `bank_bits = s` split:
/// `(eq_bot, eq_top_scaled)` with
/// `eq.lo[(w << s) | u] * D^-1 == eq_top_scaled[w] * eq_bot[u]`.
///
/// `SplitEqGhash` builds `lo` from `r_lo` LSB-first (`build_eq` gives index
/// bit `i` to `r_lo[i]`), so the low `s` index bits are exactly the
/// `r_lo[..s]` sub-product and the rest exactly the `r_lo[s..]` one.
fn ab_eq_fold_factors(r_lo: &[F128], bank_bits: usize) -> (Vec<F128>, Vec<F128>) {
    let eq_bot = build_eq(&r_lo[..bank_bits]);
    // Fused scaling (port of pepedesigner's unpromoted `755c0d7`): seeding
    // the doubling root with `d_inv()` produces the scaled table in one pass
    // — no intermediate buffer, no second traversal, bit-identical output.
    let eq_top_scaled = build_eq_scaled(&r_lo[bank_bits..], d_inv());
    (eq_bot, eq_top_scaled)
}

/// Pre-scaled convert tables for the fold: `T_w[i] = convert[i] *
/// eq_top_scaled[w]`, built once per prove and shared read-only by every
/// worker (mirrors [`build_c_mask_tables`]).
fn build_ab_eq_fold_tables(eq_top_scaled: &[F128], convert: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;

    debug_assert_eq!(convert.len(), CONVERT_TABLE_SIZE);
    // Only the immutable factory table guarantees row b = x^b * row 0.
    let derive_rows = CONVERT_TABLE_CACHE
        .get()
        .is_some_and(|table| core::ptr::eq(convert, table.as_slice()));
    // Fully overwritten below (one write per slot before any read), so an
    // uninitialized scratch buffer is sound and skips a zeroing pass.
    let mut tables = crate::scratch::take_f128(eq_top_scaled.len() * CONVERT_TABLE_SIZE);
    tables
        .par_chunks_mut(CONVERT_TABLE_SIZE)
        .zip(eq_top_scaled.par_iter())
        .for_each(|(slot, scale)| {
            if derive_rows {
                // Scaled images of the eight binary carry masks.
                let deltas = [
                    *scale,
                    convert[3] * *scale,
                    convert[7] * *scale,
                    convert[15] * *scale,
                    convert[31] * *scale,
                    convert[63] * *scale,
                    convert[127] * *scale,
                    convert[255] * *scale,
                ];
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                // SAFETY: each ST2 writes two adjacent F128 entries. The largest
                // start is 15 * 256 + 254 = 4094 in the complete 4096-entry image.
                // F128 has initialized lo/hi u64 lanes; no pointer escapes.
                unsafe {
                    use core::arch::aarch64::*;

                    let output: &mut [F128; CONVERT_TABLE_SIZE] =
                        slot.try_into().expect("complete canonical convert image");
                    let scale_vec = core::mem::transmute::<F128, uint64x2_t>(*scale);
                    let reduction = vdupq_n_u64(0x87);
                    let mut base = vdupq_n_u64(0);
                    for byte in (0usize..256).step_by(2) {
                        if byte != 0 {
                            let delta = core::mem::transmute::<F128, uint64x2_t>(
                                deltas[byte.trailing_zeros() as usize],
                            );
                            // Clear the carry mask's bit zero for the even-byte step.
                            base = veorq_u64(veorq_u64(base, delta), scale_vec);
                        }
                        let odd = veorq_u64(base, scale_vec);
                        let mut lo = vzip1q_u64(base, odd);
                        let mut hi = vzip2q_u64(base, odd);
                        let dst = output.as_mut_ptr().add(byte);
                        vst2q_u64(dst.cast(), uint64x2x2_t(lo, hi));
                        macro_rules! next_bank {
                            ($bank:literal) => {{
                                let top = vandq_u64(
                                    vreinterpretq_u64_s64(vshrq_n_s64::<63>(
                                        vreinterpretq_s64_u64(hi),
                                    )),
                                    reduction,
                                );
                                let carry = vshrq_n_u64::<63>(lo);
                                hi = vsliq_n_u64::<1>(carry, hi);
                                lo = veorq_u64(vshlq_n_u64::<1>(lo), top);
                                vst2q_u64(dst.add($bank * 256).cast(), uint64x2x2_t(lo, hi));
                            }};
                        }
                        next_bank!(1);
                        next_bank!(2);
                        next_bank!(3);
                        next_bank!(4);
                        next_bank!(5);
                        next_bank!(6);
                        next_bank!(7);
                        next_bank!(8);
                        next_bank!(9);
                        next_bank!(10);
                        next_bank!(11);
                        next_bank!(12);
                        next_bank!(13);
                        next_bank!(14);
                        next_bank!(15);
                    }
                }
                #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
                {
                    let mut base = F128::ZERO;
                    for byte in 0usize..256 {
                        if byte != 0 {
                            base += deltas[byte.trailing_zeros() as usize];
                        }
                        let mut value = base;
                        slot[byte] = value;
                        for bank in 1..16 {
                            value = mul_by_x(value);
                            slot[bank * 256 + byte] = value;
                        }
                    }
                }
            } else {
                for (out, base) in slot.iter_mut().zip(convert.iter()) {
                    *out = *base * *scale;
                }
            }
        });
    tables
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
const CONVERT_TABLE_K7_SIZE: usize = 7 * 256;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn zc_ab_k7_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_ZC_AB_K7").is_none())
}

/// Kill switch: `FLOCK_NO_AB_K7_B6=1` keeps `bank_bits = 7` (`128 KiB` banks +
/// `32` k7 tables) instead of `bank_bits = 6` (`64 KiB` banks + `28 KiB` hot
/// k7 table = `92 KiB <= 128 KiB` P-core L1D, `64` tables = `1.75 MiB` L2,
/// half bank-finalize work).
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn ab_k7_b6_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_AB_K7_B6").is_none())
}

/// 7-bank twin of [`build_ab_eq_fold_tables`]: builds only banks `0..7`
/// (`28 KiB` per `w`) because `convert[b] = x^b * convert[0]` lets the sweep
/// evaluate a 14-row span as two 7-row halves bridged by one `mul_by_x7`.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn build_ab_eq_fold_tables_k7(eq_top_scaled: &[F128], convert: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;

    debug_assert_eq!(convert.len(), CONVERT_TABLE_SIZE);
    let derive_rows = CONVERT_TABLE_CACHE
        .get()
        .is_some_and(|table| core::ptr::eq(convert, table.as_slice()));
    let mut tables = crate::scratch::take_f128(eq_top_scaled.len() * CONVERT_TABLE_K7_SIZE);
    tables
        .par_chunks_mut(CONVERT_TABLE_K7_SIZE)
        .zip(eq_top_scaled.par_iter())
        .for_each(|(slot, scale)| {
            if derive_rows {
                let deltas = [
                    *scale,
                    convert[3] * *scale,
                    convert[7] * *scale,
                    convert[15] * *scale,
                    convert[31] * *scale,
                    convert[63] * *scale,
                    convert[127] * *scale,
                    convert[255] * *scale,
                ];
                // SAFETY: each ST2 writes two adjacent F128 entries; largest
                // start is `6 * 256 + 254 = 1790 < 1792 == CONVERT_TABLE_K7_SIZE`.
                unsafe {
                    use core::arch::aarch64::*;

                    let output: &mut [F128; CONVERT_TABLE_K7_SIZE] =
                        slot.try_into().expect("complete 7-bank convert image");
                    let scale_vec = core::mem::transmute::<F128, uint64x2_t>(*scale);
                    let reduction = vdupq_n_u64(0x87);
                    let mut base = vdupq_n_u64(0);
                    for byte in (0usize..256).step_by(2) {
                        if byte != 0 {
                            let delta = core::mem::transmute::<F128, uint64x2_t>(
                                deltas[byte.trailing_zeros() as usize],
                            );
                            base = veorq_u64(veorq_u64(base, delta), scale_vec);
                        }
                        let odd = veorq_u64(base, scale_vec);
                        let mut lo = vzip1q_u64(base, odd);
                        let mut hi = vzip2q_u64(base, odd);
                        let dst = output.as_mut_ptr().add(byte);
                        vst2q_u64(dst.cast(), uint64x2x2_t(lo, hi));
                        macro_rules! next_bank {
                            ($bank:literal) => {{
                                let top = vandq_u64(
                                    vreinterpretq_u64_s64(vshrq_n_s64::<63>(
                                        vreinterpretq_s64_u64(hi),
                                    )),
                                    reduction,
                                );
                                let carry = vshrq_n_u64::<63>(lo);
                                hi = vsliq_n_u64::<1>(carry, hi);
                                lo = veorq_u64(vshlq_n_u64::<1>(lo), top);
                                vst2q_u64(dst.add($bank * 256).cast(), uint64x2x2_t(lo, hi));
                            }};
                        }
                        next_bank!(1);
                        next_bank!(2);
                        next_bank!(3);
                        next_bank!(4);
                        next_bank!(5);
                        next_bank!(6);
                    }
                }
            } else {
                for (out, base) in slot.iter_mut().zip(convert.iter().take(CONVERT_TABLE_K7_SIZE)) {
                    *out = *base * *scale;
                }
            }
        });
    tables
}

/// Folded twin of [`process_one_x_hi_with_precomputed_ab_fold4_ab`]: same
/// chunk sweep and same gathers, but the per-chunk `eq_lo` multiply is gone —
/// the table carries `eq_top[w]` and the band-end fold carries `eq_bot[u]`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn process_one_x_hi_with_precomputed_ab_fold4_ab_eq_folded(
    x_hi: usize,
    big_lo_size: usize,
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    ab_inner: &[u8],
    representation: Round1AbRepresentation,
    eq_bot: &[F128],
    eq_hi_val: F128,
    tables: &[F128],
    bank_bits: usize,
    bank_deferred: bool,
    banks: &mut [F128],
    partial_ab: &mut [F128; ELL],
) {
    process_one_x_hi_range_with_precomputed_ab_fold4_ab_eq_folded(
        x_hi,
        0..big_lo_size,
        big_lo_size,
        n_lo_and_inner,
        within_outer_mask,
        b_med_counts,
        ab_inner,
        representation,
        eq_bot,
        eq_hi_val,
        tables,
        bank_bits,
        bank_deferred,
        banks,
        partial_ab,
    );
}

/// [`process_one_x_hi_with_precomputed_ab_fold4_ab_eq_folded`] over the
/// `x_outer_lo` sub-range `lo_range` only. The chunk's partial is linear in
/// its `x_outer_lo` terms (XOR-accumulated banks, then the exact field
/// fold), so the partials of a split range XOR to the whole range's partial
/// bit for bit.
#[allow(clippy::too_many_arguments)]
fn process_one_x_hi_range_with_precomputed_ab_fold4_ab_eq_folded(
    x_hi: usize,
    lo_range: std::ops::Range<usize>,
    big_lo_size: usize,
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    ab_inner: &[u8],
    representation: Round1AbRepresentation,
    eq_bot: &[F128],
    eq_hi_val: F128,
    tables: &[F128],
    bank_bits: usize,
    bank_deferred: bool,
    banks: &mut [F128],
    partial_ab: &mut [F128; ELL],
) {
    process_one_x_hi_range_with_precomputed_ab_fold4_ab_eq_folded_with(
        x_hi,
        lo_range,
        big_lo_size,
        n_lo_and_inner,
        within_outer_mask,
        b_med_counts,
        ab_inner,
        representation,
        eq_bot,
        eq_hi_val,
        tables,
        bank_bits,
        bank_deferred,
        banks,
        partial_ab,
        zc_ab_head_hoist_enabled(),
    );
}

/// [`process_one_x_hi_range_with_precomputed_ab_fold4_ab_eq_folded`] with the
/// sweep form chosen by the caller: `head_hoist` sends the seeded indices
/// (every index past the first-touch prefix) through
/// [`seeded_sweep_hoisted`]; otherwise every index takes the per-index setup.
#[allow(clippy::too_many_arguments)]
fn process_one_x_hi_range_with_precomputed_ab_fold4_ab_eq_folded_with(
    x_hi: usize,
    lo_range: std::ops::Range<usize>,
    big_lo_size: usize,
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    ab_inner: &[u8],
    representation: Round1AbRepresentation,
    eq_bot: &[F128],
    eq_hi_val: F128,
    tables: &[F128],
    bank_bits: usize,
    bank_deferred: bool,
    banks: &mut [F128],
    partial_ab: &mut [F128; ELL],
    head_hoist: bool,
) {
    debug_assert_eq!(banks.len(), eq_bot.len() * ELL);
    debug_assert_eq!(eq_bot.len(), 1usize << bank_bits);
    debug_assert!(lo_range.end <= big_lo_size);

    let n_lo = n_lo_and_inner - N_INNER;
    let n_banks = 1usize << bank_bits;
    let bank_mask = n_banks - 1;
    let range_start = lo_range.start;
    let store_first = lo_range.len() >= n_banks;
    let unscaled = zc_ab_unscaled_enabled();
    let seeded = zc_ab_seeded_enabled();
    if !store_first {
        banks.fill(F128::ZERO);
    }

    let range_end = lo_range.end;
    let hoist = head_hoist
        && seeded
        && seeded_sweep_hoist_applies(
            range_start..range_end,
            x_hi,
            n_lo_and_inner,
            within_outer_mask,
            b_med_counts,
            ab_inner,
            tables,
            bank_bits,
            banks.len(),
        );
    // With `hoist`, the per-index loop below keeps only the first-touch
    // prefix; every later index is seeded and goes to the hoisted sweep.
    let split = match (hoist, store_first) {
        (false, _) => range_end,
        (true, true) => range_end.min(range_start + n_banks),
        (true, false) => range_start,
    };

    for x_outer_lo in range_start..split {
        let x_outer = x_outer_lo | (x_hi << n_lo);
        let within_hash_outer = x_outer & within_outer_mask;
        let n_b_med = b_med_counts[within_hash_outer] as usize;
        let first_touch = store_first && x_outer_lo - range_start < n_banks;
        let w = x_outer_lo >> bank_bits;
        let u = x_outer_lo & bank_mask;
        let bank: &mut [F128; ELL] = (&mut banks[u * ELL..(u + 1) * ELL])
            .try_into()
            .expect("one ELL-lane bank per low x_lo index");
        if n_b_med == 0 {
            if first_touch {
                bank.fill(F128::ZERO);
            }
            continue;
        }
        let chunk_byte_base = ((x_outer_lo << N_INNER) | (x_hi << n_lo_and_inner)) * N_CHUNKS;
        let first_b_med = representation.first_materialized_b_med(within_hash_outer);
        let rows = precomputed_ab_rows(ab_inner, chunk_byte_base);
        let end_b_med = representation.materialized_b_med_end(within_hash_outer, n_b_med);
        let table = &tables[w * CONVERT_TABLE_SIZE..(w + 1) * CONVERT_TABLE_SIZE];
        match (first_touch, unscaled) {
            (true, true) => {
                kernels::accumulate_convert_ab_nomul::<true, true>(rows, first_b_med, end_b_med, table, bank)
            }
            (false, true) if seeded => {
                kernels::accumulate_convert_ab_nomul_seeded::<true>(rows, first_b_med, end_b_med, table, bank)
            }
            (false, false) if seeded => {
                kernels::accumulate_convert_ab_nomul_seeded::<false>(rows, first_b_med, end_b_med, table, bank)
            }
            (false, true) => {
                kernels::accumulate_convert_ab_nomul::<false, true>(rows, first_b_med, end_b_med, table, bank)
            }
            (true, false) => {
                kernels::accumulate_convert_ab_nomul::<true, false>(rows, first_b_med, end_b_med, table, bank)
            }
            (false, false) => {
                kernels::accumulate_convert_ab_nomul::<false, false>(rows, first_b_med, end_b_med, table, bank)
            }
        }
    }

    if split < range_end {
        if unscaled {
            seeded_sweep_hoisted::<true>(
                split..range_end,
                x_hi,
                n_lo_and_inner,
                within_outer_mask,
                b_med_counts,
                ab_inner,
                representation,
                tables,
                bank_bits,
                banks,
            );
        } else {
            seeded_sweep_hoisted::<false>(
                split..range_end,
                x_hi,
                n_lo_and_inner,
                within_outer_mask,
                b_med_counts,
                ab_inner,
                representation,
                tables,
                bank_bits,
                banks,
            );
        }
    }

    finish_ab_eq_fold_banks(eq_bot, eq_hi_val, banks, bank_deferred, partial_ab);
}

/// Kill switch: `FLOCK_NO_ZC_AB_HEAD_HOIST` (any value) gives every
/// `x_outer_lo` index of the folded round-one AB completion the per-index
/// setup (bounds-checked row, table and bank slices, the window's span through
/// the representation, the arm selection), as in the parent.
fn zc_ab_head_hoist_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_ZC_AB_HEAD_HOIST").is_none())
}

/// Largest `within_outer_mask` the hoisted sweep tabulates.
const HOIST_MAX_WINDOWS: usize = 16;

/// Whether [`seeded_sweep_hoisted`] covers `range`: every index's row block,
/// table and bank lie inside their buffers (checked once, at the range's last
/// index; all three offsets grow with the index), and the window spans fit
/// the sweep's table. Otherwise the per-index loop runs the whole range.
#[allow(clippy::too_many_arguments)]
fn seeded_sweep_hoist_applies(
    range: std::ops::Range<usize>,
    x_hi: usize,
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    ab_inner: &[u8],
    tables: &[F128],
    bank_bits: usize,
    banks_len: usize,
) -> bool {
    if range.is_empty() {
        return true;
    }
    let last = range.end - 1;
    let Some(hi_bits) = x_hi.checked_shl(n_lo_and_inner as u32) else {
        return false;
    };
    // The index bits sit below the `x_hi` bits, so the OR of the row offset
    // is a sum and grows with the index.
    within_outer_mask < HOIST_MAX_WINDOWS
        && b_med_counts.len() > within_outer_mask
        && bank_bits < usize::BITS as usize
        && N_INNER < n_lo_and_inner
        && (last >> (n_lo_and_inner - N_INNER)) == 0
        && hi_bits & ((1usize << n_lo_and_inner) - 1) == 0
        && ((last << N_INNER) | hi_bits)
            .checked_mul(N_CHUNKS)
            .and_then(|base| base.checked_add((1 << N_MEDIUM) * 64))
            .is_some_and(|end| end <= ab_inner.len())
        && ((last >> bank_bits) + 1)
            .checked_mul(CONVERT_TABLE_SIZE)
            .is_some_and(|end| end <= tables.len())
        && (1usize << bank_bits)
            .checked_mul(ELL)
            .is_some_and(|n| n <= banks_len)
}

/// The seeded indices of the folded round-one AB completion with the
/// per-index setup hoisted: each window position's span (`first..end` of the
/// materialized `b_med` rows, or none) is tabulated once per call, the buffer
/// bounds were checked once by [`seeded_sweep_hoist_applies`], and the row
/// block, table and bank of an index are formed by pointer arithmetic. Each
/// index makes the same `accumulate_convert_ab_nomul_seeded::<U>` call with
/// the same rows, span, table and bank as the per-index loop.
#[allow(clippy::too_many_arguments)]
fn seeded_sweep_hoisted<const U: bool>(
    range: std::ops::Range<usize>,
    x_hi: usize,
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    ab_inner: &[u8],
    representation: Round1AbRepresentation,
    tables: &[F128],
    bank_bits: usize,
    banks: &mut [F128],
) {
    let n_lo = n_lo_and_inner - N_INNER;
    let bank_mask = (1usize << bank_bits) - 1;
    let x_hi_outer = x_hi << n_lo;
    let x_hi_inner = x_hi << n_lo_and_inner;
    let mut spans = [(0usize, 0usize, false); HOIST_MAX_WINDOWS];
    for (within_hash_outer, span) in spans.iter_mut().enumerate().take(within_outer_mask + 1) {
        let n_b_med = b_med_counts[within_hash_outer] as usize;
        if n_b_med != 0 {
            *span = (
                representation.first_materialized_b_med(within_hash_outer),
                representation.materialized_b_med_end(within_hash_outer, n_b_med),
                true,
            );
        }
    }
    let ab = ab_inner.as_ptr();
    let tp = tables.as_ptr();
    let bp = banks.as_mut_ptr();
    for x_outer_lo in range {
        let within_hash_outer = (x_outer_lo | x_hi_outer) & within_outer_mask;
        // SAFETY: `within_hash_outer <= within_outer_mask < HOIST_MAX_WINDOWS`.
        let (first_b_med, end_b_med, live) = unsafe { *spans.get_unchecked(within_hash_outer) };
        if !live {
            continue;
        }
        let chunk_byte_base = ((x_outer_lo << N_INNER) | x_hi_inner) * N_CHUNKS;
        // SAFETY: `seeded_sweep_hoist_applies` checked the last index of the
        // range; the row block start, the table index and the bank index grow
        // with `x_outer_lo` (the bank index stays below `1 << bank_bits`), so
        // every index's 1 KiB row block, 4,096-entry table and 64-lane bank are
        // inside their buffers, and distinct banks never alias.
        let (rows, table, bank) = unsafe {
            (
                &*ab.add(chunk_byte_base).cast::<[[u8; 64]; 1 << N_MEDIUM]>(),
                core::slice::from_raw_parts(
                    tp.add((x_outer_lo >> bank_bits) * CONVERT_TABLE_SIZE),
                    CONVERT_TABLE_SIZE,
                ),
                &mut *bp.add((x_outer_lo & bank_mask) * ELL).cast::<[F128; ELL]>(),
            )
        };
        kernels::accumulate_convert_ab_nomul_seeded::<U>(rows, first_b_med, end_b_med, table, bank);
    }
}

/// Kill switch for the unscaled-index table loads of the round-one AB
/// completion drain: `FLOCK_NO_ZC_AB_UNSCALED=1` restores the plain
/// scaled-index loads in the same binary. The same table entries are read.
pub const ENV_NO_ZC_AB_UNSCALED: &str = "FLOCK_NO_ZC_AB_UNSCALED";

fn zc_ab_unscaled_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var_os(ENV_NO_ZC_AB_UNSCALED).is_none_or(|v| v != *"1")
    });
    *ON
}

pub const ENV_NO_ZC_AB_SEEDED: &str = "FLOCK_OFF_ZC_AB_SEEDED";

fn zc_ab_seeded_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os(ENV_NO_ZC_AB_SEEDED).is_none())
}

/// Collapse the bank-major tensor-fold scratch and apply the unchanged high
/// equality factor. Kept as one helper so tests can force both same-shape
/// implementations without satisfying or bypassing the production selector.
fn finish_ab_eq_fold_banks(
    eq_bot: &[F128],
    eq_hi_val: F128,
    banks: &[F128],
    bank_deferred: bool,
    partial_ab: &mut [F128; ELL],
) {
    debug_assert_eq!(banks.len(), eq_bot.len() * ELL);
    if bank_deferred {
        let weights: &[F128; 128] = eq_bot
            .try_into()
            .expect("ranked deferred fold has exactly 128 weights");
        crate::field::f128_slice::fold_bank_major_128x64_rows2(weights, banks, partial_ab);
    } else if cfg!(all(target_arch = "aarch64", target_feature = "aes"))
        && zc_ab_bank_deferred_enabled()
        && eq_bot.len() == 64
        && banks.len() == 64 * ELL
    {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            let weights: &[F128; 64] = eq_bot
                .try_into()
                .expect("64-bank deferred fold has exactly 64 weights");
            // SAFETY: cfg gate supplies `aes` (PMULL) and `banks.len() == 64 * 64`.
            unsafe {
                kernels::aarch64::fold_bank_major_64x64_neon(weights, banks, partial_ab);
            }
        }
    } else {
        partial_ab.fill(F128::ZERO);
        for (bank, eq_bot_val) in banks.chunks_exact(ELL).zip(eq_bot) {
            for (out, value) in partial_ab.iter_mut().zip(bank) {
                *out += *eq_bot_val * *value;
            }
        }
    }
    if crate::zerocheck::multilinear::zc_serial_opt_enabled() {
        crate::zerocheck::multilinear::scale_f128_slice_inplace(partial_ab, eq_hi_val);
    } else {
        for value in partial_ab {
            *value *= eq_hi_val;
        }
    }
}

/// Challenge-weighted AB completion for the retained-coordinate ranked path,
/// without the independent C drain.  The legacy wire AB message is unchanged;
/// callers that can derive C from another honest representation use this to
/// avoid touching the 32-bank Fold4 C accumulator.
pub(crate) fn round1_shift_reduce_ab_packed_padded_with_precomputed(
    ab_inner: &Round1AbInner,
    m: usize,
    k_skip: usize,
    r: &[F128],
    padding: &PaddingSpec,
) -> Vec<F128> {
    round1_shift_reduce_ab_packed_padded_with_precomputed_with_fold(
        ab_inner,
        m,
        k_skip,
        r,
        padding,
        ab_eq_fold_from_env(),
    )
}

/// [`round1_shift_reduce_ab_packed_padded_with_precomputed`] with two
/// challenge-only side jobs folded into the completion's FS-serial edges
/// (`FLOCK_NO_ZC_ENTRY_OVERLAP=1` restores the serial order at the call
/// site): `pre` runs concurrently with the completion's table setup (rayon
/// join; it must not touch the completion's inputs or outputs) and `tail`
/// runs on the calling thread as soon as its own queue claims run out, i.e.
/// inside the queue's ragged tail. Neither may read the AB result. Returns
/// the identical AB message plus `tail`'s result.
pub(crate) fn round1_shift_reduce_ab_packed_padded_with_precomputed_overlapped<T, R>(
    ab_inner: &Round1AbInner,
    m: usize,
    k_skip: usize,
    r: &[F128],
    padding: &PaddingSpec,
    pre: &(dyn Fn() + Sync),
    tail: T,
) -> (Vec<F128>, R)
where
    T: FnOnce() -> R,
{
    round1_shift_reduce_ab_packed_padded_with_precomputed_with_fold_and(
        ab_inner,
        m,
        k_skip,
        r,
        padding,
        ab_eq_fold_from_env(),
        pre,
        tail,
    )
}

/// [`round1_shift_reduce_ab_packed_padded_with_precomputed`] with the `eq_lo`
/// fold policy supplied explicitly. Every arm must return the same bytes.
fn round1_shift_reduce_ab_packed_padded_with_precomputed_with_fold(
    ab_inner: &Round1AbInner,
    m: usize,
    k_skip: usize,
    r: &[F128],
    padding: &PaddingSpec,
    fold: AbEqFold,
) -> Vec<F128> {
    let (ab, ()) = round1_shift_reduce_ab_packed_padded_with_precomputed_with_fold_and(
        ab_inner,
        m,
        k_skip,
        r,
        padding,
        fold,
        &|| {},
        || {},
    );
    ab
}

/// Number of trailing AB-completion chunks claimed as two half-ranges
/// (`FLOCK_NO_ZC_AB_TAIL_SPLIT=1` → 0; `FLOCK_ZC_AB_TAIL_SPLIT_N=<n>` tunes,
/// default 16). Zero unless the low range splits evenly into halves that
/// each still cover every bank.
fn ab_tail_split_chunks(hi_size: usize, big_lo_size: usize, n_banks: usize) -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        if std::env::var_os("FLOCK_NO_ZC_AB_TAIL_SPLIT").is_some() {
            return 0;
        }
        std::env::var("FLOCK_ZC_AB_TAIL_SPLIT_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16)
    });
    if big_lo_size % 2 != 0 || big_lo_size / 2 < n_banks {
        return 0;
    }
    (*N).min(hi_size)
}

/// Round-one AB completion GPU prefix arm in flight (see
/// `gpu_commit::ENV_NO_GPU_ZC_AB_COMPLETION`). The GPU computes the per-chunk
/// 64-lane partials of chunks `0..cpu_base()`; the CPU drains the rest with
/// the incumbent kernel and folds both into the same XOR reduction.
struct AbGpuPrefix {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    job: crate::gpu_commit::ZcAbJob,
}

impl AbGpuPrefix {
    /// First chunk the CPU drains (0 during the warm-up oracle probe, when
    /// the CPU computes every chunk itself).
    fn cpu_base(&self) -> usize {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            self.job.cpu_base()
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            0
        }
    }

    /// The GPU's chunk share once admitted (also during the probe).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn gpu_chunks(&self) -> usize {
        self.job.gpu_chunks()
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn steal(&self) -> Option<&crate::gpu_commit::ZcAbSteal> {
        self.job.steal()
    }

    fn final_gpu_chunks(&self) -> usize {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            self.job.final_gpu_chunks()
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            0
        }
    }

    fn abandon(self) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            crate::gpu_commit::zc_ab_abandon(self.job);
        }
    }

    /// Join the GPU. Admitted prove: writes the GPU's partials into
    /// `partials[..cpu_base()]` and returns `true`. Oracle probe: compares
    /// the GPU's partials with the CPU's complete `partials` (verdict kept for
    /// the process) and returns `true`. `false` = the GPU failed after
    /// admission: the caller must CPU-compute `partials[..cpu_base()]`.
    fn finish(self, partials: &mut [[F128; ELL]]) -> bool {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let hi_size = partials.len();
            match crate::gpu_commit::zc_ab_wait(self.job, partials, hi_size) {
                crate::gpu_commit::ZcAbResult::Prefix(gpu) => {
                    partials[..gpu.len()].copy_from_slice(&gpu);
                    true
                }
                crate::gpu_commit::ZcAbResult::Calibrated => true,
                crate::gpu_commit::ZcAbResult::Failed => false,
            }
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = partials;
            true
        }
    }
}

/// The 128 F2-basis images `convert[b * 256 + (1 << k)]` (`[b][k]`) of the
/// convert table, or `None` unless every entry is the XOR of the basis
/// images of its set bits AND every row `b >= 1` is `x` times row `b - 1`
/// (`convert[b][v] = mul_by_x(convert[b - 1][v])`) — the GPU arm expands its
/// pre-scaled row 0 from the basis and derives rows 1..15 by multiplication
/// by `x`, so it runs only when both identities reproduce the table.
pub(crate) fn ab_completion_convert_basis() -> Option<&'static [F128; 128]> {
    static BASIS: OnceLock<Option<[F128; 128]>> = OnceLock::new();
    BASIS
        .get_or_init(|| {
            let convert = convert_table();
            let mut basis = [F128::ZERO; 128];
            for b in 0..16 {
                for k in 0..8 {
                    basis[b * 8 + k] = convert[b * 256 + (1 << k)];
                }
            }
            for b in 0..16 {
                for v in 0..256usize {
                    let mut expanded = F128::ZERO;
                    for k in 0..8 {
                        if (v >> k) & 1 == 1 {
                            expanded += basis[b * 8 + k];
                        }
                    }
                    if expanded != convert[b * 256 + v] {
                        return None;
                    }
                    if b != 0 && convert[b * 256 + v] != mul_by_x(convert[(b - 1) * 256 + v]) {
                        return None;
                    }
                }
            }
            Some(basis)
        })
        .as_ref()
}

/// Untimed warm-up only: build the round-one AB completion GPU arm (its
/// Metal library, compiled from source, and its pipelines) on a background
/// thread, so the compile overlaps the warm-up proof instead of stalling its
/// round one and lengthening every worker start. The arm's state is a
/// process-wide `OnceLock`, so a launch that arrives first waits for (or
/// does) the same build; nothing else changes. A no-op when the arm is off.
/// `FLOCK_NO_ZC_AB_PREWARM=1` builds it lazily as before.
///
/// The same thread then builds the K pass GPU arm's two pipelines
/// (`gpu_commit::zc_k_prewarm`, needed only after round two), unless that arm
/// is off or `FLOCK_NO_ZC_K_PREWARM=1`, and last the race grind tail
/// (`gpu_commit::gpu_pow_race_tail_prewarm`, see `ENV_NO_GRIND_LAT`), which
/// nothing waits for.
///
/// The 5+6 GPU arm's kernel is compiled later, after the warm-up commit's
/// split retune ([`t56_prewarm_after_tune`]).
///
/// With R2-CS on (`gpu_commit::ENV_NO_ZC_R2_CS`), a thread of its own builds
/// the R2-CS pipeline (`gpu_commit::zc_r2_cs_prewarm`), joined by the warm-up
/// round two's calibration.
///
/// With the pipeline fan-out on (`gpu_commit::ENV_NO_PIPE_FANOUT`), the ranked
/// worker starts one counted helper (`gpu_commit::spawn_build`) per build
/// instead: the round-one arm, the K pass, the grind tail and R2-CS each on
/// their own thread, plus the fold kernels, the opening z-fold, the 5+6 fold
/// and the tri pass 0 kernel, whose builds otherwise wait for their first
/// launch (or, for the last two, for the split retune). The warm-up's
/// commit/AB join waits for all of them (`gpu_commit::join_builds`). The
/// round-two arm is not among them: it stays built at its first launch.
pub fn ab_completion_gpu_prewarm() {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let ab = std::env::var_os("FLOCK_NO_ZC_AB_PREWARM").as_deref() != Some(std::ffi::OsStr::new("1"))
            && crate::gpu_commit::gpu_zc_ab_completion_share() != 0;
        let k = crate::gpu_commit::zc_k_prewarm_wanted();
        let tail = crate::gpu_commit::pow_race_tail_wanted();
        if crate::gpu_commit::pipe_fanout_enabled() && crate::is_ranked_worker_process() {
            use crate::gpu_commit::spawn_build;
            if ab {
                spawn_build("flock-zcab-prewarm", || {
                    if let Some(basis) = ab_completion_convert_basis() {
                        crate::gpu_commit::zc_ab_prewarm(basis);
                    }
                });
            }
            if k {
                spawn_build("flock-zck-prewarm", crate::gpu_commit::zc_k_prewarm);
            }
            if tail {
                spawn_build("flock-tail-prewarm", crate::gpu_commit::gpu_pow_race_tail_prewarm);
            }
            if crate::gpu_commit::zc_r2_cs_prewarm_wanted() {
                spawn_build("flock-zcr2cs-prewarm", crate::gpu_commit::zc_r2_cs_prewarm);
            }
            spawn_build("flock-fold-prewarm", crate::gpu_commit::zc_fold_prewarm);
            spawn_build("flock-zfold-prewarm", crate::gpu_commit::zfold_prewarm);
            if crate::gpu_commit::zc_t56_prewarm_wanted() {
                spawn_build("flock-zct56-prewarm", crate::gpu_commit::zc_t56_prewarm);
            }
            spawn_build("flock-zct0-prewarm", crate::gpu_commit::zc_t0_prewarm);
            return;
        }
        if ab || k || tail {
            let _ = std::thread::Builder::new().name("flock-zcab-prewarm".into()).spawn(move || {
                if ab && let Some(basis) = ab_completion_convert_basis() {
                    crate::gpu_commit::zc_ab_prewarm(basis);
                }
                if k {
                    crate::gpu_commit::zc_k_prewarm();
                }
                if tail {
                    crate::gpu_commit::gpu_pow_race_tail_prewarm();
                }
            });
        }
        if crate::gpu_commit::zc_r2_cs_prewarm_wanted() {
            let _ = std::thread::Builder::new()
                .name("flock-zcr2cs-prewarm".into())
                .spawn(crate::gpu_commit::zc_r2_cs_prewarm);
        }
    }
}

/// Untimed warm-up only, right after the commit's split retune: compile the
/// 5+6 GPU arm's kernel (`gpu_commit::zc_t56_prewarm`) on a background thread,
/// so the compile runs during the warm-up prove's zerocheck instead of beside
/// its commit and split retune. Its pipeline is a process-wide `OnceLock`, so
/// a launch that arrives first waits for (or does) the same build. A no-op
/// when the arm is off.
pub fn t56_prewarm_after_tune() {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        if crate::gpu_commit::zc_t56_prewarm_wanted() {
            let _ = std::thread::Builder::new().name("flock-zct56-prewarm".into()).spawn(|| {
                crate::gpu_commit::zc_t56_prewarm();
                // The tri pass 0 arm's kernel, on the same thread, after.
                crate::gpu_commit::zc_t0_prewarm();
            });
        }
    }
}

/// Launch the GPU prefix of the folded completion, or `None` (CPU drains
/// every chunk: kill switch / share 0, arm disabled, non-ranked geometry,
/// no Metal). Challenge-derived inputs come from the same `r_outer` the CPU
/// tables use, regrouped as `eq_bot' = eq(r_lo[..4])` and
/// `e_top' = eq(r_lo[4..]) * D^-1` (their product is `eq_lo * D^-1` exactly).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn launch_ab_completion_gpu_prefix(
    ab_inner: &Round1AbInner,
    r_outer: &[F128],
    n_lo: usize,
    n_hi: usize,
    padding: &PaddingSpec,
) -> Option<AbGpuPrefix> {
    let share = crate::gpu_commit::gpu_zc_ab_completion_share();
    if share == 0 {
        return None;
    }
    // Kernel geometry: 4096 `x_lo` rows (1 KiB each) per chunk, at most 128
    // chunks, and windows selected by the low four `x_lo` bits only.
    if n_lo != 12 || n_hi > 7 || r_outer.len() != n_lo + n_hi {
        return None;
    }
    let hi_size = 1usize << n_hi;
    if ab_inner.len_bytes() != hi_size << (n_lo + N_INNER + 3) {
        return None;
    }
    let (within_outer_mask, b_med_counts) = build_b_med_counts(padding);
    if within_outer_mask >= 16 || b_med_counts.len() <= within_outer_mask {
        return None;
    }
    let basis = ab_completion_convert_basis()?;
    // Row (x_lo, b) is gathered iff the CPU sweep reads it: window
    // `w = x_lo & within_outer_mask` (the x_hi bits sit above bit n_lo), span
    // `[first_materialized_b_med(w), materialized_b_med_end(w, n_b_med))`.
    let bmask = build_ab_gpu_bmask(within_outer_mask, &b_med_counts, ab_inner.representation);
    let r_lo = &r_outer[..n_lo];
    let eq_bot = build_eq(&r_lo[..4]);
    let e_top = build_eq_scaled(&r_lo[4..], d_inv());
    let eq_hi = build_eq(&r_outer[n_lo..]);
    let job = crate::gpu_commit::launch_zc_ab_completion(
        ab_inner.as_bytes(),
        ab_inner.provenance_hit,
        share.min(hi_size),
        &bmask,
        basis,
        &e_top,
        &eq_bot,
        &eq_hi,
    )?;
    Some(AbGpuPrefix { job })
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn launch_ab_completion_gpu_prefix(
    _ab_inner: &Round1AbInner,
    _r_outer: &[F128],
    _n_lo: usize,
    _n_hi: usize,
    _padding: &PaddingSpec,
) -> Option<AbGpuPrefix> {
    None
}

/// Completion set-up: everything the chunk queue reads besides `ab_inner`.
enum AbCompletionSetup {
    Plain {
        eq: SplitEqGhash,
        eq_lo_scaled: Vec<F128>,
    },
    Folded {
        eq: SplitEqGhash,
        bank_bits: usize,
        eq_bot: Vec<F128>,
        tables: Vec<F128>,
        bank_deferred: bool,
        k7_spec: Option<(usize, usize)>,
    },
}

#[allow(clippy::too_many_arguments)]
fn round1_shift_reduce_ab_packed_padded_with_precomputed_with_fold_and<T, R>(
    ab_inner: &Round1AbInner,
    m: usize,
    k_skip: usize,
    r: &[F128],
    padding: &PaddingSpec,
    fold: AbEqFold,
    pre: &(dyn Fn() + Sync),
    tail: T,
) -> (Vec<F128>, R)
where
    T: FnOnce() -> R,
{
    assert_eq!(k_skip, K_SKIP, "optimized variant is k_skip=6 only");
    let total_bytes = (1usize << m) / 8;
    assert_eq!(ab_inner.len_bytes(), total_bytes);
    assert_eq!(r.len(), m);
    if ab_inner.identity_prefix_was_omitted() {
        assert_eq!(padding.k_log, 14);
        assert_eq!(padding.useful_bits_per_block, 15_409);
    }

    let fold4_n_hi = fold4_n_hi_from_env();
    let r_outer = &r[k_skip + N_INNER..];
    let n_hi = fold4_n_hi.min(r_outer.len());
    let n_lo = r_outer.len() - n_hi;
    let mut bank_bits = fold.bank_bits(n_lo);
    let (within_outer_mask, b_med_counts) = build_b_med_counts(padding);
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let k7_spec: Option<(usize, usize)> = if cfg!(target_feature = "aes")
        && zc_ab_k7_enabled()
        && zc_ab_unscaled_enabled()
        && zc_ab_seeded_enabled()
        && bank_bits.is_some_and(|b| b >= 1 && b <= n_lo)
        && within_outer_mask == 1
        && b_med_counts.len() >= 2
        && b_med_counts[0] != 0
        && b_med_counts[1] != 0
        && ab_completion_convert_basis().is_some()
    {
        let f0 = ab_inner.representation.first_materialized_b_med(0);
        let e0 = ab_inner
            .representation
            .materialized_b_med_end(0, b_med_counts[0] as usize);
        let f1 = ab_inner.representation.first_materialized_b_med(1);
        let e1 = ab_inner
            .representation
            .materialized_b_med_end(1, b_med_counts[1] as usize);
        if e0.saturating_sub(f0) == 14 && e1.saturating_sub(f1) == 14 && e0 <= 16 && e1 <= 16 {
            Some((f0, f1))
        } else {
            None
        }
    } else {
        None
    };
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    let k7_spec: Option<(usize, usize)> = None;
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if k7_spec.is_some()
        && matches!(fold, AbEqFold::On(None))
        && ab_k7_b6_enabled()
        && bank_bits == Some(7)
        && n_lo == 12
    {
        bank_bits = Some(6);
    }
    // GPU prefix arm (`FLOCK_NO_GPU_ZC_AB_COMPLETION` kills): adopt early
    // commit-root launch if already in flight with exact `r`, else submit now
    // so the GPU starts while the CPU builds its tables. Folded drain only.
    let early_state = ab_inner.take_early_gpu();
    let gpu_prefix = if bank_bits.is_some() && n_hi > 0 {
        if let Some(staged) = early_state.and_then(|early| early.take_if_r_matches(r, n_lo, n_hi)) {
            if crate::zc_timing_env_on() || crate::phase_timing_env_on() {
                eprintln!("[zc-ab-gpu] adopted early commit-root launch");
            }
            Some(staged)
        } else {
            launch_ab_completion_gpu_prefix(ab_inner, r_outer, n_lo, n_hi, padding)
        }
    } else {
        if let Some(early) = early_state {
            early.disarm_and_abandon();
        }
        None
    };
    let setup = || {
        if let Some(bank_bits) = bank_bits {
            // The folded arm builds its low factors below and never reads eq.lo.
            let eq = SplitEqGhash {
                n_lo,
                n_hi,
                lo: Vec::new(),
                hi: build_eq(&r_outer[n_lo..]),
            };
            let r_lo = &r[k_skip + N_INNER..k_skip + N_INNER + eq.n_lo];
            let (mut eq_bot, eq_top_scaled) = ab_eq_fold_factors(r_lo, bank_bits);
            let tables = {
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                if let Some((f0, f1)) = k7_spec {
                    for (u, v) in eq_bot.iter_mut().enumerate() {
                        let shift = if (u & 1) == 0 { f0 } else { f1 };
                        for _ in 0..shift {
                            *v = mul_by_x(*v);
                        }
                    }
                    build_ab_eq_fold_tables_k7(&eq_top_scaled, convert_table())
                } else {
                    build_ab_eq_fold_tables(&eq_top_scaled, convert_table())
                }
                #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
                {
                    let _ = &mut eq_bot;
                    build_ab_eq_fold_tables(&eq_top_scaled, convert_table())
                }
            };
            let bank_len = eq_bot.len() * ELL;
            let bank_deferred = ranked_ab_bank_deferred_shape(
                m,
                k_skip,
                eq.n_hi,
                eq.n_lo,
                bank_bits,
                bank_len,
                padding.k_log,
                padding.useful_bits_per_block,
                rayon::current_num_threads(),
                zc_ab_bank_deferred_enabled(),
            );
            AbCompletionSetup::Folded {
                eq,
                bank_bits,
                eq_bot,
                tables,
                bank_deferred,
                k7_spec,
            }
        } else {
            let eq = SplitEqGhash::with_n_hi(r_outer, fold4_n_hi);
            let eq_lo_scaled: Vec<F128> = eq.lo.iter().map(|v| *v * d_inv()).collect();
            AbCompletionSetup::Plain { eq, eq_lo_scaled }
        }
    };
    let setup = if bank_bits.is_some() && n_hi > 0 {
        rayon::join(setup, pre).0
    } else {
        let s = setup();
        pre();
        s
    };
    let hi_size = 1usize << n_hi;
    let big_lo_size = 1usize << n_lo;
    let n_lo_and_inner = n_lo + N_INNER;
    let convert = convert_table();
    let ab_inner_bytes = ab_inner.as_bytes();

    let mut partials: Vec<[F128; ELL]> = crate::alloc_uninit_vec(hi_size);
    let partials_base = crate::epool::SyncPtr(partials.as_mut_ptr());
    let tail_out = match setup {
        AbCompletionSetup::Plain { eq, eq_lo_scaled } => {
            crate::epool::run_hetero_chunks_caller_tail(
                hi_size,
                |x_hi| {
                    let mut partial = [F128::ZERO; ELL];
                    process_one_x_hi_with_precomputed_ab_fold4_ab(
                        x_hi,
                        big_lo_size,
                        n_lo_and_inner,
                        within_outer_mask,
                        &b_med_counts,
                        ab_inner_bytes,
                        ab_inner.representation,
                        &eq_lo_scaled,
                        eq.hi[x_hi],
                        convert,
                        None,
                        &mut partial,
                    );
                    // SAFETY: each queue index owns one disjoint output slot and
                    // the synchronous queue join publishes all writes before
                    // reduction.
                    unsafe { *partials_base.ptr().add(x_hi) = partial };
                },
                tail,
            )
        }
        AbCompletionSetup::Folded {
            eq,
            bank_bits,
            eq_bot,
            tables,
            bank_deferred,
            k7_spec,
        } => {
            let bank_len = eq_bot.len() * ELL;
            // GPU prefix arm: in an admitted prove the GPU owns chunks
            // `0..cpu_base` and the CPU queue starts at `cpu_base`; without the
            // arm (or during its warm-up oracle probe) `cpu_base == 0` and the
            // queue below is exactly the incumbent one.
            let cpu_base = gpu_prefix.as_ref().map_or(0, AbGpuPrefix::cpu_base);
            let cpu_chunks = hi_size - cpu_base;
            // C fold tune fix: this prove's CPU queue length against an
            // admitted prove's (the warm-up probe drains every chunk).
            // Under closed-loop AB stealing, keep the incumbent 96/128 (0.75)
            // steady share so `zc_fold` stays at 64/64 GPU (`tail_fill` already
            // launches `c_fold` at `commit arm root` before `zc_ab_gather_steal`;
            // dropping `ab_frac` to 0.50 puts the warmup formula on a knife edge
            // below 64/64 and spills claims to CPU for +1.6..2.6 ms queue cost).
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                let steady_ab_chunks = if crate::gpu_commit::d7_ab_steal_enabled() {
                    hi_size.saturating_sub(32)
                } else {
                    hi_size - gpu_prefix.as_ref().map_or(0, AbGpuPrefix::gpu_chunks)
                };
                crate::gpu_commit::zc_fold_tune_note_ab_chunks(steady_ab_chunks, cpu_chunks);
            }
            let fold_chunk = |x_hi: usize, range: std::ops::Range<usize>| -> [F128; ELL] {
                let mut partial = [F128::ZERO; ELL];
                AB_EQ_FOLD_BANKS.with(|cell| {
                    let mut banks = cell.borrow_mut();
                    if banks.len() != bank_len {
                        banks.clear();
                        banks.resize(bank_len, F128::ZERO);
                    }
                    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                    if let Some((f0, f1)) = k7_spec {
                        let n_banks = 1usize << bank_bits;
                        debug_assert!(range.start.is_multiple_of(n_banks));
                        debug_assert!(range.end.is_multiple_of(n_banks));
                        debug_assert!(!range.is_empty());
                        let w_start = range.start >> bank_bits;
                        let w_end = range.end >> bank_bits;
                        // SAFETY: `ab_inner_bytes` covers `hi_size << (n_lo + N_INNER)`
                        // 8-byte chunks (`1024 B` per `x_outer_lo`), `tables` holds
                        // `(1 << (n_lo - bank_bits)) * CONVERT_TABLE_K7_SIZE` F128s,
                        // `banks` holds `n_banks * ELL` F128s, and `f0 + 14 <= 16`,
                        // `f1 + 14 <= 16`.
                        unsafe {
                            let ab_chunk_base = ab_inner_bytes
                                .as_ptr()
                                .add((x_hi << n_lo_and_inner) * N_CHUNKS);
                            kernels::sweep_ab_nomul_k7_chunk::<true>(
                                ab_chunk_base,
                                tables.as_ptr(),
                                banks.as_mut_ptr(),
                                w_start,
                                w_end,
                                bank_bits,
                                f0,
                                f1,
                            );
                        }
                        finish_ab_eq_fold_banks(
                            &eq_bot,
                            eq.hi[x_hi],
                            &banks,
                            bank_deferred,
                            &mut partial,
                        );
                        return;
                    }
                    let _ = k7_spec;
                    process_one_x_hi_range_with_precomputed_ab_fold4_ab_eq_folded(
                        x_hi,
                        range,
                        big_lo_size,
                        n_lo_and_inner,
                        within_outer_mask,
                        &b_med_counts,
                        ab_inner_bytes,
                        ab_inner.representation,
                        &eq_bot,
                        eq.hi[x_hi],
                        &tables,
                        bank_bits,
                        bank_deferred,
                        &mut banks,
                        &mut partial,
                    );
                });
                partial
            };
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let ab_steal = gpu_prefix.as_ref().and_then(AbGpuPrefix::steal);
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            let ab_steal: Option<&()> = None;
            let (out, split, whole, half_partials) = if let Some(steal) = ab_steal {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                let out = crate::epool::run_hetero_chunks_then_caller_tail(
                    cpu_chunks,
                    |i| {
                        let x_hi = hi_size - 1 - i;
                        let partial = fold_chunk(x_hi, 0..big_lo_size);
                        // SAFETY: disjoint `x_hi` in `cpu_base..hi_size`, owned by task `i`.
                        unsafe { *partials_base.ptr().add(x_hi) = partial };
                    },
                    || {
                        while let Some(x_hi) = steal.claim() {
                            let partial = fold_chunk(x_hi, 0..big_lo_size);
                            // SAFETY: `steal.claim()` hands each `x_hi` in `0..cpu_base`
                            // to at most one worker, and GPU partials only fill `0..final_cut`.
                            unsafe { *partials_base.ptr().add(x_hi) = partial };
                        }
                    },
                    tail,
                );
                #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
                let out = {
                    let _ = steal;
                    tail()
                };
                (out, 0usize, cpu_chunks, Vec::<[F128; ELL]>::new())
            } else {
                // Tail split (`FLOCK_NO_ZC_AB_TAIL_SPLIT=1` kills): the last
                // `split` chunks of the queue are claimed as two half-ranges of
                // `x_outer_lo` each, halving the queue's ragged-tail grain. The
                // two half partials XOR to the whole chunk's partial exactly.
                let split = ab_tail_split_chunks(cpu_chunks, big_lo_size, 1usize << bank_bits);
                let whole = cpu_chunks - split;
                let half_lo = big_lo_size / 2;
                let mut half_partials: Vec<[F128; ELL]> = crate::alloc_uninit_vec(2 * split);
                let half_base = crate::epool::SyncPtr(half_partials.as_mut_ptr());
                let out = crate::epool::run_hetero_chunks_caller_tail(
                    whole + 2 * split,
                    |i| {
                        let (x_hi, range) = if i < whole {
                            (cpu_base + i, 0..big_lo_size)
                        } else {
                            let j = i - whole;
                            let h = j & 1;
                            (cpu_base + whole + j / 2, h * half_lo..(h + 1) * half_lo)
                        };
                        let partial = fold_chunk(x_hi, range);
                        // SAFETY: each queue index owns one disjoint output slot
                        // (whole chunks in `partials`, halves in
                        // `half_partials`) and the synchronous queue join
                        // publishes all writes before reduction.
                        unsafe {
                            if i < whole {
                                *partials_base.ptr().add(x_hi) = partial;
                            } else {
                                *half_base.ptr().add(i - whole) = partial;
                            }
                        }
                    },
                    tail,
                );
                (out, split, whole, half_partials)
            };
            // Reassemble each split chunk's partial (XOR is exact).
            let reassemble = |partials: &mut [[F128; ELL]]| {
                for k in 0..split {
                    let (a, b) = (half_partials[2 * k], half_partials[2 * k + 1]);
                    let mut p = a;
                    for lane in 0..ELL {
                        p[lane] += b[lane];
                    }
                    partials[cpu_base + whole + k] = p;
                }
            };
            match gpu_prefix {
                None => {
                    crate::scratch::give_f128(tables);
                    reassemble(&mut partials);
                }
                Some(prefix) => {
                    let fallback_chunks = prefix.final_gpu_chunks();
                    // The oracle probe compares against the CPU's complete
                    // per-chunk partials, so reassemble before joining.
                    reassemble(&mut partials);
                    if !prefix.finish(&mut partials) && fallback_chunks > 0 {
                        // GPU failed after admission: CPU computes only the
                        // un-stolen prefix `0..fallback_chunks` (the arm is now disabled).
                        crate::epool::run_hetero_chunks_caller_tail(
                            fallback_chunks,
                            |x_hi| {
                                let partial = fold_chunk(x_hi, 0..big_lo_size);
                                // SAFETY: one disjoint slot per index; the
                                // synchronous join publishes the writes.
                                unsafe { *partials_base.ptr().add(x_hi) = partial };
                            },
                            || {},
                        );
                    }
                    crate::scratch::give_f128(tables);
                }
            }
            out
        }
    };

    let ab = partials
        .into_iter()
        .fold([F128::ZERO; ELL], |mut left, right| {
            for lane in 0..ELL {
                left[lane] += right[lane];
            }
            left
        })
        .to_vec();
    (ab, tail_out)
}

/// Challenge-derived inputs shared by both round-one C variants.
///
/// Built (and, at the ranked shape, submitted to the GPU) BEFORE the round-one
/// AB completion. Nothing here depends on AB, and the GPU is idle for the
/// whole zerocheck window, so starting the C fold's GPU prefix first lets it
/// cover the AB completion as well as the CPU's own share of the fold.
pub(crate) struct Round1CPrelude {
    /// eq(r_outer, ·) — owned, or built in place in the GPU fold arm's
    /// persistent upload buffer so the launch skips its 4 MiB memcpy (see
    /// `gpu_commit::zc_fold_eq_table`; `FLOCK_NO_EQ_DIRECT=1` restores the
    /// owned build). Same bytes either way; every CPU consumer reads it
    /// through `as_slice`.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    eq_outer: crate::gpu_commit::FoldEqTable,
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    eq_outer: Vec<F128>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    gpu: Option<crate::gpu_commit::ZcFoldJob>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    submitted: std::time::Instant,
}

impl Round1CPrelude {
    /// Whether a GPU C-fold prefix was actually submitted — i.e. there is a
    /// measured GPU idle window behind it worth filling (see
    /// `gpu_commit::ENV_NO_ZC_IDLE_FILL`).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn gpu_in_flight(&self) -> bool {
        self.gpu.is_some()
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    #[allow(dead_code)] // the idle-fill call site is macOS/aarch64-only
    pub(crate) fn gpu_in_flight(&self) -> bool {
        false
    }
}

/// Commit-tail fill, staging wrapper (see
/// `gpu_commit::ENV_NO_COMMIT_TAIL_FILL`): submit the round-one C fold's
/// GPU prefix now — at commit-graph completion, from a forked challenger's
/// challenge vector — and park it in the fold state for adoption by
/// [`round1_c_prelude`] at zerocheck entry. No-op off the ranked arm shape.
pub(crate) fn stage_c_prelude_for_tail_fill(
    c_lincheck: &[u8],
    m: usize,
    k_log: usize,
    useful_bits: usize,
    r: &[F128],
) -> bool {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        if !ranked_c_fold_shape(m, k_log) {
            return false;
        }
        let (useful_bits, _) = crate::lincheck::stripe_fold_useful(c_lincheck, useful_bits);
        crate::gpu_commit::stage_zerocheck_c_fold_prefix(c_lincheck, m, k_log, useful_bits, r)
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let _ = (c_lincheck, m, k_log, useful_bits, r);
        false
    }
}

/// The one production shape the GPU C-fold arm is tuned and gated for
/// (`m = 32`, `k_log = 14`). Everything else takes the exact CPU path.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn ranked_c_fold_shape(m: usize, k_log: usize) -> bool {
    // `cfg!(test)` widens the gate so the end-to-end transcript oracle can
    // drive the arm at a small shape. Production is the ranked shape only.
    (cfg!(test) || (m == 32 && k_log == 14))
        && !crate::lincheck::FOLD_IBLOCK.load(std::sync::atomic::Ordering::Relaxed)
}

/// Build `eq_outer` and submit the GPU prefix of the C fold.
pub(crate) fn round1_c_prelude(
    c_lincheck: &[u8],
    m: usize,
    k_log: usize,
    useful_bits: usize,
    r: &[F128],
) -> Round1CPrelude {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        // Commit-tail fill adoption: an identical dispatch parked at
        // commit-graph completion (exact challenge-vector + stripe match)
        // short-circuits the build-and-launch below.
        if ranked_c_fold_shape(m, k_log) {
            if let Some((eq_outer, job, submitted)) =
                crate::gpu_commit::adopt_staged_zc_fold(c_lincheck, r)
            {
                if crate::zc_timing_env_on() {
                    eprintln!("[commit-tail-fill] staged C prelude adopted");
                }
                return Round1CPrelude {
                    eq_outer,
                    gpu: Some(job),
                    submitted,
                };
            }
        }
        // Off the arm's shape no launch will consume a staged table, so keep
        // the incumbent owned build there (same gate as the launch below).
        let eq_outer = if ranked_c_fold_shape(m, k_log) {
            crate::gpu_commit::zc_fold_eq_table(&r[k_log..])
        } else {
            crate::gpu_commit::FoldEqTable::Owned(crate::lincheck::build_eq_table(&r[k_log..]))
        };
        let (fold_useful, _) = crate::lincheck::stripe_fold_useful(c_lincheck, useful_bits);
        let gpu = ranked_c_fold_shape(m, k_log)
            .then(|| {
                crate::gpu_commit::launch_zerocheck_c_fold(
                    c_lincheck,
                    m,
                    k_log,
                    fold_useful,
                    eq_outer.as_slice(),
                )
            })
            .flatten();
        Round1CPrelude {
            eq_outer,
            gpu,
            submitted: std::time::Instant::now(),
        }
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let _ = (c_lincheck, m, k_log, useful_bits);
        Round1CPrelude {
            eq_outer: crate::lincheck::build_eq_table(&r[k_log..]),
        }
    }
}

/// Fold the lincheck stripe against `eq_outer`, draining the GPU prefix when
/// one is in flight. Bit-identical to `partial_fold_packed_z_best` in every
/// case: GF(2¹²⁸) add is XOR, so splitting the stripe range between the two
/// arms and XORing the halves reproduces the whole-range result exactly.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn round1_c_inner_fold(
    prelude: Round1CPrelude,
    c_lincheck: &[u8],
    m: usize,
    k_log: usize,
    useful_bits: usize,
) -> Vec<F128> {
    let Round1CPrelude {
        eq_outer,
        gpu,
        submitted,
    } = prelude;
    // Root stripe: fold the compacted root columns, then rebuild the full
    // inner fold exactly (`lincheck::RootStripe`).
    let (useful_bits, roots) = crate::lincheck::stripe_fold_useful(c_lincheck, useful_bits);
    let mut out = round1_c_inner_fold_columns(
        eq_outer, gpu, submitted, c_lincheck, m, k_log, useful_bits,
    );
    if let Some(roots) = roots {
        (roots.expand)(&mut out);
    }
    out
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn round1_c_inner_fold_columns(
    eq_outer: crate::gpu_commit::FoldEqTable,
    gpu: Option<crate::gpu_commit::ZcFoldJob>,
    submitted: std::time::Instant,
    c_lincheck: &[u8],
    m: usize,
    k_log: usize,
    useful_bits: usize,
) -> Vec<F128> {
    if let Some(job) = gpu {
        let claim_lo = job.claim_lo();
        let head_ms = submitted.elapsed().as_secs_f64() * 1e3;
        let t_suffix = std::time::Instant::now();
        let mut out = crate::lincheck::partial_fold_packed_z_neon_oblock_padded_suffix(
            c_lincheck,
            m,
            k_log,
            useful_bits,
            eq_outer.as_slice(),
            claim_lo,
        );
        let suffix_ms = t_suffix.elapsed().as_secs_f64() * 1e3;
        // C fold tune fix (`gpu_commit::ENV_NO_ZC_FOLD_TUNE_FIX`), warm-up
        // window only: the head from the AB completion start, and the
        // minimum of two warm replays of this same suffix (discarded) as
        // the CPU price; the drain below publishes the split from them.
        if crate::gpu_commit::zc_fold_tune_take_replays() {
            let head_ab_ms = crate::gpu_commit::zc_fold_tune_head_ab_ms(t_suffix);
            let mut replay_ms = f64::INFINITY;
            for _ in 0..2 {
                let t = std::time::Instant::now();
                let again = crate::lincheck::partial_fold_packed_z_neon_oblock_padded_suffix(
                    c_lincheck,
                    m,
                    k_log,
                    useful_bits,
                    eq_outer.as_slice(),
                    claim_lo,
                );
                replay_ms = replay_ms.min(t.elapsed().as_secs_f64() * 1e3);
                std::hint::black_box(again);
            }
            crate::gpu_commit::zc_fold_tune_note_suffix(head_ab_ms, replay_ms);
        }
        match job.finish_xor_into(&mut out, head_ms, suffix_ms) {
            Ok(()) => return out,
            Err(e) => {
                // The prefix never landed and the CPU already skipped it.
                // Redo exactly those claims here — slower, still exact.
                if crate::gpu_commit::gpu_zerocheck_debug() {
                    eprintln!("[gpu-zc] prefix failed, CPU redo: {e}");
                }
                let prefix = crate::lincheck::partial_fold_packed_z_neon_oblock_padded_range(
                    c_lincheck,
                    m,
                    k_log,
                    useful_bits,
                    eq_outer.as_slice(),
                    0,
                    claim_lo,
                );
                for (a, b) in out.iter_mut().zip(prefix) {
                    *a += b;
                }
                return out;
            }
        }
    }
    crate::lincheck::partial_fold_packed_z_best(
        c_lincheck,
        m,
        k_log,
        useful_bits,
        eq_outer.as_slice(),
    )
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn round1_c_inner_fold(
    prelude: Round1CPrelude,
    c_lincheck: &[u8],
    m: usize,
    k_log: usize,
    useful_bits: usize,
) -> Vec<F128> {
    let (useful_bits, roots) = crate::lincheck::stripe_fold_useful(c_lincheck, useful_bits);
    let mut out = crate::lincheck::partial_fold_packed_z_best(
        c_lincheck,
        m,
        k_log,
        useful_bits,
        &prelude.eq_outer,
    );
    if let Some(roots) = roots {
        (roots.expand)(&mut out);
    }
    out
}

/// Derive the exact legacy C round-one message and its existing RingSwitch
/// helper tensors from the lincheck stripe.  The stripe represents identity C
/// (`Cz = z`) in an outer-fold-friendly layout.  Folding it at the original
/// zerocheck `r_outer` yields a tiny length-`2^k_log` inner table; retaining
/// four inner coordinates from that table is algebraically identical to the
/// row-major 32-bank Fold4 drain.
#[allow(clippy::too_many_arguments)]
pub(crate) fn round1_c_fold4_from_lincheck_stripe(
    c_lincheck: &[u8],
    m: usize,
    k_log: usize,
    k_skip: usize,
    useful_bits: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
    prelude: Round1CPrelude,
    recover_identity_prefix: bool,
    recover_output_window: bool,
    recover_mixed_ones: bool,
) -> (Vec<F128>, Vec<F128>, Vec<F128>, Vec<F128>, Option<Vec<F128>>) {
    assert!(!(recover_output_window || recover_mixed_ones) || recover_identity_prefix);
    assert_eq!(k_skip, K_SKIP);
    assert!(
        k_log >= k_skip + 5,
        "Fold4 needs four retained tail coordinates"
    );
    assert_eq!(r.len(), m);
    assert_eq!(c_lincheck.len(), (1usize << m) / 8);

    let c_inner = round1_c_inner_fold(prelude, c_lincheck, m, k_log, useful_bits);
    // This runs only after the GPU result has landed or its failed prefix has
    // been repaired on CPU. The same complete C inner fold feeds both the
    // incumbent C/capture derivation and the omitted AB-region recovery.
    let recovered_ab = recover_identity_prefix.then(|| {
        let mut ab = round1_identity_prefix_ab_recovery(&c_inner, r, k_log, inv_table, recover_mixed_ones);
        if recover_output_window {
            add_round1_output_window_ab_recovery(&mut ab, &c_inner, r, inv_table);
        }
        ab
    });
    let inner_tail = &r[k_skip + 1..k_log];
    let fold4 = crate::pcs::ring_switch::s_hat_v_fold4_from_z_vec(&c_inner, inner_tail);

    // Fold only retained coordinates 2 and 3 to recover the incumbent
    // four-bank tensor (coordinates 0 and 1 remain bank selectors).
    let retained_hi_eq = build_eq(&inner_tail[2..4]);
    let n_packed = 1usize << crate::pcs::LOG_PACKING;
    let mut quad = vec![F128::ZERO; 4 * n_packed];
    for q in 0..4 {
        for e in 0..4 {
            let src = (e + 4 * q) * n_packed;
            let dst = e * n_packed;
            for packed in 0..n_packed {
                quad[dst + packed] += retained_hi_eq[q] * fold4[src + packed];
            }
        }
    }
    let s_hat_v_c = crate::pcs::ring_switch::collapse_s_hat_v_quad(&quad, &inner_tail[..2]);

    // RingSwitch leaves global bit k_skip as its 128-way prefix. Fold that
    // bit at the original C point to recover C's 64 S-domain evaluations.
    // The optimized round-one convention omits C_s; the common caller restores
    // it before placing the message on the transcript.
    let prefix = r[k_skip];
    let mut res_c_s = [F128::ZERO; ELL];
    let c_s_inv = c_s_inv_f128();
    for lane in 0..ELL {
        let naive = (F128::ONE + prefix) * s_hat_v_c[lane] + prefix * s_hat_v_c[ELL + lane];
        res_c_s[lane] = c_s_inv * naive;
    }
    let round1_c_opt = ntt_extend_f128_vec_ghash(&res_c_s, inv_table);
    (round1_c_opt, s_hat_v_c, quad, fold4, recovered_ab)
}

/// Kill switch for the round-two C capture (`FLOCK_NO_R2_C_CAPTURE`, any
/// value: round two folds and multiplies every live row, as before). Read once
/// per process.
///
/// At the ranked shape, round two's groups 0..4 (rows 0..16 of every 256-row
/// block, the identity prefix) and group 59 (rows 236..240, output words)
/// have b rows that are all ones and a rows equal to the C rows (C = A AND B).
/// Their round-two products are then the scaled a rows alone, and summed over
/// the blocks with the instance weights they are the same linear forms of
/// round one's completed C inner fold (`c_inner`, whose instance weights are
/// the same challenges). With this on, round one keeps those fifteen rows of
/// `c_inner` (odd and even rows 1..16 except rows 0, 4, 8, 12, and rows
/// 237..240), and round two folds only the even rows of these groups (their
/// anchors; the deltas are raw bytes), adds none of their products, and adds
/// their exact contributions to `G(1)`, `W0` and `W1` once from the kept rows.
/// Same field values, same transcript.
pub const ENV_NO_R2_C_CAPTURE: &str = "FLOCK_NO_R2_C_CAPTURE";

pub(crate) fn r2_c_capture_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os(ENV_NO_R2_C_CAPTURE).is_none());
    *ON
}

/// The `c_inner` rows round two takes (see [`ENV_NO_R2_C_CAPTURE`]), in order.
pub(crate) const R2_C_CAPTURE_ROWS: [usize; 15] = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 237, 238, 239];

/// This prove's kept rows (`R2_C_CAPTURE_ROWS.len() * 64` lanes), set by
/// round one's C fold and taken by round two of the same prove; cleared at
/// the start of every zerocheck.
static R2_C_CAPTURE: std::sync::Mutex<Option<Vec<F128>>> = std::sync::Mutex::new(None);

pub(crate) fn r2_c_capture_clear() {
    *R2_C_CAPTURE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

pub(crate) fn r2_c_capture_take() -> Option<Vec<F128>> {
    R2_C_CAPTURE.lock().unwrap_or_else(|e| e.into_inner()).take()
}

fn r2_c_capture_store(c_inner: &[F128]) {
    if c_inner.len() < 240 * ELL {
        return;
    }
    let mut rows = Vec::with_capacity(R2_C_CAPTURE_ROWS.len() * ELL);
    for t in R2_C_CAPTURE_ROWS {
        rows.extend_from_slice(&c_inner[ELL * t..ELL * (t + 1)]);
    }
    *R2_C_CAPTURE.lock().unwrap_or_else(|e| e.into_inner()) = Some(rows);
}

/// Fold8 sibling of [`round1_c_fold4_from_lincheck_stripe`]: same single
/// stripe fold, but six inner coordinates are retained (64 banks) for the
/// direct-fold8 PCS consumer. The wire outputs (`round1_c_opt`, canonical
/// `s_hat_v_c`, `quad`) are derived by collapsing the wider statistic and are
/// bitwise identical to the fold4 variant's — the extra two retained
/// coordinates only widen the exported tensor.
#[allow(clippy::too_many_arguments)]
pub(crate) fn round1_c_fold8_from_lincheck_stripe(
    c_lincheck: &[u8],
    m: usize,
    k_log: usize,
    k_skip: usize,
    useful_bits: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
    prelude: Round1CPrelude,
    recover_identity_prefix: bool,
    recover_output_window: bool,
    recover_mixed_ones: bool,
) -> (Vec<F128>, Vec<F128>, Vec<F128>, Vec<F128>, Option<Vec<F128>>) {
    assert!(!(recover_output_window || recover_mixed_ones) || recover_identity_prefix);
    assert_eq!(k_skip, K_SKIP);
    assert!(
        k_log >= k_skip + 7,
        "Fold8 needs six retained tail coordinates"
    );
    assert_eq!(r.len(), m);
    assert_eq!(c_lincheck.len(), (1usize << m) / 8);

    let c_inner = round1_c_inner_fold(prelude, c_lincheck, m, k_log, useful_bits);
    // Round-two C capture: only for the ranked producer whose omitted rows
    // (identity prefix, output window) the AB message also takes from C.
    if r2_c_capture_enabled() && recover_identity_prefix && recover_output_window && m == 32 {
        r2_c_capture_store(&c_inner);
    }
    let recovered_ab = recover_identity_prefix.then(|| {
        let mut ab = round1_identity_prefix_ab_recovery(&c_inner, r, k_log, inv_table, recover_mixed_ones);
        if recover_output_window {
            add_round1_output_window_ab_recovery(&mut ab, &c_inner, r, inv_table);
        }
        ab
    });
    let inner_tail = &r[k_skip + 1..k_log];
    let fold8 = crate::pcs::ring_switch::s_hat_v_fold8_from_z_vec(&c_inner, inner_tail);

    // Fold retained coordinates 2..6 to recover the incumbent four-bank
    // tensor (coordinates 0 and 1 remain bank selectors).
    let retained_hi_eq = build_eq(&inner_tail[2..6]);
    let n_packed = 1usize << crate::pcs::LOG_PACKING;
    let quad_len = 4 * n_packed;
    let mut quad = if crate::zerocheck::multilinear::zc_serial_opt_enabled() {
        let mut qbuf = crate::alloc_uninit_f128_vec(quad_len);
        crate::zerocheck::multilinear::xor_mul_f128_slice::<true>(
            &mut qbuf,
            &fold8[..quad_len],
            retained_hi_eq[0],
        );
        for q in 1..16 {
            let base = 4 * q * n_packed;
            crate::zerocheck::multilinear::xor_mul_f128_slice::<false>(
                &mut qbuf,
                &fold8[base..base + quad_len],
                retained_hi_eq[q],
            );
        }
        qbuf
    } else {
        let mut qbuf = vec![F128::ZERO; quad_len];
        for q in 0..16 {
            for e in 0..4 {
                let src = (e + 4 * q) * n_packed;
                let dst = e * n_packed;
                for packed in 0..n_packed {
                    qbuf[dst + packed] += retained_hi_eq[q] * fold8[src + packed];
                }
            }
        }
        qbuf
    };
    let s_hat_v_c = crate::pcs::ring_switch::collapse_s_hat_v_quad(&quad, &inner_tail[..2]);

    // RingSwitch leaves global bit k_skip as its 128-way prefix. Fold that
    // bit at the original C point to recover C's 64 S-domain evaluations.
    // The optimized round-one convention omits C_s; the common caller restores
    // it before placing the message on the transcript.
    let prefix = r[k_skip];
    let mut res_c_s = [F128::ZERO; ELL];
    let c_s_inv = c_s_inv_f128();
    for lane in 0..ELL {
        let naive = (F128::ONE + prefix) * s_hat_v_c[lane] + prefix * s_hat_v_c[ELL + lane];
        res_c_s[lane] = c_s_inv * naive;
    }
    let round1_c_opt = ntt_extend_f128_vec_ghash(&res_c_s, inv_table);
    (round1_c_opt, s_hat_v_c, quad, fold8, recovered_ab)
}

/// Recover the optimized-convention round-one AB contribution of the first
/// 1,024 bits in every 16,384-bit block and any certified mixed-row terms
/// from identity C's already-completed inner fold.
///
/// `t` is kept as the original eight-coordinate index: rows `0..16` have the
/// four high coordinates equal to zero, so `eq(r[6..14], t)` is the exact
/// medium/within-block weight. Dividing by C_s converts the C inner values to
/// the optimized AB convention before the existing S-to-Lambda extension.
fn round1_identity_prefix_ab_recovery(
    c_inner: &[F128],
    r: &[F128],
    k_log: usize,
    inv_table: &InvNttTableByteSingleGf8,
    mixed_ones: bool,
) -> Vec<F128> {
    assert_eq!(k_log, 14, "identity-prefix recovery fixes 16,384-bit blocks");
    assert!(c_inner.len() >= 1_024);
    assert!(r.len() >= k_log);
    let eq_inner = build_eq(&r[K_SKIP..k_log]);
    let mut recovered_s = [F128::ZERO; ELL];
    let mixed_rows: &[usize] = if mixed_ones { &ROUND1_MIXED_ONE_ROWS } else { &[] };
    let c_s_inv = c_s_inv_f128();
    if crate::zerocheck::multilinear::zc_serial_opt_enabled() {
        for (idx, t) in (0..16).chain(mixed_rows.iter().copied()).enumerate() {
            let weight = eq_inner[t];
            let src = &c_inner[ELL * t..ELL * (t + 1)];
            if idx == 0 {
                crate::zerocheck::multilinear::xor_mul_f128_slice::<true>(&mut recovered_s, src, weight);
            } else {
                crate::zerocheck::multilinear::xor_mul_f128_slice::<false>(&mut recovered_s, src, weight);
            }
        }
        crate::zerocheck::multilinear::scale_f128_slice_inplace(&mut recovered_s, c_s_inv);
    } else {
        for t in (0..16).chain(mixed_rows.iter().copied()) {
            let weight = eq_inner[t];
            for lane in 0..ELL {
                recovered_s[lane] += weight * c_inner[ELL * t + lane];
            }
        }
        for value in &mut recovered_s {
            *value *= c_s_inv;
        }
    }
    ntt_extend_f128_vec_ghash(&recovered_s, inv_table)
}

/// Window 30 has only row 240 live, with a fixed 49-bit B mask. Fixed B
/// makes its AB transform linear in A, so fold the compression dimension
/// first using identity C's completed inner table, then extend just once.
fn add_round1_output_window_ab_recovery(
    ab: &mut [F128],
    c_inner: &[F128],
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
) {
    const ROW: usize = 240;
    let weight = r[K_SKIP..14].iter().enumerate().fold(c_s_inv_f128(), |w, (bit, ri)| {
        w * if (ROW >> bit) & 1 == 1 { *ri } else { F128::ONE + *ri }
    });
    let mut s = [F128::ZERO; ELL];
    for lane in 0..ELL {
        s[lane] = weight * c_inner[ROW * ELL + lane];
    }
    let extended = ntt_extend_f128_vec_ghash(&s, inv_table);
    let mut beta = [F8::ZERO; ELL];
    inv_table.apply(&0x0001_ffff_ffff_ffffu64.to_le_bytes(), &mut beta);
    for lane in 0..ELL {
        ab[lane] += extended[lane] * phi8(beta[lane]);
    }
}

/// Pair-fused C job with the original 32-bank accumulator and one job per
/// `x_hi`. This isolates the benefit of halving field-table/state updates
/// from the q-local scheduling experiment below.
#[inline]
#[allow(clippy::too_many_arguments)]
fn process_one_x_hi_with_precomputed_ab_fold4_c_pair(
    x_hi: usize,
    big_lo_size: usize,
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    c_packed: &[u8],
    eq_hi_val: F128,
    c_fold4_pair_mask_tables: &[F128],
    timing_cpu_ns: Option<&[std::sync::atomic::AtomicU64; 3]>,
    partial_c: &mut [[F128; ELL]; N_C_FOLD4_BANKS],
) {
    partial_c.iter_mut().for_each(|bank| bank.fill(F128::ZERO));

    let n_lo = n_lo_and_inner - N_INNER;
    let t_c = timing_cpu_ns.map(|_| std::time::Instant::now());
    for pair in 0..big_lo_size.div_ceil(2) {
        let x_outer_lo_even = 2 * pair;
        let x_outer_lo_odd = x_outer_lo_even + 1;
        let x_outer_even = x_outer_lo_even | (x_hi << n_lo);
        let n_b_med_even = b_med_counts[x_outer_even & within_outer_mask] as usize;
        let n_b_med_odd = if x_outer_lo_odd < big_lo_size {
            let x_outer_odd = x_outer_lo_odd | (x_hi << n_lo);
            b_med_counts[x_outer_odd & within_outer_mask] as usize
        } else {
            0
        };
        if n_b_med_even == 0 && n_b_med_odd == 0 {
            continue;
        }

        let even_byte_base = ((x_outer_lo_even << N_INNER) | (x_hi << n_lo_and_inner)) * N_CHUNKS;
        let odd_byte_base = if x_outer_lo_odd < big_lo_size {
            ((x_outer_lo_odd << N_INNER) | (x_hi << n_lo_and_inner)) * N_CHUNKS
        } else {
            even_byte_base
        };
        let c_rows_even: &[u8; (1 << N_MEDIUM) * ELL] = (&c_packed
            [even_byte_base..even_byte_base + (1 << N_MEDIUM) * ELL])
            .try_into()
            .expect("sixteen 64-byte c rows per even x_outer_lo");
        let c_rows_odd: &[u8; (1 << N_MEDIUM) * ELL] = (&c_packed
            [odd_byte_base..odd_byte_base + (1 << N_MEDIUM) * ELL])
            .try_into()
            .expect("sixteen 64-byte c rows per odd x_outer_lo");
        let table: &[F128; C_FOLD4_PAIR_MASK_TABLE_STRIDE] = (&c_fold4_pair_mask_tables
            [pair * C_FOLD4_PAIR_MASK_TABLE_STRIDE..(pair + 1) * C_FOLD4_PAIR_MASK_TABLE_STRIDE])
            .try_into()
            .expect("one 256-entry Fold4 pair table");
        kernels::accumulate_c_fold4_pair_banks(
            c_rows_even,
            n_b_med_even,
            c_rows_odd,
            n_b_med_odd,
            table,
            partial_c,
        );
    }
    if let (Some(totals), Some(start)) = (timing_cpu_ns, t_c) {
        totals[1].fetch_add(
            start.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    let t_high = timing_cpu_ns.map(|_| std::time::Instant::now());
    for bank in partial_c {
        for value in bank {
            *value *= eq_hi_val;
        }
    }
    if let (Some(totals), Some(start)) = (timing_cpu_ns, t_high) {
        totals[2].fetch_add(
            start.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

/// Four-block follow-on to pair fusion. Two pair-table values are combined
/// before one 32-bank accumulator update, while retaining the same monolithic
/// per-x_hi scheduling and deterministic reduction shape.
#[inline]
#[allow(clippy::too_many_arguments)]
fn process_one_x_hi_with_precomputed_ab_fold4_c_four(
    x_hi: usize,
    big_lo_size: usize,
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    c_packed: &[u8],
    eq_hi_val: F128,
    c_fold4_pair_mask_tables: &[F128],
    timing_cpu_ns: Option<&[std::sync::atomic::AtomicU64; 3]>,
    partial_c: &mut [[F128; ELL]; N_C_FOLD4_BANKS],
) {
    assert!(big_lo_size >= 4 && big_lo_size % 4 == 0);
    partial_c.iter_mut().for_each(|bank| bank.fill(F128::ZERO));

    let n_lo = n_lo_and_inner - N_INNER;
    let t_c = timing_cpu_ns.map(|_| std::time::Instant::now());
    for quartet in 0..big_lo_size / 4 {
        let lo_base = 4 * quartet;
        let n_b_med: [usize; 4] = std::array::from_fn(|side| {
            let x_outer_lo = lo_base + side;
            let x_outer = x_outer_lo | (x_hi << n_lo);
            b_med_counts[x_outer & within_outer_mask] as usize
        });
        if n_b_med.into_iter().all(|count| count == 0) {
            continue;
        }

        let c_blocks: [&[u8; (1 << N_MEDIUM) * ELL]; 4] = std::array::from_fn(|side| {
            let x_outer_lo = lo_base + side;
            let byte_base = ((x_outer_lo << N_INNER) | (x_hi << n_lo_and_inner)) * N_CHUNKS;
            (&c_packed[byte_base..byte_base + (1 << N_MEDIUM) * ELL])
                .try_into()
                .expect("sixteen 64-byte c rows per x_outer_lo")
        });
        let pair_mask_tables: [&[F128; C_FOLD4_PAIR_MASK_TABLE_STRIDE]; 2] =
            std::array::from_fn(|pair_in_quartet| {
                let pair = 2 * quartet + pair_in_quartet;
                (&c_fold4_pair_mask_tables[pair * C_FOLD4_PAIR_MASK_TABLE_STRIDE
                    ..(pair + 1) * C_FOLD4_PAIR_MASK_TABLE_STRIDE])
                    .try_into()
                    .expect("one 256-entry Fold4 pair table")
            });
        kernels::accumulate_c_fold4_four_banks(c_blocks, n_b_med, pair_mask_tables, partial_c);
    }
    if let (Some(totals), Some(start)) = (timing_cpu_ns, t_c) {
        totals[1].fetch_add(
            start.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    let t_high = timing_cpu_ns.map(|_| std::time::Instant::now());
    for bank in partial_c {
        for value in bank {
            *value *= eq_hi_val;
        }
    }
    if let (Some(totals), Some(start)) = (timing_cpu_ns, t_high) {
        totals[2].fetch_add(
            start.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

/// One q-local paired C job.  Adjacent `x_outer_lo` blocks are drained
/// together through a 256-entry table, halving field-table and accumulator
/// updates.  Four independent jobs cover q=0..3, each with an 8 KiB live
/// accumulator and only the four witness rows belonging to its q group.
#[inline]
#[allow(clippy::too_many_arguments)]
fn process_one_x_hi_with_precomputed_ab_fold4_c_q_pair(
    x_hi: usize,
    q: usize,
    big_lo_size: usize,
    n_lo_and_inner: usize,
    within_outer_mask: usize,
    b_med_counts: &[u8],
    c_packed: &[u8],
    eq_hi_val: F128,
    c_fold4_pair_mask_tables: &[F128],
    timing_cpu_ns: Option<&[std::sync::atomic::AtomicU64; 3]>,
    partial_c: &mut [[F128; ELL]; N_C_BANKS],
) {
    debug_assert!(q < N_C_FOLD4_GROUPS);
    partial_c.iter_mut().for_each(|bank| bank.fill(F128::ZERO));

    let n_lo = n_lo_and_inner - N_INNER;
    let t_c = timing_cpu_ns.map(|_| std::time::Instant::now());
    for pair in 0..big_lo_size.div_ceil(2) {
        let x_outer_lo_even = 2 * pair;
        let x_outer_lo_odd = x_outer_lo_even + 1;
        let x_outer_even = x_outer_lo_even | (x_hi << n_lo);
        let n_b_med_even = b_med_counts[x_outer_even & within_outer_mask] as usize;
        let n_b_med_odd = if x_outer_lo_odd < big_lo_size {
            let x_outer_odd = x_outer_lo_odd | (x_hi << n_lo);
            b_med_counts[x_outer_odd & within_outer_mask] as usize
        } else {
            0
        };
        if n_b_med_even == 0 && n_b_med_odd == 0 {
            continue;
        }

        let even_byte_base = ((x_outer_lo_even << N_INNER) | (x_hi << n_lo_and_inner)) * N_CHUNKS;
        let odd_byte_base = if x_outer_lo_odd < big_lo_size {
            ((x_outer_lo_odd << N_INNER) | (x_hi << n_lo_and_inner)) * N_CHUNKS
        } else {
            // The paired kernel is told the odd block has zero live rows, so
            // aliasing the even in-bounds block here is semantically inert.
            even_byte_base
        };
        let c_rows_even: &[u8; (1 << N_MEDIUM) * ELL] = (&c_packed
            [even_byte_base..even_byte_base + (1 << N_MEDIUM) * ELL])
            .try_into()
            .expect("sixteen 64-byte c rows per even x_outer_lo");
        let c_rows_odd: &[u8; (1 << N_MEDIUM) * ELL] = (&c_packed
            [odd_byte_base..odd_byte_base + (1 << N_MEDIUM) * ELL])
            .try_into()
            .expect("sixteen 64-byte c rows per odd x_outer_lo");
        let table: &[F128; C_FOLD4_PAIR_MASK_TABLE_STRIDE] = (&c_fold4_pair_mask_tables
            [pair * C_FOLD4_PAIR_MASK_TABLE_STRIDE..(pair + 1) * C_FOLD4_PAIR_MASK_TABLE_STRIDE])
            .try_into()
            .expect("one 256-entry Fold4 pair table");
        kernels::accumulate_c_fold4_q_pair_banks(
            c_rows_even,
            n_b_med_even,
            c_rows_odd,
            n_b_med_odd,
            q,
            table,
            partial_c,
        );
    }
    if let (Some(totals), Some(start)) = (timing_cpu_ns, t_c) {
        totals[1].fetch_add(
            start.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    let t_high = timing_cpu_ns.map(|_| std::time::Instant::now());
    for bank in partial_c {
        for value in bank {
            *value *= eq_hi_val;
        }
    }
    if let (Some(totals), Some(start)) = (timing_cpu_ns, t_high) {
        totals[2].fetch_add(
            start.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

/// Build the `b_med_counts` table from a [`PaddingSpec`] for use by
/// [`process_one_x_hi`].
///
/// Returns `(within_outer_mask, b_med_counts)`:
///   - `within_outer_mask` masks `x_outer` to the bits identifying the
///     within-block window.
///   - `b_med_counts[w]` is how many of the 16 b_med 512-bit sub-windows of
///     window `w` we should process. Entries past the useful prefix are 0
///     (full skip) — kernels just `continue` past those x_outer_lo iterations.
fn build_b_med_counts(padding: &PaddingSpec) -> (usize, Vec<u8>) {
    const STRIDE: usize = 1 << (K_SKIP + N_INNER); // 8192 bits per within-window
    const B_MED_WINDOW: usize = 1 << (K_SKIP + 3); // 512 bits per b_med
    const N_B_MED_MAX: usize = 1 << N_MEDIUM;

    // For k_log < K_SKIP + N_INNER (= 13) the within-window granularity is
    // coarser than the block itself — skipping at this granularity would be
    // incorrect, so we fall back to "no skip". All hash modules use
    // k_log ∈ {14, 15, 16}.
    if padding.k_log < K_SKIP + N_INNER {
        return (0, vec![N_B_MED_MAX as u8]);
    }
    let within_outer_bits = padding.k_log - K_SKIP - N_INNER;
    let within_outer_count = 1usize << within_outer_bits;
    let within_outer_mask = within_outer_count - 1;
    let useful = padding.useful_bits_per_block;
    let counts: Vec<u8> = (0..within_outer_count)
        .map(|w| {
            let block_start = w * STRIDE;
            if block_start >= useful {
                0u8
            } else {
                let bits_left = useful - block_start;
                let processed = bits_left.div_ceil(B_MED_WINDOW);
                processed.min(N_B_MED_MAX) as u8
            }
        })
        .collect();
    (within_outer_mask, counts)
}

/// Packed-input variant of [`round1_shift_reduce_extract_c`]. **Parallel by
/// default** via rayon — the outer x_hi loop is distributed across workers,
/// each with its own scratch + local accumulator. Reduction is a per-lane
/// F128 XOR across workers (commutative + associative).
///
/// To run single-threaded for debugging, set `RAYON_NUM_THREADS=1`.
pub fn round1_shift_reduce_extract_c_packed(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
) -> (Vec<F128>, Vec<F128>) {
    round1_shift_reduce_extract_c_packed_padded(
        a_packed,
        b_packed,
        c_packed,
        m,
        k_skip,
        r,
        inv_table,
        &PaddingSpec::dense(m),
    )
}

/// Padding-aware variant of [`round1_shift_reduce_extract_c_packed`]. Skips
/// 512-bit b_med sub-windows that fall entirely in the zero padding of every
/// witness block per `padding`. Output is byte-identical to the dense path
/// when the padding bits are honestly zero.
pub fn round1_shift_reduce_extract_c_packed_padded(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
) -> (Vec<F128>, Vec<F128>) {
    use rayon::prelude::*;

    assert_eq!(k_skip, K_SKIP, "optimized variant is k_skip=6 only");
    assert!(
        m >= k_skip + N_INNER,
        "m must be ≥ k_skip + N_INNER ({}) for the shift_reduce optimization",
        k_skip + N_INNER
    );
    let total_bytes = (1usize << m) / 8;
    assert_eq!(a_packed.len(), total_bytes);
    assert_eq!(b_packed.len(), total_bytes);
    assert_eq!(c_packed.len(), total_bytes);
    assert_eq!(r.len(), m);
    assert_eq!(inv_table.k, k_skip);

    let eq = SplitEqGhash::new(&r[k_skip + N_INNER..]);
    let big_lo_size = 1usize << eq.n_lo;
    let hi_size = 1usize << eq.n_hi;
    let n_lo_and_inner = eq.n_lo + N_INNER;

    let d_inv_val = d_inv();
    let eq_lo_scaled: Vec<F128> = eq.lo.iter().map(|v| *v * d_inv_val).collect();
    let convert = convert_table();
    let eq_hi = &eq.hi;

    let (within_outer_mask, b_med_counts) = build_b_med_counts(padding);

    // Parallel fold: each worker accumulates a subset of x_hi values into its
    // own WorkerState. Reduce step combines the per-worker `local_res_*` by
    // per-lane F128 XOR.
    let (res_ab, res_c_s) = (0..hi_size)
        .into_par_iter()
        .fold(WorkerState::new, |mut state, x_hi| {
            let eq_hi_val = eq_hi[x_hi];
            process_one_x_hi(
                x_hi,
                big_lo_size,
                n_lo_and_inner,
                within_outer_mask,
                &b_med_counts,
                a_packed,
                b_packed,
                c_packed,
                inv_table,
                &eq_lo_scaled,
                eq_hi_val,
                convert,
                &mut state,
            );
            state
        })
        .map(|s| (s.local_res_ab, s.local_res_c_s))
        .reduce(
            || ([F128::ZERO; ELL], [F128::ZERO; ELL]),
            |(mut ab1, mut c1), (ab2, c2)| {
                for i in 0..ELL {
                    ab1[i] += ab2[i];
                    c1[i] += c2[i];
                }
                (ab1, c1)
            },
        );

    let res_c_lifted = ntt_extend_f128_vec_ghash(&res_c_s, inv_table);
    (res_ab.to_vec(), res_c_lifted)
}

/// Reduce the eight α-free C banks into everything downstream needs.
///
/// Returns `(res_c_s, s_hat_v_c, quad_c)`:
/// * `res_c_s` — the wire accumulator, `Σ_K α^K · bank_K`. Bank `K` was
///   accumulated α-free, so re-applying `α^K` reproduces exactly what the
///   incumbent single/two-bank convert-table fold accumulated.
/// * `s_hat_v_c` — canonical length-128 form, `C_2 · α^{-b_3[0]} · Σ_{K ≡
///   b_3[0] (mod 2)} α^K · bank_K`, i.e. the incumbent post-scaling applied to
///   the parity-class sums.
/// * `quad_c` — the length-512 four-bank sufficient statistic,
///   `quad_c[e·128 + 64·b_3[0] + lane] = bank_{b_3[0] + 2e}[lane]`. **α-free
///   and `C_2`-free**: both constants are `low_eq`'s, and `low_eq` is
///   re-applied downstream (`collapse_s_hat_v_quad` on intake and
///   `build_direct_fold2_table` at materialize time).
///
/// `collapse_s_hat_v_quad(quad_c, [φ₈(0x53), φ₈(0xB5)]) == s_hat_v_c` by
/// construction: `low_eq[e] = C_2 · α^{2e}`, so the collapse re-weights bank
/// `2e + b_3[0]` by `C_2 · α^{2e}` and the two forms differ only by the shared
/// `α^{-b_3[0]}`. Asserted by `quad_collapses_to_wire_s_hat_v_c`.
fn finish_c_banks(banks: &[[F128; ELL]; N_C_BANKS]) -> ([F128; ELL], Vec<F128>, Vec<F128>) {
    let alpha = phi8(F8(0x02));
    let mut alpha_pow = [F128::ONE; N_C_BANKS];
    for k in 1..N_C_BANKS {
        alpha_pow[k] = alpha_pow[k - 1] * alpha;
    }

    let mut res_c_s_0 = [F128::ZERO; ELL];
    let mut res_c_s_1 = [F128::ZERO; ELL];
    for (k, bank) in banks.iter().enumerate() {
        let weight = alpha_pow[k];
        let target = if k & 1 == 0 {
            &mut res_c_s_0
        } else {
            &mut res_c_s_1
        };
        for lane in 0..ELL {
            target[lane] += weight * bank[lane];
        }
    }

    let mut res_c_s = [F128::ZERO; ELL];
    for lane in 0..ELL {
        res_c_s[lane] = res_c_s_0[lane] + res_c_s_1[lane];
    }

    let c_2 = c_2_small_f128();
    let c_2_alpha_inv = c_2 * alpha_inv_f128();
    let mut s_hat_v_c = vec![F128::ZERO; 2 * ELL];
    for lane in 0..ELL {
        s_hat_v_c[lane] = c_2 * res_c_s_0[lane];
        s_hat_v_c[ELL + lane] = c_2_alpha_inv * res_c_s_1[lane];
    }

    let mut quad_c = vec![F128::ZERO; 4 * 2 * ELL];
    for e in 0..4 {
        for b_0 in 0..2 {
            let base = e * 2 * ELL + b_0 * ELL;
            quad_c[base..base + ELL].copy_from_slice(&banks[b_0 + 2 * e]);
        }
    }

    (res_c_s, s_hat_v_c, quad_c)
}

/// Finish the retained-medium Fold4 statistic while preserving the incumbent
/// outputs.  `fold4_c` is bank-major in the exact order consumed by the PCS:
///
/// ```text
/// low = e_small + 4*q_medium
/// fold4_c[low * 128 + b_prefix * 64 + lane]
///     = banks[q_medium][b_prefix + 2*e_small][lane].
/// ```
///
/// It is alpha-free and carries neither C_2 nor the low-medium eq weights;
/// all four retained suffix weights are re-applied by the direct-fold4
/// consumer.  Collapsing there with `build_eq(suffix[..4])` therefore gives
/// the same canonical `s_hat_v_c` returned here.
fn finish_c_fold4_banks(
    banks: &[[F128; ELL]; N_C_FOLD4_BANKS],
) -> ([F128; ELL], Vec<F128>, Vec<F128>, Vec<F128>) {
    let collapsed = collapse_c_fold4_banks(banks);
    let (res_c_s, s_hat_v_c, quad_c) = finish_c_banks(&collapsed);

    let n_packed = 2 * ELL;
    let mut fold4_c = vec![F128::ZERO; 16 * n_packed];
    for q in 0..N_C_FOLD4_GROUPS {
        for e in 0..4 {
            let low = e + 4 * q;
            for b_prefix in 0..2 {
                let dst = low * n_packed + b_prefix * ELL;
                let k = b_prefix + 2 * e;
                fold4_c[dst..dst + ELL].copy_from_slice(&banks[q * N_C_BANKS + k]);
            }
        }
    }

    (res_c_s, s_hat_v_c, quad_c, fold4_c)
}

/// Same as [`round1_shift_reduce_extract_c_packed_padded`] but **also returns
/// `s_hat_v_c`** — the length-128 vector ring-switch would otherwise produce
/// via `fold_1b_rows` for the c-claim's PCS opening at suffix `r[k_skip+1..m]`.
///
/// The wire output `(res_ab, res_c_lifted)` is byte-identical to
/// [`round1_shift_reduce_extract_c_packed_padded`] — same eq weights, same
/// `C_s` drop convention. `s_hat_v_c` is returned in **canonical form**
/// (matches `fold_1b_rows`), with the residual `C_2` and `α⁻¹` scaling
/// applied internally so the caller can feed it straight into
/// `pcs::ring_switch::prove_batched_padded_with_precomputed`.
///
/// Also returns `quad_c`, the length-512 α-free four-bank sufficient statistic
/// for the same claim — see [`finish_c_banks`]. Both are produced from the same
/// eight banks, so shipping either costs the same sweep.
pub fn round1_shift_reduce_extract_c_packed_padded_with_s_hat_v_quad(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
) -> (Vec<F128>, Vec<F128>, Vec<F128>, Vec<F128>) {
    use rayon::prelude::*;

    assert_eq!(k_skip, K_SKIP, "optimized variant is k_skip=6 only");
    assert!(
        m >= k_skip + N_INNER,
        "m must be ≥ k_skip + N_INNER ({}) for the shift_reduce optimization",
        k_skip + N_INNER
    );
    let total_bytes = (1usize << m) / 8;
    assert_eq!(a_packed.len(), total_bytes);
    assert_eq!(b_packed.len(), total_bytes);
    assert_eq!(c_packed.len(), total_bytes);
    assert_eq!(r.len(), m);
    assert_eq!(inv_table.k, k_skip);

    let eq = SplitEqGhash::new(&r[k_skip + N_INNER..]);
    let big_lo_size = 1usize << eq.n_lo;
    let hi_size = 1usize << eq.n_hi;
    let n_lo_and_inner = eq.n_lo + N_INNER;

    let d_inv_val = d_inv();
    let eq_lo_scaled: Vec<F128> = eq.lo.iter().map(|v| *v * d_inv_val).collect();
    let convert = convert_table();
    let mask_tables = build_c_mask_tables(&eq_lo_scaled);
    let eq_hi = &eq.hi;

    let (within_outer_mask, b_med_counts) = build_b_med_counts(padding);

    let (res_ab, banks) = (0..hi_size)
        .into_par_iter()
        .fold(WorkerStateWithSHatV::new, |mut state, x_hi| {
            let eq_hi_val = eq_hi[x_hi];
            process_one_x_hi_with_s_hat_v(
                x_hi,
                big_lo_size,
                n_lo_and_inner,
                within_outer_mask,
                &b_med_counts,
                a_packed,
                b_packed,
                c_packed,
                inv_table,
                &eq_lo_scaled,
                eq_hi_val,
                convert,
                &mask_tables,
                &mut state,
            );
            state
        })
        .map(|s| (s.local_res_ab, s.local_res_c_s))
        .reduce(
            || ([F128::ZERO; ELL], [[F128::ZERO; ELL]; N_C_BANKS]),
            |(mut ab1, mut c1), (ab2, c2)| {
                for i in 0..ELL {
                    ab1[i] += ab2[i];
                }
                for (left, right) in c1.iter_mut().zip(c2) {
                    for i in 0..ELL {
                        left[i] += right[i];
                    }
                }
                (ab1, c1)
            },
        );

    crate::scratch::give_f128(mask_tables);
    let (res_c_s, s_hat_v_c, quad_c) = finish_c_banks(&banks);
    let res_c_lifted = ntt_extend_f128_vec_ghash(&res_c_s, inv_table);

    (res_ab.to_vec(), res_c_lifted, s_hat_v_c, quad_c)
}

/// [`round1_shift_reduce_extract_c_packed_padded_with_s_hat_v_quad`] without the
/// quad. Retained as the stable three-output entry point for the round-1
/// benchmarks.
pub fn round1_shift_reduce_extract_c_packed_padded_with_s_hat_v(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
) -> (Vec<F128>, Vec<F128>, Vec<F128>) {
    let (res_ab, res_c_lifted, s_hat_v_c, _quad_c) =
        round1_shift_reduce_extract_c_packed_padded_with_s_hat_v_quad(
            a_packed, b_packed, c_packed, m, k_skip, r, inv_table, padding,
        );
    (res_ab, res_c_lifted, s_hat_v_c)
}

/// Challenge-weighted completion of round 1 using AB blocks returned by
/// [`precompute_round1_ab_inner_packed_padded`]. This is byte-identical to
/// [`round1_shift_reduce_extract_c_packed_padded_with_s_hat_v_quad`], while
/// keeping the original A and B packed buffers available for zerocheck round 2.
pub fn round1_shift_reduce_extract_c_packed_padded_with_precomputed_ab(
    ab_inner: &Round1AbInner,
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
) -> (Vec<F128>, Vec<F128>, Vec<F128>, Vec<F128>) {
    ab_inner.assert_complete("combined round-one AB/C completion");
    assert_eq!(k_skip, K_SKIP, "optimized variant is k_skip=6 only");
    assert!(
        m >= k_skip + N_INNER,
        "m must be ≥ k_skip + N_INNER ({}) for the shift_reduce optimization",
        k_skip + N_INNER
    );
    let total_bytes = (1usize << m) / 8;
    assert_eq!(ab_inner.len_bytes(), total_bytes);
    assert_eq!(c_packed.len(), total_bytes);
    assert_eq!(r.len(), m);
    assert_eq!(inv_table.k, k_skip);

    let eq = SplitEqGhash::new(&r[k_skip + N_INNER..]);
    let big_lo_size = 1usize << eq.n_lo;
    let hi_size = 1usize << eq.n_hi;
    let n_lo_and_inner = eq.n_lo + N_INNER;

    let d_inv_val = d_inv();
    let eq_lo_scaled: Vec<F128> = eq.lo.iter().map(|v| *v * d_inv_val).collect();
    let convert = convert_table();
    let mask_tables = build_c_mask_tables(&eq_lo_scaled);
    let eq_hi = &eq.hi;
    let (within_outer_mask, b_med_counts) = build_b_med_counts(padding);
    let ab_inner_bytes = ab_inner.as_bytes();
    let split_ab_c = crate::env_once_sweep!(std::env::var_os("FLOCK_NO_ZC_SPLIT_AB_C").is_none());
    let direct_ab_rows = crate::env_once_sweep!(std::env::var_os("FLOCK_NO_ZC_DIRECT_AB_ROWS").is_none());
    let c_drain4 = crate::env_once_sweep!(std::env::var_os("FLOCK_NO_ZC_C_DRAIN4").is_none());

    // The challenge-independent AB transform finishes while the commitment is
    // still running. Its challenge-weighted completion is therefore a live
    // prover phase, and each x_hi is independent. Drain those chunks through
    // the shared P/E-core queue without changing the hot conversion kernel.
    // A fixed per-index partial keeps the nondeterministic claim order out of
    // the output; the final operation is XOR, so serial reduction is exact.
    let mut partials: Vec<([F128; ELL], [[F128; ELL]; N_C_BANKS])> =
        vec![([F128::ZERO; ELL], [[F128::ZERO; ELL]; N_C_BANKS]); hi_size];
    let partials_base = crate::epool::SyncPtr(partials.as_mut_ptr());
    crate::epool::run_hetero_chunks(hi_size, |x_hi| {
        let mut state = WorkerStateWithSHatV::new();
        process_one_x_hi_with_precomputed_ab(
            x_hi,
            big_lo_size,
            n_lo_and_inner,
            within_outer_mask,
            &b_med_counts,
            ab_inner_bytes,
            c_packed,
            &eq_lo_scaled,
            eq_hi[x_hi],
            convert,
            &mask_tables,
            split_ab_c,
            direct_ab_rows,
            c_drain4,
            &mut state,
        );
        // SAFETY: the queue hands out each x_hi exactly once, so this task is
        // the exclusive owner of partials[x_hi]. The queue's completion join
        // publishes every write before the reduction below reads the vector.
        unsafe {
            *partials_base.ptr().add(x_hi) = (state.local_res_ab, state.local_res_c_s);
        }
    });
    let (res_ab, banks) = partials.into_iter().fold(
        ([F128::ZERO; ELL], [[F128::ZERO; ELL]; N_C_BANKS]),
        |(mut ab1, mut c1), (ab2, c2)| {
            for i in 0..ELL {
                ab1[i] += ab2[i];
            }
            for (left, right) in c1.iter_mut().zip(c2) {
                for i in 0..ELL {
                    left[i] += right[i];
                }
            }
            (ab1, c1)
        },
    );

    crate::scratch::give_f128(mask_tables);
    let (res_c_s, s_hat_v_c, quad_c) = finish_c_banks(&banks);
    let res_c_lifted = ntt_extend_f128_vec_ghash(&res_c_s, inv_table);

    (res_ab.to_vec(), res_c_lifted, s_hat_v_c, quad_c)
}

/// Resolve the Fold4-only lo/hi split tuning seam. Invalid values fail loudly:
/// silently accepting a typo would make component profiles incomparable.
fn fold4_n_hi_from_env() -> usize {
    match std::env::var_os("FLOCK_EXPERIMENTAL_FOLD4_N_HI") {
        None => 7,
        Some(value) => match value.to_str() {
            Some("5") => 5,
            Some("6") => 6,
            Some("7") => 7,
            _ => panic!("FLOCK_EXPERIMENTAL_FOLD4_N_HI must be exactly 5, 6, or 7"),
        },
    }
}

/// Second-stage producer A/B seam. Pair fusion stays active on both arms;
/// exact `=1` additionally partitions each 32-bank C job into four q-local
/// 8-bank jobs. Other values retain the monolithic 128-job schedule.
fn fold4_q_partition_from_value(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

fn fold4_q_partition_from_env() -> bool {
    let value = std::env::var_os("FLOCK_EXPERIMENTAL_FOLD4_Q_PARTITION");
    fold4_q_partition_from_value(value.as_deref())
}

/// Monolithic producer follow-on. By default, fuse four adjacent low slots
/// into two pair-table loads and one accumulator update. Any value for the
/// emergency kill switch restores the two-block pair-fused drain.
fn fold4_pair4_from_kill_value(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none()
}

fn fold4_pair4_from_env() -> bool {
    let value = std::env::var_os("FLOCK_NO_OPEN_DIRECT_FOLD4_PAIR4");
    fold4_pair4_from_kill_value(value.as_deref())
}

/// Experimental direct-fold4 counterpart of
/// [`round1_shift_reduce_extract_c_packed_padded_with_precomputed_ab`].
/// Besides the incumbent four outputs it returns C's raw 16x128 retained-bank
/// tensor for the PCS direct-fold4 consumer.  Callers must gate this entry
/// behind [`crate::pcs::ranked_direct_fold4_enabled`]; it is a separate symbol
/// so the kill switch can restore the previous path instruction-for-instruction.
pub fn round1_shift_reduce_extract_c_packed_padded_with_precomputed_ab_fold4(
    ab_inner: &Round1AbInner,
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
) -> (Vec<F128>, Vec<F128>, Vec<F128>, Vec<F128>, Vec<F128>) {
    round1_shift_reduce_extract_c_packed_padded_with_precomputed_ab_fold4_n_hi(
        ab_inner,
        c_packed,
        m,
        k_skip,
        r,
        inv_table,
        padding,
        fold4_n_hi_from_env(),
        fold4_q_partition_from_env(),
        fold4_pair4_from_env(),
    )
}

#[allow(clippy::too_many_arguments)]
fn round1_shift_reduce_extract_c_packed_padded_with_precomputed_ab_fold4_n_hi(
    ab_inner: &Round1AbInner,
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
    padding: &PaddingSpec,
    fold4_n_hi: usize,
    q_partition: bool,
    pair4: bool,
) -> (Vec<F128>, Vec<F128>, Vec<F128>, Vec<F128>, Vec<F128>) {
    ab_inner.assert_complete("combined round-one Fold4 AB/C completion");
    let profile =
        std::env::var_os("FLOCK_FOLD4_TIMING").as_deref() == Some(std::ffi::OsStr::new("1"));
    let t_total = std::time::Instant::now();
    assert!((5..=7).contains(&fold4_n_hi));
    assert!(
        !(q_partition && pair4),
        "FLOCK_EXPERIMENTAL_FOLD4_Q_PARTITION and default pair4 are mutually exclusive; set FLOCK_NO_OPEN_DIRECT_FOLD4_PAIR4"
    );
    assert_eq!(k_skip, K_SKIP, "optimized variant is k_skip=6 only");
    assert!(
        m >= k_skip + N_INNER,
        "m must be >= k_skip + N_INNER ({}) for the shift_reduce optimization",
        k_skip + N_INNER
    );
    let total_bytes = (1usize << m) / 8;
    assert_eq!(ab_inner.len_bytes(), total_bytes);
    assert_eq!(c_packed.len(), total_bytes);
    assert_eq!(r.len(), m);
    assert_eq!(inv_table.k, k_skip);

    // The 32-bank high fold is four times wider than the incumbent C fold.
    // Keep only seven coordinates in the high factor: ranked work still has
    // 128 independently scheduled chunks, while the final high scaling and
    // deterministic partial storage shrink 4x versus the global n_hi=9 split
    // (262,144 rather than 1,048,576 C-bank field mul-adds at the ranked
    // shape). The low table remains small because Fold4 uses only 16 entries
    // per x_outer_lo.
    let t_eq_setup = std::time::Instant::now();
    let eq = SplitEqGhash::with_n_hi(&r[k_skip + N_INNER..], fold4_n_hi);
    let big_lo_size = 1usize << eq.n_lo;
    let hi_size = 1usize << eq.n_hi;
    let n_lo_and_inner = eq.n_lo + N_INNER;

    // AB still folds all four medium coordinates. C retains the low two and
    // therefore absorbs only D_hi^-1; the local collapse oracle proves that
    // re-applying the omitted low eq produces the incumbent D^-1 result.
    let eq_lo_scaled: Vec<F128> = eq.lo.iter().map(|v| *v * d_inv()).collect();
    let eq_lo_hi_scaled: Vec<F128> = eq.lo.iter().map(|v| *v * d_hi_inv()).collect();
    let convert = convert_table();
    let eq_setup_ms = t_eq_setup.elapsed().as_secs_f64() * 1e3;
    let t_c_table = std::time::Instant::now();
    let c_fold4_pair_mask_tables = build_c_fold4_pair_mask_tables(&eq_lo_hi_scaled);
    let c_table_ms = t_c_table.elapsed().as_secs_f64() * 1e3;
    let eq_hi = &eq.hi;
    let (within_outer_mask, b_med_counts) = build_b_med_counts(padding);
    let ab_inner_bytes = ab_inner.as_bytes();

    let timing_cpu_ns: [std::sync::atomic::AtomicU64; 3] =
        std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0));
    let timing_cpu_ns_ref = profile.then_some(&timing_cpu_ns);
    let (res_ab, banks, queue_jobs, queue_ms, reduce_ms) = if q_partition {
        type Fold4QPartial = Box<[[F128; ELL]; N_C_BANKS]>;
        // Five interleaved jobs per x_hi keep AB single-pass while giving C
        // four q-local 8 KiB working sets. Indexed slots preserve deterministic
        // x_hi-major reduction regardless of epool completion order.
        let mut ab_partials: Vec<Option<[F128; ELL]>> =
            std::iter::repeat_with(|| None).take(hi_size).collect();
        let mut c_partials: Vec<Option<Fold4QPartial>> = std::iter::repeat_with(|| None)
            .take(hi_size * N_C_FOLD4_GROUPS)
            .collect();
        let ab_partials_base = crate::epool::SyncPtr(ab_partials.as_mut_ptr());
        let c_partials_base = crate::epool::SyncPtr(c_partials.as_mut_ptr());
        let queue_jobs = hi_size * (1 + N_C_FOLD4_GROUPS);
        let t_queue = std::time::Instant::now();
        crate::epool::run_hetero_chunks(queue_jobs, |job| {
            // Put all AB jobs first so a heterogeneous pool cannot leave a
            // lone heavy AB job as the final E-core tail. The remaining tail
            // consists entirely of uniform q-local C jobs.
            if job < hi_size {
                let x_hi = job;
                let mut partial_ab = [F128::ZERO; ELL];
                process_one_x_hi_with_precomputed_ab_fold4_ab(
                    x_hi,
                    big_lo_size,
                    n_lo_and_inner,
                    within_outer_mask,
                    &b_med_counts,
                    ab_inner_bytes,
                    ab_inner.representation,
                    &eq_lo_scaled,
                    eq_hi[x_hi],
                    convert,
                    timing_cpu_ns_ref,
                    &mut partial_ab,
                );
                // SAFETY: one AB subjob owns each x_hi slot.
                unsafe {
                    *ab_partials_base.clone().ptr().add(x_hi) = Some(partial_ab);
                }
            } else {
                let c_job = job - hi_size;
                let x_hi = c_job / N_C_FOLD4_GROUPS;
                let q = c_job % N_C_FOLD4_GROUPS;
                let mut partial_c = zero_c_fold4_q_banks();
                process_one_x_hi_with_precomputed_ab_fold4_c_q_pair(
                    x_hi,
                    q,
                    big_lo_size,
                    n_lo_and_inner,
                    within_outer_mask,
                    &b_med_counts,
                    c_packed,
                    eq_hi[x_hi],
                    &c_fold4_pair_mask_tables,
                    timing_cpu_ns_ref,
                    &mut partial_c,
                );
                let c_index = x_hi * N_C_FOLD4_GROUPS + q;
                // SAFETY: each (x_hi,q) subjob owns one C slot.
                unsafe {
                    *c_partials_base.clone().ptr().add(c_index) = Some(partial_c);
                }
            }
        });
        let queue_ms = t_queue.elapsed().as_secs_f64() * 1e3;

        let t_reduce = std::time::Instant::now();
        let res_ab = ab_partials.into_iter().map(Option::unwrap).fold(
            [F128::ZERO; ELL],
            |mut left, right| {
                for lane in 0..ELL {
                    left[lane] += right[lane];
                }
                left
            },
        );
        let mut banks = zero_c_fold4_banks();
        for (c_index, partial) in c_partials.into_iter().map(Option::unwrap).enumerate() {
            let q = c_index % N_C_FOLD4_GROUPS;
            for (k, right) in partial.iter().enumerate() {
                let left = &mut banks[q * N_C_BANKS + k];
                for lane in 0..ELL {
                    left[lane] += right[lane];
                }
            }
        }
        let reduce_ms = t_reduce.elapsed().as_secs_f64() * 1e3;
        (res_ab, banks, queue_jobs, queue_ms, reduce_ms)
    } else {
        type Fold4Partial = ([F128; ELL], Box<[[F128; ELL]; N_C_FOLD4_BANKS]>);
        let mut partials: Vec<Option<Fold4Partial>> =
            std::iter::repeat_with(|| None).take(hi_size).collect();
        let partials_base = crate::epool::SyncPtr(partials.as_mut_ptr());
        let t_queue = std::time::Instant::now();
        crate::epool::run_hetero_chunks(hi_size, |x_hi| {
            let mut partial_ab = [F128::ZERO; ELL];
            process_one_x_hi_with_precomputed_ab_fold4_ab(
                x_hi,
                big_lo_size,
                n_lo_and_inner,
                within_outer_mask,
                &b_med_counts,
                ab_inner_bytes,
                ab_inner.representation,
                &eq_lo_scaled,
                eq_hi[x_hi],
                convert,
                timing_cpu_ns_ref,
                &mut partial_ab,
            );
            let mut partial_c = zero_c_fold4_banks();
            if pair4 && big_lo_size >= 4 {
                process_one_x_hi_with_precomputed_ab_fold4_c_four(
                    x_hi,
                    big_lo_size,
                    n_lo_and_inner,
                    within_outer_mask,
                    &b_med_counts,
                    c_packed,
                    eq_hi[x_hi],
                    &c_fold4_pair_mask_tables,
                    timing_cpu_ns_ref,
                    &mut partial_c,
                );
            } else {
                process_one_x_hi_with_precomputed_ab_fold4_c_pair(
                    x_hi,
                    big_lo_size,
                    n_lo_and_inner,
                    within_outer_mask,
                    &b_med_counts,
                    c_packed,
                    eq_hi[x_hi],
                    &c_fold4_pair_mask_tables,
                    timing_cpu_ns_ref,
                    &mut partial_c,
                );
            }
            // SAFETY: each x_hi owns one indexed slot; the epool join
            // publishes it before deterministic reduction.
            unsafe {
                *partials_base.clone().ptr().add(x_hi) = Some((partial_ab, partial_c));
            }
        });
        let queue_ms = t_queue.elapsed().as_secs_f64() * 1e3;

        let t_reduce = std::time::Instant::now();
        let (res_ab, banks) = partials.into_iter().map(Option::unwrap).fold(
            ([F128::ZERO; ELL], zero_c_fold4_banks()),
            |(mut ab1, mut c1), (ab2, c2)| {
                for lane in 0..ELL {
                    ab1[lane] += ab2[lane];
                }
                for (left, right) in c1.iter_mut().zip(c2.iter()) {
                    for lane in 0..ELL {
                        left[lane] += right[lane];
                    }
                }
                (ab1, c1)
            },
        );
        let reduce_ms = t_reduce.elapsed().as_secs_f64() * 1e3;
        (res_ab, banks, hi_size, queue_ms, reduce_ms)
    };

    crate::scratch::give_f128(c_fold4_pair_mask_tables);
    let t_finish = std::time::Instant::now();
    let (res_c_s, s_hat_v_c, quad_c, fold4_c) = finish_c_fold4_banks(&banks);
    let res_c_lifted = ntt_extend_f128_vec_ghash(&res_c_s, inv_table);
    let finish_ms = t_finish.elapsed().as_secs_f64() * 1e3;
    if profile {
        use std::sync::atomic::Ordering;
        let ns_to_ms = |ns: u64| ns as f64 / 1e6;
        eprintln!(
            "[fold4-c-timing] n_hi={} q_partition={} pair4={} hi_chunks={} queue_jobs={} lo_slots={} lo_pairs={} eq_setup={:.3}ms c_pair_table={:.3}ms queue_wall={:.3}ms ab_cpu={:.3}ms c_cpu={:.3}ms high_cpu={:.3}ms reduce={:.3}ms finish={:.3}ms total={:.3}ms",
            fold4_n_hi,
            q_partition,
            pair4 && big_lo_size >= 4,
            hi_size,
            queue_jobs,
            big_lo_size,
            big_lo_size.div_ceil(2),
            eq_setup_ms,
            c_table_ms,
            queue_ms,
            ns_to_ms(timing_cpu_ns[0].load(Ordering::Relaxed)),
            ns_to_ms(timing_cpu_ns[1].load(Ordering::Relaxed)),
            ns_to_ms(timing_cpu_ns[2].load(Ordering::Relaxed)),
            reduce_ms,
            finish_ms,
            t_total.elapsed().as_secs_f64() * 1e3,
        );
    }
    (res_ab.to_vec(), res_c_lifted, s_hat_v_c, quad_c, fold4_c)
}

/// Serial reference — same I/O as [`round1_shift_reduce_extract_c_packed`],
/// no rayon. Kept under `#[cfg(test)]` as the cross-check oracle for the
/// parallel version: future "optimizations" to the parallel path must still
/// produce identical output to this straight-line loop.
#[cfg(test)]
fn round1_shift_reduce_extract_c_packed_serial(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
) -> (Vec<F128>, Vec<F128>) {
    assert_eq!(k_skip, K_SKIP);
    assert!(m >= k_skip + N_INNER);
    let total_bytes = (1usize << m) / 8;
    assert_eq!(a_packed.len(), total_bytes);
    assert_eq!(b_packed.len(), total_bytes);
    assert_eq!(c_packed.len(), total_bytes);
    assert_eq!(r.len(), m);
    assert_eq!(inv_table.k, k_skip);

    let eq = SplitEqGhash::new(&r[k_skip + N_INNER..]);
    let big_lo_size = 1usize << eq.n_lo;
    let hi_size = 1usize << eq.n_hi;
    let n_lo_and_inner = eq.n_lo + N_INNER;

    let d_inv_val = d_inv();
    let eq_lo_scaled: Vec<F128> = eq.lo.iter().map(|v| *v * d_inv_val).collect();
    let convert = convert_table();

    let (within_outer_mask, b_med_counts) = build_b_med_counts(&PaddingSpec::dense(m));

    let mut state = WorkerState::new();
    for x_hi in 0..hi_size {
        process_one_x_hi(
            x_hi,
            big_lo_size,
            n_lo_and_inner,
            within_outer_mask,
            &b_med_counts,
            a_packed,
            b_packed,
            c_packed,
            inv_table,
            &eq_lo_scaled,
            eq.hi[x_hi],
            convert,
            &mut state,
        );
    }

    let res_c_lifted = ntt_extend_f128_vec_ghash(&state.local_res_c_s, inv_table);
    (state.local_res_ab.to_vec(), res_c_lifted)
}

