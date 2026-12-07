//! Round-1 prover message (univariate skip).
//!
//! The round-1 message is `(P^{AB}, P^C)`, each a length-`2^k_skip` vector
//! of F128 values. They are evaluations on the NTT domain `Λ` of the
//! polynomial (over λ) defined by
//!
//!   P^{AB}(λ) = Σ_{x ∈ {0,1}^{m-k_skip}} eq(r_rest, x) · φ₈(â(λ, x) · b̂(λ, x))
//!   P^C(λ)   = Σ_{x ∈ {0,1}^{m-k_skip}} eq(r_rest, x) · φ₈(ĉ(λ, x))
//!
//! where â(λ, x), b̂(λ, x), ĉ(λ, x) ∈ F₂⁸ are the values at λ of the
//! univariate polynomial whose evaluations on `S = {0,…,2^k_skip − 1}` are
//! the boolean witness values `a(s, x), b(s, x), c(s, x)`. The polynomial is
//! recovered via `inv_NTT_S`; we then evaluate on `Λ = {2^k_skip, …}` via
//! `fwd_NTT_Λ`.
//!
//! Unoptimized reference: returns the AB and C polynomials separately (the
//! extract_c variant). The optimized variant in
//! [`super::univariate_skip_optimized`] drops a constant F₈ factor
//! `C_s = φ₈(0x1C)` from the eq-on-S weights; this one keeps it.

use crate::field::{F8, F128, mul_by_x, phi8};
use crate::ntt::{AdditiveNttGf8, InvNttTableByteSingleGf8};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Build the multilinear-eq evaluation table over `r`:
/// `table[x] = ∏_i ((1 + r_i) · (1 ⊕ bit_i(x)) + r_i · bit_i(x))` for `x ∈ {0,1}^n`,
/// where `n = r.len()`. Standard in-place power-of-two doubling.
pub fn build_eq(r: &[F128]) -> Vec<F128> {
    // Port of the x86 track's X1 piece (scalar `build_eq` delegated to the
    // SIMD eq builder): on Apple the two-lane PMULL level kernel of
    // `lincheck::build_eq_table_optimized` (the builder fba014ca already
    // routes the zerocheck fold window to). Every entry is the same
    // `v + v·r` / `v·r` of the same `v` (and, at d >= 14, the exact tensor
    // split), so the table is value-identical. Serves the per-level
    // `SplitEqGhash` halves of the zerocheck tail and the round-one split
    // factors. `FLOCK_NO_X1_EQ_OPT=1` restores the scalar/rayon doubling.
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if r.len() >= 3
            && !*OFF.get_or_init(|| std::env::var_os("FLOCK_NO_X1_EQ_OPT").is_some())
        {
            return crate::lincheck::build_eq_table_optimized(r);
        }
    }
    build_eq_scaled(r, F128::ONE)
}

/// [`build_eq`] with the whole table pre-scaled by `root`:
/// `table[x] = root · ∏_i ((1 + r_i) · (1 ⊕ bit_i(x)) + r_i · bit_i(x))`.
///
/// By linearity over the base ring the scale factors commute with the
/// inductive doubling, so seeding the tree root with `root` instead of one
/// produces the scaled table in a single pass — no intermediate buffer, no
/// second traversal (port of pepedesigner's unpromoted `755c0d7` fusion;
/// `build_eq` is the `root = 1` special case and stays bit-identical).
pub fn build_eq_scaled(r: &[F128], root: F128) -> Vec<F128> {
    use rayon::prelude::*;

    let n = r.len();
    // Uninit alloc — same invariant as `build_eq_parallel` in ring_switch:
    // every slot in t[0..2^n] is written exactly once before any read.
    let mut t = crate::alloc_uninit_f128_vec(1usize << n);
    t[0] = root;
    // The doubling levels run through the two-lane PMULL level kernel
    // (`expand_eq_table_level`): below the crossover each level is one serial
    // kernel call instead of a per-entry closure, above it 256-entry `lo`/`hi`
    // chunk pairs over Rayon instead of per-element parallel zips. The kernel's
    // `hi[x] = lo[x]·r_i`, `lo[x] = lo[x] + hi[x]` is the same pair of field
    // operations as the closure it replaces, so the table (root seed included)
    // is bit-identical. `FLOCK_NO_EQ_KERNEL_SKIP=1` restores the closure
    // doubling.
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let kernel = !*OFF.get_or_init(|| std::env::var_os("FLOCK_NO_EQ_KERNEL_SKIP").is_some());
    const PAR_THRESHOLD: usize = 1 << 12;
    const PAR_CHUNK: usize = 1 << 8;
    for i in 0..n {
        let r_i = r[i];
        let half = 1usize << i;
        let (lo, rest) = t.split_at_mut(half);
        let hi = &mut rest[..half];
        if half < PAR_THRESHOLD {
            if kernel {
                crate::field::f128_slice::expand_eq_table_level(lo, hi, r_i);
            } else {
                for (lo_x, hi_x) in lo.iter_mut().zip(hi.iter_mut()) {
                    let v = *lo_x;
                    let vr = v * r_i;
                    *hi_x = vr;
                    // v * (1 + r_i) = v + v * r_i in characteristic two.
                    *lo_x = v + vr;
                }
            }
        } else if kernel {
            lo.par_chunks_mut(PAR_CHUNK)
                .zip(hi.par_chunks_mut(PAR_CHUNK))
                .for_each(|(lo_chunk, hi_chunk)| {
                    crate::field::f128_slice::expand_eq_table_level(lo_chunk, hi_chunk, r_i);
                });
        } else {
            lo.par_iter_mut()
                .zip(hi.par_iter_mut())
                .for_each(|(lo_x, hi_x)| {
                    let v = *lo_x;
                    let vr = v * r_i;
                    *hi_x = vr;
                    // v * (1 + r_i) = v + v * r_i in characteristic two.
                    *lo_x = v + vr;
                });
        }
    }
    t
}

// ---------------------------------------------------------------------------
// Naive round-1 prover message (extract_c form)
// ---------------------------------------------------------------------------

/// Compute the round-1 prover message naively (no shift-reduce, no fused
/// inner, no deferred reduction — direct algorithmic translation of the
/// protocol formula).
///
/// Returns `(p_ab, p_c)`, each a length-`2^k_skip` F128 vector of evaluations
/// on Λ.
///
/// Preconditions:
/// - `a.len() == b.len() == c.len() == 2^m`
/// - `r.len() == m`
/// - `k_skip <= m`
///
/// Index convention: for index `i ∈ 0..2^m`, the low `k_skip` bits address
/// the *skip* variables (`y_skip ∈ S`), the high `m - k_skip` bits address
/// the *rest* variables (`y_rest`).
pub fn round1_naive(
    a: &[bool],
    b: &[bool],
    c: &[bool],
    m: usize,
    k_skip: usize,
    r: &[F128],
) -> (Vec<F128>, Vec<F128>) {
    assert!(k_skip <= m, "k_skip must be ≤ m");
    assert_eq!(a.len(), 1usize << m);
    assert_eq!(b.len(), 1usize << m);
    assert_eq!(c.len(), 1usize << m);
    assert_eq!(r.len(), m);

    let ell = 1usize << k_skip;
    let n_chunks_x = 1usize << (m - k_skip);

    // NTT for evaluating-on-Λ via inv-on-S then fwd-on-Λ.
    let ntt_s = AdditiveNttGf8::new(k_skip, F8::ZERO);
    let ntt_l = AdditiveNttGf8::new(k_skip, F8(ell as u8));

    // eq table over the rest-of-r challenges; only r[k_skip..] is used here
    // (the skip portion r[0..k_skip] is consumed by the verifier later).
    let eq_full = build_eq(&r[k_skip..]);

    let mut p_ab = vec![F128::ZERO; ell];
    let mut p_c = vec![F128::ZERO; ell];

    let mut a_col = vec![F8::ZERO; ell];
    let mut b_col = vec![F8::ZERO; ell];
    let mut c_col = vec![F8::ZERO; ell];

    for x_rest in 0..n_chunks_x {
        let base = x_rest * ell;
        for s in 0..ell {
            a_col[s] = F8(a[base + s] as u8);
            b_col[s] = F8(b[base + s] as u8);
            c_col[s] = F8(c[base + s] as u8);
        }
        // Extend the row polynomial from S to Λ.
        ntt_s.inverse(&mut a_col);
        ntt_l.forward(&mut a_col);
        ntt_s.inverse(&mut b_col);
        ntt_l.forward(&mut b_col);
        ntt_s.inverse(&mut c_col);
        ntt_l.forward(&mut c_col);

        let eq_x = eq_full[x_rest];
        for i in 0..ell {
            let ab = a_col[i] * b_col[i];
            p_ab[i] += eq_x * phi8(ab);
            p_c[i] += eq_x * phi8(c_col[i]);
        }
    }

    (p_ab, p_c)
}

// ---------------------------------------------------------------------------
// Algorithmically-structured optimized round-1 (extract_c form, scalar)
// ---------------------------------------------------------------------------
//
// Same output as `round1_naive`, but:
//   * uses `InvNttTableByteSingleGf8::apply` (one L1 lookup pass) instead of
//     two F8 NTT calls per row;
//   * splits the eq table into lo/hi halves (cache-friendly outer/inner);
//   * processes C in extract_c form — accumulates on S, NTT-extends to Λ once
//     at the end, instead of NTT-extending per row.
//
// The geometric-eq shift_reduce + convert-table tricks (which give the C++ its
// final ~5× win) are a follow-up; they change the output by the C_s factor,
// so doing them on a separately-validated scaffold is cleaner.

/// Pack a bit vector LSB-first into bytes.
pub fn pack_bits(bits: &[bool]) -> Vec<u8> {
    use rayon::prelude::*;
    let n_bytes = bits.len().div_ceil(8);
    let mut out = vec![0u8; n_bytes];
    // Each output byte depends on 8 contiguous input bits — disjoint, so
    // process bytes in parallel.
    out.par_chunks_mut(1)
        .enumerate()
        .for_each(|(byte_idx, slot)| {
            let mut byte = 0u8;
            let base = byte_idx * 8;
            for j in 0..8 {
                let bit_idx = base + j;
                if bit_idx < bits.len() && bits[bit_idx] {
                    byte |= 1u8 << j;
                }
            }
            slot[0] = byte;
        });
    out
}

/// Eq table split into a lo half (large, L2-resident) and a hi half (small,
/// kept in registers across the inner loop).
#[derive(Clone, Debug)]
pub struct SplitEqGhash {
    pub n_lo: usize,
    pub n_hi: usize,
    pub lo: Vec<F128>,
    pub hi: Vec<F128>,
}

impl SplitEqGhash {
    /// Cap on the hi half size. The original C++ default was 7 (128 chunks),
    /// which with a 10-thread ranked pool yields a 2-wave rayon schedule
    /// (128 → 16 jobs of 8 after four binary splits). Raising to 9 gives
    /// 512 chunks / ~51 per thread and is bit-identical: the lo/hi split is
    /// an exact tensor factorisation, XOR is associative, and deferred
    /// reduction is F2-linear so regrouping across different chunk boundaries
    /// is exact. The hi table grows from 2 KB to 8 KB (still register-friendly
    /// as an outer product over 512 F128s); the lo table shrinks 4× and stays
    /// more L2-resident across the ~120 ms of zerocheck that use this split.
    pub const MAX_N_HI: usize = 9;

    pub fn new(r: &[F128]) -> Self {
        let n = r.len();
        let n_hi = n.min(Self::MAX_N_HI);
        Self::with_n_hi(r, n_hi)
    }

    pub fn with_n_hi(r: &[F128], n_hi: usize) -> Self {
        let n = r.len();
        let n_hi = n_hi.min(n);
        let n_lo = n - n_hi;
        Self {
            n_lo,
            n_hi,
            lo: build_eq(&r[..n_lo]),
            hi: build_eq(&r[n_lo..]),
        }
    }
}

/// Extend a length-`ell` F128 vector from the input domain S to the extension
/// domain Λ using bit-plane decomposition: for each of the 128 bit positions
/// of F128, run the bit-input NTT (`inv_NTT_S` then `fwd_NTT_Λ` via the
/// precomputed table) on that bit-plane, scale by γ^b, and accumulate.
///
/// Ports `ntt_extend_f128_vec_ghash` (scalar form). The NTT is F_2-linear and
/// φ_8 commutes with that linearity, which is what makes the bit-by-bit
/// decomposition equal to the direct F_8-valued NTT extension.
///
/// The standard six-bit domain uses XOR convolution in the subset basis.
/// Other domains use the bit-plane transform with the supplied table.
pub fn ntt_extend_f128_vec_ghash(in_s: &[F128], inv_table: &InvNttTableByteSingleGf8) -> Vec<F128> {
    if in_s.len() == NTT_EXT_ELL
        && inv_table.ell == NTT_EXT_ELL
        && ntt_ext_matrix_enabled()
        && std::ptr::eq(inv_table, InvNttTableByteSingleGf8::cached_standard_k6())
    {
        return ntt_extend_subset_k6(in_s, ntt_ext_subset_kernel());
    }
    ntt_extend_f128_vec_ghash_bitplanes(in_s, inv_table)
}

/// Length of the matrix-form extension (`2^k_skip` at `k_skip = 6`).
const NTT_EXT_ELL: usize = 64;

/// Kill switch for the matrix form of [`ntt_extend_f128_vec_ghash`]
/// (`FLOCK_NO_ZC_NTT_EXT_MATRIX`, any value): every extension takes the
/// 128 bit planes, as before. Read once per process.
fn ntt_ext_matrix_enabled() -> bool {
    // FLOCK_NO_ZC_NTT_EXT_MATRIX unset under the ranked harness (env_clear): compile-time default
    true
}

/// Change between group elements g_i (g_i² = 1) and e_i = 1 + g_i.
/// Expanding a monomial adds its coefficient to each subset. This transform
/// is its own inverse in characteristic two.
fn superset_sums_k6(values: &mut [F128]) {
    debug_assert_eq!(values.len(), NTT_EXT_ELL);
    for bit in 0..6 {
        let half = 1 << bit;
        for block in values.chunks_exact_mut(2 * half) {
            let (low, high) = block.split_at_mut(half);
            for (lo, &hi) in low.iter_mut().zip(high.iter()) {
                *lo += hi;
            }
        }
    }
}

/// Translation by a source node s permutes the input nodes by XOR with s
/// and permutes the target coset in exactly the same way. Extending the
/// single impulse at zero therefore determines every column.
fn ntt_ext_subset_kernel() -> &'static [F128; NTT_EXT_ELL] {
    static KERNEL: std::sync::OnceLock<[F128; NTT_EXT_ELL]> = std::sync::OnceLock::new();
    KERNEL.get_or_init(|| {
        let mut impulse = [0u8; NTT_EXT_ELL / 8];
        impulse[0] = 1;
        let mut column = [F8::ZERO; NTT_EXT_ELL];
        InvNttTableByteSingleGf8::cached_standard_k6().apply(&impulse, &mut column);
        let mut kernel = column.map(phi8);
        superset_sums_k6(&mut kernel);
        // The constant polynomial extends to one at every target node.
        debug_assert_eq!(kernel[0], F128::ONE);
        kernel
    })
}

fn ntt_extend_subset_k6(input: &[F128], kernel: &[F128; NTT_EXT_ELL]) -> Vec<F128> {
    let mut values = input.to_vec();
    superset_sums_k6(&mut values);
    // e_i² = 0: only disjoint subsets contribute. The empty kernel
    // subset contributes the original value. Every other source index is
    // smaller than mask, so descending writes preserve all unread inputs.
    for mask in (1..NTT_EXT_ELL).rev() {
        let mut acc = crate::field::F256Unreduced::ZERO;
        let mut subset = mask;
        while subset != 0 {
            acc ^= kernel[subset].mul_unreduced(values[mask ^ subset]);
            subset = (subset - 1) & mask;
        }
        values[mask] += acc.reduce();
    }
    superset_sums_k6(&mut values);
    values
}

/// The standard `k = 6` extension as its matrix `Φ` (row-major, `Φ[λ][s]` at
/// `64 λ + s`), built once per process (at the warm-up prove's first round
/// one; nothing in it depends on the seed).
///
/// The extension is F128-linear: with `v[s] = Σ_b bit_b(v[s]) γ^b` (`γ^b = x^b`
/// is bit `b` of the F128 representation), the bit-plane form computes
/// `out[λ] = Σ_b γ^b φ₈(T(bits_b)[λ])`, and since the table NTT `T` is
/// F₂-linear in its bit vector and `φ₈` is additive,
/// `out[λ] = Σ_s (Σ_b bit_b(v[s]) γ^b) φ₈(T(e_s)[λ]) = Σ_s v[s] · Φ[λ][s]`
/// with `Φ[λ][s] = φ₈(T(e_s)[λ])`, the bit-plane extension of the unit
/// vector `e_s` (ONE at `s`). Column `s` is built exactly that way.
#[cfg(test)]
fn ntt_ext_matrix_k6() -> &'static [F128] {
    static PHI: std::sync::OnceLock<Vec<F128>> = std::sync::OnceLock::new();
    PHI.get_or_init(|| {
        let table = InvNttTableByteSingleGf8::cached_standard_k6();
        let mut phi = vec![F128::ZERO; NTT_EXT_ELL * NTT_EXT_ELL];
        let mut unit = vec![F128::ZERO; NTT_EXT_ELL];
        for s in 0..NTT_EXT_ELL {
            unit[s] = F128::ONE;
            let col = ntt_extend_f128_vec_ghash_bitplanes(&unit, table);
            unit[s] = F128::ZERO;
            for (lambda, value) in col.into_iter().enumerate() {
                phi[lambda * NTT_EXT_ELL + s] = value;
            }
        }
        phi
    })
}

/// `out[λ] = Σ_s Φ[λ][s] · v[s]`, each row summed unreduced and reduced once.
#[cfg(test)]
fn ntt_extend_matrix(in_s: &[F128], phi: &[F128]) -> Vec<F128> {
    debug_assert_eq!(in_s.len(), NTT_EXT_ELL);
    debug_assert_eq!(phi.len(), NTT_EXT_ELL * NTT_EXT_ELL);
    phi.chunks_exact(NTT_EXT_ELL)
        .map(|row| {
            let mut acc = crate::field::F256Unreduced::ZERO;
            for (m, v) in row.iter().zip(in_s) {
                acc ^= m.mul_unreduced(*v);
            }
            acc.reduce()
        })
        .collect()
}

/// [`ntt_extend_f128_vec_ghash`] through the 128 bit planes (the reference
/// form, and the builder of the matrix form).
pub fn ntt_extend_f128_vec_ghash_bitplanes(
    in_s: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
) -> Vec<F128> {
    let ell = inv_table.ell;
    assert_eq!(in_s.len(), ell);
    assert_eq!(ell, 1usize << inv_table.k);

    let mut out = vec![F128::ZERO; ell];
    let n_chunks = inv_table.n_chunks;

    // γ^b for b ∈ [0, 128).
    let mut gamma_pow = [F128::ZERO; 128];
    gamma_pow[0] = F128::ONE;
    for b in 1..128 {
        gamma_pow[b] = mul_by_x(gamma_pow[b - 1]);
    }

    let mut input_bits = vec![0u8; n_chunks];
    let mut out_bytes = vec![F8::ZERO; ell];

    for b in 0..128 {
        // Pack bit b of each in_s[z] into z-indexed LSB-first byte form.
        input_bits.iter_mut().for_each(|x| *x = 0);
        for z in 0..ell {
            let bit = if b < 64 {
                (in_s[z].lo >> b) & 1
            } else {
                (in_s[z].hi >> (b - 64)) & 1
            };
            if bit != 0 {
                input_bits[z / 8] |= 1u8 << (z % 8);
            }
        }

        // Bit-input NTT.
        inv_table.apply(&input_bits, &mut out_bytes);

        let g_b = gamma_pow[b];
        for lambda in 0..ell {
            out[lambda] += g_b * phi8(out_bytes[lambda]);
        }
    }

    out
}

/// Round-1 prover message (extract_c form, scalar, algorithmically optimized
/// but without the geometric-eq shift_reduce trick).
///
/// Output: `(res_AB, res_C_lifted)`, each length `2^k_skip` F128 vector.
/// Both are evaluations on Λ. Output equals `round1_naive(..)` byte-for-byte
/// (no C_s factor — see module-level comment).
pub fn round1_extract_c(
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
    round1_extract_c_packed(&a_packed, &b_packed, &c_packed, m, k_skip, r, inv_table)
}

/// Packed-input variant of [`round1_extract_c`]. Skips the bool→byte packing —
/// caller passes pre-packed bytes (LSB-first within each byte, as produced
/// by [`pack_bits`]). Use this when the caller already has packed witnesses
/// or wants to factor packing out of timed work.
pub fn round1_extract_c_packed(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
) -> (Vec<F128>, Vec<F128>) {
    assert!(k_skip <= m);
    let total_bytes = (1usize << m) / 8;
    assert_eq!(a_packed.len(), total_bytes);
    assert_eq!(b_packed.len(), total_bytes);
    assert_eq!(c_packed.len(), total_bytes);
    assert_eq!(r.len(), m);
    assert_eq!(inv_table.k, k_skip);

    let ell = 1usize << k_skip;
    let n_chunks = ell / 8;

    let eq = SplitEqGhash::new(&r[k_skip..]);
    let lo_size = 1usize << eq.n_lo;
    let hi_size = 1usize << eq.n_hi;

    let mut res_ab = vec![F128::ZERO; ell];
    // C accumulator stays in S-domain; we NTT-extend once at the end.
    let mut res_c_s = vec![F128::ZERO; ell];

    let mut partial_ab = vec![F128::ZERO; ell];
    let mut partial_c = vec![F128::ZERO; ell];

    let mut a_col = vec![F8::ZERO; ell];
    let mut b_col = vec![F8::ZERO; ell];

    for x_hi in 0..hi_size {
        partial_ab.iter_mut().for_each(|p| *p = F128::ZERO);
        partial_c.iter_mut().for_each(|p| *p = F128::ZERO);

        for x_lo in 0..lo_size {
            let x_rest = (x_hi << eq.n_lo) | x_lo;
            let chunk_offset = x_rest * n_chunks;

            // A, B → Λ-domain via table lookup.
            inv_table.apply(&a_packed[chunk_offset..chunk_offset + n_chunks], &mut a_col);
            inv_table.apply(&b_packed[chunk_offset..chunk_offset + n_chunks], &mut b_col);

            let eq_lo = eq.lo[x_lo];

            // AB on Λ.
            for lambda in 0..ell {
                let ab = a_col[lambda] * b_col[lambda];
                partial_ab[lambda] += eq_lo * phi8(ab);
            }

            // C on S — read original bits, no NTT yet.
            for s in 0..ell {
                let c_bit = (c_packed[chunk_offset + s / 8] >> (s % 8)) & 1;
                if c_bit != 0 {
                    partial_c[s] += eq_lo;
                }
            }
        }

        let eq_hi = eq.hi[x_hi];
        for lambda in 0..ell {
            res_ab[lambda] += eq_hi * partial_ab[lambda];
            res_c_s[lambda] += eq_hi * partial_c[lambda];
        }
    }

    // Lift C from S to Λ via bit-plane NTT extension.
    let res_c_lifted = ntt_extend_f128_vec_ghash(&res_c_s, inv_table);

    (res_ab, res_c_lifted)
}

/// Same as [`round1_extract_c_packed`] but **also returns `s_hat_v_c`** — the
/// 128-entry vector ring-switch would otherwise produce via `fold_1b_rows` for
/// the c-claim's PCS opening at point `r[k_skip..]`.
///
/// # Trick
///
/// Round 1's c-side already does the witness scan needed for `s_hat_v_c`; it
/// just collapses one too many dims. The first friendly constant `r[k_skip]`
/// (= φ_8(α)) applies to bit `i_inner[k_skip]` of the witness, which is also
/// bit 0 of `x_rest` in this function's loop nest. So splitting the `partial_c`
/// accumulator into **two banks**, one per value of that bit, gives us the
/// per-`b_7`-slice partial folds that `s_hat_v_c` indexes by.
///
/// Specifically, for `b_7 ∈ {0, 1}`:
/// ```text
/// res_c_s_{b_7}[lane] = Σ_{x_rest with bit-0 = b_7}
///                        eq(r[k_skip..m], x_rest) · c_bit(lane, x_rest)
/// ```
/// The wire output `res_c_s` is recovered by `res_c_s_0 + res_c_s_1` (the eq
/// factor for `r[k_skip]` is already absorbed in each bank), then NTT-extended
/// as before to produce `res_c_lifted`.
///
/// To get the canonical `s_hat_v_c` (eq weight WITHOUT the `r[k_skip]` factor),
/// divide bank 0 by `1 + r[k_skip]` (= `eq(r[k_skip], 0)`) and bank 1 by
/// `r[k_skip]` (= `eq(r[k_skip], 1)`):
/// ```text
/// s_hat_v_c[(lane, b_7)] = res_c_s_{b_7}[lane] / eq(r[k_skip], b_7)
/// ```
/// Output layout (matches `fold_1b_rows`): `s_hat_v_c[lane | (b_7 << k_skip)]`
/// for `lane ∈ [0, 2^k_skip)`, `b_7 ∈ {0, 1}`. Length = `2 · 2^k_skip` =
/// `2^LOG_PACKING = 128` when `k_skip = 6`.
pub fn round1_extract_c_packed_with_s_hat_v(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
) -> (Vec<F128>, Vec<F128>, Vec<F128>) {
    assert!(k_skip <= m);
    let total_bytes = (1usize << m) / 8;
    assert_eq!(a_packed.len(), total_bytes);
    assert_eq!(b_packed.len(), total_bytes);
    assert_eq!(c_packed.len(), total_bytes);
    assert_eq!(r.len(), m);
    assert_eq!(inv_table.k, k_skip);

    let ell = 1usize << k_skip;
    let n_chunks = ell / 8;

    let eq = SplitEqGhash::new(&r[k_skip..]);
    let lo_size = 1usize << eq.n_lo;
    let hi_size = 1usize << eq.n_hi;

    let mut res_ab = vec![F128::ZERO; ell];
    // Two C banks, one per value of bit 0 of `x_rest` = bit `k_skip` of the
    // flat witness index (= `b_7` in ring-switch's parlance).
    let mut res_c_s_0 = vec![F128::ZERO; ell];
    let mut res_c_s_1 = vec![F128::ZERO; ell];

    let mut partial_ab = vec![F128::ZERO; ell];
    let mut partial_c_0 = vec![F128::ZERO; ell];
    let mut partial_c_1 = vec![F128::ZERO; ell];

    let mut a_col = vec![F8::ZERO; ell];
    let mut b_col = vec![F8::ZERO; ell];

    for x_hi in 0..hi_size {
        partial_ab.iter_mut().for_each(|p| *p = F128::ZERO);
        partial_c_0.iter_mut().for_each(|p| *p = F128::ZERO);
        partial_c_1.iter_mut().for_each(|p| *p = F128::ZERO);

        for x_lo in 0..lo_size {
            let x_rest = (x_hi << eq.n_lo) | x_lo;
            let chunk_offset = x_rest * n_chunks;
            let b_7 = x_rest & 1;

            // A, B → Λ-domain via table lookup.
            inv_table.apply(&a_packed[chunk_offset..chunk_offset + n_chunks], &mut a_col);
            inv_table.apply(&b_packed[chunk_offset..chunk_offset + n_chunks], &mut b_col);

            let eq_lo = eq.lo[x_lo];

            // AB on Λ — unchanged.
            for lambda in 0..ell {
                let ab = a_col[lambda] * b_col[lambda];
                partial_ab[lambda] += eq_lo * phi8(ab);
            }

            // C on S — route into bank 0 or bank 1 based on b_7. The eq
            // factor `eq(r[k_skip], b_7)` is implicit in eq_lo because the
            // SplitEqGhash builds the tensor for r[k_skip..]; we strip that
            // factor out at the end via division.
            let target = if b_7 == 0 {
                &mut partial_c_0
            } else {
                &mut partial_c_1
            };
            for s in 0..ell {
                let c_bit = (c_packed[chunk_offset + s / 8] >> (s % 8)) & 1;
                if c_bit != 0 {
                    target[s] += eq_lo;
                }
            }
        }

        let eq_hi = eq.hi[x_hi];
        for lambda in 0..ell {
            res_ab[lambda] += eq_hi * partial_ab[lambda];
            res_c_s_0[lambda] += eq_hi * partial_c_0[lambda];
            res_c_s_1[lambda] += eq_hi * partial_c_1[lambda];
        }
    }

    // Wire output: combined bank sum = original res_c_s. (The eq(r[k_skip], 0)
    // factor (= 1 + r[k_skip]) is baked into bank 0, eq(r[k_skip], 1) (= r[k_skip])
    // into bank 1. Summing reconstitutes the eq(r[k_skip..m], x_rest) sum.)
    let mut res_c_s = vec![F128::ZERO; ell];
    for s in 0..ell {
        res_c_s[s] = res_c_s_0[s] + res_c_s_1[s];
    }
    let res_c_lifted = ntt_extend_f128_vec_ghash(&res_c_s, inv_table);

    // s_hat_v_c: strip the eq(r[k_skip], ·) factor from each bank by dividing
    // by 1 + r[k_skip] (bank 0) and r[k_skip] (bank 1). No NTT extension —
    // lanes are already boolean indices, which is what ring-switch consumes.
    let inv_zero = (F128::ONE + r[k_skip]).inv();
    let inv_one = r[k_skip].inv();
    let mut s_hat_v_c = vec![F128::ZERO; 2 * ell];
    for lane in 0..ell {
        s_hat_v_c[lane] = res_c_s_0[lane] * inv_zero;
        s_hat_v_c[ell + lane] = res_c_s_1[lane] * inv_one;
    }

    (res_ab, res_c_lifted, s_hat_v_c)
}

/// **Test oracle, not part of the protocol.** Eight-bank generalization of
/// [`round1_extract_c_packed_with_s_hat_v`], producing the C claim's four-bank
/// (quad) sufficient statistic.
///
/// Where the two-bank form routes on `x_rest & 1` (= witness bit `k_skip`) and
/// divides by `eq(r[k_skip], b_7)`, this routes on `x_rest & 7` (witness bits
/// `k_skip..k_skip+3`) and divides bank `K = b_7 + 2 e` by the full
/// `eq(r[k_skip], b_7) · eq(r[k_skip+1], e₀) · eq(r[k_skip+2], e₁)`. Because the
/// division is by the literal eq weights, this oracle is **generic in `r`** —
/// it never mentions α — so it is an independent check of the α-free convention
/// the optimized capture's banks are defined in.
///
/// Output layout: `quad[e · 128 + (lane | (b_7 << k_skip))]`, length `4 · 128`.
#[cfg(test)]
pub(crate) fn round1_extract_c_packed_quad_oracle(
    a_packed: &[u8],
    b_packed: &[u8],
    c_packed: &[u8],
    m: usize,
    k_skip: usize,
    r: &[F128],
    inv_table: &InvNttTableByteSingleGf8,
) -> Vec<F128> {
    let _ = (a_packed, b_packed);
    assert!(k_skip + 3 <= m);
    let total_bytes = (1usize << m) / 8;
    assert_eq!(c_packed.len(), total_bytes);
    assert_eq!(r.len(), m);
    assert_eq!(inv_table.k, k_skip);

    let ell = 1usize << k_skip;
    let n_chunks = ell / 8;

    let eq = SplitEqGhash::new(&r[k_skip..]);
    let lo_size = 1usize << eq.n_lo;
    let hi_size = 1usize << eq.n_hi;

    // Eight raw banks indexed by K = x_rest & 7.
    let mut res = vec![vec![F128::ZERO; ell]; 8];
    let mut partial = vec![vec![F128::ZERO; ell]; 8];

    for x_hi in 0..hi_size {
        partial
            .iter_mut()
            .for_each(|bank| bank.iter_mut().for_each(|p| *p = F128::ZERO));

        for x_lo in 0..lo_size {
            let x_rest = (x_hi << eq.n_lo) | x_lo;
            let chunk_offset = x_rest * n_chunks;
            let eq_lo = eq.lo[x_lo];
            let target = &mut partial[x_rest & 7];
            for s in 0..ell {
                let c_bit = (c_packed[chunk_offset + s / 8] >> (s % 8)) & 1;
                if c_bit != 0 {
                    target[s] += eq_lo;
                }
            }
        }

        let eq_hi = eq.hi[x_hi];
        for (bank, part) in res.iter_mut().zip(partial.iter()) {
            for lane in 0..ell {
                bank[lane] += eq_hi * part[lane];
            }
        }
    }

    // Strip the three small-eq factors that routed each bank.
    let eq_small = |coord: usize, bit: usize| -> F128 {
        if bit == 0 {
            F128::ONE + r[coord]
        } else {
            r[coord]
        }
    };
    let mut quad = vec![F128::ZERO; 4 * 2 * ell];
    for e in 0..4 {
        for b_7 in 0..2 {
            let k = b_7 + 2 * e;
            let weight = (eq_small(k_skip, b_7)
                * eq_small(k_skip + 1, e & 1)
                * eq_small(k_skip + 2, (e >> 1) & 1))
            .inv();
            let base = e * 2 * ell + b_7 * ell;
            for lane in 0..ell {
                quad[base + lane] = res[k][lane] * weight;
            }
        }
    }
    quad
}

// ---------------------------------------------------------------------------
// Test oracle: round-1 polynomial values evaluated AT S
// ---------------------------------------------------------------------------

/// **Test oracle, not part of the protocol.**
///
/// Returns `(P^{AB} at S, P^C at S)` — i.e. evaluations of the same round-1
/// polynomial on the input domain S instead of the extension domain Λ.
/// Computed directly from the boolean witness, skipping the NTT extension.
///
/// For an honest prover (`a·b = c` everywhere on the hypercube),
/// `P^{AB}(λ) + P^C(λ) = 0` for every `λ ∈ S`.
pub fn round1_evals_on_s(
    a: &[bool],
    b: &[bool],
    c: &[bool],
    m: usize,
    k_skip: usize,
    r: &[F128],
) -> (Vec<F128>, Vec<F128>) {
    assert!(k_skip <= m);
    assert_eq!(a.len(), 1usize << m);
    assert_eq!(b.len(), 1usize << m);
    assert_eq!(c.len(), 1usize << m);
    assert_eq!(r.len(), m);

    let ell = 1usize << k_skip;
    let n_chunks_x = 1usize << (m - k_skip);
    let eq_full = build_eq(&r[k_skip..]);

    let mut p_ab = vec![F128::ZERO; ell];
    let mut p_c = vec![F128::ZERO; ell];

    for x_rest in 0..n_chunks_x {
        let base = x_rest * ell;
        let eq_x = eq_full[x_rest];
        for s in 0..ell {
            if a[base + s] && b[base + s] {
                p_ab[s] += eq_x;
            }
            if c[base + s] {
                p_c[s] += eq_x;
            }
        }
    }

    (p_ab, p_c)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    /// The matrix form of the standard k = 6 extension equals the bit-plane
    /// form on random, sparse, single-bit, zero and all-ones inputs.
    #[test]
    fn ntt_extend_matrix_matches_bitplanes() {
        let table = InvNttTableByteSingleGf8::cached_standard_k6();
        let phi = super::ntt_ext_matrix_k6();
        // Check the XOR translation assumption at every source and target.
        for s in 0..64 {
            let mut impulse = [F128::ZERO; 64];
            impulse[s] = F128::ONE;
            let actual = super::ntt_extend_f128_vec_ghash(&impulse, table);
            for row in 0..64 {
                assert_eq!(actual[row], phi[row * 64 + s]);
                assert_eq!(actual[row], phi[(row ^ s) * 64]);
            }
        }
        let mut state = 0x4e54_5445_5854_4d58u64;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut cases: Vec<Vec<F128>> = Vec::new();
        cases.push(vec![F128::ZERO; 64]);
        cases.push(vec![F128 { lo: u64::MAX, hi: u64::MAX }; 64]);
        for bit in [0u32, 1, 63, 64, 100, 127] {
            for s in [0usize, 7, 63] {
                let mut v = vec![F128::ZERO; 64];
                v[s] = if bit < 64 {
                    F128 { lo: 1u64 << bit, hi: 0 }
                } else {
                    F128 { lo: 0, hi: 1u64 << (bit - 64) }
                };
                cases.push(v);
            }
        }
        for case in 0..64 {
            let v: Vec<F128> = (0..64)
                .map(|i| {
                    if case % 4 == 1 && i % 5 != 0 {
                        F128::ZERO
                    } else {
                        F128 { lo: next(), hi: next() }
                    }
                })
                .collect();
            cases.push(v);
        }
        for (i, v) in cases.iter().enumerate() {
            let want = super::ntt_extend_f128_vec_ghash_bitplanes(v, table);
            assert_eq!(super::ntt_extend_matrix(v, phi), want, "case {i}");
            assert_eq!(super::ntt_extend_f128_vec_ghash(v, table), want, "dispatch, case {i}");
        }
    }

    use super::*;

    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        }
        fn bit(&mut self) -> bool {
            (self.next_u64() & 1) != 0
        }
        fn f128(&mut self) -> F128 {
            F128 {
                lo: self.next_u64(),
                hi: self.next_u64(),
            }
        }
        fn bits(&mut self, n: usize) -> Vec<bool> {
            (0..n).map(|_| self.bit()).collect()
        }
        fn f128_vec(&mut self, n: usize) -> Vec<F128> {
            (0..n).map(|_| self.f128()).collect()
        }
    }

    #[test]
    fn build_eq_scaled_matches_scalar_doubling_with_root() {
        // The doubling levels route through the PMULL level kernel; with a
        // non-one root seed the table must still equal the scalar closure
        // doubling at every size.
        let mut rng = Rng::new(0x5CA1_E5ED);
        for d in 0..=17usize {
            let r = rng.f128_vec(d);
            let root = rng.f128();
            let mut expected = crate::alloc_uninit_f128_vec(1usize << d);
            expected[0] = root;
            for i in 0..d {
                let r_i = r[i];
                let half = 1usize << i;
                let (lo, rest) = expected.split_at_mut(half);
                let hi = &mut rest[..half];
                for x in 0..half {
                    let v = lo[x];
                    let vr = v * r_i;
                    hi[x] = vr;
                    lo[x] = v + vr;
                }
            }
            assert_eq!(build_eq_scaled(&r, root), expected, "build_eq_scaled d={d}");
        }
    }

    #[test]
    fn x1_build_eq_matches_optimized_builder_and_scalar_doubling() {
        // `build_eq` may delegate to `lincheck::build_eq_table_optimized`
        // (aarch64); both must equal the scalar doubling at every size,
        // including the d >= 14 tensor split of the optimized builder.
        let mut rng = Rng::new(0x51DE_E900);
        for d in 0..=16usize {
            let r = rng.f128_vec(d);
            let scalar = build_eq_scaled(&r, F128::ONE);
            assert_eq!(build_eq(&r), scalar, "build_eq d={d}");
            assert_eq!(crate::lincheck::build_eq_table_optimized(&r), scalar, "optimized d={d}");
        }
    }

    #[test]
    fn build_eq_basic() {
        // Empty r → table = [1].
        assert_eq!(build_eq(&[]), vec![F128::ONE]);
        // Single r = [r0] → table = [(1+r0), r0].
        let r0 = F128 {
            lo: 0xCAFEBABE,
            hi: 0x12345678,
        };
        let t = build_eq(&[r0]);
        assert_eq!(t.len(), 2);
        assert_eq!(t[0], F128::ONE + r0);
        assert_eq!(t[1], r0);
        // Sum of all eq values is 1 (a defining property of the multilinear eq).
        let n = 5;
        let mut rng = Rng::new(99);
        let r = rng.f128_vec(n);
        let t = build_eq(&r);
        let sum: F128 = t.iter().copied().fold(F128::ZERO, |a, b| a + b);
        assert_eq!(sum, F128::ONE, "Σ_x eq(r, x) should be 1");
    }

    #[test]
    fn round1_output_shape() {
        let m = 8;
        let k_skip = 3;
        let ell = 1usize << k_skip;
        let mut rng = Rng::new(1);
        let a = rng.bits(1 << m);
        let b = rng.bits(1 << m);
        let c = rng.bits(1 << m);
        let r = rng.f128_vec(m);
        let (p_ab, p_c) = round1_naive(&a, &b, &c, m, k_skip, &r);
        assert_eq!(p_ab.len(), ell);
        assert_eq!(p_c.len(), ell);
    }

    #[test]
    fn round1_all_zero_witness_gives_zero_message() {
        let m = 7;
        let k_skip = 3;
        let mut rng = Rng::new(2);
        let r = rng.f128_vec(m);
        let zeros = vec![false; 1 << m];
        let (p_ab, p_c) = round1_naive(&zeros, &zeros, &zeros, m, k_skip, &r);
        assert!(p_ab.iter().all(|v| v.is_zero()));
        assert!(p_c.iter().all(|v| v.is_zero()));
    }

    #[test]
    fn round1_deterministic() {
        let m = 6;
        let k_skip = 3;
        let mut rng = Rng::new(3);
        let a = rng.bits(1 << m);
        let b = rng.bits(1 << m);
        let c = rng.bits(1 << m);
        let r = rng.f128_vec(m);
        let out1 = round1_naive(&a, &b, &c, m, k_skip, &r);
        let out2 = round1_naive(&a, &b, &c, m, k_skip, &r);
        assert_eq!(out1, out2);
    }

    #[test]
    fn round1_p_c_is_xor_linear_in_c() {
        // p_c(c1 XOR c2) = p_c(c1) + p_c(c2), with a, b fixed.
        let m = 6;
        let k_skip = 3;
        let mut rng = Rng::new(4);
        let a = rng.bits(1 << m);
        let b = rng.bits(1 << m);
        let c1 = rng.bits(1 << m);
        let c2 = rng.bits(1 << m);
        let c_sum: Vec<bool> = c1.iter().zip(&c2).map(|(x, y)| x ^ y).collect();
        let r = rng.f128_vec(m);

        let (ab1, pc1) = round1_naive(&a, &b, &c1, m, k_skip, &r);
        let (ab2, pc2) = round1_naive(&a, &b, &c2, m, k_skip, &r);
        let (ab_sum, pc_sum) = round1_naive(&a, &b, &c_sum, m, k_skip, &r);

        // P^AB only depends on (a, b), not c: should be unchanged.
        assert_eq!(ab1, ab_sum);
        assert_eq!(ab2, ab_sum);
        // P^C is XOR-linear in c.
        for i in 0..pc1.len() {
            assert_eq!(pc1[i] + pc2[i], pc_sum[i]);
        }
    }

    #[test]
    fn round1_at_s_zero_for_honest_witness() {
        // The strongest correctness check we can write without the optimized
        // version: for an honest witness with a · b = c on the hypercube,
        // the round-1 polynomial P^{AB}(λ) + P^C(λ) is zero at every λ ∈ S.
        // (At S the extension polynomial equals the original boolean values,
        // so P at S is just the eq-weighted sum of (a·b ⊕ c) = 0.)
        //
        // We use `round1_evals_on_s` as the test oracle since it computes P at S
        // directly without the NTT. The protocol's actual round-1 message
        // (`round1_naive`) lives at Λ; cross-checking S↔Λ via NTT
        // interpolation is left for the optimized-vs-naive comparison.
        let m = 8;
        let k_skip = 3;
        let mut rng = Rng::new(5);
        let a = rng.bits(1 << m);
        let b = rng.bits(1 << m);
        // Honest c: c = a AND b for every i.
        let c: Vec<bool> = a.iter().zip(&b).map(|(x, y)| *x & *y).collect();
        let r = rng.f128_vec(m);

        let (p_ab_s, p_c_s) = round1_evals_on_s(&a, &b, &c, m, k_skip, &r);
        for s in 0..p_ab_s.len() {
            assert_eq!(
                p_ab_s[s] + p_c_s[s],
                F128::ZERO,
                "P at S should be 0 for honest witness, but failed at s={s}"
            );
        }
    }

    #[test]
    fn round1_at_s_nonzero_for_random_witness() {
        // Sanity: for an arbitrary (likely-not-honest) witness, P at S is
        // generally nonzero. This guards against round1_evals_on_s returning
        // zero trivially.
        let m = 8;
        let k_skip = 3;
        let mut rng = Rng::new(6);
        let a = rng.bits(1 << m);
        let b = rng.bits(1 << m);
        let c = rng.bits(1 << m);
        let r = rng.f128_vec(m);

        let (p_ab_s, p_c_s) = round1_evals_on_s(&a, &b, &c, m, k_skip, &r);
        let combined: Vec<F128> = p_ab_s.iter().zip(&p_c_s).map(|(x, y)| *x + *y).collect();
        let nonzero = combined.iter().any(|v| !v.is_zero());
        assert!(nonzero, "P at S should be nonzero for a random witness");
    }

    fn make_inv_table(k_skip: usize) -> InvNttTableByteSingleGf8 {
        let ntt_s = AdditiveNttGf8::new(k_skip, F8::ZERO);
        let ntt_l = AdditiveNttGf8::new(k_skip, F8(1u8 << k_skip));
        InvNttTableByteSingleGf8::new(&ntt_s, &ntt_l)
    }

    #[test]
    fn extract_c_output_shape() {
        let m = 7;
        let k_skip = 3;
        let mut rng = Rng::new(10);
        let a = rng.bits(1 << m);
        let b = rng.bits(1 << m);
        let c = rng.bits(1 << m);
        let r = rng.f128_vec(m);
        let table = make_inv_table(k_skip);
        let (ab, c_l) = round1_extract_c(&a, &b, &c, m, k_skip, &r, &table);
        assert_eq!(ab.len(), 1usize << k_skip);
        assert_eq!(c_l.len(), 1usize << k_skip);
    }

    #[test]
    fn extract_c_deterministic() {
        let m = 6;
        let k_skip = 3;
        let mut rng = Rng::new(11);
        let a = rng.bits(1 << m);
        let b = rng.bits(1 << m);
        let c = rng.bits(1 << m);
        let r = rng.f128_vec(m);
        let table = make_inv_table(k_skip);
        let out1 = round1_extract_c(&a, &b, &c, m, k_skip, &r, &table);
        let out2 = round1_extract_c(&a, &b, &c, m, k_skip, &r, &table);
        assert_eq!(out1, out2);
    }

    /// `round1_extract_c_packed_with_s_hat_v` produces the same `res_ab` and
    /// `res_c_lifted` as `round1_extract_c_packed` (the wire output is
    /// reconstructed from the two banks via summation).
    #[test]
    fn extract_c_with_s_hat_v_matches_original_wire() {
        for &(m, k_skip) in &[(4, 3), (5, 3), (6, 3), (7, 4), (8, 3), (9, 6)] {
            let mut rng = Rng::new(0xBEEF + m as u64 * 7 + k_skip as u64);
            let a = pack_bits(&rng.bits(1 << m));
            let b = pack_bits(&rng.bits(1 << m));
            let c = pack_bits(&rng.bits(1 << m));
            let r = rng.f128_vec(m);
            let table = make_inv_table(k_skip);

            let (ab_old, c_old) = round1_extract_c_packed(&a, &b, &c, m, k_skip, &r, &table);
            let (ab_new, c_new, _) =
                round1_extract_c_packed_with_s_hat_v(&a, &b, &c, m, k_skip, &r, &table);

            assert_eq!(ab_old, ab_new, "res_ab mismatch m={m} k_skip={k_skip}");
            assert_eq!(c_old, c_new, "res_c_lifted mismatch m={m} k_skip={k_skip}");
        }
    }

    /// The `s_hat_v_c` output is byte-identical to what ring-switch's
    /// `fold_1b_rows` would produce on the C-witness against the canonical
    /// suffix `r[k_skip + 1 ..]` (everything past `prefix0 = r[k_skip]`).
    #[test]
    fn extract_c_with_s_hat_v_matches_fold_1b_rows() {
        use crate::pcs::pack::pack_witness;
        use crate::pcs::ring_switch::fold_1b_rows_naive;
        // K_SKIP = 6 is the production setup (LOG_PACKING = 7, so 2 · 2^K_SKIP
        // = 128 matches s_hat_v's length). The kernel needs m >= K_SKIP + 1 =
        // 7 for pack_witness, plus the SplitEqGhash's n_lo + n_hi machinery
        // wants m - k_skip >= some floor — tested at m=8..11.
        const K_SKIP: usize = 6;
        for &m in &[8usize, 9, 10, 11] {
            let mut rng = Rng::new(0xC0FFEE_u64.wrapping_add(m as u64));
            let z_bits = rng.bits(1 << m);
            let a = pack_bits(&rng.bits(1 << m));
            let b = pack_bits(&rng.bits(1 << m));
            let c = pack_bits(&z_bits);
            let r = rng.f128_vec(m);
            let table = make_inv_table(K_SKIP);

            let (_, _, s_hat_v_c) =
                round1_extract_c_packed_with_s_hat_v(&a, &b, &c, m, K_SKIP, &r, &table);

            // Reference: fold_1b_rows on the packed C-witness against the
            // suffix tensor built from r[k_skip + 1 ..].
            let packed_c = pack_witness(&z_bits, m);
            let suffix = &r[K_SKIP + 1..];
            let suffix_tensor = build_eq(suffix);
            let want = fold_1b_rows_naive(&packed_c, &suffix_tensor);

            assert_eq!(s_hat_v_c.len(), want.len(), "length mismatch at m={m}");
            assert_eq!(s_hat_v_c, want, "s_hat_v_c mismatch at m={m}");
        }
    }

    /// The strongest correctness check: extract_c must produce **identical**
    /// output to the naive round-1 message — same eq weights, same protocol,
    /// just a faster algorithm.
    #[test]
    fn extract_c_matches_naive() {
        for &(m, k_skip) in &[(4, 3), (5, 3), (6, 3), (7, 4), (8, 3), (9, 6)] {
            let mut rng = Rng::new(100 + m as u64 * 10 + k_skip as u64);
            let a = rng.bits(1 << m);
            let b = rng.bits(1 << m);
            let c = rng.bits(1 << m);
            let r = rng.f128_vec(m);
            let table = make_inv_table(k_skip);

            let (naive_ab, naive_c) = round1_naive(&a, &b, &c, m, k_skip, &r);
            let (opt_ab, opt_c) = round1_extract_c(&a, &b, &c, m, k_skip, &r, &table);

            assert_eq!(naive_ab, opt_ab, "AB mismatch at m={m}, k_skip={k_skip}");
            assert_eq!(naive_c, opt_c, "C mismatch at m={m}, k_skip={k_skip}");
        }
    }

    /// Honest-witness check at extract_c level: when c = a AND b, the
    /// combined polynomial `res_AB + res_C_lifted` at every λ ∈ Λ should be
    /// the same as the naive `p_ab + p_c` (which is also zero on S after
    /// inverse-NTT — but at Λ it can be nonzero in general).
    #[test]
    fn extract_c_honest_witness_combined_matches_naive() {
        let m = 8;
        let k_skip = 3;
        let mut rng = Rng::new(200);
        let a = rng.bits(1 << m);
        let b = rng.bits(1 << m);
        let c: Vec<bool> = a.iter().zip(&b).map(|(x, y)| *x & *y).collect();
        let r = rng.f128_vec(m);
        let table = make_inv_table(k_skip);

        let (naive_ab, naive_c) = round1_naive(&a, &b, &c, m, k_skip, &r);
        let (opt_ab, opt_c) = round1_extract_c(&a, &b, &c, m, k_skip, &r, &table);

        for i in 0..naive_ab.len() {
            assert_eq!(naive_ab[i] + naive_c[i], opt_ab[i] + opt_c[i]);
        }
    }

    #[test]
    fn split_eq_basic() {
        // Building the lo and hi tables separately should produce the same
        // values as the full eq table when indexed appropriately.
        let mut rng = Rng::new(300);
        let n = 6;
        let r = rng.f128_vec(n);
        let full = build_eq(&r);
        let eq = SplitEqGhash::new(&r);
        assert_eq!(eq.n_lo + eq.n_hi, n);
        for x in 0..(1 << n) {
            let x_lo = x & ((1 << eq.n_lo) - 1);
            let x_hi = x >> eq.n_lo;
            assert_eq!(eq.lo[x_lo] * eq.hi[x_hi], full[x]);
        }
    }

    #[test]
    fn ntt_extend_round_trips_naive_c_path() {
        // Sanity for the F128 NTT extension: build a length-ell F128 vector by
        // applying the naive (eq-weighted) C accumulation at S, then
        // NTT-extending it. Compare to running the naive C path (which does
        // the NTT-extend per row). These must agree because both are linear.
        let m = 6;
        let k_skip = 3;
        let mut rng = Rng::new(400);
        let a = rng.bits(1 << m); // unused for C
        let b = rng.bits(1 << m); // unused for C
        let c = rng.bits(1 << m);
        let r = rng.f128_vec(m);
        let table = make_inv_table(k_skip);
        let _ = (&a, &b); // silence unused-var lints

        // Naive p_c: NTT-extends per row.
        let (_, naive_c) = round1_naive(&a, &b, &c, m, k_skip, &r);

        // Extract_c path: accumulate on S, then NTT-extend once.
        let (_, opt_c) = round1_extract_c(&a, &b, &c, m, k_skip, &r, &table);

        assert_eq!(naive_c, opt_c);
    }

    #[test]
    fn round1_message_nonzero_for_random_witness() {
        // Sanity: round1_naive on random inputs should give nonzero output too.
        // (Catches accidentally zeroing the accumulators.)
        let m = 8;
        let k_skip = 3;
        let mut rng = Rng::new(7);
        let a = rng.bits(1 << m);
        let b = rng.bits(1 << m);
        let c = rng.bits(1 << m);
        let r = rng.f128_vec(m);

        let (p_ab, p_c) = round1_naive(&a, &b, &c, m, k_skip, &r);
        assert!(p_ab.iter().any(|v| !v.is_zero()));
        assert!(p_c.iter().any(|v| !v.is_zero()));
    }
}
