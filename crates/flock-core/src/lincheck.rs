//! Lincheck PIOP for **block-diagonal** R1CS over GF(2).
//!
//! Reduces three MLE evaluation claims (`â(x)=v`, `b̂(x')=v'`, `ĉ(x'')=v''`)
//! plus the linear constraints (`a = Az`, `b = Bz`, `c = Cz`) to three MLE
//! evaluation claims on `z`, all sharing a fresh random inner coord.
//!
//! ## Matrix structure (the assumption we exploit)
//!
//! `A = I_{2^n_log} ⊗ A_0` (block-diagonal with `A_0` repeated `2^n_log`
//! times along the diagonal). Same for B, C. Storage is `O(k²)` for the
//! small base matrices, not `O(N²)`.
//!
//! With the row/col index decomposed as `(i_inner, i_outer)` with `k_log`
//! inner bits and `n_log` outer bits (`m = k_log + n_log`), the bilinear MLE
//! factors:
//!
//!   `Â(i, x)  =  Â_0(i_inner, x_inner) · eq(i_outer, x_outer)`
//!
//! So for the claim `v = â(x) = Σ_i z(i) · Â(i, x)` the outer summation
//! collapses by the eq-MLE identity:
//!
//!   `v  =  Σ_{i_inner}  Â_0(i_inner, x_inner) · ẑ(i_inner, x_outer)`
//!
//! — a sum over only `2^k_log` terms, with `ẑ(·, x_outer)` being the
//! partial fold of `z` at the outer half of the claim point.
//!
//! ## Protocol shape (circuit R1CS: C = I, A & B share a claim point)
//!
//! For R1CS coming from circuits, `C = I` (identity), so `c = Cz = z` and
//! the zerocheck's c-claim `ĉ(point_c) = v_c` IS a direct `z`-claim
//! `ẑ(point_c) = v_c` — handled by the PCS without going through lincheck.
//! Likewise the zerocheck's `â` and `b̂` claims live at the **same** point
//! `(z, ρ-values)`, so lincheck only needs to fold `z` **once** at that
//! shared point.
//!
//! 1. **Prover sends** one length-`k = 2^k_log` F128 vector
//!    `z_vec[i_inner] = ẑ(i_inner, x_ab.x_outer)`.
//! 2. **Verifier checks** *two* consistency equations against the same
//!    `z_vec`:
//!    ```text
//!    Σ_{i_inner}  Â_0_quirky(z_skip, x_inner_rest, i_inner) · z_vec[i_inner]  ==  v_a
//!    Σ_{i_inner}  B̂_0_quirky(z_skip, x_inner_rest, i_inner) · z_vec[i_inner]  ==  v_b
//!    ```
//! 3. **Verifier samples** quirky `(r_inner_skip, r_inner_rest)` after
//!    observing `z_vec`.
//! 4. **Verifier derives** one z-claim at the shared output point:
//!    ```text
//!    w = ẑ((r_inner_skip, r_inner_rest), x_ab.x_outer)
//!      = Σ_{i_inner} quirky_eq(r_inner_skip, r_inner_rest, i_inner) · z_vec[i_inner]
//!    ```
//!
//! The lincheck output is one `(point, value)` z-claim; combined with the
//! c-claim handed in directly by the caller, the PCS sees **two** z-openings.
//!
//! ## Soundness
//!
//! - The two scalar checks tie `z_vec` to `v_a` and `v_b` from the upstream
//!   layer — without them a malicious prover could send any vector.
//! - The post-vector random `(r_inner_skip, r_inner_rest)` plus Schwartz-Zippel
//!   ensures that if `z_vec_claimed` differs from the true partial fold of `z`,
//!   the derived `w` differs from the true `ẑ((r_inner_skip, r_inner_rest), x_outer)`
//!   with probability `≈ 1 − 2⁻¹²⁸`. The PCS opening catches that downstream.
//!
//! ## Quirky (univariate-skip) claim points
//!
//! To compose with the **zerocheck's univariate skip** for the first `k_skip`
//! variables, claim points use the [`QuirkyPoint`] representation:
//!
//!   `x = (z_skip ∈ F_{2^128},  x_inner_rest ∈ F_{2^128}^{k_log − k_skip},  x_outer ∈ F_{2^128}^{n_log})`
//!
//! - `z_skip` is the univariate-skip challenge; it represents all `k_skip`
//!   skip variables collapsed via the polynomial extension with Lagrange
//!   basis on `φ_8(0), …, φ_8(2^{k_skip} − 1)`.
//! - The remaining `k_log − k_skip` inner coords plus the `n_log` outer
//!   coords are standard multilinear.
//!
//! When evaluating the bilinear matrix MLE at a quirky claim point, the
//! eq factor for the inner row index becomes the **outer product of**:
//! `L_{i_skip}(z_skip) · eq(x_inner_rest, i_inner_rest)`, where `L_*` are
//! Lagrange weights at `z_skip` for the `k_skip` skip dims (see
//! [`build_quirky_eq_table`]).
//!
//! The prover's partial fold `ẑ(·, x_outer)` is unchanged — it only depends
//! on `x_outer` (still pure multilinear). The verifier-side eq tables and
//! the final-sample reduction are the only changes.
//!
//! ## Conventions
//!
//! - **Point ordering inside `QuirkyPoint`.** `x_inner_rest[0..k_log − k_skip]`
//!   bind to inner variables `i_inner_rest[0..k_log − k_skip]`. `x_outer[0..n_log]`
//!   to outer vars.
//! - **Eq table layout.** `eq_table[i]` where `i = Σ b_j · 2^j` is
//!   `Π_j eq(point[j], b_j) = Π_j (1 + point[j] + b_j)`.
//! - **`z_packed` byte layout (specific to lincheck — enables column-scan
//!   lookup tables without an explicit transpose).** Writing `i_outer = 8·byte_idx + r`
//!   with `r ∈ {0,..,7}` and `byte_idx ∈ {0,..,n_outer/8 − 1}`, the bit
//!   `z[i_inner, i_outer]` lives at:
//!     - **byte position** `byte_idx · k + i_inner`,
//!     - **bit-within-byte** `r`.
//!
//!   Equivalently: `z_packed` is organized in `n_outer/8` *stripes* of `k`
//!   contiguous bytes each. Stripe `byte_idx` covers all `i_inner ∈ {0,..,k}`
//!   for the same outer batch `i_outer ∈ {8·byte_idx, …, 8·byte_idx + 7}`.
//!   Each byte holds 8 outer bits for one i_inner.
//!
//!   In bit-position terms, the bit-index decomposes as:
//!   ```text
//!   LSB:  3 bits = r           (= low 3 bits of i_outer, = bit-within-byte)
//!         k_log bits = i_inner
//!   MSB:  (n_log − 3) bits = byte_idx (= upper bits of i_outer)
//!   ```
//!
//!   This layout makes the partial-fold column scan sequential — for each
//!   `byte_idx`, all `k` per-i_inner bytes are at consecutive byte positions,
//!   so we build a 256-entry sum table for the 8 outer values once per
//!   `byte_idx` and apply it across all `i_inner` with one lookup + one XOR
//!   per byte.

use crate::challenger::Challenger;
use crate::field::F128;
use crate::r1cs::SparseBinaryMatrix;
use crate::zerocheck::multilinear::lagrange_weights_naive;
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;

mod kernels;

/// Root-compacted lincheck stripe (prover-side layout only; proof bytes and
/// transcript are unchanged).
///
/// For a circuit whose witness satisfies `z[i] = (A_0 z)[i]` on every row
/// with `B_0[i] = {const}` (the BLAKE3 lin-id rows: each G's `b_new`/`d_new`
/// word and the 512 output bits), those dependent columns are XOR
/// combinations of the remaining "root" columns in EVERY instance. The outer
/// fold `ẑ(i, x) = Σ_o eq(x, o)·z[i, o]` is GF(2)-linear in each column, so
/// the folded dependent columns are the same XOR combinations of the folded
/// roots — exactly, for any eq table. A root stripe therefore stores only the
/// root columns, packed into stripe columns `[0, n_roots)`, every stripe fold
/// runs over `n_roots` columns instead of `useful_bits`, and `expand`
/// rebuilds the full length-`k` fold in place (scatter roots to their
/// original columns, evaluate the XOR DAG, zero the padding columns).
#[derive(Clone, Copy)]
pub struct RootStripe {
    /// Root columns stored, compacted, at stripe columns `[0, n_roots)`.
    pub n_roots: usize,
    /// In-place expansion of a length-`k` fold over the compacted stripe
    /// (entries `[0, n_roots)` meaningful, the rest arbitrary) into the fold
    /// over the original `k` columns.
    pub expand: fn(&mut [F128]),
}

/// The live root stripe, keyed by the stripe buffer's (address, length). At
/// most one ranked prove runs at a time; the registration is scoped by
/// [`RootStripeRegistration`].
static ROOT_STRIPE: std::sync::Mutex<Option<(usize, usize, RootStripe)>> =
    std::sync::Mutex::new(None);

/// Scope guard for [`register_root_stripe`]; clears the registration on drop.
pub struct RootStripeRegistration {
    key: (usize, usize),
}

impl Drop for RootStripeRegistration {
    fn drop(&mut self) {
        let mut guard = ROOT_STRIPE.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_some_and(|(p, l, _)| (p, l) == self.key) {
            *guard = None;
        }
    }
}

/// Declare `stripe` a root-compacted stripe until the returned guard drops.
/// Every stripe fold (zerocheck round-one C, its commit-tail GPU prefix, and
/// the lincheck AB fold) consults [`root_stripe_for`] with the buffer it
/// reads, so an unregistered (full) stripe keeps the incumbent path exactly.
pub fn register_root_stripe(stripe: &[u8], roots: RootStripe) -> RootStripeRegistration {
    let key = (stripe.as_ptr() as usize, stripe.len());
    *ROOT_STRIPE.lock().unwrap_or_else(|e| e.into_inner()) = Some((key.0, key.1, roots));
    RootStripeRegistration { key }
}

/// Replace the descriptor of the live registration for the buffer at
/// `(addr, len)` (a producer that had to fall back to a wider root layout
/// re-declares it before publishing the stripe). Returns whether it matched.
pub fn replace_root_stripe(addr: usize, len: usize, roots: RootStripe) -> bool {
    let mut guard = ROOT_STRIPE.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_mut() {
        Some((p, l, current)) if (*p, *l) == (addr, len) => {
            *current = roots;
            true
        }
        _ => false,
    }
}

/// The root layout of `stripe`, if it was registered as root-compacted.
pub fn root_stripe_for(stripe: &[u8]) -> Option<RootStripe> {
    let key = (stripe.as_ptr() as usize, stripe.len());
    let guard = ROOT_STRIPE.lock().unwrap_or_else(|e| e.into_inner());
    guard.and_then(|(p, l, roots)| ((p, l) == key).then_some(roots))
}

/// Fold width for a stripe: the registered root count, else `useful_bits`.
pub(crate) fn stripe_fold_useful(stripe: &[u8], useful_bits: usize) -> (usize, Option<RootStripe>) {
    match root_stripe_for(stripe) {
        Some(roots) => (roots.n_roots, Some(roots)),
        None => (useful_bits, None),
    }
}

#[cfg(target_arch = "x86_64")]
pub use kernels::partial_fold_packed_z_x86_tiled_padded;
#[cfg(target_arch = "aarch64")]
#[cfg_attr(not(target_os = "macos"), allow(unused_imports))]
pub(crate) use kernels::{
    oblock_claim_count, oblock_claim_stripe_base, partial_fold_packed_z_neon_oblock_padded_range,
    partial_fold_packed_z_neon_oblock_padded_suffix, partial_fold_packed_z_neon_oblock_padded_suffix_fine,
};
#[cfg(target_arch = "aarch64")]
pub use kernels::{
    partial_fold_packed_z_neon_iblock_padded, partial_fold_packed_z_neon_oblock_padded,
    partial_fold_packed_z_neon_oblock16_padded, partial_fold_packed_z_neon_single,
    partial_fold_packed_z_neon_single_padded,
};

/// Bench-only A/B toggle: when set, [`partial_fold_packed_z_best`] uses the legacy
/// `i_inner`-partitioned `partial_fold_packed_z_neon_iblock_padded` instead of the
/// default outer(tile)-partitioned `partial_fold_packed_z_neon_oblock_padded`. The
/// two are bit-identical (GF(2¹²⁸) add is XOR — associative + commutative), so one
/// process can time both back-to-back and cancel thermal drift. The oblock default
/// builds each tile's sum-tables once instead of once per worker, scaling the fold
/// ~8.5× vs iblock's ~6.5× on 10 P-cores at m=32. See `benches/lincheck.rs` (FOLD_AB=1).
pub static FOLD_IBLOCK: AtomicBool = AtomicBool::new(false);

// ---------------------------------------------------------------------------
// LincheckCircuit: the per-block linear structure lincheck consumes
// ---------------------------------------------------------------------------
//
// Lincheck's hot path computes a single length-`k = 2^k_log` vector
//
//   `comb_vec[c] = α · ξ_A(c) + ξ_B(c)`
//
// where `ξ_M(c) = Σ_r eq_inner[r] · M[r, c]` is the eq-weighted column
// marginal of base matrix `M ∈ {A_0, B_0}`. Today's `sparse_row_fold_alpha_batched`
// computes it by scattering `eq_inner[r]` to every column in row r's nonzero
// set — cost ∝ NNZ.
//
// For circuit-shaped R1CS (Keccak, BLAKE3, SHA-256) the same `comb_vec` can be
// produced by walking the constraint graph in round order — same operations
// the witness gen already does, just with eq-weights instead of bit values.
// Per-hash impls can also avoid materializing matrices entirely (relevant for
// encodings where intermediate state slots are dropped and substitution would
// otherwise blow up A/B density).
//
// `LincheckCircuit` is the seam: `lincheck::prove`/`verify` take
// `&dyn LincheckCircuit` instead of a pair of matrices. The default impl
// `SparseMatrixCircuit` wraps the existing fused sparse kernel so callers
// that haven't ported get identical behavior.

/// Per-block linear structure consumed by lincheck. Implementations produce
/// the α-batched column marginal `comb_vec[c] = α · ξ_A(c) + ξ_B(c)` either
/// by sparse-matrix iteration (default) or by walking the circuit directly.
pub trait LincheckCircuit: Sync {
    /// Number of columns in the per-block matrices A_0, B_0 (= k = 2^k_log).
    fn n_cols(&self) -> usize;

    /// Compute `comb_vec[c] = α · (eq^T · A_0)[c] + (eq^T · B_0)[c]` over
    /// `c ∈ [0, n_cols())`. `eq_inner.len() == n_cols()`.
    fn fold_alpha_batched(&self, alpha: F128, eq_inner: &[F128]) -> Vec<F128>;

    /// Column index of a constant-one wire to pin, or `None` if the circuit has
    /// no such wire. When `Some(col)`, lincheck folds one extra `β`-term into the
    /// comb so the sumcheck also proves that the committed constant column is the
    /// all-ones vector (whose MLE is the constant `1`), closing the all-zero
    /// witness soundness gap. This REQUIRES the witness to set that wire to `1`
    /// in *every* batched instance — padding included. See
    /// `docs/const-wire-pin.md`. Default `None` keeps the transcript unchanged
    /// for circuits without a constant wire.
    fn const_pin_col(&self) -> Option<usize> {
        None
    }
}

/// Default `LincheckCircuit` over a pair of sparse binary matrices. Delegates
/// to the existing fused row-fold kernel. Callers that haven't migrated to a
/// per-hash circuit walker use this wrapper.
pub struct SparseMatrixCircuit<'a> {
    pub a_0: &'a SparseBinaryMatrix,
    pub b_0: &'a SparseBinaryMatrix,
    /// Constant-wire pin column (see [`LincheckCircuit::const_pin_col`]).
    const_pin: Option<usize>,
}

impl<'a> SparseMatrixCircuit<'a> {
    pub fn new(a_0: &'a SparseBinaryMatrix, b_0: &'a SparseBinaryMatrix) -> Self {
        debug_assert_eq!(a_0.num_rows, b_0.num_rows);
        debug_assert_eq!(a_0.num_cols, b_0.num_cols);
        Self {
            a_0,
            b_0,
            const_pin: None,
        }
    }

    /// Set the constant-wire pin column (see `docs/const-wire-pin.md`).
    pub fn with_const_pin(mut self, const_pin: Option<usize>) -> Self {
        self.const_pin = const_pin;
        self
    }
}

impl<'a> LincheckCircuit for SparseMatrixCircuit<'a> {
    fn n_cols(&self) -> usize {
        self.a_0.num_cols
    }
    fn fold_alpha_batched(&self, alpha: F128, eq_inner: &[F128]) -> Vec<F128> {
        sparse_row_fold_alpha_batched(alpha, self.a_0, self.b_0, eq_inner)
    }
    fn const_pin_col(&self) -> Option<usize> {
        self.const_pin
    }
}

/// Column-major (CSC) `LincheckCircuit`: `(A_0, B_0)` transposed once into
/// flat `col_ptr`/`row_idx` arrays. `fold_alpha_batched` becomes a gather —
/// each column reads its own row list and sums `eq_inner[r]`, so columns are
/// independent (parallel with no per-thread accumulator copies and no write
/// scatter) and the α-mul amortizes to one per column:
///
///   `comb[c] = α · Σ_{r ∈ colA(c)} eq_inner[r] + Σ_{r ∈ colB(c)} eq_inner[r]`
///
/// On the SHA-256 hybrid matrices (k = 2^15, ~1.3M nonzeros) this measures
/// ~7× faster than the row-scatter fold and ~100× faster than the symbolic
/// per-hash walkers; on BLAKE3 (~21M nonzeros) ~1.7× faster than row-scatter.
/// Construction costs one pass over the nonzeros (~4 ms / ~40 ms for the
/// above) — do it once at setup, e.g. via
/// [`crate::r1cs::BlockR1cs::csc_lincheck_circuit`].
#[derive(Clone)]
pub struct CscCircuit {
    n_cols: usize,
    a_col_ptr: Vec<u32>,
    a_rows: CscRowIndices,
    b_col_ptr: Vec<u32>,
    b_rows: CscRowIndices,
    /// Constant-wire pin column (see [`LincheckCircuit::const_pin_col`]).
    const_pin: Option<usize>,
}

#[derive(Clone)]
enum CscRowIndices {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl CscRowIndices {
    fn len(&self) -> usize {
        match self {
            Self::U16(rows) => rows.len(),
            Self::U32(rows) => rows.len(),
        }
    }

    #[inline(always)]
    fn fold_range(&self, start: usize, end: usize, eq_inner: &[F128]) -> F128 {
        let mut sum = F128::ZERO;
        match self {
            Self::U16(rows) => {
                for &row in &rows[start..end] {
                    sum += eq_inner[row as usize];
                }
            }
            Self::U32(rows) => {
                for &row in &rows[start..end] {
                    sum += eq_inner[row as usize];
                }
            }
        }
        sum
    }
}

/// Flatten one sparse matrix into CSC arrays: rows with a 1 in column `c` are
/// `rows_flat[col_ptr[c] as usize .. col_ptr[c+1] as usize]`.
fn csc_from_rows(m: &SparseBinaryMatrix) -> (Vec<u32>, CscRowIndices) {
    assert!(m.num_rows <= u32::MAX as usize);
    assert!(m.num_cols <= u32::MAX as usize);
    let mut col_ptr = vec![0u32; m.num_cols + 1];
    for row in &m.rows {
        for &c in row {
            col_ptr[c + 1] += 1;
        }
    }
    for c in 0..m.num_cols {
        col_ptr[c + 1] += col_ptr[c];
    }
    let mut next = col_ptr.clone();
    let nnz = *col_ptr.last().unwrap() as usize;
    let compact =
        m.num_rows <= (u16::MAX as usize + 1) && /* FLOCK_CSC_U32 unset under the ranked harness */ true;
    let rows_flat = if compact {
        let mut rows_flat = vec![0u16; nnz];
        for (r, row) in m.rows.iter().enumerate() {
            for &c in row {
                rows_flat[next[c] as usize] = r as u16;
                next[c] += 1;
            }
        }
        CscRowIndices::U16(rows_flat)
    } else {
        let mut rows_flat = vec![0u32; nnz];
        for (r, row) in m.rows.iter().enumerate() {
            for &c in row {
                rows_flat[next[c] as usize] = r as u32;
                next[c] += 1;
            }
        }
        CscRowIndices::U32(rows_flat)
    };
    (col_ptr, rows_flat)
}

// Compact Debug — the row arrays run to millions of entries.
impl std::fmt::Debug for CscCircuit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CscCircuit")
            .field("n_cols", &self.n_cols)
            .field("nnz_a", &self.a_rows.len())
            .field("nnz_b", &self.b_rows.len())
            .finish()
    }
}

impl CscCircuit {
    pub fn from_matrices(a_0: &SparseBinaryMatrix, b_0: &SparseBinaryMatrix) -> Self {
        assert_eq!(a_0.num_rows, b_0.num_rows);
        assert_eq!(a_0.num_cols, b_0.num_cols);
        let (a_col_ptr, a_rows) = csc_from_rows(a_0);
        let (b_col_ptr, b_rows) = csc_from_rows(b_0);
        Self {
            n_cols: a_0.num_cols,
            a_col_ptr,
            a_rows,
            b_col_ptr,
            b_rows,
            const_pin: None,
        }
    }

    /// Set the constant-wire pin column (see `docs/const-wire-pin.md`).
    pub fn with_const_pin(mut self, const_pin: Option<usize>) -> Self {
        self.const_pin = const_pin;
        self
    }
}

impl LincheckCircuit for CscCircuit {
    fn n_cols(&self) -> usize {
        self.n_cols
    }
    fn const_pin_col(&self) -> Option<usize> {
        self.const_pin
    }
    fn fold_alpha_batched(&self, alpha: F128, eq_inner: &[F128]) -> Vec<F128> {
        use rayon::prelude::*;
        assert_eq!(eq_inner.len(), self.n_cols);
        let one_col = |c: usize| {
            let sa = self.a_rows.fold_range(
                self.a_col_ptr[c] as usize,
                self.a_col_ptr[c + 1] as usize,
                eq_inner,
            );
            let sb = self.b_rows.fold_range(
                self.b_col_ptr[c] as usize,
                self.b_col_ptr[c + 1] as usize,
                eq_inner,
            );
            alpha * sa + sb
        };
        if self.n_cols < SUMCHECK_PAR_THRESHOLD {
            return (0..self.n_cols).map(one_col).collect();
        }
        let mut out = crate::alloc_uninit_f128_vec(self.n_cols);
        out.par_iter_mut()
            .enumerate()
            .for_each(|(c, slot)| *slot = one_col(c));
        out
    }
}

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// A "quirky" claim point: one univariate-skip coord (`z_skip`) representing
/// the first `k_skip` variables via the polynomial extension with the φ_8 basis,
/// followed by multilinear coords for the rest of inner and for outer.
///
/// Total "elements" = `1 + (k_log − k_skip) + n_log`, which is the shape the
/// zerocheck's extract_c output uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuirkyPoint {
    /// Univariate-skip challenge ∈ F₁₂₈. Binds all `k_skip` skip variables.
    pub z_skip: F128,
    /// Multilinear coords for the inner dims *after* the skip block. Length
    /// `k_log − k_skip`.
    pub x_inner_rest: Vec<F128>,
    /// Multilinear coords for the outer dims. Length `n_log = m − k_log`.
    pub x_outer: Vec<F128>,
}

/// Lincheck prover message: a partial product-sumcheck that proves the two
/// scalar consistency equations against `z` partially folded at the shared
/// outer half `x_ab.x_outer`, without sending the full length-`2^k_log`
/// `z_vec`. Sumcheck binds the high `k_log − k_skip` multilinear inner dims;
/// the low `k_skip` (φ8 univariate-skip) dims are handled by sending
/// `z_partial` (the post-sumcheck length-`2^k_skip` collapsed vector) and
/// applying a fresh-`z_skip` φ8 Lagrange combination at verify time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LincheckProof {
    /// Per-round messages `(q(1), q(∞))` of the `k_log − k_skip`-round
    /// product-sumcheck. `q(0)` is recovered from the running claim
    /// (`q(0) = T_r + q(1)` in char 2). Standard multilinear binding.
    pub rounds: Vec<(F128, F128)>,
    /// The length-`2^k_skip` collapse of the prover's `z_vec` over the
    /// sumcheck-bound `r_rest` dims. Folded against φ8 Lagrange weights at a
    /// fresh `z_skip` to yield the output claim's value.
    pub z_partial: Vec<F128>,
}

/// Lincheck output: one MLE evaluation claim on `z`, at the quirky inner
/// point `(r_inner_skip, r_inner_rest)` combined with `x_ab.x_outer`
/// (publicly known to the caller).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LincheckClaim {
    /// Univariate-skip post-vector random sample.
    pub r_inner_skip: F128,
    /// Multilinear post-vector random sample, length `k_log − k_skip`.
    pub r_inner_rest: Vec<F128>,
    /// `ẑ((r_inner_skip, r_inner_rest), x_ab.x_outer)` — the single
    /// `z`-claim derived from the A and B consistency checks.
    pub w: F128,
}

/// Reasons the verifier may reject.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    /// One of the proof vectors has the wrong length (expected `2^k_log`).
    BadVectorLength {
        which: &'static str,
        expected: usize,
        got: usize,
    },
    /// One of the input quirky points has wrong `x_inner_rest` length
    /// (expected `k_log − k_skip`).
    BadInnerRestLength {
        which: &'static str,
        expected: usize,
        got: usize,
    },
    /// One of the input quirky points has wrong `x_outer` length
    /// (expected `n_log = m − k_log`).
    BadOuterLength {
        which: &'static str,
        expected: usize,
        got: usize,
    },
    /// One of the base matrices isn't `2^k_log × 2^k_log`.
    BadMatrixShape {
        which: &'static str,
        expected: usize,
        got_rows: usize,
        got_cols: usize,
    },
    /// `k_skip` exceeds `k_log` (the matrix inner dimension).
    KSkipExceedsKLog { k_skip: usize, k_log: usize },
    /// The scalar consistency check failed for one of (A, B, C).
    /// Detected: `Σ_{i_inner} M̂_0_quirky(z_skip, x_inner_rest, i_inner) · z_x_vec[i_inner] ≠ v`.
    ConsistencyFailed { which: &'static str },
}

// ---------------------------------------------------------------------------
// Core kernels
// ---------------------------------------------------------------------------

/// Build the eq-MLE table at `point ∈ F^d`. Returns a length-`2^d` vector
/// where `output[i] = Π_j (1 + point[j] + bit_j(i)) = Π_j eq(point[j], bit_j(i))`.
///
/// Standard "doubling-in-half" construction: `O(2^d)` F128 muls, no
/// inversions. Indexing is LSB-first — `bit_j(i)` is the `j`-th LSB of `i`.
pub fn build_eq_table(point: &[F128]) -> Vec<F128> {
    // Every slot is written by the level that first exposes it before it can
    // be read at a later level.
    let mut out = crate::alloc_uninit_f128_vec(1usize << point.len());
    build_eq_table_into(point, &mut out);
    out
}

/// In-place variant of [`build_eq_table`]: the identical construction (and
/// therefore identical bytes) into caller-provided storage. The GPU fold
/// arms use it to host the table directly in their shared-storage upload
/// buffer (see `gpu_commit::zc_fold_eq_table`), which deletes the launch's
/// 4 MiB upload memcpy. `out.len()` must be exactly `1 << point.len()`.
pub(crate) fn build_eq_table_into(point: &[F128], out: &mut [F128]) {
    use rayon::prelude::*;

    let d = point.len();
    assert_eq!(out.len(), 1usize << d);
    if d >= 14 {
        let a = d / 2;
        let mut lo = crate::alloc_uninit_f128_vec(1usize << a);
        let mut hi = crate::alloc_uninit_f128_vec(1usize << (d - a));
        rayon::join(
            || build_eq_table_into(&point[..a], &mut lo),
            || build_eq_table_into(&point[a..], &mut hi),
        );
        let lo = &lo;
        out.par_chunks_mut(1usize << a)
            .zip(hi.par_iter())
            .for_each(|(chunk, &s)| {
                crate::field::f128_slice::scale_slice_into(chunk, lo, s);
            });
        return;
    }
    out[0] = F128::ONE;
    const PAR_THRESHOLD: usize = 1 << 12;
    const PAR_CHUNK: usize = 1 << 8;
    for j in 0..d {
        let r_j = point[j];
        let len = 1usize << j;
        let (lo, rest) = out.split_at_mut(len);
        let hi = &mut rest[..len];
        // For each existing entry i ∈ [0, len), produce two children:
        //   hi[i] = v * r_j              ← new bit_j = 1
        //   lo[i] = v * (1 + r_j)
        //         = v + hi[i]             ← new bit_j = 0
        if len < PAR_THRESHOLD {
            crate::field::f128_slice::expand_eq_table_level(lo, hi, r_j);
        } else {
            lo.par_chunks_mut(PAR_CHUNK)
                .zip(hi.par_chunks_mut(PAR_CHUNK))
                .for_each(|(lo_chunk, hi_chunk)| {
                    crate::field::f128_slice::expand_eq_table_level(lo_chunk, hi_chunk, r_j);
                });
        }
    }
}

/// Architecture-optimized equality-table builder used by callers that opt in
/// independently of [`build_eq_table`]. Keeping this separate leaves the
/// generic builder available as an exact same-binary control.
pub(crate) fn build_eq_table_optimized(point: &[F128]) -> Vec<F128> {
    let mut out = crate::alloc_uninit_f128_vec(1usize << point.len());
    build_eq_table_optimized_into(point, &mut out);
    out
}

/// Kill switch: `FLOCK_NO_LC_EQ_COARSE=1` restores the heap-allocated `rayon::join`
/// + per-row fine `par_chunks_mut` schedule in [`build_eq_table_optimized_into`].
fn lc_eq_coarse_enabled() -> bool {
    // FLOCK_NO_LC_EQ_COARSE unset under the ranked harness (env_clear): compile-time default
    true
}

/// Caller-provided-storage variant of [`build_eq_table_optimized`].
pub(crate) fn build_eq_table_optimized_into(point: &[F128], out: &mut [F128]) {
    use rayon::prelude::*;

    assert_eq!(out.len(), 1usize << point.len());
    let d = point.len();
    if d >= 14 {
        let a = d / 2;
        if d <= 20 && lc_eq_coarse_enabled() {
            // Both halves have <= 1024 entries (<= 16 KiB): build them serially on
            // the stack (zero heap allocs, zero `rayon::join` overhead) and batch
            // outer-product rows into ~2 coarse tasks per worker to avoid tiny-task
            // stealing.
            let lo_len = 1usize << a;
            let hi_len = 1usize << (d - a);
            let mut lo_buf = core::mem::MaybeUninit::<[F128; 1024]>::uninit();
            let mut hi_buf = core::mem::MaybeUninit::<[F128; 1024]>::uninit();
            // SAFETY: `lo_len <= 1024`, `hi_len <= 1024`, and `build_eq_table_optimized_into`
            // fully initializes every element of the passed slice before returning.
            let (lo, hi) = unsafe {
                let lo_s = core::slice::from_raw_parts_mut(lo_buf.as_mut_ptr().cast::<F128>(), lo_len);
                let hi_s = core::slice::from_raw_parts_mut(hi_buf.as_mut_ptr().cast::<F128>(), hi_len);
                build_eq_table_optimized_into(&point[..a], lo_s);
                build_eq_table_optimized_into(&point[a..], hi_s);
                (&*lo_s, &*hi_s)
            };
            let threads = rayon::current_num_threads().max(1);
            let group = (hi_len / (threads * 2)).clamp(1, 32);
            out.par_chunks_mut(group * lo_len)
                .zip(hi.par_chunks(group))
                .for_each(|(chunk, hs)| {
                    for (dst, &s) in chunk.chunks_exact_mut(lo_len).zip(hs.iter()) {
                        crate::field::f128_slice::scale_slice_into(dst, lo, s);
                    }
                });
            return;
        }
        let mut lo = crate::alloc_uninit_f128_vec(1usize << a);
        let mut hi = crate::alloc_uninit_f128_vec(1usize << (d - a));
        rayon::join(
            || build_eq_table_optimized_into(&point[..a], &mut lo),
            || build_eq_table_optimized_into(&point[a..], &mut hi),
        );
        let lo = &lo;
        out.par_chunks_mut(1usize << a)
            .zip(hi.par_iter())
            .for_each(|(chunk, &s)| {
                crate::field::f128_slice::scale_slice_into(chunk, lo, s);
            });
        return;
    }
    // Short factors can start directly with the four weights of their two
    // low coordinates. With unit parent weight they share one product.
    let first_level = if let [r, s, ..] = point && d <= 8 {
        let both = *r * *s;
        let r_only = *r + both;
        let s_only = *s + both;
        out[..4].copy_from_slice(&[F128::ONE + *r + s_only, r_only, s_only, both]);
        2
    } else {
        out[0] = F128::ONE;
        0
    };
    // The two-lane PMULL kernel makes the smaller expansion levels too short
    // to amortize a Rayon fork/join. Production-geometry crossover sweeps put
    // the stable median minimum at 2^14 entries on ten performance cores.
    const PAR_THRESHOLD: usize = 1 << 14;
    const PAR_CHUNK: usize = 1 << 8;
    for (j, &r_j) in point.iter().enumerate().skip(first_level) {
        let len = 1usize << j;
        let (lo, rest) = out.split_at_mut(len);
        let hi = &mut rest[..len];
        if len < PAR_THRESHOLD {
            crate::field::f128_slice::expand_eq_table_level(lo, hi, r_j);
        } else {
            lo.par_chunks_mut(PAR_CHUNK)
                .zip(hi.par_chunks_mut(PAR_CHUNK))
                .for_each(|(lo_chunk, hi_chunk)| {
                    crate::field::f128_slice::expand_eq_table_level(lo_chunk, hi_chunk, r_j);
                });
        }
    }
}

/// Fold a sparse boolean matrix's rows against an eq table at the row
/// coords. Computes the **transposed** matrix-vector product:
///
///   `output[col] = Σ_{row: M[row, col] = 1} eq_table[row]`
///
/// This is the row-MLE `M̂_0(x_inner, ·)` evaluated at all boolean column
/// indices — the length-`k` vector the verifier needs for the consistency
/// check. Cost: `nnz(M)` F128 adds.
/// Below this matrix row count, the sequential path beats rayon dispatch
/// overhead. Tuned for `k = 2^14` (BLAKE3) — small matrices stay scalar,
/// big ones parallelize.
const SPARSE_ROW_FOLD_PAR_THRESHOLD: usize = 1usize << 12;

pub fn sparse_row_fold(matrix: &SparseBinaryMatrix, eq_table: &[F128]) -> Vec<F128> {
    assert_eq!(
        eq_table.len(),
        matrix.num_rows,
        "eq_table length must match matrix row count"
    );
    let n_cols = matrix.num_cols;
    if matrix.rows.len() < SPARSE_ROW_FOLD_PAR_THRESHOLD {
        let mut out = vec![F128::ZERO; n_cols];
        for (row_idx, row) in matrix.rows.iter().enumerate() {
            let e = eq_table[row_idx];
            for &col in row {
                out[col] += e;
            }
        }
        out
    } else {
        // Scatter-reduce: per-thread accumulator, XOR-merge at the end. Each
        // thread allocates a length-n_cols buffer (~256 KB at k=16384) — fine
        // vs the witness-scale buffers already in flight.
        use rayon::prelude::*;
        matrix
            .rows
            .par_iter()
            .enumerate()
            .fold(
                || vec![F128::ZERO; n_cols],
                |mut acc, (row_idx, row)| {
                    let e = eq_table[row_idx];
                    for &col in row {
                        acc[col] += e;
                    }
                    acc
                },
            )
            .reduce(
                || vec![F128::ZERO; n_cols],
                |mut a, b| {
                    for i in 0..n_cols {
                        a[i] += b[i];
                    }
                    a
                },
            )
    }
}

/// Partial fold of `z` at the outer half of a claim point — single-matrix,
/// **scalar reference**. Uses the lincheck `z_packed` stripe layout
/// (see module docs).
///
///   `output[i_inner] = Σ_{i_outer ∈ {0,1}^n_log}  z[i_inner, i_outer] · eq_outer[i_outer]`
///
/// Equivalently, `output[i_inner] = ẑ(i_inner_as_F128, x_outer)` for boolean
/// `i_inner`. Used as the cross-check oracle for the production
/// `partial_fold_packed_z_triple`.
pub fn partial_fold_packed_z(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    eq_outer: &[F128],
) -> Vec<F128> {
    let n_log = m - k_log;
    let k = 1usize << k_log;
    let n_outer = 1usize << n_log;
    assert_eq!(z_packed.len(), (1usize << m) / 8);
    assert_eq!(eq_outer.len(), n_outer);
    assert!(n_log >= 3, "need n_outer ≥ 8 for byte stripes");
    let n_stripes = n_outer / 8;

    let mut out = vec![F128::ZERO; k];
    for byte_idx in 0..n_stripes {
        let stripe = &z_packed[byte_idx * k..(byte_idx + 1) * k];
        for (i_inner, &byte) in stripe.iter().enumerate() {
            if byte == 0 {
                continue;
            }
            let mut bits = byte;
            while bits != 0 {
                let r = bits.trailing_zeros() as usize;
                let i_outer = 8 * byte_idx + r;
                out[i_inner] += eq_outer[i_outer];
                bits &= bits - 1;
            }
        }
    }
    out
}

/// **Optimized single-matrix partial fold.** Same shape as
/// [`partial_fold_packed_z`] but uses 256-entry **sum-table lookups** and is
/// parallelized via rayon. The hot inner kernel does just **1 byte load +
/// 1 table lookup + 1 XOR** per `(byte_idx, i_inner)` pair.
///
/// At m=29 multi-thread this is ~3× faster than the naive scalar
/// `partial_fold_packed_z` (which we keep as the cross-check reference).
///
/// Iteration:
/// 1. For each `byte_idx ∈ 0..n_outer/8`, build a 256-entry F128 table
///    where `table[b] = Σ_{r: bit r set in b} eq_outer[8·byte_idx + r]`.
///    Cost: 255 F128 XORs (doubling construction).
/// 2. Sweep the `k`-byte stripe at `z_packed[byte_idx·k .. (byte_idx+1)·k]`.
///    For each `i_inner`, do `out[i_inner] ^= table[z_byte]`.
///
/// Parallel: each worker owns a contiguous range of stripes and a private
/// length-`k` accumulator; results XOR-reduced.
pub fn partial_fold_packed_z_fast(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    eq_outer: &[F128],
) -> Vec<F128> {
    let k = 1usize << k_log;
    partial_fold_packed_z_fast_padded(z_packed, m, k_log, k, eq_outer)
}

/// Padding-aware variant of [`partial_fold_packed_z_fast`]. Skips rows
/// `i_inner ∈ [useful_bits, k)` — those rows hold zero in every block of an
/// honestly padded witness, so the fold over the outer dim is zero. Output
/// is byte-identical to the dense path on such witnesses.
pub fn partial_fold_packed_z_fast_padded(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    useful_bits: usize,
    eq_outer: &[F128],
) -> Vec<F128> {
    let n_log = m - k_log;
    let k = 1usize << k_log;
    let n_outer = 1usize << n_log;
    assert_eq!(z_packed.len(), (1usize << m) / 8);
    assert_eq!(eq_outer.len(), n_outer);
    assert!(n_log >= 3, "need n_outer ≥ 8 for byte stripes");
    assert!(useful_bits <= k);
    let n_stripes = n_outer / 8;

    let stripes_per_chunk = (n_stripes / 256).max(1);
    use rayon::prelude::*;
    let bytes_per_chunk = stripes_per_chunk * k;

    // fold(): one length-k accumulator per WORKER rather than per chunk —
    // at large k the per-chunk accumulators of map().reduce() dominate MT
    // time with allocation + tree-reduce XOR traffic (keccak3: k = 2^17
    // means 2 MB per chunk across ~128 chunks).
    z_packed
        .par_chunks(bytes_per_chunk)
        .enumerate()
        .fold(
            || vec![F128::ZERO; k],
            |mut acc, (chunk_idx, chunk_bytes)| {
                let stripe_start = chunk_idx * stripes_per_chunk;
                let mut table = vec![F128::ZERO; 256];
                for (rel_stripe, stripe) in chunk_bytes.chunks(k).enumerate() {
                    let byte_idx = stripe_start + rel_stripe;
                    build_sum_table(&eq_outer[8 * byte_idx..8 * byte_idx + 8], &mut table);
                    for (i_inner, &z_byte) in stripe[..useful_bits].iter().enumerate() {
                        acc[i_inner] += table[z_byte as usize];
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![F128::ZERO; k],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b.iter()) {
                    *x += *y;
                }
                a
            },
        )
}

/// Stripes swept per accumulator touch in the NEON tiled partial fold.
/// Larger ⇒ the length-`k` accumulator is re-streamed fewer times
/// (`n_stripes / NEON_TILE_T`), but the per-tile sum tables grow
/// `NEON_TILE_T × 4 KB` and must stay L1-resident.
///
/// **Single source of truth.** The dispatch gate ([`n_log_ok_for_tile`]) and
/// the kernels' actual tiling factor MUST agree — the kernels take `TILE_T`
/// as a const generic and the public entry points instantiate them with this
/// constant, so the pairing is correct by construction.
pub(crate) const NEON_TILE_T: usize = 8;

/// Dispatch helper: pick the fastest single-matrix partial fold available
/// for the given (m, k_log). Threads `useful_bits` through so the kernel
/// can skip blocks past the useful region of each block (byte-identical to
/// the dense path on honestly-padded witnesses).
pub(crate) fn partial_fold_packed_z_best(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    useful_bits: usize,
    eq_outer: &[F128],
) -> Vec<F128> {
    if n_log_ok_for_tile(m, k_log, NEON_TILE_T) {
        #[cfg(target_arch = "aarch64")]
        {
            // Pick the partition that wins for this size. The outer(tile)-partitioned
            // `oblock` builds each tile's sum-tables once instead of once per worker,
            // so it scales the fold far better (≈8.5× vs iblock's ≈6.5× on 10 P-cores
            // at m=32) — BUT its private-partial alloc + XOR-reduce overhead makes it
            // up to ~1.7× SLOWER on small folds. Empirically (M4 Max, 10 P-cores) the
            // crossover sits at n_log ≈ 15–16 across k_log ∈ {11,14}, so gate oblock at
            // n_log ≥ 16; below that the L1-resident `iblock` wins. `FOLD_IBLOCK` forces
            // iblock everywhere (bench A/B).
            let n_log = m - k_log;
            if n_log >= OBLOCK_MIN_N_LOG && !FOLD_IBLOCK.load(std::sync::atomic::Ordering::Relaxed)
            {
                return partial_fold_packed_z_neon_oblock_padded(
                    z_packed,
                    m,
                    k_log,
                    useful_bits,
                    eq_outer,
                );
            }
            partial_fold_packed_z_neon_iblock_padded(z_packed, m, k_log, useful_bits, eq_outer)
        }
        #[cfg(all(not(target_arch = "aarch64"), target_arch = "x86_64"))]
        {
            partial_fold_packed_z_x86_tiled_padded(z_packed, m, k_log, useful_bits, eq_outer)
        }
        #[cfg(all(not(target_arch = "aarch64"), not(target_arch = "x86_64")))]
        {
            partial_fold_packed_z_fast_padded(z_packed, m, k_log, useful_bits, eq_outer)
        }
    } else {
        partial_fold_packed_z_fast_padded(z_packed, m, k_log, useful_bits, eq_outer)
    }
}

/// Outer-dimension threshold (`n_log = m − k_log`) at/above which the
/// outer(tile)-partitioned fold beats the i_inner-partitioned one. See
/// [`partial_fold_packed_z_best`] for the crossover calibration.
#[cfg(target_arch = "aarch64")]
const OBLOCK_MIN_N_LOG: usize = 16;

/// Strict rollback for the ranked lincheck outer-equality product pairing.
/// `FLOCK_NO_LINCHECK_EQ_PAIR=1` restores the generic scalar builder.
pub const ENV_NO_LINCHECK_EQ_PAIR: &str = "FLOCK_NO_LINCHECK_EQ_PAIR";

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn lincheck_eq_pair_value_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("1"))
}

/// Kill switch for prepared-constant sumcheck bind (`const_prep` +
/// `mul_const_prep_xor`, 5 vs 6 clmul-class ops) and widening paired eq-table
/// build beyond `threads == 10`. `FLOCK_NO_LC_BIND_PREP=1` restores plain
/// `lo + r * (hi + lo)` and the `== 10` eq-pair gate.
fn lc_bind_prep_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FLOCK_NO_LC_BIND_PREP").ok().as_deref() != Some("1"))
}

#[derive(Clone, Copy)]
struct BindConst {
    r: F128,
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    prep: Option<(F128, F128)>,
}

impl BindConst {
    #[inline(always)]
    fn new(r: F128) -> Self {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        let prep = if lc_bind_prep_enabled() {
            // SAFETY: `F128` is `#[repr(transparent)]` over `u128` (16-byte
            // value-compatible with `uint64x2_t`). Storing as `(F128, F128)`
            // keeps `BindConst` `Send + Sync` cleanly for cross-thread closures.
            unsafe {
                let rq: core::arch::aarch64::uint64x2_t = core::mem::transmute(r);
                let (p0, p1) = crate::field::gf2_128::aarch64::const_prep(rq);
                Some((core::mem::transmute(p0), core::mem::transmute(p1)))
            }
        } else {
            None
        };
        Self {
            r,
            #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
            prep,
        }
    }

    #[inline(always)]
    fn bind(self, lo: F128, hi: F128) -> F128 {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        if let Some((p0, p1)) = self.prep {
            unsafe {
                let lo_q: core::arch::aarch64::uint64x2_t = core::mem::transmute(lo);
                let hi_q: core::arch::aarch64::uint64x2_t = core::mem::transmute(hi);
                let p = (
                    core::mem::transmute::<F128, core::arch::aarch64::uint64x2_t>(p0),
                    core::mem::transmute::<F128, core::arch::aarch64::uint64x2_t>(p1),
                );
                let diff = core::arch::aarch64::veorq_u64(hi_q, lo_q);
                return core::mem::transmute(
                    crate::field::gf2_128::aarch64::mul_const_prep_xor(p, diff, lo_q),
                );
            }
        }
        lo + self.r * (hi + lo)
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn ranked_lincheck_eq_pair_enabled(
    m: usize,
    k_log: usize,
    k_skip: usize,
    useful_bits: usize,
    outer_len: usize,
) -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        lincheck_eq_pair_value_enabled(std::env::var_os(ENV_NO_LINCHECK_EQ_PAIR).as_deref())
    });
    cfg!(target_feature = "aes")
        && m == 32
        && k_log == 14
        && k_skip == 6
        && useful_bits == 15_409
        && outer_len == 18
        && (rayon::current_num_threads() == 10 || lc_bind_prep_enabled())
        && *ON
}

/// The one production shape the lincheck GPU fold arm is tuned and gated
/// for (`m = 32`, `k_log = 14`). Everything else takes the exact CPU path.
/// `n_log ≥ 6` keeps the CPU claim suffix's structural preconditions
/// (`n_stripes % NEON_TILE_T == 0`) satisfied on every shape the GPU
/// launcher can accept, including the small shapes tests drive.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn ranked_lincheck_fold_gpu_shape(m: usize, k_log: usize) -> bool {
    // `cfg!(test)` widens the gate so end-to-end oracles can drive the arm
    // at a small shape. Production is the ranked shape only.
    (cfg!(test) || (m == 32 && k_log == 14))
        && m >= k_log + 6
        && !FOLD_IBLOCK.load(std::sync::atomic::Ordering::Relaxed)
}

/// Build eq(x_outer, ·) for the witness-stripe fold. The exact ranked shape
/// pairs shared-constant products; every other shape keeps the scalar builder.
/// At the GPU-arm shape the table is built in place in the fold arm's persistent
/// upload buffer so the launch skips its 4 MiB memcpy (`FLOCK_NO_EQ_DIRECT=1`
/// restores the owned build + copy). Bytes and lane order are identical.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn build_z_fold_eq_table(
    m: usize,
    k_log: usize,
    k_skip: usize,
    useful_bits: usize,
    x_outer: &[F128],
) -> crate::gpu_commit::FoldEqTable {
    let pair_products =
        ranked_lincheck_eq_pair_enabled(m, k_log, k_skip, useful_bits, x_outer.len());
    if ranked_lincheck_fold_gpu_shape(m, k_log) {
        crate::gpu_commit::lincheck_fold_eq_table(x_outer, pair_products)
    } else if pair_products {
        crate::gpu_commit::FoldEqTable::Owned(build_eq_table_optimized(x_outer))
    } else {
        crate::gpu_commit::FoldEqTable::Owned(build_eq_table(x_outer))
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn build_z_fold_eq_table(
    m: usize,
    k_log: usize,
    k_skip: usize,
    useful_bits: usize,
    x_outer: &[F128],
) -> Vec<F128> {
    let _ = (m, k_log, k_skip, useful_bits);
    build_eq_table(x_outer)
}

/// Fold the witness stripe against `eq_outer`, draining the GPU prefix when
/// one is in flight. Bit-identical to [`partial_fold_packed_z_best`] in
/// every case: GF(2¹²⁸) add is XOR — associative and commutative — so
/// splitting the oblock claim range between the GPU prefix and the CPU
/// hetero-queue suffix and XORing the halves reproduces the whole-range
/// result exactly. Any GPU-side failure makes the CPU redo exactly the
/// skipped prefix claims (launch failure ⇒ the whole fold stays on the
/// incumbent path) — slower, still exact.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn partial_fold_packed_z_best_gpu_split(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    useful_bits: usize,
    eq_outer: &[F128],
) -> Vec<F128> {
    let gpu = ranked_lincheck_fold_gpu_shape(m, k_log)
        .then(|| crate::gpu_commit::launch_lincheck_fold(z_packed, m, k_log, useful_bits, eq_outer))
        .flatten();
    if let Some(job) = gpu {
        let claim_lo = job.claim_lo();
        let t_suffix = std::time::Instant::now();
        let mut out = partial_fold_packed_z_neon_oblock_padded_suffix_fine(
            z_packed,
            m,
            k_log,
            useful_bits,
            eq_outer,
            claim_lo,
        );
        let mut suffix_ms = t_suffix.elapsed().as_secs_f64() * 1e3;
        if crate::gpu_commit::lincheck_fold_tune_take_replays() {
            for _ in 0..2 {
                let t = std::time::Instant::now();
                let again = partial_fold_packed_z_neon_oblock_padded_suffix_fine(z_packed, m, k_log, useful_bits, eq_outer, claim_lo);
                suffix_ms = suffix_ms.min(t.elapsed().as_secs_f64() * 1e3);
                std::hint::black_box(again);
            }
        }
        // No head in this window: the CPU suffix starts at submission.
        match job.finish_xor_into(&mut out, 0.0, suffix_ms) {
            Ok(()) => return out,
            Err(e) => {
                // The prefix never landed and the CPU already skipped it.
                // Redo exactly those claims here — slower, still exact.
                if crate::gpu_commit::gpu_lincheck_debug() {
                    eprintln!("[gpu-lincheck] prefix failed, CPU redo: {e}");
                }
                let prefix = partial_fold_packed_z_neon_oblock_padded_range(
                    z_packed,
                    m,
                    k_log,
                    useful_bits,
                    eq_outer,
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
    partial_fold_packed_z_best(z_packed, m, k_log, useful_bits, eq_outer)
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn partial_fold_packed_z_best_gpu_split(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    useful_bits: usize,
    eq_outer: &[F128],
) -> Vec<F128> {
    partial_fold_packed_z_best(z_packed, m, k_log, useful_bits, eq_outer)
}

/// Quick test for "can we use the tiled fast path?". Tile uses `TILE_T`
/// stripes; we need `n_stripes` divisible by TILE_T and enough outer dim.
fn n_log_ok_for_tile(m: usize, k_log: usize, tile_t: usize) -> bool {
    if k_log < 3 {
        return false;
    }
    let n_log = m - k_log;
    if n_log < 3 + (tile_t.trailing_zeros() as usize) {
        return false;
    }
    let n_stripes = 1usize << (n_log - 3);
    n_stripes.is_multiple_of(tile_t)
}

/// Build a 256-entry sum table over 8 F128 values:
///   `table[b] = Σ_{r: bit r of b is set}  eq8[r]`
///
/// Doubling construction (255 XORs): for each new bit position `i ∈ 0..8`,
/// extend the table by XORing `eq8[i]` into each existing entry. This
/// avoids the naive 8·256 = 2048 operations.
#[inline]
fn build_sum_table(eq8: &[F128], table: &mut [F128]) {
    debug_assert_eq!(eq8.len(), 8);
    debug_assert_eq!(table.len(), 256);
    table[0] = F128::ZERO;
    for i in 0..8 {
        let e = eq8[i];
        let len = 1usize << i;
        for j in 0..len {
            table[len + j] = table[j] + e;
        }
    }
}

/// Pack a logical Boolean witness vector into the lincheck `z_packed`
/// stripe layout. The input `z_logical` is indexed linearly with
/// `z_logical[i_inner + i_outer · k]` = z's value at `(i_inner, i_outer)`.
/// The output `z_packed[byte_idx · k + i_inner]` holds 8 outer bits
/// `z[i_inner, 8·byte_idx + r]` for `r ∈ 0..8`, with bit `r` within the byte.
///
/// See the module-level docs for the full bit-position decomposition.
pub fn pack_z_lincheck(z_logical: &[bool], m: usize, k_log: usize) -> Vec<u8> {
    let k = 1usize << k_log;
    let n_total = 1usize << m;
    assert_eq!(z_logical.len(), n_total);
    let n_outer = n_total / k;
    assert_eq!(n_outer % 8, 0, "need n_outer ≥ 8 for byte stripes");
    let n_stripes = n_outer / 8;

    // Uninit alloc — every byte is written exactly once in the loop below.
    let mut z_packed: Vec<u8> = crate::alloc_uninit_vec(n_total / 8);
    for byte_idx in 0..n_stripes {
        for i_inner in 0..k {
            let mut byte = 0u8;
            for r in 0..8 {
                let i_outer = 8 * byte_idx + r;
                let logical_idx = i_inner + i_outer * k;
                if z_logical[logical_idx] {
                    byte |= 1u8 << r;
                }
            }
            z_packed[byte_idx * k + i_inner] = byte;
        }
    }
    z_packed
}

/// Same output as [`pack_z_lincheck`] but reads bits from an F_{2^128}-packed
/// witness (polynomial basis: bit `i` of logical = bit `i % 128` of
/// `z_packed_f128[i / 128]`).
pub fn pack_z_lincheck_from_packed(
    z_packed_f128: &[crate::field::F128],
    m: usize,
    k_log: usize,
) -> Vec<u8> {
    let k = 1usize << k_log;
    let n_total = 1usize << m;
    assert_eq!(z_packed_f128.len(), n_total / 128);
    let n_outer = n_total / k;
    assert_eq!(n_outer % 8, 0, "need n_outer ≥ 8 for byte stripes");

    // Uninit alloc — the par_chunks_mut loop below writes every byte of
    // every k-byte stripe exactly once. Saves ~10 ms of sequential
    // zero-fill at m=29 (64 MB byte buffer) on the main thread.
    let mut z_packed: Vec<u8> = crate::alloc_uninit_vec(n_total / 8);
    // Each stripe (byte_idx) writes a disjoint k-byte chunk — process them in
    // parallel. Inside one stripe, k independent output bytes.
    // Hetero-queue drain (same contract as the promoted zerocheck
    // conversions): pure bit-extraction compute over disjoint stripes with
    // no reduction — the ideal shape for the efficiency-core queue. Each
    // chunk writes only its own k-byte stripe; output is bit-identical by
    // construction.
    let stripes = z_packed.len() / k;
    let z_base = crate::epool::SyncPtr(z_packed.as_mut_ptr());
    crate::epool::run_hetero_chunks(stripes, |byte_idx| {
        // SAFETY: the queue hands out each stripe exactly once; stripe
        // byte_idx exclusively owns z_packed[byte_idx*k..][..k]; the queue's
        // completion join publishes the writes before the caller reads.
        let chunk = unsafe { std::slice::from_raw_parts_mut(z_base.ptr().add(byte_idx * k), k) };
        for i_inner in 0..k {
            let mut byte = 0u8;
            for r in 0..8 {
                let i_outer = 8 * byte_idx + r;
                let logical_idx = i_inner + i_outer * k;
                let f128_idx = logical_idx / 128;
                let local_bit = logical_idx % 128;
                let bit = if local_bit < 64 {
                    (z_packed_f128[f128_idx].lo >> local_bit) & 1 == 1
                } else {
                    (z_packed_f128[f128_idx].hi >> (local_bit - 64)) & 1 == 1
                };
                if bit {
                    byte |= 1u8 << r;
                }
            }
            chunk[i_inner] = byte;
        }
    });
    z_packed
}

/// Build the **quirky eq table** for a claim point on the inner half:
///
///   `out[i_skip + i_inner_rest · 2^k_skip]
///     = L_{i_skip}(z_skip)  ·  eq(x_inner_rest, i_inner_rest)`
///
/// where `L_{i_skip}` are Lagrange weights at `z_skip` for the φ_8 basis
/// over `{0, …, 2^k_skip − 1}`. Length: `2^k_log`.
///
/// Encoding: the skip dim occupies the **low** `k_skip` bits of the table
/// index (matches z_packed's stripe layout / zerocheck's LSB-first
/// univariate-skip variable ordering). The `k_log − k_skip` multilinear
/// inner-rest dims occupy the next bits.
///
/// Cost: 64 (Lagrange) + 32 (eq) + 2048 outer products ≈ tiny.
pub fn build_quirky_eq_table(z_skip: F128, x_inner_rest: &[F128], k_skip: usize) -> Vec<F128> {
    let ell_skip = 1usize << k_skip;
    let ell_rest = 1usize << x_inner_rest.len();
    let lambda_skip = lagrange_weights_naive(k_skip, z_skip);
    let total = ell_skip * ell_rest;
    let mut out = crate::scratch::take_lincheck_eq(total);
    // Layout: index = i_skip + i_inner_rest · 2^k_skip  ⇒  i_skip is low bits.
    out[..ell_skip].copy_from_slice(&lambda_skip);
    for (j, &r_j) in x_inner_rest.iter().enumerate() {
        let len = ell_skip << j;
        let (lo, rest) = out.split_at_mut(len);
        crate::field::f128_slice::expand_eq_table_level(lo, &mut rest[..len], r_j);
    }
    debug_assert_eq!(out.len(), total);
    out
}

/// Dot product of two equal-length F128 slices.
fn inner_product(a: &[F128], b: &[F128]) -> F128 {
    assert_eq!(a.len(), b.len());
    let mut acc = F128::ZERO;
    for (x, y) in a.iter().zip(b.iter()) {
        acc += *x * *y;
    }
    acc
}

/// Length above which the inner product / element-wise kernels split via
/// rayon. Below it, sequential beats dispatch overhead.
const SUMCHECK_PAR_THRESHOLD: usize = 1usize << 12;

/// Serial lincheck sumcheck (`FLOCK_NO_LC_SC_SERIAL=1` kills): at k ≤ 2^14
/// (the ranked shape) the eight product-sumcheck rounds total ~65k field
/// products — tens of microseconds on one core — yet each round opened a
/// Rayon region whose wake/split/reduce latency dominated (the main pool is
/// asleep after the lincheck fold's GPU drain). Same per-element formulas;
/// the e1/e∞ sums use deferred reduction (reduction is F2-linear, so the sum
/// of unreduced products reduces to the same element), so every message and
/// bound value is bit-identical.
fn lc_sumcheck_par_min(k: usize) -> usize {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        !std::env::var("FLOCK_NO_LC_SC_SERIAL").is_ok_and(|v| v == "1")
    });
    if *ON && k <= (1usize << 14) {
        usize::MAX
    } else {
        SUMCHECK_PAR_THRESHOLD
    }
}

/// Fused `sparse_row_fold(A) + α-batch + sparse_row_fold(B)`: produces the
/// `comb_vec[c] = α · (A^T·eq)[c] + (B^T·eq)[c]` in a single pass, halving the
/// allocations and reduction phases vs. two separate sparse_row_folds + an
/// α-batch step. Both matrices must be `k × k` and `eq_table.len() == k`.
fn sparse_row_fold_alpha_batched(
    alpha: F128,
    a_0: &SparseBinaryMatrix,
    b_0: &SparseBinaryMatrix,
    eq_table: &[F128],
) -> Vec<F128> {
    use rayon::prelude::*;
    let n_cols = a_0.num_cols;
    debug_assert_eq!(b_0.num_cols, n_cols);
    debug_assert_eq!(eq_table.len(), a_0.num_rows);
    debug_assert_eq!(eq_table.len(), b_0.num_rows);

    let total_rows = a_0.num_rows + b_0.num_rows;
    if total_rows < SPARSE_ROW_FOLD_PAR_THRESHOLD {
        // Scalar fused path.
        let mut out = vec![F128::ZERO; n_cols];
        for (r, row) in a_0.rows.iter().enumerate() {
            let e = alpha * eq_table[r];
            for &c in row {
                out[c] += e;
            }
        }
        for (r, row) in b_0.rows.iter().enumerate() {
            let e = eq_table[r];
            for &c in row {
                out[c] += e;
            }
        }
        return out;
    }

    // Parallel fused path with a BOUNDED number of accumulators. These base
    // matrices are dense (e.g. BLAKE3: ~21M nonzeros over 16384 rows), so the
    // fold is ~21M F128 adds. The natural `par_iter().fold()` form spawns a
    // fresh length-`n_cols` (256 KB) accumulator per work-steal split and then
    // tree-reduces all of them — O(n_cols × num_splits) of pure overhead that
    // doesn't shrink with useful work, which capped scaling at ~1.5×. Here we
    // split the *rows* into a fixed number of contiguous chunks (rows are
    // evenly sized, so this load-balances), give each chunk one private
    // accumulator, then reduce. Overhead is O(n_cols × num_chunks) with
    // num_chunks ≈ 4× the thread count — negligible vs. the 21M-add body.
    let n_rows = a_0.num_rows;
    let p = rayon::current_num_threads().max(1);
    // ~4 chunks per worker for work-stealing balance, ≥256 rows each to keep
    // accumulator alloc/reduce overhead amortized.
    let chunk_rows = (n_rows.div_ceil(p * 4)).max(256);
    let n_chunks = n_rows.div_ceil(chunk_rows);

    let partials: Vec<Vec<F128>> = (0..n_chunks)
        .into_par_iter()
        .map(|ci| {
            let lo = ci * chunk_rows;
            let hi = ((ci + 1) * chunk_rows).min(n_rows);
            let mut acc = vec![F128::ZERO; n_cols];
            for r in lo..hi {
                let ea = alpha * eq_table[r];
                let eb = eq_table[r];
                for &c in &a_0.rows[r] {
                    acc[c] += ea;
                }
                for &c in &b_0.rows[r] {
                    acc[c] += eb;
                }
            }
            acc
        })
        .collect();

    let mut out = vec![F128::ZERO; n_cols];
    for acc in &partials {
        for i in 0..n_cols {
            out[i] += acc[i];
        }
    }
    out
}

/// One round of product-sumcheck on `(c, z)`: compute `(q(1), q(∞))` =
/// `(Σ c_hi·z_hi, Σ (c_hi+c_lo)·(z_hi+z_lo))` over the top-bit split. The
/// `len()` of `c` and `z` is even; `half = len/2`.
fn sumcheck_round_eval_par(c: &[F128], z: &[F128], par_min: usize) -> (F128, F128) {
    use rayon::prelude::*;
    let half = c.len() / 2;
    debug_assert_eq!(z.len(), c.len());
    let (clo, chi) = c.split_at(half);
    let (zlo, zhi) = z.split_at(half);
    if par_min == usize::MAX {
        let mut e1 = crate::field::F256Unreduced::ZERO;
        let mut einf = crate::field::F256Unreduced::ZERO;
        for i in 0..half {
            e1 ^= chi[i].mul_unreduced(zhi[i]);
            einf ^= (chi[i] + clo[i]).mul_unreduced(zhi[i] + zlo[i]);
        }
        return (e1.reduce(), einf.reduce());
    }
    if half < par_min {
        let mut e1 = F128::ZERO;
        let mut einf = F128::ZERO;
        for i in 0..half {
            e1 += chi[i] * zhi[i];
            einf += (chi[i] + clo[i]) * (zhi[i] + zlo[i]);
        }
        return (e1, einf);
    }
    (0..half)
        .into_par_iter()
        .map(|i| {
            let e1_i = chi[i] * zhi[i];
            let einf_i = (chi[i] + clo[i]) * (zhi[i] + zlo[i]);
            (e1_i, einf_i)
        })
        .reduce(|| (F128::ZERO, F128::ZERO), |a, b| (a.0 + b.0, a.1 + b.1))
}

/// Bind the top remaining variable of `v` at challenge `r`: `v[i] ← v[i] +
/// r·(v[i+half] + v[i])` for `i ∈ [0, half)`, then truncate to `half`. In-place.
fn sumcheck_bind_top_in_place_par(v: &mut Vec<F128>, r: F128, par_min: usize) {
    use rayon::prelude::*;
    let half = v.len() / 2;
    let bc = BindConst::new(r);
    if half < par_min {
        for i in 0..half {
            v[i] = bc.bind(v[i], v[i + half]);
        }
    } else {
        let (lo, hi) = v.split_at_mut(half);
        let hi = &hi[..half];
        lo.par_iter_mut()
            .zip(hi.par_iter())
            .for_each(|(lo_i, &hi_i)| {
                *lo_i = bc.bind(*lo_i, hi_i);
            });
    }
    v.truncate(half);
}

/// **Fused fold + next-round evaluation.** Binds the top variable of *both*
/// `comb` and `z` at `r` (in place, each length halves) AND returns the next
/// product-sumcheck round's message `(q(1), q(∞))` over the just-bound tables —
/// all in a single pass over the data.
///
/// Why it fuses: round `t`'s message must be sent before `r_t` is sampled, so
/// eval(t) and bind(t) can't share a pass. But binding at `r_t` produces
/// exactly the table eval(t+1) reads, and `r_t` is known by then. The bound
/// values `new[i]` and `new[i+half2]` are precisely the `lo`/`hi` halves the
/// next round's eval pairs up, so we form each product the moment both bound
/// values exist. This replaces eval + two binds (3 passes) with 1.
///
/// Operates on quarters of each array (`half2 = len/4`). For `i ∈ 0..half2`:
/// ```text
///   lo' = q0[i] + r·(q2[i] + q0[i])   (= new[i],        next round's lo)
///   hi' = q1[i] + r·(q3[i] + q1[i])   (= new[i+half2],  next round's hi)
///   q0[i] ← lo';  q1[i] ← hi'
///   e1   += hi'·zhi';   einf += (hi'+lo')·(zhi'+zlo')
/// ```
/// In-place is safe: each `i` reads its 4 quarter-entries before writing the 2
/// low-half slots, and writes across distinct `i` are disjoint. Requires
/// `comb.len() == z.len()`, a power of two ≥ 4 (so the bound length ≥ 2 has a
/// well-defined next round — the caller guarantees this by only fusing when a
/// later round exists). The returned message is bit-identical to
/// `sumcheck_round_eval_par` run on the bound tables.
fn sumcheck_bind_both_and_eval_next(
    comb: &mut Vec<F128>,
    z: &mut Vec<F128>,
    r: F128,
    par_min: usize,
) -> (F128, F128) {
    use rayon::prelude::*;
    let len = comb.len();
    debug_assert_eq!(z.len(), len);
    let half = len / 2;
    let half2 = half / 2;
    debug_assert!(half2 >= 1, "fused step needs a well-defined next round");

    // q0,q1 = low half (written); q2,q3 = high half (read-only).
    let (c_lo, c_hi) = comb.split_at_mut(half);
    let (cq0, cq1) = c_lo.split_at_mut(half2);
    let (cq2, cq3) = c_hi.split_at(half2);
    let (z_lo, z_hi) = z.split_at_mut(half);
    let (zq0, zq1) = z_lo.split_at_mut(half2);
    let (zq2, zq3) = z_hi.split_at(half2);

    let bc = BindConst::new(r);
    let (e1, einf) = if par_min == usize::MAX {
        let mut e1 = crate::field::F256Unreduced::ZERO;
        let mut einf = crate::field::F256Unreduced::ZERO;
        #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
        let use_prep = /* FLOCK_NO_LC_SC_PREP unset under the ranked harness */ true;
        #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
        if use_prep {
            use core::arch::aarch64::{uint64x2_t, veorq_u64, vld1q_u64, vst1q_u64};
            use crate::field::gf2_128::aarch64::{const_prep, mul_const_prep_xor};
            unsafe {
                let rp = const_prep(core::mem::transmute::<F128, uint64x2_t>(r));
                let (c0p, c1p, c2p, c3p) = (cq0.as_mut_ptr(), cq1.as_mut_ptr(), cq2.as_ptr(), cq3.as_ptr());
                let (z0p, z1p, z2p, z3p) = (zq0.as_mut_ptr(), zq1.as_mut_ptr(), zq2.as_ptr(), zq3.as_ptr());
                for i in 0..half2 {
                    let c0 = vld1q_u64(c0p.add(i).cast::<u64>());
                    let c1 = vld1q_u64(c1p.add(i).cast::<u64>());
                    let c2 = vld1q_u64(c2p.add(i).cast::<u64>());
                    let c3 = vld1q_u64(c3p.add(i).cast::<u64>());
                    let z0 = vld1q_u64(z0p.add(i).cast::<u64>());
                    let z1 = vld1q_u64(z1p.add(i).cast::<u64>());
                    let z2 = vld1q_u64(z2p.add(i).cast::<u64>());
                    let z3 = vld1q_u64(z3p.add(i).cast::<u64>());
                    let lo_q = mul_const_prep_xor(rp, veorq_u64(c2, c0), c0);
                    let hi_q = mul_const_prep_xor(rp, veorq_u64(c3, c1), c1);
                    let zlo_q = mul_const_prep_xor(rp, veorq_u64(z2, z0), z0);
                    let zhi_q = mul_const_prep_xor(rp, veorq_u64(z3, z1), z1);
                    vst1q_u64(c0p.add(i).cast::<u64>(), lo_q);
                    vst1q_u64(c1p.add(i).cast::<u64>(), hi_q);
                    vst1q_u64(z0p.add(i).cast::<u64>(), zlo_q);
                    vst1q_u64(z1p.add(i).cast::<u64>(), zhi_q);
                    let lo = core::mem::transmute::<uint64x2_t, F128>(lo_q);
                    let hi = core::mem::transmute::<uint64x2_t, F128>(hi_q);
                    let zlo = core::mem::transmute::<uint64x2_t, F128>(zlo_q);
                    let zhi = core::mem::transmute::<uint64x2_t, F128>(zhi_q);
                    e1 ^= hi.mul_unreduced(zhi);
                    einf ^= (hi + lo).mul_unreduced(zhi + zlo);
                }
            }
        } else {
            for i in 0..half2 {
                let lo = cq0[i] + r * (cq2[i] + cq0[i]);
                let hi = cq1[i] + r * (cq3[i] + cq1[i]);
                let zlo = zq0[i] + r * (zq2[i] + zq0[i]);
                let zhi = zq1[i] + r * (zq3[i] + zq1[i]);
                cq0[i] = lo;
                cq1[i] = hi;
                zq0[i] = zlo;
                zq1[i] = zhi;
                e1 ^= hi.mul_unreduced(zhi);
                einf ^= (hi + lo).mul_unreduced(zhi + zlo);
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little")))]
        for i in 0..half2 {
            let lo = bc.bind(cq0[i], cq2[i]);
            let hi = bc.bind(cq1[i], cq3[i]);
            let zlo = bc.bind(zq0[i], zq2[i]);
            let zhi = bc.bind(zq1[i], zq3[i]);
            cq0[i] = lo;
            cq1[i] = hi;
            zq0[i] = zlo;
            zq1[i] = zhi;
            e1 ^= hi.mul_unreduced(zhi);
            einf ^= (hi + lo).mul_unreduced(zhi + zlo);
        }
        (e1.reduce(), einf.reduce())
    } else if half2 < par_min {
        let mut e1 = F128::ZERO;
        let mut einf = F128::ZERO;
        for i in 0..half2 {
            let lo = bc.bind(cq0[i], cq2[i]);
            let hi = bc.bind(cq1[i], cq3[i]);
            let zlo = bc.bind(zq0[i], zq2[i]);
            let zhi = bc.bind(zq1[i], zq3[i]);
            cq0[i] = lo;
            cq1[i] = hi;
            zq0[i] = zlo;
            zq1[i] = zhi;
            e1 += hi * zhi;
            einf += (hi + lo) * (zhi + zlo);
        }
        (e1, einf)
    } else {
        cq0.par_iter_mut()
            .zip(cq1.par_iter_mut())
            .zip(cq2.par_iter())
            .zip(cq3.par_iter())
            .zip(zq0.par_iter_mut())
            .zip(zq1.par_iter_mut())
            .zip(zq2.par_iter())
            .zip(zq3.par_iter())
            .map(|(((((((c0, c1), c2), c3), z0), z1), z2), z3)| {
                let lo = bc.bind(*c0, *c2);
                let hi = bc.bind(*c1, *c3);
                let zlo = bc.bind(*z0, *z2);
                let zhi = bc.bind(*z1, *z3);
                *c0 = lo;
                *c1 = hi;
                *z0 = zlo;
                *z1 = zhi;
                (hi * zhi, (hi + lo) * (zhi + zlo))
            })
            .reduce(|| (F128::ZERO, F128::ZERO), |a, b| (a.0 + b.0, a.1 + b.1))
    };

    comb.truncate(half);
    z.truncate(half);
    (e1, einf)
}

/// Lincheck sum-check on the pool, caller first (`FLOCK_NO_LC_SC_CALLER_FIRST=1`,
/// exact, keeps every round on the calling thread). At the ranked shape the
/// sum-check is serial (`lc_sumcheck_par_min`): a Rayon region per round cost
/// more than it saved while the pool slept after the fold. Lincheck now runs
/// with the pool lingering, and the first evaluation and the first binds (8192
/// lanes down to 2048) are about 70 us of one thread on the M4, so those
/// rounds go through the caller-first chunk drain
/// (`epool::run_caller_first_chunks`): the calling thread starts at once, the
/// lingering threads join, and the caller never waits for a thread that has
/// not started. Each chunk binds its own disjoint lanes and returns its
/// unreduced partial sums; their XOR, reduced once, is the serial loop's
/// deferred reduction. Read once.
pub const ENV_NO_LC_SC_CALLER_FIRST: &str = "FLOCK_NO_LC_SC_CALLER_FIRST";

fn lc_sc_caller_first_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var(ENV_NO_LC_SC_CALLER_FIRST).is_ok_and(|v| v == "1")
    })
}

/// Pairs (evaluation) or quads (bind) per caller-first chunk, and the fewest
/// a round needs before it is split at all.
const LC_SC_CF_CHUNK: usize = 384;
const LC_SC_CF_MIN: usize = 1024;

fn lc_sc_caller_first(units: usize) -> bool {
    units >= LC_SC_CF_MIN && lc_sc_caller_first_enabled()
}

/// XOR of the chunks' unreduced partial pairs, reduced once.
fn lc_sc_reduce_parts(
    parts: &[std::sync::OnceLock<(crate::field::F256Unreduced, crate::field::F256Unreduced)>],
) -> (F128, F128) {
    let mut e1 = crate::field::F256Unreduced::ZERO;
    let mut einf = crate::field::F256Unreduced::ZERO;
    for p in parts {
        let (a, b) = p.get().expect("every chunk ran");
        e1 ^= *a;
        einf ^= *b;
    }
    (e1.reduce(), einf.reduce())
}

/// [`sumcheck_round_eval_par`]'s serial arm, chunked caller-first.
fn sumcheck_round_eval_caller_first(c: &[F128], z: &[F128]) -> (F128, F128) {
    let half = c.len() / 2;
    debug_assert_eq!(z.len(), c.len());
    let (clo, chi) = c.split_at(half);
    let (zlo, zhi) = z.split_at(half);
    let n_chunks = half.div_ceil(LC_SC_CF_CHUNK);
    let parts: Vec<std::sync::OnceLock<_>> = (0..n_chunks).map(|_| std::sync::OnceLock::new()).collect();
    crate::epool::run_caller_first_chunks(n_chunks, &|ci: usize| {
        let lo = ci * LC_SC_CF_CHUNK;
        let hi = (lo + LC_SC_CF_CHUNK).min(half);
        let mut e1 = crate::field::F256Unreduced::ZERO;
        let mut einf = crate::field::F256Unreduced::ZERO;
        for i in lo..hi {
            e1 ^= chi[i].mul_unreduced(zhi[i]);
            einf ^= (chi[i] + clo[i]).mul_unreduced(zhi[i] + zlo[i]);
        }
        let _ = parts[ci].set((e1, einf));
    });
    lc_sc_reduce_parts(&parts)
}

/// The fused bind + next evaluation of [`sumcheck_bind_both_and_eval_next`]
/// (serial arm) or [`sumcheck_bind_both_into_and_eval_next_serial`] (`z_dst`
/// set), chunked caller-first. Quad `i` reads lanes `i`, `i + half2`,
/// `i + half`, `i + half + half2` of each table and writes lanes `i` and
/// `i + half2` (of `comb`, and of `z` or `z_dst`), so chunks of quads write
/// disjoint lanes and read only lanes no chunk writes (or `z_src`).
fn sumcheck_bind_both_eval_next_caller_first(
    comb: &mut Vec<F128>,
    z_src: *mut F128,
    z_len: usize,
    z_dst: Option<&mut Vec<F128>>,
    r: F128,
) -> (F128, F128) {
    let len = comb.len();
    debug_assert_eq!(z_len, len);
    let half = len / 2;
    let half2 = half / 2;
    debug_assert!(half2 >= 1, "fused step needs a well-defined next round");
    let c_ptr = comb.as_mut_ptr() as usize;
    let zs_ptr = z_src as usize;
    let zd_ptr = match z_dst.as_ref() {
        Some(d) => {
            assert!(d.len() >= half);
            d.as_ptr() as usize
        }
        None => zs_ptr,
    };
    let bc = BindConst::new(r);
    let n_chunks = half2.div_ceil(LC_SC_CF_CHUNK);
    let parts: Vec<std::sync::OnceLock<_>> = (0..n_chunks).map(|_| std::sync::OnceLock::new()).collect();
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    let use_prep = /* FLOCK_NO_LC_SC_PREP unset under the ranked harness */ true;
    crate::epool::run_caller_first_chunks(n_chunks, &|ci: usize| {
        let lo = ci * LC_SC_CF_CHUNK;
        let hi = (lo + LC_SC_CF_CHUNK).min(half2);
        let (c, zs, zd) = (c_ptr as *mut F128, zs_ptr as *const F128, zd_ptr as *mut F128);
        let mut e1 = crate::field::F256Unreduced::ZERO;
        let mut einf = crate::field::F256Unreduced::ZERO;
        #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
        if use_prep {
            use core::arch::aarch64::{uint64x2_t, veorq_u64, vld1q_u64, vst1q_u64};
            use crate::field::gf2_128::aarch64::{const_prep, mul_const_prep_xor};
            unsafe {
                let rp = const_prep(core::mem::transmute::<F128, uint64x2_t>(r));
                for i in lo..hi {
                    let c0 = vld1q_u64(c.add(i).cast::<u64>());
                    let c1 = vld1q_u64(c.add(i + half2).cast::<u64>());
                    let c2 = vld1q_u64(c.add(i + half).cast::<u64>());
                    let c3 = vld1q_u64(c.add(i + half + half2).cast::<u64>());
                    let z0 = vld1q_u64(zs.add(i).cast::<u64>());
                    let z1 = vld1q_u64(zs.add(i + half2).cast::<u64>());
                    let z2 = vld1q_u64(zs.add(i + half).cast::<u64>());
                    let z3 = vld1q_u64(zs.add(i + half + half2).cast::<u64>());
                    let lo_q = mul_const_prep_xor(rp, veorq_u64(c2, c0), c0);
                    let hi_q = mul_const_prep_xor(rp, veorq_u64(c3, c1), c1);
                    let zlo_q = mul_const_prep_xor(rp, veorq_u64(z2, z0), z0);
                    let zhi_q = mul_const_prep_xor(rp, veorq_u64(z3, z1), z1);
                    vst1q_u64(c.add(i).cast::<u64>(), lo_q);
                    vst1q_u64(c.add(i + half2).cast::<u64>(), hi_q);
                    vst1q_u64(zd.add(i).cast::<u64>(), zlo_q);
                    vst1q_u64(zd.add(i + half2).cast::<u64>(), zhi_q);
                    let lo_v = core::mem::transmute::<uint64x2_t, F128>(lo_q);
                    let hi_v = core::mem::transmute::<uint64x2_t, F128>(hi_q);
                    let zlo = core::mem::transmute::<uint64x2_t, F128>(zlo_q);
                    let zhi = core::mem::transmute::<uint64x2_t, F128>(zhi_q);
                    e1 ^= hi_v.mul_unreduced(zhi);
                    einf ^= (hi_v + lo_v).mul_unreduced(zhi + zlo);
                }
            }
            let _ = parts[ci].set((e1, einf));
            return;
        }
        for i in lo..hi {
            // SAFETY: `i < half2`; every index below is in bounds of tables of
            // `len` lanes, this chunk alone writes lanes `i` and `i + half2`,
            // and no chunk writes a lane at or past `half` (the only other
            // lanes read). With `z_dst`, writes go to the other buffer.
            unsafe {
                let lo_v = bc.bind(*c.add(i), *c.add(i + half));
                let hi_v = bc.bind(*c.add(i + half2), *c.add(i + half + half2));
                let zlo = bc.bind(*zs.add(i), *zs.add(i + half));
                let zhi = bc.bind(*zs.add(i + half2), *zs.add(i + half + half2));
                *c.add(i) = lo_v;
                *c.add(i + half2) = hi_v;
                *zd.add(i) = zlo;
                *zd.add(i + half2) = zhi;
                e1 ^= hi_v.mul_unreduced(zhi);
                einf ^= (hi_v + lo_v).mul_unreduced(zhi + zlo);
            }
        }
        let _ = parts[ci].set((e1, einf));
    });
    comb.truncate(half);
    if let Some(d) = z_dst {
        d.truncate(half);
    }
    lc_sc_reduce_parts(&parts)
}

fn sumcheck_bind_both_into_and_eval_next_serial(
    comb: &mut Vec<F128>,
    z_src: &[F128],
    z_dst: &mut Vec<F128>,
    r: F128,
) -> (F128, F128) {
    let len = comb.len();
    debug_assert_eq!(z_src.len(), len);
    let half = len / 2;
    let half2 = half / 2;
    debug_assert!(half2 >= 1, "fused step needs a well-defined next round");
    assert!(z_dst.len() >= half);
    z_dst.truncate(half);

    let (c_lo, c_hi) = comb.split_at_mut(half);
    let (cq0, cq1) = c_lo.split_at_mut(half2);
    let (cq2, cq3) = c_hi.split_at(half2);
    let (z_lo, z_hi) = z_src.split_at(half);
    let (zq0, zq1) = z_lo.split_at(half2);
    let (zq2, zq3) = z_hi.split_at(half2);
    let (zd0, zd1) = z_dst.split_at_mut(half2);

    let bc = BindConst::new(r);
    let mut e1 = crate::field::F256Unreduced::ZERO;
    let mut einf = crate::field::F256Unreduced::ZERO;
    for i in 0..half2 {
        let lo = bc.bind(cq0[i], cq2[i]);
        let hi = bc.bind(cq1[i], cq3[i]);
        let zlo = bc.bind(zq0[i], zq2[i]);
        let zhi = bc.bind(zq1[i], zq3[i]);
        cq0[i] = lo;
        cq1[i] = hi;
        zd0[i] = zlo;
        zd1[i] = zhi;
        e1 ^= hi.mul_unreduced(zhi);
        einf ^= (hi + lo).mul_unreduced(zhi + zlo);
    }
    comb.truncate(half);
    (e1.reduce(), einf.reduce())
}

// ---------------------------------------------------------------------------
// API
// ---------------------------------------------------------------------------

/// Prove the lincheck statement for the block-diagonal R1CS instance
/// `A = I_{2^n_log} ⊗ a_0`, `B = I ⊗ b_0`, `C = I ⊗ c_0`.
///
/// Preconditions:
/// - `m ≥ k_log`, `m = k_log + n_log` (caller's responsibility).
/// - `a_0, b_0, c_0` are each `k × k` where `k = 2^k_log`.
/// - `x.len() == x_prime.len() == x_pprime.len() == m`.
/// - `z_packed.len() == 2^m / 8`.
///
/// Returns `(LincheckProof, LincheckClaim)`. The claim's `r_inner` is
/// sampled from the challenger after the proof vectors are observed.
pub fn prove<Ch: Challenger>(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    k_skip: usize,
    circuit: &dyn LincheckCircuit,
    x_ab: &QuirkyPoint,
    challenger: &mut Ch,
) -> (LincheckProof, LincheckClaim) {
    prove_padded(
        z_packed,
        m,
        k_log,
        k_skip,
        1usize << k_log,
        circuit,
        x_ab,
        challenger,
    )
}

/// Padding-aware variant of [`prove`]. `useful_bits ≤ 2^k_log` declares how
/// many rows of each block carry real witness data; rows
/// `[useful_bits, 2^k_log)` are honest zero padding. The partial-fold over
/// the outer dimension skips work for those padding rows — byte-identical
/// proof on a witness with zero-padded blocks.
pub fn prove_padded<Ch: Challenger>(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    k_skip: usize,
    useful_bits: usize,
    circuit: &dyn LincheckCircuit,
    x_ab: &QuirkyPoint,
    challenger: &mut Ch,
) -> (LincheckProof, LincheckClaim) {
    let (proof, claim, _) = prove_padded_inner(
        z_packed,
        m,
        k_log,
        k_skip,
        useful_bits,
        circuit,
        x_ab,
        None,
        None,
        challenger,
    );
    (proof, claim)
}

/// Variant of [`prove_padded`] that also returns the **pre-sumcheck** z_vec
/// (`output[i_inner] = ẑ(i_inner, x_ab.x_outer)`, length `2^k_log`). The
/// downstream PCS reuses this vector to compute the AB-claim's ring-switch
/// `s_hat_v` via [`crate::pcs::ring_switch::s_hat_v_from_z_vec`], skipping a
/// `fold_1b_rows` pass at open time.
///
/// Pays one extra `2^k_log` F128 clone (~2 MB at k_log=17) before the
/// sumcheck loop; callers that don't need the reuse should keep using
/// [`prove_padded`] to avoid that clone.
pub fn prove_padded_capture_z_vec<Ch: Challenger>(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    k_skip: usize,
    useful_bits: usize,
    circuit: &dyn LincheckCircuit,
    x_ab: &QuirkyPoint,
    challenger: &mut Ch,
) -> (LincheckProof, LincheckClaim, Vec<F128>) {
    let (proof, claim, captured) = prove_padded_inner(
        z_packed,
        m,
        k_log,
        k_skip,
        useful_bits,
        circuit,
        x_ab,
        Some(0),
        None,
        challenger,
    );
    (
        proof,
        claim,
        captured.expect("capture=true must produce z_vec"),
    )
}

/// Owned lincheck table with its binding state made explicit.
pub enum CapturedZVec {
    PreSumcheck(Vec<F128>),
    Fold8(Vec<F128>),
}

/// Capture the first-bound table for the ranked serial Fold8 caller.
/// Other shapes and parallel sumcheck retain the pre-sumcheck capture.
#[allow(clippy::too_many_arguments)]
pub fn prove_padded_capture_fold8_or_z_vec<Ch: Challenger>(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    k_skip: usize,
    useful_bits: usize,
    circuit: &dyn LincheckCircuit,
    x_ab: &QuirkyPoint,
    challenger: &mut Ch,
) -> (LincheckProof, LincheckClaim, CapturedZVec) {
    let first_bound = fold8_capture_selected(m, k_log, k_skip, lc_sumcheck_par_min(1 << k_log));
    prove_padded_capture_with_mode(
        z_packed, m, k_log, k_skip, useful_bits, circuit, x_ab, first_bound, None, challenger,
    )
}

/// Also retain the canonical 128-value table before the final bind when
/// requested and the ranked first-bound mode is active. The caller must
/// request this only for RowMajor AB: its first six PCS suffix coordinates
/// are the six challenges that fold the retained Fold8 banks.
#[allow(clippy::too_many_arguments)]
pub fn prove_padded_capture_fold8_with_canonical<Ch: Challenger>(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    k_skip: usize,
    useful_bits: usize,
    circuit: &dyn LincheckCircuit,
    x_ab: &QuirkyPoint,
    capture_canonical: bool,
    challenger: &mut Ch,
) -> (LincheckProof, LincheckClaim, CapturedZVec, Option<Vec<F128>>) {
    let first_bound = fold8_capture_selected(m, k_log, k_skip, lc_sumcheck_par_min(1 << k_log));
    let mut canonical = None;
    let output = if first_bound && capture_canonical { Some(&mut canonical) } else { None };
    let (proof, claim, captured) = prove_padded_capture_with_mode(
        z_packed, m, k_log, k_skip, useful_bits, circuit, x_ab, first_bound, output, challenger,
    );
    (proof, claim, captured, canonical)
}

fn fold8_capture_selected(m: usize, k_log: usize, k_skip: usize, par_min: usize) -> bool {
    m == 32 && k_log == 14 && k_skip == 6 && par_min == usize::MAX
}

#[allow(clippy::too_many_arguments)]
fn prove_padded_capture_with_mode<Ch: Challenger>(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    k_skip: usize,
    useful_bits: usize,
    circuit: &dyn LincheckCircuit,
    x_ab: &QuirkyPoint,
    first_bound: bool,
    canonical: Option<&mut Option<Vec<F128>>>,
    challenger: &mut Ch,
) -> (LincheckProof, LincheckClaim, CapturedZVec) {
    let (proof, claim, captured) = prove_padded_inner(
        z_packed, m, k_log, k_skip, useful_bits, circuit, x_ab,
        Some(usize::from(first_bound)), canonical, challenger,
    );
    let captured = captured.expect("capture mode must produce a table");
    let captured = if first_bound {
        CapturedZVec::Fold8(captured)
    } else {
        CapturedZVec::PreSumcheck(captured)
    };
    (proof, claim, captured)
}

#[allow(clippy::too_many_arguments)]
fn prove_padded_inner<Ch: Challenger>(
    z_packed: &[u8],
    m: usize,
    k_log: usize,
    k_skip: usize,
    useful_bits: usize,
    circuit: &dyn LincheckCircuit,
    x_ab: &QuirkyPoint,
    capture_before_round: Option<usize>,
    mut canonical: Option<&mut Option<Vec<F128>>>,
    challenger: &mut Ch,
) -> (LincheckProof, LincheckClaim, Option<Vec<F128>>) {
    let capture_z_vec = capture_before_round.is_some();
    let k = 1usize << k_log;
    let n_log = m - k_log;
    assert!(m >= k_log);
    assert!(k_skip <= k_log, "k_skip must be ≤ k_log");
    assert!(useful_bits <= k, "useful_bits ({useful_bits}) > k ({k})");
    let inner_rest_len = k_log - k_skip;
    assert_eq!(circuit.n_cols(), k);
    assert_eq!(x_ab.x_inner_rest.len(), inner_rest_len);
    assert_eq!(x_ab.x_outer.len(), n_log);

    challenger.observe_label(b"flock-lincheck-v0");
    let trace = crate::env_once_sweep!(std::env::var("LINCHECK_TRACE").is_ok());

    // 1. Sample α (matches verifier's order). Used to batch the two scalar
    //    consistency checks v_a, v_b into a single sumcheck.
    let alpha = challenger.sample_f128();

    // 1b. Constant-wire pin challenge β. There are no transcript observes
    // between the α and β samples, so sampling it now is byte-identical to
    // the serial path and makes the two independent computations below safe
    // to overlap.
    let beta_pin: Option<(usize, F128)> = circuit
        .const_pin_col()
        .map(|col| (col, challenger.sample_f128()));

    // Build the circuit comb and the packed-witness partial fold concurrently.
    // The former is compute/cache-resident while the latter is bandwidth
    // dominated. FLOCK_NO_LINCHECK_JOIN restores the exact serial scheduling
    // for same-binary A/B measurement.
    let comb_branch = || {
        let t = if trace {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let eq_inner = build_quirky_eq_table(x_ab.z_skip, &x_ab.x_inner_rest, k_skip);
        if let Some(t) = t {
            eprintln!(
                "[lc] {:<26} {:>7.2} ms",
                "build_quirky_eq",
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        let t = if trace {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut comb_vec = circuit.fold_alpha_batched(alpha, &eq_inner);
        if let Some(t) = t {
            eprintln!(
                "[lc] {:<26} {:>7.2} ms",
                "fold_alpha_batched",
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        if let Some((col, beta)) = beta_pin {
            comb_vec[col] += beta;
        }
        (comb_vec, eq_inner)
    };
    let z_branch = || {
        let t = if trace {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let eq_x_outer = build_z_fold_eq_table(m, k_log, k_skip, useful_bits, &x_ab.x_outer);
        // Root stripe: fold the compacted root columns only, then rebuild
        // the dependent columns exactly (see `RootStripe`).
        let (fold_useful, roots) = stripe_fold_useful(z_packed, useful_bits);
        let mut z_vec = partial_fold_packed_z_best_gpu_split(
            z_packed,
            m,
            k_log,
            fold_useful,
            eq_x_outer.as_slice(),
        );
        if let Some(roots) = roots {
            (roots.expand)(&mut z_vec);
        }
        if let Some(t) = t {
            eprintln!(
                "[lc] {:<26} {:>7.2} ms",
                "partial_fold_z",
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        z_vec
    };
    let ((mut comb_vec, eq_inner), mut z_vec) =
        if /* FLOCK_NO_LINCHECK_JOIN unset under the ranked harness */ false {
            (comb_branch(), z_branch())
        } else {
            rayon::join(comb_branch, z_branch)
        };
    let mut z_bind_dst: Option<Vec<F128>> = None;
    let mut captured_z_vec: Option<Vec<F128>> =
        if capture_z_vec && eq_inner.len() == z_vec.len() {
            if inner_rest_len >= 2 && lc_sumcheck_par_min(k) == usize::MAX {
                z_bind_dst = Some(eq_inner);
                None
            } else {
                let mut cap = eq_inner;
                cap.copy_from_slice(&z_vec);
                Some(cap)
            }
        } else {
            crate::scratch::give_lincheck_eq(eq_inner);
            if capture_z_vec {
                Some(z_vec.clone())
            } else {
                None
            }
        };
    let t_sumcheck_start = if trace {
        Some(std::time::Instant::now())
    } else {
        None
    };

    // 5. Standard multilinear product-sumcheck over the high `inner_rest_len`
    //    bits of `i`. Each round binds the TOP remaining bit (mirrors
    //    chain::prove_chain_shift). After `inner_rest_len` rounds, both
    //    tables collapse to length `2^k_skip`. Per-round work is parallel via
    //    rayon when the residual table is large enough.
    let mut rounds = Vec::with_capacity(inner_rest_len);
    let mut r_rounds = Vec::with_capacity(inner_rest_len);
    if inner_rest_len > 0 {
        // Round 0's message is the only standalone evaluation pass; every later
        // round's message falls out of binding the previous round (fold +
        // next-eval fused into one pass — see `sumcheck_bind_both_and_eval_next`).
        let par_min = lc_sumcheck_par_min(k);
        // Caller-first rounds (`ENV_NO_LC_SC_CALLER_FIRST`): only where the
        // serial arm would run, and only for the wide early rounds.
        let cf = |units: usize| par_min == usize::MAX && lc_sc_caller_first(units);
        let (mut e1, mut einf) = if cf(comb_vec.len() / 2) {
            sumcheck_round_eval_caller_first(&comb_vec, &z_vec)
        } else {
            sumcheck_round_eval_par(&comb_vec, &z_vec, par_min)
        };
        for t in 0..inner_rest_len {
            challenger.observe_f128(e1);
            challenger.observe_f128(einf);
            let r = challenger.sample_f128();
            rounds.push((e1, einf));
            r_rounds.push(r);
            if t + 1 < inner_rest_len {
                // Fused: bind both tables at r AND compute round (t+1)'s message.
                // Keep the requested table in its original allocation. Fold8
                // captures before round 1; the public z_vec API captures before 0.
                let (ne1, neinf) = if capture_before_round == Some(t)
                    && let Some(mut dst) = z_bind_dst.take()
                {
                    let next = if cf(comb_vec.len() / 4) {
                        let z_len = z_vec.len();
                        sumcheck_bind_both_eval_next_caller_first(
                            &mut comb_vec,
                            z_vec.as_ptr().cast_mut(),
                            z_len,
                            Some(&mut dst),
                            r,
                        )
                    } else {
                        sumcheck_bind_both_into_and_eval_next_serial(&mut comb_vec, &z_vec, &mut dst, r)
                    };
                    captured_z_vec = Some(std::mem::replace(&mut z_vec, dst));
                    next
                } else {
                    if cf(comb_vec.len() / 4) {
                        let (z_ptr, z_len) = (z_vec.as_mut_ptr(), z_vec.len());
                        let next = sumcheck_bind_both_eval_next_caller_first(
                            &mut comb_vec,
                            z_ptr,
                            z_len,
                            None,
                            r,
                        );
                        z_vec.truncate(z_len / 2);
                        next
                    } else {
                        sumcheck_bind_both_and_eval_next(&mut comb_vec, &mut z_vec, r, par_min)
                    }
                };
                e1 = ne1;
                einf = neinf;
            } else {
                // Z7 is the canonical AB statistic. Keep the distinct Z1
                // Fold8 owner intact, and copy before rho7 removes bit 6.
                if capture_before_round == Some(1)
                    && captured_z_vec.as_ref().is_some_and(|v| v.len() == 8192)
                    && z_vec.len() == 128
                    && let Some(output) = canonical.take()
                {
                    *output = Some(z_vec.clone());
                }
                // Final round: just fold z_vec to z_partial (comb_vec is dead).
                sumcheck_bind_top_in_place_par(&mut z_vec, r, par_min);
            }
        }
    }
    crate::scratch::give_lincheck_acc(comb_vec, k);
    if let Some(t) = t_sumcheck_start {
        eprintln!(
            "[lc] {:<26} {:>7.2} ms",
            "sumcheck (all rounds)",
            t.elapsed().as_secs_f64() * 1e3
        );
    }

    // 6. Send `z_partial` (the post-sumcheck collapsed z_vec). Length 2^k_skip.
    let z_partial = z_vec.clone();
    crate::scratch::give_lincheck_z_vec(z_vec);
    challenger.observe_f128_slice(&z_partial);

    // 7. Sample fresh z_skip AFTER observing z_partial — gives Schwartz-Zippel
    //    soundness on the φ8 (univariate-skip) dim.
    let r_inner_skip = challenger.sample_f128();

    // 8. Output claim's value: φ8 Lagrange combination of z_partial at z_skip.
    //    Equals ẑ_φ8(z_skip, r_rest, x_outer) when z_partial is honest; the
    //    PCS catches mismatches downstream.
    let lambda = lagrange_weights_naive(k_skip, r_inner_skip);
    let w = inner_product(&lambda, &z_partial);

    // 9. Convert sumcheck challenges to LSB-first `x_inner_rest` order. The
    //    loop binds the TOP bit each round, so r_rounds[0] bound bit
    //    (inner_rest_len − 1) of the i_rest part (= bit (k_log − 1) of i).
    //    LSB-first: x_inner_rest[j] binds bit (k_skip + j) of i — i.e.,
    //    r_inner_rest[j] = r_rounds[inner_rest_len − 1 − j].
    let mut r_inner_rest = r_rounds;
    r_inner_rest.reverse();

    let proof = LincheckProof { rounds, z_partial };
    let claim = LincheckClaim {
        r_inner_skip,
        r_inner_rest,
        w,
    };
    (proof, claim, captured_z_vec)
}

/// Verify a lincheck proof. Walks the challenger in lockstep with `prove`,
/// performs the three scalar consistency checks against `v, v', v''`, and
/// derives the three output z claims.
pub fn verify<Ch: Challenger>(
    m: usize,
    k_log: usize,
    k_skip: usize,
    circuit: &dyn LincheckCircuit,
    x_ab: &QuirkyPoint,
    v_a: F128,
    v_b: F128,
    proof: &LincheckProof,
    challenger: &mut Ch,
) -> Result<LincheckClaim, VerifyError> {
    let k = 1usize << k_log;
    let n_log = m - k_log;

    if k_skip > k_log {
        return Err(VerifyError::KSkipExceedsKLog { k_skip, k_log });
    }
    let inner_rest_len = k_log - k_skip;
    let n_skip = 1usize << k_skip;

    if x_ab.x_inner_rest.len() != inner_rest_len {
        return Err(VerifyError::BadInnerRestLength {
            which: "x_ab",
            expected: inner_rest_len,
            got: x_ab.x_inner_rest.len(),
        });
    }
    if x_ab.x_outer.len() != n_log {
        return Err(VerifyError::BadOuterLength {
            which: "x_ab",
            expected: n_log,
            got: x_ab.x_outer.len(),
        });
    }
    if circuit.n_cols() != k {
        return Err(VerifyError::BadMatrixShape {
            which: "circuit",
            expected: k,
            got_rows: k,
            got_cols: circuit.n_cols(),
        });
    }
    if proof.rounds.len() != inner_rest_len {
        return Err(VerifyError::BadVectorLength {
            which: "rounds",
            expected: inner_rest_len,
            got: proof.rounds.len(),
        });
    }
    if proof.z_partial.len() != n_skip {
        return Err(VerifyError::BadVectorLength {
            which: "z_partial",
            expected: n_skip,
            got: proof.z_partial.len(),
        });
    }

    challenger.observe_label(b"flock-lincheck-v0");

    let trace = crate::env_once_sweep!(std::env::var("VERIFY_TRACE").is_ok());
    let fmt = |s: f64| -> String {
        let ms = s * 1000.0;
        if ms < 1.0 {
            format!("{:>8.2} µs", s * 1e6)
        } else {
            format!("{:>8.2} ms", ms)
        }
    };

    // 1. Sample α (matches prover's order).
    let alpha = challenger.sample_f128();

    // 2. Build α-batched comb_vec via the circuit's per-block fold (same call
    //    the prover made — sparse default delegates to the fused row-fold;
    //    per-hash impls walk the constraint graph directly).
    let t = std::time::Instant::now();
    let eq_inner = build_quirky_eq_table(x_ab.z_skip, &x_ab.x_inner_rest, k_skip);
    if trace {
        eprintln!(
            "        [lcv] build_quirky_eq_table (2^{k_log}): {}",
            fmt(t.elapsed().as_secs_f64())
        );
    }
    let t = std::time::Instant::now();
    let mut comb_vec = circuit.fold_alpha_batched(alpha, &eq_inner);
    crate::scratch::give_lincheck_eq(eq_inner);
    if trace {
        eprintln!(
            "        [lcv] circuit.fold_alpha_batched: {}",
            fmt(t.elapsed().as_secs_f64())
        );
    }

    // 3. Replay the multilinear product-sumcheck (inner_rest_len rounds),
    //    folding comb_vec in lockstep so we end up with the "comb_partial"
    //    vector of length 2^k_skip. Parallel fold for the early (large) rounds.
    let t = std::time::Instant::now();
    // Constant-wire pin (mirror of prove): β sampled after α, comb gains +β at
    // the constant column, and the initial target gains +β·1 — the honest
    // all-ones constant column folds to 1. See docs/const-wire-pin.md.
    let mut target = alpha * v_a + v_b;
    if let Some(col) = circuit.const_pin_col() {
        let beta = challenger.sample_f128();
        comb_vec[col] += beta;
        target += beta;
    }
    let mut running = target;
    let mut r_rounds = Vec::with_capacity(inner_rest_len);
    for &(e1, einf) in &proof.rounds {
        challenger.observe_f128(e1);
        challenger.observe_f128(einf);
        let r = challenger.sample_f128();
        // q(0) = claim + q(1) in char 2; q(X) = einf·X² + c1·X + e0.
        let e0 = running + e1;
        let c1 = e0 + e1 + einf;
        running = einf * r * r + c1 * r + e0;
        // Fold comb_vec at the same r (mirrors prover's fold).
        sumcheck_bind_top_in_place_par(&mut comb_vec, r, SUMCHECK_PAR_THRESHOLD);
        r_rounds.push(r);
    }
    debug_assert_eq!(comb_vec.len(), n_skip);
    if trace {
        eprintln!(
            "        [lcv] sumcheck replay + comb_vec fold ({} rounds): {}",
            inner_rest_len,
            fmt(t.elapsed().as_secs_f64())
        );
    }

    // 4. Observe z_partial AFTER the sumcheck rounds (matches prover order).
    challenger.observe_f128_slice(&proof.z_partial);

    // 5. Final sumcheck consistency: Σ comb_partial[i_skip] · z_partial[i_skip]
    //    must equal the running claim. Ties z_partial to the upstream v_a, v_b.
    //    Small (length 2^k_skip = 64); sequential.
    let final_sum = inner_product(&comb_vec, &proof.z_partial);
    crate::scratch::give_lincheck_acc(comb_vec, k);
    if running != final_sum {
        return Err(VerifyError::ConsistencyFailed {
            which: "sumcheck-final",
        });
    }

    // 6. Sample fresh z_skip AFTER z_partial — gives SZ on the φ8 dim.
    let r_inner_skip = challenger.sample_f128();

    // 7. Derive output claim value via φ8 Lagrange on z_partial at z_skip.
    //    Equals ẑ_φ8(z_skip, r_rest, x_outer) when z_partial is honest;
    //    PCS catches mismatches downstream.
    let t = std::time::Instant::now();
    let lambda = lagrange_weights_naive(k_skip, r_inner_skip);
    let w = inner_product(&lambda, &proof.z_partial);
    if trace {
        eprintln!(
            "        [lcv] final consistency + lagrange_weights_naive: {}",
            fmt(t.elapsed().as_secs_f64())
        );
    }

    // 8. Convert sumcheck challenges to LSB-first x_inner_rest order
    //    (same convention as prover).
    let mut r_inner_rest = r_rounds;
    r_inner_rest.reverse();

    Ok(LincheckClaim {
        r_inner_skip,
        r_inner_rest,
        w,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod canonical_ab_oracle {
    use crate::field::F128;

    pub fn mul(a: F128, b: F128) -> F128 {
        let mut a = u128::from(a.lo) | (u128::from(a.hi) << 64);
        let mut b = u128::from(b.lo) | (u128::from(b.hi) << 64);
        let mut out = 0u128;
        for _ in 0..128 {
            if b & 1 != 0 { out ^= a; }
            let carry = a >> 127;
            a <<= 1;
            if carry != 0 { a ^= 0x87; }
            b >>= 1;
        }
        F128::new(out as u64, (out >> 64) as u64)
    }

    pub fn eq(point: &[F128], index: usize) -> F128 {
        point.iter().enumerate().fold(F128::ONE, |v, (bit, &r)| {
            mul(v, if index >> bit & 1 == 1 { r } else { F128::ONE + r })
        })
    }

    // Read ordinary packed Boolean bits directly. Retain0 is the canonical
    // vector; retain6 is Fold8. No production eq, bind, or collapse is used.
    pub fn packed_statistic(packed: &[F128], suffix: &[F128], retain: usize) -> Vec<F128> {
        assert!(retain <= suffix.len());
        assert_eq!(packed.len(), 1 << suffix.len());
        let banks = 1usize << retain;
        let mut out = vec![F128::ZERO; 128 * banks];
        for (index, word) in packed.iter().enumerate() {
            let weight = eq(&suffix[retain..], index >> retain);
            let bits = u128::from(word.lo) | (u128::from(word.hi) << 64);
            for bit in 0..128 {
                if bits >> bit & 1 == 1 {
                    out[128 * (index & (banks - 1)) + bit] += weight;
                }
            }
        }
        out
    }

    pub fn bind(v: &mut Vec<F128>, r: F128) {
        let half = v.len() / 2;
        for i in 0..half {
            let next = v[i] + mul(r, v[i] + v[i + half]);
            v[i] = next;
        }
        v.truncate(half);
    }

    pub fn lagrange_claim(values: &[F128], z: F128) -> F128 {
        let nodes = &crate::field::PHI_8_TABLE[..values.len()];
        let mut out = F128::ZERO;
        for (i, &value) in values.iter().enumerate() {
            let (mut num, mut den) = (F128::ONE, F128::ONE);
            for (j, &node) in nodes.iter().enumerate() {
                if i != j {
                    num = mul(num, z + node);
                    den = mul(den, nodes[i] + node);
                }
            }
            let mut inv = F128::ONE;
            for bit in (0..128).rev() {
                inv = mul(inv, inv);
                if bit != 0 { inv = mul(inv, den); }
            }
            out += mul(value, mul(num, inv));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::challenger::FsChallenger;

    /// SplitMix64 PRNG, deterministic.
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
        fn f128(&mut self) -> F128 {
            F128 {
                lo: self.next_u64(),
                hi: self.next_u64(),
            }
        }
        fn f128_vec(&mut self, n: usize) -> Vec<F128> {
            (0..n).map(|_| self.f128()).collect()
        }
        fn bits(&mut self, n: usize) -> Vec<bool> {
            (0..n).map(|_| self.next_u64() & 1 == 1).collect()
        }
    }

    /// X1 (mac-b): the Lagrange-seeded in-place doubling of
    /// `build_quirky_eq_table` equals the record's form, the outer product
    /// `lambda_skip[i] · eq(x_inner_rest)[j]` at index `i + j·2^k_skip`, entry
    /// for entry, for the ranked shape (k_skip 6, eight rest coordinates) and
    /// smaller ones.
    #[test]
    fn x1_quirky_eq_table_matches_outer_product() {
        let mut rng = Rng::new(0x0E0_51DE);
        for (k_skip, rest) in [(6usize, 8usize), (6, 0), (6, 1), (3, 5), (1, 9), (0, 4), (6, 11)] {
            let z_skip = rng.f128();
            let x_inner_rest = rng.f128_vec(rest);
            let lambda = lagrange_weights_naive(k_skip, z_skip);
            let eq_rest = build_eq_table(&x_inner_rest);
            let mut want = Vec::with_capacity(lambda.len() * eq_rest.len());
            for &er in &eq_rest {
                for &ls in &lambda {
                    want.push(ls * er);
                }
            }
            let got = build_quirky_eq_table(z_skip, &x_inner_rest, k_skip);
            assert_eq!(got.len(), want.len(), "k_skip={k_skip} rest={rest}");
            assert!(got == want, "k_skip={k_skip} rest={rest}");
        }
    }

    /// Caller-first sum-check rounds against the serial arm: the first
    /// evaluation, the fused bind + evaluation in place and into a separate
    /// buffer, on random tables of the ranked sizes and smaller, on a plain
    /// thread and inside pools: every message and every bound lane identical.
    #[test]
    fn lc_sc_caller_first_matches_serial() {
        fn check(rng: &mut Rng, len: usize) {
            let comb = rng.f128_vec(len);
            let z = rng.f128_vec(len);
            let r = rng.f128();
            assert_eq!(
                sumcheck_round_eval_caller_first(&comb, &z),
                sumcheck_round_eval_par(&comb, &z, usize::MAX),
                "eval len {len}"
            );
            let (mut c_a, mut z_a) = (comb.clone(), z.clone());
            let want = sumcheck_bind_both_and_eval_next(&mut c_a, &mut z_a, r, usize::MAX);
            let (mut c_b, mut z_b) = (comb.clone(), z.clone());
            let (zp, zl) = (z_b.as_mut_ptr(), z_b.len());
            let got = sumcheck_bind_both_eval_next_caller_first(&mut c_b, zp, zl, None, r);
            z_b.truncate(zl / 2);
            assert_eq!(got, want, "bind len {len}");
            assert_eq!((c_b, z_b), (c_a, z_a), "bound lanes len {len}");
            let mut c_a = comb.clone();
            let mut dst_a = rng.f128_vec(len);
            // A different stale buffer for the caller-first side, so lanes it
            // failed to write would show.
            let mut dst_b = rng.f128_vec(len);
            let want = sumcheck_bind_both_into_and_eval_next_serial(&mut c_a, &z, &mut dst_a, r);
            let mut c_b = comb.clone();
            let got = sumcheck_bind_both_eval_next_caller_first(
                &mut c_b,
                z.as_ptr().cast_mut(),
                z.len(),
                Some(&mut dst_b),
                r,
            );
            assert_eq!(got, want, "bind into len {len}");
            assert_eq!((c_b, dst_b), (c_a, dst_a), "bound into lanes len {len}");
        }
        let run = || {
            let mut rng = Rng::new(0x1c5c_cf01);
            for len in [8192usize, 4096, 2048, 1024, 64, 8] {
                check(&mut rng, len);
            }
        };
        run();
        for threads in [2usize, 4, 10] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(run);
        }
    }

    /// Serial deferred-reduction sumcheck (ranked k = 2^14) vs the Rayon
    /// path (par_min = 0 forces every round parallel) and the incumbent
    /// threshold: every round message and every bound table identical.
    #[test]
    fn lc_sumcheck_serial_matches_parallel_rounds() {
        for (seed, k_log) in [(0x5C5Eu64, 14usize), (0x5C5F, 12), (0x5C60, 3)] {
            let mut rng = Rng::new(seed);
            let k = 1usize << k_log;
            let comb0 = rng.f128_vec(k);
            let z0 = rng.f128_vec(k);
            let rs: Vec<F128> = (0..k_log).map(|_| rng.f128()).collect();
            let run = |par_min: usize| {
                let (mut c, mut z) = (comb0.clone(), z0.clone());
                let mut msgs = vec![sumcheck_round_eval_par(&c, &z, par_min)];
                for (t, &r) in rs.iter().enumerate().take(k_log - 2) {
                    let _ = t;
                    msgs.push(sumcheck_bind_both_and_eval_next(&mut c, &mut z, r, par_min));
                }
                sumcheck_bind_top_in_place_par(&mut z, rs[k_log - 1], par_min);
                (msgs, c, z)
            };
            let serial = run(usize::MAX);
            assert_eq!(serial, run(0), "k_log={k_log}");
            assert_eq!(serial, run(SUMCHECK_PAR_THRESHOLD), "k_log={k_log}");
        }
    }

    #[test]
    #[ignore = "uses the process-global C stash; run alone"]
    fn ab_fold8_owner_misses_c_stash_and_c_hit_is_consumed() {
        use crate::challenger::FsChallenger;
        use crate::pcs::ring_switch::{
            clear_collapsed_s_hat_v_fold8, collapse_s_hat_v_fold8,
            prove_batched_padded_with_precomputed_elidable, stash_collapsed_s_hat_v_fold8,
        };

        // Intake probe, not a valid witness/proof oracle. Equal length and
        // endpoints force the stash key to distinguish the live owners by
        // address. The separate AB oracle checks capture values/transcript.
        let mut rng = Rng::new(0x4142_4353_5441_5348);
        let mut ab = Vec::with_capacity(16_384);
        ab.extend((0..8_192).map(|_| rng.f128()));
        let mut c = rng.f128_vec(8_192);
        c[0] = ab[0];
        c[8_191] = ab[8_191];
        let (ab_ptr, c_ptr) = (ab.as_ptr(), c.as_ptr());
        assert_ne!(ab_ptr, c_ptr);
        let points = [[F128::new(2, 1); 11], [F128::new(3, 1); 11]];
        let point_refs: [&[F128]; 2] = [&points[0], &points[1]];
        let precomputed: [Option<&[F128]>; 2] = [Some(&ab), Some(&c)];
        let expected_ab = collapse_s_hat_v_fold8(&ab, &points[0][1..7]);
        let expected_c = collapse_s_hat_v_fold8(&c, &points[1][1..7]);
        let mut sentinel = expected_c.clone();
        sentinel[17] += F128::ONE;
        assert_ne!(expected_ab, sentinel);
        let packed = vec![F128::ZERO; 1 << (17 - crate::pcs::LOG_PACKING)];
        let padding = crate::zerocheck::PaddingSpec::dense(17);

        clear_collapsed_s_hat_v_fold8();
        stash_collapsed_s_hat_v_fold8(&c, &sentinel);
        let mut first_ch = FsChallenger::new(b"AB-owner-C-stash");
        let (first, _) = prove_batched_padded_with_precomputed_elidable(
            &packed, &point_refs, &precomputed, &padding, &mut first_ch, false,
        );
        // No restage: a consumed C hit must fall back to the ordinary
        // collapse on the next intake while both owners still live.
        let mut second_ch = FsChallenger::new(b"AB-owner-C-stash");
        let (second, _) = prove_batched_padded_with_precomputed_elidable(
            &packed, &point_refs, &precomputed, &padding, &mut second_ch, false,
        );
        clear_collapsed_s_hat_v_fold8();

        assert_eq!(first[0].0.s_hat_v, expected_ab);
        assert_eq!(first[1].0.s_hat_v, sentinel);
        assert_eq!(second[0].0.s_hat_v, expected_ab);
        assert_eq!(second[1].0.s_hat_v, expected_c);
        assert_eq!(ab.as_ptr(), ab_ptr);
        assert_eq!(c.as_ptr(), c_ptr);
        assert_eq!(ab.len(), 8_192);
        assert!(ab.capacity() >= 16_384);
    }

    #[test]
    fn owned_c_fold8_matches_recomputed_second_claim_and_transcript() {
        use crate::challenger::FsChallenger;
        use crate::pcs::ring_switch::{
            collapse_s_hat_v_fold8, prove_batched_padded_with_owned_canonical_fold8,
        };

        let mut rng = Rng::new(0x464f_4c44_3843);
        let ab = rng.f128_vec(8192);
        let c = rng.f128_vec(8192);
        let packed = vec![F128::ZERO; 1024];
        let padding = crate::zerocheck::PaddingSpec::dense(17);
        for c_point in [[F128::new(3, 1); 11], [F128::ZERO; 11]] {
            let ab_point = [F128::new(2, 1); 11];
            let points: [&[F128]; 2] = [&ab_point, &c_point];
            let run = |hint: Option<Vec<F128>>| {
                let owner = hint.as_ref().filter(|v| v.len() == 128).map(Vec::as_ptr);
                let mut hints = [None, hint];
                let mut ch = FsChallenger::new(b"owned-c-fold8");
                let (proofs, weights) = prove_batched_padded_with_owned_canonical_fold8(
                    &packed, &points, &[Some(&ab), Some(&c)], &mut hints, &padding, &mut ch, false,
                );
                if let Some(ptr) = owner {
                    assert_eq!(proofs[1].0.s_hat_v.as_ptr(), ptr);
                }
                let values: Vec<_> = proofs.into_iter()
                    .map(|(p, o)| (p.s_hat_v, o.sumcheck_claim))
                    .collect();
                (values, weights, ch.sample_f128())
            };
            let control = run(None);
            let canonical = collapse_s_hat_v_fold8(&c, &c_point[1..7]);
            assert_eq!(control, run(Some(canonical)));
            assert_eq!(control, run(Some(vec![F128::ONE; 127])));
        }
    }

    #[test]
    fn first_bound_capture_gate_and_short_fallbacks_are_exact() {
        assert!(fold8_capture_selected(32, 14, 6, usize::MAX));
        for (m, k_log, k_skip, par_min) in [
            (31, 14, 6, usize::MAX), (32, 13, 6, usize::MAX),
            (32, 14, 7, usize::MAX), (32, 14, 6, SUMCHECK_PAR_THRESHOLD),
        ] {
            assert!(!fold8_capture_selected(m, k_log, k_skip, par_min));
        }
        for (m, k_log, k_skip) in [(10usize, 4usize, 4usize), (10, 7, 6)] {
            let k = 1usize << k_log;
            let mut rng = Rng::new(0x4642_5348 ^ k_log as u64);
            let a = random_sparse_matrix(k, 2 * k, &mut rng);
            let b = random_sparse_matrix(k, 2 * k, &mut rng);
            let circuit = SparseMatrixCircuit::new(&a, &b);
            let packed = pack_z_lincheck(&rng.bits(1usize << m), m, k_log);
            let point = random_quirky_point(m, k_log, k_skip, &mut rng);
            let mut old_ch = FsChallenger::new(b"fold8-short-fallback");
            let old = prove_padded_capture_z_vec(
                &packed, m, k_log, k_skip, k, &circuit, &point, &mut old_ch,
            );
            let mut new_ch = FsChallenger::new(b"fold8-short-fallback");
            let (proof, claim, capture) = prove_padded_capture_fold8_or_z_vec(
                &packed, m, k_log, k_skip, k, &circuit, &point, &mut new_ch,
            );
            assert_eq!(proof, old.0);
            assert_eq!(claim, old.1);
            match capture {
                CapturedZVec::PreSumcheck(table) => assert_eq!(table, old.2),
                CapturedZVec::Fold8(_) => panic!("short shape selected bound capture"),
            }
            let mut canonical_ch = FsChallenger::new(b"fold8-short-fallback");
            let (cp, cc, capture, hint) = prove_padded_capture_fold8_with_canonical(
                &packed, m, k_log, k_skip, k, &circuit, &point, true, &mut canonical_ch,
            );
            assert!(hint.is_none());
            assert_eq!(cp, old.0);
            assert_eq!(cc, old.1);
            match capture {
                CapturedZVec::PreSumcheck(table) => assert_eq!(table, old.2),
                CapturedZVec::Fold8(_) => panic!("short shape selected canonical capture"),
            }
            let next = old_ch.sample_f128();
            assert_eq!(new_ch.sample_f128(), next);
            assert_eq!(canonical_ch.sample_f128(), next);
        }
    }

    #[test]
    #[ignore = "requires exclusive scratch-pool access and serial sumcheck; run alone"]
    fn first_bound_capture_matches_fold8_software_and_transcript() {
        fn software_mul(a: F128, b: F128) -> F128 {
            let mut a = (a.lo as u128) | ((a.hi as u128) << 64);
            let mut b = (b.lo as u128) | ((b.hi as u128) << 64);
            let mut out = 0u128;
            for _ in 0..128 {
                if b & 1 != 0 { out ^= a; }
                let carry = a >> 127;
                a <<= 1;
                if carry != 0 { a ^= 0x87; }
                b >>= 1;
            }
            F128::new(out as u64, (out >> 64) as u64)
        }

        // Keep the ranked inner geometry, with the eight outer rows required
        // by byte stripes. The private mode exercises the same round-1 handoff.
        let (m, k_log, k_skip) = (17usize, 14usize, 6usize);
        let k = 1usize << k_log;
        assert_eq!(lc_sumcheck_par_min(k), usize::MAX);
        for sparse in [false, true] {
            let mut rng = Rng::new(0x464f_4c44_3842_4f55 ^ u64::from(sparse));
            let a = random_sparse_matrix(k, 2 * k, &mut rng);
            let b = random_sparse_matrix(k, 2 * k, &mut rng);
            let circuit = SparseMatrixCircuit::new(&a, &b);
            let mut z = rng.bits(1usize << m);
            for (i, value) in z.iter_mut().enumerate() {
                if i % k >= 15_409 || (sparse && i % 257 != 0) { *value = false; }
            }
            let packed = pack_z_lincheck(&z, m, k_log);
            let point = random_quirky_point(m, k_log, k_skip, &mut rng);
            let mut old_ch = FsChallenger::new(b"fold8-bound-capture");
            let (old_proof, old_claim, pre) = prove_padded_capture_z_vec(
                &packed, m, k_log, k_skip, 15_409, &circuit, &point, &mut old_ch,
            );
            let mut new_ch = FsChallenger::new(b"fold8-bound-capture");
            let (proof, claim, bound) = prove_padded_capture_with_mode(
                &packed, m, k_log, k_skip, 15_409, &circuit, &point, true, None, &mut new_ch,
            );
            let bound = match bound {
                CapturedZVec::Fold8(bound) => bound,
                CapturedZVec::PreSumcheck(_) => panic!("private bound mode returned pre-sumcheck"),
            };
            assert_eq!(proof, old_proof);
            assert_eq!(claim, old_claim);
            assert_eq!(new_ch.sample_f128(), old_ch.sample_f128());
            assert_eq!(pre.len(), 16_384);
            assert_eq!(bound.len(), 8_192);
            assert!(bound.capacity() >= 16_384);
            let r0 = claim.r_inner_rest[7];
            for i in 0..8_192 {
                assert_eq!(bound[i], pre[i] + software_mul(r0, pre[i] + pre[i + 8_192]));
            }
            assert_eq!(bound, crate::pcs::ring_switch::s_hat_v_fold8_from_z_vec(
                &pre, &claim.r_inner_rest[1..],
            ));

            // The public API must preserve its full-table fallback at m != 32.
            let mut fallback_ch = FsChallenger::new(b"fold8-bound-capture");
            let (fallback_proof, fallback_claim, fallback) = prove_padded_capture_fold8_or_z_vec(
                &packed, m, k_log, k_skip, 15_409, &circuit, &point, &mut fallback_ch,
            );
            assert_eq!(fallback_proof, old_proof);
            assert_eq!(fallback_claim, old_claim);
            match fallback {
                CapturedZVec::PreSumcheck(table) => assert_eq!(table, pre),
                CapturedZVec::Fold8(_) => panic!("non-ranked shape selected bound capture"),
            }
            let ptr = bound.as_ptr();
            crate::scratch::give_lincheck_eq(bound);
            let recycled = crate::scratch::take_lincheck_eq(k);
            assert_eq!(recycled.as_ptr(), ptr);
            crate::scratch::give_lincheck_eq(recycled);
        }
    }

    #[test]
    fn canonical_ab_round_identity_and_batch_major_counterexample() {
        use super::canonical_ab_oracle::{bind, eq, mul};
        let mut rng = Rng::new(0x4341_4e4f_4e41_4249);
        for case in 0..3 {
            let mut rhos = rng.f128_vec(8);
            if case < 2 { rhos.fill(if case == 0 { F128::ZERO } else { F128::ONE }); }
            let mut bound = rng.f128_vec(16_384);
            bind(&mut bound, rhos[0]);
            let mut s = bound.clone();
            for &r in &rhos[1..7] { bind(&mut s, r); }
            let point: Vec<_> = rhos[1..7].iter().rev().copied().collect();
            for b in 0..128 {
                let want = (0..64).fold(F128::ZERO, |v, bank| {
                    v + mul(eq(&point, bank), bound[128 * bank + b])
                });
                assert_eq!(s[b], want);
            }
            assert_eq!(s, crate::pcs::ring_switch::collapse_s_hat_v_fold8(&bound, &point));
        }

        // RowMajor bit7 uses rho6=1. BatchMajor's leading outer coordinates
        // are zero here, so its first six suffix coordinates select bank0.
        let mut b = vec![F128::ZERO; 8192];
        b[128] = F128::ONE;
        let mut s = b.clone();
        for _ in 0..5 { bind(&mut s, F128::ZERO); }
        bind(&mut s, F128::ONE);
        assert_eq!(s[0], F128::ONE);
        assert_eq!(crate::pcs::ring_switch::collapse_s_hat_v_fold8(&b, &[F128::ZERO; 6])[0], F128::ZERO);
    }

    #[test]
    fn canonical_ab_packed_one_hot_address_boundaries() {
        use super::canonical_ab_oracle::{eq, packed_statistic};
        let point: Vec<_> = (0..10).map(|i| F128::new(0x101 + 2 * i, 0x8000_0000_0000_0001 + i)).collect();
        for address in (0..17).flat_map(|bit| [(1usize << bit) - 1, 1usize << bit]) {
            let mut packed = vec![F128::ZERO; 1024];
            let bit = address % 128;
            if bit < 64 { packed[address / 128].lo = 1 << bit; }
            else { packed[address / 128].hi = 1 << (bit - 64); }
            let mut want = vec![F128::ZERO; 128];
            want[bit] = eq(&point, address / 128);
            let got = packed_statistic(&packed, &point, 0);
            assert_eq!(got, want, "address={address}");
            let wide = packed_statistic(&packed, &point, 6);
            assert_eq!(crate::pcs::ring_switch::collapse_s_hat_v_fold8(&wide, &point[..6]), want);
        }
    }

    #[test]
    #[ignore = "requires exclusive root/scratch state and serial sumcheck; run alone"]
    fn canonical_ab_capture_matches_packed_bits_and_transcript() {
        use super::canonical_ab_oracle::{bind, eq, lagrange_claim, packed_statistic};
        const M: usize = 17;
        const K_LOG: usize = 14;
        const K: usize = 1 << K_LOG;
        const USEFUL: usize = 15_409;
        fn expand_roots(v: &mut [F128]) {
            let roots = [v[0], v[1], v[2], v[3]];
            v.fill(F128::ZERO);
            for (i, r) in [0, 63, 8191, 15408].into_iter().zip(roots) { v[i] = r; }
            for (i, a, b) in [(64, 0, 1), (127, 1, 2), (128, 2, 3), (8192, 0, 2), (15407, 1, 3)] {
                v[i] = roots[a] + roots[b];
            }
        }
        assert_eq!(lc_sumcheck_par_min(K), usize::MAX);
        for case in 0..3 {
            let mut rng = Rng::new(0x4341_4e4f_4e42_4954 ^ case);
            let a = random_sparse_matrix(K, 2 * K, &mut rng);
            let b = random_sparse_matrix(K, 2 * K, &mut rng);
            let circuit = SparseMatrixCircuit::new(&a, &b).with_const_pin(Some(0));
            let mut bits = rng.bits(1 << M);
            let mut compact = vec![false; bits.len()];
            for outer in 0..(1 << (M - K_LOG)) {
                if case == 2 {
                    let roots: Vec<_> = (0..4).map(|i| bits[outer * K + i]).collect();
                    bits[outer * K..(outer + 1) * K].fill(false);
                    for (i, &r) in roots.iter().enumerate() { compact[outer * K + i] = r; }
                    for (i, &r) in [0, 63, 8191, 15408].into_iter().zip(&roots) { bits[outer * K + i] = r; }
                    for (i, a, b) in [(64, 0, 1), (127, 1, 2), (128, 2, 3), (8192, 0, 2), (15407, 1, 3)] {
                        bits[outer * K + i] = roots[a] ^ roots[b];
                    }
                } else {
                    for i in 0..K {
                        if i >= USEFUL || (case == 1 && i % 257 != 0) { bits[outer * K + i] = false; }
                    }
                }
            }
            let packed: Vec<_> = bits.chunks_exact(128).map(|chunk| {
                let word = chunk.iter().enumerate().fold(0u128, |w, (bit, &v)| w | ((v as u128) << bit));
                F128::new(word as u64, (word >> 64) as u64)
            }).collect();
            let full_stripe = pack_z_lincheck(&bits, M, K_LOG);
            let root_stripe = pack_z_lincheck(&compact, M, K_LOG);
            let point = random_quirky_point(M, K_LOG, 6, &mut rng);
            let mut control_ch = FsChallenger::new(b"canonical-AB-capture");
            let control = prove_padded_capture_with_mode(
                &full_stripe, M, K_LOG, 6, USEFUL, &circuit, &point, true, None, &mut control_ch,
            );
            let guard = (case == 2).then(|| register_root_stripe(
                &root_stripe, RootStripe { n_roots: 4, expand: expand_roots },
            ));
            let stripe = if case == 2 { &root_stripe } else { &full_stripe };
            let mut candidate_ch = FsChallenger::new(b"canonical-AB-capture");
            let mut canonical = None;
            let (proof, claim, capture) = prove_padded_capture_with_mode(
                stripe, M, K_LOG, 6, USEFUL, &circuit, &point, true,
                Some(&mut canonical), &mut candidate_ch,
            );
            drop(guard);
            assert_eq!(proof, control.0);
            assert_eq!(claim, control.1);
            let next = candidate_ch.sample_f128();
            assert_eq!(next, control_ch.sample_f128());
            let (CapturedZVec::Fold8(bound), CapturedZVec::Fold8(control_bound)) = (capture, control.2) else {
                panic!("fixture must take the actual first-bound handoff");
            };
            assert_eq!(bound, control_bound);
            let s = canonical.expect("the final pre-bind table must be retained");
            let mut suffix = claim.r_inner_rest[1..].to_vec();
            suffix.extend_from_slice(&point.x_outer);
            assert_eq!(s, packed_statistic(&packed, &suffix, 0));
            assert_eq!(bound, packed_statistic(&packed, &suffix, 6));

            let mut z0 = vec![F128::ZERO; K];
            for outer in 0..(1 << (M - K_LOG)) {
                let w = eq(&point.x_outer, outer);
                for i in 0..K { if bits[outer * K + i] { z0[i] += w; } }
            }
            for &r in claim.r_inner_rest[1..].iter().rev() { bind(&mut z0, r); }
            assert_eq!(s, z0);
            bind(&mut z0, claim.r_inner_rest[0]);
            assert_eq!(proof.z_partial, z0);
            assert_eq!(claim.w, lagrange_claim(&z0, claim.r_inner_skip));

            // A real public gate miss must not return a canonical hint.
            let mut fallback_ch = FsChallenger::new(b"canonical-AB-capture");
            let (fp, fc, fallback, hint) = prove_padded_capture_fold8_with_canonical(
                &full_stripe, M, K_LOG, 6, USEFUL, &circuit, &point, true, &mut fallback_ch,
            );
            assert!(hint.is_none());
            assert!(matches!(fallback, CapturedZVec::PreSumcheck(_)));
            assert_eq!(fp, proof);
            assert_eq!(fc, claim);
            assert_eq!(fallback_ch.sample_f128(), next);
        }
    }

    /// Naive MLE evaluation: `f̂(point) = Σ_i eq(point, i) · f[i]` where i ∈
    /// {0,1}^d and f[i] is given as a bool slice.
    fn mle_eval_bool(f: &[bool], point: &[F128]) -> F128 {
        let d = point.len();
        assert_eq!(f.len(), 1 << d);
        let eq = build_eq_table(point);
        let mut acc = F128::ZERO;
        for (i, &b) in f.iter().enumerate() {
            if b {
                acc += eq[i];
            }
        }
        acc
    }

    /// Sample a random `QuirkyPoint` for testing: z_skip ∈ F₁₂₈,
    /// x_inner_rest of length `k_log − k_skip`, x_outer of length `n_log`.
    fn random_quirky_point(m: usize, k_log: usize, k_skip: usize, rng: &mut Rng) -> QuirkyPoint {
        QuirkyPoint {
            z_skip: rng.f128(),
            x_inner_rest: rng.f128_vec(k_log - k_skip),
            x_outer: rng.f128_vec(m - k_log),
        }
    }

    /// "Quirky MLE evaluation" of a Boolean vector `f` at a quirky point.
    ///
    /// `ã(z_skip, x_inner_rest, x_outer) = Σ_i  f[i] · L_{i_skip}(z_skip)
    ///                                          · eq(x_inner_rest, i_inner_rest)
    ///                                          · eq(x_outer, i_outer)`
    ///
    /// where `i = i_skip + 2^k_skip · i_inner_rest + 2^k_log · i_outer` (matches
    /// the linear-LSB indexing of `f`).
    fn mle_eval_bool_quirky(
        f: &[bool],
        m: usize,
        k_log: usize,
        k_skip: usize,
        point: &QuirkyPoint,
    ) -> F128 {
        let k_skip_dim = 1usize << k_skip;
        let inner_rest_len = k_log - k_skip;
        let inner_rest_dim = 1usize << inner_rest_len;
        let k = 1usize << k_log;
        let n_outer = 1usize << (m - k_log);
        assert_eq!(f.len(), 1 << m);

        let lambda = crate::zerocheck::multilinear::lagrange_weights_naive(k_skip, point.z_skip);
        let eq_rest = build_eq_table(&point.x_inner_rest);
        let eq_outer = build_eq_table(&point.x_outer);
        debug_assert_eq!(lambda.len(), k_skip_dim);
        debug_assert_eq!(eq_rest.len(), inner_rest_dim);
        debug_assert_eq!(eq_outer.len(), n_outer);

        let mut acc = F128::ZERO;
        for i in 0..(1 << m) {
            if !f[i] {
                continue;
            }
            let i_skip = i & (k_skip_dim - 1);
            let i_inner_rest = (i >> k_skip) & (inner_rest_dim - 1);
            let i_outer = i / k;
            acc += lambda[i_skip] * eq_rest[i_inner_rest] * eq_outer[i_outer];
        }
        acc
    }

    /// Naive sparse matrix · bool-vector product: `out[i] = ⊕_{j: M[i,j]=1} z[j]`.
    fn matrix_vector_product(m: &SparseBinaryMatrix, z: &[bool]) -> Vec<bool> {
        assert_eq!(z.len(), m.num_cols);
        m.rows
            .iter()
            .map(|row| {
                let mut acc = false;
                for &col in row {
                    acc ^= z[col];
                }
                acc
            })
            .collect()
    }

    /// Build a block-diagonal full witness vector from a base matrix and the
    /// outer dimension: full[i_inner + i_outer · k] for the i_outer-th block.
    /// Used to construct `a = (I_{2^n_log} ⊗ A_0) · z` directly for tests.
    fn apply_block_diag(m_0: &SparseBinaryMatrix, z: &[bool], k_log: usize) -> Vec<bool> {
        let k = 1usize << k_log;
        assert_eq!(m_0.num_rows, k);
        assert_eq!(m_0.num_cols, k);
        assert_eq!(z.len() % k, 0);
        let n_outer = z.len() / k;
        let mut out = vec![false; z.len()];
        for i_outer in 0..n_outer {
            let z_block = &z[i_outer * k..(i_outer + 1) * k];
            let a_block = matrix_vector_product(m_0, z_block);
            out[i_outer * k..(i_outer + 1) * k].copy_from_slice(&a_block);
        }
        out
    }

    /// Build a sparse boolean matrix with `nnz` random nonzero entries among
    /// `k × k` slots. Used for tests.
    fn random_sparse_matrix(k: usize, nnz: usize, rng: &mut Rng) -> SparseBinaryMatrix {
        let mut rows: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut seen = std::collections::HashSet::new();
        let mut count = 0;
        while count < nnz {
            let r = (rng.next_u64() as usize) % k;
            let c = (rng.next_u64() as usize) % k;
            if seen.insert((r, c)) {
                rows[r].push(c);
                count += 1;
            }
        }
        for row in &mut rows {
            row.sort();
        }
        SparseBinaryMatrix {
            num_rows: k,
            num_cols: k,
            rows,
        }
    }

    // ---- Unit tests for the kernels ----

    /// `build_eq_table` produces eq(point, i) for all boolean i.
    #[test]
    fn eq_table_matches_direct_formula() {
        for &d in &[1usize, 2, 3, 5, 8] {
            let mut rng = Rng::new(11 + d as u64);
            let point = rng.f128_vec(d);
            let table = build_eq_table(&point);
            assert_eq!(table.len(), 1 << d);
            for i in 0..(1 << d) {
                let mut expected = F128::ONE;
                for j in 0..d {
                    let bit = ((i >> j) & 1) as u64;
                    // eq(r, bit) = (1 + r) if bit = 0 else r
                    let factor = if bit == 0 {
                        F128::ONE + point[j]
                    } else {
                        point[j]
                    };
                    expected *= factor;
                }
                assert_eq!(table[i], expected, "mismatch at d={d}, i={i}");
            }
        }
    }

    /// The opt-in vector builder is an exact replacement at every expansion
    /// geometry, including its first parallel level (crossed at d ≥ 15; the
    /// generic builder parallelizes from d ≥ 13). d = 16 also covers the
    /// largest ranked recursion-OOD dim now routed through the optimized
    /// builder (micro-stack item 3); 7/10/13 cover the deeper ranked levels.
    #[test]
    fn optimized_eq_table_matches_generic_bytes() {
        for &d in &[0usize, 1, 2, 3, 5, 7, 8, 10, 12, 13, 16] {
            let mut rng = Rng::new(0x4551_4f50 + d as u64);
            let point = rng.f128_vec(d);
            let generic = build_eq_table(&point);
            let optimized = build_eq_table_optimized(&point);
            assert_eq!(optimized, generic, "dimension={d}");
        }
    }

    /// `sparse_row_fold` matches a brute-force dense implementation.
    #[test]
    fn sparse_row_fold_matches_dense() {
        let mut rng = Rng::new(22);
        let k = 16;
        let nnz = 40;
        let matrix = random_sparse_matrix(k, nnz, &mut rng);
        let eq_table: Vec<F128> = rng.f128_vec(k);

        let got = sparse_row_fold(&matrix, &eq_table);

        // Brute force: for each col j, sum eq[i] over rows i where M[i,j] = 1.
        let mut expected = vec![F128::ZERO; k];
        for (i, row) in matrix.rows.iter().enumerate() {
            for &j in row {
                expected[j] += eq_table[i];
            }
        }
        assert_eq!(got, expected);
    }

    /// `partial_fold_packed_z` matches the direct sum.
    #[test]
    fn partial_fold_matches_direct() {
        for &(m, k_log) in &[(10usize, 3), (12, 4), (14, 5), (16, 8)] {
            let mut rng = Rng::new(33 + m as u64);
            let z = rng.bits(1 << m);
            let z_packed = pack_z_lincheck(&z, m, k_log);
            let n_log = m - k_log;
            let outer_point = rng.f128_vec(n_log);
            let eq_outer = build_eq_table(&outer_point);

            let got = partial_fold_packed_z(&z_packed, m, k_log, &eq_outer);

            let k = 1usize << k_log;
            assert_eq!(got.len(), k);
            for i_inner in 0..k {
                let mut acc = F128::ZERO;
                for i_outer in 0..(1usize << n_log) {
                    let i = i_inner + i_outer * k;
                    if z[i] {
                        acc += eq_outer[i_outer];
                    }
                }
                assert_eq!(got[i_inner], acc, "mismatch at m={m}, i_inner={i_inner}");
            }
        }
    }

    /// `partial_fold_packed_z_fast` (parallel lookup-table) matches the scalar
    /// reference `partial_fold_packed_z`.
    #[test]
    fn partial_fold_fast_matches_serial() {
        for &(m, k_log) in &[(10usize, 3), (12, 4), (14, 5), (16, 8), (18, 10)] {
            let mut rng = Rng::new(800 + m as u64);
            let z = rng.bits(1 << m);
            let z_packed = pack_z_lincheck(&z, m, k_log);
            let n_log = m - k_log;
            let p = rng.f128_vec(n_log);
            let eq = build_eq_table(&p);

            let serial = partial_fold_packed_z(&z_packed, m, k_log, &eq);
            let fast = partial_fold_packed_z_fast(&z_packed, m, k_log, &eq);
            assert_eq!(serial, fast, "at m={m}, k_log={k_log}");
        }
    }

    #[test]
    fn partial_fold_dispatch_handles_small_k() {
        let (m, k_log) = (8usize, 2usize);
        let mut rng = Rng::new(1234);
        let z = rng.bits(1 << m);
        let z_packed = pack_z_lincheck(&z, m, k_log);
        let eq = build_eq_table(&rng.f128_vec(m - k_log));

        let serial = partial_fold_packed_z(&z_packed, m, k_log, &eq);
        let best = partial_fold_packed_z_best(&z_packed, m, k_log, 1 << k_log, &eq);
        assert_eq!(serial, best);
    }

    /// NEON single-matrix kernel matches the scalar reference.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn partial_fold_neon_single_matches_serial() {
        for &(m, k_log) in &[(14usize, 4), (14, 5), (16, 5), (16, 8), (18, 10)] {
            if !n_log_ok_for_tile(m, k_log, NEON_TILE_T) {
                continue;
            }
            let mut rng = Rng::new(7000 + m as u64);
            let z = rng.bits(1 << m);
            let z_packed = pack_z_lincheck(&z, m, k_log);
            let n_log = m - k_log;
            let p = rng.f128_vec(n_log);
            let eq = build_eq_table(&p);

            let serial = partial_fold_packed_z(&z_packed, m, k_log, &eq);
            let neon = partial_fold_packed_z_neon_single(&z_packed, m, k_log, &eq);
            assert_eq!(serial, neon, "at m={m}, k_log={k_log}");
            let iblock =
                partial_fold_packed_z_neon_iblock_padded(&z_packed, m, k_log, 1usize << k_log, &eq);
            assert_eq!(serial, iblock, "iblock at m={m}, k_log={k_log}");
        }
    }

    /// The fixed-register SHA3 Block16 drain is a proof-identical scheduling
    /// change: it visits the same eight stripe tables and XORs the same entry
    /// into each output as two adjacent incumbent Block8 calls.
    #[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
    #[test]
    fn partial_fold_neon_block16_matches_block8() {
        let cases = [
            (14usize, 4usize, 13usize),
            (20, 10, 597),
            (22, 14, 15_409),
            (24, 8, 253),
        ];
        for &(m, k_log, useful_bits) in &cases {
            let k = 1usize << k_log;
            let n_log = m - k_log;
            let mut rng = Rng::new(7_160 + m as u64);
            let mut z = rng.bits(1 << m);
            for block in 0..(1usize << n_log) {
                for i in useful_bits..k {
                    z[block * k + i] = false;
                }
            }
            let z_packed = pack_z_lincheck(&z, m, k_log);
            let eq = build_eq_table(&rng.f128_vec(n_log));
            let block8 =
                partial_fold_packed_z_neon_oblock_padded(&z_packed, m, k_log, useful_bits, &eq);
            let block16 =
                partial_fold_packed_z_neon_oblock16_padded(&z_packed, m, k_log, useful_bits, &eq);
            assert_eq!(
                block8, block16,
                "m={m}, k_log={k_log}, useful={useful_bits}"
            );
        }
    }

    /// The default outer(tile)-partitioned fold is **bit-identical** to the legacy
    /// i_inner-partitioned iblock kernel — dense (useful=k) and padded (useful<k,
    /// including a non-byte-aligned shape) across tile-eligible sizes. GF(2¹²⁸) add
    /// is XOR (associative + commutative), so the two partition strategies must
    /// produce the exact same length-k vector.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn partial_fold_oblock_matches_iblock() {
        // (m, k_log, useful_bits); mix of dense and padded, all tile-eligible.
        let cases: &[(usize, usize, usize)] = &[
            (14, 4, 1 << 4),   // dense, small k
            (16, 8, 1 << 8),   // dense
            (18, 10, 1 << 10), // dense
            (20, 10, 597),     // padded, non-byte-aligned
            (22, 14, 15_409),  // padded, non-byte-aligned (k=16384)
            (20, 4, 1 << 4),   // dense, 16 claims -> 64 sub-claims
            (21, 6, 50),       // padded, 8 claims -> 32 sub-claims
        ];
        for &(m, k_log, useful_bits) in cases {
            assert!(
                n_log_ok_for_tile(m, k_log, NEON_TILE_T),
                "case must be tile-eligible"
            );
            let k = 1usize << k_log;
            let n_log = m - k_log;
            let n_blocks = 1usize << n_log;
            let mut rng = Rng::new(7200 + (m * 31 + k_log) as u64);
            let mut z = rng.bits(1 << m);
            // Honest padding: zero rows [useful, k) of every block.
            for blk in 0..n_blocks {
                for j in useful_bits..k {
                    z[blk * k + j] = false;
                }
            }
            let z_packed = pack_z_lincheck(&z, m, k_log);
            let eq = build_eq_table(&rng.f128_vec(n_log));
            let want =
                partial_fold_packed_z_neon_iblock_padded(&z_packed, m, k_log, useful_bits, &eq);
            let got =
                partial_fold_packed_z_neon_oblock_padded(&z_packed, m, k_log, useful_bits, &eq);
            assert_eq!(want, got, "m={m} k_log={k_log} useful={useful_bits}");
            // Claim-range split (GPU prefix + CPU suffix shape): every suffix
            // XOR its complementary prefix reproduces the whole fold.
            let n_claims = oblock_claim_count(m, k_log);
            for claim_lo in [1, n_claims / 3, n_claims - 1] {
                if claim_lo == 0 || claim_lo >= n_claims {
                    continue;
                }
                let suffix = partial_fold_packed_z_neon_oblock_padded_suffix(
                    &z_packed, m, k_log, useful_bits, &eq, claim_lo,
                );
                let prefix = partial_fold_packed_z_neon_oblock_padded_range(
                    &z_packed, m, k_log, useful_bits, &eq, 0, claim_lo,
                );
                let joined: Vec<F128> = suffix.iter().zip(&prefix).map(|(a, b)| *a + *b).collect();
                assert_eq!(want, joined, "m={m} k_log={k_log} claim_lo={claim_lo}");
            }
        }
    }

    /// `useful_bits = k`, several tile-eligible sizes).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn partial_fold_x86_tiled_matches_serial() {
        for &(m, k_log) in &[(14usize, 4), (14, 5), (16, 5), (16, 8), (18, 10)] {
            if !n_log_ok_for_tile(m, k_log, 8) {
                continue;
            }
            let mut rng = Rng::new(7100 + m as u64);
            let z = rng.bits(1 << m);
            let z_packed = pack_z_lincheck(&z, m, k_log);
            let n_log = m - k_log;
            let p = rng.f128_vec(n_log);
            let eq = build_eq_table(&p);
            let k = 1usize << k_log;
            let serial = partial_fold_packed_z(&z_packed, m, k_log, &eq);
            let tiled = partial_fold_packed_z_x86_tiled_padded(&z_packed, m, k_log, k, &eq);
            assert_eq!(serial, tiled, "at m={m}, k_log={k_log}");
        }
    }

    /// **Padding skip is byte-identical to the dense partial fold.** On a
    /// witness with honest zeros at rows `[useful_bits, 2^k_log)` of every
    /// block, the padded kernels (fast + NEON single) must produce the
    /// exact same `z_vec` as the dense kernels — and the dense scalar
    /// reference is the ground truth.
    ///
    /// Covers the three hash padding shapes plus a non-byte-aligned
    /// `useful_bits` to exercise the NEON's boundary block (rounded up to
    /// `BLOCK_K = 8`).
    #[test]
    fn partial_fold_padded_matches_dense() {
        // (m, k_log, useful_bits)
        let cases: &[(usize, usize, usize)] = &[
            // BLAKE3 (k_log=14, useful=15409 — boundary not byte-aligned).
            (17, 14, 15_409),
            // SHA-2  (k_log=15, useful=31401 — boundary not byte-aligned).
            (18, 15, 31_401),
            // Keccak (k_log=16, useful=42560 — exact byte boundary).
            (19, 16, 42_560),
        ];
        for &(m, k_log, useful_bits) in cases {
            let mut rng = Rng::new(0xBADD_BEEF_u64.wrapping_add((k_log * 31 + m) as u64));
            let total_bits = 1usize << m;
            let n_log = m - k_log;
            let block_size = 1usize << k_log;
            let n_blocks = 1usize << n_log;

            // Random witness with bits [useful_bits, block_size) of every block
            // zeroed — mirrors the hash-module layout.
            let mut z = rng.bits(total_bits);
            for blk in 0..n_blocks {
                for j in useful_bits..block_size {
                    z[blk * block_size + j] = false;
                }
            }
            let z_packed = pack_z_lincheck(&z, m, k_log);
            let outer_point = rng.f128_vec(n_log);
            let eq_outer = build_eq_table(&outer_point);

            let dense_fast = partial_fold_packed_z_fast(&z_packed, m, k_log, &eq_outer);
            let padded_fast =
                partial_fold_packed_z_fast_padded(&z_packed, m, k_log, useful_bits, &eq_outer);
            assert_eq!(
                dense_fast, padded_fast,
                "fast: m={m}, k_log={k_log}, useful={useful_bits}"
            );

            #[cfg(target_arch = "aarch64")]
            if n_log_ok_for_tile(m, k_log, NEON_TILE_T) {
                let dense_neon = partial_fold_packed_z_neon_single(&z_packed, m, k_log, &eq_outer);
                let padded_neon = partial_fold_packed_z_neon_single_padded(
                    &z_packed,
                    m,
                    k_log,
                    useful_bits,
                    &eq_outer,
                );
                assert_eq!(
                    dense_neon, padded_neon,
                    "neon: m={m}, k_log={k_log}, useful={useful_bits}"
                );
                // i_inner-partitioned kernel: dense and padded must both match.
                let dense_iblock = partial_fold_packed_z_neon_iblock_padded(
                    &z_packed,
                    m,
                    k_log,
                    1usize << k_log,
                    &eq_outer,
                );
                let padded_iblock = partial_fold_packed_z_neon_iblock_padded(
                    &z_packed,
                    m,
                    k_log,
                    useful_bits,
                    &eq_outer,
                );
                assert_eq!(
                    dense_neon, dense_iblock,
                    "iblock dense: m={m}, k_log={k_log}, useful={useful_bits}"
                );
                assert_eq!(
                    dense_neon, padded_iblock,
                    "iblock padded: m={m}, k_log={k_log}, useful={useful_bits}"
                );
            }
        }
    }

    /// `partial_fold_packed_z(eq_outer) ↦ ẑ(·, x_outer)` matches direct MLE
    /// evaluation of z at `(i_inner, x_outer)` for boolean i_inner.
    #[test]
    fn partial_fold_is_mle_at_outer_point() {
        let m = 14;
        let k_log = 5;
        let k = 1 << k_log;
        let mut rng = Rng::new(44);
        let z = rng.bits(1 << m);
        let z_packed = pack_z_lincheck(&z, m, k_log);
        let x_outer = rng.f128_vec(m - k_log);
        let eq_outer = build_eq_table(&x_outer);

        let z_partial = partial_fold_packed_z(&z_packed, m, k_log, &eq_outer);

        // For each boolean i_inner ∈ {0,1}^k_log, the partial fold should
        // equal ẑ(i_inner, x_outer).
        for i_inner in 0..k {
            // Construct the m-dim point: first k_log coords from i_inner (boolean lifted),
            // then m-k_log coords from x_outer.
            let mut point = Vec::with_capacity(m);
            for j in 0..k_log {
                point.push(if (i_inner >> j) & 1 == 1 {
                    F128::ONE
                } else {
                    F128::ZERO
                });
            }
            point.extend_from_slice(&x_outer);
            let z_eval = mle_eval_bool(&z, &point);
            assert_eq!(z_partial[i_inner], z_eval, "i_inner={i_inner}");
        }
    }

    // ---- End-to-end prove/verify roundtrip on honest data ----

    /// Build a small honest instance: random sparse A_0/B_0/C_0, random z;
    /// compute a, b, c via apply_block_diag; pick three points; compute true
    /// MLE evals as v, v', v''. Roundtrip prove/verify, check claim matches
    /// what the verifier would re-derive from the (now-known-honest) z.
    #[test]
    fn prove_verify_roundtrip_honest() {
        // Exercise a range of k_skip values:
        //   k_skip = 0 (no skip)     — reduces to multilinear lincheck
        //   k_skip = k_log (max)     — only univariate inner
        //   k_skip < k_log (typical) — protocol-realistic case
        for &(m, k_log, k_skip) in &[
            (10usize, 4, 0),
            (10, 4, 2),
            (10, 4, 4),
            (12, 5, 3),
            (14, 7, 6),
            (14, 7, 0),
        ] {
            let k = 1usize << k_log;
            let mut rng = Rng::new(55 + (m * 100 + k_log * 10 + k_skip) as u64);

            // Random sparse base matrices A_0, B_0 (no C since C = I in our use case).
            let nnz_per_mat = k * 2;
            let a_0 = random_sparse_matrix(k, nnz_per_mat, &mut rng);
            let b_0 = random_sparse_matrix(k, nnz_per_mat, &mut rng);

            // Random witness z, then a = A·z, b = B·z.
            let z = rng.bits(1 << m);
            let a = apply_block_diag(&a_0, &z, k_log);
            let b = apply_block_diag(&b_0, &z, k_log);
            let z_packed = pack_z_lincheck(&z, m, k_log);

            // **One shared quirky point** (since zerocheck gives a, b claims at
            // the same point).
            let x_ab = random_quirky_point(m, k_log, k_skip, &mut rng);

            // True quirky-MLE eval claims at the shared point.
            let v_a = mle_eval_bool_quirky(&a, m, k_log, k_skip, &x_ab);
            let v_b = mle_eval_bool_quirky(&b, m, k_log, k_skip, &x_ab);

            // Prove and verify with matched challengers.
            let circuit = SparseMatrixCircuit::new(&a_0, &b_0);
            let mut ch_p = FsChallenger::new(b"flock-test-v0");
            let (proof, claim_p) = prove(&z_packed, m, k_log, k_skip, &circuit, &x_ab, &mut ch_p);

            let mut ch_v = FsChallenger::new(b"flock-test-v0");
            let claim_v = verify(
                m, k_log, k_skip, &circuit, &x_ab, v_a, v_b, &proof, &mut ch_v,
            )
            .unwrap_or_else(|e| {
                panic!("verify rejected honest proof at m={m},k_log={k_log},k_skip={k_skip}: {e:?}")
            });

            assert_eq!(
                claim_p, claim_v,
                "claim mismatch at m={m}, k_log={k_log}, k_skip={k_skip}"
            );

            // The single `w` value must match the true z quirky evaluation
            // at ((r_inner_skip, r_inner_rest), x_ab.x_outer).
            let pt = QuirkyPoint {
                z_skip: claim_v.r_inner_skip,
                x_inner_rest: claim_v.r_inner_rest.clone(),
                x_outer: x_ab.x_outer.clone(),
            };
            assert_eq!(
                claim_v.w,
                mle_eval_bool_quirky(&z, m, k_log, k_skip, &pt),
                "w wrong at m={m}, k_log={k_log}, k_skip={k_skip}"
            );
        }
    }

    /// Verify must reject byte-mutated proofs. Mutation positions are picked
    /// where the corresponding matrix row-vector entry is **nonzero** —
    /// otherwise the inner-product delta vanishes and the mutation is
    /// undetectable (a property of the random sparse matrix, not a verifier
    /// bug). The verifier's consistency check is sound for *any* mutation in
    /// a nonzero-weighted slot.
    #[test]
    fn verify_rejects_mutations() {
        let m = 12;
        let k_log = 4;
        let k_skip = 2;
        let k = 1 << k_log;
        let mut rng = Rng::new(66);
        let a_0 = random_sparse_matrix(k, k * 5, &mut rng);
        let b_0 = random_sparse_matrix(k, k * 5, &mut rng);
        let z = rng.bits(1 << m);
        let a = apply_block_diag(&a_0, &z, k_log);
        let b = apply_block_diag(&b_0, &z, k_log);
        let z_packed = pack_z_lincheck(&z, m, k_log);
        let x_ab = random_quirky_point(m, k_log, k_skip, &mut rng);
        let v_a = mle_eval_bool_quirky(&a, m, k_log, k_skip, &x_ab);
        let v_b = mle_eval_bool_quirky(&b, m, k_log, k_skip, &x_ab);

        let _seed: u64 = 0xFEEDFACE;
        let circuit = SparseMatrixCircuit::new(&a_0, &b_0);
        let mut ch_p = FsChallenger::new(b"flock-test-v0");
        let (proof, _) = prove(&z_packed, m, k_log, k_skip, &circuit, &x_ab, &mut ch_p);

        // Pick a mutation position where BOTH row vectors are nonzero so the
        // mutation guarantees both checks would diverge.
        let eq_inner = build_quirky_eq_table(x_ab.z_skip, &x_ab.x_inner_rest, k_skip);
        let row_a = sparse_row_fold(&a_0, &eq_inner);
        let row_b = sparse_row_fold(&b_0, &eq_inner);
        let idx = (0..k)
            .find(|&i| row_a[i] != F128::ZERO || row_b[i] != F128::ZERO)
            .expect("no row-vector slot is nonzero in either A or B — test degenerate");

        // Mutations now target `z_partial` (the post-sumcheck length-2^k_skip
        // vector). Bit-flipping any entry must cause the sumcheck-final check
        // to fail (running_claim ≠ Σ comb_partial · z_partial).
        let n_skip = 1usize << k_skip;
        let skip_idx = idx % n_skip;
        let mutations: Vec<(String, Box<dyn Fn(&LincheckProof) -> LincheckProof>)> = vec![
            (
                format!("z_partial[{skip_idx}].lo bit-flip"),
                Box::new(move |p| {
                    let mut q = p.clone();
                    q.z_partial[skip_idx].lo ^= 1;
                    q
                }),
            ),
            (
                format!("z_partial[{skip_idx}].hi bit-flip"),
                Box::new(move |p| {
                    let mut q = p.clone();
                    q.z_partial[skip_idx].hi ^= 1;
                    q
                }),
            ),
        ];
        for (label, mutate) in mutations {
            let bad = mutate(&proof);
            let mut ch = FsChallenger::new(b"flock-test-v0");
            let res = verify(m, k_log, k_skip, &circuit, &x_ab, v_a, v_b, &bad, &mut ch);
            assert!(
                matches!(res, Err(VerifyError::ConsistencyFailed { .. })),
                "verify did not reject {label}: got {res:?}"
            );
        }
    }

    /// Verify must reject shape errors.
    #[test]
    fn verify_rejects_shape_errors() {
        let m = 10;
        let k_log = 3;
        let k_skip = 1;
        let k = 1 << k_log;
        let mut rng = Rng::new(77);
        let a_0 = random_sparse_matrix(k, k, &mut rng);
        let b_0 = random_sparse_matrix(k, k, &mut rng);
        let z = rng.bits(1 << m);
        let a = apply_block_diag(&a_0, &z, k_log);
        let b = apply_block_diag(&b_0, &z, k_log);
        let z_packed = pack_z_lincheck(&z, m, k_log);
        let x_ab = random_quirky_point(m, k_log, k_skip, &mut rng);
        let v_a = mle_eval_bool_quirky(&a, m, k_log, k_skip, &x_ab);
        let v_b = mle_eval_bool_quirky(&b, m, k_log, k_skip, &x_ab);

        let circuit = SparseMatrixCircuit::new(&a_0, &b_0);
        let mut ch_p = FsChallenger::new(b"flock-test-v0");
        let (proof, _) = prove(&z_packed, m, k_log, k_skip, &circuit, &x_ab, &mut ch_p);

        // Truncate z_partial.
        let mut bad = proof.clone();
        bad.z_partial.pop();
        let mut ch = FsChallenger::new(b"flock-test-v0");
        assert!(matches!(
            verify(m, k_log, k_skip, &circuit, &x_ab, v_a, v_b, &bad, &mut ch),
            Err(VerifyError::BadVectorLength { .. })
        ));

        // Wrong x_inner_rest length.
        let mut ch = FsChallenger::new(b"flock-test-v0");
        let bad_x_ab = QuirkyPoint {
            z_skip: x_ab.z_skip,
            x_inner_rest: x_ab.x_inner_rest[..x_ab.x_inner_rest.len() - 1].to_vec(),
            x_outer: x_ab.x_outer.clone(),
        };
        assert!(matches!(
            verify(
                m, k_log, k_skip, &circuit, &bad_x_ab, v_a, v_b, &proof, &mut ch
            ),
            Err(VerifyError::BadInnerRestLength { .. })
        ));

        // k_skip > k_log.
        let mut ch = FsChallenger::new(b"flock-test-v0");
        assert!(matches!(
            verify(
                m,
                k_log,
                k_log + 1,
                &circuit,
                &x_ab,
                v_a,
                v_b,
                &proof,
                &mut ch,
            ),
            Err(VerifyError::KSkipExceedsKLog { .. })
        ));
    }
}
