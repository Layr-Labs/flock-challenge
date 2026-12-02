// Copyright 2025 The Binius Developers
// Copyright 2025 Irreducible, Inc.
// Modifications copyright 2026 Succinct Labs, Benedikt Bunz, William Wang
// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// The verifier's polylog `eval_rs_eq` helper is ported from binius64's
// `crates/verifier/src/ring_switch.rs`
// (https://github.com/binius-zk/binius64). The rest of this module (the
// prover-side reduction adapted for the φ_8 LCH basis) is original to Flock.

//! Ring-switching reduction (DP24-style, adapted for the φ_8 LCH basis).
//!
//! Converts the zerocheck's claim `ẑ_skip(z_skip, x_outer) = v` into a BaseFold
//! sumcheck claim over the packed multilinear `f_packed` with a transparent
//! multilinear `rs_eq_ind`.
//!
//! ## Non-novelty basis: only affects the claim-check step
//!
//! Binius's DP24 ring-switching uses tensor-product (`eq_ind`) weights for the
//! verifier's claim check. That requires the prefix's LCH-Lagrange to factor
//! as `eq(x_skip, i_skip)`, which holds only for the *novelty basis* of the
//! subspace.
//!
//! Our zerocheck uses the φ_8 image of {1,2,4,…,32} as the 6-dim LCH basis.
//! That basis is **not** a novelty basis (verified at k=2: the ratio of
//! Lagrange values doesn't satisfy the tensor identity), so the 64 weights
//! `ν_φ8(i_skip)(z_skip)` are not tensor-factorizable.
//!
//! Resolution: replace the verifier's claim check with **direct** Lagrange
//! weights (computed via [`lagrange_weights_naive`]); every other component of
//! the reduction (`s_hat_v`, `s_hat_u`, BaseFold target `T`, `rs_eq_ind`) is
//! independent of the prefix and stays identical to Binius.
//!
//! ## Prover vs. verifier paths for `rs_eq_ind`
//!
//! - **Prover side** (used by [`prove`], [`prove_batched`]): materializes
//!   `rs_eq_ind` densely (or sparsely) via [`fold_b128_elems`] / [`RsEqInd`].
//!   The dense vector becomes the BaseFold target witness, so the prover does
//!   need the full `2^(m-7)` entries.
//! - **Verifier side** (used by [`verify_succinct`] + [`eval_rs_eq`]): never
//!   materializes `rs_eq_ind`. Instead, evaluates `MLE(rs_eq_ind)(c)` at the
//!   BaseFold final challenge point in `O((m-7) · 128²)` field ops via the
//!   DP24 tensor-algebra iterative algorithm ([DP24] §1.3, Figure 3). This is
//!   polylog in the witness size.
//!
//! [DP24]: <https://eprint.iacr.org/2024/504>
//!
//! ## Layout (for m-bit witness, F_{2^128} packing with LOG_PACKING = 7)
//!
//! Zerocheck output: `(z_skip ∈ F, x_outer ∈ F^{m−6})` with claim `v`.
//!
//! After translation:
//! - **prefix bits 0..6**: weighted by `ν_φ8(·)(z_skip)` (the 64 Lagrange weights).
//! - **prefix bit 6**: weighted by `eq(x_outer[0], ·)`.
//! - **suffix coords**: `x_outer[1..]`, length `m − 7`.
//!
//! The packed witness has `2^(m−7)` F_{2^128} elements indexed by the suffix.
//! `s_hat_v` has 128 entries indexed by the 7-bit prefix.

use crate::bits::{transpose_8_u64s_to_64_bytes, transpose_8x8_bits};
use crate::challenger::Challenger;
use crate::field::{F128, mul_by_x};
use crate::zerocheck::PaddingSpec;
use crate::zerocheck::multilinear::lagrange_weights_naive;
use crate::zerocheck::univariate_skip::build_eq;
use serde::{Deserialize, Serialize};

use super::pack::LOG_PACKING;

/// Per-block padding descriptor in F_{2^128} units. Computed once from a bit-
/// level [`PaddingSpec`] and reused across the fold kernels: any chunk whose
/// index modulo `chunks_per_block` is ≥ `useful_chunks_per_block` is fully
/// inside the zero-padded suffix of every block and can be skipped.
#[derive(Clone, Copy, Debug)]
struct ChunkPadding {
    /// `chunks_per_block - 1` for fast `idx % chunks_per_block` via AND;
    /// `usize::MAX` (= "no skip") when there is only one block (e.g. dense
    /// paddings).
    chunk_in_block_mask: usize,
    /// Index of the first fully-padding chunk within each block.
    useful_chunks_per_block: usize,
}

impl ChunkPadding {
    /// Build the per-chunk skip table for a given F128-chunk width
    /// (e.g. `chunk_width = 8` for the 8-wide MFR path). Returns a "no skip"
    /// descriptor if either (a) the spec covers the entire packed witness as
    /// one block, or (b) every chunk in a block is at least partially useful.
    fn new(padding: &PaddingSpec, chunk_width: usize) -> Self {
        // Block size in F128 elements = 2^(k_log - LOG_PACKING).
        if padding.k_log <= LOG_PACKING {
            // Block smaller than one F128 — no per-block structure to exploit.
            return Self::no_skip();
        }
        let block_size_f128 = 1usize << (padding.k_log - LOG_PACKING);
        if block_size_f128 < chunk_width {
            return Self::no_skip();
        }
        let chunks_per_block = block_size_f128 / chunk_width;
        let useful_f128 = padding.useful_bits_per_block.div_ceil(1 << LOG_PACKING);
        let useful_chunks_per_block = useful_f128.div_ceil(chunk_width).min(chunks_per_block);
        if useful_chunks_per_block == chunks_per_block {
            return Self::no_skip();
        }
        debug_assert!(chunks_per_block.is_power_of_two());
        Self {
            chunk_in_block_mask: chunks_per_block - 1,
            useful_chunks_per_block,
        }
    }

    fn no_skip() -> Self {
        Self {
            chunk_in_block_mask: usize::MAX,
            useful_chunks_per_block: usize::MAX,
        }
    }

    /// True iff the chunk at this global index is fully inside padding.
    #[inline(always)]
    fn skip(&self, chunk_idx: usize) -> bool {
        (chunk_idx & self.chunk_in_block_mask) >= self.useful_chunks_per_block
    }
}

/// Build the 128-entry weights vector for the verifier's ring-switching claim
/// check, given the zerocheck's `z_skip` (univariate-skip coord, absorbs 6
/// boolean coords via the φ_8 basis) and `x_outer_0` (the 7th prefix bit, a
/// fresh F_{2^128} multilinear coord).
///
/// ```text
/// weights[i] = ν_φ8(i & 63)(z_skip) · eq(x_outer_0, (i >> 6) & 1)
///            for i ∈ {0..128}
/// ```
///
/// `i & 63` selects the low 6 bits (LCH dimensions); `(i >> 6) & 1` is the 7th
/// bit (a standard multilinear coord).
pub fn build_claim_weights(z_skip: F128, x_outer_0: F128) -> Vec<F128> {
    const K_SKIP: usize = 6;
    let lambda = lagrange_weights_naive(K_SKIP, z_skip); // length 64
    debug_assert_eq!(lambda.len(), 1 << K_SKIP);

    let eq_lo = F128::ONE + x_outer_0; // eq(x_outer_0, 0)
    let eq_hi = x_outer_0; // eq(x_outer_0, 1)

    let n = 1 << LOG_PACKING; // 128
    let mut weights = Vec::with_capacity(n);
    // Layout: i ∈ {0..64} → bit-6 = 0 branch (eq_lo); i ∈ {64..128} → bit-6 = 1.
    for i in 0..n {
        let i_lo = i & 63;
        let bit_6 = (i >> 6) & 1;
        let eq_b6 = if bit_6 == 1 { eq_hi } else { eq_lo };
        weights.push(lambda[i_lo] * eq_b6);
    }
    weights
}

/// Batched version of [`fold_1b_rows_naive`]: compute `s_hat_v_k` for each
/// `suffix_tensors[k]` in a single bit-scan over `packed_witness`. Halves the
/// amortized bit-scanning cost vs calling `fold_1b_rows_naive` per suffix.
///
/// All suffix tensors must have the same length as `packed_witness`.
pub fn fold_1b_rows_multi(packed_witness: &[F128], suffix_tensors: &[&[F128]]) -> Vec<Vec<F128>> {
    let m = LOG_PACKING + (packed_witness.len().trailing_zeros() as usize);
    fold_1b_rows_multi_padded(packed_witness, suffix_tensors, &PaddingSpec::dense(m))
}

/// Padding-aware variant of [`fold_1b_rows_multi`]. Routes the k=2 MFR fast
/// paths through their `_padded` kernels; the scalar bit-scan fallback (k ≠ 2
/// or non-divisible len) is untouched — those `m` are tiny anyway.
pub fn fold_1b_rows_multi_padded(
    packed_witness: &[F128],
    suffix_tensors: &[&[F128]],
    padding: &PaddingSpec,
) -> Vec<Vec<F128>> {
    use rayon::prelude::*;
    let k = suffix_tensors.len();
    let n = 1 << LOG_PACKING;
    assert!(
        suffix_tensors
            .iter()
            .all(|t| t.len() == packed_witness.len())
    );

    let zero_acc = || vec![vec![F128::ZERO; n]; k];

    // The k=2 case (one pair of outers) is the hot path used by `open_batch`
    // for zerocheck + lincheck claims. Method-of-four-Russians fold (ported
    // from Binius): process several elements at a time with subset-sum table
    // lookups per output bit, eliminating the scalar bit-scan's data-dependent
    // control flow. The 16-wide variant groups 16 elements (four 4-element
    // tables, 16-bit masks) so each acc entry is touched once per 16 elements,
    // halving acc RMW traffic (the fold is LSU-bound) for ~1.25× over 8-wide.
    // We run two *independent* 1-way 16-wide folds rather than one fused 2-way
    // fold: the fused kernel's two accumulators + eight tables cause register
    // pressure that eats most of the 16-wide win, and the shared bit-transpose
    // it would save is nearly free. Falls back to the fused 8-wide → 4-wide →
    // scalar as divisibility drops (only at toy m).
    if k == 2 {
        if packed_witness.len().is_multiple_of(16) {
            // x86_64: one fused 2-way scan (shares gather + bit-transpose).
            // aarch64: two independent 1-way scans (measured better there —
            // the fused kernel's register pressure ate the win on M-series).
            #[cfg(target_arch = "x86_64")]
            {
                let (a0, a1) = fold_1b_rows_2way_mfr_16wide_padded(
                    packed_witness,
                    suffix_tensors[0],
                    suffix_tensors[1],
                    padding,
                );
                return vec![a0, a1];
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let a0 =
                    fold_1b_rows_1way_mfr_16wide_padded(packed_witness, suffix_tensors[0], padding);
                let a1 =
                    fold_1b_rows_1way_mfr_16wide_padded(packed_witness, suffix_tensors[1], padding);
                return vec![a0, a1];
            }
        }
        if packed_witness.len().is_multiple_of(8) {
            let (a0, a1) = fold_1b_rows_2way_mfr_8wide_padded(
                packed_witness,
                suffix_tensors[0],
                suffix_tensors[1],
                padding,
            );
            return vec![a0, a1];
        }
        if packed_witness.len().is_multiple_of(4) {
            let (a0, a1) = fold_1b_rows_2way_mfr_padded(
                packed_witness,
                suffix_tensors[0],
                suffix_tensors[1],
                padding,
            );
            return vec![a0, a1];
        }
    }

    packed_witness
        .par_iter()
        .enumerate()
        .fold(zero_acc, |mut acc, (i_rest, elem)| {
            // Single bit-scan, write into all k accumulators.
            let mut lo = elem.lo;
            while lo != 0 {
                let r = lo.trailing_zeros() as usize;
                for (j, t) in suffix_tensors.iter().enumerate() {
                    acc[j][r] += t[i_rest];
                }
                lo &= lo - 1;
            }
            let mut hi = elem.hi;
            while hi != 0 {
                let r = hi.trailing_zeros() as usize;
                for (j, t) in suffix_tensors.iter().enumerate() {
                    acc[j][64 | r] += t[i_rest];
                }
                hi &= hi - 1;
            }
            acc
        })
        .reduce(zero_acc, |mut a, b| {
            for (av, bv) in a.iter_mut().zip(b.iter()) {
                for (avi, bvi) in av.iter_mut().zip(bv.iter()) {
                    *avi += *bvi;
                }
            }
            a
        })
}

/// Parallel `build_eq` for ring-switching's suffix tensors. Same output as
/// [`crate::zerocheck::univariate_skip::build_eq`] (byte-identical), but
/// parallelizes the inner doubling loop across rayon threads.
///
/// Each level `i` doubles a table of size `2^i` → `2^(i+1)`: for each
/// `x ∈ 0..2^i`, write `t[x | (1<<i)] = t[x] * r_i` and
/// `t[x] = t[x] * (1-r_i)`. The iterations within one level are
/// independent and trivially parallelize. Earlier levels are tiny so
/// rayon's per-task overhead dominates; we keep them sequential and only
/// switch to parallel above a threshold.
fn build_eq_parallel(r: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;
    let n = r.len();
    // Uninit alloc — at iter `i`, the loop reads from t[..2^i] (always written
    // by an earlier iter or the t[0] = ONE seed) and writes to t[2^i..2^(i+1)]
    // (purely written, never read first). So every slot is written before any
    // read; uninit is safe.
    let mut t = crate::alloc_uninit_f128_vec(1usize << n);
    t[0] = F128::ONE;
    // The doubling levels run through the two-lane PMULL level kernel
    // (`expand_eq_table_level`): below the crossover each level is one serial
    // kernel call instead of a per-entry closure, above it 256-entry `lo`/`hi`
    // chunk pairs over Rayon instead of per-element parallel zips. The
    // kernel's `hi[x] = lo[x]·r_i`, `lo[x] = lo[x] + hi[x]` is the same pair
    // of field operations as the closure it replaces, so the table is
    // bit-identical. `FLOCK_NO_EQ_KERNEL_RS=1` restores the closure doubling.
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let kernel = !*OFF.get_or_init(|| std::env::var_os("FLOCK_NO_EQ_KERNEL_RS").is_some());
    // Threshold below which rayon dispatch overhead beats the parallel work.
    const PAR_THRESHOLD: usize = 1 << 12;
    const PAR_CHUNK: usize = 1 << 8;
    for i in 0..n {
        let r_i = r[i];
        let half = 1usize << i;
        let (lo, hi_rest) = t.split_at_mut(half);
        let hi = &mut hi_rest[..half];
        if half < PAR_THRESHOLD {
            if kernel {
                crate::field::f128_slice::expand_eq_table_level(lo, hi, r_i);
            } else {
                for (lo_x, hi_x) in lo.iter_mut().zip(hi.iter_mut()) {
                    let old = *lo_x;
                    let old_r = old * r_i;
                    *hi_x = old_r;
                    *lo_x = old + old_r;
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
                    let old = *lo_x;
                    let old_r = old * r_i;
                    *hi_x = old_r;
                    *lo_x = old + old_r;
                });
        }
    }
    t
}

/// Tensor-factored `build_eq`: split the point `r` (length `n`) into a low
/// part `r[..n_lo]` and a high part `r[n_lo..]`, returning the two smaller
/// eq-tables `(eq_lo, eq_hi)` of lengths `2^n_lo` and `2^(n - n_lo)`.
///
/// The full tensor factors **exactly** (GF(2^128) is a field — multiply is
/// associative and has no rounding):
///
/// ```text
/// build_eq_parallel(r)[i] == eq_lo[i & (2^n_lo - 1)] * eq_hi[i >> n_lo]
/// ```
///
/// because round `j` of `build_eq` splits on bit `j` of the index and bit `j`
/// selects `r[j]`. So the low `n_lo` index bits depend only on `r[..n_lo]` and
/// the high bits only on `r[n_lo..]`.
///
/// Materializing the two factors costs `2^n_lo + 2^(n - n_lo)` entries instead
/// of `2^n`. Consumers either reconstruct each full entry on demand as one GF
/// multiply ([`fold_b128_elems_split`]) or never form it at all when the
/// consumer is linear in the tensor ([`fold_1b_rows_split`]).
pub fn build_eq_split(r: &[F128], n_lo: usize) -> (Vec<F128>, Vec<F128>) {
    assert!(n_lo <= r.len());
    let eq_lo = build_eq_parallel(&r[..n_lo]);
    let eq_hi = build_eq_parallel(&r[n_lo..]);
    (eq_lo, eq_hi)
}

/// Pick the low-split width `n_lo` for a suffix tensor of length `2^n`.
/// Balanced near `n/2` so both factors are ~`2^(n/2)` (L1/L2-resident), and
/// clamped to `[4, n]` so the low block `2^n_lo` is a whole number of 16-wide
/// MFR chunks (`n_lo ≥ 4` ⇒ block ≥ 16). The high part drives block-level
/// parallelism (`2^(n - n_lo)` blocks). Only meaningful for `n ≥ 4` (the
/// split path requires `len` divisible by 16).
pub fn split_n_lo(n: usize) -> usize {
    (n / 2).clamp(4, n)
}

/// Low-split width for the factors carried in [`RsEqInd::DeferredDense`].
/// Unlike [`split_n_lo`]'s balanced split (both factors cache-tiny, tuned for
/// `fold_1b_rows_split`'s many passes), the deferred fold in pcs's combine
/// wants **large** blocks: it composes a per-block 16×256 byte table (see
/// [`compose_fold_byte_table_into`]) whose ~12k-op build must amortize over
/// the block, and `eq_lo` is a single streaming read shared by every block.
/// Capped at 15 (`eq_lo` = 512 KiB, L2-resident; table-build overhead ≈ 0.4
/// ops/slot; ≥ 2^(n-15) ≥ 2^8 blocks of parallel grain at ranked sizes) and
/// floored at the balanced width so small inputs keep their existing split.
pub(crate) fn deferred_split_n_lo(n: usize) -> usize {
    let balanced = split_n_lo(n);
    let coarse = n.saturating_sub(8).min(15);
    coarse.max(balanced)
}

/// Build the 16-entry subset-sum lookup table over 4 F128 elements.
///
/// `sums[mask]` = `Σ_{k=0..4 : bit_k(mask) = 1} elems[k]` for `mask ∈ 0..16`.
/// Cost: 15 F128 additions (8 + 4 + 2 + 1) via the standard doubling pattern.
#[inline(always)]
fn subset_sums_4(elems: [F128; 4]) -> [F128; 16] {
    let mut sums = [F128::ZERO; 16];
    // After processing elem[i], sums[0..2^(i+1)] are populated with the
    // subset sums over elems[0..=i].
    for (i, &e) in elems.iter().enumerate() {
        let span_log = i + 1;
        let half = 1 << i;
        // sums[half..2*half] = sums[0..half] + e
        for k in 0..half {
            sums[half + k] = sums[k] + e;
        }
        let _ = span_log;
    }
    sums
}

/// Like `fold_1b_rows_multi` for `k=2`, but using the **method-of-four-Russians**
/// algorithm ported from Binius. Processes the packed witness in groups of 4
/// elements; per group, builds two 16-entry subset-sum lookup tables (one
/// per claim) and then for each output bit position `r ∈ 0..128` does **one
/// table lookup + one RMW** into the accumulator, regardless of bit density.
///
/// This replaces the scalar bit-scan, which is data-dependent (per set bit:
/// `trailing_zeros + RMW + branch`) with a constant-cost-per-`r` inner loop.
/// At ~50% set-bit density, this is ~2× fewer RMWs per element (128 per
/// group of 4 elements = 32 per element, vs ~64 set bits × 1 RMW per element
/// in the scalar path), and the OoO engine can pipeline the constant-cost
/// loop more aggressively than the bit-scan.
pub fn fold_1b_rows_2way_mfr(
    packed_witness: &[F128],
    t0: &[F128],
    t1: &[F128],
) -> (Vec<F128>, Vec<F128>) {
    let m = LOG_PACKING + (packed_witness.len().trailing_zeros() as usize);
    fold_1b_rows_2way_mfr_padded(packed_witness, t0, t1, &PaddingSpec::dense(m))
}

/// Padding-aware variant of [`fold_1b_rows_2way_mfr`]. Skips chunks of 4
/// F128s that fall entirely in the zero padding of every block.
pub fn fold_1b_rows_2way_mfr_padded(
    packed_witness: &[F128],
    t0: &[F128],
    t1: &[F128],
    padding: &PaddingSpec,
) -> (Vec<F128>, Vec<F128>) {
    use rayon::prelude::*;
    let n = 1 << LOG_PACKING; // 128
    assert_eq!(t0.len(), packed_witness.len());
    assert_eq!(t1.len(), packed_witness.len());
    assert!(
        packed_witness.len().is_multiple_of(4),
        "fold_1b_rows_2way_mfr requires len divisible by 4 (got {})",
        packed_witness.len()
    );
    let skip = ChunkPadding::new(padding, 4);

    let pair = packed_witness
        .par_chunks(4)
        .zip(t0.par_chunks(4))
        .zip(t1.par_chunks(4))
        .enumerate()
        .fold(
            || (vec![F128::ZERO; n], vec![F128::ZERO; n]),
            |(mut a0, mut a1), (chunk_idx, ((m_chunk, t0_chunk), t1_chunk))| {
                if skip.skip(chunk_idx) {
                    return (a0, a1);
                }
                let v0: [F128; 4] = [t0_chunk[0], t0_chunk[1], t0_chunk[2], t0_chunk[3]];
                let v1: [F128; 4] = [t1_chunk[0], t1_chunk[1], t1_chunk[2], t1_chunk[3]];

                // Build the two 16-entry subset-sum lookup tables.
                let lookup0 = subset_sums_4(v0);
                let lookup1 = subset_sums_4(v1);

                // Cache all 16 bytes of each m element for fast indexed access.
                let m_bytes: [[u8; 16]; 4] = [
                    {
                        let mut b = [0u8; 16];
                        b[..8].copy_from_slice(&m_chunk[0].lo.to_le_bytes());
                        b[8..].copy_from_slice(&m_chunk[0].hi.to_le_bytes());
                        b
                    },
                    {
                        let mut b = [0u8; 16];
                        b[..8].copy_from_slice(&m_chunk[1].lo.to_le_bytes());
                        b[8..].copy_from_slice(&m_chunk[1].hi.to_le_bytes());
                        b
                    },
                    {
                        let mut b = [0u8; 16];
                        b[..8].copy_from_slice(&m_chunk[2].lo.to_le_bytes());
                        b[8..].copy_from_slice(&m_chunk[2].hi.to_le_bytes());
                        b
                    },
                    {
                        let mut b = [0u8; 16];
                        b[..8].copy_from_slice(&m_chunk[3].lo.to_le_bytes());
                        b[8..].copy_from_slice(&m_chunk[3].hi.to_le_bytes());
                        b
                    },
                ];

                // For each byte position (16 total = bits [r_byte*8, r_byte*8+8)):
                //   - Gather the same byte from each of the 4 m elements.
                //   - Pack into a u64 with the 4 bytes occupying byte slots 0..4
                //     (slots 4..8 are zero).
                //   - Apply 8×8 bit transpose. After transpose, byte p of the
                //     u64 has its low-bit positions filled with
                //     (bit-p of m[0]'s r_byte, bit-p of m[1]'s, bit-p of m[2]'s,
                //      bit-p of m[3]'s) — that's exactly the 4-bit mask for
                //     output position r = r_byte*8 + p.
                //   - Look up the mask in the subset-sum tables and XOR into
                //     a0[r], a1[r].
                for r_byte in 0..16 {
                    let combined: u64 = (m_bytes[0][r_byte] as u64)
                        | ((m_bytes[1][r_byte] as u64) << 8)
                        | ((m_bytes[2][r_byte] as u64) << 16)
                        | ((m_bytes[3][r_byte] as u64) << 24);
                    let transposed = transpose_8x8_bits(combined);
                    let tb = transposed.to_le_bytes();
                    let base = r_byte * 8;
                    // 8 unrolled lookups + RMWs. Each transposed byte's low
                    // 4 bits hold the mask; high 4 bits are always zero (the
                    // upper 4 byte-slots of `combined` were zero).
                    a0[base] += lookup0[(tb[0] & 0x0F) as usize];
                    a1[base] += lookup1[(tb[0] & 0x0F) as usize];
                    a0[base + 1] += lookup0[(tb[1] & 0x0F) as usize];
                    a1[base + 1] += lookup1[(tb[1] & 0x0F) as usize];
                    a0[base + 2] += lookup0[(tb[2] & 0x0F) as usize];
                    a1[base + 2] += lookup1[(tb[2] & 0x0F) as usize];
                    a0[base + 3] += lookup0[(tb[3] & 0x0F) as usize];
                    a1[base + 3] += lookup1[(tb[3] & 0x0F) as usize];
                    a0[base + 4] += lookup0[(tb[4] & 0x0F) as usize];
                    a1[base + 4] += lookup1[(tb[4] & 0x0F) as usize];
                    a0[base + 5] += lookup0[(tb[5] & 0x0F) as usize];
                    a1[base + 5] += lookup1[(tb[5] & 0x0F) as usize];
                    a0[base + 6] += lookup0[(tb[6] & 0x0F) as usize];
                    a1[base + 6] += lookup1[(tb[6] & 0x0F) as usize];
                    a0[base + 7] += lookup0[(tb[7] & 0x0F) as usize];
                    a1[base + 7] += lookup1[(tb[7] & 0x0F) as usize];
                }

                (a0, a1)
            },
        )
        .reduce(
            || (vec![F128::ZERO; n], vec![F128::ZERO; n]),
            |(mut a0, mut a1), (b0, b1)| {
                for r in 0..n {
                    a0[r] += b0[r];
                    a1[r] += b1[r];
                }
                (a0, a1)
            },
        );

    (pair.0, pair.1)
}

/// **Experimental** 8-wide / two-k=4-table version of [`fold_1b_rows_2way_mfr`].
/// Packs 8 witness elements per transpose group (the 4-wide version wastes the
/// upper 4 transpose rows). The single transpose is shared across both claims;
/// each claim uses two small 16-entry tables (low nibble = elems 0-3, high =
/// elems 4-7) XORed in-register before one acc RMW. Net vs the current 2-way:
/// transposes halved, acc-RMWs halved per claim, same small tables.
pub fn fold_1b_rows_2way_mfr_8wide(
    packed_witness: &[F128],
    t0: &[F128],
    t1: &[F128],
) -> (Vec<F128>, Vec<F128>) {
    let m = LOG_PACKING + (packed_witness.len().trailing_zeros() as usize);
    fold_1b_rows_2way_mfr_8wide_padded(packed_witness, t0, t1, &PaddingSpec::dense(m))
}

/// Padding-aware variant of [`fold_1b_rows_2way_mfr_8wide`]. Skips chunks of
/// 8 F128s that fall entirely in the zero padding of every block — those
/// chunks contribute nothing (witness bytes = 0 → subset-sum mask = 0 →
/// `lookup[0] = 0`).
pub fn fold_1b_rows_2way_mfr_8wide_padded(
    packed_witness: &[F128],
    t0: &[F128],
    t1: &[F128],
    padding: &PaddingSpec,
) -> (Vec<F128>, Vec<F128>) {
    use rayon::prelude::*;
    let n = 1 << LOG_PACKING;
    assert_eq!(t0.len(), packed_witness.len());
    assert_eq!(t1.len(), packed_witness.len());
    assert!(packed_witness.len().is_multiple_of(8));
    let skip = ChunkPadding::new(padding, 8);

    packed_witness
        .par_chunks(8)
        .zip(t0.par_chunks(8))
        .zip(t1.par_chunks(8))
        .enumerate()
        .fold(
            || (vec![F128::ZERO; n], vec![F128::ZERO; n]),
            |(mut a0, mut a1), (chunk_idx, ((m_chunk, t0_chunk), t1_chunk))| {
                if skip.skip(chunk_idx) {
                    return (a0, a1);
                }
                let t0_lo = subset_sums_4([t0_chunk[0], t0_chunk[1], t0_chunk[2], t0_chunk[3]]);
                let t0_hi = subset_sums_4([t0_chunk[4], t0_chunk[5], t0_chunk[6], t0_chunk[7]]);
                let t1_lo = subset_sums_4([t1_chunk[0], t1_chunk[1], t1_chunk[2], t1_chunk[3]]);
                let t1_hi = subset_sums_4([t1_chunk[4], t1_chunk[5], t1_chunk[6], t1_chunk[7]]);

                let mut m_bytes = [[0u8; 16]; 8];
                for (e, slot) in m_bytes.iter_mut().enumerate() {
                    slot[..8].copy_from_slice(&m_chunk[e].lo.to_le_bytes());
                    slot[8..].copy_from_slice(&m_chunk[e].hi.to_le_bytes());
                }

                for r_byte in 0..16 {
                    let combined: u64 = (m_bytes[0][r_byte] as u64)
                        | ((m_bytes[1][r_byte] as u64) << 8)
                        | ((m_bytes[2][r_byte] as u64) << 16)
                        | ((m_bytes[3][r_byte] as u64) << 24)
                        | ((m_bytes[4][r_byte] as u64) << 32)
                        | ((m_bytes[5][r_byte] as u64) << 40)
                        | ((m_bytes[6][r_byte] as u64) << 48)
                        | ((m_bytes[7][r_byte] as u64) << 56);
                    let tb = transpose_8x8_bits(combined).to_le_bytes();
                    let base = r_byte * 8;
                    for p in 0..8 {
                        let mask = tb[p];
                        let lo = (mask & 0x0F) as usize;
                        let hi = (mask >> 4) as usize;
                        a0[base + p] += t0_lo[lo] + t0_hi[hi];
                        a1[base + p] += t1_lo[lo] + t1_hi[hi];
                    }
                }
                (a0, a1)
            },
        )
        .reduce(
            || (vec![F128::ZERO; n], vec![F128::ZERO; n]),
            |(mut a0, mut a1), (b0, b1)| {
                for r in 0..n {
                    a0[r] += b0[r];
                    a1[r] += b1[r];
                }
                (a0, a1)
            },
        )
}

/// Single-tensor (k=1) version of the method-of-four-Russians fold, mirroring
/// [`fold_1b_rows_2way_mfr`]. Same algorithm but maintains one subset-sum
/// table and one accumulator. Used by [`fold_1b_rows_naive`] for inputs
/// divisible by 4 (the standard case at any reasonable `m`).
pub fn fold_1b_rows_1way_mfr(packed_witness: &[F128], t: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;
    let n = 1 << LOG_PACKING; // 128
    assert_eq!(t.len(), packed_witness.len());
    assert!(
        packed_witness.len().is_multiple_of(4),
        "fold_1b_rows_1way_mfr requires len divisible by 4 (got {})",
        packed_witness.len()
    );

    packed_witness
        .par_chunks(4)
        .zip(t.par_chunks(4))
        .fold(
            || vec![F128::ZERO; n],
            |mut acc, (m_chunk, t_chunk)| {
                let v: [F128; 4] = [t_chunk[0], t_chunk[1], t_chunk[2], t_chunk[3]];
                let lookup = subset_sums_4(v);

                let m_bytes: [[u8; 16]; 4] = [
                    {
                        let mut b = [0u8; 16];
                        b[..8].copy_from_slice(&m_chunk[0].lo.to_le_bytes());
                        b[8..].copy_from_slice(&m_chunk[0].hi.to_le_bytes());
                        b
                    },
                    {
                        let mut b = [0u8; 16];
                        b[..8].copy_from_slice(&m_chunk[1].lo.to_le_bytes());
                        b[8..].copy_from_slice(&m_chunk[1].hi.to_le_bytes());
                        b
                    },
                    {
                        let mut b = [0u8; 16];
                        b[..8].copy_from_slice(&m_chunk[2].lo.to_le_bytes());
                        b[8..].copy_from_slice(&m_chunk[2].hi.to_le_bytes());
                        b
                    },
                    {
                        let mut b = [0u8; 16];
                        b[..8].copy_from_slice(&m_chunk[3].lo.to_le_bytes());
                        b[8..].copy_from_slice(&m_chunk[3].hi.to_le_bytes());
                        b
                    },
                ];

                for r_byte in 0..16 {
                    let combined: u64 = (m_bytes[0][r_byte] as u64)
                        | ((m_bytes[1][r_byte] as u64) << 8)
                        | ((m_bytes[2][r_byte] as u64) << 16)
                        | ((m_bytes[3][r_byte] as u64) << 24);
                    let transposed = transpose_8x8_bits(combined);
                    let tb = transposed.to_le_bytes();
                    let base = r_byte * 8;
                    acc[base] += lookup[(tb[0] & 0x0F) as usize];
                    acc[base + 1] += lookup[(tb[1] & 0x0F) as usize];
                    acc[base + 2] += lookup[(tb[2] & 0x0F) as usize];
                    acc[base + 3] += lookup[(tb[3] & 0x0F) as usize];
                    acc[base + 4] += lookup[(tb[4] & 0x0F) as usize];
                    acc[base + 5] += lookup[(tb[5] & 0x0F) as usize];
                    acc[base + 6] += lookup[(tb[6] & 0x0F) as usize];
                    acc[base + 7] += lookup[(tb[7] & 0x0F) as usize];
                }

                acc
            },
        )
        .reduce(
            || vec![F128::ZERO; n],
            |mut a, b| {
                for r in 0..n {
                    a[r] += b[r];
                }
                a
            },
        )
}

/// **Experimental** 8-wide / two-k=4-table variant. Packs 8 elements per
/// transpose (vs the 4-wide version's wasted upper rows), but keeps two small
/// 16-entry tables (low nibble = elems 0-3, high nibble = elems 4-7). The two
/// lookups are XORed in-register before a single `acc` RMW — so vs the current
/// kernel this halves the transpose count AND halves the acc-RMW count, while
/// keeping the well-reused small tables.
pub fn fold_1b_rows_1way_mfr_8wide_k4(packed_witness: &[F128], t: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;
    let n = 1 << LOG_PACKING;
    assert_eq!(t.len(), packed_witness.len());
    assert!(packed_witness.len().is_multiple_of(8));

    packed_witness
        .par_chunks(8)
        .zip(t.par_chunks(8))
        .fold(
            || vec![F128::ZERO; n],
            |mut acc, (m_chunk, t_chunk)| {
                let lo_tbl = subset_sums_4([t_chunk[0], t_chunk[1], t_chunk[2], t_chunk[3]]);
                let hi_tbl = subset_sums_4([t_chunk[4], t_chunk[5], t_chunk[6], t_chunk[7]]);

                let mut m_bytes = [[0u8; 16]; 8];
                for (e, slot) in m_bytes.iter_mut().enumerate() {
                    slot[..8].copy_from_slice(&m_chunk[e].lo.to_le_bytes());
                    slot[8..].copy_from_slice(&m_chunk[e].hi.to_le_bytes());
                }

                for r_byte in 0..16 {
                    let combined: u64 = (m_bytes[0][r_byte] as u64)
                        | ((m_bytes[1][r_byte] as u64) << 8)
                        | ((m_bytes[2][r_byte] as u64) << 16)
                        | ((m_bytes[3][r_byte] as u64) << 24)
                        | ((m_bytes[4][r_byte] as u64) << 32)
                        | ((m_bytes[5][r_byte] as u64) << 40)
                        | ((m_bytes[6][r_byte] as u64) << 48)
                        | ((m_bytes[7][r_byte] as u64) << 56);
                    let tb = transpose_8x8_bits(combined).to_le_bytes();
                    let base = r_byte * 8;
                    for p in 0..8 {
                        let mask = tb[p];
                        acc[base + p] +=
                            lo_tbl[(mask & 0x0F) as usize] + hi_tbl[(mask >> 4) as usize];
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![F128::ZERO; n],
            |mut a, b| {
                for r in 0..n {
                    a[r] += b[r];
                }
                a
            },
        )
}

/// Single-tensor 16-wide method-of-four-Russians fold. Processes 16 witness
/// elements per group (four 4-element subset-sum tables, 16-bit per-position
/// masks) so each length-128 accumulator entry is touched once per 16 elements
/// instead of once per 8, halving acc load+store traffic. Gathers (32·N), eor3
/// count, and table-build adds match the 8-wide kernel; the only delta is fewer
/// acc RMWs. Measured ~1.25× over the 8-wide kernel (the fold is LSU-bound).
///
/// `open_batch`'s k=2 path runs this **twice** (once per suffix tensor) rather
/// than one fused 2-way fold: keeping a single length-128 accumulator + four
/// tables in flight avoids the register pressure of the 2-way's two
/// accumulators + eight tables, which ate most of the 16-wide win there. The
/// shared bit-transpose recomputed per call is nearly free (the fold is not
/// memory-bandwidth bound).
pub fn fold_1b_rows_1way_mfr_16wide_padded(
    packed_witness: &[F128],
    t: &[F128],
    padding: &PaddingSpec,
) -> Vec<F128> {
    use rayon::prelude::*;
    let n = 1 << LOG_PACKING;
    assert_eq!(t.len(), packed_witness.len());
    assert!(packed_witness.len().is_multiple_of(16));
    let skip = ChunkPadding::new(padding, 16);

    packed_witness
        .par_chunks(16)
        .zip(t.par_chunks(16))
        .enumerate()
        .fold(
            || vec![F128::ZERO; n],
            |mut acc, (chunk_idx, (m_chunk, t_chunk))| {
                if skip.skip(chunk_idx) {
                    return acc;
                }
                let tbl0 = subset_sums_4([t_chunk[0], t_chunk[1], t_chunk[2], t_chunk[3]]);
                let tbl1 = subset_sums_4([t_chunk[4], t_chunk[5], t_chunk[6], t_chunk[7]]);
                let tbl2 = subset_sums_4([t_chunk[8], t_chunk[9], t_chunk[10], t_chunk[11]]);
                let tbl3 = subset_sums_4([t_chunk[12], t_chunk[13], t_chunk[14], t_chunk[15]]);

                let mut m_bytes = [[0u8; 16]; 16];
                for (e, slot) in m_bytes.iter_mut().enumerate() {
                    slot[..8].copy_from_slice(&m_chunk[e].lo.to_le_bytes());
                    slot[8..].copy_from_slice(&m_chunk[e].hi.to_le_bytes());
                }

                for r_byte in 0..16 {
                    let lo8: u64 = (m_bytes[0][r_byte] as u64)
                        | ((m_bytes[1][r_byte] as u64) << 8)
                        | ((m_bytes[2][r_byte] as u64) << 16)
                        | ((m_bytes[3][r_byte] as u64) << 24)
                        | ((m_bytes[4][r_byte] as u64) << 32)
                        | ((m_bytes[5][r_byte] as u64) << 40)
                        | ((m_bytes[6][r_byte] as u64) << 48)
                        | ((m_bytes[7][r_byte] as u64) << 56);
                    let hi8: u64 = (m_bytes[8][r_byte] as u64)
                        | ((m_bytes[9][r_byte] as u64) << 8)
                        | ((m_bytes[10][r_byte] as u64) << 16)
                        | ((m_bytes[11][r_byte] as u64) << 24)
                        | ((m_bytes[12][r_byte] as u64) << 32)
                        | ((m_bytes[13][r_byte] as u64) << 40)
                        | ((m_bytes[14][r_byte] as u64) << 48)
                        | ((m_bytes[15][r_byte] as u64) << 56);
                    let tlo = transpose_8x8_bits(lo8).to_le_bytes();
                    let thi = transpose_8x8_bits(hi8).to_le_bytes();
                    let base = r_byte * 8;
                    for p in 0..8 {
                        let m_lo = tlo[p];
                        let m_hi = thi[p];
                        acc[base + p] += tbl0[(m_lo & 0x0F) as usize]
                            + tbl1[(m_lo >> 4) as usize]
                            + tbl2[(m_hi & 0x0F) as usize]
                            + tbl3[(m_hi >> 4) as usize];
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![F128::ZERO; n],
            |mut a, b| {
                for r in 0..n {
                    a[r] += b[r];
                }
                a
            },
        )
}

/// Dense (no-skip) wrapper over [`fold_1b_rows_1way_mfr_16wide_padded`]. Used by
/// [`fold_1b_rows_naive`] for inputs divisible by 16.
pub fn fold_1b_rows_1way_mfr_16wide_k4(packed_witness: &[F128], t: &[F128]) -> Vec<F128> {
    let m = LOG_PACKING + (packed_witness.len().trailing_zeros() as usize);
    fold_1b_rows_1way_mfr_16wide_padded(packed_witness, t, &PaddingSpec::dense(m))
}

pub fn fold_1b_rows_2way_mfr_16wide_padded(
    packed_witness: &[F128],
    t0: &[F128],
    t1: &[F128],
    padding: &PaddingSpec,
) -> (Vec<F128>, Vec<F128>) {
    use rayon::prelude::*;
    let n = 1 << LOG_PACKING;
    assert_eq!(t0.len(), packed_witness.len());
    assert_eq!(t1.len(), packed_witness.len());
    assert!(packed_witness.len().is_multiple_of(16));
    let skip = ChunkPadding::new(padding, 16);

    packed_witness
        .par_chunks(16)
        .zip(t0.par_chunks(16))
        .zip(t1.par_chunks(16))
        .enumerate()
        .fold(
            || (vec![F128::ZERO; n], vec![F128::ZERO; n]),
            |(mut a0, mut a1), (chunk_idx, ((m_chunk, t0_chunk), t1_chunk))| {
                if skip.skip(chunk_idx) {
                    return (a0, a1);
                }
                let t0_0 = subset_sums_4([t0_chunk[0], t0_chunk[1], t0_chunk[2], t0_chunk[3]]);
                let t0_1 = subset_sums_4([t0_chunk[4], t0_chunk[5], t0_chunk[6], t0_chunk[7]]);
                let t0_2 = subset_sums_4([t0_chunk[8], t0_chunk[9], t0_chunk[10], t0_chunk[11]]);
                let t0_3 = subset_sums_4([t0_chunk[12], t0_chunk[13], t0_chunk[14], t0_chunk[15]]);
                let t1_0 = subset_sums_4([t1_chunk[0], t1_chunk[1], t1_chunk[2], t1_chunk[3]]);
                let t1_1 = subset_sums_4([t1_chunk[4], t1_chunk[5], t1_chunk[6], t1_chunk[7]]);
                let t1_2 = subset_sums_4([t1_chunk[8], t1_chunk[9], t1_chunk[10], t1_chunk[11]]);
                let t1_3 = subset_sums_4([t1_chunk[12], t1_chunk[13], t1_chunk[14], t1_chunk[15]]);

                let mut m_bytes = [[0u8; 16]; 16];
                for (e, slot) in m_bytes.iter_mut().enumerate() {
                    slot[..8].copy_from_slice(&m_chunk[e].lo.to_le_bytes());
                    slot[8..].copy_from_slice(&m_chunk[e].hi.to_le_bytes());
                }

                for r_byte in 0..16 {
                    let lo8: u64 = (m_bytes[0][r_byte] as u64)
                        | ((m_bytes[1][r_byte] as u64) << 8)
                        | ((m_bytes[2][r_byte] as u64) << 16)
                        | ((m_bytes[3][r_byte] as u64) << 24)
                        | ((m_bytes[4][r_byte] as u64) << 32)
                        | ((m_bytes[5][r_byte] as u64) << 40)
                        | ((m_bytes[6][r_byte] as u64) << 48)
                        | ((m_bytes[7][r_byte] as u64) << 56);
                    let hi8: u64 = (m_bytes[8][r_byte] as u64)
                        | ((m_bytes[9][r_byte] as u64) << 8)
                        | ((m_bytes[10][r_byte] as u64) << 16)
                        | ((m_bytes[11][r_byte] as u64) << 24)
                        | ((m_bytes[12][r_byte] as u64) << 32)
                        | ((m_bytes[13][r_byte] as u64) << 40)
                        | ((m_bytes[14][r_byte] as u64) << 48)
                        | ((m_bytes[15][r_byte] as u64) << 56);
                    let tlo = transpose_8x8_bits(lo8).to_le_bytes();
                    let thi = transpose_8x8_bits(hi8).to_le_bytes();
                    let base = r_byte * 8;
                    for p in 0..8 {
                        let m_lo = tlo[p];
                        let m_hi = thi[p];
                        let lo_lo = (m_lo & 0x0F) as usize;
                        let lo_hi = (m_lo >> 4) as usize;
                        let hi_lo = (m_hi & 0x0F) as usize;
                        let hi_hi = (m_hi >> 4) as usize;
                        a0[base + p] += t0_0[lo_lo] + t0_1[lo_hi] + t0_2[hi_lo] + t0_3[hi_hi];
                        a1[base + p] += t1_0[lo_lo] + t1_1[lo_hi] + t1_2[hi_lo] + t1_3[hi_hi];
                    }
                }
                (a0, a1)
            },
        )
        .reduce(
            || (vec![F128::ZERO; n], vec![F128::ZERO; n]),
            |(mut a0, mut a1), (b0, b1)| {
                for r in 0..n {
                    a0[r] += b0[r];
                    a1[r] += b1[r];
                }
                (a0, a1)
            },
        )
}

/// Tensor-split sibling of [`fold_1b_rows_1way_mfr_16wide_padded`]. Instead of
/// streaming a fully-materialized length-`2^n` suffix tensor `t`, it takes the
/// two factors `(eq_lo, eq_hi)` from [`build_eq_split`] and reassociates the
/// fold as inner-then-outer:
///
/// ```text
/// s_hat_v[r] = Σ_i bit_r(W[i]) · t[i]
///            = Σ_{i_hi} eq_hi[i_hi] · ( Σ_{i_lo} bit_r(W[i_hi·B + i_lo]) · eq_lo[i_lo] )
/// ```
///
/// with `B = eq_lo.len()` (a multiple of 16) and `i = i_hi·B + i_lo`. The inner
/// sum is the same 16-wide method-of-four-Russians fold over one length-`B`
/// block against `eq_lo`; the outer step scales that length-128 block result by
/// `eq_hi[i_hi]` and XORs it into the global accumulator.
///
/// Result is **byte-identical** to
/// `fold_1b_rows_1way_mfr_16wide_padded(W, build_eq_parallel(r), padding)`:
/// GF(2^128) add is XOR (associative/commutative) and multiply is exact and
/// distributes, so the reassociation reproduces the same multiset of XOR terms.
/// Two wins over the materialized kernel:
///   1. The four MFR subset-sum tables per 16-element chunk are built from
///      `eq_lo` and are **identical for every block**, so they are precomputed
///      once and reused across all `2^(n - n_lo)` blocks (no per-chunk table
///      rebuilds).
///   2. The `2^n`-entry tensor is never streamed from RAM — only `eq_lo`
///      (+ its tables) and `eq_hi` are read, and they stay cache-resident.
///      Since the fold is LSU-bound, dropping that traffic is the main win.
pub fn fold_1b_rows_split(
    packed_witness: &[F128],
    eq_lo: &[F128],
    eq_hi: &[F128],
    padding: &PaddingSpec,
) -> Vec<F128> {
    use rayon::prelude::*;
    let n = 1 << LOG_PACKING; // 128
    let b = eq_lo.len();
    assert!(
        b.is_multiple_of(16),
        "fold_1b_rows_split: eq_lo block size must be a multiple of 16 (got {b})"
    );
    assert_eq!(packed_witness.len(), b * eq_hi.len());
    let chunks_per_block = b / 16;
    let skip = ChunkPadding::new(padding, 16);

    // Precompute the eq_lo subset-sum tables once and reuse for every block.
    // `tables[c]` holds the four 16-entry tables for local chunk `c`'s 16 eq_lo
    // values — exactly what the materialized kernel rebuilds per chunk.
    let tables: Vec<[[F128; 16]; 4]> = (0..chunks_per_block)
        .map(|c| {
            let o = c * 16;
            [
                subset_sums_4([eq_lo[o], eq_lo[o + 1], eq_lo[o + 2], eq_lo[o + 3]]),
                subset_sums_4([eq_lo[o + 4], eq_lo[o + 5], eq_lo[o + 6], eq_lo[o + 7]]),
                subset_sums_4([eq_lo[o + 8], eq_lo[o + 9], eq_lo[o + 10], eq_lo[o + 11]]),
                subset_sums_4([eq_lo[o + 12], eq_lo[o + 13], eq_lo[o + 14], eq_lo[o + 15]]),
            ]
        })
        .collect();

    packed_witness
        .par_chunks(b)
        .enumerate()
        .fold(
            || vec![F128::ZERO; n],
            |mut acc, (i_hi, w_block)| {
                let mut inner = [F128::ZERO; 128];
                let base_chunk = i_hi * chunks_per_block;
                for c in 0..chunks_per_block {
                    // Same per-chunk skip predicate as the materialized kernel,
                    // evaluated at the identical global chunk index — so the two
                    // touch the exact same set of chunks.
                    if skip.skip(base_chunk + c) {
                        continue;
                    }
                    let m_chunk = &w_block[c * 16..c * 16 + 16];
                    let [tbl0, tbl1, tbl2, tbl3] = &tables[c];

                    let mut m_bytes = [[0u8; 16]; 16];
                    for (e, slot) in m_bytes.iter_mut().enumerate() {
                        slot[..8].copy_from_slice(&m_chunk[e].lo.to_le_bytes());
                        slot[8..].copy_from_slice(&m_chunk[e].hi.to_le_bytes());
                    }

                    for r_byte in 0..16 {
                        let lo8: u64 = (m_bytes[0][r_byte] as u64)
                            | ((m_bytes[1][r_byte] as u64) << 8)
                            | ((m_bytes[2][r_byte] as u64) << 16)
                            | ((m_bytes[3][r_byte] as u64) << 24)
                            | ((m_bytes[4][r_byte] as u64) << 32)
                            | ((m_bytes[5][r_byte] as u64) << 40)
                            | ((m_bytes[6][r_byte] as u64) << 48)
                            | ((m_bytes[7][r_byte] as u64) << 56);
                        let hi8: u64 = (m_bytes[8][r_byte] as u64)
                            | ((m_bytes[9][r_byte] as u64) << 8)
                            | ((m_bytes[10][r_byte] as u64) << 16)
                            | ((m_bytes[11][r_byte] as u64) << 24)
                            | ((m_bytes[12][r_byte] as u64) << 32)
                            | ((m_bytes[13][r_byte] as u64) << 40)
                            | ((m_bytes[14][r_byte] as u64) << 48)
                            | ((m_bytes[15][r_byte] as u64) << 56);
                        let tlo = transpose_8x8_bits(lo8).to_le_bytes();
                        let thi = transpose_8x8_bits(hi8).to_le_bytes();
                        let base = r_byte * 8;
                        for p in 0..8 {
                            let m_lo = tlo[p];
                            let m_hi = thi[p];
                            inner[base + p] += tbl0[(m_lo & 0x0F) as usize]
                                + tbl1[(m_lo >> 4) as usize]
                                + tbl2[(m_hi & 0x0F) as usize]
                                + tbl3[(m_hi >> 4) as usize];
                        }
                    }
                }
                // Outer: scale this block's length-128 partial by eq_hi[i_hi].
                // `e · (Σ eq_lo·bit) = Σ (e·eq_lo)·bit` distributes exactly, so
                // each term equals the materialized `t[i] = eq_lo·eq_hi` term.
                let e = eq_hi[i_hi];
                for r in 0..n {
                    acc[r] += e * inner[r];
                }
                acc
            },
        )
        .reduce(
            || vec![F128::ZERO; n],
            |mut a, b| {
                for r in 0..n {
                    a[r] += b[r];
                }
                a
            },
        )
}

/// Two-claim variant of [`fold_1b_rows_split`] with stack-allocated per-claim
/// inner accumulators. The common batched case (exactly 2 dense claims, e.g.
/// `[ab, c]` or `[ab, c]` alongside a sparse chain claim) hits this fast path.
///
/// Cross-claim sharing per chunk:
///   * one streaming read of the 16 packed_witness entries
///   * one bit transpose ([`transpose_8x8_bits`])
///   * per-claim subset-sum table lookups + per-claim inner accumulator update
///
/// Per-claim outputs are **byte-identical** to calling [`fold_1b_rows_split`]
/// twice — same chunk-skip predicate, same XOR multiset.
pub fn fold_1b_rows_split_2way(
    packed_witness: &[F128],
    eq_lo_0: &[F128],
    eq_hi_0: &[F128],
    eq_lo_1: &[F128],
    eq_hi_1: &[F128],
    padding: &PaddingSpec,
) -> (Vec<F128>, Vec<F128>) {
    use rayon::prelude::*;
    let n = 1 << LOG_PACKING; // 128
    let b = eq_lo_0.len();
    assert_eq!(eq_lo_1.len(), b);
    let n_hi = eq_hi_0.len();
    assert_eq!(eq_hi_1.len(), n_hi);
    assert!(
        b.is_multiple_of(16),
        "fold_1b_rows_split_2way: eq_lo block size must be a multiple of 16 (got {b})"
    );
    assert_eq!(packed_witness.len(), b * n_hi);
    let chunks_per_block = b / 16;
    let skip = ChunkPadding::new(padding, 16);

    // Precompute both claims' subset-sum tables once.
    let tables_0: Vec<[[F128; 16]; 4]> = (0..chunks_per_block)
        .map(|c| {
            let o = c * 16;
            [
                subset_sums_4([eq_lo_0[o], eq_lo_0[o + 1], eq_lo_0[o + 2], eq_lo_0[o + 3]]),
                subset_sums_4([
                    eq_lo_0[o + 4],
                    eq_lo_0[o + 5],
                    eq_lo_0[o + 6],
                    eq_lo_0[o + 7],
                ]),
                subset_sums_4([
                    eq_lo_0[o + 8],
                    eq_lo_0[o + 9],
                    eq_lo_0[o + 10],
                    eq_lo_0[o + 11],
                ]),
                subset_sums_4([
                    eq_lo_0[o + 12],
                    eq_lo_0[o + 13],
                    eq_lo_0[o + 14],
                    eq_lo_0[o + 15],
                ]),
            ]
        })
        .collect();
    let tables_1: Vec<[[F128; 16]; 4]> = (0..chunks_per_block)
        .map(|c| {
            let o = c * 16;
            [
                subset_sums_4([eq_lo_1[o], eq_lo_1[o + 1], eq_lo_1[o + 2], eq_lo_1[o + 3]]),
                subset_sums_4([
                    eq_lo_1[o + 4],
                    eq_lo_1[o + 5],
                    eq_lo_1[o + 6],
                    eq_lo_1[o + 7],
                ]),
                subset_sums_4([
                    eq_lo_1[o + 8],
                    eq_lo_1[o + 9],
                    eq_lo_1[o + 10],
                    eq_lo_1[o + 11],
                ]),
                subset_sums_4([
                    eq_lo_1[o + 12],
                    eq_lo_1[o + 13],
                    eq_lo_1[o + 14],
                    eq_lo_1[o + 15],
                ]),
            ]
        })
        .collect();

    let zero_acc = || (vec![F128::ZERO; n], vec![F128::ZERO; n]);

    packed_witness
        .par_chunks(b)
        .enumerate()
        .fold(zero_acc, |(mut acc0, mut acc1), (i_hi, w_block)| {
            // Two stack-allocated inner accumulators — identical layout to
            // the single-claim split path, just two of them.
            let mut inner0 = [F128::ZERO; 128];
            let mut inner1 = [F128::ZERO; 128];
            let base_chunk = i_hi * chunks_per_block;
            for c in 0..chunks_per_block {
                if skip.skip(base_chunk + c) {
                    continue;
                }
                let m_chunk = &w_block[c * 16..c * 16 + 16];
                let [t0a, t0b, t0c, t0d] = &tables_0[c];
                let [t1a, t1b, t1c, t1d] = &tables_1[c];

                let mut m_bytes = [[0u8; 16]; 16];
                for (e, slot) in m_bytes.iter_mut().enumerate() {
                    slot[..8].copy_from_slice(&m_chunk[e].lo.to_le_bytes());
                    slot[8..].copy_from_slice(&m_chunk[e].hi.to_le_bytes());
                }

                for r_byte in 0..16 {
                    let lo8: u64 = (m_bytes[0][r_byte] as u64)
                        | ((m_bytes[1][r_byte] as u64) << 8)
                        | ((m_bytes[2][r_byte] as u64) << 16)
                        | ((m_bytes[3][r_byte] as u64) << 24)
                        | ((m_bytes[4][r_byte] as u64) << 32)
                        | ((m_bytes[5][r_byte] as u64) << 40)
                        | ((m_bytes[6][r_byte] as u64) << 48)
                        | ((m_bytes[7][r_byte] as u64) << 56);
                    let hi8: u64 = (m_bytes[8][r_byte] as u64)
                        | ((m_bytes[9][r_byte] as u64) << 8)
                        | ((m_bytes[10][r_byte] as u64) << 16)
                        | ((m_bytes[11][r_byte] as u64) << 24)
                        | ((m_bytes[12][r_byte] as u64) << 32)
                        | ((m_bytes[13][r_byte] as u64) << 40)
                        | ((m_bytes[14][r_byte] as u64) << 48)
                        | ((m_bytes[15][r_byte] as u64) << 56);
                    let tlo = transpose_8x8_bits(lo8).to_le_bytes();
                    let thi = transpose_8x8_bits(hi8).to_le_bytes();
                    let base = r_byte * 8;
                    for p in 0..8 {
                        let m_lo = tlo[p];
                        let m_hi = thi[p];
                        let i_lo4 = (m_lo & 0x0F) as usize;
                        let i_hi4 = (m_lo >> 4) as usize;
                        let i_lo4h = (m_hi & 0x0F) as usize;
                        let i_hi4h = (m_hi >> 4) as usize;
                        inner0[base + p] += t0a[i_lo4] + t0b[i_hi4] + t0c[i_lo4h] + t0d[i_hi4h];
                        inner1[base + p] += t1a[i_lo4] + t1b[i_hi4] + t1c[i_lo4h] + t1d[i_hi4h];
                    }
                }
            }
            let e0 = eq_hi_0[i_hi];
            let e1 = eq_hi_1[i_hi];
            for r in 0..n {
                acc0[r] += e0 * inner0[r];
                acc1[r] += e1 * inner1[r];
            }
            (acc0, acc1)
        })
        .reduce(zero_acc, |(mut a0, mut a1), (b0, b1)| {
            for r in 0..n {
                a0[r] += b0[r];
                a1[r] += b1[r];
            }
            (a0, a1)
        })
}

/// AB-claim `s_hat_v` specialization that **skips `fold_1b_rows` entirely**
/// when the upstream layer has already produced
/// `z_vec[i_inner] = ẑ(i_inner, x_outer)` (length `2^k_log`) — the pre-sumcheck
/// partial fold lincheck builds via `partial_fold_packed_z`.
///
/// # Identity
///
/// For a PCS opening at point `(r_inner_skip, r_inner_rest, x_outer)` where
/// `x_outer` matches lincheck's, the AB-suffix tensor in `fold_1b_rows`
/// factors over the same axis decomposition that `z_vec` was built along:
///
/// ```text
/// s_hat_v[b] = Σ_{j ∈ {0,1}^(m−7)} eq(suffix, j) · bit_b(packed_witness[j])
///            = Σ_{k ∈ {0,1}^(k_log − LOG_PACKING)}
///                eq(r_inner_rest[1..], k) · z_vec[b + 2^LOG_PACKING · k]
/// ```
///
/// `r_inner_rest[0]` becomes ring-switch's `prefix0` (`x_outer_full[0]`);
/// `r_inner_rest[1..]` is the suffix's inner part. The witness's outer
/// coords were already folded into `z_vec` by the partial fold.
///
/// Output is **byte-identical** to
/// `fold_1b_rows(packed_witness, build_eq(suffix))` for the AB claim — same
/// algebraic identity, just reassociated to use the lincheck intermediate.
///
/// # Cost
///
/// `128 · 2^(k_log − LOG_PACKING)` F128 mul-adds + a tiny eq tensor build.
/// At keccak m=29, k_log=17: 128 · 1024 = 131k mul-adds — tens of µs MT, vs
/// the ~7 ms share that AB contributes to `fold_1b_rows_split_2way`.
///
/// # Panics
///
/// - if `z_vec.len() != 2^(LOG_PACKING + tail.len())`.
pub fn s_hat_v_from_z_vec(z_vec: &[F128], x_inner_rest_tail: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;
    let n_packed = 1usize << LOG_PACKING; // 128
    let n_tail = 1usize << x_inner_rest_tail.len();
    assert_eq!(
        z_vec.len(),
        n_packed * n_tail,
        "z_vec length {} mismatches 2^(LOG_PACKING + tail.len()) = {}",
        z_vec.len(),
        n_packed * n_tail,
    );

    if x_inner_rest_tail.is_empty() {
        // Degenerate case (k_log == LOG_PACKING): the LOG_PACKING boundary
        // ate the only inner-rest coord — z_vec IS the per-prefix-bit answer.
        return z_vec.to_vec();
    }

    let eq_tail = build_eq_parallel(x_inner_rest_tail);

    // Iterate over k outer (sequential per-thread → cache-friendly stride-1
    // reads of z_vec). Parallelize across k-ranges; each thread accumulates
    // a private length-128 buffer and the reduce step XORs them together.
    eq_tail
        .par_iter()
        .enumerate()
        .fold(
            || vec![F128::ZERO; n_packed],
            |mut acc, (k, &w)| {
                let block = &z_vec[k * n_packed..(k + 1) * n_packed];
                for b in 0..n_packed {
                    acc[b] += w * block[b];
                }
                acc
            },
        )
        .reduce(
            || vec![F128::ZERO; n_packed],
            |mut a, b| {
                for i in 0..n_packed {
                    a[i] += b[i];
                }
                a
            },
        )
}
/// Four-bank AB sufficient statistic for the ranked direct-fold2 opening.
///
/// The two least-significant packed-polynomial index variables are retained
/// instead of being folded at `x_inner_rest_tail[..2]`. Collapsing the banks
/// with `eq(x_inner_rest_tail[..2], ·)` recovers [`s_hat_v_from_z_vec`].
pub fn s_hat_v_quad_from_z_vec(z_vec: &[F128], x_inner_rest_tail: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;

    assert!(
        x_inner_rest_tail.len() >= 2,
        "quad s_hat_v requires two retained packed-index coordinates"
    );
    let n_packed = 1usize << LOG_PACKING;
    let n_tail = 1usize << x_inner_rest_tail.len();
    assert_eq!(
        z_vec.len(),
        n_packed * n_tail,
        "z_vec length {} mismatches 2^(LOG_PACKING + tail.len()) = {}",
        z_vec.len(),
        n_packed * n_tail,
    );

    let eq_tail = build_eq_parallel(&x_inner_rest_tail[2..]);
    eq_tail
        .par_iter()
        .enumerate()
        .fold(
            || vec![F128::ZERO; 4 * n_packed],
            |mut acc, (k, &weight)| {
                let base = 4 * k * n_packed;
                for q in 0..4 {
                    let block = &z_vec[base + q * n_packed..base + (q + 1) * n_packed];
                    for b in 0..n_packed {
                        acc[q * n_packed + b] += weight * block[b];
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![F128::ZERO; 4 * n_packed],
            |mut left, right| {
                for (out, value) in left.iter_mut().zip(right) {
                    *out += value;
                }
                left
            },
        )
}

/// Sixteen-bank sufficient statistic for the experimental direct-fold4 PCS
/// opening. The four least-significant packed-polynomial index variables are
/// retained instead of being folded at `x_inner_rest_tail[..4]`.
///
/// Banks are stored contiguously in little-endian coordinate order:
/// `bank = e_small + 4 * q`, followed by the 128 packed-prefix entries. This
/// is also the intake layout used by the retained-coordinate C producer.
pub fn s_hat_v_fold4_from_z_vec(z_vec: &[F128], x_inner_rest_tail: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;

    assert!(
        x_inner_rest_tail.len() >= 4,
        "fold4 s_hat_v requires four retained packed-index coordinates"
    );
    let n_packed = 1usize << LOG_PACKING;
    let n_tail = 1usize << x_inner_rest_tail.len();
    assert_eq!(
        z_vec.len(),
        n_packed * n_tail,
        "z_vec length {} mismatches 2^(LOG_PACKING + tail.len()) = {}",
        z_vec.len(),
        n_packed * n_tail,
    );

    let eq_tail = build_eq_parallel(&x_inner_rest_tail[4..]);
    eq_tail
        .par_iter()
        .enumerate()
        .fold(
            || vec![F128::ZERO; 16 * n_packed],
            |mut acc, (k, &weight)| {
                let base = 16 * k * n_packed;
                for bank in 0..16 {
                    let block = &z_vec[base + bank * n_packed..base + (bank + 1) * n_packed];
                    for packed in 0..n_packed {
                        acc[bank * n_packed + packed] += weight * block[packed];
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![F128::ZERO; 16 * n_packed],
            |mut a, b| {
                for (out, value) in a.iter_mut().zip(b) {
                    *out += value;
                }
                a
            },
        )
}

/// Collapse a four-bank sufficient statistic back to the canonical length-128
/// `s_hat_v` by re-applying `eq(low_point, ·)` over the two retained
/// coordinates. `pub(crate)` so the zerocheck capture can assert Requirement
/// C-QUAD against the exact function that runs on intake.
pub(crate) fn collapse_s_hat_v_quad(s_hat_v_quad: &[F128], low_point: &[F128]) -> Vec<F128> {
    debug_assert_eq!(s_hat_v_quad.len(), 4 * (1usize << LOG_PACKING));
    debug_assert_eq!(low_point.len(), 2);
    let low_eq = build_eq(low_point);
    let n_packed = 1usize << LOG_PACKING;
    let mut out = vec![F128::ZERO; n_packed];
    for q in 0..4 {
        for b in 0..n_packed {
            out[b] += low_eq[q] * s_hat_v_quad[q * n_packed + b];
        }
    }
    out
}

/// Collapse the sixteen-bank direct-fold4 intake under the first four suffix
/// coordinates, recovering the canonical transcript-visible 128-vector.
pub(crate) fn collapse_s_hat_v_fold4(s_hat_v_fold4: &[F128], low_point: &[F128]) -> Vec<F128> {
    debug_assert_eq!(s_hat_v_fold4.len(), 16 * (1usize << LOG_PACKING));
    debug_assert_eq!(low_point.len(), 4);
    let n_packed = 1usize << LOG_PACKING;
    let low_eq = build_eq(low_point);
    let mut out = vec![F128::ZERO; n_packed];
    for bank in 0..16 {
        for packed in 0..n_packed {
            out[packed] += low_eq[bank] * s_hat_v_fold4[bank * n_packed + packed];
        }
    }
    out
}

/// Sixty-four-bank sufficient statistic for the direct-fold8 PCS opening. The
/// six least-significant packed-polynomial index variables are retained
/// instead of being folded at `x_inner_rest_tail[..6]`.
///
/// Banks are stored contiguously in little-endian coordinate order:
/// `bank = e_small + 4 * q_med + 16 * q_high`, followed by the 128
/// packed-prefix entries. Same intake layout as the fold4 statistic, one
/// level wider; every `z_vec` element is touched exactly once.
pub fn s_hat_v_fold8_from_z_vec(z_vec: &[F128], x_inner_rest_tail: &[F128]) -> Vec<F128> {
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    use rayon::prelude::*;

    assert!(
        x_inner_rest_tail.len() >= 6,
        "fold8 s_hat_v requires six retained packed-index coordinates"
    );
    let n_packed = 1usize << LOG_PACKING;
    let n_tail = 1usize << x_inner_rest_tail.len();
    assert_eq!(
        z_vec.len(),
        n_packed * n_tail,
        "z_vec length {} mismatches 2^(LOG_PACKING + tail.len()) = {}",
        z_vec.len(),
        n_packed * n_tail,
    );

    if x_inner_rest_tail.len() == 7 {
        // The scored shape has one coordinate left after retaining six. Fold
        // its two contiguous 64-bank halves with one product per output.
        let r = x_inner_rest_tail[6];
        let half = 64 * n_packed;
        let (z0, z1) = z_vec.split_at(half);
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            // Every slot in `out` is written before any read.
            let mut out = crate::scratch::take_fold8_f128(half);
            crate::field::f128_slice::fold_half_into(z0, z1, &mut out, r);
            return out;
        }
        #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
        {
            let mut out = vec![F128::ZERO; half];
            out.par_iter_mut()
                .zip(z0.par_iter())
                .zip(z1.par_iter())
                .for_each(|((out, &z0), &z1)| *out = z0 + r * (z0 + z1));
            return out;
        }
    }

    s_hat_v_fold8_from_z_vec_generic(z_vec, x_inner_rest_tail, n_packed)
}

fn s_hat_v_fold8_from_z_vec_generic(
    z_vec: &[F128],
    x_inner_rest_tail: &[F128],
    n_packed: usize,
) -> Vec<F128> {
    use rayon::prelude::*;

    let eq_tail = build_eq_parallel(&x_inner_rest_tail[6..]);
    eq_tail
        .par_iter()
        .enumerate()
        .fold(
            || vec![F128::ZERO; 64 * n_packed],
            |mut acc, (k, &weight)| {
                let base = 64 * k * n_packed;
                for bank in 0..64 {
                    let block = &z_vec[base + bank * n_packed..base + (bank + 1) * n_packed];
                    for packed in 0..n_packed {
                        acc[bank * n_packed + packed] += weight * block[packed];
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![F128::ZERO; 64 * n_packed],
            |mut a, b| {
                for (out, value) in a.iter_mut().zip(b) {
                    *out += value;
                }
                a
            },
        )
}

/// One already-collapsed canonical statistic, keyed to the exact sixty-four-
/// bank buffer it was collapsed from (address, length and both end elements).
struct CollapsedFold8Stash {
    addr: usize,
    len: usize,
    first: F128,
    last: F128,
    canonical: Vec<F128>,
}

static COLLAPSED_FOLD8_STASH: std::sync::Mutex<Option<CollapsedFold8Stash>> =
    std::sync::Mutex::new(None);

/// Hand the batched ring-switch the canonical 128-vector a producer already
/// derived from `fold8` (zerocheck round 1 collapses C's sixty-four-bank
/// statistic to `s_hat_v_c` for its own round message). The open then takes
/// it instead of re-collapsing the same buffer under the same six suffix
/// coordinates (8,192 constant products). The caller owns the claim that
/// `canonical == collapse_s_hat_v_fold8(fold8, suffix[..6])` for the claim
/// that passes this exact `fold8` slice; a shape mismatch stashes nothing.
pub fn stash_collapsed_s_hat_v_fold8(fold8: &[F128], canonical: &[F128]) {
    let n_packed = 1usize << LOG_PACKING;
    if fold8.len() != 64 * n_packed || canonical.len() != n_packed {
        return;
    }
    *COLLAPSED_FOLD8_STASH.lock().unwrap_or_else(|e| e.into_inner()) =
        Some(CollapsedFold8Stash {
            addr: fold8.as_ptr() as usize,
            len: fold8.len(),
            first: fold8[0],
            last: fold8[fold8.len() - 1],
            canonical: canonical.to_vec(),
        });
}

/// Drop any unconsumed stash (the open is over, or never ran).
pub fn clear_collapsed_s_hat_v_fold8() {
    *COLLAPSED_FOLD8_STASH.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Consume the stash iff it was made for exactly this `fold8` buffer.
fn take_collapsed_s_hat_v_fold8(fold8: &[F128]) -> Option<Vec<F128>> {
    let mut slot = COLLAPSED_FOLD8_STASH.lock().unwrap_or_else(|e| e.into_inner());
    let hit = slot.as_ref().is_some_and(|st| {
        st.addr == fold8.as_ptr() as usize
            && st.len == fold8.len()
            && st.first == fold8[0]
            && st.last == fold8[fold8.len() - 1]
    });
    if hit { slot.take().map(|st| st.canonical) } else { None }
}

/// Collapse the sixty-four-bank direct-fold8 intake under the first six
/// suffix coordinates, recovering the canonical transcript-visible
/// 128-vector. Bitwise identical to `collapse_s_hat_v_fold4` of the 16-bank
/// statistic: both are the same F2-linear fold regrouped, and GF(2^128)
/// addition is XOR.
pub(crate) fn collapse_s_hat_v_fold8(s_hat_v_fold8: &[F128], low_point: &[F128]) -> Vec<F128> {
    debug_assert_eq!(s_hat_v_fold8.len(), 64 * (1usize << LOG_PACKING));
    debug_assert_eq!(low_point.len(), 6);
    let low_eq = build_eq(low_point);
    let weights: &[F128; 64] = low_eq[..64]
        .try_into()
        .expect("fold8 collapse needs exactly 64 low-eq weights");
    let mut out = [F128::ZERO; 1usize << LOG_PACKING];
    crate::field::f128_slice::fold_bank_major_64x128_rows2(weights, s_hat_v_fold8, &mut out);
    out.to_vec()
}

/// Compute the slice-MLE vector `s_hat_v` (length 128) from a packed witness
/// and a tensor-expanded suffix point.
///
/// `packed_witness[i_rest] ∈ F_{2^128}` with `i_rest ∈ {0..2^L}` where
/// `L = log2(packed_witness.len())`. `suffix_tensor` is `eq_ind(suffix)` over a
/// suffix point of length `L`.
///
/// Output: `s_hat_v[i_skip] = Σ_{i_rest} (i_skip-th bit of packed_witness[i_rest]) · suffix_tensor[i_rest]`
/// for `i_skip ∈ {0..128}`. The bit-index uses the natural polynomial-basis
/// decomposition of F_{2^128} (i.e., bit-i of the u128 .lo:.hi).
///
/// O(2^L · 128) algorithm parallelized across packed-witness positions via
/// rayon: each thread folds a chunk into a per-thread length-128 partial
/// accumulator; the reduce step XORs partials elementwise into the final
/// output.
pub fn fold_1b_rows_naive(packed_witness: &[F128], suffix_tensor: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;
    assert_eq!(packed_witness.len(), suffix_tensor.len());
    let n = 1 << LOG_PACKING;

    // Method-of-four-Russians fast path (standard case at any reasonable m).
    // 16-wide groups 16 elements per transpose pair so each acc entry is
    // touched once per 16 elements (~1.25× over 8-wide); fall back to 8-wide,
    // then 4-wide, then scalar as divisibility drops.
    if packed_witness.len().is_multiple_of(16) {
        return fold_1b_rows_1way_mfr_16wide_k4(packed_witness, suffix_tensor);
    }
    if packed_witness.len().is_multiple_of(8) {
        return fold_1b_rows_1way_mfr_8wide_k4(packed_witness, suffix_tensor);
    }
    if packed_witness.len() >= 4 && packed_witness.len().is_multiple_of(4) {
        return fold_1b_rows_1way_mfr(packed_witness, suffix_tensor);
    }

    // Partition into chunks; each chunk computes its own partial.
    // Empty accumulator allocator returns Vec<F128>(n) for the fold's init.
    let zero_acc = || vec![F128::ZERO; n];

    packed_witness
        .par_iter()
        .zip(suffix_tensor.par_iter())
        .fold(zero_acc, |mut acc, (elem, &w)| {
            // Bit r ∈ 0..64: from elem.lo.
            let mut lo = elem.lo;
            while lo != 0 {
                let r = lo.trailing_zeros() as usize;
                acc[r] += w;
                lo &= lo - 1;
            }
            // Bit r ∈ 64..128: from elem.hi.
            let mut hi = elem.hi;
            while hi != 0 {
                let r = hi.trailing_zeros() as usize;
                acc[64 | r] += w;
                hi &= hi - 1;
            }
            acc
        })
        .reduce(zero_acc, |mut a, b| {
            for (av, bv) in a.iter_mut().zip(b.iter()) {
                *av += *bv;
            }
            a
        })
}

/// Compute the verifier's claim check: `Σ_i weights[i] · s_hat_v[i]`.
pub fn claim_check(weights: &[F128], s_hat_v: &[F128]) -> F128 {
    inner_product(weights, s_hat_v)
}

/// Standard inner product `Σ_i a[i] · b[i]` over F_{2^128}.
pub fn inner_product(a: &[F128], b: &[F128]) -> F128 {
    assert_eq!(a.len(), b.len());
    let mut acc = F128::ZERO;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// **TensorAlgebra transpose** (a.k.a. "bit transpose" of `s_hat_v`).
///
/// View `s_hat_v` (length 128) as a 128×128 binary matrix with row `i_skip` =
/// the 128 polynomial-basis bits of `s_hat_v[i_skip]`. Output `s_hat_u`
/// (length 128) is the transposed matrix re-packed: row `b` of `s_hat_u` =
/// column `b` of the input. Equivalently:
/// ```text
///     bit i_skip of s_hat_u[b]  ==  bit b of s_hat_v[i_skip]
/// ```
///
/// Used in the DP24 ring-switching: after computing `s_hat_v` (slice MLEs at
/// the suffix point), `s_hat_u = transpose(s_hat_v)` is the data viewed with
/// the "vertical" and "horizontal" dimensions swapped. The BaseFold target is
/// `T = ⟨s_hat_u, eq_ind(r'')⟩`.
///
/// Tiled as sixteen 8-row stripes. Each half-stripe delegates its 8×64 bit
/// matrix to the shared architecture-optimized transpose, then the 64 output
/// bytes are scattered into one byte column of the 128 output elements. This
/// replaces 16,384 branchy bit tests/deposits with 32 fixed 64-byte
/// transposes while preserving the exact polynomial-basis layout.
pub fn tensor_algebra_transpose(s_hat_v: &[F128]) -> Vec<F128> {
    let mut out = [F128::ZERO; 1 << LOG_PACKING];
    tensor_algebra_transpose_into(s_hat_v, &mut out);
    out.to_vec()
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
unsafe fn transpose_16x16_u8_neon(m: &mut [core::arch::aarch64::uint8x16_t; 16]) {
    use core::arch::aarch64::*;
    unsafe {
        let mut s1 = [vdupq_n_u8(0); 16];
        for i in 0..8 {
            s1[2 * i] = vtrn1q_u8(m[2 * i], m[2 * i + 1]);
            s1[2 * i + 1] = vtrn2q_u8(m[2 * i], m[2 * i + 1]);
        }
        let mut s2 = [vdupq_n_u8(0); 16];
        for g in 0..4 {
            for k in 0..2 {
                let a = vreinterpretq_u16_u8(s1[4 * g + k]);
                let b = vreinterpretq_u16_u8(s1[4 * g + 2 + k]);
                s2[4 * g + k] = vreinterpretq_u8_u16(vtrn1q_u16(a, b));
                s2[4 * g + 2 + k] = vreinterpretq_u8_u16(vtrn2q_u16(a, b));
            }
        }
        let mut s3 = [vdupq_n_u8(0); 16];
        for g in 0..2 {
            for k in 0..4 {
                let a = vreinterpretq_u32_u8(s2[8 * g + k]);
                let b = vreinterpretq_u32_u8(s2[8 * g + 4 + k]);
                s3[8 * g + k] = vreinterpretq_u8_u32(vtrn1q_u32(a, b));
                s3[8 * g + 4 + k] = vreinterpretq_u8_u32(vtrn2q_u32(a, b));
            }
        }
        for k in 0..8 {
            let a = vreinterpretq_u64_u8(s3[k]);
            let b = vreinterpretq_u64_u8(s3[8 + k]);
            m[k] = vreinterpretq_u8_u64(vtrn1q_u64(a, b));
            m[8 + k] = vreinterpretq_u8_u64(vtrn2q_u64(a, b));
        }
    }
}

/// Pure-NEON 128×128 bit-matrix transpose storing output element `bit` at
/// `dst_base.add(bit * stride)` (stride 1 for contiguous output, stride 64 for
/// direct bit-major `a_state` scatter without a 2 KiB stack bounce buffer).
///
/// # Safety
/// `s_hat_v.len() == 128`, and `dst_base.add(bit * stride)` must be valid for
/// writing an `F128` for every `bit in 0..128`.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline]
unsafe fn tensor_algebra_transpose_into_neon(
    s_hat_v: &[F128],
    dst_base: *mut F128,
    stride: usize,
) {
    use core::arch::aarch64::*;
    debug_assert_eq!(s_hat_v.len(), 1 << LOG_PACKING);
    unsafe {
        // Transpose byte coordinates, keeping eight low row bitslices per byte.
        let mut tiles = [[core::mem::MaybeUninit::uninit(); 8]; 16];
        for low_row in 0..8 {
            let mut rows = std::array::from_fn(|i| {
                vld1q_u8(s_hat_v.as_ptr().add(8 * i + low_row).cast())
            });
            transpose_16x16_u8_neon(&mut rows);
            for (tile, row) in tiles.iter_mut().zip(rows) {
                tile[low_row].write(row);
            }
        }
        // Exchange the remaining three bit coordinates inside every byte.
        for (byte, tile) in tiles.iter().enumerate() {
            // Every tile received all eight rows in the loop above.
            let mut rows = tile.map(|row| row.assume_init());
            for i in 0..4 {
                let (a, b) = (rows[i], rows[i + 4]);
                rows[i] = vsliq_n_u8::<4>(a, b);
                rows[i + 4] = vsriq_n_u8::<4>(b, a);
            }
            macro_rules! swap_bits {
                ($gap:literal, $mask:literal) => {
                    for block in rows.chunks_exact_mut(2 * $gap) {
                        for i in 0..$gap {
                            let (a, b) = (block[i], block[i + $gap]);
                            let keep = vdupq_n_u8($mask);
                            block[i] = vbslq_u8(keep, a, vshlq_n_u8::<$gap>(b));
                            block[i + $gap] = vbslq_u8(keep, vshrq_n_u8::<$gap>(a), b);
                        }
                    }
                };
            }
            swap_bits!(2, 0x33);
            swap_bits!(1, 0x55);
            for (bit, row) in rows.into_iter().enumerate() {
                vst1q_u8(dst_base.add((byte * 8 + bit) * stride).cast(), row);
            }
        }
    }
}

#[inline]
fn tensor_algebra_transpose_into(s_hat_v: &[F128], out: &mut [F128; 1 << LOG_PACKING]) {
    assert_eq!(s_hat_v.len(), 1 << LOG_PACKING);
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if super::ligerito::pcs_slice3_enabled() {
        // SAFETY: `s_hat_v.len() == 128` and `out` has 128 contiguous `F128` slots.
        unsafe { tensor_algebra_transpose_into_neon(s_hat_v, out.as_mut_ptr(), 1) };
        return;
    }
    let mut out_bytes = [[0u8; 16]; 1 << LOG_PACKING];
    for row_group in 0..16 {
        let rows = &s_hat_v[row_group * 8..row_group * 8 + 8];
        let lo: [u64; 8] = std::array::from_fn(|i| rows[i].lo);
        let hi: [u64; 8] = std::array::from_fn(|i| rows[i].hi);
        let mut lo_columns = [0u8; 64];
        let mut hi_columns = [0u8; 64];
        transpose_8_u64s_to_64_bytes(&lo, &mut lo_columns);
        transpose_8_u64s_to_64_bytes(&hi, &mut hi_columns);
        for bit in 0..64 {
            out_bytes[bit][row_group] = lo_columns[bit];
            out_bytes[64 + bit][row_group] = hi_columns[bit];
        }
    }
    for (slot, bytes) in out.iter_mut().zip(out_bytes.iter()) {
        *slot = F128::new(
            u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            u64::from_le_bytes(bytes[8..].try_into().unwrap()),
        );
    }
}

/// Straight-line definition retained only as the independent oracle for the
/// tiled implementation above.
#[cfg(test)]
fn tensor_algebra_transpose_scalar(s_hat_v: &[F128]) -> Vec<F128> {
    assert_eq!(s_hat_v.len(), 1 << LOG_PACKING);
    let mut s_hat_u = vec![F128::ZERO; 1 << LOG_PACKING];
    for (i_skip, &elem) in s_hat_v.iter().enumerate() {
        for b in 0..64 {
            if (elem.lo >> b) & 1 == 1 {
                if i_skip < 64 {
                    s_hat_u[b].lo |= 1u64 << i_skip;
                } else {
                    s_hat_u[b].hi |= 1u64 << (i_skip - 64);
                }
            }
            if (elem.hi >> b) & 1 == 1 {
                if i_skip < 64 {
                    s_hat_u[64 + b].lo |= 1u64 << i_skip;
                } else {
                    s_hat_u[64 + b].hi |= 1u64 << (i_skip - 64);
                }
            }
        }
    }
    s_hat_u
}

/// Compute `rs_eq_ind` (the "ring-switching equality indicator"), a transparent
/// multilinear of length `2^L` over the suffix domain.
///
/// `rs_eq_ind[i_rest] = Σ_b (bit b of suffix_tensor[i_rest]) · eq_r_dprime[b]`
///
/// Each `suffix_tensor[i_rest] ∈ F_{2^128}` is treated as 128 F_2-bits in the
/// polynomial basis; the inner product with `eq_r_dprime` (length 128) produces
/// one F_{2^128} value per suffix position. This is the transparent multilinear
/// the BaseFold protocol runs its sumcheck against.
///
/// O(128 · 2^L) parallelized across positions via rayon. Output positions are
/// independent — direct `par_iter` + `collect`.
pub fn fold_b128_elems_naive(suffix_tensor: &[F128], eq_r_dprime: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;
    assert_eq!(eq_r_dprime.len(), 1 << LOG_PACKING);
    suffix_tensor
        .par_iter()
        .map(|&elem| {
            let mut acc = F128::ZERO;
            let mut lo = elem.lo;
            while lo != 0 {
                let b = lo.trailing_zeros() as usize;
                acc += eq_r_dprime[b];
                lo &= lo - 1;
            }
            let mut hi = elem.hi;
            while hi != 0 {
                let b = hi.trailing_zeros() as usize;
                acc += eq_r_dprime[64 | b];
                hi &= hi - 1;
            }
            acc
        })
        .collect()
}

/// Bit-table accelerated `fold_b128_elems`. Precomputes 16 lookup tables (one
/// per byte position), each with 256 entries: `T[byte_idx][value] = Σ eq_r_dprime[bit]`
/// over set bits in `value` (offset by `byte_idx * 8`). Per element: 16 table
/// lookups + 16 F128 XORs, no data-dependent bit-scan.
///
/// Tables: 16 × 256 × 16 B = 64 KB (fits in L1+L2). Target speedup ~3× vs the
/// `trailing_zeros` loop in `fold_b128_elems_naive`.
pub fn fold_b128_elems(suffix_tensor: &[F128], eq_r_dprime: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;
    assert_eq!(eq_r_dprime.len(), 1 << LOG_PACKING);
    const N_BYTES: usize = 16; // bytes per F128
    const TABLE_SIZE: usize = 256;

    // Build the 16 byte-tables. `tables[byte_idx * 256 + value]` = the F128
    // sum of `eq_r_dprime[byte_idx*8 + bit]` over set bits in `value`.
    let mut tables = vec![F128::ZERO; N_BYTES * TABLE_SIZE];
    for byte_idx in 0..N_BYTES {
        let bit_base = byte_idx * 8;
        for value in 0..TABLE_SIZE {
            let mut acc = F128::ZERO;
            for bit_in_byte in 0..8 {
                if (value >> bit_in_byte) & 1 == 1 {
                    acc += eq_r_dprime[bit_base + bit_in_byte];
                }
            }
            tables[byte_idx * TABLE_SIZE + value] = acc;
        }
    }

    suffix_tensor
        .par_iter()
        .map(|&elem| {
            let tables_ptr = tables.as_ptr();
            let lo_bytes = elem.lo.to_le_bytes();
            let hi_bytes = elem.hi.to_le_bytes();
            // Tree reduction (depth 4) — see fold_b128_elems_split for the
            // pattern. Raw pointer access avoids per-lookup bounds checks
            // (max index = 15 * 256 + 255 = 4095 = N_BYTES * TABLE_SIZE - 1,
            // in bounds).
            let (l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7) = unsafe {
                (
                    *tables_ptr.add(lo_bytes[0] as usize),
                    *tables_ptr.add(TABLE_SIZE + lo_bytes[1] as usize),
                    *tables_ptr.add(2 * TABLE_SIZE + lo_bytes[2] as usize),
                    *tables_ptr.add(3 * TABLE_SIZE + lo_bytes[3] as usize),
                    *tables_ptr.add(4 * TABLE_SIZE + lo_bytes[4] as usize),
                    *tables_ptr.add(5 * TABLE_SIZE + lo_bytes[5] as usize),
                    *tables_ptr.add(6 * TABLE_SIZE + lo_bytes[6] as usize),
                    *tables_ptr.add(7 * TABLE_SIZE + lo_bytes[7] as usize),
                    *tables_ptr.add(8 * TABLE_SIZE + hi_bytes[0] as usize),
                    *tables_ptr.add(9 * TABLE_SIZE + hi_bytes[1] as usize),
                    *tables_ptr.add(10 * TABLE_SIZE + hi_bytes[2] as usize),
                    *tables_ptr.add(11 * TABLE_SIZE + hi_bytes[3] as usize),
                    *tables_ptr.add(12 * TABLE_SIZE + hi_bytes[4] as usize),
                    *tables_ptr.add(13 * TABLE_SIZE + hi_bytes[5] as usize),
                    *tables_ptr.add(14 * TABLE_SIZE + hi_bytes[6] as usize),
                    *tables_ptr.add(15 * TABLE_SIZE + hi_bytes[7] as usize),
                )
            };
            let p0 = l0 + l1;
            let p1 = l2 + l3;
            let p2 = l4 + l5;
            let p3 = l6 + l7;
            let p4 = h0 + h1;
            let p5 = h2 + h3;
            let p6 = h4 + h5;
            let p7 = h6 + h7;
            let q0 = p0 + p1;
            let q1 = p2 + p3;
            let q2 = p4 + p5;
            let q3 = p6 + p7;
            let r0 = q0 + q1;
            let r1 = q2 + q3;
            r0 + r1
        })
        .collect()
}

/// Tensor-split sibling of [`fold_b128_elems`]. Takes the two factors
/// `(eq_lo, eq_hi)` from [`build_eq_split`] instead of the materialized
/// suffix tensor. Each full entry `elem = eq_lo[i_lo] * eq_hi[i_hi]` is
/// reconstructed on the fly (one GF multiply per output position) and fed to
/// the same 16-byte-table lookup — the bit-decomposition the table indexes
/// does **not** factor through the `eq_lo`/`eq_hi` split, so the product must
/// be formed first.
///
/// Output order matches the materialized tensor: `out[i_hi·B + i_lo]` with
/// `B = eq_lo.len()`, so it is **byte-identical** to
/// `fold_b128_elems(build_eq_parallel(r), eq_r_dprime)` (field multiply is
/// exact, so `eq_lo[i_lo] * eq_hi[i_hi]` has the same bits as the
/// materialized entry).
/// Number of bytes in an `F128` (= lookup tables for the fold).
const FOLD_N_BYTES: usize = 16;
/// Entries per byte-lookup table.
const FOLD_TABLE_SIZE: usize = 256;

/// Build the 16×256 byte-lookup table the fold indexes: `table[k·256 + v]` =
/// `Σ_{bit b set in v} eq_r_dprime[k·8 + b]`. For the ring-switch fold,
/// `eq_r_dprime` already has γ_k baked in, so the table carries γ too.
pub(crate) fn build_fold_byte_table(eq_r_dprime: &[F128]) -> Vec<F128> {
    assert_eq!(eq_r_dprime.len(), 1 << LOG_PACKING);
    let mut tables = crate::alloc_uninit_f128_vec(FOLD_N_BYTES * FOLD_TABLE_SIZE);
    let nibble_join = compose_nibble_join_enabled() && rs_dual_eor3_enabled();
    for byte_idx in 0..FOLD_N_BYTES {
        let bit_base = byte_idx * 8;
        let table = &mut tables[byte_idx * FOLD_TABLE_SIZE..(byte_idx + 1) * FOLD_TABLE_SIZE];
        if nibble_join {
            fill_composed_byte_bank(&eq_r_dprime[bit_base..bit_base + 8], table);
        } else {
            table[0] = F128::ZERO;
            for (bit_in_byte, &generator) in eq_r_dprime[bit_base..bit_base + 8].iter().enumerate() {
                let half = 1usize << bit_in_byte;
                for value in 0..half {
                    table[value + half] = table[value] + generator;
                }
            }
        }
    }
    tables
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn opaque_bank_ptr<const BANK: usize>(base: *const F128) -> *const F128 {
    let out: *const F128;
    // SAFETY: pure pointer arithmetic (`BANK * 4096` is a valid shifted 12-bit
    // AArch64 immediate for `1..=15`); opaque to LLVM GEP reassociation.
    unsafe {
        core::arch::asm!(
            "add {out}, {base}, #{off}",
            out = lateout(reg) out,
            base = in(reg) base,
            off = const BANK * FOLD_TABLE_SIZE * core::mem::size_of::<F128>(),
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    out
}

/// Precomputed per-bank base pointers for a 16×256 fold byte table.
/// Opaque per-bank pointers prevent LLVM from reassociating `bank * 4096`
/// back into `[base + (byte << 4) + #bank*0x1000]`, reducing each table
/// lookup from 3 instructions (`lsr` + `add uxtb #4` + `ldr [x, #off]`) to
/// 2 (`ubfx` + `ldr [b_k, idx, lsl #4]`).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
pub(crate) fn table_bank_ptrs(tables: &[F128]) -> [*const F128; FOLD_N_BYTES] {
    assert_eq!(tables.len(), FOLD_TABLE_LEN);
    let base = tables.as_ptr();
    // SAFETY: `tables.len() == 16 * 256`, so `base.add(k * 256)` is in-bounds
    // for every `k in 0..16`.
    unsafe {
        [
            base,
            opaque_bank_ptr::<1>(base),
            opaque_bank_ptr::<2>(base),
            opaque_bank_ptr::<3>(base),
            opaque_bank_ptr::<4>(base),
            opaque_bank_ptr::<5>(base),
            opaque_bank_ptr::<6>(base),
            opaque_bank_ptr::<7>(base),
            opaque_bank_ptr::<8>(base),
            opaque_bank_ptr::<9>(base),
            opaque_bank_ptr::<10>(base),
            opaque_bank_ptr::<11>(base),
            opaque_bank_ptr::<12>(base),
            opaque_bank_ptr::<13>(base),
            opaque_bank_ptr::<14>(base),
            opaque_bank_ptr::<15>(base),
        ]
    }
}

/// Kill switch: `FLOCK_NO_RS_UNSCALED=1` keeps scaled `ldr q, [bank, idx, lsl #4]`
/// gathers in ring-switch direct-fold8 (`fold_slots_assign`, `fold_slots_add_assign`,
/// `compose_fold_byte_table_fused`, `round0_add_basis`).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline]
pub(crate) fn rs_unscaled_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_RS_UNSCALED").is_none())
}

/// Unscaled byte-offset table load (`ubfiz` / `and 0xff0, w, lsr #k` + `ldr q, [t, off]`),
/// avoiding the extra scaled-load uop (`lsl #4`) on Apple Silicon cores.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn rs_ld<const SHIFT: usize>(t: *const F128, w: usize) -> core::arch::aarch64::uint64x2_t {
    let out: core::arch::aarch64::uint64x2_t;
    unsafe {
        if SHIFT == 0 {
            core::arch::asm!(
                "ubfiz {idx}, {w}, #4, #8",
                "ldr {out:q}, [{t}, {idx}]",
                w = in(reg) w,
                t = in(reg) t,
                idx = out(reg) _,
                out = lateout(vreg) out,
                options(pure, readonly, nostack, preserves_flags),
            );
        } else {
            core::arch::asm!(
                "and {idx}, {mask}, {w}, lsr #{shift}",
                "ldr {out:q}, [{t}, {idx}]",
                shift = const (SHIFT + 60) % 64,
                mask = in(reg) 0xff0usize,
                w = in(reg) w,
                t = in(reg) t,
                idx = out(reg) _,
                out = lateout(vreg) out,
                options(pure, readonly, nostack, preserves_flags),
            );
        }
    }
    out
}

/// Core 16-bank reduction into `(u0, u1)` via precomputed per-bank pointers.
/// When `UNSCALED == true`, uses unscaled byte-offset loads (`rs_ld`) to avoid
/// Apple Silicon's extra `lsl #4` scaled-load uop.
///
/// # Safety
/// Every `banks[k]` must point to 256 valid `F128` entries.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn fold_one_slot_halves_banks_mode<const UNSCALED: bool>(
    elem: F128,
    banks: &[*const F128; FOLD_N_BYTES],
) -> (core::arch::aarch64::uint64x2_t, core::arch::aarch64::uint64x2_t) {
    use core::arch::aarch64::{uint64x2_t, veor3q_u64, vld1q_u64};
    let lo = elem.lo as usize;
    let hi = elem.hi as usize;
    unsafe {
        if UNSCALED {
            let t0 = veor3q_u64(
                rs_ld::<0>(banks[0], lo),
                rs_ld::<8>(banks[1], lo),
                rs_ld::<16>(banks[2], lo),
            );
            let t1 = veor3q_u64(
                rs_ld::<24>(banks[3], lo),
                rs_ld::<32>(banks[4], lo),
                rs_ld::<40>(banks[5], lo),
            );
            let t2 = veor3q_u64(
                rs_ld::<48>(banks[6], lo),
                rs_ld::<56>(banks[7], lo),
                rs_ld::<0>(banks[8], hi),
            );
            let u0 = veor3q_u64(t0, t1, t2);
            let t3 = veor3q_u64(
                rs_ld::<8>(banks[9], hi),
                rs_ld::<16>(banks[10], hi),
                rs_ld::<24>(banks[11], hi),
            );
            let t4 = veor3q_u64(
                rs_ld::<32>(banks[12], hi),
                rs_ld::<40>(banks[13], hi),
                rs_ld::<48>(banks[14], hi),
            );
            let u1 = veor3q_u64(t3, t4, rs_ld::<56>(banks[15], hi));
            return (u0, u1);
        }
        let load = |bank: usize, byte: usize| -> uint64x2_t {
            vld1q_u64(banks[bank].add(byte).cast::<u64>())
        };
        let t0 = veor3q_u64(
            load(0, lo & 0xff),
            load(1, (lo >> 8) & 0xff),
            load(2, (lo >> 16) & 0xff),
        );
        let t1 = veor3q_u64(
            load(3, (lo >> 24) & 0xff),
            load(4, (lo >> 32) & 0xff),
            load(5, (lo >> 40) & 0xff),
        );
        let t2 = veor3q_u64(
            load(6, (lo >> 48) & 0xff),
            load(7, lo >> 56),
            load(8, hi & 0xff),
        );
        let u0 = veor3q_u64(t0, t1, t2);
        let t3 = veor3q_u64(
            load(9, (hi >> 8) & 0xff),
            load(10, (hi >> 16) & 0xff),
            load(11, (hi >> 24) & 0xff),
        );
        let t4 = veor3q_u64(
            load(12, (hi >> 32) & 0xff),
            load(13, (hi >> 40) & 0xff),
            load(14, (hi >> 48) & 0xff),
        );
        let u1 = veor3q_u64(t3, t4, load(15, hi >> 56));
        (u0, u1)
    }
}

/// One folded output slot via precomputed per-bank pointers (const-generic unscaled mode).
///
/// # Safety
/// Every `banks[k]` must point to 256 valid `F128` entries (from [`table_bank_ptrs`]).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
pub(crate) unsafe fn fold_one_slot_banks_mode<const UNSCALED: bool>(
    elem: F128,
    banks: &[*const F128; FOLD_N_BYTES],
) -> F128 {
    use core::arch::aarch64::{uint64x2_t, veorq_u64};
    unsafe {
        let (u0, u1) = fold_one_slot_halves_banks_mode::<UNSCALED>(elem, banks);
        core::mem::transmute::<uint64x2_t, F128>(veorq_u64(u0, u1))
    }
}

/// One folded output slot via precomputed per-bank pointers.
///
/// # Safety
/// Every `banks[k]` must point to 256 valid `F128` entries (from [`table_bank_ptrs`]).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
pub(crate) unsafe fn fold_one_slot_banks(
    elem: F128,
    banks: &[*const F128; FOLD_N_BYTES],
) -> F128 {
    unsafe {
        if rs_unscaled_enabled() {
            fold_one_slot_banks_mode::<true>(elem, banks)
        } else {
            fold_one_slot_banks_mode::<false>(elem, banks)
        }
    }
}

/// Core 16-bank reduction into `(u0, u1)` where the slot value is `u0 ^ u1`
/// (7 `veor3q_u64` ops, depth 3). Callers either finish with `veorq_u64(u0, u1)`
/// for assign or `veor3q_u64(u0, u1, acc)` (8th EOR3) for add-assign.
///
/// # Safety
/// `ptr` must point to `FOLD_N_BYTES * FOLD_TABLE_SIZE` valid `F128` entries.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
unsafe fn fold_one_slot_halves(
    elem: F128,
    ptr: *const F128,
) -> (core::arch::aarch64::uint64x2_t, core::arch::aarch64::uint64x2_t) {
    use core::arch::aarch64::{uint64x2_t, veor3q_u64, vld1q_u64};
    let lo = elem.lo as usize;
    let hi = elem.hi as usize;
    unsafe {
        let load = |bank: usize, byte: usize| -> uint64x2_t {
            vld1q_u64(ptr.add(bank * FOLD_TABLE_SIZE + byte).cast::<u64>())
        };
        let t0 = veor3q_u64(
            load(0, lo & 0xff),
            load(1, (lo >> 8) & 0xff),
            load(2, (lo >> 16) & 0xff),
        );
        let t1 = veor3q_u64(
            load(3, (lo >> 24) & 0xff),
            load(4, (lo >> 32) & 0xff),
            load(5, (lo >> 40) & 0xff),
        );
        let t2 = veor3q_u64(
            load(6, (lo >> 48) & 0xff),
            load(7, lo >> 56),
            load(8, hi & 0xff),
        );
        let u0 = veor3q_u64(t0, t1, t2);
        let t3 = veor3q_u64(
            load(9, (hi >> 8) & 0xff),
            load(10, (hi >> 16) & 0xff),
            load(11, (hi >> 24) & 0xff),
        );
        let t4 = veor3q_u64(
            load(12, (hi >> 32) & 0xff),
            load(13, (hi >> 40) & 0xff),
            load(14, (hi >> 48) & 0xff),
        );
        let u1 = veor3q_u64(t3, t4, load(15, hi >> 56));
        (u0, u1)
    }
}

/// One folded output slot: `Σ_{k=0..16} tables[k·256 + byte_k(elem)]`, where
/// `byte_k` are the 16 little-endian bytes of `elem`. `tables` MUST be a
/// `build_fold_byte_table` output (length `16·256`).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
pub(crate) fn fold_one_slot(elem: F128, tables: &[F128]) -> F128 {
    use core::arch::aarch64::{uint64x2_t, veorq_u64};
    debug_assert_eq!(tables.len(), FOLD_N_BYTES * FOLD_TABLE_SIZE);
    // SAFETY: `tables` has `16 * 256` entries.
    unsafe {
        let (u0, u1) = fold_one_slot_halves(elem, tables.as_ptr());
        core::mem::transmute::<uint64x2_t, F128>(veorq_u64(u0, u1))
    }
}

/// Fused 8-EOR3 slot fold-and-accumulate: `acc + fold_one_slot(elem, tables)`
/// using 8 `veor3q_u64` ops (fusing final `u0 ^ u1` with `^ acc`).
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn fold_one_slot_xor(elem: F128, tables: &[F128], acc: F128) -> F128 {
    use core::arch::aarch64::{uint64x2_t, veor3q_u64};
    debug_assert_eq!(tables.len(), FOLD_N_BYTES * FOLD_TABLE_SIZE);
    // SAFETY: `tables` has `16 * 256` entries and `F128` matches `uint64x2_t`.
    unsafe {
        let (u0, u1) = fold_one_slot_halves(elem, tables.as_ptr());
        let acc_v = core::mem::transmute::<F128, uint64x2_t>(acc);
        core::mem::transmute::<uint64x2_t, F128>(veor3q_u64(u0, u1, acc_v))
    }
}

/// One folded output slot: portable fallback when AArch64 SHA3/EOR3 is absent.
#[cfg(not(all(target_arch = "aarch64", target_feature = "sha3")))]
#[inline(always)]
pub(crate) fn fold_one_slot(elem: F128, tables: &[F128]) -> F128 {
    debug_assert_eq!(tables.len(), FOLD_N_BYTES * FOLD_TABLE_SIZE);
    let lo_bytes = elem.lo.to_le_bytes();
    let hi_bytes = elem.hi.to_le_bytes();
    let tables_ptr = tables.as_ptr();
    // SAFETY: byte values are u8 (0..256); the max offset is
    // `15·256 + 255 = 4095 = 16·256 − 1`, in-bounds for the asserted length.
    let (l0, l1, l2, l3, l4, l5, l6, l7, h0, h1, h2, h3, h4, h5, h6, h7) = unsafe {
        (
            *tables_ptr.add(lo_bytes[0] as usize),
            *tables_ptr.add(FOLD_TABLE_SIZE + lo_bytes[1] as usize),
            *tables_ptr.add(2 * FOLD_TABLE_SIZE + lo_bytes[2] as usize),
            *tables_ptr.add(3 * FOLD_TABLE_SIZE + lo_bytes[3] as usize),
            *tables_ptr.add(4 * FOLD_TABLE_SIZE + lo_bytes[4] as usize),
            *tables_ptr.add(5 * FOLD_TABLE_SIZE + lo_bytes[5] as usize),
            *tables_ptr.add(6 * FOLD_TABLE_SIZE + lo_bytes[6] as usize),
            *tables_ptr.add(7 * FOLD_TABLE_SIZE + lo_bytes[7] as usize),
            *tables_ptr.add(8 * FOLD_TABLE_SIZE + hi_bytes[0] as usize),
            *tables_ptr.add(9 * FOLD_TABLE_SIZE + hi_bytes[1] as usize),
            *tables_ptr.add(10 * FOLD_TABLE_SIZE + hi_bytes[2] as usize),
            *tables_ptr.add(11 * FOLD_TABLE_SIZE + hi_bytes[3] as usize),
            *tables_ptr.add(12 * FOLD_TABLE_SIZE + hi_bytes[4] as usize),
            *tables_ptr.add(13 * FOLD_TABLE_SIZE + hi_bytes[5] as usize),
            *tables_ptr.add(14 * FOLD_TABLE_SIZE + hi_bytes[6] as usize),
            *tables_ptr.add(15 * FOLD_TABLE_SIZE + hi_bytes[7] as usize),
        )
    };
    let p0 = l0 + l1;
    let p1 = l2 + l3;
    let p2 = l4 + l5;
    let p3 = l6 + l7;
    let p4 = h0 + h1;
    let p5 = h2 + h3;
    let p6 = h4 + h5;
    let p7 = h6 + h7;
    let q0 = p0 + (p1 + p2);
    let q1 = p3 + (p4 + p5);
    let q2 = p6 + p7;
    q0 + (q1 + q2)
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "sha3")))]
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn fold_one_slot_xor(elem: F128, tables: &[F128], acc: F128) -> F128 {
    acc + fold_one_slot(elem, tables)
}

/// Kill switch for Slice 1 (paired-`stp` byte-bank fill, nibble-join table
/// builders, and unchecked dual-slot 8-EOR3 direct-fold8 loops).
#[inline]
pub(crate) fn rs_dual_eor3_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_RS_DUAL_EOR3").is_none())
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(never)]
fn fold_slots_assign_sha3<const UNSCALED: bool>(eq_lo: &[F128], tables: &[F128], out: &mut [F128]) {
    use core::arch::aarch64::{veorq_u64, vst1q_u64};
    let n = out.len();
    let eq_ptr = eq_lo.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let banks = table_bank_ptrs(tables);
    let mut i = 0usize;
    unsafe {
        while i + 1 < n {
            let (u0a, u1a) = fold_one_slot_halves_banks_mode::<UNSCALED>(*eq_ptr.add(i), &banks);
            let (u0b, u1b) = fold_one_slot_halves_banks_mode::<UNSCALED>(*eq_ptr.add(i + 1), &banks);
            vst1q_u64(out_ptr.add(i).cast::<u64>(), veorq_u64(u0a, u1a));
            vst1q_u64(out_ptr.add(i + 1).cast::<u64>(), veorq_u64(u0b, u1b));
            i += 2;
        }
        if i < n {
            let (u0, u1) = fold_one_slot_halves_banks_mode::<UNSCALED>(*eq_ptr.add(i), &banks);
            vst1q_u64(out_ptr.add(i).cast::<u64>(), veorq_u64(u0, u1));
        }
    }
}

/// Fold `eq_lo` into `out` via `tables` (assign). When `FLOCK_NO_RS_DUAL_EOR3`
/// is unset, uses precomputed per-bank pointers, unchecked raw pointers, and
/// dual-slot NEON vector stores.
#[inline]
pub(crate) fn fold_slots_assign(eq_lo: &[F128], tables: &[F128], out: &mut [F128]) {
    assert_eq!(eq_lo.len(), out.len());
    assert_eq!(tables.len(), FOLD_TABLE_LEN);
    if !rs_dual_eor3_enabled() {
        for (dst, &elem) in out.iter_mut().zip(eq_lo.iter()) {
            *dst = fold_one_slot(elem, tables);
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
    {
        if rs_unscaled_enabled() {
            fold_slots_assign_sha3::<true>(eq_lo, tables, out);
        } else {
            fold_slots_assign_sha3::<false>(eq_lo, tables, out);
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "sha3")))]
    {
        let n = out.len();
        let mut i = 0usize;
        while i + 1 < n {
            let v0 = fold_one_slot(eq_lo[i], tables);
            let v1 = fold_one_slot(eq_lo[i + 1], tables);
            out[i] = v0;
            out[i + 1] = v1;
            i += 2;
        }
        if i < n {
            out[i] = fold_one_slot(eq_lo[i], tables);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(never)]
fn fold_slots_add_assign_sha3<const UNSCALED: bool>(
    eq_lo: &[F128],
    tables: &[F128],
    out: &mut [F128],
) {
    use core::arch::aarch64::{veor3q_u64, vld1q_u64, vst1q_u64};
    let n = out.len();
    let eq_ptr = eq_lo.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let banks = table_bank_ptrs(tables);
    let mut i = 0usize;
    unsafe {
        while i + 1 < n {
            let p0 = out_ptr.add(i).cast::<u64>();
            let p1 = out_ptr.add(i + 1).cast::<u64>();
            let prev0 = vld1q_u64(p0);
            let prev1 = vld1q_u64(p1);
            let (u0a, u1a) = fold_one_slot_halves_banks_mode::<UNSCALED>(*eq_ptr.add(i), &banks);
            let (u0b, u1b) = fold_one_slot_halves_banks_mode::<UNSCALED>(*eq_ptr.add(i + 1), &banks);
            vst1q_u64(p0, veor3q_u64(u0a, u1a, prev0));
            vst1q_u64(p1, veor3q_u64(u0b, u1b, prev1));
            i += 2;
        }
        if i < n {
            let p = out_ptr.add(i).cast::<u64>();
            let prev = vld1q_u64(p);
            let (u0, u1) = fold_one_slot_halves_banks_mode::<UNSCALED>(*eq_ptr.add(i), &banks);
            vst1q_u64(p, veor3q_u64(u0, u1, prev));
        }
    }
}

/// Fold `eq_lo` into `out` via `tables` (XOR add-assign). When
/// `FLOCK_NO_RS_DUAL_EOR3` is unset, fuses the final XOR + `+= prev` into an
/// 8th `veor3q_u64` per slot over unchecked dual-slot pointers with
/// precomputed per-bank pointers.
#[inline]
pub(crate) fn fold_slots_add_assign(eq_lo: &[F128], tables: &[F128], out: &mut [F128]) {
    assert_eq!(eq_lo.len(), out.len());
    assert_eq!(tables.len(), FOLD_TABLE_LEN);
    if !rs_dual_eor3_enabled() {
        for (dst, &elem) in out.iter_mut().zip(eq_lo.iter()) {
            *dst += fold_one_slot(elem, tables);
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
    {
        if rs_unscaled_enabled() {
            fold_slots_add_assign_sha3::<true>(eq_lo, tables, out);
        } else {
            fold_slots_add_assign_sha3::<false>(eq_lo, tables, out);
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "sha3")))]
    {
        let n = out.len();
        let mut i = 0usize;
        while i + 1 < n {
            let v0 = fold_one_slot(eq_lo[i], tables);
            let v1 = fold_one_slot(eq_lo[i + 1], tables);
            out[i] += v0;
            out[i + 1] += v1;
            i += 2;
        }
        if i < n {
            out[i] += fold_one_slot(eq_lo[i], tables);
        }
    }
}

/// Total length of a fold byte table (`build_fold_byte_table` output).
pub(crate) const FOLD_TABLE_LEN: usize = FOLD_N_BYTES * FOLD_TABLE_SIZE;

/// Default-on exact generator ladder for composed fold tables. The rollback is
/// intentionally cached: a ranked proof builds hundreds of these tables, so
/// the environment is resolved only on the first call in each worker.
#[inline]
fn compose_x_ladder_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_COMPOSE_X_LADDER").is_none())
}

/// Roll back the composed-byte-bank expansion without changing its generators.
fn compose_nibble_join_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_COMPOSE_NIBBLE_JOIN").is_none())
}

/// The low and high nibbles select disjoint subsets of these eight generators.
/// Their XOR gives every byte entry directly, without output-parent loads.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn fill_composed_byte_bank(g: &[F128], out: &mut [F128]) {
    use core::arch::aarch64::{uint64x2_t, vdupq_n_u64, veorq_u64, vld1q_u64};
    debug_assert_eq!(g.len(), 8);
    debug_assert_eq!(out.len(), 256);
    // SAFETY: `g` has 8 `F128` elements and `out` has 256 `F128` elements.
    // `F128` is `#[repr(C, align(16))]` with `(lo: u64, hi: u64)`, matching `uint64x2_t`.
    unsafe {
        let gp = g.as_ptr();
        let g0 = vld1q_u64(gp.cast::<u64>());
        let g1 = vld1q_u64(gp.add(1).cast::<u64>());
        let g2 = vld1q_u64(gp.add(2).cast::<u64>());
        let g3 = vld1q_u64(gp.add(3).cast::<u64>());
        let l0 = vdupq_n_u64(0);
        let l1 = g0;
        let l2 = g1;
        let l3 = veorq_u64(g0, g1);
        let l4 = g2;
        let l5 = veorq_u64(l1, g2);
        let l6 = veorq_u64(l2, g2);
        let l7 = veorq_u64(l3, g2);
        let l8 = g3;
        let l9 = veorq_u64(l1, g3);
        let l10 = veorq_u64(l2, g3);
        let l11 = veorq_u64(l3, g3);
        let l12 = veorq_u64(l4, g3);
        let l13 = veorq_u64(l5, g3);
        let l14 = veorq_u64(l6, g3);
        let l15 = veorq_u64(l7, g3);
        let g4 = vld1q_u64(gp.add(4).cast::<u64>());
        let g5 = vld1q_u64(gp.add(5).cast::<u64>());
        let g6 = vld1q_u64(gp.add(6).cast::<u64>());
        let g7 = vld1q_u64(gp.add(7).cast::<u64>());
        let h_lo: [uint64x2_t; 4] = [l0, g4, g5, veorq_u64(g4, g5)];
        let h_hi: [uint64x2_t; 4] = [l0, g6, g7, veorq_u64(g6, g7)];
        let mut dst = out.as_mut_ptr();
        core::arch::asm!(
            "stp {v0:q}, {v1:q}, [{p}, #0]",
            "stp {v2:q}, {v3:q}, [{p}, #32]",
            "stp {v4:q}, {v5:q}, [{p}, #64]",
            "stp {v6:q}, {v7:q}, [{p}, #96]",
            "stp {v8:q}, {v9:q}, [{p}, #128]",
            "stp {v10:q}, {v11:q}, [{p}, #160]",
            "stp {v12:q}, {v13:q}, [{p}, #192]",
            "stp {v14:q}, {v15:q}, [{p}, #224]",
            p = in(reg) dst,
            v0 = in(vreg) l0,
            v1 = in(vreg) l1,
            v2 = in(vreg) l2,
            v3 = in(vreg) l3,
            v4 = in(vreg) l4,
            v5 = in(vreg) l5,
            v6 = in(vreg) l6,
            v7 = in(vreg) l7,
            v8 = in(vreg) l8,
            v9 = in(vreg) l9,
            v10 = in(vreg) l10,
            v11 = in(vreg) l11,
            v12 = in(vreg) l12,
            v13 = in(vreg) l13,
            v14 = in(vreg) l14,
            v15 = in(vreg) l15,
            options(nostack, preserves_flags),
        );
        dst = dst.add(16);
        #[inline(always)]
        unsafe fn emit_row(
            dst: *mut F128,
            h: uint64x2_t,
            l1: uint64x2_t,
            l2: uint64x2_t,
            l3: uint64x2_t,
            l4: uint64x2_t,
            l5: uint64x2_t,
            l6: uint64x2_t,
            l7: uint64x2_t,
            l8: uint64x2_t,
            l9: uint64x2_t,
            l10: uint64x2_t,
            l11: uint64x2_t,
            l12: uint64x2_t,
            l13: uint64x2_t,
            l14: uint64x2_t,
            l15: uint64x2_t,
        ) {
            unsafe {
                let r1 = veorq_u64(l1, h);
                core::arch::asm!(
                    "stp {a:q}, {b:q}, [{p}, #0]",
                    p = in(reg) dst, a = in(vreg) h, b = in(vreg) r1,
                    options(nostack, preserves_flags),
                );
                let r2 = veorq_u64(l2, h);
                let r3 = veorq_u64(l3, h);
                core::arch::asm!(
                    "stp {a:q}, {b:q}, [{p}, #32]",
                    p = in(reg) dst, a = in(vreg) r2, b = in(vreg) r3,
                    options(nostack, preserves_flags),
                );
                let r4 = veorq_u64(l4, h);
                let r5 = veorq_u64(l5, h);
                core::arch::asm!(
                    "stp {a:q}, {b:q}, [{p}, #64]",
                    p = in(reg) dst, a = in(vreg) r4, b = in(vreg) r5,
                    options(nostack, preserves_flags),
                );
                let r6 = veorq_u64(l6, h);
                let r7 = veorq_u64(l7, h);
                core::arch::asm!(
                    "stp {a:q}, {b:q}, [{p}, #96]",
                    p = in(reg) dst, a = in(vreg) r6, b = in(vreg) r7,
                    options(nostack, preserves_flags),
                );
                let r8 = veorq_u64(l8, h);
                let r9 = veorq_u64(l9, h);
                core::arch::asm!(
                    "stp {a:q}, {b:q}, [{p}, #128]",
                    p = in(reg) dst, a = in(vreg) r8, b = in(vreg) r9,
                    options(nostack, preserves_flags),
                );
                let r10 = veorq_u64(l10, h);
                let r11 = veorq_u64(l11, h);
                core::arch::asm!(
                    "stp {a:q}, {b:q}, [{p}, #160]",
                    p = in(reg) dst, a = in(vreg) r10, b = in(vreg) r11,
                    options(nostack, preserves_flags),
                );
                let r12 = veorq_u64(l12, h);
                let r13 = veorq_u64(l13, h);
                core::arch::asm!(
                    "stp {a:q}, {b:q}, [{p}, #192]",
                    p = in(reg) dst, a = in(vreg) r12, b = in(vreg) r13,
                    options(nostack, preserves_flags),
                );
                let r14 = veorq_u64(l14, h);
                let r15 = veorq_u64(l15, h);
                core::arch::asm!(
                    "stp {a:q}, {b:q}, [{p}, #224]",
                    p = in(reg) dst, a = in(vreg) r14, b = in(vreg) r15,
                    options(nostack, preserves_flags),
                );
            }
        }
        for &lo in &h_lo[1..] {
            emit_row(dst, lo, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15);
            dst = dst.add(16);
        }
        for &hi in &h_hi[1..] {
            emit_row(dst, hi, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15);
            dst = dst.add(16);
            for &lo in &h_lo[1..] {
                let h = veorq_u64(lo, hi);
                emit_row(dst, h, l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11, l12, l13, l14, l15);
                dst = dst.add(16);
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(never)]
fn fill_composed_byte_bank(g: &[F128], out: &mut [F128]) {
    debug_assert_eq!(g.len(), 8);
    debug_assert_eq!(out.len(), 256);
    let low = subset_sums_4([g[0], g[1], g[2], g[3]]);
    let high = subset_sums_4([g[4], g[5], g[6], g[7]]);
    for (row, &h) in out.chunks_exact_mut(16).zip(&high) {
        for (slot, &l) in row.iter_mut().zip(&low) {
            *slot = l + h;
        }
    }
}

/// Compose the fold byte table with a fixed field multiplier: fills `out`
/// (length [`FOLD_TABLE_LEN`]) with a table `C` such that
///
/// ```text
/// fold_one_slot(lo, C) == fold_one_slot(lo * e_hi, base)   for every lo
/// ```
///
/// **Why this is exact.** `L(elem) = fold_one_slot(elem, base)` is F₂-linear
/// in `elem`'s polynomial-basis bits (it is a bit-masked XOR subset-sum), and
/// multiplication by the constant `e_hi` is also F₂-linear. So the composed
/// map `G(lo) = L(lo·e_hi)` is F₂-linear and fully determined by its values on
/// the 128 monomials: `g_b = L(x^b·e_hi)`. `C` is the byte-table encoding of
/// `G` built from those generators by subset-sum doubling. Every value is an
/// XOR combination of exact field products, so the result is bit-identical to
/// the slot-multiply path — same XOR multiset, order-independent.
///
/// Cost: 127 shift-and-fold `mul_by_x` steps + 128 `fold_one_slot` + 16·255
/// adds. Advancing the monomial product with `mul_by_x` is exactly the same
/// field operation as multiplying by `x`, but avoids a full field multiply for
/// every generator. The table build is amortized over one 2^(n_lo)-slot block
/// in pcs's fused combine, where it deletes one field mul per slot.
/// Kill switch for stack-free fused bank-by-bank `compose_fold_byte_table_into`.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline]
fn pcs_compose_fused_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_PCS_COMPOSE_FUSED").is_none())
}

/// Fused bank-by-bank composed fold byte table builder: eliminates the 2 KiB
/// stack generator buffer (`bzero(2048)` + 128 stores + 128 reloads) and 16
/// `#[inline(never)]` calls to `fill_composed_byte_bank` by generating each
/// bank's 8 generators in NEON registers and immediately expanding its 256
/// nibble-joined entries directly into `out`.
#[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
#[inline(never)]
fn compose_fold_byte_table_fused<const UNSCALED: bool>(
    e_hi: F128,
    base: &[F128],
    out: &mut [F128],
) {
    use core::arch::aarch64::{uint64x2_t, vdupq_n_u64, veorq_u64, vst1q_u64};
    debug_assert_eq!(base.len(), FOLD_TABLE_LEN);
    debug_assert_eq!(out.len(), FOLD_TABLE_LEN);
    let banks = table_bank_ptrs(base);
    let mut bp = e_hi;
    let mut dst = out.as_mut_ptr();
    // SAFETY: `banks` points to 16 valid 256-entry banks in `base`, and `out`
    // has `16 * 256` valid `F128` slots (`#[repr(C, align(16))]` matching `uint64x2_t`).
    unsafe {
        let zero = vdupq_n_u64(0);
        for _k in 0..FOLD_N_BYTES {
            let bp0 = bp;
            let bp1 = mul_by_x(bp0);
            let (u0, u1) = fold_one_slot_halves_banks_mode::<UNSCALED>(bp0, &banks);
            let g0 = veorq_u64(u0, u1);
            let (u0, u1) = fold_one_slot_halves_banks_mode::<UNSCALED>(bp1, &banks);
            let g1 = veorq_u64(u0, u1);
            let bp2 = mul_by_x(bp1);
            let bp3 = mul_by_x(bp2);
            let (u0, u1) = fold_one_slot_halves_banks_mode::<UNSCALED>(bp2, &banks);
            let g2 = veorq_u64(u0, u1);
            let (u0, u1) = fold_one_slot_halves_banks_mode::<UNSCALED>(bp3, &banks);
            let g3 = veorq_u64(u0, u1);
            let bp4 = mul_by_x(bp3);
            let bp5 = mul_by_x(bp4);
            let (u0, u1) = fold_one_slot_halves_banks_mode::<UNSCALED>(bp4, &banks);
            let g4 = veorq_u64(u0, u1);
            let (u0, u1) = fold_one_slot_halves_banks_mode::<UNSCALED>(bp5, &banks);
            let g5 = veorq_u64(u0, u1);
            let bp6 = mul_by_x(bp5);
            let bp7 = mul_by_x(bp6);
            let (u0, u1) = fold_one_slot_halves_banks_mode::<UNSCALED>(bp6, &banks);
            let g6 = veorq_u64(u0, u1);
            let (u0, u1) = fold_one_slot_halves_banks_mode::<UNSCALED>(bp7, &banks);
            let g7 = veorq_u64(u0, u1);
            bp = mul_by_x(bp7);

            let l1 = g0;
            let l2 = g1;
            let l3 = veorq_u64(g0, g1);
            let l4 = g2;
            let l5 = veorq_u64(l1, g2);
            let l6 = veorq_u64(l2, g2);
            let l7 = veorq_u64(l3, g2);
            let l8 = g3;
            let l9 = veorq_u64(l1, g3);
            let l10 = veorq_u64(l2, g3);
            let l11 = veorq_u64(l3, g3);
            let l12 = veorq_u64(l4, g3);
            let l13 = veorq_u64(l5, g3);
            let l14 = veorq_u64(l6, g3);
            let l15 = veorq_u64(l7, g3);

            // Row 0 (`h == 0`): store low-nibble sums directly without XOR.
            vst1q_u64(dst.cast::<u64>(), zero);
            vst1q_u64(dst.add(1).cast::<u64>(), l1);
            vst1q_u64(dst.add(2).cast::<u64>(), l2);
            vst1q_u64(dst.add(3).cast::<u64>(), l3);
            vst1q_u64(dst.add(4).cast::<u64>(), l4);
            vst1q_u64(dst.add(5).cast::<u64>(), l5);
            vst1q_u64(dst.add(6).cast::<u64>(), l6);
            vst1q_u64(dst.add(7).cast::<u64>(), l7);
            vst1q_u64(dst.add(8).cast::<u64>(), l8);
            vst1q_u64(dst.add(9).cast::<u64>(), l9);
            vst1q_u64(dst.add(10).cast::<u64>(), l10);
            vst1q_u64(dst.add(11).cast::<u64>(), l11);
            vst1q_u64(dst.add(12).cast::<u64>(), l12);
            vst1q_u64(dst.add(13).cast::<u64>(), l13);
            vst1q_u64(dst.add(14).cast::<u64>(), l14);
            vst1q_u64(dst.add(15).cast::<u64>(), l15);
            dst = dst.add(16);

            let h_lo: [uint64x2_t; 4] = [zero, g4, g5, veorq_u64(g4, g5)];
            let h_hi: [uint64x2_t; 4] = [zero, g6, g7, veorq_u64(g6, g7)];
            // Rows 1..=3 (`hi == 0, lo in 1..4`) then rows 4..=15 (`hi in 1..4`).
            for idx in 1..16usize {
                let h = veorq_u64(h_lo[idx & 3], h_hi[idx >> 2]);
                vst1q_u64(dst.cast::<u64>(), h);
                vst1q_u64(dst.add(1).cast::<u64>(), veorq_u64(l1, h));
                vst1q_u64(dst.add(2).cast::<u64>(), veorq_u64(l2, h));
                vst1q_u64(dst.add(3).cast::<u64>(), veorq_u64(l3, h));
                vst1q_u64(dst.add(4).cast::<u64>(), veorq_u64(l4, h));
                vst1q_u64(dst.add(5).cast::<u64>(), veorq_u64(l5, h));
                vst1q_u64(dst.add(6).cast::<u64>(), veorq_u64(l6, h));
                vst1q_u64(dst.add(7).cast::<u64>(), veorq_u64(l7, h));
                vst1q_u64(dst.add(8).cast::<u64>(), veorq_u64(l8, h));
                vst1q_u64(dst.add(9).cast::<u64>(), veorq_u64(l9, h));
                vst1q_u64(dst.add(10).cast::<u64>(), veorq_u64(l10, h));
                vst1q_u64(dst.add(11).cast::<u64>(), veorq_u64(l11, h));
                vst1q_u64(dst.add(12).cast::<u64>(), veorq_u64(l12, h));
                vst1q_u64(dst.add(13).cast::<u64>(), veorq_u64(l13, h));
                vst1q_u64(dst.add(14).cast::<u64>(), veorq_u64(l14, h));
                vst1q_u64(dst.add(15).cast::<u64>(), veorq_u64(l15, h));
                dst = dst.add(16);
            }
        }
    }
}

pub(crate) fn compose_fold_byte_table_into(e_hi: F128, base: &[F128], out: &mut [F128]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
    if compose_x_ladder_enabled()
        && rs_dual_eor3_enabled()
        && super::ligerito::pcs_slice3_enabled()
        && compose_nibble_join_enabled()
        && pcs_compose_fused_enabled()
    {
        if rs_unscaled_enabled() {
            compose_fold_byte_table_fused::<true>(e_hi, base, out);
        } else {
            compose_fold_byte_table_fused::<false>(e_hi, base, out);
        }
        return;
    }
    compose_fold_byte_table_into_mode(e_hi, base, out, compose_x_ladder_enabled());
}

fn compose_fold_byte_table_into_mode(e_hi: F128, base: &[F128], out: &mut [F128], x_ladder: bool) {
    debug_assert_eq!(base.len(), FOLD_TABLE_LEN);
    debug_assert_eq!(out.len(), FOLD_TABLE_LEN);
    let mut g = [F128::ZERO; 128];
    if x_ladder {
        // Generators g_b = L(x^b · e_hi) over the single-bit basis elements
        // x^b (bit b of the lo:hi u128 = polynomial-basis coordinate b,
        // matching fold_one_slot's byte decomposition). Each next product is
        // obtained by multiplying the previous one by x via one exact
        // shift-and-fold.
        #[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
        if rs_dual_eor3_enabled() {
            let banks = table_bank_ptrs(base);
            // SAFETY: `banks` points to the 16 valid 256-entry banks of `base`.
            if super::ligerito::pcs_slice3_enabled() {
                let mut bp = e_hi;
                unsafe {
                    for pair in g.chunks_exact_mut(2) {
                        let bp0 = bp;
                        let bp1 = mul_by_x(bp0);
                        pair[0] = fold_one_slot_banks(bp0, &banks);
                        pair[1] = fold_one_slot_banks(bp1, &banks);
                        bp = mul_by_x(bp1);
                    }
                }
            } else {
                let mut basis_product = e_hi;
                unsafe {
                    g[0] = fold_one_slot_banks(basis_product, &banks);
                    for gb in &mut g[1..] {
                        basis_product = mul_by_x(basis_product);
                        *gb = fold_one_slot_banks(basis_product, &banks);
                    }
                }
            }
        } else {
            let mut basis_product = e_hi;
            g[0] = fold_one_slot(basis_product, base);
            for gb in &mut g[1..] {
                basis_product = mul_by_x(basis_product);
                *gb = fold_one_slot(basis_product, base);
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "sha3")))]
        {
            let mut basis_product = e_hi;
            g[0] = fold_one_slot(basis_product, base);
            for gb in &mut g[1..] {
                basis_product = mul_by_x(basis_product);
                *gb = fold_one_slot(basis_product, base);
            }
        }
    } else {
        // Strict benchmark rollback: construct every monomial independently,
        // matching the incumbent implementation byte for byte.
        for (b, gb) in g.iter_mut().enumerate() {
            let e_b = if b < 64 {
                F128::new(1u64 << b, 0)
            } else {
                F128::new(0, 1u64 << (b - 64))
            };
            *gb = fold_one_slot(e_b * e_hi, base);
        }
    }
    // Per byte position: subset-sum doubling is the rollback. The default
    // joins two four-bit subset tables and writes all entries directly.
    let nibble_join = compose_nibble_join_enabled();
    for k in 0..FOLD_N_BYTES {
        let t = &mut out[k * FOLD_TABLE_SIZE..(k + 1) * FOLD_TABLE_SIZE];
        if nibble_join {
            fill_composed_byte_bank(&g[k * 8..k * 8 + 8], t);
        } else {
            t[0] = F128::ZERO;
            for (bit, &gv) in g[k * 8..k * 8 + 8].iter().enumerate() {
                let half = 1usize << bit;
                for v in 0..half {
                    t[v + half] = t[v] + gv;
                }
            }
        }
    }
}
/// Encode `x ↦ Σ_d fold_weight[d] · Φ(low_eq[d]·x)` as a byte table,
/// where `base` encodes the γ-baked linear map `Φ`.
fn build_direct_fold_table<const N: usize>(
    low_eq: &[F128; N],
    fold_weight: &[F128; N],
    base: &[F128],
) -> Vec<F128> {
    debug_assert_eq!(base.len(), FOLD_TABLE_LEN);
    let mut out = vec![F128::ZERO; FOLD_TABLE_LEN];
    let mut generators = [F128::ZERO; 128];
    for (bit, generator) in generators.iter_mut().enumerate() {
        let basis = if bit < 64 {
            F128::new(1u64 << bit, 0)
        } else {
            F128::new(0, 1u64 << (bit - 64))
        };
        for d in 0..N {
            *generator += fold_weight[d] * fold_one_slot(basis * low_eq[d], base);
        }
    }
    for byte in 0..FOLD_N_BYTES {
        let table = &mut out[byte * FOLD_TABLE_SIZE..(byte + 1) * FOLD_TABLE_SIZE];
        table[0] = F128::ZERO;
        for (bit, &generator) in generators[byte * 8..byte * 8 + 8].iter().enumerate() {
            let half = 1usize << bit;
            for value in 0..half {
                table[value + half] = table[value] + generator;
            }
        }
    }
    out
}

pub(crate) fn build_direct_fold2_table(
    low_eq: &[F128; 4],
    fold_weight: &[F128; 4],
    base: &[F128],
) -> Vec<F128> {
    build_direct_fold_table(low_eq, fold_weight, base)
}

pub(crate) fn build_direct_fold4_table(
    low_eq: &[F128; 16],
    fold_weight: &[F128; 16],
    base: &[F128],
) -> Vec<F128> {
    build_direct_fold_table(low_eq, fold_weight, base)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_direct_fold8_table(
    low_eq: &[F128; 64],
    fold_weight: &[F128; 64],
    base: &[F128],
) -> Vec<F128> {
    build_direct_fold_table(low_eq, fold_weight, base)
}

/// Encode the same direct-fold8 map as [`build_direct_fold8_table`] from the
/// generators built for the sixty-four-bank factor state.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_direct_fold8_table_from_w_prime(
    w_prime: &[F128],
    fold_weight: &[F128; 64],
) -> Vec<F128> {
    const N_BITS: usize = 1 << LOG_PACKING;
    assert_eq!(w_prime.len(), 64 * N_BITS);

    let mut generators = [F128::ZERO; N_BITS];
    for (row, &weight) in w_prime.chunks_exact(N_BITS).zip(fold_weight) {
        for (generator, &value) in generators.iter_mut().zip(row) {
            *generator += weight * value;
        }
    }

    build_direct_fold8_table_from_generators(&generators)
}

/// Encode a direct-fold byte map from its 128 polynomial-basis generators.
/// The stateful fold8 path obtains exactly this vector after binding its six
/// retained bank coordinates.
pub(crate) fn build_direct_fold8_table_from_generators(generators: &[F128]) -> Vec<F128> {
    assert_eq!(generators.len(), 1 << LOG_PACKING);

    let mut out = crate::alloc_uninit_f128_vec(FOLD_TABLE_LEN);
    let nibble_join = compose_nibble_join_enabled() && rs_dual_eor3_enabled();
    for byte in 0..FOLD_N_BYTES {
        let table = &mut out[byte * FOLD_TABLE_SIZE..(byte + 1) * FOLD_TABLE_SIZE];
        if nibble_join {
            fill_composed_byte_bank(&generators[byte * 8..byte * 8 + 8], table);
        } else {
            table[0] = F128::ZERO;
            for (bit, &generator) in generators[byte * 8..byte * 8 + 8].iter().enumerate() {
                let half = 1usize << bit;
                for value in 0..half {
                    table[value + half] = table[value] + generator;
                }
            }
        }
    }
    out
}

/// Per-output-index value of a [`RsEqInd::DeferredDense`] fold (the value the
/// materialized `fold_b128_elems_split` would store at position `j`):
/// `fold_one_slot(eq_lo[j & (B−1)] · eq_hi[j >> log2 B], table)`, `B = eq_lo.len()`.
#[inline(always)]
pub(crate) fn deferred_dense_value(
    eq_lo: &[F128],
    eq_hi: &[F128],
    table: &[F128],
    log_b: usize,
    j: usize,
) -> F128 {
    let mask = (1usize << log_b) - 1;
    fold_one_slot(eq_lo[j & mask] * eq_hi[j >> log_b], table)
}

pub fn fold_b128_elems_split(eq_lo: &[F128], eq_hi: &[F128], eq_r_dprime: &[F128]) -> Vec<F128> {
    let tables = build_fold_byte_table(eq_r_dprime);
    fold_b128_from_table(eq_lo, eq_hi, &tables)
}

/// Materialize a split-tensor fold from a prebuilt byte `tables`
/// (`build_fold_byte_table` output). Block-parallel over `eq_hi`: each rayon
/// task sweeps one `e_hi` over all of `eq_lo` (so `e_hi` is hoisted once per
/// block). Used to un-defer a [`RsEqInd::DeferredDense`] in the pcs combine's
/// general (mixed/sparse/packed-direct) fallback path.
pub(crate) fn fold_b128_from_table(eq_lo: &[F128], eq_hi: &[F128], tables: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;
    let b = eq_lo.len();
    // Each slot is written exactly once (`*slot = acc`) before any read.
    let mut out = crate::scratch::take_f128(b * eq_hi.len());
    out.par_chunks_mut(b)
        .zip(eq_hi.par_iter())
        .for_each(|(out_block, &e_hi)| {
            for (i_lo, slot) in out_block.iter_mut().enumerate() {
                *slot = fold_one_slot(eq_lo[i_lo] * e_hi, tables);
            }
        });
    out
}

// ---------------------------------------------------------------------------
// Sparse-tensor fast path.
//
// When the suffix `x_outer[1..]` has `k` coords exactly equal to `F128::ZERO`
// (as is the case for the hash-chain ẑ-opening, whose `x_inner_rest` is padded
// with trailing zeros), `build_eq` zeros out half the table per zero coord —
// so `1 − 2^{-k}` of the suffix tensor is zero and contributes nothing to
// `s_hat_v` (in `fold_1b_rows`) or `rs_eq_ind` (in `fold_b128_elems`). The
// sparse kernels touch only the `2^{-k}` support and produce byte-identical
// outputs to the dense kernels.
//
// Claims with fewer than `SPARSE_ZERO_THRESHOLD` zero coords stay on the dense
// (MFR / 8-wide) path; the crossover threshold of 3 is conservative — at 3
// zeros the support is 1/8 of the suffix length, plenty to amortize the
// sparse fold's per-entry overhead.
// ---------------------------------------------------------------------------

/// Minimum number of exactly-zero suffix coords for a claim to be routed
/// through the sparse kernels instead of the dense MFR fold.
const SPARSE_ZERO_THRESHOLD: usize = 3;

/// Sparse representation of `build_eq(coords)` when `coords` contains exact
/// `F128::ZERO` entries: stores values at the compact (live) tensor positions
/// and a `live_positions` table that maps compact bit `j` → original coord
/// position. Avoids materializing the scattered `(full_idx, val)` pairs —
/// consumers compute the scattered idx on-the-fly via [`Self::scatter_idx`]
/// (a bit-deposit / pdep operation) at the point of use.
#[derive(Clone, Debug)]
pub struct SparseEqTensor {
    /// `build_eq(live_coords)` — length `2^live_positions.len()`.
    pub live_tensor: Vec<F128>,
    /// Original-coord positions of each live coord, ascending. So compact bit
    /// `j` of an enumeration index maps to bit `live_positions[j]` of the full
    /// scattered index.
    pub live_positions: Vec<usize>,
}

impl SparseEqTensor {
    /// Compact-to-scattered index translation: deposit the live bits of `c`
    /// into the original-coord positions. Inline so consumers' hot loops fuse
    /// this with their own per-entry work.
    ///
    /// (Tried backing this with per-byte 256-entry LUTs to reduce the
    /// 19-iteration loop to 3 LUT reads + ORs at chain scale. Measured wash
    /// on the keccak chain m=30 bench — LLVM auto-pipelines the iterative
    /// bit-deposit so aggressively that the per-entry scatter is already at
    /// the noise floor.)
    #[inline(always)]
    pub fn scatter_idx(&self, c: usize) -> usize {
        let mut full = 0usize;
        for (j, &pos) in self.live_positions.iter().enumerate() {
            full |= ((c >> j) & 1) << pos;
        }
        full
    }

    /// Materialize the scattered `(idx, val)` pairs. Test-oracle / external
    /// consumers that genuinely need the materialized form should call this;
    /// the prover hot path leaves the entries deferred via `scatter_idx`.
    pub fn materialize(&self) -> Vec<(usize, F128)> {
        self.live_tensor
            .iter()
            .enumerate()
            .map(|(c, &v)| (self.scatter_idx(c), v))
            .collect()
    }

    /// Number of scattered entries.
    pub fn len(&self) -> usize {
        self.live_tensor.len()
    }

    pub fn is_empty(&self) -> bool {
        self.live_tensor.is_empty()
    }
}

/// Build the sparse `build_eq(coords)` representation, skipping the zero-coord
/// halvings. The output's `live_tensor` is the `build_eq` table over only the
/// nonzero coords (length `2^live_count`); the scattered (full) index for
/// compact entry `c` is reconstructed lazily via [`SparseEqTensor::scatter_idx`].
///
/// O(2^live_count) time and memory, vs the dense `build_eq`'s `O(2^coords.len())`.
pub fn build_eq_sparse(coords: &[F128]) -> SparseEqTensor {
    let live_positions: Vec<usize> = coords
        .iter()
        .enumerate()
        .filter_map(|(i, &c)| if c == F128::ZERO { None } else { Some(i) })
        .collect();
    let live_coords: Vec<F128> = live_positions.iter().map(|&i| coords[i]).collect();
    // Sequential build_eq. `build_eq_parallel` *does* save ~0.4 ms on the build
    // itself at 19 live coords, but the downstream `fold_1b_rows_sparse` /
    // `fold_b128_elems_sparse_pairs` then pay cross-core L2/L3 traffic to
    // consume a tensor that was distributed across worker caches — net wash to
    // slight loss at the ring_switch level. Keep the tensor cache-local here.
    let live_tensor = build_eq(&live_coords);
    SparseEqTensor {
        live_tensor,
        live_positions,
    }
}

/// Sparse counterpart of one column of [`fold_1b_rows_multi`]: scans only the
/// nonzero entries of the suffix tensor. Iterates compact (live-only) tensor
/// indices and computes the scattered `packed_witness` index inline via
/// [`SparseEqTensor::scatter_idx`] — avoids materializing the scattered
/// `(idx, val)` pairs upfront.
///
/// Produces the same 128-entry `s_hat_v` as
/// `fold_1b_rows_naive(packed_witness, build_eq(coords))`, since `build_eq`'s
/// zero-coord halvings would otherwise contribute zero to every accumulator.
pub fn fold_1b_rows_sparse(packed_witness: &[F128], eq: &SparseEqTensor) -> Vec<F128> {
    // Tried: MFR fast path via `fold_1b_rows_sparse_mfr_block4` for the chain's
    // block-of-4 / stride-128 support pattern. **Measured a regression on
    // blake3 m=29** (~2.5 ms slower at chain proof level) and roughly break-
    // even on keccak. The subset-sum + transpose overhead doesn't amortize
    // over only 4 entries per group when packed_witness reads are scattered
    // (stride 128 = 2 KB jumps defeat the prefetcher). Kept the MFR helper +
    // detector in this module — they may be useful for future protocols with
    // a larger block_size (≥ 16) — but the dispatch is reverted to scalar.
    fold_1b_rows_sparse_scalar(packed_witness, eq)
}

/// Scalar bit-scan fallback for `fold_1b_rows_sparse`. One bit-scan per support
/// entry — used when the support's index pattern isn't a uniform stride-block.
fn fold_1b_rows_sparse_scalar(packed_witness: &[F128], eq: &SparseEqTensor) -> Vec<F128> {
    use rayon::prelude::*;
    let n = 1 << LOG_PACKING;
    let zero_acc = || vec![F128::ZERO; n];

    eq.live_tensor
        .par_iter()
        .enumerate()
        .fold(zero_acc, |mut acc, (c, &val)| {
            // Scatter compact c → original index via the per-byte LUT (inlined).
            let idx = eq.scatter_idx(c);
            let elem = packed_witness[idx];
            let mut lo = elem.lo;
            while lo != 0 {
                let r = lo.trailing_zeros() as usize;
                acc[r] += val;
                lo &= lo - 1;
            }
            let mut hi = elem.hi;
            while hi != 0 {
                let r = hi.trailing_zeros() as usize;
                acc[64 | r] += val;
                hi &= hi - 1;
            }
            acc
        })
        .reduce(zero_acc, |mut a, b| {
            for r in 0..n {
                a[r] += b[r];
            }
            a
        })
}

/// Detect the regular block-of-N + stride pattern in a sparse support. Returns
/// `Some((block_size, stride))` if `support` has indices `g * stride + k` for
/// `g ∈ 0..num_groups, k ∈ 0..block_size` (ascending). Returns `None` otherwise
/// or when the support is too small to detect meaningfully.
///
/// For the hash-chain claim (zeros at suffix positions `region_log−k_skip+1`
/// through `k_log−k_skip−1`), the pattern is `block_size = 2^low_live_count`
/// (low live bits below the zero run) and `stride = 2^(zero_run_end+1)`.
///
/// Currently unused — see comment in [`fold_1b_rows_sparse`] for the MFR
/// regression rationale. Kept for future protocols with larger block sizes.
#[allow(dead_code)]
fn detect_block_stride(support: &[(usize, F128)]) -> Option<(usize, usize)> {
    if support.len() < 8 {
        return None;
    }
    // Block runs from index 0; count the contiguous prefix.
    if support[0].0 != 0 {
        return None;
    }
    let mut block_size = 1usize;
    while block_size < support.len() && support[block_size].0 == block_size {
        block_size += 1;
    }
    if block_size >= support.len() || !support.len().is_multiple_of(block_size) {
        return None;
    }
    let stride = support[block_size].0;
    if stride < block_size || !stride.is_power_of_two() {
        return None;
    }
    // Validate every group has the same shape.
    let num_groups = support.len() / block_size;
    for g in 0..num_groups {
        let base = g * stride;
        for k in 0..block_size {
            if support[g * block_size + k].0 != base + k {
                return None;
            }
        }
    }
    Some((block_size, stride))
}

/// MFR sparse fold for `block_size = 4` + arbitrary power-of-two stride.
/// Equivalent output to [`fold_1b_rows_sparse_scalar`] but uses the same
/// subset-sum / transpose machinery as [`fold_1b_rows_1way_mfr`], skipping the
/// zero entries between groups. Throughput per group is identical to the dense
/// 4-wide MFR kernel.
///
/// Currently unused — measured slower than scalar bit-scan for the chain
/// claim's 4-entries-per-group pattern (subset-sum table overhead doesn't
/// amortize over only 4 entries when packed_witness reads are scattered).
/// Kept for reference / future protocols with larger block sizes.
#[allow(dead_code)]
fn fold_1b_rows_sparse_mfr_block4(
    packed_witness: &[F128],
    support: &[(usize, F128)],
    stride: usize,
) -> Vec<F128> {
    use rayon::prelude::*;
    let n = 1 << LOG_PACKING;
    debug_assert!(support.len().is_multiple_of(4));
    let num_groups = support.len() / 4;

    (0..num_groups)
        .into_par_iter()
        .fold(
            || vec![F128::ZERO; n],
            |mut acc, g| {
                let base = g * stride;
                let m0 = packed_witness[base];
                let m1 = packed_witness[base + 1];
                let m2 = packed_witness[base + 2];
                let m3 = packed_witness[base + 3];
                let v: [F128; 4] = [
                    support[g * 4].1,
                    support[g * 4 + 1].1,
                    support[g * 4 + 2].1,
                    support[g * 4 + 3].1,
                ];
                let lookup = subset_sums_4(v);

                let m_bytes: [[u8; 16]; 4] = [
                    {
                        let mut b = [0u8; 16];
                        b[..8].copy_from_slice(&m0.lo.to_le_bytes());
                        b[8..].copy_from_slice(&m0.hi.to_le_bytes());
                        b
                    },
                    {
                        let mut b = [0u8; 16];
                        b[..8].copy_from_slice(&m1.lo.to_le_bytes());
                        b[8..].copy_from_slice(&m1.hi.to_le_bytes());
                        b
                    },
                    {
                        let mut b = [0u8; 16];
                        b[..8].copy_from_slice(&m2.lo.to_le_bytes());
                        b[8..].copy_from_slice(&m2.hi.to_le_bytes());
                        b
                    },
                    {
                        let mut b = [0u8; 16];
                        b[..8].copy_from_slice(&m3.lo.to_le_bytes());
                        b[8..].copy_from_slice(&m3.hi.to_le_bytes());
                        b
                    },
                ];

                for r_byte in 0..16 {
                    let combined: u64 = (m_bytes[0][r_byte] as u64)
                        | ((m_bytes[1][r_byte] as u64) << 8)
                        | ((m_bytes[2][r_byte] as u64) << 16)
                        | ((m_bytes[3][r_byte] as u64) << 24);
                    let transposed = transpose_8x8_bits(combined);
                    let tb = transposed.to_le_bytes();
                    let b = r_byte * 8;
                    acc[b] += lookup[(tb[0] & 0x0F) as usize];
                    acc[b + 1] += lookup[(tb[1] & 0x0F) as usize];
                    acc[b + 2] += lookup[(tb[2] & 0x0F) as usize];
                    acc[b + 3] += lookup[(tb[3] & 0x0F) as usize];
                    acc[b + 4] += lookup[(tb[4] & 0x0F) as usize];
                    acc[b + 5] += lookup[(tb[5] & 0x0F) as usize];
                    acc[b + 6] += lookup[(tb[6] & 0x0F) as usize];
                    acc[b + 7] += lookup[(tb[7] & 0x0F) as usize];
                }
                acc
            },
        )
        .reduce(
            || vec![F128::ZERO; n],
            |mut a, b| {
                for r in 0..n {
                    a[r] += b[r];
                }
                a
            },
        )
}

/// Sparse counterpart of [`fold_b128_elems`] returning **sparse pairs** instead
/// of a dense vector — skips the O(L) zero-init / scatter entirely. Each pair
/// `(idx, value)` has the same per-element bit-scan over `eq_r_dprime` as the
/// dense kernel computed at that index; positions absent from the output are
/// implicitly `F128::ZERO`. Consumers must handle the sparse representation
/// (see [`RsEqInd::Sparse`]).
///
/// Iterates compact tensor positions and scatters the index inline only at
/// emission — avoids materializing the scattered `(idx, val)` pairs upfront.
pub fn fold_b128_elems_sparse_pairs(
    eq: &SparseEqTensor,
    eq_r_dprime: &[F128],
) -> Vec<(usize, F128)> {
    use rayon::prelude::*;
    assert_eq!(eq_r_dprime.len(), 1 << LOG_PACKING);
    eq.live_tensor
        .par_iter()
        .enumerate()
        .map(|(c, &tensor_val)| {
            let mut acc = F128::ZERO;
            let mut lo = tensor_val.lo;
            while lo != 0 {
                let b = lo.trailing_zeros() as usize;
                acc += eq_r_dprime[b];
                lo &= lo - 1;
            }
            let mut hi = tensor_val.hi;
            while hi != 0 {
                let b = hi.trailing_zeros() as usize;
                acc += eq_r_dprime[64 | b];
                hi &= hi - 1;
            }
            // Scatter compact c → original index via per-byte LUT (inlined).
            (eq.scatter_idx(c), acc)
        })
        .collect()
}

/// Dense-output sparse fold — kept for tests/oracles. Returns a length-`len`
/// `Vec<F128>` that is zero outside the support. Prefer
/// [`fold_b128_elems_sparse_pairs`] in the prover hot path.
pub fn fold_b128_elems_sparse(len: usize, eq: &SparseEqTensor, eq_r_dprime: &[F128]) -> Vec<F128> {
    let pairs = fold_b128_elems_sparse_pairs(eq, eq_r_dprime);
    let mut out = vec![F128::ZERO; len];
    for (idx, val) in pairs {
        out[idx] = val;
    }
    out
}

// ---------------------------------------------------------------------------
// Prover / verifier of the ring-switching reduction.
// ---------------------------------------------------------------------------

/// The prover message: the 128 slice-MLEs at the suffix point.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RingSwitchProof {
    pub s_hat_v: Vec<F128>,
}

/// What both prover and verifier compute as a result of the reduction:
/// the transparent multilinear and the BaseFold sumcheck target.
#[derive(Clone, Debug)]
pub struct RingSwitchOutput {
    pub rs_eq_ind: Vec<F128>,
    pub sumcheck_claim: F128,
}
/// Dense ingredients retained only for the ranked AB direct-fold2 path.
/// The table and all products already include this claim's ring-switch γ.
#[derive(Clone, Debug)]
pub(crate) struct DirectFold2Factors {
    pub(crate) eq_lo: Vec<F128>,
    pub(crate) eq_hi: Vec<F128>,
    pub(crate) low_eq: [F128; 4],
    pub(crate) table: Vec<F128>,
    /// `H[e,d] = Σ_h f[4h+e] B_k[4h+d]`.
    pub(crate) products: [F128; 16],
}

/// Sixteen-bank sufficient statistic for the experimental direct-fold4
/// opening. All fields already include this claim's ring-switch gamma. The
/// bank index is `e_small + 4 * q`, matching the retained-coordinate producer
/// and the little-endian order of `build_eq(suffix[..4])`.
#[derive(Clone, Debug)]
pub(crate) struct DirectFold4Factors {
    pub(crate) eq_lo: Vec<F128>,
    pub(crate) eq_hi: Vec<F128>,
    pub(crate) low_eq: [F128; 16],
    pub(crate) table: Vec<F128>,
    /// `H[e,d] = Σ_h f[16h+e] B_k[16h+d]`.
    pub(crate) products: [F128; 256],
}

/// Sixty-four-bank sufficient statistic for the direct-fold8 opening. All
/// fields already include this claim's ring-switch gamma. The bank index is
/// the little-endian six-bit retained coordinate, matching
/// `build_eq(suffix[..6])` and the retained-coordinate C producer.
#[derive(Clone, Debug)]
pub(crate) struct DirectFold8Factors {
    pub(crate) eq_lo: Vec<F128>,
    pub(crate) eq_hi: Vec<F128>,
    /// `A[b,e] = transpose(s_hat_v_fold8[e])[b]`. The physical bit-major
    /// layout makes adjacent retained-coordinate banks adjacent in memory, so
    /// the ordinary pair-fold kernels can bind one coordinate in place.
    pub(crate) a_state: Vec<F128>,
    /// `W[b,d] = Φ(low_eq[d]·x^b)`, in the same bit-major layout. After
    /// six state folds its sole bank is the final byte-map generator vector.
    pub(crate) w_state: Vec<F128>,
    /// Round-zero contribution, cached while both factor states are still
    /// local to the parallel ring-switch tail that constructed them.
    pub(crate) round0: (F128, F128),
}

/// Per-claim output of [`prove_batched`]. Mirrors [`RingSwitchOutput`] but lets
/// the prover skip the dense `2^(m-7)` `rs_eq_ind` allocation for claims whose
/// suffix tensor is sparse (e.g. the hash-chain claim). Verifier-side
/// (`ring_switch::verify` + `pcs::verify_opening_batch`) still consumes the
/// dense [`RingSwitchOutput`].
#[derive(Clone, Debug)]
pub struct RingSwitchBatchOutput {
    /// For dense claims this is `γ_k · B_k` — γ is baked into the byte
    /// table during the fold inside `prove_batched_padded_with_precomputed`,
    /// so pcs's combine just adds it without per-slot γ-mul. For sparse
    /// claims `γ_k · entries` are baked similarly.
    pub rs_eq_ind: RsEqInd,
    pub sumcheck_claim: F128,
    pub(crate) direct_fold2: Option<DirectFold2Factors>,
    /// Off-by-default direct-fold4 consumer seam. Populated only when intake
    /// supplies an honest sixteen-bank precompute.
    pub(crate) direct_fold4: Option<DirectFold4Factors>,
    /// Direct-fold8 consumer seam. Populated only when intake supplies an
    /// honest sixty-four-bank precompute.
    pub(crate) direct_fold8: Option<DirectFold8Factors>,
    /// Ranked deferred-C: the ordinary claim's direct-fold2 factor bundle
    /// (same shape as [`DirectFold2Factors`] but `products` zeroed — C's
    /// round-0/1 message contribution comes from pcs's combine sweep, not
    /// from `messages_from_direct_products`). Lets pcs skip materializing
    /// `b_combined` and fold C 4:1 directly at materialize time.
    pub(crate) deferred_c_fold2: Option<DirectFold2Factors>,
}

/// Sparse-or-dense representation of `rs_eq_ind`. All variants here have γ_k
/// pre-multiplied in (see `RingSwitchBatchOutput`).
#[derive(Clone, Debug)]
pub enum RsEqInd {
    Dense(Vec<F128>),
    /// Deferred dense: the `γ_k·B_k` buffer is **not** materialized. Instead the
    /// fold ingredients (`build_eq_split` factors + the γ-baked byte table) are
    /// carried so pcs's combine can fold each slot on the fly and accumulate it
    /// straight into `b_combined` — avoiding a 2^(m-7) materialize + readback
    /// per claim. `value(j) = deferred_dense_value(eq_lo, eq_hi, table, log2(B), j)`,
    /// `B = eq_lo.len()`; byte-identical to `Dense(fold_b128_elems_split(..))`.
    DeferredDense {
        eq_lo: Vec<F128>,
        eq_hi: Vec<F128>,
        table: Vec<F128>,
    },
    Sparse {
        len: usize,
        entries: Vec<(usize, F128)>,
    },
    Elided { len: usize },
}

/// Whether a caller-proved dead deferred basis may skip its factor build.
/// Read once per process and outside every fold loop.
#[inline]
fn rs_fold8_par_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("FLOCK_NO_OP_RS_PAR").map_or(true, |v| v != "1"));
    *ON
}

/// `FLOCK_NO_RS_FOLD8_DIRECT_STATE=1` restores the collect-then-scatter build
/// of the direct-fold8 `a_state` / `w_state` factor tables.
fn rs_fold8_direct_state_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("FLOCK_NO_RS_FOLD8_DIRECT_STATE").map_or(true, |v| v != "1")
    });
    *ON
}

fn rs_elide_dead_basis_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("FLOCK_NO_RS_ELIDE_DEAD_BASIS").is_none());
    *ON
}

impl RsEqInd {
    /// Logical length of the underlying vector.
    pub fn len(&self) -> usize {
        match self {
            Self::Dense(v) => v.len(),
            Self::DeferredDense { eq_lo, eq_hi, .. } => eq_lo.len() * eq_hi.len(),
            Self::Sparse { len, .. } => *len,
            Self::Elided { len } => *len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Accumulate `gamma * self[j]` into `out[j]` for all `j`. Sparse variants
    /// touch only their support; dense variants iterate `out` in lockstep.
    pub fn add_scaled_into(&self, gamma: F128, out: &mut [F128]) {
        debug_assert_eq!(out.len(), self.len());
        match self {
            Self::Dense(v) => {
                for (o, &x) in out.iter_mut().zip(v.iter()) {
                    *o += gamma * x;
                }
            }
            Self::DeferredDense {
                eq_lo,
                eq_hi,
                table,
            } => {
                let log_b = eq_lo.len().trailing_zeros() as usize;
                for (j, o) in out.iter_mut().enumerate() {
                    *o += gamma * deferred_dense_value(eq_lo, eq_hi, table, log_b, j);
                }
            }
            Self::Sparse { entries, .. } => {
                for &(idx, val) in entries {
                    out[idx] += gamma * val;
                }
            }
            Self::Elided { .. } => unreachable!("elided rs_eq_ind cannot be accumulated"),
        }
    }

    /// Materialize the dense view. O(L) regardless of variant; use sparingly.
    pub fn to_dense(&self) -> Vec<F128> {
        match self {
            Self::Dense(v) => v.clone(),
            Self::DeferredDense {
                eq_lo,
                eq_hi,
                table,
            } => {
                let log_b = eq_lo.len().trailing_zeros() as usize;
                let l = eq_lo.len() * eq_hi.len();
                (0..l)
                    .map(|j| deferred_dense_value(eq_lo, eq_hi, table, log_b, j))
                    .collect()
            }
            Self::Sparse { len, entries } => {
                let mut out = vec![F128::ZERO; *len];
                for &(idx, val) in entries {
                    out[idx] = val;
                }
                out
            }
            Self::Elided { .. } => unreachable!("elided rs_eq_ind cannot be materialized"),
        }
    }

    /// Consume into a dense `Vec<F128>`. Returns the inner vector directly when
    /// already `Dense` (no copy).
    pub fn into_dense(self) -> Vec<F128> {
        match self {
            Self::Dense(v) => v,
            Self::DeferredDense { .. } => self.to_dense(),
            Self::Sparse { len, entries } => {
                let mut out = vec![F128::ZERO; len];
                for (idx, val) in entries {
                    out[idx] = val;
                }
                out
            }
            Self::Elided { .. } => unreachable!("elided rs_eq_ind cannot be materialized"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    ClaimMismatch,
}

/// Prover side of the ring-switching reduction.
///
/// Inputs:
/// - `packed_witness` (length `2^L`, L = m − 7), the F_{2^128}-packed witness.
/// - `x_outer` (length m − 6), the multilinear coords from the zerocheck.
/// - `challenger` for sampling row-batching `r''`.
///
/// Output: the proof message `s_hat_v` (128 F_{2^128} values to send) plus the
/// BaseFold inputs `(rs_eq_ind, sumcheck_claim)`.
pub fn prove<Ch: Challenger>(
    packed_witness: &[F128],
    x_outer: &[F128],
    challenger: &mut Ch,
) -> (RingSwitchProof, RingSwitchOutput) {
    assert!(
        !x_outer.is_empty(),
        "x_outer must contain at least 1 coord (the 7th-bit factor)"
    );
    let l = packed_witness.len();
    assert_eq!(l, 1 << (x_outer.len() - 1).saturating_add(0)); // sanity (placeholder)
    // Actually: packed_witness.len() = 2^L where L = m - 7. And x_outer.len() = m - 6.
    // So packed_witness.len() = 2^(x_outer.len() - 1). Enforce that.
    assert_eq!(l, 1 << (x_outer.len() - 1));

    let trace = crate::env_once_sweep!(std::env::var("PCS_TRACE").is_ok());

    challenger.observe_label(b"flock-ring-switch-v0");

    // Suffix is x_outer[1..] (length m-7); first coord becomes the 7th-bit factor.
    let suffix = &x_outer[1..];
    let t = std::time::Instant::now();
    let suffix_tensor = build_eq_parallel(suffix);
    if trace {
        eprintln!(
            "    [rs::prove] build_eq(suffix L={}): {:6.2} ms",
            suffix.len(),
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    debug_assert_eq!(suffix_tensor.len(), l);

    // Compute and send s_hat_v.
    let t = std::time::Instant::now();
    let s_hat_v = fold_1b_rows_naive(packed_witness, &suffix_tensor);
    if trace {
        eprintln!(
            "    [rs::prove] fold_1b_rows:          {:6.2} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    challenger.observe_f128_slice(&s_hat_v);

    // Sample row-batching r''.
    let r_dprime = challenger.sample_f128_vec(LOG_PACKING);
    let eq_r_dprime = build_eq(&r_dprime);

    // Compute BaseFold target: T = ⟨transpose(s_hat_v), eq(r'')⟩.
    let s_hat_u = tensor_algebra_transpose(&s_hat_v);
    let sumcheck_claim = inner_product(&s_hat_u, &eq_r_dprime);

    // Compute transparent multilinear rs_eq_ind.
    let t = std::time::Instant::now();
    let rs_eq_ind = fold_b128_elems(&suffix_tensor, &eq_r_dprime);
    if trace {
        eprintln!(
            "    [rs::prove] fold_b128_elems:       {:6.2} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
    }

    (
        RingSwitchProof { s_hat_v },
        RingSwitchOutput {
            rs_eq_ind,
            sumcheck_claim,
        },
    )
}

/// Batched prover: produce ring-switching proofs for `x_outers.len()` opening
/// points in one pass. Shares a single fused `fold_1b_rows` bit-scan over
/// `packed_witness`. Challenger interaction is byte-identical to calling
/// [`prove`] sequentially for each `x_outer`.
pub fn prove_batched<Ch: Challenger>(
    packed_witness: &[F128],
    x_outers: &[&[F128]],
    challenger: &mut Ch,
) -> (Vec<(RingSwitchProof, RingSwitchBatchOutput)>, Vec<F128>) {
    let m = LOG_PACKING + (packed_witness.len().trailing_zeros() as usize);
    prove_batched_padded(packed_witness, x_outers, &PaddingSpec::dense(m), challenger)
}

/// Padding-aware variant of [`prove_batched`]. Threads `padding` into
/// `fold_1b_rows_multi_padded` so dense suffix folds skip chunks that fall
/// entirely in the per-block zero padding.
///
/// Returns `(results, gammas_rs)` — γ_rs is sampled internally after all
/// claims are observed (Schwartz-Zippel-sound), and is **baked into each
/// `RingSwitchBatchOutput::rs_eq_ind`** so the pcs combine doesn't need a
/// per-slot γ-mul. The returned `gammas_rs` is for pcs to compute the
/// γ-weighted `target_combined` (Σ γ_rs[k] · sumcheck_claim_k).
pub fn prove_batched_padded<Ch: Challenger>(
    packed_witness: &[F128],
    x_outers: &[&[F128]],
    padding: &PaddingSpec,
    challenger: &mut Ch,
) -> (Vec<(RingSwitchProof, RingSwitchBatchOutput)>, Vec<F128>) {
    prove_batched_padded_with_precomputed(packed_witness, x_outers, &[], padding, challenger)
}

/// Variant of [`prove_batched_padded`] that accepts an optional precomputed
/// `s_hat_v` per claim. When `precomputed_s_hat_v[i] = Some(v)` for claim `i`,
/// the prover skips that claim's `fold_1b_rows` work and uses `v` directly as
/// `s_hat_v` for the per-opening tail (sumcheck_claim, rs_eq_ind, transcript
/// observe). The eq tensor (`eq_lo`/`eq_hi` or sparse support) is still built
/// because `fold_b128_elems_split` needs it for `rs_eq_ind`.
///
/// Use case: AB-claim opening when lincheck's pre-sumcheck `z_vec` is
/// available — see [`s_hat_v_from_z_vec`] and `prover::open_claims`.
///
/// `precomputed_s_hat_v` must be `&[]` (no precomputes) or have length equal
/// to `x_outers.len()`. Each entry is either the ordinary `2^LOG_PACKING`
/// statistic, four consecutive banks retaining the low two suffix bits, or
/// sixteen consecutive banks retaining the low four suffix bits.
///
/// Output is **byte-identical** to [`prove_batched_padded`] when the precomputed
/// `s_hat_v` is honest (matches what `fold_1b_rows` would produce). Transcript
/// observes the same bytes in the same order.
pub fn prove_batched_padded_with_precomputed<Ch: Challenger>(
    packed_witness: &[F128],
    x_outers: &[&[F128]],
    precomputed_s_hat_v: &[Option<&[F128]>],
    padding: &PaddingSpec,
    challenger: &mut Ch,
) -> (Vec<(RingSwitchProof, RingSwitchBatchOutput)>, Vec<F128>) {
    prove_batched_padded_with_precomputed_elidable(
        packed_witness,
        x_outers,
        precomputed_s_hat_v,
        padding,
        challenger,
        false,
    )
}

/// As [`prove_batched_padded_with_precomputed`], plus the caller's promise
/// about how it will consume the result.
///
/// `basis_elidable` is a capability, not a shape guess: the caller promises
/// that, if every claim carries a direct-fold8 bundle and a deferred-dense
/// `rs_eq_ind`, it will take the direct-fold8 route and never read either
/// equality factor.  This function independently proves that antecedent from
/// its own inputs before eliding any work.  Every miss retains the ordinary
/// factor construction.
///
/// When the contract holds, length-correct zero factors replace the unused
/// `build_eq_split` outputs.  `RsEqInd::len()` therefore remains unchanged;
/// the direct-fold8 consumer filters every claim before any factor value can
/// be observed.  `FLOCK_NO_RS_ELIDE_DEAD_BASIS=1` restores the full build.
pub fn prove_batched_padded_with_precomputed_elidable<Ch: Challenger>(
    packed_witness: &[F128],
    x_outers: &[&[F128]],
    precomputed_s_hat_v: &[Option<&[F128]>],
    padding: &PaddingSpec,
    challenger: &mut Ch,
    basis_elidable: bool,
) -> (Vec<(RingSwitchProof, RingSwitchBatchOutput)>, Vec<F128>) {
    prove_batched_padded_with_owned_canonical_fold8(
        packed_witness, x_outers, precomputed_s_hat_v, &mut [], padding,
        challenger, basis_elidable,
    )
}

/// The trace term of the batched ring switch (`PCS_TRACE` /
/// `FLOCK_OPEN_TIMING`). The process environment does not change during a
/// prove, so the first answer is kept; `FLOCK_NO_LIGERITO_ENV_ONCE` (any
/// value) restores the per-call lookups.
#[inline]
fn batched_open_trace_env() -> bool {
    if crate::pcs::ligerito::ligerito_env_once_enabled() {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("PCS_TRACE").is_ok() || std::env::var_os("FLOCK_OPEN_TIMING").is_some()
        });
        return *ON;
    }
    crate::env_once_sweep!(std::env::var("PCS_TRACE").is_ok()) || std::env::var_os("FLOCK_OPEN_TIMING").is_some()
}

/// The `FLOCK_NO_OPEN_DEFERRED_C` term of the deferred-C precondition, kept
/// the same way.
#[inline]
fn open_deferred_c_env_clear() -> bool {
    if crate::pcs::ligerito::ligerito_env_once_enabled() {
        static CLEAR: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var_os("FLOCK_NO_OPEN_DEFERRED_C").is_none());
        return *CLEAR;
    }
    std::env::var_os("FLOCK_NO_OPEN_DEFERRED_C").is_none()
}

/// Move optional canonical statistics into the proof beside unchanged
/// Fold8 views. Slots use original claim order. A supplied value must equal
/// that claim's Fold8 collapse. Missing or wrong-size hints use the current
/// collapse path; unsupported views leave their hints unused.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_batched_padded_with_owned_canonical_fold8<Ch: Challenger>(
    packed_witness: &[F128],
    x_outers: &[&[F128]],
    precomputed_s_hat_v: &[Option<&[F128]>],
    canonical_fold8: &mut [Option<Vec<F128>>],
    padding: &PaddingSpec,
    challenger: &mut Ch,
    basis_elidable: bool,
) -> (Vec<(RingSwitchProof, RingSwitchBatchOutput)>, Vec<F128>) {
    assert!(!x_outers.is_empty());
    let trace = batched_open_trace_env();
    let n = x_outers.len();
    let l = packed_witness.len();
    for x in x_outers {
        assert!(!x.is_empty());
        assert_eq!(l, 1 << (x.len() - 1));
    }
    assert!(
        precomputed_s_hat_v.is_empty() || precomputed_s_hat_v.len() == n,
        "precomputed_s_hat_v: must be empty or length {n}, got {}",
        precomputed_s_hat_v.len(),
    );
    let n_packed = 1usize << LOG_PACKING;
    for p in precomputed_s_hat_v.iter().flatten() {
        assert!(
            p.len() == n_packed
                || p.len() == 4 * n_packed
                || p.len() == 16 * n_packed
                || p.len() == 64 * n_packed,
            "precomputed_s_hat_v entry must have length 2^LOG_PACKING, 4·2^LOG_PACKING, 16·2^LOG_PACKING, or 64·2^LOG_PACKING"
        );
    }

    // Per-orig-claim "precomputed?" predicate. Empty precomputed slice → all
    // claims need fold (matches the existing behavior bit-for-bit).
    let has_precomputed =
        |orig: usize| -> bool { precomputed_s_hat_v.get(orig).copied().flatten().is_some() };

    // 1. Classify each claim. Claims whose suffix `x_outer[1..]` has at least
    //    `SPARSE_ZERO_THRESHOLD` exactly-zero coords (e.g. the hash-chain
    //    ẑ-claim) skip the dense kernels entirely; the rest fuse through the
    //    existing MFR/8-wide multi-fold. Pulling sparse claims out also
    //    restores k==2 (the MFR fast-path threshold in `fold_1b_rows_multi`)
    //    when there are exactly two dense claims — the common case.
    #[derive(Clone, Copy)]
    enum Kind {
        Dense(usize),
        Sparse(usize),
    }
    let mut kinds: Vec<Kind> = Vec::with_capacity(n);
    let mut dense_suffixes: Vec<&[F128]> = Vec::new();
    let mut sparse_suffixes: Vec<&[F128]> = Vec::new();
    // Map dense/sparse claim index back to the original `x_outers` index — used
    // to look up precomputed slots without recomputing the classification.
    let mut dense_to_orig: Vec<usize> = Vec::new();
    let mut sparse_to_orig: Vec<usize> = Vec::new();
    for (orig, x) in x_outers.iter().enumerate() {
        let suffix = &x[1..];
        let n_zeros = suffix.iter().filter(|&&c| c == F128::ZERO).count();
        if n_zeros >= SPARSE_ZERO_THRESHOLD {
            kinds.push(Kind::Sparse(sparse_suffixes.len()));
            sparse_to_orig.push(orig);
            sparse_suffixes.push(suffix);
        } else {
            kinds.push(Kind::Dense(dense_suffixes.len()));
            dense_to_orig.push(orig);
            dense_suffixes.push(suffix);
        }
    }

    // 2. Build suffix representations. Dense claims use the tensor-split
    //    factorization (two ~2^(n/2) factors instead of the full 2^n tensor)
    //    whenever `len` is a whole number of 16-wide MFR chunks — i.e. all
    //    real workloads. The split keeps `build_eq` off the critical path and
    //    lets the fold skip streaming the multi-MB tensor (see
    //    `fold_1b_rows_split`). Tiny test sizes (len not divisible by 16) fall
    //    back to the materialized tensor + the legacy multi-fold.
    let use_split = l.is_multiple_of(16);
    // Hoisted above the basis build because the elision proof depends on
    // whether any claim still needs the ordinary fold.
    let dense_needs_fold: Vec<usize> = (0..dense_suffixes.len())
        .filter(|&d| !has_precomputed(dense_to_orig[d]))
        .collect();
    let sparse_needs_fold: Vec<usize> = (0..sparse_suffixes.len())
        .filter(|&s| !has_precomputed(sparse_to_orig[s]))
        .collect();
    let all_claims_yield_fold8 = use_split
        && !x_outers.is_empty()
        && kinds.iter().all(|kind| matches!(kind, Kind::Dense(_)))
        && dense_suffixes.iter().all(|suffix| suffix.len() >= 6)
        && (0..n).all(|i| {
            precomputed_s_hat_v
                .get(i)
                .copied()
                .flatten()
                .is_some_and(|precomputed| precomputed.len() == 64 * n_packed)
        });
    let elide_basis = basis_elidable
        && all_claims_yield_fold8
        && dense_needs_fold.is_empty()
        && sparse_needs_fold.is_empty()
        && crate::pcs::ranked_direct_fold8_enabled()
        && rs_elide_dead_basis_enabled();
    let t = std::time::Instant::now();
    let dense_splits: Vec<(Vec<F128>, Vec<F128>)> = if use_split {
        dense_suffixes
            .iter()
            .enumerate()
            .map(|(d, s)| {
                if has_precomputed(dense_to_orig[d]) {
                    (Vec::new(), Vec::new())
                } else {
                    build_eq_split(s, split_n_lo(s.len()))
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    let dense_tensors: Vec<Vec<F128>> = if use_split {
        Vec::new()
    } else {
        dense_suffixes
            .iter()
            .map(|s| build_eq_parallel(s))
            .collect()
    };
    let sparse_supports: Vec<SparseEqTensor> =
        sparse_suffixes.iter().map(|s| build_eq_sparse(s)).collect();
    if trace {
        eprintln!(
            "    [rs::prove_batched] build_eq dense×{} ({}) + sparse×{}: {:6.2} ms",
            dense_suffixes.len(),
            if use_split { "split" } else { "full" },
            sparse_supports.len(),
            t.elapsed().as_secs_f64() * 1e3
        );
    }

    // 3. fold_1b_rows: split inner-then-outer fold per dense claim (or the
    //    legacy fused MFR multi-fold for tiny non-split sizes); per-claim
    //    sparse scan for the rest.
    //
    //    Precomputed claims skip fold_1b_rows entirely — their s_hat_v is
    //    supplied by the caller. dense_s_hat_v/sparse_s_hat_v are still
    //    indexed by classify-time index `d` / `s`; we splice precomputed
    //    values in at those slots and run the kernel only on the others.
    let t = std::time::Instant::now();
    let mut dense_s_hat_v: Vec<Vec<F128>> = vec![Vec::new(); dense_suffixes.len()];
    let mut sparse_s_hat_v: Vec<Vec<F128>> = vec![Vec::new(); sparse_suffixes.len()];
    let mut take_canonical = |orig: usize| {
        if canonical_fold8.len() != n {
            return None;
        }
        canonical_fold8[orig].take().filter(|v| v.len() == n_packed)
    };
    // Fill precomputed slots first.
    for d in 0..dense_suffixes.len() {
        if let Some(p) = precomputed_s_hat_v.get(dense_to_orig[d]).copied().flatten() {
            dense_s_hat_v[d] = if p.len() == 64 * n_packed {
                assert!(
                    dense_suffixes[d].len() >= 6,
                    "sixty-four-bank s_hat_v requires at least six suffix coordinates"
                );
                take_canonical(dense_to_orig[d])
                    .or_else(|| take_collapsed_s_hat_v_fold8(p))
                    .unwrap_or_else(|| collapse_s_hat_v_fold8(p, &dense_suffixes[d][..6]))
            } else if p.len() == 16 * n_packed {
                assert!(
                    dense_suffixes[d].len() >= 4,
                    "sixteen-bank s_hat_v requires at least four suffix coordinates"
                );
                collapse_s_hat_v_fold4(p, &dense_suffixes[d][..4])
            } else if p.len() == 4 * n_packed {
                assert!(
                    dense_suffixes[d].len() >= 2,
                    "four-bank s_hat_v requires at least two suffix coordinates"
                );
                collapse_s_hat_v_quad(p, &dense_suffixes[d][..2])
            } else {
                p.to_vec()
            };
        }
    }
    for s in 0..sparse_suffixes.len() {
        if let Some(p) = precomputed_s_hat_v
            .get(sparse_to_orig[s])
            .copied()
            .flatten()
        {
            sparse_s_hat_v[s] = if p.len() == 64 * n_packed {
                assert!(
                    sparse_suffixes[s].len() >= 6,
                    "sixty-four-bank s_hat_v requires at least six suffix coordinates"
                );
                take_canonical(sparse_to_orig[s])
                    .unwrap_or_else(|| collapse_s_hat_v_fold8(p, &sparse_suffixes[s][..6]))
            } else if p.len() == 16 * n_packed {
                assert!(
                    sparse_suffixes[s].len() >= 4,
                    "sixteen-bank s_hat_v requires at least four suffix coordinates"
                );
                collapse_s_hat_v_fold4(p, &sparse_suffixes[s][..4])
            } else if p.len() == 4 * n_packed {
                assert!(
                    sparse_suffixes[s].len() >= 2,
                    "four-bank s_hat_v requires at least two suffix coordinates"
                );
                collapse_s_hat_v_quad(p, &sparse_suffixes[s][..2])
            } else {
                p.to_vec()
            };
        }
    }
    // Run the kernel only on claims that genuinely need fold_1b_rows.
    if use_split {
        match dense_needs_fold.len() {
            0 => {}
            2 => {
                // K=2 specialization with stack-allocated inner accumulators —
                // one packed_witness streaming pass, shared transposes.
                let d0 = dense_needs_fold[0];
                let d1 = dense_needs_fold[1];
                let (lo0, hi0) = (dense_splits[d0].0.as_slice(), dense_splits[d0].1.as_slice());
                let (lo1, hi1) = (dense_splits[d1].0.as_slice(), dense_splits[d1].1.as_slice());
                let (a, b) = fold_1b_rows_split_2way(packed_witness, lo0, hi0, lo1, hi1, padding);
                dense_s_hat_v[d0] = a;
                dense_s_hat_v[d1] = b;
            }
            _ => {
                for &d in &dense_needs_fold {
                    let (eq_lo, eq_hi) = (&dense_splits[d].0, &dense_splits[d].1);
                    dense_s_hat_v[d] = fold_1b_rows_split(packed_witness, eq_lo, eq_hi, padding);
                }
            }
        }
    } else if !dense_needs_fold.is_empty() {
        let dense_refs: Vec<&[F128]> = dense_needs_fold
            .iter()
            .map(|&d| dense_tensors[d].as_slice())
            .collect();
        let out = fold_1b_rows_multi_padded(packed_witness, &dense_refs, padding);
        for (i, &d) in dense_needs_fold.iter().enumerate() {
            dense_s_hat_v[d] = out[i].clone();
        }
    }
    for &s in &sparse_needs_fold {
        sparse_s_hat_v[s] = fold_1b_rows_sparse(packed_witness, &sparse_supports[s]);
    }
    if trace {
        eprintln!(
            "    [rs::prove_batched] fold_1b_rows dense(k={})+sparse(k={}): {:6.2} ms",
            dense_s_hat_v.len(),
            sparse_s_hat_v.len(),
            t.elapsed().as_secs_f64() * 1e3
        );
    }

    // 4. Per-opening tail. Two phases:
    //    (a) Per claim: observe(label, s_hat_v), sample r''_i, compute
    //        sumcheck_claim. Stash factors needed for fold.
    //    (b) Sample γ_rs after all observations (Schwartz-Zippel-sound).
    //    (c) Per claim: bake γ_k into eq_r_dprime, fold. Output rs_eq_ind
    //        already has γ_k baked in — pcs combine just adds.
    let t = std::time::Instant::now();

    struct ClaimWork<'a> {
        s_hat_v: Vec<F128>,
        s_hat_v_quad: Option<&'a [F128]>,
        s_hat_v_fold4: Option<&'a [F128]>,
        s_hat_v_fold8: Option<&'a [F128]>,
        sumcheck_claim: F128,
        eq_r_dprime: Vec<F128>,
    }
    let mut work: Vec<ClaimWork<'_>> = Vec::with_capacity(n);
    for i in 0..n {
        challenger.observe_label(b"flock-ring-switch-v0");
        let s_hat_v: Vec<F128> = match kinds[i] {
            Kind::Dense(d) => std::mem::take(&mut dense_s_hat_v[d]),
            Kind::Sparse(s) => std::mem::take(&mut sparse_s_hat_v[s]),
        };
        let s_hat_v_quad = precomputed_s_hat_v
            .get(i)
            .copied()
            .flatten()
            .filter(|precomputed| precomputed.len() == 4 * n_packed);
        let s_hat_v_fold4 = precomputed_s_hat_v
            .get(i)
            .copied()
            .flatten()
            .filter(|precomputed| precomputed.len() == 16 * n_packed);
        let s_hat_v_fold8 = precomputed_s_hat_v
            .get(i)
            .copied()
            .flatten()
            .filter(|precomputed| precomputed.len() == 64 * n_packed);
        challenger.observe_f128_slice(&s_hat_v);
        let r_dprime = challenger.sample_f128_vec(LOG_PACKING);
        let eq_r_dprime = build_eq(&r_dprime);

        let mut s_hat_u = [F128::ZERO; 1usize << LOG_PACKING];
        tensor_algebra_transpose_into(&s_hat_v, &mut s_hat_u);
        let sumcheck_claim = inner_product(&s_hat_u, &eq_r_dprime);

        work.push(ClaimWork {
            s_hat_v,
            s_hat_v_quad,
            s_hat_v_fold4,
            s_hat_v_fold8,
            sumcheck_claim,
            eq_r_dprime,
        });
    }

    // γ_rs sampled after all RS observations — sound. Each γ_rs[k] is then
    // baked into eq_r_dprime[k] before building the Φ byte table, so the
    // fold output is γ_k · B_k directly. pcs combine just adds.
    let gammas_rs: Vec<F128> = (0..n).map(|_| challenger.sample_f128()).collect();

    // Deferred-C precondition: the exact ranked open shape — two dense split
    // claims at L = 2^25 where claim 0 is four-bank (AB) and claim 1 is
    // ordinary (C). Anything else keeps the incumbent outputs untouched.
    let has_quad: Vec<bool> = work.iter().map(|w| w.s_hat_v_quad.is_some()).collect();
    let deferred_c_enabled = n == 2
        && l == (1usize << 25)
        && use_split
        && has_quad[0]
        && !has_quad[1]
        && open_deferred_c_env_clear();

    // Per-opening tails are independent once every γ_rs is sampled (the
    // transcript work above is complete), so run the two openings' table and
    // split builds in parallel instead of serially at ~2 active threads.
    // Indexed parallel collect preserves output order — bit-identical.
    let results: Vec<(RingSwitchProof, RingSwitchBatchOutput)> = {
        use rayon::prelude::*;
        work.into_par_iter()
            .zip(gammas_rs.par_iter())
            .enumerate()
            .map(|(i, (mut w, &g))| {
                let scaled_eq_r_dprime: Vec<F128> = {
                    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
                    if super::ligerito::pcs_c2_neon_enabled() {
                        let mut out = crate::alloc_uninit_f128_vec(w.eq_r_dprime.len());
                        crate::field::f128_slice::scale_slice_into(&mut out, &w.eq_r_dprime, g);
                        out
                    } else {
                        w.eq_r_dprime.iter().map(|value| g * *value).collect()
                    }
                    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
                    {
                        w.eq_r_dprime.iter().map(|value| g * *value).collect()
                    }
                };
                let table = build_fold_byte_table(&scaled_eq_r_dprime);
                let direct_fold2 = match (kinds[i], w.s_hat_v_quad.as_deref()) {
                    (Kind::Dense(d), Some(quad)) if use_split && dense_suffixes[d].len() >= 2 => {
                        let suffix = dense_suffixes[d];
                        let low_eq: [F128; 4] = build_eq(&suffix[..2])
                            .try_into()
                            .expect("two-coordinate eq has four entries");
                        let mut products = [F128::ZERO; 16];
                        let mut scaled_bank = [F128::ZERO; 1usize << LOG_PACKING];
                        let mut transposed = [F128::ZERO; 1usize << LOG_PACKING];
                        for e in 0..4 {
                            let bank = &quad[e * n_packed..(e + 1) * n_packed];
                            for d_low in 0..4 {
                                for p in 0..n_packed {
                                    scaled_bank[p] = low_eq[d_low] * bank[p];
                                }
                                tensor_algebra_transpose_into(&scaled_bank, &mut transposed);
                                products[e * 4 + d_low] =
                                    inner_product(&transposed, &scaled_eq_r_dprime);
                            }
                        }
                        let tail = &suffix[2..];
                        let (eq_lo, eq_hi) = build_eq_split(tail, deferred_split_n_lo(tail.len()));
                        Some(DirectFold2Factors {
                            eq_lo,
                            eq_hi,
                            low_eq,
                            table: table.clone(),
                            products,
                        })
                    }
                    _ => None,
                };
                let direct_fold4 = match (kinds[i], w.s_hat_v_fold4.as_deref()) {
                    (Kind::Dense(d), Some(fold4)) if use_split && dense_suffixes[d].len() >= 4 => {
                        let suffix = dense_suffixes[d];
                        let low_eq: [F128; 16] = build_eq(&suffix[..4])
                            .try_into()
                            .expect("four-coordinate eq has sixteen entries");
                        let mut products = [F128::ZERO; 256];
                        let mut scaled_bank = [F128::ZERO; 1usize << LOG_PACKING];
                        let mut transposed = [F128::ZERO; 1usize << LOG_PACKING];
                        for e in 0..16 {
                            let bank = &fold4[e * n_packed..(e + 1) * n_packed];
                            for d_low in 0..16 {
                                for packed in 0..n_packed {
                                    scaled_bank[packed] = low_eq[d_low] * bank[packed];
                                }
                                tensor_algebra_transpose_into(&scaled_bank, &mut transposed);
                                products[e * 16 + d_low] =
                                    inner_product(&transposed, &scaled_eq_r_dprime);
                            }
                        }
                        let tail = &suffix[4..];
                        let (eq_lo, eq_hi) = build_eq_split(tail, deferred_split_n_lo(tail.len()));
                        Some(DirectFold4Factors {
                            eq_lo,
                            eq_hi,
                            low_eq,
                            table: table.clone(),
                            products,
                        })
                    }
                    _ => None,
                };
                let direct_fold8 = match (kinds[i], w.s_hat_v_fold8.take()) {
                    (Kind::Dense(d), Some(fold8)) if use_split && dense_suffixes[d].len() >= 6 => {
                        let suffix = dense_suffixes[d];
                        let low_eq: [F128; 64] = build_eq(&suffix[..6])
                            .try_into()
                            .expect("six-coordinate eq has sixty-four entries");
                        // H[e,d] factors as ⟨A_e,W_d⟩ with
                        // A_e = transpose(bank_e) and
                        // W_d[k] = φ_w(low_eq[d]·e_k). Keep the two factor
                        // families instead of materializing all 4,096 dots: the
                        // first six PCS challenges fold their bank coordinate
                        // online. Store bit-major so adjacent banks are adjacent
                        // for the existing pair-fold kernels.
                        // Compute `a_state` into an uninitialized buffer first,
                        // then reuse the owned `fold8` allocation for `w_state`.
                        let mut a_state = crate::alloc_uninit_f128_vec(64 * n_packed);
                        let mut w_state = crate::alloc_uninit_f128_vec(64 * n_packed);
                        let mut eq_split_early: Option<(Vec<F128>, Vec<F128>)> = None;
                        if rs_fold8_par_enabled() && rs_fold8_direct_state_enabled() {
                            // Same two parallel families as the arm below,
                            // but every task stores its values straight into
                            // their final bit-major slots: no two collected
                            // 64x128 staging vectors, no zero-filled column
                            // arrays, and no second (serial, strided) scatter
                            // pass over both states. Values are identical.
                            use rayon::prelude::*;
                            let a_base = crate::epool::SyncPtr(a_state.as_mut_ptr());
                            let w_base = crate::epool::SyncPtr(w_state.as_mut_ptr());
                            let (fold8, table) = (&fold8, &table);
                            if super::ligerito::pcs_slice7_enabled() {
                                // Balanced 3-way split inside the outer 2-opening par_iter (6 clean
                                // ~14 us tasks total): overlaps `build_eq_split` behind `w_state`
                                // halves (0..32 and 32..64, disjoint 512 B cache-line spans per row)
                                // and eliminates nested par_iter contention across 10+ threads.
                                let tail = &suffix[6..];
                                let run_w_half = |lo: usize, hi: usize| {
                                    #[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
                                    if rs_dual_eor3_enabled()
                                        && super::ligerito::pcs_slice3_enabled()
                                        && n_packed % 2 == 0
                                    {
                                        let banks = table_bank_ptrs(table);
                                        for d_low in lo..hi {
                                            let mut bp = low_eq[d_low];
                                            let mut bit = 0usize;
                                            unsafe {
                                                while bit < n_packed {
                                                    let bp0 = bp;
                                                    let bp1 = mul_by_x(bp0);
                                                    let v0 = fold_one_slot_banks(bp0, &banks);
                                                    let v1 = fold_one_slot_banks(bp1, &banks);
                                                    w_base.ptr().add(bit * 64 + d_low).write(v0);
                                                    w_base.ptr().add((bit + 1) * 64 + d_low).write(v1);
                                                    bp = mul_by_x(bp1);
                                                    bit += 2;
                                                }
                                            }
                                        }
                                        return;
                                    }
                                    for d_low in lo..hi {
                                        let mut basis_product = low_eq[d_low];
                                        unsafe {
                                            w_base.ptr().add(d_low).write(fold_one_slot(basis_product, table));
                                        }
                                        for bit in 1..n_packed {
                                            basis_product = mul_by_x(basis_product);
                                            unsafe {
                                                w_base.ptr().add(bit * 64 + d_low).write(fold_one_slot(basis_product, table));
                                            }
                                        }
                                    }
                                };
                                let (eq_built, _) = rayon::join(
                                    || {
                                        for e in 0..64usize {
                                            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                                            if super::ligerito::pcs_slice3_enabled() {
                                                unsafe {
                                                    tensor_algebra_transpose_into_neon(
                                                        &fold8[e * n_packed..(e + 1) * n_packed],
                                                        a_base.ptr().add(e),
                                                        64,
                                                    );
                                                }
                                                continue;
                                            }
                                            let mut transposed = [F128::ZERO; 1 << LOG_PACKING];
                                            tensor_algebra_transpose_into(
                                                &fold8[e * n_packed..(e + 1) * n_packed],
                                                &mut transposed,
                                            );
                                            for (bit, &value) in transposed.iter().enumerate() {
                                                unsafe { a_base.ptr().add(bit * 64 + e).write(value) };
                                            }
                                        }
                                        build_eq_split(tail, deferred_split_n_lo(tail.len()))
                                    },
                                    || rayon::join(|| run_w_half(0, 32), || run_w_half(32, 64)),
                                );
                                eq_split_early = Some(eq_built);
                            } else {
                                rayon::join(
                                || {
                                    (0..64usize).into_par_iter().with_min_len(8).for_each(|e| {
                                        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                                        if super::ligerito::pcs_slice3_enabled() {
                                            // SAFETY: `fold8[e*128..(e+1)*128]` has 128 elements;
                                            // `a_base.ptr().add(e).add(bit * 64)` writes disjoint
                                            // slots `bit * 64 + e < 64 * 128` owned by task `e`.
                                            unsafe {
                                                tensor_algebra_transpose_into_neon(
                                                    &fold8[e * n_packed..(e + 1) * n_packed],
                                                    a_base.ptr().add(e),
                                                    64,
                                                );
                                            }
                                            return;
                                        }
                                        let mut transposed = [F128::ZERO; 1 << LOG_PACKING];
                                        tensor_algebra_transpose_into(
                                            &fold8[e * n_packed..(e + 1) * n_packed],
                                            &mut transposed,
                                        );
                                        for (bit, &value) in transposed.iter().enumerate() {
                                            // SAFETY: `bit * 64 + e < 64 * n_packed`
                                            // (the state length); bank `e` is
                                            // claimed by exactly one task, so
                                            // the slots are disjoint.
                                            unsafe { a_base.ptr().add(bit * 64 + e).write(value) };
                                        }
                                    })
                                },
                                || {
                                    (0..64usize).into_par_iter().with_min_len(8).for_each(
                                        |d_low| {
                                            let mut basis_product = low_eq[d_low];
                                            // SAFETY: as above, with `d_low`
                                            // owned by exactly one task.
                                            #[cfg(all(target_arch = "aarch64", target_feature = "sha3"))]
                                            if rs_dual_eor3_enabled() {
                                                let banks = table_bank_ptrs(table);
                                                if super::ligerito::pcs_slice3_enabled()
                                                    && n_packed % 2 == 0
                                                {
                                                    let mut bp = basis_product;
                                                    let mut bit = 0usize;
                                                    unsafe {
                                                        while bit < n_packed {
                                                            let bp0 = bp;
                                                            let bp1 = mul_by_x(bp0);
                                                            let v0 = fold_one_slot_banks(bp0, &banks);
                                                            let v1 = fold_one_slot_banks(bp1, &banks);
                                                            w_base
                                                                .ptr()
                                                                .add(bit * 64 + d_low)
                                                                .write(v0);
                                                            w_base
                                                                .ptr()
                                                                .add((bit + 1) * 64 + d_low)
                                                                .write(v1);
                                                            bp = mul_by_x(bp1);
                                                            bit += 2;
                                                        }
                                                    }
                                                } else {
                                                    unsafe {
                                                        w_base
                                                            .ptr()
                                                            .add(d_low)
                                                            .write(fold_one_slot_banks(basis_product, &banks));
                                                        for bit in 1..n_packed {
                                                            basis_product = mul_by_x(basis_product);
                                                            w_base.ptr().add(bit * 64 + d_low).write(
                                                                fold_one_slot_banks(basis_product, &banks),
                                                            );
                                                        }
                                                    }
                                                }
                                                return;
                                            }
                                            unsafe {
                                                w_base
                                                    .ptr()
                                                    .add(d_low)
                                                    .write(fold_one_slot(basis_product, table));
                                            }
                                            for bit in 1..n_packed {
                                                basis_product = mul_by_x(basis_product);
                                                unsafe {
                                                    w_base.ptr().add(bit * 64 + d_low).write(
                                                        fold_one_slot(basis_product, table),
                                                    );
                                                }
                                            }
                                        },
                                    )
                                },
                            );
                            }
                        } else if rs_fold8_par_enabled() {
                            use rayon::prelude::*;
                            let (banks, cols): (Vec<[F128; 1 << LOG_PACKING]>, Vec<[F128; 1 << LOG_PACKING]>) =
                                rayon::join(
                                    || {
                                        (0..64usize)
                                            .into_par_iter()
                                            .with_min_len(8)
                                            .map(|e| {
                                                let mut transposed = [F128::ZERO; 1 << LOG_PACKING];
                                                tensor_algebra_transpose_into(
                                                    &fold8[e * n_packed..(e + 1) * n_packed],
                                                    &mut transposed,
                                                );
                                                transposed
                                            })
                                            .collect()
                                    },
                                    || {
                                        (0..64usize)
                                            .into_par_iter()
                                            .with_min_len(8)
                                            .map(|d_low| {
                                                let mut col = [F128::ZERO; 1 << LOG_PACKING];
                                                let mut basis_product = low_eq[d_low];
                                                col[0] = fold_one_slot(basis_product, &table);
                                                for bit in 1..n_packed {
                                                    basis_product = mul_by_x(basis_product);
                                                    col[bit] = fold_one_slot(basis_product, &table);
                                                }
                                                col
                                            })
                                            .collect()
                                    },
                                );
                            for (e, transposed) in banks.iter().enumerate() {
                                for (bit, &value) in transposed.iter().enumerate() {
                                    a_state[bit * 64 + e] = value;
                                }
                            }
                            for (d_low, col) in cols.iter().enumerate() {
                                for (bit, &value) in col.iter().enumerate() {
                                    w_state[bit * 64 + d_low] = value;
                                }
                            }
                        } else {
                            let mut transposed = [F128::ZERO; 1 << LOG_PACKING];
                            for e in 0..64 {
                                let bank = &fold8[e * n_packed..(e + 1) * n_packed];
                                tensor_algebra_transpose_into(bank, &mut transposed);
                                for (bit, &value) in transposed.iter().enumerate() {
                                    a_state[bit * 64 + e] = value;
                                }
                            }
                            for d_low in 0..64 {
                                let scale = low_eq[d_low];
                                let mut basis_product = scale;
                                w_state[d_low] = fold_one_slot(basis_product, &table);
                                for bit in 1..n_packed {
                                    basis_product = mul_by_x(basis_product);
                                    w_state[bit * 64 + d_low] = fold_one_slot(basis_product, &table);
                                }
                            }
                        }
                        let round0 = super::round0_deferred(&a_state, &w_state);
                        let tail = &suffix[6..];
                        let (eq_lo, eq_hi) = eq_split_early
                            .unwrap_or_else(|| build_eq_split(tail, deferred_split_n_lo(tail.len())));
                        Some(DirectFold8Factors {
                            eq_lo,
                            eq_hi,
                            a_state,
                            w_state,
                            round0,
                        })
                    }
                    _ => None,
                };
                // Mirrors the AB bundle above minus `products` (zeroed): C's
                // message contribution flows through pcs's combine sweep.
                let deferred_c_fold2 = match kinds[i] {
                    Kind::Dense(d)
                        if deferred_c_enabled && i == 1 && dense_suffixes[d].len() >= 2 =>
                    {
                        let suffix = dense_suffixes[d];
                        let low_eq: [F128; 4] = build_eq(&suffix[..2])
                            .try_into()
                            .expect("two-coordinate eq has four entries");
                        let tail = &suffix[2..];
                        let (eq_lo, eq_hi) = build_eq_split(tail, deferred_split_n_lo(tail.len()));
                        Some(DirectFold2Factors {
                            eq_lo,
                            eq_hi,
                            low_eq,
                            table: table.clone(),
                            products: [F128::ZERO; 16],
                        })
                    }
                    _ => None,
                };
                let rs_eq_ind = match kinds[i] {
                    Kind::Dense(d) => {
                        if use_split {
                            // Defer the fold: carry split factors + the γ-baked byte
                            // table so pcs's combine folds each slot on the fly into
                            // `b_combined` (no 2^(m-7) materialize + readback).
                            //
                            // The factors are re-split COARSE (blocks of 2^(n-8),
                            // see `deferred_split_n_lo`) rather than reusing the
                            // balanced `dense_splits[d]`: the combine composes a
                            // per-block byte table (`compose_fold_byte_table_into`)
                            // whose build must amortize over the block. Bit-exact:
                            // the deferred value at index j is
                            // `fold_one_slot(build_eq(suffix)[j], table)` under
                            // either split — `eq_lo[j&(B-1)]·eq_hi[j>>log2 B]` is
                            // the same field element (exact tensor factoring, see
                            // `build_eq_split`), and field elements have a unique
                            // bit representation.
                            let suffix = dense_suffixes[d];
                            if elide_basis {
                                RsEqInd::Elided { len: 1usize << suffix.len() }
                            } else {
                                let (eq_lo, eq_hi) = build_eq_split(suffix, deferred_split_n_lo(suffix.len()));
                                RsEqInd::DeferredDense { eq_lo, eq_hi, table }
                            }
                        } else {
                            RsEqInd::Dense(fold_b128_elems(&dense_tensors[d], &scaled_eq_r_dprime))
                        }
                    }
                    Kind::Sparse(s) => RsEqInd::Sparse {
                        len: l,
                        entries: fold_b128_elems_sparse_pairs(
                            &sparse_supports[s],
                            &scaled_eq_r_dprime,
                        ),
                    },
                };
                (
                    RingSwitchProof { s_hat_v: w.s_hat_v },
                    RingSwitchBatchOutput {
                        rs_eq_ind,
                        sumcheck_claim: w.sumcheck_claim,
                        direct_fold2,
                        direct_fold4,
                        direct_fold8,
                        deferred_c_fold2,
                    },
                )
            })
            .collect()
    };

    if trace {
        eprintln!(
            "    [rs::prove_batched] per-opening tail ×{}: {:6.2} ms",
            n,
            t.elapsed().as_secs_f64() * 1e3
        );
    }

    (results, gammas_rs)
}

/// Verifier side of the ring-switching reduction.
///
/// Inputs:
/// - `claim`: the zerocheck's claim value `ẑ_skip(z_skip, x_outer)`.
/// - `z_skip` ∈ F_{2^128}: the univariate-skip coord.
/// - `x_outer` (length m − 6): the multilinear coords.
/// - `proof`: the prover's `s_hat_v` message.
/// - `challenger` for sampling `r''` in lockstep with the prover.
///
/// Output: the matching BaseFold inputs `(rs_eq_ind, sumcheck_claim)`, or a
/// `ClaimMismatch` error if `weights · s_hat_v ≠ claim`.
pub fn verify<Ch: Challenger>(
    claim: F128,
    z_skip: F128,
    x_outer: &[F128],
    proof: &RingSwitchProof,
    challenger: &mut Ch,
) -> Result<RingSwitchOutput, VerifyError> {
    assert!(!x_outer.is_empty());
    let l = 1usize << (x_outer.len() - 1);
    assert_eq!(proof.s_hat_v.len(), 1 << LOG_PACKING);

    challenger.observe_label(b"flock-ring-switch-v0");

    // Verifier observes s_hat_v.
    challenger.observe_f128_slice(&proof.s_hat_v);

    // Check the claim against ν_φ8 ⊗ eq weights.
    let weights = build_claim_weights(z_skip, x_outer[0]);
    if claim_check(&weights, &proof.s_hat_v) != claim {
        return Err(VerifyError::ClaimMismatch);
    }

    // Sample r''.
    let r_dprime = challenger.sample_f128_vec(LOG_PACKING);
    let eq_r_dprime = build_eq(&r_dprime);

    // Compute BaseFold target.
    let s_hat_u = tensor_algebra_transpose(&proof.s_hat_v);
    let sumcheck_claim = inner_product(&s_hat_u, &eq_r_dprime);

    // Compute rs_eq_ind (verifier needs it to check BaseFold; reconstructs it
    // from x_outer and r''). The suffix tensor is rebuilt from x_outer[1..].
    let suffix = &x_outer[1..];
    let suffix_tensor = build_eq(suffix);
    debug_assert_eq!(suffix_tensor.len(), l);
    let rs_eq_ind = fold_b128_elems(&suffix_tensor, &eq_r_dprime);

    Ok(RingSwitchOutput {
        rs_eq_ind,
        sumcheck_claim,
    })
}

/// Verifier-side output of [`verify_succinct`]: contains everything the caller
/// needs to drive the BaseFold consistency check, *without* materializing the
/// dense `rs_eq_ind` vector of length `2^(m-7)`.
#[derive(Clone, Debug)]
pub struct RingSwitchVerifierOutput {
    pub sumcheck_claim: F128,
    /// `eq` tensor of length `2^LOG_PACKING = 128` derived from the verifier's
    /// sampled `r''`. Used by [`eval_rs_eq`] at the BaseFold final point.
    pub eq_r_dprime: Vec<F128>,
}

/// Polylog-cost ring-switching verifier.
///
/// Same FS interface as [`verify`] but **does not** build the dense
/// `rs_eq_ind` vector. Pair with [`eval_rs_eq`] at the BaseFold final point to
/// evaluate `MLE(rs_eq_ind)(challenges)` in `O((m − 7) · 128²)` field ops
/// instead of `O(2^(m−7))`.
pub fn verify_succinct<Ch: Challenger>(
    claim: F128,
    z_skip: F128,
    x_outer: &[F128],
    proof: &RingSwitchProof,
    challenger: &mut Ch,
) -> Result<RingSwitchVerifierOutput, VerifyError> {
    assert!(!x_outer.is_empty());
    assert_eq!(proof.s_hat_v.len(), 1 << LOG_PACKING);

    challenger.observe_label(b"flock-ring-switch-v0");
    challenger.observe_f128_slice(&proof.s_hat_v);

    let weights = build_claim_weights(z_skip, x_outer[0]);
    if claim_check(&weights, &proof.s_hat_v) != claim {
        return Err(VerifyError::ClaimMismatch);
    }

    let r_dprime = challenger.sample_f128_vec(LOG_PACKING);
    let eq_r_dprime = build_eq(&r_dprime);

    let s_hat_u = tensor_algebra_transpose(&proof.s_hat_v);
    let sumcheck_claim = inner_product(&s_hat_u, &eq_r_dprime);

    Ok(RingSwitchVerifierOutput {
        sumcheck_claim,
        eq_r_dprime,
    })
}

/// Polylog-cost evaluation of `MLE(rs_eq_ind)(query)` at the BaseFold final
/// challenge point, following [DP24] §1.3 Figure 3.
///
/// The dense alternative — `mle_eval(&fold_b128_elems(build_eq(z_vals),
/// eq_r_dprime), query)` — costs `O(2^|z_vals|)` field operations. This
/// function costs `O(|z_vals| · 2^{2·LOG_PACKING}) = O(|z_vals| · 16384)`
/// field operations: a length-128 `TensorAlgebra` element is iteratively
/// updated by `scale_vertical` / `scale_horizontal` over `|z_vals|`
/// iterations, then folded against `eq_r_dprime` (length 128).
///
/// Ports binius64's `crates/verifier/src/ring_switch.rs::eval_rs_eq`.
///
/// ## Arguments
///
/// * `z_vals` — the suffix-side coords, i.e. `x_outer[1..]` from
///   [`verify_succinct`]. Length `ℓ' = m − 7`.
/// * `query` — the BaseFold sumcheck final challenges, length `ℓ'`.
/// * `eq_r_dprime` — the `eq` tensor over the sampled `r''`, length 128.
///
/// [DP24]: <https://eprint.iacr.org/2024/504>
pub fn eval_rs_eq(z_vals: &[F128], query: &[F128], eq_r_dprime: &[F128]) -> F128 {
    use crate::pcs::tensor_algebra::TensorAlgebra;

    assert_eq!(
        z_vals.len(),
        query.len(),
        "eval_rs_eq: z_vals and query must have equal length"
    );
    assert_eq!(
        eq_r_dprime.len(),
        1 << LOG_PACKING,
        "eval_rs_eq: eq_r_dprime length must be 128"
    );

    let mut eval = TensorAlgebra::from_vertical(F128::ONE);
    for (&z_i, &q_i) in z_vals.iter().zip(query.iter()) {
        // In characteristic 2: eq(z, q) = 1 + z + q + 2·z·q = 1 + z + q.
        // So updating eval ← eval + z·eval + q·eval (with vertical = z-axis,
        // horizontal = q-axis) yields the correct per-step eq tensor update.
        let vert_scaled = eval.clone().scale_vertical(z_i);
        let hztl_scaled = eval.clone().scale_horizontal(q_i);
        eval += &vert_scaled;
        eval += &hztl_scaled;
    }
    eval.fold_vertical(eq_r_dprime)
}

/// **Prefix-only** variant of [`eval_rs_eq`]: walks `prefix_len` of the
/// (z_vals, query) pairs and returns the partially-evolved `TensorAlgebra`.
/// Pair with [`eval_rs_eq_finish_from_prefix`] to share the prefix across
/// many query points (e.g. residual `y_bits` positions).
pub fn eval_rs_eq_prefix(
    z_vals: &[F128],
    query_prefix: &[F128],
) -> crate::pcs::tensor_algebra::TensorAlgebra {
    use crate::pcs::tensor_algebra::TensorAlgebra;
    assert!(query_prefix.len() <= z_vals.len());
    let mut eval = TensorAlgebra::from_vertical(F128::ONE);
    for (&z_i, &q_i) in z_vals.iter().zip(query_prefix.iter()) {
        let vert_scaled = eval.clone().scale_vertical(z_i);
        let hztl_scaled = eval.clone().scale_horizontal(q_i);
        eval += &vert_scaled;
        eval += &hztl_scaled;
    }
    eval
}

/// Finish [`eval_rs_eq`] given a precomputed prefix tensor + the remaining
/// (z, query) suffix. `z_vals_suffix` and `query_suffix` are the parts of
/// the original `z_vals`/`query` past the prefix length.
pub fn eval_rs_eq_finish_from_prefix(
    prefix: &crate::pcs::tensor_algebra::TensorAlgebra,
    z_vals_suffix: &[F128],
    query_suffix: &[F128],
    eq_r_dprime: &[F128],
) -> F128 {
    assert_eq!(z_vals_suffix.len(), query_suffix.len());
    assert_eq!(eq_r_dprime.len(), 1 << LOG_PACKING);
    let mut eval = prefix.clone();
    for (&z_i, &q_i) in z_vals_suffix.iter().zip(query_suffix.iter()) {
        let vert_scaled = eval.clone().scale_vertical(z_i);
        let hztl_scaled = eval.clone().scale_horizontal(q_i);
        eval += &vert_scaled;
        eval += &hztl_scaled;
    }
    eval.fold_vertical(eq_r_dprime)
}

/// Specialized variant of [`eval_rs_eq_finish_from_prefix`] for the case where
/// `query_suffix` is known to be **binary** (each coord is `F128::ZERO` or
/// `F128::ONE`). Used by Ligerito's succinct verifier where the suffix is the
/// bit-decomposition of a residual position `y`.
///
/// When `q_i ∈ {0, 1}`, the general recurrence
/// `new_eval = eval + z·eval + q·eval` collapses (in char 2) to:
/// - `q_i = 0`: `new_eval = (1 + z_i) · eval`
/// - `q_i = 1`: `new_eval = z_i · eval`
///
/// Both reduce to a single in-place `scale_vertical`, eliminating all the
/// per-step clones, transposes, and additions of the general path. Each suffix
/// step becomes one 128-mult instead of ~8 passes.
///
/// `y_bits` encodes the suffix as a bitmask: bit `j` is the j-th suffix coord.
pub fn eval_rs_eq_finish_from_prefix_binary_q(
    prefix: &crate::pcs::tensor_algebra::TensorAlgebra,
    z_vals_suffix: &[F128],
    y_bits: u32,
    eq_r_dprime: &[F128],
) -> F128 {
    assert_eq!(eq_r_dprime.len(), 1 << LOG_PACKING);
    debug_assert!(
        z_vals_suffix.len() <= 32,
        "y_bits is u32; suffix > 32 not supported"
    );
    let mut eval = prefix.clone();
    for (j, &z_i) in z_vals_suffix.iter().enumerate() {
        let scalar = if (y_bits >> j) & 1 == 1 {
            z_i
        } else {
            F128::ONE + z_i
        };
        for e in eval.elems.iter_mut() {
            *e *= scalar;
        }
    }
    eval.fold_vertical(eq_r_dprime)
}

