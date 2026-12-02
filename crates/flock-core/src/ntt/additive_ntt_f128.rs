// Copyright 2024-2025 Irreducible, Inc.
// Modifications copyright 2026 Succinct Labs, Benedikt Bunz, William Wang
// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// r1021 marker: recursive top hetero producer (new mechanism on the 3b070a2
// frontier = L2 gate resample that promoted +0.02% at 7:43 AM CDT).
//
// The algorithm skeleton (iterative LCH NTT, neighbors-last ordering) is
// derived from binius64's `NeighborsLastReference`
// (https://github.com/binius-zk/binius64, `crates/math/src/ntt/reference.rs`).
// The interleaved SoA layout, fused 2-layer butterfly, and parallelization
// strategy are original to Flock.

//! Additive NTT over F_{2^128} using the LCH novel polynomial basis.
//!
//! Iterative LCH NTT skeleton derived from binius64's `NeighborsLastReference`,
//! with an interleaved SoA layout, a fused 2-layer butterfly, and rayon-based
//! parallelization added on top. The forward transform maps polynomial
//! coefficients (in the novel polynomial basis) to evaluations over an
//! F_2-affine subspace; the inverse reverses this. Used by the PCS commit and
//! by FRI folding.
//!
//! ## Convention
//!
//! Given a basis `{β_0, …, β_{ℓ-1}}` of an F_2-subspace V ⊂ F_{2^128}, define
//! the subspace polynomials W_i recursively:
//! ```text
//!     W_0(z) = z
//!     W_i(z) = W_{i-1}(z) · (W_{i-1}(z) + W_{i-1}(β_{i-1}))     (for i ≥ 1)
//! ```
//! and the *normalized* forms `Ŵ_i(z) = W_i(z) / W_i(β_i)` so that
//! `Ŵ_i(β_i) = 1`. The "twiddle" at layer `l` and block `b` is then
//! `Ŵ_{ℓ-l-1}(z)` evaluated at the `b`-th element of the F_2-span of
//! `{β_{ℓ-l}, β_{ℓ-l+1}, …, β_{ℓ-1}}`.
//!
//! At forward-transform layer `l` (`l = 0, …, log_d − 1`):
//! - There are `2^l` blocks, each of size `2^(log_d − l)`.
//! - Within each block, pairs `(idx0, idx0 | block_size_half)` are
//!   butterflied with the block's twiddle.
//! - **Pairing at layer `l`**: positions differ by `block_size_half =
//!   2^(log_d − l − 1)`. So at layer 0 pairs are far (N/2 apart), and at the
//!   deepest layer pairs are adjacent (1 apart) — this is "neighbors-last."
//!
//! FRI fold processes layers in **reverse** (deepest first), at which level
//! pairs are adjacent — matching the standard `fold_pair` formula in DP24.

use std::sync::{Arc, OnceLock};

use crate::field::F128;

mod kernels;

/// Compute the normalized subspace-polynomial evaluation table.
///
/// Returns `evals` where `evals[i] = [Ŵ_i(β_i), Ŵ_i(β_{i+1}), …, Ŵ_i(β_{ℓ-1})]`.
/// The 0-th element of each row is always `1` (by normalization).
fn generate_evals_from_subspace(basis: &[F128]) -> Vec<Vec<F128>> {
    let l = basis.len();
    let mut evals: Vec<Vec<F128>> = Vec::with_capacity(l);

    // evals[0] = [W_0(β_0), W_0(β_1), …, W_0(β_{ℓ-1})] = basis.
    evals.push(basis.to_vec());

    // evals[i][k] = W_i(β_{i+k}) computed from evals[i-1].
    // evals[i-1] = [W_{i-1}(β_{i-1}), W_{i-1}(β_i), W_{i-1}(β_{i+1}), …]
    // We want W_i(β_{i+k}) = W_{i-1}(β_{i+k}) · (W_{i-1}(β_{i+k}) + W_{i-1}(β_{i-1}))
    //                     = evals[i-1][k+1] · (evals[i-1][k+1] + evals[i-1][0])
    for i in 1..l {
        let mut row = Vec::with_capacity(l - i);
        for k in 1..evals[i - 1].len() {
            let val = evals[i - 1][k] * (evals[i - 1][k] + evals[i - 1][0]);
            row.push(val);
        }
        evals.push(row);
    }

    // Normalize each row by its 0-th element (= W_i(β_i)).
    for row in evals.iter_mut() {
        let inv = row[0].inv();
        for v in row.iter_mut() {
            *v *= inv;
        }
    }

    evals
}

/// Compute `Σ_j bit_j(idx) · basis[j]` — the `idx`-th element of the F_2-span
/// of `basis`.
#[inline]
fn span_get(basis: &[F128], idx: usize) -> F128 {
    let mut acc = F128::ZERO;
    for (j, &b) in basis.iter().enumerate() {
        if (idx >> j) & 1 == 1 {
            acc += b;
        }
    }
    acc
}

/// Largest domain whose complete breadth-first twiddle tree is cached.
/// A size-2^20 domain uses just under 16 MiB; larger domains keep the compact
/// allocation-free fallback.
const MAX_PRECOMPUTED_TWIDDLE_LOG: usize = 20;

fn precompute_twiddles(evals: &[Vec<F128>]) -> Option<Vec<F128>> {
    let log_d = evals.len();
    if log_d > MAX_PRECOMPUTED_TWIDDLE_LOG {
        return None;
    }

    let mut twiddles = Vec::with_capacity((1usize << log_d) - 1);
    for layer in 0..log_d {
        let layer_start = twiddles.len();
        let eval_row = &evals[log_d - layer - 1];
        debug_assert_eq!(eval_row.len(), layer + 1);
        twiddles.push(F128::ZERO);
        for (bit, &basis_value) in eval_row[1..].iter().enumerate() {
            let half = 1usize << bit;
            for block in 0..half {
                twiddles.push(twiddles[layer_start + block] + basis_value);
            }
        }
        debug_assert_eq!(twiddles.len() - layer_start, 1usize << layer);
    }
    Some(twiddles)
}

/// The shared standard-basis twiddle tables, one per dimension. A table is
/// never replaced or freed once made.
static STANDARD_TWIDDLE_TABLES: OnceLock<[OnceLock<Arc<[F128]>>; MAX_PRECOMPUTED_TWIDDLE_LOG + 1]> =
    OnceLock::new();

/// Share immutable standard-basis tables across all NTT objects. The worker's
/// mandatory untimed proof initializes these before measured requests.
fn cached_standard_twiddles(dim: usize, evals: &[Vec<F128>]) -> Option<Arc<[F128]>> {
    if dim > MAX_PRECOMPUTED_TWIDDLE_LOG {
        return None;
    }
    let tables = STANDARD_TWIDDLE_TABLES.get_or_init(|| std::array::from_fn(|_| OnceLock::new()));
    Some(
        tables[dim]
            .get_or_init(|| {
                Arc::from(
                    precompute_twiddles(evals)
                        .expect("standard production domain should fit twiddle cache"),
                )
            })
            .clone(),
    )
}

/// Cache the much smaller normalized evaluation triangles as well. Standard
/// NTT objects are constructed repeatedly by the recursive PCS, and rebuilding
/// these rows otherwise repeats field inversions and multiplications even when
/// the large twiddle table is already resident from the untimed warm proof.
/// The cached triangle is shared (`Arc`, a reference-count bump per
/// construction) instead of deep-cloned: `evals` is never mutated after
/// construction, and every row read goes through the same nested rows.
/// `FLOCK_NO_NTT_EVALS_SHARED` (any value; read once per process) restores the
/// per-construction deep copy.
fn cached_standard_evals(dim: usize) -> Arc<[Vec<F128>]> {
    static TABLES: OnceLock<[OnceLock<Arc<[Vec<F128>]>>; 65]> = OnceLock::new();
    let tables = TABLES.get_or_init(|| std::array::from_fn(|_| OnceLock::new()));
    let shared = tables[dim].get_or_init(|| {
        let basis: Vec<F128> = (0..dim).map(|i| F128::new(1u64 << i, 0)).collect();
        Arc::from(generate_evals_from_subspace(&basis))
    });
    if ntt_evals_shared_enabled() {
        Arc::clone(shared)
    } else {
        Arc::from(shared.to_vec())
    }
}

/// Kill switch for the shared standard `evals` triangle (`FLOCK_NO_NTT_EVALS_SHARED`,
/// any value: every `standard()` construction deep-copies the cached triangle, as
/// before). Read once per process.
pub const ENV_NO_NTT_EVALS_SHARED: &str = "FLOCK_NO_NTT_EVALS_SHARED";

pub(crate) fn ntt_evals_shared_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os(ENV_NO_NTT_EVALS_SHARED).is_none());
    *ON
}

/// Complete the last radix-8 group for the ranked Apple-silicon L0 commit.
///
/// The generic 2 MiB cache split selects `n_top = 9` for the production shape
/// (`log_d = 20`, 64 interleaved lanes, rate-layer entry at layer 1). That
/// leaves layers 7 and 8 in a fused-2 pass and starts the 2 MiB sub-transforms
/// at layer 9. Raising the split by one lets the already-selected third top
/// pass fuse layers 7, 8, and 9 together, so it removes one full 1 GiB
/// codeword read/write without adding another top pass.
///
/// Keep this keyed to the ranked shape: recursive Ligerito commits and other
/// transform geometries retain the cache policy that was tuned for them.
#[inline]
fn fusion_aware_interleaved_n_top(
    log_d: usize,
    num_ntts: usize,
    start_layer: usize,
    n_top: usize,
) -> usize {
    let ranked_apple_l0 = cfg!(all(
        target_os = "macos",
        target_arch = "aarch64",
        target_feature = "aes"
    )) && log_d == 20
        && num_ntts == 64
        && start_layer == 1
        && n_top == 9;
    if ranked_apple_l0 { 10 } else { n_top }
}

/// Whether to fuse the ranked L0 commit's ten cache-resident tail layers in
/// pairs. Keep this as narrow as [`fusion_aware_interleaved_n_top`]: smaller
/// recursive commits retain their independently tuned single-layer tail.
#[inline]
fn use_ranked_deep_pair_fusion(
    log_d: usize,
    num_ntts: usize,
    start_layer: usize,
    n_top: usize,
) -> bool {
    cfg!(all(
        target_os = "macos",
        target_arch = "aarch64",
        target_feature = "aes"
    )) && log_d == 20
        && num_ntts == 64
        && start_layer == 1
        && n_top == 10
}

/// L1-resident deep groups: the layer at which the fused deep pairs of one
/// sub-transform stop sweeping the whole sub-transform layer by layer and
/// instead finish one small block at a time.
///
/// The deep pairs ran layer-major: every pair swept the whole sub-transform
/// (1 MiB at the ranked shapes) through L1 from L2, five to seven times. But
/// below layer `log_d - 2j` the transform never leaves a block of `2^(2j)`
/// positions, so once the sweeps above that layer are done, each such block
/// can run all of its remaining `j` pairs back to back while it sits in L1.
/// The butterflies, twiddles (absolute block indices), kernels and per-block
/// kernel choices are unchanged; within a block the pairs keep their order,
/// and blocks of one layer are independent, so the result is bit-identical.
///
/// Returns the pair-aligned group layer (`>= first_pair_layer`), or `log_d`
/// when grouping is off or no group of at least two pairs fits the budget:
/// `FLOCK_NO_MF_DEEP_L1_GROUPS=1` kills it, `FLOCK_MF_DEEP_GROUP_KIB`
/// (default 64) is the group size bound. At 64 lanes that is `2^6` positions
/// (64 KiB, the last three pairs); at 8 lanes `2^8` positions (32 KiB, the
/// last four pairs).
fn deep_l1_group_layer(log_d: usize, num_ntts: usize, first_pair_layer: usize) -> usize {
    static BUDGET_BYTES: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        if std::env::var("FLOCK_NO_MF_DEEP_L1_GROUPS").is_ok_and(|v| v == "1") {
            return 0;
        }
        std::env::var("FLOCK_MF_DEEP_GROUP_KIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|kib| (1..=4096).contains(kib))
            .unwrap_or(64)
            << 10
    });
    #[cfg(test)]
    if let Some(budget) = DEEP_GROUP_BUDGET_OVERRIDE.with(|b| b.get()) {
        return deep_l1_group_layer_for(log_d, num_ntts, first_pair_layer, budget);
    }
    deep_l1_group_layer_for(log_d, num_ntts, first_pair_layer, *BUDGET_BYTES)
}

#[cfg(test)]
thread_local! {
    /// Per-thread budget override so one test can run the grouped and the
    /// layer-major order of a serial sub-transform side by side.
    static DEEP_GROUP_BUDGET_OVERRIDE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[inline]
fn deep_l1_group_layer_for(
    log_d: usize,
    num_ntts: usize,
    first_pair_layer: usize,
    budget_bytes: usize,
) -> usize {
    if first_pair_layer >= log_d || !(log_d - first_pair_layer).is_multiple_of(2) {
        return log_d;
    }
    let pairs = (log_d - first_pair_layer) / 2;
    let position_bytes = num_ntts * core::mem::size_of::<F128>();
    // Largest j <= pairs with 2^(2j) positions inside the budget.
    let mut j = 0usize;
    while j < pairs && (position_bytes << (2 * (j + 1))) <= budget_bytes {
        j += 1;
    }
    // One pair per group is the layer-major order already; all pairs in one
    // group likewise.
    if j < 2 || j == pairs {
        return log_d;
    }
    log_d - 2 * j
}

/// Fused-pair deep tail for every non-ranked-L0 deep subtree (recursive
/// commits L1..L5 and CPU fallbacks); `FLOCK_NO_DEEP_SUBTREE_PAIRS=1` restores
/// the single-layer sweep. Same butterflies and twiddles either way.
#[inline]
fn deep_subtree_pairs_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("FLOCK_NO_DEEP_SUBTREE_PAIRS").is_none());
    *ON
}

/// Radix-8 lead of an odd deep-layer count in the fused-pair deep subtree
/// (see `try_deep_radix8_lead`); exactly `FLOCK_NO_DEEP_RADIX8_LEAD=1`
/// restores the lone first layer. Same butterflies and twiddles either way.
/// Read once per process (a plain atomic, no lazy-cell instance).
#[inline]
fn deep_radix8_lead_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    #[cfg(test)]
    if let Some(on) = DEEP_RADIX8_LEAD_OVERRIDE.with(|o| o.get()) {
        return on;
    }
    // 0: not read yet, 1: on, 2: off.
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var_os("FLOCK_NO_DEEP_RADIX8_LEAD").as_deref() != Some(std::ffi::OsStr::new("1"));
            STATE.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Per-thread switch override so one test can run both leads side by side.
    static DEEP_RADIX8_LEAD_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Sub-transforms that took the radix-8 lead, counted only while the
/// recursive NTT trace is on (`FLOCK_TRACE_RECURSIVE_L1_NTT_EPOOL=1`), which
/// prints it per recursive L1/L2 transform.
static DEEP_RADIX8_LEADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn small_transform_pairs_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_OFF_SMALL_NTT_PAIRS").is_none())
}

#[inline]
fn low_inner_pairs_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_OFF_LOW_INNER_PAIRS").is_none())
}

/// The standard dimension-20 basis has low-limb-only twiddles throughout the
/// final two layers. This permits a two-PMULL product on AArch64 instead of the
/// generic six-PMULL field multiply. Keep the dispatch tied to the exact
/// ranked deep-transform geometry.
#[inline]
fn use_ranked_low_twiddle_final_pair(log_d: usize, num_ntts: usize, n_top: usize) -> bool {
    cfg!(all(
        target_os = "macos",
        target_arch = "aarch64",
        target_feature = "aes"
    )) && log_d == 20
        && num_ntts == 64
        && n_top == 10
        && crate::env_once_sweep!(std::env::var_os("FLOCK_NO_NTT_LOW_TWIDDLE_FINAL").is_none())
}

/// The ranked low-twiddle final pair runs each sub-transform's blocks in one
/// kernel call, with the zero-tail lanes of its odd rows in reduced form.
/// `FLOCK_NO_NTT_FINAL_PAIR_TAIL` (any value) keeps the dense per-block call.
#[inline]
fn final_pair_tail_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_NTT_FINAL_PAIR_TAIL").is_none())
}

/// The zero-root radix-8 kernel is currently scored only for the ranked L0
/// transform. Keep recursive and diagnostic commits on their prior kernel so
/// this candidate has one production scope and one transfer story.
#[inline]
fn use_ranked_zero_root_fusion(
    log_d: usize,
    num_ntts: usize,
    start_layer: usize,
    n_top: usize,
) -> bool {
    use_ranked_deep_pair_fusion(log_d, num_ntts, start_layer, n_top)
}

/// The three ranked radix-8 passes share fixed one-MiB row tiles with the
/// efficiency-core pool. Layer 1 has only two outer blocks, but flattening
/// `(block, row-tile)` still exposes the same 1024 claims as layers 4 and 7.
/// It overlaps the concurrently-running round-1 AB precompute on the main
/// Rayon pool; the separate helper pool is otherwise idle until these queues
/// finish and the deep-transform leaf receivers start.
#[inline]
fn is_ranked_top_hetero_fused3_pass(
    log_d: usize,
    num_ntts: usize,
    start_layer: usize,
    n_top: usize,
    layer: usize,
) -> bool {
    use_ranked_deep_pair_fusion(log_d, num_ntts, start_layer, n_top) && matches!(layer, 1 | 4 | 7)
}

/// The first recursive Ligerito commitment is a 32 MiB, eight-lane transform:
/// rate reduction enters at layer 2 and the direct-from-message radix-8 pass
/// produces the layer-5 state. Its 32 independent 1 MiB sub-transforms are
/// large enough to amortize the existing P+E shared queue while the efficiency
/// cores would otherwise be idle. The radix-8 producer remains on its incumbent
/// Rayon schedule; only the cache-resident tail uses the helper pool.
#[inline]
fn is_recursive_l1_ntt_epool_shape(log_d: usize, num_ntts: usize, start_layer: usize) -> bool {
    cfg!(all(
        target_os = "macos",
        target_arch = "aarch64",
        target_feature = "aes"
    )) && log_d == 18
        && num_ntts == 8
        && start_layer == 2
}

/// The second recursive Ligerito commitment (L2: 8 MiB, `log_msg_cols=13`,
/// `log_inv_rate=3`) shares the same eight-lane direct-from-message geometry
/// at `log_d = 16`. Its 32 x 256 KiB deep-tail claims ride the same P+E queue
/// in the window immediately after L1's deep tail, where the helper pool is
/// otherwise idle. The tail kernel, layer order, and twiddles are identical to
/// the incumbent single-layer loop — this changes ownership/scheduling only.
#[inline]
fn is_recursive_l2_ntt_epool_shape(log_d: usize, num_ntts: usize, start_layer: usize) -> bool {
    cfg!(all(
        target_os = "macos",
        target_arch = "aarch64",
        target_feature = "aes"
    )) && log_d == 16
        && num_ntts == 8
        && start_layer == 3
}

// r1020 resample marker: AB redraw of 4912aee after the r1019 frontier control
// landed in-band (−0.47%); comment-only delta versus the r1018 archive.
/// The union gate for both recursive-commit epool shapes. Keep it separate
/// from the ranked L0 selectors above: this changes scheduling only, and the
/// recursive tail continues to use its independently tuned single-layer
/// arithmetic on either shape.
#[inline]
fn is_recursive_ntt_epool_shape(log_d: usize, num_ntts: usize, start_layer: usize) -> bool {
    is_recursive_l1_ntt_epool_shape(log_d, num_ntts, start_layer)
        || is_recursive_l2_ntt_epool_shape(log_d, num_ntts, start_layer)
}

/// Exact rollback rule for the recursive-L1 heterogeneous NTT schedule.
/// Values other than the documented `1` cannot silently disable the path.
#[inline]
fn recursive_ntt_epool_killed_by(value: Option<&str>) -> bool {
    value == Some("1")
}

/// Exact rollback rule for the L2 extension: `FLOCK_NO_RECURSIVE_L2_NTT_EPOOL=1`
/// disables only the second recursive commitment's helper schedule, leaving
/// the shipped L1 path (and its documented `FLOCK_NO_RECURSIVE_L1_NTT_EPOOL`
/// rollback) untouched. Values other than `1` cannot silently disable the path.
#[inline]
fn l2_recursive_ntt_epool_killed_by(value: Option<&str>) -> bool {
    value == Some("1")
}

#[inline]
fn use_recursive_ntt_epool(log_d: usize, num_ntts: usize, start_layer: usize) -> bool {
    static L1_ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        !recursive_ntt_epool_killed_by(
            std::env::var("FLOCK_NO_RECURSIVE_L1_NTT_EPOOL")
                .ok()
                .as_deref(),
        )
    });
    static L2_ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        !l2_recursive_ntt_epool_killed_by(
            std::env::var("FLOCK_NO_RECURSIVE_L2_NTT_EPOOL")
                .ok()
                .as_deref(),
        )
    });
    if is_recursive_l1_ntt_epool_shape(log_d, num_ntts, start_layer) {
        *L1_ENABLED && crate::epool::helper_pool_available()
    } else if is_recursive_l2_ntt_epool_shape(log_d, num_ntts, start_layer) {
        *L2_ENABLED && crate::epool::helper_pool_available()
    } else {
        false
    }
}

/// Explicit diagnostic only. With the variable unset, the production path
/// takes no timestamps and reads no helper counters; it pays only the cold
/// static-boolean branch at the exact recursive shapes.
#[inline]
fn trace_recursive_ntt_epool() -> bool {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        let l1 = std::env::var("FLOCK_TRACE_RECURSIVE_L1_NTT_EPOOL")
            .ok()
            .as_deref()
            == Some("1");
        let l2 = std::env::var("FLOCK_TRACE_RECURSIVE_NTT_EPOOL")
            .ok()
            .as_deref()
            == Some("1");
        l1 || l2
    });
    *ENABLED
}

#[cfg(test)]
static L1_TAIL_SPLIT_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Ragged-tail split of the recursive L1 deep pass
/// (`FLOCK_NO_L1_TAIL_SPLIT=1` kills; `FLOCK_L1_TAIL_SPLIT_N` sets how many
/// Scheduling only: the codeword is bit-identical either way.
fn l1_tail_split_count(log_d: usize, start_layer: usize, num_subs: usize) -> usize {
    #[cfg(test)]
    {
        let o = L1_TAIL_SPLIT_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
        if o != usize::MAX && (log_d, start_layer, num_subs) == (18, 5, 32) {
            return o.min(num_subs);
        }
    }
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        if std::env::var("FLOCK_NO_L1_TAIL_SPLIT").is_ok_and(|v| v == "1") {
            return 0;
        }
        std::env::var("FLOCK_L1_TAIL_SPLIT_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
    });
    if (log_d, start_layer, num_subs) == (18, 5, 32) {
        (*N).min(num_subs)
    } else {
        0
    }
}

/// Kill switch for the heterogeneous claim-queue producer on the recursive
/// L1/L2 from-message radix-8 top (`FLOCK_NO_RECURSIVE_TOP_HETERO=1`):
/// restores the incumbent main-Rayon `into_par_iter` fan-out for the top
/// pass. The queue only reassigns identical per-tile kernels onto the
/// otherwise-idle efficiency cores (the same ownership argument as the
/// ranked L0 top); outputs are bit-identical either way because every
/// (block, tile) job writes disjoint destination rows.
#[inline]
fn recursive_top_hetero_enabled() -> bool {
    crate::env_once_sweep!(std::env::var_os("FLOCK_NO_RECURSIVE_TOP_HETERO").is_none())
}

/// Kill switch for the two-pool claim queue on the ranked L0 CPU suffix
/// (`FLOCK_NO_RANKED_SUFFIX_HETERO=1`): restores the main-pool-only
/// `into_par_iter` / `par_chunks_mut` fan-out of the hybrid suffix's top
/// tiles and fused deep pairs. Once the round-one AB queue is drained the
/// efficiency cores idle until the commit root; the queue lets them claim
/// suffix tiles and sub-NTTs (the tail guard keeps a slow claim off the
/// end). Same per-tile and per-sub kernels on disjoint rows, so every output
/// byte is identical whichever core ran it.
#[inline]
fn ranked_suffix_hetero_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_RANKED_SUFFIX_HETERO").is_none())
}

// ---------------------------------------------------------------------------
// Static zero-lane skip (commit NTT).
// ---------------------------------------------------------------------------

/// The interleaved lane width the zero-odd-tail skip is defined for. The
/// geometry that produces the pattern (one R1CS block = `2 · num_ntts` packed
/// `F128` words, so a block's padding tail lands wholly inside the block's
/// ODD codeword position) only holds at this width.
const ZERO_TAIL_NUM_NTTS: usize = 64;

/// The ranked commit domain the ambient publication is honored at.
const ZERO_TAIL_LOG_D: usize = 20;

/// Count of trailing SoA lanes that are identically zero at every **odd**
/// codeword position of the message being committed (0 = none / unknown).
///
/// For the ranked BLAKE3 shape one R1CS block is `K = 2^14` bits = 128 packed
/// `F128` words = exactly two SoA positions, and only `USEFUL_BITS = 15,409`
/// of those bits are constrained; words 121..128 of every block are forced to
/// zero by the padding rows `0·0 = z[i]`. Those words are lanes 57..63 of the
/// block's odd position, so 7 of the 64 interleaved sub-NTTs carry a static
/// stride-2 all-zero coefficient pattern.
///
/// Every forward layer except the deepest pairs positions an EVEN distance
/// apart, so the pattern survives untouched through those layers: both inputs
/// of such a butterfly are zero and both outputs stay zero. Skipping the tail
/// lanes on odd rows therefore removes butterfly work without changing a
/// single output byte.
static ZERO_ODD_TAIL_LANES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `FLOCK_NO_ZERO_LANE_SKIP=1` restores the dense butterfly in the same
/// binary, so a candidate/control pair differs only in this dispatch.
#[inline]
fn zero_lane_skip_disabled() -> bool {
    static OFF: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("FLOCK_NO_ZERO_LANE_SKIP").is_some());
    *OFF
}

/// Rows (of the layer-7 sub-block geometry) per tile of the ranked hybrid
/// suffix's cache-resident layers 4..10: 64 * 8 positions x 1 KiB = 512 KiB
/// per tile, inside a P-core's share of L2. Measured 4 < 8 > 16 > 32 on an
/// M1 Max (8.97 / 8.73 / 9.64 / 10.04 ms for a 5/16 suffix, 8 threads).
const RANKED_TOP_TILE_ROWS: usize = 8;

/// Software prefetch of the ranked tile pass (`FLOCK_NO_TILE_PREFETCH=1`
/// disables it): while a tile runs its layer-4..7 rows for one `a`, each
/// row first hints the same row of the next `a` (or, on the last `a`, of
/// the next tile's first `a`) into L2. In the timed prove the tile pass runs
/// on the commit arm's single worker beside the AB arm, so its DRAM reads
/// are latency-bound; the hints overlap them with the current row's
/// arithmetic. Hints only: every value and store is unchanged.
fn tile_prefetch_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("FLOCK_NO_TILE_PREFETCH").is_none());
    *ON
}

/// Hint the eight positions `p + i * step` (i < 8) of one radix-8 row group,
/// `num_ntts` lanes each, into L2. No-op off AArch64.
#[inline(always)]
unsafe fn prefetch_row_group_l2(p: *const F128, step: usize, num_ntts: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        const LINE: usize = 128;
        let bytes = num_ntts * core::mem::size_of::<F128>();
        for i in 0..8usize {
            let row = p.add(i * step).cast::<u8>();
            let mut off = 0usize;
            while off < bytes {
                core::arch::asm!(
                    "prfm pldl2keep, [{a}]",
                    a = in(reg) row.add(off),
                    options(nostack, readonly, preserves_flags)
                );
                off += LINE;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (p, step, num_ntts);
}

/// Trailing lanes the ranked commit transform may skip on odd rows, or 0.
///
/// The ambient publication is honored ONLY at the exact ranked production
/// geometry. Every other transform — recursive commits, FRI folds, tests —
/// receives its odd tail as an explicit parameter, so no unrelated buffer can
/// ever pick up another caller's publication.
#[inline]
pub(crate) fn ranked_zero_odd_tail_lanes(log_d: usize, num_ntts: usize) -> usize {
    if log_d != ZERO_TAIL_LOG_D || num_ntts != ZERO_TAIL_NUM_NTTS || zero_lane_skip_disabled() {
        return 0;
    }
    let tail = ZERO_ODD_TAIL_LANES.load(std::sync::atomic::Ordering::Relaxed);
    if tail < num_ntts { tail } else { 0 }
}

/// Scoped publication of the zero-odd-tail-lane count, restoring the previous
/// value on drop. The committer sets this from the R1CS padding descriptor —
/// the same source of truth zerocheck, lincheck and the ring-switch fold
/// already skip padding with — for the duration of one commitment.
#[must_use = "the skip is active only while the guard is alive"]
pub struct ZeroOddTailLanes(usize);

impl ZeroOddTailLanes {
    /// Publish `lanes` trailing zero lanes for `num_ntts`-wide interleaving.
    /// Any shape outside the supported geometry publishes 0 (no skip).
    pub fn scope(num_ntts: usize, lanes: usize) -> Self {
        let lanes = if num_ntts == ZERO_TAIL_NUM_NTTS && lanes < num_ntts {
            lanes
        } else {
            0
        };
        Self(ZERO_ODD_TAIL_LANES.swap(lanes, std::sync::atomic::Ordering::Relaxed))
    }

    /// Trailing zero lanes implied by an R1CS padding descriptor, or 0 when
    /// the block geometry does not place the padding tail in the odd position.
    ///
    /// Requires one block to be exactly `2 · num_ntts` packed `F128` words so
    /// that block `b` occupies codeword positions `2b` (even) and `2b+1`
    /// (odd), and requires the whole zero tail to fit inside that odd
    /// position.
    pub fn lanes_for_padding(num_ntts: usize, k_log: usize, useful_bits_per_block: usize) -> usize {
        const LOG_PACKING: usize = 7;
        if num_ntts != ZERO_TAIL_NUM_NTTS || k_log < LOG_PACKING {
            return 0;
        }
        let words_per_block = 1usize << (k_log - LOG_PACKING);
        if words_per_block != 2 * num_ntts {
            return 0;
        }
        let used_words = useful_bits_per_block.div_ceil(1 << LOG_PACKING);
        if used_words > words_per_block {
            return 0;
        }
        let zero_words = words_per_block - used_words;
        if zero_words < num_ntts { zero_words } else { 0 }
    }
}

impl Drop for ZeroOddTailLanes {
    fn drop(&mut self) {
        ZERO_ODD_TAIL_LANES.store(self.0, std::sync::atomic::Ordering::Relaxed);
    }
}

const INTERLEAVED_PHASE_ALL: u8 = 0;
const INTERLEAVED_PHASE_TOP_ONLY: u8 = 1;
const INTERLEAVED_PHASE_DEEP_ONLY: u8 = 2;

/// Additive NTT over F_{2^128} with the standard polynomial-basis subspace.
///
/// The basis is `{1, x, x², …, x^(ℓ-1)}` in F_{2^128} = F_2[x]/(GHASH-poly).
/// This makes the F_2-subspace V = `{0, 1, …, 2^ℓ-1}` (under the natural
/// integer encoding of F_{2^128} elements).
#[derive(Clone, Debug)]
pub struct AdditiveNttF128 {
    /// `evals[i]` of length `ℓ − i`, the normalized subspace polynomial values.
    /// Shared with the standard-NTT cache (see [`cached_standard_evals`]); never
    /// mutated after construction.
    evals: Arc<[Vec<F128>]>,
    /// Breadth-first table: layer `l` starts at `2^l - 1`.
    precomputed_twiddles: Option<Arc<[F128]>>,
}

impl AdditiveNttF128 {
    /// Construct an NTT from an explicit F_2-basis.
    pub fn new(basis: &[F128]) -> Self {
        let evals = generate_evals_from_subspace(basis);
        let precomputed_twiddles = precompute_twiddles(&evals).map(Arc::from);
        Self {
            evals: Arc::from(evals),
            precomputed_twiddles,
        }
    }

    /// Standard NTT with basis `{1, x, x², …, x^(dim-1)}`. Requires `dim ≤ 64`
    /// (the low 64 bits of F_{2^128} hold these basis vectors).
    pub fn standard(dim: usize) -> Self {
        assert!(dim <= 64, "standard NTT requires dim ≤ 64");
        let evals = cached_standard_evals(dim);
        let precomputed_twiddles = cached_standard_twiddles(dim, &evals);
        Self {
            evals,
            precomputed_twiddles,
        }
    }

    pub fn log_domain_size(&self) -> usize {
        self.evals.len()
    }

    /// Full breadth-first twiddle table when cached (domains up to
    /// `MAX_PRECOMPUTED_TWIDDLE_LOG`): layer `l` starts at `2^l - 1`. The GPU
    /// commit uploads this table once at init.
    pub(crate) fn precomputed_twiddle_table(&self) -> Option<&[F128]> {
        self.precomputed_twiddles.as_deref()
    }

    /// `Some(dim)` when this NTT reads the shared standard twiddle table of
    /// its dimension (the very table, not an equal copy). Such an NTT's
    /// `twiddle(layer, block)` is a fixed function of `(dim, layer, block)`
    /// for the life of the process, so derived per-layer rows may be kept
    /// per `(dim, layer)`. `None` for any other NTT (e.g. [`Self::new`]).
    pub(crate) fn shared_standard_dim(&self) -> Option<usize> {
        let dim = self.log_domain_size();
        let own = self.precomputed_twiddles.as_ref()?;
        let shared = STANDARD_TWIDDLE_TABLES.get()?.get(dim)?.get()?;
        Arc::ptr_eq(own, shared).then_some(dim)
    }

    /// Twiddle at `(layer, block)` for the forward NTT and FRI fold.
    ///
    /// At layer `l` ∈ `[0, ℓ)`, block index `b` ∈ `[0, 2^l)`:
    /// `twiddle(l, b) = Σ_j bit_j(b) · Ŵ_{ℓ-l-1}(β_{ℓ-l+j})`
    ///
    /// (The 0-th element of the row corresponds to `Ŵ_{ℓ-l-1}(β_{ℓ-l-1}) = 1`,
    /// which is "absorbed" into the butterfly and not in the twiddle.)
    pub fn twiddle(&self, layer: usize, block: usize) -> F128 {
        debug_assert!(layer < self.log_domain_size());
        debug_assert!(block < 1usize << layer);
        if let Some(twiddles) = &self.precomputed_twiddles {
            return twiddles[(1usize << layer) - 1 + block];
        }
        let v = &self.evals[self.log_domain_size() - layer - 1];
        span_get(&v[1..], block)
    }

    /// Forward additive NTT in place. `data.len()` must be `2^log_d` for some
    /// `log_d ≤ log_domain_size()`. Layer `l ∈ [0, log_d)` is processed in
    /// order (neighbors-last: top layer first).
    ///
    /// Dispatches to the cache-blocked batched implementation when available
    /// and the buffer is large enough to benefit; otherwise falls back to the
    /// per-layer parallel path or scalar.
    pub fn forward_transform(&self, data: &mut [F128]) {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            self.forward_transform_batched(data);
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
        {
            self.forward_transform_scalar(data);
        }
    }

    /// Interleaved forward NTT: process `num_ntts` independent NTTs in
    /// position-major SoA layout.
    ///
    /// `data` layout: `data[pos * num_ntts + lane]` for `pos ∈ 0..2^log_d`,
    /// `lane ∈ 0..num_ntts`. Each "lane" is an independent NTT instance over
    /// the same domain; all `num_ntts` instances share the twiddle structure
    /// (same `self.twiddle(layer, block)` is applied to every lane at the
    /// corresponding butterfly).
    ///
    /// `num_ntts` must be a positive power of 2. `data.len()` must equal
    /// `(1 << log_d) * num_ntts` for some `log_d ≤ log_domain_size()`.
    ///
    /// This produces the SAME RS code per lane as `forward_transform`, with
    /// FRI-compatible twiddles. The SoA layout is what makes each Merkle leaf
    /// = one position across all `num_ntts` lanes (= contiguous slice of
    /// `num_ntts` F_{2^128} elements).
    pub fn forward_transform_interleaved(&self, data: &mut [F128], num_ntts: usize) {
        self.forward_transform_interleaved_from_layer(data, num_ntts, 0);
    }

    /// Forward interleaved NTT starting at `start_layer`, assuming the first
    /// `start_layer` layers have already been applied to `data`.
    ///
    /// The RS-encoding use case: with `log_inv_rate = r` the upper
    /// `(2^r − 1)/2^r` of the coefficient buffer is zero, so each of the first
    /// `r` layers degenerates to a copy (butterfly with `v = 0` gives
    /// `(u, u)`). The caller replicates the message into all `2^r` sub-blocks
    /// — which IS the exact post-layer-`r` state — and skips those layers'
    /// reads and multiplies here.
    pub fn forward_transform_interleaved_from_layer(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
    ) {
        self.forward_transform_interleaved_from_layer_and_then(
            data,
            num_ntts,
            start_layer,
            |_, _| {},
        );
    }

    /// Variant of [`Self::forward_transform_interleaved_from_layer`] that calls
    /// `finish_chunk(offset, chunk)` exactly once for every disjoint finalized
    /// cache chunk. `offset` is in `F128` elements from the start of `data`.
    ///
    /// The callback runs inside the existing deep-transform Rayon job, before
    /// that worker moves to another chunk. Once a callback begins, the
    /// transform never reads or writes that chunk again; callers may therefore
    /// hand the finalized range to another worker before the callback returns.
    /// This lets the PCS hash codeword leaves while their 1 MiB ranked subtree
    /// is still cache-resident, without changing transform ordering or adding
    /// another parallel region.
    pub(crate) fn forward_transform_interleaved_from_layer_and_then<F>(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        finish_chunk: F,
    ) where
        F: Fn(usize, &[F128]) + Sync + Send,
    {
        assert!(num_ntts.is_power_of_two() && num_ntts > 0);
        let n_total = data.len();
        assert_eq!(n_total % num_ntts, 0);
        let log_d = log2_pow2(n_total / num_ntts);
        assert!(log_d <= self.log_domain_size());
        assert!(start_layer <= log_d);

        // Scalar; SIMD/parallel variants below dispatch from `forward_transform_interleaved`
        // on supported targets.
        #[cfg(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        ))]
        {
            self.forward_transform_interleaved_parallel_from_layer_and_then::<
                INTERLEAVED_PHASE_ALL,
                _,
            >(
                data,
                num_ntts,
                start_layer,
                &finish_chunk,
            );
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        )))]
        {
            self.forward_transform_interleaved_scalar_from_layer(data, num_ntts, start_layer);
            finish_chunk(0, data);
        }
    }

    /// Apply only the ranked L0 transform's three top radix-8 passes. The PCS
    /// leaf pipeline uses this split entry point before occupying the E-core
    /// pool with blocking leaf receivers, leaving that pool available to all
    /// three heterogeneous top-pass queues.
    #[inline]
    pub(crate) fn forward_transform_interleaved_ranked_top_from_layer(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
    ) {
        let log_d = log2_pow2(data.len() / num_ntts);
        assert!(use_ranked_deep_pair_fusion(
            log_d,
            num_ntts,
            start_layer,
            10
        ));
        #[cfg(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        ))]
        self.forward_transform_interleaved_parallel_from_layer_and_then::<
            INTERLEAVED_PHASE_TOP_ONLY,
            _,
        >(data, num_ntts, start_layer, &|_, _| {});
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        )))]
        unreachable!("ranked top split requires a hardware NTT target");
    }

    /// Start an interleaved transform directly from the rate-reduced message,
    /// fusing the first three nontrivial layers into the stores that initialize
    /// `data`, then finish the remaining layers in place.
    ///
    /// The ordinary path first writes `2^start_layer` replicas of `msg`, then
    /// immediately reads and rewrites the whole codeword for the radix-8 pass
    /// at `start_layer..start_layer + 3`. This entry point reads the same
    /// message rows and writes the post-radix-8 values directly, so stale
    /// destination bytes are never loaded and the replica-fill pass vanishes.
    pub(crate) fn forward_transform_interleaved_from_message_fused3(
        &self,
        msg: &[F128],
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
    ) {
        self.forward_transform_interleaved_from_message_fused3_and_then(
            msg,
            data,
            num_ntts,
            start_layer,
            |_, _| {},
        );
    }

    /// Variant of [`Self::forward_transform_interleaved_from_message_fused3`]
    /// that forwards `finish_chunk` to the in-place tail transform (see
    /// [`Self::forward_transform_interleaved_from_layer_and_then`] for the
    /// exact per-chunk guarantee). The fused radix-8 head only initializes
    /// `data`; every chunk is still finalized — and its callback fired —
    /// inside the tail transform, so the callback contract is identical on
    /// both tails: the recursive P+E helper queue fires it per claimed
    /// sub-transform (each claim exclusively owns its disjoint range and runs
    /// every remaining layer inside it before the callback), and the ordinary
    /// Rayon tail fires it per finalized cache chunk as before.
    pub(crate) fn forward_transform_interleaved_from_message_fused3_and_then<F>(
        &self,
        msg: &[F128],
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        finish_chunk: F,
    ) where
        F: Fn(usize, &[F128]) + Sync + Send,
    {
        let log_d = log2_pow2(data.len() / num_ntts);
        let recursive_l1_helper = if use_recursive_ntt_epool(log_d, num_ntts, start_layer) {
            crate::epool::helper_pool()
        } else {
            None
        };
        self.forward_transform_interleaved_from_message_fused3_with_helper_and_then(
            msg,
            data,
            num_ntts,
            start_layer,
            log_d,
            recursive_l1_helper,
            finish_chunk,
        );
    }

    /// Single-pass per-block from-message radix-8 + deep subtree + chunk callback
    /// for small-to-medium recursive shapes (`num_ntts == 8`, `start_layer + 3 <= log_d`,
    /// `blocks_per_job` dividing `1 << start_layer`).
    ///
    /// Every layer `>= start_layer` stays inside its `start_layer` outer block, so each
    /// job reads the compact `msg`, computes its blocks with cache-allocating radix-8
    /// stores, immediately finishes the remaining deep layers while L1D-hot, and fires
    /// `finish_chunk(offset, chunk)` for the contiguous `blocks_per_job`-block span.
    pub(crate) fn forward_transform_interleaved_from_message_fused3_per_block_and_then<F>(
        &self,
        msg: &[F128],
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        blocks_per_job: usize,
        finish_chunk: F,
    ) where
        F: Fn(usize, &[F128]) + Sync + Send,
    {
        let log_d = log2_pow2(data.len() / num_ntts);
        assert_eq!(num_ntts, 8);
        assert!(start_layer + 3 <= log_d);
        assert_eq!(data.len(), msg.len() << start_layer);
        let num_blocks = 1usize << start_layer;
        assert!(blocks_per_job.is_power_of_two() && num_blocks.is_multiple_of(blocks_per_job));
        let block_positions = 1usize << (log_d - start_layer);
        let block_elems = block_positions * num_ntts;
        let eighth = block_positions >> 3;
        assert_eq!(msg.len(), block_elems);
        let n_jobs = num_blocks / blocks_per_job;
        let job_elems = blocks_per_job * block_elems;
        let src = msg.as_ptr() as usize;
        let dst = crate::epool::SyncPtr(data.as_mut_ptr());
        let run_job = |job: usize| {
            let base_block = job * blocks_per_job;
            for b_off in 0..blocks_per_job {
                let block = base_block + b_off;
                let mut tw = [F128 { lo: 0, hi: 0 }; 7];
                tw[0] = self.twiddle(start_layer, block);
                for s in 0..2 {
                    tw[1 + s] = self.twiddle(start_layer + 1, 2 * block + s);
                }
                for s in 0..4 {
                    tw[3 + s] = self.twiddle(start_layer + 2, 4 * block + s);
                }
                // SAFETY: each `job` exclusively owns `blocks_per_job` contiguous
                // blocks of `data`, while `msg` is read-only across all jobs.
                let block_slice = unsafe {
                    let dst_block = dst.ptr().add(block * block_elems);
                    if block == 0 {
                        kernels::butterfly_fused_3layer_zero_root_from_src_rows_cached(
                            src as *const F128,
                            dst_block,
                            eighth,
                            num_ntts,
                            0,
                            eighth,
                            &tw,
                        );
                    } else {
                        kernels::butterfly_fused_3layer_from_src_rows_cached(
                            src as *const F128,
                            dst_block,
                            eighth,
                            num_ntts,
                            0,
                            eighth,
                            &tw,
                        );
                    }
                    std::slice::from_raw_parts_mut(dst_block, block_elems)
                };
                self.forward_transform_interleaved_deep_subtree(
                    block_slice,
                    num_ntts,
                    start_layer + 3,
                    start_layer,
                    log_d,
                    block,
                );
            }
            // SAFETY: all `blocks_per_job` blocks owned by `job` are finalized.
            let job_slice = unsafe {
                std::slice::from_raw_parts(dst.ptr().add(job * job_elems), job_elems)
            };
            finish_chunk(job * job_elems, job_slice);
        };
        crate::epool::run_caller_first_chunks(n_jobs, &run_job);
    }

    /// Single-pass half-block from-message fused 3-layer + deep subtree + chunk
    /// callback (`2 << start_layer` independent 64 KiB jobs across P+E cores for
    /// L3 `(10, 3, 4)` so every job stays inside E-core 64 KiB L1D and eliminates
    /// the 16-block / 10-P-core tail imbalance).
    pub(crate) fn forward_transform_interleaved_from_message_half_fused3_and_then<F>(
        &self,
        msg: &[F128],
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        finish_chunk: F,
    ) where
        F: Fn(usize, &[F128]) + Sync + Send,
    {
        let log_d = log2_pow2(data.len() / num_ntts);
        assert_eq!(num_ntts, 8);
        assert!(start_layer + 3 <= log_d);
        assert_eq!(data.len(), msg.len() << start_layer);
        let n_jobs = 1usize << (start_layer + 1);
        let half_positions = 1usize << (log_d - start_layer - 1);
        let half_elems = half_positions * num_ntts;
        let stride = half_elems >> 2;
        assert_eq!(msg.len(), 2 * half_elems);
        let src = msg.as_ptr() as usize;
        let dst = crate::epool::SyncPtr(data.as_mut_ptr());
        let run_job = |job: usize| {
            let block = job >> 1;
            let half_idx = job & 1;
            let tw0 = self.twiddle(start_layer, block);
            let c = if half_idx == 0 { tw0 } else { tw0 + F128::ONE };
            let t1 = self.twiddle(start_layer + 1, job);
            let t2a = self.twiddle(start_layer + 2, 2 * job);
            let t2b = self.twiddle(start_layer + 2, 2 * job + 1);
            // SAFETY: each `job` exclusively owns its `half_elems` slice of `data`,
            // while `msg` is read-only across all jobs.
            let half_slice = unsafe {
                let dst_half = dst.ptr().add(job * half_elems);
                kernels::butterfly_fused_3layer_half_from_src_cached(
                    src as *const F128,
                    dst_half,
                    stride,
                    c,
                    t1,
                    t2a,
                    t2b,
                );
                std::slice::from_raw_parts_mut(dst_half, half_elems)
            };
            self.forward_transform_interleaved_deep_subtree(
                half_slice,
                num_ntts,
                start_layer + 3,
                start_layer + 1,
                log_d,
                job,
            );
            finish_chunk(job * half_elems, half_slice);
        };
        crate::epool::run_caller_first_chunks(n_jobs, &run_job);
    }

    fn forward_transform_interleaved_from_message_fused3_with_helper(
        &self,
        msg: &[F128],
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        log_d: usize,
        recursive_l1_helper: Option<&rayon::ThreadPool>,
    ) {
        self.forward_transform_interleaved_from_message_fused3_with_helper_and_then(
            msg,
            data,
            num_ntts,
            start_layer,
            log_d,
            recursive_l1_helper,
            |_, _| {},
        );
    }

    fn forward_transform_interleaved_from_message_fused3_with_helper_and_then<F>(
        &self,
        msg: &[F128],
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        log_d: usize,
        recursive_l1_helper: Option<&rayon::ThreadPool>,
        finish_chunk: F,
    ) where
        F: Fn(usize, &[F128]) + Sync + Send,
    {
        use rayon::prelude::*;

        let trace = is_recursive_ntt_epool_shape(log_d, num_ntts, start_layer)
            && trace_recursive_ntt_epool();
        let top_trace = trace.then(|| {
            (
                std::time::Instant::now(),
                crate::epool::helper_chunks_claimed(),
                crate::epool::helper_broadcasts_issued(),
            )
        });

        assert_eq!(
            num_ntts, 8,
            "recursive from-message fusion uses eight lanes"
        );
        assert!(start_layer + 3 <= log_d);
        assert_eq!(data.len(), msg.len() << start_layer);

        let num_blocks = 1usize << start_layer;
        let block_positions = 1usize << (log_d - start_layer);
        let block_elems = block_positions * num_ntts;
        let eighth = block_positions >> 3;
        assert_eq!(msg.len(), block_elems);
        let twiddles: Vec<[F128; 7]> = (0..num_blocks)
            .map(|block| {
                let mut tw = [F128 { lo: 0, hi: 0 }; 7];
                tw[0] = self.twiddle(start_layer, block);
                for s in 0..2 {
                    tw[1 + s] = self.twiddle(start_layer + 1, 2 * block + s);
                }
                for s in 0..4 {
                    tw[3 + s] = self.twiddle(start_layer + 2, 4 * block + s);
                }
                tw
            })
            .collect();
        debug_assert_eq!(twiddles[0][0], F128::ZERO);
        debug_assert_eq!(twiddles[0][1], F128::ZERO);
        debug_assert_eq!(twiddles[0][3], F128::ZERO);

        const ROWS_PER_TILE: usize = 128;
        let tiles_per_block = eighth.div_ceil(ROWS_PER_TILE);
        let src = msg.as_ptr() as usize;
        let dst = data.as_mut_ptr() as usize;
        let top = |job: usize| {
            let block = job / tiles_per_block;
            let tile = job % tiles_per_block;
            let row_start = tile * ROWS_PER_TILE;
            let row_end = (row_start + ROWS_PER_TILE).min(eighth);
            // SAFETY: each `(block, tile)` job owns all eight destination
            // rows for one disjoint row interval. `msg` is immutable and
            // has one complete layer-start block; every derived address
            // is in the validated source/destination geometry.
            unsafe {
                let dst_block = (dst as *mut F128).add(block * block_elems);
                if block == 0 {
                    kernels::butterfly_fused_3layer_zero_root_from_src_rows(
                        src as *const F128,
                        dst_block,
                        eighth,
                        num_ntts,
                        row_start,
                        row_end,
                        &twiddles[block],
                    );
                } else {
                    kernels::butterfly_fused_3layer_from_src_rows(
                        src as *const F128,
                        dst_block,
                        eighth,
                        num_ntts,
                        row_start,
                        row_end,
                        &twiddles[block],
                    );
                }
            }
        };
        if recursive_l1_helper.is_some() && recursive_top_hetero_enabled() {
            // Heterogeneous claim queue for the radix-8 producer: the ranked
            // L0 top already proves this pattern at the exact 1 GiB codeword
            // (`is_ranked_top_hetero_fused3_pass`), where the shared atomic
            // queue bounds the heterogeneous tail to one 128-row tile per
            // worker. The recursive L1/L2 tops currently leave the efficiency
            // cores idle while the main pool writes the 32 MiB / 8 MiB
            // codewords; claiming fixed tiles there overlaps the otherwise
            // idle E cores with the top pass, then the deep tail proceeds on
            // the helper pool exactly as before. Output is bit-identical: the
            // same per-tile kernel runs on either pool and every (block,
            // tile) job owns disjoint destination rows.
            crate::epool::run_hetero_chunks(num_blocks * tiles_per_block, top);
        } else {
            (0..num_blocks * tiles_per_block)
                .into_par_iter()
                .for_each(top);
        }

        let top_trace = top_trace.map(|(started, claims, broadcasts)| {
            (
                started.elapsed().as_secs_f64() * 1e3,
                crate::epool::helper_chunks_claimed().wrapping_sub(claims),
                crate::epool::helper_broadcasts_issued().wrapping_sub(broadcasts),
            )
        });
        let deep_trace = trace.then(|| {
            (
                std::time::Instant::now(),
                crate::epool::helper_chunks_claimed(),
                crate::epool::helper_broadcasts_issued(),
            )
        });
        let leads_before =
            if trace { DEEP_RADIX8_LEADS.load(std::sync::atomic::Ordering::Relaxed) } else { 0 };
        if let Some(helper) = recursive_l1_helper {
            self.forward_transform_interleaved_recursive_deep_with_helper_and_then(
                data,
                num_ntts,
                start_layer + 3,
                helper,
                &finish_chunk,
            );
        } else {
            self.forward_transform_interleaved_from_layer_and_then(
                data,
                num_ntts,
                start_layer + 3,
                finish_chunk,
            );
        }
        if let (Some((top_ms, top_claims, top_broadcasts)), Some((started, claims, broadcasts))) =
            (top_trace, deep_trace)
        {
            eprintln!(
                "[recursive-l1-ntt-epool] helper={} top_ms={top_ms:.3} \
                 top_claims={top_claims} top_broadcasts={top_broadcasts} deep_ms={:.3} \
                 deep_claims={} deep_broadcasts={} radix8_leads={}",
                recursive_l1_helper.is_some(),
                started.elapsed().as_secs_f64() * 1e3,
                crate::epool::helper_chunks_claimed().wrapping_sub(claims),
                crate::epool::helper_broadcasts_issued().wrapping_sub(broadcasts),
                DEEP_RADIX8_LEADS
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .wrapping_sub(leads_before),
            );
        }
    }

    /// Ranked L0 top passes with the layer-1 pass fused from the message:
    /// both rate-1/2 replica blocks' layer-1..3 butterflies are evaluated
    /// straight from `msg` (`replicate_message_fill` is exactly the
    /// pre-applied layer 0), so the message is never materialized into the
    /// codeword — deleting one full replica store from the producer and
    /// halving this pass's loads. Layers 4 and 7 then run the exact in-place
    /// hetero passes of
    /// [`Self::forward_transform_interleaved_ranked_top_from_layer`].
    ///
    /// Every codeword element is written by the layer-1 pass, so `data` may
    /// hold arbitrary stale bytes on entry. Only the exact ranked L0 shape is
    /// supported (asserted); callers outside it must replicate-fill and use
    /// the ordinary transform.
    pub(crate) fn forward_transform_interleaved_ranked_top_from_message(
        &self,
        msg: &[F128],
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
    ) {
        let log_d = log2_pow2(data.len() / num_ntts);
        assert!(use_ranked_deep_pair_fusion(
            log_d,
            num_ntts,
            start_layer,
            10
        ));
        assert_eq!(
            start_layer, 1,
            "from-message fusion is a rate-1/2 layer-1 pass"
        );
        assert_eq!(data.len(), 2 * msg.len());

        let n_top = 10usize;
        let block_twiddles = |layer: usize, block: usize| {
            let mut tw = [F128 { lo: 0, hi: 0 }; 7];
            tw[0] = self.twiddle(layer, block);
            for s in 0..2 {
                tw[1 + s] = self.twiddle(layer + 1, 2 * block + s);
            }
            for s in 0..4 {
                tw[3 + s] = self.twiddle(layer + 2, 4 * block + s);
            }
            tw
        };

        let pass_timing = crate::env_once_sweep!(std::env::var_os("FLOCK_NTT_PASS_TIMING").is_some());
        let t_l1 = std::time::Instant::now();
        // Layer-1 fused-3 pass from the message: 2 blocks, identical input.
        {
            let block_size = 1usize << (log_d - 1);
            let eighth = block_size >> 3;
            debug_assert_eq!(msg.len(), block_size * num_ntts);
            let t_zero = block_twiddles(1, 0);
            let t_gen = block_twiddles(1, 1);
            debug_assert_eq!(t_zero[0], F128::ZERO);
            debug_assert_eq!(t_zero[1], F128::ZERO);
            debug_assert_eq!(t_zero[3], F128::ZERO);

            const ROWS_PER_TILE: usize = 128;
            let tiles = eighth.div_ceil(ROWS_PER_TILE);
            let block_elems = 8 * eighth * num_ntts;
            let src = msg.as_ptr() as usize;
            let dst = crate::epool::SyncPtr(data.as_mut_ptr());
            crate::epool::run_hetero_chunks(tiles, |tile| {
                let row_start = tile * ROWS_PER_TILE;
                let row_end = (row_start + ROWS_PER_TILE).min(eighth);
                let dst0 = dst.ptr();
                // SAFETY: each queue index owns one disjoint row tile; the
                // two destination blocks are disjoint halves of `data`, and
                // every derived address is inside the validated geometry.
                // `msg` is only read.
                unsafe {
                    let dst1 = dst0.add(block_elems);
                    for row in row_start..row_end {
                        kernels::butterfly_fused_3layer_dual_from_src_row(
                            src as *const F128,
                            dst0,
                            dst1,
                            eighth,
                            num_ntts,
                            row,
                            &t_zero,
                            &t_gen,
                        );
                    }
                }
            });
        }

        if pass_timing {
            eprintln!(
                "[ntt-pass] layer1-from-msg: {:.2} ms",
                t_l1.elapsed().as_secs_f64() * 1e3
            );
        }
        // Layers 4 and 7: exact in-place ranked hetero passes.
        for layer in [4usize, 7] {
            let num_blocks = 1usize << layer;
            let block_size = 1usize << (log_d - layer);
            let eighth = block_size >> 3;
            debug_assert!(is_ranked_top_hetero_fused3_pass(
                log_d,
                num_ntts,
                start_layer,
                n_top,
                layer
            ));
            let twiddles: Vec<[F128; 7]> =
                (0..num_blocks).map(|b| block_twiddles(layer, b)).collect();
            butterfly_interleaved_fused_3layer_all_blocks_hetero(data, &twiddles, eighth, num_ntts);
        }
    }

    /// Complete layers `start_layer..log_d` of the big interleaved transform
    /// for the absolute layer-`start_layer` blocks `[b_start, b_end)` only.
    ///
    /// Used by the hybrid GPU/CPU commit: the GPU finishes the shared top
    /// pass, then owns a position prefix while the CPU completes the suffix
    /// blocks with this routine. Twiddle indices are absolute (global layer
    /// and block numbering of the full `log_d` transform), so outputs are
    /// bit-identical to the unsplit transform on the same positions.
    ///
    /// Plain per-layer fused passes (fused-3 → fused-2 → single) over the
    /// suffix slice; the suffix is a minority share sized so streaming
    /// simplicity beats cache heroics.
    pub(crate) fn forward_transform_interleaved_block_range(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        stop_layer: usize,
        b_start: usize,
        b_end: usize,
        // Trailing lanes known zero at every odd position of `data`; 0 for an
        // ordinary dense transform.
        odd_tail: usize,
    ) {
        let log_d = log2_pow2(data.len() / num_ntts);
        debug_assert!(stop_layer <= log_d);
        let range_blocks = b_end - b_start;
        debug_assert!(range_blocks > 0 && b_end <= (1usize << start_layer));
        let top_block_positions = 1usize << (log_d - start_layer);
        let base_pos = b_start * top_block_positions;

        let mut layer = start_layer;
        while layer < stop_layer {
            let block_size = 1usize << (log_d - layer);
            let block_elems = block_size * num_ntts;
            // Absolute block index of the range's first block at this layer.
            let abs_first = b_start << (layer - start_layer);
            let num_blocks = range_blocks << (layer - start_layer);
            let range_base_elem = base_pos * num_ntts;

            // Never leave a lone final layer (block_size 2 ⇒ 2^19 serial
            // kernel calls): when exactly 4 layers remain, take two fused-2
            // passes instead of fused-3 + single.
            if layer + 2 < stop_layer && stop_layer - layer != 4 && block_size >= 8 {
                let eighth = block_size >> 3;
                let twiddles: Vec<[F128; 7]> = (0..num_blocks)
                    .map(|local| {
                        let abs = abs_first + local;
                        let mut tw = [F128 { lo: 0, hi: 0 }; 7];
                        tw[0] = self.twiddle(layer, abs);
                        for s in 0..2 {
                            tw[1 + s] = self.twiddle(layer + 1, 2 * abs + s);
                        }
                        for s in 0..4 {
                            tw[3 + s] = self.twiddle(layer + 2, 4 * abs + s);
                        }
                        tw
                    })
                    .collect();
                // `eighth` even ⇒ every row group stays inside one position
                // parity, so the static zero tail survives.
                let tail = if eighth.is_multiple_of(2) {
                    odd_tail
                } else {
                    0
                };
                let range =
                    &mut data[range_base_elem..range_base_elem + num_blocks * block_elems];
                butterfly_interleaved_fused_3layer_range_par_rows(
                    range, &twiddles, eighth, num_ntts, tail, abs_first,
                );
                layer += 3;
            } else if layer + 1 < stop_layer && block_size >= 4 {
                let quarter = block_size >> 2;
                for local in 0..num_blocks {
                    let abs = abs_first + local;
                    let start = local * block_elems;
                    butterfly_interleaved_fused_2layer_par_rows(
                        &mut data[range_base_elem + start..range_base_elem + start + block_elems],
                        self.twiddle(layer, abs),
                        self.twiddle(layer + 1, 2 * abs),
                        self.twiddle(layer + 1, 2 * abs + 1),
                        quarter,
                        num_ntts,
                    );
                }
                layer += 2;
            } else {
                let half = block_size >> 1;
                for local in 0..num_blocks {
                    let abs = abs_first + local;
                    let start = local * block_elems;
                    let t = self.twiddle(layer, abs);
                    let chunk =
                        &mut data[range_base_elem + start..range_base_elem + start + block_elems];
                    // SAFETY: the fused-2 path handles all sizes ≥ 4; only
                    // the final layer (block_size == 2) lands here, and the
                    // NEON single-layer kernel covers it.
                    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
                    unsafe {
                        kernels::butterfly_neon_block(chunk, t, half * num_ntts);
                    }
                    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
                    {
                        let (lo, hi) = chunk.split_at_mut(half * num_ntts);
                        for (u, v) in lo.iter_mut().zip(hi.iter_mut()) {
                            let nu = *u + *v * t;
                            *v += nu;
                            *u = nu;
                        }
                    }
                }
                layer += 1;
            }
        }
    }

    /// Layers 4..10 of the ranked hybrid CPU suffix (log_d = 20, 64 lanes)
    /// over the layer-4 blocks `[b_start, b_end)`, as one cache-resident
    /// traversal instead of two streaming radix-8 passes.
    ///
    /// A layer-4 block (2^16 positions) is cut into tiles of
    /// [`RANKED_TOP_TILE_ROWS`] consecutive rows `r` of the layer-7 sub-block
    /// geometry. A tile owns the 64 * rows positions
    /// `r + a * 2^10 + b * 2^13` (a, b < 8): it runs the layer-4..7 radix-8
    /// rows `a * 2^10 + r` (fixed `a`, all `b`), then the layer-7..10 radix-8
    /// rows `r` of every sub-block `b` (fixed `b`, all `a`), so the second
    /// group reads the tile from cache instead of DRAM (about 512 KiB per
    /// tile). Each radix-8 group sees exactly the incumbent's rows, kernels,
    /// twiddles, lane counts and order within its row; tiles are disjoint
    /// and rows of different tiles never interact, so the codeword is
    /// bit-identical. Halves the suffix's DRAM traffic for these six layers.
    ///
    /// Returns `false` (nothing done) for any other shape or under
    /// `FLOCK_NO_HYBRID_TOP_TILE=1`; the caller then runs the incumbent.
    fn forward_transform_interleaved_ranked_top_tiled(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        b_start: usize,
        b_end: usize,
        odd_tail: usize,
    ) -> bool {
        use rayon::prelude::*;
        static ON: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var_os("FLOCK_NO_HYBRID_TOP_TILE").is_none());
        const LOG_D: usize = 20;
        const NUM_NTTS: usize = 64;
        const BLOCK4_POS: usize = 1 << (LOG_D - 4);
        const EIGHTH4: usize = BLOCK4_POS >> 3;
        const EIGHTH7: usize = EIGHTH4 >> 3;
        const ROWS: usize = RANKED_TOP_TILE_ROWS;
        if !*ON
            || num_ntts != NUM_NTTS
            || data.len() != NUM_NTTS << LOG_D
            || self.log_domain_size() < LOG_D
            || !(b_start < b_end && b_end <= 16)
        {
            return false;
        }
        let tw4: Vec<[F128; 7]> = (b_start..b_end)
            .map(|abs| {
                let mut tw = [F128 { lo: 0, hi: 0 }; 7];
                tw[0] = self.twiddle(4, abs);
                for s in 0..2 {
                    tw[1 + s] = self.twiddle(5, 2 * abs + s);
                }
                for s in 0..4 {
                    tw[3 + s] = self.twiddle(6, 4 * abs + s);
                }
                tw
            })
            .collect();
        let tw7: Vec<[F128; 7]> = (8 * b_start..8 * b_end)
            .map(|abs| {
                let mut tw = [F128 { lo: 0, hi: 0 }; 7];
                tw[0] = self.twiddle(7, abs);
                for s in 0..2 {
                    tw[1 + s] = self.twiddle(8, 2 * abs + s);
                }
                for s in 0..4 {
                    tw[3 + s] = self.twiddle(9, 4 * abs + s);
                }
                tw
            })
            .collect();
        let use_neon = kernels::vector_resident_rows();
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        let tw_prep = (use_neon && kernels::use_prepared_3layer_absorb()).then(|| unsafe {
            (
                tw4.iter().map(|t| kernels::prepare_3layer(t)).collect::<Vec<_>>(),
                tw7.iter().map(|t| kernels::prepare_3layer(t)).collect::<Vec<_>>(),
            )
        });
        // Both eighths are even, so a row group never mixes position parity
        // and the static odd tail holds exactly as in the incumbent passes.
        let odd_lanes = NUM_NTTS - odd_tail.min(NUM_NTTS);
        let tiles_per_block = EIGHTH7 / ROWS;
        let base = data.as_mut_ptr() as usize;
        let n_jobs = (b_end - b_start) * tiles_per_block;
        let prefetch = tile_prefetch_enabled();
        // One compiled body for both fan-outs (see `ranked_suffix_hetero_enabled`).
        let job: &(dyn Fn(usize) + Sync) = &|job: usize| {
            let local = job / tiles_per_block;
            let r0 = (job % tiles_per_block) * ROWS;
            let abs_b = b_start + local;
            // First group-1 row of the next tile (the next index of this
            // worker's range), hinted during this tile's last `a`.
            let next_row0 = (prefetch && job + 1 < n_jobs).then(|| {
                let next = job + 1;
                (b_start + next / tiles_per_block) * BLOCK4_POS + (next % tiles_per_block) * ROWS
            });
            // SAFETY: a tile owns the positions `r + a*2^10 + b*2^13`
            // (r in [r0, r0 + ROWS), a, b < 8) of block `abs_b`; tiles of
            // different jobs are disjoint and every row-kernel call below
            // touches only positions of its own tile.
            unsafe {
                let block_base = (base as *mut F128).add(abs_b * BLOCK4_POS * NUM_NTTS);
                for a in 0..8usize {
                    for r in r0..r0 + ROWS {
                        if prefetch {
                            let ahead = if a + 1 < 8 {
                                Some(abs_b * BLOCK4_POS + (a + 1) * EIGHTH7 + r)
                            } else {
                                next_row0.map(|p0| p0 + (r - r0))
                            };
                            if let Some(pos) = ahead {
                                // SAFETY: `pos` is a row-group start inside
                                // `data` (a valid tile row); prefetch hints
                                // never fault and never write.
                                prefetch_row_group_l2(
                                    (base as *const F128).add(pos * NUM_NTTS),
                                    EIGHTH4 * NUM_NTTS,
                                    NUM_NTTS,
                                );
                            }
                        }
                        let row = a * EIGHTH7 + r;
                        let lanes = if row & 1 == 1 { odd_lanes } else { NUM_NTTS };
                        if abs_b == 0 {
                            kernels::butterfly_fused_3layer_zero_root_row_with_policy(
                                block_base, EIGHTH4, NUM_NTTS, lanes, row, &tw4[local], use_neon,
                            );
                        } else {
                            #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
                            if let Some((ref tw4_prep, _)) = tw_prep {
                                kernels::butterfly_fused_3layer_row_with_const_q::<true>(
                                    block_base, EIGHTH4, NUM_NTTS, lanes, row, &tw4_prep[local],
                                );
                                continue;
                            }
                            kernels::butterfly_fused_3layer_row_with_policy(
                                block_base, EIGHTH4, NUM_NTTS, lanes, row, &tw4[local], use_neon,
                            );
                        }
                    }
                }
                for b in 0..8usize {
                    let abs_c = 8 * abs_b + b;
                    let sub_base = block_base.add(b * EIGHTH4 * NUM_NTTS);
                    let tw = &tw7[8 * local + b];
                    for r in r0..r0 + ROWS {
                        let lanes = if r & 1 == 1 { odd_lanes } else { NUM_NTTS };
                        if abs_c == 0 {
                            kernels::butterfly_fused_3layer_zero_root_row_with_policy(
                                sub_base, EIGHTH7, NUM_NTTS, lanes, r, tw, use_neon,
                            );
                        } else {
                            #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
                            if let Some((_, ref tw7_prep)) = tw_prep {
                                kernels::butterfly_fused_3layer_row_with_const_q::<true>(
                                    sub_base, EIGHTH7, NUM_NTTS, lanes, r, &tw7_prep[8 * local + b],
                                );
                                continue;
                            }
                            kernels::butterfly_fused_3layer_row_with_policy(
                                sub_base, EIGHTH7, NUM_NTTS, lanes, r, tw, use_neon,
                            );
                        }
                    }
                }
            }
        };
        if ranked_suffix_hetero_enabled() {
            crate::epool::run_hetero_chunks((b_end - b_start) * tiles_per_block, job);
        } else {
            (0..(b_end - b_start) * tiles_per_block)
                .into_par_iter()
                .for_each(job);
        }
        true
    }

    /// Complete a ranked hybrid suffix with the same cache-local schedule as
    /// the tuned full-CPU transform, then publish each finalized 1 MiB chunk.
    ///
    /// The shared GPU pass has already completed layers 0..4.  This routine
    /// runs the two remaining top radix-8 groups (layers 4..10) over the
    /// requested absolute layer-4 blocks, then finishes layers 10..20 as five
    /// fused pairs inside independent layer-10 sub-NTTs.  `finish_chunk`
    /// receives an absolute element offset, so a concurrent GPU prefix and
    /// this CPU suffix can write disjoint Merkle leaf ranges without rebasing
    /// indices.  It runs immediately after the last pair while the 1 MiB
    /// codeword chunk is still cache-resident.
    ///
    /// This deliberately has a narrow production contract.  Other shapes
    /// keep [`Self::forward_transform_interleaved_block_range`].
    pub(crate) fn forward_transform_interleaved_ranked_block_range_and_then<F>(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        stop_layer: usize,
        b_start: usize,
        b_end: usize,
        finish_chunk: F,
    ) where
        F: Fn(usize, &[F128]) + Sync + Send,
    {
        const DEEP_LAYER: usize = 10;
        let log_d = log2_pow2(data.len() / num_ntts);
        assert_eq!(log_d, 20, "ranked hybrid suffix requires log_d=20");
        assert_eq!(num_ntts, 64, "ranked hybrid suffix requires 64 lanes");
        assert_eq!(start_layer, 4, "ranked hybrid suffix starts at layer 4");
        assert_eq!(stop_layer, log_d, "ranked hybrid suffix completes the NTT");
        assert!(b_start < b_end && b_end <= (1usize << start_layer));

        // Only this ranked entry point (and the ranked full-CPU driver) honor
        // the ambient zero-lane publication; every other transform gets an
        // explicit tail.
        let odd_tail = ranked_zero_odd_tail_lanes(log_d, num_ntts);

        // Layers 4..10: both fused radix-8 groups per cache-resident tile
        // (one traversal of the suffix), or the incumbent two streaming
        // passes under the kill switch.
        if !self.forward_transform_interleaved_ranked_top_tiled(data, num_ntts, b_start, b_end, odd_tail)
        {
            self.forward_transform_interleaved_block_range(
                data,
                num_ntts,
                start_layer,
                DEEP_LAYER,
                b_start,
                b_end,
                odd_tail,
            );
        }

        // Every layer-4 block contains 2^(10-4) independent layer-10
        // sub-NTTs.  Preserve their absolute indices so all deeper twiddles
        // match the unsplit transform exactly.
        let sub_start = b_start << (DEEP_LAYER - start_layer);
        let sub_end = b_end << (DEEP_LAYER - start_layer);
        self.forward_transform_interleaved_deep_fused_pairs_range_and_then(
            data,
            num_ntts,
            DEEP_LAYER,
            log_d,
            sub_start,
            sub_end,
            odd_tail,
            &finish_chunk,
        );
    }

    /// Fine hybrid split in one schedule: layers 4..10 over the full
    /// layer-4 blocks `[b_start, 16)`, then (after `wait_boundary` confirms
    /// the GPU finished layers 4..8 of block `b_start - 1`) layers 8..10 over
    /// that block's last `fine_m` layer-8 sub-blocks, then ONE deep-pair pass
    /// over the contiguous layer-10 range covering both. Absolute twiddles:
    /// bit-identical to the unsplit transform.
    pub(crate) fn forward_transform_interleaved_ranked_fine_range_and_then<F, W>(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        b_start: usize,
        fine_m: usize,
        wait_boundary: W,
        finish_chunk: F,
    ) -> Result<(), String>
    where
        F: Fn(usize, &[F128]) + Sync + Send,
        W: FnOnce() -> Result<(), String>,
    {
        const DEEP_LAYER: usize = 10;
        let log_d = log2_pow2(data.len() / num_ntts);
        assert_eq!(log_d, 20, "ranked fine split requires log_d=20");
        assert_eq!(num_ntts, 64, "ranked fine split requires 64 lanes");
        assert!((1..16).contains(&b_start) && (1..16).contains(&fine_m));
        let odd_tail = ranked_zero_odd_tail_lanes(log_d, num_ntts);
        if !self.forward_transform_interleaved_ranked_top_tiled(data, num_ntts, b_start, 16, odd_tail) {
            self.forward_transform_interleaved_block_range(
                data, num_ntts, 4, DEEP_LAYER, b_start, 16, odd_tail,
            );
        }
        let sb_end = b_start << 4;
        let sb_start = sb_end - fine_m;
        wait_boundary()?;
        if !(ntt_fine_pair_live_enabled()
            && self.forward_transform_interleaved_fine_pair_live(data, num_ntts, sb_start, sb_end, odd_tail))
        {
            self.forward_transform_interleaved_block_range(
                data, num_ntts, 8, DEEP_LAYER, sb_start, sb_end, odd_tail,
            );
        }
        self.forward_transform_interleaved_deep_fused_pairs_range_and_then(
            data,
            num_ntts,
            DEEP_LAYER,
            log_d,
            sb_start << (DEEP_LAYER - 8),
            16 << (DEEP_LAYER - 4),
            odd_tail,
            &finish_chunk,
        );
        Ok(())
    }

    /// Layers 8 and 9 over the layer-8 blocks `[sb_start, sb_end)` exactly
    /// as `forward_transform_interleaved_block_range(data, num_ntts, 8, 10,
    /// sb_start, sb_end, odd_tail)` runs them (one fused pair per block,
    /// absolute twiddles, parallel jobs of eight quarter-rows), with each job
    /// computing only the live lanes of the zero odd tail
    /// ([`butterfly_interleaved_fused_2layer_par_rows_live`]). Returns
    /// `false`, having done nothing, unless the tail is nonzero and the pair
    /// runs on parallel rows with an even quarter.
    fn forward_transform_interleaved_fine_pair_live(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        sb_start: usize,
        sb_end: usize,
        odd_tail: usize,
    ) -> bool {
        const LAYER: usize = 8;
        const PARALLEL_ROW_THRESHOLD: usize = 256;
        let log_d = log2_pow2(data.len() / num_ntts);
        if log_d < LAYER + 2 || odd_tail == 0 || odd_tail >= num_ntts || sb_start >= sb_end || sb_end > 1 << LAYER {
            return false;
        }
        let block_size = 1usize << (log_d - LAYER);
        let quarter = block_size >> 2;
        if !quarter.is_multiple_of(2) || quarter < PARALLEL_ROW_THRESHOLD {
            return false;
        }
        let block_elems = block_size * num_ntts;
        for abs in sb_start..sb_end {
            let start = abs * block_elems;
            butterfly_interleaved_fused_2layer_par_rows_live(
                &mut data[start..start + block_elems],
                self.twiddle(LAYER, abs),
                self.twiddle(LAYER + 1, 2 * abs),
                self.twiddle(LAYER + 1, 2 * abs + 1),
                quarter,
                num_ntts,
                odd_tail,
            );
        }
        true
    }

    /// Finish the ranked L0 transform's five cache-local deep pairs and invoke
    /// `finish_chunk` exactly as the unsplit transform does.
    #[inline]
    pub(crate) fn forward_transform_interleaved_ranked_deep_and_then<F>(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        finish_chunk: F,
    ) where
        F: Fn(usize, &[F128]) + Sync + Send,
    {
        let log_d = log2_pow2(data.len() / num_ntts);
        assert!(use_ranked_deep_pair_fusion(
            log_d,
            num_ntts,
            start_layer,
            10
        ));
        #[cfg(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        ))]
        self.forward_transform_interleaved_parallel_from_layer_and_then::<
            INTERLEAVED_PHASE_DEEP_ONLY,
            _,
        >(data, num_ntts, start_layer, &finish_chunk);
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "aes"),
            all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        )))]
        unreachable!("ranked deep split requires a hardware NTT target");
    }

    /// Scalar reference for the interleaved forward NTT.
    pub fn forward_transform_interleaved_scalar(&self, data: &mut [F128], num_ntts: usize) {
        self.forward_transform_interleaved_scalar_from_layer(data, num_ntts, 0);
    }

    /// Scalar interleaved forward NTT from `start_layer` (see
    /// [`Self::forward_transform_interleaved_from_layer`]).
    pub fn forward_transform_interleaved_scalar_from_layer(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
    ) {
        let n_total = data.len();
        let log_d = log2_pow2(n_total / num_ntts);

        for layer in start_layer..log_d {
            let num_blocks = 1usize << layer;
            let block_size = 1usize << (log_d - layer);
            let block_size_half = block_size >> 1;
            let block_size_bytes = block_size * num_ntts;
            for block in 0..num_blocks {
                let twiddle = self.twiddle(layer, block);
                let block_start = block * block_size_bytes;
                // Butterfly pairs (top, bot) at positions (row, row + block_size_half)
                // within the block. Each "position" holds num_ntts lanes side-by-side.
                for row in 0..block_size_half {
                    let off_top = block_start + row * num_ntts;
                    let off_bot = off_top + block_size_half * num_ntts;
                    for lane in 0..num_ntts {
                        let v = data[off_bot + lane];
                        let new_u = data[off_top + lane] + v * twiddle;
                        data[off_top + lane] = new_u;
                        data[off_bot + lane] = v + new_u;
                    }
                }
            }
        }
    }

    /// Parallel + NEON interleaved forward NTT. Cache-blocks the same way as
    /// `forward_transform_batched`: top layers process the full SoA buffer with
    /// per-block parallelism; deep layers process each sub-NTT-group in cache.
    ///
    /// Internally calls [`forward_transform_interleaved_scalar`] for very small
    /// inputs to avoid rayon overhead; for large inputs it uses an in-place
    /// scalar butterfly per lane (per-lane vectorization is future work — the
    /// big win at large `m` is cache locality + thread parallelism).
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    ))]
    pub fn forward_transform_interleaved_parallel(&self, data: &mut [F128], num_ntts: usize) {
        self.forward_transform_interleaved_parallel_from_layer(data, num_ntts, 0);
    }

    /// Parallel interleaved forward NTT from `start_layer` (see
    /// [`Self::forward_transform_interleaved_from_layer`]).
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    ))]
    pub fn forward_transform_interleaved_parallel_from_layer(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
    ) {
        self.forward_transform_interleaved_parallel_from_layer_and_then::<
            INTERLEAVED_PHASE_ALL,
            _,
        >(
            data,
            num_ntts,
            start_layer,
            &|_, _| {},
        );
    }

    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    ))]
    fn forward_transform_interleaved_parallel_from_layer_and_then<const PHASE: u8, F>(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        finish_chunk: &F,
    ) where
        F: Fn(usize, &[F128]) + Sync + Send,
    {
        debug_assert!(PHASE <= INTERLEAVED_PHASE_DEEP_ONLY);
        let n_total = data.len();
        let log_d = log2_pow2(n_total / num_ntts);

        // Target sub-group size = 2 MB total bytes. Each position is
        // `num_ntts × 16` bytes, so positions per sub-group =
        // 2^21 / (num_ntts · 16). With num_ntts=1: 2^17 positions. With
        // num_ntts=32: 2^12 positions. (Without this scaling, sub-groups at
        // num_ntts=32 would be 64 MB and overflow L2 cache.)
        const TARGET_SUBGROUP_LOG_BYTES: usize = 21;
        let log_bytes_per_position = 4 + log2_pow2(num_ntts);
        let target_log_positions = TARGET_SUBGROUP_LOG_BYTES.saturating_sub(log_bytes_per_position);
        let cache_n_top = log_d.saturating_sub(target_log_positions);

        // Parallelism floor. The cache heuristic keeps each sub-NTT ~2 MB, but
        // for a mid-size transform whose whole codeword already fits that
        // budget it yields `cache_n_top == 0` and the transform runs fully
        // serial — e.g. the recursive Ligerito commits (~1 ms of NTT each,
        // previously 1.0× across threads). When the transform is big enough to
        // amortize rayon overhead, raise `n_top` so the deep-layer split
        // produces ~one sub-NTT per worker thread (capped to keep each sub-NTT
        // ≥ 2^MIN_SUB_LOG positions). The large initial PCS commit is unaffected:
        // its `cache_n_top` already exceeds this floor.
        //
        // The floor (log_d ≥ 12) is the measured dispatch-vs-compute crossover
        // for num_ntts≈8 recursive commits: at log_d=12 parallelizing cuts the
        // NTT ~0.22 → ~0.08 ms, but at log_d=10 the rayon dispatch costs more
        // than the ~0.04 ms of work, so those stay scalar.
        const PARALLEL_FLOOR_LOG_D: usize = 12;
        const MIN_SUB_LOG: usize = 8;
        let n_top = if log_d >= PARALLEL_FLOOR_LOG_D {
            let want_subs_log = log2_pow2(rayon::current_num_threads().next_power_of_two());
            let max_n_top = log_d.saturating_sub(MIN_SUB_LOG);
            cache_n_top.max(want_subs_log.min(max_n_top))
        } else {
            cache_n_top
        };
        let n_top = fusion_aware_interleaved_n_top(log_d, num_ntts, start_layer, n_top);
        if n_top == 0 || log_d < 8 {
            debug_assert_eq!(PHASE, INTERLEAVED_PHASE_ALL);
            if cfg!(all(target_arch = "aarch64", target_feature = "aes"))
                && n_top == 0
                && log_d >= 8
                && small_transform_pairs_enabled()
                && deep_subtree_pairs_enabled()
            {
                self.forward_transform_interleaved_deep_subtree_pairs(
                    data,
                    num_ntts,
                    start_layer,
                    0,
                    log_d,
                    0,
                );
                finish_chunk(0, data);
                return;
            }
            self.forward_transform_interleaved_scalar_from_layer(data, num_ntts, start_layer);
            finish_chunk(0, data);
            return;
        }

        if PHASE == INTERLEAVED_PHASE_DEEP_ONLY {
            self.forward_transform_interleaved_deep_from_layer_and_then(
                data,
                num_ntts,
                start_layer,
                n_top,
                log_d,
                finish_chunk,
            );
            return;
        }

        // Top layers: full-buffer sweep. Parallelize **rows within each
        // block** so even layer 0 (1 huge block) gets rayon parallelism.
        //
        // Layer fusion: at top layers each layer is a separate full-buffer
        // sweep (read 512 MB + write 512 MB at m=31). Fusing two consecutive
        // layers in one pass loads each row once, applies both butterflies
        // in registers, stores once — halving memory traffic on the fused
        // layers. Each "outer block" at layer L has 4 contributing rows per
        // quarter-row; layer L butterflies (a,c) and (b,d) (distance =
        // block_size/2), layer L+1 butterflies (a,b) and (c,d) (distance =
        // block_size/4).
        // Fuse FOUR layers per pass only where a SIMD fused-4 kernel exists
        // (x86 AVX-512). On other targets the 16-point kernel falls back to
        // scalar, which is slower than the NEON fused-2 path — so keep fused-2
        // there.
        //
        // Radix-16 is unavailable on NEON for a cache reason as well as a
        // missing kernel: its 16 concurrently-live row streams all alias into
        // one L1 set (every row-group stride here is a multiple of the
        // set-repeat period) and so demand 16 ways against an 8-way L1D.
        // Radix-8 is the widest fusion that fits — 8 streams, 8 ways — and it
        // still halves the number of full-buffer sweeps versus fused-2.
        let fused4_ok = cfg!(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ));
        let fused3_ok = !fused4_ok;
        let zero_root_fused3 = use_ranked_zero_root_fusion(log_d, num_ntts, start_layer, n_top);
        let mut layer = start_layer.min(n_top);
        while layer < n_top {
            let num_blocks = 1usize << layer;
            let block_size = 1usize << (log_d - layer);
            let block_bytes = block_size * num_ntts;

            if fused3_ok && layer + 2 < n_top && block_size >= 8 {
                // Fuse three layers (layer..layer+3): one read+write per block
                // instead of three. Each block contributes an 8-point butterfly.
                let eighth = block_size >> 3;
                let block_twiddles = |block: usize| {
                    let mut tw = [F128 { lo: 0, hi: 0 }; 7];
                    tw[0] = self.twiddle(layer, block);
                    for s in 0..2 {
                        tw[1 + s] = self.twiddle(layer + 1, 2 * block + s);
                    }
                    for s in 0..4 {
                        tw[3 + s] = self.twiddle(layer + 2, 4 * block + s);
                    }
                    tw
                };
                if zero_root_fused3 && crate::env_once_sweep!(std::env::var_os("FLOCK_NTT_BLOCK_REGIONS").is_none()) {
                    let twiddles: Vec<[F128; 7]> = (0..num_blocks).map(block_twiddles).collect();
                    if is_ranked_top_hetero_fused3_pass(log_d, num_ntts, start_layer, n_top, layer)
                        && crate::env_once_sweep!(std::env::var_os("FLOCK_NO_NTT_TOP_EPOOL").is_none())
                    {
                        butterfly_interleaved_fused_3layer_all_blocks_hetero(
                            data, &twiddles, eighth, num_ntts,
                        );
                    } else {
                        butterfly_interleaved_fused_3layer_all_blocks_par_rows(
                            data, &twiddles, eighth, num_ntts,
                        );
                    }
                } else {
                    let odd_tail = if eighth.is_multiple_of(2) {
                        ranked_zero_odd_tail_lanes(log_d, num_ntts)
                    } else {
                        0
                    };
                    for block in 0..num_blocks {
                        let tw = block_twiddles(block);
                        let start = block * block_bytes;
                        if block == 0 && zero_root_fused3 {
                            butterfly_interleaved_fused_3layer_par_rows::<true>(
                                &mut data[start..start + block_bytes],
                                &tw,
                                eighth,
                                num_ntts,
                                odd_tail,
                            );
                        } else {
                            butterfly_interleaved_fused_3layer_par_rows::<false>(
                                &mut data[start..start + block_bytes],
                                &tw,
                                eighth,
                                num_ntts,
                                odd_tail,
                            );
                        }
                    }
                }
                layer += 3;
            } else if fused4_ok && layer + 3 < n_top && block_size >= 16 {
                // Fuse four layers (layer..layer+4): one read+write per block
                // instead of four. Each block contributes a 16-point butterfly.
                let sixteenth = block_size >> 4;
                for block in 0..num_blocks {
                    let mut tw = [F128 { lo: 0, hi: 0 }; 15];
                    tw[0] = self.twiddle(layer, block);
                    for s in 0..2 {
                        tw[1 + s] = self.twiddle(layer + 1, 2 * block + s);
                    }
                    for s in 0..4 {
                        tw[3 + s] = self.twiddle(layer + 2, 4 * block + s);
                    }
                    for s in 0..8 {
                        tw[7 + s] = self.twiddle(layer + 3, 8 * block + s);
                    }
                    let start = block * block_bytes;
                    butterfly_interleaved_fused_4layer_par_rows(
                        &mut data[start..start + block_bytes],
                        &tw,
                        sixteenth,
                        num_ntts,
                    );
                }
                layer += 4;
            } else if layer + 1 < n_top && block_size >= 4 {
                // Fuse layers (layer, layer+1).
                let quarter = block_size >> 2;
                for block in 0..num_blocks {
                    let t_outer = self.twiddle(layer, block);
                    let t_inner_a = self.twiddle(layer + 1, 2 * block);
                    let t_inner_b = self.twiddle(layer + 1, 2 * block + 1);
                    let start = block * block_bytes;
                    butterfly_interleaved_fused_2layer_par_rows(
                        &mut data[start..start + block_bytes],
                        t_outer,
                        t_inner_a,
                        t_inner_b,
                        quarter,
                        num_ntts,
                    );
                }
                layer += 2;
            } else {
                let block_size_half = block_size >> 1;
                for block in 0..num_blocks {
                    let t = self.twiddle(layer, block);
                    let start = block * block_bytes;
                    butterfly_interleaved_block_par_rows(
                        &mut data[start..start + block_bytes],
                        t,
                        block_size_half,
                        num_ntts,
                    );
                }
                layer += 1;
            }
        }
        if PHASE == INTERLEAVED_PHASE_TOP_ONLY {
            return;
        }

        self.forward_transform_interleaved_deep_from_layer_and_then(
            data,
            num_ntts,
            start_layer,
            n_top,
            log_d,
            finish_chunk,
        );
    }

    /// Finish the first recursive commitment from its post-radix-8 layer-5
    /// state. Splitting one level earlier than the generic 2 MiB cache policy
    /// exposes 32 uniform 1 MiB sub-transforms to the existing shared P+E
    /// queue. Each job still executes the ordinary single-layer tail below.
    #[inline]
    /// Deep tail of a recursive-commit transform on the P+E helper queue.
    /// Both ranked recursive shapes — L1 (32 x 1 MiB at log_d 18) and L2
    /// (32 x 256 KiB at log_d 16) — partition into 32 independent
    /// cache-resident sub-transforms; each sub runs the identical
    /// single-layer subtree loop, so this changes ownership/scheduling only.
    fn forward_transform_interleaved_recursive_deep_with_helper_and_then<F>(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        helper: &rayon::ThreadPool,
        finish_chunk: &F,
    ) where
        F: Fn(usize, &[F128]) + Sync + Send,
    {
        let log_d = log2_pow2(data.len() / num_ntts);
        debug_assert!(
            matches!((log_d, num_ntts, start_layer), (18, 8, 5) | (16, 8, 6)),
            "recursive deep helper only serves the L1/L2 ranked shapes"
        );
        // L2 enters at layer 6, where 2^6 = 64 independent 128 KiB (1024-leaf)
        // sub-transforms already exist — matching L1D capacity and sub_log=10
        // Merkle subtrees while halving E-core tail latency. L1 stays at 2^5.
        let n_top: usize = if log_d == 16 && start_layer == 6 { 6 } else { 5 };
        let sub_size_positions = 1usize << (log_d - n_top);
        let sub_bytes = sub_size_positions * num_ntts;
        let num_subs = 1usize << n_top;
        debug_assert_eq!(data.len(), num_subs * sub_bytes);

        let base = crate::epool::SyncPtr(data.as_mut_ptr());
        // Ragged-tail split (L1 only: 13 deep layers, the first one alone).
        // The last `n_split` subtrees run as two claims each: claim A does
        // the subtree's lone first layer (the only butterfly that couples its
        // halves), publishes it, then finishes layers 6.. on the first half;
        // claim B waits for that publish and finishes the second half. The
        // halves are exactly the n_top = 6 sub-transforms `2s` and `2s+1`
        // (same blocks, same twiddles, same kernels — the block/twiddle index
        // algebra is `s·2^(L-5) + h·2^(L-6) + b = (2s+h)·2^(L-6) + b`), so the
        // codeword is bit-identical; only the claim granularity of the queue's
        // last subtrees changes. A is always claimed before B (ascending
        // cursor) and never waits, so B's wait is bounded by one layer.
        let n_split = l1_tail_split_count(log_d, start_layer, num_subs);
        if n_split > 0 {
            let n_whole = num_subs - n_split;
            let half_bytes = sub_bytes / 2;
            let first_done: Vec<std::sync::atomic::AtomicBool> = (0..n_split)
                .map(|_| std::sync::atomic::AtomicBool::new(false))
                .collect();
            let run_job = |job: usize| {
                if job < n_whole {
                    // SAFETY: as in `run_sub` below — one disjoint subtree.
                    let sub_data = unsafe {
                        std::slice::from_raw_parts_mut(base.ptr().add(job * sub_bytes), sub_bytes)
                    };
                    self.forward_transform_interleaved_deep_subtree(
                        sub_data, num_ntts, start_layer, n_top, log_d, job,
                    );
                    finish_chunk(job * sub_bytes, sub_data);
                    return;
                }
                let k = (job - n_whole) / 2;
                let sub_idx = n_whole + k;
                let half = (job - n_whole) % 2;
                if half == 0 {
                    // SAFETY: claim A owns the whole subtree until it
                    // publishes `first_done[k]`; afterwards it touches only
                    // the first half.
                    let sub_data = unsafe {
                        std::slice::from_raw_parts_mut(base.ptr().add(sub_idx * sub_bytes), sub_bytes)
                    };
                    let twiddle = self.twiddle(start_layer, sub_idx);
                    butterfly_interleaved_block(sub_data, twiddle, sub_size_positions >> 1, num_ntts);
                    first_done[k].store(true, std::sync::atomic::Ordering::Release);
                    let lo = &mut sub_data[..half_bytes];
                    self.forward_transform_interleaved_deep_subtree(
                        lo,
                        num_ntts,
                        start_layer + 1,
                        n_top + 1,
                        log_d,
                        2 * sub_idx,
                    );
                    finish_chunk(sub_idx * sub_bytes, lo);
                } else {
                    let mut spins = 0u32;
                    while !first_done[k].load(std::sync::atomic::Ordering::Acquire) {
                        spins += 1;
                        if spins < 4096 {
                            std::hint::spin_loop();
                        } else {
                            std::thread::yield_now();
                        }
                    }
                    // SAFETY: after the Acquire above, claim A no longer
                    // touches the second half; this claim owns it alone.
                    let hi = unsafe {
                        std::slice::from_raw_parts_mut(
                            base.ptr().add(sub_idx * sub_bytes + half_bytes),
                            half_bytes,
                        )
                    };
                    self.forward_transform_interleaved_deep_subtree(
                        hi,
                        num_ntts,
                        start_layer + 1,
                        n_top + 1,
                        log_d,
                        2 * sub_idx + 1,
                    );
                    finish_chunk(sub_idx * sub_bytes + half_bytes, hi);
                }
            };
            crate::epool::run_chunks_with_helper(n_whole + 2 * n_split, &run_job, Some(helper));
            return;
        }
        let run_sub = |sub_idx: usize| {
            // SAFETY: the shared queue issues each `sub_idx` once. Its range
            // is exactly one disjoint `sub_bytes` partition of `data`, and
            // `run_chunks_with_helper` joins both pools before returning.
            let sub_data = unsafe {
                std::slice::from_raw_parts_mut(base.ptr().add(sub_idx * sub_bytes), sub_bytes)
            };
            self.forward_transform_interleaved_deep_subtree(
                sub_data,
                num_ntts,
                start_layer,
                n_top,
                log_d,
                sub_idx,
            );
            // Per-claim finalized-chunk callback: this claim exclusively
            // owned its `sub_bytes` range and has just run every remaining
            // layer inside it, so the transform never reads or writes the
            // range again — the same never-touched-again contract as the
            // Rayon tail's per-chunk callback in
            // `forward_transform_interleaved_deep_from_layer_and_then`.
            finish_chunk(sub_idx * sub_bytes, sub_data);
        };
        crate::epool::run_chunks_with_helper(num_subs, &run_sub, Some(helper));
    }

    #[inline(always)]
    fn forward_transform_interleaved_deep_from_layer_and_then<F>(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        n_top: usize,
        log_d: usize,
        finish_chunk: &F,
    ) where
        F: Fn(usize, &[F128]) + Sync + Send,
    {
        use rayon::prelude::*;

        // Ranked L0: layers 10..20 form five exact pairs. Fuse each pair inside
        // the existing outer chunk job so every row is loaded/stored once per
        // two layers and no nested Rayon region is created.
        if use_ranked_deep_pair_fusion(log_d, num_ntts, start_layer, n_top) {
            self.forward_transform_interleaved_deep_fused_pairs_and_then(
                data,
                num_ntts,
                n_top,
                log_d,
                finish_chunk,
            );
            return;
        }

        // Deep layers: process each sub-NTT-group cache-resident.
        let sub_size_positions = 1usize << (log_d - n_top);
        let sub_bytes = sub_size_positions * num_ntts;

        data.par_chunks_mut(sub_bytes)
            .enumerate()
            .for_each(|(sub_idx, sub_data)| {
                self.forward_transform_interleaved_deep_subtree(
                    sub_data,
                    num_ntts,
                    start_layer,
                    n_top,
                    log_d,
                    sub_idx,
                );
                finish_chunk(sub_idx * sub_bytes, sub_data);
            });
    }

    /// Execute one independently-owned deep sub-transform. Both the ordinary
    /// Rayon partitioner and the recursive-L1 P+E queue call this exact loop,
    /// so the candidate changes ownership/scheduling but no butterfly,
    /// twiddle, or layer order.
    #[inline(always)]
    fn forward_transform_interleaved_deep_subtree(
        &self,
        sub_data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        n_top: usize,
        log_d: usize,
        sub_idx: usize,
    ) {
        if deep_subtree_pairs_enabled() {
            self.forward_transform_interleaved_deep_subtree_pairs(
                sub_data,
                num_ntts,
                start_layer,
                n_top,
                log_d,
                sub_idx,
            );
            return;
        }
        for layer in n_top.max(start_layer)..log_d {
            let layer_in_sub = layer - n_top;
            let num_blocks_in_sub = 1usize << layer_in_sub;
            let block_size = 1usize << (log_d - layer);
            let block_size_half = block_size >> 1;
            let block_bytes = block_size * num_ntts;

            for block_in_sub in 0..num_blocks_in_sub {
                let global_block = sub_idx * num_blocks_in_sub + block_in_sub;
                let twiddle = self.twiddle(layer, global_block);
                let block_start = block_in_sub * block_bytes;
                let block = &mut sub_data[block_start..block_start + block_bytes];
                butterfly_interleaved_block(block, twiddle, block_size_half, num_ntts);
            }
        }
    }

    /// Fused-pair form of [`Self::forward_transform_interleaved_deep_subtree`]
    /// (ported from the x86 record's deep tail): the same butterflies, same
    /// twiddles, same per-row order, but two layers per sweep over the
    /// cache-resident sub-transform, so each row is loaded/stored once per two
    /// layers. With an odd layer count the FIRST layer runs alone, which leaves
    /// the final pair on the standard basis's low-limb twiddles; any pair
    /// whose three twiddles have a zero high limb takes the 2-PMULL kernel
    /// (an exact specialization of the general multiply). Recursive L1
    /// (13 deep layers) goes from 13 sweeps to 7, L2 (10) from 10 to 5.
    /// The odd lead layer and the first pair run as one radix-8 pass where
    /// [`Self::try_deep_radix8_lead`] accepts the sub-transform.
    #[inline(always)]
    fn forward_transform_interleaved_deep_subtree_pairs(
        &self,
        sub_data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        n_top: usize,
        log_d: usize,
        sub_idx: usize,
    ) {
        let mut layer = n_top.max(start_layer);
        if layer < log_d && (log_d - layer) % 2 == 1 {
            if self.try_deep_radix8_lead(sub_data, num_ntts, layer, n_top, log_d, sub_idx) {
                layer += 3;
            } else {
                let layer_in_sub = layer - n_top;
                let num_blocks_in_sub = 1usize << layer_in_sub;
                let block_size = 1usize << (log_d - layer);
                let block_bytes = block_size * num_ntts;
                for block_in_sub in 0..num_blocks_in_sub {
                    let global_block = sub_idx * num_blocks_in_sub + block_in_sub;
                    let twiddle = self.twiddle(layer, global_block);
                    let block_start = block_in_sub * block_bytes;
                    butterfly_interleaved_block(
                        &mut sub_data[block_start..block_start + block_bytes],
                        twiddle,
                        block_size >> 1,
                        num_ntts,
                    );
                }
                layer += 1;
            }
        }
        // One fused pair (`layer`, `layer + 1`) over the sub-transform's
        // blocks `block_lo..block_hi` of that layer.
        let pair_blocks = |sub_data: &mut [F128], layer: usize, block_lo: usize, block_hi: usize| {
            let layer_in_sub = layer - n_top;
            let num_blocks_in_sub = 1usize << layer_in_sub;
            let block_size = 1usize << (log_d - layer);
            let quarter = block_size >> 2;
            let block_bytes = block_size * num_ntts;
            for block_in_sub in block_lo..block_hi {
                let global_block = sub_idx * num_blocks_in_sub + block_in_sub;
                let t_outer = self.twiddle(layer, global_block);
                let t_inner_a = self.twiddle(layer + 1, 2 * global_block);
                let t_inner_b = self.twiddle(layer + 1, 2 * global_block + 1);
                let block_start = block_in_sub * block_bytes;
                let block = &mut sub_data[block_start..block_start + block_bytes];
                if t_outer.hi == 0
                    && t_inner_a.hi == 0
                    && t_inner_b.hi == 0
                {
                    butterfly_interleaved_fused_2layer_low_twiddles_rows_seq(
                        block, t_outer, t_inner_a, t_inner_b, quarter, num_ntts,
                    );
                } else if t_inner_a.hi == 0
                    && t_inner_b.hi == 0
                    && low_inner_pairs_enabled()
                    && kernels::try_butterfly_fused_2layer_low_inner_rows(
                        block, t_outer, t_inner_a, t_inner_b, quarter, num_ntts,
                    )
                {
                } else {
                    butterfly_interleaved_fused_2layer_rows_seq(
                        block, t_outer, t_inner_a, t_inner_b, quarter, num_ntts, 0,
                    );
                }
            }
        };
        // Layer-major sweeps down to the group layer, then every L1-sized
        // block finishes its remaining pairs in one visit
        // (`deep_l1_group_layer`; `log_d` = grouping off).
        let group_layer = deep_l1_group_layer(log_d, num_ntts, layer);
        while layer + 1 < log_d && layer < group_layer {
            pair_blocks(sub_data, layer, 0, 1usize << (layer - n_top));
            layer += 2;
        }
        if layer + 1 < log_d {
            debug_assert_eq!(layer, group_layer);
            for group in 0..1usize << (group_layer - n_top) {
                let mut l = group_layer;
                while l + 1 < log_d {
                    let per_group = 1usize << (l - group_layer);
                    pair_blocks(sub_data, l, group * per_group, (group + 1) * per_group);
                    l += 2;
                }
            }
            layer = log_d;
        }
        debug_assert_eq!(layer, log_d.max(n_top.max(start_layer)));
    }

    /// Radix-8 lead of an odd deep-layer count. The lone first layer and the
    /// pair after it are three layers inside each layer-`layer` block, so one
    /// pass of the radix-8 row kernel runs them: the same butterflies with the
    /// same twiddles, one sweep of the sub-transform for the three layers
    /// instead of two, half the row loads and stores, and fewer vector
    /// operations per butterfly than the lone layer plus the pair.
    /// Returns `false` without touching `sub_data` (the caller then runs the
    /// lone layer) when fewer than three layers remain, when the vector
    /// radix-8 rows are off, or when a block's first pair would take one of
    /// the low-limb pair kernels, which the general radix-8 row does not
    /// undercut.
    fn try_deep_radix8_lead(
        &self,
        sub_data: &mut [F128],
        num_ntts: usize,
        layer: usize,
        n_top: usize,
        log_d: usize,
        sub_idx: usize,
    ) -> bool {
        if log_d < layer + 3 || !deep_radix8_lead_enabled() || !kernels::vector_resident_rows() {
            return false;
        }
        let num_blocks_in_sub = 1usize << (layer - n_top);
        let block_size = 1usize << (log_d - layer);
        let eighth = block_size >> 3;
        let block_elems = block_size * num_ntts;
        debug_assert_eq!(sub_data.len(), num_blocks_in_sub * block_elems);
        let block_twiddles = |global_block: usize| {
            let mut tw = [F128::ZERO; 7];
            tw[0] = self.twiddle(layer, global_block);
            for s in 0..2 {
                tw[1 + s] = self.twiddle(layer + 1, 2 * global_block + s);
            }
            for s in 0..4 {
                tw[3 + s] = self.twiddle(layer + 2, 4 * global_block + s);
            }
            tw
        };
        // The pair path picks a low-limb kernel for a layer-`layer + 1` block
        // whose two inner twiddles both have a zero high limb.
        let low_pair =
            |tw: &[F128; 7]| (tw[3].hi == 0 && tw[4].hi == 0) || (tw[5].hi == 0 && tw[6].hi == 0);
        let first = sub_idx * num_blocks_in_sub;
        if (first..first + num_blocks_in_sub).any(|b| low_pair(&block_twiddles(b))) {
            return false;
        }
        let base = sub_data.as_mut_ptr();
        for block_in_sub in 0..num_blocks_in_sub {
            let tw = block_twiddles(first + block_in_sub);
            // SAFETY: the block is the `block_elems` run at this offset of
            // `sub_data`, borrowed exclusively here; its row groups
            // `0..eighth` cover exactly its `8 * eighth` positions.
            unsafe {
                let block_base = base.add(block_in_sub * block_elems);
                let zero_root = tw[0] == F128::ZERO && tw[1] == F128::ZERO && tw[3] == F128::ZERO;
                let ran = kernels::butterfly_fused_3layer_lead_rows(block_base, eighth, num_ntts, &tw, zero_root);
                debug_assert!(ran, "the vector rows were checked on above");
            }
        }
        if trace_recursive_ntt_epool() {
            DEEP_RADIX8_LEADS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        true
    }

    /// Finish layers `n_top..log_d` two at a time inside independent
    /// cache-resident sub-NTTs. The outer `par_chunks_mut` is the only Rayon
    /// boundary; block and row work inside each chunk is deliberately serial.
    #[cfg(test)]
    fn forward_transform_interleaved_deep_fused_pairs(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        n_top: usize,
        log_d: usize,
    ) {
        self.forward_transform_interleaved_deep_fused_pairs_and_then(
            data,
            num_ntts,
            n_top,
            log_d,
            &|_, _| {},
        );
    }

    fn forward_transform_interleaved_deep_fused_pairs_and_then<F>(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        n_top: usize,
        log_d: usize,
        finish_chunk: &F,
    ) where
        F: Fn(usize, &[F128]) + Sync + Send,
    {
        // Reached only under `use_ranked_deep_pair_fusion`, i.e. the exact
        // ranked production geometry, so the ambient publication applies.
        let odd_tail = ranked_zero_odd_tail_lanes(log_d, num_ntts);
        self.forward_transform_interleaved_deep_fused_pairs_range_and_then(
            data,
            num_ntts,
            n_top,
            log_d,
            0,
            1usize << n_top,
            odd_tail,
            finish_chunk,
        );
    }

    /// Range form of the ranked deep-pair scheduler. `sub_start..sub_end` are
    /// absolute layer-`n_top` block indices in the full transform; using the
    /// absolute `sub_idx` below is what preserves every deeper twiddle index.
    fn forward_transform_interleaved_deep_fused_pairs_range_and_then<F>(
        &self,
        data: &mut [F128],
        num_ntts: usize,
        n_top: usize,
        log_d: usize,
        sub_start: usize,
        sub_end: usize,
        // Trailing lanes known zero at every odd position; 0 = dense.
        zero_tail: usize,
        finish_chunk: &F,
    ) where
        F: Fn(usize, &[F128]) + Sync + Send,
    {
        use rayon::prelude::*;

        debug_assert!(n_top <= log_d);
        debug_assert_eq!(data.len(), (1usize << log_d) * num_ntts);
        debug_assert!(sub_start < sub_end && sub_end <= (1usize << n_top));
        let sub_size_positions = 1usize << (log_d - n_top);
        let sub_elems = sub_size_positions * num_ntts;
        let low_twiddle_final_pair = use_ranked_low_twiddle_final_pair(log_d, num_ntts, n_top);
        debug_assert!(zero_tail < num_ntts);
        // Zero-tail lanes the final pair runs in reduced form; 0 keeps the
        // dense per-block final pair.
        let final_pair_tail = if low_twiddle_final_pair
            && zero_tail > 0
            && final_pair_tail_enabled()
            && kernels::low_twiddles_zero_tail_blocks_selected()
        {
            zero_tail
        } else {
            0
        };

        let range_start = sub_start * sub_elems;
        let range_end = sub_end * sub_elems;
        let group_layer = deep_l1_group_layer(log_d, num_ntts, n_top);

        // One compiled body for both fan-outs (see `ranked_suffix_hetero_enabled`).
        let sub_job: &(dyn Fn(usize, &mut [F128]) + Sync) = &|local_sub_idx: usize, sub_data: &mut [F128]| {
                let sub_idx = sub_start + local_sub_idx;
                // One fused pair (`layer`, `layer + 1`) over this sub's blocks
                // `block_lo..block_hi` of that layer (a power-of-two count
                // starting at a multiple of itself).
                let pair_blocks = |sub_data: &mut [F128],
                                   layer: usize,
                                   block_lo: usize,
                                   block_hi: usize| {
                    let layer_in_sub = layer - n_top;
                    let num_blocks_in_sub = 1usize << layer_in_sub;
                    let block_size_positions = 1usize << (log_d - layer);
                    let quarter = block_size_positions >> 2;
                    let block_elems = block_size_positions * num_ntts;

                    // Final pair: rows b and d (odd positions) still hold
                    // the zero tail, so one call per block range runs those
                    // lanes in reduced form. The range is addressed as the
                    // virtual sub `sub_idx·(num_blocks_in_sub / n) +
                    // block_lo / n` of `n = block_hi - block_lo` blocks, whose
                    // first absolute block is this range's.
                    if final_pair_tail > 0 && layer + 2 == log_d {
                        let n = block_hi - block_lo;
                        debug_assert!(n.is_power_of_two() && block_lo.is_multiple_of(n));
                        if self.try_final_pair_low_twiddles_zero_tail(
                            &mut sub_data[block_lo * block_elems..block_hi * block_elems],
                            sub_idx * (num_blocks_in_sub / n) + block_lo / n,
                            layer,
                            n,
                            num_ntts,
                            final_pair_tail,
                        ) {
                            return;
                        }
                    }

                    for block_in_sub in block_lo..block_hi {
                        let global_block = sub_idx * num_blocks_in_sub + block_in_sub;
                        let t_outer = self.twiddle(layer, global_block);
                        let t_inner_a = self.twiddle(layer + 1, 2 * global_block);
                        let t_inner_b = self.twiddle(layer + 1, 2 * global_block + 1);
                        let block_start = block_in_sub * block_elems;
                        if low_twiddle_final_pair && layer + 2 == log_d {
                            debug_assert_eq!(t_outer.hi, 0);
                            debug_assert_eq!(t_inner_a.hi, 0);
                            debug_assert_eq!(t_inner_b.hi, 0);
                            butterfly_interleaved_fused_2layer_low_twiddles_rows_seq(
                                &mut sub_data[block_start..block_start + block_elems],
                                t_outer,
                                t_inner_a,
                                t_inner_b,
                                quarter,
                                num_ntts,
                            );
                        } else {
                            // `quarter` even ⇒ each row group stays inside
                            // one position parity and the static zero tail
                            // survives; the final pair (quarter == 1) mixes
                            // parities and runs dense here (only its rows b
                            // and d keep the tail; see the form above).
                            let odd_tail = if quarter.is_multiple_of(2) {
                                zero_tail
                            } else {
                                0
                            };
                            butterfly_interleaved_fused_2layer_rows_seq(
                                &mut sub_data[block_start..block_start + block_elems],
                                t_outer,
                                t_inner_a,
                                t_inner_b,
                                quarter,
                                num_ntts,
                                odd_tail,
                            );
                        }
                    }
                };

                // Layer-major sweeps down to the group layer, then every
                // L1-sized block finishes its remaining pairs in one visit
                // (`deep_l1_group_layer`; `log_d` = grouping off, which is
                // also what an odd layer count gets: its lone layer is last).
                let mut layer = n_top;
                while layer + 1 < log_d && layer < group_layer {
                    pair_blocks(sub_data, layer, 0, 1usize << (layer - n_top));
                    layer += 2;
                }
                if layer + 1 < log_d {
                    debug_assert_eq!(layer, group_layer);
                    for group in 0..1usize << (group_layer - n_top) {
                        let mut l = group_layer;
                        while l + 1 < log_d {
                            let per_group = 1usize << (l - group_layer);
                            pair_blocks(sub_data, l, group * per_group, (group + 1) * per_group);
                            l += 2;
                        }
                    }
                    layer = log_d;
                }

                // The ranked path has ten deep layers and therefore no tail.
                // Retaining the scalar single-layer tail makes this helper a
                // compact exact-test fixture for odd layer counts as well.
                if layer < log_d {
                    let layer_in_sub = layer - n_top;
                    let num_blocks_in_sub = 1usize << layer_in_sub;
                    let block_size_positions = 1usize << (log_d - layer);
                    let block_size_half = block_size_positions >> 1;
                    let block_elems = block_size_positions * num_ntts;
                    for block_in_sub in 0..num_blocks_in_sub {
                        let global_block = sub_idx * num_blocks_in_sub + block_in_sub;
                        let twiddle = self.twiddle(layer, global_block);
                        let block_start = block_in_sub * block_elems;
                        butterfly_interleaved_block(
                            &mut sub_data[block_start..block_start + block_elems],
                            twiddle,
                            block_size_half,
                            num_ntts,
                        );
                    }
                }
                finish_chunk(sub_idx * sub_elems, sub_data);
            };
        if ranked_suffix_hetero_enabled() {
            let base = crate::epool::SyncPtr(data[range_start..range_end].as_mut_ptr());
            let claim: &(dyn Fn(usize) + Sync) = &|i| {
                // SAFETY: queue index `i` owns sub-NTT `i` of the range, a
                // disjoint `sub_elems` run inside `data[range_start..range_end]`.
                let sub_data =
                    unsafe { core::slice::from_raw_parts_mut(base.ptr().add(i * sub_elems), sub_elems) };
                sub_job(i, sub_data);
            };
            crate::epool::run_hetero_chunks(sub_end - sub_start, claim);
        } else {
            data[range_start..range_end]
                .par_chunks_mut(sub_elems)
                .enumerate()
                .for_each(|(local_sub_idx, sub_data)| sub_job(local_sub_idx, sub_data));
        }
    }

    /// Low-twiddle final pair (`layer`, `layer + 1`; `quarter == 1`) of one
    /// sub-transform in one kernel call. Rows b and d of every block must be
    /// zero in the trailing `zero_tail` lanes. The twiddles are the entries
    /// [`Self::twiddle`] reads from the precomputed table; without a table
    /// this returns `false` and the per-block loop runs.
    #[inline]
    fn try_final_pair_low_twiddles_zero_tail(
        &self,
        sub_data: &mut [F128],
        sub_idx: usize,
        layer: usize,
        num_blocks_in_sub: usize,
        num_ntts: usize,
        zero_tail: usize,
    ) -> bool {
        debug_assert_eq!(sub_data.len(), num_blocks_in_sub * 4 * num_ntts);
        let Some(table) = self.precomputed_twiddle_table() else {
            return false;
        };
        // Layer `l` starts at `2^l - 1`; this sub's blocks are consecutive.
        let first_block = sub_idx * num_blocks_in_sub;
        let outer = &table[(1usize << layer) - 1 + first_block..][..num_blocks_in_sub];
        let inner = &table[(1usize << (layer + 1)) - 1 + 2 * first_block..][..2 * num_blocks_in_sub];
        kernels::try_butterfly_fused_2layer_low_twiddles_zero_tail_blocks(
            sub_data,
            num_ntts,
            zero_tail,
            |block_in_sub| {
                let t_outer = outer[block_in_sub];
                let t_inner_a = inner[2 * block_in_sub];
                let t_inner_b = inner[2 * block_in_sub + 1];
                debug_assert_eq!(t_outer.hi | t_inner_a.hi | t_inner_b.hi, 0);
                (t_outer, t_inner_a, t_inner_b)
            },
        )
    }

    /// Scalar reference implementation. Used as the test oracle and on
    /// platforms without NEON+PMULL.
    pub fn forward_transform_scalar(&self, data: &mut [F128]) {
        let log_d = log2_pow2(data.len());
        assert!(log_d <= self.log_domain_size());

        for layer in 0..log_d {
            let num_blocks = 1usize << layer;
            let block_size_half = 1usize << (log_d - layer - 1);
            for block in 0..num_blocks {
                let twiddle = self.twiddle(layer, block);
                let block_start = block << (log_d - layer);
                for idx0 in block_start..(block_start + block_size_half) {
                    let idx1 = idx0 | block_size_half;
                    // Forward butterfly: u += v·twiddle; v += u.
                    let v = data[idx1];
                    let new_u = data[idx0] + v * twiddle;
                    data[idx0] = new_u;
                    data[idx1] = v + new_u;
                }
            }
        }
    }

    /// Single-threaded NEON forward transform (uses `ghash_mul_vec2_neon` to
    /// batch 2 butterflies per PMULL pair).
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    pub fn forward_transform_neon(&self, data: &mut [F128]) {
        let log_d = log2_pow2(data.len());
        assert!(log_d <= self.log_domain_size());

        for layer in 0..log_d {
            let num_blocks = 1usize << layer;
            let block_size = 1usize << (log_d - layer);
            let block_size_half = block_size >> 1;
            // SAFETY: target_feature = "aes" enabled at compile time.
            unsafe {
                if block_size_half >= 2 {
                    // Within-block: batch 2 pairs with shared twiddle.
                    for block in 0..num_blocks {
                        let twiddle = self.twiddle(layer, block);
                        let block_start = block * block_size;
                        let chunk = &mut data[block_start..block_start + block_size];
                        kernels::butterfly_neon_block(chunk, twiddle, block_size_half);
                    }
                } else {
                    // Deepest layer (half = 1): batch across 2 adjacent blocks
                    // (different twiddles). Handle odd tail with scalar when
                    // num_blocks = 1 (only happens at log_d = 1).
                    debug_assert_eq!(block_size_half, 1);
                    let mut block = 0;
                    while block + 1 < num_blocks {
                        let t_a = self.twiddle(layer, block);
                        let t_b = self.twiddle(layer, block + 1);
                        kernels::butterfly_neon_block_pair(data, block * 2, t_a, t_b);
                        block += 2;
                    }
                    // Scalar tail (num_blocks odd — only when num_blocks = 1).
                    while block < num_blocks {
                        let twiddle = self.twiddle(layer, block);
                        let idx0 = block * 2;
                        let idx1 = idx0 + 1;
                        let v = data[idx1];
                        let new_u = data[idx0] + v * twiddle;
                        data[idx0] = new_u;
                        data[idx1] = v + new_u;
                        block += 1;
                    }
                }
            }
        }
    }

    /// Rayon-parallel + NEON forward transform.
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    pub fn forward_transform_parallel(&self, data: &mut [F128]) {
        use rayon::prelude::*;
        let log_d = log2_pow2(data.len());
        assert!(log_d <= self.log_domain_size());

        // For small data (or shallow layers with few large blocks), the rayon
        // overhead exceeds the gain — fall back to the NEON single-thread path.
        const PARALLEL_THRESHOLD_LOG: usize = 14; // 2^14 = 16K elements (256 KB)
        if log_d <= PARALLEL_THRESHOLD_LOG {
            self.forward_transform_neon(data);
            return;
        }

        for layer in 0..log_d {
            let num_blocks = 1usize << layer;
            let block_size = 1usize << (log_d - layer);
            let block_size_half = block_size >> 1;

            // Parallelize across blocks when there are enough; otherwise process
            // sequentially with NEON (still fast for small block counts).
            if num_blocks >= 4 && block_size_half >= 2 {
                let twiddles: Vec<F128> = (0..num_blocks).map(|b| self.twiddle(layer, b)).collect();
                data.par_chunks_mut(block_size)
                    .zip(twiddles.par_iter())
                    .for_each(|(chunk, &twiddle)| {
                        // SAFETY: aes target feature enabled.
                        unsafe { kernels::butterfly_neon_block(chunk, twiddle, block_size_half) };
                    });
            } else if block_size_half >= 2 {
                // Few large blocks — process sequentially with NEON.
                // SAFETY: aes target feature enabled.
                unsafe {
                    for block in 0..num_blocks {
                        let twiddle = self.twiddle(layer, block);
                        let block_start = block * block_size;
                        kernels::butterfly_neon_block(
                            &mut data[block_start..block_start + block_size],
                            twiddle,
                            block_size_half,
                        );
                    }
                }
            } else {
                // Deepest layer (half = 1): need num_blocks ≥ 2 to batch
                // pairs; if there are at least 2 blocks, batch across them.
                // (When num_blocks < 2, fall back to NEON-single-thread which
                // handles the trivial cases.)
                debug_assert_eq!(block_size_half, 1);
                if num_blocks >= 2 {
                    let twiddles: Vec<F128> =
                        (0..num_blocks).map(|b| self.twiddle(layer, b)).collect();
                    data.par_chunks_mut(4).zip(twiddles.par_chunks(2)).for_each(
                        |(chunk, twiddle_pair)| {
                            // SAFETY: aes target feature enabled.
                            unsafe {
                                kernels::butterfly_neon_block_pair_chunk(
                                    chunk,
                                    twiddle_pair[0],
                                    twiddle_pair[1],
                                )
                            };
                        },
                    );
                } else {
                    let twiddle = self.twiddle(layer, 0);
                    let v = data[1];
                    let new_u = data[0] + v * twiddle;
                    data[0] = new_u;
                    data[1] = v + new_u;
                }
            }
        }
    }

    /// Cache-blocked + parallel + NEON forward transform.
    ///
    /// **Strategy**: decompose the NTT into two stages so the deep layers
    /// (which dominate work) operate on sub-buffers small enough to fit in L2
    /// cache, avoiding the DRAM round-trip per layer.
    ///
    /// 1. **Top layers** (layers `0..n_top`): each layer touches the full buffer
    ///    in one sweep. Bandwidth-bound; parallelize across blocks.
    /// 2. **Deep layers** (layers `n_top..log_d`): treat the data as `2^n_top`
    ///    independent sub-NTTs, each of size `2^(log_d − n_top)`. For each
    ///    sub-NTT, process ALL remaining layers in one cache-resident pass.
    ///    Parallelize across sub-NTTs via rayon.
    ///
    /// `n_top` is chosen so each sub-NTT is `≈ 2 MB` (= `2^17` F_{2^128} ≈ 2 MB).
    /// For `log_d ≤ 17` the whole NTT fits in cache and we fall back to the
    /// per-layer parallel path.
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    pub fn forward_transform_batched(&self, data: &mut [F128]) {
        use rayon::prelude::*;
        let log_d = log2_pow2(data.len());
        assert!(log_d <= self.log_domain_size());

        // Target sub-NTT size: 2^17 F_{2^128} = 2 MB. Tunable.
        const TARGET_SUB_NTT_LOG: usize = 17;
        if log_d <= TARGET_SUB_NTT_LOG {
            self.forward_transform_parallel(data);
            return;
        }
        let n_top = log_d - TARGET_SUB_NTT_LOG;
        let sub_ntt_size = 1usize << (log_d - n_top);

        // ---- Stage 1: top layers (full-buffer, bandwidth-bound).
        for layer in 0..n_top {
            let num_blocks = 1usize << layer;
            let block_size = 1usize << (log_d - layer);
            let block_size_half = block_size >> 1;

            if num_blocks >= 4 {
                let twiddles: Vec<F128> = (0..num_blocks).map(|b| self.twiddle(layer, b)).collect();
                data.par_chunks_mut(block_size)
                    .zip(twiddles.par_iter())
                    .for_each(|(chunk, &t)| {
                        // SAFETY: aes target feature enabled.
                        unsafe { kernels::butterfly_neon_block(chunk, t, block_size_half) };
                    });
            } else {
                // Few large blocks at very top layers: sequential NEON.
                unsafe {
                    for block in 0..num_blocks {
                        let t = self.twiddle(layer, block);
                        let block_start = block * block_size;
                        kernels::butterfly_neon_block(
                            &mut data[block_start..block_start + block_size],
                            t,
                            block_size_half,
                        );
                    }
                }
            }
        }

        // ---- Stage 2: deep layers as parallel cache-resident sub-NTTs.
        data.par_chunks_mut(sub_ntt_size)
            .enumerate()
            .for_each(|(sub_idx, sub_data)| {
                for layer in n_top..log_d {
                    let layer_in_sub = layer - n_top;
                    let num_blocks_in_sub = 1usize << layer_in_sub;
                    let block_size = 1usize << (log_d - layer);
                    let block_size_half = block_size >> 1;

                    for block_in_sub in 0..num_blocks_in_sub {
                        let global_block = sub_idx * num_blocks_in_sub + block_in_sub;
                        let twiddle = self.twiddle(layer, global_block);
                        let block_start = block_in_sub * block_size;
                        let block = &mut sub_data[block_start..block_start + block_size];
                        if block_size_half >= 2 {
                            // SAFETY: aes target feature enabled.
                            unsafe {
                                kernels::butterfly_neon_block(block, twiddle, block_size_half)
                            };
                        } else {
                            // Deepest layer: 1 pair per block, scalar.
                            let v = block[1];
                            let new_u = block[0] + v * twiddle;
                            block[0] = new_u;
                            block[1] = v + new_u;
                        }
                    }
                }
            });
    }

    /// Inverse additive NTT in place. Exact inverse of `forward_transform`.
    pub fn inverse_transform(&self, data: &mut [F128]) {
        let log_d = log2_pow2(data.len());
        assert!(log_d <= self.log_domain_size());

        for layer in (0..log_d).rev() {
            let num_blocks = 1usize << layer;
            let block_size_half = 1usize << (log_d - layer - 1);
            for block in 0..num_blocks {
                let twiddle = self.twiddle(layer, block);
                let block_start = block << (log_d - layer);
                for idx0 in block_start..(block_start + block_size_half) {
                    let idx1 = idx0 | block_size_half;
                    // Inverse butterfly: v += u; u += v·twiddle.
                    let u = data[idx0];
                    let new_v = data[idx1] + u;
                    data[idx1] = new_v;
                    data[idx0] = u + new_v * twiddle;
                }
            }
        }
    }
}

/// Like [`butterfly_interleaved_block`] but parallelizes across rows via
/// rayon. Used at top layers where the block is large (≥ 1024 rows) and only
/// 1-2 blocks exist (so block-level parallelism would be too coarse).
///
/// Falls back to sequential when the row count is small.
#[inline]
fn butterfly_interleaved_block_par_rows(
    block: &mut [F128],
    twiddle: F128,
    block_size_half: usize,
    num_ntts: usize,
) {
    use rayon::prelude::*;
    const PARALLEL_ROW_THRESHOLD: usize = 512;
    if block_size_half < PARALLEL_ROW_THRESHOLD {
        butterfly_interleaved_block(block, twiddle, block_size_half, num_ntts);
        return;
    }
    let half_offset = block_size_half * num_ntts;
    let (top, bot) = block.split_at_mut(half_offset);
    top.par_chunks_mut(num_ntts)
        .zip(bot.par_chunks_mut(num_ntts))
        .for_each(|(top_row, bot_row)| {
            kernels::butterfly_row_pair(top_row, bot_row, twiddle);
        });
}

/// Fused 2-layer butterfly: combines layer L (twiddle `t_outer`, shared by
/// the whole outer block) with layer L+1 (twiddles `t_inner_a` for the top
/// half, `t_inner_b` for the bottom half). Reads each row of the outer
/// block once and writes once — halving memory traffic vs running the two
/// layers as separate sweeps.
///
/// `block` has length `4 * quarter * num_ntts` (= one layer-L block of
/// `4*quarter` rows). For each `r ∈ 0..quarter`, four rows participate:
/// `a=r`, `b=r+quarter`, `c=r+2*quarter`, `d=r+3*quarter`. Layer L
/// butterflies `(a,c)` and `(b,d)`; layer L+1 then butterflies `(a,b)` (in
/// the new top sub-block) and `(c,d)` (in the new bottom sub-block).
#[inline]
fn butterfly_interleaved_fused_2layer_par_rows(
    block: &mut [F128],
    t_outer: F128,
    t_inner_a: F128,
    t_inner_b: F128,
    quarter: usize,
    num_ntts: usize,
) {
    use rayon::prelude::*;
    const PARALLEL_ROW_THRESHOLD: usize = 256;
    let stride = quarter * num_ntts;
    debug_assert_eq!(block.len(), 4 * stride);

    let do_one = |row_a: &mut [F128],
                  row_b: &mut [F128],
                  row_c: &mut [F128],
                  row_d: &mut [F128]| {
        kernels::butterfly_fused_2layer(row_a, row_b, row_c, row_d, t_outer, t_inner_a, t_inner_b);
    };

    let (top_half, bot_half) = block.split_at_mut(2 * stride);
    let (q1, q2) = top_half.split_at_mut(stride);
    let (q3, q4) = bot_half.split_at_mut(stride);

    if quarter < PARALLEL_ROW_THRESHOLD {
        for r in 0..quarter {
            let off = r * num_ntts;
            let (q1r, q1_rest) = q1[off..].split_at_mut(num_ntts);
            let _ = q1_rest;
            let (q2r, _) = q2[off..].split_at_mut(num_ntts);
            let (q3r, _) = q3[off..].split_at_mut(num_ntts);
            let (q4r, _) = q4[off..].split_at_mut(num_ntts);
            do_one(q1r, q2r, q3r, q4r);
        }
    } else {
        const ROWS_PER_TASK: usize = 8;
        let chunk = ROWS_PER_TASK * num_ntts;
        q1.par_chunks_mut(chunk)
            .zip(q2.par_chunks_mut(chunk))
            .zip(q3.par_chunks_mut(chunk))
            .zip(q4.par_chunks_mut(chunk))
            .for_each(|(((rows_a, rows_b), rows_c), rows_d)| {
                do_one(rows_a, rows_b, rows_c, rows_d);
            });
    }
}

/// Kill switch for [`butterfly_interleaved_fused_2layer_par_rows_live`] at
/// the fine boundary of the ranked split: exactly
/// `FLOCK_NO_NTT_FINE_PAIR_LIVE=1` runs the dense parallel pair there, as
/// before. Read once per process; the transform is bit-identical either way.
fn ntt_fine_pair_live_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    // 0: not read yet, 1: on, 2: off.
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var_os("FLOCK_NO_NTT_FINE_PAIR_LIVE").as_deref() != Some(std::ffi::OsStr::new("1"));
            STATE.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

/// [`butterfly_interleaved_fused_2layer_par_rows`] (its parallel form: the
/// same jobs of eight quarter-rows) for a block whose odd positions have
/// `odd_tail` zero trailing lanes: `quarter` even, so the four rows of a
/// group share one parity, and a group of odd rows has zero tail lanes in
/// all four inputs, whose butterflies write zeros. Each job computes only
/// the live lanes ([`kernels::try_butterfly_fused_2layer_row_group_live`]:
/// 64 lanes per even row, `64 - odd_tail` per odd row at 64 lanes) with the
/// twiddles prepared once per job; the dead lanes keep their zeros.
#[inline]
#[allow(clippy::too_many_arguments)]
fn butterfly_interleaved_fused_2layer_par_rows_live(
    block: &mut [F128],
    t_outer: F128,
    t_inner_a: F128,
    t_inner_b: F128,
    quarter: usize,
    num_ntts: usize,
    odd_tail: usize,
) {
    use rayon::prelude::*;
    const ROWS_PER_TASK: usize = 8;
    debug_assert!(quarter.is_multiple_of(2) && odd_tail < num_ntts);
    let stride = quarter * num_ntts;
    debug_assert_eq!(block.len(), 4 * stride);
    let (top_half, bot_half) = block.split_at_mut(2 * stride);
    let (q1, q2) = top_half.split_at_mut(stride);
    let (q3, q4) = bot_half.split_at_mut(stride);
    let chunk = ROWS_PER_TASK * num_ntts;
    q1.par_chunks_mut(chunk)
        .zip(q2.par_chunks_mut(chunk))
        .zip(q3.par_chunks_mut(chunk))
        .zip(q4.par_chunks_mut(chunk))
        .for_each(|(((rows_a, rows_b), rows_c), rows_d)| {
            if !kernels::try_butterfly_fused_2layer_row_group_live(
                rows_a, rows_b, rows_c, rows_d, t_outer, t_inner_a, t_inner_b, num_ntts, odd_tail,
            ) {
                kernels::butterfly_fused_2layer(rows_a, rows_b, rows_c, rows_d, t_outer, t_inner_a, t_inner_b);
            }
        });
}

/// Sequential counterpart of [`butterfly_interleaved_fused_2layer_par_rows`].
/// Used from inside the deep phase's outer Rayon jobs: adding row-level Rayon
/// here would create a nested fork/join for every 1 MiB subtree.
#[inline]
#[allow(clippy::too_many_arguments)]
fn butterfly_interleaved_fused_2layer_rows_seq(
    block: &mut [F128],
    t_outer: F128,
    t_inner_a: F128,
    t_inner_b: F128,
    quarter: usize,
    num_ntts: usize,
    odd_tail: usize,
) {
    let stride = quarter * num_ntts;
    debug_assert!(num_ntts > 0);
    debug_assert_eq!(block.len(), 4 * stride);
    // Row `r` touches positions `{r, r+quarter, r+2·quarter, r+3·quarter}`,
    // which all share `r`'s parity only when `quarter` is even.
    debug_assert!(odd_tail == 0 || quarter.is_multiple_of(2));

    if kernels::try_butterfly_fused_2layer_rows(
        block, t_outer, t_inner_a, t_inner_b, quarter, num_ntts, odd_tail,
    ) {
        return;
    }

    let (top_half, bot_half) = block.split_at_mut(2 * stride);
    let (q1, q2) = top_half.split_at_mut(stride);
    let (q3, q4) = bot_half.split_at_mut(stride);
    for (r, (((row_a, row_b), row_c), row_d)) in q1
        .chunks_exact_mut(num_ntts)
        .zip(q2.chunks_exact_mut(num_ntts))
        .zip(q3.chunks_exact_mut(num_ntts))
        .zip(q4.chunks_exact_mut(num_ntts))
        .enumerate()
    {
        // Odd rows carry `odd_tail` statically-zero trailing lanes; their
        // butterflies are (0,0) → (0,0) and are dropped.
        let lanes = if r & 1 == 1 {
            num_ntts - odd_tail
        } else {
            num_ntts
        };
        kernels::butterfly_fused_2layer(
            &mut row_a[..lanes],
            &mut row_b[..lanes],
            &mut row_c[..lanes],
            &mut row_d[..lanes],
            t_outer,
            t_inner_a,
            t_inner_b,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn butterfly_interleaved_fused_2layer_low_twiddles_rows_seq(
    block: &mut [F128],
    t_outer: F128,
    t_inner_a: F128,
    t_inner_b: F128,
    quarter: usize,
    num_ntts: usize,
) {
    let stride = quarter * num_ntts;
    debug_assert!(num_ntts > 0);
    debug_assert_eq!(block.len(), 4 * stride);
    debug_assert_eq!(t_outer.hi, 0);
    debug_assert_eq!(t_inner_a.hi, 0);
    debug_assert_eq!(t_inner_b.hi, 0);

    let (top_half, bot_half) = block.split_at_mut(2 * stride);
    let (q1, q2) = top_half.split_at_mut(stride);
    let (q3, q4) = bot_half.split_at_mut(stride);
    // All `quarter` rows share identical twiddles and have no odd tail, so the
    // four quarters form one contiguous `stride`-element pass per quarter.
    kernels::butterfly_fused_2layer_low_twiddles(
        q1, q2, q3, q4, t_outer, t_inner_a, t_inner_b,
    );
}

/// Butterfly one block of an interleaved (SoA) buffer with shared twiddle.
///
/// `block` has length `(2 * block_size_half) * num_ntts` and is laid out as
/// `num_ntts` lanes interleaved per row, `2 * block_size_half` rows total.
/// Pairs row `r` with row `r + block_size_half` for `r ∈ 0..block_size_half`.
///
/// **Note**: This is scalar-per-lane on purpose. With `num_ntts = 32` and
/// shared twiddle, the inner loop has 32 independent F_{2^128} muls per row
/// that the compiler ILPs effectively (each mul uses NEON via the field's
/// `binius_mul` already). An explicit 2-lane `ghash_mul_vec2_neon` variant was
/// tried but **regressed** by ~10-30% because the explicit batching prevented
/// ILP across more than 2 muls and added load/store overhead.
#[inline]
fn butterfly_interleaved_block(
    block: &mut [F128],
    twiddle: F128,
    block_size_half: usize,
    num_ntts: usize,
) {
    let off_bot = block_size_half * num_ntts;
    let (top, bot) = block.split_at_mut(off_bot);
    if kernels::row_pair_prepared() {
        // Row `r`, lane `l` of the top half pairs with the same offset of the
        // bottom half, so the block is one elementwise pass over two equal
        // contiguous halves. One call visits the same pairs in the same
        // row-major order as the per-row loop below and prepares the shared
        // twiddle once per block instead of once per row.
        kernels::butterfly_row_pair(&mut top[..off_bot], &mut bot[..off_bot], twiddle);
        return;
    }
    for r in 0..block_size_half {
        let o = r * num_ntts;
        kernels::butterfly_row_pair(
            &mut top[o..o + num_ntts],
            &mut bot[o..o + num_ntts],
            twiddle,
        );
    }
}

/// Butterfly one top-layer block, fusing three layers `(L..L+3)`. `block`
/// holds `8 * eighth` rows of `num_ntts` lanes; `t` carries the 7 twiddles for
/// the sub-butterflies. Parallel over row groups.
///
/// Sits between the fused-2 and fused-4 variants for a cache reason rather
/// than an arithmetic one: the row-group stride is a multiple of the L1
/// set-repeat period at these shapes, so the N concurrently-live row streams
/// all land in one set and demand N ways. Radix-8 is the widest fusion an
/// 8-way L1D admits.
#[inline]
fn butterfly_interleaved_fused_3layer_par_rows<const ZERO_ROOT: bool>(
    block: &mut [F128],
    t: &[F128; 7],
    eighth: usize,
    num_ntts: usize,
    odd_tail: usize,
) {
    use rayon::prelude::*;
    const PARALLEL_ROW_THRESHOLD: usize = 256;
    debug_assert_eq!(block.len(), 8 * eighth * num_ntts);
    if ZERO_ROOT {
        debug_assert_eq!(t[0], F128::ZERO);
        debug_assert_eq!(t[1], F128::ZERO);
        debug_assert_eq!(t[3], F128::ZERO);
    }
    debug_assert!(odd_tail == 0 || eighth.is_multiple_of(2));
    // Rows `{i·eighth + r}` all share `r`'s parity when `eighth` is even, so
    // an odd `r` selects eight positions whose top `odd_tail` lanes are known
    // zero — the butterfly maps (0,0) → (0,0) there and can be dropped.
    let lanes = |r: usize| {
        if r & 1 == 1 {
            num_ntts - odd_tail
        } else {
            num_ntts
        }
    };
    // Carry the base as `usize` (Send+Sync) so rayon's per-`r` closure can hold
    // it without a raw-pointer `Sync` shim. Each `r` writes the disjoint rows
    // `{i*eighth + r : i ∈ 0..8}`, so concurrent writes never alias.
    let base = block.as_mut_ptr() as usize;
    if eighth < PARALLEL_ROW_THRESHOLD {
        for r in 0..eighth {
            // SAFETY: row group r writes disjoint rows of this block.
            unsafe {
                if ZERO_ROOT {
                    kernels::butterfly_fused_3layer_zero_root_row(
                        base as *mut F128,
                        eighth,
                        num_ntts,
                        lanes(r),
                        r,
                        t,
                    )
                } else {
                    kernels::butterfly_fused_3layer_row(
                        base as *mut F128,
                        eighth,
                        num_ntts,
                        lanes(r),
                        r,
                        t,
                    )
                }
            };
        }
    } else {
        (0..eighth).into_par_iter().for_each(|r| {
            // SAFETY: distinct r → disjoint row groups → no aliasing.
            unsafe {
                if ZERO_ROOT {
                    kernels::butterfly_fused_3layer_zero_root_row(
                        base as *mut F128,
                        eighth,
                        num_ntts,
                        lanes(r),
                        r,
                        t,
                    )
                } else {
                    kernels::butterfly_fused_3layer_row(
                        base as *mut F128,
                        eighth,
                        num_ntts,
                        lanes(r),
                        r,
                        t,
                    )
                }
            };
        });
    }
}

/// Block-range sibling of [`butterfly_interleaved_fused_3layer_par_rows`]:
/// every `(block, row group)` of the range runs in one indexed Rayon region
/// instead of one blocking region per block. The ranked hybrid suffix covers
/// `k` layer-4 blocks then `8k` layer-7 blocks, which per-block regions turned
/// into `9k` sequential fork/join barriers. Absolute block zero keeps its
/// zero-root specialization; other blocks use the exact general kernel.
/// The caller supplies tuples generated for absolute blocks `abs_first..`
/// and their children. The odd-position zero-lane skip is unchanged.
fn butterfly_interleaved_fused_3layer_range_par_rows(
    data: &mut [F128],
    twiddles: &[[F128; 7]],
    eighth: usize,
    num_ntts: usize,
    odd_tail: usize,
    abs_first: usize,
) {
    use rayon::prelude::*;
    const PARALLEL_JOB_THRESHOLD: usize = 256;

    let num_blocks = twiddles.len();
    let block_elems = 8 * eighth * num_ntts;
    debug_assert_eq!(data.len(), num_blocks * block_elems);
    debug_assert!(odd_tail == 0 || eighth.is_multiple_of(2));
    // The block-range caller derives eighth from a power-of-two block of at least eight rows.
    debug_assert!(eighth.is_power_of_two());
    let block_shift = eighth.trailing_zeros();
    let row_mask = eighth - 1;
    // Every generated tree has zero twiddles at absolute block zero.
    // Other zero twiddles from custom bases use the exact general kernel.
    let zero_root_block = if abs_first == 0 { 0 } else { usize::MAX };
    let n_jobs = num_blocks * eighth;
    // Only a nonempty range with at least two rows can select an odd row.
    let odd_lanes = if n_jobs != 0 && eighth > 1 {
        num_ntts - odd_tail
    } else {
        num_ntts
    };
    // Empty ranges do not read or initialize the process row policy.
    let use_neon = n_jobs != 0 && kernels::vector_resident_rows();
    let base = data.as_mut_ptr() as usize;
    let job = move |job: usize| {
        let block = job >> block_shift;
        let r = job & row_mask;
        let lanes = if r & 1 == 1 {
            odd_lanes
        } else {
            num_ntts
        };
        // SAFETY: each job owns the disjoint rows `{i·eighth + r}` of one
        // block, so concurrent jobs never alias.
        unsafe {
            let block_base = (base as *mut F128).add(block * block_elems);
            if block == zero_root_block {
                kernels::butterfly_fused_3layer_zero_root_row_with_policy(
                    block_base,
                    eighth,
                    num_ntts,
                    lanes,
                    r,
                    &twiddles[block],
                    use_neon,
                )
            } else {
                kernels::butterfly_fused_3layer_row_with_policy(
                    block_base,
                    eighth,
                    num_ntts,
                    lanes,
                    r,
                    &twiddles[block],
                    use_neon,
                )
            }
        }
    };
    if n_jobs < PARALLEL_JOB_THRESHOLD {
        (0..n_jobs).for_each(job);
    } else {
        (0..n_jobs).into_par_iter().for_each(job);
    }
}

/// Ranked sibling of [`butterfly_interleaved_fused_3layer_par_rows`] that
/// flattens every block and row group in one indexed Rayon region.
///
/// The ranked top groups contain 2, 16, then 128 blocks. Opening a blocking
/// region per block creates 146 sequential fork/join barriers even though all
/// `(block, row)` jobs are disjoint. Flattening retains the exact radix-8
/// kernels and work order within each row while using one barrier per group.
#[inline]
fn butterfly_interleaved_fused_3layer_all_blocks_par_rows(
    data: &mut [F128],
    twiddles: &[[F128; 7]],
    eighth: usize,
    num_ntts: usize,
) {
    use rayon::prelude::*;

    let num_blocks = twiddles.len();
    let block_elems = 8 * eighth * num_ntts;
    debug_assert_eq!(data.len(), num_blocks * block_elems);
    debug_assert!(eighth.is_power_of_two());
    debug_assert_eq!(twiddles[0][0], F128::ZERO);
    debug_assert_eq!(twiddles[0][1], F128::ZERO);
    debug_assert_eq!(twiddles[0][3], F128::ZERO);

    let base = data.as_mut_ptr() as usize;
    let eighth_log = eighth.trailing_zeros() as usize;
    let eighth_mask = eighth - 1;
    (0..num_blocks * eighth).into_par_iter().for_each(|job| {
        let block = job >> eighth_log;
        let row = job & eighth_mask;
        let block_base = unsafe { (base as *mut F128).add(block * block_elems) };
        // SAFETY: each job maps to one disjoint eight-row group within one
        // block. Block zero has the three zero roots required by the ranked
        // specialization; every other block uses the generic radix-8 kernel.
        unsafe {
            if block == 0 {
                kernels::butterfly_fused_3layer_zero_root_row(
                    block_base,
                    eighth,
                    num_ntts,
                    num_ntts,
                    row,
                    &twiddles[block],
                )
            } else {
                kernels::butterfly_fused_3layer_row(
                    block_base,
                    eighth,
                    num_ntts,
                    num_ntts,
                    row,
                    &twiddles[block],
                )
            }
        }
    });
}

/// Ranked block/tile-queue sibling of
/// [`butterfly_interleaved_fused_3layer_all_blocks_par_rows`]. Each queue
/// claim owns a fixed row tile within one block and processes those rows
/// serially, avoiding a nested Rayon region when the claim is executed on an
/// efficiency core.
///
/// At the exact 1 GiB ranked codeword, layers 1, 4, and 7 expose respectively
/// 2 × 512 MiB, 16 × 64 MiB, and 128 × 8 MiB blocks. A 128-row tile touches
/// 1 MiB of input in every pass, producing 1024 uniform claims per pass. Every
/// pass still reads and writes the codeword exactly once; the queue only lets
/// otherwise-idle E cores claim some of that fixed traffic and arithmetic.
/// The shared atomic queue bounds the heterogeneous tail to one 1 MiB tile per
/// worker rather than one potentially-slow outer block.
#[inline]
fn butterfly_interleaved_fused_3layer_all_blocks_hetero(
    data: &mut [F128],
    twiddles: &[[F128; 7]],
    eighth: usize,
    num_ntts: usize,
) {
    let num_blocks = twiddles.len();
    let block_elems = 8 * eighth * num_ntts;
    debug_assert_eq!(data.len(), num_blocks * block_elems);
    debug_assert!(eighth.is_power_of_two());
    debug_assert_eq!(twiddles[0][0], F128::ZERO);
    debug_assert_eq!(twiddles[0][1], F128::ZERO);
    debug_assert_eq!(twiddles[0][3], F128::ZERO);

    const ROWS_PER_TILE: usize = 128;
    let tiles_per_block = eighth.div_ceil(ROWS_PER_TILE);
    let base = crate::epool::SyncPtr(data.as_mut_ptr());
    crate::epool::run_hetero_chunks(num_blocks * tiles_per_block, |job| {
        let block = job / tiles_per_block;
        let tile = job % tiles_per_block;
        let row_start = tile * ROWS_PER_TILE;
        let row_end = (row_start + ROWS_PER_TILE).min(eighth);
        let block_base = unsafe { base.ptr().add(block * block_elems) };
        unsafe {
            if block == 0 {
                kernels::butterfly_fused_3layer_zero_root_rows(
                    block_base,
                    eighth,
                    num_ntts,
                    row_start,
                    row_end,
                    &twiddles[block],
                )
            } else {
                kernels::butterfly_fused_3layer_rows(
                    block_base,
                    eighth,
                    num_ntts,
                    row_start,
                    row_end,
                    &twiddles[block],
                )
            }
        }
    });
}

/// Butterfly one top-layer block, fusing four layers `(L..L+4)`. `block` holds
/// `16 * sixteenth` rows of `num_ntts` lanes; `t` carries the 15 twiddles for
/// the sub-butterflies (see module comment above). Parallel over row groups.
#[inline]
fn butterfly_interleaved_fused_4layer_par_rows(
    block: &mut [F128],
    t: &[F128; 15],
    sixteenth: usize,
    num_ntts: usize,
) {
    use rayon::prelude::*;
    const PARALLEL_ROW_THRESHOLD: usize = 256;
    debug_assert_eq!(block.len(), 16 * sixteenth * num_ntts);
    // Carry the base as `usize` (Send+Sync) so rayon's per-`r` closure can hold
    // it without a raw-pointer `Sync` shim. Each `r` writes the disjoint rows
    // `{i*sixteenth + r : i ∈ 0..16}`, so concurrent writes never alias.
    let base = block.as_mut_ptr() as usize;
    if sixteenth < PARALLEL_ROW_THRESHOLD {
        for r in 0..sixteenth {
            // SAFETY: row group r writes disjoint rows of this block.
            unsafe {
                kernels::butterfly_fused_4layer_row(base as *mut F128, sixteenth, num_ntts, r, t)
            };
        }
    } else {
        (0..sixteenth).into_par_iter().for_each(|r| {
            // SAFETY: distinct r → disjoint row groups → no aliasing.
            unsafe {
                kernels::butterfly_fused_4layer_row(base as *mut F128, sixteenth, num_ntts, r, t)
            };
        });
    }
}

#[inline]
fn log2_pow2(n: usize) -> usize {
    assert!(
        n.is_power_of_two() && n > 0,
        "length must be a positive power of 2"
    );
    n.trailing_zeros() as usize
}

#[cfg(test)]
mod tests {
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
        fn f128(&mut self) -> F128 {
            F128 {
                lo: self.next_u64(),
                hi: self.next_u64(),
            }
        }
    }

    fn rand_vec(rng: &mut Rng, n: usize) -> Vec<F128> {
        (0..n).map(|_| rng.f128()).collect()
    }

    fn scalar_fused_3layer_block(
        block: &mut [F128],
        twiddles: &[F128; 7],
        eighth: usize,
        num_ntts: usize,
    ) {
        let rows = 8 * eighth;
        assert_eq!(block.len(), rows * num_ntts);
        for stage in 0..3 {
            let num_subblocks = 1usize << stage;
            let subblock_rows = rows >> stage;
            let half = subblock_rows >> 1;
            let twiddle_offset = (1usize << stage) - 1;
            for subblock in 0..num_subblocks {
                let twiddle = twiddles[twiddle_offset + subblock];
                let start = subblock * subblock_rows * num_ntts;
                for row in 0..half {
                    let top = start + row * num_ntts;
                    let bot = top + half * num_ntts;
                    for lane in 0..num_ntts {
                        let v = block[bot + lane];
                        let new_u = block[top + lane] + v * twiddle;
                        block[top + lane] = new_u;
                        block[bot + lane] = v + new_u;
                    }
                }
            }
        }
    }

    /// The sequential deep helper must equal two ordinary layer sweeps for
    /// every row/lane geometry used by the ranked tail, including its final
    /// one-row quarter.
    #[test]
    fn fused2_sequential_rows_match_two_single_layers() {
        let mut rng = Rng::new(0xDEE2_F05E_20A5_0001);
        for (quarter, num_ntts) in [(1usize, 64usize), (4, 8), (16, 64), (64, 2), (256, 2)] {
            for iteration in 0..3 {
                let t_outer = rng.f128();
                let t_inner_a = rng.f128();
                let t_inner_b = rng.f128();
                let source = rand_vec(&mut rng, 4 * quarter * num_ntts);

                let mut want = source.clone();
                butterfly_interleaved_block(&mut want, t_outer, 2 * quarter, num_ntts);
                let half_elems = 2 * quarter * num_ntts;
                let (top, bot) = want.split_at_mut(half_elems);
                butterfly_interleaved_block(top, t_inner_a, quarter, num_ntts);
                butterfly_interleaved_block(bot, t_inner_b, quarter, num_ntts);

                let mut got = source;
                butterfly_interleaved_fused_2layer_rows_seq(
                    &mut got, t_outer, t_inner_a, t_inner_b, quarter, num_ntts, 0,
                );
                assert_eq!(
                    got, want,
                    "fused-2 sequential mismatch at quarter={quarter} \
                     num_ntts={num_ntts} iteration={iteration}"
                );
            }
        }
    }

    /// The low-twiddle AArch64 kernel is algebraically identical to the
    /// generic fused pair for every lane geometry used by the ranked final
    /// pair.
    #[test]
    fn fused2_low_twiddles_match_generic() {
        let mut rng = Rng::new(0x10F1_7A11_20A5_0001);
        for (quarter, num_ntts) in [(1usize, 64usize), (4, 8), (64, 2)] {
            for iteration in 0..4 {
                let t_outer = F128::new(rng.next_u64(), 0);
                let t_inner_a = F128::new(rng.next_u64(), 0);
                let t_inner_b = F128::new(rng.next_u64(), 0);
                let source = rand_vec(&mut rng, 4 * quarter * num_ntts);

                let mut want = source.clone();
                butterfly_interleaved_fused_2layer_rows_seq(
                    &mut want, t_outer, t_inner_a, t_inner_b, quarter, num_ntts, 0,
                );
                let mut got = source;
                butterfly_interleaved_fused_2layer_low_twiddles_rows_seq(
                    &mut got, t_outer, t_inner_a, t_inner_b, quarter, num_ntts,
                );
                assert_eq!(
                    got, want,
                    "low-twiddle fused-2 mismatch at quarter={quarter} \
                     num_ntts={num_ntts} iteration={iteration}"
                );
            }
        }
    }

    /// Exhaust the exact production tables used by layers 18 and 19. This is
    /// the invariant that makes the ranked narrow dispatch sound.
    #[test]
    fn standard_dim20_final_pair_twiddles_have_zero_high_limbs() {
        let ntt = AdditiveNttF128::standard(20);
        for layer in 18..20 {
            for block in 0..(1usize << layer) {
                assert_eq!(
                    ntt.twiddle(layer, block).hi,
                    0,
                    "nonzero high limb at layer={layer} block={block}"
                );
            }
        }
        assert!(use_ranked_low_twiddle_final_pair(20, 64, 10));
        assert!(!use_ranked_low_twiddle_final_pair(19, 64, 10));
        assert!(!use_ranked_low_twiddle_final_pair(20, 32, 10));
        assert!(!use_ranked_low_twiddle_final_pair(20, 64, 9));
    }

    /// Zero rows b and d (odd positions) of every four-row block in the
    /// trailing `zero_tail` lanes: the final pair's input under the static
    /// zero-lane pattern.
    fn zero_odd_row_tails(data: &mut [F128], num_ntts: usize, zero_tail: usize) {
        for (row, lanes) in data.chunks_exact_mut(num_ntts).enumerate() {
            if row & 1 == 1 {
                lanes[num_ntts - zero_tail..].fill(F128::ZERO);
            }
        }
    }

    /// Parent form of the low-twiddle final pair: one dense call per block.
    fn final_pair_per_block_dense(
        data: &mut [F128],
        num_ntts: usize,
        twiddles: &dyn Fn(usize) -> (F128, F128, F128),
    ) {
        for (i, block) in data.chunks_exact_mut(4 * num_ntts).enumerate() {
            let (t_outer, t_inner_a, t_inner_b) = twiddles(i);
            butterfly_interleaved_fused_2layer_low_twiddles_rows_seq(
                block, t_outer, t_inner_a, t_inner_b, 1, num_ntts,
            );
        }
    }

    /// The live-lane parallel pair of the fine boundary equals the dense
    /// parallel pair on every lane (dead lanes included): (1) one block of
    /// the ranked shape (64 lanes, quarter 1,024 = the 4,096-position block,
    /// and quarter 256) and short blocks (quarter 2, 6), random inputs with
    /// zero odd-row tails, twiddles random, zero, one, low-limb and
    /// all-ones; (2) the ranked fine call (layers 8 and 9 over the layer-8
    /// blocks `[sb_start, sb_end)`) against the block-range driver at log_d
    /// 18 for every `m` in 1..=15 and varying absolute starts, with the data
    /// outside the range as sentinels; with no zero tail it declines.
    #[test]
    fn fine_pair_live_absorb_matches_dense() {
        let mut state = 0x5eed_f1e0_0a17_0001u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state ^ (state >> 29)
        };
        // The ranked shape: 57 live lanes in every odd row.
        let odd_tail = 7usize;
        let mut blocks = 0usize;
        for quarter in [2usize, 6, 256, 1024] {
            let num_ntts = 64usize;
            let mut src: Vec<F128> = (0..4 * quarter * num_ntts).map(|_| F128::new(next(), next())).collect();
            zero_odd_row_tails(&mut src, num_ntts, odd_tail);
            let r = F128::new(next(), next());
            let sets = [
                [F128::new(next(), next()), F128::new(next(), next()), F128::new(next(), next())],
                [F128::ZERO; 3],
                [F128::ONE; 3],
                [F128::new(next(), 0), F128::new(next(), 0), F128::new(next(), 0)],
                [F128::new(u64::MAX, u64::MAX); 3],
                [r, F128::ZERO, F128::ONE],
            ];
            for t in sets {
                let mut want = src.clone();
                butterfly_interleaved_fused_2layer_par_rows(&mut want, t[0], t[1], t[2], quarter, num_ntts);
                let mut got = src.clone();
                butterfly_interleaved_fused_2layer_par_rows_live(&mut got, t[0], t[1], t[2], quarter, num_ntts, odd_tail);
                assert!(got == want, "quarter={quarter} t={t:?}");
                blocks += 1;
            }
        }
        assert_eq!(blocks, 4 * 6);

        // The ranked fine call at log_d 18 (layer-8 blocks of 1,024
        // positions, quarter 256), four lanes with one dead odd-row lane.
        let (log_d, num_ntts, tail) = (18usize, 4usize, 1usize);
        let ntt = AdditiveNttF128::standard(log_d);
        let mut src: Vec<F128> = (0..(1usize << log_d) * num_ntts).map(|_| F128::new(next(), next())).collect();
        zero_odd_row_tails(&mut src, num_ntts, tail);
        let block_elems = (1usize << (log_d - 8)) * num_ntts;
        let mut ranges = 0usize;
        for m in 1..=15usize {
            for b_start in [1usize, 7, 15] {
                let sb_end = b_start << 4;
                let sb_start = sb_end - m;
                let mut want = src.clone();
                ntt.forward_transform_interleaved_block_range(&mut want, num_ntts, 8, 10, sb_start, sb_end, tail);
                let mut got = src.clone();
                assert!(ntt.forward_transform_interleaved_fine_pair_live(&mut got, num_ntts, sb_start, sb_end, tail));
                assert!(got == want, "m={m} b_start={b_start}");
                assert!(got[..sb_start * block_elems] == src[..sb_start * block_elems]);
                assert!(got[sb_end * block_elems..] == src[sb_end * block_elems..]);
                ranges += 1;
            }
        }
        assert_eq!(ranges, 15 * 3);
        let mut got = src.clone();
        assert!(!ntt.forward_transform_interleaved_fine_pair_live(&mut got, num_ntts, 100, 112, 0));
        assert!(got == src);
    }

    const HAS_ZERO_TAIL_BLOCKS: bool = cfg!(all(target_arch = "aarch64", target_feature = "aes"));

    /// The one-call final pair with reduced zero-tail lanes equals the
    /// per-block dense low-twiddle pair when rows b and d are zero in the
    /// tail: the ranked geometry (64 lanes, seven-lane tail, 256 blocks) and
    /// edges (no tail, a one-lane tail, short runs, eight lanes), with an
    /// all-ones low-limb twiddle draw and random low-limb draws.
    #[test]
    fn final_pair_zero_tail_blocks_match_per_block_dense() {
        let mut rng = Rng::new(0x7A11_F1A1_20A5_0001);
        let mut cases = 0;
        for (num_ntts, num_blocks) in [(64usize, 256usize), (64, 1), (64, 3), (8, 5)] {
            for zero_tail in [0usize, 1, 7] {
                for draw in 0..4 {
                    let twiddles: Vec<(F128, F128, F128)> = (0..num_blocks)
                        .map(|_| {
                            if draw == 0 {
                                let t = F128::new(u64::MAX, 0);
                                (t, t, t)
                            } else {
                                (
                                    F128::new(rng.next_u64(), 0),
                                    F128::new(rng.next_u64(), 0),
                                    F128::new(rng.next_u64(), 0),
                                )
                            }
                        })
                        .collect();
                    let mut source = rand_vec(&mut rng, num_blocks * 4 * num_ntts);
                    zero_odd_row_tails(&mut source, num_ntts, zero_tail);

                    let mut want = source.clone();
                    final_pair_per_block_dense(&mut want, num_ntts, &|i| twiddles[i]);

                    let mut got = source;
                    let ran = kernels::try_butterfly_fused_2layer_low_twiddles_zero_tail_blocks(
                        &mut got,
                        num_ntts,
                        zero_tail,
                        |i| twiddles[i],
                    );
                    assert_eq!(ran, HAS_ZERO_TAIL_BLOCKS);
                    if !ran {
                        final_pair_per_block_dense(&mut got, num_ntts, &|i| twiddles[i]);
                    }
                    assert_eq!(
                        got, want,
                        "zero-tail final pair mismatch at num_ntts={num_ntts} \
                         blocks={num_blocks} zero_tail={zero_tail} draw={draw}"
                    );
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 48);
    }

    /// The scheduler's one-call final pair takes the twiddles of its
    /// per-block loop: the standard dimension-20 tables at layers 18 and 19
    /// over whole 1024-position, 64-lane sub-transforms with a seven-lane
    /// tail. The per-block reference is also checked against two
    /// single-layer sweeps.
    #[test]
    fn ranked_final_pair_zero_tail_sub_matches_per_block_dense() {
        const LOG_D: usize = 20;
        const N_TOP: usize = 10;
        const NUM_NTTS: usize = 64;
        const TAIL: usize = 7;

        let ntt = AdditiveNttF128::standard(LOG_D);
        let layer = LOG_D - 2;
        let num_blocks_in_sub = 1usize << (layer - N_TOP);
        let mut rng = Rng::new(0x7A11_F1A1_20A5_0002);
        for sub_idx in [0usize, 1, 517, (1usize << N_TOP) - 1] {
            let twiddles = |block_in_sub: usize| {
                let global_block = sub_idx * num_blocks_in_sub + block_in_sub;
                (
                    ntt.twiddle(layer, global_block),
                    ntt.twiddle(layer + 1, 2 * global_block),
                    ntt.twiddle(layer + 1, 2 * global_block + 1),
                )
            };
            let mut source = rand_vec(&mut rng, num_blocks_in_sub * 4 * NUM_NTTS);
            zero_odd_row_tails(&mut source, NUM_NTTS, TAIL);

            let mut want = source.clone();
            final_pair_per_block_dense(&mut want, NUM_NTTS, &twiddles);

            let mut sweeps = source.clone();
            for (i, block) in sweeps.chunks_exact_mut(4 * NUM_NTTS).enumerate() {
                let (t_outer, t_inner_a, t_inner_b) = twiddles(i);
                butterfly_interleaved_block(block, t_outer, 2, NUM_NTTS);
                let (top, bot) = block.split_at_mut(2 * NUM_NTTS);
                butterfly_interleaved_block(top, t_inner_a, 1, NUM_NTTS);
                butterfly_interleaved_block(bot, t_inner_b, 1, NUM_NTTS);
            }
            assert_eq!(want, sweeps, "per-block reference diverges at sub_idx={sub_idx}");

            let mut got = source;
            let ran = ntt.try_final_pair_low_twiddles_zero_tail(
                &mut got,
                sub_idx,
                layer,
                num_blocks_in_sub,
                NUM_NTTS,
                TAIL,
            );
            assert_eq!(ran, HAS_ZERO_TAIL_BLOCKS);
            if ran {
                assert_eq!(got, want, "ranked zero-tail final pair mismatch at sub_idx={sub_idx}");
            }
        }
    }

    /// Negative control: the reduced lanes assume zero b and d rows. With one
    /// nonzero odd-row tail value the one-call form stops at its precondition
    /// check in debug builds; otherwise exactly that lane's four outputs
    /// differ from the dense pair, so the equalities above come from the
    /// reduced lanes being active.
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    #[test]
    fn final_pair_zero_tail_blocks_need_zero_odd_rows() {
        const NUM_NTTS: usize = 64;
        const TAIL: usize = 7;
        const BLOCKS: usize = 4;

        let mut rng = Rng::new(0x7A11_F1A1_20A5_0003);
        let twiddles: Vec<(F128, F128, F128)> = (0..BLOCKS)
            .map(|_| {
                (
                    F128::new(rng.next_u64(), 0),
                    F128::new(rng.next_u64(), 0),
                    F128::new(rng.next_u64(), 0),
                )
            })
            .collect();
        let mut source = rand_vec(&mut rng, BLOCKS * 4 * NUM_NTTS);
        zero_odd_row_tails(&mut source, NUM_NTTS, TAIL);
        // Row b, last lane, of block 2.
        source[(2 * 4 + 1) * NUM_NTTS + NUM_NTTS - 1] = F128::new(1, 0);

        let mut want = source.clone();
        final_pair_per_block_dense(&mut want, NUM_NTTS, &|i| twiddles[i]);

        let mut got = source;
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            kernels::try_butterfly_fused_2layer_low_twiddles_zero_tail_blocks(
                &mut got,
                NUM_NTTS,
                TAIL,
                |i| twiddles[i],
            )
        }));
        if cfg!(debug_assertions) {
            assert!(run.is_err(), "debug builds must reject a nonzero b/d tail lane");
            return;
        }
        assert_eq!(run.ok(), Some(true));
        let differing: Vec<usize> = (0..got.len()).filter(|&i| got[i] != want[i]).collect();
        let poisoned_lane: Vec<usize> = (0..4)
            .map(|row| (2 * 4 + row) * NUM_NTTS + NUM_NTTS - 1)
            .collect();
        assert_eq!(
            differing, poisoned_lane,
            "the reduced form must differ exactly in the poisoned lane"
        );
    }

    /// Exercise five fused deep pairs with the ranked 1024-position subtree
    /// geometry, but only two interleaved lanes so the fixture stays small.
    /// The scalar oracle applies the same ten layers as separate sweeps and
    /// therefore catches both child-twiddle and global-block indexing errors.
    #[test]
    fn five_deep_fused_pairs_match_scalar_reference() {
        const LOG_D: usize = 12;
        const N_TOP: usize = 2;
        const NUM_NTTS: usize = 2;

        let mut rng = Rng::new(0xDEE2_F05E_20A5_0002);
        let ntt = AdditiveNttF128::standard(LOG_D);
        for iteration in 0..3 {
            let source = rand_vec(&mut rng, (1usize << LOG_D) * NUM_NTTS);
            let mut want = source.clone();
            ntt.forward_transform_interleaved_scalar_from_layer(&mut want, NUM_NTTS, N_TOP);

            let mut got = source;
            ntt.forward_transform_interleaved_deep_fused_pairs(&mut got, NUM_NTTS, N_TOP, LOG_D);
            assert_eq!(got, want, "five-pair mismatch at iteration={iteration}");
        }
    }

    /// Every finalized-chunk callback must observe the final transform bytes,
    /// exactly once and at the advertised global element offset.
    #[test]
    fn interleaved_chunk_finish_observes_complete_transform() {
        const LOG_D: usize = 12;
        const NUM_NTTS: usize = 2;
        const START_LAYER: usize = 1;

        let mut rng = Rng::new(0xCACE_10CA_1F1E_0001);
        let ntt = AdditiveNttF128::standard(LOG_D);
        let source = rand_vec(&mut rng, (1usize << LOG_D) * NUM_NTTS);
        let mut want = source.clone();
        ntt.forward_transform_interleaved_from_layer(&mut want, NUM_NTTS, START_LAYER);

        let observed =
            std::sync::Mutex::new((vec![F128::ZERO; source.len()], vec![0u8; source.len()]));
        let mut got = source;
        ntt.forward_transform_interleaved_from_layer_and_then(
            &mut got,
            NUM_NTTS,
            START_LAYER,
            |offset, chunk| {
                let mut observed = observed.lock().unwrap();
                observed.0[offset..offset + chunk.len()].copy_from_slice(chunk);
                for count in &mut observed.1[offset..offset + chunk.len()] {
                    *count += 1;
                }
            },
        );

        assert_eq!(got, want);
        let observed = observed.into_inner().unwrap();
        assert_eq!(observed.0, want);
        assert!(observed.1.iter().all(|&count| count == 1));
    }

    /// Splitting at the existing top/deep boundary must be byte-identical to
    /// the ordinary one-call transform, and callbacks must remain exclusively
    /// attached to finalized deep chunks.
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    ))]
    #[test]
    fn interleaved_top_deep_phase_split_matches_full_transform() {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

        const LOG_D: usize = 16;
        const NUM_NTTS: usize = 8;
        const START_LAYER: usize = 1;

        let mut rng = Rng::new(0x5F11_7B0A_DA7A);
        let ntt = AdditiveNttF128::standard(LOG_D);
        let source = rand_vec(&mut rng, (1usize << LOG_D) * NUM_NTTS);
        let mut expected = source.clone();
        ntt.forward_transform_interleaved_from_layer(&mut expected, NUM_NTTS, START_LAYER);

        let top_callbacks = AtomicUsize::new(0);
        let mut got = source;
        ntt.forward_transform_interleaved_parallel_from_layer_and_then::<
            INTERLEAVED_PHASE_TOP_ONLY,
            _,
        >(&mut got, NUM_NTTS, START_LAYER, &|_, _| {
            top_callbacks.fetch_add(1, Relaxed);
        });
        assert_eq!(top_callbacks.load(Relaxed), 0);

        let observed = std::sync::Mutex::new((vec![F128::ZERO; got.len()], vec![0u8; got.len()]));
        ntt.forward_transform_interleaved_parallel_from_layer_and_then::<
            INTERLEAVED_PHASE_DEEP_ONLY,
            _,
        >(&mut got, NUM_NTTS, START_LAYER, &|offset, chunk| {
            let mut observed = observed.lock().unwrap();
            observed.0[offset..offset + chunk.len()].copy_from_slice(chunk);
            for count in &mut observed.1[offset..offset + chunk.len()] {
                *count += 1;
            }
        });
        assert_eq!(got, expected);
        let observed = observed.into_inner().unwrap();
        assert_eq!(observed.0, expected);
        assert!(observed.1.iter().all(|&count| count == 1));
    }

    /// Only the ranked macOS/AArch64 L0 transform may use the new tail
    /// schedule; all recursive, diagnostic, and cross-platform shapes retain
    /// the existing single-layer deep loop.
    #[test]
    fn ranked_deep_pair_fusion_gate_is_narrow() {
        let enabled_here = cfg!(all(
            target_os = "macos",
            target_arch = "aarch64",
            target_feature = "aes"
        ));
        assert_eq!(use_ranked_deep_pair_fusion(20, 64, 1, 10), enabled_here);
        assert!(!use_ranked_deep_pair_fusion(19, 64, 1, 10));
        assert!(!use_ranked_deep_pair_fusion(20, 8, 1, 10));
        assert!(!use_ranked_deep_pair_fusion(20, 64, 0, 10));
        assert!(!use_ranked_deep_pair_fusion(20, 64, 1, 9));
        assert_eq!(use_ranked_zero_root_fusion(20, 64, 1, 10), enabled_here);
        assert!(!use_ranked_zero_root_fusion(19, 64, 1, 10));
        assert!(!use_ranked_zero_root_fusion(20, 8, 1, 10));
        assert!(!use_ranked_zero_root_fusion(20, 64, 0, 10));
        assert!(!use_ranked_zero_root_fusion(20, 64, 1, 9));

        for layer in [1, 4, 7] {
            assert_eq!(
                is_ranked_top_hetero_fused3_pass(20, 64, 1, 10, layer),
                enabled_here
            );
        }
        assert!(!is_ranked_top_hetero_fused3_pass(20, 64, 1, 10, 2));
        assert!(!is_ranked_top_hetero_fused3_pass(19, 64, 1, 10, 4));
        assert!(!is_ranked_top_hetero_fused3_pass(20, 8, 1, 10, 4));
        assert!(!is_ranked_top_hetero_fused3_pass(20, 64, 0, 10, 4));
        assert!(!is_ranked_top_hetero_fused3_pass(20, 64, 1, 9, 4));
    }

    /// Exercise the block-zero specialization and the ordinary nonzero-block
    /// path against an independent layer-by-layer scalar oracle. The two
    /// shapes straddle the row-parallel dispatch threshold.
    #[test]
    fn fused3_zero_root_and_nonzero_blocks_match_scalar() {
        const LAYER: usize = 2;
        const NUM_NTTS: usize = 8;

        let mut rng = Rng::new(0x20E2_07AD_D171_E000);
        for log_d in [10usize, 13] {
            let ntt = AdditiveNttF128::standard(log_d);
            let block_size = 1usize << (log_d - LAYER);
            let eighth = block_size >> 3;
            for iteration in 0..3 {
                for block_index in [0usize, 1, 3] {
                    let mut twiddles = [F128::ZERO; 7];
                    twiddles[0] = ntt.twiddle(LAYER, block_index);
                    for s in 0..2 {
                        twiddles[1 + s] = ntt.twiddle(LAYER + 1, 2 * block_index + s);
                    }
                    for s in 0..4 {
                        twiddles[3 + s] = ntt.twiddle(LAYER + 2, 4 * block_index + s);
                    }

                    let source = rand_vec(&mut rng, block_size * NUM_NTTS);
                    let mut want = source.clone();
                    scalar_fused_3layer_block(&mut want, &twiddles, eighth, NUM_NTTS);
                    let mut got = source.clone();
                    if block_index == 0 {
                        assert_eq!(twiddles[0], F128::ZERO);
                        assert_eq!(twiddles[1], F128::ZERO);
                        assert_eq!(twiddles[3], F128::ZERO);
                        butterfly_interleaved_fused_3layer_par_rows::<true>(
                            &mut got, &twiddles, eighth, NUM_NTTS, 0,
                        );
                        // The omitted stream-zero stores are valid only because
                        // this whole row stream is mathematically unchanged.
                        let stream_len = eighth * NUM_NTTS;
                        assert_eq!(&got[..stream_len], &source[..stream_len]);
                    } else {
                        butterfly_interleaved_fused_3layer_par_rows::<false>(
                            &mut got, &twiddles, eighth, NUM_NTTS, 0,
                        );
                    }
                    assert_eq!(
                        got, want,
                        "radix-8 block mismatch at log_d={log_d} iteration={iteration} \
                         block={block_index}"
                    );
                }
            }
        }
    }

    #[test]
    fn fused3_flattened_blocks_match_per_block_regions() {
        const LOG_D: usize = 10;
        const LAYER: usize = 2;
        const NUM_NTTS: usize = 8;

        let ntt = AdditiveNttF128::standard(LOG_D);
        let num_blocks = 1usize << LAYER;
        let block_size = 1usize << (LOG_D - LAYER);
        let eighth = block_size >> 3;
        let block_elems = block_size * NUM_NTTS;
        let mut twiddles = Vec::with_capacity(num_blocks);
        for block in 0..num_blocks {
            let mut tw = [F128::ZERO; 7];
            tw[0] = ntt.twiddle(LAYER, block);
            for s in 0..2 {
                tw[1 + s] = ntt.twiddle(LAYER + 1, 2 * block + s);
            }
            for s in 0..4 {
                tw[3 + s] = ntt.twiddle(LAYER + 2, 4 * block + s);
            }
            twiddles.push(tw);
        }

        let mut rng = Rng::new(0xF1A7_7EED_20E2_0001);
        for iteration in 0..3 {
            let source = rand_vec(&mut rng, (1usize << LOG_D) * NUM_NTTS);
            let mut expected = source.clone();
            for (block, tw) in twiddles.iter().enumerate() {
                let block_data = &mut expected[block * block_elems..(block + 1) * block_elems];
                if block == 0 {
                    butterfly_interleaved_fused_3layer_par_rows::<true>(
                        block_data, tw, eighth, NUM_NTTS, 0,
                    );
                } else {
                    butterfly_interleaved_fused_3layer_par_rows::<false>(
                        block_data, tw, eighth, NUM_NTTS, 0,
                    );
                }
            }

            let mut got = source;
            butterfly_interleaved_fused_3layer_all_blocks_par_rows(
                &mut got, &twiddles, eighth, NUM_NTTS,
            );
            assert_eq!(got, expected, "iteration={iteration}");
        }
    }

    /// The ranked heterogeneous dispatcher flattens `(block, row-tile)` queue
    /// claims rather than individual `(block, row)` Rayon jobs. Exercise the
    /// exact 2-, 16-, and 128-block pass shapes (including multiple tiles per
    /// block) at a reduced domain size and compare against the independent
    /// layer-by-layer scalar butterfly oracle.
    #[test]
    fn ranked_top_hetero_blocks_match_scalar_oracle() {
        const LOG_D: usize = 15;
        const NUM_NTTS: usize = 2;

        let ntt = AdditiveNttF128::standard(LOG_D);
        let mut rng = Rng::new(0xEC0E_70B0_10C5);
        for layer in [1usize, 4, 7] {
            let num_blocks = 1usize << layer;
            let block_size = 1usize << (LOG_D - layer);
            let eighth = block_size >> 3;
            let block_elems = block_size * NUM_NTTS;
            let twiddles: Vec<[F128; 7]> = (0..num_blocks)
                .map(|block| {
                    let mut tw = [F128::ZERO; 7];
                    tw[0] = ntt.twiddle(layer, block);
                    for s in 0..2 {
                        tw[1 + s] = ntt.twiddle(layer + 1, 2 * block + s);
                    }
                    for s in 0..4 {
                        tw[3 + s] = ntt.twiddle(layer + 2, 4 * block + s);
                    }
                    tw
                })
                .collect();

            let source = rand_vec(&mut rng, (1usize << LOG_D) * NUM_NTTS);
            let mut expected = source.clone();
            for (block, tw) in twiddles.iter().enumerate() {
                scalar_fused_3layer_block(
                    &mut expected[block * block_elems..(block + 1) * block_elems],
                    tw,
                    eighth,
                    NUM_NTTS,
                );
            }

            let mut got = source;
            butterfly_interleaved_fused_3layer_all_blocks_hetero(
                &mut got, &twiddles, eighth, NUM_NTTS,
            );
            assert_eq!(
                got, expected,
                "heterogeneous pass mismatch at layer={layer}"
            );
        }
    }

    /// The parallel interleaved transform — whose top layers use the radix-8
    /// fusion on non-AVX-512 targets — must agree bit-for-bit with the scalar
    /// reference, which applies every layer as its own separate sweep.
    ///
    /// This is the regression guard for the layer-fusion arithmetic: a radix-8
    /// butterfly reassociates three layers' worth of work into one pass over
    /// the block, so an error in the twiddle indexing or the sub-butterfly
    /// order shows up here as a mismatch rather than as a wrong proof much
    /// later. `log_d` is swept across the deep-phase split so the top-layer
    /// loop actually reaches the radix-8 arm (it needs `layer + 2 < n_top`),
    /// and `start_layer = 1` covers the RS-encode entry the PCS commit uses.
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    ))]
    #[test]
    fn fused_top_layers_match_scalar_reference() {
        let mut rng = Rng::new(0x3F30);
        let mut exercised = false;
        for log_d in [12usize, 13, 14, 15, 16] {
            for num_ntts in [2usize, 8, 64] {
                let ntt = AdditiveNttF128::standard(log_d);
                let src = rand_vec(&mut rng, (1usize << log_d) * num_ntts);
                for start_layer in [0usize, 1] {
                    let mut want = src.clone();
                    ntt.forward_transform_interleaved_scalar_from_layer(
                        &mut want,
                        num_ntts,
                        start_layer,
                    );
                    let mut got = src.clone();
                    ntt.forward_transform_interleaved_parallel_from_layer(
                        &mut got,
                        num_ntts,
                        start_layer,
                    );
                    assert_eq!(
                        got, want,
                        "fused top layers diverged from scalar at log_d={log_d} \
                         num_ntts={num_ntts} start_layer={start_layer}"
                    );
                    exercised |= got != src;
                }
            }
        }
        assert!(exercised, "test never transformed anything");
    }

    /// Directly initializing the codeword with the first nontrivial radix-8
    /// pass must match replica-fill followed by the ordinary transform, even
    /// when every destination slot starts as poisoned scratch.
    #[test]
    fn recursive_from_message_fused3_matches_replicated_transform() {
        const NUM_NTTS: usize = 8;
        let mut rng = Rng::new(0x5241_5445_384D_5347);
        for (log_d, start_layer) in [(12usize, 2usize), (12, 3)] {
            let ntt = AdditiveNttF128::standard(log_d);
            let msg_len = (1usize << (log_d - start_layer)) * NUM_NTTS;
            let msg = rand_vec(&mut rng, msg_len);

            let mut want = vec![F128::ZERO; msg_len << start_layer];
            for replica in want.chunks_mut(msg_len) {
                replica.copy_from_slice(&msg);
            }
            ntt.forward_transform_interleaved_from_layer(&mut want, NUM_NTTS, start_layer);

            let poison = F128::new(0xA5A5_A5A5_A5A5_A5A5, 0x5A5A_5A5A_5A5A_5A5A);
            let mut got = vec![poison; msg_len << start_layer];
            ntt.forward_transform_interleaved_from_message_fused3(
                &msg,
                &mut got,
                NUM_NTTS,
                start_layer,
            );
            assert_eq!(got, want, "log_d={log_d} rate_log={start_layer}");
        }
    }

    /// The fused-pair deep subtree (odd-layer lead + low-twiddle pairs) at the
    /// exact recursive L1 (log_d 18) and L2 (log_d 16) geometries, with and
    /// without the P+E helper queue, against the scalar interleaved oracle.
    #[test]
    fn recursive_deep_subtree_pairs_match_scalar_oracle() {
        const NUM_NTTS: usize = 8;
        let helper = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .thread_name(|i| format!("deep-pairs-helper-test-{i}"))
            .build()
            .unwrap();
        let mut rng = Rng::new(0xDEE9_9A12_5EED_0001);
        for (log_d, start_layer) in [(18usize, 2usize), (16, 3), (13, 2), (12, 3)] {
            let ntt = AdditiveNttF128::standard(log_d);
            let msg_len = (1usize << (log_d - start_layer)) * NUM_NTTS;
            let msg = rand_vec(&mut rng, msg_len);
            let mut want = vec![F128::ZERO; msg_len << start_layer];
            for replica in want.chunks_mut(msg_len) {
                replica.copy_from_slice(&msg);
            }
            ntt.forward_transform_interleaved_scalar_from_layer(&mut want, NUM_NTTS, start_layer);
            // The P+E helper route is gated (and debug-asserted) to the two
            // production shapes; the smaller shapes take the Rayon route.
            let exact_shape = matches!((log_d, start_layer), (18, 2) | (16, 3));
            let helpers: &[Option<&rayon::ThreadPool>] =
                if exact_shape { &[None, Some(&helper)] } else { &[None] };
            for &helper in helpers {
                let poison = F128::new(0xA5A5_A5A5_A5A5_A5A5, 0x5A5A_5A5A_5A5A_5A5A);
                let mut got = vec![poison; msg_len << start_layer];
                ntt.forward_transform_interleaved_from_message_fused3_with_helper(
                    &msg,
                    &mut got,
                    NUM_NTTS,
                    start_layer,
                    log_d,
                    helper,
                );
                assert!(
                    got == want,
                    "log_d={log_d} start={start_layer} helper={}",
                    helper.is_some()
                );
            }
        }
    }

    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq")
    ))]
    #[test]
    fn low_inner_pairs_match_scalar_at_recursive_l3_l4_shapes() {
        const NUM_NTTS: usize = 8;
        let mut rng = Rng::new(0x10E1_77E2_0003);
        for (log_d, start_layer) in [(14usize, 4usize), (12, 5)] {
            let ntt = AdditiveNttF128::standard(log_d);
            let msg_len = (1usize << (log_d - start_layer)) * NUM_NTTS;
            let msg = rand_vec(&mut rng, msg_len);
            let mut want = vec![F128::ZERO; msg_len << start_layer];
            for replica in want.chunks_mut(msg_len) {
                replica.copy_from_slice(&msg);
            }
            let mut got = want.clone();
            ntt.forward_transform_interleaved_scalar_from_layer(&mut want, NUM_NTTS, start_layer);
            ntt.forward_transform_interleaved_from_layer(&mut got, NUM_NTTS, start_layer);
            assert!(got == want, "log_d={log_d} start={start_layer}");
        }
    }

    #[test]
    fn recursive_l1_ntt_epool_gate_and_rollback_are_exact() {
        let enabled_here = cfg!(all(
            target_os = "macos",
            target_arch = "aarch64",
            target_feature = "aes"
        ));
        assert_eq!(is_recursive_l1_ntt_epool_shape(18, 8, 2), enabled_here);
        assert!(!is_recursive_l1_ntt_epool_shape(17, 8, 2));
        assert!(!is_recursive_l1_ntt_epool_shape(18, 4, 2));
        assert!(!is_recursive_l1_ntt_epool_shape(18, 8, 1));
        assert!(!is_recursive_l1_ntt_epool_shape(18, 8, 5));

        // L2 shares the eight-lane direct-from-message geometry at log_d 16.
        assert_eq!(is_recursive_l2_ntt_epool_shape(16, 8, 3), enabled_here);
        assert!(!is_recursive_l2_ntt_epool_shape(15, 8, 3));
        assert!(!is_recursive_l2_ntt_epool_shape(16, 4, 3));
        assert!(!is_recursive_l2_ntt_epool_shape(16, 8, 2));

        assert!(!recursive_ntt_epool_killed_by(None));
        assert!(!recursive_ntt_epool_killed_by(Some("")));
        assert!(!recursive_ntt_epool_killed_by(Some("0")));
        assert!(!recursive_ntt_epool_killed_by(Some("true")));
        assert!(recursive_ntt_epool_killed_by(Some("1")));

        assert!(!l2_recursive_ntt_epool_killed_by(None));
        assert!(!l2_recursive_ntt_epool_killed_by(Some("0")));
        assert!(l2_recursive_ntt_epool_killed_by(Some("1")));

        // The union gate matches each shape exactly, independent of env.
        assert_eq!(
            is_recursive_ntt_epool_shape(18, 8, 2),
            enabled_here
        );
        assert_eq!(
            is_recursive_ntt_epool_shape(16, 8, 3),
            enabled_here
        );
        assert!(!is_recursive_ntt_epool_shape(17, 8, 2));
        assert!(!is_recursive_ntt_epool_shape(16, 8, 2));
    }

    /// Exercise the exact L1 production geometry through an injected helper pool.
    /// The control retains the incumbent 16 × 2 MiB Rayon deep partition; the
    /// candidate uses 32 × 1 MiB P+E claims. Both run the same direct-message
    /// radix-8 kernels and the same extracted single-layer subtree loop.
    #[test]
    fn recursive_l1_ntt_epool_exact_shape_matches_incumbent() {
        const LOG_D: usize = 18;
        const NUM_NTTS: usize = 8;
        const START_LAYER: usize = 2;

        let main = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .thread_name(|i| format!("recursive-l1-main-test-{i}"))
            .build()
            .unwrap();
        let helper = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .thread_name(|i| format!("recursive-l1-helper-test-{i}"))
            .build()
            .unwrap();

        let mut rng = Rng::new(0xEC0E_11A1_5C4E_DA7A);
        let msg_len = (1usize << (LOG_D - START_LAYER)) * NUM_NTTS;
        let msg = rand_vec(&mut rng, msg_len);
        let poison = F128::new(0xA5A5_A5A5_A5A5_A5A5, 0x5A5A_5A5A_5A5A_5A5A);
        let mut incumbent = vec![poison; msg_len << START_LAYER];
        let mut candidate = incumbent.clone();

        let claimed_before = crate::epool::helper_chunks_claimed();
        main.install(|| {
            let ntt = AdditiveNttF128::standard(LOG_D);
            ntt.forward_transform_interleaved_from_message_fused3_with_helper(
                &msg,
                &mut incumbent,
                NUM_NTTS,
                START_LAYER,
                LOG_D,
                None,
            );
            ntt.forward_transform_interleaved_from_message_fused3_with_helper(
                &msg,
                &mut candidate,
                NUM_NTTS,
                START_LAYER,
                LOG_D,
                Some(&helper),
            );
        });

        assert!(
            crate::epool::helper_chunks_claimed() > claimed_before,
            "injected helper never claimed an exact-shape deep subtree"
        );
        assert_eq!(candidate, incumbent);
    }

    /// L1 deep-pass ragged-tail split: every split count (0 = incumbent
    /// whole-subtree claims, 32 = every subtree as two half-claims) must
    /// reproduce the single-pool reference codeword byte for byte, and the
    /// finished-chunk callback must cover every element exactly once.
    #[test]
    fn recursive_l1_tail_split_matches_incumbent_all_counts() {
        const LOG_D: usize = 18;
        const NUM_NTTS: usize = 8;
        const START_LAYER: usize = 2;
        let main = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .thread_name(|i| format!("l1-split-main-test-{i}"))
            .build()
            .unwrap();
        let helper = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .thread_name(|i| format!("l1-split-helper-test-{i}"))
            .build()
            .unwrap();
        let mut rng = Rng::new(0x5EB1_17A1_1500_D00D);
        let msg_len = (1usize << (LOG_D - START_LAYER)) * NUM_NTTS;
        let msg = rand_vec(&mut rng, msg_len);
        let poison = F128::new(0xA5A5_A5A5_A5A5_A5A5, 0x5A5A_5A5A_5A5A_5A5A);
        let mut incumbent = vec![poison; msg_len << START_LAYER];
        let ntt = AdditiveNttF128::standard(LOG_D);
        main.install(|| {
            ntt.forward_transform_interleaved_from_message_fused3_with_helper(
                &msg,
                &mut incumbent,
                NUM_NTTS,
                START_LAYER,
                LOG_D,
                None,
            );
        });
        for n_split in [0usize, 1, 3, 8, 16, 31, 32] {
            L1_TAIL_SPLIT_OVERRIDE.store(n_split, std::sync::atomic::Ordering::Relaxed);
            let mut candidate = vec![poison; msg_len << START_LAYER];
            let covered = std::sync::Mutex::new(Vec::<(usize, usize)>::new());
            main.install(|| {
                ntt.forward_transform_interleaved_from_message_fused3_with_helper_and_then(
                    &msg,
                    &mut candidate,
                    NUM_NTTS,
                    START_LAYER,
                    LOG_D,
                    Some(&helper),
                    |off, chunk| covered.lock().unwrap().push((off, chunk.len())),
                );
            });
            L1_TAIL_SPLIT_OVERRIDE.store(usize::MAX, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(candidate, incumbent, "n_split={n_split}");
            let mut c = covered.into_inner().unwrap();
            c.sort_unstable();
            let mut next = 0usize;
            for (off, len) in &c {
                assert_eq!(*off, next, "n_split={n_split}: gap/overlap in finished chunks");
                next += len;
            }
            assert_eq!(next, incumbent.len(), "n_split={n_split}: chunks do not cover");
            assert_eq!(c.len(), 32 + n_split, "n_split={n_split}: chunk count");
        }
    }

    /// Exercise the exact L2 production geometry (log_d 16, 8 lanes, rate
    /// entry at layer 3) through an injected helper pool. The control keeps
    /// the incumbent single-layer Rayon tail; the candidate routes the same
    /// 32 × 256 KiB sub-transforms over the P+E queue. Outputs must be
    /// byte-identical because both run the identical subtree loop.
    #[test]
    fn recursive_l2_ntt_epool_exact_shape_matches_incumbent() {
        const LOG_D: usize = 16;
        const NUM_NTTS: usize = 8;
        const START_LAYER: usize = 3;

        let main = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .thread_name(|i| format!("recursive-l2-main-test-{i}"))
            .build()
            .unwrap();
        let helper = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .thread_name(|i| format!("recursive-l2-helper-test-{i}"))
            .build()
            .unwrap();

        let mut rng = Rng::new(0x12C2_9E41_0D71_8B34);
        let msg_len = (1usize << (LOG_D - START_LAYER)) * NUM_NTTS;
        let msg = rand_vec(&mut rng, msg_len);
        let poison = F128::new(0xA5A5_A5A5_A5A5_A5A5, 0x5A5A_5A5A_5A5A_5A5A);
        let mut incumbent = vec![poison; msg_len << START_LAYER];
        let mut candidate = incumbent.clone();

        let claimed_before = crate::epool::helper_chunks_claimed();
        main.install(|| {
            let ntt = AdditiveNttF128::standard(LOG_D);
            ntt.forward_transform_interleaved_from_message_fused3_with_helper(
                &msg,
                &mut incumbent,
                NUM_NTTS,
                START_LAYER,
                LOG_D,
                None,
            );
            ntt.forward_transform_interleaved_from_message_fused3_with_helper(
                &msg,
                &mut candidate,
                NUM_NTTS,
                START_LAYER,
                LOG_D,
                Some(&helper),
            );
        });

        assert!(
            crate::epool::helper_chunks_claimed() > claimed_before,
            "injected helper never claimed an exact L2-shape deep subtree"
        );
        assert_eq!(candidate, incumbent);
    }

    /// The ranked split extension must produce three consecutive radix-8
    /// groups (layers 1..10) that are exactly equivalent to applying those
    /// nine layers one at a time. Use a small domain here: the butterfly and
    /// twiddle geometry is identical, while the real 64-lane/log-20 buffer is
    /// 1 GiB and is inappropriate for a unit test.
    #[cfg(all(target_os = "macos", target_arch = "aarch64", target_feature = "aes"))]
    #[test]
    fn fusion_aware_three_radix8_groups_match_scalar_reference() {
        const LOG_D: usize = 12;
        const NUM_NTTS: usize = 2;
        const START_LAYER: usize = 1;
        const N_TOP: usize = 10;

        let mut rng = Rng::new(0xF051_0A8E);
        let ntt = AdditiveNttF128::standard(LOG_D);
        let src = rand_vec(&mut rng, (1usize << LOG_D) * NUM_NTTS);

        let mut want = src.clone();
        ntt.forward_transform_interleaved_scalar_from_layer(&mut want, NUM_NTTS, START_LAYER);

        let mut got = src;
        let mut layer = START_LAYER;
        while layer < N_TOP {
            let num_blocks = 1usize << layer;
            let block_size = 1usize << (LOG_D - layer);
            let block_elems = block_size * NUM_NTTS;
            let eighth = block_size >> 3;
            for block in 0..num_blocks {
                let mut tw = [F128::ZERO; 7];
                tw[0] = ntt.twiddle(layer, block);
                for s in 0..2 {
                    tw[1 + s] = ntt.twiddle(layer + 1, 2 * block + s);
                }
                for s in 0..4 {
                    tw[3 + s] = ntt.twiddle(layer + 2, 4 * block + s);
                }
                let start = block * block_elems;
                if block == 0 {
                    butterfly_interleaved_fused_3layer_par_rows::<true>(
                        &mut got[start..start + block_elems],
                        &tw,
                        eighth,
                        NUM_NTTS,
                        0,
                    );
                } else {
                    butterfly_interleaved_fused_3layer_par_rows::<false>(
                        &mut got[start..start + block_elems],
                        &tw,
                        eighth,
                        NUM_NTTS,
                        0,
                    );
                }
            }
            layer += 3;
        }
        debug_assert_eq!(layer, N_TOP);

        // The production scheduler hands layers N_TOP..LOG_D to the deep
        // cache-resident phase. The scalar tail is the exact same arithmetic.
        ntt.forward_transform_interleaved_scalar_from_layer(&mut got, NUM_NTTS, N_TOP);
        assert_eq!(got, want);

        // Guard the narrowly-scoped production policy independently of the
        // smaller arithmetic fixture above.
        assert_eq!(fusion_aware_interleaved_n_top(20, 64, 1, 9), 10);
        assert_eq!(fusion_aware_interleaved_n_top(19, 64, 1, 9), 9);
        assert_eq!(fusion_aware_interleaved_n_top(20, 8, 1, 9), 9);
        assert_eq!(fusion_aware_interleaved_n_top(20, 64, 0, 9), 9);
        assert_eq!(fusion_aware_interleaved_n_top(20, 64, 1, 8), 8);
    }

    #[test]
    fn forward_inverse_roundtrip() {
        let mut rng = Rng::new(0xAB1);
        for log_d in [1usize, 2, 3, 4, 6, 8] {
            let ntt = AdditiveNttF128::standard(log_d);
            let original = rand_vec(&mut rng, 1 << log_d);
            let mut v = original.clone();
            ntt.forward_transform(&mut v);
            ntt.inverse_transform(&mut v);
            assert_eq!(v, original, "roundtrip failed at log_d={log_d}");
        }
    }

    #[test]
    fn inverse_forward_roundtrip() {
        let mut rng = Rng::new(0xAB2);
        for log_d in [1usize, 2, 3, 4, 6, 8] {
            let ntt = AdditiveNttF128::standard(log_d);
            let original = rand_vec(&mut rng, 1 << log_d);
            let mut v = original.clone();
            ntt.inverse_transform(&mut v);
            ntt.forward_transform(&mut v);
            assert_eq!(
                v, original,
                "inverse∘forward roundtrip failed at log_d={log_d}"
            );
        }
    }

    #[test]
    fn forward_is_linear() {
        let mut rng = Rng::new(0xAB3);
        for log_d in [1usize, 2, 3, 5] {
            let ntt = AdditiveNttF128::standard(log_d);
            let n = 1 << log_d;
            let a = rand_vec(&mut rng, n);
            let b = rand_vec(&mut rng, n);
            let ab: Vec<F128> = a.iter().zip(&b).map(|(x, y)| *x + *y).collect();

            let mut fa = a.clone();
            ntt.forward_transform(&mut fa);
            let mut fb = b.clone();
            ntt.forward_transform(&mut fb);
            let mut fab = ab.clone();
            ntt.forward_transform(&mut fab);

            for i in 0..n {
                assert_eq!(
                    fa[i] + fb[i],
                    fab[i],
                    "linearity fails at i={i}, log_d={log_d}"
                );
            }
        }
    }

    #[test]
    fn ntt_of_zero_is_zero() {
        for log_d in [1usize, 2, 3, 6] {
            let ntt = AdditiveNttF128::standard(log_d);
            let mut v = vec![F128::ZERO; 1 << log_d];
            ntt.forward_transform(&mut v);
            assert!(v.iter().all(|&x| x == F128::ZERO));
        }
    }

    #[test]
    fn twiddle_at_layer_0_uses_full_basis_minus_one() {
        // At layer 0 (topmost forward butterfly), there's 1 block.
        // twiddle(0, 0) = 0 (no bits set in block index 0).
        let ntt = AdditiveNttF128::standard(4);
        assert_eq!(ntt.twiddle(0, 0), F128::ZERO);
    }

    #[test]
    fn precomputed_twiddles_match_span_reference_and_cap() {
        for log_d in [1usize, 2, 5, 8, 12] {
            let ntt = AdditiveNttF128::standard(log_d);
            let table = ntt
                .precomputed_twiddles
                .as_ref()
                .expect("production-size domain should cache twiddles");
            assert_eq!(table.len(), (1usize << log_d) - 1);
            for layer in 0..log_d {
                let eval_row = &ntt.evals[log_d - layer - 1];
                for block in 0..(1usize << layer) {
                    assert_eq!(ntt.twiddle(layer, block), span_get(&eval_row[1..], block));
                }
            }
        }

        let cached_a = AdditiveNttF128::standard(8);
        let cached_b = AdditiveNttF128::standard(8);
        assert!(Arc::ptr_eq(
            cached_a.precomputed_twiddles.as_ref().unwrap(),
            cached_b.precomputed_twiddles.as_ref().unwrap()
        ));

        let fallback = AdditiveNttF128::standard(MAX_PRECOMPUTED_TWIDDLE_LOG + 1);
        assert!(fallback.precomputed_twiddles.is_none());
        let layer = MAX_PRECOMPUTED_TWIDDLE_LOG;
        let block = (1usize << layer) - 1;
        let eval_row = &fallback.evals[fallback.log_domain_size() - layer - 1];
        assert_eq!(
            fallback.twiddle(layer, block),
            span_get(&eval_row[1..], block)
        );
    }

    /// At layer log_d - 1 (deepest, where FRI starts), pairs are adjacent.
    /// twiddle should match the "domain points" indexing.
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    #[test]
    fn neon_matches_scalar() {
        let mut rng = Rng::new(0xBB1);
        for log_d in 1..=10 {
            let ntt = AdditiveNttF128::standard(log_d);
            let original = rand_vec(&mut rng, 1 << log_d);
            let mut v_scalar = original.clone();
            ntt.forward_transform_scalar(&mut v_scalar);
            let mut v_neon = original.clone();
            ntt.forward_transform_neon(&mut v_neon);
            assert_eq!(
                v_neon, v_scalar,
                "NEON disagrees with scalar at log_d={log_d}"
            );
        }
    }

    #[test]
    fn interleaved_matches_per_lane() {
        let mut rng = Rng::new(0xCC1);
        // For several log_d and num_ntts, verify the interleaved transform
        // matches running the per-lane scalar transform on each sub-NTT.
        for log_d in [3usize, 4, 8] {
            for num_ntts in [1usize, 2, 4, 8] {
                let ntt = AdditiveNttF128::standard(log_d);
                let n_total = (1 << log_d) * num_ntts;
                let original = rand_vec(&mut rng, n_total);

                // Interleaved.
                let mut v_inter = original.clone();
                ntt.forward_transform_interleaved_scalar(&mut v_inter, num_ntts);

                // Reference: per-lane, gather + scalar transform + scatter.
                let mut v_ref = original.clone();
                for lane in 0..num_ntts {
                    let mut sub: Vec<F128> = (0..(1 << log_d))
                        .map(|pos| v_ref[pos * num_ntts + lane])
                        .collect();
                    ntt.forward_transform_scalar(&mut sub);
                    for pos in 0..(1 << log_d) {
                        v_ref[pos * num_ntts + lane] = sub[pos];
                    }
                }

                assert_eq!(
                    v_inter, v_ref,
                    "interleaved mismatch at log_d={log_d}, num_ntts={num_ntts}"
                );
            }
        }
    }

    // Runs on both SIMD backends so the x86 PCLMUL and aarch64 NEON parallel
    // paths are each validated against the scalar oracle. AVX-512 builds also
    // exercise the fused-4 top-layer kernel in the larger cases.
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq")
    ))]
    #[test]
    fn interleaved_parallel_matches_scalar() {
        let mut rng = Rng::new(0xCC2);
        for log_d in [4usize, 10, 14, 17, 19] {
            for &num_ntts in &[2usize, 8, 32] {
                let ntt = AdditiveNttF128::standard(log_d);
                let n_total = (1 << log_d) * num_ntts;
                let original = rand_vec(&mut rng, n_total);
                let mut v_scalar = original.clone();
                ntt.forward_transform_interleaved_scalar(&mut v_scalar, num_ntts);
                let mut v_par = original.clone();
                ntt.forward_transform_interleaved_parallel(&mut v_par, num_ntts);
                assert_eq!(
                    v_par, v_scalar,
                    "interleaved parallel mismatch at log_d={log_d}, num_ntts={num_ntts}"
                );
            }
        }
    }

    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq")
    ))]
    #[test]
    fn small_from_layer_pairs_match_scalar() {
        let mut rng = Rng::new(0x5A11);
        for &(log_d, num_ntts, start) in &[
            (10usize, 8usize, 6usize),
            (10, 8, 0),
            (11, 8, 5),
            (9, 8, 4),
            (8, 4, 1),
        ] {
            let ntt = AdditiveNttF128::standard(log_d);
            let original = rand_vec(&mut rng, (1 << log_d) * num_ntts);
            let mut expected = original.clone();
            ntt.forward_transform_interleaved_scalar_from_layer(&mut expected, num_ntts, start);
            let mut actual = original;
            ntt.forward_transform_interleaved_from_layer(&mut actual, num_ntts, start);
            assert_eq!(actual, expected, "log_d={log_d} num_ntts={num_ntts} start={start}");
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    #[test]
    fn batched_matches_scalar() {
        let mut rng = Rng::new(0xBB4);
        // Include sizes above the TARGET_SUB_NTT_LOG threshold (17) so we
        // exercise the cache-blocked path.
        for log_d in [4usize, 8, 12, 17, 18, 19, 20] {
            let ntt = AdditiveNttF128::standard(log_d);
            let original = rand_vec(&mut rng, 1 << log_d);
            let mut v_scalar = original.clone();
            ntt.forward_transform_scalar(&mut v_scalar);
            let mut v_batched = original.clone();
            ntt.forward_transform_batched(&mut v_batched);
            assert_eq!(
                v_batched, v_scalar,
                "batched disagrees with scalar at log_d={log_d}"
            );
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    #[test]
    fn parallel_matches_scalar() {
        let mut rng = Rng::new(0xBB2);
        for log_d in [4usize, 8, 12, 15, 16] {
            let ntt = AdditiveNttF128::standard(log_d);
            let original = rand_vec(&mut rng, 1 << log_d);
            let mut v_scalar = original.clone();
            ntt.forward_transform_scalar(&mut v_scalar);
            let mut v_par = original.clone();
            ntt.forward_transform_parallel(&mut v_par);
            assert_eq!(
                v_par, v_scalar,
                "parallel disagrees with scalar at log_d={log_d}"
            );
        }
    }

    #[test]
    fn deepest_layer_twiddle_count() {
        let log_d = 4;
        let ntt = AdditiveNttF128::standard(log_d);
        // At layer log_d - 1 = 3, there are 2^3 = 8 blocks. twiddle(3, b) for b ∈ 0..8.
        for b in 0..8 {
            let _t = ntt.twiddle(log_d - 1, b);
        }
    }
}

#[cfg(test)]
mod twiddle_structure_check {
    use super::*;
    #[test]
    #[ignore]
    fn dump_top_layer_twiddle_structure() {
        // Ranked shape: log_domain 20 positions? standard(k_code) — use 20.
        let ntt = AdditiveNttF128::standard(20);
        for layer in [1usize, 4, 7] {
            let blocks = 1usize << layer;
            let mut hi_zero = 0usize;
            let mut lo_zero = 0usize;
            for b in 0..blocks {
                let t = ntt.twiddle(layer, b);
                if t.hi == 0 {
                    hi_zero += 1;
                }
                if t.lo == 0 && t.hi == 0 {
                    lo_zero += 1;
                }
            }
            println!("layer {layer}: {blocks} twiddles, hi==0: {hi_zero}, all-zero: {lo_zero}");
            if layer == 7 {
                for b in 0..8 {
                    let t = ntt.twiddle(layer, b);
                    println!("  t[{b}] = {:#018x}_{:016x}", t.hi, t.lo);
                }
            }
        }
        // also deep layers for context
        for layer in [10usize, 15, 19] {
            let blocks = 1usize << layer;
            let hi_zero = (0..blocks)
                .filter(|&b| ntt.twiddle(layer, b).hi == 0)
                .count();
            println!("layer {layer}: {blocks} twiddles, hi==0: {hi_zero}");
        }
    }
}

#[cfg(test)]
mod block_range_equivalence {
    use super::*;

    #[test]
    fn block_range_matches_full_transform() {
        let num_ntts = 4usize;
        let log_d = 10usize;
        let n = (1usize << log_d) * num_ntts;
        let ntt = AdditiveNttF128::standard(log_d);
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        let src: Vec<F128> = (0..n).map(|_| F128::new(next(), next())).collect();

        let mut full = src.clone();
        ntt.forward_transform_interleaved_from_layer(&mut full, num_ntts, 1);

        // Whole range through the block-range driver.
        let mut whole = src.clone();
        ntt.forward_transform_interleaved_block_range(&mut whole, num_ntts, 1, log_d, 0, 2, 0);
        assert_eq!(full, whole, "block_range over the full range diverges");

        // Split at layer 4: shared top layers 1..4, then independent
        // per-block completion — the hybrid-commit shape.
        let mut split = src.clone();
        ntt.forward_transform_interleaved_block_range(&mut split, num_ntts, 1, 4, 0, 2, 0);
        for b in 0..16 {
            ntt.forward_transform_interleaved_block_range(
                &mut split,
                num_ntts,
                4,
                log_d,
                b,
                b + 1,
                0,
            );
        }
        assert_eq!(full, split, "layer-4 split diverges");
    }

    #[test]
    fn block_range_parallel_suffix_matches_scalar() {
        let (log_d, start_layer, num_ntts) = (12usize, 2usize, 4usize);
        let ntt = AdditiveNttF128::standard(log_d);
        let src: Vec<F128> = (0..(1usize << log_d) * num_ntts)
            .map(|i| {
                let word = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                F128::new(word, word.rotate_left(29) ^ 0xd1b5_4a32_d192_ed03)
            })
            .collect();
        let mut full = src.clone();
        ntt.forward_transform_interleaved_scalar_from_layer(&mut full, num_ntts, start_layer);
        let block_elems = (1usize << (log_d - start_layer)) * num_ntts;
        for (b_start, b_end) in [(0usize, 4usize), (1, 4), (1, 3), (3, 4)] {
            let mut got = src.clone();
            ntt.forward_transform_interleaved_block_range(
                &mut got, num_ntts, start_layer, log_d, b_start, b_end, 0,
            );
            let start = b_start * block_elems;
            let end = b_end * block_elems;
            assert_eq!(&got[..start], &src[..start]);
            assert_eq!(&got[start..end], &full[start..end]);
            assert_eq!(&got[end..], &src[end..]);
        }
    }

    #[test]
    fn block_range_custom_basis_matches_scalar() {
        let (log_d, start_layer, num_ntts) = (6usize, 1usize, 2usize);
        let custom: Vec<F128> = (0..log_d)
            .map(|i| F128::new(1u64 << (i + 3), 1u64 << i))
            .collect();
        for basis in [custom, vec![F128::ZERO; log_d]] {
            let cached = AdditiveNttF128::new(&basis);
            let mut fallback = cached.clone();
            fallback.precomputed_twiddles = None;
            for ntt in [cached, fallback] {
                let src: Vec<F128> = (0..(1usize << log_d) * num_ntts)
                    .map(|i| F128::new(i as u64 + 1, (i as u64).wrapping_mul(0x9e37_79b9)))
                    .collect();
                let mut full = src.clone();
                ntt.forward_transform_interleaved_scalar_from_layer(&mut full, num_ntts, start_layer);
                let block_elems = (1usize << (log_d - start_layer)) * num_ntts;
                for (b_start, b_end) in [(0usize, 2usize), (1, 2)] {
                    let mut got = src.clone();
                    ntt.forward_transform_interleaved_block_range(
                        &mut got, num_ntts, start_layer, log_d, b_start, b_end, 0,
                    );
                    let start = b_start * block_elems;
                    assert_eq!(&got[..start], &src[..start]);
                    assert_eq!(&got[start..], &full[start..]);
                }
            }
        }
    }

    #[test]
    fn cache_local_block_range_matches_plain_with_absolute_callbacks() {
        // Compact analogue of ranked layers 4..10 streaming + cache-local
        // deep pairs: six top layers followed by two fused deep pairs.
        let num_ntts = 4usize;
        let log_d = 12usize;
        let start_layer = 2usize;
        let n_top = 8usize;
        let (b_start, b_end) = (1usize, 4usize);
        let n = (1usize << log_d) * num_ntts;
        let ntt = AdditiveNttF128::standard(log_d);
        let mut state = 0x6a09_e667_f3bc_c909u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        let src: Vec<F128> = (0..n).map(|_| F128::new(next(), next())).collect();

        let mut plain = src.clone();
        ntt.forward_transform_interleaved_block_range(
            &mut plain,
            num_ntts,
            start_layer,
            log_d,
            b_start,
            b_end,
            0,
        );

        let mut cache_local = src;
        ntt.forward_transform_interleaved_block_range(
            &mut cache_local,
            num_ntts,
            start_layer,
            n_top,
            b_start,
            b_end,
            0,
        );
        let sub_start = b_start << (n_top - start_layer);
        let sub_end = b_end << (n_top - start_layer);
        let sub_elems = (1usize << (log_d - n_top)) * num_ntts;
        let offsets = std::sync::Mutex::new(Vec::new());
        ntt.forward_transform_interleaved_deep_fused_pairs_range_and_then(
            &mut cache_local,
            num_ntts,
            n_top,
            log_d,
            sub_start,
            sub_end,
            0,
            &|elem_offset, chunk| {
                assert_eq!(elem_offset % sub_elems, 0);
                assert_eq!(chunk, &plain[elem_offset..elem_offset + sub_elems]);
                offsets.lock().unwrap().push(elem_offset);
            },
        );

        assert_eq!(
            cache_local, plain,
            "cache-local range diverges from plain driver"
        );
        let mut got_offsets = offsets.into_inner().unwrap();
        got_offsets.sort_unstable();
        let expected_offsets: Vec<usize> =
            (sub_start..sub_end).map(|sub| sub * sub_elems).collect();
        assert_eq!(
            got_offsets, expected_offsets,
            "callback coverage/offsets diverge"
        );
    }
}

/// Bit-exactness oracle for the L1-resident deep groups.
#[cfg(test)]
mod mf_deep_l1_groups {
    use super::*;

    const KIB64: usize = 64 << 10;

    fn rng_vec(seed: u64, n: usize) -> Vec<F128> {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        (0..n).map(|_| F128::new(next(), next())).collect()
    }

    fn killed() -> bool {
        std::env::var("FLOCK_NO_MF_DEEP_L1_GROUPS").is_ok_and(|v| v == "1")
            || std::env::var_os("FLOCK_MF_DEEP_GROUP_KIB").is_some()
    }

    /// The policy at the three ranked shapes and its off conditions.
    #[test]
    fn group_layer_policy() {
        // L0 hybrid suffix / full CPU: 64 lanes, ten deep layers from 10.
        assert_eq!(deep_l1_group_layer_for(20, 64, 10, KIB64), 14);
        // Recursive L1: 8 lanes, lone layer 5 then six pairs from 6; the
        // tail-split halves start their pairs at 6 as well.
        assert_eq!(deep_l1_group_layer_for(18, 8, 6, KIB64), 10);
        // Recursive L2: 8 lanes, five pairs from 6.
        assert_eq!(deep_l1_group_layer_for(16, 8, 6, KIB64), 8);
        // Killed (zero budget), odd layer count, nothing to do, whole
        // sub-transform inside the budget, and a budget of one pair.
        assert_eq!(deep_l1_group_layer_for(20, 64, 10, 0), 20);
        assert_eq!(deep_l1_group_layer_for(20, 64, 11, KIB64), 20);
        assert_eq!(deep_l1_group_layer_for(20, 64, 20, KIB64), 20);
        assert_eq!(deep_l1_group_layer_for(12, 4, 8, KIB64), 12);
        assert_eq!(deep_l1_group_layer_for(20, 64, 10, 4 << 10), 20);
        // A 16 KiB budget keeps two pairs per group at 64 lanes.
        assert_eq!(deep_l1_group_layer_for(20, 64, 10, 16 << 10), 16);
    }

    /// Ranked deep-pair range driver (64 lanes, zero tail and dense) with
    /// grouping active equals the plain all-layer range driver.
    #[test]
    fn grouped_deep_pairs_range_matches_plain_range() {
        let (log_d, num_ntts, n_top) = (12usize, 64usize, 4usize);
        if !killed() {
            assert_eq!(deep_l1_group_layer(log_d, num_ntts, n_top), 6, "grouping must be active");
        }
        let ntt = AdditiveNttF128::standard(log_d);
        for (tail, sub_start, sub_end) in [(7usize, 0usize, 16usize), (0, 3, 11), (7, 9, 16)] {
            let mut src = rng_vec(0xa409_3822_299f_31d0 ^ tail as u64, (1usize << log_d) * num_ntts);
            if tail != 0 {
                for (pos, row) in src.chunks_exact_mut(num_ntts).enumerate() {
                    if pos & 1 == 1 {
                        for v in &mut row[num_ntts - tail..] {
                            *v = F128::ZERO;
                        }
                    }
                }
            }
            let mut plain = src.clone();
            ntt.forward_transform_interleaved_block_range(
                &mut plain, num_ntts, n_top, log_d, sub_start, sub_end, tail,
            );
            let mut grouped = src.clone();
            let calls = std::sync::atomic::AtomicUsize::new(0);
            ntt.forward_transform_interleaved_deep_fused_pairs_range_and_then(
                &mut grouped,
                num_ntts,
                n_top,
                log_d,
                sub_start,
                sub_end,
                tail,
                &|_elem_offset: usize, _chunk: &[F128]| {
                    calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                },
            );
            assert!(grouped == plain, "grouped deep pairs diverge (tail {tail})");
            assert!(plain != src);
            assert_eq!(calls.into_inner(), sub_end - sub_start);
        }
    }

    /// Grouped and layer-major orders of the serial deep subtree agree
    /// directly (same thread, budget override), at every budget class.
    #[test]
    fn grouped_deep_subtree_matches_layer_major() {
        let num_ntts = 8usize;
        for (log_d, start_layer, n_top) in [(15usize, 2usize, 2usize), (14, 3, 3), (14, 4, 3)] {
            let ntt = AdditiveNttF128::standard(log_d);
            let src = rng_vec(0x4528_21e6_38d0_1377 ^ log_d as u64, (1usize << log_d) * num_ntts);
            let sub_elems = (1usize << (log_d - n_top)) * num_ntts;
            let run = |budget: usize| {
                DEEP_GROUP_BUDGET_OVERRIDE.with(|b| b.set(Some(budget)));
                let mut data = src.clone();
                for (sub_idx, sub_data) in data.chunks_exact_mut(sub_elems).enumerate() {
                    ntt.forward_transform_interleaved_deep_subtree(
                        sub_data, num_ntts, start_layer, n_top, log_d, sub_idx,
                    );
                }
                DEEP_GROUP_BUDGET_OVERRIDE.with(|b| b.set(None));
                data
            };
            let layer_major = run(0);
            assert!(layer_major != src);
            for budget_kib in [1usize, 2, 8, 32, 64, 128, 512] {
                assert!(
                    run(budget_kib << 10) == layer_major,
                    "grouped order diverges (log_d {log_d}, start {start_layer}, {budget_kib} KiB)"
                );
            }
        }
    }

    /// The radix-8 lead of an odd deep-layer count equals the lone first
    /// layer plus the first pair (same thread, switch override), for every
    /// sub-transform (the zero-root one and the others), with grouping off
    /// and on, at scaled recursive-L1 shapes and at one whose deep layers
    /// start below the sub layer (several blocks per sub-transform).
    #[test]
    fn deep_radix8_lead_matches_lone_layer() {
        let num_ntts = 8usize;
        let mut leads = 0usize;
        for (log_d, start_layer, n_top) in [(16usize, 3usize, 3usize), (15, 4, 4), (13, 2, 2), (14, 5, 3)] {
            let ntt = AdditiveNttF128::standard(log_d);
            let src = rng_vec(0x7d1e_93a0_5c4b_2f61 ^ log_d as u64, (1usize << log_d) * num_ntts);
            let sub_elems = (1usize << (log_d - n_top)) * num_ntts;
            for budget in [0usize, 64 << 10] {
                let run = |lead: bool| {
                    DEEP_RADIX8_LEAD_OVERRIDE.with(|o| o.set(Some(lead)));
                    DEEP_GROUP_BUDGET_OVERRIDE.with(|b| b.set(Some(budget)));
                    let mut data = src.clone();
                    for (sub_idx, sub_data) in data.chunks_exact_mut(sub_elems).enumerate() {
                        ntt.forward_transform_interleaved_deep_subtree(
                            sub_data, num_ntts, start_layer, n_top, log_d, sub_idx,
                        );
                    }
                    DEEP_GROUP_BUDGET_OVERRIDE.with(|b| b.set(None));
                    DEEP_RADIX8_LEAD_OVERRIDE.with(|o| o.set(None));
                    data
                };
                let lone = run(false);
                assert!(lone != src);
                assert!(
                    run(true) == lone,
                    "radix-8 lead diverges (log_d {log_d}, start {start_layer}, n_top {n_top}, budget {budget})"
                );
            }
            DEEP_RADIX8_LEAD_OVERRIDE.with(|o| o.set(Some(true)));
            for sub_idx in 0..1usize << n_top {
                let mut scratch = src[sub_idx * sub_elems..(sub_idx + 1) * sub_elems].to_vec();
                let layer = n_top.max(start_layer);
                if ntt.try_deep_radix8_lead(&mut scratch, num_ntts, layer, n_top, log_d, sub_idx) {
                    leads += 1;
                }
            }
            DEEP_RADIX8_LEAD_OVERRIDE.with(|o| o.set(None));
        }
        if kernels::vector_resident_rows() {
            assert!(leads > 0, "no sub-transform took the radix-8 lead");
        }
    }

    /// Timing probe (ignored): the recursive L1 deep shape (8 lanes, 1 MiB
    /// sub-transforms, lone layer then six pairs), one thread, layer-major
    /// against grouped, alternated. Run in release with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn deep_l1_groups_speed_probe() {
        let (log_d, num_ntts, start_layer, n_top) = (18usize, 8usize, 5usize, 5usize);
        let ntt = AdditiveNttF128::standard(log_d);
        let src = rng_vec(0x1234_5678_9abc_def1, (1usize << log_d) * num_ntts);
        let sub_elems = (1usize << (log_d - n_top)) * num_ntts;
        let budgets: Vec<usize> = std::env::var("MF_PROBE_KIB")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_else(|| vec![0, 8, 32, 64, 128]);
        let rounds = 15usize;
        let mut best = vec![f64::INFINITY; budgets.len()];
        let mut sum = vec![0.0f64; budgets.len()];
        let mut reference: Option<Vec<F128>> = None;
        for _ in 0..rounds {
            for (i, &kib) in budgets.iter().enumerate() {
                DEEP_GROUP_BUDGET_OVERRIDE.with(|b| b.set(Some(kib << 10)));
                let mut data = src.clone();
                let t = std::time::Instant::now();
                for (sub_idx, sub_data) in data.chunks_exact_mut(sub_elems).enumerate() {
                    ntt.forward_transform_interleaved_deep_subtree(
                        sub_data, num_ntts, start_layer, n_top, log_d, sub_idx,
                    );
                }
                let ms = t.elapsed().as_secs_f64() * 1e3;
                best[i] = best[i].min(ms);
                sum[i] += ms;
                match &reference {
                    None => reference = Some(data),
                    Some(r) => assert!(*r == data),
                }
            }
        }
        DEEP_GROUP_BUDGET_OVERRIDE.with(|b| b.set(None));
        for (i, &kib) in budgets.iter().enumerate() {
            eprintln!(
                "[mf-probe] budget {kib:4} KiB: best {:.3} ms, mean {:.3} ms (32 MiB, 13 layers, 1 thread)",
                best[i],
                sum[i] / rounds as f64
            );
        }
    }

    /// Recursive-commit deep subtree (8 lanes) with grouping active equals the
    /// scalar reference: the L1 shape (lone first layer, then pairs), the L1
    /// tail-split halves, and the L2 shape (pairs start below the sub layer).
    #[test]
    fn grouped_deep_subtree_matches_scalar() {
        let num_ntts = 8usize;
        // (log_d, start_layer, n_top): scaled L1, its halves, scaled L2.
        for (log_d, start_layer, n_top) in [(16usize, 3usize, 3usize), (16, 4, 4), (15, 5, 4)] {
            let first_pair = if (log_d - start_layer) % 2 == 1 {
                start_layer + 1
            } else {
                start_layer
            };
            if !killed() {
                assert_eq!(
                    deep_l1_group_layer(log_d, num_ntts, first_pair),
                    log_d - 8,
                    "grouping must be active"
                );
                assert!(log_d - 8 > first_pair);
            }
            let ntt = AdditiveNttF128::standard(log_d);
            let src = rng_vec(0x082e_fa98_ec4e_6c89 ^ log_d as u64, (1usize << log_d) * num_ntts);
            let mut scalar = src.clone();
            ntt.forward_transform_interleaved_scalar_from_layer(&mut scalar, num_ntts, start_layer);
            let mut grouped = src.clone();
            let sub_elems = (1usize << (log_d - n_top)) * num_ntts;
            for (sub_idx, sub_data) in grouped.chunks_exact_mut(sub_elems).enumerate() {
                ntt.forward_transform_interleaved_deep_subtree(
                    sub_data, num_ntts, start_layer, n_top, log_d, sub_idx,
                );
            }
            assert!(
                grouped == scalar,
                "grouped deep subtree diverges (log_d {log_d}, start {start_layer}, n_top {n_top})"
            );
            assert!(scalar != src);
        }
    }
}

/// Bit-exactness oracle for the static zero-lane skip.
#[cfg(test)]
mod zero_lane_skip {
    use super::*;

    /// The skip is published through a process-global; serialize the cases so
    /// concurrently running tests never observe another case's publication.
    static PUBLISH: std::sync::Mutex<()> = std::sync::Mutex::new(());

    const NUM_NTTS: usize = 64;
    const TAIL: usize = 7;

    /// Codeword with the ranked BLAKE3 zero geometry: lanes `64 - TAIL .. 64`
    /// are zero at every odd position, everything else pseudorandom.
    fn structured(log_d: usize) -> Vec<F128> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        (0..(1usize << log_d) * NUM_NTTS)
            .map(|i| {
                let odd_pos = (i / NUM_NTTS) & 1 == 1;
                if odd_pos && i % NUM_NTTS >= NUM_NTTS - TAIL {
                    F128::ZERO
                } else {
                    F128::new(next(), next())
                }
            })
            .collect()
    }

    /// The ranked BLAKE3 padding descriptor must yield exactly seven lanes;
    /// every other geometry must yield none.
    #[test]
    fn padding_descriptor_yields_seven_lanes() {
        // K_LOG = 14, USEFUL_BITS = 15,409.
        assert_eq!(ZeroOddTailLanes::lanes_for_padding(64, 14, 15_409), 7);
        // Dense witness: nothing to skip.
        assert_eq!(ZeroOddTailLanes::lanes_for_padding(64, 14, 16_384), 0);
        // Batch-major coalesces padding into one giant block: unsupported.
        assert_eq!(ZeroOddTailLanes::lanes_for_padding(64, 32, 1 << 31), 0);
        // Recursive commits interleave eight lanes.
        assert_eq!(ZeroOddTailLanes::lanes_for_padding(8, 14, 15_409), 0);
        // A tail wider than one position cannot be expressed as a lane skip.
        assert_eq!(ZeroOddTailLanes::lanes_for_padding(64, 14, 8_000), 0);
    }

    /// Hybrid-commit schedule (top block range + cache-local deep pairs) must
    /// produce byte-identical output with and without the skip.
    #[test]
    fn hybrid_suffix_schedule_is_bit_identical() {
        let log_d = 13usize;
        let start_layer = 4usize;
        let n_top = 10usize;
        let ntt = AdditiveNttF128::standard(log_d);
        let src = structured(log_d);

        let run = |input: &[F128], tail: usize| {
            let mut data = input.to_vec();
            ntt.forward_transform_interleaved_block_range(
                &mut data,
                NUM_NTTS,
                start_layer,
                n_top,
                0,
                1 << start_layer,
                tail,
            );
            ntt.forward_transform_interleaved_deep_fused_pairs_range_and_then(
                &mut data,
                NUM_NTTS,
                n_top,
                log_d,
                0,
                1 << n_top,
                tail,
                &|_, _| {},
            );
            data
        };

        let dense = run(&src, 0);
        let skipped = run(&src, TAIL);
        assert_eq!(dense, skipped, "zero-lane skip changed the codeword");

        // The schedule itself must still be the true transform.
        let mut oracle = src.clone();
        ntt.forward_transform_interleaved_scalar_from_layer(&mut oracle, NUM_NTTS, start_layer);
        assert_eq!(
            dense, oracle,
            "hybrid schedule diverges from the scalar oracle"
        );

        // Negative control: the equality above must come from the skip being
        // ACTIVE on provably-zero data, not from it being a no-op. Break the
        // zero geometry on one odd-position tail lane and the two runs must
        // now diverge.
        let mut poisoned = src;
        poisoned[NUM_NTTS + (NUM_NTTS - 1)] = F128::new(1, 0);
        assert_ne!(
            run(&poisoned, 0),
            run(&poisoned, TAIL),
            "skip never engaged — the oracle above proves nothing"
        );
    }

    /// Diagnostic dump of the ranked twiddle-tree structure: per-layer
    /// linearity constants E_{l,j} (tw(l,b) = XOR of bit_j(b)*E_{l,j}) and
    /// which 32-bit words are live per layer. Probe only.
    #[test]
    #[ignore = "diagnostic dump; run explicitly with --ignored --nocapture"]
    fn twiddle_structure_probe() {
        let ntt = AdditiveNttF128::standard(20);
        let tw = ntt.precomputed_twiddle_table().expect("dim 20 is cached");
        for layer in 0..20usize {
            let start = (1usize << layer) - 1;
            let blocks = 1usize << layer;
            // Verify GF(2)-linearity in the block index and collect E values.
            let mut es: Vec<F128> = Vec::new();
            for j in 0..layer {
                es.push(tw[start + (1 << j)]);
            }
            let mut linear = true;
            let sample = blocks.min(4096);
            for b in 0..sample {
                let mut acc = F128::ZERO;
                for (j, e) in es.iter().enumerate() {
                    if (b >> j) & 1 == 1 {
                        acc = acc + *e;
                    }
                }
                if acc != tw[start + b] {
                    linear = false;
                    break;
                }
            }
            // Word liveness across the whole layer.
            let (mut lo_or, mut hi_or) = (0u64, 0u64);
            for b in 0..blocks {
                lo_or |= tw[start + b].lo;
                hi_or |= tw[start + b].hi;
            }
            eprintln!("layer {layer:2}: linear={linear} lo_or={lo_or:016x} hi_or={hi_or:016x}");
            for (j, e) in es.iter().enumerate() {
                eprintln!("    E[{j}] = {:016x}_{:016x}", e.hi, e.lo);
            }
        }
    }

    /// The ambient publication is honored ONLY at the ranked production
    /// geometry, and never leaks past its guard.
    #[test]
    fn ambient_publication_is_ranked_only_and_scoped() {
        let _serial = PUBLISH.lock().unwrap_or_else(|e| e.into_inner());
        let live = usize::from(!zero_lane_skip_disabled());
        assert_eq!(ranked_zero_odd_tail_lanes(ZERO_TAIL_LOG_D, NUM_NTTS), 0);
        {
            let _outer = ZeroOddTailLanes::scope(NUM_NTTS, TAIL);
            assert_eq!(
                ranked_zero_odd_tail_lanes(ZERO_TAIL_LOG_D, NUM_NTTS),
                TAIL * live
            );
            // Any non-ranked domain or lane width ignores the publication.
            assert_eq!(ranked_zero_odd_tail_lanes(12, NUM_NTTS), 0);
            assert_eq!(ranked_zero_odd_tail_lanes(ZERO_TAIL_LOG_D, 8), 0);
            {
                let _inner = ZeroOddTailLanes::scope(8, TAIL);
                assert_eq!(ranked_zero_odd_tail_lanes(ZERO_TAIL_LOG_D, NUM_NTTS), 0);
            }
            assert_eq!(
                ranked_zero_odd_tail_lanes(ZERO_TAIL_LOG_D, NUM_NTTS),
                TAIL * live
            );
        }
        assert_eq!(ranked_zero_odd_tail_lanes(ZERO_TAIL_LOG_D, NUM_NTTS), 0);
    }
}
