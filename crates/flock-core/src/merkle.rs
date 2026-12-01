//! Binary Merkle tree over a selectable hash — SHA-256 (using four-way
//! hardware SHA interleaving on supported ARM and x86-64 targets) or BLAKE3.
//!
//! The choice is a *runtime* one, carried by [`HashKind`] and threaded
//! from the PCS parameters / Ligerito config down to the two primitives
//! ([`hash_leaf`] and [`hash_pair`]). Everything else in this module — tree
//! layout, path extraction, multi-proof assembly and verification — is
//! hash-agnostic: both hashes produce 32-byte digests, so the proof format is
//! identical either way and only the digest *values* differ.
//!
//! Dispatch granularity is one branch per *batch* of hashes — a whole level
//! run for BLAKE3, four nodes for SHA-256 — not per byte, so carrying the
//! choice at runtime costs nothing measurable.
//!
//! Layout for `num_leaves = 2^k` leaves:
//!   tree[0..num_leaves]                              = leaf hashes (level k)
//!   tree[num_leaves..3·num_leaves/2]                 = level k−1
//!   ...
//!   tree[2·num_leaves − 2..2·num_leaves − 1]         = root (level 0)
//!
//! Total nodes: `2·num_leaves − 1`. The flat layout keeps the tree contiguous
//! in memory for cheap Merkle-path extraction later.
//!
//! SHA-256 uses the [`sha2`] crate. On aarch64 with the `sha2` target feature
//! (set implicitly by `target-cpu=native` on M-series), the crate uses
//! `sha256h`/`sha256h2`/`sha256su0`/`sha256su1` ARM crypto extension
//! instructions; this is detected at runtime by [`cpufeatures`].
//!
//! BLAKE3 uses the [`blake3`] crate and BLAKE3's own tree semantics: a leaf is
//! a non-root chaining value, an internal node is a PARENT-flagged compression
//! of its two children. Both go through the crate's SIMD compression entry
//! point in [`BLAKE3_BATCH`]-wide calls, so the batch always fills the widest
//! vector the machine has (4 under NEON, 8 under AVX2, 16 under AVX-512) —
//! see the note above [`blake3_hash_many`] for why that API and how it is
//! kept honest.
//!
//! Which hash is faster is size- and target-dependent. On a target with the
//! ARM SHA-2 or x86 SHA-NI extensions, SHA-256 wins: its two compressions per
//! internal node run on a dedicated hardware unit, against BLAKE3's one in the
//! vector units. `benches/merkle.rs` measures both;
//! `benches/blake3_node_probe.rs` breaks the BLAKE3 side down per node shape.
//!
//! Domain separation differs between the two. BLAKE3's PARENT flag separates
//! leaf and internal pre-images inherently. The SHA-256 construction does
//! **not** — it has no leaf/internal tag, so it is open to second-preimage
//! attacks via interpretation collision, and a production PCS commit should
//! prepend `0x00`/`0x01` (or equivalent) before relying on it.

use rayon::prelude::*;
use sha2::{Digest, Sha256};

pub type Hash = [u8; 32];

pub use crate::hash::HashKind;

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "sha2"),
    all(target_arch = "x86_64", target_feature = "sha")
))]
const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "sha2"),
    all(target_arch = "x86_64", target_feature = "sha")
))]
const SHA256_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// 4-way interleaved SHA-256 using ARM crypto-extension intrinsics.
///
/// The M-series SHA unit is pipelined: a single dependent compress
/// chain runs at ~21 ns/compress, while interleaved independent
/// streams sustain ~16 ns/compress on real (distinct) data — a ~1.35×
/// throughput win, measured on M4 Max at m=30. The `sha2` crate hashes
/// one stream at a time, so bulk Merkle hashing (independent leaves /
/// independent nodes within a level) leaves that on the table.
///
/// Digests are byte-identical to `Sha256::digest`.
#[cfg(all(target_arch = "aarch64", target_feature = "sha2"))]
#[path = "merkle/aarch64.rs"]
mod sha256x4;

/// Four SHA-256 streams interleaved across the x86 SHA-NI pipeline.
///
/// SHA-NI accelerates one stream but retains a dependent state chain. Running
/// four independent states round-for-round exposes enough instruction-level
/// parallelism for bulk Merkle leaves and same-level parent nodes.
#[cfg(all(target_arch = "x86_64", target_feature = "sha"))]
#[path = "merkle/x86_64.rs"]
mod sha256x4;

/// Apple AArch64 BLAKE3 kernels specialized for the ranked Merkle geometry.
/// The 1 KiB leaf path interleaves two four-lane states round-by-round, while
/// parent nodes use three four-lane states. Every other target retains the
/// upstream `blake3::platform::hash_many` path.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[path = "merkle/blake3_neon_apple.rs"]
mod blake3_neon_apple;

/// Global Merkle hash call/compression counters, enabled with
/// `--features hash-count` (e.g. by `benches/verifier_hash_count.rs`).
/// Relaxed atomics — exact totals, no ordering guarantees across threads.
#[cfg(feature = "hash-count")]
pub mod hash_count {
    use super::HashKind;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub static LEAF_CALLS: AtomicU64 = AtomicU64::new(0);
    pub static LEAF_COMPRESSIONS: AtomicU64 = AtomicU64::new(0);
    pub static PAIR_CALLS: AtomicU64 = AtomicU64::new(0);

    /// SHA-256 compression count for a one-shot hash of `len` bytes:
    /// ceil((len + 9) / 64) — payload + 0x80 pad + 8-byte length.
    #[inline]
    pub fn sha256_blocks(len: usize) -> u64 {
        ((len + 9).div_ceil(64)) as u64
    }

    /// BLAKE3 compression count for a one-shot hash of `len` bytes: one
    /// compression per 64-byte block (a final partial block still costs one,
    /// and the empty input costs one), plus one parent compression per
    /// internal node of the chunk tree — `c − 1` for `c` 1 KiB chunks.
    #[inline]
    pub fn blake3_blocks(len: usize) -> u64 {
        let blocks = (len.div_ceil(64)).max(1) as u64;
        let chunks = (len.div_ceil(1024)).max(1) as u64;
        blocks + (chunks - 1)
    }

    /// Compression count for a one-shot hash of `len` bytes under `kind`.
    #[inline]
    pub fn blocks(kind: HashKind, len: usize) -> u64 {
        match kind {
            HashKind::Sha256 => sha256_blocks(len),
            HashKind::Blake3 => blake3_blocks(len),
        }
    }

    pub fn reset() {
        LEAF_CALLS.store(0, Relaxed);
        LEAF_COMPRESSIONS.store(0, Relaxed);
        PAIR_CALLS.store(0, Relaxed);
    }

    /// (leaf_calls, leaf_compressions, pair_calls). A pair hash is
    /// 2 compressions under SHA-256 (64 B payload + padding block) and
    /// 1 under BLAKE3 (a single 64-byte block, no length padding).
    pub fn snapshot() -> (u64, u64, u64) {
        (
            LEAF_CALLS.load(Relaxed),
            LEAF_COMPRESSIONS.load(Relaxed),
            PAIR_CALLS.load(Relaxed),
        )
    }
}

// ---------------------------------------------------------------------------
// BLAKE3 tree primitives.
//
// The BLAKE3 Merkle tree uses BLAKE3's *own* tree semantics rather than
// `blake3::hash` over concatenated bytes:
//
//   leaf   = Hasher::new().update(leaf_bytes).finalize_non_root()
//   parent = merge_subtrees_non_root(left_cv, right_cv, Mode::Hash)
//
// Two reasons. First, correctness: these are non-root chaining values, which is
// what interior tree nodes are supposed to be, and BLAKE3's PARENT flag gives
// leaf/parent domain separation for free — the property this module's header
// notes the SHA-256 construction lacks. Second, speed: both map onto BLAKE3's
// batched compression entry point, which is ~2× the scalar API (measured by
// `benches/blake3_node_probe.rs`).
//
// The two functions below are the *specification* — stable, public `blake3`
// API. The `blake3_hash_many_*` paths are optimizations that must agree with
// them bit-for-bit; `blake3_batched_matches_scalar_spec` in this module's
// tests is what holds them to it.
//
// NOTE — this deliberately differs from the sibling implementation on
// TomWambsgans/flock `blake3-pcs`, which defines a leaf as `blake3::hash(x)`
// and a parent as `blake3::hash(l ‖ r)` (root-flagged one-shot hashes). That
// contract is simpler and reproducible with plain `blake3::hash`; this one
// buys leaf/parent domain separation instead, which the SHA-256 construction
// lacks. The two produce *different digests* — a tree built under one does not
// verify under the other, so the choice has to be made once, project-wide.
// Both batch equally well, so it is not a performance trade.
// ---------------------------------------------------------------------------

/// Non-root chaining value of one BLAKE3 leaf, of any length.
#[inline]
fn blake3_leaf_cv(data: &[u8]) -> Hash {
    use blake3::hazmat::HasherExt;
    blake3::Hasher::new().update(data).finalize_non_root()
}

/// BLAKE3 parent-node chaining value of two children.
#[inline]
fn blake3_parent_cv(left: &Hash, right: &Hash) -> Hash {
    blake3::hazmat::merge_subtrees_non_root(left, right, blake3::hazmat::Mode::Hash)
}

/// Hash one leaf of arbitrary byte length.
#[inline]
pub fn hash_leaf(data: &[u8], kind: HashKind) -> Hash {
    #[cfg(feature = "hash-count")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        hash_count::LEAF_CALLS.fetch_add(1, Relaxed);
        hash_count::LEAF_COMPRESSIONS.fetch_add(hash_count::blocks(kind, data.len()), Relaxed);
    }
    match kind {
        HashKind::Sha256 => Sha256::digest(data).into(),
        HashKind::Blake3 => blake3_leaf_cv(data),
    }
}

/// Hash a pair of children into a parent node (64 B → 32 B).
#[inline]
pub fn hash_pair(left: &Hash, right: &Hash, kind: HashKind) -> Hash {
    #[cfg(feature = "hash-count")]
    hash_count::PAIR_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    match kind {
        HashKind::Sha256 => {
            let mut h = Sha256::new();
            h.update(left);
            h.update(right);
            h.finalize().into()
        }
        HashKind::Blake3 => blake3_parent_cv(left, right),
    }
}

/// SHA-256 of four equal-length inputs, four-way interleaved across the
/// hardware SHA unit where the target supports it.
///
/// Digests are byte-identical to `Sha256::digest` either way; the fallback
/// exists so callers need not repeat the `cfg` test.
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "sha2"),
    all(target_arch = "x86_64", target_feature = "sha")
))]
#[inline]
fn sha256_hash4(inputs: [&[u8]; 4], outs: &mut [Hash]) {
    sha256x4::hash4_equal_len(inputs, outs);
}

#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "sha2"),
    all(target_arch = "x86_64", target_feature = "sha")
)))]
#[inline]
fn sha256_hash4(inputs: [&[u8]; 4], outs: &mut [Hash]) {
    for (out, input) in outs.iter_mut().zip(inputs) {
        *out = Sha256::digest(input).into();
    }
}

// --- BLAKE3 batched compression -------------------------------------------
//
// `blake3::platform` is `#[doc(hidden)]` and labelled "undocumented and
// unstable". We depend on it deliberately: it is the only way to reach the
// crate's SIMD-batched compression (4-way under NEON, 8/16-way under
// AVX2/AVX-512), worth ~2× over the scalar API on our node shapes, and the
// alternative — hand-writing a 4-way NEON BLAKE3 alongside `merkle/aarch64.rs`
// — is a great deal more code to own and audit.
//
// The exposure is bounded: every batched result is checked against the stable
// `hazmat` spec above in this module's tests, so a semantic change in a
// `blake3` update fails the suite rather than silently altering commitments,
// and an API removal fails the build. Nothing here is reachable if the
// equality does not hold.

/// BLAKE3's IV — the key words for unkeyed hashing. Fixed by the spec.
const BLAKE3_IV: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];

/// BLAKE3 domain flags, fixed by the spec.
const BLAKE3_CHUNK_START: u8 = 1;
const BLAKE3_CHUNK_END: u8 = 2;
const BLAKE3_PARENT: u8 = 4;
const BLAKE3_ROOT: u8 = 8;

/// Cached SIMD platform. `Platform::detect()` is cheap but not free, and the
/// tree build reaches the batched path once per [`BLAKE3_BATCH`] nodes.
fn blake3_platform() -> blake3::platform::Platform {
    use std::sync::OnceLock;
    static PLATFORM: OnceLock<blake3::platform::Platform> = OnceLock::new();
    *PLATFORM.get_or_init(blake3::platform::Platform::detect)
}

/// Inputs handed to `hash_many` per call.
///
/// Sized to the widest `simd_degree` that exists — 4 under NEON, 8 under AVX2,
/// 16 under AVX-512 — so the batch fills the machine's vector rather than
/// leaving lanes idle. This is portability insurance, not a local win: swept
/// over 4/8/16/64/256 on an M4 Max (NEON, degree 4) the spread was ~1-5%, i.e.
/// inside run-to-run noise, with 16 marginally best. It should matter on an
/// AVX-512 host, where a 4-input call can only ever fill a quarter of the
/// vector; that has not been measured here.
const BLAKE3_BATCH: usize = 16;

/// Drive `hash_many` over `data`, a run of `out.len()` contiguous `N`-byte
/// messages, in [`BLAKE3_BATCH`]-wide calls. `flags`/`start`/`end` select the
/// node type (chunk vs parent).
///
/// Allocation-free: the pointer array lives on the stack, so unlike a
/// `Vec`-per-call formulation this costs nothing per batch.
#[inline]
fn blake3_hash_many<const N: usize>(
    data: &[u8],
    out: &mut [Hash],
    flags: u8,
    flags_start: u8,
    flags_end: u8,
) {
    debug_assert_eq!(data.len(), out.len() * N);
    let plat = blake3_platform();
    for (outs, msgs) in out
        .chunks_mut(BLAKE3_BATCH)
        .zip(data.chunks(BLAKE3_BATCH * N))
    {
        let n = outs.len();
        // Fill a stack array of input pointers. Slot 0 seeds the array so the
        // unused tail (never passed to `hash_many`, which sees `&inputs[..n]`)
        // holds a valid reference rather than uninitialized memory.
        let first: &[u8; N] = msgs[..N].try_into().unwrap();
        let mut inputs: [&[u8; N]; BLAKE3_BATCH] = [first; BLAKE3_BATCH];
        // Scalar pointer-bump fill. The `black_box` keeps LLVM from
        // vectorizing this loop into a `<2 x i64>` induction whose pooled
        // start constant this toolchain once emitted as a *different
        // function's* literal (LLVM constant-pool symbol collision), feeding
        // garbage pointers to `hash_many` — see notes/merkle-oob.md.
        let mut p: *const u8 = msgs.as_ptr();
        for slot in inputs[..n].iter_mut() {
            // SAFETY: `msgs` is exactly `n * N` bytes (`data` is chunked in
            // step with `out` and `data.len() == out.len() * N`), so `p`
            // addresses a full `N`-byte message for every slot.
            *slot = unsafe { &*core::hint::black_box(p).cast::<[u8; N]>() };
            p = p.wrapping_add(N);
        }
        // SAFETY: `Hash` is `[u8; 32]`, so `outs` is exactly `n * 32` bytes of
        // initialized, contiguous, unpadded storage — the amount `hash_many`
        // writes for `n` inputs.
        let out_bytes: &mut [u8] =
            unsafe { core::slice::from_raw_parts_mut(outs.as_mut_ptr() as *mut u8, n * 32) };
        plat.hash_many(
            &inputs[..n],
            &BLAKE3_IV,
            0,
            blake3::IncrementCounter::No,
            flags,
            flags_start,
            flags_end,
            out_bytes,
        );
    }
}

/// Batched BLAKE3 leaves: `out.len()` messages of `leaf_size` bytes, laid out
/// contiguously in `data`. Equivalent to [`blake3_leaf_cv`] per leaf.
///
/// The batched entry point compresses whole 64-byte blocks of a single chunk,
/// so it applies only when `leaf_size` is a multiple of 64 and at most
/// `CHUNK_LEN` (1024) — which covers the real commit geometry, where a leaf is
/// `16 << log_batch_size` bytes. Returns `false` for any other size, leaving
/// the caller to hash leaves one at a time.
fn blake3_hash_many_leaves(data: &[u8], leaf_size: usize, out: &mut [Hash]) -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    if leaf_size == 1024 {
        let done = blake3_neon_apple::hash_complete_groups(data, out);
        if done < out.len() {
            blake3_hash_many::<1024>(
                &data[done * 1024..],
                &mut out[done..],
                0,
                BLAKE3_CHUNK_START,
                BLAKE3_CHUNK_END,
            );
        }
        return true;
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    if leaf_size == 128 && leaf128_twelve_way_enabled() {
        let done = blake3_neon_apple::hash_complete_leaf128_groups(data, out);
        if done < out.len() {
            blake3_hash_many::<128>(
                &data[done * 128..],
                &mut out[done..],
                0,
                BLAKE3_CHUNK_START,
                BLAKE3_CHUNK_END,
            );
        }
        return true;
    }

    macro_rules! dispatch {
        ($($n:literal),+ $(,)?) => {
            match leaf_size {
                $($n => {
                    blake3_hash_many::<$n>(
                        data, out, 0, BLAKE3_CHUNK_START, BLAKE3_CHUNK_END,
                    );
                    true
                })+
                _ => false,
            }
        };
    }
    // Leaf sizes are `16 << log_batch_size`, so only powers of two arise.
    dispatch!(64, 128, 256, 512, 1024)
}

/// A/B-CONTROL: `FLOCK_NO_LEAF128_TWELVE=1` (exact) keeps the 128-byte
/// recursive-commit leaves on upstream `hash_many`.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn leaf128_twelve_way_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("FLOCK_NO_LEAF128_TWELVE").map_or(true, |v| v != "1")
    });
    *ON
}

/// Whether [`blake3_hash_many_leaves`] can batch this leaf size. Must list
/// exactly the sizes that function dispatches on — `blake3_batch_dispatch_agrees`
/// holds the two together.
#[inline]
fn blake3_leaf_size_is_batchable(leaf_size: usize) -> bool {
    matches!(leaf_size, 64 | 128 | 256 | 512 | 1024)
}

/// Batched BLAKE3 parent nodes: `data` is `out.len()` contiguous 64-byte
/// (left ‖ right) child pairs. Equivalent to [`blake3_parent_cv`] per node.
#[inline]
fn blake3_hash_many_parents(data: &[u8], out: &mut [Hash]) {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        let done = blake3_neon_apple::hash_complete_parent_groups(data, out);
        if done < out.len() {
            blake3_hash_many::<64>(&data[done * 64..], &mut out[done..], BLAKE3_PARENT, 0, 0);
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    blake3_hash_many::<64>(data, out, BLAKE3_PARENT, 0, 0);
}

/// Register-resident BLAKE3 PoW nonce scan (Apple AArch64): smallest nonce in
/// `start .. start + len` whose grind hash has `bits` (1..=32) leading zero
/// bits. See `blake3_neon_apple::pow_scan_reg`.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub(crate) use blake3_neon_apple::pow_scan_reg as blake3_pow_scan_reg;

/// Batched BLAKE3 PoW grind blocks: `data` is `out.len()` contiguous
/// 64-byte single-chunk pre-images, hashed with `CHUNK_START | CHUNK_END |
/// ROOT` — byte-identical to `blake3::hash` on each block. Uses the
/// twelve-way kernel on Apple AArch64, upstream `hash_many` elsewhere and
/// for the tail.
#[inline]
pub(crate) fn blake3_hash_many_pow(data: &[u8], out: &mut [Hash]) {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        let done = blake3_neon_apple::hash_complete_pow_groups(data, out);
        if done < out.len() {
            blake3_hash_many::<64>(
                &data[done * 64..],
                &mut out[done..],
                0,
                BLAKE3_CHUNK_START,
                BLAKE3_CHUNK_END | BLAKE3_ROOT,
            );
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    blake3_hash_many::<64>(
        data,
        out,
        0,
        BLAKE3_CHUNK_START,
        BLAKE3_CHUNK_END | BLAKE3_ROOT,
    );
}

/// Hash a run of `out.len()` equal-size leaves from `data` under `kind`.
///
/// The two hashes batch differently, so they take different shapes here:
/// SHA-256's kernel is inherently four-wide, while BLAKE3 wants the widest
/// batch the machine offers. Both are rayon-parallel and both are
/// byte-identical to calling [`hash_leaf`] on each leaf.
fn hash_leaves(data: &[u8], leaf_size: usize, out: &mut [Hash], kind: HashKind) {
    #[cfg(feature = "hash-count")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        hash_count::LEAF_CALLS.fetch_add(out.len() as u64, Relaxed);
        hash_count::LEAF_COMPRESSIONS.fetch_add(
            out.len() as u64 * hash_count::blocks(kind, leaf_size),
            Relaxed,
        );
    }
    match kind {
        HashKind::Blake3 if blake3_leaf_size_is_batchable(leaf_size) => {
            // Chunk-queue dispatch instead of a static rayon split so the
            // efficiency-core helper pool (when present) can drain leaves
            // alongside the main pool — see `epool`. Chunk `i` writes only
            // `out[i*C..(i+1)*C]`, so output is byte-identical to the static
            // split regardless of which pool claims which chunk.
            let n = out.len();
            let out_base = crate::epool::SyncPtr(out.as_mut_ptr());
            crate::epool::run_hetero_chunks(n.div_ceil(BLAKE3_LEAF_QUEUE_CHUNK), |i| {
                let start = i * BLAKE3_LEAF_QUEUE_CHUNK;
                let end = (start + BLAKE3_LEAF_QUEUE_CHUNK).min(n);
                // SAFETY: `Hash` is `[u8; 32]` (Copy, no padding); the queue
                // hands out each `i` exactly once and the `[start, end)`
                // ranges are pairwise disjoint and in-bounds (`end <= n`),
                // so each closure holds the only `&mut` into its range.
                let outs = unsafe {
                    core::slice::from_raw_parts_mut(out_base.ptr().add(start), end - start)
                };
                blake3_hash_many_leaves(&data[start * leaf_size..end * leaf_size], leaf_size, outs);
            });
        }
        HashKind::Blake3 => out
            .par_iter_mut()
            .zip(data.par_chunks(leaf_size))
            .for_each(|(o, leaf)| *o = blake3_leaf_cv(leaf)),
        HashKind::Sha256 => {
            out.par_chunks_mut(4)
                .zip(data.par_chunks(4 * leaf_size))
                .for_each(|(outs, leaves)| {
                    if outs.len() == 4 {
                        sha256_hash4(
                            [
                                &leaves[..leaf_size],
                                &leaves[leaf_size..2 * leaf_size],
                                &leaves[2 * leaf_size..3 * leaf_size],
                                &leaves[3 * leaf_size..],
                            ],
                            outs,
                        );
                    } else {
                        for (out, leaf) in outs.iter_mut().zip(leaves.chunks(leaf_size)) {
                            *out = Sha256::digest(leaf).into();
                        }
                    }
                });
        }
    }
}

/// Hash one already-partitioned run of ranked 1 KiB BLAKE3 leaves without
/// starting another Rayon/E-core scheduling region.
///
/// The ranked NTT-to-Merkle pipeline calls this from jobs that are themselves
/// distributed across the P-core pool or handed to the existing E-core helper
/// pool. Keeping this helper scheduling-free avoids a nested barrier per 1 MiB
/// finalized NTT subtree while preserving the exact twelve-way leaf kernel and
/// hash-count semantics used by [`hash_leaves`].
pub(crate) fn hash_ranked_blake3_leaf_chunk(data: &[u8], out: &mut [Hash]) {
    const LEAF_SIZE: usize = 1024;
    assert_eq!(data.len(), out.len() * LEAF_SIZE);
    #[cfg(feature = "hash-count")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        hash_count::LEAF_CALLS.fetch_add(out.len() as u64, Relaxed);
        hash_count::LEAF_COMPRESSIONS.fetch_add(
            out.len() as u64 * hash_count::blocks(HashKind::Blake3, LEAF_SIZE),
            Relaxed,
        );
    }
    let batched = blake3_hash_many_leaves(data, LEAF_SIZE, out);
    assert!(batched, "ranked 1 KiB leaves must use the batched kernel");
}

/// Hash one scheduling-free run of BLAKE3 parent nodes. Ranked NTT completion
/// jobs use this after hashing their cache-hot leaves; the run is deliberately
/// capped at the serial cutoff so it cannot open a nested Rayon/E-core region.
pub(crate) fn hash_ranked_blake3_parent_chunk(read: &[Hash], write: &mut [Hash]) {
    assert_eq!(read.len(), 2 * write.len());
    assert!(write.len() <= 1024);
    hash_pairs_level(read, write, HashKind::Blake3);
}

/// Leaves per queue chunk in the batched BLAKE3 leaf path (see `epool`).
/// A multiple of 12 so every full chunk runs entirely through the twelve-way
/// kernel with no per-chunk tail; small enough (240 KiB of input at the
/// ranked 1 KiB leaves) that the worst-case tail wait — the last chunk
/// claimed by an efficiency core — is a fraction of a millisecond, while an
/// atomic claim per 240 leaves stays far below dispatch noise.
const BLAKE3_LEAF_QUEUE_CHUNK: usize = 240;

/// Parents per queue chunk in the batched BLAKE3 parent path (see `epool`).
/// Must be a multiple of 12 so every full group runs entirely through the
/// twelve-way parent kernel (`hash_complete_parent_groups`) with no 4-wide
/// tail. The previous static-rayon group size of 1024 = 12·85 + 4 dropped a
/// 4-node remainder onto the slower path in *every* task; 1020 = 12·85
/// eliminates that remainder. A full chunk is 1020 nodes × 64 B of children
/// ≈ 64 KiB of input — one atomic claim amortises cleanly and an E-core tail
/// is still sub-millisecond.
const BLAKE3_PARENT_QUEUE_CHUNK: usize = 1020;

/// Hash one internal level: `write[i] = hash_pair(read[2i], read[2i+1])`.
///
/// Children are contiguous 64-byte spans of the level below, so both hashes
/// read them zero-copy. Small upper levels can't fill the cores, so a rayon
/// dispatch per level costs more than the hashing itself (~3× at the top of a
/// 2^18 tree); those are hashed serially — still SIMD-batched — and only the
/// wide lower levels fan out through the same efficiency-core-aware chunk
/// queue the leaf path uses.
fn hash_pairs_level(read: &[Hash], write: &mut [Hash], kind: HashKind) {
    #[cfg(feature = "hash-count")]
    hash_count::PAIR_CALLS.fetch_add(write.len() as u64, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: `Hash` is `[u8; 32]`, so a slice of `n` hashes is exactly `32n`
    // initialized bytes with no padding.
    let read_bytes: &[u8] =
        unsafe { core::slice::from_raw_parts(read.as_ptr() as *const u8, read.len() * 32) };
    const SERIAL_LEVEL_NODES: usize = 1024;
    let serial = write.len() <= SERIAL_LEVEL_NODES;

    match kind {
        HashKind::Blake3 => {
            if serial {
                blake3_hash_many_parents(read_bytes, write);
            } else {
                // Chunk-queue dispatch so the efficiency-core helper pool can
                // drain parent nodes alongside the main pool — same contract
                // as the leaf path. Chunk `i` writes only
                // `write[i*C..(i+1)*C]`, so output is byte-identical to a
                // static rayon split regardless of claim order.
                let n = write.len();
                let out_base = crate::epool::SyncPtr(write.as_mut_ptr());
                let read_base = read_bytes.as_ptr() as usize;
                crate::epool::run_hetero_chunks(n.div_ceil(BLAKE3_PARENT_QUEUE_CHUNK), |i| {
                    let start = i * BLAKE3_PARENT_QUEUE_CHUNK;
                    let end = (start + BLAKE3_PARENT_QUEUE_CHUNK).min(n);
                    // SAFETY: `Hash` is `[u8; 32]` (Copy, no padding); the
                    // queue hands out each `i` exactly once and the
                    // `[start, end)` ranges are pairwise disjoint and
                    // in-bounds, so each closure holds the only `&mut` into
                    // its output range. The read side is immutable for the
                    // whole level.
                    let outs = unsafe {
                        core::slice::from_raw_parts_mut(out_base.ptr().add(start), end - start)
                    };
                    let children = unsafe {
                        core::slice::from_raw_parts(
                            (read_base as *const u8).add(start * 64),
                            (end - start) * 64,
                        )
                    };
                    blake3_hash_many_parents(children, outs);
                });
            }
        }
        HashKind::Sha256 => {
            let hash_quad = |outs: &mut [Hash], children: &[u8]| {
                if outs.len() == 4 {
                    sha256_hash4(
                        [
                            &children[..64],
                            &children[64..128],
                            &children[128..192],
                            &children[192..256],
                        ],
                        outs,
                    );
                } else {
                    for (i, out) in outs.iter_mut().enumerate() {
                        let l: &Hash = children[i * 64..i * 64 + 32].try_into().unwrap();
                        let r: &Hash = children[i * 64 + 32..i * 64 + 64].try_into().unwrap();
                        let mut h = Sha256::new();
                        h.update(l);
                        h.update(r);
                        *out = h.finalize().into();
                    }
                }
            };
            if serial {
                for (outs, children) in write.chunks_mut(4).zip(read_bytes.chunks(256)) {
                    hash_quad(outs, children);
                }
            } else {
                write
                    .par_chunks_mut(4)
                    .zip(read_bytes.par_chunks(256))
                    .for_each(|(outs, children)| hash_quad(outs, children));
            }
        }
    }
}

/// Compute the Merkle root of `data` split into `num_leaves` equal-sized leaves.
///
/// Multi-threaded via rayon. `num_leaves` must be a power of two and divide
/// `data.len()`. Returns the 32-byte root. The intermediate tree is allocated
/// and dropped; if you need it for path opening, use [`merkle_tree`] instead.
pub fn merkle_root(data: &[u8], num_leaves: usize, kind: HashKind) -> Hash {
    let tree = merkle_tree(data, num_leaves, kind);
    tree[tree.len() - 1]
}

/// [`merkle_tree`] into caller-provided (typically pooled) tree storage.
/// `tree.len()` must be `2 * num_leaves - 1`; contents may be uninitialized
/// (every node is written before it is read, exactly as in [`merkle_tree`]).
/// Byte-identical output to [`merkle_tree`].
pub(crate) fn merkle_tree_into(
    mut tree: Vec<Hash>,
    data: &[u8],
    num_leaves: usize,
    kind: HashKind,
) -> Vec<Hash> {
    assert!(num_leaves.is_power_of_two() && num_leaves > 0);
    assert_eq!(data.len() % num_leaves, 0);
    assert_eq!(tree.len(), 2 * num_leaves - 1);
    let leaf_size = data.len() / num_leaves;
    hash_leaves(data, leaf_size, &mut tree[..num_leaves], kind);
    merkle_tree_from_prehashed_leaves(tree, num_leaves, kind)
}

/// [`merkle_tree_into`] built as `2^sub_log`-leaf subtrees: each queue claim
/// hashes one aligned leaf run and every internal level above it up to the
/// subtree root, then the few levels above the subtree roots finish serially.
/// One parallel region (instead of one per wide level plus the leaf pass), no
/// cross-claim dependencies, and every node is produced by the same batched
/// BLAKE3 kernel as the level-by-level builder, so the flat tree is
/// byte-identical. Falls back to [`merkle_tree_into`] for every shape it does
/// not cover (non-BLAKE3, non-batchable leaf sizes, `sub_log` out of range).
pub(crate) fn merkle_tree_into_subtrees(
    tree: Vec<Hash>,
    data: &[u8],
    num_leaves: usize,
    kind: HashKind,
    sub_log: usize,
) -> Vec<Hash> {
    merkle_tree_into_subtrees_impl(tree, data, num_leaves, kind, sub_log, SubtreeMode::Hetero)
}

pub(crate) fn merkle_tree_into_subtrees_serial(
    tree: Vec<Hash>,
    data: &[u8],
    num_leaves: usize,
    kind: HashKind,
    sub_log: usize,
) -> Vec<Hash> {
    merkle_tree_into_subtrees_drain(
        tree,
        data,
        num_leaves,
        kind,
        sub_log,
        crate::gpu_commit::subtree_drain_enabled(),
    )
}

/// The "serial" subtree build with its subtree loop either on the calling
/// thread alone (`drain = false`, the incumbent) or through the caller-first
/// chunk drain (`drain = true`, grind pack 3, `FLOCK_NO_SUBTREE_DRAIN`): the
/// caller starts on subtree 0 at once and pool threads claim the next
/// subtrees as they arrive. Every subtree is still built by exactly one
/// claimant with the same kernels into its own disjoint node ranges, and the
/// shared top is finished afterwards on the caller, so the tree is
/// byte-identical.
pub(crate) fn merkle_tree_into_subtrees_drain(
    tree: Vec<Hash>,
    data: &[u8],
    num_leaves: usize,
    kind: HashKind,
    sub_log: usize,
    drain: bool,
) -> Vec<Hash> {
    let mode = if drain { SubtreeMode::CallerFirst } else { SubtreeMode::Serial };
    merkle_tree_into_subtrees_impl(tree, data, num_leaves, kind, sub_log, mode)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SubtreeMode {
    /// P+E chunk queue.
    Hetero,
    /// One subtree after another on the calling thread.
    Serial,
    /// Caller-first chunk drain over the main pool.
    CallerFirst,
}

fn merkle_tree_into_subtrees_impl(
    mut tree: Vec<Hash>,
    data: &[u8],
    num_leaves: usize,
    kind: HashKind,
    sub_log: usize,
    mode: SubtreeMode,
) -> Vec<Hash> {
    assert!(num_leaves.is_power_of_two() && num_leaves > 0);
    assert_eq!(data.len() % num_leaves, 0);
    assert_eq!(tree.len(), 2 * num_leaves - 1);
    let leaf_size = data.len() / num_leaves;
    let log_n = num_leaves.trailing_zeros() as usize;
    if kind != HashKind::Blake3
        || !blake3_leaf_size_is_batchable(leaf_size)
        || sub_log == 0
        || sub_log >= log_n
    {
        return merkle_tree_into(tree, data, num_leaves, kind);
    }
    let sub_leaves = 1usize << sub_log;
    let n_sub = num_leaves >> sub_log;
    let base = crate::epool::SyncPtr(tree.as_mut_ptr());
    let build = |s: usize| {
        let leaf_start = s * sub_leaves;
        // SAFETY: claim `s` exclusively owns leaves `[leaf_start, +sub_leaves)`
        // and, at level `l`, nodes `[leaf_start >> l, +sub_leaves >> l)` of
        // that level; the reads at level `l` cover only this claim's level
        // `l - 1` range, written earlier by this same claim. Ranges of
        // distinct claims are pairwise disjoint and in bounds.
        unsafe {
            let leaves =
                core::slice::from_raw_parts_mut(base.ptr().add(leaf_start), sub_leaves);
            let batched = blake3_hash_many_leaves(
                &data[leaf_start * leaf_size..(leaf_start + sub_leaves) * leaf_size],
                leaf_size,
                leaves,
            );
            debug_assert!(batched);
            let mut read_level_start = 0usize;
            let mut read_level_len = num_leaves;
            let mut local_start = leaf_start;
            let mut local_len = sub_leaves;
            while local_len > 1 {
                let write_level_start = read_level_start + read_level_len;
                let read = core::slice::from_raw_parts(
                    base.ptr().add(read_level_start + local_start).cast::<u8>(),
                    local_len * 32,
                );
                let write = core::slice::from_raw_parts_mut(
                    base.ptr().add(write_level_start + (local_start >> 1)),
                    local_len >> 1,
                );
                blake3_hash_many_parents(read, write);
                read_level_start = write_level_start;
                read_level_len >>= 1;
                local_start >>= 1;
                local_len >>= 1;
            }
        }
    };
    // Same P+E chunk queue as the level-by-level leaf/parent passes: the
    // efficiency cores carry a real share of the hashing (a main-pool-only
    // split measured ~1.7x slower at 2^16 leaves on the M4).
    match mode {
        SubtreeMode::Serial => {
            for s in 0..n_sub {
                build(s);
            }
        }
        SubtreeMode::CallerFirst => crate::epool::run_caller_first_chunks(n_sub, &build),
        SubtreeMode::Hetero => crate::epool::run_hetero_chunks(n_sub, build),
    }
    merkle_tree_from_prehashed_level(tree, num_leaves, kind, sub_log)
}

/// Compute the full Merkle tree (flat layout, see module docs) for `data`
/// split into `num_leaves` equal-sized leaves, hashed under `kind`.
pub fn merkle_tree(data: &[u8], num_leaves: usize, kind: HashKind) -> Vec<Hash> {
    assert!(
        num_leaves.is_power_of_two() && num_leaves > 0,
        "num_leaves must be power of 2"
    );
    assert_eq!(
        data.len() % num_leaves,
        0,
        "data length must be a multiple of num_leaves"
    );

    let leaf_size = data.len() / num_leaves;
    let total_nodes = 2 * num_leaves - 1;
    // Uninit alloc — every node is written exactly once before being read:
    // leaves at step 1, then each internal level reads the level below (which
    // was just written) and writes itself.
    let mut tree: Vec<Hash> = crate::alloc_uninit_vec(total_nodes);

    // 1. Leaves — fully parallel, SIMD-batched across leaves where possible.
    hash_leaves(data, leaf_size, &mut tree[..num_leaves], kind);

    merkle_tree_from_prehashed_leaves(tree, num_leaves, kind)
}

/// Complete a flat tree whose first `num_leaves` slots already contain leaf
/// hashes. The vector must have the normal `2*num_leaves-1` allocation; every
/// remaining slot is written level-by-level before it is read.
pub(crate) fn merkle_tree_from_prehashed_leaves(
    tree: Vec<Hash>,
    num_leaves: usize,
    kind: HashKind,
) -> Vec<Hash> {
    merkle_tree_from_prehashed_level(tree, num_leaves, kind, 0)
}

/// Complete a flat tree whose leaf level and the first
/// `prehashed_parent_levels` internal levels are already initialized.
///
/// The ranked NTT pipeline builds aligned local subtrees while their leaves
/// are cache-hot, then calls this helper to finish only the small shared top.
pub(crate) fn merkle_tree_from_prehashed_level(
    mut tree: Vec<Hash>,
    num_leaves: usize,
    kind: HashKind,
    prehashed_parent_levels: usize,
) -> Vec<Hash> {
    assert!(num_leaves.is_power_of_two() && num_leaves > 0);
    assert_eq!(tree.len(), 2 * num_leaves - 1);
    assert!(prehashed_parent_levels <= num_leaves.trailing_zeros() as usize);

    // Internal levels — parallel within a level, sequential across levels.
    let mut read_start = 0usize;
    let mut read_len = num_leaves;
    for _ in 0..prehashed_parent_levels {
        read_start += read_len;
        read_len >>= 1;
    }
    while read_len > 1 {
        let next_len = read_len >> 1;
        // Split the buffer at the end of the current level so we get two
        // non-overlapping mutable slices: `read` (input) and `write` (output).
        let (read, rest) = tree[read_start..].split_at_mut(read_len);
        let write = &mut rest[..next_len];

        hash_pairs_level(read, write, kind);

        read_start += read_len;
        read_len = next_len;
    }

    tree
}

/// Sequential (single-threaded) version of [`merkle_tree`]. Used for
/// benchmark comparison and as the test oracle.
pub fn merkle_tree_sequential(data: &[u8], num_leaves: usize, kind: HashKind) -> Vec<Hash> {
    assert!(num_leaves.is_power_of_two() && num_leaves > 0);
    assert_eq!(data.len() % num_leaves, 0);

    let leaf_size = data.len() / num_leaves;
    let total_nodes = 2 * num_leaves - 1;
    let mut tree: Vec<Hash> = crate::alloc_uninit_vec(total_nodes);

    for (i, leaf) in data.chunks(leaf_size).enumerate() {
        tree[i] = hash_leaf(leaf, kind);
    }
    let mut read_start = 0usize;
    let mut read_len = num_leaves;
    while read_len > 1 {
        let next_len = read_len >> 1;
        for i in 0..next_len {
            let left = tree[read_start + 2 * i];
            let right = tree[read_start + 2 * i + 1];
            tree[read_start + read_len + i] = hash_pair(&left, &right, kind);
        }
        read_start += read_len;
        read_len = next_len;
    }
    tree
}

// ---------------------------------------------------------------------------
// Merkle path opening and verification.
// ---------------------------------------------------------------------------

/// Build an opening proof for leaf `index`: the sibling hashes from the leaf
/// level up to (but not including) the root.
///
/// `tree` must be the flat tree produced by [`merkle_tree`] or
/// [`merkle_tree_sequential`] for `num_leaves` leaves. The returned vector has
/// length `log2(num_leaves)`.
///
/// Verify with [`verify_merkle_proof`].
pub fn merkle_proof(tree: &[Hash], num_leaves: usize, index: usize) -> Vec<Hash> {
    assert!(num_leaves.is_power_of_two() && num_leaves > 0);
    assert!(index < num_leaves);
    assert_eq!(tree.len(), 2 * num_leaves - 1);

    let log_n = num_leaves.trailing_zeros() as usize;
    let mut proof = Vec::with_capacity(log_n);

    let mut level_start = 0usize;
    let mut level_len = num_leaves;
    let mut idx = index;
    while level_len > 1 {
        let sibling_idx = idx ^ 1;
        proof.push(tree[level_start + sibling_idx]);
        level_start += level_len;
        level_len >>= 1;
        idx >>= 1;
    }
    proof
}

/// Verify a Merkle opening: recomputes the root from `leaf_hash`, the path,
/// and the leaf index. Returns true iff the recomputed root matches `root`.
pub fn verify_merkle_proof(
    root: &Hash,
    leaf_hash: &Hash,
    index: usize,
    proof: &[Hash],
    kind: HashKind,
) -> bool {
    let mut acc = *leaf_hash;
    let mut idx = index;
    for sibling in proof {
        // If idx is even, our node is the LEFT child; sibling is on the RIGHT.
        let (left, right) = if idx & 1 == 0 {
            (acc, *sibling)
        } else {
            (*sibling, acc)
        };
        acc = hash_pair(&left, &right, kind);
        idx >>= 1;
    }
    &acc == root
}

// ---------------------------------------------------------------------------
// Multi-proof (Octopus / batched opening): one shared proof for multiple leaf
// positions, deduplicating siblings that lie on multiple paths.
// ---------------------------------------------------------------------------

/// Kill switch for the reserved multi-proof output (`FLOCK_NO_MP_PROOF_RESERVE`,
/// any value: the output vector grows by reallocation, as before). Read once per
/// process.
pub const ENV_NO_MP_PROOF_RESERVE: &str = "FLOCK_NO_MP_PROOF_RESERVE";

fn mp_proof_reserve_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os(ENV_NO_MP_PROOF_RESERVE).is_none());
    *ON
}

/// Build a Merkle multi-proof for `positions`. Returns the sibling hashes
/// needed to verify ALL positions against the root, in the canonical
/// bottom-up sorted-by-position traversal order.
///
/// `positions` need not be sorted or unique; the function sorts + dedupes
/// internally. For `q` queries in a tree of depth `d`, the output is at
/// most `q · d` hashes (matching `q` independent paths) and typically much
/// smaller (siblings shared across multiple paths are emitted once).
///
/// Verify with [`verify_merkle_multi_proof`].
pub fn merkle_multi_proof(tree: &[Hash], num_leaves: usize, positions: &[usize]) -> Vec<Hash> {
    assert!(num_leaves.is_power_of_two() && num_leaves > 0);
    assert_eq!(tree.len(), 2 * num_leaves - 1);

    if positions.is_empty() || num_leaves == 1 {
        return Vec::new();
    }

    let mut active: Vec<usize> = positions.to_vec();
    active.sort_unstable();
    active.dedup();
    multi_proof_from_active(tree, num_leaves, active)
}

/// [`merkle_multi_proof`] for positions that are already strictly ascending
/// (sorted and unique), as the opening's query sampler returns them. The
/// general entry's sort and dedup leave such a list unchanged, so the same
/// traversal on the same list emits the same hashes.
pub fn merkle_multi_proof_sorted(
    tree: &[Hash],
    num_leaves: usize,
    sorted_unique_positions: &[usize],
) -> Vec<Hash> {
    assert!(num_leaves.is_power_of_two() && num_leaves > 0);
    assert_eq!(tree.len(), 2 * num_leaves - 1);

    if sorted_unique_positions.is_empty() || num_leaves == 1 {
        return Vec::new();
    }
    debug_assert!(sorted_unique_positions.windows(2).all(|w| w[0] < w[1]));
    multi_proof_from_active(tree, num_leaves, sorted_unique_positions.to_vec())
}

/// Kill switch for the frontier-capped multi-proof (`FLOCK_NO_MP_FRONTIER_CAP`,
/// any value, keeps the record's `q · d` reservation and its second frontier
/// buffer). Read once per process.
pub const ENV_NO_MP_FRONTIER_CAP: &str = "FLOCK_NO_MP_FRONTIER_CAP";

fn mp_frontier_cap_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os(ENV_NO_MP_FRONTIER_CAP).is_none());
    *ON
}

/// Upper bound on the number of sibling hashes a multi-proof of `q`
/// sorted-unique positions in a depth-`d` tree emits.
///
/// With `a_l` active nodes at level `l` (`a_0 = q`, `a_d = 1`), level `l`
/// emits `2·a_(l+1) − a_l` siblings, so the total telescopes to
/// `2 − q + Σ_{l=1..d−1} a_l`, and `a_l ≤ min(q, 2^(d−l))`. The sum is formed
/// first and `q` subtracted with saturation, so no negative intermediate is
/// ever represented. `d = 0` or `q = 0` emit nothing.
fn multi_proof_sibling_bound(q: usize, d: usize) -> usize {
    if q == 0 || d == 0 {
        return 0;
    }
    let mut s = 2usize;
    for l in 1..d {
        let width = if d - l >= usize::BITS as usize { usize::MAX } else { 1usize << (d - l) };
        s += q.min(width);
    }
    s.saturating_sub(q)
}

/// Bottom-up traversal shared by both entries; `active` is sorted-unique.
fn multi_proof_from_active(tree: &[Hash], num_leaves: usize, mut active: Vec<usize>) -> Vec<Hash> {
    debug_assert!(active.iter().all(|&p| p < num_leaves));
    let depth = num_leaves.trailing_zeros() as usize;
    let frontier_cap = mp_frontier_cap_enabled();

    // Each active leaf emits at most one sibling per level (`q · d` above), so
    // this is a true upper bound; capacity never changes the pushed sequence.
    // With the frontier cap the reservation is the exact-count bound of
    // [`multi_proof_sibling_bound`] instead (never below the final length).
    let cap = if !mp_proof_reserve_enabled() {
        0
    } else if frontier_cap {
        multi_proof_sibling_bound(active.len(), depth)
    } else {
        active.len() * depth
    };
    let mut proof = Vec::with_capacity(cap);
    let mut level_start = 0usize;
    let mut level_len = num_leaves;

    if frontier_cap {
        // In-place frontier: the parent list is written over the child list.
        // Write index `w` never passes read index `i` (each step reads at
        // least one entry and writes exactly one), so every entry is read
        // before it can be overwritten. Same parents in the same order.
        while level_len > 1 {
            let n = active.len();
            let mut i = 0;
            let mut w = 0;
            while i < n {
                let p = active[i];
                if i + 1 < n && active[i + 1] == (p ^ 1) {
                    i += 2;
                } else {
                    proof.push(tree[level_start + (p ^ 1)]);
                    i += 1;
                }
                active[w] = p >> 1;
                w += 1;
            }
            active.truncate(w);
            level_start += level_len;
            level_len >>= 1;
        }
        debug_assert!(proof.len() <= cap || cap == 0);
        return proof;
    }

    let mut next = Vec::with_capacity(active.len());

    while level_len > 1 {
        next.clear();
        let mut i = 0;
        while i < active.len() {
            let p = active[i];
            let sib_active = i + 1 < active.len() && active[i + 1] == (p ^ 1);
            if sib_active {
                // Both children active — no sibling hash needed; both fold into
                // the same parent.
                i += 2;
            } else {
                // Sibling not in active set; emit it.
                proof.push(tree[level_start + (p ^ 1)]);
                i += 1;
            }
            next.push(p >> 1);
        }
        // `next` is sorted-unique by construction: the input was sorted-unique;
        // consecutive sibling pairs (handled above) collapse to one; otherwise
        // p >> 1 preserves strict ordering.
        core::mem::swap(&mut active, &mut next);
        level_start += level_len;
        level_len >>= 1;
    }

    proof
}

/// Verify a Merkle multi-proof produced by [`merkle_multi_proof`].
///
/// `sorted_unique_positions` and `leaf_hashes` must be aligned and sorted:
/// `leaf_hashes[i]` is the hash of the leaf at `sorted_unique_positions[i]`,
/// and the position list is strictly ascending. Returns true iff the
/// reconstructed root equals `root` and the proof is consumed exactly.
pub fn verify_merkle_multi_proof(
    root: &Hash,
    num_leaves: usize,
    sorted_unique_positions: &[usize],
    leaf_hashes: &[Hash],
    proof: &[Hash],
    kind: HashKind,
) -> bool {
    if !num_leaves.is_power_of_two() || num_leaves == 0 {
        return false;
    }
    if sorted_unique_positions.len() != leaf_hashes.len() {
        return false;
    }
    if sorted_unique_positions.is_empty() {
        // Vacuous; nothing to verify. Treat as "ok" iff the proof is empty.
        return proof.is_empty();
    }
    // Verify the position list is sorted strictly ascending + in range.
    for (i, &p) in sorted_unique_positions.iter().enumerate() {
        if p >= num_leaves {
            return false;
        }
        if i > 0 && sorted_unique_positions[i - 1] >= p {
            return false;
        }
    }
    // Edge case: 1-leaf tree, no proof needed.
    if num_leaves == 1 {
        return proof.is_empty() && leaf_hashes[0] == *root;
    }

    let mut active: Vec<(usize, Hash)> = sorted_unique_positions
        .iter()
        .copied()
        .zip(leaf_hashes.iter().copied())
        .collect();
    let mut proof_iter = proof.iter().copied();
    let mut level_len = num_leaves;

    while level_len > 1 {
        let mut next = Vec::with_capacity(active.len());
        let mut i = 0;
        while i < active.len() {
            let (p, h) = active[i];
            let sib_active = i + 1 < active.len() && active[i + 1].0 == (p ^ 1);
            let (left, right) = if sib_active {
                let (_, h_sib) = active[i + 1];
                // Sorted strictly ascending → active[i+1].0 = p + 1 (= p ^ 1
                // since p is even when p ^ 1 = p + 1). So p is LEFT child.
                debug_assert_eq!(p & 1, 0);
                i += 2;
                (h, h_sib)
            } else {
                let sib = match proof_iter.next() {
                    Some(s) => s,
                    None => return false,
                };
                i += 1;
                if p & 1 == 0 { (h, sib) } else { (sib, h) }
            };
            next.push((p >> 1, hash_pair(&left, &right, kind)));
        }
        active = next;
        level_len >>= 1;
    }

    // After the loop, `active` has exactly one element (the root). Reject
    // any leftover proof bytes.
    if proof_iter.next().is_some() {
        return false;
    }
    active.len() == 1 && active[0].1 == *root
}

