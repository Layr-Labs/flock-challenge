//! Eight-leaf BLAKE3 chunk kernel for Apple AArch64.
//!
//! Upstream BLAKE3's NEON `hash_many` hashes four 1 KiB chunks through all
//! sixteen dependent compression blocks before starting the next four. The
//! generated kernel below keeps two independent four-lane states in flight
//! and rotates between them after every BLAKE3 round. This exposes enough
//! independent add/xor/rotate chains to fill Apple P-core execution slots
//! while fitting substantially more of the compression state in registers.
//!
//! The assembly is compiler-generated from the same BLAKE3 1.8.5 NEON
//! primitives linked by this crate, with `-O3 -mcpu=apple-m3`. It fixes the
//! exact Merkle-leaf contract used here: eight contiguous 1024-byte unkeyed
//! chunks, counter zero, `CHUNK_START | CHUNK_END`, 32 output bytes each.

use core::arch::aarch64::*;

core::arch::global_asm!(include_str!("blake3_neon8_macos.S"), options(raw));

unsafe extern "C" {
    fn flock_blake3_hash8_neon_1024(data: *const u8, out: *mut u8, groups: usize);
}

/// Kill switch: `FLOCK_NO_BLAKE3_HYBRID=1` restores the pure-NEON BLAKE3 kernels
/// (`blake3_neon8_macos.S` for 1 KiB leaves, 16-way `round4` for 128 B leaves & 64 B parents).
#[inline]
fn blake3_hybrid_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_BLAKE3_HYBRID").as_deref() != Some(std::ffi::OsStr::new("1")))
}

/// Hash as many complete groups of 1 KiB leaves as fit in `out`.
///
/// With hybrid NEON+scalar enabled (default), processes 10 leaves per iteration
/// (`8` NEON via 2×4-lane + `2` independent scalar integer lanes interleaved
/// across half-rounds to fill the idle integer ALU pipes on Apple P & E cores),
/// followed by 8-leaf / 4-leaf / 1-leaf tails so all `out.len()` leaves are hashed.
#[inline]
pub(super) fn hash_complete_groups(data: &[u8], out: &mut [[u8; 32]]) -> usize {
    debug_assert_eq!(data.len(), out.len() * 1024);
    if out.is_empty() {
        return 0;
    }
    if blake3_hybrid_enabled() {
        return hash_leaf1024_hybrid(data, out);
    }
    let groups = out.len() / 8;
    if groups == 0 {
        return 0;
    }

    // SAFETY: each group consumes exactly 8 * 1024 initialized bytes and
    // writes exactly 8 * 32 bytes. `groups` is floor(out.len() / 8), and
    // the debug assertion records the data/output correspondence established
    // by the Merkle caller. The kernel is compiled only for Apple AArch64,
    // where NEON is mandatory.
    unsafe {
        flock_blake3_hash8_neon_1024(data.as_ptr(), out.as_mut_ptr().cast(), groups);
    }
    groups * 8
}

const IV: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];

const MSG_SCHEDULE: [[u8; 16]; 7] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8],
    [3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1],
    [10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6],
    [12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4],
    [9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7],
    [11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13],
];

// Leaf byte offsets are computed at compile time; parent words retain their indices.
const LEAF_MSG_SCHEDULE: [[u8; 16]; 7] = {
    let mut offsets = MSG_SCHEDULE;
    let mut row = 0;
    while row < 7 {
        let mut word = 0;
        while word < 16 {
            offsets[row][word] *= 16;
            word += 1;
        }
        row += 1;
    }
    offsets
};

#[inline(always)]
unsafe fn rotate16(x: uint32x4_t) -> uint32x4_t {
    unsafe { vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x))) }
}

#[inline(always)]
unsafe fn rotate12(x: uint32x4_t) -> uint32x4_t {
    unsafe { vsriq_n_u32(vshlq_n_u32::<20>(x), x, 12) }
}

#[inline(always)]
unsafe fn rotate8(x: uint32x4_t) -> uint32x4_t {
    const ROTATE: [u8; 16] = [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12];
    unsafe {
        let table = vld1q_u8(ROTATE.as_ptr());
        vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(x), table))
    }
}

#[inline(always)]
unsafe fn rotate7(x: uint32x4_t) -> uint32x4_t {
    unsafe { vsriq_n_u32(vshlq_n_u32::<25>(x), x, 7) }
}

#[inline(always)]
unsafe fn transpose4(vecs: &mut [uint32x4_t; 4]) {
    unsafe {
        let rows01 = vtrnq_u32(vecs[0], vecs[1]);
        let rows23 = vtrnq_u32(vecs[2], vecs[3]);
        vecs[0] = vcombine_u32(vget_low_u32(rows01.0), vget_low_u32(rows23.0));
        vecs[1] = vcombine_u32(vget_low_u32(rows01.1), vget_low_u32(rows23.1));
        vecs[2] = vcombine_u32(vget_high_u32(rows01.0), vget_high_u32(rows23.0));
        vecs[3] = vcombine_u32(vget_high_u32(rows01.1), vget_high_u32(rows23.1));
    }
}

#[inline(always)]
unsafe fn transpose_parent4(base: *const u8, out: &mut [uint32x4_t; 16]) {
    unsafe {
        for word_vec in 0..4 {
            let word_offset = word_vec * 16;
            let mut rows = [
                vreinterpretq_u32_u8(vld1q_u8(base.add(word_offset))),
                vreinterpretq_u32_u8(vld1q_u8(base.add(64 + word_offset))),
                vreinterpretq_u32_u8(vld1q_u8(base.add(128 + word_offset))),
                vreinterpretq_u32_u8(vld1q_u8(base.add(192 + word_offset))),
            ];
            transpose4(&mut rows);
            out[word_vec * 4..word_vec * 4 + 4].copy_from_slice(&rows);
        }
    }
}

#[inline(always)]
unsafe fn store_cv4(state: &mut [uint32x4_t; 16], out: *mut u8) {
    unsafe {
        let mut low = [
            veorq_u32(state[0], state[8]),
            veorq_u32(state[1], state[9]),
            veorq_u32(state[2], state[10]),
            veorq_u32(state[3], state[11]),
        ];
        let mut high = [
            veorq_u32(state[4], state[12]),
            veorq_u32(state[5], state[13]),
            veorq_u32(state[6], state[14]),
            veorq_u32(state[7], state[15]),
        ];
        transpose4(&mut low);
        transpose4(&mut high);
        vst1q_u8(out, vreinterpretq_u8_u32(low[0]));
        vst1q_u8(out.add(16), vreinterpretq_u8_u32(high[0]));
        vst1q_u8(out.add(32), vreinterpretq_u8_u32(low[1]));
        vst1q_u8(out.add(48), vreinterpretq_u8_u32(high[1]));
        vst1q_u8(out.add(64), vreinterpretq_u8_u32(low[2]));
        vst1q_u8(out.add(80), vreinterpretq_u8_u32(high[2]));
        vst1q_u8(out.add(96), vreinterpretq_u8_u32(low[3]));
        vst1q_u8(out.add(112), vreinterpretq_u8_u32(high[3]));
    }
}

#[inline(always)]
unsafe fn round4<const BYTE_OFFSETS: bool>(
    v0: &mut [uint32x4_t; 16],
    v1: &mut [uint32x4_t; 16],
    v2: &mut [uint32x4_t; 16],
    v3: &mut [uint32x4_t; 16],
    m0: &[uint32x4_t; 16],
    m1: &[uint32x4_t; 16],
    m2: &[uint32x4_t; 16],
    m3: &[uint32x4_t; 16],
    schedule: &[u8; 16],
) {
    macro_rules! message {
        ($m:ident, $index:ident) => {
            if BYTE_OFFSETS {
                $m.as_ptr().byte_add($index).read()
            } else {
                *$m.get_unchecked($index)
            }
        };
    }
    macro_rules! g4 {
        ($a:literal, $b:literal, $c:literal, $d:literal, $x:expr, $y:expr) => {{
            let x = $x as usize;
            let y = $y as usize;
            unsafe {
                v0[$a] = vaddq_u32(vaddq_u32(v0[$a], v0[$b]), message!(m0, x));
                v1[$a] = vaddq_u32(vaddq_u32(v1[$a], v1[$b]), message!(m1, x));
                v2[$a] = vaddq_u32(vaddq_u32(v2[$a], v2[$b]), message!(m2, x));
                v3[$a] = vaddq_u32(vaddq_u32(v3[$a], v3[$b]), message!(m3, x));
                v0[$d] = rotate16(veorq_u32(v0[$d], v0[$a]));
                v1[$d] = rotate16(veorq_u32(v1[$d], v1[$a]));
                v2[$d] = rotate16(veorq_u32(v2[$d], v2[$a]));
                v3[$d] = rotate16(veorq_u32(v3[$d], v3[$a]));
                v0[$c] = vaddq_u32(v0[$c], v0[$d]);
                v1[$c] = vaddq_u32(v1[$c], v1[$d]);
                v2[$c] = vaddq_u32(v2[$c], v2[$d]);
                v3[$c] = vaddq_u32(v3[$c], v3[$d]);
                v0[$b] = rotate12(veorq_u32(v0[$b], v0[$c]));
                v1[$b] = rotate12(veorq_u32(v1[$b], v1[$c]));
                v2[$b] = rotate12(veorq_u32(v2[$b], v2[$c]));
                v3[$b] = rotate12(veorq_u32(v3[$b], v3[$c]));
                v0[$a] = vaddq_u32(vaddq_u32(v0[$a], v0[$b]), message!(m0, y));
                v1[$a] = vaddq_u32(vaddq_u32(v1[$a], v1[$b]), message!(m1, y));
                v2[$a] = vaddq_u32(vaddq_u32(v2[$a], v2[$b]), message!(m2, y));
                v3[$a] = vaddq_u32(vaddq_u32(v3[$a], v3[$b]), message!(m3, y));
                v0[$d] = rotate8(veorq_u32(v0[$d], v0[$a]));
                v1[$d] = rotate8(veorq_u32(v1[$d], v1[$a]));
                v2[$d] = rotate8(veorq_u32(v2[$d], v2[$a]));
                v3[$d] = rotate8(veorq_u32(v3[$d], v3[$a]));
                v0[$c] = vaddq_u32(v0[$c], v0[$d]);
                v1[$c] = vaddq_u32(v1[$c], v1[$d]);
                v2[$c] = vaddq_u32(v2[$c], v2[$d]);
                v3[$c] = vaddq_u32(v3[$c], v3[$d]);
                v0[$b] = rotate7(veorq_u32(v0[$b], v0[$c]));
                v1[$b] = rotate7(veorq_u32(v1[$b], v1[$c]));
                v2[$b] = rotate7(veorq_u32(v2[$b], v2[$c]));
                v3[$b] = rotate7(veorq_u32(v3[$b], v3[$c]));
            }
        }};
    }

    g4!(0, 4, 8, 12, schedule[0], schedule[1]);
    g4!(1, 5, 9, 13, schedule[2], schedule[3]);
    g4!(2, 6, 10, 14, schedule[4], schedule[5]);
    g4!(3, 7, 11, 15, schedule[6], schedule[7]);
    g4!(0, 5, 10, 15, schedule[8], schedule[9]);
    g4!(1, 6, 11, 12, schedule[10], schedule[11]);
    g4!(2, 7, 8, 13, schedule[12], schedule[13]);
    g4!(3, 4, 9, 14, schedule[14], schedule[15]);
}


/// Hash complete groups of sixteen contiguous 64-byte BLAKE3 parent blocks.
///
/// This intrinsic path is Apple-only through the parent module's cfg. Tails
/// remain on upstream `hash_many`, so arbitrary Rayon partitions are safe.
#[inline]
pub(super) fn hash_complete_parent_groups(data: &[u8], out: &mut [[u8; 32]]) -> usize {
    hash_complete_groups_flags(data, out, 4)
}

/// Sixteen-way PoW grind blocks: 64-byte single-chunk pre-images with
/// `CHUNK_START | CHUNK_END | ROOT` (11) instead of the Merkle `PARENT`
/// flag (4) — the same layout, IV, counter-zero, and 32-byte output
/// contract as [`hash_complete_parent_groups`], so each output agrees with
/// `blake3::hash` on the same 64-byte pre-image.
pub(crate) fn hash_complete_pow_groups(data: &[u8], out: &mut [[u8; 32]]) -> usize {
    hash_complete_groups_flags(data, out, 11)
}

// ---------------------------------------------------------------------------
// Register-resident PoW grind kernel.
//
// The PoW pre-image is one 64-byte single-chunk block whose message words are
//   m[0..8]  = the grind's 32-byte transcript state digest — FIXED for the
//              entire grind (hundreds of thousands of attempts),
//   m[8..10] = the u64 nonce, the ONLY thing that varies per attempt,
//   m[10..16]= zero padding.
// The generic sixteen-way kernel above treats every block as arbitrary bytes:
// it materializes each 64-byte pre-image in memory, loads and transposes all
// 16 message words per lane, runs all 112 message adds, and stores + transposes
// the full 32-byte digest, which a scalar loop then re-reads to test the
// leading-zero predicate. For the grind shape almost all of that is invariant:
//
//   * The 8 digest words are broadcast once per scan and stay in registers —
//     no pre-image buffers, no loads, no transposes.
//   * Round 1's column half uses only m[0..8] (fixed) and its diagonal G's on
//     rows (1,6,11,12), (2,7,8,13), (3,4,9,14) use only m[10..16] (zero), so
//     the whole first round except the single nonce-fed G at (0,5,10,15) is
//     precomputed scalar, once per grind.
//   * The 6 zero message words elide 6 of 16 message adds in every later round.
//   * The grind only needs the PREDICATE "hash has >= bits leading zeros", and
//     for bits <= 32 that lives entirely in output word 0 = v[0] ^ v[8]. No
//     digest is stored; the last round computes only what feeds words 0 and 8
//     (its (1,6,11,12) and (3,4,9,14) diagonal G's are dropped, the other two
//     diagonal G's are truncated to the ops on their dependency chains).
//
// Everything is bit-exact against `blake3::hash` of the 64-byte pre-image —
// `grind_reg_scan_matches_generic` in `challenger.rs` holds the two paths
// together, and the smallest-nonce selection rule is untouched (the scan
// returns the smallest in-range match, exactly like `blake3_pow_scan`).
// ---------------------------------------------------------------------------

const POW_FLAGS: u32 = 11; // CHUNK_START | CHUNK_END | ROOT

/// Fixed, nonce-independent part of the PoW compression for one grind.
struct PowFixed {
    /// Digest message words `m[0..8]`.
    dw: [u32; 8],
    /// State after round 1's column half plus its three nonce-independent
    /// diagonal G's. Entries 0, 5, 10, 15 hold the PRE-diagonal (column-half)
    /// values — the per-attempt nonce G at (0,5,10,15) starts from them.
    c: [u32; 16],
    /// `c[0] + c[5]`, the nonce G's first add, folded ahead of time.
    p05: u32,
}

/// Scalar BLAKE3 G, for the once-per-grind fixed-round precompute.
#[inline]
fn g_scalar(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx);
    s[d] = (s[d] ^ s[a]).rotate_right(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(12);
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(my);
    s[d] = (s[d] ^ s[a]).rotate_right(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(7);
}

fn pow_fixed(state_digest: &[u8; 32]) -> PowFixed {
    let mut dw = [0u32; 8];
    for (i, w) in dw.iter_mut().enumerate() {
        *w = u32::from_le_bytes(state_digest[4 * i..4 * i + 4].try_into().unwrap());
    }
    let mut s = [
        IV[0], IV[1], IV[2], IV[3], IV[4], IV[5], IV[6], IV[7], // h
        IV[0], IV[1], IV[2], IV[3], // iv
        0, 0,  // counter (always 0: single chunk)
        64, // block length
        POW_FLAGS,
    ];
    // Round 1 column half: messages m[0..8] = digest words, all fixed.
    g_scalar(&mut s, 0, 4, 8, 12, dw[0], dw[1]);
    g_scalar(&mut s, 1, 5, 9, 13, dw[2], dw[3]);
    g_scalar(&mut s, 2, 6, 10, 14, dw[4], dw[5]);
    g_scalar(&mut s, 3, 7, 11, 15, dw[6], dw[7]);
    let p05 = s[0].wrapping_add(s[5]);
    // Round 1 diagonal half, minus the nonce G at (0,5,10,15): the other
    // three G's take m[10..16] = 0 and touch disjoint word sets, so they are
    // fixed and leave (0,5,10,15) at their column-half values.
    g_scalar(&mut s, 1, 6, 11, 12, 0, 0);
    g_scalar(&mut s, 2, 7, 8, 13, 0, 0);
    g_scalar(&mut s, 3, 4, 9, 14, 0, 0);
    PowFixed { dw, c: s, p05 }
}

/// Leading-zero predicate mask over output word 0 (little-endian byte order),
/// valid for `1 <= bits <= 32`: `word0 & mask == 0` iff the 32-byte hash has
/// at least `bits` leading zero bits (matching `has_leading_zero_bits`).
fn word0_mask(bits: u32) -> u32 {
    debug_assert!((1..=32).contains(&bits));
    let full_bytes = bits / 8;
    let extra = bits % 8;
    let mut mask: u32 = 0;
    for i in 0..full_bytes {
        mask |= 0xFF << (8 * i);
    }
    if extra > 0 {
        mask |= ((0xFFu32 << (8 - extra)) & 0xFF) << (8 * full_bytes);
    }
    mask
}

/// Message operand for one three-state G: absent (zero word), shared across
/// all lanes (digest word broadcast), or per-state (nonce lanes). Always
/// passed as a literal variant from an `#[inline(always)]` caller, so the
/// match folds away at compile time — no runtime branches in the kernel.
#[derive(Clone, Copy)]
enum Msg3 {
    Z,
    S(uint32x4_t),
    P([uint32x4_t; 3]),
}

macro_rules! madd3 {
    ($v0:ident, $v1:ident, $v2:ident, $a:tt, $m:expr) => {
        match $m {
            Msg3::Z => {}
            Msg3::S(m) => {
                $v0[$a] = vaddq_u32($v0[$a], m);
                $v1[$a] = vaddq_u32($v1[$a], m);
                $v2[$a] = vaddq_u32($v2[$a], m);
            }
            Msg3::P(ms) => {
                $v0[$a] = vaddq_u32($v0[$a], ms[0]);
                $v1[$a] = vaddq_u32($v1[$a], ms[1]);
                $v2[$a] = vaddq_u32($v2[$a], ms[2]);
            }
        }
    };
}

/// One G over three four-lane states with zero-elided message adds.
#[inline(always)]
unsafe fn g3s(
    v0: &mut [uint32x4_t; 16],
    v1: &mut [uint32x4_t; 16],
    v2: &mut [uint32x4_t; 16],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    mx: Msg3,
    my: Msg3,
) {
    unsafe {
        v0[a] = vaddq_u32(v0[a], v0[b]);
        v1[a] = vaddq_u32(v1[a], v1[b]);
        v2[a] = vaddq_u32(v2[a], v2[b]);
        madd3!(v0, v1, v2, a, mx);
        v0[d] = rotate16(veorq_u32(v0[d], v0[a]));
        v1[d] = rotate16(veorq_u32(v1[d], v1[a]));
        v2[d] = rotate16(veorq_u32(v2[d], v2[a]));
        v0[c] = vaddq_u32(v0[c], v0[d]);
        v1[c] = vaddq_u32(v1[c], v1[d]);
        v2[c] = vaddq_u32(v2[c], v2[d]);
        v0[b] = rotate12(veorq_u32(v0[b], v0[c]));
        v1[b] = rotate12(veorq_u32(v1[b], v1[c]));
        v2[b] = rotate12(veorq_u32(v2[b], v2[c]));
        v0[a] = vaddq_u32(v0[a], v0[b]);
        v1[a] = vaddq_u32(v1[a], v1[b]);
        v2[a] = vaddq_u32(v2[a], v2[b]);
        madd3!(v0, v1, v2, a, my);
        v0[d] = rotate8(veorq_u32(v0[d], v0[a]));
        v1[d] = rotate8(veorq_u32(v1[d], v1[a]));
        v2[d] = rotate8(veorq_u32(v2[d], v2[a]));
        v0[c] = vaddq_u32(v0[c], v0[d]);
        v1[c] = vaddq_u32(v1[c], v1[d]);
        v2[c] = vaddq_u32(v2[c], v2[d]);
        v0[b] = rotate7(veorq_u32(v0[b], v0[c]));
        v1[b] = rotate7(veorq_u32(v1[b], v1[c]));
        v2[b] = rotate7(veorq_u32(v2[b], v2[c]));
    }
}

/// Truncated G whose only live output is `v[a]` (last round, feeding output
/// word 0): everything after the second `a` add is dead.
#[inline(always)]
unsafe fn g3s_a_only(
    v0: &mut [uint32x4_t; 16],
    v1: &mut [uint32x4_t; 16],
    v2: &mut [uint32x4_t; 16],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    mx: Msg3,
    my: Msg3,
) {
    unsafe {
        v0[a] = vaddq_u32(v0[a], v0[b]);
        v1[a] = vaddq_u32(v1[a], v1[b]);
        v2[a] = vaddq_u32(v2[a], v2[b]);
        madd3!(v0, v1, v2, a, mx);
        v0[d] = rotate16(veorq_u32(v0[d], v0[a]));
        v1[d] = rotate16(veorq_u32(v1[d], v1[a]));
        v2[d] = rotate16(veorq_u32(v2[d], v2[a]));
        v0[c] = vaddq_u32(v0[c], v0[d]);
        v1[c] = vaddq_u32(v1[c], v1[d]);
        v2[c] = vaddq_u32(v2[c], v2[d]);
        v0[b] = rotate12(veorq_u32(v0[b], v0[c]));
        v1[b] = rotate12(veorq_u32(v1[b], v1[c]));
        v2[b] = rotate12(veorq_u32(v2[b], v2[c]));
        v0[a] = vaddq_u32(v0[a], v0[b]);
        v1[a] = vaddq_u32(v1[a], v1[b]);
        v2[a] = vaddq_u32(v2[a], v2[b]);
        madd3!(v0, v1, v2, a, my);
    }
}

/// Truncated G whose only live output is `v[c]` (last round, feeding output
/// word 8): only the final `b` rotate is dead.
#[inline(always)]
unsafe fn g3s_c_only(
    v0: &mut [uint32x4_t; 16],
    v1: &mut [uint32x4_t; 16],
    v2: &mut [uint32x4_t; 16],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    mx: Msg3,
    my: Msg3,
) {
    unsafe {
        v0[a] = vaddq_u32(v0[a], v0[b]);
        v1[a] = vaddq_u32(v1[a], v1[b]);
        v2[a] = vaddq_u32(v2[a], v2[b]);
        madd3!(v0, v1, v2, a, mx);
        v0[d] = rotate16(veorq_u32(v0[d], v0[a]));
        v1[d] = rotate16(veorq_u32(v1[d], v1[a]));
        v2[d] = rotate16(veorq_u32(v2[d], v2[a]));
        v0[c] = vaddq_u32(v0[c], v0[d]);
        v1[c] = vaddq_u32(v1[c], v1[d]);
        v2[c] = vaddq_u32(v2[c], v2[d]);
        v0[b] = rotate12(veorq_u32(v0[b], v0[c]));
        v1[b] = rotate12(veorq_u32(v1[b], v1[c]));
        v2[b] = rotate12(veorq_u32(v2[b], v2[c]));
        v0[a] = vaddq_u32(v0[a], v0[b]);
        v1[a] = vaddq_u32(v1[a], v1[b]);
        v2[a] = vaddq_u32(v2[a], v2[b]);
        madd3!(v0, v1, v2, a, my);
        v0[d] = rotate8(veorq_u32(v0[d], v0[a]));
        v1[d] = rotate8(veorq_u32(v1[d], v1[a]));
        v2[d] = rotate8(veorq_u32(v2[d], v2[a]));
        v0[c] = vaddq_u32(v0[c], v0[d]);
        v1[c] = vaddq_u32(v1[c], v1[d]);
        v2[c] = vaddq_u32(v2[c], v2[d]);
    }
}

/// Kill switch: `FLOCK_NO_GRIND_HYBRID=1` restores the pure-NEON 12-way PoW
/// scan (`pow_scan_reg_inner`) without interleaved scalar integer lanes.
#[inline]
fn grind_hybrid_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("FLOCK_NO_GRIND_HYBRID").as_deref() != Some(std::ffi::OsStr::new("1"))
    })
}

/// Scalar BLAKE3 PoW G for `u32` nonces (`M < 8` = `dw[M]`, `M == 8` = `n`, `M == 9` = zero).
#[inline(always)]
fn g_pow_scalar<const MX: usize, const MY: usize>(
    s: &mut [u32; 16],
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    dw: &[u32; 8],
    n: u32,
) {
    let mut va = s[a].wrapping_add(s[b]);
    if MX < 8 {
        va = va.wrapping_add(dw[MX]);
    } else if MX == 8 {
        va = va.wrapping_add(n);
    }
    let vd = (s[d] ^ va).rotate_right(16);
    let vc = s[c].wrapping_add(vd);
    let vb = (s[b] ^ vc).rotate_right(12);
    let mut va = va.wrapping_add(vb);
    if MY < 8 {
        va = va.wrapping_add(dw[MY]);
    } else if MY == 8 {
        va = va.wrapping_add(n);
    }
    let vd = (vd ^ va).rotate_right(8);
    let vc = vc.wrapping_add(vd);
    let vb = (vb ^ vc).rotate_right(7);
    s[a] = va;
    s[b] = vb;
    s[c] = vc;
    s[d] = vd;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn shalf_pow_u32<
    const A0: usize, const B0: usize, const C0: usize, const D0: usize,
    const A1: usize, const B1: usize, const C1: usize, const D1: usize,
    const A2: usize, const B2: usize, const C2: usize, const D2: usize,
    const A3: usize, const B3: usize, const C3: usize, const D3: usize,
    const X0: usize, const Y0: usize, const X1: usize, const Y1: usize,
    const X2: usize, const Y2: usize, const X3: usize, const Y3: usize,
>(
    s: &mut [u32; 16],
    dw: &[u32; 8],
    n: u32,
) {
    g_pow_scalar::<X0, Y0>(s, A0, B0, C0, D0, dw, n);
    g_pow_scalar::<X1, Y1>(s, A1, B1, C1, D1, dw, n);
    g_pow_scalar::<X2, Y2>(s, A2, B2, C2, D2, dw, n);
    g_pow_scalar::<X3, Y3>(s, A3, B3, C3, D3, dw, n);
}

#[inline(always)]
fn pow_s_init_r1(fx: &PowFixed, n: u32) -> [u32; 16] {
    let mut s = fx.c;
    let mut a = fx.p05.wrapping_add(n);
    let mut d = (s[15] ^ a).rotate_right(16);
    let mut c = s[10].wrapping_add(d);
    let mut b = (s[5] ^ c).rotate_right(12);
    a = a.wrapping_add(b);
    d = (d ^ a).rotate_right(8);
    c = c.wrapping_add(d);
    b = (b ^ c).rotate_right(7);
    s[0] = a;
    s[5] = b;
    s[10] = c;
    s[15] = d;
    s
}

/// Truncated round-7 diagonal half for scalar PoW (`u32` nonce): returns
/// output word 0 = `s[0] ^ s[8]`.
#[inline(always)]
fn pow_s_r7_trunc(s: &[u32; 16], dw: &[u32; 8]) -> u32 {
    // a_only(0, 5, 10, 15, Z, Z)
    let mut a0 = s[0].wrapping_add(s[5]);
    let d0 = (s[15] ^ a0).rotate_right(16);
    let c0 = s[10].wrapping_add(d0);
    let b0 = (s[5] ^ c0).rotate_right(12);
    a0 = a0.wrapping_add(b0);
    // c_only(2, 7, 8, 13, 3, 4)
    let mut a2 = s[2].wrapping_add(s[7]).wrapping_add(dw[3]);
    let mut d2 = (s[13] ^ a2).rotate_right(16);
    let mut c2 = s[8].wrapping_add(d2);
    let b2 = (s[7] ^ c2).rotate_right(12);
    a2 = a2.wrapping_add(b2).wrapping_add(dw[4]);
    d2 = (d2 ^ a2).rotate_right(8);
    c2 = c2.wrapping_add(d2);
    a0 ^ c2
}

/// 15-way hybrid NEON+scalar PoW scan (`12` NEON lanes + `3` sequential scalar
/// integer lanes interleaved across the 12 NEON half-rounds) for `u32` nonces.
/// Keeps the 12-way NEON pipe saturated while filling the 6 idle Apple P-core
/// (4 E-core) integer ALU pipes with 3 scalar nonces (`+25%` hashes/core),
/// and elides zero `n_hi` (`n9`) additions across all 15 lanes.
#[inline(never)]
unsafe fn pow_scan_reg_12n3s_u32(
    fx: &PowFixed,
    start: u64,
    len: u64,
    mask: u32,
) -> Option<u64> {
    const Z: usize = 9;
    const N: usize = 8;
    unsafe {
        let dv: [uint32x4_t; 8] = core::array::from_fn(|j| vdupq_n_u32(fx.dw[j]));
        let cb: [uint32x4_t; 16] = core::array::from_fn(|i| vdupq_n_u32(fx.c[i]));
        let p05 = vdupq_n_u32(fx.p05);
        let maskv = vdupq_n_u32(mask);
        let step15 = vdupq_n_u32(15);
        let dw = &fx.dw;

        let end = start + len;
        let mut base = start;
        let b0 = base as u32;
        let init0: [u32; 4] = [b0, b0.wrapping_add(1), b0.wrapping_add(2), b0.wrapping_add(3)];
        let init1: [u32; 4] = [
            b0.wrapping_add(4),
            b0.wrapping_add(5),
            b0.wrapping_add(6),
            b0.wrapping_add(7),
        ];
        let init2: [u32; 4] = [
            b0.wrapping_add(8),
            b0.wrapping_add(9),
            b0.wrapping_add(10),
            b0.wrapping_add(11),
        ];
        let mut n8 = [
            vld1q_u32(init0.as_ptr()),
            vld1q_u32(init1.as_ptr()),
            vld1q_u32(init2.as_ptr()),
        ];

        macro_rules! s_col {
            ($s:expr, $n:expr, $x0:expr, $y0:expr, $x1:expr, $y1:expr, $x2:expr, $y2:expr, $x3:expr, $y3:expr) => {
                shalf_pow_u32::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, $x0,$y0, $x1,$y1, $x2,$y2, $x3,$y3>($s, dw, $n)
            };
        }
        macro_rules! s_diag {
            ($s:expr, $n:expr, $x0:expr, $y0:expr, $x1:expr, $y1:expr, $x2:expr, $y2:expr, $x3:expr, $y3:expr) => {
                shalf_pow_u32::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, $x0,$y0, $x1,$y1, $x2,$y2, $x3,$y3>($s, dw, $n)
            };
        }

        while base + 15 <= end {
            #[cfg(feature = "hash-count")]
            crate::challenger::fs_count::POW_SHA256
                .fetch_add(15, std::sync::atomic::Ordering::Relaxed);

            // Round 1: nonce G(0, 5, 10, 15) with n_hi == 0.
            let mut v0 = cb;
            let mut v1 = cb;
            let mut v2 = cb;
            for (k, v) in [&mut v0, &mut v1, &mut v2].into_iter().enumerate() {
                let mut a = vaddq_u32(p05, n8[k]);
                let mut d = rotate16(veorq_u32(cb[15], a));
                let mut c = vaddq_u32(cb[10], d);
                let mut b = rotate12(veorq_u32(cb[5], c));
                a = vaddq_u32(a, b);
                d = rotate8(veorq_u32(d, a));
                c = vaddq_u32(c, d);
                b = rotate7(veorq_u32(b, c));
                v[0] = a;
                v[5] = b;
                v[10] = c;
                v[15] = d;
            }
            let (v0, v1, v2) = (&mut v0, &mut v1, &mut v2);

            // ---- Scalar lane A (nonce = base + 12) interleaved across NEON R2..R3 ----
            let na = (base as u32).wrapping_add(12);
            let mut s = pow_s_init_r1(fx, na);
            // NEON R2 col + Scalar A R2 col, R2 diag, R3 col
            g3s(v0, v1, v2, 0, 4, 8, 12, Msg3::S(dv[2]), Msg3::S(dv[6]));
            s_col!(&mut s, na, 2, 6, 3, Z, 7, 0, 4, Z);
            hybrid_fence(&mut v0[0], &mut s[0]);
            g3s(v0, v1, v2, 1, 5, 9, 13, Msg3::S(dv[3]), Msg3::Z);
            s_diag!(&mut s, na, 1, Z, Z, 5, Z, Z, Z, N);
            hybrid_fence(&mut v1[1], &mut s[1]);
            g3s(v0, v1, v2, 2, 6, 10, 14, Msg3::S(dv[7]), Msg3::S(dv[0]));
            s_col!(&mut s, na, 3, 4, Z, Z, Z, 2, 7, Z);
            hybrid_fence(&mut v2[2], &mut s[2]);
            g3s(v0, v1, v2, 3, 7, 11, 15, Msg3::S(dv[4]), Msg3::Z);
            // NEON R2 diag + Scalar A R3 diag, R4 col, R4 diag
            g3s(v0, v1, v2, 0, 5, 10, 15, Msg3::S(dv[1]), Msg3::Z);
            s_diag!(&mut s, na, 6, 5, Z, 0, Z, Z, N, 1);
            hybrid_fence(&mut v0[0], &mut s[0]);
            g3s(v0, v1, v2, 1, 6, 11, 12, Msg3::Z, Msg3::S(dv[5]));
            s_col!(&mut s, na, Z, 7, Z, Z, Z, 3, Z, Z);
            hybrid_fence(&mut v1[1], &mut s[1]);
            g3s(v0, v1, v2, 2, 7, 8, 13, Msg3::Z, Msg3::Z);
            s_diag!(&mut s, na, 4, 0, Z, 2, 5, N, 1, 6);
            hybrid_fence(&mut v2[2], &mut s[2]);
            g3s(v0, v1, v2, 3, 4, 9, 14, Msg3::Z, Msg3::P(n8));
            // NEON R3 col + Scalar A R5 col, R5 diag, R6 col
            g3s(v0, v1, v2, 0, 4, 8, 12, Msg3::S(dv[3]), Msg3::S(dv[4]));
            s_col!(&mut s, na, Z, Z, Z, Z, Z, Z, Z, N);
            hybrid_fence(&mut v0[0], &mut s[0]);
            g3s(v0, v1, v2, 1, 5, 9, 13, Msg3::Z, Msg3::Z);
            s_diag!(&mut s, na, 7, 2, 5, 3, 0, 1, 6, 4);
            hybrid_fence(&mut v1[1], &mut s[1]);
            g3s(v0, v1, v2, 2, 6, 10, 14, Msg3::Z, Msg3::S(dv[2]));
            s_col!(&mut s, na, Z, Z, Z, 5, N, Z, Z, 1);
            hybrid_fence(&mut v2[2], &mut s[2]);
            g3s(v0, v1, v2, 3, 7, 11, 15, Msg3::S(dv[7]), Msg3::Z);
            // NEON R3 diag + Scalar A R6 diag, R7 col, R7 trunc
            g3s(v0, v1, v2, 0, 5, 10, 15, Msg3::S(dv[6]), Msg3::S(dv[5]));
            s_diag!(&mut s, na, Z, 3, 0, Z, 2, 6, 4, 7);
            hybrid_fence(&mut v0[0], &mut s[0]);
            g3s(v0, v1, v2, 1, 6, 11, 12, Msg3::Z, Msg3::S(dv[0]));
            s_col!(&mut s, na, Z, Z, 5, 0, 1, Z, N, 6);
            hybrid_fence(&mut v1[1], &mut s[1]);
            g3s(v0, v1, v2, 2, 7, 8, 13, Msg3::Z, Msg3::Z);
            let mut ta = pow_s_r7_trunc(&s, dw) & mask;
            hybrid_fence(&mut v2[2], &mut ta);
            g3s(v0, v1, v2, 3, 4, 9, 14, Msg3::P(n8), Msg3::S(dv[1]));

            // ---- Scalar lane B (nonce = base + 13) interleaved across NEON R4..R5 ----
            let nb = na.wrapping_add(1);
            s = pow_s_init_r1(fx, nb);
            // NEON R4 col + Scalar B R2 col, R2 diag, R3 col
            g3s(v0, v1, v2, 0, 4, 8, 12, Msg3::Z, Msg3::S(dv[7]));
            s_col!(&mut s, nb, 2, 6, 3, Z, 7, 0, 4, Z);
            hybrid_fence(&mut v0[0], &mut s[0]);
            g3s(v0, v1, v2, 1, 5, 9, 13, Msg3::Z, Msg3::Z);
            s_diag!(&mut s, nb, 1, Z, Z, 5, Z, Z, Z, N);
            hybrid_fence(&mut v1[1], &mut s[1]);
            g3s(v0, v1, v2, 2, 6, 10, 14, Msg3::Z, Msg3::S(dv[3]));
            s_col!(&mut s, nb, 3, 4, Z, Z, Z, 2, 7, Z);
            hybrid_fence(&mut v2[2], &mut s[2]);
            g3s(v0, v1, v2, 3, 7, 11, 15, Msg3::Z, Msg3::Z);
            // NEON R4 diag + Scalar B R3 diag, R4 col, R4 diag
            g3s(v0, v1, v2, 0, 5, 10, 15, Msg3::S(dv[4]), Msg3::S(dv[0]));
            s_diag!(&mut s, nb, 6, 5, Z, 0, Z, Z, N, 1);
            hybrid_fence(&mut v0[0], &mut s[0]);
            g3s(v0, v1, v2, 1, 6, 11, 12, Msg3::Z, Msg3::S(dv[2]));
            s_col!(&mut s, nb, Z, 7, Z, Z, Z, 3, Z, Z);
            hybrid_fence(&mut v1[1], &mut s[1]);
            g3s(v0, v1, v2, 2, 7, 8, 13, Msg3::S(dv[5]), Msg3::P(n8));
            s_diag!(&mut s, nb, 4, 0, Z, 2, 5, N, 1, 6);
            hybrid_fence(&mut v2[2], &mut s[2]);
            g3s(v0, v1, v2, 3, 4, 9, 14, Msg3::S(dv[1]), Msg3::S(dv[6]));
            // NEON R5 col + Scalar B R5 col, R5 diag, R6 col
            g3s(v0, v1, v2, 0, 4, 8, 12, Msg3::Z, Msg3::Z);
            s_col!(&mut s, nb, Z, Z, Z, Z, Z, Z, Z, N);
            hybrid_fence(&mut v0[0], &mut s[0]);
            g3s(v0, v1, v2, 1, 5, 9, 13, Msg3::Z, Msg3::Z);
            s_diag!(&mut s, nb, 7, 2, 5, 3, 0, 1, 6, 4);
            hybrid_fence(&mut v1[1], &mut s[1]);
            g3s(v0, v1, v2, 2, 6, 10, 14, Msg3::Z, Msg3::Z);
            s_col!(&mut s, nb, Z, Z, Z, 5, N, Z, Z, 1);
            hybrid_fence(&mut v2[2], &mut s[2]);
            g3s(v0, v1, v2, 3, 7, 11, 15, Msg3::Z, Msg3::P(n8));
            // NEON R5 diag + Scalar B R6 diag, R7 col, R7 trunc
            g3s(v0, v1, v2, 0, 5, 10, 15, Msg3::S(dv[7]), Msg3::S(dv[2]));
            s_diag!(&mut s, nb, Z, 3, 0, Z, 2, 6, 4, 7);
            hybrid_fence(&mut v0[0], &mut s[0]);
            g3s(v0, v1, v2, 1, 6, 11, 12, Msg3::S(dv[5]), Msg3::S(dv[3]));
            s_col!(&mut s, nb, Z, Z, 5, 0, 1, Z, N, 6);
            hybrid_fence(&mut v1[1], &mut s[1]);
            g3s(v0, v1, v2, 2, 7, 8, 13, Msg3::S(dv[0]), Msg3::S(dv[1]));
            let mut tb = pow_s_r7_trunc(&s, dw) & mask;
            hybrid_fence(&mut v2[2], &mut tb);
            g3s(v0, v1, v2, 3, 4, 9, 14, Msg3::S(dv[6]), Msg3::S(dv[4]));

            // ---- Scalar lane C (nonce = base + 14) interleaved across NEON R6..R7 ----
            let nc = nb.wrapping_add(1);
            s = pow_s_init_r1(fx, nc);
            // NEON R6 col + Scalar C R2 col, R2 diag, R3 col
            g3s(v0, v1, v2, 0, 4, 8, 12, Msg3::Z, Msg3::Z);
            s_col!(&mut s, nc, 2, 6, 3, Z, 7, 0, 4, Z);
            hybrid_fence(&mut v0[0], &mut s[0]);
            g3s(v0, v1, v2, 1, 5, 9, 13, Msg3::Z, Msg3::S(dv[5]));
            s_diag!(&mut s, nc, 1, Z, Z, 5, Z, Z, Z, N);
            hybrid_fence(&mut v1[1], &mut s[1]);
            g3s(v0, v1, v2, 2, 6, 10, 14, Msg3::P(n8), Msg3::Z);
            s_col!(&mut s, nc, 3, 4, Z, Z, Z, 2, 7, Z);
            hybrid_fence(&mut v2[2], &mut s[2]);
            g3s(v0, v1, v2, 3, 7, 11, 15, Msg3::Z, Msg3::S(dv[1]));
            // NEON R6 diag + Scalar C R3 diag, R4 col, R4 diag
            g3s(v0, v1, v2, 0, 5, 10, 15, Msg3::Z, Msg3::S(dv[3]));
            s_diag!(&mut s, nc, 6, 5, Z, 0, Z, Z, N, 1);
            hybrid_fence(&mut v0[0], &mut s[0]);
            g3s(v0, v1, v2, 1, 6, 11, 12, Msg3::S(dv[0]), Msg3::Z);
            s_col!(&mut s, nc, Z, 7, Z, Z, Z, 3, Z, Z);
            hybrid_fence(&mut v1[1], &mut s[1]);
            g3s(v0, v1, v2, 2, 7, 8, 13, Msg3::S(dv[2]), Msg3::S(dv[6]));
            s_diag!(&mut s, nc, 4, 0, Z, 2, 5, N, 1, 6);
            hybrid_fence(&mut v2[2], &mut s[2]);
            g3s(v0, v1, v2, 3, 4, 9, 14, Msg3::S(dv[4]), Msg3::S(dv[7]));
            // NEON R7 col + Scalar C R5 col, R5 diag, R6 col
            g3s(v0, v1, v2, 0, 4, 8, 12, Msg3::Z, Msg3::Z);
            s_col!(&mut s, nc, Z, Z, Z, Z, Z, Z, Z, N);
            hybrid_fence(&mut v0[0], &mut s[0]);
            g3s(v0, v1, v2, 1, 5, 9, 13, Msg3::S(dv[5]), Msg3::S(dv[0]));
            s_diag!(&mut s, nc, 7, 2, 5, 3, 0, 1, 6, 4);
            hybrid_fence(&mut v1[1], &mut s[1]);
            g3s(v0, v1, v2, 2, 6, 10, 14, Msg3::S(dv[1]), Msg3::Z);
            s_col!(&mut s, nc, Z, Z, Z, 5, N, Z, Z, 1);
            hybrid_fence(&mut v2[2], &mut s[2]);
            g3s(v0, v1, v2, 3, 7, 11, 15, Msg3::P(n8), Msg3::S(dv[6]));
            // NEON R7 diag trunc + Scalar C R6 diag, R7 col, R7 trunc
            g3s_a_only(v0, v1, v2, 0, 5, 10, 15, Msg3::Z, Msg3::Z);
            s_diag!(&mut s, nc, Z, 3, 0, Z, 2, 6, 4, 7);
            hybrid_fence(&mut v0[0], &mut s[0]);
            g3s_c_only(v0, v1, v2, 2, 7, 8, 13, Msg3::S(dv[3]), Msg3::S(dv[4]));
            s_col!(&mut s, nc, Z, Z, 5, 0, 1, Z, N, 6);
            let mut tc = pow_s_r7_trunc(&s, dw) & mask;
            hybrid_fence(&mut v2[8], &mut tc);

            let t0 = vandq_u32(veorq_u32(v0[0], v0[8]), maskv);
            let t1 = vandq_u32(veorq_u32(v1[0], v1[8]), maskv);
            let t2 = vandq_u32(veorq_u32(v2[0], v2[8]), maskv);
            if vminvq_u32(vminq_u32(vminq_u32(t0, t1), t2)) == 0
                || ta == 0
                || tb == 0
                || tc == 0
            {
                let mut words = [0u32; 12];
                vst1q_u32(words[0..4].as_mut_ptr(), t0);
                vst1q_u32(words[4..8].as_mut_ptr(), t1);
                vst1q_u32(words[8..12].as_mut_ptr(), t2);
                for (i, w) in words.iter().enumerate() {
                    if *w == 0 {
                        return Some(base + i as u64);
                    }
                }
                if ta == 0 {
                    return Some(base + 12);
                }
                if tb == 0 {
                    return Some(base + 13);
                }
                return Some(base + 14);
            }
            n8[0] = vaddq_u32(n8[0], step15);
            n8[1] = vaddq_u32(n8[1], step15);
            n8[2] = vaddq_u32(n8[2], step15);
            base += 15;
        }
        // Tail (< 15 lanes): fast precomputed scalar check.
        while base < end {
            #[cfg(feature = "hash-count")]
            crate::challenger::fs_count::POW_SHA256
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let n = base as u32;
            let mut s = pow_s_init_r1(fx, n);
            s_col!(&mut s, n, 2, 6, 3, Z, 7, 0, 4, Z);
            s_diag!(&mut s, n, 1, Z, Z, 5, Z, Z, Z, N);
            s_col!(&mut s, n, 3, 4, Z, Z, Z, 2, 7, Z);
            s_diag!(&mut s, n, 6, 5, Z, 0, Z, Z, N, 1);
            s_col!(&mut s, n, Z, 7, Z, Z, Z, 3, Z, Z);
            s_diag!(&mut s, n, 4, 0, Z, 2, 5, N, 1, 6);
            s_col!(&mut s, n, Z, Z, Z, Z, Z, Z, Z, N);
            s_diag!(&mut s, n, 7, 2, 5, 3, 0, 1, 6, 4);
            s_col!(&mut s, n, Z, Z, Z, 5, N, Z, Z, 1);
            s_diag!(&mut s, n, Z, 3, 0, Z, 2, 6, 4, 7);
            s_col!(&mut s, n, Z, Z, 5, 0, 1, Z, N, 6);
            if (pow_s_r7_trunc(&s, dw) & mask) == 0 {
                return Some(base);
            }
            base += 1;
        }
        None
    }
}

/// Smallest nonce in `start .. start + len` whose BLAKE3 PoW hash has `bits`
/// leading zero bits, or `None` — the register-resident specialization of
/// `blake3_pow_scan` for `1 <= bits <= 32`. Byte-exact against `blake3::hash`
/// of the 64-byte pre-image for every nonce.
pub(crate) fn pow_scan_reg(
    state_digest: &[u8; 32],
    start: u64,
    len: u64,
    bits: u32,
) -> Option<u64> {
    if len == 0 {
        return None;
    }
    debug_assert!((1..=32).contains(&bits));
    let fx = pow_fixed(state_digest);
    let mask = word0_mask(bits);
    if grind_hybrid_enabled()
        && start.checked_add(len).is_some_and(|e| e <= u32::MAX as u64)
    {
        return unsafe { pow_scan_reg_12n3s_u32(&fx, start, len, mask) };
    }
    unsafe { pow_scan_reg_inner(&fx, start, len, mask) }
}

unsafe fn pow_scan_reg_inner(fx: &PowFixed, start: u64, len: u64, mask: u32) -> Option<u64> {
    unsafe {
        // Broadcast the grind-invariant state once; these stay live across
        // every attempt in the scan.
        let dv: [uint32x4_t; 8] = core::array::from_fn(|j| vdupq_n_u32(fx.dw[j]));
        let cb: [uint32x4_t; 16] = core::array::from_fn(|i| vdupq_n_u32(fx.c[i]));
        let p05 = vdupq_n_u32(fx.p05);
        let maskv = vdupq_n_u32(mask);

        let end = start.saturating_add(len);
        let mut base = start;
        while base + 12 <= end {
            #[cfg(feature = "hash-count")]
            crate::challenger::fs_count::POW_SHA256
                .fetch_add(12, std::sync::atomic::Ordering::Relaxed);
            // Nonce lanes: scalar build handles the (astronomically rare)
            // 32-bit carry between lanes for free.
            let mut lo = [[0u32; 4]; 3];
            let mut hi = [[0u32; 4]; 3];
            for i in 0..12 {
                let n = base + i as u64;
                lo[i / 4][i % 4] = n as u32;
                hi[i / 4][i % 4] = (n >> 32) as u32;
            }
            let n8 = [
                vld1q_u32(lo[0].as_ptr()),
                vld1q_u32(lo[1].as_ptr()),
                vld1q_u32(lo[2].as_ptr()),
            ];
            let n9 = [
                vld1q_u32(hi[0].as_ptr()),
                vld1q_u32(hi[1].as_ptr()),
                vld1q_u32(hi[2].as_ptr()),
            ];

            // Round 1 = just the nonce G at (0,5,10,15), from precomputed
            // column-half inputs; all other words come in as constants.
            let mut v0 = cb;
            let mut v1 = cb;
            let mut v2 = cb;
            for (k, v) in [&mut v0, &mut v1, &mut v2].into_iter().enumerate() {
                let mut a = vaddq_u32(p05, n8[k]);
                let mut d = rotate16(veorq_u32(cb[15], a));
                let mut c = vaddq_u32(cb[10], d);
                let mut b = rotate12(veorq_u32(cb[5], c));
                a = vaddq_u32(vaddq_u32(a, b), n9[k]);
                d = rotate8(veorq_u32(d, a));
                c = vaddq_u32(c, d);
                b = rotate7(veorq_u32(b, c));
                v[0] = a;
                v[5] = b;
                v[10] = c;
                v[15] = d;
            }

            let (v0, v1, v2) = (&mut v0, &mut v1, &mut v2);
            // round 2 (schedule row 1)
            g3s(v0, v1, v2, 0, 4, 8, 12, Msg3::S(dv[2]), Msg3::S(dv[6]));
            g3s(v0, v1, v2, 1, 5, 9, 13, Msg3::S(dv[3]), Msg3::Z);
            g3s(v0, v1, v2, 2, 6, 10, 14, Msg3::S(dv[7]), Msg3::S(dv[0]));
            g3s(v0, v1, v2, 3, 7, 11, 15, Msg3::S(dv[4]), Msg3::Z);
            g3s(v0, v1, v2, 0, 5, 10, 15, Msg3::S(dv[1]), Msg3::Z);
            g3s(v0, v1, v2, 1, 6, 11, 12, Msg3::Z, Msg3::S(dv[5]));
            g3s(v0, v1, v2, 2, 7, 8, 13, Msg3::P(n9), Msg3::Z);
            g3s(v0, v1, v2, 3, 4, 9, 14, Msg3::Z, Msg3::P(n8));

            // round 3 (schedule row 2)
            g3s(v0, v1, v2, 0, 4, 8, 12, Msg3::S(dv[3]), Msg3::S(dv[4]));
            g3s(v0, v1, v2, 1, 5, 9, 13, Msg3::Z, Msg3::Z);
            g3s(v0, v1, v2, 2, 6, 10, 14, Msg3::Z, Msg3::S(dv[2]));
            g3s(v0, v1, v2, 3, 7, 11, 15, Msg3::S(dv[7]), Msg3::Z);
            g3s(v0, v1, v2, 0, 5, 10, 15, Msg3::S(dv[6]), Msg3::S(dv[5]));
            g3s(v0, v1, v2, 1, 6, 11, 12, Msg3::P(n9), Msg3::S(dv[0]));
            g3s(v0, v1, v2, 2, 7, 8, 13, Msg3::Z, Msg3::Z);
            g3s(v0, v1, v2, 3, 4, 9, 14, Msg3::P(n8), Msg3::S(dv[1]));

            // round 4 (schedule row 3)
            g3s(v0, v1, v2, 0, 4, 8, 12, Msg3::Z, Msg3::S(dv[7]));
            g3s(v0, v1, v2, 1, 5, 9, 13, Msg3::Z, Msg3::P(n9));
            g3s(v0, v1, v2, 2, 6, 10, 14, Msg3::Z, Msg3::S(dv[3]));
            g3s(v0, v1, v2, 3, 7, 11, 15, Msg3::Z, Msg3::Z);
            g3s(v0, v1, v2, 0, 5, 10, 15, Msg3::S(dv[4]), Msg3::S(dv[0]));
            g3s(v0, v1, v2, 1, 6, 11, 12, Msg3::Z, Msg3::S(dv[2]));
            g3s(v0, v1, v2, 2, 7, 8, 13, Msg3::S(dv[5]), Msg3::P(n8));
            g3s(v0, v1, v2, 3, 4, 9, 14, Msg3::S(dv[1]), Msg3::S(dv[6]));

            // round 5 (schedule row 4)
            g3s(v0, v1, v2, 0, 4, 8, 12, Msg3::Z, Msg3::Z);
            g3s(v0, v1, v2, 1, 5, 9, 13, Msg3::P(n9), Msg3::Z);
            g3s(v0, v1, v2, 2, 6, 10, 14, Msg3::Z, Msg3::Z);
            g3s(v0, v1, v2, 3, 7, 11, 15, Msg3::Z, Msg3::P(n8));
            g3s(v0, v1, v2, 0, 5, 10, 15, Msg3::S(dv[7]), Msg3::S(dv[2]));
            g3s(v0, v1, v2, 1, 6, 11, 12, Msg3::S(dv[5]), Msg3::S(dv[3]));
            g3s(v0, v1, v2, 2, 7, 8, 13, Msg3::S(dv[0]), Msg3::S(dv[1]));
            g3s(v0, v1, v2, 3, 4, 9, 14, Msg3::S(dv[6]), Msg3::S(dv[4]));

            // round 6 (schedule row 5)
            g3s(v0, v1, v2, 0, 4, 8, 12, Msg3::P(n9), Msg3::Z);
            g3s(v0, v1, v2, 1, 5, 9, 13, Msg3::Z, Msg3::S(dv[5]));
            g3s(v0, v1, v2, 2, 6, 10, 14, Msg3::P(n8), Msg3::Z);
            g3s(v0, v1, v2, 3, 7, 11, 15, Msg3::Z, Msg3::S(dv[1]));
            g3s(v0, v1, v2, 0, 5, 10, 15, Msg3::Z, Msg3::S(dv[3]));
            g3s(v0, v1, v2, 1, 6, 11, 12, Msg3::S(dv[0]), Msg3::Z);
            g3s(v0, v1, v2, 2, 7, 8, 13, Msg3::S(dv[2]), Msg3::S(dv[6]));
            g3s(v0, v1, v2, 3, 4, 9, 14, Msg3::S(dv[4]), Msg3::S(dv[7]));

            // round 7 (schedule row 6) — only output word 0 = v[0] ^ v[8] is
            // live. Column G's all feed the two diagonal G's kept below; the
            // diagonal G's at (1,6,11,12) and (3,4,9,14) touch neither word 0
            // nor word 8 and are dropped.
            g3s(v0, v1, v2, 0, 4, 8, 12, Msg3::Z, Msg3::Z);
            g3s(v0, v1, v2, 1, 5, 9, 13, Msg3::S(dv[5]), Msg3::S(dv[0]));
            g3s(v0, v1, v2, 2, 6, 10, 14, Msg3::S(dv[1]), Msg3::P(n9));
            g3s(v0, v1, v2, 3, 7, 11, 15, Msg3::P(n8), Msg3::S(dv[6]));
            g3s_a_only(v0, v1, v2, 0, 5, 10, 15, Msg3::Z, Msg3::Z);
            g3s_c_only(v0, v1, v2, 2, 7, 8, 13, Msg3::S(dv[3]), Msg3::S(dv[4]));

            // Predicate: any lane with (word0 & mask) == 0.
            let t0 = vandq_u32(veorq_u32(v0[0], v0[8]), maskv);
            let t1 = vandq_u32(veorq_u32(v1[0], v1[8]), maskv);
            let t2 = vandq_u32(veorq_u32(v2[0], v2[8]), maskv);
            if vminvq_u32(vminq_u32(vminq_u32(t0, t1), t2)) == 0 {
                // Rare path: recover the smallest matching lane in nonce order.
                let mut words = [0u32; 12];
                vst1q_u32(words[0..4].as_mut_ptr(), t0);
                vst1q_u32(words[4..8].as_mut_ptr(), t1);
                vst1q_u32(words[8..12].as_mut_ptr(), t2);
                for (i, w) in words.iter().enumerate() {
                    if *w == 0 {
                        return Some(base + i as u64);
                    }
                }
                unreachable!("vminvq said a lane matched");
            }
            base += 12;
        }
        // Tail (< 12 lanes): scalar, byte-exact by construction.
        while base < end {
            #[cfg(feature = "hash-count")]
            crate::challenger::fs_count::POW_SHA256
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut pre = [0u8; 64];
            for (i, w) in fx.dw.iter().enumerate() {
                pre[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
            }
            pre[32..40].copy_from_slice(&base.to_le_bytes());
            let h = blake3::hash(&pre);
            let w0 = u32::from_le_bytes(h.as_bytes()[..4].try_into().unwrap());
            if w0 & mask == 0 {
                return Some(base);
            }
            base += 1;
        }
        None
    }
}

/// Load four 64-byte message blocks spaced `stride` bytes apart and transpose
/// them into word-major lanes (lane `j` = block `j`), exactly as
/// [`transpose_parent4`] does for contiguous blocks.
#[inline(always)]
unsafe fn transpose_block4_strided(base: *const u8, stride: usize, out: &mut [uint32x4_t; 16]) {
    unsafe {
        for word_vec in 0..4 {
            let word_offset = word_vec * 16;
            let mut rows = [
                vreinterpretq_u32_u8(vld1q_u8(base.add(word_offset))),
                vreinterpretq_u32_u8(vld1q_u8(base.add(stride + word_offset))),
                vreinterpretq_u32_u8(vld1q_u8(base.add(2 * stride + word_offset))),
                vreinterpretq_u32_u8(vld1q_u8(base.add(3 * stride + word_offset))),
            ];
            transpose4(&mut rows);
            out[word_vec * 4..word_vec * 4 + 4].copy_from_slice(&rows);
        }
    }
}

/// Hash complete groups of sixteen contiguous 128-byte Merkle leaves: each
/// leaf is one two-block BLAKE3 chunk (counter zero, `CHUNK_START` on block
/// zero, `CHUNK_END` on block one, no `ROOT`), i.e. the same chaining value
/// upstream `hash_many::<128>` returns for the recursive-commit leaf shape.
/// Four independent four-lane states per round overlap arithmetic chains.
/// Returns the number of outputs written; the caller hashes the tail.
pub(super) fn hash_complete_leaf128_groups(data: &[u8], out: &mut [[u8; 32]]) -> usize {
    debug_assert_eq!(data.len(), out.len() * 128);
    if out.is_empty() {
        return 0;
    }
    if blake3_hybrid_enabled() {
        return hash_leaf128_hybrid(data, out);
    }
    let groups = out.len() / 16;
    if groups == 0 {
        return 0;
    }

    unsafe {
        let zero = vdupq_n_u32(0);
        let iv = [
            vdupq_n_u32(IV[0]),
            vdupq_n_u32(IV[1]),
            vdupq_n_u32(IV[2]),
            vdupq_n_u32(IV[3]),
            vdupq_n_u32(IV[4]),
            vdupq_n_u32(IV[5]),
            vdupq_n_u32(IV[6]),
            vdupq_n_u32(IV[7]),
        ];
        let block_len = vdupq_n_u32(64);
        let start_flags = vdupq_n_u32(1);
        let end_flags = vdupq_n_u32(2);
        let init0 = [
            iv[0], iv[1], iv[2], iv[3], iv[4], iv[5], iv[6], iv[7], iv[0], iv[1], iv[2], iv[3],
            zero, zero, block_len, start_flags,
        ];
        for group in 0..groups {
            let input = data.as_ptr().add(group * 16 * 128);
            let mut m0 = [zero; 16];
            let mut m1 = [zero; 16];
            let mut m2 = [zero; 16];
            let mut m3 = [zero; 16];

            // Block zero of each leaf (bytes 0..64), CHUNK_START.
            transpose_block4_strided(input, 128, &mut m0);
            transpose_block4_strided(input.add(4 * 128), 128, &mut m1);
            transpose_block4_strided(input.add(8 * 128), 128, &mut m2);
            transpose_block4_strided(input.add(12 * 128), 128, &mut m3);
            let mut v0 = init0;
            let mut v1 = init0;
            let mut v2 = init0;
            let mut v3 = init0;
            round4::<true>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &LEAF_MSG_SCHEDULE[0]);
            round4::<true>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &LEAF_MSG_SCHEDULE[1]);
            round4::<true>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &LEAF_MSG_SCHEDULE[2]);
            round4::<true>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &LEAF_MSG_SCHEDULE[3]);
            round4::<true>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &LEAF_MSG_SCHEDULE[4]);
            round4::<true>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &LEAF_MSG_SCHEDULE[5]);
            round4::<true>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &LEAF_MSG_SCHEDULE[6]);
            // Chaining value h' = v[0..8] ^ v[8..16], then block one with
            // CHUNK_END under that chaining value.
            let next = |v: &[uint32x4_t; 16]| -> [uint32x4_t; 16] {
                [
                    veorq_u32(v[0], v[8]),
                    veorq_u32(v[1], v[9]),
                    veorq_u32(v[2], v[10]),
                    veorq_u32(v[3], v[11]),
                    veorq_u32(v[4], v[12]),
                    veorq_u32(v[5], v[13]),
                    veorq_u32(v[6], v[14]),
                    veorq_u32(v[7], v[15]),
                    iv[0],
                    iv[1],
                    iv[2],
                    iv[3],
                    zero,
                    zero,
                    block_len,
                    end_flags,
                ]
            };
            v0 = next(&v0);
            v1 = next(&v1);
            v2 = next(&v2);
            v3 = next(&v3);
            transpose_block4_strided(input.add(64), 128, &mut m0);
            transpose_block4_strided(input.add(4 * 128 + 64), 128, &mut m1);
            transpose_block4_strided(input.add(8 * 128 + 64), 128, &mut m2);
            transpose_block4_strided(input.add(12 * 128 + 64), 128, &mut m3);
            round4::<true>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &LEAF_MSG_SCHEDULE[0]);
            round4::<true>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &LEAF_MSG_SCHEDULE[1]);
            round4::<true>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &LEAF_MSG_SCHEDULE[2]);
            round4::<true>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &LEAF_MSG_SCHEDULE[3]);
            round4::<true>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &LEAF_MSG_SCHEDULE[4]);
            round4::<true>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &LEAF_MSG_SCHEDULE[5]);
            round4::<true>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &LEAF_MSG_SCHEDULE[6]);

            let output = out.as_mut_ptr().cast::<u8>().add(group * 16 * 32);
            store_cv4(&mut v0, output);
            store_cv4(&mut v1, output.add(4 * 32));
            store_cv4(&mut v2, output.add(8 * 32));
            store_cv4(&mut v3, output.add(12 * 32));
        }
    }
    groups * 16
}

/// Shared driver: hash complete groups of sixteen contiguous 64-byte blocks
/// with the given BLAKE3 domain `flags`. Returns the number of outputs
/// written; the caller handles the tail through upstream `hash_many`.
fn hash_complete_groups_flags(data: &[u8], out: &mut [[u8; 32]], flags: u32) -> usize {
    debug_assert_eq!(data.len(), out.len() * 64);
    if out.is_empty() {
        return 0;
    }
    if blake3_hybrid_enabled() {
        return hash_block64_hybrid(data, out, flags);
    }
    let groups = out.len() / 16;
    if groups == 0 {
        return 0;
    }

    unsafe {
        let zero = vdupq_n_u32(0);
        let iv = [
            vdupq_n_u32(IV[0]),
            vdupq_n_u32(IV[1]),
            vdupq_n_u32(IV[2]),
            vdupq_n_u32(IV[3]),
            vdupq_n_u32(IV[4]),
            vdupq_n_u32(IV[5]),
            vdupq_n_u32(IV[6]),
            vdupq_n_u32(IV[7]),
        ];
        let init = [
            iv[0],
            iv[1],
            iv[2],
            iv[3],
            iv[4],
            iv[5],
            iv[6],
            iv[7],
            iv[0],
            iv[1],
            iv[2],
            iv[3],
            zero,
            zero,
            vdupq_n_u32(64),
            vdupq_n_u32(flags),
        ];
        for group in 0..groups {
            let input = data.as_ptr().add(group * 16 * 64);
            let mut m0 = [zero; 16];
            let mut m1 = [zero; 16];
            let mut m2 = [zero; 16];
            let mut m3 = [zero; 16];
            transpose_parent4(input, &mut m0);
            transpose_parent4(input.add(4 * 64), &mut m1);
            transpose_parent4(input.add(8 * 64), &mut m2);
            transpose_parent4(input.add(12 * 64), &mut m3);

            let mut v0 = init;
            let mut v1 = init;
            let mut v2 = init;
            let mut v3 = init;
            round4::<false>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &MSG_SCHEDULE[0]);
            round4::<false>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &MSG_SCHEDULE[1]);
            round4::<false>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &MSG_SCHEDULE[2]);
            round4::<false>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &MSG_SCHEDULE[3]);
            round4::<false>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &MSG_SCHEDULE[4]);
            round4::<false>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &MSG_SCHEDULE[5]);
            round4::<false>(&mut v0, &mut v1, &mut v2, &mut v3, &m0, &m1, &m2, &m3, &MSG_SCHEDULE[6]);

            let output = out.as_mut_ptr().cast::<u8>().add(group * 16 * 32);
            store_cv4(&mut v0, output);
            store_cv4(&mut v1, output.add(4 * 32));
            store_cv4(&mut v2, output.add(8 * 32));
            store_cv4(&mut v3, output.add(12 * 32));
        }
    }
    groups * 16
}

// ---------------------------------------------------------------------------
// Hybrid 8-NEON + 2-Scalar (10-way) BLAKE3 kernels for Apple Silicon.
//
// On Apple P-cores (4 NEON pipes, 6 int ALU pipes, 8/10-wide dispatch) and
// E-cores (2 NEON pipes, 4 int ALU pipes, 4-wide dispatch), pure NEON BLAKE3
// saturates the vector pipes while leaving the integer pipes ~99% idle.
// Interleaving two independent 1-lane scalar integer states (one live at a
// time -> 16 w-regs, zero GPR state spills) with two 4-lane NEON states
// (8 NEON + 2 scalar = 10 hashes/group) keeps both execution engines busy in
// the same OoO window via zero-instruction compiler scheduling fences.
// ---------------------------------------------------------------------------

const ROT8_TBL_BYTES: [u8; 16] = [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12];

#[inline(always)]
unsafe fn rotate8_tbl(x: uint32x4_t, tbl: uint8x16_t) -> uint32x4_t {
    unsafe { vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(x), tbl)) }
}

/// Zero-instruction compiler scheduling fence keeping NEON and scalar
/// half-rounds interleaved in the hardware ROB instead of separated by LLVM.
#[inline(always)]
unsafe fn hybrid_fence(nv: &mut uint32x4_t, sv: &mut u32) {
    unsafe {
        core::arch::asm!(
            "/* {0:v} {1:w} */",
            inout(vreg) *nv,
            inout(reg) *sv,
            options(nomem, nostack, preserves_flags),
        );
    }
}

#[inline(always)]
unsafe fn read_u32_le(base: *const u8, word_idx: usize) -> u32 {
    unsafe { core::ptr::read_unaligned(base.add(word_idx * 4).cast::<u32>()).to_le() }
}

#[inline(always)]
unsafe fn write_cv_scalar(cv: &[u32; 8], out: *mut u8) {
    unsafe {
        for i in 0..8 {
            core::ptr::write_unaligned(out.add(i * 4).cast::<u32>(), cv[i].to_le());
        }
    }
}

#[inline(always)]
unsafe fn store_cv4_arr(cv: &[uint32x4_t; 8], out: *mut u8) {
    unsafe {
        let mut low = [cv[0], cv[1], cv[2], cv[3]];
        let mut high = [cv[4], cv[5], cv[6], cv[7]];
        transpose4(&mut low);
        transpose4(&mut high);
        vst1q_u8(out, vreinterpretq_u8_u32(low[0]));
        vst1q_u8(out.add(16), vreinterpretq_u8_u32(high[0]));
        vst1q_u8(out.add(32), vreinterpretq_u8_u32(low[1]));
        vst1q_u8(out.add(48), vreinterpretq_u8_u32(high[1]));
        vst1q_u8(out.add(64), vreinterpretq_u8_u32(low[2]));
        vst1q_u8(out.add(80), vreinterpretq_u8_u32(high[2]));
        vst1q_u8(out.add(96), vreinterpretq_u8_u32(low[3]));
        vst1q_u8(out.add(112), vreinterpretq_u8_u32(high[3]));
    }
}

#[inline(always)]
unsafe fn shalf<
    const A0: usize, const B0: usize, const C0: usize, const D0: usize,
    const A1: usize, const B1: usize, const C1: usize, const D1: usize,
    const A2: usize, const B2: usize, const C2: usize, const D2: usize,
    const A3: usize, const B3: usize, const C3: usize, const D3: usize,
    const X0: usize, const Y0: usize, const X1: usize, const Y1: usize,
    const X2: usize, const Y2: usize, const X3: usize, const Y3: usize,
>(
    s: &mut [u32; 16],
    m: *const u8,
) {
    unsafe {
        s[A0] = s[A0].wrapping_add(s[B0]).wrapping_add(read_u32_le(m, X0));
        s[A1] = s[A1].wrapping_add(s[B1]).wrapping_add(read_u32_le(m, X1));
        s[A2] = s[A2].wrapping_add(s[B2]).wrapping_add(read_u32_le(m, X2));
        s[A3] = s[A3].wrapping_add(s[B3]).wrapping_add(read_u32_le(m, X3));
        s[D0] = (s[D0] ^ s[A0]).rotate_right(16);
        s[D1] = (s[D1] ^ s[A1]).rotate_right(16);
        s[D2] = (s[D2] ^ s[A2]).rotate_right(16);
        s[D3] = (s[D3] ^ s[A3]).rotate_right(16);
        s[C0] = s[C0].wrapping_add(s[D0]);
        s[C1] = s[C1].wrapping_add(s[D1]);
        s[C2] = s[C2].wrapping_add(s[D2]);
        s[C3] = s[C3].wrapping_add(s[D3]);
        s[B0] = (s[B0] ^ s[C0]).rotate_right(12);
        s[B1] = (s[B1] ^ s[C1]).rotate_right(12);
        s[B2] = (s[B2] ^ s[C2]).rotate_right(12);
        s[B3] = (s[B3] ^ s[C3]).rotate_right(12);
        s[A0] = s[A0].wrapping_add(s[B0]).wrapping_add(read_u32_le(m, Y0));
        s[A1] = s[A1].wrapping_add(s[B1]).wrapping_add(read_u32_le(m, Y1));
        s[A2] = s[A2].wrapping_add(s[B2]).wrapping_add(read_u32_le(m, Y2));
        s[A3] = s[A3].wrapping_add(s[B3]).wrapping_add(read_u32_le(m, Y3));
        s[D0] = (s[D0] ^ s[A0]).rotate_right(8);
        s[D1] = (s[D1] ^ s[A1]).rotate_right(8);
        s[D2] = (s[D2] ^ s[A2]).rotate_right(8);
        s[D3] = (s[D3] ^ s[A3]).rotate_right(8);
        s[C0] = s[C0].wrapping_add(s[D0]);
        s[C1] = s[C1].wrapping_add(s[D1]);
        s[C2] = s[C2].wrapping_add(s[D2]);
        s[C3] = s[C3].wrapping_add(s[D3]);
        s[B0] = (s[B0] ^ s[C0]).rotate_right(7);
        s[B1] = (s[B1] ^ s[C1]).rotate_right(7);
        s[B2] = (s[B2] ^ s[C2]).rotate_right(7);
        s[B3] = (s[B3] ^ s[C3]).rotate_right(7);
    }
}

#[inline(always)]
unsafe fn nhalf<
    const A0: usize, const B0: usize, const C0: usize, const D0: usize,
    const A1: usize, const B1: usize, const C1: usize, const D1: usize,
    const A2: usize, const B2: usize, const C2: usize, const D2: usize,
    const A3: usize, const B3: usize, const C3: usize, const D3: usize,
    const X0: usize, const Y0: usize, const X1: usize, const Y1: usize,
    const X2: usize, const Y2: usize, const X3: usize, const Y3: usize,
>(
    v: &mut [uint32x4_t; 16],
    m: &[uint32x4_t; 16],
    tbl: uint8x16_t,
) {
    unsafe {
        v[A0] = vaddq_u32(vaddq_u32(v[A0], v[B0]), m[X0]);
        v[A1] = vaddq_u32(vaddq_u32(v[A1], v[B1]), m[X1]);
        v[A2] = vaddq_u32(vaddq_u32(v[A2], v[B2]), m[X2]);
        v[A3] = vaddq_u32(vaddq_u32(v[A3], v[B3]), m[X3]);
        v[D0] = rotate16(veorq_u32(v[D0], v[A0]));
        v[D1] = rotate16(veorq_u32(v[D1], v[A1]));
        v[D2] = rotate16(veorq_u32(v[D2], v[A2]));
        v[D3] = rotate16(veorq_u32(v[D3], v[A3]));
        v[C0] = vaddq_u32(v[C0], v[D0]);
        v[C1] = vaddq_u32(v[C1], v[D1]);
        v[C2] = vaddq_u32(v[C2], v[D2]);
        v[C3] = vaddq_u32(v[C3], v[D3]);
        v[B0] = rotate12(veorq_u32(v[B0], v[C0]));
        v[B1] = rotate12(veorq_u32(v[B1], v[C1]));
        v[B2] = rotate12(veorq_u32(v[B2], v[C2]));
        v[B3] = rotate12(veorq_u32(v[B3], v[C3]));
        v[A0] = vaddq_u32(vaddq_u32(v[A0], v[B0]), m[Y0]);
        v[A1] = vaddq_u32(vaddq_u32(v[A1], v[B1]), m[Y1]);
        v[A2] = vaddq_u32(vaddq_u32(v[A2], v[B2]), m[Y2]);
        v[A3] = vaddq_u32(vaddq_u32(v[A3], v[B3]), m[Y3]);
        v[D0] = rotate8_tbl(veorq_u32(v[D0], v[A0]), tbl);
        v[D1] = rotate8_tbl(veorq_u32(v[D1], v[A1]), tbl);
        v[D2] = rotate8_tbl(veorq_u32(v[D2], v[A2]), tbl);
        v[D3] = rotate8_tbl(veorq_u32(v[D3], v[A3]), tbl);
        v[C0] = vaddq_u32(v[C0], v[D0]);
        v[C1] = vaddq_u32(v[C1], v[D1]);
        v[C2] = vaddq_u32(v[C2], v[D2]);
        v[C3] = vaddq_u32(v[C3], v[D3]);
        v[B0] = rotate7(veorq_u32(v[B0], v[C0]));
        v[B1] = rotate7(veorq_u32(v[B1], v[C1]));
        v[B2] = rotate7(veorq_u32(v[B2], v[C2]));
        v[B3] = rotate7(veorq_u32(v[B3], v[C3]));
    }
}

#[inline(always)]
unsafe fn step_col_1sr<
    const N0: usize, const N1: usize, const N2: usize, const N3: usize,
    const N4: usize, const N5: usize, const N6: usize, const N7: usize,
    const C0: usize, const C1: usize, const C2: usize, const C3: usize,
    const C4: usize, const C5: usize, const C6: usize, const C7: usize,
    const C8: usize, const C9: usize, const C10: usize, const C11: usize,
    const C12: usize, const C13: usize, const C14: usize, const C15: usize,
>(
    v0: &mut [uint32x4_t; 16],
    v1: &mut [uint32x4_t; 16],
    m0: &[uint32x4_t; 16],
    m1: &[uint32x4_t; 16],
    s: &mut [u32; 16],
    sm: *const u8,
    tbl: uint8x16_t,
) {
    unsafe {
        nhalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, N0,N1,N2,N3,N4,N5,N6,N7>(v0, m0, tbl);
        shalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, C0,C1,C2,C3,C4,C5,C6,C7>(s, sm);
        hybrid_fence(&mut v0[0], &mut s[0]);
        nhalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, N0,N1,N2,N3,N4,N5,N6,N7>(v1, m1, tbl);
        shalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, C8,C9,C10,C11,C12,C13,C14,C15>(s, sm);
        hybrid_fence(&mut v1[0], &mut s[0]);
    }
}

#[inline(always)]
unsafe fn step_diag_1sr<
    const N8: usize, const N9: usize, const N10: usize, const N11: usize,
    const N12: usize, const N13: usize, const N14: usize, const N15: usize,
    const C0: usize, const C1: usize, const C2: usize, const C3: usize,
    const C4: usize, const C5: usize, const C6: usize, const C7: usize,
    const C8: usize, const C9: usize, const C10: usize, const C11: usize,
    const C12: usize, const C13: usize, const C14: usize, const C15: usize,
>(
    v0: &mut [uint32x4_t; 16],
    v1: &mut [uint32x4_t; 16],
    m0: &[uint32x4_t; 16],
    m1: &[uint32x4_t; 16],
    s: &mut [u32; 16],
    sm: *const u8,
    tbl: uint8x16_t,
) {
    unsafe {
        nhalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, N8,N9,N10,N11,N12,N13,N14,N15>(v0, m0, tbl);
        shalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, C0,C1,C2,C3,C4,C5,C6,C7>(s, sm);
        hybrid_fence(&mut v0[0], &mut s[0]);
        nhalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, N8,N9,N10,N11,N12,N13,N14,N15>(v1, m1, tbl);
        shalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, C8,C9,C10,C11,C12,C13,C14,C15>(s, sm);
        hybrid_fence(&mut v1[0], &mut s[0]);
    }
}

#[inline(always)]
unsafe fn compress_8n_2s_blocks(
    v0: &mut [uint32x4_t; 16],
    v1: &mut [uint32x4_t; 16],
    m0: &[uint32x4_t; 16],
    m1: &[uint32x4_t; 16],
    cva: &mut [u32; 8],
    pa: *const u8,
    fla: u32,
    cvb: &mut [u32; 8],
    pb: *const u8,
    flb: u32,
    tbl: uint8x16_t,
) {
    unsafe {
        let mut s = [
            cva[0], cva[1], cva[2], cva[3], cva[4], cva[5], cva[6], cva[7],
            IV[0], IV[1], IV[2], IV[3], 0, 0, 64, fla,
        ];
        step_col_1sr::<0,1,2,3,4,5,6,7, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15>(v0, v1, m0, m1, &mut s, pa, tbl);
        step_diag_1sr::<8,9,10,11,12,13,14,15, 2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8>(v0, v1, m0, m1, &mut s, pa, tbl);
        step_col_1sr::<2,6,3,10,7,0,4,13, 3,4,10,12,13,2,7,14,6,5,9,0,11,15,8,1>(v0, v1, m0, m1, &mut s, pa, tbl);
        step_diag_1sr::<1,11,12,5,9,14,15,8, 10,7,12,9,14,3,13,15,4,0,11,2,5,8,1,6>(v0, v1, m0, m1, &mut s, pa, tbl);
        step_col_1sr::<3,4,10,12,13,2,7,14, 12,13,9,11,15,10,14,8,7,2,5,3,0,1,6,4>(v0, v1, m0, m1, &mut s, pa, tbl);
        step_diag_1sr::<6,5,9,0,11,15,8,1, 9,14,11,5,8,12,15,1,13,3,0,10,2,6,4,7>(v0, v1, m0, m1, &mut s, pa, tbl);
        step_col_1sr::<10,7,12,9,14,3,13,15, 11,15,5,0,1,9,8,6,14,10,2,12,3,4,7,13>(v0, v1, m0, m1, &mut s, pa, tbl);
        for i in 0..8 {
            cva[i] = s[i] ^ s[i + 8];
        }

        s = [
            cvb[0], cvb[1], cvb[2], cvb[3], cvb[4], cvb[5], cvb[6], cvb[7],
            IV[0], IV[1], IV[2], IV[3], 0, 0, 64, flb,
        ];
        step_diag_1sr::<4,0,11,2,5,8,1,6, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15>(v0, v1, m0, m1, &mut s, pb, tbl);
        step_col_1sr::<12,13,9,11,15,10,14,8, 2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8>(v0, v1, m0, m1, &mut s, pb, tbl);
        step_diag_1sr::<7,2,5,3,0,1,6,4, 3,4,10,12,13,2,7,14,6,5,9,0,11,15,8,1>(v0, v1, m0, m1, &mut s, pb, tbl);
        step_col_1sr::<9,14,11,5,8,12,15,1, 10,7,12,9,14,3,13,15,4,0,11,2,5,8,1,6>(v0, v1, m0, m1, &mut s, pb, tbl);
        step_diag_1sr::<13,3,0,10,2,6,4,7, 12,13,9,11,15,10,14,8,7,2,5,3,0,1,6,4>(v0, v1, m0, m1, &mut s, pb, tbl);
        step_col_1sr::<11,15,5,0,1,9,8,6, 9,14,11,5,8,12,15,1,13,3,0,10,2,6,4,7>(v0, v1, m0, m1, &mut s, pb, tbl);
        step_diag_1sr::<14,10,2,12,3,4,7,13, 11,15,5,0,1,9,8,6,14,10,2,12,3,4,7,13>(v0, v1, m0, m1, &mut s, pb, tbl);
        for i in 0..8 {
            cvb[i] = s[i] ^ s[i + 8];
        }
    }
}

#[inline(never)]
unsafe fn compress_1n_7r(v: &mut [uint32x4_t; 16], m: &[uint32x4_t; 16], tbl: uint8x16_t) {
    unsafe {
        nhalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 0,1,2,3,4,5,6,7>(v, m, tbl);
        nhalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, 8,9,10,11,12,13,14,15>(v, m, tbl);
        nhalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 2,6,3,10,7,0,4,13>(v, m, tbl);
        nhalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, 1,11,12,5,9,14,15,8>(v, m, tbl);
        nhalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 3,4,10,12,13,2,7,14>(v, m, tbl);
        nhalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, 6,5,9,0,11,15,8,1>(v, m, tbl);
        nhalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 10,7,12,9,14,3,13,15>(v, m, tbl);
        nhalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, 4,0,11,2,5,8,1,6>(v, m, tbl);
        nhalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 12,13,9,11,15,10,14,8>(v, m, tbl);
        nhalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, 7,2,5,3,0,1,6,4>(v, m, tbl);
        nhalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 9,14,11,5,8,12,15,1>(v, m, tbl);
        nhalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, 13,3,0,10,2,6,4,7>(v, m, tbl);
        nhalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 11,15,5,0,1,9,8,6>(v, m, tbl);
        nhalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, 14,10,2,12,3,4,7,13>(v, m, tbl);
    }
}

#[inline(never)]
unsafe fn compress_2n_7r(
    v0: &mut [uint32x4_t; 16],
    v1: &mut [uint32x4_t; 16],
    m0: &[uint32x4_t; 16],
    m1: &[uint32x4_t; 16],
    tbl: uint8x16_t,
) {
    macro_rules! r2 {
        ($n0:literal,$n1:literal,$n2:literal,$n3:literal,$n4:literal,$n5:literal,$n6:literal,$n7:literal,
         $n8:literal,$n9:literal,$n10:literal,$n11:literal,$n12:literal,$n13:literal,$n14:literal,$n15:literal) => {
            nhalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, $n0,$n1,$n2,$n3,$n4,$n5,$n6,$n7>(v0, m0, tbl);
            nhalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, $n0,$n1,$n2,$n3,$n4,$n5,$n6,$n7>(v1, m1, tbl);
            nhalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, $n8,$n9,$n10,$n11,$n12,$n13,$n14,$n15>(v0, m0, tbl);
            nhalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, $n8,$n9,$n10,$n11,$n12,$n13,$n14,$n15>(v1, m1, tbl);
        };
    }
    unsafe {
        r2!(0,1,2,3,4,5,6,7, 8,9,10,11,12,13,14,15);
        r2!(2,6,3,10,7,0,4,13, 1,11,12,5,9,14,15,8);
        r2!(3,4,10,12,13,2,7,14, 6,5,9,0,11,15,8,1);
        r2!(10,7,12,9,14,3,13,15, 4,0,11,2,5,8,1,6);
        r2!(12,13,9,11,15,10,14,8, 7,2,5,3,0,1,6,4);
        r2!(9,14,11,5,8,12,15,1, 13,3,0,10,2,6,4,7);
        r2!(11,15,5,0,1,9,8,6, 14,10,2,12,3,4,7,13);
    }
}

#[inline(never)]
unsafe fn compress_scalar_block(cv: &mut [u32; 8], ptr: *const u8, flags: u32) {
    unsafe {
        let mut s = [
            cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
            IV[0], IV[1], IV[2], IV[3], 0, 0, 64, flags,
        ];
        shalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 0,1,2,3,4,5,6,7>(&mut s, ptr);
        shalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, 8,9,10,11,12,13,14,15>(&mut s, ptr);
        shalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 2,6,3,10,7,0,4,13>(&mut s, ptr);
        shalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, 1,11,12,5,9,14,15,8>(&mut s, ptr);
        shalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 3,4,10,12,13,2,7,14>(&mut s, ptr);
        shalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, 6,5,9,0,11,15,8,1>(&mut s, ptr);
        shalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 10,7,12,9,14,3,13,15>(&mut s, ptr);
        shalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, 4,0,11,2,5,8,1,6>(&mut s, ptr);
        shalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 12,13,9,11,15,10,14,8>(&mut s, ptr);
        shalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, 7,2,5,3,0,1,6,4>(&mut s, ptr);
        shalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 9,14,11,5,8,12,15,1>(&mut s, ptr);
        shalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, 13,3,0,10,2,6,4,7>(&mut s, ptr);
        shalf::<0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15, 11,15,5,0,1,9,8,6>(&mut s, ptr);
        shalf::<0,5,10,15, 1,6,11,12, 2,7,8,13, 3,4,9,14, 14,10,2,12,3,4,7,13>(&mut s, ptr);
        for i in 0..8 {
            cv[i] = s[i] ^ s[i + 8];
        }
    }
}

#[inline(never)]
fn hash_leaf1024_hybrid(data: &[u8], out: &mut [[u8; 32]]) -> usize {
    let n = out.len();
    let mut done = 0usize;
    unsafe {
        let tbl = vld1q_u8(ROT8_TBL_BYTES.as_ptr());
        let zero = vdupq_n_u32(0);
        let blen = vdupq_n_u32(64);
        let iv = [
            vdupq_n_u32(IV[0]), vdupq_n_u32(IV[1]), vdupq_n_u32(IV[2]), vdupq_n_u32(IV[3]),
            vdupq_n_u32(IV[4]), vdupq_n_u32(IV[5]), vdupq_n_u32(IV[6]), vdupq_n_u32(IV[7]),
        ];
        while done + 10 <= n {
            let in0 = data.as_ptr().add(done * 1024);
            let in1 = in0.add(4 * 1024);
            let pa = in0.add(8 * 1024);
            let pb = in0.add(9 * 1024);
            let mut cv0 = iv;
            let mut cv1 = iv;
            let mut cva = IV;
            let mut cvb = IV;
            for b in 0..16usize {
                let mut m0 = [zero; 16];
                let mut m1 = [zero; 16];
                transpose_block4_strided(in0.add(b * 64), 1024, &mut m0);
                transpose_block4_strided(in1.add(b * 64), 1024, &mut m1);
                let fls = if b == 0 { 1u32 } else if b == 15 { 2u32 } else { 0u32 };
                let fl = vdupq_n_u32(fls);
                let mut v0 = [
                    cv0[0], cv0[1], cv0[2], cv0[3], cv0[4], cv0[5], cv0[6], cv0[7],
                    iv[0], iv[1], iv[2], iv[3], zero, zero, blen, fl,
                ];
                let mut v1 = [
                    cv1[0], cv1[1], cv1[2], cv1[3], cv1[4], cv1[5], cv1[6], cv1[7],
                    iv[0], iv[1], iv[2], iv[3], zero, zero, blen, fl,
                ];
                compress_8n_2s_blocks(
                    &mut v0, &mut v1, &m0, &m1,
                    &mut cva, pa.add(b * 64), fls,
                    &mut cvb, pb.add(b * 64), fls,
                    tbl,
                );
                for i in 0..8 {
                    cv0[i] = veorq_u32(v0[i], v0[i + 8]);
                    cv1[i] = veorq_u32(v1[i], v1[i + 8]);
                }
            }
            let out_ptr = out.as_mut_ptr().cast::<u8>().add(done * 32);
            store_cv4_arr(&cv0, out_ptr);
            store_cv4_arr(&cv1, out_ptr.add(4 * 32));
            write_cv_scalar(&cva, out_ptr.add(8 * 32));
            write_cv_scalar(&cvb, out_ptr.add(9 * 32));
            done += 10;
        }
        if done + 8 <= n {
            flock_blake3_hash8_neon_1024(
                data.as_ptr().add(done * 1024),
                out.as_mut_ptr().cast::<u8>().add(done * 32),
                1,
            );
            done += 8;
        }
        if done + 4 <= n {
            let in0 = data.as_ptr().add(done * 1024);
            let mut cv = iv;
            for b in 0..16usize {
                let mut m = [zero; 16];
                transpose_block4_strided(in0.add(b * 64), 1024, &mut m);
                let fl = vdupq_n_u32(if b == 0 { 1 } else if b == 15 { 2 } else { 0 });
                let mut v = [
                    cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
                    iv[0], iv[1], iv[2], iv[3], zero, zero, blen, fl,
                ];
                compress_1n_7r(&mut v, &m, tbl);
                for i in 0..8 {
                    cv[i] = veorq_u32(v[i], v[i + 8]);
                }
            }
            store_cv4_arr(&cv, out.as_mut_ptr().cast::<u8>().add(done * 32));
            done += 4;
        }
        while done < n {
            let inp = data.as_ptr().add(done * 1024);
            let mut cv = IV;
            for b in 0..16usize {
                let fl = if b == 0 { 1 } else if b == 15 { 2 } else { 0 };
                compress_scalar_block(&mut cv, inp.add(b * 64), fl);
            }
            write_cv_scalar(&cv, out.as_mut_ptr().cast::<u8>().add(done * 32));
            done += 1;
        }
    }
    done
}

#[inline(never)]
fn hash_leaf128_hybrid(data: &[u8], out: &mut [[u8; 32]]) -> usize {
    let n = out.len();
    let mut done = 0usize;
    unsafe {
        let tbl = vld1q_u8(ROT8_TBL_BYTES.as_ptr());
        let zero = vdupq_n_u32(0);
        let blen = vdupq_n_u32(64);
        let f1 = vdupq_n_u32(1);
        let f2 = vdupq_n_u32(2);
        let iv = [
            vdupq_n_u32(IV[0]), vdupq_n_u32(IV[1]), vdupq_n_u32(IV[2]), vdupq_n_u32(IV[3]),
            vdupq_n_u32(IV[4]), vdupq_n_u32(IV[5]), vdupq_n_u32(IV[6]), vdupq_n_u32(IV[7]),
        ];
        let init0 = [
            iv[0], iv[1], iv[2], iv[3], iv[4], iv[5], iv[6], iv[7],
            iv[0], iv[1], iv[2], iv[3], zero, zero, blen, f1,
        ];
        while done + 10 <= n {
            let inp = data.as_ptr().add(done * 128);
            let mut m0 = [zero; 16];
            let mut m1 = [zero; 16];
            transpose_block4_strided(inp, 128, &mut m0);
            transpose_block4_strided(inp.add(4 * 128), 128, &mut m1);
            let mut v0 = init0;
            let mut v1 = init0;
            let mut cva = IV;
            let mut cvb = IV;
            compress_8n_2s_blocks(
                &mut v0, &mut v1, &m0, &m1,
                &mut cva, inp.add(8 * 128), 1,
                &mut cvb, inp.add(9 * 128), 1,
                tbl,
            );
            for i in 0..8 {
                v0[i] = veorq_u32(v0[i], v0[i + 8]);
                v1[i] = veorq_u32(v1[i], v1[i + 8]);
            }
            v0[8] = iv[0]; v0[9] = iv[1]; v0[10] = iv[2]; v0[11] = iv[3];
            v0[12] = zero; v0[13] = zero; v0[14] = blen; v0[15] = f2;
            v1[8] = iv[0]; v1[9] = iv[1]; v1[10] = iv[2]; v1[11] = iv[3];
            v1[12] = zero; v1[13] = zero; v1[14] = blen; v1[15] = f2;
            transpose_block4_strided(inp.add(64), 128, &mut m0);
            transpose_block4_strided(inp.add(4 * 128 + 64), 128, &mut m1);
            compress_8n_2s_blocks(
                &mut v0, &mut v1, &m0, &m1,
                &mut cva, inp.add(8 * 128 + 64), 2,
                &mut cvb, inp.add(9 * 128 + 64), 2,
                tbl,
            );
            let out_ptr = out.as_mut_ptr().cast::<u8>().add(done * 32);
            store_cv4(&mut v0, out_ptr);
            store_cv4(&mut v1, out_ptr.add(4 * 32));
            write_cv_scalar(&cva, out_ptr.add(8 * 32));
            write_cv_scalar(&cvb, out_ptr.add(9 * 32));
            done += 10;
        }
        if done + 8 <= n {
            let inp = data.as_ptr().add(done * 128);
            let mut m0 = [zero; 16];
            let mut m1 = [zero; 16];
            transpose_block4_strided(inp, 128, &mut m0);
            transpose_block4_strided(inp.add(4 * 128), 128, &mut m1);
            let mut v0 = init0;
            let mut v1 = init0;
            compress_2n_7r(&mut v0, &mut v1, &m0, &m1, tbl);
            for i in 0..8 {
                v0[i] = veorq_u32(v0[i], v0[i + 8]);
                v1[i] = veorq_u32(v1[i], v1[i + 8]);
            }
            v0[8] = iv[0]; v0[9] = iv[1]; v0[10] = iv[2]; v0[11] = iv[3];
            v0[12] = zero; v0[13] = zero; v0[14] = blen; v0[15] = f2;
            v1[8] = iv[0]; v1[9] = iv[1]; v1[10] = iv[2]; v1[11] = iv[3];
            v1[12] = zero; v1[13] = zero; v1[14] = blen; v1[15] = f2;
            transpose_block4_strided(inp.add(64), 128, &mut m0);
            transpose_block4_strided(inp.add(4 * 128 + 64), 128, &mut m1);
            compress_2n_7r(&mut v0, &mut v1, &m0, &m1, tbl);
            let out_ptr = out.as_mut_ptr().cast::<u8>().add(done * 32);
            store_cv4(&mut v0, out_ptr);
            store_cv4(&mut v1, out_ptr.add(4 * 32));
            done += 8;
        }
        if done + 4 <= n {
            let inp = data.as_ptr().add(done * 128);
            let mut m = [zero; 16];
            transpose_block4_strided(inp, 128, &mut m);
            let mut v = init0;
            compress_1n_7r(&mut v, &m, tbl);
            for i in 0..8 {
                v[i] = veorq_u32(v[i], v[i + 8]);
            }
            v[8] = iv[0]; v[9] = iv[1]; v[10] = iv[2]; v[11] = iv[3];
            v[12] = zero; v[13] = zero; v[14] = blen; v[15] = f2;
            transpose_block4_strided(inp.add(64), 128, &mut m);
            compress_1n_7r(&mut v, &m, tbl);
            store_cv4(&mut v, out.as_mut_ptr().cast::<u8>().add(done * 32));
            done += 4;
        }
        while done < n {
            let inp = data.as_ptr().add(done * 128);
            let mut cv = IV;
            compress_scalar_block(&mut cv, inp, 1);
            compress_scalar_block(&mut cv, inp.add(64), 2);
            write_cv_scalar(&cv, out.as_mut_ptr().cast::<u8>().add(done * 32));
            done += 1;
        }
    }
    done
}

#[inline(never)]
fn hash_block64_hybrid(data: &[u8], out: &mut [[u8; 32]], flags: u32) -> usize {
    let n = out.len();
    let mut done = 0usize;
    unsafe {
        let tbl = vld1q_u8(ROT8_TBL_BYTES.as_ptr());
        let zero = vdupq_n_u32(0);
        let blen = vdupq_n_u32(64);
        let fl_v = vdupq_n_u32(flags);
        let iv = [
            vdupq_n_u32(IV[0]), vdupq_n_u32(IV[1]), vdupq_n_u32(IV[2]), vdupq_n_u32(IV[3]),
            vdupq_n_u32(IV[4]), vdupq_n_u32(IV[5]), vdupq_n_u32(IV[6]), vdupq_n_u32(IV[7]),
        ];
        let init = [
            iv[0], iv[1], iv[2], iv[3], iv[4], iv[5], iv[6], iv[7],
            iv[0], iv[1], iv[2], iv[3], zero, zero, blen, fl_v,
        ];
        while done + 10 <= n {
            let inp = data.as_ptr().add(done * 64);
            let mut m0 = [zero; 16];
            let mut m1 = [zero; 16];
            transpose_parent4(inp, &mut m0);
            transpose_parent4(inp.add(4 * 64), &mut m1);
            let mut v0 = init;
            let mut v1 = init;
            let mut cva = IV;
            let mut cvb = IV;
            compress_8n_2s_blocks(
                &mut v0, &mut v1, &m0, &m1,
                &mut cva, inp.add(8 * 64), flags,
                &mut cvb, inp.add(9 * 64), flags,
                tbl,
            );
            let out_ptr = out.as_mut_ptr().cast::<u8>().add(done * 32);
            store_cv4(&mut v0, out_ptr);
            store_cv4(&mut v1, out_ptr.add(4 * 32));
            write_cv_scalar(&cva, out_ptr.add(8 * 32));
            write_cv_scalar(&cvb, out_ptr.add(9 * 32));
            done += 10;
        }
        if done + 8 <= n {
            let inp = data.as_ptr().add(done * 64);
            let mut m0 = [zero; 16];
            let mut m1 = [zero; 16];
            transpose_parent4(inp, &mut m0);
            transpose_parent4(inp.add(4 * 64), &mut m1);
            let mut v0 = init;
            let mut v1 = init;
            compress_2n_7r(&mut v0, &mut v1, &m0, &m1, tbl);
            let out_ptr = out.as_mut_ptr().cast::<u8>().add(done * 32);
            store_cv4(&mut v0, out_ptr);
            store_cv4(&mut v1, out_ptr.add(4 * 32));
            done += 8;
        }
        if done + 4 <= n {
            let inp = data.as_ptr().add(done * 64);
            let mut m = [zero; 16];
            transpose_parent4(inp, &mut m);
            let mut v = init;
            compress_1n_7r(&mut v, &m, tbl);
            store_cv4(&mut v, out.as_mut_ptr().cast::<u8>().add(done * 32));
            done += 4;
        }
        while done < n {
            let inp = data.as_ptr().add(done * 64);
            let mut cv = IV;
            compress_scalar_block(&mut cv, inp, flags);
            write_cv_scalar(&cv, out.as_mut_ptr().cast::<u8>().add(done * 32));
            done += 1;
        }
    }
    done
}
