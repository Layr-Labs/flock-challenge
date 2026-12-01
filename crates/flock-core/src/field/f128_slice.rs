//! Architecture-selected kernels over contiguous [`F128`] slices.

use super::F128;

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "aes"))))]
mod portable;

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
mod aarch64;

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
mod x86_64;

/// AArch64 deferred-reduction kernel for the ranked opening lookahead scan.
/// The caller retains the scalar implementation as the portable and exact
/// same-binary fallback.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline]
pub(crate) fn round0_and_round1_lookahead(
    witness: &[F128],
    basis: &[F128],
) -> ((F128, F128), [F128; 6]) {
    assert_eq!(witness.len(), basis.len());
    assert!(witness.len().is_multiple_of(4));
    // SAFETY: the cfg gate supplies PMULL through `aes`; the checks above are
    // the complete slice-shape contract of the architecture kernel.
    unsafe { aarch64::round0_and_round1_lookahead(witness, basis) }
}

/// Deferred-reduction round-zero message `(u_0, u_2)` over paired slots.
/// Bit-identical to the fully-reduced scalar pair loop, since reduction is
/// F2-linear and commutes with the XOR product sum.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline]
pub(crate) fn round0(witness: &[F128], basis: &[F128]) -> (F128, F128) {
    assert_eq!(witness.len(), basis.len());
    assert!(witness.len().is_multiple_of(2));
    // SAFETY: the cfg gate supplies PMULL through `aes`; the checks above are
    // the complete slice-shape contract of the architecture kernel.
    unsafe { aarch64::round0(witness, basis) }
}

/// [`round0`] over `(witness, basis + delta)`: stores `basis[i] += delta(i)`
/// (called once per slot, in slot order) and returns the round-zero message
/// of the updated basis from the same deferred-reduction streams, without a
/// second pass over the completed basis. Bit-identical to the update loop
/// followed by [`round0`].
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline]
pub(crate) fn round0_add_basis<D: FnMut(usize) -> F128>(
    witness: &[F128],
    basis: &mut [F128],
    delta: D,
) -> (F128, F128) {
    assert_eq!(witness.len(), basis.len());
    assert!(witness.len().is_multiple_of(2));
    // SAFETY: the cfg gate supplies PMULL through `aes`; the checks above are
    // the complete slice-shape contract of the architecture kernel.
    unsafe { aarch64::round0_add_basis(witness, basis, delta) }
}

/// Accumulate the two sufficient statistics for a factorized LSB equality
/// basis:
///
/// `a = sum_j f[2j] * eq_tail[j]`
/// `s = sum_j (f[2j] + f[2j + 1]) * eq_tail[j]`.
///
/// The AArch64 kernel keeps both product sums unreduced for the complete
/// slice, then reduces each once. Other targets retain the fully-reduced
/// portable loop. Reduction is F2-linear, so both paths are bit-identical.
#[inline]
pub(crate) fn round0_factorized_eq(f: &[F128], eq_tail: &[F128]) -> (F128, F128) {
    assert_eq!(
        f.len(),
        2 * eq_tail.len(),
        "factorized equality tail must cover every witness pair"
    );

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    // SAFETY: the cfg gate supplies PMULL, and the hard length check above
    // establishes the architecture kernel's complete slice contract.
    unsafe {
        aarch64::round0_factorized_eq(f, eq_tail)
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    portable::round0_factorized_eq(f, eq_tail)
}

/// Expand one level of an equality table from its populated low half into an
/// equally sized high half. Both architecture paths implement, exactly,
/// `hi[i] = lo_old[i] * r` and `lo[i] = lo_old[i] + hi[i]`.
#[inline]
pub(crate) fn expand_eq_table_level(lo: &mut [F128], hi: &mut [F128], r: F128) {
    assert_eq!(
        lo.len(),
        hi.len(),
        "equality-table level halves must have equal lengths"
    );

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    // SAFETY: the cfg gate supplies PMULL, and the hard length check above is
    // the architecture kernel's complete slice-shape contract.
    unsafe {
        aarch64::expand_eq_table_level(lo, hi, r)
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    portable::expand_eq_table_level(lo, hi, r)
}

/// Fold one banked output slot with deferred reduction:
/// `Σ_{k<BANKS} weight[k] · input[k]`, reduced once instead of `BANKS` times.
///
/// Bit-identical to
/// `weight.iter().zip(input).fold(ZERO, |a, (w, x)| a + *w * *x)`. AArch64
/// uses the NEON kernel; other targets keep the portable [`F256Unreduced`]
/// accumulator, which is the same algebra with the portable primitive.
///
/// [`F256Unreduced`]: super::F256Unreduced
#[inline]
pub(crate) fn fold_banked_slot<const BANKS: usize>(weight: &[F128; BANKS], input: &[F128]) -> F128 {
    debug_assert!(input.len() >= BANKS);
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        // SAFETY: the cfg gate supplies PMULL through `aes`; the caller's
        // sub-slice guarantees at least `BANKS` readable elements.
        unsafe { aarch64::fold_banked_slot::<BANKS>(weight, input) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    {
        let mut acc = super::F256Unreduced::ZERO;
        for (k, w) in weight.iter().enumerate() {
            acc ^= w.mul_unreduced(input[k]);
        }
        acc.reduce()
    }
}

/// Fold two adjacent banked output slots while loading each shared weight
/// once. Each output remains an independent deferred-reduction sum, so the
/// returned values are bit-identical to two [`fold_banked_slot`] calls.
#[inline]
pub(crate) fn fold_banked_slots2<const BANKS: usize>(
    weight: &[F128; BANKS],
    input: &[F128],
) -> [F128; 2] {
    debug_assert!(input.len() >= 2 * BANKS);
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        // SAFETY: the cfg gate supplies PMULL through `aes`; the caller's
        // sub-slice guarantees two complete adjacent banked slots.
        unsafe { aarch64::fold_banked_slots2::<BANKS>(weight, input) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    {
        let mut first = super::F256Unreduced::ZERO;
        let mut second = super::F256Unreduced::ZERO;
        for (bank, w) in weight.iter().enumerate() {
            first ^= w.mul_unreduced(input[bank]);
            second ^= w.mul_unreduced(input[BANKS + bank]);
        }
        [first.reduce(), second.reduce()]
    }
}

/// once. Each output remains an independent deferred-reduction sum, so the
#[inline]
pub(crate) fn fold_banked_slots4<const BANKS: usize>(
    weight: &[F128; BANKS],
    input: &[F128],
) -> [F128; 4] {
    debug_assert!(input.len() >= 4 * BANKS);
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        // SAFETY: the cfg gate supplies PMULL through `aes`; the caller's
        unsafe { aarch64::fold_banked_slots4::<BANKS>(weight, input) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    {
        let mut acc = [super::F256Unreduced::ZERO; 4];
        for (bank, w) in weight.iter().enumerate() {
            for slot in 0..4 {
                acc[slot] ^= w.mul_unreduced(input[slot * BANKS + bank]);
            }
        }
        [
            acc[0].reduce(),
            acc[1].reduce(),
            acc[2].reduce(),
            acc[3].reduce(),
        ]
    }
}

/// [`fold_banked_slots4`] written to `out[0..4]`, with every input element
/// read by one whole 16-byte load on AArch64 (even `BANKS` only there; see
/// `aarch64::fold_banked_slots4_whole_into`).
///
/// `odd_live` is the caller's promise about the second and fourth slot:
/// their banks `odd_live..BANKS` are zero (pass `BANKS` to promise nothing).
/// With an odd `odd_live < BANKS`, `odd_lo_tail` also promises a zero high
/// limb in their bank `odd_live - 1`. Under those promises the result is
/// bit-identical to [`fold_banked_slots4`] on every target; AArch64 skips
/// the promised-zero bank pairs and limb products.
#[inline]
pub(crate) fn fold_banked_slots4_whole_into<const BANKS: usize>(
    weight: &[F128; BANKS],
    input: &[F128],
    out: &mut [F128],
    odd_live: usize,
    odd_lo_tail: bool,
) {
    assert!(input.len() >= 4 * BANKS && out.len() >= 4);
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    if BANKS % 2 == 0 {
        // SAFETY: the cfg gate supplies PMULL through `aes`; the assertion
        // above establishes four complete banked slots and four outputs.
        unsafe {
            aarch64::fold_banked_slots4_whole_into::<BANKS>(weight, input, out, odd_live, odd_lo_tail)
        }
        return;
    }
    let _ = (odd_live, odd_lo_tail);
    out[..4].copy_from_slice(&fold_banked_slots4::<BANKS>(weight, input));
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
pub(crate) use aarch64::{PreparedFoldWeight8, PreparedFoldWeight64};

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline]
pub(crate) fn prepare_fold_weight_64(weight: &[F128; 64]) -> PreparedFoldWeight64 {
    unsafe { aarch64::prepare_fold_weight_64(weight) }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline]
pub(crate) fn prepare_fold_weight_8(weight: &[F128; 8]) -> PreparedFoldWeight8 {
    unsafe { aarch64::prepare_fold_weight_8(weight) }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
pub(crate) fn fold_banked_slots4_prep64_into<const ODD_LIVE: usize, const ODD_LO_TAIL: bool>(
    prep: &PreparedFoldWeight64,
    input: &[F128],
    out: &mut [F128],
) {
    assert!(input.len() >= 4 * 64 && out.len() >= 4);
    unsafe { aarch64::fold_banked_slots4_prep64_into::<ODD_LIVE, ODD_LO_TAIL>(prep, input, out) }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
pub(crate) fn fold_pair64_prep64(
    prep: &PreparedFoldWeight64,
    a: &[F128],
    b: &[F128],
    shared_tail: bool,
) -> [F128; 2] {
    assert!(a.len() >= 64 && b.len() >= 64);
    unsafe { aarch64::fold_pair64_prep64(prep, a, b, shared_tail) }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
pub(crate) fn fold_quad64_prep64(
    prep: &PreparedFoldWeight64,
    r0: &[F128],
    r1: &[F128],
    r2: &[F128],
    r3: &[F128],
    shared01: bool,
    shared23: bool,
) -> [F128; 4] {
    assert!(r0.len() >= 64 && r1.len() >= 64 && r2.len() >= 64 && r3.len() >= 64);
    unsafe { aarch64::fold_quad64_prep64(prep, r0, r1, r2, r3, shared01, shared23) }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline(always)]
pub(crate) fn fold_quad8_prep8(
    prep: &PreparedFoldWeight8,
    r0: &[F128],
    r1: &[F128],
    r2: &[F128],
    r3: &[F128],
) -> [F128; 4] {
    assert!(r0.len() >= 8 && r1.len() >= 8 && r2.len() >= 8 && r3.len() >= 8);
    unsafe { aarch64::fold_quad8_prep8(prep, r0, r1, r2, r3) }
}


/// Fold the ranked zerocheck AB bank matrix, laid out bank-major, into its
/// 64 lane sums. Two adjacent lanes share each of the 128 weight loads, and
/// each lane's complete product sum is reduced only once.
///
/// The fixed-shape wrapper deliberately stays specific to the ranked kernel;
/// the caller retains its scalar loop for every other geometry.
#[inline]
pub(crate) fn fold_bank_major_128x64_rows2(
    weight: &[F128; 128],
    input: &[F128],
    output: &mut [F128; 64],
) {
    assert_eq!(
        input.len(),
        128 * 64,
        "ranked AB bank fold requires exactly 128 banks by 64 lanes"
    );

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    // SAFETY: the cfg gate supplies PMULL through `aes`; the exact input and
    // output shapes are established by the types and assertion above.
    unsafe {
        aarch64::fold_bank_major_128x64_rows2(weight, input, output)
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    {
        for lane in 0..64 {
            let mut value = F128::ZERO;
            for bank in 0..128 {
                value += weight[bank] * input[bank * 64 + lane];
            }
            output[lane] = value;
        }
    }
}

#[inline]
pub(crate) fn fold_bank_major_64x128_rows2(
    weight: &[F128; 64],
    input: &[F128],
    output: &mut [F128; 128],
) {
    assert_eq!(
        input.len(),
        64 * 128,
        "bank-major collapse requires exactly 64 banks by 128 lanes"
    );

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    // SAFETY: the cfg gate supplies PMULL through `aes`; the exact input and
    // output shapes are established by the types and assertion above.
    unsafe {
        aarch64::fold_bank_major_64x128_rows2(weight, input, output)
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    {
        for lane in 0..128 {
            let mut value = F128::ZERO;
            for bank in 0..64 {
                value += weight[bank] * input[bank * 128 + lane];
            }
            output[lane] = value;
        }
    }
}

/// Fold adjacent pairs from `src` into `dst`, starting at pair `base`.
///
/// Computes `dst[t] = src[2j] * (1 + r) + src[2j + 1] * r`, where
/// `j = base + t`. Architecture selection is resolved at compile time.
#[inline]
#[allow(dead_code)]
pub(crate) fn fold_pairs(src: &[F128], base: usize, dst: &mut [F128], r: F128) {
    assert!(
        base <= src.len() / 2 && dst.len() <= src.len() / 2 - base,
        "fold source must contain both elements for every destination pair"
    );

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    // SAFETY: the cfg gate guarantees the required target features and the
    // bounds check above guarantees both source elements for every output.
    unsafe {
        x86_64::fold_pairs(src, base, dst, r);
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    // SAFETY: the cfg gate guarantees PMULL support through the aes feature;
    // the bounds check above guarantees both source elements for every output.
    unsafe {
        aarch64::fold_pairs(src, base, dst, r);
    }

    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ),
        all(target_arch = "aarch64", target_feature = "aes")
    )))]
    portable::fold_pairs(src, base, dst, r);
}

/// AArch64 fused kernel for the Ligerito sumcheck hot path: fold `f` and `b`
/// at the same challenge and return the next round's `(u_0, u_2)` message.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline]
pub(crate) fn fold_two_and_msg(
    f: &[F128],
    b: &[F128],
    base: usize,
    nf: &mut [F128],
    nb: &mut [F128],
    r: F128,
) -> (F128, F128) {
    assert_eq!(f.len(), b.len());
    assert_eq!(nf.len(), nb.len());
    assert!(base.is_multiple_of(2));
    assert!(nf.len().is_multiple_of(2));
    assert!(
        base <= f.len() / 2 && nf.len() <= f.len() / 2 - base,
        "fold source must contain both elements for every destination pair"
    );
    // SAFETY: the cfg gate supplies PMULL, and the checks above establish all
    // source/destination bounds plus the message-pair alignment.
    unsafe { aarch64::fold_two_and_msg(f, b, base, nf, nb, r) }
}

/// Fold two same-sized states into their own lower halves and return the next
/// round's message. The allocation and capacity of both vectors are retained.
#[inline]
pub(crate) fn fold_two_and_msg_in_place(
    f: &mut Vec<F128>,
    b: &mut Vec<F128>,
    r: F128,
) -> (F128, F128) {
    assert_eq!(f.len(), b.len());
    assert!(f.len().is_multiple_of(4));
    let half = f.len() / 2;

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    // SAFETY: the cfg gate supplies PMULL and the length checks establish the
    // complete in-place kernel shape. The kernel's raw-pointer loop loads each
    // source group before overwriting its lower-half output slots.
    let message = unsafe { aarch64::fold_two_and_msg_in_place(f, b, r) };

    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    let message = portable::fold_two_and_msg_in_place(f, b, r);

    f.truncate(half);
    b.truncate(half);
    message
}

/// Fold `f` and `b`, add `scale * basis_addend` to the folded basis, and
/// accumulate the next-round message over the corrected `(nf, nb)` state.
///
/// `base` is an index in the folded output domain. Consequently, output slot
/// `t` reads source pair `2 * (base + t)` and addend slot `base + t`. Keeping
/// the addend in the same global index space lets parallel callers share one
/// immutable slice without manufacturing per-chunk subslices.
#[inline]
#[cfg(test)]
pub(crate) fn fold_two_and_msg_with_scaled_basis_addend(
    f: &[F128],
    b: &[F128],
    basis_addend: &[F128],
    base: usize,
    nf: &mut [F128],
    nb: &mut [F128],
    r: F128,
    scale: F128,
) -> (F128, F128) {
    fold_two_and_msg_with_scaled_basis_addend_at(f, b, basis_addend, base, base, nf, nb, r, scale)
}

/// Fold-and-message variant whose addend is a chunk-local table. Source pair
/// `t` still comes from global folded-domain slot `base + t`, while its addend
/// comes from `basis_addend[t]`.
///
/// The ranked lazy-OOD split representation uses this to reuse one 2,048-slot
/// low equality factor for every high-factor chunk without materializing the
/// full tensor product.
#[inline]
pub(crate) fn fold_two_and_msg_with_scaled_local_basis_addend(
    f: &[F128],
    b: &[F128],
    basis_addend: &[F128],
    base: usize,
    nf: &mut [F128],
    nb: &mut [F128],
    r: F128,
    scale: F128,
) -> (F128, F128) {
    fold_two_and_msg_with_scaled_basis_addend_at(f, b, basis_addend, base, 0, nf, nb, r, scale)
}

/// Fold an incumbent witness/basis pair while consuming two deferred basis
/// corrections, then accumulate the next-round message in the same pass.
///
/// `deferred_basis` shares the input-domain indexing of `f` and `b`, while
/// `local_addend` starts at folded output slot zero for this chunk. For output
/// slot `t`, with `source = 2 * (base + t)`, the corrected basis is
///
/// ```text
/// b' = b[source]
///    + r       * (b[source] + b[source + 1])
///    + alpha   * deferred_basis[source]
///    + alpha_r * (deferred_basis[source] + deferred_basis[source + 1])
///    + gamma   * local_addend[t].
/// ```
///
/// The caller must precompute `alpha_r = alpha * r`. Passing it explicitly
/// lets every output consume the deferred ordinary glue without another
/// reduced multiplication in the hot loop.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fold_two_and_msg_with_deferred_basis_and_scaled_local_addend(
    f: &[F128],
    b: &[F128],
    deferred_basis: &[F128],
    local_addend: &[F128],
    base: usize,
    nf: &mut [F128],
    nb: &mut [F128],
    r: F128,
    alpha: F128,
    alpha_r: F128,
    gamma: F128,
) -> (F128, F128) {
    assert_eq!(f.len(), b.len(), "fold input lengths must match");
    assert_eq!(
        deferred_basis.len(),
        f.len(),
        "deferred basis must share the fold input domain"
    );
    assert_eq!(nf.len(), nb.len(), "fold output lengths must match");
    assert_eq!(
        local_addend.len(),
        nf.len(),
        "local addend must cover exactly this output chunk"
    );
    assert!(f.len().is_multiple_of(2), "fold input length must be even");
    assert!(
        base.is_multiple_of(2),
        "fold output base must preserve message pairs"
    );
    assert!(
        !nf.is_empty() && nf.len().is_multiple_of(2),
        "fold output must contain complete message pairs"
    );
    assert!(
        base <= f.len() / 2 && nf.len() <= f.len() / 2 - base,
        "fold source must contain both elements for every destination pair"
    );

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    // SAFETY: the cfg gate supplies PMULL, and the hard checks above establish
    // every global source, local addend, and output bound plus pair alignment.
    unsafe {
        return aarch64::fold_two_and_msg_with_deferred_basis_and_scaled_local_addend(
            f,
            b,
            deferred_basis,
            local_addend,
            base,
            nf,
            nb,
            r,
            alpha,
            alpha_r,
            gamma,
        );
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    portable::fold_two_and_msg_with_deferred_basis_and_scaled_local_addend(
        f,
        b,
        deferred_basis,
        local_addend,
        base,
        nf,
        nb,
        r,
        alpha,
        alpha_r,
        gamma,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn fold_two_and_msg_with_scaled_basis_addend_at(
    f: &[F128],
    b: &[F128],
    basis_addend: &[F128],
    base: usize,
    addend_base: usize,
    nf: &mut [F128],
    nb: &mut [F128],
    r: F128,
    scale: F128,
) -> (F128, F128) {
    assert_eq!(f.len(), b.len(), "fold input lengths must match");
    assert_eq!(nf.len(), nb.len(), "fold output lengths must match");
    assert!(f.len().is_multiple_of(2), "fold input length must be even");
    assert!(
        base.is_multiple_of(2),
        "fold output base must preserve message pairs"
    );
    assert!(
        !nf.is_empty() && nf.len().is_multiple_of(2),
        "fold output must contain complete message pairs"
    );
    assert!(
        base <= f.len() / 2 && nf.len() <= f.len() / 2 - base,
        "fold source must contain both elements for every destination pair"
    );
    assert!(
        addend_base <= basis_addend.len() && nf.len() <= basis_addend.len() - addend_base,
        "scaled basis addend must cover every destination slot"
    );
    let basis_addend = &basis_addend[addend_base..addend_base + nf.len()];

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    // SAFETY: the cfg gate supplies PMULL, and the hard checks above establish
    // every source, addend, and destination bound plus message-pair alignment.
    unsafe {
        return aarch64::fold_two_and_msg_with_scaled_basis_addend(
            f,
            b,
            basis_addend,
            base,
            nf,
            nb,
            r,
            scale,
        );
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    {
        let one_plus_r = F128::ONE + r;
        let mut u_0 = F128::ZERO;
        let mut u_2 = F128::ZERO;
        let mut t = 0usize;
        while t < nf.len() {
            let source = 2 * (base + t);
            let f_0 = f[source] * one_plus_r + f[source + 1] * r;
            let f_1 = f[source + 2] * one_plus_r + f[source + 3] * r;
            let b_0 = b[source] * one_plus_r + b[source + 1] * r + scale * basis_addend[t];
            let b_1 = b[source + 2] * one_plus_r + b[source + 3] * r + scale * basis_addend[t + 1];
            nf[t] = f_0;
            nf[t + 1] = f_1;
            nb[t] = b_0;
            nb[t + 1] = b_1;
            u_0 += f_0 * b_0;
            u_2 += (f_0 + f_1) * (b_0 + b_1);
            t += 2;
        }
        (u_0, u_2)
    }
}

/// Fold two equal-length halves `z0` and `z1` into `out`:
/// `out[i] = z0[i] + r * (z0[i] + z1[i])`.
///
/// On AArch64 with `aes`, prepares `r` once and absorbs `z0[i]` into the
/// prepared multiply (`mul_const_prep_xor`) with 4-wide pair loads/stores.
#[inline]
pub(crate) fn fold_half_into(z0: &[F128], z1: &[F128], out: &mut [F128], r: F128) {
    assert_eq!(z0.len(), z1.len());
    assert_eq!(z0.len(), out.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        // SAFETY: the cfg gate supplies PMULL and the equal-length checks
        // above establish the complete slice contract.
        unsafe { aarch64::fold_half_into(z0, z1, out, r) };
        return;
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    {
        for ((o, &a), &b) in out.iter_mut().zip(z0).zip(z1) {
            *o = a + r * (a + b);
        }
    }
}

/// `out[i] = src[i] * s` for one fixed multiplier `s`: the outer-product row
/// of the tensor-split equality-table builders. On AArch64 the multiplier is
/// prepared once per row and each entry costs four data PMULLs and one fold;
/// `FLOCK_NO_EQ_OUTER_PREP=1` restores the generic field multiply. Same
/// field products, canonical outputs.
#[inline]
pub(crate) fn scale_slice_into(out: &mut [F128], src: &[F128], s: F128) {
    assert_eq!(out.len(), src.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        static ON: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var_os("FLOCK_NO_EQ_OUTER_PREP").is_none());
        if *ON {
            // SAFETY: the cfg gate supplies PMULL; lengths are equal.
            unsafe { aarch64::scale_slice_prepared(out, src, s) };
            return;
        }
    }
    for (o, &l) in out.iter_mut().zip(src) {
        *o = l * s;
    }
}

/// AArch64 fused kernel for two consecutive Ligerito folds plus the direct
/// and one-round-lookahead messages. The lookahead lets the prover preserve
/// Fiat-Shamir order without materializing the intermediate half-sized state.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline]
pub(crate) fn fold2_two_and_msgs(
    f: &[F128],
    b: &[F128],
    base: usize,
    wf: &mut [F128],
    wb: &mut [F128],
    r_a: F128,
    r_b: F128,
    nt_stores: bool,
) -> (F128, F128, [F128; 6]) {
    assert_eq!(f.len(), b.len());
    assert_eq!(wf.len(), wb.len());
    assert!(base.is_multiple_of(4));
    assert!(wf.len().is_multiple_of(4));
    assert!(4 * (base + wf.len()) <= f.len());
    // SAFETY: cfg supplies PMULL; the checks establish bounds and alignment.
    unsafe { aarch64::fold2_two_and_msgs(f, b, base, wf, wb, r_a, r_b, nt_stores) }
}

/// AArch64 fused final-pair kernel: bind two challenges and return only the
/// direct next message. The final initial-lane pair has no consumer for the
/// ordinary six-coefficient lookahead.
#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[inline]
pub(crate) fn fold2_two_and_msg(
    f: &[F128],
    b: &[F128],
    base: usize,
    wf: &mut [F128],
    wb: &mut [F128],
    r_a: F128,
    r_b: F128,
    nt_stores: bool,
) -> (F128, F128) {
    assert_eq!(f.len(), b.len());
    assert_eq!(wf.len(), wb.len());
    assert!(base.is_multiple_of(4));
    assert!(wf.len().is_multiple_of(4));
    assert!(4 * (base + wf.len()) <= f.len());
    // SAFETY: cfg supplies PMULL; the checks establish bounds and alignment.
    unsafe { aarch64::fold2_two_and_msg(f, b, base, wf, wb, r_a, r_b, nt_stores) }
}

