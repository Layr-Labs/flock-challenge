//! `G66_2T_B16_SIBLING` (`4 + 6 + 6 + 4` L0 NTT pass fusion).
//!
//! Replaces the three middle radix-16 L0 NTT passes (`4..8`, `8..12`, `12..16`)
//! at `log_d = 20` with two spill-free, 100%-byte-16 radix-64 passes:
//! - Pass A (`l = 4, f = 6, s = 10`): zero-lane compacted (`968` TGs/block =
//!   `512 * 121 / 64` exact) or dense fallback (`1024` TGs/block). Lands at
//!   layer `10` = exact CPU `DEEP_LAYER = 10`.
//! - Pass B (`l = 10, f = 6, s = 4`): `16` dense TGs/block with branchless
//!   dead-lane load skip on odd `r` (stores `0` to dead slots as required by
//!   `from_z_zero_store_from`). Lands at layer `16`, feeding `ntt_final_t3_leaf`
//!   and Wave B `nostore` + lazy 4-layer L0 open unchanged.
//!
//! Kill switch: `FLOCK_NO_G66_B16=1` restores the incumbent `4+4+4` schedule.

use std::ffi::OsStr;

/// Exact-`1` kill switch for `G66_2T_B16_SIBLING` (`4+6+6+4` L0 NTT fusion).
pub const ENV_NO_G66_B16: &str = "FLOCK_NO_G66_B16";

/// Exact `TG/block` count for Pass A (`l=4, f=6, s=10`) under ranked 7-lane
/// zero-tail compaction: `512 * 121 / 64 = 968` exact (0 wasted columns).
pub(crate) const PASS_A_ZL_GROUPS_PER_BLOCK: u64 = 968;

/// Static threadgroup memory bytes required on M3 Max AGX G16
/// (`tabB[1024] + twl[96] + pad[416] = 24,576 B` = 3 TGs/core = 12 SIMD/core).
#[cfg(test)]
pub(crate) const EXPECTED_TGSM_BYTES: u64 = 24_576;

pub(crate) const MSL_SOURCE: &str = include_str!("g66_b16.metal");

pub(crate) fn value_enabled(value: Option<&OsStr>) -> bool {
    value != Some(OsStr::new("1"))
}

pub(crate) fn g66_b16_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| value_enabled(std::env::var_os(ENV_NO_G66_B16).as_deref()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::F128;
    use crate::ntt::AdditiveNttF128;

    #[test]
    fn exact_one_is_the_only_g66_b16_rollback_value() {
        assert!(!value_enabled(Some(OsStr::new("1"))));
        for value in [None, Some(""), Some("0"), Some("01"), Some("true")] {
            assert!(value_enabled(value.map(OsStr::new)));
        }
    }

    #[test]
    fn sibling_d0_constants_match_standard_ntt_20() {
        let ntt = AdditiveNttF128::standard(20);
        // Verify every d_L[0] = twiddle(L, 2q+1) ^ twiddle(L, 2q) = evals[19 - L][1]
        // against the exact constants hardcoded in g66_b16.metal.
        let expected: &[(usize, usize, u128)] = &[
            (15, 4,  0x0000_0000_0000_0000_0000_0000_0001_0116),
            (14, 5,  0x0000_0000_0000_0000_0000_0001_0001_0116),
            (13, 6,  0x0000_0000_0000_0001_0000_0001_0001_0116),
            (12, 7,  0x0000_0000_0000_0001_0000_0001_0001_0191),
            (11, 8,  0x0000_0000_0000_0001_0000_0001_0001_4184),
            (10, 9,  0x0000_0000_0000_0001_0000_0001_1001_4095),
            (9,  10, 0x0000_0000_0000_0001_0100_0001_1000_4194),
            (8,  11, 0x0001_0000_0000_0001_0100_0000_1001_4195),
            (7,  12, 0x0001_0087_0000_0000_0100_0001_1001_4194),
        ];
        for &(layer, s_bot, want_u128) in expected {
            assert_eq!(19 - layer, s_bot);
            let want = F128::new(want_u128 as u64, (want_u128 >> 64) as u64);
            // Check sibling identity tw(L, 2q+1) ^ tw(L, 2q) == want across
            // multiple q values at layer L.
            let n_pairs = (1usize << (layer - 1)).min(64);
            for q in 0..n_pairs {
                let d0 = ntt.twiddle(layer, 2 * q) + ntt.twiddle(layer, 2 * q + 1);
                assert_eq!(
                    d0, want,
                    "d0 mismatch at L={layer} (s_bot={s_bot}) q={q}: got {:016x}_{:016x} want {:016x}_{:016x}",
                    d0.hi, d0.lo, want.hi, want.lo
                );
            }
            // Also check the top pair of the layer.
            let last_q = (1usize << (layer - 1)) - 1;
            let d0 = ntt.twiddle(layer, 2 * last_q) + ntt.twiddle(layer, 2 * last_q + 1);
            assert_eq!(d0, want, "d0 mismatch at L={layer} last_q={last_q}");
        }
    }
}
