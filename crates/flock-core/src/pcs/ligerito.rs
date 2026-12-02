// Copyright (c) 2026 Bain Capital Crypto, LP and Ron Rothblum
// Modifications copyright 2026 Succinct Labs, Benedikt Bunz, William Wang
// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// Ported from bolt-rs (https://github.com/bcc-research/bolt-rs,
// `ligerito_recursive.rs`).

//! Ligerito: recursive multilinear PCS.
//!
//! Ported from bolt-rs (`ligerito_recursive.rs`) onto Flock primitives:
//! `F128` (GHASH irreducible), [`AdditiveNttF128`] (LCH novel basis,
//! byte-identical to bolt-rs's FFT), SHA-256 merkle from [`crate::merkle`],
//! and the [`Challenger`] trait for Fiat-Shamir.
//!
//! Soundness regimes (our paper App. C.3): unique decoding (Thm `ca-udr`,
//! BCHKS25 Cor. 1.4, `Secure` profile) and Johnson list decoding with
//! out-of-domain binding (Thm `ca-johnson`, BCHKS25 Thm 4.6 + Johnson
//! interleaved list bound, `Fast`/`Slim` profiles). See [`SoundnessRegime`].
//!
//! ## Protocol
//! 1. Commit f^0: reshape into `num_interleaved × msg_cols`, RS-encode each
//!    lane to `block_len = msg_cols · 2^log_inv_rate`, merkle over codeword
//!    positions (one position across all lanes = one leaf).
//! 2. Partial-eval f^0 with `initial_k` challenges → f^1.
//! 3. Commit f^1.
//! 4. Open `num_queries` rows of f^0; build induced sumcheck basis poly.
//! 5. For each recursive step i:
//!    a. Run k_i sumcheck rounds.
//!    b. Last step: send remaining poly + open f^i.
//!    c. Else: commit f^{i+2}, open f^{i+1}, induce next basis, glue.

// r498 archive identity: preserve optimized dispatch while awaiting validator turnover.
use crate::challenger::Challenger;
use crate::field::F128;
use crate::lincheck::build_eq_table;
use crate::merkle::{self, Hash, HashKind};
use crate::ntt::additive_ntt_f128::AdditiveNttF128;
use serde::{Deserialize, Serialize};

#[path = "ligerito/c2.rs"]
mod c2;

// ===================================================================
// Config
// ===================================================================

/// Per-level Reed-Solomon inverse rate (log₂). The CORE Ligerito idea is to
/// **decrease the rate at deeper levels**: at level i, lower rate ⟹ Johnson
/// list-decoding per-query error = √ρ ≈ 2^(-log_inv_rate/2) ⟹ fewer queries
/// needed for the same security ⟹ drastically smaller opened-rows cost at
/// deeper levels.
///
/// `log_inv_rates[i]` is the log inverse rate at commit i (so wtns_0 uses
/// `log_inv_rates[0]`, wtns_1 uses `log_inv_rates[1]`, …). Length = R + 1.
/// Named parameter profile for the Ligerito PCS. Decouples "which security
/// config" from the raw code rate: `Fast` and `Secure` share rate 1/2 but
/// differ in regime/target, so the rate alone cannot key the config lookup.
///
/// - `Fast`:   rate 1/2, Johnson list-decoding regime with OOD binding,
///             100-bit overall soundness. Default.
/// - `Slim`:   rate 1/4, Johnson + OOD + 16-bit query grinding, 100-bit
///             overall. Roughly half the proof, ~2x the L0 encoding work.
/// - `Secure`: rate 1/2, unique-decoding regime (list size 1, no OOD),
///             120-bit overall soundness. Largest proof, most conservative
///             analysis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LigeritoProfile {
    #[default]
    Fast,
    Slim,
    Secure,
}

impl LigeritoProfile {
    /// L0 code rate index for this profile (`rho_0 = 2^-log_inv_rate`).
    pub fn log_inv_rate(self) -> usize {
        match self {
            Self::Fast | Self::Secure => 1,
            Self::Slim => 2,
        }
    }
    /// Round-by-round soundness target (bits) the profile's configs are derived
    /// for: every round must individually clear this level (total security =
    /// min over rounds, per the Fiat-Shamir / `soundcalc` convention).
    pub fn security_bits(self) -> usize {
        match self {
            Self::Fast | Self::Slim => 100,
            Self::Secure => 120,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Slim => "slim",
            Self::Secure => "secure",
        }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fast" => Some(Self::Fast),
            "slim" => Some(Self::Slim),
            "secure" => Some(Self::Secure),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ProverConfig {
    pub log_inv_rates: Vec<usize>,
    pub recursive_steps: usize,
    pub initial_log_msg_cols: usize,
    pub initial_log_num_interleaved: usize,
    pub initial_k: usize,
    pub recursive_log_msg_cols: Vec<usize>,
    pub recursive_ks: Vec<usize>,
    /// Per-level query counts (L0, L1, ..., L_r). Length = recursive_steps + 1.
    /// `default_config` fills these via [`udr_queries`]; for tighter
    /// (or stronger) per-level numbers, load a [`LigeritoSecurityConfig`].
    pub queries: Vec<usize>,
    /// Per-level **query-phase** PoW grinding bits (L0, L1, ..., L_r), ground
    /// post-commit/pre-queries. Length = recursive_steps + 1. Each bit here
    /// substitutes for ~1/log₂(1/(1−γ)) queries at that level.
    pub grinding_bits: Vec<usize>,
    /// Per-level **fold-challenge** PoW grinding bits (L0, ..., L_r), ground
    /// immediately before EACH of the level's fold challenges (so a level
    /// with `k` folds does `k` grinds of this many bits). Boosts the
    /// proximity-gap term, which lives on the fold challenges. Length =
    /// recursive_steps + 1.
    pub fold_grinding_bits: Vec<usize>,
    /// Per-commit-level out-of-domain samples (L0, ..., L_r), taken right
    /// after the level's Merkle root enters the transcript. `[0]` must be 0:
    /// L0 is bound by the opening's own (post-commit, random-point)
    /// evaluation claim. Length = recursive_steps + 1.
    pub ood_samples: Vec<usize>,
    /// Hash backing every Merkle commitment this prover makes (L0 and each
    /// recursive level). Comes from the `hash` field of the security config;
    /// [`Default`] is SHA-256.
    pub merkle_hash: HashKind,
}

#[derive(Clone, Debug)]
pub struct VerifierConfig {
    pub log_inv_rates: Vec<usize>,
    pub recursive_steps: usize,
    pub initial_log_msg_cols: usize,
    pub initial_log_num_interleaved: usize,
    pub initial_k: usize,
    pub recursive_log_msg_cols: Vec<usize>,
    pub recursive_ks: Vec<usize>,
    /// Per-level query counts. Length = recursive_steps + 1.
    pub queries: Vec<usize>,
    /// Per-level query-phase PoW grinding bits. Length = recursive_steps + 1.
    pub grinding_bits: Vec<usize>,
    /// Per-level fold-challenge PoW grinding bits (one grind per fold
    /// challenge of the level). Length = recursive_steps + 1.
    pub fold_grinding_bits: Vec<usize>,
    /// Per-commit-level OOD samples. Length = recursive_steps + 1.
    pub ood_samples: Vec<usize>,
    /// Hash the prover's Merkle commitments were built under. Must match the
    /// prover's — a mismatch makes every opening fail to verify, which is the
    /// correct outcome: the root commits to the hash as much as to the data.
    pub merkle_hash: HashKind,
}

/// Proximity loss `ε*` for the UDR (unique-decoding regime) analysis. It
/// would back the proximity radius off to `γ = δ/2 − ε*` (δ = 1 − ρ the
/// code's relative distance); set to `0`, so we decode to the full
/// unique-decoding radius `γ = δ/2` with no backoff. Per our paper's Appendix
/// C.3 (Theorem `ca-udr`, BCHKS25 Cor. 1.4) the proximity-gap exceptional set
/// is then `a = γ·n + 1` — length-dependent (see [`paper_thm_1_4_log_a`]), so
/// `eps_pg = 128 − log₂ a` shrinks ~1 bit per witness doubling and is
/// recovered by `fold_grinding_bits`.
pub const UDR_PROXIMITY_LOSS: f64 = 0.0;

/// Soundness (in bits) the query phase must close on its own at every level
/// (the "100 bits from queries always" policy).
const UDR_TARGET_BITS: f64 = 100.0;

/// Number of queries for 100-bit soundness in the **unique-decoding regime**
/// at rate `2^(-log_inv_rate)`: `γ = δ/2 = (1−ρ)/2`, per-query soundness
/// `log₂(1/(1−γ))` (see [`udr_per_query_bits`]). Within the unique decoding
/// radius the prover is pinned to a single codeword, so there is no list and
/// no union-bound term — queries close the full target by themselves.
/// Per-query soundness saturates below 1 bit (`γ < 1/2`), so slimmer codes
/// bottom out near `UDR_TARGET_BITS` queries: 243 at rate 1/2, 148 at 1/4,
/// 121 at 1/8, 110 at 1/16, 105 at 1/32.
pub fn udr_queries(log_inv_rate: usize) -> usize {
    assert!(log_inv_rate > 0, "log_inv_rate=0 (rate 1) has no soundness");
    let per_q = udr_per_query_bits_asymptotic(log_inv_rate);
    (UDR_TARGET_BITS / per_q).ceil() as usize
}

/// Build a sensible default Ligerito config from the upstream PCS shape.
/// `log_n` is the packed-witness log size (= `m - LOG_PACKING`); `log_batch_size`
/// and `log_inv_rate` come from `PcsParams` (Ligerito's `initial_k` matches
/// `log_batch_size` for L0 reuse; the first rate matches `log_inv_rate`).
///
/// Strategy: 3-bit recursive folds (`k_i = 3`) with **decreasing rate**
/// (one rate step per recursive level) until the residual is small (`≤ 5` bits).
/// Asserts that the chosen rate keeps `block_len ≥ udr_queries(rate)` at
/// every level; if not, bumps the rate further.
///
/// Returns `Err` when no feasible config exists (e.g. `log_n` is too small).
pub fn default_config(
    log_n: usize,
    log_batch_size: usize,
    log_inv_rate: usize,
) -> Result<ProverConfig, &'static str> {
    let initial_k = log_batch_size;
    if log_n <= initial_k {
        return Err("log_n must be > initial_k");
    }

    let mut log_inv_rates = vec![log_inv_rate];
    let mut recursive_ks = Vec::new();
    let mut recursive_log_msg_cols = Vec::new();

    let mut n_running = log_n - initial_k;
    let mut rate_running = log_inv_rate;

    // L0 feasibility check.
    {
        let block_len_log = n_running + rate_running;
        let qs = udr_queries(rate_running);
        if (1usize << block_len_log) < qs {
            return Err("L0 block_len < udr_queries — log_n too small for chosen rate");
        }
    }

    while n_running > 5 {
        let k = 3.min(n_running);
        let log_msg_cols_next = n_running - k;
        // Pick the smallest rate ≥ rate_running+1 such that block_len ≥ queries.
        let mut next_rate = rate_running + 1;
        loop {
            let bl = 1usize << (log_msg_cols_next + next_rate);
            let qs = udr_queries(next_rate);
            if bl >= qs {
                break;
            }
            next_rate += 1;
            if next_rate > 20 {
                return Err("could not find feasible recursive rate (level too deep)");
            }
        }
        recursive_log_msg_cols.push(log_msg_cols_next);
        recursive_ks.push(k);
        log_inv_rates.push(next_rate);
        n_running -= k;
        rate_running = next_rate;
    }

    if recursive_ks.is_empty() {
        return Err("log_n too small — no recursive levels for the Ligerito recursion");
    }

    let queries: Vec<usize> = log_inv_rates.iter().map(|&r| udr_queries(r)).collect();
    let n_levels = log_inv_rates.len();
    let grinding_bits = vec![0usize; n_levels];

    Ok(ProverConfig {
        log_inv_rates: log_inv_rates.clone(),
        recursive_steps: recursive_ks.len(),
        initial_log_msg_cols: log_n - initial_k,
        initial_log_num_interleaved: initial_k,
        initial_k,
        recursive_log_msg_cols,
        recursive_ks,
        queries,
        grinding_bits,
        fold_grinding_bits: vec![0usize; n_levels],
        ood_samples: vec![0usize; n_levels],
        merkle_hash: HashKind::default(),
    })
}

/// Recursion-ladder shape: per-level dims (index 0 = L0) plus the residual.
struct LadderShape {
    log_inv_rates: Vec<usize>,
    log_msg_cols: Vec<usize>,
    log_num_interleaved: Vec<usize>,
    k_recursive: Vec<usize>,
    yr_log_n: usize,
}

/// Shared shape derivation behind [`default_config`] and
/// [`LigeritoSecurityConfig::derive_profile`]: 3-bit recursive folds with the
/// rate index increasing by ≥ 1 per level, bumped further whenever the block
/// length couldn't accommodate `queries_at_rate(rate)` distinct queries.
fn derive_ladder_shape(
    log_n: usize,
    initial_k: usize,
    log_inv_rate: usize,
    queries_at_rate: &dyn Fn(usize) -> usize,
) -> Result<LadderShape, String> {
    if log_n <= initial_k {
        return Err("log_n must be > initial_k".into());
    }
    let mut shape = LadderShape {
        log_inv_rates: vec![log_inv_rate],
        log_msg_cols: vec![log_n - initial_k],
        log_num_interleaved: vec![initial_k],
        k_recursive: vec![initial_k],
        yr_log_n: 0,
    };
    let mut n_running = log_n - initial_k;
    let mut rate_running = log_inv_rate;
    if (1usize << (n_running + rate_running)) < queries_at_rate(rate_running) {
        return Err("L0 block_len < queries — log_n too small for chosen rate".into());
    }
    while n_running > 5 {
        let k = 3.min(n_running);
        let log_msg_cols_next = n_running - k;
        let mut next_rate = rate_running + 1;
        loop {
            if (1usize << (log_msg_cols_next + next_rate)) >= queries_at_rate(next_rate) {
                break;
            }
            next_rate += 1;
            if next_rate > 20 {
                return Err("could not find feasible recursive rate (level too deep)".into());
            }
        }
        shape.log_inv_rates.push(next_rate);
        shape.log_msg_cols.push(log_msg_cols_next);
        shape.log_num_interleaved.push(k);
        shape.k_recursive.push(k);
        n_running -= k;
        rate_running = next_rate;
    }
    if shape.k_recursive.len() < 2 {
        return Err("log_n too small — no recursive levels for the Ligerito recursion".into());
    }
    shape.yr_log_n = n_running;
    Ok(shape)
}

/// Embedded security-spec TOML files. The lookup table maps `(m, profile)`
/// to a TOML payload that's hash-independent (Ligerito's shape only depends
/// on `log_n = m − LOG_PACKING`). Regenerate with
/// `cargo run --release --example gen_ligerito_configs`.
macro_rules! profile_configs {
    ($($m:literal),+ $(,)?) => {
        &[
            $(
                (($m, LigeritoProfile::Fast),
                 include_str!(concat!("../../configs/ligerito/m", $m, "_fast.toml"))),
                (($m, LigeritoProfile::Slim),
                 include_str!(concat!("../../configs/ligerito/m", $m, "_slim.toml"))),
                (($m, LigeritoProfile::Secure),
                 include_str!(concat!("../../configs/ligerito/m", $m, "_secure.toml"))),
            )+
        ]
    };
}
const EMBEDDED_CONFIGS: &[((usize, LigeritoProfile), &str)] =
    profile_configs!(22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35);

/// Look up the embedded security config TOML for `(m, profile)`.
/// Returns `None` if no config has been derived for this combination yet.
pub fn embedded_security_config(m: usize, profile: LigeritoProfile) -> Option<&'static str> {
    EMBEDDED_CONFIGS.iter().find_map(|&(key, toml)| {
        if key == (m, profile) {
            Some(toml)
        } else {
            None
        }
    })
}

/// Build a `ProverConfig` for `(log_n, log_batch_size, log_inv_rate)` from
/// the embedded security TOML. **Strict**: returns `Err` if no security
/// config has been derived for `(m, log_inv_rate)`. Use this as the
/// production entry point; never silently falls back to default parameters
/// with weaker (or unverified) soundness.
///
/// For ad-hoc / testing shapes where a security spec hasn't been derived,
/// callers can use [`default_config`] explicitly — but that's
/// `#[deprecated]` outside of test code because the per-level parameters
/// haven't been audited.
pub fn prover_config_for(
    log_n: usize,
    log_batch_size: usize,
    profile: LigeritoProfile,
) -> Result<ProverConfig, String> {
    // Reclaim coin-flip: memoize the pure (log_n, log_batch_size, profile) config derivation
    // (TOML parse + soundness derivation). Circuit-determined, so caching is bit-exact.
    use std::sync::{Mutex, OnceLock};
    static MEMO: OnceLock<Mutex<Vec<((usize, usize, &'static str), ProverConfig)>>> =
        OnceLock::new();
    let key = (log_n, log_batch_size, profile.as_str());
    let memo = MEMO.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(g) = memo.lock() {
        for (k, v) in g.iter() {
            if *k == key {
                return Ok(v.clone());
            }
        }
    }
    let pv = prover_config_for_uncached(log_n, log_batch_size, profile)?;
    if let Ok(mut g) = memo.lock() {
        g.push((key, pv.clone()));
    }
    Ok(pv)
}

fn prover_config_for_uncached(
    log_n: usize,
    log_batch_size: usize,
    profile: LigeritoProfile,
) -> Result<ProverConfig, String> {
    let m = log_n + crate::pcs::LOG_PACKING;
    let toml = embedded_security_config(m, profile).ok_or_else(|| {
        format!(
            "no security config registered for (m={m}, profile={}). \
             Add a TOML at configs/ligerito/m{m}_{}.toml and register it in \
             EMBEDDED_CONFIGS, or call default_config explicitly for ad-hoc shapes.",
            profile.as_str(),
            profile.as_str(),
        )
    })?;
    let sec = LigeritoSecurityConfig::from_toml_str(toml)?;
    if sec.initial_k != log_batch_size {
        return Err(format!(
            "embedded config for (m={m}, profile={}) has \
             initial_k={} but caller requested log_batch_size={log_batch_size}",
            profile.as_str(),
            sec.initial_k
        ));
    }
    let (pv, _) = sec.to_prover_verifier_configs()?;
    Ok(pv)
}

/// Verifier-side counterpart to [`prover_config_for`]. Same strict lookup.
pub fn verifier_config_for(
    log_n: usize,
    log_batch_size: usize,
    profile: LigeritoProfile,
) -> Result<VerifierConfig, String> {
    let m = log_n + crate::pcs::LOG_PACKING;
    let toml = embedded_security_config(m, profile).ok_or_else(|| {
        format!(
            "no security config registered for (m={m}, profile={})",
            profile.as_str()
        )
    })?;
    let sec = LigeritoSecurityConfig::from_toml_str(toml)?;
    if sec.initial_k != log_batch_size {
        return Err(format!(
            "embedded config for (m={m}, profile={}) has \
             initial_k={} but caller requested log_batch_size={log_batch_size}",
            profile.as_str(),
            sec.initial_k
        ));
    }
    let (_, vc) = sec.to_prover_verifier_configs()?;
    Ok(vc)
}

/// Verifier-side counterpart to [`default_config`].
pub fn default_verifier_config(
    log_n: usize,
    log_batch_size: usize,
    log_inv_rate: usize,
) -> Result<VerifierConfig, &'static str> {
    let p = default_config(log_n, log_batch_size, log_inv_rate)?;
    Ok(VerifierConfig {
        log_inv_rates: p.log_inv_rates,
        recursive_steps: p.recursive_steps,
        initial_log_msg_cols: p.initial_log_msg_cols,
        initial_log_num_interleaved: p.initial_log_num_interleaved,
        initial_k: p.initial_k,
        recursive_log_msg_cols: p.recursive_log_msg_cols,
        recursive_ks: p.recursive_ks,
        queries: p.queries,
        grinding_bits: p.grinding_bits,
        fold_grinding_bits: p.fold_grinding_bits,
        ood_samples: p.ood_samples,
        merkle_hash: p.merkle_hash,
    })
}

// ===================================================================
// Security configuration schema
// ===================================================================
//
// Auditable, per-level spec for a Ligerito instance: query count, grinding
// bits, slack-from-Johnson, and the proximity-gap analysis the parameters
// were derived under. Designed to be (de)serializable so it can live in a
// TOML/JSON file alongside the prover/verifier code.

/// Which proximity-gap analysis a level's parameters were derived under.
/// Determines which formulas the implementation should verify against the
/// declared (η, queries, grinding) tuple.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SoundnessRegime {
    /// Unique decoding radius: γ = δ/2 (δ = 1 − ρ the code's relative
    /// distance; no proximity-loss backoff). Theorem `ca-udr` of our paper's
    /// Appendix C.3 (adapted from Ben-Sasson–Carmon–Haböck–Kopparty–Saraf
    /// "On Proximity Gaps for Reed–Solomon Codes", 2025, Corollary 1.4): the
    /// exceptional set is `a = γ·n + 1`, growing with the codeword length `n`,
    /// so the proximity-gap term is recovered per level by `fold_grinding_bits`
    /// rather than coming out 0. `eta` is `None` for this regime.
    Udr,
    /// Johnson radius with explicit slack `η` (γ = (1 − √ρ) − η) **with
    /// out-of-domain binding**. Theorem 1.5 of the same paper gives the
    /// proximity-gap exceptional set `a = O_ρ(n / η^5)`; the level's
    /// `fold_grinding_bits` should be ≥ (target_bits − log₂(q/a)).
    /// Binding to a single codeword of the (Johnson-bounded) interleaved list
    /// is via `ood_samples` explicit multilinear OOD evaluations — except at
    /// L0, where the opening's own post-commit random evaluation claim plays
    /// the OOD role (union over the list, `L·μ/q`), so `ood_samples = 0`.
    ///
    /// Note there is deliberately no plain `Johnson` variant: without OOD
    /// binding the query phase pays a union bound over the interleaved list
    /// (≈ 19–52 bits here), which our query counts do not include. A config
    /// claiming Johnson soundness without OOD accounting would be unsound.
    JohnsonOod,
}

/// Where in a level's Fiat-Shamir transcript the grinding step lands.
/// Currently only one choice; reserved for future protocol variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrindingStep {
    /// Grind happens after the level's Merkle root is observed but before
    /// query positions are sampled. Standard FRI/STARK pattern.
    PostCommitPreQueries,
}

/// Parameters for a single level in the recursive Ligerito ladder.
/// L0 = the upstream `pcs::commit` output (reused, not re-committed);
/// L1 .. L_{r−1} are the recursive commits; the final residual `yr` block
/// is described separately in [`FinalBlockConfig`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LigeritoLevelConfig {
    /// PCS rate at this level: codeword expansion factor = 2^log_inv_rate.
    pub log_inv_rate: usize,
    /// Message dimension at this level (log of number of F128 columns in
    /// the codeword). `log_msg_cols + log_inv_rate = log_2(block_len)`.
    pub log_msg_cols: usize,
    /// Log of lane width per Merkle leaf at this level. For L0 = `initial_k`;
    /// for L_i (i ≥ 1) = the previous level's k_recursive.
    pub log_num_interleaved: usize,
    /// Number of sumcheck folds taken at this level. For L0 = `initial_k`
    /// (the lane fold); for L_i (i ≥ 1) = the recursive fold k_{i−1}.
    pub k_recursive: usize,
    /// Which proximity-gap analysis the (eta, queries, grinding_bits)
    /// tuple was derived under. Determines the formulas the implementation
    /// validates against.
    pub regime: SoundnessRegime,
    /// Slack from the Johnson radius. Required for the `JohnsonOod` regime;
    /// must be `None` for `Udr`.
    pub eta: Option<f64>,
    /// Proximity loss `ε*` for the UDR radius `γ = δ/2 − ε*` (our paper
    /// App. C.3 / BCHKS25 Cor. 1.4); `0` in the shipped configs (full
    /// unique-decoding radius δ/2, no backoff). Required for `Udr`; must be
    /// `None` for `JohnsonOod`. The exceptional set is `a = γ·n + 1`,
    /// length-dependent (see [`paper_thm_1_4_log_a`]).
    #[serde(default)]
    pub proximity_loss: Option<f64>,
    /// Number of codeword position queries opened at this level (the FRI
    /// query phase). Bounds the per-query soundness term `(1−γ)^Q`.
    pub queries: usize,
    /// **Query-phase** PoW grinding bits, ground post-commit/pre-queries
    /// (see [`GrindingStep`]). Each bit substitutes for
    /// ~1/log₂(1/(1−γ)) queries at this level.
    pub grinding_bits: usize,
    /// **Fold-challenge** PoW grinding bits, ground immediately before EACH
    /// of this level's `k_recursive` fold challenges. Boosts the
    /// proximity-gap term (which lives on the fold challenges):
    /// `eps_pg + fold_grinding_bits ≥ target`.
    #[serde(default)]
    pub fold_grinding_bits: usize,
    /// Out-of-domain samples taken right after this level's commit enters
    /// the transcript (`JohnsonOod` only). Each binds the prover to a single
    /// codeword of the interleaved list via a multilinear evaluation claim.
    /// Must be 0 at L0 (bound by the opening's own post-commit evaluation
    /// claim) and ≥ 1 at deeper `JohnsonOod` levels.
    #[serde(default)]
    pub ood_samples: usize,
    /// Security target this level guarantees, post-grinding.
    pub target_security_bits: usize,
    /// Diagnostic — `log₂(q/a)` under the chosen regime. The implementation
    /// should assert this matches the formula at startup, modulo rounding.
    pub expected_eps_pg_bits: f64,
    /// Diagnostic — `Q · log₂(1/(1−γ))`. Should be ≥
    /// `target_security_bits − grinding_bits`.
    pub expected_eps_query_bits: f64,
    /// Diagnostic — OOD binding bits (`JohnsonOod` only):
    /// `s·(128 − log₂μ) − (2·log₂L − 1)` for explicit samples, or
    /// `128 − log₂L − log₂μ` for the implicit L0 binding, where `L` is the
    /// Johnson interleaved list size and `μ` the level's variable count.
    #[serde(default)]
    pub expected_eps_ood_bits: Option<f64>,
}

/// Descriptor for the final-residual block (`yr`) sent in the clear at the
/// end of the last recursive level. It has no commit and no queries, so the
/// only meaningful parameter is its dimension.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FinalBlockConfig {
    /// `log_2(|yr|)` — number of F128 values sent in the clear. The last
    /// recursive level's sumcheck stops at this dim instead of folding to 1.
    pub yr_log_n: usize,
}

/// Complete security spec for one Ligerito instance, covering a single
/// `(hash, m)` pair. Designed to round-trip cleanly via serde (TOML/JSON).
///
/// **Validation invariants** (checked by [`Self::validate`]):
/// 1. `initial_k + Σ levels[1..].k_recursive + final_block.yr_log_n == log_n`.
/// 2. Each level's `expected_eps_pg_bits` is consistent with the declared
///    regime and `eta` (within tolerance).
/// 3. Each level's `expected_eps_query_bits ≥ target_security_bits −
///    grinding_bits` (queries cover what grinding doesn't).
/// 4. `eta` is `Some` iff regime ∈ {Johnson, JohnsonOod}; `None` for Udr.
/// 5. `log_msg_cols`, `log_num_interleaved`, `k_recursive` match the
///    recursive-shape constraint (each level's input dim equals the
///    previous level's `log_msg_cols`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LigeritoSecurityConfig {
    /// Block-encoder log size: m = log₂(witness bit count).
    pub m: usize,
    /// Packed-witness log dim (`= m − LOG_PACKING = m − 7`).
    pub log_n: usize,
    /// L0 lane fold. Must equal the upstream `PcsParams::log_batch_size` so
    /// the L0 commit can be reused without re-committing.
    pub initial_k: usize,
    /// Round-by-round security target (bits): validate() asserts every error
    /// term at every round (round-by-round soundness) clears at least this
    /// much. Total security is the *minimum* over rounds — the notion that
    /// governs Fiat-Shamir security (cf. Ethereum's `soundcalc`) — so there is
    /// deliberately no whole-protocol union bound over terms.
    pub target_security_bits: usize,
    /// Identifier of the proximity-gap analysis used. Self-documents which
    /// theorem the per-level parameters were derived from. Example:
    /// `"ben_sasson_2025_thm_4_6"`.
    pub analysis_version: String,
    /// Field of the protocol. Example: `"f128"`.
    pub field: String,
    /// Hash function used by the Merkle commitments: `"sha256"` or
    /// `"blake3"`. Read via [`LigeritoSecurityConfig::merkle_hash`] and
    /// carried into the prover/verifier configs; [`validate`] rejects any
    /// other value.
    ///
    /// This selects the **Merkle** hash only. The Fiat-Shamir transcript hash
    /// is a separate, independent choice made where the challenger is built
    /// ([`crate::challenger::FsChallenger::with_hash`]) — the challenger is
    /// constructed by the caller, upstream of any PCS config, so there is
    /// deliberately no field for it here rather than one that cannot drive
    /// anything.
    ///
    /// [`validate`]: LigeritoSecurityConfig::validate
    pub hash: String,
    /// Where in the per-level FS transcript grinding is placed.
    pub grinding_step: GrindingStep,
    /// Per-level parameters, in order L0, L1, L2, ....
    pub levels: Vec<LigeritoLevelConfig>,
    /// Final residual block descriptor.
    pub final_block: FinalBlockConfig,
}

/// Default field size used for soundness analysis: `q = 2^128` (our F128).
const ANALYSIS_LOG_Q: f64 = 128.0;

/// Round a float to one decimal place. Used to round paper-predicted
/// soundness diagnostics so the generated TOMLs stay readable.
fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// Bit-level tolerance when comparing declared diagnostics
/// (`expected_eps_pg_bits` / `expected_eps_query_bits`) against the value
/// computed from the regime's formulas. Set generously enough that rounding
/// in the TOML doesn't cause spurious failures, but tightly enough that an
/// incorrect declaration of η, Q, or grinding can't slip through.
const PAPER_COMPAT_TOL_BITS: f64 = 0.6;

/// Proximity-gap exceptional set for the list-decoding (Johnson) regime, per
/// our paper's Appendix C.3 (Theorem `ca-johnson`, adapted from BCHKS25
/// Theorem 4.6). For a Reed–Solomon code of rate `ρ`, codeword length `n`,
/// and Johnson slack `η` (proximity radius `γ = 1 − √ρ − η`), the MCA error is
/// `a/|F|` with
///
///   `a = [2(m+½)^5 + 3(m+½)·γ·ρ] / (3·ρ^{3/2}) · n + (m+½)/√ρ`,
///
/// where `η = 1 − √ρ − γ` and `m = max(⌈√ρ/(2η)⌉, 3)`. Returns `log₂ a`.
///
/// This is the per-fold-step MCA error, stated for a two-row interleaved word
/// (`C ∈ F^{2×n}`). The ℓ-round lane fold of a `2^ℓ`-interleaved word adds a
/// row-union factor via App. C.3's Lemma `mca-commutes`; see
/// [`paper_johnson_log_a`].
fn paper_thm_ca_johnson_log_a(log_inv_rate: usize, eta: f64, log_msg_cols: usize) -> f64 {
    let rho = (-(log_inv_rate as f64)).exp2();
    let sqrt_rho = rho.sqrt();
    let gamma = 1.0 - sqrt_rho - eta;
    // m = ⌈√ρ/(2η)⌉ where η = 1−√ρ−γ, floored at 3.
    let m_param = ((sqrt_rho / (2.0 * eta)).ceil() as usize).max(3) as f64;
    let half = m_param + 0.5;
    let half5 = half.powi(5);
    let numerator = 2.0 * half5 + 3.0 * half * gamma * rho;
    let denominator = 3.0 * rho.powf(1.5);
    let n = ((log_msg_cols + log_inv_rate) as f64).exp2();
    let a = (numerator / denominator) * n + half / sqrt_rho;
    a.log2()
}

/// Johnson-regime proximity-gap `log₂ a` for a level, including the row-union
/// factor from our paper's Appendix C.3 (Lemma `mca-commutes`, "MCA commutes
/// with list decoding").
///
/// The base MCA error `ε = a_RLC/|F|` from [`paper_thm_ca_johnson_log_a`] is
/// stated for a two-row interleaved word (one fold step). Folding a
/// `2^ℓ`-interleaved word (ℓ = `log_num_interleaved`) over its ℓ lane-fold
/// rounds pays a row union: by the lemma, round `i` incurs `2^{ℓ-i}·ε`, so the
/// worst round (`i = 1`) pays the factor `2^{ℓ-1}` = (interleaving factor)/2.
/// We bind the per-level grinding to that worst round, returning
/// `log₂(2^{ℓ-1}·a_RLC) = log₂ a_RLC + (ℓ-1)`.
///
/// `ℓ ≤ 1` (`L ≤ 2`) means no row union; the `(ℓ-1)` penalty clamps to 0.
fn paper_johnson_log_a(
    log_inv_rate: usize,
    eta: f64,
    log_msg_cols: usize,
    log_num_interleaved: usize,
) -> f64 {
    let base = paper_thm_ca_johnson_log_a(log_inv_rate, eta, log_msg_cols);
    // Row-union factor 2^{ℓ-1} (worst round i=1 of the ℓ-round lane fold),
    // ℓ = log_num_interleaved. In bits: (ℓ-1), clamped ≥ 0.
    let row_union_penalty = (log_num_interleaved as f64 - 1.0).max(0.0);
    base + row_union_penalty
}

/// Per-query log₂(1/(1−γ)) under the Johnson regime: each query closes
/// `log_2(1/(1-γ))` bits of soundness against a γ-far adversary.
fn paper_per_query_bits(log_inv_rate: usize, eta: f64) -> f64 {
    let rho = (-(log_inv_rate as f64)).exp2();
    let gamma = 1.0 - rho.sqrt() - eta;
    (1.0 / (1.0 - gamma)).log2()
}

/// UDR proximity radius: the **maximum** allowed by our paper's App. C.3
/// (Theorem `ca-udr`, BCHKS25 Cor. 1.4), whose valid range is
/// `[δ/3, δ/2 − 3/(δ·n)]`. We take the top of the range,
///
///   `γ = δ/2 − 3/(δ·n) − ε*`,
///
/// where `δ = 1 − ρ` is the code's relative minimum distance,
/// `n = 2^(log_msg_cols + log_inv_rate)` the codeword length, and `ε*`
/// (`proximity_loss`) optional extra slack below the maximum (`0` in shipped
/// configs → exactly the maximal radius). The `3/(δ·n)` backoff is the
/// theorem-mandated minimum and shrinks with the codeword length.
fn udr_gamma(log_inv_rate: usize, log_msg_cols: usize, proximity_loss: f64) -> f64 {
    let rho = (-(log_inv_rate as f64)).exp2();
    let delta = 1.0 - rho;
    let n = ((log_msg_cols + log_inv_rate) as f64).exp2();
    delta / 2.0 - 3.0 / (delta * n) - proximity_loss
}

/// Per-query log₂(1/(1−γ)) under the UDR regime at the maximal radius
/// `γ = δ/2 − 3/(δ·n) − ε*` (see [`udr_gamma`]).
fn udr_per_query_bits(log_inv_rate: usize, log_msg_cols: usize, proximity_loss: f64) -> f64 {
    let gamma = udr_gamma(log_inv_rate, log_msg_cols, proximity_loss);
    (1.0 / (1.0 - gamma)).log2()
}

/// Asymptotic (n → ∞) UDR per-query soundness at `γ = δ/2`, dropping the
/// finite-length `3/(δ·n)` backoff. Length-agnostic — used for ladder-shape
/// feasibility and [`udr_queries`]; the shipped per-level configs use the
/// n-aware [`udr_per_query_bits`]. The dropped backoff slightly *under*-counts
/// queries, but the per-level block-length check in `derive_profile` (and the
/// `+5` feasibility padding) catch any shape that wouldn't hold the real,
/// n-aware query count.
fn udr_per_query_bits_asymptotic(log_inv_rate: usize) -> f64 {
    let rho = (-(log_inv_rate as f64)).exp2();
    let gamma = (1.0 - rho) / 2.0;
    (1.0 / (1.0 - gamma)).log2()
}

/// UDR proximity-gap exceptional set, per our paper's Appendix C.3
/// (Theorem `ca-udr`, adapted from BCHKS25 Corollary 1.4): at proximity
/// radius `γ` (here the maximal `γ = δ/2 − 3/(δ·n)`; see [`udr_gamma`]) the
/// exceptional set is
///
///   `a = γ·n + 1`,
///
/// where `n = 2^(log_msg_cols + log_inv_rate)` is the codeword length at this
/// level. The `log₂ a ≈ log₂(γ·n)` term therefore **grows with the codeword
/// length**, so larger witnesses give a smaller `eps_pg = 128 − log₂ a` and
/// need proportionally more `fold_grinding_bits` to hold a fixed target.
/// Callers add **no** row-union penalty in this regime: the unique-decoding
/// list has size 1, so (per Diamond and Gruen) MCA-commutes holds with error
/// ε directly, unlike the Johnson regime's `2^{ℓ-1}` factor. This replaced an
/// earlier length-independent `a ≤ 2/ε*` form, which did not match the paper's
/// stated bound.
fn paper_thm_1_4_log_a(log_inv_rate: usize, log_msg_cols: usize, proximity_loss: f64) -> f64 {
    let gamma = udr_gamma(log_inv_rate, log_msg_cols, proximity_loss);
    let n = ((log_msg_cols + log_inv_rate) as f64).exp2();
    (gamma * n + 1.0).log2()
}

/// Johnson-bound list size of the *interleaved* RS code at radius
/// `θ = 1 − √ρ − η`, in log₂. Independent of the interleaving factor.
///
/// Interleaving preserves relative distance — `V^{⊙m}` has the base code's
/// distance `δ = 1 − ρ` — and only enlarges the alphabet (to `q^m`). The
/// Johnson bound depends solely on (distance, radius, alphabet size), so the
/// interleaved list size at any radius *below* the Johnson radius `1 − √ρ`
/// is bounded by the very same single-code Johnson list size
///
///   `L_int ≤ L_base ≤ 1/(2·η·√ρ)`,
///
/// with no dependence on `m` and, crucially, no `L_base^r` blow-up.
///
/// The general GGR (Gopalan–Guruswami–Raghavendra, Thm 2.5) interleaved bound
/// `L_int ≤ C(b+r, r)·L_base^r` is only needed to push the list-decoding
/// radius *past* the Johnson bound toward `δ`. Ligerito deliberately sits at
/// `θ = 1 − √ρ − η`, strictly below the Johnson radius by slack `η > 0`, so
/// that regime never applies and the plain Johnson bound is both correct and
/// far tighter (it dominates GGR throughout the regime RS can reach).
fn johnson_interleaved_list_log2(log_inv_rate: usize, eta: f64) -> f64 {
    debug_assert!(
        eta > 0.0,
        "η must be > 0 to stay strictly below the Johnson radius"
    );
    let rho = (-(log_inv_rate as f64)).exp2();
    let sqrt_rho = rho.sqrt();
    let l_base = 1.0 / (2.0 * eta * sqrt_rho);
    l_base.log2()
}

/// OOD binding bits for a `JohnsonOod` level. `mu_vars` is the level's
/// multilinear variable count (`log_msg_cols + log_num_interleaved`).
///
/// - `ood_samples ≥ 1` (explicit samples): the bad event is two distinct
///   list elements agreeing on all `s` random points of `F^μ`
///   (Schwartz–Zippel, total degree ≤ μ), union over pairs:
///       bits = s·(128 − log₂ μ) − (2·log₂ L_int − 1).
/// - `ood_samples = 0` (L0's implicit binding): the opening's own evaluation
///   claim at a post-commit random point pins the prover to one claimed
///   value, so the union is over the list (not pairs):
///       bits = 128 − log₂ L_int − log₂ μ.
fn paper_ood_bits(log_inv_rate: usize, eta: f64, mu_vars: usize, ood_samples: usize) -> f64 {
    let log2_l = johnson_interleaved_list_log2(log_inv_rate, eta);
    let log2_mu = (mu_vars as f64).log2();
    if ood_samples == 0 {
        ANALYSIS_LOG_Q - log2_l - log2_mu
    } else {
        ood_samples as f64 * (ANALYSIS_LOG_Q - log2_mu) - (2.0 * log2_l - 1.0)
    }
}

impl LigeritoLevelConfig {
    /// Compute the proximity-gap and per-query soundness bits this level is
    /// expected to deliver under its declared regime. Returns
    /// `(eps_pg_bits, eps_query_bits)` where:
    ///   eps_pg_bits   = log₂(q/a) under the regime's threshold-a formula
    ///   eps_query_bits = Q · log₂(1/(1−γ))
    ///
    /// Used by [`LigeritoSecurityConfig::validate`] to assert the declared
    /// `expected_*_bits` diagnostics are consistent with the regime's
    /// canonical formulas (i.e., the config is compatible with the paper).
    pub fn paper_predicted_bits(&self) -> (f64, f64) {
        match self.regime {
            SoundnessRegime::JohnsonOod => {
                let eta = self.eta.expect("JohnsonOod must have eta");
                // App. C.3 Lemma `mca-commutes`: the ℓ-round lane fold of a
                // 2^ℓ-interleaved word (ℓ = log_num_interleaved) pays a
                // row-union factor 2^{ℓ-i} at round i; the worst round (i=1)
                // gives 2^{ℓ-1}, on top of the base ca-johnson MCA error.
                let log_a = paper_johnson_log_a(
                    self.log_inv_rate,
                    eta,
                    self.log_msg_cols,
                    self.log_num_interleaved,
                );
                let eps_pg = ANALYSIS_LOG_Q - log_a;
                // Per-query soundness WITHOUT a list union bound — the OOD
                // binding (see `paper_ood_bits`) pins the prover to a single
                // codeword of the interleaved list before queries are drawn.
                let per_q = paper_per_query_bits(self.log_inv_rate, eta);
                let eps_query = self.queries as f64 * per_q;
                (eps_pg, eps_query)
            }
            SoundnessRegime::Udr => {
                // App. C.3 Thm `ca-udr` (BCHKS25 Cor. 1.4): a = γ·n + 1 for
                // radius γ = δ/2 (ε* = 0, no backoff).
                let proximity_loss = self
                    .proximity_loss
                    .expect("Udr regime must carry proximity_loss");
                // No row-union penalty in the unique-decoding regime: the list
                // has size 1, so (per Diamond and Gruen) the MCA-commutes step
                // holds with error ε directly — the Johnson regime's 2^{ℓ-1}
                // row union is unnecessary. So eps_pg = 128 − log₂ a.
                let log_a =
                    paper_thm_1_4_log_a(self.log_inv_rate, self.log_msg_cols, proximity_loss);
                let eps_pg = ANALYSIS_LOG_Q - log_a;
                let per_q =
                    udr_per_query_bits(self.log_inv_rate, self.log_msg_cols, proximity_loss);
                let eps_query = self.queries as f64 * per_q;
                (eps_pg, eps_query)
            }
        }
    }

    /// OOD binding bits this level is expected to deliver (`JohnsonOod`
    /// only; `None` for `Udr`, where the unique-decoding list has size 1 and
    /// no binding step exists). See [`paper_ood_bits`].
    pub fn paper_predicted_ood_bits(&self) -> Option<f64> {
        match self.regime {
            SoundnessRegime::JohnsonOod => {
                let eta = self.eta.expect("JohnsonOod must have eta");
                let mu = self.log_msg_cols + self.log_num_interleaved;
                Some(paper_ood_bits(self.log_inv_rate, eta, mu, self.ood_samples))
            }
            SoundnessRegime::Udr => None,
        }
    }
}

impl LigeritoSecurityConfig {
    /// Validate that the config is internally consistent and matches the
    /// declared analysis. Returns the first violation found, if any.
    pub fn validate(&self) -> Result<(), String> {
        if self.log_n + 7 != self.m {
            return Err(format!(
                "log_n ({}) + LOG_PACKING (7) != m ({})",
                self.log_n, self.m
            ));
        }

        // Reject a `hash` we do not implement here, so a bad spelling is caught
        // at config-load time rather than silently committing under SHA-256.
        self.merkle_hash()?;

        // Recursion shape: initial_k + Σ k_recursive (L1+) + yr_log_n = log_n.
        let levels_recursive_sum: usize = self.levels.iter().skip(1).map(|lv| lv.k_recursive).sum();
        let yr_log_n = self.final_block.yr_log_n;
        if self.initial_k + levels_recursive_sum + yr_log_n != self.log_n {
            return Err(format!(
                "shape mismatch: initial_k ({}) + Σ k_recursive ({}) + yr_log_n ({}) = {} ≠ log_n ({})",
                self.initial_k,
                levels_recursive_sum,
                yr_log_n,
                self.initial_k + levels_recursive_sum + yr_log_n,
                self.log_n,
            ));
        }

        // L0 must have k_recursive = initial_k and log_num_interleaved = initial_k.
        let l0 = self
            .levels
            .first()
            .ok_or_else(|| "empty levels".to_string())?;
        if l0.k_recursive != self.initial_k {
            return Err(format!(
                "L0.k_recursive ({}) must equal initial_k ({})",
                l0.k_recursive, self.initial_k
            ));
        }
        if l0.log_num_interleaved != self.initial_k {
            return Err(format!(
                "L0.log_num_interleaved ({}) must equal initial_k ({})",
                l0.log_num_interleaved, self.initial_k
            ));
        }

        // Per-level checks.
        let mut dim_in = self.log_n;
        for (i, lv) in self.levels.iter().enumerate() {
            // Shape: log_msg_cols + log_num_interleaved = dim_in.
            if lv.log_msg_cols + lv.log_num_interleaved != dim_in {
                return Err(format!(
                    "L{i}: log_msg_cols ({}) + log_num_interleaved ({}) ≠ input dim ({dim_in})",
                    lv.log_msg_cols, lv.log_num_interleaved
                ));
            }

            // eta presence matches regime.
            match (lv.regime, lv.eta) {
                (SoundnessRegime::Udr, Some(_)) => {
                    return Err(format!("L{i}: regime=udr but eta is set"));
                }
                (SoundnessRegime::JohnsonOod, None) => {
                    return Err(format!("L{i}: regime requires eta but eta is None"));
                }
                _ => {}
            }

            // proximity_loss presence matches regime (UDR-only).
            match (lv.regime, lv.proximity_loss) {
                (SoundnessRegime::Udr, None) => {
                    return Err(format!("L{i}: regime=udr but proximity_loss is missing"));
                }
                (SoundnessRegime::Udr, Some(eps)) if eps < 0.0 => {
                    return Err(format!("L{i}: proximity_loss must be ≥ 0, got {eps}"));
                }
                (SoundnessRegime::JohnsonOod, Some(_)) => {
                    return Err(format!("L{i}: proximity_loss is only valid for regime=udr"));
                }
                _ => {}
            }

            // OOD samples match regime: UDR has no list, so no OOD; under
            // JohnsonOod every level past L0 needs explicit samples, while
            // L0 is bound by the opening's own post-commit evaluation claim.
            match lv.regime {
                SoundnessRegime::Udr if lv.ood_samples != 0 => {
                    return Err(format!(
                        "L{i}: regime=udr but ood_samples={} (unique decoding \
                         has list size 1 — no OOD binding step exists)",
                        lv.ood_samples
                    ));
                }
                SoundnessRegime::JohnsonOod if i == 0 && lv.ood_samples != 0 => {
                    return Err(format!(
                        "L0: ood_samples={} but L0 is bound by the opening's \
                         own evaluation claim (must be 0)",
                        lv.ood_samples
                    ));
                }
                SoundnessRegime::JohnsonOod if i > 0 && lv.ood_samples == 0 => {
                    return Err(format!(
                        "L{i}: regime=johnson_ood requires ood_samples ≥ 1 \
                         past L0 (the query counts assume single-codeword \
                         binding)"
                    ));
                }
                _ => {}
            }

            // OOD diagnostic matches regime + formula.
            match (lv.regime, lv.expected_eps_ood_bits) {
                (SoundnessRegime::Udr, Some(_)) => {
                    return Err(format!("L{i}: regime=udr but expected_eps_ood_bits is set"));
                }
                (SoundnessRegime::JohnsonOod, None) => {
                    return Err(format!(
                        "L{i}: regime=johnson_ood requires expected_eps_ood_bits"
                    ));
                }
                (SoundnessRegime::JohnsonOod, Some(declared)) => {
                    let pred = lv
                        .paper_predicted_ood_bits()
                        .expect("JohnsonOod has an OOD prediction");
                    if (declared - pred).abs() > PAPER_COMPAT_TOL_BITS {
                        return Err(format!(
                            "L{i}: expected_eps_ood_bits ({declared:.2}) doesn't \
                             match prediction ({pred:.2}); tolerance ±{:.2} bits.",
                            PAPER_COMPAT_TOL_BITS
                        ));
                    }
                }
                _ => {}
            }

            // Paper-compatibility: the declared expected_*_bits must agree
            // with what the regime's formula predicts (within tolerance).
            // Asserts the config was actually derived from the paper, not
            // hand-waved into compliance.
            let (pg_pred, q_pred) = lv.paper_predicted_bits();
            if (lv.expected_eps_pg_bits - pg_pred).abs() > PAPER_COMPAT_TOL_BITS {
                return Err(format!(
                    "L{i}: expected_eps_pg_bits ({:.2}) doesn't match \
                     {analysis} prediction ({:.2}); tolerance ±{:.2} bits. \
                     Re-derive Q, eta, or grinding so the declared diagnostic \
                     matches the formula.",
                    lv.expected_eps_pg_bits,
                    pg_pred,
                    PAPER_COMPAT_TOL_BITS,
                    analysis = self.analysis_version,
                ));
            }
            if (lv.expected_eps_query_bits - q_pred).abs() > PAPER_COMPAT_TOL_BITS {
                return Err(format!(
                    "L{i}: expected_eps_query_bits ({:.2}) doesn't match \
                     {analysis} prediction ({:.2}); tolerance ±{:.2} bits.",
                    lv.expected_eps_query_bits,
                    q_pred,
                    PAPER_COMPAT_TOL_BITS,
                    analysis = self.analysis_version,
                ));
            }

            // Security: queries cover the gap left by grinding.
            if lv.target_security_bits > lv.grinding_bits
                && lv.expected_eps_query_bits + 1e-3
                    < (lv.target_security_bits - lv.grinding_bits) as f64
            {
                return Err(format!(
                    "L{i}: expected_eps_query_bits ({:.2}) < target ({}) - grinding ({}) = {}",
                    lv.expected_eps_query_bits,
                    lv.target_security_bits,
                    lv.grinding_bits,
                    lv.target_security_bits - lv.grinding_bits
                ));
            }

            // Per-application proximity gap + fold-challenge grinding must
            // reach target. (The pg bad event lives on the fold challenges,
            // so only the fold grind — done before each fold challenge —
            // boosts it; the query-phase grind does not.)
            if lv.expected_eps_pg_bits + lv.fold_grinding_bits as f64 + 1e-3
                < lv.target_security_bits as f64
            {
                return Err(format!(
                    "L{i}: expected_eps_pg_bits ({:.2}) + fold_grinding ({}) < target ({})",
                    lv.expected_eps_pg_bits, lv.fold_grinding_bits, lv.target_security_bits
                ));
            }

            // OOD binding must reach target on its own (no grind covers it;
            // escalate ood_samples instead).
            if let Some(ood) = lv.expected_eps_ood_bits
                && ood + 1e-3 < lv.target_security_bits as f64
            {
                return Err(format!(
                    "L{i}: expected_eps_ood_bits ({ood:.2}) < target ({}); \
                         increase ood_samples",
                    lv.target_security_bits
                ));
            }

            if lv.target_security_bits < self.target_security_bits {
                return Err(format!(
                    "L{i}: target_security_bits ({}) < global target ({})",
                    lv.target_security_bits, self.target_security_bits
                ));
            }

            // Advance dim_in for next level: subtract k_recursive (the folds at this level).
            dim_in -= lv.k_recursive;
        }

        if dim_in != yr_log_n {
            return Err(format!(
                "after consuming all levels, dim_in ({dim_in}) ≠ yr_log_n ({yr_log_n})"
            ));
        }

        // Round-by-round soundness: each error term at each round is checked
        // against `target_security_bits` in the per-level loop above. Total
        // security is the minimum over rounds (the Fiat-Shamir-relevant notion;
        // cf. Ethereum's `soundcalc`), so there is intentionally no
        // whole-protocol union bound summed across terms.
        Ok(())
    }

    /// Mechanically derive a paper-compatible `LigeritoSecurityConfig` for
    /// `(m, log_inv_rate)` targeting `target_security_bits`, in the
    /// **unique-decoding regime** (BCHKS25 Theorem 1.4). Uses the same
    /// recursion shape as [`default_config`] and picks per-level
    /// `(proximity_loss, queries)` so that each level satisfies:
    ///
    ///   * `expected_eps_query_bits ≥ target_security_bits` (queries alone
    ///     close the target; per the "100 bits from queries always" policy).
    ///   * `expected_eps_pg_bits + fold_grinding_bits ≥ target_security_bits`.
    ///     Under Thm `ca-udr` the exceptional set is `a = γ·n + 1`
    ///     (length-dependent), so `eps_pg = 128 − log₂(γ·n+1) − log₂(log L)`
    ///     decreases with witness size; any shortfall below target is made up
    ///     by `fold_grinding_bits` (query-phase `grinding_bits` stays 0).
    ///
    /// All diagnostic fields are populated from the paper formulas so the
    /// resulting config validates strictly against [`Self::validate`].
    pub fn derive_paper_compatible(
        m: usize,
        log_inv_rate: usize,
        target_security_bits: usize,
    ) -> Result<Self, String> {
        let log_n = m
            .checked_sub(crate::pcs::LOG_PACKING)
            .ok_or_else(|| format!("m ({m}) < LOG_PACKING (7)"))?;
        let initial_k = 6usize;
        let prover = default_config(log_n, initial_k, log_inv_rate).map_err(|e| e.to_string())?;
        let r = prover.recursive_steps;
        let mut levels = Vec::with_capacity(r + 1);
        // Build per-level (log_msg_cols, log_num_interleaved, k_recursive).
        let mut log_msg_cols_per_level = Vec::with_capacity(r + 1);
        let mut log_num_interleaved_per_level = Vec::with_capacity(r + 1);
        let mut k_recursive_per_level = Vec::with_capacity(r + 1);
        // L0
        log_msg_cols_per_level.push(log_n - initial_k);
        log_num_interleaved_per_level.push(initial_k);
        k_recursive_per_level.push(initial_k);
        for i in 0..r {
            log_msg_cols_per_level.push(prover.recursive_log_msg_cols[i]);
            log_num_interleaved_per_level.push(prover.recursive_ks[i]);
            k_recursive_per_level.push(prover.recursive_ks[i]);
        }
        for i in 0..=r {
            let rate = prover.log_inv_rates[i];
            // UDR: γ = δ/2 = (1−ρ)/2 (ε* = UDR_PROXIMITY_LOSS = 0, no backoff).
            // Thm `ca-udr`'s exceptional set a = γ·n + 1 grows with the
            // codeword length, so eps_pg falls ~1 bit per witness doubling and
            // is recovered by fold_grinding_bits below.
            let proximity_loss = UDR_PROXIMITY_LOSS;
            let per_q = udr_per_query_bits(rate, log_msg_cols_per_level[i], proximity_loss);
            let queries = ((target_security_bits as f64) / per_q).ceil() as usize;
            // No row-union penalty in the unique-decoding regime (list size 1):
            // per Diamond and Gruen, MCA-commutes holds with error ε directly,
            // unlike the Johnson regime's 2^{ℓ-1} row union.
            let log_a = paper_thm_1_4_log_a(rate, log_msg_cols_per_level[i], proximity_loss);
            let eps_pg = ANALYSIS_LOG_Q - log_a;
            // Any pg shortfall is ground on the fold challenges (where the
            // pg bad event lives); 0 at the 100-bit target.
            let fold_grinding_bits =
                ((target_security_bits as f64) - eps_pg).ceil().max(0.0) as usize;
            let eps_query = queries as f64 * per_q;
            levels.push(LigeritoLevelConfig {
                log_inv_rate: rate,
                log_msg_cols: log_msg_cols_per_level[i],
                log_num_interleaved: log_num_interleaved_per_level[i],
                k_recursive: k_recursive_per_level[i],
                regime: SoundnessRegime::Udr,
                eta: None,
                proximity_loss: Some(proximity_loss),
                queries,
                grinding_bits: 0,
                fold_grinding_bits,
                ood_samples: 0,
                target_security_bits,
                expected_eps_pg_bits: round1(eps_pg),
                expected_eps_query_bits: round1(eps_query),
                expected_eps_ood_bits: None,
            });
        }
        // Final residual: yr_log_n = log_n − initial_k − Σ k_recursive
        let total_recursive: usize = prover.recursive_ks.iter().sum();
        let yr_log_n = log_n - initial_k - total_recursive;
        let cfg = Self {
            m,
            log_n,
            initial_k,
            target_security_bits,
            analysis_version: "no_row_union_over_ben_sasson_2025_cor_1_4".into(),
            field: "f128".into(),
            hash: "sha256".into(),
            grinding_step: GrindingStep::PostCommitPreQueries,
            levels,
            final_block: FinalBlockConfig { yr_log_n },
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Derive the security config for a named [`LigeritoProfile`] at witness
    /// size `m`. Each profile targets its bit level under **round-by-round
    /// soundness**: every error term (pg + fold grinding, query + query
    /// grinding, OOD) clears the target individually, and the protocol's
    /// security is the *minimum* over rounds — the notion that governs
    /// Fiat-Shamir security (cf. Ethereum's `soundcalc`), not a whole-protocol
    /// union bound over terms. The three shipped profiles:
    ///
    /// - `Fast`:   JohnsonOod, rate 1/2, η = 0.02, 100 bits per round.
    /// - `Slim`:   JohnsonOod, rate 1/4, η = 0.02, 16-bit query grinding at
    ///             every level, 100 bits per round.
    /// - `Secure`: Udr, rate 1/2, ε* = 1e-3, 120 bits per round.
    pub fn derive_profile(m: usize, profile: LigeritoProfile) -> Result<Self, String> {
        /// Johnson slack below the Johnson radius, flat across levels.
        const JOHNSON_ETA: f64 = 0.02;
        let target_bits = profile.security_bits();
        let log_inv_rate = profile.log_inv_rate();
        let query_grind: usize = match profile {
            LigeritoProfile::Slim => 16,
            LigeritoProfile::Fast | LigeritoProfile::Secure => 0,
        };
        let log_n = m
            .checked_sub(crate::pcs::LOG_PACKING)
            .ok_or_else(|| format!("m ({m}) < LOG_PACKING (7)"))?;
        let initial_k = 6usize;

        // Length-agnostic per-query estimate for ladder-shape feasibility
        // (the per-level codeword length `n` is not known until the shape is
        // fixed). UDR uses the asymptotic γ = δ/2; the actual per-level config
        // below uses the n-aware `udr_per_query_bits`.
        let per_query_bits_feas = |rate: usize| -> f64 {
            match profile {
                LigeritoProfile::Secure => udr_per_query_bits_asymptotic(rate),
                LigeritoProfile::Fast | LigeritoProfile::Slim => {
                    paper_per_query_bits(rate, JOHNSON_ETA)
                }
            }
        };

        // Shape derivation needs per-level query counts for block-length
        // feasibility before the level count (and hence the exact per-term
        // target) is known. Use a conservative target of target_bits + 5
        // (≥ log₂(3 terms · 10 levels)); the final counts are ≤ this.
        let t_feas = target_bits as f64 + 5.0;
        let queries_feas = |rate: usize| -> usize {
            ((t_feas - query_grind as f64).max(1.0) / per_query_bits_feas(rate)).ceil() as usize
        };
        let shape = derive_ladder_shape(log_n, initial_k, log_inv_rate, &queries_feas)?;
        let n_levels = shape.log_inv_rates.len();

        // Round-by-round target: every error term (pg, query, ood) at every
        // round must individually clear `target_bits`. Round-by-round soundness
        // — the notion that governs the Fiat-Shamir security of the IOP — is the
        // *minimum* security level over rounds, not the sum, so there is
        // deliberately NO `log₂(#terms)` union-bound headroom. This matches the
        // convention Ethereum's `soundcalc` uses for hash-based zkEVM IOPs
        // (total security = min over rounds). It also keeps the proximity-gap
        // fold grinding (especially L0's, the dominant prover cost) at the
        // round-by-round minimum rather than paying ~4 bits of union slack that
        // buys nothing.
        let t = target_bits as f64;

        let mut levels = Vec::with_capacity(n_levels);
        for i in 0..n_levels {
            let rate = shape.log_inv_rates[i];
            let cols = shape.log_msg_cols[i];
            let ilv = shape.log_num_interleaved[i];
            // Actual per-level per-query bits: n-aware (maximal radius) for
            // UDR, length-agnostic Johnson otherwise.
            let per_q = match profile {
                LigeritoProfile::Secure => udr_per_query_bits(rate, cols, UDR_PROXIMITY_LOSS),
                LigeritoProfile::Fast | LigeritoProfile::Slim => {
                    paper_per_query_bits(rate, JOHNSON_ETA)
                }
            };
            let queries = ((t - query_grind as f64).max(1.0) / per_q).ceil() as usize;
            if queries > (1usize << (cols + rate)) {
                return Err(format!(
                    "L{i}: {queries} queries exceed block length 2^{}",
                    cols + rate
                ));
            }
            let eps_query = queries as f64 * per_q;

            let (regime, eta, proximity_loss, eps_pg, ood_samples, eps_ood) = match profile {
                LigeritoProfile::Secure => {
                    // No row-union penalty in the unique-decoding regime (list
                    // size 1): per Diamond and Gruen, MCA-commutes holds with
                    // error ε directly (vs the Johnson regime's 2^{ℓ-1} factor).
                    let eps_pg =
                        ANALYSIS_LOG_Q - paper_thm_1_4_log_a(rate, cols, UDR_PROXIMITY_LOSS);
                    (
                        SoundnessRegime::Udr,
                        None,
                        Some(UDR_PROXIMITY_LOSS),
                        eps_pg,
                        0usize,
                        None,
                    )
                }
                LigeritoProfile::Fast | LigeritoProfile::Slim => {
                    let eps_pg = ANALYSIS_LOG_Q - paper_johnson_log_a(rate, JOHNSON_ETA, cols, ilv);
                    let mu = cols + ilv;
                    let ood_samples = if i == 0 {
                        0 // bound by the opening's own evaluation claim
                    } else {
                        (1..=8usize)
                            .find(|&s| paper_ood_bits(rate, JOHNSON_ETA, mu, s) >= t)
                            .ok_or_else(|| {
                                format!("L{i}: no OOD sample count reaches {t:.1} bits")
                            })?
                    };
                    let eps_ood = paper_ood_bits(rate, JOHNSON_ETA, mu, ood_samples);
                    (
                        SoundnessRegime::JohnsonOod,
                        Some(JOHNSON_ETA),
                        None,
                        eps_pg,
                        ood_samples,
                        Some(round1(eps_ood)),
                    )
                }
            };
            let fold_grinding_bits = (t - eps_pg).ceil().max(0.0) as usize;

            levels.push(LigeritoLevelConfig {
                log_inv_rate: rate,
                log_msg_cols: cols,
                log_num_interleaved: ilv,
                k_recursive: shape.k_recursive[i],
                regime,
                eta,
                proximity_loss,
                queries,
                grinding_bits: query_grind,
                fold_grinding_bits,
                ood_samples,
                target_security_bits: target_bits,
                expected_eps_pg_bits: round1(eps_pg),
                expected_eps_query_bits: round1(eps_query),
                expected_eps_ood_bits: eps_ood,
            });
        }

        let analysis_version = match profile {
            LigeritoProfile::Secure => "no_row_union_over_ben_sasson_2025_cor_1_4",
            LigeritoProfile::Fast | LigeritoProfile::Slim => {
                "johnson_ood_row_union_over_bchks25_thm_4_6"
            }
        };
        let cfg = Self {
            m,
            log_n,
            initial_k,
            target_security_bits: target_bits,
            analysis_version: analysis_version.into(),
            field: "f128".into(),
            hash: "sha256".into(),
            grinding_step: GrindingStep::PostCommitPreQueries,
            levels,
            final_block: FinalBlockConfig {
                yr_log_n: shape.yr_log_n,
            },
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Parse a [`LigeritoSecurityConfig`] from a TOML string and validate it.
    /// The caller is expected to embed the file contents via
    /// `include_str!("../../configs/ligerito/m29_fast.toml")` (for compile-time
    /// configs) or read it via `std::fs` (for runtime configs).
    pub fn from_toml_str(s: &str) -> Result<Self, String> {
        let cfg: Self = toml::from_str(s).map_err(|e| format!("toml parse: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Serialize the config back out to TOML. Round-trip-stable with
    /// [`from_toml_str`].
    pub fn to_toml_string(&self) -> Result<String, String> {
        toml::to_string_pretty(self).map_err(|e| format!("toml serialize: {e}"))
    }

    /// Build a `(ProverConfig, VerifierConfig)` pair from this security config.
    /// Drops the security-only fields (eta, queries, grinding, expected_*) but
    /// preserves the recursion shape so the existing prover/verifier code path
    /// works unchanged.
    pub fn to_prover_verifier_configs(&self) -> Result<(ProverConfig, VerifierConfig), String> {
        self.validate()?;
        let merkle_hash = self.merkle_hash()?;
        let log_inv_rates: Vec<usize> = self.levels.iter().map(|lv| lv.log_inv_rate).collect();
        let recursive_ks: Vec<usize> = self
            .levels
            .iter()
            .skip(1)
            .map(|lv| lv.k_recursive)
            .collect();
        let recursive_log_msg_cols: Vec<usize> = self
            .levels
            .iter()
            .skip(1)
            .map(|lv| lv.log_msg_cols)
            .collect();
        let queries: Vec<usize> = self.levels.iter().map(|lv| lv.queries).collect();
        let grinding_bits: Vec<usize> = self.levels.iter().map(|lv| lv.grinding_bits).collect();
        let fold_grinding_bits: Vec<usize> =
            self.levels.iter().map(|lv| lv.fold_grinding_bits).collect();
        let ood_samples: Vec<usize> = self.levels.iter().map(|lv| lv.ood_samples).collect();
        let prover = ProverConfig {
            log_inv_rates: log_inv_rates.clone(),
            recursive_steps: recursive_ks.len(),
            initial_log_msg_cols: self.levels[0].log_msg_cols,
            initial_log_num_interleaved: self.initial_k,
            initial_k: self.initial_k,
            recursive_log_msg_cols: recursive_log_msg_cols.clone(),
            recursive_ks: recursive_ks.clone(),
            queries: queries.clone(),
            grinding_bits: grinding_bits.clone(),
            fold_grinding_bits: fold_grinding_bits.clone(),
            ood_samples: ood_samples.clone(),
            merkle_hash,
        };
        let verifier = VerifierConfig {
            log_inv_rates: log_inv_rates.clone(),
            recursive_steps: recursive_ks.len(),
            initial_log_msg_cols: self.levels[0].log_msg_cols,
            initial_log_num_interleaved: self.initial_k,
            initial_k: self.initial_k,
            recursive_log_msg_cols,
            recursive_ks,
            queries,
            grinding_bits,
            fold_grinding_bits,
            ood_samples,
            merkle_hash,
        };
        Ok((prover, verifier))
    }

    /// The Merkle hash this config selects, parsed from its `hash` field.
    ///
    /// Errors on any spelling we do not implement rather than defaulting —
    /// a config asking for a hash that is not wired up must fail loudly, not
    /// silently produce SHA-256 proofs under a `hash = "…"` that says
    /// otherwise.
    pub fn merkle_hash(&self) -> Result<HashKind, String> {
        HashKind::parse(&self.hash).map_err(|e| format!("security config `hash`: {e}"))
    }
}

// ===================================================================
// Proof
// ===================================================================

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecursiveProof {
    /// One row per query, each of `num_interleaved` F128 entries. Rows are
    /// emitted in **sorted** query-position order so they align with the
    /// merkle multi-proof.
    pub opened_rows: Vec<Vec<F128>>,
    /// Single octopus multi-proof shared across all queries at this level.
    pub merkle_proof: Vec<Hash>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinalProof {
    /// Remaining polynomial sent in clear at the last recursive step.
    pub yr: Vec<F128>,
    /// Same sorted-by-position convention as [`RecursiveProof`].
    pub opened_rows: Vec<Vec<F128>>,
    pub merkle_proof: Vec<Hash>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LigeritoProof {
    pub initial_root: Hash,
    pub initial_proof: RecursiveProof,
    pub recursive_roots: Vec<Hash>,
    pub recursive_proofs: Vec<RecursiveProof>,
    pub final_proof: FinalProof,
    pub sumcheck_transcript: Vec<SumcheckMessage>,
    /// Per-level PoW nonces (one entry per query phase). When all
    /// `grinding_bits` are 0 (the default config), each entry is just 0
    /// and the verifier's PoW check is a no-op. `#[serde(default)]` keeps
    /// older serialized proofs that pre-date this field readable.
    #[serde(default)]
    pub grinding_nonces: Vec<u64>,
    /// Claimed multilinear OOD evaluations, flattened in transcript order
    /// (level 1's `ood_samples[1]` values, then level 2's, ...). Empty when
    /// the config takes no OOD samples (UDR profiles, legacy paths).
    #[serde(default)]
    pub ood_values: Vec<F128>,
    /// Fold-challenge PoW nonces, flattened in transcript order — one per
    /// fold challenge at every level with `fold_grinding_bits > 0`. Empty
    /// when no level fold-grinds.
    #[serde(default)]
    pub fold_grinding_nonces: Vec<u64>,
}

impl LigeritoProof {
    pub fn size_bytes(&self) -> usize {
        const ELEM: usize = core::mem::size_of::<F128>();
        let level_bytes = |p: &RecursiveProof| -> usize {
            p.opened_rows.iter().map(|r| r.len() * ELEM).sum::<usize>() + p.merkle_proof.len() * 32
        };
        let mut total = 32;
        total += self.recursive_roots.len() * 32;
        total += level_bytes(&self.initial_proof);
        for p in &self.recursive_proofs {
            total += level_bytes(p);
        }
        total += self.final_proof.yr.len() * ELEM
            + self
                .final_proof
                .opened_rows
                .iter()
                .map(|r| r.len() * ELEM)
                .sum::<usize>()
            + self.final_proof.merkle_proof.len() * 32;
        total += self.sumcheck_transcript.len() * 2 * ELEM;
        total += self.ood_values.len() * ELEM;
        total += (self.grinding_nonces.len() + self.fold_grinding_nonces.len()) * 8;
        total
    }

    /// Print a per-component breakdown of the proof size to stderr.
    pub fn print_size_breakdown(&self) {
        const ELEM: usize = core::mem::size_of::<F128>();
        let kb = |b: usize| {
            if b >= 1024 * 1024 {
                format!("{:.2} MB", b as f64 / 1024.0 / 1024.0)
            } else if b >= 1024 {
                format!("{:.1} KB", b as f64 / 1024.0)
            } else {
                format!("{} B", b)
            }
        };

        let roots_b = 32 * (1 + self.recursive_roots.len());
        let init_opened: usize = self
            .initial_proof
            .opened_rows
            .iter()
            .map(|r| r.len() * ELEM)
            .sum();
        let init_merkle: usize = self.initial_proof.merkle_proof.len() * 32;
        eprintln!(
            "  L0 (initial): opened={} ({}q × {}lanes × {}B)  merkle={}",
            kb(init_opened),
            self.initial_proof.opened_rows.len(),
            self.initial_proof
                .opened_rows
                .first()
                .map_or(0, |r| r.len()),
            ELEM,
            kb(init_merkle),
        );
        let mut total_opened = init_opened;
        let mut total_merkle = init_merkle;
        for (i, rp) in self.recursive_proofs.iter().enumerate() {
            let opened: usize = rp.opened_rows.iter().map(|r| r.len() * ELEM).sum();
            let merkle: usize = rp.merkle_proof.len() * 32;
            eprintln!(
                "  L{} (recursive): opened={} ({}q × {}lanes × {}B)  merkle={}",
                i + 1,
                kb(opened),
                rp.opened_rows.len(),
                rp.opened_rows.first().map_or(0, |r| r.len()),
                ELEM,
                kb(merkle),
            );
            total_opened += opened;
            total_merkle += merkle;
        }
        let final_opened: usize = self
            .final_proof
            .opened_rows
            .iter()
            .map(|r| r.len() * ELEM)
            .sum();
        let final_merkle: usize = self.final_proof.merkle_proof.len() * 32;
        let yr_b = self.final_proof.yr.len() * ELEM;
        eprintln!(
            "  L{} (final):  opened={} ({}q × {}lanes × {}B)  merkle={}  yr={} ({}×{}B)",
            self.recursive_proofs.len() + 1,
            kb(final_opened),
            self.final_proof.opened_rows.len(),
            self.final_proof.opened_rows.first().map_or(0, |r| r.len()),
            ELEM,
            kb(final_merkle),
            kb(yr_b),
            self.final_proof.yr.len(),
            ELEM,
        );
        total_opened += final_opened;
        total_merkle += final_merkle;
        let tx_b = self.sumcheck_transcript.len() * 2 * ELEM;
        eprintln!(
            "  TOTALS: roots={}  opened={}  merkle={}  yr={}  transcript={} ({}×2×{}B)  GRAND={}",
            kb(roots_b),
            kb(total_opened),
            kb(total_merkle),
            kb(yr_b),
            kb(tx_b),
            self.sumcheck_transcript.len(),
            ELEM,
            kb(self.size_bytes()),
        );
    }
}

// ===================================================================
// Multilinear helpers
// ===================================================================

/// Multilinear extension of `evals` at the boolean cube of dimension `n`,
/// LSB-first indexing: `eval(b_0, …, b_{n-1}) = evals[b_0 + 2·b_1 + …]`.
///
/// Partially evaluate at the first `k` variables (the LSB end): given
/// challenges `rs ∈ F^k`, returns the length-`2^{n-k}` table
/// `f(rs[0], …, rs[k-1], x_k, …, x_{n-1})`.
///
/// Matches Flock's [`build_eq_table`] LSB-first convention (and bolt-rs's
/// `partial_eval` Julia convention).
pub(crate) fn partial_eval_lsb(evals: &[F128], rs: &[F128]) -> Vec<F128> {
    let mut cur = evals.to_vec();
    for &r in rs {
        let one_plus_r = F128::ONE + r;
        let half = cur.len() / 2;
        // Pair (cur[2i], cur[2i+1]) collapses to cur[2i]·(1+r) + cur[2i+1]·r.
        // LSB-first ⇒ adjacent pairs are bit_0 = 0 vs 1.
        let mut next = Vec::with_capacity(half);
        for i in 0..half {
            next.push(cur[2 * i] * one_plus_r + cur[2 * i + 1] * r);
        }
        cur = next;
    }
    cur
}

/// Evaluate the multilinear extension of `evals` at `point` (LSB-first).
/// `point.len()` must equal `log2(evals.len())`. Test oracle for
/// `partial_eval_lsb` composition; not used in production paths.
#[cfg(test)]
pub(crate) fn eval_mle_lsb(evals: &[F128], point: &[F128]) -> F128 {
    let folded = partial_eval_lsb(evals, point);
    debug_assert_eq!(folded.len(), 1);
    folded[0]
}

// ===================================================================
// LCH novel-basis evaluations (ported from bolt-rs `fft.rs`)
// ===================================================================
//
// Same subspace-polynomial recurrence `s_{i+1}(x) = s_i(x)² + s_i(v_i)·s_i(x)`
// as Flock's `AdditiveNttF128`, but we expose the evaluation at an arbitrary
// point — which the NTT doesn't currently surface publicly. Standard basis only
// (v_i = 2^i, embedded as `F128::new(1 << i, 0)`).

#[inline]
fn next_s(s: F128, s_at_root: F128) -> F128 {
    s * s + s_at_root * s
}

/// Serial Montgomery batch inversion for the short deterministic denominator
/// vectors used by Ligerito basis induction. A zero input stays zero, matching
/// the previous element-wise `if v.is_zero() { ZERO } else { v.inv() }`
/// contract; every nonzero output occupies the same index as its input.
fn batch_inverse_or_zero(values: &[F128]) -> Vec<F128> {
    // The batch pass adds multiplications around the same single inversion for
    // a singleton, so retain the scalar path for the zero/one-element cases.
    if values.len() < 2 {
        return values
            .iter()
            .map(|&v| if v.is_zero() { F128::ZERO } else { v.inv() })
            .collect();
    }

    let mut inverses = vec![F128::ZERO; values.len()];
    // Production `s_k(v_k)` inputs are all nonzero, but preserving zero inputs
    // makes this helper exactly match the scalar expression it replaces.
    let Some(first_nonzero) = values.iter().position(|v| !v.is_zero()) else {
        return inverses;
    };
    let mut product = values[first_nonzero];
    for index in first_nonzero + 1..values.len() {
        let value = values[index];
        if value.is_zero() {
            continue;
        }
        inverses[index] = product;
        product *= value;
    }
    let mut suffix_inverse = product.inv();
    for index in (first_nonzero + 1..values.len()).rev() {
        let value = values[index];
        if value.is_zero() {
            continue;
        }
        inverses[index] *= suffix_inverse;
        suffix_inverse *= value;
    }
    // No multiply-by-one and no dead suffix update for the first nonzero.
    inverses[first_nonzero] = suffix_inverse;
    inverses
}

/// `sks_vks[k] = s_k(v_k)` for `k = 0..=log_n`. Length `log_n + 1`.
/// Only depends on `log_n` (standard basis `v_i = 2^i` is fixed), so the
/// values are circuit-determined — no challenge or witness dependence.
///
/// Micro-stack memoization: despite the "callers cache" intent, the ranked
/// prover recomputes this at dims 19/16/13/10/7 on EVERY prove (L0 induce at
/// `n1` plus the recursion loop's `n_next` levels). Same memo pattern as
/// [`prover_config_for`]; the cached value is the pure function output, so
/// the memo is bit-exact by construction (`eval_sk_at_vks_memo_matches_direct`
/// checks it anyway). `FLOCK_NO_MICRO_STACK=1` bypasses the cache and always
/// recomputes — the incumbent behavior.
pub(crate) fn eval_sk_at_vks(log_n: usize) -> Vec<F128> {
    use std::sync::{Mutex, OnceLock};
    if !crate::micro_stack_enabled() {
        return eval_sk_at_vks_uncached(log_n);
    }
    static MEMO: OnceLock<Mutex<Vec<(usize, Vec<F128>)>>> = OnceLock::new();
    let memo = MEMO.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(g) = memo.lock() {
        for (k, v) in g.iter() {
            if *k == log_n {
                return v.clone();
            }
        }
    }
    let out = eval_sk_at_vks_uncached(log_n);
    if let Ok(mut g) = memo.lock() {
        if !g.iter().any(|(k, _)| *k == log_n) {
            g.push((log_n, out.clone()));
        }
    }
    out
}

fn eval_sk_at_vks_uncached(log_n: usize) -> Vec<F128> {
    let mut sks_vks = vec![F128::ZERO; log_n + 1];
    sks_vks[0] = F128::ONE;
    if log_n == 0 {
        return sks_vks;
    }
    let mut layer: Vec<F128> = (1..=log_n).map(|i| F128::new(1u64 << i, 0)).collect();
    let mut cur_len = log_n;
    for i in 0..log_n {
        for j in 0..cur_len {
            let sk_at_vk = next_s(layer[j], sks_vks[i]);
            if j == 0 {
                sks_vks[i + 1] = sk_at_vk;
            } else {
                layer[j - 1] = sk_at_vk;
            }
        }
        cur_len -= 1;
    }
    sks_vks
}

/// Write into `basis` the **normalized** LCH novel-basis polynomials
/// `X̂_j(x) = Π_{k: bit_k(j)=1} Ŵ_k(x)` for `j ∈ [0, 2^log_n)`, each scaled by
/// `alpha`. `Ŵ_k = s_k / s_k(v_k)` is normalized to match Flock's NTT twiddles.
///
/// `sks_at_x` is a scratch buffer of length `≥ log_n`. `sks_vks` is from
/// [`eval_sk_at_vks`]; `inv_sks_vks[k] = sks_vks[k].inv()` precomputed once
/// across many queries.
fn evaluate_scaled_basis_inplace(
    sks_at_x: &mut [F128],
    basis: &mut [F128],
    sks_vks: &[F128],
    inv_sks_vks: &[F128],
    x: F128,
    alpha: F128,
) {
    let log_n = basis.len().trailing_zeros() as usize;
    debug_assert_eq!(basis.len(), 1 << log_n);
    debug_assert!(sks_at_x.len() >= log_n);
    debug_assert!(inv_sks_vks.len() > log_n);

    if log_n > 0 {
        sks_at_x[0] = x;
        for i in 1..log_n {
            sks_at_x[i] = next_s(sks_at_x[i - 1], sks_vks[i - 1]);
        }
        // Normalize: Ŵ_i(x) = s_i(x) / s_i(v_i)
        for i in 0..log_n {
            sks_at_x[i] *= inv_sks_vks[i];
        }
    }

    basis[0] = alpha;
    for k in 0..log_n {
        let s_at_x = sks_at_x[k];
        let current_len = 1 << k;
        for i in 0..current_len {
            basis[i + current_len] = s_at_x * basis[i];
        }
    }
}

/// Add one scaled novel-basis vector to `accum_basis` without materializing
/// the final doubling's upper half. `lower_basis` is exactly half the output
/// length: it owns all levels before the last one, whose live lower values are
/// consumed once to update both accumulator halves directly.
fn evaluate_scaled_basis_add_final_direct(
    sks_at_x: &mut [F128],
    lower_basis: &mut [F128],
    accum_basis: &mut [F128],
    sks_vks: &[F128],
    inv_sks_vks: &[F128],
    x: F128,
    alpha: F128,
) {
    let log_n = accum_basis.len().trailing_zeros() as usize;
    debug_assert_eq!(accum_basis.len(), 1 << log_n);
    debug_assert!(sks_at_x.len() >= log_n);
    debug_assert!(inv_sks_vks.len() > log_n);

    if log_n == 0 {
        debug_assert!(lower_basis.is_empty());
        accum_basis[0] += alpha;
        return;
    }
    let half = accum_basis.len() / 2;
    debug_assert_eq!(lower_basis.len(), half);

    sks_at_x[0] = x;
    for i in 1..log_n {
        sks_at_x[i] = next_s(sks_at_x[i - 1], sks_vks[i - 1]);
    }
    for i in 0..log_n {
        sks_at_x[i] *= inv_sks_vks[i];
    }

    lower_basis[0] = alpha;
    for k in 0..log_n - 1 {
        let s_at_x = sks_at_x[k];
        let current_len = 1 << k;
        for i in 0..current_len {
            lower_basis[i + current_len] = s_at_x * lower_basis[i];
        }
    }

    let final_s_at_x = sks_at_x[log_n - 1];
    let (accum_low, accum_high) = accum_basis.split_at_mut(half);
    for ((accum_low, accum_high), &value) in accum_low
        .iter_mut()
        .zip(accum_high.iter_mut())
        .zip(lower_basis.iter())
    {
        *accum_low += value;
        *accum_high += final_s_at_x * value;
    }
}

/// Return the exact live prefix length of a normalized LCH novel-basis vector
/// at a standard-basis point in the message domain. For `0 < q < n`, write
/// `h = bit_length(q)` and `m = 2^h`. Then `q = v_{h-1} + u` for
/// `u in span(v_0, ..., v_{h-2})`, so the normalized top factor is exactly one,
/// every factor above it is zero, and the vector is supported on `[0, m)`.
/// At zero only the constant basis element is live.
#[inline]
fn low_domain_basis_active_len(q: usize, n: usize) -> Option<usize> {
    debug_assert!(n.is_power_of_two());
    if q >= n {
        return None;
    }
    if q == 0 {
        return Some(1);
    }
    let h = usize::BITS as usize - q.leading_zeros() as usize;
    Some(1usize << h)
}

/// Build the lower half of a low-domain basis vector. The omitted next factor
/// is exactly one; callers either copy this lower half into the active upper
/// half or XOR it into both active accumulator halves. No element at or above
/// `active_len / 2` is read or written here.
fn evaluate_scaled_basis_low_domain_lower(
    sks_at_x: &mut [F128],
    lower_basis: &mut [F128],
    sks_vks: &[F128],
    inv_sks_vks: &[F128],
    q: usize,
    active_len: usize,
    alpha: F128,
) {
    debug_assert!(q > 0);
    debug_assert!(active_len.is_power_of_two());
    debug_assert!(active_len >= 2);
    let lower_len = active_len / 2;
    debug_assert!(lower_basis.len() >= lower_len);
    let lower_log = lower_len.trailing_zeros() as usize;
    debug_assert!(sks_at_x.len() >= lower_log);
    debug_assert!(inv_sks_vks.len() >= lower_log);

    if lower_log > 0 {
        debug_assert!(q <= u64::MAX as usize);
        sks_at_x[0] = F128::new(q as u64, 0);
        for i in 1..lower_log {
            sks_at_x[i] = next_s(sks_at_x[i - 1], sks_vks[i - 1]);
        }
        for i in 0..lower_log {
            sks_at_x[i] *= inv_sks_vks[i];
        }
    }

    lower_basis[0] = alpha;
    for k in 0..lower_log {
        let factor = sks_at_x[k];
        let current_len = 1usize << k;
        for i in 0..current_len {
            lower_basis[i + current_len] = factor * lower_basis[i];
        }
    }
}

/// Fully initialize a first-query accumulator from a low-domain query. The
/// active upper half is an exact copy because its normalized LCH factor is one;
/// the dead tail is explicitly zeroed because production passes an uninitialized
/// allocation here.
fn evaluate_scaled_basis_low_domain_inplace(
    sks_at_x: &mut [F128],
    basis: &mut [F128],
    sks_vks: &[F128],
    inv_sks_vks: &[F128],
    q: usize,
    alpha: F128,
) {
    let n = basis.len();
    let active_len = low_domain_basis_active_len(q, n)
        .expect("low-domain basis helper requires q < basis.len()");
    if active_len == 1 {
        basis[0] = alpha;
        basis[1..].fill(F128::ZERO);
        return;
    }

    let lower_len = active_len / 2;
    evaluate_scaled_basis_low_domain_lower(
        sks_at_x,
        basis,
        sks_vks,
        inv_sks_vks,
        q,
        active_len,
        alpha,
    );
    basis.copy_within(0..lower_len, lower_len);
    basis[active_len..].fill(F128::ZERO);
}

/// Add a non-first low-domain basis vector directly into its exact active
/// accumulator prefix. `lower_basis` remains allocated at the retained
/// dense-final size, but only `[0, active_len / 2)` is initialized or read.
fn evaluate_scaled_basis_add_low_domain_truncated(
    sks_at_x: &mut [F128],
    lower_basis: &mut [F128],
    accum_basis: &mut [F128],
    sks_vks: &[F128],
    inv_sks_vks: &[F128],
    q: usize,
    alpha: F128,
) {
    let n = accum_basis.len();
    let active_len = low_domain_basis_active_len(q, n)
        .expect("low-domain basis helper requires q < accum_basis.len()");
    if active_len == 1 {
        accum_basis[0] += alpha;
        return;
    }

    let lower_len = active_len / 2;
    debug_assert!(lower_basis.len() >= lower_len);
    evaluate_scaled_basis_low_domain_lower(
        sks_at_x,
        lower_basis,
        sks_vks,
        inv_sks_vks,
        q,
        active_len,
        alpha,
    );

    // The upper half starts at the dynamic `lower_len`, not at the full
    // accumulator's `n / 2`. Everything at `active_len..n` stays untouched.
    let (active_accum, _) = accum_basis.split_at_mut(active_len);
    let (accum_low, accum_high) = active_accum.split_at_mut(lower_len);
    for ((accum_low, accum_high), &value) in accum_low
        .iter_mut()
        .zip(accum_high.iter_mut())
        .zip(lower_basis[..lower_len].iter())
    {
        *accum_low += value;
        *accum_high += value;
    }
}

const ENV_NO_LIG_DENSE_FINAL_DIRECT: &str = "FLOCK_NO_LIG_DENSE_FINAL_DIRECT";

#[inline]
fn ranked_dense_final_direct_disabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

/// The three material dense recursive induction shapes in ranked M32 Fast.
/// L0 and L1 use the sparse-NTT path; the remaining 16-entry tail is kept on
/// the incumbent because this transformation would delete only a few KiB.
#[inline]
fn is_ranked_dense_final_direct_shape(
    log_msg_cols: usize,
    log_num_interleaved: usize,
    n_queries: usize,
    alpha_len: usize,
) -> bool {
    log_num_interleaved == 3
        && matches!(
            (log_msg_cols, n_queries, alpha_len),
            (13, 71, 7) | (10, 53, 6) | (7, 43, 6)
        )
}

#[inline]
fn ranked_dense_final_direct_selected(
    log_msg_cols: usize,
    log_num_interleaved: usize,
    n_queries: usize,
    alpha_len: usize,
    platform_supported: bool,
    disabled: bool,
) -> bool {
    platform_supported
        && !disabled
        && is_ranked_dense_final_direct_shape(
            log_msg_cols,
            log_num_interleaved,
            n_queries,
            alpha_len,
        )
}

#[cfg(test)]
std::thread_local! {
    static TEST_DENSE_FINAL_DIRECT_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_DENSE_FINAL_DIRECT_HITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Select only the three cache-resident dense induction levels on Apple
/// AArch64. Exactly `FLOCK_NO_LIG_DENSE_FINAL_DIRECT=1` restores the full
/// local-basis materialization for a same-binary official control.
#[inline]
fn ranked_dense_final_direct_enabled(
    log_msg_cols: usize,
    log_num_interleaved: usize,
    n_queries: usize,
    alpha_len: usize,
) -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_DENSE_FINAL_DIRECT_OVERRIDE.with(|slot| slot.get()) {
        if enabled {
            TEST_DENSE_FINAL_DIRECT_HITS.with(|hits| hits.set(hits.get() + 1));
        }
        return enabled;
    }

    ranked_dense_final_direct_selected(
        log_msg_cols,
        log_num_interleaved,
        n_queries,
        alpha_len,
        cfg!(all(
            target_os = "macos",
            target_arch = "aarch64",
            target_feature = "aes"
        )),
        crate::env_once_sweep!(ranked_dense_final_direct_disabled_value(
            std::env::var_os(ENV_NO_LIG_DENSE_FINAL_DIRECT).as_deref(),
        )),
    )
}

#[cfg(test)]
fn with_dense_final_direct_override<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    TEST_DENSE_FINAL_DIRECT_OVERRIDE.with(|slot| {
        struct Reset<'a> {
            slot: &'a std::cell::Cell<Option<bool>>,
            previous: Option<bool>,
        }
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.slot.set(self.previous);
            }
        }

        let previous = slot.replace(Some(enabled));
        let _reset = Reset { slot, previous };
        f()
    })
}

const ENV_NO_LIG_DENSE_LOW_DOMAIN_TRUNC: &str = "FLOCK_NO_LIG_DENSE_LOW_DOMAIN_TRUNC";

#[inline]
fn ranked_dense_low_domain_trunc_disabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

/// This optimization is a strict child of dense-final-direct: disabling or
/// missing that exact Apple/ranked selector also disables this policy. Its own
/// kill restores dense-final-direct rather than the older full materialization.
#[inline]
fn ranked_dense_low_domain_trunc_policy_selected(
    use_dense_final_direct: bool,
    disabled: bool,
) -> bool {
    use_dense_final_direct && !disabled
}

#[inline]
fn ranked_dense_low_domain_trunc_query_selected(policy: bool, q: usize, n: usize) -> bool {
    policy && q < n
}

#[cfg(test)]
std::thread_local! {
    static TEST_DENSE_LOW_DOMAIN_TRUNC_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
static TEST_DENSE_LOW_DOMAIN_TRUNC_FIRST_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
static TEST_DENSE_LOW_DOMAIN_TRUNC_ADD_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn ranked_dense_low_domain_trunc_enabled(use_dense_final_direct: bool) -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_DENSE_LOW_DOMAIN_TRUNC_OVERRIDE.with(|slot| slot.get()) {
        return ranked_dense_low_domain_trunc_policy_selected(use_dense_final_direct, !enabled);
    }

    ranked_dense_low_domain_trunc_policy_selected(
        use_dense_final_direct,
        crate::env_once_sweep!(ranked_dense_low_domain_trunc_disabled_value(
            std::env::var_os(ENV_NO_LIG_DENSE_LOW_DOMAIN_TRUNC).as_deref(),
        )),
    )
}

#[cfg(test)]
fn with_dense_low_domain_trunc_override<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    TEST_DENSE_LOW_DOMAIN_TRUNC_OVERRIDE.with(|slot| {
        struct Reset<'a> {
            slot: &'a std::cell::Cell<Option<bool>>,
            previous: Option<bool>,
        }
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.slot.set(self.previous);
            }
        }

        let previous = slot.replace(Some(enabled));
        let _reset = Reset { slot, previous };
        f()
    })
}

const ENV_NO_LIG_L2_PRUNED_SPARSE_NTT: &str = "FLOCK_NO_LIG_L2_PRUNED_SPARSE_NTT";

#[inline]
fn ranked_l2_pruned_sparse_ntt_disabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

#[cfg(test)]
std::thread_local! {
    /// Small-domain full-proof oracle policy. Production always goes through
    /// the exact ranked fingerprint below; the override only selects between
    /// the algebraically identical candidate and dense-low control arms.
    static TEST_L2_PRUNED_SPARSE_NTT_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_L2_PRUNED_SPARSE_NTT_HITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Select the rate-eight, low-eighth sparse transposed-NTT induction only for
/// ranked L2. This is a strict child of dense-final plus low-domain truncation:
/// either parent rollback also returns to the pre-candidate dense path.
#[allow(clippy::too_many_arguments)]
#[inline]
fn ranked_l2_pruned_sparse_ntt_enabled(
    config: &ProverConfig,
    log_n: usize,
    recursive_index: usize,
    log_msg_cols: usize,
    current_len: usize,
    log_num_interleaved: usize,
    n_queries: usize,
    log_inv_rate: usize,
    alpha_len: usize,
    direct_fold8_mode: bool,
) -> bool {
    let dense_low_parent = ranked_dense_low_domain_trunc_enabled(
        ranked_dense_final_direct_enabled(log_msg_cols, log_num_interleaved, n_queries, alpha_len),
    );

    #[cfg(test)]
    if let Some(enabled) = TEST_L2_PRUNED_SPARSE_NTT_OVERRIDE.with(|slot| slot.get()) {
        let selected = enabled
            && dense_low_parent
            && recursive_index == 1
            && log_inv_rate == 3
            && current_len == (1usize << log_msg_cols);
        if selected {
            TEST_L2_PRUNED_SPARSE_NTT_HITS.with(|hits| hits.set(hits.get() + 1));
        }
        return selected;
    }

    ranked_l2_pruned_sparse_ntt_selected(
        config,
        log_n,
        recursive_index,
        log_msg_cols,
        current_len,
        log_num_interleaved,
        n_queries,
        log_inv_rate,
        alpha_len,
        direct_fold8_mode,
        dense_low_parent,
        cfg!(all(
            target_os = "macos",
            target_arch = "aarch64",
            target_feature = "aes"
        )),
        crate::env_once_sweep!(ranked_l2_pruned_sparse_ntt_disabled_value(
            std::env::var_os(ENV_NO_LIG_L2_PRUNED_SPARSE_NTT).as_deref(),
        )),
    )
}

/// Pure production selector so every dynamic input, full config fingerprint,
/// parent policy, platform boundary, and literal rollback can be mutation-tested.
#[allow(clippy::too_many_arguments)]
#[inline]
fn ranked_l2_pruned_sparse_ntt_selected(
    config: &ProverConfig,
    log_n: usize,
    recursive_index: usize,
    log_msg_cols: usize,
    current_len: usize,
    log_num_interleaved: usize,
    n_queries: usize,
    log_inv_rate: usize,
    alpha_len: usize,
    direct_fold8_mode: bool,
    dense_low_parent: bool,
    platform_supported: bool,
    disabled: bool,
) -> bool {
    dense_low_parent
        && platform_supported
        && !disabled
        && direct_fold8_mode
        && log_n == 25
        && recursive_index == 1
        && log_msg_cols == 13
        && current_len == (1usize << 13)
        && log_num_interleaved == 3
        && n_queries == 71
        && log_inv_rate == 3
        && alpha_len == 7
        && config.initial_log_msg_cols == 19
        && config.initial_log_num_interleaved == 6
        && config.initial_k == 6
        && config.recursive_steps == 5
        && config.recursive_log_msg_cols.as_slice() == [16, 13, 10, 7, 4]
        && config.recursive_ks.as_slice() == [3, 3, 3, 3, 3]
        && config.log_inv_rates.as_slice() == [1, 2, 3, 4, 5, 6]
        && config.queries.as_slice() == [218, 106, 71, 53, 43, 36]
        && config.grinding_bits.as_slice() == [0, 0, 0, 0, 0, 0]
        && config.fold_grinding_bits.as_slice() == [19, 14, 11, 8, 6, 4]
        && config.ood_samples.as_slice() == [0, 1, 1, 1, 1, 1]
        && config.merkle_hash == HashKind::Blake3
}

#[cfg(test)]
fn with_l2_pruned_sparse_ntt_override<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    TEST_L2_PRUNED_SPARSE_NTT_OVERRIDE.with(|slot| {
        struct Reset<'a> {
            slot: &'a std::cell::Cell<Option<bool>>,
            previous: Option<bool>,
        }
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.slot.set(self.previous);
            }
        }

        let previous = slot.replace(Some(enabled));
        let _reset = Reset { slot, previous };
        f()
    })
}

const ENV_NO_LIG_L2_FUSED_DENSIFY: &str = "FLOCK_NO_LIG_L2_FUSED_DENSIFY";

#[inline]
fn ranked_l2_fused_densify_disabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

#[cfg(test)]
std::thread_local! {
    /// Full-proof oracle policy. The override retains the exact ranked
    /// `log_d=16, prefix_k=8` schedule while permitting the compact fixture's
    /// query count to differ from production.
    static TEST_L2_FUSED_DENSIFY_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_L2_FUSED_DENSIFY_HITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Select direct first-radix-8 materialization only as a child of the ranked
/// L2-pruned route. The independent literal kill therefore restores the
/// retained L2-pruned implementation, while either parent kill still falls
/// back through that parent's own control path.
#[inline]
fn ranked_l2_fused_densify_enabled(
    l2_pruned_parent: bool,
    log_d: usize,
    prefix_k: usize,
    n_positions: usize,
) -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_L2_FUSED_DENSIFY_OVERRIDE.with(|slot| slot.get()) {
        let selected = enabled && l2_pruned_parent && log_d == 16 && prefix_k == 8;
        if selected {
            TEST_L2_FUSED_DENSIFY_HITS.with(|hits| hits.set(hits.get() + 1));
        }
        return selected;
    }

    ranked_l2_fused_densify_selected(
        l2_pruned_parent,
        log_d,
        prefix_k,
        n_positions,
        cfg!(all(
            target_os = "macos",
            target_arch = "aarch64",
            target_feature = "aes"
        )),
        crate::env_once_sweep!(ranked_l2_fused_densify_disabled_value(
            std::env::var_os(ENV_NO_LIG_L2_FUSED_DENSIFY).as_deref(),
        )),
    )
}

/// Pure production selector for exact mutation tests. This intentionally does
/// not share the L0/L1 fused-densify gate or its rollback literal.
#[inline]
fn ranked_l2_fused_densify_selected(
    l2_pruned_parent: bool,
    log_d: usize,
    prefix_k: usize,
    n_positions: usize,
    platform_supported: bool,
    disabled: bool,
) -> bool {
    l2_pruned_parent
        && platform_supported
        && !disabled
        && log_d == 16
        && prefix_k == 8
        && n_positions == 71
}

#[cfg(test)]
fn with_l2_fused_densify_override<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    TEST_L2_FUSED_DENSIFY_OVERRIDE.with(|slot| {
        struct Reset<'a> {
            slot: &'a std::cell::Cell<Option<bool>>,
            previous: Option<bool>,
        }
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.slot.set(self.previous);
            }
        }

        let previous = slot.replace(Some(enabled));
        let _reset = Reset { slot, previous };
        f()
    })
}

const ENV_NO_LIG_L2_FUSED_FINAL5: &str = "FLOCK_NO_LIG_L2_FUSED_FINAL5";

#[inline]
fn ranked_l2_fused_final5_disabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

#[cfg(test)]
std::thread_local! {
    /// Full-proof oracle policy. As with the retained fused-densify parent,
    /// the override keeps the exact ranked transform shape but permits the
    /// compact fixture's query count to differ from production.
    static TEST_L2_FUSED_FINAL5_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_L2_FUSED_FINAL5_HITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Select the direct five-layer tail only after the retained L2 fused-densify
/// child has materialized the exact post-layer-5 domain. Its independent kill
/// restores that retained parent byte-for-byte.
#[inline]
fn ranked_l2_fused_final5_enabled(
    fused_densify_parent: bool,
    log_d: usize,
    prefix_k: usize,
    n_positions: usize,
) -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_L2_FUSED_FINAL5_OVERRIDE.with(|slot| slot.get()) {
        let selected = enabled && fused_densify_parent && log_d == 16 && prefix_k == 8;
        if selected {
            TEST_L2_FUSED_FINAL5_HITS.with(|hits| hits.set(hits.get() + 1));
        }
        return selected;
    }

    ranked_l2_fused_final5_selected(
        fused_densify_parent,
        log_d,
        prefix_k,
        n_positions,
        cfg!(all(
            target_os = "macos",
            target_arch = "aarch64",
            target_feature = "aes"
        )),
        crate::env_once_sweep!(ranked_l2_fused_final5_disabled_value(
            std::env::var_os(ENV_NO_LIG_L2_FUSED_FINAL5).as_deref(),
        )),
    )
}

#[inline]
fn ranked_l2_fused_final5_selected(
    fused_densify_parent: bool,
    log_d: usize,
    prefix_k: usize,
    n_positions: usize,
    platform_supported: bool,
    disabled: bool,
) -> bool {
    fused_densify_parent
        && platform_supported
        && !disabled
        && log_d == 16
        && prefix_k == 8
        && n_positions == 71
}

#[cfg(test)]
fn with_l2_fused_final5_override<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    TEST_L2_FUSED_FINAL5_OVERRIDE.with(|slot| {
        struct Reset<'a> {
            slot: &'a std::cell::Cell<Option<bool>>,
            previous: Option<bool>,
        }
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.slot.set(self.previous);
            }
        }

        let previous = slot.replace(Some(enabled));
        let _reset = Reset { slot, previous };
        f()
    })
}

const ENV_NO_LIG_L2_FACTORED_FINAL5: &str = "FLOCK_NO_LIG_L2_FACTORED_FINAL5";

#[inline]
fn ranked_l2_factored_final5_disabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

#[cfg(test)]
std::thread_local! {
    /// Full-proof oracle policy. The override remains a strict child of the
    /// retained direct-final-five parent while allowing the compact fixture's
    /// query count to differ from production.
    static TEST_L2_FACTORED_FINAL5_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_L2_FACTORED_FINAL5_HITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Select the Boolean-moment arithmetic tail only after the direct-final-five
/// parent is selected. Its independent kill restores that parent, not the
/// older two-pass layer-4/layer-3 route.
#[inline]
fn ranked_l2_factored_final5_enabled(
    direct_final5_parent: bool,
    log_d: usize,
    prefix_k: usize,
    n_positions: usize,
) -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_L2_FACTORED_FINAL5_OVERRIDE.with(|slot| slot.get()) {
        let selected = enabled && direct_final5_parent && log_d == 16 && prefix_k == 8;
        if selected {
            TEST_L2_FACTORED_FINAL5_HITS.with(|hits| hits.set(hits.get() + 1));
        }
        return selected;
    }

    ranked_l2_factored_final5_selected(
        direct_final5_parent,
        log_d,
        prefix_k,
        n_positions,
        cfg!(all(
            target_os = "macos",
            target_arch = "aarch64",
            target_feature = "aes"
        )),
        crate::env_once_sweep!(ranked_l2_factored_final5_disabled_value(
            std::env::var_os(ENV_NO_LIG_L2_FACTORED_FINAL5).as_deref(),
        )),
    )
}

#[inline]
fn ranked_l2_factored_final5_selected(
    direct_final5_parent: bool,
    log_d: usize,
    prefix_k: usize,
    n_positions: usize,
    platform_supported: bool,
    disabled: bool,
) -> bool {
    direct_final5_parent
        && platform_supported
        && !disabled
        && log_d == 16
        && prefix_k == 8
        && n_positions == 71
}

#[cfg(test)]
fn with_l2_factored_final5_override<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    TEST_L2_FACTORED_FINAL5_OVERRIDE.with(|slot| {
        struct Reset<'a> {
            slot: &'a std::cell::Cell<Option<bool>>,
            previous: Option<bool>,
        }
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.slot.set(self.previous);
            }
        }

        let previous = slot.replace(Some(enabled));
        let _reset = Reset { slot, previous };
        f()
    })
}

// ===================================================================
// induce_sumcheck_poly — the per-level basis-poly builder.
// ===================================================================
//
// Given Q opened rows of the previous commitment at query positions and the
// post-partial-eval challenges `v_challenges`, builds:
//   basis_poly[j] = Σ_i  α^i · Ŵ_j(q_i_field)
//   enforced_sum  = Σ_i  α^i · ⟨row_i, eq(v_challenges, ·)⟩
//
// The verifier reconstructs both independently from public inputs and checks
// the sumcheck claim Σ_j f(j) · basis_poly[j] = enforced_sum at the residual.

/// Compute just the `enforced_sum` half of [`induce_sumcheck_poly`]:
///   `enforced_sum = Σ_i eq(α, i_bin) · ⟨opened_rows[i], eq(v_challenges, ·)⟩`
/// Cheap: O(num_queries × num_interleaved). Verifier needs this at level
/// intro time (before residual challenges are known).
pub(crate) fn induce_sumcheck_enforced_sum(
    opened_rows: &[Vec<F128>],
    v_challenges: &[F128],
    queries: &[usize],
    alpha: &[F128],
) -> F128 {
    assert_eq!(opened_rows.len(), queries.len());
    let eq = build_eq_table(v_challenges);
    let n_queries = queries.len();
    let alpha_weights: Vec<F128> = if n_queries == 0 {
        Vec::new()
    } else {
        build_eq_table(alpha).into_iter().take(n_queries).collect()
    };
    let mut sum = F128::ZERO;
    for (i, row) in opened_rows.iter().enumerate() {
        debug_assert_eq!(row.len(), eq.len());
        let dot: F128 = row
            .iter()
            .zip(eq.iter())
            .map(|(&r, &e)| r * e)
            .fold(F128::ZERO, |a, v| a + v);
        sum += alpha_weights[i] * dot;
    }
    sum
}

/// **Succinct** evaluator for the induced basis poly's MLE at residual points.
/// Replaces `induce_sumcheck_poly` + `partial_eval_lsb` in the verifier:
/// instead of materializing the dense `2^log_msg_cols` basis_poly, evaluates
/// its MLE directly using the closed-form identity:
///   `MLE(basis_poly)(p) = Σ_i α^i · Π_k (1 + p[k] · (1 + Ŵ_k(q_i)))`
/// where each `q_i` is the field embedding of `queries[i]`.
///
/// `ris_for_basis` is the fixed prefix of the residual point (the ris range
/// that would have been passed to `partial_eval_lsb(basis_poly, ris_for_basis)`).
/// Length must be `log_msg_cols - yr_log_n`. The function returns evaluations
/// at `2^yr_log_n` points: `ris_for_basis ++ y_bits` for `y ∈ [0, 2^yr_log_n)`.
///
/// Cost: O(num_queries × yr_log_n × 2^yr_log_n + num_queries × log_msg_cols),
/// vs the dense path's O(num_queries × log_msg_cols × 2^log_msg_cols). At m=30
/// L0 with 221 queries, log_msg_cols=17, yr_log_n=4: ~18k ops vs ~500M ops.
/// `⌈log₂ n⌉`. Number of bits needed to index `n` items. Used to size the
/// per-level `alpha` slice for the eq-tensor basis-induction combination.
#[inline]
pub(crate) fn ceil_log2(n: usize) -> usize {
    if n <= 1 {
        0
    } else {
        (n - 1).ilog2() as usize + 1
    }
}

pub(crate) fn induce_sumcheck_evaluate_at_residual(
    log_msg_cols: usize,
    sks_vks: &[F128],
    queries: &[usize],
    alpha: &[F128],
    ris_for_basis: &[F128],
    yr_log_n: usize,
) -> Vec<F128> {
    use crate::lincheck::build_eq_table;
    use rayon::prelude::*;
    assert_eq!(ris_for_basis.len() + yr_log_n, log_msg_cols);
    let n_queries = queries.len();
    let yr_len = 1usize << yr_log_n;

    // Per-query weights are the eq-tensor coefficients `eq(α, i_bin)` for
    // `i ∈ {0,1}^{⌈log₂ n_queries⌉}` (LSB-first), padded with zeros for
    // indices ≥ n_queries. Replaces the legacy α^i Vandermonde scheme;
    // soundness bound goes from `Q/q` (univariate S-Z) to `⌈log₂ Q⌉/q`
    // (multilinear S-Z), matching the rest of the multilinear protocol.
    let alpha_pows: Vec<F128> = if n_queries == 0 {
        Vec::new()
    } else {
        let table = build_eq_table(alpha);
        debug_assert!(table.len() >= n_queries);
        table.into_iter().take(n_queries).collect()
    };

    let inv_sks_vks: Vec<F128> = sks_vks
        .iter()
        .map(|&v| if v.is_zero() { F128::ZERO } else { v.inv() })
        .collect();

    let prefix_len = ris_for_basis.len();

    // Per-query precomputation: Ŵ_k(q) for all k, then split into prefix
    // product (fixed scalar) and suffix Ŵ values (varied per y).
    struct PerQuery {
        prefix_prod: F128,
        suffix_w: Vec<F128>, // length = yr_log_n
    }
    let compute_query = |&q: &usize| -> PerQuery {
        let q_field = F128::new(q as u64, 0);
        // Compute s_k(q_field) recursively, then normalize by 1/s_k(v_k).
        let mut sks_at_x = Vec::with_capacity(log_msg_cols.max(1));
        if log_msg_cols > 0 {
            sks_at_x.push(q_field);
            for k in 1..log_msg_cols {
                sks_at_x.push(next_s(sks_at_x[k - 1], sks_vks[k - 1]));
            }
            for k in 0..log_msg_cols {
                sks_at_x[k] *= inv_sks_vks[k];
            }
        }
        // Prefix product: Π_{k<prefix_len} (1 + ris[k] · (1 + Ŵ_k(q)))
        let mut prefix_prod = F128::ONE;
        for k in 0..prefix_len {
            prefix_prod *= F128::ONE + ris_for_basis[k] * (F128::ONE + sks_at_x[k]);
        }
        let suffix_w = if log_msg_cols > prefix_len {
            sks_at_x[prefix_len..].to_vec()
        } else {
            Vec::new()
        };
        PerQuery {
            prefix_prod,
            suffix_w,
        }
    };
    // This runs once per recursion level over tiny verify-sized inputs
    // (`queries` ≈ tens; `yr_len` ≤ 2^5 since the residual folds to ≤5 bits), so
    // a rayon dispatch per level costs more than the field work itself (measured
    // ~0.47 ms serial vs ~0.75 ms parallel for the whole residual eval at m=30).
    // Stay serial below the crossover — mirror of merkle.rs's `SERIAL_LEVEL_NODES`.
    const PAR_FLOOR: usize = 1024;
    let per_query: Vec<PerQuery> = if n_queries > PAR_FLOOR {
        queries.par_iter().map(compute_query).collect()
    } else {
        queries.iter().map(compute_query).collect()
    };

    // For each residual position y, accumulate the suffix product per query.
    let compute_y = |y: usize| -> F128 {
        let mut sum = F128::ZERO;
        for i in 0..n_queries {
            let pq = &per_query[i];
            let mut suffix_prod = F128::ONE;
            for j in 0..yr_log_n {
                let p_j = if (y >> j) & 1 == 1 {
                    F128::ONE
                } else {
                    F128::ZERO
                };
                suffix_prod *= F128::ONE + p_j * (F128::ONE + pq.suffix_w[j]);
            }
            sum += alpha_pows[i] * pq.prefix_prod * suffix_prod;
        }
        sum
    };
    if yr_len > PAR_FLOOR {
        (0..yr_len).into_par_iter().map(compute_y).collect()
    } else {
        (0..yr_len).map(compute_y).collect()
    }
}

/// `queries` are **0-indexed** codeword positions. `q_field = F128::new(q, 0)`.
///
/// Parallel: each thread takes a chunk of queries, builds a partial basis_poly
/// accumulator + partial enforced_sum, then we reduce. The per-query work
/// (eq-dot + LCH novel-basis expansion) is independent of other queries.
pub(crate) fn induce_sumcheck_poly(
    log_msg_cols: usize,
    sks_vks: &[F128],
    opened_rows: &[Vec<F128>],
    v_challenges: &[F128],
    queries: &[usize],
    alpha: &[F128],
) -> (Vec<F128>, F128) {
    use rayon::prelude::*;
    let n = 1usize << log_msg_cols;
    let n_queries = queries.len();
    assert_eq!(opened_rows.len(), n_queries);
    debug_assert_eq!(
        v_challenges.len(),
        opened_rows
            .first()
            .map(|r| r.len().trailing_zeros() as usize)
            .unwrap_or(0)
    );

    let eq = build_eq_table(v_challenges); // length 2^v_challenges.len() = num_interleaved

    // Per-query weights are the eq-tensor coefficients `eq(α, i_bin)` for
    // `i ∈ {0,1}^{⌈log₂ n_queries⌉}` (LSB-first), truncated to the first
    // `n_queries` indices. Replaces the legacy α^i Vandermonde scheme;
    // matches the multilinear S-Z structure used by the lane fold.
    let alpha_pows: Vec<F128> = if n_queries == 0 {
        Vec::new()
    } else {
        let table = build_eq_table(alpha);
        debug_assert!(table.len() >= n_queries);
        table.into_iter().take(n_queries).collect()
    };

    // Precompute inv_sks_vks once across all queries and threads.
    let inv_sks_vks = batch_inverse_or_zero(sks_vks);
    let use_dense_final_direct =
        ranked_dense_final_direct_enabled(log_msg_cols, v_challenges.len(), n_queries, alpha.len());
    let use_dense_low_domain_trunc = ranked_dense_low_domain_trunc_enabled(use_dense_final_direct);

    // Per-worker chunked accumulation: each worker accumulates a partial
    // basis_poly (length n) and a partial enforced_sum, then we reduce.
    // With a live E-core helper pool the same query chunks drain through the
    // shared P+E queue instead — one chunk per potential worker, so the four
    // UTILITY-QoS helpers claim query chunks the main pool would otherwise
    // serialize behind its own. Grouping queries differently across
    // accumulators cannot change bytes: every query contributes the same
    // scaled basis vector and dot product, and the cross-chunk merge is a
    // GF(2^128) XOR sum. `FLOCK_NO_LIG_INDUCE_HETERO=1` (exactly `"1"`)
    // restores the incumbent main-pool split as the same-binary A/B control.
    let helper_threads = if lig_induce_hetero_enabled() {
        crate::epool::epool().map_or(0, rayon::ThreadPool::current_num_threads)
    } else {
        0
    };
    // Keep 16 induction chunks independently of the generic epool engagement
    // floor: enough claims for four helpers without inflating the serial
    // partial reduce below by more than two extra length-n passes.
    let n_threads = if helper_threads > 0 {
        (rayon::current_num_threads().max(1) + helper_threads).max(16)
    } else {
        rayon::current_num_threads().max(1)
    };
    let chunk_size = (n_queries + n_threads - 1) / n_threads.max(1);

    let chunk_partial = |t: usize| -> (Vec<F128>, F128) {
        {
            let start = t * chunk_size;
            let end = (start + chunk_size).min(n_queries);
            if start >= end {
                // Empty marker: contributes nothing, skipped in the reduce
                // (previously a length-n zeroed vec that was allocated,
                // filled, and XOR-added for no effect).
                return (Vec::new(), F128::ZERO);
            }
            // Both per-thread buffers are uninit-sound. The control writes all
            // `n` local slots; final-direct writes its allocated lower `n/2`
            // slots before reading them; low-domain truncation writes and reads
            // only its exact local prefix. `accum_basis` is fully initialized
            // by the chunk's FIRST query: the control writes every doubling,
            // while low-domain truncation writes its active prefix then zeroes
            // the dead tail. Later queries only update initialized accumulator
            // slots. Seeding this way is algebraically identical to zero-init +
            // XOR-add and deletes one full-buffer RMW pass per worker.
            let mut accum_basis = crate::alloc_uninit_f128_vec(n);
            let mut local_basis =
                crate::alloc_uninit_f128_vec(if use_dense_final_direct { n / 2 } else { n });
            let mut sks_at_x = vec![F128::ZERO; log_msg_cols.max(1)];
            let mut local_sum = F128::ZERO;

            for i in start..end {
                let row = &opened_rows[i];
                let q = queries[i];
                let ap = alpha_pows[i];

                let dot: F128 = row
                    .iter()
                    .zip(eq.iter())
                    .map(|(&r, &e)| r * e)
                    .fold(F128::ZERO, |a, v| a + v);
                local_sum += dot * ap;

                let q_field = F128::new(q as u64, 0);
                let truncate_low_domain =
                    ranked_dense_low_domain_trunc_query_selected(use_dense_low_domain_trunc, q, n);
                if i == start {
                    if truncate_low_domain {
                        #[cfg(test)]
                        TEST_DENSE_LOW_DOMAIN_TRUNC_FIRST_HITS
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        evaluate_scaled_basis_low_domain_inplace(
                            &mut sks_at_x,
                            &mut accum_basis,
                            sks_vks,
                            &inv_sks_vks,
                            q,
                            ap,
                        );
                    } else {
                        evaluate_scaled_basis_inplace(
                            &mut sks_at_x,
                            &mut accum_basis,
                            sks_vks,
                            &inv_sks_vks,
                            q_field,
                            ap,
                        );
                    }
                    continue;
                }
                if use_dense_final_direct {
                    if truncate_low_domain {
                        #[cfg(test)]
                        TEST_DENSE_LOW_DOMAIN_TRUNC_ADD_HITS
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        evaluate_scaled_basis_add_low_domain_truncated(
                            &mut sks_at_x,
                            &mut local_basis,
                            &mut accum_basis,
                            sks_vks,
                            &inv_sks_vks,
                            q,
                            ap,
                        );
                    } else {
                        evaluate_scaled_basis_add_final_direct(
                            &mut sks_at_x,
                            &mut local_basis,
                            &mut accum_basis,
                            sks_vks,
                            &inv_sks_vks,
                            q_field,
                            ap,
                        );
                    }
                } else {
                    evaluate_scaled_basis_inplace(
                        &mut sks_at_x,
                        &mut local_basis,
                        sks_vks,
                        &inv_sks_vks,
                        q_field,
                        ap,
                    );
                    for (acc, &v) in accum_basis.iter_mut().zip(local_basis.iter()) {
                        *acc += v;
                    }
                }
            }
            (accum_basis, local_sum)
        }
    };
    let partials: Vec<(Vec<F128>, F128)> = if helper_threads > 0 {
        let mut slots: Vec<Option<(Vec<F128>, F128)>> = (0..n_threads).map(|_| None).collect();
        // Raw address rather than `SyncPtr` because the slot type is not
        // `Copy` (same aliasing contract as the stripe fill's `as usize`).
        let slots_addr = slots.as_mut_ptr() as usize;
        crate::epool::run_hetero_chunks(n_threads, |t| {
            // SAFETY: the queue claims each `t` exactly once; each slot is
            // written by its unique claimant and published by the join.
            unsafe {
                (slots_addr as *mut Option<(Vec<F128>, F128)>)
                    .add(t)
                    .write(Some(chunk_partial(t)));
            }
        });
        slots
            .into_iter()
            .map(|s| s.expect("hetero queue ran every chunk"))
            .collect()
    } else {
        (0..n_threads).into_par_iter().map(chunk_partial).collect()
    };

    // Reduce across threads: seed with the first non-empty partial (a move —
    // deletes the zero-seeded output buffer and its redundant first XOR-add
    // pass), then fold the rest in. Zero-query calls keep the zeroed-output
    // behavior of the original.
    let mut iter = partials.into_iter().filter(|(lb, _)| !lb.is_empty());
    let (mut basis_poly, mut enforced_sum) = match iter.next() {
        Some(first) => first,
        None => return (vec![F128::ZERO; n], F128::ZERO),
    };
    for (lb, ls) in iter {
        for (acc, &v) in basis_poly.iter_mut().zip(lb.iter()) {
            *acc += v;
        }
        enforced_sum += ls;
    }

    (basis_poly, enforced_sum)
}

/// One prepared multiplier of the fused three-layer transpose: the PMULL
/// constant form on AES aarch64, the plain field element elsewhere.
#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
type Fused3Twiddle = crate::field::gf2_128::aarch64::ConstPrep;
#[cfg(not(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little")))]
type Fused3Twiddle = F128;

/// The seven twiddles of block `block` of the three-layer group rooted at
/// `layer` (`layer`, then its two and four children), prepared.
#[inline]
fn fused3_twiddle_row(ntt: &AdditiveNttF128, layer: usize, block: usize) -> [Fused3Twiddle; 7] {
    let mut tw = [F128::ZERO; 7];
    tw[0] = ntt.twiddle(layer, block);
    for s in 0..2 {
        tw[1 + s] = ntt.twiddle(layer + 1, 2 * block + s);
    }
    for s in 0..4 {
        tw[3 + s] = ntt.twiddle(layer + 2, 4 * block + s);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    {
        use core::arch::aarch64::uint64x2_t;
        use crate::field::gf2_128::aarch64::const_prep;
        // Prepare each shared multiplier once per block, outside the rows.
        // SAFETY: AES is enabled. F128 is two u64 limbs; little-endian
        // layout maps lo/hi to vector lanes 0/1 without padding.
        unsafe { tw.map(|t| const_prep(core::mem::transmute::<F128, uint64x2_t>(t))) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little")))]
    {
        tw
    }
}

/// Every block's prepared row of the group rooted at `layer`, built afresh
/// (the per-call path, and the fill of [`fused3_twiddles_cached`]).
fn fused3_twiddles_uncached(ntt: &AdditiveNttF128, layer: usize) -> Vec<[Fused3Twiddle; 7]> {
    (0..1usize << layer).map(|block| fused3_twiddle_row(ntt, layer, block)).collect()
}

/// Largest group root kept by [`fused3_twiddles_cached`]: at most 2^10
/// blocks (224 KiB of prepared rows) per kept `(dim, layer)`.
const FUSED3_TW_CACHE_MAX_LAYER: usize = 10;

/// [`fused3_twiddles_uncached`] kept per `(dim, layer)` for the shared
/// standard NTTs (see `AdditiveNttF128::shared_standard_dim`), whose
/// twiddles never change, so the kept rows are the ones a fresh build
/// returns. At most one table per `(dim <= 20, layer <= 10)` slot.
/// `None` (build per call) for any other NTT, a larger root, or with
/// `FLOCK_NO_RECOMPUTE_CACHE` set.
fn fused3_twiddles_cached(ntt: &AdditiveNttF128, layer: usize) -> Option<&'static [[Fused3Twiddle; 7]]> {
    const DIMS: usize = 21;
    if !crate::recompute_cache_enabled() || layer > FUSED3_TW_CACHE_MAX_LAYER {
        return None;
    }
    let dim = ntt.shared_standard_dim()?;
    if dim >= DIMS || layer + 3 > dim {
        return None;
    }
    static TABLES: std::sync::OnceLock<
        [[std::sync::OnceLock<Box<[[Fused3Twiddle; 7]]>>; FUSED3_TW_CACHE_MAX_LAYER + 1]; DIMS],
    > = std::sync::OnceLock::new();
    let tables = TABLES.get_or_init(|| {
        std::array::from_fn(|_| std::array::from_fn(|_| std::sync::OnceLock::new()))
    });
    Some(&tables[dim][layer].get_or_init(|| fused3_twiddles_uncached(ntt, layer).into_boxed_slice()))
}

/// Apply three consecutive transpose layers in one read/write pass. `layer`
/// is the lowest (root-most) of the three; the transpose executes forward
/// layers `layer+2`, `layer+1`, then `layer`.
/// Kill switch for Slice 2 C2/sparse-NTT/window NEON `ConstPrep` kernels and
/// fused 1-pass C2 L1/L2 factored tails (`FLOCK_NO_PCS_C2_NEON=1` restores the
/// incumbent scalar/multi-pass paths). Read once per process.
#[inline]
pub(super) fn pcs_c2_neon_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_PCS_C2_NEON").is_none())
}

/// Kill switch for Slice 3 PCS optimizations (zero-spill batched `fold_banked_slots4_prep64`,
/// `mul_const_prep_xor` in `densify_c2_windows_prepared_first_3layer`, pure-NEON
/// `tensor_algebra_transpose`, 2x unrolled `compose_fold_byte_table`/`w_state`, and
/// post-increment `ldp`/`stp` sumcheck fold kernels). `FLOCK_NO_PCS_SLICE3=1` restores
/// Slice 2 behavior. Read once per process.
#[inline]
pub(super) fn pcs_slice3_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_PCS_SLICE3").is_none())
}

/// Kill switch for Slice 4 PCS optimizations (in-register NEON `invert_local_staged`,
/// zero-spill post-inc `fold_quad64`, C2/sparse-NTT Rayon min-len & small-serial trims,
/// 2-row `eor3` `final_3layer_low_half`, and dual-chunk shared-`eq_lo` OOD `round0_factorized_eq`).
/// `FLOCK_NO_PCS_SLICE4=1` restores Slice 3A behavior. Read once per process.
#[inline]
pub(super) fn pcs_slice4_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_PCS_SLICE4").is_none())
}

/// Kill switch for Slice 5 specialized L1/L2 recursive commit forward NTT
/// (`FLOCK_NO_PCS_L1L2_NTT=1` restores `AdditiveNttF128::forward_transform_interleaved_from_message_fused3*`).
/// Read once per process.
#[inline]
fn pcs_l1l2_ntt_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_PCS_L1L2_NTT").is_none())
}

/// Kill switch for Slice 6 specialized L3/L4/L5 fused-from-message forward NTT
/// (`FLOCK_NO_PCS_L345_NTT=1` restores `replicate_message_fill` + generic NTT).
#[inline]
fn pcs_l345_ntt_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_PCS_L345_NTT").is_none())
}

/// Kill switch for Slice 7 pure-CPU PCS open optimizations (`FLOCK_NO_PCS_SLICE7=1`):
/// zero-spill hoisted `transpose_forward_ntt_fused_3layer` + small-serial, direct-to-`combined_basis`
/// C2 merge (`materialize_add_into`), and flat 6-task `rs::prove_batched` tail overlapping `build_eq_split`.
#[inline]
pub(super) fn pcs_slice7_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_PCS_SLICE7").is_none())
}

/// Kill switch for Slice 8 pure-CPU PCS open optimizations (`FLOCK_NO_PCS_SLICE8=1`):
/// `sc_rec`/OOD zero-alloc stack partials + L3 lazy-OOD serial, L3 hetero NTT (`run_hetero_chunks`),
/// L1 `n_split=8` MT tail split, and finer L2 (`sub_log=8`) / L3 (`sub_log=7`) hetero Merkle subtrees.
#[inline]
pub(super) fn pcs_slice8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_PCS_SLICE8").is_none())
}

fn transpose_forward_ntt_fused_3layer(
    ntt: &AdditiveNttF128,
    data: &mut [F128],
    log_d: usize,
    layer: usize,
) {
    use rayon::prelude::*;

    // Read once per group, not per product; an in-process diagnostic can ablate
    // this fold without changing the transpose schedule or prepared twiddles.
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    let pmull_fold = crate::env_once_sweep!(std::env::var_os("FLOCK_NO_TRANSPOSE_PAIR_PMULL").is_none());
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    let fuse_xor = pmull_fold && pcs_c2_neon_enabled();

    type Twiddle = Fused3Twiddle;

    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little")))]
    #[inline(always)]
    fn butterfly(values: &mut [F128; 8], a: usize, b: usize, twiddle: Twiddle) {
        let sum = values[a] + values[b];
        values[a] = sum;
        values[b] = twiddle * sum + values[b];
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    #[inline(always)]
    fn butterfly_pair(
        values: &mut [F128; 8],
        a: [usize; 2],
        b: [usize; 2],
        tw: [Twiddle; 2],
        pmull_fold: bool,
        fuse_xor: bool,
    ) {
        use core::arch::aarch64::{uint64x2_t, veorq_u64};
        use crate::field::gf2_128::aarch64::{
            mul_const_pair_prep, mul_const_pair_prep_pmull, mul_const_prep_xor,
        };

        if fuse_xor {
            // SAFETY: AES is enabled; F128 matches uint64x2_t in little-endian layout.
            unsafe {
                let a0 = core::mem::transmute::<F128, uint64x2_t>(values[a[0]]);
                let a1 = core::mem::transmute::<F128, uint64x2_t>(values[a[1]]);
                let b0 = core::mem::transmute::<F128, uint64x2_t>(values[b[0]]);
                let b1 = core::mem::transmute::<F128, uint64x2_t>(values[b[1]]);
                let s0 = veorq_u64(a0, b0);
                let s1 = veorq_u64(a1, b1);
                let nb0 = mul_const_prep_xor(tw[0], s0, b0);
                let nb1 = mul_const_prep_xor(tw[1], s1, b1);
                values[a[0]] = core::mem::transmute::<uint64x2_t, F128>(s0);
                values[a[1]] = core::mem::transmute::<uint64x2_t, F128>(s1);
                values[b[0]] = core::mem::transmute::<uint64x2_t, F128>(nb0);
                values[b[1]] = core::mem::transmute::<uint64x2_t, F128>(nb1);
            }
            return;
        }
        let bottom = [values[b[0]], values[b[1]]];
        let sums = [values[a[0]] + bottom[0], values[a[1]] + bottom[1]];
        // SAFETY: AES is enabled. F128 is two u64 limbs; little-endian
        // layout maps lo/hi to vector lanes 0/1 without padding.
        let products = unsafe {
            let x0 = core::mem::transmute::<F128, uint64x2_t>(sums[0]);
            let x1 = core::mem::transmute::<F128, uint64x2_t>(sums[1]);
            let products = if pmull_fold {
                mul_const_pair_prep_pmull(tw[0], x0, tw[1], x1)
            } else {
                mul_const_pair_prep(tw[0], x0, tw[1], x1)
            };
            products.map(|p| core::mem::transmute::<uint64x2_t, F128>(p))
        };
        values[a[0]] = sums[0];
        values[a[1]] = sums[1];
        values[b[0]] = products[0] + bottom[0];
        values[b[1]] = products[1] + bottom[1];
    }

    let num_blocks = 1usize << layer;
    let block_size = 1usize << (log_d - layer);
    let eighth = block_size >> 3;
    let eighth_log = log_d - layer - 3;
    let row_mask = eighth - 1;
    // `FLOCK_NO_RECOMPUTE_CACHE`: the rows of a standard NTT are kept per
    // `(dim, layer)`; any other NTT builds them here as before.
    let built: Vec<[Twiddle; 7]>;
    let twiddles: &[[Twiddle; 7]] = match fused3_twiddles_cached(ntt, layer) {
        Some(kept) => kept,
        None => {
            built = fused3_twiddles_uncached(ntt, layer);
            &built
        }
    };
    debug_assert_eq!(twiddles.len(), num_blocks);

    // Flatten `(block, row)` into one Rayon range. This keeps all cores busy
    // even for the final few large blocks without opening nested parallel
    // regions, which caused long-tail scheduler stalls in this phase.
    let data_ptr = data.as_mut_ptr() as usize;
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    if fuse_xor && pcs_slice7_enabled() {
        use core::arch::aarch64::{uint64x2_t, veorq_u64, vld1q_u64, vst1q_u64};
        use crate::field::gf2_128::aarch64::{ConstPrep, mul_const_prep_xor};

        // Zero-spill 1-row hoisted-twiddle kernel: holds 8 data Q-regs + 14 twiddle Q-regs = 22 Q-regs.
        #[inline(never)]
        #[target_feature(enable = "aes")]
        unsafe fn run_fused3_tile_1row(
            ptr: *mut F128,
            base: usize,
            eighth: usize,
            n_rows: usize,
            tw: &[ConstPrep; 7],
        ) {
            unsafe {
                let (t0, t1, t2, t3, t4, t5, t6) = (tw[0], tw[1], tw[2], tw[3], tw[4], tw[5], tw[6]);
                #[inline(always)]
                unsafe fn bfy(a: &mut uint64x2_t, b: &mut uint64x2_t, t: ConstPrep) {
                    unsafe {
                        let s = veorq_u64(*a, *b);
                        let nb = mul_const_prep_xor(t, s, *b);
                        *a = s;
                        *b = nb;
                    }
                }
                let mut p0 = ptr.add(base);
                let mut p1 = p0.add(eighth);
                let mut p2 = p1.add(eighth);
                let mut p3 = p2.add(eighth);
                let mut p4 = p3.add(eighth);
                let mut p5 = p4.add(eighth);
                let mut p6 = p5.add(eighth);
                let mut p7 = p6.add(eighth);
                let mut rem = n_rows;
                while rem != 0 {
                    let mut x0 = vld1q_u64(p0.cast());
                    let mut x1 = vld1q_u64(p1.cast());
                    let mut x2 = vld1q_u64(p2.cast());
                    let mut x3 = vld1q_u64(p3.cast());
                    let mut x4 = vld1q_u64(p4.cast());
                    let mut x5 = vld1q_u64(p5.cast());
                    let mut x6 = vld1q_u64(p6.cast());
                    let mut x7 = vld1q_u64(p7.cast());
                    bfy(&mut x0, &mut x1, t3);
                    bfy(&mut x2, &mut x3, t4);
                    bfy(&mut x4, &mut x5, t5);
                    bfy(&mut x6, &mut x7, t6);
                    bfy(&mut x0, &mut x2, t1);
                    bfy(&mut x1, &mut x3, t1);
                    bfy(&mut x4, &mut x6, t2);
                    bfy(&mut x5, &mut x7, t2);
                    bfy(&mut x0, &mut x4, t0);
                    bfy(&mut x1, &mut x5, t0);
                    bfy(&mut x2, &mut x6, t0);
                    bfy(&mut x3, &mut x7, t0);
                    vst1q_u64(p0.cast(), x0);
                    vst1q_u64(p1.cast(), x1);
                    vst1q_u64(p2.cast(), x2);
                    vst1q_u64(p3.cast(), x3);
                    vst1q_u64(p4.cast(), x4);
                    vst1q_u64(p5.cast(), x5);
                    vst1q_u64(p6.cast(), x6);
                    vst1q_u64(p7.cast(), x7);
                    p0 = p0.add(1);
                    p1 = p1.add(1);
                    p2 = p2.add(1);
                    p3 = p3.add(1);
                    p4 = p4.add(1);
                    p5 = p5.add(1);
                    p6 = p6.add(1);
                    p7 = p7.add(1);
                    rem -= 1;
                }
            }
        }

        let total_rows = num_blocks * eighth;
        if total_rows <= 512 {
            // Serial fast path for <= 4096 F128 (<= 64 KiB): zero Rayon launch overhead.
            unsafe {
                let ptr = data_ptr as *mut F128;
                for block in 0..num_blocks {
                    run_fused3_tile_1row(
                        ptr,
                        block * block_size,
                        eighth,
                        eighth,
                        twiddles.get_unchecked(block),
                    );
                }
            }
            return;
        }
        let tile_rows = eighth.min(16);
        let tiles_per_block = eighth / tile_rows;
        let total_tiles = num_blocks * tiles_per_block;
        (0..total_tiles)
            .into_par_iter()
            .with_min_len(small_ntt_min_jobs(tile_rows * 8))
            .for_each(|tid| {
                let block = tid / tiles_per_block;
                let row = (tid % tiles_per_block) * tile_rows;
                // SAFETY: each `(block, tile)` owns disjoint rows `row..row+tile_rows` across all 8 eighths.
                unsafe {
                    run_fused3_tile_1row(
                        data_ptr as *mut F128,
                        block * block_size + row,
                        eighth,
                        tile_rows,
                        twiddles.get_unchecked(block),
                    );
                }
            });
        return;
    }
    (0..num_blocks * eighth)
        .into_par_iter()
        .with_min_len(small_ntt_min_jobs(8))
        .for_each(|job| {
        // `eighth` is always a power of two. Spell out the quotient/remainder
        // so rustc does not emit UDIV+MSUB in every eight-value row job.
        let block = job >> eighth_log;
        let row = job & row_mask;
        let base = block * block_size + row;
        let mut values = [F128::ZERO; 8];
        // SAFETY: each `(block,row)` owns the eight distinct positions
        // `base + i*eighth`, and different jobs never overlap.
        unsafe {
            let ptr = data_ptr as *mut F128;
            for (i, value) in values.iter_mut().enumerate() {
                *value = *ptr.add(base + i * eighth);
            }
            let tw = &twiddles[block];
            #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
            {
                for half in 0..2 {
                    butterfly_pair(
                        &mut values,
                        [4 * half, 4 * half + 2],
                        [4 * half + 1, 4 * half + 3],
                        [tw[3 + 2 * half], tw[4 + 2 * half]],
                        pmull_fold,
                        fuse_xor,
                    );
                }
                for half in 0..2 {
                    butterfly_pair(
                        &mut values,
                        [4 * half, 4 * half + 1],
                        [4 * half + 2, 4 * half + 3],
                        [tw[1 + half]; 2],
                        pmull_fold,
                        fuse_xor,
                    );
                }
                for pair in 0..2 {
                    butterfly_pair(
                        &mut values,
                        [2 * pair, 2 * pair + 1],
                        [2 * pair + 4, 2 * pair + 5],
                        [tw[0]; 2],
                        pmull_fold,
                        fuse_xor,
                    );
                }
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little")))]
            {
                for pair in 0..4 {
                    butterfly(&mut values, 2 * pair, 2 * pair + 1, tw[3 + pair]);
                }
                for half in 0..2 {
                    butterfly(&mut values, 4 * half, 4 * half + 2, tw[1 + half]);
                    butterfly(&mut values, 4 * half + 1, 4 * half + 3, tw[1 + half]);
                }
                for i in 0..4 {
                    butterfly(&mut values, i, i + 4, tw[0]);
                }
            }
            for (i, &value) in values.iter().enumerate() {
                *ptr.add(base + i * eighth) = value;
            }
        }
    });
}

/// Final three transpose layers when the caller retains only the low half.
/// The first two layers still contribute to both root inputs, but the root
/// butterfly's retained output is just `top = a + b`. Its discarded output
/// `bottom = t * (a + b) + b` therefore needs neither the field product nor
/// the store. The four writes per row cover exactly `data[..data.len() / 2]`.
fn transpose_forward_ntt_fused_final_3layer_low_half(
    ntt: &AdditiveNttF128,
    data: &mut [F128],
    log_d: usize,
) {
    use rayon::prelude::*;

    #[cfg(test)]
    TEST_TRUNCATED_FINAL_NTT_HITS.with(|hits| hits.set(hits.get() + 1));

    #[inline(always)]
    fn butterfly(values: &mut [F128; 8], a: usize, b: usize, twiddle: F128) {
        let sum = values[a] + values[b];
        values[a] = sum;
        values[b] = twiddle * sum + values[b];
    }

    assert!(log_d >= 3);
    assert_eq!(data.len(), 1usize << log_d);
    let eighth = data.len() >> 3;
    let mut layer_1_twiddles = [F128::ZERO; 2];
    let mut layer_2_twiddles = [F128::ZERO; 4];
    for (block, twiddle) in layer_1_twiddles.iter_mut().enumerate() {
        *twiddle = ntt.twiddle(1, block);
    }
    for (block, twiddle) in layer_2_twiddles.iter_mut().enumerate() {
        *twiddle = ntt.twiddle(2, block);
    }

    let data_ptr = data.as_mut_ptr() as usize;
    (0..eighth)
        .into_par_iter()
        .with_min_len(small_ntt_min_jobs(8))
        .for_each(|row| {
        let mut values = [F128::ZERO; 8];
        // SAFETY: each row owns the eight positions `row + i*eighth`.
        // Different rows never overlap. Only positions i=0..4 are written;
        // together those positions are exactly the retained low half.
        unsafe {
            let ptr = data_ptr as *mut F128;
            for (i, value) in values.iter_mut().enumerate() {
                *value = *ptr.add(row + i * eighth);
            }
            for pair in 0..4 {
                butterfly(&mut values, 2 * pair, 2 * pair + 1, layer_2_twiddles[pair]);
            }
            for half in 0..2 {
                butterfly(&mut values, 4 * half, 4 * half + 2, layer_1_twiddles[half]);
                butterfly(
                    &mut values,
                    4 * half + 1,
                    4 * half + 3,
                    layer_1_twiddles[half],
                );
            }
            for i in 0..4 {
                *ptr.add(row + i * eighth) = values[i] + values[i + 4];
            }
        }
    });
}

/// Ranked variant of [`transpose_forward_ntt_fused_final_3layer_low_half`]
/// that also computes the ordinary introduction message against `f`.
///
/// Each retained quarter is one contiguous `eighth`-sized segment. Processing
/// even/odd rows together therefore produces four exact adjacent basis pairs:
/// `(segment + row, segment + row + 1)` for segments 0 through 3. Those are
/// precisely the pairs consumed by [`round_msg_lsb`], so the message adds no
/// second read of the just-written low half.
fn transpose_forward_ntt_fused_final_3layer_low_half_with_round_msg(
    ntt: &AdditiveNttF128,
    data: &mut [F128],
    log_d: usize,
    f: &[F128],
) -> SumcheckMessage {
    use rayon::prelude::*;

    #[inline(always)]
    fn butterfly(values: &mut [F128; 8], a: usize, b: usize, twiddle: F128) {
        let sum = values[a] + values[b];
        values[a] = sum;
        values[b] = twiddle * sum + values[b];
    }

    #[inline(always)]
    unsafe fn retained_row(
        ptr: *mut F128,
        row: usize,
        eighth: usize,
        layer_1_twiddles: &[F128; 2],
        layer_2_twiddles: &[F128; 4],
    ) -> [F128; 4] {
        let mut values = [F128::ZERO; 8];
        for (i, value) in values.iter_mut().enumerate() {
            // SAFETY: established by the caller's disjoint paired-row range.
            *value = unsafe { *ptr.add(row + i * eighth) };
        }
        for pair in 0..4 {
            butterfly(&mut values, 2 * pair, 2 * pair + 1, layer_2_twiddles[pair]);
        }
        for half in 0..2 {
            butterfly(&mut values, 4 * half, 4 * half + 2, layer_1_twiddles[half]);
            butterfly(
                &mut values,
                4 * half + 1,
                4 * half + 3,
                layer_1_twiddles[half],
            );
        }
        [
            values[0] + values[4],
            values[1] + values[5],
            values[2] + values[6],
            values[3] + values[7],
        ]
    }

    assert!(log_d >= 4);
    assert_eq!(data.len(), 1usize << log_d);
    assert_eq!(f.len(), data.len() >> 1);
    let eighth = data.len() >> 3;
    assert!(eighth.is_multiple_of(2));
    let mut layer_1_twiddles = [F128::ZERO; 2];
    let mut layer_2_twiddles = [F128::ZERO; 4];
    for (block, twiddle) in layer_1_twiddles.iter_mut().enumerate() {
        *twiddle = ntt.twiddle(1, block);
    }
    for (block, twiddle) in layer_2_twiddles.iter_mut().enumerate() {
        *twiddle = ntt.twiddle(2, block);
    }

    let data_ptr = data.as_mut_ptr() as usize;
    let (u_0, u_2) = (0..eighth / 2)
        .into_par_iter()
        .with_min_len(small_ntt_min_jobs(16))
        .map(|row_pair| {
            let even_row = 2 * row_pair;
            let odd_row = even_row + 1;
            let mut local_u_0 = F128::ZERO;
            let mut local_u_2 = F128::ZERO;
            // SAFETY: every job owns the 16 distinct inputs for its paired
            // rows and the eight retained outputs at those same row offsets.
            unsafe {
                let ptr = data_ptr as *mut F128;
                let even =
                    retained_row(ptr, even_row, eighth, &layer_1_twiddles, &layer_2_twiddles);
                let odd = retained_row(ptr, odd_row, eighth, &layer_1_twiddles, &layer_2_twiddles);
                for segment in 0..4 {
                    let even_index = segment * eighth + even_row;
                    *ptr.add(even_index) = even[segment];
                    *ptr.add(even_index + 1) = odd[segment];
                    let f_0 = f[even_index];
                    let f_1 = f[even_index + 1];
                    local_u_0 += f_0 * even[segment];
                    local_u_2 += (f_0 + f_1) * (even[segment] + odd[segment]);
                }
            }
            (local_u_0, local_u_2)
        })
        .reduce(
            || (F128::ZERO, F128::ZERO),
            |(a_0, a_2), (b_0, b_2)| (a_0 + b_0, a_2 + b_2),
        );
    SumcheckMessage { u_0, u_2 }
}

#[derive(Clone, Copy)]
struct L0FactoredFinal3Constants {
    a: F128,
    d: F128,
    a_plus_d: F128,
    b: F128,
}

/// Five-product composition of the retained layers-2,1,0 transpose row.
/// The ordinary butterfly control spends four layer-2 and four layer-1
/// products. Standard additive-NTT identities eliminate the zero twiddles
/// and share `A*p1`, `(A+D)*p3`, and `D*p2` across retained outputs.
#[inline(always)]
fn l0_factored_final3_retained_row(
    values: [F128; 8],
    constants: L0FactoredFinal3Constants,
) -> [F128; 4] {
    let [x0, x1, x2, x3, x4, x5, x6, x7] = values;
    let p0 = x0 + x1;
    let p1 = x2 + x3;
    let p2 = x4 + x5;
    let p3 = x6 + x7;
    let x = constants.a * p1;
    let y = constants.a_plus_d * p3;
    let z = constants.d * p2;
    let q3 = x + x3;
    let q5 = z + x5;
    let q7 = y + x7;
    let t0 = p0 + p1;
    let t1 = x1 + q3;
    let t2 = p2 + p3;
    let t3 = q5 + q7;

    [
        t0 + t2,
        t1 + t3,
        p1 + (constants.b * t2 + p3),
        q3 + (constants.b * t3 + q7),
    ]
}

/// Exact ranked child of
/// [`transpose_forward_ntt_fused_final_3layer_low_half_with_round_msg`].
/// Only the retained-row algebra changes; paired row ownership, stores, the
/// ordinary message products, and reduction order stay byte-identical.
fn transpose_forward_ntt_factored_final_3layer_low_half_with_round_msg(
    ntt: &AdditiveNttF128,
    data: &mut [F128],
    log_d: usize,
    f: &[F128],
) -> SumcheckMessage {
    use rayon::prelude::*;

    #[cfg(test)]
    TEST_L0_FACTORED_FINAL3_HITS.with(|hits| hits.set(hits.get() + 1));

    assert!(log_d >= 4);
    assert_eq!(data.len(), 1usize << log_d);
    assert_eq!(f.len(), data.len() >> 1);
    let eighth = data.len() >> 3;
    assert!(eighth.is_multiple_of(2));

    let layer_1_twiddles = [ntt.twiddle(1, 0), ntt.twiddle(1, 1)];
    let layer_2_twiddles: [F128; 4] =
        core::array::from_fn(|block| ntt.twiddle(2, block));
    assert_eq!(layer_1_twiddles[0], F128::ZERO);
    assert_eq!(layer_2_twiddles[0], F128::ZERO);
    assert_eq!(
        layer_2_twiddles[3],
        layer_2_twiddles[1] + layer_2_twiddles[2]
    );
    let constants = L0FactoredFinal3Constants {
        a: layer_2_twiddles[1],
        d: layer_2_twiddles[2],
        a_plus_d: layer_2_twiddles[3],
        b: layer_1_twiddles[1],
    };

    let data_ptr = data.as_mut_ptr() as usize;
    let (u_0, u_2) = (0..eighth / 2)
        .into_par_iter()
        .with_min_len(small_ntt_min_jobs(16))
        .map(|row_pair| {
            let even_row = 2 * row_pair;
            let odd_row = even_row + 1;
            let mut local_u_0 = F128::ZERO;
            let mut local_u_2 = F128::ZERO;
            // SAFETY: every job owns the 16 distinct inputs for its paired
            // rows and the eight retained outputs at those same row offsets.
            unsafe {
                let ptr = data_ptr as *mut F128;
                let even = l0_factored_final3_retained_row(
                    core::array::from_fn(|i| *ptr.add(even_row + i * eighth)),
                    constants,
                );
                let odd = l0_factored_final3_retained_row(
                    core::array::from_fn(|i| *ptr.add(odd_row + i * eighth)),
                    constants,
                );
                for segment in 0..4 {
                    let even_index = segment * eighth + even_row;
                    *ptr.add(even_index) = even[segment];
                    *ptr.add(even_index + 1) = odd[segment];
                    let f_0 = f[even_index];
                    let f_1 = f[even_index + 1];
                    local_u_0 += f_0 * even[segment];
                    local_u_2 += (f_0 + f_1) * (even[segment] + odd[segment]);
                }
            }
            (local_u_0, local_u_2)
        })
        .reduce(
            || (F128::ZERO, F128::ZERO),
            |(a_0, a_2), (b_0, b_2)| (a_0 + b_0, a_2 + b_2),
        );
    SumcheckMessage { u_0, u_2 }
}

/// Transposed forward additive NTT, `Fᵀ`, in place over `2^log_d` coefficients.
/// Forward butterfly is `M=[[1,t],[1,t+1]]`; transpose `Mᵀ=[[1,1],[t,t+1]]` is
/// `s=a+b; top=s; bot=t·s+b`, applied in **reverse** layer order. (Baseline:
/// one parallel sweep per layer.) Three adjacent layers are fused so each
/// eight-value row group crosses memory once instead of three times.
/// Minimum rayon job count for the transpose-NTT layer kernels, given how
/// many field elements one job touches. Each layer's butterflies are
/// independent and exact, so the split cannot change any value; it only stops
/// rayon from cutting a small transform (the recursive-level C2
/// materializations are 2^9..2^17 elements) into per-element tasks whose
/// scheduling costs more than the work. `FLOCK_NO_SMALL_NTT_MIN_LEN=1` (exact
/// '1') restores the unbounded split.
#[inline]
fn small_ntt_min_jobs(elems_per_job: usize) -> usize {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        std::env::var_os("FLOCK_NO_SMALL_NTT_MIN_LEN").as_deref() != Some(std::ffi::OsStr::new("1"))
    });
    if on {
        (SMALL_NTT_MIN_ELEMS / elems_per_job.max(1)).max(1)
    } else {
        1
    }
}

/// Field elements per rayon job in the transpose-NTT layer kernels.
const SMALL_NTT_MIN_ELEMS: usize = 4096;

fn transpose_forward_ntt(ntt: &AdditiveNttF128, data: &mut [F128], log_d: usize) {
    use rayon::prelude::*;
    debug_assert_eq!(data.len(), 1usize << log_d);
    debug_assert!(log_d <= ntt.log_domain_size());
    let n_threads = rayon::current_num_threads().max(1);
    let mut remaining = log_d;
    while remaining >= 3 {
        let layer = remaining - 3;
        transpose_forward_ntt_fused_3layer(ntt, data, log_d, layer);
        remaining -= 3;
    }
    for layer in (0..remaining).rev() {
        let num_blocks = 1usize << layer;
        let block_size = 1usize << (log_d - layer);
        let bsh = block_size >> 1;
        if num_blocks >= n_threads {
            data.par_chunks_mut(block_size)
                .with_min_len(small_ntt_min_jobs(block_size))
                .enumerate()
                .for_each(|(block, chunk)| {
                    let t = ntt.twiddle(layer, block);
                    let (top, bot) = chunk.split_at_mut(bsh);
                    for (a_ref, b_ref) in top.iter_mut().zip(bot.iter_mut()) {
                        let a = *a_ref;
                        let b = *b_ref;
                        let s = a + b;
                        *a_ref = s;
                        *b_ref = t * s + b;
                    }
                });
        } else {
            for block in 0..num_blocks {
                let t = ntt.twiddle(layer, block);
                let chunk = &mut data[block * block_size..(block + 1) * block_size];
                let (top, bot) = chunk.split_at_mut(bsh);
                top.par_iter_mut()
                    .zip(bot.par_iter_mut())
                    .with_min_len(small_ntt_min_jobs(2))
                    .for_each(|(a_ref, b_ref)| {
                        let a = *a_ref;
                        let b = *b_ref;
                        let s = a + b;
                        *a_ref = s;
                        *b_ref = t * s + b;
                    });
            }
        }
    }
}

/// Exact ranked top-level induction shape. It transforms a 2^20 rate-two
/// codeword, keeps 2^19 coefficients, folds 64 lanes, and batches 218 opens.
#[inline]
fn is_ranked_induce_truncated_final_ntt_shape(
    log_msg_cols: usize,
    log_inv_rate: usize,
    log_num_interleaved: usize,
    n_queries: usize,
    alpha_len: usize,
) -> bool {
    log_msg_cols == 19
        && log_inv_rate == 1
        && log_num_interleaved == 6
        && n_queries == 218
        && alpha_len == 8
}

#[cfg(test)]
std::thread_local! {
    static TEST_TRUNCATED_FINAL_NTT_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_TRUNCATED_FINAL_NTT_HITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    static TEST_INDUCE_FUSED_MSG_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_INDUCE_FUSED_MSG_HITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    static TEST_L0_FACTORED_FINAL3_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_L0_FACTORED_FINAL3_HITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[inline]
fn use_ranked_induce_truncated_final_ntt(
    log_msg_cols: usize,
    log_inv_rate: usize,
    log_num_interleaved: usize,
    n_queries: usize,
    alpha_len: usize,
) -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_TRUNCATED_FINAL_NTT_OVERRIDE.with(|slot| slot.get()) {
        return enabled;
    }

    cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && is_ranked_induce_truncated_final_ntt_shape(
            log_msg_cols,
            log_inv_rate,
            log_num_interleaved,
            n_queries,
            alpha_len,
        )
        && crate::env_once_sweep!(std::env::var_os("FLOCK_NO_LIG_INDUCE_TRUNCATED_NTT").is_none())
}

/// Enable the fused final-transpose/ordinary-message pass only at the exact
/// ranked top-level induction shape. The separate opt-out keeps the incumbent
/// truncated transpose followed by [`round_msg_lsb`] available for rollback.
#[inline]
fn use_ranked_induce_fused_msg(
    log_msg_cols: usize,
    log_inv_rate: usize,
    log_num_interleaved: usize,
    n_queries: usize,
    alpha_len: usize,
    f_len: usize,
) -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_INDUCE_FUSED_MSG_OVERRIDE.with(|slot| slot.get()) {
        // Small-domain full-proof oracle policy. It may relax only the ranked
        // shape; the truncated parent and exact witness length remain hard
        // requirements, so the test child cannot create a new route.
        return enabled
            && f_len == (1usize << log_msg_cols)
            && use_ranked_induce_truncated_final_ntt(
                log_msg_cols,
                log_inv_rate,
                log_num_interleaved,
                n_queries,
                alpha_len,
            );
    }

    is_ranked_induce_truncated_final_ntt_shape(
        log_msg_cols,
        log_inv_rate,
        log_num_interleaved,
        n_queries,
        alpha_len,
    ) && f_len == (1usize << log_msg_cols)
        && use_ranked_induce_truncated_final_ntt(
            log_msg_cols,
            log_inv_rate,
            log_num_interleaved,
            n_queries,
            alpha_len,
        )
        && crate::env_once_sweep!(std::env::var_os("FLOCK_NO_LIG_INDUCE_FUSED_MSG").is_none())
}

/// Independent literal-`1` rollback for the five-product L0 final-three row.
/// The child never broadens either of its incumbent parents: production must
/// already have selected both the truncated final group and fused message.
pub const ENV_NO_LIG_L0_FACTORED_FINAL3: &str = "FLOCK_NO_LIG_L0_FACTORED_FINAL3";

fn l0_factored_final3_value_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("1"))
}

#[inline]
fn select_ranked_l0_factored_final3(
    log_msg_cols: usize,
    log_inv_rate: usize,
    log_num_interleaved: usize,
    n_queries: usize,
    alpha_len: usize,
    f_len: usize,
    truncated_parent: bool,
    fused_msg_parent: bool,
    platform_supported: bool,
    candidate_enabled: bool,
) -> bool {
    truncated_parent
        && fused_msg_parent
        && platform_supported
        && candidate_enabled
        && is_ranked_induce_truncated_final_ntt_shape(
            log_msg_cols,
            log_inv_rate,
            log_num_interleaved,
            n_queries,
            alpha_len,
        )
        && f_len == (1usize << log_msg_cols)
}

#[inline]
fn use_ranked_l0_factored_final3(
    log_msg_cols: usize,
    log_inv_rate: usize,
    log_num_interleaved: usize,
    n_queries: usize,
    alpha_len: usize,
    f_len: usize,
    truncated_parent: bool,
    fused_msg_parent: bool,
) -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_L0_FACTORED_FINAL3_OVERRIDE.with(|slot| slot.get()) {
        // As above, the test-only policy can relax the production fingerprint
        // but cannot broaden either incumbent parent.
        return enabled && truncated_parent && fused_msg_parent;
    }
    let enabled = l0_factored_final3_value_enabled(
        std::env::var_os(ENV_NO_LIG_L0_FACTORED_FINAL3).as_deref(),
    );

    select_ranked_l0_factored_final3(
        log_msg_cols,
        log_inv_rate,
        log_num_interleaved,
        n_queries,
        alpha_len,
        f_len,
        truncated_parent,
        fused_msg_parent,
        cfg!(all(
            target_os = "macos",
            target_arch = "aarch64",
            target_feature = "aes"
        )),
        enabled,
    )
}

#[cfg(test)]
fn with_truncated_final_ntt_override<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    TEST_TRUNCATED_FINAL_NTT_OVERRIDE.with(|slot| {
        struct Reset<'a> {
            slot: &'a std::cell::Cell<Option<bool>>,
            previous: Option<bool>,
        }
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.slot.set(self.previous);
            }
        }

        let previous = slot.replace(Some(enabled));
        let _reset = Reset { slot, previous };
        f()
    })
}

#[cfg(test)]
fn with_l0_factored_final3_override<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    TEST_L0_FACTORED_FINAL3_OVERRIDE.with(|slot| {
        struct Reset<'a> {
            slot: &'a std::cell::Cell<Option<bool>>,
            previous: Option<bool>,
        }
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.slot.set(self.previous);
            }
        }

        let previous = slot.replace(Some(enabled));
        let _reset = Reset { slot, previous };
        f()
    })
}

#[cfg(test)]
fn with_induce_fused_msg_override<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    TEST_INDUCE_FUSED_MSG_OVERRIDE.with(|slot| {
        struct Reset<'a> {
            slot: &'a std::cell::Cell<Option<bool>>,
            previous: Option<bool>,
        }
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.slot.set(self.previous);
            }
        }

        let previous = slot.replace(Some(enabled));
        let _reset = Reset { slot, previous };
        f()
    })
}

/// `Fᵀ`-based fast path for [`induce_sumcheck_poly`]: scatter per-query weights
/// into the codeword domain, apply `Fᵀ`, keep the low `2^log_msg_cols` outputs.
/// Byte-identical output to [`induce_sumcheck_poly`].
pub(crate) fn induce_sumcheck_poly_via_ntt(
    log_msg_cols: usize,
    log_inv_rate: usize,
    opened_rows: &[Vec<F128>],
    v_challenges: &[F128],
    queries: &[usize],
    alpha: &[F128],
) -> (Vec<F128>, F128) {
    let (basis, enforced_sum, intro_msg) = induce_sumcheck_poly_via_ntt_impl(
        log_msg_cols,
        log_inv_rate,
        opened_rows,
        v_challenges,
        queries,
        alpha,
        None,
        false,
    );
    debug_assert!(intro_msg.is_none());
    (basis, enforced_sum)
}

fn induce_sumcheck_poly_via_ntt_impl(
    log_msg_cols: usize,
    log_inv_rate: usize,
    opened_rows: &[Vec<F128>],
    v_challenges: &[F128],
    queries: &[usize],
    alpha: &[F128],
    round_f: Option<&[F128]>,
    use_l0_factored_final3: bool,
) -> (Vec<F128>, F128, Option<SumcheckMessage>) {
    let n = 1usize << log_msg_cols;
    let log_block = log_msg_cols + log_inv_rate;
    let block_len = 1usize << log_block;
    let n_queries = queries.len();
    assert_eq!(opened_rows.len(), n_queries);
    let truncate_final_group = use_ranked_induce_truncated_final_ntt(
        log_msg_cols,
        log_inv_rate,
        v_challenges.len(),
        n_queries,
        alpha.len(),
    );
    assert!(
        round_f.is_none() || truncate_final_group,
        "fused induction message requires the truncated final group"
    );
    assert!(
        !use_l0_factored_final3 || round_f.is_some(),
        "factored L0 final3 requires the fused-message parent"
    );
    if let Some(f) = round_f {
        assert_eq!(f.len(), n, "induction message witness length changed");
    }

    let eq = build_eq_table(v_challenges);
    let alpha_pows: Vec<F128> = if n_queries == 0 {
        Vec::new()
    } else {
        let table = build_eq_table(alpha);
        debug_assert!(table.len() >= n_queries);
        table.into_iter().take(n_queries).collect()
    };

    // Parallel per-query dot products, mirroring the dense variant's
    // per-thread accumulation. Every term is independent and F128 addition
    // is XOR (associative, commutative), so the parallel reduction is
    // bit-identical to the serial fold regardless of association. This loop
    // is the NTT variant's only serial stretch — n_queries · row_len
    // multiplies on one worker while the rest of the pool idles between the
    // per-level opens and the transpose.
    const PAR_QUERY_THRESHOLD: usize = 32;
    let query_term = |i: usize| -> F128 {
        let dot: F128 = opened_rows[i]
            .iter()
            .zip(eq.iter())
            .map(|(&r, &e)| r * e)
            .fold(F128::ZERO, |a, v| a + v);
        dot * alpha_pows[i]
    };
    let enforced_sum = if n_queries >= PAR_QUERY_THRESHOLD {
        use rayon::prelude::*;
        (0..n_queries)
            .into_par_iter()
            .map(query_term)
            .reduce(|| F128::ZERO, |a, b| a + b)
    } else {
        (0..n_queries)
            .map(query_term)
            .fold(F128::ZERO, |a, b| a + b)
    };

    let (mut coeffs, intro_msg) = if log_block == 0 {
        assert!(round_f.is_none());
        let mut c = vec![F128::ZERO; block_len];
        for i in 0..n_queries {
            c[queries[i]] += alpha_pows[i];
        }
        (c, None)
    } else {
        let ntt = AdditiveNttF128::standard(log_block);
        transpose_forward_ntt_sparse_impl(
            &ntt,
            queries,
            &alpha_pows,
            log_block,
            truncate_final_group,
            round_f,
            use_l0_factored_final3,
        )
    };
    coeffs.truncate(n);
    (coeffs, enforced_sum, intro_msg)
}

/// Ranked L2 induction via a sparse transposed NTT whose final rate-eight
/// tail computes only the retained message-domain eighth. The enforced-sum
/// half is identical to [`induce_sumcheck_poly_via_ntt_impl`]; only the exact
/// linear route used to construct the basis polynomial differs.
fn induce_sumcheck_poly_via_pruned_rate8_ntt(
    log_msg_cols: usize,
    log_inv_rate: usize,
    opened_rows: &[Vec<F128>],
    v_challenges: &[F128],
    queries: &[usize],
    alpha: &[F128],
    use_l2_fused_densify: bool,
    use_l2_fused_final5: bool,
    use_l2_factored_final5: bool,
) -> (Vec<F128>, F128) {
    assert_eq!(
        log_inv_rate, 3,
        "low-eighth transposed NTT requires rate eight"
    );
    let n = 1usize << log_msg_cols;
    let log_block = log_msg_cols + log_inv_rate;
    let n_queries = queries.len();
    assert_eq!(opened_rows.len(), n_queries);
    assert!(
        positions_are_sorted(queries),
        "ranked sparse induction requires sorted queries"
    );

    let eq = build_eq_table(v_challenges);
    let alpha_pows: Vec<F128> = if n_queries == 0 {
        Vec::new()
    } else {
        let table = build_eq_table(alpha);
        debug_assert!(table.len() >= n_queries);
        table.into_iter().take(n_queries).collect()
    };

    const PAR_QUERY_THRESHOLD: usize = 32;
    let query_term = |i: usize| -> F128 {
        let dot: F128 = opened_rows[i]
            .iter()
            .zip(eq.iter())
            .map(|(&r, &e)| r * e)
            .fold(F128::ZERO, |a, v| a + v);
        dot * alpha_pows[i]
    };
    let enforced_sum = if n_queries >= PAR_QUERY_THRESHOLD {
        use rayon::prelude::*;
        (0..n_queries)
            .into_par_iter()
            .map(query_term)
            .reduce(|| F128::ZERO, |a, b| a + b)
    } else {
        (0..n_queries)
            .map(query_term)
            .fold(F128::ZERO, |a, b| a + b)
    };

    let ntt = AdditiveNttF128::standard(log_block);
    let coeffs = transpose_forward_ntt_sparse_rate8_low_eighth(
        &ntt,
        queries,
        &alpha_pows,
        log_block,
        use_l2_fused_densify,
        use_l2_fused_final5,
        use_l2_factored_final5,
    );
    debug_assert_eq!(coeffs.len(), n);
    (coeffs, enforced_sum)
}

/// Cost-based dispatch between the dense [`induce_sumcheck_poly`] and the
/// sparse-NTT [`induce_sumcheck_poly_via_ntt`].
///
/// The dense path costs `O(n_queries · 2^log_msg_cols)`; the NTT path costs one
/// pass over the `2^(log_msg_cols+log_inv_rate)` codeword domain, `O(2^log_block
/// · log_block)`. The `2^log_msg_cols` factor cancels, so the NTT wins exactly
/// when there are enough queries to amortize the codeword pass against the rate
/// blow-up and depth:
///   `n_queries  >  C · 2^log_inv_rate · log_block`   (C≈4: the NTT is ~2×
/// costlier per op — memory-bound, multi-pass — plus margin so we only switch
/// when clearly ahead). In the recursive PCS this fires only at the top level
/// (large message domain, many queries); deeper levels stay dense.
///
/// Both paths are byte-identical (see `induce_sumcheck_poly_via_ntt_matches_dense`),
/// so a mis-dispatch only costs time. Tuned/validated at blake m=30.
pub(crate) fn induce_sumcheck_poly_auto(
    log_msg_cols: usize,
    log_inv_rate: usize,
    sks_vks: &[F128],
    opened_rows: &[Vec<F128>],
    v_challenges: &[F128],
    queries: &[usize],
    alpha: &[F128],
) -> (Vec<F128>, F128) {
    let log_block = log_msg_cols + log_inv_rate;
    let use_ntt =
        log_msg_cols >= 12 && queries.len() > 4 * (1usize << log_inv_rate) * log_block.max(1);
    if use_ntt {
        induce_sumcheck_poly_via_ntt(
            log_msg_cols,
            log_inv_rate,
            opened_rows,
            v_challenges,
            queries,
            alpha,
        )
    } else {
        induce_sumcheck_poly(
            log_msg_cols,
            sks_vks,
            opened_rows,
            v_challenges,
            queries,
            alpha,
        )
    }
}

/// Ranked top-level induction with an optional ordinary-introduction message
/// produced by the final truncated transpose pass. Every other geometry calls
/// [`induce_sumcheck_poly_auto`] unchanged and returns `None` for the message.
fn induce_sumcheck_poly_auto_with_ranked_msg(
    log_msg_cols: usize,
    log_inv_rate: usize,
    sks_vks: &[F128],
    opened_rows: &[Vec<F128>],
    v_challenges: &[F128],
    queries: &[usize],
    alpha: &[F128],
    f: &[F128],
) -> (Vec<F128>, F128, Option<SumcheckMessage>) {
    let truncated_parent = use_ranked_induce_truncated_final_ntt(
        log_msg_cols,
        log_inv_rate,
        v_challenges.len(),
        queries.len(),
        alpha.len(),
    );
    let fused_msg_parent = use_ranked_induce_fused_msg(
        log_msg_cols,
        log_inv_rate,
        v_challenges.len(),
        queries.len(),
        alpha.len(),
        f.len(),
    );
    if fused_msg_parent {
        #[cfg(test)]
        TEST_INDUCE_FUSED_MSG_HITS.with(|hits| hits.set(hits.get() + 1));
        let use_l0_factored_final3 = use_ranked_l0_factored_final3(
            log_msg_cols,
            log_inv_rate,
            v_challenges.len(),
            queries.len(),
            alpha.len(),
            f.len(),
            truncated_parent,
            fused_msg_parent,
        );
        induce_sumcheck_poly_via_ntt_impl(
            log_msg_cols,
            log_inv_rate,
            opened_rows,
            v_challenges,
            queries,
            alpha,
            Some(f),
            use_l0_factored_final3,
        )
    } else {
        let (basis, enforced_sum) = induce_sumcheck_poly_auto(
            log_msg_cols,
            log_inv_rate,
            sks_vks,
            opened_rows,
            v_challenges,
            queries,
            alpha,
        );
        (basis, enforced_sum, None)
    }
}

/// Sparse-prefix variant of [`transpose_forward_ntt`]: exploits that the input
/// has only `positions.len()` nonzeros and that the first `k` transpose steps
/// (forward layers `log_d-1 .. log_d-k`, pairing distances `1 .. 2^(k-1)`) mix
/// only **within** `2^k`-aligned windows. We process just the windows that
/// contain a nonzero (a dense `2^k` transpose each), densify, then run the
/// remaining steps as full dense sweeps. Output is identical to
/// `transpose_forward_ntt` applied to the scattered input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ActiveWindow {
    window_index: usize,
    input_start: usize,
    input_end: usize,
}

#[inline]
fn positions_are_sorted(positions: &[usize]) -> bool {
    positions.windows(2).all(|pair| pair[0] <= pair[1])
}

fn group_sorted_positions(positions: &[usize], prefix_k: usize) -> Vec<ActiveWindow> {
    debug_assert!(positions_are_sorted(positions));
    let mut groups = Vec::with_capacity(positions.len());
    let mut input_start = 0;
    while input_start < positions.len() {
        let window_index = positions[input_start] >> prefix_k;
        let mut input_end = input_start + 1;
        while input_end < positions.len() && positions[input_end] >> prefix_k == window_index {
            input_end += 1;
        }
        groups.push(ActiveWindow {
            window_index,
            input_start,
            input_end,
        });
        input_start = input_end;
    }
    groups
}

fn scatter_active_windows(
    groups: &[ActiveWindow],
    positions: &[usize],
    values: &[F128],
    prefix_k: usize,
) -> Vec<F128> {
    debug_assert_eq!(positions.len(), values.len());
    let window_len = 1usize << prefix_k;
    let window_mask = window_len - 1;
    let mut arena = vec![F128::ZERO; groups.len() * window_len];
    for (arena_index, group) in groups.iter().enumerate() {
        if group.input_end - group.input_start == 1 {
            // Singleton window: stays zero here; `transform_active_windows`
            // expands its one input directly (see `expand_singleton_window`).
            // Group mates share the window index but carry distinct positions
            // (sorted distinct queries), so a length-1 group holds exactly one
            // nonzero.
            continue;
        }
        let window = &mut arena[arena_index * window_len..(arena_index + 1) * window_len];
        for input_index in group.input_start..group.input_end {
            window[positions[input_index] & window_mask] += values[input_index];
        }
    }
    arena
}

#[inline]
fn transform_active_window(
    ntt: &AdditiveNttF128,
    window: &mut [F128],
    window_index: usize,
    prefix_k: usize,
    log_d: usize,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    let use_neon = pcs_c2_neon_enabled();
    for s in 0..prefix_k {
        let layer = log_d - 1 - s;
        let half = 1usize << s;
        let block_size = half << 1;
        let nblocks = window.len() / block_size;
        for block in 0..nblocks {
            let twiddle = ntt.twiddle(layer, (window_index << (prefix_k - s - 1)) + block);
            let base = block * block_size;
            #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
            if use_neon && half >= 4 {
                use core::arch::aarch64::{uint64x2_t, veorq_u64, vld1q_u64, vst1q_u64};
                use crate::field::gf2_128::aarch64::{const_prep, mul_const_prep_xor};
                // SAFETY: `base + 2 * half <= window.len()` and `half` is a multiple of 4.
                unsafe {
                    let p = const_prep(core::mem::transmute::<F128, uint64x2_t>(twiddle));
                    let tp = window.as_mut_ptr().add(base);
                    let bp = tp.add(half);
                    let mut row = 0usize;
                    while row < half {
                        let t0 = vld1q_u64(tp.add(row).cast::<u64>());
                        let t1 = vld1q_u64(tp.add(row + 1).cast::<u64>());
                        let t2 = vld1q_u64(tp.add(row + 2).cast::<u64>());
                        let t3 = vld1q_u64(tp.add(row + 3).cast::<u64>());
                        let b0 = vld1q_u64(bp.add(row).cast::<u64>());
                        let b1 = vld1q_u64(bp.add(row + 1).cast::<u64>());
                        let b2 = vld1q_u64(bp.add(row + 2).cast::<u64>());
                        let b3 = vld1q_u64(bp.add(row + 3).cast::<u64>());
                        let s0 = veorq_u64(t0, b0);
                        let s1 = veorq_u64(t1, b1);
                        let s2 = veorq_u64(t2, b2);
                        let s3 = veorq_u64(t3, b3);
                        vst1q_u64(tp.add(row).cast::<u64>(), s0);
                        vst1q_u64(tp.add(row + 1).cast::<u64>(), s1);
                        vst1q_u64(tp.add(row + 2).cast::<u64>(), s2);
                        vst1q_u64(tp.add(row + 3).cast::<u64>(), s3);
                        vst1q_u64(bp.add(row).cast::<u64>(), mul_const_prep_xor(p, s0, b0));
                        vst1q_u64(bp.add(row + 1).cast::<u64>(), mul_const_prep_xor(p, s1, b1));
                        vst1q_u64(bp.add(row + 2).cast::<u64>(), mul_const_prep_xor(p, s2, b2));
                        vst1q_u64(bp.add(row + 3).cast::<u64>(), mul_const_prep_xor(p, s3, b3));
                        row += 4;
                    }
                }
                continue;
            }
            for row in 0..half {
                let top = window[base + row];
                let bottom = window[base + row + half];
                let sum = top + bottom;
                window[base + row] = sum;
                window[base + row + half] = twiddle * sum + bottom;
            }
        }
    }
}

/// Singleton-window prefix shortcut: a window holding exactly one nonzero input
/// at `local_pos` expands it through the `prefix_k` layers directly
/// (`2^k - 1` products) instead of the dense `k * 2^(k-1)` butterflies of
/// [`transform_active_window`]. Skipped all-zero pairs are exact identities
/// (`0 + 0 = 0`, `twiddle * 0 + 0 = 0`), so the window is bit-identical to the
/// dense transform. The window must be all zero on entry (left so by
/// [`scatter_active_windows`]).
fn expand_singleton_window(
    ntt: &AdditiveNttF128,
    window: &mut [F128],
    window_index: usize,
    prefix_k: usize,
    log_d: usize,
    local_pos: usize,
    value: F128,
) {
    debug_assert!(window.iter().all(|&x| x == F128::ZERO));
    window[local_pos] = value;
    for s in 0..prefix_k {
        let layer = log_d - 1 - s;
        let half = 1usize << s;
        let block_size = half << 1;
        // Aligned power-of-two blocks nest, so the one block of this size
        // holding the seed covers every nonzero the previous layer wrote.
        let block = local_pos / block_size;
        let twiddle = ntt.twiddle(layer, (window_index << (prefix_k - s - 1)) + block);
        let base = block * block_size;
        for row in 0..half {
            let top = window[base + row];
            let bottom = window[base + row + half];
            let sum = top + bottom;
            window[base + row] = sum;
            window[base + row + half] = twiddle * sum + bottom;
        }
    }
}

fn transform_active_windows(
    ntt: &AdditiveNttF128,
    arena: &mut [F128],
    groups: &[ActiveWindow],
    positions: &[usize],
    values: &[F128],
    prefix_k: usize,
    log_d: usize,
) {
    use rayon::prelude::*;
    let window_len = 1usize << prefix_k;
    let window_mask = window_len - 1;
    arena
        .par_chunks_mut(window_len)
        .zip(groups.par_iter())
        .for_each(|(window, group)| {
            if group.input_end - group.input_start == 1 {
                let input = group.input_start;
                expand_singleton_window(
                    ntt,
                    window,
                    group.window_index,
                    prefix_k,
                    log_d,
                    positions[input] & window_mask,
                    values[input],
                );
            } else {
                transform_active_window(ntt, window, group.window_index, prefix_k, log_d);
            }
        });
}

const INACTIVE_WINDOW: usize = usize::MAX;

fn active_window_to_arena(groups: &[ActiveWindow], n_windows: usize) -> Vec<usize> {
    let mut window_to_arena = vec![INACTIVE_WINDOW; n_windows];
    for (arena_index, group) in groups.iter().enumerate() {
        debug_assert!(group.window_index < n_windows);
        window_to_arena[group.window_index] = arena_index;
    }
    window_to_arena
}

fn densify_active_windows(
    arena: &[F128],
    groups: &[ActiveWindow],
    log_d: usize,
    prefix_k: usize,
) -> Vec<F128> {
    use rayon::prelude::*;

    let n = 1usize << log_d;
    let window_len = 1usize << prefix_k;
    let n_windows = n / window_len;
    let window_to_arena = active_window_to_arena(groups, n_windows);

    let mut data: Vec<F128> = crate::scratch::take_sparse_ntt_data(n);
    if pcs_slice4_enabled() && n <= 16_384 {
        for (window_index, destination) in data.chunks_exact_mut(window_len).enumerate() {
            let arena_index = window_to_arena[window_index];
            if arena_index == INACTIVE_WINDOW {
                destination.fill(F128::ZERO);
            } else {
                let source = &arena[arena_index * window_len..(arena_index + 1) * window_len];
                destination.copy_from_slice(source);
            }
        }
        return data;
    }
    data.par_chunks_mut(window_len)
        .enumerate()
        .for_each(|(window_index, destination)| {
            let arena_index = window_to_arena[window_index];
            if arena_index == INACTIVE_WINDOW {
                destination.fill(F128::ZERO);
            } else {
                let source = &arena[arena_index * window_len..(arena_index + 1) * window_len];
                destination.copy_from_slice(source);
            }
        });
    // Every chunk covers one disjoint dense window and takes exactly one of
    // the fill/copy branches above, so all uninitialized elements are written
    // before the dense transpose can read them.
    data
}

/// Materialize the sparse-window arena directly through the first dense
/// three-layer transpose group.
///
/// With a `2^prefix_k` sparse window, that group consumes exactly eight
/// adjacent windows per block. Gathering those eight inputs from the arena
/// (or substituting zero for an inactive window) is therefore byte-identical
/// to first densifying and then running [`transpose_forward_ntt_fused_3layer`].
/// It removes the full-domain densify write and the first group's matching
/// input read. A block with no active input is linear-zero and can initialize
/// its complete output block without executing any field products.
fn densify_active_windows_fused_first_3layer(
    ntt: &AdditiveNttF128,
    arena: &[F128],
    groups: &[ActiveWindow],
    log_d: usize,
    prefix_k: usize,
) -> Vec<F128> {
    // Off AES aarch64 the kept prepared rows are these plain rows.
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little")))]
    let kept = log_d
        .checked_sub(prefix_k + 3)
        .and_then(|first_layer| fused3_twiddles_cached(ntt, first_layer));
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    let kept: Option<&[[F128; 7]]> = None;
    densify_active_windows_fused_first_3layer_with(
        ntt, arena, groups, log_d, prefix_k, kept, |tw| tw,
        |values, tw| {
            #[inline(always)]
            fn butterfly(values: &mut [F128; 8], top: usize, bottom: usize, twiddle: F128) {
                let sum = values[top] + values[bottom];
                values[top] = sum;
                values[bottom] = twiddle * sum + values[bottom];
            }

            for pair in 0..4 {
                butterfly(values, 2 * pair, 2 * pair + 1, tw[3 + pair]);
            }
            for half in 0..2 {
                butterfly(values, 4 * half, 4 * half + 2, tw[1 + half]);
                butterfly(values, 4 * half + 1, 4 * half + 3, tw[1 + half]);
            }
            for top in 0..4 {
                butterfly(values, top, top + 4, tw[0]);
            }
        },
    )
}

fn densify_active_windows_fused_first_3layer_with<C: Copy + Send + Sync>(
    ntt: &AdditiveNttF128,
    arena: &[F128],
    groups: &[ActiveWindow],
    log_d: usize,
    prefix_k: usize,
    kept: Option<&[C]>,
    prepare: impl Fn([F128; 7]) -> C,
    row_op: impl Fn(&mut [F128; 8], &C) + Send + Sync,
) -> Vec<F128> {
    use rayon::prelude::*;

    assert!(
        log_d >= prefix_k + 3,
        "fused densification requires a complete three-layer suffix group"
    );
    let n = 1usize << log_d;
    let window_len = 1usize << prefix_k;
    let n_windows = n / window_len;
    let first_layer = log_d - prefix_k - 3;
    let num_blocks = 1usize << first_layer;
    let block_size = window_len << 3;
    debug_assert_eq!(num_blocks * block_size, n);
    debug_assert_eq!(n_windows, num_blocks << 3);
    debug_assert_eq!(arena.len(), groups.len() * window_len);

    let window_to_arena = active_window_to_arena(groups, n_windows);
    // `kept`: the same prepared rows, already made (`FLOCK_NO_RECOMPUTE_CACHE`).
    let built: Vec<C>;
    let twiddles: &[C] = match kept {
        Some(kept) => kept,
        None => {
            built = (0..num_blocks)
                .map(|block| {
                    let mut tw = [F128::ZERO; 7];
                    tw[0] = ntt.twiddle(first_layer, block);
                    for half in 0..2 {
                        tw[1 + half] = ntt.twiddle(first_layer + 1, 2 * block + half);
                    }
                    for quarter in 0..4 {
                        tw[3 + quarter] = ntt.twiddle(first_layer + 2, 4 * block + quarter);
                    }
                    prepare(tw)
                })
                .collect();
            &built
        }
    };
    assert_eq!(twiddles.len(), num_blocks);

    // Keep the vector length at zero until every Rayon job has initialized its
    // disjoint block. This avoids ever constructing a safe reference to an
    // uninitialized `F128`; a panic before `set_len` merely drops capacity.
    let mut data = crate::scratch::take_sparse_ntt_data(n);
    unsafe { data.set_len(0); }
    let data_ptr = data.as_mut_ptr() as usize;
    let use_c2_neon = pcs_c2_neon_enabled();
    let run_block = |block: usize| {
        let arena_indices: [usize; 8] = core::array::from_fn(|i| window_to_arena[8 * block + i]);
        let output_start = block * block_size;
        let output_ptr = data_ptr as *mut F128;

        // SAFETY: every job owns the disjoint initialized range
        // `[output_start, output_start + block_size)`. `data` has capacity `n`
        // but length zero throughout the parallel region, and no read of its
        // storage occurs. F128 is exactly two `u64` limbs, so all-zero bytes are
        // its valid `ZERO` representation.
        unsafe {
            if arena_indices
                .iter()
                .all(|&arena_index| arena_index == INACTIVE_WINDOW)
            {
                core::ptr::write_bytes(output_ptr.add(output_start), 0, block_size);
                return;
            }

            let tw = &twiddles[block];
            static ZERO_WINDOW_256: [F128; 256] = [F128::ZERO; 256];
            if window_len == 256 && use_c2_neon {
                let srcs: [*const F128; 8] = core::array::from_fn(|i| {
                    let arena_index = arena_indices[i];
                    if arena_index == INACTIVE_WINDOW {
                        ZERO_WINDOW_256.as_ptr()
                    } else {
                        arena.as_ptr().add(arena_index * 256)
                    }
                });
                for row in 0..256 {
                    let mut values: [F128; 8] = core::array::from_fn(|i| *srcs[i].add(row));
                    row_op(&mut values, tw);
                    for (i, value) in values.into_iter().enumerate() {
                        output_ptr
                            .add(output_start + row + i * 256)
                            .write(value);
                    }
                }
            } else {
                for row in 0..window_len {
                    let mut values: [F128; 8] = core::array::from_fn(|i| {
                        let arena_index = arena_indices[i];
                        if arena_index == INACTIVE_WINDOW {
                            F128::ZERO
                        } else {
                            arena[arena_index * window_len + row]
                        }
                    });

                    row_op(&mut values, tw);

                    for (i, value) in values.into_iter().enumerate() {
                        output_ptr
                            .add(output_start + row + i * window_len)
                            .write(value);
                    }
                }
            }
        }
    };
    if pcs_slice4_enabled() {
        if num_blocks <= 4 {
            for block in 0..num_blocks {
                run_block(block);
            }
        } else {
            let min_len = (num_blocks / 16).max(4);
            (0..num_blocks)
                .into_par_iter()
                .with_min_len(min_len)
                .for_each(run_block);
        }
    } else {
        (0..num_blocks).into_par_iter().for_each(run_block);
    }

    // SAFETY: the block partition covers `[0, n)` exactly, and every block
    // takes either the full zero-write branch or writes all eight values for
    // every row before the parallel iterator joins above.
    unsafe {
        data.set_len(n);
    }
    data
}

#[inline]
fn c2_prepared_producer_shape(
    full_log_d: usize,
    log_d: usize,
    prefix_k: usize,
    drop_log: usize,
    n_positions: usize,
) -> bool {
    prefix_k == 8
        && matches!((full_log_d, log_d, drop_log, n_positions), (20, 17, 1, 218) | (18, 15, 2, 106))
}

#[cfg(test)]
thread_local! {
    static TEST_C2_PREPARED_PRODUCER_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// This seam is used only from the existing C2 lean/fuse_first branch.
// Other sparse and L2 callers keep the scalar producer above.
fn densify_c2_windows_fused_first_3layer(
    ntt: &AdditiveNttF128,
    arena: &[F128],
    groups: &[ActiveWindow],
    log_d: usize,
    prefix_k: usize,
    drop_log: usize,
    n_positions: usize,
) -> Vec<F128> {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    if c2_prepared_producer_shape(ntt.log_domain_size(), log_d, prefix_k, drop_log, n_positions) {
        #[cfg(test)]
        TEST_C2_PREPARED_PRODUCER_CALLS.with(|calls| calls.set(calls.get() + 1));
        return densify_c2_windows_prepared_first_3layer(ntt, arena, groups, log_d, prefix_k);
    }
    densify_active_windows_fused_first_3layer(ntt, arena, groups, log_d, prefix_k)
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
fn densify_c2_windows_prepared_first_3layer(
    ntt: &AdditiveNttF128,
    arena: &[F128],
    groups: &[ActiveWindow],
    log_d: usize,
    prefix_k: usize,
) -> Vec<F128> {
    use core::arch::aarch64::{
        uint64x2_t, veorq_u64, vshlq_n_u64, vshrq_n_u64, vzip1q_u64, vzip2q_u64,
    };
    use crate::field::gf2_128::aarch64::{
        const_prep, mul_const_pair_prep, mul_const_prep_xor, pmull_pair_acc, pmull_pair_sum,
        ConstPrep,
    };

    let fuse_xor = pcs_c2_neon_enabled();
    let pmull_fold = fuse_xor && pcs_slice3_enabled();

    #[inline(always)]
    unsafe fn xor3(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
        #[cfg(target_feature = "sha3")]
        {
            unsafe { core::arch::aarch64::veor3q_u64(a, b, c) }
        }
        #[cfg(not(target_feature = "sha3"))]
        {
            unsafe { veorq_u64(veorq_u64(a, b), c) }
        }
    }

    #[inline(always)]
    fn butterfly_pair_pmull(
        values: &mut [F128; 8],
        a: [usize; 2],
        b: [usize; 2],
        tw: [ConstPrep; 2],
    ) {
        // SAFETY: AES is enabled; F128 matches uint64x2_t in little-endian layout.
        // PMULL-based `fold_lm` + fused XOR is ~39% faster than shift-XOR on Apple Silicon.
        unsafe {
            let a0 = core::mem::transmute::<F128, uint64x2_t>(values[a[0]]);
            let a1 = core::mem::transmute::<F128, uint64x2_t>(values[a[1]]);
            let b0 = core::mem::transmute::<F128, uint64x2_t>(values[b[0]]);
            let b1 = core::mem::transmute::<F128, uint64x2_t>(values[b[1]]);
            let s0 = veorq_u64(a0, b0);
            let s1 = veorq_u64(a1, b1);
            let nb0 = mul_const_prep_xor(tw[0], s0, b0);
            let nb1 = mul_const_prep_xor(tw[1], s1, b1);
            values[a[0]] = core::mem::transmute::<uint64x2_t, F128>(s0);
            values[a[1]] = core::mem::transmute::<uint64x2_t, F128>(s1);
            values[b[0]] = core::mem::transmute::<uint64x2_t, F128>(nb0);
            values[b[1]] = core::mem::transmute::<uint64x2_t, F128>(nb1);
        }
    }

    #[inline(always)]
    fn butterfly_pair(
        values: &mut [F128; 8],
        a: [usize; 2],
        b: [usize; 2],
        tw: [ConstPrep; 2],
        fuse_xor: bool,
    ) {
        if fuse_xor {
            // SAFETY: AES is enabled; F128 matches uint64x2_t in little-endian layout.
            // Same 8-PMULL paired shift-XOR reduction as `mul_const_pair_prep`, with
            // `bottom` absorbed into `l0`/`l1` at zero extra issue slots.
            unsafe {
                let a0 = core::mem::transmute::<F128, uint64x2_t>(values[a[0]]);
                let a1 = core::mem::transmute::<F128, uint64x2_t>(values[a[1]]);
                let b0 = core::mem::transmute::<F128, uint64x2_t>(values[b[0]]);
                let b1 = core::mem::transmute::<F128, uint64x2_t>(values[b[1]]);
                let s0 = veorq_u64(a0, b0);
                let s1 = veorq_u64(a1, b1);
                let l0 = pmull_pair_acc(b0, s0, tw[0].0);
                let m0 = pmull_pair_sum(s0, tw[0].1);
                let l1 = pmull_pair_acc(b1, s1, tw[1].0);
                let m1 = pmull_pair_sum(s1, tw[1].1);
                let l_lo = vzip1q_u64(l0, l1);
                let l_hi = vzip2q_u64(l0, l1);
                let m_lo = vzip1q_u64(m0, m1);
                let m_hi = vzip2q_u64(m0, m1);
                let lo = xor3(
                    xor3(l_lo, m_hi, vshlq_n_u64::<1>(m_hi)),
                    vshlq_n_u64::<2>(m_hi),
                    vshlq_n_u64::<7>(m_hi),
                );
                let hi = xor3(
                    l_hi,
                    m_lo,
                    veorq_u64(vshrq_n_u64::<62>(m_hi), vshrq_n_u64::<57>(m_hi)),
                );
                values[a[0]] = core::mem::transmute::<uint64x2_t, F128>(s0);
                values[a[1]] = core::mem::transmute::<uint64x2_t, F128>(s1);
                values[b[0]] = core::mem::transmute::<uint64x2_t, F128>(vzip1q_u64(lo, hi));
                values[b[1]] = core::mem::transmute::<uint64x2_t, F128>(vzip2q_u64(lo, hi));
            }
            return;
        }
        let bottom = [values[b[0]], values[b[1]]];
        let sums = [values[a[0]] + bottom[0], values[a[1]] + bottom[1]];
        // SAFETY: AES is enabled. F128 is two u64 limbs; little-endian
        // layout maps lo/hi to vector lanes 0/1 without padding.
        let products = unsafe {
            let products = mul_const_pair_prep(
                tw[0],
                core::mem::transmute::<F128, uint64x2_t>(sums[0]),
                tw[1],
                core::mem::transmute::<F128, uint64x2_t>(sums[1]),
            );
            products.map(|p| core::mem::transmute::<uint64x2_t, F128>(p))
        };
        values[a[0]] = sums[0];
        values[a[1]] = sums[1];
        values[b[0]] = products[0] + bottom[0];
        values[b[1]] = products[1] + bottom[1];
    }

    // The kept rows are the `const_prep` rows built below
    // (`FLOCK_NO_RECOMPUTE_CACHE`).
    let kept = log_d
        .checked_sub(prefix_k + 3)
        .and_then(|first_layer| fused3_twiddles_cached(ntt, first_layer));
    if pmull_fold {
        #[inline(always)]
        fn row_op_pmull(values: &mut [F128; 8], tw: &[ConstPrep; 7]) {
            butterfly_pair_pmull(values, [0, 2], [1, 3], [tw[3], tw[4]]);
            butterfly_pair_pmull(values, [4, 6], [5, 7], [tw[5], tw[6]]);
            butterfly_pair_pmull(values, [0, 1], [2, 3], [tw[1], tw[1]]);
            butterfly_pair_pmull(values, [4, 5], [6, 7], [tw[2], tw[2]]);
            butterfly_pair_pmull(values, [0, 1], [4, 5], [tw[0], tw[0]]);
            butterfly_pair_pmull(values, [2, 3], [6, 7], [tw[0], tw[0]]);
        }
        return densify_active_windows_fused_first_3layer_with(
            ntt,
            arena,
            groups,
            log_d,
            prefix_k,
            kept,
            |tw| {
                // SAFETY: the same AES and limb-layout conditions apply above.
                unsafe { tw.map(|t| const_prep(core::mem::transmute::<F128, uint64x2_t>(t))) }
            },
            row_op_pmull,
        );
    }
    densify_active_windows_fused_first_3layer_with(
        ntt, arena, groups, log_d, prefix_k, kept,
        |tw| {
            // SAFETY: the same AES and limb-layout conditions apply above.
            unsafe { tw.map(|t| const_prep(core::mem::transmute::<F128, uint64x2_t>(t))) }
        },
        |values, tw| {
            for half in 0..2 {
                butterfly_pair(
                    values,
                    [4 * half, 4 * half + 2],
                    [4 * half + 1, 4 * half + 3],
                    [tw[3 + 2 * half], tw[4 + 2 * half]],
                    fuse_xor,
                );
            }
            for half in 0..2 {
                butterfly_pair(
                    values,
                    [4 * half, 4 * half + 1],
                    [4 * half + 2, 4 * half + 3],
                    [tw[1 + half]; 2],
                    fuse_xor,
                );
            }
            for pair in 0..2 {
                butterfly_pair(
                    values,
                    [2 * pair, 2 * pair + 1],
                    [2 * pair + 4, 2 * pair + 5],
                    [tw[0]; 2],
                    fuse_xor,
                );
            }
        },
    )
}

#[inline]
fn is_ranked_fused_densify_first_shape(log_d: usize, prefix_k: usize, n_positions: usize) -> bool {
    prefix_k == 8 && matches!((log_d, n_positions), (20, 218) | (18, 106))
}

#[inline]
fn use_ranked_fused_densify_first(log_d: usize, prefix_k: usize, n_positions: usize) -> bool {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64"))
        || !is_ranked_fused_densify_first_shape(log_d, prefix_k, n_positions)
    {
        return false;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("FLOCK_NO_INDUCE_FUSED_DENSIFY_FIRST").as_deref()
            != Some(std::ffi::OsStr::new("1"))
    })
}

fn transpose_forward_ntt_dense_suffix_impl(
    ntt: &AdditiveNttF128,
    data: &mut [F128],
    log_d: usize,
    prefix_k: usize,
    truncate_final_group: bool,
    round_f: Option<&[F128]>,
    use_l0_factored_final3: bool,
) -> Option<SumcheckMessage> {
    use rayon::prelude::*;
    let n_threads = rayon::current_num_threads().max(1);
    let mut remaining = log_d - prefix_k;
    let mut intro_msg = None;
    assert!(
        round_f.is_none() || truncate_final_group,
        "fused message requires truncated dense suffix"
    );
    assert!(
        !use_l0_factored_final3 || (truncate_final_group && round_f.is_some()),
        "factored L0 final3 requires both truncated and fused-message parents"
    );
    if truncate_final_group {
        // The optimized ranked schedule ends in the fused layers 2,1,0.
        // Keep the gate explicit so another sparse geometry cannot silently
        // skip outputs from a differently shaped suffix schedule.
        assert!(remaining >= 3 && remaining.is_multiple_of(3));
    }
    while remaining >= 3 {
        let layer = remaining - 3;
        if truncate_final_group && layer == 0 {
            if let Some(f) = round_f {
                intro_msg = Some(if use_l0_factored_final3 {
                    transpose_forward_ntt_factored_final_3layer_low_half_with_round_msg(
                        ntt, data, log_d, f,
                    )
                } else {
                    transpose_forward_ntt_fused_final_3layer_low_half_with_round_msg(
                        ntt, data, log_d, f,
                    )
                });
            } else {
                transpose_forward_ntt_fused_final_3layer_low_half(ntt, data, log_d);
            }
        } else {
            transpose_forward_ntt_fused_3layer(ntt, data, log_d, layer);
        }
        remaining -= 3;
    }
    for layer in (0..remaining).rev() {
        let num_blocks = 1usize << layer;
        let block_size = 1usize << (log_d - layer);
        let half = block_size >> 1;
        if num_blocks >= n_threads {
            data.par_chunks_mut(block_size)
                .with_min_len(small_ntt_min_jobs(block_size))
                .enumerate()
                .for_each(|(block, chunk)| {
                    let twiddle = ntt.twiddle(layer, block);
                    let (top, bottom) = chunk.split_at_mut(half);
                    for (top, bottom) in top.iter_mut().zip(bottom.iter_mut()) {
                        let a = *top;
                        let b = *bottom;
                        let sum = a + b;
                        *top = sum;
                        *bottom = twiddle * sum + b;
                    }
                });
        } else {
            for block in 0..num_blocks {
                let twiddle = ntt.twiddle(layer, block);
                let chunk = &mut data[block * block_size..(block + 1) * block_size];
                let (top, bottom) = chunk.split_at_mut(half);
                top.par_iter_mut()
                    .zip(bottom.par_iter_mut())
                    .with_min_len(small_ntt_min_jobs(2))
                    .for_each(|(top, bottom)| {
                        let a = *top;
                        let b = *bottom;
                        let sum = a + b;
                        *top = sum;
                        *bottom = twiddle * sum + b;
                    });
            }
        }
    }
    assert_eq!(intro_msg.is_some(), round_f.is_some());
    intro_msg
}

/// `ntt.twiddle(layer, block)` for every block of `layer`. With a
/// precomputed table this is the table's layer slice itself (layer `l`
/// starts at `2^l - 1`, the index `twiddle` reads), borrowed instead of
/// copied (`FLOCK_NO_RECOMPUTE_CACHE`: copied per call, as before).
fn single_layer_twiddles(ntt: &AdditiveNttF128, layer: usize) -> std::borrow::Cow<'_, [F128]> {
    let num_blocks = 1usize << layer;
    if crate::recompute_cache_enabled() {
        if let Some(table) = ntt.precomputed_twiddle_table() {
            return std::borrow::Cow::Borrowed(&table[num_blocks - 1..][..num_blocks]);
        }
    }
    std::borrow::Cow::Owned((0..num_blocks).map(|block| ntt.twiddle(layer, block)).collect())
}

/// One exact transpose layer with a flattened `(block, row)` schedule. This is
/// used only by the ranked rate-eight pruned suffix when one or two layers sit
/// between the existing fused-three groups and the top-only tail.
fn transpose_forward_ntt_single_layer_flat(
    ntt: &AdditiveNttF128,
    data: &mut [F128],
    log_d: usize,
    layer: usize,
) {
    use rayon::prelude::*;

    assert_eq!(data.len(), 1usize << log_d);
    assert!(layer < log_d);
    let num_blocks = 1usize << layer;
    let half_log = log_d - layer - 1;
    let half = 1usize << half_log;
    let block_size = half << 1;
    let row_mask = half - 1;
    let twiddles = single_layer_twiddles(ntt, layer);
    let twiddles: &[F128] = &twiddles;
    let data_ptr = data.as_mut_ptr() as usize;

    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    if half >= 4 && pcs_c2_neon_enabled() {
        use core::arch::aarch64::{uint64x2_t, veorq_u64, vld1q_u64, vst1q_u64};
        use crate::field::gf2_128::aarch64::{const_prep, mul_const_prep_xor};
        let chunk_rows = half.min(256);
        let chunks_per_block = half / chunk_rows;
        let total_chunks = num_blocks * chunks_per_block;
        let run_chunk = |ci: usize| {
            let block = ci / chunks_per_block;
            let row0 = (ci % chunks_per_block) * chunk_rows;
            let top_base = block * block_size + row0;
            let bot_base = top_base + half;
            let tw = twiddles[block];
            // SAFETY: disjoint `[top_base..+chunk_rows]` and `[bot_base..+chunk_rows]`,
            // `chunk_rows` is a power of two >= 4.
            unsafe {
                let p = const_prep(core::mem::transmute::<F128, uint64x2_t>(tw));
                let tp = (data_ptr as *mut F128).add(top_base);
                let bp = (data_ptr as *mut F128).add(bot_base);
                let mut r = 0usize;
                while r < chunk_rows {
                    let t0 = vld1q_u64(tp.add(r).cast::<u64>());
                    let t1 = vld1q_u64(tp.add(r + 1).cast::<u64>());
                    let t2 = vld1q_u64(tp.add(r + 2).cast::<u64>());
                    let t3 = vld1q_u64(tp.add(r + 3).cast::<u64>());
                    let b0 = vld1q_u64(bp.add(r).cast::<u64>());
                    let b1 = vld1q_u64(bp.add(r + 1).cast::<u64>());
                    let b2 = vld1q_u64(bp.add(r + 2).cast::<u64>());
                    let b3 = vld1q_u64(bp.add(r + 3).cast::<u64>());
                    let s0 = veorq_u64(t0, b0);
                    let s1 = veorq_u64(t1, b1);
                    let s2 = veorq_u64(t2, b2);
                    let s3 = veorq_u64(t3, b3);
                    vst1q_u64(tp.add(r).cast::<u64>(), s0);
                    vst1q_u64(tp.add(r + 1).cast::<u64>(), s1);
                    vst1q_u64(tp.add(r + 2).cast::<u64>(), s2);
                    vst1q_u64(tp.add(r + 3).cast::<u64>(), s3);
                    vst1q_u64(bp.add(r).cast::<u64>(), mul_const_prep_xor(p, s0, b0));
                    vst1q_u64(bp.add(r + 1).cast::<u64>(), mul_const_prep_xor(p, s1, b1));
                    vst1q_u64(bp.add(r + 2).cast::<u64>(), mul_const_prep_xor(p, s2, b2));
                    vst1q_u64(bp.add(r + 3).cast::<u64>(), mul_const_prep_xor(p, s3, b3));
                    r += 4;
                }
            }
        };
        if data.len() <= SMALL_NTT_MIN_ELEMS {
            for ci in 0..total_chunks {
                run_chunk(ci);
            }
        } else {
            (0..total_chunks)
                .into_par_iter()
                .with_min_len(small_ntt_min_jobs(2 * chunk_rows))
                .for_each(run_chunk);
        }
        return;
    }

    (0..num_blocks * half)
        .into_par_iter()
        .with_min_len(small_ntt_min_jobs(2))
        .for_each(|job| {
        let block = job >> half_log;
        let row = job & row_mask;
        let top_index = block * block_size + row;
        let bottom_index = top_index + half;
        let twiddle = twiddles[block];
        // SAFETY: each flattened job owns one disjoint butterfly pair, and
        // the Rayon join completes all writes before the next layer begins.
        unsafe {
            let ptr = data_ptr as *mut F128;
            let top = *ptr.add(top_index);
            let bottom = *ptr.add(bottom_index);
            let sum = top + bottom;
            *ptr.add(top_index) = sum;
            *ptr.add(bottom_index) = twiddle * sum + bottom;
        }
    });
}

/// Final three transpose layers when only the low eighth is retained.
///
/// A transpose butterfly is `top=a+b`, `bottom=t*(a+b)+b`. Every retained
/// output takes the top branch at layers 2, 1, and 0, so all twiddles disappear
/// and output `j` is exactly the XOR of the eight `j + c*(N/8)` cosets. The
/// separate exact-size allocation avoids returning a length-`N/8` vector that
/// still pins the full-domain capacity.
#[inline(never)]
fn transpose_forward_ntt_final_3layer_low_eighth_xor(data: &[F128]) -> Vec<F128> {
    use rayon::prelude::*;

    assert!(data.len().is_power_of_two());
    assert!(data.len() >= 8);
    let eighth = data.len() >> 3;
    let data_ptr = data.as_ptr() as usize;
    let mut retained = Vec::<F128>::with_capacity(eighth);
    let retained_ptr = retained.as_mut_ptr() as usize;
    (0..eighth)
        .into_par_iter()
        .with_min_len(small_ntt_min_jobs(8))
        .for_each(|row| {
        // SAFETY: the input is immutable for the whole parallel region;
        // every job reads eight in-bounds coset positions and initializes
        // its own unique output slot. `retained` keeps length zero until the
        // Rayon join proves that every slot has been written.
        unsafe {
            let ptr = data_ptr as *const F128;
            let mut sum = *ptr.add(row);
            for coset in 1..8 {
                sum += *ptr.add(row + coset * eighth);
            }
            (retained_ptr as *mut F128).add(row).write(sum);
        }
    });
    // SAFETY: all `eighth` slots were initialized exactly once above, and the
    // parallel iterator joined before this length becomes observable.
    unsafe { retained.set_len(eighth) };
    retained
}

/// Ranked L2 tail after the fused-densify parent has already executed reverse
/// layers 7, 6, and 5.
///
/// Split each 8,192-element layer-3 block into four 2,048-element quarters.
/// For one residual row `r`, reverse layer 4 transforms quarter pairs `(0, 1)`
/// and `(2, 3)`; reverse layer 3 then transforms the two resulting pairs. The
/// final retained layers 2, 1, and 0 are top-only, so they XOR the corresponding
/// four values across all eight layer-3 blocks. Computing all four retained
/// quarters together reads every post-layer-5 field once, writes only the
/// 8,192 retained fields, and preserves the exact 65,536 field products of the
/// two ordinary layers while eliminating their full-domain stores and joins.
#[inline(never)]
fn transpose_forward_ntt_final_5layer_low_eighth_direct(
    ntt: &AdditiveNttF128,
    data: &[F128],
    log_d: usize,
) -> Vec<F128> {
    use rayon::prelude::*;

    assert_eq!(log_d, 16, "ranked L2 direct tail requires log_d=16");
    assert_eq!(data.len(), 1usize << log_d);
    const COSETS: usize = 8;
    const QUARTERS: usize = 4;
    const ROW_TILE: usize = 64;
    let eighth = data.len() >> 3;
    let quarter = eighth >> 2;
    assert_eq!(quarter, 2048);
    assert!(quarter.is_multiple_of(ROW_TILE));

    let layer4_twiddles: [F128; 16] =
        core::array::from_fn(|block| ntt.twiddle(4, block));
    let layer3_twiddles: [F128; 8] =
        core::array::from_fn(|block| ntt.twiddle(3, block));
    let data_ptr = data.as_ptr() as usize;
    let mut retained = Vec::<F128>::with_capacity(eighth);
    let retained_ptr = retained.as_mut_ptr() as usize;

    (0..quarter / ROW_TILE)
        .into_par_iter()
        .for_each(|tile| {
            let row_start = tile * ROW_TILE;
            // Keep one 4 KiB tile-local accumulator. `coset` is deliberately
            // outside `row`: each arithmetic pass then has four sequential
            // input streams plus this accumulator, instead of interleaving 32
            // power-of-two-strided streams that alias the same L1D sets.
            let mut outputs =
                [core::mem::MaybeUninit::<[F128; QUARTERS]>::uninit(); ROW_TILE];
            for coset in 0..COSETS {
                for local_row in 0..ROW_TILE {
                    let row = row_start + local_row;
                    let base = coset * eighth + row;
                    // SAFETY: `coset < 8`, `quarter = N/32`, and `row < quarter`,
                    // so all four quarter loads lie in the immutable `N`-field
                    // input. No output aliases this separately allocated vector.
                    let (x0, x1, x2, x3) = unsafe {
                        let ptr = data_ptr as *const F128;
                        (
                            *ptr.add(base),
                            *ptr.add(base + quarter),
                            *ptr.add(base + 2 * quarter),
                            *ptr.add(base + 3 * quarter),
                        )
                    };

                    let top01 = x0 + x1;
                    let bottom01 = layer4_twiddles[2 * coset] * top01 + x1;
                    let top23 = x2 + x3;
                    let bottom23 = layer4_twiddles[2 * coset + 1] * top23 + x3;
                    let top0 = top01 + top23;
                    let top1 = bottom01 + bottom23;
                    let values = [
                        top0,
                        top1,
                        layer3_twiddles[coset] * top0 + top23,
                        layer3_twiddles[coset] * top1 + bottom23,
                    ];
                    if coset == 0 {
                        outputs[local_row].write(values);
                    } else {
                        // SAFETY: the complete `coset == 0` row pass finishes
                        // before any later coset begins, initializing every
                        // tile-local accumulator exactly once.
                        let row_outputs = unsafe { outputs[local_row].assume_init_mut() };
                        for output in 0..QUARTERS {
                            row_outputs[output] += values[output];
                        }
                    }
                }
            }

            for (local_row, row_outputs) in outputs.iter().enumerate() {
                let row = row_start + local_row;
                // SAFETY: all eight coset passes joined in this thread and the
                // first pass initialized every row before this readback loop.
                let row_outputs = unsafe { row_outputs.assume_init_ref() };
                // SAFETY: each tile owns the same disjoint `ROW_TILE` rows in
                // all four output quarters. The parallel join completes every
                // write before the vector length becomes observable below.
                unsafe {
                    let ptr = retained_ptr as *mut F128;
                    for output in 0..QUARTERS {
                        ptr.add(output * quarter + row).write(row_outputs[output]);
                    }
                }
            }
        });

    // SAFETY: 32 disjoint tiles initialize all four 2,048-field quarters.
    unsafe { retained.set_len(eighth) };
    retained
}

#[derive(Clone, Copy)]
struct L2FactoredFinal5Constants {
    delta: F128,
    a: [F128; 3],
    b: [F128; 3],
    g: [F128; 3],
    e: [F128; 3],
    h: [F128; 3],
}

/// Constants for the exact Boolean-moment expansion of the ranked L2 tail.
///
/// `twiddle(layer, block)` is F2-linear in the bits of `block`. Therefore
/// `twiddle(4, 2*c+d) = sum_i bit_i(c)*a_i + d*delta` and
/// `twiddle(3, c) = sum_i bit_i(c)*b_i`. The three cross coefficients use a
/// Karatsuba identity so this setup performs nine, not twelve, field products.
#[inline]
fn l2_factored_final5_constants(ntt: &AdditiveNttF128) -> L2FactoredFinal5Constants {
    let delta = ntt.twiddle(4, 1);
    let a = core::array::from_fn(|i| ntt.twiddle(4, 1usize << (i + 1)));
    let b = core::array::from_fn(|i| ntt.twiddle(3, 1usize << i));
    let g = core::array::from_fn(|i| b[i] * a[i]);
    let e = core::array::from_fn(|i| b[i] * delta + a[i]);
    let h = [
        (b[0] + b[1]) * (a[0] + a[1]) + g[0] + g[1],
        (b[0] + b[2]) * (a[0] + a[2]) + g[0] + g[2],
        (b[1] + b[2]) * (a[1] + a[2]) + g[1] + g[2],
    ];
    L2FactoredFinal5Constants {
        delta,
        a,
        b,
        g,
        e,
        h,
    }
}

/// Total and first-order Boolean moments of eight coset values. Bit order is
/// the ordinary little-endian block-index order used by `span_get`.
#[inline(always)]
fn l2_factored_first_moments(values: [F128; 8]) -> (F128, [F128; 3]) {
    let s01 = values[0] + values[1];
    let s23 = values[2] + values[3];
    let s45 = values[4] + values[5];
    let s67 = values[6] + values[7];
    let lower = s01 + s23;
    let upper = s45 + s67;
    let total = lower + upper;
    let bit0 = (values[1] + values[3]) + (values[5] + values[7]);
    let bit1 = s23 + s67;
    (total, [bit0, bit1, upper])
}

/// Total, first-order, and degree-two Boolean moments of the eight `P_c`
/// values. Pair order is `(0,1), (0,2), (1,2)`.
#[inline(always)]
fn l2_factored_second_moments(
    values: [F128; 8],
) -> (F128, [F128; 3], [F128; 3]) {
    let s01 = values[0] + values[1];
    let s23 = values[2] + values[3];
    let s45 = values[4] + values[5];
    let s67 = values[6] + values[7];
    let lower = s01 + s23;
    let upper = s45 + s67;
    let total = lower + upper;
    let odd_hi = values[5] + values[7];
    let bit0 = (values[1] + values[3]) + odd_hi;
    let bit1 = s23 + s67;
    let pair01 = values[3] + values[7];
    (
        total,
        [bit0, bit1, upper],
        [pair01, odd_hi, s67],
    )
}

#[inline(always)]
fn l2_factored_sum8(values: [F128; 8]) -> F128 {
    let s01 = values[0] + values[1];
    let s23 = values[2] + values[3];
    let s45 = values[4] + values[5];
    let s67 = values[6] + values[7];
    (s01 + s23) + (s45 + s67)
}

const L2_FACTORED_FINAL5_COSETS: usize = 8;
const L2_FACTORED_FINAL5_CHANNELS: usize = 4;
const L2_FACTORED_FINAL5_ROW_TILE: usize = 8;

/// One leaf tile of the factored direct tail. Keeping this helper out of line
/// ensures Rayon recursion does not retain a 4 KiB stage array in every
/// bridge frame; only a leaf tile owns the stage.
#[inline(never)]
fn transpose_forward_ntt_final_5layer_factored_tile(
    data_ptr: usize,
    retained_ptr: usize,
    row_start: usize,
    eighth: usize,
    quarter: usize,
    constants: &L2FactoredFinal5Constants,
) {
    let mut staged = [[[core::mem::MaybeUninit::<F128>::uninit();
        L2_FACTORED_FINAL5_CHANNELS];
        L2_FACTORED_FINAL5_ROW_TILE];
        L2_FACTORED_FINAL5_COSETS];

    // Coset-major gathering retains the direct parent's four sequential input
    // streams. The four staged channels are P_c, R_c, D_c, and B_{c,1}.
    for coset in 0..L2_FACTORED_FINAL5_COSETS {
        for local_row in 0..L2_FACTORED_FINAL5_ROW_TILE {
            let row = row_start + local_row;
            let base = coset * eighth + row;
            // SAFETY: `coset < 8`, `row < quarter`, and the four quarter
            // offsets cover one disjoint in-bounds layer-3 block row.
            let (x0, x1, x2, x3) = unsafe {
                let ptr = data_ptr as *const F128;
                (
                    *ptr.add(base),
                    *ptr.add(base + quarter),
                    *ptr.add(base + 2 * quarter),
                    *ptr.add(base + 3 * quarter),
                )
            };
            let p0 = x0 + x1;
            let p1 = x2 + x3;
            staged[coset][local_row][0].write(p0 + p1);
            staged[coset][local_row][1].write(p1);
            staged[coset][local_row][2].write(x1 + x3);
            staged[coset][local_row][3].write(x3);
        }
    }

    for local_row in 0..L2_FACTORED_FINAL5_ROW_TILE {
        let load_channel = |channel: usize| {
            core::array::from_fn(|coset| {
                // SAFETY: the complete coset-major gather above initialized
                // every channel/coset/row slot before this loop begins.
                unsafe { *staged[coset][local_row][channel].assume_init_ref() }
            })
        };
        let (p, p_i, p_ij) = l2_factored_second_moments(load_channel(0));
        let (r, r_i) = l2_factored_first_moments(load_channel(1));
        let (d, d_i) = l2_factored_first_moments(load_channel(2));
        let b1 = l2_factored_sum8(load_channel(3));

        let delta_r = constants.delta * r;

        let ap = constants.a[0] * p_i[0]
            + constants.a[1] * p_i[1]
            + constants.a[2] * p_i[2];
        let bp = constants.b[0] * p_i[0]
            + constants.b[1] * p_i[1]
            + constants.b[2] * p_i[2];
        let gp = constants.g[0] * p_i[0]
            + constants.g[1] * p_i[1]
            + constants.g[2] * p_i[2];
        let er = constants.e[0] * r_i[0]
            + constants.e[1] * r_i[1]
            + constants.e[2] * r_i[2];
        let bd = constants.b[0] * d_i[0]
            + constants.b[1] * d_i[1]
            + constants.b[2] * d_i[2];
        let hp = constants.h[0] * p_ij[0]
            + constants.h[1] * p_ij[1]
            + constants.h[2] * p_ij[2];

        let values = [
            p,
            d + delta_r + ap,
            r + bp,
            b1 + delta_r + gp + er + bd + hp,
        ];
        let row = row_start + local_row;
        // SAFETY: the caller assigns one disjoint 8-row tile. Each tile
        // writes those rows exactly once in all four retained quarters.
        unsafe {
            let ptr = retained_ptr as *mut F128;
            for output in 0..4 {
                ptr.add(output * quarter + row).write(values[output]);
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[derive(Clone, Copy)]
struct L2FactoredPrepC {
    delta: crate::field::gf2_128::aarch64::ConstPrep,
    a: [crate::field::gf2_128::aarch64::ConstPrep; 3],
    b: [crate::field::gf2_128::aarch64::ConstPrep; 3],
    g: [crate::field::gf2_128::aarch64::ConstPrep; 3],
    e: [crate::field::gf2_128::aarch64::ConstPrep; 3],
    h: [crate::field::gf2_128::aarch64::ConstPrep; 3],
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[inline(never)]
#[target_feature(enable = "aes")]
unsafe fn transpose_forward_ntt_final_5layer_factored_tile_q<const ADD: bool>(
    data_ptr: usize,
    retained_ptr: usize,
    row_start: usize,
    eighth: usize,
    quarter: usize,
    pc: &L2FactoredPrepC,
) {
    use core::arch::aarch64::{uint64x2_t, veorq_u64, vld1q_u64, vst1q_u64};
    use crate::field::gf2_128::aarch64::{
        fold_lm, mul_three_const_sum_prep_xor, pmull_pair_acc, pmull_pair_sum,
    };

    #[inline(always)]
    unsafe fn xor3(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
        #[cfg(target_feature = "sha3")]
        {
            unsafe { core::arch::aarch64::veor3q_u64(a, b, c) }
        }
        #[cfg(not(target_feature = "sha3"))]
        {
            unsafe { veorq_u64(veorq_u64(a, b), c) }
        }
    }

    let mut staged = [[[core::mem::MaybeUninit::<uint64x2_t>::uninit();
        L2_FACTORED_FINAL5_CHANNELS];
        L2_FACTORED_FINAL5_ROW_TILE];
        L2_FACTORED_FINAL5_COSETS];
    unsafe {
        let src = data_ptr as *const F128;
        for coset in 0..L2_FACTORED_FINAL5_COSETS {
            for lr in 0..L2_FACTORED_FINAL5_ROW_TILE {
                let base = coset * eighth + row_start + lr;
                let x0 = vld1q_u64(src.add(base).cast::<u64>());
                let x1 = vld1q_u64(src.add(base + quarter).cast::<u64>());
                let x2 = vld1q_u64(src.add(base + 2 * quarter).cast::<u64>());
                let x3 = vld1q_u64(src.add(base + 3 * quarter).cast::<u64>());
                let p0 = veorq_u64(x0, x1);
                let p1 = veorq_u64(x2, x3);
                staged[coset][lr][0].write(veorq_u64(p0, p1));
                staged[coset][lr][1].write(p1);
                staged[coset][lr][2].write(veorq_u64(x1, x3));
                staged[coset][lr][3].write(x3);
            }
        }
        let dst = retained_ptr as *mut F128;
        for lr in 0..L2_FACTORED_FINAL5_ROW_TILE {
            let ch = |c: usize| -> [uint64x2_t; 8] {
                core::array::from_fn(|k| staged[k][lr][c].assume_init())
            };
            let q0 = ch(0);
            let (s01, s23, s45, s67) = (
                veorq_u64(q0[0], q0[1]),
                veorq_u64(q0[2], q0[3]),
                veorq_u64(q0[4], q0[5]),
                veorq_u64(q0[6], q0[7]),
            );
            let p_up = veorq_u64(s45, s67);
            let p = xor3(s01, s23, p_up);
            let odd_hi = veorq_u64(q0[5], q0[7]);
            let p_b0 = xor3(q0[1], q0[3], odd_hi);
            let p_b1 = veorq_u64(s23, s67);
            let pi = [p_b0, p_b1, p_up];
            let pij = [veorq_u64(q0[3], q0[7]), odd_hi, s67];
            let m1 = |q: [uint64x2_t; 8]| -> (uint64x2_t, [uint64x2_t; 3]) {
                let (a, b, c, d) = (
                    veorq_u64(q[0], q[1]),
                    veorq_u64(q[2], q[3]),
                    veorq_u64(q[4], q[5]),
                    veorq_u64(q[6], q[7]),
                );
                let up = veorq_u64(c, d);
                (
                    xor3(a, b, up),
                    [
                        xor3(q[1], q[3], veorq_u64(q[5], q[7])),
                        veorq_u64(b, d),
                        up,
                    ],
                )
            };
            let (r, ri) = m1(ch(1));
            let (d, di) = m1(ch(2));
            let q3 = ch(3);
            let b1 = xor3(
                xor3(q3[0], q3[1], q3[2]),
                xor3(q3[3], q3[4], q3[5]),
                veorq_u64(q3[6], q3[7]),
            );
            let l_dr = pmull_pair_sum(r, pc.delta.0);
            let m_dr = pmull_pair_sum(r, pc.delta.1);
            let mut l1 = veorq_u64(d, l_dr);
            let mut m1_ = m_dr;
            for i in 0..3 {
                l1 = pmull_pair_acc(l1, pi[i], pc.a[i].0);
                m1_ = pmull_pair_acc(m1_, pi[i], pc.a[i].1);
            }
            let v1 = fold_lm(l1, m1_);
            let v2 = mul_three_const_sum_prep_xor(
                pc.b[0], pi[0], pc.b[1], pi[1], pc.b[2], pi[2], r,
            );
            let mut l3 = veorq_u64(b1, l_dr);
            let mut m3 = m_dr;
            for i in 0..3 {
                l3 = pmull_pair_acc(l3, pi[i], pc.g[i].0);
                m3 = pmull_pair_acc(m3, pi[i], pc.g[i].1);
                l3 = pmull_pair_acc(l3, ri[i], pc.e[i].0);
                m3 = pmull_pair_acc(m3, ri[i], pc.e[i].1);
                l3 = pmull_pair_acc(l3, di[i], pc.b[i].0);
                m3 = pmull_pair_acc(m3, di[i], pc.b[i].1);
                l3 = pmull_pair_acc(l3, pij[i], pc.h[i].0);
                m3 = pmull_pair_acc(m3, pij[i], pc.h[i].1);
            }
            let v3 = fold_lm(l3, m3);
            let row = row_start + lr;
            if ADD {
                vst1q_u64(dst.add(row).cast::<u64>(), veorq_u64(vld1q_u64(dst.add(row).cast::<u64>()), p));
                vst1q_u64(dst.add(quarter + row).cast::<u64>(), veorq_u64(vld1q_u64(dst.add(quarter + row).cast::<u64>()), v1));
                vst1q_u64(dst.add(2 * quarter + row).cast::<u64>(), veorq_u64(vld1q_u64(dst.add(2 * quarter + row).cast::<u64>()), v2));
                vst1q_u64(dst.add(3 * quarter + row).cast::<u64>(), veorq_u64(vld1q_u64(dst.add(3 * quarter + row).cast::<u64>()), v3));
            } else {
                vst1q_u64(dst.add(row).cast::<u64>(), p);
                vst1q_u64(dst.add(quarter + row).cast::<u64>(), v1);
                vst1q_u64(dst.add(2 * quarter + row).cast::<u64>(), v2);
                vst1q_u64(dst.add(3 * quarter + row).cast::<u64>(), v3);
            }
        }
    }
}

/// Arithmetic-factored version of the ranked direct final-five tail.
///
/// The post-layer-5 input and retained output traffic are identical to the
/// direct parent. Expanding the layer-4/layer-3 twiddles in the three coset
/// bits reduces the hot work from 32 to 19 scalar F128 products per residual
/// row while preserving independent scalar multiplication chains.
#[inline(never)]
fn transpose_forward_ntt_final_5layer_low_eighth_factored(
    ntt: &AdditiveNttF128,
    data: &[F128],
    log_d: usize,
) -> Vec<F128> {
    use rayon::prelude::*;

    assert_eq!(log_d, 16, "ranked L2 factored tail requires log_d=16");
    assert_eq!(data.len(), 1usize << log_d);
    let eighth = data.len() >> 3;
    let quarter = eighth >> 2;
    assert_eq!(quarter, 2048);
    assert!(quarter.is_multiple_of(L2_FACTORED_FINAL5_ROW_TILE));

    let constants = l2_factored_final5_constants(ntt);
    let data_ptr = data.as_ptr() as usize;
    let mut retained = Vec::<F128>::with_capacity(eighth);
    let retained_ptr = retained.as_mut_ptr() as usize;

    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    if crate::env_once_sweep!(std::env::var_os("FLOCK_NO_L2_FACTORED_Q").is_none()) {
        use core::arch::aarch64::uint64x2_t;
        use crate::field::gf2_128::aarch64::const_prep;
        let prep = |f: F128| unsafe { const_prep(core::mem::transmute::<F128, uint64x2_t>(f)) };
        let pc = L2FactoredPrepC {
            delta: prep(constants.delta),
            a: constants.a.map(prep),
            b: constants.b.map(prep),
            g: constants.g.map(prep),
            e: constants.e.map(prep),
            h: constants.h.map(prep),
        };
        (0..quarter / L2_FACTORED_FINAL5_ROW_TILE)
            .into_par_iter()
            .for_each(|tile| {
                // SAFETY: `aes` is statically enabled on this cfg; disjoint tiles.
                unsafe {
                    transpose_forward_ntt_final_5layer_factored_tile_q::<false>(
                        data_ptr,
                        retained_ptr,
                        tile * L2_FACTORED_FINAL5_ROW_TILE,
                        eighth,
                        quarter,
                        &pc,
                    );
                }
            });
        // SAFETY: 256 disjoint leaf tiles initialize every retained output slot.
        unsafe { retained.set_len(eighth) };
        return retained;
    }

    (0..quarter / L2_FACTORED_FINAL5_ROW_TILE)
        .into_par_iter()
        .for_each(|tile| {
            transpose_forward_ntt_final_5layer_factored_tile(
                data_ptr,
                retained_ptr,
                tile * L2_FACTORED_FINAL5_ROW_TILE,
                eighth,
                quarter,
                &constants,
            );
        });

    // SAFETY: 256 disjoint leaf tiles initialize every retained output slot,
    // and the Rayon join completes before the initialized length is published.
    unsafe { retained.set_len(eighth) };
    retained
}

/// Fused single-pass 4-layer low-quarter factored tail (layers 3 & 2 + 4-coset
/// XOR collapse) for C2 L1 (`remaining == 4, drop_log == 2`, e.g. `log_d = 15`).
/// Replaces two full scalar single-layer passes plus a third coset-collapse pass
/// with one deferred-reduction `ConstPrep` NEON pass writing directly into the
/// pooled small sparse-NTT buffer.
#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[derive(Clone, Copy)]
struct C2L1FactoredPrepC {
    delta: crate::field::gf2_128::aarch64::ConstPrep,
    a: [crate::field::gf2_128::aarch64::ConstPrep; 2],
    b: [crate::field::gf2_128::aarch64::ConstPrep; 2],
    g: [crate::field::gf2_128::aarch64::ConstPrep; 2],
    e: [crate::field::gf2_128::aarch64::ConstPrep; 2],
    h01: crate::field::gf2_128::aarch64::ConstPrep,
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[inline(never)]
#[target_feature(enable = "aes")]
unsafe fn transpose_forward_ntt_final_4layer_factored_tile_q<const ADD: bool>(
    data_ptr: usize,
    retained_ptr: usize,
    row_start: usize,
    keep: usize,
    quarter: usize,
    pc: &C2L1FactoredPrepC,
) {
    use core::arch::aarch64::{uint64x2_t, veorq_u64, vld1q_u64, vst1q_u64};
    use crate::field::gf2_128::aarch64::{fold_lm, pmull_pair_acc, pmull_pair_sum};

    #[inline(always)]
    unsafe fn xor3(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
        #[cfg(target_feature = "sha3")]
        {
            unsafe { core::arch::aarch64::veor3q_u64(a, b, c) }
        }
        #[cfg(not(target_feature = "sha3"))]
        {
            unsafe { veorq_u64(veorq_u64(a, b), c) }
        }
    }

    const ROW_TILE: usize = 16;
    let mut staged = [[[core::mem::MaybeUninit::<uint64x2_t>::uninit(); 4]; ROW_TILE]; 4];
    unsafe {
        let src = data_ptr as *const F128;
        for coset in 0..4 {
            for lr in 0..ROW_TILE {
                let base = coset * keep + row_start + lr;
                let x0 = vld1q_u64(src.add(base).cast::<u64>());
                let x1 = vld1q_u64(src.add(base + quarter).cast::<u64>());
                let x2 = vld1q_u64(src.add(base + 2 * quarter).cast::<u64>());
                let x3 = vld1q_u64(src.add(base + 3 * quarter).cast::<u64>());
                let p0 = veorq_u64(x0, x1);
                let p1 = veorq_u64(x2, x3);
                staged[coset][lr][0].write(veorq_u64(p0, p1));
                staged[coset][lr][1].write(p1);
                staged[coset][lr][2].write(veorq_u64(x1, x3));
                staged[coset][lr][3].write(x3);
            }
        }
        let dst = retained_ptr as *mut F128;
        for lr in 0..ROW_TILE {
            let ch = |c: usize| -> [uint64x2_t; 4] {
                core::array::from_fn(|k| staged[k][lr][c].assume_init())
            };
            let q0 = ch(0);
            let p_b0 = veorq_u64(q0[1], q0[3]);
            let p_b1 = veorq_u64(q0[2], q0[3]);
            let p = xor3(q0[0], q0[2], p_b0);
            let p01 = q0[3];

            let q1 = ch(1);
            let r_b0 = veorq_u64(q1[1], q1[3]);
            let r_b1 = veorq_u64(q1[2], q1[3]);
            let r = xor3(q1[0], q1[2], r_b0);

            let q2 = ch(2);
            let d_b0 = veorq_u64(q2[1], q2[3]);
            let d_b1 = veorq_u64(q2[2], q2[3]);
            let d = xor3(q2[0], q2[2], d_b0);

            let q3 = ch(3);
            let b1 = veorq_u64(veorq_u64(q3[0], q3[1]), veorq_u64(q3[2], q3[3]));

            let l_dr = pmull_pair_sum(r, pc.delta.0);
            let m_dr = pmull_pair_sum(r, pc.delta.1);

            let mut l1 = veorq_u64(d, l_dr);
            let mut m1 = m_dr;
            l1 = pmull_pair_acc(l1, p_b0, pc.a[0].0);
            m1 = pmull_pair_acc(m1, p_b0, pc.a[0].1);
            l1 = pmull_pair_acc(l1, p_b1, pc.a[1].0);
            m1 = pmull_pair_acc(m1, p_b1, pc.a[1].1);
            let v1 = fold_lm(l1, m1);

            let l2 = pmull_pair_acc(r, p_b0, pc.b[0].0);
            let m2 = pmull_pair_sum(p_b0, pc.b[0].1);
            let l2 = pmull_pair_acc(l2, p_b1, pc.b[1].0);
            let m2 = pmull_pair_acc(m2, p_b1, pc.b[1].1);
            let v2 = fold_lm(l2, m2);

            let mut l3 = veorq_u64(b1, l_dr);
            let mut m3 = m_dr;
            l3 = pmull_pair_acc(l3, p_b0, pc.g[0].0);
            m3 = pmull_pair_acc(m3, p_b0, pc.g[0].1);
            l3 = pmull_pair_acc(l3, p_b1, pc.g[1].0);
            m3 = pmull_pair_acc(m3, p_b1, pc.g[1].1);
            l3 = pmull_pair_acc(l3, p01, pc.h01.0);
            m3 = pmull_pair_acc(m3, p01, pc.h01.1);
            l3 = pmull_pair_acc(l3, r_b0, pc.e[0].0);
            m3 = pmull_pair_acc(m3, r_b0, pc.e[0].1);
            l3 = pmull_pair_acc(l3, r_b1, pc.e[1].0);
            m3 = pmull_pair_acc(m3, r_b1, pc.e[1].1);
            l3 = pmull_pair_acc(l3, d_b0, pc.b[0].0);
            m3 = pmull_pair_acc(m3, d_b0, pc.b[0].1);
            l3 = pmull_pair_acc(l3, d_b1, pc.b[1].0);
            m3 = pmull_pair_acc(m3, d_b1, pc.b[1].1);
            let v3 = fold_lm(l3, m3);

            let row = row_start + lr;
            if ADD {
                vst1q_u64(dst.add(row).cast::<u64>(), veorq_u64(vld1q_u64(dst.add(row).cast::<u64>()), p));
                vst1q_u64(dst.add(quarter + row).cast::<u64>(), veorq_u64(vld1q_u64(dst.add(quarter + row).cast::<u64>()), v1));
                vst1q_u64(dst.add(2 * quarter + row).cast::<u64>(), veorq_u64(vld1q_u64(dst.add(2 * quarter + row).cast::<u64>()), v2));
                vst1q_u64(dst.add(3 * quarter + row).cast::<u64>(), veorq_u64(vld1q_u64(dst.add(3 * quarter + row).cast::<u64>()), v3));
            } else {
                vst1q_u64(dst.add(row).cast::<u64>(), p);
                vst1q_u64(dst.add(quarter + row).cast::<u64>(), v1);
                vst1q_u64(dst.add(2 * quarter + row).cast::<u64>(), v2);
                vst1q_u64(dst.add(3 * quarter + row).cast::<u64>(), v3);
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[inline(never)]
fn transpose_forward_ntt_final_4layer_low_quarter_factored_into<const ADD: bool>(
    ntt: &AdditiveNttF128,
    data: &[F128],
    log_d: usize,
    out: &mut [F128],
) {
    use core::arch::aarch64::uint64x2_t;
    use rayon::prelude::*;
    use crate::field::gf2_128::aarch64::const_prep;

    const ROW_TILE: usize = 16;
    assert_eq!(data.len(), 1usize << log_d);
    let keep = data.len() >> 2;
    assert_eq!(out.len(), keep);
    let quarter = keep >> 2;
    assert!(quarter.is_multiple_of(ROW_TILE));

    let delta = ntt.twiddle(3, 1);
    let a = [ntt.twiddle(3, 2), ntt.twiddle(3, 4)];
    let b = [ntt.twiddle(2, 1), ntt.twiddle(2, 2)];
    debug_assert_eq!(ntt.twiddle(3, 0), F128::ZERO);
    debug_assert_eq!(ntt.twiddle(2, 0), F128::ZERO);
    debug_assert_eq!(ntt.twiddle(3, 6), a[0] + a[1]);
    debug_assert_eq!(ntt.twiddle(2, 3), b[0] + b[1]);
    let g = [b[0] * a[0], b[1] * a[1]];
    let e = [b[0] * delta + a[0], b[1] * delta + a[1]];
    let h01 = (b[0] + b[1]) * (a[0] + a[1]) + g[0] + g[1];

    let prep = |f: F128| unsafe { const_prep(core::mem::transmute::<F128, uint64x2_t>(f)) };
    let pc = C2L1FactoredPrepC {
        delta: prep(delta),
        a: a.map(prep),
        b: b.map(prep),
        g: g.map(prep),
        e: e.map(prep),
        h01: prep(h01),
    };

    let data_ptr = data.as_ptr() as usize;
    let retained_ptr = out.as_mut_ptr() as usize;
    let n_tiles = quarter / ROW_TILE;
    if keep >= 2 * SMALL_NTT_MIN_ELEMS {
        (0..n_tiles)
            .into_par_iter()
            .with_min_len(32)
            .for_each(|tile| unsafe {
                transpose_forward_ntt_final_4layer_factored_tile_q::<ADD>(
                    data_ptr,
                    retained_ptr,
                    tile * ROW_TILE,
                    keep,
                    quarter,
                    &pc,
                );
            });
    } else {
        for tile in 0..n_tiles {
            unsafe {
                transpose_forward_ntt_final_4layer_factored_tile_q::<ADD>(
                    data_ptr,
                    retained_ptr,
                    tile * ROW_TILE,
                    keep,
                    quarter,
                    &pc,
                );
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[inline]
fn transpose_forward_ntt_final_4layer_low_quarter_factored(
    ntt: &AdditiveNttF128,
    data: &[F128],
    log_d: usize,
) -> Vec<F128> {
    let keep = data.len() >> 2;
    let pooled = if keep >= 8192 && crate::scratch::sparse_ntt_small_pool_enabled() {
        crate::scratch::take_sparse_ntt_small(keep)
    } else {
        None
    };
    let mut retained = pooled.unwrap_or_else(|| crate::alloc_uninit_f128_vec(keep));
    transpose_forward_ntt_final_4layer_low_quarter_factored_into::<false>(ntt, data, log_d, &mut retained);
    retained
}

/// Generalized `W8-L2-FACTORED-Q` 5-layer low-eighth tail for any `log_d >= 8`
/// (used by C2 L2 at `log_d = 13, drop_log = 3`, `eighth = 1024, quarter = 256`).
#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[inline(never)]
fn transpose_forward_ntt_final_5layer_low_eighth_factored_any_into<const ADD: bool>(
    ntt: &AdditiveNttF128,
    data: &[F128],
    log_d: usize,
    out: &mut [F128],
) {
    use core::arch::aarch64::uint64x2_t;
    use rayon::prelude::*;
    use crate::field::gf2_128::aarch64::const_prep;

    assert_eq!(data.len(), 1usize << log_d);
    let eighth = data.len() >> 3;
    assert_eq!(out.len(), eighth);
    let quarter = eighth >> 2;
    assert!(quarter.is_multiple_of(L2_FACTORED_FINAL5_ROW_TILE));

    let constants = l2_factored_final5_constants(ntt);
    let prep = |f: F128| unsafe { const_prep(core::mem::transmute::<F128, uint64x2_t>(f)) };
    let pc = L2FactoredPrepC {
        delta: prep(constants.delta),
        a: constants.a.map(prep),
        b: constants.b.map(prep),
        g: constants.g.map(prep),
        e: constants.e.map(prep),
        h: constants.h.map(prep),
    };
    let data_ptr = data.as_ptr() as usize;
    let retained_ptr = out.as_mut_ptr() as usize;
    let n_tiles = quarter / L2_FACTORED_FINAL5_ROW_TILE;
    if eighth >= 2 * SMALL_NTT_MIN_ELEMS {
        (0..n_tiles).into_par_iter().for_each(|tile| unsafe {
            transpose_forward_ntt_final_5layer_factored_tile_q::<ADD>(
                data_ptr,
                retained_ptr,
                tile * L2_FACTORED_FINAL5_ROW_TILE,
                eighth,
                quarter,
                &pc,
            );
        });
    } else {
        for tile in 0..n_tiles {
            unsafe {
                transpose_forward_ntt_final_5layer_factored_tile_q::<ADD>(
                    data_ptr,
                    retained_ptr,
                    tile * L2_FACTORED_FINAL5_ROW_TILE,
                    eighth,
                    quarter,
                    &pc,
                );
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[inline]
fn transpose_forward_ntt_final_5layer_low_eighth_factored_any(
    ntt: &AdditiveNttF128,
    data: &[F128],
    log_d: usize,
) -> Vec<F128> {
    let eighth = data.len() >> 3;
    let pooled = if eighth >= 8192 && crate::scratch::sparse_ntt_small_pool_enabled() {
        crate::scratch::take_sparse_ntt_small(eighth)
    } else {
        None
    };
    let mut retained = pooled.unwrap_or_else(|| crate::alloc_uninit_f128_vec(eighth));
    transpose_forward_ntt_final_5layer_low_eighth_factored_any_into::<false>(ntt, data, log_d, &mut retained);
    retained
}

/// Sparse-prefix transposed NTT with an exact rate-eight output prune. The
/// sparse prefix consumes the highest reverse layers inside active windows,
/// ordinary/fused dense work stops after layer 3, and the final three top-only
/// layers collapse directly to the message-domain eighth.
fn transpose_forward_ntt_sparse_rate8_low_eighth(
    ntt: &AdditiveNttF128,
    positions: &[usize],
    values: &[F128],
    log_d: usize,
    use_l2_fused_densify: bool,
    use_l2_fused_final5: bool,
    use_l2_factored_final5: bool,
) -> Vec<F128> {
    assert_eq!(positions.len(), values.len());
    assert!(log_d >= 3, "rate-eight prune needs at least three layers");
    assert!(positions_are_sorted(positions));
    let n = 1usize << log_d;
    assert!(positions.iter().all(|&position| position < n));

    // Leave exactly the root-most three layers for the XOR collapse. The
    // compact test oracle uses smaller domains; production log_d=16 takes the
    // full k=8 sparse prefix and leaves five ordinary dense suffix layers.
    let prefix_k = 8usize.min(log_d - 3);
    let groups = group_sorted_positions(positions, prefix_k);
    let mut arena = scatter_active_windows(&groups, positions, values, prefix_k);
    transform_active_windows(ntt, &mut arena, &groups, positions, values, prefix_k, log_d);

    let (mut data, mut remaining) = if use_l2_fused_densify {
        assert_eq!(log_d, 16, "ranked L2 fused densify requires log_d=16");
        assert_eq!(prefix_k, 8, "ranked L2 fused densify requires prefix_k=8");
        let data = densify_active_windows_fused_first_3layer(ntt, &arena, &groups, log_d, prefix_k);
        let remaining = log_d - prefix_k - 3;
        assert_eq!(
            remaining, 5,
            "ranked L2 fused densify must leave layers 4..0"
        );
        (data, remaining)
    } else {
        (
            densify_active_windows(&arena, &groups, log_d, prefix_k),
            log_d - prefix_k,
        )
    };

    if use_l2_factored_final5 {
        assert!(
            use_l2_fused_final5,
            "ranked L2 factored tail requires direct-final-five parent"
        );
        assert_eq!(remaining, 5, "ranked L2 factored tail requires layers 4..0");
        let out = transpose_forward_ntt_final_5layer_low_eighth_factored(ntt, &data, log_d);
        crate::scratch::give_sparse_ntt_data(data);
        return out;
    }

    if use_l2_fused_final5 {
        assert!(
            use_l2_fused_densify,
            "ranked L2 direct tail requires fused-densify parent"
        );
        assert_eq!(remaining, 5, "ranked L2 direct tail requires layers 4..0");
        let out = transpose_forward_ntt_final_5layer_low_eighth_direct(ntt, &data, log_d);
        crate::scratch::give_sparse_ntt_data(data);
        return out;
    }

    // The still-live reverse layers are `(remaining-1)..=3`. Reuse the
    // incumbent fused-three kernel where possible, then finish at most two
    // intervening layers with the flattened single-layer kernel above.
    while remaining >= 6 {
        let layer = remaining - 3;
        transpose_forward_ntt_fused_3layer(ntt, &mut data, log_d, layer);
        remaining -= 3;
    }
    for layer in (3..remaining).rev() {
        transpose_forward_ntt_single_layer_flat(ntt, &mut data, log_d, layer);
    }

    let out = transpose_forward_ntt_final_3layer_low_eighth_xor(&data);
    crate::scratch::give_sparse_ntt_data(data);
    out
}

#[cfg(test)]
fn transpose_forward_ntt_sparse(
    ntt: &AdditiveNttF128,
    positions: &[usize],
    values: &[F128],
    log_d: usize,
    truncate_final_group: bool,
) -> Vec<F128> {
    let (data, intro_msg) = transpose_forward_ntt_sparse_impl(
        ntt,
        positions,
        values,
        log_d,
        truncate_final_group,
        None,
        false,
    );
    debug_assert!(intro_msg.is_none());
    data
}

fn transpose_forward_ntt_sparse_impl(
    ntt: &AdditiveNttF128,
    positions: &[usize],
    values: &[F128],
    log_d: usize,
    truncate_final_group: bool,
    round_f: Option<&[F128]>,
    use_l0_factored_final3: bool,
) -> (Vec<F128>, Option<SumcheckMessage>) {
    let n = 1usize << log_d;
    // No prefix for small domains — just scatter + full dense transpose.
    let k = if log_d >= 12 { 8usize.min(log_d) } else { 0 };

    if k == 0 {
        assert!(!truncate_final_group);
        assert!(round_f.is_none());
        assert!(!use_l0_factored_final3);
        let mut data = vec![F128::ZERO; n];
        for (&p, &v) in positions.iter().zip(values) {
            data[p] += v;
        }
        if log_d > 0 {
            transpose_forward_ntt(ntt, &mut data, log_d);
        }
        return (data, None);
    }

    static LINEAR_WINDOWS_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_linear_windows = positions_are_sorted(positions)
        && *LINEAR_WINDOWS_ENABLED
            .get_or_init(|| std::env::var_os("FLOCK_NO_INDUCE_LINEAR_WINDOWS").is_none());
    if !use_linear_windows {
        return transpose_forward_ntt_sparse_hashmap_impl(
            ntt,
            positions,
            values,
            log_d,
            k,
            truncate_final_group,
            round_f,
            use_l0_factored_final3,
        );
    }

    let groups = group_sorted_positions(positions, k);

    let mut arena = scatter_active_windows(&groups, positions, values, k);

    transform_active_windows(ntt, &mut arena, &groups, positions, values, k, log_d);

    let use_fused_densify = use_ranked_fused_densify_first(log_d, k, positions.len());
    let (mut data, dense_prefix_k) = if use_fused_densify {
        (
            densify_active_windows_fused_first_3layer(ntt, &arena, &groups, log_d, k),
            k + 3,
        )
    } else {
        (densify_active_windows(&arena, &groups, log_d, k), k)
    };

    let intro_msg = transpose_forward_ntt_dense_suffix_impl(
        ntt,
        &mut data,
        log_d,
        dense_prefix_k,
        truncate_final_group,
        round_f,
        use_l0_factored_final3,
    );
    if truncate_final_group {
        data.truncate(n >> 1);
    }
    (data, intro_msg)
}

pub(super) fn c2_retained_transpose_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_OFF_C2_RETAINED_TRANSPOSE").is_none())
}

/// Lean sparse-window stage of the C2 retained transpose (default on).
/// `FLOCK_NO_C2_LEAN_WINDOWS` (any value) restores the incumbent zero-filled
/// arena, read-modify-write singleton expansion and separate densify pass.
/// Read once per process.
fn c2_lean_windows_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_C2_LEAN_WINDOWS").is_none())
}

/// Process-persistent storage for the C2 window arena. Its contents are
/// stale between uses: [`transform_active_windows_lean`] writes every element
/// of every window before anything reads it.
static C2_WINDOW_ARENA: std::sync::Mutex<Option<Vec<F128>>> = std::sync::Mutex::new(None);

/// An arena of `len` elements with unspecified contents, reusing the parked
/// buffer when it is large enough.
fn take_c2_window_arena(len: usize) -> Vec<F128> {
    if let Ok(mut guard) = C2_WINDOW_ARENA.lock()
        && let Some(mut arena) = guard.take()
    {
        if arena.capacity() >= len {
            // SAFETY: capacity checked; F128 is Copy (no Drop) and every
            // element is written before it is read (see the caller).
            unsafe { arena.set_len(len) };
            return arena;
        }
        *guard = Some(arena);
    }
    crate::alloc_uninit_f128_vec(len)
}

/// Park `arena` for the next C2 transpose, keeping the larger buffer.
fn give_c2_window_arena(mut arena: Vec<F128>) {
    arena.clear();
    if let Ok(mut guard) = C2_WINDOW_ARENA.lock()
        && guard
            .as_ref()
            .is_none_or(|parked| arena.capacity() > parked.capacity())
    {
        *guard = Some(arena);
    }
}

/// [`expand_singleton_window`] without the zero-filled window: at layer `s`
/// the seed's `2^(s+1)` block holds the previous layer's values in the half
/// that contains the seed and (logically) zeros in the other half, so each
/// butterfly has one zero input. With a zero bottom, `top + 0 = top` and
/// `twiddle * top + 0 = twiddle * top`; with a zero top, `0 + bottom = bottom`
/// and the bottom output is `twiddle * bottom + bottom`. Writing exactly
/// those values produces the incumbent window bit for bit, reads only
/// elements written earlier in this call, and writes every element of the
/// window by the last layer (whose block is the whole window).
fn expand_singleton_window_lean(
    ntt: &AdditiveNttF128,
    window: &mut [F128],
    window_index: usize,
    prefix_k: usize,
    log_d: usize,
    local_pos: usize,
    value: F128,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    let use_neon = pcs_c2_neon_enabled();
    window[local_pos] = value;
    for s in 0..prefix_k {
        let layer = log_d - 1 - s;
        let half = 1usize << s;
        let block_size = half << 1;
        let block = local_pos / block_size;
        let twiddle = ntt.twiddle(layer, (window_index << (prefix_k - s - 1)) + block);
        let base = block * block_size;
        let (top, bottom) = window[base..base + block_size].split_at_mut(half);
        #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
        if use_neon && half >= 4 {
            if local_pos & half == 0 {
                crate::field::f128_slice::scale_slice_into(bottom, top, twiddle);
            } else {
                use core::arch::aarch64::{uint64x2_t, vld1q_u64, vst1q_u64};
                use crate::field::gf2_128::aarch64::{const_prep, mul_const_prep};
                // `twiddle * v + v == (twiddle + 1) * v` in GF(2^128).
                let tw1 = twiddle + F128::ONE;
                // SAFETY: `top` and `bottom` are disjoint slices of length `half` (multiple of 4).
                unsafe {
                    let p = const_prep(core::mem::transmute::<F128, uint64x2_t>(tw1));
                    let tp = top.as_mut_ptr();
                    let bp = bottom.as_mut_ptr();
                    let mut i = 0usize;
                    while i < half {
                        let v0 = vld1q_u64(bp.add(i).cast::<u64>());
                        let v1 = vld1q_u64(bp.add(i + 1).cast::<u64>());
                        let v2 = vld1q_u64(bp.add(i + 2).cast::<u64>());
                        let v3 = vld1q_u64(bp.add(i + 3).cast::<u64>());
                        vst1q_u64(tp.add(i).cast::<u64>(), v0);
                        vst1q_u64(tp.add(i + 1).cast::<u64>(), v1);
                        vst1q_u64(tp.add(i + 2).cast::<u64>(), v2);
                        vst1q_u64(tp.add(i + 3).cast::<u64>(), v3);
                        vst1q_u64(bp.add(i).cast::<u64>(), mul_const_prep(p, v0));
                        vst1q_u64(bp.add(i + 1).cast::<u64>(), mul_const_prep(p, v1));
                        vst1q_u64(bp.add(i + 2).cast::<u64>(), mul_const_prep(p, v2));
                        vst1q_u64(bp.add(i + 3).cast::<u64>(), mul_const_prep(p, v3));
                        i += 4;
                    }
                }
            }
            continue;
        }
        if local_pos & half == 0 {
            for (t, b) in top.iter().zip(bottom.iter_mut()) {
                *b = twiddle * *t;
            }
        } else {
            for (t, b) in top.iter_mut().zip(bottom.iter_mut()) {
                let v = *b;
                *t = v;
                *b = twiddle * v + v;
            }
        }
    }
}

#[inline]
fn w7_c2_sparse_win_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_W7_C2_SPARSE_WIN").is_none())
}

/// [`expand_singleton_window_lean`] with in-place live front (`window[0..half]`
/// always holds the active sub-block; every layer only writes `window[half..2*half]`
/// scaled by `twiddle` or `twiddle + 1`, cutting stores in half on bottom-half layers).
fn expand_singleton_window_front(
    ntt: &AdditiveNttF128,
    window: &mut [F128],
    window_index: usize,
    prefix_k: usize,
    log_d: usize,
    local_pos: usize,
    value: F128,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    let use_neon = pcs_c2_neon_enabled();
    window[0] = value;
    for s in 0..prefix_k {
        let layer = log_d - 1 - s;
        let half = 1usize << s;
        let block = local_pos >> (s + 1);
        let twiddle = ntt.twiddle(layer, (window_index << (prefix_k - s - 1)) + block);
        let eff_tw = if (local_pos & half) == 0 {
            twiddle
        } else {
            twiddle + F128::ONE
        };
        let (top, bottom) = window[..half << 1].split_at_mut(half);
        #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
        if use_neon && half >= 4 {
            crate::field::f128_slice::scale_slice_into(bottom, top, eff_tw);
            continue;
        }
        for (t, b) in top.iter().zip(bottom.iter_mut()) {
            *b = eff_tw * *t;
        }
    }
}

/// Sparse multi-query window transform: before layer `s`, butterflies stay inside
/// disjoint width-`2^(s+1)` blocks, so sorted `positions[input_start..input_end]`
/// identify every active block (and single-sided halves), omitting all provably
/// zero blocks while staying bit-identical to [`transform_active_window`].
fn transform_active_window_sparse(
    ntt: &AdditiveNttF128,
    window: &mut [F128],
    window_index: usize,
    prefix_k: usize,
    log_d: usize,
    positions: &[usize],
    input_start: usize,
    input_end: usize,
    window_mask: usize,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    let use_neon = pcs_c2_neon_enabled();
    for s in 0..prefix_k {
        let layer = log_d - 1 - s;
        let half = 1usize << s;
        let block_size = half << 1;
        let mut idx = input_start;
        while idx < input_end {
            let block = (positions[idx] & window_mask) >> (s + 1);
            let mut end = idx + 1;
            while end < input_end && ((positions[end] & window_mask) >> (s + 1)) == block {
                end += 1;
            }
            let has_top = (positions[idx] & half) == 0;
            let has_bot = (positions[end - 1] & half) != 0;
            let twiddle = ntt.twiddle(layer, (window_index << (prefix_k - s - 1)) + block);
            let base = block * block_size;
            if has_top && !has_bot {
                let (top, bottom) = window[base..base + block_size].split_at_mut(half);
                #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
                if use_neon && half >= 4 {
                    crate::field::f128_slice::scale_slice_into(bottom, top, twiddle);
                    idx = end;
                    continue;
                }
                for (t, b) in top.iter().zip(bottom.iter_mut()) {
                    *b = twiddle * *t;
                }
            } else if !has_top && has_bot {
                let (top, bottom) = window[base..base + block_size].split_at_mut(half);
                let tw1 = twiddle + F128::ONE;
                #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
                if use_neon && half >= 4 {
                    use core::arch::aarch64::{uint64x2_t, vld1q_u64, vst1q_u64};
                    use crate::field::gf2_128::aarch64::{const_prep, mul_const_prep};
                    unsafe {
                        let p = const_prep(core::mem::transmute::<F128, uint64x2_t>(tw1));
                        let tp = top.as_mut_ptr();
                        let bp = bottom.as_mut_ptr();
                        let mut i = 0usize;
                        while i < half {
                            let v0 = vld1q_u64(bp.add(i).cast::<u64>());
                            let v1 = vld1q_u64(bp.add(i + 1).cast::<u64>());
                            let v2 = vld1q_u64(bp.add(i + 2).cast::<u64>());
                            let v3 = vld1q_u64(bp.add(i + 3).cast::<u64>());
                            vst1q_u64(tp.add(i).cast::<u64>(), v0);
                            vst1q_u64(tp.add(i + 1).cast::<u64>(), v1);
                            vst1q_u64(tp.add(i + 2).cast::<u64>(), v2);
                            vst1q_u64(tp.add(i + 3).cast::<u64>(), v3);
                            vst1q_u64(bp.add(i).cast::<u64>(), mul_const_prep(p, v0));
                            vst1q_u64(bp.add(i + 1).cast::<u64>(), mul_const_prep(p, v1));
                            vst1q_u64(bp.add(i + 2).cast::<u64>(), mul_const_prep(p, v2));
                            vst1q_u64(bp.add(i + 3).cast::<u64>(), mul_const_prep(p, v3));
                            i += 4;
                        }
                    }
                    idx = end;
                    continue;
                }
                for (t, b) in top.iter_mut().zip(bottom.iter_mut()) {
                    let v = *b;
                    *t = v;
                    *b = tw1 * v;
                }
            } else {
                #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
                if use_neon && half >= 4 {
                    use core::arch::aarch64::{uint64x2_t, veorq_u64, vld1q_u64, vst1q_u64};
                    use crate::field::gf2_128::aarch64::{const_prep, mul_const_prep_xor};
                    unsafe {
                        let p = const_prep(core::mem::transmute::<F128, uint64x2_t>(twiddle));
                        let tp = window.as_mut_ptr().add(base);
                        let bp = tp.add(half);
                        let mut row = 0usize;
                        while row < half {
                            let t0 = vld1q_u64(tp.add(row).cast::<u64>());
                            let t1 = vld1q_u64(tp.add(row + 1).cast::<u64>());
                            let t2 = vld1q_u64(tp.add(row + 2).cast::<u64>());
                            let t3 = vld1q_u64(tp.add(row + 3).cast::<u64>());
                            let b0 = vld1q_u64(bp.add(row).cast::<u64>());
                            let b1 = vld1q_u64(bp.add(row + 1).cast::<u64>());
                            let b2 = vld1q_u64(bp.add(row + 2).cast::<u64>());
                            let b3 = vld1q_u64(bp.add(row + 3).cast::<u64>());
                            let s0 = veorq_u64(t0, b0);
                            let s1 = veorq_u64(t1, b1);
                            let s2 = veorq_u64(t2, b2);
                            let s3 = veorq_u64(t3, b3);
                            vst1q_u64(tp.add(row).cast::<u64>(), s0);
                            vst1q_u64(tp.add(row + 1).cast::<u64>(), s1);
                            vst1q_u64(tp.add(row + 2).cast::<u64>(), s2);
                            vst1q_u64(tp.add(row + 3).cast::<u64>(), s3);
                            vst1q_u64(bp.add(row).cast::<u64>(), mul_const_prep_xor(p, s0, b0));
                            vst1q_u64(bp.add(row + 1).cast::<u64>(), mul_const_prep_xor(p, s1, b1));
                            vst1q_u64(bp.add(row + 2).cast::<u64>(), mul_const_prep_xor(p, s2, b2));
                            vst1q_u64(bp.add(row + 3).cast::<u64>(), mul_const_prep_xor(p, s3, b3));
                            row += 4;
                        }
                    }
                    idx = end;
                    continue;
                }
                for row in 0..half {
                    let top = window[base + row];
                    let bottom = window[base + row + half];
                    let sum = top + bottom;
                    window[base + row] = sum;
                    window[base + row + half] = twiddle * sum + bottom;
                }
            }
            idx = end;
        }
    }
}

/// Kill switch for Wave 8 Slice P3: fused L1D-hot sparse C2 materialize-add-into
/// (`L0` 9-layer & `L1` 7-layer deleting 2 MiB + 512 KiB intermediate buffers,
/// skipping zero pairs/blocks in `densify`, and `run_caller_first_chunks` on active
/// windows + fused tiles). Read once per process.
#[inline]
pub(super) fn w8_c2_fused_mat_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_W8_C2_FUSED_MAT").is_none())
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[inline(never)]
#[target_feature(enable = "aes")]
unsafe fn c2_fused3_rows_sparse(
    srcs: &[usize; 8],
    row_off: usize,
    mask: u8,
    tw: &[crate::field::gf2_128::aarch64::ConstPrep; 7],
    dst: *mut core::arch::aarch64::uint64x2_t,
) {
    use core::arch::aarch64::{uint64x2_t, vdupq_n_u64, veorq_u64, vld1q_u64};
    use crate::field::gf2_128::aarch64::{ConstPrep, mul_const_prep_xor};
    #[inline(always)]
    unsafe fn bfy(a: &mut uint64x2_t, b: &mut uint64x2_t, t: ConstPrep) {
        unsafe {
            let s = veorq_u64(*a, *b);
            let nb = mul_const_prep_xor(t, s, *b);
            *a = s;
            *b = nb;
        }
    }
    unsafe {
        let z = vdupq_n_u64(0);
        let (t0, t1, t2, t3, t4, t5, t6) = (tw[0], tw[1], tw[2], tw[3], tw[4], tw[5], tw[6]);
        let s0 = (srcs[0] as *const F128).add(row_off);
        let s1 = (srcs[1] as *const F128).add(row_off);
        let s2 = (srcs[2] as *const F128).add(row_off);
        let s3 = (srcs[3] as *const F128).add(row_off);
        let s4 = (srcs[4] as *const F128).add(row_off);
        let s5 = (srcs[5] as *const F128).add(row_off);
        let s6 = (srcs[6] as *const F128).add(row_off);
        let s7 = (srcs[7] as *const F128).add(row_off);
        let m01 = (mask & 0x03) != 0;
        let m23 = (mask & 0x0c) != 0;
        let m45 = (mask & 0x30) != 0;
        let m67 = (mask & 0xc0) != 0;
        let m_lo = (mask & 0x0f) != 0;
        let m_hi = (mask & 0xf0) != 0;
        for lr in 0..8usize {
            let (mut x0, mut x1) = if m01 {
                let mut a = vld1q_u64(s0.add(lr).cast::<u64>());
                let mut b = vld1q_u64(s1.add(lr).cast::<u64>());
                bfy(&mut a, &mut b, t3);
                (a, b)
            } else {
                (z, z)
            };
            let (mut x2, mut x3) = if m23 {
                let mut a = vld1q_u64(s2.add(lr).cast::<u64>());
                let mut b = vld1q_u64(s3.add(lr).cast::<u64>());
                bfy(&mut a, &mut b, t4);
                (a, b)
            } else {
                (z, z)
            };
            let (mut x4, mut x5) = if m45 {
                let mut a = vld1q_u64(s4.add(lr).cast::<u64>());
                let mut b = vld1q_u64(s5.add(lr).cast::<u64>());
                bfy(&mut a, &mut b, t5);
                (a, b)
            } else {
                (z, z)
            };
            let (mut x6, mut x7) = if m67 {
                let mut a = vld1q_u64(s6.add(lr).cast::<u64>());
                let mut b = vld1q_u64(s7.add(lr).cast::<u64>());
                bfy(&mut a, &mut b, t6);
                (a, b)
            } else {
                (z, z)
            };
            if m_lo {
                bfy(&mut x0, &mut x2, t1);
                bfy(&mut x1, &mut x3, t1);
            }
            if m_hi {
                bfy(&mut x4, &mut x6, t2);
                bfy(&mut x5, &mut x7, t2);
            }
            bfy(&mut x0, &mut x4, t0);
            bfy(&mut x1, &mut x5, t0);
            bfy(&mut x2, &mut x6, t0);
            bfy(&mut x3, &mut x7, t0);
            dst.add(lr).write(x0);
            dst.add(8 + lr).write(x1);
            dst.add(16 + lr).write(x2);
            dst.add(24 + lr).write(x3);
            dst.add(32 + lr).write(x4);
            dst.add(40 + lr).write(x5);
            dst.add(48 + lr).write(x6);
            dst.add(56 + lr).write(x7);
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[inline(never)]
#[target_feature(enable = "aes")]
unsafe fn c2_l0_pass2_8rows(
    m1: *const core::arch::aarch64::uint64x2_t, // [e=0..8][q=0..8][lr=0..8] (stride 64 per e, 8 per q)
    b3_mask: u8,
    tw: &[crate::field::gf2_128::aarch64::ConstPrep; 7],
    m2_b3: *mut core::arch::aarch64::uint64x2_t, // m2[eq][b3][lr], eq stride = 64
) {
    use core::arch::aarch64::{uint64x2_t, vdupq_n_u64, veorq_u64};
    use crate::field::gf2_128::aarch64::{ConstPrep, mul_const_prep_xor};
    #[inline(always)]
    unsafe fn bfy(a: &mut uint64x2_t, b: &mut uint64x2_t, t: ConstPrep) {
        unsafe {
            let s = veorq_u64(*a, *b);
            let nb = mul_const_prep_xor(t, s, *b);
            *a = s;
            *b = nb;
        }
    }
    unsafe {
        let z = vdupq_n_u64(0);
        if b3_mask == 0 {
            for eq in 0..64usize {
                let dp = m2_b3.add(eq * 64);
                for lr in 0..8usize {
                    dp.add(lr).write(z);
                }
            }
            return;
        }
        let (t0, t1, t2, t3, t4, t5, t6) = (tw[0], tw[1], tw[2], tw[3], tw[4], tw[5], tw[6]);
        let m01 = (b3_mask & 0x03) != 0;
        let m23 = (b3_mask & 0x0c) != 0;
        let m45 = (b3_mask & 0x30) != 0;
        let m67 = (b3_mask & 0xc0) != 0;
        let m_lo = (b3_mask & 0x0f) != 0;
        let m_hi = (b3_mask & 0xf0) != 0;
        for q in 0..8usize {
            let q_off = q * 8;
            let dst_q = m2_b3.add(q * 64);
            for lr in 0..8usize {
                let off = q_off + lr;
                let (mut x0, mut x1) = if m01 {
                    let mut a = m1.add(off).read();
                    let mut b = m1.add(64 + off).read();
                    bfy(&mut a, &mut b, t3);
                    (a, b)
                } else {
                    (z, z)
                };
                let (mut x2, mut x3) = if m23 {
                    let mut a = m1.add(128 + off).read();
                    let mut b = m1.add(192 + off).read();
                    bfy(&mut a, &mut b, t4);
                    (a, b)
                } else {
                    (z, z)
                };
                let (mut x4, mut x5) = if m45 {
                    let mut a = m1.add(256 + off).read();
                    let mut b = m1.add(320 + off).read();
                    bfy(&mut a, &mut b, t5);
                    (a, b)
                } else {
                    (z, z)
                };
                let (mut x6, mut x7) = if m67 {
                    let mut a = m1.add(384 + off).read();
                    let mut b = m1.add(448 + off).read();
                    bfy(&mut a, &mut b, t6);
                    (a, b)
                } else {
                    (z, z)
                };
                if m_lo {
                    bfy(&mut x0, &mut x2, t1);
                    bfy(&mut x1, &mut x3, t1);
                }
                if m_hi {
                    bfy(&mut x4, &mut x6, t2);
                    bfy(&mut x5, &mut x7, t2);
                }
                bfy(&mut x0, &mut x4, t0);
                bfy(&mut x1, &mut x5, t0);
                bfy(&mut x2, &mut x6, t0);
                bfy(&mut x3, &mut x7, t0);
                dst_q.add(lr).write(x0);
                dst_q.add(512 + lr).write(x1);
                dst_q.add(1024 + lr).write(x2);
                dst_q.add(1536 + lr).write(x3);
                dst_q.add(2048 + lr).write(x4);
                dst_q.add(2560 + lr).write(x5);
                dst_q.add(3072 + lr).write(x6);
                dst_q.add(3584 + lr).write(x7);
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[inline(never)]
#[target_feature(enable = "aes")]
unsafe fn c2_l0_final3_add_8rows(
    m2: *const core::arch::aarch64::uint64x2_t, // [eq=0..64][b3=0..8][lr=0..8]
    r_tile: usize,
    constants: [crate::field::gf2_128::aarch64::ConstPrep; 4],
    dst: *mut F128,
) {
    use core::arch::aarch64::{veorq_u64, vld1q_u64, vst1q_u64};
    unsafe {
        for eq in 0..64usize {
            let mp = m2.add(eq * 64);
            let row_base = eq * 256 + r_tile;
            for pair in 0..4usize {
                let lr = 2 * pair;
                let mut va = [core::arch::aarch64::vdupq_n_u64(0); 8];
                let mut vb = [core::arch::aarch64::vdupq_n_u64(0); 8];
                for b3 in 0..8usize {
                    let bp = mp.add(b3 * 8 + lr);
                    va[b3] = bp.read();
                    vb[b3] = bp.add(1).read();
                }
                let ra = l0_factored_final3_prepared_row_q(va, constants);
                let rb = l0_factored_final3_prepared_row_q(vb, constants);
                let row = row_base + lr;
                for i in 0..4usize {
                    let dp = dst.add(row + i * 16384).cast::<u64>();
                    vst1q_u64(dp, veorq_u64(vld1q_u64(dp), ra[i]));
                    vst1q_u64(dp.add(2), veorq_u64(vld1q_u64(dp.add(2)), rb[i]));
                }
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
fn transpose_forward_ntt_c2_l0_fused9_add_into(
    ntt: &AdditiveNttF128,
    arena: &[F128],
    groups: &[ActiveWindow],
    dst: &mut [F128],
) {
    use core::arch::aarch64::{uint64x2_t, vdupq_n_u64};
    use crate::field::gf2_128::aarch64::const_prep;

    debug_assert_eq!(dst.len(), 65536);
    let window_to_arena = active_window_to_arena(groups, 512);
    let tw6_owned;
    let tw6: &[[Fused3Twiddle; 7]] = match fused3_twiddles_cached(ntt, 6) {
        Some(kept) => kept,
        None => {
            tw6_owned = fused3_twiddles_uncached(ntt, 6);
            &tw6_owned
        }
    };
    let tw3_owned;
    let tw3: &[[Fused3Twiddle; 7]] = match fused3_twiddles_cached(ntt, 3) {
        Some(kept) => kept,
        None => {
            tw3_owned = fused3_twiddles_uncached(ntt, 3);
            &tw3_owned
        }
    };
    let layer_1_tw1 = ntt.twiddle(1, 1);
    let layer_2_tw1 = ntt.twiddle(2, 1);
    let layer_2_tw2 = ntt.twiddle(2, 2);
    let layer_2_tw3 = ntt.twiddle(2, 3);
    debug_assert_eq!(ntt.twiddle(1, 0), F128::ZERO);
    debug_assert_eq!(ntt.twiddle(2, 0), F128::ZERO);
    debug_assert_eq!(layer_2_tw3, layer_2_tw1 + layer_2_tw2);
    let constants = unsafe {
        [layer_2_tw1, layer_2_tw2, layer_2_tw3, layer_1_tw1]
            .map(|t| const_prep(core::mem::transmute::<F128, uint64x2_t>(t)))
    };

    static ZERO_WINDOW_256: [F128; 256] = [F128::ZERO; 256];
    let mut active_mask = [0u8; 64];
    let mut b3_mask = [0u8; 8];
    let mut block_srcs = [[ZERO_WINDOW_256.as_ptr() as usize; 8]; 64];
    for b6 in 0..64usize {
        let mut m = 0u8;
        for q in 0..8usize {
            let ai = window_to_arena[8 * b6 + q];
            if ai != INACTIVE_WINDOW {
                m |= 1u8 << q;
                block_srcs[b6][q] = unsafe { arena.as_ptr().add(ai * 256) } as usize;
            }
        }
        active_mask[b6] = m;
        if m != 0 {
            b3_mask[b6 >> 3] |= 1u8 << (b6 & 7);
        }
    }

    let dst_ptr = dst.as_mut_ptr() as usize;
    let run_tile = |tile: usize| {
        let r_tile = tile * 8;
        unsafe {
            let z = vdupq_n_u64(0);
            let mut m1 = [core::mem::MaybeUninit::<uint64x2_t>::uninit(); 8 * 8 * 8];
            let mut m2 = [core::mem::MaybeUninit::<uint64x2_t>::uninit(); 64 * 8 * 8];
            let m1_p = m1.as_mut_ptr().cast::<uint64x2_t>();
            let m2_p = m2.as_mut_ptr().cast::<uint64x2_t>();
            for b3 in 0..8usize {
                let bm = b3_mask[b3];
                if bm != 0 {
                    for e in 0..8usize {
                        let b6 = b3 * 8 + e;
                        let m = active_mask[b6];
                        let dst_e = m1_p.add(e * 64);
                        if m == 0 {
                            for k in 0..64usize {
                                dst_e.add(k).write(z);
                            }
                        } else {
                            c2_fused3_rows_sparse(&block_srcs[b6], r_tile, m, &tw6[b6], dst_e);
                        }
                    }
                }
                c2_l0_pass2_8rows(m1_p, bm, &tw3[b3], m2_p.add(b3 * 8));
            }
            c2_l0_final3_add_8rows(m2_p, r_tile, constants, dst_ptr as *mut F128);
        }
    };
    if rayon::current_num_threads() <= 1 {
        for tile in 0..32usize {
            run_tile(tile);
        }
    } else {
        crate::epool::run_caller_first_chunks(32, &run_tile);
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[inline(never)]
#[target_feature(enable = "aes")]
unsafe fn c2_l1_final4_add_8rows(
    staged: *const core::arch::aarch64::uint64x2_t, // [q=0..8][lr=0..8][coset=0..4][c=0..4]
    r_base: usize,
    pc: &C2L1FactoredPrepC,
    dst: *mut F128,
) {
    use core::arch::aarch64::{uint64x2_t, veorq_u64, vld1q_u64, vst1q_u64};
    use crate::field::gf2_128::aarch64::{fold_lm, pmull_pair_acc, pmull_pair_sum};
    #[inline(always)]
    unsafe fn xor3(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
        #[cfg(target_feature = "sha3")]
        {
            unsafe { core::arch::aarch64::veor3q_u64(a, b, c) }
        }
        #[cfg(not(target_feature = "sha3"))]
        {
            unsafe { veorq_u64(veorq_u64(a, b), c) }
        }
    }
    unsafe {
        for q in 0..8usize {
            for lr in 0..8usize {
                let sp = staged.add((q * 8 + lr) * 16);
                let q0_0 = sp.read();
                let q0_1 = sp.add(4).read();
                let q0_2 = sp.add(8).read();
                let q0_3 = sp.add(12).read();
                let p_b0 = veorq_u64(q0_1, q0_3);
                let p_b1 = veorq_u64(q0_2, q0_3);
                let p = xor3(q0_0, q0_2, p_b0);
                let p01 = q0_3;

                let q1_0 = sp.add(1).read();
                let q1_1 = sp.add(5).read();
                let q1_2 = sp.add(9).read();
                let q1_3 = sp.add(13).read();
                let r_b0 = veorq_u64(q1_1, q1_3);
                let r_b1 = veorq_u64(q1_2, q1_3);
                let r = xor3(q1_0, q1_2, r_b0);

                let q2_0 = sp.add(2).read();
                let q2_1 = sp.add(6).read();
                let q2_2 = sp.add(10).read();
                let q2_3 = sp.add(14).read();
                let d_b0 = veorq_u64(q2_1, q2_3);
                let d_b1 = veorq_u64(q2_2, q2_3);
                let d = xor3(q2_0, q2_2, d_b0);

                let q3_0 = sp.add(3).read();
                let q3_1 = sp.add(7).read();
                let q3_2 = sp.add(11).read();
                let q3_3 = sp.add(15).read();
                let b1 = veorq_u64(veorq_u64(q3_0, q3_1), veorq_u64(q3_2, q3_3));

                let l_dr = pmull_pair_sum(r, pc.delta.0);
                let m_dr = pmull_pair_sum(r, pc.delta.1);

                let mut l1 = veorq_u64(d, l_dr);
                let mut m1 = m_dr;
                l1 = pmull_pair_acc(l1, p_b0, pc.a[0].0);
                m1 = pmull_pair_acc(m1, p_b0, pc.a[0].1);
                l1 = pmull_pair_acc(l1, p_b1, pc.a[1].0);
                m1 = pmull_pair_acc(m1, p_b1, pc.a[1].1);
                let v1 = fold_lm(l1, m1);

                let l2 = pmull_pair_acc(r, p_b0, pc.b[0].0);
                let m2 = pmull_pair_sum(p_b0, pc.b[0].1);
                let l2 = pmull_pair_acc(l2, p_b1, pc.b[1].0);
                let m2 = pmull_pair_acc(m2, p_b1, pc.b[1].1);
                let v2 = fold_lm(l2, m2);

                let mut l3 = veorq_u64(b1, l_dr);
                let mut m3 = m_dr;
                l3 = pmull_pair_acc(l3, p_b0, pc.g[0].0);
                m3 = pmull_pair_acc(m3, p_b0, pc.g[0].1);
                l3 = pmull_pair_acc(l3, p_b1, pc.g[1].0);
                m3 = pmull_pair_acc(m3, p_b1, pc.g[1].1);
                l3 = pmull_pair_acc(l3, p01, pc.h01.0);
                m3 = pmull_pair_acc(m3, p01, pc.h01.1);
                l3 = pmull_pair_acc(l3, r_b0, pc.e[0].0);
                m3 = pmull_pair_acc(m3, r_b0, pc.e[0].1);
                l3 = pmull_pair_acc(l3, r_b1, pc.e[1].0);
                m3 = pmull_pair_acc(m3, r_b1, pc.e[1].1);
                l3 = pmull_pair_acc(l3, d_b0, pc.b[0].0);
                m3 = pmull_pair_acc(m3, d_b0, pc.b[0].1);
                l3 = pmull_pair_acc(l3, d_b1, pc.b[1].0);
                m3 = pmull_pair_acc(m3, d_b1, pc.b[1].1);
                let v3 = fold_lm(l3, m3);

                let row = q * 256 + r_base + lr;
                let d0 = dst.add(row).cast::<u64>();
                let d1 = dst.add(2048 + row).cast::<u64>();
                let d2 = dst.add(4096 + row).cast::<u64>();
                let d3 = dst.add(6144 + row).cast::<u64>();
                vst1q_u64(d0, veorq_u64(vld1q_u64(d0), p));
                vst1q_u64(d1, veorq_u64(vld1q_u64(d1), v1));
                vst1q_u64(d2, veorq_u64(vld1q_u64(d2), v2));
                vst1q_u64(d3, veorq_u64(vld1q_u64(d3), v3));
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
fn transpose_forward_ntt_c2_l1_fused7_add_into(
    ntt: &AdditiveNttF128,
    arena: &[F128],
    groups: &[ActiveWindow],
    dst: &mut [F128],
) {
    use core::arch::aarch64::{uint64x2_t, vdupq_n_u64, veorq_u64};
    use crate::field::gf2_128::aarch64::const_prep;

    debug_assert_eq!(dst.len(), 8192);
    let window_to_arena = active_window_to_arena(groups, 128);
    let tw4_owned;
    let tw4: &[[Fused3Twiddle; 7]] = match fused3_twiddles_cached(ntt, 4) {
        Some(kept) => kept,
        None => {
            tw4_owned = fused3_twiddles_uncached(ntt, 4);
            &tw4_owned
        }
    };
    let delta = ntt.twiddle(3, 1);
    let a = [ntt.twiddle(3, 2), ntt.twiddle(3, 4)];
    let b = [ntt.twiddle(2, 1), ntt.twiddle(2, 2)];
    debug_assert_eq!(ntt.twiddle(3, 0), F128::ZERO);
    debug_assert_eq!(ntt.twiddle(2, 0), F128::ZERO);
    let g = [b[0] * a[0], b[1] * a[1]];
    let e = [b[0] * delta + a[0], b[1] * delta + a[1]];
    let h01 = (b[0] + b[1]) * (a[0] + a[1]) + g[0] + g[1];
    let prep = |f: F128| unsafe { const_prep(core::mem::transmute::<F128, uint64x2_t>(f)) };
    let pc = C2L1FactoredPrepC {
        delta: prep(delta),
        a: a.map(prep),
        b: b.map(prep),
        g: g.map(prep),
        e: e.map(prep),
        h01: prep(h01),
    };

    static ZERO_WINDOW_256: [F128; 256] = [F128::ZERO; 256];
    let mut active_mask = [0u8; 16];
    let mut block_srcs = [[ZERO_WINDOW_256.as_ptr() as usize; 8]; 16];
    for b4 in 0..16usize {
        let mut m = 0u8;
        for q in 0..8usize {
            let ai = window_to_arena[8 * b4 + q];
            if ai != INACTIVE_WINDOW {
                m |= 1u8 << q;
                block_srcs[b4][q] = unsafe { arena.as_ptr().add(ai * 256) } as usize;
            }
        }
        active_mask[b4] = m;
    }

    let dst_ptr = dst.as_mut_ptr() as usize;
    let run_tile = |tile: usize| {
        let r_base = tile * 8;
        unsafe {
            let z = vdupq_n_u64(0);
            let mut m1 = [core::mem::MaybeUninit::<uint64x2_t>::uninit(); 4 * 8 * 8];
            let mut staged = [core::mem::MaybeUninit::<uint64x2_t>::uninit(); 8 * 8 * 16];
            let m1_p = m1.as_mut_ptr().cast::<uint64x2_t>();
            let st_p = staged.as_mut_ptr().cast::<uint64x2_t>();
            for coset in 0..4usize {
                for sub_b in 0..4usize {
                    let b4 = coset * 4 + sub_b;
                    let m = active_mask[b4];
                    let dst_s = m1_p.add(sub_b * 64);
                    if m == 0 {
                        for k in 0..64usize {
                            dst_s.add(k).write(z);
                        }
                    } else {
                        c2_fused3_rows_sparse(&block_srcs[b4], r_base, m, &tw4[b4], dst_s);
                    }
                }
                for q in 0..8usize {
                    for lr in 0..8usize {
                        let off = q * 8 + lr;
                        let x0 = m1_p.add(off).read();
                        let x1 = m1_p.add(64 + off).read();
                        let x2 = m1_p.add(128 + off).read();
                        let x3 = m1_p.add(192 + off).read();
                        let p0 = veorq_u64(x0, x1);
                        let p1 = veorq_u64(x2, x3);
                        let dp = st_p.add(off * 16 + coset * 4);
                        dp.write(veorq_u64(p0, p1));
                        dp.add(1).write(p1);
                        dp.add(2).write(veorq_u64(x1, x3));
                        dp.add(3).write(x3);
                    }
                }
            }
            c2_l1_final4_add_8rows(st_p, r_base, &pc, dst_ptr as *mut F128);
        }
    };
    if rayon::current_num_threads() <= 1 {
        for tile in 0..32usize {
            run_tile(tile);
        }
    } else {
        crate::epool::run_caller_first_chunks(32, &run_tile);
    }
}

/// [`scatter_active_windows`] + [`transform_active_windows`] on an arena with
/// unspecified contents: a multi-input window is zeroed and scattered (same
/// inputs, same order) inside its own parallel job before the dense window
/// transform, and a singleton window is written by
/// [`expand_singleton_window_lean`]. Every window ends bit-identical to the
/// incumbent pair of passes, which zero-filled the whole arena first.
fn transform_active_windows_lean(
    ntt: &AdditiveNttF128,
    arena: &mut [F128],
    groups: &[ActiveWindow],
    positions: &[usize],
    values: &[F128],
    prefix_k: usize,
    log_d: usize,
) {
    use rayon::prelude::*;
    let window_len = 1usize << prefix_k;
    let window_mask = window_len - 1;
    let sparse_win = w7_c2_sparse_win_enabled();
    debug_assert_eq!(arena.len(), groups.len() * window_len);
    let run_win = |(window, group): (&mut [F128], &ActiveWindow)| {
        if group.input_end - group.input_start == 1 {
            let input = group.input_start;
            if sparse_win {
                expand_singleton_window_front(
                    ntt,
                    window,
                    group.window_index,
                    prefix_k,
                    log_d,
                    positions[input] & window_mask,
                    values[input],
                );
            } else {
                expand_singleton_window_lean(
                    ntt,
                    window,
                    group.window_index,
                    prefix_k,
                    log_d,
                    positions[input] & window_mask,
                    values[input],
                );
            }
        } else {
            window.fill(F128::ZERO);
            for input_index in group.input_start..group.input_end {
                window[positions[input_index] & window_mask] += values[input_index];
            }
            if sparse_win {
                transform_active_window_sparse(
                    ntt,
                    window,
                    group.window_index,
                    prefix_k,
                    log_d,
                    positions,
                    group.input_start,
                    group.input_end,
                    window_mask,
                );
            } else {
                transform_active_window(ntt, window, group.window_index, prefix_k, log_d);
            }
        }
    };
    if pcs_slice4_enabled() {
        if groups.len() <= 32 || rayon::current_num_threads() <= 1 {
            arena
                .chunks_exact_mut(window_len)
                .zip(groups.iter())
                .for_each(run_win);
        } else if w8_c2_fused_mat_enabled() {
            const WIN_CHUNK: usize = 8;
            let n_groups = groups.len();
            let n_chunks = n_groups.div_ceil(WIN_CHUNK);
            let arena_base = crate::epool::SyncPtr(arena.as_mut_ptr());
            crate::epool::run_caller_first_chunks(n_chunks, &|ci| {
                let start = ci * WIN_CHUNK;
                let end = (start + WIN_CHUNK).min(n_groups);
                for gi in start..end {
                    let window = unsafe {
                        core::slice::from_raw_parts_mut(
                            arena_base.ptr().add(gi * window_len),
                            window_len,
                        )
                    };
                    run_win((window, &groups[gi]));
                }
            });
        } else {
            arena
                .par_chunks_mut(window_len)
                .zip(groups.par_iter())
                .with_min_len(16)
                .for_each(run_win);
        }
        return;
    }
    arena
        .par_chunks_mut(window_len)
        .zip(groups.par_iter())
        .for_each(run_win);
}

///
///
///
pub(super) fn transpose_forward_ntt_sparse_retained(
    ntt: &AdditiveNttF128,
    positions: &[usize],
    values: &[F128],
    log_d: usize,
    drop_log: usize,
) -> Option<Vec<F128>> {
    transpose_forward_ntt_sparse_retained_with(
        ntt,
        positions,
        values,
        log_d,
        drop_log,
        c2_lean_windows_enabled(),
    )
}

/// [`transpose_forward_ntt_sparse_retained`] with the lean window stage
/// chosen by the caller. Lean mode builds the windows in a reused arena (see
/// [`transform_active_windows_lean`]) and, when the dense suffix runs at
/// least one three-layer group, gathers the arena straight through that
/// first group. Both suffix schedules below open with the group at layer
/// `log_d - k - 3`, whose eight inputs per row are exactly eight adjacent
/// `2^k` windows, so [`densify_active_windows_fused_first_3layer`] (zero for
/// an inactive window, same butterflies and twiddles) equals the densify pass
/// followed by that group bit for bit; the suffix then resumes three layers
/// lower with the identical remaining schedule.
fn transpose_forward_ntt_sparse_retained_with(
    ntt: &AdditiveNttF128,
    positions: &[usize],
    values: &[F128],
    log_d: usize,
    drop_log: usize,
    lean: bool,
) -> Option<Vec<F128>> {
    if drop_log == 0
        || drop_log >= log_d
        || positions.len() != values.len()
        || !positions_are_sorted(positions)
    {
        return None;
    }
    let n = 1usize << log_d;
    let k = if log_d >= 12 { 8usize.min(log_d) } else { 0 };
    if log_d - k < drop_log {
        return None;
    }
    let mut remaining = log_d - k;
    let low_half_final = drop_log == 1 && remaining >= 3 && remaining.is_multiple_of(3);
    let fuse_first = lean
        && k > 0
        && if low_half_final {
            remaining > 3
        } else {
            remaining >= drop_log + 3
        };
    let mut data: Vec<F128> = if k == 0 {
        let mut data = vec![F128::ZERO; n];
        for (&p, &v) in positions.iter().zip(values) {
            data[p] += v;
        }
        data
    } else if lean {
        let groups = group_sorted_positions(positions, k);
        let mut arena = take_c2_window_arena(groups.len() << k);
        transform_active_windows_lean(ntt, &mut arena, &groups, positions, values, k, log_d);
        let data = if fuse_first {
            densify_c2_windows_fused_first_3layer(
                ntt, &arena, &groups, log_d, k, drop_log, positions.len(),
            )
        } else {
            densify_active_windows(&arena, &groups, log_d, k)
        };
        give_c2_window_arena(arena);
        data
    } else {
        let groups = group_sorted_positions(positions, k);
        let mut arena = scatter_active_windows(&groups, positions, values, k);
        transform_active_windows(ntt, &mut arena, &groups, positions, values, k, log_d);
        densify_active_windows(&arena, &groups, log_d, k)
    };
    if fuse_first {
        remaining -= 3;
    }
    if low_half_final {
        while remaining > 3 {
            remaining -= 3;
            transpose_forward_ntt_fused_3layer(ntt, &mut data, log_d, remaining);
        }
        transpose_forward_ntt_factored_final_3layer_low_half(ntt, &mut data, log_d);
        data.truncate(n >> 1);
        return Some(data);
    }
    while remaining >= drop_log + 3 {
        remaining -= 3;
        transpose_forward_ntt_fused_3layer(ntt, &mut data, log_d, remaining);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    if remaining == 4 && drop_log == 2 && log_d >= 8 && pcs_c2_neon_enabled() {
        let retained = transpose_forward_ntt_final_4layer_low_quarter_factored(ntt, &data, log_d);
        crate::scratch::give_sparse_ntt_data(data);
        return Some(retained);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    if remaining == 5 && drop_log == 3 && log_d >= 8 && pcs_c2_neon_enabled() {
        let retained =
            transpose_forward_ntt_final_5layer_low_eighth_factored_any(ntt, &data, log_d);
        crate::scratch::give_sparse_ntt_data(data);
        return Some(retained);
    }
    for layer in (drop_log..remaining).rev() {
        transpose_forward_ntt_single_layer_flat(ntt, &mut data, log_d, layer);
    }
    let retained = xor_collapse_cosets(&data, log_d - drop_log);
    crate::scratch::give_sparse_ntt_data(data);
    Some(retained)
}

/// Prepare the intermediate `2^log_d` buffer for the `drop_log == 1`
/// `low_half_final` C2 materialize path up to (but excluding) the final 3-layer
/// low-half fold, so this work can overlap `sc.fold(r)` inside `rayon::join`
/// before [`transpose_forward_ntt_factored_final_3layer_low_half_add_into`]
/// XOR-adds the final 3 layers directly into `sc.combined_basis`.
pub(super) fn transpose_forward_ntt_sparse_pre_final_low_half(
    ntt: &AdditiveNttF128,
    positions: &[usize],
    values: &[F128],
    log_d: usize,
    drop_log: usize,
) -> Option<Vec<F128>> {
    let lean = c2_lean_windows_enabled();
    if drop_log != 1
        || drop_log >= log_d
        || positions.len() != values.len()
        || !positions_are_sorted(positions)
    {
        return None;
    }
    let n = 1usize << log_d;
    let k = if log_d >= 12 { 8usize.min(log_d) } else { 0 };
    if log_d - k < drop_log {
        return None;
    }
    let mut remaining = log_d - k;
    if remaining < 3 || !remaining.is_multiple_of(3) {
        return None;
    }
    let fuse_first = lean && k > 0 && remaining > 3;
    let mut data: Vec<F128> = if k == 0 {
        let mut data = vec![F128::ZERO; n];
        for (&p, &v) in positions.iter().zip(values) {
            data[p] += v;
        }
        data
    } else if lean {
        let groups = group_sorted_positions(positions, k);
        let mut arena = take_c2_window_arena(groups.len() << k);
        transform_active_windows_lean(ntt, &mut arena, &groups, positions, values, k, log_d);
        let data = if fuse_first {
            densify_c2_windows_fused_first_3layer(
                ntt, &arena, &groups, log_d, k, drop_log, positions.len(),
            )
        } else {
            densify_active_windows(&arena, &groups, log_d, k)
        };
        give_c2_window_arena(arena);
        data
    } else {
        let groups = group_sorted_positions(positions, k);
        let mut arena = scatter_active_windows(&groups, positions, values, k);
        transform_active_windows(ntt, &mut arena, &groups, positions, values, k, log_d);
        densify_active_windows(&arena, &groups, log_d, k)
    };
    if fuse_first {
        remaining -= 3;
    }
    while remaining > 3 {
        remaining -= 3;
        transpose_forward_ntt_fused_3layer(ntt, &mut data, log_d, remaining);
    }
    Some(data)
}

/// Fused variant of [`transpose_forward_ntt_sparse_retained`] that XOR-adds
/// the retained basis straight into `dst` (skipping the intermediate `retained`
/// allocation, write, readback, and `xor_slice_add_assign` pass on C2 merges).
fn transpose_forward_ntt_sparse_retained_add_into(
    ntt: &AdditiveNttF128,
    positions: &[usize],
    values: &[F128],
    log_d: usize,
    drop_log: usize,
    dst: &mut [F128],
) -> bool {
    let lean = c2_lean_windows_enabled();
    if drop_log == 0
        || drop_log >= log_d
        || positions.len() != values.len()
        || !positions_are_sorted(positions)
        || dst.len() != (1usize << (log_d - drop_log))
    {
        return false;
    }
    let n = 1usize << log_d;
    let k = if log_d >= 12 { 8usize.min(log_d) } else { 0 };
    if log_d - k < drop_log {
        return false;
    }
    let mut remaining = log_d - k;
    let low_half_final = drop_log == 1 && remaining >= 3 && remaining.is_multiple_of(3);
    if low_half_final && !c2::w7_screc_enabled() {
        return false;
    }
    let fuse_first = lean
        && k > 0
        && if low_half_final {
            remaining > 3
        } else {
            remaining >= drop_log + 3
        };
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    if lean
        && k == 8
        && pcs_c2_neon_enabled()
        && pcs_slice3_enabled()
        && w8_c2_fused_mat_enabled()
        && ((log_d == 17 && drop_log == 1 && c2::w7_screc_enabled())
            || (log_d == 15 && drop_log == 2))
    {
        let groups = group_sorted_positions(positions, 8);
        let mut arena = take_c2_window_arena(groups.len() << 8);
        transform_active_windows_lean(ntt, &mut arena, &groups, positions, values, 8, log_d);
        if log_d == 17 {
            transpose_forward_ntt_c2_l0_fused9_add_into(ntt, &arena, &groups, dst);
        } else {
            transpose_forward_ntt_c2_l1_fused7_add_into(ntt, &arena, &groups, dst);
        }
        give_c2_window_arena(arena);
        return true;
    }
    let mut data: Vec<F128> = if k == 0 {
        let mut data = vec![F128::ZERO; n];
        for (&p, &v) in positions.iter().zip(values) {
            data[p] += v;
        }
        data
    } else if lean {
        let groups = group_sorted_positions(positions, k);
        let mut arena = take_c2_window_arena(groups.len() << k);
        transform_active_windows_lean(ntt, &mut arena, &groups, positions, values, k, log_d);
        let data = if fuse_first {
            densify_c2_windows_fused_first_3layer(
                ntt, &arena, &groups, log_d, k, drop_log, positions.len(),
            )
        } else {
            densify_active_windows(&arena, &groups, log_d, k)
        };
        give_c2_window_arena(arena);
        data
    } else {
        let groups = group_sorted_positions(positions, k);
        let mut arena = scatter_active_windows(&groups, positions, values, k);
        transform_active_windows(ntt, &mut arena, &groups, positions, values, k, log_d);
        densify_active_windows(&arena, &groups, log_d, k)
    };
    if fuse_first {
        remaining -= 3;
    }
    if low_half_final {
        while remaining > 3 {
            remaining -= 3;
            transpose_forward_ntt_fused_3layer(ntt, &mut data, log_d, remaining);
        }
        transpose_forward_ntt_factored_final_3layer_low_half_add_into(ntt, &data, log_d, dst);
        crate::scratch::give_sparse_ntt_data(data);
        return true;
    }
    while remaining >= drop_log + 3 {
        remaining -= 3;
        transpose_forward_ntt_fused_3layer(ntt, &mut data, log_d, remaining);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    if remaining == 4 && drop_log == 2 && log_d >= 8 && pcs_c2_neon_enabled() {
        transpose_forward_ntt_final_4layer_low_quarter_factored_into::<true>(ntt, &data, log_d, dst);
        crate::scratch::give_sparse_ntt_data(data);
        return true;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    if remaining == 5 && drop_log == 3 && log_d >= 8 && pcs_c2_neon_enabled() {
        transpose_forward_ntt_final_5layer_low_eighth_factored_any_into::<true>(ntt, &data, log_d, dst);
        crate::scratch::give_sparse_ntt_data(data);
        return true;
    }
    for layer in (drop_log..remaining).rev() {
        transpose_forward_ntt_single_layer_flat(ntt, &mut data, log_d, layer);
    }
    // XOR-collapse all cosets directly into `dst` (avoids allocating `retained`).
    let keep = dst.len();
    let cosets = data.len() / keep;
    for coset in 0..cosets {
        let src = &data[coset * keep..(coset + 1) * keep];
        for (d, &s) in dst.iter_mut().zip(src) {
            *d += s;
        }
    }
    crate::scratch::give_sparse_ntt_data(data);
    true
}

/// The same retained row with four multipliers prepared before the row loop.
/// Each constant multiply absorbs its subsequent additive term directly into
/// `mul_const_prep_xor` (zero extra SIMD issue slots) while staying in NEON
/// vector registers.
#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[inline(always)]
fn l0_factored_final3_prepared_row(
    values: [F128; 8],
    constants: [crate::field::gf2_128::aarch64::ConstPrep; 4],
) -> [F128; 4] {
    use core::arch::aarch64::{uint64x2_t, veorq_u64};
    use crate::field::gf2_128::aarch64::mul_const_prep_xor;

    // SAFETY: AES is enabled; F128 is repr(C, align(16)) two u64 limbs with
    // little-endian lane order matching uint64x2_t.
    unsafe {
        let to_q = |x: F128| core::mem::transmute::<F128, uint64x2_t>(x);
        let from_q = |x: uint64x2_t| core::mem::transmute::<uint64x2_t, F128>(x);
        let x0 = to_q(values[0]);
        let x1 = to_q(values[1]);
        let x2 = to_q(values[2]);
        let x3 = to_q(values[3]);
        let x4 = to_q(values[4]);
        let x5 = to_q(values[5]);
        let x6 = to_q(values[6]);
        let x7 = to_q(values[7]);
        let p0 = veorq_u64(x0, x1);
        let p1 = veorq_u64(x2, x3);
        let p2 = veorq_u64(x4, x5);
        let p3 = veorq_u64(x6, x7);
        let q3 = mul_const_prep_xor(constants[0], p1, x3);
        let q5 = mul_const_prep_xor(constants[1], p2, x5);
        let q7 = mul_const_prep_xor(constants[2], p3, x7);
        let t0 = veorq_u64(p0, p1);
        let t1 = veorq_u64(x1, q3);
        let t2 = veorq_u64(p2, p3);
        let t3 = veorq_u64(q5, q7);
        let out0 = veorq_u64(t0, t2);
        let out1 = veorq_u64(t1, t3);
        let out2 = mul_const_prep_xor(constants[3], t2, veorq_u64(p1, p3));
        let out3 = mul_const_prep_xor(constants[3], t3, veorq_u64(q3, q7));
        [from_q(out0), from_q(out1), from_q(out2), from_q(out3)]
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[inline(always)]
unsafe fn l0_factored_final3_prepared_row_q(
    v: [core::arch::aarch64::uint64x2_t; 8],
    constants: [crate::field::gf2_128::aarch64::ConstPrep; 4],
) -> [core::arch::aarch64::uint64x2_t; 4] {
    use core::arch::aarch64::{uint64x2_t, veorq_u64};
    use crate::field::gf2_128::aarch64::mul_const_prep_xor;
    #[inline(always)]
    unsafe fn xor3(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
        #[cfg(target_feature = "sha3")]
        {
            unsafe { core::arch::aarch64::veor3q_u64(a, b, c) }
        }
        #[cfg(not(target_feature = "sha3"))]
        {
            unsafe { veorq_u64(veorq_u64(a, b), c) }
        }
    }
    unsafe {
        let p0 = veorq_u64(v[0], v[1]);
        let p1 = veorq_u64(v[2], v[3]);
        let p2 = veorq_u64(v[4], v[5]);
        let p3 = veorq_u64(v[6], v[7]);
        let q3 = mul_const_prep_xor(constants[0], p1, v[3]);
        let q5 = mul_const_prep_xor(constants[1], p2, v[5]);
        let q7 = mul_const_prep_xor(constants[2], p3, v[7]);
        let t2 = veorq_u64(p2, p3);
        let t3 = veorq_u64(q5, q7);
        let out0 = xor3(p0, p1, t2);
        let out1 = xor3(v[1], q3, t3);
        let out2 = mul_const_prep_xor(constants[3], t2, veorq_u64(p1, p3));
        let out3 = mul_const_prep_xor(constants[3], t3, veorq_u64(q3, q7));
        [out0, out1, out2, out3]
    }
}

fn transpose_forward_ntt_factored_final_3layer_low_half(
    ntt: &AdditiveNttF128,
    data: &mut [F128],
    log_d: usize,
) {
    use rayon::prelude::*;

    assert!(log_d >= 3);
    assert_eq!(data.len(), 1usize << log_d);
    let eighth = data.len() >> 3;
    let layer_1_twiddles = [ntt.twiddle(1, 0), ntt.twiddle(1, 1)];
    let layer_2_twiddles: [F128; 4] = core::array::from_fn(|block| ntt.twiddle(2, block));
    assert_eq!(layer_1_twiddles[0], F128::ZERO);
    assert_eq!(layer_2_twiddles[0], F128::ZERO);
    assert_eq!(
        layer_2_twiddles[3],
        layer_2_twiddles[1] + layer_2_twiddles[2]
    );
    let constants = L0FactoredFinal3Constants {
        a: layer_2_twiddles[1],
        d: layer_2_twiddles[2],
        a_plus_d: layer_2_twiddles[3],
        b: layer_1_twiddles[1],
    };
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    let constants = {
        use core::arch::aarch64::uint64x2_t;
        use crate::field::gf2_128::aarch64::const_prep;
        // SAFETY: AES and the little-endian F128 lane layout are required.
        unsafe {
            [constants.a, constants.d, constants.a_plus_d, constants.b]
                .map(|t| const_prep(core::mem::transmute::<F128, uint64x2_t>(t)))
        }
    };
    let data_ptr = data.as_mut_ptr() as usize;
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    if pcs_slice4_enabled() && eighth.is_multiple_of(2) {
        use core::arch::aarch64::{vld1q_u64, vst1q_u64};
        (0..eighth / 2)
            .into_par_iter()
            .with_min_len(small_ntt_min_jobs(16))
            .for_each(|pair| {
                let row = 2 * pair;
                // SAFETY: each `pair` owns disjoint rows `2*pair` and `2*pair+1` across all 8 eighths.
                unsafe {
                    let ptr = data_ptr as *mut F128;
                    let mut va = [core::arch::aarch64::vdupq_n_u64(0); 8];
                    let mut vb = [core::arch::aarch64::vdupq_n_u64(0); 8];
                    for i in 0..8 {
                        let p = ptr.add(row + i * eighth).cast::<u64>();
                        va[i] = vld1q_u64(p);
                        vb[i] = vld1q_u64(p.add(2));
                    }
                    let ra = l0_factored_final3_prepared_row_q(va, constants);
                    let rb = l0_factored_final3_prepared_row_q(vb, constants);
                    for i in 0..4 {
                        let p = ptr.add(row + i * eighth).cast::<u64>();
                        vst1q_u64(p, ra[i]);
                        vst1q_u64(p.add(2), rb[i]);
                    }
                }
            });
        return;
    }
    (0..eighth)
        .into_par_iter()
        .with_min_len(small_ntt_min_jobs(8))
        .for_each(|row| {
            unsafe {
                let ptr = data_ptr as *mut F128;
                let values = core::array::from_fn(|i| *ptr.add(row + i * eighth));
                #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
                let retained = l0_factored_final3_prepared_row(values, constants);
                #[cfg(not(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little")))]
                let retained = l0_factored_final3_retained_row(values, constants);
                for (i, value) in retained.into_iter().enumerate() {
                    *ptr.add(row + i * eighth) = value;
                }
            }
        });
}

/// Fused XOR-add variant of [`transpose_forward_ntt_factored_final_3layer_low_half`]
/// that writes directly into `dst` (`dst[row + i*eighth] ^= retained[i]`), deleting
/// the intermediate `1 MiB` write/reload and separate XOR dispatch on L0 C2 merge.
pub(super) fn transpose_forward_ntt_factored_final_3layer_low_half_add_into(
    ntt: &AdditiveNttF128,
    data: &[F128],
    log_d: usize,
    dst: &mut [F128],
) {
    use rayon::prelude::*;

    assert!(log_d >= 3);
    assert_eq!(data.len(), 1usize << log_d);
    assert_eq!(dst.len(), data.len() >> 1);
    let eighth = data.len() >> 3;
    let layer_1_twiddles = [ntt.twiddle(1, 0), ntt.twiddle(1, 1)];
    let layer_2_twiddles: [F128; 4] = core::array::from_fn(|block| ntt.twiddle(2, block));
    assert_eq!(layer_1_twiddles[0], F128::ZERO);
    assert_eq!(layer_2_twiddles[0], F128::ZERO);
    assert_eq!(
        layer_2_twiddles[3],
        layer_2_twiddles[1] + layer_2_twiddles[2]
    );
    let constants = L0FactoredFinal3Constants {
        a: layer_2_twiddles[1],
        d: layer_2_twiddles[2],
        a_plus_d: layer_2_twiddles[3],
        b: layer_1_twiddles[1],
    };
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    let constants = {
        use core::arch::aarch64::uint64x2_t;
        use crate::field::gf2_128::aarch64::const_prep;
        unsafe {
            [constants.a, constants.d, constants.a_plus_d, constants.b]
                .map(|t| const_prep(core::mem::transmute::<F128, uint64x2_t>(t)))
        }
    };
    let src_ptr = data.as_ptr() as usize;
    let dst_ptr = dst.as_mut_ptr() as usize;
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    if pcs_slice4_enabled() && eighth.is_multiple_of(2) {
        use core::arch::aarch64::{veorq_u64, vld1q_u64, vst1q_u64};
        let n_pairs = eighth / 2;
        let run_chunk = |ci: usize| {
            let p_start = ci * 256;
            let p_end = (p_start + 256).min(n_pairs);
            let s_base = src_ptr as *const F128;
            let d_base = dst_ptr as *mut F128;
            unsafe {
                for pair in p_start..p_end {
                    let row = 2 * pair;
                    let mut va = [core::arch::aarch64::vdupq_n_u64(0); 8];
                    let mut vb = [core::arch::aarch64::vdupq_n_u64(0); 8];
                    for i in 0..8 {
                        let p = s_base.add(row + i * eighth).cast::<u64>();
                        va[i] = vld1q_u64(p);
                        vb[i] = vld1q_u64(p.add(2));
                    }
                    let ra = l0_factored_final3_prepared_row_q(va, constants);
                    let rb = l0_factored_final3_prepared_row_q(vb, constants);
                    for i in 0..4 {
                        let dp = d_base.add(row + i * eighth).cast::<u64>();
                        vst1q_u64(dp, veorq_u64(vld1q_u64(dp), ra[i]));
                        vst1q_u64(dp.add(2), veorq_u64(vld1q_u64(dp.add(2)), rb[i]));
                    }
                }
            }
        };
        let n_chunks = n_pairs.div_ceil(256);
        if n_chunks <= 1 || rayon::current_num_threads() <= 1 {
            for ci in 0..n_chunks {
                run_chunk(ci);
            }
        } else {
            crate::epool::run_caller_first_chunks(n_chunks, &run_chunk);
        }
        return;
    }
    (0..eighth)
        .into_par_iter()
        .with_min_len(small_ntt_min_jobs(8))
        .for_each(|row| unsafe {
            let s_base = src_ptr as *const F128;
            let d_base = dst_ptr as *mut F128;
            let values = core::array::from_fn(|i| *s_base.add(row + i * eighth));
            #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
            let retained = l0_factored_final3_prepared_row(values, constants);
            #[cfg(not(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little")))]
            let retained = l0_factored_final3_retained_row(values, constants);
            for (i, value) in retained.into_iter().enumerate() {
                *d_base.add(row + i * eighth) += value;
            }
        });
}

fn xor_collapse_cosets(data: &[F128], keep_log: usize) -> Vec<F128> {
    use rayon::prelude::*;

    let keep = 1usize << keep_log;
    assert!(data.len().is_power_of_two() && data.len() >= keep);
    let cosets = data.len() >> keep_log;
    // Pooled output with the coset-0 copy folded into the accumulate pass
    // (each chunk copies its own span, then adds the other cosets: the same
    // XOR sums in the same order), instead of a fresh serial `to_vec`.
    // `FLOCK_NO_SPARSE_NTT_SMALL_POOL` (any value) restores the `to_vec`.
    let pooled = if keep >= 8192 && crate::scratch::sparse_ntt_small_pool_enabled() {
        crate::scratch::take_sparse_ntt_small(keep)
    } else {
        None
    };
    let fused = pooled.is_some();
    let mut out = pooled.unwrap_or_else(|| data[..keep].to_vec());
    let add_cosets = |base: usize, chunk: &mut [F128]| {
        let len = chunk.len();
        if fused {
            chunk.copy_from_slice(&data[base..base + len]);
        }
        for coset in 1..cosets {
            let start = coset * keep + base;
            for (o, &s) in chunk.iter_mut().zip(&data[start..start + len]) {
                *o += s;
            }
        }
    };
    if keep >= 2 * SMALL_NTT_MIN_ELEMS {
        out.par_chunks_mut(SMALL_NTT_MIN_ELEMS)
            .enumerate()
            .for_each(|(ci, chunk)| add_cosets(ci * SMALL_NTT_MIN_ELEMS, chunk));
    } else {
        add_cosets(0, out.as_mut_slice());
    }
    out
}

#[cfg(test)]
fn transpose_forward_ntt_sparse_hashmap(
    ntt: &AdditiveNttF128,
    positions: &[usize],
    values: &[F128],
    log_d: usize,
    prefix_k: usize,
    truncate_final_group: bool,
) -> Vec<F128> {
    let (data, intro_msg) = transpose_forward_ntt_sparse_hashmap_impl(
        ntt,
        positions,
        values,
        log_d,
        prefix_k,
        truncate_final_group,
        None,
        false,
    );
    debug_assert!(intro_msg.is_none());
    data
}

fn transpose_forward_ntt_sparse_hashmap_impl(
    ntt: &AdditiveNttF128,
    positions: &[usize],
    values: &[F128],
    log_d: usize,
    prefix_k: usize,
    truncate_final_group: bool,
    round_f: Option<&[F128]>,
    use_l0_factored_final3: bool,
) -> (Vec<F128>, Option<SumcheckMessage>) {
    use rayon::prelude::*;
    use std::collections::HashMap;
    let n = 1usize << log_d;
    let window_len = 1usize << prefix_k;
    let window_mask = window_len - 1;

    let mut windows: HashMap<usize, Vec<F128>> = HashMap::new();
    for (&position, &value) in positions.iter().zip(values) {
        let window = windows
            .entry(position >> prefix_k)
            .or_insert_with(|| vec![F128::ZERO; window_len]);
        window[position & window_mask] += value;
    }

    let windows: Vec<(usize, Vec<F128>)> = windows.into_iter().collect();
    let processed: Vec<(usize, Vec<F128>)> = windows
        .into_par_iter()
        .with_min_len(small_ntt_min_jobs(window_len))
        .map(|(window_index, mut window)| {
            transform_active_window(ntt, &mut window, window_index, prefix_k, log_d);
            (window_index, window)
        })
        .collect();

    let mut data = vec![F128::ZERO; n];
    for (window_index, window) in processed {
        let start = window_index << prefix_k;
        data[start..start + window_len].copy_from_slice(&window);
    }

    let intro_msg = transpose_forward_ntt_dense_suffix_impl(
        ntt,
        &mut data,
        log_d,
        prefix_k,
        truncate_final_group,
        round_f,
        use_l0_factored_final3,
    );
    if truncate_final_group {
        data.truncate(n >> 1);
    }
    (data, intro_msg)
}

// ===================================================================
// ligero_commit
// ===================================================================

/// Codeword + Merkle tree for one Ligerito commitment level.
///
/// `mat` is row-major: `mat[pos * num_interleaved + lane]` for
/// `pos ∈ [0, block_len)`, `lane ∈ [0, num_interleaved)`. Each row
/// (one `pos` across all lanes) is one Merkle leaf.
pub(crate) struct LigeroWitness {
    pub mat: Vec<F128>,
    pub tree: Vec<Hash>,
    /// Zero-copy flat tree `(address, node count)` inside the persistent GPU
    /// L1 tree buffer, set only by [`ligero_commit_with_tree_view`] when the
    /// overlapped L1 Merkle session completes (then `tree` stays empty). The
    /// buffer is next written by the following prove's L1 commit, so the
    /// witness must be dropped before that — the ranked open drops it at the
    /// end of its first recursive level.
    tree_view: Option<(usize, usize)>,
    pub block_len: usize,
    pub num_interleaved: usize,
}

// Recycle the codeword matrix (128 MB for L1 at m=29) and the flat Merkle
// tree (16 MiB at L1) through their scratch pools when a level's witness is
// replaced/dropped.
impl Drop for LigeroWitness {
    fn drop(&mut self) {
        crate::scratch::give_f128(std::mem::take(&mut self.mat));
        crate::scratch::give_hash_tree(std::mem::take(&mut self.tree));
    }
}

// SumcheckProver owns the two witness-sized polynomials of the open (the
// packed witness `f` and the γ-combined basis) plus the fold ping-pong
// spares — recycle all four on drop.
impl Drop for SumcheckProver {
    fn drop(&mut self) {
        crate::scratch::give_f128(std::mem::take(&mut self.f));
        crate::scratch::give_f128(std::mem::take(&mut self.combined_basis));
        crate::scratch::give_f128(std::mem::take(&mut self.spare_f));
        crate::scratch::give_f128(std::mem::take(&mut self.spare_b));
    }
}

impl LigeroWitness {
    #[inline]
    pub fn row(&self, pos: usize) -> &[F128] {
        let start = pos * self.num_interleaved;
        &self.mat[start..start + self.num_interleaved]
    }

    #[inline]
    pub fn root(&self) -> Hash {
        let nodes = self.nodes();
        nodes[nodes.len() - 1]
    }

    /// The flat Merkle tree, wherever it lives (owned or the GPU view).
    #[inline]
    pub(crate) fn nodes(&self) -> &[Hash] {
        match self.tree_view {
            // SAFETY: see the `tree_view` field contract — the address spans
            // `len` initialized hashes of a drained, process-persistent Metal
            // shared buffer that nothing writes while this witness lives.
            Some((addr, len)) => unsafe { core::slice::from_raw_parts(addr as *const Hash, len) },
            None => &self.tree,
        }
    }
}

/// Reshape `poly` (length `num_interleaved · msg_cols`) into a
/// `block_len × num_interleaved` SoA matrix, RS-encode each lane via the
/// LCH additive NTT (non-systematic: pad message with zeros to `block_len`,
/// then forward-transform), and Merkle-commit the rows.
///
/// `poly` layout: **LSB-first lane index** — `poly[col * num_interleaved + lane]`.
/// The first `log_num_interleaved` LSB variables of the multilinear poly are the
/// lane indices, so `partial_eval_lsb(poly, lane_challenges)` produces the
/// next-level poly directly. This composes cleanly with sumcheck folds.
pub(crate) fn ligero_commit(
    poly: &[F128],
    log_msg_cols: usize,
    log_num_interleaved: usize,
    log_inv_rate: usize,
    ntt: &AdditiveNttF128,
    kind: HashKind,
) -> LigeroWitness {
    ligero_commit_select(
        poly,
        log_msg_cols,
        log_num_interleaved,
        log_inv_rate,
        ntt,
        kind,
        false,
    )
}

/// Shared dispatch of [`ligero_commit`] / [`ligero_commit_with_tree_view`].
/// The per-level `FLOCK_NO_RECURSIVE_FROM_MESSAGE_L{1,2}` term of
/// [`ligero_commit_select`] (one commit per recursive level), kept once per
/// process by name (`FLOCK_NO_ENV_ONCE_SWEEP` restores the per-call lookup).
#[inline]
fn recursive_from_message_level_clear(name: &str) -> bool {
    match name {
        "FLOCK_NO_RECURSIVE_FROM_MESSAGE_L1" => crate::env_once_sweep!(
            std::env::var_os("FLOCK_NO_RECURSIVE_FROM_MESSAGE_L1").is_none()
        ),
        "FLOCK_NO_RECURSIVE_FROM_MESSAGE_L2" => crate::env_once_sweep!(
            std::env::var_os("FLOCK_NO_RECURSIVE_FROM_MESSAGE_L2").is_none()
        ),
        _ => std::env::var_os(name).is_none(),
    }
}

fn ligero_commit_select(
    poly: &[F128],
    log_msg_cols: usize,
    log_num_interleaved: usize,
    log_inv_rate: usize,
    ntt: &AdditiveNttF128,
    kind: HashKind,
    allow_tree_view: bool,
) -> LigeroWitness {
    let level_opt_out = match (log_msg_cols, log_num_interleaved, log_inv_rate) {
        (16, 3, 2) => Some("FLOCK_NO_RECURSIVE_FROM_MESSAGE_L1"),
        (13, 3, 3) => Some("FLOCK_NO_RECURSIVE_FROM_MESSAGE_L2"),
        _ => None,
    };
    let recursive_from_message_shape = kind == HashKind::Blake3 && level_opt_out.is_some();
    let level_enabled = level_opt_out.is_some_and(recursive_from_message_level_clear);
    let fuse_from_message = cfg!(all(
        target_os = "macos",
        target_arch = "aarch64",
        target_feature = "aes"
    )) && recursive_from_message_shape
        && level_enabled
        && recursive_from_message_env_clear();
    ligero_commit_impl_view(
        poly,
        log_msg_cols,
        log_num_interleaved,
        log_inv_rate,
        ntt,
        kind,
        fuse_from_message,
        allow_tree_view,
    )
}

/// Kill switch for the subtree-parallel recursive Merkle builder
/// (`FLOCK_NO_PCS_SUBTREE=1`, exact).
fn op_small_merkle_serial_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("FLOCK_NO_OP_SMALL_MERKLE").map_or(true, |v| v != "1")
    });
    *ON
}

fn recursive_subtree_merkle_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("FLOCK_NO_PCS_SUBTREE").map_or(true, |v| v != "1")
    });
    *ON
}

/// [`ligero_commit`] whose overlapped-L1 GPU tree may be returned as a
/// zero-copy view (`LigeroWitness::tree_view`) instead of a 16 MiB copy-out.
/// Same codeword, same tree bytes, same root; only where the nodes live
/// differs. Callers must read the tree through [`LigeroWitness::nodes`] and
/// drop the witness before the next L1-shape commit.
pub(crate) fn ligero_commit_with_tree_view(
    poly: &[F128],
    log_msg_cols: usize,
    log_num_interleaved: usize,
    log_inv_rate: usize,
    ntt: &AdditiveNttF128,
    kind: HashKind,
) -> LigeroWitness {
    ligero_commit_select(
        poly,
        log_msg_cols,
        log_num_interleaved,
        log_inv_rate,
        ntt,
        kind,
        l1_tree_view_env_on(),
    )
}

/// Implementation split so the exact matrix/tree oracle can force the new
/// path independently of target-feature and environment dispatch.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn ligero_commit_impl(
    poly: &[F128],
    log_msg_cols: usize,
    log_num_interleaved: usize,
    log_inv_rate: usize,
    ntt: &AdditiveNttF128,
    kind: HashKind,
    fuse_from_message: bool,
) -> LigeroWitness {
    ligero_commit_impl_view(
        poly,
        log_msg_cols,
        log_num_interleaved,
        log_inv_rate,
        ntt,
        kind,
        fuse_from_message,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn ligero_commit_impl_view(
    poly: &[F128],
    log_msg_cols: usize,
    log_num_interleaved: usize,
    log_inv_rate: usize,
    ntt: &AdditiveNttF128,
    kind: HashKind,
    fuse_from_message: bool,
    allow_tree_view: bool,
) -> LigeroWitness {
    let msg_cols = 1usize << log_msg_cols;
    let num_interleaved = 1usize << log_num_interleaved;
    let block_len = msg_cols << log_inv_rate;
    let log_block_len = log_msg_cols + log_inv_rate;
    assert_eq!(poly.len(), num_interleaved * msg_cols);
    assert!(log_block_len <= ntt.log_domain_size());

    let timing = commit_trace_env();
    let total_start = timing.then(std::time::Instant::now);

    // LSB-lane layout: input matches `data[pos * num_interleaved + lane]`.
    // The first `log_inv_rate` layers on zero-padded coefficients are pure
    // copies. The ordinary path materializes those replicas; the exact ranked
    // recursive shapes fuse that logical state into their first radix-8 pass.
    let codeword_len = block_len * num_interleaved;
    let alloc_start = timing.then(std::time::Instant::now);
    let mut mat = crate::scratch::take_f128(codeword_len);
    let alloc_elapsed = alloc_start.map_or(std::time::Duration::ZERO, |t| t.elapsed());
    let mut fill_elapsed = std::time::Duration::ZERO;
    // L1 NTT/Merkle-leaf overlap: the transform fires a per-finalized-chunk
    // callback with a never-touched-again guarantee, so each chunk's disjoint
    // leaf range is hashed on the otherwise idle GPU while the CPU is still
    // producing the remaining chunks. Transcript-legal (no observe/sample
    // between NTT start and the root observe); `begin` pays every init/wrap
    // cost before the race clocks below and returns `None` whenever the
    // incumbent must run instead (kill switch `FLOCK_NO_L1_MERKLE_OVERLAP=1`,
    // `FLOCK_NO_GPU_RECURSIVE_MERKLE=1`, latch Off, non-L1 shape, any Metal
    // failure).
    let leaf_size_bytes = num_interleaved * core::mem::size_of::<F128>();
    let overlap = if fuse_from_message && kind == HashKind::Blake3 && leaf_size_bytes == 128 {
        crate::gpu_commit::gpu_l1_merkle_overlap_begin(
            mat.as_ptr().cast::<u8>(),
            codeword_len * core::mem::size_of::<F128>(),
            block_len,
        )
    } else {
        None
    };
    let ntt_start = timing.then(std::time::Instant::now);
    let mut raced_tree: Option<Vec<Hash>> = None;
    let mut race_ran = false;
    let mut overlap_session: Option<crate::gpu_commit::L1MerkleOverlap> = None;
    let mut fused_merkle_tree: Option<Vec<Hash>> = None;
    match overlap {
        // First eligible L1 commit of the process (the warmup prove):
        // dual-run overlapped-then-incumbent and latch the faster arm. The
        // race's tree (the incumbent arm's) lands in `raced_tree`; `None`
        // there means the CPU builder below, exactly the incumbent fallback.
        Some(session) if session.measuring() => {
            raced_tree = l1_overlap_warmup_race(
                session,
                poly,
                &mut mat,
                num_interleaved,
                log_inv_rate,
                ntt,
                block_len,
            );
            race_ran = true;
        }
        Some(session) => {
            if !recursive_l1_l2_ntt_from_message_and_then(
                ntt,
                poly,
                &mut mat,
                num_interleaved,
                log_inv_rate,
                |offset, chunk| session.chunk_ready(offset, chunk.len()),
            ) {
                ntt.forward_transform_interleaved_from_message_fused3_and_then(
                    poly,
                    &mut mat,
                    num_interleaved,
                    log_inv_rate,
                    |offset, chunk| session.chunk_ready(offset, chunk.len()),
                );
            }
            overlap_session = Some(session);
        }
        None if fuse_from_message => {
            // Write the first nontrivial radix-8 result straight from the
            // compact message into stale codeword storage. This deletes the
            // full replica fill and the first pass's destination reads/RFOs.
            // For ranked L2 (`block_len == 65536`, 128B BLAKE3 leaves), also
            // hash each 32 KiB quarter straight into the pooled Merkle tree
            // while 100% L1D-hot (eliminates the second dispatch and 8 MiB SLC
            // round-trip).
            if kind == HashKind::Blake3 && leaf_size_bytes == 128 && block_len == 65536 {
                fused_merkle_tree = recursive_l2_ntt_fused_merkle(
                    ntt,
                    poly,
                    &mut mat,
                    num_interleaved,
                    log_inv_rate,
                );
            }
            if fused_merkle_tree.is_none()
                && !recursive_l1_l2_ntt_from_message_and_then(
                    ntt,
                    poly,
                    &mut mat,
                    num_interleaved,
                    log_inv_rate,
                    |_, _| {},
                )
            {
                ntt.forward_transform_interleaved_from_message_fused3(
                    poly,
                    &mut mat,
                    num_interleaved,
                    log_inv_rate,
                );
            }
        }
        None => {
            if kind == HashKind::Blake3
                && leaf_size_bytes == 128
                && matches!(block_len, 16384 | 4096 | 1024)
            {
                fused_merkle_tree = recursive_l345_ntt_fused_merkle(
                    ntt,
                    poly,
                    &mut mat,
                    num_interleaved,
                    log_inv_rate,
                );
            }
            if fused_merkle_tree.is_none()
                && !recursive_l345_ntt_from_message(
                    ntt,
                    poly,
                    &mut mat,
                    num_interleaved,
                    log_inv_rate,
                )
            {
                let fill_start = timing.then(std::time::Instant::now);
                super::commit::replicate_message_fill(&mut mat, poly);
                fill_elapsed = fill_start.map_or(std::time::Duration::ZERO, |t| t.elapsed());
                // RS-encode every lane in one call (each lane is one independent NTT).
                ntt.forward_transform_interleaved_from_layer(&mut mat, num_interleaved, log_inv_rate);
            }
        }
    }
    let ntt_elapsed = ntt_start
        .map_or(std::time::Duration::ZERO, |t| t.elapsed())
        .saturating_sub(fill_elapsed);

    // Merkle over rows. One leaf = `num_interleaved` consecutive F128 = 16·num_interleaved bytes.
    let merkle_start = timing.then(std::time::Instant::now);
    let data_bytes: &[u8] = unsafe {
        core::slice::from_raw_parts(
            mat.as_ptr() as *const u8,
            mat.len() * core::mem::size_of::<F128>(),
        )
    };
    debug_assert_eq!(data_bytes.len(), block_len * leaf_size_bytes);
    // The 128-byte-leaf recursive shapes are the only serial CPU BLAKE3
    // blocks in the opening spine while the GPU sits idle; the offload
    // returns the bit-identical flat tree or `None` for the exact CPU path
    // (kill switch `FLOCK_NO_GPU_RECURSIVE_MERKLE=1`, non-Blake3 hashes,
    // other shapes, and every GPU failure).
    let mut tree_view: Option<(usize, usize)> = None;
    let gpu_tree = if let Some(tree) = fused_merkle_tree {
        Some(tree)
    } else if race_ran {
        raced_tree
    } else if let Some(session) = overlap_session {
        // Drain the overlapped leaf pass; any failure falls back to the
        // incumbent whole-tree offload (then the CPU builder) — exact same
        // bytes either way. A view caller skips the copy-out and reads the
        // drained tree buffer in place.
        if allow_tree_view {
            match session.finish_view() {
                Some(view) => {
                    tree_view = Some(view);
                    Some(Vec::new())
                }
                None => crate::gpu_commit::gpu_recursive_merkle_blake3(data_bytes, block_len),
            }
        } else {
            session
                .finish()
                .or_else(|| crate::gpu_commit::gpu_recursive_merkle_blake3(data_bytes, block_len))
        }
    } else if matches!(kind, HashKind::Blake3) && leaf_size_bytes == 128 {
        crate::gpu_commit::gpu_recursive_merkle_blake3(data_bytes, block_len)
    } else {
        None
    };
    let tree = match gpu_tree {
        Some(tree) => tree,
        // Pooled tree storage for the CPU builder (the GPU offload's
        // copy-out is pooled inside `gpu_recursive_merkle_blake3`): same
        // fault/munmap argument, byte-identical output.
        None => {
            // Recursive 128-byte-leaf trees (2^10..2^16 leaves, L2..L5 on the
            // ranked shape) are built as 64 aligned subtrees (32 at 2^10) in
            // one P+E chunk queue instead of a leaf pass plus one parallel
            // region per wide level and a serial tail: same kernels per node,
            // byte-identical tree. A/B-CONTROL: FLOCK_NO_PCS_SUBTREE=1.
            let lb = block_len.trailing_zeros() as usize;
            let slice8 = pcs_slice8_enabled();
            let sub_log = if recursive_subtree_merkle_enabled()
                && (10..=16).contains(&lb)
                && leaf_size_bytes == 128
            {
                if slice8 && lb == 16 {
                    // L2 (8 MiB, 65536 leaves): 256 x 256-leaf (32 KiB) Hetero subtrees cut E-core tail 4x.
                    8
                } else if slice8 && lb == 14 {
                    // L3 (2 MiB, 16384 leaves): 128 x 128-leaf (16 KiB) Hetero subtrees halve E-core tail.
                    7
                } else {
                    (lb - 6).clamp(5, 10)
                }
            } else {
                0
            };
            if sub_log > 0 && lb <= 10 && op_small_merkle_serial_enabled() {
                merkle::merkle_tree_into_subtrees_serial(
                    crate::scratch::take_hash_tree(2 * block_len - 1),
                    data_bytes,
                    block_len,
                    kind,
                    sub_log,
                )
            } else if sub_log > 0 {
                merkle::merkle_tree_into_subtrees(
                    crate::scratch::take_hash_tree(2 * block_len - 1),
                    data_bytes,
                    block_len,
                    kind,
                    sub_log,
                )
            } else {
                merkle::merkle_tree_into(
                    crate::scratch::take_hash_tree(2 * block_len - 1),
                    data_bytes,
                    block_len,
                    kind,
                )
            }
        }
    };
    let merkle_elapsed = merkle_start.map_or(std::time::Duration::ZERO, |t| t.elapsed());

    if timing {
        let level = match (log_msg_cols, log_num_interleaved, log_inv_rate) {
            (16, 3, 2) => Some("L1"),
            (13, 3, 3) => Some("L2"),
            (10, 3, 4) => Some("L3"),
            (7, 3, 5) => Some("L4"),
            (4, 3, 6) => Some("L5"),
            _ => None,
        };
        if let Some(level) = level {
            let total_elapsed = total_start.expect("timing start").elapsed();
            eprintln!(
                "    [recursive-commit {level}] fused={fuse_from_message} alloc={:.2} ms fill={:.2} ms ntt={:.2} ms merkle={:.2} ms total={:.2} ms",
                alloc_elapsed.as_secs_f64() * 1e3,
                fill_elapsed.as_secs_f64() * 1e3,
                ntt_elapsed.as_secs_f64() * 1e3,
                merkle_elapsed.as_secs_f64() * 1e3,
                total_elapsed.as_secs_f64() * 1e3,
            );
        }
    }

    LigeroWitness {
        mat,
        tree,
        tree_view,
        block_len,
        num_interleaved,
    }
}

/// L1 overlap warmup race (see `gpu_commit::l1_overlap_report`): decide the
/// process latch by racing the overlapped commit arm against the incumbent
/// over the same message and codeword storage — the fused3 transform rewrites
/// every codeword element from `poly`, so re-running is byte-idempotent. An
/// untimed incumbent PRIMER first brings the codeword, wrap and GPU to the
/// stationary hot state the timed prove sees (without it the first arm eats
/// the cold-clock/cold-cache bias alone); each arm then runs three times and
/// the per-arm MINIMUM walls race, damping scheduler noise. Every overlapped
/// tree is byte-compared against the incumbent's; any mismatch or failure
/// latches Off. Returns an INCUMBENT-arm GPU tree (`None` → the caller's CPU
/// builder), so the warmup prove's bytes never depend on the overlapped arm.
/// Specialized pure-CPU AArch64 NEON forward interleaved NTT for the post-commit
/// unmasked L1 (`log_d = 18, start_layer = 2, 8 lanes`) and L2 (`log_d = 16,
/// start_layer = 3, 8 lanes`) recursive commits.
///
/// Key wins over the generic `AdditiveNttF128` recursive path:
/// 1. Top pass reads `msg` ONCE per 32-row L1D-hot tile across all 4 (L1) / 8 (L2)
///    blocks (`-75%`/`-87.5%` message reads) using `ABSORB=true` + zero-root block 0.
/// 2. Deep pass replaces 6 radix-4/radix-8 sweeps (L1) and 5 radix-4 sweeps (L2) with
///    4 passes (`3+3+3+4` / `3+3+3+3`) on L1 and 3 passes (`3+3+4`) on L2, using
///    zero-spill radix-8 `ABSORB=true` blocks and a zero-spill fused final-4 kernel
///    exploiting the exact `tw.hi == 0` invariant on the last 3 standard-basis layers
///    (`15..18` on L1, `13..16` on L2), deleting 81,920 tiny-block calls and 258K `LazyLock` checks.
/// 3. Preserves the exact `finish_chunk(offset, sub_data)` contract for GPU L1 Merkle overlap.
#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
mod l1_l2_ntt {
    use super::*;
    use core::arch::aarch64::*;
    use core::mem::transmute;

    type Prep = (uint64x2_t, uint64x2_t);

    #[inline(always)]
    unsafe fn xor3(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
        #[cfg(target_feature = "sha3")]
        {
            unsafe { veor3q_u64(a, b, c) }
        }
        #[cfg(not(target_feature = "sha3"))]
        {
            unsafe { veorq_u64(veorq_u64(a, b), c) }
        }
    }

    #[inline(always)]
    unsafe fn fused_pmull_lo_acc(acc: uint64x2_t, a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        let out: uint64x2_t;
        unsafe {
            core::arch::asm!(
                "pmull {o:v}.1q, {a:v}.1d, {b:v}.1d",
                "eor {o:v}.16b, {o:v}.16b, {c:v}.16b",
                a = in(vreg) a,
                b = in(vreg) b,
                c = in(vreg) acc,
                o = out(vreg) out,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        out
    }

    #[inline(always)]
    unsafe fn fused_pmull_hi_acc(acc: uint64x2_t, a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        let out: uint64x2_t;
        unsafe {
            core::arch::asm!(
                "pmull2 {o:v}.1q, {a:v}.2d, {b:v}.2d",
                "eor {o:v}.16b, {o:v}.16b, {c:v}.16b",
                a = in(vreg) a,
                b = in(vreg) b,
                c = in(vreg) acc,
                o = out(vreg) out,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        out
    }

    #[inline(always)]
    unsafe fn cross_sum_q(v: uint64x2_t, t1: uint64x2_t) -> uint64x2_t {
        let out: uint64x2_t;
        unsafe {
            core::arch::asm!(
                "pmull {p:v}.1q, {v:v}.1d, {t:v}.1d",
                "pmull2 {o:v}.1q, {v:v}.2d, {t:v}.2d",
                "eor {o:v}.16b, {o:v}.16b, {p:v}.16b",
                v = in(vreg) v,
                t = in(vreg) t1,
                p = out(vreg) _,
                o = out(vreg) out,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        out
    }

    #[inline(always)]
    unsafe fn fold_x64_into(l: uint64x2_t, m: uint64x2_t) -> uint64x2_t {
        unsafe {
            let s = veorq_u64(l, vextq_u64::<1>(vdupq_n_u64(0), m));
            let out: uint64x2_t;
            core::arch::asm!(
                "pmull2 {o:v}.1q, {m:v}.2d, {k:v}.2d",
                "eor {o:v}.16b, {o:v}.16b, {s:v}.16b",
                m = in(vreg) m,
                k = in(vreg) vdupq_n_u64(0x87),
                s = in(vreg) s,
                o = out(vreg) out,
                options(pure, nomem, nostack, preserves_flags),
            );
            out
        }
    }

    #[inline(always)]
    unsafe fn fold_x64_plus_into(l: uint64x2_t, m: uint64x2_t, extra: uint64x2_t) -> uint64x2_t {
        unsafe {
            let s = xor3(l, vextq_u64::<1>(vdupq_n_u64(0), m), extra);
            let out: uint64x2_t;
            core::arch::asm!(
                "pmull2 {o:v}.1q, {m:v}.2d, {k:v}.2d",
                "eor {o:v}.16b, {o:v}.16b, {s:v}.16b",
                m = in(vreg) m,
                k = in(vreg) vdupq_n_u64(0x87),
                s = in(vreg) s,
                o = out(vreg) out,
                options(pure, nomem, nostack, preserves_flags),
            );
            out
        }
    }

    #[inline(always)]
    unsafe fn three_coeffs(t: uint64x2_t) -> Prep {
        unsafe {
            let r = transmute::<u128, uint64x2_t>(vmull_high_p64(
                vreinterpretq_p64_u64(t),
                vreinterpretq_p64_u64(vdupq_n_u64(0x87)),
            ));
            let lo = vzip1q_u64(t, r);
            let mid = veorq_u64(vextq_u64::<1>(t, t), vzip2q_u64(vdupq_n_u64(0), r));
            (lo, mid)
        }
    }

    #[inline(always)]
    unsafe fn three_fold_zero(u: uint64x2_t, v: uint64x2_t, t: Prep) -> (uint64x2_t, uint64x2_t) {
        unsafe {
            let nu = fused_pmull_hi_acc(fused_pmull_lo_acc(u, v, t.0), v, t.0);
            let mid = cross_sum_q(v, t.1);
            let fu = fold_x64_into(nu, mid);
            (fu, veorq_u64(v, fu))
        }
    }

    #[inline(always)]
    unsafe fn three_fold(
        u: uint64x2_t,
        v: uint64x2_t,
        t: Prep,
        p: uint64x2_t,
    ) -> (uint64x2_t, uint64x2_t) {
        unsafe {
            let nu = fused_pmull_hi_acc(fused_pmull_lo_acc(u, v, t.0), v, t.0);
            let mid = fused_pmull_hi_acc(fused_pmull_lo_acc(p, v, t.1), v, t.1);
            let fu = fold_x64_into(nu, mid);
            (fu, veorq_u64(v, fu))
        }
    }

    #[inline(always)]
    unsafe fn fused3_prepared_absorb_q(v: &mut [uint64x2_t; 8], t: &[Prep; 7]) {
        unsafe {
            let [x0, x1, x2, x3, x4, x5, x6, x7] = *v;
            let u0 = fused_pmull_hi_acc(fused_pmull_lo_acc(x0, x4, t[0].0), x4, t[0].0);
            let p0 = cross_sum_q(x4, t[0].1);
            let u1 = fused_pmull_hi_acc(fused_pmull_lo_acc(x1, x5, t[0].0), x5, t[0].0);
            let p1 = cross_sum_q(x5, t[0].1);
            let (u2, r6) = three_fold_zero(x2, x6, t[0]);
            let (u3, r7) = three_fold_zero(x3, x7, t[0]);
            let u0b = fused_pmull_hi_acc(fused_pmull_lo_acc(u0, u2, t[1].0), u2, t[1].0);
            let q0 = fused_pmull_hi_acc(fused_pmull_lo_acc(p0, u2, t[1].1), u2, t[1].1);
            let (u1b, r3) = three_fold(u1, u3, t[1], p1);
            let u4p = fused_pmull_hi_acc(fused_pmull_lo_acc(u0, r6, t[2].0), r6, t[2].0);
            let q4 = fused_pmull_hi_acc(fused_pmull_lo_acc(p0, r6, t[2].1), r6, t[2].1);
            let r6b = xor3(r6, u4p, x4);
            let l5 = fused_pmull_hi_acc(fused_pmull_lo_acc(u1, r7, t[2].0), r7, t[2].0);
            let m5 = fused_pmull_hi_acc(fused_pmull_lo_acc(p1, r7, t[2].1), r7, t[2].1);
            let u5b = fold_x64_plus_into(l5, m5, x5);
            let r7b = veorq_u64(r7, u5b);
            let (o0, o1) = three_fold(u0b, u1b, t[3], q0);
            let l2 = fused_pmull_hi_acc(fused_pmull_lo_acc(u0b, r3, t[4].0), r3, t[4].0);
            let m2 = fused_pmull_hi_acc(fused_pmull_lo_acc(q0, r3, t[4].1), r3, t[4].1);
            let o2 = fold_x64_plus_into(l2, m2, u2);
            let o3 = veorq_u64(r3, o2);
            let l4 = fused_pmull_hi_acc(fused_pmull_lo_acc(u4p, u5b, t[5].0), u5b, t[5].0);
            let m4 = fused_pmull_hi_acc(fused_pmull_lo_acc(q4, u5b, t[5].1), u5b, t[5].1);
            let o4 = fold_x64_plus_into(l4, m4, x4);
            let o5 = veorq_u64(u5b, o4);
            let (o6, o7) = three_fold(r6b, r7b, t[6], q4);
            *v = [o0, o1, o2, o3, o4, o5, o6, o7];
        }
    }

    #[inline(always)]
    unsafe fn fused3_zero_root_prepared_q(
        v: &mut [uint64x2_t; 8],
        t2: Prep,
        t4: Prep,
        t5: Prep,
        t6: Prep,
    ) {
        unsafe {
            v[4] = veorq_u64(v[0], v[4]);
            v[5] = veorq_u64(v[1], v[5]);
            v[6] = veorq_u64(v[2], v[6]);
            v[7] = veorq_u64(v[3], v[7]);
            v[2] = veorq_u64(v[0], v[2]);
            v[3] = veorq_u64(v[1], v[3]);
            let u4 = fused_pmull_hi_acc(fused_pmull_lo_acc(v[4], v[6], t2.0), v[6], t2.0);
            let p4 = cross_sum_q(v[6], t2.1);
            v[6] = veorq_u64(v[6], u4);
            v[4] = u4;
            let (a, b) = three_fold_zero(v[5], v[7], t2);
            v[5] = a;
            v[7] = b;
            v[1] = veorq_u64(v[0], v[1]);
            let (a, b) = three_fold_zero(v[2], v[3], t4);
            v[2] = a;
            v[3] = b;
            let (a, b) = three_fold(v[4], v[5], t5, p4);
            v[4] = a;
            v[5] = b;
            let (a, b) = three_fold(v[6], v[7], t6, p4);
            v[6] = a;
            v[7] = b;
        }
    }

    #[inline(always)]
    unsafe fn load_pair_q(ptr: *const F128) -> (uint64x2_t, uint64x2_t) {
        let (a, b);
        unsafe {
            core::arch::asm!(
                "ldp {a:q}, {b:q}, [{ptr}]",
                ptr = in(reg) ptr,
                a = out(vreg) a,
                b = out(vreg) b,
                options(readonly, nostack, preserves_flags),
            );
        }
        (a, b)
    }

    #[inline(always)]
    unsafe fn store_pair_q(ptr: *mut F128, a: uint64x2_t, b: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stp {a:q}, {b:q}, [{ptr}]",
                ptr = in(reg) ptr,
                a = in(vreg) a,
                b = in(vreg) b,
                options(nostack, preserves_flags),
            );
        }
    }

    #[inline(always)]
    unsafe fn store_pair_q_adv(ptr: &mut *mut F128, a: uint64x2_t, b: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stp {a:q}, {b:q}, [{ptr}], #32",
                ptr = inout(reg) *ptr,
                a = in(vreg) a,
                b = in(vreg) b,
                options(nostack, preserves_flags),
            );
        }
    }

    #[inline(always)]
    unsafe fn store_pair_nt(dst: *mut F128, x: uint64x2_t, y: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stnp {x:q}, {y:q}, [{dst}]",
                dst = in(reg) dst,
                x = in(vreg) x,
                y = in(vreg) y,
                options(nostack, preserves_flags),
            );
        }
    }

    #[inline(always)]
    unsafe fn low_fold_zero(u: uint64x2_t, v: uint64x2_t, t: uint64x2_t) -> (uint64x2_t, uint64x2_t) {
        unsafe {
            let nu = fused_pmull_lo_acc(u, v, t);
            let mid = transmute::<u128, uint64x2_t>(vmull_high_p64(
                vreinterpretq_p64_u64(v),
                vreinterpretq_p64_u64(t),
            ));
            let fu = fold_x64_into(nu, mid);
            (fu, veorq_u64(v, fu))
        }
    }

    #[inline(always)]
    unsafe fn low_fold(
        u: uint64x2_t,
        v: uint64x2_t,
        t: uint64x2_t,
        p: uint64x2_t,
    ) -> (uint64x2_t, uint64x2_t) {
        unsafe {
            let nu = fused_pmull_lo_acc(u, v, t);
            let mid = fused_pmull_hi_acc(p, v, t);
            let fu = fold_x64_into(nu, mid);
            (fu, veorq_u64(v, fu))
        }
    }

    /// Evaluate one destination block for 8 staged input rows (`in_buf`: 8 KiB contiguous),
    /// draining each 128 B cache line with non-temporal `stnp` pairs (zero RFOs, zero L1D/L2
    /// eviction of `in_buf`, zero Q-register spills).
    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn eval_staged_block<const ZERO_ROOT: bool>(
        in_buf: *const F128,
        dst_b: *mut F128,
        step: usize,
        r0: usize,
        p: &[Prep; 7],
    ) {
        unsafe {
            let mut out_buf = [core::mem::MaybeUninit::<F128>::uninit(); 64];
            let (t2, t4, t5, t6) = (p[2], p[4], p[5], p[6]);
            for rr in 0..8usize {
                let off = (r0 + rr) * 8;
                let in_r = in_buf.add(rr * 64);
                for lane in 0..8usize {
                    let mut v: [uint64x2_t; 8] =
                        core::array::from_fn(|i| vld1q_u64(in_r.add(i * 8 + lane).cast()));
                    if ZERO_ROOT {
                        fused3_zero_root_prepared_q(&mut v, t2, t4, t5, t6);
                    } else {
                        fused3_prepared_absorb_q(&mut v, p);
                    }
                    for i in 0..8usize {
                        vst1q_u64(out_buf.as_mut_ptr().add(i * 8 + lane).cast(), v[i]);
                    }
                }
                for i in 0..8usize {
                    let sr = out_buf.as_ptr().add(i * 8).cast::<F128>();
                    let dr = dst_b.add(off + i * step);
                    let (a0, a1) = load_pair_q(sr);
                    store_pair_nt(dr, a0, a1);
                    let (a2, a3) = load_pair_q(sr.add(2));
                    store_pair_nt(dr.add(2), a2, a3);
                    let (a4, a5) = load_pair_q(sr.add(4));
                    store_pair_nt(dr.add(4), a4, a5);
                    let (a6, a7) = load_pair_q(sr.add(6));
                    store_pair_nt(dr.add(6), a6, a7);
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn from_src_staged_8rows_8lanes(
        src: *const F128,
        dst_base: *mut F128,
        eighth: usize,
        block_elems: usize,
        num_blocks: usize,
        row_start: usize,
        row_end: usize,
        preps: &[[Prep; 7]],
    ) {
        unsafe {
            let mut in_buf = [core::mem::MaybeUninit::<F128>::uninit(); 8 * 64];
            let step = eighth * 8;
            let mut r0 = row_start;
            while r0 < row_end {
                // Gather 8 rows across all 8 eighths ONCE into 8 KiB contiguous stack `in_buf`.
                for rr in 0..8usize {
                    let off = (r0 + rr) * 8;
                    for i in 0..8usize {
                        let s = src.add(off + i * step);
                        let d = in_buf.as_mut_ptr().add(rr * 64 + i * 8).cast::<F128>();
                        let (a0, a1) = load_pair_q(s);
                        store_pair_q(d, a0, a1);
                        let (a2, a3) = load_pair_q(s.add(2));
                        store_pair_q(d.add(2), a2, a3);
                        let (a4, a5) = load_pair_q(s.add(4));
                        store_pair_q(d.add(4), a4, a5);
                        let (a6, a7) = load_pair_q(s.add(6));
                        store_pair_q(d.add(6), a6, a7);
                    }
                }
                eval_staged_block::<true>(in_buf.as_ptr().cast(), dst_base, step, r0, &preps[0]);
                for b in 1..num_blocks {
                    eval_staged_block::<false>(
                        in_buf.as_ptr().cast(),
                        dst_base.add(b * block_elems),
                        step,
                        r0,
                        &preps[b],
                    );
                }
                r0 += 8;
            }
        }
    }

    #[inline]
    fn w8_rad8_direct_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("FLOCK_NO_W8_RAD8_DIRECT").is_none())
    }

    /// Alias-free 2-lane interleaved radix-8 for the 1 MiB L1 lead sweep (`eighth = 1024`,
    /// stride = 128 KiB): gathers all 8 cache lines into 1 KiB stack `buf` via fixed-offset
    /// `ldp`/`stp`, evaluates 4 lane pairs interleaved in-place in `buf` (full 2-lane PMULL ILP,
    /// zero 128 KiB L1D set thrashing on 64 KiB E-cores/P-cores), then drains each 128 B cache
    /// line whole back to `p0..p7` via fixed-offset `ldp`/`stp`.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn radix8_staged_2lane_direct<const ZERO_ROOT: bool>(
        ptr: *mut F128,
        eighth: usize,
        tw: &[F128; 7],
    ) {
        unsafe {
            let p: [Prep; 7] = core::array::from_fn(|i| three_coeffs(transmute(tw[i])));
            let mut buf = [core::mem::MaybeUninit::<F128>::uninit(); 64];
            let step = eighth * 8;
            let mut p0 = ptr;
            let mut p1 = p0.add(step);
            let mut p2 = p1.add(step);
            let mut p3 = p2.add(step);
            let mut p4 = p3.add(step);
            let mut p5 = p4.add(step);
            let mut p6 = p5.add(step);
            let mut p7 = p6.add(step);
            let bptr = buf.as_mut_ptr().cast::<F128>();
            let mut r = eighth;
            while r != 0 {
                macro_rules! gather128 {
                    ($sp:ident, $off:expr) => {{
                        let (a0, a1) = load_pair_q_off::<0>($sp);
                        let (a2, a3) = load_pair_q_off::<32>($sp);
                        let (a4, a5) = load_pair_q_off::<64>($sp);
                        let (a6, a7) = load_pair_q_off::<96>($sp);
                        store_pair_q_off::<{ $off }>(bptr, a0, a1);
                        store_pair_q_off::<{ $off + 32 }>(bptr, a2, a3);
                        store_pair_q_off::<{ $off + 64 }>(bptr, a4, a5);
                        store_pair_q_off::<{ $off + 96 }>(bptr, a6, a7);
                    }};
                }
                gather128!(p0, 0);
                gather128!(p1, 128);
                gather128!(p2, 256);
                gather128!(p3, 384);
                gather128!(p4, 512);
                gather128!(p5, 640);
                gather128!(p6, 768);
                gather128!(p7, 896);

                let mut bp = bptr;
                let mut pair = 4usize;
                while pair != 0 {
                    if ZERO_ROOT {
                        let (a0, b0) = load_pair_q_off::<0>(bp);
                        let (a1, b1) = load_pair_q_off::<128>(bp);
                        let (a2, b2) = load_pair_q_off::<256>(bp);
                        let (a3, b3) = load_pair_q_off::<384>(bp);
                        let (a4, b4) = load_pair_q_off::<512>(bp);
                        let (a5, b5) = load_pair_q_off::<640>(bp);
                        let (a6, b6) = load_pair_q_off::<768>(bp);
                        let (a7, b7) = load_pair_q_off::<896>(bp);
                        let (t2, t4, t5, t6) = (p[2], p[4], p[5], p[6]);
                        store_pair_q_off::<128>(bp, veorq_u64(a0, a1), veorq_u64(b0, b1));
                        let (oa2, oa3) =
                            three_fold_zero(veorq_u64(a0, a2), veorq_u64(a1, a3), t4);
                        let (ob2, ob3) =
                            three_fold_zero(veorq_u64(b0, b2), veorq_u64(b1, b3), t4);
                        store_pair_q_off::<256>(bp, oa2, ob2);
                        store_pair_q_off::<384>(bp, oa3, ob3);
                        let v4a = veorq_u64(a0, a4);
                        let v4b = veorq_u64(b0, b4);
                        let v5a = veorq_u64(a1, a5);
                        let v5b = veorq_u64(b1, b5);
                        let v6a = veorq_u64(a2, a6);
                        let v6b = veorq_u64(b2, b6);
                        let v7a = veorq_u64(a3, a7);
                        let v7b = veorq_u64(b3, b7);
                        let u4a =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(v4a, v6a, t2.0), v6a, t2.0);
                        let u4b =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(v4b, v6b, t2.0), v6b, t2.0);
                        let p4a = cross_sum_q(v6a, t2.1);
                        let p4b = cross_sum_q(v6b, t2.1);
                        let r6a = veorq_u64(v6a, u4a);
                        let r6b = veorq_u64(v6b, u4b);
                        let (u5a, r7a) = three_fold_zero(v5a, v7a, t2);
                        let (u5b, r7b) = three_fold_zero(v5b, v7b, t2);
                        let (oa4, oa5) = three_fold(u4a, u5a, t5, p4a);
                        let (ob4, ob5) = three_fold(u4b, u5b, t5, p4b);
                        store_pair_q_off::<512>(bp, oa4, ob4);
                        store_pair_q_off::<640>(bp, oa5, ob5);
                        let (oa6, oa7) = three_fold(r6a, r7a, t6, p4a);
                        let (ob6, ob7) = three_fold(r6b, r7b, t6, p4b);
                        store_pair_q_off::<768>(bp, oa6, ob6);
                        store_pair_q_off::<896>(bp, oa7, ob7);
                    } else {
                        let t0 = p[0];
                        let (a0, b0) = load_pair_q_off::<0>(bp);
                        let (a4, b4) = load_pair_q_off::<512>(bp);
                        let ua0 = fused_pmull_hi_acc(fused_pmull_lo_acc(a0, a4, t0.0), a4, t0.0);
                        let ub0 = fused_pmull_hi_acc(fused_pmull_lo_acc(b0, b4, t0.0), b4, t0.0);
                        let pa0 = cross_sum_q(a4, t0.1);
                        let pb0 = cross_sum_q(b4, t0.1);
                        let (a1, b1) = load_pair_q_off::<128>(bp);
                        let (a5, b5) = load_pair_q_off::<640>(bp);
                        let ua1 = fused_pmull_hi_acc(fused_pmull_lo_acc(a1, a5, t0.0), a5, t0.0);
                        let ub1 = fused_pmull_hi_acc(fused_pmull_lo_acc(b1, b5, t0.0), b5, t0.0);
                        let pa1 = cross_sum_q(a5, t0.1);
                        let pb1 = cross_sum_q(b5, t0.1);
                        let (a2, b2) = load_pair_q_off::<256>(bp);
                        let (a6, b6) = load_pair_q_off::<768>(bp);
                        let (ua2, ra6) = three_fold_zero(a2, a6, t0);
                        let (ub2, rb6) = three_fold_zero(b2, b6, t0);
                        let (a3, b3) = load_pair_q_off::<384>(bp);
                        let (a7, b7) = load_pair_q_off::<896>(bp);
                        let (ua3, ra7) = three_fold_zero(a3, a7, t0);
                        let (ub3, rb7) = three_fold_zero(b3, b7, t0);

                        let t1 = p[1];
                        let u0ba =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(ua0, ua2, t1.0), ua2, t1.0);
                        let u0bb =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(ub0, ub2, t1.0), ub2, t1.0);
                        let q0a =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(pa0, ua2, t1.1), ua2, t1.1);
                        let q0b =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(pb0, ub2, t1.1), ub2, t1.1);
                        let (u1ba, ra3) = three_fold(ua1, ua3, t1, pa1);
                        let (u1bb, rb3) = three_fold(ub1, ub3, t1, pb1);
                        let t3 = p[3];
                        let (oa0, oa1) = three_fold(u0ba, u1ba, t3, q0a);
                        let (ob0, ob1) = three_fold(u0bb, u1bb, t3, q0b);
                        store_pair_q_off::<0>(bp, oa0, ob0);
                        store_pair_q_off::<128>(bp, oa1, ob1);
                        let t4 = p[4];
                        let l2a =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(u0ba, ra3, t4.0), ra3, t4.0);
                        let l2b =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(u0bb, rb3, t4.0), rb3, t4.0);
                        let m2a =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(q0a, ra3, t4.1), ra3, t4.1);
                        let m2b =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(q0b, rb3, t4.1), rb3, t4.1);
                        let oa2 = fold_x64_plus_into(l2a, m2a, ua2);
                        let ob2 = fold_x64_plus_into(l2b, m2b, ub2);
                        store_pair_q_off::<256>(bp, oa2, ob2);
                        store_pair_q_off::<384>(bp, veorq_u64(ra3, oa2), veorq_u64(rb3, ob2));

                        let t2 = p[2];
                        let u4pa =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(ua0, ra6, t2.0), ra6, t2.0);
                        let u4pb =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(ub0, rb6, t2.0), rb6, t2.0);
                        let q4a =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(pa0, ra6, t2.1), ra6, t2.1);
                        let q4b =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(pb0, rb6, t2.1), rb6, t2.1);
                        let (a4r, b4r) = load_pair_q_off::<512>(bp);
                        let r6ba = xor3(ra6, u4pa, a4r);
                        let r6bb = xor3(rb6, u4pb, b4r);
                        let l5a =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(ua1, ra7, t2.0), ra7, t2.0);
                        let l5b =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(ub1, rb7, t2.0), rb7, t2.0);
                        let m5a =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(pa1, ra7, t2.1), ra7, t2.1);
                        let m5b =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(pb1, rb7, t2.1), rb7, t2.1);
                        let (a5r, b5r) = load_pair_q_off::<640>(bp);
                        let u5ba = fold_x64_plus_into(l5a, m5a, a5r);
                        let u5bb = fold_x64_plus_into(l5b, m5b, b5r);
                        let r7ba = veorq_u64(ra7, u5ba);
                        let r7bb = veorq_u64(rb7, u5bb);
                        let t5 = p[5];
                        let l4a =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(u4pa, u5ba, t5.0), u5ba, t5.0);
                        let l4b =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(u4pb, u5bb, t5.0), u5bb, t5.0);
                        let m4a =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(q4a, u5ba, t5.1), u5ba, t5.1);
                        let m4b =
                            fused_pmull_hi_acc(fused_pmull_lo_acc(q4b, u5bb, t5.1), u5bb, t5.1);
                        let oa4 = fold_x64_plus_into(l4a, m4a, a4r);
                        let ob4 = fold_x64_plus_into(l4b, m4b, b4r);
                        store_pair_q_off::<512>(bp, oa4, ob4);
                        store_pair_q_off::<640>(bp, veorq_u64(u5ba, oa4), veorq_u64(u5bb, ob4));
                        let t6 = p[6];
                        let (oa6, oa7) = three_fold(r6ba, r7ba, t6, q4a);
                        let (ob6, ob7) = three_fold(r6bb, r7bb, t6, q4b);
                        store_pair_q_off::<768>(bp, oa6, ob6);
                        store_pair_q_off::<896>(bp, oa7, ob7);
                    }
                    bp = bp.add(2);
                    pair -= 1;
                }

                // Drain each 128 B cache line whole (4 consecutive `stp` per eighth) so 64 KiB
                // 4-way/8-way E-core/P-core L1Ds never suffer set thrashing across 128 KiB strides.
                macro_rules! scatter128 {
                    ($dp:ident, $off:expr) => {{
                        let (a0, a1) = load_pair_q_off::<{ $off }>(bptr);
                        let (a2, a3) = load_pair_q_off::<{ $off + 32 }>(bptr);
                        let (a4, a5) = load_pair_q_off::<{ $off + 64 }>(bptr);
                        let (a6, a7) = load_pair_q_off::<{ $off + 96 }>(bptr);
                        store_pair_q_off::<0>($dp, a0, a1);
                        store_pair_q_off::<32>($dp, a2, a3);
                        store_pair_q_off::<64>($dp, a4, a5);
                        store_pair_q_off::<96>($dp, a6, a7);
                        $dp = $dp.add(8);
                    }};
                }
                if ZERO_ROOT {
                    p0 = p0.add(8);
                } else {
                    scatter128!(p0, 0);
                }
                scatter128!(p1, 128);
                scatter128!(p2, 256);
                scatter128!(p3, 384);
                scatter128!(p4, 512);
                scatter128!(p5, 640);
                scatter128!(p6, 768);
                scatter128!(p7, 896);
                r -= 1;
            }
        }
    }

    /// Alias-free 1 KiB stack-staged radix-8 for the 1 MiB L1 lead sweep (`eighth = 1024`,
    /// stride = 128 KiB): reads each 128 B cache line completely before touching the next
    /// eighth, eliminating 8-way L1D set thrashing and 16 KiB false store-to-load aliasing.
    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn radix8_staged_zero_root(ptr: *mut F128, eighth: usize, tw: &[F128; 7]) {
        unsafe {
            let t2 = three_coeffs(transmute(tw[2]));
            let t4 = three_coeffs(transmute(tw[4]));
            let t5 = three_coeffs(transmute(tw[5]));
            let t6 = three_coeffs(transmute(tw[6]));
            let mut buf = [core::mem::MaybeUninit::<F128>::uninit(); 64];
            let step = eighth * 8;
            for r in 0..eighth {
                let base = ptr.add(r * 8);
                for i in 0..8usize {
                    let s = base.add(i * step);
                    let d = buf.as_mut_ptr().add(i * 8);
                    for l in 0..8usize {
                        vst1q_u64(d.add(l).cast(), vld1q_u64(s.add(l).cast()));
                    }
                }
                let bp = buf.as_mut_ptr();
                for lane in 0..8usize {
                    let lp = bp.add(lane);
                    let mut v = [
                        vld1q_u64(lp.cast()),
                        vld1q_u64(lp.add(8).cast()),
                        vld1q_u64(lp.add(16).cast()),
                        vld1q_u64(lp.add(24).cast()),
                        vld1q_u64(lp.add(32).cast()),
                        vld1q_u64(lp.add(40).cast()),
                        vld1q_u64(lp.add(48).cast()),
                        vld1q_u64(lp.add(56).cast()),
                    ];
                    fused3_zero_root_prepared_q(&mut v, t2, t4, t5, t6);
                    vst1q_u64(lp.add(8).cast(), v[1]);
                    vst1q_u64(lp.add(16).cast(), v[2]);
                    vst1q_u64(lp.add(24).cast(), v[3]);
                    vst1q_u64(lp.add(32).cast(), v[4]);
                    vst1q_u64(lp.add(40).cast(), v[5]);
                    vst1q_u64(lp.add(48).cast(), v[6]);
                    vst1q_u64(lp.add(56).cast(), v[7]);
                }
                for i in 1..8usize {
                    let s = buf.as_ptr().add(i * 8);
                    let d = base.add(i * step);
                    for l in 0..8usize {
                        vst1q_u64(d.add(l).cast(), vld1q_u64(s.add(l).cast()));
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn radix8_staged_gen(ptr: *mut F128, eighth: usize, tw: &[F128; 7]) {
        unsafe {
            let p: [Prep; 7] = core::array::from_fn(|i| three_coeffs(transmute(tw[i])));
            let mut buf = [core::mem::MaybeUninit::<F128>::uninit(); 64];
            let step = eighth * 8;
            for r in 0..eighth {
                let base = ptr.add(r * 8);
                for i in 0..8usize {
                    let s = base.add(i * step);
                    let d = buf.as_mut_ptr().add(i * 8);
                    for l in 0..8usize {
                        vst1q_u64(d.add(l).cast(), vld1q_u64(s.add(l).cast()));
                    }
                }
                let bp = buf.as_mut_ptr();
                for lane in 0..8usize {
                    let lp = bp.add(lane);
                    let mut v = [
                        vld1q_u64(lp.cast()),
                        vld1q_u64(lp.add(8).cast()),
                        vld1q_u64(lp.add(16).cast()),
                        vld1q_u64(lp.add(24).cast()),
                        vld1q_u64(lp.add(32).cast()),
                        vld1q_u64(lp.add(40).cast()),
                        vld1q_u64(lp.add(48).cast()),
                        vld1q_u64(lp.add(56).cast()),
                    ];
                    fused3_prepared_absorb_q(&mut v, &p);
                    vst1q_u64(lp.cast(), v[0]);
                    vst1q_u64(lp.add(8).cast(), v[1]);
                    vst1q_u64(lp.add(16).cast(), v[2]);
                    vst1q_u64(lp.add(24).cast(), v[3]);
                    vst1q_u64(lp.add(32).cast(), v[4]);
                    vst1q_u64(lp.add(40).cast(), v[5]);
                    vst1q_u64(lp.add(48).cast(), v[6]);
                    vst1q_u64(lp.add(56).cast(), v[7]);
                }
                for i in 0..8usize {
                    let s = buf.as_ptr().add(i * 8);
                    let d = base.add(i * step);
                    for l in 0..8usize {
                        vst1q_u64(d.add(l).cast(), vld1q_u64(s.add(l).cast()));
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn radix2_general_2lane(ptr: *mut F128, half_rows: usize, tw: F128) {
        unsafe {
            let to = three_coeffs(transmute(tw));
            let mut pa = ptr;
            let mut pb = ptr.add(half_rows * 8);
            let mut pairs = half_rows * 4;
            while pairs != 0 {
                let (a0, a1) = load_pair_q(pa);
                let (b0, b1) = load_pair_q(pb);
                let (na0, nb0) = three_fold_zero(a0, b0, to);
                let (na1, nb1) = three_fold_zero(a1, b1, to);
                store_pair_q_adv(&mut pa, na0, na1);
                store_pair_q_adv(&mut pb, nb0, nb1);
                pairs -= 1;
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn rad4_gen_2lane(ptr: *mut F128, quarter: usize, t0: F128, ta: F128, tb: F128) {
        unsafe {
            let to = three_coeffs(transmute(t0));
            let pa_t = three_coeffs(transmute(ta));
            let pb_t = three_coeffs(transmute(tb));
            let step = quarter * 8;
            let mut pa = ptr;
            let mut pb = pa.add(step);
            let mut pc = pb.add(step);
            let mut pd = pc.add(step);
            let mut pairs = quarter * 4;
            while pairs != 0 {
                let (xa0, xa1) = load_pair_q(pa);
                let (xc0, xc1) = load_pair_q(pc);
                let na0 = fused_pmull_hi_acc(fused_pmull_lo_acc(xa0, xc0, to.0), xc0, to.0);
                let p0 = cross_sum_q(xc0, to.1);
                let na1 = fused_pmull_hi_acc(fused_pmull_lo_acc(xa1, xc1, to.0), xc1, to.0);
                let p1 = cross_sum_q(xc1, to.1);
                let (xb0, xb1) = load_pair_q(pb);
                let (xd0, xd1) = load_pair_q(pd);
                let (nb0, nd0) = three_fold_zero(xb0, xd0, to);
                let (nb1, nd1) = three_fold_zero(xb1, xd1, to);
                let (fa0, fb0) = three_fold(na0, nb0, pa_t, p0);
                let (fa1, fb1) = three_fold(na1, nb1, pa_t, p1);
                store_pair_q_adv(&mut pa, fa0, fa1);
                store_pair_q_adv(&mut pb, fb0, fb1);
                let lc0 = fused_pmull_hi_acc(fused_pmull_lo_acc(na0, nd0, pb_t.0), nd0, pb_t.0);
                let mc0 = fused_pmull_hi_acc(fused_pmull_lo_acc(p0, nd0, pb_t.1), nd0, pb_t.1);
                let fc0 = fold_x64_plus_into(lc0, mc0, xc0);
                let lc1 = fused_pmull_hi_acc(fused_pmull_lo_acc(na1, nd1, pb_t.0), nd1, pb_t.0);
                let mc1 = fused_pmull_hi_acc(fused_pmull_lo_acc(p1, nd1, pb_t.1), nd1, pb_t.1);
                let fc1 = fold_x64_plus_into(lc1, mc1, xc1);
                store_pair_q_adv(&mut pc, fc0, fc1);
                store_pair_q_adv(&mut pd, veorq_u64(nd0, fc0), veorq_u64(nd1, fc1));
                pairs -= 1;
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn rad4_low_inner_2lane(ptr: *mut F128, quarter: usize, t0: F128, ta: F128, tb: F128) {
        unsafe {
            debug_assert!(ta.hi == 0 && tb.hi == 0);
            let to = three_coeffs(transmute(t0));
            let ta_v = vdupq_n_u64(ta.lo);
            let tb_v = vdupq_n_u64(tb.lo);
            let step = quarter * 8;
            let mut pa = ptr;
            let mut pb = pa.add(step);
            let mut pc = pb.add(step);
            let mut pd = pc.add(step);
            let mut pairs = quarter * 4;
            while pairs != 0 {
                let (xa0, xa1) = load_pair_q(pa);
                let (xc0, xc1) = load_pair_q(pc);
                let na0 = fused_pmull_hi_acc(fused_pmull_lo_acc(xa0, xc0, to.0), xc0, to.0);
                let p0 = cross_sum_q(xc0, to.1);
                let na1 = fused_pmull_hi_acc(fused_pmull_lo_acc(xa1, xc1, to.0), xc1, to.0);
                let p1 = cross_sum_q(xc1, to.1);
                let (xb0, xb1) = load_pair_q(pb);
                let (xd0, xd1) = load_pair_q(pd);
                let (nb0, nd0) = three_fold_zero(xb0, xd0, to);
                let (nb1, nd1) = three_fold_zero(xb1, xd1, to);
                let (fa0, fb0) = low_fold(na0, nb0, ta_v, p0);
                let (fa1, fb1) = low_fold(na1, nb1, ta_v, p1);
                store_pair_q_adv(&mut pa, fa0, fa1);
                store_pair_q_adv(&mut pb, fb0, fb1);
                let fc0 = fold_x64_plus_into(
                    fused_pmull_lo_acc(na0, nd0, tb_v),
                    fused_pmull_hi_acc(p0, nd0, tb_v),
                    xc0,
                );
                let fc1 = fold_x64_plus_into(
                    fused_pmull_lo_acc(na1, nd1, tb_v),
                    fused_pmull_hi_acc(p1, nd1, tb_v),
                    xc1,
                );
                store_pair_q_adv(&mut pc, fc0, fc1);
                store_pair_q_adv(&mut pd, veorq_u64(nd0, fc0), veorq_u64(nd1, fc1));
                pairs -= 1;
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn rad4_low_all_q1_batch(ptr: *mut F128, n_blocks: usize, tw0: &[F128], tw1: &[F128]) {
        unsafe {
            for b in 0..n_blocks {
                let t0 = *tw0.get_unchecked(b);
                let ta_f = *tw1.get_unchecked(2 * b);
                let tb_f = *tw1.get_unchecked(2 * b + 1);
                debug_assert!(t0.hi == 0 && ta_f.hi == 0 && tb_f.hi == 0);
                let to = vdupq_n_u64(t0.lo);
                let ta = vdupq_n_u64(ta_f.lo);
                let tb = vdupq_n_u64(tb_f.lo);
                let mut pa = ptr.add(b * 32);
                let mut pb = pa.add(8);
                let mut pc = pa.add(16);
                let mut pd = pa.add(24);
                for _ in 0..4usize {
                    let (xa0, xa1) = load_pair_q(pa);
                    let (xc0, xc1) = load_pair_q(pc);
                    let na0 = fused_pmull_lo_acc(xa0, xc0, to);
                    let p0 = transmute::<u128, uint64x2_t>(vmull_high_p64(
                        vreinterpretq_p64_u64(xc0),
                        vreinterpretq_p64_u64(to),
                    ));
                    let na1 = fused_pmull_lo_acc(xa1, xc1, to);
                    let p1 = transmute::<u128, uint64x2_t>(vmull_high_p64(
                        vreinterpretq_p64_u64(xc1),
                        vreinterpretq_p64_u64(to),
                    ));
                    let (xb0, xb1) = load_pair_q(pb);
                    let (xd0, xd1) = load_pair_q(pd);
                    let (nb0, nd0) = low_fold_zero(xb0, xd0, to);
                    let (nb1, nd1) = low_fold_zero(xb1, xd1, to);
                    let (fa0, fb0) = low_fold(na0, nb0, ta, p0);
                    let (fa1, fb1) = low_fold(na1, nb1, ta, p1);
                    store_pair_q_adv(&mut pa, fa0, fa1);
                    store_pair_q_adv(&mut pb, fb0, fb1);
                    let fc0 = fold_x64_plus_into(
                        fused_pmull_lo_acc(na0, nd0, tb),
                        fused_pmull_hi_acc(p0, nd0, tb),
                        xc0,
                    );
                    let fc1 = fold_x64_plus_into(
                        fused_pmull_lo_acc(na1, nd1, tb),
                        fused_pmull_hi_acc(p1, nd1, tb),
                        xc1,
                    );
                    store_pair_q_adv(&mut pc, fc0, fc1);
                    store_pair_q_adv(&mut pd, veorq_u64(nd0, fc0), veorq_u64(nd1, fc1));
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn tw_at(tw_table: &[F128], layer: usize, gb: usize) -> F128 {
        unsafe { *tw_table.get_unchecked((1usize << layer) - 1 + gb) }
    }

    #[inline(always)]
    unsafe fn tw7(tw_table: &[F128], layer: usize, gb: usize) -> [F128; 7] {
        unsafe {
            [
                tw_at(tw_table, layer, gb),
                tw_at(tw_table, layer + 1, 2 * gb),
                tw_at(tw_table, layer + 1, 2 * gb + 1),
                tw_at(tw_table, layer + 2, 4 * gb),
                tw_at(tw_table, layer + 2, 4 * gb + 1),
                tw_at(tw_table, layer + 2, 4 * gb + 2),
                tw_at(tw_table, layer + 2, 4 * gb + 3),
            ]
        }
    }

    #[inline(always)]
    unsafe fn load_pair_q_adv(ptr: &mut *const F128) -> (uint64x2_t, uint64x2_t) {
        let (a, b);
        unsafe {
            core::arch::asm!(
                "ldp {a:q}, {b:q}, [{ptr}], #32",
                ptr = inout(reg) *ptr,
                a = out(vreg) a,
                b = out(vreg) b,
                options(readonly, nostack, preserves_flags),
            );
        }
        (a, b)
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn rad2_gen_2lane_from_src(
        src: *const F128,
        dst: *mut F128,
        half_rows: usize,
        tw: F128,
    ) {
        unsafe {
            let to = three_coeffs(transmute(tw));
            let step = half_rows * 8;
            let mut sa = src;
            let mut sb = src.add(step);
            let mut da = dst;
            let mut db = dst.add(step);
            let mut pairs = half_rows * 4;
            while pairs != 0 {
                let (a0, a1) = load_pair_q_adv(&mut sa);
                let (b0, b1) = load_pair_q_adv(&mut sb);
                let (na0, nb0) = three_fold_zero(a0, b0, to);
                let (na1, nb1) = three_fold_zero(a1, b1, to);
                store_pair_q_adv(&mut da, na0, na1);
                store_pair_q_adv(&mut db, nb0, nb1);
                pairs -= 1;
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn rad4_gen_2lane_from_src(
        src: *const F128,
        dst: *mut F128,
        quarter: usize,
        t0: F128,
        ta: F128,
        tb: F128,
    ) {
        unsafe {
            let to = three_coeffs(transmute(t0));
            let pa_t = three_coeffs(transmute(ta));
            let pb_t = three_coeffs(transmute(tb));
            let step = quarter * 8;
            let mut sa = src;
            let mut sb = sa.add(step);
            let mut sc = sb.add(step);
            let mut sd = sc.add(step);
            let mut da = dst;
            let mut db = da.add(step);
            let mut dc = db.add(step);
            let mut dd = dc.add(step);
            let mut pairs = quarter * 4;
            while pairs != 0 {
                let (xa0, xa1) = load_pair_q_adv(&mut sa);
                let (xc0, xc1) = load_pair_q_adv(&mut sc);
                let na0 = fused_pmull_hi_acc(fused_pmull_lo_acc(xa0, xc0, to.0), xc0, to.0);
                let p0 = cross_sum_q(xc0, to.1);
                let na1 = fused_pmull_hi_acc(fused_pmull_lo_acc(xa1, xc1, to.0), xc1, to.0);
                let p1 = cross_sum_q(xc1, to.1);
                let (xb0, xb1) = load_pair_q_adv(&mut sb);
                let (xd0, xd1) = load_pair_q_adv(&mut sd);
                let (nb0, nd0) = three_fold_zero(xb0, xd0, to);
                let (nb1, nd1) = three_fold_zero(xb1, xd1, to);
                let (fa0, fb0) = three_fold(na0, nb0, pa_t, p0);
                let (fa1, fb1) = three_fold(na1, nb1, pa_t, p1);
                store_pair_q_adv(&mut da, fa0, fa1);
                store_pair_q_adv(&mut db, fb0, fb1);
                let lc0 = fused_pmull_hi_acc(fused_pmull_lo_acc(na0, nd0, pb_t.0), nd0, pb_t.0);
                let mc0 = fused_pmull_hi_acc(fused_pmull_lo_acc(p0, nd0, pb_t.1), nd0, pb_t.1);
                let fc0 = fold_x64_plus_into(lc0, mc0, xc0);
                let lc1 = fused_pmull_hi_acc(fused_pmull_lo_acc(na1, nd1, pb_t.0), nd1, pb_t.0);
                let mc1 = fused_pmull_hi_acc(fused_pmull_lo_acc(p1, nd1, pb_t.1), nd1, pb_t.1);
                let fc1 = fold_x64_plus_into(lc1, mc1, xc1);
                store_pair_q_adv(&mut dc, fc0, fc1);
                store_pair_q_adv(&mut dd, veorq_u64(nd0, fc0), veorq_u64(nd1, fc1));
                pairs -= 1;
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "aes")]
    unsafe fn rad4_low_all_2lane_from_src(
        src: *const F128,
        dst: *mut F128,
        quarter: usize,
        t0: F128,
        ta: F128,
        tb: F128,
    ) {
        unsafe {
            debug_assert!(t0.hi == 0 && ta.hi == 0 && tb.hi == 0);
            let to = vdupq_n_u64(t0.lo);
            let ta_v = vdupq_n_u64(ta.lo);
            let tb_v = vdupq_n_u64(tb.lo);
            let step = quarter * 8;
            let mut sa = src;
            let mut sb = sa.add(step);
            let mut sc = sb.add(step);
            let mut sd = sc.add(step);
            let mut da = dst;
            let mut db = da.add(step);
            let mut dc = db.add(step);
            let mut dd = dc.add(step);
            let mut pairs = quarter * 4;
            while pairs != 0 {
                let (xa0, xa1) = load_pair_q_adv(&mut sa);
                let (xc0, xc1) = load_pair_q_adv(&mut sc);
                let na0 = fused_pmull_lo_acc(xa0, xc0, to);
                let p0 = transmute::<u128, uint64x2_t>(vmull_high_p64(
                    vreinterpretq_p64_u64(xc0),
                    vreinterpretq_p64_u64(to),
                ));
                let na1 = fused_pmull_lo_acc(xa1, xc1, to);
                let p1 = transmute::<u128, uint64x2_t>(vmull_high_p64(
                    vreinterpretq_p64_u64(xc1),
                    vreinterpretq_p64_u64(to),
                ));
                let (xb0, xb1) = load_pair_q_adv(&mut sb);
                let (xd0, xd1) = load_pair_q_adv(&mut sd);
                let (nb0, nd0) = low_fold_zero(xb0, xd0, to);
                let (nb1, nd1) = low_fold_zero(xb1, xd1, to);
                let (fa0, fb0) = low_fold(na0, nb0, ta_v, p0);
                let (fa1, fb1) = low_fold(na1, nb1, ta_v, p1);
                store_pair_q_adv(&mut da, fa0, fa1);
                store_pair_q_adv(&mut db, fb0, fb1);
                let fc0 = fold_x64_plus_into(
                    fused_pmull_lo_acc(na0, nd0, tb_v),
                    fused_pmull_hi_acc(p0, nd0, tb_v),
                    xc0,
                );
                let fc1 = fold_x64_plus_into(
                    fused_pmull_lo_acc(na1, nd1, tb_v),
                    fused_pmull_hi_acc(p1, nd1, tb_v),
                    xc1,
                );
                store_pair_q_adv(&mut dc, fc0, fc1);
                store_pair_q_adv(&mut dd, veorq_u64(nd0, fc0), veorq_u64(nd1, fc1));
                pairs -= 1;
            }
        }
    }

    #[inline(always)]
    unsafe fn run_6layer_8kib(pb: *mut F128, tw_table: &[F128], base_layer: usize, gb_b: usize) {
        unsafe {
            let l4_base = (1usize << (base_layer + 4)) - 1;
            let l5_base = (1usize << (base_layer + 5)) - 1;
            rad4_gen_2lane(
                pb,
                16,
                tw_at(tw_table, base_layer, gb_b),
                tw_at(tw_table, base_layer + 1, 2 * gb_b),
                tw_at(tw_table, base_layer + 1, 2 * gb_b + 1),
            );
            for g in 0..4usize {
                let gb_g = 4 * gb_b + g;
                rad4_low_inner_2lane(
                    pb.add(g * 16 * 8),
                    4,
                    tw_at(tw_table, base_layer + 2, gb_g),
                    tw_at(tw_table, base_layer + 3, 2 * gb_g),
                    tw_at(tw_table, base_layer + 3, 2 * gb_g + 1),
                );
            }
            let gb_q1 = 16 * gb_b;
            rad4_low_all_q1_batch(
                pb,
                16,
                tw_table.get_unchecked(l4_base + gb_q1..l4_base + gb_q1 + 16),
                tw_table.get_unchecked(l5_base + 2 * gb_q1..l5_base + 2 * gb_q1 + 32),
            );
        }
    }

    #[inline(always)]
    unsafe fn run_8layer_inner_128kib(
        ptr: *mut F128,
        tw_table: &[F128],
        base_layer: usize,
        gb0: usize,
    ) {
        unsafe {
            for c in 0..4usize {
                let gb_c = 4 * gb0 + c;
                let pc = ptr.add(c * 256 * 8);
                rad4_gen_2lane(
                    pc,
                    64,
                    tw_at(tw_table, base_layer + 2, gb_c),
                    tw_at(tw_table, base_layer + 3, 2 * gb_c),
                    tw_at(tw_table, base_layer + 3, 2 * gb_c + 1),
                );
                for b in 0..4usize {
                    let gb_b = 4 * gb_c + b;
                    run_6layer_8kib(pc.add(b * 64 * 8), tw_table, base_layer + 4, gb_b);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn run_10layer_128kib(ptr: *mut F128, tw_table: &[F128], base_layer: usize, gb0: usize) {
        unsafe {
            rad4_gen_2lane(
                ptr,
                256,
                tw_at(tw_table, base_layer, gb0),
                tw_at(tw_table, base_layer + 1, 2 * gb0),
                tw_at(tw_table, base_layer + 1, 2 * gb0 + 1),
            );
            run_8layer_inner_128kib(ptr, tw_table, base_layer, gb0);
        }
    }

    #[inline(always)]
    unsafe fn load_pair_q_off<const OFF: usize>(ptr: *const F128) -> (uint64x2_t, uint64x2_t) {
        unsafe {
            let a: uint64x2_t;
            let b: uint64x2_t;
            core::arch::asm!(
                "ldp {a:q}, {b:q}, [{p}, #{off}]",
                p = in(reg) ptr,
                a = lateout(vreg) a,
                b = lateout(vreg) b,
                off = const OFF,
                options(nostack, readonly, preserves_flags),
            );
            (a, b)
        }
    }

    #[inline(always)]
    unsafe fn store_pair_q_off<const OFF: usize>(ptr: *mut F128, a: uint64x2_t, b: uint64x2_t) {
        unsafe {
            core::arch::asm!(
                "stp {a:q}, {b:q}, [{p}, #{off}]",
                p = in(reg) ptr,
                a = in(vreg) a,
                b = in(vreg) b,
                off = const OFF,
                options(nostack, preserves_flags),
            );
        }
    }

    /// 13-layer 1 MiB L1 subtree (`8192` rows x 8 lanes, layers `5..18`):
    /// alias-free staged radix-8 (`5,6,7`) + 8 x 128 KiB 2-lane `ldp`/`stp` radix-4 (`8..18`).
    unsafe fn run_l1_subtree_13layers(ptr: *mut F128, tw_table: &[F128], sub_idx: usize) {
        unsafe {
            let t567 = tw7(tw_table, 5, sub_idx);
            if w8_rad8_direct_enabled() {
                if sub_idx == 0 {
                    radix8_staged_2lane_direct::<true>(ptr, 1024, &t567);
                } else {
                    radix8_staged_2lane_direct::<false>(ptr, 1024, &t567);
                }
            } else if sub_idx == 0 {
                radix8_staged_zero_root(ptr, 1024, &t567);
            } else {
                radix8_staged_gen(ptr, 1024, &t567);
            }
            for g8 in 0..8usize {
                let gb8 = sub_idx * 8 + g8;
                run_10layer_128kib(ptr.add(g8 * 1024 * 8), tw_table, 8, gb8);
            }
        }
    }

    /// 12-layer 512 KiB L1 split half-subtree (`4096` rows x 8 lanes, layers `6..18`):
    /// 2-lane `ldp`/`stp` radix-4 (`6,7`) + 4 x 128 KiB 2-lane `ldp`/`stp` radix-4 (`8..18`).
    unsafe fn run_l1_half_12layers(ptr: *mut F128, tw_table: &[F128], gb6: usize) {
        unsafe {
            rad4_gen_2lane(
                ptr,
                1024,
                tw_at(tw_table, 6, gb6),
                tw_at(tw_table, 7, 2 * gb6),
                tw_at(tw_table, 7, 2 * gb6 + 1),
            );
            for q in 0..4usize {
                run_10layer_128kib(ptr.add(q * 1024 * 8), tw_table, 8, 4 * gb6 + q);
            }
        }
    }

    pub(super) fn try_run<F>(
        ntt: &AdditiveNttF128,
        msg: &[F128],
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
        finish_chunk: F,
    ) -> bool
    where
        F: Fn(usize, &[F128]) + Sync + Send,
    {
        use rayon::prelude::*;

        if !pcs_l1l2_ntt_enabled() || num_ntts != 8 {
            return false;
        }
        let positions = data.len() / 8;
        if !positions.is_power_of_two() || positions * 8 != data.len() {
            return false;
        }
        let log_d = positions.trailing_zeros() as usize;
        if !matches!((log_d, start_layer), (18, 2) | (16, 3)) {
            return false;
        }
        if ntt.shared_standard_dim() != Some(log_d) {
            return false;
        }
        let Some(tw_table) = ntt.precomputed_twiddle_table() else {
            return false;
        };
        if tw_table.len() < (1usize << log_d) - 1 {
            return false;
        }
        let num_blocks = 1usize << start_layer;
        let block_positions = 1usize << (log_d - start_layer);
        let block_elems = block_positions * 8;
        if msg.len() != block_elems || data.len() != num_blocks * block_elems {
            return false;
        }

        // 1. Top pass (start_layer..start_layer+3): read each 32-row msg tile ONCE across all blocks.
        static TRACE_EPOOL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace = *TRACE_EPOOL.get_or_init(|| {
            std::env::var_os("FLOCK_TRACE_RECURSIVE_NTT_EPOOL").is_some()
        });
        let t_top = trace.then(std::time::Instant::now);
        let eighth = block_positions >> 3;
        let preps: Vec<[Prep; 7]> = (0..num_blocks)
            .map(|b| unsafe {
                let tw = tw7(tw_table, start_layer, b);
                core::array::from_fn(|i| three_coeffs(transmute(tw[i])))
            })
            .collect();
        // 128 rows x 128 B = 16 KiB (exact Apple Silicon VM page!) on L1 (`64` tiles);
        // 32 rows on L2 (`32` tiles) to keep P+E load balance fine-grained.
        let rows_per_tile: usize = if num_blocks == 4 { 128 } else { 32 };
        let n_tiles = eighth / rows_per_tile;
        debug_assert_eq!(n_tiles * rows_per_tile, eighth);
        let src_addr = msg.as_ptr() as usize;
        let dst_addr = data.as_mut_ptr() as usize;
        let top_tile = |tile: usize| {
            let row_start = tile * rows_per_tile;
            let row_end = row_start + rows_per_tile;
            let src = src_addr as *const F128;
            let dst_base = dst_addr as *mut F128;
            // SAFETY: each tile owns disjoint rows `row_start..row_end` across all blocks.
            unsafe {
                from_src_staged_8rows_8lanes(
                    src,
                    dst_base,
                    eighth,
                    block_elems,
                    num_blocks,
                    row_start,
                    row_end,
                    &preps,
                );
            }
        };
        let helper = crate::epool::epool();
        if helper.is_some() {
            crate::epool::run_hetero_chunks(n_tiles, top_tile);
        } else {
            (0..n_tiles).into_par_iter().for_each(top_tile);
        }

        // 2. Deep pass (`start_layer + 3 .. log_d`).
        let top_ms = t_top.map(|t| t.elapsed().as_secs_f64() * 1e3);
        let t_deep = trace.then(std::time::Instant::now);
        let base = crate::epool::SyncPtr(data.as_mut_ptr());
        if log_d == 18 {
            // L1: 32 subtrees of 1 MiB (8192 rows x 8 lanes). Mirror tail split when epool active.
            const NUM_SUBS: usize = 32;
            const SUB_ELEMS: usize = 8192 * 8;
            const HALF_ELEMS: usize = SUB_ELEMS / 2;
            let n_split = if helper.is_some() {
                if pcs_slice8_enabled() && rayon::current_num_threads() > 1 {
                    8usize
                } else {
                    4usize
                }
            } else {
                0usize
            };
            if n_split > 0 {
                let n_whole = NUM_SUBS - n_split;
                let first_done: Vec<std::sync::atomic::AtomicBool> = (0..n_split)
                    .map(|_| std::sync::atomic::AtomicBool::new(false))
                    .collect();
                let run_job = |job: usize| {
                    if job < n_whole {
                        unsafe {
                            let p = base.ptr().add(job * SUB_ELEMS);
                            run_l1_subtree_13layers(p, tw_table, job);
                            finish_chunk(
                                job * SUB_ELEMS,
                                core::slice::from_raw_parts(p, SUB_ELEMS),
                            );
                        }
                        return;
                    }
                    let k = (job - n_whole) / 2;
                    let sub_idx = n_whole + k;
                    let half = (job - n_whole) % 2;
                    if half == 0 {
                        unsafe {
                            let p = base.ptr().add(sub_idx * SUB_ELEMS);
                            radix2_general_2lane(p, 4096, tw_at(tw_table, 5, sub_idx));
                            first_done[k].store(true, std::sync::atomic::Ordering::Release);
                            run_l1_half_12layers(p, tw_table, 2 * sub_idx);
                            finish_chunk(
                                sub_idx * SUB_ELEMS,
                                core::slice::from_raw_parts(p, HALF_ELEMS),
                            );
                        }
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
                        unsafe {
                            let p = base.ptr().add(sub_idx * SUB_ELEMS + HALF_ELEMS);
                            run_l1_half_12layers(p, tw_table, 2 * sub_idx + 1);
                            finish_chunk(
                                sub_idx * SUB_ELEMS + HALF_ELEMS,
                                core::slice::from_raw_parts(p, HALF_ELEMS),
                            );
                        }
                    }
                };
                crate::epool::run_chunks_with_helper(n_whole + 2 * n_split, &run_job, helper);
            } else {
                let run_sub = |sub_idx: usize| unsafe {
                    let p = base.ptr().add(sub_idx * SUB_ELEMS);
                    run_l1_subtree_13layers(p, tw_table, sub_idx);
                    finish_chunk(
                        sub_idx * SUB_ELEMS,
                        core::slice::from_raw_parts(p, SUB_ELEMS),
                    );
                };
                (0..NUM_SUBS).into_par_iter().for_each(run_sub);
            }
        } else {
            // L2 (`log_d == 16, start_layer == 3`): 64 independent 128 KiB blocks (`1024` rows x 8 lanes).
            const NUM_BLOCKS_6: usize = 64;
            const BLOCK_ELEMS_6: usize = 1024 * 8;
            let run_b6 = |gb6: usize| unsafe {
                let p = base.ptr().add(gb6 * BLOCK_ELEMS_6);
                run_10layer_128kib(p, tw_table, 6, gb6);
                finish_chunk(
                    gb6 * BLOCK_ELEMS_6,
                    core::slice::from_raw_parts(p, BLOCK_ELEMS_6),
                );
            };
            if helper.is_some() {
                crate::epool::run_chunks_with_helper(NUM_BLOCKS_6, &run_b6, helper);
            } else {
                (0..NUM_BLOCKS_6).into_par_iter().for_each(run_b6);
            }
        }
        if let (Some(top_ms), Some(t_deep)) = (top_ms, t_deep) {
            eprintln!(
                "[pcs-l1l2-ntt] log_d={log_d} start_layer={start_layer} helper={} top_ms={top_ms:.3} deep_ms={:.3}",
                helper.is_some(),
                t_deep.elapsed().as_secs_f64() * 1e3,
            );
        }
        true
    }

    /// Fused-from-message specialized NTT for ranked L3 (`log_d=14, start=4`, 2 MiB),
    /// L4 (`log_d=12, start=5`, 512 KiB), and L5 (`log_d=10, start=6`, 128 KiB, serial).
    /// Eliminates `replicate_message_fill`, multi-barrier Rayon passes, and generic `LazyLock` kernels.
    pub(super) fn try_run_small(
        ntt: &AdditiveNttF128,
        msg: &[F128],
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
    ) -> bool {
        use rayon::prelude::*;

        if !pcs_l345_ntt_enabled() || num_ntts != 8 {
            return false;
        }
        let positions = data.len() / 8;
        if !positions.is_power_of_two() || positions * 8 != data.len() {
            return false;
        }
        let log_d = positions.trailing_zeros() as usize;
        if !matches!((log_d, start_layer), (14, 4) | (12, 5) | (10, 6)) {
            return false;
        }
        if ntt.shared_standard_dim() != Some(log_d) {
            return false;
        }
        let Some(tw_table) = ntt.precomputed_twiddle_table() else {
            return false;
        };
        if tw_table.len() < (1usize << log_d) - 1 {
            return false;
        }
        let num_blocks = 1usize << start_layer;
        let block_positions = 1usize << (log_d - start_layer);
        let block_elems = block_positions * 8;
        if msg.len() != block_elems || data.len() != num_blocks * block_elems {
            return false;
        }

        let src_addr = msg.as_ptr() as usize;
        let dst_addr = data.as_mut_ptr() as usize;
        match log_d {
            14 => {
                // L3: 16 independent 128 KiB blocks (1024 rows x 8 lanes, layers 4..14).
                // Each task reads the 128 KiB msg ONCE and completes all 10 layers L1D-hot.
                let run_b = |b: usize| unsafe {
                    let src = src_addr as *const F128;
                    let dst = (dst_addr as *mut F128).add(b * block_elems);
                    rad4_gen_2lane_from_src(
                        src,
                        dst,
                        256,
                        tw_at(tw_table, 4, b),
                        tw_at(tw_table, 5, 2 * b),
                        tw_at(tw_table, 5, 2 * b + 1),
                    );
                    run_8layer_inner_128kib(dst, tw_table, 4, b);
                };
                if pcs_slice8_enabled() {
                    if rayon::current_num_threads() <= 1 {
                        for b in 0..16usize {
                            run_b(b);
                        }
                    } else if crate::epool::epool().is_some() {
                        crate::epool::run_hetero_chunks(16, run_b);
                    } else {
                        (0..16usize).into_par_iter().for_each(run_b);
                    }
                } else {
                    (0..16usize).into_par_iter().for_each(run_b);
                }
            }
            12 => {
                // L4: 32 independent 16 KiB blocks (128 rows x 8 lanes, layers 5..12, 512 KiB).
                // Two-way join (2 x 16 blocks = 256 KiB, ~27 us each): avoids 10-thread Rayon
                // barrier overhead on a 55 us single-thread workload while staying L2-hot.
                let run_half = |start_b: usize| unsafe {
                    let src = src_addr as *const F128;
                    for b in start_b..start_b + 16 {
                        let dst = (dst_addr as *mut F128).add(b * block_elems);
                        rad2_gen_2lane_from_src(src, dst, 64, tw_at(tw_table, 5, b));
                        run_6layer_8kib(dst, tw_table, 6, 2 * b);
                        run_6layer_8kib(dst.add(64 * 8), tw_table, 6, 2 * b + 1);
                    }
                };
                rayon::join(|| run_half(0), || run_half(16));
            }
            10 => {
                // L5: 64 independent 2 KiB blocks (16 rows x 8 lanes, layers 6..10, ALL hi==0).
                // Serial in L1D (~12 us, zero Rayon wakeup overhead).
                let src = src_addr as *const F128;
                let dst_base = dst_addr as *mut F128;
                let l8_base = (1usize << 8) - 1;
                let l9_base = (1usize << 9) - 1;
                unsafe {
                    for b in 0..64usize {
                        let dst = dst_base.add(b * block_elems);
                        rad4_low_all_2lane_from_src(
                            src,
                            dst,
                            4,
                            tw_at(tw_table, 6, b),
                            tw_at(tw_table, 7, 2 * b),
                            tw_at(tw_table, 7, 2 * b + 1),
                        );
                        let gb8 = 4 * b;
                        rad4_low_all_q1_batch(
                            dst,
                            4,
                            tw_table.get_unchecked(l8_base + gb8..l8_base + gb8 + 4),
                            tw_table.get_unchecked(l9_base + 2 * gb8..l9_base + 2 * gb8 + 8),
                        );
                    }
                }
            }
            _ => unreachable!(),
        }
        true
    }
    /// Zero-copy L1D-hot fused L2 (`log_d = 16, start_layer = 3`, 8 MiB) NTT + BLAKE3 Merkle.
    /// Hashes each 32 KiB (256-leaf) quarter straight into the pooled flat tree immediately
    /// after `run_6layer_8kib` finishes it (100% L1D-hot on both 128 KiB P-cores and 64 KiB
    /// E-cores), eliminating the second P+E dispatch and 8 MiB SLC round-trip.
    pub(super) fn try_run_l2_fused_merkle(
        ntt: &AdditiveNttF128,
        msg: &[F128],
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
    ) -> Option<Vec<Hash>> {
        use rayon::prelude::*;

        if (pcs_fused_l2345_mask() & 1) == 0 || !pcs_l1l2_ntt_enabled() || num_ntts != 8 {
            return None;
        }
        let positions = data.len() / 8;
        if positions != 65536 || positions * 8 != data.len() || start_layer != 3 {
            return None;
        }
        if ntt.shared_standard_dim() != Some(16) {
            return None;
        }
        let tw_table = ntt.precomputed_twiddle_table()?;
        if tw_table.len() < (1usize << 16) - 1 {
            return None;
        }
        const NUM_BLOCKS: usize = 8;
        const BLOCK_POS: usize = 8192;
        const BLOCK_ELEMS: usize = BLOCK_POS * 8;
        if msg.len() != BLOCK_ELEMS || data.len() != NUM_BLOCKS * BLOCK_ELEMS {
            return None;
        }

        // 1. Top pass (layers 3..6): read each 32-row msg tile ONCE across all 8 blocks via `stnp`.
        let eighth = BLOCK_POS >> 3;
        let preps: Vec<[Prep; 7]> = (0..NUM_BLOCKS)
            .map(|b| unsafe {
                let tw = tw7(tw_table, 3, b);
                core::array::from_fn(|i| three_coeffs(transmute(tw[i])))
            })
            .collect();
        const ROWS_PER_TILE: usize = 32;
        let n_tiles = eighth / ROWS_PER_TILE;
        let src_addr = msg.as_ptr() as usize;
        let dst_addr = data.as_mut_ptr() as usize;
        let top_tile = |tile: usize| {
            let row_start = tile * ROWS_PER_TILE;
            let row_end = row_start + ROWS_PER_TILE;
            unsafe {
                from_src_staged_8rows_8lanes(
                    src_addr as *const F128,
                    dst_addr as *mut F128,
                    eighth,
                    BLOCK_ELEMS,
                    NUM_BLOCKS,
                    row_start,
                    row_end,
                    &preps,
                );
            }
        };
        let helper = crate::epool::epool();
        if helper.is_some() {
            crate::epool::run_hetero_chunks(n_tiles, top_tile);
        } else {
            (0..n_tiles).into_par_iter().for_each(top_tile);
        }

        // 2. Deep pass (layers 6..16) fused with per-128 KiB (1024-leaf) zero-copy BLAKE3 subtree Merkle:
        // hashing after the full 128 KiB block completes avoids evicting c=1..3 from L1D mid-NTT
        // and runs 85 full 12-way leaf128 groups with only one 4-leaf tail per 128 KiB block.
        let mut tree = crate::scratch::take_hash_tree(2 * 65536 - 1);
        let tree_base = crate::epool::SyncPtr(tree.as_mut_ptr());
        let base = crate::epool::SyncPtr(data.as_mut_ptr());
        const NUM_BLOCKS_6: usize = 64;
        const BLOCK_ELEMS_6: usize = 1024 * 8;
        let run_b6 = |gb6: usize| unsafe {
            let p = base.ptr().add(gb6 * BLOCK_ELEMS_6);
            run_10layer_128kib(p, tw_table, 6, gb6);
            let bytes = core::slice::from_raw_parts(p.cast::<u8>(), 1024 * 128);
            merkle::hash_blake3_leaf128_subtree_into(
                tree_base.ptr(),
                65536,
                gb6 * 1024,
                1024,
                bytes,
            );
        };
        if helper.is_some() {
            crate::epool::run_chunks_with_helper(NUM_BLOCKS_6, &run_b6, helper);
        } else {
            (0..NUM_BLOCKS_6).into_par_iter().for_each(run_b6);
        }
        Some(merkle::merkle_tree_from_prehashed_level(
            tree,
            65536,
            HashKind::Blake3,
            10,
        ))
    }

    /// Zero-copy L1D-hot fused L3 (`log_d=14`), L4 (`log_d=12`), and L5 (`log_d=10`) NTT + BLAKE3 Merkle.
    pub(super) fn try_run_small_fused_merkle(
        ntt: &AdditiveNttF128,
        msg: &[F128],
        data: &mut [F128],
        num_ntts: usize,
        start_layer: usize,
    ) -> Option<Vec<Hash>> {
        use rayon::prelude::*;

        if !pcs_l345_ntt_enabled() || num_ntts != 8 {
            return None;
        }
        let positions = data.len() / 8;
        if !positions.is_power_of_two() || positions * 8 != data.len() {
            return None;
        }
        let log_d = positions.trailing_zeros() as usize;
        let bit = match (log_d, start_layer) {
            (14, 4) => 2u8,
            (12, 5) => 4u8,
            (10, 6) => 8u8,
            _ => return None,
        };
        if (pcs_fused_l2345_mask() & bit) == 0 {
            return None;
        }
        if ntt.shared_standard_dim() != Some(log_d) {
            return None;
        }
        let tw_table = ntt.precomputed_twiddle_table()?;
        if tw_table.len() < (1usize << log_d) - 1 {
            return None;
        }
        let num_blocks = 1usize << start_layer;
        let block_positions = 1usize << (log_d - start_layer);
        let block_elems = block_positions * 8;
        if msg.len() != block_elems || data.len() != num_blocks * block_elems {
            return None;
        }

        let mut tree = crate::scratch::take_hash_tree(2 * positions - 1);
        let tree_base = crate::epool::SyncPtr(tree.as_mut_ptr());
        let src_addr = msg.as_ptr() as usize;
        let dst_addr = data.as_mut_ptr() as usize;
        match log_d {
            14 => {
                // L3: 16 x 128 KiB blocks; hash full 1024-leaf (128 KiB) block immediately after NTT completes.
                let run_b = |b: usize| unsafe {
                    let src = src_addr as *const F128;
                    let dst = (dst_addr as *mut F128).add(b * block_elems);
                    rad4_gen_2lane_from_src(
                        src,
                        dst,
                        256,
                        tw_at(tw_table, 4, b),
                        tw_at(tw_table, 5, 2 * b),
                        tw_at(tw_table, 5, 2 * b + 1),
                    );
                    run_8layer_inner_128kib(dst, tw_table, 4, b);
                    let bytes = core::slice::from_raw_parts(dst.cast::<u8>(), 1024 * 128);
                    merkle::hash_blake3_leaf128_subtree_into(
                        tree_base.ptr(),
                        16384,
                        b * 1024,
                        1024,
                        bytes,
                    );
                };
                if rayon::current_num_threads() <= 1 {
                    for b in 0..16usize {
                        run_b(b);
                    }
                } else if crate::epool::epool().is_some() {
                    crate::epool::run_hetero_chunks(16, run_b);
                } else {
                    (0..16usize).into_par_iter().for_each(run_b);
                }
                Some(merkle::merkle_tree_from_prehashed_level(
                    tree,
                    16384,
                    HashKind::Blake3,
                    10,
                ))
            }
            12 => {
                // L4: 32 x 16 KiB blocks grouped into 16 x 32 KiB CallerFirst tasks;
                // each 16 KiB (128-leaf) block hashes L1D-hot straight into `tree`.
                let run_pair = |pair: usize| unsafe {
                    let src = src_addr as *const F128;
                    for b in (2 * pair)..(2 * pair + 2) {
                        let dst = (dst_addr as *mut F128).add(b * block_elems);
                        rad2_gen_2lane_from_src(src, dst, 64, tw_at(tw_table, 5, b));
                        run_6layer_8kib(dst, tw_table, 6, 2 * b);
                        run_6layer_8kib(dst.add(64 * 8), tw_table, 6, 2 * b + 1);
                        let bytes = core::slice::from_raw_parts(dst.cast::<u8>(), 128 * 128);
                        merkle::hash_blake3_leaf128_subtree_into(
                            tree_base.ptr(),
                            4096,
                            b * 128,
                            128,
                            bytes,
                        );
                    }
                };
                if rayon::current_num_threads() <= 1 {
                    for pair in 0..16usize {
                        run_pair(pair);
                    }
                } else {
                    crate::epool::run_caller_first_chunks(16, &run_pair);
                }
                Some(merkle::merkle_tree_from_prehashed_level(
                    tree,
                    4096,
                    HashKind::Blake3,
                    7,
                ))
            }
            10 => {
                // L5: 64 x 2 KiB blocks grouped into 8 x 16 KiB (128-leaf) CallerFirst tasks
                // so NTT + BLAKE3 run in parallel across P-cores (matching/beating the
                // incumbent CallerFirst Merkle drain without a second dispatch).
                let l8_base = (1usize << 8) - 1;
                let l9_base = (1usize << 9) - 1;
                let run_g = |g: usize| unsafe {
                    let src = src_addr as *const F128;
                    let dst_base = dst_addr as *mut F128;
                    let g_dst = dst_base.add(g * 8 * block_elems);
                    for off in 0..8usize {
                        let b = g * 8 + off;
                        let dst = dst_base.add(b * block_elems);
                        rad4_low_all_2lane_from_src(
                            src,
                            dst,
                            4,
                            tw_at(tw_table, 6, b),
                            tw_at(tw_table, 7, 2 * b),
                            tw_at(tw_table, 7, 2 * b + 1),
                        );
                        let gb8 = 4 * b;
                        rad4_low_all_q1_batch(
                            dst,
                            4,
                            tw_table.get_unchecked(l8_base + gb8..l8_base + gb8 + 4),
                            tw_table.get_unchecked(l9_base + 2 * gb8..l9_base + 2 * gb8 + 8),
                        );
                    }
                    let bytes = core::slice::from_raw_parts(g_dst.cast::<u8>(), 128 * 128);
                    merkle::hash_blake3_leaf128_subtree_into(
                        tree_base.ptr(),
                        1024,
                        g * 128,
                        128,
                        bytes,
                    );
                };
                if rayon::current_num_threads() <= 1 {
                    for g in 0..8usize {
                        run_g(g);
                    }
                } else {
                    crate::epool::run_caller_first_chunks(8, &run_g);
                }
                Some(merkle::merkle_tree_from_prehashed_level(
                    tree,
                    1024,
                    HashKind::Blake3,
                    7,
                ))
            }
            _ => unreachable!(),
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[inline]
fn pcs_fused_l2345_mask() -> u8 {
    static MASK: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| {
        if std::env::var_os("FLOCK_NO_PCS_FUSED_L2345").is_some() {
            0
        } else {
            std::env::var("FLOCK_FUSED_L2345_MASK")
                .ok()
                .and_then(|v| v.parse::<u8>().ok())
                .unwrap_or(0b1111)
        }
    })
}

#[inline]
fn recursive_l2_ntt_fused_merkle(
    ntt: &AdditiveNttF128,
    msg: &[F128],
    data: &mut [F128],
    num_ntts: usize,
    start_layer: usize,
) -> Option<Vec<Hash>> {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    {
        l1_l2_ntt::try_run_l2_fused_merkle(ntt, msg, data, num_ntts, start_layer)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little")))]
    {
        let _ = (ntt, msg, data, num_ntts, start_layer);
        None
    }
}

#[inline]
fn recursive_l345_ntt_fused_merkle(
    ntt: &AdditiveNttF128,
    msg: &[F128],
    data: &mut [F128],
    num_ntts: usize,
    start_layer: usize,
) -> Option<Vec<Hash>> {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    {
        l1_l2_ntt::try_run_small_fused_merkle(ntt, msg, data, num_ntts, start_layer)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little")))]
    {
        let _ = (ntt, msg, data, num_ntts, start_layer);
        None
    }
}

#[inline]
fn recursive_l345_ntt_from_message(
    ntt: &AdditiveNttF128,
    msg: &[F128],
    data: &mut [F128],
    num_ntts: usize,
    start_layer: usize,
) -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    {
        l1_l2_ntt::try_run_small(ntt, msg, data, num_ntts, start_layer)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little")))]
    {
        let _ = (ntt, msg, data, num_ntts, start_layer);
        false
    }
}

#[inline]
fn recursive_l1_l2_ntt_from_message_and_then<F>(
    ntt: &AdditiveNttF128,
    msg: &[F128],
    data: &mut [F128],
    num_ntts: usize,
    start_layer: usize,
    finish_chunk: F,
) -> bool
where
    F: Fn(usize, &[F128]) + Sync + Send,
{
    #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
    {
        l1_l2_ntt::try_run(ntt, msg, data, num_ntts, start_layer, finish_chunk)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little")))]
    {
        let _ = (ntt, msg, data, num_ntts, start_layer, finish_chunk);
        false
    }
}

fn l1_overlap_warmup_race(
    session: crate::gpu_commit::L1MerkleOverlap,
    poly: &[F128],
    mat: &mut [F128],
    num_interleaved: usize,
    log_inv_rate: usize,
    ntt: &AdditiveNttF128,
    block_len: usize,
) -> Option<Vec<Hash>> {
    let run_incumbent = |mat: &mut [F128]| -> (Option<Vec<Hash>>, f64) {
        let t = std::time::Instant::now();
        if !recursive_l1_l2_ntt_from_message_and_then(
            ntt,
            poly,
            mat,
            num_interleaved,
            log_inv_rate,
            |_, _| {},
        ) {
            ntt.forward_transform_interleaved_from_message_fused3(
                poly,
                mat,
                num_interleaved,
                log_inv_rate,
            );
        }
        let data_bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(mat.as_ptr().cast::<u8>(), core::mem::size_of_val(mat))
        };
        let tree = crate::gpu_commit::gpu_recursive_merkle_blake3(data_bytes, block_len);
        (tree, t.elapsed().as_secs_f64() * 1e3)
    };

    // Primer (untimed).
    let (primer_tree, _) = run_incumbent(mat);
    let Some(mut incumbent_tree) = primer_tree else {
        // No incumbent GPU tree — nothing to overlap with; latch Off.
        crate::gpu_commit::l1_overlap_report(f64::INFINITY, 0.0, None);
        return None;
    };

    // In the timed prove the L1 commit follows 10+ ms of CPU-only sumcheck
    // folds, so its GPU dispatches run on idle-decayed clocks — the exact
    // regime the overlap hides under the NTT. Racing the arms back-to-back
    // instead lets the second arm reap the first arm's clock ramp (measured:
    // the incumbent's whole-tree pass drops from its steady ~1.4 ms timed
    // wall to ~0.6 ms in-race, flip-flopping the latch). Re-create the timed
    // approach with a short GPU-idle settle before each timed arm.
    let settle = || std::thread::sleep(std::time::Duration::from_millis(12));

    let mut next_session = Some(session);
    let mut wall_a = f64::INFINITY;
    let mut wall_b = f64::INFINITY;
    let mut equal = true;
    // Three samples per arm, racing the minima: single warmup-prove samples
    // of either arm swing by >1.5 ms with pcs-open context noise (measured),
    // and the latch must not go Off on one unlucky overlapped sample.
    for _round in 0..3 {
        // Overlapped arm.
        let Some(s) = next_session.take().or_else(|| {
            crate::gpu_commit::gpu_l1_merkle_overlap_begin(
                mat.as_ptr().cast::<u8>(),
                core::mem::size_of_val(&*mat),
                block_len,
            )
        }) else {
            crate::gpu_commit::l1_overlap_report(f64::INFINITY, wall_b, None);
            return Some(incumbent_tree);
        };
        settle();
        let t = std::time::Instant::now();
        if !recursive_l1_l2_ntt_from_message_and_then(
            ntt,
            poly,
            mat,
            num_interleaved,
            log_inv_rate,
            |offset, chunk| s.chunk_ready(offset, chunk.len()),
        ) {
            ntt.forward_transform_interleaved_from_message_fused3_and_then(
                poly,
                mat,
                num_interleaved,
                log_inv_rate,
                |offset, chunk| s.chunk_ready(offset, chunk.len()),
            );
        }
        let view_a = s.finish_view();
        wall_a = wall_a.min(t.elapsed().as_secs_f64() * 1e3);
        let Some((ptr, len)) = view_a else {
            crate::gpu_commit::l1_overlap_report(f64::INFINITY, wall_b, None);
            return Some(incumbent_tree);
        };
        // SAFETY: `finish_view` drained every L1 Merkle command buffer on the
        // persistent shared tree storage; the view remains valid until the next
        // L1 recursive Merkle dispatch in the incumbent arm below.
        let tree_a = unsafe { core::slice::from_raw_parts(ptr as *const Hash, len) };
        equal &= tree_a == incumbent_tree.as_slice();

        // Incumbent arm.
        settle();
        let (tree_b, round_wall_b) = run_incumbent(mat);
        let Some(tree_b) = tree_b else {
            crate::gpu_commit::l1_overlap_report(wall_a, f64::INFINITY, None);
            return Some(incumbent_tree);
        };
        wall_b = wall_b.min(round_wall_b);
        crate::scratch::give_hash_tree(std::mem::replace(&mut incumbent_tree, tree_b));
    }
    crate::gpu_commit::l1_overlap_report(wall_a, wall_b, Some(equal));
    Some(incumbent_tree)
}

// ===================================================================
// Stateful sumcheck — Flock (u_0, u_2) convention
// ===================================================================
//
// Per-round quadratic q(X) = u_0 + u_1·X + u_2·X² with the sumcheck constraint
//   q(0) + q(1) = T_r          (T_r = running sum-claim entering this round)
// Verifier derives u_1 = T_r + u_2 (char 2). Round eval at challenge r:
//   q(r) = u_0 + r·(T_r + u_2) + r²·u_2 = u_0 + r·T_r + (r + r²)·u_2
//
// Ligerito extends plain sumcheck with two ops at recursive-level boundaries:
//
//   introduce_new(b_new, h):
//     Prover commits to a new basis poly b_new with its own claimed sum h
//     (verifier-computable from the open-rows induce step). Sends (u_0, u_2)
//     for the inner product f·b_new at the current (already-folded) dim.
//
//   glue(α):
//     Combine the running round-quadratic with the introduced one as
//     running := running + α·to_glue. New sum-claim becomes T_r + α·h.

/// (u_0, u_2) per round — what the prover sends.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SumcheckMessage {
    pub u_0: F128,
    pub u_2: F128,
}

/// Round-quadratic in coefficient form `c + b·X + a·X²`. Used by the verifier
/// to track the running quadratic across fold / introduce_new / glue.
#[derive(Clone, Copy, Debug)]
struct RoundQuad {
    c: F128, // u_0
    b: F128, // u_1 (X coeff) — derived from T_r and u_2
    a: F128, // u_2 (X² coeff)
}

impl RoundQuad {
    #[inline]
    fn from_msg(msg: SumcheckMessage, t_r: F128) -> Self {
        Self {
            c: msg.u_0,
            b: t_r + msg.u_2,
            a: msg.u_2,
        }
    }
    #[inline]
    fn eval(&self, r: F128) -> F128 {
        self.c + r * self.b + r * r * self.a
    }
    #[inline]
    fn fold(p1: &Self, p2: &Self, alpha: F128) -> Self {
        Self {
            c: p1.c + alpha * p2.c,
            b: p1.b + alpha * p2.b,
            a: p1.a + alpha * p2.a,
        }
    }
}

/// Largest log2 prover state of a recursive level whose deep-C2 dual and
/// opening skip their Rayon join (`FLOCK_NO_SMALL_SERIAL=1` kills).
const SMALL_SERIAL_MAX_LOG_STATE: usize = 15;

/// Kill switch for the cached ligerito / ring-switch gate environment
/// (`FLOCK_NO_LIGERITO_ENV_ONCE`, any value: every gate call reads its
/// variables from the process environment again, as before). Read once per
/// process.
pub const ENV_NO_LIGERITO_ENV_ONCE: &str = "FLOCK_NO_LIGERITO_ENV_ONCE";

pub(crate) fn ligerito_env_once_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os(ENV_NO_LIGERITO_ENV_ONCE).is_none());
    *ON
}

/// The trace term of the ligerito prove (`LIG_PROVE_TRACE` /
/// `FLOCK_OPEN_TIMING`). The process environment does not change during a
/// prove, so the first answer is kept. `FLOCK_NO_LIGERITO_ENV_ONCE` restores
/// the per-call lookups.
#[inline]
fn prove_trace_env() -> bool {
    if ligerito_env_once_enabled() {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("LIG_PROVE_TRACE").is_ok() || std::env::var_os("FLOCK_OPEN_TIMING").is_some()
        });
        return *ON;
    }
    crate::env_once_sweep!(std::env::var("LIG_PROVE_TRACE").is_ok()) || std::env::var_os("FLOCK_OPEN_TIMING").is_some()
}

/// [`c2::enabled`] with the `FLOCK_NO_LIG_C2` value kept the same way (the
/// value itself is kept, so `c2::enabled` still makes the comparison).
#[inline]
fn lig_c2_enabled(use_lazy_l1_ood: bool) -> bool {
    if ligerito_env_once_enabled() {
        static NO_LIG_C2: std::sync::LazyLock<Option<std::ffi::OsString>> =
            std::sync::LazyLock::new(|| std::env::var_os("FLOCK_NO_LIG_C2"));
        return c2::enabled(use_lazy_l1_ood, NO_LIG_C2.as_deref());
    }
    c2::enabled(
        use_lazy_l1_ood,
        std::env::var_os("FLOCK_NO_LIG_C2").as_deref(),
    )
}

/// The timing term of the ligero commit (`LIG_PROVE_TRACE` /
/// `FLOCK_OPEN_TIMING`, both `var_os`), kept the same way.
#[inline]
fn commit_trace_env() -> bool {
    if ligerito_env_once_enabled() {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var_os("LIG_PROVE_TRACE").is_some()
                || std::env::var_os("FLOCK_OPEN_TIMING").is_some()
        });
        return *ON;
    }
    crate::env_once_sweep!(std::env::var_os("LIG_PROVE_TRACE").is_some())
        || crate::env_once_sweep!(std::env::var_os("FLOCK_OPEN_TIMING").is_some())
}

/// The `FLOCK_NO_RECURSIVE_FROM_MESSAGE` term of the recursive commit
/// selector, kept the same way.
#[inline]
fn recursive_from_message_env_clear() -> bool {
    if ligerito_env_once_enabled() {
        static CLEAR: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var_os("FLOCK_NO_RECURSIVE_FROM_MESSAGE").is_none()
        });
        return *CLEAR;
    }
    crate::env_once_sweep!(std::env::var_os("FLOCK_NO_RECURSIVE_FROM_MESSAGE").is_none())
}

/// The `FLOCK_NO_L1_TREE_VIEW` (exact `'1'`) term of
/// [`ligero_commit_with_tree_view`], kept the same way.
#[inline]
fn l1_tree_view_env_on() -> bool {
    if ligerito_env_once_enabled() {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var("FLOCK_NO_L1_TREE_VIEW").map_or(true, |v| v != "1")
        });
        return *ON;
    }
    crate::env_once_sweep!(std::env::var("FLOCK_NO_L1_TREE_VIEW").map_or(true, |v| v != "1"))
}

/// The environment term of [`ranked_fold2_enabled`], kept the same way.
#[inline]
fn lig_fold2_env_clear() -> bool {
    if ligerito_env_once_enabled() {
        static CLEAR: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var_os("FLOCK_NO_LIG_FOLD2").is_none());
        return *CLEAR;
    }
    std::env::var_os("FLOCK_NO_LIG_FOLD2").is_none()
}

/// The `FLOCK_NO_DIRECT_FOLD8_PAIR` term of the direct-fold8 slot folds, kept
/// the same way.
#[inline]
fn direct_fold8_pair_env_clear() -> bool {
    if ligerito_env_once_enabled() {
        static CLEAR: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var_os("FLOCK_NO_DIRECT_FOLD8_PAIR").is_none());
        return *CLEAR;
    }
    std::env::var_os("FLOCK_NO_DIRECT_FOLD8_PAIR").is_none()
}

/// The `FLOCK_NO_DIRECT_FOLD8_QUAD` term of the direct-fold8 slot folds, kept
/// the same way.
#[inline]
fn direct_fold8_quad_env_clear() -> bool {
    if ligerito_env_once_enabled() {
        static CLEAR: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var_os("FLOCK_NO_DIRECT_FOLD8_QUAD").is_none());
        return *CLEAR;
    }
    std::env::var_os("FLOCK_NO_DIRECT_FOLD8_QUAD").is_none()
}

/// The `FLOCK_NO_LIG_LAZY_OOD_EQ` term of the ranked L1 lazy-OOD selector,
/// kept the same way.
#[inline]
fn lig_lazy_ood_eq_env_off() -> bool {
    if ligerito_env_once_enabled() {
        static OFF: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var_os("FLOCK_NO_LIG_LAZY_OOD_EQ").is_some());
        return *OFF;
    }
    std::env::var_os("FLOCK_NO_LIG_LAZY_OOD_EQ").is_some()
}

/// The environment term of the ranked L2 lazy-OOD selector, kept the same
/// way (`FLOCK_NO_LIGERITO_ENV_ONCE` restores the per-call lookup).
#[inline]
fn ranked_l2_lazy_ood_eq_env_disabled() -> bool {
    if ligerito_env_once_enabled() {
        static OFF: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            ranked_l2_lazy_ood_eq_disabled_value(std::env::var_os(ENV_NO_LIG_L2_LAZY_OOD).as_deref())
        });
        return *OFF;
    }
    ranked_l2_lazy_ood_eq_disabled_value(std::env::var_os(ENV_NO_LIG_L2_LAZY_OOD).as_deref())
}

/// The environment term of the ranked L3 lazy-OOD selector, kept the same
/// way (`FLOCK_NO_LIGERITO_ENV_ONCE` restores the per-call lookup).
#[inline]
fn ranked_l3_lazy_ood_eq_env_disabled() -> bool {
    if ligerito_env_once_enabled() {
        static OFF: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            ranked_l3_lazy_ood_eq_disabled_value(std::env::var_os(ENV_NO_LIG_L3_LAZY_OOD).as_deref())
        });
        return *OFF;
    }
    ranked_l3_lazy_ood_eq_disabled_value(std::env::var_os(ENV_NO_LIG_L3_LAZY_OOD).as_deref())
}

/// The environment term of the ranked L4 lazy-OOD selector, kept the same
/// way (`FLOCK_NO_LIGERITO_ENV_ONCE` restores the per-call lookup).
#[inline]
fn ranked_l4_lazy_ood_eq_env_disabled() -> bool {
    if ligerito_env_once_enabled() {
        static OFF: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            ranked_l4_lazy_ood_eq_disabled_value(std::env::var_os(ENV_NO_LIG_L4_LAZY_OOD).as_deref())
        });
        return *OFF;
    }
    ranked_l4_lazy_ood_eq_disabled_value(std::env::var_os(ENV_NO_LIG_L4_LAZY_OOD).as_deref())
}

/// Enable the previously-promoted two-challenge initial-fold cadence only for
/// the ranked opening geometry it was designed and validated for. The opt-out
/// keeps an adjacent single-fold control available without rebuilding.
#[inline]
pub(crate) fn ranked_fold2_enabled(poly_len: usize, initial_k: usize) -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && poly_len == (1usize << 25)
        && initial_k == 6
        && lig_fold2_env_clear()
}

/// Compute `(u_0, u_2)` for `u(X) = Σ_x f(X, x) · b(X, x)` where `X` is the
/// LSB variable. Parallel reduction across pair indices.
///
/// Uses a SINGLE combined basis poly. (Previously took `&[Vec<F128>]` and
/// summed at every pair index; collapsing to one basis happens at glue time.)
fn round_msg_lsb(f: &[F128], b: &[F128]) -> SumcheckMessage {
    use rayon::prelude::*;
    let n = f.len();
    debug_assert!(n.is_power_of_two() && n >= 2);
    debug_assert_eq!(b.len(), n);

    const PAR_THRESHOLD: usize = 4096;
    let half = n / 2;
    if half < PAR_THRESHOLD {
        let mut u_0 = F128::ZERO;
        let mut u_2 = F128::ZERO;
        for j in 0..half {
            let f0 = f[2 * j];
            let f1 = f[2 * j + 1];
            let b0 = b[2 * j];
            let b1 = b[2 * j + 1];
            u_0 += f0 * b0;
            u_2 += (f0 + f1) * (b0 + b1);
        }
        return SumcheckMessage { u_0, u_2 };
    }

    let (u_0, u_2) = (0..half)
        .into_par_iter()
        .with_min_len(PAR_THRESHOLD / 4)
        .map(|j| {
            let f0 = f[2 * j];
            let f1 = f[2 * j + 1];
            let b0 = b[2 * j];
            let b1 = b[2 * j + 1];
            (f0 * b0, (f0 + f1) * (b0 + b1))
        })
        .reduce(
            || (F128::ZERO, F128::ZERO),
            |(a0, a2), (b0, b2)| (a0 + b0, a2 + b2),
        );
    SumcheckMessage { u_0, u_2 }
}

/// Fused round message + full inner product: returns `round_msg_lsb(f, b)`
/// alongside `y = Σ_x f(x)·b(x)`, computed in a single pass over `(f, b)`.
///
/// Used by OOD binding, where `b = eq_table(z)` and `y` is the claimed MLE
/// eval `f̂(z)`. Folding `f` against `z` separately (`mle_eval_inline`) then
/// re-reading `f` against `b` in `round_msg_lsb` costs two passes over the
/// 2^n witness; this collapses them into one (the phase is memory-bandwidth
/// bound, so a saved pass is a near-proportional win). The `u_0` term `f0·b0`
/// is shared between the message and the eval, so `y` costs one extra mul per
/// pair. Bit-identical to the unfused path: F128 sums are exact and order-
/// independent, so `y == mle_eval_inline(f, z)`.
fn round_msg_and_eval_lsb(f: &[F128], b: &[F128]) -> (SumcheckMessage, F128) {
    use rayon::prelude::*;
    let n = f.len();
    debug_assert!(n.is_power_of_two() && n >= 2);
    debug_assert_eq!(b.len(), n);

    const PAR_THRESHOLD: usize = 4096;
    let half = n / 2;
    let term = |j: usize| -> (F128, F128, F128) {
        let f0 = f[2 * j];
        let f1 = f[2 * j + 1];
        let b0 = b[2 * j];
        let b1 = b[2 * j + 1];
        let e0 = f0 * b0;
        // (u_0 term, u_2 term, y term = f0·b0 + f1·b1).
        (e0, (f0 + f1) * (b0 + b1), e0 + f1 * b1)
    };
    if half < PAR_THRESHOLD {
        let (mut u_0, mut u_2, mut y) = (F128::ZERO, F128::ZERO, F128::ZERO);
        for j in 0..half {
            let (a0, a2, ay) = term(j);
            u_0 += a0;
            u_2 += a2;
            y += ay;
        }
        return (SumcheckMessage { u_0, u_2 }, y);
    }

    let (u_0, u_2, y) = (0..half)
        .into_par_iter()
        .with_min_len(PAR_THRESHOLD / 4)
        .map(term)
        .reduce(
            || (F128::ZERO, F128::ZERO, F128::ZERO),
            |(a0, a2, ay), (b0, b2, by)| (a0 + b0, a2 + b2, ay + by),
        );
    (SumcheckMessage { u_0, u_2 }, y)
}

/// [`round_msg_and_eval_lsb`] for an LSB-first equality table
/// `b = eq_table(z)` with `z_0 = z[0]` (`FLOCK_NO_OOD_EQ_PAIR_SUM=1` kills).
/// Each pair is `b[2j] = (1 + z_0) w_j`, `b[2j + 1] = z_0 w_j`, so
/// `w_j = b[2j] + b[2j + 1]`. With `a = sum f_0 w` and `s = sum (f_0 + f_1) w`
/// the exact field identities `u_0 = (1 + z_0) a`, `u_2 = s` and
/// `y = a + z_0 s` give the same three values with two products per pair
/// instead of three (ranked L5: 64 pairs, 192 -> 130 products). Shapes at or
/// above the parallel threshold take the incumbent scan.
fn round_msg_and_eval_lsb_eq(f: &[F128], b: &[F128], z_0: F128) -> (SumcheckMessage, F128) {
    let n = f.len();
    debug_assert!(n.is_power_of_two() && n >= 2);
    debug_assert_eq!(b.len(), n);
    let half = n / 2;
    if half >= 4096 {
        return round_msg_and_eval_lsb(f, b);
    }
    let (mut a, mut s) = (F128::ZERO, F128::ZERO);
    for j in 0..half {
        let f0 = f[2 * j];
        let f1 = f[2 * j + 1];
        let w = b[2 * j] + b[2 * j + 1];
        a += f0 * w;
        s += (f0 + f1) * w;
    }
    (SumcheckMessage { u_0: a + z_0 * a, u_2: s }, a + z_0 * s)
}

fn ood_eq_pair_sum_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_OOD_EQ_PAIR_SUM").is_none())
}

/// Default low-factor width for retained lazy-OOD equalities. Ranked L1/L2
/// retain the original 11-bit low factor (11+7 and 11+4); L3 explicitly asks
/// for 10+2 and L4 for 8+1. Shorter tails fit entirely in the low factor and
/// retain a one-entry high identity table.
const LAZY_OOD_EQ_SPLIT_LOW_LOG_MAX: usize = 11;

/// The ranked L4 equality has exactly two 256-output high chunks. Keeping
/// this predicate literal ensures the serial consumer cannot alter L1-L3 or
/// any future factorization that happens to use a small high table.
#[inline]
fn ranked_l4_factorized_serial_shape(f_len: usize, eq_lo_len: usize, eq_hi_len: usize) -> bool {
    f_len == (1usize << 10) && eq_lo_len == (1usize << 8) && eq_hi_len == 2
}

/// Factorized equivalent of [`round_msg_and_eval_lsb`] that keeps
/// `b = eq_table([z_0, z_tail...])` as an exact low/high tensor product.
///
/// With the LSB variable first and `w = eq_table(z_tail)`, each basis pair is
///
/// ```text
/// b[2j]     = (1 + z_0) w[j]
/// b[2j + 1] = z_0 w[j].
/// ```
///
/// For high chunk `h`, the dense tail weights are `eq_lo[i] * eq_hi[h]`.
/// The inner scan computes `a = sum f_0 w` and `s = sum (f_0 + f_1) w`
/// against the shared low table. Only those two chunk partials are scaled by
/// `eq_hi[h]`, yielding `u_0 = (1 + z_0)a`, `u_2 = s`, and `y = a + z_0 s`.
/// At ranked L1/L2 the low table has 2,048 entries; ranked L3 has 1,024 and
/// ranked L4 has 256. No dense equality tail is built. The exact L4 8+1
/// shape consumes its two chunks serially, avoiding a Rayon launch at 1,024
/// inputs without widening scheduling changes to any other geometry.
fn round_msg_and_eval_lsb_factorized_eq_split(
    f: &[F128],
    eq_lo: &[F128],
    eq_hi: &[F128],
    z_0: F128,
) -> (SumcheckMessage, F128) {
    round_msg_and_eval_lsb_factorized_eq_split_arm(f, eq_lo, eq_hi, z_0, lig_fold_caller_first_enabled())
}

/// Dual-chunk OOD factorized-eq dot product sharing every `eq_lo` load and
/// `(w_lo, w_hi, w_mid)` unzip across two adjacent `eq_hi` chunks (`f0`, `f1`),
/// with post-increment `ldp` loads and 4 `KaraNeon` accumulators (12 Q-regs,
/// zero spills). Bit-identical to calling `round0_factorized_eq` twice.
#[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
#[inline(never)]
#[target_feature(enable = "aes")]
unsafe fn round0_factorized_eq_dual_neon(
    f0: &[F128],
    f1: &[F128],
    eq_lo: &[F128],
) -> ((F128, F128), (F128, F128)) {
    use core::arch::aarch64::*;
    use core::mem::transmute;
    debug_assert_eq!(f0.len(), 2 * eq_lo.len());
    debug_assert_eq!(f1.len(), 2 * eq_lo.len());
    debug_assert!(eq_lo.len().is_multiple_of(2));

    #[inline(always)]
    unsafe fn load_pair_post(p: &mut *const F128) -> (uint64x2_t, uint64x2_t) {
        let a: uint64x2_t;
        let b: uint64x2_t;
        unsafe {
            core::arch::asm!(
                "ldp {a:q}, {b:q}, [{p}], #32",
                p = inout(reg) *p,
                a = out(vreg) a,
                b = out(vreg) b,
                options(readonly, nostack, preserves_flags),
            );
        }
        (a, b)
    }

    #[inline(always)]
    unsafe fn fused_cross_acc(acc: uint64x2_t, a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
        let mut out = acc;
        unsafe {
            core::arch::asm!(
                "pmull {p:v}.1q, {t:v}.1d, {b:v}.1d",
                "eor {p:v}.16b, {p:v}.16b, {o:v}.16b",
                "pmull2 {o:v}.1q, {t:v}.2d, {b:v}.2d",
                "eor {o:v}.16b, {o:v}.16b, {p:v}.16b",
                t = in(vreg) a,
                b = in(vreg) b,
                p = out(vreg) _,
                o = inout(vreg) out,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        out
    }

    #[inline(always)]
    unsafe fn xor3(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t) -> uint64x2_t {
        #[cfg(target_feature = "sha3")]
        {
            unsafe { veor3q_u64(a, b, c) }
        }
        #[cfg(not(target_feature = "sha3"))]
        {
            unsafe { veorq_u64(veorq_u64(a, b), c) }
        }
    }

    #[inline(always)]
    unsafe fn acc_two(
        acc: &mut [uint64x2_t; 3],
        x0: uint64x2_t,
        x1: uint64x2_t,
        w_lo: uint64x2_t,
        w_hi: uint64x2_t,
        w_mid: uint64x2_t,
    ) {
        unsafe {
            let x_lo = vuzp1q_u64(x0, x1);
            let x_hi = vuzp2q_u64(x0, x1);
            let x_mid = veorq_u64(x_lo, x_hi);
            acc[0] = fused_cross_acc(acc[0], x_lo, w_lo);
            acc[1] = fused_cross_acc(acc[1], x_hi, w_hi);
            acc[2] = fused_cross_acc(acc[2], x_mid, w_mid);
        }
    }

    #[inline(always)]
    unsafe fn reduce_pair(a: [uint64x2_t; 3], b: [uint64x2_t; 3]) -> (F128, F128) {
        unsafe {
            let ca = xor3(a[2], a[0], a[1]);
            let al = veorq_u64(a[0], vextq_u64::<1>(vdupq_n_u64(0), ca));
            let ah = veorq_u64(a[1], vextq_u64::<1>(ca, vdupq_n_u64(0)));
            let cb = xor3(b[2], b[0], b[1]);
            let bl = veorq_u64(b[0], vextq_u64::<1>(vdupq_n_u64(0), cb));
            let bh = veorq_u64(b[1], vextq_u64::<1>(cb, vdupq_n_u64(0)));
            let r0 = vzip1q_u64(al, bl);
            let r1 = vzip2q_u64(al, bl);
            let r2 = vzip1q_u64(ah, bh);
            let r3 = vzip2q_u64(ah, bh);
            let ov = xor3(
                vshrq_n_u64::<63>(r3),
                vshrq_n_u64::<62>(r3),
                vshrq_n_u64::<57>(r3),
            );
            let r2 = veorq_u64(r2, ov);
            let s1_lo = vshlq_n_u64::<1>(r2);
            let s1_hi = veorq_u64(vshlq_n_u64::<1>(r3), vshrq_n_u64::<63>(r2));
            let s2_lo = vshlq_n_u64::<2>(r2);
            let s2_hi = veorq_u64(vshlq_n_u64::<2>(r3), vshrq_n_u64::<62>(r2));
            let s7_lo = vshlq_n_u64::<7>(r2);
            let s7_hi = veorq_u64(vshlq_n_u64::<7>(r3), vshrq_n_u64::<57>(r2));
            let t_lo = xor3(r2, s1_lo, veorq_u64(s2_lo, s7_lo));
            let t_hi = xor3(r3, s1_hi, veorq_u64(s2_hi, s7_hi));
            let out_lo = veorq_u64(r0, t_lo);
            let out_hi = veorq_u64(r1, t_hi);
            let ra = vzip1q_u64(out_lo, out_hi);
            let ro = vzip2q_u64(out_lo, out_hi);
            (
                transmute::<uint64x2_t, F128>(ra),
                transmute::<uint64x2_t, F128>(veorq_u64(ra, ro)),
            )
        }
    }

    unsafe {
        let z = vdupq_n_u64(0);
        let mut a0 = [z; 3];
        let mut o0 = [z; 3];
        let mut a1 = [z; 3];
        let mut o1 = [z; 3];
        let mut fp0 = f0.as_ptr();
        let mut fp1 = f1.as_ptr();
        let mut wp = eq_lo.as_ptr();
        let mut rem = eq_lo.len() / 2;
        while rem != 0 {
            let (w0, w1) = load_pair_post(&mut wp);
            let w_lo = vuzp1q_u64(w0, w1);
            let w_hi = vuzp2q_u64(w0, w1);
            let w_mid = veorq_u64(w_lo, w_hi);
            let (f0_00, f0_01) = load_pair_post(&mut fp0);
            let (f0_10, f0_11) = load_pair_post(&mut fp0);
            acc_two(&mut a0, f0_00, f0_10, w_lo, w_hi, w_mid);
            acc_two(&mut o0, f0_01, f0_11, w_lo, w_hi, w_mid);
            let (f1_00, f1_01) = load_pair_post(&mut fp1);
            let (f1_10, f1_11) = load_pair_post(&mut fp1);
            acc_two(&mut a1, f1_00, f1_10, w_lo, w_hi, w_mid);
            acc_two(&mut o1, f1_01, f1_11, w_lo, w_hi, w_mid);
            rem -= 1;
        }
        (reduce_pair(a0, o0), reduce_pair(a1, o1))
    }
}

/// [`round_msg_and_eval_lsb_factorized_eq_split`] with the caller-first arm
/// explicit (`false` = the rayon reduction), so tests can compare both.
fn round_msg_and_eval_lsb_factorized_eq_split_arm(
    f: &[F128],
    eq_lo: &[F128],
    eq_hi: &[F128],
    z_0: F128,
    caller_first: bool,
) -> (SumcheckMessage, F128) {
    use rayon::prelude::*;

    assert!(eq_lo.len().is_power_of_two() && eq_lo.len() >= 2);
    assert!(eq_hi.len().is_power_of_two());
    let tail_len = eq_lo
        .len()
        .checked_mul(eq_hi.len())
        .expect("split OOD tail length overflow");
    assert_eq!(f.len(), 2 * tail_len, "split OOD input shape changed");
    let tail_log = tail_len.trailing_zeros() as usize;
    let low_log = eq_lo.len().trailing_zeros() as usize;
    assert!(
        low_log <= tail_log && low_log <= LAZY_OOD_EQ_SPLIT_LOW_LOG_MAX,
        "split OOD low factor width changed"
    );

    let (a, s) = if ranked_l4_factorized_serial_shape(f.len(), eq_lo.len(), eq_hi.len()) {
        let chunk_len = 2 * eq_lo.len();
        let mut a = F128::ZERO;
        let mut s = F128::ZERO;
        for high_index in 0..2 {
            let start = high_index * chunk_len;
            let (a_chunk, s_chunk) =
                crate::field::f128_slice::round0_factorized_eq(&f[start..start + chunk_len], eq_lo);
            let hi_weight = eq_hi[high_index];
            a += a_chunk * hi_weight;
            s += s_chunk * hi_weight;
        }
        (a, s)
    } else if cfg!(all(
        target_arch = "aarch64",
        target_feature = "aes",
        target_endian = "little"
    )) && pcs_slice4_enabled()
        && caller_first
        && eq_hi.len() >= 4
        && eq_hi.len().is_multiple_of(2)
        && eq_lo.len().is_multiple_of(2)
    {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little"))]
        {
            let chunk_len = 2 * eq_lo.len();
            let n_pairs = eq_hi.len() / 2;
            if n_pairs <= 2 {
                let mut a = F128::ZERO;
                let mut s = F128::ZERO;
                for pair in 0..n_pairs {
                    let hi0 = 2 * pair;
                    let hi1 = hi0 + 1;
                    let s0 = hi0 * chunk_len;
                    let s1 = hi1 * chunk_len;
                    let ((a0, sq0), (a1, sq1)) = unsafe {
                        round0_factorized_eq_dual_neon(
                            &f[s0..s0 + chunk_len],
                            &f[s1..s1 + chunk_len],
                            eq_lo,
                        )
                    };
                    let w0 = eq_hi[hi0];
                    let w1 = eq_hi[hi1];
                    a += a0 * w0 + a1 * w1;
                    s += sq0 * w0 + sq1 * w1;
                }
                (a, s)
            } else if pcs_slice8_enabled() && n_pairs <= 128 {
                let mut partials = [(F128::ZERO, F128::ZERO); 128];
                let partials_base = crate::epool::SyncPtr(partials.as_mut_ptr());
                crate::epool::run_caller_first_chunks(n_pairs, &|pair| {
                    let hi0 = 2 * pair;
                    let hi1 = hi0 + 1;
                    let s0 = hi0 * chunk_len;
                    let s1 = hi1 * chunk_len;
                    // SAFETY: disjoint ranges in `f` and unique slot `pair` in `partials`.
                    unsafe {
                        let ((a0, sq0), (a1, sq1)) = round0_factorized_eq_dual_neon(
                            &f[s0..s0 + chunk_len],
                            &f[s1..s1 + chunk_len],
                            eq_lo,
                        );
                        let w0 = eq_hi[hi0];
                        let w1 = eq_hi[hi1];
                        partials_base
                            .ptr()
                            .add(pair)
                            .write((a0 * w0 + a1 * w1, sq0 * w0 + sq1 * w1));
                    }
                });
                merge_chunk_partials(&partials[..n_pairs])
            } else {
                let mut partials = vec![(F128::ZERO, F128::ZERO); n_pairs];
                let partials_base = crate::epool::SyncPtr(partials.as_mut_ptr());
                crate::epool::run_caller_first_chunks(n_pairs, &|pair| {
                    let hi0 = 2 * pair;
                    let hi1 = hi0 + 1;
                    let s0 = hi0 * chunk_len;
                    let s1 = hi1 * chunk_len;
                    // SAFETY: disjoint ranges in `f` and unique slot `pair` in `partials`.
                    unsafe {
                        let ((a0, sq0), (a1, sq1)) = round0_factorized_eq_dual_neon(
                            &f[s0..s0 + chunk_len],
                            &f[s1..s1 + chunk_len],
                            eq_lo,
                        );
                        let w0 = eq_hi[hi0];
                        let w1 = eq_hi[hi1];
                        partials_base
                            .ptr()
                            .add(pair)
                            .write((a0 * w0 + a1 * w1, sq0 * w0 + sq1 * w1));
                    }
                });
                merge_chunk_partials(&partials)
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "aes", target_endian = "little")))]
        unreachable!()
    } else if caller_first {
        // The `par_chunks(2 * eq_lo.len())` grid below: one chunk per
        // `eq_hi` entry (`f.len() == 2 * eq_lo.len() * eq_hi.len()`).
        let chunk_len = 2 * eq_lo.len();
        let n_chunks = eq_hi.len();
        let mut partials = vec![(F128::ZERO, F128::ZERO); n_chunks];
        let partials_base = crate::epool::SyncPtr(partials.as_mut_ptr());
        crate::epool::run_caller_first_chunks(n_chunks, &|hi| {
            let start = hi * chunk_len;
            let (a_chunk, s_chunk) =
                crate::field::f128_slice::round0_factorized_eq(&f[start..start + chunk_len], eq_lo);
            let hi_weight = eq_hi[hi];
            // SAFETY: the drain runs each `hi` exactly once, so each partial
            // slot has one writer, published before the merge reads it.
            unsafe {
                partials_base.ptr().add(hi).write((a_chunk * hi_weight, s_chunk * hi_weight));
            }
        });
        merge_chunk_partials(&partials)
    } else {
        f.par_chunks(2 * eq_lo.len())
            .zip(eq_hi.par_iter())
            .map(|(f_chunk, &hi_weight)| {
                let (a_chunk, s_chunk) =
                    crate::field::f128_slice::round0_factorized_eq(f_chunk, eq_lo);
                (a_chunk * hi_weight, s_chunk * hi_weight)
            })
            .reduce(
                || (F128::ZERO, F128::ZERO),
                |(a_0, s_0), (a_1, s_1)| (a_0 + a_1, s_0 + s_1),
            )
    };

    (
        SumcheckMessage {
            u_0: (F128::ONE + z_0) * a,
            u_2: s,
        },
        a + z_0 * s,
    )
}

/// Partially evaluate `evals` at LSB variable = `r`, in place. Halves length.
/// Parallel for large arrays. Test oracle for the fused fold below; the
/// production path uses `fold_and_msg_lsb_into` instead.
#[cfg(test)]
fn partial_eval_lsb_one(evals: &mut Vec<F128>, r: F128) {
    use rayon::prelude::*;
    let n = evals.len();
    debug_assert!(n.is_power_of_two() && n >= 2);
    let half = n / 2;
    let one_plus_r = F128::ONE + r;

    const PAR_THRESHOLD: usize = 4096;
    if half < PAR_THRESHOLD {
        for j in 0..half {
            let v0 = evals[2 * j];
            let v1 = evals[2 * j + 1];
            evals[j] = v0 * one_plus_r + v1 * r;
        }
        evals.truncate(half);
        return;
    }

    // Parallel: produce a fresh halved Vec then swap in. Doing it in-place with
    // par_iter on overlapping indices is dicey; allocate the halved output and
    // swap (cheap vs the fold itself).
    let folded: Vec<F128> = (0..half)
        .into_par_iter()
        .with_min_len(PAR_THRESHOLD / 4)
        .map(|j| evals[2 * j] * one_plus_r + evals[2 * j + 1] * r)
        .collect();
    *evals = folded;
}

/// Route the Ligerito per-round fold/message passes through the shared P+E
/// hetero chunk queue when the round is wide enough to amortize the kickoff.
/// The mid-size rounds (the largest ones drain through the epool combine and
/// the stateful big-round queues) previously ran main-pool-only while the
/// four E-cores idled between the round-5 materializer and the recursive
/// commits. Chunk geometry, per-chunk kernels, and the XOR message merge are
/// unchanged, so output bytes are identical; only which pool claims a chunk
/// differs. Compile-time default per the cleared ranked environment;
/// `FLOCK_NO_LIG_FOLD_HETERO=1` (exactly `"1"`) restores the incumbent
/// rayon-only passes as the same-binary A/B control.
fn lig_fold_hetero_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("FLOCK_NO_LIG_FOLD_HETERO").is_ok_and(|v| v == "1"))
}

/// Caller-first main-pool fold passes (`FLOCK_NO_LIG_FOLD_CF`, any value,
/// restores the rayon `par_chunks` reductions). Ported from accepted
/// submission c1fbbc9e (ercumentyildirim). The fold/message passes that stay
/// on the main pool (below the hetero floor: the mid recursive rounds, a few
/// chunks each) and the split-OOD round message run through
/// [`crate::epool::run_caller_first_chunks`]: the calling thread starts on
/// chunk 0 at once and never parks on a pool latch. Same chunk grid, same
/// per-chunk kernel and base; each chunk writes its own outputs and its own
/// partial slot, and the partials are XOR-merged (order-free in GF(2^128)),
/// so bytes are identical. Read once per process.
fn lig_fold_caller_first_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_LIG_FOLD_CF").is_none())
}

/// XOR-merge per-chunk `(u_0, u_2)` partials in chunk-index order.
#[inline]
fn merge_chunk_partials(partials: &[(F128, F128)]) -> (F128, F128) {
    partials
        .iter()
        .fold((F128::ZERO, F128::ZERO), |(a0, a2), &(c0, c2)| (a0 + c0, a2 + c2))
}

/// Same contract for the dense recursive-commit basis induction sweep:
/// `FLOCK_NO_LIG_INDUCE_HETERO=1` (exactly `"1"`) restores the incumbent
/// main-pool-only per-worker query split.
fn lig_induce_hetero_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("FLOCK_OFF_LIG_INDUCE_HETERO").is_ok_and(|v| v == "1"))
}

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
fn small_fold_neon_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_OFF_SMALL_FOLD_NEON").is_none())
}

/// Fused fold + next-round message in a SINGLE parallel pass.
///
/// Replaces the three separate passes a sumcheck fold otherwise needs
/// (`partial_eval_lsb_one(f)` + `partial_eval_lsb_one(b)` + `round_msg_lsb`):
/// each chunk folds its slice of `f` and `b` at `r` (LSB variable) AND
/// accumulates that slice's `(u_0, u_2)` contribution to the message for the
/// *next* round — over the freshly-folded values, computed while they are
/// still in registers. One fork-join instead of three, and ~⅓ less memory
/// traffic (the folded arrays are not re-read to build the message).
///
/// Computes `next_msg = round_msg_lsb(folded_f, folded_b)`, bit-identical to
/// the unfused sequence.
///
/// Writes into caller-provided buffers (each must have capacity >=
/// `f.len() / 2`; length is set to `f.len() / 2`). Lets [`SumcheckProver`]
/// ping-pong between two persistent buffer pairs instead of allocating,
/// faulting, and unmapping a fresh pair every round.
fn fold_and_msg_lsb_into(
    f: &[F128],
    b: &[F128],
    r: F128,
    nf: &mut Vec<F128>,
    nb: &mut Vec<F128>,
) -> SumcheckMessage {
    fold_and_msg_lsb_into_arm(f, b, r, nf, nb, lig_fold_caller_first_enabled())
}

/// [`fold_and_msg_lsb_into`] with the caller-first arm explicit (`false` =
/// the rayon reduction), so tests can compare both.
fn fold_and_msg_lsb_into_arm(
    f: &[F128],
    b: &[F128],
    r: F128,
    nf: &mut Vec<F128>,
    nb: &mut Vec<F128>,
    caller_first: bool,
) -> SumcheckMessage {
    use rayon::prelude::*;
    let n = f.len();
    debug_assert!(n.is_power_of_two() && n >= 2);
    debug_assert_eq!(b.len(), n);
    let half = n / 2;
    debug_assert!(nf.capacity() >= half && nb.capacity() >= half);
    // SAFETY: capacities were checked above; F128: Copy (no Drop), so
    // exposing uninit/stale elements is sound to *hold* — every slot is
    // written below before anything reads it.
    unsafe {
        nf.set_len(half);
        nb.set_len(half);
    }
    let one_plus_r = F128::ONE + r;

    const PAR_THRESHOLD: usize = 4096;
    if half < PAR_THRESHOLD {
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        if half >= 2 && half.is_multiple_of(2) && small_fold_neon_enabled() {
            let (u_0, u_2) = crate::field::f128_slice::fold_two_and_msg(
                f,
                b,
                0,
                &mut nf[..half],
                &mut nb[..half],
                r,
            );
            return SumcheckMessage { u_0, u_2 };
        }
        for j in 0..half {
            nf[j] = f[2 * j] * one_plus_r + f[2 * j + 1] * r;
            nb[j] = b[2 * j] * one_plus_r + b[2 * j + 1] * r;
        }
        let mut u_0 = F128::ZERO;
        let mut u_2 = F128::ZERO;
        let mut k = 0;
        while k + 1 < half {
            let f0 = nf[k];
            let f1 = nf[k + 1];
            let b0 = nb[k];
            let b1 = nb[k + 1];
            u_0 += f0 * b0;
            u_2 += (f0 + f1) * (b0 + b1);
            k += 2;
        }
        return SumcheckMessage { u_0, u_2 };
    }

    // Parallel path: `half` is a power of two ≥ PAR_THRESHOLD and CHUNK is a
    // power of two, so every chunk has even length and starts at an even
    // global index — message pairs (2k, 2k+1) never straddle a chunk boundary.
    const CHUNK: usize = 2048;
    let chunk_body = |ci: usize, fc: &mut [F128], bc: &mut [F128]| -> (F128, F128) {
        let base = ci * CHUNK;
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        {
            return crate::field::f128_slice::fold_two_and_msg(f, b, base, fc, bc, r);
        }

        #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
        {
            let len = fc.len();
            let mut u0 = F128::ZERO;
            let mut u2 = F128::ZERO;
            // Fold this slice, then pair up the just-folded values for the msg.
            crate::field::f128_slice::fold_pairs(f, base, fc, r);
            crate::field::f128_slice::fold_pairs(b, base, bc, r);
            let mut k = 0;
            while k + 1 < len {
                let f0 = fc[k];
                let f1 = fc[k + 1];
                let b0 = bc[k];
                let b1 = bc[k + 1];
                u0 += f0 * b0;
                u2 += (f0 + f1) * (b0 + b1);
                k += 2;
            }
            (u0, u2)
        }
    };
    // Hetero queue when the round is wide enough that every chunk claim is
    // useful work: `half` is a power of two, so `half / CHUNK` chunks divide
    // the outputs exactly; each chunk owns `[ci*CHUNK, (ci+1)*CHUNK)` of both
    // outputs and one partial slot. Same chunk grid as the rayon path below,
    // so bytes are identical either way.
    let slice8 = pcs_slice8_enabled();
    if half >= 16 * CHUNK && lig_fold_hetero_enabled() && crate::epool::epool().is_some() {
        let n_chunks = half / CHUNK;
        let mut stack_partials = [(F128::ZERO, F128::ZERO); 128];
        let mut heap_partials;
        let partials: &mut [(F128, F128)] = if slice8 && n_chunks <= stack_partials.len() {
            &mut stack_partials[..n_chunks]
        } else {
            heap_partials = vec![(F128::ZERO, F128::ZERO); n_chunks];
            &mut heap_partials
        };
        let f_base = crate::epool::SyncPtr(nf.as_mut_ptr());
        let b_base = crate::epool::SyncPtr(nb.as_mut_ptr());
        let partials_base = crate::epool::SyncPtr(partials.as_mut_ptr());
        crate::epool::run_hetero_chunks(n_chunks, |ci| {
            // SAFETY: the queue claims each `ci` exactly once; the ranges and
            // the partial slot are disjoint per chunk and the two-pool join
            // publishes every write before the reduce below reads them.
            unsafe {
                let fc = core::slice::from_raw_parts_mut(f_base.ptr().add(ci * CHUNK), CHUNK);
                let bc = core::slice::from_raw_parts_mut(b_base.ptr().add(ci * CHUNK), CHUNK);
                partials_base.ptr().add(ci).write(chunk_body(ci, fc, bc));
            }
        });
        let (u_0, u_2) = merge_chunk_partials(partials);
        return SumcheckMessage { u_0, u_2 };
    }
    if caller_first {
        // The `par_chunks_mut(CHUNK)` grid below: `half / CHUNK` chunks.
        let n_chunks = half / CHUNK;
        let mut stack_partials = [(F128::ZERO, F128::ZERO); 128];
        let mut heap_partials;
        let partials: &mut [(F128, F128)] = if slice8 && n_chunks <= stack_partials.len() {
            &mut stack_partials[..n_chunks]
        } else {
            heap_partials = vec![(F128::ZERO, F128::ZERO); n_chunks];
            &mut heap_partials
        };
        let f_base = crate::epool::SyncPtr(nf.as_mut_ptr());
        let b_base = crate::epool::SyncPtr(nb.as_mut_ptr());
        let partials_base = crate::epool::SyncPtr(partials.as_mut_ptr());
        crate::epool::run_caller_first_chunks(n_chunks, &|ci| {
            // SAFETY: the drain runs each `ci` exactly once; the output
            // ranges and the partial slot are disjoint per chunk, and the
            // drain publishes every write before the merge below reads them.
            unsafe {
                let fc = core::slice::from_raw_parts_mut(f_base.ptr().add(ci * CHUNK), CHUNK);
                let bc = core::slice::from_raw_parts_mut(b_base.ptr().add(ci * CHUNK), CHUNK);
                partials_base.ptr().add(ci).write(chunk_body(ci, fc, bc));
            }
        });
        let (u_0, u_2) = merge_chunk_partials(partials);
        return SumcheckMessage { u_0, u_2 };
    }
    let (u_0, u_2) = nf
        .par_chunks_mut(CHUNK)
        .zip(nb.par_chunks_mut(CHUNK))
        .enumerate()
        .map(|(ci, (fc, bc))| chunk_body(ci, fc, bc))
        .reduce(
            || (F128::ZERO, F128::ZERO),
            |(a0, a2), (c0, c2)| (a0 + c0, a2 + c2),
        );
    SumcheckMessage { u_0, u_2 }
}

/// Fold the incumbent `(f, combined_basis)` state while injecting a retained
/// split OOD equality into the freshly-folded basis before accumulating the
/// next-round message.
///
/// Each low-factor-sized output chunk reuses `eq_lo`; its complete correction
/// scale is `beta * (1 + z_0 + r) * eq_hi[h]`. Ranked L1/L2 use 2,048-output
/// chunks (128 and 16 respectively); L3 uses four 1,024-output chunks, and L4
/// uses exactly two 256-output chunks. All avoid materializing `eq(z_tail)`.
fn fold_and_msg_lsb_into_with_lazy_ood_eq(
    f: &[F128],
    b: &[F128],
    deferred_basis: Option<(&[F128], F128)>,
    r: F128,
    eq_lo: &[F128],
    eq_hi: &[F128],
    beta: F128,
    z_0: F128,
    nf: &mut Vec<F128>,
    nb: &mut Vec<F128>,
) -> SumcheckMessage {
    fold_and_msg_lsb_into_with_lazy_ood_eq_arm(
        f,
        b,
        deferred_basis,
        r,
        eq_lo,
        eq_hi,
        beta,
        z_0,
        nf,
        nb,
        lig_fold_caller_first_enabled(),
    )
}

/// [`fold_and_msg_lsb_into_with_lazy_ood_eq`] with the caller-first arm
/// explicit (`false` = the rayon reduction), so tests can compare both.
#[allow(clippy::too_many_arguments)]
fn fold_and_msg_lsb_into_with_lazy_ood_eq_arm(
    f: &[F128],
    b: &[F128],
    deferred_basis: Option<(&[F128], F128)>,
    r: F128,
    eq_lo: &[F128],
    eq_hi: &[F128],
    beta: F128,
    z_0: F128,
    nf: &mut Vec<F128>,
    nb: &mut Vec<F128>,
    caller_first: bool,
) -> SumcheckMessage {
    use rayon::prelude::*;

    assert!(eq_lo.len().is_power_of_two() && eq_lo.len() >= 2);
    assert!(eq_hi.len().is_power_of_two());
    let expected_half = eq_lo
        .len()
        .checked_mul(eq_hi.len())
        .expect("split OOD fold length overflow");
    assert_eq!(f.len(), 2 * expected_half, "split OOD fold shape changed");
    assert_eq!(b.len(), f.len(), "split OOD polynomial lengths differ");
    if let Some((deferred_basis, _)) = deferred_basis {
        assert_eq!(
            deferred_basis.len(),
            f.len(),
            "deferred ordinary basis length changed"
        );
    }
    let tail_log = expected_half.trailing_zeros() as usize;
    let low_log = eq_lo.len().trailing_zeros() as usize;
    assert!(
        low_log <= tail_log && low_log <= LAZY_OOD_EQ_SPLIT_LOW_LOG_MAX,
        "split OOD fold low factor width changed"
    );
    assert!(
        nf.capacity() >= expected_half && nb.capacity() >= expected_half,
        "split OOD spare capacity is insufficient"
    );
    // SAFETY: capacities are hard-checked above and every slot is overwritten
    // by exactly one disjoint chunk before either output is read.
    unsafe {
        nf.set_len(expected_half);
        nb.set_len(expected_half);
    }

    let gamma = beta * (F128::ONE + z_0 + r);
    let alpha_r = deferred_basis.map(|(_, alpha)| alpha * r);
    let chunk_body = |high_index: usize, f_chunk: &mut [F128], b_chunk: &mut [F128]| {
        let base = high_index * eq_lo.len();
        let chunk_scale = gamma * eq_hi[high_index];
        match deferred_basis {
            Some((deferred_basis, alpha)) => {
                crate::field::f128_slice::fold_two_and_msg_with_deferred_basis_and_scaled_local_addend(
                    f,
                    b,
                    deferred_basis,
                    eq_lo,
                    base,
                    f_chunk,
                    b_chunk,
                    r,
                    alpha,
                    alpha_r.expect("deferred basis scale product"),
                    chunk_scale,
                )
            }
            None => crate::field::f128_slice::fold_two_and_msg_with_scaled_local_basis_addend(
                f,
                b,
                eq_lo,
                base,
                f_chunk,
                b_chunk,
                r,
                chunk_scale,
            ),
        }
    };
    let chunk_w = eq_lo.len();
    let slice8 = pcs_slice8_enabled();
    if ranked_l4_factorized_serial_shape(f.len(), eq_lo.len(), eq_hi.len())
        || (slice8 && expected_half <= 4096)
    {
        let mut u_0 = F128::ZERO;
        let mut u_2 = F128::ZERO;
        for (hi, (fc, bc)) in nf
            .chunks_exact_mut(chunk_w)
            .zip(nb.chunks_exact_mut(chunk_w))
            .enumerate()
        {
            let (c0, c2) = chunk_body(hi, fc, bc);
            u_0 += c0;
            u_2 += c2;
        }
        return SumcheckMessage { u_0, u_2 };
    }

    // Hetero queue over the same per-`high_index` chunk grid (chunk width =
    // `eq_lo.len()`, one chunk per `eq_hi` entry — 128 × 2,048 at L1,
    // 16 × 2,048 at L2, and 4 × 1,024 at L3). Identical kernels and chunk
    // bases, so bytes are unchanged. The exact two-chunk L4 shape returned
    // through the serial arm above.
    if eq_hi.len() >= 16 && lig_fold_hetero_enabled() && crate::epool::epool().is_some() {
        let n_chunks = eq_hi.len();
        let mut stack_partials = [(F128::ZERO, F128::ZERO); 128];
        let mut heap_partials;
        let partials: &mut [(F128, F128)] = if slice8 && n_chunks <= stack_partials.len() {
            &mut stack_partials[..n_chunks]
        } else {
            heap_partials = vec![(F128::ZERO, F128::ZERO); n_chunks];
            &mut heap_partials
        };
        let f_base = crate::epool::SyncPtr(nf.as_mut_ptr());
        let b_base = crate::epool::SyncPtr(nb.as_mut_ptr());
        let partials_base = crate::epool::SyncPtr(partials.as_mut_ptr());
        crate::epool::run_hetero_chunks(n_chunks, |hi| {
            // SAFETY: each `hi` is claimed exactly once; output ranges and the
            // partial slot are disjoint per chunk and published by the join.
            unsafe {
                let fc = core::slice::from_raw_parts_mut(f_base.ptr().add(hi * chunk_w), chunk_w);
                let bc = core::slice::from_raw_parts_mut(b_base.ptr().add(hi * chunk_w), chunk_w);
                partials_base.ptr().add(hi).write(chunk_body(hi, fc, bc));
            }
        });
        let (u_0, u_2) = merge_chunk_partials(partials);
        return SumcheckMessage { u_0, u_2 };
    }
    if caller_first {
        // The `par_chunks_mut(chunk_w)` grid below: one chunk per `eq_hi`
        // entry (`nf.len() == chunk_w * eq_hi.len()`, checked above).
        let n_chunks = eq_hi.len();
        debug_assert_eq!(nf.len(), chunk_w * n_chunks);
        let mut stack_partials = [(F128::ZERO, F128::ZERO); 128];
        let mut heap_partials;
        let partials: &mut [(F128, F128)] = if slice8 && n_chunks <= stack_partials.len() {
            &mut stack_partials[..n_chunks]
        } else {
            heap_partials = vec![(F128::ZERO, F128::ZERO); n_chunks];
            &mut heap_partials
        };
        let f_base = crate::epool::SyncPtr(nf.as_mut_ptr());
        let b_base = crate::epool::SyncPtr(nb.as_mut_ptr());
        let partials_base = crate::epool::SyncPtr(partials.as_mut_ptr());
        crate::epool::run_caller_first_chunks(n_chunks, &|hi| {
            // SAFETY: the drain runs each `hi` exactly once; the output
            // ranges and the partial slot are disjoint per chunk, and the
            // drain publishes every write before the merge below reads them.
            unsafe {
                let fc = core::slice::from_raw_parts_mut(f_base.ptr().add(hi * chunk_w), chunk_w);
                let bc = core::slice::from_raw_parts_mut(b_base.ptr().add(hi * chunk_w), chunk_w);
                partials_base.ptr().add(hi).write(chunk_body(hi, fc, bc));
            }
        });
        let (u_0, u_2) = merge_chunk_partials(partials);
        return SumcheckMessage { u_0, u_2 };
    }
    let (u_0, u_2) = nf
        .par_chunks_mut(chunk_w)
        .zip(nb.par_chunks_mut(chunk_w))
        .enumerate()
        .map(|(high_index, (f_chunk, b_chunk))| chunk_body(high_index, f_chunk, b_chunk))
        .reduce(
            || (F128::ZERO, F128::ZERO),
            |(a_0, a_2), (b_0, b_2)| (a_0 + b_0, a_2 + b_2),
        );
    SumcheckMessage { u_0, u_2 }
}

/// Fold two consecutive sumcheck challenges in one streaming pass and emit
/// both the direct next message and the following message as six quadratic
/// coefficients. This removes the intermediate half-sized f/b state while
/// preserving the transcript's observe/sample order.
fn fold2_and_msgs_lsb(
    f: &[F128],
    b: &[F128],
    r_a: F128,
    r_b: F128,
    wf: &mut Vec<F128>,
    wb: &mut Vec<F128>,
) -> (SumcheckMessage, [F128; 6]) {
    use rayon::prelude::*;
    let n = f.len();
    debug_assert!(n.is_power_of_two() && n >= 16);
    debug_assert_eq!(b.len(), n);
    let quarter = n / 4;
    debug_assert!(wf.capacity() >= quarter && wb.capacity() >= quarter);
    // SAFETY: capacity checked; F128: Copy; every slot written before read.
    unsafe {
        wf.set_len(quarter);
        wb.set_len(quarter);
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    let oa = F128::ONE + r_a;
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    let ob = F128::ONE + r_b;

    // Per 8 input values (per poly) -> 2 outputs w[2t], w[2t+1]:
    //   v[j]    = f[2j]*oa + f[2j+1]*r_a          (first bind, in registers)
    //   w[t]    = v[2t]*ob + v[2t+1]*r_b          (second bind, written)
    // Direct message over w-pairs; lookahead over x[u] = w[2u]*oc + w[2u+1]*r_c:
    //   u0_D = sum_u x_f[2u]*x_b[2u]
    //        = sum_u (wf0*oc + wf1*rc)(wb0*oc + wb1*rc)
    //   with oc = 1 + rc:  expand in {1, rc, rc^2}:
    //     coeff of 1   : wf0*wb0
    //     coeff of rc  : wf0*(wb0+wb1) + wb0*(wf0+wf1)
    //     coeff of rc^2: (wf0+wf1)*(wb0+wb1)
    //   u2_D likewise over sums-of-adjacent-x, which reduce to the same three
    //   bilinear forms on (wf0+wf2.., wf1+wf3..) groupings handled below.
    const CHUNK: usize = 1024;
    // Fold pairs whose w outputs are past LLC size write ping-pong state not
    // read until the next fold pair's barrier; `stnp` elides the
    // write-allocate RFO reads there (same driver-decided policy as the
    // zerocheck tail's NT rounds). 2^21 F128 = 32 MiB per polynomial (both
    // polynomials together exceed LLC).
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    let nt_stores = {
        use std::sync::OnceLock;
        static NT_ENABLED: OnceLock<bool> = OnceLock::new();
        quarter >= (1usize << 21)
            && *NT_ENABLED.get_or_init(|| std::env::var_os("FLOCK_LIG_NT_LEGACY").is_none())
    };
    let chunk_body = |ci: usize, wfc: &mut [F128], wbc: &mut [F128]| -> (F128, F128, [F128; 6]) {
        {
            let base = ci * CHUNK; // output index base
            #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
            {
                let (u0, u2, c) = crate::field::f128_slice::fold2_two_and_msgs(
                    f, b, base, wfc, wbc, r_a, r_b, nt_stores,
                );
                return (u0, u2, c);
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
            {
                let len = wfc.len();
                let mut m_u0 = F128::ZERO;
                let mut m_u2 = F128::ZERO;
                let mut c = [F128::ZERO; 6];
                // process outputs in groups of 4 (one lookahead x-pair needs w[4u..4u+4])
                let mut t = 0;
                while t < len {
                    // build w[t..t+4] from f/b[8*(base+t) .. ]
                    let mut wq_f = [F128::ZERO; 4];
                    let mut wq_b = [F128::ZERO; 4];
                    for q in 0..4 {
                        let i = 2 * (base + t + q); // v-index base (2 v per w)
                        let vf0 = f[2 * i] * oa + f[2 * i + 1] * r_a;
                        let vf1 = f[2 * i + 2] * oa + f[2 * i + 3] * r_a;
                        let vb0 = b[2 * i] * oa + b[2 * i + 1] * r_a;
                        let vb1 = b[2 * i + 2] * oa + b[2 * i + 3] * r_a;
                        wq_f[q] = vf0 * ob + vf1 * r_b;
                        wq_b[q] = vb0 * ob + vb1 * r_b;
                        wfc[t + q] = wq_f[q];
                        wbc[t + q] = wq_b[q];
                    }
                    // Direct message over w-pairs (2 pairs in this group).
                    // Keep the four endpoint products live: the first pair's
                    // products are also lookahead c0/c2.
                    let s0f = wq_f[0] + wq_f[1];
                    let s0b = wq_b[0] + wq_b[1];
                    let s1f = wq_f[2] + wq_f[3];
                    let s1b = wq_b[2] + wq_b[3];
                    let p0 = wq_f[0] * wq_b[0];
                    let p1 = wq_f[2] * wq_b[2];
                    let ps0 = s0f * s0b;
                    let ps1 = s1f * s1b;
                    m_u0 += p0 + p1;
                    m_u2 += ps0 + ps1;
                    // lookahead: x0 = w0*oc + w1*rc, x1 = w2*oc + w3*rc (one x-pair)
                    // u0_D += x0_f * x0_b  -> bilinear in (w0,w1)
                    c[0] += p0;
                    // Karatsuba cross: w0*s0b + w0b*s0f =
                    // w1*w1b + p0 + ps0. Reuses both endpoint products.
                    c[1] += wq_f[1] * wq_b[1] + p0 + ps0;
                    c[2] += ps0;
                    // u2_D += (x0+x1)_f * (x0+x1)_b ; x0+x1 = (w0+w2)*oc + (w1+w3)*rc
                    let e_f = wq_f[0] + wq_f[2];
                    let o_f = wq_f[1] + wq_f[3];
                    let e_b = wq_b[0] + wq_b[2];
                    let o_b = wq_b[1] + wq_b[3];
                    let se_f = e_f + o_f;
                    let se_b = e_b + o_b;
                    let pe = e_f * e_b;
                    let pse = se_f * se_b;
                    // Here the complementary endpoint is the odd aggregate.
                    let po = o_f * o_b;
                    c[3] += pe;
                    c[4] += po + pe + pse;
                    c[5] += pse;
                    t += 4;
                }
                (m_u0, m_u2, c)
            }
        }
    };
    let merge = |(a0, a2, ac): (F128, F128, [F128; 6]), (b0, b2, bc): (F128, F128, [F128; 6])| {
        let mut c = ac;
        for (x, y) in c.iter_mut().zip(bc.iter()) {
            *x += *y;
        }
        (a0 + b0, a2 + b2, c)
    };
    // Hetero queue over the identical chunk grid: same bases, same kernel,
    // XOR-merged partials — bytes unchanged, only chunk ownership differs.
    let acc =
        if quarter >= 32 * CHUNK && lig_fold_hetero_enabled() && crate::epool::epool().is_some() {
            let n_chunks = quarter / CHUNK;
            let mut partials = vec![(F128::ZERO, F128::ZERO, [F128::ZERO; 6]); n_chunks];
            let f_base = crate::epool::SyncPtr(wf.as_mut_ptr());
            let b_base = crate::epool::SyncPtr(wb.as_mut_ptr());
            let partials_base = crate::epool::SyncPtr(partials.as_mut_ptr());
            crate::epool::run_hetero_chunks(n_chunks, |ci| {
                // SAFETY: each `ci` claimed exactly once; disjoint output ranges
                // and partial slot per chunk, published by the two-pool join.
                unsafe {
                    let wfc = core::slice::from_raw_parts_mut(f_base.ptr().add(ci * CHUNK), CHUNK);
                    let wbc = core::slice::from_raw_parts_mut(b_base.ptr().add(ci * CHUNK), CHUNK);
                    partials_base.ptr().add(ci).write(chunk_body(ci, wfc, wbc));
                }
            });
            partials
                .into_iter()
                .fold((F128::ZERO, F128::ZERO, [F128::ZERO; 6]), merge)
        } else {
            wf.par_chunks_mut(CHUNK)
                .zip(wb.par_chunks_mut(CHUNK))
                .enumerate()
                .map(|(ci, (wfc, wbc))| chunk_body(ci, wfc, wbc))
                .reduce(|| (F128::ZERO, F128::ZERO, [F128::ZERO; 6]), merge)
        };
    (
        SumcheckMessage {
            u_0: acc.0,
            u_2: acc.1,
        },
        acc.2,
    )
}

/// Final initial-lane pair: bind two challenges and emit only the direct next
/// message. The ordinary lookahead would describe a round beyond
/// `initial_k`, so computing it cannot affect the transcript or folded state.
fn fold2_and_msg_lsb(
    f: &[F128],
    b: &[F128],
    r_a: F128,
    r_b: F128,
    wf: &mut Vec<F128>,
    wb: &mut Vec<F128>,
) -> SumcheckMessage {
    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
    {
        // The ranked production path is AArch64. Keep other targets simple
        // and byte-identical by using the portable full oracle and discarding
        // only its unobserved lookahead.
        return fold2_and_msgs_lsb(f, b, r_a, r_b, wf, wb).0;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    {
        use rayon::prelude::*;

        let n = f.len();
        debug_assert!(n.is_power_of_two() && n >= 16);
        debug_assert_eq!(b.len(), n);
        let quarter = n / 4;
        debug_assert!(wf.capacity() >= quarter && wb.capacity() >= quarter);
        // SAFETY: capacity checked; every slot is initialized by its unique
        // parallel chunk before the reduction returns.
        unsafe {
            wf.set_len(quarter);
            wb.set_len(quarter);
        }

        const CHUNK: usize = 1024;
        let nt_stores = {
            use std::sync::OnceLock;
            static NT_ENABLED: OnceLock<bool> = OnceLock::new();
            quarter >= (1usize << 21)
                && *NT_ENABLED.get_or_init(|| std::env::var_os("FLOCK_LIG_NT_LEGACY").is_none())
        };
        let chunk_body = |chunk: usize, f_out: &mut [F128], b_out: &mut [F128]| {
            crate::field::f128_slice::fold2_two_and_msg(
                f,
                b,
                chunk * CHUNK,
                f_out,
                b_out,
                r_a,
                r_b,
                nt_stores,
            )
        };
        // Hetero queue over the identical chunk grid — bytes unchanged.
        if quarter >= 16 * CHUNK && lig_fold_hetero_enabled() && crate::epool::epool().is_some() {
            let n_chunks = quarter / CHUNK;
            let mut partials = vec![(F128::ZERO, F128::ZERO); n_chunks];
            let f_base = crate::epool::SyncPtr(wf.as_mut_ptr());
            let b_base = crate::epool::SyncPtr(wb.as_mut_ptr());
            let partials_base = crate::epool::SyncPtr(partials.as_mut_ptr());
            crate::epool::run_hetero_chunks(n_chunks, |ci| {
                // SAFETY: each `ci` claimed exactly once; disjoint output
                // ranges and partial slot, published by the two-pool join.
                unsafe {
                    let fc = core::slice::from_raw_parts_mut(f_base.ptr().add(ci * CHUNK), CHUNK);
                    let bc = core::slice::from_raw_parts_mut(b_base.ptr().add(ci * CHUNK), CHUNK);
                    partials_base.ptr().add(ci).write(chunk_body(ci, fc, bc));
                }
            });
            let (u_0, u_2) = partials
                .into_iter()
                .fold((F128::ZERO, F128::ZERO), |(a0, a2), (b0, b2)| {
                    (a0 + b0, a2 + b2)
                });
            return SumcheckMessage { u_0, u_2 };
        }
        let (u_0, u_2) = wf
            .par_chunks_mut(CHUNK)
            .zip(wb.par_chunks_mut(CHUNK))
            .enumerate()
            .map(|(chunk, (f_out, b_out))| chunk_body(chunk, f_out, b_out))
            .reduce(
                || (F128::ZERO, F128::ZERO),
                |(a0, a2), (b0, b2)| (a0 + b0, a2 + b2),
            );
        SumcheckMessage { u_0, u_2 }
    }
}

fn eval_lookahead(c: &[F128; 6], rho: F128) -> SumcheckMessage {
    let r2 = rho * rho;
    SumcheckMessage {
        u_0: c[0] + c[1] * rho + c[2] * r2,
        u_2: c[3] + c[4] * rho + c[5] * r2,
    }
}

/// Contract the two row-major quadratic coefficient tensors in place. An
/// ascending pass is safe because output `i` precedes every later source
/// triple `3(i + 1)..3(i + 1) + 3`.
#[inline]
fn eval_quadratic_tensors_in_place(
    coefficients: &mut [F128],
    challenges: &[F128],
) -> SumcheckMessage {
    let tensor_len = 3usize.pow(challenges.len() as u32);
    debug_assert_eq!(coefficients.len(), 2 * tensor_len);
    let (u_0, u_2) = coefficients.split_at_mut(tensor_len);
    let mut active_len = tensor_len;

    for &challenge in challenges.iter().rev() {
        let next_len = active_len / 3;
        for i in 0..next_len {
            let base = 3 * i;
            let u_0_a = u_0[base];
            let u_0_b = u_0[base + 1];
            let u_0_c = u_0[base + 2];
            let u_2_a = u_2[base];
            let u_2_b = u_2[base + 1];
            let u_2_c = u_2[base + 2];
            u_0[i] = u_0_a + challenge * (u_0_b + challenge * u_0_c);
            u_2[i] = u_2_a + challenge * (u_2_b + challenge * u_2_c);
        }
        active_len = next_len;
    }

    debug_assert_eq!(active_len, 1);
    SumcheckMessage {
        u_0: u_0[0],
        u_2: u_2[0],
    }
}

#[inline]
fn eval_fold4_lookahead2(
    coefficients: &mut super::Fold4Lookahead2,
    r0: F128,
    r1: F128,
) -> SumcheckMessage {
    eval_quadratic_tensors_in_place(coefficients, &[r0, r1])
}

#[inline]
fn eval_fold4_lookahead3(
    coefficients: &mut super::Fold4Lookahead3,
    r0: F128,
    r1: F128,
    r2: F128,
) -> SumcheckMessage {
    eval_quadratic_tensors_in_place(coefficients, &[r0, r1, r2])
}

#[inline]
#[cfg(test)]
fn eval_fold8_lookahead4(
    coefficients: &mut super::Fold8Lookahead4,
    r0: F128,
    r1: F128,
    r2: F128,
    r3: F128,
) -> SumcheckMessage {
    eval_quadratic_tensors_in_place(coefficients, &[r0, r1, r2, r3])
}

#[inline]
#[cfg(test)]
fn eval_fold8_lookahead5(
    coefficients: &mut super::Fold8Lookahead5,
    r0: F128,
    r1: F128,
    r2: F128,
    r3: F128,
    r4: F128,
) -> SumcheckMessage {
    eval_quadratic_tensors_in_place(coefficients, &[r0, r1, r2, r3, r4])
}

const DIRECT_FOLD8_CLAIM_PAR_MIN_STATE_LEN: usize = 1 << 12;
const ENV_NO_DIRECT_FOLD8_CLAIM_PAR: &str = "FLOCK_NO_DIRECT_FOLD8_CLAIM_PAR";

/// Exact-`1` rollback for the early-round AB/C claim join. Every other value
/// leaves the candidate enabled, so control and candidate use the same binary.
fn direct_fold8_claim_parallel_value_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("1"))
}

fn direct_fold8_claim_parallel_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        direct_fold8_claim_parallel_value_enabled(
            std::env::var_os(ENV_NO_DIRECT_FOLD8_CLAIM_PAR).as_deref(),
        )
    })
}

#[inline]
fn select_direct_fold8_claim_parallel(
    claim_count: usize,
    min_state_len: usize,
    thread_count: usize,
    homogeneous_pool: bool,
    enabled: bool,
) -> bool {
    enabled
        && claim_count == 2
        && min_state_len >= DIRECT_FOLD8_CLAIM_PAR_MIN_STATE_LEN
        && thread_count > 1
        && homogeneous_pool
}

#[inline]
fn direct_fold8_claim_parallel_pool_is_homogeneous(thread_count: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        thread_count <= crate::perf_core_count_cached()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = thread_count;
        false
    }
}

/// Bind one retained fold8 coordinate in both factor families for one claim.
/// States are bit-major `[bit][bank]`; while at least two banks remain after
/// the fold, flattening preserves every row's pair boundaries and the ordinary
/// fold/message kernel applies unchanged.
#[inline]
fn fold_one_direct_fold8_claim_and_message(
    claim: &mut super::ring_switch::DirectFold8Factors,
    challenge: F128,
) -> (F128, F128) {
    assert_eq!(claim.a_state.len(), claim.w_state.len());
    assert_eq!(claim.a_state.len() % (1usize << super::LOG_PACKING), 0);
    let banks = claim.a_state.len() >> super::LOG_PACKING;
    assert!(banks >= 4 && banks.is_power_of_two());
    crate::field::f128_slice::fold_two_and_msg_in_place(
        &mut claim.a_state,
        &mut claim.w_state,
        challenge,
    )
}

fn fold_direct_fold8_factors_and_message_selected(
    claims: &mut [super::ring_switch::DirectFold8Factors],
    challenge: F128,
    parallel: bool,
) -> SumcheckMessage {
    if parallel {
        assert_eq!(claims.len(), 2, "parallel fold8 requires AB and C claims");
        let (ab_claims, c_claims) = claims.split_at_mut(1);
        let (ab_partial, c_partial) = rayon::join(
            || fold_one_direct_fold8_claim_and_message(&mut ab_claims[0], challenge),
            || fold_one_direct_fold8_claim_and_message(&mut c_claims[0], challenge),
        );
        return SumcheckMessage {
            u_0: ab_partial.0 + c_partial.0,
            u_2: ab_partial.1 + c_partial.1,
        };
    }

    let mut u_0 = F128::ZERO;
    let mut u_2 = F128::ZERO;
    for claim in claims {
        let partial = fold_one_direct_fold8_claim_and_message(claim, challenge);
        u_0 += partial.0;
        u_2 += partial.1;
    }
    SumcheckMessage { u_0, u_2 }
}

fn fold_direct_fold8_factors_and_message(
    claims: &mut [super::ring_switch::DirectFold8Factors],
    challenge: F128,
) -> SumcheckMessage {
    let min_state_len = claims
        .iter()
        .map(|claim| claim.a_state.len())
        .min()
        .unwrap_or(0);
    let thread_count = rayon::current_num_threads();
    let parallel = select_direct_fold8_claim_parallel(
        claims.len(),
        min_state_len,
        thread_count,
        direct_fold8_claim_parallel_pool_is_homogeneous(thread_count),
        direct_fold8_claim_parallel_enabled(),
    );
    fold_direct_fold8_factors_and_message_selected(claims, challenge, parallel)
}

/// Bind the sixth retained coordinate of `W`. At this point each bit row has
/// two banks, so the result is the 128-generator vector used by the direct
/// byte map. No witness-factor state is needed after the round-five message.
fn direct_fold8_final_generators(
    claim: &super::ring_switch::DirectFold8Factors,
    challenge: F128,
) -> [F128; 1 << super::LOG_PACKING] {
    let mut generators = [F128::ZERO; 1 << super::LOG_PACKING];
    assert_eq!(claim.w_state.len(), 2 * generators.len());
    crate::field::f128_slice::fold_pairs(&claim.w_state, 0, &mut generators, challenge);
    generators
}

/// Exact fallback for the final-pair specialization. With the opt-out set,
/// the prover computes and discards the incumbent lookahead as before.
fn fold2_final_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_LIG_FOLD2_FINAL").is_none())
}
/// Whether the fused first-claim + ordinary-basis fold4 initialization is
/// enabled for [`materialize_direct_ab_fold2`].
///
/// `FLOCK_NO_DIRECT_AB_FUSE_INIT=1` restores the frontier's
/// zero-fill → sum-claims → `+= fold4(C)` sequence in the same binary.
fn direct_ab_fuse_init_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_DIRECT_AB_FUSE_INIT").is_none())
}

/// Materialize the combined sumcheck state only after its first two folds.
/// `ordinary_basis` contains the incumbent C contribution; `claims` contains
/// the AB contribution in sufficient-stat form. Both are γ-baked. Deferred-C
/// mode instead passes `ordinary_basis` EMPTY and C as a second direct claim,
/// so there is no fold4 over a materialized basis at all.
///
/// Ranked shape has exactly one direct claim (AB). The default path therefore
/// fuses that claim's contribution with the ordinary-basis fold4 into a
/// single assignment per output slot — deleting the full L/4 zero-fill pass
/// and the subsequent read-modify-write of `b_out` that used to add fold4(C).
/// Algebra: `0 + D_0 + … + D_n + fold4(C)` becomes `D_0 + fold4(C) + D_1 + …`.
/// Exact ranked direct-AB materialization can distribute its 256 independent
/// 2 MiB blocks across the existing P/E stateful queue. Each worker retains
/// one private fold table; the queue changes only block ownership.
#[inline]
fn use_ranked_direct_ab_hetero_materialize(
    packed_len: usize,
    block_len: usize,
    claim_count: usize,
    has_ordinary: bool,
) -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
        && matches!(rayon::current_num_threads(), 2..=16)
        && super::is_ranked_direct_fold2_lookahead_shape(
            packed_len,
            block_len,
            claim_count,
            has_ordinary,
        )
        && crate::env_once_sweep!(std::env::var_os("FLOCK_NO_DIRECT_AB_HETERO_MATERIALIZE").is_none())
        && crate::epool::epool().is_some()
}

fn materialize_direct_ab_fold2(
    packed_witness: Vec<F128>,
    ordinary_basis: Vec<F128>,
    claims: &[super::ring_switch::DirectFold2Factors],
    r0: F128,
    r1: F128,
) -> (Vec<F128>, Vec<F128>, SumcheckMessage, [F128; 6]) {
    let block_len = claims
        .first()
        .expect("direct AB materialization requires a claim")
        .eq_lo
        .len();
    let helper = use_ranked_direct_ab_hetero_materialize(
        packed_witness.len(),
        block_len,
        claims.len(),
        !ordinary_basis.is_empty(),
    )
    .then(crate::epool::epool)
    .flatten();
    materialize_direct_ab_fold2_with_helper(packed_witness, ordinary_basis, claims, r0, r1, helper)
}

fn materialize_direct_ab_fold2_with_helper(
    packed_witness: Vec<F128>,
    ordinary_basis: Vec<F128>,
    claims: &[super::ring_switch::DirectFold2Factors],
    r0: F128,
    r1: F128,
    helper: Option<&rayon::ThreadPool>,
) -> (Vec<F128>, Vec<F128>, SumcheckMessage, [F128; 6]) {
    use rayon::prelude::*;

    assert!(!claims.is_empty());
    let has_ordinary = !ordinary_basis.is_empty();
    assert!(!has_ordinary || ordinary_basis.len() == packed_witness.len());
    let fold_weight = [
        (F128::ONE + r0) * (F128::ONE + r1),
        r0 * (F128::ONE + r1),
        (F128::ONE + r0) * r1,
        r0 * r1,
    ];
    let direct_tables: Vec<Vec<F128>> = claims
        .iter()
        .map(|claim| {
            super::ring_switch::build_direct_fold2_table(&claim.low_eq, &fold_weight, &claim.table)
        })
        .collect();

    let out_len = packed_witness.len() / 4;
    let block_len = claims[0].eq_lo.len();
    assert_eq!(out_len, block_len * claims[0].eq_hi.len());
    assert!(claims.iter().all(|claim| {
        claim.eq_lo.len() == block_len && claim.eq_hi.len() * block_len == out_len
    }));
    let ranked_lookahead_neon = super::is_ranked_direct_fold2_lookahead_shape(
        packed_witness.len(),
        block_len,
        claims.len(),
        has_ordinary,
    );

    let fuse_init = direct_ab_fuse_init_enabled();
    let mut folded_f = crate::scratch::take_f128(out_len);
    let mut folded_b = crate::scratch::take_f128(out_len);
    type FoldStats = ((F128, F128), [F128; 6]);
    fn empty_stats() -> FoldStats {
        ((F128::ZERO, F128::ZERO), [F128::ZERO; 6])
    }
    fn merge_stats(((x0, x2), mut xc): FoldStats, ((y0, y2), yc): FoldStats) -> FoldStats {
        for (x, y) in xc.iter_mut().zip(yc) {
            *x += y;
        }
        ((x0 + y0, x2 + y2), xc)
    }
    let fold_block =
        |scratch: &mut Vec<F128>, block: usize, b_out: &mut [F128], f_out: &mut [F128]| {
            let start = 4 * block * block_len;
            let f_in = &packed_witness[start..start + 4 * block_len];
            let b_in: &[F128] = if has_ordinary {
                &ordinary_basis[start..start + 4 * block_len]
            } else {
                &[]
            };
            let fold4 = |input: &[F128], slot: usize| {
                let a0 = input[4 * slot];
                let a1 = input[4 * slot + 1];
                let a2 = input[4 * slot + 2];
                let a3 = input[4 * slot + 3];
                let low = a0 + r0 * (a0 + a1);
                let high = a2 + r0 * (a2 + a3);
                low + r1 * (low + high)
            };

            if fuse_init {
                // First direct claim initializes; remaining claims add.
                // Fuse claim-0 with ordinary-basis fold4 so each b_out
                // slot is written once when there is a single claim
                // (the ranked AB-only shape).
                let (first_claim, rest_claims) = claims.split_first().expect("nonempty claims");
                let (first_table, rest_tables) =
                    direct_tables.split_first().expect("nonempty tables");
                super::ring_switch::compose_fold_byte_table_into(
                    first_claim.eq_hi[block],
                    first_table,
                    scratch,
                );
                if has_ordinary {
                    for slot in 0..block_len {
                        let direct =
                            super::ring_switch::fold_one_slot(first_claim.eq_lo[slot], scratch);
                        f_out[slot] = fold4(f_in, slot);
                        b_out[slot] = direct + fold4(b_in, slot);
                    }
                } else {
                    for slot in 0..block_len {
                        f_out[slot] = fold4(f_in, slot);
                        b_out[slot] =
                            super::ring_switch::fold_one_slot(first_claim.eq_lo[slot], scratch);
                    }
                }
                for (claim, direct_table) in rest_claims.iter().zip(rest_tables.iter()) {
                    super::ring_switch::compose_fold_byte_table_into(
                        claim.eq_hi[block],
                        direct_table,
                        scratch,
                    );
                    for (slot, out) in b_out.iter_mut().enumerate() {
                        *out += super::ring_switch::fold_one_slot(claim.eq_lo[slot], scratch);
                    }
                }
            } else {
                // Frontier control: zero-fill, sum all direct claims, then
                // add ordinary-basis fold4.
                b_out.fill(F128::ZERO);
                for (claim, direct_table) in claims.iter().zip(direct_tables.iter()) {
                    super::ring_switch::compose_fold_byte_table_into(
                        claim.eq_hi[block],
                        direct_table,
                        scratch,
                    );
                    for (slot, out) in b_out.iter_mut().enumerate() {
                        *out += super::ring_switch::fold_one_slot(claim.eq_lo[slot], scratch);
                    }
                }
                if has_ordinary {
                    for slot in 0..block_len {
                        f_out[slot] = fold4(f_in, slot);
                        b_out[slot] += fold4(b_in, slot);
                    }
                } else {
                    for slot in 0..block_len {
                        f_out[slot] = fold4(f_in, slot);
                    }
                }
            }
            super::round0_and_round1_lookahead_ranked(f_out, b_out, ranked_lookahead_neon)
        };
    let stats = if let Some(helper) = helper {
        let n_blocks = out_len / block_len;
        let mut partials = vec![empty_stats(); n_blocks];
        let b_base = crate::epool::SyncPtr(folded_b.as_mut_ptr());
        let f_base = crate::epool::SyncPtr(folded_f.as_mut_ptr());
        let partials_base = crate::epool::SyncPtr(partials.as_mut_ptr());
        crate::epool::run_chunks_with_helper_stateful(
            n_blocks,
            &|| vec![F128::ZERO; super::ring_switch::FOLD_TABLE_LEN],
            &|scratch, block| {
                // SAFETY: the queue claims each block exactly once. That
                // block owns disjoint folded-f/folded-b output ranges and
                // exactly one partial slot until the synchronous join.
                unsafe {
                    let b_out = core::slice::from_raw_parts_mut(
                        b_base.ptr().add(block * block_len),
                        block_len,
                    );
                    let f_out = core::slice::from_raw_parts_mut(
                        f_base.ptr().add(block * block_len),
                        block_len,
                    );
                    partials_base
                        .ptr()
                        .add(block)
                        .write(fold_block(scratch, block, b_out, f_out));
                }
            },
            Some(helper),
        );
        partials.into_iter().fold(empty_stats(), merge_stats)
    } else {
        // Preserve the frontier scheduler when the exact ranked P/E gate is
        // closed or its explicit kill switch is set.
        folded_b
            .par_chunks_mut(block_len)
            .zip(folded_f.par_chunks_mut(block_len))
            .enumerate()
            .map_init(
                || vec![F128::ZERO; super::ring_switch::FOLD_TABLE_LEN],
                |scratch, (block, (b_out, f_out))| fold_block(scratch, block, b_out, f_out),
            )
            .reduce(empty_stats, merge_stats)
    };
    crate::scratch::give_f128(packed_witness);
    crate::scratch::give_f128(ordinary_basis);
    (
        folded_f,
        folded_b,
        SumcheckMessage {
            u_0: stats.0.0,
            u_2: stats.0.1,
        },
        stats.1,
    )
}

/// Correctness-first sixteen-bank materializer. Four challenges are sampled
/// from direct product statistics before this function binds the witness and
/// combined basis in one N→N/16 pass. It emits only the ordinary message M4
/// and univariate lookahead for M5; the incumbent final fold2 cadence then
/// handles rounds four and five.
fn materialize_direct_fold4(
    packed_witness: Vec<F128>,
    ordinary_basis: Vec<F128>,
    claims: &[super::ring_switch::DirectFold4Factors],
    challenges: [F128; 4],
) -> (Vec<F128>, Vec<F128>, SumcheckMessage, [F128; 6]) {
    use rayon::prelude::*;

    assert!(!claims.is_empty());
    let has_ordinary = !ordinary_basis.is_empty();
    assert!(!has_ordinary || ordinary_basis.len() == packed_witness.len());
    assert!(packed_witness.len().is_multiple_of(16));

    let fold_weight: [F128; 16] = std::array::from_fn(|bank| {
        let mut weight = F128::ONE;
        for (bit, &challenge) in challenges.iter().enumerate() {
            weight *= if (bank >> bit) & 1 == 0 {
                F128::ONE + challenge
            } else {
                challenge
            };
        }
        weight
    });
    let direct_tables: Vec<Vec<F128>> = claims
        .iter()
        .map(|claim| {
            super::ring_switch::build_direct_fold4_table(&claim.low_eq, &fold_weight, &claim.table)
        })
        .collect();

    let out_len = packed_witness.len() / 16;
    let block_len = claims[0].eq_lo.len();
    assert!(block_len.is_multiple_of(4));
    assert_eq!(out_len, block_len * claims[0].eq_hi.len());
    assert!(claims.iter().all(|claim| {
        claim.eq_lo.len() == block_len && claim.eq_hi.len() * block_len == out_len
    }));
    let deferred_reduce = super::use_fold_deferred_reduce();

    type FoldStats = ((F128, F128), [F128; 6]);
    let empty_stats = || ((F128::ZERO, F128::ZERO), [F128::ZERO; 6]);
    let merge_stats = |((x0, x2), mut xc): FoldStats, ((y0, y2), yc): FoldStats| {
        for (out, value) in xc.iter_mut().zip(yc) {
            *out += value;
        }
        ((x0 + y0, x2 + y2), xc)
    };

    let mut folded_f = crate::scratch::take_f128(out_len);
    let mut folded_b = crate::scratch::take_f128(out_len);
    let stats = folded_b
        .par_chunks_mut(block_len)
        .zip(folded_f.par_chunks_mut(block_len))
        .enumerate()
        .map_init(
            || vec![F128::ZERO; super::ring_switch::FOLD_TABLE_LEN],
            |scratch, (block, (b_out, f_out))| {
                let start = 16 * block * block_len;
                let f_in = &packed_witness[start..start + 16 * block_len];
                let b_in: &[F128] = if has_ordinary {
                    &ordinary_basis[start..start + 16 * block_len]
                } else {
                    &[]
                };
                let fold16 = |input: &[F128], slot: usize| {
                    let base = 16 * slot;
                    if deferred_reduce {
                        return crate::field::f128_slice::fold_banked_slot::<16>(
                            &fold_weight,
                            &input[base..base + 16],
                        );
                    }
                    let mut value = F128::ZERO;
                    for bank in 0..16 {
                        value += fold_weight[bank] * input[base + bank];
                    }
                    value
                };

                let (first_claim, rest_claims) = claims.split_first().unwrap();
                let (first_table, rest_tables) = direct_tables.split_first().unwrap();
                super::ring_switch::compose_fold_byte_table_into(
                    first_claim.eq_hi[block],
                    first_table,
                    scratch,
                );
                for slot in 0..block_len {
                    f_out[slot] = fold16(f_in, slot);
                    let direct =
                        super::ring_switch::fold_one_slot(first_claim.eq_lo[slot], scratch);
                    b_out[slot] = if has_ordinary {
                        direct + fold16(b_in, slot)
                    } else {
                        direct
                    };
                }
                for (claim, table) in rest_claims.iter().zip(rest_tables.iter()) {
                    super::ring_switch::compose_fold_byte_table_into(
                        claim.eq_hi[block],
                        table,
                        scratch,
                    );
                    for (slot, out) in b_out.iter_mut().enumerate() {
                        *out += super::ring_switch::fold_one_slot(claim.eq_lo[slot], scratch);
                    }
                }
                super::round0_and_round1_lookahead_deferred(f_out, b_out)
            },
        )
        .reduce(empty_stats, merge_stats);

    crate::scratch::give_f128(packed_witness);
    crate::scratch::give_f128(ordinary_basis);
    (
        folded_f,
        folded_b,
        SumcheckMessage {
            u_0: stats.0.0,
            u_2: stats.0.1,
        },
        stats.1,
    )
}

/// Kill switch for the opening z-fold GPU arm: `FLOCK_NO_GPU_ZFOLD=1`
/// restores the incumbent CPU-only direct-fold8 materialize exactly.
const ENV_NO_GPU_ZFOLD: &str = "FLOCK_NO_GPU_ZFOLD";

/// The GPU arm folds a prefix of the witness blocks of the ranked
/// direct-fold8 materialize on the GPU (reading the commit's cached no-copy
/// view of z, writing the small folded vector) while the CPU queue steals
/// from the top; see `gpu_commit::imp::zfold`.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn zfold_gpu_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os(ENV_NO_GPU_ZFOLD).is_none() && crate::gpu_commit::gpu_commit_enabled()
    })
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn zfold_debug() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_ZF_DEBUG").is_some())
}

fn zfold_debug_any() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_ZF_DEBUG").is_some())
}

/// Kill switch for the z-fold arm's wide signalled chunks
/// (`FLOCK_NO_ZF_WIDE_CHUNK=1`, exact: the record's 8-block chunks). The GPU
/// share is encoded as one encoder per chunk with a completion signal behind
/// each, so the CPU queue can take finished GPU blocks while the GPU still
/// runs. Each boundary (encoder end, signal, next encoder, and the partly
/// idle tail of the chunk's last threadgroups) cost about 45 us of GPU time
/// here: 32 chunks of 8 blocks kept the GPU busy 4.4 ms for its ~112 blocks.
/// With 32-block chunks it is 3.2 ms and the GPU takes ~130 blocks. The
/// coarser grain costs the steal only at the meeting point: the CPU steals
/// from the top, lowering the boundary word, so the in-flight chunk ends at
/// that word and its signal follows; its blocks' CPU remainder lands later.
/// Same kernel, same blocks, same outputs; only how many blocks share a
/// signal changes. Read once.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const ENV_NO_ZF_WIDE_CHUNK: &str = "FLOCK_NO_ZF_WIDE_CHUNK";

/// Blocks per signalled z-fold chunk (see [`ENV_NO_ZF_WIDE_CHUNK`]).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn zfold_default_chunk() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        if std::env::var(ENV_NO_ZF_WIDE_CHUNK).is_ok_and(|v| v == "1") { 8 } else { 32 }
    })
}

/// Kill switch for submitting the z-fold GPU share from a main-pool worker
/// only: `FLOCK_NO_ZF_LAUNCH_MAIN=1` (any value) restores the record, where
/// the drain's first claimant submits whichever pool it belongs to. That
/// first claimant is often an efficiency-core helper lingering from the
/// previous drain (`QOS_CLASS_UTILITY`). On the M4, where the main pool and
/// the helpers oversubscribe the cores, such a helper was descheduled in the
/// middle of the submit (4.0 ms inside its 192-byte constant copy, 6.3 ms in
/// all), and the GPU folded no block of that drain (+1.7 ms). Now a helper
/// that claims first just folds its block and the first main-pool claimant
/// submits (the calling thread starts claiming at once). Same job, same
/// blocks, same outputs; only the submitting thread changes. Read once.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const ENV_NO_ZF_LAUNCH_MAIN: &str = "FLOCK_NO_ZF_LAUNCH_MAIN";

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn zfold_launch_main_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os(ENV_NO_ZF_LAUNCH_MAIN).is_none())
}

/// Diagnostic tuning knobs (unset in ranked runs).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn zfold_env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Whole-element loads in the four-slot witness fold of the direct-fold8
/// materializer (default on). `FLOCK_NO_DIRECT_FOLD8_WHOLE_LOAD=1` restores
/// the incumbent kernel. Read once per process.
fn direct_fold8_whole_load_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_DIRECT_FOLD8_WHOLE_LOAD").is_none())
}

/// Skip the witness words that the padding descriptor declares zero in the
/// four-slot witness fold of the direct-fold8 materializer (default on, only
/// with the whole-load kernel). `FLOCK_NO_DIRECT_FOLD8_ZERO_TAIL=1` restores
/// the full bank scan. Read once per process.
fn direct_fold8_zero_tail_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_DIRECT_FOLD8_ZERO_TAIL").is_none())
}

thread_local! {
    /// `(k_log, useful_bits_per_block)` of the witness being opened on this
    /// thread, while [`with_witness_padding`] is active.
    static WITNESS_PADDING: std::cell::Cell<Option<(usize, usize)>> =
        const { std::cell::Cell::new(None) };
}

/// Run `f` with the opened witness's padding descriptor visible to the
/// direct-fold8 materializer on this thread (the materializer runs on the
/// calling thread of the recursive prover). The descriptor is the one the
/// ring switch already uses to skip all-zero chunks; it is cleared again when
/// `f` returns or unwinds.
pub(crate) fn with_witness_padding<T>(
    padding: &crate::zerocheck::PaddingSpec,
    f: impl FnOnce() -> T,
) -> T {
    struct Reset(Option<(usize, usize)>);
    impl Drop for Reset {
        fn drop(&mut self) {
            WITNESS_PADDING.with(|cell| cell.set(self.0));
        }
    }
    let _reset = Reset(WITNESS_PADDING.with(|cell| {
        cell.replace(Some((padding.k_log, padding.useful_bits_per_block)))
    }));
    f()
}

/// Low-limb tail of the odd slots in the four-slot witness fold (default on,
/// with the zero tail). The ranked witness's useful prefix ends 49 bits into
/// the odd slots' bank 56, so that bank's high limb is padding zero and its
/// pair (56, 57) needs two of its eight limb products (see
/// `f128_slice::fold_banked_slots4_whole_into`).
/// `FLOCK_NO_DIRECT_FOLD8_LO_TAIL=1` (any value) runs the full pair. Read
/// once per process.
fn direct_fold8_lo_tail_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_DIRECT_FOLD8_LO_TAIL").is_none())
}

/// Whether a padding descriptor's useful prefix ends in the low limb of its
/// last word (`1..=64` useful bits there), so that word's high limb is zero.
fn direct_fold8_last_word_lo_only(padding: Option<(usize, usize)>) -> bool {
    matches!(padding, Some((_, useful_bits)) if (1..=64).contains(&(useful_bits % 128)))
}

/// Leading banks that can be nonzero in the odd 64-word slots of the packed
/// witness, from a padding descriptor: when one block of the descriptor is
/// exactly two slots (`k_log = 14`) and its useful prefix ends inside the
/// second slot, the odd slots' banks from `useful_words - 64` on are padding
/// zeros. Every other shape reports 64 (nothing known).
fn direct_fold8_odd_slot_live_banks(padding: Option<(usize, usize)>) -> usize {
    const SLOT: usize = 64;
    match padding {
        Some((k_log, useful_bits)) if k_log == super::LOG_PACKING + 7 => {
            let useful_words = useful_bits.div_ceil(1usize << super::LOG_PACKING);
            if useful_words > SLOT && useful_words < 2 * SLOT {
                useful_words - SLOT
            } else {
                SLOT
            }
        }
        _ => SLOT,
    }
}

/// Exact same-binary rollback for fusing the last direct claim's basis
/// update with the block's round-zero statistics: any value of
/// `FLOCK_NO_ROUND0_BASIS_FUSION` keeps the separate update loop followed by
/// [`super::round0_deferred`]. Same bytes either way.
#[cfg_attr(
    not(all(target_arch = "aarch64", target_feature = "aes")),
    allow(dead_code)
)]
fn round0_basis_fusion_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("FLOCK_NO_ROUND0_BASIS_FUSION").is_none());
    *ON
}

/// Add the remaining direct claims' slot folds into `b_out` and return the
/// block's round-zero partial over `(f_out, b_out)`. On the deferred-reduction
/// AArch64 path the last claim's update runs inside the round-zero streams
/// (`f128_slice::round0_add_basis`), so the completed basis is not re-read;
/// every other configuration runs the separate loops and
/// [`super::round0_deferred`]. Both write the same `b_out` and partial.
#[inline]
fn pcs_zfold_tail_split_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_PCS_ZFOLD_TAIL").is_none())
}

#[inline(always)]
fn direct_fold8_rest_claims_round0_range(
    rest_claims: &[super::ring_switch::DirectFold8Factors],
    rest_tables: &[Vec<F128>],
    block: usize,
    slot_start: usize,
    slot_end: usize,
    scratch: &mut Vec<F128>,
    b_out: &mut [F128],
    f_out: &[F128],
) -> (F128, F128) {
    assert_eq!(f_out.len(), b_out.len());
    assert_eq!(slot_end - slot_start, b_out.len());
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    if let (Some((last_claim, init_claims)), Some((last_table, init_tables))) =
        (rest_claims.split_last(), rest_tables.split_last())
        && rest_claims.len() == rest_tables.len()
        && super::use_fold_deferred_reduce()
        && round0_basis_fusion_enabled()
        && b_out.len().is_multiple_of(2)
        && slot_end <= last_claim.eq_lo.len()
    {
        for (claim, table) in init_claims.iter().zip(init_tables.iter()) {
            super::ring_switch::compose_fold_byte_table_into(claim.eq_hi[block], table, scratch);
            super::ring_switch::fold_slots_add_assign(
                &claim.eq_lo[slot_start..slot_end],
                scratch,
                b_out,
            );
        }
        super::ring_switch::compose_fold_byte_table_into(
            last_claim.eq_hi[block],
            last_table,
            scratch,
        );
        let tables: &[F128] = scratch;
        let eq_lo: &[F128] = &last_claim.eq_lo[slot_start..slot_end];
        // SAFETY: `eq_lo.len() == b_out.len()` is checked above and
        // `round0_add_basis` invokes the closure only for `slot < b_out.len()`.
        #[cfg(target_feature = "sha3")]
        if super::ring_switch::rs_dual_eor3_enabled() {
            let banks = super::ring_switch::table_bank_ptrs(tables);
            return crate::field::f128_slice::round0_add_basis(f_out, b_out, |slot| {
                let elem = unsafe { *eq_lo.get_unchecked(slot) };
                unsafe { super::ring_switch::fold_one_slot_banks(elem, &banks) }
            });
        }
        return crate::field::f128_slice::round0_add_basis(f_out, b_out, |slot| {
            let elem = unsafe { *eq_lo.get_unchecked(slot) };
            super::ring_switch::fold_one_slot(elem, tables)
        });
    }
    for (claim, table) in rest_claims.iter().zip(rest_tables.iter()) {
        super::ring_switch::compose_fold_byte_table_into(claim.eq_hi[block], table, scratch);
        super::ring_switch::fold_slots_add_assign(
            &claim.eq_lo[slot_start..slot_end],
            scratch,
            b_out,
        );
    }
    super::round0_deferred(f_out, b_out)
}

#[inline(always)]
fn direct_fold8_rest_claims_round0(
    rest_claims: &[super::ring_switch::DirectFold8Factors],
    rest_tables: &[Vec<F128>],
    block: usize,
    scratch: &mut Vec<F128>,
    b_out: &mut [F128],
    f_out: &[F128],
) -> (F128, F128) {
    direct_fold8_rest_claims_round0_range(
        rest_claims,
        rest_tables,
        block,
        0,
        b_out.len(),
        scratch,
        b_out,
        f_out,
    )
}

/// Sixty-four-bank materializer. Six challenges are sampled from the direct
/// factor state before this function binds the witness and combined basis in
/// one N→N/64 pass. It emits M6 — the round message of the folded
/// 2^19 state — fused into the same pass; no lookahead follows because the
/// initial cadence is exhausted (the fold2 pair of the fold4 route never
/// runs and the 2^21/2^20 states never exist).
fn materialize_direct_fold8(
    packed_witness: Vec<F128>,
    ordinary_basis: Vec<F128>,
    claims: &[super::ring_switch::DirectFold8Factors],
    challenges: [F128; 6],
) -> (Vec<F128>, Vec<F128>, SumcheckMessage) {
    use rayon::prelude::*;

    assert!(!claims.is_empty());
    let has_ordinary = !ordinary_basis.is_empty();
    assert!(!has_ordinary || ordinary_basis.len() == packed_witness.len());
    assert!(packed_witness.len().is_multiple_of(64));

    let zf_t0 = std::time::Instant::now();
    // GPU share of the witness fold (ranked hetero shape only, no ordinary
    // basis). It is launched by the first drain worker to claim a block, so
    // the Metal encode/commit overlaps the other workers' CPU steals instead
    // of delaying the drain.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let zf_want = zfold_gpu_enabled()
        && super::use_open_mat_hetero(
            packed_witness.len(),
            claims[0].eq_lo.len(),
            claims.len(),
            has_ordinary,
        );

    let fold_weight: [F128; 64] = std::array::from_fn(|bank| {
        let mut weight = F128::ONE;
        for (bit, &challenge) in challenges.iter().enumerate() {
            weight *= if (bank >> bit) & 1 == 0 {
                F128::ONE + challenge
            } else {
                challenge
            };
        }
        weight
    });
    let direct_tables: Vec<Vec<F128>> = claims
        .iter()
        .map(|claim| {
            let generators = direct_fold8_final_generators(claim, challenges[5]);
            super::ring_switch::build_direct_fold8_table_from_generators(&generators)
        })
        .collect();

    let out_len = packed_witness.len() / 64;
    let block_len = claims[0].eq_lo.len();
    assert!(block_len.is_multiple_of(4));
    assert_eq!(out_len, block_len * claims[0].eq_hi.len());
    assert!(claims.iter().all(|claim| {
        claim.eq_lo.len() == block_len && claim.eq_hi.len() * block_len == out_len
    }));
    let deferred_reduce = super::use_fold_deferred_reduce();
    // On Apple AArch64, adjacent slots share the same 64 fold weights. Keep
    // their product sums independent while loading each weight only once.
    // The rollback retains the incumbent two single-slot calls for A/B.
    let pair_fold64 = deferred_reduce
        && cfg!(all(target_arch = "aarch64", target_feature = "aes"))
        && direct_fold8_pair_env_clear();
    let quad_fold64 = pair_fold64 && direct_fold8_quad_env_clear();
    // Whole-element loads in the four-slot fold (same products, same sums;
    // see `f128_slice::fold_banked_slots4_whole_into`). The rollback runs
    // the incumbent block body.
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    let prep_weight = {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ON.get_or_init(|| std::env::var_os("FLOCK_NO_PREP_FOLD_WEIGHT").is_none());
        enabled.then(|| crate::field::f128_slice::prepare_fold_weight_64(&fold_weight))
    };
    let whole_fold64 = quad_fold64 && direct_fold8_whole_load_enabled();
    // Odd slots are the second halves of the padding descriptor's blocks:
    // every block starts on a 128-word boundary (`64 * block * block_len`
    // with an even `block_len`) and the four-slot loop starts on even slots.
    // Only the ranked padding (57 live banks) has a compiled block form;
    // any other value runs the full bank scan.
    let odd_slot_live = if whole_fold64 && direct_fold8_zero_tail_enabled() && block_len.is_multiple_of(4) {
        direct_fold8_odd_slot_live_banks(WITNESS_PADDING.with(|cell| cell.get()))
    } else {
        64
    };
    // The odd slots' last live bank (56 at 57 live banks) has a zero high
    // limb when the useful prefix ends in a word's low limb.
    let odd_slot_lo_tail = odd_slot_live == 57
        && direct_fold8_lo_tail_enabled()
        && direct_fold8_last_word_lo_only(WITNESS_PADDING.with(|cell| cell.get()));

    // One shared per-block body for both drains below, so the scheduling
    // choice cannot drift from the value computation. For block `i` it fully
    // rewrites `f_out`/`b_out` (each slot written before any read) from the
    // disjoint witness stripe `[64·i·B, 64·(i+1)·B)` and returns the block's
    // round-0 partial. Which worker (or pool) runs a block cannot change a
    // single bit of it.
    //
    // The body is instantiated once per four-slot kernel form (`$whole` and
    // `$odd_live` are literals), so the rollback form is the incumbent
    // closure, token for token, and each form is compiled without the
    // others' code and with its bank split as a constant.
    macro_rules! fold8_block_body {
        ($whole:literal, $odd_live:literal) => {
    |scratch: &mut Vec<F128>,
                       block: usize,
                       b_out: &mut [F128],
                       f_out: &mut [F128]|
     -> (F128, F128) {
        let start = 64 * block * block_len;
        let f_in = &packed_witness[start..start + 64 * block_len];
        let b_in: &[F128] = if has_ordinary {
            &ordinary_basis[start..start + 64 * block_len]
        } else {
            &[]
        };
        let fold64 = |input: &[F128], slot: usize| {
            let base = 64 * slot;
            if deferred_reduce {
                return crate::field::f128_slice::fold_banked_slot::<64>(
                    &fold_weight,
                    &input[base..base + 64],
                );
            }
            let mut value = F128::ZERO;
            for bank in 0..64 {
                value += fold_weight[bank] * input[base + bank];
            }
            value
        };

        let (first_claim, rest_claims) = claims.split_first().unwrap();
        let (first_table, rest_tables) = direct_tables.split_first().unwrap();
        let mut slot = 0usize;
        if quad_fold64 && !has_ordinary {
            // Decouple witness folding (`f_in` streaming) from the 64 KiB
            // composed byte-table lookups (`b_out`) so streaming `f_in` never
            // evicts `scratch` from L1D (especially on 64 KiB E-cores).
            #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
            if $whole && pcs_slice3_enabled() {
                if let Some(ref pw) = prep_weight {
                    let aligned = block_len & !3;
                    if aligned >= 4 {
                        if $odd_live == 57 && odd_slot_lo_tail {
                            crate::field::f128_slice::fold_banked_slots4_prep64_into::<57, true>(
                                pw,
                                &f_in[..64 * aligned],
                                &mut f_out[..aligned],
                            );
                        } else {
                            crate::field::f128_slice::fold_banked_slots4_prep64_into::<$odd_live, false>(
                                pw,
                                &f_in[..64 * aligned],
                                &mut f_out[..aligned],
                            );
                        }
                        slot = aligned;
                    }
                }
            }
            while slot + 3 < block_len {
                let base = 64 * slot;
                if $whole {
                    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
                    if let Some(ref pw) = prep_weight {
                        if $odd_live == 57 && odd_slot_lo_tail {
                            crate::field::f128_slice::fold_banked_slots4_prep64_into::<57, true>(
                                pw,
                                &f_in[base..base + 256],
                                &mut f_out[slot..slot + 4],
                            );
                        } else {
                            crate::field::f128_slice::fold_banked_slots4_prep64_into::<$odd_live, false>(
                                pw,
                                &f_in[base..base + 256],
                                &mut f_out[slot..slot + 4],
                            );
                        }
                    } else {
                        crate::field::f128_slice::fold_banked_slots4_whole_into::<64>(
                            &fold_weight,
                            &f_in[base..base + 256],
                            &mut f_out[slot..slot + 4],
                            $odd_live,
                            $odd_live == 57 && odd_slot_lo_tail,
                        );
                    }
                    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
                    crate::field::f128_slice::fold_banked_slots4_whole_into::<64>(
                        &fold_weight,
                        &f_in[base..base + 256],
                        &mut f_out[slot..slot + 4],
                        $odd_live,
                        $odd_live == 57 && odd_slot_lo_tail,
                    );
                } else {
                    let folded_f = crate::field::f128_slice::fold_banked_slots4::<64>(
                        &fold_weight,
                        &f_in[base..base + 256],
                    );
                    f_out[slot] = folded_f[0];
                    f_out[slot + 1] = folded_f[1];
                    f_out[slot + 2] = folded_f[2];
                    f_out[slot + 3] = folded_f[3];
                }
                slot += 4;
            }
            while slot < block_len {
                f_out[slot] = fold64(f_in, slot);
                slot += 1;
            }
            super::ring_switch::compose_fold_byte_table_into(
                first_claim.eq_hi[block],
                first_table,
                scratch,
            );
            super::ring_switch::fold_slots_assign(&first_claim.eq_lo, scratch, b_out);
            return direct_fold8_rest_claims_round0(rest_claims, rest_tables, block, scratch, b_out, f_out);
        }
        super::ring_switch::compose_fold_byte_table_into(
            first_claim.eq_hi[block],
            first_table,
            scratch,
        );
        if quad_fold64 {
            while slot + 3 < block_len {
                let base = 64 * slot;
                if $whole {
                    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
                    if let Some(ref pw) = prep_weight {
                        if $odd_live == 57 && odd_slot_lo_tail {
                            crate::field::f128_slice::fold_banked_slots4_prep64_into::<57, true>(
                                pw,
                                &f_in[base..base + 256],
                                &mut f_out[slot..slot + 4],
                            );
                        } else {
                            crate::field::f128_slice::fold_banked_slots4_prep64_into::<$odd_live, false>(
                                pw,
                                &f_in[base..base + 256],
                                &mut f_out[slot..slot + 4],
                            );
                        }
                    } else {
                        crate::field::f128_slice::fold_banked_slots4_whole_into::<64>(
                            &fold_weight,
                            &f_in[base..base + 256],
                            &mut f_out[slot..slot + 4],
                            $odd_live,
                            $odd_live == 57 && odd_slot_lo_tail,
                        );
                    }
                    #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
                    crate::field::f128_slice::fold_banked_slots4_whole_into::<64>(
                        &fold_weight,
                        &f_in[base..base + 256],
                        &mut f_out[slot..slot + 4],
                        $odd_live,
                        $odd_live == 57 && odd_slot_lo_tail,
                    );
                } else {
                    let folded_f = crate::field::f128_slice::fold_banked_slots4::<64>(
                        &fold_weight,
                        &f_in[base..base + 256],
                    );
                    f_out[slot] = folded_f[0];
                    f_out[slot + 1] = folded_f[1];
                    f_out[slot + 2] = folded_f[2];
                    f_out[slot + 3] = folded_f[3];
                }

                let direct0 = super::ring_switch::fold_one_slot(first_claim.eq_lo[slot], scratch);
                let direct1 =
                    super::ring_switch::fold_one_slot(first_claim.eq_lo[slot + 1], scratch);
                let direct2 =
                    super::ring_switch::fold_one_slot(first_claim.eq_lo[slot + 2], scratch);
                let direct3 =
                    super::ring_switch::fold_one_slot(first_claim.eq_lo[slot + 3], scratch);
                if has_ordinary {
                    let folded_b = crate::field::f128_slice::fold_banked_slots4::<64>(
                        &fold_weight,
                        &b_in[base..base + 256],
                    );
                    b_out[slot] = direct0 + folded_b[0];
                    b_out[slot + 1] = direct1 + folded_b[1];
                    b_out[slot + 2] = direct2 + folded_b[2];
                    b_out[slot + 3] = direct3 + folded_b[3];
                } else {
                    b_out[slot] = direct0;
                    b_out[slot + 1] = direct1;
                    b_out[slot + 2] = direct2;
                    b_out[slot + 3] = direct3;
                }
                slot += 4;
            }
        }
        if pair_fold64 {
            while slot + 1 < block_len {
                let base = 64 * slot;
                let folded_f = crate::field::f128_slice::fold_banked_slots2::<64>(
                    &fold_weight,
                    &f_in[base..base + 128],
                );
                f_out[slot] = folded_f[0];
                f_out[slot + 1] = folded_f[1];

                let direct0 = super::ring_switch::fold_one_slot(first_claim.eq_lo[slot], scratch);
                let direct1 =
                    super::ring_switch::fold_one_slot(first_claim.eq_lo[slot + 1], scratch);
                if has_ordinary {
                    let folded_b = crate::field::f128_slice::fold_banked_slots2::<64>(
                        &fold_weight,
                        &b_in[base..base + 128],
                    );
                    b_out[slot] = direct0 + folded_b[0];
                    b_out[slot + 1] = direct1 + folded_b[1];
                } else {
                    b_out[slot] = direct0;
                    b_out[slot + 1] = direct1;
                }
                slot += 2;
            }
        }
        while slot < block_len {
            f_out[slot] = fold64(f_in, slot);
            let direct = super::ring_switch::fold_one_slot(first_claim.eq_lo[slot], scratch);
            b_out[slot] = if has_ordinary {
                direct + fold64(b_in, slot)
            } else {
                direct
            };
            slot += 1;
        }
        direct_fold8_rest_claims_round0(rest_claims, rest_tables, block, scratch, b_out, f_out)
    }
        };
    }
    let fold8_block_incumbent = fold8_block_body!(false, 64);
    let fold8_block_whole = fold8_block_body!(true, 64);
    let fold8_block_whole_tail = fold8_block_body!(true, 57);
    let fold8_block = |scratch: &mut Vec<F128>,
                       block: usize,
                       b_out: &mut [F128],
                       f_out: &mut [F128]|
     -> (F128, F128) {
        if whole_fold64 && odd_slot_live == 57 {
            fold8_block_whole_tail(scratch, block, b_out, f_out)
        } else if whole_fold64 {
            fold8_block_whole(scratch, block, b_out, f_out)
        } else {
            fold8_block_incumbent(scratch, block, b_out, f_out)
        }
    };
    // Opening z rebuild (`super::ENV_NO_OPEN_Z_REBUILD`): with a producer
    // registered for this buffer, a CPU-folded block gets its z rows quad by
    // quad from the producer into the worker's 512-element scratch and
    // folds them from there. Only the whole-load four-slot form without an
    // ordinary basis has a rebuild body; it is that form's block body with
    // `f_in` read from the scratch: the same kernel calls on the same words
    // in the same order (one 128-word row = two slots, one quad = eight).
    let z_rebuild = if super::open_z_rebuild_enabled()
        && whole_fold64
        && !has_ordinary
        && block_len.is_multiple_of(8)
        && packed_witness.len().is_multiple_of(512)
    {
        super::open_z_rebuild_take(&packed_witness).filter(|r| r.n_quads() * 512 == packed_witness.len())
    } else {
        None
    };
    let z_rebuild_p_only = z_rebuild.is_some() && super::open_z_rebuild_p_only();
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    #[inline]
    fn w6_soa_il_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("FLOCK_NO_W6_SOA_IL").is_none())
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
    let prep_weight_soa = if z_rebuild.as_ref().is_some_and(|r| r.has_soa())
        && super::open_z_soa_enabled()
        && prep_weight.is_some()
        && odd_slot_live == 57
    {
        Some(crate::field::f128_slice::prepare_fold_weight_64_soa(&fold_weight))
    } else {
        None
    };
    let zr_blocks = std::sync::atomic::AtomicUsize::new(0);
    let zr_helper_blocks = std::sync::atomic::AtomicUsize::new(0);
    let fold8_block_rebuilt = |zr: &super::OpenZRebuild,
                               scratch: &mut Vec<F128>,
                               zs: &mut Vec<F128>,
                               block: usize,
                               b_out: &mut [F128],
                               f_out: &mut [F128]|
     -> (F128, F128) {
        debug_assert!(!has_ordinary && whole_fold64 && zs.len() >= 512);
        let (first_claim, rest_claims) = claims.split_first().unwrap();
        let (first_table, rest_tables) = direct_tables.split_first().unwrap();
        let q0 = block * block_len / 8;
        let mut slot = 0usize;
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        if let Some(ref pw_soa) = prep_weight_soa {
            let soa_il = w6_soa_il_enabled();
            if soa_il && odd_slot_lo_tail {
                while slot < block_len {
                    unsafe { zr.produce_quad_soa(q0 + slot / 8, zs.as_mut_ptr()) };
                    crate::field::f128_slice::fold_banked_slots8_soa_il_prep64_into::<57, true>(
                        pw_soa,
                        &zs[..512],
                        &mut f_out[slot..slot + 8],
                    );
                    slot += 8;
                }
            } else if soa_il {
                while slot < block_len {
                    unsafe { zr.produce_quad_soa(q0 + slot / 8, zs.as_mut_ptr()) };
                    crate::field::f128_slice::fold_banked_slots8_soa_il_prep64_into::<57, false>(
                        pw_soa,
                        &zs[..512],
                        &mut f_out[slot..slot + 8],
                    );
                    slot += 8;
                }
            } else if odd_slot_lo_tail {
                while slot < block_len {
                    unsafe { zr.produce_quad_soa(q0 + slot / 8, zs.as_mut_ptr()) };
                    crate::field::f128_slice::fold_banked_slots8_soa_prep64_into::<57, true>(
                        pw_soa,
                        &zs[..512],
                        &mut f_out[slot..slot + 8],
                    );
                    slot += 8;
                }
            } else {
                while slot < block_len {
                    unsafe { zr.produce_quad_soa(q0 + slot / 8, zs.as_mut_ptr()) };
                    crate::field::f128_slice::fold_banked_slots8_soa_prep64_into::<57, false>(
                        pw_soa,
                        &zs[..512],
                        &mut f_out[slot..slot + 8],
                    );
                    slot += 8;
                }
            }
            super::ring_switch::compose_fold_byte_table_into(
                first_claim.eq_hi[block],
                first_table,
                scratch,
            );
            super::ring_switch::fold_slots_assign(&first_claim.eq_lo, scratch, b_out);
            return direct_fold8_rest_claims_round0(rest_claims, rest_tables, block, scratch, b_out, f_out);
        } else if pcs_slice3_enabled() {
            if let Some(ref pw) = prep_weight {
                while slot < block_len {
                    // SAFETY: `zs` holds 512 elements (1 quad = 8 slots, 8 KiB L1D-hot).
                    unsafe { zr.produce_quad(q0 + slot / 8, zs.as_mut_ptr()) };
                    if odd_slot_live == 57 && odd_slot_lo_tail {
                        crate::field::f128_slice::fold_banked_slots4_prep64_into::<57, true>(
                            pw,
                            &zs[..512],
                            &mut f_out[slot..slot + 8],
                        );
                    } else if odd_slot_live == 57 {
                        crate::field::f128_slice::fold_banked_slots4_prep64_into::<57, false>(
                            pw,
                            &zs[..512],
                            &mut f_out[slot..slot + 8],
                        );
                    } else {
                        crate::field::f128_slice::fold_banked_slots4_prep64_into::<64, false>(
                            pw,
                            &zs[..512],
                            &mut f_out[slot..slot + 8],
                        );
                    }
                    slot += 8;
                }
            }
        }
        while slot < block_len {
            // SAFETY: `zs` holds 512 elements; the registration outlives
            // this materialize (it belongs to the prove that called it).
            unsafe { zr.produce_quad(q0 + slot / 8, zs.as_mut_ptr()) };
            for half in 0..2 {
                let base = 256 * half;
                #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
                if let Some(ref pw) = prep_weight {
                    if odd_slot_live == 57 && odd_slot_lo_tail {
                        crate::field::f128_slice::fold_banked_slots4_prep64_into::<57, true>(
                            pw,
                            &zs[base..base + 256],
                            &mut f_out[slot..slot + 4],
                        );
                    } else if odd_slot_live == 57 {
                        crate::field::f128_slice::fold_banked_slots4_prep64_into::<57, false>(
                            pw,
                            &zs[base..base + 256],
                            &mut f_out[slot..slot + 4],
                        );
                    } else {
                        crate::field::f128_slice::fold_banked_slots4_prep64_into::<64, false>(
                            pw,
                            &zs[base..base + 256],
                            &mut f_out[slot..slot + 4],
                        );
                    }
                } else {
                    crate::field::f128_slice::fold_banked_slots4_whole_into::<64>(
                        &fold_weight,
                        &zs[base..base + 256],
                        &mut f_out[slot..slot + 4],
                        odd_slot_live,
                        odd_slot_lo_tail,
                    );
                }
                #[cfg(not(all(target_arch = "aarch64", target_feature = "aes")))]
                crate::field::f128_slice::fold_banked_slots4_whole_into::<64>(
                    &fold_weight,
                    &zs[base..base + 256],
                    &mut f_out[slot..slot + 4],
                    odd_slot_live,
                    odd_slot_lo_tail,
                );
                slot += 4;
            }
        }
        super::ring_switch::compose_fold_byte_table_into(
            first_claim.eq_hi[block],
            first_table,
            scratch,
        );
        super::ring_switch::fold_slots_assign(&first_claim.eq_lo, scratch, b_out);
        direct_fold8_rest_claims_round0(rest_claims, rest_tables, block, scratch, b_out, f_out)
    };
    // A CPU-folded block: rebuilt rows when registered (and, under the
    // P-only knob, on a main-pool worker), else read from the buffer.
    let fold8_cpu = |st: &mut (Vec<F128>, Vec<F128>),
                     block: usize,
                     b_out: &mut [F128],
                     f_out: &mut [F128]|
     -> (F128, F128) {
        if let Some(zr) = z_rebuild.as_ref() {
            let helper = crate::epool::epool().is_some_and(|p| p.current_thread_index().is_some());
            if !(z_rebuild_p_only && helper) {
                if st.1.len() < 512 {
                    st.1 = crate::alloc_uninit_f128_vec(512);
                }
                zr_blocks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if helper {
                    zr_helper_blocks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                let (scratch, zs) = (&mut st.0, &mut st.1);
                return fold8_block_rebuilt(zr, scratch, zs, block, b_out, f_out);
            }
        }
        fold8_block(&mut st.0, block, b_out, f_out)
    };
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let fold8_cpu_range = |st: &mut (Vec<F128>, Vec<F128>),
                           block: usize,
                           slot_start: usize,
                           slot_end: usize,
                           b_out: &mut [F128],
                           f_out: &mut [F128]|
     -> (F128, F128) {
        let len = slot_end - slot_start;
        debug_assert_eq!(b_out.len(), len);
        debug_assert_eq!(f_out.len(), len);
        debug_assert!(slot_start.is_multiple_of(8) && len.is_multiple_of(8));
        let zr = z_rebuild.as_ref().expect("tail quarter-split requires z_rebuild");
        if st.1.len() < 512 {
            st.1 = crate::alloc_uninit_f128_vec(512);
        }
        let (scratch, zs) = (&mut st.0, &mut st.1);
        let (first_claim, rest_claims) = claims.split_first().unwrap();
        let (first_table, rest_tables) = direct_tables.split_first().unwrap();
        let q0 = (block * block_len + slot_start) / 8;
        let mut s = 0usize;
        #[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
        if let Some(ref pw_soa) = prep_weight_soa {
            let soa_il = w6_soa_il_enabled();
            if soa_il && odd_slot_lo_tail {
                while s < len {
                    unsafe { zr.produce_quad_soa(q0 + s / 8, zs.as_mut_ptr()) };
                    crate::field::f128_slice::fold_banked_slots8_soa_il_prep64_into::<57, true>(
                        pw_soa,
                        &zs[..512],
                        &mut f_out[s..s + 8],
                    );
                    s += 8;
                }
            } else if soa_il {
                while s < len {
                    unsafe { zr.produce_quad_soa(q0 + s / 8, zs.as_mut_ptr()) };
                    crate::field::f128_slice::fold_banked_slots8_soa_il_prep64_into::<57, false>(
                        pw_soa,
                        &zs[..512],
                        &mut f_out[s..s + 8],
                    );
                    s += 8;
                }
            } else if odd_slot_lo_tail {
                while s < len {
                    unsafe { zr.produce_quad_soa(q0 + s / 8, zs.as_mut_ptr()) };
                    crate::field::f128_slice::fold_banked_slots8_soa_prep64_into::<57, true>(
                        pw_soa,
                        &zs[..512],
                        &mut f_out[s..s + 8],
                    );
                    s += 8;
                }
            } else {
                while s < len {
                    unsafe { zr.produce_quad_soa(q0 + s / 8, zs.as_mut_ptr()) };
                    crate::field::f128_slice::fold_banked_slots8_soa_prep64_into::<57, false>(
                        pw_soa,
                        &zs[..512],
                        &mut f_out[s..s + 8],
                    );
                    s += 8;
                }
            }
        } else {
            while s < len {
                unsafe { zr.produce_quad(q0 + s / 8, zs.as_mut_ptr()) };
                if let Some(ref pw) = prep_weight {
                    if odd_slot_live == 57 && odd_slot_lo_tail {
                        crate::field::f128_slice::fold_banked_slots4_prep64_into::<57, true>(
                            pw,
                            &zs[..512],
                            &mut f_out[s..s + 8],
                        );
                    } else if odd_slot_live == 57 {
                        crate::field::f128_slice::fold_banked_slots4_prep64_into::<57, false>(
                            pw,
                            &zs[..512],
                            &mut f_out[s..s + 8],
                        );
                    } else {
                        crate::field::f128_slice::fold_banked_slots4_prep64_into::<64, false>(
                            pw,
                            &zs[..512],
                            &mut f_out[s..s + 8],
                        );
                    }
                } else {
                    for half in 0..2 {
                        let base = 256 * half;
                        crate::field::f128_slice::fold_banked_slots4_whole_into::<64>(
                            &fold_weight,
                            &zs[base..base + 256],
                            &mut f_out[s + 4 * half..s + 4 * half + 4],
                            odd_slot_live,
                            odd_slot_lo_tail,
                        );
                    }
                }
                s += 8;
            }
        }
        super::ring_switch::compose_fold_byte_table_into(
            first_claim.eq_hi[block],
            first_table,
            scratch,
        );
        super::ring_switch::fold_slots_assign(
            &first_claim.eq_lo[slot_start..slot_end],
            scratch,
            b_out,
        );
        direct_fold8_rest_claims_round0_range(
            rest_claims,
            rest_tables,
            block,
            slot_start,
            slot_end,
            scratch,
            b_out,
            f_out,
        )
    };
    // The same block body when `f_out` already holds the GPU's witness fold
    // (an exact field sum, bit-identical to the banked CPU fold): only the
    // direct basis part and the round-0 partial remain. Ranked shape only
    // (no ordinary basis), where `fold8_block` writes b = direct parts.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let fold8_b_only = |scratch: &mut Vec<F128>,
                        block: usize,
                        b_out: &mut [F128],
                        f_out: &[F128]|
     -> (F128, F128) {
        debug_assert!(!has_ordinary);
        let (first_claim, rest_claims) = claims.split_first().unwrap();
        let (first_table, rest_tables) = direct_tables.split_first().unwrap();
        super::ring_switch::compose_fold_byte_table_into(
            first_claim.eq_hi[block],
            first_table,
            scratch,
        );
        super::ring_switch::fold_slots_assign(&first_claim.eq_lo, scratch, b_out);
        direct_fold8_rest_claims_round0(rest_claims, rest_tables, block, scratch, b_out, f_out)
    };

    let mut folded_f = crate::scratch::take_f128(out_len);
    let mut folded_b = crate::scratch::take_f128(out_len);
    let stats = if super::use_open_mat_hetero(
        packed_witness.len(),
        block_len,
        claims.len(),
        has_ordinary,
    ) {
        // Heterogeneous drain: the 256 blocks go through the shared P/E
        // atomic queue (same worker-private-scratch shape as
        // `pcs::run_hetero_open_combine_blocks`, same 33.5M-product census
        // rationale — see `pcs::use_open_mat_hetero`). Each queue index owns
        // its disjoint `f_out`/`b_out` stripes and one partial slot until
        // the synchronous two-pool join publishes them. The partials are
        // reduced by block index after the join; in char 2 the sum is an
        // XOR multiset, so the message equals the rayon `reduce` bitwise.
        let n_blocks = out_len / block_len;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let tail_split_p = zfold_env_usize("FLOCK_ZF_TAIL_P", 24);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let tail_split_e = zfold_env_usize("FLOCK_ZF_TAIL_E", 36);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let tail_split_on = zf_want
            && pcs_zfold_tail_split_enabled()
            && rayon::current_num_threads() > 1
            && z_rebuild.is_some()
            && !z_rebuild_p_only
            && block_len.is_multiple_of(32)
            && block_len >= 32
            && (tail_split_p > 0 || tail_split_e > 0);
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let tail_split_on = false;
        let partials_stride = if tail_split_on { 4usize } else { 1usize };
        let mut partials = vec![(F128::ZERO, F128::ZERO); n_blocks * partials_stride];
        let f_base = crate::epool::SyncPtr(folded_f.as_mut_ptr());
        let b_base = crate::epool::SyncPtr(folded_b.as_mut_ptr());
        let partials_base = crate::epool::SyncPtr(partials.as_mut_ptr());
        // GPU arm claim state. Blocks `[lo, hi)` are unclaimed; a claim takes
        // `lo` when its GPU chunk has completed, else takes a remaining quarter
        // of the active tail-split block (`split_next_q < 4`), else steals
        // `hi - 1` (splitting into 4 quarters once `hi - lo <= thresh`).
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        struct ZfQueue {
            lo: usize,
            hi: usize,
            from_gpu: usize,
            split_blk: usize,
            split_next_q: usize,
            split_blocks: usize,
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let zf_claims = std::sync::Mutex::new(ZfQueue {
            lo: 0,
            hi: n_blocks,
            from_gpu: 0,
            split_blk: 0,
            split_next_q: 4,
            split_blocks: 0,
        });
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let zf_done = std::sync::atomic::AtomicBool::new(false);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let zf_cell: std::sync::OnceLock<Option<crate::gpu_commit::ZFoldJob>> =
            std::sync::OnceLock::new();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let zf_launch_claimed = std::sync::atomic::AtomicBool::new(!zf_want);
        // Only a main-pool worker submits (see `ENV_NO_ZF_LAUNCH_MAIN`).
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let zf_launch_main_only = zfold_launch_main_only();
        let zf_ns_full = std::sync::atomic::AtomicU64::new(0);
        let zf_ns_bonly = std::sync::atomic::AtomicU64::new(0);
        let zf_launch_ns = std::sync::atomic::AtomicU64::new(0);
        let zf_t_drain = std::time::Instant::now();
        let zf_setup_ms = zf_t0.elapsed().as_secs_f64() * 1e3;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let n_queue_tasks = if tail_split_on {
            n_blocks + 3 * tail_split_p.max(tail_split_e).min(n_blocks)
        } else {
            n_blocks
        };
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let n_queue_tasks = n_blocks;
        let qlen = block_len / 4;
        crate::epool::run_hetero_chunks_stateful(
            n_queue_tasks,
            || (crate::alloc_uninit_f128_vec(super::ring_switch::FOLD_TABLE_LEN), Vec::new()),
            |st: &mut (Vec<F128>, Vec<F128>), block| {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                if zf_want {
                    if tail_split_on && zf_done.load(std::sync::atomic::Ordering::Acquire) {
                        return;
                    }
                    let is_helper =
                        crate::epool::epool().is_some_and(|p| p.current_thread_index().is_some());
                    if !zf_launch_claimed.load(std::sync::atomic::Ordering::Relaxed)
                        && !(zf_launch_main_only && is_helper)
                        && !zf_launch_claimed.swap(true, std::sync::atomic::Ordering::AcqRel)
                    {
                        let tl = std::time::Instant::now();
                        let _ = zf_cell.set(crate::gpu_commit::zfold_launch(
                            &packed_witness,
                            &challenges,
                            block_len,
                            zfold_env_usize("FLOCK_ZF_GPU_BLOCKS", n_blocks),
                            zfold_env_usize("FLOCK_ZF_CHUNK", zfold_default_chunk()),
                        ));
                        zf_launch_ns.store(
                            tl.elapsed().as_nanos() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                    let job = zf_cell.get().and_then(|j| j.as_ref());
                    #[derive(Clone, Copy)]
                    enum ZfWork {
                        WholeGpu(usize),
                        WholeCpu(usize),
                        QuarterCpu(usize, usize),
                        Done,
                    }
                    let work = {
                        let mut g = crate::lock_spin(&zf_claims).unwrap_or_else(|e| e.into_inner());
                        if g.lo < g.hi && job.is_some_and(|job| job.block_ready(g.lo)) {
                            let b = g.lo;
                            g.lo += 1;
                            g.from_gpu += 1;
                            if g.lo == g.hi && g.split_next_q >= 4 {
                                zf_done.store(true, std::sync::atomic::Ordering::Release);
                            }
                            ZfWork::WholeGpu(b)
                        } else if g.split_next_q < 4 {
                            let b = g.split_blk;
                            let q = g.split_next_q;
                            g.split_next_q += 1;
                            if g.lo == g.hi && g.split_next_q >= 4 {
                                zf_done.store(true, std::sync::atomic::Ordering::Release);
                            }
                            ZfWork::QuarterCpu(b, q)
                        } else if g.lo < g.hi {
                            let rem = g.hi - g.lo;
                            g.hi -= 1;
                            let b = g.hi;
                            if let Some(job) = job {
                                job.set_cut(g.hi);
                            }
                            let thresh = if is_helper { tail_split_e } else { tail_split_p };
                            if tail_split_on && rem <= thresh {
                                g.split_blk = b;
                                g.split_next_q = 1;
                                g.split_blocks += 1;
                                ZfWork::QuarterCpu(b, 0)
                            } else {
                                if g.lo == g.hi && g.split_next_q >= 4 {
                                    zf_done.store(true, std::sync::atomic::Ordering::Release);
                                }
                                ZfWork::WholeCpu(b)
                            }
                        } else {
                            zf_done.store(true, std::sync::atomic::Ordering::Release);
                            ZfWork::Done
                        }
                    };
                    // SAFETY: each claimed whole block or `(block, quarter)` owns
                    // its disjoint output stripes and partial slot.
                    unsafe {
                        let tb = zfold_debug_any().then(std::time::Instant::now);
                        match work {
                            ZfWork::WholeGpu(blk) => {
                                let f_out = core::slice::from_raw_parts_mut(
                                    f_base.ptr().add(blk * block_len),
                                    block_len,
                                );
                                let b_out = core::slice::from_raw_parts_mut(
                                    b_base.ptr().add(blk * block_len),
                                    block_len,
                                );
                                let job = job.expect("WholeGpu requires active job");
                                f_out.copy_from_slice(job.block_out(blk));
                                let partial = fold8_b_only(&mut st.0, blk, b_out, f_out);
                                if let Some(tb) = tb {
                                    zf_ns_bonly.fetch_add(
                                        tb.elapsed().as_nanos() as u64,
                                        std::sync::atomic::Ordering::Relaxed,
                                    );
                                }
                                partials_base.ptr().add(blk * partials_stride).write(partial);
                            }
                            ZfWork::WholeCpu(blk) => {
                                let f_out = core::slice::from_raw_parts_mut(
                                    f_base.ptr().add(blk * block_len),
                                    block_len,
                                );
                                let b_out = core::slice::from_raw_parts_mut(
                                    b_base.ptr().add(blk * block_len),
                                    block_len,
                                );
                                let partial = fold8_cpu(st, blk, b_out, f_out);
                                if let Some(tb) = tb {
                                    zf_ns_full.fetch_add(
                                        tb.elapsed().as_nanos() as u64,
                                        std::sync::atomic::Ordering::Relaxed,
                                    );
                                }
                                partials_base.ptr().add(blk * partials_stride).write(partial);
                            }
                            ZfWork::QuarterCpu(blk, q) => {
                                let s0 = q * qlen;
                                let s1 = s0 + qlen;
                                let f_out = core::slice::from_raw_parts_mut(
                                    f_base.ptr().add(blk * block_len + s0),
                                    qlen,
                                );
                                let b_out = core::slice::from_raw_parts_mut(
                                    b_base.ptr().add(blk * block_len + s0),
                                    qlen,
                                );
                                if q == 0 {
                                    zr_blocks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if is_helper {
                                        zr_helper_blocks
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    }
                                }
                                let partial = fold8_cpu_range(st, blk, s0, s1, b_out, f_out);
                                if let Some(tb) = tb {
                                    zf_ns_full.fetch_add(
                                        tb.elapsed().as_nanos() as u64,
                                        std::sync::atomic::Ordering::Relaxed,
                                    );
                                }
                                partials_base.ptr().add(blk * partials_stride + q).write(partial);
                            }
                            ZfWork::Done => {}
                        }
                    }
                    return;
                }
                // SAFETY: the queue hands out each `block` exactly once; it
                // owns output range `[block·B, (block+1)·B)` in both arrays
                // and one partial slot; the two-pool join publishes all
                // writes before the reduce reads them.
                unsafe {
                    let f_out = core::slice::from_raw_parts_mut(
                        f_base.ptr().add(block * block_len),
                        block_len,
                    );
                    let b_out = core::slice::from_raw_parts_mut(
                        b_base.ptr().add(block * block_len),
                        block_len,
                    );
                    let tb = zfold_debug_any().then(std::time::Instant::now);
                    partials_base
                        .ptr()
                        .add(block * partials_stride)
                        .write(fold8_cpu(st, block, b_out, f_out));
                    if let Some(tb) = tb {
                        zf_ns_full.fetch_add(
                            tb.elapsed().as_nanos() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                    }
                }
            },
        );
        let zf_drain_ms = zf_t_drain.elapsed().as_secs_f64() * 1e3;
        let mut zf_used = 0usize;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if zf_want {
            let g = zf_claims.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                g.lo == g.hi && g.split_next_q >= 4,
                "z-fold claim queue incomplete: lo={} hi={} split_q={}",
                g.lo,
                g.hi,
                g.split_next_q
            );
            zf_used = g.from_gpu;
            let split_blks = g.split_blocks;
            drop(g);
            if let Some(job) = zf_cell.into_inner().flatten() {
                let gpu_blocks = job.gpu_blocks();
                // Ranked runs park the buffer (its stolen tail skips at the
                // boundary; the next launch retires it) instead of waiting.
                let timing = job.finish(zfold_debug());
                if zfold_debug() {
                    eprintln!(
                        "    [zfold] gpu blocks consumed {} / {} offered (tail_split={}); gpu start {:?}",
                        zf_used,
                        gpu_blocks,
                        split_blks,
                        timing.map(|(d, b)| format!("delay {d:.3} ms busy {b:.3} ms")),
                    );
                }
            }
        }
        if zfold_debug_any() && z_rebuild.is_some() {
            eprintln!(
                "    [zfold] z rebuild: {} CPU blocks rebuilt ({} on helper threads){}",
                zr_blocks.load(std::sync::atomic::Ordering::Relaxed),
                zr_helper_blocks.load(std::sync::atomic::Ordering::Relaxed),
                if z_rebuild_p_only { ", P-only" } else { "" },
            );
        }
        if zfold_debug_any() {
            let full = n_blocks - zf_used;
            let nf = zf_ns_full.load(std::sync::atomic::Ordering::Relaxed);
            let nb = zf_ns_bonly.load(std::sync::atomic::Ordering::Relaxed);
            eprintln!(
                "    [zfold] setup {zf_setup_ms:.3} ms launch {:.3} ms drain {zf_drain_ms:.3} ms; cpu full {full} \
                 blocks {:.1} us/blk, gpu-consumed {zf_used} blocks {:.1} us/blk (cpu-ms {:.2} + {:.2})",
                zf_launch_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6,
                nf as f64 / 1e3 / full.max(1) as f64,
                nb as f64 / 1e3 / zf_used.max(1) as f64,
                nf as f64 / 1e6,
                nb as f64 / 1e6,
            );
        }
        partials
            .into_iter()
            .fold((F128::ZERO, F128::ZERO), |(x0, x2), (y0, y2)| {
                (x0 + y0, x2 + y2)
            })
    } else {
        folded_b
            .par_chunks_mut(block_len)
            .zip(folded_f.par_chunks_mut(block_len))
            .enumerate()
            .map_init(
                || (crate::alloc_uninit_f128_vec(super::ring_switch::FOLD_TABLE_LEN), Vec::new()),
                |st, (block, (b_out, f_out))| fold8_cpu(st, block, b_out, f_out),
            )
            .reduce(
                || (F128::ZERO, F128::ZERO),
                |(x0, x2), (y0, y2)| (x0 + y0, x2 + y2),
            )
    };

    crate::scratch::give_f128(packed_witness);
    crate::scratch::give_f128(ordinary_basis);
    (
        folded_f,
        folded_b,
        SumcheckMessage {
            u_0: stats.0,
            u_2: stats.1,
        },
    )
}

/// Enable the lazy explicit-OOD equality path only for the ranked M32 Fast
/// L1 geometry. All other profiles, levels, sample counts, platforms, and an
/// explicit rollback retain the materialized full equality table.
#[inline]
fn ranked_l1_lazy_ood_eq_enabled(
    config: &ProverConfig,
    log_n: usize,
    n_1: usize,
    l1_ood_count: usize,
    current_len: usize,
    direct_fold8_mode: bool,
) -> bool {
    ranked_l1_lazy_ood_eq_selected(
        config,
        log_n,
        n_1,
        l1_ood_count,
        current_len,
        direct_fold8_mode,
        cfg!(all(
            target_os = "macos",
            target_arch = "aarch64",
            target_feature = "aes"
        )),
        lig_lazy_ood_eq_env_off(),
    )
}

/// Pure selector underneath [`ranked_l1_lazy_ood_eq_enabled`], split out so
/// every ranked-shape and rollback boundary can be mutation-tested without
/// changing process-global environment variables.
#[inline]
fn ranked_l1_lazy_ood_eq_selected(
    config: &ProverConfig,
    log_n: usize,
    n_1: usize,
    l1_ood_count: usize,
    current_len: usize,
    direct_fold8_mode: bool,
    platform_supported: bool,
    disabled: bool,
) -> bool {
    platform_supported
        && !disabled
        && direct_fold8_mode
        && log_n == 25
        && n_1 == 19
        && current_len == (1usize << 19)
        && l1_ood_count == 1
        && config.initial_log_msg_cols == 19
        && config.initial_log_num_interleaved == 6
        && config.initial_k == 6
        && config.recursive_steps == 5
        && config.recursive_log_msg_cols.as_slice() == [16, 13, 10, 7, 4]
        && config.recursive_ks.as_slice() == [3, 3, 3, 3, 3]
        && config.log_inv_rates.as_slice() == [1, 2, 3, 4, 5, 6]
        && config.queries.as_slice() == [218, 106, 71, 53, 43, 36]
        && config.grinding_bits.as_slice() == [0, 0, 0, 0, 0, 0]
        && config.fold_grinding_bits.as_slice() == [19, 14, 11, 8, 6, 4]
        && config.ood_samples.as_slice() == [0, 1, 1, 1, 1, 1]
        && config.merkle_hash == HashKind::Blake3
}

const ENV_NO_LIG_L2_LAZY_OOD: &str = "FLOCK_NO_LIG_L2_LAZY_OOD";

/// The L2 rollback is intentionally literal: inherited diagnostics such as
/// `FLOCK_NO_LIG_L2_LAZY_OOD=0` must not silently select the control arm.
#[inline]
fn ranked_l2_lazy_ood_eq_disabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

#[cfg(test)]
std::thread_local! {
    /// Small-domain proof oracle policy. Production still goes through the
    /// exact ranked selector below; this override only chooses the two
    /// algebraically identical arms without mutating process-global env.
    static TEST_L2_LAZY_OOD_EQ_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_L2_LAZY_OOD_EQ_HITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Enable the factorized/lazy equality representation only for the L2 commit
/// reached by the first recursive iteration of ranked M32 Fast. The prior L1
/// opening is the 106-query, rate-two opening; every later level and every
/// non-DirectFold8 entry retains the dense incumbent.
#[allow(clippy::too_many_arguments)]
#[inline]
fn ranked_l2_lazy_ood_eq_enabled(
    config: &ProverConfig,
    log_n: usize,
    recursive_index: usize,
    n_next: usize,
    l2_ood_count: usize,
    current_len: usize,
    prior_queries: usize,
    prior_log_inv_rate: usize,
    direct_fold8_mode: bool,
) -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_L2_LAZY_OOD_EQ_OVERRIDE.with(|slot| slot.get()) {
        let selected = enabled && recursive_index == 0 && l2_ood_count == 1;
        if selected {
            TEST_L2_LAZY_OOD_EQ_HITS.with(|hits| hits.set(hits.get() + 1));
        }
        return selected;
    }

    ranked_l2_lazy_ood_eq_selected(
        config,
        log_n,
        recursive_index,
        n_next,
        l2_ood_count,
        current_len,
        prior_queries,
        prior_log_inv_rate,
        direct_fold8_mode,
        cfg!(all(
            target_os = "macos",
            target_arch = "aarch64",
            target_feature = "aes"
        )),
        ranked_l2_lazy_ood_eq_env_disabled(),
    )
}

/// Pure selector for the exact production fingerprint. Keeping every dynamic
/// shape input explicit makes one-field mutation and rollback tests cheap and
/// prevents this L2-only optimization from widening as configs evolve.
#[allow(clippy::too_many_arguments)]
#[inline]
fn ranked_l2_lazy_ood_eq_selected(
    config: &ProverConfig,
    log_n: usize,
    recursive_index: usize,
    n_next: usize,
    l2_ood_count: usize,
    current_len: usize,
    prior_queries: usize,
    prior_log_inv_rate: usize,
    direct_fold8_mode: bool,
    platform_supported: bool,
    disabled: bool,
) -> bool {
    platform_supported
        && !disabled
        && direct_fold8_mode
        && log_n == 25
        && recursive_index == 0
        && n_next == 16
        && current_len == (1usize << 16)
        && l2_ood_count == 1
        && prior_queries == 106
        && prior_log_inv_rate == 2
        && config.initial_log_msg_cols == 19
        && config.initial_log_num_interleaved == 6
        && config.initial_k == 6
        && config.recursive_steps == 5
        && config.recursive_log_msg_cols.as_slice() == [16, 13, 10, 7, 4]
        && config.recursive_ks.as_slice() == [3, 3, 3, 3, 3]
        && config.log_inv_rates.as_slice() == [1, 2, 3, 4, 5, 6]
        && config.queries.as_slice() == [218, 106, 71, 53, 43, 36]
        && config.grinding_bits.as_slice() == [0, 0, 0, 0, 0, 0]
        && config.fold_grinding_bits.as_slice() == [19, 14, 11, 8, 6, 4]
        && config.ood_samples.as_slice() == [0, 1, 1, 1, 1, 1]
        && config.merkle_hash == HashKind::Blake3
}

#[cfg(test)]
fn with_l2_lazy_ood_eq_override<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    TEST_L2_LAZY_OOD_EQ_OVERRIDE.with(|slot| {
        struct Reset<'a> {
            slot: &'a std::cell::Cell<Option<bool>>,
            previous: Option<bool>,
        }
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.slot.set(self.previous);
            }
        }

        let previous = slot.replace(Some(enabled));
        let _reset = Reset { slot, previous };
        f()
    })
}

const ENV_NO_LIG_L3_LAZY_OOD: &str = "FLOCK_NO_LIG_L3_LAZY_OOD";

/// The L3 rollback is literal: only the exact value `1` selects the dense
/// control arm, matching the benchmark's other ranked rollback switches.
#[inline]
fn ranked_l3_lazy_ood_eq_disabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

#[cfg(test)]
std::thread_local! {
    /// Small-domain proof oracle policy. The production selector below remains
    /// exact; this override exercises the same integration at affordable size.
    static TEST_L3_LAZY_OOD_EQ_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_L3_LAZY_OOD_EQ_HITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Enable the 10+2 factorized equality only for the ranked L3 commit reached
/// by recursive iteration one. Its prior L2 opening uses 71 queries at rate
/// three; later levels and every non-DirectFold8 shape retain their own exact
/// selector or the dense incumbent.
#[allow(clippy::too_many_arguments)]
#[inline]
fn ranked_l3_lazy_ood_eq_enabled(
    config: &ProverConfig,
    log_n: usize,
    recursive_index: usize,
    n_next: usize,
    l3_ood_count: usize,
    current_len: usize,
    prior_queries: usize,
    prior_log_inv_rate: usize,
    direct_fold8_mode: bool,
) -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_L3_LAZY_OOD_EQ_OVERRIDE.with(|slot| slot.get()) {
        let selected = enabled && recursive_index == 1 && l3_ood_count == 1;
        if selected {
            TEST_L3_LAZY_OOD_EQ_HITS.with(|hits| hits.set(hits.get() + 1));
        }
        return selected;
    }

    ranked_l3_lazy_ood_eq_selected(
        config,
        log_n,
        recursive_index,
        n_next,
        l3_ood_count,
        current_len,
        prior_queries,
        prior_log_inv_rate,
        direct_fold8_mode,
        cfg!(all(
            target_os = "macos",
            target_arch = "aarch64",
            target_feature = "aes"
        )),
        ranked_l3_lazy_ood_eq_env_disabled(),
    )
}

/// Pure selector for the exact ranked production fingerprint. All dynamic
/// geometry and every M32 Fast configuration field are explicit so adjacent
/// levels and future profile edits fail closed to the dense path.
#[allow(clippy::too_many_arguments)]
#[inline]
fn ranked_l3_lazy_ood_eq_selected(
    config: &ProverConfig,
    log_n: usize,
    recursive_index: usize,
    n_next: usize,
    l3_ood_count: usize,
    current_len: usize,
    prior_queries: usize,
    prior_log_inv_rate: usize,
    direct_fold8_mode: bool,
    platform_supported: bool,
    disabled: bool,
) -> bool {
    platform_supported
        && !disabled
        && direct_fold8_mode
        && log_n == 25
        && recursive_index == 1
        && n_next == 13
        && current_len == (1usize << 13)
        && l3_ood_count == 1
        && prior_queries == 71
        && prior_log_inv_rate == 3
        && config.initial_log_msg_cols == 19
        && config.initial_log_num_interleaved == 6
        && config.initial_k == 6
        && config.recursive_steps == 5
        && config.recursive_log_msg_cols.as_slice() == [16, 13, 10, 7, 4]
        && config.recursive_ks.as_slice() == [3, 3, 3, 3, 3]
        && config.log_inv_rates.as_slice() == [1, 2, 3, 4, 5, 6]
        && config.queries.as_slice() == [218, 106, 71, 53, 43, 36]
        && config.grinding_bits.as_slice() == [0, 0, 0, 0, 0, 0]
        && config.fold_grinding_bits.as_slice() == [19, 14, 11, 8, 6, 4]
        && config.ood_samples.as_slice() == [0, 1, 1, 1, 1, 1]
        && config.merkle_hash == HashKind::Blake3
}

#[cfg(test)]
fn with_l3_lazy_ood_eq_override<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    TEST_L3_LAZY_OOD_EQ_OVERRIDE.with(|slot| {
        struct Reset<'a> {
            slot: &'a std::cell::Cell<Option<bool>>,
            previous: Option<bool>,
        }
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.slot.set(self.previous);
            }
        }

        let previous = slot.replace(Some(enabled));
        let _reset = Reset { slot, previous };
        f()
    })
}

const ENV_NO_LIG_L4_LAZY_OOD: &str = "FLOCK_NO_LIG_L4_LAZY_OOD";

/// The L4 rollback is independent and literal: only exact `1` restores the
/// dense L4 arm, while inherited values such as `0` or `true` are inert.
#[inline]
fn ranked_l4_lazy_ood_eq_disabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

#[cfg(test)]
std::thread_local! {
    /// Small-domain proof oracle policy for the L4 integration. Production
    /// remains guarded by the complete ranked fingerprint below.
    static TEST_L4_LAZY_OOD_EQ_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_L4_LAZY_OOD_EQ_HITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Enable the 8+1 factorized equality only for ranked M32 Fast L4, reached by
/// recursive iteration two. The preceding L3 opening has 53 queries at rate
/// four; adjacent levels and all non-DirectFold8 paths stay dense.
#[allow(clippy::too_many_arguments)]
#[inline]
fn ranked_l4_lazy_ood_eq_enabled(
    config: &ProverConfig,
    log_n: usize,
    recursive_index: usize,
    n_next: usize,
    l4_ood_count: usize,
    current_len: usize,
    prior_queries: usize,
    prior_log_inv_rate: usize,
    direct_fold8_mode: bool,
) -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_L4_LAZY_OOD_EQ_OVERRIDE.with(|slot| slot.get()) {
        let selected = enabled && recursive_index == 2 && l4_ood_count == 1;
        if selected {
            TEST_L4_LAZY_OOD_EQ_HITS.with(|hits| hits.set(hits.get() + 1));
        }
        return selected;
    }

    ranked_l4_lazy_ood_eq_selected(
        config,
        log_n,
        recursive_index,
        n_next,
        l4_ood_count,
        current_len,
        prior_queries,
        prior_log_inv_rate,
        direct_fold8_mode,
        cfg!(all(
            target_os = "macos",
            target_arch = "aarch64",
            target_feature = "aes"
        )),
        ranked_l4_lazy_ood_eq_env_disabled(),
    )
}

/// Pure selector for the exact ranked L4 fingerprint. Every shape argument
/// and configuration field is closed over explicitly so a neighboring level
/// or future profile edit cannot inherit the 8+1 representation accidentally.
#[allow(clippy::too_many_arguments)]
#[inline]
fn ranked_l4_lazy_ood_eq_selected(
    config: &ProverConfig,
    log_n: usize,
    recursive_index: usize,
    n_next: usize,
    l4_ood_count: usize,
    current_len: usize,
    prior_queries: usize,
    prior_log_inv_rate: usize,
    direct_fold8_mode: bool,
    platform_supported: bool,
    disabled: bool,
) -> bool {
    platform_supported
        && !disabled
        && direct_fold8_mode
        && log_n == 25
        && recursive_index == 2
        && n_next == 10
        && current_len == (1usize << 10)
        && l4_ood_count == 1
        && prior_queries == 53
        && prior_log_inv_rate == 4
        && config.initial_log_msg_cols == 19
        && config.initial_log_num_interleaved == 6
        && config.initial_k == 6
        && config.recursive_steps == 5
        && config.recursive_log_msg_cols.as_slice() == [16, 13, 10, 7, 4]
        && config.recursive_ks.as_slice() == [3, 3, 3, 3, 3]
        && config.log_inv_rates.as_slice() == [1, 2, 3, 4, 5, 6]
        && config.queries.as_slice() == [218, 106, 71, 53, 43, 36]
        && config.grinding_bits.as_slice() == [0, 0, 0, 0, 0, 0]
        && config.fold_grinding_bits.as_slice() == [19, 14, 11, 8, 6, 4]
        && config.ood_samples.as_slice() == [0, 1, 1, 1, 1, 1]
        && config.merkle_hash == HashKind::Blake3
}

#[cfg(test)]
fn with_l4_lazy_ood_eq_override<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    TEST_L4_LAZY_OOD_EQ_OVERRIDE.with(|slot| {
        struct Reset<'a> {
            slot: &'a std::cell::Cell<Option<bool>>,
            previous: Option<bool>,
        }
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.slot.set(self.previous);
            }
        }

        let previous = slot.replace(Some(enabled));
        let _reset = Reset { slot, previous };
        f()
    })
}

/// Factorized explicit-OOD state. `Introduced` spans only the transcript
/// observe/sample boundary; `Glued` remains separate from ordinary
/// `pending_glue` until the next fold consumes it.
enum PendingOodEq {
    Introduced {
        eq_lo: Vec<F128>,
        eq_hi: Vec<F128>,
        z_0: F128,
        h_new: F128,
    },
    Glued {
        eq_lo: Vec<F128>,
        eq_hi: Vec<F128>,
        z_0: F128,
        beta: F128,
    },
}

pub struct SumcheckProver {
    f: Vec<F128>,
    /// Single combined basis poly. After every `glue(β)`, the introduced
    /// `b_new` is folded into here as `combined_basis += β · b_new`. This
    /// keeps fold cost O(1 + 1) = (f + combined_basis) regardless of how
    /// many recursive intro/glue pairs have happened.
    combined_basis: Vec<F128>,
    /// Ping-pong spares for [`Self::fold`]: each fold writes the halved
    /// outputs into the spares (capacity >= current length / 2) and swaps
    /// them in, so the ladder touches one resident page set per prove instead
    /// of allocating, faulting, and unmapping a fresh buffer pair per round
    /// (~1 GiB of churn across the ranked recursive open). Taken from the
    /// scratch pool at construction and returned on drop, so the worker's
    /// timed prove reuses the pages its warm-up prove faulted in.
    spare_f: Vec<F128>,
    spare_b: Vec<F128>,
    t_r: F128,
    transcript: Vec<SumcheckMessage>,
    pending_glue: Option<(Vec<F128>, F128)>,
    /// One ordinary induced basis whose sampled glue challenge has already
    /// updated `t_r`, but whose pointwise basis update is deferred into the
    /// same ranked fold that consumes [`Self::pending_ood_eq`].
    pending_fold_basis: Option<(Vec<F128>, F128)>,
    /// Ranked L1/L2/L3 explicit-OOD equality keeps `eq(z[1..])` as low/high
    /// tensor factors plus `(z[0], beta)` until the next fold. Ordinary
    /// induced-basis introduce/glue operations proceed independently through
    /// `pending_glue`.
    pending_ood_eq: Option<PendingOodEq>,
}

impl SumcheckProver {
    /// Ping-pong spare of capacity >= `f.len() / 2`; an empty Vec when the
    /// prover is degenerate (len < 2), so `take_f128(0)` can never steal a
    /// large pooled buffer.
    fn new_spare(len: usize) -> Vec<F128> {
        let half = len / 2;
        if half == 0 {
            Vec::new()
        } else {
            crate::scratch::take_f128(half)
        }
    }

    pub fn new(f: Vec<F128>, b1: Vec<F128>, h1: F128) -> (Self, SumcheckMessage) {
        assert_eq!(f.len(), b1.len());
        let spare_f = Self::new_spare(f.len());
        let spare_b = Self::new_spare(f.len());
        let mut inst = Self {
            f,
            combined_basis: b1,
            spare_f,
            spare_b,
            t_r: h1,
            transcript: Vec::new(),
            pending_glue: None,
            pending_fold_basis: None,
            pending_ood_eq: None,
        };
        let msg = round_msg_lsb(&inst.f, &inst.combined_basis);
        inst.transcript.push(msg);
        (inst, msg)
    }

    /// Like [`Self::new`] but skips the initial `round_msg_lsb` pass over
    /// `(f, b1)` because the caller already computed `(u_0, u_2)` while
    /// building `b1` (saves a 256 MB read pass at m=30 BLAKE3). Used by
    /// `recursive_prover_with_basis` to consume the round0 prime that
    /// `compute_combined_basis_and_target` produces for free.
    pub fn new_with_first_msg(
        f: Vec<F128>,
        b1: Vec<F128>,
        h1: F128,
        first_msg: SumcheckMessage,
    ) -> (Self, SumcheckMessage) {
        assert_eq!(f.len(), b1.len());
        let spare_f = Self::new_spare(f.len());
        let spare_b = Self::new_spare(f.len());
        let mut inst = Self {
            f,
            combined_basis: b1,
            spare_f,
            spare_b,
            t_r: h1,
            transcript: Vec::new(),
            pending_glue: None,
            pending_fold_basis: None,
            pending_ood_eq: None,
        };
        inst.transcript.push(first_msg);
        (inst, first_msg)
    }
    fn new_after_direct_fold2(
        f: Vec<F128>,
        basis: Vec<F128>,
        target: F128,
        transcript: [SumcheckMessage; 3],
    ) -> Self {
        assert_eq!(f.len(), basis.len());
        Self {
            spare_f: Self::new_spare(f.len()),
            spare_b: Self::new_spare(f.len()),
            f,
            combined_basis: basis,
            t_r: target,
            transcript: transcript.to_vec(),
            pending_glue: None,
            pending_fold_basis: None,
            pending_ood_eq: None,
        }
    }

    fn new_after_direct_fold4(
        f: Vec<F128>,
        basis: Vec<F128>,
        target: F128,
        transcript: [SumcheckMessage; 5],
    ) -> Self {
        assert_eq!(f.len(), basis.len());
        Self {
            spare_f: Self::new_spare(f.len()),
            spare_b: Self::new_spare(f.len()),
            f,
            combined_basis: basis,
            t_r: target,
            transcript: transcript.to_vec(),
            pending_glue: None,
            pending_fold_basis: None,
            pending_ood_eq: None,
        }
    }

    fn new_after_direct_fold8(
        f: Vec<F128>,
        basis: Vec<F128>,
        target: F128,
        transcript: [SumcheckMessage; 7],
    ) -> Self {
        assert_eq!(f.len(), basis.len());
        Self {
            spare_f: Self::new_spare(f.len()),
            spare_b: Self::new_spare(f.len()),
            f,
            combined_basis: basis,
            t_r: target,
            transcript: transcript.to_vec(),
            pending_glue: None,
            pending_fold_basis: None,
            pending_ood_eq: None,
        }
    }

    pub fn fold(&mut self, r: F128) -> SumcheckMessage {
        // Fused: fold f and combined_basis at r AND build the next-round
        // message in one parallel pass (was three passes), writing the halved
        // outputs into the persistent ping-pong spares and swapping them in.
        // A ranked L1/L2/L3 OOD equality may be retained in factorized form until
        // this exact point; its correction is incorporated into both folded
        // basis state and the returned next-round message before the swap.
        assert!(
            self.pending_glue.is_none(),
            "fold before ordinary glue challenge"
        );
        let msg = match (self.pending_ood_eq.take(), self.pending_fold_basis.take()) {
            (
                Some(PendingOodEq::Glued {
                    eq_lo,
                    eq_hi,
                    z_0,
                    beta,
                }),
                deferred_basis,
            ) => {
                let m = fold_and_msg_lsb_into_with_lazy_ood_eq(
                    &self.f,
                    &self.combined_basis,
                    deferred_basis
                        .as_ref()
                        .map(|(basis, alpha)| (basis.as_slice(), *alpha)),
                    r,
                    &eq_lo,
                    &eq_hi,
                    beta,
                    z_0,
                    &mut self.spare_f,
                    &mut self.spare_b,
                );
                if let Some((b_old, _)) = deferred_basis {
                    crate::scratch::give_sparse_ntt_data(b_old);
                }
                m
            }
            (Some(PendingOodEq::Introduced { .. }), _) => {
                panic!("fold before lazy OOD glue")
            }
            (None, Some(_)) => {
                panic!("deferred ordinary glue without a consuming lazy OOD fold")
            }
            (None, None) => fold_and_msg_lsb_into(
                &self.f,
                &self.combined_basis,
                r,
                &mut self.spare_f,
                &mut self.spare_b,
            ),
        };
        std::mem::swap(&mut self.f, &mut self.spare_f);
        std::mem::swap(&mut self.combined_basis, &mut self.spare_b);
        self.transcript.push(msg);
        msg
    }

    /// Record a message produced by evaluating lookahead coefficients. Its
    /// state bind is deliberately deferred until the paired challenge arrives.
    fn push_lookahead_msg(&mut self, msg: SumcheckMessage) {
        self.transcript.push(msg);
    }

    /// Bind two already-sampled challenges in one pass, replacing the current
    /// state with the quarter-sized result while retaining the existing
    /// scratch ping-pong allocation.
    fn fold2(&mut self, r_a: F128, r_b: F128) -> (SumcheckMessage, [F128; 6]) {
        debug_assert!(self.pending_glue.is_none(), "fold2 across pending glue");
        assert!(
            self.pending_fold_basis.is_none(),
            "fold2 across deferred ordinary glue"
        );
        debug_assert!(
            self.pending_ood_eq.is_none(),
            "fold2 across pending OOD equality"
        );
        let (msg, coeffs) = fold2_and_msgs_lsb(
            &self.f,
            &self.combined_basis,
            r_a,
            r_b,
            &mut self.spare_f,
            &mut self.spare_b,
        );
        std::mem::swap(&mut self.f, &mut self.spare_f);
        std::mem::swap(&mut self.combined_basis, &mut self.spare_b);
        self.transcript.push(msg);
        (msg, coeffs)
    }

    /// Bind the final two initial-lane challenges without producing the
    /// lookahead that has no consumer past `initial_k`.
    fn fold2_final(&mut self, r_a: F128, r_b: F128) -> SumcheckMessage {
        debug_assert!(self.pending_glue.is_none(), "fold2 across pending glue");
        assert!(
            self.pending_fold_basis.is_none(),
            "fold2 across deferred ordinary glue"
        );
        debug_assert!(
            self.pending_ood_eq.is_none(),
            "fold2 across pending OOD equality"
        );
        let msg = fold2_and_msg_lsb(
            &self.f,
            &self.combined_basis,
            r_a,
            r_b,
            &mut self.spare_f,
            &mut self.spare_b,
        );
        std::mem::swap(&mut self.f, &mut self.spare_f);
        std::mem::swap(&mut self.combined_basis, &mut self.spare_b);
        self.transcript.push(msg);
        msg
    }

    /// Introduce a fresh basis poly with claimed sum `h_new`. Sends the
    /// (u_0, u_2) for `Σ_x f(x) · b_new(x)` at the current dim.
    pub fn introduce_new(&mut self, b_new: Vec<F128>, h_new: F128) -> SumcheckMessage {
        assert_eq!(b_new.len(), self.f.len());
        assert!(
            self.pending_glue.is_none(),
            "ordinary introduction already pending"
        );
        assert!(
            self.pending_fold_basis.is_none(),
            "ordinary introduction across deferred glue"
        );
        let msg = round_msg_lsb(&self.f, &b_new);
        self.transcript.push(msg);
        self.pending_glue = Some((b_new, h_new));
        msg
    }

    /// Introduce a basis whose exact message was accumulated while the basis
    /// was produced. This changes no transcript or pending-state ordering; it
    /// only avoids rereading `(self.f, b_new)` through [`round_msg_lsb`].
    fn introduce_new_with_precomputed_msg(
        &mut self,
        b_new: Vec<F128>,
        h_new: F128,
        msg: SumcheckMessage,
    ) -> SumcheckMessage {
        assert_eq!(b_new.len(), self.f.len());
        assert!(
            self.pending_glue.is_none(),
            "ordinary introduction already pending"
        );
        assert!(
            self.pending_fold_basis.is_none(),
            "ordinary introduction across deferred glue"
        );
        self.transcript.push(msg);
        self.pending_glue = Some((b_new, h_new));
        msg
    }

    /// Like [`Self::introduce_new`] but also returns the claimed sum
    /// `h_new = Σ_x f(x)·b_new(x)`, computed in the same pass as the round
    /// message. For OOD binding `b_new = eq_table(z)`, so `h_new` is the MLE
    /// eval `f̂(z)` — fusing it here removes the separate `mle_eval_inline`
    /// fold over `f`. Transcript-identical: the caller observes the returned
    /// `h_new` then `(u_0, u_2)`, exactly as the unfused path does.
    pub fn introduce_new_with_eval(&mut self, b_new: Vec<F128>) -> (SumcheckMessage, F128) {
        assert_eq!(b_new.len(), self.f.len());
        assert!(
            self.pending_glue.is_none(),
            "ordinary introduction already pending"
        );
        assert!(
            self.pending_fold_basis.is_none(),
            "ordinary introduction across deferred glue"
        );
        let (msg, h_new) = round_msg_and_eval_lsb(&self.f, &b_new);
        self.transcript.push(msg);
        self.pending_glue = Some((b_new, h_new));
        (msg, h_new)
    }

    /// [`Self::introduce_new_with_eval`] for `b_new = eq_table(z)` with
    /// `z_0 = z[0]`: same message, same `h_new`, same pending glue, from
    /// [`round_msg_and_eval_lsb_eq`].
    fn introduce_new_with_eval_eq(&mut self, b_new: Vec<F128>, z_0: F128) -> (SumcheckMessage, F128) {
        assert_eq!(b_new.len(), self.f.len());
        assert!(
            self.pending_glue.is_none(),
            "ordinary introduction already pending"
        );
        assert!(
            self.pending_fold_basis.is_none(),
            "ordinary introduction across deferred glue"
        );
        let (msg, h_new) = round_msg_and_eval_lsb_eq(&self.f, &b_new, z_0);
        self.transcript.push(msg);
        self.pending_glue = Some((b_new, h_new));
        (msg, h_new)
    }

    /// Introduce `eq(z, ·)` as retained low/high factors rather than a dense
    /// table. Returns `None` without changing state for unsupported geometry
    /// or any outstanding introduction. A caller may use the full-table path
    /// after `None` only when no ordinary introduction is pending; the ranked
    /// production caller's exact gate guarantees both pending slots are empty.
    fn introduce_new_ood_factorized(&mut self, z: &[F128]) -> Option<(SumcheckMessage, F128)> {
        self.introduce_new_ood_factorized_with_low_bits(z, LAZY_OOD_EQ_SPLIT_LOW_LOG_MAX)
    }

    /// Explicit-width variant used by ranked L3/L4. The incumbent wrapper
    /// above always requests the original 11-bit low factor, keeping L1 at
    /// 11+7 and L2 at 11+4; L3 requests 10+2 and L4 requests 8+1.
    fn introduce_new_ood_factorized_with_low_bits(
        &mut self,
        z: &[F128],
        low_bits: usize,
    ) -> Option<(SumcheckMessage, F128)> {
        let expected_len = z
            .len()
            .try_into()
            .ok()
            .and_then(|shift: u32| 1usize.checked_shl(shift));
        if z.is_empty()
            || self.f.len() < 4
            || low_bits == 0
            || low_bits > LAZY_OOD_EQ_SPLIT_LOW_LOG_MAX
            || expected_len != Some(self.f.len())
            || self.pending_glue.is_some()
            || self.pending_fold_basis.is_some()
            || self.pending_ood_eq.is_some()
        {
            return None;
        }

        let tail = &z[1..];
        let split_low_log = tail.len().min(low_bits);
        let eq_lo = crate::lincheck::build_eq_table_optimized(&tail[..split_low_log]);
        let eq_hi = crate::lincheck::build_eq_table_optimized(&tail[split_low_log..]);
        let z_0 = z[0];
        let (msg, h_new) = round_msg_and_eval_lsb_factorized_eq_split(&self.f, &eq_lo, &eq_hi, z_0);
        self.transcript.push(msg);
        self.pending_ood_eq = Some(PendingOodEq::Introduced {
            eq_lo,
            eq_hi,
            z_0,
            h_new,
        });
        Some((msg, h_new))
    }

    /// Apply the OOD separation challenge while retaining the split equality
    /// factors for the next fold. This mirrors [`Self::glue`]'s target update
    /// but does not write a full equality table into `combined_basis`.
    fn glue_factorized_ood(&mut self, beta: F128) {
        assert!(
            self.pending_glue.is_none(),
            "lazy OOD glue across ordinary pending glue"
        );
        assert!(
            self.pending_fold_basis.is_none(),
            "lazy OOD glue across deferred ordinary glue"
        );
        let pending = self
            .pending_ood_eq
            .take()
            .expect("lazy OOD glue without factorized introduction");
        let PendingOodEq::Introduced {
            eq_lo,
            eq_hi,
            z_0,
            h_new,
        } = pending
        else {
            panic!("lazy OOD equality glued twice");
        };
        self.t_r += beta * h_new;
        self.pending_ood_eq = Some(PendingOodEq::Glued {
            eq_lo,
            eq_hi,
            z_0,
            beta,
        });
    }

    /// Combine the introduced basis into `combined_basis` with separation α.
    /// `combined_basis[j] += α · b_new[j]` (pointwise), `T_r += α · h_new`.
    pub fn glue(&mut self, alpha: F128) {
        use rayon::prelude::*;
        assert!(
            self.pending_fold_basis.is_none(),
            "ordinary glue across deferred ordinary glue"
        );
        let (b_new, h_new) = self
            .pending_glue
            .take()
            .expect("glue without introduce_new");
        assert_eq!(b_new.len(), self.combined_basis.len());
        const PAR_THRESHOLD: usize = 4096;
        if self.combined_basis.len() < PAR_THRESHOLD {
            for (acc, &v) in self.combined_basis.iter_mut().zip(b_new.iter()) {
                *acc += alpha * v;
            }
        } else {
            self.combined_basis
                .par_iter_mut()
                .zip(b_new.par_iter())
                .with_min_len(PAR_THRESHOLD / 4)
                .for_each(|(acc, &v)| *acc += alpha * v);
        }
        crate::scratch::give_sparse_ntt_data(b_new);
        self.t_r += alpha * h_new;
    }

    /// Apply an ordinary separation challenge now, but retain its basis until
    /// the already-pending ranked lazy-OOD fold. The transcript and target are
    /// updated at exactly the same point as [`Self::glue`]; only the dense
    /// `combined_basis += alpha * b_new` traversal moves into that fold.
    fn glue_deferred_into_lazy_ood_fold(&mut self, alpha: F128) {
        assert!(
            matches!(self.pending_ood_eq, Some(PendingOodEq::Glued { .. })),
            "deferred ordinary glue requires a glued lazy OOD term"
        );
        assert!(
            self.pending_fold_basis.is_none(),
            "more than one ordinary glue deferred"
        );
        let (b_new, h_new) = self
            .pending_glue
            .take()
            .expect("deferred glue without introduce_new");
        assert_eq!(b_new.len(), self.combined_basis.len());
        self.t_r += alpha * h_new;
        self.pending_fold_basis = Some((b_new, alpha));
    }

    pub fn f(&self) -> &[F128] {
        &self.f
    }

    pub fn transcript(&self) -> &[SumcheckMessage] {
        &self.transcript
    }
}

// ===================================================================
// Prover / Verifier — stubs
// ===================================================================

/// Sample `count` distinct positions in `[0, block_len)` via the challenger.
/// Asserts `count <= block_len` — otherwise no number of samples could satisfy
/// the distinctness requirement (would infinite-loop).
/// Kill switch for the presized membership set of query sampling:
/// `FLOCK_NO_QUERY_SET_PRESIZE` (any value) starts the set empty and lets it
/// grow, as before. Same queries. Read once per process.
fn query_set_presized_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_QUERY_SET_PRESIZE").is_none())
}

/// Kill switch for the probe set of query sampling: `FLOCK_NO_QUERY_PROBE_SET`
/// (any value) restores the SipHash `HashSet`. Read once per process.
fn query_probe_set_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_QUERY_PROBE_SET").is_none())
}

/// Fixed 1024-slot open-addressing membership set for query dedupe (port of
/// the x86 track's `Gl2QSet`, e-man07 fd1b67de item 6). Thread-local and
/// reused: one 4 KiB array, cleared after each use, no SipHash and no
/// allocation. Only answers membership, so the kept positions and their
/// first-occurrence order are exactly the `HashSet` path's.
struct QueryProbeSet {
    slots: [u32; 1024],
}

impl QueryProbeSet {
    const EMPTY: u32 = u32::MAX;

    /// Insert `q`; true when it was not present. Needs `q < u32::MAX` and at
    /// most 256 members (load factor <= 1/4).
    #[inline]
    fn insert(&mut self, q: usize) -> bool {
        let key = q as u32;
        let mut i = (key.wrapping_mul(0x9E37_79B1) >> 22) as usize;
        loop {
            let s = self.slots[i];
            if s == key {
                return false;
            }
            if s == Self::EMPTY {
                self.slots[i] = key;
                return true;
            }
            i = (i + 1) & 1023;
        }
    }

    fn with<R>(f: impl FnOnce(&mut Self) -> R) -> R {
        thread_local! {
            static SET: std::cell::RefCell<Box<QueryProbeSet>> =
                std::cell::RefCell::new(Box::new(QueryProbeSet { slots: [QueryProbeSet::EMPTY; 1024] }));
        }
        SET.with(|c| {
            let mut set = c.borrow_mut();
            let r = f(&mut set);
            set.slots.fill(Self::EMPTY);
            r
        })
    }
}

fn sample_distinct_queries<Ch: Challenger>(
    challenger: &mut Ch,
    block_len: usize,
    count: usize,
) -> Vec<usize> {
    if query_probe_set_enabled() {
        return sample_distinct_queries_probe(challenger, block_len, count);
    }
    sample_distinct_queries_with(challenger, block_len, count, query_set_presized_enabled())
}

/// For bounded counts, use sorted output to detect sparse collisions and a
/// probe set for denser draws. Larger inputs retain the general HashSet path.
fn sample_distinct_queries_probe<Ch: Challenger>(
    challenger: &mut Ch,
    block_len: usize,
    count: usize,
) -> Vec<usize> {
    if count > 256 || block_len >= u32::MAX as usize {
        return sample_distinct_queries_with(challenger, block_len, count, query_set_presized_enabled());
    }
    assert!(
        count <= block_len,
        "sample_distinct_queries: count ({count}) > block_len ({block_len}) — config is too thin for this query count"
    );
    // For uniform draws, the first batch expects at most one colliding pair
    // at these densities. Reuse the required output sort for membership.
    if count * count.saturating_sub(1) / 2 <= block_len {
        return sample_sort_then_repair(count, || {
            (challenger.sample_f128().lo as usize) % block_len
        });
    }
    let mut out = Vec::with_capacity(count);
    QueryProbeSet::with(|seen| {
        while out.len() < count {
            let v = challenger.sample_f128();
            let q = (v.lo as usize) % block_len;
            if seen.insert(q) {
                out.push(q);
            }
        }
    });
    out.sort_unstable();
    out
}

fn sample_sort_then_repair(count: usize, mut draw: impl FnMut() -> usize) -> Vec<usize> {
    // Neither sampler can finish before draw `count`. From there, both
    // accept exactly the first unseen position and stop at the same draw.
    let mut positions: Vec<_> = (0..count).map(|_| draw()).collect();
    positions.sort_unstable();
    positions.dedup();
    while positions.len() < count {
        let q = draw();
        if let Err(index) = positions.binary_search(&q) {
            positions.insert(index, q);
        }
    }
    positions
}

fn sample_distinct_queries_with<Ch: Challenger>(
    challenger: &mut Ch,
    block_len: usize,
    count: usize,
    presized: bool,
) -> Vec<usize> {
    assert!(
        count <= block_len,
        "sample_distinct_queries: count ({count}) > block_len ({block_len}) — config is too thin for this query count"
    );
    // Sized once for `count` entries; the set only answers membership, so
    // its capacity cannot change which positions are kept or their order.
    let mut seen = if presized {
        std::collections::HashSet::with_capacity(count)
    } else {
        std::collections::HashSet::new()
    };
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let v = challenger.sample_f128();
        let q = (v.lo as usize) % block_len;
        if seen.insert(q) {
            out.push(q);
        }
    }
    out.sort_unstable();
    out
}

/// Build a single octopus multi-proof for all `queries` against `tree`.
fn op_serial_opens_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("FLOCK_NO_OP_SERIAL_OPENS").map_or(true, |v| v != "1")
    });
    *ON
}

fn merkle_multi_proof_for(tree: &[Hash], block_len: usize, queries: &[usize]) -> Vec<Hash> {
    // Every caller passes `sample_distinct_queries` output, which is sorted
    // and unique, so the sorted entry skips a sort and dedup that would
    // leave the list unchanged.
    if multiproof_sorted_entry_enabled() {
        merkle::merkle_multi_proof_sorted(tree, block_len, queries)
    } else {
        merkle::merkle_multi_proof(tree, block_len, queries)
    }
}

/// Kill switch for the sorted multi-proof entry:
/// `FLOCK_NO_MP_SORTED_ENTRY` (any value) restores the general
/// entry's sort and dedup. Same hashes. Read once per process.
fn multiproof_sorted_entry_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FLOCK_NO_MP_SORTED_ENTRY").is_none())
}

/// Drive the recursive Ligerito prover to prove `poly(eval_point) = claimed_value`.
///
/// Protocol structure (unique-decoding regime, no OOD samples yet):
/// 1. Commit f⁰ = `poly`.
/// 2. Partial-eval at `eval_point[0..initial_k]` (LSB-first), commit f¹.
/// 3. Open f⁰ at random query positions, induce a basis poly from the openings.
/// 4. Start sumcheck on `Σ_x f¹(x) · eq(eval_point[initial_k..], x) = claimed_value`,
///    introduce the induced basis (α-batched), glue with a separation challenge.
/// 5. For each recursive level: do k_i sumcheck folds; if last, send the residual
///    yr in clear and open the previous commitment; else commit the folded f,
///    open the previous commitment, induce a fresh basis from these opens,
///    introduce + glue.
pub fn recursive_prover<Ch: Challenger>(
    config: &ProverConfig,
    poly: &[F128],
    eval_point: &[F128],
    claimed_value: F128,
    challenger: &mut Ch,
) -> LigeritoProof {
    let trace = crate::env_once_sweep!(std::env::var("LIGERITO_TRACE").is_ok());
    macro_rules! tlog {
        ($($arg:tt)*) => { if trace { eprintln!($($arg)*); } }
    }
    let t_total = std::time::Instant::now();
    let mut t_commits = std::time::Duration::ZERO;
    let t_induce = std::time::Duration::ZERO;
    let t_sumcheck = std::time::Duration::ZERO;
    let t_opens = std::time::Duration::ZERO;
    let log_n = poly.len().trailing_zeros() as usize;
    let r = config.recursive_steps;
    let initial_k = config.initial_k;

    assert_eq!(poly.len(), 1usize << log_n);
    assert_eq!(eval_point.len(), log_n);
    assert_eq!(config.recursive_ks.len(), r);
    assert_eq!(
        config.log_inv_rates.len(),
        r + 1,
        "log_inv_rates must have R+1 entries"
    );
    assert!(r >= 1, "recursive_steps must be ≥ 1");

    challenger.observe_label(b"flock-ligerito-v0");
    challenger.observe_f128(claimed_value);
    challenger.observe_f128_slice(eval_point);

    // ---- Initial commit (wtns_0) ----
    let log_inv_rate_0 = config.log_inv_rates[0];
    let log_msg_cols_0 = log_n - initial_k;
    let ntt_0 = AdditiveNttF128::standard(log_msg_cols_0 + log_inv_rate_0);
    let t = std::time::Instant::now();
    let wtns_0 = ligero_commit(
        poly,
        log_msg_cols_0,
        initial_k,
        log_inv_rate_0,
        &ntt_0,
        config.merkle_hash,
    );
    let t_l0 = t.elapsed();
    t_commits += t_l0;
    tlog!("  [ligerito]   L0 commit: {:.2?}", t_l0);
    recursive_prover_inner(
        config,
        poly,
        wtns_0,
        eval_point,
        claimed_value,
        challenger,
        t_total,
        t_commits,
        t_induce,
        t_sumcheck,
        t_opens,
        trace,
    )
}

/// Variant of [`recursive_prover`] that reuses an **externally-built L0 commit**
/// (the codeword + merkle tree). This is what Flock's `pcs::open_batch` will
/// call after `pcs::commit` has already built the same shape. Skips the
/// L0 commit cost (~17 ms at m=29 MT).
///
/// Caller responsibility: the external L0 data must match what `ligero_commit`
/// would produce at the same `(log_msg_cols_0 = log_n - initial_k, initial_k,
/// log_inv_rates[0])`. In practice this means using `PcsParams` with
/// `log_batch_size = config.initial_k` and `log_inv_rate = config.log_inv_rates[0]`.
pub fn recursive_prover_with_l0<Ch: Challenger>(
    config: &ProverConfig,
    poly: &[F128],
    l0_codeword: Vec<F128>,
    l0_tree: Vec<Hash>,
    eval_point: &[F128],
    claimed_value: F128,
    challenger: &mut Ch,
) -> LigeritoProof {
    let trace = crate::env_once_sweep!(std::env::var("LIGERITO_TRACE").is_ok());
    macro_rules! tlog {
        ($($arg:tt)*) => { if trace { eprintln!($($arg)*); } }
    }
    let t_total = std::time::Instant::now();
    let t_commits = std::time::Duration::ZERO;
    let t_induce = std::time::Duration::ZERO;
    let t_sumcheck = std::time::Duration::ZERO;
    let t_opens = std::time::Duration::ZERO;

    let log_n = poly.len().trailing_zeros() as usize;
    let r = config.recursive_steps;
    let initial_k = config.initial_k;
    let log_inv_rate_0 = config.log_inv_rates[0];
    let log_msg_cols_0 = log_n - initial_k;

    assert_eq!(poly.len(), 1usize << log_n);
    assert_eq!(eval_point.len(), log_n);
    assert_eq!(config.recursive_ks.len(), r);
    assert_eq!(config.log_inv_rates.len(), r + 1);
    assert!(r >= 1, "recursive_steps must be ≥ 1");

    let block_len = 1usize << (log_msg_cols_0 + log_inv_rate_0);
    let num_interleaved = 1usize << initial_k;
    let _ = r; // used implicitly via config in inner
    assert_eq!(
        l0_codeword.len(),
        block_len * num_interleaved,
        "external L0 codeword wrong size"
    );
    assert_eq!(
        l0_tree.len(),
        2 * block_len - 1,
        "external L0 tree wrong size"
    );

    challenger.observe_label(b"flock-ligerito-v0");
    challenger.observe_f128(claimed_value);
    challenger.observe_f128_slice(eval_point);

    let wtns_0 = LigeroWitness {
        mat: l0_codeword,
        tree: l0_tree,
        tree_view: None,
        block_len,
        num_interleaved,
    };
    tlog!("  [ligerito]   L0 commit: REUSED (skipped)");

    recursive_prover_inner(
        config,
        poly,
        wtns_0,
        eval_point,
        claimed_value,
        challenger,
        t_total,
        t_commits,
        t_induce,
        t_sumcheck,
        t_opens,
        trace,
    )
}

/// Drop-in replacement for the legacy `basefold::prove`: takes a generic basis poly +
/// target (typically the combined `Σ γ_k · eq(z_k, ·)` and target produced by
/// `ring_switch::prove_batched` for batched claims), plus an externally-built
/// L0 commitment (the existing `pcs::commit` output).
///
/// Differs from [`recursive_prover`] in the initial step: instead of partial-
/// evaluating at `z[0..initial_k]` (which doesn't make sense for a combined
/// basis with no single `z`), runs `initial_k` real sumcheck rounds folding
/// both `f` and `b` together with FS challenges. The folded f becomes wtns_1
/// and the rest of the protocol proceeds identically.
pub fn recursive_prover_with_basis<Ch: Challenger>(
    config: &ProverConfig,
    packed_witness: Vec<F128>,
    b_initial: Vec<F128>,
    target: F128,
    l0_codeword: &[F128],
    l0_tree: &[Hash],
    challenger: &mut Ch,
) -> LigeritoProof {
    recursive_prover_with_basis_impl(
        config,
        packed_witness,
        b_initial,
        target,
        l0_codeword,
        l0_tree,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        challenger,
    )
}

/// Variant of [`recursive_prover_with_basis`] that accepts the round-0 sumcheck
/// `(u_0, u_2)` pre-computed by the caller. Useful from
/// `pcs::compute_combined_basis_and_target` which produces these values as a
/// side effect while building `b_initial` — passing them in here lets
/// `SumcheckProver::new` skip the redundant 256 MB read pass over (f, b1).
#[allow(clippy::too_many_arguments)]
pub fn recursive_prover_with_basis_precomputed_round0<Ch: Challenger>(
    config: &ProverConfig,
    packed_witness: Vec<F128>,
    b_initial: Vec<F128>,
    target: F128,
    l0_codeword: &[F128],
    l0_tree: &[Hash],
    round0_uv: (F128, F128),
    round1_lookahead: Option<[F128; 6]>,
    challenger: &mut Ch,
) -> LigeritoProof {
    recursive_prover_with_basis_impl(
        config,
        packed_witness,
        b_initial,
        target,
        l0_codeword,
        l0_tree,
        Some(SumcheckMessage {
            u_0: round0_uv.0,
            u_2: round0_uv.1,
        }),
        round1_lookahead,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        challenger,
    )
}
/// Ranked AB-only direct-fold2 entry. `ordinary_basis` contains every claim
/// that stays on the incumbent materialized path (currently C); `direct`
/// contains only the AB sufficient statistics.
#[allow(clippy::too_many_arguments)]
pub(crate) fn recursive_prover_with_basis_direct_ab_fold2<Ch: Challenger>(
    config: &ProverConfig,
    packed_witness: Vec<F128>,
    ordinary_basis: Vec<F128>,
    direct: Vec<super::ring_switch::DirectFold2Factors>,
    target: F128,
    l0_codeword: &[F128],
    l0_tree: &[Hash],
    round0_uv: (F128, F128),
    round1_lookahead: [F128; 6],
    challenger: &mut Ch,
) -> LigeritoProof {
    recursive_prover_with_basis_impl(
        config,
        packed_witness,
        ordinary_basis,
        target,
        l0_codeword,
        l0_tree,
        Some(SumcheckMessage {
            u_0: round0_uv.0,
            u_2: round0_uv.1,
        }),
        Some(round1_lookahead),
        None,
        None,
        None,
        None,
        Some(direct),
        None,
        None,
        challenger,
    )
}

/// Experimental sixteen-bank entry. The first four transcript messages come
/// entirely from `direct` product matrices; after four sequential FS samples
/// the state is materialized at N/16 and rejoins the incumbent final fold2.
#[allow(clippy::too_many_arguments)]
pub(crate) fn recursive_prover_with_basis_direct_fold4<Ch: Challenger>(
    config: &ProverConfig,
    packed_witness: Vec<F128>,
    ordinary_basis: Vec<F128>,
    direct: Vec<super::ring_switch::DirectFold4Factors>,
    target: F128,
    l0_codeword: &[F128],
    l0_tree: &[Hash],
    round0_uv: (F128, F128),
    round1_lookahead: [F128; 6],
    round2_lookahead: super::Fold4Lookahead2,
    round3_lookahead: super::Fold4Lookahead3,
    challenger: &mut Ch,
) -> LigeritoProof {
    assert_eq!(
        config.initial_k, 6,
        "direct-fold4 scaffold requires initial_k=6"
    );
    recursive_prover_with_basis_impl(
        config,
        packed_witness,
        ordinary_basis,
        target,
        l0_codeword,
        l0_tree,
        Some(SumcheckMessage {
            u_0: round0_uv.0,
            u_2: round0_uv.1,
        }),
        Some(round1_lookahead),
        Some(round2_lookahead),
        Some(round3_lookahead),
        None,
        None,
        None,
        Some(direct),
        None,
        challenger,
    )
}
/// Direct-fold8 entry. The first six transcript messages come from the
/// factorized sixty-four-bank state; after six sequential FS samples the state
/// is materialized at N/64 = 2^19 in ONE pass and the incumbent cadence
/// resumes — the fold2 pair of the fold4 route never runs (the 2^21 and
/// 2^20 states never exist).
#[allow(clippy::too_many_arguments)]
pub(crate) fn recursive_prover_with_basis_direct_fold8<Ch: Challenger>(
    config: &ProverConfig,
    packed_witness: Vec<F128>,
    ordinary_basis: Vec<F128>,
    direct: Vec<super::ring_switch::DirectFold8Factors>,
    target: F128,
    l0_codeword: &[F128],
    l0_tree: &[Hash],
    round0_uv: (F128, F128),
    challenger: &mut Ch,
) -> LigeritoProof {
    assert_eq!(
        config.initial_k, 6,
        "direct-fold8 scaffold requires initial_k=6"
    );
    recursive_prover_with_basis_impl(
        config,
        packed_witness,
        ordinary_basis,
        target,
        l0_codeword,
        l0_tree,
        Some(SumcheckMessage {
            u_0: round0_uv.0,
            u_2: round0_uv.1,
        }),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(direct),
        challenger,
    )
}
#[allow(clippy::too_many_arguments)]
fn recursive_prover_with_basis_impl<Ch: Challenger>(
    config: &ProverConfig,
    packed_witness: Vec<F128>,
    b_initial: Vec<F128>,
    target: F128,
    l0_codeword: &[F128],
    l0_tree: &[Hash],
    first_msg: Option<SumcheckMessage>,
    round1_lookahead: Option<[F128; 6]>,
    round2_lookahead: Option<super::Fold4Lookahead2>,
    round3_lookahead: Option<super::Fold4Lookahead3>,
    _round4_lookahead: Option<super::Fold8Lookahead4>,
    _round5_lookahead: Option<super::Fold8Lookahead5>,
    direct_fold2: Option<Vec<super::ring_switch::DirectFold2Factors>>,
    direct_fold4: Option<Vec<super::ring_switch::DirectFold4Factors>>,
    direct_fold8: Option<Vec<super::ring_switch::DirectFold8Factors>>,
    challenger: &mut Ch,
) -> LigeritoProof {
    let log_n = packed_witness.len().trailing_zeros() as usize;
    let r = config.recursive_steps;
    let initial_k = config.initial_k;

    assert_eq!(packed_witness.len(), 1usize << log_n);
    assert!(
        direct_fold2.is_none() || (direct_fold4.is_none() && direct_fold8.is_none()),
        "direct-fold2 and direct-fold4/fold8 modes are mutually exclusive"
    );
    assert!(
        direct_fold4.is_none() || direct_fold8.is_none(),
        "direct-fold4 and direct-fold8 modes are mutually exclusive"
    );
    // Direct mode may carry every claim in its factor bundle, in which case
    // there is no materialized basis at all.
    assert!(
        b_initial.len() == 1usize << log_n
            || ((direct_fold2.is_some() || direct_fold4.is_some() || direct_fold8.is_some())
                && b_initial.is_empty())
    );
    if direct_fold4.is_some() || direct_fold8.is_some() {
        assert_eq!(
            initial_k, 6,
            "direct-fold4/fold8 scaffold requires initial_k=6"
        );
    }
    assert_eq!(config.recursive_ks.len(), r);
    assert_eq!(config.log_inv_rates.len(), r + 1);
    assert!(r >= 1);

    let log_inv_rate_0 = config.log_inv_rates[0];
    let log_msg_cols_0 = log_n - initial_k;
    let block_len_0 = 1usize << (log_msg_cols_0 + log_inv_rate_0);
    let num_interleaved_0 = 1usize << initial_k;
    assert_eq!(l0_codeword.len(), block_len_0 * num_interleaved_0);
    assert_eq!(l0_tree.len(), 2 * block_len_0 - 1);

    let trace = prove_trace_env();
    let mut t_init_sumcheck = std::time::Duration::ZERO;
    let mut t_commits = std::time::Duration::ZERO;
    let mut t_opens = std::time::Duration::ZERO;
    let mut t_induce = std::time::Duration::ZERO;
    let mut t_sumcheck_folds = std::time::Duration::ZERO;
    let mut t_intro_glue = std::time::Duration::ZERO;
    let mut t_ood = std::time::Duration::ZERO;

    let t_total = std::time::Instant::now();

    challenger.observe_label(b"flock-ligerito-basis-v0");
    challenger.observe_f128(target);

    // L0 codeword + tree are borrowed (reused from upstream `pcs::commit`).
    // wtns_0 access reduces to: root (last tree node), row(q), block_len.
    let initial_root: Hash = l0_tree[l0_tree.len() - 1];
    let l0_block_len = block_len_0;
    let l0_num_interleaved = num_interleaved_0;
    let l0_row = |q: usize| -> &[F128] {
        let start = q * l0_num_interleaved;
        &l0_codeword[start..start + l0_num_interleaved]
    };
    challenger.observe_bytes(&initial_root);

    // L0 takes no explicit OOD samples: it is bound by the opening's own
    // evaluation claim (`target` at the post-commit random point behind
    // `b_initial`), which plays the OOD role with a union over the list
    // instead of over pairs. See `paper_ood_bits`.
    assert_eq!(
        config.ood_samples.first().copied().unwrap_or(0),
        0,
        "L0 must not take explicit OOD samples"
    );
    let mut ood_values: Vec<F128> = Vec::new();
    let mut fold_grinding_nonces: Vec<u64> =
        Vec::with_capacity(initial_k + config.recursive_ks.iter().sum::<usize>());
    let fold_bits =
        |lvl: usize| -> u32 { config.fold_grinding_bits.get(lvl).copied().unwrap_or(0) as u32 };
    let ood_count = |lvl: usize| -> usize { config.ood_samples.get(lvl).copied().unwrap_or(0) };

    let _t = std::time::Instant::now();
    let mut packed_witness = Some(packed_witness);
    let mut b_initial = Some(b_initial);
    let mut direct_fold2 = direct_fold2;
    let mut direct_fold4 = direct_fold4;
    let mut direct_fold8 = direct_fold8;
    let direct_fold4_mode = direct_fold4.is_some();
    let direct_fold8_mode = direct_fold8.is_some();
    let direct_mode = direct_fold2.is_some() || direct_fold4_mode || direct_fold8_mode;
    let (mut sc_prover, start_msg) = if direct_mode {
        (
            None,
            first_msg.expect("direct mode requires a sufficient-stat round-0 message"),
        )
    } else {
        let (prover, msg) = match first_msg {
            Some(msg) => SumcheckProver::new_with_first_msg(
                packed_witness.take().unwrap(),
                b_initial.take().unwrap(),
                target,
                msg,
            ),
            None => SumcheckProver::new(
                packed_witness.take().unwrap(),
                b_initial.take().unwrap(),
                target,
            ),
        };
        (Some(prover), msg)
    };
    challenger.observe_f128(start_msg.u_0);
    challenger.observe_f128(start_msg.u_2);

    let mut r_lane_fold = Vec::with_capacity(initial_k);
    let mut t_grind0 = std::time::Duration::ZERO;
    let use_fold2 = direct_mode
        || (ranked_fold2_enabled(1usize << log_n, initial_k) && round1_lookahead.is_some());
    // A lookahead message is evaluated at the first challenge, allowing that
    // challenge's state bind to wait for the next one. Odd rounds then bind
    // both challenges together and refresh the next lookahead coefficients.
    let mut fold2_lookahead = if use_fold2 && !direct_fold4_mode && !direct_fold8_mode {
        round1_lookahead
    } else {
        None
    };
    let fold4_round1 = direct_fold4_mode.then_some(round1_lookahead).flatten();
    let mut fold4_round2 = direct_fold4_mode.then_some(round2_lookahead).flatten();
    let mut fold4_round3 = direct_fold4_mode.then_some(round3_lookahead).flatten();
    let mut fold4_challenges = Vec::with_capacity(5);
    let mut fold4_initial_msgs = Vec::with_capacity(5);
    let mut deferred_challenge = None;
    let mut deferred_msg = None;
    for j in 0..initial_k {
        // Fold-challenge grinding: the L0 proximity-gap bad event lives on
        // each of these lane-fold challenges, so each one is individually
        // PoW-guarded (a cheating prover re-rolls a fold challenge by
        // varying the preceding sumcheck message; the grind prices every
        // such attempt). Tapered per round: round j folds a 2^{ℓ-j}-row word
        // whose MCA error carries the factor 2^{ℓ-1-j} (App. C.3 Lemma
        // `mca-commutes`), so it needs (fold_bits − j) bits — one fewer per
        // round than the worst (j=0) round `fold_grinding_bits` is sized for.
        // Derived from fold_grinding_bits + round index; not stored.
        let bits = fold_bits(0).saturating_sub(j as u32);
        crate::gpu_commit::open_gpu_ping(j as u32);
        if bits > 0 {
            let _tg = std::time::Instant::now();
            fold_grinding_nonces.push(challenger.grind_pow(bits));
            t_grind0 += _tg.elapsed();
        }
        let r = challenger.sample_f128();
        let _tf = std::time::Instant::now();
        let msg = if direct_fold8.is_some() {
            match fold4_challenges.len() {
                0..=4 => {
                    let msg =
                        fold_direct_fold8_factors_and_message(direct_fold8.as_mut().unwrap(), r);
                    fold4_challenges.push(r);
                    fold4_initial_msgs.push(msg);
                    msg
                }
                5 => {
                    // E-core engagement probe for the fold8 materialize: the
                    // hetero drain (`pcs::use_open_mat_hetero`) is the only
                    // helper-pool consumer inside this call, so the delta in
                    // the process-global `helper_chunks_claimed` counter across
                    // the materialize is exactly the number of the 256 fold8
                    // blocks the efficiency cores claimed. Diagnostic only
                    // (relaxed counter), fully trace-gated — the untimed hot
                    // path does zero extra work — and mirrors the counter's
                    // documented "prove E-core engagement for that window" use.
                    let helper_before = trace.then(crate::epool::helper_chunks_claimed);
                    let (f8, b8, msg) = materialize_direct_fold8(
                        packed_witness.take().unwrap(),
                        b_initial.take().unwrap(),
                        direct_fold8.take().unwrap().as_slice(),
                        [
                            fold4_challenges[0],
                            fold4_challenges[1],
                            fold4_challenges[2],
                            fold4_challenges[3],
                            fold4_challenges[4],
                            r,
                        ],
                    );
                    if let Some(before) = helper_before {
                        eprintln!(
                            "    [fold8-mat] helper (E-core) blocks claimed: {} / 256",
                            crate::epool::helper_chunks_claimed().wrapping_sub(before)
                        );
                    }
                    sc_prover = Some(SumcheckProver::new_after_direct_fold8(
                        f8,
                        b8,
                        target,
                        [
                            start_msg,
                            fold4_initial_msgs[0],
                            fold4_initial_msgs[1],
                            fold4_initial_msgs[2],
                            fold4_initial_msgs[3],
                            fold4_initial_msgs[4],
                            msg,
                        ],
                    ));
                    fold4_challenges.clear();
                    fold4_initial_msgs.clear();
                    msg
                }
                _ => unreachable!(),
            }
        } else if direct_fold4.is_some() {
            match fold4_challenges.len() {
                0 => {
                    let msg = eval_lookahead(
                        fold4_round1
                            .as_ref()
                            .expect("direct-fold4 round-1 lookahead"),
                        r,
                    );
                    fold4_challenges.push(r);
                    fold4_initial_msgs.push(msg);
                    msg
                }
                1 => {
                    let msg = eval_fold4_lookahead2(
                        fold4_round2
                            .as_mut()
                            .expect("direct-fold4 round-2 lookahead"),
                        fold4_challenges[0],
                        r,
                    );
                    fold4_challenges.push(r);
                    fold4_initial_msgs.push(msg);
                    msg
                }
                2 => {
                    let msg = eval_fold4_lookahead3(
                        fold4_round3
                            .as_mut()
                            .expect("direct-fold4 round-3 lookahead"),
                        fold4_challenges[0],
                        fold4_challenges[1],
                        r,
                    );
                    fold4_challenges.push(r);
                    fold4_initial_msgs.push(msg);
                    msg
                }
                3 => {
                    let (f4, b4, msg, next_lookahead) = materialize_direct_fold4(
                        packed_witness.take().unwrap(),
                        b_initial.take().unwrap(),
                        direct_fold4.take().unwrap().as_slice(),
                        [
                            fold4_challenges[0],
                            fold4_challenges[1],
                            fold4_challenges[2],
                            r,
                        ],
                    );
                    sc_prover = Some(SumcheckProver::new_after_direct_fold4(
                        f4,
                        b4,
                        target,
                        [
                            start_msg,
                            fold4_initial_msgs[0],
                            fold4_initial_msgs[1],
                            fold4_initial_msgs[2],
                            msg,
                        ],
                    ));
                    fold4_challenges.clear();
                    fold4_initial_msgs.clear();
                    fold2_lookahead = Some(next_lookahead);
                    msg
                }
                _ => unreachable!(),
            }
        } else if use_fold2 {
            if let Some(r_a) = deferred_challenge.take() {
                if sc_prover.is_none() {
                    let (f2, b2, msg, next_lookahead) = materialize_direct_ab_fold2(
                        packed_witness.take().unwrap(),
                        b_initial.take().unwrap(),
                        direct_fold2.take().unwrap().as_slice(),
                        r_a,
                        r,
                    );
                    sc_prover = Some(SumcheckProver::new_after_direct_fold2(
                        f2,
                        b2,
                        target,
                        [start_msg, deferred_msg.take().unwrap(), msg],
                    ));
                    fold2_lookahead = Some(next_lookahead);
                    msg
                } else if j + 1 == initial_k && fold2_final_enabled() {
                    sc_prover.as_mut().unwrap().fold2_final(r_a, r)
                } else {
                    let (msg, next_lookahead) = sc_prover.as_mut().unwrap().fold2(r_a, r);
                    fold2_lookahead = Some(next_lookahead);
                    msg
                }
            } else {
                let msg =
                    eval_lookahead(fold2_lookahead.as_ref().expect("ranked fold2 lookahead"), r);
                if let Some(prover) = sc_prover.as_mut() {
                    prover.push_lookahead_msg(msg);
                } else {
                    deferred_msg = Some(msg);
                }
                deferred_challenge = Some(r);
                msg
            }
        } else {
            sc_prover.as_mut().unwrap().fold(r)
        };
        if trace {
            eprintln!(
                "    [init-fold] round {j}: fold {:.2} ms",
                _tf.elapsed().as_secs_f64() * 1e3
            );
        }
        challenger.observe_f128(msg.u_0);
        challenger.observe_f128(msg.u_2);
        r_lane_fold.push(r);
    }
    debug_assert!(
        deferred_challenge.is_none(),
        "ranked initial_k must be even"
    );
    debug_assert!(
        fold4_challenges.is_empty(),
        "direct-fold4/fold8 must materialize"
    );
    let mut sc_prover = sc_prover.expect("initial direct mode must materialize");
    if trace {
        t_init_sumcheck += _t.elapsed();
        eprintln!(
            "    [init-fold] initial_k={initial_k}, grind total {:.2} ms",
            t_grind0.as_secs_f64() * 1e3
        );
    }

    // Commit f^1 = folded packed witness as wtns_1.
    let n1 = log_n - initial_k;
    let log_num_interleaved_1 = config.recursive_ks[0];
    assert!(n1 >= log_num_interleaved_1);
    let log_msg_cols_1 = n1 - log_num_interleaved_1;
    let log_inv_rate_1 = config.log_inv_rates[1];
    let _t = std::time::Instant::now();
    let ntt_1 = AdditiveNttF128::standard(log_msg_cols_1 + log_inv_rate_1);
    // Borrow the folded evaluations directly: `ligero_commit` copies its
    // input into its own scratch codeword (`replicate_message_fill`), so the
    // previous `sc_prover.f().to_vec()` materialized a second 2^(n1) copy
    // (8 MiB at the ranked shape) on the timed path only to drop it after
    // the commit.
    let wtns_1 = ligero_commit_with_tree_view(
        sc_prover.f(),
        log_msg_cols_1,
        log_num_interleaved_1,
        log_inv_rate_1,
        &ntt_1,
        config.merkle_hash,
    );
    if trace {
        t_commits += _t.elapsed();
    }
    challenger.observe_bytes(&wtns_1.root());

    // OOD binding for the L1 commit: each sample evaluates f1's multilinear
    // extension at a random transcript point z ∈ F^{n1}, sends the claimed
    // value, and folds the claim `Σ_x f1(x)·eq(z,x) = y` into the running
    // sumcheck (introduce + glue). Binds the prover to a single codeword of
    // the interleaved list before any of L0's queries are drawn.
    let use_lazy_l1_ood = ranked_l1_lazy_ood_eq_enabled(
        config,
        log_n,
        n1,
        ood_count(1),
        sc_prover.f().len(),
        direct_fold8_mode,
    );
    {
        let _t = std::time::Instant::now();
        for _ in 0..ood_count(1) {
            let z = challenger.sample_f128_vec(n1);
            // Ranked L1 retains the equality as an LSB factor plus an exact
            // 11+7 tail split through the ordinary induced-basis introduce/glue
            // below. The exact selector chooses the incumbent full table for
            // every unsupported production geometry before transcript mutation.
            let (intro, y, factorized) = if use_lazy_l1_ood {
                let (intro, y) = sc_prover
                    .introduce_new_ood_factorized(&z)
                    .expect("ranked L1 lazy OOD preconditions changed after exact gate");
                (intro, y, true)
            } else {
                let eq_z = build_eq_table(&z);
                let (intro, y) = sc_prover.introduce_new_with_eval(eq_z);
                (intro, y, false)
            };
            challenger.observe_f128(y);
            ood_values.push(y);
            challenger.observe_f128(intro.u_0);
            challenger.observe_f128(intro.u_2);
            let beta = challenger.sample_f128();
            if factorized {
                sc_prover.glue_factorized_ood(beta);
            } else {
                sc_prover.glue(beta);
            }
        }
        if trace {
            t_ood += _t.elapsed();
        }
    }

    // Query-phase PoW grinding for L0: each ground bit substitutes for
    // ~1/log₂(1/(1−γ)) queries at this level (the Slim profile grinds 16
    // bits here). Verifier mirror checks the nonce; both then proceed to
    // sample query positions. (The proximity-gap shortfall is covered
    // separately by the fold-challenge grinds above.)
    let pow_nonce_0 = challenger.grind_pow(config.grinding_bits[0] as u32);
    let mut grinding_nonces: Vec<u64> = vec![pow_nonce_0];

    // Open L0; lane-fold weights = r_lane_fold.
    let num_queries_0 = config.queries[0];
    let queries_0 = sample_distinct_queries(challenger, l0_block_len, num_queries_0);
    let alpha_0 = challenger.sample_f128_vec(ceil_log2(num_queries_0));
    let use_c2 = lig_c2_enabled(use_lazy_l1_ood);
    let open_l0 = || {
        use rayon::prelude::*;
        rayon::join(
            || merkle_multi_proof_for(l0_tree, l0_block_len, &queries_0),
            || queries_0.par_iter().map(|&q| l0_row(q).to_vec()).collect::<Vec<Vec<F128>>>(),
        )
    };
    let _t = std::time::Instant::now();
    let ((merkle_proof_0, opened_rows_0), sparse_l0, full_l0) = if use_c2 {
        let l0_depth = if config.recursive_ks.first().copied() == Some(3) {
            3
        } else {
            2
        };
        if c2::w6_c2_open_enabled() {
            let ((dual, enforced, opened_rows), merkle_proof) = rayon::join(
                || {
                    c2::Dual::new_sync_with_opened_rows(
                        l0_depth,
                        n1 + log_inv_rate_0,
                        log_inv_rate_0,
                        &r_lane_fold,
                        &queries_0,
                        &alpha_0,
                        l0_row,
                    )
                },
                || merkle_multi_proof_for(l0_tree, l0_block_len, &queries_0),
            );
            ((merkle_proof, opened_rows), Some((dual, enforced)), None)
        } else {
            let (dual, opened) = rayon::join(
                || {
                    c2::Dual::new_sync(
                        l0_depth,
                        n1 + log_inv_rate_0,
                        log_inv_rate_0,
                        &r_lane_fold,
                        &queries_0,
                        &alpha_0,
                        l0_row,
                    )
                },
                open_l0,
            );
            (opened, Some(dual), None)
        }
    } else {
        let opened = open_l0();
        if trace {
            t_opens += _t.elapsed();
        }
        let sks_vks_n1 = eval_sk_at_vks(n1);
        let full = induce_sumcheck_poly_auto_with_ranked_msg(
            n1,
            log_inv_rate_0,
            &sks_vks_n1,
            &opened.1,
            &r_lane_fold,
            &queries_0,
            &alpha_0,
            sc_prover.f(),
        );
        (opened, None, Some(full))
    };
    if trace {
        eprintln!("  C2 selected={use_c2}");
    }
    if trace {
        t_induce += _t.elapsed();
    }

    // Built after the induce so the opened rows move into the proof instead
    // of being cloned (218 row Vecs at the ranked shape); the rows are dead
    // to the prover past `induce_sumcheck_poly_auto`.
    let initial_proof = RecursiveProof {
        opened_rows: opened_rows_0,
        merkle_proof: merkle_proof_0,
    };

    // Introduce + glue basis_0.
    let _t = std::time::Instant::now();
    let (mut pending_c2, intro_msg_0) = if let Some((dual, enforced)) = sparse_l0 {
        let (pending, msg) = c2::Pending::introduce(dual, enforced, &mut sc_prover);
        (Some(pending), msg)
    } else {
        let (basis, enforced, precomputed) = full_l0.expect("complete L0 induction");
        let msg = if let Some(msg) = precomputed {
            sc_prover.introduce_new_with_precomputed_msg(basis, enforced, msg)
        } else {
            sc_prover.introduce_new(basis, enforced)
        };
        (None, msg)
    };
    challenger.observe_f128(intro_msg_0.u_0);
    challenger.observe_f128(intro_msg_0.u_2);
    let beta_0 = challenger.sample_f128();
    if let Some(pending) = pending_c2.as_mut() {
        pending.glue(beta_0, &mut sc_prover);
    } else if use_lazy_l1_ood {
        sc_prover.glue_deferred_into_lazy_ood_fold(beta_0);
    } else {
        sc_prover.glue(beta_0);
    }
    if trace {
        t_intro_glue += _t.elapsed();
    }

    // Recursive levels — same as recursive_prover_inner from here.
    let mut wtns_prev = wtns_1;
    let mut recursive_roots: Vec<Hash> = vec![wtns_prev.root()];
    let mut recursive_proofs: Vec<RecursiveProof> = Vec::new();

    let mut level_rs = Vec::with_capacity(config.recursive_ks.iter().copied().max().unwrap_or(0));
    for i in 0..r {
        if i + 3 == r || (r < 3 && i == 0) {
            // Publish-path warm-up (x86 fd1b67de item 20): fire the
            // publisher's hook three levels before the end. From the last
            // two levels (about 0.1 ms here) its two renames were still
            // running when the publication renamed in the same directory,
            // and that rename then waited for them.
            // Proof-neutral; no-op unless the ranked publisher installed it.
            crate::spawn_publish_warm_hook();
        }
        let k_i = config.recursive_ks[i];
        level_rs.clear();
        let _t = std::time::Instant::now();
        for j in 0..k_i {
            // These folds fold level i+1's commitment — fold-challenge
            // grinding guards its proximity-gap term. Tapered per round:
            // round j needs (fold_bits − j) bits (see L0 loop).
            let bits = fold_bits(i + 1).saturating_sub(j as u32);
            if bits > 0 {
                fold_grinding_nonces.push(challenger.grind_pow(bits));
            }
            let ri = challenger.sample_f128();
            let msg = if let Some(pending) = pending_c2.as_mut() {
                // The last fold of the open: past it the prover reads only
                // `f` (the final `yr`) and the transcript, so the dual's
                // basis is never merged (see `c2::Pending::fold_terminal`).
                if i + 1 == r && j + 1 == k_i && c2::terminal_skip_enabled() {
                    let msg = pending.fold_terminal(ri, &mut sc_prover);
                    pending_c2 = None;
                    msg
                } else {
                    let (msg, complete) = pending.fold(ri, &mut sc_prover);
                    if complete {
                        pending_c2 = None;
                        if trace {
                            eprintln!("  C2 merged after fold 2");
                        }
                    }
                    msg
                }
            } else {
                sc_prover.fold(ri)
            };
            challenger.observe_f128(msg.u_0);
            challenger.observe_f128(msg.u_2);
            level_rs.push(ri);
        }
        assert!(
            pending_c2.is_none(),
            "C2 must merge before the next introduction"
        );
        if trace {
            t_sumcheck_folds += _t.elapsed();
        }

        if i == r - 1 {
            let yr = sc_prover.f().to_vec();
            for v in &yr {
                challenger.observe_f128(*v);
            }
            // PoW grinding for the last level before sampling its queries.
            let nonce_last = challenger.grind_pow(config.grinding_bits[i + 1] as u32);
            grinding_nonces.push(nonce_last);
            let num_queries_last = config.queries[i + 1];
            let queries_last =
                sample_distinct_queries(challenger, wtns_prev.block_len, num_queries_last);
            let _t = std::time::Instant::now();
            let (merkle_proof_last, opened_rows_last): (Vec<Hash>, Vec<Vec<F128>>) = if op_serial_opens_enabled() {
                (
                    merkle_multi_proof_for(wtns_prev.nodes(), wtns_prev.block_len, &queries_last),
                    queries_last.iter().map(|&q| wtns_prev.row(q).to_vec()).collect(),
                )
            } else {
                use rayon::prelude::*;
                rayon::join(
                    || merkle_multi_proof_for(wtns_prev.nodes(), wtns_prev.block_len, &queries_last),
                    || {
                        queries_last
                            .par_iter()
                            .map(|&q| wtns_prev.row(q).to_vec())
                            .collect()
                    },
                )
            };
            if trace {
                t_opens += _t.elapsed();
            }
            // Final open complete — recycle last recursive codeword/tree before
            // proof-object assembly (transcript copy etc.).
            crate::scratch::give_f128(std::mem::take(&mut wtns_prev.mat));
            crate::scratch::give_hash_tree(std::mem::take(&mut wtns_prev.tree));
            if trace {
                let total = t_total.elapsed();
                eprintln!("[lig-prove] total = {:.2} ms", total.as_secs_f64() * 1e3);
                eprintln!(
                    "  initial sumcheck (initial_k folds + SC build): {:.2} ms",
                    t_init_sumcheck.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  recursive commits (NTT + merkle):              {:.2} ms",
                    t_commits.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  opens (rows + multi-proof):                    {:.2} ms",
                    t_opens.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  induce_sumcheck_poly:                          {:.2} ms",
                    t_induce.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  sumcheck recursive folds:                      {:.2} ms",
                    t_sumcheck_folds.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  introduce_new + glue:                          {:.2} ms",
                    t_intro_glue.as_secs_f64() * 1e3
                );
                if !ood_values.is_empty() {
                    eprintln!(
                        "  OOD samples ({}): MLE evals + glue:            {:.2} ms",
                        ood_values.len(),
                        t_ood.as_secs_f64() * 1e3
                    );
                }
            }
            return LigeritoProof {
                initial_root,
                initial_proof,
                recursive_roots,
                recursive_proofs,
                final_proof: FinalProof {
                    yr,
                    opened_rows: opened_rows_last,
                    merkle_proof: merkle_proof_last,
                },
                sumcheck_transcript: std::mem::take(&mut sc_prover.transcript),
                grinding_nonces,
                ood_values,
                fold_grinding_nonces,
            };
        }

        let n_next = sc_prover.f().len().trailing_zeros() as usize;
        let log_num_interleaved_next = config.recursive_ks[i + 1];
        assert!(n_next >= log_num_interleaved_next);
        let log_msg_cols_next = n_next - log_num_interleaved_next;
        let log_inv_rate_next = config.log_inv_rates[i + 2];
        let _t = std::time::Instant::now();
        let ntt_next = AdditiveNttF128::standard(log_msg_cols_next + log_inv_rate_next);
        // Same borrow-instead-of-copy as the wtns_1 commit above.
        let wtns_next = ligero_commit(
            sc_prover.f(),
            log_msg_cols_next,
            log_num_interleaved_next,
            log_inv_rate_next,
            &ntt_next,
            config.merkle_hash,
        );
        if trace {
            t_commits += _t.elapsed();
        }
        let root_next = wtns_next.root();
        challenger.observe_bytes(&root_next);
        recursive_roots.push(root_next);

        // OOD binding for the L_{i+2} commit (same as the L1 block above).
        // Ranked L2/L3/L4 keep this equality factorized across the prior-level
        // opening and let the next recursive fold consume it. L2 retains the
        // original 11+4 split, L3 uses 10+2, and exact L4 uses 8+1 plus a
        // two-chunk serial consumer. Later, unsupported, and rollback shapes
        // stay on the materialized incumbent.
        let use_lazy_l2_ood = ranked_l2_lazy_ood_eq_enabled(
            config,
            log_n,
            i,
            n_next,
            ood_count(i + 2),
            sc_prover.f().len(),
            config.queries[i + 1],
            config.log_inv_rates[i + 1],
            direct_fold8_mode,
        );
        let use_lazy_l3_ood = ranked_l3_lazy_ood_eq_enabled(
            config,
            log_n,
            i,
            n_next,
            ood_count(i + 2),
            sc_prover.f().len(),
            config.queries[i + 1],
            config.log_inv_rates[i + 1],
            direct_fold8_mode,
        );
        let use_lazy_l4_ood = ranked_l4_lazy_ood_eq_enabled(
            config,
            log_n,
            i,
            n_next,
            ood_count(i + 2),
            sc_prover.f().len(),
            config.queries[i + 1],
            config.log_inv_rates[i + 1],
            direct_fold8_mode,
        );
        debug_assert!((use_lazy_l2_ood as u8 + use_lazy_l3_ood as u8 + use_lazy_l4_ood as u8) <= 1);
        {
            let _t = std::time::Instant::now();
            for _ in 0..ood_count(i + 2) {
                let z = challenger.sample_f128_vec(n_next);
                let (intro, y, factorized) = if use_lazy_l2_ood {
                    let (intro, y) = sc_prover
                        .introduce_new_ood_factorized(&z)
                        .expect("ranked L2 lazy OOD preconditions changed after exact gate");
                    (intro, y, true)
                } else if use_lazy_l3_ood {
                    let (intro, y) = sc_prover
                        .introduce_new_ood_factorized_with_low_bits(&z, 10)
                        .expect("ranked L3 lazy OOD preconditions changed after exact gate");
                    (intro, y, true)
                } else if use_lazy_l4_ood {
                    let (intro, y) = sc_prover
                        .introduce_new_ood_factorized_with_low_bits(&z, 8)
                        .expect("ranked L4 lazy OOD preconditions changed after exact gate");
                    (intro, y, true)
                } else {
                    // Micro-stack: the PMULL two-lane kernel builder is an
                    // exact drop-in for the generic one (byte-equality proven
                    // by `optimized_eq_table_matches_generic_bytes`).
                    // FLOCK_NO_MICRO_STACK=1 restores the generic builder.
                    let eq_z = if crate::micro_stack_enabled() {
                        crate::lincheck::build_eq_table_optimized(&z)
                    } else {
                        build_eq_table(&z)
                    };
                    let (intro, y) = if ood_eq_pair_sum_enabled() {
                        sc_prover.introduce_new_with_eval_eq(eq_z, z[0])
                    } else {
                        sc_prover.introduce_new_with_eval(eq_z)
                    };
                    (intro, y, false)
                };
                challenger.observe_f128(y);
                ood_values.push(y);
                challenger.observe_f128(intro.u_0);
                challenger.observe_f128(intro.u_2);
                let beta = challenger.sample_f128();
                if factorized {
                    sc_prover.glue_factorized_ood(beta);
                } else {
                    sc_prover.glue(beta);
                }
            }
            if trace {
                t_ood += _t.elapsed();
            }
        }

        // PoW grinding for this iteration's query phase.
        let nonce_i = challenger.grind_pow(config.grinding_bits[i + 1] as u32);
        grinding_nonces.push(nonce_i);
        let num_queries_i = config.queries[i + 1];
        let queries_i = sample_distinct_queries(challenger, wtns_prev.block_len, num_queries_i);
        let alpha_i = challenger.sample_f128_vec(ceil_log2(num_queries_i));
        let use_deep_c2 = use_c2
            && config.recursive_ks.get(i + 1).copied() == Some(3)
            && n_next > 3;
        let open_i = || {
            use rayon::prelude::*;
            if op_serial_opens_enabled() {
                return (
                    merkle_multi_proof_for(wtns_prev.nodes(), wtns_prev.block_len, &queries_i),
                    queries_i.iter().map(|&q| wtns_prev.row(q).to_vec()).collect::<Vec<Vec<F128>>>(),
                );
            }
            rayon::join(
                || merkle_multi_proof_for(wtns_prev.nodes(), wtns_prev.block_len, &queries_i),
                || {
                    queries_i
                        .par_iter()
                        .map(|&q| wtns_prev.row(q).to_vec())
                        .collect::<Vec<Vec<F128>>>()
                },
            )
        };
        let _t = std::time::Instant::now();
        let ((merkle_proof_i, opened_rows_i), sparse_deep_i) = if use_deep_c2 {
            if c2::w7_screc_enabled() && c2::w6_c2_open_enabled() {
                let dual_with_rows = || {
                    c2::Dual::new_sync_with_opened_rows(
                        3,
                        n_next + config.log_inv_rates[i + 1],
                        config.log_inv_rates[i + 1],
                        &level_rs,
                        &queries_i,
                        &alpha_i,
                        |q| wtns_prev.row(q),
                    )
                };
                let merkle_i = || {
                    merkle_multi_proof_for(wtns_prev.nodes(), wtns_prev.block_len, &queries_i)
                };
                let ((dual, enforced, opened_rows), merkle_proof) =
                    if n_next <= SMALL_SERIAL_MAX_LOG_STATE && crate::small_serial_enabled() {
                        (dual_with_rows(), merkle_i())
                    } else {
                        rayon::join(dual_with_rows, merkle_i)
                    };
                ((merkle_proof, opened_rows), Some((dual, enforced)))
            } else {
                let dual_i = || {
                    c2::Dual::new_sync(
                        3,
                        n_next + config.log_inv_rates[i + 1],
                        config.log_inv_rates[i + 1],
                        &level_rs,
                        &queries_i,
                        &alpha_i,
                        |q| wtns_prev.row(q),
                    )
                };
                // Small levels (`FLOCK_NO_SMALL_SERIAL=1` kills): the dual and the
                // opening are a few microseconds each from the 2^15-state level
                // down, so they run one after the other on this thread instead
                // of as a Rayon join. Same two computations, same results.
                let (dual, opened) =
                    if n_next <= SMALL_SERIAL_MAX_LOG_STATE && crate::small_serial_enabled() {
                        (dual_i(), open_i())
                    } else {
                        rayon::join(dual_i, open_i)
                    };
                (opened, Some(dual))
            }
        } else {
            (open_i(), None)
        };
        if trace {
            t_opens += _t.elapsed();
        }
        // Rows + multi-proof are owned copies now. Prior-level codeword mat and
        // Merkle tree are dead through induce/intro-glue; recycle before induce
        // so they do not stack under wtns_next (already committed) + induce temps.
        // Bit-identical: no further reads of wtns_prev.mat/tree this iteration.
        crate::scratch::give_f128(std::mem::take(&mut wtns_prev.mat));
        // Recycle the intermediate level's flat tree through the same pool the
        // final level uses (see the `give_hash_tree` above the trace block):
        // dropping it here returned multi-MiB of resident pages to the OS that
        // the next prove's `take_hash_tree` then re-faulted in. Allocation-only
        // and transcript-invariant by construction — the tree is dead per the
        // note above, so no read of it can observe the pool.
        // A/B-CONTROL: FLOCK_NO_TREE_POOL_FULL=1 (exact '1') restores the
        // incumbent drop.
        if crate::scratch::tree_pool_full_enabled() {
            crate::scratch::give_hash_tree(std::mem::take(&mut wtns_prev.tree));
        } else {
            wtns_prev.tree = Vec::new();
        }
        let full_deep_i = if sparse_deep_i.is_none() {
            let use_l2_pruned_sparse_ntt = ranked_l2_pruned_sparse_ntt_enabled(
                config,
                log_n,
                i,
                n_next,
                sc_prover.f().len(),
                level_rs.len(),
                queries_i.len(),
                config.log_inv_rates[i + 1],
                alpha_i.len(),
                direct_fold8_mode,
            );
            let _t = std::time::Instant::now();
            let induced =
                if n_next == 16 && config.log_inv_rates[i + 1] == 2 && queries_i.len() == 106 {
                    induce_sumcheck_poly_via_ntt(
                        n_next,
                        config.log_inv_rates[i + 1],
                        &opened_rows_i,
                        &level_rs,
                        &queries_i,
                        &alpha_i,
                    )
                } else if use_l2_pruned_sparse_ntt {
                    let log_d = n_next + config.log_inv_rates[i + 1];
                    let prefix_k = 8usize.min(log_d - 3);
                    let use_l2_fused_densify = ranked_l2_fused_densify_enabled(
                        use_l2_pruned_sparse_ntt,
                        log_d,
                        prefix_k,
                        queries_i.len(),
                    );
                    let use_l2_fused_final5 = ranked_l2_fused_final5_enabled(
                        use_l2_fused_densify,
                        log_d,
                        prefix_k,
                        queries_i.len(),
                    );
                    let use_l2_factored_final5 = ranked_l2_factored_final5_enabled(
                        use_l2_fused_final5,
                        log_d,
                        prefix_k,
                        queries_i.len(),
                    );
                    induce_sumcheck_poly_via_pruned_rate8_ntt(
                        n_next,
                        config.log_inv_rates[i + 1],
                        &opened_rows_i,
                        &level_rs,
                        &queries_i,
                        &alpha_i,
                        use_l2_fused_densify,
                        use_l2_fused_final5,
                        use_l2_factored_final5,
                    )
                } else {
                    let sks_vks_i = eval_sk_at_vks(n_next);
                    induce_sumcheck_poly(
                        n_next,
                        &sks_vks_i,
                        &opened_rows_i,
                        &level_rs,
                        &queries_i,
                        &alpha_i,
                    )
                };
            if trace {
                t_induce += _t.elapsed();
            }
            Some(induced)
        } else {
            if trace {
                t_induce += _t.elapsed();
            }
            None
        };

        // Pushed after the induce so the opened rows move instead of being
        // cloned; they are dead to the prover past the induce call.
        recursive_proofs.push(RecursiveProof {
            opened_rows: opened_rows_i,
            merkle_proof: merkle_proof_i,
        });

        let _t = std::time::Instant::now();
        let intro_msg_i = if let Some((dual, enforced_sum_i)) = sparse_deep_i {
            let (pending, msg) = c2::Pending::introduce(dual, enforced_sum_i, &mut sc_prover);
            pending_c2 = Some(pending);
            msg
        } else {
            let (basis_i_induced, enforced_sum_i) = full_deep_i.expect("deep induction");
            sc_prover.introduce_new(basis_i_induced, enforced_sum_i)
        };
        challenger.observe_f128(intro_msg_i.u_0);
        challenger.observe_f128(intro_msg_i.u_2);
        let beta_i = challenger.sample_f128();
        if let Some(pending) = pending_c2.as_mut() {
            pending.glue(beta_i, &mut sc_prover);
        } else if use_lazy_l2_ood || use_lazy_l3_ood || use_lazy_l4_ood {
            sc_prover.glue_deferred_into_lazy_ood_fold(beta_i);
        } else {
            sc_prover.glue(beta_i);
        }
        if trace {
            t_intro_glue += _t.elapsed();
        }

        wtns_prev = wtns_next;
    }

    unreachable!()
}

/// Succinct verifier for [`recursive_prover_with_basis`]: instead of accepting
/// a dense `b_initial: &[F128]` (which would be ~16 MB at m=29), accepts a
/// **closure** `eval_b` that evaluates `b_initial(point)` at any multilinear
/// point. The verifier calls `eval_b` only `yr.len()` times (at the residual)
/// — typically a few dozen times, not 2^L. Use this from
/// `pcs::verify_opening_batch_ligerito_mixed` where the closure is built from
/// `ring_switch::verify_succinct` outputs + PD claim points.
///
/// `log_n` is the original packed-witness log size (= b_initial's logical dim).
#[allow(clippy::too_many_arguments)]
pub fn recursive_verifier_with_basis_succinct<Ch, F>(
    config: &VerifierConfig,
    proof: &LigeritoProof,
    log_n: usize,
    target: F128,
    expected_initial_root: &Hash,
    eval_b_residual: F,
    challenger: &mut Ch,
) -> bool
where
    Ch: Challenger,
    // Called ONCE at the residual check with the full ris and yr_log_n.
    // Returns 2^yr_log_n values: eval_b(ris ++ y_bits) for y ∈ [0, 2^yr_log_n).
    // This API allows callers to amortize prefix work across yr positions
    // (e.g. ring_switch::eval_rs_eq_prefix + finish_from_prefix).
    F: Fn(&[F128], usize) -> Vec<F128>,
{
    let trace = crate::env_once_sweep!(std::env::var("LIG_VERIFY_TRACE").is_ok());
    let mut t_merkle = std::time::Duration::ZERO;
    let mut t_sample_q = std::time::Duration::ZERO;
    let mut t_enforced = std::time::Duration::ZERO;
    let mut t_residual = std::time::Duration::ZERO;
    let mut t_evalb = std::time::Duration::ZERO;
    let t_start = std::time::Instant::now();

    let initial_k = config.initial_k;
    let r = config.recursive_steps;
    if r < 1 || config.recursive_ks.len() != r || config.log_inv_rates.len() != r + 1 {
        return false;
    }
    if &proof.initial_root != expected_initial_root {
        return false;
    }

    challenger.observe_label(b"flock-ligerito-basis-v0");
    challenger.observe_f128(target);
    challenger.observe_bytes(&proof.initial_root);

    let log_inv_rate_0 = config.log_inv_rates[0];
    let log_msg_cols_0 = log_n - initial_k;
    let block_len_0 = 1usize << (log_msg_cols_0 + log_inv_rate_0);
    let num_interleaved_0 = 1usize << initial_k;

    let mut t_r = target;
    let mut tx_idx = 0usize;
    if tx_idx >= proof.sumcheck_transcript.len() {
        return false;
    }
    let start_msg = proof.sumcheck_transcript[tx_idx];
    tx_idx += 1;
    challenger.observe_f128(start_msg.u_0);
    challenger.observe_f128(start_msg.u_2);
    let mut running_quad = RoundQuad::from_msg(start_msg, t_r);

    let fold_bits =
        |lvl: usize| -> u32 { config.fold_grinding_bits.get(lvl).copied().unwrap_or(0) as u32 };
    let ood_count = |lvl: usize| -> usize { config.ood_samples.get(lvl).copied().unwrap_or(0) };
    if config.ood_samples.first().copied().unwrap_or(0) != 0 {
        return false; // L0 must be bound by the opening's own eval claim
    }
    let mut fold_nonce_idx = 0usize;
    let mut ood_idx = 0usize;
    // OOD claims glued into the running sumcheck: each contributes
    // `beta · Π_b eq(z_b, r_b) · eq(z_tail, ·)` at the residual.
    struct OodCtx {
        z: Vec<F128>,
        ris_start: usize,
        beta: F128,
    }
    let mut ood_ctxs: Vec<OodCtx> = Vec::new();

    let mut r_lane_fold = Vec::with_capacity(initial_k);
    for j in 0..initial_k {
        // Fold-challenge PoW mirror (L0's lane folds), tapered per round to
        // (fold_bits − j) — see the prover's L0 loop.
        let bits = fold_bits(0).saturating_sub(j as u32);
        if bits > 0 {
            if fold_nonce_idx >= proof.fold_grinding_nonces.len() {
                return false;
            }
            if !challenger.verify_pow(proof.fold_grinding_nonces[fold_nonce_idx], bits) {
                return false;
            }
            fold_nonce_idx += 1;
        }
        let ri = challenger.sample_f128();
        r_lane_fold.push(ri);
        t_r = running_quad.eval(ri);
        if tx_idx >= proof.sumcheck_transcript.len() {
            return false;
        }
        let msg = proof.sumcheck_transcript[tx_idx];
        tx_idx += 1;
        challenger.observe_f128(msg.u_0);
        challenger.observe_f128(msg.u_2);
        running_quad = RoundQuad::from_msg(msg, t_r);
    }

    if proof.recursive_roots.is_empty() {
        return false;
    }
    let root_1 = proof.recursive_roots[0];
    challenger.observe_bytes(&root_1);

    // OOD binding mirror for the L1 commit: sample z, read the claimed
    // evaluation from the proof, and glue the claim into the running
    // sumcheck exactly like the prover.
    for _ in 0..ood_count(1) {
        let z = challenger.sample_f128_vec(log_n - initial_k);
        if ood_idx >= proof.ood_values.len() {
            return false;
        }
        let y = proof.ood_values[ood_idx];
        ood_idx += 1;
        challenger.observe_f128(y);
        if tx_idx >= proof.sumcheck_transcript.len() {
            return false;
        }
        let intro_msg = proof.sumcheck_transcript[tx_idx];
        tx_idx += 1;
        challenger.observe_f128(intro_msg.u_0);
        challenger.observe_f128(intro_msg.u_2);
        let intro_quad = RoundQuad::from_msg(intro_msg, y);
        let beta = challenger.sample_f128();
        running_quad = RoundQuad::fold(&running_quad, &intro_quad, beta);
        t_r += beta * y;
        ood_ctxs.push(OodCtx {
            z,
            ris_start: initial_k,
            beta,
        });
    }

    // PoW grinding check for L0's query phase. With grinding_bits[0]=0 this
    // is a no-op (still absorbs the 0 nonce so the FS state matches the
    // prover side).
    let mut nonce_idx = 0usize;
    if nonce_idx >= proof.grinding_nonces.len() {
        return false;
    }
    if !challenger.verify_pow(
        proof.grinding_nonces[nonce_idx],
        config.grinding_bits[0] as u32,
    ) {
        return false;
    }
    nonce_idx += 1;

    let num_queries_0 = config.queries[0];
    let _t = std::time::Instant::now();
    let queries_0 = sample_distinct_queries(challenger, block_len_0, num_queries_0);
    if trace {
        t_sample_q += _t.elapsed();
    }
    let alpha_0 = challenger.sample_f128_vec(ceil_log2(num_queries_0));
    let _t = std::time::Instant::now();
    if !verify_level_opens(
        &proof.initial_root,
        block_len_0,
        &queries_0,
        &proof.initial_proof.opened_rows,
        num_interleaved_0,
        &proof.initial_proof.merkle_proof,
        config.merkle_hash,
    ) {
        return false;
    }
    if trace {
        t_merkle += _t.elapsed();
    }

    // Compute enforced_sum cheaply at intro time. The induced basis poly's
    // residual evaluations are deferred to the final check (succinct path —
    // see `induce_sumcheck_evaluate_at_residual`).
    let n1 = log_n - initial_k;
    let _t = std::time::Instant::now();
    let enforced_sum_0 = induce_sumcheck_enforced_sum(
        &proof.initial_proof.opened_rows,
        &r_lane_fold,
        &queries_0,
        &alpha_0,
    );
    if trace {
        t_enforced += _t.elapsed();
    }

    if tx_idx >= proof.sumcheck_transcript.len() {
        return false;
    }
    let intro_msg_0 = proof.sumcheck_transcript[tx_idx];
    tx_idx += 1;
    challenger.observe_f128(intro_msg_0.u_0);
    challenger.observe_f128(intro_msg_0.u_2);
    let intro_quad_0 = RoundQuad::from_msg(intro_msg_0, enforced_sum_0);
    let beta_0 = challenger.sample_f128();
    running_quad = RoundQuad::fold(&running_quad, &intro_quad_0, beta_0);
    t_r += beta_0 * enforced_sum_0;

    // Per-level induced-basis evaluation context — small (no dense vec).
    struct LevelCtx {
        log_msg_cols: usize,
        queries: Vec<usize>,
        alpha: Vec<F128>, // ⌈log₂ Q⌉ field elements (eq-tensor combination)
        ris_start: usize,
        beta: F128,
    }
    let mut level_ctxs: Vec<LevelCtx> = vec![LevelCtx {
        log_msg_cols: n1,
        queries: queries_0.clone(),
        alpha: alpha_0,
        ris_start: initial_k,
        beta: beta_0,
    }];
    let mut ris: Vec<F128> = r_lane_fold.clone();

    let mut prev_root = root_1;
    let mut prev_log_num_interleaved = config.recursive_ks[0];
    let mut prev_log_msg_cols = n1 - prev_log_num_interleaved;
    let mut prev_log_inv_rate = config.log_inv_rates[1];
    let mut next_root_idx = 1usize;
    let mut recursive_proof_idx = 0usize;
    let mut n_current = n1;

    for i in 0..r {
        let k_i = config.recursive_ks[i];
        if n_current < k_i {
            return false;
        }
        let mut level_rs = Vec::with_capacity(k_i);
        for j in 0..k_i {
            // Fold-challenge PoW mirror (level i+1's folds), tapered per round
            // to (fold_bits − j) — see the prover's L0 loop.
            let bits = fold_bits(i + 1).saturating_sub(j as u32);
            if bits > 0 {
                if fold_nonce_idx >= proof.fold_grinding_nonces.len() {
                    return false;
                }
                if !challenger.verify_pow(proof.fold_grinding_nonces[fold_nonce_idx], bits) {
                    return false;
                }
                fold_nonce_idx += 1;
            }
            let ri = challenger.sample_f128();
            ris.push(ri);
            level_rs.push(ri);
            t_r = running_quad.eval(ri);
            if tx_idx >= proof.sumcheck_transcript.len() {
                return false;
            }
            let msg = proof.sumcheck_transcript[tx_idx];
            tx_idx += 1;
            challenger.observe_f128(msg.u_0);
            challenger.observe_f128(msg.u_2);
            running_quad = RoundQuad::from_msg(msg, t_r);
        }
        n_current -= k_i;

        if i == r - 1 {
            if tx_idx != proof.sumcheck_transcript.len() {
                return false;
            }
            if ood_idx != proof.ood_values.len()
                || fold_nonce_idx != proof.fold_grinding_nonces.len()
            {
                return false;
            }
            let yr = &proof.final_proof.yr;
            if yr.len() != 1 << n_current {
                return false;
            }
            for v in yr {
                challenger.observe_f128(*v);
            }
            // PoW grinding check for last level's query phase.
            if nonce_idx >= proof.grinding_nonces.len() {
                return false;
            }
            if !challenger.verify_pow(
                proof.grinding_nonces[nonce_idx],
                config.grinding_bits[i + 1] as u32,
            ) {
                return false;
            }
            // (last nonce — nonce_idx is not advanced past it)

            let prev_block_len = 1usize << (prev_log_msg_cols + prev_log_inv_rate);
            let prev_num_interleaved = 1usize << prev_log_num_interleaved;
            let num_queries_last = config.queries[i + 1];
            let _t = std::time::Instant::now();
            let queries_last =
                sample_distinct_queries(challenger, prev_block_len, num_queries_last);
            // Basis-induction challenge for the LAST commitment. Sampled here —
            // after `yr` was observed (top of this branch) and the queries are
            // fixed — so a forged `yr` cannot be adapted to it. Mirrors `alpha_i`
            // at every non-final level (see ~line 3377).
            let alpha_last = challenger.sample_f128_vec(ceil_log2(num_queries_last));
            if trace {
                t_sample_q += _t.elapsed();
            }
            let _t = std::time::Instant::now();
            if !verify_level_opens(
                &prev_root,
                prev_block_len,
                &queries_last,
                &proof.final_proof.opened_rows,
                prev_num_interleaved,
                &proof.final_proof.merkle_proof,
                config.merkle_hash,
            ) {
                return false;
            }
            if trace {
                t_merkle += _t.elapsed();
            }

            // Bind the LAST commitment to `yr`. Every non-final level folds its
            // opened rows into the running sumcheck via induce_sumcheck; the
            // final level used to only Merkle-check its opened rows, leaving `yr`
            // (the claimed final message) constrained by a single scalar equation
            // — so a malicious prover could solve for a `yr` that opens the
            // commitment to an arbitrary value. We add the same proximity tie as
            // the other levels: `enforced_sum_last` is the α-weighted lane-fold
            // of the (Merkle-bound) opened rows, batched into `t_r` with a fresh
            // `beta_last`; its induced basis is already at the residual dimension
            // (zero further folds), so it joins `combined` below via this
            // LevelCtx. With `alpha_last` drawn after `yr`, the batched check now
            // forces `yr` to agree with the committed codeword at every queried
            // column (multilinear Schwartz–Zippel), restoring binding.
            let enforced_sum_last = induce_sumcheck_enforced_sum(
                &proof.final_proof.opened_rows,
                &level_rs,
                &queries_last,
                &alpha_last,
            );
            let beta_last = challenger.sample_f128();
            t_r += beta_last * enforced_sum_last;
            level_ctxs.push(LevelCtx {
                log_msg_cols: n_current,
                queries: queries_last.clone(),
                alpha: alpha_last,
                ris_start: ris.len(),
                beta: beta_last,
            });

            // Succinct residual check: per-level induced basis evaluations
            // via closed-form (no dense materialization).
            let yr_len = yr.len();
            let yr_log_n = n_current;

            let _t = std::time::Instant::now();
            let induced_residuals: Vec<Vec<F128>> = level_ctxs
                .iter()
                .map(|ctx| {
                    let sks_vks = eval_sk_at_vks(ctx.log_msg_cols);
                    let ris_for_basis =
                        &ris[ctx.ris_start..ctx.ris_start + ctx.log_msg_cols - yr_log_n];
                    induce_sumcheck_evaluate_at_residual(
                        ctx.log_msg_cols,
                        &sks_vks,
                        &ctx.queries,
                        &ctx.alpha,
                        ris_for_basis,
                        yr_log_n,
                    )
                })
                .collect();
            if trace {
                t_residual += _t.elapsed();
            }
            for resid in &induced_residuals {
                if resid.len() != yr_len {
                    return false;
                }
            }

            // OOD bases: closed-form residual. An eq(z, ·) basis introduced
            // at dim |z| and folded by the subsequent challenges contributes
            // `beta · Π_b eq(z_b, r_b)` times the eq table on z's unfolded
            // tail (char-2 eq factor: 1 + a + b).
            let mut ood_residuals: Vec<Vec<F128>> = Vec::with_capacity(ood_ctxs.len());
            for ctx in &ood_ctxs {
                if ctx.z.len() < yr_log_n || ctx.ris_start + (ctx.z.len() - yr_log_n) > ris.len() {
                    return false;
                }
                let folded = ctx.z.len() - yr_log_n;
                let mut scalar = ctx.beta;
                for b in 0..folded {
                    scalar *= F128::ONE + ctx.z[b] + ris[ctx.ris_start + b];
                }
                let mut tail = build_eq_table(&ctx.z[folded..]);
                for v in tail.iter_mut() {
                    *v *= scalar;
                }
                ood_residuals.push(tail);
            }

            // Batch-evaluate b at all yr positions in one call so the
            // caller can amortize prefix work (e.g. ring_switch tensor prefix).
            let _te = std::time::Instant::now();
            let evb_vec = eval_b_residual(&ris, yr_log_n);
            if trace {
                t_evalb += _te.elapsed();
            }
            if evb_vec.len() != yr_len {
                return false;
            }
            let mut inner = F128::ZERO;
            let _t = std::time::Instant::now();
            for y in 0..yr_len {
                let mut combined_y = evb_vec[y];
                for (k, residual) in induced_residuals.iter().enumerate() {
                    combined_y += level_ctxs[k].beta * residual[y];
                }
                for resid in &ood_residuals {
                    combined_y += resid[y];
                }
                inner += yr[y] * combined_y;
            }
            if trace {
                t_residual += _t.elapsed();
            }
            if trace {
                let total = t_start.elapsed();
                eprintln!("[lig-verify] total = {:.2} ms", total.as_secs_f64() * 1e3);
                eprintln!(
                    "  merkle multi-proofs:       {:.2} ms",
                    t_merkle.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  sample_distinct_queries:   {:.2} ms",
                    t_sample_q.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  enforced_sum (eq+dot):     {:.2} ms",
                    t_enforced.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  residual basis eval:       {:.2} ms",
                    t_residual.as_secs_f64() * 1e3
                );
                eprintln!(
                    "  eval_b (yr_len positions): {:.2} ms",
                    t_evalb.as_secs_f64() * 1e3
                );
            }
            return inner == t_r;
        }

        if next_root_idx >= proof.recursive_roots.len() {
            return false;
        }
        let root_next = proof.recursive_roots[next_root_idx];
        next_root_idx += 1;
        challenger.observe_bytes(&root_next);

        // OOD binding mirror for the L_{i+2} commit.
        for _ in 0..ood_count(i + 2) {
            let z = challenger.sample_f128_vec(n_current);
            if ood_idx >= proof.ood_values.len() {
                return false;
            }
            let y = proof.ood_values[ood_idx];
            ood_idx += 1;
            challenger.observe_f128(y);
            if tx_idx >= proof.sumcheck_transcript.len() {
                return false;
            }
            let intro_msg = proof.sumcheck_transcript[tx_idx];
            tx_idx += 1;
            challenger.observe_f128(intro_msg.u_0);
            challenger.observe_f128(intro_msg.u_2);
            let intro_quad = RoundQuad::from_msg(intro_msg, y);
            let beta = challenger.sample_f128();
            running_quad = RoundQuad::fold(&running_quad, &intro_quad, beta);
            t_r += beta * y;
            ood_ctxs.push(OodCtx {
                z,
                ris_start: ris.len(),
                beta,
            });
        }

        // PoW grinding check for this iteration's query phase.
        if nonce_idx >= proof.grinding_nonces.len() {
            return false;
        }
        if !challenger.verify_pow(
            proof.grinding_nonces[nonce_idx],
            config.grinding_bits[i + 1] as u32,
        ) {
            return false;
        }
        nonce_idx += 1;

        let prev_block_len = 1usize << (prev_log_msg_cols + prev_log_inv_rate);
        let prev_num_interleaved = 1usize << prev_log_num_interleaved;
        let num_queries_i = config.queries[i + 1];
        let _t = std::time::Instant::now();
        let queries_i = sample_distinct_queries(challenger, prev_block_len, num_queries_i);
        if trace {
            t_sample_q += _t.elapsed();
        }
        let alpha_i = challenger.sample_f128_vec(ceil_log2(num_queries_i));
        if recursive_proof_idx >= proof.recursive_proofs.len() {
            return false;
        }
        let rp = &proof.recursive_proofs[recursive_proof_idx];
        recursive_proof_idx += 1;
        let _t = std::time::Instant::now();
        if !verify_level_opens(
            &prev_root,
            prev_block_len,
            &queries_i,
            &rp.opened_rows,
            prev_num_interleaved,
            &rp.merkle_proof,
            config.merkle_hash,
        ) {
            return false;
        }
        if trace {
            t_merkle += _t.elapsed();
        }

        let _t = std::time::Instant::now();
        let enforced_sum_i =
            induce_sumcheck_enforced_sum(&rp.opened_rows, &level_rs, &queries_i, &alpha_i);
        if trace {
            t_enforced += _t.elapsed();
        }

        if tx_idx >= proof.sumcheck_transcript.len() {
            return false;
        }
        let intro_msg_i = proof.sumcheck_transcript[tx_idx];
        tx_idx += 1;
        challenger.observe_f128(intro_msg_i.u_0);
        challenger.observe_f128(intro_msg_i.u_2);
        let intro_quad_i = RoundQuad::from_msg(intro_msg_i, enforced_sum_i);
        let beta_i = challenger.sample_f128();
        running_quad = RoundQuad::fold(&running_quad, &intro_quad_i, beta_i);
        t_r += beta_i * enforced_sum_i;
        level_ctxs.push(LevelCtx {
            log_msg_cols: n_current,
            queries: queries_i.clone(),
            alpha: alpha_i,
            ris_start: ris.len(),
            beta: beta_i,
        });

        prev_root = root_next;
        let k_next = config.recursive_ks[i + 1];
        if n_current < k_next {
            return false;
        }
        prev_log_num_interleaved = k_next;
        prev_log_msg_cols = n_current - k_next;
        prev_log_inv_rate = config.log_inv_rates[i + 2];
    }

    unreachable!()
}

/// Verifier for [`recursive_prover_with_basis`]. Caller supplies the basis
/// `b_initial` recomputed locally (typically from the combined claims) and
/// `target`. Also supplies the L0 root (from the upstream `Commitment`).
#[allow(clippy::too_many_arguments)]
pub fn recursive_verifier_with_basis<Ch: Challenger>(
    config: &VerifierConfig,
    proof: &LigeritoProof,
    b_initial: &[F128],
    target: F128,
    expected_initial_root: &Hash,
    challenger: &mut Ch,
) -> bool {
    let log_n = b_initial.len().trailing_zeros() as usize;
    let initial_k = config.initial_k;
    let r = config.recursive_steps;

    if r < 1 || config.recursive_ks.len() != r || config.log_inv_rates.len() != r + 1 {
        return false;
    }
    if b_initial.len() != 1usize << log_n {
        return false;
    }
    if &proof.initial_root != expected_initial_root {
        return false;
    }

    challenger.observe_label(b"flock-ligerito-basis-v0");
    challenger.observe_f128(target);
    challenger.observe_bytes(&proof.initial_root);

    let log_inv_rate_0 = config.log_inv_rates[0];
    let log_msg_cols_0 = log_n - initial_k;
    let block_len_0 = 1usize << (log_msg_cols_0 + log_inv_rate_0);
    let num_interleaved_0 = 1usize << initial_k;

    // Replay sumcheck: start msg → initial_k folds.
    let mut t_r = target;
    let mut tx_idx = 0usize;
    if tx_idx >= proof.sumcheck_transcript.len() {
        return false;
    }
    let start_msg = proof.sumcheck_transcript[tx_idx];
    tx_idx += 1;
    challenger.observe_f128(start_msg.u_0);
    challenger.observe_f128(start_msg.u_2);
    let mut running_quad = RoundQuad::from_msg(start_msg, t_r);

    let fold_bits =
        |lvl: usize| -> u32 { config.fold_grinding_bits.get(lvl).copied().unwrap_or(0) as u32 };
    let ood_count = |lvl: usize| -> usize { config.ood_samples.get(lvl).copied().unwrap_or(0) };
    if config.ood_samples.first().copied().unwrap_or(0) != 0 {
        return false; // L0 must be bound by the opening's own eval claim
    }
    let mut fold_nonce_idx = 0usize;
    let mut ood_idx = 0usize;
    // OOD eq bases glued into the running sumcheck, accumulated as
    // (dense eq table, ris_start, beta) and added at the residual check.
    let mut ood_bases: Vec<(Vec<F128>, usize, F128)> = Vec::new();

    let mut r_lane_fold = Vec::with_capacity(initial_k);
    for j in 0..initial_k {
        // Fold-challenge PoW mirror (L0's lane folds), tapered per round to
        // (fold_bits − j) — see the prover's L0 loop.
        let bits = fold_bits(0).saturating_sub(j as u32);
        if bits > 0 {
            if fold_nonce_idx >= proof.fold_grinding_nonces.len() {
                return false;
            }
            if !challenger.verify_pow(proof.fold_grinding_nonces[fold_nonce_idx], bits) {
                return false;
            }
            fold_nonce_idx += 1;
        }
        let ri = challenger.sample_f128();
        r_lane_fold.push(ri);
        t_r = running_quad.eval(ri);
        if tx_idx >= proof.sumcheck_transcript.len() {
            return false;
        }
        let msg = proof.sumcheck_transcript[tx_idx];
        tx_idx += 1;
        challenger.observe_f128(msg.u_0);
        challenger.observe_f128(msg.u_2);
        running_quad = RoundQuad::from_msg(msg, t_r);
    }

    // Observe wtns_1 root + open wtns_0.
    if proof.recursive_roots.is_empty() {
        return false;
    }
    let root_1 = proof.recursive_roots[0];
    challenger.observe_bytes(&root_1);

    // OOD binding mirror for the L1 commit.
    for _ in 0..ood_count(1) {
        let z = challenger.sample_f128_vec(log_n - initial_k);
        if ood_idx >= proof.ood_values.len() {
            return false;
        }
        let y = proof.ood_values[ood_idx];
        ood_idx += 1;
        challenger.observe_f128(y);
        if tx_idx >= proof.sumcheck_transcript.len() {
            return false;
        }
        let intro_msg = proof.sumcheck_transcript[tx_idx];
        tx_idx += 1;
        challenger.observe_f128(intro_msg.u_0);
        challenger.observe_f128(intro_msg.u_2);
        let intro_quad = RoundQuad::from_msg(intro_msg, y);
        let beta = challenger.sample_f128();
        running_quad = RoundQuad::fold(&running_quad, &intro_quad, beta);
        t_r += beta * y;
        ood_bases.push((build_eq_table(&z), initial_k, beta));
    }

    // PoW grinding check (dense verifier mirror) — keeps the FS state in
    // lockstep with the prover even at grinding_bits = 0.
    let mut nonce_idx = 0usize;
    if nonce_idx >= proof.grinding_nonces.len() {
        return false;
    }
    if !challenger.verify_pow(
        proof.grinding_nonces[nonce_idx],
        config.grinding_bits[0] as u32,
    ) {
        return false;
    }
    nonce_idx += 1;

    let num_queries_0 = config.queries[0];
    let queries_0 = sample_distinct_queries(challenger, block_len_0, num_queries_0);
    let alpha_0 = challenger.sample_f128_vec(ceil_log2(num_queries_0));
    if !verify_level_opens(
        &proof.initial_root,
        block_len_0,
        &queries_0,
        &proof.initial_proof.opened_rows,
        num_interleaved_0,
        &proof.initial_proof.merkle_proof,
        config.merkle_hash,
    ) {
        return false;
    }

    let n1 = log_n - initial_k;
    let sks_vks_n1 = eval_sk_at_vks(n1);
    let (basis_0_induced, enforced_sum_0) = induce_sumcheck_poly_auto(
        n1,
        log_inv_rate_0,
        &sks_vks_n1,
        &proof.initial_proof.opened_rows,
        &r_lane_fold,
        &queries_0,
        &alpha_0,
    );

    // Intro + glue.
    if tx_idx >= proof.sumcheck_transcript.len() {
        return false;
    }
    let intro_msg_0 = proof.sumcheck_transcript[tx_idx];
    tx_idx += 1;
    challenger.observe_f128(intro_msg_0.u_0);
    challenger.observe_f128(intro_msg_0.u_2);
    let intro_quad_0 = RoundQuad::from_msg(intro_msg_0, enforced_sum_0);
    let beta_0 = challenger.sample_f128();
    running_quad = RoundQuad::fold(&running_quad, &intro_quad_0, beta_0);
    t_r += beta_0 * enforced_sum_0;

    // Basis poly tracking for residual check.
    // b_initial is the "level-0 basis" — it gets partial-eval'd at all ris.
    // basis_0_induced is introduced at start (before any ris from level 0+) — partial-eval at the level-0+ ris.
    let mut basis_polys: Vec<Vec<F128>> = vec![b_initial.to_vec(), basis_0_induced];
    let mut basis_ris_starts: Vec<usize> = vec![0, initial_k];
    let mut basis_separations: Vec<F128> = vec![beta_0];
    let mut ris: Vec<F128> = r_lane_fold.clone();

    let mut prev_root = root_1;
    let mut prev_log_num_interleaved = config.recursive_ks[0];
    let mut prev_log_msg_cols = n1 - prev_log_num_interleaved;
    let mut prev_log_inv_rate = config.log_inv_rates[1];
    let mut next_root_idx = 1usize;
    let mut recursive_proof_idx = 0usize;
    let mut n_current = n1;

    for i in 0..r {
        let k_i = config.recursive_ks[i];
        if n_current < k_i {
            return false;
        }
        let mut level_rs = Vec::with_capacity(k_i);
        for j in 0..k_i {
            // Fold-challenge PoW mirror (level i+1's folds), tapered per round
            // to (fold_bits − j) — see the prover's L0 loop.
            let bits = fold_bits(i + 1).saturating_sub(j as u32);
            if bits > 0 {
                if fold_nonce_idx >= proof.fold_grinding_nonces.len() {
                    return false;
                }
                if !challenger.verify_pow(proof.fold_grinding_nonces[fold_nonce_idx], bits) {
                    return false;
                }
                fold_nonce_idx += 1;
            }
            let ri = challenger.sample_f128();
            ris.push(ri);
            level_rs.push(ri);
            t_r = running_quad.eval(ri);
            if tx_idx >= proof.sumcheck_transcript.len() {
                return false;
            }
            let msg = proof.sumcheck_transcript[tx_idx];
            tx_idx += 1;
            challenger.observe_f128(msg.u_0);
            challenger.observe_f128(msg.u_2);
            running_quad = RoundQuad::from_msg(msg, t_r);
        }
        n_current -= k_i;

        if i == r - 1 {
            if tx_idx != proof.sumcheck_transcript.len() {
                return false;
            }
            if ood_idx != proof.ood_values.len()
                || fold_nonce_idx != proof.fold_grinding_nonces.len()
            {
                return false;
            }
            let yr = &proof.final_proof.yr;
            if yr.len() != 1 << n_current {
                return false;
            }
            for v in yr {
                challenger.observe_f128(*v);
            }
            // PoW grinding check for last level (dense verifier).
            if nonce_idx >= proof.grinding_nonces.len() {
                return false;
            }
            if !challenger.verify_pow(
                proof.grinding_nonces[nonce_idx],
                config.grinding_bits[i + 1] as u32,
            ) {
                return false;
            }
            // (last nonce — nonce_idx is not advanced past it)

            let prev_block_len = 1usize << (prev_log_msg_cols + prev_log_inv_rate);
            let prev_num_interleaved = 1usize << prev_log_num_interleaved;
            let num_queries_last = config.queries[i + 1];
            let queries_last =
                sample_distinct_queries(challenger, prev_block_len, num_queries_last);
            // Final-level basis-induction challenge — sampled after `yr` and the
            // queries are fixed. Same position as the succinct verifier
            // (recursive_verifier_with_basis_succinct), which verifies the same
            // proof, so both stay in lockstep.
            let alpha_last = challenger.sample_f128_vec(ceil_log2(num_queries_last));
            if !verify_level_opens(
                &prev_root,
                prev_block_len,
                &queries_last,
                &proof.final_proof.opened_rows,
                prev_num_interleaved,
                &proof.final_proof.merkle_proof,
                config.merkle_hash,
            ) {
                return false;
            }

            // Bind the LAST commitment to `yr`: induce its opened rows into the
            // sumcheck exactly like every non-final level, batched with a fresh
            // `beta_last`. Without this the last commitment is only Merkle-checked
            // and `yr` is left unconstrained — a forged `yr` could open to any
            // value. (Dense mirror of the succinct verifier fix.)
            let sks_vks_last = eval_sk_at_vks(n_current);
            let (basis_last_induced, enforced_sum_last) = induce_sumcheck_poly(
                n_current,
                &sks_vks_last,
                &proof.final_proof.opened_rows,
                &level_rs,
                &queries_last,
                &alpha_last,
            );
            let beta_last = challenger.sample_f128();
            t_r += beta_last * enforced_sum_last;
            basis_polys.push(basis_last_induced);
            basis_ris_starts.push(ris.len());
            basis_separations.push(beta_last);

            // Residual check.
            let yr_len = yr.len();
            let mut combined = vec![F128::ZERO; yr_len];
            for (k, basis) in basis_polys.iter().enumerate() {
                let start = basis_ris_starts[k];
                let residual = partial_eval_lsb(basis, &ris[start..]);
                if residual.len() != yr_len {
                    return false;
                }
                let sep = if k == 0 {
                    F128::ONE
                } else {
                    basis_separations[k - 1]
                };
                for (c, &rr) in combined.iter_mut().zip(residual.iter()) {
                    *c += sep * rr;
                }
            }
            // OOD eq bases contribute the same way (dense tables).
            for (basis, start, beta) in &ood_bases {
                let residual = partial_eval_lsb(basis, &ris[*start..]);
                if residual.len() != yr_len {
                    return false;
                }
                for (c, &rr) in combined.iter_mut().zip(residual.iter()) {
                    *c += *beta * rr;
                }
            }
            let inner: F128 = yr
                .iter()
                .zip(combined.iter())
                .map(|(&y, &c)| y * c)
                .fold(F128::ZERO, |a, v| a + v);
            return inner == t_r;
        }

        if next_root_idx >= proof.recursive_roots.len() {
            return false;
        }
        let root_next = proof.recursive_roots[next_root_idx];
        next_root_idx += 1;
        challenger.observe_bytes(&root_next);

        // OOD binding mirror for the L_{i+2} commit.
        for _ in 0..ood_count(i + 2) {
            let z = challenger.sample_f128_vec(n_current);
            if ood_idx >= proof.ood_values.len() {
                return false;
            }
            let y = proof.ood_values[ood_idx];
            ood_idx += 1;
            challenger.observe_f128(y);
            if tx_idx >= proof.sumcheck_transcript.len() {
                return false;
            }
            let intro_msg = proof.sumcheck_transcript[tx_idx];
            tx_idx += 1;
            challenger.observe_f128(intro_msg.u_0);
            challenger.observe_f128(intro_msg.u_2);
            let intro_quad = RoundQuad::from_msg(intro_msg, y);
            let beta = challenger.sample_f128();
            running_quad = RoundQuad::fold(&running_quad, &intro_quad, beta);
            t_r += beta * y;
            ood_bases.push((build_eq_table(&z), ris.len(), beta));
        }

        // PoW grinding check for this iteration (dense verifier mirror).
        if nonce_idx >= proof.grinding_nonces.len() {
            return false;
        }
        if !challenger.verify_pow(
            proof.grinding_nonces[nonce_idx],
            config.grinding_bits[i + 1] as u32,
        ) {
            return false;
        }
        nonce_idx += 1;

        let prev_block_len = 1usize << (prev_log_msg_cols + prev_log_inv_rate);
        let prev_num_interleaved = 1usize << prev_log_num_interleaved;
        let num_queries_i = config.queries[i + 1];
        let queries_i = sample_distinct_queries(challenger, prev_block_len, num_queries_i);
        let alpha_i = challenger.sample_f128_vec(ceil_log2(num_queries_i));
        if recursive_proof_idx >= proof.recursive_proofs.len() {
            return false;
        }
        let rp = &proof.recursive_proofs[recursive_proof_idx];
        recursive_proof_idx += 1;
        if !verify_level_opens(
            &prev_root,
            prev_block_len,
            &queries_i,
            &rp.opened_rows,
            prev_num_interleaved,
            &rp.merkle_proof,
            config.merkle_hash,
        ) {
            return false;
        }

        let sks_vks_i = eval_sk_at_vks(n_current);
        let (basis_i_induced, enforced_sum_i) = induce_sumcheck_poly(
            n_current,
            &sks_vks_i,
            &rp.opened_rows,
            &level_rs,
            &queries_i,
            &alpha_i,
        );

        if tx_idx >= proof.sumcheck_transcript.len() {
            return false;
        }
        let intro_msg_i = proof.sumcheck_transcript[tx_idx];
        tx_idx += 1;
        challenger.observe_f128(intro_msg_i.u_0);
        challenger.observe_f128(intro_msg_i.u_2);
        let intro_quad_i = RoundQuad::from_msg(intro_msg_i, enforced_sum_i);
        let beta_i = challenger.sample_f128();
        running_quad = RoundQuad::fold(&running_quad, &intro_quad_i, beta_i);
        t_r += beta_i * enforced_sum_i;
        basis_polys.push(basis_i_induced);
        basis_ris_starts.push(ris.len());
        basis_separations.push(beta_i);

        prev_root = root_next;
        let k_next = config.recursive_ks[i + 1];
        if n_current < k_next {
            return false;
        }
        prev_log_num_interleaved = k_next;
        prev_log_msg_cols = n_current - k_next;
        prev_log_inv_rate = config.log_inv_rates[i + 2];
    }

    unreachable!()
}

/// Shared body — runs after wtns_0 is in hand (whether freshly built or
/// supplied externally).
#[allow(clippy::too_many_arguments)]
fn recursive_prover_inner<Ch: Challenger>(
    config: &ProverConfig,
    poly: &[F128],
    wtns_0: LigeroWitness,
    eval_point: &[F128],
    claimed_value: F128,
    challenger: &mut Ch,
    t_total: std::time::Instant,
    mut t_commits: std::time::Duration,
    mut t_induce: std::time::Duration,
    mut t_sumcheck: std::time::Duration,
    mut t_opens: std::time::Duration,
    trace: bool,
) -> LigeritoProof {
    macro_rules! tlog {
        ($($arg:tt)*) => { if trace { eprintln!($($arg)*); } }
    }
    // The legacy (non-basis) path predates OOD binding and fold grinding;
    // configs that use them must go through `recursive_prover_with_basis`.
    assert!(
        config.ood_samples.iter().all(|&s| s == 0)
            && config.fold_grinding_bits.iter().all(|&b| b == 0),
        "OOD samples / fold grinding require the with_basis prover path"
    );
    let log_n = poly.len().trailing_zeros() as usize;
    let r = config.recursive_steps;
    let initial_k = config.initial_k;
    let log_inv_rate_0 = config.log_inv_rates[0];

    let initial_root = wtns_0.root();
    challenger.observe_bytes(&initial_root);

    // ---- Partial-eval at z[0..initial_k] and commit f¹ (wtns_1) ----
    let v_challenges_0 = eval_point[..initial_k].to_vec();
    let f1 = partial_eval_lsb(poly, &v_challenges_0);
    let n1 = log_n - initial_k;
    let log_num_interleaved_1 = config.recursive_ks[0];
    assert!(n1 >= log_num_interleaved_1, "n1 < k_0");
    let log_msg_cols_1 = n1 - log_num_interleaved_1;
    let log_inv_rate_1 = config.log_inv_rates[1];
    let ntt_1 = AdditiveNttF128::standard(log_msg_cols_1 + log_inv_rate_1);
    let t = std::time::Instant::now();
    let wtns_1 = ligero_commit(
        &f1,
        log_msg_cols_1,
        log_num_interleaved_1,
        log_inv_rate_1,
        &ntt_1,
        config.merkle_hash,
    );
    let t_l1 = t.elapsed();
    t_commits += t_l1;
    tlog!("  [ligerito]   L1 commit: {:.2?}", t_l1);
    challenger.observe_bytes(&wtns_1.root());

    // ---- Queries + open wtns_0 ----
    let num_queries_0 = udr_queries(log_inv_rate_0);
    let queries_0 = sample_distinct_queries(challenger, wtns_0.block_len, num_queries_0);
    let alpha_0 = challenger.sample_f128_vec(ceil_log2(num_queries_0));
    let t = std::time::Instant::now();
    let opened_rows_0: Vec<Vec<F128>> = {
        use rayon::prelude::*;
        // Order-preserving parallel collect — bit-identical (see above).
        queries_0
            .par_iter()
            .map(|&q| wtns_0.row(q).to_vec())
            .collect()
    };
    let merkle_proof_0 = merkle_multi_proof_for(&wtns_0.tree, wtns_0.block_len, &queries_0);
    t_opens += t.elapsed();
    // L0 mat/tree dead after open copies; recycle before induce.
    {
        let mut wtns_0 = wtns_0;
        crate::scratch::give_f128(std::mem::take(&mut wtns_0.mat));
        wtns_0.tree = Vec::new();
    }

    // ---- Induce basis from wtns_0 opens ----
    let sks_vks_n1 = eval_sk_at_vks(n1);
    let t = std::time::Instant::now();
    let (basis_0_induced, enforced_sum_0) = induce_sumcheck_poly_auto(
        n1,
        log_inv_rate_0,
        &sks_vks_n1,
        &opened_rows_0,
        &v_challenges_0,
        &queries_0,
        &alpha_0,
    );
    // Move rows into the proof after induce (mirrors the timed basis path).
    let initial_proof = RecursiveProof {
        opened_rows: opened_rows_0,
        merkle_proof: merkle_proof_0,
    };
    t_induce += t.elapsed();

    // ---- Start sumcheck: f¹ · eq(z[initial_k..], ·) = claimed_value ----
    let eq_z_residual = build_eq_table(&eval_point[initial_k..]);
    let t = std::time::Instant::now();
    let (mut sc_prover, start_msg) = SumcheckProver::new(f1, eq_z_residual, claimed_value);
    t_sumcheck += t.elapsed();
    challenger.observe_f128(start_msg.u_0);
    challenger.observe_f128(start_msg.u_2);

    // ---- Introduce induced basis + glue ----
    let intro_msg_0 = sc_prover.introduce_new(basis_0_induced, enforced_sum_0);
    challenger.observe_f128(intro_msg_0.u_0);
    challenger.observe_f128(intro_msg_0.u_2);
    let beta_0 = challenger.sample_f128();
    sc_prover.glue(beta_0);

    // ---- Recursive levels ----
    let mut wtns_prev = wtns_1;
    let mut recursive_roots: Vec<Hash> = vec![wtns_prev.root()];
    let mut recursive_proofs: Vec<RecursiveProof> = Vec::new();

    for i in 0..r {
        let k_i = config.recursive_ks[i];
        let mut level_rs = Vec::with_capacity(k_i);
        let t = std::time::Instant::now();
        for _ in 0..k_i {
            let ri = challenger.sample_f128();
            let msg = sc_prover.fold(ri);
            challenger.observe_f128(msg.u_0);
            challenger.observe_f128(msg.u_2);
            level_rs.push(ri);
        }
        t_sumcheck += t.elapsed();

        if i == r - 1 {
            tlog!(
                "  [ligerito] commits: {:.2?}  induce: {:.2?}  sumcheck: {:.2?}  opens: {:.2?}  TOTAL: {:.2?}",
                t_commits,
                t_induce,
                t_sumcheck,
                t_opens,
                t_total.elapsed()
            );
            // Last iter: send residual yr + open wtns_prev.
            let yr = sc_prover.f().to_vec();
            for v in &yr {
                challenger.observe_f128(*v);
            }
            // wtns_prev's rate (= log_inv_rates[i+1] for wtns_{i+1}).
            let num_queries_last = udr_queries(config.log_inv_rates[i + 1]);
            let queries_last =
                sample_distinct_queries(challenger, wtns_prev.block_len, num_queries_last);
            let opened_rows_last: Vec<Vec<F128>> = {
                use rayon::prelude::*;
                // Order-preserving parallel collect — bit-identical.
                queries_last
                    .par_iter()
                    .map(|&q| wtns_prev.row(q).to_vec())
                    .collect()
            };
            let merkle_proof_last =
                merkle_multi_proof_for(&wtns_prev.tree, wtns_prev.block_len, &queries_last);
            crate::scratch::give_f128(std::mem::take(&mut wtns_prev.mat));
            wtns_prev.tree = Vec::new();
            return LigeritoProof {
                initial_root,
                initial_proof,
                recursive_roots,
                recursive_proofs,
                final_proof: FinalProof {
                    yr,
                    opened_rows: opened_rows_last,
                    merkle_proof: merkle_proof_last,
                },
                sumcheck_transcript: sc_prover.transcript().to_vec(),
                grinding_nonces: Vec::new(), // legacy recursive_prover_inner: no grinding plumbed
                ood_values: Vec::new(),
                fold_grinding_nonces: Vec::new(),
            };
        }

        // Non-last: commit the folded poly → wtns_next.
        // wtns_next = wtns_{i+2}, uses log_inv_rates[i+2].
        let n_next = sc_prover.f().len().trailing_zeros() as usize;
        let log_num_interleaved_next = config.recursive_ks[i + 1];
        assert!(
            n_next >= log_num_interleaved_next,
            "f.n ({n_next}) < k_{} ({log_num_interleaved_next})",
            i + 1
        );
        let log_msg_cols_next = n_next - log_num_interleaved_next;
        let log_inv_rate_next = config.log_inv_rates[i + 2];
        let ntt_next = AdditiveNttF128::standard(log_msg_cols_next + log_inv_rate_next);
        let f_evals = sc_prover.f().to_vec();
        let t = std::time::Instant::now();
        let wtns_next = ligero_commit(
            &f_evals,
            log_msg_cols_next,
            log_num_interleaved_next,
            log_inv_rate_next,
            &ntt_next,
            config.merkle_hash,
        );
        let t_li = t.elapsed();
        t_commits += t_li;
        tlog!("  [ligerito]   L{} commit: {:.2?}", i + 2, t_li);
        let root_next = wtns_next.root();
        challenger.observe_bytes(&root_next);
        recursive_roots.push(root_next);

        // Open wtns_prev. wtns_prev = wtns_{i+1} uses log_inv_rates[i+1].
        let num_queries_i = udr_queries(config.log_inv_rates[i + 1]);
        let queries_i = sample_distinct_queries(challenger, wtns_prev.block_len, num_queries_i);
        let alpha_i = challenger.sample_f128_vec(ceil_log2(num_queries_i));
        let t = std::time::Instant::now();
        let opened_rows_i: Vec<Vec<F128>> = {
            use rayon::prelude::*;
            // Order-preserving parallel collect — bit-identical.
            queries_i
                .par_iter()
                .map(|&q| wtns_prev.row(q).to_vec())
                .collect()
        };
        let merkle_proof_i =
            merkle_multi_proof_for(&wtns_prev.tree, wtns_prev.block_len, &queries_i);
        t_opens += t.elapsed();
        // Prior-level mat/tree dead after the open; recycle before induce.
        crate::scratch::give_f128(std::mem::take(&mut wtns_prev.mat));
        wtns_prev.tree = Vec::new();

        // Induce fresh basis from these opens.
        let sks_vks_i = eval_sk_at_vks(n_next);
        let (basis_i_induced, enforced_sum_i) = induce_sumcheck_poly(
            n_next,
            &sks_vks_i,
            &opened_rows_i,
            &level_rs,
            &queries_i,
            &alpha_i,
        );

        // Move rows into the proof after induce (no pre-induce clone).
        recursive_proofs.push(RecursiveProof {
            opened_rows: opened_rows_i,
            merkle_proof: merkle_proof_i,
        });

        // Introduce + glue.
        let intro_msg_i = sc_prover.introduce_new(basis_i_induced, enforced_sum_i);
        challenger.observe_f128(intro_msg_i.u_0);
        challenger.observe_f128(intro_msg_i.u_2);
        let beta_i = challenger.sample_f128();
        sc_prover.glue(beta_i);

        wtns_prev = wtns_next;
    }

    unreachable!("recursive loop should return on last iter")
}

/// Verify all opened rows against one root via a single octopus multi-proof.
/// `queries` must be sorted ascending and aligned with `opened_rows`.
fn verify_level_opens(
    root: &Hash,
    block_len: usize,
    queries: &[usize],
    opened_rows: &[Vec<F128>],
    expected_num_interleaved: usize,
    multi_proof: &[Hash],
    kind: HashKind,
) -> bool {
    if queries.len() != opened_rows.len() {
        return false;
    }
    let mut leaf_hashes: Vec<Hash> = Vec::with_capacity(opened_rows.len());
    for row in opened_rows {
        if row.len() != expected_num_interleaved {
            return false;
        }
        let bytes: &[u8] = unsafe {
            core::slice::from_raw_parts(
                row.as_ptr() as *const u8,
                row.len() * core::mem::size_of::<F128>(),
            )
        };
        leaf_hashes.push(merkle::hash_leaf(bytes, kind));
    }
    merkle::verify_merkle_multi_proof(root, block_len, queries, &leaf_hashes, multi_proof, kind)
}

/// Verifier counterpart to [`recursive_prover`]. Supports arbitrary `R ≥ 1`.
pub fn recursive_verifier<Ch: Challenger>(
    config: &VerifierConfig,
    proof: &LigeritoProof,
    eval_point: &[F128],
    claimed_value: F128,
    challenger: &mut Ch,
) -> bool {
    let log_n = eval_point.len();
    let initial_k = config.initial_k;
    let r = config.recursive_steps;

    if r < 1 || config.recursive_ks.len() != r || config.log_inv_rates.len() != r + 1 {
        return false;
    }
    // The legacy (non-basis) path predates OOD binding and fold grinding.
    if config.ood_samples.iter().any(|&s| s != 0)
        || config.fold_grinding_bits.iter().any(|&b| b != 0)
    {
        return false;
    }

    challenger.observe_label(b"flock-ligerito-v0");
    challenger.observe_f128(claimed_value);
    challenger.observe_f128_slice(eval_point);

    // ---- Roots ----
    challenger.observe_bytes(&proof.initial_root);
    if proof.recursive_roots.len() != r {
        return false;
    }
    let root_1 = proof.recursive_roots[0];
    challenger.observe_bytes(&root_1);

    // ---- Open wtns_0 + α₀ ----
    let log_inv_rate_0 = config.log_inv_rates[0];
    let log_msg_cols_0 = log_n - initial_k;
    let block_len_0 = 1usize << (log_msg_cols_0 + log_inv_rate_0);
    let num_interleaved_0 = 1usize << initial_k;
    let num_queries_0 = udr_queries(log_inv_rate_0);
    let queries_0 = sample_distinct_queries(challenger, block_len_0, num_queries_0);
    let alpha_0 = challenger.sample_f128_vec(ceil_log2(num_queries_0));

    if !verify_level_opens(
        &proof.initial_root,
        block_len_0,
        &queries_0,
        &proof.initial_proof.opened_rows,
        num_interleaved_0,
        &proof.initial_proof.merkle_proof,
        config.merkle_hash,
    ) {
        return false;
    }

    // ---- Induce basis_0 from wtns_0 opens ----
    let n1 = log_n - initial_k;
    let sks_vks_n1 = eval_sk_at_vks(n1);
    let (basis_0_induced, enforced_sum_0) = induce_sumcheck_poly_auto(
        n1,
        log_inv_rate_0,
        &sks_vks_n1,
        &proof.initial_proof.opened_rows,
        &eval_point[..initial_k],
        &queries_0,
        &alpha_0,
    );

    // ---- Set up running sumcheck state ----
    let eq_z_residual = build_eq_table(&eval_point[initial_k..]);
    // basis_polys[k] are stored at the dim they were introduced. ris_starts[k] is
    // the index in `ris` at the time basis_polys[k] was introduced.
    let mut basis_polys: Vec<Vec<F128>> = vec![eq_z_residual];
    let mut basis_ris_starts: Vec<usize> = vec![0];
    let mut basis_separations: Vec<F128> = Vec::new(); // separation for basis_polys[k+1]
    let mut ris: Vec<F128> = Vec::new();
    let mut t_r = claimed_value;
    let mut tx_idx = 0usize;

    // ---- Start message ----
    if tx_idx >= proof.sumcheck_transcript.len() {
        return false;
    }
    let start_msg = proof.sumcheck_transcript[tx_idx];
    tx_idx += 1;
    challenger.observe_f128(start_msg.u_0);
    challenger.observe_f128(start_msg.u_2);
    let mut running_quad = RoundQuad::from_msg(start_msg, t_r);

    // ---- Intro basis_0 + glue β₀ ----
    if tx_idx >= proof.sumcheck_transcript.len() {
        return false;
    }
    let intro_msg_0 = proof.sumcheck_transcript[tx_idx];
    tx_idx += 1;
    challenger.observe_f128(intro_msg_0.u_0);
    challenger.observe_f128(intro_msg_0.u_2);
    let intro_quad_0 = RoundQuad::from_msg(intro_msg_0, enforced_sum_0);
    let beta_0 = challenger.sample_f128();
    running_quad = RoundQuad::fold(&running_quad, &intro_quad_0, beta_0);
    t_r += beta_0 * enforced_sum_0;
    basis_polys.push(basis_0_induced);
    basis_ris_starts.push(0);
    basis_separations.push(beta_0);

    // ---- Recursive iterations ----
    let mut prev_root = root_1;
    let mut prev_log_num_interleaved = config.recursive_ks[0];
    let mut prev_log_msg_cols = n1 - prev_log_num_interleaved;
    let mut prev_log_inv_rate = config.log_inv_rates[1]; // wtns_1's rate
    let mut next_root_idx = 1usize;
    let mut recursive_proof_idx = 0usize;
    let mut n_current = n1;

    for i in 0..r {
        let k_i = config.recursive_ks[i];
        if n_current < k_i {
            return false;
        }
        let mut level_rs = Vec::with_capacity(k_i);
        for _ in 0..k_i {
            let ri = challenger.sample_f128();
            ris.push(ri);
            level_rs.push(ri);
            t_r = running_quad.eval(ri);
            if tx_idx >= proof.sumcheck_transcript.len() {
                return false;
            }
            let msg = proof.sumcheck_transcript[tx_idx];
            tx_idx += 1;
            challenger.observe_f128(msg.u_0);
            challenger.observe_f128(msg.u_2);
            running_quad = RoundQuad::from_msg(msg, t_r);
        }
        n_current -= k_i;

        if i == r - 1 {
            // Last iter: read yr + open prev_root.
            if tx_idx != proof.sumcheck_transcript.len() {
                return false;
            }
            let yr = &proof.final_proof.yr;
            if yr.len() != 1 << n_current {
                return false;
            }
            for v in yr {
                challenger.observe_f128(*v);
            }
            let prev_block_len = 1usize << (prev_log_msg_cols + prev_log_inv_rate);
            let prev_num_interleaved = 1usize << prev_log_num_interleaved;
            let num_queries_last = udr_queries(prev_log_inv_rate);
            let queries_last =
                sample_distinct_queries(challenger, prev_block_len, num_queries_last);
            // Final-level basis-induction challenge (after yr + queries fixed).
            let alpha_last = challenger.sample_f128_vec(ceil_log2(num_queries_last));
            if !verify_level_opens(
                &prev_root,
                prev_block_len,
                &queries_last,
                &proof.final_proof.opened_rows,
                prev_num_interleaved,
                &proof.final_proof.merkle_proof,
                config.merkle_hash,
            ) {
                return false;
            }

            // Bind the LAST commitment to `yr`: induce its opened rows into the
            // sumcheck like every non-final level (without this `yr` is
            // unconstrained and a forged `yr` opens to any value).
            let sks_vks_last = eval_sk_at_vks(n_current);
            let (basis_last_induced, enforced_sum_last) = induce_sumcheck_poly(
                n_current,
                &sks_vks_last,
                &proof.final_proof.opened_rows,
                &level_rs,
                &queries_last,
                &alpha_last,
            );
            let beta_last = challenger.sample_f128();
            t_r += beta_last * enforced_sum_last;
            basis_polys.push(basis_last_induced);
            basis_ris_starts.push(ris.len());
            basis_separations.push(beta_last);

            // ---- Final residual check ----
            // Each basis_polys[k] is partially-evaluated at ris[ris_starts[k]..].
            // basis_polys[0] has separation 1, basis_polys[k+1] has separation basis_separations[k].
            let yr_len = yr.len();
            let mut combined = vec![F128::ZERO; yr_len];
            for (k, basis) in basis_polys.iter().enumerate() {
                let start = basis_ris_starts[k];
                let residual = partial_eval_lsb(basis, &ris[start..]);
                if residual.len() != yr_len {
                    return false;
                }
                let sep = if k == 0 {
                    F128::ONE
                } else {
                    basis_separations[k - 1]
                };
                for (c, &r) in combined.iter_mut().zip(residual.iter()) {
                    *c += sep * r;
                }
            }
            let inner: F128 = yr
                .iter()
                .zip(combined.iter())
                .map(|(&y, &c)| y * c)
                .fold(F128::ZERO, |a, v| a + v);
            return inner == t_r;
        }

        // Non-last: read next root, sample queries on prev_root, induce basis, intro + glue.
        if next_root_idx >= proof.recursive_roots.len() {
            return false;
        }
        let root_next = proof.recursive_roots[next_root_idx];
        next_root_idx += 1;
        challenger.observe_bytes(&root_next);

        let prev_block_len = 1usize << (prev_log_msg_cols + prev_log_inv_rate);
        let prev_num_interleaved = 1usize << prev_log_num_interleaved;
        let num_queries_i = udr_queries(prev_log_inv_rate);
        let queries_i = sample_distinct_queries(challenger, prev_block_len, num_queries_i);
        let alpha_i = challenger.sample_f128_vec(ceil_log2(num_queries_i));

        if recursive_proof_idx >= proof.recursive_proofs.len() {
            return false;
        }
        let rp = &proof.recursive_proofs[recursive_proof_idx];
        recursive_proof_idx += 1;
        if !verify_level_opens(
            &prev_root,
            prev_block_len,
            &queries_i,
            &rp.opened_rows,
            prev_num_interleaved,
            &rp.merkle_proof,
            config.merkle_hash,
        ) {
            return false;
        }

        let sks_vks_i = eval_sk_at_vks(n_current);
        let (basis_i_induced, enforced_sum_i) = induce_sumcheck_poly(
            n_current,
            &sks_vks_i,
            &rp.opened_rows,
            &level_rs,
            &queries_i,
            &alpha_i,
        );

        // Intro + glue
        if tx_idx >= proof.sumcheck_transcript.len() {
            return false;
        }
        let intro_msg_i = proof.sumcheck_transcript[tx_idx];
        tx_idx += 1;
        challenger.observe_f128(intro_msg_i.u_0);
        challenger.observe_f128(intro_msg_i.u_2);
        let intro_quad_i = RoundQuad::from_msg(intro_msg_i, enforced_sum_i);
        let beta_i = challenger.sample_f128();
        running_quad = RoundQuad::fold(&running_quad, &intro_quad_i, beta_i);
        t_r += beta_i * enforced_sum_i;
        basis_polys.push(basis_i_induced);
        basis_ris_starts.push(ris.len());
        basis_separations.push(beta_i);

        // Update prev for next iteration: prev_root = root_next, dims = next commit's dims.
        prev_root = root_next;
        let k_next = config.recursive_ks[i + 1];
        if n_current < k_next {
            return false;
        }
        prev_log_num_interleaved = k_next;
        prev_log_msg_cols = n_current - k_next;
        prev_log_inv_rate = config.log_inv_rates[i + 2];
    }

    unreachable!("loop should return at i = r - 1")
}
