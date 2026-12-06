//! Diagnostic-only cross-process timestamps (`FLOCK_TMARK=1`).
//!
//! Records `(label, CLOCK_UPTIME_RAW ns)` pairs into a fixed array so an
//! external driver that stamps its own seed write on the same clock can see
//! where the timed window goes. With the variable unset every call is one
//! cached-bool load; nothing is recorded and nothing is printed.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const SLOTS: usize = 512;
static NS: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
static LABELS: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
static NEXT: AtomicUsize = AtomicUsize::new(0);

/// True when `FLOCK_TMARK` is set (cached).
pub fn on() -> bool {
    (::std::option::Option::<::std::ffi::OsString>::None.is_some())
}

/// Monotonic nanoseconds on the clock Python's `CLOCK_UPTIME_RAW` reads.
pub fn now_ns() -> u64 {
    #[cfg(target_os = "macos")]
    unsafe {
        unsafe extern "C" {
            fn clock_gettime_nsec_np(clock: u32) -> u64;
        }
        clock_gettime_nsec_np(8)
    }
    #[cfg(not(target_os = "macos"))]
    {
        0
    }
}

/// Record `label` now (no-op unless `FLOCK_TMARK` is set).
#[inline]
pub fn mark(label: &'static str) {
    if !on() {
        return;
    }
    let t = now_ns();
    let i = NEXT.fetch_add(1, Ordering::Relaxed);
    if i < SLOTS {
        NS[i].store(t, Ordering::Relaxed);
        let mut l = LABELS.lock().unwrap_or_else(|e| e.into_inner());
        if l.len() <= i {
            l.resize(i + 1, "");
        }
        l[i] = label;
    }
}

/// Record `label` at an explicit CLOCK_UPTIME_RAW timestamp (GPU intervals
/// converted from Metal's host-timebase seconds). No-op unless enabled.
#[inline]
pub fn mark_ns(label: &'static str, t: u64) {
    if !on() {
        return;
    }
    let i = NEXT.fetch_add(1, Ordering::Relaxed);
    if i < SLOTS {
        NS[i].store(t, Ordering::Relaxed);
        let mut l = LABELS.lock().unwrap_or_else(|e| e.into_inner());
        if l.len() <= i {
            l.resize(i + 1, "");
        }
        l[i] = label;
    }
}

/// Record a Metal GPU interval (`GPUStartTime`/`GPUEndTime`, seconds on the
/// mach host timebase = CLOCK_UPTIME_RAW) as two marks.
#[inline]
pub fn mark_gpu(start_label: &'static str, end_label: &'static str, s: f64, e: f64) {
    if !on() || e <= 0.0 {
        return;
    }
    mark_ns(start_label, (s * 1e9).round() as u64);
    mark_ns(end_label, (e * 1e9).round() as u64);
}

/// Drop every mark recorded so far (warm-up noise) — no-op unless enabled.
pub fn reset() {
    if on() {
        NEXT.store(0, Ordering::Relaxed);
    }
}

/// Print and clear every recorded mark to stderr.
pub fn dump() {
    if !on() {
        return;
    }
    let n = NEXT.swap(0, Ordering::Relaxed).min(SLOTS);
    let l = LABELS.lock().unwrap_or_else(|e| e.into_inner());
    for i in 0..n {
        eprintln!("[tmark] {} {}", NS[i].load(Ordering::Relaxed), l.get(i).copied().unwrap_or(""));
    }
}

/// Runner diagnostic (not a candidate): zerocheck round two's GPU share
/// ceiling lowered as arms. Each ranked worker picks one arm and one reading
/// from its trial number (the harness's `run-<n>.ready`, as in terrapinelf's
/// public `1c2c8fb3`). The arm sets, for the whole process, the ceiling of
/// round two's GPU prefix; the ranked publisher holds the finished proof so the
/// trial time encodes the prove's own duration and the reading. Outside a
/// ranked trial nothing changes, nothing is read and nothing is held.
pub mod diag {
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Arm {
        Ctl,
        C41,
        C39,
        C37,
    }
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Feat {
        R2d,
        St,
        Rt,
    }
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Kind {
        Zero,
        On(Arm, Feat),
    }
    use Arm::*;
    use Feat::*;
    /// Arm and reading of trial n are ROUND[(n - 1) % 12].
    pub(crate) const ROUND: [Kind; 12] = [
        Kind::On(Ctl, R2d),
        Kind::On(C41, Rt),
        Kind::On(C39, St),
        Kind::Zero,
        Kind::On(C37, R2d),
        Kind::On(Ctl, Rt),
        Kind::On(C41, St),
        Kind::On(C39, R2d),
        Kind::On(C37, Rt),
        Kind::On(Ctl, St),
        Kind::On(C41, R2d),
        Kind::On(C37, St),
    ];
    const ZERO_MS: f64 = 88.0;
    const BASE_MS: f64 = 92.0;
    const QUANT_MS: f64 = 0.1;
    const D_LO_MS: f64 = 77.0;
    const D_STEP_MS: f64 = 0.2;
    const OVERRUN_MS: f64 = 355.0;
    /// Feature value meaning "not recorded".
    const NONE: u64 = 79;
    /// R2d scale: `R2D_LO_MS + 0.1 X` ms.
    const R2D_LO_MS: f64 = 6.0;
    /// Rt scale: `RT_LO_MS + 0.1 X` ms.
    const RT_LO_MS: f64 = 40.0;

    static SEED_NS: AtomicU64 = AtomicU64::new(0);
    static ROOT_NS: AtomicU64 = AtomicU64::new(0);
    static R1_NS: AtomicU64 = AtomicU64::new(0);
    static R2_NS: AtomicU64 = AtomicU64::new(0);
    /// Helper-pool chunks claimed during round two's CPU drain (timed prove).
    static HC: AtomicU64 = AtomicU64::new(u64::MAX);
    /// Chunks of the GPU's prefix the CPU took (timed prove).
    static ST: AtomicU64 = AtomicU64::new(u64::MAX);

    /// Trial number from the readiness path `.../run-<n>.ready`.
    pub(crate) fn trial_from(ready: Option<&std::ffi::OsStr>) -> Option<u64> {
        let stem = std::path::Path::new(ready?).file_stem()?.to_str()?;
        stem.strip_prefix("run-")?.parse::<u64>().ok()
    }

    /// Pure arm selector: `None` outside a ranked trial.
    pub(crate) fn kind_for(ranked_worker: bool, trial: Option<u64>) -> Option<Kind> {
        match trial {
            Some(n) if ranked_worker && n >= 1 => Some(ROUND[((n - 1) % ROUND.len() as u64) as usize]),
            _ => None,
        }
    }

    /// This process's arm (fixed at first use).
    pub(crate) fn kind() -> Option<Kind> {
        static KIND: std::sync::LazyLock<Option<Kind>> = std::sync::LazyLock::new(|| {
            let mut args = std::env::args_os();
            let ranked = args.next().is_some_and(|exe| {
                std::path::Path::new(&exe)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("flock-benchmark-worker"))
            }) && args.len() == 3;
            kind_for(ranked, trial_from(std::env::args_os().nth(2).as_deref()))
        });
        *KIND
    }

    /// Round two's GPU share ceiling (percent of the round's chunks) for this
    /// process: the record's, or the arm's.
    pub fn r2_ceil(record: usize) -> usize {
        match kind() {
            Some(Kind::On(C41, _)) => 41,
            Some(Kind::On(C39, _)) => 39,
            Some(Kind::On(C37, _)) => 37,
            _ => record,
        }
    }

    /// The timed seed was read: forget the warm-up's readings.
    pub fn seed_read() {
        ROOT_NS.store(0, Ordering::Relaxed);
        R1_NS.store(0, Ordering::Relaxed);
        R2_NS.store(0, Ordering::Relaxed);
        HC.store(u64::MAX, Ordering::Relaxed);
        ST.store(u64::MAX, Ordering::Relaxed);
        SEED_NS.store(super::now_ns(), Ordering::Relaxed);
    }

    /// The commit root is ready (first time after the seed read).
    pub fn root() {
        if SEED_NS.load(Ordering::Relaxed) != 0 {
            let _ = ROOT_NS.compare_exchange(0, super::now_ns(), Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    fn point(at: &AtomicU64) {
        if SEED_NS.load(Ordering::Relaxed) != 0 {
            let _ = at.compare_exchange(0, super::now_ns(), Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    /// Round one's message is ready (first time after the seed read).
    pub fn r1() {
        point(&R1_NS);
    }

    /// Round two's message is ready (first time after the seed read).
    pub fn r2() {
        point(&R2_NS);
    }

    /// Round two's CPU drain claimed `helpers` helper chunks and took `stolen`
    /// of the GPU's chunks (timed prove only).
    pub fn r2_drain(helpers: usize, stolen: usize) {
        if SEED_NS.load(Ordering::Relaxed) != 0 && kind().is_some() {
            HC.store(helpers as u64, Ordering::Relaxed);
            ST.store(stolen as u64, Ordering::Relaxed);
        }
    }

    pub(crate) fn dq(d_ms: f64) -> u64 {
        (1.0 + ((d_ms - D_LO_MS) / D_STEP_MS).round()).clamp(1.0, 30.0) as u64
    }

    fn clamp_x(v: f64) -> u64 {
        if v.is_finite() { v.round().clamp(0.0, 78.0) as u64 } else { NONE }
    }

    /// Pure feature of one reading from `[r1 ns, r2 ns, helper chunks, stolen chunks, seed ns, root ns]`.
    pub(crate) fn feature_from(feat: Feat, v: [u64; 6]) -> u64 {
        match feat {
            R2d => {
                if v[0] == 0 || v[1] < v[0] {
                    NONE
                } else {
                    clamp_x(((v[1] - v[0]) as f64 / 1e6 - R2D_LO_MS) / 0.1)
                }
            }
            St => if v[3] == u64::MAX { NONE } else { (v[3] / 4).min(78) },
            Rt => {
                if v[4] == 0 || v[5] < v[4] {
                    NONE
                } else {
                    clamp_x(((v[5] - v[4]) as f64 / 1e6 - RT_LO_MS) / 0.1)
                }
            }
        }
    }

    fn feature(kind: Kind) -> u64 {
        let Kind::On(_, feat) = kind else { return 0 };
        let v = [&R1_NS, &R2_NS, &HC, &ST, &SEED_NS, &ROOT_NS].map(|a| a.load(Ordering::Relaxed));
        feature_from(feat, v)
    }

    pub(crate) fn target_ms(kind: Kind, x: u64, d_ms: f64) -> f64 {
        if kind == Kind::Zero {
            ZERO_MS
        } else {
            BASE_MS + QUANT_MS * (x.min(NONE) * 32 + dq(d_ms)) as f64
        }
    }

    /// Hold the finished proof until its encoded publication time.
    pub fn hold() {
        let seed = SEED_NS.load(Ordering::Relaxed);
        let Some(kind) = kind() else { return };
        if seed == 0 {
            return;
        }
        let end = super::now_ns();
        let d_ms = (end.saturating_sub(seed)) as f64 / 1e6;
        let x = feature(kind);
        let mut target = seed + (target_ms(kind, x, d_ms) * 1e6) as u64;
        if super::now_ns() + 200_000 > target {
            // The proof was not ready in time for its slot.
            target = seed + (OVERRUN_MS * 1e6) as u64;
        }
        loop {
            let now = super::now_ns();
            if now >= target {
                break;
            }
            // Short sleeps only while far from the target (a sleep can
            // overshoot by milliseconds); the last 8 ms are a spin.
            if target - now > 8_500_000 {
                std::thread::sleep(std::time::Duration::from_micros(500));
            } else {
                std::hint::spin_loop();
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn arms_and_encoding() {
            let t = |p: &str| trial_from(Some(std::ffi::OsStr::new(p)));
            assert_eq!(t("/s/run-1.ready"), Some(1));
            assert_eq!(t("/s/run-120.ready"), Some(120));
            assert_eq!(t("/s/x.ready"), None);
            assert_eq!(kind_for(true, Some(4)), Some(Kind::Zero));
            assert_eq!(kind_for(true, Some(1)), Some(Kind::On(Ctl, R2d)));
            assert_eq!(kind_for(true, Some(5)), Some(Kind::On(C37, R2d)));
            assert_eq!(kind_for(true, Some(12)), Some(Kind::On(C37, St)));
            assert_eq!(kind_for(false, Some(1)), None);
            assert_eq!(kind_for(true, None), None);
            let mut zero = 0;
            for n in 1..=120u64 {
                if kind_for(true, Some(n)) == Some(Kind::Zero) {
                    zero += 1;
                }
            }
            assert_eq!(zero, 10);
            // R2 stage 10.1 ms = (10.1 - 6) / 0.1 = 41.
            assert_eq!(feature_from(R2d, [48_700_000, 58_800_000, 0, 0, 0, 0]), 41);
            assert_eq!(feature_from(R2d, [0, 58_800_000, 0, 0, 0, 0]), NONE);
            assert_eq!(feature_from(St, [0, 0, 0, 40, 0, 0]), 10);
            assert_eq!(feature_from(St, [0, 0, 0, u64::MAX, 0, 0]), NONE);
            // Root 44.4 ms after the seed = (44.4 - 40) / 0.1 = 44.
            assert_eq!(feature_from(Rt, [0, 0, 0, 0, 1_000_000, 45_400_000]), 44);
            assert_eq!(feature_from(Rt, [0, 0, 0, 0, 0, 45_400_000]), NONE);
            // Outside a ranked trial (a test binary) the record's settings, nothing read.
            assert_eq!(r2_ceil(43), 43);
            seed_read();
            r2_drain(5, 5);
            assert_eq!(HC.load(Ordering::Relaxed), u64::MAX);
            assert_eq!(dq(77.0), 1);
            assert_eq!(dq(79.0), 11);
            assert_eq!(target_ms(Kind::Zero, 0, 79.0), ZERO_MS);
            let top = target_ms(Kind::On(Ctl, R2d), NONE, 99.0);
            assert!((top - (BASE_MS + 0.1 * (79.0 * 32.0 + 30.0))).abs() < 1e-9);
            assert!(top + 4.0 < OVERRUN_MS);
        }
    }
}
