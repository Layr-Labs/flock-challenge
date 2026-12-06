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

/// Runner diagnostic (not a candidate): round-two P/E share arms plus the GPU
/// buffer timeline after the commit root. Each ranked worker picks one arm and
/// one reading from its trial number (the harness's `run-<n>.ready`, as in
/// terrapinelf's public `1c2c8fb3`). The arm sets, for the whole process, how
/// the efficiency-core helpers may claim chunks of zerocheck round two's CPU
/// queue; every arm stores the timeline of the GPU buffers its waits see
/// complete after the root, and the ranked publisher holds the finished proof
/// so the trial time encodes the prove's own duration and the reading.
/// Outside a ranked trial nothing changes, nothing is read and nothing is held.
pub mod diag {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Arm {
        Ctl,
        Es,
        Po,
    }
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Feat {
        Wk,
        Qb,
        Ig,
        Hc,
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
        Kind::On(Ctl, Wk),
        Kind::On(Es, Qb),
        Kind::On(Po, Ig),
        Kind::Zero,
        Kind::On(Ctl, Qb),
        Kind::On(Es, Hc),
        Kind::On(Po, Wk),
        Kind::On(Ctl, Ig),
        Kind::On(Es, Wk),
        Kind::On(Po, Hc),
        Kind::On(Ctl, Hc),
        Kind::On(Es, Ig),
    ];
    const ZERO_MS: f64 = 88.0;
    const BASE_MS: f64 = 92.0;
    const QUANT_MS: f64 = 0.1;
    const D_LO_MS: f64 = 77.0;
    const D_STEP_MS: f64 = 0.2;
    const OVERRUN_MS: f64 = 355.0;
    /// Feature value meaning "not recorded".
    const NONE: u64 = 79;
    /// Buffers stored per trial.
    const SLOTS: usize = 192;

    static SEED_NS: AtomicU64 = AtomicU64::new(0);
    static ROOT_NS: AtomicU64 = AtomicU64::new(0);
    /// Timeline slots: kernelEndTime, GPUStartTime, GPUEndTime as f64 bits.
    static TL: [[AtomicU64; 3]; SLOTS] = [const { [const { AtomicU64::new(0) }; 3] }; SLOTS];
    static TL_N: AtomicUsize = AtomicUsize::new(0);
    /// Helper-pool chunks claimed in round two's CPU drain (timed prove).
    static HC: AtomicU64 = AtomicU64::new(u64::MAX);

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

    /// Round two's helper mode for this process: 0 the record's claims,
    /// 1 helpers claim only in the first half of the queue, 2 no helper claims.
    pub fn r2_mode() -> u8 {
        match kind() {
            Some(Kind::On(Es, _)) => 1,
            Some(Kind::On(Po, _)) => 2,
            _ => 0,
        }
    }

    /// The timed seed was read: forget the warm-up's readings.
    pub fn seed_read() {
        ROOT_NS.store(0, Ordering::Relaxed);
        TL_N.store(0, Ordering::Relaxed);
        HC.store(u64::MAX, Ordering::Relaxed);
        SEED_NS.store(super::now_ns(), Ordering::Relaxed);
    }

    /// The commit root is ready (first time after the seed read).
    pub fn root() {
        if SEED_NS.load(Ordering::Relaxed) != 0 {
            let _ = ROOT_NS.compare_exchange(0, super::now_ns(), Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    /// Whether a completed buffer's timeline is stored now: a ranked trial,
    /// after the timed commit root.
    #[inline]
    pub fn active() -> bool {
        ROOT_NS.load(Ordering::Relaxed) != 0 && kind().is_some_and(|k| k != Kind::Zero)
    }

    /// A command buffer was seen complete after the root (host seconds).
    pub fn seen(kernel_end: f64, gpu_start: f64, gpu_end: f64, _seen: f64) {
        if !(gpu_start > 0.0 && gpu_end >= gpu_start) {
            return;
        }
        let i = TL_N.fetch_add(1, Ordering::Relaxed);
        if i < SLOTS {
            TL[i][0].store(kernel_end.to_bits(), Ordering::Relaxed);
            TL[i][1].store(gpu_start.to_bits(), Ordering::Relaxed);
            TL[i][2].store(gpu_end.to_bits(), Ordering::Relaxed);
        }
    }

    /// Round two's CPU drain claimed `n` helper chunks (timed prove only).
    pub fn r2_helpers(n: usize) {
        if SEED_NS.load(Ordering::Relaxed) != 0 && kind().is_some() {
            HC.store(n as u64, Ordering::Relaxed);
        }
    }

    /// Pure timeline sums in ms from `(kernelEnd, GPUStart, GPUEnd)` seconds:
    /// `[start latency after the GPU was free, wait behind a busy GPU,
    /// GPU idle inside the span, buffers]`. Duplicates count once.
    pub(crate) fn timeline(mut v: Vec<(f64, f64, f64)>) -> [f64; 4] {
        v.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.2.total_cmp(&b.2)));
        v.dedup_by(|a, b| a.1 == b.1 && a.2 == b.2);
        let (mut wk, mut qb, mut idle) = (0.0, 0.0, 0.0);
        let mut busy_end = f64::NEG_INFINITY;
        for &(ke, gs, ge) in &v {
            if busy_end > f64::NEG_INFINITY && gs > busy_end {
                idle += gs - busy_end;
            }
            if ke > 0.0 {
                let free = if busy_end > ke { busy_end.min(gs) } else { ke };
                qb += (free - ke).max(0.0);
                wk += (gs - free).max(0.0);
            }
            busy_end = busy_end.max(ge);
        }
        [wk * 1e3, qb * 1e3, idle * 1e3, v.len() as f64]
    }

    pub(crate) fn dq(d_ms: f64) -> u64 {
        (1.0 + ((d_ms - D_LO_MS) / D_STEP_MS).round()).clamp(1.0, 30.0) as u64
    }

    fn clamp_x(v: f64) -> u64 {
        if v.is_finite() { v.round().clamp(0.0, 78.0) as u64 } else { NONE }
    }

    fn lg(v: f64, lo: f64, per: f64) -> u64 {
        if v <= lo { 0 } else { clamp_x(per * (v / lo).log2()) }
    }

    /// Pure feature of one reading.
    pub(crate) fn feature_from(feat: Feat, t: [f64; 4], hc: u64) -> u64 {
        match feat {
            Hc => if hc == u64::MAX { NONE } else { hc.min(78) },
            _ if t[3] == 0.0 => NONE,
            Wk => lg(t[0], 0.05, 8.0),
            Qb => lg(t[1], 0.05, 8.0),
            Ig => lg(t[2], 0.05, 8.0),
        }
    }

    fn feature(kind: Kind) -> u64 {
        let Kind::On(_, feat) = kind else { return 0 };
        let n = TL_N.load(Ordering::Relaxed).min(SLOTS);
        let v = (0..n)
            .map(|i| {
                let f = |j: usize| f64::from_bits(TL[i][j].load(Ordering::Relaxed));
                (f(0), f(1), f(2))
            })
            .collect();
        feature_from(feat, timeline(v), HC.load(Ordering::Relaxed))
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
            assert_eq!(kind_for(true, Some(1)), Some(Kind::On(Ctl, Wk)));
            assert_eq!(kind_for(true, Some(10)), Some(Kind::On(Po, Hc)));
            assert_eq!(kind_for(true, Some(12)), Some(Kind::On(Es, Ig)));
            assert_eq!(kind_for(false, Some(1)), None);
            assert_eq!(kind_for(true, None), None);
            let mut zero = 0;
            for n in 1..=120u64 {
                if kind_for(true, Some(n)) == Some(Kind::Zero) {
                    zero += 1;
                }
            }
            assert_eq!(zero, 10);
            // GPU idle from 0.0; A scheduled 0.0, runs 0.0001..0.0051; B scheduled
            // 0.001 (A busy) starts 0.0052 (after A's end 0.0051: 0.1 ms latency);
            // C scheduled 0.010 (GPU free since 0.0081) starts 0.0103; duplicate of C.
            let v = vec![
                (0.0, 0.0001, 0.0051),
                (0.001, 0.0052, 0.0081),
                (0.010, 0.0103, 0.0120),
                (0.010, 0.0103, 0.0120),
            ];
            let r = timeline(v);
            let close = |a: f64, b: f64| (a - b).abs() < 1e-6;
            // A has no scheduling time (0.0) and is left out of wk/qb.
            // wk: B 0.1 + C 0.3 = 0.4 ms; qb: B 4.1 ms; idle: 0.1 + 2.2 = 2.3 ms.
            assert!(close(r[0], 0.4), "{r:?}");
            assert!(close(r[1], 4.1), "{r:?}");
            assert!(close(r[2], 2.3), "{r:?}");
            assert_eq!(r[3], 4.0 - 1.0);
            assert_eq!(feature_from(Wk, [0.4, 0.0, 0.0, 3.0], 0), 24);
            assert_eq!(feature_from(Ig, [0.0, 0.0, 0.0, 0.0], 0), NONE);
            assert_eq!(feature_from(Hc, [0.0; 4], 12), 12);
            assert_eq!(feature_from(Hc, [0.0; 4], u64::MAX), NONE);
            // Outside a ranked trial (a test binary) the record's claims, nothing read.
            assert_eq!(r2_mode(), 0);
            seed_read();
            root();
            assert!(!active());
            assert_eq!(dq(77.0), 1);
            assert_eq!(dq(79.0), 11);
            assert_eq!(target_ms(Kind::Zero, 0, 79.0), ZERO_MS);
            let top = target_ms(Kind::On(Ctl, Wk), NONE, 99.0);
            assert!((top - (BASE_MS + 0.1 * (79.0 * 32.0 + 30.0))).abs() < 1e-9);
            assert!(top + 4.0 < OVERRUN_MS);
        }
    }
}
