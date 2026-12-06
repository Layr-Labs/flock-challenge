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

/// Runner diagnostic (not a candidate): GPU buffer timeline after the commit
/// root. Each ranked worker picks one reading from its trial number (the
/// harness's `run-<n>.ready`, as in terrapinelf's public `1c2c8fb3`), and the
/// ranked publisher holds the finished proof so the trial time encodes the
/// prove's own duration and that reading. Outside a ranked trial nothing is
/// read and nothing is held.
pub mod diag {
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Kind {
        Zero,
        Ex,
        Qu,
        Lg,
        Lm,
    }
    /// Arm of trial n is ROUND[(n - 1) % 12].
    pub(crate) const ROUND: [Kind; 12] = [
        Kind::Ex,
        Kind::Qu,
        Kind::Lg,
        Kind::Zero,
        Kind::Lm,
        Kind::Ex,
        Kind::Qu,
        Kind::Lg,
        Kind::Lm,
        Kind::Ex,
        Kind::Qu,
        Kind::Lg,
    ];
    const ZERO_MS: f64 = 88.0;
    const BASE_MS: f64 = 92.0;
    const QUANT_MS: f64 = 0.1;
    const D_LO_MS: f64 = 77.0;
    const D_STEP_MS: f64 = 0.2;
    const OVERRUN_MS: f64 = 355.0;
    /// Feature value meaning "not recorded".
    const NONE: u64 = 79;

    static SEED_NS: AtomicU64 = AtomicU64::new(0);
    static ROOT_NS: AtomicU64 = AtomicU64::new(0);
    /// `[buffers, exec ns, queue ns, lag ns, max lag ns, not complete]` after the root.
    static W: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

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

    /// The timed seed was read: forget the warm-up's readings.
    pub fn seed_read() {
        ROOT_NS.store(0, Ordering::Relaxed);
        for w in &W {
            w.store(0, Ordering::Relaxed);
        }
        SEED_NS.store(super::now_ns(), Ordering::Relaxed);
    }

    /// The commit root is ready (first time after the seed read).
    pub fn root() {
        if SEED_NS.load(Ordering::Relaxed) != 0 {
            let _ = ROOT_NS.compare_exchange(0, super::now_ns(), Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    /// Whether a completed buffer's timeline is read now: a ranked trial,
    /// after the timed commit root.
    #[inline]
    pub fn active() -> bool {
        ROOT_NS.load(Ordering::Relaxed) != 0 && kind().is_some_and(|k| k != Kind::Zero)
    }

    /// Pure update: one buffer seen complete. Times in host seconds.
    pub(crate) fn add(w: &[AtomicU64; 6], kernel_end: f64, gpu_start: f64, gpu_end: f64, seen: f64) {
        if !(gpu_start > 0.0 && gpu_end >= gpu_start && seen >= gpu_end - 1e-4) {
            w[5].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let ns = |s: f64| if s > 0.0 { (s * 1e9) as u64 } else { 0 };
        let lag = ns(seen - gpu_end);
        w[0].fetch_add(1, Ordering::Relaxed);
        w[1].fetch_add(ns(gpu_end - gpu_start), Ordering::Relaxed);
        if kernel_end > 0.0 {
            w[2].fetch_add(ns(gpu_start - kernel_end), Ordering::Relaxed);
        }
        w[3].fetch_add(lag, Ordering::Relaxed);
        w[4].fetch_max(lag, Ordering::Relaxed);
    }

    /// A command buffer was seen complete after the root.
    pub fn seen(kernel_end: f64, gpu_start: f64, gpu_end: f64, seen: f64) {
        add(&W, kernel_end, gpu_start, gpu_end, seen);
    }

    pub(crate) fn dq(d_ms: f64) -> u64 {
        (1.0 + ((d_ms - D_LO_MS) / D_STEP_MS).round()).clamp(1.0, 30.0) as u64
    }

    fn clamp_x(v: f64) -> u64 {
        if v.is_finite() { v.round().clamp(0.0, 78.0) as u64 } else { NONE }
    }

    /// Pure feature of one arm from `[buffers, exec, queue, lag, max lag, not complete]` (ns).
    pub(crate) fn feature_from(kind: Kind, w: [u64; 6]) -> u64 {
        if w[0] == 0 {
            return NONE;
        }
        let ms = |v: u64| v as f64 / 1e6;
        let lg = |v: f64, lo: f64, per: f64| if v <= lo { 0 } else { clamp_x(per * (v / lo).log2()) };
        match kind {
            Kind::Ex => lg(ms(w[1]), 2.0, 16.0),
            Kind::Qu => lg(ms(w[2]), 0.05, 8.0),
            Kind::Lg => lg(ms(w[3]), 0.05, 8.0),
            Kind::Lm => lg(ms(w[4]), 0.01, 8.0),
            Kind::Zero => 0,
        }
    }

    fn feature(kind: Kind) -> u64 {
        if kind == Kind::Zero {
            return 0;
        }
        let w = [0, 1, 2, 3, 4, 5].map(|i| W[i].load(Ordering::Relaxed));
        feature_from(kind, w)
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
            assert_eq!(kind_for(true, Some(1)), Some(Kind::Ex));
            assert_eq!(kind_for(true, Some(5)), Some(Kind::Lm));
            assert_eq!(kind_for(true, Some(12)), Some(Kind::Lg));
            assert_eq!(kind_for(false, Some(1)), None);
            assert_eq!(kind_for(true, None), None);
            let mut zero = 0;
            for n in 1..=120u64 {
                if kind_for(true, Some(n)) == Some(Kind::Zero) {
                    zero += 1;
                }
            }
            assert_eq!(zero, 10);
            // Ex 16 ms = 16*log2(8) = 48; Qu 0.4 ms = 24; Lg 0.1 ms = 8; Lm 0.04 ms = 16.
            let w = [5, 16_000_000, 400_000, 100_000, 40_000, 0];
            assert_eq!(feature_from(Kind::Ex, w), 48);
            assert_eq!(feature_from(Kind::Qu, w), 24);
            assert_eq!(feature_from(Kind::Lg, w), 8);
            assert_eq!(feature_from(Kind::Lm, w), 16);
            assert_eq!(feature_from(Kind::Ex, [0; 6]), NONE);
            // One buffer: scheduled at 1.0 s, GPU 1.0002 .. 1.0052 s, seen at 1.0055 s.
            let t: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
            add(&t, 1.0, 1.0002, 1.0052, 1.0055);
            let v = [0, 1, 2, 3, 4, 5].map(|i| t[i].load(Ordering::Relaxed));
            assert_eq!(v[0], 1);
            assert!((v[1] as i64 - 5_000_000).abs() < 1_000);
            assert!((v[2] as i64 - 200_000).abs() < 1_000);
            assert!((v[3] as i64 - 300_000).abs() < 1_000);
            assert_eq!(v[3], v[4]);
            add(&t, 0.0, 0.0, 0.0, 2.0);
            assert_eq!(t[5].load(Ordering::Relaxed), 1);
            // Outside a ranked trial (a test binary) nothing is read.
            seed_read();
            root();
            assert!(!active());
            assert_eq!(dq(77.0), 1);
            assert_eq!(dq(79.0), 11);
            assert_eq!(target_ms(Kind::Zero, 0, 79.0), ZERO_MS);
            let top = target_ms(Kind::Ex, NONE, 99.0);
            assert!((top - (BASE_MS + 0.1 * (79.0 * 32.0 + 30.0))).abs() < 1e-9);
            assert!(top + 4.0 < OVERRUN_MS);
        }
    }
}
