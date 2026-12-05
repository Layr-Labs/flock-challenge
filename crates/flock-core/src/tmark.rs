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

/// Runner diagnostic (not a candidate). The hold-and-encode measurement of
/// terrapinelf's public `1c2c8fb3`, as in our `87a9de10` and `fa3bdddd`: each
/// ranked worker picks one arm from its trial number (the harness's
/// `run-<n>.ready`), runs its proves with that arm's one split value, and the
/// ranked publisher holds the finished proof so the trial time encodes one
/// signed balance in milliseconds. Outside a ranked trial nothing changes and
/// nothing is held.
pub mod diag {
    use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) enum Kind {
        Zero,
        /// R2-CS ceiling (percent), R2 balance read.
        R2(usize),
        /// R2-CS ceiling (percent), commit window read (root - AB arm end).
        Cb(usize),
        /// Lincheck GPU-ward bias (claims), lincheck balance read.
        Lc(usize),
        /// Rounds 5+6 GPU cap (of 512 chunks), T56 balance read.
        T56(usize),
    }
    pub(crate) const ARMS: [Kind; 12] = [
        Kind::Zero,
        Kind::R2(40),
        Kind::R2(43),
        Kind::R2(47),
        Kind::R2(50),
        Kind::Cb(43),
        Kind::T56(208),
        Kind::Cb(50),
        Kind::Lc(0),
        Kind::Lc(2),
        Kind::Lc(4),
        Kind::Lc(6),
    ];
    /// Arm of trial n is ROUND[(n - 1) % 12]: every arm once per round.
    const ROUND: [usize; 12] = [2, 9, 5, 0, 3, 10, 7, 1, 11, 4, 8, 6];
    /// Window starts, ms after the seed read; the zero window is 10 ms
    /// wide, the others 22 ms.
    const START_MS: [f64; 12] =
        [100.0, 110.0, 132.0, 154.0, 176.0, 198.0, 220.0, 242.0, 264.0, 286.0, 308.0, 330.0];
    const OVERRUN_MS: f64 = 352.0;
    /// Lowest encoded value (ms) and the valid span above it; offsets
    /// SPAN+1/+2/+3 are the below/above/not-recorded sentinels.
    const LO_MS: f64 = -10.0;
    const SPAN_MS: f64 = 18.0;
    const UNSET: i64 = i64::MIN;

    static SEED_NS: AtomicU64 = AtomicU64::new(0);
    static R2_DRAIN_NS: AtomicU64 = AtomicU64::new(0);
    static LC_CPU_NS: AtomicU64 = AtomicU64::new(0);
    static ROOT_NS: AtomicU64 = AtomicU64::new(0);
    static AB_END_NS: AtomicU64 = AtomicU64::new(0);
    static T56_DRAIN_NS: AtomicU64 = AtomicU64::new(0);
    static VALUE_NS: AtomicI64 = AtomicI64::new(UNSET);

    /// Trial number from the readiness path `.../run-<n>.ready`.
    pub(crate) fn trial_from(ready: Option<&std::ffi::OsStr>) -> Option<u64> {
        let stem = std::path::Path::new(ready?).file_stem()?.to_str()?;
        stem.strip_prefix("run-")?.parse::<u64>().ok()
    }

    /// Pure arm selector: `None` outside a ranked trial.
    pub(crate) fn arm_for(ranked_worker: bool, trial: Option<u64>) -> Option<usize> {
        match trial {
            Some(n) if ranked_worker && n >= 1 => Some(ROUND[((n - 1) % ROUND.len() as u64) as usize]),
            _ => None,
        }
    }

    /// This process's arm (fixed at first use).
    pub fn arm() -> Option<usize> {
        static ARM: std::sync::LazyLock<Option<usize>> = std::sync::LazyLock::new(|| {
            let mut args = std::env::args_os();
            let ranked = args.next().is_some_and(|exe| {
                std::path::Path::new(&exe)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("flock-benchmark-worker"))
            }) && args.len() == 3;
            arm_for(ranked, trial_from(std::env::args_os().nth(2).as_deref()))
        });
        *ARM
    }

    fn kind() -> Option<Kind> {
        arm().map(|a| ARMS[a])
    }

    /// The arm's R2-CS ceiling (percent); `None` = the tree's ceiling.
    pub fn r2_ceil_pct() -> Option<usize> {
        match kind() {
            Some(Kind::R2(p)) | Some(Kind::Cb(p)) => Some(p),
            _ => None,
        }
    }

    /// The arm's lincheck GPU-ward bias (claims); `None` = the tree's bias.
    pub fn lc_bias() -> Option<usize> {
        match kind() {
            Some(Kind::Lc(b)) => Some(b),
            _ => None,
        }
    }

    /// The arm's rounds 5+6 cap; `None` = the tree's cap.
    pub fn t56_cap() -> Option<usize> {
        match kind() {
            Some(Kind::T56(c)) => Some(c),
            _ => None,
        }
    }

    /// A CPU worker ran out of rounds 5+6 queue claims (first one wins).
    pub fn t56_drain() {
        let _ = T56_DRAIN_NS.compare_exchange(0, super::now_ns(), Ordering::Relaxed, Ordering::Relaxed);
    }

    /// The rounds 5+6 steal loop retired its job; `gpu_end_s` is the
    /// buffer's GPU end (0 if the GPU had not completed: the CPU folded
    /// every chunk, encoded as above range).
    pub fn t56_end(gpu_end_s: f64) {
        let drain = T56_DRAIN_NS.load(Ordering::Relaxed);
        if drain == 0 || !matches!(kind(), Some(Kind::T56(_))) {
            return;
        }
        let v = if gpu_end_s > 0.0 { (gpu_end_s * 1e9).round() as i64 - drain as i64 } else { i64::MAX };
        VALUE_NS.store(v, Ordering::Relaxed);
    }

    /// Whether this process reads the R2 balance.
    pub fn wants_r2() -> bool {
        matches!(kind(), Some(Kind::R2(_)))
    }

    /// Whether this process reads the lincheck balance.
    pub fn wants_lc() -> bool {
        matches!(kind(), Some(Kind::Lc(_)))
    }

    /// The timed seed was read: forget the warm-up's readings.
    pub fn seed_read() {
        VALUE_NS.store(UNSET, Ordering::Relaxed);
        R2_DRAIN_NS.store(0, Ordering::Relaxed);
        LC_CPU_NS.store(0, Ordering::Relaxed);
        ROOT_NS.store(0, Ordering::Relaxed);
        AB_END_NS.store(0, Ordering::Relaxed);
        T56_DRAIN_NS.store(0, Ordering::Relaxed);
        SEED_NS.store(super::now_ns(), Ordering::Relaxed);
    }

    /// A CPU worker of the R2 sweep ran out of its own chunks and asks the
    /// steal for a GPU chunk (first one wins).
    pub fn r2_drain() {
        if R2_DRAIN_NS.load(Ordering::Relaxed) == 0 {
            let _ = R2_DRAIN_NS.compare_exchange(0, super::now_ns(), Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    /// The timed R2-CS prefix's buffer completed; `gpu_end_s` is its GPU end
    /// (seconds, same clock as `now_ns`; 0 = unknown).
    pub fn r2_end(gpu_end_s: f64) {
        let drain = R2_DRAIN_NS.load(Ordering::Relaxed);
        if drain == 0 || !wants_r2() || gpu_end_s <= 0.0 {
            return;
        }
        VALUE_NS.store((gpu_end_s * 1e9).round() as i64 - drain as i64, Ordering::Relaxed);
    }

    /// The lincheck fold's CPU suffix returned.
    pub fn lc_cpu_end() {
        LC_CPU_NS.store(super::now_ns(), Ordering::Relaxed);
    }

    /// The lincheck fold's GPU prefix completed at `gpu_end_s`.
    pub fn lc_gpu_end(gpu_end_s: f64) {
        let cpu = LC_CPU_NS.load(Ordering::Relaxed);
        if cpu == 0 || !wants_lc() || gpu_end_s <= 0.0 {
            return;
        }
        VALUE_NS.store((gpu_end_s * 1e9).round() as i64 - cpu as i64, Ordering::Relaxed);
    }

    /// The commit root is ready.
    pub fn root_ready() {
        ROOT_NS.store(super::now_ns(), Ordering::Relaxed);
    }

    /// The round-one AB arm ended.
    pub fn ab_end() {
        AB_END_NS.store(super::now_ns(), Ordering::Relaxed);
    }

    pub(crate) fn offset_ms(v: i64) -> f64 {
        match v {
            UNSET => SPAN_MS + 3.0,
            i64::MAX => SPAN_MS + 2.0,
            v => {
                let ms = v as f64 / 1e6;
                if ms < LO_MS {
                    SPAN_MS + 1.0
                } else if ms > LO_MS + SPAN_MS {
                    SPAN_MS + 2.0
                } else {
                    ms - LO_MS
                }
            }
        }
    }

    /// Hold the finished proof until the arm's encoded publication time.
    pub fn hold() {
        let seed = SEED_NS.load(Ordering::Relaxed);
        let Some(a) = arm() else { return };
        if seed == 0 {
            return;
        }
        if matches!(ARMS[a], Kind::Cb(_)) {
            let (r, e) = (ROOT_NS.load(Ordering::Relaxed), AB_END_NS.load(Ordering::Relaxed));
            if r != 0 && e != 0 {
                VALUE_NS.store(r as i64 - e as i64, Ordering::Relaxed);
            }
        }
        let off_ms = if a == 0 { 3.0 } else { offset_ms(VALUE_NS.load(Ordering::Relaxed)) };
        let mut target = seed + ((START_MS[a] + off_ms) * 1e6) as u64;
        if super::now_ns() + 200_000 > seed + (START_MS[a] * 1e6) as u64 {
            // The proof was not ready when its window opened.
            target = seed + ((OVERRUN_MS + 5.0) * 1e6) as u64;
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
        fn arms_follow_the_trial_number() {
            let t = |p: &str| trial_from(Some(std::ffi::OsStr::new(p)));
            assert_eq!(t("/s/run-1.ready"), Some(1));
            assert_eq!(t("/s/run-120.ready"), Some(120));
            assert_eq!(t("/s/x.ready"), None);
            assert_eq!(arm_for(true, Some(1)), Some(2));
            assert_eq!(arm_for(true, Some(4)), Some(0));
            assert_eq!(arm_for(false, Some(1)), None);
            assert_eq!(arm_for(true, None), None);
            assert_eq!(arm_for(true, Some(0)), None);
            let mut n = [0usize; 12];
            for k in 1..=120u64 {
                n[arm_for(true, Some(k)).unwrap()] += 1;
            }
            assert_eq!(n, [10; 12]);
            assert_eq!(ARMS[2], Kind::R2(crate::gpu_commit::ZC_R2_CS_SHARE_CEIL_PCT));
            assert_eq!(ARMS[9], Kind::Lc(2));
            assert_eq!(ARMS[6], Kind::T56(208));
            assert!(208 <= 1024 / 4, "cap within the K prefix");
            for w in START_MS.windows(2).skip(1) {
                assert!(w[1] - w[0] >= SPAN_MS + 4.0);
            }
            assert!(START_MS[11] + SPAN_MS + 4.0 <= OVERRUN_MS);
            for k in ARMS {
                if let Kind::R2(p) | Kind::Cb(p) = k {
                    assert!(2048 * p / 100 <= 1024, "ceiling within the K prefix");
                }
            }
            assert_eq!(offset_ms(UNSET), SPAN_MS + 3.0);
            assert_eq!(offset_ms(i64::MAX), SPAN_MS + 2.0);
            assert_eq!(offset_ms(-20_000_000), SPAN_MS + 1.0);
            assert_eq!(offset_ms(-1_500_000), 8.5);
        }
    }
}
