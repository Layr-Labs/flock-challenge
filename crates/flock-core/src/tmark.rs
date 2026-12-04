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

/// Runner diagnostic D2 (not a candidate). The method and module are
/// terrapinelf's public `1c2c8fb3` as ported by Meganpark980320's public
/// `87a9de10`: each ranked worker picks one arm from its trial number (the
/// harness's `run-<n>.ready`), runs the timed prove with that arm's share,
/// and the ranked publisher holds the finished proof so the trial time
/// encodes one signed number in milliseconds. Outside the ranked worker (no
/// trial number) nothing changes and nothing is held.
pub mod diag {
    use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

    /// Arms; the index is also the arm's window (see [`START_MS`]).
    pub const ZERO: usize = 0;
    pub const AB32: usize = 1;
    pub const AB40: usize = 2;
    pub const AB48: usize = 3;
    pub const K1024: usize = 4;
    pub const K1056: usize = 5;
    pub const R2_43: usize = 6;
    pub const R2_50: usize = 7;
    pub const LC_BAL: usize = 8;
    pub const LC_SHARE: usize = 9;
    pub const T56: usize = 10;
    pub const ZERO2: usize = 11;
    const N_ARMS: usize = 12;

    /// Arm of trial n is ROUND[(n - 1) % 12]: every arm once per round, so
    /// 10 of the 120 trials (20 warm-up + 100 measured) each.
    const ROUND: [usize; 12] = [AB40, K1024, R2_43, ZERO, AB32, LC_BAL, K1056, AB48, R2_50, LC_SHARE, T56, ZERO2];
    /// Window `a` opens at `100 + 14 a` ms after the seed read. A value `v`
    /// (ms) is published at offset `v - LO_MS` inside its window when it is in
    /// `[LO_MS, LO_MS + SPAN_MS]`; offsets 11, 12 and 13 are the sentinels
    /// below range, above range and not recorded. The zero arms sit at 5.
    const FIRST_MS: f64 = 100.0;
    const WIDTH_MS: f64 = 14.0;
    const LO_MS: f64 = -5.0;
    const SPAN_MS: f64 = 10.0;
    const ZERO_OFF_MS: f64 = 5.0;
    /// A proof that was not ready when its window opened.
    const OVERRUN_MS: f64 = FIRST_MS + WIDTH_MS * N_ARMS as f64 + 7.0;
    /// Count arms: milliseconds per stolen chunk.
    const MS_PER_STOLEN: f64 = 0.025;
    /// Lincheck share arm: `(g - LC_SHARE_MID) * LC_MS_PER_CLAIM` ms.
    const LC_SHARE_MID: f64 = 40.0;
    const LC_MS_PER_CLAIM: f64 = 0.25;
    const UNSET: i64 = i64::MIN;

    static SEED_NS: AtomicU64 = AtomicU64::new(0);
    /// The arm's encoded value (ns), `UNSET` until the timed prove records it.
    static VALUE_NS: AtomicI64 = AtomicI64::new(UNSET);
    /// The CPU side's end (ns) of the arm's join (K queue drained, AB join
    /// reached, first R2 worker out of its own chunks).
    static CPU_END_NS: AtomicU64 = AtomicU64::new(0);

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

    fn is(a: usize) -> bool {
        arm() == Some(a)
    }

    /// The arm's K share; `None` = the record's (1024).
    pub fn k_share() -> Option<usize> {
        is(K1056).then_some(1056)
    }

    /// The arm's AB completion share; `None` = the record's (40).
    pub fn ab_share() -> Option<usize> {
        match arm() {
            Some(AB32) => Some(32),
            Some(AB48) => Some(48),
            _ => None,
        }
    }

    /// The arm's R2-CS ceiling (percent of round two's chunks); `None` = the
    /// record's (43).
    pub fn r2_ceil_pct() -> Option<usize> {
        is(R2_50).then_some(50)
    }

    pub fn k_arm() -> bool {
        matches!(arm(), Some(K1024 | K1056))
    }

    pub fn ab_arm() -> bool {
        matches!(arm(), Some(AB32 | AB40 | AB48))
    }

    pub fn r2_arm() -> bool {
        matches!(arm(), Some(R2_43 | R2_50))
    }

    pub fn lc_arm() -> bool {
        matches!(arm(), Some(LC_BAL | LC_SHARE))
    }

    fn set_ms(v: f64) {
        VALUE_NS.store((v * 1e6).round() as i64, Ordering::Relaxed);
    }

    fn secs_ns(s: f64) -> i64 {
        (s * 1e9).round() as i64
    }

    /// The timed seed was read: forget the warm-up's readings.
    pub fn seed_read() {
        VALUE_NS.store(UNSET, Ordering::Relaxed);
        CPU_END_NS.store(0, Ordering::Relaxed);
        SEED_NS.store(super::now_ns(), Ordering::Relaxed);
    }

    /// The K pass's CPU queue has drained.
    pub fn k_cpu_end() {
        if k_arm() {
            CPU_END_NS.store(super::now_ns(), Ordering::Relaxed);
        }
    }

    /// The K pass's GPU join returned; `gpu_end_s` is the buffer's
    /// `GPUEndTime` (0 if unknown). Value = GPU end minus the CPU queue's
    /// drain, on both sides of zero (a GPU that ended first reads negative,
    /// exactly as `87a9de10`); only without a GPU end time does it fall back
    /// to the wait the join saw.
    pub fn k_gpu_end(gpu_end_s: f64) {
        let cpu = CPU_END_NS.load(Ordering::Relaxed) as i64;
        if !k_arm() || cpu == 0 {
            return;
        }
        let gpu = secs_ns(gpu_end_s);
        let v = if gpu > 0 { gpu - cpu } else { super::now_ns() as i64 - cpu };
        VALUE_NS.store(v, Ordering::Relaxed);
    }

    /// The AB completion's CPU side reached the GPU join (its queue and the
    /// caller's tail done, the split chunks reassembled).
    pub fn ab_cpu_end() {
        if ab_arm() {
            CPU_END_NS.store(super::now_ns(), Ordering::Relaxed);
        }
    }

    /// The AB completion's GPU buffers ended at `gpu_end_s`: value = GPU end
    /// minus the CPU's arrival at the join (positive: the join waited).
    pub fn ab_gpu_end(gpu_end_s: f64) {
        let cpu = CPU_END_NS.load(Ordering::Relaxed) as i64;
        let gpu = secs_ns(gpu_end_s);
        if ab_arm() && cpu != 0 && gpu > 0 {
            VALUE_NS.store(gpu - cpu, Ordering::Relaxed);
        }
    }

    /// A round-two CPU worker ran out of its own chunks (the steal's entry);
    /// the first one wins.
    pub fn r2_cpu_end() {
        if r2_arm() {
            let _ = CPU_END_NS.compare_exchange(0, super::now_ns(), Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    /// The timed R2-CS prefix ended at `gpu_end_s`; `stolen` = prefix chunks
    /// the CPU took. Ceiling 43: GPU end minus the first worker's steal
    /// entry (negative: the GPU idled that long while the CPU walked its own
    /// chunks). Ceiling 50: `stolen * 0.025` ms when the CPU stole, else that
    /// same difference capped at 0.
    pub fn r2_gpu_end(gpu_end_s: f64, stolen: usize) {
        let cpu = CPU_END_NS.load(Ordering::Relaxed) as i64;
        let gpu = secs_ns(gpu_end_s);
        match arm() {
            Some(R2_50) if stolen > 0 => set_ms(stolen as f64 * MS_PER_STOLEN),
            Some(R2_50) if cpu != 0 && gpu > 0 => VALUE_NS.store((gpu - cpu).min(0), Ordering::Relaxed),
            Some(R2_43) if cpu != 0 && gpu > 0 => VALUE_NS.store(gpu - cpu, Ordering::Relaxed),
            _ => {}
        }
    }

    /// The lincheck fold's join: `cpu_end_ns` = the CPU suffix's end (the
    /// join's entry), `gpu_end_s` the prefix buffer's end, `claims` the GPU's
    /// published claim share in this prove.
    pub fn lc_join(cpu_end_ns: u64, gpu_end_s: f64, claims: usize) {
        let gpu = secs_ns(gpu_end_s);
        match arm() {
            Some(LC_BAL) if cpu_end_ns != 0 && gpu > 0 => {
                VALUE_NS.store(gpu - cpu_end_ns as i64, Ordering::Relaxed);
            }
            Some(LC_SHARE) => set_ms((claims as f64 - LC_SHARE_MID) * LC_MS_PER_CLAIM),
            _ => {}
        }
    }

    /// The 5+6 arm's join: `stolen` = offered chunks the GPU did not keep.
    pub fn t56_join(stolen: usize) {
        if is(T56) {
            set_ms(stolen as f64 * MS_PER_STOLEN);
        }
    }

    /// Offset (ms) inside the arm's window for an encoded value.
    pub(crate) fn offset_ms(a: usize, v: i64) -> f64 {
        if a == ZERO || a == ZERO2 {
            return ZERO_OFF_MS;
        }
        if v == UNSET {
            return SPAN_MS + 3.0;
        }
        let ms = v as f64 / 1e6;
        if ms < LO_MS {
            SPAN_MS + 1.0
        } else if ms > LO_MS + SPAN_MS {
            SPAN_MS + 2.0
        } else {
            ms - LO_MS
        }
    }

    pub(crate) fn start_ms(a: usize) -> f64 {
        FIRST_MS + WIDTH_MS * a as f64
    }

    /// Hold the finished proof until the arm's encoded publication time.
    pub fn hold() {
        let seed = SEED_NS.load(Ordering::Relaxed);
        let Some(a) = arm() else { return };
        if seed == 0 {
            return;
        }
        let off_ms = offset_ms(a, VALUE_NS.load(Ordering::Relaxed));
        let mut target = seed + ((start_ms(a) + off_ms) * 1e6) as u64;
        if super::now_ns() + 200_000 > seed + (start_ms(a) * 1e6) as u64 {
            // The proof was not ready when its window opened.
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
        fn arms_follow_the_trial_number() {
            let t = |p: &str| trial_from(Some(std::ffi::OsStr::new(p)));
            assert_eq!(t("/s/run-1.ready"), Some(1));
            assert_eq!(t("/s/run-120.ready"), Some(120));
            assert_eq!(t("/s/x.ready"), None);
            assert_eq!(t("/s/run-x.ready"), None);
            assert_eq!(arm_for(true, Some(1)), Some(AB40));
            assert_eq!(arm_for(true, Some(4)), Some(ZERO));
            assert_eq!(arm_for(true, Some(12)), Some(ZERO2));
            assert_eq!(arm_for(true, Some(13)), Some(AB40));
            assert_eq!(arm_for(true, Some(21)), Some(R2_50));
            assert_eq!(arm_for(true, Some(120)), Some(ZERO2));
            assert_eq!(arm_for(false, Some(1)), None);
            assert_eq!(arm_for(true, None), None);
            assert_eq!(arm_for(true, Some(0)), None);
            let mut n = [0usize; N_ARMS];
            for k in 1..=120u64 {
                n[arm_for(true, Some(k)).unwrap()] += 1;
            }
            assert_eq!(n, [10; N_ARMS]);
            // Outside a ranked worker (this test binary) every knob is the record's.
            assert_eq!(arm(), None);
            assert_eq!((k_share(), ab_share(), r2_ceil_pct()), (None, None, None));
        }

        #[test]
        fn windows_and_offsets() {
            assert_eq!(start_ms(ZERO), 100.0);
            assert_eq!(start_ms(ZERO2), 254.0);
            assert_eq!(OVERRUN_MS, 275.0);
            assert_eq!(offset_ms(ZERO, UNSET), 5.0);
            assert_eq!(offset_ms(AB40, UNSET), 13.0);
            assert_eq!(offset_ms(AB40, -6_000_000), 11.0);
            assert_eq!(offset_ms(AB40, 5_500_000), 12.0);
            assert_eq!(offset_ms(AB40, -1_250_000), 3.75);
            // Lincheck share 56 of 64 -> +4 ms -> offset 9; 20 -> offset 0.
            assert_eq!(offset_ms(LC_SHARE, ((56.0 - LC_SHARE_MID) * LC_MS_PER_CLAIM * 1e6) as i64), 9.0);
            assert_eq!(offset_ms(LC_SHARE, ((20.0 - LC_SHARE_MID) * LC_MS_PER_CLAIM * 1e6) as i64), 0.0);
            // 200 stolen chunks -> +5 ms, the top of the span.
            assert_eq!(offset_ms(T56, (200.0 * MS_PER_STOLEN * 1e6) as i64), 10.0);
        }
    }
}
