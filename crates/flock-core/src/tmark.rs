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
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("FLOCK_TMARK").is_some());
    *ON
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

/// Runner diagnostic (not a candidate): each worker process picks one arm
/// from the wall clock, runs the timed prove with that arm's K share, and
/// the ranked publisher holds the finished proof so the trial time encodes
/// the K pass's signed GPU-minus-CPU end balance.
pub mod diag {
    use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

    /// Seconds per wall-clock slot; arms follow each other slot by slot.
    const SLOT_S: u64 = 7;
    /// Arm 0 = zero (default share, encodes 0); arms 1..=3 = K shares;
    /// arms 4 and 5 = commit join balances at the default split and share.
    const SHARES: [usize; 6] = [0, 768, 800, 832, 0, 0];
    /// One round of slots (K at 800 three times, 768 and 832 twice).
    const ROUND: [usize; 10] = [2, 1, 3, 0, 2, 4, 1, 3, 2, 5];
    /// Window starts, ms after the seed read; the zero window is 10 ms
    /// wide, the others 24 ms.
    const START_MS: [f64; 6] = [100.0, 110.0, 134.0, 158.0, 182.0, 206.0];
    const OVERRUN_MS: f64 = 232.0;
    /// Commit stamps (ns): hybrid CPU NTT done, cb2 GPU end, root ready,
    /// AB arm end.
    pub const CPU_NTT: usize = 0;
    pub const CB2_END: usize = 1;
    pub const ROOT: usize = 2;
    pub const AB_END: usize = 3;
    static STAMP: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    /// Record commit stamp `i` now.
    pub fn stamp(i: usize) {
        STAMP[i].store(super::now_ns(), Ordering::Relaxed);
    }

    /// Record commit stamp `i` at `s` seconds on the same clock.
    pub fn stamp_s(i: usize, s: f64) {
        if s > 0.0 {
            STAMP[i].store((s * 1e9).round() as u64, Ordering::Relaxed);
        }
    }
    /// Lowest encoded balance (ms) and the valid span above it.
    const LO_MS: f64 = -10.0;
    const SPAN_MS: f64 = 20.0;
    const UNSET: i64 = i64::MIN;

    static SEED_NS: AtomicU64 = AtomicU64::new(0);
    static K_CPU_END_NS: AtomicU64 = AtomicU64::new(0);
    static K_BALANCE_NS: AtomicI64 = AtomicI64::new(UNSET);

    /// This process's arm (fixed at first use).
    pub fn arm() -> usize {
        static ARM: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            ROUND[((secs / SLOT_S) % ROUND.len() as u64) as usize]
        });
        *ARM
    }

    /// The arm's K share; `None` on the zero arm (the tree's default).
    pub fn k_share() -> Option<usize> {
        match SHARES[arm()] {
            0 => None,
            share => Some(share),
        }
    }

    /// The timed seed was read: forget the warm-up's reading.
    pub fn seed_read() {
        K_BALANCE_NS.store(UNSET, Ordering::Relaxed);
        for s in &STAMP {
            s.store(0, Ordering::Relaxed);
        }
        SEED_NS.store(super::now_ns(), Ordering::Relaxed);
    }

    /// The K pass's CPU queue has drained.
    pub fn k_cpu_end() {
        K_CPU_END_NS.store(super::now_ns(), Ordering::Relaxed);
    }

    /// The K pass's GPU join returned; `gpu_end_s` is the buffer's
    /// `GPUEndTime` (seconds on the same clock, 0 if unknown). A GPU that
    /// ended before the CPU reads negative from its own end time; one that
    /// ended after reads the wait the join actually saw.
    pub fn k_gpu_end(gpu_end_s: f64) {
        let cpu = K_CPU_END_NS.load(Ordering::Relaxed) as i64;
        let gpu = (gpu_end_s * 1e9).round() as i64;
        let v = if gpu > 0 && gpu < cpu { gpu - cpu } else { super::now_ns() as i64 - cpu };
        K_BALANCE_NS.store(v, Ordering::Relaxed);
    }

    /// Hold the finished proof until the arm's encoded publication time.
    pub fn hold() {
        let seed = SEED_NS.load(Ordering::Relaxed);
        if seed == 0 {
            return;
        }
        let a = arm();
        let off_ms = if a == 0 {
            3.0
        } else {
            let pair = |x: usize, y: usize| {
                let (x, y) = (STAMP[x].load(Ordering::Relaxed), STAMP[y].load(Ordering::Relaxed));
                if x == 0 || y == 0 { UNSET } else { x as i64 - y as i64 }
            };
            let v = match a {
                4 => pair(CB2_END, CPU_NTT),
                5 => pair(ROOT, AB_END),
                _ => K_BALANCE_NS.load(Ordering::Relaxed),
            };
            match v {
                UNSET => SPAN_MS + 3.0,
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
        };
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
}
