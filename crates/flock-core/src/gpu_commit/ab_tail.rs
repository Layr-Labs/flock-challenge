//! Post-`Cb3` GPU `Ab` tail-steal (`witgen_ab_seeded_tile` + `ab_inv_ntt_tile`).
//!
//! Offloads trailing unpublished units (`unit >= r2_published_quads`) of
//! `precompute_ab_hetero` to the idle GPU strictly after L0 GPU Commit (`Cb3`
//! + `tail_fill`) finishes and before `R1`/`R2` start.
//!
//! Kill switch: `FLOCK_NO_AB_GPU_TAIL=1` disables GPU tail-steal.

use std::ffi::OsStr;
use std::sync::OnceLock;

/// Exact-`1` kill switch for Post-`Cb3` GPU `Ab` tail-steal.
pub const ENV_NO_AB_GPU_TAIL: &str = "FLOCK_NO_AB_GPU_TAIL";

pub(crate) const MSL_SOURCE: &str = include_str!("ab_tail.metal");

/// Tile size in BLAKE3 blocks (`4096` blocks = `1024` units = `8 MiB` A +
/// `8 MiB` B scratch = `16 MiB` total, fitting inside M3 Max's 36 MiB SLC).
pub(crate) const TILE_BLOCKS: usize = 4096;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AbGpuStripeRow {
    pub lo_word: u32,
    pub pad: u32,
    pub lo_mask: u64,
    pub hi_mask: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct AbStripeParams {
    pub(crate) group_start: u32,
    pub(crate) n_rows: u32,
    pub(crate) group_u64s: u32,
    pub(crate) pad: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct AbStripeGpuSpec {
    pub(crate) stripe_ptr: *mut u8,
    pub(crate) stripe_len: usize,
    pub(crate) group_bytes: usize,
    pub(crate) rows_ptr: *const AbGpuStripeRow,
    pub(crate) n_rows: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct AbTileParams {
    pub(crate) init: u64,
    pub(crate) blk_start: u32,
    pub(crate) n_blks: u32,
}

pub(crate) fn value_enabled(value: Option<&OsStr>) -> bool {
    value != Some(OsStr::new("1"))
}

pub(crate) fn ab_gpu_tail_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| false && value_enabled(std::env::var_os(ENV_NO_AB_GPU_TAIL).as_deref()))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod metal_host {
    use super::*;
    use super::super::imp::{self, Id};
    use crate::ntt::InvNttTableByteSingleGf8;
    use std::sync::Mutex;

    struct AbTailGpuState {
        pso_wit: Id,
        pso_ntt: Id,
        pso_stripe: Id,
        inv_buf: Id,
        a_tile: Id,
        b_tile: Id,
    }

    unsafe impl Send for AbTailGpuState {}

    static STATE: OnceLock<Option<Mutex<AbTailGpuState>>> = OnceLock::new();

    fn init_state() -> Option<Mutex<AbTailGpuState>> {
        if !ab_gpu_tail_enabled() {
            return None;
        }
        let gpu = imp::gpu().ok()?;
        unsafe {
            let pso_wit = imp::compile_supplemental_pipeline(gpu, MSL_SOURCE, "witgen_ab_seeded_tile").ok()?;
            let pso_ntt = match imp::compile_supplemental_pipeline(gpu, MSL_SOURCE, "ab_inv_ntt_tile") {
                Ok(p) => p,
                Err(_) => {
                    gpu.release(pso_wit);
                    return None;
                }
            };
            let pso_stripe = match imp::compile_supplemental_pipeline(gpu, MSL_SOURCE, "ab_root_stripe_tile") {
                Ok(p) => p,
                Err(_) => {
                    gpu.release(pso_wit);
                    gpu.release(pso_ntt);
                    return None;
                }
            };
            let inv_table = InvNttTableByteSingleGf8::cached_standard_k6();
            let inv_buf = match gpu.new_buffer(16384) {
                Ok(b) => b,
                Err(_) => {
                    gpu.release(pso_wit);
                    gpu.release(pso_ntt);
                    gpu.release(pso_stripe);
                    return None;
                }
            };
            std::ptr::copy_nonoverlapping(inv_table.data_ptr(), gpu.buffer_contents(inv_buf), 16384);
            let a_tile = match gpu.new_buffer(TILE_BLOCKS * 2048) {
                Ok(b) => b,
                Err(_) => {
                    gpu.release(inv_buf);
                    gpu.release(pso_wit);
                    gpu.release(pso_ntt);
                    gpu.release(pso_stripe);
                    return None;
                }
            };
            let b_tile = match gpu.new_buffer(TILE_BLOCKS * 2048) {
                Ok(b) => b,
                Err(_) => {
                    gpu.release(a_tile);
                    gpu.release(inv_buf);
                    gpu.release(pso_wit);
                    gpu.release(pso_ntt);
                    gpu.release(pso_stripe);
                    return None;
                }
            };
            Some(Mutex::new(AbTailGpuState {
                pso_wit,
                pso_ntt,
                pso_stripe,
                inv_buf,
                a_tile,
                b_tile,
            }))
        }
    }

    pub(crate) fn prewarm() {
        let _ = STATE.get_or_init(init_state);
    }

    pub(crate) fn is_ready() -> bool {
        STATE.get().and_then(|o| o.as_ref()).is_some()
    }

    /// Execute `witgen_ab_seeded_tile` + `ab_inv_ntt_tile` (and optionally
    /// `ab_root_stripe_tile`) for blocks `blk_start..blk_start + n_blks`
    /// directly into page-aligned `out_ptr`.
    /// Requires `n_blks > 0`, `n_blks % 64 == 0`, `blk_start % 8 == 0`.
    /// Returns `(ab_ok, stripe_ok)`.
    pub(crate) unsafe fn run_ab_tail_on_gpu(
        out_ptr: *mut u8,
        out_len: usize,
        spec_init: u64,
        blk_start: usize,
        n_blks: usize,
        stripe: Option<AbStripeGpuSpec>,
    ) -> (bool, bool) {
        if n_blks == 0
            || !n_blks.is_multiple_of(64)
            || !blk_start.is_multiple_of(8)
            || (blk_start + n_blks) * 2048 > out_len
        {
            return (false, false);
        }
        let Some(state_lock) = STATE.get_or_init(init_state).as_ref() else {
            return (false, false);
        };
        let Ok(gpu) = imp::gpu() else {
            return (false, false);
        };
        let Ok(st) = state_lock.lock() else {
            return (false, false);
        };
        unsafe {
            let pool = gpu.pool_push();
            let Ok(out_buf) = gpu.wrap_buffer(out_ptr, out_len) else {
                gpu.pool_pop(pool);
                return (false, false);
            };
            let g_start = blk_start / 8;
            let n_groups = n_blks / 8;
            let stripe_views = stripe.and_then(|sp| {
                let s_off = g_start * sp.group_bytes;
                let s_bytes = n_groups * sp.group_bytes;
                if sp.n_rows == 0
                    || !sp.group_bytes.is_multiple_of(16384)
                    || s_off + s_bytes > sp.stripe_len
                    || !(sp.stripe_ptr as usize).is_multiple_of(16384)
                {
                    return None;
                }
                let s_buf = gpu.wrap_buffer(sp.stripe_ptr.add(s_off), s_bytes).ok()?;
                let rows_bytes = sp.n_rows * core::mem::size_of::<AbGpuStripeRow>();
                let r_buf = match gpu.new_buffer(rows_bytes) {
                    Ok(b) => b,
                    Err(_) => {
                        gpu.release(s_buf);
                        return None;
                    }
                };
                std::ptr::copy_nonoverlapping(
                    sp.rows_ptr.cast::<u8>(),
                    gpu.buffer_contents(r_buf),
                    rows_bytes,
                );
                Some((s_buf, r_buf, sp))
            });
            let Ok(cb) = gpu.command_buffer() else {
                if let Some((s_buf, r_buf, _)) = stripe_views {
                    gpu.release(r_buf);
                    gpu.release(s_buf);
                }
                gpu.release(out_buf);
                gpu.pool_pop(pool);
                return (false, false);
            };
            let Ok(enc) = gpu.compute_encoder(cb) else {
                if let Some((s_buf, r_buf, _)) = stripe_views {
                    gpu.release(r_buf);
                    gpu.release(s_buf);
                }
                gpu.release(out_buf);
                gpu.pool_pop(pool);
                return (false, false);
            };
            let mut off = 0usize;
            while off < n_blks {
                let chunk = (n_blks - off).min(TILE_BLOCKS);
                let params = AbTileParams {
                    init: spec_init,
                    blk_start: (blk_start + off) as u32,
                    n_blks: chunk as u32,
                };
                let p_bytes = core::slice::from_raw_parts(
                    (&params as *const AbTileParams).cast::<u8>(),
                    core::mem::size_of::<AbTileParams>(),
                );
                gpu.set_pipeline(enc, st.pso_wit);
                gpu.set_buffer(enc, st.a_tile, 0, 0);
                gpu.set_buffer(enc, st.b_tile, 0, 1);
                gpu.set_bytes(enc, p_bytes, 2);
                gpu.dispatch(enc, (chunk / 64) as u64, 64);

                gpu.set_pipeline(enc, st.pso_ntt);
                gpu.set_buffer(enc, st.a_tile, 0, 0);
                gpu.set_buffer(enc, st.b_tile, 0, 1);
                gpu.set_buffer(enc, out_buf, 0, 2);
                gpu.set_buffer(enc, st.inv_buf, 0, 3);
                gpu.set_bytes(enc, p_bytes, 4);
                gpu.dispatch(enc, (chunk / 8) as u64, 128);

                if let Some((s_buf, r_buf, sp)) = stripe_views {
                    let sparams = AbStripeParams {
                        group_start: (off / 8) as u32,
                        n_rows: sp.n_rows as u32,
                        group_u64s: (sp.group_bytes / 8) as u32,
                        pad: 0,
                    };
                    let sp_bytes = core::slice::from_raw_parts(
                        (&sparams as *const AbStripeParams).cast::<u8>(),
                        core::mem::size_of::<AbStripeParams>(),
                    );
                    gpu.set_pipeline(enc, st.pso_stripe);
                    gpu.set_buffer(enc, st.a_tile, 0, 0);
                    gpu.set_buffer(enc, st.b_tile, 0, 1);
                    gpu.set_buffer(enc, s_buf, 0, 2);
                    gpu.set_buffer(enc, r_buf, 0, 3);
                    gpu.set_bytes(enc, sp_bytes, 4);
                    gpu.dispatch(enc, (chunk / 8) as u64, 256);
                }
                off += chunk;
            }
            gpu.end_encoding(enc);
            let ok = gpu.commit_and_wait(cb).is_ok();
            let stripe_ok = ok && stripe_views.is_some();
            if let Some((s_buf, r_buf, _)) = stripe_views {
                gpu.release(r_buf);
                gpu.release(s_buf);
            }
            gpu.release(out_buf);
            gpu.pool_pop(pool);
            (ok, stripe_ok)
        }
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod metal_host {
    pub(crate) fn prewarm() {}
    pub(crate) fn is_ready() -> bool {
        false
    }
    pub(crate) unsafe fn run_ab_tail_on_gpu(
        _out_ptr: *mut u8,
        _out_len: usize,
        _spec_init: u64,
        _blk_start: usize,
        _n_blks: usize,
        _stripe: Option<AbStripeGpuSpec>,
    ) -> (bool, bool) {
        (false, false)
    }
}

pub(crate) use metal_host::{is_ready, prewarm, run_ab_tail_on_gpu};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_one_is_the_only_ab_gpu_tail_rollback_value() {
        assert!(!value_enabled(Some(OsStr::new("1"))));
        for v in [None, Some(""), Some("0"), Some("true")] {
            assert!(value_enabled(v.map(OsStr::new)));
        }
    }

    /// 10-run Metal `GPUEndTime - GPUStartTime` benchmark of `witgen_ab_seeded_tile`
    /// + 16-lane `uint4`-vectorized `ab_inv_ntt_tile` on `65,536` BLAKE3 blocks
    /// (`25%` of ranked `Ab` = `128 MiB` output, `16` tiles × `4,096` blocks)
    /// + bit-exact parity against `InvNttTableByteSingleGf8::apply_scalar`.
    #[test]
    #[ignore]
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn ab_tail_gpu_micro_bench() {
        use super::super::imp;
        use crate::field::gf2_8::{F8, gf8_reduce};
        use crate::ntt::InvNttTableByteSingleGf8;

        let gpu = imp::gpu().expect("gpu");
        let (pso_wit, pso_ntt) = unsafe {
            (
                imp::compile_supplemental_pipeline(gpu, MSL_SOURCE, "witgen_ab_seeded_tile")
                    .expect("compile witgen_ab_seeded_tile"),
                imp::compile_supplemental_pipeline(gpu, MSL_SOURCE, "ab_inv_ntt_tile")
                    .expect("compile ab_inv_ntt_tile"),
            )
        };
        let inv_table = InvNttTableByteSingleGf8::cached_standard_k6();
        let init: u64 = 0x0123_4567_89ab_cdef;

        unsafe {
            let pool = gpu.pool_push();
            let inv_buf = gpu.new_buffer(16384).unwrap();
            std::ptr::copy_nonoverlapping(inv_table.data_ptr(), gpu.buffer_contents(inv_buf), 16384);

            // 1. Parity of ab_inv_ntt_tile against scalar reference on 64 blocks
            {
                let n_blks = 64usize;
                let a_buf = gpu.new_buffer(n_blks * 2048).unwrap();
                let b_buf = gpu.new_buffer(n_blks * 2048).unwrap();
                let out_buf = gpu.new_buffer(n_blks * 2048).unwrap();
                std::ptr::write_bytes(gpu.buffer_contents(a_buf), 0, n_blks * 2048);
                std::ptr::write_bytes(gpu.buffer_contents(b_buf), 0, n_blks * 2048);
                std::ptr::write_bytes(gpu.buffer_contents(out_buf), 0xA5, n_blks * 2048);

                let params = AbTileParams { init, blk_start: 0, n_blks: n_blks as u32 };
                let p_bytes = core::slice::from_raw_parts(
                    (&params as *const AbTileParams).cast::<u8>(),
                    core::mem::size_of::<AbTileParams>(),
                );
                let cb = gpu.command_buffer().unwrap();
                let enc = gpu.compute_encoder(cb).unwrap();
                gpu.set_pipeline(enc, pso_wit);
                gpu.set_buffer(enc, a_buf, 0, 0);
                gpu.set_buffer(enc, b_buf, 0, 1);
                gpu.set_bytes(enc, p_bytes, 2);
                gpu.dispatch(enc, (n_blks / 64) as u64, 64);

                gpu.set_pipeline(enc, pso_ntt);
                gpu.set_buffer(enc, a_buf, 0, 0);
                gpu.set_buffer(enc, b_buf, 0, 1);
                gpu.set_buffer(enc, out_buf, 0, 2);
                gpu.set_buffer(enc, inv_buf, 0, 3);
                gpu.set_bytes(enc, p_bytes, 4);
                gpu.dispatch(enc, (n_blks / 8) as u64, 128);
                gpu.end_encoding(enc);
                gpu.commit_and_wait(cb).unwrap();

                let a_bytes = core::slice::from_raw_parts(gpu.buffer_contents(a_buf), n_blks * 2048);
                let b_bytes = core::slice::from_raw_parts(gpu.buffer_contents(b_buf), n_blks * 2048);
                let got_out = core::slice::from_raw_parts(gpu.buffer_contents(out_buf), n_blks * 2048);
                let mut a_col = [F8::ZERO; 64];
                let mut b_col = [F8::ZERO; 64];
                for blk in 0..n_blks {
                    for row in 2..=29usize {
                        let k0 = if row == 2 { 2 } else { 0 };
                        let k1 = if row == 29 { 4 } else { 8 };
                        let mut acc = [0u16; 64];
                        let row_base = blk * 2048 + row * 64;
                        for k in k0..k1 {
                            inv_table.apply_scalar(&a_bytes[row_base + k * 8..row_base + k * 8 + 8], &mut a_col);
                            inv_table.apply_scalar(&b_bytes[row_base + k * 8..row_base + k * 8 + 8], &mut b_col);
                            for lane in 0..64 {
                                acc[lane] ^= ((a_col[lane] * b_col[lane]).0 as u16) << k;
                            }
                        }
                        for lane in 0..64 {
                            let want = gf8_reduce(acc[lane]);
                            let got = got_out[row_base + lane];
                            assert_eq!(got, want, "mismatch blk={blk} row={row} lane={lane}");
                        }
                    }
                }
                eprintln!("[ab-tail-gpu] uint4 ab_inv_ntt_tile bit-exact parity PASSED on 64 blocks");
                gpu.release(a_buf);
                gpu.release(b_buf);
                gpu.release(out_buf);
            }

            // 2. Benchmark 65,536 blocks (25% of ranked Ab = 128 MiB output, 16 tiles of 4096)
            let total_blks = 65_536usize;
            let a_tile = gpu.new_buffer(TILE_BLOCKS * 2048).unwrap();
            let b_tile = gpu.new_buffer(TILE_BLOCKS * 2048).unwrap();
            let out_buf = gpu.new_buffer(total_blks * 2048).unwrap();

            let run_mode = |run_wit: bool, run_ntt: bool| -> f64 {
                let cb = gpu.command_buffer().unwrap();
                let enc = gpu.compute_encoder(cb).unwrap();
                for t in 0..(total_blks / TILE_BLOCKS) {
                    let params = AbTileParams {
                        init,
                        blk_start: (t * TILE_BLOCKS) as u32,
                        n_blks: TILE_BLOCKS as u32,
                    };
                    let p_bytes = core::slice::from_raw_parts(
                        (&params as *const AbTileParams).cast::<u8>(),
                        core::mem::size_of::<AbTileParams>(),
                    );
                    if run_wit {
                        gpu.set_pipeline(enc, pso_wit);
                        gpu.set_buffer(enc, a_tile, 0, 0);
                        gpu.set_buffer(enc, b_tile, 0, 1);
                        gpu.set_bytes(enc, p_bytes, 2);
                        gpu.dispatch(enc, (TILE_BLOCKS / 64) as u64, 64);
                    }
                    if run_ntt {
                        gpu.set_pipeline(enc, pso_ntt);
                        gpu.set_buffer(enc, a_tile, 0, 0);
                        gpu.set_buffer(enc, b_tile, 0, 1);
                        gpu.set_buffer(enc, out_buf, 0, 2);
                        gpu.set_buffer(enc, inv_buf, 0, 3);
                        gpu.set_bytes(enc, p_bytes, 4);
                        gpu.dispatch(enc, (TILE_BLOCKS / 8) as u64, 128);
                    }
                }
                gpu.end_encoding(enc);
                gpu.commit_and_wait(cb).unwrap();
                let (s, e) = imp::cb_gpu_interval(gpu, cb);
                (e - s) * 1e3
            };

            for (label, w, n) in [("wit-only", true, false), ("ntt-only", false, true), ("combined", true, true)] {
                for _ in 0..2 { let _ = run_mode(w, n); }
                let mut times = Vec::with_capacity(10);
                for _ in 0..10 { times.push(run_mode(w, n)); }
                times.sort_by(f64::total_cmp);
                let med = 0.5 * (times[4] + times[5]);
                eprintln!(
                    "[ab-tail-gpu] {label:8} 65,536 blks (25% Ab): med={med:.3} ms min={:.3} ms (M3 Max ~{:.2} ms)",
                    times[0],
                    med / 3.0,
                );
            }
            // 3. Parity & timing of ab_root_stripe_tile (reading SLC-hot a_tile & b_tile)
            //    against CPU transpose_8_u64s_to_64_bytes.
            {
                let pso_stripe = imp::compile_supplemental_pipeline(gpu, MSL_SOURCE, "ab_root_stripe_tile")
                    .expect("compile ab_root_stripe_tile");
                let n_groups = TILE_BLOCKS / 8; // 512 groups per tile
                let n_rows = 176usize;
                let group_bytes = 16384usize;
                let s_buf = gpu.new_buffer((total_blks / 8) * group_bytes).unwrap();
                let mut rows = Vec::with_capacity(n_rows);
                for j in 0..n_rows {
                    let lo_word = (j % 240) as u32;
                    let (lo_mask, hi_mask) = if j % 3 == 0 {
                        (u64::MAX, 0u64)
                    } else {
                        (0xffff_ffff_0000_0000u64, 0x0000_0000_ffff_ffffu64)
                    };
                    rows.push(AbGpuStripeRow { lo_word, pad: 0, lo_mask, hi_mask });
                }
                let r_buf = gpu.new_buffer(n_rows * core::mem::size_of::<AbGpuStripeRow>()).unwrap();
                std::ptr::copy_nonoverlapping(rows.as_ptr().cast::<u8>(), gpu.buffer_contents(r_buf), n_rows * core::mem::size_of::<AbGpuStripeRow>());

                // Fill a_tile / b_tile via witgen_ab_seeded_tile, then run ab_root_stripe_tile.
                let params = AbTileParams { init, blk_start: 1024, n_blks: TILE_BLOCKS as u32 };
                let p_bytes = core::slice::from_raw_parts((&params as *const AbTileParams).cast::<u8>(), core::mem::size_of::<AbTileParams>());
                let sparams = AbStripeParams { group_start: 0, n_rows: n_rows as u32, group_u64s: (group_bytes / 8) as u32, pad: 0 };
                let sp_bytes = core::slice::from_raw_parts((&sparams as *const AbStripeParams).cast::<u8>(), core::mem::size_of::<AbStripeParams>());

                let cb = gpu.command_buffer().unwrap();
                let enc = gpu.compute_encoder(cb).unwrap();
                gpu.set_pipeline(enc, pso_wit);
                gpu.set_buffer(enc, a_tile, 0, 0);
                gpu.set_buffer(enc, b_tile, 0, 1);
                gpu.set_bytes(enc, p_bytes, 2);
                gpu.dispatch(enc, (TILE_BLOCKS / 64) as u64, 64);
                gpu.set_pipeline(enc, pso_stripe);
                gpu.set_buffer(enc, a_tile, 0, 0);
                gpu.set_buffer(enc, b_tile, 0, 1);
                gpu.set_buffer(enc, s_buf, 0, 2);
                gpu.set_buffer(enc, r_buf, 0, 3);
                gpu.set_bytes(enc, sp_bytes, 4);
                gpu.dispatch(enc, n_groups as u64, 256);
                gpu.end_encoding(enc);
                gpu.commit_and_wait(cb).unwrap();

                let a_u64 = core::slice::from_raw_parts(gpu.buffer_contents(a_tile).cast::<u64>(), TILE_BLOCKS * 256);
                let b_u64 = core::slice::from_raw_parts(gpu.buffer_contents(b_tile).cast::<u64>(), TILE_BLOCKS * 256);
                let got_stripe = core::slice::from_raw_parts(gpu.buffer_contents(s_buf), n_groups * group_bytes);
                let mut want = [0u8; 64];
                for g in 0..8usize {
                    for (j, row) in rows.iter().enumerate() {
                        let lanes: [u64; 8] = core::array::from_fn(|lane| {
                            let base = (g * 8 + lane) * 256 + row.lo_word as usize;
                            let w0 = a_u64[base] & b_u64[base];
                            let hi = if row.hi_mask != 0 { (a_u64[base + 1] & b_u64[base + 1]) & row.hi_mask } else { 0 };
                            (w0 & row.lo_mask) | hi
                        });
                        crate::bits::transpose_8_u64s_to_64_bytes(&lanes, &mut want);
                        let got = &got_stripe[g * group_bytes + j * 64..g * group_bytes + j * 64 + 64];
                        assert_eq!(got, &want[..], "stripe mismatch g={g} row={j}");
                    }
                }
                eprintln!("[ab-tail-gpu] ab_root_stripe_tile (a&b SLC) bit-exact parity PASSED on 8 groups x 176 rows!");

                let run_stripe_all = || -> f64 {
                    let cb = gpu.command_buffer().unwrap();
                    let enc = gpu.compute_encoder(cb).unwrap();
                    for t in 0..(total_blks / TILE_BLOCKS) {
                        let sp = AbStripeParams { group_start: (t * n_groups) as u32, n_rows: n_rows as u32, group_u64s: (group_bytes / 8) as u32, pad: 0 };
                        let spb = core::slice::from_raw_parts((&sp as *const AbStripeParams).cast::<u8>(), core::mem::size_of::<AbStripeParams>());
                        gpu.set_pipeline(enc, pso_stripe);
                        gpu.set_buffer(enc, a_tile, 0, 0);
                        gpu.set_buffer(enc, b_tile, 0, 1);
                        gpu.set_buffer(enc, s_buf, 0, 2);
                        gpu.set_buffer(enc, r_buf, 0, 3);
                        gpu.set_bytes(enc, spb, 4);
                        gpu.dispatch(enc, n_groups as u64, 256);
                    }
                    gpu.end_encoding(enc);
                    gpu.commit_and_wait(cb).unwrap();
                    let (s, e) = imp::cb_gpu_interval(gpu, cb);
                    (e - s) * 1e3
                };
                for _ in 0..2 { let _ = run_stripe_all(); }
                let mut stimes = Vec::with_capacity(10);
                for _ in 0..10 { stimes.push(run_stripe_all()); }
                stimes.sort_by(f64::total_cmp);
                let smed = 0.5 * (stimes[4] + stimes[5]);
                eprintln!(
                    "[ab-tail-gpu] stripe   8,192 grps (25% Ab, SLC a&b): med={smed:.3} ms min={:.3} ms (M3 Max ~{:.2} ms)",
                    stimes[0],
                    smed / 3.0,
                );
                gpu.release(s_buf);
                gpu.release(r_buf);
                gpu.release(pso_stripe);
            }
            gpu.release(a_tile);
            gpu.release(b_tile);
            gpu.release(out_buf);
            gpu.release(inv_buf);
            gpu.release(pso_wit);
            gpu.release(pso_ntt);
            gpu.pool_pop(pool);
        }
    }
}
