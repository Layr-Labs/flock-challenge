//! Metal backend of the tri pass 0 GPU arm (see `ENV_NO_ZC_T0_GPU`).
//!
//! Tri pass 0 is the depth-three tri pass right after the composed 5+6
//! pass: 512 chunks, each folding 8192 plain inputs per array (eight per
//! output, challenges `rho_a`, `rho_b`, `rho_c`) into 1024 outputs and the
//! chunk's 26 message slots. Its leading inputs are the 5+6 arm's outputs,
//! which stay in that arm's buffers (`t56_metal`): pass-0 chunk `x` reads
//! exactly 5+6 chunk `x`'s 8192 outputs there, so every pass-0 chunk below
//! the 5+6 arm's kept share has its whole input on the GPU.
//!
//! The pass's challenges are Fiat-Shamir samples drawn after the 5+6
//! messages, so the GPU cannot start before the 5+6 pass has joined. The
//! command buffer is therefore encoded and committed early, on a queue of
//! its own (a buffer waiting on an event blocks every later buffer of its
//! queue), behind `encodeWaitForEvent`: when pass 0 begins, the CPU writes
//! the challenges' nibble tables, the group weights and the offer into
//! buffers the kernel reads, and sets the event; the GPU starts with no
//! encode or commit on the critical path.
//!
//! `zc_t0_fold`: one threadgroup per chunk, 256 threads, four iterations of
//! one output per thread; the fold is the three-level `x0 + rho (x0 + x1)`
//! cascade with nibble-table multiplies, then the eight lanes of a group
//! form the group's 26 slot products exactly as `zc_t56_fold` does. Each
//! group of [`ZC_T0_GROUP`] chunks is one encoder followed by a shared-event
//! signal; a chunk's outputs and banks are read only after its encoder's
//! signal. A threadgroup whose chunk is at or above `min(offer, cut)` returns
//! at once (`cut` = the lowest chunk the CPU has taken, read once per
//! threadgroup into threadgroup memory, so the whole group decides alike).
//! Every step is an exact GF(2^128) product, XOR or table expansion.

use super::*;
use crate::gpu_commit::zc_t56::finish_bank_groups;

/// Outputs per pass-0 chunk and array.
pub(crate) const T0_OUT: usize = 1024;
/// Inputs per pass-0 chunk and array (eight per output).
pub(crate) const T0_IN: usize = 8 * T0_OUT;
/// Chunks of the pass.
pub(crate) const T0_HI: usize = 512;
/// Groups of eight outputs per chunk (weights `eq_lo[4 y + 3]`).
pub(crate) const T0_GROUPS: usize = T0_OUT / 8;
/// Apple9-native per-launch constants (6.5 KiB, `device const` only):
/// `rho0/1/2` 2-byte nibs (3*64=192), `j_f[1..3]` 2-byte nibs (3*64=192),
/// and `sg_tab[32]` tensor weights (32).
pub(crate) const T0_CONSTS: usize = 64 + 64 + 64 + 3 * 64 + 32;
/// Raw bank entries per chunk (one threadgroup of eight simdgroups).
pub(crate) const T0_BANKS: usize = 32;
/// Chunks per encoder (one completion signal each).
pub(crate) const ZC_T0_GROUP: usize = 32;

const ZC_T0_MSL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
static inline uint c16(ushort a0,ushort a1,ushort a2,ushort b0,ushort b1,ushort b2){
uint r0=(uint(a0)*uint(b0)^uint(a1)*uint(b2)^uint(a2)*uint(b1))&0x49249249u;
uint r1=(uint(a0)*uint(b1)^uint(a1)*uint(b0)^uint(a2)*uint(b2))&0x92492492u;
uint r2=(uint(a0)*uint(b2)^uint(a1)*uint(b1)^uint(a2)*uint(b0))&0x24924924u;
return r0|r1|r2;}
struct M32{ushort l0,l1,l2,h0,h1,h2;};
static inline M32 m32(uint a){const ushort m0=0x9249u,m1=0x2492u,m2=0x4924u;
ushort al=ushort(a),ah=ushort(a>>16);
return{ushort(al&m0),ushort(al&m1),ushort(al&m2),ushort(ah&m0),ushort(ah&m1),ushort(ah&m2)};}
static inline M32 x32(M32 x,M32 y){
return{ushort(x.l0^y.l0),ushort(x.l1^y.l1),ushort(x.l2^y.l2),ushort(x.h0^y.h0),ushort(x.h1^y.h1),ushort(x.h2^y.h2)};}
static inline uint2 c32(M32 a,M32 b){
uint lo=c16(a.l0,a.l1,a.l2,b.l0,b.l1,b.l2),hi=c16(a.h0,a.h1,a.h2,b.h0,b.h1,b.h2);
uint mid=c16(a.l0^a.h0,a.l1^a.h1,a.l2^a.h2,b.l0^b.h0,b.l1^b.h1,b.l2^b.h2)^lo^hi;
return uint2(lo^(mid<<16),hi^(mid>>16));}
static inline uint4 c64(M32 a0,M32 a1,M32 b0,M32 b1){
uint2 p0=c32(a0,b0),p2=c32(a1,b1),pm=c32(x32(a0,a1),x32(b0,b1))^p0^p2;
return uint4(p0.x,p0.y^pm.x,p2.x^pm.y,p2.y);}
struct U256u{uint4 lo;uint4 hi;};
static inline U256u clmul128_u(uint4 a,uint4 b){
M32 a0=m32(a.x),a1=m32(a.y),a2=m32(a.z),a3=m32(a.w);
M32 b0=m32(b.x),b1=m32(b.y),b2=m32(b.z),b3=m32(b.w);
uint4 p0=c64(a0,a1,b0,b1),p2=c64(a2,a3,b2,b3);
uint4 pm=c64(x32(a0,a2),x32(a1,a3),x32(b0,b2),x32(b1,b3))^p0^p2;
return{uint4(p0.x,p0.y,p0.z^pm.x,p0.w^pm.y),uint4(p2.x^pm.z,p2.y^pm.w,p2.z,p2.w)};}
static inline U256u clmul128_pm(M32 w0,M32 w1,M32 w2,M32 w3,M32 w02,M32 w13,uint4 b){
M32 b0=m32(b.x),b1=m32(b.y),b2=m32(b.z),b3=m32(b.w);
uint4 p0=c64(w0,w1,b0,b1),p2=c64(w2,w3,b2,b3);
uint4 pm=c64(w02,w13,x32(b0,b2),x32(b1,b3))^p0^p2;
return{uint4(p0.x,p0.y,p0.z^pm.x,p0.w^pm.y),uint4(p2.x^pm.z,p2.y^pm.w,p2.z,p2.w)};}
static inline uint4 gf_reduce_u(U256u p){
uint h0=p.hi.x,h1=p.hi.y,h2=p.hi.z,h3=p.hi.w,ov=(h3>>31)^(h3>>30)^(h3>>25);
uint t0=h0^(h0<<1)^(h0<<2)^(h0<<7)^ov^(ov<<1)^(ov<<2)^(ov<<7);
uint t1=h1^(h1<<1)^(h1<<2)^(h1<<7)^(h0>>31)^(h0>>30)^(h0>>25);
uint t2=h2^(h2<<1)^(h2<<2)^(h2<<7)^(h1>>31)^(h1>>30)^(h1>>25);
uint t3=h3^(h3<<1)^(h3<<2)^(h3<<7)^(h2>>31)^(h2>>30)^(h2>>25);
return p.lo^uint4(t0,t1,t2,t3);}
static inline U256u acc_mul_u(U256u acc,uint4 x,uint4 y){U256u p=clmul128_u(x,y);return{acc.lo^p.lo,acc.hi^p.hi};}
static inline uint4 gf_shl16(uint4 a){uint h=a.w>>16;
return uint4((a.x<<16)^((h<<7)^(h<<2)^(h<<1)^h),(a.y<<16)|(a.x>>16),(a.z<<16)|(a.y>>16),(a.w<<16)|(a.z>>16));}
static inline uint4 mul_b16_tg(uint4 x,threadgroup const uint4* t){
uchar4 b3=as_type<uchar4>(x.w);uint4 a=t[b3.z]^t[256u+b3.w];a=gf_shl16(a)^t[b3.x]^t[256u+b3.y];
uchar4 b2=as_type<uchar4>(x.z);a=gf_shl16(a)^t[b2.z]^t[256u+b2.w];a=gf_shl16(a)^t[b2.x]^t[256u+b2.y];
uchar4 b1=as_type<uchar4>(x.y);a=gf_shl16(a)^t[b1.z]^t[256u+b1.w];a=gf_shl16(a)^t[b1.x]^t[256u+b1.y];
uchar4 b0=as_type<uchar4>(x.x);a=gf_shl16(a)^t[b0.z]^t[256u+b0.w];return gf_shl16(a)^t[b0.x]^t[256u+b0.y];}
static inline uint4 mul_nib16_step(uint h,threadgroup const uint4* t){
return t[h&15u]^t[16u+((h>>4u)&15u)]^t[32u+((h>>8u)&15u)]^t[48u+(h>>12u)];}
static inline uint4 mul_nib16_tg(uint4 x,threadgroup const uint4* t){
uint4 a=mul_nib16_step(x.w>>16u,t);
a=gf_shl16(a)^mul_nib16_step(x.w&0xffffu,t);
a=gf_shl16(a)^mul_nib16_step(x.z>>16u,t);
a=gf_shl16(a)^mul_nib16_step(x.z&0xffffu,t);
a=gf_shl16(a)^mul_nib16_step(x.y>>16u,t);
a=gf_shl16(a)^mul_nib16_step(x.y&0xffffu,t);
a=gf_shl16(a)^mul_nib16_step(x.x>>16u,t);
return gf_shl16(a)^mul_nib16_step(x.x&0xffffu,t);}
static inline uint4 xor_lanes(uint4 v,ushort m){return v^simd_shuffle_xor(v,m);}
static inline uint4 fold8_tg(device const uint4* v,threadgroup const uint4* tab){
const uint4 c0=v[0]^mul_b16_tg(v[0]^v[1],tab),c1=v[2]^mul_b16_tg(v[2]^v[3],tab);
const uint4 c2=v[4]^mul_b16_tg(v[4]^v[5],tab),c3=v[6]^mul_b16_tg(v[6]^v[7],tab);
const uint4 d0=c0^mul_b16_tg(c0^c1,tab+512u),d1=c2^mul_b16_tg(c2^c3,tab+512u);
return d0^mul_nib16_tg(d0^d1,tab+1024u);}
constant uint T0_IN=8192u,T0_OUT=1024u;
kernel void zc_t0_fold(
device const uint4* a_in[[buffer(0)]],device const uint4* b_in[[buffer(1)]],
device uint4* a_out[[buffer(2)]],device uint4* b_out[[buffer(3)]],
device const uint4* consts[[buffer(4)]],device ulong4* banks[[buffer(5)]],
device const uint* ctl[[buffer(6)]],constant uint& tg_base[[buffer(7)]],
uint tg_rel[[threadgroup_position_in_grid]],uint lid[[thread_index_in_threadgroup]]){
// 20.0 KiB TG SRAM (12 KiB < 32 KiB incumbent):
// [0..512) rho0 2x256, [512..1024) rho1 2x256, [1024..1088) rho2 nib, [1088..1280) j_f[1..3] nibs.
// Aliased with red[512] (8 KiB) at reduction; zero inner-loop barriers, zero constant LUTs.
threadgroup uint4 tab[1280];
threadgroup uint skip_tg;
const uint chunk=tg_base+tg_rel;
if(lid==0u){skip_tg=(chunk>=min(ctl[0],ctl[1]))?1u:0u;}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(skip_tg!=0u){return;}
{
const uint lo=lid&15u,hi=lid>>4u;
tab[lid]=consts[lo]^consts[16u+hi];
tab[256u+lid]=consts[32u+lo]^consts[48u+hi];
tab[512u+lid]=consts[64u+lo]^consts[80u+hi];
tab[768u+lid]=consts[96u+lo]^consts[112u+hi];
tab[1024u+lid]=consts[128u+lid];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint l=lid&7u,g=(lid>>3)&3u,sg=lid>>5;
const bool sel_b=((l^(l>>1u))&1u)!=0u;
device const uint4* ai=a_in+ulong(chunk)*T0_IN,*bi=b_in+ulong(chunk)*T0_IN;
device uint4* ao=a_out+ulong(chunk)*T0_OUT,*bo=b_out+ulong(chunk)*T0_OUT;
U256u acc_a={uint4(0u),uint4(0u)},acc_b={uint4(0u),uint4(0u)},acc_c={uint4(0u),uint4(0u)},acc_d={uint4(0u),uint4(0u)};
uint4 qa=uint4(0u),qb=uint4(0u);
for(uint j=0u;j<4u;j++){
const uint o=(j<<8)+lid;
const uint4 fa=fold8_tg(ai+8u*o,tab),fb=fold8_tg(bi+8u*o,tab);
ao[o]=fa;bo[o]=fb;
const uint4 wa=(j==0u)?fa:mul_nib16_tg(fa,tab+1088u+(j-1u)*64u);
const uint4 pa=xor_lanes(wa,ushort(1)),pb=xor_lanes(fb,ushort(1));
const uint4 ea=xor_lanes(wa,ushort(2)),eb=xor_lanes(fb,ushort(2));
const uint4 qsa=xor_lanes(ea,ushort(1)),qsb=xor_lanes(eb,ushort(1));
const uint4 ha=xor_lanes(wa,ushort(4)),hb=xor_lanes(fb,ushort(4));
const uint4 h1a=xor_lanes(ha,ushort(1)),h1b=xor_lanes(hb,ushort(1));
const uint4 h2a=xor_lanes(ha,ushort(2)),h2b=xor_lanes(hb,ushort(2));
const uint4 hha=xor_lanes(h1a,ushort(2)),hhb=xor_lanes(h1b,ushort(2));
acc_b=acc_mul_u(acc_b,sel_b?pa:ea,sel_b?pb:eb);
if((l&3u)==j){qa=qsa;qb=qsb;}
const uint4 ca=l<4u?ha:(sel_b?h1a:h2a),cb=l<4u?hb:(sel_b?h1b:h2b);
acc_c=acc_mul_u(acc_c,ca,cb);
acc_a=acc_mul_u(acc_a,l==0u?hha:wa,l==0u?hhb:fb);
if(j==3u){acc_d=acc_mul_u(acc_d,qa,qb);}}
const uint4 w=consts[384u+((sg<<2)|g)];
const M32 w0=m32(w.x),w1=m32(w.y),w2=m32(w.z),w3=m32(w.w),w02=x32(w0,w2),w13=x32(w1,w3);
U256u wa=clmul128_pm(w0,w1,w2,w3,w02,w13,gf_reduce_u(acc_a));
U256u wb=clmul128_pm(w0,w1,w2,w3,w02,w13,gf_reduce_u(acc_b));
U256u wc=clmul128_pm(w0,w1,w2,w3,w02,w13,gf_reduce_u(acc_c));
U256u wd=clmul128_pm(w0,w1,w2,w3,w02,w13,gf_reduce_u(acc_d));
wa.lo=xor_lanes(xor_lanes(wa.lo,ushort(8)),ushort(16));wa.hi=xor_lanes(xor_lanes(wa.hi,ushort(8)),ushort(16));
wb.lo=xor_lanes(xor_lanes(wb.lo,ushort(8)),ushort(16));wb.hi=xor_lanes(xor_lanes(wb.hi,ushort(8)),ushort(16));
wc.lo=xor_lanes(xor_lanes(wc.lo,ushort(8)),ushort(16));wc.hi=xor_lanes(xor_lanes(wc.hi,ushort(8)),ushort(16));
wd.lo=xor_lanes(xor_lanes(wd.lo,ushort(8)),ushort(16));wd.hi=xor_lanes(xor_lanes(wd.hi,ushort(8)),ushort(16));
threadgroup_barrier(mem_flags::mem_threadgroup);
if((lid&31u)<8u){const uint base=sg*32u+l;
tab[base]=wa.lo;tab[base+8u]=wb.lo;tab[base+16u]=wc.lo;tab[base+24u]=wd.lo;
tab[256u+base]=wa.hi;tab[256u+base+8u]=wb.hi;tab[256u+base+16u]=wc.hi;tab[256u+base+24u]=wd.hi;}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(lid<32u){uint4 slo=tab[lid],shi=tab[256u+lid];
for(uint k=1u;k<8u;k++){slo^=tab[(k<<5)+lid];shi^=tab[256u+(k<<5)+lid];}
banks[(ulong(chunk)<<5)+lid]=ulong4(
ulong(slo.x)|(ulong(slo.y)<<32),ulong(slo.z)|(ulong(slo.w)<<32),
ulong(shi.x)|(ulong(shi.y)<<32),ulong(shi.z)|(ulong(shi.w)<<32));}}
"#;

static ZC_T0_PSO: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();

unsafe fn zc_t0_build_pso(gpu: &Gpu) -> Result<Id, String> {
    unsafe {
        let pool = gpu.pool_push();
        let built = (|| -> Result<Id, String> {
            let src = gpu.api.nsstring(ZC_T0_MSL_SOURCE)?;
            let mut err: Id = NIL;
            let library: Id = send!(
                gpu.api,
                unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id,
                gpu.device,
                c"newLibraryWithSource:options:error:",
                src,
                NIL,
                &mut err
            );
            if library.is_null() {
                return Err(format!("zc_t0 shader compile failed: {}", gpu.api.error_string(err)));
            }
            let ns = gpu.api.nsstring("zc_t0_fold")?;
            let f: Id = send!(gpu.api, unsafe extern "C" fn(Id, Sel, Id) -> Id, library, c"newFunctionWithName:", ns);
            gpu.release(library);
            if f.is_null() {
                return Err("zc_t0_fold not found".into());
            }
            let mut perr: Id = NIL;
            let pso: Id = send!(
                gpu.api,
                unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id,
                gpu.device,
                c"newComputePipelineStateWithFunction:error:",
                f,
                &mut perr
            );
            gpu.release(f);
            if pso.is_null() {
                return Err(format!("zc_t0_fold pipeline: {}", gpu.api.error_string(perr)));
            }
            Ok(pso)
        })();
        gpu.pool_pop(pool);
        let pso = built?;
        let property = |sel: &std::ffi::CStr| -> u64 { send!(gpu.api, unsafe extern "C" fn(Id, Sel) -> u64, pso, sel) };
        if property(c"threadExecutionWidth") != 32 || property(c"maxTotalThreadsPerThreadgroup") < 256 {
            gpu.release(pso);
            return Err("zc_t0_fold cannot run 32-wide simdgroups of 256-thread groups".into());
        }
        Ok(pso)
    }
}

/// The pipeline if it is built (never builds: a timed prove must not wait
/// for a compile); `zc_t0_prewarm` builds it.
fn zc_t0_pso_ready(gpu: &'static Gpu) -> Option<Id> {
    ZC_T0_PSO
        .get()
        .copied()
        .flatten()
        .and_then(|(pso, dev)| (dev == gpu.device as usize).then_some(pso as Id))
}

/// Compile the arm's kernel (the 5+6 arm's warm-up helper thread, after
/// that arm's own kernel).
pub(crate) fn zc_t0_prewarm() {
    if !super::gpu_zc_t0_enabled() {
        return;
    }
    if let Ok(gpu) = gpu() {
        let _ = ZC_T0_PSO.get_or_init(|| match unsafe { zc_t0_build_pso(gpu) } {
            Ok(pso) => Some((pso as usize, gpu.device as usize)),
            Err(e) => {
                if super::gpu_zc_t0_debug() {
                    eprintln!("[zc-t0-gpu] pipeline build failed (arm off): {e}");
                }
                None
            }
        });
    }
}

/// Process-lifetime resources, made by the first launch.
struct ZcT0 {
    queue: Id,
    ev: Id,
    next_value: u64,
    consts_buf: Id,
    banks_buf: Id,
    out_a: Id,
    out_b: Id,
    ctl_buf: Id,
    cap: usize,
    /// A committed buffer not yet fired (waits for `parked_v`).
    parked: Option<(Id, u64)>,
    /// A fired or released buffer that may still run.
    inflight: Id,
}

// SAFETY: the handles are only touched under the state mutex; Metal objects
// themselves are thread-safe.
unsafe impl Send for ZcT0 {}

static ZC_T0_STATE: std::sync::Mutex<Option<ZcT0>> = std::sync::Mutex::new(None);
/// 0 = uncalibrated (the next launch is the oracle), 1 = admitted, 2 =
/// disabled for the rest of the process.
static ZC_T0_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
const ZC_T0_UNCALIBRATED: u8 = 0;
const ZC_T0_ADMITTED: u8 = 1;
const ZC_T0_DISABLED: u8 = 2;
static ZC_T0_TRIED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn t0_lock() -> Option<std::sync::MutexGuard<'static, Option<ZcT0>>> {
    match ZC_T0_STATE.lock() {
        Ok(s) => Some(s),
        Err(_) => {
            note_poisoned_lock("zc-t0", false);
            None
        }
    }
}

unsafe fn zc_t0_alloc(gpu: &Gpu, cap: usize) -> Option<ZcT0> {
    unsafe {
        let queue: Id = send!(gpu.api, unsafe extern "C" fn(Id, Sel) -> Id, gpu.device, c"newCommandQueue");
        if queue.is_null() {
            return None;
        }
        let ev: Id = send!(gpu.api, unsafe extern "C" fn(Id, Sel) -> Id, gpu.device, c"newSharedEvent");
        if ev.is_null() {
            return None;
        }
        let mut made: Vec<Id> = Vec::with_capacity(5);
        for len in [T0_CONSTS * 16, cap * T0_BANKS * 32, cap * T0_OUT * 16, cap * T0_OUT * 16, 16] {
            match gpu.new_buffer(len) {
                Ok(b) => made.push(b),
                Err(_) => {
                    for b in made {
                        gpu.release(b);
                    }
                    return None;
                }
            }
        }
        Some(ZcT0 {
            queue,
            ev,
            next_value: 0,
            consts_buf: made[0],
            banks_buf: made[1],
            out_a: made[2],
            out_b: made[3],
            ctl_buf: made[4],
            cap,
            parked: None,
            inflight: NIL,
        })
    }
}

/// Wait out and release a buffer left in flight (called before anything
/// rewrites what it reads or writes).
unsafe fn retire_locked(gpu: &Gpu, st: &mut ZcT0) {
    if !st.inflight.is_null() {
        unsafe {
            let _ = gpu.wait_cb(st.inflight);
            gpu.release(st.inflight);
        }
        st.inflight = NIL;
    }
}

/// Release a parked buffer nobody fired: offer 0 (every threadgroup returns
/// at once), set its event value; it then drains as an in-flight buffer.
unsafe fn release_parked_locked(gpu: &Gpu, st: &mut ZcT0) {
    if let Some((cb, v)) = st.parked.take() {
        unsafe {
            retire_locked(gpu, st);
            let ctl = gpu.buffer_contents(st.ctl_buf).cast::<u32>();
            ctl.write_volatile(0);
            ctl.add(1).write_volatile(0);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            send!(gpu.api, unsafe extern "C" fn(Id, Sel, u64), st.ev, c"setSignaledValue:", v);
        }
        st.inflight = cb;
    }
}

/// Encode and commit the arm's buffer over chunks `0..cap` behind a wait
/// for a fresh event value; the inputs are the 5+6 arm's output buffers.
unsafe fn park_locked(gpu: &Gpu, st: &mut ZcT0, pso: Id, in_a: Id, in_b: Id) -> bool {
    unsafe {
        release_parked_locked(gpu, st);
        retire_locked(gpu, st);
        let group = ZC_T0_GROUP;
        let n_enc = st.cap.div_ceil(group);
        let v = st.next_value + 1;
        st.next_value = v + n_enc as u64;
        let pool = gpu.pool_push();
        let cb = (|| -> Option<Id> {
            let cb: Id = send!(gpu.api, unsafe extern "C" fn(Id, Sel) -> Id, st.queue, c"commandBuffer");
            if cb.is_null() {
                return None;
            }
            send!(gpu.api, unsafe extern "C" fn(Id, Sel, Id, u64), cb, c"encodeWaitForEvent:value:", st.ev, v);
            for e in 0..n_enc {
                let lo = e * group;
                let n = group.min(st.cap - lo);
                let enc = gpu.compute_encoder(cb).ok()?;
                gpu.set_pipeline(enc, pso);
                gpu.set_buffer(enc, in_a, 0, 0);
                gpu.set_buffer(enc, in_b, 0, 1);
                gpu.set_buffer(enc, st.out_a, 0, 2);
                gpu.set_buffer(enc, st.out_b, 0, 3);
                gpu.set_buffer(enc, st.consts_buf, 0, 4);
                gpu.set_buffer(enc, st.banks_buf, 0, 5);
                gpu.set_buffer(enc, st.ctl_buf, 0, 6);
                let base = lo as u32;
                gpu.set_bytes(enc, std::slice::from_raw_parts((&raw const base).cast::<u8>(), 4), 7);
                gpu.dispatch(enc, n as u64, 256);
                gpu.end_encoding(enc);
                gpu.encode_signal_event(cb, st.ev, v + 1 + e as u64);
            }
            let cb = gpu.retain(cb);
            gpu.commit_async(cb);
            Some(cb)
        })();
        gpu.pool_pop(pool);
        match cb {
            Some(cb) => {
                st.parked = Some((cb, v));
                true
            }
            None => false,
        }
    }
}

/// Pre-commit (see `ENV_NO_ZC_T0_GPU`): park the next pass 0's buffer now,
/// before the 5+6 pass, so pass 0 only sets an event. Admitted arm and an
/// existing 5+6 buffer set only; a no-op otherwise. Also retires a buffer of
/// the previous prove left in flight, before the 5+6 launch rewrites its
/// inputs.
pub(crate) fn zc_t0_park() {
    use std::sync::atomic::Ordering;
    let Ok(gpu) = gpu() else { return };
    let Some(mut slot) = t0_lock() else { return };
    if let Some(st) = slot.as_mut() {
        unsafe {
            release_parked_locked(gpu, st);
            retire_locked(gpu, st);
        }
    }
    if ZC_T0_MODE.load(Ordering::Relaxed) != ZC_T0_ADMITTED {
        return;
    }
    let (Some(pso), Some((in_a, in_b, _, _, _))) = (zc_t0_pso_ready(gpu), super::t56_metal::zc_t56_out_bufs()) else {
        return;
    };
    if let Some(st) = slot.as_mut() {
        unsafe {
            let _ = park_locked(gpu, st, pso, in_a, in_b);
        }
    }
}

/// A fired pass-0 buffer: chunks `0..offer` in ascending encoder groups.
pub(crate) struct ZcT0Job {
    gpu: &'static Gpu,
    cb: Id,
    ev: Id,
    v: u64,
    offer: usize,
    calibration: bool,
    out_a: *const F128,
    out_b: *const F128,
    banks: *const [u64; 4],
    ctl: *mut u32,
    fired: std::time::Instant,
}

// SAFETY: the pointers name the arm's process-lifetime shared buffers, which
// nothing rewrites before the job is retired; event reads are thread-safe.
unsafe impl Send for ZcT0Job {}
unsafe impl Sync for ZcT0Job {}

impl ZcT0Job {
    pub(crate) fn calibration(&self) -> bool {
        self.calibration
    }

    pub(crate) fn offer(&self) -> usize {
        self.offer
    }

    /// Whether chunk `c`'s GPU outputs and banks are complete: its encoder's
    /// signal (encoded behind that encoder) has been observed.
    pub(crate) fn chunk_ready(&self, c: usize) -> bool {
        if c >= self.offer {
            return false;
        }
        let need = self.v + 1 + (c / ZC_T0_GROUP) as u64;
        let ok = unsafe { self.gpu.event_signaled_value(self.ev) >= need };
        if ok {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        }
        ok
    }

    /// Block until chunk `c` is complete (forced-share test hook only).
    pub(crate) fn wait_chunk(&self, c: usize) -> bool {
        let t = std::time::Instant::now();
        while !self.chunk_ready(c) {
            if unsafe { self.gpu.cb_status(self.cb) } >= 4 && !self.chunk_ready(c) {
                return false;
            }
            if t.elapsed().as_secs() > 5 {
                return false;
            }
            std::hint::spin_loop();
        }
        true
    }

    /// The CPU's steal boundary: the GPU skips chunks `>= hi`.
    pub(crate) fn set_cut(&self, hi: usize) {
        unsafe { self.ctl.add(1).write_volatile(hi as u32) };
    }

    /// Chunk `c`'s GPU outputs and its 26 slots. Caller checked
    /// [`Self::chunk_ready`].
    pub(crate) fn chunk_out(&self, c: usize) -> (&[F128], &[F128], [F128; 26]) {
        debug_assert!(c < self.offer);
        unsafe {
            let banks = std::slice::from_raw_parts(self.banks.add(c * T0_BANKS), T0_BANKS);
            (
                std::slice::from_raw_parts(self.out_a.add(c * T0_OUT), T0_OUT),
                std::slice::from_raw_parts(self.out_b.add(c * T0_OUT), T0_OUT),
                finish_bank_groups::<1>(banks),
            )
        }
    }

    /// The arm's output buffers (`T0_OUT` entries per chunk, chunk `c` at
    /// `c * T0_OUT`). Process-lifetime; the next fired buffer (the next
    /// prove's pass 0) rewrites them. Only chunks whose
    /// [`Self::chunk_ready`] was observed are complete.
    pub(crate) fn outputs(&self) -> (*const F128, *const F128) {
        (self.out_a, self.out_b)
    }

    /// Block until the whole buffer has run (oracle). `false` = it failed;
    /// the arm is then off for the process.
    pub(crate) fn wait_all(&self) -> bool {
        let ok = unsafe { self.gpu.spin_wait_cb(self.cb, 2.0).is_ok() };
        if !ok {
            ZC_T0_MODE.store(ZC_T0_DISABLED, std::sync::atomic::Ordering::Relaxed);
        }
        ok
    }

    /// End of the pass: the remaining threadgroups return at once; the
    /// buffer is retired (waited out) by the next park or launch.
    pub(crate) fn finish(self, taken: usize, hi_size: usize) {
        self.set_cut(0);
        if super::gpu_zc_t0_debug() {
            let complete = (0..self.offer).filter(|&c| self.chunk_ready(c)).count();
            eprintln!(
                "[zc-t0-gpu] {}: {taken} of {hi_size} pass-0 chunks taken from the GPU (offered {}, {complete} complete), {:.3} ms after the signal",
                if self.calibration { "oracle" } else { "fired" },
                self.offer,
                self.fired.elapsed().as_secs_f64() * 1e3,
            );
        }
        if let Some(mut slot) = t0_lock() {
            match slot.as_mut() {
                Some(st) if st.inflight.is_null() => st.inflight = self.cb,
                _ => unsafe {
                    let _ = self.gpu.wait_cb(self.cb);
                    self.gpu.release(self.cb);
                },
            }
        }
    }
}

/// Record the oracle verdict of the first launch.
pub(crate) fn zc_t0_verdict(equal: bool, offer: usize) {
    use std::sync::atomic::Ordering;
    ZC_T0_MODE.store(if equal { ZC_T0_ADMITTED } else { ZC_T0_DISABLED }, Ordering::Relaxed);
    if super::gpu_zc_t0_debug() {
        if equal {
            eprintln!("[zc-t0-gpu] oracle: GPU outputs and slots of pass-0 chunks 0..{offer} EQUAL the CPU's -> admitted");
        } else {
            eprintln!("[zc-t0-gpu] oracle MISMATCH -> arm disabled for the process");
        }
    }
}

/// Start pass 0's GPU part: `pre_a` / `pre_b` are the pass's prefix slices,
/// which must be the 5+6 arm's output buffers' contents (the 5+6 pass of
/// this prove handed them over); the GPU folds the pass-0 chunks wholly
/// inside them. Fires the parked buffer (writing the challenges' tables,
/// the weights and the offer, then setting the event), or, at the arm's
/// first launch, parks and fires at once (the oracle). `None` = the CPU
/// folds every chunk.
pub(crate) fn zc_t0_fire(pre_a: &[F128], pre_b: &[F128], rhos: [F128; 3], eq_lo: &[F128]) -> Option<ZcT0Job> {
    use std::sync::atomic::Ordering;
    let mode = ZC_T0_MODE.load(Ordering::Relaxed);
    if mode == ZC_T0_DISABLED || eq_lo.len() < 4 * T0_GROUPS {
        return None;
    }
    // The oracle may run only at the arm's first launch (the warm-up prove).
    let first = !ZC_T0_TRIED.swap(true, Ordering::AcqRel);
    if mode == ZC_T0_UNCALIBRATED && !first {
        ZC_T0_MODE.store(ZC_T0_DISABLED, Ordering::Relaxed);
        return None;
    }
    let gpu = gpu().ok()?;
    let (in_a, in_b, a_ptr, b_ptr, t56_cap) = super::t56_metal::zc_t56_out_bufs()?;
    if pre_a.as_ptr() != a_ptr || pre_b.as_ptr() != b_ptr || pre_a.len() != pre_b.len() {
        if super::gpu_zc_t0_debug() {
            eprintln!("[zc-t0-gpu] prefix is not the 5+6 arm's buffers; arm skipped");
        }
        return None;
    }
    let mut offer = (pre_a.len() / T0_IN).min(t56_cap).min(T0_HI);
    if let Some(cap) = super::gpu_zc_t0_cap() {
        offer = offer.min(cap);
    }
    if offer == 0 {
        return None;
    }
    let mut slot = t0_lock()?;
    if slot.is_none() {
        // Sized for every chunk the 5+6 buffers can hold.
        match unsafe { zc_t0_alloc(gpu, t56_cap) } {
            Some(s) => *slot = Some(s),
            None => {
                ZC_T0_MODE.store(ZC_T0_DISABLED, Ordering::Relaxed);
                return None;
            }
        }
    }
    let st = slot.as_mut()?;
    if st.cap < offer {
        return None;
    }
    unsafe {
        if st.parked.is_none() {
            // Oracle (first launch), or no parked buffer this prove: encode
            // now. A timed prove without a pipeline never waits for one.
            let pso = match zc_t0_pso_ready(gpu) {
                Some(p) => p,
                None if first => {
                    zc_t0_prewarm();
                    zc_t0_pso_ready(gpu)?
                }
                None => return None,
            };
            if !park_locked(gpu, st, pso, in_a, in_b) {
                return None;
            }
        }
        let consts = std::slice::from_raw_parts_mut(gpu.buffer_contents(st.consts_buf).cast::<F128>(), T0_CONSTS);
        if !t0_tensor_consts_into(consts, rhos, eq_lo) {
            return None;
        }
        let (cb, v) = st.parked.take()?;
        let ctl = gpu.buffer_contents(st.ctl_buf).cast::<u32>();
        ctl.write_volatile(offer as u32);
        ctl.add(1).write_volatile(offer as u32);
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        send!(gpu.api, unsafe extern "C" fn(Id, Sel, u64), st.ev, c"setSignaledValue:", v);
        Some(ZcT0Job {
            gpu,
            cb,
            ev: st.ev,
            v,
            offer,
            calibration: mode == ZC_T0_UNCALIBRATED,
            out_a: gpu.buffer_contents(st.out_a).cast::<F128>().cast_const(),
            out_b: gpu.buffer_contents(st.out_b).cast::<F128>().cast_const(),
            banks: gpu.buffer_contents(st.banks_buf).cast::<[u64; 4]>().cast_const(),
            ctl,
            fired: std::time::Instant::now(),
        })
    }
}

fn fill_nib2(dst: &mut [F128], rho: F128) {
    let mut pw = [F128::ZERO; 16];
    pw[0] = rho;
    for p in 1..16 {
        pw[p] = crate::field::mul_by_x(pw[p - 1]);
    }
    for k in 0..2 {
        for h in 0..2 {
            let bank = &mut dst[k * 32 + h * 16..k * 32 + (h + 1) * 16];
            bank[0] = F128::ZERO;
            let base = 8 * k + 4 * h;
            for v in 1..16usize {
                bank[v] = bank[v & (v - 1)] + pw[base + v.trailing_zeros() as usize];
            }
        }
    }
}

fn t0_tensor_consts_into(out: &mut [F128], rhos: [F128; 3], eq_lo: &[F128]) -> bool {
    if super::env_is_one("FLOCK_NO_ZC_T0_TENSOR") {
        return false;
    }
    let e0 = eq_lo[3];
    if e0 == F128::ZERO {
        return false;
    }
    let inv0 = e0.inv();
    let s_f: [F128; 8] = core::array::from_fn(|sg| eq_lo[4 * (sg << 2) + 3]);
    let j_f: [F128; 4] = core::array::from_fn(|j| if j == 0 { F128::ONE } else { eq_lo[4 * (j << 5) + 3] * inv0 });
    let g_f: [F128; 4] = core::array::from_fn(|g| if g == 0 { F128::ONE } else { eq_lo[4 * g + 3] * inv0 });
    let mut sg_tab = [F128::ZERO; 32];
    for sg in 0..8 {
        for g in 0..4 {
            sg_tab[(sg << 2) | g] = s_f[sg] * g_f[g];
        }
    }
    for y in 0..T0_GROUPS {
        let j = (y >> 5) & 3;
        let sg = (y >> 2) & 7;
        let g = y & 3;
        if sg_tab[(sg << 2) | g] * j_f[j] != eq_lo[4 * y + 3] {
            return false;
        }
    }
    for (k, rho) in rhos.into_iter().enumerate() {
        fill_nib2(&mut out[k * 64..(k + 1) * 64], rho);
    }
    for ji in 1..4 {
        fill_nib2(&mut out[192 + (ji - 1) * 64..192 + ji * 64], j_f[ji]);
    }
    out[384..416].copy_from_slice(&sg_tab);
    true
}
