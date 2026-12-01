//! Metal backend of the zerocheck 5+6 GPU prefix arm (see
//! `ENV_NO_ZC_T56_GPU`; geometry, constants and bank finish in
//! `gpu_commit::zc_t56`).
//!
//! `zc_t56_fold`: one threadgroup per (chunk, quarter), 256 threads, each
//! thread one output pair (`a`, `b` at the same index) per iteration, 8
//! iterations at stride 256 (2048 outputs per threadgroup). Its inputs are
//! the K pass GPU prefix arm's output buffers, bound as they are: a thread
//! loads its output's four logical inputs of a from the packed layout
//! (output 7 of an odd group: the block's side entry and three zeros) and of
//! b from the b-one-packed layout (output 0 of an even group: four ones;
//! output 6 of an odd group: input 59 is one; output 7 of an odd group: the
//! block's input 60 and three zeros). It folds `x0 + rho_a (x0 + x1)` per
//! pair and then `u0 + rho_b (u0 + u1)` with nibble-table multiplies, stores
//! both outputs into this arm's own buffers, and weights `a` by
//! `eq_odd[y] = eq_lo[4 y + 3]`. The eight lanes of a group then form the
//! group's 26 slot products: each lane XOR-combines lane values with
//! `simd_shuffle_xor` (by 1, 2, 4) and multiplies one operand pair per round,
//! rounds a, b, c every iteration, round d (the two quad sums, staged in one
//! lane per iteration) every fourth. Products accumulate unreduced in 256
//! bits, are summed over the simdgroup's four groups and the threadgroup's
//! eight simdgroups, and land as 32 raw bank entries per threadgroup; the CPU
//! reduces them per slot (`zc_t56::finish_banks`). Every step is an exact
//! GF(2^128) product, XOR or table expansion.

use super::*;
use crate::gpu_commit::zc_t56::{self, BANKS, IN_A, IN_B, OUT, SLOTS};

/// Apple9-native per-launch constants (11.0 KiB, `device const` only):
/// `rho_a` 2-byte nibs (64), `rho_b` 2-byte nibs (64), `j_f[1..7]` 2-byte nibs (448),
/// and `qsg[4*8*4]` tensor weights (128).
const T56_CONSTS: usize = 64 + 64 + 7 * 64 + 128;

const ZC_T56_MSL_SOURCE: &str = r#"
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
constant uint T56_IN_A=31232u,T56_IN_B=28672u,T56_OUT=8192u;
struct T56Params{uint tg_base,pad0,pad1,pad2;};
kernel void zc_t56_fold(
device const uint4* a_in[[buffer(0)]],device const uint4* b_in[[buffer(1)]],
device uint4* a_out[[buffer(2)]],device uint4* b_out[[buffer(3)]],
device const uint4* consts[[buffer(4)]],device ulong4* banks[[buffer(5)]],
constant T56Params& p[[buffer(6)]],device const uint* cut[[buffer(7)]],
uint tg_rel[[threadgroup_position_in_grid]],uint lid[[thread_index_in_threadgroup]]){
// 23.0 KiB TG SRAM (strictly < 24 KiB incumbent):
// [0..512) rho_a 2x256, [512..1024) rho_b 2x256, [1024..1472) j_f[1..7] nibbles.
// Aliased with red[512] (8 KiB) at reduction; zero inner-loop barriers, zero constant LUTs.
threadgroup uint4 tab[1472];
threadgroup uint cut_tg;
const uint tg=p.tg_base+tg_rel;
if(lid==0u){cut_tg=cut[0];}
threadgroup_barrier(mem_flags::mem_threadgroup);
if((tg>>2)>=cut_tg){return;}
{
const uint lo=lid&15u,hi=lid>>4u;
tab[lid]=consts[lo]^consts[16u+hi];
tab[256u+lid]=consts[32u+lo]^consts[48u+hi];
tab[512u+lid]=consts[64u+lo]^consts[80u+hi];
tab[768u+lid]=consts[96u+lo]^consts[112u+hi];
tab[1024u+lid]=consts[128u+lid];
if(lid<192u){tab[1280u+lid]=consts[384u+lid];}
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint chunk=tg>>2,quarter=tg&3u,l=lid&7u,g=(lid>>3)&3u,sg=lid>>5;
const uint4 one=uint4(1u,0u,0u,0u);
const bool sel_b=((l^(l>>1u))&1u)!=0u;
device const uint4* ai=a_in+ulong(chunk)*T56_IN_A,*bi=b_in+ulong(chunk)*T56_IN_B;
device uint4* ao=a_out+ulong(chunk)*T56_OUT,*bo=b_out+ulong(chunk)*T56_OUT;
U256u acc_a={uint4(0u),uint4(0u)},acc_b={uint4(0u),uint4(0u)},acc_c={uint4(0u),uint4(0u)},acc_d={uint4(0u),uint4(0u)};
uint4 qa=uint4(0u),qb=uint4(0u);
for(uint j=0u;j<8u;j++){
const uint o=(quarter<<11)+(j<<8)+lid,y=o>>3,blk=y>>1,hsel=y&1u;
const bool tail=(hsel!=0u)&&(l==7u);
const uint sup=(blk>>2)*244u;
uint4 a0,a1,a2,a3;
if(tail){a0=ai[sup+240u+(blk&3u)];a1=uint4(0u);a2=uint4(0u);a3=uint4(0u);}
else{const uint pi=sup+60u*(blk&3u)+(hsel<<5)+(l<<2);a0=ai[pi];a1=ai[pi+1u];a2=ai[pi+2u];a3=ai[pi+3u];}
const uint bm=blk*56u;uint4 b0,b1,b2,b3;
if(hsel==0u&&l==0u){b0=one;b1=one;b2=one;b3=one;}
else if(tail){b0=bi[bm+55u];b1=uint4(0u);b2=uint4(0u);b3=uint4(0u);}
else{const uint q=bm+(hsel<<5)+(l<<2)-4u;b0=bi[q];b1=bi[q+1u];b2=bi[q+2u];b3=(hsel!=0u&&l==6u)?one:bi[q+3u];}
const uint4 fa0=a0^mul_b16_tg(a0^a1,tab),fa1=a2^mul_b16_tg(a2^a3,tab),fa=fa0^mul_b16_tg(fa0^fa1,tab+512u);
const uint4 fb0=b0^mul_b16_tg(b0^b1,tab),fb1=b2^mul_b16_tg(b2^b3,tab),fb=fb0^mul_b16_tg(fb0^fb1,tab+512u);
ao[o]=fa;bo[o]=fb;
const uint4 wa=(j==0u)?fa:mul_nib16_tg(fa,tab+1024u+(j-1u)*64u);
const uint4 pa=xor_lanes(wa,ushort(1)),pb=xor_lanes(fb,ushort(1));
const uint4 ea=xor_lanes(wa,ushort(2)),eb=xor_lanes(fb,ushort(2));
const uint4 qsa=xor_lanes(ea,ushort(1)),qsb=xor_lanes(eb,ushort(1));
const uint4 ha=xor_lanes(wa,ushort(4)),hb=xor_lanes(fb,ushort(4));
const uint4 h1a=xor_lanes(ha,ushort(1)),h1b=xor_lanes(hb,ushort(1));
const uint4 h2a=xor_lanes(ha,ushort(2)),h2b=xor_lanes(hb,ushort(2));
const uint4 hha=xor_lanes(h1a,ushort(2)),hhb=xor_lanes(h1b,ushort(2));
acc_b=acc_mul_u(acc_b,sel_b?pa:ea,sel_b?pb:eb);
if((l&3u)==(j&3u)){qa=qsa;qb=qsb;}
const uint4 ca=l<4u?ha:(sel_b?h1a:h2a),cb=l<4u?hb:(sel_b?h1b:h2b);
acc_c=acc_mul_u(acc_c,ca,cb);
acc_a=acc_mul_u(acc_a,l==0u?hha:wa,l==0u?hhb:fb);
if((j&3u)==3u){acc_d=acc_mul_u(acc_d,qa,qb);}}
const uint4 w=consts[576u+quarter*32u+sg*4u+g];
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
banks[(ulong(tg)<<5)+lid]=ulong4(
ulong(slo.x)|(ulong(slo.y)<<32),ulong(slo.z)|(ulong(slo.w)<<32),
ulong(shi.x)|(ulong(shi.y)<<32),ulong(shi.z)|(ulong(shi.w)<<32));}}
"#;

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

fn t56_tensor_consts_into(out: &mut [F128], rho_a: F128, rho_b: F128, eq_lo: &[F128]) -> bool {
    if super::env_is_one("FLOCK_NO_ZC_T56_TENSOR") {
        return false;
    }
    let e0 = eq_lo[3];
    if e0 == F128::ZERO {
        return false;
    }
    let inv0 = e0.inv();
    let q_f: [F128; 4] = core::array::from_fn(|q| eq_lo[4 * (q << 8) + 3]);
    let j_f: [F128; 8] = core::array::from_fn(|j| if j == 0 { F128::ONE } else { eq_lo[4 * (j << 5) + 3] * inv0 });
    let s_f: [F128; 8] = core::array::from_fn(|sg| if sg == 0 { F128::ONE } else { eq_lo[4 * (sg << 2) + 3] * inv0 });
    let g_f: [F128; 4] = core::array::from_fn(|g| if g == 0 { F128::ONE } else { eq_lo[4 * g + 3] * inv0 });
    let mut qsg = [F128::ZERO; 128];
    for q in 0..4 {
        for sg in 0..8 {
            let qs = q_f[q] * s_f[sg];
            for g in 0..4 {
                qsg[q * 32 + sg * 4 + g] = qs * g_f[g];
            }
        }
    }
    for y in 0..zc_t56::GROUPS {
        let q = y >> 8;
        let j = (y >> 5) & 7;
        let sg = (y >> 2) & 7;
        let g = y & 3;
        if qsg[q * 32 + sg * 4 + g] * j_f[j] != eq_lo[4 * y + 3] {
            return false;
        }
    }
    fill_nib2(&mut out[0..64], rho_a);
    fill_nib2(&mut out[64..128], rho_b);
    for ji in 1..8 {
        fill_nib2(&mut out[128 + (ji - 1) * 64..128 + ji * 64], j_f[ji]);
    }
    out[576..704].copy_from_slice(&qsg);
    true
}

/// The fold pipeline and the device it was built on, built once per
/// process (prewarm thread, else the first launch); `None` = the source did
/// not compile or the pipeline cannot run the kernel's widths (arm off).
static ZC_T56_PSO: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();

unsafe fn zc_t56_build_pso(gpu: &Gpu) -> Result<Id, String> {
    unsafe {
        let pool = gpu.pool_push();
        let built = (|| -> Result<Id, String> {
            let src = gpu.api.nsstring(ZC_T56_MSL_SOURCE)?;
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
                return Err(format!("zc_t56 shader compile failed: {}", gpu.api.error_string(err)));
            }
            let ns = gpu.api.nsstring("zc_t56_fold")?;
            let f: Id = send!(gpu.api, unsafe extern "C" fn(Id, Sel, Id) -> Id, library, c"newFunctionWithName:", ns);
            gpu.release(library);
            if f.is_null() {
                return Err("zc_t56_fold not found".into());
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
                return Err(format!("zc_t56_fold pipeline: {}", gpu.api.error_string(perr)));
            }
            Ok(pso)
        })();
        gpu.pool_pop(pool);
        let pso = built?;
        // The lane mapping needs 32-wide simdgroups and 256-thread groups.
        let property = |sel: &std::ffi::CStr| -> u64 { send!(gpu.api, unsafe extern "C" fn(Id, Sel) -> u64, pso, sel) };
        if property(c"threadExecutionWidth") != 32 || property(c"maxTotalThreadsPerThreadgroup") < 256 {
            gpu.release(pso);
            return Err("zc_t56_fold cannot run 32-wide simdgroups of 256-thread groups".into());
        }
        Ok(pso)
    }
}

fn zc_t56_pso(gpu: &'static Gpu) -> Option<Id> {
    let built = *ZC_T56_PSO.get_or_init(|| match unsafe { zc_t56_build_pso(gpu) } {
        Ok(pso) => Some((pso as usize, gpu.device as usize)),
        Err(e) => {
            if super::gpu_zc_t56_debug() {
                eprintln!("[zc-t56-gpu] pipeline build failed (arm off): {e}");
            }
            None
        }
    });
    built.and_then(|(pso, dev)| (dev == gpu.device as usize).then_some(pso as Id))
}

/// Whether the warm-up helper should build the arm's pipeline: the arm and
/// the K arm it chains on are on.
pub(crate) fn zc_t56_prewarm_wanted() -> bool {
    super::gpu_zc_t56_enabled() && super::gpu_zc_k_share() > 0
}

/// Compile the arm's kernel now (warm-up helper thread, after the K arm's
/// pipelines), so the first launch only joins the `OnceLock`.
pub(crate) fn zc_t56_prewarm() {
    if let Ok(gpu) = gpu() {
        let _ = zc_t56_pso(gpu);
    }
}

/// The arm's own process-lifetime buffers, sized at the first launch.
struct ZcT56 {
    /// Per-launch constants (`zc_t56::consts_into`).
    consts_buf: Id,
    /// Raw bank entries, [`BANKS`] x 32 B per chunk.
    banks_buf: Id,
    /// Folded outputs of the prefix chunks, [`OUT`] per chunk and array,
    /// read by the next tri pass.
    out_a: Id,
    out_b: Id,
    /// The kernel's skip boundary (one word; `u32::MAX` = none).
    cut_buf: Id,
    /// Closed loop: one step per completed encoder; grows across proves.
    ev: Id,
    next_value: u64,
    /// Closed loop: the previous launch's command buffer, left in flight
    /// (skipping its stolen tail) and retired by [`zc_t56_retire`].
    inflight: Id,
    cap: usize,
}

// SAFETY: the handles are only touched under the state mutex; Metal objects
// themselves are thread-safe.
unsafe impl Send for ZcT56 {}

static ZC_T56_STATE: std::sync::Mutex<Option<ZcT56>> = std::sync::Mutex::new(None);
/// 0 = uncalibrated (the next launch is the oracle), 1 = admitted, 2 =
/// disabled for the rest of the process.
static ZC_T56_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
const ZC_T56_UNCALIBRATED: u8 = 0;
const ZC_T56_ADMITTED: u8 = 1;
const ZC_T56_DISABLED: u8 = 2;
static ZC_T56_FIRED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

unsafe fn zc_t56_alloc(gpu: &Gpu, cap: usize) -> Result<ZcT56, String> {
    let mut made: Vec<Id> = Vec::with_capacity(5);
    for len in [T56_CONSTS * 16, cap * BANKS * 32, cap * OUT * 16, cap * OUT * 16, 16] {
        match unsafe { gpu.new_buffer(len) } {
            Ok(b) => made.push(b),
            Err(e) => {
                for b in made {
                    unsafe { gpu.release(b) };
                }
                return Err(e);
            }
        }
    }
    let ev: Id = unsafe { send!(gpu.api, unsafe extern "C" fn(Id, Sel) -> Id, gpu.device, c"newSharedEvent") };
    if ev.is_null() {
        for b in made {
            unsafe { gpu.release(b) };
        }
        return Err("newSharedEvent failed".into());
    }
    Ok(ZcT56 {
        consts_buf: made[0],
        banks_buf: made[1],
        out_a: made[2],
        out_b: made[3],
        cut_buf: made[4],
        ev,
        next_value: 0,
        inflight: NIL,
        cap,
    })
}

/// An in-flight 5+6 GPU prefix.
pub(crate) struct ZcT56Job {
    cb: Id,
    chunks: usize,
    calibration: bool,
    submitted: std::time::Instant,
}

// SAFETY: the command buffer is only waited/released by the launching
// thread; Metal objects are themselves thread-safe.
unsafe impl Send for ZcT56Job {}

impl ZcT56Job {
    /// First chunk the CPU queue folds: zero during the oracle launch (the
    /// CPU folds every chunk and the GPU's are compared, then dropped).
    pub(crate) fn cpu_base(&self) -> usize {
        if self.calibration { 0 } else { self.chunks }
    }

    pub(crate) fn calibration(&self) -> bool {
        self.calibration
    }

    /// GPU prefix length in chunks.
    pub(crate) fn chunks(&self) -> usize {
        self.chunks
    }
}

/// Result of joining the 5+6 GPU prefix.
pub(crate) enum ZcT56Result {
    /// Chunks `0..parts.len()`: their 26 unweighted slots (the CPU's
    /// `partials` rows) and their outputs, `len` entries per array at `a` /
    /// `b` (process-lifetime buffers, valid until the next launch).
    Prefix { parts: Vec<[F128; SLOTS]>, a: *const F128, b: *const F128, len: usize },
    /// Metal failed: the caller folds the prefix chunks on the CPU. The arm
    /// is disabled for the process.
    Failed,
}

/// Launch the GPU fold of 5+6 chunks `0..chunks`. `pre_a` / `pre_b` are the
/// K arm's prefix slices of this prove (its output buffers' contents, which
/// the kernel binds as they are); `rho_a`, `rho_b` the pass's challenges.
/// `None` = the CPU folds every chunk (arm off or disabled, data source not
/// the K arm's buffers, geometry outside the arm's, no Metal).
pub(crate) fn launch_zc_t56_prefix(
    pre_a: &[F128],
    pre_b: &[F128],
    chunks: usize,
    rho_a: F128,
    rho_b: F128,
    eq_lo: &[F128],
) -> Option<ZcT56Job> {
    use std::sync::atomic::Ordering;
    let debug = super::gpu_zc_t56_debug();
    let mode = ZC_T56_MODE.load(Ordering::Relaxed);
    if mode == ZC_T56_DISABLED
        || chunks == 0
        || chunks > zc_t56::HI
        || pre_a.len() < chunks * IN_A
        || pre_b.len() < chunks * IN_B
        || eq_lo.len() != zc_t56::LO
    {
        return None;
    }
    let gpu = gpu().ok()?;
    let Some(pso) = zc_t56_pso(gpu) else {
        ZC_T56_MODE.store(ZC_T56_DISABLED, Ordering::Relaxed);
        return None;
    };
    // The data source: the K arm's output buffers, whose contents the
    // prefix slices must be (the K job of this prove was joined).
    let (k_a, k_b) = {
        let k = ZC_K_STATE.get().and_then(|s| s.as_ref())?;
        let Ok(k) = k.lock() else {
            note_poisoned_lock("zc-t56 launch (K state)", false);
            return None;
        };
        let same = unsafe {
            gpu.buffer_contents(k.out_a).cast::<F128>().cast_const() == pre_a.as_ptr()
                && gpu.buffer_contents(k.out_b).cast::<F128>().cast_const() == pre_b.as_ptr()
        };
        if !same || k.chunks * k.per_chunk_a < chunks * IN_A || k.chunks * k.per_chunk_b < chunks * IN_B {
            if debug {
                eprintln!("[zc-t56-gpu] prefix is not the K arm's buffers; arm skipped");
            }
            return None;
        }
        (k.out_a, k.out_b)
    };
    // A closed-loop buffer still in flight writes the buffers this launch
    // reuses.
    zc_t56_retire();
    let mut slot = match ZC_T56_STATE.lock() {
        Ok(s) => s,
        Err(_) => {
            note_poisoned_lock("zc-t56 launch", false);
            return None;
        }
    };
    if slot.is_none() {
        match unsafe { zc_t56_alloc(gpu, chunks) } {
            Ok(s) => *slot = Some(s),
            Err(e) => {
                if debug {
                    eprintln!("[zc-t56-gpu] buffers failed ({e}); arm off");
                }
                ZC_T56_MODE.store(ZC_T56_DISABLED, Ordering::Relaxed);
                return None;
            }
        }
    }
    let state = slot.as_ref()?;
    if state.cap < chunks {
        if debug {
            eprintln!("[zc-t56-gpu] share {chunks} above the buffers' {}; arm skipped", state.cap);
        }
        return None;
    }
    unsafe {
        // The previous job was joined, so nothing in flight reads these.
        let consts = std::slice::from_raw_parts_mut(gpu.buffer_contents(state.consts_buf).cast::<F128>(), T56_CONSTS);
        if !t56_tensor_consts_into(consts, rho_a, rho_b, eq_lo) {
            return None;
        }
        let pool = gpu.pool_push();
        let submitted = (|| -> Result<Id, String> {
            let cb = gpu.command_buffer()?;
            let enc = gpu.compute_encoder(cb)?;
            gpu.set_pipeline(enc, pso);
            gpu.set_buffer(enc, k_a, 0, 0);
            gpu.set_buffer(enc, k_b, 0, 1);
            gpu.set_buffer(enc, state.out_a, 0, 2);
            gpu.set_buffer(enc, state.out_b, 0, 3);
            gpu.set_buffer(enc, state.consts_buf, 0, 4);
            gpu.set_buffer(enc, state.banks_buf, 0, 5);
            // The static form: one dispatch from threadgroup 0, no skips.
            let params = [0u32; 4];
            gpu.set_bytes(enc, core::slice::from_raw_parts(params.as_ptr().cast::<u8>(), 16), 6);
            gpu.buffer_contents(state.cut_buf).cast::<u32>().write_volatile(u32::MAX);
            gpu.set_buffer(enc, state.cut_buf, 0, 7);
            gpu.dispatch(enc, (4 * chunks) as u64, 256);
            gpu.end_encoding(enc);
            let cb = gpu.retain(cb);
            gpu.commit_async(cb);
            Ok(cb)
        })();
        gpu.pool_pop(pool);
        match submitted {
            Ok(cb) => Some(ZcT56Job {
                cb,
                chunks,
                calibration: mode == ZC_T56_UNCALIBRATED,
                submitted: std::time::Instant::now(),
            }),
            Err(e) => {
                if debug {
                    eprintln!("[zc-t56-gpu] submit failed ({e}); arm skipped");
                }
                None
            }
        }
    }
}

/// Whether a timed prove may run the closed loop: the loop is on and the
/// oracle launch (the static form, in the warm-up prove) admitted the arm.
pub(crate) fn zc_t56_loop_admitted() -> bool {
    super::gpu_zc_t56_loop_enabled() && ZC_T56_MODE.load(std::sync::atomic::Ordering::Relaxed) == ZC_T56_ADMITTED
}

/// An in-flight launch with the late-GPU steal (see `ENV_NO_ZC_T56_LOOP`):
/// the record's single dispatch over chunks `0..chunks`, followed by one
/// shared-event signal. The signal follows the encoder, so once it is seen
/// every chunk the kernel did not skip is folded and visible to the host.
pub(crate) struct ZcT56Loop {
    gpu: &'static Gpu,
    cb: Id,
    ev: Id,
    base: u64,
    chunks: usize,
    out_a: *const F128,
    out_b: *const F128,
    banks: *const [u64; 4],
    cut: *mut u32,
    submitted: std::time::Instant,
}

// SAFETY: the pointers name the arm's process-lifetime shared buffers, which
// nothing rewrites before the job is retired; event reads are thread-safe.
unsafe impl Send for ZcT56Loop {}
unsafe impl Sync for ZcT56Loop {}

impl ZcT56Loop {
    /// Chunks offered to the GPU.
    pub(crate) fn chunks(&self) -> usize {
        self.chunks
    }

    /// Whether the buffer is complete: every chunk below the steal boundary
    /// the kernel last read is folded and visible to the host.
    pub(crate) fn done(&self) -> bool {
        let done = unsafe { self.gpu.event_signaled_value(self.ev) } > self.base;
        // Order the reads of the buffer's outputs after this read.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        done
    }

    /// Publish the CPU's steal boundary: the GPU skips chunks `>= hi`.
    pub(crate) fn set_cut(&self, hi: usize) {
        unsafe { self.cut.write_volatile(hi as u32) };
    }

    /// Whether the command buffer ended in an error (a status read, never a
    /// wait). A failed buffer does not signal its event, so [`Self::done`]
    /// stays false and the CPU folds every chunk; this is asked once more
    /// when completion was seen and when the job is retired.
    pub(crate) fn failed(&self) -> bool {
        unsafe { self.gpu.cb_status(self.cb) == 5 }
    }

    /// The 26 slots of complete chunk `c`.
    pub(crate) fn part(&self, c: usize) -> [F128; SLOTS] {
        debug_assert!(c < self.chunks);
        zc_t56::finish_banks(unsafe { std::slice::from_raw_parts(self.banks.add(c * BANKS), BANKS) })
    }

    /// The arm's output buffers (chunk `c` at `c * OUT`).
    pub(crate) fn outputs(&self) -> (*const F128, *const F128) {
        (self.out_a, self.out_b)
    }

    /// Retire the job without waiting for it: the remaining groups return at
    /// the steal boundary and the buffer is parked until [`zc_t56_retire`].
    /// `taken` = leading chunks left to the GPU, for the trace.
    pub(crate) fn finish(self, taken: usize, hi_size: usize) {
        self.set_cut(0);
        if self.failed() {
            // As the record's join on a failed buffer: the arm is off for
            // the process (this prove's chunks were all folded by the CPU).
            ZC_T56_MODE.store(ZC_T56_DISABLED, std::sync::atomic::Ordering::Relaxed);
            if super::gpu_zc_t56_debug() {
                eprintln!("[zc-t56-gpu] command buffer failed; arm disabled, the CPU folded the prefix");
            }
        }
        if super::gpu_zc_t56_debug() {
            eprintln!(
                "[zc-t56-gpu] loop (proves {}): {taken} of {hi_size} 5+6 chunks left to the GPU (offered {}), {:.2} ms after submit",
                ZC_T56_FIRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
                self.chunks,
                self.submitted.elapsed().as_secs_f64() * 1e3,
            );
        }
        unsafe {
            let mut slot = ZC_T56_STATE.lock().unwrap_or_else(|e| e.into_inner());
            match slot.as_mut() {
                Some(st) if st.inflight.is_null() => st.inflight = self.cb,
                _ => {
                    let _ = self.gpu.wait_cb(self.cb);
                    self.gpu.release(self.cb);
                }
            }
        }
    }
}

/// Wait out and release a closed-loop command buffer left in flight. Called
/// before anything rewrites the buffers it reads or writes: the K pass
/// launch (its outputs are this arm's inputs) and this arm's launches.
pub(crate) fn zc_t56_retire() {
    let Ok(gpu) = gpu() else { return };
    let mut slot = ZC_T56_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(st) = slot.as_mut()
        && !st.inflight.is_null()
    {
        unsafe {
            let _ = gpu.wait_cb(st.inflight);
            gpu.release(st.inflight);
        }
        st.inflight = NIL;
    }
}

/// Closed-loop launch over chunks `0..chunks` (see `ENV_NO_ZC_T56_LOOP`);
/// arguments as [`launch_zc_t56_prefix`]. Only for an admitted arm whose
/// buffers the oracle launch sized; `None` = the CPU folds every chunk.
pub(crate) fn launch_zc_t56_loop(
    pre_a: &[F128],
    pre_b: &[F128],
    chunks: usize,
    rho_a: F128,
    rho_b: F128,
    eq_lo: &[F128],
) -> Option<ZcT56Loop> {
    if !zc_t56_loop_admitted()
        || chunks == 0
        || chunks > zc_t56::HI
        || pre_a.len() < chunks * IN_A
        || pre_b.len() < chunks * IN_B
        || eq_lo.len() != zc_t56::LO
    {
        return None;
    }
    let gpu = gpu().ok()?;
    let pso = zc_t56_pso(gpu)?;
    let (k_a, k_b) = {
        let k = ZC_K_STATE.get().and_then(|s| s.as_ref())?;
        let k = k.lock().ok()?;
        let same = unsafe {
            gpu.buffer_contents(k.out_a).cast::<F128>().cast_const() == pre_a.as_ptr()
                && gpu.buffer_contents(k.out_b).cast::<F128>().cast_const() == pre_b.as_ptr()
        };
        if !same || k.chunks * k.per_chunk_a < chunks * IN_A || k.chunks * k.per_chunk_b < chunks * IN_B {
            return None;
        }
        (k.out_a, k.out_b)
    };
    zc_t56_retire();
    let mut slot = ZC_T56_STATE.lock().ok()?;
    let state = slot.as_mut()?;
    if state.cap < chunks {
        return None;
    }
    unsafe {
        let consts = std::slice::from_raw_parts_mut(gpu.buffer_contents(state.consts_buf).cast::<F128>(), T56_CONSTS);
        if !t56_tensor_consts_into(consts, rho_a, rho_b, eq_lo) {
            return None;
        }
        let cut = gpu.buffer_contents(state.cut_buf).cast::<u32>();
        cut.write_volatile(zc_t56::HI as u32);
        let base = state.next_value;
        // Skipped whether or not the buffer encodes: a value that is never
        // signalled is never waited for.
        state.next_value = base + 1;
        let (ev, out_a, out_b, consts_buf, banks_buf, cut_buf) =
            (state.ev, state.out_a, state.out_b, state.consts_buf, state.banks_buf, state.cut_buf);
        let pool = gpu.pool_push();
        let submitted = (|| -> Result<Id, String> {
            let cb = gpu.command_buffer()?;
            let enc = gpu.compute_encoder(cb)?;
            gpu.set_pipeline(enc, pso);
            gpu.set_buffer(enc, k_a, 0, 0);
            gpu.set_buffer(enc, k_b, 0, 1);
            gpu.set_buffer(enc, out_a, 0, 2);
            gpu.set_buffer(enc, out_b, 0, 3);
            gpu.set_buffer(enc, consts_buf, 0, 4);
            gpu.set_buffer(enc, banks_buf, 0, 5);
            let params = [0u32; 4];
            gpu.set_bytes(enc, core::slice::from_raw_parts(params.as_ptr().cast::<u8>(), 16), 6);
            gpu.set_buffer(enc, cut_buf, 0, 7);
            gpu.dispatch(enc, (4 * chunks) as u64, 256);
            gpu.end_encoding(enc);
            gpu.encode_signal_event(cb, ev, base + 1);
            let cb = gpu.retain(cb);
            gpu.commit_async(cb);
            Ok(cb)
        })();
        gpu.pool_pop(pool);
        submitted.ok().map(|cb| ZcT56Loop {
            gpu,
            cb,
            ev,
            base,
            chunks,
            out_a: gpu.buffer_contents(out_a).cast::<F128>().cast_const(),
            out_b: gpu.buffer_contents(out_b).cast::<F128>().cast_const(),
            banks: gpu.buffer_contents(banks_buf).cast::<[u64; 4]>().cast_const(),
            cut,
            submitted: std::time::Instant::now(),
        })
    }
}

/// Join the 5+6 GPU prefix (after the CPU queue has drained; `cpu_ms` is
/// that queue's wall, for the debug line).
pub(crate) fn zc_t56_wait(job: ZcT56Job, hi_size: usize, cpu_ms: f64) -> ZcT56Result {
    use std::sync::atomic::Ordering;
    let debug = super::gpu_zc_t56_debug();
    let Ok(gpu) = gpu() else {
        ZC_T56_MODE.store(ZC_T56_DISABLED, Ordering::Relaxed);
        return ZcT56Result::Failed;
    };
    unsafe {
        let waited = std::time::Instant::now();
        let ok = gpu.spin_wait_cb(job.cb, 2.0);
        let wait_ms = waited.elapsed().as_secs_f64() * 1e3;
        let drain_ms = job.submitted.elapsed().as_secs_f64() * 1e3;
        let gpu_ms = if ok.is_ok() { zc_fold_gpu_wall_ms(gpu, job.cb) } else { 0.0 };
        gpu.release(job.cb);
        if let Err(e) = ok {
            ZC_T56_MODE.store(ZC_T56_DISABLED, Ordering::Relaxed);
            if debug {
                eprintln!("[zc-t56-gpu] command buffer failed ({e}); arm disabled, CPU folds the prefix");
            }
            return ZcT56Result::Failed;
        }
        let slot = match ZC_T56_STATE.lock() {
            Ok(s) => s,
            Err(_) => {
                note_poisoned_lock("zc-t56 wait", false);
                ZC_T56_MODE.store(ZC_T56_DISABLED, Ordering::Relaxed);
                return ZcT56Result::Failed;
            }
        };
        let Some(state) = slot.as_ref() else {
            ZC_T56_MODE.store(ZC_T56_DISABLED, Ordering::Relaxed);
            return ZcT56Result::Failed;
        };
        let banks = std::slice::from_raw_parts(
            gpu.buffer_contents(state.banks_buf).cast::<[u64; 4]>().cast_const(),
            job.chunks * BANKS,
        );
        let parts: Vec<[F128; SLOTS]> = banks.chunks_exact(BANKS).map(zc_t56::finish_banks).collect();
        let a = gpu.buffer_contents(state.out_a).cast::<F128>().cast_const();
        let b = gpu.buffer_contents(state.out_b).cast::<F128>().cast_const();
        drop(slot);
        if debug {
            let what = if job.calibration {
                "oracle launch".to_string()
            } else {
                format!("fired (proves {})", ZC_T56_FIRED.fetch_add(1, Ordering::Relaxed) + 1)
            };
            eprintln!(
                "[zc-t56-gpu] {what}: share {}/{hi_size} 5+6 chunks (K share {}), gpu={gpu_ms:.2}ms \
                 submit-to-drain={:.2}ms cpu_queue={cpu_ms:.2}ms ({} chunks) wait={wait_ms:.3}ms",
                job.chunks,
                super::gpu_zc_k_share(),
                drain_ms,
                hi_size - job.cpu_base(),
            );
        }
        ZcT56Result::Prefix { parts, a, b, len: job.chunks * OUT }
    }
}

/// Record the oracle verdict of the first launch.
pub(crate) fn zc_t56_verdict(equal: bool, chunks: usize, hi_size: usize) {
    use std::sync::atomic::Ordering;
    ZC_T56_MODE.store(if equal { ZC_T56_ADMITTED } else { ZC_T56_DISABLED }, Ordering::Relaxed);
    if super::gpu_zc_t56_debug() {
        if equal {
            eprintln!(
                "[zc-t56-gpu] oracle: GPU outputs and slots of chunks 0..{chunks} EQUAL the CPU's -> admitted, share {chunks}/{hi_size}"
            );
        } else {
            eprintln!("[zc-t56-gpu] oracle MISMATCH -> arm disabled for the process");
        }
    }
}

/// The arm's output buffers for the tri pass 0 arm (`t0_metal`): `(out_a,
/// out_b, their contents, cap in chunks)`, or `None` before the first launch.
pub(super) fn zc_t56_out_bufs() -> Option<(Id, Id, *const F128, *const F128, usize)> {
    let gpu = gpu().ok()?;
    let slot = ZC_T56_STATE.lock().ok()?;
    let st = slot.as_ref()?;
    unsafe {
        Some((
            st.out_a,
            st.out_b,
            gpu.buffer_contents(st.out_a).cast::<F128>().cast_const(),
            gpu.buffer_contents(st.out_b).cast::<F128>().cast_const(),
            st.cap,
        ))
    }
}
