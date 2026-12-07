// Hand-scheduled Apple AArch64 8N+2S hybrid BLAKE3 + PoW kernels (genuine sri.4s, zero x18).
// Exports: flock_b3_leaf128_8n2s, flock_b3_block64_8n2s, flock_b3_leaf1024_8n2s, flock_b3_pow_8n2s_u32.
.text
.macro mov32 wreg, val
movz \wreg, #(\val & 0xffff)
movk \wreg, #((\val >> 16) & 0xffff), lsl #16
.endm
.macro add_ms wdst, xdst, wb, mi
add \wdst, \wdst, \wb
.if \mi == 0
add \wdst, \wdst, w0
.elseif \mi == 1
add \xdst, \xdst, x0, lsr #32
.elseif \mi == 2
add \wdst, \wdst, w1
.elseif \mi == 3
add \xdst, \xdst, x1, lsr #32
.elseif \mi == 4
add \wdst, \wdst, w2
.elseif \mi == 5
add \xdst, \xdst, x2, lsr #32
.elseif \mi == 6
add \wdst, \wdst, w3
.elseif \mi == 7
add \xdst, \xdst, x3, lsr #32
.elseif \mi == 8
add \wdst, \wdst, w4
.elseif \mi == 9
add \xdst, \xdst, x4, lsr #32
.elseif \mi == 10
add \wdst, \wdst, w5
.elseif \mi == 11
add \xdst, \xdst, x5, lsr #32
.elseif \mi == 12
add \wdst, \wdst, w6
.elseif \mi == 13
add \xdst, \xdst, x6, lsr #32
.elseif \mi == 14
add \wdst, \wdst, w7
.elseif \mi == 15
add \xdst, \xdst, x7, lsr #32
.endif
.endm
.macro add_ps wdst, xdst, wb, mi
add \wdst, \wdst, \wb
.if \mi == 0
add \wdst, \wdst, w0
.elseif \mi == 1
add \xdst, \xdst, x0, lsr #32
.elseif \mi == 2
add \wdst, \wdst, w1
.elseif \mi == 3
add \xdst, \xdst, x1, lsr #32
.elseif \mi == 4
add \wdst, \wdst, w2
.elseif \mi == 5
add \xdst, \xdst, x2, lsr #32
.elseif \mi == 6
add \wdst, \wdst, w3
.elseif \mi == 7
add \xdst, \xdst, x3, lsr #32
.elseif \mi == 8
add \wdst, \wdst, w24
.endif
.endm
.macro mstep_raw a0,a1,a2,a3, b0,b1,b2,b3, c0,c1,c2,c3, d0,d1,d2,d3, mreg, nx0,ny0,nx1,ny1,nx2,ny2,nx3,ny3, r0z, sa0,sa1,sa2,sa3, xa0,xa1,xa2,xa3, sb0,sb1,sb2,sb3, sc0,sc1,sc2,sc3, sd0,sd1,sd2,sd3, sx0,sy0,sx1,sy1,sx2,sy2,sx3,sy3
ldr q28, [\mreg, #(\nx0 * 16)]
add_ms \sa0, \xa0, \sb0, \sx0
ldr q29, [\mreg, #(\nx1 * 16)]
add_ms \sa1, \xa1, \sb1, \sx1
ldr q31, [\mreg, #(\nx2 * 16)]
add_ms \sa2, \xa2, \sb2, \sx2
add.4s v\a0, v\a0, v\b0
add_ms \sa3, \xa3, \sb3, \sx3
add.4s v\a1, v\a1, v\b1
eor \sd0, \sd0, \sa0
add.4s v\a2, v\a2, v\b2
eor \sd1, \sd1, \sa1
add.4s v\a3, v\a3, v\b3
eor \sd2, \sd2, \sa2
add.4s v\a0, v\a0, v28
eor \sd3, \sd3, \sa3
add.4s v\a1, v\a1, v29
ror \sd0, \sd0, #16
add.4s v\a2, v\a2, v31
ror \sd1, \sd1, #16
ldr q28, [\mreg, #(\nx3 * 16)]
ror \sd2, \sd2, #16
add.4s v\a3, v\a3, v28
ror \sd3, \sd3, #16
.if \r0z
rev32.8h v\d0, v\a0
add \sc0, \sc0, \sd0
rev32.8h v\d1, v\a1
add \sc1, \sc1, \sd1
eor.16b v\d2, v\d2, v\a2
add \sc2, \sc2, \sd2
eor.16b v\d3, v\d3, v\a3
add \sc3, \sc3, \sd3
rev32.8h v\d2, v\d2
eor \sb0, \sb0, \sc0
rev32.8h v\d3, v\d3
eor \sb1, \sb1, \sc1
.else
eor.16b v\d0, v\d0, v\a0
add \sc0, \sc0, \sd0
eor.16b v\d1, v\d1, v\a1
add \sc1, \sc1, \sd1
eor.16b v\d2, v\d2, v\a2
add \sc2, \sc2, \sd2
eor.16b v\d3, v\d3, v\a3
add \sc3, \sc3, \sd3
rev32.8h v\d0, v\d0
eor \sb0, \sb0, \sc0
rev32.8h v\d1, v\d1
eor \sb1, \sb1, \sc1
rev32.8h v\d2, v\d2
rev32.8h v\d3, v\d3
.endif
add.4s v\c0, v\c0, v\d0
eor \sb2, \sb2, \sc2
add.4s v\c1, v\c1, v\d1
eor \sb3, \sb3, \sc3
add.4s v\c2, v\c2, v\d2
ror \sb0, \sb0, #12
add.4s v\c3, v\c3, v\d3
ror \sb1, \sb1, #12
eor.16b v\b0, v\b0, v\c0
ror \sb2, \sb2, #12
eor.16b v\b1, v\b1, v\c1
ror \sb3, \sb3, #12
eor.16b v\b2, v\b2, v\c2
add_ms \sa0, \xa0, \sb0, \sy0
eor.16b v\b3, v\b3, v\c3
add_ms \sa1, \xa1, \sb1, \sy1
shl.4s v28, v\b0, #20
add_ms \sa2, \xa2, \sb2, \sy2
shl.4s v29, v\b1, #20
add_ms \sa3, \xa3, \sb3, \sy3
shl.4s v31, v\b2, #20
eor \sd0, \sd0, \sa0
sri.4s v28, v\b0, #12
eor \sd1, \sd1, \sa1
shl.4s v\b0, v\b3, #20
eor \sd2, \sd2, \sa2
sri.4s v29, v\b1, #12
eor \sd3, \sd3, \sa3
sri.4s v31, v\b2, #12
ror \sd0, \sd0, #8
sri.4s v\b0, v\b3, #12
ror \sd1, \sd1, #8
ldr q\b1, [\mreg, #(\ny0 * 16)]
ror \sd2, \sd2, #8
ldr q\b2, [\mreg, #(\ny1 * 16)]
ror \sd3, \sd3, #8
ldr q\b3, [\mreg, #(\ny2 * 16)]
add \sc0, \sc0, \sd0
add.4s v\a0, v\a0, v28
add \sc1, \sc1, \sd1
add.4s v\a1, v\a1, v29
add \sc2, \sc2, \sd2
add.4s v\a2, v\a2, v31
add \sc3, \sc3, \sd3
add.4s v\a3, v\a3, v\b0
eor \sb0, \sb0, \sc0
add.4s v\a0, v\a0, v\b1
eor \sb1, \sb1, \sc1
add.4s v\a1, v\a1, v\b2
eor \sb2, \sb2, \sc2
add.4s v\a2, v\a2, v\b3
eor \sb3, \sb3, \sc3
ldr q\b1, [\mreg, #(\ny3 * 16)]
ror \sb0, \sb0, #7
add.4s v\a3, v\a3, v\b1
ror \sb1, \sb1, #7
eor.16b v\d0, v\d0, v\a0
ror \sb2, \sb2, #7
eor.16b v\d1, v\d1, v\a1
ror \sb3, \sb3, #7
eor.16b v\d2, v\d2, v\a2
eor.16b v\d3, v\d3, v\a3
tbl.16b v\d0, {v\d0}, v30
tbl.16b v\d1, {v\d1}, v30
tbl.16b v\d2, {v\d2}, v30
tbl.16b v\d3, {v\d3}, v30
add.4s v\c0, v\c0, v\d0
add.4s v\c1, v\c1, v\d1
add.4s v\c2, v\c2, v\d2
add.4s v\c3, v\c3, v\d3
eor.16b v28, v28, v\c0
eor.16b v29, v29, v\c1
eor.16b v31, v31, v\c2
eor.16b v\b0, v\b0, v\c3
shl.4s v\b1, v29, #25
shl.4s v\b2, v31, #25
shl.4s v\b3, v\b0, #25
sri.4s v\b3, v\b0, #7
shl.4s v\b0, v28, #25
sri.4s v\b1, v29, #7
sri.4s v\b2, v31, #7
sri.4s v\b0, v28, #7
.endm
.macro swap_to_v1
stp q12, q13, [sp, #0]
stp q14, q15, [sp, #32]
ldp q12, q13, [sp, #64]
ldp q14, q15, [sp, #96]
.endm
.macro swap_to_v0
stp q12, q13, [sp, #64]
stp q14, q15, [sp, #96]
ldp q12, q13, [sp, #0]
ldp q14, q15, [sp, #32]
.endm
.macro mpair_col nx0,ny0,nx1,ny1,nx2,ny2,nx3,ny3, r0z, s0,s1,s2,s3,s4,s5,s6,s7, s8,s9,s10,s11,s12,s13,s14,s15
.if \r0z == 0
swap_to_v0
.endif
mstep_raw 0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15, x24, \nx0,\ny0,\nx1,\ny1,\nx2,\ny2,\nx3,\ny3, \r0z, w8,w9,w10,w11, x8,x9,x10,x11, w12,w13,w14,w15, w16,w17,w19,w20, w21,w22,w23,w27, \s0,\s1,\s2,\s3,\s4,\s5,\s6,\s7
swap_to_v1
mstep_raw 16,17,18,19, 20,21,22,23, 24,25,26,27, 12,13,14,15, x25, \nx0,\ny0,\nx1,\ny1,\nx2,\ny2,\nx3,\ny3, \r0z, w8,w9,w10,w11, x8,x9,x10,x11, w13,w14,w15,w12, w19,w20,w16,w17, w27,w21,w22,w23, \s8,\s9,\s10,\s11,\s12,\s13,\s14,\s15
.endm
.macro mpair_diag nx0,ny0,nx1,ny1,nx2,ny2,nx3,ny3, s0,s1,s2,s3,s4,s5,s6,s7, s8,s9,s10,s11,s12,s13,s14,s15
swap_to_v0
mstep_raw 0,1,2,3, 5,6,7,4, 10,11,8,9, 15,12,13,14, x24, \nx0,\ny0,\nx1,\ny1,\nx2,\ny2,\nx3,\ny3, 0, w8,w9,w10,w11, x8,x9,x10,x11, w12,w13,w14,w15, w16,w17,w19,w20, w21,w22,w23,w27, \s0,\s1,\s2,\s3,\s4,\s5,\s6,\s7
swap_to_v1
mstep_raw 16,17,18,19, 21,22,23,20, 26,27,24,25, 15,12,13,14, x25, \nx0,\ny0,\nx1,\ny1,\nx2,\ny2,\nx3,\ny3, 0, w8,w9,w10,w11, x8,x9,x10,x11, w13,w14,w15,w12, w19,w20,w16,w17, w27,w21,w22,w23, \s8,\s9,\s10,\s11,\s12,\s13,\s14,\s15
.endm
.macro b3_transpose4 src, dst, stride, boff
ldr q8,  [\src, #(\boff + 0)]
ldr q9,  [\src, #(\boff + \stride)]
ldr q10, [\src, #(\boff + 2 * \stride)]
ldr q11, [\src, #(\boff + 3 * \stride)]
trn1.4s v12, v8, v9
trn2.4s v13, v8, v9
trn1.4s v14, v10, v11
trn2.4s v15, v10, v11
zip1.2d v8, v12, v14
zip1.2d v9, v13, v15
zip2.2d v10, v12, v14
zip2.2d v11, v13, v15
stp q8, q9, [\dst, #0]
stp q10, q11, [\dst, #32]
ldr q8,  [\src, #(\boff + 16)]
ldr q9,  [\src, #(\boff + 16 + \stride)]
ldr q10, [\src, #(\boff + 16 + 2 * \stride)]
ldr q11, [\src, #(\boff + 16 + 3 * \stride)]
trn1.4s v12, v8, v9
trn2.4s v13, v8, v9
trn1.4s v14, v10, v11
trn2.4s v15, v10, v11
zip1.2d v8, v12, v14
zip1.2d v9, v13, v15
zip2.2d v10, v12, v14
zip2.2d v11, v13, v15
stp q8, q9, [\dst, #64]
stp q10, q11, [\dst, #96]
ldr q8,  [\src, #(\boff + 32)]
ldr q9,  [\src, #(\boff + 32 + \stride)]
ldr q10, [\src, #(\boff + 32 + 2 * \stride)]
ldr q11, [\src, #(\boff + 32 + 3 * \stride)]
trn1.4s v12, v8, v9
trn2.4s v13, v8, v9
trn1.4s v14, v10, v11
trn2.4s v15, v10, v11
zip1.2d v8, v12, v14
zip1.2d v9, v13, v15
zip2.2d v10, v12, v14
zip2.2d v11, v13, v15
stp q8, q9, [\dst, #128]
stp q10, q11, [\dst, #160]
ldr q8,  [\src, #(\boff + 48)]
ldr q9,  [\src, #(\boff + 48 + \stride)]
ldr q10, [\src, #(\boff + 48 + 2 * \stride)]
ldr q11, [\src, #(\boff + 48 + 3 * \stride)]
trn1.4s v12, v8, v9
trn2.4s v13, v8, v9
trn1.4s v14, v10, v11
trn2.4s v15, v10, v11
zip1.2d v8, v12, v14
zip1.2d v9, v13, v15
zip2.2d v10, v12, v14
zip2.2d v11, v13, v15
stp q8, q9, [\dst, #192]
stp q10, q11, [\dst, #224]
.endm
.macro b3_store_cv4 r0,r1,r2,r3, r4,r5,r6,r7, dst, doff
trn1.4s v8,  v\r0, v\r1
trn2.4s v9,  v\r0, v\r1
trn1.4s v10, v\r2, v\r3
trn2.4s v11, v\r2, v\r3
zip1.2d v12, v8, v10
zip1.2d v13, v9, v11
zip2.2d v14, v8, v10
zip2.2d v15, v9, v11
trn1.4s v8,  v\r4, v\r5
trn2.4s v9,  v\r4, v\r5
trn1.4s v10, v\r6, v\r7
trn2.4s v11, v\r6, v\r7
zip1.2d v28, v8, v10
zip1.2d v29, v9, v11
zip2.2d v31, v8, v10
zip2.2d v8,  v9, v11
stp q12, q28, [\dst, #(\doff + 0)]
stp q13, q29, [\dst, #(\doff + 32)]
stp q14, q31, [\dst, #(\doff + 64)]
stp q15, q8,  [\dst, #(\doff + 96)]
.endm
.macro scalar_load_state init_iv, cv_off, fl_imm
.if \init_iv
mov32 w8,  0x6A09E667
mov32 w9,  0xBB67AE85
mov32 w10, 0x3C6EF372
mov32 w11, 0xA54FF53A
mov32 w12, 0x510E527F
mov32 w13, 0x9B05688C
mov32 w14, 0x1F83D9AB
mov32 w15, 0x5BE0CD19
.else
ldp w8,  w9,  [sp, #(\cv_off + 0)]
ldp w10, w11, [sp, #(\cv_off + 8)]
ldp w12, w13, [sp, #(\cv_off + 16)]
ldp w14, w15, [sp, #(\cv_off + 24)]
.endif
mov32 w16, 0x6A09E667
mov32 w17, 0xBB67AE85
mov32 w19, 0x3C6EF372
mov32 w20, 0xA54FF53A
mov w21, #0
mov w22, #0
mov w23, #64
.if \fl_imm >= 0
mov w27, #\fl_imm
.else
ldr w27, [sp, #240]
.endif
ldp x0, x1, [x26, #0]
ldp x2, x3, [x26, #16]
ldp x4, x5, [x26, #32]
ldp x6, x7, [x26, #48]
.endm
.macro scalar_store_state to_out, dst_off
eor w8,  w8,  w16
eor w9,  w9,  w17
eor w10, w10, w19
eor w11, w11, w20
eor w12, w12, w21
eor w13, w13, w22
eor w14, w14, w23
eor w15, w15, w27
.if \to_out
ldr x26, [sp, #232]
add x26, x26, #\dst_off
stp w8,  w9,  [x26, #0]
stp w10, w11, [x26, #8]
stp w12, w13, [x26, #16]
stp w14, w15, [x26, #24]
.else
stp w8,  w9,  [sp, #(\dst_off + 0)]
stp w10, w11, [sp, #(\dst_off + 8)]
stp w12, w13, [sp, #(\dst_off + 16)]
stp w14, w15, [sp, #(\dst_off + 24)]
.endif
.endm
.macro b3_compress_8n2s init_iv, fl_imm, to_out, sc_mode, pa_off, pb_off
.if \init_iv
ldp q0, q1, [sp, #416]
ldp q2, q3, [sp, #448]
ldp q4, q5, [sp, #480]
ldp q6, q7, [sp, #512]
mov.16b v16, v0
mov.16b v17, v1
mov.16b v18, v2
mov.16b v19, v3
mov.16b v20, v4
mov.16b v21, v5
mov.16b v22, v6
mov.16b v23, v7
mov.16b v8,  v0
mov.16b v9,  v1
mov.16b v10, v2
mov.16b v11, v3
mov.16b v24, v0
mov.16b v25, v1
mov.16b v26, v2
mov.16b v27, v3
.else
ldp q8,  q9,  [sp, #416]
ldp q10, q11, [sp, #448]
mov.16b v24, v8
mov.16b v25, v9
mov.16b v26, v10
mov.16b v27, v11
.endif
movi.4s v12, #0
movi.4s v13, #0
movi.4s v14, #64
.if \fl_imm >= 0
movi.4s v15, #\fl_imm
.else
ldr w26, [sp, #240]
dup.4s v15, w26
.endif
stp q12, q13, [sp, #64]
stp q14, q15, [sp, #96]
ldr x26, [sp, #224]
.if \sc_mode == 1
ldr x0, [sp, #248]
add x26, x26, #2, lsl #12
add x26, x26, x0
.else
add x26, x26, #\pa_off
.endif
scalar_load_state \init_iv, 128, \fl_imm
mpair_col  0,1,2,3,4,5,6,7,     1,  0,1,2,3,4,5,6,7, 8,9,10,11,12,13,14,15
mpair_diag 8,9,10,11,12,13,14,15,   2,6,3,10,7,0,4,13, 1,11,12,5,9,14,15,8
mpair_col  2,6,3,10,7,0,4,13,   0,  3,4,10,12,13,2,7,14, 6,5,9,0,11,15,8,1
mpair_diag 1,11,12,5,9,14,15,8,     10,7,12,9,14,3,13,15, 4,0,11,2,5,8,1,6
mpair_col  3,4,10,12,13,2,7,14, 0,  12,13,9,11,15,10,14,8, 7,2,5,3,0,1,6,4
mpair_diag 6,5,9,0,11,15,8,1,       9,14,11,5,8,12,15,1, 13,3,0,10,2,6,4,7
mpair_col  10,7,12,9,14,3,13,15, 0, 11,15,5,0,1,9,8,6, 14,10,2,12,3,4,7,13
.if \to_out
scalar_store_state 1, 256
.else
scalar_store_state 0, 128
.endif
ldr x26, [sp, #224]
.if \sc_mode == 1
ldr x0, [sp, #248]
add x26, x26, #2, lsl #12
add x26, x26, #1024
add x26, x26, x0
.else
add x26, x26, #\pb_off
.endif
scalar_load_state \init_iv, 160, \fl_imm
mpair_diag 4,0,11,2,5,8,1,6,        0,1,2,3,4,5,6,7, 8,9,10,11,12,13,14,15
mpair_col  12,13,9,11,15,10,14,8, 0, 2,6,3,10,7,0,4,13, 1,11,12,5,9,14,15,8
mpair_diag 7,2,5,3,0,1,6,4,         3,4,10,12,13,2,7,14, 6,5,9,0,11,15,8,1
mpair_col  9,14,11,5,8,12,15,1, 0,  10,7,12,9,14,3,13,15, 4,0,11,2,5,8,1,6
mpair_diag 13,3,0,10,2,6,4,7,       12,13,9,11,15,10,14,8, 7,2,5,3,0,1,6,4
mpair_col  11,15,5,0,1,9,8,6,   0,  9,14,11,5,8,12,15,1, 13,3,0,10,2,6,4,7
mpair_diag 14,10,2,12,3,4,7,13,     11,15,5,0,1,9,8,6, 14,10,2,12,3,4,7,13
.if \to_out
scalar_store_state 1, 288
.else
scalar_store_state 0, 160
.endif
eor.16b v16, v16, v24
eor.16b v20, v20, v12
eor.16b v17, v17, v25
eor.16b v21, v21, v13
eor.16b v18, v18, v26
eor.16b v22, v22, v14
eor.16b v19, v19, v27
eor.16b v23, v23, v15
ldp q12, q13, [sp, #0]
ldp q14, q15, [sp, #32]
eor.16b v0, v0, v8
eor.16b v4, v4, v12
eor.16b v1, v1, v9
eor.16b v5, v5, v13
eor.16b v2, v2, v10
eor.16b v6, v6, v14
eor.16b v3, v3, v11
eor.16b v7, v7, v15
.endm
.macro merkle_prologue
sub sp, sp, #1056
stp d8,  d9,  [sp, #256]
stp d10, d11, [sp, #272]
stp d12, d13, [sp, #288]
stp d14, d15, [sp, #304]
stp x19, x20, [sp, #320]
stp x21, x22, [sp, #336]
stp x23, x24, [sp, #352]
stp x25, x26, [sp, #368]
stp x27, x28, [sp, #384]
stp x29, x30, [sp, #400]
stp x0, x1, [sp, #224]
str w4, [sp, #240]
mov x28, x2
ldr q30, [x3]
add x24, sp, #544
add x25, sp, #800
mov32 w8, 0x6A09E667
dup.4s v0, w8
mov32 w8, 0xBB67AE85
dup.4s v1, w8
mov32 w8, 0x3C6EF372
dup.4s v2, w8
mov32 w8, 0xA54FF53A
dup.4s v3, w8
mov32 w8, 0x510E527F
dup.4s v4, w8
mov32 w8, 0x9B05688C
dup.4s v5, w8
mov32 w8, 0x1F83D9AB
dup.4s v6, w8
mov32 w8, 0x5BE0CD19
dup.4s v7, w8
stp q0, q1, [sp, #416]
stp q2, q3, [sp, #448]
stp q4, q5, [sp, #480]
stp q6, q7, [sp, #512]
.endm
.macro merkle_epilogue
ldp d8,  d9,  [sp, #256]
ldp d10, d11, [sp, #272]
ldp d12, d13, [sp, #288]
ldp d14, d15, [sp, #304]
ldp x19, x20, [sp, #320]
ldp x21, x22, [sp, #336]
ldp x23, x24, [sp, #352]
ldp x25, x26, [sp, #368]
ldp x27, x28, [sp, #384]
ldp x29, x30, [sp, #400]
add sp, sp, #1056
.endm
.globl _flock_b3_leaf128_8n2s
.p2align 4
_flock_b3_leaf128_8n2s:
cbz x2, 9f
merkle_prologue
.p2align 4
1:
ldr x26, [sp, #224]
b3_transpose4 x26, x24, 128, 0
add x26, x26, #512
b3_transpose4 x26, x25, 128, 0
b3_compress_8n2s 1, 1, 0, 0, 1024, 1152
ldr x26, [sp, #224]
b3_transpose4 x26, x24, 128, 64
add x26, x26, #512
b3_transpose4 x26, x25, 128, 64
b3_compress_8n2s 0, 2, 1, 0, 1088, 1216
ldr x26, [sp, #232]
b3_store_cv4 0,1,2,3, 4,5,6,7, x26, 0
b3_store_cv4 16,17,18,19, 20,21,22,23, x26, 128
ldp x0, x1, [sp, #224]
add x0, x0, #1280
add x1, x1, #320
stp x0, x1, [sp, #224]
subs x28, x28, #1
b.ne 1b
merkle_epilogue
9:
ret
.globl _flock_b3_block64_8n2s
.p2align 4
_flock_b3_block64_8n2s:
cbz x2, 9f
merkle_prologue
.p2align 4
1:
ldr x26, [sp, #224]
b3_transpose4 x26, x24, 64, 0
add x26, x26, #256
b3_transpose4 x26, x25, 64, 0
b3_compress_8n2s 1, -1, 1, 0, 512, 576
ldr x26, [sp, #232]
b3_store_cv4 0,1,2,3, 4,5,6,7, x26, 0
b3_store_cv4 16,17,18,19, 20,21,22,23, x26, 128
ldp x0, x1, [sp, #224]
add x0, x0, #640
add x1, x1, #320
stp x0, x1, [sp, #224]
subs x28, x28, #1
b.ne 1b
merkle_epilogue
9:
ret
.globl _flock_b3_leaf1024_8n2s
.p2align 4
_flock_b3_leaf1024_8n2s:
cbz x2, 9f
merkle_prologue
.p2align 4
1:
ldp q0, q1, [sp, #416]
ldp q2, q3, [sp, #448]
ldp q4, q5, [sp, #480]
ldp q6, q7, [sp, #512]
mov.16b v16, v0
mov.16b v17, v1
mov.16b v18, v2
mov.16b v19, v3
mov.16b v20, v4
mov.16b v21, v5
mov.16b v22, v6
mov.16b v23, v7
mov32 w8,  0x6A09E667
mov32 w9,  0xBB67AE85
mov32 w10, 0x3C6EF372
mov32 w11, 0xA54FF53A
mov32 w12, 0x510E527F
mov32 w13, 0x9B05688C
mov32 w14, 0x1F83D9AB
mov32 w15, 0x5BE0CD19
stp w8,  w9,  [sp, #128]
stp w10, w11, [sp, #136]
stp w12, w13, [sp, #144]
stp w14, w15, [sp, #152]
stp w8,  w9,  [sp, #160]
stp w10, w11, [sp, #168]
stp w12, w13, [sp, #176]
stp w14, w15, [sp, #184]
mov x0, #0
str x0, [sp, #248]
.p2align 4
2:
ldr x0, [sp, #248]
cmp x0, #0
cset w1, eq
cmp x0, #960
mov w2, #2
csel w1, w2, w1, eq
str w1, [sp, #240]
ldr x26, [sp, #224]
add x26, x26, x0
b3_transpose4 x26, x24, 1024, 0
add x26, x26, #1, lsl #12
b3_transpose4 x26, x25, 1024, 0
b3_compress_8n2s 0, -1, 0, 1, 0, 0
ldr x0, [sp, #248]
add x0, x0, #64
str x0, [sp, #248]
cmp x0, #1024
b.ne 2b
ldr x26, [sp, #232]
b3_store_cv4 0,1,2,3, 4,5,6,7, x26, 0
b3_store_cv4 16,17,18,19, 20,21,22,23, x26, 128
ldp q8, q9, [sp, #128]
stp q8, q9, [x26, #256]
ldp q8, q9, [sp, #160]
stp q8, q9, [x26, #288]
ldp x0, x1, [sp, #224]
add x0, x0, #2, lsl #12
add x0, x0, #2048
add x1, x1, #320
stp x0, x1, [sp, #224]
subs x28, x28, #1
b.ne 1b
merkle_epilogue
9:
ret
.macro pow_load_m qreg, mi, noff
.if \mi < 8
ldr \qreg, [x25, #(112 + \mi * 16)]
.elseif \mi == 8
ldr \qreg, [sp, #\noff]
.endif
.endm
.macro pow_add_m vdst, qreg, mi
.if \mi <= 8
add.4s v\vdst, v\vdst, v\qreg
.endif
.endm
.macro pstep_raw a0,a1,a2,a3, b0,b1,b2,b3, c0,c1,c2,c3, d0,d1,d2,d3, noff, nx0,ny0,nx1,ny1,nx2,ny2,nx3,ny3, sa0,sa1,sa2,sa3, xa0,xa1,xa2,xa3, sb0,sb1,sb2,sb3, sc0,sc1,sc2,sc3, sd0,sd1,sd2,sd3, sx0,sy0,sx1,sy1,sx2,sy2,sx3,sy3
pow_load_m q28, \nx0, \noff
add_ps \sa0, \xa0, \sb0, \sx0
pow_load_m q29, \nx1, \noff
add_ps \sa1, \xa1, \sb1, \sx1
pow_load_m q31, \nx2, \noff
add_ps \sa2, \xa2, \sb2, \sx2
add.4s v\a0, v\a0, v\b0
add_ps \sa3, \xa3, \sb3, \sx3
add.4s v\a1, v\a1, v\b1
eor \sd0, \sd0, \sa0
add.4s v\a2, v\a2, v\b2
eor \sd1, \sd1, \sa1
add.4s v\a3, v\a3, v\b3
eor \sd2, \sd2, \sa2
pow_add_m \a0, 28, \nx0
eor \sd3, \sd3, \sa3
pow_add_m \a1, 29, \nx1
ror \sd0, \sd0, #16
pow_add_m \a2, 31, \nx2
ror \sd1, \sd1, #16
pow_load_m q28, \nx3, \noff
ror \sd2, \sd2, #16
pow_add_m \a3, 28, \nx3
ror \sd3, \sd3, #16
eor.16b v\d0, v\d0, v\a0
add \sc0, \sc0, \sd0
eor.16b v\d1, v\d1, v\a1
add \sc1, \sc1, \sd1
eor.16b v\d2, v\d2, v\a2
add \sc2, \sc2, \sd2
eor.16b v\d3, v\d3, v\a3
add \sc3, \sc3, \sd3
rev32.8h v\d0, v\d0
eor \sb0, \sb0, \sc0
rev32.8h v\d1, v\d1
eor \sb1, \sb1, \sc1
rev32.8h v\d2, v\d2
eor \sb2, \sb2, \sc2
rev32.8h v\d3, v\d3
eor \sb3, \sb3, \sc3
add.4s v\c0, v\c0, v\d0
ror \sb0, \sb0, #12
add.4s v\c1, v\c1, v\d1
ror \sb1, \sb1, #12
add.4s v\c2, v\c2, v\d2
ror \sb2, \sb2, #12
add.4s v\c3, v\c3, v\d3
ror \sb3, \sb3, #12
eor.16b v\b0, v\b0, v\c0
add_ps \sa0, \xa0, \sb0, \sy0
eor.16b v\b1, v\b1, v\c1
add_ps \sa1, \xa1, \sb1, \sy1
eor.16b v\b2, v\b2, v\c2
add_ps \sa2, \xa2, \sb2, \sy2
eor.16b v\b3, v\b3, v\c3
add_ps \sa3, \xa3, \sb3, \sy3
shl.4s v28, v\b0, #20
eor \sd0, \sd0, \sa0
shl.4s v29, v\b1, #20
eor \sd1, \sd1, \sa1
shl.4s v31, v\b2, #20
eor \sd2, \sd2, \sa2
sri.4s v28, v\b0, #12
eor \sd3, \sd3, \sa3
shl.4s v\b0, v\b3, #20
ror \sd0, \sd0, #8
sri.4s v29, v\b1, #12
ror \sd1, \sd1, #8
sri.4s v31, v\b2, #12
ror \sd2, \sd2, #8
sri.4s v\b0, v\b3, #12
ror \sd3, \sd3, #8
pow_load_m q\b1, \ny0, \noff
add \sc0, \sc0, \sd0
pow_load_m q\b2, \ny1, \noff
add \sc1, \sc1, \sd1
pow_load_m q\b3, \ny2, \noff
add \sc2, \sc2, \sd2
add.4s v\a0, v\a0, v28
add \sc3, \sc3, \sd3
add.4s v\a1, v\a1, v29
eor \sb0, \sb0, \sc0
add.4s v\a2, v\a2, v31
eor \sb1, \sb1, \sc1
add.4s v\a3, v\a3, v\b0
eor \sb2, \sb2, \sc2
pow_add_m \a0, \b1, \ny0
eor \sb3, \sb3, \sc3
pow_add_m \a1, \b2, \ny1
ror \sb0, \sb0, #7
pow_add_m \a2, \b3, \ny2
ror \sb1, \sb1, #7
pow_load_m q\b1, \ny3, \noff
ror \sb2, \sb2, #7
pow_add_m \a3, \b1, \ny3
ror \sb3, \sb3, #7
eor.16b v\d0, v\d0, v\a0
eor.16b v\d1, v\d1, v\a1
eor.16b v\d2, v\d2, v\a2
eor.16b v\d3, v\d3, v\a3
tbl.16b v\d0, {v\d0}, v30
tbl.16b v\d1, {v\d1}, v30
tbl.16b v\d2, {v\d2}, v30
tbl.16b v\d3, {v\d3}, v30
add.4s v\c0, v\c0, v\d0
add.4s v\c1, v\c1, v\d1
add.4s v\c2, v\c2, v\d2
add.4s v\c3, v\c3, v\d3
eor.16b v28, v28, v\c0
eor.16b v29, v29, v\c1
eor.16b v31, v31, v\c2
eor.16b v\b0, v\b0, v\c3
shl.4s v\b1, v29, #25
shl.4s v\b2, v31, #25
shl.4s v\b3, v\b0, #25
sri.4s v\b3, v\b0, #7
shl.4s v\b0, v28, #25
sri.4s v\b1, v29, #7
sri.4s v\b2, v31, #7
sri.4s v\b0, v28, #7
.endm
.macro pow_s_init lane_off
add w24, w4, #\lane_off
ldp w8,  w9,  [x25, #0]
ldp w10, w11, [x25, #8]
ldp w12, w13, [x25, #16]
ldp w14, w15, [x25, #24]
ldp w16, w17, [x25, #32]
ldp w19, w20, [x25, #40]
ldp w21, w22, [x25, #48]
ldp w23, w27, [x25, #56]
add w8, w26, w24
eor w27, w27, w8
ror w27, w27, #16
add w19, w19, w27
eor w13, w13, w19
ror w13, w13, #12
add w8, w8, w13
eor w27, w27, w8
ror w27, w27, #8
add w19, w19, w27
eor w13, w13, w19
ror w13, w13, #7
.endm
.macro pow_s_r7_trunc dst_w
add w8, w8, w13
add w10, w10, w15
add x10, x10, x1, lsr #32
eor w27, w27, w8
eor w22, w22, w10
ror w27, w27, #16
ror w22, w22, #16
add w19, w19, w27
add w16, w16, w22
eor w13, w13, w19
eor w15, w15, w16
ror w13, w13, #12
ror w15, w15, #12
add w8, w8, w13
add w10, w10, w15
add w10, w10, w2
eor w22, w22, w10
ror w22, w22, #8
add w16, w16, w22
eor \dst_w, w8, w16
and \dst_w, \dst_w, w5
.endm
.macro pow_n_r7_trunc a0,b0,c0,d0, a2,b2,c2,d2
ldr q28, [x25, #(112 + 3 * 16)]
ldr q31, [x25, #(112 + 4 * 16)]
add.4s v\a0, v\a0, v\b0
add.4s v\a2, v\a2, v\b2
add.4s v\a2, v\a2, v28
eor.16b v\d0, v\d0, v\a0
eor.16b v\d2, v\d2, v\a2
rev32.8h v\d0, v\d0
rev32.8h v\d2, v\d2
add.4s v\c0, v\c0, v\d0
add.4s v\c2, v\c2, v\d2
eor.16b v\b0, v\b0, v\c0
eor.16b v\b2, v\b2, v\c2
shl.4s v28, v\b0, #20
shl.4s v29, v\b2, #20
sri.4s v28, v\b0, #12
sri.4s v29, v\b2, #12
add.4s v\a0, v\a0, v28
add.4s v\a2, v\a2, v29
add.4s v\a2, v\a2, v31
eor.16b v\d2, v\d2, v\a2
tbl.16b v\d2, {v\d2}, v30
add.4s v\c2, v\c2, v\d2
eor.16b v\a0, v\a0, v\c2
.endm
.macro ppair_col first_step, nx0,ny0,nx1,ny1,nx2,ny2,nx3,ny3, sc0,sc1,sc2,sc3,sc4,sc5,sc6,sc7, sd0,sd1,sd2,sd3,sd4,sd5,sd6,sd7
.if \first_step == 0
swap_to_v0
.endif
pstep_raw 0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15, 128, \nx0,\ny0,\nx1,\ny1,\nx2,\ny2,\nx3,\ny3, w8,w9,w10,w11, x8,x9,x10,x11, w12,w13,w14,w15, w16,w17,w19,w20, w21,w22,w23,w27, \sc0,\sc1,\sc2,\sc3,\sc4,\sc5,\sc6,\sc7
swap_to_v1
pstep_raw 16,17,18,19, 20,21,22,23, 24,25,26,27, 12,13,14,15, 144, \nx0,\ny0,\nx1,\ny1,\nx2,\ny2,\nx3,\ny3, w8,w9,w10,w11, x8,x9,x10,x11, w13,w14,w15,w12, w19,w20,w16,w17, w27,w21,w22,w23, \sd0,\sd1,\sd2,\sd3,\sd4,\sd5,\sd6,\sd7
.endm
.macro ppair_diag nx0,ny0,nx1,ny1,nx2,ny2,nx3,ny3, sc0,sc1,sc2,sc3,sc4,sc5,sc6,sc7, sd0,sd1,sd2,sd3,sd4,sd5,sd6,sd7
swap_to_v0
pstep_raw 0,1,2,3, 5,6,7,4, 10,11,8,9, 15,12,13,14, 128, \nx0,\ny0,\nx1,\ny1,\nx2,\ny2,\nx3,\ny3, w8,w9,w10,w11, x8,x9,x10,x11, w12,w13,w14,w15, w16,w17,w19,w20, w21,w22,w23,w27, \sc0,\sc1,\sc2,\sc3,\sc4,\sc5,\sc6,\sc7
swap_to_v1
pstep_raw 16,17,18,19, 21,22,23,20, 26,27,24,25, 15,12,13,14, 144, \nx0,\ny0,\nx1,\ny1,\nx2,\ny2,\nx3,\ny3, w8,w9,w10,w11, x8,x9,x10,x11, w13,w14,w15,w12, w19,w20,w16,w17, w27,w21,w22,w23, \sd0,\sd1,\sd2,\sd3,\sd4,\sd5,\sd6,\sd7
.endm
.globl _flock_b3_pow_8n2s_u32
.p2align 4
_flock_b3_pow_8n2s_u32:
cbz x2, 8f
sub sp, sp, #368
stp d8,  d9,  [sp, #208]
stp d10, d11, [sp, #224]
stp d12, d13, [sp, #240]
stp d14, d15, [sp, #256]
stp x19, x20, [sp, #272]
stp x21, x22, [sp, #288]
stp x23, x24, [sp, #304]
stp x25, x26, [sp, #320]
stp x27, x28, [sp, #336]
stp x29, x30, [sp, #352]
mov x25, x0
stp x3, x4, [sp, #176]
str x5, [sp, #192]
mov w4, w1
mov x6, x2
ldr w26, [x25, #96]
ldr w5,  [x25, #100]
ldr q30, [x25, #528]
mov w8, #10
dup.4s v0, w8
str q0, [sp, #160]
mov w8, w4
add w9, w4, #1
add w10, w4, #2
add w11, w4, #3
ins.s v0[0], w8
ins.s v0[1], w9
ins.s v0[2], w10
ins.s v0[3], w11
str q0, [sp, #128]
mov w8, #4
dup.4s v1, w8
add.4s v0, v0, v1
str q0, [sp, #144]
ldp x0, x1, [x25, #64]
ldp x2, x3, [x25, #80]
.p2align 4
1:
ldp q0,  q1,  [x25, #240]
ldp q2,  q3,  [x25, #272]
ldp q4,  q5,  [x25, #304]
ldp q6,  q7,  [x25, #336]
ldp q8,  q9,  [x25, #368]
ldp q10, q11, [x25, #400]
mov.16b v16, v0
mov.16b v17, v1
mov.16b v18, v2
mov.16b v19, v3
mov.16b v20, v4
mov.16b v21, v5
mov.16b v22, v6
mov.16b v23, v7
mov.16b v24, v8
mov.16b v25, v9
mov.16b v26, v10
mov.16b v27, v11
ldp q12, q13, [x25, #432]
ldp q14, q15, [x25, #464]
ldr q28, [x25, #496]
ldr q29, [sp, #128]
ldr q31, [sp, #144]
add.4s v0, v28, v29
add.4s v16, v28, v31
eor.16b v31, v15, v16
eor.16b v15, v15, v0
rev32.8h v15, v15
rev32.8h v31, v31
add.4s v10, v10, v15
add.4s v26, v26, v31
eor.16b v5, v5, v10
eor.16b v21, v21, v26
shl.4s v28, v5, #20
shl.4s v29, v21, #20
sri.4s v28, v5, #12
sri.4s v29, v21, #12
add.4s v0, v0, v28
add.4s v16, v16, v29
eor.16b v15, v15, v0
eor.16b v31, v31, v16
tbl.16b v15, {v15}, v30
tbl.16b v31, {v31}, v30
add.4s v10, v10, v15
add.4s v26, v26, v31
eor.16b v28, v28, v10
eor.16b v29, v29, v26
shl.4s v5, v28, #25
shl.4s v21, v29, #25
sri.4s v5, v28, #7
sri.4s v21, v29, #7
stp q12, q13, [sp, #64]
stp q14, q31, [sp, #96]
pow_s_init 8
ppair_col  1, 2,6,3,9,7,0,4,9,  2,6,3,9,7,0,4,9,  1,9,9,5,9,9,9,8
ppair_diag    1,9,9,5,9,9,9,8,  3,4,9,9,9,2,7,9,  6,5,9,0,9,9,8,1
ppair_col  0, 3,4,9,9,9,2,7,9,  9,7,9,9,9,3,9,9,  4,0,9,2,5,8,1,6
ppair_diag    6,5,9,0,9,9,8,1,  9,9,9,9,9,9,9,8,  7,2,5,3,0,1,6,4
ppair_col  0, 9,7,9,9,9,3,9,9,  9,9,9,5,8,9,9,1,  9,3,0,9,2,6,4,7
swap_to_v0
pstep_raw 0,1,2,3, 5,6,7,4, 10,11,8,9, 15,12,13,14, 128, 4,0,9,2,5,8,1,6, w8,w9,w10,w11, x8,x9,x10,x11, w12,w13,w14,w15, w16,w17,w19,w20, w21,w22,w23,w27, 9,9,5,0,1,9,8,6
pow_s_r7_trunc w7
pow_s_init 9
swap_to_v1
pstep_raw 16,17,18,19, 21,22,23,20, 26,27,24,25, 15,12,13,14, 144, 4,0,9,2,5,8,1,6, w8,w9,w10,w11, x8,x9,x10,x11, w12,w13,w14,w15, w16,w17,w19,w20, w21,w22,w23,w27, 2,6,3,9,7,0,4,9
swap_to_v0
pstep_raw 0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15, 128, 9,9,9,9,9,9,9,8, w8,w9,w10,w11, x8,x9,x10,x11, w13,w14,w15,w12, w19,w20,w16,w17, w27,w21,w22,w23, 1,9,9,5,9,9,9,8
swap_to_v1
pstep_raw 16,17,18,19, 20,21,22,23, 24,25,26,27, 12,13,14,15, 144, 9,9,9,9,9,9,9,8, w8,w9,w10,w11, x8,x9,x10,x11, w12,w13,w14,w15, w16,w17,w19,w20, w21,w22,w23,w27, 3,4,9,9,9,2,7,9
swap_to_v0
pstep_raw 0,1,2,3, 5,6,7,4, 10,11,8,9, 15,12,13,14, 128, 7,2,5,3,0,1,6,4, w8,w9,w10,w11, x8,x9,x10,x11, w13,w14,w15,w12, w19,w20,w16,w17, w27,w21,w22,w23, 6,5,9,0,9,9,8,1
swap_to_v1
pstep_raw 16,17,18,19, 21,22,23,20, 26,27,24,25, 15,12,13,14, 144, 7,2,5,3,0,1,6,4, w8,w9,w10,w11, x8,x9,x10,x11, w12,w13,w14,w15, w16,w17,w19,w20, w21,w22,w23,w27, 9,7,9,9,9,3,9,9
swap_to_v0
pstep_raw 0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15, 128, 9,9,9,5,8,9,9,1, w8,w9,w10,w11, x8,x9,x10,x11, w13,w14,w15,w12, w19,w20,w16,w17, w27,w21,w22,w23, 4,0,9,2,5,8,1,6
swap_to_v1
pstep_raw 16,17,18,19, 20,21,22,23, 24,25,26,27, 12,13,14,15, 144, 9,9,9,5,8,9,9,1, w8,w9,w10,w11, x8,x9,x10,x11, w12,w13,w14,w15, w16,w17,w19,w20, w21,w22,w23,w27, 9,9,9,9,9,9,9,8
swap_to_v0
pstep_raw 0,1,2,3, 5,6,7,4, 10,11,8,9, 15,12,13,14, 128, 9,3,0,9,2,6,4,7, w8,w9,w10,w11, x8,x9,x10,x11, w13,w14,w15,w12, w19,w20,w16,w17, w27,w21,w22,w23, 7,2,5,3,0,1,6,4
swap_to_v1
pstep_raw 16,17,18,19, 21,22,23,20, 26,27,24,25, 15,12,13,14, 144, 9,3,0,9,2,6,4,7, w8,w9,w10,w11, x8,x9,x10,x11, w12,w13,w14,w15, w16,w17,w19,w20, w21,w22,w23,w27, 9,9,9,5,8,9,9,1
swap_to_v0
pstep_raw 0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15, 128, 9,9,5,0,1,9,8,6, w8,w9,w10,w11, x8,x9,x10,x11, w13,w14,w15,w12, w19,w20,w16,w17, w27,w21,w22,w23, 9,3,0,9,2,6,4,7
swap_to_v1
pstep_raw 16,17,18,19, 20,21,22,23, 24,25,26,27, 12,13,14,15, 144, 9,9,5,0,1,9,8,6, w8,w9,w10,w11, x8,x9,x10,x11, w12,w13,w14,w15, w16,w17,w19,w20, w21,w22,w23,w27, 9,9,5,0,1,9,8,6
pow_n_r7_trunc 16,21,26,15, 18,23,24,13
pow_s_r7_trunc w28
ldp q12, q13, [sp, #0]
ldp q14, q15, [sp, #32]
pow_n_r7_trunc 0,5,10,15, 2,7,8,13
ldr q28, [x25, #512]
and.16b v0, v0, v28
and.16b v16, v16, v28
umin.4s v29, v0, v16
uminv.4s s29, v29
fmov w8, s29
cbz w8, 2f
cbz w7, 3f
cbz w28, 4f
ldp q28, q29, [sp, #128]
ldr q31, [sp, #160]
add.4s v28, v28, v31
add.4s v29, v29, v31
stp q28, q29, [sp, #128]
add w4, w4, #10
subs x6, x6, #1
b.eq 80f
ldr x8, [sp, #192]
tst x6, x8
b.ne 1b
ldr x8, [sp, #176]
cbz x8, 10f
ldr x9, [x8]
cmn x9, #1
b.ne 80f
10:
ldr x8, [sp, #184]
cbz x8, 1b
ldrb w9, [x8]
cbz w9, 1b
80:
mov x0, #-1
b 7f
2:
stp q0, q16, [sp, #0]
mov w8, #0
5:
ldr w9, [sp, w8, uxtw #2]
cbz w9, 6f
add w8, w8, #1
b 5b
6:
add w0, w4, w8
uxtw x0, w0
b 7f
3:
add w0, w4, #8
uxtw x0, w0
b 7f
4:
add w0, w4, #9
uxtw x0, w0
7:
ldp d8,  d9,  [sp, #208]
ldp d10, d11, [sp, #224]
ldp d12, d13, [sp, #240]
ldp d14, d15, [sp, #256]
ldp x19, x20, [sp, #272]
ldp x21, x22, [sp, #288]
ldp x23, x24, [sp, #304]
ldp x25, x26, [sp, #320]
ldp x27, x28, [sp, #336]
ldp x29, x30, [sp, #352]
add sp, sp, #368
ret
8:
mov x0, #-1
ret
