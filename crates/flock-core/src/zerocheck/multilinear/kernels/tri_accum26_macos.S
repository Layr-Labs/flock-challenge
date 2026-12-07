// Hand-scheduled zero-spill, zero-mov.16b Apple Silicon ARM64 assembly for
// tri_tile_accum_26_kara (pairs = gn >> 1, 1 <= pairs <= 8).
// TriNeon #[repr(C)] layout: { ll: +0, hh: +16, cross: +32 }, stride = 48 (0x30).
// Rules: 1 instruction per line (NO ';' on instruction lines on Darwin), NO x18.

.section __TEXT,__text,regular,pure_instructions
.arch armv8.2-a+crypto+sha3

.macro TA26_FPM_LO dst, a, b, prev
    pmull \dst\().1q, \a\().1d, \b\().1d
    eor \dst\().16b, \dst\().16b, \prev\().16b
.endm

.macro TA26_FPM_HI dst, a, b, prev
    pmull2 \dst\().1q, \a\().2d, \b\().2d
    eor \dst\().16b, \dst\().16b, \prev\().16b
.endm

.macro TA26_FCROSS acc, tmp, a, b
    pmull \tmp\().1q, \a\().1d, \b\().1d
    eor \tmp\().16b, \tmp\().16b, \acc\().16b
    pmull2 \acc\().1q, \a\().2d, \b\().2d
    eor \acc\().16b, \acc\().16b, \tmp\().16b
.endm

.macro TA26_MIDPAIR dst, tmp, u, v
    uzp1 \dst\().2d, \u\().2d, \v\().2d
    uzp2 \tmp\().2d, \u\().2d, \v\().2d
    eor \dst\().16b, \dst\().16b, \tmp\().16b
.endm

// void _flock_tri_tile_accum_26_kara_pairs(
//     const uint64x2_t (*ta)[8],  // x0 (read-only)
//     const uint64x2_t (*tb)[8],  // x1 (read-only)
//     usize pairs,                // x2 (1..=8)
//     TriNeon *acc                // x3 (26 * 48 B)
// )
.private_extern _flock_tri_tile_accum_26_kara_pairs
.globl _flock_tri_tile_accum_26_kara_pairs
.p2align 4
_flock_tri_tile_accum_26_kara_pairs:
    sub sp, sp, #0x840
    stp d8,  d9,  [sp, #0x00]
    stp d10, d11, [sp, #0x10]
    stp d12, d13, [sp, #0x20]
    stp d14, d15, [sp, #0x30]

    // SUBPASS 1A: k=0 (elements [0..4]), slots 0,1,4,5,8,10,12,14 (ll, hh via ldp)
    ldp q0,  q1,  [x3, #0x000]
    ldp q2,  q3,  [x3, #0x030]
    ldp q4,  q5,  [x3, #0x0c0]
    ldp q6,  q7,  [x3, #0x0f0]
    ldp q8,  q9,  [x3, #0x180]
    ldp q10, q11, [x3, #0x1e0]
    ldp q12, q13, [x3, #0x240]
    ldp q14, q15, [x3, #0x2a0]

    mov x4, x0
    mov x5, x1
    mov x8, x2
Lta26_1a:
    ldp q16, q17, [x4, #0x00]
    ldp q18, q19, [x4, #0x20]
    ldp q20, q21, [x5, #0x00]
    ldp q22, q23, [x5, #0x20]
    eor v24.16b, v16.16b, v18.16b
    eor v25.16b, v17.16b, v19.16b
    eor v26.16b, v20.16b, v22.16b
    eor v27.16b, v21.16b, v23.16b
    eor v28.16b, v16.16b, v17.16b
    eor v29.16b, v20.16b, v21.16b
    eor v30.16b, v18.16b, v19.16b
    eor v16.16b, v22.16b, v23.16b

    TA26_FPM_LO v31, v17, v21, v0
    TA26_FPM_HI v0,  v17, v21, v1
    TA26_FPM_LO v1,  v19, v23, v2
    TA26_FPM_HI v2,  v19, v23, v3
    TA26_FPM_LO v3,  v28, v29, v4
    TA26_FPM_HI v4,  v28, v29, v5
    TA26_FPM_LO v5,  v30, v16, v6
    TA26_FPM_HI v6,  v30, v16, v7
    TA26_FPM_LO v7,  v18, v22, v8
    TA26_FPM_HI v8,  v18, v22, v9
    TA26_FPM_LO v9,  v24, v26, v10
    TA26_FPM_HI v10, v24, v26, v11
    TA26_FPM_LO v11, v25, v27, v12
    TA26_FPM_HI v12, v25, v27, v13
    eor v28.16b, v24.16b, v25.16b
    eor v29.16b, v26.16b, v27.16b
    TA26_FPM_LO v13, v28, v29, v14
    TA26_FPM_HI v14, v28, v29, v15

    ldp q16, q17, [x4, #0x80]
    ldp q18, q19, [x4, #0xa0]
    ldp q20, q21, [x5, #0x80]
    ldp q22, q23, [x5, #0xa0]
    eor v24.16b, v16.16b, v18.16b
    eor v25.16b, v17.16b, v19.16b
    eor v26.16b, v20.16b, v22.16b
    eor v27.16b, v21.16b, v23.16b
    eor v28.16b, v24.16b, v25.16b
    eor v29.16b, v26.16b, v27.16b

    TA26_FPM_HI v15, v28, v29, v14
    TA26_FPM_LO v14, v28, v29, v13
    TA26_FPM_HI v13, v25, v27, v12
    TA26_FPM_LO v12, v25, v27, v11
    TA26_FPM_HI v11, v24, v26, v10
    TA26_FPM_LO v10, v24, v26, v9
    TA26_FPM_HI v9,  v18, v22, v8
    TA26_FPM_LO v8,  v18, v22, v7
    eor v28.16b, v18.16b, v19.16b
    eor v29.16b, v22.16b, v23.16b
    TA26_FPM_HI v7,  v28, v29, v6
    TA26_FPM_LO v6,  v28, v29, v5
    eor v28.16b, v16.16b, v17.16b
    eor v29.16b, v20.16b, v21.16b
    TA26_FPM_HI v5,  v28, v29, v4
    TA26_FPM_LO v4,  v28, v29, v3
    TA26_FPM_HI v3,  v19, v23, v2
    TA26_FPM_LO v2,  v19, v23, v1
    TA26_FPM_HI v1,  v17, v21, v0
    TA26_FPM_LO v0,  v17, v21, v31

    add x4, x4, #0x100
    add x5, x5, #0x100
    subs x8, x8, #1
    b.ne Lta26_1a

    stp q0,  q1,  [x3, #0x000]
    stp q2,  q3,  [x3, #0x030]
    stp q4,  q5,  [x3, #0x0c0]
    stp q6,  q7,  [x3, #0x0f0]
    stp q8,  q9,  [x3, #0x180]
    stp q10, q11, [x3, #0x1e0]
    stp q12, q13, [x3, #0x240]
    stp q14, q15, [x3, #0x2a0]

    // SUBPASS 1B: k=1 (elements [4..8]), slots 2,3,6,7,9,11,13,15 (ll, hh via ldp)
    ldp q0,  q1,  [x3, #0x060]
    ldp q2,  q3,  [x3, #0x090]
    ldp q4,  q5,  [x3, #0x120]
    ldp q6,  q7,  [x3, #0x150]
    ldp q8,  q9,  [x3, #0x1b0]
    ldp q10, q11, [x3, #0x210]
    ldp q12, q13, [x3, #0x270]
    ldp q14, q15, [x3, #0x2d0]

    add x4, x0, #0x40
    add x5, x1, #0x40
    mov x8, x2
Lta26_1b:
    ldp q16, q17, [x4, #0x00]
    ldp q18, q19, [x4, #0x20]
    ldp q20, q21, [x5, #0x00]
    ldp q22, q23, [x5, #0x20]
    eor v24.16b, v16.16b, v18.16b
    eor v25.16b, v17.16b, v19.16b
    eor v26.16b, v20.16b, v22.16b
    eor v27.16b, v21.16b, v23.16b
    eor v28.16b, v16.16b, v17.16b
    eor v29.16b, v20.16b, v21.16b
    eor v30.16b, v18.16b, v19.16b
    eor v16.16b, v22.16b, v23.16b

    TA26_FPM_LO v31, v17, v21, v0
    TA26_FPM_HI v0,  v17, v21, v1
    TA26_FPM_LO v1,  v19, v23, v2
    TA26_FPM_HI v2,  v19, v23, v3
    TA26_FPM_LO v3,  v28, v29, v4
    TA26_FPM_HI v4,  v28, v29, v5
    TA26_FPM_LO v5,  v30, v16, v6
    TA26_FPM_HI v6,  v30, v16, v7
    TA26_FPM_LO v7,  v18, v22, v8
    TA26_FPM_HI v8,  v18, v22, v9
    TA26_FPM_LO v9,  v24, v26, v10
    TA26_FPM_HI v10, v24, v26, v11
    TA26_FPM_LO v11, v25, v27, v12
    TA26_FPM_HI v12, v25, v27, v13
    eor v28.16b, v24.16b, v25.16b
    eor v29.16b, v26.16b, v27.16b
    TA26_FPM_LO v13, v28, v29, v14
    TA26_FPM_HI v14, v28, v29, v15

    ldp q16, q17, [x4, #0x80]
    ldp q18, q19, [x4, #0xa0]
    ldp q20, q21, [x5, #0x80]
    ldp q22, q23, [x5, #0xa0]
    eor v24.16b, v16.16b, v18.16b
    eor v25.16b, v17.16b, v19.16b
    eor v26.16b, v20.16b, v22.16b
    eor v27.16b, v21.16b, v23.16b
    eor v28.16b, v24.16b, v25.16b
    eor v29.16b, v26.16b, v27.16b

    TA26_FPM_HI v15, v28, v29, v14
    TA26_FPM_LO v14, v28, v29, v13
    TA26_FPM_HI v13, v25, v27, v12
    TA26_FPM_LO v12, v25, v27, v11
    TA26_FPM_HI v11, v24, v26, v10
    TA26_FPM_LO v10, v24, v26, v9
    TA26_FPM_HI v9,  v18, v22, v8
    TA26_FPM_LO v8,  v18, v22, v7
    eor v28.16b, v18.16b, v19.16b
    eor v29.16b, v22.16b, v23.16b
    TA26_FPM_HI v7,  v28, v29, v6
    TA26_FPM_LO v6,  v28, v29, v5
    eor v28.16b, v16.16b, v17.16b
    eor v29.16b, v20.16b, v21.16b
    TA26_FPM_HI v5,  v28, v29, v4
    TA26_FPM_LO v4,  v28, v29, v3
    TA26_FPM_HI v3,  v19, v23, v2
    TA26_FPM_LO v2,  v19, v23, v1
    TA26_FPM_HI v1,  v17, v21, v0
    TA26_FPM_LO v0,  v17, v21, v31

    add x4, x4, #0x100
    add x5, x5, #0x100
    subs x8, x8, #1
    b.ne Lta26_1b

    stp q0,  q1,  [x3, #0x060]
    stp q2,  q3,  [x3, #0x090]
    stp q4,  q5,  [x3, #0x120]
    stp q6,  q7,  [x3, #0x150]
    stp q8,  q9,  [x3, #0x1b0]
    stp q10, q11, [x3, #0x210]
    stp q12, q13, [x3, #0x270]
    stp q14, q15, [x3, #0x2d0]

    // SUBPASS 2: Pass 3+4 (slots 16,17,20,18,21,19,22,23,24,25), ll+hh via ldp (20 Q-regs)
    add x9, x3, #0x300
    ldp q0,  q1,  [x9, #0x000]
    ldp q2,  q3,  [x9, #0x030]
    ldp q4,  q5,  [x9, #0x0c0]
    ldp q6,  q7,  [x9, #0x060]
    ldp q8,  q9,  [x9, #0x0f0]
    ldp q10, q11, [x9, #0x090]
    ldp q12, q13, [x9, #0x120]
    ldp q14, q15, [x9, #0x150]
    ldp q16, q17, [x9, #0x180]
    ldp q18, q19, [x9, #0x1b0]

    mov x4, x0
    mov x5, x1
    mov x8, x2
Lta26_2:
    ldp q28, q29, [x4, #0x40]
    ldp q30, q27, [x5, #0x40]
    TA26_FPM_LO v31, v28, v30, v0
    TA26_FPM_HI v0,  v28, v30, v1

    ldp q20, q21, [x4, #0x00]
    ldp q24, q25, [x5, #0x00]
    eor v20.16b, v20.16b, v28.16b
    eor v21.16b, v21.16b, v29.16b
    eor v24.16b, v24.16b, v30.16b
    eor v25.16b, v25.16b, v27.16b
    TA26_FPM_LO v1,  v20, v24, v2
    TA26_FPM_HI v2,  v20, v24, v3
    TA26_FPM_LO v3,  v21, v25, v4
    TA26_FPM_HI v4,  v21, v25, v5

    ldp q22, q23, [x4, #0x20]
    ldp q28, q29, [x4, #0x60]
    ldp q26, q27, [x5, #0x20]
    eor v22.16b, v22.16b, v28.16b
    eor v23.16b, v23.16b, v29.16b
    ldp q28, q29, [x5, #0x60]
    eor v26.16b, v26.16b, v28.16b
    eor v27.16b, v27.16b, v29.16b
    TA26_FPM_LO v5,  v22, v26, v6
    TA26_FPM_HI v6,  v22, v26, v7
    TA26_FPM_LO v7,  v23, v27, v8
    TA26_FPM_HI v8,  v23, v27, v9

    eor v28.16b, v20.16b, v22.16b
    eor v29.16b, v24.16b, v26.16b
    TA26_FPM_LO v9,  v28, v29, v10
    TA26_FPM_HI v10, v28, v29, v11

    eor v28.16b, v21.16b, v23.16b
    eor v29.16b, v25.16b, v27.16b
    TA26_FPM_LO v11, v28, v29, v12
    TA26_FPM_HI v12, v28, v29, v13

    eor v20.16b, v20.16b, v21.16b
    eor v24.16b, v24.16b, v25.16b
    TA26_FPM_LO v13, v20, v24, v14
    TA26_FPM_HI v14, v20, v24, v15

    eor v22.16b, v22.16b, v23.16b
    eor v26.16b, v26.16b, v27.16b
    TA26_FPM_LO v15, v22, v26, v16
    TA26_FPM_HI v16, v22, v26, v17

    eor v20.16b, v20.16b, v22.16b
    eor v24.16b, v24.16b, v26.16b
    TA26_FPM_LO v17, v20, v24, v18
    TA26_FPM_HI v18, v20, v24, v19

    ldp q20, q21, [x4, #0x80]
    ldp q28, q29, [x4, #0xc0]
    eor v20.16b, v20.16b, v28.16b
    eor v21.16b, v21.16b, v29.16b
    ldp q22, q23, [x4, #0xa0]
    ldp q28, q29, [x4, #0xe0]
    eor v22.16b, v22.16b, v28.16b
    eor v23.16b, v23.16b, v29.16b
    ldp q24, q25, [x5, #0x80]
    ldp q28, q29, [x5, #0xc0]
    eor v24.16b, v24.16b, v28.16b
    eor v25.16b, v25.16b, v29.16b
    ldp q26, q27, [x5, #0xa0]
    ldp q28, q29, [x5, #0xe0]
    eor v26.16b, v26.16b, v28.16b
    eor v27.16b, v27.16b, v29.16b

    eor3 v28.16b, v20.16b, v21.16b, v22.16b
    eor3 v29.16b, v24.16b, v25.16b, v26.16b
    eor v28.16b, v28.16b, v23.16b
    eor v29.16b, v29.16b, v27.16b
    TA26_FPM_HI v19, v28, v29, v18
    TA26_FPM_LO v18, v28, v29, v17

    eor v28.16b, v22.16b, v23.16b
    eor v29.16b, v26.16b, v27.16b
    TA26_FPM_HI v17, v28, v29, v16
    TA26_FPM_LO v16, v28, v29, v15

    eor v28.16b, v20.16b, v21.16b
    eor v29.16b, v24.16b, v25.16b
    TA26_FPM_HI v15, v28, v29, v14
    TA26_FPM_LO v14, v28, v29, v13

    eor v28.16b, v21.16b, v23.16b
    eor v29.16b, v25.16b, v27.16b
    TA26_FPM_HI v13, v28, v29, v12
    TA26_FPM_LO v12, v28, v29, v11

    eor v28.16b, v20.16b, v22.16b
    eor v29.16b, v24.16b, v26.16b
    TA26_FPM_HI v11, v28, v29, v10
    TA26_FPM_LO v10, v28, v29, v9

    TA26_FPM_HI v9,  v23, v27, v8
    TA26_FPM_LO v8,  v23, v27, v7
    TA26_FPM_HI v7,  v22, v26, v6
    TA26_FPM_LO v6,  v22, v26, v5
    TA26_FPM_HI v5,  v21, v25, v4
    TA26_FPM_LO v4,  v21, v25, v3
    TA26_FPM_HI v3,  v20, v24, v2
    TA26_FPM_LO v2,  v20, v24, v1

    ldr q28, [x4, #0xc0]
    ldr q29, [x5, #0xc0]
    TA26_FPM_HI v1,  v28, v29, v0
    TA26_FPM_LO v0,  v28, v29, v31

    add x4, x4, #0x100
    add x5, x5, #0x100
    subs x8, x8, #1
    b.ne Lta26_2

    stp q0,  q1,  [x9, #0x000]
    stp q2,  q3,  [x9, #0x030]
    stp q4,  q5,  [x9, #0x0c0]
    stp q6,  q7,  [x9, #0x060]
    stp q8,  q9,  [x9, #0x0f0]
    stp q10, q11, [x9, #0x090]
    stp q12, q13, [x9, #0x120]
    stp q14, q15, [x9, #0x150]
    stp q16, q17, [x9, #0x180]
    stp q18, q19, [x9, #0x1b0]

    // SUBPASS 3A: k=0 cross=mm (offset +0x20 inside each TriNeon)
    ldr q0, [x3, #0x020]
    ldr q1, [x3, #0x050]
    ldr q2, [x3, #0x0e0]
    ldr q3, [x3, #0x110]
    ldr q4, [x3, #0x1a0]
    ldr q5, [x3, #0x200]
    ldr q6, [x3, #0x260]
    ldr q7, [x3, #0x2c0]

    mov x4, x0
    mov x5, x1
    add x6, sp, #0x40
    add x7, sp, #0x440
    mov x8, x2
Lta26_3a:
    ldp q16, q17, [x4, #0x00]
    ldp q18, q19, [x4, #0x80]
    TA26_MIDPAIR v20, v30, v16, v18
    TA26_MIDPAIR v21, v31, v17, v19
    ldp q16, q17, [x4, #0x20]
    ldp q18, q19, [x4, #0xa0]
    TA26_MIDPAIR v22, v30, v16, v18
    TA26_MIDPAIR v23, v31, v17, v19
    stp q20, q21, [x6, #0x00]
    stp q22, q23, [x6, #0x20]

    ldp q16, q17, [x5, #0x00]
    ldp q18, q19, [x5, #0x80]
    TA26_MIDPAIR v24, v30, v16, v18
    TA26_MIDPAIR v25, v31, v17, v19
    ldp q16, q17, [x5, #0x20]
    ldp q18, q19, [x5, #0xa0]
    TA26_MIDPAIR v26, v30, v16, v18
    TA26_MIDPAIR v27, v31, v17, v19
    stp q24, q25, [x7, #0x00]
    stp q26, q27, [x7, #0x20]

    TA26_FCROSS v0, v8,  v21, v25
    TA26_FCROSS v1, v9,  v23, v27
    eor v16.16b, v20.16b, v21.16b
    eor v17.16b, v24.16b, v25.16b
    TA26_FCROSS v2, v10, v16, v17
    eor v16.16b, v22.16b, v23.16b
    eor v17.16b, v26.16b, v27.16b
    TA26_FCROSS v3, v11, v16, v17
    TA26_FCROSS v4, v12, v22, v26
    eor v16.16b, v20.16b, v22.16b
    eor v17.16b, v24.16b, v26.16b
    eor v18.16b, v21.16b, v23.16b
    eor v19.16b, v25.16b, v27.16b
    TA26_FCROSS v5, v13, v16, v17
    TA26_FCROSS v6, v14, v18, v19
    eor v16.16b, v16.16b, v18.16b
    eor v17.16b, v17.16b, v19.16b
    TA26_FCROSS v7, v15, v16, v17

    add x4, x4, #0x100
    add x5, x5, #0x100
    add x6, x6, #0x80
    add x7, x7, #0x80
    subs x8, x8, #1
    b.ne Lta26_3a

    str q0, [x3, #0x020]
    str q1, [x3, #0x050]
    str q2, [x3, #0x0e0]
    str q3, [x3, #0x110]
    str q4, [x3, #0x1a0]
    str q5, [x3, #0x200]
    str q6, [x3, #0x260]
    str q7, [x3, #0x2c0]

    // SUBPASS 3B: k=1 cross=mm
    ldr q0, [x3, #0x080]
    ldr q1, [x3, #0x0b0]
    ldr q2, [x3, #0x140]
    ldr q3, [x3, #0x170]
    ldr q4, [x3, #0x1d0]
    ldr q5, [x3, #0x230]
    ldr q6, [x3, #0x290]
    ldr q7, [x3, #0x2f0]

    add x4, x0, #0x40
    add x5, x1, #0x40
    add x6, sp, #0x80
    add x7, sp, #0x480
    mov x8, x2
Lta26_3b:
    ldp q16, q17, [x4, #0x00]
    ldp q18, q19, [x4, #0x80]
    TA26_MIDPAIR v20, v30, v16, v18
    TA26_MIDPAIR v21, v31, v17, v19
    ldp q16, q17, [x4, #0x20]
    ldp q18, q19, [x4, #0xa0]
    TA26_MIDPAIR v22, v30, v16, v18
    TA26_MIDPAIR v23, v31, v17, v19
    stp q20, q21, [x6, #0x00]
    stp q22, q23, [x6, #0x20]

    ldp q16, q17, [x5, #0x00]
    ldp q18, q19, [x5, #0x80]
    TA26_MIDPAIR v24, v30, v16, v18
    TA26_MIDPAIR v25, v31, v17, v19
    ldp q16, q17, [x5, #0x20]
    ldp q18, q19, [x5, #0xa0]
    TA26_MIDPAIR v26, v30, v16, v18
    TA26_MIDPAIR v27, v31, v17, v19
    stp q24, q25, [x7, #0x00]
    stp q26, q27, [x7, #0x20]

    TA26_FCROSS v0, v8,  v21, v25
    TA26_FCROSS v1, v9,  v23, v27
    eor v16.16b, v20.16b, v21.16b
    eor v17.16b, v24.16b, v25.16b
    TA26_FCROSS v2, v10, v16, v17
    eor v16.16b, v22.16b, v23.16b
    eor v17.16b, v26.16b, v27.16b
    TA26_FCROSS v3, v11, v16, v17
    TA26_FCROSS v4, v12, v22, v26
    eor v16.16b, v20.16b, v22.16b
    eor v17.16b, v24.16b, v26.16b
    eor v18.16b, v21.16b, v23.16b
    eor v19.16b, v25.16b, v27.16b
    TA26_FCROSS v5, v13, v16, v17
    TA26_FCROSS v6, v14, v18, v19
    eor v16.16b, v16.16b, v18.16b
    eor v17.16b, v17.16b, v19.16b
    TA26_FCROSS v7, v15, v16, v17

    add x4, x4, #0x100
    add x5, x5, #0x100
    add x6, x6, #0x80
    add x7, x7, #0x80
    subs x8, x8, #1
    b.ne Lta26_3b

    str q0, [x3, #0x080]
    str q1, [x3, #0x0b0]
    str q2, [x3, #0x140]
    str q3, [x3, #0x170]
    str q4, [x3, #0x1d0]
    str q5, [x3, #0x230]
    str q6, [x3, #0x290]
    str q7, [x3, #0x2f0]

    // SUBPASS 3C: Pass 3+4 cross=mm (distinct scratch regs v10..v19)
    ldr q0, [x9, #0x020]
    ldr q1, [x9, #0x050]
    ldr q2, [x9, #0x0e0]
    ldr q3, [x9, #0x080]
    ldr q4, [x9, #0x110]
    ldr q5, [x9, #0x0b0]
    ldr q6, [x9, #0x140]
    ldr q7, [x9, #0x170]
    ldr q8, [x9, #0x1a0]
    ldr q9, [x9, #0x1d0]

    add x6, sp, #0x40
    add x7, sp, #0x440
    mov x8, x2
Lta26_3c:
    ldp q28, q29, [x6, #0x40]
    ldp q30, q27, [x7, #0x40]
    TA26_FCROSS v0, v10, v28, v30

    ldp q20, q21, [x6, #0x00]
    ldp q24, q25, [x7, #0x00]
    eor v20.16b, v20.16b, v28.16b
    eor v21.16b, v21.16b, v29.16b
    eor v24.16b, v24.16b, v30.16b
    eor v25.16b, v25.16b, v27.16b
    TA26_FCROSS v1, v11, v20, v24
    TA26_FCROSS v2, v12, v21, v25

    ldp q22, q23, [x6, #0x20]
    ldp q28, q29, [x6, #0x60]
    ldp q26, q27, [x7, #0x20]
    eor v22.16b, v22.16b, v28.16b
    eor v23.16b, v23.16b, v29.16b
    ldp q28, q29, [x7, #0x60]
    eor v26.16b, v26.16b, v28.16b
    eor v27.16b, v27.16b, v29.16b
    TA26_FCROSS v3, v13, v22, v26
    TA26_FCROSS v4, v14, v23, v27

    eor v28.16b, v20.16b, v22.16b
    eor v29.16b, v24.16b, v26.16b
    TA26_FCROSS v5, v15, v28, v29

    eor v28.16b, v21.16b, v23.16b
    eor v29.16b, v25.16b, v27.16b
    TA26_FCROSS v6, v16, v28, v29

    eor v20.16b, v20.16b, v21.16b
    eor v24.16b, v24.16b, v25.16b
    TA26_FCROSS v7, v17, v20, v24

    eor v22.16b, v22.16b, v23.16b
    eor v26.16b, v26.16b, v27.16b
    TA26_FCROSS v8, v18, v22, v26

    eor v20.16b, v20.16b, v22.16b
    eor v24.16b, v24.16b, v26.16b
    TA26_FCROSS v9, v19, v20, v24

    add x6, x6, #0x80
    add x7, x7, #0x80
    subs x8, x8, #1
    b.ne Lta26_3c

    str q0, [x9, #0x020]
    str q1, [x9, #0x050]
    str q2, [x9, #0x0e0]
    str q3, [x9, #0x080]
    str q4, [x9, #0x110]
    str q5, [x9, #0x0b0]
    str q6, [x9, #0x140]
    str q7, [x9, #0x170]
    str q8, [x9, #0x1a0]
    str q9, [x9, #0x1d0]

    ldp d8,  d9,  [sp, #0x00]
    ldp d10, d11, [sp, #0x10]
    ldp d12, d13, [sp, #0x20]
    ldp d14, d15, [sp, #0x30]
    add sp, sp, #0x840
    ret

.purgem TA26_FPM_LO
.purgem TA26_FPM_HI
.purgem TA26_FCROSS
.purgem TA26_MIDPAIR
