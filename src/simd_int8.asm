%include "octovec.inc"

section .rodata
align 32
sign_flip_128: times 32 db 0x80
ones_16:       times 16 dw 1

section .text
global octo_quantize_i8_avx2
global octo_dot_i8_avx2
global octo_batch_topk_i8_avx2

; -----------------------------------------------------------------------------
; float octo_quantize_i8_avx2(
;   const float* src [rdi],
;   size_t dim [rsi],          ; multiple of 32
;   int8_t* dst [rdx],
;   int32_t* out_sum [rcx]     ; precomputed sum(dst[i]) for uint8+128 correction
; )
; Quantizes float32 vector to int8 [-127..127], returns scale (max_abs / 127.0) in xmm0
; -----------------------------------------------------------------------------
octo_quantize_i8_avx2:
    push        rbx
    mov         rbx, rcx            ; out_sum ptr
    shl         rsi, 2              ; dim in bytes

    ; 1. Find max(|src[i]|) using AVX2
    vxorps      ymm0, ymm0, ymm0    ; max_abs accumulator
    mov         eax, 0x7fffffff
    vmovd       xmm4, eax
    vbroadcastss ymm4, xmm4         ; abs mask
    xor         rax, rax

.max_loop:
    cmp         rax, rsi
    jge         .max_reduce
    vmovups     ymm1, [rdi + rax]
    vandps      ymm1, ymm1, ymm4
    vmaxps      ymm0, ymm0, ymm1
    add         rax, 32
    jmp         .max_loop

.max_reduce:
    vextractf128 xmm1, ymm0, 1
    vmaxps      xmm0, xmm0, xmm1
    vpermilps   xmm1, xmm0, 0x4e
    vmaxps      xmm0, xmm0, xmm1
    vpermilps   xmm1, xmm0, 0xb1
    vmaxps      xmm0, xmm0, xmm1    ; xmm0 = max_abs

    ; Guard against zero vector
    mov         eax, 0x322bcc77     ; 1e-8f
    vmovd       xmm1, eax
    vmaxss      xmm0, xmm0, xmm1

    ; inv_scale = 127.0f / max_abs, out_scale = max_abs / 127.0f
    mov         eax, 0x427c0000     ; 63.0f
    vmovd       xmm2, eax
    vdivss      xmm3, xmm2, xmm0    ; inv_scale = 127.0 / max_abs
    vdivss      xmm5, xmm0, xmm2    ; out_scale = max_abs / 127.0
    vbroadcastss ymm3, xmm3

    ; 2. Quantize 32 floats -> 32 int8 per iteration & accumulate sum(int8)
    vpxor       ymm6, ymm6, ymm6    ; int32 sum accumulator
    vmovdqa     ymm7, [rel ones_16]
    xor         rax, rax            ; src byte offset
    xor         rcx, rcx            ; dst byte offset

.quant_loop:
    cmp         rax, rsi
    jge         .quant_done

    ; Load 4 x 8 floats = 32 floats (128 bytes)
    vmulps      ymm0, ymm3, [rdi + rax + 0]
    vmulps      ymm1, ymm3, [rdi + rax + 32]
    vmulps      ymm2, ymm3, [rdi + rax + 64]
    vmulps      ymm4, ymm3, [rdi + rax + 96]

    vcvtps2dq   ymm0, ymm0
    vcvtps2dq   ymm1, ymm1
    vcvtps2dq   ymm2, ymm2
    vcvtps2dq   ymm4, ymm4

    ; Pack int32 -> int16 (with AVX2 lane fix via vpermq)
    vpackssdw   ymm0, ymm0, ymm1
    vpermq      ymm0, ymm0, 0xd8
    vpackssdw   ymm2, ymm2, ymm4
    vpermq      ymm2, ymm2, 0xd8

    ; Pack int16 -> int8 (with AVX2 lane fix)
    vpacksswb   ymm0, ymm0, ymm2
    vpermq      ymm0, ymm0, 0xd8
    vmovdqu     [rdx + rcx], ymm0

    ; Accumulate sum of signed bytes: sign_extend_i8_to_i16 -> vpmaddwd with 1s
    vextracti128 xmm1, ymm0, 1
    vpmovsxbw   ymm2, xmm0
    vpmovsxbw   ymm4, xmm1
    vpmaddwd    ymm2, ymm2, ymm7
    vpmaddwd    ymm4, ymm4, ymm7
    vpaddd      ymm6, ymm6, ymm2
    vpaddd      ymm6, ymm6, ymm4

    add         rax, 128
    add         rcx, 32
    jmp         .quant_loop

.quant_done:
    ; Horizontal sum of ymm6 -> int32
    vextracti128 xmm1, ymm6, 1
    vpaddd      xmm6, xmm6, xmm1
    vphaddd     xmm6, xmm6, xmm6
    vphaddd     xmm6, xmm6, xmm6
    vmovd       [rbx], xmm6

    vmovaps     xmm0, xmm5          ; return out_scale
    pop         rbx
    vzeroupper
    ret

; -----------------------------------------------------------------------------
; int32_t octo_dot_i8_avx2(
;   const uint8_t* q_u8 [rdi],     ; query shifted by +128 (q_i8 ^ 0x80)
;   const int8_t* v_i8 [rsi],
;   size_t dim [rdx],              ; multiple of 32
;   int32_t v_sum [rcx]            ; precomputed sum(v_i8)
; )
; Returns exact dot(q_i8, v_i8) = dot(q_u8, v_i8) - 128 * v_sum in eax
; -----------------------------------------------------------------------------
octo_dot_i8_avx2:
    vpxor       ymm0, ymm0, ymm0
    vmovdqa     ymm3, [rel ones_16]
    xor         rax, rax

.dot_loop:
    cmp         rax, rdx
    jge         .dot_reduce

    vmovdqu     ymm1, [rdi + rax]   ; uint8 query (+128)
    vmovdqu     ymm2, [rsi + rax]   ; int8 vector
    vpmaddubsw  ymm1, ymm1, ymm2    ; u8 * s8 -> 16 x int16 pairs
    vpmaddwd    ymm1, ymm1, ymm3    ; -> 8 x int32 sums
    vpaddd      ymm0, ymm0, ymm1

    add         rax, 32
    jmp         .dot_loop

.dot_reduce:
    vextracti128 xmm1, ymm0, 1
    vpaddd      xmm0, xmm0, xmm1
    vphaddd     xmm0, xmm0, xmm0
    vphaddd     xmm0, xmm0, xmm0
    vmovd       eax, xmm0

    shl         ecx, 6              ; 64 * v_sum
    sub         eax, ecx            ; exact signed int8 dot product!
    vzeroupper
    ret

; -----------------------------------------------------------------------------
; size_t octo_batch_topk_i8_avx2(
;   const uint8_t* q_u8 [rdi],
;   const int8_t* matrix_i8 [rsi],
;   const int32_t* v_sums [rdx],
;   const float* v_scales [rcx],
;   const int32_t* cand_ids [r8],
;   size_t count [r9],
;   size_t dim [rbp+16],
;   size_t k [rbp+24],
;   int32_t* top_ids [rbp+32],
;   float* top_scores [rbp+40]
; )
; -----------------------------------------------------------------------------
octo_batch_topk_i8_avx2:
    push        rbp
    mov         rbp, rsp
    push        rbx
    push        r12
    push        r13
    push        r14
    push        r15

    mov         r12, r8             ; cand_ids
    mov         r13, r9             ; count
    mov         r14, [rbp + 16]     ; dim (bytes)
    mov         r15, [rbp + 24]     ; k
    mov         r8,  [rbp + 32]     ; top_ids out
    mov         r9,  [rbp + 40]     ; top_scores out

    cmp         r15, r13
    cmova       r15, r13
    test        r15, r15
    jz          .i8_empty

    mov         eax, 0xff800000
    xor         rbx, rbx
.i8_init:
    cmp         rbx, r15
    jge         .i8_scan
    mov         dword [r8 + rbx*4], -1
    mov         dword [r9 + rbx*4], eax
    inc         rbx
    jmp         .i8_init

.i8_scan:
    vmovdqa     ymm4, [rel ones_16]
    xor         rbx, rbx            ; i = 0

.i8_cand:
    cmp         rbx, r13
    jge         .i8_done

    movsxd      r10, dword [r12 + rbx*4] ; cand_id
    mov         rax, r10
    imul        rax, r14
    lea         r11, [rsi + rax]    ; &matrix_i8[cand_id]

    vpxor       ymm0, ymm0, ymm0
    xor         rax, rax

.i8_dot:
    cmp         rax, r14
    jge         .i8_dot_done
    vmovdqu     ymm1, [rdi + rax]
    vmovdqu     ymm2, [r11 + rax]
    vpmaddubsw  ymm1, ymm1, ymm2
    vpmaddwd    ymm1, ymm1, ymm4
    vpaddd      ymm0, ymm0, ymm1
    add         rax, 32
    jmp         .i8_dot

.i8_dot_done:
    vextracti128 xmm1, ymm0, 1
    vpaddd      xmm0, xmm0, xmm1
    vphaddd     xmm0, xmm0, xmm0
    vphaddd     xmm0, xmm0, xmm0
    vmovd       eax, xmm0

    mov         r11d, [rdx + r10*4] ; v_sums[cand_id]
    shl         r11d, 6
    sub         eax, r11d           ; raw int32 dot product

    vcvtsi2ss   xmm0, xmm0, eax
    vmulss      xmm0, xmm0, [rcx + r10*4] ; scale by v_scales[cand_id]

    vucomiss    xmm0, [r9 + r15*4 - 4]
    jbe         .i8_next

    ; Dedup check
    push        rcx
    xor         rcx, rcx
.i8_dedup:
    cmp         rcx, r15
    jge         .i8_ins_start
    cmp         r10d, [r8 + rcx*4]
    je          .i8_dup_pop
    inc         rcx
    jmp         .i8_dedup

.i8_dup_pop:
    pop         rcx
    jmp         .i8_next

.i8_ins_start:
    pop         rcx
    mov         rax, r15
    dec         rax
.i8_shift:
    test        rax, rax
    jz          .i8_place
    vmovss      xmm2, [r9 + rax*4 - 4]
    vucomiss    xmm0, xmm2
    jbe         .i8_place
    movss       [r9 + rax*4], xmm2
    mov         r11d, [r8 + rax*4 - 4]
    mov         [r8 + rax*4], r11d
    dec         rax
    jmp         .i8_shift

.i8_place:
    vmovss      [r9 + rax*4], xmm0
    mov         [r8 + rax*4], r10d

.i8_next:
    inc         rbx
    jmp         .i8_cand

.i8_done:
    mov         rax, r15
    jmp         .i8_exit

.i8_empty:
    xor         rax, rax

.i8_exit:
    pop         r15
    pop         r14
    pop         r13
    pop         r12
    pop         rbx
    pop         rbp
    vzeroupper
    ret
