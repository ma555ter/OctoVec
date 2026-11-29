%include "octovec.inc"

section .text
global octo_dot_avx2
global octo_batch_dot_avx2
global octo_batch_topk_avx2

; -----------------------------------------------------------------------------
; float octo_dot_avx2(const float* a [rdi], const float* b [rsi], size_t dim [rdx])
; -----------------------------------------------------------------------------
octo_dot_avx2:
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    xor         rax, rax
    shl         rdx, 2

    mov         rcx, rdx
    and         rcx, -64

.loop64:
    cmp         rax, rcx
    jge         .tail32

    vmovups     ymm2, [rdi + rax]
    vmovups     ymm3, [rdi + rax + 32]
    vfmadd231ps ymm0, ymm2, [rsi + rax]
    vfmadd231ps ymm1, ymm3, [rsi + rax + 32]

    add         rax, 64
    jmp         .loop64

.tail32:
    cmp         rax, rdx
    jge         .reduce

    vmovups     ymm2, [rdi + rax]
    vfmadd231ps ymm0, ymm2, [rsi + rax]
    add         rax, 32

.reduce:
    vaddps      ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    vzeroupper
    ret

; -----------------------------------------------------------------------------
; void octo_batch_dot_avx2(...)
; -----------------------------------------------------------------------------
octo_batch_dot_avx2:
    push        rbx
    push        r12
    push        r13
    push        r14
    push        r15

    mov         r12, rdx
    mov         r13, rcx
    mov         r14, r8
    shl         r14, 2
    mov         r15, r9
    xor         rbx, rbx

.batch_loop:
    cmp         rbx, r13
    jge         .batch_done

    movsxd      rax, dword [r12 + rbx*4]
    imul        rax, r14
    lea         r10, [rsi + rax]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    xor         rax, rax
    mov         r11, r14
    and         r11, -64

.inner64:
    cmp         rax, r11
    jge         .inner_tail
    vmovups     ymm2, [rdi + rax]
    vmovups     ymm3, [rdi + rax + 32]
    vfmadd231ps ymm0, ymm2, [r10 + rax]
    vfmadd231ps ymm1, ymm3, [r10 + rax + 32]
    add         rax, 64
    jmp         .inner64

.inner_tail:
    cmp         rax, r14
    jge         .inner_reduce
    vmovups     ymm2, [rdi + rax]
    vfmadd231ps ymm0, ymm2, [r10 + rax]
    add         rax, 32

.inner_reduce:
    vaddps      ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    vmovss      [r15 + rbx*4], xmm0

    inc         rbx
    jmp         .batch_loop

.batch_done:
    pop         r15
    pop         r14
    pop         r13
    pop         r12
    pop         rbx
    vzeroupper
    ret

; -----------------------------------------------------------------------------
; size_t octo_batch_topk_avx2(
;   const float* query [rdi],
;   const float* matrix [rsi],
;   const int32_t* ids [rdx],
;   size_t count [rcx],
;   size_t dim [r8],
;   size_t k [r9],
;   int32_t* top_ids [rsp+8],
;   float* top_scores [rsp+16]
; )
; Computes AVX2 dot products and maintains sorted Top-K in-place in L1 cache.
; Returns actual number of returned items (min(count, k)) in rax.
; -----------------------------------------------------------------------------
octo_batch_topk_avx2:
    push        rbp
    mov         rbp, rsp
    push        rbx
    push        r12
    push        r13
    push        r14
    push        r15

    mov         r12, rdx            ; candidate ids
    mov         r13, rcx            ; candidate count
    mov         r14, r8             ; dim
    shl         r14, 2              ; dim in bytes
    mov         r15, r9             ; k
    mov         r8, [rbp + 16]      ; top_ids out
    mov         r9, [rbp + 24]      ; top_scores out

    ; Clamp k <= count
    cmp         r15, r13
    cmova       r15, r13
    test        r15, r15
    jz          .topk_empty

    ; Initialize top_scores with -infinity (0xff800000) and top_ids with -1
    mov         eax, 0xff800000
    xor         rcx, rcx
.init_topk:
    cmp         rcx, r15
    jge         .start_scan
    mov         dword [r8 + rcx*4], -1
    mov         dword [r9 + rcx*4], eax
    inc         rcx
    jmp         .init_topk

.start_scan:
    xor         rbx, rbx            ; candidate index i = 0

.cand_loop:
    cmp         rbx, r13
    jge         .topk_done

    movsxd      rdx, dword [r12 + rbx*4] ; cand_id
    mov         rax, rdx
    imul        rax, r14
    lea         r10, [rsi + rax]    ; &matrix[cand_id]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    xor         rax, rax
    mov         r11, r14
    and         r11, -64

.dot64:
    cmp         rax, r11
    jge         .dot_tail
    vmovups     ymm2, [rdi + rax]
    vmovups     ymm3, [rdi + rax + 32]
    vfmadd231ps ymm0, ymm2, [r10 + rax]
    vfmadd231ps ymm1, ymm3, [r10 + rax + 32]
    add         rax, 64
    jmp         .dot64

.dot_tail:
    cmp         rax, r14
    jge         .dot_reduce
    vmovups     ymm2, [rdi + rax]
    vfmadd231ps ymm0, ymm2, [r10 + rax]
    add         rax, 32

.dot_reduce:
    vaddps      ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0    ; xmm0 = score

    ; Check if score > top_scores[k - 1]
    vucomiss    xmm0, [r9 + r15*4 - 4]
    jbe         .next_cand

    ; Insertion sort into top-K buffer (descending)
    mov         rcx, r15
    dec         rcx                 ; pos = k - 1
    ; Skip duplicate vector ID if already in Top-K
    xor         rcx, rcx
.dedup_chk:
    cmp         rcx, r15
    jge         .start_shift
    cmp         edx, [r8 + rcx*4]
    je          .next_cand
    inc         rcx
    jmp         .dedup_chk

.start_shift:
    mov         rcx, r15
    dec         rcx
.insert_shift:
    test        rcx, rcx
    jz          .insert_place
    vmovss      xmm2, [r9 + rcx*4 - 4]
    vucomiss    xmm0, xmm2
    jbe         .insert_place
    movss       [r9 + rcx*4], xmm2
    mov         eax, [r8 + rcx*4 - 4]
    mov         [r8 + rcx*4], eax
    dec         rcx
    jmp         .insert_shift

.insert_place:
    vmovss      [r9 + rcx*4], xmm0
    mov         [r8 + rcx*4], edx

.next_cand:
    inc         rbx
    jmp         .cand_loop

.topk_done:
    mov         rax, r15
    jmp         .exit

.topk_empty:
    xor         rax, rax

.exit:
    pop         r15
    pop         r14
    pop         r13
    pop         r12
    pop         rbx
    pop         rbp
    vzeroupper
    ret
