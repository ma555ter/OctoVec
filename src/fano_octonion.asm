%include "octovec.inc"

section .text
global octo_mul_fano
global octo_embed_fano
global octo_embed_fano4

octo_mul_fano:
    vmovss      xmm0, [rdi + 0]
    vmovss      xmm1, [rdi + 4]
    vmovss      xmm2, [rdi + 8]
    vmovss      xmm3, [rdi + 12]
    vmovss      xmm4, [rdi + 16]
    vmovss      xmm5, [rdi + 20]
    vmovss      xmm6, [rdi + 24]
    vmovss      xmm7, [rdi + 28]

    sub         rsp, 32

    vmulss      xmm8, xmm0, [rsi + 0]
    %assign i 1
    %rep 7
        %assign boff i * 4
        vmulss  xmm9, xmm %+ i, [rsi + boff]
        vsubss  xmm8, xmm8, xmm9
        %assign i i+1
    %endrep
    vmovss      [rsp + 0], xmm8

    %macro FANO_COMP 7
        %assign bi_off %1 * 4
        vmulss  xmm8, xmm0, [rsi + bi_off]
        vmulss  xmm9, xmm %+ %1, [rsi + 0]
        vaddss  xmm8, xmm8, xmm9

        %assign bq_off %3 * 4
        %assign bp_off %2 * 4
        vmulss  xmm9, xmm %+ %2, [rsi + bq_off]
        vaddss  xmm8, xmm8, xmm9
        vmulss  xmm9, xmm %+ %3, [rsi + bp_off]
        vsubss  xmm8, xmm8, xmm9

        %assign bs_off %5 * 4
        %assign br_off %4 * 4
        vmulss  xmm9, xmm %+ %4, [rsi + bs_off]
        vaddss  xmm8, xmm8, xmm9
        vmulss  xmm9, xmm %+ %5, [rsi + br_off]
        vsubss  xmm8, xmm8, xmm9

        %assign bu_off %7 * 4
        %assign bt_off %6 * 4
        vmulss  xmm9, xmm %+ %6, [rsi + bu_off]
        vaddss  xmm8, xmm8, xmm9
        vmulss  xmm9, xmm %+ %7, [rsi + bt_off]
        vsubss  xmm8, xmm8, xmm9

        vmovss  [rsp + bi_off], xmm8
    %endmacro

    FANO_COMP 1,  2, 3,  4, 5,  7, 6
    FANO_COMP 2,  3, 1,  4, 6,  5, 7
    FANO_COMP 3,  1, 2,  4, 7,  6, 5
    FANO_COMP 4,  5, 1,  6, 2,  7, 3
    FANO_COMP 5,  1, 4,  7, 2,  3, 6
    FANO_COMP 6,  2, 4,  1, 7,  5, 3
    FANO_COMP 7,  3, 4,  6, 1,  2, 5

    vmovups     ymm0, [rsp]
    vmovups     [rdx], ymm0
    add         rsp, 32
    vzeroupper
    ret

; Pairwise Fano-Octonion folding: acc += q_{2k} * q_{2k+1} (depth-1 non-commutative)
octo_embed_fano:
    push        rbx
    push        r12
    push        r13
    sub         rsp, 64                 ; [rsp+0]: sum acc, [rsp+32]: pair product

    mov         rbx, rdi                ; vec ptr
    mov         r12, rsi                ; dim (multiple of 16, or 8)
    mov         r13, rdx                ; out8 ptr

    vxorps      ymm0, ymm0, ymm0
    vmovups     [rsp], ymm0             ; acc = 0
    xor         rcx, rcx

.pair_loop:
    mov         rax, rcx
    add         rax, 8
    cmp         rax, r12
    jge         .pair_tail

    push        rcx
    lea         rdi, [rbx + rcx*4]      ; q_{2k}
    lea         rsi, [rbx + rcx*4 + 32] ; q_{2k+1}
    mov         rdx, rsp
    add         rdx, 40                 ; &pair_prod (adjusted for push rcx)
    call        octo_mul_fano
    pop         rcx

    vmovups     ymm0, [rsp]
    vaddps      ymm0, ymm0, [rsp + 32]
    vmovups     [rsp], ymm0

    add         rcx, 16
    jmp         .pair_loop

.pair_tail:
    cmp         rcx, r12
    jge         .pair_done
    vmovups     ymm0, [rsp]
    vaddps      ymm0, ymm0, [rbx + rcx*4]
    vmovups     [rsp], ymm0

.pair_done:
    vmovups     ymm0, [rsp]
    vmovups     [r13], ymm0

    add         rsp, 64
    pop         r13
    pop         r12
    pop         rbx
    vzeroupper
    ret

octo_embed_fano4:
    push        rbx
    push        r12
    push        r13
    push        r14

    mov         rbx, rdi
    mov         r12, rsi
    shr         r12, 2
    mov         r13, rdx
    xor         r14, r14

.q_loop:
    cmp         r14, 4
    jge         .q_norm

    mov         rax, r14
    imul        rax, r12
    lea         rdi, [rbx + rax*4]
    mov         rsi, r12
    mov         rax, r14
    shl         rax, 5
    lea         rdx, [r13 + rax]
    call        octo_embed_fano

    inc         r14
    jmp         .q_loop

.q_norm:
    vmovups     ymm0, [r13 + 0]
    vmovups     ymm1, [r13 + 32]
    vmovups     ymm2, [r13 + 64]
    vmovups     ymm3, [r13 + 96]

    vmulps      ymm4, ymm0, ymm0
    vfmadd231ps ymm4, ymm1, ymm1
    vfmadd231ps ymm4, ymm2, ymm2
    vfmadd231ps ymm4, ymm3, ymm3

    vextractf128 xmm5, ymm4, 1
    vaddps      xmm4, xmm4, xmm5
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4

    mov         eax, 0x322bcc77
    vmovd       xmm5, eax
    vaddss      xmm4, xmm4, xmm5
    vrsqrtss    xmm4, xmm4, xmm4
    vbroadcastss ymm4, xmm4

    vmulps      ymm0, ymm0, ymm4
    vmulps      ymm1, ymm1, ymm4
    vmulps      ymm2, ymm2, ymm4
    vmulps      ymm3, ymm3, ymm4

    vmovups     [r13 + 0], ymm0
    vmovups     [r13 + 32], ymm1
    vmovups     [r13 + 64], ymm2
    vmovups     [r13 + 96], ymm3

    pop         r14
    pop         r13
    pop         r12
    pop         rbx
    vzeroupper
    ret
