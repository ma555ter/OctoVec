%include "octovec.inc"

section .text
global fk_arena_init
global fk_subdivide_cell
global fk_route_fractal32

%macro CALC_LOCAL_IDX 0
    mov     rax, r8
    imul    rax, 5
    add     rax, r9
    imul    rax, 5
    add     rax, r10
%endmacro

; Internal: init_cluster32_at(void* cells_base [rdi], uint64_t base_idx [rsi], uint64_t parent_idx [rdx], uint32_t depth [ecx])
init_cluster32_at:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp

    mov     rbx, rdi
    mov     rbp, rsi
    mov     r15, rdx
    mov     [rsp - 8], rcx

    xor     r12, r12
.lx:
    cmp     r12, 5
    jge     .done
    xor     r13, r13
.ly:
    cmp     r13, 5
    jge     .nx
    xor     r14, r14
.lz:
    cmp     r14, 5
    jge     .ny

    mov     r8, r12
    mov     r9, r13
    mov     r10, r14
    CALC_LOCAL_IDX
    add     rax, rbp
    mov     r11, rax
    shl     rax, 8                  ; * 256 bytes
    lea     rsi, [rbx + rax]

    mov     [rsi + 128], r11        ; global ID
    mov     qword [rsi + 136], 0    ; sub_cluster = 0 (leaf)
    mov     [rsi + 192], r15        ; parent_idx
    mov     eax, [rsp - 8]
    mov     [rsi + 200], eax        ; depth

    ; +X (Mobius twist if x == 4)
    mov     r8, r12
    mov     r9, r13
    mov     r10, r14
    inc     r8
    cmp     r8, 5
    jl      .ok_px
    xor     r8, r8
    mov     r9, 4
    sub     r9, r13
.ok_px:
    CALC_LOCAL_IDX
    add     rax, rbp
    mov     [rsi + 144], rax

    ; -X (Mobius twist if x == 0)
    mov     r8, r12
    mov     r9, r13
    mov     r10, r14
    dec     r8
    jge     .ok_nx
    mov     r8, 4
    mov     r9, 4
    sub     r9, r13
.ok_nx:
    CALC_LOCAL_IDX
    add     rax, rbp
    mov     [rsi + 152], rax

    ; +Y
    mov     r8, r12
    mov     r9, r13
    mov     r10, r14
    inc     r9
    cmp     r9, 5
    jl      .ok_py
    xor     r9, r9
.ok_py:
    CALC_LOCAL_IDX
    add     rax, rbp
    mov     [rsi + 160], rax

    ; -Y
    mov     r8, r12
    mov     r9, r13
    mov     r10, r14
    dec     r9
    jge     .ok_ny
    mov     r9, 4
.ok_ny:
    CALC_LOCAL_IDX
    add     rax, rbp
    mov     [rsi + 168], rax

    ; +Z
    mov     r8, r12
    mov     r9, r13
    mov     r10, r14
    inc     r10
    cmp     r10, 5
    jl      .ok_pz
    xor     r10, r10
.ok_pz:
    CALC_LOCAL_IDX
    add     rax, rbp
    mov     [rsi + 176], rax

    ; -Z
    mov     r8, r12
    mov     r9, r13
    mov     r10, r14
    dec     r10
    jge     .ok_nz
    mov     r10, 4
.ok_nz:
    CALC_LOCAL_IDX
    add     rax, rbp
    mov     [rsi + 184], rax

    inc     r14
    jmp     .lz
.ny:
    inc     r13
    jmp     .ly
.nx:
    inc     r12
    jmp     .lx
.done:
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

fk_arena_init:
    cmp     rsi, 125
    jl      .err
    mov     [rdi + 0], rsi
    mov     qword [rdi + 8], 125
    mov     qword [rdi + 16], 0

    add     rdi, ARENA_HDR_SIZE
    xor     rsi, rsi
    mov     rdx, -1
    xor     ecx, ecx
    call    init_cluster32_at
    mov     rax, 125
    ret
.err:
    mov     rax, -1
    ret

fk_subdivide_cell:
    push    rbx
    push    r12
    push    r13

    mov     rbx, rdi
    mov     r12, rsi
    lea     r13, [rbx + ARENA_HDR_SIZE]

    mov     rax, r12
    shl     rax, 8
    mov     rcx, [r13 + rax + 136]
    test    rcx, rcx
    jnz     .already

    mov     rax, [rbx + 8]
    mov     rdx, rax
    add     rdx, 125
    cmp     rdx, [rbx + 0]
    jg      .oom

    mov     [rbx + 8], rdx
    mov     rcx, r12
    shl     rcx, 8
    mov     [r13 + rcx + 136], rax

    mov     ecx, [r13 + rcx + 200]
    inc     ecx
    mov     edx, ecx
    cmp     rdx, [rbx + 16]
    jle     .no_upd
    mov     [rbx + 16], rdx
.no_upd:
    mov     rdi, r13
    mov     rsi, rax
    mov     rdx, r12
    push    rax
    call    init_cluster32_at
    pop     rax

    pop     r13
    pop     r12
    pop     rbx
    ret
.already:
    mov     rax, rcx
    pop     r13
    pop     r12
    pop     rbx
    ret
.oom:
    mov     rax, -1
    pop     r13
    pop     r12
    pop     rbx
    ret

; -----------------------------------------------------------------------------
; uint64_t fk_route_fractal32(const void* arena [rdi], const float* q_sig32 [rsi], uint64_t start_offset [rdx])
; Hierarchical greedy walk down the 125^N fractal Klein bottle using 32D signatures.
; start_offset: local offset (0..124) in each cluster (e.g. 62 for center, 0 or 124 for poles)
; -----------------------------------------------------------------------------
fk_route_fractal32:
    vmovups     ymm0, [rsi + 0]
    vmovups     ymm1, [rsi + 32]
    vmovups     ymm2, [rsi + 64]
    vmovups     ymm3, [rsi + 96]

    lea         r9, [rdi + ARENA_HDR_SIZE]
    xor         r10, r10            ; current cluster base_idx = 0

.level_loop:
    lea         rax, [r10 + rdx]    ; start cell = base_idx + start_offset

    mov         rcx, rax
    shl         rcx, 8
    vmulps      ymm4, ymm0, [r9 + rcx + 0]
    vfmadd231ps ymm4, ymm1, [r9 + rcx + 32]
    vfmadd231ps ymm4, ymm2, [r9 + rcx + 64]
    vfmadd231ps ymm4, ymm3, [r9 + rcx + 96]
    vextractf128 xmm5, ymm4, 1
    vaddps      xmm4, xmm4, xmm5
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4    ; xmm4 = best_score

    mov         r8, 12

.hop_loop:
    dec         r8
    jl          .level_settled

    mov         rcx, rax
    shl         rcx, 8
    lea         r11, [r9 + rcx + 144] ; 6 Klein neighbors
    xor         rdi, rdi            ; nb idx 0..5
    xor         ecx, ecx            ; improved = 0

.nb_loop:
    cmp         rdi, 6
    jge         .hop_end

    push        rdx
    mov         rdx, [r11 + rdi*8]  ; neighbor global ID
    push        rcx
    mov         rcx, rdx
    shl         rcx, 8
    vmulps      ymm5, ymm0, [r9 + rcx + 0]
    vfmadd231ps ymm5, ymm1, [r9 + rcx + 32]
    vfmadd231ps ymm5, ymm2, [r9 + rcx + 64]
    vfmadd231ps ymm5, ymm3, [r9 + rcx + 96]
    pop         rcx

    vextractf128 xmm6, ymm5, 1
    vaddps      xmm5, xmm5, xmm6
    vhaddps     xmm5, xmm5, xmm5
    vhaddps     xmm5, xmm5, xmm5

    vucomiss    xmm5, xmm4
    jbe         .next_nb

    vmovss      xmm4, xmm5, xmm5
    mov         rax, rdx
    mov         ecx, 1

.next_nb:
    pop         rdx
    inc         rdi
    jmp         .nb_loop

.hop_end:
    test        ecx, ecx
    jz          .level_settled
    jmp         .hop_loop

.level_settled:
    mov         rcx, rax
    shl         rcx, 8
    mov         r10, [r9 + rcx + 136]
    test        r10, r10
    jnz         .level_loop

    vzeroupper
    ret

; -----------------------------------------------------------------------------
; uint64_t fk_route_subcluster32(const void* arena [rdi], uint64_t base_id [rsi], const float* q_sig32 [rdx], uint64_t start_offset [rcx])
; Greedy walk inside a single 5x5x5 cluster starting at base_id using 32D signatures.
; Returns winning global cell ID (base_id .. base_id+124) in rax.
; -----------------------------------------------------------------------------
global fk_route_subcluster32
fk_route_subcluster32:
    vmovups     ymm0, [rdx + 0]
    vmovups     ymm1, [rdx + 32]
    vmovups     ymm2, [rdx + 64]
    vmovups     ymm3, [rdx + 96]

    lea         r9, [rdi + ARENA_HDR_SIZE]
    lea         rax, [rsi + rcx]

    mov         rcx, rax
    shl         rcx, 8
    vmulps      ymm4, ymm0, [r9 + rcx + 0]
    vfmadd231ps ymm4, ymm1, [r9 + rcx + 32]
    vfmadd231ps ymm4, ymm2, [r9 + rcx + 64]
    vfmadd231ps ymm4, ymm3, [r9 + rcx + 96]
    vextractf128 xmm5, ymm4, 1
    vaddps      xmm4, xmm4, xmm5
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4

    mov         r8, 12

.sub_hop:
    dec         r8
    jl          .sub_done

    mov         rcx, rax
    shl         rcx, 8
    lea         r11, [r9 + rcx + 144]
    xor         rdi, rdi
    xor         ecx, ecx

.sub_nb:
    cmp         rdi, 6
    jge         .sub_hop_end

    mov         rdx, [r11 + rdi*8]
    push        rcx
    mov         rcx, rdx
    shl         rcx, 8
    vmulps      ymm5, ymm0, [r9 + rcx + 0]
    vfmadd231ps ymm5, ymm1, [r9 + rcx + 32]
    vfmadd231ps ymm5, ymm2, [r9 + rcx + 64]
    vfmadd231ps ymm5, ymm3, [r9 + rcx + 96]
    pop         rcx

    vextractf128 xmm6, ymm5, 1
    vaddps      xmm5, xmm5, xmm6
    vhaddps     xmm5, xmm5, xmm5
    vhaddps     xmm5, xmm5, xmm5

    vucomiss    xmm5, xmm4
    jbe         .sub_next_nb

    vmovss      xmm4, xmm5, xmm5
    mov         rax, rdx
    mov         ecx, 1

.sub_next_nb:
    inc         rdi
    jmp         .sub_nb

.sub_hop_end:
    test        ecx, ecx
    jz          .sub_done
    jmp         .sub_hop

.sub_done:
    vzeroupper
    ret

; -----------------------------------------------------------------------------
; uint64_t fk_route_subcluster32(const void* arena [rdi], uint64_t base_id [rsi], const float* q_sig32 [rdx], uint64_t start_offset [rcx])
; Greedy walk inside a single 5x5x5 cluster starting at base_id using 32D signatures.
; Returns winning global cell ID (base_id .. base_id+124) in rax.
