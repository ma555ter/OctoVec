%include "octovec.inc"

section .text
global klein_init_topology
global klein_route_greedy

%macro CALC_IDX 0
    mov     rax, r8
    imul    rax, 5
    add     rax, r9
    imul    rax, 5
    add     rax, r10
%endmacro

; -----------------------------------------------------------------------------
; void klein_init_topology(void* cluster_ptr [rdi])
; Node size = 256 bytes (shl 8)
; -----------------------------------------------------------------------------
klein_init_topology:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15

    mov     rbx, rdi
    xor     r12, r12

.loop_x:
    cmp     r12, 5
    jge     .init_done
    xor     r13, r13

.loop_y:
cmp     r13, 5
jge     .next_x
xor     r14, r14
.loop_z:
cmp     r14, 5
jge     .next_y
mov     r8, r12
mov     r9, r13
mov     r10, r14
CALC_IDX
mov     r15, rax
shl     rax, 8                  ; * 256 bytes
lea     rsi, [rbx + rax]
mov     [rsi + 128], r15        ; store node ID at +128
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
CALC_IDX
mov     [rsi + 136], rax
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
CALC_IDX
mov     [rsi + 144], rax
; +Y
mov     r8, r12
mov     r9, r13
mov     r10, r14
inc     r9
cmp     r9, 5
jl      .ok_py
xor     r9, r9
.ok_py:
CALC_IDX
mov     [rsi + 152], rax
; -Y
mov     r8, r12
mov     r9, r13
mov     r10, r14
dec     r9
jge     .ok_ny
mov     r9, 4
.ok_ny:
CALC_IDX
mov     [rsi + 160], rax
; +Z
mov     r8, r12
mov     r9, r13
mov     r10, r14
inc     r10
cmp     r10, 5
jl      .ok_pz
xor     r10, r10
.ok_pz:
CALC_IDX
mov     [rsi + 168], rax
; -Z
mov     r8, r12
mov     r9, r13
mov     r10, r14
dec     r10
jge     .ok_nz
mov     r10, 4
.ok_nz:
CALC_IDX
mov     [rsi + 176], rax
inc     r14
jmp     .loop_z
.next_y:
inc     r13
jmp     .loop_y
.next_x:
inc     r12
jmp     .loop_x
.init_done:
pop     r15
pop     r14
pop     r13
pop     r12
pop     rbx
ret
; -----------------------------------------------------------------------------
; uint64_t klein_route_greedy(const void* cluster [rdi], const float* q_sig32 [rsi], uint64_t start_id [rdx])
; Greedy walk over 5x5x5 Klein bottle using 32D 4-Octonion signatures (4 YMM regs)
; -----------------------------------------------------------------------------
klein_route_greedy:
vmovups     ymm0, [rsi + 0]     ; query octonion 0
vmovups     ymm1, [rsi + 32]    ; query octonion 1
vmovups     ymm2, [rsi + 64]    ; query octonion 2
vmovups     ymm3, [rsi + 96]    ; query octonion 3
mov         rax, rdx            ; best_id = start_id
; Initial score at start_id
mov         rcx, rax
shl         rcx, 8
vmulps      ymm4, ymm0, [rdi + rcx + 0]
vfmadd231ps ymm4, ymm1, [rdi + rcx + 32]
vfmadd231ps ymm4, ymm2, [rdi + rcx + 64]
vfmadd231ps ymm4, ymm3, [rdi + rcx + 96]
vextractf128 xmm5, ymm4, 1
vaddps      xmm4, xmm4, xmm5
vhaddps     xmm4, xmm4, xmm4
vhaddps     xmm4, xmm4, xmm4    ; xmm4[0] = best_score
mov         r8, 16
.walk_step:
dec         r8
jl          .walk_done
mov         rcx, rax
shl         rcx, 8
lea         r9, [rdi + rcx + 136] ; pointer to 6 neighbors
xor         r10, r10
xor         r11, r11
.check_neighbors:
cmp         r10, 6
jge         .step_end
mov         rdx, [r9 + r10*8]
mov         rcx, rdx
shl         rcx, 8
vmulps      ymm5, ymm0, [rdi + rcx + 0]
vfmadd231ps ymm5, ymm1, [rdi + rcx + 32]
vfmadd231ps ymm5, ymm2, [rdi + rcx + 64]
vfmadd231ps ymm5, ymm3, [rdi + rcx + 96]
vextractf128 xmm6, ymm5, 1
vaddps      xmm5, xmm5, xmm6
vhaddps     xmm5, xmm5, xmm5
vhaddps     xmm5, xmm5, xmm5    ; xmm5[0] = neighbor_score
vucomiss    xmm5, xmm4
jbe         .next_neighbor
vmovss      xmm4, xmm5, xmm5
mov         rax, rdx
mov         r11, 1
.next_neighbor:
inc         r10
jmp         .check_neighbors
.step_end:
test        r11, r11
jz          .walk_done
jmp         .walk_step
.walk_done:
vzeroupper
ret
