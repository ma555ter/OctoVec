; OctoVec Core Definitions (x86-64 AVX2, 4-Octonion Fano Signature)
%define OCTO_SIG_FLOATS 32          ; 4 octonions * 8 floats = 128 bytes
%define CACHE_LINE      64
%define KLEIN_GRID      5
%define KLEIN_CELLS     125
%define NODE_SIZE       256         ; 256 bytes per index node (4 cache lines)

; Node layout (256 bytes):
; +0..+127  (128B): 4-Octonion Fano signature (32 x float32 = 4 YMM registers)
; +128..+135(8B)  : Vector / Cell ID (uint64)
; +136..+183(48B) : 6 Klein bottle neighbors (+X,-X,+Y,-Y,+Z,-Z)
; +184..+255(72B) : Reserved / Fractal hierarchy pointers
