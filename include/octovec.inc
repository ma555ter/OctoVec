; OctoVec v0.2.0 Core Definitions (4-Octonion Fano + 125^N Fractal Klein Arena)
%define OCTO_SIG_FLOATS 32          ; 4 octonions * 8 floats = 128 bytes (4 YMM)
%define CACHE_LINE      64
%define KLEIN_GRID      5
%define KLEIN_CELLS     125

; Fractal Cell Layout (256 bytes = 4 CPU cache lines):
; +0..+127  (128B): 32D 4-Octonion Fano signature (4 YMM registers)
; +128..+135(8B)  : Global Cell ID (uint64)
; +136..+143(8B)  : Sub-cluster base cell index (0 = leaf, >0 = index of first child of 125)
; +144..+191(48B) : 6 Klein bottle neighbors (+X,-X,+Y,-Y,+Z,-Z) as global cell indices
; +192..+199(8B)  : Parent cell index (uint64)
; +200..+207(8B)  : Depth (uint32) + Flags (uint32)
; +208..+255(48B) : Reserved
%define NODE_SIZE       256
%define ARENA_HDR_SIZE  64
