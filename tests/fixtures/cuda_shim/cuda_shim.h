// Minimal CUDA device-side definitions for clang's CUDA mode without the CUDA
// toolkit (clang -x cuda -nocudainc -nocudalib --cuda-device-only).
// Used to build the reference kernels in tests/fixtures/kernels/ to real PTX,
// and (through hip/hip_runtime.h) to build the translator's HIP output for an
// NVIDIA GPU.
#pragma once

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))

#include <__clang_cuda_builtin_vars.h>

typedef unsigned long long uint64_t;
typedef long long int64_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned long long uintptr_t;

#define CT_DEV static __device__ __forceinline__

// __syncthreads() is a clang builtin in CUDA mode.
CT_DEV unsigned __popc(unsigned x) { return (unsigned)__builtin_popcount(x); }
CT_DEV int __clz(int x) { return x ? __builtin_clz((unsigned)x) : 32; }
CT_DEV unsigned __brev(unsigned x) { return __builtin_bitreverse32(x); }
CT_DEV unsigned __byte_perm(unsigned a, unsigned b, unsigned s) { return __nvvm_prmt(a, b, s); }

#define CT_FULL 0xffffffffu
#define CT_CLAMP(w) (((32 - (w)) << 8) | 0x1f)
CT_DEV float __shfl_down_sync(unsigned m, float v, unsigned d, int w = 32) { return __nvvm_shfl_sync_down_f32(m, v, d, CT_CLAMP(w)); }
CT_DEV int __shfl_down_sync(unsigned m, int v, unsigned d, int w = 32) { return __nvvm_shfl_sync_down_i32(m, v, d, CT_CLAMP(w)); }
CT_DEV float __shfl_up_sync(unsigned m, float v, unsigned d, int w = 32) { return __nvvm_shfl_sync_up_f32(m, v, d, ((32 - w) << 8)); }
CT_DEV int __shfl_up_sync(unsigned m, int v, unsigned d, int w = 32) { return __nvvm_shfl_sync_up_i32(m, v, d, ((32 - w) << 8)); }
CT_DEV float __shfl_xor_sync(unsigned m, float v, int l, int w = 32) { return __nvvm_shfl_sync_bfly_f32(m, v, l, CT_CLAMP(w)); }
CT_DEV int __shfl_xor_sync(unsigned m, int v, int l, int w = 32) { return __nvvm_shfl_sync_bfly_i32(m, v, l, CT_CLAMP(w)); }
CT_DEV float __shfl_sync(unsigned m, float v, int l, int w = 32) { return __nvvm_shfl_sync_idx_f32(m, v, l, CT_CLAMP(w)); }
CT_DEV int __shfl_sync(unsigned m, int v, int l, int w = 32) { return __nvvm_shfl_sync_idx_i32(m, v, l, CT_CLAMP(w)); }
CT_DEV unsigned __ballot_sync(unsigned m, int p) { return __nvvm_vote_ballot_sync(m, p); }
CT_DEV int __any_sync(unsigned m, int p) { return __nvvm_vote_any_sync(m, p); }
CT_DEV int __all_sync(unsigned m, int p) { return __nvvm_vote_all_sync(m, p); }

CT_DEV float atomicAdd(float *p, float v) { return __nvvm_atom_add_gen_f(p, v); }
CT_DEV int atomicAdd(int *p, int v) { return __nvvm_atom_add_gen_i(p, v); }
CT_DEV unsigned atomicAdd(unsigned *p, unsigned v) { return (unsigned)__nvvm_atom_add_gen_i((int *)p, (int)v); }
CT_DEV int atomicMax(int *p, int v) { return __nvvm_atom_max_gen_i(p, v); }
CT_DEV int atomicMin(int *p, int v) { return __nvvm_atom_min_gen_i(p, v); }
CT_DEV int atomicExch(int *p, int v) { return __nvvm_atom_xchg_gen_i(p, v); }
CT_DEV int atomicCAS(int *p, int c, int v) { return __nvvm_atom_cas_gen_i(p, c, v); }
CT_DEV int atomicAnd(int *p, int v) { return __nvvm_atom_and_gen_i(p, v); }
CT_DEV int atomicOr(int *p, int v) { return __nvvm_atom_or_gen_i(p, v); }
CT_DEV int atomicXor(int *p, int v) { return __nvvm_atom_xor_gen_i(p, v); }
// unsigned overloads, as CUDA and HIP declare them
CT_DEV unsigned atomicMax(unsigned *p, unsigned v) { return __nvvm_atom_max_gen_ui(p, v); }
CT_DEV unsigned atomicMin(unsigned *p, unsigned v) { return __nvvm_atom_min_gen_ui(p, v); }
CT_DEV unsigned atomicExch(unsigned *p, unsigned v) { return (unsigned)__nvvm_atom_xchg_gen_i((int *)p, (int)v); }
CT_DEV unsigned atomicCAS(unsigned *p, unsigned c, unsigned v) { return (unsigned)__nvvm_atom_cas_gen_i((int *)p, (int)c, (int)v); }
CT_DEV unsigned atomicAnd(unsigned *p, unsigned v) { return (unsigned)__nvvm_atom_and_gen_i((int *)p, (int)v); }
CT_DEV unsigned atomicOr(unsigned *p, unsigned v) { return (unsigned)__nvvm_atom_or_gen_i((int *)p, (int)v); }
CT_DEV unsigned atomicXor(unsigned *p, unsigned v) { return (unsigned)__nvvm_atom_xor_gen_i((int *)p, (int)v); }
