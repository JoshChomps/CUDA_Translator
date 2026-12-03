// Stand-in for <hip/hip_runtime.h> so the translator's HIP output can be built
// with clang for an NVIDIA GPU (32-lane warps). HIP's non-sync warp intrinsics
// map to the full-mask NVVM ones, at NVIDIA's warp width of 32: wave64
// behaviour of a real AMD GPU cannot be reproduced here.
#pragma once
#include "../cuda_shim.h"

#define warpSize 32

// Math functions HIP's headers provide (the ones the HIP backend emits).
CT_DEV float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
CT_DEV double fma(double a, double b, double c) { return __builtin_fma(a, b, c); }
CT_DEV float sqrtf(float x) { return __nvvm_sqrt_rn_f(x); }
CT_DEV float rsqrtf(float x) { return __nvvm_rsqrt_approx_f(x); }
CT_DEV float sinf(float x) { return __nvvm_sin_approx_f(x); }
CT_DEV float cosf(float x) { return __nvvm_cos_approx_f(x); }
CT_DEV float fabsf(float x) { return __builtin_fabsf(x); }
CT_DEV bool isinf(float x) { return __builtin_isinf(x); }
CT_DEV bool isinf(double x) { return __builtin_isinf(x); }
// Bit reinterpretation (the HIP backend emits these for floats kept in .b32/.b64 registers).
CT_DEV float __uint_as_float(unsigned x) { return __builtin_bit_cast(float, x); }
CT_DEV unsigned __float_as_uint(float x) { return __builtin_bit_cast(unsigned, x); }
CT_DEV double __longlong_as_double(long long x) { return __builtin_bit_cast(double, x); }
CT_DEV long long __double_as_longlong(double x) { return __builtin_bit_cast(long long, x); }
template <class T> CT_DEV T min(T a, T b) { return a < b ? a : b; }
template <class T> CT_DEV T max(T a, T b) { return a > b ? a : b; }
CT_DEV float __shfl_down(float v, unsigned d, int w = 32) { return __shfl_down_sync(CT_FULL, v, d, w); }
CT_DEV int __shfl_down(int v, unsigned d, int w = 32) { return __shfl_down_sync(CT_FULL, v, d, w); }
CT_DEV unsigned __shfl_down(unsigned v, unsigned d, int w = 32) { return (unsigned)__shfl_down_sync(CT_FULL, (int)v, d, w); }
CT_DEV float __shfl_up(float v, unsigned d, int w = 32) { return __shfl_up_sync(CT_FULL, v, d, w); }
CT_DEV int __shfl_up(int v, unsigned d, int w = 32) { return __shfl_up_sync(CT_FULL, v, d, w); }
CT_DEV unsigned __shfl_up(unsigned v, unsigned d, int w = 32) { return (unsigned)__shfl_up_sync(CT_FULL, (int)v, d, w); }
CT_DEV float __shfl_xor(float v, int l, int w = 32) { return __shfl_xor_sync(CT_FULL, v, l, w); }
CT_DEV int __shfl_xor(int v, int l, int w = 32) { return __shfl_xor_sync(CT_FULL, v, l, w); }
CT_DEV unsigned __shfl_xor(unsigned v, int l, int w = 32) { return (unsigned)__shfl_xor_sync(CT_FULL, (int)v, l, w); }
CT_DEV float __shfl(float v, int l, int w = 32) { return __shfl_sync(CT_FULL, v, l, w); }
CT_DEV int __shfl(int v, int l, int w = 32) { return __shfl_sync(CT_FULL, v, l, w); }
CT_DEV unsigned __shfl(unsigned v, int l, int w = 32) { return (unsigned)__shfl_sync(CT_FULL, (int)v, l, w); }
CT_DEV unsigned long long __ballot(int p) { return __ballot_sync(CT_FULL, p); }
CT_DEV int __any(int p) { return __any_sync(CT_FULL, p); }
CT_DEV int __all(int p) { return __all_sync(CT_FULL, p); }
