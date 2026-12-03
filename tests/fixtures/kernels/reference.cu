// Reference kernels written the ordinary way (explicit indexing, as nvcc users
// write them). clang compiles them to real PTX (tests/fixtures/kernels/*.ptx),
// which is what an application would hand to cuModuleLoadData.
// Every kernel takes pointers first and an `n` element count last; the
// verification launches 2 blocks of 32 threads with n = 64.
#include "../cuda_shim/cuda_shim.h"

#define GID (blockIdx.x * blockDim.x + threadIdx.x)

extern "C" __global__ void ref_vector_add(const float *a, const float *b, float *c, int n) {
    int i = GID;
    if (i < n) c[i] = a[i] + b[i];
}

extern "C" __global__ void ref_saxpy(const float *x, float *y, float alpha, int n) {
    int i = GID;
    if (i < n) y[i] = alpha * x[i] + y[i];
}

extern "C" __global__ void ref_scale_offset(const float *x, float *y, int n) {
    int i = GID;
    if (i < n) y[i] = x[i] * 3.0f - 0.5f;
}

extern "C" __global__ void ref_int_ops(const unsigned *a, const unsigned *b, unsigned *out, int n) {
    int i = GID;
    if (i < n) {
        unsigned x = a[i], y = b[i];
        out[i] = ((x ^ y) >> 3) + (x & 0xFF) * 7u - (y | 0x10u);
    }
}

extern "C" __global__ void ref_bits(const unsigned *a, unsigned *out, int n) {
    int i = GID;
    if (i < n) out[i] = __popc(a[i]) + (unsigned)__clz((int)a[i]) * 64u + (__brev(a[i]) & 0xFFFF0000u);
}

extern "C" __global__ void ref_clamp_branch(const float *x, float *y, int n) {
    int i = GID;
    if (i >= n) return;
    float v = x[i];
    if (v > 1.5f) v = 1.5f;
    else if (v < 1.25f) v = -v;
    y[i] = v;
}

extern "C" __global__ void ref_loop_sum(const float *x, float *y, int n) {
    int i = GID;
    if (i >= n) return;
    float s = 0.0f;
    for (int k = 0; k <= (i & 7); ++k) s += x[(i + k) % n];
    y[i] = s;
}

static __device__ __noinline__ float ref_helper(float a, float b) { return a * b + 1.0f; }

extern "C" __global__ void ref_device_call(const float *x, float *y, int n) {
    int i = GID;
    if (i < n) y[i] = ref_helper(x[i], 2.0f);
}

extern "C" __global__ void ref_shared_reverse(const float *x, float *y, int n) {
    __shared__ float tile[32];
    int i = GID;
    tile[threadIdx.x] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    if (i < n) y[i] = tile[31 - threadIdx.x];
}

extern "C" __global__ void ref_block_reduce(const float *x, float *sums, int n) {
    __shared__ float buf[32];
    int i = GID;
    buf[threadIdx.x] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    for (int s = 16; s > 0; s >>= 1) {
        if (threadIdx.x < (unsigned)s) buf[threadIdx.x] += buf[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) sums[blockIdx.x] = buf[0];
}

extern "C" __global__ void ref_warp_reduce(const float *x, float *sums, int n) {
    int i = GID;
    float v = (i < n) ? x[i] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if ((threadIdx.x & 31) == 0) sums[i / 32] = v;
}

extern "C" __global__ void ref_atomic_hist(const unsigned *a, int *hist, int n) {
    int i = GID;
    if (i < n) atomicAdd(&hist[a[i] & 15], 1);
}

extern "C" __global__ void ref_double_add(const double *a, const double *b, double *c, int n) {
    int i = GID;
    if (i < n) c[i] = a[i] + b[i] * 0.5;
}
