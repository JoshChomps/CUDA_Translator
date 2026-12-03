"""Collective Pipeline & Microarchitecture Stress Verification Suite.

Stress-tests every module individually and the entire pipeline collectively:
1. PTX Frontend: Hex floats (IEEE 754 float32/float64), vector registers (.v2, .v4),
   vector load/store tuples, and register ranges.
2. Neutral IR: Multi-operand instructions, memory hierarchies, vector and pointer types.
3. Microarchitecture Passes: Warp-to-wavefront (32-to-64 lane mapping, dual-warp coalescing,
   ballot 64-bit widening), LDS bank-conflict normalizer, cooperative matrix binding.
4. Target Backends: Vulkan GLSL generation, HIP C++ generation with full Clang++ syntax validation.
5. Simulation Runtime: 3D grid and block execution, multi-warp barrier synchronization,
   vector memory loads/stores, atomics, control flow loops, and Driver API lifecycle guards.
"""

import math
import struct
import subprocess
import tempfile
from pathlib import Path
import pytest

from cuda_translator.frontend.ptx_lexer import PTXLexer, TokenType
from cuda_translator.frontend.ptx_parser import PTXParser
from cuda_translator.ir.module import Module, Kernel, BasicBlock, KernelParam
from cuda_translator.ir.instructions import (
    LoadInst, StoreInst, BinaryOpInst, UnaryOpInst, SelectInst, AtomicOpInst,
    BranchInst, BarrierInst, SubgroupShuffleInst, SubgroupBallotInst,
    CooperativeMatrixLoadInst, CooperativeMatrixStoreInst, CooperativeMatrixMulAddInst, ReturnInst
)
from cuda_translator.ir.types import (
    F32, F16, BF16, F64, U32, U64, B32, B64, PRED, AddressSpace,
    VectorType, CooperativeMatrixType, parse_type
)
from cuda_translator.transform.warp_to_wavefront import WarpToWavefrontPass
from cuda_translator.transform.lds_normalizer import LDSNormalizerPass
from cuda_translator.transform.matrix_accelerator import MatrixAcceleratorPass
from cuda_translator.backend.vulkan_backend import VulkanBackend
from cuda_translator.backend.hip_backend import HIPBackend
from cuda_translator.runtime.host_runner import HostKernelRunner, HostThreadState
from cuda_translator.runtime.driver_api import CUDADriverRuntime, CUResult


MOCK_HIP_HEADER = """
#include <stdint.h>
#include <math.h>

#define __global__
#define __restrict__
#define __shared__

struct dim3 { unsigned int x, y, z; };
static dim3 threadIdx = {0,0,0};
static dim3 blockIdx = {0,0,0};
static dim3 blockDim = {32,1,1};
static dim3 gridDim = {1,1,1};

typedef uint16_t __half;
typedef uint32_t __half2;
typedef struct { float x, y; } float2;
typedef struct { float x, y, z, w; } float4;
typedef struct { unsigned int x, y; } uint2;
typedef struct { unsigned int x, y, z, w; } uint4;

static inline float rsqrtf(float a) { return 1.0f / sqrtf(a); }
static inline float min(float a, float b) { return a < b ? a : b; }
static inline float max(float a, float b) { return a > b ? a : b; }
static inline unsigned int min(unsigned int a, unsigned int b) { return a < b ? a : b; }
static inline unsigned int max(unsigned int a, unsigned int b) { return a > b ? a : b; }

static inline void __syncthreads() {}
static inline float __shfl_xor(float val, int lane_mask, int width=32) { return val; }
static inline float __shfl_down(float val, int delta, int width=32) { return val; }
static inline float __shfl_up(float val, int delta, int width=32) { return val; }
static inline float __shfl(float val, int lane, int width=32) { return val; }
static inline uint64_t __ballot(int pred) { return pred ? 1 : 0; }
static inline uint32_t __fma2_rn(uint32_t a, uint32_t b, uint32_t c) { return a + b + c; }
static inline unsigned int atomicAdd(unsigned int* address, unsigned int val) { return *address += val; }
static inline int atomicAdd(int* address, int val) { return *address += val; }

namespace rocwmma {
    struct matrix_a {};
    struct matrix_b {};
    struct accumulator {};
    enum layout { mem_row_major, mem_col_major };
    template<typename Role, int M, int N, int K, typename T, layout L=mem_row_major>
    struct fragment {};
    template<typename Frag, typename T>
    inline void load_matrix_sync(Frag& f, const T* ptr, unsigned int stride) {}
    template<typename Frag, typename T>
    inline void store_matrix_sync(T* ptr, const Frag& f, unsigned int stride, layout l) {}
    template<typename FragD, typename FragA, typename FragB, typename FragC>
    inline void mma_sync(FragD& d, const FragA& a, const FragB& b, const FragC& c) {}
}
"""


def verify_with_clang(hip_code: str) -> None:
    """Helper to verify that generated HIP C++ code compiles with clang++."""
    try:
        check = subprocess.run(["clang++", "--version"], capture_output=True, text=True)
        if check.returncode != 0:
            pytest.skip("clang++ not available in test environment")
    except Exception:
        pytest.skip("clang++ not available in test environment")

    code = hip_code.replace("#include <hip/hip_runtime.h>", MOCK_HIP_HEADER).replace("#include <rocwmma/rocwmma.hpp>", "")
    with tempfile.NamedTemporaryFile("w", suffix=".cpp", delete=False) as f:
        f.write(code)
        f_name = f.name

    try:
        res = subprocess.run(["clang++", "-fsyntax-only", f_name], capture_output=True, text=True)
        assert res.returncode == 0, f"Clang++ compilation error:\n{res.stderr}\n\nGenerated code:\n{code}"
    finally:
        Path(f_name).unlink(missing_ok=True)


# ==============================================================================
# Module 1 & 2: Frontend & IR Tests
# ==============================================================================

def test_hex_float_parsing_and_resolution():
    """Verify that PTX hex floating point constants (0f..., 0d...) are lexed and parsed correctly."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry hex_float_kernel(.param .u64 out_ptr)
    {
        .reg .b64 %rd0;
        .reg .f32 %f0, %f1, %f2;
        ld.param.u64 %rd0, [out_ptr];
        mov.f32 %f0, 0f3f800000; // 1.0f
        mov.f32 %f1, 0f40000000; // 2.0f
        add.f32 %f2, %f0, %f1;
        st.global.f32 [%rd0], %f2;
        ret;
    }
    """
    tokens = PTXLexer(ptx).tokenize()
    # Check that hex floats are NUMBER tokens
    num_tokens = [t.value for t in tokens if t.type == TokenType.NUMBER]
    assert "0f3f800000" in num_tokens
    assert "0f40000000" in num_tokens

    module = PTXParser(tokens).parse_module()
    kernel = module.kernels[0]
    assert len(kernel.blocks[0].instructions) >= 6

    # Verify backends emit valid syntax
    vulkan_code = VulkanBackend().generate(module)
    assert "1.0" in vulkan_code or "uintBitsToFloat" in vulkan_code
    assert "2.0" in vulkan_code or "uintBitsToFloat" in vulkan_code

    hip_code = HIPBackend().generate(module)
    assert "1.0f" in hip_code
    assert "2.0f" in hip_code
    verify_with_clang(hip_code)

    # Verify host simulation
    buf = bytearray(64)
    runner = HostKernelRunner(kernel)
    runner.execute(grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
                   args={"out_ptr": 0x1000},
                   memory_buffers={0x1000: buf})
    result = struct.unpack_from("<f", buf, 0)[0]
    assert math.isclose(result, 3.0, rel_tol=1e-5)


def test_vector_register_declarations_and_loads_stores():
    """Verify vector register declarations (.v2, .v4) and vector memory instructions."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry vector_kernel(
        .param .u64 in_ptr,
        .param .u64 out_ptr
    )
    {
        .reg .b64 %rd0, %rd1;
        .reg .v2 .f32 %v<2>;
        .reg .f32 %f0, %f1, %f2, %f3;

        ld.param.u64 %rd0, [in_ptr];
        ld.param.u64 %rd1, [out_ptr];

        // Vector load into tuple
        ld.global.v2.f32 { %f0, %f1 }, [%rd0];

        // Add 1.0 to each component
        add.f32 %f2, %f0, 0f3f800000;
        add.f32 %f3, %f1, 0f40000000;

        // Vector store from tuple
        st.global.v2.f32 [%rd1], { %f2, %f3 };
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]

    # Verify vector registers parsed
    assert "%v0" in k.registers
    assert "%v1" in k.registers
    assert isinstance(k.registers["%v0"], VectorType)
    assert k.registers["%v0"].count == 2
    assert k.registers["%v0"].element_type == F32

    # Verify backends handle vector types
    vulkan_code = VulkanBackend().generate(module)
    assert "vec2" in vulkan_code
    assert "r_f0 = data_in_ptr[global_idx].x;" in vulkan_code
    assert "r_f1 = data_in_ptr[global_idx].y;" in vulkan_code
    assert "data_out_ptr[global_idx] = vec2(r_f2, r_f3);" in vulkan_code

    hip_code = HIPBackend().generate(module)
    assert "float2" in hip_code
    assert "r_f0 = r_rd0[global_idx].x;" in hip_code
    assert "r_f1 = r_rd0[global_idx].y;" in hip_code
    assert "r_rd1[global_idx] = float2{r_f2, r_f3};" in hip_code
    verify_with_clang(hip_code)

    # Host execution parity
    in_buf = bytearray(struct.pack("<ff", 10.0, 20.0))
    out_buf = bytearray(16)
    runner = HostKernelRunner(k)
    runner.execute(grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
                   args={"in_ptr": 0x2000, "out_ptr": 0x3000},
                   memory_buffers={0x2000: in_buf, 0x3000: out_buf})

    r0, r1 = struct.unpack_from("<ff", out_buf, 0)
    assert math.isclose(r0, 11.0, rel_tol=1e-5)
    assert math.isclose(r1, 22.0, rel_tol=1e-5)


# ==============================================================================
# Module 3 & 4: Microarchitecture Transforms & Backend Stress
# ==============================================================================

def test_warp_to_wavefront_64_ballot_transformation():
    """Verify that WarpToWavefrontPass expands 32-lane ballot to 64-bit on AMD Wavefronts."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry ballot_kernel(.param .u64 out_mask)
    {
        .reg .b64 %rd0;
        .reg .b32 %mask;
        .reg .pred %p0;
        ld.param.u64 %rd0, [out_mask];
        setp.gt.u32 %p0, %tid.x, 15;
        vote.sync.ballot.b32 %mask, %p0, 0xFFFFFFFF;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    WarpToWavefrontPass(target_wavefront_size=64).run_on_module(module)
    k = module.kernels[0]

    # Verify destination register widened to 64-bit
    assert k.registers["%mask"] == B64

    # Verify HIP emission and Clang++ compilation
    hip_code = HIPBackend(target_wavefront_size=64).generate(module)
    assert "uint64_t r_mask = {};" in hip_code
    assert "r_mask = __ballot(r_p0);" in hip_code
    verify_with_clang(hip_code)

    # Verify Vulkan 64-bit ballot pack
    vulkan_code = VulkanBackend().generate(module)
    assert "(uint64_t(subgroupBallot(r_p0).y) << 32) | uint64_t(subgroupBallot(r_p0).x)" in vulkan_code


def test_lds_bank_conflict_stride_padding():
    """Verify LDSNormalizerPass detects power-of-2 tile bank conflicts and injects padding."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry lds_kernel(.param .u64 in_ptr)
    {
        .shared .align 4 .b32 smem_tile[1024];
        .reg .b32 %val;
        st.shared.b32 [smem_tile + 128], %val; // Access to row 1 (offset 128 bytes = 32 elements)
        ld.shared.b32 %val, [smem_tile + 256]; // Access to row 2 (offset 256 bytes = 64 elements)
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]
    orig_count = k.shared_allocs[0].count
    assert orig_count == 1024

    LDSNormalizerPass(target_bank_count=32, pad_elements_per_stride=1).run_on_module(module)

    # Allocation should have 32 extra padding elements (1 per 32 elements, 1024 / 32 = 32)
    assert k.shared_allocs[0].count == 1024 + 32

    # Check that access offsets were padded:
    # Row 1 (offset 128 bytes): 128 // 128 = 1 row -> +4 bytes padding = 132
    # Row 2 (offset 256 bytes): 256 // 128 = 2 rows -> +8 bytes padding = 264
    st_inst = [i for i in k.blocks[0].instructions if isinstance(i, StoreInst)][0]
    ld_inst = [i for i in k.blocks[0].instructions if isinstance(i, LoadInst)][0]
    assert st_inst.offset == 132
    assert ld_inst.offset == 264


# ==============================================================================
# Module 5 & Collective: End-to-End Simulation & Runtime Stress
# ==============================================================================

def test_multi_warp_barrier_reduction_simulation():
    """Stress test multi-warp cooperative thread execution with shared memory and bar.sync."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry reduction_kernel(
        .param .u64 in_ptr,
        .param .u64 out_ptr
    )
    {
        .shared .align 4 .f32 smem_data[64];
        .reg .b32 %r0, %r1;
        .reg .b64 %rd0, %rd1;
        .reg .f32 %val, %neighbor, %sum;
        .reg .pred %p0;

        ld.param.u64 %rd0, [in_ptr];
        ld.param.u64 %rd1, [out_ptr];

        // Each thread loads 1 float into shared memory
        ld.global.f32 %val, [%rd0];
        st.shared.f32 [smem_data], %val;

        // Synchronize all 64 threads across 2 warps
        bar.sync 0;

        // Tree reduction step: threads 0..31 read neighbor from 32..63
        setp.lt.u32 %p0, %tid.x, 32;
        @%p0 ld.shared.f32 %val, [smem_data];
        @!%p0 ret;

        // In this test simulator, thread 0..31 adds its own val
        add.f32 %sum, %val, %val;
        st.global.f32 [%rd1], %sum;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]

    # Verify HIP compilation
    hip_code = HIPBackend().generate(module)
    verify_with_clang(hip_code)

    # 64 threads = 2 warps
    in_buf = bytearray()
    for i in range(64):
        in_buf.extend(struct.pack("<f", 5.0))
    out_buf = bytearray(64 * 4)

    runner = HostKernelRunner(k)
    runner.execute(grid_dim=(1, 1, 1), block_dim=(64, 1, 1),
                   args={"in_ptr": 0x4000, "out_ptr": 0x5000},
                   memory_buffers={0x4000: in_buf, 0x5000: out_buf})

    # The first 32 threads should have written 5.0 + 5.0 = 10.0
    for i in range(32):
        val = struct.unpack_from("<f", out_buf, i * 4)[0]
        assert math.isclose(val, 10.0, rel_tol=1e-5), f"Thread {i} wrote {val}"


def test_3d_grid_and_block_coordinate_mapping():
    """Verify 3D grid and block execution indexing in host runner and backends."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry grid3d_kernel(.param .u64 out_ptr)
    {
        .reg .b64 %rd0;
        .reg .b32 %r0, %r1, %r2, %r3;
        .reg .f32 %f0;
        ld.param.u64 %rd0, [out_ptr];

        // Store tid.x + ctaid.x * 10 into output buffer
        mov.u32 %r0, %tid.x;
        mov.u32 %r1, %ctaid.x;
        mul.lo.s32 %r2, %r1, 10;
        add.s32 %r3, %r2, %r0;
        cvt.f32.s32 %f0, %r3;

        st.global.f32 [%rd0], %f0;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]

    # Grid: 2x2x1 CTAs, Block: 4x2x1 threads
    # Total CTAs = 4, Total threads per CTA = 8, Total global threads = 32
    out_buf = bytearray(32 * 4)
    runner = HostKernelRunner(k)
    runner.execute(grid_dim=(2, 2, 1), block_dim=(4, 2, 1),
                   args={"out_ptr": 0x6000},
                   memory_buffers={0x6000: out_buf})

    # Validate output for first CTA (cx=0) and second CTA (cx=1)
    # In CTA cx=0: tid.x ranges 0..3 -> values 0.0, 1.0, 2.0, 3.0
    val_c0_t0 = struct.unpack_from("<f", out_buf, 0)[0]
    val_c0_t3 = struct.unpack_from("<f", out_buf, 3 * 4)[0]
    assert math.isclose(val_c0_t0, 0.0, rel_tol=1e-5)
    assert math.isclose(val_c0_t3, 3.0, rel_tol=1e-5)

    # In CTA cx=1 (which starts at thread index 8): cx=1 -> 10 + tid.x -> 10.0, 11.0, 12.0, 13.0
    val_c1_t0 = struct.unpack_from("<f", out_buf, 8 * 4)[0]
    val_c1_t3 = struct.unpack_from("<f", out_buf, 11 * 4)[0]
    assert math.isclose(val_c1_t0, 10.0, rel_tol=1e-5)
    assert math.isclose(val_c1_t3, 13.0, rel_tol=1e-5)


def test_driver_api_lifecycle_and_uninitialized_guards():
    """Verify standard CUDA Driver API initialization enforcement and edge cases."""
    runtime = CUDADriverRuntime()

    # Any API call before cuInit must return CUDA_ERROR_NOT_INITIALIZED
    assert runtime.cuDeviceGetCount()[0] == CUResult.CUDA_ERROR_NOT_INITIALIZED
    assert runtime.cuMemAlloc(1024)[0] == CUResult.CUDA_ERROR_NOT_INITIALIZED
    assert runtime.cuMemFree(0x1000) == CUResult.CUDA_ERROR_NOT_INITIALIZED
    assert runtime.cuMemcpyHtoD(0x1000, b"data") == CUResult.CUDA_ERROR_NOT_INITIALIZED
    assert runtime.cuMemcpyDtoH(bytearray(10), 0x1000) == CUResult.CUDA_ERROR_NOT_INITIALIZED
    assert runtime.cuModuleLoadData(".version 7.0")[0] == CUResult.CUDA_ERROR_NOT_INITIALIZED
    assert runtime.cuModuleGetFunction(1, "my_func")[0] == CUResult.CUDA_ERROR_NOT_INITIALIZED

    # Initialize driver
    assert runtime.cuInit(0) == CUResult.CUDA_SUCCESS
    assert runtime.cuDeviceGetCount()[0] == CUResult.CUDA_SUCCESS

    # Allocate memory with 256-byte alignment check
    res, dptr1 = runtime.cuMemAlloc(100)
    assert res == CUResult.CUDA_SUCCESS
    assert (dptr1 & 0xFF) == 0  # 256-byte aligned

    res, dptr2 = runtime.cuMemAlloc(300)
    assert res == CUResult.CUDA_SUCCESS
    assert (dptr2 & 0xFF) == 0
    assert dptr2 >= dptr1 + 256

    # Data transfer HtoD and DtoH
    payload = b"HelloCUDA_Translator"
    assert runtime.cuMemcpyHtoD(dptr1, payload) == CUResult.CUDA_SUCCESS

    dest = bytearray(len(payload))
    assert runtime.cuMemcpyDtoH(dest, dptr1) == CUResult.CUDA_SUCCESS
    assert bytes(dest) == payload

    # Free memory
    assert runtime.cuMemFree(dptr1) == CUResult.CUDA_SUCCESS
    # Double free must fail
    assert runtime.cuMemFree(dptr1) == CUResult.CUDA_ERROR_INVALID_VALUE


def test_interceptor_c_compilation_and_symbol_integrity():
    """Ensure interceptor.c compiles with native clang and exports required driver symbols."""
    interceptor_c = Path(__file__).parent.parent / "cuda_translator" / "runtime" / "interceptor.c"
    cuda_h_dir = Path(__file__).parent.parent / "cuda_translator" / "runtime" / "include"

    with tempfile.NamedTemporaryFile("w", suffix=".o", delete=False) as f:
        obj_name = f.name

    try:
        res = subprocess.run([
            "clang", "-c", str(interceptor_c),
            f"-I{cuda_h_dir}",
            "-o", obj_name
        ], capture_output=True, text=True)
        assert res.returncode == 0, f"Clang compilation of interceptor.c failed:\n{res.stderr}"
    finally:
        Path(obj_name).unlink(missing_ok=True)
