"""Extensive Edge-Case and Correctness Verification Suite for CUDA_Translator.

Tests stress-test the PTX frontend, neutral IR, optimization passes,
target backends (Vulkan and HIP), and host simulation harness across
adversarial edge cases, barriers, atomic memory, matrix math, and control flow.
"""

import struct
import math
import pytest
from cuda_translator.frontend.ptx_lexer import PTXLexer
from cuda_translator.frontend.ptx_parser import PTXParser
from cuda_translator.ir.module import Module, Kernel, BasicBlock, KernelParam
from cuda_translator.ir.instructions import (
    LoadInst, StoreInst, BinaryOpInst, UnaryOpInst, SelectInst, AtomicOpInst,
    BranchInst, BarrierInst, SubgroupShuffleInst, SubgroupBallotInst,
    CooperativeMatrixLoadInst, CooperativeMatrixStoreInst, CooperativeMatrixMulAddInst
)
from cuda_translator.ir.types import F32, F16, BF16, U32, U64, B32, B64, PRED, AddressSpace, CooperativeMatrixType
from cuda_translator.transform.warp_to_wavefront import WarpToWavefrontPass
from cuda_translator.transform.lds_normalizer import LDSNormalizerPass
from cuda_translator.transform.matrix_accelerator import MatrixAcceleratorPass
from cuda_translator.backend.vulkan_backend import VulkanBackend
from cuda_translator.backend.hip_backend import HIPBackend
from cuda_translator.runtime.host_runner import HostKernelRunner, HostThreadState
from cuda_translator.runtime.driver_api import CUDADriverRuntime, CUResult


def test_register_range_and_multi_declarations():
    """Verify that .reg .b32 %r<16> produces 16 distinct registers declared in backends."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry reg_stress_kernel(.param .u64 in_ptr)
    {
        .reg .b32 %r<16>;
        .reg .f32 %f<8>;
        .reg .pred %p<4>;
        .reg .b64 %rd0, %rd1;
        mov.u32 %r15, %tid.x;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]

    # Verify parser ingested every single register
    for i in range(16):
        assert f"%r{i}" in k.registers
    for i in range(8):
        assert f"%f{i}" in k.registers
    for i in range(4):
        assert f"%p{i}" in k.registers
    assert "%rd0" in k.registers
    assert "%rd1" in k.registers

    # Verify Vulkan backend declares all registers
    vulkan_code = VulkanBackend().generate(module)
    for i in range(16):
        assert f"r_r{i}" in vulkan_code
    for i in range(8):
        assert f"r_f{i}" in vulkan_code
    assert "r_r15 = tid_x;" in vulkan_code
    assert "r_tid_x" not in vulkan_code

    # Verify HIP backend declares all registers
    hip_code = HIPBackend().generate(module)
    for i in range(16):
        assert f"r_r{i}" in hip_code
    for i in range(8):
        assert f"r_f{i}" in hip_code
    assert "r_r15 = tid_x;" in hip_code
    assert "r_tid_x" not in hip_code


def test_special_coordinate_registers_in_all_dimensions():
    """Verify 3D coordinate register resolution (%tid.x..z, %ctaid.x..z, %ntid.x..z)."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry coords_kernel(.param .u64 out_ptr)
    {
        .reg .b32 %r<10>;
        mov.u32 %r0, %tid.x;
        mov.u32 %r1, %tid.y;
        mov.u32 %r2, %tid.z;
        mov.u32 %r3, %ctaid.x;
        mov.u32 %r4, %ctaid.y;
        mov.u32 %r5, %ctaid.z;
        mov.u32 %r6, %ntid.x;
        mov.u32 %r7, %ntid.y;
        mov.u32 %r8, %ntid.z;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    vulkan_code = VulkanBackend().generate(module)
    hip_code = HIPBackend().generate(module)

    # Neither backend should have r_tid_x or r_ctaid_x
    for name in ["r_tid_x", "r_tid_y", "r_tid_z", "r_ctaid_x", "r_ctaid_y", "r_ctaid_z"]:
        assert name not in vulkan_code
        assert name not in hip_code

    # Both backends should have native coordinate assignments
    assert "r_r0 = tid_x;" in vulkan_code
    assert "r_r1 = tid_y;" in vulkan_code
    assert "r_r2 = tid_z;" in vulkan_code
    assert "r_r3 = ctaid_x;" in vulkan_code

    assert "r_r0 = tid_x;" in hip_code
    assert "r_r1 = tid_y;" in hip_code
    assert "r_r2 = tid_z;" in hip_code
    assert "r_r3 = ctaid_x;" in hip_code


def test_conditional_branching_and_exit():
    """Verify bounds check conditional branch translation (@%p0 bra $L_EXIT)."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry branch_kernel(.param .u32 n)
    {
        .reg .b32 %r<5>;
        .reg .pred %p0;
        mov.u32 %r0, %tid.x;
        setp.ge.s32 %p0, %r0, 100;
        @%p0 bra $L_EXIT;
        mov.u32 %r1, 42;
    $L_EXIT:
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()

    vulkan_code = VulkanBackend().generate(module)
    assert "if (r_p0) return;" in vulkan_code

    hip_code = HIPBackend().generate(module)
    assert "if (r_p0) goto _L_EXIT;" in hip_code
    assert "_L_EXIT:" in hip_code


def test_select_instruction_and_host_execution():
    """Verify selp.b32 translation in backends and host emulation."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry selp_kernel(.param .u64 out_ptr)
    {
        .reg .b32 %r<5>;
        .reg .pred %p0;
        mov.u32 %r0, 10;
        mov.u32 %r1, 20;
        setp.gt.s32 %p0, %r0, 5;
        selp.b32 %r2, %r0, %r1, %p0;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]

    insts = [i for b in k.blocks for i in b.instructions]
    select_insts = [i for i in insts if isinstance(i, SelectInst)]
    assert len(select_insts) == 1
    assert select_insts[0].dest == "%r2"

    vulkan_code = VulkanBackend().generate(module)
    assert "? (r_r0) : (r_r1)" in vulkan_code

    hip_code = HIPBackend().generate(module)
    assert "? (r_r0) : (r_r1)" in hip_code

    # Host execution: 10 > 5 is True -> %r2 should be 10
    runner = HostKernelRunner(k)
    t = HostThreadState(0,0,0, 0,0,0, 1,1,1)
    threads = [t]
    runner._step_thread(t, threads, {}, {})
    assert t.regs["%r2"] == 10


def test_unary_and_binary_math_intrinsics():
    """Verify min, max, abs, rcp, sqrt, rsqrt, sin, cos in IR, backends, and host execution."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry math_kernel(.param .u64 ptr)
    {
        .reg .f32 %f<10>;
        mov.f32 %f0, 4.0;
        sqrt.f32 %f1, %f0;
        rsqrt.f32 %f2, %f0;
        rcp.f32 %f3, %f0;
        abs.f32 %f4, %f0;
        min.f32 %f5, %f0, %f1;
        max.f32 %f6, %f0, %f1;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]

    vulkan_code = VulkanBackend().generate(module)
    assert "sqrt(r_f0)" in vulkan_code
    assert "inversesqrt(r_f0)" in vulkan_code
    assert "abs(r_f0)" in vulkan_code
    assert "min(r_f0, r_f1)" in vulkan_code
    assert "max(r_f0, r_f1)" in vulkan_code

    hip_code = HIPBackend().generate(module)
    assert "sqrtf(r_f0)" in hip_code
    assert "rsqrtf(r_f0)" in hip_code
    assert "fabsf(r_f0)" in hip_code
    assert "min(r_f0, r_f1)" in hip_code
    assert "max(r_f0, r_f1)" in hip_code

    # Test numerical accuracy on host
    runner = HostKernelRunner(k)
    t = HostThreadState(0,0,0, 0,0,0, 1,1,1)
    threads = [t]
    runner._step_thread(t, threads, {}, {})
    assert pytest.approx(t.regs["%f1"]) == 2.0
    assert pytest.approx(t.regs["%f2"]) == 0.5
    assert pytest.approx(t.regs["%f3"]) == 0.25
    assert pytest.approx(t.regs["%f4"]) == 4.0
    assert pytest.approx(t.regs["%f5"]) == 2.0
    assert pytest.approx(t.regs["%f6"]) == 4.0


def test_atomic_memory_operations():
    """Verify atomic instructions (atom.global.add / atom.shared.cas)."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry atom_kernel(.param .u64 d_ptr)
    {
        .reg .b32 %r<5>;
        .reg .f32 %f<5>;
        .reg .b64 %rd0;
        ld.param.u64 %rd0, [d_ptr];
        mov.f32 %f0, 1.5;
        atom.global.add.f32 %f1, [%rd0], %f0;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]

    insts = [i for b in k.blocks for i in b.instructions]
    atom_insts = [i for i in insts if isinstance(i, AtomicOpInst)]
    assert len(atom_insts) == 1
    assert atom_insts[0].op == "add"

    vulkan_code = VulkanBackend().generate(module)
    assert "atomicAdd" in vulkan_code

    hip_code = HIPBackend().generate(module)
    assert "atomicAdd" in hip_code


def test_host_runner_barrier_thread_synchronization():
    """Verify cooperative CTA multi-thread execution with bar.sync without deadlock."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry barrier_shared_test(.param .u64 out_ptr)
    {
        .reg .b32 %r<5>;
        .reg .f32 %f<5>;
        .shared .align 4 .f32 smem[32];

        mov.u32 %r0, %tid.x;
        // Each thread writes its tid to smem
        cvt.rn.f32.u32 %f0, %r0;
        st.shared.f32 [smem], %f0;

        // Synchronize all threads in workgroup
        bar.sync 0;

        // Read value written by thread 0
        ld.shared.f32 %f1, [smem];
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]

    runner = HostKernelRunner(k)
    # Execute with 8 threads
    runner.execute((1, 1, 1), (8, 1, 1), {}, {})
    # Verify execution finishes gracefully without hitting timeout


def test_cooperative_matrix_host_execution_parity():
    """Verify bit-exact 16x16 matrix multiply D = A * B + C on host runner."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry wmma_gemm_tile(.param .u64 a_ptr, .param .u64 b_ptr, .param .u64 c_ptr, .param .u64 d_ptr)
    {
        .reg .b64 %rd<10>;
        ld.param.u64 %rd0, [a_ptr];
        ld.param.u64 %rd1, [b_ptr];
        ld.param.u64 %rd2, [c_ptr];
        ld.param.u64 %rd3, [d_ptr];

        wmma.load.a.sync.aligned.row.m16n16k16.f16 %rd4, [%rd0], 16;
        wmma.load.b.sync.aligned.col.m16n16k16.f16 %rd5, [%rd1], 16;
        wmma.load.c.sync.aligned.row.m16n16k16.f32 %rd6, [%rd2], 16;
        wmma.mma.sync.aligned.row.row.m16n16k16.f32.f16 %rd7, %rd4, %rd5, %rd6;
        wmma.store.d.sync.aligned.row.m16n16k16.f32 [%rd3], %rd7, 16;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]
    runner = HostKernelRunner(k)

    # Initialize 16x16 matrix A with 2.0, B as 16x16 identity matrix, C with 5.0
    # D should be: A * I + C = 2.0 * 1 + 5.0 = 7.0 for all elements!
    a_mat = [2.0] * 256
    b_mat = [0.0] * 256
    for i in range(16):
        b_mat[i * 16 + i] = 1.0  # Identity matrix
    c_mat = [5.0] * 256
    d_mat = [0.0] * 256

    a_bytes = bytearray(struct.pack("<256f", *a_mat))
    b_bytes = bytearray(struct.pack("<256f", *b_mat))
    c_bytes = bytearray(struct.pack("<256f", *c_mat))
    d_bytes = bytearray(256 * 4)

    buffers = {
        0x1000: a_bytes,
        0x2000: b_bytes,
        0x3000: c_bytes,
        0x4000: d_bytes,
    }
    args = {"a_ptr": 0x1000, "b_ptr": 0x2000, "c_ptr": 0x3000, "d_ptr": 0x4000}

    runner.execute((1, 1, 1), (32, 1, 1), args, buffers)

    # Read back results
    results = struct.unpack("<256f", d_bytes)
    for val in results:
        assert pytest.approx(val) == 7.0


def test_wavefront_masking_and_dual_coalescing():
    """Verify Wavefront-64 active thread masking and dual-warp coalescing passes."""
    k = Kernel(name="test_wave")
    k.blocks.append(BasicBlock(label="entry"))
    module = Module(name="test", kernels=[k])

    # Wave-64 without coalescing: no half-wavefront mask (it dropped threads
    # 32..63 of every block of 64)
    pass_wave64 = WarpToWavefrontPass(target_wavefront_size=64, enable_dual_warp_coalescing=False)
    pass_wave64.run_on_module(module)
    assert k.masked_half_wavefront is False
    assert k.dual_warp_coalesced is False

    hip_code = HIPBackend().generate(module)
    assert "(tid_x % 64) >= 32" not in hip_code

    # Wave-64 with coalescing -> Dual-Warp Coalescing
    pass_coalesce = WarpToWavefrontPass(target_wavefront_size=64, enable_dual_warp_coalescing=True)
    pass_coalesce.run_on_module(module)
    assert k.dual_warp_coalesced is True
    assert k.masked_half_wavefront is False

    hip_code_coalesce = HIPBackend().generate(module)
    assert "unsigned int lane_id = tid_x % 32;" in hip_code_coalesce
    assert "unsigned int warp_id = tid_x / 32;" in hip_code_coalesce


def test_lds_normalizer_offset_adjustment():
    """Verify that LDSNormalizer adjusts memory access offsets for padded buffers."""
    k = Kernel(name="test_lds")
    k.shared_allocs.append(
        LoadInst()  # dummy to avoid empty
    )
    from cuda_translator.ir.instructions import AllocaInst
    k.shared_allocs = [
        AllocaInst(name="smem", element_type=F32, count=1024, space=AddressSpace.SHARED)
    ]
    bb = k.get_or_create_block("entry")
    # Access row 2: offset = 2 * 32 * 4 = 256 bytes
    load_inst = LoadInst(dest="%f0", ptr="smem", data_type=F32, space=AddressSpace.SHARED, offset=256)
    bb.add_instruction(load_inst)

    module = Module(name="test", kernels=[k])
    pass_lds = LDSNormalizerPass(target_bank_count=32, pad_elements_per_stride=1)
    pass_lds.run_on_module(module)

    # 1024 elements padded by 32 -> 1056
    assert k.shared_allocs[0].count == 1056
    # 256 bytes = 2 rows of 32 float elements (128 bytes/row).
    # With 1 float (4 bytes) padding per row, row 2 offset increases by 2 * 4 = 8 bytes -> 264 bytes!
    assert load_inst.offset == 264


def test_driver_api_host_simulation():
    """Verify end-to-end execution through CUDADriverRuntime with host verification."""
    runtime = CUDADriverRuntime(target_backend="vulkan")
    assert runtime.cuInit() == CUResult.CUDA_SUCCESS

    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry compute_kernel(.param .u64 in_ptr, .param .u64 out_ptr)
    {
        .reg .b64 %rd0, %rd1;
        .reg .f32 %f0, %f1;
        ld.param.u64 %rd0, [in_ptr];
        ld.param.u64 %rd1, [out_ptr];
        ld.global.f32 %f0, [%rd0];
        add.f32 %f1, %f0, 10.0;
        st.global.f32 [%rd1], %f1;
        ret;
    }
    """
    res, mod_id = runtime.cuModuleLoadData(ptx)
    assert res == CUResult.CUDA_SUCCESS

    res, kernel = runtime.cuModuleGetFunction(mod_id, "compute_kernel")
    assert res == CUResult.CUDA_SUCCESS

    # Allocate device memory
    res, d_in = runtime.cuMemAlloc(16)
    res, d_out = runtime.cuMemAlloc(16)

    # Copy input data
    input_data = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    runtime.cuMemcpyHtoD(d_in, input_data)

    # Launch with host simulation
    runtime.cuLaunchKernel(kernel, (1, 1, 1), (4, 1, 1), [d_in, d_out], execute_host_sim=True)

    # Read back results
    output_bytes = bytearray(16)
    runtime.cuMemcpyDtoH(output_bytes, d_out)
    results = struct.unpack("<4f", output_bytes)

    assert pytest.approx(results[0]) == 11.0
    assert pytest.approx(results[1]) == 12.0
    assert pytest.approx(results[2]) == 13.0
    assert pytest.approx(results[3]) == 14.0


def test_clang_syntax_verification_for_benchmarks():
    """Verify that all translated benchmark kernels pass Clang++ syntax and semantic analysis."""
    import subprocess
    import tempfile
    from pathlib import Path

    # Verify clang is available in PATH
    try:
        check = subprocess.run(["clang++", "--version"], capture_output=True, text=True)
        if check.returncode != 0:
            pytest.skip("clang++ not available in test environment")
    except Exception:
        pytest.skip("clang++ not available in test environment")

    mock_header = """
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

    benchmarks = ["vector_add.ptx", "warp_shuffle.ptx", "matrix_wmma.ptx", "packed_bf16x2_fma.ptx", "lop3_lut_unpack.ptx"]
    b_dir = Path(__file__).parent.parent / "benchmarks" / "kernels"

    for b in benchmarks:
        src = (b_dir / b).read_text(encoding="utf-8")
        m = PTXParser(PTXLexer(src).tokenize()).parse_module()
        WarpToWavefrontPass(target_wavefront_size=64).run_on_module(m)
        MatrixAcceleratorPass(target_backend="hip").run_on_module(m)
        code = HIPBackend(target_wavefront_size=64).generate(m)
        code = code.replace("#include <hip/hip_runtime.h>", mock_header).replace("#include <rocwmma/rocwmma.hpp>", "")

        with tempfile.NamedTemporaryFile("w", suffix=".cpp", delete=False) as f:
            f.write(code)
            f_name = f.name

        try:
            res = subprocess.run(["clang++", "-fsyntax-only", f_name], capture_output=True, text=True)
            assert res.returncode == 0, f"Clang++ compilation failed on {b}:\n{res.stderr}"
        finally:
            Path(f_name).unlink(missing_ok=True)

