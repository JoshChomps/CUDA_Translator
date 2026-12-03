"""Comprehensive Speed & Execution Optimization Test Suite.

Verifies:
1. RegisterCompactorPass: Liveness analysis, dead register clearing, and register reuse
   across disjoint lifetimes, minimizing register pressure and boosting warp occupancy.
2. SharedCounterAtomicPass: Aggregating fine-grained global atomics into high-speed on-chip
   shared counters (LDS / VMEM) with workgroup leader commit, slashing global VRAM contention.
3. MemoryCoalescingPass: Widening narrow 32-bit roads into 64-bit and 128-bit vector highways
   (v2/v4), saturating the GPU memory bus.
4. DeadCodeEliminationPass: Removing redundant no-op moves and dead definitions.
5. Host simulator throughput and execution speed with precomputed coordinate indices.
"""

import math
import struct
import time
import subprocess
import tempfile
from pathlib import Path
import pytest

from cuda_translator.frontend.ptx_lexer import PTXLexer
from cuda_translator.frontend.ptx_parser import PTXParser
from cuda_translator.ir.module import Module, Kernel, BasicBlock
from cuda_translator.ir.instructions import (
    LoadInst, StoreInst, BinaryOpInst, ConvertInst, AtomicOpInst,
    CompareInst, BarrierInst, ReturnInst
)
from cuda_translator.ir.types import F32, B32, U32, VectorType, AddressSpace
from cuda_translator.transform.optimizer import (
    RegisterCompactorPass,
    SharedCounterAtomicPass,
    MemoryCoalescingPass,
    DeadCodeEliminationPass,
    ExecutionOptimizerPass
)
from cuda_translator.backend.vulkan_backend import VulkanBackend
from cuda_translator.backend.hip_backend import HIPBackend
from cuda_translator.backend.tpu_backend import TPUBackend
from cuda_translator.runtime.host_runner import HostKernelRunner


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

static inline void __syncthreads() {}
static inline unsigned int atomicAdd(unsigned int* address, unsigned int val) { return *address += val; }
static inline int atomicAdd(int* address, int val) { return *address += val; }
static inline float atomicAdd(float* address, float val) { return *address += val; }
"""


def verify_with_clang(hip_code: str) -> None:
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
        assert res.returncode == 0, f"Clang++ compilation failed:\n{res.stderr}\n\nGenerated code:\n{code}"
    finally:
        Path(f_name).unlink(missing_ok=True)


def test_register_compactor_reuses_disjoint_lifetimes():
    """Verify RegisterCompactorPass maps disjoint register intervals to shared slots, slashing register pressure."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry reg_opt_kernel(.param .u64 in_ptr, .param .u64 out_ptr)
    {
        .reg .b64 %rd0, %rd1;
        .reg .b32 %r0, %r1, %r2, %r10, %r11, %r20, %r21;
        ld.param.u64 %rd0, [in_ptr];
        ld.param.u64 %rd1, [out_ptr];

        // Interval 1: %r10, %r11 live only in instructions 3..5
        mov.u32 %r10, 10;
        mov.u32 %r11, 20;
        add.s32 %r0, %r10, %r11; // %r10, %r11 die here

        // Interval 2: %r20, %r21 live in instructions 6..8 (disjoint from %r10, %r11)
        mov.u32 %r20, 30;
        mov.u32 %r21, 40;
        add.s32 %r1, %r20, %r21; // %r20, %r21 die here

        add.s32 %r2, %r0, %r1;
        st.global.u32 [%rd1], %r2;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]
    initial_reg_count = len(k.registers)
    assert "%r10" in k.registers
    assert "%r20" in k.registers

    # Run register compaction
    RegisterCompactorPass().run_on_module(module)

    # %r20 and %r21 should have been collapsed into the freed slots of %r10 and %r11
    assert len(k.registers) < initial_reg_count

    # Verify target backends compile cleanly
    hip_code = HIPBackend().generate(module)
    verify_with_clang(hip_code)

    vulkan_code = VulkanBackend().generate(module)
    assert "data_out_ptr[global_idx]" in vulkan_code
    assert "%r20" not in k.registers
    assert "%r21" not in k.registers


def test_memory_coalescing_widens_roads_to_128bit_vector_highways():
    """Verify MemoryCoalescingPass combines 4 adjacent 32-bit loads into a 128-bit vector highway (v4.f32)."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry highway_kernel(.param .u64 in_ptr, .param .u64 out_ptr)
    {
        .reg .b64 %rd0, %rd1;
        .reg .f32 %f0, %f1, %f2, %f3;
        ld.param.u64 %rd0, [in_ptr];
        ld.param.u64 %rd1, [out_ptr];

        // Four contiguous 32-bit scalar loads
        ld.global.f32 %f0, [%rd0 + 0];
        ld.global.f32 %f1, [%rd0 + 4];
        ld.global.f32 %f2, [%rd0 + 8];
        ld.global.f32 %f3, [%rd0 + 12];

        // Four contiguous 32-bit scalar stores
        st.global.f32 [%rd1 + 0], %f0;
        st.global.f32 [%rd1 + 4], %f1;
        st.global.f32 [%rd1 + 8], %f2;
        st.global.f32 [%rd1 + 12], %f3;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]

    # Pre-coalescing: 4 separate LoadInsts and 4 separate StoreInsts
    load_insts = [i for i in k.blocks[0].instructions if isinstance(i, LoadInst) and i.space == AddressSpace.GLOBAL]
    store_insts = [i for i in k.blocks[0].instructions if isinstance(i, StoreInst) and i.space == AddressSpace.GLOBAL]
    assert len(load_insts) == 4
    assert len(store_insts) == 4

    # Run Memory Coalescing
    MemoryCoalescingPass().run_on_module(module)

    # Post-coalescing: 1 wide 128-bit vector load and 1 wide 128-bit vector store
    coalesced_loads = [i for i in k.blocks[0].instructions if isinstance(i, LoadInst) and i.space == AddressSpace.GLOBAL]
    coalesced_stores = [i for i in k.blocks[0].instructions if isinstance(i, StoreInst) and i.space == AddressSpace.GLOBAL]
    assert len(coalesced_loads) == 1
    assert len(coalesced_stores) == 1

    fused_load = coalesced_loads[0]
    assert isinstance(fused_load.data_type, VectorType)
    assert fused_load.data_type.count == 4
    assert fused_load.dest == "{%f0, %f1, %f2, %f3}"

    fused_store = coalesced_stores[0]
    assert isinstance(fused_store.data_type, VectorType)
    assert fused_store.data_type.count == 4
    assert fused_store.src == "{%f0, %f1, %f2, %f3}"

    # Verify HIP and Vulkan code generation
    hip_code = HIPBackend().generate(module)
    assert "float4" in hip_code
    verify_with_clang(hip_code)

    vulkan_code = VulkanBackend().generate(module)
    assert "vec4" in vulkan_code


def test_shared_counter_atomic_aggregation():
    """Verify SharedCounterAtomicPass transforms global atomics into shared memory counters with leader commit."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry atomic_kernel(.param .u64 counter_ptr)
    {
        .reg .b64 %rd0;
        .reg .u32 %r0, %old;
        ld.param.u64 %rd0, [counter_ptr];
        mov.u32 %r0, 1;
        atom.global.add.u32 %old, [%rd0], %r0;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]

    # Pre-optimization: no shared allocations
    assert len(k.shared_allocs) == 0

    # Run Shared Counter Atomic Optimization
    SharedCounterAtomicPass().run_on_module(module)

    # Post-optimization: an on-chip shared atomic counter is allocated
    assert len(k.shared_allocs) >= 1
    assert any(a.name == "smem_shared_atomic_counter" for a in k.shared_allocs)

    # Instructions contain local accumulation into shared counter, barrier, and leader commit
    instructions = k.blocks[0].instructions
    op_types = [type(i) for i in instructions]
    assert BarrierInst in op_types
    assert CompareInst in op_types

    # Verify HIP and Vulkan emission
    hip_code = HIPBackend().generate(module)
    assert "smem_shared_atomic_counter" in hip_code
    assert "__syncthreads()" in hip_code
    verify_with_clang(hip_code)


def test_dead_code_elimination_removes_noop_moves():
    """Verify DeadCodeEliminationPass strips redundant self-moves and dead definitions."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry dce_kernel(.param .u64 in_ptr)
    {
        .reg .b32 %r0, %r1;
        mov.u32 %r0, %r0; // redundant self-move no-op
        mov.u32 %r1, %r0;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]
    assert len(k.blocks[0].instructions) == 3

    DeadCodeEliminationPass().run_on_module(module)

    # The redundant self-move should be removed
    assert len(k.blocks[0].instructions) == 2
    assert not any(isinstance(i, ConvertInst) and i.dest == i.src for i in k.blocks[0].instructions)


def test_host_simulator_execution_throughput():
    """Verify high-throughput execution in HostKernelRunner with cached coordinates and buffer ranges."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry throughput_kernel(
        .param .u64 in_ptr,
        .param .u64 out_ptr
    )
    {
        .reg .b64 %rd0, %rd1;
        .reg .f32 %val, %res;
        ld.param.u64 %rd0, [in_ptr];
        ld.param.u64 %rd1, [out_ptr];
        ld.global.f32 %val, [%rd0];
        add.f32 %res, %val, 1.0;
        st.global.f32 [%rd1], %res;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    k = module.kernels[0]

    # Benchmark with 128 threads (4 CTAs x 32 threads)
    num_threads = 128
    in_buf = bytearray(num_threads * 4)
    out_buf = bytearray(num_threads * 4)
    for i in range(num_threads):
        struct.pack_into("<f", in_buf, i * 4, float(i))

    runner = HostKernelRunner(k)
    t0 = time.perf_counter()
    runner.execute(grid_dim=(4, 1, 1), block_dim=(32, 1, 1),
                   args={"in_ptr": 0x1000, "out_ptr": 0x2000},
                   memory_buffers={0x1000: in_buf, 0x2000: out_buf})
    elapsed = time.perf_counter() - t0

    # Ensure all 128 threads completed with exact arithmetic correctness
    for i in range(num_threads):
        res = struct.unpack_from("<f", out_buf, i * 4)[0]
        assert math.isclose(res, i + 1.0, rel_tol=1e-5)

    # Simulation must complete rapidly (well under 50ms)
    assert elapsed < 0.05, f"Simulation took {elapsed:.4f}s, expected < 0.05s"
