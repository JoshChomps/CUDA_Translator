"""Comprehensive tests for research adoptions, security bounds, and speed optimizations.

Covers:
1. ZLUDA-inspired `.nv_fatbin` & ELF packing/unpacking + security bounds (zlib bomb, corrupt headers, CUBIN rejection).
2. SCALE-inspired CUDA inline `asm(...)` PTX extraction and host simulation.
3. Mesa NAK / MaxAs-inspired `Lop3SynthesisPass` + mutation-safety guards.
4. Mesa NAK / MaxAs-inspired `ScoreboardAndReusePass` latency hiding & coalescing enablement.
5. CuPBoP-inspired `HostKernelRunner` infinite-loop watchdog & O(1) block index lookup.
6. tinygrad-inspired QMD launch descriptor cache hit tracking & isolation.
7. Bounded multi-block CFG state-machine lowering (`_pc`/`_step < 10000`) in Vulkan & TPU backends.
8. Security-hardened C interceptor allocation table, integer overflow, copy bounds & double-free guards via clang DLL + ctypes.
9. Holistic end-to-end ELF `.nv_fatbin` -> IR passes -> QMD cache -> host/Vulkan/HIP/TPU pipeline verification.
"""
from __future__ import annotations

import ctypes
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest

from cuda_translator.backend.hip_backend import HIPBackend
from cuda_translator.backend.tpu_backend import TPUBackend
from cuda_translator.backend.vulkan_backend import VulkanBackend
from cuda_translator.frontend.fatbin_unpacker import (
    FATBIN_FLAG_COMPRESSED,
    FATBIN_KIND_ELF,
    FATBIN_MAGIC,
    MAX_CONTAINER_BYTES,
    FatbinSecurityError,
    extract_inline_ptx_kernel,
    pack_fatbin_container,
    unpack_ptx_source,
)
from cuda_translator.frontend.ptx_lexer import PTXLexer
from cuda_translator.frontend.ptx_parser import PTXParser
from cuda_translator.ir.instructions import (
    BarrierInst,
    BinaryOpInst,
    BranchInst,
    LoadInst,
    Lop3Inst,
    ReturnInst,
    StoreInst,
    UnaryOpInst,
)
from cuda_translator.ir.module import BasicBlock, Kernel, KernelParam, Module
from cuda_translator.ir.types import AddressSpace, B32, F32, PRED, U32, U64, VectorType
from cuda_translator.runtime.driver_api import CUDADriverRuntime, CUResult, QMDDescriptor
from cuda_translator.runtime.host_runner import HostKernelRunner
from cuda_translator.transform.optimizer import (
    ExecutionOptimizerPass,
    Lop3SynthesisPass,
    ScoreboardAndReusePass,
)


def _wrap_in_minimal_elf64_nv_fatbin(fatbin_bytes: bytes) -> bytes:
    """Construct a valid minimal ELF64 object containing a `.nv_fatbin` section."""
    shstrtab = b"\x00.shstrtab\x00.nv_fatbin\x00"
    ehdr_size = 64
    shstr_off = ehdr_size
    fatbin_off = shstr_off + len(shstrtab)
    shoff = fatbin_off + len(fatbin_bytes)

    # ELF64 header
    e_ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + (b"\x00" * 8)
    ehdr = e_ident + struct.pack(
        "<HHIQQQIHHHHHH",
        1,          # e_type = ET_REL
        190,        # e_machine = EM_CUDA
        1,          # e_version
        0,          # e_entry
        0,          # e_phoff
        shoff,      # e_shoff
        0,          # e_flags
        ehdr_size,  # e_ehsize
        0, 0,       # e_phentsize, e_phnum
        64,         # e_shentsize
        3,          # e_shnum (NULL, .shstrtab, .nv_fatbin)
        1,          # e_shstrndx
    )

    sh_null = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    sh_str = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)
    sh_fat = struct.pack("<IIQQQQIIQQ", 11, 1, 0, 0, fatbin_off, len(fatbin_bytes), 0, 0, 8, 0)
    return ehdr + shstrtab + fatbin_bytes + sh_null + sh_str + sh_fat


SAMPLE_BITWISE_PTX = """
.version 7.8
.target sm_80
.address_size 64

.visible .entry vec_inc(
    .param .u64 in_ptr,
    .param .u64 out_ptr
)
{
    .reg .u64 %rd<4>;
    .reg .u32 %r<6>;
    ld.param.u64 %rd0, [in_ptr];
    ld.param.u64 %rd1, [out_ptr];
    mov.u32 %r0, %tid.x;
    mul.lo.u32 %r1, %r0, 4;
    cvt.u64.u32 %rd2, %r1;
    add.u64 %rd0, %rd0, %rd2;
    add.u64 %rd1, %rd1, %rd2;
    ld.global.u32 %r2, [%rd0];
    add.u32 %r3, %r2, 7;
    st.global.u32 [%rd1], %r3;
    ret;
}
"""


# 1. Valid Fatbin Packing/Unpacking + ELF Extraction + Driver Runtime Execution
def test_fatbin_unpack_valid_compressed_and_uncompressed():
    for compress in (False, True):
        blob = pack_fatbin_container(SAMPLE_BITWISE_PTX, compress=compress)
        assert unpack_ptx_source(blob) == SAMPLE_BITWISE_PTX

    elf_blob = _wrap_in_minimal_elf64_nv_fatbin(pack_fatbin_container(SAMPLE_BITWISE_PTX, compress=True))
    assert unpack_ptx_source(elf_blob) == SAMPLE_BITWISE_PTX

    rt = CUDADriverRuntime(target_backend="vulkan")
    assert rt.cuInit(0) == CUResult.CUDA_SUCCESS
    res, mod_id = rt.cuModuleLoadData(elf_blob)
    assert res == CUResult.CUDA_SUCCESS and mod_id is not None

    res, kern = rt.cuModuleGetFunction(mod_id, "vec_inc")
    assert res == CUResult.CUDA_SUCCESS and kern is not None

    _, d_in = rt.cuMemAlloc(16)
    _, d_out = rt.cuMemAlloc(16)
    in_vals = np.array([10, 20, 30, 40], dtype=np.uint32)
    assert rt.cuMemcpyHtoD(d_in, in_vals.tobytes()) == CUResult.CUDA_SUCCESS

    assert rt.cuLaunchKernel(kern, (1, 1, 1), (4, 1, 1), [d_in, d_out], execute_host_sim=True) == CUResult.CUDA_SUCCESS
    out_buf = bytearray(16)
    assert rt.cuMemcpyDtoH(out_buf, d_out) == CUResult.CUDA_SUCCESS
    out_vals = np.frombuffer(out_buf, dtype=np.uint32)
    np.testing.assert_array_equal(out_vals, np.array([17, 27, 37, 47], dtype=np.uint32))


# 2. Fatbin Security Guards (Decompression Bombs, Corrupt Headers, CUBIN-only Rejection)
def test_fatbin_security_rejects_decompression_bomb_and_corrupt_headers():
    # Craft >32x zlib decompression bomb (with forged small declared uncompressed_size)
    huge_text = ("// padding\n" * 40000).encode("utf-8")
    bomb_comp = zlib.compress(huge_text, level=9)
    assert len(huge_text) > len(bomb_comp) * 32

    pad_len = (-len(bomb_comp)) % 8
    padded = bomb_comp + (b"\x00" * pad_len)
    forged_entry_hdr = struct.pack(
        "<HHIIIIIHHIIIQQQ",
        1, 0x0101, 64, len(padded), 0, len(bomb_comp), 0, 0, 1, 80, 0, 0,
        FATBIN_FLAG_COMPRESSED, 1024, 0,  # Lie about uncompressed_size=1024
    )
    forged_outer = struct.pack("<IHHQ", FATBIN_MAGIC, 1, 16, len(forged_entry_hdr) + len(padded))
    bomb_blob = forged_outer + forged_entry_hdr + padded

    with pytest.raises(FatbinSecurityError):
        unpack_ptx_source(bomb_blob)

    # Oversized outer container rejection
    with pytest.raises(FatbinSecurityError):
        unpack_ptx_source(b"\x00" * (MAX_CONTAINER_BYTES + 1))

    # Truncated header, bad magic, CUBIN-only
    for bad in (
        b"\x50\xed\x55\xba\x01\x00",
        b"\xde\xad\xbe\xef" + b"\x00" * 32,
        pack_fatbin_container(b"\x7fELF_CUBIN_ONLY", kind=FATBIN_KIND_ELF, compress=False),
    ):
        with pytest.raises(FatbinSecurityError):
            unpack_ptx_source(bad)

    rt = CUDADriverRuntime()
    rt.cuInit(0)
    for invalid_img in (bomb_blob, b"\xde\xad\xbe\xef" * 8, "not valid ptx code"):
        err, mid = rt.cuModuleLoadData(invalid_img)
        assert err == CUResult.CUDA_ERROR_INVALID_IMAGE
        assert mid is None


# 3. SCALE-inspired Inline PTX asm(...) Extraction & Host Execution
def test_inline_ptx_asm_extraction_and_execution():
    cuda_cpp = """
    __device__ void mix_bits(unsigned int &out, unsigned int a, unsigned int b, unsigned int c) {
        asm volatile(
            "add.u32 %0, %1, %2;\\n\\t"
            "xor.b32 %0, %0, %3;"
            : "=r"(out)
            : "r"(a), "r"(b), "r"(c)
            : "cc"
        );
    }
    """
    extracted_ptx = extract_inline_ptx_kernel(cuda_cpp, kernel_name="inline_mix_bits")
    mod = PTXParser(PTXLexer(extracted_ptx).tokenize()).parse_module()
    kern = mod.kernels[0]
    assert kern.name == "inline_mix_bits"

    out_buf = bytearray(4)
    runner = HostKernelRunner(kern)
    a, b, c = 0x12345678, 0x00001111, 0xF0F0F0F0
    expected = ((a + b) ^ c) & 0xFFFFFFFF

    args = {
        kern.params[0].name: 0x1000,
        kern.params[1].name: a,
        kern.params[2].name: b,
        kern.params[3].name: c,
    }
    runner.execute((1, 1, 1), (1, 1, 1), args, {0x1000: out_buf})
    got = struct.unpack("<I", out_buf)[0]
    assert got == expected


# 4. Mesa NAK / MaxAs-inspired Lop3SynthesisPass Accuracy & Mutation Safety
def test_lop3_synthesis_pass_accuracy_and_mutation_guard():
    # Kernel 1: 4-instruction bitwise blend (~a & c) | (a & b) -> 1 Lop3Inst
    k_blend = Kernel(
        name="bitwise_blend",
        params=[
            KernelParam("a", U32, False),
            KernelParam("b", U32, False),
            KernelParam("c", U32, False),
            KernelParam("out_ptr", U64, True),
        ],
        registers={
            "%r_a": B32, "%r_b": B32, "%r_c": B32,
            "%t1": B32, "%t2": B32, "%t3": B32, "%r_out": B32, "%rd_out": U64,
        },
        blocks=[BasicBlock(
            label="entry",
            instructions=[
                LoadInst(dest="%rd_out", ptr="out_ptr", data_type=U64, space=AddressSpace.PARAM),
                LoadInst(dest="%r_a", ptr="a", data_type=B32, space=AddressSpace.PARAM),
                LoadInst(dest="%r_b", ptr="b", data_type=B32, space=AddressSpace.PARAM),
                LoadInst(dest="%r_c", ptr="c", data_type=B32, space=AddressSpace.PARAM),
                BinaryOpInst(dest="%t1", op="and", src1="%r_a", src2="%r_b", data_type=B32),
                UnaryOpInst(dest="%t2", op="not", src="%r_a", data_type=B32),
                BinaryOpInst(dest="%t3", op="and", src1="%t2", src2="%r_c", data_type=B32),
                BinaryOpInst(dest="%r_out", op="or", src1="%t1", src2="%t3", data_type=B32),
                StoreInst(ptr="%rd_out", src="%r_out", data_type=B32, space=AddressSpace.GLOBAL),
                ReturnInst(),
            ],
        )],
    )

    import copy
    k_orig = copy.deepcopy(k_blend)
    Lop3SynthesisPass().run_on_kernel(k_blend)
    lop3_insts = [i for i in k_blend.blocks[0].instructions if isinstance(i, Lop3Inst)]
    assert len(lop3_insts) == 1
    assert len(k_blend.blocks[0].instructions) == 7  # 4 bitwise ops collapsed into 1 Lop3Inst

    for a, b, c in [(0, 0, 0), (0xAAAAAAAA, 0x12345678, 0x87654321), (0xFFFFFFFF, 0x0F0F0F0F, 0xF0F0F0F0)]:
        out0, out1 = bytearray(4), bytearray(4)
        HostKernelRunner(k_orig).execute((1, 1, 1), (1, 1, 1), {"a": a, "b": b, "c": c, "out_ptr": 0x1000}, {0x1000: out0})
        HostKernelRunner(k_blend).execute((1, 1, 1), (1, 1, 1), {"a": a, "b": b, "c": c, "out_ptr": 0x1000}, {0x1000: out1})
        assert out0 == out1

    # Kernel 2: Input register %r_a overwritten between def of %t0 and consumer -> MUST NOT fold
    k_guard = Kernel(
        name="mutation_guard",
        params=[
            KernelParam("a", U32, False),
            KernelParam("b", U32, False),
            KernelParam("c", U32, False),
            KernelParam("out_ptr", U64, True),
        ],
        registers={"%r_a": B32, "%r_b": B32, "%r_c": B32, "%t0": B32, "%r_out": B32, "%rd_out": U64},
        blocks=[BasicBlock(
            label="entry",
            instructions=[
                LoadInst(dest="%rd_out", ptr="out_ptr", data_type=U64, space=AddressSpace.PARAM),
                LoadInst(dest="%r_a", ptr="a", data_type=B32, space=AddressSpace.PARAM),
                LoadInst(dest="%r_b", ptr="b", data_type=B32, space=AddressSpace.PARAM),
                LoadInst(dest="%r_c", ptr="c", data_type=B32, space=AddressSpace.PARAM),
                BinaryOpInst(dest="%t0", op="and", src1="%r_a", src2="%r_b", data_type=B32),
                BinaryOpInst(dest="%r_a", op="add", src1="%r_a", src2="1", data_type=B32),  # Mutates %r_a!
                BinaryOpInst(dest="%r_out", op="xor", src1="%t0", src2="%r_c", data_type=B32),
                StoreInst(ptr="%rd_out", src="%r_out", data_type=B32, space=AddressSpace.GLOBAL),
                ReturnInst(),
            ],
        )],
    )
    k_guard_orig = copy.deepcopy(k_guard)
    Lop3SynthesisPass().run_on_kernel(k_guard)
    assert not any(isinstance(i, Lop3Inst) for i in k_guard.blocks[0].instructions)
    out_g0, out_g1 = bytearray(4), bytearray(4)
    HostKernelRunner(k_guard_orig).execute((1, 1, 1), (1, 1, 1), {"a": 7, "b": 3, "c": 5, "out_ptr": 0x1000}, {0x1000: out_g0})
    HostKernelRunner(k_guard).execute((1, 1, 1), (1, 1, 1), {"a": 7, "b": 3, "c": 5, "out_ptr": 0x1000}, {0x1000: out_g1})
    assert out_g0 == out_g1 == struct.pack("<I", (7 & 3) ^ 5)


# 5. Scoreboard Load Hoisting + Coalescing Enablement & Dependency/Barrier Guards
def test_scoreboard_load_hoisting_enables_vector_coalescing():
    k = Kernel(
        name="separated_loads",
        params=[KernelParam("in_ptr", U64, True), KernelParam("out_ptr", U64, True)],
        registers={
            "%rd_in": U64, "%rd_out": U64,
            "%r_alu1": U32, "%r_alu2": U32,
            "%f0": F32, "%f1": F32, "%f2": F32, "%f3": F32,
            "%f_sum0": F32, "%f_sum": F32,
        },
        blocks=[BasicBlock(
            label="entry",
            instructions=[
                LoadInst(dest="%rd_in", ptr="in_ptr", data_type=U64, space=AddressSpace.PARAM),
                LoadInst(dest="%rd_out", ptr="out_ptr", data_type=U64, space=AddressSpace.PARAM),
                LoadInst(dest="%f0", ptr="%rd_in", data_type=F32, space=AddressSpace.GLOBAL, offset=0),
                BinaryOpInst(dest="%r_alu1", op="add", src1="10", src2="20", data_type=U32),
                LoadInst(dest="%f1", ptr="%rd_in", data_type=F32, space=AddressSpace.GLOBAL, offset=4),
                BinaryOpInst(dest="%r_alu2", op="mul", src1="%r_alu1", src2="3", data_type=U32),
                LoadInst(dest="%f2", ptr="%rd_in", data_type=F32, space=AddressSpace.GLOBAL, offset=8),
                LoadInst(dest="%f3", ptr="%rd_in", data_type=F32, space=AddressSpace.GLOBAL, offset=12),
                BinaryOpInst(dest="%f_sum0", op="add", src1="%f0", src2="%f1", data_type=F32),
                BinaryOpInst(dest="%f_sum", op="add", src1="%f2", src2="%f3", data_type=F32),
                BinaryOpInst(dest="%f_sum", op="add", src1="%f_sum0", src2="%f_sum", data_type=F32),
                StoreInst(ptr="%rd_out", src="%f_sum", data_type=F32, space=AddressSpace.GLOBAL, offset=0),
                ReturnInst(),
            ],
        )],
    )

    import copy
    k_orig = copy.deepcopy(k)
    ExecutionOptimizerPass(enable_shared_counters=False).run_on_kernel(k)

    assert k.schedule_metadata["hoisted_loads"] >= 2
    assert k.schedule_metadata["scoreboard_waits"] >= 4
    assert k.schedule_metadata["avg_load_to_use_distance"] > 0
    vec_loads = [
        i for i in k.blocks[0].instructions
        if isinstance(i, LoadInst) and isinstance(i.data_type, VectorType) and i.data_type.count == 4
    ]
    assert len(vec_loads) == 1

    # Verify numerical parity before & after hoisting + coalescing
    in_buf = bytearray(struct.pack("<4f", 1.5, 2.5, 3.0, 4.0))
    out0, out1 = bytearray(4), bytearray(4)
    HostKernelRunner(k_orig).execute((1, 1, 1), (1, 1, 1), {"in_ptr": 0x1000, "out_ptr": 0x2000}, {0x1000: in_buf, 0x2000: out0})
    HostKernelRunner(k).execute((1, 1, 1), (1, 1, 1), {"in_ptr": 0x1000, "out_ptr": 0x2000}, {0x1000: in_buf, 0x2000: out1})
    assert struct.unpack("<f", out0)[0] == pytest.approx(11.0)
    assert out0 == out1

    # Barrier / RAW dependency guard: load MUST NOT cross BarrierInst or pointer computation
    k_barrier = Kernel(
        name="barrier_guard",
        registers={"%rd0": U64, "%f0": F32},
        blocks=[BasicBlock(
            label="entry",
            instructions=[
                BinaryOpInst(dest="%rd0", op="add", src1="0x1000", src2="0", data_type=U64),
                BarrierInst(kind="workgroup"),
                LoadInst(dest="%f0", ptr="%rd0", data_type=F32, space=AddressSpace.GLOBAL, offset=0),
                ReturnInst(),
            ],
        )],
    )
    ScoreboardAndReusePass().run_on_kernel(k_barrier)
    assert k_barrier.schedule_metadata["hoisted_loads"] == 0
    assert isinstance(k_barrier.blocks[0].instructions[1], BarrierInst)
    assert isinstance(k_barrier.blocks[0].instructions[2], LoadInst)


# 6. HostKernelRunner Infinite-Loop Watchdog & O(1) Block Lookup
def test_host_runner_watchdog_and_o1_block_lookup():
    k_inf = Kernel(
        name="infinite_loop",
        registers={"%r0": U32},
        blocks=[BasicBlock(
            label="entry",
            instructions=[
                BinaryOpInst(dest="%r0", op="add", src1="%r0", src2="1", data_type=U32),
                BranchInst(target="entry"),
            ],
        )],
    )
    runner = HostKernelRunner(k_inf, max_steps=50, enforce_watchdog=True)
    with pytest.raises(RuntimeError, match="watchdog"):
        runner.execute((1, 1, 1), (1, 1, 1), {}, {})

    # Sequential fallthrough across multiple blocks via O(1) _block_index_map
    k_seq = Kernel(
        name="multi_block_seq",
        params=[KernelParam("out_ptr", U64, True)],
        registers={"%rd0": U64, "%r0": U32},
        blocks=[
            BasicBlock("b0", [LoadInst(dest="%rd0", ptr="out_ptr", data_type=U64, space=AddressSpace.PARAM),
                              BinaryOpInst(dest="%r0", op="add", src1="0", src2="10", data_type=U32)]),
            BasicBlock("b1", [BinaryOpInst(dest="%r0", op="add", src1="%r0", src2="32", data_type=U32)]),
            BasicBlock("b2", [StoreInst(ptr="%rd0", src="%r0", data_type=U32, space=AddressSpace.GLOBAL), ReturnInst()]),
        ],
    )
    seq_runner = HostKernelRunner(k_seq)
    assert seq_runner._block_index_map == {"b0": 0, "b1": 1, "b2": 2}
    out = bytearray(4)
    seq_runner.execute((1, 1, 1), (1, 1, 1), {"out_ptr": 0x1000}, {0x1000: out})
    assert struct.unpack("<I", out)[0] == 42


# 7. Driver QMD Dispatch Cache Hit Tracking & Isolation
def test_driver_qmd_dispatch_cache_speed_and_isolation():
    rt = CUDADriverRuntime(target_backend="vulkan")
    rt.cuInit(0)
    res, mod_id = rt.cuModuleLoadData(SAMPLE_BITWISE_PTX)
    assert res == CUResult.CUDA_SUCCESS
    _, kern = rt.cuModuleGetFunction(mod_id, "vec_inc")

    assert rt.cuLaunchKernel(kern, (1, 1, 1), (64, 1, 1), [0, 0]) == CUResult.CUDA_SUCCESS
    assert len(rt.qmd_cache) == 1
    assert rt.qmd_cache_hits == 0
    qmd = next(iter(rt.qmd_cache.values()))
    assert isinstance(qmd, QMDDescriptor)
    assert qmd.block_dim == (64, 1, 1)
    assert "local_size_x = 64" in rt.last_target_code

    # Different grid_dim on Vulkan STILL hits same QMD!
    assert rt.cuLaunchKernel(kern, (8, 1, 1), (64, 1, 1), [0, 0]) == CUResult.CUDA_SUCCESS
    assert rt.qmd_cache_hits == 1
    assert len(rt.qmd_cache) == 1

    # Different block_dim misses and generates a distinct cached shader
    assert rt.cuLaunchKernel(kern, (1, 1, 1), (128, 1, 1), [0, 0]) == CUResult.CUDA_SUCCESS
    assert len(rt.qmd_cache) == 2
    assert rt.qmd_cache_hits == 1
    assert "local_size_x = 128" in rt.last_target_code

    # TPU backend isolates QMD entries by grid_dim as well
    rt_tpu = CUDADriverRuntime(target_backend="tpu")
    rt_tpu.cuInit(0)
    _, tpu_mod = rt_tpu.cuModuleLoadData(SAMPLE_BITWISE_PTX)
    _, tpu_k = rt_tpu.cuModuleGetFunction(tpu_mod, "vec_inc")
    rt_tpu.cuLaunchKernel(tpu_k, (1, 1, 1), (32, 1, 1), [0, 0])
    rt_tpu.cuLaunchKernel(tpu_k, (2, 1, 1), (32, 1, 1), [0, 0])
    rt_tpu.cuLaunchKernel(tpu_k, (2, 1, 1), (32, 1, 1), [0, 0])
    assert len(rt_tpu.qmd_cache) == 2
    assert rt_tpu.qmd_cache_hits == 1


# 8. Bounded Multi-Block CFG State-Machine Lowering in Vulkan & TPU Backends
def test_multi_block_cfg_lowering_vulkan_and_tpu():
    loop_ptx = """
    .version 7.8
    .target sm_80
    .address_size 64

    .visible .entry sum_loop(
        .param .u64 out_ptr
    )
    {
        .reg .u64 %rd<2>;
        .reg .u32 %r<4>;
        .reg .pred %p0;
        ld.param.u64 %rd0, [out_ptr];
        mov.u32 %r0, 0;
        mov.u32 %r1, 0;
    loop_body:
        add.u32 %r0, %r0, %r1;
        add.u32 %r1, %r1, 1;
        setp.lt.s32 %p0, %r1, 5;
        @%p0 bra loop_body;
    done:
        st.global.u32 [%rd0], %r0;
        ret;
    }
    """
    mod = PTXParser(PTXLexer(loop_ptx).tokenize()).parse_module()
    kern = mod.kernels[0]

    # Host reference execution: 0 + 1 + 2 + 3 + 4 = 10
    host_out = bytearray(4)
    HostKernelRunner(kern).execute((1, 1, 1), (1, 1, 1), {"out_ptr": 0x1000}, {0x1000: host_out})
    assert struct.unpack("<I", host_out)[0] == 10

    # Vulkan bounded CFG emission
    vulkan_glsl = VulkanBackend(local_size_x=1).generate(mod)
    assert "int _pc = 0;" in vulkan_glsl
    assert "while (_pc != -1 && _step < 10000)" in vulkan_glsl
    assert "switch (_pc)" in vulkan_glsl
    assert "_pc = 1; break;" in vulkan_glsl

    # TPU bounded CFG emission AND executable parity check
    tpu_py = TPUBackend(block_size_x=1, grid_size_x=1).generate(mod)
    assert "while _pc != -1 and _step < 10000:" in tpu_py
    ns: dict = {}
    exec(compile(tpu_py, "<tpu_cfg_loop>", "exec"), ns)
    tpu_out = np.zeros((1,), dtype=np.int32)
    ns["sum_loop"](tpu_out)
    assert int(tpu_out[0]) == 10


# 9. Security-Hardened C Interceptor Bounds, Double-Free & Overflow Guards (clang + ctypes)
def test_c_interceptor_bounds_double_free_and_overflow_guards(tmp_path: Path):
    c_src = Path(__file__).resolve().parent.parent / "cuda_translator" / "runtime" / "interceptor.c"
    dll_path = tmp_path / "cudart_interceptor_test.dll"
    proc = subprocess.run(
        ["clang", "-shared", "-O2", "-Wall", "-Wextra", str(c_src), "-o", str(dll_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"clang failed: {proc.stderr}"
    assert proc.stderr.strip() == "", f"Unexpected clang warnings: {proc.stderr}"

    lib = ctypes.CDLL(str(dll_path))
    lib.cuInit.argtypes = [ctypes.c_uint]
    lib.cuInit.restype = ctypes.c_int
    lib.cuMemAlloc.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    lib.cuMemAlloc.restype = ctypes.c_int
    lib.cuMemFree.argtypes = [ctypes.c_uint64]
    lib.cuMemFree.restype = ctypes.c_int
    lib.cuMemcpyHtoD.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    lib.cuMemcpyHtoD.restype = ctypes.c_int
    lib.cuMemcpyDtoH.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    lib.cuMemcpyDtoH.restype = ctypes.c_int

    CUDA_SUCCESS = 0
    CUDA_ERROR_INVALID_VALUE = 1

    assert lib.cuInit(0) == CUDA_SUCCESS

    # SIZE_MAX integer wrap protection in cuMemAlloc
    bad_ptr = ctypes.c_uint64(0)
    assert lib.cuMemAlloc(ctypes.byref(bad_ptr), ctypes.c_size_t(0xFFFFFFFFFFFFFF80)) == CUDA_ERROR_INVALID_VALUE

    # Valid alloc + round-trip HtoD / DtoH
    dptr = ctypes.c_uint64(0)
    assert lib.cuMemAlloc(ctypes.byref(dptr), 64) == CUDA_SUCCESS
    payload = (ctypes.c_ubyte * 64)(*[i & 0xFF for i in range(64)])
    recv = (ctypes.c_ubyte * 64)()
    assert lib.cuMemcpyHtoD(dptr.value, payload, 64) == CUDA_SUCCESS
    assert lib.cuMemcpyDtoH(recv, dptr.value, 64) == CUDA_SUCCESS
    assert list(recv) == list(payload)

    # Copy overrun beyond requested 64 bytes MUST fail (even though aligned buffer is 256)
    over_buf = (ctypes.c_ubyte * 65)()
    assert lib.cuMemcpyHtoD(dptr.value, over_buf, 65) == CUDA_ERROR_INVALID_VALUE
    assert lib.cuMemcpyDtoH(over_buf, dptr.value + 32, 33) == CUDA_ERROR_INVALID_VALUE

    # Interior free rejected; first valid free succeeds; second double-free rejected; use-after-free rejected
    assert lib.cuMemFree(dptr.value + 4) == CUDA_ERROR_INVALID_VALUE
    assert lib.cuMemFree(dptr.value) == CUDA_SUCCESS
    assert lib.cuMemFree(dptr.value) == CUDA_ERROR_INVALID_VALUE
    assert lib.cuMemcpyHtoD(dptr.value, payload, 4) == CUDA_ERROR_INVALID_VALUE


# 10. Holistic End-to-End ELF Fatbin -> Optimizer Passes -> QMD -> Vulkan/HIP/TPU Pipeline
def test_holistic_fatbin_to_optimized_multi_backend_pipeline():
    holistic_ptx = """
    .version 7.8
    .target sm_80
    .address_size 64

    .visible .entry holistic_mix(
        .param .u64 in_ptr,
        .param .u64 out_ptr,
        .param .u32 mask_c
    )
    {
        .reg .u64 %rd<4>;
        .reg .u32 %r<10>;
        ld.param.u64 %rd0, [in_ptr];
        ld.param.u64 %rd1, [out_ptr];
        ld.param.u32 %r5, [mask_c];
        ld.global.u32 %r0, [%rd0];
        add.u32 %r6, 1, 2;
        ld.global.u32 %r1, [%rd0 + 4];
        and.b32 %r2, %r0, %r1;
        xor.b32 %r3, %r2, %r5;
        add.u32 %r4, %r3, %r6;
        st.global.u32 [%rd1], %r4;
        ret;
    }
    """
    elf_fatbin = _wrap_in_minimal_elf64_nv_fatbin(pack_fatbin_container(holistic_ptx, compress=True))

    a_val, b_val, c_val = 0xCAFEBABE, 0x0F0F1234, 0x5555AAAA
    expected = ((a_val & b_val) ^ c_val) + 3

    results = {}
    for target in ("vulkan", "hip", "tpu"):
        rt = CUDADriverRuntime(target_backend=target)
        assert rt.cuInit(0) == CUResult.CUDA_SUCCESS
        err, mod_id = rt.cuModuleLoadData(elf_fatbin)
        assert err == CUResult.CUDA_SUCCESS
        _, kern = rt.cuModuleGetFunction(mod_id, "holistic_mix")

        # Verify holistic optimizations ran: LOP3 synthesis + scoreboard hoisting + coalescing
        insts = kern.blocks[0].instructions
        assert any(isinstance(i, Lop3Inst) for i in insts)
        assert kern.schedule_metadata.get("hoisted_loads", 0) >= 1
        assert any(isinstance(i, LoadInst) and isinstance(i.data_type, VectorType) for i in insts)

        _, d_in = rt.cuMemAlloc(8)
        _, d_out = rt.cuMemAlloc(4)
        rt.cuMemcpyHtoD(d_in, struct.pack("<2I", a_val, b_val))

        assert rt.cuLaunchKernel(kern, (1, 1, 1), (1, 1, 1), [d_in, d_out, c_val], execute_host_sim=True) == CUResult.CUDA_SUCCESS
        assert rt.cuLaunchKernel(kern, (1, 1, 1), (1, 1, 1), [d_in, d_out, c_val], execute_host_sim=False) == CUResult.CUDA_SUCCESS
        assert rt.qmd_cache_hits == 1

        out_bytes = bytearray(4)
        rt.cuMemcpyDtoH(out_bytes, d_out)
        results[target] = struct.unpack("<I", out_bytes)[0]
        assert results[target] == expected
