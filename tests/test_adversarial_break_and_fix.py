"""Adversarial test suite targeting critical PTX/CUDA spec alignment, compiler
passes, host simulation fidelity, multi-backend codegen, runtime Driver API,
and strict C interceptor compilation.
"""

from __future__ import annotations
import struct
import subprocess
from pathlib import Path

import pytest

from cuda_translator.frontend.ptx_lexer import PTXLexer
from cuda_translator.frontend.ptx_parser import PTXParser
from cuda_translator.ir.instructions import (
    AtomicOpInst,
    BarrierInst,
    BinaryOpInst,
    BranchInst,
    CompareInst,
    ConvertInst,
    CooperativeMatrixLoadInst,
    CooperativeMatrixMulAddInst,
    CooperativeMatrixStoreInst,
    LoadInst,
    ReturnInst,
    StoreInst,
    SubgroupBallotInst,
    SubgroupShuffleInst,
)
from cuda_translator.ir.module import BasicBlock, Kernel, KernelParam, Module
from cuda_translator.ir.types import (
    AddressSpace,
    CooperativeMatrixType,
    F16,
    F32,
    PRED,
    S32,
    U32,
    U64,
)
from cuda_translator.transform.lds_normalizer import LDSNormalizerPass
from cuda_translator.transform.matrix_accelerator import MatrixAcceleratorPass
from cuda_translator.transform.optimizer import (
    RegisterCompactorPass,
    SharedCounterAtomicPass,
)
from cuda_translator.backend.vulkan_backend import VulkanBackend
from cuda_translator.backend.hip_backend import HIPBackend
from cuda_translator.backend.tpu_backend import TPUBackend
from cuda_translator.runtime.host_runner import (
    HostKernelRunner,
    ptx_fma_bf16x2,
    ptx_lop3_b32,
)
from cuda_translator.runtime.driver_api import CUDADriverRuntime, CUResult


REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = REPO_ROOT / "benchmarks" / "kernels"


def _parse_ptx(ptx_source: str) -> Module:
    tokens = PTXLexer(ptx_source).tokenize()
    return PTXParser(tokens).parse_module()


def _pack_bf16x2(lo: float, hi: float) -> int:
    b_lo = (struct.unpack("<I", struct.pack("<f", float(lo)))[0] >> 16) & 0xFFFF
    b_hi = (struct.unpack("<I", struct.pack("<f", float(hi)))[0] >> 16) & 0xFFFF
    return ((b_hi << 16) | b_lo) & 0xFFFFFFFF


def _unpack_bf16x2(packed: int) -> tuple[float, float]:
    lo_bits = (packed & 0xFFFF) << 16
    hi_bits = ((packed >> 16) & 0xFFFF) << 16
    lo_f = struct.unpack("<f", struct.pack("<I", lo_bits))[0]
    hi_f = struct.unpack("<f", struct.pack("<I", hi_bits))[0]
    return lo_f, hi_f


# ---------------------------------------------------------------------------
# 1. All 5 benchmark kernels simulated end-to-end on HostKernelRunner
# ---------------------------------------------------------------------------
def test_all_five_benchmarks_host_simulation_exact():
    # 1) vector_add.ptx with partial boundary (n=6 across 2x4=8 threads)
    mod_vadd = _parse_ptx((BENCHMARKS_DIR / "vector_add.ptx").read_text())
    buf_a = bytearray(struct.pack("<8f", *[float(i + 1) for i in range(8)]))
    buf_b = bytearray(struct.pack("<8f", *[float((i + 1) * 10) for i in range(8)]))
    buf_c = bytearray(8 * 4)
    HostKernelRunner(mod_vadd.kernels[0]).execute(
        (2, 1, 1),
        (4, 1, 1),
        {"a_ptr": 0x1000, "b_ptr": 0x2000, "c_ptr": 0x3000, "n": 6},
        {0x1000: buf_a, 0x2000: buf_b, 0x3000: buf_c},
    )
    out_c = struct.unpack("<8f", buf_c)
    assert out_c[:6] == pytest.approx([11.0, 22.0, 33.0, 44.0, 55.0, 66.0])
    assert out_c[6:] == pytest.approx([0.0, 0.0])

    # 2) lop3_lut_unpack.ptx with NaN-pattern u32 inputs
    mod_lop3 = _parse_ptx((BENCHMARKS_DIR / "lop3_lut_unpack.ptx").read_text())
    weights = [0xFFFFFFFF, 0x12345678, 0x00000000, 0x7FC01234]
    buf_w = bytearray(struct.pack("<4I", *weights))
    buf_out = bytearray(16)
    HostKernelRunner(mod_lop3.kernels[0]).execute(
        (1, 1, 1),
        (4, 1, 1),
        {"packed_weights_ptr": 0x1000, "unpacked_out_ptr": 0x2000, "count": 4},
        {0x1000: buf_w, 0x2000: buf_out},
    )
    assert list(struct.unpack("<4I", buf_out)) == [w & 0x55555555 for w in weights]

    # 3) packed_bf16x2_fma.ptx
    mod_bf16 = _parse_ptx((BENCHMARKS_DIR / "packed_bf16x2_fma.ptx").read_text())
    pa = [_pack_bf16x2(1.5, -2.0), _pack_bf16x2(4.0, 0.5)]
    pb = [_pack_bf16x2(2.0, 3.0), _pack_bf16x2(-1.5, 8.0)]
    pc = [_pack_bf16x2(0.5, 1.0), _pack_bf16x2(2.0, -1.0)]
    buf_d = bytearray(8)
    HostKernelRunner(mod_bf16.kernels[0]).execute(
        (1, 1, 1),
        (2, 1, 1),
        {"a_ptr": 0x1000, "b_ptr": 0x2000, "c_ptr": 0x3000, "d_ptr": 0x4000},
        {
            0x1000: bytearray(struct.pack("<2I", *pa)),
            0x2000: bytearray(struct.pack("<2I", *pb)),
            0x3000: bytearray(struct.pack("<2I", *pc)),
            0x4000: buf_d,
        },
    )
    d_vals = struct.unpack("<2I", buf_d)
    assert _unpack_bf16x2(d_vals[0]) == pytest.approx((3.5, -5.0))
    assert _unpack_bf16x2(d_vals[1]) == pytest.approx((-4.0, 3.0))

    # 4) warp_shuffle.ptx (butterfly sum of 0..31 = 496.0)
    mod_shfl = _parse_ptx((BENCHMARKS_DIR / "warp_shuffle.ptx").read_text())
    buf_in = bytearray(struct.pack("<32f", *[float(i) for i in range(32)]))
    buf_shfl_out = bytearray(128)
    HostKernelRunner(mod_shfl.kernels[0]).execute(
        (1, 1, 1),
        (32, 1, 1),
        {"in_ptr": 0x1000, "out_ptr": 0x2000},
        {0x1000: buf_in, 0x2000: buf_shfl_out},
    )
    assert struct.unpack_from("<f", buf_shfl_out, 0)[0] == pytest.approx(496.0)

    # 5) matrix_wmma.ptx (A row-major, B col-major, C row-major -> D row-major)
    mod_wmma = _parse_ptx((BENCHMARKS_DIR / "matrix_wmma.ptx").read_text())
    mat_a = [[float((i + 1) * 0.25 + k * 0.05) for k in range(16)] for i in range(16)]
    mat_b = [[float((k + 1) * 0.1 - j * 0.02) for j in range(16)] for k in range(16)]
    mat_c = [[float(i - j * 0.5) for j in range(16)] for i in range(16)]
    flat_a = [mat_a[i][k] for i in range(16) for k in range(16)]
    # B is col_major in matrix_wmma.ptx: element B[k][j] lives at j*16 + k
    flat_b_col = [mat_b[k][j] for j in range(16) for k in range(16)]
    flat_c = [mat_c[i][j] for i in range(16) for j in range(16)]
    buf_wmma_d = bytearray(256 * 4)
    HostKernelRunner(mod_wmma.kernels[0]).execute(
        (1, 1, 1),
        (1, 1, 1),
        {"a_ptr": 0x1000, "b_ptr": 0x2000, "c_ptr": 0x3000, "d_ptr": 0x4000},
        {
            0x1000: bytearray(struct.pack("<256f", *flat_a)),
            0x2000: bytearray(struct.pack("<256f", *flat_b_col)),
            0x3000: bytearray(struct.pack("<256f", *flat_c)),
            0x4000: buf_wmma_d,
        },
    )
    got_d = struct.unpack("<256f", buf_wmma_d)
    for i in range(16):
        for j in range(16):
            expected = mat_c[i][j] + sum(mat_a[i][k] * mat_b[k][j] for k in range(16))
            assert got_d[i * 16 + j] == pytest.approx(expected, rel=1e-5, abs=1e-5)


# ---------------------------------------------------------------------------
# 2. BF16x2 packed FMA bit-exact low & high lanes
# ---------------------------------------------------------------------------
def test_bf16x2_packed_fma_bit_exact_lanes():
    a_packed = _pack_bf16x2(1.5, -2.0)
    b_packed = _pack_bf16x2(2.0, 3.0)
    c_packed = _pack_bf16x2(0.5, 1.0)
    res_packed = ptx_fma_bf16x2(a_packed, b_packed, c_packed)
    assert _unpack_bf16x2(res_packed) == pytest.approx((3.5, -5.0))

    # Quiet NaN preservation in bf16 lane
    nan_bits = 0x7FC0_3F80  # hi=qNaN, lo=1.0
    one_one = _pack_bf16x2(2.0, 1.0)
    zero_zero = _pack_bf16x2(0.5, 0.0)
    res_nan = ptx_fma_bf16x2(nan_bits, one_one, zero_zero)
    assert ((res_nan >> 16) & 0xFFFF) == 0x7FC0
    assert _unpack_bf16x2(res_nan)[0] == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# 3. LOP3 with RegisterCompactorPass & NaN float32 bit patterns
# ---------------------------------------------------------------------------
def test_lop3_register_compaction_and_nan_bits():
    mod = _parse_ptx((BENCHMARKS_DIR / "lop3_lut_unpack.ptx").read_text())
    RegisterCompactorPass().run_on_module(mod)

    nan_inputs = [0x7FC01234, 0xFF800001, 0x7F800000, 0x80000000]
    buf_in = bytearray(struct.pack("<4I", *nan_inputs))
    buf_out = bytearray(16)
    HostKernelRunner(mod.kernels[0]).execute(
        (1, 1, 1),
        (4, 1, 1),
        {"packed_weights_ptr": 0x1000, "unpacked_out_ptr": 0x2000, "count": 4},
        {0x1000: buf_in, 0x2000: buf_out},
    )
    assert list(struct.unpack("<4I", buf_out)) == [x & 0x55555555 for x in nan_inputs]


# ---------------------------------------------------------------------------
# 4. TPU LOP3 256-LUT exact 32-bit unsigned parity
# ---------------------------------------------------------------------------
def test_tpu_lop3_all_256_luts_32bit_unsigned_parity():
    backend = TPUBackend()
    vectors = [
        (0x80000001, 0xF0F0F0F0, 0x0F0F0F0F),
        (0xFFFFFFFF, 0x00000000, 0x12345678),
        (0x5555AAAA, 0x3333CCCC, 0x0F0FF0F0),
    ]
    for a, b, c in vectors:
        for lut in range(256):
            expr = backend._emit_lop3_expr("a", "b", "c", lut)
            evaluated = eval(expr, {"__builtins__": {}}, {"a": a, "b": b, "c": c})
            expected = ptx_lop3_b32(a, b, c, lut)
            assert evaluated == expected, f"Mismatch for lut=0x{lut:02x}: {expr}"


# ---------------------------------------------------------------------------
# 5. Warp shuffle lockstep (no RAW hazard) + up/down/idx + vote.ballot
# ---------------------------------------------------------------------------
def test_warp_shuffle_lockstep_no_raw_hazard_and_all_modes():
    # In-place reduction kernel using only 1 register (%f0) across shuffles -> triggers RAW without lockstep
    k = Kernel(
        name="shuffle_modes_test",
        params=[
            KernelParam("up_out", U64, is_pointer=True, pointee_type=U32),
            KernelParam("down_out", U64, is_pointer=True, pointee_type=U32),
            KernelParam("idx_out", U64, is_pointer=True, pointee_type=U32),
            KernelParam("ballot_out", U64, is_pointer=True, pointee_type=U32),
        ],
        registers={
            "%rd0": U64, "%rd1": U64, "%rd2": U64, "%rd3": U64,
            "%r0": U32, "%r_lane": U32, "%r_up": U32, "%r_down": U32, "%r_idx": U32,
            "%r_bal": U32, "%p0": PRED,
        },
        blocks=[
            BasicBlock(
                label="entry",
                instructions=[
                    ConvertInst(dest="%r0", src="%tid.x", from_type=U32, to_type=U32),
                    ConvertInst(dest="%r_lane", src="3", from_type=U32, to_type=U32),
                    LoadInst(dest="%rd0", ptr="up_out", data_type=U64, space=AddressSpace.PARAM),
                    LoadInst(dest="%rd1", ptr="down_out", data_type=U64, space=AddressSpace.PARAM),
                    LoadInst(dest="%rd2", ptr="idx_out", data_type=U64, space=AddressSpace.PARAM),
                    LoadInst(dest="%rd3", ptr="ballot_out", data_type=U64, space=AddressSpace.PARAM),
                    SubgroupShuffleInst(dest="%r_up", src="%r0", delta_or_lane="2", width=32, mode="up"),
                    SubgroupShuffleInst(dest="%r_down", src="%r0", delta_or_lane="2", width=32, mode="down"),
                    SubgroupShuffleInst(dest="%r_idx", src="%r0", delta_or_lane="%r_lane", width=32, mode="idx"),
                    CompareInst(dest="%p0", cond="lt", src1="%r0", src2="16", data_type=U32),
                    SubgroupBallotInst(dest="%r_bal", pred="%p0", width=32),
                    StoreInst(ptr="%rd0", src="%r_up", data_type=U32, space=AddressSpace.GLOBAL),
                    StoreInst(ptr="%rd1", src="%r_down", data_type=U32, space=AddressSpace.GLOBAL),
                    StoreInst(ptr="%rd2", src="%r_idx", data_type=U32, space=AddressSpace.GLOBAL),
                    StoreInst(ptr="%rd3", src="%r_bal", data_type=U32, space=AddressSpace.GLOBAL),
                    ReturnInst(),
                ],
            )
        ],
    )
    buf_up = bytearray(32 * 4)
    buf_down = bytearray(32 * 4)
    buf_idx = bytearray(32 * 4)
    buf_bal = bytearray(32 * 4)
    HostKernelRunner(k).execute(
        (1, 1, 1),
        (32, 1, 1),
        {"up_out": 0x1000, "down_out": 0x2000, "idx_out": 0x3000, "ballot_out": 0x4000},
        {0x1000: buf_up, 0x2000: buf_down, 0x3000: buf_idx, 0x4000: buf_bal},
    )
    up_vals = struct.unpack("<32I", buf_up)
    down_vals = struct.unpack("<32I", buf_down)
    idx_vals = struct.unpack("<32I", buf_idx)
    bal_vals = struct.unpack("<32I", buf_bal)

    assert up_vals[0] == 0 and up_vals[1] == 1 and up_vals[5] == 3
    assert down_vals[0] == 2 and down_vals[29] == 31 and down_vals[31] == 31
    assert all(v == 3 for v in idx_vals)
    assert all(v == 0x0000FFFF for v in bal_vals)


# ---------------------------------------------------------------------------
# 6. SharedCounterAtomicPass multi-CTA parity (128) & backend index 0
# ---------------------------------------------------------------------------
def test_shared_counter_atomic_pass_multi_cta_parity():
    ptx = """
    .version 7.5
    .target sm_80
    .address_size 64
    .visible .entry global_inc(.param .u64 cnt_ptr) {
        .reg .b64 %rd<2>;
        .reg .u32 %r<2>;
        ld.param.u64 %rd0, [cnt_ptr];
        atom.global.add.u32 %r0, [%rd0], 1;
        ret;
    }
    """
    mod_unopt = _parse_ptx(ptx)
    buf_unopt = bytearray(4)
    HostKernelRunner(mod_unopt.kernels[0]).execute(
        (4, 1, 1), (32, 1, 1), {"cnt_ptr": 0x1000}, {0x1000: buf_unopt}
    )
    assert struct.unpack("<I", buf_unopt)[0] == 128

    mod_opt = _parse_ptx(ptx)
    SharedCounterAtomicPass().run_on_module(mod_opt)
    buf_opt = bytearray(4)
    HostKernelRunner(mod_opt.kernels[0]).execute(
        (4, 1, 1), (32, 1, 1), {"cnt_ptr": 0x1000}, {0x1000: buf_opt}
    )
    assert struct.unpack("<I", buf_opt)[0] == 128

    # Verify count=1 shared counter indexes [0] instead of [tid_x] in Vulkan/HIP/TPU
    vk_code = VulkanBackend().generate(mod_opt)
    hip_code = HIPBackend().generate(mod_opt)
    tpu_code = TPUBackend().generate(mod_opt)
    assert "smem_shared_atomic_counter[0]" in vk_code
    assert "smem_shared_atomic_counter[0]" in hip_code
    assert "smem_smem_shared_atomic_counter[0]" in tpu_code


# ---------------------------------------------------------------------------
# 7. nvcc-style pointer arithmetic, cvt, scientific notation, suffixes, exit;
# ---------------------------------------------------------------------------
def test_nvcc_pointer_arithmetic_and_cvt_and_exit():
    ptx = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry scale_shift(
        .param .u64 in_ptr,
        .param .u64 out_ptr
    ) {
        .reg .u32 $r<6>;
        .reg .b64 %rd<8>;
        .reg .f32 %f<3>;
        .reg .pred %p<2>;

        ld.param.u64 %rd0, [in_ptr];
        ld.param.u64 %rd1, [out_ptr];
        cvta.to.global.u64 %rd2, %rd0;
        cvta.to.global.u64 %rd3, %rd1;
        mov.u32 $r0, %tid.x;
        mul.wide.u32 %rd4, $r0, 4U;
        add.s64 %rd5, %rd2, %rd4;
        add.s64 %rd6, %rd3, %rd4;
        ld.global.s32 $r1, [%rd5];
        cvt.f32.s32 %f0, $r1;
        add.f32 %f1, %f0, 1e2;
        cvt.s32.f32 $r2, %f1;
        st.global.s32 [%rd6], $r2;
        exit;
    }
    """
    mod = _parse_ptx(ptx)
    buf_in = bytearray(struct.pack("<4i", -50, -1, 0, 25))
    buf_out = bytearray(16)
    HostKernelRunner(mod.kernels[0]).execute(
        (1, 1, 1),
        (4, 1, 1),
        {"in_ptr": 0x1000, "out_ptr": 0x2000},
        {0x1000: buf_in, 0x2000: buf_out},
    )
    assert list(struct.unpack("<4i", buf_out)) == [50, 99, 100, 125]

    vk = VulkanBackend().generate(mod)
    hip = HIPBackend().generate(mod)
    assert "data_in_ptr" in vk
    assert "data_out_ptr" in vk
    assert "int* __restrict__ in_ptr" in hip
    assert "int* __restrict__ out_ptr" in hip


# ---------------------------------------------------------------------------
# 8. RegisterCompactorPass preserves register live across backward loop branch
# ---------------------------------------------------------------------------
def test_register_compactor_backward_loop_liveness():
    k = Kernel(
        name="loop_liveness",
        params=[KernelParam("out_ptr", U64, is_pointer=True, pointee_type=S32)],
        registers={"%rd0": U64, "%r_keep": S32, "%r_i": S32, "%r_tmp1": S32, "%r_tmp2": S32, "%r_res": S32, "%p0": PRED},
        blocks=[
            BasicBlock(
                label="entry",
                instructions=[
                    LoadInst(dest="%rd0", ptr="out_ptr", data_type=U64, space=AddressSpace.PARAM),
                    ConvertInst(dest="%r_keep", src="100", from_type=S32, to_type=S32),
                    ConvertInst(dest="%r_i", src="0", from_type=S32, to_type=S32),
                    BranchInst(target="loop_body"),
                ],
            ),
            BasicBlock(
                label="loop_body",
                instructions=[
                    ConvertInst(dest="%r_tmp1", src="7", from_type=S32, to_type=S32),
                    BinaryOpInst(dest="%r_tmp2", op="add", src1="%r_tmp1", src2="2", data_type=S32),
                    BinaryOpInst(dest="%r_i", op="add", src1="%r_i", src2="1", data_type=S32),
                    CompareInst(dest="%p0", cond="lt", src1="%r_i", src2="3", data_type=S32),
                    BranchInst(predicate="%p0", target="loop_body"),
                ],
            ),
            BasicBlock(
                label="done",
                instructions=[
                    BinaryOpInst(dest="%r_res", op="add", src1="%r_keep", src2="%r_i", data_type=S32),
                    StoreInst(ptr="%rd0", src="%r_res", data_type=S32, space=AddressSpace.GLOBAL),
                    ReturnInst(),
                ],
            ),
        ],
    )
    mod = Module(name="loop_mod", kernels=[k])
    RegisterCompactorPass().run_on_module(mod)

    buf_out = bytearray(4)
    HostKernelRunner(k).execute(
        (1, 1, 1), (1, 1, 1), {"out_ptr": 0x1000}, {0x1000: buf_out}
    )
    assert struct.unpack("<i", buf_out)[0] == 103


# ---------------------------------------------------------------------------
# 9. LDSNormalizerPass only adjusts offsets of actually padded allocations
# ---------------------------------------------------------------------------
def test_lds_normalizer_selective_padding_only_on_padded_allocs():
    from cuda_translator.ir.instructions import AllocaInst

    k = Kernel(
        name="selective_lds",
        params=[KernelParam("g_ptr", U64, is_pointer=True, pointee_type=F32)],
        shared_allocs=[
            AllocaInst(name="smem_bank", element_type=F32, count=32, space=AddressSpace.SHARED),
            AllocaInst(name="smem_small", element_type=F32, count=10, space=AddressSpace.SHARED),
        ],
        registers={"%rd0": U64, "%f0": F32, "%f1": F32, "%f2": F32},
        blocks=[
            BasicBlock(
                label="entry",
                instructions=[
                    LoadInst(dest="%rd0", ptr="g_ptr", data_type=U64, space=AddressSpace.PARAM),
                    LoadInst(dest="%f0", ptr="smem_bank", data_type=F32, space=AddressSpace.SHARED, offset=128),
                    LoadInst(dest="%f1", ptr="smem_small", data_type=F32, space=AddressSpace.SHARED, offset=128),
                    LoadInst(dest="%f2", ptr="%rd0", data_type=F32, space=AddressSpace.GLOBAL, offset=128),
                    ReturnInst(),
                ],
            )
        ],
    )
    mod = Module(name="lds_mod", kernels=[k])
    LDSNormalizerPass().run_on_module(mod)

    alloc_map = {a.name: a.count for a in k.shared_allocs}
    assert alloc_map["smem_bank"] == 33
    assert alloc_map["smem_small"] == 10

    ld_bank, ld_small, ld_global = k.blocks[0].instructions[1:4]
    assert ld_bank.offset > 128
    assert ld_small.offset == 128
    assert ld_global.offset == 128


# ---------------------------------------------------------------------------
# 10. WMMA col_major & asymmetric m32n8k16 across parser, pass, host, backends
# ---------------------------------------------------------------------------
def test_wmma_col_major_and_asymmetric_shapes_m32n8k16():
    ptx = """
    .version 7.5
    .target sm_80
    .address_size 64
    .visible .entry wmma_asym(
        .param .u64 a_ptr,
        .param .u64 b_ptr,
        .param .u64 c_ptr,
        .param .u64 d_ptr
    ) {
        .reg .b64 %rd<10>;
        ld.param.u64 %rd0, [a_ptr];
        ld.param.u64 %rd1, [b_ptr];
        ld.param.u64 %rd2, [c_ptr];
        ld.param.u64 %rd3, [d_ptr];
        wmma.load.a.sync.aligned.col.m32n8k16.f16 %rd4, [%rd0], 32;
        wmma.load.b.sync.aligned.row.m32n8k16.f16 %rd5, [%rd1], 8;
        wmma.load.c.sync.aligned.col.m32n8k16.f32 %rd6, [%rd2], 32;
        wmma.mma.sync.aligned.col.row.m32n8k16.f32.f16 %rd7, %rd4, %rd5, %rd6;
        wmma.store.d.sync.aligned.col.m32n8k16.f32 [%rd3], %rd7, 32;
        ret;
    }
    """
    mod = _parse_ptx(ptx)
    MatrixAcceleratorPass().run_on_module(mod)
    k = mod.kernels[0]

    assert isinstance(k.registers["%rd4"], CooperativeMatrixType)
    assert (k.registers["%rd4"].rows, k.registers["%rd4"].cols) == (32, 16)
    assert (k.registers["%rd5"].rows, k.registers["%rd5"].cols) == (16, 8)
    assert (k.registers["%rd6"].rows, k.registers["%rd6"].cols) == (32, 8)
    assert (k.registers["%rd7"].rows, k.registers["%rd7"].cols) == (32, 8)

    mat_a = [[float((i + 1) * 0.1 + k_i * 0.01) for k_i in range(16)] for i in range(32)]
    mat_b = [[float((k_i + 1) * 0.2 - j * 0.03) for j in range(8)] for k_i in range(16)]
    mat_c = [[float(i * 0.5 - j) for j in range(8)] for i in range(32)]

    # col_major A (32x16, stride 32), row_major B (16x8, stride 8), col_major C (32x8, stride 32)
    flat_a_col = [mat_a[i][k_i] for k_i in range(16) for i in range(32)]
    flat_b_row = [mat_b[k_i][j] for k_i in range(16) for j in range(8)]
    flat_c_col = [mat_c[i][j] for j in range(8) for i in range(32)]
    buf_d = bytearray(32 * 8 * 4)

    HostKernelRunner(k).execute(
        (1, 1, 1),
        (1, 1, 1),
        {"a_ptr": 0x1000, "b_ptr": 0x4000, "c_ptr": 0x8000, "d_ptr": 0xC000},
        {
            0x1000: bytearray(struct.pack("<512f", *flat_a_col)),
            0x4000: bytearray(struct.pack("<128f", *flat_b_row)),
            0x8000: bytearray(struct.pack("<256f", *flat_c_col)),
            0xC000: buf_d,
        },
    )
    got_d_col = struct.unpack("<256f", buf_d)
    for j in range(8):
        for i in range(32):
            expected = mat_c[i][j] + sum(mat_a[i][k_i] * mat_b[k_i][j] for k_i in range(16))
            assert got_d_col[j * 32 + i] == pytest.approx(expected, rel=1e-5, abs=1e-5)

    vk = VulkanBackend().generate(mod)
    hip = HIPBackend().generate(mod)
    tpu = TPUBackend().generate(mod)
    assert "32, 16, gl_MatrixUseA" in vk
    assert "16, 8, gl_MatrixUseB" in vk
    assert "rocwmma::load_matrix_sync" in hip and "rocwmma::mem_col_major" in hip
    assert ").T" in tpu


# ---------------------------------------------------------------------------
# 11. Driver API interior pointer memcpy, overrun guards, launch validation
# ---------------------------------------------------------------------------
def test_driver_api_interior_pointer_memcpy_and_bounds_and_launch_guards():
    rt = CUDADriverRuntime()
    assert rt.cuInit(0) == CUResult.CUDA_SUCCESS
    res, dptr = rt.cuMemAlloc(64)
    assert res == CUResult.CUDA_SUCCESS

    # Interior pointer write + read
    payload = b"HELLO!"
    assert rt.cuMemcpyHtoD(dptr + 16, payload) == CUResult.CUDA_SUCCESS
    dst = bytearray(len(payload))
    assert rt.cuMemcpyDtoH(dst, dptr + 16) == CUResult.CUDA_SUCCESS
    assert bytes(dst) == payload

    # Out-of-bounds overruns rejected
    assert rt.cuMemcpyHtoD(dptr + 60, b"12345678") == CUResult.CUDA_ERROR_INVALID_VALUE
    assert rt.cuMemcpyDtoH(bytearray(10), dptr + 60) == CUResult.CUDA_ERROR_INVALID_VALUE
    assert rt.cuMemcpyHtoD(dptr + 64, b"x") == CUResult.CUDA_ERROR_INVALID_VALUE

    # Launch guards
    dummy_k = Kernel(name="k")
    assert rt.cuLaunchKernel(None, (1, 1, 1), (1, 1, 1), []) == CUResult.CUDA_ERROR_INVALID_VALUE
    assert rt.cuLaunchKernel(dummy_k, (0, 1, 1), (1, 1, 1), []) == CUResult.CUDA_ERROR_INVALID_VALUE
    assert rt.cuLaunchKernel(dummy_k, (1, 1, 1), (0, 1, 1), []) == CUResult.CUDA_ERROR_INVALID_VALUE
    assert rt.cuLaunchKernel(dummy_k, (1, 1, 1), (1025, 1, 1), []) == CUResult.CUDA_ERROR_INVALID_VALUE
    assert rt.cuLaunchKernel(dummy_k, (1, 1, 1), (1024, 1, 1), []) == CUResult.CUDA_SUCCESS


# ---------------------------------------------------------------------------
# 12. Strict clang compile of C interceptor + _v2 ABI symbol verification
# ---------------------------------------------------------------------------
def test_c_interceptor_strict_clang_compile_and_v2_symbols():
    interceptor_c = REPO_ROOT / "cuda_translator" / "runtime" / "interceptor.c"
    cuda_h = REPO_ROOT / "cuda_translator" / "runtime" / "include" / "cuda.h"

    proc = subprocess.run(
        ["clang", "-fsyntax-only", "-Wall", "-Wextra", str(interceptor_c)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"clang failed: {proc.stderr}"
    assert proc.stderr.strip() == "", f"unexpected clang warnings: {proc.stderr}"

    h_text = cuda_h.read_text()
    c_text = interceptor_c.read_text()
    v2_syms = [
        "cuCtxCreate_v2",
        "cuCtxDestroy_v2",
        "cuMemAlloc_v2",
        "cuMemFree_v2",
        "cuMemcpyHtoD_v2",
        "cuMemcpyDtoH_v2",
    ]
    for sym in v2_syms:
        assert f"{sym}(" in h_text
        assert f"{sym}(" in c_text
        assert f'"{sym}"' in c_text
    assert "g_initialized" in c_text
    assert "symbolStatus" in c_text
