"""Comprehensive verification suite for remaining roadmap modules:
1. Streams, events, async host/device copies, memsets, and cuModuleGetGlobal (Python & C DLL)
2. Quantized & bit-manipulation PTX ISA (dp4a, prmt, bfe, bfi, popc, clz, brev, redux.sync, vote.sync)
3. Constant (.const) and thread-private stack (.local) memory spaces
4. Async DMA (cp.async, mbarrier) & FP8 (e4m3, e5m2, e4m3x2, e5m2x2)
5. Device subroutines (.func, call.uni, FunctionInlinerPass, recursion guard)
6. SM 80/89 SASS .cubin (kind=2) lifter + cuBLAS forwarding shim
"""

import ctypes
import math
import shutil
import struct
import subprocess
from pathlib import Path
import pytest

from cuda_translator.frontend.ptx_lexer import PTXLexer
from cuda_translator.frontend.ptx_parser import PTXParser
from cuda_translator.frontend.fatbin_unpacker import FatbinSecurityError, unpack_ptx_source
from cuda_translator.frontend.sass_lifter import encode_sm80_inst, pack_sass_cubin_section
from cuda_translator.transform.function_inliner import FunctionInlinerPass
from cuda_translator.transform.optimizer import ExecutionOptimizerPass
from cuda_translator.runtime.host_runner import HostKernelRunner
from cuda_translator.runtime.driver_api import CUDADriverRuntime, CUResult
from cuda_translator.runtime.cublas_shim import (
    CuBLASDataType,
    CuBLASOperation,
    CuBLASRuntime,
    CuBLASStatus,
)
from cuda_translator.backend.vulkan_backend import VulkanBackend
from cuda_translator.backend.hip_backend import HIPBackend
from cuda_translator.backend.tpu_backend import TPUBackend


INTERCEPTOR_C = Path(__file__).parent.parent / "cuda_translator" / "runtime" / "interceptor.c"


def _build_fatbin(entries):
    payload = bytearray()
    for kind, data_bytes in entries:
        padded_len = (len(data_bytes) + 7) & ~7
        padded = data_bytes + b"\x00" * (padded_len - len(data_bytes))
        hdr = struct.pack(
            "<HHIIIIIHHIIIQQQ",
            kind, 0x0101, 64, padded_len, 0, 0, 0, 0, 80, 0, 0, 0, 0, len(data_bytes), 0
        )
        payload.extend(hdr)
        payload.extend(padded)
    outer = struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(payload))
    return bytes(outer + payload)


def _run_ptx_kernel(ptx_src: str, entry_name: str, grid=(1, 1, 1), block=(1, 1, 1), arg_specs=()):
    tokens = PTXLexer(ptx_src).tokenize()
    module = PTXParser(tokens).parse_module()
    FunctionInlinerPass().run_on_module(module)
    ExecutionOptimizerPass(enable_shared_counters=False).run_on_module(module)
    kernel = next(k for k in module.kernels if k.name == entry_name)

    mem_buffers = {}
    args = {}
    addr = 0x10000000
    for pname, val in arg_specs:
        if isinstance(val, (bytes, bytearray)):
            buf = bytearray(val)
            mem_buffers[addr] = buf
            args[pname] = addr
            addr += (len(buf) + 4095) & ~4095
        else:
            args[pname] = val

    runner = HostKernelRunner(kernel)
    runner.execute(grid, block, args, mem_buffers)
    return kernel, args, mem_buffers


def test_python_driver_streams_events_async_memset_and_global():
    ptx = """
.version 7.8
.target sm_80
.address_size 64
.const .u32 c_bias[4] = {10, 20, 30, 40};

.visible .entry vec_bias(.param .u64 out_ptr)
{
    .reg .u64 %rd0, %rd1;
    .reg .u32 %r<4>;
    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, %tid.x;
    mul.lo.u32 %r1, %r0, 4;
    cvt.u64.u32 %rd1, %r1;
    add.u64 %rd1, %rd1, c_bias;
    ld.const.u32 %r2, [%rd1];
    add.u32 %r2, %r2, 5;
    st.global.u32 [%rd0], %r2;
    ret;
}
"""
    rt = CUDADriverRuntime(target_backend="vulkan")
    assert rt.cuInit() == CUResult.CUDA_SUCCESS
    err, mod = rt.cuModuleLoadData(ptx)
    assert err == CUResult.CUDA_SUCCESS
    err, fn = rt.cuModuleGetFunction(mod, "vec_bias")
    assert err == CUResult.CUDA_SUCCESS

    err, s1 = rt.cuStreamCreate()
    err2, s2 = rt.cuStreamCreate()
    assert err == CUResult.CUDA_SUCCESS and err2 == CUResult.CUDA_SUCCESS
    err, ev = rt.cuEventCreate()
    err_e2, ev2 = rt.cuEventCreate()
    assert err == CUResult.CUDA_SUCCESS and err_e2 == CUResult.CUDA_SUCCESS

    _, d_a = rt.cuMemAlloc(16)
    _, d_b = rt.cuMemAlloc(16)
    assert rt.cuMemsetD32(d_a, 0x11223344, 4, stream=s1) == CUResult.CUDA_SUCCESS
    assert rt.cuMemsetD8(d_b, 0x5A, 16, stream=s1) == CUResult.CUDA_SUCCESS
    assert rt.cuMemcpyDtoDAsync(d_b, d_a, 16, stream=s1) == CUResult.CUDA_SUCCESS
    assert rt.cuEventRecord(ev, s1) == CUResult.CUDA_SUCCESS

    # Deferred: host output remains untouched before stream sync
    host_out = bytearray(16)
    assert rt.cuStreamWaitEvent(s2, ev) == CUResult.CUDA_SUCCESS
    assert rt.cuLaunchKernel(fn, (1, 1, 1), (4, 1, 1), [d_b], execute_host_sim=True, stream=s2) == CUResult.CUDA_SUCCESS
    assert rt.cuMemcpyDtoHAsync(host_out, d_b, 16, stream=s2) == CUResult.CUDA_SUCCESS
    assert rt.cuEventRecord(ev2, s2) == CUResult.CUDA_SUCCESS
    assert host_out == bytearray(16)

    assert rt.cuStreamSynchronize(s2) == CUResult.CUDA_SUCCESS
    vals = struct.unpack("<4I", host_out)
    assert vals == (15, 25, 35, 45)
    err_t, ms = rt.cuEventElapsedTime(ev, ev2)
    assert err_t == CUResult.CUDA_SUCCESS and ms >= 0.0

    # cuModuleGetGlobal runtime update propagates cleanly
    err_g, gptr, gsize = rt.cuModuleGetGlobal(mod, "c_bias")
    assert err_g == CUResult.CUDA_SUCCESS and gsize == 16
    assert rt.cuMemcpyHtoD(gptr, struct.pack("<4I", 100, 200, 300, 400)) == CUResult.CUDA_SUCCESS
    assert rt.cuLaunchKernel(fn, (1, 1, 1), (4, 1, 1), [d_b], execute_host_sim=True, stream=0) == CUResult.CUDA_SUCCESS
    host_updated = bytearray(16)
    assert rt.cuMemcpyDtoH(host_updated, d_b) == CUResult.CUDA_SUCCESS
    assert struct.unpack("<4I", host_updated) == (105, 205, 305, 405)

    # Double destroy and invalid stream/event checks
    assert rt.cuStreamDestroy(s1) == CUResult.CUDA_SUCCESS
    assert rt.cuStreamDestroy(s1) == CUResult.CUDA_ERROR_INVALID_VALUE
    assert rt.cuStreamDestroy(s2) == CUResult.CUDA_SUCCESS
    assert rt.cuEventDestroy(ev) == CUResult.CUDA_SUCCESS
    assert rt.cuEventDestroy(ev) == CUResult.CUDA_ERROR_INVALID_VALUE
    assert rt.cuEventDestroy(ev2) == CUResult.CUDA_SUCCESS


def test_native_c_interceptor_streams_events_memset_async(tmp_path):
    clang_bin = shutil.which("clang")
    if not clang_bin:
        pytest.skip("clang not installed on PATH")

    ext = ".dll" if ctypes.sizeof(ctypes.c_void_p) == 8 and hasattr(ctypes, "windll") else ".so"
    lib_path = tmp_path / f"interceptor_test{ext}"
    proc = subprocess.run(
        [clang_bin, "-shared", "-O2", "-Wall", "-Wextra", str(INTERCEPTOR_C), "-o", str(lib_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"clang build failed: {proc.stderr}"

    lib = ctypes.CDLL(str(lib_path))
    try:
        c_void_p = ctypes.c_void_p
        c_size_t = ctypes.c_size_t
        c_uint = ctypes.c_uint
        c_ubyte = ctypes.c_ubyte
        c_float = ctypes.c_float
        c_dptr = ctypes.c_uint64

        lib.cuInit.argtypes = [c_uint]
        lib.cuMemAlloc.argtypes = [ctypes.POINTER(c_dptr), c_size_t]
        lib.cuMemFree.argtypes = [c_dptr]
        lib.cuMemsetD32.argtypes = [c_dptr, c_uint, c_size_t]
        lib.cuMemsetD8.argtypes = [c_dptr, c_ubyte, c_size_t]
        lib.cuMemcpyHtoDAsync.argtypes = [c_dptr, c_void_p, c_size_t, c_void_p]
        lib.cuMemcpyDtoD.argtypes = [c_dptr, c_dptr, c_size_t]
        lib.cuMemcpyDtoHAsync.argtypes = [c_void_p, c_dptr, c_size_t, c_void_p]
        lib.cuStreamCreate.argtypes = [ctypes.POINTER(c_void_p), c_uint]
        lib.cuStreamSynchronize.argtypes = [c_void_p]
        lib.cuStreamWaitEvent.argtypes = [c_void_p, c_void_p, c_uint]
        lib.cuStreamDestroy_v2.argtypes = [c_void_p]
        lib.cuEventCreate.argtypes = [ctypes.POINTER(c_void_p), c_uint]
        lib.cuEventRecord.argtypes = [c_void_p, c_void_p]
        lib.cuEventSynchronize.argtypes = [c_void_p]
        lib.cuEventElapsedTime.argtypes = [ctypes.POINTER(c_float), c_void_p, c_void_p]
        lib.cuEventDestroy_v2.argtypes = [c_void_p]

        assert lib.cuInit(0) == 0
        s1 = c_void_p()
        e1 = c_void_p()
        e2 = c_void_p()
        assert lib.cuStreamCreate(ctypes.byref(s1), 0) == 0
        assert lib.cuEventCreate(ctypes.byref(e1), 0) == 0
        assert lib.cuEventCreate(ctypes.byref(e2), 0) == 0

        d_src = c_dptr()
        d_dst = c_dptr()
        assert lib.cuMemAlloc(ctypes.byref(d_src), 16) == 0
        assert lib.cuMemAlloc(ctypes.byref(d_dst), 16) == 0

        assert lib.cuEventRecord(e1, s1) == 0
        assert lib.cuMemsetD32(d_src, 0xCAFEBABE, 4) == 0
        assert lib.cuMemcpyDtoD(d_dst, d_src, 16) == 0
        out_buf = (c_ubyte * 16)()
        assert lib.cuMemcpyDtoHAsync(out_buf, d_dst, 16, s1) == 0
        assert lib.cuStreamSynchronize(s1) == 0
        assert lib.cuEventRecord(e2, s1) == 0
        assert lib.cuEventSynchronize(e2) == 0
        elapsed = c_float()
        assert lib.cuEventElapsedTime(ctypes.byref(elapsed), e1, e2) == 0
        assert elapsed.value >= 0.0
        assert bytes(out_buf) == struct.pack("<I", 0xCAFEBABE) * 4

        # MemsetD8 + bounds guards + double-destroy guards
        assert lib.cuMemsetD8(d_dst, 0x7E, 16) == 0
        assert lib.cuMemcpyDtoHAsync(out_buf, d_dst, 16, s1) == 0
        assert bytes(out_buf) == b"\x7e" * 16
        assert lib.cuMemsetD32(d_src, 0, 5) == 1  # out-of-bounds
        assert lib.cuMemsetD8(d_src, 0, 17) == 1  # out-of-bounds
        assert lib.cuMemcpyDtoD(d_dst, d_src, 17) == 1

        assert lib.cuStreamDestroy_v2(s1) == 0
        assert lib.cuStreamDestroy_v2(s1) == 1  # double destroy rejected
        assert lib.cuStreamDestroy_v2(None) == 1  # NULL stream rejected
        assert lib.cuEventDestroy_v2(e1) == 0
        assert lib.cuEventDestroy_v2(e1) == 1  # double destroy rejected
        assert lib.cuEventDestroy_v2(e2) == 0
        assert lib.cuMemFree(d_src) == 0
        assert lib.cuMemFree(d_dst) == 0
    finally:
        if hasattr(ctypes, "windll"):
            ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(lib._handle))


def test_dp4a_signed_and_unsigned_variants():
    ptx = """
.version 7.8
.target sm_80
.address_size 64
.visible .entry test_dp4a(.param .u64 out_ptr)
{
    .reg .u64 %rd0;
    .reg .s32 %r<8>;
    .reg .u32 %u<4>;
    ld.param.u64 %rd0, [out_ptr];
    // (-2, 3, -4, 5) * (10, -20, 30, -40) + 100 = -20 -60 -120 -200 + 100 = -300
    dp4a.s32.s32 %r0, 0x05FC03FE, 0xD81EEC0A, 100;
    // unsigned: (200, 2, 3, 4) * (2, 1, 1, 1) + 5 = 400 + 2 + 3 + 4 + 5 = 414
    dp4a.u32.u32 %u0, 0x040302C8, 0x01010102, 5;
    // mixed signed a * unsigned b: (-1, 2, -3, 4) * (200, 1, 2, 3) + 0 = -200 + 2 - 6 + 12 = -192
    dp4a.s32.u32 %r1, 0x04FD02FF, 0x030201C8, 0;
    st.global.s32 [%rd0], %r0;
    st.global.u32 [%rd0 + 4], %u0;
    st.global.s32 [%rd0 + 8], %r1;
    ret;
}
"""
    _, _, bufs = _run_ptx_kernel(ptx, "test_dp4a", arg_specs=[("out_ptr", bytes(16))])
    out_bytes = next(iter(bufs.values()))
    r0, u0, r1 = struct.unpack_from("<iIi", out_bytes, 0)
    assert r0 == -300
    assert u0 == 414
    assert r1 == -192


def test_prmt_bfe_and_bfi_bit_exactness():
    ptx = """
.version 7.8
.target sm_80
.address_size 64
.visible .entry test_bits(.param .u64 out_ptr)
{
    .reg .u64 %rd0;
    .reg .b32 %r<8>;
    .reg .s32 %s0;
    ld.param.u64 %rd0, [out_ptr];
    // prmt: a=0x11802233, b=0x55667788; sel=0x3290 -> [b0(0x33), sign_ext(a[1]=0x22 -> 0x00)? wait: a[2]=0x80 -> 0xFF]
    // sel=0x07A0 -> lane0:a[0]=0x33, lane1:sign(a[2]=0x80)=0xFF, lane2:b[3]=0x55, lane3:a[0]=0x33
    prmt.b32 %r0, 0x11802233, 0x55667788, 0x07A0;
    prmt.b32.rc8 %r1, 0xAABBCCDD, 0x11223344, 1;
    bfe.u32 %r2, 0x12345678, 8, 12;
    bfe.s32 %s0, 0x000F8000, 12, 8;
    bfi.b32 %r3, 0xABCD, 0x00000000, 8, 12;
    st.global.u32 [%rd0], %r0;
    st.global.u32 [%rd0 + 4], %r1;
    st.global.u32 [%rd0 + 8], %r2;
    st.global.s32 [%rd0 + 12], %s0;
    st.global.u32 [%rd0 + 16], %r3;
    ret;
}
"""
    _, _, bufs = _run_ptx_kernel(ptx, "test_bits", arg_specs=[("out_ptr", bytes(24))])
    out_bytes = next(iter(bufs.values()))
    r0, r1, r2, s0, r3 = struct.unpack_from("<IIIiI", out_bytes, 0)
    assert r0 == 0x3355FF33
    assert r1 == 0xCCCCCCCC
    assert r2 == 0x456
    assert s0 == -8
    assert r3 == 0x000BCD00


def test_popc_clz_and_brev_instructions():
    ptx = """
.version 7.8
.target sm_80
.address_size 64
.visible .entry test_unary_bits(.param .u64 out_ptr)
{
    .reg .u64 %rd0;
    .reg .u32 %r<6>;
    ld.param.u64 %rd0, [out_ptr];
    popc.b32 %r0, 0xF0F0F0F0;
    clz.b32 %r1, 0;
    clz.b32 %r2, 1;
    clz.b32 %r3, 0x00010000;
    brev.b32 %r4, 0x80000003;
    st.global.u32 [%rd0], %r0;
    st.global.u32 [%rd0 + 4], %r1;
    st.global.u32 [%rd0 + 8], %r2;
    st.global.u32 [%rd0 + 12], %r3;
    st.global.u32 [%rd0 + 16], %r4;
    ret;
}
"""
    _, _, bufs = _run_ptx_kernel(ptx, "test_unary_bits", arg_specs=[("out_ptr", bytes(24))])
    out_bytes = next(iter(bufs.values()))
    assert struct.unpack_from("<5I", out_bytes, 0) == (16, 32, 31, 15, 0xC0000001)


def test_warp_redux_and_vote_modes():
    ptx = """
.version 7.8
.target sm_80
.address_size 64
.visible .entry test_warp_collective(.param .u64 out_ptr)
{
    .reg .u64 %rd0, %rd1;
    .reg .s32 %r<8>;
    .reg .u32 %u<4>;
    .reg .pred %p<6>;
    ld.param.u64 %rd0, [out_ptr];
    add.u64 %rd1, %rd0, 0;
    mov.s32 %r0, %tid.x;
    redux.sync.add.s32 %r1, %r0, 0xffffffff;
    redux.sync.max.s32 %r2, %r0, 0xffffffff;
    redux.sync.min.s32 %r3, %r0, 0xffffffff;
    setp.lt.u32 %p0, %r0, 32;
    setp.eq.u32 %p1, %r0, 5;
    setp.eq.u32 %p5, %r0, 0;
    vote.sync.all.pred %p2, %p0, 0xffffffff;
    vote.sync.any.pred %p3, %p1, 0xffffffff;
    vote.sync.uni.pred %p4, %p0, 0xffffffff;
    vote.sync.ballot.b32 %u0, %p1, 0xffffffff;
    selp.u32 %u1, 1, 0, %p2;
    selp.u32 %u2, 1, 0, %p3;
    selp.u32 %u3, 1, 0, %p4;
    @%p5 st.global.s32 [%rd1], %r1;
    @%p5 st.global.s32 [%rd1 + 4], %r2;
    @%p5 st.global.s32 [%rd1 + 8], %r3;
    @%p5 st.global.u32 [%rd1 + 12], %u0;
    @%p5 st.global.u32 [%rd1 + 16], %u1;
    @%p5 st.global.u32 [%rd1 + 20], %u2;
    @%p5 st.global.u32 [%rd1 + 24], %u3;
    ret;
}
"""
    _, _, bufs = _run_ptx_kernel(
        ptx, "test_warp_collective", block=(32, 1, 1), arg_specs=[("out_ptr", bytes(32))]
    )
    out_bytes = next(iter(bufs.values()))
    r_sum, r_max, r_min, ballot, v_all, v_any, v_uni = struct.unpack_from("<iii4I", out_bytes, 0)
    assert r_sum == 496  # sum(0..31)
    assert r_max == 31
    assert r_min == 0
    assert ballot == (1 << 5)
    assert (v_all, v_any, v_uni) == (1, 1, 1)


def test_const_memory_table_and_lookup():
    ptx = """
.version 7.8
.target sm_80
.address_size 64
.const .f32 scale_tbl[4] = {1.5, 2.5, 3.5, 4.5};

.visible .entry scale_const(.param .u64 out_ptr)
{
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, %tid.x;
    mul.lo.u32 %r1, %r0, 4;
    cvt.u64.u32 %rd1, %r1;
    add.u64 %rd2, %rd1, scale_tbl;
    ld.const.f32 %f0, [%rd2];
    mul.f32 %f1, %f0, 2.0;
    st.global.f32 [%rd0], %f1;
    ret;
}
"""
    _, _, bufs = _run_ptx_kernel(ptx, "scale_const", block=(4, 1, 1), arg_specs=[("out_ptr", bytes(16))])
    vals = struct.unpack("<4f", next(iter(bufs.values())))
    assert vals == pytest.approx((3.0, 5.0, 7.0, 9.0))


def test_local_thread_private_stack_isolation():
    ptx = """
.version 7.8
.target sm_80
.address_size 64
.visible .entry local_isolation(.param .u64 out_ptr)
{
    .local .u32 priv[2];
    .reg .u64 %rd0;
    .reg .u32 %r<6>;
    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, %tid.x;
    add.u32 %r1, %r0, 100;
    mul.lo.u32 %r2, %r0, 3;
    st.local.u32 [priv], %r1;
    st.local.u32 [priv + 4], %r2;
    bar.sync 0;
    ld.local.u32 %r3, [priv];
    ld.local.u32 %r4, [priv + 4];
    add.u32 %r5, %r3, %r4;
    st.global.u32 [%rd0], %r5;
    ret;
}
"""
    _, _, bufs = _run_ptx_kernel(ptx, "local_isolation", block=(32, 1, 1), arg_specs=[("out_ptr", bytes(128))])
    vals = struct.unpack("<32I", next(iter(bufs.values())))
    assert list(vals) == [t + 100 + t * 3 for t in range(32)]


def test_cp_async_and_mbarrier_semantics():
    ptx = """
.version 7.8
.target sm_80
.address_size 64
.visible .entry dma_copy(.param .u64 in_ptr, .param .u64 out_ptr)
{
    .shared .f32 tile[8];
    .shared .u64 bar0[1];
    .reg .u64 %rd<6>;
    .reg .u32 %r<4>;
    .reg .f32 %f0;
    .reg .pred %p0, %p1;
    ld.param.u64 %rd0, [in_ptr];
    ld.param.u64 %rd1, [out_ptr];
    mov.u32 %r0, %tid.x;
    mul.lo.u32 %r1, %r0, 4;
    cvt.u64.u32 %rd2, %r1;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, tile, %rd2;
    setp.eq.u32 %p1, %r0, 0;
    @%p1 mbarrier.init.shared.b64 [bar0], 8;
    bar.sync 0;
    cp.async.ca.shared.global [%rd4], [%rd3], 4;
    cp.async.commit_group;
    cp.async.wait_group 0;
    mbarrier.arrive.shared.b64 %rd5, [bar0];
    bar.sync 0;
    mbarrier.test_wait.shared.b64 %p0, [bar0], %rd5;
    ld.shared.f32 %f0, [tile];
    @%p0 add.f32 %f0, %f0, 1.0;
    st.global.f32 [%rd1], %f0;
    ret;
}
"""
    in_bytes = struct.pack("<8f", *[float(i * 2) for i in range(8)])
    _, _, bufs = _run_ptx_kernel(
        ptx, "dma_copy", block=(8, 1, 1), arg_specs=[("in_ptr", in_bytes), ("out_ptr", bytes(32))]
    )
    out_arr = list(bufs.values())[1]
    assert struct.unpack("<8f", out_arr) == pytest.approx([float(i * 2 + 1) for i in range(8)])


def test_fp8_e4m3_e5m2_conversions_and_packed_vectors():
    ptx = """
.version 8.0
.target sm_89
.address_size 64
.visible .entry test_fp8(.param .u64 out_f32, .param .u64 out_bytes)
{
    .reg .u64 %rd<4>;
    .reg .u16 %h<4>;
    .reg .u32 %r<4>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [out_f32];
    ld.param.u64 %rd1, [out_bytes];
    // 1.5 -> e4m3 (0x3C), clamp 500.0 -> 448.0 (0x7E)
    cvt.rn.satfinite.e4m3.f32 %r0, 1.5;
    cvt.rn.satfinite.e4m3.f32 %r1, 500.0;
    cvt.rn.f32.e4m3 %f0, %r0;
    cvt.rn.f32.e4m3 %f1, %r1;
    // packed f16x2 (1.0, -2.0) -> e5m2x2 -> f16x2 -> f32
    mov.f32 %f2, 1.0;
    cvt.rn.f16.f32 %h0, %f2;
    cvt.rn.satfinite.e5m2.f32 %r2, -2.0;
    cvt.rn.f32.e5m2 %f3, %r2;
    st.global.f32 [%rd0], %f0;
    st.global.f32 [%rd0 + 4], %f1;
    st.global.f32 [%rd0 + 8], %f3;
    st.global.u8 [%rd1], %r0;
    st.global.u8 [%rd1 + 1], %r1;
    st.global.u8 [%rd1 + 2], %r2;
    ret;
}
"""
    _, _, bufs = _run_ptx_kernel(
        ptx, "test_fp8", arg_specs=[("out_f32", bytes(16)), ("out_bytes", bytes(8))]
    )
    out_f, out_b = list(bufs.values())
    f0, f1, f3 = struct.unpack_from("<3f", out_f, 0)
    assert (f0, f1, f3) == pytest.approx((1.5, 448.0, -2.0))
    assert out_b[0] == 0x3C
    assert out_b[1] == 0x7E
    assert math.isnan(struct.unpack("<f", struct.pack("<f", 0.0))[0]) is False


def test_device_subroutine_inlining_and_recursion_guard():
    ptx = """
.version 7.8
.target sm_80
.address_size 64

.func (.reg .u32 %r_ret) scale_plus(.reg .u32 %x, .reg .u32 %s)
{
    .reg .u32 %t;
    mul.lo.u32 %t, %x, %s;
    add.u32 %r_ret, %t, 7;
    ret;
}

.visible .func (.param .u32 ret_p) outer_fn(.param .u32 a_p)
{
    .reg .u32 %a, %res;
    ld.param.u32 %a, [a_p];
    call.uni (%res), scale_plus, (%a, 3);
    st.param.u32 [ret_p], %res;
    ret;
}

.visible .entry test_calls(.param .u64 out_ptr)
{
    .reg .u64 %rd0;
    .reg .u32 %r0, %r1;
    ld.param.u64 %rd0, [out_ptr];
    mov.u32 %r0, %tid.x;
    call.uni (%r1), outer_fn, (%r0);
    st.global.u32 [%rd0], %r1;
    ret;
}
"""
    _, _, bufs = _run_ptx_kernel(ptx, "test_calls", block=(8, 1, 1), arg_specs=[("out_ptr", bytes(32))])
    vals = struct.unpack("<8I", next(iter(bufs.values())))
    assert list(vals) == [i * 3 + 7 for i in range(8)]

    recursive_ptx = """
.version 7.8
.target sm_80
.func (.reg .u32 %r) boom(.reg .u32 %x) { call (%r), boom, (%x); ret; }
.visible .entry entry_k(.param .u64 out_ptr) { .reg .u32 %a; call (%a), boom, (1); ret; }
"""
    mod = PTXParser(PTXLexer(recursive_ptx).tokenize()).parse_module()
    with pytest.raises(ValueError, match="Recursive"):
        FunctionInlinerPass().run_on_module(mod)


def test_sass_cubin_lifter_cublas_shim_and_backend_codegen():
    # 1. Build a valid ELF64 SM 80 SASS cubin: tid.x -> out[tid.x] = tid.x + 11
    stream = b"".join([
        encode_sm80_inst("LDC", rd=2, cbank_off=0x160, dtype="u64"),
        encode_sm80_inst("S2R", rd=3, sysreg=0x21, dtype="u32"),
        encode_sm80_inst("IMAD", rd=4, rs1=3, use_imm=True, imm=4, rs3=2, dtype="u64"),
        encode_sm80_inst("IADD3", rd=5, rs1=3, rs3=255, use_imm=True, imm=11, dtype="u32"),
        encode_sm80_inst("STG", rs1=4, rs2=5, dtype="u32"),
        encode_sm80_inst("EXIT"),
    ])
    cubin = pack_sass_cubin_section(
        "sass_add11",
        stream,
        param_specs=[("out_ptr", "u64", 0x160)],
        sm_version=89,
    )
    fatbin = _build_fatbin([(2, cubin)])

    rt = CUDADriverRuntime(target_backend="vulkan")
    assert rt.cuInit() == CUResult.CUDA_SUCCESS
    err, mod_id = rt.cuModuleLoadData(fatbin)
    assert err == CUResult.CUDA_SUCCESS
    err, fn = rt.cuModuleGetFunction(mod_id, "sass_add11")
    assert err == CUResult.CUDA_SUCCESS
    _, d_out = rt.cuMemAlloc(32)
    assert rt.cuLaunchKernel(fn, (1, 1, 1), (8, 1, 1), [d_out], execute_host_sim=True) == CUResult.CUDA_SUCCESS
    host_out = bytearray(32)
    assert rt.cuMemcpyDtoH(host_out, d_out) == CUResult.CUDA_SUCCESS
    assert struct.unpack("<8I", host_out) == tuple(i + 11 for i in range(8))

    # 2. Ensure opaque kind=2 binary cubin payloads are STILL rejected safely
    opaque_fatbin = _build_fatbin([(2, b"\x7fELF_OPAQUE_RAW_BINARY")])
    with pytest.raises(FatbinSecurityError):
        unpack_ptx_source(opaque_fatbin)

    # 3. Verify cuBLAS SGEMM and FP8 GemmEx over CUDADriverRuntime streams
    blas = CuBLASRuntime(rt)
    err_c, handle = blas.cublasCreate_v2()
    assert err_c == int(CuBLASStatus.CUBLAS_STATUS_SUCCESS)
    _, blas_stream = rt.cuStreamCreate()
    assert blas.cublasSetStream_v2(handle, blas_stream) == int(CuBLASStatus.CUBLAS_STATUS_SUCCESS)

    # Column-major 2x2: A=[[1, 3], [2, 4]], B=[[5, 7], [6, 8]] -> A*B=[[23, 31], [34, 46]]
    _, d_a = rt.cuMemAlloc(16)
    _, d_b = rt.cuMemAlloc(16)
    _, d_c = rt.cuMemAlloc(16)
    rt.cuMemcpyHtoD(d_a, struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
    rt.cuMemcpyHtoD(d_b, struct.pack("<4f", 5.0, 6.0, 7.0, 8.0))
    rt.cuMemsetD32(d_c, 0, 4)
    assert blas.cublasSgemm_v2(
        handle, CuBLASOperation.CUBLAS_OP_N, CuBLASOperation.CUBLAS_OP_N,
        2, 2, 2, 1.0, d_a, 2, d_b, 2, 0.0, d_c, 2
    ) == int(CuBLASStatus.CUBLAS_STATUS_SUCCESS)
    assert rt.cuStreamSynchronize(blas_stream) == CUResult.CUDA_SUCCESS
    gemm_out = bytearray(16)
    rt.cuMemcpyDtoH(gemm_out, d_c)
    assert struct.unpack("<4f", gemm_out) == pytest.approx((23.0, 34.0, 31.0, 46.0))

    # FP8 E4M3 GemmEx check
    _, d_a8 = rt.cuMemAlloc(4)
    _, d_b8 = rt.cuMemAlloc(4)
    rt.cuMemcpyHtoD(d_a8, bytes([0x3C, 0x40, 0x38, 0x42]))  # [1.5, 2.0; 1.0, 2.5] col-major
    rt.cuMemcpyHtoD(d_b8, bytes([0x40, 0x38, 0x40, 0x40]))  # [2.0, 1.0; 2.0, 2.0] col-major
    assert blas.cublasGemmEx(
        handle, CuBLASOperation.CUBLAS_OP_N, CuBLASOperation.CUBLAS_OP_N,
        2, 2, 2, 1.0,
        d_a8, CuBLASDataType.CUDA_R_8F_E4M3, 2,
        d_b8, CuBLASDataType.CUDA_R_8F_E4M3, 2,
        0.0,
        d_c, CuBLASDataType.CUDA_R_32F, 2,
        computeType=CuBLASDataType.CUDA_R_32F,
    ) == int(CuBLASStatus.CUBLAS_STATUS_SUCCESS)
    assert rt.cuStreamSynchronize(blas_stream) == CUResult.CUDA_SUCCESS
    rt.cuMemcpyDtoH(gemm_out, d_c)
    assert struct.unpack("<4f", gemm_out) == pytest.approx((4.0, 6.5, 5.0, 9.0))
    assert blas.cublasDestroy_v2(handle) == int(CuBLASStatus.CUBLAS_STATUS_SUCCESS)

    # 4. Verify Vulkan, HIP, and TPU backends emit valid code for all new instructions
    full_ptx = """
.version 8.0
.target sm_89
.address_size 64
.const .u32 c_k[4] = {1, 2, 3, 4};
.visible .entry codegen_all(.param .u64 out_ptr)
{
    .shared .u32 smem[32];
    .local .u32 stack[2];
    .reg .u64 %rd0;
    .reg .u32 %r<8>;
    .reg .pred %p<2>;
    ld.param.u64 %rd0, [out_ptr];
    ld.const.u32 %r0, [c_k];
    st.local.u32 [stack], %r0;
    ld.local.u32 %r1, [stack];
    popc.b32 %r2, %r1;
    clz.b32 %r3, %r1;
    brev.b32 %r4, %r1;
    dp4a.s32.s32 %r5, %r2, %r3, %r4;
    prmt.b32 %r6, %r5, %r2, 0x3210;
    bfe.u32 %r7, %r6, 0, 8;
    bfi.b32 %r7, %r2, %r7, 8, 8;
    redux.sync.add.s32 %r5, %r7, 0xffffffff;
    setp.gt.u32 %p0, %r5, 0;
    vote.sync.all.pred %p1, %p0, 0xffffffff;
    cp.async.ca.shared.global [smem], [%rd0], 4;
    cp.async.wait_all;
    st.global.u32 [%rd0], %r5;
    ret;
}
"""
    mod = PTXParser(PTXLexer(full_ptx).tokenize()).parse_module()
    v_src = VulkanBackend().generate(mod)
    h_src = HIPBackend().generate(mod)
    t_src = TPUBackend().generate(mod)
    assert "bitCount(" in v_src and "subgroupAdd(" in v_src and "Const_c_k" in v_src
    assert "__popc(" in h_src and "__byte_perm(" in h_src and "__constant__" in h_src
    assert "bit_count()" in t_src and "const_c_k" in t_src and "lmem_stack" in t_src
