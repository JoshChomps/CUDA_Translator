"""Regression tests for the bugs found while porting to Rust.

Each PTX input lives in tests/regressions/ so the Rust differential harness
(rust/difftest/build_corpus.py) runs the same files.
"""

import copy
import ctypes
import re
import shutil
import struct
import subprocess
import time
from pathlib import Path

import pytest

from cuda_translator.backend.hip_backend import HIPBackend
from cuda_translator.frontend.ptx_lexer import PTXLexer
from cuda_translator.frontend.ptx_parser import PTXParser, PTXParserError
from cuda_translator.runtime.driver_api import CUDADriverRuntime, CUResult
from cuda_translator.runtime.host_runner import HostKernelRunner
from cuda_translator.transform.function_inliner import FunctionInlinerPass
from cuda_translator.transform.optimizer import ExecutionOptimizerPass

REG = Path(__file__).parent / "regressions"
REPO = Path(__file__).parent.parent
INTERCEPTOR_C = REPO / "cuda_translator" / "runtime" / "interceptor.c"
THREAD_STRESS_C = REPO / "tests" / "fixtures" / "thread_stress.c"


def _parse(name_or_text: str):
    text = (REG / name_or_text).read_text(encoding="utf-8") if name_or_text.endswith(".ptx") else name_or_text
    return PTXParser(PTXLexer(text).tokenize()).parse_module()


def _run(kernel, threads, args, buffers):
    HostKernelRunner(kernel).execute((1, 1, 1), (threads, 1, 1), args, buffers)


# --- Bug 2: a predicated call must only run where the predicate holds --------
def test_bug02_predicated_call_respects_predicate():
    module = FunctionInlinerPass().run_on_module(_parse("bug02_predicated_call.ptx"))
    out = bytearray(8)
    _run(module.kernels[0], 2, {"out_ptr": 0x1000}, {0x1000: out})
    # Thread 0 has %p1 set and calls inc(10); thread 1 skips the call.
    assert struct.unpack("<2I", out) == (11, 10)


# --- Bug 3: a loop inside an inlined function branches to its own label ------
def test_bug03_loop_label_inside_inlined_function():
    module = FunctionInlinerPass().run_on_module(_parse("bug03_loop_in_func.ptx"))
    out = bytearray(4)
    _run(module.kernels[0], 1, {"out_ptr": 0x1000}, {0x1000: out})
    assert struct.unpack("<I", out)[0] == 0 + 1 + 2 + 3 + 4
    hip = HIPBackend().generate(module)
    labels = set(re.findall(r"^\s*(\w+):\s*$", hip, re.M))
    targets = set(re.findall(r"goto (\w+);", hip))
    assert targets and targets <= labels


def _optimized_equals_unoptimized(name, buffers, args, threads=1):
    module = _parse(name)
    plain = copy.deepcopy(module)
    ExecutionOptimizerPass().run_on_module(module)
    got = {k: bytearray(v) for k, v in buffers.items()}
    ref = {k: bytearray(v) for k, v in buffers.items()}
    _run(module.kernels[0], threads, args, got)
    _run(plain.kernels[0], threads, args, ref)
    return module, got, ref


# --- Bug 4: four loads from two different pointers are not one float4 load ---
def test_bug04_coalescer_keeps_two_pointers_apart():
    a = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    b = struct.pack("<4f", 10.0, 20.0, 30.0, 40.0)
    module, got, ref = _optimized_equals_unoptimized(
        "bug04_coalesce_two_pointers.ptx", {0x1000: a, 0x2000: b, 0x3000: bytes(4)},
        {"a_ptr": 0x1000, "b_ptr": 0x2000, "out_ptr": 0x3000})
    assert struct.unpack("<f", got[0x3000])[0] == 1.0 + 2.0 + 30.0 + 40.0
    assert got == ref
    loads = [i for b in module.kernels[0].blocks for i in b.instructions if type(i).__name__ == "LoadInst" and i.dest.startswith("{")]
    assert all(i.dest.count(",") == 1 for i in loads)  # two float2 loads, no float4


# --- Bug 5: two loads followed by two stores no longer crash the coalescer ---
def test_bug05_loads_then_stores_coalesce_without_crash():
    a = struct.pack("<4f", 1.5, 2.5, 0.0, 0.0)
    _, got, ref = _optimized_equals_unoptimized(
        "bug05_loads_then_stores.ptx", {0x1000: a, 0x3000: bytes(4)}, {"a_ptr": 0x1000, "out_ptr": 0x3000})
    assert struct.unpack("<4f", got[0x1000]) == (1.5, 2.5, 1.5, 2.5)
    assert got == ref


# --- Bug 6: the inline limit counts nesting, not call sites ------------------
def test_bug06_seventeen_sequential_calls_inline():
    module = FunctionInlinerPass().run_on_module(_parse("bug06_seventeen_calls.ptx"))
    out = bytearray(4)
    _run(module.kernels[0], 1, {"out_ptr": 0x1000}, {0x1000: out})
    assert struct.unpack("<I", out)[0] == 17


def test_bug06_nesting_limit_is_depth():
    module = FunctionInlinerPass().run_on_module(_parse("bug06_nesting_16.ptx"))
    out = bytearray(4)
    _run(module.kernels[0], 1, {"out_ptr": 0x1000}, {0x1000: out})
    assert struct.unpack("<I", out)[0] == 1
    with pytest.raises(ValueError, match=r"exceeded max depth \(16\)"):
        FunctionInlinerPass().run_on_module(_parse("bad_bug06_nesting_17.ptx"))


def test_bug06_call_site_cap():
    src = (REG / "bug06_seventeen_calls.ptx").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="exceeded 8 call sites"):
        FunctionInlinerPass(max_inline_sites=8).run_on_module(_parse(src))


# --- Bug 7: `[%rd1+8]` parses like `[%rd1 + 8]` ------------------------------
def test_bug07_offset_without_spaces():
    tight = _parse("bug07_offset_without_spaces.ptx")
    spaced = _parse((REG / "bug07_offset_without_spaces.ptx").read_text(encoding="utf-8")
                    .replace("+8]", " + 8]").replace("+12]", " + 12]").replace("+-4]", " + -4]"))
    assert repr(tight) == repr(spaced)
    insts = tight.kernels[0].blocks[0].instructions
    assert [getattr(i, "offset", None) for i in insts[1:4]] == [8, 12, -4]


# --- Bug 8: vector-qualified fma/mad is a parse error, as in ptxas ------------
@pytest.mark.parametrize("name, message", [
    ("bad_bug08_fma_vector_qualifier.ptx", "Vector qualifier is not allowed for instruction 'fma' at L6:5"),
    ("bad_bug08_mad_v4.ptx", "Vector qualifier is not allowed for instruction 'mad' at L6:5"),
    ("bad_bug08_fma_packed_f32x2.ptx", "Packed type 'f32x2' is not supported for instruction 'fma' at L6:5"),
])
def test_bug08_vector_fma_is_a_parse_error(name, message):
    with pytest.raises(PTXParserError, match=re.escape(message)):
        _parse(name)


# --- Bug 9: cuModuleLoadData returns an error code instead of raising --------
@pytest.mark.parametrize("source, expected", [
    ((REG / "bad_bug08_fma_vector_qualifier.ptx").read_text(encoding="utf-8"), CUResult.CUDA_ERROR_INVALID_PTX),
    ((REG / "bad_bug06_nesting_17.ptx").read_text(encoding="utf-8"), CUResult.CUDA_ERROR_INVALID_PTX),
    (".version 7.8\n.visible .entry k(.param .u64 p) { .reg .u32 %r<4>; mov.u32 %r1, %tid.x;\n", CUResult.CUDA_ERROR_INVALID_PTX),
    (".visible .entry (.param .u64 p) { ret; }\n", CUResult.CUDA_ERROR_INVALID_IMAGE),
    ("not valid ptx code", CUResult.CUDA_ERROR_INVALID_IMAGE),
])
def test_bug09_module_load_returns_codes(source, expected):
    rt = CUDADriverRuntime()
    rt.cuInit(0)
    assert rt.cuModuleLoadData(source) == (expected, None)
    assert rt.cuModuleLoadData(source.encode("utf-8")) == (expected, None)


# --- Bug 10: the async copies take (dst, src, ByteCount, hStream) ------------
def test_bug10_async_copy_positional_count():
    rt = CUDADriverRuntime()
    rt.cuInit(0)
    _, d = rt.cuMemAlloc(8)
    assert rt.cuMemcpyHtoDAsync(d, bytes(range(1, 9)), 4) == CUResult.CUDA_SUCCESS
    assert rt.cuCtxSynchronize() == CUResult.CUDA_SUCCESS
    out = bytearray(8)
    rt.cuMemcpyDtoH(out, d)
    assert bytes(out) == bytes([1, 2, 3, 4, 0, 0, 0, 0])
    _, s = rt.cuStreamCreate()
    host = bytearray(8)
    assert rt.cuMemcpyDtoHAsync(host, d, 2, s) == CUResult.CUDA_SUCCESS
    assert rt.cuStreamSynchronize(s) == CUResult.CUDA_SUCCESS
    assert bytes(host) == bytes([1, 2, 0, 0, 0, 0, 0, 0])
    assert rt.cuMemcpyHtoDAsync(d, b"\x09" * 8, 4, 999) == CUResult.CUDA_ERROR_INVALID_VALUE


def _build_c(tmp_path, src, name, shared):
    clang = shutil.which("clang")
    if not clang:
        pytest.skip("clang not installed on PATH")
    windows = hasattr(ctypes, "windll")
    out = tmp_path / (name + (".dll" if shared and windows else ".so" if shared else ".exe" if windows else ""))
    cmd = [clang, "-O2", str(src), "-o", str(out)] + (["-shared"] if shared else [])
    if not windows:
        cmd += ["-fPIC", "-pthread"] + ([] if shared else ["-ldl"])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return out


# --- Bug 11: cuEventElapsedTime is negative when the end came first ----------
def test_bug11_c_interceptor_elapsed_time_is_signed(tmp_path):
    lib = ctypes.CDLL(str(_build_c(tmp_path, INTERCEPTOR_C, "interceptor_elapsed", shared=True)))
    lib.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
    lib.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
    assert lib.cuInit(0) == 0
    start, end = ctypes.c_void_p(), ctypes.c_void_p()
    assert lib.cuEventCreate(ctypes.byref(start), 0) == 0
    assert lib.cuEventCreate(ctypes.byref(end), 0) == 0
    assert lib.cuEventRecord(end, None) == 0
    time.sleep(0.01)
    assert lib.cuEventRecord(start, None) == 0
    ms = ctypes.c_float()
    assert lib.cuEventElapsedTime(ctypes.byref(ms), start, end) == 0
    assert -1000.0 < ms.value < -5.0
    assert lib.cuEventElapsedTime(ctypes.byref(ms), end, start) == 0
    assert 5.0 < ms.value < 1000.0


# --- Bug 12: the C interceptor is safe to call from several threads ----------
def test_bug12_c_interceptor_thread_safety(tmp_path):
    lib = _build_c(tmp_path, INTERCEPTOR_C, "interceptor_threads", shared=True)
    stress = _build_c(tmp_path, THREAD_STRESS_C, "thread_stress", shared=False)
    proc = subprocess.run([str(stress), str(lib), "8", "5000"], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "failed_calls=0 bad_readbacks=0" in proc.stdout


# --- Bug 13: vector-typed .const variables (crashed with AttributeError) ------
def test_bug13_const_vector_initializers():
    module = _parse("bug13_const_vector_initializers.ptx")
    assert struct.unpack("<4f", module.const_data["cv"]) == (1.5, 2.5, 3.5, 4.5)
    assert struct.unpack("<4I", module.const_data["cu"]) == (1, 2, 3, 4)
    rt = CUDADriverRuntime()
    rt.cuInit(0)
    err, mid = rt.cuModuleLoadData((REG / "bug13_const_vector_initializers.ptx").read_text(encoding="utf-8"))
    assert err == CUResult.CUDA_SUCCESS
    err, dptr, size = rt.cuModuleGetGlobal(mid, "cv")
    assert (err, size) == (CUResult.CUDA_SUCCESS, 16)
    assert struct.unpack("<4f", bytes(rt.allocations[dptr].buffer[:16])) == (1.5, 2.5, 3.5, 4.5)


def test_bug13_const_vector_scalar_init_is_a_parse_error():
    # ptxas: "Initial value type mismatch".
    with pytest.raises(PTXParserError, match=r"Initial value type mismatch for vector \.const 'cv' at L4:22"):
        _parse("bad_bug13_const_vector_scalar_init.ptx")


# --- Bug 14: wmma.mma without operands (crashed with IndexError) -------------
def test_bug14_wmma_mma_without_operands_is_a_parse_error():
    with pytest.raises(PTXParserError, match=r"Arguments mismatch for instruction 'wmma\.mma': no operands at L6:5"):
        _parse("bad_bug14_wmma_mma_no_operands.ptx")


# --- Bug 15: `.param .u64 .ptr [.space] [.align N]` kernel parameters --------
def test_bug15_param_pointer_attributes():
    kernel = _parse("bug15_param_ptr_attributes.ptx").kernels[0]
    assert [(p.name, p.is_pointer) for p in kernel.params] == [("in_param", True), ("out_param", True), ("n", False)]


def test_bug15_clang_ptx_parses():
    ref = REPO / "tests" / "fixtures" / "kernels" / "reference.ptx"
    module = _parse(ref.read_text(encoding="utf-8"))
    assert len(module.kernels) == 13
    assert all(p.is_pointer for p in module.kernels[0].params[:3])


# --- Bug 16: cuModuleUnload was missing ---------------------------------------
def test_bug16_module_unload_python_driver():
    rt = CUDADriverRuntime()
    assert rt.cuModuleUnload(1) == CUResult.CUDA_ERROR_NOT_INITIALIZED
    rt.cuInit(0)
    err, mid = rt.cuModuleLoadData((REG / "bug13_const_vector_initializers.ptx").read_text(encoding="utf-8"))
    _, kernel = rt.cuModuleGetFunction(mid, "k")
    _, dptr, _ = rt.cuModuleGetGlobal(mid, "cv")
    assert rt.cuModuleUnload(mid) == CUResult.CUDA_SUCCESS
    assert dptr not in rt.allocations  # the .const globals are freed
    assert rt.cuModuleUnload(mid) == CUResult.CUDA_ERROR_INVALID_HANDLE
    assert rt.cuModuleUnload(0) == CUResult.CUDA_ERROR_INVALID_HANDLE
    assert rt.cuLaunchKernel(kernel, (1, 1, 1), (32, 1, 1), []) == CUResult.CUDA_ERROR_INVALID_HANDLE
    assert rt.cuModuleGetFunction(mid, "k")[0] == CUResult.CUDA_ERROR_INVALID_IMAGE


def test_bug16_module_unload_c_interceptor(tmp_path):
    lib = ctypes.CDLL(str(_build_c(tmp_path, INTERCEPTOR_C, "interceptor_unload", shared=True)))
    lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
    lib.cuModuleLoadData.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.cuGetProcAddress.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_uint64]
    assert lib.cuInit(0) == 0
    mod = ctypes.c_void_p()
    assert lib.cuModuleLoadData(ctypes.byref(mod), b".version 7.8\n") == 0
    assert lib.cuModuleUnload(None) == 400
    assert lib.cuModuleUnload(mod) == 0
    pfn = ctypes.c_void_p()
    assert lib.cuGetProcAddress(b"cuModuleUnload", ctypes.byref(pfn), 12000, 0) == 0 and pfn.value


# --- Bug 17: .const data is limited to 64 KB per file, as in ptxas ----------
def test_bug17_const_limit():
    module = _parse("bug17_const_exactly_64k.ptx")
    assert [(a.name, a.count) for a in module.const_allocs] == [("a", 16000), ("b", 384)]
    # ptxas: "File uses too much global constant data (0x10040 bytes, 0x10000 max)"
    with pytest.raises(PTXParserError, match=re.escape(
            "File uses too much global constant data (0x10040 bytes, 0x10000 max) at L5:13")):
        _parse("bad_bug17_const_over_64k.ptx")


def test_bug17_huge_const_is_rejected_before_allocating():
    import tracemalloc
    src = ".version 7.8\n.const .u32 c[2147483647] = {1, 2, 3, 4};\n.visible .entry k(.param .u64 p) { ret; }\n"
    tracemalloc.start()
    with pytest.raises(PTXParserError, match=re.escape("(0x1fffffffc bytes, 0x10000 max)")):
        _parse(src)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 10 * 1024 * 1024  # it used to zero-fill 8.5 GB
    rt = CUDADriverRuntime()
    rt.cuInit(0)
    assert rt.cuModuleLoadData(src)[0] == CUResult.CUDA_ERROR_INVALID_PTX


# --- Bug 18: integer literals beyond 128 bits are rejected, as in ptxas ------
@pytest.mark.parametrize("name, where", [
    ("bad_bug18_lop3_literal_overflow.ptx", "L9:34"),
    ("bad_bug18_offset_literal_overflow.ptx", "L9:29"),
])
def test_bug18_literal_overflow(name, where):
    with pytest.raises(PTXParserError, match=r"Constant overflow: \+?9{41} at " + where):
        _parse(name)


def test_bug18_literals_at_the_128_bit_limits_parse():
    # ptxas itself stops lower (decimal literals from 45 * 2**64 on); the
    # translator accepts up to the signed 128-bit range, in Python and Rust alike.
    insts = _parse("bug18_literals_at_128_bit_limits.ptx").kernels[0].blocks[0].instructions
    assert [getattr(i, "src2", None) for i in insts[1:3]] == [str(2**127 - 1), str(-(2**127))]


# --- Bugs 19-27: found by running real clang/nvcc PTX on the RTX 4060 --------
# The HIP checks here are on the generated
# source and, where clang++ is installed, on whether it compiles for an NVIDIA
# GPU through the shim headers in tests/fixtures/cuda_shim.

SHIM = REPO / "tests" / "fixtures" / "cuda_shim"


def _hip(name: str) -> str:
    from cuda_translator.transform.warp_to_wavefront import WarpToWavefrontPass
    module = FunctionInlinerPass().run_on_module(_parse(name))
    WarpToWavefrontPass(target_wavefront_size=64).run_on_module(module)
    return HIPBackend(target_wavefront_size=64).generate(module)


def _assert_hip_compiles(code: str, tmp_path: Path) -> None:
    clang = shutil.which("clang++")
    if clang is None:
        return  # the source checks still ran
    src = tmp_path / "k.hip.cu"
    src.write_text(code, encoding="utf-8")
    p = subprocess.run([clang, "-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_89", "-nocudainc",
                        "-nocudalib", "-O2", "-S", f"-I{SHIM}", str(src), "-o", str(tmp_path / "k.ptx")],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]


def _floats(buf) -> tuple:
    return struct.unpack(f"<{len(buf) // 4}f", bytes(buf))


# --- Bug 19: `[%rd0+0x10]` (hex offset without spaces) ------------------------
def test_bug19_hex_offset_without_spaces():
    tight = _parse("bug19_hex_offset_without_spaces.ptx")
    spaced = _parse((REG / "bug19_hex_offset_without_spaces.ptx").read_text(encoding="utf-8")
                    .replace("+0x10]", " + 16]").replace("+0x8]", " + 8]").replace("-0x4]", " - 4]"))
    assert repr(tight) == repr(spaced)
    insts = tight.kernels[0].blocks[0].instructions
    assert [getattr(i, "offset", None) for i in insts[1:4]] == [16, 8, -4]


# --- Bug 20: a call's `{ // callseq }` scope ended the kernel body ------------
def test_bug20_code_after_a_callseq_scope_is_kept():
    kernel = _parse("bug20_device_call_callseq.ptx").kernels[0]
    insts = [i for b in kernel.blocks for i in b.instructions]
    # the store after the call and the ret used to be dropped silently
    assert type(insts[-2]).__name__ == "StoreInst" and insts[-2].ptr == "%rd4"
    assert type(insts[-1]).__name__ == "ReturnInst"


# --- Bug 21: device calls: `.param` declared in a body, `st.param` ------------
def test_bug21_device_call_param_registers(tmp_path):
    kernel = _parse("bug20_device_call_callseq.ptx").kernels[0]
    assert str(kernel.registers["param0"]) == "b32" and str(kernel.registers["retval0"]) == "b32"
    module = FunctionInlinerPass().run_on_module(_parse("bug20_device_call_callseq.ptx"))
    src = bytearray(struct.pack("<2f", 1.5, -2.0))
    out = bytearray(8)
    _run(module.kernels[0], 2, {"k_param_0": 0x10000000, "k_param_1": 0x20000000},
         {0x10000000: src, 0x20000000: out})
    assert _floats(out) == (4.0, -3.0)  # helper(x) = 2x + 1
    code = _hip("bug20_device_call_callseq.ptx")
    assert "param0 = r_r2;" in code and "r_r3 = retval0;" in code
    _assert_hip_compiles(code, tmp_path)


# --- Bug 22: float instructions on .b32 registers ------------------------------
def test_bug22_float_ops_on_b32_registers(tmp_path):
    module = _parse("bug22_float_ops_on_b32.ptx")
    src = bytearray(struct.pack("<2f", 1.5, -2.0))
    out = bytearray(8)
    _run(module.kernels[0], 2, {"k_param_0": 0x10000000, "k_param_1": 0x20000000},
         {0x10000000: src, 0x20000000: out})
    assert _floats(out) == (3.0, 4.0)  # |2x|
    code = _hip("bug22_float_ops_on_b32.ptx")
    assert "r_r3 = __float_as_uint(__uint_as_float(r_r2) + __uint_as_float(r_r2));" in code
    assert "r_p1 = (__uint_as_float(r_r2) > 0.0f);" in code
    _assert_hip_compiles(code, tmp_path)


# --- Bug 23: HIP explicit address arithmetic, shared arrays, widening ----------
def test_bug23_hip_explicit_address_arithmetic(tmp_path):
    code = _hip("bug23_explicit_addressing.ptx")
    assert "r_p1 = (((int)r_r5) >= ((int)r_r1));" in code  # signed compare on .b32
    assert "r_rd5 = (int64_t)(((int)r_r5)) * (int64_t)(4);" in code  # mul.wide.s32
    assert "r_rd6 = ((uint64_t)(uintptr_t)r_rd3) + r_rd5;" in code  # byte address
    assert "r_r6 = (*((unsigned int*)(uintptr_t)(r_rd6)));" in code  # no [global_idx]
    assert "r_rd8 = ((uint64_t)(uintptr_t)tile);" in code  # shared array address
    assert "__shared__ __attribute__((aligned(16))) uint8_t tile[" in code
    _assert_hip_compiles(code, tmp_path)


# --- Bug 24: integer mad.lo became fmaf -------------------------------------
def test_bug24_integer_mad_is_not_fmaf():
    code = _hip("bug23_explicit_addressing.ptx")
    assert "r_r5 = r_r2 * r_r3 + r_r4;" in code
    assert "fmaf" not in code


# --- Bug 25: the half-wavefront mask dropped threads 32..63 -------------------
def test_bug25_no_half_wavefront_mask():
    code = _hip("bug23_explicit_addressing.ptx")
    assert "(tid_x % 64) >= 32" not in code


# --- Bug 26: `atom.relaxed.sys.global.add` was read as op "relaxed" -----------
def test_bug26_atom_memory_order_and_scope_qualifiers():
    module = _parse("bug26_atom_qualifiers_histogram.ptx")
    atom = [i for k in module.kernels for b in k.blocks for i in b.instructions if type(i).__name__ == "AtomicOpInst"]
    assert [(a.op, str(a.data_type)) for a in atom] == [("add", "u32"), ("max", "u32")]
    assert "atomicMax(((unsigned int*)(uintptr_t)(r_rd4)), r_r1)" in _hip("bug26_atom_qualifiers_histogram.ptx")


# --- Bug 27: atomics were aggregated into one address even per-thread ones -----
def test_bug27_atomic_aggregation_needs_a_uniform_address(tmp_path):
    module = _parse("bug26_atom_qualifiers_histogram.ptx")
    ExecutionOptimizerPass().run_on_module(module)
    hist = bytearray(16)
    _run(module.kernels[0], 8, {"k_param_0": 0x10000000}, {0x10000000: hist})
    assert struct.unpack("<4I", hist) == (2, 2, 2, 2)
    assert not module.kernels[0].shared_allocs  # not aggregated
    code = _hip("bug26_atom_qualifiers_histogram.ptx")
    assert "atomicAdd(((unsigned int*)(uintptr_t)(r_rd4)), 1)" in code
    _assert_hip_compiles(code, tmp_path)
