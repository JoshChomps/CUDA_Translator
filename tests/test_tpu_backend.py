"""Comprehensive Verification & Microarchitecture Alignment Suite for Google Cloud TPU Backend.

Validates:
1. PTX to Google Cloud TPU (Pallas / JAX / Mosaic) translation.
2. Complete Python syntax and AST compilation across all benchmark kernels.
3. On-chip VMEM scratchpad allocation (lowered from CUDA .shared memory).
4. TPU Systolic Matrix Multiply Unit (MXU) lowering from CUDA WMMA Tensor Cores.
5. In-memory execution and bit-exact numerical parity using JAX/NumPy.
6. LOP3 bitwise truth table synthesis for quantized neural operations on TPU.
7. CLI and Driver API integration for the TPU backend.
"""

import math
import numpy as np
import pytest
from pathlib import Path

from cuda_translator.frontend.ptx_lexer import PTXLexer
from cuda_translator.frontend.ptx_parser import PTXParser
from cuda_translator.transform.warp_to_wavefront import WarpToWavefrontPass
from cuda_translator.transform.lds_normalizer import LDSNormalizerPass
from cuda_translator.transform.matrix_accelerator import MatrixAcceleratorPass
from cuda_translator.backend.tpu_backend import TPUBackend
from cuda_translator.runtime.driver_api import CUDADriverRuntime, CUResult


BENCHMARK_DIR = Path(__file__).parent.parent / "benchmarks" / "kernels"
BENCHMARK_FILES = [
    "vector_add.ptx",
    "warp_shuffle.ptx",
    "matrix_wmma.ptx",
    "packed_bf16x2_fma.ptx",
    "lop3_lut_unpack.ptx"
]


@pytest.mark.parametrize("ptx_file", BENCHMARK_FILES)
def test_tpu_backend_code_generation_and_syntax(ptx_file: str):
    """Verify that every benchmark PTX kernel compiles cleanly to valid Python/Pallas TPU code."""
    src = (BENCHMARK_DIR / ptx_file).read_text(encoding="utf-8")
    module = PTXParser(PTXLexer(src).tokenize()).parse_module()

    WarpToWavefrontPass().run_on_module(module)
    LDSNormalizerPass().run_on_module(module)
    MatrixAcceleratorPass(target_backend="tpu").run_on_module(module)

    backend = TPUBackend(block_size_x=32, grid_size_x=1)
    tpu_code = backend.generate(module)

    # 1. Structural checks
    assert "from jax.experimental import pallas as pl" in tpu_code
    assert "import jax.numpy as jnp" in tpu_code
    assert f"def {module.kernels[0].name}_kernel" in tpu_code
    assert f"def {module.kernels[0].name}" in tpu_code

    # 2. Strict Python syntax validation
    compiled_ast = compile(tpu_code, f"<tpu_{ptx_file}>", "exec")
    assert compiled_ast is not None


def test_tpu_vmem_scratchpad_allocation():
    """Verify that CUDA .shared allocations map directly to TPU on-chip VMEM scratchpads."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry vmem_kernel(.param .u64 in_ptr)
    {
        .shared .align 4 .f32 lds_scratch[256];
        .reg .b64 %rd0;
        .reg .f32 %val;
        ld.param.u64 %rd0, [in_ptr];
        ld.global.f32 %val, [%rd0];
        st.shared.f32 [lds_scratch], %val;
        bar.sync 0;
        ld.shared.f32 %val, [lds_scratch];
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    LDSNormalizerPass().run_on_module(module)

    backend = TPUBackend(block_size_x=32)
    code = backend.generate(module)

    # Verify on-chip VMEM scratchpad allocation
    assert "smem_lds_scratch = jnp.zeros(" in code
    assert "VMEM lockstep barrier synchronization" in code
    compile(code, "<vmem_test>", "exec")


def test_tpu_mxu_systolic_matrix_multiplication():
    """Verify that CUDA WMMA Tensor Core operations lower to TPU Systolic MXU operations (jnp.matmul)."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry wmma_tpu_kernel(
        .param .u64 a_ptr,
        .param .u64 b_ptr,
        .param .u64 c_ptr,
        .param .u64 d_ptr
    )
    {
        .reg .b64 %rd0, %rd1, %rd2, %rd3;
        ld.param.u64 %rd0, [a_ptr];
        ld.param.u64 %rd1, [b_ptr];
        ld.param.u64 %rd2, [c_ptr];
        ld.param.u64 %rd3, [d_ptr];

        wmma.load.a.sync.aligned.row.m16n16k16.f16 %fa, [%rd0], 16;
        wmma.load.b.sync.aligned.row.m16n16k16.f16 %fb, [%rd1], 16;
        wmma.load.c.sync.aligned.row.m16n16k16.f32 %fc, [%rd2], 16;

        wmma.mma.sync.aligned.row.row.m16n16k16.f32.f16 %fd, %fa, %fb, %fc;

        wmma.store.d.sync.aligned.row.m16n16k16.f32 [%rd3], %fd, 16;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    MatrixAcceleratorPass(target_backend="tpu").run_on_module(module)

    backend = TPUBackend()
    code = backend.generate(module)

    # Verify MXU systolic matrix multiply
    assert "jnp.matmul(r_fa, r_fb) + r_fc" in code
    assert "r_fa = jnp.reshape(a_ptr[0:256], (16, 16))" in code
    assert "d_ptr[0:256] = jnp.reshape(r_fd, (256,))" in code

    # Execute generated code in isolated namespace and verify mathematical parity
    env = {}
    exec(code, env)
    fn = env["wmma_tpu_kernel"]

    # 16x16 input matrices
    a_mat = np.ones((256,), dtype=np.float32) * 2.0
    b_mat = np.ones((256,), dtype=np.float32) * 3.0
    c_mat = np.ones((256,), dtype=np.float32) * 1.0
    d_mat = np.zeros((256,), dtype=np.float32)

    fn(a_mat, b_mat, c_mat, d_mat)

    # Expected: D = A * B + C
    # A = 2*ones(16,16), B = 3*ones(16,16) -> (A*B)[i,j] = sum_k(2 * 3) = 16 * 6 = 96.0
    # Plus C (1.0) = 97.0
    d_reshaped = d_mat.reshape((16, 16))
    assert np.allclose(d_reshaped, 97.0), f"Expected 97.0 on MXU tile, got {d_reshaped[0, 0]}"


def test_tpu_vector_add_execution_parity():
    """Verify end-to-end execution of vector_add on the generated TPU backend."""
    src = (BENCHMARK_DIR / "vector_add.ptx").read_text(encoding="utf-8")
    module = PTXParser(PTXLexer(src).tokenize()).parse_module()

    backend = TPUBackend(block_size_x=1, grid_size_x=1)
    code = backend.generate(module)

    env = {}
    exec(code, env)
    fn = env["vector_add_kernel"]

    # Inputs
    a = np.array([10.5], dtype=np.float32)
    b = np.array([20.25], dtype=np.float32)
    c = np.array([0.0], dtype=np.float32)
    n = 1

    fn(a, b, c, n)

    assert math.isclose(c[0], 30.75, rel_tol=1e-5)


def test_tpu_lop3_lut_execution_parity():
    """Verify that LOP3 Boolean lookup tables produce bit-exact results on TPU."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry lop3_tpu_kernel(
        .param .u64 in_a,
        .param .u64 in_b,
        .param .u64 in_c,
        .param .u64 out_d
    )
    {
        .reg .b64 %rd0, %rd1, %rd2, %rd3;
        .reg .b32 %r0, %r1, %r2, %r3;

        ld.param.u64 %rd0, [in_a];
        ld.param.u64 %rd1, [in_b];
        ld.param.u64 %rd2, [in_c];
        ld.param.u64 %rd3, [out_d];

        ld.global.u32 %r0, [%rd0];
        ld.global.u32 %r1, [%rd1];
        ld.global.u32 %r2, [%rd2];

        // XOR operation (LUT 0x3C)
        lop3.b32 %r3, %r0, %r1, %r2, 0x3c;

        st.global.u32 [%rd3], %r3;
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    code = TPUBackend().generate(module)

    env = {}
    exec(code, env)
    fn = env["lop3_tpu_kernel"]

    a = np.array([0xAAAAAAAA], dtype=np.uint32)
    b = np.array([0x55555555], dtype=np.uint32)
    c = np.array([0x00000000], dtype=np.uint32)
    d = np.array([0], dtype=np.uint32)

    fn(a, b, c, d)
    # 0xAAAAAAAA ^ 0x55555555 = 0xFFFFFFFF
    assert d[0] == 0xFFFFFFFF


def test_tpu_hex_float_and_vector_loads():
    """Verify hex floats and vector loads in TPU backend."""
    ptx = """
    .version 7.0
    .target sm_80
    .visible .entry tpu_special_kernel(
        .param .u64 in_ptr,
        .param .u64 out_ptr
    )
    {
        .reg .b64 %rd0, %rd1;
        .reg .f32 %f0, %f1, %f2, %f3;
        ld.param.u64 %rd0, [in_ptr];
        ld.param.u64 %rd1, [out_ptr];

        ld.global.v2.f32 { %f0, %f1 }, [%rd0];
        add.f32 %f2, %f0, 0f3f800000; // +1.0
        add.f32 %f3, %f1, 0f40000000; // +2.0
        st.global.v2.f32 [%rd1], { %f2, %f3 };
        ret;
    }
    """
    module = PTXParser(PTXLexer(ptx).tokenize()).parse_module()
    code = TPUBackend().generate(module)

    env = {}
    exec(code, env)
    fn = env["tpu_special_kernel"]

    in_arr = np.array([10.0, 20.0], dtype=np.float32)
    out_arr = np.array([0.0, 0.0], dtype=np.float32)

    fn(in_arr, out_arr)
    assert math.isclose(out_arr[0], 11.0, rel_tol=1e-5)
    assert math.isclose(out_arr[1], 22.0, rel_tol=1e-5)


def test_tpu_driver_api_dispatch():
    """Verify Driver API correctly routes to TPU backend and stores generated code."""
    runtime = CUDADriverRuntime(target_backend="tpu")
    assert runtime.cuInit(0) == CUResult.CUDA_SUCCESS

    src = (BENCHMARK_DIR / "vector_add.ptx").read_text(encoding="utf-8")
    res, mod_id = runtime.cuModuleLoadData(src)
    assert res == CUResult.CUDA_SUCCESS
    assert mod_id is not None

    res, k = runtime.cuModuleGetFunction(mod_id, "vector_add")
    assert res == CUResult.CUDA_SUCCESS
    assert k is not None

    launch_res = runtime.cuLaunchKernel(k, grid_dim=(1, 1, 1), block_dim=(32, 1, 1), args=[0, 0, 0, 10])
    assert launch_res == CUResult.CUDA_SUCCESS
    assert runtime.last_target_code is not None
    assert "Auto-generated by CUDA_Translator - Google Cloud TPU Backend" in runtime.last_target_code
