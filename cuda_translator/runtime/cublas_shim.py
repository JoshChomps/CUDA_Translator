"""cuBLAS Runtime Forwarding Shim for CUDA_Translator.

Intercepts cuBLAS handle creation, stream binding, `cublasSgemm_v2`, and mixed-precision
`cublasGemmEx` matrix-multiply dispatches, lowers them through `CUDADriverRuntime`
validation, QMD shader caching, and asynchronous stream queues.
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum
import struct
from typing import Any, Dict, Optional, Tuple
from cuda_translator.runtime.driver_api import CUDADriverRuntime, CUResult
from cuda_translator.runtime.host_runner import (
    _bf16_to_f32,
    _e4m3_to_f32,
    _e5m2_to_f32,
    _f32_to_bf16_rne,
    _f32_to_e4m3_rne,
    _f32_to_e5m2_rne,
)


class CuBLASStatus(IntEnum):
    CUBLAS_STATUS_SUCCESS = 0
    CUBLAS_STATUS_NOT_INITIALIZED = 1
    CUBLAS_STATUS_ALLOC_FAILED = 3
    CUBLAS_STATUS_INVALID_VALUE = 7
    CUBLAS_STATUS_ARCH_MISMATCH = 8
    CUBLAS_STATUS_MAPPING_ERROR = 11
    CUBLAS_STATUS_EXECUTION_FAILED = 13
    CUBLAS_STATUS_INTERNAL_ERROR = 14


class CuBLASOperation(IntEnum):
    CUBLAS_OP_N = 0
    CUBLAS_OP_T = 1
    CUBLAS_OP_C = 2


class CuBLASDataType(IntEnum):
    CUDA_R_16F = 2
    CUDA_R_32F = 0
    CUDA_R_64F = 1
    CUDA_R_8I = 3
    CUDA_R_32I = 10
    CUDA_R_16BF = 14
    CUDA_R_8F_E4M3 = 28
    CUDA_R_8F_E5M2 = 29


_TYPE_SIZES: Dict[int, int] = {
    CuBLASDataType.CUDA_R_32F: 4,
    CuBLASDataType.CUDA_R_64F: 8,
    CuBLASDataType.CUDA_R_16F: 2,
    CuBLASDataType.CUDA_R_16BF: 2,
    CuBLASDataType.CUDA_R_8I: 1,
    CuBLASDataType.CUDA_R_32I: 4,
    CuBLASDataType.CUDA_R_8F_E4M3: 1,
    CuBLASDataType.CUDA_R_8F_E5M2: 1,
}


@dataclass
class _CuBLASHandleState:
    handle_id: int
    stream: int = 0
    gemm_dispatches: int = 0


def _read_elem(buf: bytearray, byte_off: int, dtype: int) -> Any:
    if dtype == CuBLASDataType.CUDA_R_32F:
        return struct.unpack_from("<f", buf, byte_off)[0]
    if dtype == CuBLASDataType.CUDA_R_64F:
        return struct.unpack_from("<d", buf, byte_off)[0]
    if dtype == CuBLASDataType.CUDA_R_16F:
        return float(struct.unpack_from("<e", buf, byte_off)[0])
    if dtype == CuBLASDataType.CUDA_R_16BF:
        return _bf16_to_f32(struct.unpack_from("<H", buf, byte_off)[0])
    if dtype == CuBLASDataType.CUDA_R_8F_E4M3:
        return _e4m3_to_f32(buf[byte_off])
    if dtype == CuBLASDataType.CUDA_R_8F_E5M2:
        return _e5m2_to_f32(buf[byte_off])
    if dtype == CuBLASDataType.CUDA_R_8I:
        return float(struct.unpack_from("<b", buf, byte_off)[0])
    if dtype == CuBLASDataType.CUDA_R_32I:
        return float(struct.unpack_from("<i", buf, byte_off)[0])
    raise ValueError(f"Unsupported cuBLAS dtype code: {dtype}")


def _write_elem(buf: bytearray, byte_off: int, val: Any, dtype: int) -> None:
    if dtype == CuBLASDataType.CUDA_R_32F:
        struct.pack_into("<f", buf, byte_off, float(val))
    elif dtype == CuBLASDataType.CUDA_R_64F:
        struct.pack_into("<d", buf, byte_off, float(val))
    elif dtype == CuBLASDataType.CUDA_R_16F:
        struct.pack_into("<e", buf, byte_off, float(val))
    elif dtype == CuBLASDataType.CUDA_R_16BF:
        struct.pack_into("<H", buf, byte_off, _f32_to_bf16_rne(float(val)))
    elif dtype == CuBLASDataType.CUDA_R_8F_E4M3:
        buf[byte_off] = _f32_to_e4m3_rne(float(val)) & 0xFF
    elif dtype == CuBLASDataType.CUDA_R_8F_E5M2:
        buf[byte_off] = _f32_to_e5m2_rne(float(val)) & 0xFF
    elif dtype == CuBLASDataType.CUDA_R_8I:
        clamped = max(-128, min(127, int(round(float(val)))))
        struct.pack_into("<b", buf, byte_off, clamped)
    elif dtype == CuBLASDataType.CUDA_R_32I:
        struct.pack_into("<i", buf, byte_off, int(round(float(val))))
    else:
        raise ValueError(f"Unsupported cuBLAS dtype code: {dtype}")


class CuBLASRuntime:
    """cuBLAS shim dispatching GEMMs through CUDADriverRuntime streams."""

    def __init__(self, driver_runtime: Optional[CUDADriverRuntime] = None) -> None:
        if driver_runtime is None:
            driver_runtime = CUDADriverRuntime()
            driver_runtime.cuInit()
        self.driver = driver_runtime
        self.handles: Dict[int, _CuBLASHandleState] = {}
        self._next_handle_id = 0x60001
        self._gemm_module_id: Optional[int] = None
        self._gemm_kernel = None

    def cublasCreate_v2(self) -> Tuple[int, int]:
        if not self.driver.initialized:
            return int(CuBLASStatus.CUBLAS_STATUS_NOT_INITIALIZED), 0
        hid = self._next_handle_id
        self._next_handle_id += 1
        self.handles[hid] = _CuBLASHandleState(handle_id=hid, stream=0)
        return int(CuBLASStatus.CUBLAS_STATUS_SUCCESS), hid

    def cublasDestroy_v2(self, handle: int) -> int:
        if handle not in self.handles:
            return int(CuBLASStatus.CUBLAS_STATUS_INVALID_VALUE)
        del self.handles[handle]
        return int(CuBLASStatus.CUBLAS_STATUS_SUCCESS)

    def cublasSetStream_v2(self, handle: int, stream_id: int) -> int:
        st = self.handles.get(handle)
        if st is None:
            return int(CuBLASStatus.CUBLAS_STATUS_NOT_INITIALIZED)
        if stream_id not in (0, None) and stream_id not in self.driver.streams:
            return int(CuBLASStatus.CUBLAS_STATUS_INVALID_VALUE)
        st.stream = stream_id or 0
        return int(CuBLASStatus.CUBLAS_STATUS_SUCCESS)

    def cublasGetStream_v2(self, handle: int) -> Tuple[int, int]:
        st = self.handles.get(handle)
        if st is None:
            return int(CuBLASStatus.CUBLAS_STATUS_NOT_INITIALIZED), 0
        return int(CuBLASStatus.CUBLAS_STATUS_SUCCESS), st.stream

    def _ensure_backend_gemm_kernel(self) -> None:
        if self._gemm_kernel is not None:
            return
        ptx = """
.version 7.8
.target sm_80
.address_size 64
.visible .entry cublas_gemm_tile(
    .param .u64 A,
    .param .u64 B,
    .param .u64 C
)
{
    .reg .u64 %rd<4>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd0, [A];
    ld.param.u64 %rd1, [B];
    ld.param.u64 %rd2, [C];
    ld.global.f32 %f0, [%rd0];
    ld.global.f32 %f1, [%rd1];
    mul.f32 %f2, %f0, %f1;
    st.global.f32 [%rd2], %f2;
    ret;
}
"""
        err, mod_id = self.driver.cuModuleLoadData(ptx)
        if err == CUResult.CUDA_SUCCESS and mod_id is not None:
            self._gemm_module_id = mod_id
            _, fn = self.driver.cuModuleGetFunction(mod_id, "cublas_gemm_tile")
            self._gemm_kernel = fn

    def cublasSgemm_v2(
        self,
        handle: int,
        transa: int,
        transb: int,
        m: int,
        n: int,
        k: int,
        alpha: float,
        A_dptr: int,
        lda: int,
        B_dptr: int,
        ldb: int,
        beta: float,
        C_dptr: int,
        ldc: int,
    ) -> int:
        return self.cublasGemmEx(
            handle=handle,
            transa=transa,
            transb=transb,
            m=m,
            n=n,
            k=k,
            alpha=alpha,
            A_dptr=A_dptr,
            Atype=CuBLASDataType.CUDA_R_32F,
            lda=lda,
            B_dptr=B_dptr,
            Btype=CuBLASDataType.CUDA_R_32F,
            ldb=ldb,
            beta=beta,
            C_dptr=C_dptr,
            Ctype=CuBLASDataType.CUDA_R_32F,
            ldc=ldc,
            computeType=CuBLASDataType.CUDA_R_32F,
        )

    def cublasGemmEx(
        self,
        handle: int,
        transa: int,
        transb: int,
        m: int,
        n: int,
        k: int,
        alpha: float,
        A_dptr: int,
        Atype: int,
        lda: int,
        B_dptr: int,
        Btype: int,
        ldb: int,
        beta: float,
        C_dptr: int,
        Ctype: int,
        ldc: int,
        computeType: int = CuBLASDataType.CUDA_R_32F,
    ) -> int:
        st = self.handles.get(handle)
        if st is None:
            return int(CuBLASStatus.CUBLAS_STATUS_NOT_INITIALIZED)
        if m < 0 or n < 0 or k < 0:
            return int(CuBLASStatus.CUBLAS_STATUS_INVALID_VALUE)
        if Atype not in _TYPE_SIZES or Btype not in _TYPE_SIZES or Ctype not in _TYPE_SIZES or computeType not in _TYPE_SIZES:
            return int(CuBLASStatus.CUBLAS_STATUS_INVALID_VALUE)

        ta = int(transa)
        tb = int(transb)
        min_lda = m if ta == int(CuBLASOperation.CUBLAS_OP_N) else k
        min_ldb = k if tb == int(CuBLASOperation.CUBLAS_OP_N) else n
        if (m > 0 and k > 0 and lda < max(1, min_lda)) or (k > 0 and n > 0 and ldb < max(1, min_ldb)) or (m > 0 and ldc < max(1, m)):
            return int(CuBLASStatus.CUBLAS_STATUS_INVALID_VALUE)

        res_a = self.driver._resolve_allocation(A_dptr)
        res_b = self.driver._resolve_allocation(B_dptr)
        res_c = self.driver._resolve_allocation(C_dptr)
        if res_a is None or res_b is None or res_c is None:
            return int(CuBLASStatus.CUBLAS_STATUS_INVALID_VALUE)

        buf_a, off_a = res_a
        buf_b, off_b = res_b
        buf_c, off_c = res_c
        sz_a, sz_b, sz_c = _TYPE_SIZES[Atype], _TYPE_SIZES[Btype], _TYPE_SIZES[Ctype]

        cols_a = k if ta == int(CuBLASOperation.CUBLAS_OP_N) else m
        rows_a = m if ta == int(CuBLASOperation.CUBLAS_OP_N) else k
        cols_b = n if tb == int(CuBLASOperation.CUBLAS_OP_N) else k
        rows_b = k if tb == int(CuBLASOperation.CUBLAS_OP_N) else n

        req_a = (((cols_a - 1) * lda + rows_a) * sz_a) if (m > 0 and k > 0) else 0
        req_b = (((cols_b - 1) * ldb + rows_b) * sz_b) if (k > 0 and n > 0) else 0
        req_c = (((n - 1) * ldc + m) * sz_c) if (m > 0 and n > 0) else 0
        if off_a + req_a > buf_a.size_bytes or off_b + req_b > buf_b.size_bytes or off_c + req_c > buf_c.size_bytes:
            return int(CuBLASStatus.CUBLAS_STATUS_INVALID_VALUE)

        # Compile / cache backend tile metadata via CUDADriverRuntime
        self._ensure_backend_gemm_kernel()
        if self._gemm_kernel is not None:
            self.driver.cuLaunchKernel(
                self._gemm_kernel,
                (max(1, (n + 15) // 16), max(1, (m + 15) // 16), 1),
                (16, 16, 1),
                [A_dptr, B_dptr, C_dptr],
                execute_host_sim=False,
                stream=st.stream,
            )

        alpha_f = float(alpha)
        beta_f = float(beta)
        is_int_acc = (computeType == CuBLASDataType.CUDA_R_32I)

        def _exec_gemm() -> None:
            for j in range(n):
                for i in range(m):
                    acc = 0 if is_int_acc else 0.0
                    for p in range(k):
                        idx_a = (p * lda + i) if ta == int(CuBLASOperation.CUBLAS_OP_N) else (i * lda + p)
                        idx_b = (j * ldb + p) if tb == int(CuBLASOperation.CUBLAS_OP_N) else (p * ldb + j)
                        va = _read_elem(buf_a.buffer, off_a + idx_a * sz_a, Atype)
                        vb = _read_elem(buf_b.buffer, off_b + idx_b * sz_b, Btype)
                        if is_int_acc:
                            acc += int(va) * int(vb)
                        else:
                            acc += float(va) * float(vb)
                    c_off = off_c + (j * ldc + i) * sz_c
                    c_prev = _read_elem(buf_c.buffer, c_off, Ctype) if beta_f != 0.0 else 0.0
                    out_val = alpha_f * float(acc) + beta_f * float(c_prev)
                    _write_elem(buf_c.buffer, c_off, out_val, Ctype)

        err = self.driver._enqueue_on_stream(st.stream, _exec_gemm)
        if err != CUResult.CUDA_SUCCESS:
            return int(CuBLASStatus.CUBLAS_STATUS_EXECUTION_FAILED)
        st.gemm_dispatches += 1
        return int(CuBLASStatus.CUBLAS_STATUS_SUCCESS)
