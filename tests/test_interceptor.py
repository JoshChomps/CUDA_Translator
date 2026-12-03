"""Unit tests for CUDA Driver API C Interceptor declarations."""

from pathlib import Path
import pytest

INTERCEPTOR_C = Path(__file__).parent.parent / "cuda_translator" / "runtime" / "interceptor.c"
CUDA_H = Path(__file__).parent.parent / "cuda_translator" / "runtime" / "include" / "cuda.h"


def test_interceptor_source_integrity():
    assert INTERCEPTOR_C.exists()
    with open(INTERCEPTOR_C, "r", encoding="utf-8") as f:
        src = f.read()

    # Core driver entrypoints
    assert "cuInit" in src
    assert "cuDeviceGetCount" in src
    assert "cuDeviceGetAttribute" in src
    assert "cuCtxCreate" in src
    assert "cuMemAlloc" in src
    assert "cuMemFree" in src
    assert "cuMemcpyHtoD" in src
    assert "cuMemcpyDtoH" in src
    assert "cuModuleLoadData" in src
    assert "cuModuleLoadDataEx" in src
    assert "cuLaunchKernel" in src

    # Interposition hooks from Kinesis
    assert "cuGetProcAddress" in src
    assert "cuGetProcAddress_v2" in src
    assert "g_reentrancy_depth" in src


def test_cuda_header_declarations():
    assert CUDA_H.exists()
    with open(CUDA_H, "r", encoding="utf-8") as f:
        hdr = f.read()

    assert "CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT" in hdr
    assert "CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID" in hdr
    assert "cuGetProcAddress" in hdr
    assert "cuGetProcAddress_v2" in hdr
