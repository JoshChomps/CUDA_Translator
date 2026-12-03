# CUDA_Translator Documentation

This `docs/` directory contains the architectural specifications, hardware-mapping guides, runtime design notes, and industry trade-off analyses for **CUDA_Translator**.

---

## Document Index

| Document | Scope & Topics Covered |
| :--- | :--- |
| [**Project Specification (`../SPECIFICATION.md`)**](../SPECIFICATION.md) | Core project objectives, microarchitectural dimension matrix (NVIDIA SM vs. AMD RDNA/CDNA vs. Vulkan SPIR-V vs. Google TPU), mathematical formulations for warp masking/LDS padding, and milestone roadmap. |
| [**Internal Compiler & Simulator Architecture (`ARCHITECTURE.md`)**](ARCHITECTURE.md) | Neutral GPU IR memory spaces & type system (`.const`, `.local`, FP8, quantized/bit/async ISA), bounded `.nv_fatbin` / ELF unpacking, SM 80/89 SASS `.cubin` lifting (`sass_lifter.py`), inline PTX extraction, `FunctionInlinerPass`, normalization & `ExecutionOptimizerPass` pipelines, bounded CFG state-machine lowering, and `HostKernelRunner` execution internals. |
| [**GPU Driver & Runtime Interception Architecture (`GPU_DRIVER_AND_RUNTIME_ARCHITECTURE.md`)**](GPU_DRIVER_AND_RUNTIME_ARCHITECTURE.md) | Ring 0 kernel drivers vs. Ring 3 user-space interception (`nvcuda.dll` / `libcuda.so`), `cuGetProcAddress_v2` dynamic dispatch, primary contexts & context stack, `CUstream`/`CUevent` queues & `cuEventQuery`, stream memory semaphores (`cuStreamWriteValue32`/`WaitValue32`), Virtual Memory Management (`cuMemAddressReserve`/`Create`/`Map`/`SetAccess`), CUDA Graphs & stream capture, `cuMemset*`, `cuModuleGetGlobal`, `QMDDescriptor` caching, and `cuBLAS` forwarding (`cublas_shim.py`). |
| [**Google Compute Ecosystem & TPU Backend (`GOOGLE_ECOSYSTEM_AND_TPU_BACKEND.md`)**](GOOGLE_ECOSYSTEM_AND_TPU_BACKEND.md) | GPU SIMT vs. Google TPU systolic/VLIW architecture (v4, v5e, v5p, v6e Trillium), SMEM/VMEM/HBM hierarchy, and Pallas/Mosaic lowering strategy (`TPUBackend`). |
| [**Industry Landscape & Technical Challenges (`INDUSTRY_LANDSCAPE_AND_CHALLENGES.md`)**](INDUSTRY_LANDSCAPE_AND_CHALLENGES.md) | Architectural comparison across ZLUDA, SCALE, CuPBoP, HIPIFY, SYCL/DPCT, Coriander, and Ring 0 open kernel drivers (`nouveau`/`nova`/`nvdriver`), along with open challenges (SASS vs. PTX, 32- vs. 64-lane SIMT divergence, Independent Thread Scheduling, and `cu*` library shimming). |

---

## Quick Reading Guide

* **For Frontend & IR Contributors**: Start with [`ARCHITECTURE.md`](ARCHITECTURE.md) sections 1–2 (`ptx_lexer.py`, `ptx_parser.py`, `fatbin_unpacker.py`, `sass_lifter.py`, and `cuda_translator/ir/`).
* **For Optimization Pass Developers**: Read [`ARCHITECTURE.md`](ARCHITECTURE.md) section 2 (`FunctionInlinerPass`, `ExecutionOptimizerPass`, and `schedule_metadata`) alongside [`SPECIFICATION.md`](../SPECIFICATION.md) section 3.B.
* **For Backend & CFG Codegen Work**: Review [`ARCHITECTURE.md`](ARCHITECTURE.md) section 3 and [`GOOGLE_ECOSYSTEM_AND_TPU_BACKEND.md`](GOOGLE_ECOSYSTEM_AND_TPU_BACKEND.md).
* **For Driver ABI, VMM, Graphs, & cuBLAS Shimming**: Read [`GPU_DRIVER_AND_RUNTIME_ARCHITECTURE.md`](GPU_DRIVER_AND_RUNTIME_ARCHITECTURE.md) and inspect `cuda_translator/runtime/interceptor.c`, `cuda_translator/runtime/driver_api.py`, and `cuda_translator/runtime/cublas_shim.py`.

---

## Verification & Testing

The automated test suite under `tests/` (`151` tests across unit, adversarial, parity, VMM/Graph, multi-threaded C interposer, and hygiene gates) covers parser edge cases, `.func` inlining, SM 80/89 `.cubin` lifting, transform passes, multi-backend parity, security hardening (fatbin decompression bombs, C allocation/stream/event/VMM bounds, double-free/destroy, and overflow checks via `clang`), `cuBLAS` shimming, and host simulation:

```powershell
pytest -v
clang -fsyntax-only -Wall -Wextra cuda_translator/runtime/interceptor.c
```
