# GPU Driver Architecture, Kernel Space vs. User Space, and CUDA Runtime Interception

This document provides a comprehensive systems-level specification of the modern GPU computing stack, detailing physical hardware initialization, OS Kernel Drivers (Ring 0), User-Space Driver Runtimes (Ring 3), and practical translation layer interception strategies for **CUDA_Translator**.

---

## 1. The Full-Stack GPU Hierarchy

When an application executes a GPU compute kernel (e.g. `matrix_multiply<<<grid, block>>>(A, B, C)`), the request traverses six distinct layers of hardware and software abstraction:

```
+-----------------------------------------------------------------------------------------------+
| LAYER 6: USER APPLICATION      | PyTorch, JAX, llama.cpp, Kinesis, Custom Neural Models        |
+-----------------------------------------------------------------------------------------------+
| LAYER 5: HIGH-LEVEL FRAMEWORKS | CUDA Runtime API (libcudart.so / cudart64.dll)                |
|                                | Memory wrappers, stream management, event tracking           |
+-----------------------------------------------------------------------------------------------+
| LAYER 4: CUDA DRIVER API       | User-Space Driver API (libcuda.so / nvcuda.dll)               |
|                                | cuLaunchKernel, cuMemAlloc, cuCtxCreate, PTX JIT compilation  |
+-----------------------------------------------------------------------------------------------+
| LAYER 3: TRANSLATION / COMPUTE | >>> CUDA_TRANSLATOR / ZLUDA / ChipStar / Vulkan / HIP <<<    |
|                                | Dynamic API interception, PTX-to-SPIR-V/ROCm JIT translation  |
+-----------------------------------------------------------------------------------------------+
| LAYER 2: OS KERNEL DRIVER      | Ring 0 Kernel Modules:                                       |
|                                | - Windows: WDDM Driver (nvlddmkm.sys / amdkmdag.sys)         |
|                                | - Linux: Direct Rendering Manager (nvidia.ko / amdgpu.ko)    |
|                                | Page table manipulation, interrupt handling, PCIe DMA rings   |
+-----------------------------------------------------------------------------------------------+
| LAYER 1: GPU FIRMWARE & ASIC   | Microcontroller System Processor (GSP / PM4 / PSP),          |
|                                | Command Processors, SMs/Compute Units, HBM/GDDR6X VRAM       |
+-----------------------------------------------------------------------------------------------+
```

---

## 2. Kernel Space (Ring 0) vs. User Space (Ring 3): Why Translation Lives in Ring 3

A fundamental architectural question in GPU systems engineering is whether a hardware compatibility or translation layer should be implemented as an **OS Device Driver (Ring 0)** or a **User-Space Runtime (Ring 3)**.

### The Anatomy of an OS Device Driver (Ring 0)
The kernel driver (`nvlddmkm.sys` on Windows, `nvidia.ko` on Linux) possesses raw supervisor privileges and is responsible for:
1. **PCIe Base Address Register (BAR) Mapping**: Mapping the physical electrical registers of the GPU into the CPU's physical address space.
2. **Interrupt Service Routines (ISRs)**: Handling hardware interrupts triggered when a compute command completes, a page fault occurs, or thermal thresholds are tripped.
3. **Firmware Loading**: Bootstrapping the on-chip GPU System Processor (GSP) microcode.
4. **Physical Memory Management**: Managing hardware IOMMU page tables, allocating contiguous physical video memory (VRAM), and establishing DMA rings.
5. **Hardware Submission Queues**: Writing command buffer pointers directly into physical GPU doorbell registers over the PCIe bus.

### Why Writing a Kernel Driver for CUDA Translation is Fatal
* **Kernel Panics & BSODs**: Any minor bug, memory boundary overflow, or unhandled pointer in Ring 0 crashes the entire operating system immediately (Blue Screen of Death on Windows, Kernel Panic on Linux).
* **Cryptographic Code Signing**: Modern operating systems strictly reject unsigned kernel drivers. Windows requires Microsoft WHQL (Windows Hardware Quality Labs) EV Code Signing certification, while Linux distributions with Secure Boot reject unsigned `.ko` modules.
* **Privilege Requirements**: A kernel driver requires administrative/root privileges to install and update, making distribution impossible in sandboxed environments, cloud clusters, or standard user installations.
* **Architectural Inefficiency**: Translating compute kernels does not require manipulating PCIe registers. CUDA, Vulkan, Metal, and ROCm all expose complete, high-performance **User-Space APIs (Ring 3)** that provide direct command stream recording with zero kernel context switches.

> [!IMPORTANT]
> **Architectural Rule**: CUDA translation layers (including `CUDA_Translator`, ZLUDA, and chipStar) operate strictly in **User Space (Ring 3)**. They achieve bare-metal GPU performance by intercepting User-Space Driver APIs and routing translated command streams to standard vendor runtimes (Vulkan, ROCm/HIP, or Metal).

---

## 3. The Two CUDA APIs: Driver API vs. Runtime API

Understanding the division between NVIDIA's user-space libraries is essential for clean translation interception:

```
                  +-----------------------------------+
                  |      Application / PyTorch        |
                  +-----------------------------------+
                       │                         │
      (High-Level C++ Syntax)       (Explicit Low-Level Handle)
                       │                         │
                       ▼                         │
          +-------------------------+            │
          |     CUDA Runtime API    |            │
          |      (libcudart.so)     |            │
          |  - cudaMalloc           |            │
          |  - cudaMemcpy           |            │
          |  - cudaLaunchKernel     |            │
          +-------------------------+            │
                       │                         │
                       └────────────┬────────────┘
                                    │
                                    ▼
                      +---------------------------+
                      |      CUDA Driver API      |
                      |       (libcuda.so)        |
                      |  - cuMemAlloc             |
                      |  - cuLaunchKernel         |
                      |  - cuModuleLoadData (PTX) |
                      +---------------------------+
                                    │
                                    ▼
                      +---------------------------+
                      |     OS Kernel Driver      |
                      |   (nvidia.ko / ioctl)     |
                      +---------------------------+
```

### 1. CUDA Runtime API (`libcudart.so` / `cudart64.dll`)
* Designed for ergonomics and compiler integration.
* Automatically initializes the GPU context, manages primary context lifecycles, and translates high-level kernel launch syntax (`kernel<<<grid, block>>>()`) into internal driver calls.
* Applications can statically link `libcudart.a` or dynamically load it.

### 2. CUDA Driver API (`libcuda.so` / `nvcuda.dll`)
* The fundamental low-level user-space driver interface installed with the NVIDIA display driver.
* Deals with explicit handles: `CUdevice`, `CUcontext`, `CUmodule`, `CUfunction`, `CUstream`.
* Accepts raw PTX text or cubin binaries at runtime (`cuModuleLoadData`), invokes the internal JIT compiler, and dispatches parameter structures directly into hardware streams via `cuLaunchKernel`.

---

## 4. CUDA_Translator Interception Architecture

`CUDA_Translator` enables non-NVIDIA GPUs (AMD, Intel, Apple Silicon, and ARM Mali) to execute CUDA applications through user-space API interception and just-in-time shader translation.

### Interception Methods

```
+-----------------------------------------------------------------------------------------------+
|                                INTERCEPTION METHODOLOGIES                                     |
|                                                                                               |
|  1. SHARED LIBRARY REPLACEMENT (LD_PRELOAD / DLL Forwarding):                                 |
|     - Provide drop-in replacements for libcuda.so.1 / nvcuda.dll and libcudart.so.           |
|     - Intercept symbol lookups (dlsym / GetProcAddress) for cuLaunchKernel, cuMemAlloc.       |
|                                                                                               |
|  2. PTX, SASS CUBIN, & CONTAINER TO TARGET-NEUTRAL IR TRANSLATION:                               |
|     - When cuModuleLoadData(image) is called with PTX, .nv_fatbin (0xBA55ED50), or ELF64:     |
|       1. Unpack PTX (or lift SM 80/89 SASS .cubin sections via sass_lifter.py) while          |
|          enforcing 16 MiB container & 32x zlib decompression bomb limits.                     |
|       2. Inline .func calls (FunctionInlinerPass) & execute normalization/optimizer passes.   |
|       3. Seed .const global allocations for cuModuleGetGlobal lookup & host updates.          |
|       4. Lower IR to SPIR-V/GLSL (Vulkan), HIP C++ (AMD ROCm), or Pallas/JAX (Cloud TPU).     |
|     - Returns CUDA_ERROR_INVALID_IMAGE on corrupt headers, opaque CUBIN blobs, or bombs.      |
|                                                                                               |
|  3. TRACKED ALLOCATION, CONTEXT, VMM, & GRAPH VIRTUALIZATION:                                  |
|     - C interposer tracks allocations (MAX_TRACKED_ALLOCS = 1024), streams                    |
|       (MAX_TRACKED_STREAMS = 256, STREAM_MAGIC), events (MAX_TRACKED_EVENTS = 256,          |
|       EVENT_MAGIC), contexts/primary-ctx stack (MAX_TRACKED_CTXS = 64), refcounted VMM      |
|       physical handles (MAX_VMM_PHYS = 128) & reservations (MAX_VMM_RES = 64), and          |
|       graphs/execs (MAX_GRAPHS = 64), exported via cuGetProcAddress_v2.                     |
|     - cuMemAlloc checks SIZE_MAX - 255 alignment wrap; cuMemFree rejects invalid/double frees;|
|       cuMemcpy* / cuMemsetD32/D16/D8 enforce allocation bounds and VMM PROT_READ/READWRITE  |
|       permissions across stitched chunks; cuStreamDestroy / cuEventDestroy reject duplicates. |
|                                                                                               |
|  4. QMD CACHING, ASYNC STREAMS, GRAPHS, & CUBLAS SHIM:                                        |
|     - Python CUDADriverRuntime maintains primary context state, context stack, ordered      |
|       CUstream op queues, cuEventQuery readiness, cuLaunchHostFunc callbacks, stream memops |
|       (cuStreamWriteValue32 / cuStreamWaitValue32), cuMemAllocAsync/FreeAsync, VMM staging, |
|       and topological CUDA Graphs / stream capture (cuStreamBeginCapture..cuGraphLaunch).     |
|     - cuLaunchKernel caches compiled shaders in QMDDescriptor keyed by kernel, backend,       |
|       block_dim, and TPU grid_dim (recording hits in qmd_cache_hits).                         |
|     - CuBLASRuntime (cublas_shim.py) forwards cublasSgemm_v2 and mixed-precision/FP8          |
|       cublasGemmEx dispatches onto CUDADriverRuntime streams and device allocations.          |
+-----------------------------------------------------------------------------------------------+
```

### Execution Flow: From `cuLaunchKernel` to Target Execution

```
Application calls:
cuLaunchKernel(func, gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMem, stream, args, NULL)
  │
  ▼
[CUDA_Translator Interceptor / Driver Runtime]
  │
  ├── 1. Lookup cached QMDDescriptor for `(func, target_backend, block_dim, grid_key)`
  │      ├── Hit:  Increment `qmd_cache_hits` and reuse compiled target shader
  │      └── Miss: Generate Vulkan GLSL / HIP C++ / TPU Pallas code & cache QMDDescriptor
  │
  ├── 2. Validate launch geometry (grid_dim > 0, 0 < threads_per_block <= 1024)
  │
  ├── 3. Bind tracked device buffers / scalar arguments (verified against allocation bounds)
  │
  └── 4. Dispatch to target command queue or invoke cooperative HostKernelRunner parity check
```

---

## 5. Summary of Engineering Principles

1. **Keep the OS Kernel Pristine**: Never attempt to write a kernel driver for compute translation. Target user-space driver interfaces (`libcuda.so`/`nvcuda.dll`) to ensure safety, portability, and zero-privilege operation.
2. **Dynamic JIT Translation**: Treat PTX source as an input byte stream. Parse, optimize, and translate it to target-native SPIR-V or ROCm bytecodes at runtime.
3. **Preserve Memory Space Semantics**: Accurately map CUDA Global, Shared (LDS), Local (register spill), and Constant memory to target Vulkan or HIP storage classes to maintain memory coherence.
4. **Hardware Warp Coalescing**: Automatically handle the 32-lane warp vs. 64-lane wavefront divergence across AMD CDNA and Intel Xe architectures through the `WarpToWavefrontPass`.
5. **Library & Async Stream Parity**: Support deferred `CUstream` / `CUevent` dependency chains alongside ABI-compatible `cuBLAS` GEMM forwarding (`cublas_shim.py`, including FP8 `CUDA_R_8F_E4M3` / `CUDA_R_8F_E5M2` `cublasGemmEx`).
