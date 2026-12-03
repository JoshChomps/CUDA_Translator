# CUDA_Translator: Cross-Architecture GPU Translation Layer

[![Status: Alpha Prototype](https://img.shields.io/badge/status-alpha--prototype-blue.svg)](SPECIFICATION.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Target: AMD ROCm / Vulkan / TPU](https://img.shields.io/badge/targets-AMD%20ROCm%20%7C%20Vulkan%20SPIR--V%20%7C%20Google%20TPU-orange.svg)](SPECIFICATION.md)

A hardware-agnostic compiler, optimizer, and runtime translation framework designed to ingest NVIDIA CUDA workloads (PTX assembly, `.nv_fatbin` / ELF containers, inline PTX `asm(...)`, and Driver API calls), translate them into a neutral Intermediate Representation (IR), apply microarchitectural hardware normalization and throughput passes, and lower them cleanly to **AMD ROCm/HIP**, **Universal Vulkan Compute (SPIR-V)**, and **Google Cloud TPU (Pallas / JAX)**.

---

## Key Features

* **Compiler-Level Translation & Binary Unpacking**: Operates directly on PTX virtual ISA and Neutral GPU IR rather than fragile regex replacement, with bounded `.nv_fatbin` (`0xBA55ED50`) / ELF64 container extraction (`fatbin_unpacker.py`, guarding against decompression bombs and corrupt headers), an SM 80 / SM 89 `.cubin` (`kind=2`) SASS binary lifter fallback (`sass_lifter.py`) with `FatbinSecurityError` rejection for opaque payloads, and CUDA C++ inline `asm(...)` extraction.
* **Modern PTX Math, Quantized ISA, FP8 & Memory Spaces**: Supports 3-input Boolean lookup tables (`lop3.b32`), packed `bf16x2` (`fma.rn.bf16x2`), OCP/NVIDIA FP8 types and conversions (`e4m3`, `e5m2`, `e4m3x2`, `e5m2x2`), quantized 8-bit dot products (`dp4a`), 64-bit `mul.wide`, byte/bit manipulation (`prmt`, `bfe`, `bfi`, `popc`, `clz`, `brev`), Tensor Core `wmma` / `mma.sync.aligned`, Ampere async DMA (`cp.async`, `mbarrier`), dynamic `.extern .shared` allocations, module `.global` device symbols, `.const` uniform tables, and isolated thread-private `.local` stacks.
* **Subroutine Inlining & Execution Optimizer (`FunctionInlinerPass` + `ExecutionOptimizerPass`)**:
  * `FunctionInlinerPass`: Flattens PTX `.func` subroutines and `call[.uni]` sites prior to optimization with recursion cycle detection (`max_inline_depth = 16`).
  * `DeadCodeEliminationPass`: Strips redundant moves and dead assignments.
  * `Lop3SynthesisPass`: Folds multi-instruction 32-bit bitwise DAGs into single `Lop3Inst` LUT instructions while tracking register versions across mutations.
  * `ScoreboardAndReusePass`: Hoists independent global/shared loads across pure ALU instructions to hide stall latency, expose coalescing opportunities, and record `.reuse` / scoreboard metrics.
  * `MemoryCoalescingPass`: Widens contiguous scalar loads and stores into 64-bit (`v2`) and 128-bit (`v4`) vector transactions.
  * `SharedCounterAtomicPass`: Aggregates contended CTA-uniform global atomics into on-chip shared counters with leader flush (guarded against divergent branch blocks).
  * `RegisterCompactorPass`: Compacts registers with disjoint live ranges while preserving loop-carried state and parameter pointers.
* **Warp (32) $\to$ Wavefront (64/32) Abstractor**: Normalizes thread scheduling, active thread masking, warp reductions (`redux.sync.{add,min,max,and,or,xor}`), and warp shuffle/vote/ballot intrinsics (`shfl.sync`, `vote.sync.{all,any,uni,ballot}`) for subgroup/wavefront hardware.
* **Virtual LDS / Shared Memory Bank Normalizer**: Injects stride padding on conflicted layouts to avoid shared-memory bank serialization.
* **Tensor Core $\to$ Matrix Unit Routing**: Lowers `wmma` and `mma` tiles to AMD MFMA / `rocwmma`, Vulkan `VK_KHR_cooperative_matrix`, and Google TPU MXU systolic operations (`jnp.matmul`).
* **Bounded Multi-Block CFG Lowering**: Preserves direct flat emission for simple kernels while lowering internal loops and branches to bounded `_pc` / `_step < 10000` state machines in `VulkanBackend` and `TPUBackend`.
* **Host Execution & Parity Engine**: Cooperative CTA host simulator (`host_runner.py`) with configurable step watchdog, $O(1)$ block index lookups, dynamic `shared_mem_bytes`, `.global`/VMM buffer backing, shared-memory FP16/BF16 WMMA tiles, staged async DMA/`mbarrier`, bit-exact binary16/BF16/FP8 codecs, and isolated per-thread `.local` stacks for deterministic numerical parity verification.
* **VMM, CUDA Graphs, Streams, `cuBLAS` Shim & Hardened Runtime Interposer**: Python Driver API runtime (`driver_api.py`) and thread-safe C interposer (`interceptor.c`) featuring primary context & context-stack management (`cuDevicePrimaryCtxRetain`/`cuCtxPushCurrent`), Virtual Memory Management (`cuMemAddressReserve`/`Create`/`Map`/`SetAccess` with refcounting & multi-chunk stitching), CUDA Graphs & stream capture (`cuGraphCreate`..`cuGraphLaunch`, `cuStreamBeginCapture`, `cuMemAllocAsync`/`FreeAsync`), deferred `CUstream`/`CUevent` + `cuEventQuery` readiness, `cuLaunchHostFunc`, `cuStreamWriteValue32`/`WaitValue32`, `cuMemsetD32`/`D16`/`D8`, `cuModuleGetGlobal`, `QMDDescriptor` caching, and a `cuBLAS` forwarding shim (`cublas_shim.py`). VMM, graphs, stream capture and primary contexts are not in the Rust port.

---

## System Architecture

```text
                       +-----------------------------------+
                       |      CUDA Kernel / Host Code      |
                       | (PTX, .nv_fatbin/ELF, Driver API) |
                       +-----------------+-----------------+
                                         |
                                         v
                       +-----------------------------------+
                       |          Frontend Ingestion       |
                       | fatbin_unpacker, sass_lifter,     |
                       | ptx_lexer, ptx_parser             |
                       +-----------------+-----------------+
                                         |
                                         v
                       +-----------------------------------+
                       |     Neutral GPU Intermediate      |
                       |        Representation (IR)        |
                       | (CFG, .func, Spaces, Subgroups)   |
                       +-----------------+-----------------+
                                         |
                                         v
                       +-----------------------------------+
                       |   Pass 0: FunctionInlinerPass     |
                       +-----------------+-----------------+
                                         |
        +--------------------+-----------+-----------+--------------------+
        |                    |                       |                    |
        v                    v                       v                    v
+---------------+   +----------------+   +--------------------+   +-------------------+
| Warp-to-Wave  |   | LDS / Cache    |   | Tensor-to-Matrix   |   | ExecutionOptimizer|
| Normalization |   | Bank Normalizer|   | Routing Pass       |   | LOP3, Hoist, Coalesce, |
| Pass          |   | Pass           |   |                    |   | Atomics, Compactor|
+---------------+   +----------------+   +--------------------+   +-------------------+
        |                    |                       |                    |
        +--------------------+-----------+-----------+--------------------+
                                         |
                                         v
                       +-----------------------------------+
                       |         Backend Emitters          |
                       | +-------------------------------+ |
                       | | Vulkan Compute Shader (GLSL)  | |
                       | | AMD HIP / ROCm Kernel (C++)   | |
                       | | Google TPU Kernel (Pallas/JAX)| |
                       | +-------------------------------+ |
                       +-----------------+-----------------+
                                         |
                                         v
                       +-----------------------------------+
                       | Target Execution or Host Parity   |
                       | (Vulkan, ROCm, Cloud TPU, HostSim)|
                       +-----------------------------------+
```

---

## Documentation

Full technical specifications, architecture internals, and driver engineering notes live in the [`docs/`](docs/README.md) directory and [`SPECIFICATION.md`](SPECIFICATION.md):

* [`docs/README.md`](docs/README.md) — Documentation index and reading guide
* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Neutral GPU IR, normalization passes, execution optimizer, CFG lowering, and simulator design
* [`docs/GPU_DRIVER_AND_RUNTIME_ARCHITECTURE.md`](docs/GPU_DRIVER_AND_RUNTIME_ARCHITECTURE.md) — Ring 3 driver interception, QMD caching, memory bounds tracking, and command submission
* [`docs/GOOGLE_ECOSYSTEM_AND_TPU_BACKEND.md`](docs/GOOGLE_ECOSYSTEM_AND_TPU_BACKEND.md) — Cloud TPU hardware hierarchy (VMEM/MXU/HBM) and Pallas/Mosaic lowering strategy
* [`docs/INDUSTRY_LANDSCAPE_AND_CHALLENGES.md`](docs/INDUSTRY_LANDSCAPE_AND_CHALLENGES.md) — Survey of ZLUDA, SCALE, CuPBoP, HIPIFY, SYCL/DPCT, and structural ecosystem gaps

---

## Repository Layout

```text
CUDA_Translator/
├── SPECIFICATION.md                             # Project specification and mathematical formulations
├── README.md                                    # Project overview and quickstart
├── pyproject.toml                               # Package metadata, dependencies, and pytest settings
├── docs/                                        # Engineering documentation portal
│   ├── README.md                                # Documentation index
│   ├── ARCHITECTURE.md                          # Compiler IR, pass pipeline, and simulator internals
│   ├── GOOGLE_ECOSYSTEM_AND_TPU_BACKEND.md      # TPU architecture and Pallas/Mosaic lowering design
│   ├── GPU_DRIVER_AND_RUNTIME_ARCHITECTURE.md   # Driver API interception, QMD cache, and bounds tracking
│   └── INDUSTRY_LANDSCAPE_AND_CHALLENGES.md     # Ecosystem comparison and translation challenges
├── rust/                                        # Rust port (Python and interceptor.c stay the reference)
│   ├── src/                                     # lexer, parser, IR, passes, backends, CLI, runtime driver
│   ├── interposer/                              # C ABI Driver API DLL (port of interceptor.c + compiler)
│   ├── difftool/                                # ct-diff: entry points for the harnesses
│   ├── tests/                                   # golden outputs from the Python reference
│   └── difftest/                                # corpus builder and differential harnesses
├── cuda_translator/                             # Core translation engine
│   ├── __init__.py
│   ├── cli.py                                   # CLI entrypoints (`translate`, `inspect`)
│   ├── ir/                                      # Neutral GPU Intermediate Representation
│   │   ├── __init__.py
│   │   ├── types.py                             # Scalar, vector, pointer, and matrix types
│   │   ├── instructions.py                      # Instruction set (Lop3Inst, VectorFmaInst, etc.)
│   │   └── module.py                            # Kernel, BasicBlock, and Module containers
│   ├── frontend/                                # Source & container ingestion
│   │   ├── __init__.py
│   │   ├── fatbin_unpacker.py                   # Bounded `.nv_fatbin`/ELF unpacker & inline asm extractor
│   │   ├── ptx_lexer.py                         # PTX tokenizer
│   │   ├── ptx_parser.py                        # PTX-to-IR parser
│   │   └── sass_lifter.py                       # SM 80 / SM 89 `.cubin` SASS binary lifter
│   ├── transform/                               # Normalization & execution optimization passes
│   │   ├── __init__.py
│   │   ├── function_inliner.py                  # Device `.func` / `call[.uni]` flattening pass
│   │   ├── warp_to_wavefront.py                 # 32-to-64 shuffle/ballot remapping
│   │   ├── lds_normalizer.py                    # Shared memory bank-conflict padding normalizer
│   │   ├── matrix_accelerator.py                # WMMA/MMA cooperative matrix lowering
│   │   └── optimizer.py                         # DCE, Lop3Synthesis, Scoreboard, Coalesce, Atomics, Compactor
│   ├── backend/                                 # Target code generators
│   │   ├── __init__.py
│   │   ├── vulkan_backend.py                    # Vulkan Compute GLSL / bounded CFG emitter
│   │   ├── hip_backend.py                       # AMD ROCm/HIP C++ kernel emitter
│   │   └── tpu_backend.py                       # Google Cloud TPU Pallas / JAX emitter
│   └── runtime/                                 # Interception & simulation runtime
│       ├── __init__.py
│       ├── cublas_shim.py                       # cuBLAS SGEMM / mixed-precision FP8 GemmEx forwarding shim
│       ├── driver_api.py                        # Driver API emulator, streams/events & QMD launch cache
│       ├── host_runner.py                       # Cooperative CTA host simulator + watchdog
│       ├── include/
│       │   └── cuda.h                           # CUDA Driver API header definitions
│       └── interceptor.c                        # Hardened C runtime hook with tracked allocation/stream/event bounds
├── benchmarks/
│   └── kernels/                                 # Reference PTX benchmarks
│       ├── vector_add.ptx
│       ├── warp_shuffle.ptx
│       ├── matrix_wmma.ptx
│       ├── lop3_lut_unpack.ptx
│       └── packed_bf16x2_fma.ptx
└── tests/                                       # Automated unit, security, and holistic test suite
    ├── test_ptx_parser.py
    ├── test_transforms.py
    ├── test_backends.py
    ├── test_modern_ptx_lop3.py
    ├── test_host_runner.py
    ├── test_interceptor.py
    ├── test_runtime.py
    ├── test_cli.py
    ├── test_tpu_backend.py
    ├── test_optimizations_and_speed.py
    ├── test_collective_pipeline_stress.py
    ├── test_extended_coverage.py
    ├── test_adversarial_break_and_fix.py
    ├── test_research_adoptions_security_and_speed.py
    ├── test_remaining_roadmap_modules.py
    ├── test_nvdriver_ported_parity.py             # VMM, CUDA Graphs/Capture, primary ctx, dynamic shared/global & C MT stress
    ├── test_regressions.py                      # One test per bug fixed after the Rust port
    └── regressions/                             # Repro inputs for those bugs (also in the Rust harness)
```

---

## Quickstart

### 1. Requirements
* Python 3.10+
* Optional native syntax/verification tooling: `clang`, Vulkan SDK, AMD ROCm, or JAX/Pallas

### 2. Installation
```powershell
git clone https://github.com/JoshChomps/CUDA_Translator.git
cd CUDA_Translator
pip install -e .
```

### 3. Translating a PTX Kernel
Translate a CUDA PTX kernel into a universal Vulkan Compute Shader:
```powershell
python -m cuda_translator.cli translate benchmarks/kernels/lop3_lut_unpack.ptx --target vulkan -o lop3_unpack.comp
```

Translate into an AMD HIP C++ kernel with Wavefront-64 remapping:
```powershell
python -m cuda_translator.cli translate benchmarks/kernels/warp_shuffle.ptx --target hip -o warp_shuffle.hip.cpp
```

Translate into a Google Cloud TPU (Pallas / JAX) kernel module:
```powershell
python -m cuda_translator.cli translate benchmarks/kernels/matrix_wmma.ptx --target tpu -o matrix_wmma_tpu.py
```

### 4. Running the Test Suite
```powershell
pytest -v
```

### 5. Rust Port (`rust/`)
The Python package and `interceptor.c` remain the references; differential harnesses check the Rust against them.

- **Compiler:** PTX and fatbin/ELF/SASS input, the IR, every pass the CLI runs, and the HIP, Vulkan GLSL and TPU backends. The harness requires byte-identical output and identical errors: 4,844 comparisons, 0 mismatches.
- **Runtime driver logic:** `driver_api.py`, without the host simulator. 1,530 op scripts, 0 mismatches.
- **C interposer:** `interceptor.c` as a Rust DLL (`.so` on Linux), `cuda_translator_interposer`. It matches the compiled C on call scenarios and the Python driver on module loads and launches: 14,429 comparisons, 0 mismatches.

The same counts hold on Linux (cross-built, run in WSL). Two pieces are **not** ported: the host simulator (`host_runner.py`), so the Rust compiles and caches launches but executes nothing, and `cublas_shim.py`.

```powershell
cd rust
cargo build --release --workspace
.\target\release\cuda-translator-rs translate ..\benchmarks\kernels\warp_shuffle.ptx --target hip -o warp_shuffle.hip.cpp
cargo fmt --all --check; cargo clippy --workspace --all-targets -- -D warnings; cargo test --workspace
cd ..
python rust/difftest/run_diff.py                # compiler: Python vs Rust, byte for byte
python rust/difftest/run_runtime_diff.py        # runtime: Python driver and interceptor.c vs Rust (needs clang)
```

`cuda-translator-rs` takes the same commands and options as `python -m cuda_translator.cli`. It matches the Python's console text only when that runs with `COLUMNS=4096 PYTHONIOENCODING=utf-8`, because `rich` wraps and recolours by terminal. Generated files match byte for byte. The interposer reads its target from `CUDA_TRANSLATOR_TARGET` (`vulkan`, `hip` or `tpu`).

### 6. Checked against a real NVIDIA GPU
The tests above compare the project with itself: kernels run on its own simulator. A separate set of checks (kept outside this repository) ran it against a real RTX 4060, the real driver and `ptxas`, and real NVIDIA binaries. They show that the translator was built around the project's own PTX conventions, and how far it now gets on real CUDA output:

- the real `ptxas` rejects 30 of the 82 PTX inputs the tests use, including `matrix_wmma.ptx`;
- the project indexes raw-pointer loads and stores by thread implicitly, which real hardware does not. Of the 49 kernels first measured, 17 gave the same results on the GPU and the simulator;
- PTX that clang generates for 13 ordinary kernels, and 2 kernels in nvcc's shape, now parse and translate: the HIP output, built for the GPU through a shim and run, gives exactly the real PTX's results on all 15 (it was exactly right on none before the latest fixes). It has not been built with `hipcc` or run on AMD hardware;
- no PTX is extracted from any of 1,730 real nvcc fatbins, or from real cubins;
- the interposer loads in front of a real driver-API program, but kernels do not run;
- 16 of 134 Vulkan GLSL outputs compile with `glslangValidator`; the TPU output does not run under real JAX/Pallas;
- **known HIP bugs, not fixed:** module `.global` variables lose their starting values (the GPU reads 7, our HIP code reads 0), two kernels that share one `.global` do not compile, and an atomic add on a shared counter goes to a separate slot per thread;
- **VMM, graphs, stream capture and primary contexts exist in the Python and C code only.** The Rust DLL has 51 of the C version's 105 driver functions. These features are checked by this project's own tests, never against the real driver;
- 20,000 fuzzed PTX mutants found two more problems, both fixed since: an unbounded `.const` size, and literals beyond 128 bits on which the Rust differed from the Python.

AMD hardware, a real TPU and a Vulkan dispatch could not be checked.

---

## Roadmap

- [x] **Milestone 1**: PTX Lexer/Parser, Neutral GPU IR, and core data structures.
- [x] **Milestone 2**: Hardware transformation passes (Warp-to-Wavefront, LDS cache bank normalizer, Tensor-to-Matrix router).
- [x] **Milestone 3**: Universal Vulkan GLSL/SPIR-V and AMD HIP code generators with `lop3.b32` truth-table synthesis and bounded CFG lowering.
- [x] **Milestone 4**: Cooperative host CTA execution engine with watchdog timer and bit-exact PTX math verifier (`host_runner.py`).
- [x] **Milestone 5**: Hardened dynamic runtime interposer (`interceptor.c` & `driver_api.py`) with `cuGetProcAddress_v2`, QMD launch cache, and bounded `.nv_fatbin`/ELF unpacking.
- [x] **Milestone 6**: Execution Optimizer (`Lop3SynthesisPass`, `ScoreboardAndReusePass`, `MemoryCoalescingPass`, `SharedCounterAtomicPass`, `RegisterCompactorPass`).
- [x] **Milestone 7**: Google TPU Backend (Pallas / JAX with VMEM scratchpads, MXU lowering, and bounded CFG support).
- [x] **Milestone 8**: Asynchronous streams/events (`CUstream`/`CUevent`), `cuMemsetD32`/`cuMemsetD8`, `cuModuleGetGlobal`, quantized/bit-manipulation ISA (`dp4a`, `prmt`, `bfe`, `bfi`, `popc`, `clz`, `brev`, `redux.sync`, `vote.sync`), `.const`/`.local` lowering, async DMA (`cp.async`, `mbarrier`), FP8 (`e4m3`/`e5m2`), `.func` inlining (`FunctionInlinerPass`), SM 80/89 `.cubin` SASS lifting (`sass_lifter.py`), and `cuBLAS` forwarding shim (`cublas_shim.py`).
- [x] **Milestone 9**: CUDA Graphs & stream capture (`cuStreamBeginCapture`..`cuGraphLaunch`), Virtual Memory Management (`cuMemAddressReserve`/`Create`/`Map`/`SetAccess` with refcounting & multi-chunk stitching), primary context & stack APIs, `.extern .shared` dynamic shared memory, module `.global` device symbols, `mul.wide`, shared-memory FP16 WMMA, divergent-block `SharedCounterAtomicPass` guard, and multi-threaded native C stress + hygiene gates. *Python and C only:* VMM, graphs, stream capture and primary contexts are not in the Rust port, and none of it was checked against a real driver. *Known gaps:* HIP `.global` variables lose their starting values and cannot be shared by two kernels.
- [ ] **Milestone 10**: Direct LLVM/NVVM bitcode (`.bc`) frontend ingestion and native hardware ROCm/`rocBLAS` + Vulkan ICD dispatch harness.
