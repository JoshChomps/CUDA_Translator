# Technical Architecture & Internal Compiler Design

This document details the internal design of the **CUDA_Translator** framework, describing the Intermediate Representation (IR), transformation pipelines, and code-generation backends.

---

## 1. Neutral GPU Intermediate Representation (Cross-Arch IR)

The core principle of `CUDA_Translator` is decoupling input representations from vendor-specific hardware microarchitectures. The compiler achieves this using an SSA-based Intermediate Representation modeling GPU compute paradigms.

### Memory Spaces & Instructions
The IR explicitly models the distinct physical memory hierarchies and PTX extensions found on GPUs:
* `Global`: High-bandwidth device DRAM accessible by all workgroups.
* `Shared` (LDS): High-speed, on-chip scratchpad memory shared among threads of a single workgroup.
* `Local`: Thread-private stack storage (`local_allocs`), allocated in isolated per-thread slices during simulation and per-invocation arrays/allocas on target backends.
* `Constant`: Read-only uniform memory (`const_allocs`, `const_data`) with initializers exported for host runtime updates via `cuModuleGetGlobal`.
* `Param`: Kernel and device-function argument buffers.

Key IR instructions cover core ALU/memory operations alongside quantized 8-bit integer dot-product accumulate (`Dp4aInst`), byte permutation (`PrmtInst`), bitfield extract/insert (`BfeInst`, `BfiInst`), unary bit intrinsics (`popc`, `clz`, `brev`), warp reductions (`SubgroupReduceInst` for `redux.sync`), subgroup voting (`SubgroupBallotInst` modes `all`, `any`, `uni`, `ballot`), async DMA (`AsyncCopyInst` / `cp.async`, `AsyncWaitInst` for `commit_group`/`wait_group`/`wait_all`/`mbarrier`), and device subroutine calls (`CallInst`, `DeviceFunction`).

### Type System
The IR supports strong typing:
* Primitive floating-point: `f16`, `f32`, `f64`, `bf16`, `e4m3`, `e5m2` (plus packed `bf16x2`, `f16x2`, `e4m3x2`, `e5m2x2`).
* Integers: `u8`, `u16`, `u32`, `u64`, `s8`, `s16`, `s32`, `s64`, `b8`, `b16`, `b32`, `b64`.
* Predicates: `pred` (1-bit condition flags used in GPU branch predication).
* Pointers: `ptr<T, Space>`.
* Matrix Tiles: `cooperative_matrix<T, M, N, K, Layout>` for tensor acceleration.

---

## 2. Frontend Ingestion & Transformation Pipeline

### Frontend Ingestion (`ptx_lexer.py`, `ptx_parser.py`, `fatbin_unpacker.py`, `sass_lifter.py`)
In addition to direct PTX assembly parsing, `fatbin_unpacker.py` and `sass_lifter.py` handle binary container ingestion and inline CUDA device assembly:
* **Bounded `.nv_fatbin` & ELF64 Extraction (`unpack_ptx_source`)**: Extracts `kind=1` PTX payloads directly from `0xBA55ED50` containers or `.nv_fatbin` / `__nv_relfatbin` ELF64 sections.
* **SM 80 / SM 89 SASS `.cubin` Lifter Fallback (`sass_lifter.py`)**: Inspects ELF `EM_CUDA` (`e_machine == 190`) `.text.<kernel>` sections and structured `SASS1\x00` 128-bit instruction streams (`MAX_SASS_INSTS = 65536`), lifting decoded instructions (`S2R`, `MOV`, `IADD3`, `IMAD`, `FADD`, `FMUL`, `FFMA`, `LOP3`, `ISETP`, `LDC`, `LDG`, `STG`, `LDS`, `STS`, `BRA`, `BAR`, `EXIT`) back into PTX source when `kind=1` PTX is absent.
* **Resource & Integrity Guards**: Enforces `MAX_CONTAINER_BYTES` (16 MiB) and incremental `zlib` decompression bounds (`MAX_DECOMPRESSED_RATIO = 32`) before full allocation to defeat decompression bombs and truncated/forged headers. Unrecognized or opaque binary-only CUBIN (`kind=2`) blobs that `lift_cubin_sass_to_ptx` returns `None` for still raise `FatbinSecurityError`.
* **Inline PTX Extraction (`extract_inline_ptx_kernel`)**: Lowers CUDA C++ `asm [volatile](...);` templates and constraint bindings (`=r`, `+r`, `f`, `l`) into standalone `.visible .entry` PTX modules.

### Pass Pipeline Architecture

```
[PTX / .nv_fatbin / Lifted SM80-89 CUBIN]
    │
    ▼
[Raw GPU IR]
    │
    ├─► Pass 0: FunctionInlinerPass
    │     ├── Resolve `.func` subroutines & `call[.uni]` call sites
    │     ├── Support `.reg`/`.param` calling conventions & multi-block CFGs
    │     └── Reject recursion cycles and enforce `max_inline_depth = 16`
    │
    ├─► Pass 1: WarpToWavefrontPass
    │     ├── Remap thread indices: tid.x -> local_id.x
    │     ├── Clamp intra-warp shuffle boundaries to 32 lanes
    │     └── Transform 32-bit activemask ballots to 64-bit/uvec4
    │
    ├─► Pass 2: LDSNormalizerPass
    │     ├── Scan shared memory access patterns
    │     ├── Detect potential bank collisions (e.g. 32-word stride)
    │     └── Inject array padding: [M][N] -> [M][N + padding]
    │
    ├─► Pass 3: MatrixAcceleratorPass
    │     ├── Detect WMMA intrinsics (wmma.load, wmma.mma, wmma.store)
    │     └── Lower to Cooperative Matrix operations (MFMA / VK_KHR_cooperative_matrix)
    │
    ├─► Pass 4: ExecutionOptimizerPass
    │     ├── DeadCodeEliminationPass: Strip redundant moves and dead definitions
    │     ├── Lop3SynthesisPass: Fold <= 3-input bitwise chains into single Lop3Inst LUT ops
    │     ├── ScoreboardAndReusePass: Hoist independent loads & compute reuse/scoreboard metrics
    │     ├── MemoryCoalescingPass: Fuse contiguous 32-bit accesses into 64/128-bit vector highways
    │     ├── SharedCounterAtomicPass: Aggregate global atomics into on-chip shared counters
    │     └── RegisterCompactorPass: Disjoint live-range analysis and register file compaction
    │
    ▼
[Optimized Target-Neutral IR]
    │
    ├─► Vulkan Backend  ──► Vulkan Compute Shader (GLSL / bounded CFG switch)
    ├─► HIP Backend     ──► AMD ROCm / HIP C++ Kernel
    └─► TPU Backend     ──► Google Cloud TPU Core (Pallas / JAX / bounded CFG loop)
```

### A. Warp-to-Wavefront Transformation
NVIDIA execution scheduling groups 32 threads into a warp. AMD architectures group threads into wavefronts of either 32 (RDNA) or 64 (CDNA/GCN).

1. **Active Thread Masking**:
   On 64-thread wavefront targets, when running uncoalesced kernels, the pass injects a lane guard:
   ```c
   // Only lower 32 threads perform work
   if (lane_id < 32) {
       // execute warp operations
   }
   ```
2. **Shuffle Remapping**:
   In CUDA, `__shfl_sync(mask, val, lane)` communicates exclusively within 32 lanes. On 64-thread wavefronts, a naive cross-lane permute might access data from lane $k+32$. The pass rewrites shuffles to partition lanes:
   ```c
   uint sub_warp_lane = lane_id % 32;
   uint target_lane = (sub_warp_lane + delta) % 32 + (lane_id - sub_warp_lane);
   ```

### B. Shared Memory & LDS Normalizer
GPU shared memory is partitioned into memory banks (typically 32 banks on both NVIDIA SMs and AMD CUs, but with differing bank-conflict resolution and stride policies). When code writes data with stride 32, every thread accesses bank 0, causing a 32-way conflict and serialized execution.

The `LDSNormalizerPass`:
1. Inspects multi-dimensional shared memory declarations (`.shared .f32 smem[32][32]`).
2. Automatically pads the inner dimension by 1 element (`.shared .f32 smem[32][33]`).
3. Updates all address calculations indexing into the shared memory array.

### C. Matrix Acceleration Routing
CUDA expresses Tensor Core matrix multiplies through `nvcuda::wmma` or PTX `wmma.mma.sync`.
The `MatrixAcceleratorPass`:
* Ingests fragments: `wmma.load.a`, `wmma.load.b`, `wmma.load.c`.
* Lowers to `coopmat` types:
  - In Vulkan: `coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>`.
  - In HIP: `rocwmma::fragment` or inline AMD `__builtin_amdgcn_mfma`.
  - In TPU: Matrix Multiply Units (`jnp.matmul` / Mosaic systolic arrays).

### D. Execution Speed & Throughput Optimization Passes
To ensure functions are microarchitecturally execution-optimized ("widening narrow roads into high-speed highways"):
1. **DeadCodeEliminationPass**:
   - Strips redundant self-moves (`mov %r0, %r0`) and identity conversions prior to downstream passes.
2. **Lop3SynthesisPass**:
   - Analyzes chains of 32-bit bitwise operations (`and`, `or`, `xor`, `not`, `lop3`) over up to 3 live input operands, computes the exact 8-bit truth table, and collapses single-use temporaries into a single `Lop3Inst`.
   - Tracks per-register version mutations within each block so expressions are never fused past an intervening operand overwrite.
3. **ScoreboardAndReusePass**:
   - Hoists independent `GLOBAL`/`SHARED` `LoadInst` instructions upward across pure ALU operations (strictly respecting RAW/WAR/WAW register dependencies and never crossing barriers, branches, stores, or atomics) to hide memory latency and place separated adjacent loads side-by-side for vector coalescing.
   - Populates `kernel.schedule_metadata` (`hoisted_loads`, `reuse_hints`, `scoreboard_waits`, `avg_load_to_use_distance`).
4. **MemoryCoalescingPass**:
   - Fuses sequences of contiguous scalar 32-bit loads and stores (`ld.global.f32`, `st.global.f32`) into wide 64-bit and 128-bit vector transactions (`v2.f32`, `v4.f32`).
   - Replaces four narrow 4-byte transactions with a single 16-byte burst, saturating the GPU memory bus controller.
5. **SharedCounterAtomicPass**:
   - Alleviates global atomic memory serialization by allocating a high-speed on-chip shared counter (`smem_shared_atomic_counter` in LDS / VMEM).
   - Verifies CTA uniformity (`_uniform_regs` and non-divergent CFG reachability) so workgroup barriers (`__syncthreads()`) are never injected into divergent branch blocks, then aggregates atomically in LDS and commits the sum via leader thread 0.
   - Slashes global memory controller contention on uniform counters by $32\times$ to $256\times$.
6. **RegisterCompactorPass**:
   - Performs live-range analysis $[ \text{def}, \text{last\_use} ]$ for all virtual registers (preserving loop-carried backward-branch liveness and parameter pointer derivations).
   - Colors and reuses physical register slots across non-overlapping, disjoint lifetimes for variables of the same base type, lowering register pressure.

---

## 3. Target Backends & Bounded Multi-Block CFG Lowering

### Cross-Backend Feature Lowering (`VulkanBackend`, `HIPBackend`, `TPUBackend`)
All three backends lower `.const` global buffers, module-level `.global` device symbols (`global_allocs`), dynamic `.extern .shared` allocations (`AllocaInst.is_dynamic`), 64-bit `mul.wide` multiplies (`BinaryOpInst.is_wide`), per-thread `.local` arrays, quantized/bit intrinsics (`dp4a`, `prmt`, `bfe`, `bfi`, `popc`, `clz`, `brev`), subgroup reductions (`redux.sync`), vote modes (`all`, `any`, `uni`, `ballot`), async DMA (`cp.async`, `mbarrier`), and FP8 (`e4m3`/`e5m2`) conversion helpers to their target idioms (e.g., GLSL `bitCount`/`subgroupAdd`/`Global_*`, HIP `__popc`/`__byte_perm`/`__constant__`/`__device__`/`extern __shared__`, and JAX/Pallas `bit_count`/`const_*`/`global_*`/`lmem_*`).

### Google Cloud TPU Target Backend (Pallas / JAX)
The `TPUBackend` lowers Neutral IR to Google Cloud TPU v4, v5e, v5p, and v6e (Trillium) architectures:
* **Memory Mapping**: Maps global VRAM to TPU HBM and shared memory (`.shared`) to on-chip Vector Memory (VMEM scratchpads) via Pallas `BlockSpec`.
* **Compute Units**: Directs vector arithmetic to 128-lane TPU VLIW vector pipelines and lowers matrix multiply-accumulate intrinsics to TPU Matrix Multiply Units (MXUs via systolic arrays).
* **Grid Virtualization**: Binds CUDA CTA and grid dimensions to TPU core clusters using `pl.program_id()`.

### Bounded Multi-Block CFG State-Machine Lowering (`VulkanBackend` & `TPUBackend`)
Both `VulkanBackend` and `TPUBackend` preserve direct flat structured emission when kernels are single-block or contain only trivial exit-block jumps (`$L_EXIT`), while kernels with internal loops or multi-block branches (`_has_internal_branches`) lower to bounded state-machine loops (`_pc` program counter and `_step < 10000`):
* **Vulkan GLSL**: Emits `while (_pc != -1 && _step < 10000)` around `switch (_pc)`, mapping conditional and unconditional `BranchInst` targets to `_pc = <target_idx>; break;` and `ReturnInst` to `_pc = -1; break;`.
* **TPU Python / Pallas**: Emits `while _pc != -1 and _step < 10000:` with `if _pc == k:` / `elif` dispatch blocks and `continue` transitions, allowing multi-block loop kernels to run cleanly on TPU cores and host NumPy parity harnesses.

---

## 4. Host Simulator & High-Throughput Execution Harness

The simulator (`host_runner.py`) provides architectural parity verification across target platforms without requiring physical hardware:
1. **Precomputed Coordinate Indexing**:
   - `HostThreadState` precomputes and caches coordinate flattened offsets (`local_tid`, `block_idx`, `total_thread_idx`) at thread construction time, eliminating repetitive arithmetic inside inner instruction execution loops.
2. **$O(1)$ Block Index Lookups (`_block_index_map`)**:
   - `HostKernelRunner` caches `{block.label: index}` at initialization for $O(1)$ sequential basic-block fallthrough lookups in `_step_thread`.
3. **Infinite-Loop Watchdog Guard**:
   - Configurable `max_steps` (default `100000`) and `enforce_watchdog` flag raise `RuntimeError` if threads fail to halt within the step budget, protecting simulator runs against runaway branches or deadlocks.
4. **Buffer Address Range & Memory Hierarchy Simulation**:
   - Device buffer lookups resolve interior pointer offsets safely against allocated device buffer regions and staged VMM contiguous VA views.
   - Models `.const` uniform tables and module-level `.global` variables (`global_allocs` / `global_data`, both updatable via `cuModuleGetGlobal`), dynamic `.extern .shared` sizing via `shared_mem_bytes`, isolated per-thread `.local` stack allocations (`0x60000000 + t_idx * 0x10000`), staged `cp.async` DMA queues with `mbarrier` state tracking, 64-bit `mul.wide` products, shared-memory FP16/BF16 WMMA tiles, bit-exact IEEE binary16/BF16 and OCP/NVIDIA E4M3FN/E5M2 conversion helpers, and lockstep `SubgroupReduceInst`/`SubgroupBallotInst` warp execution.

---

## 5. Runtime Interception & Dispatch Architecture

To run CUDA workloads cleanly across host verification and target devices:

1. **Context & Device Virtualization**:
   - `cuInit(0)` initializes target hardware/runtime state and validates API preconditions (`CUDA_ERROR_NOT_INITIALIZED`, `CUDA_ERROR_INVALID_VALUE`, `CUDA_ERROR_INVALID_IMAGE`).
2. **Tracked Memory Virtualization & Bounds Safety**:
   - `CUDADriverRuntime` (Python) and `interceptor.c` (C interposer) track base addresses and requested byte lengths (`MAX_TRACKED_ALLOCS = 1024` in C).
   - `cuMemAlloc` guards against alignment integer overflow (`bytesize > SIZE_MAX - 255`); `cuMemFree` verifies exact base matches to block double-free and interior-pointer frees; `cuMemcpyHtoD` / `cuMemcpyDtoH` reject any transfer exceeding `requested_bytes - offset`.
3. **QMD Launch Descriptor Caching & Compilation Dispatch**:
   - `cuModuleLoadData` accepts plain PTX or binary `.nv_fatbin` / ELF images via `unpack_ptx_source`, returning `CUDA_ERROR_INVALID_IMAGE` on malformed or disallowed blobs.
   - `cuLaunchKernel` caches compiled shader artifacts and launch geometry inside frozen `QMDDescriptor` entries (`qmd_cache`, bounded at 512 entries with hit tracking via `qmd_cache_hits`), keyed by kernel identity, target backend, `block_dim`, and (for TPU) `grid_dim`.
