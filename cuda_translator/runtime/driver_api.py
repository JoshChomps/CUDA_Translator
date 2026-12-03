"""Python Emulation of CUDA Driver API for Host-Side Interception."""

from __future__ import annotations
import ctypes
import struct
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Any, List, Optional, Tuple, Union
from cuda_translator.frontend.fatbin_unpacker import unpack_ptx_source, FatbinSecurityError
from cuda_translator.frontend.ptx_lexer import PTXLexer
from cuda_translator.frontend.ptx_parser import PTXParser, PTXParserError
from cuda_translator.transform.warp_to_wavefront import WarpToWavefrontPass
from cuda_translator.transform.lds_normalizer import LDSNormalizerPass
from cuda_translator.transform.matrix_accelerator import MatrixAcceleratorPass
from cuda_translator.transform.function_inliner import FunctionInlinerPass
from cuda_translator.transform.optimizer import ExecutionOptimizerPass
from cuda_translator.backend.vulkan_backend import VulkanBackend
from cuda_translator.backend.hip_backend import HIPBackend
from cuda_translator.backend.tpu_backend import TPUBackend
from cuda_translator.ir.module import Module, Kernel
from cuda_translator.runtime.host_runner import HostKernelRunner


class CUResult:
    CUDA_SUCCESS = 0
    CUDA_ERROR_INVALID_VALUE = 1
    CUDA_ERROR_OUT_OF_MEMORY = 2
    CUDA_ERROR_NOT_INITIALIZED = 3
    CUDA_ERROR_DEINITIALIZED = 4
    CUDA_ERROR_NO_DEVICE = 100
    CUDA_ERROR_INVALID_DEVICE = 101
    CUDA_ERROR_INVALID_IMAGE = 200
    CUDA_ERROR_INVALID_CONTEXT = 201
    CUDA_ERROR_INVALID_PTX = 218
    CUDA_ERROR_INVALID_HANDLE = 400
    CUDA_ERROR_NOT_FOUND = 500
    CUDA_ERROR_NOT_READY = 600
    CUDA_ERROR_ILLEGAL_ADDRESS = 700
    CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED = 900
    CUDA_ERROR_STREAM_CAPTURE_INVALIDATED = 901


_VMM_GRANULARITY = 65536


@dataclass
class _VMMPhysAlloc:
    handle_id: int
    size: int
    backing: bytearray
    refcount: int = 1
    user_released: bool = False


@dataclass
class _VMMMapping:
    va_start: int
    size: int
    handle_id: int
    phys_offset: int
    access: int = 0  # 0=NONE, 1=READ, 3=READWRITE


@dataclass
class _VMMReservation:
    va_start: int
    size: int
    mappings: List[_VMMMapping] = field(default_factory=list)


@dataclass
class _GraphNode:
    node_id: int
    deps: List[int]
    op: Callable[[], None]


@dataclass
class _GraphState:
    graph_id: int
    nodes: Dict[int, _GraphNode] = field(default_factory=dict)
    order: List[int] = field(default_factory=list)
    next_node_id: int = 1


@dataclass
class _GraphExecState:
    exec_id: int
    ops: List[Callable[[], None]]


class DeviceMemoryBuffer:
    """Represents a virtualized device memory allocation."""
    def __init__(self, size_bytes: int, address: int) -> None:
        self.size_bytes = size_bytes
        self.address = address
        self.buffer = bytearray(size_bytes)


@dataclass(frozen=True)
class QMDDescriptor:
    """Queue Metadata Descriptor (QMD) caching compiled launch metadata & target code."""
    kernel_id: int
    kernel_name: str
    target_backend: str
    block_dim: Tuple[int, int, int]
    grid_dim: Optional[Tuple[int, int, int]]
    shared_mem_bytes: int
    register_count: int
    target_code: str


@dataclass
class _StreamState:
    stream_id: int
    flags: int = 0
    queue: List[Tuple[int, Callable[[], None]]] = field(default_factory=list)


@dataclass
class _EventState:
    event_id: int
    flags: int = 0
    recorded: bool = False
    completed: bool = False
    stream_id: int = 0
    record_seq: int = 0
    timestamp_ns: int = 0


class CUDADriverRuntime:
    """Interception runtime implementing standard CUDA Driver API behaviors."""

    def __init__(self, target_backend: str = "vulkan") -> None:
        self.target_backend = target_backend
        self.initialized = False
        self._next_dptr = 0x10000000
        self.allocations: Dict[int, DeviceMemoryBuffer] = {}
        self.host_allocations: Dict[int, bytearray] = {}
        self.managed_dptrs: set[int] = set()
        self.modules: Dict[int, Module] = {}
        self._next_module_id = 1
        self._module_globals: Dict[int, Dict[str, Tuple[int, int]]] = {}
        self._kernel_globals: Dict[int, Dict[str, int]] = {}
        self.streams: Dict[int, _StreamState] = {}
        self._next_stream_id = 0x40001
        self.events: Dict[int, _EventState] = {}
        self._next_event_id = 0x50001
        self._next_op_seq = 1
        # Context & primary context management
        self._contexts: Dict[int, int] = {}
        self._ctx_stack: List[int] = []
        self._next_ctx_id = 0x60001
        self._primary_ctx_id: Optional[int] = None
        self._primary_ctx_refcount: int = 0
        self._primary_ctx_flags: int = 0
        # Virtual Memory Management (VMM)
        self._next_vmm_va = 0x80000000
        self._vmm_reservations: Dict[int, _VMMReservation] = {}
        self._vmm_phys: Dict[int, _VMMPhysAlloc] = {}
        self._next_vmm_handle = 1
        # CUDA Graphs & stream capture
        self._graphs: Dict[int, _GraphState] = {}
        self._next_graph_id = 1
        self._graph_execs: Dict[int, _GraphExecState] = {}
        self._next_exec_id = 1
        self._capturing_streams: Dict[int, Tuple[int, Optional[int]]] = {}  # stream -> (graph_id, last_node_id)
        self.last_target_code: Optional[str] = None
        self.qmd_cache: Dict[Tuple[Any, ...], QMDDescriptor] = {}
        self.qmd_cache_hits: int = 0
        self._qmd_kernel_refs: Dict[Tuple[Any, ...], Kernel] = {}
        # Kernels of unloaded modules, kept referenced so their id() is not reused.
        self._unloaded_kernels: Dict[int, Kernel] = {}
        self.inliner_pass = FunctionInlinerPass()
        self.warp_pass = WarpToWavefrontPass(target_wavefront_size=64 if target_backend == "hip" else 32)
        self.lds_pass = LDSNormalizerPass()
        self.matrix_pass = MatrixAcceleratorPass(target_backend=target_backend)
        self.opt_pass = ExecutionOptimizerPass(enable_shared_counters=False)

    def cuInit(self, flags: int = 0) -> int:
        self.initialized = True
        return CUResult.CUDA_SUCCESS

    def cuDriverGetVersion(self) -> tuple[int, int]:
        return CUResult.CUDA_SUCCESS, 12040

    def cuDeviceGetCount(self) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        return CUResult.CUDA_SUCCESS, 1

    def cuDeviceGet(self, ordinal: int = 0) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if ordinal != 0:
            return CUResult.CUDA_ERROR_INVALID_DEVICE, 0
        return CUResult.CUDA_SUCCESS, 0

    def cuDeviceGetName(self, dev: int = 0) -> tuple[int, str]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, ""
        if dev != 0:
            return CUResult.CUDA_ERROR_INVALID_DEVICE, ""
        return CUResult.CUDA_SUCCESS, "CUDA_Translator Virtual GPU"

    def cuDeviceTotalMem(self, dev: int = 0) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if dev != 0:
            return CUResult.CUDA_ERROR_INVALID_DEVICE, 0
        return CUResult.CUDA_SUCCESS, 8 * 1024 * 1024 * 1024

    def cuDeviceGetUuid(self, dev: int = 0) -> tuple[int, bytes]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, b""
        if dev != 0:
            return CUResult.CUDA_ERROR_INVALID_DEVICE, b""
        return CUResult.CUDA_SUCCESS, b"CUDA_TRANS_UUID0"

    def cuDeviceGetAttribute(self, attrib: int, dev: int = 0) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if dev != 0:
            return CUResult.CUDA_ERROR_INVALID_DEVICE, 0
        attrs = {10: 32, 16: 80, 34: 0x10DE, 39: 2048, 75: 8, 76: 0}
        return CUResult.CUDA_SUCCESS, attrs.get(attrib, 1)

    def cuDevicePrimaryCtxRetain(self, dev: int = 0) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if dev != 0:
            return CUResult.CUDA_ERROR_INVALID_DEVICE, 0
        if self._primary_ctx_id is None:
            self._primary_ctx_id = self._next_ctx_id
            self._next_ctx_id += 1
            self._contexts[self._primary_ctx_id] = dev
        self._primary_ctx_refcount += 1
        if not self._ctx_stack or self._ctx_stack[-1] != self._primary_ctx_id:
            self._ctx_stack.append(self._primary_ctx_id)
        return CUResult.CUDA_SUCCESS, self._primary_ctx_id

    def cuDevicePrimaryCtxRelease(self, dev: int = 0) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if dev != 0:
            return CUResult.CUDA_ERROR_INVALID_DEVICE
        if self._primary_ctx_refcount > 0:
            self._primary_ctx_refcount -= 1
            if self._primary_ctx_refcount == 0 and self._primary_ctx_id is not None:
                self._ctx_stack = [c for c in self._ctx_stack if c != self._primary_ctx_id]
        return CUResult.CUDA_SUCCESS

    def cuDevicePrimaryCtxGetState(self, dev: int = 0) -> tuple[int, int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0, 0
        if dev != 0:
            return CUResult.CUDA_ERROR_INVALID_DEVICE, 0, 0
        active = 1 if self._primary_ctx_refcount > 0 else 0
        return CUResult.CUDA_SUCCESS, self._primary_ctx_flags, active

    def cuCtxCreate(self, flags: int = 0, dev: int = 0) -> tuple[int, int]:
        (void_f := flags)
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if dev != 0:
            return CUResult.CUDA_ERROR_INVALID_DEVICE, 0
        cid = self._next_ctx_id
        self._next_ctx_id += 1
        self._contexts[cid] = dev
        self._ctx_stack.append(cid)
        return CUResult.CUDA_SUCCESS, cid

    def cuCtxDestroy(self, ctx: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if ctx not in self._contexts:
            return CUResult.CUDA_ERROR_INVALID_CONTEXT
        del self._contexts[ctx]
        self._ctx_stack = [c for c in self._ctx_stack if c != ctx]
        return CUResult.CUDA_SUCCESS

    def cuCtxPushCurrent(self, ctx: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if ctx not in self._contexts:
            return CUResult.CUDA_ERROR_INVALID_CONTEXT
        self._ctx_stack.append(ctx)
        return CUResult.CUDA_SUCCESS

    def cuCtxPopCurrent(self) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if not self._ctx_stack:
            return CUResult.CUDA_ERROR_INVALID_CONTEXT, 0
        return CUResult.CUDA_SUCCESS, self._ctx_stack.pop()

    def cuCtxSetCurrent(self, ctx: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if ctx == 0:
            if self._ctx_stack:
                self._ctx_stack.pop()
            return CUResult.CUDA_SUCCESS
        if ctx not in self._contexts:
            return CUResult.CUDA_ERROR_INVALID_CONTEXT
        if self._ctx_stack:
            self._ctx_stack[-1] = ctx
        else:
            self._ctx_stack.append(ctx)
        return CUResult.CUDA_SUCCESS

    def cuCtxGetCurrent(self) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        return CUResult.CUDA_SUCCESS, (self._ctx_stack[-1] if self._ctx_stack else 0)

    def cuCtxGetStreamPriorityRange(self) -> tuple[int, int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0, 0
        return CUResult.CUDA_SUCCESS, 0, -2

    def cuFuncGetAttribute(self, attrib: int, func: Optional[Kernel]) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if func is None or self._unloaded_kernels.get(id(func)) is func:
            return CUResult.CUDA_ERROR_INVALID_HANDLE, 0
        if attrib == 0:  # CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
            return CUResult.CUDA_SUCCESS, 1024
        if attrib == 1:  # CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
            smem = sum(max(1, getattr(a.element_type, "bitwidth", 32) // 8) * a.count for a in func.shared_allocs)
            return CUResult.CUDA_SUCCESS, smem
        if attrib == 4:  # CU_FUNC_ATTRIBUTE_NUM_REGS
            return CUResult.CUDA_SUCCESS, max(1, len(func.registers))
        return CUResult.CUDA_SUCCESS, 0

    def cuOccupancyMaxActiveBlocksPerMultiprocessor(
        self, func: Optional[Kernel], block_size: int, dynamic_smem_size: int = 0
    ) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if func is None or block_size <= 0 or block_size > 1024:
            return CUResult.CUDA_ERROR_INVALID_VALUE, 0
        max_blocks_by_threads = max(1, 2048 // block_size)
        static_smem = sum(max(1, getattr(a.element_type, "bitwidth", 32) // 8) * a.count for a in func.shared_allocs)
        total_smem = static_smem + max(0, dynamic_smem_size)
        max_blocks_by_smem = (49152 // total_smem) if total_smem > 0 else 32
        return CUResult.CUDA_SUCCESS, max(1, min(32, max_blocks_by_threads, max_blocks_by_smem))

    def cuMemAlloc(self, size_bytes: int) -> tuple[int, int]:
        """Allocate virtual device memory."""
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if size_bytes <= 0:
            return CUResult.CUDA_ERROR_INVALID_VALUE, 0

        dptr = self._next_dptr
        # 256-byte alignment
        aligned_size = (size_bytes + 255) & ~255
        self._next_dptr += aligned_size

        self.allocations[dptr] = DeviceMemoryBuffer(size_bytes, dptr)
        return CUResult.CUDA_SUCCESS, dptr

    def cuMemFree(self, dptr: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if dptr in self.allocations:
            del self.allocations[dptr]
            return CUResult.CUDA_SUCCESS
        return CUResult.CUDA_ERROR_INVALID_VALUE

    def _resolve_allocation(self, dptr: int) -> Optional[tuple[DeviceMemoryBuffer, int]]:
        if dptr in self.allocations:
            return self.allocations[dptr], 0
        for base, buf in self.allocations.items():
            if base <= dptr < base + buf.size_bytes:
                return buf, dptr - base
        return None

    def _vmm_find_reservation(self, addr: int) -> Optional[_VMMReservation]:
        for res in self._vmm_reservations.values():
            if res.va_start <= addr < res.va_start + res.size:
                return res
        return None

    def _vmm_check_range(self, addr: int, count: int, need_write: bool) -> Optional[List[Tuple[_VMMMapping, _VMMPhysAlloc, int, int]]]:
        """Verify every byte in [addr, addr + count) is mapped with required access."""
        res = self._vmm_find_reservation(addr)
        if res is None or addr + count > res.va_start + res.size:
            return None
        slices: List[Tuple[_VMMMapping, _VMMPhysAlloc, int, int]] = []
        cur = addr
        end = addr + count
        while cur < end:
            matched: Optional[_VMMMapping] = None
            for m in res.mappings:
                if m.va_start <= cur < m.va_start + m.size:
                    matched = m
                    break
            if matched is None:
                return None
            if need_write and matched.access != 3:
                return None
            if (not need_write) and matched.access < 1:
                return None
            phys = self._vmm_phys.get(matched.handle_id)
            if phys is None:
                return None
            chunk_end = min(end, matched.va_start + matched.size)
            chunk_len = chunk_end - cur
            phys_off = matched.phys_offset + (cur - matched.va_start)
            if phys_off + chunk_len > phys.size:
                return None
            slices.append((matched, phys, phys_off, chunk_len))
            cur = chunk_end
        return slices

    def _validate_device_range(self, dptr: int, count: int, need_write: bool) -> int:
        if count < 0:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        resolved = self._resolve_allocation(dptr)
        if resolved is not None:
            buf, offset = resolved
            if offset + count > buf.size_bytes:
                return CUResult.CUDA_ERROR_INVALID_VALUE
            return CUResult.CUDA_SUCCESS
        if self._vmm_check_range(dptr, count, need_write=need_write) is not None:
            return CUResult.CUDA_SUCCESS
        res = self._vmm_find_reservation(dptr)
        if res is not None:
            return CUResult.CUDA_ERROR_ILLEGAL_ADDRESS
        return CUResult.CUDA_ERROR_INVALID_VALUE

    def _read_device_bytes(self, dptr: int, count: int) -> tuple[int, bytes]:
        resolved = self._resolve_allocation(dptr)
        if resolved is not None:
            buf, offset = resolved
            if count < 0 or offset + count > buf.size_bytes:
                return CUResult.CUDA_ERROR_INVALID_VALUE, b""
            return CUResult.CUDA_SUCCESS, bytes(buf.buffer[offset:offset + count])
        slices = self._vmm_check_range(dptr, count, need_write=False)
        if slices is None:
            err = CUResult.CUDA_ERROR_ILLEGAL_ADDRESS if self._vmm_find_reservation(dptr) else CUResult.CUDA_ERROR_INVALID_VALUE
            return err, b""
        out = bytearray()
        for _m, phys, phys_off, chunk_len in slices:
            out.extend(phys.backing[phys_off:phys_off + chunk_len])
        return CUResult.CUDA_SUCCESS, bytes(out)

    def _write_device_bytes(self, dptr: int, data: bytes) -> int:
        count = len(data)
        resolved = self._resolve_allocation(dptr)
        if resolved is not None:
            buf, offset = resolved
            if offset + count > buf.size_bytes:
                return CUResult.CUDA_ERROR_INVALID_VALUE
            buf.buffer[offset:offset + count] = data
            return CUResult.CUDA_SUCCESS
        slices = self._vmm_check_range(dptr, count, need_write=True)
        if slices is None:
            return CUResult.CUDA_ERROR_ILLEGAL_ADDRESS if self._vmm_find_reservation(dptr) else CUResult.CUDA_ERROR_INVALID_VALUE
        pos = 0
        for _m, phys, phys_off, chunk_len in slices:
            phys.backing[phys_off:phys_off + chunk_len] = data[pos:pos + chunk_len]
            pos += chunk_len
        return CUResult.CUDA_SUCCESS

    def _stage_vmm_buffers(self, buffers: Dict[int, bytearray]) -> List[Tuple[_VMMReservation, bytearray]]:
        staged: List[Tuple[_VMMReservation, bytearray]] = []
        for res in self._vmm_reservations.values():
            if not res.mappings:
                continue
            va_buf = bytearray(res.size)
            for m in res.mappings:
                phys = self._vmm_phys.get(m.handle_id)
                if phys is not None and m.access >= 1:
                    rel = m.va_start - res.va_start
                    va_buf[rel:rel + m.size] = phys.backing[m.phys_offset:m.phys_offset + m.size]
            buffers[res.va_start] = va_buf
            staged.append((res, va_buf))
        return staged

    def _commit_vmm_buffers(self, staged: List[Tuple[_VMMReservation, bytearray]]) -> None:
        for res, va_buf in staged:
            for m in res.mappings:
                if m.access == 3:
                    phys = self._vmm_phys.get(m.handle_id)
                    if phys is not None:
                        rel = m.va_start - res.va_start
                        phys.backing[m.phys_offset:m.phys_offset + m.size] = va_buf[rel:rel + m.size]

    def cuMemGetInfo(self) -> tuple[int, int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0, 0
        total = 8 * 1024 * 1024 * 1024
        used = sum(b.size_bytes for b in self.allocations.values()) + sum(p.size for p in self._vmm_phys.values())
        return CUResult.CUDA_SUCCESS, max(0, total - used), total

    def cuMemGetAddressRange(self, dptr: int) -> tuple[int, int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0, 0
        resolved = self._resolve_allocation(dptr)
        if resolved is not None:
            buf, _off = resolved
            return CUResult.CUDA_SUCCESS, buf.address, buf.size_bytes
        res = self._vmm_find_reservation(dptr)
        if res is not None:
            return CUResult.CUDA_SUCCESS, res.va_start, res.size
        return CUResult.CUDA_ERROR_NOT_FOUND, 0, 0

    def cuPointerGetAttribute(self, attribute: int, dptr: int) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if dptr in self.host_allocations:
            if attribute == 2:  # CU_POINTER_ATTRIBUTE_MEMORY_TYPE
                return CUResult.CUDA_SUCCESS, 1  # CU_MEMORYTYPE_HOST
            if attribute == 3:  # CU_POINTER_ATTRIBUTE_DEVICE_POINTER
                return CUResult.CUDA_SUCCESS, dptr
            return CUResult.CUDA_SUCCESS, 0
        err, base, _sz = self.cuMemGetAddressRange(dptr)
        if err != CUResult.CUDA_SUCCESS:
            return CUResult.CUDA_ERROR_INVALID_VALUE, 0
        if attribute == 2:  # CU_POINTER_ATTRIBUTE_MEMORY_TYPE
            return CUResult.CUDA_SUCCESS, 2  # CU_MEMORYTYPE_DEVICE
        if attribute == 3:  # CU_POINTER_ATTRIBUTE_DEVICE_POINTER
            return CUResult.CUDA_SUCCESS, dptr
        if attribute == 4:  # CU_POINTER_ATTRIBUTE_HOST_POINTER
            return CUResult.CUDA_SUCCESS, base
        if attribute == 6:  # CU_POINTER_ATTRIBUTE_IS_MANAGED
            return CUResult.CUDA_SUCCESS, 1 if base in self.managed_dptrs else 0
        return CUResult.CUDA_SUCCESS, 0

    def cuMemAllocHost(self, size_bytes: int) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if size_bytes <= 0:
            return CUResult.CUDA_ERROR_INVALID_VALUE, 0
        err, dptr = self.cuMemAlloc(size_bytes)
        if err == CUResult.CUDA_SUCCESS:
            self.host_allocations[dptr] = self.allocations[dptr].buffer
        return err, dptr

    def cuMemFreeHost(self, ptr: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if ptr not in self.host_allocations:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        del self.host_allocations[ptr]
        return self.cuMemFree(ptr)

    def cuMemAllocManaged(self, size_bytes: int, flags: int = 1) -> tuple[int, int]:
        (void_f := flags)
        err, dptr = self.cuMemAlloc(size_bytes)
        if err == CUResult.CUDA_SUCCESS:
            self.managed_dptrs.add(dptr)
        return err, dptr

    def cuMemAllocAsync(self, size_bytes: int, stream: int = 0) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if stream not in (0, None) and stream not in self.streams:
            return CUResult.CUDA_ERROR_INVALID_VALUE, 0
        err, dptr = self.cuMemAlloc(size_bytes)
        if err == CUResult.CUDA_SUCCESS and stream in self._capturing_streams:
            self._enqueue_on_stream(
                stream,
                lambda: self.allocations.setdefault(dptr, DeviceMemoryBuffer(size_bytes, dptr)),
            )
        return err, dptr

    def cuMemFreeAsync(self, dptr: int, stream: int = 0) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if stream not in (0, None) and stream not in self.streams:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        if dptr not in self.allocations:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        return self._enqueue_on_stream(stream, lambda: self.allocations.pop(dptr, None))

    def cuMemcpyHtoD(self, dst_dptr: int, src_bytes: bytes) -> int:
        """Copy data from host to virtual device buffer (or mapped VMM VA range)."""
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        return self._write_device_bytes(dst_dptr, bytes(src_bytes))

    def cuMemcpyDtoH(self, dst_bytes: bytearray, src_dptr: int) -> int:
        """Copy data from virtual device buffer (or mapped VMM VA range) to host."""
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        err, data = self._read_device_bytes(src_dptr, len(dst_bytes))
        if err != CUResult.CUDA_SUCCESS:
            return err
        dst_bytes[:] = data
        return CUResult.CUDA_SUCCESS

    def _enqueue_on_stream(self, stream: int, fn: Callable[[], None]) -> int:
        if stream in self._capturing_streams:
            graph_id, last_node = self._capturing_streams[stream]
            graph = self._graphs.get(graph_id)
            if graph is None:
                return CUResult.CUDA_ERROR_STREAM_CAPTURE_INVALIDATED
            nid = graph.next_node_id
            graph.next_node_id += 1
            deps = [last_node] if last_node is not None else []
            graph.nodes[nid] = _GraphNode(node_id=nid, deps=deps, op=fn)
            graph.order.append(nid)
            self._capturing_streams[stream] = (graph_id, nid)
            return CUResult.CUDA_SUCCESS
        if stream == 0 or stream is None:
            fn()
            return CUResult.CUDA_SUCCESS
        st = self.streams.get(stream)
        if st is None:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        seq = self._next_op_seq
        self._next_op_seq += 1
        st.queue.append((seq, fn))
        return CUResult.CUDA_SUCCESS

    def _flush_stream(self, stream: int, up_to_seq: Optional[int] = None) -> int:
        if stream == 0 or stream is None:
            return CUResult.CUDA_SUCCESS
        st = self.streams.get(stream)
        if st is None:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        while st.queue:
            seq, fn = st.queue[0]
            if up_to_seq is not None and seq > up_to_seq:
                break
            st.queue.pop(0)
            fn()
        return CUResult.CUDA_SUCCESS

    def cuCtxSynchronize(self) -> int:
        """Synchronize all active device streams."""
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        for sid in list(self.streams.keys()):
            self._flush_stream(sid)
        return CUResult.CUDA_SUCCESS

    def cuStreamCreate(self, flags: int = 0) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        sid = self._next_stream_id
        self._next_stream_id += 1
        self.streams[sid] = _StreamState(stream_id=sid, flags=flags)
        return CUResult.CUDA_SUCCESS, sid

    def cuStreamSynchronize(self, stream: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        return self._flush_stream(stream)

    def cuStreamWaitEvent(self, stream: int, event: int, flags: int = 0) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if stream not in (0, None) and stream not in self.streams:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        ev = self.events.get(event)
        if ev is None:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        src_sid = ev.stream_id
        target_seq = ev.record_seq
        if stream in (0, None):
            if src_sid in self.streams:
                self._flush_stream(src_sid, up_to_seq=target_seq)
            return CUResult.CUDA_SUCCESS
        return self._enqueue_on_stream(
            stream,
            lambda: self._flush_stream(src_sid, up_to_seq=target_seq) if src_sid in self.streams else None,
        )

    def cuStreamDestroy(self, stream: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if stream in (0, None) or stream not in self.streams:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        del self.streams[stream]
        return CUResult.CUDA_SUCCESS

    def cuEventCreate(self, flags: int = 0) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        eid = self._next_event_id
        self._next_event_id += 1
        self.events[eid] = _EventState(event_id=eid, flags=flags)
        return CUResult.CUDA_SUCCESS, eid

    def cuEventRecord(self, event: int, stream: int = 0) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        ev = self.events.get(event)
        if ev is None:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        if stream not in (0, None) and stream not in self.streams:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        ev.recorded = True
        ev.stream_id = stream or 0
        if stream in (0, None):
            ev.completed = True
            ev.record_seq = 0
            ev.timestamp_ns = time.perf_counter_ns()
            return CUResult.CUDA_SUCCESS
        ev.completed = False
        st = self.streams[stream]
        seq = self._next_op_seq
        self._next_op_seq += 1
        ev.record_seq = seq

        def _mark() -> None:
            ev.timestamp_ns = time.perf_counter_ns()
            ev.completed = True

        st.queue.append((seq, _mark))
        return CUResult.CUDA_SUCCESS

    def cuEventSynchronize(self, event: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        ev = self.events.get(event)
        if ev is None:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        if ev.stream_id in self.streams and not ev.completed:
            self._flush_stream(ev.stream_id, up_to_seq=ev.record_seq)
        return CUResult.CUDA_SUCCESS

    def cuEventQuery(self, event: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        ev = self.events.get(event)
        if ev is None:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        if ev.recorded and not ev.completed:
            return CUResult.CUDA_ERROR_NOT_READY
        return CUResult.CUDA_SUCCESS

    def cuLaunchHostFunc(self, stream: int, fn: Callable[[Any], Any], user_data: Any = None) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if stream not in (0, None) and stream not in self.streams:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        if not callable(fn):
            return CUResult.CUDA_ERROR_INVALID_VALUE
        return self._enqueue_on_stream(stream, lambda: fn(user_data))

    def cuStreamWriteValue32(self, stream: int, dptr: int, value: int, flags: int = 0) -> int:
        (void_f := flags)
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if stream not in (0, None) and stream not in self.streams:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        err = self._validate_device_range(dptr, 4, need_write=True)
        if err != CUResult.CUDA_SUCCESS:
            return err
        payload = struct.pack("<I", value & 0xFFFFFFFF)
        return self._enqueue_on_stream(stream, lambda: self._write_device_bytes(dptr, payload))

    def cuStreamWaitValue32(self, stream: int, dptr: int, value: int, flags: int = 0) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if stream not in (0, None) and stream not in self.streams:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        err = self._validate_device_range(dptr, 4, need_write=False)
        if err != CUResult.CUDA_SUCCESS:
            return err
        mask = value & 0xFFFFFFFF

        def _wait_fn() -> None:
            # Flush other active streams so cross-stream semaphores converge before checking
            for sid in list(self.streams.keys()):
                if sid != stream and self.streams[sid].queue:
                    self._flush_stream(sid)
            r_err, raw = self._read_device_bytes(dptr, 4)
            if r_err != CUResult.CUDA_SUCCESS:
                raise RuntimeError(f"cuStreamWaitValue32 read failed ({r_err})")
            cur = struct.unpack("<I", raw)[0]
            mode = flags & 0xF
            ok = (
                (mode == 0 and cur >= mask)
                or (mode == 1 and cur == mask)
                or (mode == 2 and (cur & mask) != 0)
                or (mode == 3 and (~cur & mask) != 0)
            )
            if not ok:
                raise RuntimeError(f"cuStreamWaitValue32 predicate mode={mode} not satisfied: {cur:#x} vs {mask:#x}")

        return self._enqueue_on_stream(stream, _wait_fn)

    # Virtual Memory Management (VMM)
    def cuMemGetAllocationGranularity(self, prop: Any = None, option: int = 0) -> tuple[int, int]:
        (void_p := prop, void_o := option)
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        return CUResult.CUDA_SUCCESS, _VMM_GRANULARITY

    def cuMemAddressReserve(self, size: int, alignment: int = 0, addr: int = 0, flags: int = 0) -> tuple[int, int]:
        (void_f := flags)
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if size <= 0 or (size % _VMM_GRANULARITY) != 0:
            return CUResult.CUDA_ERROR_INVALID_VALUE, 0
        align = max(_VMM_GRANULARITY, alignment if alignment else _VMM_GRANULARITY)
        va = addr if addr else self._next_vmm_va
        if va % align != 0:
            va = ((va + align - 1) // align) * align
        while self._vmm_find_reservation(va) is not None or self._vmm_find_reservation(va + size - 1) is not None:
            va += size + align
        self._next_vmm_va = max(self._next_vmm_va, va + size + _VMM_GRANULARITY)
        self._vmm_reservations[va] = _VMMReservation(va_start=va, size=size)
        return CUResult.CUDA_SUCCESS, va

    def cuMemAddressFree(self, ptr: int, size: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        res = self._vmm_reservations.get(ptr)
        if res is None or res.size != size or res.mappings:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        del self._vmm_reservations[ptr]
        return CUResult.CUDA_SUCCESS

    def cuMemCreate(self, size: int, prop: Any = None, flags: int = 0) -> tuple[int, int]:
        (void_p := prop, void_f := flags)
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if size <= 0 or (size % _VMM_GRANULARITY) != 0:
            return CUResult.CUDA_ERROR_INVALID_VALUE, 0
        hid = self._next_vmm_handle
        self._next_vmm_handle += 1
        self._vmm_phys[hid] = _VMMPhysAlloc(handle_id=hid, size=size, backing=bytearray(size))
        return CUResult.CUDA_SUCCESS, hid

    def cuMemRelease(self, handle: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        phys = self._vmm_phys.get(handle)
        if phys is None or phys.user_released:
            return CUResult.CUDA_ERROR_INVALID_HANDLE
        phys.user_released = True
        phys.refcount -= 1
        if phys.refcount <= 0:
            del self._vmm_phys[handle]
        return CUResult.CUDA_SUCCESS

    def cuMemMap(self, ptr: int, size: int, offset: int, handle: int, flags: int = 0) -> int:
        (void_f := flags)
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if size <= 0 or (size % _VMM_GRANULARITY) != 0 or (ptr % _VMM_GRANULARITY) != 0 or offset < 0:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        res = self._vmm_find_reservation(ptr)
        phys = self._vmm_phys.get(handle)
        if res is None or phys is None or ptr + size > res.va_start + res.size or offset + size > phys.size:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        for m in res.mappings:
            if not (ptr + size <= m.va_start or ptr >= m.va_start + m.size):
                return CUResult.CUDA_ERROR_INVALID_VALUE
        res.mappings.append(_VMMMapping(va_start=ptr, size=size, handle_id=handle, phys_offset=offset, access=0))
        phys.refcount += 1
        return CUResult.CUDA_SUCCESS

    def cuMemUnmap(self, ptr: int, size: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        res = self._vmm_find_reservation(ptr)
        if res is None:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        removed: List[_VMMMapping] = []
        kept: List[_VMMMapping] = []
        for m in res.mappings:
            if ptr <= m.va_start and m.va_start + m.size <= ptr + size:
                removed.append(m)
            else:
                kept.append(m)
        if not removed:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        res.mappings = kept
        for m in removed:
            phys = self._vmm_phys.get(m.handle_id)
            if phys is not None:
                phys.refcount -= 1
                if phys.refcount <= 0 and phys.user_released:
                    del self._vmm_phys[m.handle_id]
        return CUResult.CUDA_SUCCESS

    def cuMemSetAccess(self, ptr: int, size: int, flags: int = 3) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if flags not in (0, 1, 3):
            return CUResult.CUDA_ERROR_INVALID_VALUE
        res = self._vmm_find_reservation(ptr)
        if res is None or ptr + size > res.va_start + res.size:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        touched = False
        for m in res.mappings:
            if not (ptr + size <= m.va_start or ptr >= m.va_start + m.size):
                m.access = flags
                touched = True
        return CUResult.CUDA_SUCCESS if touched else CUResult.CUDA_ERROR_INVALID_VALUE

    def cuMemGetAccess(self, ptr: int) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        res = self._vmm_find_reservation(ptr)
        if res is None:
            return CUResult.CUDA_ERROR_INVALID_VALUE, 0
        for m in res.mappings:
            if m.va_start <= ptr < m.va_start + m.size:
                return CUResult.CUDA_SUCCESS, m.access
        return CUResult.CUDA_ERROR_INVALID_VALUE, 0

    # CUDA Graphs & Stream Capture
    def cuGraphCreate(self, flags: int = 0) -> tuple[int, int]:
        (void_f := flags)
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        gid = self._next_graph_id
        self._next_graph_id += 1
        self._graphs[gid] = _GraphState(graph_id=gid)
        return CUResult.CUDA_SUCCESS, gid

    def cuGraphDestroy(self, graph: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if graph not in self._graphs:
            return CUResult.CUDA_ERROR_INVALID_HANDLE
        del self._graphs[graph]
        return CUResult.CUDA_SUCCESS

    def _graph_add_node(self, graph_id: int, deps: Optional[List[int]], op: Callable[[], None]) -> tuple[int, int]:
        graph = self._graphs.get(graph_id)
        if graph is None:
            return CUResult.CUDA_ERROR_INVALID_HANDLE, 0
        dep_list = list(deps) if deps else []
        for d in dep_list:
            if d not in graph.nodes:
                return CUResult.CUDA_ERROR_INVALID_VALUE, 0
        nid = graph.next_node_id
        graph.next_node_id += 1
        graph.nodes[nid] = _GraphNode(node_id=nid, deps=dep_list, op=op)
        graph.order.append(nid)
        return CUResult.CUDA_SUCCESS, nid

    def cuGraphAddKernelNode(
        self,
        graph: int,
        deps: Optional[List[int]],
        kernel: Optional[Kernel],
        grid_dim: tuple[int, int, int],
        block_dim: tuple[int, int, int],
        args: List[Any],
        shared_mem_bytes: int = 0,
        execute_host_sim: bool = True,
    ) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if kernel is None or any(d <= 0 for d in grid_dim) or any(d <= 0 for d in block_dim):
            return CUResult.CUDA_ERROR_INVALID_VALUE, 0
        args_copy = list(args)
        return self._graph_add_node(
            graph,
            deps,
            lambda: self.cuLaunchKernel(
                kernel, grid_dim, block_dim, args_copy,
                execute_host_sim=execute_host_sim, stream=0, shared_mem_bytes=shared_mem_bytes,
            ),
        )

    def cuGraphAddMemcpyNode(
        self,
        graph: int,
        deps: Optional[List[int]],
        dst: Any,
        src: Any,
        byte_count: Optional[int] = None,
        kind: str = "DtoD",
    ) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0

        def _op() -> None:
            if kind == "HtoD":
                raw = bytes(src[:byte_count] if byte_count is not None else src)
                err = self.cuMemcpyHtoD(dst, raw)
            elif kind == "DtoH":
                err = self.cuMemcpyDtoH(dst, src) if byte_count is None else self._graph_dtoh(dst, src, byte_count)
            else:
                cnt = int(byte_count or 0)
                err = self.cuMemcpyDtoD(dst, src, cnt)
            if err != CUResult.CUDA_SUCCESS:
                raise RuntimeError(f"cuGraphAddMemcpyNode ({kind}) failed: {err}")

        return self._graph_add_node(graph, deps, _op)

    def _graph_dtoh(self, dst_bytes: bytearray, src_dptr: int, byte_count: int) -> int:
        err, data = self._read_device_bytes(src_dptr, byte_count)
        if err != CUResult.CUDA_SUCCESS:
            return err
        dst_bytes[:byte_count] = data
        return CUResult.CUDA_SUCCESS

    def cuGraphAddMemsetNode(
        self,
        graph: int,
        deps: Optional[List[int]],
        dst_dptr: int,
        value: int,
        count: int,
        element_size: int = 4,
    ) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if element_size not in (1, 2, 4) or count < 0:
            return CUResult.CUDA_ERROR_INVALID_VALUE, 0

        def _op() -> None:
            if element_size == 1:
                err = self.cuMemsetD8(dst_dptr, value, count, stream=0)
            elif element_size == 2:
                err = self.cuMemsetD16(dst_dptr, value, count, stream=0)
            else:
                err = self.cuMemsetD32(dst_dptr, value, count, stream=0)
            if err != CUResult.CUDA_SUCCESS:
                raise RuntimeError(f"cuGraphAddMemsetNode failed: {err}")

        return self._graph_add_node(graph, deps, _op)

    def cuGraphAddHostNode(
        self,
        graph: int,
        deps: Optional[List[int]],
        fn: Callable[[Any], Any],
        user_data: Any = None,
    ) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if not callable(fn):
            return CUResult.CUDA_ERROR_INVALID_VALUE, 0
        return self._graph_add_node(graph, deps, lambda: fn(user_data))

    def cuGraphAddChildGraphNode(
        self,
        graph: int,
        deps: Optional[List[int]],
        child_graph: int,
    ) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if child_graph == graph or child_graph not in self._graphs:
            return CUResult.CUDA_ERROR_INVALID_HANDLE if child_graph not in self._graphs else CUResult.CUDA_ERROR_INVALID_VALUE, 0
        snap_ops = [self._graphs[child_graph].nodes[nid].op for nid in self._topo_sort_graph(self._graphs[child_graph])]

        def _run_child() -> None:
            for op in snap_ops:
                op()

        return self._graph_add_node(graph, deps, _run_child)

    def _topo_sort_graph(self, graph: _GraphState) -> List[int]:
        indeg: Dict[int, int] = {nid: len(node.deps) for nid, node in graph.nodes.items()}
        children: Dict[int, List[int]] = {nid: [] for nid in graph.nodes}
        for nid, node in graph.nodes.items():
            for d in node.deps:
                children[d].append(nid)
        ready = [nid for nid in graph.order if indeg[nid] == 0]
        sorted_ids: List[int] = []
        while ready:
            cur = ready.pop(0)
            sorted_ids.append(cur)
            for ch in children[cur]:
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    ready.append(ch)
        if len(sorted_ids) != len(graph.nodes):
            raise ValueError(f"Cycle detected in CUDA graph {graph.graph_id}")
        return sorted_ids

    def cuGraphInstantiateWithFlags(self, graph: int, flags: int = 0) -> tuple[int, int]:
        (void_f := flags)
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        g = self._graphs.get(graph)
        if g is None:
            return CUResult.CUDA_ERROR_INVALID_HANDLE, 0
        order = self._topo_sort_graph(g)
        ops = [g.nodes[nid].op for nid in order]
        eid = self._next_exec_id
        self._next_exec_id += 1
        self._graph_execs[eid] = _GraphExecState(exec_id=eid, ops=ops)
        return CUResult.CUDA_SUCCESS, eid

    def cuGraphInstantiate(self, graph: int) -> tuple[int, int]:
        return self.cuGraphInstantiateWithFlags(graph, 0)

    def cuGraphLaunch(self, graph_exec: int, stream: int = 0) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        gexec = self._graph_execs.get(graph_exec)
        if gexec is None:
            return CUResult.CUDA_ERROR_INVALID_HANDLE
        if stream not in (0, None) and stream not in self.streams:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        ops_copy = list(gexec.ops)

        def _replay() -> None:
            for op in ops_copy:
                op()

        return self._enqueue_on_stream(stream, _replay)

    def cuGraphExecDestroy(self, graph_exec: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if graph_exec not in self._graph_execs:
            return CUResult.CUDA_ERROR_INVALID_HANDLE
        del self._graph_execs[graph_exec]
        return CUResult.CUDA_SUCCESS

    def cuStreamBeginCapture(self, stream: int, mode: int = 0) -> int:
        (void_m := mode)
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if stream in (0, None) or stream not in self.streams:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        if stream in self._capturing_streams:
            return CUResult.CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
        err, gid = self.cuGraphCreate(0)
        if err != CUResult.CUDA_SUCCESS:
            return err
        self._capturing_streams[stream] = (gid, None)
        return CUResult.CUDA_SUCCESS

    def cuStreamIsCapturing(self, stream: int) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if stream not in (0, None) and stream not in self.streams:
            return CUResult.CUDA_ERROR_INVALID_VALUE, 0
        return CUResult.CUDA_SUCCESS, (1 if stream in self._capturing_streams else 0)

    def cuStreamEndCapture(self, stream: int) -> tuple[int, int]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0
        if stream not in self._capturing_streams:
            return CUResult.CUDA_ERROR_INVALID_VALUE, 0
        gid, _last = self._capturing_streams.pop(stream)
        return CUResult.CUDA_SUCCESS, gid

    def cuEventElapsedTime(self, start_event: int, end_event: int) -> tuple[int, float]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0.0
        s_ev = self.events.get(start_event)
        e_ev = self.events.get(end_event)
        if s_ev is None or e_ev is None or not s_ev.recorded or not e_ev.recorded:
            return CUResult.CUDA_ERROR_INVALID_VALUE, 0.0
        return CUResult.CUDA_SUCCESS, (e_ev.timestamp_ns - s_ev.timestamp_ns) / 1_000_000.0

    def cuEventDestroy(self, event: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if event not in self.events:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        del self.events[event]
        return CUResult.CUDA_SUCCESS

    def _resolve_live_or_captured(
        self, dptr: int, captured: tuple[DeviceMemoryBuffer, int]
    ) -> tuple[DeviceMemoryBuffer, int]:
        """Prefer active allocation at replay/flush time so graph-reallocated buffers stay in sync."""
        live = self._resolve_allocation(dptr)
        return live if live is not None else captured

    def cuMemcpyHtoDAsync(self, dst_dptr: int, src_bytes: bytes,
                          byte_count: Optional[int] = None,
                          stream: Optional[int] = None) -> int:
        """Same argument order as the CUDA API: (dst, src, ByteCount, hStream)."""
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        actual_stream = 0 if stream is None else int(stream)
        count = len(src_bytes) if byte_count is None else int(byte_count)
        if count < 0 or count > len(src_bytes):
            return CUResult.CUDA_ERROR_INVALID_VALUE
        snapshot = bytes(src_bytes[:count])
        resolved = self._resolve_allocation(dst_dptr)
        if resolved is not None:
            buf, offset = resolved
            if offset + count > buf.size_bytes:
                return CUResult.CUDA_ERROR_INVALID_VALUE

            def _do_copy() -> None:
                cur_buf, cur_off = self._resolve_live_or_captured(dst_dptr, (buf, offset))
                cur_buf.buffer[cur_off:cur_off + count] = snapshot

            return self._enqueue_on_stream(actual_stream, _do_copy)
        err = self._validate_device_range(dst_dptr, count, need_write=True)
        if err != CUResult.CUDA_SUCCESS:
            return err

        def _do_vmm_copy() -> None:
            self._write_device_bytes(dst_dptr, snapshot)

        return self._enqueue_on_stream(actual_stream, _do_vmm_copy)

    def cuMemcpyDtoHAsync(self, dst_bytes: bytearray, src_dptr: int,
                          byte_count: Optional[int] = None,
                          stream: Optional[int] = None) -> int:
        """Same argument order as the CUDA API: (dst, src, ByteCount, hStream)."""
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        actual_stream = 0 if stream is None else int(stream)
        count = len(dst_bytes) if byte_count is None else int(byte_count)
        if count < 0 or count > len(dst_bytes):
            return CUResult.CUDA_ERROR_INVALID_VALUE
        resolved = self._resolve_allocation(src_dptr)
        if resolved is not None:
            buf, offset = resolved
            if offset + count > buf.size_bytes:
                return CUResult.CUDA_ERROR_INVALID_VALUE

            def _do_copy() -> None:
                cur_buf, cur_off = self._resolve_live_or_captured(src_dptr, (buf, offset))
                dst_bytes[:count] = cur_buf.buffer[cur_off:cur_off + count]

            return self._enqueue_on_stream(actual_stream, _do_copy)
        err = self._validate_device_range(src_dptr, count, need_write=False)
        if err != CUResult.CUDA_SUCCESS:
            return err

        def _do_vmm_copy() -> None:
            rerr, data = self._read_device_bytes(src_dptr, count)
            if rerr == CUResult.CUDA_SUCCESS:
                dst_bytes[:count] = data

        return self._enqueue_on_stream(actual_stream, _do_vmm_copy)

    def cuMemcpyDtoD(self, dst_dptr: int, src_dptr: int, byte_count: int) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if byte_count < 0:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        err_r, data = self._read_device_bytes(src_dptr, byte_count)
        if err_r != CUResult.CUDA_SUCCESS:
            return err_r
        return self._write_device_bytes(dst_dptr, data)

    def cuMemcpyDtoDAsync(self, dst_dptr: int, src_dptr: int, byte_count: int, stream: int = 0) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if byte_count < 0:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        res_dst = self._resolve_allocation(dst_dptr)
        res_src = self._resolve_allocation(src_dptr)
        if res_dst is not None and res_src is not None:
            dst_buf, dst_off = res_dst
            src_buf, src_off = res_src
            if dst_off + byte_count > dst_buf.size_bytes or src_off + byte_count > src_buf.size_bytes:
                return CUResult.CUDA_ERROR_INVALID_VALUE

            def _do_copy() -> None:
                c_dst, c_doff = self._resolve_live_or_captured(dst_dptr, (dst_buf, dst_off))
                c_src, c_soff = self._resolve_live_or_captured(src_dptr, (src_buf, src_off))
                c_dst.buffer[c_doff:c_doff + byte_count] = c_src.buffer[c_soff:c_soff + byte_count]

            return self._enqueue_on_stream(stream, _do_copy)
        err_dst = self._validate_device_range(dst_dptr, byte_count, need_write=True)
        err_src = self._validate_device_range(src_dptr, byte_count, need_write=False)
        if err_dst != CUResult.CUDA_SUCCESS:
            return err_dst
        if err_src != CUResult.CUDA_SUCCESS:
            return err_src

        def _do_vmm_copy() -> None:
            rerr, data = self._read_device_bytes(src_dptr, byte_count)
            if rerr == CUResult.CUDA_SUCCESS:
                self._write_device_bytes(dst_dptr, data)

        return self._enqueue_on_stream(stream, _do_vmm_copy)

    def cuMemsetD32(self, dst_dptr: int, value: int, count: int, stream: int = 0) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if count < 0:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        byte_len = count * 4
        pattern = struct.pack("<I", value & 0xFFFFFFFF) * count
        resolved = self._resolve_allocation(dst_dptr)
        if resolved is not None:
            buf, offset = resolved
            if offset + byte_len > buf.size_bytes:
                return CUResult.CUDA_ERROR_INVALID_VALUE

            def _do_set() -> None:
                cur_buf, cur_off = self._resolve_live_or_captured(dst_dptr, (buf, offset))
                cur_buf.buffer[cur_off:cur_off + byte_len] = pattern

            return self._enqueue_on_stream(stream, _do_set)
        err = self._validate_device_range(dst_dptr, byte_len, need_write=True)
        if err != CUResult.CUDA_SUCCESS:
            return err
        return self._enqueue_on_stream(stream, lambda: self._write_device_bytes(dst_dptr, pattern))

    def cuMemsetD32Async(self, dst_dptr: int, value: int, count: int, stream: int = 0) -> int:
        return self.cuMemsetD32(dst_dptr, value, count, stream=stream)

    def cuMemsetD16(self, dst_dptr: int, value: int, count: int, stream: int = 0) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if count < 0:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        byte_len = count * 2
        pattern = struct.pack("<H", value & 0xFFFF) * count
        resolved = self._resolve_allocation(dst_dptr)
        if resolved is not None:
            buf, offset = resolved
            if offset + byte_len > buf.size_bytes:
                return CUResult.CUDA_ERROR_INVALID_VALUE

            def _do_set() -> None:
                cur_buf, cur_off = self._resolve_live_or_captured(dst_dptr, (buf, offset))
                cur_buf.buffer[cur_off:cur_off + byte_len] = pattern

            return self._enqueue_on_stream(stream, _do_set)
        err = self._validate_device_range(dst_dptr, byte_len, need_write=True)
        if err != CUResult.CUDA_SUCCESS:
            return err
        return self._enqueue_on_stream(stream, lambda: self._write_device_bytes(dst_dptr, pattern))

    def cuMemsetD8(self, dst_dptr: int, value: int, count: int, stream: int = 0) -> int:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if count < 0:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        pattern = bytes([value & 0xFF]) * count
        resolved = self._resolve_allocation(dst_dptr)
        if resolved is not None:
            buf, offset = resolved
            if offset + count > buf.size_bytes:
                return CUResult.CUDA_ERROR_INVALID_VALUE

            def _do_set() -> None:
                cur_buf, cur_off = self._resolve_live_or_captured(dst_dptr, (buf, offset))
                cur_buf.buffer[cur_off:cur_off + count] = pattern

            return self._enqueue_on_stream(stream, _do_set)
        err = self._validate_device_range(dst_dptr, count, need_write=True)
        if err != CUResult.CUDA_SUCCESS:
            return err
        return self._enqueue_on_stream(stream, lambda: self._write_device_bytes(dst_dptr, pattern))

    def cuModuleLoadData(self, ptx_source: Union[str, bytes, bytearray, memoryview]) -> tuple[int, Optional[int]]:
        """Unpack (if fatbin/ELF), parse, normalize, and compile PTX code in-memory."""
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, None

        try:
            resolved_ptx = unpack_ptx_source(ptx_source)
        except (FatbinSecurityError, SyntaxError, ValueError, UnicodeDecodeError):
            return CUResult.CUDA_ERROR_INVALID_IMAGE, None
        try:
            lexer = PTXLexer(resolved_ptx)
            tokens = lexer.tokenize()
            parser = PTXParser(tokens)
            module = parser.parse_module()
            if not module.kernels and ".version" not in resolved_ptx:
                return CUResult.CUDA_ERROR_INVALID_IMAGE, None
            # Run translation passes (inlining device subroutines prior to optimization)
            self.inliner_pass.run_on_module(module)
            self.warp_pass.run_on_module(module)
            self.lds_pass.run_on_module(module)
            self.matrix_pass.run_on_module(module)
            self.opt_pass.run_on_module(module)
        except (PTXParserError, SyntaxError, ValueError, OverflowError):
            # Like the real driver: text it recognises as PTX (it has `.version`)
            # but cannot compile is CUDA_ERROR_INVALID_PTX; anything else is
            # not an image it can load at all.
            if ".version" in resolved_ptx:
                return CUResult.CUDA_ERROR_INVALID_PTX, None
            return CUResult.CUDA_ERROR_INVALID_IMAGE, None

        mod_id = self._next_module_id
        self._next_module_id += 1
        self.modules[mod_id] = module

        # Allocate and seed constant (.const) and device global (.global) symbols for cuModuleGetGlobal
        mod_globals: Dict[str, Tuple[int, int]] = {}
        sym_specs: List[Tuple[Any, Optional[bytes]]] = []
        const_data = dict(getattr(module, "const_data", {}))
        global_data = dict(getattr(module, "global_data", {}))
        for k in module.kernels:
            for kn, kv in getattr(k, "const_data", {}).items():
                const_data.setdefault(kn, kv)
            for gn, gv in getattr(k, "global_data", {}).items():
                global_data.setdefault(gn, gv)

        seen_names: set[str] = set()
        for ca in list(getattr(module, "const_allocs", [])) + [
            c for k in module.kernels for c in getattr(k, "const_allocs", [])
        ]:
            if ca.name not in seen_names:
                seen_names.add(ca.name)
                sym_specs.append((ca, const_data.get(ca.name)))
        for ga in list(getattr(module, "global_allocs", [])) + [
            g for k in module.kernels for g in getattr(k, "global_allocs", [])
        ]:
            if ga.name not in seen_names:
                seen_names.add(ga.name)
                sym_specs.append((ga, global_data.get(ga.name)))

        for sym_alloc, init_bytes in sym_specs:
            elem_bytes = max(1, getattr(sym_alloc.element_type, "bitwidth", 32) // 8)
            total_bytes = max(1, max(1, sym_alloc.count) * elem_bytes)
            err, g_dptr = self.cuMemAlloc(total_bytes)
            if err == CUResult.CUDA_SUCCESS:
                if init_bytes:
                    copy_len = min(len(init_bytes), total_bytes)
                    self.allocations[g_dptr].buffer[:copy_len] = init_bytes[:copy_len]
                mod_globals[sym_alloc.name] = (g_dptr, total_bytes)
        self._module_globals[mod_id] = mod_globals
        for k in module.kernels:
            self._kernel_globals[id(k)] = {name: info[0] for name, info in mod_globals.items()}

        return CUResult.CUDA_SUCCESS, mod_id

    def cuModuleGetGlobal(self, module_id: int, name: str) -> tuple[int, int, int]:
        """Resolve pointer and byte size of a module-level `.const` symbol."""
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, 0, 0
        if module_id not in self.modules:
            return CUResult.CUDA_ERROR_INVALID_IMAGE, 0, 0
        gmap = self._module_globals.get(module_id, {})
        if name not in gmap:
            return CUResult.CUDA_ERROR_NOT_FOUND, 0, 0
        dptr, size_bytes = gmap[name]
        return CUResult.CUDA_SUCCESS, dptr, size_bytes

    def cuModuleUnload(self, module_id: int) -> int:
        """Unload a module: its `.const` globals are freed and its functions can no longer be launched."""
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if module_id not in self.modules:
            return CUResult.CUDA_ERROR_INVALID_HANDLE
        module = self.modules.pop(module_id)
        for dptr, _size in self._module_globals.pop(module_id, {}).values():
            self.cuMemFree(dptr)
        for k in module.kernels:
            self._kernel_globals.pop(id(k), None)
            self._unloaded_kernels[id(k)] = k
        return CUResult.CUDA_SUCCESS

    def cuModuleGetFunction(self, module_id: int, func_name: str) -> tuple[int, Optional[Kernel]]:
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED, None
        if module_id not in self.modules:
            return CUResult.CUDA_ERROR_INVALID_IMAGE, None
        module = self.modules[module_id]
        for k in module.kernels:
            if k.name == func_name:
                return CUResult.CUDA_SUCCESS, k
        return CUResult.CUDA_ERROR_NOT_FOUND, None

    def cuLaunchKernel(self, kernel: Optional[Kernel], grid_dim: tuple[int, int, int],
                       block_dim: tuple[int, int, int], args: List[Any],
                       execute_host_sim: bool = False, stream: int = 0,
                       shared_mem_bytes: int = 0) -> int:
        """Emit target shader/kernel (via QMD cache) and optionally execute on host simulation harness."""
        if not self.initialized:
            return CUResult.CUDA_ERROR_NOT_INITIALIZED
        if kernel is None:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        if self._unloaded_kernels.get(id(kernel)) is kernel:
            return CUResult.CUDA_ERROR_INVALID_HANDLE
        if stream not in (0, None) and stream not in self.streams:
            return CUResult.CUDA_ERROR_INVALID_VALUE
        if any(d <= 0 for d in grid_dim) or any(d <= 0 for d in block_dim):
            return CUResult.CUDA_ERROR_INVALID_VALUE
        if block_dim[0] * block_dim[1] * block_dim[2] > 1024:
            return CUResult.CUDA_ERROR_INVALID_VALUE

        grid_key = grid_dim if self.target_backend == "tpu" else None
        qmd_key = (id(kernel), kernel.name, self.target_backend, block_dim, grid_key)
        cached_qmd = self.qmd_cache.get(qmd_key)

        if cached_qmd is not None:
            self.qmd_cache_hits += 1
            target_code = cached_qmd.target_code
        else:
            # Generate target code
            if self.target_backend == "vulkan":
                backend = VulkanBackend(local_size_x=block_dim[0], local_size_y=block_dim[1], local_size_z=block_dim[2])
                target_code = backend.generate(Module(name="dispatch", kernels=[kernel]))
            elif self.target_backend == "tpu":
                backend = TPUBackend(block_size_x=block_dim[0], block_size_y=block_dim[1], block_size_z=block_dim[2],
                                     grid_size_x=grid_dim[0], grid_size_y=grid_dim[1], grid_size_z=grid_dim[2])
                target_code = backend.generate(Module(name="dispatch", kernels=[kernel]))
            else:
                backend = HIPBackend()
                target_code = backend.generate(Module(name="dispatch", kernels=[kernel]))

            shared_bytes = sum(
                max(1, getattr(a.element_type, "bitwidth", 32) // 8) * a.count
                for a in kernel.shared_allocs
            ) + max(0, int(shared_mem_bytes))
            qmd = QMDDescriptor(
                kernel_id=id(kernel),
                kernel_name=kernel.name,
                target_backend=self.target_backend,
                block_dim=block_dim,
                grid_dim=grid_key,
                shared_mem_bytes=shared_bytes,
                register_count=len(kernel.registers),
                target_code=target_code,
            )
            if len(self.qmd_cache) >= 512:
                evict_key = next(iter(self.qmd_cache))
                self.qmd_cache.pop(evict_key, None)
                self._qmd_kernel_refs.pop(evict_key, None)
            self.qmd_cache[qmd_key] = qmd
            self._qmd_kernel_refs[qmd_key] = kernel

        self.last_target_code = target_code

        # Optional host-side execution harness verification
        if execute_host_sim:
            args_dict = dict(self._kernel_globals.get(id(kernel), {}))
            args_dict.update({p.name: a for p, a in zip(kernel.params, args)})
            runner = HostKernelRunner(kernel)
            dyn_smem = max(0, int(shared_mem_bytes))

            def _exec() -> None:
                buffers = {k: v.buffer for k, v in self.allocations.items()}
                staged = self._stage_vmm_buffers(buffers)
                runner.execute(grid_dim, block_dim, args_dict, buffers, shared_mem_bytes=dyn_smem)
                self._commit_vmm_buffers(staged)

            return self._enqueue_on_stream(stream, _exec)

        return CUResult.CUDA_SUCCESS
